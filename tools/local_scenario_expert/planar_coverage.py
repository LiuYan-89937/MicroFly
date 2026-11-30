"""Trace scheduled starts and actual passages through a designated finite opening."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from tools.expert_posttraining.side_gate import SideGate
from .axis_recovery import MOTION_CONTRACT


@dataclass(frozen=True)
class Opening:
    section: SideGate
    half_width: float

    @classmethod
    def from_task(cls, task):
        sampling = task.get('sampling') or {}
        if sampling.get('policy') != 'planar_passage' or sampling.get('pattern') != 'through_gap':
            return None
        a, b = np.asarray(sampling['opening_world_m'], dtype=float)
        delta = (b - a)[:2]
        width = np.linalg.norm(delta)
        if width <= 0:
            raise ValueError('Designated opening must have positive width.')
        normal = np.array([-delta[1], delta[0], 0.]) / width
        orientation = float(normal @ task['direction'])
        if abs(orientation) <= np.finfo(float).eps:
            return None
        section = SideGate(tuple((a + b) / 2), tuple(np.sign(orientation) * normal))
        return cls(section, float(width / 2))

    @classmethod
    def on_current_leg(cls, task, config):
        if not config.get('pilot', {}).get('passage_search', {}).get('use_designated_opening', False):
            return None
        opening = cls.from_task(task)
        if opening is not None:
            distances, _ = opening.section.coordinates([task['start'], task['goal']])
            if distances[0] < 0 < distances[1]:
                return opening
        return None

    def crossing_time(self, route):
        durations = np.asarray(route['durations_s'])
        starts = np.r_[0., durations.cumsum()[:-1]]
        time_tol = np.sqrt(np.finfo(float).eps) * max(1., durations.sum())
        width_tol = np.sqrt(np.finfo(float).eps) * max(1., self.half_width)
        coefficients = np.asarray(route['coefficients'])
        for piece, fraction, offset in self.section.forward_intersections(coefficients):
            stamp = starts[piece] + fraction * durations[piece]
            if stamp <= time_tol or abs(offset) > self.half_width + width_tol:
                continue
            # Discard a numerically split tangency; motion parallel to the opening does not traverse it.
            normal_poly = coefficients[piece] @ self.section.direction_world
            normal_derivative = np.polynomial.polynomial.polyder(normal_poly)
            slope = np.polynomial.polynomial.polyval(fraction, normal_derivative)
            if slope > np.sqrt(np.finfo(float).eps) * np.abs(normal_derivative).sum():
                return float(stamp)
        return None


def root_record(scene_id, root_id, request, *, placed):
    return dict(scene_id=scene_id, root_id=root_id, pattern=request['pattern'], speed_mps=request['speed_mps'],
                height_agl_m=request.get('height_agl_m'),
                approach_stratum=request.get('approach_stratum'), approach_distance_m=request.get('approach_distance_m'),
                placed=placed, root_route=False, root_label=False, root_route_crosses=False,
                any_route_crosses=False, cut_windows=0, cut_crossing_windows=0, cut_approach_windows=0,
                exported_crossing_windows=0, exported_approach_windows=0)


class PlanarCoverage:
    def __init__(self, scene_id, roots, position_tolerance):
        self.roots = {}
        self.openings = {}
        self.position_tolerance = position_tolerance
        for root in roots:
            task = root['task']
            request = dict(task['sampling'], speed_mps=task['speed'])
            self.roots[root['id']] = root_record(scene_id, root['id'], request, placed=True)
            self.roots[root['id']]['exported_motion'] = Counter()
            self.openings[root['id']] = Opening.from_task(task)

    def observe(self, node, pool, selection, horizon):
        labels = selection['labels']
        selected = [label['candidate_index'] for label in labels]
        qualified = selection.get('qualified_candidate_indices', selected)
        root = self.roots[node['root_id']]
        opening = self.openings[node['root_id']]
        crossings = {}
        for route in node['routes']:
            if opening is not None:
                index = route['candidate_index']
                if 'opening_crossing_s' in route:
                    crossings[index] = route['opening_crossing_s']
                else:
                    crossings[index] = opening.crossing_time(pool['candidates'][index])
        full_cross = any(t is not None for t in crossings.values())
        if node['depth'] == 0:
            root.update(root_route=bool(node['routes']), root_label=bool(qualified), root_route_crosses=full_cross)
        root['any_route_crosses'] |= full_cross
        meta = dict(root_pattern=root['pattern'], root_speed_mps=root['speed_mps'],
                    root_height_agl_m=root['height_agl_m'],
                    root_approach_stratum=root['approach_stratum'], root_approach_m=root['approach_distance_m'])
        if not qualified:
            return meta
        root['cut_windows'] += 1
        if root['pattern'] == 'through_gap':
            tol = np.sqrt(np.finfo(float).eps) * max(1., horizon)
            within = {i: min(t, horizon) for i, t in crossings.items() if t is not None and t <= horizon + tol}
            before = (opening is not None and
                      opening.section.coordinates(node['task']['start'])[0] < -self.position_tolerance)
            for stage, indices in (('cut', qualified), ('exported', selected)):
                passed = any(i in within for i in indices)
                root[stage + '_crossing_windows'] += int(passed)
                root[stage + '_approach_windows'] += int(passed and before)
            meta.update(opening_crossing_s=[within.get(i) for i in selected],
                        selected_route_approaches_opening=bool(before and any(crossings.get(i) is not None for i in selected)),
                        opening_approach=bool(before and any(i in within for i in selected)))
        return meta


def add_motion_counts(counts, row):
    if row.get('motion_contract') != MOTION_CONTRACT:
        return
    counts['reviewed'] += 1
    counts['returning'] += int(row['returning'])
    counts['primary_recovery'] += int(row['category'] == 'natural_recovery')
    counts['bypass_and_return'] += int(row['category'] == 'avoidance' and row['returning'])
    counts['settled_window'] += int(row['return_settled'])
    counts['settled_full_route'] += int(row['full_route_settled'])


def recovery_coverage(roots):
    """Count each observation, originating root and map once for each observed action."""
    result = {}
    for stage in ('exported_motion', 'indexed_motion'):
        total = Counter()
        tasks = Counter()
        maps = defaultdict(set)
        for root in roots:
            for action, count in root.get(stage, {}).items():
                total[action] += count
                if count:
                    tasks[action] += 1
                    maps[action].add(root['scene_id'])
        result[stage] = {key: dict(observations=count, root_tasks=tasks[key], maps=len(maps[key]))
                         for key, count in total.items()}
    return result


def coverage_report(roots, selected):
    """Count windows and distinct originating tasks, preserving the original denominators after merging."""
    ledger = {}
    for root in roots:
        key = root['scene_id'], root['root_id']
        if key in ledger:
            raise ValueError(f'Duplicate planar task identity {key}')
        ledger[key] = dict(root, indexed_root=False, indexed_windows=0, indexed_crossing_windows=0,
                           indexed_approach_windows=0, indexed_motion=Counter())
    legacy_windows = 0
    for row in selected:
        if 'root_pattern' not in row:
            legacy_windows += 1
            continue
        root = ledger[row['scene_id'], row['root_id']]
        root['indexed_root'] |= row['depth'] == 0
        root['indexed_windows'] += 1
        root['indexed_crossing_windows'] += int(any(t is not None for t in row.get('opening_crossing_s', ())))
        root['indexed_approach_windows'] += int(row.get('opening_approach', False))
        add_motion_counts(root['indexed_motion'], row)
    cohorts = defaultdict(Counter)
    passage = Counter()
    for root in ledger.values():
        cohort = cohorts[root['speed_mps'], root['approach_stratum'], root['pattern']]
        cohort['requested'] += 1
        for name in ('placed', 'root_route', 'root_label', 'indexed_root', 'cut_windows', 'indexed_windows'):
            cohort[name] += int(root[name])
        if root['pattern'] == 'through_gap':
            passage['requested_tasks'] += 1
            for name in ('placed', 'root_route', 'root_route_crosses', 'any_route_crosses', 'root_label'):
                passage[name + '_tasks'] += int(root[name])
            for stage in ('cut', 'exported', 'indexed'):
                for kind in ('crossing', 'approach'):
                    windows = root[f'{stage}_{kind}_windows']
                    passage[f'{stage}_{kind}_tasks'] += int(windows > 0)
                    passage[f'{stage}_{kind}_windows'] += windows
    return dict(roots=list(ledger.values()), passage=dict(passage), recovery=recovery_coverage(ledger.values()),
                indexed_without_planar_metadata=legacy_windows,
                by_speed_distance_task=[dict(speed_mps=k[0], approach_stratum=k[1], pattern=k[2], **counts)
                                        for k, counts in cohorts.items()])
