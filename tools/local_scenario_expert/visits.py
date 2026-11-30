"""Time or arc-length visits on the visual clock and bounded tree expansion."""
from collections import defaultdict
from itertools import zip_longest
import numpy as np


def validate(settings, hz):
    if settings.get('budget_policy') not in (None, 'balanced_roots_and_depths'):
        raise ValueError('Unknown recursive visit budget policy')
    if settings.get('budget_selection', 'span') not in ('span', 'contiguous_arc'):
        raise ValueError('Unknown budget selection mode')
    if settings.get('budget_selection') == 'contiguous_arc':
        if 'visit_spacing_m' not in settings or settings.get('budget_policy') != 'balanced_roots_and_depths':
            raise ValueError('Contiguous windows require spatial visits and root/depth budgets')
        if 'budget_seed' not in settings:
            raise ValueError('Contiguous window selection requires an explicit seed')
    if settings['max_depth'] < 0:
        raise ValueError('Recursive depth must be nonnegative')
    modes = ('visit_period_s', 'visit_spacing_m', 'visit_arc_fractions', 'execution_fraction')
    if sum(key in settings for key in modes) != 1:
        raise ValueError('Select exactly one visit coordinate: time, distance or fraction')
    if settings.get('budget_coordinate', 'time') not in ('time', 'arc'):
        raise ValueError('Unknown visit budget coordinate')
    if 'execution_fraction' in settings:
        if not 0 < settings['execution_fraction'] <= 1:
            raise ValueError('Execution fraction must lie in (0, 1].')
    elif 'visit_period_s' in settings:
        period = settings['visit_period_s']
        if not np.isfinite(period) or period < 1 / hz:
            raise ValueError('Visit period must be finite and at least one visual frame')
        if 'visit_arc_fractions' in settings:
            raise ValueError('Select either time visits or arc-fraction visits, not both')
    elif 'visit_spacing_m' in settings:
        if not np.isfinite(settings['visit_spacing_m']) or settings['visit_spacing_m'] <= 0:
            raise ValueError('Visit spacing must be finite and positive')
    elif not all(0 < f < 1 for f in settings['visit_arc_fractions']):
        raise ValueError('Visit fractions must be strictly interior')


def route_visits(route, settings, hz, minimum_future_s):
    positions = np.asarray(route['position'])
    lengths = np.r_[0., np.linalg.norm(np.diff(positions, axis=0), axis=1).cumsum()]
    if lengths[-1] <= 0:
        return
    if 'visit_period_s' in settings:
        stamps = np.arange(settings['visit_period_s'], route['duration_s'], settings['visit_period_s'])
    elif 'visit_spacing_m' in settings:
        distances = np.arange(settings['visit_spacing_m'], lengths[-1], settings['visit_spacing_m'])
        unique_lengths, indices = np.unique(lengths, return_index=True)
        stamps = np.interp(distances, unique_lengths, np.asarray(route['time_s'])[indices])
    else:
        stamps = np.interp(np.asarray(settings['visit_arc_fractions']) * lengths[-1], lengths, route['time_s'])
    for frame in np.unique(np.rint(stamps * hz).astype(int)):
        stamp = frame / hz
        if frame <= 0 or route['duration_s'] - stamp < minimum_future_s:
            continue
        yield stamp, float(np.interp(stamp, route['time_s'], lengths) / lengths[-1])


def balanced_children(children):
    """A bounded pilot must not spend its entire node budget on the first branch."""
    groups = defaultdict(list)
    for node in sorted(children, key=lambda n: (n['root_id'], n['parent_id'], n['via']['branch'], n['via']['route_time_s'])):
        groups[(node['root_id'], node['parent_id'], node['via']['branch'])].append(node)
    for row in zip_longest(*groups.values()):
        for node in row:
            if node is not None:
                yield node


def branch_groups(nodes):
    groups = defaultdict(list)
    for node in sorted(nodes, key=lambda n: (n['parent_id'], n['via']['branch'], n['via']['route_time_s'])):
        groups[(node['parent_id'], node['via']['branch'])].append(node)
    return groups


def allocate_counts(groups, budget, coordinate, capacities=None):
    capacities = capacities or {key: len(nodes) for key, nodes in groups.items()}
    counts = dict.fromkeys(groups, 0)
    for _ in range(budget):
        available = [key for key in groups if counts[key] < capacities[key]]
        if not available:
            break
        if coordinate == 'arc':
            key = min(available, key=lambda key: (
                counts[key] > 0,
                -groups[key][-1]['via']['route_length_m'] / (counts[key]+1), key))
        else:
            key = min(available, key=lambda key: (counts[key], key))
        counts[key] += 1
    return counts


def select_across_branches(nodes, budget, coordinate='time'):
    groups = branch_groups(nodes)
    counts = allocate_counts(groups, budget, coordinate)
    for key, candidates in groups.items():
        count = counts[key]
        if coordinate == 'arc' and count:
            positions = np.asarray([n['via']['actual_arc_fraction'] for n in candidates])
            targets = positions[0] + (np.arange(count)+.5)*(positions[-1]-positions[0])/count
            available = list(range(len(candidates)))
            indices = []
            for target in targets:
                chosen = min(available, key=lambda i: (abs(positions[i]-target), i))
                indices.append(chosen)
                available.remove(chosen)
            indices.sort()
        else:
            indices = np.floor((np.arange(count)+.5)*len(candidates)/count).astype(int) if count else []
        yield from (candidates[i] for i in indices)


def select_contiguous_windows(nodes, budget, avoid_fraction, used, used_avoid, seed):
    """Keep spatial neighbors together; balance categories by choosing whole windows."""
    groups = branch_groups(nodes)
    segments = {}
    for key, candidates in groups.items():
        indices = np.asarray([n['via']['visit_index'] for n in candidates])
        cuts = np.flatnonzero(np.diff(indices) != 1)+1
        segments[key] = [part.tolist() for part in np.split(np.arange(len(candidates)), cuts) if len(part)]
    capacities = {key: max(map(len, parts)) for key, parts in segments.items()}
    counts = allocate_counts(groups, budget, 'arc', capacities)
    rng = np.random.default_rng(seed)
    keys = list(groups)
    for group_index in rng.permutation(len(keys)):
        key = keys[group_index]
        count = counts[key]
        if not count:
            continue
        candidates = groups[key]
        windows = [part[start:start+count] for part in segments[key]
                   for start in range(len(part)-count+1)]
        if avoid_fraction is not None:
            desired = round((used+count)*avoid_fraction)-used_avoid
            errors = [abs(sum(candidates[i]['task']['avoidance_required'] for i in window)-desired)
                      for window in windows]
            best = min(errors)
            windows = [window for window, error in zip(windows, errors) if error == best]
        window = windows[int(rng.integers(len(windows)))]
        chosen = [candidates[i] for i in window]
        used += len(chosen)
        used_avoid += sum(n['task']['avoidance_required'] for n in chosen)
        yield from chosen


def bounded_children(children, settings, completed, avoid_fraction=None):
    """Reserve root/depth coverage, then distribute visits in the configured coordinate."""
    if settings.get('budget_policy') != 'balanced_roots_and_depths':
        yield from balanced_children(children)
        return
    if not children:
        return
    roots = settings.get('root_tasks', 1)
    depth = children[0]['depth']
    selected = []
    for root in range(roots):
        total = settings['max_nodes'] // roots + int(root < settings['max_nodes'] % roots)
        used = sum(n['root_id'] == root for n in completed)
        remaining = max(0, total - used)
        budget = int(np.ceil(remaining / (settings['max_depth'] - depth + 1)))
        candidates = [n for n in children if n['root_id'] == root]
        if settings.get('budget_selection') == 'contiguous_arc':
            used_avoid = sum(n['root_id']==root and n['task']['avoidance_required'] for n in completed)
            selected.extend(select_contiguous_windows(candidates, budget, avoid_fraction, used, used_avoid,
                [settings['budget_seed'], root, depth]))
        elif avoid_fraction is None:
            selected.extend(select_across_branches(candidates, budget, settings.get('budget_coordinate', 'time')))
        else:
            used_avoid = sum(n['root_id']==root and n['task']['avoidance_required'] for n in completed)
            need_avoid = int(np.clip(round((used+budget)*avoid_fraction)-used_avoid, 0, budget))
            for category, quota in ((True, need_avoid), (False, budget-need_avoid)):
                selected.extend(select_across_branches(
                    [n for n in candidates if n['task']['avoidance_required']==category], quota,
                    settings.get('budget_coordinate', 'time')))
    yield from balanced_children(selected)


def bounded_axis_children(children, settings, completed):
    """Reserve later budget for the route handoffs before adding nearby observations."""
    if not children:
        return
    root = children[0]['root_id']
    roots = settings['root_tasks']
    used = sum(node['root_id'] == root for node in completed)
    quota = settings['max_nodes'] // roots + int(root < settings['max_nodes'] % roots)
    remaining = max(0, quota - used)
    handoffs = [node for node in children if node['continues_axis']]
    yield from handoffs[:remaining]
    levels = max(1, settings['max_depth'] - children[0]['depth'] + 1)
    exploratory_budget = max(0, (remaining // (levels + 1)) - len(handoffs))
    extra = [node for node in children if not node['continues_axis']]
    coordinate = settings.get('budget_coordinate', 'time')
    openings, completions, events, regular = [], [], [], []
    for node in extra:
        via = node['via']
        if via.get('opening_approach_visit'):
            openings.append(node)
        elif via.get('return_completion_visit'):
            completions.append(node)
        elif via.get('recovery_visit') or via.get('turn_decision_visit'):
            events.append(node)
        else:
            regular.append(node)
    categories = (openings, completions, events, regular)
    if children[0].get('task', {}).get('requested_motion') == 'natural_recovery':
        recovery = [node for node in extra if node['via'].get('recovery_visit')]
        others = [node for node in extra if not node['via'].get('recovery_visit')]
        categories = (recovery, others)
    for group in categories:
        count = min(len(group), exploratory_budget)
        yield from select_across_branches(group, count, coordinate)
        exploratory_budget -= count
