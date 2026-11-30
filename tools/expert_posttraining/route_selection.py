"""Task-level expert admission, with an auditable reason for every rejection."""
import numpy as np
from .side_gate import SideGate


def route_coordinates(points, path):
    """Project onto the candidate's route, so necessary sideways motion is not penalized."""
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    valid = lengths > np.finfo(float).eps
    starts, delta, lengths = path[:-1][valid], delta[valid], lengths[valid]
    if not len(lengths):
        raise ValueError('Topology path has no length')
    offsets = np.r_[0., np.cumsum(lengths)[:-1]]
    fractions = np.clip(np.einsum('nkj,kj->nk', points[:, None] - starts, delta)
                        / lengths**2, 0, 1)
    residual = points[:, None] - (starts + fractions[..., None] * delta)
    closest = np.argmin(np.linalg.norm(residual, axis=-1), axis=1)
    return offsets[closest] + fractions[np.arange(len(points)), closest] * lengths[closest]


def geometry_samples(points, count):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distance) > np.finfo(float).eps]
    return np.stack([np.interp(np.linspace(0, distance[-1], count), distance[keep],
                               points[keep, axis]) for axis in range(3)], axis=-1)


def passage_backtrack(candidate, task):
    """Integrate the actual negative displacement along each physical passage leg.

    Use the optimized curve's first forward crossing at each blockage, keeping the
    initial and final state. No displacement depends on a nearest grid segment.
    """
    direction = np.asarray(task['direction'])
    origin = np.asarray(task['intent_origin'])
    points, times = np.asarray(candidate['position']), np.asarray(candidate['time_s'])
    start, goal = (points[[0,-1]] - origin) @ direction
    durations = np.asarray(candidate['durations_s'])
    starts = np.r_[0., durations.cumsum()[:-1]]
    anchors = [(times[0],points[0])]
    for entry, exit_ in task['axis_intervals_m']:
        station = (max(entry,start) + exit_) / 2
        if not start < station < goal:
            continue
        gate = SideGate(origin + station*direction, direction)
        hit = gate.first_forward_crossing(candidate['coefficients'])
        if hit is None:
            continue
        piece, fraction, _ = hit
        t = starts[piece] + fraction*durations[piece]
        if anchors[-1][0] < t < times[-1]:
            passing = np.polynomial.polynomial.polyval(fraction, candidate['coefficients'][piece])
            anchors.append((t,passing))
    anchors.append((times[-1],points[-1]))
    total = 0.
    for (t0,p0),(t1,p1) in zip(anchors,anchors[1:]):
        chord = p1-p0
        length = np.linalg.norm(chord)
        heading = chord / length if length > np.finfo(float).eps else direction
        within = points[np.searchsorted(times,t0,side='right'):np.searchsorted(times,t1,side='left')]
        motion = np.diff(np.vstack((p0,within,p1)),axis=0)
        total += np.maximum(-(motion@heading),0).sum()
    return float(total)


def select_candidates(candidates, measurements, settings, reference_length_m=None, *, intent_direction=None, task=None):
    reference = settings.get('backtrack_reference', 'frontend_polyline')
    if reference not in ('frontend_polyline', 'physical_passages') or (reference=='physical_passages' and task is None):
        raise ValueError('Physical passage progress requires the fixed-axis task.')
    for candidate, row in zip(candidates, measurements):
        points = np.asarray(candidate['position'])
        row['length_m'] = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if reference == 'physical_passages':
            row['route_backtrack_m'] = passage_backtrack(candidate,task)
        else:
            progress = route_coordinates(points, np.asarray(candidate['path']))
            row['route_backtrack_m'] = float(np.maximum(-np.diff(progress), 0).sum())
        reasons = []
        if not row['geometric_dynamic_pass']:
            reasons.append('clearance_or_vehicle_dynamics')
        if not candidate['timing_converged']:
            reasons.append('time_allocation_not_converged')
        for kind, unit in [('position', 'm'), ('velocity', 'mps'), ('acceleration', 'mps2')]:
            if row[f'start_{kind}_error_{unit}'] > settings[f'boundary_{kind}_tolerance_{unit}']:
                reasons.append('initial_' + kind)
        if row['route_backtrack_m'] > settings['maximum_route_backtrack_m']:
            reasons.append('route_backtracking')
        if intent_direction is not None:
            advance = np.diff(points, axis=0) @ intent_direction
            row['axis_backtrack_m'] = float(np.maximum(-advance, 0.).sum())
            if row['axis_backtrack_m'] > settings.get('maximum_axis_backtrack_m', settings['maximum_route_backtrack_m']):
                reasons.append('axis_backtracking')
        row['rejection_reasons'] = reasons
    # Only a physically usable, non-reversing route can establish the distance reference.
    eligible = [r['length_m'] for r in measurements if not r['rejection_reasons']]
    shortest = reference_length_m if reference_length_m is not None else (min(eligible) if eligible else None)
    selected = []
    for index in sorted(range(len(measurements)), key=lambda i: measurements[i]['length_m']):
        row = measurements[index]
        row['detour_ratio'] = row['length_m'] / shortest if shortest is not None else None
        if shortest is not None and row['detour_ratio'] > settings['maximum_detour_ratio']:
            row['rejection_reasons'].append('excess_detour')
        # Compare geometry at equal normalized arc length: timing alone is not a new mode.
        points = geometry_samples(np.asarray(candidates[index]['position']),
                                  len(candidates[index]['path']))
        if not row['rejection_reasons']:
            for previous in selected:
                other = geometry_samples(np.asarray(candidates[previous]['position']), len(points))
                if np.sqrt(np.mean(np.sum((points - other)**2, axis=-1))) < settings['minimum_mode_separation_m']:
                    row['rejection_reasons'].append('duplicate_geometry')
                    break
        row['accepted'] = not row['rejection_reasons']
        if row['accepted']:
            selected.append(index)
    return selected
