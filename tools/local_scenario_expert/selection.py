"""Choose a bounded quality/diversity set from already admitted labels."""
from functools import cache
from itertools import combinations
import numpy as np
from scipy.stats import rankdata

from microfly.planner.route import evaluate_route
from tools.expert_posttraining.route_selection import geometry_samples
from .planar_coverage import Opening


def winding_difference(first, second, centers):
    """Obstacle winding of the closed planar loop between common-endpoint routes."""
    loop = np.vstack((first[:, :2], second[::-1, :2], first[:1, :2]))
    relative = loop[:, None, :] - centers[None, :, :]
    angles = np.arctan2(relative[..., 1], relative[..., 0])
    turn = np.arctan2(np.sin(np.diff(angles, axis=0)), np.cos(np.diff(angles, axis=0)))
    return np.rint(turn.sum(axis=0) / (2 * np.pi)).astype(int)


def distinct_pair(order, rows, comparison_shapes, routes, centers, pool, config, scope, labels):
    """Search every pair: a central high-quality curve can overlap both distinct sides."""
    separation = config['quality']['minimum_mode_separation_m']
    tolerance = config['quality']['boundary_position_tolerance_m']
    fixed_axis_prefix = 'execution_prefix_s' in config.get('fixed_axis', {})

    @cache
    def lateral_label(i):
        # Use exactly the teacher times and P/V/A exported for supervision.
        direction = pool['task']['direction']
        left = np.asarray([-direction[1], direction[0], 0.])
        candidate = pool['candidates'][rows[i]['candidate_index']]
        label = labels[i]
        truth = evaluate_route(candidate['coefficients'], candidate['durations_s'], label['time_s'])
        fields = ('position', 'velocity', 'acceleration')
        teacher = np.column_stack([truth[key] @ left for key in fields])
        decoded = np.column_stack([np.asarray(label[key]) @ left for key in fields])
        fit_error = np.sqrt(np.mean((teacher - decoded) ** 2, axis=0))
        return teacher, fit_error

    def rank(i):
        # Free-position recovery satisfies the command at handoff if it passed admission.
        analytic = pool['candidates'][rows[i]['candidate_index']]['frontend'] == 'free_position_velocity_recovery'
        return (not analytic, rows[i]['quality_mean_rank'], rows[i]['candidate_index'])
    pairs = []
    for i, j in combinations(sorted(order, key=rank), 2):
        distance = float(np.sqrt(np.mean(np.sum((comparison_shapes[i]-comparison_shapes[j])**2, axis=1))))
        sides = {rows[k].get('axis_passing_side') for k in (i, j)}
        opposite = sides == {-1, 1}
        if distance < separation:
            if not (fixed_axis_prefix and opposite):
                continue
            if scope == 'label':
                first, first_error = lateral_label(i)
                second, second_error = lateral_label(j)
                limits = [tolerance, config['quality']['boundary_velocity_tolerance_mps'],
                          config['quality']['boundary_acceleration_tolerance_mps2']]
                difference = np.sqrt(np.mean((first - second) ** 2, axis=0))
                if not np.any(difference > first_error + second_error + limits):
                    continue
        common_end = np.linalg.norm(routes[i][-1] - routes[j][-1]) <= tolerance
        winding = common_end and np.any(winding_difference(routes[i], routes[j], centers))
        reason = ('opposite_passage_sides' if opposite else 'different_obstacle_winding' if winding
                  else 'different_full_route_geometry' if scope == 'route' else 'distinct_supervised_geometry')
        crosses_opening = rows[i].get('crosses_designated_opening') or rows[j].get('crosses_designated_opening')
        pairs.append(((not crosses_opening, not opposite, not winding, rank(i), rank(j)), i, j, distance, reason))
    if not pairs:
        return [min(order, key=lambda i: (not rows[i].get('crosses_designated_opening'), rank(i)))]
    _, i, j, distance, reason = min(pairs)
    rows[j].update({f'minimum_{scope}_separation_m': distance, 'selection_reason': reason})
    return [i, j]


def select_labels(pool, labels, scene, config):
    return rank_geometry(pool, labels, scene, config, 'label')


def select_full_routes(pool, scene, config):
    routes = [dict(candidate_index=i, position=pool['candidates'][i]['position'],
                   quality=pool['measurements'][i]) for i in pool['selected']]
    result = rank_geometry(pool, routes, scene, config, 'route')
    return dict(visit_candidate_indices=result['selected_candidate_indices'], decisions=result['decisions'])


def rank_geometry(pool, labels, scene, config, scope):
    """Rank admitted candidates, comparing geometry over the chosen physical horizon."""
    settings = config['candidate_selection']
    limit = config['expert']['candidate_count']
    if config['route_planning']['motion_space'] != 'horizontal':
        raise ValueError('Planar candidate selection requires horizontal expert routes')
    if limit < 1:
        raise ValueError('Candidate count must be positive')
    rows, routes, shapes, label_shapes = [], [], [], []
    opening = Opening.on_current_leg(pool['task'], config) if scope == 'route' and 'fixed_axis' in config else None
    for label in labels:
        index = label['candidate_index']
        route, measured = pool['candidates'][index], pool['measurements'][index]
        positions = np.asarray(route['position'])
        acceleration = np.asarray(route['acceleration'])
        times = np.asarray(route['time_s'])
        jerk = np.gradient(acceleration, times, axis=0)
        # Equal-time quadrature; route duration is not used to favor slow paths.
        jerk_mean_square = np.trapezoid((jerk * jerk).sum(axis=1), times) / (times[-1] - times[0])
        metrics = dict(clearance_m=min(measured['clearance_bound_m'], label['quality']['clearance_bound_m']),
            peak_acceleration_mps2=float(np.linalg.norm(acceleration, axis=1).max()),
            jerk_mean_square=float(jerk_mean_square), length_m=measured['length_m'])
        if 'fixed_axis' in config:
            direction = np.asarray(pool['task']['direction'])
            metrics['axis_backtrack_m'] = float(np.maximum(-np.diff(positions, axis=0) @ direction, 0.).sum())
            metrics['terminal_velocity_error_mps'] = float(np.linalg.norm(
                np.asarray(route['velocity'][-1]) - pool['task']['speed'] * direction))
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError('Nonfinite candidate selection metrics')
        rows.append(dict(candidate_index=index, metrics=metrics))
        if opening is not None:
            rows[-1]['crosses_designated_opening'] = opening.crossing_time(route) is not None
        if 'axis_passing_side' in route:
            rows[-1]['axis_passing_side'] = route['axis_passing_side']
        routes.append(positions)
        shapes.append(geometry_samples(positions, config['dataset']['trajectory_sample_count']))
        if settings.get('distinct_labels_only', False):
            label_shapes.append(shapes[-1] if scope == 'route' else geometry_samples(
                np.asarray(label['position']), config['dataset']['trajectory_sample_count']))
    if not rows:
        return dict(labels=[], selected_candidate_indices=[], valid_mask=[False] * limit, decisions=[])
    # Ordinal ranks combine units without introducing physical-unit loss weights.
    ranks = []
    for name in settings['quality_metrics']:
        values = np.array([r['metrics'][name] for r in rows])
        ranks.append(rankdata(-values if name == 'clearance_m' else values, method='average'))
    scores = np.mean(ranks, axis=0)
    order = sorted(range(len(rows)), key=lambda i: (scores[i], rows[i]['candidate_index']))
    for i, score in enumerate(scores):
        rows[i]['quality_mean_rank'] = float(score)
        rows[i]['selected'] = False
    centers = np.array([np.asarray(g['pose'])[:2, 3] for g in scene['geometry']]).reshape(-1, 2)
    if label_shapes:
        if limit != 2:
            raise ValueError('Distinct-pair selection requires two output slots.')
        selected = distinct_pair(order, rows, label_shapes, routes, centers, pool, config, scope, labels)
        for i in selected:
            rows[i]['selected'] = True
        rows[selected[0]]['selection_reason'] = 'best_quality_rank' if scope == 'route' else 'preferred_admitted_label'
    else:
        selected = [order[0]]
        rows[selected[0]].update(selected=True, selection_reason='best_quality_rank')
    while not label_shapes and len(selected) < min(limit, len(rows)):
        remaining = [i for i in order if i not in selected]
        groups = {0: [], 1: [], 2: []}
        for i in remaining:
            differences = [winding_difference(routes[j], routes[i], centers) for j in selected]
            separations = [float(np.sqrt(np.mean(np.sum((shapes[j] - shapes[i]) ** 2, axis=1)))) for j in selected]
            different_winding = all(np.any(d) for d in differences)
            different_geometry = min(separations) >= config['quality']['minimum_mode_separation_m']
            priority = 0 if different_winding else (1 if different_geometry else 2)
            rows[i].update(winding_difference=[d.tolist() for d in differences],
                           minimum_route_separation_m=min(separations), diversity_priority=priority)
            groups[priority].append(i)
        priority = next(p for p in groups if groups[p])
        chosen = groups[priority][0]
        selected.append(chosen)
        rows[chosen].update(selected=True, selection_reason=(
            'different_obstacle_winding', 'different_full_route_geometry', 'same_mode_quality_fallback')[priority])
    return dict(labels=[labels[i] for i in selected],
        selected_candidate_indices=[rows[i]['candidate_index'] for i in selected],
        valid_mask=[i < len(selected) for i in range(limit)], decisions=rows,
        policy=settings, mode_note='Planar obstacle winding and full-route geometry; short prefixes may coincide')
