"""One independent expert request and its admitted, bounded label set."""
from dataclasses import asdict

from microfly.artifacts import save_json
from tools.expert_posttraining.planning import quality_data
from tools.expert_posttraining.route_pool import plan_pool
from tools.expert_behavior_pilot.labels import measure_pool, build_labels
from .selection import select_full_routes, select_labels
from .passage import recovery_candidate
from .fixed_axis import free_axis_candidate, passage_proposals, pending_side_gate, recovery_side_gate


def admitted_pool(candidates, task, quality, data, config):
    _, measurements = measure_pool(candidates, task, quality, data, config)
    indices = [i for i, row in enumerate(measurements)
               if not set(row['rejection_reasons']) - {'duplicate_geometry'}]
    return dict(task=task, candidates=candidates, measurements=measurements, selected=indices)


def solve_observation(path, config, scene_file, scene, task, folder, quality, request_index, map_index=0):
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / 'scene.json').exists():
        (folder / 'scene.json').symlink_to(scene_file)
    data = quality_data({'id': scene['scene_id']}, folder, 1,
                        config['dataset']['trajectory_sample_count'])
    period = config['pilot']['sample_period_s']
    routes_only = config['dataset'].get('collection_stage') == 'routes'
    routes_first = routes_only or 'execution_prefix_s' in config.get('fixed_axis', {})
    labels, rejected = [], []
    attempts = []
    natural = None
    side_gate = None
    free_axis_path = False
    if 'fixed_axis' in config:
        candidate = free_axis_candidate(task, config)
        pool = admitted_pool([candidate] if task['axis_goal_available'] else [], task, quality, data, config)
        if not routes_first:
            labels, rejected = build_labels(pool['candidates'], pool['selected'], task, quality, data, config)
        natural = candidate if (pool['selected'] if routes_first else labels) else None
        side_gate = pending_side_gate(task) or recovery_side_gate(task, scene, candidate)
        free_axis_path = natural is not None and side_gate is None
        save_json(folder / 'free-axis-check.json', dict(admitted=natural is not None,
                  free_axis_path=free_axis_path, axis_goal_available=task['axis_goal_available'],
                  measurements=pool['measurements'], rejected=rejected))
    if not free_axis_path:
        candidates = []
        if task.get('axis_goal_available', True):
            candidates, attempts = plan_pool(path, config, scene_file, task, folder, map_index, request_index,
                ['grid_shortest'] + ['rrt'] * config['pilot']['rrt_attempts'],
                period, quality.envelope.dynamics['speed_limit_mps'], side_gate=side_gate,
                passages=passage_proposals(task, scene, side_gate, config))
        if natural is not None:
            candidates.append(natural)
        if task.get('passage_phase') in ('recovery', 'cruise'):
            candidates.append(recovery_candidate(task, period, config['pilot']['future_route_time_s']))
        if side_gate is not None:
            for candidate in candidates:
                crossing = side_gate.first_forward_crossing(candidate['coefficients'])
                candidate['axis_passing_side'] = 0
                if crossing is not None:
                    piece, fraction, side = crossing
                    durations = candidate['durations_s']
                    candidate['axis_passing_side'] = side
                    candidate['axis_crossing_time_s'] = float(sum(durations[:piece]) + fraction * durations[piece])
        pool = admitted_pool(candidates, task, quality, data, config)
        if not routes_first:
            labels, rejected = build_labels(candidates, pool['selected'], task, quality, data, config)
    pool['attempts'] = attempts
    save_json(folder / 'pool.json', pool, indent=None)
    if routes_first:
        full = select_full_routes(pool, scene, config)
        full['free_axis_path'] = free_axis_path
        if side_gate is not None:
            full['side_search_section'] = asdict(side_gate)
        save_json(folder / 'selected-routes.json', full)
        if routes_only:
            return pool, [], full
        labels, rejected = build_labels(pool['candidates'], full['visit_candidate_indices'], task, quality, data, config)
    selection = select_labels(pool, labels, scene, config)
    if side_gate is not None:
        selection['side_search_section'] = asdict(side_gate)
    if 'fixed_axis' in config:
        selection['free_axis_path'] = free_axis_path
        if routes_first:
            selection['visit_candidate_indices'] = full['visit_candidate_indices']
        elif not selection['selected_candidate_indices']:
            measured = pool['measurements']
            selection['visit_candidate_indices'] = sorted((i for i, row in enumerate(measured) if row['accepted']),
                key=lambda i: measured[i]['length_m'])[:config['expert']['candidate_count']]
        else:
            selection['visit_candidate_indices'] = selection['selected_candidate_indices']
    save_json(folder / 'labels.json', dict(labels=labels, rejected=rejected))
    save_json(folder / 'selected-labels.json', selection)
    return pool, labels, selection
