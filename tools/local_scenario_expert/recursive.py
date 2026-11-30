"""Bounded recursive expert tree with independently replanned branch states."""
import argparse
from collections import defaultdict, deque
from contextlib import ExitStack
from functools import partial
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import multiprocessing
import signal
from pathlib import Path
import time
import numpy as np
import torch

from microfly.artifacts import map_write_group, save_json
from microfly.geometry import AnalyticDistanceField
from microfly.planner.route import evaluate_route
from tools.expert_posttraining.configuration import load, require_storage
from tools.expert_posttraining.planning import prepend_history
from tools.expert_behavior_pilot.states import cut_route
from tools.multimodal_navigation.attitude import HEADING_EPSILON, trajectory_attitude
from .collect import SceneSamplingExhausted, create_scene, sample_task
from .observation import solve_observation
from .retarget import retarget, validate as validate_retarget
from .geometry import segment_intersects
from .fixed_axis import continue_on_axis, first_crossing_window, initialize_axis, recovery_visit_schedule, straight_dwell, turn_visits
from .planar_coverage import Opening
from .passage import cruise_window, update_passage
from .prefix_rendering import tick
from .visits import validate, route_visits, bounded_children, bounded_axis_children
from . import perturbations
from .axis_recovery import post_pass_gaps
from .fixed_axis import axis_coordinates
from tools.expert_posttraining.clearance import sampling_body_clearance


def joined_history(history, route, end):
    """Append the actually visited prefix; never copy another branch's future."""
    prefix = cut_route(route, 0., end)
    durations = history['durations_s'] + prefix['durations_s']
    return dict(coefficients=history['coefficients'] + prefix['coefficients'],
                durations_s=durations, duration_s=float(np.cumsum(durations)[-1]))


def solve_node(config_path, node):
    path, config, runtime, output, *_ = load(config_path)
    from tools.teacher_training.reconstruction import ReconstructionQuality
    torch.set_num_threads(config['rendering']['cpu_threads_per_worker'])
    quality = ReconstructionQuality({'sequence_config': (path.parent / config['dataset']['sequence']).resolve()}, runtime, 2)
    source = output / 'maps/local-000/scene.json'
    scene = json.loads(source.read_text())
    return solve_map_node(path, config, output, source, scene, quality, node)


def solve_map_node(path, config, output, source, scene, quality, node):
    folder = output / 'nodes' / f"{node['id']:04d}"
    began = time.monotonic()
    pool, labels, selection = solve_observation(path, config, source, scene, node['task'], folder, quality, node['id'])
    routes_only = config['dataset'].get('collection_stage') == 'routes'
    training_labels = selection.get('labels', [])
    history = node['history']
    if history is None and pool['candidates']:
        # All root candidates share exactly the same starting P/V/A.
        history = cut_route(prepend_history(pool['candidates'][0], config['local_collection']['history_s']),
                            0., config['local_collection']['history_s'])
    record = None
    if history is not None:
        save_json(folder / 'history-route.json', history)
        hz = config['local_collection']['visual_hz']
        if 'passage_phase' in node['task'] or 'fixed_axis' in config:
            period = 1 / hz
            times = np.arange(tick(history['duration_s'], period) + 1) * period
        else:
            frame = int(np.floor(history['duration_s'] * hz))
            offsets = np.arange(frame + 1) / hz
            times = history['duration_s'] - offsets[offsets <= history['duration_s']][::-1]
        frame = len(times)-1
        states = evaluate_route(history['coefficients'], history['durations_s'], np.minimum(times, history['duration_s']))
        rotations, _, _ = trajectory_attitude(states, times, node['history_goal'], config['attitude'],
                                               quality.envelope.dynamics['gravity_mps2'], HEADING_EPSILON)
        np.savez_compressed(folder / 'visual-states.npz', time_s=times,
                            position_world_m=states['position'], world_from_body=rotations)
        record = dict(id=str(folder.relative_to(output)), directory=str(folder), scene_file=str(source),
            task=node['task'], history_route_file=str(folder / 'history-route.json'),
            visual_states_file=str(folder / 'visual-states.npz'), frame_index=frame,
            history_start_frame=frame-round(config['local_collection']['history_s']*hz),
            observation_time_s=history['duration_s'], sample_period_s=1/hz,
            label_count=len(labels), selected_label_count=len(training_labels),
            node_id=node['id'], parent_id=node['parent_id'], depth=node['depth'], root_id=node['root_id'],
            goal_transition=node.get('goal_transition'),history_goal=node['history_goal'],
            noise_seed=int(np.random.default_rng([config['local_collection']['seed'], node['id']]).integers(0, 2**31-1)),
            collection_stage='routes' if routes_only else 'combined')
        if not routes_only:
            record['label_source'] = 'fresh_planning_same_state_and_branch_history'
        save_json(folder / 'record.json', record)
    label_indices = selection.get('selected_candidate_indices', [])
    visit_indices = selection.get('visit_candidate_indices', label_indices)
    selected = [pool['candidates'][i] for i in visit_indices]
    opening = Opening.from_task(node['task'])
    if opening is not None:
        for route in selected:
            route['opening_crossing_s'] = opening.crossing_time(route)
    if 'passage_phase' in node['task']:
        for route, label in zip(selected, selection['labels'], strict=True):
            route['cruise_window'] = cruise_window(node['task'], label, config['quality'])
    result = dict(id=node['id'], parent_id=node['parent_id'], depth=node['depth'], root_id=node['root_id'],
        via=node['via'], task=node['task'], history_goal=node['history_goal'],goal_transition=node.get('goal_transition'),
        status='complete' if label_indices else 'route_without_label' if selected else 'no_valid_labels',
        raw_label_count=len(labels), selected_count=len(label_indices), elapsed_s=time.monotonic()-began,
        routes=[dict(candidate_index=i, position=r['position'], duration_s=r['duration_s'],
                     **({'opening_crossing_s': r['opening_crossing_s']} if 'opening_crossing_s' in r else {}))
                for i, r in zip(visit_indices, selected, strict=True)],
        labels=[dict(position=l['position'], duration_s=l['duration_s'], quality=l['quality']) for l in training_labels],
        decisions=[d for d in selection['decisions'] if d['selected']],
        failure_summary=dict(planning=[a for a in pool['attempts'] if a['return_code'] != 0],
                             label_rejections=[] if routes_only else json.loads((folder / 'labels.json').read_text())['rejected'])
                        if not (visit_indices if routes_only else label_indices) else None,
        history_position=states['position'].tolist() if history is not None else [],
        history_duration_s=history['duration_s'] if history else None)
    if 'free_axis_path' in selection:
        result['free_axis_path'] = selection['free_axis_path']
        if 'side_search_section' in selection:
            result['side_search_section'] = selection['side_search_section']
        result['continues_axis'] = node['continues_axis']
        result['axis_recovered'] = (history is not None and 'side_search_section' not in selection
                                    and bool(straight_dwell(states, node['task'], config)[-1]))
    if routes_only:
        result['status'] = 'routes_available' if selected else 'no_valid_route'
        result['admitted_route_count'] = len(pool['selected'])
    save_json(folder / 'node.json', result, indent=None)
    return result, record, history, selected


def branch_visits(route, parent, branch, arc, config, hz, minimum):
    settings = config['recursive_collection']
    fixed_axis = 'fixed_axis' in config
    if not fixed_axis:
        return [(stamp, fraction, False) for stamp, fraction in route_visits(route, settings, hz, minimum)]
    exploring = parent['depth'] < settings['max_depth']
    carries_axis = parent['continues_axis'] and (parent['parent_id'] is None or branch == 0)
    if parent['task'].get('requested_motion') in ('empty_straight', 'visible_straight'):
        carries_axis = False
    visits = dict(route_visits(route, settings, hz, 0.)) if exploring else {}
    last_frame = int(np.floor(route['duration_s'] * hz))
    handoff = last_frame / hz
    if carries_axis and parent['free_axis_path'] and not parent['task']['axis_crossing_pending']:
        times = np.arange(last_frame+1) / hz
        states = evaluate_route(route['coefficients'], route['durations_s'], np.minimum(times, route['duration_s']))
        recovered = np.flatnonzero(straight_dwell(states, parent['task'], config))
        if len(recovered):
            handoff = times[recovered[0]]
            visits = {stamp: fraction for stamp, fraction in visits.items() if stamp <= handoff}
    if carries_axis and 0 < handoff <= route['duration_s'] and arc[-1] > 0:
        visits[handoff] = float(np.interp(handoff, route['time_s'], arc)/arc[-1])
    return [(float(stamp), fraction, carries_axis and bool(stamp == handoff))
            for stamp, fraction in sorted(visits.items())]


def child_states(parent, history, routes, config, scene, margin, *, quality=None, directory=None):
    """Visit selected routes; each child is subsequently planned from its own P/V/A."""
    hz = config['local_collection']['visual_hz']
    minimum, maximum = config['dataset']['duration_range_s']
    progress_retarget = (config.get('retarget', {}).get('enabled', False)
                         and config['retarget'].get('trigger') == 'task_progress')
    passage = 'execution_fraction' in config['recursive_collection']
    fixed_axis = 'fixed_axis' in config
    disturbance = parent['task'].get('disturbance', {})
    displaced = disturbance.get('source') in perturbations.PHYSICAL
    elapsed = parent['task'].get('elapsed_since_root_s', 0.)
    for branch, reference in enumerate(routes):
        route = reference
        safe_until = route['duration_s']
        if displaced:
            route = perturbations.execution_route(reference, parent['task'], elapsed, config)
            safe_until = perturbations.certificate(route, quality, scene, directory, config)
            if safe_until <= 0:
                continue
            opening = Opening.from_task(parent['task'])
            if opening is not None:
                route['opening_crossing_s'] = opening.crossing_time(route)
        arc = np.r_[0., np.linalg.norm(np.diff(np.asarray(route['position']), axis=0), axis=1).cumsum()]
        route_length = float(arc[-1])
        recovery_stamps = set()
        completion_stamps = set()
        decision_stamps = set()
        opening_stamps = set()
        if passage:
            if route['cruise_window']:
                continue
            stamp = parent['task']['switch_s']
            visits = [(stamp, float(np.interp(stamp, route['time_s'], arc)/route_length), False)]
        else:
            visits = branch_visits(route, parent, branch, arc, config, hz, minimum)
            if fixed_axis and route_length > 0:
                handoff = next((stamp for stamp, _, carries in visits if carries), route['duration_s'])
                policy = config['fixed_axis']
                if policy.get('visit_post_pass_recovery'):
                    recovery, completion = recovery_visit_schedule(route, parent['task'], policy, hz)
                    recovery_stamps = {s for s in recovery if s <= handoff}
                    completion_stamps = {s for s in completion if s <= handoff}
                if parent['depth'] < config['recursive_collection']['max_depth']:
                    horizon = parent['task']['horizon_s']
                    if 'execution_prefix_s' in policy and 'side_search_section' in parent:
                        decision_stamps = turn_visits(route, parent['side_search_section'], horizon,
                            policy['execution_prefix_s'], hz, config['quality']['boundary_velocity_tolerance_mps'])
                    if route.get('opening_crossing_s') is not None:
                        opening_stamps = first_crossing_window(route['opening_crossing_s'], horizon, hz)
                scheduled = {s for s, _, _ in visits}
                for stamp in (recovery_stamps | completion_stamps | decision_stamps | opening_stamps) - scheduled:
                    if stamp > handoff:
                        continue
                    fraction = float(np.interp(stamp, route['time_s'], arc) / route_length)
                    visits.append((stamp, fraction, False))
                visits.sort()
        for visit_index, (stamp, fraction, carries_axis) in enumerate(visits):
            if stamp > safe_until:
                continue
            remaining = route['duration_s'] - stamp
            state = evaluate_route(route['coefficients'], route['durations_s'], np.array([stamp]))
            task = dict(parent['task'], **{key: state[name][0].tolist() for key, name in
                [('start', 'position'), ('velocity', 'velocity'), ('acceleration', 'acceleration')]})
            if disturbance:
                task['elapsed_since_root_s'] = elapsed + stamp
            if displaced:
                ideal = evaluate_route(reference['coefficients'], reference['durations_s'],
                                       [min(stamp, reference['duration_s'])])
                task['physical_delta_world'] = [(state[k][0] - ideal[k][0]).tolist()
                                                for k in ('position', 'velocity')]
            if task.get('requested_motion') == 'natural_recovery':
                station, error, lateral = axis_coordinates(task)
                in_gap = any(lo < station < hi for lo, hi in post_pass_gaps(task))
                if in_gap and abs(error) > config['fixed_axis']['axis_band_m'] and error*lateral < 0:
                    recovery_stamps.add(stamp)
            delta = np.asarray(task['goal']) - task['start']
            distance = np.linalg.norm(delta)
            if passage:
                update_passage(task, parent['depth']+1, config, scene, margin)
            elif fixed_axis:
                continue_on_axis(task, config)
            elif distance <= config['recursive_collection']['arrival_radius_m'] and not progress_retarget:
                continue
            elif distance > np.finfo(float).eps:
                task['direction'] = (delta / distance).tolist()
            yield dict(parent_id=parent['id'], depth=parent['depth']+1, root_id=parent['root_id'], task=task,
                history_source=history, route_source=route, history_goal=parent['history_goal'],
                continues_axis=carries_axis, horizon_upper_s=maximum if passage or fixed_axis else min(maximum, remaining),
                via=dict(branch=branch, candidate_index=parent['routes'][branch]['candidate_index'], visit_index=visit_index,
                         recovery_visit=stamp in recovery_stamps or stamp in completion_stamps,
                         return_completion_visit=stamp in completion_stamps,
                         opening_approach_visit=stamp in opening_stamps,
                         turn_decision_visit=stamp in decision_stamps,
                         actual_arc_fraction=fraction, actual_arc_length_m=fraction*route_length,
                         route_length_m=route_length, route_time_s=stamp))


def collect(config_path, *, executor=None, stopped=None, local_nodes=False, group_node_writes=False):
    """Collect one tree, optionally sharing a bounded planning pool with other maps."""
    path, config, runtime, output, *_ = load(config_path)
    from tools.teacher_training.reconstruction import ReconstructionQuality
    settings = config['recursive_collection']
    validate(settings, config['local_collection']['visual_hz'])
    passage = 'execution_fraction' in settings
    fixed_axis = 'fixed_axis' in config
    if fixed_axis and (passage or config.get('retarget', {}).get('enabled')
                       or config['route_planning']['motion_space'] != 'horizontal'
                       or settings.get('budget_policy') != 'balanced_roots_and_depths'):
        raise ValueError('Fixed-axis sampling requires a horizontal axis, independent root budgets and spatial or temporal visits.')
    if passage:
        h = config['dataset']['horizon_s']
        if (config['dataset']['duration_range_s'] != [h, h] or config.get('retarget', {}).get('enabled')
                or config['route_planning']['motion_space'] != 'horizontal'):
            raise ValueError('Fixed-direction passages require fixed-time horizontal labels and fixed intent.')
        hz = config['local_collection']['visual_hz']
        if config['pilot']['future_route_time_s'] < h:
            raise ValueError('The through-goal must support at least one complete label.')
        if h * settings['execution_fraction'] * hz < 1 or np.ceil(h * settings['execution_fraction'] * hz) / hz > h:
            raise ValueError('The switch must lie inside the available label on the visual clock.')
    if config.get('retarget', {}).get('enabled', False):
        validate_retarget(config['retarget'])
    require_storage(config, output)
    output.mkdir(parents=True, exist_ok=True)
    def should_stop():
        return (output/'STOP').exists() or (stopped is not None and stopped())
    if (output / 'tree.json').exists():
        raise FileExistsError('Use a new collection output; an existing tree is never overwritten')
    save_json(output / 'configuration.json', config)
    scene = create_scene(config, 0)
    source = output / 'maps/local-000/scene.json'
    source.parent.mkdir(parents=True, exist_ok=True)
    save_json(source, scene)
    quality = ReconstructionQuality({'sequence_config': (path.parent / config['dataset']['sequence']).resolve()}, runtime, 2)
    sampling_clearance = sampling_body_clearance(path, config, quality.radius)
    field = AnalyticDistanceField(scene['geometry'], scene['lower_m'], scene['upper_m'], enforce_bounds=True)
    task_seed=config['local_collection'].get('task_seed',config['local_collection']['seed'])
    rng = np.random.default_rng(task_seed)
    pending = []
    for root_id in range(settings.get('root_tasks', 1)):
        if 'root_speeds_mps' in settings:
            speed = settings['root_speeds_mps'][root_id]
        elif 'speed_mps' in settings:
            speed = settings['speed_mps']
        else:
            # Match the local collector's continuous speed distribution.
            speed = float(rng.uniform(*config['quota']['speed_bands_mps'][0]))
        request = settings['root_requests'][root_id] if 'root_requests' in settings else None
        if request is not None and 'pattern' in request:
            avoid = request['pattern'] != 'straight'
        else:
            avoid = root_id < round(settings['root_tasks'] * config['local_collection']['avoid_fraction'])
        prepare = None
        disturbance = config.get('fixed_axis', {}).get('perturbation')
        if disturbance is not None:
            episode = perturbations.sample_episode(disturbance, request['source'], speed, rng)
            prepare = partial(perturbations.prepare_episode, episode=episode, settings=disturbance,
                              quality=quality, scene=scene, directory=source.parent, config=config)
        task = sample_task(config, scene, field, speed, avoid, quality.radius, rng, sampling_clearance,
                           request=request, prepare_start=prepare)
        if task is None:
            raise SceneSamplingExhausted(f'No feasible root {root_id} at {speed:g} m/s within the map sampling budget')
        task['horizon_s'] = float(rng.uniform(*config['dataset']['duration_range_s']))
        if request is not None and 'requested_motion' in request:
            task['requested_motion'] = request['requested_motion']
        task.setdefault('intent_origin', task['start'])
        if passage:
            task['intent_goal'] = task['goal']
            task['source_category'] = ('avoid' if avoid else 'visible_straight' if scene['geometry'] else 'empty_straight')
            update_passage(task, 0, config, scene, quality.radius + sampling_clearance)
        elif fixed_axis:
            task['intent_goal'] = task['goal']
            initialize_axis(task, scene, config, quality.radius + sampling_clearance)
        task['avoidance_required'] = segment_intersects(scene, task['start'], task['goal'])
        pending.append(dict(id=root_id, root_id=root_id, parent_id=None, depth=0, via=None, task=task, history=None,
                            continues_axis=fixed_axis, history_goal=task.get('intent_goal', task['goal'])))
    tree = dict(status='collecting', scene=scene, roots=[dict(id=n['id'], task=n['task']) for n in pending],
                task=pending[0]['task'], nodes=[], settings=settings,
                collection_stage=config['dataset'].get('collection_stage', 'combined'),
                training_started=False, history_kind=('speed-matched tracking residuals on visited expert routes'
                    if 'perturbation' in config.get('fixed_axis', {}) else 'continuous expert PVA; no tracking simulation'),
                depth_rendered=False, features_computed=False, history_s=config['local_collection']['history_s'],
                finished_branches=[])
    records = []
    next_id = len(pending)
    began = time.monotonic()
    last_published = None

    def publish(*, force=False):
        nonlocal last_published
        now = time.monotonic()
        tree['elapsed_s'] = now-began
        if not force and last_published is not None and now-last_published < config['local_collection']['monitor_period_s']:
            return
        tree['nodes'].sort(key=lambda n: n['id'])
        tree['selected_labels'] = sum(n['selected_count'] for n in tree['nodes'])
        tree['raw_labels'] = sum(n['raw_label_count'] for n in tree['nodes'])
        tree['selected_routes'] = sum(len(n['routes']) for n in tree['nodes'])
        save_json(output / 'tree.json', tree, indent=None)
        save_json(output / 'report.json', dict(status=tree['status'], observations=records,
            tasks=[], benchmarks=[], training_started=False, elapsed_s=tree['elapsed_s']))
        last_published = now

    # Root/depth budgets are independent, so a slow root need not hold up
    # another root's next level. Non-partitioned budgets retain a global barrier.
    independent_roots = settings.get('budget_policy') == 'balanced_roots_and_depths'
    child_counts = defaultdict(int)
    def expand(children):
        nonlocal next_id
        # Resolve task intent before classification or budget selection. Each visited
        # physical state has its own seed, independent of pruning and completion order.
        eligible = []
        for node in sorted(children, key=lambda n: (n['parent_id'], n['via']['branch'], n['via']['route_time_s'])):
            frame = round(node['via']['route_time_s'] * config['local_collection']['visual_hz'])
            node_rng = np.random.default_rng([task_seed, node['parent_id'], node['via']['branch'], frame])
            if config.get('retarget', {}).get('enabled', False):
                node['task'], node['goal_transition'] = retarget(
                    node['task'], scene, field, quality.radius, config['retarget'],
                    sampling_clearance, node_rng, settings['arrival_radius_m'])
                if node['goal_transition']['changed']:
                    node['horizon_upper_s'] = config['dataset']['duration_range_s'][1]
                elif (config['retarget'].get('trigger') == 'task_progress'
                      and np.linalg.norm(np.asarray(node['task']['goal'])-node['task']['start']) <= settings['arrival_radius_m']):
                    tree['finished_branches'].append(dict(parent_id=node['parent_id'],
                        root_id=node['root_id'], via=node['via'], task=node['task'],
                        goal_transition=node['goal_transition'], reason='arrived_without_next_target'))
                    continue
            node['task']['avoidance_required'] = segment_intersects(scene, node['task']['start'], node['task']['goal'])
            node['task']['horizon_s'] = float(node_rng.uniform(
                config['dataset']['duration_range_s'][0], node.pop('horizon_upper_s')))
            eligible.append(node)
        selected = []
        avoid_fraction = config['local_collection']['avoid_fraction'] if settings.get('balance_visit_categories', False) else None
        if fixed_axis:
            chosen = list(bounded_axis_children(eligible, settings, tree['nodes']))
            continued = {(node['parent_id'], node['via']['branch']) for node in chosen if node['continues_axis']}
            for node in eligible:
                if node['continues_axis'] and (node['parent_id'], node['via']['branch']) not in continued:
                    tree['finished_branches'].append(dict(parent_id=node['parent_id'], root_id=node['root_id'],
                        via=node['via'], reason='continuation_budget_exhausted'))
        else:
            chosen = bounded_children(eligible, settings, tree['nodes'], avoid_fraction)
        for node in chosen:
            if independent_roots:
                root = node['root_id']
                node['id'] = len(tree['roots']) + root + len(tree['roots']) * child_counts[root]
                child_counts[root] += 1
            else:
                if next_id >= settings['max_nodes']:
                    break
                node['id'] = next_id
                next_id += 1
            node['history'] = joined_history(node.pop('history_source'), node.pop('route_source'), node['via']['route_time_s'])
            selected.append(node)
        return selected

    queues = {}
    remaining = {}
    children_by_group = defaultdict(list)
    ready = deque()

    def enqueue(group, nodes):
        if not nodes:
            return
        queues[group] = deque(nodes)
        remaining[group] = len(nodes)
        ready.append(group)

    initial = defaultdict(list)
    for node in pending:
        initial[node['root_id'] if independent_roots else None].append(node)
    for group, nodes in initial.items():
        enqueue(group, nodes)
    tree['scheduler'] = 'independent_root_levels' if independent_roots else 'global_levels'
    tree['node_id_scheme'] = 'root_interleaved' if independent_roots else 'breadth_first'
    publish(force=True)
    def next_node():
        group = ready.popleft()
        node = queues[group].popleft()
        if queues[group]:
            ready.append(group)
        return group, node

    with ExitStack() as resources:
        if local_nodes:
            torch.set_num_threads(config['rendering']['cpu_threads_per_worker'])
            if group_node_writes:
                resources.enter_context(map_write_group(output/'nodes'))
        elif executor is None:
            executor = resources.enter_context(ProcessPoolExecutor(max_workers=settings['workers'],
                                                mp_context=multiprocessing.get_context('spawn')))
        futures = {}
        while (ready or futures) and not should_stop():
            if local_nodes:
                group, node = next_node()
                results = [(group, solve_map_node(path, config, output, source, scene, quality, node))]
            else:
                while ready and len(futures) < settings['workers']:
                    group, node = next_node()
                    futures[executor.submit(solve_node, path, node)] = group
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                results = [(futures.pop(future), future.result()) for future in completed]
            for group, (result, record, history, routes) in results:
                tree['nodes'].append(result)
                if record is not None:
                    records.append(record)
                explore = result['depth'] < settings['max_depth']
                advance = fixed_axis and result['continues_axis']
                straight_visits = result['task'].get('requested_motion') in ('empty_straight', 'visible_straight')
                if advance and result['axis_recovered'] and not straight_visits:
                    tree['finished_branches'].append(dict(node_id=result['id'], root_id=result['root_id'],
                        reason='straight_recovered'))
                elif (explore or advance) and history is not None and routes:
                    visits = list(child_states(result, history, routes, config, scene, quality.radius + sampling_clearance,
                                               quality=quality, directory=source.parent))
                    children_by_group[group].extend(visits)
                    if advance and not any(node['continues_axis'] for node in visits):
                        tree['finished_branches'].append(dict(node_id=result['id'], root_id=result['root_id'],
                            reason='no_forward_handoff'))
                elif advance:
                    tree['finished_branches'].append(dict(node_id=result['id'], root_id=result['root_id'],
                        reason='no_valid_route'))
                remaining[group] -= 1
                if remaining[group] == 0 and not should_stop():
                    enqueue(group, expand(children_by_group.pop(group, [])))
                publish()
                progress = dict(map=output.name, node=result['id'], depth=result['depth'],
                                completed=len(tree['nodes']), elapsed_s=tree['elapsed_s'])
                if tree['collection_stage'] == 'routes':
                    progress['routes'] = len(result['routes'])
                else:
                    progress['labels'] = result['selected_count']
                print(json.dumps(progress), flush=True)
        # Workers already executing own their node artifacts. A stopped tree is
        # marked incomplete and never exported as a completed map.
        for future in futures:
            future.cancel()
        if futures:
            wait(futures)
    tree['status'] = 'paused' if should_stop() else 'complete'
    publish(force=True)
    count_key = 'selected_routes' if tree['collection_stage'] == 'routes' else 'selected_labels'
    print(json.dumps(dict(status=tree['status'], nodes=len(tree['nodes']), elapsed_s=tree['elapsed_s'],
                          **{count_key: tree[count_key]})), flush=True)
    return output / 'tree.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    output = load(args.config)[3]
    output.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: (output/'STOP').touch())
    collect(args.config)


if __name__ == '__main__':
    main()
