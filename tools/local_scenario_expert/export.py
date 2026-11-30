"""Commit recursive observations to the shared rendering/cache/training contract."""
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import shutil

import numpy as np

from microfly.artifacts import atomic_write, save_json
from microfly.planner.route import evaluate_route
from .axis_mix import straight_axis_windows
from .axis_recovery import MOTION_CONTRACT, primary_motion, return_motion
from .fixed_axis import axis_coordinates, comparable_return_delays
from .planar_coverage import PlanarCoverage, add_motion_counts
from .perturbations import observation_error
from .passage import forward_obstacles


def lateral_separation(pva, direction, rotation, speed, horizon, prefix):
    """Report the separation of both exported experts along the original axis normal."""
    left_body = np.array([-direction[1], direction[0], 0.]) @ rotation
    position, velocity = (pva[0, :2] - pva[1, :2]) @ left_body
    times = np.linspace(0., horizon, len(position))
    result = []
    for stamp in sorted({prefix, horizon}):
        distance = float(abs(np.interp(stamp, times, position)))
        speed_gap = float(abs(np.interp(stamp, times, velocity)))
        result.append(dict(time_s=stamp, position_m=distance, velocity_mps=speed_gap,
                           position_over_desired_travel=distance / (speed * stamp),
                           velocity_over_desired_speed=speed_gap / speed))
    return result


def publish_history(source, destination):
    """Publish the sealed tree's exact NPZ and keep either directory independently usable."""
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in (errno.EEXIST, errno.EXDEV, errno.ENOTSUP, errno.EPERM, errno.EMLINK):
            raise
        if error.errno != errno.EEXIST or not destination.samefile(source):
            with source.open('rb') as saved:
                atomic_write(destination, lambda stream: shutil.copyfileobj(saved, stream))
            return
    with source.open('rb') as saved:
        os.fsync(saved.fileno())


def commit_map(tree_output, destination, scene_id, remaining, horizon, sample_count, tolerances, *,
               axis_policy=None, label_provider=None, root_evidence=None, classify_straight=None):
    windows = map_observations(tree_output, destination, scene_id, remaining, horizon, sample_count, tolerances,
                               axis_policy, label_provider, root_evidence, classify_straight)
    # The main thread qualifies the next window while the writer commits the previous one.
    # Returning the sequence list waits for every observation, including any writer error.
    with ThreadPoolExecutor(max_workers=1) as writer:
        return list(writer.map(write_observation, windows))


def write_observation(window):
    target, history, arrays, record, sequence = window
    target.mkdir(exist_ok=True)
    publish_history(history, target/'states.npz')
    atomic_write(target/'labels.npz', lambda stream: np.savez_compressed(stream, **arrays))
    save_json(target/'record.json', record)
    return sequence


def map_observations(tree_output, destination, scene_id, remaining, horizon, sample_count, tolerances,
                     axis_policy, label_provider, root_evidence, classify_straight):
    tree_output, destination = Path(tree_output), Path(destination)
    tree = json.loads((tree_output/'tree.json').read_text())
    if tree['status'] != 'complete':
        raise ValueError('Only a completed recursive tree can be committed.')
    directory = destination/'maps'/scene_id
    directory.mkdir(parents=True, exist_ok=True)
    scene = dict(tree['scene'], scene_id=scene_id)
    save_json(directory/'scene.json', scene)
    obstacle_history = {}
    axis_obstacles = {}
    coverage = None
    roots = tree.get('roots', [])
    if axis_policy is not None and roots and all(
            (r['task'].get('sampling') or {}).get('policy') == 'planar_passage' for r in roots):
        coverage = PlanarCoverage(scene_id, roots, tolerances['boundary_position_tolerance_m'])
    remaining = None if remaining is None else dict(remaining)
    label_times = np.linspace(0., horizon, sample_count)
    for node in tree['nodes']:
        if remaining is not None and not any(remaining.values()):
            break
        category = ('avoid' if node['task']['avoidance_required'] else
                    'visible_straight' if scene['geometry'] else 'empty_straight')
        category = node['task'].get('source_category', category)
        source = tree_output/'nodes'/f"{node['id']:04d}"
        bypass = False
        if axis_policy is not None:
            parent = node['parent_id']
            bypass = 'side_search_section' in node
            if not bypass and not node['free_axis_path']:
                decision = 'selected-routes.json' if tree.get('collection_stage') == 'routes' else 'selected-labels.json'
                bypass = 'side_search_section' in json.loads((source/decision).read_text())
            obstacle_history[node['id']] = (parent is not None and obstacle_history[parent]) or bypass or (
                node['task']['avoidance_required'] and not node['free_axis_path'])
        if remaining is not None and remaining[category] <= 0:
            continue
        if label_provider is not None and not node['routes']:
            continue
        pool = json.loads((source/'pool.json').read_text())
        selection = (label_provider(source, node, pool) if label_provider is not None
                     else json.loads((source/'selected-labels.json').read_text()))
        labels = selection['labels']
        coverage_fields = coverage.observe(node, pool, selection, horizon) if coverage is not None else {}
        if not labels:
            continue
        record = json.loads((source/'record.json').read_text())
        with np.load(source/'visual-states.npz') as archive:
            states = {key: archive[key] for key in archive.files}
        time = states['time_s']
        clock_tolerance = np.finfo(time.dtype).eps**.5 * max(1., float(time[-1]))
        if not np.allclose(np.diff(time), record['sample_period_s'], rtol=0, atol=clock_tolerance):
            raise ValueError('History must use a regular physical visual clock.')
        target = directory/f"observation-{node['id']:04d}"
        arrays, output_record, sequence = observation_label(
            node=node, pool=pool, selection=selection, frame=len(time)-1, rotation=states['world_from_body'][-1],
            exposure_position=states['position_world_m'][-1], horizon=horizon, label_times=label_times,
            tolerances=tolerances, axis_policy=axis_policy, coverage_fields=coverage_fields,
            encountered=obstacle_history.get(node['id'], False), bypass=bypass,
            category=category, classify_straight=classify_straight,
            source=source, record=record, target=target, destination=destination, scene=scene,
            scene_id=scene_id, axis_obstacles=axis_obstacles)
        if coverage is not None:
            add_motion_counts(coverage.roots[node['root_id']]['exported_motion'], sequence)
        yield target, source/'visual-states.npz', arrays, output_record, sequence
        if remaining is not None:
            remaining[category] -= 1
    if coverage is not None and root_evidence is not None:
        root_evidence.extend(coverage.roots.values())


def observation_label(*, node, pool, selection, frame, rotation, exposure_position, horizon, label_times,
                      tolerances, axis_policy, coverage_fields, encountered, bypass, category, classify_straight,
                      source, record, target, destination, scene, scene_id, axis_obstacles):
    """Express audited expert splines and measured conditions at exactly one camera exposure."""
    labels = selection['labels']
    sample_count = len(label_times)
    task = node['task']
    origin = np.asarray(task['start'])
    if not np.allclose(exposure_position, origin, rtol=0, atol=tolerances['boundary_position_tolerance_m']):
        raise ValueError('Visual history endpoint differs from supervised state.')
    pva = np.zeros((2, 3, sample_count, 3))
    mask = np.zeros(2, dtype=bool)
    durations = np.zeros(2)
    expert_motion = []
    for index, label in enumerate(labels):
        if label['duration_s'] != horizon:
            raise ValueError('Variable-time label cannot enter fixed-time dataset.')
        route = pool['candidates'][label['candidate_index']]
        truth = evaluate_route(route['coefficients'], route['durations_s'], label_times)
        if axis_policy is not None:
            motion = return_motion(truth, label_times, task, axis_policy, tolerances)
            full = return_motion(route, np.asarray(route['time_s']), task, axis_policy, tolerances)
            expert_motion.append(dict(motion, full_route_settled=full['settled']))
        pva[index] = np.stack([(truth[k]-(origin if k == 'position' else 0))@rotation
                               for k in ('position', 'velocity', 'acceleration')])
        for key, expected, tolerance in (('position', origin, 'boundary_position_tolerance_m'),
                ('velocity', task['velocity'], 'boundary_velocity_tolerance_mps'),
                ('acceleration', task['acceleration'], 'boundary_acceleration_tolerance_mps2')):
            if not np.allclose(truth[key][0], expected, rtol=0, atol=tolerances[tolerance]):
                raise ValueError('Expert boundary and actual state disagree.')
        if not np.isfinite(pva[index]).all():
            raise ValueError('Nonfinite expert label.')
        mask[index], durations[index] = True, horizon
    # Naming remains compatible with the existing three-dimensional condition slot.
    # Its contract here is a unit direction, never an expert endpoint.
    direction = np.asarray(task['direction'])@rotation
    if not np.isclose(np.linalg.norm(direction), 1.):
        raise ValueError('Direction input is not unit length.')
    arrays = dict(frame=np.array([frame]), origin_world_m=origin[None], world_from_body=rotation[None],
        goal_body_m=direction[None], desired_speed_mps=np.array([[task['speed']]]),
        velocity_body_mps=(np.asarray(task['velocity'])@rotation)[None],
        acceleration_body_mps2=(np.asarray(task['acceleration'])@rotation)[None],
        expert_mask=mask[None], expert_duration_s=durations[None], expert_pva=pva[None],
        direction_line_sampled_clearance_m=np.array([-1. if task['avoidance_required'] else 1.]))
    identifier = f"{scene_id}/{target.name}"
    output_record = dict(schema='expert_posttraining_route_v1', id=identifier, scene_id=scene_id,
        family='local', band=0, labels=1, frames=frame+1, label_frames=[frame],
        horizon_s=horizon, sample_period_s=record['sample_period_s'], state_file='states.npz',
        depth_file='depth.npz', label_file='labels.npz', noise_seed=record['noise_seed'],
        source_node=str(source), expert_count=int(mask.sum()), input_contract='unit_task_direction',
        label_contract='fixed_time_two_quintic_paired_v1',
        avoidance_required=bool(task['avoidance_required']),
        quality=[label['quality'] for label in labels], **coverage_fields)
    if 'free_axis_path' in selection:
        free = selection['free_axis_path']
        if free and mask.sum() != 1:
            raise ValueError('A free-axis observation requires exactly one expert.')
        _, error, lateral_speed = axis_coordinates(task)
        arrays.update(direction_body=direction[None], cross_track_m=np.array([[error]]),
                      free_axis_path=np.array([free]))
        if axis_policy is not None:
            rotations = np.broadcast_to(rotation, (len(labels), *rotation.shape))
            straight = straight_axis_windows(pva[mask], rotations, task['direction'], [error], tolerances)
            crossing = any(t is not None for t in coverage_fields.get('opening_crossing_s', ()))
            motion_category = primary_motion(straight, expert_motion, encountered=encountered,
                                             bypass=bypass, crosses_opening=crossing)
            motion_fields = dict(motion_contract=MOTION_CONTRACT, bypass_section=bypass,
                returning=any(m['inward'] or m['clear_return'] for m in expert_motion),
                return_settled=any(m['settled'] for m in expert_motion),
                full_route_settled=any(m['full_route_settled'] for m in expert_motion))
            output_record.update(motion_category=motion_category, expert_motion=expert_motion, **motion_fields)
            routes = [pool['candidates'][label['candidate_index']] for label in labels]
            if len(routes) == 2 and 'execution_prefix_s' in axis_policy:
                output_record['axis_passing_sides'] = [route.get('axis_passing_side') for route in routes]
                output_record['lateral_action_separation'] = lateral_separation(
                    pva, task['direction'], rotation, task['speed'], horizon, axis_policy['execution_prefix_s'])
            delays, compared = comparable_return_delays(routes, task, axis_policy)
            return_delays = np.zeros_like(durations)
            return_delays[mask] = delays
            arrays.update(expert_return_delay_s=return_delays[None], return_compared=np.array([compared]))
        output_record.update(input_contract='fixed_world_axis_signed_cross_track_v1',
            direction_world=task['direction'], axis_origin_world_m=task['intent_origin'],
            root_id=node['root_id'], depth=node['depth'], free_axis_path=free,
            cross_track_m=error, lateral_velocity_mps=lateral_speed)
    if 'passage_phase' in task:
        output_record.update(passage_phase=task['passage_phase'], direction_world=task['direction'],
                             switch_s=task['switch_s'], root_id=node['root_id'], source_category=category,
                             active_obstacle=task.get('active_obstacle'),
                             passed_obstacles=task.get('passed_obstacles', []))
    sequence = dict(id=identifier, scene_id=scene_id, category=category,
                    file=str((target/'record.json').relative_to(destination)), **coverage_fields)
    if axis_policy is not None:
        sequence.update(category=output_record['motion_category'], free_axis_path=output_record['free_axis_path'],
                        expert_count=output_record['expert_count'], root_id=node['root_id'], depth=node['depth'],
                        **motion_fields)
        if sequence['category'] == 'straight' and classify_straight is not None:
            sequence['straight_environment'] = classify_straight(origin, rotation)
        if 'disturbance' in task:
            episode = task['disturbance']
            err_p, err_v = observation_error(task, axis_policy['perturbation'], task['elapsed_since_root_s'])
            arrays.update(input_cross_track_error_m=np.array([[err_p]]),
                          input_velocity_error_world_mps=err_v[None])
            metadata = dict(perturbation_source=episode['source'], speed_bin=episode['band'])
            if node['root_id'] not in axis_obstacles:
                axis_obstacles[node['root_id']] = forward_obstacles(scene, np.asarray(task['intent_origin']),
                    np.asarray(task['direction']), task['axis_clearance_m'])
            start_station = axis_coordinates(task)[0]
            end_station = max(float(np.max((np.asarray(route['position']) - task['intent_origin'])
                                           @ task['direction'])) for route in routes)
            interactions = [index for near, far, index in axis_obstacles[node['root_id']]
                            if far >= start_station and near <= min(end_station, task['axis_crossing_end_m'])]
            sequence.update(metadata, axis_obstacle_count=len(interactions))
            output_record.update(metadata, calibration_episode=episode, elapsed_since_root_s=task['elapsed_since_root_s'],
                                 physical_delta_world=task.get('physical_delta_world'),
                                 observed_cross_track_m=error + err_p, axis_obstacles_in_route=interactions)
    return arrays, output_record, sequence
