"""Derive a consistent camera and supervision frame from sealed recursive world routes."""
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import tomllib

import numpy as np

from microfly.artifacts import atomic_write, file_identity, map_write_group, save_json
from microfly.planner.route import evaluate_route
from tools.base_online_finetune.config import load_runtime
from tools.dual_quintic_expert.frames import align_visual_frame
from tools.multimodal_navigation.attitude import HEADING_EPSILON, trajectory_attitude
from .axis_mix import MOTION_QUOTA, observation_quota
from .prefix_rendering import observation_state_file, recorded_history, segment_catalog
from .straight_environment import camera_geometry, straight_environment
from .workflow import read


def prepare_map(item, *, source, target, attitude, camera, group_writes):
    scene_name = item['id']
    raw = source/'dataset/maps'/scene_name
    scene_dir = target/'maps'/scene_name
    receipt = scene_dir/'label-cut.json'
    raw_receipt = raw/'label-cut.json'
    identity = dict(source=file_identity(raw_receipt), attitude=attitude, camera=camera_geometry(camera))
    if receipt.exists():
        previous = read(receipt)
        if previous['frame_source'] != identity:
            raise ValueError(f'Observation frame source changed for {scene_name}')
        return previous['frame_summary']

    source_cut = read(raw_receipt)
    scene = read(raw/'scene.json')
    rows = source_cut['rows']
    files = [row['file'] for row in rows]
    config = tomllib.loads(Path(item['config']).read_text())
    runtime = load_runtime(config['dataset']['runtime'])
    physics = tomllib.loads(Path(runtime['simulator']['limits_config']).read_text())['dynamics']
    period = 1 / config['local_collection']['visual_hz']
    pos_tol = config['quality']['boundary_position_tolerance_m']
    nodes, observations, _, ticks = segment_catalog(source/'dataset', files, period) if files else ({}, {}, {}, {})
    by_id = {row['id']: row for row in rows}
    transitions = Counter()
    rate_peak = acceleration_peak = 0.
    with map_write_group(scene_dir) if group_writes else nullcontext():
        save_json(scene_dir/'scene.json', scene)
        for i, (node, directory) in nodes.items():
            stamps, original_positions, original_rotations = recorded_history(directory, ticks[i], period)
            history = read(directory/'history-route.json')
            states = evaluate_route(history['coefficients'], history['durations_s'], np.minimum(stamps, history['duration_s']))
            if not np.allclose(states['position'], original_positions, atol=pos_tol, rtol=0):
                raise ValueError(f'World history differs at {directory}')
            rotations, _, report = trajectory_attitude(states, stamps, node['history_goal'], attitude,
                                                      physics['gravity_mps2'], HEADING_EPSILON)
            rate_peak = max(rate_peak, report['maximum_command_rate_rad_s'])
            acceleration_peak = max(acceleration_peak, report['maximum_command_acceleration_rad_s2'])
            states_file = observation_state_file(scene_dir, i)
            atomic_write(states_file, lambda f: np.savez_compressed(f, time_s=stamps,
                         position_world_m=states['position'], world_from_body=rotations))
            if i not in observations:
                continue
            record = observations[i]
            row = by_id[record['id']]
            with np.load((source/'dataset'/row['file']).parent/record['label_file'], allow_pickle=False) as archive:
                labels = dict(archive)
            tick = ticks[i]
            if (not np.array_equal(labels['frame'], [tick])
                    or not np.allclose(labels['world_from_body'][0], original_rotations[-1])
                    or not np.allclose(labels['origin_world_m'][0], states['position'][-1], rtol=0, atol=pos_tol)):
                raise ValueError(f'Expert and exposure refer to different states: {record["id"]}')
            align_visual_frame(labels, dict(world_from_body=rotations[-1], tick=tick))
            if MOTION_QUOTA.get(row['category']) == 'straight':
                before = row.get('straight_environment')
                after = straight_environment(states['position'][-1], rotations[-1], scene=scene, camera=camera)
                transitions[f'{before}->{after}'] += 1
                row['straight_environment'] = after
                record['straight_environment'] = after
            atomic_write(states_file.parent/record['label_file'], lambda f: np.savez_compressed(f, **labels))
            save_json(states_file.parent/'record.json', dict(record, observation_attitude=attitude))
    summary = dict(observations=len(rows), histories=len(nodes), exposures=sum(t+1 for t in ticks.values()),
                   maximum_rate_deg_s=float(np.rad2deg(rate_peak)),
                   maximum_acceleration_deg_s2=float(np.rad2deg(acceleration_peak)),
                   straight_transitions=dict(transitions))
    save_json(receipt, dict(source_cut, frame_source=identity, frame_summary=summary, rows=rows,
                            straight_camera=camera_geometry(camera)))
    return summary


def prepare_shard(directory, batch, attitude, camera, quotas, *, pool=None, group_writes=False):
    source, target = directory/'supervision', directory/'observation-frame'
    receipt = target/'frame-status.json'
    identity = dict(cut=file_identity(source/'label-cut.json'), attitude=attitude,
                    camera=camera_geometry(camera), quotas=dict(quotas))
    if receipt.exists():
        previous = read(receipt)
        if previous['source'] != identity:
            raise ValueError(f'Committed observation shard differs from the request: {target}')
        return previous
    derive = partial(prepare_map, source=source, target=target, attitude=attitude, camera=camera,
                     group_writes=group_writes)
    completed = list((map if pool is None else pool.map)(derive, batch['maps']))
    transitions, available = Counter(), Counter()
    for item, summary in zip(batch['maps'], completed, strict=True):
        transitions.update(summary['straight_transitions'])
        rows = read(target/'maps'/item['id']/'label-cut.json')['rows']
        available.update(key for row in rows if (key := observation_quota(row, quotas)) is not None)
    report = dict(source=identity, maps=len(completed), observations=sum(c['observations'] for c in completed),
                  histories=sum(c['histories'] for c in completed), exposures=sum(c['exposures'] for c in completed),
                  maximum_rate_deg_s=max(c['maximum_rate_deg_s'] for c in completed),
                  maximum_acceleration_deg_s2=max(c['maximum_acceleration_deg_s2'] for c in completed),
                  straight_transitions=dict(transitions), available_by_quota=dict(available))
    save_json(receipt, report)
    return report
