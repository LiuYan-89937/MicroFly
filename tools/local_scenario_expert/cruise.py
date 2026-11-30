"""Collect fixed-time expert windows from clear constant-speed cruising routes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import torch

from microfly.artifacts import atomic_write, save_json
from microfly.geometry import AnalyticDistanceField
from microfly.planner.route import evaluate_route
from microfly.planner.trajectory import polynomial_interval_bounds
from tools.expert_behavior_pilot.labels import build_labels
from tools.expert_behavior_pilot.states import cut_route
from tools.expert_posttraining.clearance import sampling_body_clearance
from tools.expert_posttraining.configuration import load, require_storage
from tools.expert_posttraining.planning import quality_data
from tools.multimodal_navigation.attitude import HEADING_EPSILON, trajectory_attitude
from .collect import ScenePlacementExhausted, create_scene
from .export import commit_map
from .geometry import footprint_radius, obstacle_line_interval
from .prefix_rendering import LAYOUT, tick
from .workflow import absolute_collection, write_config


def visible_obstacle_count(scene, origin, basis, camera):
    mount = np.asarray(camera['body_from_optical'])
    camera_position = origin + basis @ mount[:3, 3]
    optical_to_world = basis @ mount[:3, :3]
    intrinsics = camera['camera']
    count = 0
    for obstacle in scene['geometry']:
        center = np.asarray(obstacle['pose'])[:3, 3].copy()
        center[2] = camera_position[2]
        ray = center - camera_position
        x, y, z = ray @ optical_to_world
        if z <= 0:
            continue
        u = intrinsics['fx'] * x / z + intrinsics['cx']
        v = intrinsics['fy'] * y / z + intrinsics['cy']
        if not (0 <= u < intrinsics['width'] and 0 <= v < intrinsics['height']):
            continue
        interval = obstacle_line_interval(obstacle, camera_position, ray / z)
        if interval is not None and camera['near_m'] <= interval[0] <= camera['far_m']:
            count += 1
    return count


def cruise_route(config, scene, field, quality, camera, speed, length, visit_times, clearance, rng, height):
    pilot = config['pilot']
    low, high = np.asarray(scene['lower_m']), np.asarray(scene['upper_m'])
    duration = length / speed
    for _ in range(pilot['state_trials']):
        angle = rng.uniform(-np.pi, np.pi)
        forward = np.array([np.cos(angle), np.sin(angle), 0.])
        left = np.array([-forward[1], forward[0], 0.])
        if scene['geometry']:
            obstacle = scene['geometry'][rng.integers(len(scene['geometry']))]
            center = np.asarray(obstacle['pose'])[:3, 3].copy()
            offset = footprint_radius(obstacle) + quality.radius + clearance + rng.uniform(*pilot['straight_lateral_margin_m'])
            middle = (center - rng.uniform(pilot['minimum_endpoint_clearance_m'], pilot['nearby_obstacle_m']) * forward
                      + rng.choice([-1, 1]) * offset * left)
        else:
            middle = rng.uniform(low, high)
        middle[2] = height
        start = middle - length / 2 * forward
        velocity = speed * forward
        coefficients = np.zeros((6, 3))
        coefficients[0], coefficients[1] = start, length * forward
        centers, radii = polynomial_interval_bounds(torch.from_numpy(coefficients)[None, None], quality.intervals)
        lower = float((field(centers) - radii).min()) - quality.radius
        if lower < clearance:
            continue
        basis = np.column_stack((forward, left, np.cross(forward, left)))
        visible = [visible_obstacle_count(scene, start + stamp * velocity, basis, camera) for stamp in visit_times]
        if scene['geometry'] and not all(visible):
            continue
        return dict(coefficients=[coefficients.tolist()], durations_s=[duration], duration_s=duration,
                    start_m=start.tolist(), goal_m=(start + length * forward).tolist(),
                    direction=forward.tolist(), speed_mps=speed, body_clearance_bound_m=lower), visible
    return None


def write_visits(config, quality, scene_file, tree, route, visit_ticks, period, visible, nodes, rng):
    dataset = config['dataset']
    root = len(nodes)
    warmup_ticks = tick(dataset['history_s'], period)
    history_start = (visit_ticks[0] - warmup_ticks) * period
    data = quality_data({'id': tree.name}, scene_file.parent, 1, dataset['trajectory_sample_count'])
    for index, visit in enumerate(visit_ticks):
        stamp = visit * period
        history_tick = visit - visit_ticks[0] + warmup_ticks
        history = cut_route(route, history_start, stamp)
        stamps = np.arange(history_tick + 1) * period
        state = evaluate_route(history['coefficients'], history['durations_s'], np.minimum(stamps, history['duration_s']))
        rotations, _, _ = trajectory_attitude(state, stamps, route['goal_m'], config['attitude'],
                                              quality.envelope.dynamics['gravity_mps2'], HEADING_EPSILON)
        task = dict(start=state['position'][-1].tolist(), goal=route['goal_m'], velocity=state['velocity'][-1].tolist(),
                    acceleration=state['acceleration'][-1].tolist(), direction=route['direction'], speed=route['speed_mps'],
                    horizon_s=dataset['horizon_s'], avoidance_required=False)
        future = cut_route(route, stamp, route['duration_s'])
        labels, rejected = build_labels([future], [0], task, quality, data, config)
        if len(labels) != 1:
            raise ValueError(f'Cruise window failed the shared label checks: {rejected}')
        source = tree / 'nodes' / f'{len(nodes):04d}'
        source.mkdir(parents=True)
        save_json(source/'selected-labels.json', dict(labels=labels))
        save_json(source/'pool.json', dict(candidates=[future]))
        save_json(source/'history-route.json', history)
        save_json(source/'record.json', dict(sample_period_s=period, noise_seed=int(rng.integers(2**31))))
        atomic_write(source/'visual-states.npz', lambda stream: np.savez_compressed(
            stream, time_s=stamps, position_world_m=state['position'], world_from_body=rotations))
        parent = len(nodes)-1 if index else None
        via = dict(candidate_index=0, route_time_s=(visit-visit_ticks[index-1])*period) if index else None
        nodes.append(dict(id=len(nodes), root_id=root, parent_id=parent, via=via, task=task,
                          history_goal=route['goal_m'], history_duration_s=history['duration_s'],
                          route_time_s=stamp, visible_obstacle_rays=visible[index]))


def collect(args):
    workflow = tomllib.loads(args.workflow.read_text())
    templates = [args.workflow.parent/name for name in workflow['sampling']['templates']]
    _, _, runtime, _, _, _ = load(templates[0])
    from microfly_flyvis.config import load_config
    from tools.teacher_training.reconstruction import ReconstructionQuality

    settings = [absolute_collection(path) for path in templates]
    config = settings[0]
    output = args.output.resolve()
    require_storage(config, output)
    maps_per_kind, routes_per_map, visits = args.maps_per_kind, args.routes_per_map, args.visits_per_route
    per_kind = maps_per_kind * routes_per_map * visits
    categories = ('empty_straight', 'visible_straight') if args.kind == 'both' else (args.kind,)
    total = len(categories) * per_kind
    dataset = config['dataset']
    dataset.update(output=str(output), training_labels=total, visual_history_layout=LAYOUT)
    if args.kind == 'empty_straight':
        dataset['depth_backend'] = 'analytic_ground'
    config['quota']['families'] = {'local': total}
    period = 1/config['local_collection']['visual_hz']
    step = tick(args.visit_spacing_s, period)
    if step <= 0:
        raise ValueError('Visits must be separated by at least one visual frame.')
    horizon, history = dataset['horizon_s'], dataset['history_s']
    start_speed, end_speed = config['quota']['speed_bands_mps'][0]
    half_window = (visits-1)*step*period/2 + period
    if args.route_length_m/(2*end_speed) <= max(horizon, history) + half_window:
        raise ValueError('Cruise route is too short for all middle windows at the fastest speed.')
    torch.set_num_threads(config['rendering']['cpu_threads_per_worker'])
    model = load_config(Path(runtime['paths']['model_config']))
    camera = json.loads(model.camera.read_text())
    quality = ReconstructionQuality({'sequence_config': Path(dataset['sequence'])}, runtime, 2)
    clearance = sampling_body_clearance(templates[0], config, quality.radius)
    rng = np.random.default_rng(args.seed)
    speeds = rng.permutation(np.linspace(start_speed, end_speed, maps_per_kind*routes_per_map))
    output.mkdir(parents=True)
    write_config(output/'collection.toml', config)
    sequences, maps, metadata = [], [], []
    remaining = dict.fromkeys(categories, per_kind)
    began = time.monotonic()
    for group, category in enumerate(remaining):
        for index in range(maps_per_kind):
            options = settings[index % len(settings)]
            scene_config = dict(options, local_collection=dict(options['local_collection']))
            if category == 'empty_straight':
                scene_config['local_collection']['obstacle_count'] = [0, 0]
            scene_number = args.seed + group*maps_per_kind + index
            scene_id = f'local-{scene_number:08d}'
            for attempt in range(config['local_collection']['max_attempts']):
                try:
                    scene = create_scene(scene_config, scene_number + attempt*2*maps_per_kind)
                except ScenePlacementExhausted:
                    continue
                field = AnalyticDistanceField(scene['geometry'], scene['lower_m'], scene['upper_m'])
                planned = []
                for value in speeds[index*routes_per_map:(index+1)*routes_per_map]:
                    speed = float(value)
                    height = (float(rng.uniform(*config['sampling']['height_m'])) if args.sample_heights
                              else scene_config['local_collection']['height_m'])
                    first = round(args.route_length_m/(2*speed*period) - (visits-1)*step/2)
                    visit_ticks = [first + n*step for n in range(visits)]
                    result = cruise_route(config, scene, field, quality, camera, speed, args.route_length_m,
                                          [t*period for t in visit_ticks], clearance, rng, height)
                    if result is None:
                        break
                    route, visible = result
                    planned.append((route, visit_ticks, visible))
                if len(planned) == routes_per_map:
                    break
            else:
                raise RuntimeError(f'Cruise routes exhausted the scene sampling budget: {scene_id}')
            tree = output/'trees'/scene_id
            scene_file = tree/'scene.json'
            save_json(scene_file, dict(scene, scene_id=scene_id))
            nodes = []
            for route, visit_ticks, visible in planned:
                metadata.append(dict(scene_id=scene_id, category=category, root_id=len(nodes), **route,
                                     observation_times_s=[t*period for t in visit_ticks]))
                write_visits(config, quality, scene_file, tree, route, visit_ticks, period, visible, nodes, rng)
            save_json(tree/'tree.json', dict(status='complete', scene=scene, nodes=nodes))
            rows = commit_map(tree, output, scene_id, remaining, horizon,
                              dataset['trajectory_sample_count'], config['quality'])
            if len(rows) != len(nodes):
                raise ValueError(f'Incomplete cruise observation commit: {scene_id}')
            remaining[category] -= len(rows)
            sequences.extend(rows)
            maps.append(scene_id)
            save_json(output/'collection-progress.json', dict(status='collecting', observations=len(sequences),
                target=total, maps=len(maps), elapsed_s=time.monotonic()-began))
    save_json(output/'manifest.json', dict(sequences=sequences, splits={'train': maps}))
    report = dict(status='complete', elapsed_s=time.monotonic()-began, observations=len(sequences),
                  categories=dict(Counter(r['category'] for r in sequences)), maps=len(maps), routes=metadata,
                  minimum_required_body_clearance_m=clearance)
    save_json(output/'collection-status.json', report)
    save_json(output/'collection-progress.json', dict(status='complete', observations=len(sequences),
        target=total, maps=len(maps), elapsed_s=report['elapsed_s']))
    print(json.dumps({k:v for k,v in report.items() if k != 'routes'}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    for name in ('maps-per-kind', 'routes-per-map', 'visits-per-route', 'seed'):
        parser.add_argument('--'+name, type=int, required=True)
    parser.add_argument('--route-length-m', type=float, required=True)
    parser.add_argument('--visit-spacing-s', type=float, required=True)
    parser.add_argument('--kind', choices=('both', 'empty_straight', 'visible_straight'), default='both')
    parser.add_argument('--sample-heights', action='store_true')
    args = parser.parse_args()
    if min(args.maps_per_kind, args.routes_per_map, args.visits_per_route, args.seed) <= 0:
        parser.error('Counts and seed must be positive.')
    if not all(np.isfinite(v) and v > 0 for v in (args.route_length_m, args.visit_spacing_s)):
        parser.error('Route length and visit spacing must be positive and finite.')
    collect(args)


if __name__ == '__main__':
    main()
