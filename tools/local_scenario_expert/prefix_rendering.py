"""Render rooted expert histories on one physical clock; commit each map atomically."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
import json
from pathlib import Path
import time

import numpy as np

from microfly.artifacts import atomic_write, save_json
from tools.expert_posttraining.configuration import load, require_storage
from tools.expert_posttraining.rendering import camera_observations, map_camera


LAYOUT = 'rooted-visual-prefix-v2'


def read(path):
    return json.loads(path.read_text())


def edge_observations(index):
    """Index every supervision exposure by segment and local tick, including interior frames."""
    edges = {row['id']: row for row in index['segments']}
    observed = defaultdict(dict)
    for name, label in index['labels'].items():
        edge = edges[label['segment']]
        offset = label['tick'] - edge['start_tick']
        if offset < 0 or label['tick'] > edge['end_tick'] or offset in observed[edge['id']]:
            raise ValueError(f'Invalid or duplicate supervision exposure: {name}')
        observed[edge['id']][offset] = name
    for edge in edges.values():
        name = edge.get('observation')
        if name and observed[edge['id']].get(edge['end_tick'] - edge['start_tick']) != name:
            raise ValueError(f'Feature endpoint mismatch: {name}')
    return observed


def tick(seconds, period):
    index = round(seconds / period)
    if abs(seconds - index * period) > np.sqrt(np.finfo(float).eps) * max(1., abs(seconds)):
        raise ValueError(f'Expert observation {seconds} is off the {period}s root clock.')
    return index


def segment_catalog(output, files, period):
    """Split each actually visited candidate at every retained or ancestral visit."""
    observations, nodes, sources = {}, {}, {}
    for file in files:
        record = read(output / file)
        source = Path(record['source_node'])
        if source.parent not in sources:
            tree = read(source.parent.parent / 'tree.json')
            sources[source.parent] = {row['id']: row for row in tree['nodes']}
        node_id = int(source.name)
        if node_id in observations or record['sample_period_s'] != period or record['label_frames'] != [record['frames'] - 1]:
            raise ValueError(f'Invalid recursive observation {file}')
        observations[node_id] = record
        while node_id is not None and node_id not in nodes:
            row = sources[source.parent][node_id]
            nodes[node_id] = (row, source.parent / f'{node_id:04d}')
            node_id = row['parent_id']
    if len(sources) != 1:
        raise ValueError('A render job must contain exactly one scene tree.')
    ticks = {i: tick(row['history_duration_s'], period) for i, (row, _) in nodes.items()}
    edges = defaultdict(list)
    parent = {}
    for i, (row, _) in nodes.items():
        p = row['parent_id']
        if p is None:
            parent[i] = None
        else:
            via = row['via']
            if ticks[i] - ticks[p] != tick(via['route_time_s'], period) or row['root_id'] != nodes[p][0]['root_id']:
                raise ValueError(f'Inconsistent branch clock or root for node {i}')
            edges[p, via['candidate_index']].append(i)
    for (p, _), visits in edges.items():
        for i in sorted(visits, key=ticks.__getitem__):
            if ticks[i] <= ticks[p]:
                raise ValueError(f'Non-increasing visit time on segment to node {i}')
            parent[i], p = p, i
    return nodes, observations, parent, ticks


def observation_state_file(scene_directory, node_id):
    return scene_directory / f'observation-{node_id:04d}' / 'states.npz'


def recorded_history(source, last_tick, period, *, state_file=None):
    """Read the camera poses that supplied this observation's supervised body frame."""
    with np.load(state_file if state_file is not None else source / 'visual-states.npz', allow_pickle=False) as states:
        stamps, positions, rotations = (states[k] for k in ('time_s', 'position_world_m', 'world_from_body'))
    length = last_tick + 1
    tolerance = np.sqrt(np.finfo(float).eps) * max(1., last_tick * period)
    if (stamps.shape != (length,) or positions.shape != (length, 3) or rotations.shape != (length, 3, 3)
            or not np.allclose(stamps, np.arange(length) * period, atol=tolerance, rtol=0)
            or not np.isfinite(positions).all() or not np.isfinite(rotations).all()):
        raise ValueError(f'Invalid recorded camera history: {source}')
    return stamps, positions, rotations


@dataclass(frozen=True)
class CameraSegment:
    id: int
    owner: int
    parent: int | None
    start_tick: int
    end_tick: int
    fork: tuple[int, int] | None


def camera_segments(nodes, parents, ticks, histories, position_tolerance):
    """Share recorded views up to their first different camera frame on each branch."""
    order = sorted(nodes, key=lambda i: (ticks[i], i))
    children = Counter(p for p in parents.values() if p is not None)
    rotation_tolerance = np.sqrt(np.finfo(float).eps)
    paths, forks = {}, {}
    cuts = defaultdict(set)
    for i in order:
        parent = parents[i]
        path = []
        fork_times = {}
        if parent is not None:
            _, positions, rotations = histories[i]
            if not np.allclose(positions[:ticks[parent]+1], histories[parent][1], atol=position_tolerance, rtol=0):
                raise ValueError(f'Shared prefix position mismatch at {nodes[i][1]}')
            start = 0
            for owner, end in paths[parent]:
                frames = slice(start, end + 1)
                _, previous_positions, previous_rotations = histories[owner]
                changed = np.any(np.abs(positions[frames] - previous_positions[frames]) > position_tolerance, axis=1)
                changed |= np.any(np.abs(rotations[frames] - previous_rotations[frames]) > rotation_tolerance,
                                 axis=(1, 2))
                if changed.any():
                    shared = int(changed.argmax())
                    if shared:
                        path.append((owner, start + shared - 1))
                    break
                path.append((owner, end))
                start = end + 1
            fork_times = forks[parent].copy()
            node = nodes[i][0]
            if children[parent] > 1 and parent == node['parent_id']:
                fork_times[ticks[parent]+1] = (parent, node['via']['candidate_index'])

        start = 0
        if path:
            owner, end = path[-1]
            cuts[owner].add(end)
            start = end + 1
        # Splitting at noise events keeps the innovation at its original physical tick.
        cuts[i].update(frame-1 for frame in fork_times if start < frame <= ticks[i])
        cuts[i].add(ticks[i])
        paths[i] = [*path, (i, ticks[i])]
        forks[i] = fork_times

    identifiers, segments = {}, []
    extra_ids = count(max(nodes) + 1)
    for i in order:
        shared = paths[i][:-1]
        parent = identifiers[shared[-1]] if shared else None
        start = shared[-1][1] + 1 if shared else 0
        for end in sorted(cuts[i]):
            identifier = i if end == ticks[i] else next(extra_ids)
            identifiers[i, end] = identifier
            segments.append(CameraSegment(identifier, i, parent, start, end, forks[i].get(start)))
            parent, start = identifier, end + 1
    return sorted(segments, key=lambda edge: (edge.end_tick, edge.id))


@contextmanager
def map_depth(path, config, runtime, output, scene_id, initializing, execution, directory):
    backend = config['dataset'].get('depth_backend', 'gazebo')
    if backend == 'gazebo':
        with map_camera(path, scene_id, initializing, execution, directory) as session:
            model, camera, noise, decoder, renderer, simulator = session

            def sample(position, rotation, timings):
                message, stamp = renderer.render(position, rotation, timings=timings)
                depth, _ = decoder.decode(message)
                return depth.numpy()[0], stamp

            yield model, camera, noise, sample, {'gazebo_pid': simulator.pid, 'depth_backend': backend}
        return
    if backend != 'analytic_ground':
        raise ValueError(f'Unsupported rooted depth backend: {backend}')
    from tools.local_scenario_expert.depth_geometry import scene_depth

    scene = read(output/'maps'/scene_id/'scene.json')
    if scene['geometry']:
        raise ValueError('Analytic ground depth requires an empty scene.')
    model, camera, noise, decoder = camera_observations(path, config, runtime)
    intrinsics = camera['camera']
    x, y = np.meshgrid(decoder.columns, decoder.rows)
    rays = np.stack(((x-intrinsics['cx'])/intrinsics['fx'], (y-intrinsics['cy'])/intrinsics['fy'],
                     np.ones_like(x)), axis=-1)
    mount = np.asarray(camera['body_from_optical'])
    geometry = dict(floor_z_m=scene['lower_m'][2], cylinders=[])

    def sample(position, rotation, timings):
        depth = scene_depth(rays, rotation @ mount[:3, :3], position + rotation @ mount[:3, 3],
                            geometry, camera['near_m'], camera['far_m'])
        return depth, None

    yield model, camera, noise, sample, {'depth_backend': backend}


def visual_conditions(config):
    render = config['rendering']
    conditions = dict(ground_at_lower_bound=render.get('ground_at_lower_bound', False),
                indoor_visibility=render.get('indoor_visibility'),
                room_padding_m=config.get('scene_modules', {}).get('room_padding_m'),
                depth_encoding=render.get('depth_encoding', 'float32_m'))
    if not render.get('render_enclosure', True):
        conditions['render_enclosure'] = False
    if 'noise_strength_range' in render:
        conditions['noise_strength_range'] = list(render['noise_strength_range'])
    if 'observation_attitude' in config:
        conditions['observation_attitude'] = config['observation_attitude']
    if conditions['indoor_visibility']:
        stereo = read(Path(conditions['indoor_visibility'])).get('observation_model')
        if stereo is not None:
            conditions['observation_model'] = stereo['schema']
    return conditions


def check_visual_conditions(index, conditions):
    previous = index.get('visual_conditions')
    if previous is None:
        previous = dict(ground_at_lower_bound=index.get('ground_at_lower_bound', False),
                        indoor_visibility=None, room_padding_m=None, depth_encoding='float32_m')
    if previous != conditions:
        raise ValueError(f'Rendered camera conditions differ on {index["scene"]}.')


def encode_depth(depth, encoding):
    if encoding == 'uint16_mm':
        if not (np.isfinite(depth).all() and depth.min() >= 0 and depth.max() * 1000 <= np.iinfo(np.uint16).max):
            raise ValueError('D430 depth exceeds its unsigned millimetre format.')
        return dict(depth_mm=np.rint(depth * 1000).astype(np.uint16))
    if encoding == 'float32_m':
        return dict(depth_m=depth)
    raise ValueError(f'Unknown depth encoding {encoding}')


def read_depth(archive, encoding, *, frames=slice(None)):
    if encoding == 'uint16_mm':
        mm = archive['depth_mm']
        if mm.dtype != np.uint16:
            raise ValueError('Expected millimetre depth stored as uint16.')
        return mm[frames].astype(np.float32) / 1000
    if encoding == 'float32_m':
        return archive['depth_m'][frames]
    raise ValueError(f'Unknown depth encoding {encoding}')


def committed_map_summary(output, job, conditions):
    index_file = output / 'vision' / job['id'] / 'index.json'
    if not index_file.is_file():
        return None
    index = read(index_file)
    check_visual_conditions(index, conditions)
    if index['layout'] != LAYOUT or index['files'] != job['record_files']:
        raise ValueError(f'Committed prefix map does not match {job["id"]}')
    return index['summary']


def render_map(config_path, job, initializing, execution):
    path, config, runtime, output, *_ = load(config_path)
    directory = output / 'vision' / job['id']
    index_file = directory / 'index.json'
    conditions = visual_conditions(config)
    ground = conditions['ground_at_lower_bound']
    committed = committed_map_summary(output, job, conditions)
    if committed is not None:
        return committed
    began = time.monotonic()
    period = 1 / config['local_collection']['visual_hz']
    nodes, observations, parents, ticks = segment_catalog(output, job['record_files'], period)
    histories = {}
    for i, (_, source) in nodes.items():
        state_file = None
        if 'observation_attitude' in config:
            if i in observations and observations[i].get('observation_attitude') != config['observation_attitude']:
                raise ValueError(f'Label attitude differs from the render configuration: {source}')
            state_file = observation_state_file(output / 'maps' / job['id'], i)
        histories[i] = recorded_history(source, ticks[i], period, state_file=state_file)
    position_tolerance = config['quality']['boundary_position_tolerance_m']
    plan = camera_segments(nodes, parents, ticks, histories, position_tolerance)
    root_seeds = {node['root_id']: read(source / 'record.json')['noise_seed']
                  for i, (node, source) in nodes.items() if parents[i] is None}
    remaining = Counter(edge.parent for edge in plan if edge.parent is not None)
    snapshots, roots = {}, {}
    segments, labels = [], {}
    stage = directory / 'rendering-status.json'
    frames = 0
    with map_depth(path, config, runtime, output, job['id'], initializing, execution, directory) as session:
        model, camera, noise, sample, backend = session
        if model.sample_period_s != period:
            raise ValueError('Camera and recursive clock differ.')
        previous = None
        for edge in plan:
            if (output / 'STOP').exists():
                raise InterruptedError('Prefix rendering paused')
            require_storage(config, output)
            i, parent = edge.id, edge.parent
            node = nodes[edge.owner][0]
            root = node['root_id']
            stamps, positions, rotations = histories[edge.owner]
            start, end = edge.start_tick, edge.end_tick + 1
            innovation_seed = None
            if parent is None:
                roots[root] = noise.reset(0, root_seeds[root])
            else:
                noise.restore(snapshots[parent])
                remaining[parent] -= 1
                if remaining[parent] == 0:
                    del snapshots[parent]
            if edge.fork is not None:
                innovation_seed = [roots[root]['configuration']['seed'], *edge.fork]
                noise.streams[0].fork_innovations(innovation_seed)
            observed = np.empty((end - start, 1, model.height, model.width), np.float32)
            timings = defaultdict(float)
            for frame in range(start, end):
                if (output / 'STOP').exists():
                    raise InterruptedError('Prefix rendering paused')
                raw, actual = sample(positions[frame], rotations[frame], timings)
                if actual is not None and previous is not None and abs(actual - previous - period) > 2e-9:
                    raise ValueError('Gazebo and expert frame periods disagree.')
                previous = actual
                observed[frame - start, 0] = noise.streams[0].apply(raw, float(stamps[frame]))[0]
            name = f'segment-{i:04d}.npz'
            encoded = encode_depth(observed, conditions['depth_encoding'])
            atomic_write(directory / name, lambda stream: np.savez_compressed(stream, **encoded))
            segment = dict(id=i, root=root, parent=parent, start_tick=start, end_tick=end-1, file=name,
                           innovation_seed=innovation_seed)
            record = observations.get(i)
            if record:
                if not np.allclose(positions[-1], node['task']['start'], rtol=0,
                                   atol=config['quality']['boundary_position_tolerance_m']):
                    raise ValueError(f'Label position differs at {record["id"]}')
                labels[record['id']] = dict(segment=i, tick=end-1, original_frame=record['label_frames'][0],
                    clean=roots[root]['clean'], world_from_body=rotations[-1].tolist())
                segment['observation'] = record['id']
            segments.append(segment)
            frames += len(observed)
            if remaining[i]:
                snapshots[i] = noise.snapshot()
            save_json(stage, dict(status='rendering', frames_done=frames, segments=len(segments),
                                  observations=len(labels), unix_s=time.time(), **backend))
    if len(labels) != len(job['record_files']) or any(remaining.values()):
        raise ValueError('Incomplete branch or label coverage.')
    summary = dict(scene=job['id'], observations=len(labels), roots=len(roots), segments=len(segments),
                   forks=sum(v > 1 for v in Counter(p for p in parents.values() if p is not None).values()),
                   frames=frames, original_frames=sum(r['frames'] for r in observations.values()),
                   elapsed_s=time.monotonic()-began, ground_at_lower_bound=ground, **backend)
    save_json(index_file, dict(layout=LAYOUT, scene=job['id'], files=job['record_files'], sample_period_s=period,
                               ground_at_lower_bound=ground, visual_conditions=conditions, camera=camera,
                               shape=[1, model.height, model.width], roots=roots, segments=segments,
                               labels=labels, summary=summary))
    save_json(stage, dict(status='complete', **summary, unix_s=time.time()))
    return summary
