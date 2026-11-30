"""Batched FlyVis extraction for a forest of signed, ordered depth histories."""
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from math import ceil
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch

from microfly.artifacts import save_json
from .prefix_rendering import LAYOUT, edge_observations, read, read_depth


@dataclass
class Segment:
    file: Path
    frames: int
    observations: dict
    depth_encoding: str


def map_index(output, scene, contract, expected_ids):
    directory = output / 'vision' / scene
    index = read(directory / 'index.json')
    if (index['layout'] != LAYOUT or index['scene'] != scene or index['camera'] != contract['camera']
            or index['sample_period_s'] != contract['sample_period_s']
            or index['shape'] != [1, contract['height'], contract['width']]
            or set(index['labels']) != expected_ids):
        raise ValueError(f'Visual tree does not match its camera or observation manifest: {scene}')
    return index


@torch.no_grad()
def cache_group(scene_rows, *, model, output, contract, arrays, settings, stopped, initial):
    from microfly_flyvis.circuit import CircuitState
    if stopped():
        raise InterruptedError('Feature extraction paused')
    children = defaultdict(list)
    segments, ready = {}, deque()
    for scene, row_index in scene_rows.items():
        index = map_index(output, scene, contract, row_index.keys())
        exposures = edge_observations(index)
        for edge in index['segments']:
            key = (scene, edge['id'])
            length = edge['end_tick'] - edge['start_tick'] + 1
            if length < 1 or key in segments:
                raise ValueError(f'Invalid segment {key}')
            encoding = index.get('visual_conditions', {}).get('depth_encoding', 'float32_m')
            segments[key] = Segment(output/'vision'/scene/edge['file'], length, exposures[edge['id']], encoding)
            if edge['parent'] is None:
                ready.append((key, initial))
            else:
                children[(scene, edge['parent'])].append(key)
    slots = []
    frames = labels = finished = 0
    while ready or slots:
        if stopped():
            raise InterruptedError('Feature extraction paused')
        while ready and len(slots) < settings['cache_route_batch_size']:
            key, activity = ready.popleft()
            segment = segments[key]
            with np.load(segment.file, allow_pickle=False) as archive:
                depth = read_depth(archive, segment.depth_encoding)
            expected = (segment.frames, 1, contract['height'], contract['width'])
            if depth.dtype != np.float32 or depth.shape != expected:
                raise ValueError(f'Invalid prefix depth archive: {segment.file}')
            slots.append(dict(key=key, edge=segment, state=activity, cursor=0, depth=depth))
        length = min(settings['cache_chunk_frames'], *(s['edge'].frames - s['cursor'] for s in slots))
        depths = torch.from_numpy(np.stack([s['depth'][s['cursor']:s['cursor']+length] for s in slots]))
        mask = torch.zeros((len(slots), length), dtype=torch.bool)
        rows = []
        for i, s in enumerate(slots):
            for offset in range(length):
                name = s['edge'].observations.get(s['cursor'] + offset)
                if name is not None:
                    mask[i, offset] = True
                    rows.append(scene_rows[s['key'][0]][name])
        state = CircuitState(torch.stack([s['state'] for s in slots]))
        elapsed = torch.full(mask.shape, contract['sample_period_s'])
        features, coverage, state = model.flyvis.frozen_feature_sequence(depths, mask, state, elapsed)
        if not torch.isfinite(features).all() or not torch.isfinite(coverage).all():
            raise FloatingPointError('Nonfinite rooted FlyVis output.')
        if rows:
            arrays['features'][rows] = features.numpy()
            arrays['coverage'][rows] = coverage.numpy()
        frames += len(slots)*length
        labels += len(rows)
        active = []
        for i, s in enumerate(slots):
            s['cursor'] += length
            if s['cursor'] == s['edge'].frames:
                finished += 1
                if children[s['key']]:
                    # Own the one state at this fork; every child reads it unchanged.
                    active_state = state.activity[i].clone()
                    ready.extend((key, active_state) for key in children[s['key']])
            else:
                s['state'] = state.activity[i]
                active.append(s)
        slots = active
    if finished != len(segments) or labels != sum(map(len, scene_rows.values())):
        raise ValueError('Prefix feature traversal missed a segment or observation.')
    return frames, labels


def init_worker(collection, model_factory, threads, group_args):
    from tools.expert_posttraining.configuration import load
    from tools.expert_posttraining.features import freeze_for_cache

    _, config, runtime, output, _, _ = load(collection)
    from microfly_flyvis.config import load_config

    torch.set_num_threads(threads)
    model, _ = model_factory(load_config(Path(runtime['paths']['model_config'])), config)
    freeze_for_cache(model)
    arrays = {name: np.load(output/'cache'/f'{name}.npy', mmap_mode='r+', allow_pickle=False)
              for name in ('features', 'coverage')}
    global worker_group
    worker_group = partial(cache_group, model=model, arrays=arrays, stopped=(output/'STOP').exists,
                           initial=model.initial_visual_state(1, torch.device('cpu')).activity[0], **group_args)


def run_worker(scenes):
    return worker_group(scenes)


@torch.no_grad()
def extract_forest(model, routes, contract, settings, output, stopped, *, workers=1, collection=None,
                   model_factory=None):
    from tools.flyvis_cache.frozen_full import FeatureStore
    if settings['cache_device'] != 'cpu':
        raise ValueError('Rooted cache uses the configured CPU FlyVis model.')
    directory = output / 'cache'
    store = FeatureStore(directory, routes, model, label_shapes={})
    scene_rows = defaultdict(dict)
    for i, route in enumerate(routes):
        if len(route.label_frames) != 1:
            raise ValueError('A recursive observation must identify one feature row.')
        scene_rows[route.scene_id][route.identifier] = i
    if len({identifier for rows in scene_rows.values() for identifier in rows}) != len(routes):
        raise ValueError('Duplicate observation identifier in prefix cache.')
    scenes = list(scene_rows)
    stage = read(output / 'rendering-stage.json')
    if stage['status'] != 'complete' or stage['layout'] != LAYOUT or stage['observations'] != len(routes):
        raise ValueError('Depth map commits are incomplete.')
    target = stage['frames']
    progress_path = directory / 'prefix-progress.json'
    progress = (read(progress_path) if progress_path.exists() else
                dict(next_map=0, frames=0, labels=0, elapsed_s=0.))
    began = time.monotonic()
    previous_elapsed = progress['elapsed_s']
    previous_frames = progress['frames']
    threads = max(1, settings['cpu_threads'] // workers)

    def status(phase):
        session_elapsed = time.monotonic() - began
        elapsed = previous_elapsed + session_elapsed
        rate = progress['frames'] / elapsed if elapsed else 0.
        session_rate = (progress['frames'] - previous_frames) / session_elapsed if session_elapsed else 0.
        eta_rate = session_rate or rate
        save_json(directory/'status.json', dict(status=phase, layout=LAYOUT, total_frames=target,
            total_labels=len(routes), frames=progress['frames'], labels=progress['labels'],
            checkpointed_labels=progress['labels'], completed_maps=progress['next_map'], total_maps=len(scenes),
            elapsed_s=elapsed, frames_per_second=rate, session_frames_per_second=session_rate,
            workers=workers, threads_per_worker=threads,
            remaining_s=(target-progress['frames'])/eta_rate if eta_rate else None,
            unix_s=time.time()))

    status('caching')
    try:
        # Supply enough independent roots to fill a batch; checkpoint between groups.
        roots_per_map = read(output/'vision'/scenes[0]/'index.json')['summary']['roots']
        group_size = max(1, settings['cache_route_batch_size'] // roots_per_map)
        remaining = scenes[progress['next_map']:]
        group_count = max(ceil(len(remaining) / group_size), min(workers, len(remaining)))
        groups = [{s: scene_rows[s] for s in remaining[i * len(remaining) // group_count:
                                                      (i + 1) * len(remaining) // group_count]}
                  for i in range(group_count)]
        group_args = dict(output=output, contract=contract, settings=settings)
        with ExitStack() as resources:
            if workers > 1 and groups:
                pool = resources.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                    initializer=init_worker, initargs=(collection, model_factory, threads, group_args)))
                results = pool.map(run_worker, groups)
            else:
                initial = model.initial_visual_state(1, torch.device('cpu')).activity[0]
                run_group = partial(cache_group, model=model, arrays=store.arrays, stopped=stopped,
                                    initial=initial, **group_args)
                results = map(run_group, groups)
            # Groups own disjoint rows. Commit in map order even when workers finish out of order.
            for group, (frames, labels) in zip(groups, results):
                store.flush()
                progress.update(next_map=progress['next_map']+len(group), labels=progress['labels']+labels,
                                frames=progress['frames']+frames, elapsed_s=previous_elapsed+time.monotonic()-began)
                save_json(progress_path, progress)
                status('caching')
    except InterruptedError:
        status('paused')
        return False
    if progress['frames'] != target or progress['labels'] != len(routes):
        raise ValueError('Cache does not cover every unique depth frame and label.')
    status('complete')
    return True
