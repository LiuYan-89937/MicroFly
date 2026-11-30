"""Read the terminal exposure of each signed visual prefix, reusing completed maps."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from microfly.artifacts import atomic_write, file_identity
from microfly_fixed_axis.observed_depth import median_observed_depth
from .prefix_rendering import LAYOUT, edge_observations, read, read_depth


def scene_depth_scales(dataset, sequences, workers):
    dataset = Path(dataset)
    groups = defaultdict(list)
    for row, observation in enumerate(sequences):
        groups[observation['scene_id']].append((row, observation['id']))

    def load_scene(item):
        scene, entries = item
        rows, identifiers = zip(*entries)
        raw = dataset / 'vision' / scene
        index_path = raw / 'index.json'
        revision = file_identity(index_path)
        target = dataset / 'cache' / 'exposure-depth-median-v1' / (scene + '.npz')
        if target.exists():
            with np.load(target, allow_pickle=False) as saved:
                if (int(saved['mtime_ns']) == revision['mtime_ns'] and int(saved['size_bytes']) == revision['size_bytes']
                        and np.array_equal(saved['ids'], identifiers)):
                    values = saved['median_m']
                    if values.shape == (len(rows),) and np.isfinite(values).all() and (values >= 0).all():
                        return rows, values
        index = read(index_path)
        if index['layout'] != LAYOUT or index['scene'] != scene or set(identifiers) != set(index['labels']):
            raise ValueError(f'Exposure registry differs from the collection for {scene}.')
        observations = edge_observations(index)
        by_name = {name: i for i, name in enumerate(identifiers)}
        encoding = index['visual_conditions'].get('depth_encoding', 'float32_m')
        values = np.empty(len(rows), dtype=np.float32)
        for edge in index['segments']:
            selected = observations[edge['id']]
            if not selected:
                continue
            with np.load(raw / edge['file'], allow_pickle=False) as archive:
                frames = read_depth(archive, encoding, frames=list(selected))
            for name, frame in zip(selected.values(), frames, strict=True):
                if list(frame.shape) != index['shape']:
                    raise ValueError(f'Unexpected exposure shape at {name}.')
                values[by_name[name]] = median_observed_depth(frame)
        if file_identity(index_path) != revision:
            raise RuntimeError(f'Rendered map {scene} changed during the depth read.')
        atomic_write(target, lambda stream: np.savez(stream, ids=identifiers, median_m=values, **revision))
        return rows, values

    scales = np.empty(len(sequences), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rows, values in pool.map(load_scene, groups.items()):
            scales[list(rows)] = values
    return scales
