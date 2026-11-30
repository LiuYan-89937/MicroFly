"""Read frozen route-continuous observations through an explicit teacher-anchor view."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from microfly.artifacts import file_identity
from tools.flyvis_cache.cache_reuse import cache_identity


@dataclass(frozen=True)
class FrozenFeatures:
    arrays: dict
    rows: np.ndarray

    def take(self, indices):
        rows = self.rows[indices]
        # Advanced indexing already owns a new array; avoid copying the visual batch twice.
        return {name: np.asarray(array[rows]) for name, array in self.arrays.items()}


def read_cache(source, datasets, model_config, observation_contract):
    """Validate committed cache metadata and route/frame indices, without visual recomputation."""
    source = Path(source).resolve(strict=True)
    manifests = {data.manifest['source_manifest'] for data in datasets.values()}
    if len(manifests) != 1:
        raise ValueError('All teacher splits must originate from the same observation manifest.')
    requirements = dict(source_manifest=manifests.pop(),
        label_counts={split: len(data) for split, data in datasets.items()},
        cache_boundary='signed_per_position_activity_and_coverage_before_any_trainable_readout',
        initialization=model_config.initialization, model=model_config.identity())
    provenance = cache_identity(source, requirements, observation_contract)
    # Task labels and conditions are generated separately. Only frozen visual arrays are reused.
    provenance.pop('goal_mode')
    provenance.pop('horizon_s')
    provenance.update(schema='teacher_route_continuous_cache_v1',
        visual_contract='initialize_once_per_route_then_preserve_state_across_all_observations',
        source_manifest=requirements['source_manifest'], splits={})
    cached_routes = json.loads((source/'cache/routes.json').read_text())
    views = {}
    for split, data in datasets.items():
        directory = source/'cache'/split
        index = json.loads((directory/'index.json').read_text())
        routes = cached_routes[split]
        identifiers = [route['identifier'] for route in routes]
        offsets = np.r_[0, np.cumsum([len(route['label_frames']) for route in routes])]
        if (identifiers != index['route_identifiers'] or len(set(identifiers)) != len(identifiers)
                or not np.array_equal(offsets, index['offsets']) or offsets[-1] != index['labels']):
            raise ValueError(f'{split}: inconsistent continuous cache route index.')
        by_identifier = {name: number for number, name in enumerate(identifiers)}
        route_mapping = []
        for route in data.routes:
            number = by_identifier[route['identifier']]
            original = routes[number]
            if any(route[key] != original[key] for key in ('split', 'scene_id', 'sequence')):
                raise ValueError(f'{split}: teacher route does not match cached observations.')
            route_mapping.append(number)
        rows = np.array(data.data['cache_row'], dtype=np.int64, copy=True)
        if (rows.shape != (len(data),) or np.any(rows < 0) or np.any(rows >= index['labels'])
                or np.unique(rows).size != len(rows)):
            raise ValueError(f'{split}: cached observation rows must be a complete one-to-one mapping.')
        cached_frames = np.concatenate([route['label_frames'] for route in routes])
        cached_route_indices = np.repeat(np.arange(len(routes)), np.diff(offsets))
        teacher_route_indices = np.asarray(route_mapping)[data.data['route_index']]
        if (not np.array_equal(cached_frames[rows], data.data['frame'])
                or not np.array_equal(cached_route_indices[rows], teacher_route_indices)):
            raise ValueError(f'{split}: a teacher anchor points to a different cached route or frame.')
        arrays = {name: np.load(directory/f'{name}.npy', mmap_mode='r', allow_pickle=False)
                  for name in ('features', 'coverage')}
        views[split] = FrozenFeatures(arrays, rows)
        provenance['splits'][split] = dict(labels=len(data), routes=len(data.routes),
            matched_route_and_frame=len(rows), mapping='anchors/cache_row.npy')
        files = [data.output/'manifest.json', data.output/split/'routes.json']
        files += [data.output/split/'anchors'/f'{name}.npy' for name in ('cache_row', 'route_index', 'frame')]
        provenance['files'].update({str(path): file_identity(path) for path in files})
    return views, provenance
