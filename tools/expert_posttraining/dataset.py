"""Map-disjoint views over committed expert labels and continuous visual caches."""
import json
from pathlib import Path

import numpy as np

from microfly.resources import model_contract_matches
from tools.teacher_training.features import FrozenFeatures


class ExpertCollection:
    def __init__(self, output, model_config):
        self.output = Path(output).resolve(strict=True)
        self.manifest = json.loads((self.output/'manifest.json').read_text())
        status = json.loads((self.output/'cache/status.json').read_text())
        contract = json.loads((self.output/'cache/contract.json').read_text())
        index = json.loads((self.output/'cache/index.json').read_text())
        if status['status'] != 'complete' or status['checkpointed_labels'] != status['total_labels']:
            raise ValueError('Supervision requires a complete committed feature cache.')
        if not model_contract_matches(contract['model'], model_config.identity()):
            raise ValueError('Cached visual model differs from training model.')
        self.records = [json.loads((self.output/row['file']).read_text()) for row in self.manifest['sequences']]
        self.offsets = np.r_[0, np.cumsum([r['labels'] for r in self.records])]
        if ([r['id'] for r in self.records] != index['route_identifiers'] or
                not np.array_equal(self.offsets, index['offsets']) or self.offsets[-1] != status['total_labels']):
            raise ValueError('Feature rows do not match committed expert observations.')
        self.arrays = {name: np.load(self.output/'cache'/f'{name}.npy', mmap_mode='r', allow_pickle=False)
                       for name in ('features', 'coverage')}
        for name, array in self.arrays.items():
            if list(array.shape) != index['shapes'][name] or str(array.dtype) != index['dtype']:
                raise ValueError(f'Invalid cached array: {name}')
        self.visual_observations = {}
        self.visual_layout = contract['configuration']['dataset'].get('visual_history_layout')
        if self.visual_layout:
            for scene in dict.fromkeys(r['scene_id'] for r in self.records):
                index = json.loads((self.output/'vision'/scene/'index.json').read_text())
                if index['layout'] != self.visual_layout:
                    raise ValueError(f'Unexpected visual layout at {scene}')
                self.visual_observations.update(index['labels'])
            if set(self.visual_observations) != {r['id'] for r in self.records}:
                raise ValueError('Visual metadata and supervision rows disagree.')
        self.provenance = dict(source=str(self.output), contract=contract,
            visual_contract=self.visual_layout or 'initialize_once_per_route_then_preserve_state_across_all_observations',
            cached_labels=int(self.offsets[-1]))

    def select(self, map_indices, per_stratum, seed):
        """Keep counterpart maps together; optionally subsample each stratum."""
        rng = np.random.default_rng(seed)
        map_indices = set(map_indices)
        strata = {}
        for i, record in enumerate(self.records):
            if int(record['scene_id'].rsplit('-', 1)[1]) in map_indices:
                strata.setdefault((record['family'], record['band']), []).append(
                    np.arange(self.offsets[i], self.offsets[i+1]))
        expected = {(r['family'], r['band']) for r in self.records}
        if set(strata) != expected:
            raise ValueError('Each subset must cover all scene families and speed bands.')
        selected = []
        for key in sorted(strata):
            rows = np.concatenate(strata[key])
            if per_stratum is None:
                selected.extend(rows)
                continue
            if len(rows) < per_stratum:
                raise ValueError(f'Insufficient observations for {key}: {len(rows)} < {per_stratum}')
            selected.extend(rng.choice(rows, per_stratum, replace=False))
        return np.sort(np.asarray(selected, dtype=np.int64))


class ExpertWindows:
    label_fields = ('frame', 'origin_world_m', 'world_from_body', 'goal_body_m', 'desired_speed_mps',
                    'teacher_position_body_m', 'teacher_velocity_body_mps', 'teacher_acceleration_body_mps2',
                    'direction_line_sampled_clearance_m')

    def read_labels(self, archive, record, local):
        values = {name: archive[name][local] for name in self.label_fields}
        values['duration_s'] = np.full(len(local), record['horizon_s'], dtype=np.float64)
        return values

    def align_visual_frame(self, values, observation):
        raise ValueError('Window type does not support a rooted camera frame.')

    def __init__(self, collection, rows, split):
        self.collection, self.split = collection, split
        self.rows = np.asarray(rows, dtype=np.int64)
        self.route_indices = np.searchsorted(collection.offsets[1:], self.rows, side='right')
        self.values = {}
        self.scene_ids = np.asarray([collection.records[i]['scene_id'] for i in self.route_indices])
        self.families = np.asarray([collection.records[i]['family'] for i in self.route_indices])
        self.bands = np.asarray([collection.records[i]['band'] for i in self.route_indices])
        self.clean = np.zeros(len(rows), dtype=bool)
        order = np.argsort(self.route_indices, kind='stable')
        route_ids, starts, counts = np.unique(self.route_indices[order], return_index=True, return_counts=True)
        for route_index, start, count in zip(route_ids, starts, counts):
            positions = order[start:start+count]
            record = collection.records[route_index]
            directory = (collection.output/collection.manifest['sequences'][route_index]['file']).parent
            local = self.rows[positions]-collection.offsets[route_index]
            with np.load(directory/record['label_file'], allow_pickle=False) as archive:
                if not np.array_equal(archive['frame'], record['label_frames']):
                    raise ValueError('Label frames differ from feature provenance.')
                values = self.read_labels(archive, record, local)
                observation = collection.visual_observations.get(record['id'])
                if observation is not None:
                    if record['label_frames'] != [observation['original_frame']]:
                        raise ValueError(f'Visual tick and label provenance differ at {record["id"]}')
                    self.align_visual_frame(values, observation)
                for name, selected in values.items():
                    if name not in self.values:
                        self.values[name] = np.empty((len(rows), *selected.shape[1:]), dtype=selected.dtype)
                    self.values[name][positions] = selected
            if observation is not None:
                self.clean[positions] = observation['clean']
            else:
                metadata = json.loads((directory/'observations.json').read_text())
                self.clean[positions] = metadata['noise']['clean']
        self.selection = dict(split=split, labels=len(self), scene_ids=sorted({str(name) for name in self.scene_ids}),
            noise_clean_fraction=float(self.clean.mean()), rows=self.rows.tolist(),
            groups={f'{family}/{band}': int(((self.families == family) & (self.bands == band)).sum())
                    for family, band in sorted(set(zip(self.families, self.bands)))})

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def features(self):
        return FrozenFeatures(self.collection.arrays, self.rows)

    def supervision(self, indices):
        return dict(scene_id=self.scene_ids[indices], **{key: value[indices] for key, value in self.values.items()})

    def input_conditions(self, indices, labels):
        return dict(velocity=labels['teacher_velocity_body_mps'][:, 0],
            acceleration=labels['teacher_acceleration_body_mps2'][:, 0],
            goal_relative=labels['goal_body_m'], desired_speed=labels['desired_speed_mps'],
            world_from_body=labels['world_from_body'])
