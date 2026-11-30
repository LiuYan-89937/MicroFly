"""Episode-scoped sensor randomization shared by training and offline inference."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri
import torch

from tools.primitive_control.depth_disturbance import DepthDisturbanceConfig, SpectrumDisturbance
from tools.primitive_control.indoor_stereo import IndoorStereoDisturbance


class DepthObservationStreams:
    def __init__(self, settings, camera, shape):
        self.settings = settings
        self.base = DepthDisturbanceConfig(**json.loads(Path(settings['profile']).read_text()))
        # This adapter models image formation. Timing and mount randomization need
        # the corresponding renderer/clock adapters, rather than silent no-ops.
        if (any(self.base.latency_frames_range) or self.base.frame_drop_probability
                or any(self.base.mount_translation_max_m) or any(self.base.mount_rotation_max_deg)):
            raise ValueError('Image-only training requires zero timing and mounting perturbations in its profile.')
        bounds = settings['strength_range']
        if len(bounds) != 2 or not 0 <= bounds[0] <= bounds[1] <= 1:
            raise ValueError('Depth strength bounds must be ordered within [0, 1].')
        if not 0 <= settings['clean_probability'] <= 1:
            raise ValueError('Depth clean probability must lie within [0, 1].')
        self.shape, self.near, self.far = tuple(shape), camera['near_m'], camera['far_m']
        self.visibility = {}
        indoor = settings.get('indoor_visibility')
        self.stereo = None if indoor is None else indoor.get('observation_model')
        self.spectrum = None if self.stereo else np.load(settings['spectrum'], allow_pickle=False)
        if indoor is not None:
            if (indoor['near_m'], indoor['far_m'], indoor['sensor']) != (self.near, self.far, camera['sensor']):
                raise ValueError('Indoor visibility was measured for a different camera or range.')
            for profile in indoor['profiles']:
                if self.stereo is not None:
                    self.visibility[profile['flight']] = self.stereo['profiles'][profile['flight']]
                    continue
                rows = np.asarray(profile['missing_by_row'], dtype=np.float32)
                cols = np.asarray(profile['missing_by_column'], dtype=np.float32)
                if (len(rows), len(cols)) != self.shape or not np.isfinite([*rows, *cols]).all():
                    raise ValueError('Indoor exposure profile differs from the model image.')
                probability = np.clip(rows[:, None] + cols - profile['zero_fraction'], 0, 1)
                self.visibility[profile['flight']] = ndtri(1 - probability)
            if not self.visibility:
                raise ValueError('Indoor visibility contains no flight profiles.')
        self.streams = {}
        self.metadata = {}

    def _new(self, configuration, flight, strength):
        if self.stereo is not None:
            return IndoorStereoDisturbance(configuration, self.shape, self.near, self.far,
                calibration=self.stereo, flight=flight, strength=strength)
        threshold = self.visibility[flight] if flight is not None else None
        return SpectrumDisturbance(configuration, self.shape, self.near, self.far, spectrum=self.spectrum,
                                   hole_threshold=threshold)

    def reset(self, stream, seed):
        rng = np.random.default_rng(seed)
        strength = float(rng.uniform(*self.settings['strength_range']))
        clean = bool(rng.random() < self.settings['clean_probability'])
        configuration = replace(self.base, seed=int(seed), clean_sequence_probability=float(clean),
            inverse_depth_std_per_m=self.base.inverse_depth_std_per_m*strength,
            hole_fraction=self.base.hole_fraction*strength,
            edge_dropout_fraction=self.base.edge_dropout_fraction*strength,
            edge_outlier_probability=self.base.edge_outlier_probability*strength)
        flight = str(rng.choice(list(self.visibility))) if self.visibility else None
        if self.stereo is not None:
            p = self.stereo['profiles'][flight]
            rho = p['latent_correlation_xy_time'][2]
            configuration = replace(configuration, hole_correlation_time_s=-p['lag_s']/np.log(max(np.finfo(float).tiny,rho)))
        self.streams[stream] = self._new(configuration, flight, strength)
        self.metadata[stream] = dict(strength=strength, clean=clean, configuration=asdict(configuration))
        if flight is not None:
            self.metadata[stream]['visibility_flight'] = flight
        if self.stereo is not None:
            self.metadata[stream]['observation_model'] = self.stereo['schema']
        return self.metadata[stream]

    def transform(self, indices, decoded, clocks):
        result = []
        for stream, (_, raw), stamp in zip(indices, decoded, clocks, strict=True):
            depth, guidance, _ = self.streams[stream].apply(raw, float(stamp))
            result.append((torch.from_numpy(depth)[None], guidance))
        return result

    def snapshot(self):
        return {str(index): dict(state=stream.snapshot(), metadata=self.metadata[index])
                for index, stream in self.streams.items()}

    def restore(self, saved):
        self.streams, self.metadata = {}, {}
        for key, value in saved.items():
            index = int(key)
            metadata = value['metadata']
            if metadata.get('observation_model') != (self.stereo and self.stereo['schema']):
                raise ValueError('Depth history and current camera observation models differ.')
            self.streams[index] = self._new(value['state']['configuration'], metadata.get('visibility_flight'),
                                            metadata['strength'])
            self.streams[index].restore(value['state'])
            self.metadata[index] = value['metadata']
