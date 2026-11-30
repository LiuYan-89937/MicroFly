"""Evaluate expert reconstruction and physical clearance."""
import json
from pathlib import Path
import tomllib
import numpy as np
import torch
from microfly.geometry import AnalyticDistanceField
from microfly.planner.trajectory import polynomial_interval_bounds, restrict_polynomial, sample_polynomial
from tools.teacher_data.quality import LabelQuality


class ReconstructionQuality:
    def __init__(self, sources, runtime, pieces):
        physics = tomllib.loads(sources['sequence_config'].read_text())
        shared = LabelQuality(physics, runtime, piece_count=pieces)
        self.radius, self.profile, self.envelope = shared.radius, shared.profile, shared.envelope
        self.intervals = shared.intervals
        self.fields = {}

    def field(self, data, scene_id):
        if scene_id not in self.fields:
            source = data.manifest['scene_sources'][scene_id]
            scene = json.loads(Path(source['file']).read_text())
            self.fields[scene_id] = AnalyticDistanceField(scene['geometry'], scene['lower_m'], scene['upper_m'],
                enforce_bounds=source['enforce_bounds'])
        return self.fields[scene_id]

    def measure(self, data, indices, coefficients, durations, owners):
        centers, radii = polynomial_interval_bounds(coefficients[:, None], self.intervals)
        sampled = sample_polynomial(coefficients[:, None], durations[:, None],
            torch.linspace(0, 1, data.sample_count, dtype=torch.float64)).position
        bounds, witnesses = np.full(len(indices), np.inf), np.full(len(indices), np.inf)
        scene_ids = np.asarray([data.routes[int(data.data['route_index'][i])]['scene_id'] for i in indices])
        for scene_id in dict.fromkeys(scene_ids):
            selected = np.flatnonzero(scene_ids[owners] == scene_id)
            field = self.field(data, scene_id)
            lower = (field(centers[selected])-radii[selected]-self.radius).flatten(1).amin(1).numpy()
            point = (field(sampled[selected])-self.radius).flatten(1).amin(1).numpy()
            np.minimum.at(bounds, owners[selected], lower)
            np.minimum.at(witnesses, owners[selected], point)
        violations, _ = self.envelope.evaluate(coefficients[:, None], durations, [self.profile]*len(coefficients))
        peaks = {}
        for key, values in violations.items():
            values_by_observation = np.zeros(len(indices))
            np.maximum.at(values_by_observation, owners, values.numpy())
            peaks[key] = values_by_observation
        return dict(clearance_bound_m=bounds, sampled_clearance_m=witnesses,
                    dynamics_loss=sum(peaks.values()), **{'dynamics_'+k: v for k, v in peaks.items()})
