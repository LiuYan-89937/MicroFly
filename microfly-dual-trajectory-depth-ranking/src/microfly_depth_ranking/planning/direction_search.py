"""Rank the trajectories from all guidance directions using recent depth."""
from collections import deque

import numpy as np
from scipy.spatial import cKDTree


class ForecastDirectionGoal:
    def __init__(self, camera, rays, *, radius_m, reserve_m, history_s, bearings, trajectory_samples):
        if min(radius_m,reserve_m,history_s) <= 0 or bearings < 3 or bearings % 2 != 1 or trajectory_samples < 2:
            raise ValueError('Invalid direction search settings.')
        self.sensor = np.asarray(camera['body_from_optical'])
        self.far = camera['far_m']
        self.rays = rays
        # Local probes span one horizontal camera FOV on either side of the task bearing.
        hfov = np.arctan(rays[0,-1,0])-np.arctan(rays[0,0,0])
        self.angles = np.linspace(-hfov, hfov, bearings)
        self.radius = radius_m
        self.reserve = reserve_m
        self.history = history_s
        self.samples = trajectory_samples
        self.views = deque()

    def pick(self, stamp, depth, p, rotation, goal, predict):
        """Return the chosen direction's offset, forecast, and selected candidate index in diagnostics."""
        depth = np.asarray(depth).reshape(self.rays.shape[:2])
        valid = np.isfinite(depth) & (depth > 0) & (depth < self.far)
        optical = depth[valid,None]*self.rays[valid]
        body = optical @ self.sensor[:3,:3].T+self.sensor[:3,3]
        self.views.append((stamp, body @ rotation.T+p))
        while stamp-self.views[0][0] > self.history:
            self.views.popleft()
        points = np.concatenate([points for _,points in self.views])
        tree = cKDTree(points) if len(points) else None
        direct = goal-p
        remaining = np.linalg.norm(direct)
        predictions, diagnostics = [], []
        for angle in self.angles:
            c,s = np.cos(angle),np.sin(angle)
            offset = np.array([c*direct[0]-s*direct[1],s*direct[0]+c*direct[1],direct[2]])
            forecast = predict(offset)
            preferred = int(forecast.collision_scores.argmin())
            indices = range(len(forecast.collision_scores)) if tree is not None else (preferred,)
            candidates = []
            for candidate in indices:
                curve = forecast.select(candidate)
                path = curve.sample_uniform(self.samples).position.numpy() @ rotation.T+p
                gap = tree.query(path, workers=1)[0]-self.radius if tree is not None else None
                shortfall = float(np.mean(np.maximum(self.reserve-gap, 0.)**2)) if gap is not None else 0.
                progress = float(remaining-np.linalg.norm(goal-path[-1]))
                candidates.append(dict(candidate=candidate, learned_risk=float(forecast.collision_scores[candidate]),
                    observed_shortfall_m2=shortfall, predicted_progress_m=progress,
                    observed_min_gap_m=None if gap is None else float(gap.min())))

            best = min(candidates, key=lambda row: (row['observed_shortfall_m2'],
                                                   -row['predicted_progress_m'], row['learned_risk']))
            score = (best['observed_shortfall_m2'], -best['predicted_progress_m'], abs(angle))
            predictions.append((score, offset, forecast, best['candidate']))
            diagnostics.append(dict(best, offset_deg=float(np.rad2deg(angle)),
                                    head_preferred_candidate=preferred, candidates=candidates))
        index = min(range(len(predictions)),key=lambda i: predictions[i][0])
        _, offset, forecast, candidate = predictions[index]
        return offset, forecast, dict(source='forecast_directions',valid=True,selected_probe=index,
                                      selected_candidate=candidate, directions=diagnostics,
                                      history_views=len(self.views), map_geometry_used=False)
