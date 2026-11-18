"""Choose a guidance direction by evaluating the frozen model's response to it."""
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
        predictions, diagnostics = [], []
        for angle in self.angles:
            c,s = np.cos(angle),np.sin(angle)
            offset = np.array([c*direct[0]-s*direct[1],s*direct[0]+c*direct[1],direct[2]])
            forecast = predict(offset)
            curve, _ = forecast.lowest_risk()
            path = curve.sample_uniform(self.samples).position.numpy() @ rotation.T+p
            gap = tree.query(path, workers=1)[0]-self.radius if tree is not None else None
            deficit = np.maximum(self.reserve-gap,0.) if gap is not None else np.zeros(len(path))
            risk = float(np.mean(deficit**2))
            progress = float(np.linalg.norm(direct)-np.linalg.norm(goal-path[-1]))
            score = (risk, -progress, abs(angle))
            predictions.append((score,offset,forecast))
            diagnostics.append(dict(offset_deg=float(np.rad2deg(angle)), observed_shortfall_m2=risk,
                observed_min_gap_m=None if gap is None else float(gap.min()), predicted_progress_m=progress))
        index = min(range(len(predictions)),key=lambda i: predictions[i][0])
        _, offset, forecast = predictions[index]
        return offset, forecast, dict(source='forecast_directions',valid=True,selected_probe=index,
                                      directions=diagnostics, history_views=len(self.views), map_geometry_used=False)
