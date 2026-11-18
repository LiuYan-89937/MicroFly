"""Geometry shared by reference depth-window selection and depth history."""
from collections import deque

import numpy as np
from scipy.spatial import cKDTree


class DepthGeometry:
    def __init__(self, camera, height, width, *, radius_m, safety_margin_m):
        native = camera['camera']
        sx, sy = width / native['width'], height / native['height']
        self.fx, self.fy = native['fx'] * sx, native['fy'] * sy
        self.cx = (native['cx'] + 0.5) * sx - 0.5
        self.cy = (native['cy'] + 0.5) * sy - 0.5
        transform = np.asarray(camera['body_from_optical'], dtype=float)
        self.rotation, self.translation = transform[:3, :3], transform[:3, 3]
        self.height, self.width = height, width
        self.near = float(camera['near_m'])
        self.safety_margin = float(safety_margin_m)
        self.radius = radius_m + self.safety_margin
        if min(height, width) < 2 or min(self.near, self.radius, self.safety_margin) <= 0:
            raise ValueError('Camera size, near range and vehicle clearance must be positive.')

    def observed_points(self, depth):
        depth = np.asarray(depth, dtype=float).reshape(self.height, self.width)
        v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
        if not len(u):
            return None
        z = depth[v, u]
        optical = np.stack(((u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z), axis=1)
        return cKDTree(optical @ self.rotation.T + self.translation)


class DepthObservationHistory:
    def __init__(self, geometry, *, history_s, interval_s):
        self.geometry = geometry
        self.history_s, self.interval_s = float(history_s), float(interval_s)
        if not np.isfinite([history_s, interval_s]).all() or not 0 < self.interval_s <= self.history_s:
            raise ValueError('The depth sampling interval must fit within the history window.')
        self.history = deque()
        self.current = None

    def observe(self, state, depth):
        if self.current is not None and state.time_s <= self.current[0].time_s:
            raise ValueError('Depth and pose timestamps must increase.')
        self.current = (state, np.array(depth, copy=True), self.geometry.observed_points(depth))
        if not self.history or state.time_s - self.history[-1][0].time_s >= self.interval_s:
            self.history.append(self.current)
        while self.history and self.history[0][0].time_s < state.time_s - self.history_s:
            self.history.popleft()

    def observation_frames(self):
        frames = list(self.history)
        if self.current is not None and (not frames or frames[-1] is not self.current):
            frames.append(self.current)
        return frames
