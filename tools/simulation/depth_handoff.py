"""Check the active execution prefix against this exposure's measured surfaces."""
from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial import cKDTree
import torch

from microfly.camera import CameraGeometry
from microfly.config import CameraConfig
from .handoff_selection import HandoffCost


@dataclass(frozen=True)
class MeasuredFrame:
    state: object
    tree: cKDTree
    envelope_m: float
    command_period_s: float

    def first_hit(self, reference, start, end):
        """Earliest measured point in the swept sphere along the command-rate polyline."""
        start = max(start, reference.start.time_s)
        end = min(end, reference.start.time_s + reference.duration)
        if end <= start or self.tree.n == 0:
            return None
        times = np.linspace(start, end, 1 + ceil((end - start) / self.command_period_s))
        centers = (reference.positions(times) - self.state.position_world) @ self.state.world_from_body
        steps = np.diff(centers, axis=0)
        half_lengths = np.linalg.norm(steps, axis=1) / 2
        # Any hit on a segment belongs to this midpoint ball; test its actual distance next.
        balls = self.tree.query_ball_point((centers[:-1] + centers[1:]) / 2, self.envelope_m + half_lengths)
        for k, indices in enumerate(balls):
            if not len(indices):
                continue
            delta = self.tree.data[indices] - centers[k]
            squared = np.sum(delta * delta, axis=1)
            if np.any(squared <= self.envelope_m ** 2):
                return float(times[k] - self.state.time_s)
            length_sq = steps[k] @ steps[k]
            if length_sq == 0:
                continue
            projection = delta @ steps[k]
            disc = projection ** 2 - length_sq * (squared - self.envelope_m ** 2)
            valid = (projection >= 0) & (disc >= 0)
            entry = (projection[valid] - np.sqrt(disc[valid])) / length_sq
            if len(entry) and entry.min() <= 1:
                return float(times[k] - self.state.time_s + (times[k+1] - times[k]) * entry.min())
        return None


@dataclass(frozen=True)
class EarlyReview:
    frame: MeasuredFrame
    active: object
    old_hit_s: float
    execution_s: float
    cost: HandoffCost

    def select(self, references, logits, handoff_s, speed_mps, samples):
        preferred, audit = self.cost.rank(logits, references, self.active, handoff_s, speed_mps, samples)
        hits = [self.frame.first_hit(ref, handoff_s, handoff_s + self.execution_s) for ref in references]
        selected = next((i for i in (preferred, 1 - preferred) if hits[i] is None), None)
        audit.update(early_replacement_available=selected is not None,
                     old_observed_hit_s=self.old_hit_s, candidate_observed_hit_s=hits)
        return preferred if selected is None else selected, audit


class DepthHandoff:
    def __init__(self, camera, rows, columns, *, norm_eps, body_radius_m, margin_m, command_period_s, execution_s, cost):
        if min(body_radius_m, command_period_s, execution_s) <= 0 or margin_m < 0:
            raise ValueError("Invalid depth handoff geometry or timing.")
        geom = CameraGeometry(CameraConfig(**camera['camera'],body_from_optical=camera['body_from_optical']),
                              norm_eps=norm_eps)
        v, u = torch.meshgrid(torch.as_tensor(rows), torch.as_tensor(columns), indexing='ij')
        self.rays = (geom.optical_rays(u, v) @ geom.rotation.T).numpy()
        self.offset = geom.translation.numpy()
        self.near, self.far = camera['near_m'], camera['far_m']
        self.radius = body_radius_m + margin_m
        self.command_period = command_period_s
        self.execution = execution_s
        self.cost = cost

    def frame(self, state, depth):
        depth = np.asarray(depth)
        if depth.shape != self.rays.shape[:2]:
            raise ValueError("The depth check must use the same resized exposure as the policy.")
        valid = np.isfinite(depth) & (depth >= self.near) & (depth < self.far)
        points = depth[valid, None] * self.rays[valid] + self.offset
        return MeasuredFrame(state, cKDTree(points), self.radius, self.command_period)

    def request(self, state, depth, active, last_activation, earliest_handoff):
        if active is None:
            return 'initial', None
        due = last_activation + self.execution
        if earliest_handoff >= due:
            return 'scheduled', None
        frame = self.frame(state, depth)
        hit = frame.first_hit(active, state.time_s, due)
        if hit is None:
            return None, None
        return 'observed_obstacle', EarlyReview(frame, active, hit, self.execution, self.cost)
