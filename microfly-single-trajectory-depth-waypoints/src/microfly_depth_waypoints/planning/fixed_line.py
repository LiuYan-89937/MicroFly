"""Continuous local references anchored to a fixed start-to-goal line."""
import numpy as np

from .local_goal import NavigationGoal


class FixedLineGoal:
    def __init__(self, start, goal, *, horizon_s, desired_speed_mps, dynamics):
        self.start = np.asarray(start, dtype=float).copy()
        self.goal = np.asarray(goal, dtype=float).copy()
        direction = self.goal - self.start
        self.length = float(np.linalg.norm(direction))
        if self.start.shape != (3,) or self.goal.shape != (3,) or not np.isfinite(direction).all() or self.length <= 0:
            raise ValueError('A fixed line requires distinct finite 3D endpoints.')
        self.direction = direction / self.length
        self.nominal = NavigationGoal(goal, horizon_s=horizon_s,
            desired_speed_mps=desired_speed_mps, dynamics=dynamics)
        self.target = self.start.copy()
        self.progress = self.along = 0.

    def project(self, position):
        return float(np.dot(position - self.start, self.direction))

    def observe(self, position, velocity, acceleration):
        self.nominal.observe(position, velocity, acceleration)
        self.nominal.lookahead = self.nominal._lookahead(velocity, self.direction)
        projected = self.project(np.asarray(position, dtype=float))
        self.progress = max(self.progress, float(np.clip(projected, 0, self.length)))
        self.along = min(self.length, max(self.along, self.progress + self.nominal.lookahead))
        self.target = self.start + self.along * self.direction
        return self.target.copy()

    @property
    def valid(self):
        return self.nominal.valid

    @property
    def failure_reason(self):
        return self.nominal.failure_reason

    def snapshot(self):
        result = self.nominal.snapshot()
        result.update(source='fixed_start_goal_line', local_goal_world_m=self.target.tolist(),
                      local_goal_distance_m=float(np.linalg.norm(self.target-self.nominal.last_state[0])),
                      line_progress_m=self.along)
        return result
