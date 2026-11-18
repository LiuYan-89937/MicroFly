"""State-bounded local goals derived only from the navigation endpoint and measured PVA."""
import numpy as np


class NavigationGoal:
    def __init__(self, goal_world_m, *, horizon_s, desired_speed_mps, dynamics,
                 lookahead_mode='state_bounded', limit_to_goal=False):
        self.goal = np.asarray(goal_world_m, dtype=float).copy()
        self.horizon = float(horizon_s)
        if (self.goal.shape != (3,) or not np.isfinite(self.goal).all()
                or not np.isfinite(self.horizon) or self.horizon <= 0):
            raise ValueError('Local guidance requires a finite endpoint and positive prediction horizon.')
        self.speed = float(desired_speed_mps)
        self.dynamics = dynamics
        if lookahead_mode not in ('state_bounded', 'desired_speed'):
            raise ValueError('Unknown local guidance lookahead mode.')
        self.lookahead_mode, self.limit_to_goal = lookahead_mode, limit_to_goal
        if not 0 < self.speed <= dynamics['speed_limit_mps']:
            raise ValueError('Local guidance requires an admissible task speed.')
        self.last_state = None
        self.target = self.goal.copy()
        self.distance = self.lookahead = None
        self.valid, self.failure_reason = True, None

    def set_goal(self, goal_world_m):
        goal = np.asarray(goal_world_m, dtype=float)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError('Local guidance requires a finite 3D endpoint.')
        if not np.array_equal(goal, self.goal):
            self.goal = goal.copy()
            self.last_state = None

    def _state_failure(self, velocity, acceleration):
        d = self.dynamics
        if np.linalg.norm(velocity) > d['speed_limit_mps']:
            return 'speed_outside_local_task'
        lower, upper = d['vertical_acceleration_range_mps2']
        if (np.linalg.norm(acceleration[:2]) > d['horizontal_acceleration_limit_mps2']
                or not lower <= acceleration[2] <= upper):
            return 'acceleration_outside_local_task'
        return None

    def _lookahead(self, velocity, direction):
        if self.lookahead_mode == 'desired_speed':
            return self.speed*self.horizon
        # Integrate a scalar speed ramp over the model horizon, as in the existing
        # continuous goal controller. Directional acceleration uses the same world
        # horizontal/vertical limits as task generation; the actual state is never clipped.
        along = float(np.dot(velocity, direction))
        change = np.sign(self.speed - along)
        if change == 0:
            return self.speed * self.horizon
        acceleration_direction = change * direction
        horizontal = float(np.linalg.norm(acceleration_direction[:2]))
        capacities = []
        if horizontal > 0:
            capacities.append(self.dynamics['horizontal_acceleration_limit_mps2'] / horizontal)
        vertical = float(acceleration_direction[2])
        if vertical != 0:
            limit = self.dynamics['vertical_acceleration_range_mps2'][int(vertical > 0)]
            capacities.append(limit / vertical)
        limit = min(capacities)
        duration = min(self.horizon, abs(self.speed - along) / limit)
        distance = along * duration + change * limit * duration**2 / 2
        return max(0., distance + self.speed * (self.horizon - duration))

    def observe(self, position, velocity, acceleration):
        state = np.asarray([position, velocity, acceleration], dtype=float)
        if state.shape != (3, 3) or not np.isfinite(state).all():
            raise ValueError('Local guidance requires finite measured position, velocity and acceleration.')
        if self.last_state is not None and np.array_equal(state, self.last_state):
            return self.target
        position, velocity, acceleration = state
        relative = self.goal-position
        distance = float(np.linalg.norm(relative))
        self.lookahead = self.speed*self.horizon if distance == 0 else self._lookahead(velocity, relative/distance)
        if self.limit_to_goal:
            self.lookahead = min(self.lookahead, distance)
        # Extend the local task along the true goal direction at the state-bounded
        # lookahead distance. Entering the arrival ball ends the task without braking.
        self.target = position + relative * (self.lookahead/distance if distance else 1.)
        self.distance = distance
        self.failure_reason = self._state_failure(velocity, acceleration)
        self.valid = self.failure_reason is None
        self.last_state = state.copy()
        return self.target

    def snapshot(self):
        return dict(source='navigation_direction', lookahead_mode=self.lookahead_mode,
                    limit_to_goal=self.limit_to_goal, local_goal_world_m=self.target.tolist(),
                    task_goal_world_m=self.goal.tolist(), distance_to_goal_m=self.distance,
                    local_goal_distance_m=float(np.linalg.norm(self.target-self.last_state[0])),
                    local_horizon_distance_m=self.lookahead,
                    local_task_valid=self.valid,
                    local_task_failure=self.failure_reason,
                    horizon_s=self.horizon)
