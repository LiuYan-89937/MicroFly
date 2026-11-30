"""Goal-directed receding-horizon control using measured aircraft state."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FlightState:
    time_s: float
    position_world: np.ndarray
    velocity_world: np.ndarray
    acceleration_world: np.ndarray
    world_from_body: np.ndarray


@dataclass(frozen=True)
class FlightCommand:
    position_world: np.ndarray
    velocity_world: np.ndarray
    acceleration_world: np.ndarray
    elapsed_s: float


class PolynomialReference:
    """Store and evaluate a supplied trajectory without planning or altering it."""

    def __init__(self, horizon_s):
        self.horizon = float(horizon_s)
        if not np.isfinite(self.horizon) or self.horizon <= 0:
            raise ValueError('轨迹时域必须为有限正数。')
        self.plan = None

    def commit(self, state, coefficients, *, duration_s=None):
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (6, 3) or not np.isfinite(coefficients).all():
            raise ValueError('模型必须返回有限的 6×3 秒制五次系数。')
        duration = self.horizon if duration_s is None else float(duration_s)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Trajectory duration must be finite and positive.')
        self.plan = {'time_s': state.time_s, 'duration_s': duration, 'origin': state.position_world.copy(),
                     'rotation': state.world_from_body.copy(), 'coefficients': coefficients.copy()}

    @property
    def plan_duration(self):
        return self.horizon if self.plan is None else self.plan.get('duration_s', self.horizon)

    def command(self, state):
        if self.plan is None:
            raise RuntimeError('尚未提交轨迹。')
        start = self.plan['time_s']
        if not start <= state.time_s <= start + self.plan_duration:
            raise ValueError('当前参考超出模型预测时域。')
        # Absolute interval validation avoids subtraction rounding past the endpoint.
        elapsed = float(np.clip(state.time_s - start, 0.0, self.plan_duration))
        c = self.plan['coefficients']
        position = np.polynomial.polynomial.polyval(elapsed, c)
        velocity = np.polynomial.polynomial.polyval(elapsed, c[1:] * np.arange(1, 6)[:, None])
        acceleration = np.polynomial.polynomial.polyval(elapsed, c[2:] * (np.arange(2, 6) * np.arange(1, 5))[:, None])
        rotation = self.plan['rotation']
        return FlightCommand(self.plan['origin'] + rotation @ position, rotation @ velocity,
                             rotation @ acceleration, elapsed)


class GoalController(PolynomialReference):
    """Use observed pose for feedback and velocity integration for path accounting."""

    def __init__(self, goal_world, cruise_speed_mps, *, horizon_s, replan_period_s,
                 arrival_radius_m, minimum_command_speed_mps, progress_timeout_s,
                 minimum_progress_m):
        super().__init__(horizon_s)
        self.goal = np.asarray(goal_world, dtype=float)
        self.cruise_speed = float(cruise_speed_mps)
        self.period = float(replan_period_s)
        self.radius = float(arrival_radius_m)
        self.minimum_speed = float(minimum_command_speed_mps)
        self.progress_timeout = float(progress_timeout_s)
        self.minimum_progress = float(minimum_progress_m)
        if (self.goal.shape != (3,) or not np.isfinite(self.goal).all()
                or not 0 < self.period <= self.horizon or self.radius <= 0
                or not 0 < self.minimum_speed <= self.cruise_speed
                or self.progress_timeout <= 0 or self.minimum_progress <= 0):
            raise ValueError('目标、速度、时域或到达阈值无效。')
        self.previous = None
        self.integrated_displacement = np.zeros(3)
        self.integrated_path_length = 0.0
        self.best_distance = float('inf')
        self.last_progress_time = None
        self.route_origin = None
        self.route_direction = None
        self.route_length = None

    def observe(self, state):
        vectors = (state.position_world, state.velocity_world, state.acceleration_world)
        if (not np.isfinite(state.time_s) or any(np.asarray(x).shape != (3,)
                or not np.isfinite(x).all() for x in vectors)):
            raise ValueError('反馈状态必须包含有限的三维位置、速度和加速度。')
        rotation = np.asarray(state.world_from_body)
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or np.linalg.det(rotation) <= 0):
            raise ValueError('反馈姿态必须为右手正交旋转。')
        if self.previous is not None:
            dt = state.time_s - self.previous.time_s
            if dt <= 0:
                raise ValueError('反馈状态时间必须严格递增。')
            self.integrated_displacement += (self.previous.velocity_world + state.velocity_world) * (dt / 2)
            self.integrated_path_length += (np.linalg.norm(self.previous.velocity_world)
                                            + np.linalg.norm(state.velocity_world)) * (dt / 2)
        self.previous = state
        distance = float(np.linalg.norm(self.goal - state.position_world))
        if self.route_origin is None and distance > self.radius:
            self.route_origin = state.position_world.copy()
            self.route_direction = (self.goal - self.route_origin) / distance
            self.route_length = distance
        if distance <= self.best_distance - self.minimum_progress:
            self.best_distance, self.last_progress_time = distance, state.time_s
        return distance

    def stalled(self, state):
        return self.last_progress_time is not None and state.time_s - self.last_progress_time >= self.progress_timeout

    def needs_plan(self, state):
        return self.plan is None or state.time_s - self.plan['time_s'] >= self.period

    def route_coordinates(self, state):
        if self.route_origin is None:
            return None
        offset = state.position_world - self.route_origin
        progress = float(np.dot(offset, self.route_direction))
        cross_track = offset - progress * self.route_direction
        return {'progress_m': progress, 'cross_track_error_m': float(np.linalg.norm(cross_track)),
                'length_m': self.route_length}

    def missed_goal(self, state):
        coordinates = self.route_coordinates(state)
        if coordinates is None:
            return False
        return (coordinates['progress_m'] > coordinates['length_m']
                and np.linalg.norm(self.goal - state.position_world) > self.radius)

    def local_target(self, state):
        if self.route_origin is None:
            raise RuntimeError('须先观察飞机状态，确定起点到目标的路线。')
        if np.linalg.norm(self.goal - state.position_world) <= self.radius:
            raise ValueError('已经进入目标范围，不再生成局部目标。')
        if self.missed_goal(state):
            raise ValueError('已越过目标截面但未进入目标范围。')

        progress = np.clip(self.route_coordinates(state)['progress_m'], 0.0, self.route_length)
        along_speed = max(0.0, float(np.dot(state.velocity_world, self.route_direction)))
        # 以前一重规划间隔的实际沿线速度和剩余时域的期望速度估计前瞻距离。
        lookahead = along_speed * self.period + self.cruise_speed * (self.horizon - self.period)
        lookahead = np.clip(lookahead, self.minimum_speed * self.horizon,
                            self.cruise_speed * self.horizon)
        waypoint = self.route_origin + (progress + lookahead) * self.route_direction
        relative = waypoint - state.position_world
        # 保持输入点处于模型两秒期望行程内，同时朝路线修正横向偏差。
        length = float(np.linalg.norm(relative))
        maximum = self.cruise_speed * self.horizon
        if length > maximum:
            relative *= maximum / length
        return state.world_from_body.T @ relative, self.cruise_speed
