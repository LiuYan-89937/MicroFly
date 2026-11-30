"""按仿真时间判定到达与稳定保持，可用于采集和闭环评估。"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isclose, isfinite

from .experiment import ArrivalCriteria


@dataclass(frozen=True)
class ArrivalStatus:
    position_error_m: float
    speed_mps: float
    stable_duration_s: float
    within_tolerance: bool
    arrived: bool


class ArrivalMonitor:
    """每条任务单独创建或 reset；暂停的仿真时间不累计为悬停时长。

    需要连续的观测才能判断保持；超过显式最大观测间隔会重新计时。
    判据描述离散观测中的稳定保持，不宣称观测间隔内连续状态已获证明。
    """

    def __init__(self, criteria: ArrivalCriteria, *, maximum_observation_gap_s: float) -> None:
        if not isfinite(maximum_observation_gap_s) or maximum_observation_gap_s <= 0:
            raise ValueError("到达判定的最大观测间隔须显式提供正有限值。")
        self.criteria = criteria
        self.maximum_observation_gap_s = maximum_observation_gap_s
        self.reset()

    def reset(self) -> None:
        self._previous_time_s: float | None = None
        self._stable_since_s: float | None = None

    def update(
        self, simulation_time_s: float, relative_goal_m: Sequence[float], velocity_mps: Sequence[float],
    ) -> ArrivalStatus:
        """目标位移和速度可在同一正交世界/局部坐标系中提供，仅使用三维模长。"""
        if len(relative_goal_m) != 3 or len(velocity_mps) != 3 or not all(
            isfinite(value) for value in (simulation_time_s, *relative_goal_m, *velocity_mps)
        ):
            raise ValueError("到达判定需要有限的仿真时间、三维目标位移与速度。")
        if self._previous_time_s is not None:
            gap = simulation_time_s - self._previous_time_s
            if gap < 0:
                raise ValueError("仿真时间回退；新任务须显式 reset 到达判定状态。")
            if gap > self.maximum_observation_gap_s and not isclose(gap, self.maximum_observation_gap_s):
                self._stable_since_s = None
        self._previous_time_s = simulation_time_s
        position_error, speed = hypot(*relative_goal_m), hypot(*velocity_mps)
        inside = position_error <= self.criteria.position_tolerance_m and speed <= self.criteria.speed_tolerance_mps
        if not inside:
            self._stable_since_s = None
        elif self._stable_since_s is None:
            self._stable_since_s = simulation_time_s
        duration = 0.0 if self._stable_since_s is None else simulation_time_s - self._stable_since_s
        return ArrivalStatus(position_error, speed, duration, inside, inside and duration >= self.criteria.hold_duration_s)
