"""评分、碰撞求值与损失权重配置。"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ScoreLossConfig:
    """评分监督与轨迹物理代价分离，可选择绝对值或候选间的相对值。"""

    mode: str = "raw_mse"
    beta: float | None = None

    def __post_init__(self):
        if self.mode not in ("raw_mse", "log_smooth_l1", "centered_log_smooth_l1"):
            raise ValueError("评分损失须为 raw_mse、log_smooth_l1 或 centered_log_smooth_l1。")
        if self.mode != "raw_mse" and (self.beta is None or not isfinite(self.beta) or self.beta <= 0):
            raise ValueError("对数 SmoothL1 须显式提供正的 beta。")


@dataclass(frozen=True)
class TrajectoryLossWeights:
    """不隐式决定监督与规划的取舍；物理尺度复用模型的 TrajectoryConfig。"""

    position: float
    velocity: float
    acceleration: float
    planning: float
    score: float

    @property
    def uses_imitation(self) -> bool:
        return self.position + self.velocity + self.acceleration > 0

    def __post_init__(self) -> None:
        weights = (self.position, self.velocity, self.acceleration, self.planning, self.score)
        if not all(isfinite(value) and value >= 0 for value in weights) or not any(weights):
            raise ValueError("损失权重须非负且有限，且至少启用一项。")


@dataclass(frozen=True)
class CollisionCostConfig:
    """0.25 m 是已确认的机体外缘余量；区间检查精度须显式提供。"""

    interval_count: int
    safety_margin_m: float = 0.25
    distance_backend: str = "voxel"

    def __post_init__(self) -> None:
        if not isinstance(self.interval_count, int) or self.interval_count < 1:
            raise ValueError("碰撞检查区间数必须为正整数。")
        if not isfinite(self.safety_margin_m) or self.safety_margin_m <= 0:
            raise ValueError("机体外缘安全余量必须为正且有限。")
        if self.distance_backend not in ("voxel", "analytic"):
            raise ValueError("距离查询须选择 voxel 或 analytic。")
