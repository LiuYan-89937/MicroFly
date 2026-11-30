"""读取已确认的实验配置，并转换到模型、损失和固定时域接口。"""

from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 使用同接口的标准 TOML 解析库。
    import tomli as tomllib

from ..planner.config import CircuitConfig, MotionPrimitiveConfig, TrajectoryConfig
from .config import CollisionCostConfig, ScoreLossConfig, TrajectoryLossWeights


@dataclass(frozen=True)
class TimingConfig:
    sample_rate_hz: float
    prediction_horizon_s: float
    maximum_camera_jitter_s: float
    maximum_state_gap_periods: float

    def __post_init__(self) -> None:
        values = (self.sample_rate_hz, self.prediction_horizon_s)
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("采样频率和预测时域必须为正且有限。")
        if not isfinite(self.maximum_camera_jitter_s) or not 0 <= self.maximum_camera_jitter_s < self.sample_period_s / 2 or not (
            isfinite(self.maximum_state_gap_periods) and self.maximum_state_gap_periods > 0
        ):
            raise ValueError("相机时刻容差须小于半个周期，状态插值跨度须为正且有限。")
        steps = self.prediction_horizon_s / self.sample_period_s
        if round(steps) < 1 or not isclose(steps, round(steps)):
            raise ValueError("固定预测时域须为采样周期的正整数倍。")

    @property
    def sample_period_s(self) -> float:
        return 1 / self.sample_rate_hz

    @property
    def maximum_state_gap_s(self) -> float:
        return self.maximum_state_gap_periods * self.sample_period_s


@dataclass(frozen=True)
class DynamicsLimits:
    """规划边界；质量、重力、最大物理推力等参数来自任务实际机体和世界。"""

    speed_limit_mps: float
    horizontal_acceleration_limit_mps2: float
    vertical_acceleration_range_mps2: list[float]
    tilt_limit_deg: float
    usable_thrust_fraction: float

    def __post_init__(self) -> None:
        values = (self.speed_limit_mps, self.horizontal_acceleration_limit_mps2)
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("速度与水平加速度边界必须为正且有限。")
        low, high = self.vertical_acceleration_range_mps2
        if not (isfinite(low) and isfinite(high) and low <= 0 <= high and low < high):
            raise ValueError("垂直加速度区间须有序、有限并包含悬停的零加速度。")
        if not 0 < self.tilt_limit_deg < 90 or not 0 < self.usable_thrust_fraction <= 1:
            raise ValueError("倾角须在 0～90 度之间，可用推力比例须在 (0,1] 内。")


@dataclass(frozen=True)
class ArrivalCriteria:
    """位置、速度同时达标且持续足够时间；判定使用仿真时间。"""

    position_tolerance_m: float
    speed_tolerance_mps: float
    hold_duration_s: float

    def __post_init__(self) -> None:
        values = (self.position_tolerance_m, self.speed_tolerance_mps, self.hold_duration_s)
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("到达容差和持续时长必须为正且有限。")


@dataclass(frozen=True)
class ReferenceTrackingConfig:
    """采集参考留给 PX4 跟踪的余量；专家和学生仍使用 dynamics/collision 的统一验收。"""

    acceleration_fraction: float
    clearance_extra_m: float
    settling_timeout_s: float

    def __post_init__(self) -> None:
        if not 0 < self.acceleration_fraction <= 1 or not (
            isfinite(self.clearance_extra_m) and self.clearance_extra_m >= 0
            and isfinite(self.settling_timeout_s) and self.settling_timeout_s > 0
        ):
            raise ValueError("参考加速度比例须在 (0,1] 内，跟踪净空余量非负，收敛时限为正。")


@dataclass(frozen=True)
class PhysicalScales:
    reference_time_s: float
    position_scale_m: float
    velocity_scale_mps: float
    acceleration_scale_mps2: float
    jerk_scale_mps3: float

    def __post_init__(self) -> None:
        values = (
            self.reference_time_s, self.position_scale_m, self.velocity_scale_mps,
            self.acceleration_scale_mps2, self.jerk_scale_mps3,
        )
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("物理量归一化尺度必须为正且有限。")


@dataclass(frozen=True)
class CollectionConfig:
    """采集协议；场景生成、速度采样与数据集划分由采集流程执行。"""

    vehicle_model: str
    state_source: str
    path_length_range_m: list[float]
    voxel_size_m: float
    speed_bands_mps: list[list[float]]
    speed_band_weights: list[float]
    evaluation_speeds_mps: list[float]
    scene_fractions: dict[str, float]
    split_fractions: dict[str, float]

    def __post_init__(self) -> None:
        if self.state_source not in ("gazebo_ground_truth", "sampled_continuous_kinematics"):
            raise ValueError("状态来源须明确为物理仿真真值或连续运动学采样。")
        ranges = (self.path_length_range_m, *self.speed_bands_mps)
        if not self.vehicle_model or any(
            len(bounds) != 2 or not all(isfinite(value) for value in bounds)
            or not 0 < bounds[0] < bounds[1] for bounds in ranges
        ):
            raise ValueError("采集须明确机型，路径长度及速度档须为有序正有限区间。")
        if not self.speed_bands_mps or len(self.speed_band_weights) != len(self.speed_bands_mps) or any(
            not isfinite(weight) or weight <= 0 for weight in self.speed_band_weights
        ):
            raise ValueError("速度档与正采样权重必须一一对应。")
        if not self.evaluation_speeds_mps or any(
            not isfinite(value) or value <= 0 for value in (self.voxel_size_m, *self.evaluation_speeds_mps)
        ):
            raise ValueError("体素边长与评估速度必须为正且有限。")
        for fractions in (self.scene_fractions, self.split_fractions):
            if not fractions or any(not isfinite(value) or value < 0 for value in fractions.values()) or not isclose(
                sum(fractions.values()), 1,
            ):
                raise ValueError("场景组成与数据划分比例须非负且有限，各自总和为 1。")


@dataclass(frozen=True)
class DynamicsRandomization:
    """任务级倍率；惯量随质量缩放，专家与仿真须共享该任务的采样结果。"""

    mass_scale_range: list[float]
    thrust_coefficient_scale_range: list[float]
    motor_time_constant_scale_range: list[float]

    def __post_init__(self) -> None:
        ranges = (self.mass_scale_range, self.thrust_coefficient_scale_range, self.motor_time_constant_scale_range)
        if any(
            len(bounds) != 2 or not all(isfinite(value) for value in bounds)
            or not 0 < bounds[0] <= bounds[1] for bounds in ranges
        ):
            raise ValueError("动力学随机化倍率须为有序正有限区间。")


@dataclass(frozen=True)
class TrajectoryExperimentConfig:
    timing: TimingConfig
    dynamics: DynamicsLimits
    arrival: ArrivalCriteria
    reference_tracking: ReferenceTrackingConfig
    collision: CollisionCostConfig
    normalization: PhysicalScales
    collection: CollectionConfig
    randomization: DynamicsRandomization
    loss_weights: TrajectoryLossWeights
    planning_weights: dict[str, float]
    training_mode: str = "expert_imitation"
    score_loss: ScoreLossConfig = ScoreLossConfig()
    navigation_mode: str = "local_reference"
    dynamics_penalty: str = "squared_hinge"

    def __post_init__(self) -> None:
        if self.dynamics_penalty not in ("hinge", "squared_hinge"):
            raise ValueError("动力学软损失须选择 hinge 或 squared_hinge。")
        if self.navigation_mode not in ("local_reference", "goal_distance", "direction_speed", "forward_progress"):
            raise ValueError("导航模式须为 local_reference、goal_distance、direction_speed 或 forward_progress。")
        if self.training_mode not in ("trajectory_cost", "expert_imitation"):
            raise ValueError("训练方式须为 trajectory_cost 或 expert_imitation。")
        if self.training_mode == "trajectory_cost" and (
            self.loss_weights.uses_imitation or self.loss_weights.planning <= 0
        ):
            raise ValueError("直接代价训练须关闭三项模仿损失，并启用 planning 损失。")
        speeds = [band[1] for band in self.collection.speed_bands_mps] + self.collection.evaluation_speeds_mps
        if any(speed > self.dynamics.speed_limit_mps for speed in speeds):
            raise ValueError("采集与评估速度不能超过本实验的规划速度边界。")

    @classmethod
    def load(cls, path: str | Path) -> "TrajectoryExperimentConfig":
        with Path(path).open("rb") as stream:
            data = tomllib.load(stream)
        return cls(
            timing=TimingConfig(**data["timing"]), dynamics=DynamicsLimits(**data["dynamics"]),
            arrival=ArrivalCriteria(**data["arrival"]), collision=CollisionCostConfig(**data["collision"]),
            reference_tracking=ReferenceTrackingConfig(**data["reference_tracking"]),
            normalization=PhysicalScales(**data["normalization"]), collection=CollectionConfig(**data["collection"]),
            randomization=DynamicsRandomization(**data["randomization"]),
            loss_weights=TrajectoryLossWeights(**data["loss"]["supervision"]),
            planning_weights=data["loss"]["planning"],
            # 没有 mode 的既有配置仍明确按原专家监督协议读取。
            training_mode=data["loss"].get("mode", "expert_imitation"),
            score_loss=ScoreLossConfig(**data["loss"].get("score_regression", {})),
            navigation_mode=data["loss"].get("navigation_mode", "local_reference"),
            dynamics_penalty=data["loss"].get("dynamics_penalty", "squared_hinge"),
        )

    def trajectory_config(self, *, candidate_count: int, decoder_layers: int, head_hidden_dim: int,
                          motion_primitives: dict | None = None,
                          boundary_state_source: str = "observation",
                          condition_on_cruise_speed: bool = True) -> TrajectoryConfig:
        """结构规模仍由网络配置提供；已确认的时域与缩放在模型和监督中共用。"""
        scales = self.normalization
        primitives = None
        if motion_primitives is not None:
            options = dict(motion_primitives)
            options['directions'] = tuple(tuple(direction) for direction in options['directions'])
            primitives = MotionPrimitiveConfig(**options,
                horizontal_acceleration_mps2=self.dynamics.horizontal_acceleration_limit_mps2,
                vertical_acceleration_range_mps2=tuple(self.dynamics.vertical_acceleration_range_mps2))
        return TrajectoryConfig(
            candidate_count=candidate_count, decoder_layers=decoder_layers, head_hidden_dim=head_hidden_dim,
            horizon_s=self.timing.prediction_horizon_s, reference_time_s=scales.reference_time_s,
            position_scale_m=scales.position_scale_m,
            velocity_scale_mps=scales.velocity_scale_mps, acceleration_scale_mps2=scales.acceleration_scale_mps2,
            motion_primitives=primitives,
            boundary_state_source=boundary_state_source,
            condition_on_cruise_speed=condition_on_cruise_speed,
        )

    def circuit_config(
        self, *, integration_substeps: int, warmup_frames: int, strength_mode: str,
    ) -> CircuitConfig:
        """观测周期与采集频率同源；积分、预热与强度共享模式由网络配置给出。"""
        return CircuitConfig(
            sample_period_s=self.timing.sample_period_s,
            integration_substeps=integration_substeps,
            warmup_frames=warmup_frames,
            strength_mode=strength_mode,
        )
