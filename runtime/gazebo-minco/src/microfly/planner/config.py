"""时空感知与轨迹预测的配置；预测时域与物理量缩放由实验配置统一提供。"""

from dataclasses import dataclass
from math import isfinite

from ..config import VisionConfig


@dataclass(frozen=True)
class RetinaConfig:
    """六角视网膜映射：像素间距、采样孔径及读出位置的下采样倍率。"""

    column_pitch_px: float
    aperture_px: int
    readout_stride: int
    missing_stimulus: str

    def __post_init__(self) -> None:
        if not isfinite(self.column_pitch_px) or self.column_pitch_px <= 0:
            raise ValueError("视网膜列间距必须为正且有限，单位为像素。")
        if self.aperture_px <= 0 or self.aperture_px % 2 != 1 or self.readout_stride <= 0:
            raise ValueError("采样孔径必须为正奇数，读出倍率必须为正整数。")
        if self.missing_stimulus not in ("learned_baseline", "zero"):
            raise ValueError("缺测刺激须选择 learned_baseline 或 zero。")


@dataclass(frozen=True)
class CircuitConfig:
    """固定采样周期内执行若干次神经动力学积分，不把时间戳作为网络输入。"""

    sample_period_s: float
    integration_substeps: int
    warmup_frames: int
    strength_mode: str

    def __post_init__(self) -> None:
        if not isfinite(self.sample_period_s) or self.sample_period_s <= 0:
            raise ValueError("图像采样周期必须为正且有限。")
        if self.integration_substeps <= 0:
            raise ValueError("积分子步数必须为正整数。")
        if not isinstance(self.warmup_frames, int) or self.warmup_frames < 0:
            raise ValueError("预热帧数须为非负整数。")
        if self.strength_mode not in ("per_edge", "shared"):
            raise ValueError("连接强度模式须选择 per_edge 或 shared。")

    @property
    def integration_dt_s(self) -> float:
        return self.sample_period_s / self.integration_substeps


@dataclass(frozen=True)
class MotionPrimitiveConfig:
    """运动坐标中的候选分工；加速度尺度从实验配置装配，不重复填写。"""

    directions: tuple[tuple[float, float, float], ...]
    anchor_fraction: float
    residual_fraction: float
    horizontal_acceleration_mps2: float
    vertical_acceleration_range_mps2: tuple[float, float]
    longitudinal_mode: str = "acceleration_residual"
    transverse_mode: str = "acceleration_residual"
    speed_activation: str = "sigmoid"

    def __post_init__(self) -> None:
        if self.speed_activation not in ("sigmoid", "softsign"):
            raise ValueError("速度比例映射须选择 sigmoid 或 softsign。")
        if self.longitudinal_mode not in ("acceleration_residual", "speed_target"):
            raise ValueError("前向控制须选择 acceleration_residual 或 speed_target。")
        if self.transverse_mode not in ("acceleration_residual", "velocity_target"):
            raise ValueError("横向/竖直控制须选择 acceleration_residual 或 velocity_target。")
        if not 0 < self.residual_fraction < self.anchor_fraction <= 1:
            raise ValueError("修正比例须为正且小于锚点比例，锚点比例不超过 1。")
        if not self.directions or any(len(d) != 3 or any(not isfinite(v) or abs(v) > 1 for v in d)
                                      for d in self.directions):
            raise ValueError("每个运动原语须给出三个 [-1,1] 内的方向分量。")
        low, high = self.vertical_acceleration_range_mps2
        if not (isfinite(self.horizontal_acceleration_mps2) and self.horizontal_acceleration_mps2 > 0
                and isfinite(low) and isfinite(high) and low < 0 < high):
            raise ValueError("运动原语需要正的水平加速度尺度及包含零的竖直范围。")


@dataclass(frozen=True)
class TrajectoryConfig:
    """候选轨迹的数量、预测时域、网络宽度及量纲缩放；缩放不等于限幅。"""

    candidate_count: int
    decoder_layers: int
    head_hidden_dim: int
    horizon_s: float  # 固定预测时域，不作为逐帧条件输入。
    reference_time_s: float  # 角速度与运动残差的单位换算尺度，与预测长度分开。
    position_scale_m: float  # 相对目标输入与参考时域下的位置残差尺度。
    velocity_scale_mps: float  # 当前速度、巡航速度与参考时域下的速度残差尺度。
    acceleration_scale_mps2: float
    motion_primitives: MotionPrimitiveConfig | None = None
    boundary_state_source: str = "observation"
    condition_on_cruise_speed: bool = True

    def __post_init__(self) -> None:
        if self.boundary_state_source not in ("observation", "execution_reference", "observation_pv_reference_a"):
            raise ValueError("轨迹起点须为实测状态、完整执行参考，或实测位置速度配合参考加速度。")
        dimensions = (self.candidate_count, self.decoder_layers, self.head_hidden_dim)
        scales = (
            self.horizon_s, self.reference_time_s, self.position_scale_m,
            self.velocity_scale_mps, self.acceleration_scale_mps2,
        )
        if any(value <= 0 for value in dimensions):
            raise ValueError("轨迹候选数、解码层数和隐藏维度必须为正整数。")
        if any(not isfinite(value) or value <= 0 for value in scales):
            raise ValueError("轨迹时域和量纲缩放必须为正且有限。")
        if self.motion_primitives is not None and len(self.motion_primitives.directions) != self.candidate_count:
            raise ValueError("运动原语数量须与候选数量一致。")


@dataclass(frozen=True)
class FusionConfig:
    """先按视线关联时序特征，再由 VisionConfig 指定空间关系层数。"""

    layers: int

    def __post_init__(self) -> None:
        if not isinstance(self.layers, int) or self.layers < 0:
            raise ValueError("融合层数须为非负整数；零层保留为不读取时序特征的消融入口。")


@dataclass(frozen=True)
class PlannerConfig:
    vision: VisionConfig
    retina: RetinaConfig
    circuit: CircuitConfig
    trajectory: TrajectoryConfig
    fusion: FusionConfig
