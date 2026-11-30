"""FlyVis 视网膜与真实时间积分配置。"""
from dataclasses import dataclass
from math import isfinite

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
        if self.strength_mode != "shared":
            raise ValueError("当前模型仅使用上游共享连接强度。")

    @property
    def integration_dt_s(self) -> float:
        return self.sample_period_s / self.integration_substeps
