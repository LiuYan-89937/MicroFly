"""训练侧深度误差；幅度由标定配置提供，默认关闭，不修改专家或运动真值。"""

from dataclasses import dataclass
from math import isfinite

import torch

from .data import TrajectoryTrainingBatch


@dataclass(frozen=True)
class DepthAugmentationConfig:
    enabled: bool
    inverse_depth_std_range: list[float] | None = None  # 单位 1/m；每条任务固定幅度。
    pixel_dropout_range: list[float] | None = None
    latency_frames_range: list[int] | None = None

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        ranges = (self.inverse_depth_std_range, self.pixel_dropout_range, self.latency_frames_range)
        if any(value is None or len(value) != 2 or not all(isfinite(item) for item in value)
               or not 0 <= value[0] <= value[1] for value in ranges):
            raise ValueError("启用传感器随机化须明确给出有序非负的逆深度噪声、缺测和延迟范围。")
        if self.pixel_dropout_range[1] > 1 or any(not isinstance(value, int) for value in self.latency_frames_range):
            raise ValueError("缺测概率不能超过 1，延迟必须为整数帧数。")


@torch.no_grad()
def augment_depth_batch(
    batch: TrajectoryTrainingBatch, config: DepthAugmentationConfig, generator: torch.Generator,
) -> TrajectoryTrainingBatch:
    """先处理完整 CPU 序列再分块，延迟不会在每个 TBPTT 块边界重新开始。

    初始缺少历史图像的时刻用未知深度零值表示，不从未来复制图像。
    专家、当前状态和目标仍对应当前决策时刻；仅传感器观测有延迟。
    """
    if not config.enabled:
        return batch
    depth = batch.observations["depth_m"].float()
    if depth.device.type != "cpu" or generator.device.type != "cpu":
        raise ValueError("深度增强在记录移入训练设备前使用 CPU 生成器处理。")
    batch_size, frames = depth.shape[:2]
    def sample(bounds):
        low, high = bounds
        return low + (high - low) * torch.rand((batch_size, 1, 1, 1, 1), generator=generator)
    std, dropout = sample(config.inverse_depth_std_range), sample(config.pixel_dropout_range)
    valid = torch.isfinite(depth) & (depth > 0)
    inverse = torch.where(valid, depth, torch.ones_like(depth)).reciprocal()
    inverse = inverse + std * torch.randn(depth.shape, generator=generator)
    valid = valid & (inverse > 0) & (torch.rand(depth.shape, generator=generator) >= dropout)
    noisy = torch.where(valid, torch.where(valid, inverse, torch.ones_like(inverse)).reciprocal(), 0)
    low, high = config.latency_frames_range
    delays = torch.randint(low, high + 1, (batch_size,), generator=generator)
    delayed = torch.zeros_like(noisy)
    available = torch.zeros((batch_size, frames), dtype=torch.bool)
    for item, delay in enumerate(delays.tolist()):
        if delay < frames:
            delayed[item, delay:] = noisy[item, :frames - delay]
            available[item, delay:] = True
    return TrajectoryTrainingBatch(
        {**batch.observations, "depth_m": delayed}, batch.experts,
        {**batch.context, "depth_observation_available": available},
    )
