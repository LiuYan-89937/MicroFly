"""连续观测与可选专家多项式；直接代价训练只依赖观测和场景上下文。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..planner.trajectory import TrajectorySamples, sample_polynomial


@dataclass(frozen=True)
class ExpertTrajectories:
    """专家系数 [B,L,M,P,3]，原始时域 [B,L,1]，有效标记 [B,L,M]。

    系数使用原始时域的归一化时间，坐标为各决策时刻固定的局部 FLU。
    支持任意多项式阶数，P 为系数数量；同一时刻的候选共用原始时域。
    """

    coefficients: Tensor
    horizon_s: Tensor
    valid: Tensor

    def validate(self, prefix: tuple[int, ...], maximum_s: float, candidate_count: int) -> None:
        shape = self.coefficients.shape
        if (
            len(shape) != len(prefix) + 3 or shape[:len(prefix)] != prefix
            or shape[-1] != 3 or shape[-2] == 0 or shape[-3] == 0
            or self.valid.shape != (*prefix, shape[-3]) or self.valid.dtype != torch.bool
            or self.horizon_s.shape != (*prefix, 1)
        ):
            raise ValueError("专家系数、时域与有效标记的形状须符合 [B,L,M,P,3]、[B,L,1]、[B,L,M]。")
        if not torch.all(torch.isfinite(self.horizon_s) & (self.horizon_s > 0)):
            raise ValueError("专家原始时域必须为正且有限。")
        has_expert = self.valid.any(dim=-1, keepdim=True)
        if torch.any(has_expert & (self.horizon_s < maximum_s)):
            raise ValueError("有效专家轨迹未覆盖训练时域上限；须补采长轨迹，不能外推已有标签。")
        if torch.any(self.valid.sum(dim=-1) > candidate_count):
            raise ValueError("有效专家数量超过模型候选数量，无法进行一对一匹配。")
        if not torch.isfinite(self.coefficients[self.valid]).all():
            raise ValueError("有效专家轨迹的系数必须有限。")

    def sample_prefix(self, horizon_s: Tensor, fractions: Tensor) -> TrajectorySamples:
        """在 t=T_query×fractions 读取原专家轨迹；原有速度、加速度和几何保持一致。"""
        if torch.any(self.valid.any(dim=-1, keepdim=True) & (horizon_s > self.horizon_s)):
            raise ValueError("请求的标签时域超出有效专家轨迹。")
        # 无效槽位只参与张量占位；屏蔽其中的 NaN，匹配时再按 valid 完全排除。
        coefficients = torch.where(self.valid[..., None, None], self.coefficients.float(), 0)
        time = horizon_s.to(coefficients) * fractions.to(coefficients) / self.horizon_s.to(coefficients)
        return sample_polynomial(coefficients, self.horizon_s, time)


@dataclass(frozen=True)
class TrajectoryTrainingBatch:
    """一个批次由等长的连续轨迹或连续分块组成；不复制未来帧或填充观测。

    observations 包含模型约定的观测字段，前缀为 [B,L]。context 保存代价模块
    所需的场景编号、世界位姿、任务实际质量/最大推力/重力等张量。
    experts=None 表示此记录没有专家标注；已标注记录用 valid 保留搜索失败帧。
    """

    observations: dict[str, Tensor]
    experts: ExpertTrajectories | None
    context: dict[str, Tensor]

    def to(self, device: torch.device | str) -> "TrajectoryTrainingBatch":
        """计算张量移动设备；双精度审计时间保留 CPU，避免改变原始时刻精度。"""
        audit_times = {"simulation_time_s", "sample_grid_time_s", "state_bracket_time_s"}
        return TrajectoryTrainingBatch(
            {key: value.to(device) for key, value in self.observations.items()},
            None if self.experts is None else ExpertTrajectories(
                self.experts.coefficients.to(device), self.experts.horizon_s.to(device),
                self.experts.valid.to(device),
            ),
            {key: value.cpu() if key in audit_times else value.to(device) for key, value in self.context.items()},
        )

    def time_slice(self, start: int, stop: int) -> "TrajectoryTrainingBatch":
        """返回同一批任务的连续分块；状态生命周期由训练运行器管理。"""
        return TrajectoryTrainingBatch(
            {key: value[:, start:stop] for key, value in self.observations.items()},
            None if self.experts is None else ExpertTrajectories(
                self.experts.coefficients[:, start:stop], self.experts.horizon_s[:, start:stop],
                self.experts.valid[:, start:stop],
            ),
            {key: value[:, start:stop] for key, value in self.context.items()},
        )


class TrajectoryEpisodeDataset(Dataset):
    """每个文件是一条已适配的连续记录；文件列表由场景/轨迹划分结果显式提供。

    .pt 文件包含 observations、context，以及可选的 experts。这里不猜测
    Agile Autonomy CSV 的单位或坐标系，也不把其原始代价用作学生代价标签。
    """

    def __init__(self, paths: Sequence[str | Path]) -> None:
        self.paths = tuple(Path(path) for path in paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        return torch.load(self.paths[index], map_location="cpu", weights_only=True)


def collate_episodes(episodes: list[dict]) -> TrajectoryTrainingBatch:
    """堆叠等长记录；M、P 不同时应由标签适配器提供统一槽位和有效标记。"""
    def stack_group(name: str) -> dict[str, Tensor]:
        keys = episodes[0][name].keys()
        if any(episode[name].keys() != keys for episode in episodes):
            raise ValueError(f"同一批次的 {name} 字段必须一致。")
        return {key: torch.stack([episode[name][key] for episode in episodes]) for key in keys}

    has_experts = [episode.get("experts") is not None for episode in episodes]
    if any(has_experts) and not all(has_experts):
        raise ValueError("有标注和无标注记录须分桶组批，不能补造专家槽位。")
    experts = ExpertTrajectories(**stack_group("experts")) if all(has_experts) else None
    return TrajectoryTrainingBatch(stack_group("observations"), experts, stack_group("context"))

def training_batch(frames):
    values = [{name: torch.stack([frame[group][name] for frame in frames])[None]
               for name in frames[0][group]} for group in ('observations', 'context')]
    return TrajectoryTrainingBatch(values[0], None, values[1])
