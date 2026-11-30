"""FlyVis 被动点神经元回路；连接强度沿用上游共享分组。"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from .circuit_config import CircuitConfig
from microfly.planner.connectome import ConnectomeAsset


@dataclass(frozen=True)
class CircuitState:
    """每个样本一份神经活动 [B,N]；属于视网膜位置，不是世界坐标地图。"""

    activity: Tensor

    def detach(self) -> "CircuitState":
        """截断反向传播由训练调用方显式决定。"""
        return CircuitState(self.activity.detach())


@dataclass(frozen=True)
class IntegrationTiming:
    """One frame's integration schedule, prepared on the stimulus device."""

    steps: int
    dt: Tensor


class FlyVisCircuit(nn.Module):
    """保留连接图、符号和突触数量；同源/目标类型共用强度参数。"""

    def __init__(self, graph: ConnectomeAsset, config: CircuitConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("source", graph.source.clone())
        self.register_buffer("target", graph.target.clone())
        self.register_buffer("node_type", graph.node_type.clone())
        self.register_buffer("signed_count", (graph.sign * graph.synapse_count).float())
        initial_strength = graph.initial_strength
        self.register_buffer("strength_index", graph.strength_index.clone())
        self.register_buffer("initial_strength", initial_strength.float().clone())
        self.strength = nn.Parameter(self.initial_strength.clone())
        self.bias = nn.Parameter(graph.type_bias.float().clone())
        self.time_constant = nn.Parameter(graph.type_time_constant.float().clone())
        self.current_operator = None

    def _expand_strength(self, values: Tensor) -> Tensor:
        """共享参数表映射回真实连接；同组的所有边汇总梯度。"""
        return values[self.strength_index]

    def initial_state(self, batch_size: int) -> CircuitState:
        # 上游使用静息偏置初始化；它不等于经过输入预热后的稳态。
        activity = self.bias.float()[self.node_type].expand(batch_size, -1)
        return CircuitState(activity)

    def sequence_timing(self, elapsed_s, batch_size: int, length: int, device):
        """Choose each frame's original substeps on CPU, then transfer all dt values together."""
        if elapsed_s is None:
            return (None,) * length
        elapsed = torch.as_tensor(elapsed_s, dtype=torch.float32, device='cpu')
        if tuple(elapsed.shape) != (batch_size, length):
            raise ValueError('时间间隔必须与深度序列批次及帧数一致。')
        if not torch.isfinite(elapsed).all() or not (elapsed > 0).all():
            raise ValueError('每个输入帧需要有限且为正的实际时间间隔。')
        base_dt = self.config.integration_dt_s
        steps = tuple(max(1, math.ceil(float(elapsed[:, index].max()) / base_dt))
                      for index in range(length))
        dt = torch.stack([elapsed[:, index] / count for index, count in enumerate(steps)], dim=1).to(device)
        return tuple(IntegrationTiming(count, dt[:, index, None])
                     for index, count in enumerate(steps))

    def forward(self, stimulus: Tensor, state: CircuitState, elapsed_s=None, *,
                timing: IntegrationTiming | None = None, prepared_current=None) -> CircuitState:
        """同一刺激按真实间隔推进，积分子步不超过原配置步长。"""
        base_dt = self.config.integration_dt_s
        if timing is not None:
            if elapsed_s is not None:
                raise ValueError('不能同时提供原始间隔和预计算积分时间。')
            steps, dt = timing.steps, timing.dt
        elif elapsed_s is None:
            steps = self.config.integration_substeps
            dt = base_dt
        else:
            elapsed = torch.as_tensor(elapsed_s, dtype=torch.float32, device='cpu').reshape(-1)
            if elapsed.numel() != stimulus.shape[0] or not torch.isfinite(elapsed).all() or not (elapsed > 0).all():
                raise ValueError('每个输入帧需要有限且为正的实际时间间隔。')
            steps = max(1, math.ceil(float(elapsed.max()) / base_dt))
            dt = (elapsed / steps).to(stimulus.device)[:, None]
        bias = self.bias.float()[self.node_type]
        tau = self.time_constant.float()[self.node_type].clamp_min(base_dt)
        weight = (self.signed_count.float() * self._expand_strength(self.strength.float().clamp_min(0))
                  if self.current_operator is None else None)
        activity = state.activity.float()
        stimulus = stimulus.float()
        if self.current_operator is not None and prepared_current is None:
            prepared_current = self.prepare_current()
        for _ in range(steps):
            if self.current_operator is None:
                messages = activity[:, self.source].relu() * weight
                # 多条突触可汇入同一目标：显式加法归约，保留 ONNX ScatterElements 的语义。
                targets = self.target[None].expand_as(messages)
                current = torch.zeros_like(activity).scatter_add(1, targets, messages)
            else:
                current = self.current_operator(activity, prepared_current)
            activity = activity + (dt / tau) * (-activity + bias + current + stimulus)
        return CircuitState(activity)

    def prepare_current(self):
        if self.current_operator is None:
            return None
        weights = self.signed_count * self._expand_strength(self.strength.clamp_min(0))
        return self.current_operator.prepare(weights)

    @torch.no_grad()
    def project_parameters(self) -> None:
        """在 optimizer.step() 后投影；不在前向中原地修改参数而破坏 BPTT。"""
        self.strength.clamp_(min=0)
        self.time_constant.clamp_(min=self.config.integration_dt_s)

    def strength_prior_loss(self) -> Tensor:
        """按边平均偏离初值的代价；不自动加入训练损失。"""
        return self._expand_strength((self.strength - self.initial_strength).square()).mean()
