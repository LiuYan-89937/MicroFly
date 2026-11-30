"""由轨迹平移状态检查名义推力与倾角；复用连续多项式包络。"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import cos, radians, sin

import torch
from torch import Tensor, nn

from ..planner.trajectory import TrajectoryPrediction, differentiate_polynomial, polynomial_interval_bounds
from .data import ExpertTrajectories, TrajectoryTrainingBatch
from .experiment import DynamicsLimits, PhysicalScales


def isotropic_acceleration_limit(context: Mapping[str, Tensor], limits: DynamicsLimits) -> Tensor:
    """由既有物理边界计算任意方向均可采用的保守平移加速度半径。

    加速度球须同时落入水平/竖直范围、倾角锥以及以重力为中心的推力球。
    用于目标附近的制动速度参考；完整轨迹仍由 DynamicsCostEvaluator 求值。
    """
    gravity = torch.linalg.vector_norm(context["gravity_world_mps2"].float(), dim=-1, keepdim=True)
    specific_thrust = (context["maximum_thrust_n"].float() * limits.usable_thrust_fraction
                       / context["mass_kg"].float())
    low, high = limits.vertical_acceleration_range_mps2
    translation_limit = min(limits.horizontal_acceleration_limit_mps2, -low, high)
    return torch.minimum(gravity * sin(radians(limits.tilt_limit_deg)), specific_thrust - gravity).clamp(
        min=0, max=translation_limit,
    )


@dataclass(frozen=True)
class DynamicsEvaluation:
    """各约束保存整段轨迹最坏的归一化超限量；零表示满足当前保守判据。"""

    cost: Tensor
    violations: dict[str, Tensor]
    meets_limits: Tensor  # 用于统计及采集/专家验收；网络预测的训练和排序不据此剔除。


class DynamicsCostEvaluator(nn.Module):
    """平动模型 F=m(a-g) 的可微软约束，不包含力矩分配和电机瞬态。

    质量、最大物理推力和重力来自本条任务的真实参数；包含已注入的随机化。
    水平/竖直由重力方向定义，局部 FLU 坐标通过当前固定旋转变换到世界系。
    """

    def __init__(self, limits: DynamicsLimits, scales: PhysicalScales, interval_count: int,
                 *, penalty: str = "squared_hinge") -> None:
        super().__init__()
        if interval_count < 1:
            raise ValueError("动力学连续检查区间数必须为正。")
        self.limits = limits
        self.scales = scales
        self.interval_count = interval_count
        if penalty not in ("hinge", "squared_hinge"):
            raise ValueError("动力学软损失须选择 hinge 或 squared_hinge。")
        self.penalty = penalty
        self.tilt_cosine = cos(radians(limits.tilt_limit_deg))

    def forward(self, prediction: TrajectoryPrediction, batch: TrajectoryTrainingBatch) -> Tensor:
        return self.evaluate(prediction.coefficients, prediction.horizon_s, batch.context).cost

    def evaluate(
        self, coefficients: Tensor, horizon_s: Tensor, context: Mapping[str, Tensor],
    ) -> DynamicsEvaluation:
        self._validate_context(coefficients, horizon_s, context)
        with torch.autocast(device_type=coefficients.device.type, enabled=False):
            rotation = context["world_from_local_rotation"].float()
            gravity = context["gravity_world_mps2"].float()
            gravity_norm = torch.linalg.vector_norm(gravity, dim=-1, keepdim=True)
            up = -gravity / gravity_norm
            world = torch.einsum("...ij,...kpj->...kpi", rotation, coefficients.float())
            velocity = differentiate_polynomial(world, horizon_s)
            acceleration = differentiate_polynomial(velocity, horizon_s)
            vertical = (acceleration * up[..., None, None, :]).sum(dim=-1, keepdim=True)
            horizontal = acceleration - vertical * up[..., None, None, :]

            vc, vr = polynomial_interval_bounds(velocity, self.interval_count)
            ac, ar = polynomial_interval_bounds(acceleration, self.interval_count)
            hc, hr = polynomial_interval_bounds(horizontal, self.interval_count)
            zc, zr = polynomial_interval_bounds(vertical, self.interval_count)
            vertical_low, vertical_high = zc[..., 0] - zr, zc[..., 0] + zr
            speed_upper = torch.linalg.vector_norm(vc, dim=-1) + vr
            horizontal_upper = torch.linalg.vector_norm(hc, dim=-1) + hr

            # 重力是常量，不改变区间半径。推力轴沿 a-g；cos(theta)|a-g| <= (a-g)·up。
            force_center = ac - gravity[..., None, None, :]
            specific_force_upper = torch.linalg.vector_norm(force_center, dim=-1) + ar
            specific_force_up_lower = vertical_low + gravity_norm[..., None]
            mass = context["mass_kg"].float()[..., None]
            available_thrust = context["maximum_thrust_n"].float()[..., None] * self.limits.usable_thrust_fraction
            low, high = self.limits.vertical_acceleration_range_mps2
            violations = {
                "speed": (speed_upper - self.limits.speed_limit_mps) / self.limits.speed_limit_mps,
                "horizontal_acceleration": (horizontal_upper - self.limits.horizontal_acceleration_limit_mps2)
                / self.limits.horizontal_acceleration_limit_mps2,
                "vertical_acceleration_low": (low - vertical_low) / self.scales.acceleration_scale_mps2,
                "vertical_acceleration_high": (vertical_high - high) / self.scales.acceleration_scale_mps2,
                "tilt": (self.tilt_cosine * specific_force_upper - specific_force_up_lower) / gravity_norm[..., None],
                "thrust": (mass * specific_force_upper - available_thrust) / available_thrust,
            }
            # 每项取最坏连续区间，不能用时间平均掩盖短时超限；各项无额外隐含权重。
            violations = {name: torch.relu(value).amax(dim=-1) for name, value in violations.items()}
            stacked = torch.stack(tuple(violations.values()), dim=-1)
            # hinge 在刚超限时保留有限斜率；平方项保留用于同数据消融。
            # 只改变软损失的形状，物理边界、验收统计和候选数量均保持不变。
            penalty = stacked if self.penalty == "hinge" else stacked.square()
            return DynamicsEvaluation(penalty.sum(dim=-1), violations, (stacked == 0).all(dim=-1))

    @torch.no_grad()
    def valid_experts(self, experts: ExpertTrajectories, context: Mapping[str, Tensor]) -> Tensor:
        """用同一动力学判据筛选完整原专家轨迹，保留此前的无效标记。"""
        coefficients = torch.where(experts.valid[..., None, None], experts.coefficients, 0)
        return experts.valid & self.evaluate(coefficients, experts.horizon_s, context).meets_limits

    @staticmethod
    def _validate_context(coefficients: Tensor, horizon_s: Tensor, context: Mapping[str, Tensor]) -> None:
        prefix = coefficients.shape[:-3]
        shapes = {
            "world_from_local_rotation": (*prefix, 3, 3),
            "gravity_world_mps2": (*prefix, 3),
            "mass_kg": (*prefix, 1),
            "maximum_thrust_n": (*prefix, 1),
        }
        if any(context[key].shape != shape or context[key].device != coefficients.device for key, shape in shapes.items()):
            raise ValueError("任务动力学参数与世界旋转须和轨迹的批量/时间前缀及设备对应。")
        if horizon_s.shape != (*prefix, 1) or not torch.all(torch.isfinite(horizon_s) & (horizon_s > 0)):
            raise ValueError("动力学求导需要每帧真实的正有限时域。")
        if not torch.isfinite(coefficients).all() or any(not torch.isfinite(context[key]).all() for key in shapes):
            raise ValueError("动力学轨迹与任务参数须有限。")
        if any(torch.any(context[key] <= 0) for key in ("mass_kg", "maximum_thrust_n")) or torch.any(
            torch.linalg.vector_norm(context["gravity_world_mps2"], dim=-1) == 0,
        ):
            raise ValueError("质量和最大推力须为正，重力向量不能为零。")
