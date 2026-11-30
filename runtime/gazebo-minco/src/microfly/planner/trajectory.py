"""端点约束的可微五次轨迹；时间系数统一使用归一化时间 s=t/T。"""

from dataclasses import dataclass
from math import comb, factorial, sqrt

import torch
from torch import Tensor


def _quintic_tail(position_residual: Tensor, velocity_residual: Tensor, acceleration_residual: Tensor) -> tuple[Tensor, ...]:
    """由归一化时间下的三个末端残差解出高阶项；两种输入形式共用同一解析解。"""
    return (
        10 * position_residual - 4 * velocity_residual + acceleration_residual / 2,
        -15 * position_residual + 7 * velocity_residual - acceleration_residual,
        6 * position_residual - 3 * velocity_residual + acceleration_residual / 2,
    )


def quintic_coefficients(
    start_position: Tensor, start_velocity: Tensor, start_acceleration: Tensor,
    end_position: Tensor, end_velocity: Tensor, end_acceleration: Tensor,
    horizon_s: Tensor | float,
) -> Tensor:
    """边界状态 [...,K,3]，时域 [...,1] 或标量，返回 [...,K,6,3] 米制系数。"""
    p0, v0, a0, p1, v1, a1 = torch.broadcast_tensors(
        start_position, start_velocity, start_acceleration,
        end_position, end_velocity, end_acceleration,
    )
    horizon_s = torch.as_tensor(horizon_s, device=p0.device, dtype=p0.dtype).unsqueeze(-1)
    c0 = p0
    c1 = v0 * horizon_s
    c2 = a0 * horizon_s ** 2 / 2
    position_residual = p1 - c0 - c1 - c2
    velocity_residual = v1 * horizon_s - c1 - 2 * c2
    acceleration_residual = a1 * horizon_s ** 2 - 2 * c2
    # 六个边界条件的解析解；这里的常数是多项式约束系数，不是飞行规则。
    c3, c4, c5 = _quintic_tail(position_residual, velocity_residual, acceleration_residual)
    return torch.stack((c0, c1, c2, c3, c4, c5), dim=-2)


def quintic_from_motion_residuals(
    start_position: Tensor, start_velocity: Tensor, start_acceleration: Tensor,
    position_rate: Tensor, velocity_rate: Tensor, acceleration_rate: Tensor,
    horizon_s: Tensor,
) -> Tensor:
    """三个残差均以 m/s³ 表示，分别产生 T³、T²、T 量级的末端修正。

    pT=p0+v0*T+a0*T²/2+rp*T³，vT=v0+a0*T+rv*T²，aT=a0+ra*T。
    直接构造系数，避免短 T 下先相加再相减所产生的浮点消去误差。
    有限残差对应有限 jerk；动力学与碰撞仍由统一求值器检查。
    """
    p0, v0, a0, rp, rv, ra = torch.broadcast_tensors(
        start_position, start_velocity, start_acceleration, position_rate, velocity_rate, acceleration_rate,
    )
    duration = horizon_s.to(p0).unsqueeze(-1)
    tail = _quintic_tail(rp, rv, ra)
    return torch.stack((
        p0, v0 * duration, a0 * duration.square() / 2,
        *(coefficient * duration ** 3 for coefficient in tail),
    ), dim=-2)


def quintic_from_acceleration_controls(
    start_velocity: Tensor, start_acceleration: Tensor, controls: Tensor, horizon_s: Tensor,
) -> Tensor:
    """积分三次 Bézier 加速度，得到同一格式的五次位置多项式。

    controls 为 [...,K,3,3]，包含三个可学习加速度控制点；第一个控制点
    固定为规划起点 a0（来自观测或执行参考，由调用方明确选择）。九个输出
    保持九个自由度，并连续接上起点速度、加速度。控制点不要求飞机逐个经过。
    """
    a1, a2, a3 = controls.unbind(dim=-2)
    v0, a0, a1, a2, a3 = torch.broadcast_tensors(start_velocity, start_acceleration, a1, a2, a3)
    duration = horizon_s.to(controls).unsqueeze(-1)
    # 先将 Bernstein 基转为幂基，再对时间积分两次；常数来自解析积分。
    return torch.stack((
        torch.zeros_like(v0), v0 * duration, a0 * duration.square() / 2,
        (a1 - a0) * duration.square() / 2,
        (a0 - 2 * a1 + a2) * duration.square() / 4,
        (-a0 + 3 * a1 - 3 * a2 + a3) * duration.square() / 20,
    ), dim=-2)


@dataclass(frozen=True)
class TrajectorySamples:
    """形状 [...,K,S,3]；导数分别为 m/s、m/s²、m/s³。"""

    position: Tensor
    velocity: Tensor
    acceleration: Tensor
    jerk: Tensor


def _evaluate_polynomial(coefficients: Tensor, normalized_times: Tensor) -> Tensor:
    """按升幂系数求值；复用于轨迹导数采样和连续区间包络。"""
    time = normalized_times.to(coefficients)
    powers = torch.arange(coefficients.shape[-2], device=time.device, dtype=time.dtype)
    return torch.einsum("...kpd,...sp->...ksd", coefficients, time[..., None] ** powers)


def polynomial_interval_bounds(coefficients: Tensor, interval_count: int) -> tuple[Tensor, Tensor]:
    """用球包住每个连续时间区间的整段多项式，返回球心和位移半径。

    系数 [...,K,P,D]；输出 [...,K,I,D] 与 [...,K,I]。在各区间中点展开
    精确的有限 Taylor 多项式，用三角不等式约束区间内任意位置与中点的距离。
    I 由调用方配置；增大 I 会收紧包络，不依赖相机帧率或隐含速度上限。
    """
    if interval_count < 1:
        raise ValueError("多项式包络的连续区间数量必须为正整数。")
    midpoints = (torch.arange(interval_count, device=coefficients.device) + 0.5) / interval_count
    centers = _evaluate_polynomial(coefficients, midpoints)
    radii = torch.zeros_like(centers[..., 0])
    half_width = 1 / (2 * interval_count)
    for order in range(1, coefficients.shape[-2]):
        factors = coefficients.new_tensor([comb(power, order) for power in range(order, coefficients.shape[-2])])
        shifted = _evaluate_polynomial(coefficients[..., order:, :] * factors[:, None], midpoints)
        radii = radii + torch.linalg.vector_norm(shifted, dim=-1) * half_width ** order
    return centers, radii


def differentiate_polynomial(coefficients: Tensor, horizon_s: Tensor, order: int = 1) -> Tensor:
    """对实际时间 t 求导，结果仍用 s=t/T 表示；常数的导数保留一个零系数。"""
    duration = horizon_s.to(coefficients)[..., None, None]
    for _ in range(order):
        if coefficients.shape[-2] == 1:
            return coefficients * 0
        powers = torch.arange(1, coefficients.shape[-2], device=coefficients.device, dtype=coefficients.dtype)
        coefficients = coefficients[..., 1:, :] * powers[:, None] / duration
    return coefficients


def polynomial_mean_squared_norm(coefficients: Tensor) -> Tensor:
    """解析计算 ∫₀¹ ||q(s)||² ds，返回 [...,K]。

    转到归一化的移位 Legendre 正交基后累加系数平方，避免直接把正负交叉项
    相加得到负的积分值。矩阵元素来自单项式与 Legendre 多项式的解析积分。
    """
    count = coefficients.shape[-2]
    projection = coefficients.new_tensor([
        [sqrt(2 * order + 1) * factorial(power) ** 2
         / (factorial(power - order) * factorial(power + order + 1))
         if power >= order else 0 for power in range(count)]
        for order in range(count)
    ])
    orthogonal = torch.einsum("np,...kpd->...knd", projection, coefficients)
    return orthogonal.square().sum(dim=(-2, -1))


def sample_polynomial(
    coefficients: Tensor, horizon_s: Tensor, normalized_times: Tensor,
) -> TrajectorySamples:
    """通用多项式采样：系数 [...,K,P,3]，时域 [...,1]，归一化时刻 [...,S]。

    支持专家原有的多项式阶数；导数按实际秒制时域计算，不重新拟合专家路径。
    """
    samples = []
    for derivative in range(4):
        samples.append(_evaluate_polynomial(coefficients, normalized_times))
        if derivative < 3:
            coefficients = differentiate_polynomial(coefficients, horizon_s)
    return TrajectorySamples(*samples)


@dataclass(frozen=True)
class TrajectoryPrediction:
    """所有候选轨迹和预测代价；训练时保留全部候选，不经过 argmin。"""

    coefficients: Tensor
    costs: Tensor
    horizon_s: Tensor  # [...,1]，每个观测时刻的所有候选共用一个预测时域。

    def sample(self, times_s: Tensor) -> TrajectorySamples:
        """用一维秒制时间 [S] 采样；调用方选择 [0,T] 内需要的时刻。"""
        time = times_s.to(self.coefficients) / self.horizon_s.to(self.coefficients)
        return sample_polynomial(self.coefficients, self.horizon_s, time)

    def sample_normalized(self, fractions: Tensor) -> TrajectorySamples:
        """用公共 [S] 网格采样各自的 [0,T]；批量轨迹求值使用此接口。"""
        time = fractions.to(self.coefficients).expand(*self.horizon_s.shape[:-1], -1)
        return sample_polynomial(self.coefficients, self.horizon_s, time)

    def best(self) -> "TrajectoryPrediction":
        """只按网络代价排序，供分析预测使用；执行前使用 selection 的独立检查入口。"""
        index = self.costs.argmin(dim=-1, keepdim=True)
        coefficients = self.coefficients.gather(
            -3, index[..., None, None].expand(*index.shape, *self.coefficients.shape[-2:]),
        )
        return TrajectoryPrediction(coefficients, self.costs.gather(-1, index), self.horizon_s)
