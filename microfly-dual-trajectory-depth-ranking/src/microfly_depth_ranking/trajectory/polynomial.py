"""单段五次多项式的公共解析运算；内部使用 u=t/T。"""
from dataclasses import dataclass
from math import comb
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


def restrict_polynomial(coefficients: Tensor, start_fraction: Tensor, end_fraction: Tensor) -> Tensor:
    """Exact coefficients on a subinterval, in its own normalized time [0,1]."""
    start = torch.as_tensor(start_fraction, device=coefficients.device, dtype=coefficients.dtype)
    span = torch.as_tensor(end_fraction, device=coefficients.device, dtype=coefficients.dtype)-start
    if bool(((start < 0) | (span <= 0) | (start+span > 1)).any()):
        raise ValueError('Polynomial restriction must be inside its physical segment.')
    result = []
    for order in range(coefficients.shape[-2]):
        result.append(sum(comb(power, order)*coefficients[..., power, :]
            *(start**(power-order)*span**order)[..., None]
            for power in range(order, coefficients.shape[-2])))
    return torch.stack(result, -2)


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
