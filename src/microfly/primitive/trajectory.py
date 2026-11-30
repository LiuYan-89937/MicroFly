"""单段五次时间轨迹；公共输出为秒制升幂系数，网络只预测三阶至五阶。"""
from dataclasses import dataclass
from math import isfinite
import torch
from torch import Tensor
from ..planner.trajectory import sample_polynomial

DEGREE = 5
FREE_ORDERS = (3, 4, 5)
AXES = 3
FREE_DIM = len(FREE_ORDERS) * AXES
REPRESENTATION = 'single_quintic_seconds_v1'


@dataclass(frozen=True)
class PrimitiveTrajectory:
    coefficients: Tensor  # [...,6,3]，p(t)=Σ c[k]t^k，t 单位秒，固定观察时刻 FLU
    horizon_s: float

    def __post_init__(self):
        if self.coefficients.shape[-2:] != (DEGREE+1, AXES):
            raise ValueError('单段轨迹必须有 [...,6,3] 秒制系数。')
        if not isfinite(self.horizon_s) or self.horizon_s <= 0:
            raise ValueError('轨迹时域必须为有限正值。')

    @classmethod
    def from_tail(cls, tail, velocity, acceleration, horizon_s):
        if tail.shape[-2:] != (len(FREE_ORDERS), AXES) or velocity.shape != tail.shape[:-2]+(AXES,) or acceleration.shape != velocity.shape:
            raise ValueError('高阶系数与当前速度、加速度的批次维度必须一致。')
        boundary = torch.stack((torch.zeros_like(velocity), velocity, acceleration/2), dim=-2)
        return cls(torch.cat((boundary, tail), dim=-2), horizon_s)

    @property
    def normalized_coefficients(self):
        """仅作解析换元 u=t/T，保留原物理曲线；不改变系数 MSE 的定义。"""
        powers = torch.arange(DEGREE+1, device=self.coefficients.device, dtype=self.coefficients.dtype)
        return self.coefficients * self.horizon_s**powers[:, None]

    @property
    def endpoint(self):
        return self.normalized_coefficients.sum(dim=-2)

    def sample(self, times_s):
        if times_s.ndim != 1 or not torch.isfinite(times_s).all() or ((times_s < 0) | (times_s > self.horizon_s)).any():
            raise ValueError('求值时刻须为 [0,T] 内有限秒数。')
        duration = self.coefficients.new_full((*self.coefficients.shape[:-2], 1), self.horizon_s)
        return sample_polynomial(self.normalized_coefficients.unsqueeze(-3), duration, times_s/self.horizon_s)

    def select(self, mask):
        return PrimitiveTrajectory(self.coefficients[mask], self.horizon_s)
