"""PX4 trajectory tracking design, separate from reference geometry and planning."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrackingDesign:
    velocity_derivative_gain_xy: float
    damping_ratio_xy: float
    compensate_derivative_feedforward: bool
    position_gain_xy: float | None = None
    velocity_gain_xy: float | None = None
    velocity_integral_gain_xy: float | None = None

    def __post_init__(self):
        if self.position_gain_xy is None and self.velocity_gain_xy is None:
            raise ValueError('跟踪设计须指定位置增益或速度增益。')
        gains=[gain for gain in (self.position_gain_xy,self.velocity_gain_xy) if gain is not None]
        values=(*gains,self.velocity_derivative_gain_xy,self.damping_ratio_xy)
        if (not np.isfinite(values).all() or any(gain<=0 for gain in gains)
                or self.velocity_derivative_gain_xy<0 or self.damping_ratio_xy<=0):
            raise ValueError('跟踪增益和阻尼必须有限，位置增益及阻尼比必须为正。')
        if (self.velocity_integral_gain_xy is not None and
                (not np.isfinite(self.velocity_integral_gain_xy) or self.velocity_integral_gain_xy < 0)):
            raise ValueError('水平速度积分增益必须有限且非负。')
        if not isinstance(self.compensate_derivative_feedforward,bool):
            raise ValueError('加速度前馈补偿开关必须为布尔值。')

    @property
    def px4_parameters(self):
        # PX4 velocity D acts on measured acceleration, not acceleration error.
        # Nominal horizontal error dynamics, excluding integral/attitude lag:
        # (1+Kd)e'' + Kv e' + Kv*Kp e = 0.
        # Kv = 4*zeta^2*Kp*(1+Kd) derives a missing gain. When both gains
        # are supplied explicitly, preserve them and do not infer damping.
        relation=4*self.damping_ratio_xy**2*(1+self.velocity_derivative_gain_xy)
        velocity_gain=(self.velocity_gain_xy if self.velocity_gain_xy is not None
                       else relation*self.position_gain_xy)
        position_gain=(self.position_gain_xy if self.position_gain_xy is not None
                       else velocity_gain/relation)
        parameters = {'MPC_XY_P':position_gain,
                      'MPC_XY_VEL_D_ACC':self.velocity_derivative_gain_xy,
                      'MPC_XY_VEL_P_ACC':velocity_gain}
        if self.velocity_integral_gain_xy is not None:
            parameters['MPC_XY_VEL_I_ACC'] = self.velocity_integral_gain_xy
        return parameters

    def feedforward(self, acceleration):
        value=np.asarray(acceleration,dtype=float).copy()
        if value.shape!=(3,) or not np.isfinite(value).all():
            raise ValueError('参考加速度必须为有限三维向量。')
        if self.compensate_derivative_feedforward:
            value[:2]*=1+self.velocity_derivative_gain_xy
        return value


class TrajectoryTracker:
    """Adapt kinematic PVA references to PX4 without changing their geometry."""

    def __init__(self, link, design=None):
        self.link=link
        self.design=design
        self.last_feedforward=None

    def setpoint(self, position, velocity, acceleration, yaw, *, state=None):
        self.last_feedforward=(np.asarray(acceleration,dtype=float) if self.design is None
                               else self.design.feedforward(acceleration))
        self.link.setpoint(position,velocity,self.last_feedforward,yaw)
