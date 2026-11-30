"""新教师标签边界：只接收单段、同一 2 秒时域的五次轨迹，不拟合旧折线。"""
import torch
from ..planner.trajectory import quintic_coefficients
from .trajectory import DEGREE, AXES, PrimitiveTrajectory, REPRESENTATION


def boundary_primitive(velocity, acceleration, terminal_position, terminal_velocity, terminal_acceleration, horizon_s):
    """复用既有六个边界条件的解析解，生成一个教师候选。

    终态由教师规划器明确提供；本函数不把目标点强行当作两秒必须到达的终点，
    不自行选择绕行方向，也不把解析边界插值宣称为已通过碰撞/动力学筛选。
    """
    normalized = quintic_coefficients(torch.zeros_like(velocity), velocity, acceleration,
                                      terminal_position, terminal_velocity, terminal_acceleration, horizon_s)
    powers = torch.arange(DEGREE+1, device=normalized.device, dtype=normalized.dtype)
    return PrimitiveTrajectory(normalized / horizon_s**powers[:, None], horizon_s)


def from_piecewise_record(record, horizon_s, *, time_tolerance_s):
    """将教师原有局部归一化系数解析换算成秒制；明确拒绝多段标签。"""
    if (record.get('representation') != 'piecewise_quintic_v1' or record.get('degree') != DEGREE
            or record.get('coefficient_order') != 'ascending'
            or record.get('time_coordinate') != 'per_piece_normalized'):
        raise ValueError('教师来源必须明确提供逐段归一化的升幂五次系数。')
    durations = torch.as_tensor(record['durations_s'], dtype=torch.float64)
    coefficients = torch.as_tensor(record['coefficients'], dtype=torch.float64)
    if durations.shape != (1,) or coefficients.shape != (1, DEGREE+1, AXES):
        raise ValueError('新标签只接收单段教师；多段轨迹须由教师重新规划。')
    if not torch.isfinite(durations).all() or abs(float(durations[0])-horizon_s) > time_tolerance_s:
        raise ValueError('教师实际时域与模型时域不一致。')
    if not torch.isfinite(coefficients).all():
        raise ValueError('教师系数必须有限。')
    powers = torch.arange(DEGREE+1, dtype=coefficients.dtype)
    return PrimitiveTrajectory((coefficients[0]/durations[0]**powers[:, None]).float(), horizon_s)


def validate_boundary(coefficients, velocity, acceleration, tolerance):
    """检查曝光时刻 p/v/a 连续性；单位分别为 m、m/s、m/s²。"""
    expected = torch.stack((torch.zeros_like(velocity), velocity, acceleration), dim=-2)
    actual = coefficients[..., :3, :].clone()
    actual[..., 2, :] *= 2
    if not torch.isfinite(coefficients).all() or not torch.allclose(actual, expected, atol=tolerance, rtol=0):
        raise ValueError('教师起点位置、速度或加速度与同一帧输入不一致。')


def label_record(trajectory, velocity, acceleration, *, boundary_tolerance):
    validate_boundary(trajectory.coefficients, velocity, acceleration, boundary_tolerance)
    return {'representation': REPRESENTATION, 'coefficient_order': 'ascending',
            'time_coordinate': 'seconds', 'frame': 'observation_body_flu',
            'horizon_s': trajectory.horizon_s, 'coefficients': trajectory.coefficients.detach().cpu()}
