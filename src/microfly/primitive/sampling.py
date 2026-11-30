"""大地图上构造一个真实时间窗口和一个重规划监督时刻。"""

from math import atan2, cos, pi, radians, sin, sqrt
import torch

from ..geometry import AnalyticDistanceField
from .loss import CollisionContext, clearance_bounds
from .planning import dynamics_bounds
from .trajectory import PrimitiveTrajectory


def _attitude(velocity, acceleration, heading_offset_deg, gravity):
    """机体竖直轴与平动加速度所需的总推力方向一致。"""
    vertical = acceleration + acceleration.new_tensor([0, 0, gravity])
    vertical = vertical / vertical.norm()
    heading = atan2(float(velocity[1]), float(velocity[0])) + radians(heading_offset_deg)
    forward = velocity.new_tensor([cos(heading), sin(heading), 0])
    lateral = torch.linalg.cross(vertical, forward)
    lateral = lateral / lateral.norm()
    forward = torch.linalg.cross(lateral, vertical)
    return torch.stack((forward, lateral, vertical), dim=-1)


def draw_window(rng, *, scene, speed_band, model, loss, vehicle, planner, settings):
    """在地图中采样运动与目标，不按障碍遭遇或飞行动作分类。"""
    lower, upper = [torch.tensor(scene[name], dtype=torch.float64) for name in ('lower_m', 'upper_m')]
    speed = rng.uniform(*speed_band)
    duration = model.warmup_frames * model.sample_period_s
    gap = loss.safety_margin_m + vehicle['envelope']['radius_m']
    if not ((upper-lower) > 2*gap).all():
        raise ValueError('地图尺寸不足以容纳机体和安全余量。')
    current = torch.tensor([rng.uniform(float(lo)+gap, float(hi)-gap) for lo, hi in zip(lower, upper)],
                           dtype=torch.float64)
    heading = rng.uniform(-pi, pi)
    vz = rng.uniform(-settings['vertical_speed_fraction'], settings['vertical_speed_fraction'])*speed
    horizontal = sqrt(speed*speed-vz*vz)
    velocity = torch.tensor([horizontal*cos(heading), horizontal*sin(heading), vz], dtype=torch.float64)
    acceleration = torch.tensor([rng.uniform(-limit, limit) for limit in settings['acceleration_limit_mps2']],
                                dtype=torch.float64)
    offset = rng.uniform(-settings['heading_offset_deg'], settings['heading_offset_deg'])
    history = torch.arange(-model.warmup_frames, 1, dtype=torch.float64)*model.sample_period_s
    positions = current + history[:, None]*velocity + 0.5*history[:, None].square()*acceleration
    velocities = velocity + history[:, None]*acceleration
    rotation = _attitude(velocity, acceleration, offset, planner['dynamics']['gravity_mps2'])
    rotations = rotation.expand(len(history), 3, 3).clone()
    goal_time = rng.uniform(*settings['goal_time_range_s'])
    goal = current + velocity*goal_time
    side = torch.tensor([-sin(heading), cos(heading), 0], dtype=torch.float64)
    goal += side*rng.uniform(-settings['goal_offset_m'][0], settings['goal_offset_m'][0])
    goal[2] += rng.uniform(-settings['goal_offset_m'][1], settings['goal_offset_m'][1])
    if not ((goal > lower+gap) & (goal < upper-gap)).all():
        return None
    # 连续预热运动本身也必须满足动力学与净空，不只检查离散的渲染帧。
    coefficients = torch.zeros((1, 6, 3), dtype=torch.float64)
    coefficients[0, 1], coefficients[0, 2] = velocities[0], acceleration/2
    history_path = PrimitiveTrajectory(coefficients, duration)
    field = AnalyticDistanceField(scene['geometry'], scene['lower_m'], scene['upper_m'], enforce_bounds=scene.get('enforce_bounds', True))
    if float(field(goal)) < gap:
        return None
    context = CollisionContext(field, torch.eye(3, dtype=torch.float64), positions[0],
                               vehicle['envelope']['radius_m'])
    if float(clearance_bounds(history_path, context, loss.interval_count).min()) < loss.safety_margin_m:
        return None
    dynamic, _ = dynamics_bounds(history_path, planner['dynamics'], vehicle, loss.interval_count)
    if not bool(dynamic[0]):
        return None
    mask = torch.zeros(len(history), dtype=torch.bool)
    mask[-1] = True
    return {'position_world': positions, 'world_from_body': rotations, 'velocity_world': velocities,
            'acceleration_world': acceleration.expand(len(history), 3).clone(),
            'goal_world': goal.expand(len(history), 3).clone(),
            'desired_speed': torch.full((len(history), 1), speed, dtype=torch.float64), 'supervised': mask}
