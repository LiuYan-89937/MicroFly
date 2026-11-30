"""单段教师候选搜索：同一生成、连续几何筛选和动力学边界用于各场景。"""
from itertools import product
from math import radians
import torch
from ..planner.trajectory import differentiate_polynomial, polynomial_interval_bounds
from .teacher import boundary_primitive
from .trajectory import PrimitiveTrajectory
from .loss import clearance_bounds


def candidate_lattice(velocity, acceleration, speed, horizon, config):
    """调用者显式提供终态格点；没有按场景名称指定绕行方向的分支。"""
    values = list(product(config['forward_factors'], config['lateral_positions_m'],
                          config['vertical_positions_m'], config['forward_speed_factors'],
                          config['lateral_velocities_mps'], config['vertical_velocities_mps']))
    lattice = torch.tensor(values, dtype=velocity.dtype, device=velocity.device)
    position = lattice[:, :3].clone()
    position[:, 0] *= speed*horizon
    terminal_velocity = lattice[:, 3:].clone()
    terminal_velocity[:, 0] *= speed
    terminal_acceleration = torch.tensor(config['terminal_acceleration_mps2'], dtype=velocity.dtype,
                                         device=velocity.device).expand_as(position)
    return boundary_primitive(velocity.expand_as(position), acceleration.expand_as(position),
                               position, terminal_velocity, terminal_acceleration, horizon)


def dynamics_bounds(trajectory, config, vehicle, intervals):
    """无阻力平动模型的连续区间包络；不声明已验证执行控制器和电机响应。"""
    normalized = trajectory.normalized_coefficients.unsqueeze(-3)
    duration = normalized.new_full((normalized.shape[0], 1), trajectory.horizon_s)
    velocity = differentiate_polynomial(normalized, duration)
    acceleration = differentiate_polynomial(velocity, duration)
    vc, vr = polynomial_interval_bounds(velocity, intervals)
    ac, ar = polynomial_interval_bounds(acceleration, intervals)
    hc, hr = polynomial_interval_bounds(acceleration[..., :2], intervals)
    zc, zr = polynomial_interval_bounds(acceleration[..., 2:], intervals)
    speed_max = (vc.norm(dim=-1)+vr).flatten(1).amax(1)
    horizontal_max = (hc.norm(dim=-1)+hr).flatten(1).amax(1)
    vertical_min = (zc[..., 0]-zr).flatten(1).amin(1)
    vertical_max = (zc[..., 0]+zr).flatten(1).amax(1)
    force = ac.clone()
    force[..., 2] += config['gravity_mps2']
    thrust_max = ((force.norm(dim=-1)+ar)*vehicle['mass_kg']).flatten(1).amax(1)
    vertical_force_min = zc[..., 0]-zr+config['gravity_mps2']
    horizontal_force_max = hc.norm(dim=-1)+hr
    tilt_max = torch.atan2(horizontal_force_max, vertical_force_min).flatten(1).amax(1)
    lower, upper = config['vertical_acceleration_range_mps2']
    accepted = ((speed_max <= config['speed_limit_mps'])
                & (horizontal_max <= config['horizontal_acceleration_limit_mps2'])
                & (vertical_min >= lower) & (vertical_max <= upper)
                & (thrust_max <= vehicle['maximum_thrust_n']*config['usable_thrust_fraction'])
                & (tilt_max <= radians(config['tilt_limit_deg'])))
    return accepted, {'speed_upper_mps': speed_max, 'horizontal_acceleration_upper_mps2': horizontal_max,
                       'vertical_acceleration_lower_mps2': vertical_min,
                       'vertical_acceleration_upper_mps2': vertical_max,
                       'thrust_upper_n': thrust_max, 'tilt_upper_deg': torch.rad2deg(tilt_max)}


def candidate_score(trajectory, goal, desired_speed, config):
    times = torch.linspace(0, trajectory.horizon_s, config['quadrature_points'], dtype=goal.dtype)
    samples = trajectory.sample(times)
    position, velocity, jerk = (getattr(samples, name).squeeze(-3) for name in ('position', 'velocity', 'jerk'))
    distance = goal.norm()
    reference_distance = desired_speed*trajectory.horizon_s
    target_remaining = (distance-reference_distance).clamp_min(0)
    goal_cost = ((position[:, -1]-goal).norm(dim=-1)-target_remaining).clamp_min(0)/reference_distance
    speed_cost = ((velocity.norm(dim=-1)-desired_speed)/desired_speed).square().mean(-1)
    jerk_cost = (jerk*trajectory.horizon_s**2/desired_speed).square().sum(-1).mean(-1)
    target_direction = goal-position[:, -1]
    heading = 1-torch.nn.functional.cosine_similarity(velocity[:, -1], target_direction, dim=-1)
    return (config['goal_weight']*goal_cost+config['speed_weight']*speed_cost
            +config['jerk_weight']*jerk_cost+config['heading_weight']*heading)


@torch.no_grad()
def select_primitive(candidates, goal, desired_speed, context, config, loss, vehicle):
    """返回最优可行候选；无法找到时明确失败，不放宽净空或动力学边界。"""
    count = len(candidates.coefficients)
    stats = {'candidates': count, 'collision_safe': 0, 'dynamics_safe': 0, 'jointly_safe': 0}
    best = None
    for start in range(0, count, config['candidates']['chunk_size']):
        chunk = PrimitiveTrajectory(candidates.coefficients[start:start+config['candidates']['chunk_size']],
                                    candidates.horizon_s)
        clearance = clearance_bounds(chunk, context, loss.interval_count).amin(-1)
        safe = clearance >= loss.safety_margin_m
        dynamic, bounds = dynamics_bounds(chunk, config['dynamics'], vehicle, loss.interval_count)
        accepted = safe & dynamic
        stats['collision_safe'] += int(safe.sum())
        stats['dynamics_safe'] += int(dynamic.sum())
        stats['jointly_safe'] += int(accepted.sum())
        if not accepted.any():
            continue
        score = candidate_score(chunk, goal, desired_speed, config['selection'])
        score[~accepted] = torch.inf
        index = int(score.argmin())
        if best is None or float(score[index]) < best['score']:
            best = {'score': float(score[index]), 'index': start+index,
                    'minimum_clearance_bound_m': float(clearance[index]),
                    'bounds': {name: float(value[index]) for name, value in bounds.items()}}
    if best is None:
        return None, stats
    return PrimitiveTrajectory(candidates.coefficients[best['index']], candidates.horizon_s), stats | best
