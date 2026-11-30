"""世界 ENU、PX4 NED/FRD 与固定局部 FLU 的显式坐标变换。"""

import torch
from torch import Tensor
from torch.nn import functional as F


def enu_ned(vector: Tensor) -> Tensor:
    """ENU↔NED 为同一个正交变换；适用于位置、速度、加速度及多项式各阶系数。"""
    east, north, up = vector.unbind(-1)
    return torch.stack((north, east, -up), dim=-1)


def flu_frd(vector: Tensor) -> Tensor:
    """FLU↔FRD：前保持，左/上取反为右/下。"""
    front, left, up = vector.unbind(-1)
    return torch.stack((front, -left, -up), dim=-1)


def vectors_to_local(vector_world: Tensor, world_from_local_rotation: Tensor) -> Tensor:
    return torch.einsum("...ji,...j->...i", world_from_local_rotation, vector_world)


def coefficients_to_local(coefficients_world: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    """系数 [...,K,P,3]；只有常数项减去当前位置，其余各阶仅旋转。"""
    local = torch.einsum("...ji,...kpj->...kpi", rotation, coefficients_world)
    origin = vectors_to_local(translation, rotation)
    return torch.cat((local[..., :1, :] - origin[..., None, None, :], local[..., 1:, :]), dim=-2)


def coefficients_to_world(coefficients_local: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    world = torch.einsum("...ij,...kpj->...kpi", rotation, coefficients_local)
    return torch.cat((world[..., :1, :] + translation[..., None, None, :], world[..., 1:, :]), dim=-2)


def resize_depth(depth_m: Tensor, height: int, width: int) -> Tensor:
    """米制深度 [...,1,H,W]，最近邻保持障碍边缘；未知值规范为零。"""
    prefix = depth_m.shape[:-3]
    valid = torch.isfinite(depth_m) & (depth_m > 0)
    depth = torch.where(valid, depth_m, 0).float().reshape(-1, *depth_m.shape[-3:])
    resized = F.interpolate(depth, size=(height, width), mode="nearest-exact")
    return resized.reshape(*prefix, 1, height, width)


def observations_from_world(
    depth_m: Tensor, position_world_m: Tensor, velocity_world_mps: Tensor,
    acceleration_world_mps2: Tensor, world_from_local_rotation: Tensor,
    goal_world_m: Tensor, cruise_speed_mps: Tensor,
    *, angular_velocity_world_radps: Tensor, gravity_world_mps2: Tensor,
) -> dict[str, Tensor]:
    """输入状态均已时间对齐，世界系为 ENU，局部系为预测起点固定的 FLU。

    acceleration_world_mps2 是平移加速度，不是含重力的 IMU 比力。
    保留目标距离；到达时也不改写任务巡航速度。
    """
    return {
        "depth_m": depth_m,
        "velocity": vectors_to_local(velocity_world_mps, world_from_local_rotation),
        "acceleration": vectors_to_local(acceleration_world_mps2, world_from_local_rotation),
        "relative_goal": vectors_to_local(goal_world_m - position_world_m, world_from_local_rotation),
        "cruise_speed": cruise_speed_mps,
        "angular_velocity": vectors_to_local(angular_velocity_world_radps, world_from_local_rotation),
        "gravity": vectors_to_local(gravity_world_mps2, world_from_local_rotation),
    }
