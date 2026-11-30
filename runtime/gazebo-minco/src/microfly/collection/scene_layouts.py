"""按避障动作组合静态障碍；尺寸复用场景配置，整体朝向按种子变化。"""

from dataclasses import replace
import random
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from .primitives import Primitive
from .scenes import _primitive, generate_geometry, room_geometry


FAMILIES = ("open_flight_and_arrival", "single_obstacle", "slalom",
            "walls_and_openings", "vertical_obstacles", "mixed")


def _opening(name, x, width, height, thickness, opening_width, opening_height, y, z):
    """四块实体围成真正的开口；渲染与碰撞共用几何。"""
    left, right = y - opening_width / 2, y + opening_width / 2
    bottom, top = z - opening_height / 2, z + opening_height / 2
    pieces = [((thickness, left + width / 2, height), (x, (left - width / 2) / 2, height / 2)),
              ((thickness, width / 2 - right, height), (x, (right + width / 2) / 2, height / 2)),
              ((thickness, opening_width, bottom), (x, y, bottom / 2)),
              ((thickness, opening_width, height - top), (x, y, (top + height) / 2))]
    return [_primitive(f"{name}_{i}", "box", size, center)
            for i, (size, center) in enumerate(pieces) if min(size) > 0]


def structured_geometry(settings, family, seed):
    if family not in FAMILIES:
        raise ValueError(f"结构化场景不支持类别 {family}。")
    rng = random.Random(seed)
    length, width, height = settings.room_size_m
    geometry = room_geometry(settings)
    wall, vertical = settings.walls_and_openings, settings.vertical_obstacles
    if family == "single_obstacle":
        # 复用原柱/箱尺寸采样，不引入另一套物体参数。
        objects = generate_geometry(replace(settings, layout_strategy="independent"), "columns_and_boxes", seed)
        geometry.append(rng.choice([item for item in objects if not item.name.startswith("boundary_")]))
    elif family != "open_flight_and_arrival":
        count = rng.randint(*(vertical if family == "vertical_obstacles" else wall)["count_range"])
        # 障碍按前后站位排列，站位内随机偏移；避免多道墙偶然重叠封死开口。
        cell = length / (count + 2)
        parity = rng.choice((-1, 1))
        for index in range(count):
            x = -length / 2 + (index + 1.5) * cell
            kind = family if family != "mixed" else ("slalom", "walls_and_openings", "vertical_obstacles")[index % 3]
            name = f"obstacle_{index}"
            if kind == "walls_and_openings":
                ow, oh = rng.uniform(*wall["opening_width_range_m"]), rng.uniform(*wall["opening_height_range_m"])
                y, z = rng.uniform(-(width - ow) / 2, (width - ow) / 2), rng.uniform(oh / 2, height - oh / 2)
                geometry.extend(_opening(name, x, width, height, wall["thickness_m"], ow, oh, y, z))
            else:
                obstacle_width = rng.uniform(*vertical["width_range_m"])
                thickness = rng.uniform(*vertical["thickness_range_m"])
                obstacle_height = rng.uniform(*vertical["height_range_m"])
                sign = parity * (-1) ** index
                if kind == "slalom":
                    # 侧墙伸出的挡板留下交错侧向通道，开口宽度复用门洞范围。
                    gap = rng.uniform(*wall["opening_width_range_m"])
                    obstacle_width = width - gap
                    y, z, obstacle_height = sign * gap / 2, height / 2, height
                else:
                    y = rng.uniform(-(width - obstacle_width) / 2, (width - obstacle_width) / 2)
                    z = obstacle_height / 2 if sign > 0 else height - obstacle_height / 2
                geometry.append(_primitive(name, "box", (thickness, obstacle_width, obstacle_height), (x, y, z)))
    # 连同房间旋转，保持真实开口及空间关系；采集边界从旋转后的内边界求出。
    rotation = Rotation.from_euler("z", rng.uniform(0, 2 * pi)).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    return [Primitive(item.name, item.kind, item.dimensions, transform @ item.pose) for item in geometry]


def with_history_approach(geometry, distance_m):
    """沿房间负 X 方向增加历史运动空间；原障碍区域和开口尺寸保持原样。

    长度由调用方的最大速度×连续历史时长推导，整体旋转后仍沿房间自身轴扩展。
    只扩展围护墙，避免为凑齐高速配额改变障碍密度或缩短视觉历史。
    """
    result = []
    for item in geometry:
        if not item.name.startswith("boundary_"):
            result.append(item)
            continue
        _, axis, sign = item.name.split("_")
        pose, dimensions = item.pose.copy(), list(item.dimensions)
        direction = pose[:3, 0]
        if axis == "x":
            if int(sign) < 0:
                pose[:3, 3] -= direction * distance_m
        else:
            dimensions[0] += distance_m
            pose[:3, 3] -= direction * distance_m / 2
        result.append(Primitive(item.name, item.kind, tuple(dimensions), pose))
    return result


def room_bounds(geometry):
    """从实际六面围护墙导出室内八角包围盒，支持非对称的历史运动空间。"""
    from itertools import product
    floor = next(item for item in geometry if item.name == "boundary_z_-1")
    rotation = floor.pose[:3, :3]
    bounds = []
    for axis, name in enumerate("xyz"):
        surfaces = []
        for sign in (-1, 1):
            wall = next(item for item in geometry if item.name == f"boundary_{name}_{sign}")
            surfaces.append((wall.pose[:3, 3] @ rotation)[axis] - sign * wall.dimensions[axis] / 2)
        bounds.append(surfaces)
    corners = np.asarray(list(product(*bounds))) @ rotation.T
    return corners.min(0), corners.max(0)


def room_domain(geometry):
    """由最终 SDF 六面墙的内表面导出室内半空间，封闭旋转 AABB 的室外角落。"""
    result = list(geometry)
    for item in geometry:
        name = item.name.split("::")[0]
        if not name.startswith("boundary_"):
            continue
        _, axis_name, sign = name.split("_")
        axis = "xyz".index(axis_name)
        normal = np.zeros(3)
        normal[axis] = -int(sign)
        pose = item.pose.copy()
        pose[:3, 3] += pose[:3, :3] @ (normal * item.dimensions[axis] / 2)
        result.append(Primitive(f"domain_{axis_name}_{sign}", "plane", tuple(normal), pose))
    return result
