"""按审核范围生成静态室内几何；SDF 与占据图共享同一份障碍记录。"""

from dataclasses import dataclass
from math import pi
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..artifacts import atomic_write
from ..training.experiment import tomllib
from .primitives import Primitive


@dataclass(frozen=True)
class TaskSamplingSettings:
    require_detour: bool
    check_vertical_access: bool

    def __post_init__(self):
        if not all(isinstance(value, bool) for value in (self.require_detour, self.check_vertical_access)):
            raise ValueError("任务几何筛选开关须显式使用布尔值。")


@dataclass(frozen=True)
class SceneSettings:
    room_size_m: tuple[float, float, float]
    columns_and_boxes: dict
    walls_and_openings: dict
    vertical_obstacles: dict
    task_sampling: TaskSamplingSettings
    layout_strategy: str = "independent"

    @classmethod
    def load(cls, path: Path) -> "SceneSettings":
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        result = cls(tuple(data["room"]["size_m"]), data["columns_and_boxes"], data["walls_and_openings"],
                     data["vertical_obstacles"], TaskSamplingSettings(**data["task_sampling"]),
                     data.get("layout_strategy", "independent"))
        if result.layout_strategy not in ("independent", "structured"):
            raise ValueError("场景布局策略须为 independent 或 structured。")
        if len(result.room_size_m) != 3 or not np.isfinite(result.room_size_m).all() or min(result.room_size_m) <= 0:
            raise ValueError("室内范围须明确提供三维正有限尺寸。")
        for group in (result.columns_and_boxes, result.walls_and_openings, result.vertical_obstacles):
            for key, value in group.items():
                if isinstance(value, list):
                    if len(value) != 2 or not np.isfinite(value).all() or not 0 < value[0] <= value[1]:
                        raise ValueError(f"场景参数 {key} 须为有序正有限区间。")
                    if key == "count_range" and any(not isinstance(item, int) for item in value):
                        raise ValueError("障碍数量范围须为整数。")
                elif not np.isfinite(value) or value <= 0:
                    raise ValueError(f"场景参数 {key} 须为正有限值。")
        return result


def _primitive(name: str, kind: str, size, center, *, yaw: float = 0) -> Primitive:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    pose[:3, 3] = center
    return Primitive(name, kind, tuple(size), pose)


def room_geometry(settings: SceneSettings) -> list[Primitive]:
    """内边界为 x/y 对称、z∈[0,H]；围护厚度复用审核的墙厚，均向室外延伸。"""
    length, width, height = settings.room_size_m
    thickness = settings.walls_and_openings["thickness_m"]
    dimensions = np.asarray((length, width, height))
    center = np.asarray((0, 0, height / 2))
    result = []
    for axis, axis_name in enumerate("xyz"):
        size = dimensions + 2 * thickness
        size[axis] = thickness
        for sign in (-1, 1):
            position = center.copy()
            position[axis] += sign * (dimensions[axis] + thickness) / 2
            result.append(_primitive(f"boundary_{axis_name}_{sign}", "box", size, position))
    return result


def generate_geometry(settings: SceneSettings, family: str, seed: int) -> list[Primitive]:
    if settings.layout_strategy == "structured":
        from .scene_layouts import structured_geometry
        return structured_geometry(settings, family, seed)
    rng = random.Random(seed)
    length, width, height = settings.room_size_m
    result = room_geometry(settings)
    if family == "open_flight_and_arrival":
        return result
    if family not in ("columns_and_boxes", "walls_and_openings", "vertical_obstacles"):
        raise ValueError(f"未知场景类别 {family}。")
    config = getattr(settings, family)
    count = rng.randint(*config["count_range"])
    for index in range(count):
        name = f"obstacle_{index}"
        if family == "columns_and_boxes":
            if rng.choice(("column", "box")) == "column":
                radius, obstacle_height = rng.uniform(*config["column_radius_range_m"]), rng.uniform(*config["column_height_range_m"])
                footprint = (radius, radius)
                kind, size, yaw = "cylinder", (radius, obstacle_height), 0
            else:
                size = tuple(rng.uniform(*config["box_side_range_m"]) for _ in range(3))
                yaw = rng.uniform(0, 2 * pi)
                rotation = np.abs(Rotation.from_euler("z", yaw).as_matrix())
                footprint = (rotation @ np.asarray(size) / 2)[:2]
                kind, obstacle_height = "box", size[2]
            if obstacle_height > height or footprint[0] * 2 > length or footprint[1] * 2 > width:
                raise ValueError("配置障碍超过室内尺寸，须调整范围。")
            center = (rng.uniform(-length / 2 + footprint[0], length / 2 - footprint[0]),
                      rng.uniform(-width / 2 + footprint[1], width / 2 - footprint[1]), obstacle_height / 2)
            result.append(_primitive(name, kind, size, center, yaw=yaw))
        elif family == "walls_and_openings":
            thickness = config["thickness_m"]
            opening_width = rng.uniform(*config["opening_width_range_m"])
            opening_height = rng.uniform(*config["opening_height_range_m"])
            if opening_width >= width or opening_height >= height or thickness >= length:
                raise ValueError("墙厚与开口范围必须小于室内对应尺寸。")
            x = rng.uniform(-length / 2 + thickness / 2, length / 2 - thickness / 2)
            y = rng.uniform(-width / 2 + opening_width / 2, width / 2 - opening_width / 2)
            z = rng.uniform(opening_height / 2, height - opening_height / 2)
            left, right = y - opening_width / 2, y + opening_width / 2
            bottom, top = z - opening_height / 2, z + opening_height / 2
            pieces = [((thickness, left + width / 2, height), (x, (left - width / 2) / 2, height / 2)),
                      ((thickness, width / 2 - right, height), (x, (right + width / 2) / 2, height / 2)),
                      ((thickness, opening_width, bottom), (x, y, bottom / 2)),
                      ((thickness, opening_width, height - top), (x, y, (top + height) / 2))]
            for part, (size, center) in enumerate(pieces):
                if min(size) > 0:
                    result.append(_primitive(f"{name}_part_{part}", "box", size, center))
        else:
            obstacle_width = rng.uniform(*config["width_range_m"])
            thickness = rng.uniform(*config["thickness_range_m"])
            obstacle_height = rng.uniform(*config["height_range_m"])
            if obstacle_width > width or thickness > length or obstacle_height > height:
                raise ValueError("高低障碍范围超过室内尺寸。")
            z = obstacle_height / 2 if rng.choice((True, False)) else height - obstacle_height / 2
            center = (rng.uniform(-length / 2 + thickness / 2, length / 2 - thickness / 2),
                      rng.uniform(-width / 2 + obstacle_width / 2, width / 2 - obstacle_width / 2), z)
            result.append(_primitive(name, "box", (thickness, obstacle_width, obstacle_height), center))
    return result


def write_world(template: Path, output: Path, name: str, geometry: list[Primitive], *, materials=None) -> None:
    """继承显式世界模板的重力、物理和系统插件；环境实体统一替换为同源几何。"""
    root = ET.parse(template).getroot()
    worlds = root.findall("world")
    if len(worlds) != 1:
        raise ValueError("场景模板须只有一个 world。")
    world = worlds[0]
    world.set("name", name)
    for child in list(world):
        if child.tag in ("model", "include", "actor", "joint", "frame"):
            world.remove(child)
    for primitive in geometry:
        mesh_path = None
        if primitive.kind == "prism":
            from ..polygons import write_prism_stl
            mesh_path = output.parent / "meshes" / f"{primitive.name}.stl"
            mesh_path.parent.mkdir(parents=True, exist_ok=True)
            write_prism_stl(mesh_path, primitive.dimensions)
        model = ET.SubElement(world, "model", name=primitive.name)
        ET.SubElement(model, "static").text = "true"
        angles = Rotation.from_matrix(primitive.pose[:3, :3]).as_euler("xyz")
        ET.SubElement(model, "pose").text = " ".join(map(str, (*primitive.pose[:3, 3], *angles)))
        link = ET.SubElement(model, "link", name="obstacle")
        for role in ("collision", "visual"):
            element = ET.SubElement(link, role, name=role)
            if role == "visual" and materials:
                color = materials.get(primitive.name, materials.get("default"))
                if color:
                    material = ET.SubElement(element, "material")
                    for component, value in color.items():
                        ET.SubElement(material, component).text = " ".join(map(str, value))
            shape = ET.SubElement(ET.SubElement(element, "geometry"),
                                  "mesh" if mesh_path else primitive.kind)
            if mesh_path:
                # SDFormat 的本地资源解析器接受原生绝对路径，不解码 file URI 中的 %20。
                ET.SubElement(shape, "uri").text = str(mesh_path.resolve())
                continue
            if primitive.kind == "box":
                ET.SubElement(shape, "size").text = " ".join(map(str, primitive.dimensions))
            elif primitive.kind == "sphere":
                ET.SubElement(shape, "radius").text = str(primitive.dimensions[0])
            elif primitive.kind == "cylinder":
                ET.SubElement(shape, "radius").text = str(primitive.dimensions[0])
                ET.SubElement(shape, "length").text = str(primitive.dimensions[1])
            else:
                raise ValueError("生成场景须使用有限实体；平面仅供已有世界导入。")
    ET.indent(root)
    atomic_write(output, lambda stream: stream.write(ET.tostring(root, encoding="utf-8", xml_declaration=True)))
