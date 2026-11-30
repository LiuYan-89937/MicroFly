"""复用 SDFormat DOM 处理 include、嵌套模型和 relative_to；本模块不启动 Gazebo。"""

from dataclasses import dataclass
import hashlib
import importlib
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .primitives import Primitive


def pose_matrix(pose) -> np.ndarray:
    """gz.math 的四元数交给 SciPy 转换，避免重复实现姿态数学。"""
    q, p = pose.rot(), pose.pos()
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat((q.x(), q.y(), q.z(), q.w())).as_matrix()
    matrix[:3, 3] = (p.x(), p.y(), p.z())
    return matrix


def vector(value) -> tuple[float, float, float]:
    return (value.x(), value.y(), value.z())


def scoped(prefix: str, name: str) -> str:
    return f"{prefix}::{name}" if prefix else name


@dataclass(frozen=True)
class ModelView:
    model: object
    prefix: str
    reference_from_model: np.ndarray
    static: bool


def model_tree(model, prefix: str, reference_from_model: np.ndarray, *, static: bool = False):
    current = ModelView(model, prefix, reference_from_model, static or model.static())
    yield current
    for index in range(model.model_count()):
        child = model.model_by_index(index)
        yield from model_tree(child, scoped(prefix, child.name()),
                              reference_from_model @ pose_matrix(child.semantic_pose().resolve("__model__")),
                              static=current.static)


def collision_geometry(view: ModelView, link) -> list[Primitive]:
    transform = view.reference_from_model @ pose_matrix(link.semantic_pose().resolve("__model__"))
    result = []
    for index in range(link.collision_count()):
        collision = link.collision_by_index(index)
        geometry = collision.geometry()
        # 已确认机体和生成场景均使用这些实体；未知碰撞几何必须显式扩展，不能漏掉。
        if geometry.box_shape() is not None:
            kind, dimensions = "box", vector(geometry.box_shape().size())
        elif geometry.sphere_shape() is not None:
            kind, dimensions = "sphere", (geometry.sphere_shape().radius(),)
        elif geometry.cylinder_shape() is not None:
            shape = geometry.cylinder_shape()
            kind, dimensions = "cylinder", (shape.radius(), shape.length())
        elif geometry.plane_shape() is not None:
            normal = np.asarray(vector(geometry.plane_shape().normal()))
            kind, dimensions = "plane", tuple(normal / np.linalg.norm(normal))
        else:
            raise ValueError(f"尚不支持碰撞几何 {view.prefix}/{link.name()}/{collision.name()}；不能略过障碍。")
        result.append(Primitive(scoped(view.prefix, f"{link.name()}::{collision.name()}"), kind, dimensions,
                                transform @ pose_matrix(collision.semantic_pose().resolve(link.name()))))
    return result


class SdfDocument:
    def __init__(self, path: Path, resource_paths: list[Path], *, module_name: str,
                 record_source_digests: bool = True) -> None:
        self.path = path.resolve()
        self.record_source_digests = record_source_digests
        self.sdf = importlib.import_module(module_name)
        self.resource_paths = [item.resolve() for item in resource_paths]
        self._expanded_xml = self._read_expanded_xml()
        config = self.sdf.ParserConfig()
        config.set_find_callback(self.resolve_resource)
        self.root = self.sdf.Root()
        # 几何解析和任务导出使用同一份展开结果，避免两套资源解释。
        self.root.load_sdf_string(self._expanded_xml, config)

    def _read_expanded_xml(self) -> str:
        """由官方 Element 导出路径展开 include，保留传感器和插件的原始字段。"""
        environment = os.environ.copy()
        environment["SDF_PATH"] = os.pathsep.join(str(path) for path in (self.path.parent, *self.resource_paths))
        # gz sdf -p 序列化解析后的 Element；Root.to_string() 会重建 DOM，
        # 在 SDFormat 14 中丢失 navsat 配置、gz_frame_id 等字段。
        # 主版本从用户选择的 Python 模块取得，与语义解析使用同一代 SDFormat。
        version = self.sdf.__name__.removeprefix("sdformat")
        result = subprocess.run(
            ["gz", "sdf", "--force-version", version, "-p", str(self.path)],
            cwd=self.path.parent, env=environment, stdout=subprocess.PIPE, text=True, check=True,
        )
        xml = result.stdout
        if ET.fromstring(xml).find(".//include") is not None:
            raise ValueError("SDF 仍有未展开的 include，不能作为独立任务资产。")
        return xml

    def resolve_resource(self, uri: str) -> str:
        """仅定位用户给出的本地资源；include 的解释继续由 SDFormat 完成。"""
        relative = uri.removeprefix("model://").removeprefix("file://")
        candidate = Path(relative)
        if candidate.is_absolute():
            return str(candidate) if candidate.exists() else ""
        matches = {path.resolve() for base in (self.path.parent, *self.resource_paths)
                   if (path := base / relative).exists()}
        if len(matches) > 1:
            raise ValueError(f"资源 {uri} 在多个目录中重复，须显式消除歧义。")
        return str(next(iter(matches))) if matches else ""

    def standalone_models(self) -> list[ModelView]:
        if self.root.model() is None or self.root.world_count():
            raise ValueError("机体导出需要独立组合模型 SDF。")
        return list(model_tree(self.root.model(), "", np.eye(4)))

    def world(self, name: str):
        worlds = [self.root.world_by_index(index) for index in range(self.root.world_count())]
        return next(world for world in worlds if world.name() == name)

    def static_geometry(self, world_name: str) -> list[Primitive]:
        world = self.world(world_name)
        if world.actor_count():
            raise ValueError("静态训练场景不能包含未建模的 actor。")
        result = []
        for index in range(world.model_count()):
            root_model = world.model_by_index(index)
            transform = pose_matrix(root_model.semantic_pose().resolve())
            for view in model_tree(root_model, root_model.name(), transform):
                if not view.static:
                    raise ValueError("场景资产须为纯静态环境；飞机应由任务执行器另行生成。")
                if view.model.plugins() or view.model.joint_count():
                    raise ValueError("静态场景模型不能包含可能改变几何的插件或关节。")
                for link_index in range(view.model.link_count()):
                    result.extend(collision_geometry(view, view.model.link_by_index(link_index)))
        return result

    def expanded_xml(self) -> str:
        """返回加载时保存的展开 XML；DOM 仅用于读取几何及坐标语义。"""
        return self._expanded_xml

    def provenance(self) -> dict:
        result = {"sdformat_module": self.sdf.__name__, "source": str(self.path)}
        if self.record_source_digests:
            result["expanded_sdf_sha256"] = hashlib.sha256(self.expanded_xml().encode()).hexdigest()
        else:
            from ..artifacts import file_identity
            result["source_metadata"] = file_identity(self.path, record_digest=False)
        return result
