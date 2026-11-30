"""静态碰撞几何与保守体素化；同一几何记录可供 SDF 导出和占据图使用。"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch


@dataclass(frozen=True)
class Primitive:
    """pose 为世界←几何坐标；box 尺寸 XYZ，sphere 半径，cylinder 半径/长度。

    plane 使用局部法向量，表示法向反侧的整个半空间，不能用作有限薄板。
    """

    name: str
    kind: str
    dimensions: tuple[float, ...]
    pose: np.ndarray

    def __post_init__(self) -> None:
        counts = {"box": 3, "sphere": 1, "cylinder": 2, "plane": 3}
        if self.kind == "prism":
            if len(self.dimensions) < 7 or len(self.dimensions) % 2 != 1:
                raise ValueError("凸柱尺寸为高度和至少三个逆时针二维顶点。")
            vertices = np.asarray(self.dimensions[1:]).reshape(-1, 2)
            edges = np.roll(vertices, -1, axis=0) - vertices
            following = np.roll(edges, -1, axis=0)
            if self.dimensions[0] <= 0 or np.any(edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0] <= 0):
                raise ValueError("凸柱需要正高度及严格凸的逆时针多边形。")
        elif self.kind not in counts or len(self.dimensions) != counts[self.kind]:
            raise ValueError("几何须为明确尺寸的 box、sphere、cylinder 或 plane。")
        if not np.isfinite(self.dimensions).all() or not np.isfinite(self.pose).all() or self.pose.shape != (4, 4):
            raise ValueError("几何尺寸及齐次位姿须有限。")
        if self.kind == "plane":
            if not np.isclose(np.linalg.norm(self.dimensions), 1):
                raise ValueError("平面法向量必须为单位向量。")
        elif self.kind != "prism" and min(self.dimensions) <= 0:
            raise ValueError("实体几何尺寸必须为正。")
        rotation = self.pose[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3)) or np.linalg.det(rotation) <= 0 or not np.array_equal(
            self.pose[3], (0, 0, 0, 1),
        ):
            raise ValueError("几何位姿必须为刚体变换。")

    def distance(self, points: np.ndarray) -> np.ndarray:
        local = (points - self.pose[:3, 3]) @ self.pose[:3, :3]
        if self.kind == "prism":
            from ..polygons import prism_distance
            return prism_distance(torch.as_tensor(local), torch.as_tensor(self.dimensions, dtype=torch.float64)).numpy()
        if self.kind == "plane":
            return local @ np.asarray(self.dimensions)
        if self.kind == "sphere":
            return np.linalg.norm(local, axis=-1) - self.dimensions[0]
        if self.kind == "box":
            delta = np.abs(local) - np.asarray(self.dimensions) / 2
        else:
            radius, length = self.dimensions
            delta = np.stack((np.linalg.norm(local[..., :2], axis=-1) - radius,
                              np.abs(local[..., 2]) - length / 2), axis=-1)
        return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)

    def bounding_corners(self) -> np.ndarray:
        if self.kind == "prism":
            from ..polygons import prism_mesh
            vertices, _ = prism_mesh(self.dimensions)
            return vertices @ self.pose[:3, :3].T + self.pose[:3, 3]
        if self.kind == "plane":
            raise ValueError("无限平面没有有限包围盒。")
        if self.kind == "box":
            half = np.asarray(self.dimensions) / 2
        elif self.kind == "sphere":
            half = np.repeat(self.dimensions[0], 3)
        else:
            radius, length = self.dimensions
            half = np.asarray((radius, radius, length / 2))
        corners = np.asarray(list(product((-1, 1), repeat=3))) * half
        return corners @ self.pose[:3, :3].T + self.pose[:3, 3]

    def as_dict(self) -> dict:
        # 几何元数据只存 Python 标量，确保跨 NumPy 版本及 weights_only 加载兼容。
        return {"name": self.name, "kind": self.kind,
                "dimensions": [float(value) for value in self.dimensions], "pose": self.pose.tolist()}


def voxelize(
    geometry: list[Primitive], lower_m: np.ndarray, upper_m: np.ndarray, voxel_size_m: float,
    *, chunk_voxels: int, inflation_m: float = 0.0,
) -> dict:
    """用体素外接球判断相交，包含薄壁和旋转障碍；分块大小由调用者显式指定。

    d(center) <= half_diagonal 足以覆盖所有真实相交体素，可能多占一些邻接体素。
    inflation_m 可直接生成机体配置空间，默认零保持普通占据图语义。
    不按中心是否位于障碍内部来判断，也不把未导出的障碍视为自由空间。
    """
    lower, upper = np.asarray(lower_m, dtype=float), np.asarray(upper_m, dtype=float)
    if lower.shape != (3,) or upper.shape != (3,) or not np.isfinite((lower, upper)).all() or not (upper > lower).all():
        raise ValueError("体素范围须为有限且有序的 XYZ 边界。")
    if not np.isfinite(voxel_size_m) or voxel_size_m <= 0 or chunk_voxels <= 0:
        raise ValueError("体素边长和分块体素数必须为正。")
    if not np.isfinite(inflation_m) or inflation_m < 0:
        raise ValueError("占据图膨胀距离须为非负有限值。")
    shape_xyz = np.ceil((upper - lower) / voxel_size_m).astype(np.int64)
    if min(shape_xyz) < 2:
        raise ValueError("距离场每个轴至少需要两个体素。")
    origin = lower + voxel_size_m / 2
    half_diagonal = np.sqrt(3) * voxel_size_m / 2 + inflation_m
    occupied = np.zeros(tuple(shape_xyz[::-1]), dtype=bool)
    for primitive in geometry:
        if primitive.kind == "plane":
            first, stop = np.zeros(3, dtype=np.int64), shape_xyz
        else:
            corners = primitive.bounding_corners()
            first = np.maximum(np.floor((corners.min(0) - half_diagonal - origin) / voxel_size_m).astype(np.int64), 0)
            stop = np.minimum(np.ceil((corners.max(0) + half_diagonal - origin) / voxel_size_m).astype(np.int64) + 1, shape_xyz)
        region_shape = stop - first
        if (region_shape <= 0).any():
            continue
        total = int(np.prod(region_shape))
        for start in range(0, total, chunk_voxels):
            indices = np.stack(np.unravel_index(np.arange(start, min(start + chunk_voxels, total)), tuple(region_shape)), axis=-1)
            xyz = indices + first
            points = origin + xyz * voxel_size_m
            hit = primitive.distance(points) <= half_diagonal
            hit_xyz = xyz[hit]
            occupied[hit_xyz[:, 2], hit_xyz[:, 1], hit_xyz[:, 0]] = True
    # 请求区域外侧的部分体素属于未知，整格占据而不是扩大可飞区域。
    for axis in range(3):
        if lower[axis] + shape_xyz[axis] * voxel_size_m > np.nextafter(upper[axis], np.inf):
            index = [slice(None)] * 3
            index[2 - axis] = -1
            occupied[tuple(index)] = True
    return {"schema_version": 1, "occupied": torch.from_numpy(occupied),
            "origin_m": torch.tensor(origin, dtype=torch.float32),
            "voxel_size_m": torch.full((3,), voxel_size_m, dtype=torch.float32),
            "geometry": [item.as_dict() for item in geometry],
            "lower_m": torch.tensor(lower, dtype=torch.float32),
            "upper_m": torch.tensor(upper, dtype=torch.float32)}
