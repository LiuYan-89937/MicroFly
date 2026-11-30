"""场景全部碰撞体的解析净空与真实机体包络。复用原几何实现。"""
from dataclasses import dataclass
from math import isfinite, sqrt
import torch
from torch import Tensor, nn


def _shape_distance(kind, local, size):
    """Shared primitive formulas for full queries and active-pair gradients."""
    if kind == "sphere":
        return torch.linalg.vector_norm(local, dim=-1) - size[..., 0]
    if kind == "plane":
        return (local * size).sum(-1)
    if kind == "prism":
        from .polygons import prism_distance
        return prism_distance(local, size)
    delta = local.abs() - size / 2 if kind == "box" else torch.stack((
        torch.linalg.vector_norm(local[..., :2], dim=-1) - size[..., 0],
        local[..., 2].abs() - size[..., 1] / 2), dim=-1)
    return torch.linalg.vector_norm(delta.clamp_min(0), dim=-1) + delta.amax(-1).clamp_max(0)


def _minimum_shape_distance(points, kind, pose, size):
    """Exact obstacle minimum with a sparse active-pair autograd graph.

    All obstacles participate in the forward minimum. The derivative of amin
    is zero for nonminimizers and shared equally among exact ties. Recompute
    only those active pairs with gradients, retaining the original forward
    values and tie weights. Outer minimum reductions (including map bounds)
    remain ordinary PyTorch operations.
    """
    def distances(query):
        local = torch.einsum("...ni,nij->...nj", query[..., None, :] - pose[:, :3, 3], pose[:, :3, :3])
        return _shape_distance(kind, local, size)

    if not torch.is_grad_enabled() or not any(value.requires_grad for value in (points, pose, size)):
        return distances(points).amin(-1)
    flat = points.reshape(-1, points.shape[-1])
    with torch.no_grad():
        distance = distances(flat)
        minimum = distance.amin(-1)
        active = distance == minimum[:, None]
        point_index, obstacle_index = active.nonzero(as_tuple=True)
        counts = active.sum(-1)
    selected_pose = pose[obstacle_index]
    local = torch.einsum("ni,nij->nj", flat[point_index] - selected_pose[:, :3, 3], selected_pose[:, :3, :3])
    selected = _shape_distance(kind, local, size[obstacle_index]) / counts[point_index]
    active_mean = torch.zeros_like(minimum).index_add(0, point_index, selected)
    return (minimum + (active_mean - active_mean.detach())).reshape(points.shape[:-1])


@dataclass(frozen=True)
class SphericalEnvelope:
    """以轨迹原点为球心，覆盖机身、转子扫掠区域和相机的外接球。

    不假定未来姿态保持不变，因此对机动中的所有机体朝向使用同一个包络。
    半径必须来自真实碰撞几何，不在这里填入特定机型的经验值。
    """

    radius_m: float

    def __post_init__(self) -> None:
        if not isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("完整机体包络半径必须为正且有限。")

    @classmethod
    def from_aabb(cls, lower_m: tuple[float, float, float], upper_m: tuple[float, float, float]) -> "SphericalEnvelope":
        """从相对轨迹原点的完整几何包围盒构造；须已包括旋转中的螺旋桨。"""
        if len(lower_m) != 3 or len(upper_m) != 3 or any(
            not isfinite(lo) or not isfinite(hi) or lo > hi for lo, hi in zip(lower_m, upper_m)
        ):
            raise ValueError("机体包围盒须提供有限、顺序正确的三维上下界。")
        return cls(sqrt(sum(max(abs(lo), abs(hi)) ** 2 for lo, hi in zip(lower_m, upper_m))))


class AnalyticDistanceField(nn.Module):
    """对 SDF 原始碰撞体查询距离；保留位置梯度与训练/专家共用接口。

    箱体、球、圆柱、凸柱和平面的局部距离具有 1-Lipschitz 性；多物体取最小值。
    轨迹整段由共享的多项式区间包络检查。
    """

    def __init__(self, geometry: list[dict], lower_m, upper_m, *, enforce_bounds=True) -> None:
        super().__init__()
        bounds = torch.as_tensor([lower_m, upper_m], dtype=torch.float32)
        if bounds.shape != (2, 3) or not torch.isfinite(bounds).all() or not (bounds[1] > bounds[0]).all():
            raise ValueError("场景须提供有限、严格递增的三维上下界。")
        self.enforce_bounds = bool(enforce_bounds)
        self.kinds = []
        self.prism_groups = []
        for kind in dict.fromkeys(item["kind"] for item in geometry):
            if kind == "prism":
                # 不同边数分别批处理；共同距离函数也用于场景生成和连续验收。
                sizes = sorted({len(item["dimensions"]) for item in geometry if item["kind"] == kind})
                for count in sizes:
                    key = f"prism_{count}"
                    items = [item for item in geometry if item["kind"] == kind and len(item["dimensions"]) == count]
                    self.prism_groups.append(key)
                    self.register_buffer(key + "_pose", torch.tensor([item["pose"] for item in items], dtype=torch.float32))
                    self.register_buffer(key + "_size", torch.tensor([item["dimensions"] for item in items], dtype=torch.float32))
                continue
            if kind not in ("box", "sphere", "cylinder", "plane"):
                raise ValueError(f"不支持的解析碰撞形状：{kind}")
            items = [item for item in geometry if item["kind"] == kind]
            self.kinds.append(kind)
            self.register_buffer(f"{kind}_pose", torch.tensor([item["pose"] for item in items], dtype=torch.float32))
            self.register_buffer(f"{kind}_size", torch.tensor([item["dimensions"] for item in items], dtype=torch.float32))
        self.register_buffer("lower_m", torch.as_tensor(lower_m, dtype=torch.float32))
        self.register_buffer("upper_m", torch.as_tensor(upper_m, dtype=torch.float32))

    def forward(self, points_world_m: Tensor) -> Tensor:
        points = points_world_m.float()
        result = (torch.minimum(points - self.lower_m, self.upper_m - points).amin(-1)
                  if self.enforce_bounds else torch.full_like(points[..., 0], float("inf")))
        for kind in self.kinds:
            pose, size = getattr(self, f"{kind}_pose"), getattr(self, f"{kind}_size")
            result = torch.minimum(result, _minimum_shape_distance(points, kind, pose, size))
        if self.prism_groups:
            for key in self.prism_groups:
                pose, size = getattr(self, key + "_pose"), getattr(self, key + "_size")
                result = torch.minimum(result, _minimum_shape_distance(points, "prism", pose, size))
        return result
