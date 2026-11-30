"""统一针孔反投影与安装外参；三维点和视线方向使用不同的变换。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import CameraConfig


def native_sample_indices(native_length: int, samples: int):
    """Native pixel centers selected by the model's nearest-exact resize."""
    pixels = torch.arange(native_length, dtype=torch.float32)[None, None]
    return F.interpolate(pixels, size=samples, mode="nearest-exact").flatten().long().numpy()


class CameraGeometry(nn.Module):
    """所有输出均位于观测时刻的机体 FLU，随后在该次预测内固定。"""

    def __init__(self, camera: CameraConfig, *, norm_eps: float) -> None:
        super().__init__()
        self.camera = camera
        self.norm_eps = norm_eps
        pose = torch.tensor(camera.body_from_optical, dtype=torch.float32)
        rotation = pose[:3, :3]
        if not torch.allclose(rotation.T @ rotation, torch.eye(3), atol=norm_eps, rtol=norm_eps) or not torch.isclose(
            torch.linalg.det(rotation), torch.ones(()), atol=norm_eps, rtol=norm_eps,
        ):
            raise ValueError("相机外参的旋转部分须为正交、右手旋转矩阵。")
        self.register_buffer("rotation", rotation)
        self.register_buffer("translation", pose[:3, 3])

    def optical_rays(self, u: Tensor, v: Tensor) -> Tensor:
        return torch.stack((
            (u.float() - self.camera.cx) / self.camera.fx,
            (v.float() - self.camera.cy) / self.camera.fy,
            torch.ones_like(u, dtype=torch.float32),
        ), dim=-1)

    def directions(self, u: Tensor, v: Tensor) -> Tensor:
        # 方向只旋转；单位视线用于关联两个不同采样网格上的特征。
        rays = self.optical_rays(u, v) @ self.rotation.float().T
        return F.normalize(rays, dim=-1, eps=self.norm_eps)

    def points(self, u: Tensor, v: Tensor, depth: Tensor, valid: Tensor) -> Tensor:
        optical = self.optical_rays(u, v) * depth.float()[..., None]
        points = optical @ self.rotation.float().T + self.translation.float()
        # 零只是未知坐标的张量占位；是否使用坐标始终由 valid 决定。
        return torch.where(valid[..., None], points, torch.zeros_like(points))
