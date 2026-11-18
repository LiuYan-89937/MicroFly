"""相机几何配置。"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class CameraConfig:
    """图像内参与光学系到机体 FLU 的安装外参；距离统一使用米。"""

    height: int
    width: int
    fx: float
    fy: float
    cx: float
    cy: float
    body_from_optical: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if self.height <= 0 or self.width <= 0:
            raise ValueError("深度图尺寸必须为正。")
        if not all(isfinite(value) for value in (self.fx, self.fy, self.cx, self.cy)):
            raise ValueError("相机内参必须为有限数值。")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("相机焦距 fx、fy 必须为正。")
        pose = self.body_from_optical
        if len(pose) != 4 or any(len(row) != 4 for row in pose) or not all(
            isfinite(value) for row in pose for value in row
        ) or tuple(pose[-1]) != (0, 0, 0, 1):
            raise ValueError("相机安装外参须为有限的 4×4 齐次变换，末行为 [0,0,0,1]。")
