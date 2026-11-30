"""网络配置：结构超参与设备物理参数分开定义。"""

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


@dataclass(frozen=True)
class VisionConfig:
    """深度编码与空间注意力共用的配置，不依赖时序模型或控制输出。"""

    camera: CameraConfig
    depth_scale_m: float
    rope_wavelength_range_m: tuple[float, float]
    model_dim: int = 96
    num_heads: int = 4
    cnn_channels: tuple[int, ...] = (24, 48, 96)
    spatial_layers: int = 2
    ffn_dim: int = 192
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        dimensions = (
            self.model_dim, self.num_heads, self.spatial_layers,
            self.ffn_dim,
        )
        if any(value <= 0 for value in dimensions):
            raise ValueError("视觉网络维度和层数必须为正。")
        if self.model_dim % self.num_heads or self.head_dim % 2:
            raise ValueError("model_dim 必须整除 num_heads，且每头维度必须为偶数。")
        if not self.cnn_channels or any(value <= 0 for value in self.cnn_channels):
            raise ValueError("CNN 通道配置必须为非空的正整数序列。")
        if self.cnn_channels[-1] != self.model_dim:
            raise ValueError("CNN 最后一层通道数必须等于 model_dim。")
        if self.camera.height % self.patch_size or self.camera.width % self.patch_size:
            raise ValueError("深度图尺寸必须整除 CNN 总下采样倍率。")
        if not isfinite(self.depth_scale_m) or self.depth_scale_m <= 0:
            raise ValueError("固定深度缩放尺度必须为正且有限。")
        if len(self.rope_wavelength_range_m) != 2:
            raise ValueError("RoPE 波长范围必须包含下界和上界。")
        minimum, maximum = self.rope_wavelength_range_m
        if not (isfinite(minimum) and isfinite(maximum) and 0 < minimum <= maximum):
            raise ValueError("RoPE 波长必须满足 0 < 下界 <= 上界，单位为米。")
        if not isfinite(self.norm_eps) or self.norm_eps <= 0:
            raise ValueError("归一化数值精度参数必须为正且有限。")

    @property
    def head_dim(self) -> int:
        return self.model_dim // self.num_heads

    @property
    def patch_size(self) -> int:
        return 2 ** len(self.cnn_channels)

    @property
    def token_count(self) -> int:
        return (self.camera.height // self.patch_size) * (self.camera.width // self.patch_size)
