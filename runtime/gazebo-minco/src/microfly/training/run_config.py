"""训练运行参数和模型配置装配；相机来自校准资产，回路共享方式由配置选择。"""

from dataclasses import dataclass, replace
from math import isfinite, sqrt
from pathlib import Path

from ..config import CameraConfig, VisionConfig
from ..planner.config import FusionConfig, PlannerConfig, RetinaConfig
from ..planner.connectome import ConnectomeAsset
from .experiment import TrajectoryExperimentConfig, tomllib
from .augmentation import DepthAugmentationConfig


@dataclass(frozen=True)
class TrainingRunConfig:
    epochs: int
    batch_size: int
    chunk_frames: int
    sample_count: int
    max_grad_norm: float
    seed: int
    visualization: bool = False
    checkpoint_selection: str = "loss"
    gradient_diagnostics: bool = False
    live_metrics: bool = False
    fixed_train_evaluation: bool = False

    def __post_init__(self) -> None:
        if self.checkpoint_selection not in ("loss", "joint_safety_then_progress"):
            raise ValueError("检查点选择须为 loss 或 joint_safety_then_progress。")
        if any(not isinstance(value, int) or value <= 0 for value in (
            self.epochs, self.batch_size, self.chunk_frames, self.sample_count,
        )) or self.sample_count < 2 or not isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("训练批次、分块、周期、采样数及梯度裁剪须为有效正值。")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("须显式提供非负整数随机种子。")


@dataclass(frozen=True)
class AdamWConfig:
    name: str
    lr: float
    weight_decay: float
    betas: list[float]
    eps: float

    def __post_init__(self) -> None:
        if self.name != "AdamW" or not all(isfinite(value) and value > 0 for value in (self.lr, self.eps)) or not (
            isfinite(self.weight_decay) and self.weight_decay >= 0
        ) or len(self.betas) != 2 or any(not 0 <= value < 1 for value in self.betas):
            raise ValueError("当前训练配置使用显式 AdamW 参数，取值须满足优化器定义。")


@dataclass(frozen=True)
class TrainingSettings:
    training: TrainingRunConfig
    optimizer: AdamWConfig
    model: dict
    sensor_randomization: DepthAugmentationConfig

    @classmethod
    def load(cls, path: str | Path) -> "TrainingSettings":
        with Path(path).open("rb") as stream:
            payload = tomllib.load(stream)
        return cls(TrainingRunConfig(**payload["training"]), AdamWConfig(**payload["optimizer"]), payload["model"],
                   DepthAugmentationConfig(**payload["sensor_randomization"]))

    def planner_config(
        self, experiment: TrajectoryExperimentConfig, camera: CameraConfig, graph: ConnectomeAsset,
    ) -> PlannerConfig:
        vision = dict(self.model["vision"])
        height, width = vision.pop("height"), vision.pop("width")
        # align_corners=False 的像素中心缩放：同步修改焦距和主点，不能只缩放图像。
        sx, sy = width / camera.width, height / camera.height
        resized = replace(
            camera, height=height, width=width, fx=camera.fx * sx, fy=camera.fy * sy,
            cx=(camera.cx + 0.5) * sx - 0.5, cy=(camera.cy + 0.5) * sy - 0.5,
        )
        vision["cnn_channels"] = tuple(vision["cnn_channels"])
        vision["rope_wavelength_range_m"] = tuple(vision["rope_wavelength_range_m"])
        retina = dict(self.model["retina"])
        if not retina.pop("fit_to_image"):
            raise ValueError("当前已确认的视网膜配置使用真实图自动适配图像。")
        node_type = graph.cell_types.index(graph.input_types[0])
        uv = graph.node_uv[graph.node_type == node_type].double()
        coordinates = (uv[:, 0] + uv[:, 1] / 2, uv[:, 1] * sqrt(3) / 2)
        bounds, border = [], retina["aperture_px"] // 2
        for coordinate, center, size in zip(coordinates, (resized.cx, resized.cy), (width, height)):
            low, high = coordinate.min().item(), coordinate.max().item()
            if low < 0:
                bounds.append((center - border) / -low)
            if high > 0:
                bounds.append((size - 1 - border - center) / high)
        if not bounds or min(bounds) <= 0:
            raise ValueError("真实图和相机主点无法形成完整落在图像内的非零视网膜间距。")
        return PlannerConfig(
            VisionConfig(camera=resized, **vision), RetinaConfig(column_pitch_px=min(bounds), **retina),
            experiment.circuit_config(**self.model["circuit"]), experiment.trajectory_config(**self.model["trajectory"]),
            FusionConfig(**self.model["fusion"]),
        )
