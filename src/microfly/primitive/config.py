"""显式配置模型、训练与风险尺度；相机/连接组来自既有真实资产。"""
from dataclasses import asdict, dataclass, replace
from math import isfinite, sqrt
from pathlib import Path
import json
import tomllib

from ..config import CameraConfig
from ..planner.config import CircuitConfig, RetinaConfig
from ..planner.connectome import ConnectomeAsset


@dataclass(frozen=True)
class FlyVisReadoutConfig:
    camera: CameraConfig
    depth_scale_m: float
    model_dim: int
    ffn_dim: int
    norm_eps: float


@dataclass(frozen=True)
class PrimitiveConfig:
    schema: str
    graph: Path
    camera: Path
    height: int
    width: int
    depth_scale_m: float
    norm_eps: float
    aperture_px: int
    readout_stride: int
    missing_stimulus: str
    sample_period_s: float
    integration_substeps: int
    warmup_frames: int
    strength_mode: str
    local_feature_dim: int
    readout_hidden_dim: int
    visual_dim: int
    head_hidden_dim: int
    horizon_s: float

    def __post_init__(self):
        if self.schema != 'flyvis_goal_primitive_v1' or self.strength_mode != 'shared':
            raise ValueError('新模型只接受 flyvis_goal_primitive_v1 和共享边参数。')
        for name in ('height', 'width', 'aperture_px', 'readout_stride', 'integration_substeps',
                     'warmup_frames', 'local_feature_dim', 'readout_hidden_dim', 'visual_dim', 'head_hidden_dim'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} 必须是正整数。')
        for name in ('depth_scale_m', 'norm_eps', 'sample_period_s', 'horizon_s'):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f'{name} 必须是有限正值。')

    def identity(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


@dataclass(frozen=True)
class LossConfig:
    coefficient_weight: float
    collision_mean_weight: float
    collision_peak_weight: float
    interval_count: int
    safety_margin_m: float
    risk_decay_m: float
    risk_temperature: float
    boundary_tolerance: float

    def __post_init__(self):
        weights = (self.coefficient_weight, self.collision_mean_weight, self.collision_peak_weight)
        if any(not isfinite(x) or x < 0 for x in weights) or self.coefficient_weight <= 0:
            raise ValueError('拟合权重须为正，其余损失权重须非负且有限。')
        if sum(weights[1:]) <= 0:
            raise ValueError('当前合同要求启用碰撞风险损失。')
        if type(self.interval_count) is not int or self.interval_count <= 0:
            raise ValueError('碰撞区间数必须是正整数。')
        if any(not isfinite(x) or x <= 0 for x in (self.safety_margin_m, self.risk_decay_m,
                                                  self.risk_temperature, self.boundary_tolerance)):
            raise ValueError('碰撞尺度和教师边界容差须是有限正值。')


@dataclass(frozen=True)
class TrainingConfig:
    device: str
    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float
    max_grad_norm: float
    checkpoint_every_updates: int

    def __post_init__(self):
        if self.device not in ('cpu', 'mps', 'cuda'):
            raise ValueError('训练设备须显式指定 cpu、mps 或 cuda。')
        for name in ('epochs', 'batch_size', 'checkpoint_every_updates'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} 必须是正整数。')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed 必须是非负整数。')
        if any(not isfinite(x) or x <= 0 for x in (self.learning_rate, self.eps, self.max_grad_norm)):
            raise ValueError('优化器步长、精度和梯度上限必须是有限正值。')
        if not isfinite(self.weight_decay) or self.weight_decay < 0 or len(self.betas) != 2 or any(
                not isfinite(x) or not 0 <= x < 1 for x in self.betas):
            raise ValueError('AdamW 参数无效。')


def load_config(path):
    path = Path(path).resolve()
    payload = tomllib.loads(path.read_text())
    if set(payload) != {'model', 'loss', 'training'}:
        raise ValueError('配置必须且仅包含 model、loss、training。')
    model = dict(payload['model'])
    for name in ('graph', 'camera'):
        model[name] = (path.parent / model[name]).resolve()
    training = dict(payload['training'])
    training['betas'] = tuple(training['betas'])
    return PrimitiveConfig(**model), LossConfig(**payload['loss']), TrainingConfig(**training)


def load_backbone(config):
    """沿用原相机像素中心缩放和六角视网膜适配。无文件哈希。"""
    graph = ConnectomeAsset.load(config.graph)
    payload = json.loads(config.camera.read_text())
    camera = CameraConfig(**payload['camera'],
                          body_from_optical=tuple(tuple(r) for r in payload['body_from_optical']))
    sx, sy = config.width / camera.width, config.height / camera.height
    camera = replace(camera, width=config.width, height=config.height,
                     fx=camera.fx*sx, fy=camera.fy*sy,
                     cx=(camera.cx+0.5)*sx-0.5, cy=(camera.cy+0.5)*sy-0.5)
    uv = graph.node_uv[graph.node_type == graph.cell_types.index(graph.input_types[0])].double()
    coordinates = (uv[:, 0]+uv[:, 1]/2, uv[:, 1]*sqrt(3)/2)
    bounds, border = [], config.aperture_px // 2
    for coordinate, center, size in zip(coordinates, (camera.cx, camera.cy), (config.width, config.height)):
        low, high = coordinate.min().item(), coordinate.max().item()
        if low < 0:
            bounds.append((center-border)/-low)
        if high > 0:
            bounds.append((size-1-border-center)/high)
    if not bounds or min(bounds) <= 0:
        raise ValueError('相机与连接组无法形成有效视网膜映射。')
    vision = FlyVisReadoutConfig(camera, config.depth_scale_m, config.local_feature_dim,
                                config.readout_hidden_dim, config.norm_eps)
    retina = RetinaConfig(min(bounds), config.aperture_px, config.readout_stride, config.missing_stimulus)
    circuit = CircuitConfig(config.sample_period_s, config.integration_substeps,
                            config.warmup_frames, config.strength_mode)
    return graph, vision, retina, circuit
