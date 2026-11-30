"""Model-only configuration: this variant does not launch collection or training."""
from dataclasses import asdict, dataclass, replace
import json
from math import isfinite, sqrt
from pathlib import Path
import tomllib

from microfly.config import CameraConfig
from microfly.resources import recorded_asset_path
from .circuit_config import CircuitConfig, RetinaConfig
from microfly.planner.connectome import ConnectomeAsset


@dataclass(frozen=True)
class FlyVisReadoutConfig:
    camera: CameraConfig
    depth_scale_m: float
    model_dim: int
    ffn_dim: int
    norm_eps: float
    readout_mode: str
    readout_cells: str
    initial_duration_s: float
    motion_hidden_dim: int
    attention_heads: int
    attention_ffn_dim: int
    attention_dropout: float
    local_attention_layers: int


@dataclass(frozen=True)
class PrimitiveConfig:
    schema: str
    initialization: str
    graph: Path
    camera: Path
    height: int
    width: int
    depth_scale_m: float
    norm_eps: float
    aperture_px: int
    neutral_stimulus: float
    sample_period_s: float
    integration_substeps: int
    strength_mode: str
    readout_mode: str
    readout_cells: str
    initial_duration_s: float
    readout_hidden_dim: int
    local_attention_layers: int
    visual_dim: int
    head_hidden_dim: int
    horizon_s: float
    condition_hidden_dim: int
    attention_heads: int
    attention_ffn_dim: int
    attention_dropout: float
    motion_hidden_dim: int
    goal_mode: str = 'task_goal'
    condition_scaling: str = 'training_standard'

    def __post_init__(self):
        if self.goal_mode not in ('task_goal', 'teacher_endpoint', 'task_direction'):
            raise ValueError('Goal semantics must explicitly select task_goal, teacher_endpoint or task_direction.')
        if self.condition_scaling not in ('none', 'training_standard'):
            raise ValueError('Condition scaling must select raw values or fixed training statistics.')
        if self.schema != 'flyvis_continuous_retinal_local_v1':
            raise ValueError('Expected the full-resolution retinal readout schema.')
        if self.initialization not in ('upstream_initializer', 'official_optic_flow_checkpoint'):
            raise ValueError('Choose scratch or official pretrained circuit initialization explicitly.')
        if self.strength_mode != 'shared' or self.readout_mode != 'signed':
            raise ValueError('This variant uses shared strengths and signed voltage readout.')
        if self.readout_cells != 'non_photoreceptor':
            raise ValueError('Readout includes all non-photoreceptor cell types.')
        for name in ('height', 'width', 'aperture_px', 'integration_substeps',
                     'readout_hidden_dim', 'local_attention_layers', 'visual_dim',
                     'head_hidden_dim', 'condition_hidden_dim', 'attention_heads', 'attention_ffn_dim', 'motion_hidden_dim'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f'{name} must be a positive integer.')
        for name in ('depth_scale_m', 'norm_eps', 'sample_period_s', 'horizon_s'):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if not isfinite(self.initial_duration_s) or self.initial_duration_s < 0:
            raise ValueError('Initial neutral exposure must be finite and nonnegative.')
        if self.visual_dim % self.attention_heads:
            raise ValueError('Visual width must be divisible by the attention head count.')
        if not isfinite(self.attention_dropout) or not 0 <= self.attention_dropout < 1:
            raise ValueError('Attention dropout must lie in [0, 1).')
        if self.aperture_px % 2 != 1:
            raise ValueError('Aperture must be odd.')
        if not isfinite(self.neutral_stimulus) or not 0 <= self.neutral_stimulus <= 1:
            raise ValueError('Neutral stimulus must lie in [0, 1].')

    def identity(self):
        return {key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(self).items()}


def load_config(path):
    path = recorded_asset_path(Path(path).resolve())
    payload = tomllib.loads(path.read_text())
    if set(payload) != {'model'}:
        raise ValueError('This backbone-only configuration contains one [model] table.')
    values = dict(payload['model'])
    for name in ('graph', 'camera'):
        values[name] = recorded_asset_path((path.parent / values[name]).resolve())
    return PrimitiveConfig(**values)


def load_backbone(config):
    graph = ConnectomeAsset.load(config.graph)
    if graph.provenance.get('initialization') != config.initialization:
        raise ValueError('Circuit asset does not match the explicitly selected initialization.')
    circuit = CircuitConfig(config.sample_period_s, config.integration_substeps, 0, config.strength_mode)
    if float(graph.type_time_constant.min()) < circuit.integration_dt_s:
        raise ValueError('Reduce integration step size to preserve the pretrained time constants.')
    payload = json.loads(config.camera.read_text())
    camera = CameraConfig(**payload['camera'],
                          body_from_optical=tuple(tuple(row) for row in payload['body_from_optical']))
    sx, sy = config.width / camera.width, config.height / camera.height
    camera = replace(camera, width=config.width, height=config.height,
                     fx=camera.fx*sx, fy=camera.fy*sy,
                     cx=(camera.cx+0.5)*sx-0.5, cy=(camera.cy+0.5)*sy-0.5)
    uv = graph.node_uv[graph.node_type == graph.cell_types.index(graph.input_types[0])].double()
    coordinates = (uv[:, 0]+uv[:, 1]/2, uv[:, 1]*sqrt(3)/2)
    bounds = []
    border = config.aperture_px // 2
    for coordinate, center, size in zip(coordinates, (camera.cx, camera.cy), (config.width, config.height)):
        low, high = coordinate.min().item(), coordinate.max().item()
        if low < 0:
            bounds.append((center-border)/-low)
        if high > 0:
            bounds.append((size-1-border-center)/high)
    if not bounds or min(bounds) <= 0:
        raise ValueError('The retinal lattice does not fit the camera image.')
    retina = RetinaConfig(min(bounds), config.aperture_px, config.neutral_stimulus)
    vision = FlyVisReadoutConfig(camera, config.depth_scale_m, config.visual_dim,
                                config.readout_hidden_dim, config.norm_eps, config.readout_mode,
                                config.readout_cells, config.initial_duration_s, config.motion_hidden_dim,
                                config.attention_heads, config.attention_ffn_dim, config.attention_dropout,
                                config.local_attention_layers)
    return graph, vision, retina, circuit
