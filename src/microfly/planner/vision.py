"""唯一视觉分支：深度刺激、FlyVis 递推与保留视线位置的局部读出。"""
from __future__ import annotations
from math import sqrt
from typing import TYPE_CHECKING
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from ..camera import CameraGeometry
from ..depth import prepare_depth
from ..layers import FeedForward
from .circuit import CircuitState, FlyVisCircuit
from .config import CircuitConfig, RetinaConfig
from .connectome import ConnectomeAsset
from ..tokens import RetinalTokens
if TYPE_CHECKING:
    from ..primitive.config import FlyVisReadoutConfig

def _retinal_layout(graph: ConnectomeAsset) -> tuple[Tensor, Tensor, Tensor]:
    """按 (类型,u,v) 显式索引，避免把不规则图错误 reshape 成稠密图像。"""
    locations = {}
    for index, (kind, uv) in enumerate(zip(graph.node_type.tolist(), graph.node_uv.tolist(), strict=True)):
        key = (graph.cell_types[kind], *uv)
        if key in locations:
            raise ValueError("一个类型在同一视网膜位置出现多个节点，需要显式定义读出方式。")
        locations[key] = index
    coordinates = sorted((u, v) for name, u, v in locations if name == graph.input_types[0])
    for name in graph.input_types:
        actual = sorted((u, v) for kind, u, v in locations if kind == name)
        if actual != coordinates or not actual:
            raise ValueError("输入细胞类型必须覆盖同一组非空六角位置。")
    inputs = [[locations[name, u, v] for u, v in coordinates] for name in graph.input_types]
    # 边界上未出现的读出细胞显式标记，不能拿另一个位置的节点填充。
    outputs = [[locations.get((name, u, v), -1) for u, v in coordinates] for name in graph.output_types]
    return tuple(torch.tensor(values, dtype=torch.long, device="cpu") for values in (coordinates, inputs, outputs))


class RetinalDepthAdapter(nn.Module):
    """深度与有效率经过共享可学习适配器，成为各视网膜位置的外部电流。"""

    def __init__(self, vision: FlyVisReadoutConfig, retina: RetinaConfig, uv: Tensor) -> None:
        super().__init__()
        self.aperture_px = retina.aperture_px
        self.missing_stimulus = retina.missing_stimulus
        self.depth_scale_m = vision.depth_scale_m
        camera = vision.camera
        u, v = uv.float().unbind(-1)
        pixel_x = camera.cx + retina.column_pitch_px * (u + v / 2)
        pixel_y = camera.cy + retina.column_pitch_px * sqrt(3) / 2 * v
        grid = torch.stack((
            2 * (pixel_x + 0.5) / camera.width - 1,
            2 * (pixel_y + 0.5) / camera.height - 1,
        ), dim=-1)
        self.register_buffer("grid", grid[None, None])
        geometry = CameraGeometry(camera, norm_eps=vision.norm_eps)
        self.register_buffer("directions", geometry.directions(pixel_x, pixel_y))
        self.register_buffer("inside", (
            (pixel_x >= 0) & (pixel_x <= camera.width - 1)
            & (pixel_y >= 0) & (pixel_y <= camera.height - 1)
        ))
        # 这是深度刺激适配，不声称深度等价于原 FlyVis 的灰度亮度。
        self.stimulus_projection = nn.Linear(2, 1)

    def forward(self, depth_m: Tensor) -> tuple[Tensor, Tensor]:
        depth, valid = prepare_depth(depth_m)
        channels = torch.cat((depth, valid.float()), dim=1)
        pooled = F.avg_pool2d(channels, self.aperture_px, stride=1, padding=self.aperture_px // 2)
        sampled = F.grid_sample(
            pooled, self.grid.float().expand(depth.shape[0], -1, -1, -1), align_corners=False,
        )
        depth_sum, coverage = sampled[:, :, 0].unbind(1)
        point_valid = (coverage > 0) & self.inside
        mean_depth = depth_sum / torch.where(coverage > 0, coverage, torch.ones_like(coverage))
        mean_depth = torch.where(point_valid, mean_depth, torch.zeros_like(mean_depth))
        coverage = torch.where(self.inside, coverage, torch.zeros_like(coverage))
        features = torch.stack((mean_depth / self.depth_scale_m, coverage), dim=-1)
        current = self.stimulus_projection(features.to(self.stimulus_projection.weight.dtype))
        current = current.sigmoid().squeeze(-1)
        # learned_baseline 保留 σ(b)；zero 关闭缺测处的外部电流，供消融比较。
        # 两种模式都保留 coverage 和内部活动，不把缺测解释成空旷。
        if self.missing_stimulus == "zero":
            current = torch.where(point_valid, current, torch.zeros_like(current))
        return current, coverage


class FlyVisEncoder(nn.Module):
    """有持久状态的空间回路编码器；输出特征，不输出飞行指令或显式光流。"""

    def __init__(
        self, graph: ConnectomeAsset, vision: FlyVisReadoutConfig,
        retina: RetinaConfig, circuit: CircuitConfig,
    ) -> None:
        super().__init__()
        uv, inputs, outputs = _retinal_layout(graph)
        selected = (
            ((uv % retina.readout_stride) == 0).all(dim=-1) & (outputs >= 0).any(dim=0)
        ).nonzero().flatten()
        if selected.numel() == 0:
            raise ValueError("读出倍率在此连接组中没有留下任何视网膜位置。")
        self.node_count = graph.node_count
        self.register_buffer("input_nodes", inputs)
        self.register_buffer("output_nodes", outputs[:, selected].clamp_min(0))
        self.register_buffer("output_present", outputs[:, selected] >= 0)
        self.register_buffer("readout_positions", selected)
        self.adapter = RetinalDepthAdapter(vision, retina, uv)
        self.circuit = FlyVisCircuit(graph, circuit)
        # 每个位置按细胞类型展开，并给出结构缺失掩码，保留局部空间对应关系。
        self.readout = FeedForward(2 * len(graph.output_types) + 1, vision.ffn_dim, vision.model_dim)

    def _stimulus(self, depth_m: Tensor) -> tuple[Tensor, Tensor]:
        """逐帧独立的视网膜适配，可合并批量轴与时间轴计算。"""
        current, coverage = self.adapter(depth_m)
        batch = depth_m.shape[0]
        stimulus = current.new_zeros(batch, self.node_count).scatter(
            1, self.input_nodes.flatten()[None].expand(batch, -1),
            current[:, None].expand(-1, self.input_nodes.shape[0], -1).reshape(batch, -1),
        )
        return stimulus, coverage

    def _readout(self, activity: Tensor, coverage: Tensor) -> RetinalTokens:
        """读出节点已按细胞类型选出；单帧和序列共用同一特征投影。"""
        batch = activity.shape[0]
        present = self.output_present[None].expand(batch, -1, -1)
        activity = activity.relu() * present
        features = torch.cat((activity, present.to(activity.dtype)), dim=1).transpose(1, 2)
        coverage = coverage[:, self.readout_positions]
        features = torch.cat((features, coverage[..., None]), dim=-1)
        tokens = self.readout(features.to(self.readout.gate_projection.weight.dtype))
        directions = self.adapter.directions[self.readout_positions][None].expand(batch, -1, -1)
        return RetinalTokens(tokens, directions, coverage)

    def forward(
        self, depth_m: Tensor, state: CircuitState | None = None, elapsed_s=None,
    ) -> tuple[RetinalTokens, CircuitState]:
        stimulus, coverage = self._stimulus(depth_m)
        if state is None:
            state = self.circuit.initial_state(depth_m.shape[0])
        state = self.circuit(stimulus, state, elapsed_s)
        return self._readout(state.activity[:, self.output_nodes], coverage), state

    def forward_sequence(
        self, depth_m: Tensor, state: CircuitState | None = None, elapsed_s=None,
    ) -> tuple[RetinalTokens, CircuitState]:
        """只顺序递推神经活动，读出合并为 [B*L,P,D] 交给逐帧空间融合。"""
        batch, length = depth_m.shape[:2]
        stimulus, coverage = self._stimulus(depth_m.flatten(0, 1))
        if state is None:
            state = self.circuit.initial_state(batch)
        activity = []
        if elapsed_s is not None and tuple(elapsed_s.shape) != (batch, length):
            raise ValueError('时间间隔必须与深度序列批次及帧数一致。')
        for index, frame in enumerate(stimulus.unflatten(0, (batch, length)).unbind(1)):
            state = self.circuit(frame, state, None if elapsed_s is None else elapsed_s[:, index])
            activity.append(state.activity[:, self.output_nodes])
        # 保持 B、L 的原始顺序；不跨时间混合特征，也不截断块内梯度。
        readout = torch.stack(activity, dim=1).flatten(0, 1)
        return self._readout(readout, coverage), state

    def advance_sequence(self, depth_m: Tensor, state: CircuitState | None = None, elapsed_s=None) -> CircuitState:
        """历史重放只更新回路；批量适配深度，省去未使用的读出和空间网络。"""
        batch, length = depth_m.shape[:2]
        stimulus, _ = self._stimulus(depth_m.flatten(0, 1))
        if state is None:
            state = self.circuit.initial_state(batch)
        if elapsed_s is not None and tuple(elapsed_s.shape) != (batch, length):
            raise ValueError('预热间隔必须与深度序列批次及帧数一致。')
        for index, frame in enumerate(stimulus.unflatten(0, (batch, length)).unbind(1)):
            state = self.circuit(frame, state, None if elapsed_s is None else elapsed_s[:, index])
        return state
