"""与 FlyVis 运行环境解耦的连接组资产：仅包含张量和来源元数据。"""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..artifacts import save_tensors


@dataclass(frozen=True)
class ConnectomeAsset:
    """保存上游强度参数表与逐边分组索引；偏置和时间常数按细胞类型存储。"""

    source: Tensor
    target: Tensor
    sign: Tensor
    synapse_count: Tensor
    strength_index: Tensor
    initial_strength: Tensor
    node_type: Tensor
    node_uv: Tensor
    type_bias: Tensor
    type_time_constant: Tensor
    cell_types: tuple[str, ...]
    input_types: tuple[str, ...]
    output_types: tuple[str, ...]
    provenance: dict[str, Any]

    def __post_init__(self) -> None:
        # 所有结构校验集中在资产边界，不放进逐帧神经元更新循环。
        nodes, edges, types = self.node_type.numel(), self.source.numel(), len(self.cell_types)
        edge_arrays = (self.source, self.target, self.sign, self.synapse_count, self.strength_index)
        if not nodes or not edges or any(x.shape != (edges,) for x in edge_arrays):
            raise ValueError("连接组必须包含节点和等长的一维边字段。")
        if self.initial_strength.ndim != 1 or not self.initial_strength.numel():
            raise ValueError("连接强度参数表必须为非空一维张量。")
        if self.node_type.shape != (nodes,) or self.node_uv.shape != (nodes, 2):
            raise ValueError("节点类型和六角坐标的形状不匹配。")
        if self.type_bias.shape != (types,) or self.type_time_constant.shape != (types,):
            raise ValueError("动力学参数必须按 cell_types 的顺序存储。")
        for indices, size in (
            (self.source, nodes), (self.target, nodes), (self.node_type, types),
            (self.strength_index, self.initial_strength.numel()),
        ):
            if indices.dtype != torch.long or bool(((indices < 0) | (indices >= size)).any()):
                raise ValueError("连接组索引必须是范围内的 int64。")
        if self.node_uv.dtype != torch.long:
            raise ValueError("六角轴坐标必须是 int64。")
        values = (getattr(self, field.name) for field in fields(self))
        tensors = [value for value in values if isinstance(value, Tensor)]
        if any(x.device.type != "cpu" or not bool(torch.isfinite(x).all()) for x in tensors):
            raise ValueError("连接组资产必须使用有限的 CPU 张量；设备迁移由模型负责。")
        if not bool(((self.sign == -1) | (self.sign == 1)).all()):
            raise ValueError("每条边必须有固定的兴奋或抑制符号。")
        if any(bool((value < 0).any()) for value in (self.synapse_count, self.initial_strength)) or bool(
            (self.type_time_constant <= 0).any()
        ):
            raise ValueError("突触数量、强度不能为负，时间常数必须为正。")
        names = set(self.cell_types)
        if len(names) != types or not self.input_types or not self.output_types:
            raise ValueError("细胞类型必须唯一，输入和读出类型不能为空。")
        if not set(self.input_types + self.output_types) <= names:
            raise ValueError("输入或读出类型不属于此连接组。")

    @property
    def node_count(self) -> int:
        return self.node_type.numel()

    def save(self, path: str | Path) -> None:
        payload = {field.name: getattr(self, field.name) for field in fields(self)}
        save_tensors(path, {"schema_version": 2, "connectome": payload})

    @classmethod
    def load(cls, path: str | Path) -> "ConnectomeAsset":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["schema_version"] != 2:
            raise ValueError("需要包含上游强度分组索引的 v2 连接组资产，请用当前导出器重新导出。")
        return cls(**payload["connectome"])
