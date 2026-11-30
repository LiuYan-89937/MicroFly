"""用官方 FlyVis 构建器导出真实图；此模块只在资产制作环境依赖 flyvis。"""

import argparse
import json
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from ..artifacts import file_identity
from .connectome import ConnectomeAsset


def _expand(parameter: Any) -> Tensor:
    return parameter.semantic_values.detach().cpu()[parameter.indices.detach().cpu()]


def _names(values: Any) -> tuple[str, ...]:
    return tuple(value.decode() if isinstance(value, bytes) else str(value) for value in values)


def export_network(network: nn.Module, provenance: dict[str, Any]) -> ConnectomeAsset:
    """导出已构建、可选已载入权重的官方 Network，不重新实现连接组生成逻辑。"""
    from flyvis.network.dynamics import PPNeuronIGRSynapses

    if (
        type(network.dynamics) is not PPNeuronIGRSynapses
        or type(network.dynamics.activation) is not nn.ReLU
    ):
        raise ValueError("当前回路对应官方 PPNeuronIGRSynapses + ReLU 动力学。")
    nodes, edges = network.connectome.nodes, network.connectome.edges
    names = _names(nodes.type[:])
    cell_types = tuple(dict.fromkeys(names))
    type_index = {name: index for index, name in enumerate(cell_types)}
    # FlyVis 导入时可能把默认设备设成 CUDA；资产明确在 CPU 构造。
    node_type = torch.tensor([type_index[name] for name in names], dtype=torch.long, device="cpu")
    first = torch.tensor([names.index(name) for name in cell_types], dtype=torch.long, device="cpu")
    if not torch.equal(torch.as_tensor(nodes.index[:], device="cpu"), torch.arange(len(names), device="cpu")):
        raise ValueError("上游节点行顺序必须与节点索引一致。")

    def shared_node_parameter(name: str) -> Tensor:
        values = _expand(network.node_params[name])
        grouped = values[first]
        if not torch.equal(values, grouped[node_type]):
            raise ValueError(f"上游 {name} 没有按细胞类型共享，不能无损导入此结构。")
        return grouped.float()

    # 保存原始参数表和索引；不能按相同初值合并，因为不同组可能恰好同值。
    strength = network.edge_params.syn_strength
    return ConnectomeAsset(
        source=torch.as_tensor(edges.source_index[:], dtype=torch.long, device="cpu"),
        target=torch.as_tensor(edges.target_index[:], dtype=torch.long, device="cpu"),
        sign=_expand(network.edge_params.sign).float(),
        synapse_count=_expand(network.edge_params.syn_count).float(),
        strength_index=strength.indices.detach().cpu().long().clone(),
        initial_strength=strength.semantic_values.detach().cpu().float().clone(),
        node_type=node_type,
        node_uv=torch.stack((
            torch.as_tensor(nodes.u[:], device="cpu"),
            torch.as_tensor(nodes.v[:], device="cpu"),
        ), dim=-1).long(),
        type_bias=shared_node_parameter("bias"),
        type_time_constant=shared_node_parameter("time_const"),
        cell_types=cell_types,
        input_types=_names(network.connectome.input_cell_types[:]),
        output_types=_names(network.connectome.output_cell_types[:]),
        provenance=provenance,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="完整的官方 Network 配置 JSON")
    parser.add_argument("--sources", type=Path, required=True, help="固定上游版本的配置，例如 configs/upstreams.json")
    parser.add_argument("--output", type=Path, required=True, help="导出的张量资产路径")
    parser.add_argument("--checkpoint", type=Path, help="可选：官方 Network 的纯 state_dict 文件")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    required = {"connectome", "dynamics", "node_config", "edge_config", "stimulus_config"}
    if set(config) != required:
        raise ValueError("配置必须明确给出 Network 的五组参数，不隐式采用上游默认值。")
    package = distribution("flyvis")
    direct_url = package.read_text("direct_url.json")
    installation = json.loads(direct_url) if direct_url else {}
    source = json.loads(args.sources.read_text(encoding="utf-8"))["flyvis"]
    if installation.get("vcs_info", {}).get("commit_id") != source["commit"] or (
        installation.get("url", "").removesuffix(".git") != source["url"].removesuffix(".git")
    ):
        raise ValueError("FlyVis 安装来源不匹配固定版本；请按 pyproject.toml 的 Git 依赖安装后再导出。")
    if args.output.exists():
        raise ValueError("连接组输出已存在；使用新路径保留已有资产。")
    from flyvis.network import Network

    network = Network(**config).cpu()
    if args.checkpoint is not None:
        network.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    provenance = {
        "upstream": "https://github.com/TuragaLab/flyvis",
        "package_version": package.version,
        "installation": installation,
        "source_lock": source,
        "network_config": config,
        "network_config_identity": file_identity(args.config),
        "initialization": "checkpoint" if args.checkpoint else "upstream_initializer",
        "checkpoint_identity": file_identity(args.checkpoint) if args.checkpoint else None,
    }
    graph = export_network(network, provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    graph.save(args.output)
    print(f"已导出 {graph.node_count} 个节点、{graph.source.numel()} 条边：{args.output}")


if __name__ == "__main__":
    main()
