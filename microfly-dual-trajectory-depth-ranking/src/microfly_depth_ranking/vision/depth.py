"""深度有效性预处理；仅供 FlyVis 刺激适配，不包含独立深度编码分支。"""
import torch
from torch import Tensor

def prepare_depth(depth_m: Tensor) -> tuple[Tensor, Tensor]:
    """零、负数及非有限深度表示未知；返回 FP32 米制深度和有效标记。"""
    depth = depth_m.float()
    valid = torch.isfinite(depth) & (depth > 0)
    return torch.where(valid, depth, torch.zeros_like(depth)), valid
