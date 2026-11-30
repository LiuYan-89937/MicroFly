"""Retinotopic indices and fixed, validity-aware depth-to-stimulus conversion."""
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from microfly.camera import CameraGeometry
from microfly.depth import prepare_depth


def retinal_layout(graph):
    locations = {}
    for index, (kind, uv) in enumerate(zip(graph.node_type.tolist(), graph.node_uv.tolist(), strict=True)):
        key = (graph.cell_types[kind], *uv)
        if key in locations:
            raise ValueError('Duplicate cell type at a retinal location.')
        locations[key] = index
    coordinates = sorted((u, v) for name, u, v in locations if name == graph.input_types[0])
    for name in graph.input_types:
        if sorted((u, v) for kind, u, v in locations if kind == name) != coordinates:
            raise ValueError('Photoreceptor types must share the same retinal lattice.')
    input_nodes = [[locations[name, u, v] for u, v in coordinates] for name in graph.input_types]
    cell_types = tuple(name for name in graph.cell_types if name not in graph.input_types)
    output_nodes = [[locations.get((name, u, v), -1) for u, v in coordinates] for name in cell_types]
    return (torch.tensor(coordinates, dtype=torch.long),
            torch.tensor(input_nodes, dtype=torch.long),
            torch.tensor(output_nodes, dtype=torch.long), cell_types)


class RetinalDepthAdapter(nn.Module):
    """I=d0/(d0+z), then valid-pixel averaging; missing regions receive neutral input."""

    def __init__(self, vision, retina, uv):
        super().__init__()
        self.camera = vision.camera
        self.depth_scale_m = vision.depth_scale_m
        self.aperture_px = retina.aperture_px
        self.neutral_stimulus = retina.neutral_stimulus
        u, v = uv.float().unbind(-1)
        pixel_x = self.camera.cx + retina.column_pitch_px * (u + v / 2)
        pixel_y = self.camera.cy + retina.column_pitch_px * sqrt(3) / 2 * v
        grid = torch.stack((2*(pixel_x+0.5)/self.camera.width-1,
                            2*(pixel_y+0.5)/self.camera.height-1), dim=-1)
        self.register_buffer('grid', grid[None, None])
        self.register_buffer('inside', (pixel_x >= 0) & (pixel_x <= self.camera.width-1)
                             & (pixel_y >= 0) & (pixel_y <= self.camera.height-1))
        geometry = CameraGeometry(self.camera, norm_eps=vision.norm_eps)
        self.register_buffer('directions', geometry.directions(pixel_x, pixel_y))

    def forward(self, depth_m):
        if depth_m.ndim != 4 or depth_m.shape[1:] != (1, self.camera.height, self.camera.width):
            raise ValueError('Depth input must be [B, 1, camera_height, camera_width].')
        depth, valid = prepare_depth(depth_m)
        encoded = self.depth_scale_m / (self.depth_scale_m + depth)
        channels = torch.cat((encoded * valid, valid.float()), dim=1)
        pooled = F.avg_pool2d(channels, self.aperture_px, stride=1, padding=self.aperture_px//2)
        sampled = F.grid_sample(pooled, self.grid.expand(depth.shape[0], -1, -1, -1),
                                align_corners=False)
        signal_sum, coverage = sampled[:, :, 0].unbind(1)
        coverage = torch.where(self.inside, coverage, torch.zeros_like(coverage))
        valid_location = coverage > 0
        denominator = torch.where(valid_location, coverage, torch.ones_like(coverage))
        signal = torch.where(valid_location, signal_sum / denominator, self.neutral_stimulus)
        return signal, coverage
