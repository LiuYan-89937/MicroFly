"""Optical rays aligned with the reference depth resize."""

import numpy as np
import torch
from torch.nn.functional import interpolate


def observation_rays(camera, height, width):
    """Return optical rays at the exact native pixels selected by nearest-exact resize."""
    native = camera['camera']
    rows = torch.arange(native['height'], dtype=torch.float32)[None, None, :, None]
    columns = torch.arange(native['width'], dtype=torch.float32)[None, None, None, :]
    y = interpolate(rows, size=(height, 1), mode='nearest-exact')[0, 0, :, 0].numpy()
    x = interpolate(columns, size=(1, width), mode='nearest-exact')[0, 0, 0, :].numpy()
    x, y = np.meshgrid(x.astype(np.float64), y.astype(np.float64))
    return np.stack(((x - native['cx']) / native['fx'], (y - native['cy']) / native['fy'],
                     np.ones_like(x)), axis=-1)
