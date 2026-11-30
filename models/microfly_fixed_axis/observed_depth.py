"""A scale reference from the current model-resolution optical depth exposure."""
import numpy as np
import torch


def median_observed_depth(frame):
    frame = np.asarray(frame)
    valid = frame[np.isfinite(frame) & (frame > 0)]
    return float(np.median(valid)) if valid.size else 0.0


def exposure_depth_scales(depth):
    """One reference per image. Zero denotes an entirely missing exposure."""
    frames = depth.detach().to(device='cpu', dtype=torch.float32).numpy()
    if frames.ndim < 3 or frames.shape[-3] != 1:
        raise ValueError('Expected optical depth with trailing dimensions [1, H, W].')
    values = [median_observed_depth(frame) for frame in frames.reshape(-1, *frames.shape[-2:])]
    return torch.tensor(values, dtype=torch.float32).reshape(*frames.shape[:-3], 1)
