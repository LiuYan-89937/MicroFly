"""Global minimum-jerk interpolation with fixed start PVA and free knot VA."""
from functools import lru_cache

import torch

from .piecewise import PiecewiseQuintic
from .trajectory import quintic_coefficients


@lru_cache(maxsize=None)
def _coefficient_map(anchor_times):
    """Eliminate all free derivatives once, in float64; no per-curve optimizer."""
    times = torch.tensor((0., *anchor_times), dtype=torch.float64)
    durations = times.diff()
    if not bool((durations > 0).all()) or not torch.allclose(durations, durations[:1].expand_as(durations)):
        raise ValueError('Anchor times must be positive, increasing, and equally spaced.')
    pieces = len(anchor_times)

    def coefficients(p, v, a):
        return quintic_coefficients(p[:-1], v[:-1], a[:-1], p[1:], v[1:], a[1:], durations)

    base, free = [], []
    for column in range(pieces+3):
        p, v, a = (torch.zeros(pieces+1, 1, dtype=torch.float64) for _ in range(3))
        if column < 3:
            (p, v, a)[column][0] = 1.
        else:
            p[column-2] = 1.
        base.append(coefficients(p, v, a).squeeze(-1))
    for column in range(2*pieces):
        p, v, a = (torch.zeros(pieces+1, 1, dtype=torch.float64) for _ in range(3))
        (v, a)[column % 2][column//2+1] = 1.
        free.append(coefficients(p, v, a).squeeze(-1))
    base, free = torch.stack(base, -1), torch.stack(free, -1)
    order = torch.arange(6, dtype=torch.float64)
    derivative = order*(order-1)*(order-2)
    gram = derivative[:, None]*derivative[None, :]/(order[:, None]+order[None, :]-5).clamp_min(1)
    gram = gram[None]/durations[:, None, None]**5
    hessian = torch.einsum('pni,pnm,pmj->ij', free, gram, free)
    linear = torch.einsum('pni,pnm,pmj->ij', free, gram, base)
    optimum = torch.linalg.solve(hessian, -linear)
    return base+torch.einsum('pni,ij->pnj', free, optimum)


def minimum_jerk_anchors(p0, v0, a0, anchors, anchor_times):
    """Positions [...,K,3], initial PVA [...,3]; all coordinates in one frame."""
    times = tuple(float(t) for t in anchor_times)
    if anchors.shape[-2:] != (len(times), 3) or anchors.shape[:-2] != p0.shape[:-1]:
        raise ValueError('Anchor batch must match start PVA.')
    inputs = torch.cat((torch.stack((p0, v0, a0), -2), anchors), -2)
    coefficients = torch.einsum('pnc,...cd->...pnd', _coefficient_map(times).to(inputs), inputs)
    return PiecewiseQuintic(coefficients, torch.full_like(p0[..., 0], times[-1]))
