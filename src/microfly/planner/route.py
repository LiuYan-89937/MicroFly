"""Physical-time evaluation of variable-duration piecewise expert routes."""
import numpy as np
import torch

from .trajectory import sample_polynomial


def evaluate_route(coefficients, durations, times):
    """Evaluate P/V/A without fitting, stretching, or extrapolating a route."""
    durations, times = np.asarray(durations), np.asarray(times)
    ends = durations.cumsum()
    if np.any(times < 0) or np.any(times > ends[-1]):
        raise ValueError('Requested teacher times exceed the actual route.')
    pieces = np.searchsorted(ends, times, side='right').clip(max=len(durations)-1)
    starts = np.r_[0., ends[:-1]]
    tensor = lambda value: torch.as_tensor(np.array(value), dtype=torch.float64)
    sampled = sample_polynomial(tensor(np.asarray(coefficients)[pieces])[:, None],
        tensor(durations[pieces])[:, None], tensor((times-starts[pieces])/durations[pieces])[:, None])
    return {name: getattr(sampled, name).reshape(len(times), 3).numpy()
            for name in ('position', 'velocity', 'acceleration')}
