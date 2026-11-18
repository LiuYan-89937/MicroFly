"""Compute progress thresholds without depending on a flight controller."""
import math

import numpy as np


def arc_progress(reference, elapsed_s, period_s):
    """Approximate the executed arc fraction with the original trapezoidal rule."""
    if not math.isfinite(period_s) or period_s <= 0:
        raise ValueError('The arc integration period must be positive.')
    grid = np.linspace(0, reference.duration, math.ceil(reference.duration / period_s) + 1)
    _, velocity, _ = reference.kinematics(reference.start.time_s + grid)
    speed = np.linalg.norm(velocity, axis=-1)
    arc = np.r_[0., np.cumsum((speed[:-1] + speed[1:]) * np.diff(grid) / 2)]
    return float(np.interp(elapsed_s, grid, arc) / arc[-1]) if arc[-1] > 0 else 0.


def target_arc_fraction(speed_mps, speed_breakpoints, fractions):
    """Interpolate the handoff threshold, holding it constant outside the configured range."""
    return float(np.interp(speed_mps, speed_breakpoints, fractions))
