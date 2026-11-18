"""Timestamped world-frame state and PVA evaluation of an accepted curve."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FlightState:
    time_s: float
    position_world: np.ndarray
    velocity_world: np.ndarray
    acceleration_world: np.ndarray
    world_from_body: np.ndarray


class PiecewiseReference:
    """The exact model output, anchored to the measured state at inference."""
    def __init__(self, snapshot, coefficients, duration_s):
        self.start = snapshot
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.duration = float(duration_s)
        if self.coefficients.shape != (2, 6, 3) or not np.isfinite(self.coefficients).all() or self.duration <= 0:
            raise ValueError('Invalid two-piece model trajectory.')

    def evaluate(self, timestamp_s):
        elapsed = float(timestamp_s-self.start.time_s)
        if elapsed < -1e-7 or elapsed > self.duration+1e-7:
            raise ValueError('Requested time is outside the native trajectory.')
        elapsed = float(np.clip(elapsed, 0, self.duration))
        half = self.duration/2
        segment = int(elapsed >= half)
        t = elapsed-segment*half
        c = self.coefficients[segment]
        p = np.polynomial.polynomial.polyval(t, c)
        v = np.polynomial.polynomial.polyval(t, c[1:]*np.arange(1,6)[:,None])
        a = np.polynomial.polynomial.polyval(t, c[2:]*(np.arange(2,6)*np.arange(1,5))[:,None])
        r = self.start.world_from_body
        return self.start.position_world+r@p, r@v, r@a

    def kinematics(self, timestamps_s):
        elapsed = np.asarray(timestamps_s, dtype=float)-self.start.time_s
        if (elapsed < -1e-7).any() or (elapsed > self.duration+1e-7).any():
            raise ValueError('Requested times are outside the native trajectory.')
        elapsed = np.clip(elapsed, 0, self.duration)
        half = self.duration/2
        segment = (elapsed >= half).astype(int)
        t = elapsed-segment*half
        powers = t[:, None]**np.arange(6)[None, :]
        c = self.coefficients[segment]
        points = np.einsum('ni,nij->nj', powers, c)
        velocity = np.einsum('ni,nij->nj', powers[:, :5], c[:, 1:]*np.arange(1, 6)[None, :, None])
        acceleration = np.einsum('ni,nij->nj', powers[:, :4],
            c[:, 2:]*(np.arange(2, 6)*np.arange(1, 5))[None, :, None])
        r = self.start.world_from_body.T
        return points@r+self.start.position_world, velocity@r, acceleration@r

    def positions(self, timestamps_s):
        return self.kinematics(timestamps_s)[0]
