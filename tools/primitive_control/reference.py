"""Time evaluation of an exposure-anchored two-piece P/V/A reference."""
import numpy as np


class PiecewiseReference:
    """A two-piece polynomial anchored to a measured vehicle state."""
    def __init__(self, snapshot, coefficients, duration_s, *, first_segment_duration_s=None):
        self.start = snapshot
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.duration = float(duration_s)
        self.first_segment_duration = (self.duration / 2 if first_segment_duration_s is None
                                       else float(first_segment_duration_s))
        if (self.coefficients.shape != (2, 6, 3) or not np.isfinite(self.coefficients).all()
                or not np.isfinite(self.duration) or not 0 < self.first_segment_duration < self.duration):
            raise ValueError('Invalid two-piece model trajectory.')

    def level_at(self, height_world_m):
        """Set world altitude and preserve the horizontal position and its derivatives."""
        rotation = self.start.world_from_body
        world_coefficients = self.coefficients @ rotation.T
        world_coefficients[..., 2] = 0.
        world_coefficients[:, 0, 2] = height_world_m - self.start.position_world[2]
        return PiecewiseReference(self.start, world_coefficients @ rotation, self.duration,
                                  first_segment_duration_s=self.first_segment_duration)

    def evaluate(self, timestamp_s):
        timestamp_s = float(timestamp_s)
        if not self.start.time_s <= timestamp_s <= self.start.time_s+self.duration:
            raise ValueError('Requested time is outside the native trajectory.')
        elapsed = min(timestamp_s-self.start.time_s, self.duration)
        segment = int(elapsed >= self.first_segment_duration)
        t = elapsed-segment*self.first_segment_duration
        c = self.coefficients[segment]
        p = np.polynomial.polynomial.polyval(t, c)
        v = np.polynomial.polynomial.polyval(t, c[1:]*np.arange(1,6)[:,None])
        a = np.polynomial.polynomial.polyval(t, c[2:]*(np.arange(2,6)*np.arange(1,5))[:,None])
        r = self.start.world_from_body
        return self.start.position_world+r@p, r@v, r@a

    def kinematics(self, timestamps_s):
        timestamps = np.asarray(timestamps_s, dtype=float)
        if ((timestamps < self.start.time_s) | (timestamps > self.start.time_s+self.duration)).any():
            raise ValueError('Requested times are outside the native trajectory.')
        elapsed = np.minimum(timestamps-self.start.time_s, self.duration)
        segment = (elapsed >= self.first_segment_duration).astype(int)
        t = elapsed-segment*self.first_segment_duration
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
