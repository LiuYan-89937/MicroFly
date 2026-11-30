"""Stateful heading reference shared by camera simulation and execution."""
import numpy as np


HEADING_EPSILON = 1e-8


def wrap_angle(value):
    return float(np.arctan2(np.sin(value), np.cos(value)))


class HeadingReference:
    """Follow a heading with bounded angular speed and acceleration (SI units)."""
    def __init__(self, initial, maximum_rate, acceleration):
        self.heading, self.rate, self.time = float(initial), 0., None
        self.maximum_rate, self.acceleration = float(maximum_rate), float(acceleration)
        if not np.isfinite([initial, maximum_rate, acceleration]).all() or min(maximum_rate, acceleration) <= 0:
            raise ValueError('Heading and positive yaw limits must be finite.')

    def step_velocity(self, velocity_world, now, *, epsilon=HEADING_EPSILON):
        horizontal = np.asarray(velocity_world)[:2]
        if not np.isfinite(horizontal).all():
            raise ValueError('Horizontal velocity must be finite.')
        target = np.arctan2(horizontal[1], horizontal[0]) if np.linalg.norm(horizontal) > epsilon else self.heading
        return self.step(target, now)

    def step(self, target, now, *, target_rate=0.):
        if not np.isfinite([target, target_rate, now]).all():
            raise ValueError('Heading target, angular rate and timestamp must be finite.')
        dt = 0. if self.time is None else float(now-self.time)
        if dt < 0:
            raise ValueError('Heading timestamps must increase.')
        self.time = float(now)
        if dt > 0:
            error = wrap_angle(target-self.heading)
            correction = np.sign(error)*min(np.sqrt(2*self.acceleration*abs(error)), abs(error)/dt)
            rate = np.clip(target_rate+correction, -self.maximum_rate, self.maximum_rate)
            previous = self.rate
            self.rate += float(np.clip(rate-self.rate, -self.acceleration*dt, self.acceleration*dt))
            self.heading = wrap_angle(self.heading+(previous+self.rate)*dt/2)
        return self.heading
