"""The timing, handoff and PVA law shared by Gazebo and the onboard PX4 publisher."""

import math

import numpy as np

from microfly.planner.heading import HeadingReference
from tools.primitive_control.reference import PiecewiseReference


def next_tick(stamp, anchor, period, tolerance=0.0):
    return anchor + (math.floor((stamp + tolerance - anchor) / period) + 1) * period


class ExposureSchedule:
    """Process native exposure stamps on independent visual and planning grids."""

    def __init__(self, first_plan, visual_period, plan_period, tolerance):
        self.visual_period, self.plan_period = visual_period, plan_period
        self.tolerance = tolerance
        self.next_plan = first_plan
        self.first_visual = self.first_plan = self.next_visual = None

    def observe(self, stamp):
        if self.next_visual is not None and stamp + self.tolerance < self.next_visual:
            return False, False
        if self.first_visual is None:
            self.first_visual = stamp
        self.next_visual = next_tick(
            stamp, self.first_visual, self.visual_period, self.tolerance
        )
        plan = stamp + self.tolerance >= self.next_plan
        if plan:
            if self.first_plan is None:
                self.first_plan = stamp
            self.next_plan = next_tick(
                stamp, self.first_plan, self.plan_period, self.tolerance
            )
        return True, plan


def reference_for_curve(curve, state):
    curve = getattr(curve, "execution_curves", curve)
    return PiecewiseReference(
        state,
        curve.coefficients.numpy(),
        float(curve.horizon_s),
        first_segment_duration_s=float(curve.piece_durations[0]),
    )


def select_reference(forecast, state):
    index, within_margin = forecast.preferred_indices()
    index = int(index.item())
    return index, reference_for_curve(forecast.select(index), state), None if within_margin is None else bool(within_margin)


def runup(elapsed, position, direction, speed, ramp):
    u = np.clip(elapsed / ramp, 0.0, 1.0)
    displacement = speed * (ramp * (u**3 - 0.5 * u**4) + max(0.0, elapsed - ramp))
    return (
        position + displacement * direction,
        speed * (3 * u**2 - 2 * u**3) * direction,
        speed * 6 * u * (1 - u) / ramp * direction,
    )


class RollingGuidance:
    def __init__(
        self, start, direction, speed, ramp, start_time, attitude, height, latency
    ):
        self.start = np.array(start, dtype=float)
        self.direction = np.array(direction, dtype=float)
        self.speed, self.ramp, self.start_time = speed, ramp, start_time
        self.height, self.latency = height, latency
        yaw = math.atan2(direction[1], direction[0])
        self.heading = HeadingReference(
            yaw,
            np.deg2rad(attitude["maximum_rate_deg_s"]),
            np.deg2rad(attitude["acceleration_deg_s2"]),
        )
        self.reference = None

    def can_switch(self, exposure, now):
        return now >= exposure + self.latency

    def activate(self, reference, now):
        if (
            not self.can_switch(reference.start.time_s, now)
            or now >= reference.start.time_s + reference.duration
        ):
            raise ValueError(
                "Handoff outside the usable interval of the exposure-anchored trajectory."
            )
        self.reference = (
            reference if self.height is None else reference.level_at(self.height)
        )
        return self.reference

    def sample(self, now):
        if self.reference is None:
            p, v, a = runup(
                now - self.start_time, self.start, self.direction, self.speed, self.ramp
            )
        else:
            p, v, a = self.reference.evaluate(now)
        yaw = self.heading.step_velocity(v, now)
        return p, v, a, yaw, self.heading.rate
