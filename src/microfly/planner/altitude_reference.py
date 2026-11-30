"""Gravity-aligned recovery anchors, expressed in the decoder's body frame."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class AltitudeReference:
    proportional_gain_s2: float
    derivative_gain_s: float
    acceleration_range_mps2: tuple[float, float]
    integration_period_s: float

    def __post_init__(self):
        values = (self.proportional_gain_s2, self.derivative_gain_s, self.integration_period_s)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Altitude gains and integration period must be finite and positive.')
        low, high = self.acceleration_range_mps2
        if not all(math.isfinite(v) for v in (low, high)) or not low < 0 < high:
            raise ValueError('Altitude acceleration limits must straddle zero.')

    @classmethod
    def from_config(cls, settings, dynamics, period_s):
        if set(settings) != {'reference_source', 'proportional_gain_s2', 'derivative_gain_s'}:
            raise ValueError('Unknown or missing altitude-reference settings.')
        if settings['reference_source'] != 'task_goal':
            raise ValueError('Reference height must come from the task goal.')
        return cls(settings['proportional_gain_s2'], settings['derivative_gain_s'],
                   tuple(dynamics['vertical_acceleration_range_mps2']), period_s)

    def relative_heights(self, height_error, vertical_speed, times):
        """Integrate saturated PD feedback; height remains relative to the current origin."""
        if height_error.shape != vertical_speed.shape or height_error.shape[-1:] != (1,):
            raise ValueError('World height error and vertical speed require matching [...,1] shapes.')
        height, velocity = torch.zeros_like(height_error), vertical_speed
        knots, previous = [], 0.
        for end in times:
            if not math.isfinite(end) or end <= previous:
                raise ValueError('Recovery anchor times must be positive and increasing.')
            steps = math.ceil((end-previous)/self.integration_period_s)
            dt = (end-previous)/steps
            for _ in range(steps):
                acceleration = (self.proportional_gain_s2*(height_error-height)
                                - self.derivative_gain_s*velocity).clamp(*self.acceleration_range_mps2)
                height = height+dt*velocity+0.5*dt*dt*acceleration
                velocity = velocity+dt*acceleration
            knots.append(height.squeeze(-1))
            previous = end
        return torch.stack(knots, -1)

    def body_baseline(self, goal_body, world_from_body, height_error, vertical_speed, times):
        """Keep the horizontal direction baseline; replace its WORLD vertical projection."""
        if world_from_body.shape != (*goal_body.shape[:-1], 3, 3):
            raise ValueError('A body-to-world rotation is required for every altitude-aware prediction.')
        up_body = world_from_body[..., 2, :]
        fractions = goal_body.new_tensor(times)/times[-1]
        baseline = goal_body[..., None, :]*fractions[:, None]
        baseline_z = (baseline*up_body[..., None, :]).sum(-1)
        reference_z = self.relative_heights(height_error, vertical_speed, times)
        return baseline+(reference_z-baseline_z)[..., None]*up_body[..., None, :]
