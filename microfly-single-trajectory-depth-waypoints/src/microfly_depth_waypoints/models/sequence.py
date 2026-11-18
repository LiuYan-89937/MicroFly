"""Single-trajectory model with a specified local endpoint."""
import math

import torch
from torch import nn

from ..trajectory.piecewise import PiecewiseQuintic, two_piece_minimum_jerk
from .base import GoalPrimitiveModel


class SingleTrajectoryModel(GoalPrimitiveModel):
    def __init__(self, config, trajectory, dynamics):
        super().__init__(config)
        lower, upper = trajectory['duration_range_s']
        initial = trajectory['initial_duration_s']
        if not 0 < lower < initial < upper:
            raise ValueError('Initial duration must lie inside positive duration bounds.')
        self.register_buffer('duration_bounds', torch.tensor([lower, upper], dtype=torch.float32))
        self.register_buffer('motion_limits', torch.tensor([dynamics['speed_limit_mps'],
            dynamics['horizontal_acceleration_limit_mps2'], *dynamics['vertical_acceleration_range_mps2']], dtype=torch.float32))
        layer = self.coefficient_head.output_projection
        self.coefficient_head.output_projection = nn.Linear(layer.in_features, 10)
        nn.init.zeros_(self.coefficient_head.output_projection.weight)
        nn.init.zeros_(self.coefficient_head.output_projection.bias)
        with torch.no_grad():
            self.coefficient_head.output_projection.bias[9] = math.log((initial-lower)/(upper-initial))

    def _predict(self, temporal, velocity, acceleration, goal_relative, desired_speed, *, world_from_body, previous_trajectory=None):
        fused = self.condition_features(temporal, velocity, acceleration, goal_relative, desired_speed)
        if previous_trajectory is not None:
            if not hasattr(self, 'preference_encoder'):
                raise ValueError('A trajectory-preference encoder has not been configured.')
            fused = fused + self.preference_encoder(previous_trajectory.to(fused))
        return self.decode_raw(self.coefficient_head(fused), velocity, acceleration, goal_relative,
                               desired_speed, world_from_body=world_from_body)

    def decode_raw(self, raw, velocity, acceleration, goal_relative, desired_speed, *, world_from_body):
        """Shared boundary decoder, independent of the number of learned candidates."""
        raw, velocity, acceleration, goal, desired, rotation = (
            value.to(dtype=torch.float64) for value in
            (raw, velocity, acceleration, goal_relative, desired_speed, world_from_body)
        )
        if not all(torch.isfinite(value).all() for value in (raw, velocity, acceleration, goal, desired, rotation)):
            raise FloatingPointError('Nonfinite input to the trajectory decoder.')
        bounds = self.duration_bounds.cpu().double()
        duration = bounds[0] + (bounds[1] - bounds[0]) * raw[..., 9].sigmoid()
        vmax, amax, azmin, azmax = self.motion_limits.cpu().double().unbind()
        if bool((desired >= vmax).any()) or bool((desired <= 0).any()):
            raise ValueError('Desired speed must lie inside the configured speed envelope.')
        norm = goal.norm(dim=-1, keepdim=True)
        if bool((norm <= 0).any()):
            raise ValueError('A local task must have a nonzero displacement.')
        reference = desired*goal/norm
        zv = reference/(vmax.square()-reference.square().sum(-1, keepdim=True)).sqrt()+raw[..., 3:6]
        terminal_velocity = vmax*zv/(1+zv.square().sum(-1, keepdim=True)).sqrt()
        az = torch.einsum('...ij,...j->...i', rotation, raw[..., 6:9])
        horizontal = amax*az[..., :2]/(1+az[..., :2].square().sum(-1, keepdim=True)).sqrt()
        vertical = (azmin+azmax)/2+(azmax-azmin)/2*az[..., 2:3].tanh()
        terminal_acceleration = torch.einsum('...ji,...j->...i', rotation, torch.cat((horizontal, vertical), -1))
        endpoint = goal
        start = torch.stack((torch.zeros_like(velocity), velocity, acceleration), -2)
        midpoint = goal / 2 + raw[..., :3]
        coefficients = two_piece_minimum_jerk(*start.unbind(-2),
            midpoint, endpoint, terminal_velocity, terminal_acceleration, duration)
        if not bool(torch.isfinite(coefficients).all()):
            raise FloatingPointError('Nonfinite two-piece trajectory.')
        return PiecewiseQuintic(coefficients, duration)

    def forward_sequence(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, world_from_body, elapsed_s, state=None):
        prefix = depth_m.shape[:2]
        if state is None:
            state = self.initial_visual_state(depth_m.shape[0], depth_m.device)
        temporal, state = self.flyvis.forward_sequence(depth_m, state, elapsed_s)
        prediction = self._predict(temporal, *(x.flatten(0, 1) for x in
            (velocity, acceleration, goal_relative, desired_speed)), world_from_body=world_from_body.flatten(0, 1))
        return prediction.unflatten(0, prefix), state

    def predict_encoded(self, visual_tokens, **conditions):
        """Predict from one observation's tokens without advancing visual state."""
        return self._predict(visual_tokens, **conditions)

    def step(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, world_from_body, elapsed_s, state=None, previous_trajectory=None):
        if state is None:
            state = self.initial_visual_state(depth_m.shape[0], depth_m.device)
        temporal, state = self.flyvis(depth_m, state, elapsed_s)
        return self._predict(temporal, velocity, acceleration, goal_relative, desired_speed,
                             world_from_body=world_from_body, previous_trajectory=previous_trajectory), state
