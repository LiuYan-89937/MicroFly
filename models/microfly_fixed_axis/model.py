"""One guidance direction per observation, with signed offset in the direction token."""

from math import isfinite

import torch
from torch import nn

from microfly.layers import FeedForward
from microfly_flyvis.fusion import AXES, VisualConditionFusion


class FixedAxisDualTrajectoryModel(VisualConditionFusion):
    def __init__(self, config, trajectory, dynamics, candidate_count):
        if config.goal_mode != 'task_direction' or config.condition_scaling != 'none':
            raise ValueError('Fixed-axis input uses a body unit direction and raw conditions.')
        super().__init__(config, coefficient_dim=3 * AXES)
        self.fixed_duration = float(trajectory['fixed_duration_s'])
        lower, upper = trajectory['duration_range_s']
        if not isfinite(self.fixed_duration) or self.fixed_duration <= 0 or not 0 < lower < trajectory['initial_duration_s'] < upper:
            raise ValueError('The trajectory profile must specify valid positive durations.')
        if candidate_count != 2:
            raise ValueError('The fixed-axis model requires two candidates.')
        self.register_buffer('duration_bounds', torch.tensor([lower, upper], dtype=torch.float32))
        self.register_buffer('motion_limits', torch.tensor([
            dynamics['speed_limit_mps'], dynamics['horizontal_acceleration_limit_mps2'],
            *dynamics['vertical_acceleration_range_mps2']], dtype=torch.float32))

        width = self.coefficient_head.gate_projection.in_features
        # Reproduce the original seeded initialization before allocating the two heads.
        # That initializer drew one boundary projection (12 components plus a duration).
        components = 4 * AXES  # midpoint, terminal velocity, terminal acceleration, endpoint
        nn.Linear(self.coefficient_head.output_projection.in_features, components + 1)
        del self.coefficient_head
        self.candidate_count = candidate_count
        self.candidate_heads = nn.ModuleList(
            FeedForward(width, config.head_hidden_dim, components) for _ in range(candidate_count))
        for head in self.candidate_heads:
            nn.init.zeros_(head.output_projection.bias)
        self.cross_track_projection = nn.Linear(1, config.visual_dim, bias=False)
        self.fit_condition_statistics({})
        self.flyvis.requires_grad_(False)
        self.flyvis.readout.encoder.requires_grad_(True)

    def predict_encoded(self, visual_tokens, **conditions):
        return self._predict(visual_tokens, **conditions)

    def optimization_parameter_groups(self):
        groups = {'navigation': [], 'scoring': []}
        for name, parameter in self.named_parameters():
            if parameter.requires_grad:
                groups['scoring' if name.startswith('risk_head.') else 'navigation'].append(parameter)
        return [dict(name=name, params=params) for name, params in groups.items() if params]

    def condition_features(self, temporal, velocity_body_mps, acceleration_body_mps2, direction_body,
                           cross_track_m, desired_speed_mps):
        """Add the scalar projection before direction-token attention and residual fusion."""
        visual = temporal.features + self.token_types.weight[0]
        batch = visual.shape[0]
        physical = (velocity_body_mps, acceleration_body_mps2, direction_body, desired_speed_mps)
        widths = tuple(width for _, width in self.CONDITION_DIMENSIONS)
        if cross_track_m.shape != (batch, 1) or any(value.shape != (batch, width) for value, width in
                                                   zip(physical, widths, strict=True)):
            raise ValueError('Each visual observation requires one body direction and one signed offset.')
        conditions = (torch.cat(physical, dim=-1).to(visual) - self.condition_mean) / self.condition_scale
        encoded = []
        for index, ((name, _), values) in enumerate(zip(self.CONDITION_DIMENSIONS,
                                                       conditions.split(widths, dim=-1), strict=True), 1):
            token = self.condition_encoders[name](values) + self.token_types.weight[index]
            if name == 'goal_relative':
                token = token + self.cross_track_projection(cross_track_m.to(visual))
            encoded.append(token)
        tokens = torch.stack(encoded, dim=-2)
        attended, _ = self.condition_attention(self.condition_query_norm(tokens), self.visual_memory_norm(visual),
                                               visual, need_weights=False)
        tokens = tokens + attended
        tokens = tokens + self.condition_feedforward(self.condition_feedforward_norm(tokens))
        return torch.cat((tokens.flatten(-2), conditions), dim=-1)

    def forward_sequence(self, depth_m, velocity_body_mps, acceleration_body_mps2, direction_body, cross_track_m,
                         desired_speed_mps, *, world_from_body, elapsed_s, state=None, **execution):
        batch, length = depth_m.shape[:2]
        conditions = (velocity_body_mps, acceleration_body_mps2, direction_body, cross_track_m, desired_speed_mps,
                      world_from_body)
        if any(value.shape[:2] != (batch, length) for value in conditions):
            raise ValueError('Fixed-axis sequence conditions must align with the depth frames.')
        temporal, state = self.flyvis.forward_sequence(depth_m, state, elapsed_s)
        *physical, rotation = (value.flatten(0, 1) for value in conditions)
        prediction = self._predict(temporal, *physical, world_from_body=rotation,
                                   **{key: value.flatten(0, 1) for key, value in execution.items()})
        return prediction.unflatten(0, (batch, length)), state

    def step(self, depth_m, velocity_body_mps, acceleration_body_mps2, direction_body, cross_track_m,
             desired_speed_mps, *, world_from_body, elapsed_s, state=None, **execution):
        temporal, state = self.flyvis(depth_m, state, elapsed_s)
        prediction = self._predict(temporal, velocity_body_mps, acceleration_body_mps2, direction_body,
                                   cross_track_m, desired_speed_mps, world_from_body=world_from_body, **execution)
        return prediction, state
