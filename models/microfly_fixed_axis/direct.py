"""Fixed-axis trajectories with independently predicted body-frame boundaries."""
from dataclasses import dataclass

import torch

from microfly.planner.piecewise import PiecewiseQuintic, two_piece_minimum_jerk
from .model import FixedAxisDualTrajectoryModel


def level_coefficients(coefficients, world_from_body, height_offset_m):
    """Express a world-level curve in the same body frame as its depth exposure."""
    if height_offset_m is None:
        return coefficients
    if height_offset_m.numel() != len(coefficients):
        raise ValueError('A level command requires one target-minus-exposure height per observation.')
    up = world_from_body.to(coefficients)[:, 2, :][:, None, None, None, :]
    horizontal = coefficients - (coefficients * up).sum(-1, keepdim=True) * up
    offset = height_offset_m.to(coefficients).reshape(-1, 1, 1, 1, 1) * up
    return torch.cat((horizontal[..., :1, :] + offset, horizontal[..., 1:, :]), dim=-2)


@dataclass(frozen=True)
class ExecutionPrediction(PiecewiseQuintic):
    execution_coefficients: torch.Tensor

    @property
    def execution_curves(self):
        return PiecewiseQuintic(self.execution_coefficients, self.horizon_s)

    def preferred(self):
        index, admitted = self.preferred_indices()
        c = self.execution_coefficients
        gather = index[..., None, None, None, None].expand(*index.shape, 1, *c.shape[-3:])
        curve = PiecewiseQuintic(c.gather(-4, gather).squeeze(-4),
                                 self.horizon_s.gather(-1, index[..., None]).squeeze(-1))
        return curve, index, admitted

    def lowest_risk(self):
        curve, index, _ = self.preferred()
        return curve, index


class DirectBoundaryModel(FixedAxisDualTrajectoryModel):
    representation = 'two_quintic_direct_body_boundaries_v1'

    def forward_cached(self, features, coverage, **conditions):
        tokens = self.flyvis.readout.project_features(features, coverage)
        return self.predict_encoded(tokens, **conditions)

    def decode_curves(self, raw, velocity_body_mps, acceleration_body_mps2, desired_speed_mps,
                      *, world_from_body, solve_boundaries=two_piece_minimum_jerk):
        # The axis conditions the network. Changing it cannot rotate a given set of boundaries.
        values = (raw, velocity_body_mps, acceleration_body_mps2, desired_speed_mps, world_from_body)
        raw, velocity, acceleration, speed, rotation = (value.cpu().double() for value in values)
        if not all(torch.isfinite(value).all() for value in (raw, velocity, acceleration, speed, rotation)):
            raise FloatingPointError('Nonfinite fixed-axis trajectory input.')
        vmax, amax, azmin, azmax = self.motion_limits.cpu().double().unbind()
        if ((speed <= 0) | (speed >= vmax)).any():
            raise ValueError('Desired speed must be inside the vehicle speed envelope.')

        middle, terminal_v, terminal_a, end = raw.split(3, dim=-1)
        duration = torch.full_like(raw[..., 0], self.fixed_duration)
        distance = speed[:, None, :] * duration[..., None]
        terminal_v = terminal_v * speed[:, None, :]
        terminal_v = terminal_v / (1 + (terminal_v / vmax).square().sum(-1, keepdim=True)).sqrt()
        world_a = torch.einsum('bij,bkj->bki', rotation, terminal_a)
        xy = world_a[..., :2]
        xy = amax * xy / (1 + xy.square().sum(-1, keepdim=True)).sqrt()
        z = (azmin + azmax) / 2 + (azmax - azmin) / 2 * world_a[..., 2:].tanh()
        terminal_a = torch.einsum('bij,bki->bkj', rotation, torch.cat((xy, z), -1))

        start_v = velocity[:, None, :].expand_as(end)
        start_a = acceleration[:, None, :].expand_as(end)
        coefficients = solve_boundaries(torch.zeros_like(start_v), start_v, start_a,
            distance * middle, distance * end, terminal_v, terminal_a, duration)
        if not torch.isfinite(coefficients).all():
            raise FloatingPointError('Nonfinite fixed-axis trajectory coefficients.')
        return PiecewiseQuintic(coefficients, duration)


class ExecutedBoundaryModel(DirectBoundaryModel):
    """Score decoded candidate references from the same exposure that generated them."""

    def predict_parameters(self, temporal, velocity_body_mps, acceleration_body_mps2, direction_body,
                           cross_track_m, desired_speed_mps):
        fused = self.condition_features(temporal, velocity_body_mps, acceleration_body_mps2, direction_body,
                                        cross_track_m, desired_speed_mps)
        raw = torch.stack([head(fused) for head in self.candidate_heads], dim=1)
        return raw, (temporal, fused)

    def _predict(self, temporal, velocity_body_mps, acceleration_body_mps2, direction_body, cross_track_m,
                 desired_speed_mps, *, world_from_body, **execution):
        raw, evidence = self.predict_parameters(temporal, velocity_body_mps, acceleration_body_mps2, direction_body,
                                               cross_track_m, desired_speed_mps)
        return self.decode_candidates(raw, evidence, velocity_body_mps, acceleration_body_mps2, direction_body,
                                      desired_speed_mps, world_from_body=world_from_body, **execution)
