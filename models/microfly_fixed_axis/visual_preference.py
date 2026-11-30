"""Rank two complete execution paths with the same visual memory and shared scorer."""
from dataclasses import dataclass

import torch
from torch import nn

from microfly.planner.piecewise import PiecewiseQuintic, two_piece_minimum_jerk
from microfly.layers import FeedForward
from .direct import ExecutedBoundaryModel, ExecutionPrediction, level_coefficients
from .observed_depth import exposure_depth_scales


def relative_paths(positions, scene_depth_m):
    """A common scale preserves both candidates' reach relative to the visible scene."""
    if scene_depth_m.shape != (len(positions), 1):
        raise ValueError('Supply one observed depth scale per exposure.')
    depth = scene_depth_m.to(positions)
    if not (torch.isfinite(depth) & (depth >= 0)).all():
        raise ValueError('Observed depth scales must be finite and nonnegative.')
    reach = positions.norm(dim=-1).amax(dim=(1, 2))
    scale = reach + depth[:, 0]
    divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
    return positions / divisor[:, None, None, None]


class VisualPreferenceHead(nn.Module):
    def __init__(self, config, samples):
        super().__init__()
        width = config.visual_dim
        self.path_query = FeedForward(samples * 3, config.head_hidden_dim, width)
        self.memory_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, config.attention_heads, batch_first=True)
        # A common logit offset cancels exactly in every pairwise comparison.
        self.preference = nn.Sequential(nn.Linear(width * 2, config.head_hidden_dim), nn.SiLU(),
                                        nn.Linear(config.head_hidden_dim, 1, bias=False))

    def forward(self, visual_features, paths):
        queries = self.path_query(paths.detach().to(visual_features).flatten(-2))
        memory = self.memory_norm(visual_features.detach())
        attended, _ = self.attention(queries, memory, memory, need_weights=False)
        return self.preference(torch.cat((queries, attended), dim=-1)).squeeze(-1)


@dataclass(frozen=True)
class VisualPreferencePrediction(ExecutionPrediction):
    preference_logits: torch.Tensor

    def preferred_indices(self):
        # A comparison between available paths gives no absolute safety certificate.
        return self.preference_logits.argmax(-1), None

    def select(self, index):
        return type(self)(self.normalized_coefficients[index], self.horizon_s[index],
                          self.execution_coefficients[index], self.preference_logits[index])

    def unflatten(self, dim, sizes):
        return type(self)(*(x.unflatten(dim, sizes) for x in (self.normalized_coefficients, self.horizon_s,
                                                              self.execution_coefficients, self.preference_logits)))


class VisualPreferenceModel(ExecutedBoundaryModel):
    schema = 'flyvis_fixed_axis_dual_trajectory_v4'
    scoring_contract = 'detached_full_view_pairwise_preference_v1'
    selection_policy = 'maximum_relative_preference'

    def __init__(self, config, trajectory, dynamics, candidate_count, *, scoring):
        if trajectory['representation'] != self.representation or scoring != self.scoring_contract:
            raise ValueError('Expected direct boundaries and full-view pairwise preference.')
        super().__init__(config, trajectory, dynamics, candidate_count)
        self.scoring = scoring
        self.samples = trajectory['visual_preference']['path_samples']
        # The common grid must include both endpoints and the two-piece junction.
        if type(self.samples) is not int or self.samples < 3 or self.samples % 2 == 0:
            raise ValueError('Use an odd number of path samples including both endpoints and the middle knot.')
        self.risk_head = VisualPreferenceHead(config, self.samples)
        self.training_stage = 'joint'

    def set_training_stage(self, stage):
        """Select trainable parameters on a fresh model, before building its optimizer."""
        if self.training_stage != 'joint' or stage not in ('trajectory', 'scoring'):
            raise ValueError('A fresh visual preference model may enter one isolated training stage.')
        self.training_stage = stage
        if stage == 'trajectory':
            self.risk_head.requires_grad_(False)
        else:
            self.requires_grad_(False)
            self.risk_head.requires_grad_(True)
        return self

    def train(self, mode=True):
        if self.training_stage == 'scoring':
            # Keep frozen features and the candidate generator in inference mode across updates.
            super().train(False)
            self.risk_head.train(mode)
            return self
        return super().train(mode)

    def decode_candidates(self, raw, evidence, velocity_body_mps, acceleration_body_mps2, direction_body,
                          desired_speed_mps, *, world_from_body, scene_depth_m=None, height_offset_m=None,
                          solve_boundaries=two_piece_minimum_jerk):
        curves = self.decode_curves(raw, velocity_body_mps, acceleration_body_mps2, desired_speed_mps,
                                    world_from_body=world_from_body, solve_boundaries=solve_boundaries)
        with torch.no_grad():
            execution = level_coefficients(curves.normalized_coefficients.detach(), world_from_body, height_offset_m)
            if self.training_stage == 'trajectory':
                return ExecutionPrediction(curves.normalized_coefficients, curves.horizon_s, execution)
            if scene_depth_m is None:
                raise ValueError('Preference scoring requires the current exposure depth scale.')
            sites = PiecewiseQuintic(execution, curves.horizon_s).sample_positions_uniform(self.samples)
            paths = relative_paths(sites, scene_depth_m)
        tokens, _ = evidence
        logits = self.risk_head(tokens.features, paths).cpu().double()
        return VisualPreferencePrediction(curves.normalized_coefficients, curves.horizon_s, execution, logits)

    def step(self, depth_m, *conditions, **options):
        return super().step(depth_m, *conditions, scene_depth_m=exposure_depth_scales(depth_m), **options)

    def forward_sequence(self, depth_m, *conditions, **options):
        return super().forward_sequence(depth_m, *conditions, scene_depth_m=exposure_depth_scales(depth_m), **options)
