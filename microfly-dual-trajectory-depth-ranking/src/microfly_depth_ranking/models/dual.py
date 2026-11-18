"""Shared Epoch-77 feature/fusion architecture, independent free-endpoint heads."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.functional import softplus

from ..vision.layers import FeedForward
from .sequence import _FixedDurationDecoder
from ..trajectory.piecewise import PiecewiseQuintic


@dataclass(frozen=True)
class ScoredQuintic(PiecewiseQuintic):
    collision_scores: torch.Tensor

    def select(self, index):
        return type(self)(self.normalized_coefficients[index], self.horizon_s[index], self.collision_scores[index])

    def unflatten(self, dim, sizes):
        return type(self)(self.normalized_coefficients.unflatten(dim, sizes),
                          self.horizon_s.unflatten(dim, sizes), self.collision_scores.unflatten(dim, sizes))

    def lowest_risk(self):
        """Select one candidate per observation, retaining the complete PVA curve."""
        index = self.collision_scores.argmin(-1)
        coefficients = self.normalized_coefficients
        gather = index[..., None, None, None, None].expand(*index.shape, 1, *coefficients.shape[-3:])
        return PiecewiseQuintic(coefficients.gather(-4, gather).squeeze(-4),
                                self.horizon_s.gather(-1, index[..., None]).squeeze(-1)), index


class DualQuinticModel(_FixedDurationDecoder):
    def __init__(self, config, trajectory, dynamics, candidate_count, *, scoring=None):
        super().__init__(config, trajectory, dynamics)
        if candidate_count != 2:
            raise ValueError('This contract requires two free-endpoint candidates.')
        incoming = self.coefficient_head.gate_projection.in_features
        del self.coefficient_head
        self.candidate_count = candidate_count
        self.candidate_heads = nn.ModuleList([
            FeedForward(incoming, config.head_hidden_dim, 12) for _ in range(candidate_count)])
        for head in self.candidate_heads:
            nn.init.zeros_(head.output_projection.bias)
        self.scoring = scoring
        if scoring is not None:
            if scoring != 'detached_collision_risk_v1':
                raise ValueError('Unknown candidate scoring contract.')
            self.risk_head = FeedForward(incoming + self.candidate_heads[0].output_projection.out_features,
                                         config.head_hidden_dim, 1)

    def optimization_parameter_groups(self):
        groups = {'navigation': [], 'scoring': []}
        for name, parameter in self.named_parameters():
            if parameter.requires_grad:
                groups['scoring' if name.startswith('risk_head.') else 'navigation'].append(parameter)
        return [dict(name=name, params=parameters) for name, parameters in groups.items() if parameters]

    def _predict(self, temporal, velocity, acceleration, goal_relative, desired_speed, *, world_from_body):
        fused = self.condition_features(temporal, velocity, acceleration, goal_relative, desired_speed)
        raw = torch.stack([head(fused) for head in self.candidate_heads], dim=1)
        scores = None
        if self.scoring is not None:
            context = fused.detach()[:, None].expand(-1, self.candidate_count, -1)
            logits = self.risk_head(torch.cat((context, raw.detach()), -1)).squeeze(-1)
            scores = softplus(logits.to(dtype=torch.float64))
        # The decoder reserves index 9 for duration. The candidate head predicts spatial terms.
        raw = torch.cat((raw[..., :9], torch.zeros_like(raw[..., :1]), raw[..., 9:]), -1)
        goal_relative = goal_relative / goal_relative.norm(dim=-1, keepdim=True) * desired_speed * self.fixed_duration
        expand = lambda value: value[:, None].expand(-1, self.candidate_count, *value.shape[1:])
        prediction = self.decode_raw(raw, *map(expand, (velocity, acceleration, goal_relative, desired_speed)),
                                     world_from_body=expand(world_from_body))
        if scores is None:
            return prediction
        return ScoredQuintic(prediction.normalized_coefficients, prediction.horizon_s, scores)
