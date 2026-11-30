"""Shared Epoch-77 feature/fusion architecture, independent free-endpoint heads."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.functional import softplus

from microfly.artifacts import save_json
from microfly.layers import FeedForward
from tools.base_online_finetune.boundary import cpu_double
from tools.base_online_finetune.sequence_model import SequencePrimitiveModel
from tools.teacher_training.config import configure_training_model
from microfly.planner.piecewise import PiecewiseQuintic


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


class DualQuinticModel(SequencePrimitiveModel):
    def __init__(self, config, trajectory, dynamics, candidate_count, *, scoring=None):
        super().__init__(config, trajectory, dynamics)
        if candidate_count != 2 or not self.free_endpoint:
            raise ValueError('This contract requires two free-endpoint candidates.')
        incoming = self.coefficient_head.gate_projection.in_features
        del self.coefficient_head
        self.candidate_count = candidate_count
        self.candidate_heads = nn.ModuleList([
            FeedForward(incoming, config.head_hidden_dim, 12 if self.fixed_window else 13) for _ in range(candidate_count)])
        lower, upper = trajectory['duration_range_s']
        initial = trajectory['initial_duration_s']
        for head in self.candidate_heads:
            # Independent standard Linear initialization breaks exact WTA ties;
            # no manually prescribed left/right trajectory offsets.
            nn.init.zeros_(head.output_projection.bias)
            if not self.fixed_window:
                with torch.no_grad():
                    head.output_projection.bias[9] = math.log((initial-lower)/(upper-initial))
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

    def _predict(self, temporal, velocity, acceleration, goal_relative, desired_speed, *, world_from_body,
                 previous_trajectory=None, reference_pva=None):
        if previous_trajectory is not None or reference_pva is not None:
            raise ValueError('Expert base model uses actual initial PVA and empty trajectory history.')
        self.forward_diagnostics = {}
        fused = self.condition_features(temporal, velocity, acceleration, goal_relative, desired_speed)
        raw = torch.stack([head(fused) for head in self.candidate_heads], dim=1)
        scores = None
        if self.scoring is not None:
            context = fused.detach()[:, None].expand(-1, self.candidate_count, -1)
            logits = self.risk_head(torch.cat((context, raw.detach()), -1)).squeeze(-1)
            # Score activation shares the trajectory decoder's differentiable CPU boundary.
            scores = softplus(cpu_double(logits, self.forward_diagnostics, 'score_logits'))
        if self.fixed_window:
            # The shared decoder's time slot is constant, with no learned parameter.
            raw = torch.cat((raw[..., :9], torch.zeros_like(raw[..., :1]), raw[..., 9:]), -1)
            goal_relative = goal_relative / goal_relative.norm(dim=-1, keepdim=True) * desired_speed * self.fixed_duration
        expand = lambda value: value[:, None].expand(-1, self.candidate_count, *value.shape[1:])
        prediction = self.decode_raw(raw, *map(expand, (velocity, acceleration, goal_relative, desired_speed)),
                                     world_from_body=expand(world_from_body))
        if scores is None:
            return prediction
        return ScoredQuintic(prediction.normalized_coefficients, prediction.horizon_s, scores)


def factory_builder(saved, output, settings, *, model_type=DualQuinticModel,
                    initialization='frozen_flyvis_fresh_dual_navigation', prepare_model=None):
    def factory(config, trajectory, dynamics, device):
        model = configure_training_model(model_type(config, trajectory, dynamics,
            settings['model']['candidate_count'], scoring=settings['model'].get('scoring')), device)
        # The feature cache was generated with this exact frozen circuit.
        # Verify equality without loading any navigation or readout weights.
        for name, value in model.state_dict().items():
            if name.startswith('flyvis.circuit.') and not torch.equal(value.cpu(), saved['model'][name]):
                raise ValueError(f'Frozen cache circuit differs: {name}')
        inheritance = dict(initialization=initialization,
            pretrained_navigation_loaded=False, optimizer_initialization='fresh_adamw',
            candidate_count=model.candidate_count, scoring=model.scoring)
        if prepare_model is not None:
            inheritance.update(prepare_model(model, saved, settings, trajectory, dynamics))
        save_json(output/'inheritance.json', inheritance)
        return model
    return factory
