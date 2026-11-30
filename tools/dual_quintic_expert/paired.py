"""Fixed physical-time, masked one-to-one supervision for two expert futures."""
import math

import numpy as np
import torch

from microfly.primitive.loss import CollisionContext
from tools.base_online_finetune.geometry_objective import geometry_terms
from tools.expert_posttraining.dataset import ExpertWindows
from tools.expert_posttraining.objective import ExpertObjective
from .frames import align_visual_frame


def pv_fit_weights(time_s, settings):
    """Normalized per-sample weights for position and velocity on the physical time grid."""
    floor = settings.get('pv_time_weight_floor')
    half_life = settings.get('pv_time_half_life_s')
    if floor is None and half_life is None:
        return None
    if (floor is None or not 0 < floor <= 1 or half_life is None
            or not math.isfinite(half_life) or half_life <= 0):
        raise ValueError('P/V time weighting requires a floor in (0, 1] and a positive finite half-life in seconds.')
    weights = floor + (1 - floor) * torch.exp2(-time_s / half_life)
    return weights / weights.sum(-1, keepdim=True)


class PairedWindows(ExpertWindows):
    fixed_axis = False
    align_visual_frame = staticmethod(align_visual_frame)

    def read_labels(self, archive, record, local):
        if ('free_axis_path' in archive.keys()) != self.fixed_axis:
            raise ValueError('Use the training entry for this observation’s axis contract.')
        keys = ('frame', 'origin_world_m', 'world_from_body', 'goal_body_m', 'desired_speed_mps',
                'velocity_body_mps', 'acceleration_body_mps2', 'expert_mask', 'expert_pva',
                'direction_line_sampled_clearance_m')
        values = {key: archive[key][local] for key in keys}
        values['duration_s'] = np.full(len(local), record['horizon_s'])
        mask = values['expert_mask']
        if mask.shape[1] != 2 or not mask.any(-1).all():
            raise ValueError('Expected one or two valid expert labels per observation.')
        if not np.isfinite(values['expert_pva']).all():
            raise ValueError('Nonfinite expert PVA.')
        if not np.allclose(archive['expert_duration_s'][local][mask], record['horizon_s']):
            raise ValueError('All admitted labels must share the fixed physical horizon.')
        return values

    def input_conditions(self, indices, labels):
        return dict(velocity=labels['velocity_body_mps'], acceleration=labels['acceleration_body_mps2'],
                    goal_relative=labels['goal_body_m'], desired_speed=labels['desired_speed_mps'],
                    world_from_body=labels['world_from_body'])


class PairedObjective(ExpertObjective):
    supervise_scoring = True

    def both_heads_single(self, labels, valid):
        return torch.zeros_like(valid[:, 0])

    def score_geometry(self, prediction, contexts, geometry):
        return None, {}

    def score_loss(self, prediction, measured, feasible, cost, valid, labels, settings):
        scores = prediction.collision_scores
        target = measured['clearance_loss'].reshape_as(scores).detach()
        return target, (scores - target).square().mean(), scores.argmin(-1), {}

    def candidate_contexts(self, labels, duration):
        def tensor(value):
            return torch.as_tensor(value, dtype=duration.dtype, device=duration.device)

        return [CollisionContext(self.quality.field(self.data, scene), tensor(rotation), tensor(origin), self.quality.radius)
                for scene, rotation, origin in zip(labels['scene_id'], labels['world_from_body'],
                                                   labels['origin_world_m'], strict=True)
                for _ in range(duration.shape[1])]

    def __call__(self, prediction, labels, settings):
        if 'collision_weight' in settings or (self.supervise_scoring and 'score_weight' not in settings):
            raise ValueError('Paired supervision uses geometry for evaluation and requires a weight for an active scorer.')
        duration = prediction.horizon_s
        tensor = lambda v: torch.as_tensor(v, dtype=duration.dtype, device=duration.device)
        target = tensor(labels['expert_pva'])  # B, expert, derivative, time, xyz
        valid = torch.as_tensor(labels['expert_mask'], device=duration.device, dtype=torch.bool)
        batch, modes = duration.shape
        horizon = tensor(labels['duration_s']).reshape(batch)
        if modes != 2 or not torch.allclose(duration, horizon[:, None].expand_as(duration)):
            raise ValueError('Prediction and expert must share the fixed two-candidate time grid.')
        desired = tensor(labels['desired_speed_mps']).reshape(batch)
        sampled = prediction.sample_uniform(target.shape[-2])
        scales = (desired*horizon, desired, desired/horizon)
        fractions = torch.linspace(0, 1, target.shape[-2], dtype=duration.dtype, device=duration.device)
        fit_weights = pv_fit_weights(horizon[:, None, None, None] * fractions, settings)
        time_weights = torch.ones_like(fractions)
        time_weights[[0, -1]] = .5
        time_weights /= time_weights.sum()
        terms, full_terms, physical, errors = {}, {}, {}, {}
        for d, name in enumerate(('position', 'velocity', 'acceleration')):
            error = getattr(sampled, name)[:, :, None]-target[:, None, :, d]
            errors[name] = error
            normalized_mse = (error/scales[d][:, None, None, None, None]).square().mean(-1)
            full_terms[name] = (normalized_mse * time_weights).sum(-1)
            terms[name] = ((normalized_mse * fit_weights).sum(-1)
                           if fit_weights is not None and name in ('position', 'velocity') else full_terms[name])
            physical[name] = (error.square().sum(-1)*time_weights).sum(-1)
        # Assign expert branches by the entire trajectory before applying any near-term fitting preference.
        cost = sum(settings[name+'_weight']*value for name, value in full_terms.items()).detach()
        rows = torch.arange(batch, device=duration.device)
        both = valid.all(-1)
        reverse = cost[:, 0, 1]+cost[:, 1, 0] < cost[:, 0, 0]+cost[:, 1, 1]
        assignment = torch.zeros_like(cost)
        assignment[rows[both], 0, reverse[both].long()] = .5
        assignment[rows[both], 1, (~reverse[both]).long()] = .5
        shared = self.both_heads_single(labels, valid)
        single = ~both & ~shared
        expert = valid.long().argmax(-1)
        winner = cost.masked_fill(~valid[:, None], torch.inf).flatten(1).argmin(-1)//modes
        assignment[rows[single], winner[single], expert[single]] = 1.
        assignment[rows[shared], :, expert[shared]] = 1. / modes
        reduce = lambda value: (value*assignment).sum((1, 2))
        weighted = {name: settings[name+'_weight']*reduce(value).mean() for name, value in terms.items()}
        contexts = self.candidate_contexts(labels, duration)
        geometry = dict(self.geometry_settings, collision_weight=0., dynamics_weight=settings['dynamics_weight'])
        clearance_bounds, segment_measurements = self.score_geometry(prediction, contexts, geometry)
        geometric, measured = geometry_terms(prediction.normalized_coefficients.flatten(0, 1),
            prediction.piece_durations.flatten(0, 1), contexts, desired.repeat_interleave(modes),
            geometry, self.quality.envelope.dynamics, [self.quality.profile]*(batch*modes), self.quality.envelope,
            reference_displacement=tensor(labels['goal_body_m']).repeat_interleave(modes, 0), collision_grad=False,
            clearance_bounds=clearance_bounds)
        measured.update(segment_measurements)
        # Geometry is a detached label for the risk head, never a trajectory objective.
        safe = measured['minimum_clearance_m'].reshape(batch, modes) >= geometry['safety_margin_m']
        dynamic = measured['dynamics_valid'].reshape(batch, modes)
        feasible = safe & dynamic
        risk_target, chosen, score_metrics = None, None, {}
        if self.supervise_scoring:
            risk_target, score_loss, chosen, score_metrics = self.score_loss(
                prediction, measured, feasible, cost, valid, labels, settings)
            weighted['scoring'] = settings['score_weight']*score_loss
        weighted['dynamics'] = geometric['dynamics'].mean()
        self.weighted_terms = weighted
        loss = sum(weighted.values())
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite paired supervision loss.')
        with torch.no_grad():
            head_weight = assignment.sum(-1)
            metrics = dict(loss=float(loss), **{'weighted_'+k: float(v) for k, v in weighted.items()},
                clearance_safe_fraction=float(safe.double().mean()), dynamics_valid_fraction=float(dynamic.double().mean()),
                jointly_feasible_fraction=float(feasible.double().mean()), safe_set_coverage=float(feasible.any(-1).double().mean()),
                matched_feasible_fraction=float((feasible*head_weight).sum(-1).mean()),
                two_expert_fraction=float(both.double().mean()),
                candidate_separation_m=float((sampled.position[:, 0]-sampled.position[:, 1]).norm(dim=-1).mean()),
                collision_risk=float(measured['clearance_loss'].mean()), dynamics_cost=float(measured['dynamics_loss'].mean()))
            if chosen is not None:
                metrics.update(selected_safe_fraction=float(safe[rows, chosen].double().mean()),
                               selected_feasible_fraction=float(feasible[rows, chosen].double().mean()))
            if risk_target is not None:
                scores = prediction.collision_scores
                selected_risk = risk_target[rows, chosen]
                metrics.update(score_rmse=float((scores-risk_target).square().mean().sqrt()),
                    score_prediction_mean=float(scores.mean()), score_prediction_min=float(scores.min()),
                    score_prediction_max=float(scores.max()),
                    score_tie_fraction=float((scores[:, 0] == scores[:, 1]).double().mean()),
                    selected_collision_risk=float(selected_risk.mean()),
                    score_selection_regret=float((selected_risk-risk_target.min(-1).values).mean()))
            metrics.update(score_metrics)
            # Same physical prefix for both heads and every expert; diagnostic only.
            prefix = duration[..., None] * fractions <= tensor(settings['execution_prefix_s'])
            for name in terms:
                metrics[name+'_normalized_mse'] = float(reduce(terms[name]).mean())
                metrics[name+'_matched_rmse'] = float(reduce(physical[name]).mean().sqrt())
                per_pair = (errors[name].square().sum(-1)*prefix[:, :, None]).sum(-1)/prefix.sum(-1)[:, :, None]
                metrics[name+'_prefix_rmse'] = float(reduce(per_pair).mean().sqrt())
            for mode in range(modes):
                metrics[f'head_{mode}_assignment_fraction'] = float(head_weight[:, mode].mean())
        return loss, metrics
