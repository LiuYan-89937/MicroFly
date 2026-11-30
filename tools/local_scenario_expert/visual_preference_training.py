"""Supervise relative path choices; geometry stays on the label side of the interface."""
import torch
from torch.nn import functional as F

from .fixed_axis_training import FixedAxisObjective
from .observation_depth import scene_depth_scales
from .trajectory_clearance import ProjectedTrajectoryWindows, segment_bounds


class VisualPreferenceWindows(ProjectedTrajectoryWindows):
    def __init__(self, collection, rows, split):
        super().__init__(collection, rows, split)
        scales = scene_depth_scales(collection.output, collection.manifest['sequences'], torch.get_num_threads())
        self.values['scene_depth_m'] = scales[self.route_indices, None]

    def input_conditions(self, indices, labels):
        return dict(super().input_conditions(indices, labels), scene_depth_m=labels['scene_depth_m'])


def relative_preference_loss(logits, lower, upper, free_axis):
    """Only a proven order gets a directional label. Clear straight-path alternatives can tie."""
    better = lower > upper.flip(-1)
    hit, clear = upper <= 0, lower > 0
    mixed = (hit & clear.flip(-1)).any(-1)
    equivalent = free_axis.reshape(-1).bool() & clear.all(-1)
    ordered = better.any(-1) & ~equivalent
    target_a = torch.where(equivalent, 0.5, better[:, 0].to(logits))
    row_loss = F.binary_cross_entropy_with_logits(logits[:, 0] - logits[:, 1], target_a, reduction='none')
    # Keep the collision-versus-passage examples audible even in mostly easy batches.
    groups = torch.stack((mixed, (ordered | equivalent) & ~mixed))
    counts = groups.sum(-1)
    means = (groups * row_loss).sum(-1) / counts.clamp_min(1)
    loss = means.sum() / (counts > 0).sum().clamp_min(1)
    chosen = logits.argmax(-1, keepdim=True)
    with torch.no_grad():
        metrics = dict(preference_ordered_fraction=float(ordered.double().mean()),
            preferred_correct_and_ordered_fraction=float((ordered & better.gather(1, chosen)[:, 0]).double().mean()),
            mixed_contact_pair_fraction=float(mixed.double().mean()),
            wrong_choice_and_mixed_fraction=float((mixed & hit.gather(1, chosen)[:, 0]).double().mean()),
            free_equivalent_pair_fraction=float(equivalent.double().mean()),
            indeterminate_pair_fraction=float((~ordered & ~equivalent).double().mean()),
            preference_pair_loss=float(loss.detach()))
    return loss, chosen[:, 0], metrics


class VisualPreferenceObjective(FixedAxisObjective):
    identity_fields = {'supervision': 'fixed_axis_full_horizon_pva_and_ordinal_pair_preference_v1'}

    def score_geometry(self, prediction, contexts, geometry):
        execution = prediction.execution_coefficients
        fine, lower, upper = segment_bounds(execution, contexts, execution.shape[-3], geometry['interval_count'])
        return fine, dict(pair_lower_m=lower.amin(-1), pair_upper_m=upper.amin(-1))

    def preference_loss(self, prediction, measured, labels):
        logits = prediction.preference_logits
        free_axis = torch.as_tensor(labels['free_axis_path'], device=logits.device)
        return relative_preference_loss(logits, measured['pair_lower_m'], measured['pair_upper_m'], free_axis)

    def score_loss(self, prediction, measured, feasible, cost, valid, labels, settings):
        loss, chosen, metrics = self.preference_loss(prediction, measured, labels)
        return None, loss, chosen, metrics


class VisualTrajectoryObjective(VisualPreferenceObjective):
    supervise_scoring = False
    identity_fields = {'supervision': 'fixed_axis_full_horizon_pva_and_dynamics_v1'}


class VisualScoringObjective(VisualPreferenceObjective):
    identity_fields = {'supervision': 'fixed_axis_frozen_candidates_ordinal_pair_preference_v1'}

    def __call__(self, prediction, labels, settings):
        duration = prediction.horizon_s
        target_duration = torch.as_tensor(labels['duration_s'], device=duration.device, dtype=duration.dtype)
        if duration.shape != (len(target_duration), 2) or not torch.allclose(duration, target_duration.reshape(-1, 1).expand_as(duration)):
            raise ValueError('Preference supervision requires two candidates on the fixed expert time grid.')
        contexts = self.candidate_contexts(labels, duration)
        _, measured = self.score_geometry(prediction, contexts, self.geometry_settings)
        score, chosen, metrics = self.preference_loss(prediction, measured, labels)
        loss = settings['score_weight'] * score
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite isolated preference loss.')
        self.weighted_terms = {'scoring': loss}
        safe = measured['pair_lower_m'] >= self.geometry_settings['safety_margin_m']
        loss_value = float(loss.detach())
        metrics.update(loss=loss_value, weighted_scoring=loss_value,
                       clearance_safe_fraction=float(safe.double().mean()),
                       clearance_set_coverage=float(safe.any(-1).double().mean()),
                       selected_safe_fraction=float(safe.gather(1, chosen[:, None]).double().mean()))
        return loss, metrics


def prepare_visual_training_stage(model, saved, settings, trajectory, dynamics):
    """Start from a single trajectory contract and use a fresh stage optimizer."""
    stage = settings['training']['stage']
    inheritance = dict(stage=stage, trainable_group='navigation' if stage == 'trajectory' else 'scoring')
    if stage == 'scoring':
        identity = saved['identity']
        if (identity['settings']['model'] != settings['model'] or identity['trajectory'] != trajectory
                or identity['dynamics'] != dynamics):
            raise ValueError('The frozen trajectory checkpoint has a different model or trajectory contract.')
        model.load_state_dict(saved['model'], strict=True)
        inheritance.update(pretrained_navigation_loaded=True,
                           frozen_trajectory_epoch=int(saved['progress']['epoch']),
                           scoring_initialization='trajectory_checkpoint')
    model.set_training_stage(stage)
    return inheritance
