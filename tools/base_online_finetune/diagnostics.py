"""Read-only gradient and optimizer-step measurements on real training batches."""
import time
from collections import Counter
import numpy as np

import torch


def summarize_motion(cases, metrics, speed_bands, margin):
    """Stratify the actual batch without launching additional model forwards."""
    speeds = np.array([c['actual_speed_mps'] for c in cases])
    accelerations = np.array([c['acceleration_world_mps2'] for c in cases])
    desired = np.array([c['desired_speed_mps'] for c in cases])
    clearances = np.array(metrics['trajectory_min_clearances_m'])
    valid = np.array(metrics.get('trajectory_dynamics_valid', [False]*len(cases)))
    groups = {f'desired_{low:g}_{high:g}mps': (desired >= low) & (desired < high) for low, high in speed_bands}
    for motion in sorted({c['motion_group'] for c in cases}):
        groups[motion] = np.array([c['motion_group'] == motion for c in cases])
    rejections = Counter()
    for case in cases:
        rejections.update(case['sampling_rejections'])
    return dict(actual_speed_range_mps=[float(speeds.min()), float(speeds.max())],
        acceleration_norm_range_mps2=[float(np.linalg.norm(accelerations, axis=-1).min()),
                                     float(np.linalg.norm(accelerations, axis=-1).max())],
        mean_absolute_speed_target_difference_mps=float(np.abs(speeds-desired).mean()),
        intent_profile_counts=dict(Counter(c['motion_intent']['profile'] for c in cases)),
        direction_ranges_deg={key: [min(c[key] for c in cases), max(c[key] for c in cases)]
                              for key in ('history_turn_deg', 'goal_velocity_angle_deg', 'history_goal_angle_deg')},
        tilt_range_deg=[min(c['tilt_deg'] for c in cases), max(c['tilt_deg'] for c in cases)],
        sampling_rejections=dict(rejections),
        groups={name: dict(samples=int(mask.sum()), safe_fraction=float((clearances[mask] >= margin).mean()),
                          dynamics_valid_fraction=float(valid[mask].mean()),
                          minimum_clearance_m=float(clearances[mask].min()))
                for name, mask in groups.items() if mask.any()})


def _flat(values, references):
    parts = [(torch.zeros_like(reference) if value is None else value).detach().reshape(-1)
             for value, reference in zip(values, references, strict=True)]
    return torch.cat(parts).float().cpu().double()


def _ratio(numerator, denominator):
    return float(numerator/denominator) if denominator > 0 else None






class ObjectiveGradientRecorder:
    """Periodic diagnostics for named weighted terms of the boundary objective."""
    def __init__(self, settings):
        self.enabled = settings.get('enabled', True)
        if type(self.enabled) is not bool:
            raise ValueError('Gradient diagnostics enabled must be a boolean.')
        self.every = settings['every_updates']
        if type(self.every) is not int or self.every < 1:
            raise ValueError('Gradient diagnostics interval must be a positive integer.')

    def begin(self, update, model):
        return ObjectiveGradientProbe(update, model) if self.enabled and update % self.every == 0 else None


class ObjectiveGradientProbe:
    def __init__(self, update, model):
        self.update = update
        selected = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        self.names = [name for name, _ in selected]
        self.parameters = [p for _, p in selected]
        groups = (model.optimization_parameter_groups() if hasattr(model, 'optimization_parameter_groups')
                  else [dict(name='model', params=self.parameters)])
        owners = {id(p): group['name'] for group in groups for p in group['params']}
        self.group_slices = {group['name']: [] for group in groups}
        offset = 0
        for parameter in self.parameters:
            end = offset + parameter.numel()
            self.group_slices[owners[id(parameter)]].append(slice(offset, end))
            offset = end

    def measure(self, terms, *, accumulate=False):
        first = not accumulate or not hasattr(self, 'gradients')
        if first:
            self.started = time.monotonic()
            self.before = _flat(self.parameters, self.parameters)
        total_before = _flat(torch.autograd.grad(sum(terms.values()), self.parameters,
            retain_graph=True, allow_unused=True), self.parameters)
        gradients = {name: _flat(torch.autograd.grad(term, self.parameters,
            retain_graph=True, allow_unused=True), self.parameters) for name, term in terms.items()}
        total_after = _flat(torch.autograd.grad(sum(terms.values()), self.parameters,
            retain_graph=True, allow_unused=True), self.parameters)
        if first:
            self.total_before,self.total_after,self.gradients=total_before,total_after,gradients
        else:
            if gradients.keys()!=self.gradients.keys():raise ValueError('Microbatch loss terms changed.')
            self.total_before+=total_before;self.total_after+=total_after
            for key,value in gradients.items():self.gradients[key]+=value

    def after_backward(self):
        self.raw = _flat([p.grad for p in self.parameters], self.parameters)

    def record_consistency(self):
        """Record decomposition and repeatability without gating finite training."""
        tolerance = max(torch.finfo(p.dtype).eps**.5 for p in self.parameters)
        errors = {}
        for name, expected, actual in (
                ('component_sum', sum(self.gradients.values()), self.raw),
                ('total_repeat', self.total_before, self.total_after),
                ('backward_vs_grad', self.total_after, self.raw)):
            scale = max(float(expected.norm()), float(actual.norm()))
            difference = float((expected-actual).norm())
            errors[name] = difference/scale if scale else 0.
        if any(not np.isfinite(value) for value in errors.values()):
            raise FloatingPointError(f'Nonfinite gradient diagnostics: {errors}')
        self.consistency = dict(relative_errors=errors, tolerance=tolerance,
                                exceeds_tolerance={k: v > tolerance for k, v in errors.items()})

    def finish(self):
        step = _flat(self.parameters, self.parameters)-self.before
        applied = _flat([p.grad for p in self.parameters], self.parameters)
        gradients = self.gradients
        component_sum = sum(gradients.values())
        discrepancies = {}
        offset = 0
        for name, parameter in zip(self.names, self.parameters, strict=True):
            end = offset+parameter.numel()
            discrepancies[name] = dict(total=float(self.raw[offset:end].norm()),
                term_sum=float(component_sum[offset:end].norm()),
                difference=float((self.raw[offset:end]-component_sum[offset:end]).norm()))
            offset = end
        pairs = {f'{a}:{b}': _ratio(torch.dot(gradients[a], gradients[b]),
                 gradients[a].norm()*gradients[b].norm())
                 for i, a in enumerate(gradients) for b in list(gradients)[i+1:]}
        navigation_alignment = None
        if 'navigation' in gradients:
            navigation_alignment = dict(
                total_gradient_dot=float(torch.dot(gradients['navigation'], self.raw)),
                dynamics_gradient_dot=float(torch.dot(gradients['navigation'], gradients['dynamics'])),
                total_gradient_scope='weighted_full_batch_before_clipping')
        return dict(update=self.update, weights='actual weighted objective terms',
            term_group_norms={term: {name: float(sum(value[s].square().sum() for s in slices).sqrt())
                for name, slices in self.group_slices.items()} for term, value in gradients.items()},
            navigation_alignment=navigation_alignment,
            consistency=self.consistency,
            term_norms={k: float(v.norm()) for k, v in gradients.items()}, pair_cosines=pairs,
            raw_gradient_norm=float(self.raw.norm()), clipped_gradient_norm=float(applied.norm()),
            clip_ratio=_ratio(applied.norm(), self.raw.norm()), parameter_step_norm=float(step.norm()),
            gradient_sum_relative_error=_ratio((self.raw-sum(gradients.values())).norm(), self.raw.norm()),
            total_repeat_relative_error=_ratio((self.total_after-self.total_before).norm(), self.total_before.norm()),
            backward_vs_grad_relative_error=_ratio((self.raw-self.total_after).norm(), self.total_after.norm()),
            gradient_discrepancies=discrepancies,
            linearized_changes={k: float(torch.dot(v, step)) for k, v in gradients.items()},
            measurement_seconds=time.monotonic()-self.started)
