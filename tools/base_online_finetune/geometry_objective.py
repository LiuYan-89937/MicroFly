"""Common complete-trajectory costs for single and piecewise quintics."""
from math import ceil, isfinite

import torch
from torch.nn import functional as F

from microfly.primitive.loss import batched_clearance_bounds
from microfly.planner.trajectory import differentiate_polynomial, polynomial_interval_bounds
from .speed_objective import speed_penalty, speed_tolerance


def geometry_terms(coefficients, durations, contexts, desired_speed, settings, dynamics, profiles, envelope,
                   *, execution=False, underspeed_weights=None, reference_displacement=None, collision_grad=True, clearance_bounds=None):
    """Inputs [B,P,6,3], [B,P]; return per-trajectory differentiable terms."""
    batch, pieces = coefficients.shape[:2]
    if settings['interval_count'] % pieces:
        raise ValueError('Total continuous interval count must be divisible by the number of pieces.')
    intervals = settings['interval_count']//pieces
    if not execution and not torch.allclose(durations, durations[:, :1].expand_as(durations)):
        raise ValueError('Risk intervals currently require equal physical-duration pieces.')
    c = coefficients
    rotation = torch.stack([context.rotation for context in contexts]).to(c)
    world = torch.einsum('bij,bpnj->bpni', rotation, c)
    if clearance_bounds is None:
        clearance_bounds = batched_clearance_bounds(world if collision_grad else world.detach(), contexts, intervals)
    if clearance_bounds.shape != (batch, pieces, intervals):
        raise ValueError('Clearance bounds must match the physical interval grid.')
    clearances = clearance_bounds.flatten(1)
    risk = F.softplus((settings['safety_margin_m']-clearances)/settings['risk_decay_m'])
    tail = ceil(risk.shape[-1]*settings.get('risk_tail_fraction', 1.))
    if execution:
        weights = durations[..., None].expand(-1, -1, intervals).flatten(1)/intervals
        values, order = risk.sort(dim=-1, descending=True)
        weights = weights.gather(-1, order)
        tail_time = durations.sum(-1, keepdim=True)*settings['risk_tail_fraction']
        remaining = (tail_time-(weights.cumsum(-1)-weights)).clamp_min(0)
        selected = torch.minimum(weights, remaining)
        collision = (values*selected).sum(-1)/tail_time.squeeze(-1)
    else:
        collision = risk.topk(tail, dim=-1, sorted=False).values.mean(-1)
    velocity = differentiate_polynomial(world, durations)
    acceleration = differentiate_polynomial(world, durations, order=2)
    vc, vr = polynomial_interval_bounds(velocity, intervals)
    hc, hr = polynomial_interval_bounds(acceleration[..., :2], intervals)
    zc, zr = polynomial_interval_bounds(acceleration[..., 2:], intervals)
    speed_upper = vc.norm(dim=-1)+vr
    horizontal_upper = hc.norm(dim=-1)+hr
    vertical_lower, vertical_upper = zc[..., 0]-zr, zc[..., 0]+zr
    zlower, zupper = dynamics['vertical_acceleration_range_mps2']
    violations = dict(speed=F.relu(speed_upper/dynamics['speed_limit_mps']-1).square(),
        horizontal_acceleration=F.relu(horizontal_upper/dynamics['horizontal_acceleration_limit_mps2']-1).square(),
        vertical_lower=F.relu((zlower-vertical_lower)/abs(zlower)).square(),
        vertical_upper=F.relu((vertical_upper-zupper)/abs(zupper)).square())
    reduction = settings.get('dynamics_reduction', 'interval_mean')
    if reduction not in ('constraint_peak', 'interval_mean'):
        raise ValueError(f'Unknown dynamics reduction {reduction}')
    per_constraint = {key: (value.flatten(1).amax(1) if reduction == 'constraint_peak'
                             else value.flatten(1).mean(1)) for key, value in violations.items()}
    envelope_metrics = {}
    if envelope is not None:
        evaluated, envelope_metrics = envelope.evaluate(world.reshape(batch*pieces, 1, world.shape[-2], 3),
            durations.reshape(-1), [profile for profile in profiles for _ in range(pieces)])
        per_constraint = {key: value.reshape(batch, pieces).amax(1) for key, value in evaluated.items()}
    dynamics_loss = sum(per_constraint.values())
    desired = desired_speed.to(c).reshape(batch, 1, 1)
    if bool((desired <= 0).any()):
        raise ValueError('Desired speed must be positive.')
    duration = durations.sum(-1)
    arc_length = (vc.norm(dim=-1).mean(-1)*durations).sum(-1)
    tolerance = speed_tolerance(desired, settings)
    speed_objective = settings.get('speed_objective', 'instantaneous')
    if speed_objective == 'trajectory_mean':
        mean_speed = arc_length/duration
        desired_scalar = desired.reshape(batch)
        excess = F.relu((mean_speed-desired_scalar).abs()-tolerance.reshape(batch))/desired_scalar
        speed = excess.square()
    elif speed_objective == 'overspeed_only':
        errors = (F.relu(vc.norm(dim=-1)-desired)/desired).square()
        speed = (errors.mean(-1)*durations).sum(-1)/duration
    elif speed_objective == 'instantaneous':
        if 'speed_risk' in settings and underspeed_weights is None:
            raise ValueError('Risk-weighted speed requires weights from the pre-prediction observation.')
        weights = 1. if underspeed_weights is None else underspeed_weights.detach().to(c).reshape(batch, 1, 1)
        errors = speed_penalty(vc.norm(dim=-1), desired, tolerance, weights)
        speed = (errors.mean(-1)*durations).sum(-1)/duration
    else:
        raise ValueError('Unknown speed objective.')
    chord = (c[:, -1].sum(-2)-c[:, 0, 0]).norm(dim=-1)
    normalization = settings.get('smoothness_normalization', 'predicted_chord')
    if normalization not in ('predicted_chord', 'input_goal', 'fixed_horizon'):
        raise ValueError('Unknown smoothness normalization.')
    scale = chord
    if not execution and normalization == 'input_goal':
        if reference_displacement is None:
            raise ValueError('Input-goal normalization requires the pre-prediction guide.')
        scale = reference_displacement.detach().to(c).reshape(batch, 3).norm(dim=-1)
    if not execution and normalization == 'fixed_horizon':
        scale = desired.reshape(batch)*settings['fixed_prediction_s']
    if not execution and (not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any())):
        raise ValueError('Positive finite reference displacement is required.')
    extra_length = torch.zeros_like(chord) if execution else (arc_length/scale-1).clamp_min(0)
    terms = dict(collision=settings['collision_weight']*collision,
        dynamics=settings['dynamics_weight']*dynamics_loss, speed=settings['speed_weight']*speed)
    smoothness_weight = 0. if execution else settings.get('smoothness_weight', 0.)
    if not isfinite(smoothness_weight) or smoothness_weight < 0:
        raise ValueError('Smoothness weight must be finite and nonnegative.')
    smoothness = None
    if smoothness_weight:
        # Integrate the physical jerk polynomial exactly over each piece.
        jerk = differentiate_polynomial(c, durations, order=3)
        orders = torch.arange(jerk.shape[-2], device=c.device, dtype=c.dtype)
        gram = 1/(orders[:, None]+orders[None, :]+1)
        jerk_integral = (torch.einsum('bpid,ij,bpjd->bp', jerk, gram, jerk)*durations).sum(-1)
        reference_time = scale/desired.reshape(batch)
        smoothness = jerk_integral*reference_time.pow(5)/scale.square()
        terms['smoothness'] = smoothness_weight*smoothness
    if not execution and settings.get('time_weight_per_s', 0.):
        terms['time'] = settings['time_weight_per_s']*duration
    if not execution and settings.get('length_weight', 0):
        terms['length'] = settings['length_weight']*extra_length
    measured = dict(clearance_loss=collision.detach(), dynamics_loss=dynamics_loss.detach(), speed_loss=speed.detach(),
        time_loss_s=duration.detach(), extra_length_loss=extra_length.detach(), arc_length_m=arc_length.detach(),
        minimum_clearance_m=clearances.detach().amin(-1), duration_s=duration.detach(),
        endpoint_displacement_m=chord.detach(), reference_displacement_m=scale.detach(),
        dynamics_valid=(dynamics_loss.detach() == 0), full_mean_risk=risk.detach().mean(-1),
        speed_upper_mps=speed_upper.detach().flatten(1).amax(1),
        horizontal_acceleration_upper_mps2=horizontal_upper.detach().flatten(1).amax(1),
        vertical_acceleration_lower_mps2=vertical_lower.detach().flatten(1).amin(1),
        vertical_acceleration_upper_mps2=vertical_upper.detach().flatten(1).amax(1),
        dynamics_constraints={key: value.detach() for key, value in per_constraint.items()},
        collision_tail_intervals=tail, collision_total_intervals=risk.shape[-1], envelope=envelope_metrics)
    if speed_objective == 'trajectory_mean':
        measured['predicted_mean_speed_mps'] = mean_speed.detach()
        measured['predicted_speed_abs_error_mps'] = (mean_speed-desired_scalar).abs().detach()
        measured['predicted_speed_within_tolerance'] = ((mean_speed-desired_scalar).abs() <= tolerance.reshape(batch)).detach().to(c)
    if smoothness is not None:
        measured['smoothness_loss'] = smoothness.detach()
    if settings.get('retain_constraint_graph', False):
        measured['constraint_terms'] = per_constraint
    return terms, measured
