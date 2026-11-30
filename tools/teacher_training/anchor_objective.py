"""Dimensionless full-curve PVA imitation; no geometric navigation penalties."""
import torch


@torch.no_grad()
def execution_prefix_metrics(prediction, reference):
    """Observe the actually executed time prefix without adding an optimization term."""
    tensor = lambda value: torch.as_tensor(value, dtype=prediction.horizon_s.dtype,
                                           device=prediction.horizon_s.device)
    prefix = prediction.at_elapsed(tensor(reference['duration_s']))
    rotation = tensor(reference['world_from_body'])
    metrics = {}
    for name, target, unit in (('position', 'displacement_world_m', 'm'),
                               ('velocity', 'velocity_world_mps', 'mps'),
                               ('acceleration', 'acceleration_world_mps2', 'mps2')):
        world = torch.einsum('bij,bj->bi', rotation, getattr(prefix, name))
        error = world[:, 2]-tensor(reference[target])[:, 2]
        label = 'delta_z' if name == 'position' else 'vertical_'+name
        metrics['prefix_'+label+'_mean_'+unit] = float(world[:, 2].mean())
        metrics['prefix_'+label+'_error_mean_'+unit] = float(error.mean())
        # Store the additive squared error; sqrt after aggregation gives a true dataset RMSE.
        metrics['prefix_'+label+'_squared_error_mean_'+unit+'2'] = float(error.square().mean())
    return metrics


def trajectory_terms(prediction, labels, *, reference_horizon_s=None):
    """Full PVA supervision with an optional fixed, label-derived unit scale."""
    samples = prediction.sample_uniform(labels['teacher_position_body_m'].shape[1])
    speed = torch.as_tensor(labels['desired_speed_mps'], dtype=prediction.horizon_s.dtype)
    horizon = (prediction.horizon_s if reference_horizon_s is None else
               torch.as_tensor(reference_horizon_s, dtype=prediction.horizon_s.dtype))[:, None]
    if bool((speed <= 0).any()):
        raise ValueError('Normalization requires positive task speed.')
    scales = dict(position=speed*horizon, velocity=speed, acceleration=speed/horizon)
    targets = dict(position='teacher_position_body_m', velocity='teacher_velocity_body_mps',
                   acceleration='teacher_acceleration_body_mps2')
    terms, metrics = {}, {}
    units = dict(position='m', velocity='mps', acceleration='mps2')
    for name, key in targets.items():
        error = getattr(samples, name)-torch.as_tensor(labels[key], dtype=prediction.horizon_s.dtype)
        terms[name] = (error/scales[name][:, None]).square().mean()
        metrics[name+'_normalized_mse'] = float(terms[name].detach())
        metrics[name+'_vector_mse'] = float(error.detach().square().sum(-1).mean())
        metrics[name+'_rmse_'+units[name]] = float(error.detach().square().sum(-1).mean().sqrt())
    return terms, metrics


def objective(prediction, labels, settings):
    terms, metrics = trajectory_terms(prediction, labels)
    loss = sum(settings[name+'_weight']*value for name, value in terms.items())
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError('Nonfinite expert PVA objective.')
    metrics.update(loss=float(loss.detach()), duration_mean_s=float(prediction.horizon_s.mean()))
    if 'execution_prefix' in labels:
        metrics.update(execution_prefix_metrics(prediction, labels['execution_prefix']))
    return loss, metrics
