"""Supervise decoded geometry, terminal motion, and time in physical units."""
import torch


TERMS = ('position', 'terminal_velocity', 'terminal_acceleration', 'duration')


def objective(prediction, labels, settings):
    count = labels['teacher_position_body_m'].shape[1]
    fractions = torch.linspace(0, 1, (count+1)//2, dtype=torch.float64)
    samples = prediction.sample_pieces(fractions)
    position = torch.cat((samples.position[:, 0], samples.position[:, 1, 1:]), dim=1)
    target = lambda name: torch.from_numpy(labels[name])
    terms = dict(position=(position-target('teacher_position_body_m')).square().mean(),
        terminal_velocity=(samples.velocity[:, -1, -1]-target('terminal_velocity_mps')).square().mean(),
        terminal_acceleration=(samples.acceleration[:, -1, -1]-target('terminal_acceleration_mps2')).square().mean(),
        duration=(prediction.horizon_s-target('duration_s')).square().mean())
    total = sum(settings[name+'_weight']*value for name, value in terms.items())
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite supervised trajectory objective.')
    metrics = {name+'_mse': float(value.detach()) for name, value in terms.items()}
    with torch.no_grad():
        metrics.update(loss=float(total),
            position_rmse_m=float((position-target('teacher_position_body_m')).square().sum(-1).mean().sqrt()),
            duration_mae_s=float((prediction.horizon_s-target('duration_s')).abs().mean()),
            duration_mean_s=float(prediction.horizon_s.mean()),
            duration_target_mean_s=float(target('duration_s').mean()),
            midpoint_error_m=float((samples.position[:, 0, -1]-target('midpoint_relative_m')).norm(dim=-1).mean()),
            endpoint_error_m=float((samples.position[:, -1, -1]-target('goal_relative_m')).norm(dim=-1).mean()))
    return total, metrics
