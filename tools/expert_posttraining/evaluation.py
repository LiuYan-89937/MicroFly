"""Shared full-dataset and stratified metrics for saved expert models."""
import numpy as np
import torch

from tools.teacher_training.training import add_metrics, batch


@torch.no_grad()
def evaluate_dataset(model, data, cache, objective, training, loss, device, publish=None, *, stopped=lambda: False):
    if not objective.capture_measurements:
        raise ValueError('Stratified evaluation requires per-observation measurements.')
    model.eval()
    gathered, sums = {}, {}
    for left in range(0, len(data), training['batch_size']):
        if stopped():
            return None
        indices = np.arange(left, min(left+training['batch_size'], len(data)))
        host, inputs, labels = batch(data, cache, indices, device)
        _, metrics = objective(model.forward_cached(**inputs), labels, loss)
        add_metrics(sums, metrics, len(indices))
        for key, value in objective.measurements.items():
            gathered.setdefault(key, []).append(value)
        if publish and (left//training['batch_size']) % training['report_every_updates'] == 0:
            publish(evaluation_labels=left+len(indices), evaluation_total=len(data))
    values = {key: np.concatenate(chunks) for key, chunks in gathered.items()}
    groups = dict(all=np.ones(len(data), dtype=bool), noisy=~data.clean, clean=data.clean,
        direction_blocked=data.values['direction_line_sampled_clearance_m'] < objective.geometry_settings['safety_margin_m'])
    groups['direction_clear'] = ~groups['direction_blocked']
    groups.update({f'family/{name}': data.families == name for name in sorted(set(data.families))})
    groups.update({f'speed_band/{int(band)}': data.bands == band for band in sorted(set(data.bands))})
    measures = {}
    for group, mask in groups.items():
        if not mask.any():
            continue
        measures[group] = dict(cases=int(mask.sum()),
            clearance_safe_fraction=float(values['clearance_safe'][mask].mean()),
            dynamics_valid_fraction=float(values['dynamics_valid'][mask].mean()),
            jointly_feasible_fraction=float(values['jointly_feasible'][mask].mean()),
            position_rmse_m=float(np.sqrt(values['position_vector_mse'][mask].mean())),
            velocity_rmse_mps=float(np.sqrt(values['velocity_vector_mse'][mask].mean())),
            acceleration_rmse_mps2=float(np.sqrt(values['acceleration_vector_mse'][mask].mean())),
            duration_mae_s=float(values['duration_error_s'][mask].mean()),
            collision_risk=float(values['collision_risk'][mask].mean()))
        for name in ('safe_set_coverage', 'candidate_clearance_safe_fraction', 'candidate_dynamics_valid_fraction',
                     'candidate_jointly_feasible_fraction'):
            if name in values:
                measures[group][name] = float(values[name][mask].mean())
    metrics = {key: value/len(data) for key, value in sums.items()}
    for key in ('position_rmse_m', 'velocity_rmse_mps', 'acceleration_rmse_mps2'):
        metrics[key] = measures['all'][key]
    return dict(labels=len(data), metrics=metrics, groups=measures)
