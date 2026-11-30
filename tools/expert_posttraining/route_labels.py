"""Build scenario geometry and expert labels on a planned route."""
from types import SimpleNamespace
import numpy as np
import torch
from microfly.planner.piecewise import PiecewiseQuintic, two_piece_minimum_jerk
from microfly.planner.route import evaluate_route


def box(center, dimensions):
    pose = np.eye(4)
    pose[:3, 3] = center
    return dict(kind='box', pose=pose.tolist(), dimensions=list(dimensions))


def labels(route, task, model, settings, quality, directory):
    from microfly.primitive.sampling import _attitude
    horizon, period = settings['horizon_s'], model.sample_period_s
    times = np.arange(int(np.floor((route['duration_s']-horizon)/period))+1)*period
    states = evaluate_route(route['coefficients'], route['durations_s'], times)
    rotations = np.stack([_attitude(torch.tensor(v), torch.tensor(a), 0., quality.envelope.dynamics['gravity_mps2']).numpy()
                          for v, a in zip(states['velocity'], states['acceleration'], strict=True)])
    travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(states['position'], axis=0), axis=-1))]
    selected, previous = [], -np.inf
    for index, stamp in enumerate(times):
        if stamp >= settings['history_s'] and travel[index]-previous >= settings['label_spacing_m']:
            selected.append(index)
            previous = travel[index]
    indices = np.asarray(selected, dtype=np.int64)
    if not len(indices):
        raise ValueError('Route has no complete history and future windows.')
    offsets = np.linspace(0, horizon, settings['trajectory_sample_count'])
    teacher = evaluate_route(route['coefficients'], route['durations_s'],
                             (times[indices, None]+offsets).reshape(-1))
    teacher = {key: value.reshape(len(indices), len(offsets), 3) for key, value in teacher.items()}
    tensor = lambda value: torch.as_tensor(value, dtype=torch.float64)
    p, v, a = (teacher[key] for key in ('position', 'velocity', 'acceleration'))
    midpoint = evaluate_route(route['coefficients'], route['durations_s'], times[indices]+horizon/2)['position']
    duration = torch.full((len(indices),), horizon, dtype=torch.float64)
    coefficients = two_piece_minimum_jerk(tensor(p[:, 0]), tensor(v[:, 0]), tensor(a[:, 0]),
        tensor(midpoint), tensor(p[:, -1]), tensor(v[:, -1]), tensor(a[:, -1]), duration)
    data = SimpleNamespace(sample_count=len(offsets), routes=[dict(scene_id=task['name'])],
        data={'route_index': np.zeros(len(indices), dtype=np.int64)},
        manifest={'scene_sources': {task['name']: dict(file=str(directory/'scene.json'), enforce_bounds=True)}})
    measured = quality.measure(data, np.arange(len(indices)), coefficients.flatten(0, 1),
        duration.repeat_interleave(2)/2, np.repeat(np.arange(len(indices)), 2))
    rebuilt = PiecewiseQuintic(coefficients, duration).sample_uniform(len(offsets))
    valid = (measured['clearance_bound_m'] >= settings['minimum_body_clearance_m']) & (measured['dynamics_loss'] == 0)
    rotation, origin = rotations[indices], p[:, 0]
    delta = np.array(task['goal_m'])-origin
    distance = np.linalg.norm(delta, axis=-1, keepdims=True)
    if np.any(distance == 0):
        raise ValueError('Arrival states cannot become directional training samples.')
    goal_world = origin+delta/distance*np.minimum(distance, task['speed_mps']*horizon)
    body = lambda x: np.einsum('bsi,bij->bsj', x, rotation)
    archive = dict(frame=indices, time_s=times[indices], offset_s=offsets, accepted=valid,
        origin_world_m=origin, world_from_body=rotation, goal_world_m=goal_world,
        goal_body_m=np.einsum('bi,bij->bj', goal_world-origin, rotation),
        desired_speed_mps=np.full((len(indices), 1), task['speed_mps']),
        teacher_position_world_m=p, teacher_velocity_world_mps=v, teacher_acceleration_world_mps2=a,
        teacher_position_body_m=body(p-origin[:, None]), teacher_velocity_body_mps=body(v),
        teacher_acceleration_body_mps2=body(a), reconstructed_coefficients_world=coefficients.numpy(),
        reconstructed_position_world_m=rebuilt.position.numpy(),
        **measured)
    errors = {}
    for name, target in zip(('position', 'velocity', 'acceleration'), (p, v, a)):
        values = (getattr(rebuilt, name).numpy()-target)**2
        errors[name+'_rmse'] = float(np.sqrt(values[valid].sum(-1).mean())) if valid.any() else None
    np.savez_compressed(directory/'labels.npz', **archive)
    report = dict(candidate_labels=len(indices), accepted_labels=int(valid.sum()),
        rejected_clearance=int((measured['clearance_bound_m'] < settings['minimum_body_clearance_m']).sum()),
        rejected_dynamics=int((measured['dynamics_loss'] > 0).sum()),
        minimum_reconstruction_body_clearance_m=float(measured['clearance_bound_m'][valid].min()) if valid.any() else None,
        endpoint_to_guidance_distance_m=np.linalg.norm(p[:, -1]-goal_world, axis=-1).tolist(),
        reconstruction_errors=errors,
        actual_height_range_m=[float(states['position'][:, 2].min()), float(states['position'][:, 2].max())])
    return archive, times, states, rotations, report
