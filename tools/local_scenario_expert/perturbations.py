"""Replay speed-matched horizontal estimation and tracking residuals on fixed-axis routes."""
from functools import lru_cache
import numpy as np
import torch

from microfly.planner.route import evaluate_route
from microfly.planner.trajectory import quintic_coefficients, restrict_polynomial
from tools.expert_posttraining.planning import prepend_history, quality_data

SOURCES = ('normal', 'input', 'physical', 'combined')
PHYSICAL = ('physical', 'combined')
ESTIMATED = ('input', 'combined')


def speed_bin(speed, centers):
    edges = (centers[:-1] + centers[1:]) / 2
    if not centers[0] <= speed <= centers[-1]:
        raise ValueError(f'Speed {speed} outside the calibrated range')
    return int(np.searchsorted(edges, speed, side='right'))


@lru_cache(maxsize=None)
def load_bank(path):
    with np.load(path, allow_pickle=False) as data:
        flights = np.split(data['observations'], np.cumsum(data['counts'])[:-1])
        return flights, data['speeds'], data['centers'], data['limits']


def sample_episode(settings, source, speed, rng):
    if source not in SOURCES:
        raise ValueError(f'Unknown disturbance source {source}')
    flights, speeds, centers, limits = load_bank(settings['bank'])
    band = speed_bin(speed, centers)
    sample = dict(source=source, band=band)
    if source == 'normal':
        return sample
    candidates = [i for i, value in enumerate(speeds) if speed_bin(value, centers) == band]
    idx = int(rng.choice(candidates))
    series = flights[idx]
    return dict(sample, flight=idx, start_time_s=float(rng.choice(series[:, 0])),
                mirror=int(rng.choice([-1, 1])), limits=limits[band].tolist())


def limit_norm(vector, bound):
    norm = np.linalg.norm(vector)
    return vector * (bound / norm) if norm > bound else vector


def residual(settings, episode, elapsed, direction, straight):
    flights, _, _, _ = load_bank(settings['bank'])
    data = flights[episode['flight']]
    stamp = np.clip(episode['start_time_s'] + elapsed, data[0, 0], data[-1, 0])
    values = np.array([np.interp(stamp, data[:, 0], col) for col in data[:, 1:].T]).reshape(4, 2)
    values[:, 1] *= episode['mirror']
    offset, velocity, displacement, tracking_velocity = values
    caps = episode['limits']
    basis = np.array([direction, [-direction[1], direction[0], 0.]])
    if straight:
        displacement[1] = tracking_velocity[1] = 0.
    return (float(np.clip(offset[1], -caps[0], caps[0])), limit_norm(velocity, caps[1]) @ basis,
            limit_norm(displacement, caps[2]) @ basis, limit_norm(tracking_velocity, caps[3]) @ basis,
            float(stamp))


def observation_error(task, settings, elapsed):
    episode = task['disturbance']
    if episode['source'] not in ESTIMATED:
        return 0., np.zeros(3)
    offset, velocity, *_ = residual(settings, episode, elapsed, task['direction'], False)
    return offset, velocity


def certificate(route, quality, scene, directory, config):
    """Time to the first piece whose swept volume or vehicle envelope fails."""
    durations = torch.tensor(route['durations_s'], dtype=torch.float64)
    n = len(durations)
    data = quality_data({'id': scene['scene_id']}, directory, n, config['dataset']['trajectory_sample_count'])
    check = quality.measure(data, list(range(n)), torch.tensor(route['coefficients'], dtype=torch.float64),
                            durations, np.arange(n))
    valid = ((check['clearance_bound_m'] >= config['dataset']['minimum_body_clearance_m'])
             & (check['dynamics_loss'] <= config['expert']['maximum_dynamics_loss']))
    bad = np.flatnonzero(~valid)
    return float(durations[:int(bad[0])].sum()) if len(bad) else float(np.cumsum(route['durations_s'])[-1])


def disturb_root(task, settings):
    offset, dv = residual(settings, task['disturbance'], 0., task['direction'],
                          task['sampling']['pattern'] == 'straight')[2:4]
    task['start'] = (np.asarray(task['start']) + offset).tolist()
    task['velocity'] = (np.asarray(task['velocity']) + dv).tolist()
    task['physical_delta_world'] = [offset.tolist(), dv.tolist()]


def prepare_episode(task, *, episode, settings, quality, scene, directory, config):
    task.update(disturbance=episode, intent_origin=list(task['start']), elapsed_since_root_s=0.)
    if episode['source'] not in PHYSICAL:
        return True
    disturb_root(task, settings)
    pva = np.column_stack([task[k] for k in ('start', 'velocity', 'acceleration')])
    warmup = prepend_history(dict(initial_pva=pva, coefficients=[], durations_s=[]),
                             config['local_collection']['history_s'])
    return certificate(warmup, quality, scene, directory, config) >= warmup['duration_s']


def execution_route(reference, task, elapsed, config):
    """Build one C² physical prefix shared by all visits to this candidate.

    Displacements start with zero P/V/A at each handoff. Bernstein control points
    bound both the offset and its time derivative throughout every interval.
    """
    settings = config['fixed_axis']['perturbation']
    episode = task['disturbance']
    durations = np.asarray(reference['durations_s'], dtype=float)
    cuts = np.r_[0., durations.cumsum()]
    total = cuts[-1]
    n = max(1, int(np.floor(total / config['local_collection']['history_s'])))
    knots = np.linspace(0., total, n + 1)
    delta = np.zeros((n + 1, 3))
    velocity = np.zeros_like(delta)
    straight = task['sampling']['pattern'] == 'straight'
    for i, t in enumerate(knots[1:], start=1):
        delta[i], velocity[i] = residual(settings, episode, elapsed + t, task['direction'], straight)[2:4]
    dt = np.diff(knots)
    step = dt[:, None] / 5
    control = np.stack((delta[:-1], delta[:-1] + step * velocity[:-1], delta[:-1] + 2*step * velocity[:-1],
                        delta[1:] - 2*step * velocity[1:], delta[1:] - step * velocity[1:], delta[1:]), axis=1)
    peak_p = np.linalg.norm(control, axis=-1).max()
    peak_v = np.linalg.norm(np.diff(control, axis=1) / step[:, None], axis=-1).max()
    cap_p, cap_v = episode['limits'][2:]
    scale = 1 / max(1., peak_p / cap_p, peak_v / cap_v)
    p, v, h = (torch.from_numpy(a) for a in (delta * scale, velocity * scale, dt))
    zero = torch.zeros_like(p[:-1])
    drift = quintic_coefficients(p[:-1], v[:-1], zero, p[1:], v[1:], zero, h)
    # Merge almost-coincident ticks before restricting both polynomials to identical intervals.
    boundaries = np.sort(np.r_[knots, cuts])
    tolerance = np.finfo(float).eps * max(1., total) * 8
    boundaries = boundaries[np.r_[np.diff(boundaries) > tolerance, True]]
    boundaries[0], boundaries[-1] = 0., total
    def pieces(coefficients, edges):
        indexes = np.searchsorted(edges, (boundaries[:-1] + boundaries[1:]) / 2) - 1
        intervals = np.diff(edges)[indexes]
        start = np.clip((boundaries[:-1] - edges[indexes]) / intervals, 0., 1.)
        end = np.clip((boundaries[1:] - edges[indexes]) / intervals, 0., 1.)
        return restrict_polynomial(coefficients[indexes], torch.from_numpy(start), torch.from_numpy(end))
    coefficients = pieces(torch.as_tensor(reference['coefficients'], dtype=torch.float64), cuts) + pieces(drift, knots)
    spans = np.diff(boundaries).tolist()
    stamps = np.minimum(reference['time_s'], np.cumsum(spans)[-1])
    states = evaluate_route(coefficients.numpy(), spans, stamps)
    return dict(reference, coefficients=coefficients.tolist(), durations_s=spans, duration_s=float(np.cumsum(spans)[-1]),
                time_s=stamps.tolist(), **{key: value.tolist() for key, value in states.items()})
