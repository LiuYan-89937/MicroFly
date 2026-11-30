"""Build a signed residual bank from time-aligned PX4/VINS navigation exposures."""
import argparse
import json
from pathlib import Path
import numpy as np
from microfly.artifacts import atomic_write, save_json
from .perturbations import speed_bin


def read_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def series(rows, times, keys):
    stamps, indexes = np.unique(times, return_index=True)
    values = np.concatenate([np.asarray([row[key][:2] for row in rows])[indexes] for key in keys], axis=1)
    return stamps, values


def interpolate(series, times):
    stamps, values = series
    return np.stack([np.interp(times, stamps, x) for x in values.T], axis=1)


def aligned_flight(folder, config, result):
    cmd = read_rows(folder/'commands.jsonl')
    obs = read_rows(folder/'observations.jsonl')
    active = [r for r in cmd if r['ref'] > 0]
    if not active or not obs:
        return None
    truth = series(cmd, [r['truth_t'] for r in cmd], ('truth', 'truth_v'))
    reference = series(active, [r['applied'] for r in active], ('p', 'v'))
    estimate = series(obs, [r['timing']['px4_local_s'] for r in obs], ('ekf', 'v'))
    clock = np.unique([r['t'] for r in obs])
    start = max(result['mission_start_sim'], truth[0][0], reference[0][0], estimate[0][0])
    end = min(result['finish_sim'], truth[0][-1], reference[0][-1], estimate[0][-1])
    clock = clock[(clock >= start) & (clock < end)]
    if len(clock) < 2:
        return None
    actual = interpolate(truth, clock)
    estimated = interpolate(estimate, clock) - actual
    physical = actual - interpolate(reference, clock)
    axis = np.asarray(config['axis'])[:2]
    axis = axis / np.linalg.norm(axis)
    basis = np.array([axis, [-axis[1], axis[0]]]).T
    values = np.column_stack((clock, estimated[:, :2] @ basis, estimated[:, 2:] @ basis,
                              physical[:, :2] @ basis, physical[:, 2:] @ basis))
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite navigation samples at {folder}')
    return values


def channel_magnitudes(samples):
    return np.column_stack((abs(samples[:, 2]), *(np.linalg.norm(samples[:, i:i+2], axis=1) for i in (3, 5, 7))))


def build(groups, centers, probability, destination):
    if (destination/'calibration.json').exists():
        raise FileExistsError(f'Sealed calibration at {destination}. Use a separate output for recalibration.')
    flights, paths, speeds = [], [], []
    consumed = set()
    for group in sorted(groups):
        for file in sorted(group.rglob('conditions.json')):
            result_file = file.with_name('result.json')
            config = json.loads(file.read_text())
            if config.get('localization_source') != 'external_vision' or not result_file.is_file():
                continue
            result = json.loads(result_file.read_text())
            start, end = (result.get(k, 0.) for k in ('mission_start_sim', 'finish_sim'))
            session = (start, end, config['speed_mps'], tuple(config['axis']))
            if end <= start or session in consumed:
                continue
            samples = aligned_flight(file.parent, config, result)
            if samples is None:
                continue
            consumed.add(session)
            flights.append(samples)
            paths.append(str(file.parent.resolve()))
            speeds.append(config['speed_mps'])
    bands = np.asarray([speed_bin(v, centers) for v in speeds])
    limits, summary = [], []
    for i, center in enumerate(centers):
        members = [flight for band, flight in zip(bands, flights) if band == i]
        if not members:
            raise ValueError(f'Missing independent flights for speed bin {center}')
        q = [np.quantile(channel_magnitudes(x), probability, axis=0) for x in members]
        cap = np.median(q, axis=0)
        if np.any(cap <= 0):
            raise ValueError(f'Degenerate perturbation calibration at speed {center}')
        limits.append(cap)
        summary.append(dict(center_mps=float(center), flights=len(members), observations=sum(map(len, members)),
                            input_cross_track_m=cap[0], input_horizontal_velocity_mps=cap[1],
                            physical_horizontal_position_m=cap[2], physical_horizontal_velocity_mps=cap[3]))
    destination.mkdir(exist_ok=True, parents=True)
    atomic_write(destination/'residuals.npz', lambda f: np.savez_compressed(f, observations=np.concatenate(flights),
                 counts=list(map(len, flights)), speeds=speeds, centers=centers, limits=limits, paths=paths))
    save_json(destination/'calibration.json', dict(bins=summary, quantile=probability,
              aggregation='median of within-flight quantiles', coordinate_system='forward/left in original task frame',
              columns=['navigation_s','est_dx','est_dy','est_dvx','est_dvy','physical_dx','physical_dy',
                       'physical_dvx','physical_dvy'], flights=paths, reference='PX4 applied reference',
              truth='Gazebo', estimate='PX4 local state with external VINS'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups', nargs='+', type=Path, required=True)
    parser.add_argument('--centers', nargs='+', type=float, required=True)
    parser.add_argument('--quantile', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.groups, np.asarray(args.centers), args.quantile, args.output)
