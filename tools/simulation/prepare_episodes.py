"""Materialize the registered forest cases from geometry and depth-noise seeds."""
import argparse
import json
from pathlib import Path
import tomllib

from microfly.artifacts import save_json
from tools.expert_posttraining.rolling_dagger.forest_retest import make_exterior_episode
from .configuration import CONFIG
from .forest import ROUTES, make_case


def prepare(config, collection, destination):
    design = json.loads(config.read_text())
    history = tomllib.loads(collection.read_text())['dataset']['history_s']
    horizon = design['prediction_horizon_s']
    period = design['execution_interval_s']
    cases = {}
    for number, world in design['maps'].items():
        seed = world['seed']
        for heading, noise in world['heading_noise_seeds'].items():
            route = make_case(seed, *ROUTES[heading], f'validation-{number}-{heading}')
            for speed in design['speeds_mps']:
                key = f'map-{number}-{heading}-{str(speed).replace(".", "p")}'
                case = dict(route, map=f'forest_{seed}', speed=speed, velocity=[speed, 0., 0.],
                            acceleration=[0., 0., 0.], seeds=[noise])
                record = dict(number=int(number), heading=heading, split='evaluation', speed_mps=speed,
                              frequency_hz=1/period, cadence_anchor_mps=speed, noise_seed=noise, case=case)
                episode = make_exterior_episode(record, horizon, period, history)
                path = Path('episodes') / f'{key}.json'
                save_json(destination / path, episode)
                cases[key] = {'episode': path.as_posix()}
    save_json(destination / 'suite.json', {'cases': cases})
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG / 'evaluation-seeds.json')
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    count = prepare(args.config, args.collection, args.output)
    print(f'{count} simulation cases in {args.output}')


if __name__ == '__main__':
    main()
