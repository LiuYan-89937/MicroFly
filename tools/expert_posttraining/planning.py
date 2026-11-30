"""Parallel expert generation with durable, exact observation accounting."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from microfly.artifacts import atomic_write, save_json
from microfly.planner.trajectory import quintic_coefficients
from microfly.primitive.catalog import CaptureCatalog
from tools.expert_posttraining.configuration import load, require_storage
from tools.expert_posttraining.route_labels import labels
from tools.expert_posttraining.scenarios import boundary


def quality_data(job, directory, count, samples):
    return SimpleNamespace(sample_count=samples, routes=[dict(scene_id=job['id'])],
        data={'route_index': np.zeros(count, dtype=np.int64)},
        manifest={'scene_sources': {job['id']: dict(file=str(directory/'scene.json'), enforce_bounds=True)}})


def prepend_history(route, duration):
    """Same physical prehistory for matched states, never a repeated static frame."""
    initial = np.asarray(route['initial_pva'])
    p, v, a = (torch.tensor(initial[:, i], dtype=torch.float64) for i in range(3))
    before_p, before_v = p-v*duration+a*duration**2/2, v-a*duration
    history = quintic_coefficients(before_p, before_v, a, p, v, a, torch.tensor(duration)).numpy()
    durations = [duration, *route['durations_s']]
    return dict(route, coefficients=[history.tolist(), *route['coefficients']],
                durations_s=durations, duration_s=float(np.cumsum(durations)[-1]))


def plan_map(config_path, job, *, label_builder=labels, route_transform=None, boundary_builder=boundary):
    path, config, runtime, output, quotas, _ = load(config_path)
    from microfly_flyvis.config import load_config
    from tools.teacher_training.reconstruction import ReconstructionQuality
    torch.set_num_threads(config['rendering']['cpu_threads_per_worker'])
    model = load_config(Path(runtime['paths']['model_config']))
    quality = ReconstructionQuality({'sequence_config': (path.parent/config['dataset']['sequence']).resolve()},
                                    runtime, config['dataset'].get('representation_pieces', 2))
    directory = output/'maps'/job['id']
    settings = dict(config['dataset'], label_spacing_m=config['route_planning']['label_spacing_m'])
    planner = config['route_planning']
    archive = (path.parent/planner['archive']).resolve()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (
        archive/'src', archive/'tools/planning', (path.parent/planner['gcopter_build']).resolve()))))
    catalog = CaptureCatalog(output, horizon_s=settings['horizon_s'], quotas=quotas)
    status_path = directory/'planning-status.json'
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    cursors = previous.get('next_requests', [0]*len(job['targets']))
    failures = previous.get('consecutive_failures', [0]*len(job['targets']))
    attempts, rejected = previous.get('attempts', 0), previous.get('rejected', 0)
    started = time.monotonic()
    prior_seconds = previous.get('elapsed_s', 0.)
    def counts():
        return [catalog.connection.execute('SELECT COALESCE(SUM(labels),0) FROM sequences WHERE scene_id=? AND speed_band=?',
                                          (job['id'], str(band))).fetchone()[0] for band in range(len(job['targets']))]
    def publish(phase):
        save_json(status_path, dict(status=phase, pid=os.getpid(), registered=counts(), targets=job['targets'],
            next_requests=cursors, consecutive_failures=failures, attempts=attempts, rejected=rejected,
            elapsed_s=prior_seconds+time.monotonic()-started, unix_s=time.time()))
    try:
        while counts() != job['targets']:
            for band, target in enumerate(job['targets']):
                if (output/'STOP').exists():
                    publish('paused'); return
                remaining = target-counts()[band]
                if not remaining:
                    continue
                require_storage(config, output)
                request = cursors[band]
                name = f'b{band:02d}-r{request:06d}'
                destination = directory/name
                destination.mkdir(exist_ok=True)
                record_path = destination/'record.json'
                identifier = f'{job["id"]}-{name}'
                if not record_path.exists():
                    task = boundary_builder(config, job, band, request, quality.envelope.dynamics)
                    save_json(destination/'boundary.json', task)
                    publish('planning')
                    command = [sys.executable, '-u', str(Path(__file__).resolve().parents[1]/'minco_route_task.py'),
                        '--config', str(path), '--scene', str(directory/'scene.json'), '--output', str(destination/'expert.json'),
                        '--boundary', str(destination/'boundary.json'), '--map-index', str(job['map_index']),
                        '--band-index', str(band), '--route-index', str(request)]
                    with (destination/'planner.log').open('w') as log:
                        try:
                            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                    timeout=planner['route_timeout_s'], check=False)
                            reason = None if result.returncode == 0 else f'planner_exit_{result.returncode}'
                        except subprocess.TimeoutExpired:
                            reason = 'planner_timeout'
                    attempts += 1
                    if reason is None:
                        route = prepend_history(json.loads((destination/'expert.json').read_text()), settings['history_s'])
                        if route_transform is not None:
                            route = route_transform(route)
                        c = torch.tensor(route['coefficients'][0:1], dtype=torch.float64)
                        history_check = quality.measure(quality_data(job, directory, 1, settings['trajectory_sample_count']),
                            [0], c, torch.tensor([settings['history_s']], dtype=torch.float64), np.array([0]))
                        if (history_check['clearance_bound_m'][0] < settings['minimum_body_clearance_m']
                                or history_check['dynamics_loss'][0] > 0):
                            reason = 'history_not_safe_or_executable'
                    if reason is None:
                        # The shared label builder refers to this scene and uses actual task G.
                        label_task = dict(name=job['id'], speed_mps=task['desired_speed_mps'],
                                          goal_m=task['terminal_pva'])
                        label_task['goal_m'] = np.asarray(task['terminal_pva'])[:, 0].tolist()
                        # Shared reconstruction looks up the scene in the route directory.
                        scene_link = destination/'scene.json'
                        if not scene_link.exists():
                            scene_link.symlink_to('../scene.json')
                        values, times, states, rotations, report = label_builder(route, label_task, model,
                            dict(settings, remaining_labels=remaining), quality, destination)
                        selected = np.flatnonzero(values['accepted'])[:remaining]
                        if not len(selected):
                            reason = 'no_representable_safe_windows'
                    if reason is not None:
                        save_json(destination/'rejected.json', dict(reason=reason, request=task, unix_s=time.time()))
                        cursors[band] += 1; failures[band] += 1; rejected += 1
                        publish('planning')
                        if failures[band] >= config['sampling']['max_consecutive_failures']:
                            raise RuntimeError(f'{job["id"]}/{band}: repeated rejection; see rejected.json files.')
                        continue
                    count = len(values['frame'])
                    retained = {key: value[selected] if key != 'offset_s' and value.shape[0] == count else value
                                for key, value in values.items()}
                    end = int(retained['frame'][-1])+1
                    tensor = torch.as_tensor
                    field = quality.field(quality_data(job, directory, 1, settings['trajectory_sample_count']), job['id'])
                    fractions = np.linspace(0, 1, settings['trajectory_sample_count'])
                    line = retained['origin_world_m'][:, None]+fractions[None, :, None]*(retained['goal_world_m']-retained['origin_world_m'])[:, None]
                    retained['direction_line_sampled_clearance_m'] = (field(tensor(line))-quality.radius).amin(-1).numpy()
                    atomic_write(destination/'labels.npz', lambda stream: np.savez_compressed(stream, **retained))
                    atomic_write(destination/'states.npz', lambda stream: np.savez_compressed(stream,
                        time_s=times[:end], position_world_m=states['position'][:end], world_from_body=rotations[:end]))
                    save_json(destination/'route.json', route)
                    save_json(record_path, dict(schema='expert_posttraining_route_v1', id=identifier,
                        split='train', scene_id=job['id'], family=job['family'], band=band,
                        counterpart_key=task['counterpart_key'], common_state_frame=int(round(settings['history_s']/model.sample_period_s)),
                        common_state_retained=bool(retained['frame'][0] == round(settings['history_s']/model.sample_period_s)),
                        task=task, labels=len(selected), frames=end, label_frames=retained['frame'].tolist(),
                        horizon_s=settings['horizon_s'], sample_period_s=model.sample_period_s,
                        label_file='labels.npz', state_file='states.npz', depth_file='depth.npz',
                        scene_file='../scene.json', expert_file='route.json', reconstruction=report,
                        noise_seed=int(np.random.SeedSequence([config['maps']['seed'], job['map_index'], band, request]).generate_state(1)[0])))
                record = json.loads(record_path.read_text())
                catalog.register(identifier=identifier, split='train', speed_band=str(band), category=job['family'],
                    scene_id=job['id'], sequence=record_path, scene=directory/'scene.json',
                    vehicle=(path.parent/config['vehicle']).resolve(), frames=int(record['frames']), labels=int(record['labels']))
                cursors[band] += 1; failures[band] = 0
                publish('planning')
        publish('complete')
    finally:
        catalog.close()
