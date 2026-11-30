"""Bounded native MINCO route pools with explicit common boundary states."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from microfly.artifacts import map_will_sync
from microfly.planner.route import evaluate_route


def route_candidate(route, sample_period_s):
    duration = float(np.asarray(route['durations_s']).cumsum()[-1])
    times = np.linspace(0, duration, int(np.ceil(duration/sample_period_s))+1)
    values = evaluate_route(route['coefficients'], route['durations_s'], times)
    return dict(path=route['waypoints'], coefficients=route['coefficients'],
        durations_s=route['durations_s'], duration_s=duration, time_s=times.tolist(),
        **{name: values[name].tolist() for name in ('position','velocity','acceleration')},
        initial_pva=route['initial_pva'], terminal_pva=route['terminal_pva'],
        timing_converged=True, planner_elapsed_s=route['elapsed_s'])


def plan_pool(config_path, config, scene_file, task, folder, map_index, request_index,
              frontends, sample_period_s, speed_limit_mps, *, side_gate=None, passages=()):
    settings=config['route_planning'];folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    archive=(config_path.parent/settings['archive']).resolve()
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONPATH=os.pathsep.join(map(str,
        (Path(__file__).resolve().parents[1],archive/'src',archive/'tools/planning',(config_path.parent/settings['gcopter_build']).resolve()))))
    initial=np.stack([task['start'],task['velocity'],task['acceleration']],axis=1)
    terminal=np.zeros((3,3));terminal[:,0]=task['goal']
    terminal[:,1]=task.get('terminal_velocity',[0.,0.,0.])
    terminal[:,2]=task.get('terminal_acceleration',[0.,0.,0.])
    def write_boundary(filename, final):
        path = folder / filename
        payload = dict(initial_pva=initial.tolist(), terminal_pva=final.tolist(),
                       desired_speed_mps=task['speed'], speed_limit_mps=speed_limit_mps)
        if 'fixed_axis' in config:
            payload['direction_world'] = task['direction']
        path.write_text(json.dumps(payload))
        return str(path)
    boundary = write_boundary('boundary.json', terminal)
    band=next(i for i,(lo,hi) in enumerate(config['quota']['speed_bands_mps']) if lo<=task['speed']<=hi)
    requests = [(frontend, 0) for frontend in frontends]
    if side_gate is not None:
        frontends_by_side = config['pilot'].get('side_grid_frontends', ['grid_shortest'])
        if not frontends_by_side or any(f not in ('grid_shortest', 'grid_clearance', 'grid_forward_clearance') for f in frontends_by_side):
            raise ValueError('Side-constrained proposals require a grid frontend.')
        requests = [(f, side) for f in frontends_by_side for side in (1, -1)] + requests
    proposals = [(frontend, side, boundary) for frontend, side in requests]
    if side_gate is not None and 'fixed_axis' in config and config['pilot'].get('try_cruise_boundary', False):
        cruise = terminal.copy()
        cruise[:, 1] = task['speed'] * np.asarray(task['direction'])
        if not np.array_equal(cruise[:, 1], terminal[:, 1]):
            moving = write_boundary('boundary-cruise.json', cruise)
            proposals.extend((f, side, moving) for f, side in requests if side)
    base_count = len(proposals)
    requests = [(frontend, side, bound, None) for frontend, side, bound in proposals]
    requests.extend(('opening_minco' if 'section' in p else 'side_passage_minco', p['side'], boundary, p)
                    for p in passages)
    jobs=[]
    for attempt, (frontend, side, boundary_path, passage) in enumerate(requests):
        arguments = dict(
            config_path=str(config_path), scene_path=str(scene_file), output=str(folder/f'route-{attempt}.json'),
            map_index=map_index, band_index=band, route_index=request_index*base_count+attempt,
            boundary_path=boundary_path, frontend=frontend)
        if side:
            arguments.update(side_gate=asdict(side_gate), side=side)
        if passage is not None:
            arguments['passage'] = passage
            if 'section' in passage:
                arguments.update(side_gate=passage['section'], side=side)
        jobs.append(dict(attempt=attempt, log=str(folder/f'route-{attempt}.log'), arguments=arguments))
    manifest=folder/'planning-batch.json'
    attempts_file=folder/'attempts.json'
    native_seed=int(np.random.default_rng(np.random.SeedSequence(
        [config['maps']['seed'],map_index,band,request_index])).integers(1,2**31-1))
    manifest.write_text(json.dumps(dict(native_seed=native_seed,jobs=jobs,attempts_file=str(attempts_file))))
    started=time.monotonic()
    command = [sys.executable, '-u', str(Path(__file__).resolve().parents[1]/'minco_route_task.py')]
    timeout = settings['route_timeout_s'] * (len(jobs) + len(passages))
    preload_started = False
    with (folder/'planning-batch.log').open('w') as log:
        if config['pilot'].get('preload_native_worker', False):
            from .native_worker import run_preloaded_batch
            preload_started = bool(run_preloaded_batch(command, environment, log, manifest, timeout,
                                                        sync_outputs=not map_will_sync(folder)))
        else:
            subprocess.run([*command, '--batch', str(manifest)], env=environment, stdout=log,
                           stderr=subprocess.STDOUT, timeout=timeout, check=True)
    wall=time.monotonic()-started
    attempts=json.loads(attempts_file.read_text())
    if len(attempts)!=len(jobs):
        raise RuntimeError('Incomplete expert planning batch; inspect planning-batch.log')
    # Account for imports/process lifetime exactly once, separate from route work.
    (folder/'planning-timing.json').write_text(json.dumps(dict(
        wall_s=wall,route_work_s=sum(a['wall_s'] for a in attempts),process_count=1,
        preload_worker_started=preload_started)))
    candidates=[]
    for job, attempt in zip(jobs,attempts):
        if attempt['return_code']==0:
            route_path=Path(job['arguments']['output'])
            candidate=route_candidate(json.loads(route_path.read_text()),sample_period_s)
            candidate.update(frontend=attempt['frontend'],source_file=str(route_path))
            if 'passage' in job['arguments']:
                candidate['passage'] = job['arguments']['passage']
            candidates.append(candidate)
    return candidates,attempts
