"""Collect and export bounded recursive trees across the local map templates."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from functools import partial
import json
import multiprocessing
from pathlib import Path
import signal
import time
import tomllib

import numpy as np

from microfly.artifacts import save_json
from tools.expert_posttraining.configuration import require_storage
from .collect import SceneSamplingExhausted
from .export import commit_map
from .recursive import collect
from .workflow import absolute_collection, write_config
from .axis_mix import balanced_observations
from .planar_coverage import root_record


def index_fixed_axis(destination, sequences, policy, seed, *, target=None):
    return balanced_observations(destination, sequences, policy['training_mix'], seed,
                                 ('category', 'scene_id', 'root_id'), target=target,
                                 planar=any('root_pattern' in r for r in sequences))


def apply_fixed_axis_policy(collection, policy):
    collection['fixed_axis'] = policy['fixed_axis']
    for section in ('quota', 'pilot', 'quality', 'rendering', 'local_collection', 'crossing',
                    'candidate_selection', 'scene_modules'):
        if section in policy:
            collection.setdefault(section, {}).update(policy[section])


def write_collection_config(root, seed, cache, collection, policy, observation_count):
    from .prefix_rendering import LAYOUT
    dataset = root/'dataset'
    apply_fixed_axis_policy(collection, policy)
    collection['dataset'].update(output=str(dataset), training_labels=observation_count, visual_history_layout=LAYOUT)
    collection['quota']['families'] = {'local': observation_count}
    collection['maps']['seed'] = seed
    collection['cache'].update(cache)
    write_config(dataset/'collection.toml', collection)


def collect_map(index, root_speeds, *, args, templates, root, fixed_axis, stage, recoveries, pool=None,
                local_nodes=False, after_routes=None, root_schedule=None):
    routes_only = stage == 'routes'
    maps, n = args.maps_per_template * len(templates), len(root_speeds)
    template = templates[index % len(templates)]
    stop = getattr(args, 'stop_file', None) or root/'STOP'
    for retry in range(recoveries+1):
        if stop.exists():
            raise InterruptedError('Collection paused')
        seed = args.seed + index + maps*retry
        name = f'{template.stem.removeprefix("recursive-paired-")}-{index:02d}-{seed}'
        directory = root/'trees'/name
        f = root/'configs'/f'{name}.toml'
        c = absolute_collection(template)
        c['dataset']['output'] = str(directory)
        c['dataset']['collection_stage'] = stage
        c['local_collection'].update(seed=seed, task_seed=seed)
        c['maps']['seed'] = seed
        c['retarget']['enabled'] = False
        c['candidate_selection']['distinct_labels_only'] = True
        if fixed_axis is None:
            c['local_collection']['avoid_fraction'] = 1.
            c['recursive_collection'] = dict(max_nodes=c['recursive_collection']['max_nodes'],
                execution_fraction=args.execution_fraction, arrival_radius_m=c['recursive_collection']['arrival_radius_m'])
        else:
            apply_fixed_axis_policy(c, fixed_axis)
            c['recursive_collection']['balance_visit_categories'] = False
        c['recursive_collection'].update(root_tasks=n, root_speeds_mps=root_speeds.tolist(),
                                         max_depth=args.max_depth, workers=args.workers)
        if root_schedule is not None:
            c['recursive_collection']['root_requests'] = root_schedule[index]
            if all(task.get('environment') == 'empty' for task in root_schedule[index]):
                c['local_collection']['obstacle_count'] = [0, 0]
        write_config(f,c)
        if args.resume_maps and (directory/'placement-rejection.json').is_file():
            continue
        try:
            tree = directory/'tree.json'
            if not (args.resume_maps and tree.is_file() and json.loads(tree.read_text())['status'] == 'complete'):
                if args.resume_maps and directory.exists():
                    unfinished = root/'interrupted'/name/str(time.time_ns())
                    unfinished.parent.mkdir(parents=True, exist_ok=True)
                    directory.rename(unfinished)
                tree = collect(f, executor=pool, local_nodes=local_nodes, stopped=stop.exists,
                               group_node_writes=getattr(args, 'group_node_writes', False))
        except SceneSamplingExhausted as error:
            save_json(directory/'placement-rejection.json', dict(reason=str(error)))
            continue
        data = json.loads(tree.read_text())
        if data['status'] != 'complete':
            raise InterruptedError('Collection paused')
        if routes_only:
            record = dict(id=name, template=template.stem, tree=str(tree), config=str(f), roots=n,
                          nodes=len(data['nodes']), route_states=sum(bool(node['routes']) for node in data['nodes']),
                          routes=data['selected_routes'], elapsed_s=data['elapsed_s'])
            if after_routes is not None:
                after_routes(record)
            return record, []
        limits = {'avoid': len(data['nodes'])} if fixed_axis is None else None
        sequences = commit_map(directory, root/'dataset', name, limits,
            c['dataset']['horizon_s'], c['dataset']['trajectory_sample_count'], c['quality'],
            axis_policy=c.get('fixed_axis'))
        if len(sequences) != sum(node['selected_count']>0 for node in data['nodes']):
            raise ValueError(f'Incomplete obstacle-source export in {name}')
        return dict(id=name, template=template.stem, tree=str(tree), config=str(f), roots=n,
                    nodes=len(data['nodes']), labels=data['selected_labels'], elapsed_s=data['elapsed_s']), sequences
    if args.allow_rejected_maps and routes_only:
        return None, []
    raise RuntimeError(f'Map placement exhausted for {template} index {index}')


def collect_logged_map(job, log_path, index, speeds):
    with log_path.open('a', buffering=1) as log, redirect_stdout(log):
        return job(index, speeds)


def run(args, *, after_routes=None, map_pool=None, maps_queued=None):
    workflow = tomllib.loads(args.workflow.read_text())
    fixed_axis = tomllib.loads(args.fixed_axis.read_text()) if args.fixed_axis else None
    stage = args.stage or ('routes' if fixed_axis is not None else 'combined')
    routes_only = stage == 'routes'
    if routes_only and fixed_axis is None:
        raise ValueError('Independent full-route collection requires a fixed-axis policy.')
    sampling = workflow['sampling']
    templates = [args.workflow.parent/t for t in sampling['templates']]
    collection = absolute_collection(templates[0])
    prefix = args.execution_prefix_s
    if prefix is not None and fixed_axis is None:
        raise ValueError('The execution prefix requires fixed-axis data.')
    if fixed_axis is not None:
        if prefix is None:
            prefix = workflow['labels']['execution_prefix_s']
        if not 0 < prefix <= collection['dataset']['horizon_s']:
            raise ValueError('The execution prefix must lie within the expert trajectory horizon.')
        fixed_axis['fixed_axis']['execution_prefix_s'] = prefix
        apply_fixed_axis_policy(collection, fixed_axis)
    maps = args.maps_per_template * len(templates)
    n = sampling['roots_per_map']
    speeds = np.linspace(*collection['quota']['speed_bands_mps'][0], maps*n).reshape(n, maps)
    rng = np.random.default_rng(args.seed)
    for band in speeds:
        rng.shuffle(band)
    if fixed_axis and fixed_axis['fixed_axis'].get('rotate_root_speed_bands'):
        offset = int(rng.integers(n))
        for i in range(maps):
            speeds[:, i] = np.roll(speeds[:, i], (offset + i) % n)
    root_schedule = None
    if getattr(args, 'root_schedule', None):
        root_schedule = json.loads(args.root_schedule.read_text())
    elif fixed_axis and 'root_schedule' in fixed_axis:
        from .planar_modules import balanced_root_schedule
        root_schedule = balanced_root_schedule(fixed_axis, len(templates), args.maps_per_template, args.seed)
    if root_schedule is not None:
        if len(root_schedule)!=maps or any(len(row)!=n for row in root_schedule):
            raise ValueError(f'The root schedule must have {maps} maps and {n} tasks per map.')
        speeds = np.asarray([[r['speed_mps'] for r in row] for row in root_schedule], dtype=float).T
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    require_storage(collection, root)
    if (root/'batch.json').exists() or (root/'routes-batch.json').exists():
        raise FileExistsError(f'Collection already committed at {root}')
    started = time.monotonic()
    records, sequences, rejected_indices = [], [], []
    map_workers = getattr(args, 'map_workers', None)
    job = partial(collect_map, args=args, templates=templates, root=root, fixed_axis=fixed_axis,
                  stage=stage, recoveries=workflow['run']['maximum_map_recoveries'], after_routes=after_routes,
                  root_schedule=root_schedule)
    with ExitStack() as resources:
        pool = map_pool
        if pool is None:
            pool = resources.enter_context(ProcessPoolExecutor(max_workers=map_workers or args.workers,
                                                mp_context=multiprocessing.get_context('spawn')))
        if map_workers:
            map_job = partial(job, local_nodes=True)
            if getattr(args, 'map_log', None):
                args.map_log.parent.mkdir(parents=True, exist_ok=True)
                map_job = partial(collect_logged_map, map_job, args.map_log)
            results = pool.map(map_job, range(maps), speeds.T)
        else:
            coordinators = resources.enter_context(ThreadPoolExecutor(sampling['maps_in_flight']))
            results = coordinators.map(partial(job, pool=pool), range(maps), speeds.T)
        if maps_queued is not None:
            maps_queued()
        for index, (record, rows) in enumerate(results):
            if record is None:
                rejected_indices.append(index)
                print(json.dumps(dict(map_rejected=index, reason='placement_exhausted')), flush=True)
                continue
            records.append(record)
            sequences.extend(rows)
            print(json.dumps(dict(map_complete=record['id'], **({'routes':record['routes']} if routes_only
                                  else {'observations':len(rows)}))), flush=True)
    if routes_only:
        if not records:
            raise RuntimeError('No map in the route batch admitted a feasible root set.')
        unplaced = []
        if root_schedule is not None and fixed_axis.get('scene_modules', {}).get('layout') == 'planar':
            for index in rejected_indices:
                slot = f'unplaced-{args.seed}-{index}'
                unplaced.extend(root_record(slot, j, request, placed=False)
                                for j, request in enumerate(root_schedule[index]))
        save_json(root/'routes-batch.json', dict(stage='routes', maps=records, workers=map_workers or args.workers,
            parallel_unit='map' if map_workers else 'node', map_labels=after_routes is not None,
            seed=args.seed, split=args.split, workflow=str(args.workflow.resolve()), policy=fixed_axis,
            execution_prefix_s=prefix, route_states=sum(r['route_states'] for r in records),
            routes=sum(r['routes'] for r in records), wall_s=time.monotonic()-started,
            rejected_map_indices=rejected_indices, unplaced_roots=unplaced))
        return
    if len({r['id'] for r in sequences}) != len(sequences):
        raise ValueError('Repeated observation IDs')
    summary = dict(maps=records, workers=args.workers, seed=args.seed,
        observations=len(sequences), labels=sum(r['labels'] for r in records))
    if fixed_axis is not None:
        summary['training_mix'], sequences = index_fixed_axis(root/'dataset', sequences, fixed_axis, args.seed)
        write_collection_config(root, args.seed, workflow['cache'], collection, fixed_axis, len(sequences))
    else:
        summary['categories'] = dict(Counter(r['category'] for r in sequences))
    save_json(root/'dataset'/'manifest.json', dict(sequences=sequences,
              splits={args.split: sorted({r['scene_id'] for r in sequences})}))
    summary['wall_s'] = time.monotonic() - started
    save_json(root/'batch.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--maps-per-template',type=int,required=True)
    parser.add_argument('--workers',type=int,required=True)
    parser.add_argument('--max-depth',type=int,required=True)
    parser.add_argument('--map-workers', type=int, help='Parallelize over entire independent maps.')
    parser.add_argument('--root-schedule', type=Path, help='JSON list of per-map root tasks for a stratified pilot.')
    parser.add_argument('--label-output', type=Path, help='Cut each completed route tree in its map worker.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--execution-fraction', type=float)
    mode.add_argument('--fixed-axis', type=Path)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--split', choices=('train', 'test'), default='train')
    parser.add_argument('--stage', choices=('routes', 'combined'),
                        help='Fixed-axis batches default to full routes. Use combined for the earlier inline label workflow.')
    parser.add_argument('--resume-maps', action='store_true', help='Reuse committed maps when resuming a batch.')
    parser.add_argument('--allow-rejected-maps', action='store_true',
                        help='For observation quotas, record exhausted map placements and admit the other maps.')
    parser.add_argument('--execution-prefix-s', type=float,
                        help='Physical handoff time used for turn visits and prefix diagnostics. Defaults to workflow labels.execution_prefix_s.')
    args = parser.parse_args()
    if args.map_workers is not None and args.map_workers < 1:
        parser.error('--map-workers must be positive')
    if args.label_output and (not args.map_workers or not args.fixed_axis or args.stage == 'combined'):
        parser.error('--label-output requires fixed-axis routes and --map-workers')
    if args.resume_maps:
        args.output.mkdir(parents=True, exist_ok=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: (args.output/'STOP').touch())
    if args.label_output:
        from .cut_fixed_axis_labels import run as cut_routes
        cut_routes(args.output, args.label_output, collect_routes=partial(run, args))
    else:
        run(args)
