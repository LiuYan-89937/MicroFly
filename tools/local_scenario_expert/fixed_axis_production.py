"""Collect fixed-axis observations in restartable shards and train from one exact, map-disjoint split."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from copy import deepcopy
import fcntl
from functools import partial
from multiprocessing import get_context
import os
from pathlib import Path
import signal
from statistics import median
import sys
from threading import Event
import tomllib
import numpy as np

from microfly.artifacts import save_json
from tools.expert_posttraining.configuration import require_storage
from .axis_mix import available_groups, observation_quotas
from .axis_recovery import MOTION_CONTRACT
from .sampling_grid import SamplingGrid
from .passage_batch import index_fixed_axis, write_collection_config, run as collect_routes
from .planar_coverage import coverage_report
from .workflow import Workflow, absolute_collection, read, write_config


def freeze_indoor_camera(config_directory, indoor, output):
    """Bind the sensor response before rendering; previously collected routes only depend on room geometry."""
    geometry = read((config_directory/indoor['visibility_profile']).resolve(strict=True))
    bundle = dict(geometry)
    if 'observation_profile' in indoor:
        response = read((config_directory/indoor['observation_profile']).resolve(strict=True))
        if (any(response[key] != geometry[key] for key in ('sensor', 'near_m', 'far_m'))
                or set(response['profiles']) != {p['flight'] for p in geometry['profiles']}):
            raise ValueError('Room calibration and sensor response have different flights or optical range.')
        bundle['observation_model'] = response
    frozen = output/'spec/indoor-visibility.json'
    if frozen.exists():
        previous = read(frozen)
        if previous == bundle:
            return frozen, bundle
        if previous != geometry or any((output/split/'dataset').exists() for split in ('train', 'test')):
            raise ValueError('Cannot change committed D430 geometry or an observation model once split rendering is prepared.')
    save_json(frozen, bundle)
    return frozen, bundle


def freeze_configuration(path, spec, output):
    base = (path.parent/spec['workflow']).resolve(strict=True)
    workflow = tomllib.loads(base.read_text())
    directory = output/'spec'
    for entry in workflow['sampling']['templates']:
        template_config = absolute_collection(base.parent/entry)
        if 'visit_spacing_m' in spec:
            template_config['recursive_collection']['visit_spacing_m'] = spec['visit_spacing_m']
        write_config(directory/entry, template_config)
    policy = tomllib.loads((path.parent/spec['policy']).read_text())
    if 'perturbation_bank' in spec:
        policy['fixed_axis']['perturbation'] = dict(bank=str((path.parent/spec['perturbation_bank']).resolve(strict=True)))
    if 'indoor' in spec:
        frozen, calibration = freeze_indoor_camera(path.parent, spec['indoor'], output)
        ranges = [profile['upper_measured_p50_p90_m'] for profile in calibration['profiles']]
        policy['scene_modules']['room_padding_m'] = [median(values) for values in zip(*ranges, strict=True)]
        if 'wall_outset_m' in spec['indoor']:
            policy['scene_modules']['wall_outset_m'] = spec['indoor']['wall_outset_m']
        policy['scene_modules']['overhead_returns_above_camera_m'] = [
            profile['overhead_return_above_camera_m'] for profile in calibration['profiles']]
        policy['scene_modules']['optical_origin_body_z_m'] = calibration['optical_origin_body_z_m']
        policy['rendering'].update(indoor_visibility=str(frozen), depth_encoding=spec['indoor']['depth_encoding'])
        policy['root_schedule'] = spec['root_schedule']
    write_config(directory/'policy.toml', policy)
    workflow['run']['output'] = str(output)
    workflow['production'] = dict(spec['splits'], train_observations=spec['train_observations'])
    workflow['supervision'] = {
        name: str((path.parent / spec['supervision'][name]).resolve(strict=True))
        for name in ('trajectory', 'scoring')
    }
    workflow['fixed_axis_job'] = dict(maps_per_template=spec['maps_per_template'],
                                      max_depth=spec['max_depth'], flyvis=spec['flyvis'])
    if 'indoor' in spec:
        workflow['fixed_axis_job']['collection_execution'] = spec['collection_execution']
    effective = directory/'workflow.toml'
    write_config(effective, workflow)
    return effective


class FixedAxisProduction(Workflow):
    def __init__(self, path, production_config):
        super().__init__(path)
        self.production_config = production_config
        self.job = self.settings['fixed_axis_job']
        self.policy_file = path.parent/'policy.toml'
        self.policy = tomllib.loads(self.policy_file.read_text())
        self.policy['fixed_axis']['execution_prefix_s'] = self.settings['labels']['execution_prefix_s']
        spec = tomllib.loads(production_config.read_text())
        self.observation_attitude = spec.get('observation_attitude')
        frame_spec = path.parent/'observation-attitude.toml'
        if self.observation_attitude is not None:
            write_config(frame_spec, self.observation_attitude)
        elif frame_spec.exists():
            raise ValueError(f'Production configuration is missing its saved observation attitude: {frame_spec}')
        self.split_mix = spec.get('training_mix', self.policy['training_mix'])
        self.quotas = observation_quotas(self.split_mix)
        if isinstance(self.quotas, SamplingGrid):
            from .perturbations import load_bank
            _, _, calibrated_centers, _ = load_bank(self.policy['fixed_axis']['perturbation']['bank'])
            if (not np.array_equal(self.quotas.centers, calibrated_centers)
                    or sum(map(sum, self.split_mix['speed_motion_grid']['counts'])) != spec['train_observations']):
                raise ValueError('Calibrated speed bins and observation quotas must match the production split.')
        self.balance_straight_roots = spec.get('balance_straight_roots', False)
        self.straight_camera = None
        if self.observation_attitude is not None or isinstance(self.quotas, SamplingGrid) or 'visible_straight' in self.quotas:
            self.straight_camera = read(Path(self.policy['rendering']['indoor_visibility']))['observation_model']
        self.counts = {}
        self.cache_settings = dict(self.settings['cache'])
        execution = self.job.get('collection_execution')
        if execution is None:
            execution = tomllib.loads(self.production_config.read_text()).get('collection_execution', {})
        self.map_workers = execution.get('map_workers', self.settings['sampling']['workers'])
        self.group_node_writes = False

    def publish(self, status='running', **values):
        super().publish(status, observations=self.counts, **values)

    def execute(self, module, arguments):
        command = [sys.executable, '-u', '-m', f'tools.local_scenario_expert.{module}', *map(str, arguments)]
        with self.process(command) as child:
            self.await_worker(child)

    def configure_cache(self):
        flyvis = self.job['flyvis']
        workers, threads = flyvis['workers'], flyvis['threads_per_worker']
        if any(type(value) is not int or value < 1 for value in (workers, threads)):
            raise ValueError('FlyVis workers and threads_per_worker must be positive integers.')
        self.cache_workers = workers
        self.cache_settings['cpu_threads'] = workers * threads
        write_config(self.output/'flyvis.toml', dict(workers=workers, cache=self.cache_settings))

    def shard_location(self, split, index):
        production = self.settings['production']
        maps = self.job['maps_per_template'] * len(self.template_paths)
        stride = maps * (1 + self.settings['run']['maximum_map_recoveries'])
        seed = production[f'{split}_seed'] + index * stride
        if split == 'train' and seed + stride > production['test_seed']:
            raise ValueError('Training would enter the reserved test seed range.')
        return self.output/split/'shards'/f'{index:05d}', seed

    def schedule_shard(self, directory, seed, available):
        """Allocate each new map to the least-filled motion quota, retaining its speed and height slots."""
        from .planar_modules import balanced_root_schedule
        schedule = directory/'root-schedule.json'
        if not self.balance_straight_roots or schedule.exists() or (directory/'routes/configs').exists():
            return
        if isinstance(self.quotas, SamplingGrid):
            save_json(schedule, self.quotas.schedule(self.policy, self.templates, self.job['maps_per_template'],
                                                    seed, available))
            return
        requests = balanced_root_schedule(self.policy, len(self.template_paths), self.job['maps_per_template'], seed)
        projected = Counter(available)
        for index in np.random.default_rng(seed).permutation(len(requests)):
            kind = min(self.quotas, key=lambda k: projected[k] / self.quotas[k])
            if kind in ('empty_straight', 'visible_straight'):
                environment = 'empty' if kind == 'empty_straight' else 'obstacles'
                tasks = requests[index]
                requests[index] = [dict(pattern='straight', environment=environment,
                                        speed_mps=task['speed_mps'], height_agl_m=task['height_agl_m']) for task in tasks]
            template = self.templates[index % len(self.templates)]
            projected[kind] += template['recursive_collection']['max_nodes']
        save_json(schedule, requests)

    def collect_shard(self, directory, split, seed, *, map_pool=None, maps_queued=None, defer_mix=True):
        from .cut_fixed_axis_labels import run as cut_routes

        routes = directory/'routes'
        supervision = directory/'supervision'
        commit = routes/'routes-batch.json'
        cut = supervision/'label-cut.json'
        cut_status = read(cut) if cut.is_file() else {}
        needs_motion = (isinstance(self.quotas, SamplingGrid) or 'natural_recovery' in self.quotas
                        ) and cut_status.get('motion_contract') != MOTION_CONTRACT
        selection = dict(deferred=defer_mix, training_mix=self.split_mix)
        previous_selection = cut_status.get('selection')
        reindex = previous_selection != selection and (previous_selection is not None or not defer_mix)
        if cut_status.get('stage') != 'labels' or needs_motion or reindex:
            args = argparse.Namespace(workflow=self.path, fixed_axis=self.policy_file, stage='routes',
                maps_per_template=self.job['maps_per_template'], max_depth=self.job['max_depth'],
                workers=self.settings['sampling']['workers'], map_workers=self.map_workers, seed=seed,
                split=split, output=routes, execution_prefix_s=None, resume_maps=True, allow_rejected_maps=True,
                stop_file=self.stop, map_log=self.output/'logs'/split/f'{directory.name}-collect.log')
            args.group_node_writes = self.group_node_writes
            schedule = directory/'root-schedule.json'
            args.root_schedule = schedule if schedule.exists() else None
            cut_routes(routes, supervision, map_pool=map_pool,
                       collect_routes=partial(collect_routes, args, map_pool=map_pool, maps_queued=maps_queued),
                       defer_mix=defer_mix, training_mix=self.split_mix)
        batch = read(commit)
        if batch['seed'] != seed or batch['split'] != split or batch['policy'] != self.policy:
            raise ValueError(f'Route shard identity differs at {directory}')
        cut_report = read(cut)
        if cut_report['stage'] != 'labels' or cut_report['source'] != str(routes):
            raise ValueError(f'Supervision shard did not commit at {directory}')
        if self.observation_attitude is not None:
            from .observation_frame import prepare_shard
            framed = prepare_shard(directory, batch, self.observation_attitude, self.straight_camera,
                                   self.quotas, pool=map_pool, group_writes=self.group_node_writes)
            return framed['available_by_quota']
        if self.straight_camera is not None:
            from .straight_environment import classify_shard
            return classify_shard(supervision, self.straight_camera, self.quotas)['available_by_quota']
        return cut_report['training_mix']['available_by_quota']

    def collect_shards(self, root, split, target):
        """Queue the next shard on the same map workers and commit receipts in seed order."""
        upper_bound = self.job['maps_per_template'] * sum(
            cfg['recursive_collection']['max_nodes'] for cfg in self.templates)
        poll = self.settings['run']['poll_s']
        directories, pending = [], deque()
        available = Counter()
        group_size = sum(self.quotas.values())
        targets = {k: target // group_size * v for k, v in self.quotas.items()}

        def progress():
            balanced = min(target, group_size * available_groups(available, self.quotas))
            admitted = sum(min(available[k], n) for k, n in targets.items())
            return dict(admitted=admitted, balanced=balanced, target=target, shards=len(directories),
                        available_by_quota=dict(available), target_by_quota=targets,
                        observation_attitude=self.observation_attitude)

        def outstanding():
            return sum(max(0, n - available[k]) for k, n in targets.items())

        with ProcessPoolExecutor(self.map_workers, mp_context=get_context('spawn')) as maps, \
                ThreadPoolExecutor(2) as writers:
            while outstanding():
                self.check_stop()
                directory, seed = self.shard_location(split, len(directories))
                receipt = directory/'supervision/label-cut.json'
                if not receipt.is_file() or read(receipt)['stage'] != 'labels':
                    break
                if self.observation_attitude is not None:
                    self.stage = f'{split}/{directory.name}-observation-frame'
                    self.counts[split] = progress()
                    self.publish(observation_attitude=self.observation_attitude)
                available.update(self.collect_shard(directory, split, seed, map_pool=maps))
                directories.append(directory)
            self.counts[split] = progress()
            while outstanding():
                self.check_stop()
                # Queue one successor only if the current shard alone cannot fill the split.
                while not pending or (len(pending) == 1 and outstanding() > upper_bound):
                    require_storage(self.templates[0], root)
                    directory, seed = self.shard_location(split, len(directories) + len(pending))
                    self.schedule_shard(directory, seed, available)
                    queued = Event()
                    future = writers.submit(self.collect_shard, directory, split, seed, map_pool=maps,
                                            maps_queued=queued.set)
                    future.add_done_callback(lambda _, event=queued: event.set())
                    pending.append((directory, future))
                    # Enqueue all of the earlier shard's maps first, including after a resume.
                    while not queued.wait(poll):
                        self.check_stop()
                    if future.done():
                        future.result()
                directory, future = pending[0]
                self.stage = f'{split}/{directory.name}-collect'
                self.publish(scheduler='shared_map_pool', map_workers=self.map_workers,
                             group_node_writes=self.group_node_writes,
                             active_shards=[p.name for p, _ in pending],
                             log=str(self.output/'logs'/split/f'{directory.name}-collect.log'))
                while not future.done():
                    wait((future,), timeout=poll)
                    self.check_stop()
                available.update(future.result())
                directories.append(directory)
                pending.popleft()
                self.counts[split] = progress()
                save_json(root/'collection-status.json', dict(status='collecting', **self.counts[split]))
        return directories

    def merge(self, root, split, target, seed, directories):
        dataset = root/'dataset'
        maps = dataset/'maps'
        maps.mkdir(parents=True, exist_ok=True)
        rows, seen_scenes, roots = [], set(), []
        for directory in directories:
            raw = directory/'supervision'
            source = raw/'dataset'
            coverage = raw/'coverage.json'
            if coverage.exists():
                shard_roots = read(coverage)['roots']
                roots.extend(shard_roots)
            if self.observation_attitude is not None:
                source = directory/'observation-frame'
                batch = read(directory/'routes/routes-batch.json')
                sequences = [row for scene in batch['maps']
                             for row in read(source/'maps'/scene['id']/'label-cut.json')['rows']]
            elif coverage.exists():
                placed_scenes = dict.fromkeys(r['scene_id'] for r in shard_roots if r['placed'])
                # Apply the split quotas once to all admitted windows, including ones omitted by a shard index.
                sequences = [row for scene in placed_scenes
                             for row in read(source/'maps'/scene/'label-cut.json')['rows']]
            else:
                sequences = read(source/'manifest.json')['sequences']
            if self.straight_camera is not None and self.observation_attitude is None:
                kinds = read(source.parent/'straight-environments.json')['straight_environments']
                for row in sequences:
                    if row['id'] in kinds:
                        row['straight_environment'] = kinds[row['id']]
            scenes = {row['scene_id'] for row in sequences}
            if seen_scenes & scenes:
                raise ValueError('A scene occurred in two route shards.')
            seen_scenes.update(scenes)
            for scene in scenes:
                original = (source/'maps'/scene).resolve(strict=True)
                link = maps/scene
                if not link.is_symlink():
                    link.symlink_to(original, target_is_directory=True)
                if link.resolve(strict=True) != original:
                    raise ValueError(f'Published scene source changed: {scene}')
            rows.extend(sequences)
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError('Repeated observation identifier across shards.')
        if split == 'test':
            train = read(self.output/'train/dataset/manifest.json')['splits']['train']
            train_seeds = {scene.rsplit('-', 1)[1] for scene in train}
            if any(scene.rsplit('-', 1)[1] in train_seeds for scene in seen_scenes):
                raise ValueError('Train and test share a map seed.')
        summary, selected = index_fixed_axis(dataset, rows, dict(self.policy, training_mix=self.split_mix),
                                             seed, target=target)
        if roots:
            save_json(root/'coverage.json', coverage_report(roots, selected))
        ids = sorted({row['scene_id'] for row in selected})
        save_json(dataset/'manifest.json', dict(sequences=selected, splits={split: ids}))
        save_json(root/'collection-status.json', dict(status='complete', maps=len(ids), shards=len(directories),
                                                       observation_attitude=self.observation_attitude, **summary))

    def collect_split(self, split):
        spec = self.settings['production']
        target, seed = spec[f'{split}_observations'], spec[f'{split}_seed']
        group = sum(self.quotas.values())
        if target <= 0 or target % group:
            raise ValueError(f'{split} quota must contain complete observation groups.')
        root = self.output/split
        root.mkdir(exist_ok=True)
        status = root/'collection-status.json'
        previous = read(status) if status.exists() else {}
        if self.observation_attitude is not None and previous.get('observation_attitude') != self.observation_attitude:
            dataset = root/'dataset'
            if (dataset/'collection.toml').exists():
                raise ValueError('A rendered split must keep its original observation frame.')
            if dataset.exists():
                dataset.rename(root/'route-index-before-reframing')
            previous = dict(status='reframing', observation_attitude=self.observation_attitude)
            save_json(status, previous)
        if previous.get('status') != 'complete' or previous.get('observation_attitude') != self.observation_attitude:
            directories = self.collect_shards(root, split, target)
            self.stage = f'{split}-merge'
            self.publish()
            self.merge(root, split, target, seed, directories)
        receipt = read(status)
        categories = {k: target // group * v for k, v in self.quotas.items()}
        if receipt['observations'] != target or any(receipt[f'{k}_observations'] != n for k,n in categories.items()):
            raise ValueError(f'{split} collection does not have its requested quota.')
        self.counts[split] = dict(admitted=target, target=target, shards=receipt['shards'], target_by_quota=categories)
        return root

    def prepare_split(self, split):
        root = self.collect_split(split)
        target = self.settings['production'][f'{split}_observations']
        dataset = root/'dataset'
        # Bind the depth recipe to the same exposure frame already used for the labels.
        policy = deepcopy(self.policy)
        spec = tomllib.loads(self.production_config.read_text())
        policy.setdefault('rendering', {}).update(spec.get('depth_rendering', {}))
        settings = deepcopy(self.templates[0])
        if self.observation_attitude is not None:
            settings.update(attitude=self.observation_attitude, observation_attitude=self.observation_attitude)
        settings['dataset']['collection_stage'] = 'labels'
        seed = self.settings['production'][f'{split}_seed']
        count = len(read(dataset/'manifest.json')['sequences'])
        write_collection_config(root, seed, self.cache_settings, settings, policy, count)
        collection = dataset/'collection.toml'
        markers = dict(render='rendering-stage.json', cache='cache/status.json', audit='audit.json')
        for stage, marker in markers.items():
            self.check_stop()
            path = dataset/marker
            if path.exists() and read(path)['status'] == 'complete':
                continue
            require_storage(self.templates[0], dataset)
            self.stage = f'{split}-{stage}'
            args = ['--stage', stage, '--collection', str(collection)]
            if stage == 'cache':
                args += ['--cache-workers', str(self.cache_workers)]
            self.child('tools.local_scenario_expert.workflow', self.path, extra=args)
            if read(path)['status'] != 'complete':
                raise RuntimeError(f'{split} {stage} did not commit.')
        audit = read(dataset/'audit.json')
        if not audit['passed'] or audit['observations'] != target:
            raise ValueError(f'{split} audit did not pass with its full quota.')
        return collection

    def supervised_config(self, name, collection, map_ids):
        template = Path(self.settings['supervision'][name])
        settings = tomllib.loads(template.read_text())
        if settings['training']['stage'] != name:
            raise ValueError(f'{template} must declare the {name} training stage.')
        settings['sources']['collection_config'] = str(collection)
        settings['data']['train_map_indices'] = map_ids
        settings['run']['output'] = str(self.output / name)
        if name == 'scoring':
            selected = Path(settings['sources']['trajectory_checkpoint']).name
            checkpoint = self.output / 'trajectory' / 'checkpoints' / selected
            settings['sources']['trajectory_checkpoint'] = str(checkpoint.resolve(strict=True))
        target = self.output / f'{name}.toml'
        write_config(target, settings)
        return target

    def run(self):
        self.configure_cache()
        collection = self.prepare_split('train')
        manifest = read(collection.parent / 'manifest.json')
        map_ids = sorted({int(row['scene_id'].rsplit('-', 1)[1]) for row in manifest['sequences']})
        trajectory = self.supervised_config('trajectory', collection, map_ids)
        self.train_and_validate('trajectory', trajectory, lambda: self.prepare_split('test'))
        scoring = self.supervised_config('scoring', collection, map_ids)
        self.train_and_validate('scoring', scoring, lambda: self.output / 'test/dataset/collection.toml')
        self.publish('complete', supervised_stages=['trajectory', 'scoring'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--map-workers', type=int,
                        help='Concurrent map workers for this execution, including a resumed collection.')
    parser.add_argument('--group-node-writes', action='store_true',
                        help='On macOS, synchronize node artifacts together before committing each map.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Freeze configuration without starting any stage.')
    mode.add_argument('--collect-training-only', action='store_true',
                      help='Collect the full training split, publish the exact quotas, then stop.')
    mode.add_argument('--prepare-training-data', action='store_true',
                      help='Collect, render, cache and verify the training split, then stop with the dataset ready.')
    mode.add_argument('--prepare-after-collection', action='store_true',
                      help='Wait for the active collector, then render, cache and verify its completed training split.')
    mode.add_argument('--first-shard-only', action='store_true',
                      help='Collect and index the first training shard for review, then stop before rendering.')
    args = parser.parse_args()
    if args.map_workers is not None and args.map_workers < 1:
        parser.error('--map-workers must be positive.')
    path = args.config.resolve(strict=True)
    spec = tomllib.loads(path.read_text())
    output = (path.parent/spec['output']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'pipeline.lock').open('a') as lock:
        if args.prepare_after_collection:
            print(f'Waiting for the completed training collection in {output}', flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt = output/'train/collection-status.json'
            if (output/'STOP').exists() or not receipt.is_file() or read(receipt).get('status') != 'complete':
                raise SystemExit('Collection is paused or incomplete; data preparation has not started.')
        else:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = FixedAxisProduction(freeze_configuration(path, spec, output), path)
        job.group_node_writes = args.group_node_writes
        if args.map_workers is not None:
            job.map_workers = args.map_workers
        if args.prepare_only:
            from .planar_modules import balanced_root_schedule
            split = job.settings['production']
            if 'root_schedule' in job.policy:
                if isinstance(job.quotas, SamplingGrid):
                    schedule = job.quotas.schedule(job.policy, job.templates, job.job['maps_per_template'],
                                                   split['train_seed'], {})
                else:
                    schedule = balanced_root_schedule(job.policy, len(job.templates), job.job['maps_per_template'],
                                                      split['train_seed'])
                if any(len(row) != job.settings['sampling']['roots_per_map'] for row in schedule):
                    raise ValueError('Planar task slots differ from the configured number of roots.')
            job.configure_cache()
            save_json(output/'preparation.json', dict(status='prepared', workflow=str(job.path),
                      train_observations=split['train_observations'], test_observations=split['test_observations'],
                      supervised_stages=list(job.settings['supervision'])))
            print(f'Prepared {job.path}')
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: job.stop.touch())
        try:
            if args.collect_training_only:
                job.automatic_training = False
                job.check_stop()
                job.collect_split('train')
                job.stage = 'train-collected'
                job.publish('ready_for_review')
            elif args.prepare_training_data or args.prepare_after_collection:
                job.automatic_training = False
                job.check_stop()
                job.configure_cache()
                job.prepare_split('train')
                job.stage = 'training-data-ready'
                job.publish('complete')
            elif args.first_shard_only:
                job.automatic_training = False
                job.check_stop()
                shard, seed = job.shard_location('train', 0)
                available = job.collect_shard(shard, 'train', seed, defer_mix=False)
                count = sum(job.quotas.values()) * available_groups(available, job.quotas)
                if not (output/'train/collection-status.json').exists():
                    job.stage = 'first-shard-review'
                    job.counts['train'] = dict(admitted=count, target=job.settings['production']['train_observations'],
                                               shards=1)
                    job.publish('ready_for_review')
                print(f'First training shard ready: {count} observations in {shard}')
            else:
                job.run()
        except BaseException as error:
            job.publish('paused' if isinstance(error, InterruptedError) else 'failed', error=str(error))
            raise


if __name__ == '__main__':
    main()
