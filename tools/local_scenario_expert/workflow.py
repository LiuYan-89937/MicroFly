"""Data preparation, checkpoint validation and supervised training workers."""
import argparse
from functools import partial
import json
import os
import multiprocessing
from pathlib import Path
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
import tomllib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager

import numpy as np
import tomli_w

from microfly.artifacts import atomic_write, save_json
from tools.expert_posttraining.configuration import load, require_storage


def read(path):
    return json.loads(path.read_text())


def write_config(path, settings):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if tomllib.loads(path.read_text()) != settings:
            raise ValueError(f'Committed configuration changed: {path}')
        return
    atomic_write(path, lambda stream: tomli_w.dump(settings, stream))


def absolute_collection(path):
    settings = tomllib.loads(path.read_text())
    for key in ('vehicle', 'world_template'):
        settings[key] = str((path.parent/settings[key]).resolve(strict=True))
    for section, keys in {
        'dataset': ('runtime', 'sequence', 'base_checkpoint', 'noise_source', 'storage_mount'),
        'route_planning': ('archive', 'gcopter_source', 'gcopter_build'),
        'pilot': ('render_execution',),
    }.items():
        for key in keys:
            settings[section][key] = str((path.parent/settings[section][key]).resolve(strict=True))
    return settings


class Workflow:
    def __init__(self, path, *, cache_workers=1):
        self.path = path.resolve(strict=True)
        self.settings = tomllib.loads(self.path.read_text())
        self.output = (self.path.parent/self.settings['run']['output']).resolve()
        self.template_paths = [(self.path.parent/p).resolve(strict=True) for p in self.settings['sampling']['templates']]
        self.templates = [absolute_collection(p) for p in self.template_paths]
        require_storage(self.templates[0], self.output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.stop = self.output/'STOP'
        self.stage = 'initializing'
        self.automatic_training = True
        self.trainer = None
        self.cache_workers = cache_workers
        identity = dict(settings=self.settings, templates=self.templates)
        previous = self.output/'identity.json'
        if previous.exists() and read(previous) != identity:
            raise ValueError('Workflow configuration changed; start a new output or review migration.')
        save_json(previous, identity)

    def publish(self, status='running', **values):
        if self.trainer is not None:
            values['training_pid'] = self.trainer.pid
        save_json(self.output/'status.json', dict(status=status, stage=self.stage, pid=os.getpid(),
            unix_s=time.time(), automatic_training=self.automatic_training, **values))

    def check_stop(self):
        if self.stop.exists():
            raise InterruptedError('Workflow STOP requested')
        if self.trainer is not None and self.trainer.poll() not in (None, 0):
            raise RuntimeError('Training worker failed; inspect its stage log.')

    def worker(self, module, configuration, *, extra=()):
        command = [sys.executable, '-u', '-m', module, '--config', str(configuration), *extra]
        return self.process(command)

    @contextmanager
    def process(self, command):
        self.check_stop()
        log_path = self.output/'logs'/f'{self.stage}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                self.publish(command=command, child_pid=child.pid, log=str(log_path))
                yield child
            finally:
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
                    try:
                        child.wait(timeout=self.settings['run']['shutdown_timeout_s'])
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()

    def await_worker(self, child):
        while child.poll() is None:
            self.check_stop()
            try:
                child.wait(timeout=self.settings['run']['poll_s'])
            except subprocess.TimeoutExpired:
                pass
        self.check_stop()
        if child.returncode:
            raise RuntimeError(f'{self.stage} exited {child.returncode}; inspect its stage log.')

    def child(self, module, configuration, *, extra=()):
        with self.worker(module, configuration, extra=extra) as child:
            self.await_worker(child)

    def train_and_validate(self, name, training, prepare_test):
        self.stage = name
        epochs = tomllib.loads(training.read_text())['training']['epochs']
        module = 'tools.local_scenario_expert.workflow'
        with self.worker(module, self.path, extra=('--stage', 'train', '--collection', str(training))) as trainer:
            self.trainer = trainer
            try:
                report = self.output/name/'report.json'
                while not report.exists() or read(report)['updates'] < 1:
                    self.check_stop()
                    if trainer.poll() is not None:
                        raise RuntimeError('Training exited before the first optimizer update.')
                    time.sleep(self.settings['run']['poll_s'])
                config = prepare_test()
                validation = self.output/f'{name}-validation.toml'
                write_config(validation, dict(sources=dict(training_config=str(training)), validation=dict(
                    collection_config=str(config), output=str(self.output/name/'validation'),
                    poll_interval_s=self.settings['run']['poll_s'])))
                self.stage = f'{name}-validation'
                self.child(module, self.path, extra=('--stage', 'validate', '--collection', str(validation)))
                evaluated = read(self.output/name/'validation'/'report.json')
                if evaluated['status'] != 'complete' or evaluated['evaluated_checkpoints'] != epochs:
                    raise RuntimeError('Independent evaluation did not cover every expected checkpoint.')
                self.await_worker(trainer)
                completed = read(report)
                checkpoints = self.output / name / 'checkpoints'
                if (completed['status'] != 'complete' or completed['completed_epochs'] != epochs or
                        len(list(checkpoints.glob('epoch-*.pt'))) != epochs):
                    raise RuntimeError(f'{name} did not commit all {epochs} epoch checkpoints.')
            finally:
                self.trainer = None


def cache_model(config, collection):
    from tools.base_online_finetune.sequence_model import SequencePrimitiveModel
    from tools.teacher_training.config import configure_training_model
    import torch
    saved = torch.load(collection['dataset']['base_checkpoint'], map_location='cpu', weights_only=True)
    model = configure_training_model(SequencePrimitiveModel(config, saved['identity']['trajectory'], saved['identity']['dynamics']), 'cpu')
    return model, dict(initialization='official_frozen_flyvis_only', pretrained_navigation_loaded=False)


def paired_components(collection, scoring=None, *, training_stage='joint'):
    from tools.dual_quintic_expert.model import DualQuinticModel
    from tools.dual_quintic_expert.paired import PairedObjective, PairedWindows
    if 'fixed_axis' in collection:
        from microfly_fixed_axis import VisualPreferenceModel, direct_model_type
        from .trajectory_clearance import ProjectedTrajectoryWindows
        from .visual_preference_training import (
            VisualPreferenceWindows, VisualPreferenceObjective, VisualTrajectoryObjective, VisualScoringObjective,
        )
        if scoring is not None:
            direct_model_type(scoring)
        if training_stage == 'trajectory':
            return VisualPreferenceModel, ProjectedTrajectoryWindows, VisualTrajectoryObjective
        if training_stage == 'scoring':
            return VisualPreferenceModel, VisualPreferenceWindows, VisualScoringObjective
        if training_stage == 'joint':
            return VisualPreferenceModel, VisualPreferenceWindows, VisualPreferenceObjective
        raise ValueError(f'Unknown visual preference training stage: {training_stage}')
    if training_stage != 'joint':
        raise ValueError('Isolated stages use the fixed-axis visual preference model.')
    return DualQuinticModel, PairedWindows, PairedObjective


def validate_checkpoints(configuration, collection):
    validation = tomllib.loads(configuration.read_text())
    training = (tomllib.loads((configuration.parent / validation['sources']['training_config']).read_text())
                if 'training_config' in validation.get('sources', {}) else validation)
    training_stage = training['training'].get('stage', 'joint')
    model_type, windows_type, objective_type = paired_components(
        collection, training['model']['scoring'], training_stage=training_stage)
    from tools.expert_posttraining.validate import run
    from tools.teacher_training.config import configure_training_model
    from tools.teacher_training.training import evaluate

    def model_factory(config, identity, device):
        model = identity['settings']['model']
        instance = configure_training_model(model_type(config, identity['trajectory'], identity['dynamics'],
            model['candidate_count'], scoring=model.get('scoring')), device)
        if training_stage != 'joint':
            instance.set_training_stage(training_stage)
        return instance

    def evaluate_paired(model, data, cache, objective, settings, loss, device, publish, *, stopped):
        metrics = evaluate(model, data, cache, settings, loss, device, stopped,
                           lambda phase, **values: publish(**values), 'test', objective)
        if metrics is None:
            return None
        return dict(labels=metrics.pop('labels'), metrics=metrics)

    return run(configuration, wait=True, windows_type=windows_type, objective_type=objective_type,
               model_factory=model_factory, evaluate_fn=evaluate_paired)


def render_jobs(executor, render, jobs, workers, maximum_recoveries, stop):
    """Assign each pending attempt to its own slot and retry the same map before new work."""
    pending = deque((job, 0) for job in jobs)
    running = {}
    try:
        while pending or running:
            if stop.exists():
                raise InterruptedError('Rendering paused')
            while pending and len(running) < workers:
                job, retries = pending.popleft()
                running[executor.submit(render, job)] = job, retries
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                job, retries = running.pop(future)
                try:
                    summary = future.result()
                except TimeoutError as error:
                    if retries >= maximum_recoveries:
                        raise
                    pending.appendleft((job, retries+1))
                    print(json.dumps(dict(event='render_map_retry', scene=job['id'],
                                          recovery=retries+1, maximum_recoveries=maximum_recoveries,
                                          error=str(error)), ensure_ascii=False), flush=True)
                else:
                    yield summary
    finally:
        for future in running:
            future.cancel()


def indexed_expert_counts(output, config, manifest):
    """Check the committed observation index without opening any per-example files."""
    rows = manifest['sequences']
    cache = output/'cache'
    rendered = read(output/'rendering-stage.json')
    cached = read(cache/'status.json')
    if (rendered['status'] != 'complete' or cached['status'] != 'complete'
            or not (rendered['observations'] == len(rows) == cached['checkpointed_labels'] == cached['total_labels'])
            or rendered['frames'] != cached['frames']):
        raise ValueError('Rendering and feature extraction must cover the full observation index.')
    index = read(cache/'index.json')
    if (read(cache/'contract.json')['configuration'] != config
            or index['route_identifiers'] != [row['id'] for row in rows]
            or index['offsets'] != list(range(len(rows) + 1))):
        raise ValueError('Feature cache configuration or row order differs from the collection.')
    split_maps = {scene for maps in manifest['splits'].values() for scene in maps}
    if split_maps != {row['scene_id'] for row in rows}:
        raise ValueError('The declared map split does not match the indexed observations.')
    counts = Counter(row['expert_count'] for row in rows)
    if any(type(count) is not int or not 1 <= count <= config['expert']['candidate_count'] for count in counts):
        raise ValueError('Indexed expert count is outside the configured candidate range.')
    return {str(count): number for count, number in counts.items()}


def stage(name, collection, workflow, *, wait_render=False, cache_workers=1):
    settings = tomllib.loads(workflow.read_text())
    if name == 'validate':
        spec = tomllib.loads(collection.read_text())['validation']
        _, source, *_ = load(collection.parent/spec['collection_config'])
        return validate_checkpoints(collection, source)
    if name == 'train':
        training = tomllib.loads(collection.read_text())
        _, source, *_ = load(collection.parent / training['sources']['collection_config'])
        training_stage = training['training'].get('stage', 'joint')
        model_type, windows_type, objective_type = paired_components(
            source, training['model']['scoring'], training_stage=training_stage)
        from tools.dual_quintic_expert.model import factory_builder
        initialization = ('official_flyvis_fresh_direct_fixed_axis_navigation' if 'fixed_axis' in source
                          else 'official_flyvis_fresh_fixed_dual_navigation')
        trajectory_checkpoint = training['sources'].get('trajectory_checkpoint')
        scoring_only = training_stage == 'scoring'
        if scoring_only != bool(trajectory_checkpoint):
            raise ValueError('The scoring stage requires an explicit trajectory checkpoint.')
        checkpoint = (collection.parent / trajectory_checkpoint).resolve(strict=True) if scoring_only else None
        prepare_model = None
        if training_stage != 'joint':
            from .visual_preference_training import prepare_visual_training_stage
            prepare_model = prepare_visual_training_stage
        if scoring_only:
            initialization = 'frozen_fixed_axis_trajectory_scoring_only'
        builder = (partial(factory_builder, model_type=model_type, initialization=initialization, prepare_model=prepare_model)
                   if 'fixed_axis' in source else factory_builder)
        from tools.expert_posttraining.train import run
        return run(collection, resume=True, windows_type=windows_type, objective_type=objective_type,
                   factory_builder=builder, initialization_checkpoint=checkpoint,
                   initialization=initialization, pretrained_navigation_loaded=scoring_only)
    path, config, runtime, output, *_ = load(collection)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: (output/'STOP').touch())
    if (output/'STOP').exists():
        raise InterruptedError(f'Collection STOP exists: {output}')
    manifest = read(output/'manifest.json')
    from .prefix_rendering import LAYOUT, check_visual_conditions, visual_conditions
    layout = config['dataset'].get('visual_history_layout')
    if layout not in (None, LAYOUT):
        raise ValueError(f'Unsupported visual history layout {layout}')
    indexed_audit = (name == 'audit' and layout == LAYOUT and 'fixed_axis' in config
                     and all('expert_count' in row for row in manifest['sequences']))
    if layout == LAYOUT and name in ('cache', 'audit') and not indexed_audit:
        conditions = visual_conditions(config)
        for scene_id in {row['scene_id'] for row in manifest['sequences']}:
            visual_index = read(output/'vision'/scene_id/'index.json')
            check_visual_conditions(visual_index, conditions)
    if name == 'render':
        from tools.expert_posttraining.rendering import render_map
        if layout == LAYOUT:
            from .prefix_rendering import committed_map_summary, render_map
        rendering = settings['rendering']
        execution = read(Path(config['pilot']['render_execution']))
        os.environ.update(execution.get('environment', {}))
        execution.update(render_workers=rendering['workers'], store_clean_depth=False)
        records_by_scene = defaultdict(list)
        for row in manifest['sequences']:
            records_by_scene[row['scene_id']].append(row['file'])
        context = multiprocessing.get_context('spawn')
        producer_status = output/'rendering-stage.json'
        overlap_cache = rendering.get('overlap_cache', True)
        if layout and overlap_cache:
            raise ValueError('Rooted feature extraction requires committed map indices.')
        totals = Counter()
        began = time.monotonic()
        def count_map(summary):
            totals.update({k: summary[k] for k in ('frames', 'original_frames', 'observations')})
            totals['maps'] += 1

        def publish_render(status):
            save_json(producer_status, dict(status=status, layout=layout, pid=os.getpid(),
                workers=rendering['workers'], overlap_cache=overlap_cache, total_maps=len(records_by_scene),
                **totals, elapsed_s=time.monotonic()-began, unix_s=time.time()))

        with ExitStack() as resources:
            consumer = None
            try:
                jobs = []
                conditions = visual_conditions(config)
                for scene in sorted(records_by_scene):
                    job = dict(id=scene, record_files=records_by_scene[scene])
                    summary = committed_map_summary(output, job, conditions) if layout else None
                    if summary is None:
                        jobs.append(job)
                    else:
                        count_map(summary)
                publish_render('running')
                if overlap_cache:
                    cache_dir = output/'cache'
                    cache_dir.mkdir(exist_ok=True)
                    command = [sys.executable, '-u', '-m', 'tools.local_scenario_expert.workflow',
                               '--config', str(workflow), '--stage', 'cache', '--collection',
                               str(collection), '--wait-render']
                    log = resources.enter_context((cache_dir/'overlap.log').open('a'))
                    consumer = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                with context.Manager() as manager:
                    initializing = manager.Semaphore(rendering['max_initializing'])
                    render = partial(render_map, path, initializing=initializing, execution=execution)
                    workers = rendering['workers']
                    gazebo = config['dataset'].get('depth_backend', 'gazebo') == 'gazebo'
                    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                             max_tasks_per_child=1 if gazebo else None) as executor:
                        for summary in render_jobs(executor, render, jobs, workers,
                                                   settings['run']['maximum_map_recoveries'], output/'STOP'):
                            if layout:
                                count_map(summary)
                                publish_render('running')
                if (output/'STOP').exists():
                    raise InterruptedError('Rendering paused')
                publish_render('complete')
                if consumer is not None:
                    consumer.wait()
                    if consumer.returncode:
                        raise RuntimeError(f'Overlapped cache exited {consumer.returncode}; see {cache_dir / "overlap.log"}')
            except BaseException as error:
                save_json(producer_status, dict(status='paused' if isinstance(error, InterruptedError) else 'failed',
                          error=str(error), pid=os.getpid(), unix_s=time.time()))
                if consumer is not None and consumer.poll() is None:
                    try:
                        consumer.wait(timeout=settings['run']['shutdown_timeout_s'])
                    except subprocess.TimeoutExpired:
                        consumer.kill()
                        consumer.wait()
                raise
    elif name == 'cache':
        from tools.expert_posttraining.features import cache
        arguments = {}
        if layout:
            from .prefix_features import extract_forest
            arguments['extractor'] = partial(extract_forest, workers=cache_workers, collection=path,
                                             model_factory=cache_model)
        if wait_render:
            from .readiness import RenderedRoute, producer_failed
            producer_status = output/'rendering-stage.json'
            arguments = dict(route_loader=partial(RenderedRoute, status_path=producer_status,
                             stop_path=output/'STOP', poll_s=settings['run']['poll_s']),
                             stopped=partial(producer_failed, producer_status))
        label_contract = ('fixed_axis_masked_expert_pva_v1' if 'fixed_axis' in config
                          else 'unit_direction_fixed2s_masked_paired_expert_v1')
        complete = cache(path, model_factory=cache_model, label_contract=label_contract, **arguments)
        if not complete:
            raise InterruptedError('Feature cache stopped before complete commit.')
    elif name == 'audit':
        if indexed_audit:
            masks = indexed_expert_counts(output, config, manifest)
        else:
            from microfly_flyvis.config import load_config
            from tools.expert_posttraining.dataset import ExpertCollection
            from .fixed_axis_training import FixedAxisWindows
            from tools.dual_quintic_expert.paired import PairedWindows
            windows_type = FixedAxisWindows if 'fixed_axis' in config else PairedWindows
            model_config = load_config(Path(runtime['paths']['model_config']))
            data = ExpertCollection(output, model_config)
            masks = Counter()
            for maps in manifest['splits'].values():
                ids = [int(s.rsplit('-', 1)[1]) for s in maps]
                rows = data.select(ids, None, settings['training']['seed'])
                windows = windows_type(data, rows, 'audit')
                counts, frequency = np.unique(windows.values['expert_mask'].sum(-1), return_counts=True)
                masks.update({str(count): int(number) for count, number in zip(counts, frequency)})
        total = sum(masks.values())
        all_maps = [scene for maps in manifest['splits'].values() for scene in maps]
        if len(all_maps) != len(set(all_maps)) or total != config['dataset']['training_labels']:
            raise ValueError('Split leakage or observation quota mismatch.')
        save_json(output/'audit.json', dict(status='complete', passed=True, observations=total,
                  expert_count_histogram=masks, disjoint_maps=True, cache_committed=True))
        if 'fixed_axis' in config:
            save_json(output/'status.json', dict(status='complete', planned_labels=total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--stage', choices=('render', 'cache', 'audit', 'train', 'validate'), required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--wait-render', action='store_true')
    parser.add_argument('--cache-workers', type=int, default=1,
                        help='Number of independent CPU workers for rooted FlyVis extraction.')
    args = parser.parse_args()
    if args.cache_workers < 1:
        parser.error('--cache-workers must be positive')
    stage(args.stage, args.collection.resolve(strict=True), args.config.resolve(strict=True),
          wait_render=args.wait_render, cache_workers=args.cache_workers)


if __name__ == '__main__':
    main()
