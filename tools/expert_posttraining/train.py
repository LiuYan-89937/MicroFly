"""Full supervised post-training over cached, map-disjoint expert observations."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time
import tomllib

import torch

from microfly.artifacts import file_identity, save_json
from .configuration import load


def run(config_path, *, resume=False, resume_execution=False, windows_type=None,
        objective_type=None, factory_builder=None, initialization_checkpoint=None,
        initialization='epoch77_inherited_navigation_free_endpoint', pretrained_navigation_loaded=True,
        schema='expert_supervised_posttraining_v1'):
    path = Path(config_path).resolve(strict=True)
    settings = tomllib.loads(path.read_text())
    source_path, config, runtime, source, _, _ = load(
        (path.parent/settings['sources']['collection_config']).resolve(strict=True))
    from microfly_flyvis.config import load_config
    from tools.base_online_finetune.sequence_initialization import initialize_from_teacher
    from tools.base_online_finetune.sequence_model import SequencePrimitiveModel
    from tools.base_online_finetune.diagnostics import ObjectiveGradientRecorder
    from tools.teacher_training.training import train
    from .dataset import ExpertCollection, ExpertWindows
    from .objective import ExpertObjective
    from .gradient_report import summarize

    training = settings['training']
    for key in ('epochs', 'batch_size', 'cpu_threads', 'checkpoint_every_updates', 'report_every_updates'):
        if type(training[key]) is not int or training[key] <= 0:
            raise ValueError(f'{key} must be a positive integer.')
    if any(not math.isfinite(v) or v <= 0 for v in settings['loss'].values()):
        raise ValueError('Loss weights must be explicit positive finite values.')
    train_maps = set(settings['data']['train_map_indices'])
    validation_maps = set(settings['data']['validation_map_indices'])
    if not train_maps or train_maps & validation_maps:
        raise ValueError('Training maps must be nonempty and disjoint from validation maps.')
    output = (path.parent/settings['run']['output']).resolve()
    output.mkdir(parents=True, exist_ok=resume)
    torch.set_num_threads(training['cpu_threads'])
    stop = output/'STOP'
    handlers = {sig: signal.signal(sig, lambda *_: stop.touch()) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = time.monotonic()

    def publish(phase, **extra):
        save_json(output/'status.json', dict(phase=phase, pid=os.getpid(), unix_s=time.time(),
            elapsed_s=time.monotonic()-started, full_training_started=True, **extra))

    try:
        publish('loading_data')
        model_config = load_config(Path(runtime['paths']['model_config']))
        collection = ExpertCollection(source, model_config)
        available_maps = {int(record['scene_id'].rsplit('-', 1)[1]) for record in collection.records}
        if train_maps | validation_maps != available_maps:
            raise ValueError('The full training split must cover every available map exactly once.')
        selection = {split: collection.select(maps, None, training['seed'])
                     for split, maps in (('train', train_maps), ('test', validation_maps)) if maps}
        datasets = {split: (windows_type or ExpertWindows)(collection, rows, split) for split, rows in selection.items()}
        caches = {split: data.features() for split, data in datasets.items()}
        checkpoint = (Path(initialization_checkpoint).resolve(strict=True) if initialization_checkpoint is not None
                      else (source_path.parent/config['dataset']['base_checkpoint']).resolve(strict=True))
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        trajectory = dict(saved['identity']['trajectory'],
                          representation=SequencePrimitiveModel.free_endpoint_representation)
        trajectory.update(settings.get('trajectory', {}))
        dynamics = saved['identity']['dynamics']
        sources = dict(sequence_config=(source_path.parent/config['dataset']['sequence']).resolve())
        geometry = tomllib.loads(sources['sequence_config'].read_text())['loss']
        objective = (objective_type or ExpertObjective)(collection, sources, runtime, geometry)
        identity = dict(schema=schema, settings=settings,
            cache=collection.provenance, initialization=initialization,
            pretrained_navigation_loaded=pretrained_navigation_loaded, source_checkpoint=str(checkpoint),
            splits={split: data.selection for split, data in datasets.items()},
            trajectory=trajectory, dynamics=dynamics, optimizer=settings['optimizer'],
            loss=settings['loss'], files={str(checkpoint): file_identity(checkpoint)},
            **getattr(objective, 'identity_fields', {}))
        identity_path = output/'identity.json'
        if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
            if not resume or not resume_execution:
                raise ValueError('Training configuration or data changed; use a new output directory.')
            from tools.teacher_training.continuation import validate_execution_change
            previous = json.loads(identity_path.read_text())
            transition = validate_execution_change(previous, identity)
            session = output/'launches'/str(time.time_ns())
            session.mkdir(parents=True)
            save_json(session/'previous-identity.json', previous)
            save_json(session/'execution-transition.json', transition)
        save_json(identity_path, identity)
        if objective.quality.envelope.dynamics != dynamics:
            raise ValueError('Teacher and post-training vehicle dynamics differ.')

        def factory(model_config, trajectory, dynamics, device):
            model, inherited = initialize_from_teacher(model_config, device, saved, trajectory, dynamics)
            inherited['optimizer_initialization'] = ('restore_checkpoint' if resume else
                                                     'fresh_adamw_for_supervised_posttraining')
            save_json(output/'inheritance.json', inherited)
            return model

        if factory_builder is not None:
            factory = factory_builder(saved, output, settings)

        publish('initializing', selected_labels={split: len(data) for split, data in datasets.items()})
        report = train(datasets, caches, model_config, trajectory, dynamics, training,
            settings['optimizer'], settings['loss'], output, identity, stop.exists, publish, resume,
            model_factory=factory, objective_fn=objective, execution=settings['execution'],
            resume_execution=resume_execution,
            gradient_recorder=ObjectiveGradientRecorder(settings['diagnostics']),
            objective_terms=lambda: objective.weighted_terms)
        save_json(output/'gradient-summary.json', summarize(output/'training.jsonl'))
        return report
    except BaseException as error:
        publish('failed', error=str(error))
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume-execution', action='store_true', help='Resume after changing execution or diagnostics only.')
    args = parser.parse_args()
    if args.resume_execution and not args.resume:
        parser.error('--resume-execution requires --resume')
    run(args.config, resume=args.resume, resume_execution=args.resume_execution)


if __name__ == '__main__':
    main()
