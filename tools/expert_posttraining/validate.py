"""Validate saved epochs in order as independent data and checkpoints arrive."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import time
import tomllib

import torch

from microfly.artifacts import file_identity, save_json
from .configuration import load


def run(config_path, *, wait=False, windows_type=None, objective_type=None, model_factory=None,
        evaluate_fn=None):
    path = Path(config_path).resolve(strict=True)
    settings = tomllib.loads(path.read_text())
    # A separate validation job can reference the immutable training config
    # while limiting its own execution resources independently.
    if 'training_config' in settings.get('sources', {}):
        validation_settings = settings
        training_path = (path.parent/settings['sources']['training_config']).resolve(strict=True)
        settings = tomllib.loads(training_path.read_text())
        settings['run']['output'] = str((training_path.parent/settings['run']['output']).resolve())
        settings['sources']['collection_config'] = str((training_path.parent/settings['sources']['collection_config']).resolve())
        settings['validation'] = validation_settings['validation']
        execution = validation_settings.get('execution', {})
        if set(execution) - {'device', 'cpu_threads'}:
            raise ValueError('Validation execution overrides only device and CPU threads.')
        settings['training'] = dict(settings['training'], **execution)
    validation = settings['validation']
    run_path = (path.parent/settings['run']['output']).resolve(strict=True)
    collection_config = (path.parent/validation['collection_config']).resolve(strict=True)
    collection_settings = tomllib.loads(collection_config.read_text())
    collection_path = (collection_config.parent/collection_settings['dataset']['output']).resolve()
    output = (path.parent/validation['output']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stop = output/'STOP'
    interval = float(validation['poll_interval_s'])
    if interval <= 0:
        raise ValueError('Validation polling interval must be positive.')
    handlers = {sig: signal.signal(sig, lambda *_: stop.touch()) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = time.monotonic()

    def read(file):
        return json.loads(file.read_text()) if file.exists() else {}

    def publish(status, **extra):
        save_json(output/'report.json', dict(status=status, unix_s=time.time(),
            elapsed_s=time.monotonic()-started, total_checkpoints=settings['training']['epochs'], **extra))

    def upstream():
        trained = read(run_path/'report.json')
        trainer_status = read(run_path/'status.json')
        collected = read(collection_path/'status.json')
        if trainer_status.get('phase') == 'failed' or collected.get('status') == 'failed':
            raise RuntimeError('An upstream job failed; inspect the training or collection status.')
        return trained, collected

    def wait_for(ready, *, epoch=None, evaluated=0, waiting_for=None):
        while not stop.exists():
            trained, collected = upstream()
            if ready(trained, collected):
                return True
            if epoch is not None and trained.get('status') == 'complete':
                raise FileNotFoundError(f'Training completed without the checkpoint for epoch {epoch}.')
            publish('waiting', waiting_for=waiting_for or ('collection' if epoch is None else 'checkpoint'),
                    next_epoch=epoch, evaluated_checkpoints=evaluated,
                    training_completed_epochs=trained.get('completed_epochs', 0),
                    training_status=trained.get('status'), collection_status=collected.get('status'),
                    collected_labels=collected.get('planned_labels', 0))
            if not wait:
                return False
            time.sleep(interval)
        publish('paused', evaluated_checkpoints=evaluated)
        return False

    try:
        with (output/'validation.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not wait_for(lambda trained, collected: collected.get('status') == 'complete'):
                return
            if not wait_for(lambda *_: (run_path / 'identity.json').is_file(), waiting_for='training_identity'):
                return
            source_path, config, runtime, source, _, _ = load(collection_config)
            from microfly_flyvis.config import load_config
            from tools.base_online_finetune.sequence_initialization import initialize_from_teacher
            from tools.base_online_finetune.sequence_model import SequencePrimitiveModel
            from .dataset import ExpertCollection, ExpertWindows
            from .objective import ExpertObjective
            from .evaluation import evaluate_dataset

            training_identity = read(run_path/'identity.json')
            training_config = (path.parent/settings['sources']['collection_config']).resolve(strict=True)
            train_collection_settings = tomllib.loads(training_config.read_text())
            if (source == Path(training_identity['cache']['source']) or
                config['maps']['seed'] == train_collection_settings['maps']['seed']):
                raise ValueError('Validation must use an independently generated collection and map seed.')
            torch.set_num_threads(settings['training']['cpu_threads'])
            model_config = load_config(Path(runtime['paths']['model_config']))
            collection = ExpertCollection(source, model_config)
            if set(training_identity['splits']['train']['scene_ids']).intersection(
                    record['scene_id'] for record in collection.records):
                raise ValueError('Validation contains training scenes.')
            indices = {int(record['scene_id'].rsplit('-', 1)[1]) for record in collection.records}
            rows = collection.select(indices, None, settings['training']['seed'])
            data = (windows_type or ExpertWindows)(collection, rows, 'test')
            cache = data.features()
            sources = dict(sequence_config=(source_path.parent/config['dataset']['sequence']).resolve())
            geometry = tomllib.loads(sources['sequence_config'].read_text())['loss']
            objective = (objective_type or ExpertObjective)(collection, sources, runtime, geometry,
                                                            capture_measurements=evaluate_fn is None)
            device = torch.device(settings['training']['device'])
            if model_factory is None:
                base = torch.load(training_identity['source_checkpoint'], map_location='cpu', weights_only=True)
                trajectory = dict(base['identity']['trajectory'], representation=SequencePrimitiveModel.free_endpoint_representation)
                model, _ = initialize_from_teacher(model_config, device, base, trajectory, base['identity']['dynamics'])
            else:
                model = model_factory(model_config, training_identity, device)
            identity = dict(training_run=str(run_path), training_settings=settings,
                collection=collection.provenance, split=data.selection,
                evaluation='full_prediction_PVA_clearance_dynamics_not_closed_loop_arrival',
                **getattr(objective, 'identity_fields', {}))
            previous = read(output/'identity.json')
            if previous and previous != identity:
                raise ValueError('Validation settings or dataset changed; refuse mixing results.')
            save_json(output/'identity.json', identity)
            results = []
            for epoch in range(1, settings['training']['epochs']+1):
                if stop.exists():
                    publish('paused', evaluated_checkpoints=len(results)); return
                checkpoint_path = run_path/'checkpoints'/f'epoch-{epoch:04d}.pt'
                if not wait_for(lambda trained, collected: checkpoint_path.is_file(),
                                epoch=epoch, evaluated=len(results)):
                    return
                metadata = file_identity(checkpoint_path)
                result_path = output/f'epoch-{epoch:04d}.json'
                result = read(result_path)
                if result:
                    if result['checkpoint_metadata'] != metadata or result['checkpoint'] != str(checkpoint_path):
                        raise ValueError(f'Previously evaluated checkpoint changed: {checkpoint_path}')
                else:
                    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
                    if saved['identity'] != training_identity or saved['progress']['epoch'] != epoch:
                        raise ValueError(f'Unexpected checkpoint identity or epoch: {checkpoint_path}')
                    model.load_state_dict(saved['model'], strict=True)
                    def progress(**extra):
                        publish('evaluating', epoch=epoch, evaluated_checkpoints=len(results), **extra)
                    evaluation_started = time.monotonic()
                    measured = (evaluate_fn or evaluate_dataset)(
                        model, data, cache, objective, settings['training'], settings['loss'], device,
                        progress, stopped=stop.exists)
                    if measured is None:
                        publish('paused', evaluated_checkpoints=len(results)); return
                    result = dict(epoch=epoch, checkpoint=str(checkpoint_path), checkpoint_metadata=metadata,
                                  evaluation_elapsed_s=time.monotonic()-evaluation_started, **measured)
                    save_json(result_path, result)
                    del saved
                results.append(result)
                save_json(output/'results.json', results)
                publish('evaluating', epoch=epoch, evaluated_checkpoints=len(results), validation_labels=len(data))
            publish('complete', evaluated_checkpoints=len(results), validation_labels=len(data))
    except BaseException as error:
        publish('failed', error=str(error))
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--wait', action='store_true', help='Wait for independent data, then follow every saved epoch through training completion.')
    args = parser.parse_args()
    run(args.config, wait=args.wait)


if __name__ == '__main__':
    main()
