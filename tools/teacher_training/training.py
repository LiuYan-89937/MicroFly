"""Complete shuffled epochs with variable teacher windows and exact resume boundaries."""
import json
import os
import random
import time

import numpy as np
import torch

from microfly.artifacts import save_json, save_tensors
from tools.flyvis_cache.continuous_training import training_lock
from .config import new_model
from .objective import objective


def batch(data, cache, indices, device):
    indices = np.asarray(indices, dtype=np.int64)
    labels = data.supervision(indices)
    host = {name: torch.from_numpy(np.array(value, dtype=np.float32, copy=True))
            for name, value in data.input_conditions(indices, labels).items()}
    host.update({name: torch.from_numpy(array) for name, array in cache.take(indices).items()})
    if any(not bool(torch.isfinite(value).all()) for value in host.values()):
        raise FloatingPointError('Nonfinite teacher input or cached feature.')
    # Keep the host batch alive throughout forward/backward device copies.
    # Conditions are constants in supervision and are also needed by the CPU
    # float64 decoder. Fusion transfers their concatenation to its own device.
    inputs = {name: value.to(device) if name in cache.arrays else value for name, value in host.items()}
    return host, inputs, labels


def add_metrics(accumulator, metrics, count):
    for name, value in metrics.items():
        accumulator[name] = accumulator.get(name, 0.)+value*count


@torch.no_grad()
def evaluate(model, data, cache, settings, loss_settings, device, stopped, publish, split, objective_fn=objective):
    model.eval()
    sums, seen, started = {}, 0, time.monotonic()
    for left in range(0, len(data), settings['batch_size']):
        if stopped():
            return None
        indices = np.arange(left, min(left+settings['batch_size'], len(data)))
        host, inputs, labels = batch(data, cache, indices, device)
        _, metrics = objective_fn(model.forward_cached(**inputs), labels, loss_settings)
        add_metrics(sums, metrics, len(indices)); seen += len(indices)
        if (left//settings['batch_size']) % settings['report_every_updates'] == 0:
            publish('evaluate_'+split, evaluation_labels=seen, evaluation_total=len(data))
    return dict(labels=seen, elapsed_s=time.monotonic()-started, **{key: value/seen for key, value in sums.items()})


def train(datasets, cache, model_config, trajectory, dynamics, settings, optimizer_settings,
          loss_settings, output, identity, stopped, publish, resume, *,
          model_factory=new_model, objective_fn=objective, resume_execution=False, execution=None,
          gradient_recorder=None, objective_terms=None, validate_resume=None, initial_optimizer=None):
    output.mkdir(exist_ok=True)
    torch.set_num_threads(settings['cpu_threads'])
    seed = settings['seed']
    random.seed(seed); torch.manual_seed(seed)
    numpy_rng = np.random.default_rng(seed)
    sampler = torch.Generator().manual_seed(seed)
    device = torch.device(settings['device'])
    model = model_factory(model_config, trajectory, dynamics, device)
    if (gradient_recorder is None) != (objective_terms is None):
        raise ValueError('Gradient diagnostics require both a recorder and weighted objective terms.')
    parameters = [value for value in model.parameters() if value.requires_grad]
    frozen = {name: value.detach().cpu().clone() for name, value in model.flyvis.circuit.named_parameters()}
    execution = execution or {}
    evaluation_splits = tuple(settings.get('evaluation_splits', ('train', 'test')))
    if len(set(evaluation_splits)) != len(evaluation_splits) or any(split not in datasets for split in evaluation_splits):
        raise ValueError('Evaluation splits must name distinct available datasets.')
    fused = execution.get('optimizer_implementation', 'default') == 'fused'
    parameter_groups = (model.optimization_parameter_groups() if hasattr(model, 'optimization_parameter_groups')
                        else [dict(name='model', params=parameters)])
    grouped = [p for group in parameter_groups for p in group['params']]
    if len(grouped) != len(parameters) or {id(p) for p in grouped} != {id(p) for p in parameters}:
        raise ValueError('Optimization groups must partition all trainable parameters exactly once.')
    optimizer = torch.optim.AdamW(parameter_groups, lr=optimizer_settings['learning_rate'],
        weight_decay=optimizer_settings['weight_decay'], betas=tuple(optimizer_settings['betas']),
        eps=optimizer_settings['eps'], fused=True if fused else None, foreach=False if fused else None)
    progress = dict(epoch=0, cursor=0, updates=0, labels=0, order=None, epoch_labels=0,
        epoch_sums={}, epoch_training_s=0., training_elapsed_s=0., epoch_history=[])
    latest = None
    checkpoint_path = output/'checkpoint.pt'
    if checkpoint_path.exists():
        if not resume:
            raise FileExistsError(checkpoint_path)
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if saved['schema'] != identity['schema']:
            raise ValueError('Resume schema differs from the preserved training checkpoint.')
        transition = None
        if saved['identity'] != identity:
            if validate_resume is not None:
                transition = validate_resume(saved['identity'], identity)
            elif resume_execution:
                from .continuation import validate_execution_change
                transition = validate_execution_change(saved['identity'], identity)
            else:
                raise ValueError('Resume identity differs from the preserved training checkpoint.')
        model.load_state_dict(saved['model'], strict=True)
        # Set implementation flags before loading so PyTorch moves scalar step
        # tensors according to the fused optimizer's device policy. Moments and
        # step values are preserved, using the official state-dict loader.
        for group in saved['optimizer']['param_groups']:
            group['fused'] = True if fused else None
            group['foreach'] = False if fused else None
        optimizer.load_state_dict(saved['optimizer'])
        for group, definition in zip(optimizer.param_groups, parameter_groups, strict=True):
            group['name'] = definition['name']
        progress, latest = saved['progress'], saved['latest']
        if transition:
            progress.setdefault('protocol_transitions', []).append(dict(transition,
                after_update=progress['updates'], epoch=progress['epoch']+1, unix_s=time.time()))
        sampler.set_state(saved['sampler_rng']); numpy_rng.bit_generator.state = saved['numpy_rng']
        random.setstate(saved['python_rng']); torch.set_rng_state(saved['torch_rng'])
        torch.mps.set_rng_state(saved['mps_rng'])
    elif initial_optimizer is not None:
        if [g['name'] for g in initial_optimizer['param_groups']] != [g['name'] for g in parameter_groups]:
            raise ValueError('The previous policy and the new round must train the same parameter groups.')
        optimizer.load_state_dict(initial_optimizer)
    session_started = time.monotonic()
    initial_labels = progress['labels']

    def verify_frozen():
        if any(value.requires_grad or not torch.equal(value.detach().cpu(), frozen[name])
               for name, value in model.flyvis.circuit.named_parameters()):
            raise RuntimeError('The official FlyVis circuit changed during head training.')

    def report(status='running', phase='training', **extra):
        result = dict(status=status, phase=phase, pid=os.getpid(), unix_s=time.time(),
            completed_epochs=progress['epoch'], max_epochs=settings['epochs'],
            epoch=progress['epoch']+1 if progress['epoch'] < settings['epochs'] else progress['epoch'],
            epoch_labels=progress['cursor'], labels_per_epoch=len(datasets['train']),
            updates=progress['updates'], processed_labels=progress['labels'],
            batch_size=settings['batch_size'], training_elapsed_s=progress['training_elapsed_s'],
            training_labels_per_second=(progress['labels']/progress['training_elapsed_s']
                                        if progress['training_elapsed_s'] else None),
            session_wall_s=time.monotonic()-session_started,
            session_labels=progress['labels']-initial_labels, latest=latest,
            epoch_history=progress['epoch_history'], loss_weights=loss_settings,
            learning_rate=optimizer_settings['learning_rate'], execution=execution,
            visual_contract=identity['cache']['visual_contract'],
            protocol_transitions=progress.get('protocol_transitions', []),
            trainable_parameters=sum(value.numel() for value in parameters),
            frozen_circuit_parameters=sum(value.numel() for value in frozen.values()), **extra)
        save_json(output/'report.json', result)
        publish(phase, status=status, training=result)
        return result

    def save(status='running', archive=False):
        verify_frozen()
        torch.mps.synchronize()
        save_tensors(checkpoint_path, dict(schema=identity['schema'], identity=identity,
            model=model.state_dict(), optimizer=optimizer.state_dict(), progress=progress, latest=latest,
            sampler_rng=sampler.get_state(), numpy_rng=numpy_rng.bit_generator.state,
            python_rng=random.getstate(), torch_rng=torch.get_rng_state(), mps_rng=torch.mps.get_rng_state(),
            commit_boundary='complete_optimizer_update_or_complete_evaluated_epoch'))
        if archive:
            folder = output/'checkpoints'; folder.mkdir(exist_ok=True)
            os.link(checkpoint_path, folder/f'epoch-{progress["epoch"]:04d}.pt')
        report(status)

    with training_lock(output):
        missing_archive = (progress['epoch'] > 0 and progress['cursor'] == 0
            and not (output/'checkpoints'/f'epoch-{progress["epoch"]:04d}.pt').exists())
        save(archive=missing_archive)
        if not (output/'initial-checkpoint.pt').exists() and progress['updates'] == 0:
            os.link(checkpoint_path, output/'initial-checkpoint.pt')
            save_json(output/'initialization.json', dict(initialization=identity['initialization'],
                pretrained_navigation_loaded=identity.get('pretrained_navigation_loaded', False), optimizer_states=len(optimizer.state),
                trainable_parameters=sum(value.numel() for value in parameters),
                frozen_circuit_parameters=sum(value.numel() for value in frozen.values()),
                condition_mean=model.condition_mean.cpu().tolist(),
                condition_scale=model.condition_scale.cpu().tolist(), trajectory=trajectory))
        with (output/'training.jsonl').open('a') as log:
            while progress['epoch'] < settings['epochs'] and not stopped():
                epoch = progress['epoch']+1
                datasets['train'].set_epoch(epoch)
                if progress['order'] is None:
                    progress['order'] = torch.randperm(len(datasets['train']), generator=sampler)
                while progress['cursor'] < len(datasets['train']) and not stopped():
                    model.train(); model.flyvis.circuit.eval()
                    started = time.monotonic()
                    left = progress['cursor']
                    indices = progress['order'][left:left+settings['batch_size']].numpy()
                    host, inputs, labels = batch(datasets['train'], cache['train'], indices, device)
                    after_batch = time.monotonic()
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model.forward_cached(**inputs)
                    after_forward = time.monotonic()
                    loss, metrics = objective_fn(prediction, labels, loss_settings)
                    after_loss = time.monotonic()
                    probe = (gradient_recorder.begin(progress['updates']+1, model)
                             if gradient_recorder is not None else None)
                    with torch.autograd.set_multithreading_enabled(execution.get('autograd_multithreading', True)):
                        if probe is not None:
                            probe.measure(objective_terms())
                        loss.backward()
                        if probe is not None:
                            probe.after_backward()
                            probe.record_consistency()
                    after_backward = time.monotonic()
                    group_norms = {group['name']: torch.nn.utils.clip_grad_norm_(group['params'],
                        optimizer_settings['max_grad_norm'], error_if_nonfinite=True) for group in optimizer.param_groups}
                    norm = torch.stack(list(group_norms.values())).norm()
                    after_clip = time.monotonic()
                    optimizer.step()
                    after_optimizer = time.monotonic()
                    torch.mps.synchronize()
                    finished = time.monotonic()
                    elapsed = finished-started
                    progress['updates'] += 1
                    progress['labels'] += len(indices); progress['cursor'] += len(indices)
                    progress['epoch_labels'] += len(indices)
                    progress['training_elapsed_s'] += elapsed; progress['epoch_training_s'] += elapsed
                    add_metrics(progress['epoch_sums'], metrics, len(indices))
                    latest = dict(event='update', update=progress['updates'], epoch=epoch, labels=len(indices),
                        visual_contract=identity['cache']['visual_contract'],
                        unix_s=time.time(), batch_elapsed_s=elapsed, labels_per_second=len(indices)/elapsed,
                        gradient_norm=float(norm), gradient_group_norms={k: float(v) for k, v in group_norms.items()},
                        gradient_clipped=any(bool(v > optimizer_settings['max_grad_norm']) for v in group_norms.values()),
                        stage_wall_s=dict(batch=after_batch-started, forward=after_forward-after_batch,
                            loss=after_loss-after_forward, backward=after_backward-after_loss,
                            clipping=after_clip-after_backward, optimizer=after_optimizer-after_clip,
                            synchronize=finished-after_optimizer), **metrics)
                    if probe is not None:
                        latest['gradients'] = probe.finish()
                    log.write(json.dumps(latest, allow_nan=False)+'\n'); log.flush()
                    if progress['updates'] % settings['checkpoint_every_updates'] == 0:
                        save()
                    elif progress['updates'] % settings['report_every_updates'] == 0 or progress['updates'] == 1:
                        report()
                if stopped():
                    break
                if progress['epoch_labels'] != len(datasets['train']):
                    raise RuntimeError('A complete epoch must optimize every training observation once.')
                measures = {}
                for split in evaluation_splits:
                    measures[split] = evaluate(model, datasets[split], cache[split], settings, loss_settings,
                        device, stopped, lambda phase, **values: report(phase=phase, **values), split, objective_fn)
                    if measures[split] is None:
                        break
                if stopped():
                    break
                row = dict(event='epoch_completed', epoch=epoch, labels=progress['epoch_labels'],
                    visual_contract=identity['cache']['visual_contract'],
                    protocol_transitions=progress.get('protocol_transitions', []),
                    training_elapsed_s=progress['epoch_training_s'],
                    labels_per_second=progress['epoch_labels']/progress['epoch_training_s'],
                    training_batch_mean={key: value/progress['epoch_labels'] for key, value in progress['epoch_sums'].items()},
                    unix_s=time.time(), **measures)
                progress['epoch_history'].append(row)
                progress.update(epoch=epoch, cursor=0, order=None, epoch_labels=0, epoch_sums={}, epoch_training_s=0.)
                save(archive=True)
                log.write(json.dumps(row, allow_nan=False)+'\n'); log.flush()
                print(json.dumps(row, allow_nan=False), flush=True)
        final_status = 'paused' if stopped() else 'complete'
        save(final_status)
        return report(final_status, phase='stopped_by_request' if stopped() else 'complete')
