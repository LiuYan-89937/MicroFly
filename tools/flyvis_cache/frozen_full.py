"""Store and stream the frozen visual features for each registered observation."""
import json
import time
import numpy as np
import torch
from microfly.artifacts import file_identity, save_json, save_tensors
from microfly_flyvis.circuit import CircuitState
from .cache_loading import PrefetchedRouteBatches
from microfly.primitive.trajectory import DEGREE, AXES


class FeatureStore:
    """Preallocated arrays; an atomic progress checkpoint commits flushed array prefixes and stream states."""

    def __init__(self, directory, routes, model, *, label_shapes=None):
        self.directory = directory
        directory.mkdir(exist_ok=True)
        self.offsets = np.cumsum([0]+[len(route.label_frames) for route in routes]).tolist()
        count = self.offsets[-1]
        positions, width = model.flyvis.readout.cache_feature_shape
        if label_shapes is None:
            label_shapes = {'teacher_coefficients': [DEGREE+1, AXES],
                            **{key: [dimension] for key, dimension in model.CONDITION_DIMENSIONS}}
        self.label_fields = tuple(label_shapes)
        shapes = {'features': [count, positions, width], 'coverage': [count, positions],
                  **{key: [count, *shape] for key, shape in label_shapes.items()}}
        index = {'schema': 'frozen_flyvis_retinal_memmap_v1', 'dtype': 'float32', 'shapes': shapes,
                 'retinal_layout': model.flyvis.readout.cache_layout(),
                 'route_identifiers': [route.identifier for route in routes], 'offsets': self.offsets,
                 'labels': count, 'frames': sum(max(route.label_frames)+1 for route in routes)}
        index_path = directory/'index.json'
        self.arrays = {}
        if index_path.exists():
            if json.loads(index_path.read_text()) != index:
                raise ValueError('Existing feature arrays differ from the full route catalogue.')
            for name, shape in shapes.items():
                array = np.load(directory/f'{name}.npy', mmap_mode='r+', allow_pickle=False)
                if list(array.shape) != shape or array.dtype != np.float32:
                    raise ValueError('Invalid cached feature array header.')
                self.arrays[name] = array
        else:
            if any(directory.glob('*.npy')):
                raise ValueError('Incomplete cache initialization requires inspection before recovery.')
            for name, shape in shapes.items():
                self.arrays[name] = np.lib.format.open_memmap(directory/f'{name}.npy', mode='w+',
                                                            dtype=np.float32, shape=tuple(shape))
            self.flush()
            save_json(index_path, index)
        self.index = index

    def flush(self):
        for array in self.arrays.values():
            array.flush()

    def write(self, slot, part, features, coverage, route):
        local = part['supervised'].nonzero().flatten().tolist()
        if not local:
            return
        start = slot['labels']
        frames = tuple(slot['frame']+offset for offset in local)
        if frames != route.label_frames[start:start+len(local)]:
            raise ValueError('Feature records must preserve the registered frame order.')
        first = self.offsets[slot['route_index']]+start
        last = first+len(local)
        if not torch.isfinite(features).all():
            raise FloatingPointError('Nonfinite frozen feature.')
        self.arrays['features'][first:last] = features.numpy()
        self.arrays['coverage'][first:last] = coverage.numpy()
        for name in self.label_fields:
            self.arrays[name][first:last] = part[name][local].float().numpy()
        slot['labels'] += len(local)


def extract_split(model, routes, contract, config, directory, split, identity, stopped,
                  *, store_factory=FeatureStore, route_loader=None, route_horizon_s=None):
    store = store_factory(directory, routes, model)
    checkpoint_path = directory/'progress.pt'
    device = next(model.parameters()).device
    progress = {'next_route': 0, 'slots': [], 'labels': 0, 'frames': 0, 'chunks': 0,
                'completed_routes': 0, 'elapsed_s': 0.0}
    state = None
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if saved['schema'] != 'frozen_cache_progress_v1' or saved['identity'] != identity:
            raise ValueError('Feature extraction checkpoint identity differs.')
        progress = saved['progress']
        state = CircuitState(saved['stream_activity'].to(device)) if saved['stream_activity'] is not None else None
        if (state is None) != (not progress['slots']):
            raise ValueError('Saved visual state and route cursors disagree.')
        if saved['complete']:
            if progress['labels'] != store.index['labels'] or progress['completed_routes'] != len(routes):
                raise ValueError('Completed cache has inconsistent label counts.')
            save_json(directory/'status.json', {
                'status': 'complete', 'split': split, 'labels': progress['labels'],
                'checkpointed_labels': progress['labels'], 'total_labels': store.index['labels'],
                'frames': progress['frames'], 'total_frames': store.index['frames'],
                'completed_routes': progress['completed_routes'], 'total_routes': len(routes),
                'frames_per_second': progress['frames']/progress['elapsed_s'],
                'labels_per_second': progress['labels']/progress['elapsed_s'],
                'remaining_s': 0, 'elapsed_s': progress['elapsed_s'], 'unix_s': time.time()})
            return True
    started = time.perf_counter()
    previous_elapsed = progress['elapsed_s']
    start_frames, start_labels = progress['frames'], progress['labels']
    initial = model.initial_visual_state(1, device)
    committed_labels = progress['labels']
    stage_seconds = {'cpu_prepare_wait': 0.0, 'extract_and_transfer': 0.0,
                     'cache_write': 0.0, 'checkpoint': 0.0}

    def publish(status):
        elapsed = max(time.perf_counter()-started, torch.finfo(torch.float64).eps)
        frames_per_second = (progress['frames']-start_frames)/elapsed
        row = {'status': status, 'split': split, 'labels': progress['labels'],
               'checkpointed_labels': committed_labels, 'total_labels': store.index['labels'],
               'frames': progress['frames'], 'total_frames': store.index['frames'],
               'completed_routes': progress['completed_routes'], 'total_routes': len(routes),
               'frames_per_second': frames_per_second,
               'labels_per_second': (progress['labels']-start_labels)/elapsed,
               'remaining_s': (store.index['frames']-progress['frames'])/frames_per_second if frames_per_second else None,
               'elapsed_s': previous_elapsed+elapsed, 'unix_s': time.time(),
               'cache_device': config.cache_device, 'route_batch_size': config.cache_route_batch_size,
               'loader_workers': config.cache_loader_workers, 'stage_seconds': dict(stage_seconds)}
        save_json(directory/'status.json', row)
        return row

    def checkpoint(complete=False):
        nonlocal committed_labels
        checkpoint_started = time.perf_counter()
        store.flush()
        progress['elapsed_s'] = previous_elapsed+time.perf_counter()-started
        save_tensors(checkpoint_path, {'schema': 'frozen_cache_progress_v1', 'identity': identity,
                                     'complete': complete, 'progress': progress,
                                     'stream_activity': state.activity.detach().cpu() if state is not None else None})
        committed_labels = progress['labels']
        stage_seconds['checkpoint'] += time.perf_counter()-checkpoint_started

    model.eval()
    if not checkpoint_path.exists():
        checkpoint()
    publish('caching')
    loader_options = {} if route_loader is None else {'route_loader': route_loader}
    # Observation datasets own their future-label window. A frozen visual
    # encoder's navigation-head horizon need not match that dataset window.
    horizon_s = model.config.horizon_s if route_horizon_s is None else route_horizon_s
    with PrefetchedRouteBatches(routes, progress, contract, config, horizon_s, **loader_options) as batches, \
            (directory/'progress.jsonl').open('a') as log:
        while (progress['slots'] or progress['next_route'] < len(routes)) and not stopped():
            added = 0
            while len(progress['slots']) < config.cache_route_batch_size and progress['next_route'] < len(routes):
                index = progress['next_route']
                progress['next_route'] += 1
                progress['slots'].append({'route_index': index, 'frame': 0, 'labels': 0})
                added += 1
            if added:
                extra = initial.activity.expand(added, -1)
                state = CircuitState(extra if state is None else torch.cat((state.activity, extra), dim=0))
            stage_started = time.perf_counter()
            batch = next(batches)
            stage_seconds['cpu_prepare_wait'] += time.perf_counter()-stage_started
            if batch.cursors != tuple((slot['route_index'], slot['frame']) for slot in progress['slots']):
                raise RuntimeError('Prefetched routes differ from committed recurrent streams.')
            length, parts = batch.length, batch.parts
            stage_started = time.perf_counter()
            features, coverage, state = model.flyvis.frozen_feature_sequence(
                batch.depth.to(device), batch.supervised, state, batch.elapsed)
            features, coverage = features.cpu(), coverage.cpu()
            stage_seconds['extract_and_transfer'] += time.perf_counter()-stage_started
            stage_started = time.perf_counter()
            offset = 0
            for slot, part in zip(progress['slots'], parts):
                count = int(part['supervised'].sum())
                store.write(slot, part, features[offset:offset+count], coverage[offset:offset+count],
                            routes[slot['route_index']])
                offset += count
                slot['frame'] += length
            progress['labels'] += offset
            progress['frames'] += len(parts)*length
            progress['chunks'] += 1
            stage_seconds['cache_write'] += time.perf_counter()-stage_started
            keep = []
            for index, slot in enumerate(progress['slots']):
                route = routes[slot['route_index']]
                if slot['frame'] == max(route.label_frames)+1:
                    if slot['labels'] != len(route.label_frames):
                        raise RuntimeError('Finished route is missing registered labels.')
                    progress['completed_routes'] += 1
                else:
                    keep.append(index)
            progress['slots'] = [progress['slots'][index] for index in keep]
            state = CircuitState(state.activity[keep]) if keep else None
            if progress['chunks'] % config.cache_checkpoint_every_chunks == 0:
                checkpoint()
            if progress['chunks'] % config.cache_report_every_chunks == 0:
                row = publish('caching')
                log.write(json.dumps(row)+'\n'); log.flush()
        complete = not progress['slots'] and progress['next_route'] == len(routes)
        if complete and (progress['labels'] != store.index['labels'] or progress['frames'] != store.index['frames']):
            raise RuntimeError('Feature cache did not cover the entire registered manifest.')
        checkpoint(complete)
        publish('complete' if complete else 'paused')
        return complete
