"""Reuse committed visual arrays while giving task conditions their own dataset view."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from microfly.artifacts import atomic_write, file_identity, save_json
from microfly.resources import model_contract_matches, recorded_asset_path
from microfly.primitive.trajectory import PrimitiveTrajectory


def cache_identity(source, identity, contract_path):
    """Check the existing cache contract and file metadata without rereading visual tensors."""
    source = Path(source).resolve(strict=True)
    previous = json.loads((source / 'identity.json').read_text())
    for name in ('source_manifest', 'label_counts', 'cache_boundary', 'initialization'):
        if previous[name] != identity[name]:
            raise ValueError(f'Cached dataset differs in {name}.')
    condition_fields = {'goal_mode', 'condition_scaling'}
    model = {k: v for k, v in identity['model'].items() if k not in condition_fields}
    cached_model = {k: v for k, v in previous['model'].items() if k not in condition_fields}
    if not model_contract_matches(cached_model, model):
        raise ValueError('Cached visual observations and the requested model differ.')
    for path in (Path(identity['source_manifest']), Path(cached_model['graph']), Path(cached_model['camera'])):
        if previous['files'][str(path)] != file_identity(recorded_asset_path(path)):
            raise ValueError(f'Cached source changed: {path}')
    contracts = [Path(path) for path in previous['files'] if Path(path).name == contract_path.name]
    if len(contracts) != 1 or json.loads(recorded_asset_path(contracts[0]).read_text()) != json.loads(contract_path.read_text()):
        raise ValueError('Cached depth/time observation contract differs.')
    files = [source / 'identity.json', source / 'cache/routes.json', source / 'cache/workload.json']
    for split, count in identity['label_counts'].items():
        directory = source / 'cache' / split
        status = json.loads((directory / 'status.json').read_text())
        index = json.loads((directory / 'index.json').read_text())
        if (index['schema'] != 'frozen_flyvis_retinal_memmap_v1' or index['labels'] != count
                or status['status'] != 'complete' or status['checkpointed_labels'] != count):
            raise ValueError('Cache reuse requires every registered label to be committed.')
        files.extend((directory / 'status.json', directory / 'index.json'))
        for name, shape in index['shapes'].items():
            path = directory / f'{name}.npy'
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if list(array.shape) != shape or array.dtype != np.float32:
                raise ValueError(f'Cached array header differs: {path}')
            files.append(path)
    return {'source_run': str(source), 'goal_mode': identity['model']['goal_mode'],
            'horizon_s': model['horizon_s'],
            'files': {str(path): file_identity(path) for path in files}}


def prepare_cache(directory, provenance):
    """Hard-link immutable inputs, and atomically create only the new local-goal arrays."""
    directory = Path(directory)
    source = Path(provenance['source_run']) / 'cache'
    record = directory / 'reuse.json'
    if record.exists():
        previous = json.loads(record.read_text())
        if previous['provenance'] != provenance:
            raise ValueError('Reused cache provenance changed; preserve the current run.')
        for name, metadata in previous['local_goal_files'].items():
            if file_identity(directory / name) != metadata:
                raise ValueError('Committed local-goal input changed.')
        return
    directory.mkdir(exist_ok=True)
    for name in ('routes.json', 'workload.json'):
        save_json(directory / name, json.loads((source / name).read_text()))
    goal_files, summaries = {}, {}
    for split in ('train', 'test'):
        origin, target = source / split, directory / split
        target.mkdir(exist_ok=True)
        index = json.loads((origin / 'index.json').read_text())
        for name in index['shapes']:
            if name == 'goal_relative':
                continue
            src, dst = origin / f'{name}.npy', target / f'{name}.npy'
            if dst.exists():
                if not os.path.samefile(src, dst):
                    raise ValueError(f'Reused array does not refer to its source: {dst}')
            else:
                os.link(src, dst)
        # Coefficients already use seconds and the observation's body frame with p(0)=0.
        # Reuse the trajectory implementation; do not apply time normalization twice.
        coefficients = torch.from_numpy(np.load(origin / 'teacher_coefficients.npy', allow_pickle=False)).double()
        if not torch.isfinite(coefficients).all() or torch.count_nonzero(coefficients[:, 0]):
            raise ValueError('Teacher trajectories must be finite and start at the body-frame origin.')
        goals = PrimitiveTrajectory(coefficients, provenance['horizon_s']).endpoint.float().numpy()
        goal_path = target / 'goal_relative.npy'
        atomic_write(goal_path, lambda stream: np.save(stream, goals, allow_pickle=False))
        goal_files[str(goal_path.relative_to(directory))] = file_identity(goal_path)
        distances = np.linalg.norm(goals, axis=-1)
        summaries[split] = {'labels': len(goals), 'mean_distance_m': float(distances.mean()),
                            'minimum_distance_m': float(distances.min()),
                            'maximum_distance_m': float(distances.max()),
                            'first_goal_relative_m': goals[0].tolist()}
        index.update(goal_mode=provenance['goal_mode'], horizon_s=provenance['horizon_s'])
        save_json(target / 'index.json', index)
        status = json.loads((origin / 'status.json').read_text())
        status.update(reused=True, source_cache=str(origin), goal_mode=provenance['goal_mode'])
        save_json(target / 'status.json', status)
    save_json(record, {'provenance': provenance, 'local_goal_files': goal_files,
                       'goal_summary': summaries, 'visual_arrays_copied': False,
                       'visual_forward_passes': 0})
