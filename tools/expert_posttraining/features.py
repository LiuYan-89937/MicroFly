"""Feature-only adapter for the existing CPU batched, resumable FlyVis cache."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from microfly.artifacts import save_json
from microfly.resources import model_contract_matches
from tools.expert_posttraining.configuration import collection_camera, load, require_storage


class ExpertRoute:
    def __init__(self, route, *, observation_contract, horizon_s):
        self.route = route
        self.record = json.loads(route.sequence.read_text())
        record = self.record
        metadata = json.loads((route.sequence.parent/'observations.json').read_text())
        checks = {
            'schema': (record['schema'], 'expert_posttraining_route_v1'),
            'dataset_horizon_s': (record['horizon_s'], horizon_s),
            'observation_status': (metadata['status'], 'complete'),
            'frames': (record['frames'], metadata['frames']),
            'camera': (metadata['camera'], observation_contract['camera']),
            'state_sample_period_s': (record['sample_period_s'], observation_contract['sample_period_s']),
            'observation_sample_period_s': (metadata['sample_period_s'], observation_contract['sample_period_s']),
            'label_frames': (tuple(record['label_frames']), route.label_frames),
        }
        mismatches = {key: dict(actual=actual, expected=expected)
                      for key, (actual, expected) in checks.items() if actual != expected}
        if mismatches:
            raise ValueError(f'Expert route contract mismatch at {route.sequence}: {mismatches}')
        with np.load(route.sequence.parent/record['depth_file'], allow_pickle=False) as archive:
            self.depth = archive['depth_m']
        expected = (record['frames'], 1, observation_contract['height'], observation_contract['width'])
        if self.depth.shape != expected or self.depth.dtype != np.float32:
            raise ValueError('Depth archive shape/dtype differs from its committed route.')
        self.supervised = torch.zeros(record['frames'], dtype=torch.bool)
        self.supervised[list(route.label_frames)] = True

    def chunks(self, length, *, start_frame=0):
        for start in range(start_frame, self.record['frames'], length):
            end = min(start+length, self.record['frames'])
            yield dict(depth_m=torch.from_numpy(self.depth[start:end]), supervised=self.supervised[start:end],
                       elapsed_s=torch.full((end-start,), self.record['sample_period_s']),
                       frame_start=start, frame_end=end)


def freeze_for_cache(model):
    from microfly_flyvis.frozen_current import FrozenSynapticCurrent

    model.eval().requires_grad_(False)
    model.flyvis.circuit.current_operator = FrozenSynapticCurrent(model.flyvis.circuit)
    return model


@torch.no_grad()
def cache(config_path, *, model_factory=None, label_contract='physical_PVA_2s_task_direction_free_endpoint',
          route_loader=ExpertRoute, stopped=None, extractor=None):
    path, config, runtime, output, _, _ = load(config_path)
    from microfly_flyvis.config import load_config
    from tools.flyvis_cache.continuous_data import RegisteredRoute
    from tools.flyvis_cache.frozen_full import FeatureStore, extract_split
    from tools.base_online_finetune.sequence_initialization import initialize_from_teacher
    from tools.base_online_finetune.sequence_model import SequencePrimitiveModel
    require_storage(config, output)
    torch.set_num_threads(config['cache']['cpu_threads'])
    model_config = load_config(Path(runtime['paths']['model_config']))
    if model_factory is None:
        checkpoint = (path.parent/config['dataset']['base_checkpoint']).resolve(strict=True)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        trajectory = dict(saved['identity']['trajectory'], representation=SequencePrimitiveModel.free_endpoint_representation)
        model, inheritance = initialize_from_teacher(model_config, torch.device('cpu'), saved, trajectory, saved['identity']['dynamics'])
    else:
        model, inheritance = model_factory(model_config, config)
    freeze_for_cache(model)
    inheritance['optimizer_initialization'] = 'not_created_dataset_collection_only'
    save_json(output/'inheritance.json', inheritance)
    manifest = json.loads((output/'manifest.json').read_text())
    routes = []
    for row in manifest['sequences']:
        sequence = output/row['file']
        record = json.loads(sequence.read_text())
        routes.append(RegisteredRoute(row['id'], 'train', row['scene_id'], sequence, tuple(record['label_frames'])))
    directory = output/'cache'; directory.mkdir(exist_ok=True)
    camera, _ = collection_camera(model_config, config)
    contract = dict(camera=camera, height=model_config.height,
                    width=model_config.width, sample_period_s=model_config.sample_period_s)
    identity = dict(configuration=config, model=model_config.identity(), contract=contract,
                    label_contract=label_contract,
                    cache_boundary='signed_per_position_activity_and_coverage_before_any_trainable_readout')
    contract_path = directory/'contract.json'
    if contract_path.exists():
        saved = json.loads(contract_path.read_text())
        if (not model_contract_matches(saved.get('model', {}), identity['model'])
                or dict(saved, model=identity['model']) != identity):
            raise ValueError('Existing features belong to a different visual contract.')
        identity = saved
    else:
        save_json(contract_path, identity)
    stop = lambda: (output/'STOP').exists() or (stopped is not None and stopped())
    if extractor is not None:
        return extractor(model, routes, contract, config['cache'], output, stop)
    # Reuse the complete ordered-stream engine, CPU CSR operator, parallel input
    # readers, memory maps and atomic recurrent-state checkpointing.
    def store(directory, routes, model):
        return FeatureStore(directory, routes, model, label_shapes={})
    return extract_split(model, routes, contract, SimpleNamespace(**config['cache']), directory, 'train',
                         identity, stop,
                         store_factory=store, route_loader=route_loader,
                         route_horizon_s=config['dataset']['horizon_s'])
