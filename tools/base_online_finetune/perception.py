"""Load the selected supervised base and frozen CPU visual circuit."""
from microfly.resources import model_contract_matches
import torch
from microfly_flyvis.config import load_config
from tools.flyvis_cache.primitive_model import GoalPrimitiveModel
from microfly_flyvis.frozen_current import FrozenSynapticCurrent


class FrozenPerception:
    def __init__(self, config, *, model=None, base_progress=None):
        self.device = torch.device(config['runtime']['device'])
        self.config = load_config(config['paths']['model_config'])
        if self.config.condition_scaling != 'none':
            raise ValueError('The frozen visual runtime requires raw physical conditions.')
        if model is None:
            if self.config.goal_mode != 'teacher_endpoint':
                raise ValueError('Default fine-tuning initialization requires the local-goal base.')
            saved = torch.load(config['paths']['checkpoint'], map_location='cpu', weights_only=True)
            if saved['schema'] != 'frozen_cached_head_training_v2' or not model_contract_matches(saved['identity']['model'], self.config.identity()):
                raise ValueError('The supervised checkpoint does not match the selected model configuration.')
            if saved['progress']['cursor'] != 0:
                raise ValueError('Initialization requires a complete supervised epoch checkpoint.')
            model = GoalPrimitiveModel(self.config)
            model.load_state_dict(saved['model'], strict=True)
            model.eval().requires_grad_(False)
            base_progress = saved['progress']
        elif model.config.identity() != self.config.identity() or base_progress is None:
            raise ValueError('An injected model must match the visual runtime and include its source progress.')
        self.model = model
        self.model.to(self.device)
        self.model.flyvis.to('cpu')
        self.model.flyvis.readout.encoder.to(self.device)
        self.model.flyvis.circuit.current_operator = FrozenSynapticCurrent(self.model.flyvis.circuit)
        self.features, self.coverage = {}, {}
        self.base_progress = base_progress
