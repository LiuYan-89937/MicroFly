"""Inherit the complete teacher, optionally extending its endpoint output rows."""
import torch
from .sequence_model import SequencePrimitiveModel

from tools.teacher_training.config import new_model


def initialize_from_teacher(model_config, device, saved, trajectory, dynamics):
    if saved['schema'] != 'teacher_ten_output_training_v1':
        raise ValueError('Full-model initialization requires a ten-output teacher checkpoint.')
    progress, identity = saved['progress'], saved['identity']
    free_endpoint = trajectory['representation'] in (SequencePrimitiveModel.free_endpoint_representation,
                                                    SequencePrimitiveModel.fixed_window_representation)
    inherited_trajectory = dict(trajectory, representation=SequencePrimitiveModel.representation)
    inherited_trajectory.pop('fixed_duration_s', None)
    if (progress['epoch'] < 1 or progress['cursor'] != 0 or progress['order'] is not None
            or identity['trajectory'] != inherited_trajectory or identity['dynamics'] != dynamics):
        raise ValueError('Select a complete teacher epoch with the same trajectory and dynamics.')
    if identity['settings']['visual']['history_mode'] != 'route_continuous':
        raise ValueError('The selected teacher must use route-continuous visual history.')
    if any(progress['epoch'] < change['first_full_continuous_epoch']
           for change in progress.get('protocol_transitions', [])):
        raise ValueError('Select an epoch trained completely with continuous visual history.')
    if (model_config.initialization != 'official_optic_flow_checkpoint'
            or model_config.condition_scaling != 'none'
            or model_config.goal_mode != 'teacher_endpoint'):
        raise ValueError('Retain official frozen vision and raw local-goal conditions.')
    model = new_model(model_config, trajectory, dynamics, device)
    # Constants and the frozen circuit must agree before checkpoint loading can replace buffers.
    for name, value in model.state_dict().items():
        if name.startswith('flyvis.circuit.') or name in (
                'duration_bounds', 'motion_limits', 'condition_mean', 'condition_scale'):
            if not torch.equal(value.detach().cpu(), saved['model'][name]):
                raise ValueError(f'Teacher/runtime contract differs: {name}')
    state = dict(saved['model'])
    expanded = []
    if free_endpoint:
        for name in ('coefficient_head.output_projection.weight', 'coefficient_head.output_projection.bias'):
            source, target = state[name], model.state_dict()[name]
            if source.shape[0] != 10 or target.shape[0] != 13 or source.shape[1:] != target.shape[1:]:
                raise ValueError(f'Cannot extend teacher output: {name}')
            value = torch.zeros_like(target)
            value[:10].copy_(source.to(value))
            state[name] = value
            expanded.append(name)
    model.load_state_dict(state, strict=True)
    for name in expanded:
        value = model.state_dict()[name].detach().cpu()
        if not torch.equal(value[:10], saved['model'][name]) or bool(value[10:].count_nonzero()):
            raise RuntimeError(f'Teacher output inheritance failed: {name}')
    model.train()
    model.flyvis.circuit.eval()
    return model, dict(source_progress=progress,
        shared_parameters=[name for name in model.state_dict() if name not in expanded],
        expanded_parameters=expanded, inherited_output_rows=10, new_output_rows=3 if free_endpoint else 0,
        reset_parameters=[], initialization=('supervised_ten_output_free_endpoint' if free_endpoint else 'supervised_ten_output_full_model'),
        full_supervised_model_loaded=True, output_head_loaded=True,
        optimizer_initialization='fresh_adamw_for_geometric_objective', old_output_conversion=False)
