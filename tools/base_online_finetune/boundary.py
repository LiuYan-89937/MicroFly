"""Fixed positional boundaries and learned terminal motion/time for one quintic."""
from microfly.resources import model_contract_matches
from dataclasses import dataclass
import math

import torch
from torch import nn

from tools.flyvis_cache.primitive_model import GoalPrimitiveModel
from microfly_flyvis.frozen_current import FrozenSynapticCurrent
from microfly.planner.trajectory import quintic_coefficients, sample_polynomial
from .device_transfer import differentiable_transfer


def cpu_double(value, diagnostics, name):
    """Separate device transfer from precision conversion; keep both autograd edges."""
    host = differentiable_transfer(value, 'cpu', value.dtype)
    converted = host.to(dtype=torch.float64)
    diagnostics[name+'_source'] = host.detach()
    diagnostics[name+'_converted'] = converted.detach()
    if not torch.isfinite(converted).all():
        raise FloatingPointError(f'Nonfinite boundary input at {name}.')
    return converted


@dataclass(frozen=True)
class BoundaryTrajectory:
    normalized_coefficients: torch.Tensor  # [...,6,3], u=t/T
    horizon_s: torch.Tensor                # [...], one duration per observation

    @property
    def coefficients(self):
        orders = torch.arange(6, device=self.horizon_s.device, dtype=self.horizon_s.dtype)
        return self.normalized_coefficients / self.horizon_s[..., None, None]**orders[:, None]

    @property
    def endpoint(self):
        return self.normalized_coefficients.sum(-2)

    def select(self, index):
        return BoundaryTrajectory(self.normalized_coefficients[index], self.horizon_s[index])

    def sample_normalized(self, fractions):
        values = sample_polynomial(self.normalized_coefficients.unsqueeze(-3), self.horizon_s[..., None], fractions)
        return type(values)(*(getattr(values, key).squeeze(-3) for key in
                              ('position', 'velocity', 'acceleration', 'jerk')))


class BoundaryPrimitiveModel(GoalPrimitiveModel):
    """Keep the visual/attention stack; predict terminal motion residuals and time."""
    representation = 'fixed_endpoint_terminal_motion_time_v1'

    def __init__(self, config, trajectory):
        super().__init__(config)
        lower, upper = trajectory['duration_range_s']
        initial = trajectory['initial_duration_s']
        if not all(math.isfinite(x) for x in (lower, upper, initial)) or not 0 < lower < initial < upper:
            raise ValueError('Initial duration must be strictly inside the positive duration range.')
        self.register_buffer('duration_bounds', torch.tensor([lower, upper], dtype=torch.float32))
        layer = self.coefficient_head.output_projection
        self.coefficient_head.output_projection = nn.Linear(layer.in_features, 7)

    def _predict(self, temporal, velocity, acceleration, goal_relative, desired_speed):
        self.forward_diagnostics = {}
        def observe(name, value):
            sample = value.detach().cpu()
            self.forward_diagnostics[name] = sample
            if not torch.isfinite(sample).all():
                raise FloatingPointError(f'Nonfinite boundary forward at {name}.')
        features = self.condition_features(temporal, velocity, acceleration, goal_relative, desired_speed)
        # CPU double precision keeps the boundary solve accurate. Transfers retain autograd.
        outputs = self.coefficient_head(features)
        raw = cpu_double(outputs, self.forward_diagnostics, 'head_transfer')
        observe('cpu_double_outputs', raw)
        bounds = cpu_double(self.duration_bounds, self.forward_diagnostics, 'bounds_transfer')
        lower, upper = bounds.unbind()
        duration = lower + (upper-lower)*raw[..., 6].sigmoid()
        observe('duration', duration)
        velocity, acceleration, goal = (cpu_double(x, self.forward_diagnostics, name) for name, x in
            zip(('velocity_transfer', 'acceleration_transfer', 'goal_transfer'), (velocity, acceleration, goal_relative), strict=True))
        observe('velocity', velocity)
        observe('acceleration', acceleration)
        observe('goal', goal)
        terminal_velocity = velocity + acceleration*duration[..., None] + raw[..., :3]
        terminal_acceleration = acceleration + raw[..., 3:6]
        normalized = quintic_coefficients(torch.zeros_like(velocity), velocity, acceleration,
            goal, terminal_velocity, terminal_acceleration, duration)
        observe('normalized_coefficients', normalized)
        return BoundaryTrajectory(normalized, duration)

    def forward_sequence(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, elapsed_s, state=None):
        prefix = depth_m.shape[:2]
        if any(x.shape[:2] != prefix for x in (velocity, acceleration, goal_relative, desired_speed)):
            raise ValueError('Every condition must align with its depth frame.')
        if state is None:
            state = self.initial_visual_state(depth_m.shape[0], depth_m.device)
        temporal, state = self.flyvis.forward_sequence(depth_m, state, elapsed_s)
        prediction = self._predict(temporal, *(x.flatten(0, 1) for x in
                                    (velocity, acceleration, goal_relative, desired_speed)))
        return BoundaryTrajectory(prediction.normalized_coefficients.unflatten(0, prefix),
                                  prediction.horizon_s.unflatten(0, prefix)), state

    def forward_sequence_with_motion(self, *args, **kwargs):
        raise NotImplementedError('This single-forward model has no trainable motion auxiliary objective.')




def initialize_from_supervised(perception, saved, trajectory):
    """Initialize from the completed supervised base, without any optimizer state."""
    if (saved['schema'] != 'frozen_cached_head_training_v2'
            or not model_contract_matches(saved['identity']['model'], perception.model.config.identity())
            or saved['progress']['cursor'] != 0):
        raise ValueError('A matching completed supervised epoch is required for fresh fine-tuning.')
    model, record = _initialize_boundary(perception, saved, trajectory)
    record['optimizer_initialization'] = 'fresh_adamw'
    record['source_schema'] = saved['schema']
    return model, record


def _initialize_boundary(perception, saved, trajectory):
    """Map source terminal derivatives analytically; preserve all shared weights."""
    source = perception.model
    source.load_state_dict(saved['model'], strict=True)
    for name, parameter in source.named_parameters():
        parameter.requires_grad_(not name.startswith('flyvis.') or name.startswith('flyvis.readout.encoder.'))
    source_parameter_names = [name for name, p in source.named_parameters() if p.requires_grad]
    model = BoundaryPrimitiveModel(source.config, trajectory)
    state = dict(saved['model'])
    changed = ['coefficient_head.output_projection.weight', 'coefficient_head.output_projection.bias']
    duration = trajectory['initial_duration_s']
    if duration != source.config.horizon_s:
        raise ValueError('Weight migration must use the original trajectory duration.')
    # d/dt and d²/dt² of c3*t³+c4*t⁴+c5*t⁵, ordered by derivative then xyz.
    matrix = torch.zeros((7, 9), dtype=torch.float64)
    for axis in range(3):
        for offset, power in enumerate((3, 4, 5)):
            matrix[axis, 3*offset+axis] = power*duration**(power-1)
            matrix[3+axis, 3*offset+axis] = power*(power-1)*duration**(power-2)
    for name in changed:
        state[name] = (matrix @ state[name].cpu().double()).float()
    lower, upper = trajectory['duration_range_s']
    state[changed[1]][6] = math.log((duration-lower)/(upper-duration))
    state['duration_bounds'] = model.duration_bounds
    model.load_state_dict(state, strict=True)
    model.to(perception.device)
    model.flyvis.to('cpu')
    model.flyvis.readout.encoder.to(perception.device)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith('flyvis.') or name.startswith('flyvis.readout.encoder.'))
    model.flyvis.circuit.current_operator = FrozenSynapticCurrent(model.flyvis.circuit)
    model.train()
    model.flyvis.circuit.eval()
    perception.set_model(model)
    return model, dict(source_progress=saved['progress'], output_parameters_reset=changed,
        shared_weights_preserved=True, duration_initialized_s=duration,
        mapping='old terminal velocity/acceleration at 2s; new endpoint equals input goal',
        source_parameter_names=source_parameter_names)
