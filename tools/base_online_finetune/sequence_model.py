"""Piecewise trajectories with either a hard or independently learned endpoint."""
from microfly.resources import model_contract_matches
import math

import torch
from torch import nn

from microfly.planner.piecewise import PiecewiseQuintic, two_piece_minimum_jerk
from tools.flyvis_cache.primitive_model import GoalPrimitiveModel
from microfly_flyvis.frozen_current import FrozenSynapticCurrent
from .boundary import cpu_double


class SequencePrimitiveModel(GoalPrimitiveModel):
    representation = 'two_quintic_waypoint_terminal_motion_time_v1'
    free_endpoint_representation = 'two_quintic_waypoint_free_endpoint_terminal_motion_time_v2'
    fixed_window_representation = 'two_quintic_free_endpoint_fixed_time_reference_boundary_v3'
    representations = (representation, free_endpoint_representation, fixed_window_representation)

    def __init__(self, config, trajectory, dynamics):
        super().__init__(config)
        self.representation = trajectory['representation']
        if self.representation not in self.representations:
            raise ValueError('Unknown sequence trajectory representation.')
        self.fixed_window = self.representation == self.fixed_window_representation
        self.free_endpoint = self.representation != type(self).representation
        self.fixed_duration = trajectory.get('fixed_duration_s') if self.fixed_window else None
        if self.fixed_window and (self.fixed_duration is None or not math.isfinite(self.fixed_duration) or self.fixed_duration <= 0):
            raise ValueError('Fixed-window decoding requires a positive fixed duration.')
        lower, upper = trajectory['duration_range_s']
        initial = trajectory['initial_duration_s']
        if not 0 < lower < initial < upper:
            raise ValueError('Initial duration must lie inside positive duration bounds.')
        self.register_buffer('duration_bounds', torch.tensor([lower, upper], dtype=torch.float32))
        self.register_buffer('motion_limits', torch.tensor([dynamics['speed_limit_mps'],
            dynamics['horizontal_acceleration_limit_mps2'], *dynamics['vertical_acceleration_range_mps2']], dtype=torch.float32))
        layer = self.coefficient_head.output_projection
        self.coefficient_head.output_projection = nn.Linear(layer.in_features, 13 if self.free_endpoint else 10)
        nn.init.zeros_(self.coefficient_head.output_projection.weight)
        nn.init.zeros_(self.coefficient_head.output_projection.bias)
        with torch.no_grad():
            self.coefficient_head.output_projection.bias[9] = math.log((initial-lower)/(upper-initial))

    def _predict(self, temporal, velocity, acceleration, goal_relative, desired_speed, *, world_from_body, previous_trajectory=None, reference_pva=None):
        self.forward_diagnostics = {}
        fused = self.condition_features(temporal, velocity, acceleration, goal_relative, desired_speed)
        if previous_trajectory is not None:
            if not hasattr(self, 'preference_encoder'):
                raise ValueError('A trajectory-preference encoder has not been configured.')
            fused = fused + self.preference_encoder(previous_trajectory.to(fused))
        return self.decode_raw(self.coefficient_head(fused), velocity, acceleration, goal_relative,
                               desired_speed, world_from_body=world_from_body, reference_pva=reference_pva)

    def decode_raw(self, raw, velocity, acceleration, goal_relative, desired_speed, *, world_from_body, reference_pva=None):
        """Shared boundary decoder, independent of the number of learned candidates."""
        raw = cpu_double(raw, self.forward_diagnostics, 'head')
        velocity, acceleration, goal, desired, rotation = [cpu_double(value, self.forward_diagnostics, name)
            for name, value in zip(('velocity', 'acceleration', 'goal', 'desired', 'rotation'),
                (velocity, acceleration, goal_relative, desired_speed, world_from_body), strict=True)]
        bounds = self.duration_bounds.cpu().double()
        duration = (torch.full_like(raw[..., 9], self.fixed_duration) if self.fixed_window else
                    bounds[0]+(bounds[1]-bounds[0])*raw[..., 9].sigmoid())
        vmax, amax, azmin, azmax = self.motion_limits.cpu().double().unbind()
        if bool((desired >= vmax).any()) or bool((desired <= 0).any()):
            raise ValueError('Desired speed must lie inside the configured speed envelope.')
        norm = goal.norm(dim=-1, keepdim=True)
        if bool((norm <= 0).any()):
            raise ValueError('A local task must have a nonzero displacement.')
        reference = desired*goal/norm
        zv = reference/(vmax.square()-reference.square().sum(-1, keepdim=True)).sqrt()+raw[..., 3:6]
        terminal_velocity = vmax*zv/(1+zv.square().sum(-1, keepdim=True)).sqrt()
        az = torch.einsum('...ij,...j->...i', rotation, raw[..., 6:9])
        horizontal = amax*az[..., :2]/(1+az[..., :2].square().sum(-1, keepdim=True)).sqrt()
        vertical = (azmin+azmax)/2+(azmax-azmin)/2*az[..., 2:3].tanh()
        terminal_acceleration = torch.einsum('...ji,...j->...i', rotation, torch.cat((horizontal, vertical), -1))
        # The guide remains an input; endpoint freedom is scaled by input distance,
        # never by a quantity the network can shrink to change its own units.
        endpoint = goal + norm.detach()*raw[..., 10:13] if self.free_endpoint else goal
        start = torch.stack((torch.zeros_like(velocity), velocity, acceleration), -2)
        if reference_pva is not None:
            if not self.fixed_window:
                raise ValueError('Reference boundary requires fixed-window decoding.')
            start = cpu_double(reference_pva, self.forward_diagnostics, 'reference_pva')
            if start.shape != (*velocity.shape[:-1], 3, 3) or not bool(torch.isfinite(start).all()):
                raise ValueError('Reference PVA must be finite [batch, derivative, xyz].')
        midpoint = (start[..., 0, :]+endpoint)/2+raw[..., :3] if self.fixed_window else goal/2+raw[..., :3]
        coefficients = two_piece_minimum_jerk(*start.unbind(-2),
            midpoint, endpoint, terminal_velocity, terminal_acceleration, duration)
        if not bool(torch.isfinite(coefficients).all()):
            raise FloatingPointError('Nonfinite two-piece trajectory.')
        self.forward_diagnostics.update(start_pva=start.detach(), midpoint=midpoint.detach(), endpoint=endpoint.detach(), terminal_velocity=terminal_velocity.detach(),
            terminal_acceleration=terminal_acceleration.detach(), duration=duration.detach())
        return PiecewiseQuintic(coefficients, duration)

    def forward_sequence(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, world_from_body, elapsed_s, state=None):
        prefix = depth_m.shape[:2]
        if state is None:
            state = self.initial_visual_state(depth_m.shape[0], depth_m.device)
        temporal, state = self.flyvis.forward_sequence(depth_m, state, elapsed_s)
        prediction = self._predict(temporal, *(x.flatten(0, 1) for x in
            (velocity, acceleration, goal_relative, desired_speed)), world_from_body=world_from_body.flatten(0, 1))
        return prediction.unflatten(0, prefix), state

    def step(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, world_from_body, elapsed_s, state=None, previous_trajectory=None, reference_pva=None):
        if state is None:
            state = self.initial_visual_state(depth_m.shape[0], depth_m.device)
        temporal, state = self.flyvis(depth_m, state, elapsed_s)
        return self._predict(temporal, velocity, acceleration, goal_relative, desired_speed,
                             world_from_body=world_from_body, previous_trajectory=previous_trajectory, reference_pva=reference_pva), state


def initialize_sequence_model(perception, saved, trajectory, dynamics):
    if (saved['schema'] != 'frozen_cached_head_training_v2'
            or not model_contract_matches(saved['identity']['model'], perception.config.identity()) or saved['progress']['cursor'] != 0):
        raise ValueError('Sequence initialization requires the selected complete supervised checkpoint.')
    model = SequencePrimitiveModel(perception.config, trajectory, dynamics)
    state = model.state_dict()
    reset = {'coefficient_head.output_projection.weight', 'coefficient_head.output_projection.bias'}
    shared = []
    for name, value in saved['model'].items():
        if name in reset:
            continue
        if name not in state or state[name].shape != value.shape:
            raise ValueError(f'Shared parameter mismatch: {name}')
        state[name] = value
        shared.append(name)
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
    return model, dict(source_progress=saved['progress'], shared_parameters=shared,
        reset_parameters=sorted(reset), initialization='supervised_shared_layers_new_ten_output_head',
        optimizer_initialization='fresh_adamw', duration_initialized_s=trajectory['initial_duration_s'],
        old_output_layer_loaded=False, old_output_conversion=False)
