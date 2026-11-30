"""Continuous FlyVis activity and a shared, full-resolution retinal readout."""
from math import ceil

import torch
from torch import nn

from .circuit import CircuitState, FlyVisCircuit
from .retinal_readout import RetinalReadout
from .retinal import RetinalDepthAdapter, retinal_layout
from .motion_readout import MotionReadout


class FlyVisEncoder(nn.Module):
    def __init__(self, graph, vision, retina, circuit):
        super().__init__()
        uv, inputs, outputs, cell_types = retinal_layout(graph)
        self.node_count = graph.node_count
        self.initial_duration_s = vision.initial_duration_s
        self.neutral_stimulus = retina.neutral_stimulus
        self.register_buffer('input_nodes', inputs)
        self.adapter = RetinalDepthAdapter(vision, retina, uv)
        self.circuit = FlyVisCircuit(graph, circuit)
        self.readout = RetinalReadout(uv, outputs, cell_types, self.adapter.directions, vision)
        self.motion_readout = MotionReadout(vision.model_dim, vision.motion_hidden_dim)

    def _input_current(self, current):
        batch = current.shape[0]
        return current.new_zeros(batch, self.node_count).scatter(
            1, self.input_nodes.flatten()[None].expand(batch, -1),
            current[:, None].expand(-1, self.input_nodes.shape[0], -1).reshape(batch, -1))

    def _stimulus(self, depth_m):
        current, coverage = self.adapter(depth_m)
        return self._input_current(current), coverage

    @torch.no_grad()
    def initial_state(self, batch_size):
        """Neutral initialization at a stream boundary; no epoch cache or learned history reuse."""
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError('State batch size must be a positive integer.')
        state = self.circuit.initial_state(1)
        if self.initial_duration_s > 0:
            count = ceil(self.initial_duration_s / self.circuit.config.sample_period_s)
            elapsed = torch.tensor([self.initial_duration_s / count], dtype=torch.float32, device='cpu')
            current = state.activity.new_full((1, self.input_nodes.shape[1]), self.neutral_stimulus)
            stimulus = self._input_current(current)
            for _ in range(count):
                state = self.circuit(stimulus, state, elapsed_s=elapsed)
        return CircuitState(state.activity.expand(batch_size, -1).detach())

    def reset_state(self, state, reset_mask):
        """Reset only streams that crossed a route boundary; keep gradients on other streams."""
        if reset_mask.dtype != torch.bool or reset_mask.shape != (state.activity.shape[0],):
            raise ValueError('Stream reset mask must be a boolean vector of batch size.')
        initial = self.initial_state(state.activity.shape[0])
        return CircuitState(torch.where(reset_mask.to(state.activity.device)[:, None],
                                        initial.activity, state.activity))

    def _state(self, state, batch_size, device):
        if state is None:
            return self.initial_state(batch_size)
        if state.activity.shape != (batch_size, self.node_count) or state.activity.device != device:
            raise ValueError('Recurrent state must match the stream batch, node count and device.')
        return state

    def forward(self, depth_m, state=None, elapsed_s=None):
        if elapsed_s is None:
            raise ValueError('Continuous inference requires each frame\'s real elapsed time.')
        stimulus, coverage = self._stimulus(depth_m)
        state = self._state(state, depth_m.shape[0], depth_m.device)
        state = self.circuit(stimulus, state, elapsed_s=elapsed_s)
        return self.readout(state.activity[:, self.readout.output_nodes], coverage), state

    def observe_sequence(self, depth_m, state, elapsed_s, *, capture=True):
        if depth_m.ndim != 5 or depth_m.shape[1] == 0 or elapsed_s is None:
            raise ValueError('A continuous clip needs [B, L, 1, H, W] depths and elapsed times.')
        batch, length = depth_m.shape[:2]
        stimulus, coverage = self._stimulus(depth_m.flatten(0, 1))
        state = self._state(state, batch, depth_m.device)
        timings = self.circuit.sequence_timing(elapsed_s, batch, length, stimulus.device)
        prepared_current = self.circuit.prepare_current()
        activity = []
        for index, frame in enumerate(stimulus.unflatten(0, (batch, length)).unbind(1)):
            state = self.circuit(frame, state, timing=timings[index], prepared_current=prepared_current)
            if capture:
                activity.append(state.activity[:, self.readout.output_nodes])
        if not capture:
            return None, None, state
        values = torch.stack(activity, dim=1).flatten(0, 1)
        return values, coverage, state

    def _sequence(self, depth_m, state, elapsed_s, *, capture, motion=False):
        values, coverage, state = self.observe_sequence(depth_m, state, elapsed_s, capture=capture)
        if not capture:
            return None, None, state
        tokens = self.readout(values, coverage)
        displacement = self.motion_readout(tokens.features).unflatten(0, depth_m.shape[:2]) if motion else None
        return tokens, displacement, state

    @torch.no_grad()
    def frozen_feature_sequence(self, depth_m, supervised, state=None, elapsed_s=None):
        if any(parameter.requires_grad for parameter in self.circuit.parameters()):
            raise ValueError('Feature caching requires a frozen circuit.')
        values, coverage, state = self.observe_sequence(depth_m, state, elapsed_s)
        mask = supervised.flatten().to(values.device)
        features, measured = self.readout.capture_features(values[mask], coverage[mask])
        return features, measured, state

    def forward_sequence(self, depth_m, state=None, elapsed_s=None):
        """Process all real frames; return state for the next contiguous chunk without detaching."""
        tokens, _, state = self._sequence(depth_m, state, elapsed_s, capture=True)
        return tokens, state

    def forward_sequence_with_motion(self, depth_m, state=None, elapsed_s=None):
        return self._sequence(depth_m, state, elapsed_s, capture=True, motion=True)

    def advance_sequence(self, depth_m, state=None, elapsed_s=None):
        """Advance real history without an unused spatial readout."""
        return self._sequence(depth_m, state, elapsed_s, capture=False)[2]
