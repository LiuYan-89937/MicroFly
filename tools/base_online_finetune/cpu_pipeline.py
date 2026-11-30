"""CPU observation processing for fixed-size single-forward training batches."""
import numpy as np
import torch
from microfly.camera import native_sample_indices

from microfly_flyvis.circuit import CircuitState
from .perception import FrozenPerception


class DepthDecoder:
    """Select the exact existing resize pixels before copying/sanitizing native images."""
    def __init__(self, camera, height, width, byteorder):
        native = camera['camera']
        if byteorder not in ('little', 'big'):
            raise ValueError('Depth byte order must be explicit.')
        self.native_shape = (native['height'], native['width'])
        self.scalar = np.dtype('<f4' if byteorder == 'little' else '>f4')
        self.far = float(camera['far_m'])
        # Obtain the pixel indices from the original operator, including its exact rounding.
        self.rows = native_sample_indices(native['height'], height)
        self.columns = native_sample_indices(native['width'], width)

    def decode(self, message):
        formats = message.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type
        if ((message.height, message.width) != self.native_shape or
                message.pixel_format_type != formats.values_by_name['R_FLOAT32'].number):
            raise ValueError('Camera depth must match the configured native R_FLOAT32 image.')
        if message.step < message.width*self.scalar.itemsize or len(message.data) != message.height*message.step:
            raise ValueError('Depth buffer dimensions and stride disagree.')
        raw = np.ndarray(self.native_shape, dtype=self.scalar, buffer=message.data,
                         strides=(message.step, self.scalar.itemsize))
        selected = raw[self.rows[:, None], self.columns[None, :]].astype(np.float32, copy=False)
        sanitized = np.where(np.isfinite(selected) & (selected > 0), selected, np.float32(0))
        return torch.from_numpy(sanitized)[None], selected

    def guidance(self, depth, selected):
        return np.where(np.isposinf(selected), np.float32(self.far), depth.numpy()[0])


class FrozenBatchPerception(FrozenPerception):
    """Preserve every temporal step; materialize spatial features only when requested."""
    def __init__(self, config, *, model=None, base_progress=None):
        super().__init__(config, model=model, base_progress=base_progress)
        self.set_model(self.model)

    def set_model(self, model):
        """Bind frozen temporal state/current to the actual model used by the learner."""
        self.model = model
        self.initial_activity = self.model.initial_visual_state(1, 'cpu').activity.detach().clone()
        self.prepared_current = self.model.flyvis.circuit.prepare_current()
        self.indices = ()
        self.activity = self.previous_stamps = None
        self.last_coverage = {}

    @torch.no_grad()
    def reset(self, indices):
        if not indices or len(set(indices)) != len(indices):
            raise ValueError('A fixed batch needs distinct stream identifiers.')
        self.indices = tuple(indices)
        self.stream_slots = {value: slot for slot, value in enumerate(self.indices)}
        self.activity = self.initial_activity.expand(len(indices), -1).clone()
        self.previous_stamps = np.full(len(indices), np.nan)
        self.features.clear()
        self.coverage.clear()
        self.last_coverage.clear()

    @torch.no_grad()
    def reset_streams(self, indices):
        """Reset completed episodes without disturbing other continuous streams."""
        slots = [self.stream_slots[i] for i in indices]
        self.activity[slots] = self.initial_activity
        self.previous_stamps[slots] = np.nan
        for i in indices:
            self.features.pop(i, None)
            self.coverage.pop(i, None)
            self.last_coverage.pop(i, None)

    @torch.no_grad()
    def capture(self, indices):
        slots = [self.stream_slots[i] for i in indices]
        encoder = self.model.flyvis
        values, measured = encoder.readout.capture_features(
            self.activity[slots][:, encoder.readout.output_nodes],
            torch.stack([self.last_coverage[i] for i in indices]))
        self.features.update(zip(indices, values.unbind(0), strict=True))
        self.coverage.update(zip(indices, measured.unbind(0), strict=True))

    def snapshot(self):
        return dict(indices=self.indices, activity=self.activity.detach().cpu().clone(),
            previous_stamps=torch.from_numpy(self.previous_stamps.copy()),
            features=self.features.copy(), coverage=self.coverage.copy(), last_coverage=self.last_coverage.copy())

    def restore(self, saved):
        self.reset(list(saved['indices']))
        if saved['activity'].shape != self.activity.shape:
            raise ValueError('Continuous circuit checkpoint shape changed.')
        self.activity.copy_(saved['activity'])
        self.previous_stamps = saved['previous_stamps'].numpy().copy()
        self.features.update(saved['features'])
        self.coverage.update(saved['coverage'])
        self.last_coverage.update(saved['last_coverage'])

    @torch.no_grad()
    def observe_batch(self, depth, stamps, *, capture):
        if depth.shape[0] != len(self.indices) or len(stamps) != len(self.indices):
            raise ValueError('A fixed stream batch must retain its complete ordered set of observations.')
        return self.observe_streams(self.indices, depth, stamps, capture=capture)

    @torch.no_grad()
    def observe_streams(self, indices, depth, stamps, *, capture):
        """Advance only observed streams, preserving independent physical clocks."""
        if len(set(indices)) != len(indices) or len(indices) != len(depth) or len(indices) != len(stamps):
            raise ValueError('Observed stream identifiers, images and times must align.')
        slots = [self.stream_slots[index] for index in indices]
        stamps = np.asarray(stamps, dtype=np.float64)
        previous = self.previous_stamps[slots]
        elapsed = np.where(np.isnan(previous), self.config.sample_period_s, stamps-previous)
        if not np.isfinite(elapsed).all() or np.any(elapsed <= 0):
            raise ValueError('A real visual frame was repeated, reordered, or had an invalid timestamp.')
        encoder = self.model.flyvis
        stimulus, coverage = encoder._stimulus(depth)
        self.last_coverage.update(zip(indices, coverage.unbind(0), strict=True))
        timing = encoder.circuit.sequence_timing(torch.tensor(elapsed, dtype=torch.float32)[:, None],
                                                len(indices), 1, stimulus.device)[0]
        state = encoder.circuit(stimulus, CircuitState(self.activity[slots]), timing=timing,
                                prepared_current=self.prepared_current)
        self.activity[slots] = state.activity
        self.previous_stamps[slots] = stamps
        mask = np.full(len(indices), capture, dtype=bool) if isinstance(capture, bool) else np.asarray(capture, dtype=bool)
        if mask.shape != (len(indices),):
            raise ValueError('Feature capture mask must align with observed streams.')
        if mask.any():
            selected = np.flatnonzero(mask).tolist()
            values, measured = encoder.readout.capture_features(state.activity[selected][:, encoder.readout.output_nodes], coverage[selected])
            captured = [indices[i] for i in selected]
            self.features.update(zip(captured, values.unbind(0), strict=True))
            self.coverage.update(zip(captured, measured.unbind(0), strict=True))
