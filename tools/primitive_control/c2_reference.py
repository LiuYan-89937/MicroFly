"""C2 reference: a quintic correction fades old commanded PVA into the new plan.

Predicted coefficients stay immutable. No obstacle geometry or teacher route enters
this module. An unfinished bridge is replaced from its current commanded state.
"""
import numpy as np
import torch
from controller import FlightCommand, PolynomialReference
from microfly.planner.trajectory import quintic_coefficients


def derivative(coefficients, order):
    return np.polynomial.polynomial.polyder(coefficients, m=order, axis=0)


def extrema(coefficients, duration):
    """Scalar extrema over a closed interval, including stationary points."""
    roots = np.polynomial.polynomial.polyroots(derivative(coefficients, 1))
    tolerance = np.sqrt(np.finfo(float).eps)
    times = [0., duration, *[float(r.real) for r in roots
             if abs(r.imag) <= tolerance * max(1., abs(r.real)) and 0 < r.real < duration]]
    values = np.polynomial.polynomial.polyval(times, coefficients)
    return float(np.min(values)), float(np.max(values))


def maximum_norm(coefficients, duration):
    squared = np.zeros(2 * len(coefficients) - 1)
    for component in coefficients.T:
        squared += np.convolve(component, component)
    return np.sqrt(max(0., extrema(squared, duration)[1]))


class C2Reference(PolynomialReference):
    def __init__(self, horizon_s, dynamics, sample_period_s, settings):
        super().__init__(horizon_s)
        self.dynamics, self.period = dynamics, float(sample_period_s)
        self.jerk_limit = float(settings['splice_correction_jerk_limit_mps3'])
        self.splice_mode = settings.get('splice_mode', 'bounded')
        if self.splice_mode not in ('bounded', 'unconstrained'):
            raise ValueError('Unknown C2 splice mode.')
        self.unconstrained_duration = float(settings['decision_period_s'])
        self.correction = None
        self.duration = 0.
        self.boundary = self.failure = None

    def context(self, state):
        if self.plan is None:
            return np.zeros(11).tolist()
        command = self.command(state)
        rotation = state.world_from_body.T
        return np.r_[rotation @ (command.position_world - state.position_world),
                     rotation @ (command.velocity_world - state.velocity_world),
                     rotation @ (command.acceleration_world - state.acceleration_world),
                     command.elapsed_s, 1.].tolist()

    def _limits(self, proposal, correction, rotation, duration):
        combined = (proposal + correction) @ rotation.T
        velocity, acceleration = derivative(combined, 1), derivative(combined, 2)
        vertical = extrema(acceleration[:, 2], duration)
        return dict(speed_mps=maximum_norm(velocity, duration),
                    horizontal_acceleration_mps2=maximum_norm(acceleration[:, :2], duration),
                    vertical_acceleration_min_mps2=vertical[0],
                    vertical_acceleration_max_mps2=vertical[1],
                    additional_jerk_mps3=maximum_norm(derivative(correction, 3), duration))

    def _feasible(self, bounds):
        lower, upper = self.dynamics['vertical_acceleration_range_mps2']
        pairs = ((bounds['speed_mps'], self.dynamics['speed_limit_mps']),
                 (bounds['horizontal_acceleration_mps2'], self.dynamics['horizontal_acceleration_limit_mps2']),
                 (-bounds['vertical_acceleration_min_mps2'], -lower),
                 (bounds['vertical_acceleration_max_mps2'], upper),
                 (bounds['additional_jerk_mps3'], self.jerk_limit))
        return all(value <= limit + np.sqrt(np.finfo(float).eps) * max(1., abs(limit))
                   for value, limit in pairs)

    def commit(self, state, coefficients, *, duration_s=None):
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (6, 3) or not np.isfinite(coefficients).all():
            raise ValueError('Expected finite predicted quintic coefficients.')
        previous = None if self.plan is None else self.command(state)
        horizon = self.horizon if duration_s is None else float(duration_s)
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError('Trajectory duration must be finite and positive.')
        correction, duration, bounds = None, 0., None
        if previous is not None:
            rotation = state.world_from_body.T
            start = [rotation @ (previous.position_world-state.position_world) - coefficients[0],
                     rotation @ previous.velocity_world - coefficients[1],
                     rotation @ previous.acceleration_world - 2*coefficients[2]]
            tensors = [torch.as_tensor(x, dtype=torch.float64) for x in start]
            zero = torch.zeros(3, dtype=torch.float64)
            # Duration resolution is the real observation period. Search the full
            # available horizon; a subsequent switch can replace an active bridge C2.
            durations = (np.r_[np.arange(self.period, horizon, self.period), horizon]
                         if self.splice_mode == 'bounded' else [min(self.unconstrained_duration, horizon)])
            for duration in durations:
                correction = quintic_coefficients(*tensors, zero, zero, zero, duration).numpy()
                correction /= duration ** np.arange(6)[:, None]
                bounds = self._limits(coefficients, correction, state.world_from_body, duration)
                if self.splice_mode == 'unconstrained' or self._feasible(bounds):
                    break
            else:
                self.failure = dict(reason='splice_infeasible', last_bounds=bounds,
                                    maximum_duration_s=horizon)
                return False
        super().commit(state, coefficients, duration_s=horizon)
        self.horizon = horizon
        self.correction, self.duration, self.failure = correction, float(duration), None
        current = self.command(state)
        def errors(a, b):
            return dict(position_m=float(np.linalg.norm(a.position_world-b.position_world)),
                        velocity_mps=float(np.linalg.norm(a.velocity_world-b.velocity_world)),
                        acceleration_mps2=float(np.linalg.norm(a.acceleration_world-b.acceleration_world)))
        self.boundary = dict(measured_start_error=errors(current, state),
                             previous_command_jump=None if previous is None else errors(current, previous))
        if correction is not None:
            self.boundary['splice_end_error'] = dict(
                position_m=float(np.linalg.norm(np.polynomial.polynomial.polyval(duration, correction))),
                velocity_mps=float(np.linalg.norm(np.polynomial.polynomial.polyval(duration, derivative(correction, 1)))),
                acceleration_mps2=float(np.linalg.norm(np.polynomial.polynomial.polyval(duration, derivative(correction, 2)))))
        self.bounds = bounds
        return True

    def command(self, state):
        command = super().command(state)
        if self.correction is None or command.elapsed_s >= self.duration:
            return command
        additions = [self.plan['rotation'] @ np.polynomial.polynomial.polyval(
            command.elapsed_s, derivative(self.correction, order)) for order in range(3)]
        return FlightCommand(command.position_world+additions[0], command.velocity_world+additions[1],
                             command.acceleration_world+additions[2], command.elapsed_s)

    def curve(self, samples):
        from types import SimpleNamespace
        return np.stack([self.command(SimpleNamespace(time_s=self.plan['time_s']+t)).position_world
                         for t in np.linspace(0., self.horizon, samples)])

    def snapshot(self):
        return dict(source='c2_spliced_policy', coefficients_modified=False,
                    plan={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in self.plan.items()},
                    splice=dict(mode=self.splice_mode, duration_s=self.duration, correction_coefficients=None if self.correction is None
                                else self.correction.tolist(), bounds=self.bounds,
                                additional_jerk_limit_mps3=self.jerk_limit), boundary=self.boundary)
