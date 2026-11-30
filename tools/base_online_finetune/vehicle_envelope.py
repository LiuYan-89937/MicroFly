"""Vehicle-derived translational envelope with task-fixed parameter uncertainty."""
from dataclasses import asdict
import math
import random
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from microfly_archive.collection.randomization import TaskDynamics
from microfly_archive.training.dynamics import DynamicsCostEvaluator
from microfly_archive.training.experiment import DynamicsLimits, DynamicsRandomization
from microfly.planner.trajectory import differentiate_polynomial, polynomial_interval_bounds


class VehicleEnvelope:
    """Reuse the archived thrust/tilt envelope; add collective motor response.

    Motor feasibility uses the inverse first-order angular-speed model with
    F=k*w². The collective bound reserves thrust for attitude control; individual
    rotor torque allocation is not simulated by this single-forward objective.
    """
    def __init__(self, vehicle, dynamics, randomization, settings, intervals):
        self.vehicle, self.dynamics, self.settings = vehicle, dynamics, settings
        self.intervals = intervals
        self.randomization = DynamicsRandomization(**randomization)
        self.limits = DynamicsLimits(**{key: dynamics[key] for key in DynamicsLimits.__dataclass_fields__})
        self.evaluator = DynamicsCostEvaluator(self.limits,
            SimpleNamespace(acceleration_scale_mps2=max(abs(x) for x in dynamics['vertical_acceleration_range_mps2'])),
            intervals, penalty='squared_hinge')
        rates = settings['roll_pitch_rate_limit_deg_s']
        if len(rates) != 2 or any(not math.isfinite(v) or v <= 0 for v in rates):
            raise ValueError('Explicit positive roll/pitch controller rate limits are required.')
        self.rate_limit = math.radians(min(rates))

    def sample(self, seed):
        scales = TaskDynamics.sample(self.randomization, random.Random(int(seed)))
        return dict(mass_kg=self.vehicle['mass_kg']*scales.mass_scale,
            maximum_thrust_n=self.vehicle['maximum_thrust_n']*scales.thrust_coefficient_scale,
            motor_time_up_s=max(m['time_constant_up_s'] for m in self.vehicle['motors'])*scales.motor_time_constant_scale,
            motor_time_down_s=max(m['time_constant_down_s'] for m in self.vehicle['motors'])*scales.motor_time_constant_scale,
            **asdict(scales))

    def evaluate(self, normalized_world, duration, profiles):
        c = normalized_world
        tensor = lambda key: c.new_tensor([p[key] for p in profiles])
        gravity = self.dynamics['gravity_mps2']
        context = dict(world_from_local_rotation=torch.eye(3, device=c.device, dtype=c.dtype).expand(len(c), -1, -1),
            gravity_world_mps2=c.new_tensor([0., 0., -gravity]).expand(len(c), -1),
            mass_kg=tensor('mass_kg')[:, None], maximum_thrust_n=tensor('maximum_thrust_n')[:, None])
        result = self.evaluator.evaluate(c, duration[:, None], context)
        violations = {key: value.squeeze(-1) for key, value in result.violations.items()}
        acceleration = differentiate_polynomial(c, duration[:, None], order=2)
        jerk = differentiate_polynomial(c, duration[:, None], order=3)
        ac, ar = polynomial_interval_bounds(acceleration, self.intervals)
        jc, jr = polynomial_interval_bounds(jerk, self.intervals)
        force = ac+c.new_tensor([0., 0., gravity])
        upper = force.norm(dim=-1)+ar
        lower = force.norm(dim=-1)-ar
        jerk_upper = jc.norm(dim=-1)+jr
        # For positive thrust, J/L <= omega is equivalent to J-omega*L <= 0.
        # Keeping the residual in physical units avoids a singular division when
        # the conservative lower bound crosses zero. A negative bound remains
        # infeasible; the other acceleration/tilt constraints also stay active.
        rate_margin = (jerk_upper-self.rate_limit*lower)/(self.rate_limit*gravity)
        violations['roll_pitch_rate'] = F.relu(rate_margin).flatten(1).amax(1)
        mass = tensor('mass_kg')[:, None, None]
        thrust = tensor('maximum_thrust_n')[:, None, None]
        lower_fraction = mass*lower.clamp_min(0)/thrust
        upper_fraction = mass*upper/thrust
        capacity = self.limits.usable_thrust_fraction
        rise = tensor('motor_time_up_s')[:, None, None]*mass*jerk_upper/(2*thrust)
        fall = tensor('motor_time_down_s')[:, None, None]*mass*jerk_upper/(2*thrust)
        # For L>0 the old motor bounds are sqrt(U)+rise/sqrt(L)<=sqrt(capacity)
        # and fall/sqrt(L)<=sqrt(L), in normalized thrust units. Eliminate
        # square roots and divisions using their nonnegative polynomial
        # inequalities. Each residual is scaled by its physical capacity.
        margin = lower_fraction*(capacity-upper_fraction)-rise.square()
        determinant = 4*rise.square()*lower_fraction*upper_fraction-margin.square()
        upper_residual = torch.stack((F.relu((upper_fraction-capacity)/capacity),
            F.relu(-margin/capacity**2), F.relu(determinant/capacity**4)), dim=0).amax(dim=0)
        lower_residual = F.relu((fall-lower_fraction)/capacity)
        violations['collective_motor_upper'] = upper_residual.flatten(1).amax(1)
        violations['collective_motor_lower'] = lower_residual.flatten(1).amax(1)
        # A dimensionless log penalty applies the same smooth shaping to every
        # physical constraint. It preserves the zero-violation set while
        # preventing a single large residual from overwhelming the batch.
        per_constraint = {key: torch.log1p(value).square() for key, value in violations.items()}
        positive_bound = bool((lower.detach() > 0).all())
        rate_bound = (float(torch.rad2deg((jerk_upper/lower).detach()).max())
                      if positive_bound else None)
        diagnostics = dict(required_thrust_upper_n=float((mass*upper).detach().max()),
            specific_thrust_lower_mps2=float(lower.detach().min()),
            roll_pitch_rate_bound_max_deg_s=rate_bound,
            collective_motor_upper_residual=float(upper_residual.detach().max()),
            randomized_mass_range_kg=[float(mass.min()), float(mass.max())],
            randomized_maximum_thrust_range_n=[float(thrust.min()), float(thrust.max())])
        return per_constraint, diagnostics
