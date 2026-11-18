"""Persistent local regions: measured obstacles exclude, unknown remains explorable."""
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from .local_goal import NavigationGoal
from .fixed_line import FixedLineGoal
from .depth_evidence import (
    DepthWindowEvidence, WindowSelectionConfig, window_interiors,
)


class DepthWindowGoal(NavigationGoal):
    selection_source = 'persistent_depth_region'

    def __init__(self, *args, guidance, minimum_travel_time_s, far_m,
                 selection_settings, clearance_margin_m=None, reference_start_m=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.guidance, self.far = guidance, float(far_m)
        self.region_margin = guidance.safety_margin if clearance_margin_m is None else float(clearance_margin_m)
        if not np.isfinite(self.region_margin) or self.region_margin <= 0:
            raise ValueError('Region interior margin must be finite and positive.')
        self.minimum_distance = self.speed*minimum_travel_time_s
        if not np.isfinite(self.minimum_distance) or self.minimum_distance <= 0:
            raise ValueError('Minimum local travel distance must be positive.')
        self.selection_config = WindowSelectionConfig(**selection_settings)
        self.evidence = DepthWindowEvidence(guidance, self.far)
        self.v, self.u = self.evidence.v, self.evidence.u
        self.optical_rays = self.evidence.optical_rays
        self.diagnostics = None
        self.last_mask = np.zeros((guidance.height, guidance.width), dtype=bool)
        self.last_available_mask = self.last_mask.copy()
        self.last_unknown_mask = self.last_mask.copy()
        self.last_window_analysis = None
        self.previous_target = self.previous_direction = None
        self.bypass_side = 0
        self.reference = None
        self.reference_start = None if reference_start_m is None else np.asarray(reference_start_m, dtype=float).copy()
        if self.reference_start is not None and (self.reference_start.shape != (3,) or
                                                not np.isfinite(self.reference_start).all()):
            raise ValueError('Reference start must be a finite 3D point.')

    def set_planning_speed(self, speed):
        speed = float(speed)
        if not np.isfinite(speed) or not 0 < speed <= self.dynamics['speed_limit_mps']:
            raise ValueError('Planning speed must be within the vehicle envelope.')
        self.minimum_distance *= speed/self.speed
        self.speed = speed
        self.last_state = None
        if self.reference is not None:
            self.reference.minimum_lookahead = self.minimum_distance
            self.reference.nominal.speed = speed
            self.reference.nominal.last_state = None

    def set_goal(self, goal_world_m):
        changed = not np.array_equal(np.asarray(goal_world_m), self.goal)
        previous_goal = self.goal.copy()
        super().set_goal(goal_world_m)
        if changed:
            self.previous_target = self.previous_direction = None
            self.bypass_side = 0
            self.reference_start, self.reference = previous_goal, None

    def _reference_line(self, position):
        if self.reference is None:
            if self.reference_start is None:
                self.reference_start = np.asarray(position, dtype=float).copy()
            self.reference = FixedLineGoal(self.reference_start, self.goal,
                horizon_s=self.horizon, desired_speed_mps=self.speed, dynamics=self.dynamics,
                minimum_lookahead_m=self.minimum_distance)
        return self.reference

    def selection_state(self):
        return dict(previous_target=None if self.previous_target is None else self.previous_target.tolist(),
            previous_direction=None if self.previous_direction is None else self.previous_direction.tolist(),
            bypass_side=int(self.bypass_side),
            reference_start=None if self.reference_start is None else self.reference_start.tolist(),
            reference_progress_m=0. if self.reference is None else self.reference.progress,
            reference_target_along_m=0. if self.reference is None else self.reference.along)

    def restore_selection_state(self, state):
        if state is None:
            return
        for name in ('previous_target', 'previous_direction'):
            value = state[name]
            value = None if value is None else np.asarray(value, dtype=float)
            if value is not None and (value.shape != (3,) or not np.isfinite(value).all()):
                raise ValueError('Invalid saved depth-region direction.')
            setattr(self, name, value)
        self.bypass_side = int(state['bypass_side'])
        if self.bypass_side not in (-1, 0, 1):
            raise ValueError('Invalid saved bypass side.')
        origin = state.get('reference_start')
        self.reference = None
        self.reference_start = None if origin is None else np.asarray(origin, dtype=float).copy()
        if self.reference_start is not None:
            line = self._reference_line(self.reference_start)
            line.progress = float(state['reference_progress_m'])
            line.along = float(state['reference_target_along_m'])
            if not (0 <= line.progress <= line.along <= line.length):
                raise ValueError('Invalid saved reference progress.')

    def _project(self, body):
        g = self.guidance
        optical = (body-g.translation)@g.rotation
        if optical[2] <= 0:
            return None
        return np.array([g.fx*optical[0]/optical[2]+g.cx,
                         g.fy*optical[1]/optical[2]+g.cy])

    def _pixel(self, uv):
        if uv is None:
            return None
        u, v = (int(value) for value in np.rint(uv))
        g = self.guidance
        return (v, u) if 0 <= u < g.width and 0 <= v < g.height else None

    def _select_region(self, evidence, position, rotation, direct, distance):
        g = self.guidance
        available, targets, coverage = (evidence[k] for k in ('available', 'targets', 'coverage'))
        uv = self._project(direct)
        components, count, clearance, candidates = self._interiors(available, distance)
        direct_pixel = self._pixel(uv)
        # Missing depth can be a goal, but it cannot release an established
        # bypass as if newly measured evidence had confirmed a straight route.
        if (direct_pixel is not None and available[direct_pixel] and
                clearance[direct_pixel] >= self.region_margin):
            confirmed = (evidence['measured_free'][direct_pixel] and
                         coverage[direct_pixel] >= self.selection_config.rejoin_observed_fraction)
            if self.bypass_side == 0:
                return direct_pixel, dict(region_count=count, continuity_used=False,
                    selection_reason='observed_direct_region' if confirmed else 'unknown_direct_region',
                    bypass_side=0, continuous_reference=True)
        world = targets@rotation.T
        goal = self.goal-position
        candidates &= np.einsum('...i,i->...', world, goal) > 0
        if not candidates.any():
            return None, 'goal_direction_behind_camera' if uv is None else 'no_goal_directed_window'
        sides = np.sign(goal[0]*world[..., 1]-goal[1]*world[..., 0])
        same_side = candidates & (sides == self.bypass_side)
        side_retained = self.bypass_side != 0 and same_side.any()
        if side_retained:
            candidates = same_side
        continuity = False
        if self.previous_direction is not None:
            previous = self.previous_target-position
            if np.linalg.norm(previous) < self.minimum_distance:
                previous = self.previous_direction*distance
            old_pixel = self._pixel(self._project(rotation.T@previous))
            if old_pixel is not None:
                if available[old_pixel]:
                    number = components[old_pixel]
                else:
                    separation, nearest = distance_transform_edt(~available,
                        sampling=(distance/g.fy, distance/g.fx), return_indices=True)
                    point = tuple(nearest[:, old_pixel[0], old_pixel[1]])
                    number = components[point] if separation[old_pixel] <= g.safety_margin else 0
                retained = candidates & (components == number) if number else np.zeros_like(available)
                if retained.any():
                    candidates = retained
                    continuity = True
        # Rank in world geometry, including when the nominal point is outside
        # the camera. Image coordinates change with attitude, world targets do not.
        world_targets = position+world
        nominal = position+rotation@direct
        goal_cost = np.sum((world_targets-nominal)**2, axis=-1)/distance**2
        height_cost = (world_targets[..., 2]-nominal[2])**2/distance**2
        continuity_cost = np.zeros_like(goal_cost)
        if self.previous_target is not None:
            # Advance the retained world target only when the aircraft catches
            # up with it; lateral/vertical motion must not drag the target along.
            remaining = np.dot(self.previous_target-position, self.previous_direction)
            continued = self.previous_target + self.previous_direction*max(0., distance-remaining)
            continuity_cost = np.sum((world_targets-continued)**2, axis=-1)/distance**2
        # Confidence is a soft preference scaled by the vehicle's angular size.
        # Unknown regions stay in the same search instead of becoming obstacles.
        cost = goal_cost+height_cost+continuity_cost+(1-coverage)*(g.radius/distance)**2
        v, u = np.nonzero(candidates)
        choice = np.lexsort((-clearance[v, u], cost[v, u]))[0]
        pixel = int(v[choice]), int(u[choice])
        return pixel, dict(region_count=count, selected_region=int(components[pixel]),
            continuity_used=bool(continuity or side_retained),
            selection_reason='retained_region' if continuity else ('retained_side' if side_retained else 'new_region'),
            bypass_side=int(sides[pixel]), interior_clearance_m=float(clearance[pixel]),
            nominal_in_view=direct_pixel is not None,
            continuity_cost=float(continuity_cost[pixel]), height_cost=float(height_cost[pixel]))

    def _interiors(self, available, distance):
        g = self.guidance
        return window_interiors(available, (distance/g.fy, distance/g.fx), self.region_margin)

    def _select_target(self, evidence, depth, position, rotation, direct, distance):
        pixel, selection = self._select_region(evidence, position, rotation, direct, distance)
        if pixel is None:
            return None, None, selection
        direct_pixel = self._pixel(self._project(direct))
        target = evidence['targets'][pixel]
        if (direct_pixel is not None and evidence['measured_free'][direct_pixel] and
                evidence['coverage'][direct_pixel] >= self.selection_config.rejoin_observed_fraction and
                np.linalg.norm(target-direct) <= self.region_margin):
            selection.update(continuous_reference=True, bypass_side=0, selection_reason='observed_direct_region')
        if selection.get('continuous_reference'):
            target = direct
        return position+rotation@target, pixel, selection

    def observe_depth(self, position, velocity, acceleration, depth, world_from_body):
        began = time.perf_counter()
        g = self.guidance
        self.last_mask = np.zeros((g.height, g.width), dtype=bool)
        self.last_available_mask = self.last_mask.copy()
        self.last_unknown_mask = self.last_mask.copy()
        self.last_window_analysis = None
        self.diagnostics = dict(source=self.selection_source, candidate_count=0,
            map_geometry_used=False, trajectory_requires_validation=True,
            rejoin_observed_fraction=self.selection_config.rejoin_observed_fraction)
        # New depth must be processed even at exactly identical PVA, including
        # after a previous observation failed. The parent caches PVA only.
        self.last_state = None
        nominal = super().observe(position, velocity, acceleration).copy()
        if not self.valid:
            self.diagnostics['failure_reason'] = self.failure_reason
            return nominal
        position, rotation = np.asarray(position, dtype=float), np.asarray(world_from_body, dtype=float)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError('A finite body-to-world rotation is required.')
        depth = np.asarray(depth).reshape(g.height, g.width)
        line = self._reference_line(position)
        nominal = line.observe(position, velocity, acceleration)
        self.lookahead = line.nominal.lookahead
        self.diagnostics.update(reference_start_m=line.start.tolist(),
            reference_target_m=nominal.tolist(), reference_progress_m=line.progress,
            reference_target_along_m=line.along)
        # Cross-track error changes bearing, never the speed-based horizon.
        # Approach the route altitude within the same finite spatial horizon.
        offset = nominal-position
        distance = min(float(np.linalg.norm(offset)), float(self.lookahead))
        vertical = float(np.clip(offset[2], -distance, distance))
        horizontal = float(np.linalg.norm(offset[:2]))
        horizontal_budget = np.sqrt(max(0., distance**2-vertical**2))
        offset[:2] *= min(1., horizontal_budget/horizontal) if horizontal > 0 else 0.
        offset[2] = vertical
        direct = rotation.T@offset
        nominal_distance = float(np.linalg.norm(direct))
        distance = nominal_distance
        if distance <= np.linalg.norm(g.translation):
            reason = 'local_goal_too_close'
        else:
            evidence = self.evidence.evaluate(depth, distance)
            self.last_mask = evidence['measured_free']
            self.last_available_mask = evidence['available']
            self.last_unknown_mask = evidence['unknown']
            self.last_window_analysis = evidence['diagnostics']
            self.diagnostics.update(evidence['diagnostics'], nominal_lookahead_m=nominal_distance,
                lookahead_m=distance, inflated_radius_m=g.radius,
                free_image_fraction=float(evidence['measured_free'].mean()),
                available_image_fraction=float(self.last_available_mask.mean()),
                missing_depth=evidence['diagnostics'])
            if not self.last_available_mask.any():
                reason = 'no_visible_clear_window'
            else:
                target, pixel, selection = self._select_target(evidence, depth, position, rotation, direct, distance)
                if pixel is None:
                    reason = selection
                else:
                    v, u = pixel
                    self.target = target
                    self.previous_target = self.target.copy()
                    direction = self.target-position
                    self.previous_direction = direction/np.linalg.norm(direction)
                    self.bypass_side = selection['bypass_side']
                    unknown_radius = float(evidence['unknown_radius'][v, u])
                    support = float(evidence['coverage'][v, u])
                    measured = selection.get('selected_ray_measured', bool(evidence['measured_free'][v, u]))
                    self.diagnostics.update(selection, pixel_uv=[u, v], candidate_count=1,
                        selected_observed_fraction=support, selected_ray_measured=measured,
                        selected_unknown_radius_m=unknown_radius if np.isfinite(unknown_radius) else None,
                        guidance_mode='observed' if measured and support >= self.selection_config.rejoin_observed_fraction else 'exploration',
                        goal_selection_wall_s=time.perf_counter()-began)
                    return self.target
        self.valid, self.failure_reason = False, reason
        self.target = position.copy()
        self.diagnostics.update(failure_reason=reason, goal_selection_wall_s=time.perf_counter()-began)
        return self.target

    def observe_scanned_direction(self, position, velocity, acceleration, depth, world_from_body):
        """Use the revealed camera view while preserving the original task intent."""
        original, saved = self.goal.copy(), self.selection_state()
        camera_forward = self.guidance.rotation@np.array([0., 0., 1.])
        self.set_goal(np.asarray(position)+np.asarray(world_from_body)@camera_forward*
                      max(self.minimum_distance, self.speed*self.horizon))
        self.reference_start = np.asarray(position, dtype=float).copy()
        try:
            target = self.observe_depth(position, velocity, acceleration, depth, world_from_body)
            self.diagnostics['scan_direction_used'] = True
            return target
        finally:
            self.goal, self.last_state = original, None
            self.restore_selection_state(saved)
