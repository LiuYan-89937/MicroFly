"""Separate measured obstacles, observed support and unknown depth for guidance."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum, uniform_filter


@dataclass(frozen=True)
class WindowSelectionConfig:
    # This threshold controls returning to straight flight, never whether an
    # unknown region may be selected as an exploration goal.
    rejoin_observed_fraction: float

    def __post_init__(self):
        if not math.isfinite(self.rejoin_observed_fraction) or not 0 < self.rejoin_observed_fraction <= 1:
            raise ValueError('Rejoin coverage must lie in (0, 1].')


def window_interiors(available, sampling, margin):
    """Measure interiors in metres, including at the image boundary."""
    components, count = label(available, structure=np.ones((3, 3), dtype=bool))
    clearance = distance_transform_edt(np.pad(available, 1), sampling=sampling)[1:-1, 1:-1]
    peaks = maximum(clearance, labels=components, index=np.arange(count+1))
    interior = available & (clearance >= np.minimum(peaks, margin)[components])
    return components, count, clearance, interior


class DepthWindowEvidence:
    """Unknown affects ranking and diagnostics, never the obstacle mask.

    The mask excludes angular envelopes of measured, inflated obstacle points.
    It is not a safety certificate for the model's curved trajectory. The depth
    monitor retains responsibility for evaluating the actual reference prefix.
    """
    def __init__(self, guidance, far_m):
        self.g, self.far = guidance, float(far_m)
        g = guidance
        if not np.isfinite(self.far) or self.far <= 0 or min(g.width, g.height) < 2:
            raise ValueError('A positive finite camera range and nonempty image are required.')
        self.v, self.u = np.mgrid[:g.height, :g.width]
        self.optical_rays = np.stack(((self.u-g.cx)/g.fx, (self.v-g.cy)/g.fy,
                                     np.ones_like(self.u)), axis=-1)
        self.body_rays = self.optical_rays@g.rotation.T
        self.body_rays /= np.linalg.norm(self.body_rays, axis=-1, keepdims=True)
        half_width, half_height = min(g.cx, g.width-1-g.cx), min(g.cy, g.height-1-g.cy)
        if min(half_width, half_height) <= 0 or g.safety_margin <= 0:
            raise ValueError('Optical centre must be inside the image and safety margin positive.')
        # Observe at a geometrically useful scale even when the requested motion
        # is short. This does not lengthen the goal or change requested speed.
        support_radius = g.radius+g.safety_margin
        self.minimum_observation_distance = (g.radius+np.linalg.norm(g.translation)+
            max(g.fx*support_radius/half_width, g.fy*support_radius/half_height))

    def planning_depth(self, frames, state, depth):
        """Reproject recent surface hits and bridge isolated holes on a common surface."""
        g = self.g
        result = np.array(depth, dtype=float, copy=True).reshape(g.height, g.width)
        observed = np.isfinite(result) & (result > 0)
        missing = ~observed
        nearest = np.full(result.size, np.inf)
        for pose, _, tree in frames:
            if tree is None or pose.time_s >= state.time_s:
                continue
            body = tree.data
            old_z = (body-g.translation) @ g.rotation[:, 2]
            body = body[old_z < self.far]
            world = body @ pose.world_from_body.T + pose.position_world
            optical = ((world-state.position_world) @ state.world_from_body-g.translation) @ g.rotation
            optical = optical[(optical[:, 2] > g.near) & (optical[:, 2] < self.far)]
            z = optical[:, 2]
            u = np.rint(g.fx*optical[:, 0]/z+g.cx).astype(int)
            v = np.rint(g.fy*optical[:, 1]/z+g.cy).astype(int)
            inside = (u >= 0) & (u < g.width) & (v >= 0) & (v < g.height)
            np.minimum.at(nearest, v[inside]*g.width+u[inside], z[inside])
        nearest = nearest.reshape(result.shape)
        historical = missing & np.isfinite(nearest)
        result[historical] = nearest[historical]
        # Use opposing neighbours from this single, immutable image. The
        # nearer depth is conservative and a depth edge cannot seed a fill.
        padded = np.pad(result, 1, constant_values=np.nan)
        fill = np.full_like(result, np.inf)
        for a,b in ((padded[1:-1,:-2],padded[1:-1,2:]),(padded[:-2,1:-1],padded[2:,1:-1])):
            supported = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & (abs(a-b) <= g.safety_margin)
            fill = np.minimum(fill, np.where(supported, np.minimum(a,b), np.inf))
        spatial = missing & ~historical & np.isfinite(fill)
        result[spatial] = fill[spatial]
        return result, dict(raw_valid_fraction=float(observed.mean()), reprojected_fraction=float(historical.mean()),
                            spatially_filled_fraction=float(spatial.mean()),
                            unknown_fraction=float((missing & ~historical & ~spatial).mean()))

    def targets_body(self, distance):
        g = self.g
        projection = self.body_rays@g.translation
        squared = projection**2+distance**2-float(g.translation@g.translation)
        if np.any(squared <= 0):
            raise ValueError('Target distance must enclose the camera offset.')
        length = -projection+np.sqrt(squared)
        return g.translation+self.body_rays*length[..., None]

    def _blocked(self, depth, valid, distance):
        """Inflated observed-sphere angular envelopes, shared by all regions."""
        g = self.g
        optical = self.optical_rays*np.where(valid, depth, 0.)[..., None]
        body = optical@g.rotation.T+g.translation
        occupied = valid & (depth < self.far) & (np.linalg.norm(body, axis=-1) <= distance+g.radius)
        y, x = np.nonzero(occupied)
        z = depth[y, x]

        def bounds(axis, focal, centre, size):
            angle = np.arctan2(axis, z)
            half = np.arcsin(np.minimum(1., g.radius/np.maximum(np.hypot(axis, z), np.finfo(float).eps)))
            limits = np.array([angle-half, angle+half])
            pixels = focal*np.tan(np.clip(limits, -np.pi/2+np.finfo(float).eps,
                                          np.pi/2-np.finfo(float).eps))+centre
            return (np.floor(np.clip(pixels[0], 0, size)).astype(int),
                    np.ceil(np.clip(pixels[1]+1, 0, size)).astype(int))

        x0, x1 = bounds(optical[y, x, 0], g.fx, g.cx, g.width)
        y0, y1 = bounds(optical[y, x, 1], g.fy, g.cy, g.height)
        delta = np.zeros((g.height+1, g.width+1), dtype=np.int32)
        np.add.at(delta, (y0, x0), 1); np.add.at(delta, (y1, x1), 1)
        np.add.at(delta, (y0, x1), -1); np.add.at(delta, (y1, x0), -1)
        return delta.cumsum(0).cumsum(1)[:-1, :-1] > 0

    def evaluate(self, depth, distance):
        g = self.g
        depth = np.asarray(depth, dtype=float).reshape(g.height, g.width)
        valid = np.isfinite(depth) & (depth > 0)
        observation = max(float(distance), self.minimum_observation_distance)
        rx = int(np.ceil(g.fx*g.radius/(observation-g.radius)))
        ry = int(np.ceil(g.fy*g.radius/(observation-g.radius)))
        size = (2*ry+1, 2*rx+1)
        coverage = uniform_filter(valid.astype(float), size=size, mode='constant', cval=0.)
        coverage = np.clip(coverage, 0., 1.)
        blocked = self._blocked(depth, valid, distance)
        targets = self.targets_body(distance)
        optical_z = ((targets-g.translation)@g.rotation)[..., 2]
        measured_free = valid & (depth >= optical_z) & ~blocked
        beyond_range = valid & (depth >= self.far) & (optical_z > depth)
        unknown = (~valid | beyond_range) & ~blocked
        # No hole filling and no minimum-coverage veto. Missing evidence remains
        # explicit even when a goal is selected inside an unknown region.
        available = measured_free | unknown
        unknown_radius = (distance_transform_edt(~valid, sampling=(observation/g.fy, observation/g.fx))
                          if valid.any() else np.full(depth.shape, np.inf))
        diagnostics = dict(observation_distance_m=observation, target_distance_m=float(distance),
            support_window_wh=[size[1], size[0]], valid_depth_fraction=float(valid.mean()),
            blocked_centres=int(blocked.sum()), observed_free_centres=int(measured_free.sum()),
            unknown_centres=int(unknown.sum()), available_centres=int(available.sum()),
            estimated_missing_pixels=0, remaining_missing_pixels=int((~valid).sum()),
            unknown_is_obstacle=False, sensor_has_measurements=bool(valid.any()))
        return dict(available=available, targets=targets, coverage=coverage, blocked=blocked,
                    measured_free=measured_free, unknown=unknown, unknown_radius=unknown_radius,
                    diagnostics=diagnostics)
