"""Asymmetric speed cost with risk fixed before the model predicts a trajectory."""
import math

import numpy as np
import torch
from torch.nn import functional as F


def speed_tolerance(desired, settings):
    """Resolve either a relative deadband or the existing absolute deadband."""
    if 'speed_tolerance_ratio' in settings:
        if 'speed_tolerance_mps' in settings:
            raise ValueError('Choose relative or absolute speed tolerance, not both.')
        ratio = settings['speed_tolerance_ratio']
        if not math.isfinite(ratio) or not 0 <= ratio < 1:
            raise ValueError('Relative speed tolerance must be finite and within [0, 1).')
        return desired*ratio
    tolerance = settings.get('speed_tolerance_mps', 0.)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Speed tolerance must be finite and nonnegative.')
    return desired*0+tolerance


def speed_penalty(speed, desired, tolerance, underspeed_weight):
    above = F.relu(speed-desired-tolerance)/desired
    below = F.relu(desired-speed-tolerance)/desired
    return above.square()+underspeed_weight*below.square()


class InputObstacleRisk:
    def __init__(self, settings, radius, margin):
        self.settings, self.radius, self.margin = settings, radius, margin
        for key in ('reaction_time_s', 'braking_acceleration_mps2', 'transition_time_s', 'segment_step_m'):
            if not math.isfinite(settings[key]) or settings[key] <= 0:
                raise ValueError(f'Input risk requires positive {key}.')
        if not 0 < settings['minimum_underspeed_weight'] <= 1:
            raise ValueError('Underspeed must retain a positive weight no larger than one.')

    @torch.no_grad()
    def measure(self, position, velocity, task_goal, desired_speed, field):
        p = np.asarray(position, dtype=float)
        v = np.asarray(velocity, dtype=float)
        direction = np.asarray(task_goal, dtype=float)-p
        distance = float(np.linalg.norm(direction))
        if distance <= 0 or desired_speed <= 0:
            raise ValueError('Risk measurement needs a nonzero goal and positive desired speed.')
        speed = max(float(np.linalg.norm(v)), float(desired_speed))
        cfg = self.settings
        near = speed*cfg['reaction_time_s']+speed**2/(2*cfg['braking_acceleration_mps2'])
        far = near+speed*cfg['transition_time_s']
        headings = [direction/distance]
        if np.linalg.norm(v) > 0:
            headings.append(v/np.linalg.norm(v))
        intervals = math.ceil(far/cfg['segment_step_m'])
        step = far/intervals
        distances = (np.arange(intervals)+0.5)*step
        points = p+np.asarray(headings)[:, None, :]*distances[None, :, None]
        clearance = field(torch.from_numpy(points)).detach().numpy()-self.radius-self.margin
        hits = clearance <= step/2
        contact = float(np.broadcast_to(distances, hits.shape)[hits].min()-step/2) if hits.any() else None
        risk = 0. if contact is None else float(np.clip((far-contact)/(far-near), 0, 1))
        return dict(risk=risk, underspeed_weight=1-(1-cfg['minimum_underspeed_weight'])*risk,
            contact_distance_m=contact, reaction_braking_distance_m=near, probe_distance_m=far,
            source='pre_prediction_state_and_geometry', predicted_trajectory_used=False)
