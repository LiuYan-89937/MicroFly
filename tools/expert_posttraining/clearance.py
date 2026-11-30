"""Planner endpoint clearance, derived from the native planner's configuration."""
import json
from pathlib import Path
import tomllib

import numpy as np


def planning_region(scene, settings):
    """The same corridor box for the native planner and the fixed-axis teacher."""
    lower = np.array(scene['lower_m'], dtype=float)
    upper = np.array(scene['upper_m'], dtype=float)
    margin = settings.get('route_boundary_margin_m', 0.)
    if margin < 0:
        raise ValueError('路线边界距离不能为负。')
    lower[:2] += margin
    upper[:2] -= margin
    if 'route_max_height_m' in settings:
        upper[2] = min(upper[2], settings['route_max_height_m'])
    return lower, upper


def endpoint_center_bounds(scene, config, clearance_m):
    """Explicit endpoint centers must also clear every face of the planning box."""
    lower, upper = planning_region(scene, config['route_planning'])
    # Reconstructing an oblique ray endpoint from its station can round towards the face.
    inset = clearance_m + config['quality']['boundary_position_tolerance_m']
    return lower + inset, upper - inset


def center_clearance(vehicle, experiment):
    return (vehicle['envelope']['radius_m'] + experiment['collision']['safety_margin_m']
            + experiment['reference_tracking']['clearance_extra_m'])


def sampling_body_clearance(config_path, config, body_radius):
    path = Path(config_path)
    archive = (path.parent / config['route_planning']['archive']).resolve()
    experiment = tomllib.loads((archive / 'configs/high_speed_navigation.toml').read_text())
    vehicle = json.loads((path.parent / config['vehicle']).read_text())
    return max(config['dataset']['minimum_body_clearance_m'],
               center_clearance(vehicle, experiment) - body_radius)
