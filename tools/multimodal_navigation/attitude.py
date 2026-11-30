"""Continuous synthetic camera attitude, with the execution heading dynamics."""
import numpy as np
from scipy.spatial.transform import Rotation

from microfly.planner.heading import HEADING_EPSILON, HeadingReference


def initial_heading_reference(position, velocity, goal, settings, epsilon):
    direction = velocity[:2]
    if np.linalg.norm(direction) <= epsilon:
        direction = np.asarray(goal)[:2]-position[:2]
    if np.linalg.norm(direction) <= epsilon:
        raise ValueError('An initial horizontal heading is required for a stationary vertical task.')
    return HeadingReference(np.arctan2(direction[1], direction[0]),
                            np.deg2rad(settings['maximum_rate_deg_s']),
                            np.deg2rad(settings['acceleration_deg_s2']))


def rotations_from_heading(headings, acceleration, gravity, epsilon):
    vertical = acceleration+np.array([0., 0., gravity])
    norm = np.linalg.norm(vertical, axis=-1, keepdims=True)
    if np.any(norm <= epsilon) or not np.isfinite(norm).all():
        raise ValueError('Undefined thrust direction in expert trajectory.')
    vertical /= norm
    forward = np.stack((np.cos(headings), np.sin(headings), np.zeros_like(headings)), axis=-1)
    lateral = np.cross(vertical, forward)
    norm = np.linalg.norm(lateral, axis=-1, keepdims=True)
    if np.any(norm <= epsilon):
        raise ValueError('Heading parallel to thrust direction in expert trajectory.')
    lateral /= norm
    forward = np.cross(lateral, vertical)
    return np.stack((forward, lateral, vertical), axis=-1)


def trajectory_attitude(states, times, goal, settings, gravity, epsilon):
    velocity, acceleration = states['velocity'], states['acceleration']
    times = np.asarray(times)
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError('Attitude generation requires a strictly increasing visual clock.')
    yaw = initial_heading_reference(states['position'][0], velocity[0], goal, settings, epsilon)
    headings, rates = [], []
    for stamp, v in zip(times, velocity, strict=True):
        headings.append(yaw.step_velocity(v, stamp, epsilon=epsilon))
        rates.append(yaw.rate)
    rates = np.asarray(rates)
    rotations = rotations_from_heading(np.asarray(headings), acceleration, gravity, epsilon)
    angular = body_angular_velocity(rotations, times)
    report = dict(contract='continuous_execution_heading_v1', parameters=settings,
        maximum_command_rate_rad_s=float(np.abs(rates).max()),
        maximum_command_acceleration_rad_s2=float(np.abs(np.diff(rates)/np.diff(times)).max()),
        maximum_frame_rotation_deg=float(np.rad2deg(np.linalg.norm(angular[1:], axis=-1)*np.diff(times)).max()),
        maximum_body_angular_rate_rad_s=float(np.linalg.norm(angular, axis=-1).max()))
    return rotations, angular, report


def body_angular_velocity(rotations, times):
    angular = np.zeros((len(times), 3))
    angular[1:] = Rotation.from_matrix(rotations[:-1].transpose(0, 2, 1)@rotations[1:]).as_rotvec()/np.diff(times)[:, None]
    angular[0] = angular[1]
    return angular
