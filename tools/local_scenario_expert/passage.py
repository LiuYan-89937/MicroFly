"""Direction-conditioned passage and free-position cruise recovery for expert collection."""
import numpy as np
import torch

from microfly.planner.trajectory import quintic_coefficients
from tools.expert_posttraining.route_pool import route_candidate
from .geometry import footprint_radius, obstacle_line_interval


def forward_obstacles(scene, origin, direction, margin):
    """Ordered intersections with clearance-expanded upright footprints on this branch."""
    hits = []
    for index, obstacle in enumerate(scene['geometry']):
        expanded = np.array(obstacle['dimensions'], dtype=float)
        if obstacle['kind'] == 'cylinder':
            expanded[0] += margin
        elif obstacle['kind'] == 'box':
            expanded[:2] += 2 * margin
        expanded[-1] += 2 * margin
        interval = obstacle_line_interval(dict(obstacle, dimensions=expanded), origin, direction)
        if interval is not None and interval[1] >= 0:
            hits.append((max(0., interval[0]), interval[1], index))
    return sorted(hits)


def visit_interval(config, depth):
    """First visual frame at or after each scheduled switch, without cumulative drift."""
    hz = config['local_collection']['visual_hz']
    ticks = config['recursive_collection']['execution_fraction'] * config['dataset']['horizon_s'] * hz
    return (np.ceil((depth+1)*ticks) - np.ceil(depth*ticks)) / hz


def free_position(task):
    # Integral of the cubic Hermite velocity with prescribed boundary velocities
    # and accelerations, leaving position free at the end of the recovery.
    t = task['switch_s']
    return (np.asarray(task['start']) + (np.asarray(task['velocity']) + task['terminal_velocity'])*(t/2)
            + np.asarray(task['acceleration'])*(t*t/12))


def update_passage(task, depth, config, scene, margin):
    direction = np.asarray(task['direction'])
    position = np.asarray(task['start'])
    desired = task['speed'] * direction
    task.update(switch_s=float(visit_interval(config, depth)), terminal_velocity=desired.tolist())
    origin = np.asarray(task['intent_origin'])
    along = (position - origin) @ direction
    previous = task.get('active_obstacle')
    passed = list(task.get('passed_obstacles', []))
    if previous is not None and along >= task['exit_station_m']:
        passed.append(previous)
        previous = None

    lookahead = config['pilot']['future_route_time_s'] * task['speed']
    distance = max(lookahead, (np.asarray(task['intent_goal']) - position) @ direction)
    hits = forward_obstacles(scene, position, direction, margin)
    in_task = [(enter, exit_, i) for enter, exit_, i in hits if enter <= distance and i not in passed]
    active = previous
    if active is None and in_task and (depth == 0 or in_task[0][0] <= lookahead):
        active = in_task[0][2]
    task.update(active_obstacle=active, passed_obstacles=passed,
                forward_obstacles=[i for _, _, i in in_task])
    departure = config['pilot']['minimum_after_obstacle_m']
    if active is not None:
        item = scene['geometry'][active]
        center = np.asarray(item['pose'])[:3, 3]
        # Clear the entire footprint before releasing a committed turn.
        exit_station = float((center-origin) @ direction + footprint_radius(item) + margin)
        task.update(passage_phase='passage', exit_station_m=exit_station)
        travel = max(lookahead, exit_station-along+departure)
        # Avoid placing a native through-goal inside the next obstacle in the cluster.
        for enter, exit_, _ in hits:
            if enter <= travel <= exit_:
                travel = exit_ + departure
        goal = position + travel * direction
    else:
        settled = (np.linalg.norm(np.asarray(task['velocity'])-desired) <= config['quality']['boundary_velocity_tolerance_mps']
                   and np.linalg.norm(task['acceleration']) <= config['quality']['boundary_acceleration_tolerance_mps2'])
        task.update(passage_phase='cruise' if settled else 'recovery', exit_station_m=None)
        goal = free_position(task) + desired*(config['pilot']['future_route_time_s']-task['switch_s'])
    task['goal'] = goal.tolist()


def cruise_window(task, label, tolerances):
    if task['passage_phase'] != 'cruise' or task.get('forward_obstacles'):
        return False
    return (np.linalg.norm(np.asarray(label['velocity']) - task['terminal_velocity'], axis=1).max()
            <= tolerances['boundary_velocity_tolerance_mps']
            and np.linalg.norm(label['acceleration'], axis=1).max()
            <= tolerances['boundary_acceleration_tolerance_mps2'])


def recovery_candidate(task, period, duration, *, recovery_position=None):
    """Minimum jerk to commanded velocity at a free or prescribed recovery position."""
    p, v, a = (torch.tensor(task[key], dtype=torch.float64)
               for key in ('start', 'velocity', 'acceleration'))
    target = torch.tensor(task['terminal_velocity'], dtype=torch.float64)
    t = task['switch_s']
    end = torch.from_numpy(free_position(task) if recovery_position is None else recovery_position)
    zero = torch.zeros_like(p)
    ds = [t]
    coeffs = [quintic_coefficients(p, v, a, end, target, zero, t).tolist()]
    remaining = duration - t
    final = end + target*remaining
    if remaining > 0:
        ds.append(remaining)
        coeffs.append(quintic_coefficients(end, target, zero, final, target, zero, remaining).tolist())
    route = dict(waypoints=[p.tolist(), final.tolist()], coefficients=coeffs, durations_s=ds,
                 initial_pva=torch.stack((p,v,a), dim=1).tolist(),
                 terminal_pva=torch.stack((final,target,zero), dim=1).tolist(), elapsed_s=0.)
    return dict(route_candidate(route, period), frontend='free_position_velocity_recovery')
