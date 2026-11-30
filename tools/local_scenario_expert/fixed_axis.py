"""Expert planning on the persistent axis of a recursive micro-scene task."""
from dataclasses import asdict

import numpy as np
import torch

from microfly.geometry import AnalyticDistanceField
from microfly.planner.route import evaluate_route
from tools.expert_posttraining.clearance import endpoint_center_bounds
from tools.expert_posttraining.side_gate import SideGate
from .axis_recovery import axis_signals, dwell_completed, dwell_ends, post_pass_gaps, settled_frames
from .geometry import obstacle_line_interval
from .planar_coverage import Opening
from .passage import forward_obstacles, free_position, recovery_candidate


def axis_coordinates(task):
    direction = np.asarray(task['direction'])
    left = np.array([-direction[1], direction[0], 0.])
    offset = np.asarray(task['start']) - task['intent_origin']
    return float(offset @ direction), float(offset @ left), float(np.asarray(task['velocity']) @ left)


def initialize_axis(task, scene, config, margin):
    """Find the successive free gaps of the original crossing on its fixed axis."""
    origin = np.asarray(task['intent_origin'])
    direction = np.asarray(task['direction'])
    lower, upper = endpoint_center_bounds(scene, config, margin)
    moving = direction != 0
    edge = np.where(direction > 0, upper, lower)
    limit = float(np.min((edge[moving] - origin[moving]) / direction[moving]))
    intervals = []
    for enter, exit_, _ in forward_obstacles(scene, origin, direction, margin):
        if intervals and enter <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], exit_)
        else:
            intervals.append([enter, exit_])
    crossing_end = float((np.asarray(task['goal']) - origin) @ direction)
    task.update(axis_intervals_m=intervals, axis_crossing_end_m=crossing_end,
                axis_limit_m=limit, axis_interval_index=0, axis_clearance_m=margin)
    continue_on_axis(task, config)


def continue_on_axis(task, config):
    """Slide one teacher endpoint forward; intermediate gaps impose no trajectory constraints."""
    station, _, _ = axis_coordinates(task)
    intervals = task['axis_intervals_m']
    index = next((i for i, (_, end) in enumerate(intervals) if end >= station), len(intervals))
    speed = task['speed']
    pilot = config['pilot']
    endpoint_clearance = pilot['minimum_endpoint_clearance_m']
    departure = max(endpoint_clearance, speed * config['fixed_axis']['recovery_time_s'])
    approach = max(endpoint_clearance, speed * pilot['reaction_time_s'],
                   speed**2 / (2 * pilot['braking_acceleration_mps2']))
    goal_station = station + speed * pilot['future_route_time_s']
    for entry, end in intervals[index:]:
        if entry > goal_station + approach:
            break
        goal_station = max(goal_station, end + departure)
    goal_station = min(goal_station, task['axis_limit_m'])
    direction = np.asarray(task['direction'])
    goal = np.asarray(task['intent_origin']) + goal_station * direction
    forward_remaining = float((goal - task['start']) @ direction)
    available = (forward_remaining > config['quality']['boundary_position_tolerance_m']
                 and not any(a <= goal_station <= b for a, b in intervals[index:]))
    active = index < len(intervals) and intervals[index][0] <= goal_station
    crossing_pending = index < len(intervals) and intervals[index][0] <= task['axis_crossing_end_m']
    task.update(goal=goal.tolist() if available else task['start'], axis_goal_station_m=goal_station,
                axis_gap_active=active, axis_interval_index=index,
                axis_crossing_pending=crossing_pending, axis_goal_available=available)
    if config['fixed_axis'].get('cruise_through_gap', False):
        task['terminal_velocity'] = (task['speed'] * np.asarray(task['direction'])).tolist()


def first_crossing_window(crossing, horizon, visual_hz):
    """First future camera tick whose label contains the forward crossing."""
    entry = np.ceil((crossing - horizon) * visual_hz) / visual_hz
    return {float(entry)} if 0 < entry < crossing else set()


def turn_visits(route, section, horizon, prefix, visual_hz, velocity_tolerance):
    """Visit the approach when the gate enters the label and before the strongest outward turn."""
    side = route.get('axis_passing_side', 0)
    if not side:
        return set()
    crossing = route['axis_crossing_time_s']
    stamps = first_crossing_window(crossing, horizon, visual_hz)
    times = np.arange(int(np.floor((crossing - prefix) * visual_hz)) + 1) / visual_hz
    if len(times):
        left = SideGate(**section).left
        lateral = np.asarray(route['velocity']) @ left
        sample_times = route['time_s']
        gain = side * (np.interp(times + prefix, sample_times, lateral) - np.interp(times, sample_times, lateral))
        frame = int(np.argmax(gain))
        if frame > 0 and gain[frame] > velocity_tolerance:
            stamps.add(float(times[frame]))
    return stamps


def recovery_visit_schedule(route, task, policy, visual_hz):
    """Return ordinary inward events and a camera tick that can teach the final settling motion."""
    gaps = list(post_pass_gaps(task))
    if not gaps:
        return [], []
    times = np.arange(int(np.floor(route['duration_s'] * visual_hz)) + 1) / visual_hz
    if len(times) < 2:
        return [], []
    states = evaluate_route(route['coefficients'], route['durations_s'], np.minimum(times, route['duration_s']))
    station, error, lateral, forward = axis_signals(states, task)
    inward = (error * lateral < 0) & (forward > 0)
    off_axis = abs(error) > policy['axis_band_m']
    moving_laterally = abs(lateral) > policy['lateral_speed_band_mps']
    visit = np.zeros(len(times) - 1, dtype=bool)
    for end, next_entry in gaps:
        gap = (station > end) & (station < next_entry)
        active = gap & inward & (off_axis | moving_laterally)
        visit |= active[1:] & ~active[:-1]
        visit |= gap[1:] & (forward[1:] > 0) & off_axis[:-1] & ~off_axis[1:]
    clear = gap & (forward > 0)
    stable = clear & settled_frames(station, error, lateral, forward, policy)
    complete = dwell_completed(times, stable, policy['dwell_s'])
    finishing = []
    if complete[-1] and not stable.all():
        entry = np.flatnonzero(~stable)[-1] + 1
        finish = times[entry:][complete[entry:]][0]
        # Keep both a physical correction and the configured dwell in the same future window.
        clear_suffix = np.logical_and.accumulate(clear[::-1])[::-1]
        eligible = ((times > 0) & clear_suffix & (off_axis | moving_laterally) & (times < times[entry])
                    & (times + task['horizon_s'] >= finish) & (times + task['horizon_s'] <= route['duration_s']))
        frames = np.flatnonzero(eligible)
        if frames.size:
            finishing.append(float(times[frames[0]]))
    return times[1:][visit].tolist(), finishing


def recovery_visits(route, task, policy, visual_hz):
    events, finishing = recovery_visit_schedule(route, task, policy, visual_hz)
    return sorted(set(events + finishing))


def pending_side_gate(task):
    """Place the search section inside the uncleared part of the current blockage."""
    if not task['axis_gap_active'] or not task['axis_goal_available']:
        return None
    station, _, _ = axis_coordinates(task)
    entry, exit_ = task['axis_intervals_m'][task['axis_interval_index']]
    if station >= exit_:
        return None
    crossing = (max(entry, station) + exit_) / 2
    direction = np.asarray(task['direction'])
    point = np.asarray(task['intent_origin']) + crossing * direction
    return SideGate(tuple(point.tolist()), tuple(task['direction']))


def passage_proposals(task, scene, section, config):
    """Explore free lateral intervals at the active blockage, including interior gaps."""
    search = config['pilot'].get('passage_search')
    if search is None:
        return []
    offsets = np.unique(np.asarray(search['lateral_offsets_m'], dtype=float))
    speeds = np.unique(np.asarray(search['speed_fractions'], dtype=float))[::-1]
    if (not len(offsets) or not np.isfinite(offsets).all() or offsets.min() < 0 or
            not len(speeds) or not np.isfinite(speeds).all() or speeds.min() <= 0 or speeds.max() > 1):
        raise ValueError('Passage search requires finite nonnegative offsets and speed fractions in (0, 1].')
    margin = task['axis_clearance_m']
    lower, upper = endpoint_center_bounds(scene, config, margin)
    pose = np.eye(4)
    pose[:3,3] = (lower + upper) / 2
    room = dict(kind='box', dimensions=upper-lower, pose=pose)
    tolerance = config['quality']['boundary_position_tolerance_m']
    proposals = []
    opening = Opening.on_current_leg(task, config)
    if opening is not None:
        # The sampled segment already excludes both obstacles and the vehicle envelope.
        gate = opening.section
        span = max(0., opening.half_width - tolerance)
        positions = np.unique(np.clip(np.r_[0., offsets, -offsets], -span, span))
        for offset in positions:
            position = np.asarray(gate.origin_world_m) + offset*np.asarray(gate.left)
            proposals.extend(dict(side=0, section=asdict(gate), position_world_m=position.tolist(),
                                  direction_world=task['direction'], speed_fraction=float(speed))
                             for speed in speeds)
    if section is None:
        return proposals
    origin = np.asarray(section.origin_world_m)
    for side in (1, -1):
        ray = side * np.asarray(section.left)
        bounds = obstacle_line_interval(room, origin, ray)
        if bounds is None or bounds[1] <= 0:
            continue
        cursor, end = max(0., bounds[0]), bounds[1]
        hits = forward_obstacles(scene, origin, ray, margin)
        for entry, exit_, _ in [*hits, (end, end, None)]:
            far = min(entry, end)
            if far - cursor > 2*tolerance:
                # If the gap is narrower than an offset, test its middle once.
                choices = offsets if cursor > 0 else offsets[offsets > 0]
                samples = np.minimum(cursor + tolerance + choices, (cursor + far)/2)
                for distance in np.unique(samples):
                    position = (origin + distance*ray).tolist()
                    proposals.extend(dict(side=side, position_world_m=position, speed_fraction=float(speed))
                                     for speed in speeds)
            cursor = max(cursor, exit_)
            if cursor >= end:
                break
    return proposals


def recovery_side_gate(task, scene, route):
    """Center the lateral search on the first obstacle blocking the actual recovery."""
    if not task['axis_goal_available']:
        return None
    start = np.asarray(task['start'])
    delta = np.asarray(task['goal']) - start
    distance = np.linalg.norm(delta)
    direction = delta / distance
    margin = task['axis_clearance_m']
    for entry, exit_, index in forward_obstacles(scene, start, direction, margin):
        if entry < distance and exit_ > 0:
            station = (entry + min(exit_, distance)) / 2
            return obstacle_side_gate(scene, index, start + station * direction, direction)

    positions = np.asarray(route['position'])
    stations = (positions - start) @ direction
    within_plan = (stations > 0) & (stations < distance)
    points = torch.as_tensor(positions)
    contacts = []
    for index, obstacle in enumerate(scene['geometry']):
        field = AnalyticDistanceField([obstacle], scene['lower_m'], scene['upper_m'], enforce_bounds=False)
        blocked = within_plan & (field(points).numpy() < margin)
        contact = np.flatnonzero(blocked)
        if len(contact):
            contacts.append((int(contact[0]), index))
    if not contacts:
        return None
    frame, obstacle = min(contacts)
    return obstacle_side_gate(scene, obstacle, positions[frame], direction)


def obstacle_side_gate(scene, obstacle, witness, direction):
    center = np.asarray(scene['geometry'][obstacle]['pose'])[:3, 3].copy()
    center[2] = witness[2]
    origin = center + ((witness - center) @ direction) * direction
    return SideGate(tuple(origin.tolist()), tuple(direction.tolist()))


def straight_dwell(states, task, config):
    settings = config['fixed_axis']
    if task['axis_crossing_pending']:
        return np.zeros(len(states['position']), dtype=bool)
    station, error, side_speed, forward_speed = axis_signals(states, task)
    prior = task['axis_intervals_m'][:task['axis_interval_index']]
    exit_ = prior[-1][1] if prior else 0.
    settled = settled_frames(station, error, side_speed, forward_speed, settings) & (station >= exit_)
    ticks = int(np.ceil(settings['dwell_s'] * config['local_collection']['visual_hz']))
    return dwell_ends(settled, ticks)


def comparable_return_delays(routes, task, policy):
    """Extra seconds to demonstrated stable return beyond the same blockage, in expert slot order."""
    delays = np.zeros(len(routes))
    if len(routes) != 2 or not task['axis_goal_available']:
        return delays, False
    exits = [end for entry, end in task['axis_intervals_m'] if entry <= task['axis_crossing_end_m']]
    if not exits:
        return delays, False
    completions, resolutions = [], []
    for route in routes:
        station, offset, lateral, forward = axis_signals(
            {key: np.asarray(route[key]) for key in ('position', 'velocity')}, task)
        time = np.asarray(route['time_s'])
        settled = settled_frames(station, offset, lateral, forward, policy) & (station >= max(exits))
        complete = np.flatnonzero(dwell_completed(time, settled, policy['dwell_s']))
        if not complete.size:
            return delays, False
        completions.append(time[complete[0]])
        resolutions.append(np.max(np.diff(time)))
    # Differences smaller than one teacher time step do not order symmetric branches.
    return np.maximum(np.asarray(completions) - min(completions) - max(resolutions), 0.), True


def free_axis_candidate(task, config):
    """Recover the original lateral position and then sustain forward motion."""
    direction = np.asarray(task['direction'])
    origin = np.asarray(task['intent_origin'])
    recovery_time = config['fixed_axis']['recovery_time_s']
    duration = max(config['pilot']['future_route_time_s'], recovery_time + config['fixed_axis']['dwell_s'])
    boundary = dict(task, switch_s=recovery_time, terminal_velocity=task['speed'] * direction)
    end = origin + ((free_position(boundary) - origin) @ direction) * direction
    candidate = recovery_candidate(boundary, config['pilot']['sample_period_s'], duration,
                                   recovery_position=end)
    candidate['frontend'] = 'fixed_axis_recovery'
    return candidate
