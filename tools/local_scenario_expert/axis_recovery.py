"""Measure motion relative to the original task axis for the teacher and the supervision index."""
import numpy as np


MOTION_CONTRACT = 'fixed_axis_expert_window_motion_v2'


def axis_signals(states, task):
    direction = np.asarray(task['direction'])
    left = np.array([-direction[1], direction[0], 0.])
    offset = np.asarray(states['position']) - task['intent_origin']
    velocity = np.asarray(states['velocity'])
    return offset @ direction, offset @ left, velocity @ left, velocity @ direction


def post_pass_gaps(task):
    """Free axial intervals after each inflated blockage on this task."""
    intervals = task['axis_intervals_m']
    for index, (entry, exit_) in enumerate(intervals):
        if entry > task['axis_crossing_end_m']:
            break
        next_entry = intervals[index + 1][0] if index + 1 < len(intervals) else np.inf
        yield exit_, next_entry


def settled_frames(station, error, lateral_speed, forward_speed, settings):
    forward = (forward_speed > 0) & np.r_[True, np.diff(station) > 0]
    return (forward & (abs(error) <= settings['axis_band_m'])
            & (abs(lateral_speed) <= settings['lateral_speed_band_mps']))


def dwell_ends(mask, ticks):
    settled = np.zeros(len(mask), dtype=bool)
    if len(mask) > ticks:
        counts = np.convolve(mask.astype(int), np.ones(ticks + 1, dtype=int), 'valid')
        settled[ticks:] = counts == ticks + 1
    return settled


def first_dwell(mask, ticks):
    ends = np.flatnonzero(dwell_ends(mask, ticks))
    return int(ends[0] - ticks) if len(ends) else None


def dwell_completed(times, mask, duration):
    """Elapsed physical time also handles a fractional last trajectory sample."""
    starts = mask & ~np.r_[False, mask[:-1]]
    start_time = np.maximum.accumulate(np.where(starts, times, -np.inf))
    rounding = np.spacing(max(1., float(times[-1]), duration))
    return mask & (times - start_time >= duration - rounding)


def return_motion(states, times, task, policy, tolerances):
    """Describe one admitted expert in the task frame, over the interval actually supplied."""
    station, error, lateral, forward = axis_signals(states, task)
    absolute = np.abs(error)
    outside = (absolute > policy['axis_band_m']) | (np.abs(lateral) > policy['lateral_speed_band_mps'])
    settled = settled_frames(station, error, lateral, forward, policy)
    position_tol = tolerances['boundary_position_tolerance_m']
    returning = in_clear_gap = clear_return = finished = False
    gaps = list(post_pass_gaps(task))
    for index, (exit_, next_entry) in enumerate(gaps):
        clear = (station > exit_) & (station < next_entry) & (forward > 0)
        advancing = clear[:-1] & clear[1:] & (np.diff(station) > 0)
        inward = advancing & (outside[:-1] | outside[1:]) & (np.diff(absolute) < -position_tol)
        returning |= bool(inward.any())
        if clear.all() and np.all(np.diff(station) > 0):
            in_clear_gap = True
            # A return can start by braking lateral velocity just as the aircraft crosses the axis.
            clear_return |= bool(outside[0] and ((inward.any() and absolute[-1] < absolute[0] - position_tol)
                                                 or settled[-1]))
        if index == len(gaps) - 1 and clear[-1] and outside.any():
            after_excursion = np.logical_or.accumulate(outside)
            finished = bool(dwell_completed(times, clear & settled & after_excursion, policy['dwell_s'])[-1])
    return dict(inward=returning, in_clear_gap=in_clear_gap, clear_return=clear_return, settled=finished)


def primary_motion(straight, expert_motion, *, encountered, bypass, crosses_opening):
    """Each observation occupies one quota even if a bypass includes an inward segment."""
    if bypass:
        return 'avoidance'
    if all(straight):
        return 'straight'
    if encountered and all(motion['clear_return'] for motion in expert_motion):
        return 'natural_recovery'
    if crosses_opening or (encountered and not all(motion['in_clear_gap'] for motion in expert_motion)):
        return 'avoidance'
    return 'unattributed_correction'


def recovery_annotations(station, error, lateral_speed, forward_speed, visible, pillars, padding,
                         period, settings):
    if visible.shape != (len(station), len(pillars)):
        raise ValueError('Pillar visibility must match the committed visual clock and scene.')
    passed = np.full(len(station), -1, dtype=int)
    exits = np.asarray([center + radius + padding for center, _, radius in pillars])
    for index in np.argsort(exits, kind='stable'):
        passed[station >= exits[index]] = index
    rows = np.flatnonzero(passed >= 0)
    recovery_priority = np.zeros(len(station), dtype=bool)
    recovery_priority[rows] = ((visible[rows, passed[rows]] == 0)
                               & (abs(error[rows]) > settings['axis_band_m']))
    settled = settled_frames(station, error, lateral_speed, forward_speed, settings)
    ticks = int(np.ceil(settings['dwell_s'] / period))
    recovered = np.zeros(len(station), dtype=bool)
    for index in range(len(pillars)):
        recovered |= dwell_ends(settled & (passed == index), ticks)
    return dict(last_passed_pillar_index=passed, post_pass_off_axis=recovery_priority,
                axis_recovered=recovered)
