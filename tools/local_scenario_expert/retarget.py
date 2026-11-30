"""Change task intent at a visited state without changing its physical history."""
import numpy as np
from .geometry import footprint_radius, segment_intersects, obstacle_line_interval
from tools.expert_behavior_pilot.states import minimum_clearance


def validate(settings):
    if settings.get('trigger', 'each_visit') not in ('each_visit', 'task_progress'):
        raise ValueError('Unknown goal transition trigger')
    if settings.get('trigger') == 'task_progress':
        angle = settings['maximum_goal_change_deg']
        if not np.isfinite(angle) or not 0 <= angle <= 180:
            raise ValueError('Goal direction limit must be finite and between 0 and 180 degrees')


def transition_trigger(task, scene, body_clearance, arrival_radius):
    """Finish the original crossing before starting another local navigation intent."""
    start = np.asarray(task['start'])
    goal = np.asarray(task['goal'])
    if np.linalg.norm(goal-start) <= arrival_radius:
        return 'near_goal'
    origin = np.asarray(task['intent_origin'])
    delta = goal-origin
    length = np.linalg.norm(delta)
    if length <= np.finfo(float).eps:
        return 'keep_goal'
    direction = delta/length
    exits = []
    for obstacle in scene['geometry']:
        interval = obstacle_line_interval(obstacle, origin, direction)
        if interval is not None and interval[1] >= 0 and interval[0] <= length:
            # Whole horizontal footprint, rather than just the original intersecting chord.
            center = np.asarray(obstacle['pose'])[:3, 3]
            exits.append(float((center-origin)@direction) + footprint_radius(obstacle))
    if exits and (start-origin)@direction >= max(exits)+body_clearance:
        return 'original_obstacles_passed'
    return 'keep_goal'


def retarget(task, scene, field, body_radius, settings, clearance, rng, arrival_radius=None):
    trigger = settings.get('trigger', 'each_visit')
    if trigger == 'task_progress':
        if arrival_radius is None:
            raise ValueError('Task-progress transitions require the shared arrival radius')
        trigger = transition_trigger(task, scene, body_radius+clearance, arrival_radius)
        if trigger == 'keep_goal':
            return task, dict(changed=False, reason='current_task_in_progress', previous_goal=task['goal'])
    start=np.asarray(task['start']);velocity=np.asarray(task['velocity'])
    heading=velocity if np.linalg.norm(velocity)>np.finfo(float).eps else np.asarray(task['direction'])
    heading=heading/np.linalg.norm(heading)
    minimum_cosine=np.cos(np.deg2rad(settings['maximum_heading_change_deg']))
    previous_direction = np.asarray(task['direction'])
    previous_direction = previous_direction/np.linalg.norm(previous_direction)
    goal_cosine = (np.cos(np.deg2rad(settings['maximum_goal_change_deg']))
                   if 'maximum_goal_change_deg' in settings else None)
    obstacles=scene['geometry']
    for index in rng.permutation(len(obstacles)):
        obstacle=obstacles[index]
        center=np.asarray(obstacle['pose'])[:3,3].copy();center[2]=start[2]
        delta=center-start;distance=np.linalg.norm(delta)
        if distance<=np.finfo(float).eps:
            continue
        direction=delta/distance
        if direction@heading<minimum_cosine:
            continue
        lateral=np.array([-direction[1],direction[0],0.])
        goal=center+direction*(footprint_radius(obstacle)+rng.uniform(*settings['after_obstacle_m']))
        goal+=lateral*rng.uniform(*settings['lateral_offset_m'])
        delta=goal-start;distance=np.linalg.norm(delta)
        if not settings['distance_m'][0]<=distance<=settings['distance_m'][1]:
            continue
        if (delta/distance)@heading<minimum_cosine:
            continue
        if goal_cosine is not None and (delta/distance)@previous_direction < goal_cosine:
            continue
        if minimum_clearance(field,goal[None],body_radius)<clearance or not segment_intersects(scene,start,goal):
            continue
        updated=dict(task,goal=goal.tolist(),direction=(delta/distance).tolist(),intent_origin=task['start'])
        return updated,dict(changed=True,previous_goal=task['goal'],obstacle_index=int(index),
                            trigger=trigger, goal=goal.tolist(),
                            goal_direction_change_deg=float(np.rad2deg(np.arccos(np.clip((delta/distance)@previous_direction,-1,1)))),
                            heading_change_deg=float(np.rad2deg(np.arccos(np.clip((delta/distance)@heading,-1,1)))))
    return task,dict(changed=False,reason='no_clear_forward_obstructed_target',trigger=trigger,previous_goal=task['goal'])
