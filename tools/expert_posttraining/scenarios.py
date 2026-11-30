"""Scene-balanced expert tasks with shared counterfactual boundary seeds."""
import numpy as np

from microfly.primitive.linear_maps import append_object
from tools.expert_posttraining.route_labels import box


def scene(config, job):
    settings = config['maps']
    rng = np.random.default_rng([settings['seed'], job['map_index']])
    lower, upper = np.asarray(settings['lower_m']), np.asarray(settings['upper_m'])
    middle, size = (lower+upper)/2, upper-lower
    thickness = settings['wall_thickness_m']
    geometry = []
    for axis in range(3):
        for sign in (-1, 1):
            center, dimensions = middle.copy(), size.copy()
            center[axis] += sign*(size[axis]+thickness)/2
            dimensions[axis] = thickness
            geometry.append(box(center.tolist(), dimensions.tolist()))
    focus = np.array([rng.uniform(*settings['focus_x_m']), rng.uniform(*settings['focus_y_m'])])
    radius, height = rng.uniform(*settings['pillar_radius_m']), rng.uniform(*settings['pillar_height_m'])
    def pillar(xy, r=radius, h=height):
        append_object(geometry, dict(kind='pillar', values=[r, h]), xy, 0.)
    family = job['family']
    if family == 'off_path':
        pillar(focus+[0, rng.choice([-1, 1])*rng.uniform(*settings['off_path_offset_m'])])
    elif family in ('frontal', 'recovery', 'asymmetric'):
        pillar(focus)
        if family == 'asymmetric':
            # A side wall joins the front obstacle: the opposite side remains open.
            sign = int(rng.choice([-1, 1]))
            edge = upper[1] if sign > 0 else lower[1]
            geometry.append(box([focus[0], (focus[1]+edge)/2, middle[2]],
                                [2*radius, abs(edge-focus[1]), size[2]]))
    elif family == 'slalom':
        count = int(rng.integers(settings['slalom_count'][0], settings['slalom_count'][1]+1))
        for index, x in enumerate(np.linspace(-settings['slalom_length_m']/2, settings['slalom_length_m']/2, count)):
            pillar([x, (-1)**index*rng.uniform(*settings['slalom_lateral_m'])])
    elif family == 'forest':
        extent = np.array(settings['forest_size_m'])
        density = rng.uniform(*settings['forest_density_per_m2'])
        for _ in range(round(density*np.prod(extent))):
            pillar(rng.uniform(-extent/2, extent/2), rng.uniform(*settings['pillar_radius_m']),
                   rng.uniform(*settings['pillar_height_m']))
    elif family == 'vertical':
        gap = rng.uniform(*settings['vertical_opening_height_m'])
        # Sample passage height in the actual planning domain. The room may
        # extend above the permitted flight ceiling; that space is not a path.
        flight_top = min(upper[2], config['route_planning'].get('route_max_height_m', upper[2]))
        if not 0 < gap < flight_top-lower[2]:
            raise ValueError('Vertical passage must fit inside the permitted flight heights.')
        hanging = bool(rng.integers(2))
        obstacle_bottom, obstacle_top = ((lower[2]+gap, upper[2]) if hanging else
                                         (lower[2], flight_top-gap))
        obstacle_height = obstacle_top-obstacle_bottom
        z = (obstacle_top+obstacle_bottom)/2
        geometry.append(box([focus[0], middle[1], z],
                            [rng.uniform(*settings['vertical_thickness_m']), size[1], obstacle_height]))
    elif family != 'clear':
        raise ValueError(f'Unknown scenario family: {family}')
    return dict(schema='collision_scene_v1', lower_m=lower.tolist(), upper_m=upper.tolist(),
                geometry=geometry, family=family, scene_id=job['id'], focus_xy_m=focus.tolist())


def boundary(config, job, band, attempt, dynamics):
    # Family is intentionally absent: counterpart maps receive exactly the same
    # task/PVA request. The recovery family explicitly broadens heading error.
    rng = np.random.default_rng([config['maps']['seed'], job['map_index'], band, attempt])
    settings = config['sampling']
    speed = float(rng.uniform(*config['quota']['speed_bands_mps'][band]))
    distance = max(rng.uniform(*settings['start_distance_m']),
                   speed*settings['reaction_time_s']+speed**2/(2*settings['braking_acceleration_mps2']))
    start = np.array([-distance, rng.uniform(*settings['start_lateral_m']), rng.uniform(*settings['height_m'])])
    goal = np.array([rng.uniform(*settings['goal_distance_m']), rng.uniform(*settings['start_lateral_m']),
                     rng.uniform(*settings['height_m'])])
    if rng.random() < settings['same_goal_height_probability']:
        goal[2] = start[2]
    heading_range = settings['recovery_heading_offset_deg'] if job['family'] == 'recovery' else settings['heading_offset_deg']
    heading = np.deg2rad(rng.uniform(*heading_range))
    actual = speed*rng.uniform(*settings['initial_speed_fraction'])
    vz = actual*rng.uniform(*settings['vertical_velocity_fraction'])
    horizontal = np.sqrt(actual**2-vz**2)
    velocity = np.array([horizontal*np.cos(heading), horizontal*np.sin(heading), vz])
    acceleration = rng.uniform(*settings['initial_acceleration_fraction'], size=3)*speed
    direction = (goal-start)/np.linalg.norm(goal-start)
    return dict(initial_pva=np.column_stack((start, velocity, acceleration)).tolist(),
                terminal_pva=np.column_stack((goal, direction*speed*settings.get('terminal_speed_fraction', 1.), np.zeros(3))).tolist(),
                desired_speed_mps=speed, speed_limit_mps=dynamics['speed_limit_mps'],
                counterpart_key=f"map{job['map_index']}-band{band}-request{attempt}")
