"""Two-dimensional micro-map layouts and fixed-axis tasks with a physical approach distance."""
from itertools import combinations

import numpy as np

from .geometry import obstacle_line_interval, segment_intersects
from .passage import forward_obstacles


def indoor_bounds(scene, config, rng):
    """Fit the measured room and straight approach, then move its four side walls out for bypasses."""
    layout = config['scene_modules']
    wall_outset = layout.get('wall_outset_m', 0.)
    if not np.isfinite(wall_outset) or wall_outset < 0:
        raise ValueError('wall_outset_m must be a finite nonnegative distance.')
    xy_min, xy_max = [], []
    for body in scene['geometry']:
        pose = np.asarray(body['pose'])
        half = (body['dimensions'][0] if body['kind'] == 'cylinder'
                else np.abs(pose[:2, :2]) @ (np.asarray(body['dimensions'][:2]) / 2))
        xy_min.append(pose[:2, 3] - half)
        xy_max.append(pose[:2, 3] + half)
    lower = np.array(scene['lower_m'], dtype=float, copy=True)
    upper = np.array(scene['upper_m'], dtype=float, copy=True)
    if xy_min:
        pad = rng.uniform(*layout['room_padding_m'], size=(2, 2))
        lo = np.maximum(lower[:2], np.min(xy_min, axis=0) - pad[0])
        hi = np.minimum(upper[:2], np.max(xy_max, axis=0) + pad[1])
        axis = int(np.argmax(hi - lo))
        vmax = max(band[1] for band in config['quota']['speed_bands_mps'])
        approach = vmax * (config['local_collection']['history_s'] + config['pilot']['future_route_time_s'])
        straight_span = (approach + max(config['crossing']['after_obstacle_m'])
                         + 2 * config['pilot']['minimum_endpoint_clearance_m'])
        if straight_span > upper[axis] - lower[axis]:
            raise ValueError('Straight passage and visual warm-up exceed the configured world.')
        if hi[axis] - lo[axis] < straight_span:
            left = max(lower[axis], hi[axis] - straight_span)
            right = min(lo[axis], upper[axis] - straight_span)
            lo[axis] = rng.uniform(left, right)
            hi[axis] = lo[axis] + straight_span
        lower[:2], upper[:2] = lo, hi
    lower[:2] -= wall_outset
    upper[:2] += wall_outset
    # The room is shared by all roots. Its calibration height is independent of each flight height.
    overhead = rng.choice(layout['overhead_returns_above_camera_m'])
    upper[2] = min(upper[2], config['local_collection']['height_m'] + layout['optical_origin_body_z_m'] + overhead)
    return dict(lower_m=lower.tolist(), upper_m=upper.tolist(),
                enclosure=dict(thickness_m=config['maps']['wall_thickness_m']))


def balanced_root_schedule(policy, families, rounds, seed):
    """Schedule root tasks, crossing speed and approach distance within each layout."""
    bands = policy['crossing']['approach_by_speed']
    patterns = [*policy['crossing']['avoidance_patterns'], 'straight']
    strata = policy['root_schedule']['interior_strata']
    if strata < 1 or rounds % len(bands) or families * (rounds // len(bands)) % (strata + 2):
        raise ValueError('A shard must cover near, far and each interior distance for every speed and task.')
    rng = np.random.default_rng(seed)
    offset = int(rng.integers(len(bands)))
    rows = []
    for turn in range(rounds):
        for family in range(families):
            tasks = []
            for slot, pattern in enumerate(patterns):
                band = (turn + family + slot + offset) % len(bands)
                speed, near, far = bands[band]
                task = dict(pattern=pattern, speed_mps=speed)
                if pattern != 'straight':
                    index = (turn // len(bands) * families + family + band + slot) % (strata + 2)
                    if index == 0:
                        distance = near
                        stratum = 'near'
                    elif index == strata + 1:
                        distance = far
                        stratum = 'far'
                    else:
                        distance = near + (index - 1 + rng.random()) * (far - near) / strata
                        stratum = f'interior_{index}'
                    task.update(approach_distance_m=float(distance), approach_stratum=stratum)
                tasks.append(task)
            rows.append(tasks)
    height_range = policy['root_schedule'].get('height_agl_range_m')
    if height_range is not None:
        low, high = height_range
        if not np.isfinite([low, high]).all() or not 0 < low <= high:
            raise ValueError('Root flight heights must be finite positive distances in ascending order.')
        # Draw after scheduling speed and approach. Map retries reuse the recorded request.
        for tasks in rows:
            for task in tasks:
                task['height_agl_m'] = float(rng.uniform(low, high))
    return rows


def planar_centers(settings, trials, rng):
    count = settings['count']
    extent = settings['half_extent_m']
    half_width = settings['center_spacing_m'] * np.sqrt(count) / 2
    for _ in range(trials):
        centers = rng.uniform(-half_width, half_width, size=(count, 2))
        if count < 2:
            return centers
        i, j = np.triu_indices(count, 1)
        vectors = centers[j] - centers[i]
        lengths = np.linalg.norm(vectors, axis=1)
        if lengths.min() < 2 * extent:
            continue
        # A third module should extend outside the half-width of the line of the farthest two.
        longest = int(np.argmax(lengths))
        axis = vectors[longest] / lengths[longest]
        width = np.abs((centers - centers[i[longest]]) @ np.array([-axis[1], axis[0]])).max()
        if count == 2 or width >= extent:
            return centers
    return None


def approach_range(settings, speed):
    table = np.asarray(settings['approach_by_speed'], dtype=float)
    if (table.ndim != 2 or table.shape[1] != 3 or not np.isfinite(table).all()
            or not np.all(np.diff(table[:, 0]) > 0) or np.any(table[:, 1] <= 0)
            or np.any(table[:, 1] > table[:, 2]) or not table[0, 0] <= speed <= table[-1, 0]):
        raise ValueError(f'Invalid approach-distance table or speed {speed}')
    return tuple(float(np.interp(speed, table[:, 0], table[:, col])) for col in (1, 2))


def interior_point(obstacle, height, rng):
    pose = np.asarray(obstacle['pose'])
    dims = np.asarray(obstacle['dimensions'])
    if obstacle['kind'] == 'cylinder':
        angle = rng.uniform(-np.pi, np.pi)
        local = dims[0] * np.sqrt(rng.random()) * np.array([np.cos(angle), np.sin(angle)])
    else:
        local = rng.uniform(-dims[:2] / 2, dims[:2] / 2)
    return np.r_[pose[:2, 3] + pose[:2, :2] @ local, height]


def module_openings(scene, height, body_margin):
    """Free line segments between neighboring surfaces inside an actual module."""
    objects = scene['geometry']
    openings = []
    for i, j in combinations(range(len(objects)), 2):
        a, b = objects[i], objects[j]
        if a['module_index'] != b['module_index']:
            continue
        p, q = [np.r_[np.asarray(o['pose'])[:2, 3], height] for o in (a, b)]
        direction = (q - p) / np.linalg.norm(q - p)
        lo = obstacle_line_interval(a, p, direction)[1] + body_margin
        hi = obstacle_line_interval(b, p, direction)[0] - body_margin
        if hi <= lo:
            continue
        ends = np.array([p + lo * direction, p + hi * direction])
        if segment_intersects(dict(geometry=[o for k, o in enumerate(objects) if k not in (i, j)]), *ends):
            continue
        openings.append(((i, j), ends))
    return openings


def planar_proposals(config, scene, speed, avoid, margin, rng, request):
    settings, local, pilot = config['crossing'], config['local_collection'], config['pilot']
    patterns = settings['avoidance_patterns']
    request = {} if request is None else request
    pattern = request.get('pattern')
    if pattern is None:
        pattern = rng.choice(patterns) if avoid else 'straight'
    if (avoid and pattern not in patterns) or (not avoid and pattern != 'straight'):
        raise ValueError(f'Root category and planar task pattern disagree: {avoid}, {pattern}')
    low, high = approach_range(settings, speed)
    if avoid:
        approach = request.get('approach_distance_m')
        approach = rng.uniform(low, high) if approach is None else float(approach)
        if not low <= approach <= high:
            raise ValueError(f'Approach {approach} outside [{low}, {high}] at {speed} m/s')
    floor = float(scene['lower_m'][2])
    height = floor + request['height_agl_m'] if 'height_agl_m' in request else local['height_m']
    objects = scene['geometry']
    if not objects and pattern != 'straight':
        return
    if objects and pattern in ('through_gap', 'straight'):
        openings = module_openings(scene, height, margin)
        if not openings:
            return
    if pattern == 'multi_module':
        pairs = [(i, j) for i, a in enumerate(objects) for j, b in enumerate(objects)
                 if a['module_index'] != b['module_index']]
        if not pairs:
            return
    for _ in range(pilot['state_trials']):
        after = rng.uniform(*settings['after_obstacle_m'])
        meta = dict(policy='planar_passage', pattern=str(pattern), height_agl_m=float(height - floor))
        if 'approach_stratum' in request:
            meta['approach_stratum'] = request['approach_stratum']
        if objects and pattern in ('through_gap', 'straight'):
            ids, opening = openings[int(rng.integers(len(openings)))]
            portal = opening[0] + rng.random() * (opening[1] - opening[0])
            meta.update(opening_obstacles=list(ids), opening_world_m=opening.tolist())
        if pattern == 'straight':
            if not objects:
                portal = np.r_[rng.uniform(scene['lower_m'][:2], scene['upper_m'][:2]), height]
            angle = rng.uniform(-np.pi, np.pi)
            direction = np.array([np.cos(angle), np.sin(angle), 0.])
            start = portal - speed * pilot['future_route_time_s'] * direction
            goal = portal + after * direction
            meta['crossed_obstacle_indices'] = []
            yield start, goal, meta
            continue
        if pattern == 'multi_module':
            front, second = pairs[int(rng.integers(len(pairs)))]
            point = interior_point(objects[front], height, rng)
            target = interior_point(objects[second], height, rng)
            direction = (target - point) / np.linalg.norm(target - point)
            end_station = obstacle_line_interval(objects[second], point, direction)[1]
        elif pattern == 'through_gap':
            options = [i for i in range(len(objects)) if i not in ids]
            if not options:
                return
            front = int(rng.choice(options))
            point = interior_point(objects[front], height, rng)
            direction = (portal - point) / np.linalg.norm(portal - point)
            end_station = np.linalg.norm(portal - point)
        elif pattern == 'single':
            front = int(rng.integers(len(objects)))
            point = interior_point(objects[front], height, rng)
            angle = rng.uniform(-np.pi, np.pi)
            direction = np.array([np.cos(angle), np.sin(angle), 0.])
            end_station = obstacle_line_interval(objects[front], point, direction)[1]
        else:
            raise ValueError(f'Unknown planar avoidance pattern {pattern}')
        entry = obstacle_line_interval(objects[front], point, direction)[0]
        start, goal = point + (entry - approach) * direction, point + (end_station + after) * direction
        length = np.linalg.norm(goal - start)
        hits = [h for h in forward_obstacles(scene, start, direction, 0.) if h[0] < length]
        if (not hits or hits[0][2] != front or not np.isclose(hits[0][0], approach)
                or hits[-1][1] >= length or (pattern == 'single' and len(hits) != 1)):
            continue
        meta.update(crossed_obstacle_indices=[h[2] for h in hits], approach_distance_m=float(hits[0][0]))
        yield start, goal, meta
