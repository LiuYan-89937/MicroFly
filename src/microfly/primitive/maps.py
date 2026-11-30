"""按种子生成多种密度的大地图；显示和风险共用同一实体列表。"""

import random


def _pose(position):
    return [[1.0, 0.0, 0.0, position[0]], [0.0, 1.0, 0.0, position[1]],
            [0.0, 0.0, 1.0, position[2]], [0.0, 0.0, 0.0, 1.0]]


def _entity(kind, dimensions, center):
    return {'kind': kind, 'pose': _pose(center), 'dimensions': dimensions}


def boundary_boxes(lower, upper, thickness):
    """Six solid faces whose interior surfaces coincide with the SDF bounds."""
    size = [hi - lo for lo, hi in zip(lower, upper, strict=True)]
    if len(size) != 3 or thickness <= 0 or min(size) <= 0:
        raise ValueError('Room dimensions and wall thickness must be positive.')
    center = [(lo + hi) / 2 for lo, hi in zip(lower, upper)]
    geometry = []
    for axis in range(3):
        dimensions = list(size)
        dimensions[axis] = thickness
        for surface in (lower[axis] - thickness / 2, upper[axis] + thickness / 2):
            position = list(center)
            position[axis] = surface
            geometry.append(_entity('box', dimensions, position))
    return geometry


def build_legacy_map(settings, *, split, density_index, map_index):
    """地图种子包含集合，训练和测试不共享地图。"""
    if split not in ('train', 'test'):
        raise ValueError('地图集合必须为 train 或 test。')
    size = [float(value) for value in settings['size_m']]
    margin = [float(value) for value in settings['placement_margin_m']]
    if len(size) != 3 or len(margin) != 3 or any(s <= 2*m or m <= 0 for s, m in zip(size, margin)):
        raise ValueError('地图尺寸和障碍放置余量无效。')
    density = settings['density_counts'][density_index]
    if len(density) != 2 or not 0 < density[0] <= density[1]:
        raise ValueError('障碍密度范围无效。')
    seed = f"{settings['seed']}:{split}:{density_index}:{map_index}"
    rng = random.Random(seed)
    lower = [-size[0]/2, -size[1]/2, 0.0]
    upper = [size[0]/2, size[1]/2, size[2]]
    thickness = float(settings['wall_thickness_m'])
    geometry = boundary_boxes(lower, upper, thickness)
    obstacles = []
    kinds = list(settings['obstacle_types'])
    count = rng.randint(*density)
    if not kinds or count < len(kinds):
        raise ValueError('每张地图的障碍数量须足以覆盖配置的类型。')
    selected = kinds + [rng.choice(kinds) for _ in range(count-len(kinds))]
    rng.shuffle(selected)
    for kind in selected:
        x = rng.uniform(lower[0]+margin[0], upper[0]-margin[0])
        y = rng.uniform(lower[1]+margin[1], upper[1]-margin[1])
        if kind == 'box':
            side = settings['box_side_range_m']
            dims = [rng.uniform(*side), rng.uniform(*side), rng.uniform(*settings['column_height_range_m'])]
            halfheight = dims[2]/2
        elif kind == 'wall':
            dims = [rng.uniform(*settings['wall_thickness_range_m']),
                    rng.uniform(*settings['wall_width_range_m']), rng.uniform(*settings['wall_height_range_m'])]
            halfheight = dims[2]/2
        elif kind == 'cylinder':
            dims = [rng.uniform(*settings['column_radius_range_m']), rng.uniform(*settings['column_height_range_m'])]
            halfheight = dims[1]/2
        elif kind == 'sphere':
            dims = [rng.uniform(*settings['sphere_radius_range_m'])]
            halfheight = dims[0]
        else:
            raise ValueError(f'地图未支持障碍类型 {kind}。')
        available = upper[2]-lower[2]-2*margin[2]-2*halfheight
        if available < 0:
            raise ValueError('障碍高度超出地图可用范围。')
        z = rng.uniform(lower[2]+margin[2]+halfheight, upper[2]-margin[2]-halfheight)
        entity = _entity('box' if kind == 'wall' else kind, dims, [x, y, z])
        obstacles.append({'kind': kind, 'geometry_index': len(geometry), 'center_m': [x, y, z], 'dimensions': dims})
        geometry.append(entity)
    return {'schema': 'collision_scene_v1', 'geometry': geometry, 'lower_m': lower, 'upper_m': upper,
            'generation': {'split': split, 'density_index': density_index, 'map_index': map_index,
                           'seed': seed, 'obstacles': obstacles}}
