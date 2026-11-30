"""Mixed square maps shared by rendering and collision geometry."""
from math import atan2, ceil, cos, hypot, pi, sin, sqrt, tan
import random
from scipy.spatial import cKDTree


def distance_to_segment(point, start, end):
    dx, dy = end[0]-start[0], end[1]-start[1]
    length2 = dx*dx+dy*dy
    if length2 == 0:
        return hypot(point[0]-start[0], point[1]-start[1])
    projection = max(0.0, min(1.0, ((point[0]-start[0])*dx+(point[1]-start[1])*dy)/length2))
    return hypot(point[0]-(start[0]+projection*dx), point[1]-(start[1]+projection*dy))


def segment_distance(a, b, c, d):
    """Minimum Euclidean distance of closed 2D segments, including points."""
    ux, uy, vx, vy = b[0]-a[0], b[1]-a[1], d[0]-c[0], d[1]-c[1]
    denominator = ux*vy-uy*vx
    if denominator:
        wx, wy = c[0]-a[0], c[1]-a[1]
        t, u = (wx*vy-wy*vx)/denominator, (wx*uy-wy*ux)/denominator
        if 0 <= t <= 1 and 0 <= u <= 1:
            return 0.0
    return min(distance_to_segment(a,c,d),distance_to_segment(b,c,d),
               distance_to_segment(c,a,b),distance_to_segment(d,a,b))


def horizontal_footprint(item, point, yaw):
    """Conservative capsule enclosing the obstacle's projected geometry."""
    kind, values = item['kind'], item['values']
    if kind == 'pillar':
        half_length, radius = 0.0, values[0]
    elif kind == 'doorway':
        half_length, radius = values[0]/2, values[4]/2
    elif kind == 'beam':
        half_length, radius = values[0]/2, values[2]/2
    elif kind == 'ring':
        ring_radius, _, thickness, segments = values
        half_length = ring_radius + ring_radius*tan(pi/segments)
        radius = thickness
    else:
        # Circular bounding footprint remains the conservative general fallback.
        half_length, radius = 0.0, item['radius']
    direction = (-sin(yaw), cos(yaw))
    a = (point[0]-half_length*direction[0], point[1]-half_length*direction[1])
    b = (point[0]+half_length*direction[0], point[1]+half_length*direction[1])
    return a, b, radius


def footprint_clearance(first, second):
    return segment_distance(first[0],first[1],second[0],second[1])-first[2]-second[2]


def pose(center, yaw, roll=0.0):
    cy, sy, cr, sr = cos(yaw), sin(yaw), cos(roll), sin(roll)
    return [[cy, -sy*cr, sy*sr, center[0]], [sy, cy*cr, -cy*sr, center[1]],
            [0.0, sr, cr, center[2]], [0.0, 0.0, 0.0, 1.0]]


def local_point(center, yaw, offset):
    x, y, z = offset
    return [center[0]+cos(yaw)*x-sin(yaw)*y, center[1]+sin(yaw)*x+cos(yaw)*y, z]


def make_object(kind, rng, settings, *, upper_opening=False):
    o=settings['obstacles']
    if kind == 'pillar':
        radius=rng.uniform(*o['pillar_radius_m']); height=rng.uniform(*o['pillar_height_m'])
        return {'kind':kind,'radius':radius,'values':[radius,height]}
    if kind == 'block':
        x=rng.uniform(*o['block_width_m']); y=rng.uniform(*o['block_width_m']); height=rng.uniform(*o['block_height_m'])
        return {'kind':kind,'radius':hypot(x,y)/2,'values':[x,y,height]}
    if kind == 'doorway':
        width=rng.uniform(*o['doorway_width_m']); opening=rng.uniform(*o['doorway_opening_width_m'])
        height=rng.uniform(*o['doorway_height_m'])
        thickness=o['doorway_thickness_m']
        divider=o.get('doorway_divider_height_m',thickness)
        opening_min, opening_max = o['doorway_opening_height_m']
        if upper_opening:
            opening_max=min(opening_max,(height-divider-thickness)/2)
        if divider <= 0 or opening_max < opening_min:
            raise ValueError('双门洞横梁和通孔不能放入墙体高度。')
        opening_height=rng.uniform(opening_min,opening_max)
        if opening >= width or opening_height >= height:
            raise ValueError('门洞必须小于墙体。')
        return {'kind':kind,'radius':hypot(width,thickness)/2,'values':[width,opening,opening_height,height,thickness],
                'upper_opening':upper_opening,'divider_height_m':divider}
    if kind == 'beam':
        width=rng.uniform(*o['beam_width_m']); height=rng.uniform(*o['beam_height_m']); thickness=o['beam_thickness_m']
        return {'kind':kind,'radius':hypot(width,thickness)/2,'values':[width,height,thickness]}
    if kind == 'ring':
        radius=rng.uniform(*o['ring_radius_m']); bottom=rng.uniform(*o['ring_lower_height_m']); thickness=o['ring_thickness_m']
        return {'kind':kind,'radius':radius+thickness,'values':[radius,bottom,thickness,o['ring_segments']]}
    raise ValueError(f'未知障碍类型 {kind}')


def append_object(geometry, item, center, yaw):
    def add(kind, dims, local, roll=0.0):
        geometry.append({'kind':kind,'dimensions':list(dims),'pose':pose(local_point(center,yaw,local),yaw,roll)})
    kind, values=item['kind'],item['values']
    if kind=='pillar':
        radius,height=values; add('cylinder',[radius,height],[0,0,height/2])
    elif kind=='block':
        x,y,height=values; add('box',[x,y,height],[0,0,height/2])
    elif kind=='doorway':
        width,opening,opening_height,height,thickness=values
        openings=[(0.0,opening_height,opening)]
        if item.get('upper_opening'):
            upper_bottom=opening_height+item.get('divider_height_m',thickness)
            upper_top=upper_bottom+opening_height
            if upper_top+thickness>height:
                raise ValueError('墙体高度不足以容纳两个门洞及横梁。')
            openings.append((upper_bottom,upper_top,opening))
        level=0.0
        for bottom,top,opening_width in openings:
            if bottom>level:
                add('box',[thickness,width,bottom-level],[0,0,(bottom+level)/2])
            side=(width-opening_width)/2
            for sign in (-1,1):
                add('box',[thickness,side,top-bottom],
                    [0,sign*(opening_width/2+side/2),(top+bottom)/2])
            level=top
        if height>level:
            add('box',[thickness,width,height-level],[0,0,(height+level)/2])
    elif kind=='beam':
        width,height,thickness=values
        for sign in (-1,1):
            add('box',[thickness,thickness,height],[0,sign*(width-thickness)/2,height/2])
        add('box',[thickness,width,thickness],[0,0,height+thickness/2])
    elif kind=='ring':
        radius,bottom,thickness,segments=values
        height=bottom+radius
        segment_length=2*radius*tan(pi/segments)
        for index in range(segments):
            angle=2*pi*index/segments
            add('box',[thickness,segment_length,thickness],[0,radius*cos(angle),height+radius*sin(angle)],angle+pi/2)
        add('box',[thickness,thickness,bottom],[0,0,bottom/2])


def build_map(settings, *, split, map_index):
    """Construct a mixed-obstacle map with linearly interpolated group counts."""
    from math import floor
    if split not in ('train', 'test') or not 0 <= map_index < settings['map_count']:
        raise ValueError('地图集合或编号无效。')
    size = settings['size_m']
    if len(size) != 3 or size[0] != size[1] or any(v <= 0 for v in size):
        raise ValueError('地图必须是正尺寸的方形场景。')
    fraction = map_index / (settings['map_count'] - 1)
    low, high = settings['low_density'], settings['high_density']
    if set(low) != set(high):
        raise ValueError('密度端点的障碍类型必须一致。')
    raw = {kind: low[kind] + fraction * (high[kind] - low[kind]) for kind in low}
    counts = {kind: floor(value) for kind, value in raw.items()}
    remaining = floor(sum(raw.values()) + 0.5) - sum(counts.values())
    for kind in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[:remaining]:
        counts[kind] += 1
    seed = f"{settings['seed']}:{split}:{map_index}"
    rng = random.Random(seed)
    upper_rng = random.Random(f'{seed}:upper-doorway')
    upper_probability = settings['obstacles'].get('doorway_upper_opening_probability', 0.0)
    if not 0.0 <= upper_probability <= 1.0:
        raise ValueError('上层门洞概率必须在 0 到 1 之间。')
    halfx, halfy = size[0]/2, size[1]/2
    margin = settings['boundary_margin_m']
    corridor_width, clearance = settings['corridor_width_m'], settings['obstacle_clearance_m']
    reserve_corridors = settings.get('reserve_corridors', True)
    enforce_spacing = settings.get('enforce_obstacle_spacing', True)
    placement = settings.get('placement_strategy', 'clustered')
    if type(reserve_corridors) is not bool or type(enforce_spacing) is not bool:
        raise ValueError('通道和间距开关须为布尔值。')
    if placement not in ('clustered', 'stratified'):
        raise ValueError('未知障碍位置采样策略。')
    if not (0 <= clearance and 0 < corridor_width and 0 < margin < min(halfx, halfy)
            and 0 <= settings['cluster_probability'] <= 1 and settings['cluster_sigma_m'] > 0):
        raise ValueError('地图间距、通道或聚簇配置无效。')
    corridors = []
    if reserve_corridors:
        for sign in (-1, 1):
            corridors.append([[(halfx-margin)*x, sign*size[1]*settings['corridor_center_fraction'] +
                               rng.uniform(-size[1]*settings['corridor_jitter_fraction'],
                                           size[1]*settings['corridor_jitter_fraction'])]
                              for x in settings['corridor_longitudinal_fractions']])
    clusters = [(rng.uniform(-halfx+margin, halfx-margin), rng.uniform(-halfy+margin, halfy-margin))
                for _ in range(settings['cluster_count'])]
    if not clusters:
        raise ValueError('至少需要一个障碍聚簇中心。')
    specifications = []
    for kind, count in counts.items():
        for _ in range(count):
            upper = kind == 'doorway' and upper_rng.random() < upper_probability
            specifications.append(make_object(kind, rng, settings, upper_opening=upper))
    specifications.sort(key=lambda item: item['radius'], reverse=True)
    cells_per_side = ceil(sqrt(len(specifications)))
    cells = [(x,y) for x in range(cells_per_side) for y in range(cells_per_side)]
    rng.shuffle(cells)
    ground = settings['ground_thickness_m']
    geometry = [{'kind':'box', 'dimensions':[size[0],size[1],ground], 'pose':pose([0,0,-ground/2],0)}]
    objects = []
    footprints = []
    spatial_index = None
    maximum_radius = 0.0
    for object_index, spec in enumerate(specifications):
        yaw = rng.uniform(-pi, pi)
        local = horizontal_footprint(spec, (0,0), yaw)
        radius = max(hypot(*local[0]), hypot(*local[1])) + local[2]
        for _ in range(settings['max_attempts_per_object']):
            if placement == 'stratified':
                cell_x, cell_y = cells[object_index]
                extent_x, extent_y = halfx-margin-radius, halfy-margin-radius
                point = [-extent_x + (cell_x+rng.random())*2*extent_x/cells_per_side,
                         -extent_y + (cell_y+rng.random())*2*extent_y/cells_per_side]
            elif rng.random() < settings['cluster_probability']:
                center = rng.choice(clusters)
                point = [rng.gauss(center[0], settings['cluster_sigma_m']), rng.gauss(center[1], settings['cluster_sigma_m'])]
            else:
                point = [rng.uniform(-halfx+margin+radius, halfx-margin-radius),
                         rng.uniform(-halfy+margin+radius, halfy-margin-radius)]
            if not (-halfx+margin+radius <= point[0] <= halfx-margin-radius and
                    -halfy+margin+radius <= point[1] <= halfy-margin-radius):
                continue
            footprint = horizontal_footprint(spec, point, yaw)
            nearby = () if not enforce_spacing or spatial_index is None else spatial_index.query_ball_point(point, radius+maximum_radius+clearance)
            if enforce_spacing and any(footprint_clearance(footprint, footprints[i]) < clearance for i in nearby):
                continue
            if any(footprint_clearance(footprint,(a,b,0)) < corridor_width/2
                   for corridor in corridors for a,b in zip(corridor,corridor[1:])):
                continue
            break
        else:
            raise RuntimeError(f'地图 {map_index} 无法在配置的间距和通道下放置全部障碍。')
        first = len(geometry)
        append_object(geometry, spec, point, yaw)
        entry={'kind':spec['kind'], 'center':point, 'radius':radius, 'yaw':yaw,
               'geometry_start':first, 'geometry_count':len(geometry)-first, 'parameters':spec['values']}
        if spec.get('upper_opening'):
            entry['upper_opening']=True
            entry['divider_height_m']=spec['divider_height_m']
        objects.append(entry)
        footprints.append(footprint)
        maximum_radius = max(maximum_radius, radius)
        if enforce_spacing:
            spatial_index = cKDTree([item['center'] for item in objects])
    minimum_gap = min((footprint_clearance(a,b) for i,a in enumerate(footprints)
                       for b in footprints[i+1:]), default=None)
    camera_line = corridors[0] if corridors else [[-halfx+margin,0], [halfx-margin,0]]
    camera_xy = [camera_line[0][0]+settings['camera']['nearby_position_m'],
                 camera_line[0][1]+(camera_line[1][1]-camera_line[0][1])*settings['camera']['nearby_position_m']/(camera_line[1][0]-camera_line[0][0])]
    camera_heading = atan2(camera_line[1][1]-camera_line[0][1], camera_line[1][0]-camera_line[0][0])
    return {'schema':'collision_scene_v1', 'lower_m':[-halfx,-halfy,0], 'upper_m':[halfx,halfy,size[2]],
            'enforce_bounds':False, 'geometry':geometry,
            'generation':{'split':split,'map_index':map_index,'density_fraction':fraction,'counts':counts,'seed':seed,'placement_strategy':placement},
            'preview':{'density':f'map-{map_index:02d}','seed':seed,'objects':objects,'corridors':corridors,
                       'corridor_width_m':corridor_width,'required_envelope_clearance_m':clearance,
                       'reserve_corridors':reserve_corridors,'enforce_obstacle_spacing':enforce_spacing,
                       'minimum_envelope_clearance_m':minimum_gap,'footprint_model':'conservative_horizontal_capsules_v1',
                       'camera_position_m':[camera_xy[0],camera_xy[1],settings['camera']['height_m']],
                       'camera_yaw_rad':camera_heading}}
