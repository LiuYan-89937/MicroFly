"""Plan one real-map route with the archived GCOPTER/MINCO interface."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from functools import partial
import json
import math
import time
import tomllib

import numpy as np
import torch
from scipy.ndimage import generate_binary_structure, label
from scipy.spatial import cKDTree
from ompl import util as ou
from microfly.artifacts import atomic_write, save_json
from microfly.collection.primitives import Primitive
from dense_preview import GeometryQuery, Grid, build_grid
from dynamic_trajectory import DynamicPlanner
from trajectory_methods import CorridorBuilder
from expert_posttraining.frontends import grid_route, rrt_route
from expert_posttraining.side_gate import SideGate
from expert_posttraining.clearance import center_clearance, planning_region


def finite_route(value):
    """Only finite trajectory data can be admitted to collection."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_route(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_route(item) for item in value)
    return True


class SceneCorridorBuilder(CorridorBuilder):
    """Use the scene bounds shared with the OMPL state space."""
    def __init__(self, grid, native, config, lower, upper):
        super().__init__(grid, native, config)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)


class CorridorGeometryQuery(GeometryQuery):
    """Require frontend seeds to be free in both SDF and corridor geometry."""

    def __init__(self, geometry, clearance, check_step, corridor):
        super().__init__(geometry, clearance, check_step)
        self.seed_points = cKDTree(corridor.points)
        self.seed_epsilon = float(corridor.config['epsilon'])
        self.connection_range_m = float(corridor.config['range_m'])
        self.region_lower = corridor.lower
        self.region_upper = corridor.upper
        self.lower = self.lower.reshape(-1, 3)
        self.upper = self.upper.reshape(-1, 3)

    def distance(self, points):
        """The bounded scene remains a valid SDF when it contains no obstacles."""
        points = np.asarray(points)
        boundary = np.minimum(points-self.region_lower, self.region_upper-points).min(-1)
        return np.minimum.reduce([boundary, *(item.distance(points) for item in self.geometry)])

    def segment_free(self, start, end):
        # The frontend and FIRI must accept exactly the same bounded domain.
        endpoints = np.asarray([start, end], dtype=float)
        if np.any(endpoints < self.region_lower) or np.any(endpoints > self.region_upper):
            return False
        if not super().segment_free(start, end):
            return False
        # Occupied voxel centers are the obstacle cloud used by FIRI. An
        # analytic-SDF shortcut can cross that inflated cloud even though it
        # clears the physical obstacle; such a seed cannot be separated from
        # the cloud by a corridor plane.
        start, end = np.asarray(start), np.asarray(end)
        delta = end-start
        length_squared = float(delta@delta)
        candidates = self.seed_points.query_ball_point(
            (start+end)/2, math.sqrt(length_squared)/2+self.seed_epsilon)
        if not candidates:
            return True
        points = self.seed_points.data[candidates]
        fractions = (np.clip((points-start)@delta/length_squared, 0., 1.)
                     if length_squared > 0 else np.zeros(len(points)))
        distances = np.linalg.norm(points-start-fractions[:, None]*delta, axis=1)
        return bool(np.all(distances > self.seed_epsilon))


def scene_grid(geometry, lower, upper, clearance, planning, scene_path, base_config, cache_path):
    """Reuse one immutable occupancy grid per scene while keeping route processes isolated."""
    def metadata(path):
        stat=path.stat()
        return {'size_bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
    identity={'scene':metadata(scene_path),'planning_configuration':metadata(base_config),
              'clearance_m':clearance,'planning':planning}
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path,allow_pickle=False) as archive:
            if json.loads(str(archive['identity']))!=identity:
                raise ValueError('场景规划缓存身份不一致。')
            return Grid(archive['origin'],float(archive['step']),archive['free'],archive['components'])
    grid=build_grid(geometry,upper-lower,clearance,planning,lower=lower)
    if cache_path is not None:
        def write(stream):
            np.savez(stream,identity=json.dumps(identity,sort_keys=True),origin=grid.origin,
                     step=grid.step,free=grid.free,components=grid.components)
        atomic_write(cache_path,write)
    return grid


def restrict_planning_region(grid, lower, upper, diagonal_neighbors):
    """Restrict free space to the configured 3D region and relabel components."""
    if np.any(lower >= upper):
        raise ValueError('路线规划范围为空。')
    coords = [grid.origin[i] + np.arange(grid.free.shape[2-i]) * grid.step for i in range(3)]
    allowed = [(coords[i] >= lower[i]) & (coords[i] <= upper[i]) for i in range(3)]
    free = grid.free & allowed[2][:, None, None] & allowed[1][None, :, None] & allowed[0][None, None, :]
    connectivity = generate_binary_structure(3, 3 if diagonal_neighbors else 1)
    components, _ = label(free, structure=connectivity)
    return Grid(grid.origin, grid.step, free, components)


def trajectory_inside_region(coefficients, lower, upper):
    """Check quintic extrema over every complete normalized-time piece."""
    for piece in coefficients:
        coefficients_xyz = np.asarray(piece, dtype=float)
        for axis in range(3):
            polynomial = coefficients_xyz[:, axis]
            roots = np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(polynomial))
            times = [0.0, 1.0] + [float(root.real) for root in roots
                                    if abs(root.imag) < 1e-9 and 0.0 < root.real < 1.0]
            values = np.polynomial.polynomial.polyval(times, polynomial)
            if np.min(values) < lower[axis] or np.max(values) > upper[axis]:
                return False
    return True


def sample_endpoints(points, components, starts, goals, objects, geometry_upper, settings, rng):
    """Sample connected endpoints, optionally aimed through an obstacle group."""
    focused=settings.get('endpoint_strategy', 'free_space') == 'obstacle_focused'
    if settings.get('endpoint_strategy', 'free_space') not in ('free_space','obstacle_focused'):
        raise ValueError('未知路线起终点采样方式。')
    if focused and not objects:
        raise ValueError('障碍区域采样需要场景障碍。')
    obstacle=objects[int(rng.integers(len(objects)))] if focused else None
    for _ in range(settings['max_endpoint_attempts']):
        ia,ib=rng.choice(starts),rng.choice(goals)
        start,goal=points[ia],points[ib]
        distance=float(np.linalg.norm(goal-start))
        if components[ia]!=components[ib] or not settings['endpoint_distance_range_m'][0]<=distance<=settings['endpoint_distance_range_m'][1]:
            continue
        if not focused:
            return start,goal,distance,None
        delta=goal[:2]-start[:2]; length2=float(delta@delta)
        if length2==0:
            continue
        center=np.asarray(obstacle['center'],dtype=float)
        fraction=float((center-start[:2])@delta/length2)
        if not 0.0<fraction<1.0:
            continue
        closest=start[:2]+fraction*delta
        if np.linalg.norm(center-closest)>obstacle['radius']:
            continue
        geometry_start=obstacle['geometry_start']
        top=np.max(geometry_upper[geometry_start:geometry_start+obstacle['geometry_count'],2])
        height=float(start[2]+fraction*(goal[2]-start[2]))
        if height>top:
            continue
        focus={'kind':obstacle['kind'],'center':obstacle['center'],
               'direct_line_height_m':height}
        return start,goal,distance,focus
    raise RuntimeError('指定次数内无法抽到满足路线构造条件的起终点。')


def prepare_scene(config_path, scene_path):
    """Immutable scene setup and reusable native planner for one bounded pool."""
    config_path, scene_path = map(Path, (config_path, scene_path))
    config = tomllib.loads(config_path.read_text())
    settings=config['route_planning']
    archive=(config_path.parent/settings['archive']).resolve(strict=True)
    gcopter=(config_path.parent/settings['gcopter_source']).resolve(strict=True)
    base_config=archive/'configs/previews/dense_obstacles.toml'
    base=tomllib.loads(base_config.read_text())
    comparison=tomllib.loads((archive/'configs/previews/trajectory_comparison.toml').read_text())
    experiment=tomllib.loads((archive/'configs/high_speed_navigation.toml').read_text())
    vehicle=json.loads((config_path.parent/config['vehicle']).resolve().read_text())
    base['trajectory']['upstream_config']=str(gcopter/'gcopter/config/global_planning.yaml')
    planner=DynamicPlanner(base['trajectory'],experiment,vehicle,(config_path.parent/config['world_template']).resolve())
    clearance=center_clearance(vehicle, experiment)
    scene=json.loads(scene_path.read_text())
    geometry=[Primitive(f'geometry_{i}',item['kind'],tuple(item['dimensions']),np.asarray(item['pose']))
              for i,item in enumerate(scene['geometry'])]
    lower,upper=np.asarray(scene['lower_m']),np.asarray(scene['upper_m'])
    cache_path=scene_path.resolve().parent/'planning-cache.npz' if settings.get('reuse_scene_grid',False) else None
    grid=scene_grid(geometry,lower,upper,clearance,base['planning'],scene_path,base_config,cache_path)
    route_margin=settings.get('route_boundary_margin_m',0.0)
    region_lower,region_upper=planning_region(scene,settings)
    restricted=route_margin>0 or 'route_max_height_m' in settings
    if restricted:
        grid=restrict_planning_region(grid,region_lower,region_upper,base['planning']['diagonal_neighbors'])
    corridor_builder = SceneCorridorBuilder(grid, planner.native, comparison['firi'], region_lower, region_upper)
    query = CorridorGeometryQuery(geometry, clearance, base['planning']['segment_check_step_m'], corridor_builder)
    indices=np.argwhere(grid.free);points=grid.world(indices);groups=grid.components[tuple(indices.T)]
    if 'start_height_range_m' in settings:
        start_low,start_high=settings['start_height_range_m']
        goal_low,goal_high=settings['goal_height_range_m']
    else:
        start_low,start_high=np.asarray(settings['endpoint_height_fraction'])*(upper[2]-lower[2])+lower[2]
        goal_low,goal_high=start_low,start_high
    endpoint_margin=settings.get('endpoint_boundary_margin_m',0.0)
    if endpoint_margin < route_margin or np.any(lower[:2]+endpoint_margin>=upper[:2]-endpoint_margin):
        raise ValueError('起终点边界距离不适合路线边界或当前地图。')
    interior=((points[:,:2]>=lower[:2]+endpoint_margin)&(points[:,:2]<=upper[:2]-endpoint_margin)).all(axis=1)
    starts=np.flatnonzero(interior&(points[:,2]>=start_low)&(points[:,2]<=start_high))
    goals=np.flatnonzero(interior&(points[:,2]>=goal_low)&(points[:,2]<=goal_high))
    if not len(starts) or not len(goals):raise ValueError('指定高度内没有可选自由空间。')
    return (config, settings, planner, clearance, scene, grid, corridor_builder, query, region_lower, region_upper, restricted, points, groups, starts, goals)


def solve_route(planning_context, map_index, band_index, route_index, boundary, frontend, native_seed,
                side_gate=None, side=0):
    (config, settings, planner, clearance, scene, grid, corridor_builder, query, region_lower,
     region_upper, restricted, points, groups, starts, goals) = planning_context
    seed=np.random.SeedSequence([config['maps']['seed'],map_index,band_index,route_index])
    rng=np.random.default_rng(seed)
    if native_seed is None:
        native_seed = int(rng.integers(1,2**31-1))
        ou.RNG.setSeed(native_seed)
    ou.setLogLevel(ou.LOG_ERROR)
    torch.set_num_threads(config['rendering']['cpu_threads_per_worker'])
    result={'status':'error','map_index':map_index,'band_index':band_index,'route_index':route_index,
            'planner':'GCOPTER/MINCO_S3NU','native_rng_stream_seed':native_seed,'seed':[config['maps']['seed'],map_index,band_index,route_index]}
    started=time.perf_counter()
    def reject(reason, **details):
        return dict(status=reason, elapsed_s=time.perf_counter()-started, **details)
    band=config['quota']['speed_bands_mps'][band_index]
    if boundary is None:
        start,goal,distance,focus=sample_endpoints(points,groups,starts,goals,
            scene.get('preview',{}).get('objects',[]),query.upper,settings,rng)
        speed=float(rng.uniform(*band))
    else:
        initial, terminal = (np.asarray(boundary[name], dtype=float)
                             for name in ('initial_pva', 'terminal_pva'))
        if any(value.shape != (3, 3) or not np.isfinite(value).all() for value in (initial, terminal)):
            raise ValueError('Explicit boundary states must be finite world-frame [axis,PVA] matrices.')
        start, goal = initial[:, 0], terminal[:, 0]
        speed = float(boundary['desired_speed_mps'])
        if not math.isfinite(speed) or not band[0] <= speed <= band[1]:
            raise ValueError('Explicit desired speed differs from the source speed band.')
        endpoints = np.stack((start, goal))
        if np.any(endpoints < region_lower) or np.any(endpoints > region_upper):
            return reject('boundary_outside_planning_region')
        endpoint_clearance = float(np.min(query.distance(endpoints)))
        if endpoint_clearance < clearance:
            return reject('boundary_clearance_violation', center_clearance_m=endpoint_clearance,
                          required_center_clearance_m=clearance)
        distance, focus = float(np.linalg.norm(goal-start)), None
    result.update(start=start.tolist(),goal=goal.tolist(),speed_band=band,desired_speed_mps=speed,
                  direct_distance_m=distance,endpoint_focus=focus)
    motion = settings.get('motion_space', 'spatial')
    if motion not in ('spatial', 'horizontal'):
        raise ValueError('Unknown expert motion space')
    altitude = float(start[2]) if motion == 'horizontal' else None
    if altitude is not None:
        tolerance = config['quality']['boundary_position_tolerance_m']
        if abs(start[2]-goal[2]) > tolerance:
            return reject('horizontal_endpoint_height_mismatch')
        if boundary is not None:
            limits = np.array([config['quality']['boundary_velocity_tolerance_mps'],
                               config['quality']['boundary_acceleration_tolerance_mps2']])
            if np.any(np.abs(initial[2,1:]) > limits) or np.any(np.abs(terminal[2,1:]) > limits):
                return reject('horizontal_boundary_has_vertical_motion')
            # Canonicalize solver roundoff within the existing boundary tolerances.
            initial[2] = terminal[2] = [altitude, 0., 0.]
        goal = goal.copy();goal[2] = altitude
    result['motion_space'] = motion
    frontend = frontend or settings.get('frontend', 'rrt')
    gate = SideGate(**side_gate) if side_gate is not None else None
    if frontend == 'rrt':
        path=rrt_route(grid,start,goal,query,settings['rrt_timeout_s'],altitude=altitude)
    elif frontend in ('grid_shortest', 'grid_clearance', 'grid_forward_clearance'):
        # Reuse the existing deterministic shortest-path frontend. Exact PVA
        # endpoints stay in the corridor even when they lie between grid nodes.
        forward = None
        if frontend == 'grid_forward_clearance':
            if altitude is None or not boundary or 'direction_world' not in boundary:
                raise ValueError('Forward grid search requires a horizontal task with a fixed axis.')
            forward = boundary['direction_world']
        path = grid_route(grid, start, goal, query, clearance_weighted=frontend != 'grid_shortest',
                          altitude=altitude, side_gate=gate, side=side, forward_direction=forward)
        if path is not None:
            path = np.vstack((start, path, goal))
    else:
        raise ValueError('Unknown expert route frontend.')
    if path is not None and len(path) > 1:
        path = path[np.r_[True, np.any(path[1:] != path[:-1], axis=1)]]
    if (path is None or len(path) < 2
            or (frontend != 'rrt' and not all(query.segment_free(a, b) for a, b in zip(path[:-1], path[1:])))):
        result['status']='no_valid_geometric_route'
    else:
        route={'start':start.tolist(),'goal':goal.tolist(),'waypoints':path.tolist()}
        corridors=corridor_builder.build(path)
        if boundary is None:
            initial=np.zeros((3,3));terminal=np.zeros((3,3));initial[:,0]=start;terminal[:,0]=goal
            initial[:,1]=(path[1]-path[0])/np.linalg.norm(path[1]-path[0])*speed
            terminal[:,1]=(path[-1]-path[-2])/np.linalg.norm(path[-1]-path[-2])*speed
            planner.bounds[0]=band[1]
            optimizer_speed=speed
        else:
            # A perturbed start can already exceed cruise speed; preserve that
            # boundary while enforcing the same configured vehicle speed limit.
            optimizer_speed=max(speed,float(np.linalg.norm(initial[:,1])),float(np.linalg.norm(terminal[:,1])))
            planner.bounds[0]=float(boundary['speed_limit_mps'])
            if not 0 < optimizer_speed <= planner.bounds[0] or not math.isfinite(planner.bounds[0]):
                return reject('boundary_speed_violation', optimizer_speed_mps=optimizer_speed)
        optimizer_bounds=planner.bounds.copy();optimizer_bounds[0]=optimizer_speed
        upstream=planner.upstream
        optimize = planner.native.optimize_horizontal if altitude is not None else planner.native.optimize_boundary
        raw=optimize(initial,terminal,corridors,optimizer_bounds,np.asarray(upstream['ChiVec']),
                     planner.physical,upstream['WeightT'],upstream['SmoothingEps'],upstream['IntegralIntervs'],upstream['RelCostTol'])
        if altitude is not None and raw['status'] == 'optimized':
            coefficients = np.asarray(raw['coefficients'])
            if (np.max(np.abs(coefficients[:,0,2]-altitude)) > tolerance or
                    np.max(np.sum(np.abs(coefficients[:,1:,2]),axis=1)) > tolerance):
                return reject('horizontal_polynomial_constraint_violation')
        evaluation=planner.evaluate(raw,route,query,started,allow_time_stretch=False)
        if (evaluation['status']=='accepted' and restricted and
                not trajectory_inside_region(evaluation['coefficients'],region_lower,region_upper)):
            evaluation['status']='outside_route_region'
        if evaluation['status']=='accepted' and gate is not None and gate.crossing_side(evaluation['coefficients']) != side:
            evaluation['status'] = 'optimized_route_changed_side'
        result.update(status=evaluation['status'],coefficients=evaluation.get('coefficients'),
                      durations_s=evaluation.get('durations_s'),duration_s=evaluation.get('duration_s'),
                      clearance_m=evaluation.get('surface_clearance_lower_bound_m'),
                      dynamic_utilization=evaluation.get('continuous_constraint_utilization'),
                      representation='piecewise_quintic_v1',time_coordinate='per_piece_normalized',
                      initial_pva=initial.tolist(),terminal_pva=terminal.tolist(),waypoints=path.tolist())
    result['elapsed_s']=time.perf_counter()-started
    if result['status'] != 'accepted':
        return reject(result['status'])
    if not finite_route(result):
        return reject('nonfinite_expert_result')
    return result


def solve_passage(context, map_index, band_index, route_index, boundary, seed, section, proposal):
    """Join two independently optimized, fixed-height MINCO legs at a shared physical P/V/A."""
    started = time.perf_counter()
    config, _, planner, _, _, _, _, query, *_ = context
    speed = boundary['desired_speed_mps'] * proposal['speed_fraction']
    tangent = proposal.get('direction_world', section.direction_world)
    via = np.column_stack((proposal['position_world_m'], np.asarray(tangent)*speed,
                           np.zeros(3)))
    def failure(status):
        return dict(status=status, elapsed_s=time.perf_counter()-started)

    parts = []
    boundaries = (dict(boundary, terminal_pva=via.tolist()), dict(boundary, initial_pva=via.tolist()))
    for name, leg in zip(('entry','exit'), boundaries, strict=True):
        route = solve_route(context, map_index, band_index, route_index, leg, 'grid_shortest', seed)
        if route['status'] != 'accepted':
            return failure(name + '_' + route['status'])
        parts.append(route)
    first, second = parts
    c = np.asarray(first['coefficients'][-1])
    t = first['durations_s'][-1]
    order = np.arange(len(c))
    at_end = np.column_stack((c.sum(axis=0), order@c/t, (order*(order-1))@c/t**2))
    c = np.asarray(second['coefficients'][0])
    t = second['durations_s'][0]
    at_start = np.column_stack((c[0], c[1]/t, 2*c[2]/t**2))
    tolerances = [config['quality'][f'boundary_{field}_tolerance_{unit}'] for field, unit in
                  (('position','m'),('velocity','mps'),('acceleration','mps2'))]
    if any(np.any(np.linalg.norm(error, axis=0) > tolerances)
           for error in (at_start-via, at_end-via, at_start-at_end)):
        return failure('passage_boundary_mismatch')
    coefficients = first['coefficients'] + second['coefficients']
    durations = first['durations_s'] + second['durations_s']
    crossing = section.first_forward_crossing(coefficients)
    if crossing is None or (proposal['side'] and crossing[2] != proposal['side']):
        return failure('wrong_first_passage')
    piece, fraction, _ = crossing
    join = len(first['durations_s'])
    # A root exactly on a polynomial boundary can belong to either adjacent piece.
    eps = np.sqrt(np.finfo(float).eps)
    if not ((piece == join-1 and 1-fraction <= eps) or (piece == join and fraction <= eps)):
        return failure('earlier_passage')
    evaluated = planner.evaluate(dict(status='optimized', objective=None, coefficients=coefficients,
                                      durations_s=durations), dict(start=first['start'], goal=second['goal']),
                                 query, started, allow_time_stretch=False)
    if evaluated['status'] != 'accepted':
        return failure(evaluated['status'])
    joined = dict(first, goal=second['goal'], terminal_pva=second['terminal_pva'], passage=proposal,
                  direct_distance_m=float(np.linalg.norm(np.subtract(second['goal'], first['start']))),
                  coefficients=coefficients, durations_s=durations, duration_s=float(sum(durations)),
                  elapsed_s=time.perf_counter()-started, waypoints=first['waypoints']+second['waypoints'][1:],
                  clearance_m=evaluated['surface_clearance_lower_bound_m'],
                  dynamic_utilization=evaluated['continuous_constraint_utilization'])
    return joined if finite_route(joined) else failure('nonfinite_expert_result')


def run(config_path, scene_path, output, map_index, band_index, route_index, boundary_path=None, frontend=None,
        native_seed=None, planning_context=None, side_gate=None, side=0, passage=None, write_result=save_json):
    context = planning_context if planning_context is not None else prepare_scene(config_path, scene_path)
    boundary = json.loads(Path(boundary_path).read_text()) if boundary_path is not None else None
    if passage is None:
        result = solve_route(context, map_index, band_index, route_index, boundary, frontend, native_seed,
                             side_gate, side)
    else:
        if boundary is None or side_gate is None or side not in (-1,0,1) or passage['side'] != side:
            raise ValueError('Passage proposals require explicit boundary states and a search section.')
        if native_seed is None:
            rng = np.random.default_rng([context[0]['maps']['seed'],map_index,band_index,route_index])
            native_seed = int(rng.integers(1,2**31-1))
            ou.RNG.setSeed(native_seed)
        result = solve_passage(context, map_index, band_index, route_index, boundary, native_seed,
                               SideGate(**side_gate), passage)
    if result['status'] != 'accepted':
        print(json.dumps(result), flush=True)
        return False
    write_result(Path(output), result)
    return True

def run_batch(manifest_path, *, sync_outputs=True):
    """Share imports across a bounded pool; retain per-route outputs and failures.

    OMPL's global RNG must be seeded before constructing its first RNG. A batch
    therefore has one deterministic native RNG stream, recorded in each route.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    seed = manifest['native_seed']
    ou.RNG.setSeed(seed)
    attempts = []
    contexts = {}
    persist = save_json if sync_outputs else partial(save_json, sync=False)
    with ThreadPoolExecutor(max_workers=1) as writer:
        writes = []
        def write_route(path, result):
            writes.append(writer.submit(persist, path, result))

        try:
            for job in manifest['jobs']:
                started = time.monotonic()
                with Path(job['log']).open('w') as log, redirect_stdout(log), redirect_stderr(log):
                    key = (job['arguments']['config_path'], job['arguments']['scene_path'])
                    if key not in contexts:
                        contexts[key] = prepare_scene(*key)
                    accepted = run(**job['arguments'], native_seed=seed, planning_context=contexts[key],
                                   write_result=write_route)
                attempts.append(dict(attempt=job['attempt'], frontend=job['arguments']['frontend'],
                                     requested_side=job['arguments'].get('side', 0),
                                     return_code=0 if accepted else 2,
                                     wall_s=time.monotonic()-started, log=job['log']))
        finally:
            # Finish every file before reporting success; a grouped run's durability barrier is the map receipt.
            for pending in writes:
                pending.result()
            persist(manifest['attempts_file'], attempts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, help='Bounded pool with one shared interpreter.')
    p.add_argument('--config');p.add_argument('--scene');p.add_argument('--output')
    p.add_argument('--map-index',type=int);p.add_argument('--band-index',type=int)
    p.add_argument('--route-index',type=int)
    p.add_argument('--boundary',type=Path,help='Explicit world PVA boundary request; preserve physical time.')
    p.add_argument('--frontend', choices=('rrt', 'grid_shortest', 'grid_clearance', 'grid_forward_clearance'))
    a=p.parse_args()
    if a.batch is not None:
        run_batch(a.batch)
        return 0
    if any(getattr(a, key) is None for key in ('config','scene','output','map_index','band_index','route_index')):
        p.error('A single route requires config, scene, output and all three indices.')
    return 0 if run(a.config,a.scene,a.output,a.map_index,a.band_index,a.route_index,a.boundary,a.frontend) else 2


if __name__=='__main__':
    raise SystemExit(main())
