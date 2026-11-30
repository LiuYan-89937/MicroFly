"""Fixed-altitude frontends using the existing OMPL and grid planners.

Spatial requests retain the archived frontend unchanged. Horizontal requests
search the bracketing grid cross-section and verify segments against full 3D
geometry; neither optimized trajectories nor labels are projected afterward.
"""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.graph import MCP_Geometric
from dense_preview import shortcut_path
from trajectory_methods import grid_route as spatial_grid_route, rrt_route as spatial_rrt_route


def horizontal_layer(grid, altitude):
    """Conservative bracketing voxel layers; segments still use exact 3D geometry."""
    z = (altitude-grid.origin[2])/grid.step
    lower, upper = int(np.floor(z)), int(np.ceil(z))
    if lower < 0 or upper >= grid.free.shape[0]:
        raise ValueError('Requested altitude is outside the planning grid')
    return grid.free[lower] & grid.free[upper]


def grid_route(grid, start, goal, query, clearance_weighted=False, altitude=None, *,
               side_gate=None, side=0, forward_direction=None):
    if altitude is None:
        if side_gate is not None:
            raise ValueError('A side-constrained grid route requires a fixed altitude.')
        return spatial_grid_route(grid,start,goal,query,clearance_weighted)
    free = horizontal_layer(grid, altitude)
    if side_gate is not None:
        nodes = np.argwhere(free)
        world = grid.origin[:2] + nodes[:, ::-1] * grid.step
        points = np.column_stack((world, np.full(len(nodes), altitude)))
        excluded = nodes[~side_gate.allowed_nodes(points, grid.step, side)]
        free[excluded[:, 0], excluded[:, 1]] = False

    def segment_free(a, b):
        return query.segment_free(a, b) and (side_gate is None or side_gate.allows_segment(a, b, side))

    dimension = free.ndim
    costs = np.ones(free.shape)
    if clearance_weighted:
        # 用已有机体净空尺度加权，避免最短路线紧贴障碍；没有另设距离权重常数。
        distance = distance_transform_edt(free, sampling=grid.step)
        costs += query.clearance / np.maximum(distance, grid.step)
    costs[~free] = np.inf
    nodes = np.argwhere(free)
    if not len(nodes):
        return None
    positions = grid.origin[:2] + nodes[:, ::-1]*grid.step
    tree = cKDTree(positions)
    indices = []
    for endpoint in (start, goal):
        nearby = tree.query_ball_point(np.asarray(endpoint)[:2], query.connection_range_m)
        nearby.sort(key=lambda i: np.linalg.norm(positions[i]-np.asarray(endpoint)[:2]))
        connected = next((i for i in nearby if segment_free(
            endpoint, np.r_[positions[i],altitude])), None)
        if connected is None:
            return None
        indices.append(tuple(nodes[connected]))
    offsets = None
    if forward_direction is not None:
        # Grid indices are (row=y, column=x). Include lateral motion on the section.
        offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if (dx or dy) and dx * forward_direction[0] + dy * forward_direction[1] >= 0]
    planner = MCP_Geometric(costs, offsets=offsets, fully_connected=True, sampling=(grid.step,) * dimension)
    distances, _ = planner.find_costs([indices[0]], [indices[1]])
    if not np.isfinite(distances[indices[1]]):
        return None
    traced = np.asarray(planner.traceback(tuple(indices[1])))
    raw = np.column_stack((grid.origin[:2] + traced[:, ::-1]*grid.step,
                           np.full(len(traced), altitude)))
    path = shortcut_path(np.vstack((start,raw,goal)), SimpleNamespace(segment_free=segment_free))
    if side_gate is not None and not all(segment_free(a, b) for a, b in zip(path[:-1], path[1:])):
        return None
    return path


def rrt_route(grid, start, goal, query, timeout, altitude=None):
    """OMPL 负责随机树；整条输出路线再次做实体 SDF 线段检查。"""
    if altitude is None:
        return spatial_rrt_route(grid,start,goal,query,timeout)
    from ompl import base as ob, geometric as og

    free = horizontal_layer(grid, altitude)
    dimension = free.ndim
    def world(state):
        return np.array([state[0],state[1],altitude])
    space = ob.RealVectorStateSpace(dimension)
    bounds = ob.RealVectorBounds(dimension)
    lower = grid.origin
    upper = grid.origin + (np.array(grid.free.shape[::-1]) - 1) * grid.step
    for axis in range(dimension):
        bounds.setLow(axis, float(lower[axis]))
        bounds.setHigh(axis, float(upper[axis]))
    space.setBounds(bounds)
    setup = og.SimpleSetup(space)

    def valid(state):
        point = world(state)
        return query.segment_free(point, point)

    setup.setStateValidityChecker(valid)
    setup.getSpaceInformation().setStateValidityCheckingResolution(query.check_step / space.getMaximumExtent())
    a, b = space.allocState(), space.allocState()
    for axis in range(dimension):
        a[axis], b[axis] = float(start[axis]), float(goal[axis])
    setup.setStartAndGoalStates(a, b)
    planner = og.RRTConnect(setup.getSpaceInformation())
    setup.setPlanner(planner)
    setup.solve(timeout)
    if not setup.haveExactSolutionPath():
        return None
    path = setup.getSolutionPath()
    points = np.array([world(path.getState(i)) for i in range(path.getStateCount())])
    if not all(query.segment_free(a, b) for a, b in zip(points[:-1], points[1:])):
        return None
    return shortcut_path(points, query)
