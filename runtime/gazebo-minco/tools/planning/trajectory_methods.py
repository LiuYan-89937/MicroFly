"""比较规划前端和轨迹生成后端；所有候选交给同一独立验收器。"""

import math
import time
import tomllib
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.optimize import minimize
from skimage.graph import MCP_Geometric

from dense_preview import shortcut_path


def grid_route(grid, start, goal, query, clearance_weighted=False):
    costs = np.ones(grid.free.shape)
    if clearance_weighted:
        # 用已有机体净空尺度加权，避免最短路线紧贴障碍；没有另设距离权重常数。
        distance = distance_transform_edt(grid.free, sampling=grid.step)
        costs += query.clearance / np.maximum(distance, grid.step)
    costs[~grid.free] = np.inf
    indices = np.rint((np.asarray([start, goal]) - grid.origin) / grid.step).astype(int)[:, ::-1]
    planner = MCP_Geometric(costs, fully_connected=True, sampling=(grid.step,) * 3)
    planner.find_costs([tuple(indices[0])], [tuple(indices[1])])
    raw = grid.world(planner.traceback(tuple(indices[1])))
    return shortcut_path(raw, query)


def rrt_route(grid, start, goal, query, timeout):
    """OMPL 负责随机树；整条输出路线再次做实体 SDF 线段检查。"""
    from ompl import base as ob, geometric as og

    space = ob.RealVectorStateSpace(3)
    bounds = ob.RealVectorBounds(3)
    lower = grid.origin - grid.step / 2
    upper = lower + np.array(grid.free.shape[::-1]) * grid.step
    for axis in range(3):
        bounds.setLow(axis, float(lower[axis]))
        bounds.setHigh(axis, float(upper[axis]))
    space.setBounds(bounds)
    setup = og.SimpleSetup(space)

    def valid(state):
        xyz = np.floor((np.array([state[i] for i in range(3)]) - lower) / grid.step).astype(int)
        return bool((xyz >= 0).all() and (xyz < np.array(grid.free.shape[::-1])).all()
                    and grid.free[tuple(xyz[::-1])])

    setup.setStateValidityChecker(valid)
    setup.getSpaceInformation().setStateValidityCheckingResolution(query.check_step / space.getMaximumExtent())
    a, b = space.allocState(), space.allocState()
    for axis in range(3):
        a[axis], b[axis] = float(start[axis]), float(goal[axis])
    setup.setStartAndGoalStates(a, b)
    planner = og.RRTConnect(setup.getSpaceInformation())
    setup.setPlanner(planner)
    setup.solve(timeout)
    if not setup.haveExactSolutionPath():
        return None
    path = setup.getSolutionPath()
    points = np.array([[path.getState(i)[j] for j in range(3)] for i in range(path.getStateCount())])
    if not all(query.segment_free(a, b) for a, b in zip(points[:-1], points[1:])):
        return None
    return shortcut_path(points, query)


class CorridorBuilder:
    """从已知实体地图提取膨胀占据边界，调用官方 FIRI 扩张凸走廊。"""

    def __init__(self, grid, native, config):
        self.native, self.config = native, config
        surface = (~grid.free) & binary_dilation(grid.free)
        self.points = grid.world(np.argwhere(surface))
        self.lower = grid.origin
        self.upper = grid.origin + (np.array(grid.free.shape[::-1]) - 1) * grid.step

    def region(self, start, end, iterations):
        radius = self.config["range_m"]
        lower = np.maximum(np.minimum(start, end) - radius, self.lower)
        upper = np.minimum(np.maximum(start, end) + radius, self.upper)
        normals = np.r_[np.eye(3), -np.eye(3)]
        boundary = np.column_stack((normals, np.r_[-upper, lower]))
        selected = ((self.points >= lower).all(1) & (self.points <= upper).all(1))
        try:
            return self.native.inflate_region(boundary, self.points[selected], start, end,
                                              iterations, self.config["epsilon"])
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(
                f"Corridor seed {np.asarray(start).tolist()} -> {np.asarray(end).tolist()}: {error}"
            ) from error

    def build(self, path):
        pieces = []
        for a, b in zip(path[:-1], path[1:]):
            count = max(1, math.ceil(np.linalg.norm(b - a) / self.config["progress_m"]))
            line = np.linspace(a, b, count + 1)
            pieces.extend(zip(line[:-1], line[1:]))
        corridor = []
        for a, b in pieces:
            region = self.region(a, b, self.config["iterations"])
            if corridor and not self.native.regions_overlap(corridor[-1], region, self.config["overlap_tolerance_m"]):
                # 原 convexCover 的转角补充区域；用点种子建立相邻凸区域的交集。
                corridor.append(self.region(a, a, 1))
            corridor.append(region)
        selected, current = [corridor[0]], 0
        while current + 1 < len(corridor):
            target = len(corridor) - 1
            while target > current + 1 and not self.native.regions_overlap(corridor[current], corridor[target], self.config["overlap_tolerance_m"]):
                target -= 1
            selected.append(corridor[target])
            current = target
        return selected


def minimum_snap(planner, route, query, config):
    """官方七次 MINCO 求最小 snap；外层联合调整各段时间，无障碍走廊约束。"""
    began = time.perf_counter()
    points = np.asarray(route["waypoints"])
    initial = np.linalg.norm(np.diff(points, axis=0), axis=-1) / planner.bounds[0]
    iterations = tomllib.loads(Path(config["expert_config"]).read_text())["mpc"]["iterations"]

    def objective(log_times):
        durations = np.exp(log_times)
        result = planner.native.minimum_snap(points, durations)
        return result["objective"] + planner.upstream["WeightT"] * durations.sum()

    optimized = minimize(objective, np.log(initial), method="L-BFGS-B",
                         options={"maxiter": iterations, "ftol": planner.upstream["RelCostTol"]})
    result = planner.native.minimum_snap(points, np.exp(optimized.x))
    evaluated = planner.evaluate(result, route, query, began)
    evaluated["time_optimizer"] = {"success": bool(optimized.success), "message": str(optimized.message), "iterations": optimized.nit}
    return evaluated
