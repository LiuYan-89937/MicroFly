"""密集三维场景与专家轨迹预览；复用实体几何、最短路和 GCOPTER。

几何寻路与动力学优化分别开关；不调用学生模型、PX4 或训练器。
所有场景与规划参数来自独立预览配置，原始结果保留完整精度。
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import time
import tomllib

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import generate_binary_structure, label
from skimage.graph import MCP_Geometric

from microfly.artifacts import save_json
from microfly.collection.primitives import Primitive, voxelize
from microfly.collection.scene_layouts import _opening
from microfly.collection.scenes import SceneSettings, _primitive, room_geometry

from dynamic_trajectory import DynamicPlanner


def dense_geometry(settings: SceneSettings, spec: dict, seed: int) -> list[Primitive]:
    """组合随机柱箱、错列阵列、真实门洞与高低挡板，不预先雕出飞行路线。"""
    rng = np.random.default_rng(seed)
    size = np.asarray(settings.room_size_m)
    lower = np.array([-size[0] / 2, -size[1] / 2, 0.0])
    upper = lower + size
    shape = settings.columns_and_boxes
    wall, vertical = settings.walls_and_openings, settings.vertical_obstacles
    result = room_geometry(settings)
    for group, layer in enumerate(spec["layers"]):
        count = layer["count"]
        if layer["layout"] in ("gates", "baffles"):
            stations = np.linspace(lower[0], upper[0], count + 2)[1:-1]
            for index, x in enumerate(stations):
                name = f"layer_{group}_object_{index}"
                if layer["layout"] == "gates":
                    width = rng.uniform(*wall["opening_width_range_m"])
                    height = rng.uniform(*wall["opening_height_range_m"])
                    y = rng.uniform(lower[1] + width / 2, upper[1] - width / 2)
                    z = rng.uniform(height / 2, size[2] - height / 2)
                    result.extend(_opening(name, x, size[1], size[2],
                                           wall["thickness_m"], width, height, y, z))
                else:
                    dimensions = (rng.uniform(*vertical["thickness_range_m"]),
                                  rng.uniform(*vertical["width_range_m"]),
                                  rng.uniform(*vertical["height_range_m"]))
                    y = rng.uniform(lower[1] + dimensions[1] / 2,
                                    upper[1] - dimensions[1] / 2)
                    z = dimensions[2] / 2 if index % 2 == 0 else size[2] - dimensions[2] / 2
                    result.append(_primitive(name, "box", dimensions, (x, y, z)))
            continue
        columns = int(np.ceil(np.sqrt(count * size[0] / size[1])))
        rows = int(np.ceil(count / columns))
        cell = size[:2] / (columns, rows)
        for index in range(count):
            kind = layer["kind"]
            if kind == "mixed":
                kind = rng.choice(("box", "cylinder"))
            if kind == "cylinder":
                dimensions = (rng.uniform(*shape["column_radius_range_m"]),
                              rng.uniform(*shape["column_height_range_m"]))
                yaw = 0.0
            else:
                dimensions = (*rng.uniform(*shape["box_side_range_m"], size=2),
                              rng.uniform(*layer.get("box_height_range_m", shape["box_side_range_m"])))
                yaw = rng.uniform(0, 2 * np.pi)
            item = _primitive(f"layer_{group}_object_{index}", kind, dimensions, (0, 0, 0), yaw=yaw)
            extent = np.abs(item.bounding_corners()).max(0)
            position = rng.uniform(lower + extent, upper - extent)
            if layer["layout"] == "grid":
                ij = np.array([index % columns, index // columns])
                position[:2] = lower[:2] + (ij + 0.5) * cell
                position[:2] += rng.uniform(-1, 1, 2) * cell * layer["jitter_fraction"]
                position[:2] = np.clip(position[:2], lower[:2] + extent[:2], upper[:2] - extent[:2])
            if layer["grounded"]:
                position[2] = extent[2]
            item.pose[:3, 3] = position
            result.append(item)
    return result


class GeometryQuery:
    """实体 SDF 与线段净空；包围盒先排除不可能靠近线段的实体。"""

    def __init__(self, geometry, clearance, check_step):
        self.geometry, self.clearance, self.check_step = geometry, clearance, check_step
        corners = [item.bounding_corners() for item in geometry]
        self.lower = np.asarray([c.min(0) for c in corners])
        self.upper = np.asarray([c.max(0) for c in corners])

    def distance(self, points):
        points = np.asarray(points)
        return np.minimum.reduce([item.distance(points) for item in self.geometry])

    def segment_free(self, start, end):
        length = float(np.linalg.norm(end - start))
        intervals = max(1, int(np.ceil(length / self.check_step)))
        # SDF 为 1-Lipschitz：样本间的最小距离至少为样本最小值减半个间距。
        bound = self.clearance + length / (2 * intervals)
        relevant = ((self.upper >= np.minimum(start, end) - bound).all(1)
                    & (self.lower <= np.maximum(start, end) + bound).all(1))
        points = np.linspace(start, end, intervals + 1)
        return all(np.min(item.distance(points)) >= bound
                   for item, use in zip(self.geometry, relevant) if use)

    def polyline_bound(self, points):
        midpoints = (points[:-1] + points[1:]) / 2
        half_length = np.linalg.norm(np.diff(points, axis=0), axis=1) / 2
        return float(np.min(self.distance(midpoints) - half_length))


def shortcut_path(points, query):
    """保留起终点，使用经过实体净空检查的视线连接去掉栅格折返。"""
    if len(points) < 2:
        return np.asarray(points).copy()
    directions = np.diff(points, axis=0)
    keep = np.r_[True, np.any(directions[1:] != directions[:-1], axis=1), True]
    points = points[keep]
    selected, current = [points[0]], 0
    while current + 1 < len(points):
        target = len(points) - 1
        while target > current + 1 and not query.segment_free(points[current], points[target]):
            target -= 1
        selected.append(points[target])
        current = target
    return np.asarray(selected)


def round_corners(points, query):
    """在角点的自由球内用二次 B 样条圆角；凸包性质保证圆角留在自由球中。"""
    chunks, previous = [], points[0]
    knots = np.r_[np.zeros(3), np.ones(3)]
    for index in range(1, len(points) - 1):
        before, corner, after = points[index - 1:index + 2]
        left, right = np.linalg.norm(corner - before), np.linalg.norm(after - corner)
        available = max(0.0, float(query.distance(corner)) - query.clearance)
        radius = np.nextafter(min(available, left / 2, right / 2), 0.0)
        entry = corner + (before - corner) * radius / left
        leave = corner + (after - corner) * radius / right
        count = max(1, int(np.ceil(np.linalg.norm(entry - previous) / query.check_step)))
        chunks.append(np.linspace(previous, entry, count + 1)[:-1])
        curve = BSpline(knots, np.asarray([entry, corner, leave]), 2)
        # 二次曲线导数位于相邻控制点差的凸包中，提供采样间隔的长度上界。
        count = max(1, int(np.ceil(2 * radius / query.check_step)))
        chunks.append(curve(np.linspace(0, 1, count + 1))[:-1])
        previous = leave
    count = max(1, int(np.ceil(np.linalg.norm(points[-1] - previous) / query.check_step)))
    chunks.append(np.linspace(previous, points[-1], count + 1))
    return np.concatenate(chunks)


@dataclass
class Grid:
    origin: np.ndarray
    step: float
    free: np.ndarray
    components: np.ndarray

    def world(self, indices):
        return self.origin + np.asarray(indices)[..., ::-1] * self.step


def build_grid(geometry, size, clearance, config, *, lower=None):
    step = config["voxel_size_m"]
    lower = (np.array([-size[0] / 2, -size[1] / 2, 0.0]) if lower is None
             else np.asarray(lower, dtype=float))
    occupancy = voxelize(geometry, lower, lower + size, step,
                         chunk_voxels=config["chunk_voxels"], inflation_m=clearance)
    occupied = occupancy["occupied"].numpy()
    # 解析 SDF 一次膨胀，整格自由即保证格内连线安全，避免 EDT 重复膨胀封堵门洞。
    free = ~occupied
    connectivity = generate_binary_structure(3, 3 if config["diagonal_neighbors"] else 1)
    components, _ = label(free, structure=connectivity)
    return Grid(occupancy["origin_m"].numpy().astype(float), step, free, components)


def plan_routes(grid, query, size, config, rng):
    start_time = time.perf_counter()
    indices = np.argwhere(grid.free)
    if not len(indices):
        return [], [{"reason": "no_free_space"}]
    points = grid.world(indices)
    groups = grid.components[tuple(indices.T)]
    heights = np.asarray(config["endpoint_height_fraction"]) * size[2]
    middle = (points[:, 2] >= heights[0]) & (points[:, 2] <= heights[1])
    if config["endpoint_layout"] == "free_space":
        # 起终点在整个水平范围抽取，不强制沿某一轴穿越场地。
        start_region = goal_region = middle
    elif config["endpoint_layout"] == "opposite_sides":
        lower_x, upper_x = -size[0] / 2, size[0] / 2
        start_region = middle & (points[:, 0] < lower_x + size[0] * config["endpoint_slab_fraction"])
        goal_region = middle & (points[:, 0] > upper_x - size[0] * config["endpoint_slab_fraction"])
    else:
        raise ValueError("起终点布局须为 free_space 或 opposite_sides。")
    spanning = np.intersect1d(groups[start_region], groups[goal_region])
    if not len(spanning):
        return [], [{"reason": "no_connected_endpoint_regions"}]
    starts = np.flatnonzero(start_region & np.isin(groups, spanning))
    costs = np.where(grid.free, 1.0, np.inf)
    planner = MCP_Geometric(costs, fully_connected=config["diagonal_neighbors"],
                            sampling=(grid.step,) * 3)
    routes, rejected = [], Counter()
    attempts, used_pairs = 0, set()
    while len(routes) < config["routes_per_scene"] and attempts < config["maximum_pair_attempts"]:
        attempts += 1
        start = rng.choice(starts)
        goal = rng.choice(np.flatnonzero(goal_region & (groups == groups[start])))
        a, b = points[start], points[goal]
        if start == goal or np.linalg.norm(b - a) < config["minimum_endpoint_distance_m"]:
            rejected["endpoints_too_close"] += 1
            continue
        pair = tuple(sorted((int(start), int(goal))))
        if pair in used_pairs:
            rejected["duplicate_pair"] += 1
            continue
        # 起终点本身随机；只保留直线确实侵犯包络的穿越任务，不手工指定转弯点。
        direct = np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a) / query.check_step)) + 1)
        if np.min(query.distance(direct)) >= query.clearance:
            rejected["straight_line_clear"] += 1
            continue
        began = time.perf_counter()
        planner.find_costs([tuple(indices[start])], [tuple(indices[goal])])
        raw = grid.world(planner.traceback(tuple(indices[goal])))
        search_s = time.perf_counter() - began
        simplified = shortcut_path(raw, query)
        smooth = round_corners(simplified, query)
        clearance_bound = query.polyline_bound(smooth)
        if clearance_bound < query.clearance:
            rejected["curve_clearance_not_certified"] += 1
            continue
        routes.append({
            "id": len(routes), "start": a.tolist(), "goal": b.tolist(),
            "grid_path": raw.tolist(), "waypoints": simplified.tolist(), "path": smooth.tolist(),
            "length_m": float(np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum()),
            "straight_length_m": float(np.linalg.norm(b - a)),
            "altitude_range_m": [float(smooth[:, 2].min()), float(smooth[:, 2].max())],
            "surface_clearance_lower_bound_m": clearance_bound,
            "search_s": search_s, "total_route_s": time.perf_counter() - began,
        })
        used_pairs.add(pair)
        print(f"  route {len(routes)}: length={routes[-1]['length_m']:.2f} m, "
              f"clearance>={clearance_bound:.3f} m, search={search_s:.3f} s", flush=True)
    report = {"pair_attempts": attempts, "rejected": dict(rejected),
              "elapsed_s": time.perf_counter() - start_time,
              "requested_routes": config["routes_per_scene"], "planned_routes": len(routes)}
    return routes, report


def rounded(value, decimals):
    if isinstance(value, dict):
        return {k: rounded(v, decimals) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, decimals) for v in value]
    return round(value, decimals) if isinstance(value, float) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--visualization", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    settings = SceneSettings.load(Path(config["scene_settings"]))
    experiment = tomllib.loads(Path(config["experiment"]).read_text())
    vehicle = json.loads(Path(config["vehicle"]).read_text())
    radius = vehicle["envelope"]["radius_m"]
    margin = experiment["collision"]["safety_margin_m"]
    clearance = radius + margin
    dynamic = DynamicPlanner(config["trajectory"], experiment, vehicle, config["world"]) if config["trajectory"]["enabled"] else None
    search_clearance = clearance + (experiment["reference_tracking"]["clearance_extra_m"] if dynamic else 0)
    payload = {"algorithm": "scikit-image MCP_Geometric / 3D Dijkstra",
               "dynamics_enabled": bool(dynamic), "room_size_m": list(settings.room_size_m),
               "body_radius_m": radius, "safety_margin_m": margin,
               "clearance_m": clearance, "config": config, "scenes": []}
    if dynamic:
        payload["trajectory_planner"] = dynamic.describe()
    args.output.mkdir(parents=True, exist_ok=True)
    save_json(args.output / "config.json", config)
    for index, spec in enumerate(config["scenes"]):
        seed = config["seed"] + index
        print(f"{spec['id']}: generating geometry", flush=True)
        began = time.perf_counter()
        geometry = dense_geometry(settings, spec, seed)
        query = GeometryQuery(geometry, search_clearance, config["planning"]["segment_check_step_m"])
        grid = build_grid(geometry, np.asarray(settings.room_size_m), search_clearance, config["planning"])
        print(f"  {len(geometry) - 6} solids, {grid.free.sum()} free cells; planning", flush=True)
        routes, report = plan_routes(grid, query, np.asarray(settings.room_size_m),
                                     config["planning"], np.random.default_rng(seed))
        if dynamic:
            for route in routes:
                trajectory = dynamic.plan(route, query)
                route["trajectory"] = trajectory
                route["geometric_path"] = route["path"]
                if "position" in trajectory:
                    positions = np.asarray(trajectory["position"])
                    route["path"] = positions.tolist()
                    route["length_m"] = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
                    route["altitude_range_m"] = [float(positions[:, 2].min()), float(positions[:, 2].max())]
                    route["surface_clearance_lower_bound_m"] = trajectory["surface_clearance_lower_bound_m"]
                print(f"  dynamics {route['id'] + 1}: {trajectory['status']}, "
                      f"{trajectory.get('duration_s', 0):.2f} s flight, {trajectory['elapsed_s']:.3f} s compute", flush=True)
        scene = {"id": spec["id"], "label": spec["label"], "seed": seed,
                 "geometry": [p.as_dict() for p in geometry],
                 "obstacle_count": len(geometry) - 6, "routes": routes, "report": report,
                 "elapsed_s": time.perf_counter() - began}
        payload["scenes"].append(scene)
        save_json(args.output / f"{spec['id']}.json", scene)
        save_json(args.output / "preview.json", payload)
        print(f"  finished in {scene['elapsed_s']:.2f} s", flush=True)
    # 原始系数和状态完整保存在 JSON；嵌入视图只带实际展示的数据。
    for scene in payload["scenes"]:
        for route in scene["routes"]:
            trajectory = route.get("trajectory", {})
            for key in ("position", "velocity", "acceleration", "jerk", "quaternion_wxyz", "bodyrate_xyz_radps", "coefficients"):
                trajectory.pop(key, None)
    data = json.dumps(rounded(payload, config["display"]["decimals"]), ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    template = args.template.read_text()
    args.visualization.parent.mkdir(parents=True, exist_ok=True)
    args.visualization.write_text(template.replace("__PREVIEW_DATA__", data))
    print(f"Saved {args.visualization}", flush=True)


if __name__ == "__main__":
    main()
