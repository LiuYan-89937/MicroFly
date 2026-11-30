"""GCOPTER 几何走廊优化与时间参数化；仅供独立专家轨迹预览。"""

import importlib
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
import yaml

from microfly.planner.trajectory import (
    differentiate_polynomial, polynomial_interval_bounds, polynomial_mean_squared_norm, sample_polynomial,
)


def safe_corridor(points, query, clearance):
    """线段膨胀成安全长方体；整段 SDF 下界限定膨胀半径，毋须点云。"""
    result = []
    for start, end in zip(points[:-1], points[1:]):
        length = np.linalg.norm(end - start)
        intervals = max(1, math.ceil(length / query.check_step))
        distance = query.distance(np.linspace(start, end, intervals + 1)).min()
        radius = distance - length / (2 * intervals) - clearance
        if radius <= 0:
            raise ValueError("几何路线没有足够净空构造连续安全走廊。")
        axis = (end - start) / length
        perpendicular = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        perpendicular /= np.linalg.norm(perpendicular)
        basis = np.asarray([axis, perpendicular, np.cross(axis, perpendicular)])
        # 长方体任何点到原线段的距离不超过 radius，包括两端延伸部分。
        half = np.full(3, radius / math.sqrt(3))
        half[0] += length / 2
        center = (start + end) / 2
        normals = np.concatenate((basis, -basis))
        offsets = -normals @ center - np.tile(half, 2)
        result.append(np.column_stack((normals, offsets)))
    return result


class DynamicPlanner:
    def __init__(self, config, experiment, vehicle, world):
        self.config, self.experiment, self.vehicle = config, experiment, vehicle
        self.native = importlib.import_module(config["native_module"])
        self.upstream = yaml.safe_load(Path(config["upstream_config"]).read_text())
        self.gravity = np.fromstring(ET.parse(world).findtext("world/gravity"), sep=" ")
        if not np.allclose(self.gravity[:2], 0) or self.gravity[2] >= 0:
            raise ValueError("该预览采用世界 ENU 坐标，需要竖直向下的重力。")
        if config["yaw_policy"] != "fixed_start_goal_heading" or any(config["drag_coefficients"]):
            raise ValueError("当前连续角速度证书对应固定偏航、无阻力名义模型。")
        d = experiment["dynamics"]
        mass, g = vehicle["mass_kg"], -self.gravity[2]
        self.bounds = np.asarray([
            d["speed_limit_mps"], config["maximum_bodyrate_radps"], math.radians(d["tilt_limit_deg"]),
            mass * max(0, g + d["vertical_acceleration_range_mps2"][0]),
            vehicle["maximum_thrust_n"] * d["usable_thrust_fraction"],
        ])
        self.physical = np.asarray([mass, g, *config["drag_coefficients"], self.upstream["SpeedEps"]])
        self.clearance = vehicle["envelope"]["radius_m"] + experiment["collision"]["safety_margin_m"]

    def describe(self):
        return {"provider": "GCOPTER / MINCO_S3NU", "commit": self.native.source_commit,
                "upstream_optimizer_config": self.upstream,
                "constraints": {"speed_mps": self.bounds[0], "bodyrate_radps": self.bounds[1],
                                "tilt_deg": math.degrees(self.bounds[2]),
                                "thrust_range_n": self.bounds[3:].tolist(),
                                "horizontal_acceleration_mps2": self.experiment["dynamics"]["horizontal_acceleration_limit_mps2"],
                                "vertical_acceleration_range_mps2": self.experiment["dynamics"]["vertical_acceleration_range_mps2"]},
                "mass_kg": self.physical[0], "gravity_world_mps2": self.gravity.tolist(),
                "yaw_policy": self.config["yaw_policy"], "drag_coefficients": self.config["drag_coefficients"],
                "start_and_end": "zero_velocity_and_acceleration"}

    def derivative_bounds(self, coefficients, durations):
        """复用模型的连续多项式区间包络；不是只检查渲染采样点。"""
        count = self.experiment["collision"]["interval_count"]
        values = []
        current = coefficients[:, None]
        for _ in range(4):
            centers, radii = polynomial_interval_bounds(current, count)
            values.append((centers[:, 0].numpy(), radii[:, 0].numpy()))
            current = differentiate_polynomial(current, durations[:, None])
        return values

    def utilization(self, derivative_bounds, stretch):
        (_, _), (v, vr), (a, ar), (j, jr) = derivative_bounds
        v, vr, a, ar, j, jr = v / stretch, vr / stretch, a / stretch**2, ar / stretch**2, j / stretch**3, jr / stretch**3
        force = a - self.gravity
        magnitude = np.linalg.norm(force, axis=-1)
        force_low, force_high = magnitude - ar, magnitude + ar
        vertical_force_low = force[..., 2] - ar
        d = self.experiment["dynamics"]
        if np.min(force_low) <= 0 or np.min(vertical_force_low) <= 0:
            return {"positive_thrust": float("inf")}
        # 固定偏航下，||ω|| <= sec(theta/2) ||jerk|| / ||a-g||。
        # 与倾角约束联合成立；该上界覆盖区间内的角速度而非采样估计。
        rates = (np.linalg.norm(j, axis=-1) + jr) / force_low / math.cos(self.bounds[2] / 2)
        low, high = d["vertical_acceleration_range_mps2"]
        return {
            "speed": float(np.max(np.linalg.norm(v, axis=-1) + vr) / self.bounds[0]),
            "horizontal_acceleration": float(np.max(np.linalg.norm(a[..., :2], axis=-1) + ar) / d["horizontal_acceleration_limit_mps2"]),
            "up_acceleration": float(np.max(a[..., 2] + ar) / high),
            "down_acceleration": float(np.max(-a[..., 2] + ar) / -low),
            "tilt": float(np.max(math.cos(self.bounds[2]) * force_high / vertical_force_low)),
            "maximum_thrust": float(np.max(force_high) * self.physical[0] / self.bounds[4]),
            "minimum_thrust": float(self.bounds[3] / (np.min(force_low) * self.physical[0])),
            "bodyrate": float(np.max(rates) / self.bounds[1]),
        }

    def stretch_time(self, bounds):
        """统一延长时间保持空间曲线不变，使优化器软约束满足最终连续验收。"""
        if max(self.utilization(bounds, 1.0).values()) <= 1:
            return 1.0
        lower, upper = 1.0, 2.0
        while max(self.utilization(bounds, upper).values()) > 1:
            lower, upper = upper, upper * 2
        tolerance = self.upstream["RelCostTol"]
        while upper / lower - 1 > tolerance:
            middle = (lower + upper) / 2
            if max(self.utilization(bounds, middle).values()) > 1:
                lower = middle
            else:
                upper = middle
        return upper

    def sample(self, coefficients, durations):
        period = 1 / self.experiment["timing"]["sample_rate_hz"]
        ends = durations.cumsum(0).numpy()
        times = np.r_[np.arange(0, ends[-1], period), ends[-1]]
        indices = np.minimum(np.searchsorted(ends, times, side="right"), len(ends) - 1)
        starts = np.r_[0, ends[:-1]]
        outputs = {name: [] for name in ("position", "velocity", "acceleration", "jerk")}
        for i, duration in enumerate(durations):
            fractions = torch.from_numpy((times[indices == i] - starts[i]) / float(duration))
            samples = sample_polynomial(coefficients[i:i+1], duration, fractions)
            for name in outputs:
                outputs[name].append(getattr(samples, name)[0].numpy())
        return times, {name: np.concatenate(values) for name, values in outputs.items()}

    def plan(self, route, query, corridor=None, *, boundary_states=None):
        began = time.perf_counter()
        if corridor is None:
            corridor = safe_corridor(np.asarray(route["waypoints"]), query, self.clearance)
        u = self.upstream
        stationary = True
        if boundary_states is None:
            optimize = self.native.optimize
            start, goal = np.asarray(route["start"]), np.asarray(route["goal"])
        else:
            start, goal = (np.asarray(value, dtype=float) for value in boundary_states)
            if (start.shape != (3, 3) or goal.shape != (3, 3)
                    or not np.isfinite(start).all() or not np.isfinite(goal).all()):
                raise ValueError("起终点状态必须为有限的 3×3 [位置,速度,加速度] 矩阵。")
            if not np.array_equal(start[:, 0], route["start"]) or not np.array_equal(goal[:, 0], route["goal"]):
                raise ValueError("边界状态的位置与几何路线起终点不一致。")
            stationary = not (np.any(start[:, 1:]) or np.any(goal[:, 1:]))
            optimize = self.native.optimize_boundary
        result = optimize(start, goal, corridor,
                                      self.bounds, np.asarray(u["ChiVec"]), self.physical,
                                      u["WeightT"], u["SmoothingEps"], u["IntegralIntervs"], u["RelCostTol"])
        if stationary:
            return self.evaluate(result, route, query, began)
        return self.evaluate(result, route, query, began, allow_time_stretch=False)

    def evaluate(self, result, route, query, began, *, allow_time_stretch=True):
        """全部规划后端使用同一条验收、时间缩放与指标计算路径。"""
        if result["status"] != "optimized":
            return {**result, "elapsed_s": time.perf_counter() - began}
        coefficients = torch.tensor(np.asarray(result["coefficients"]), dtype=torch.float64)
        durations = torch.tensor(result["durations_s"], dtype=torch.float64)
        bounds = self.derivative_bounds(coefficients, durations)
        # 长段自动细分到预览配置的空间检查间距，避免仅因区间太长而拒绝。
        v, vr = bounds[1]
        distance_per_piece = (np.linalg.norm(v, axis=-1) + vr).max(axis=1) * durations.numpy()
        collision_intervals = max(self.experiment["collision"]["interval_count"],
                                  math.ceil(distance_per_piece.max() / query.check_step))
        centers, radii = polynomial_interval_bounds(coefficients[:, None], collision_intervals)
        center_clearance = query.distance(centers[:, 0].numpy())
        clearance = float(np.min(center_clearance - radii[:, 0].numpy()))
        status = ("accepted" if clearance >= self.clearance else
                  "clearance_violation" if center_clearance.min() < self.clearance else
                  "clearance_not_certified")
        # 非零起终点 v/a 下统一伸时会改变边界；必须保留优化器的物理时间。
        stretch = self.stretch_time(bounds) if allow_time_stretch else 1.0
        utilization = self.utilization(bounds, stretch)
        if status == "accepted" and max(utilization.values()) > 1:
            status = "dynamics_violation"
        durations *= stretch
        times, states = self.sample(coefficients, durations)
        delta = np.asarray(route["goal"]) - route["start"]
        yaw = math.atan2(delta[1], delta[0])
        flat = self.native.flatness(states["velocity"], states["acceleration"], states["jerk"], yaw, self.physical)
        force = states["acceleration"] - self.gravity
        metrics = {"speed_mps": np.linalg.norm(states["velocity"], axis=-1),
                   "horizontal_acceleration_mps2": np.linalg.norm(states["acceleration"][:, :2], axis=-1),
                   "vertical_acceleration_mps2": states["acceleration"][:, 2],
                   "tilt_deg": np.degrees(np.arctan2(np.linalg.norm(force[:, :2], axis=-1), force[:, 2])),
                   "bodyrate_radps": np.linalg.norm(flat["bodyrate_radps"], axis=-1),
                   "thrust_n": flat["thrust_n"]}
        jerk = differentiate_polynomial(coefficients[:, None], durations[:, None], 3)
        snap = differentiate_polynomial(jerk, durations[:, None])
        mean_jerk = float((polynomial_mean_squared_norm(jerk)[:, 0] * durations).sum() / durations.sum())
        mean_snap = float((polynomial_mean_squared_norm(snap)[:, 0] * durations).sum() / durations.sum())
        joins = {}
        current = coefficients[:, None]
        for order, name in enumerate(("position", "velocity", "acceleration", "jerk")):
            ends = current[:, 0].sum(dim=-2)
            starts = current[:, 0, 0]
            joins[name] = float((ends[:-1] - starts[1:]).abs().max()) if len(ends) > 1 else 0.0
            current = differentiate_polynomial(current, durations[:, None])
        return {"status": status, "elapsed_s": time.perf_counter() - began,
                "coefficients": coefficients.tolist(), "durations_s": durations.tolist(),
                "duration_s": float(durations.sum()), "time_stretch": stretch,
                "rms_jerk_mps3": math.sqrt(mean_jerk), "rms_snap_mps4": math.sqrt(mean_snap),
                "junction_errors": joins,
                "surface_clearance_lower_bound_m": clearance,
                "minimum_sampled_center_clearance_m": float(center_clearance.min()),
                "collision_intervals_per_piece": collision_intervals,
                "continuous_constraint_utilization": utilization,
                "time_stretch_allowed": allow_time_stretch,
                "objective_before_stretch": result["objective"], "yaw_rad": yaw,
                "times_s": times.tolist(), **{name: value.tolist() for name, value in states.items()},
                "quaternion_wxyz": flat["quaternion_wxyz"].tolist(),
                "bodyrate_xyz_radps": flat["bodyrate_radps"].tolist(),
                **{name: value.tolist() for name, value in metrics.items()},
                "peaks": {name: float(np.max(np.abs(value))) for name, value in metrics.items()}}
