"""Relabel synchronized student visits using the existing MINCO expert."""
from collections import OrderedDict
import json
import os
from pathlib import Path
from subprocess import TimeoutExpired

import numpy as np
import torch

from microfly.artifacts import atomic_write, save_json
from tools.expert_posttraining.clearance import sampling_body_clearance
from tools.expert_posttraining.configuration import load
from tools.expert_posttraining.planning import quality_data
from tools.local_scenario_expert.fixed_axis import initialize_axis
from tools.local_scenario_expert.observation import solve_observation


def planned_axis_backtrack(coefficients, direction, tolerance):
    """Discount residual backward motion already present in the initial state."""
    projected = np.asarray(coefficients, dtype=float) @ direction
    changes = []
    for piece in projected:
        derivative = np.polynomial.polynomial.polyder(piece)
        roots = np.polynomial.polynomial.polyroots(derivative)
        turnarounds = sorted(r.real for r in roots if np.isreal(r) and 0. < r.real < 1.)
        station = np.polynomial.polynomial.polyval([0., *turnarounds, 1.], piece)
        changes.extend(np.diff(station))
    displacement = np.asarray(changes)
    if projected[0, 1] < 0:
        recovered = np.flatnonzero(displacement > tolerance)
        if recovered.size:
            displacement = displacement[recovered[0]:]
    return float(np.maximum(-displacement, 0.).sum())


class Teacher:
    def __init__(self, collection, work, cache_size):
        self.path, self.config, runtime, *_ = load(collection)
        from tools.teacher_training.reconstruction import ReconstructionQuality

        cfg = self.config
        torch.set_num_threads(cfg["rendering"]["cpu_threads_per_worker"])
        self.quality = ReconstructionQuality(
            {"sequence_config": (self.path.parent / cfg["dataset"]["sequence"]).resolve()},
            runtime, cfg["dataset"]["representation_pieces"],
        )
        self.padding = self.quality.radius + sampling_body_clearance(self.path, cfg, self.quality.radius)
        self.work = Path(work) / str(os.getpid())
        self.work.mkdir(parents=True, exist_ok=True)
        self.scenes = OrderedDict()
        self.cache_size = cache_size

    def map(self, source):
        source = Path(source)
        if source not in self.scenes:
            scene = json.loads(source.read_text())
            centers = np.asarray([g["pose"] for g in scene["geometry"]])[:, :2, 3]
            extents = np.asarray([np.max(g["dimensions"][:2]) for g in scene["geometry"]])
            self.scenes[source] = scene, centers, extents
        self.scenes.move_to_end(source)
        while len(self.scenes) > self.cache_size:
            dropped, _ = self.scenes.popitem(last=False)
            self.quality.fields.pop(str(dropped), None)
        return self.scenes[source]

    def label(self, req, folder):
        cfg, quality = self.config, self.quality
        scene_path = Path(req["scene"])
        scene, centers, extents = self.map(scene_path)
        truth = req["truth"]
        p, v, a = (np.asarray(truth[k]).copy() for k in ("position", "velocity", "acceleration"))
        v[2] = a[2] = 0.0
        origin, goal = (np.asarray(req[k]).copy() for k in ("origin", "goal"))
        origin[2] = goal[2] = p[2]
        horizon = cfg["dataset"]["horizon_s"]
        task = dict(start=p.tolist(), velocity=v.tolist(), acceleration=a.tolist(),
                    direction=req["axis"], intent_origin=origin.tolist(), intent_goal=goal.tolist(),
                    goal=goal.tolist(), speed=req["speed_mps"], horizon_s=horizon)
        initialize_axis(task, dict(scene, geometry=scene["geometry"][1:]), cfg, self.padding)
        reach = cfg["quality"]["maximum_detour_ratio"] * np.linalg.norm(np.asarray(task["goal"]) - p)
        reach += self.padding + cfg["route_planning"]["endpoint_boundary_margin_m"]
        lo, hi = np.asarray(scene["lower_m"]).copy(), np.asarray(scene["upper_m"]).copy()
        lo[:2] = np.maximum(lo[:2], p[:2] - reach)
        hi[:2] = np.minimum(hi[:2], p[:2] + reach)
        inside = np.all((centers + extents[:, None] >= lo[:2]) & (centers - extents[:, None] <= hi[:2]), axis=1)
        # The floor is enforced by the horizontal planning bounds and audited again on the full scene.
        geometry = [g for g, keep in zip(scene["geometry"][1:], inside[1:], strict=True) if keep]
        local = dict(scene, scene_id="local", lower_m=lo.tolist(), upper_m=hi.tolist(), geometry=geometry)
        local_file = folder / "local.json"
        save_json(local_file, local, indent=None, sync=False)

        quality.fields.pop("local", None)
        pool, candidates, selected = solve_observation(
            self.path, cfg, local_file, local, task, folder / "search", quality,
            req["decision"], req["map_seed"],
        )
        full = quality_data({"id": str(scene_path)}, scene_path.parent, 1, cfg["dataset"]["trajectory_sample_count"])
        labels, rejected = [], []
        for label in candidates:
            i = label["candidate_index"]
            if i not in selected["selected_candidate_indices"]:
                continue
            c = torch.as_tensor(label["coefficients_world"], dtype=torch.float64)
            tolerance = cfg["quality"]["boundary_position_tolerance_m"]
            backtrack = planned_axis_backtrack(c.numpy(), req["axis"], tolerance)
            if backtrack > tolerance:
                rejected.append(dict(candidate=i, planned_axis_backtrack_m=backtrack))
                continue
            durations = torch.full((len(c),), horizon / len(c), dtype=torch.float64)
            q = quality.measure(full, [0], c, durations, np.zeros(len(c), dtype=int))
            gap, dynamics = float(q["clearance_bound_m"][0]), float(q["dynamics_loss"][0])
            boundary = [np.linalg.norm(np.asarray(label[k][0]) - task[b]) for k, b in
                        (("position", "start"), ("velocity", "velocity"), ("acceleration", "acceleration"))]
            if (not np.isfinite(gap) or gap < cfg["dataset"]["minimum_body_clearance_m"]
                    or dynamics > cfg["expert"]["maximum_dynamics_loss"]
                    or max(boundary) > tolerance):
                rejected.append(dict(candidate=i, gap_m=gap, dynamics_loss=dynamics))
                continue
            labels.append(dict(candidate=i, side=pool["candidates"][i].get("axis_passing_side"),
                               frontend=pool["candidates"][i]["frontend"],
                               clearance_bound_m=gap, dynamics_loss=dynamics, fit_rmse=label["rmse"],
                               boundary_error=boundary, planned_axis_backtrack_m=backtrack, **{k: label[k] for k in
                               ("coefficients_world", "time_s", "position", "velocity", "acceleration")}))
        return dict(labels=labels, free_axis_path=selected["free_axis_path"], raw_routes=len(pool["candidates"]),
                    admitted_routes=len(pool["selected"]), full_map_rejections=rejected,
                    search_obstacles=len(geometry), planned_goal=task["goal"])


def initialize(collection, work, cache_size):
    global teacher
    teacher = Teacher(collection, work, cache_size)


def solve(request):
    from tempfile import TemporaryDirectory
    from time import monotonic

    began = monotonic()
    with TemporaryDirectory(dir=teacher.work) as tmp:
        try:
            result = teacher.label(request, Path(tmp))
        except TimeoutExpired:
            result = dict(labels=[], raw_routes=0, admitted_routes=0, rejection="native_planner_timeout")
    return dict(result, expert_wall_s=monotonic() - began)


def commit(samples, key, req, answer, inputs):
    """Store both motion frames and exact feature/label arrays as a single admitted observation."""
    estimate = req["estimate"]
    truth = req["truth"]
    labels = answer["labels"]
    with np.load(inputs, allow_pickle=False) as source:
        values = {name: source[name] for name in source.files}
    true_rotation = np.asarray(truth["rotation"])
    values.update(
        true_world_from_body=true_rotation,
        teacher_time_s=np.asarray(labels[0]["time_s"]),
        teacher_coefficients_world=np.asarray([x["coefficients_world"] for x in labels]),
        teacher_position_body_m=(np.asarray([x["position"] for x in labels]) - truth["position"]) @ true_rotation,
        teacher_velocity_body_mps=np.asarray([x["velocity"] for x in labels]) @ true_rotation,
        teacher_acceleration_body_mps2=np.asarray([x["acceleration"] for x in labels]) @ true_rotation,
        initial_velocity_body_mps=np.asarray(estimate["velocity"]) @ np.asarray(estimate["rotation"]),
        initial_acceleration_body_mps2=np.asarray(estimate["acceleration"]) @ np.asarray(estimate["rotation"]),
        free_axis_path=np.asarray(answer["free_axis_path"]),
    )
    base = samples / key
    atomic_write(base.with_suffix(".npz"), lambda stream: np.savez_compressed(stream, **values), sync=False)
    summaries = [{k: v for k, v in x.items() if k not in
                  ("time_s", "position", "velocity", "acceleration", "coefficients_world")} for x in labels]
    save_json(base.with_suffix(".json"), {**req, **answer, "labels": summaries}, indent=None, sync=False)
