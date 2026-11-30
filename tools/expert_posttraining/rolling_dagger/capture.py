"""Capture exact decision inputs and supervise a running simulated flight."""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from microfly.artifacts import atomic_write, save_json
from tools.primitive_control.reference import PiecewiseReference
from .shared_world import teacher_pause
from .state_quota import capture_cells, eligible_for_capture


class Capture:
    def __init__(self, folder, config, scene, policy):
        from tools.simulation.map_contact_selection import MapContactSelection

        self.directory = folder / "capture"
        self.requests = self.directory / "requests"
        self.replies = self.directory / "replies"
        for path in (self.requests, self.replies):
            path.mkdir(parents=True, exist_ok=True)
        self.settings = config["dagger"]
        self.open_cells = None
        if "open_states" in self.settings:
            self.open_cells = capture_cells(self.settings["open_states"], self.settings["speed_band"],
                                            folder, config["episode"])
            receipt = self.directory / "quota.json"
            save_json(receipt, {"speed_band": self.settings["speed_band"], "open_cells": sorted(self.open_cells)},
                      sync=False)
        self.scene = folder / "scene.json"
        self.config = config
        self.policy = policy
        self.guard = MapContactSelection(scene["geometry"][1:], config["map"]["body_radius_m"],
                                         config["cruise_altitude_reference_m"], "shadow")
        self.rng = np.random.default_rng(np.random.SeedSequence([config["noise_seed"], config["map"]["map_seed"]]))
        self.source = "student"
        self.counts = Counter()
        self.teacher_wait_s = 0.0
        self.side = np.cross([0., 0., 1.], config["axis"])
        self.origin = np.asarray(config["origin"])

    def image(self, live, previous):
        with live.condition:
            data = live.buffers["depth"]
            if not data or next(reversed(data)) <= previous:
                return None
        snapshot = live.snapshot(latest=True)
        if snapshot is None:
            return None
        image, stamp, truth = snapshot
        with live.condition:
            live.last_image_ns = stamp
            for old in sorted(live.buffers["depth"]):
                if old > stamp:
                    break
                del live.buffers["depth"][old]
        return stamp, image, truth

    def handoff(self, reference, details, observed, visual_ms, live):
        state, truth, visual, depth, request_time, decision = observed
        durations = np.asarray([reference.first_segment_duration, reference.duration - reference.first_segment_duration])
        # Evaluate the actual horizontal command in the truth frame at exposure.
        xy = reference.coefficients @ state.world_from_body[:2].T
        xy[:, 0] += truth["position"][:2]
        normalized = xy * durations[:, None, None] ** np.arange(6)[None, :, None]
        gap = self.guard.minimum_gap(normalized)
        cross = float((truth["position"] - self.origin) @ self.side)
        minimum = self.settings["minimum_body_clearance_m"]
        take_over = gap is not None and gap < minimum
        nearby = gap is not None and gap <= self.settings["nearby_obstacle_m"]
        off_axis = abs(cross) > self.settings["axis_band_m"]
        reason = ("intervention" if take_over else "recovery" if off_axis else "approach" if nearby else "cruise")
        self.counts["decisions"] += 1
        quota_eligible = True
        if self.open_cells is None:
            capture_visit = reason != "cruise" or self.rng.random() < self.settings["cruise_visit_probability"]
        else:
            quota_eligible = eligible_for_capture(self.open_cells, cross, self.settings["axis_band_m"])
            capture_visit = take_over or quota_eligible
            if not capture_visit and off_axis and any(state == "transition" for state, _ in self.open_cells):
                self.counts["opposite_side_requests_skipped"] += 1
        if capture_visit:
            basename = f"{decision:06d}"
            from tools.simulation.policy_inputs import exposure_execution_inputs
            import torch
            args = exposure_execution_inputs(self.policy.model, depth, self.config["cruise_altitude_reference_m"] - state.position_world[2])
            axis = self.policy.axis.at(torch.as_tensor(state.position_world, dtype=torch.float32)[None],
                                       torch.as_tensor(state.world_from_body, dtype=torch.float32)[None])
            arrays = {k: np.asarray(v) for k, v in {**axis, **args}.items()}
            estimate = dict(position=state.position_world.tolist(), velocity=state.velocity_world.tolist(),
                            acceleration=state.acceleration_world.tolist(), rotation=state.world_from_body.tolist())
            payload = dict(flight=self.directory.parent.name, decision=decision, scene=str(self.scene),
                           origin=self.config["origin"], goal=self.config["goal"], axis=self.config["axis"],
                           speed_mps=self.config["speed_mps"], map_seed=self.config["map"]["map_seed"],
                           heading=self.settings["heading"], speed_band=self.settings["speed_band"],
                           exposure_s=state.time_s, requested_s=request_time, request_unix_s=time.time(),
                           estimate=estimate, truth={k: np.asarray(v).tolist() for k, v in truth.items()},
                           selected=details["selected"], candidate_paths=details["paths"],
                           preference_logits=details.get("preference_logits"),
                           cross_track_m=cross, student_gap_m=gap, tag=reason, preceding_source=self.source,
                           model_wall_ms=details["network_ms"], visual_wall_ms=visual_ms,
                           depth_measured_fraction=float(np.mean(depth > 0)))
            if self.open_cells is not None:
                payload["quota_eligible"] = quota_eligible
            arrays.update(depth_m=depth, features=np.asarray(visual[0]), coverage=np.asarray(visual[1]),
                          world_from_body=state.world_from_body, desired_speed_mps=self.config["speed_mps"])
            atomic_write(self.requests / f"{basename}.npz", lambda stream: np.savez(stream, **arrays), sync=False)
            save_json(self.requests / f"{basename}.json", payload, indent=None, sync=False)
            self.counts["requested"] += 1
        if not take_over:
            if self.source == "expert":
                self.counts["returns_to_student"] += 1
            self.source = "student"
            return reference

        began = time.monotonic()
        answer_file = self.replies / f"{basename}.json"
        try:
            with teacher_pause(live, self.config.get("shared_world")):
                deadline = began + self.settings["teacher_timeout_s"]
                while not answer_file.exists():
                    if time.monotonic() > deadline:
                        self.counts["teacher_timeouts"] += 1
                        return None
                    time.sleep(self.settings["poll_s"])
                answer = json.loads(answer_file.read_text())
        finally:
            self.teacher_wait_s += time.monotonic() - began
        if not answer["labels"]:
            self.counts["interventions_without_label"] += 1
            return None

        # Keep every admitted mode for supervision; recover using the expert with the largest clearance.
        label = max(answer["labels"], key=lambda item: item["clearance_bound_m"])
        c = np.asarray(label["coefficients_world"], dtype=float).copy()
        c[:, 0] -= truth["position"]
        c = c @ state.world_from_body / durations[:, None, None] ** np.arange(6)[None, :, None]
        details.update(expert_candidate=label["candidate"], expert_net_clearance_m=label["clearance_bound_m"])
        self.source = "expert"
        self.counts["expert_handoffs"] += 1
        return PiecewiseReference(state, c, reference.duration, first_segment_duration_s=durations[0])
