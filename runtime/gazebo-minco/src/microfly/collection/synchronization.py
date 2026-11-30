"""以真实深度曝光时刻对齐 Gazebo 真值；缺测切段，不复用旧图像。"""

from bisect import bisect_left
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from ..artifacts import save_json, save_tensors, sha256_file
from ..frames import observations_from_world, resize_depth
from ..training.arrival import ArrivalMonitor
from ..training.experiment import TrajectoryExperimentConfig
from ..training.run_config import TrainingSettings
from .recording import gazebo_message_types, open_recording, recorded_messages


def _xyz(value) -> np.ndarray:
    return np.asarray((value.x, value.y, value.z), dtype=float)


def _check_truth_header(message, body_frame: str) -> None:
    values = {item.key: tuple(item.value) for item in message.header.data}
    expected = {"frame_id": ("world_enu",), "child_frame_id": (body_frame,),
                "source": ("microfly_gazebo_ground_truth_v1",)}
    if any(values.get(key) != value for key, value in expected.items()):
        raise ValueError("状态消息不是约定参考点的 MicroFly Gazebo 真值。")


@dataclass(frozen=True)
class TruthSeries:
    time_ns: list[int]
    position: np.ndarray
    quaternion_xyzw: np.ndarray
    velocity_world: np.ndarray
    acceleration_world: np.ndarray
    angular_velocity_world: np.ndarray
    unmatched_count: int

    @classmethod
    def load(cls, connection, types: dict, body_frame: str) -> "TruthSeries":
        acceleration = {}
        previous = None
        for timestamp, message in recorded_messages(connection, "acceleration", types["acceleration"]):
            _check_truth_header(message, body_frame)
            if previous is not None and timestamp <= previous:
                raise ValueError("同一记录中的真值加速度时刻须严格递增。")
            acceleration[timestamp], previous = _xyz(message), timestamp
        rows, previous, unmatched = [], None, 0
        for timestamp, message in recorded_messages(connection, "odometry", types["odometry"]):
            _check_truth_header(message, body_frame)
            if previous is not None and timestamp <= previous:
                raise ValueError("同一记录中的真值位姿时刻须严格递增。")
            previous = timestamp
            if timestamp not in acceleration:
                unmatched += 1
                continue
            q = message.pose.orientation
            quaternion = np.asarray((q.x, q.y, q.z, q.w))
            if not np.isfinite(quaternion).all() or not np.isclose(np.linalg.norm(quaternion), 1):
                raise ValueError("真值姿态须为单位四元数。")
            rotation = Rotation.from_quat(quaternion)
            velocity = rotation.apply(_xyz(message.twist.linear))
            angular_velocity = rotation.apply(_xyz(message.twist.angular))
            rows.append((timestamp, _xyz(message.pose.position), quaternion, velocity,
                         acceleration.pop(timestamp), angular_velocity))
        if len(rows) < 2:
            raise ValueError("没有足够的同时间位姿与加速度，无法对齐深度记录。")
        columns = list(zip(*rows))
        arrays = [np.asarray(value) for value in columns[1:]]
        if any(not np.isfinite(value).all() for value in arrays):
            raise ValueError("真值记录包含非有限状态。")
        return cls(list(columns[0]), *arrays, unmatched + len(acceleration))

    def at(self, time_ns: int, maximum_gap_s: float) -> tuple[dict | None, str | None]:
        right = bisect_left(self.time_ns, time_ns)
        if right < len(self.time_ns) and self.time_ns[right] == time_ns:
            left, fraction = right, 0.0
        elif right == 0 or right == len(self.time_ns):
            return None, "state_does_not_bracket_exposure"
        else:
            left = right - 1
            gap_ns = self.time_ns[right] - self.time_ns[left]
            if gap_ns > ceil(maximum_gap_s * 1e9):
                return None, "state_interpolation_gap_exceeded"
            fraction = (time_ns - self.time_ns[left]) / gap_ns
        if left == right:
            rotation = Rotation.from_quat(self.quaternion_xyzw[left]).as_matrix()
        else:
            rotation = Slerp((0, 1), Rotation.from_quat(self.quaternion_xyzw[[left, right]]))([fraction]).as_matrix()[0]
        def interpolate(values):
            return (1 - fraction) * values[left] + fraction * values[right]
        return {"position": interpolate(self.position), "rotation": rotation,
                "velocity": interpolate(self.velocity_world), "acceleration": interpolate(self.acceleration_world),
                "angular_velocity": interpolate(self.angular_velocity_world),
                "bracket_s": (self.time_ns[left] / 1e9, self.time_ns[right] / 1e9)}, None


def _check_camera_info(connection, types: dict, camera: dict) -> None:
    native = camera["camera"]
    expected = np.asarray(((native["fx"], 0, native["cx"]), (0, native["fy"], native["cy"]), (0, 0, 1)))
    count = 0
    for _, message in recorded_messages(connection, "camera_info", types["camera_info"]):
        matrix = np.asarray(message.intrinsics.k)
        if (message.height, message.width) != (native["height"], native["width"]) or matrix.size != 9 or not np.allclose(
            matrix.reshape(3, 3), expected,
        ) or any(value != 0 for value in message.distortion.k):
            raise ValueError("实际 CameraInfo 与保存的无畸变相机资产不一致，不能继续几何编码。")
        count += 1
    if count == 0:
        raise ValueError("原始记录中没有实际 CameraInfo，无法确认深度标定。")


def _depth_tensor(message, camera: dict, byteorder: str) -> torch.Tensor:
    native = camera["camera"]
    pixel_enum = message.DESCRIPTOR.fields_by_name["pixel_format_type"].enum_type
    expected_format = pixel_enum.values_by_name["R_FLOAT32"].number
    if (message.height, message.width) != (native["height"], native["width"]) or message.pixel_format_type != expected_format:
        raise ValueError("深度消息须为相机原生尺寸的 R_FLOAT32 米制深度。")
    if byteorder not in ("little", "big"):
        raise ValueError("记录缺少有效的浮点像素字节序。")
    scalar = np.dtype("<f4" if byteorder == "little" else ">f4")
    row_bytes = message.width * scalar.itemsize
    if message.step < row_bytes or len(message.data) != message.height * message.step:
        raise ValueError("深度字节数据与声明的尺寸、行步长不一致。")
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    depth = rows[:, :row_bytes].copy().view(scalar).reshape(message.height, message.width).astype(np.float32)
    return torch.from_numpy(depth).unsqueeze(0)


def synchronize_recording(
    path: Path, output: Path, experiment: TrajectoryExperimentConfig, settings: TrainingSettings,
    *, experiment_sha256: str, settings_sha256: str,
) -> dict:
    connection, metadata = open_recording(path)
    try:
        if metadata["experiment_sha256"] != experiment_sha256 or metadata["settings_sha256"] != settings_sha256:
            raise ValueError("采集和同步阶段的实验、图像处理配置不同，须明确重建记录协议。")
        task, vehicle, camera, scene = (metadata[key] for key in ("task", "vehicle", "camera", "scene"))
        if task["scene_id"] != scene["scene_id"] or camera["body_frame"] != vehicle["body_frame"]:
            raise ValueError("任务场景或状态参考点与相机/机体资产不一致。")
        types = gazebo_message_types(metadata["messages_module"])
        _check_camera_info(connection, types, camera)
        truth = TruthSeries.load(connection, types, vehicle["body_frame"])
        output.mkdir(parents=True, exist_ok=False)
        period, jitter = experiment.timing.sample_period_s, experiment.timing.maximum_camera_jitter_s
        monitor = ArrivalMonitor(experiment.arrival, maximum_observation_gap_s=period + 2 * jitter)
        raw_sha256 = sha256_file(path)
        segments, reports, frames = [], [], []
        anchor, previous_ns = None, None

        def flush(reason: str) -> None:
            nonlocal frames, anchor
            if frames:
                observation = {key: torch.stack([item["observation"][key] for item in frames]) for key in frames[0]["observation"]}
                context = {key: torch.stack([item["context"][key] for item in frames]) for key in frames[0]["context"]}
                name = f"{task['task_id']}_segment_{len(segments)}"
                destination = output / f"{name}.pt"
                provenance = {"raw_sha256": raw_sha256, "task_id": task["task_id"], "state_source": "gazebo_ground_truth",
                              "experiment_sha256": experiment_sha256, "settings_sha256": settings_sha256,
                              "segment_end_reason": reason, "task": task,
                              "scene": scene,
                              "session_sha256": metadata.get("session_sha256"),
                              "vehicle_provenance": vehicle["provenance"], "camera_provenance": camera["provenance"]}
                save_tensors(destination, {"observations": observation, "context": context, "observation_provenance": provenance})
                segments.append({"episode_id": name, "path": destination.name, "frames": len(frames), "end_reason": reason})
            frames, anchor = [], None
            monitor.reset()

        for actual_ns, message in recorded_messages(connection, "depth", types["depth"]):
            actual_s = actual_ns / 1e9
            if previous_ns is not None and actual_ns <= previous_ns:
                flush("non_increasing_depth_time")
                reports.append({"simulation_time_s": actual_s, "reason": "non_increasing_depth_time"})
                continue
            previous_ns = actual_ns
            state, failure = truth.at(actual_ns, experiment.timing.maximum_state_gap_s)
            if failure is not None:
                flush(failure)
                reports.append({"simulation_time_s": actual_s, "reason": failure})
                continue
            if anchor is None:
                anchor = actual_s
            grid_time = anchor + len(frames) * period
            if abs(actual_s - grid_time) > jitter:
                reason = "depth_sampling_grid_gap_or_jitter"
                flush(reason)
                reports.append({"simulation_time_s": actual_s, "reason": reason, "previous_expected_time_s": grid_time})
                anchor, grid_time = actual_s, actual_s
            depth = resize_depth(_depth_tensor(message, camera, metadata["byteorder"]),
                                 settings.model["vision"]["height"], settings.model["vision"]["width"])
            position, rotation, velocity, acceleration = (
                torch.tensor(state[key], dtype=torch.float32) for key in ("position", "rotation", "velocity", "acceleration")
            )
            observation = observations_from_world(
                depth, position, velocity, acceleration, rotation,
                torch.tensor(task["goal_world_enu_m"], dtype=torch.float32),
                torch.tensor([task["cruise_speed_mps"]], dtype=torch.float32),
                angular_velocity_world_radps=torch.tensor(state["angular_velocity"], dtype=torch.float32),
                gravity_world_mps2=torch.tensor(scene["gravity_world_mps2"], dtype=torch.float32),
            )
            arrival = monitor.update(actual_s, observation["relative_goal"].tolist(), observation["velocity"].tolist())
            context = {"simulation_time_s": torch.tensor(actual_s, dtype=torch.float64),
                       "sample_grid_time_s": torch.tensor(grid_time, dtype=torch.float64),
                       "state_bracket_time_s": torch.tensor(state["bracket_s"], dtype=torch.float64),
                       "scene_id": torch.tensor(scene["scene_id"], dtype=torch.long),
                       "world_from_local_rotation": rotation, "world_from_local_translation": position,
                       "gravity_world_mps2": torch.tensor(scene["gravity_world_mps2"], dtype=torch.float32),
                       "mass_kg": torch.tensor([vehicle["mass_kg"]], dtype=torch.float32),
                       "maximum_thrust_n": torch.tensor([vehicle["maximum_thrust_n"]], dtype=torch.float32),
                       "arrived": torch.tensor(arrival.arrived, dtype=torch.bool)}
            frames.append({"observation": observation, "context": context})
        flush("recording_end")
        report = {"schema_version": 1, "raw_sha256": raw_sha256, "segments": segments,
                  "rejected_or_split_frames": reports, "unmatched_state_messages": truth.unmatched_count}
        save_json(output / "synchronization.json", report)
        return report
    finally:
        connection.close()
