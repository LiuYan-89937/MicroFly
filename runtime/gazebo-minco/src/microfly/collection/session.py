"""装配离线任务资产和采集配置；世界及飞机的运行由后续执行层负责。"""

import json
from math import ceil
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ..artifacts import atomic_write, save_json, sha256_file, file_identity
from ..training.experiment import TrajectoryExperimentConfig
from .randomization import TaskDynamics, randomized_model, save_task_vehicle
from .recording import CaptureConfig, capture
from .sdf import SdfDocument, scoped


def _sensor(model: ET.Element, name: str, prefix: str = "") -> ET.Element:
    matches = []

    def visit(node, scope):
        for link in node.findall("link"):
            for sensor in link.findall("sensor"):
                if scoped(scope, f"{link.get('name')}::{sensor.get('name')}") == name:
                    matches.append(sensor)
        for child in node.findall("model"):
            visit(child, scoped(scope, child.get("name")))

    visit(model, prefix)
    if len(matches) != 1:
        raise ValueError("任务相机名称须在展开模型中唯一对应一个传感器。")
    return matches[0]


def _set_text(parent: ET.Element, tag: str, text: str) -> None:
    element = parent.find(tag)
    if element is None:
        element = ET.SubElement(parent, tag)
    element.text = text


def assemble(args) -> None:
    """输出具有最终来源身份的机体、相机、世界和话题清单；不启动或控制飞机。"""
    task = next(item for item in json.loads(args.tasks.read_text(encoding="utf-8")) if item["task_id"] == args.task_id)
    scene = json.loads(args.scene.read_text(encoding="utf-8"))
    experiment = TrajectoryExperimentConfig.load(args.experiment)
    record_digests = getattr(args, 'record_source_digests', True)
    world_key = 'world_sha256' if record_digests else 'world_metadata'
    if scene["scene_id"] != task["scene_id"] or file_identity(args.world, record_digest=record_digests) != scene[world_key]:
        raise ValueError("任务与静态场景身份或世界文件摘要不一致。")
    if len(args.spawn_pose) != 6 or not np.isfinite(args.spawn_pose).all() or not args.truth_plugin.is_file():
        raise ValueError("须提供显式有限的 XYZ/RPY 初始模型位姿及已构建的真值插件文件。")
    topics = {name: getattr(args, f"{name}_topic") for name in ("depth", "camera_info", "odometry", "acceleration")}
    if len(set(topics.values())) != len(topics) or any(not value.startswith("/") or any(c.isspace() for c in value) for value in topics.values()):
        raise ValueError("任务话题须为不同的绝对话题名且不含空白字符。")
    document = SdfDocument(args.sdf, args.resources, module_name=args.sdf_module,
                           record_source_digests=record_digests)
    scales = TaskDynamics(**task["dynamics"])
    xml = randomized_model(document, scales, model_name=task["task_id"])
    model = xml.find("model")
    sensor = _sensor(model, args.sensor)
    if sensor.get("type") != "depth_camera":
        raise ValueError("此装配协议使用独立 depth_camera；RGBD 多通道话题须另行明确适配。")
    _set_text(sensor, "topic", topics["depth"])
    _set_text(sensor, "update_rate", repr(experiment.timing.sample_rate_hz))
    _set_text(sensor.find("camera"), "camera_info_topic", topics["camera_info"])
    if any(plugin.get("name") == "microfly::GroundTruth" for plugin in model.findall(".//plugin")):
        raise ValueError("源模型已有真值插件；请使用未装配的机体来源，避免重复发布。")
    plugin = ET.SubElement(model, "plugin", filename=str(args.truth_plugin.resolve()), name="microfly::GroundTruth")
    for name, value in (("body_frame", args.body_frame), ("odometry_topic", topics["odometry"]),
                        ("acceleration_topic", topics["acceleration"])):
        _set_text(plugin, name, value)
    reset_plugin = getattr(args, 'episode_reset_plugin', None)
    if reset_plugin is not None:
        ET.SubElement(model, 'plugin', filename=str(reset_plugin.resolve()), name='microfly::EpisodeReset')
    # 限定当前资产接口：模型资源使用显式 scheme 或绝对路径，不能在搬移后改指向。
    for uri in model.iter("uri"):
        value = (uri.text or "").strip()
        if value and "://" not in value and not Path(value).is_absolute():
            raise ValueError(f"展开模型含依赖原目录的相对资源 {value}；请在源资产中明确资源 URI。")
    world_xml = ET.parse(args.world).getroot()
    worlds = world_xml.findall("world")
    if len(worlds) != 1 or worlds[0].get("name") != scene["world"]:
        raise ValueError("静态世界名称与场景元数据不同。")
    if any(child.get("name") == task["task_id"] for child in worlds[0].findall("model")):
        raise ValueError("任务机体名称与静态环境实体冲突。")
    # 将物理步长细分到相机周期内，同时满足曝光时间容差；不放宽同步器判据。
    physics = worlds[0].find("physics")
    if physics is None or physics.find("max_step_size") is None:
        raise ValueError("采集世界须明确提供物理积分步长。")
    source_step = float(physics.findtext("max_step_size"))
    period = experiment.timing.sample_period_s
    step_limit = min(source_step, experiment.timing.maximum_camera_jitter_s)
    physics_step = period / ceil(period / step_limit)
    _set_text(physics, "max_step_size", repr(physics_step))
    args.output.mkdir(parents=True, exist_ok=False)
    vehicle_folder = args.output / "vehicle"
    save_task_vehicle(xml, document, scales, vehicle_folder, model_name=task["task_id"],
                      body_frame=args.body_frame, sensor_name=args.sensor)
    include = ET.SubElement(worlds[0], "include")
    _set_text(include, "uri", str((vehicle_folder / "model.sdf").resolve()))
    _set_text(include, "name", task["task_id"])
    _set_text(include, "pose", " ".join(repr(value) for value in args.spawn_pose))
    atomic_write(args.output / "world.sdf", lambda stream: stream.write(ET.tostring(world_xml, encoding="utf-8", xml_declaration=True)))
    for name, payload in (("tasks.json", [task]), ("scene.json", scene)):
        save_json(args.output / name, payload)
    files = {str(path.relative_to(args.output)): file_identity(path, record_digest=record_digests)
             for path in sorted(args.output.rglob("*")) if path.is_file()}
    save_json(args.output / "session.json", {"schema_version": 1 if record_digests else 2,
              "task_id": task["task_id"], "files": files,
              "topics": topics, "spawn_pose_world_enu_xyz_rpy": args.spawn_pose,
              "physics_step_s": physics_step, "source_physics_step_s": source_step,
              ("experiment_sha256" if record_digests else "experiment_metadata"):
                  file_identity(args.experiment, record_digest=record_digests),
              ("settings_sha256" if record_digests else "settings_metadata"):
                  file_identity(args.settings, record_digest=record_digests),
              "external_files": {str(path.resolve()): file_identity(path, record_digest=record_digests)
                                 for path in (args.truth_plugin, reset_plugin) if path is not None},
              "resource_paths": [str(path.resolve()) for path in args.resources],
              "environment": {"GZ_SIM_RESOURCE_PATH": os.pathsep.join(str(path.resolve()) for path in args.resources)},
              "world": str((args.output / "world.sdf").resolve()),
              "automatic_flight": False, "runtime_verified": False})


def read_session(folder: Path) -> dict:
    metadata = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    if metadata["schema_version"] not in (1, 2):
        raise ValueError("任务资产包版本不受支持。")
    for name, digest in metadata["files"].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_identity(
                path, record_digest=metadata['schema_version'] == 1) != digest:
            raise ValueError(f"任务资产路径或摘要不同：{name}")
    for name, digest in metadata["external_files"].items():
        if file_identity(name, record_digest=metadata['schema_version'] == 1) != digest:
            raise ValueError(f"任务外部插件已改变：{name}")
    return metadata


def capture_session(args, *, control=None, stop=None) -> dict:
    metadata = read_session(args.bundle)
    if any(sha256_file(getattr(args, key)) != metadata[f"{key}_sha256"] for key in ("experiment", "settings")):
        raise ValueError("采集配置与装配任务的实验及训练配置不同。")
    paths = {"vehicle": "vehicle/vehicle.json", "camera": "vehicle/camera.json", "scene": "scene.json"}
    assets = {name: json.loads((args.bundle / path).read_text(encoding="utf-8")) for name, path in paths.items()}
    task = json.loads((args.bundle / "tasks.json").read_text(encoding="utf-8"))[0]
    config = CaptureConfig(topics=metadata["topics"], transport_module=args.transport_module,
                           messages_module=args.messages_module, queue_capacity=args.queue_capacity,
                           maximum_wall_silence_s=args.wall_timeout_s, duration_s=args.duration_s)
    report = capture(config, args.output, {**assets, "task": task,
                     "session_sha256": sha256_file(args.bundle / "session.json"),
                     "experiment_sha256": metadata["experiment_sha256"], "settings_sha256": metadata["settings_sha256"]},
                     control=control, stop=stop)
    requested = control.snapshot()[1] if control is not None else None
    completed = requested is not None and report["reason"] == requested[1]
    if not completed and report["reason"] not in ("duration_reached", "external_stop", "keyboard_interrupt"):
        raise RuntimeError(f"采集提前结束：{report['reason']}，详见 capture.json。")
    return report
