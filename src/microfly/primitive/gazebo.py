"""Gazebo 暂停步进相机：每次设置当前位姿，取得该步的实际深度图。"""

import importlib
from copy import deepcopy
from math import atan, isfinite
from pathlib import Path
from queue import Queue, Empty
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

from ..artifacts import atomic_write
from .gazebo_requests import GazeboRequests
from .maps import boundary_boxes


def stamp_ns(message):
    if not message.HasField("header") or not message.header.HasField("stamp"):
        raise ValueError("Gazebo 消息缺少仿真时间。")
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nsec


def write_scene_world(template: Path, output: Path, name: str, scene: dict, *, ground_thickness_m=None,
                      render_enclosure=True):
    """将碰撞代价使用的实体几何写入 Gazebo，显示与代价使用同一份尺寸和位姿。"""
    if scene.get("schema") != "collision_scene_v1":
        raise ValueError("场景须使用 collision_scene_v1。")
    root = ET.parse(template).getroot()
    worlds = root.findall("world")
    if len(worlds) != 1:
        raise ValueError("世界模板须包含一个 world。")
    world = worlds[0]
    world.set("name", name)
    for child in list(world):
        if child.tag in ("model", "include", "actor", "joint", "frame"):
            world.remove(child)
    bodies = [(f"obstacle_{i}", obstacle) for i, obstacle in enumerate(scene["geometry"])]
    if render_enclosure and 'enclosure' in scene:
        walls = boundary_boxes(scene['lower_m'], scene['upper_m'], scene['enclosure']['thickness_m'])
        bodies.extend((f'room_face_{i}', wall) for i, wall in enumerate(walls))
    elif ground_thickness_m is not None:
        lower, upper = (np.asarray(scene[key], dtype=float) for key in ("lower_m", "upper_m"))
        pose = np.eye(4)
        pose[:2, 3] = (lower[:2] + upper[:2]) / 2
        pose[2, 3] = lower[2] - ground_thickness_m / 2
        bodies.append(("ground", dict(kind="box", pose=pose,
                                      dimensions=[*(upper[:2] - lower[:2]), ground_thickness_m])))
    for name, obstacle in bodies:
        kind = obstacle["kind"]
        if kind not in ("box", "sphere", "cylinder"):
            raise ValueError(f"此渲染入口尚不支持 {kind}，不能省略碰撞体。")
        pose = np.asarray(obstacle["pose"], dtype=np.float64)
        dimensions = np.asarray(obstacle["dimensions"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.isfinite(dimensions).all():
            raise ValueError("场景几何位姿或尺寸无效。")
        if len(dimensions) != {"box": 3, "sphere": 1, "cylinder": 2}[kind] or np.any(dimensions <= 0):
            raise ValueError("场景实体尺寸无效。")
        model = ET.SubElement(world, "model", name=name)
        ET.SubElement(model, "static").text = "true"
        angles = Rotation.from_matrix(pose[:3, :3]).as_euler("xyz")
        ET.SubElement(model, "pose").text = " ".join(map(str, (*pose[:3, 3], *angles)))
        link = ET.SubElement(model, "link", name="body")
        for role in ("visual", "collision"):
            element = ET.SubElement(link, role, name=role)
            shape = ET.SubElement(ET.SubElement(element, "geometry"), kind)
            if kind == "box":
                ET.SubElement(shape, "size").text = " ".join(map(str, dimensions))
            else:
                ET.SubElement(shape, "radius").text = str(dimensions[0])
                if kind == "cylinder":
                    ET.SubElement(shape, "length").text = str(dimensions[1])
    ET.indent(root)
    atomic_write(output, lambda stream: stream.write(ET.tostring(root, encoding="utf-8", xml_declaration=True)))


def depth_tensor(message, camera: dict, height: int, width: int, *, byteorder: str):
    """解码原生米制深度并按训练尺寸最近邻缩放；缺测标为零。"""
    native = camera["camera"]
    pixel_enum = message.DESCRIPTOR.fields_by_name["pixel_format_type"].enum_type
    if ((message.height, message.width) != (native["height"], native["width"])
            or message.pixel_format_type != pixel_enum.values_by_name["R_FLOAT32"].number):
        raise ValueError("深度图必须是相机原生尺寸的 R_FLOAT32。")
    if byteorder not in ("little", "big"):
        raise ValueError("无效的浮点像素字节序。")
    scalar = np.dtype("<f4" if byteorder == "little" else ">f4")
    row_bytes = message.width * scalar.itemsize
    if message.step < row_bytes or len(message.data) != message.height * message.step:
        raise ValueError("深度数据与尺寸、行步长不一致。")
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    depth = rows[:, :row_bytes].copy().view(scalar).reshape(message.height, message.width).astype(np.float32)
    tensor = torch.from_numpy(depth).reshape(1, 1, message.height, message.width)
    tensor = torch.where(torch.isfinite(tensor) & (tensor > 0), tensor, 0)
    return F.interpolate(tensor, size=(height, width), mode="nearest-exact")[0]


def camera_world(source: Path, output: Path, camera: dict, *, period_s: float, model: str, depth_topic: str,
                 visual_model: Path | None = None, triggered: bool = False,
                 real_time_factor: float | None = None):
    """渲染机体只有相机。状态由已保存运动方程提供，不冒充 PX4 执行结果。"""
    root = ET.parse(source).getroot()
    world = root.find("world")
    world.find("physics/max_step_size").text = repr(period_s)
    world.find("physics/real_time_update_rate").text = repr(1 / period_s)
    if real_time_factor is not None:
        if not isfinite(real_time_factor) or real_time_factor < 0:
            raise ValueError('Wall-clock real-time factor must be finite and nonnegative.')
        # Offline collection can remove wall-clock throttling without changing
        # the physical step or sensor cadence. Zero means unthrottled in Gazebo.
        physics = world.find('physics')
        factor = physics.find('real_time_factor')
        if factor is None:
            factor = ET.SubElement(physics, 'real_time_factor')
        factor.text = repr(real_time_factor)
        physics.find('real_time_update_rate').text = repr(real_time_factor / period_s)
    rig = ET.SubElement(world, "model", name=model)
    ET.SubElement(rig, "static").text = "true"
    poses = ET.SubElement(rig, "plugin", filename="gz-sim-pose-publisher-system", name="gz::sim::systems::PosePublisher")
    for key, value in (("publish_model_pose", "true"), ("publish_link_pose", "false"),
                       ("use_pose_vector_msg", "true"), ("static_publisher", "false"),
                       ("update_frequency", repr(1 / period_s)), ("topic", depth_topic + "/pose")):
        ET.SubElement(poses, key).text = value
    link = ET.SubElement(rig, "link", name="body")
    if visual_model is not None:
        visual_root = ET.parse(visual_model).getroot().find("model")
        if visual_root is None:
            raise ValueError("可视机体资产缺少模型。")
        for source_link in visual_root.findall("link"):
            visuals = source_link.findall("visual")
            if not visuals:
                continue
            visual_link = ET.SubElement(rig, "link", name="visual_" + source_link.get("name"))
            pose = source_link.find("pose")
            if pose is not None:
                visual_link.append(deepcopy(pose))
            for visual in visuals:
                visual_link.append(deepcopy(visual))
    sensor = ET.SubElement(link, "sensor", name="depth", type="depth_camera")
    ET.SubElement(sensor, "always_on").text = "true"
    ET.SubElement(sensor, "update_rate").text = repr(1 / period_s)
    ET.SubElement(sensor, "topic").text = depth_topic
    # Gazebo 相机使用前/左/上轴，资产外参描述右/下/前光学轴。
    optical_from_flu = np.asarray(((0, -1, 0), (0, 0, -1), (1, 0, 0)))
    transform = np.asarray(camera["body_from_optical"])
    angles = Rotation.from_matrix(transform[:3, :3] @ optical_from_flu).as_euler("xyz")
    ET.SubElement(sensor, "pose").text = " ".join(map(str, (*transform[:3, 3], *angles)))
    specification = ET.SubElement(sensor, "camera")
    if triggered:
        ET.SubElement(specification, "triggered").text = "true"
        ET.SubElement(specification, "trigger_topic").text = depth_topic + "/trigger"
    native = camera["camera"]
    ET.SubElement(specification, "horizontal_fov").text = repr(2 * atan(native["width"] / (2 * native["fx"])))
    image = ET.SubElement(specification, "image")
    for key in ("width", "height"):
        ET.SubElement(image, key).text = str(native[key])
    ET.SubElement(image, "format").text = "R_FLOAT32"
    intrinsics = ET.SubElement(ET.SubElement(specification, "lens"), "intrinsics")
    for key in ("fx", "fy", "cx", "cy"):
        ET.SubElement(intrinsics, key).text = repr(native[key])
    ET.SubElement(intrinsics, "s").text = "0"
    clip = ET.SubElement(specification, "clip")
    for key in ("near", "far"):
        ET.SubElement(clip, key).text = repr(camera[f"{key}_m"])
    ET.SubElement(specification, "camera_info_topic").text = depth_topic.rsplit("/", 1)[0] + "/camera_info"
    atomic_write(output, lambda stream: stream.write(ET.tostring(root, encoding="utf-8", xml_declaration=True)))
    return world.get("name")


class GazeboDepthRenderer:
    """服务串行驱动，图像通过 Transport 接收；超时即失败，不复制上一帧。"""

    def __init__(self, *, transport_module, messages_module, world, model, topic, timeout_s, period_s,
                 requests=None, triggered=False):
        self.node = importlib.import_module(transport_module).Node()
        self.types = {symbol: getattr(importlib.import_module(f"{messages_module}.{module}_pb2"), symbol)
                      for module, symbol in (("pose", "Pose"), ("boolean", "Boolean"),
                                             ("world_control", "WorldControl"), ("image", "Image"),
                                             ("camera_info", "CameraInfo"), ("pose_v", "Pose_V"))}
        self.world, self.model, self.topic = world, model, topic
        self.timeout_s, self.period_s = timeout_s, period_s
        self.owns_requests = requests is None
        self.requests = requests if requests is not None else GazeboRequests(transport_module, messages_module, timeout_s)
        self.images = Queue()
        self.poses = Queue()
        self.camera_info = None
        self.last_timestamp_ns = None
        self.image_callback = lambda message: self.images.put(message)
        self.pose_callback = lambda message: self.poses.put(message)
        def info_callback(message):
            self.camera_info = message
        self.info_callback = info_callback
        self.node.subscribe(self.types["Image"], topic, self.image_callback)
        self.node.subscribe(self.types["Pose_V"], topic + "/pose", self.pose_callback)
        self.info_topic = topic.rsplit("/", 1)[0] + "/camera_info"
        self.node.subscribe(self.types["CameraInfo"], self.info_topic, self.info_callback)
        self.trigger_publisher = (self.node.advertise(topic + "/trigger", self.types["Boolean"])
                                  if triggered else None)

    def wait_ready(self, *, companion=None):
        deadline = time.monotonic() + self.timeout_s
        required = {f"/world/{self.world}/{name}" for name in ("set_pose", "control")}
        def check_ready_deadline():
            if companion is not None and companion.poll() is not None:
                raise RuntimeError('Gazebo 服务进程已退出，请查看对应日志。')
            if time.monotonic() >= deadline:
                raise TimeoutError('Gazebo 控制服务或相机观测在启动时限内未就绪。')

        while True:
            check_ready_deadline()
            if required.issubset(self.requests.service_list(deadline)):
                break
            time.sleep(self.period_s)
        # 暂停世界的控制服务先于渲染线程就绪。初始化步不属于采集窗口，
        # 持续驱动至传感器实际发布，再以同时间位姿/深度建立采样起始水位。
        while True:
            check_ready_deadline()
            self.request("control", self.types["WorldControl"](pause=True, multi_step=1), "Boolean")
            actual, pose_stamp = self._next_pose(deadline)
            self.last_timestamp_ns = pose_stamp
            if self.trigger_publisher is not None and self.trigger_publisher.has_connections():
                self.trigger_capture()
                self._image_at(pose_stamp, deadline)
                if self.camera_info is not None:
                    break
            if self.camera_info is not None and not self.images.empty():
                self._image_at(pose_stamp, deadline)
                break
            time.sleep(self.period_s)

    def _next_pose(self, deadline):
        while True:
            try:
                poses = self.poses.get(timeout=max(0, deadline - time.monotonic()))
            except Empty as error:
                raise TimeoutError("Gazebo 步进后没有返回新的机体位姿。") from error
            actual = next(item for item in poses.pose if item.name == self.model)
            pose_stamp = stamp_ns(actual)
            if self.last_timestamp_ns is None or pose_stamp > self.last_timestamp_ns:
                return actual, pose_stamp

    def _image_at(self, pose_stamp, deadline):
        while True:
            try:
                image = self.images.get(timeout=max(0, deadline - time.monotonic()))
            except Empty as error:
                raise TimeoutError(f"Gazebo 步进后没有返回对应深度图：pose={pose_stamp}。") from error
            timestamp = stamp_ns(image)
            if timestamp >= pose_stamp:
                break
        if pose_stamp != timestamp:
            raise RuntimeError(f"Gazebo 图像与位姿时间不一致：image={timestamp}, pose={pose_stamp}")
        return image

    def request(self, suffix, message, response):
        result = self.requests.request(f"/world/{self.world}/{suffix}", message, self.types[response])
        if response == "Boolean" and not result.data:
            raise RuntimeError(f"Gazebo 服务失败：{suffix}")
        return result

    def set_pose(self, position, rotation):
        """Set the paused camera pose; a world coordinator may step several cameras together."""
        pose = self.types["Pose"](name=self.model)
        pose.position.x, pose.position.y, pose.position.z = position
        q = Rotation.from_matrix(rotation).as_quat()
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
        self.request("set_pose", pose, "Boolean")

    def receive_pose(self, *, after_timestamp_ns=None):
        """Receive a fresh pose, excluding world steps when this camera was idle."""
        if after_timestamp_ns is not None:
            self.last_timestamp_ns = after_timestamp_ns
        return self._next_pose(time.monotonic() + self.timeout_s)

    def trigger_capture(self):
        """Request one real image while the world remains at the received pose."""
        if self.trigger_publisher is None:
            raise RuntimeError('This camera is not configured for triggered rendering.')
        deadline = time.monotonic() + self.timeout_s
        while not self.trigger_publisher.has_connections():
            if time.monotonic() >= deadline:
                raise TimeoutError('Gazebo 深度相机触发订阅未就绪。')
            time.sleep(self.period_s)
        if not self.trigger_publisher.publish(self.types['Boolean'](data=True)):
            raise RuntimeError('Gazebo 深度相机触发发布失败。')

    def capture(self, position=None, rotation=None, *, observed_pose=None):
        """Receive the next matching pose/image after the world has been stepped."""
        deadline = time.monotonic() + self.timeout_s
        # 位姿发布在物理步完成时，图像异步发布。先取得本步位姿时间，
        # 再等待同时间图像，明确排除传感器启动时尚未移动的初始图像。
        actual, timestamp = self._next_pose(deadline) if observed_pose is None else observed_pose
        if observed_pose is None and self.trigger_publisher is not None:
            self.trigger_capture()
        image = self._image_at(timestamp, deadline)
        self.last_timestamp_ns = timestamp
        actual_p = np.asarray((actual.position.x, actual.position.y, actual.position.z))
        actual_q = actual.orientation
        actual_r = Rotation.from_quat((actual_q.x, actual_q.y, actual_q.z, actual_q.w)).as_matrix()
        if ((position is not None and not np.allclose(actual_p, position))
                or (rotation is not None and not np.allclose(actual_r, rotation))):
            raise RuntimeError("Gazebo 中的相机机体位姿与本帧采样状态不一致。")
        return image, timestamp / 1e9

    def render(self, position, rotation, *, timings=None):
        began = time.perf_counter()
        self.set_pose(position, rotation)
        posed = time.perf_counter()
        self.request("control", self.types["WorldControl"](pause=True, multi_step=1), "Boolean")
        stepped = time.perf_counter()
        result = self.capture(position, rotation)
        captured = time.perf_counter()
        if timings is not None:
            for key, duration in (('set_pose', posed-began), ('step', stepped-posed),
                                  ('capture', captured-stepped)):
                timings[key] = timings.get(key, 0.) + duration
        return result

    def check_camera(self, asset):
        message = self.camera_info
        native = asset["camera"]
        expected = [[native["fx"], 0, native["cx"]], [0, native["fy"], native["cy"]], [0, 0, 1]]
        if message is None or (message.width, message.height) != (native["width"], native["height"]) or not np.allclose(
            np.asarray(message.intrinsics.k).reshape(3, 3), expected,
        ):
            raise RuntimeError("Gazebo 实际 CameraInfo 与本次相机资产不一致。")

    def close(self):
        self.node.unsubscribe(self.topic)
        self.node.unsubscribe(self.topic + "/pose")
        self.node.unsubscribe(self.info_topic)
        if self.owns_requests:
            self.requests.close()
