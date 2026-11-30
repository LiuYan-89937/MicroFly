"""从组合机体 SDF 提取完整包络、物理参数和深度相机；参数来自实际资产。"""

from math import tan
import xml.etree.ElementTree as ET

import numpy as np

from .sdf import SdfDocument, collision_geometry, pose_matrix, scoped


def motor_plugins(views):
    for view in views:
        for plugin in view.model.plugins():
            if plugin.name() == "gz::sim::systems::MulticopterMotorModel":
                yield view, ET.fromstring(str(plugin))


def vehicle_asset(document: SdfDocument, body_frame: str) -> dict:
    views = document.standalone_models()
    links, joints = {}, {}
    for view in views:
        for index in range(view.model.link_count()):
            link = view.model.link_by_index(index)
            links[scoped(view.prefix, link.name())] = (view, link)
        for index in range(view.model.joint_count()):
            joint = view.model.joint_by_index(index)
            joints[scoped(view.prefix, joint.name())] = (view, joint)
    body_view, body_link = links[body_frame]
    body_from_reference = np.linalg.inv(body_view.reference_from_model @ pose_matrix(body_link.semantic_pose().resolve("__model__")))
    motor_data, rotor_joints = [], set()
    for view, plugin in motor_plugins(views):
        joint_name = scoped(view.prefix, plugin.findtext("jointName"))
        rotor_joints.add(joint_name)
        item = {"joint": joint_name, "link": scoped(view.prefix, plugin.findtext("linkName")),
                "motor_constant": float(plugin.findtext("motorConstant")),
                "maximum_angular_velocity_radps": float(plugin.findtext("maxRotVelocity")),
                "time_constant_up_s": float(plugin.findtext("timeConstantUp")),
                "time_constant_down_s": float(plugin.findtext("timeConstantDown"))}
        if any(not np.isfinite(value) or value <= 0 for value in item.values() if isinstance(value, float)):
            raise ValueError("电机参数必须显式提供正有限物理值。")
        motor_data.append(item)
    if not motor_data or len(rotor_joints) != len(motor_data):
        raise ValueError("机体须包含各自独立且明确的电机插件和关节。")
    # 记录关节树，固定连接在转子上的碰撞体也必须计入扫掠包络。
    parents = {}
    for name, (view, joint) in joints.items():
        if joint.type() != document.sdf.JointType.FIXED and name not in rotor_joints:
            raise ValueError(f"非电机关节 {name} 的运动包络尚未定义。")
        child = scoped(view.prefix, joint.resolve_child_link())
        if child in parents:
            raise ValueError("机体关节包含多父节点，不能用树形扫掠包络。")
        parents[child] = (scoped(view.prefix, joint.resolve_parent_link()), name)
    radius, link_data = 0.0, []
    for name, (view, link) in links.items():
        mass = link.inertial().mass_matrix().mass()
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError(f"机体 link {name} 未提供有效质量。")
        link_data.append({"name": name, "mass_kg": mass})
        rotor, cursor, visited = None, name, set()
        while cursor in parents:
            if cursor in visited:
                raise ValueError("机体关节树存在循环。")
            visited.add(cursor)
            cursor, joint_name = parents[cursor]
            if joint_name in rotor_joints:
                if rotor is not None:
                    raise ValueError("串联转子的组合扫掠尚未定义。")
                rotor = joints[joint_name]
        for primitive in collision_geometry(view, link):
            corners = primitive.bounding_corners()
            points = corners @ body_from_reference[:3, :3].T + body_from_reference[:3, 3]
            if rotor is None:
                bound = np.linalg.norm(points, axis=-1).max()
            else:
                rotor_view, joint = rotor
                center = (body_from_reference @ rotor_view.reference_from_model @
                          pose_matrix(joint.semantic_pose().resolve("__model__")))[:3, 3]
                # 绕任意轴旋转均被这个关节中心球覆盖；不使用静止桨叶的窄包围盒。
                bound = np.linalg.norm(center) + np.linalg.norm(points - center, axis=-1).max()
            radius = max(radius, float(bound))
    if radius <= 0:
        raise ValueError("机体没有可用于完整包络的实体碰撞几何。")
    return {"schema_version": 1, "model": document.root.model().name(), "body_frame": body_frame,
            "envelope": {"radius_m": radius}, "mass_kg": sum(item["mass_kg"] for item in link_data),
            "maximum_thrust_n": sum(item["motor_constant"] * item["maximum_angular_velocity_radps"] ** 2 for item in motor_data),
            "links": link_data, "motors": motor_data, "provenance": document.provenance()}


def camera_asset(document: SdfDocument, body_frame: str, sensor_name: str) -> dict:
    views = document.standalone_models()
    sensors, links = {}, {}
    for view in views:
        for index in range(view.model.link_count()):
            link = view.model.link_by_index(index)
            transform = view.reference_from_model @ pose_matrix(link.semantic_pose().resolve("__model__"))
            links[scoped(view.prefix, link.name())] = transform
            for sensor_index in range(link.sensor_count()):
                sensor = link.sensor_by_index(sensor_index)
                name = scoped(view.prefix, f"{link.name()}::{sensor.name()}")
                sensors[name] = (sensor, transform @ pose_matrix(sensor.semantic_pose().resolve(link.name())))
    sensor, transform = sensors[sensor_name]
    if sensor.type_str() not in ("depth_camera", "rgbd_camera"):
        raise ValueError("须显式选择输出米制深度的相机。")
    camera = sensor.camera_sensor()
    if any(value != 0 for value in (camera.distortion_k1(), camera.distortion_k2(), camera.distortion_k3(),
                                    camera.distortion_p1(), camera.distortion_p2())) or camera.has_lens_projection():
        raise ValueError("当前图像接口要求无畸变针孔投影；自定义投影须从实际 CameraInfo 校准接入。")
    width, height = camera.image_width(), camera.image_height()
    if camera.has_lens_intrinsics():
        fx, fy = camera.lens_intrinsics_fx(), camera.lens_intrinsics_fy()
        cx, cy = camera.lens_intrinsics_cx(), camera.lens_intrinsics_cy()
        if camera.lens_intrinsics_skew() != 0:
            raise ValueError("当前深度几何编码不支持非零像素轴偏斜。")
        source = "sdf_lens_intrinsics"
    else:
        # 与 gz-sensors8 CameraSensor + gz-rendering8 projectionToCameraIntrinsic 一致。
        # Ogre 默认对称针孔投影的主点为 width/2、height/2，不是经验内参。
        fx = fy = width / (2 * tan(camera.horizontal_fov().radian() / 2))
        cx, cy = width / 2, height / 2
        source = "gazebo_harmonic_symmetric_pinhole"
    optical_to_sensor = np.eye(4)
    optical_to_sensor[:3, :3] = ((0, 0, 1), (-1, 0, 0), (0, -1, 0))
    body_from_optical = np.linalg.inv(links[body_frame]) @ transform @ optical_to_sensor
    return {"schema_version": 1, "camera": {"height": height, "width": width, "fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "sensor": sensor_name, "topic": sensor.topic(), "sample_rate_hz": sensor.update_rate(),
            "near_m": camera.depth_near_clip() if camera.has_depth_near_clip() else camera.near_clip(),
            "far_m": camera.depth_far_clip() if camera.has_depth_far_clip() else camera.far_clip(),
            "body_frame": body_frame, "body_from_optical": body_from_optical.tolist(),
            "intrinsics_source": source, "provenance": document.provenance()}
