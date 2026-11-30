"""PX4 SITL 的公共 MAVLink 连接、真值接收与位置/速度/加速度设定点。"""

import importlib
import time

import numpy as np
from pymavlink import mavutil
from scipy.spatial.transform import Rotation

from ..training.arrival import ArrivalMonitor
from .recording import gazebo_message_types, stamp_ns


def enu_to_ned(vector):
    """ENU 与 NED 的轴变换；原点由初始化时的实际状态对齐。"""
    return np.asarray(vector)[[1, 0, 2]] * (1, 1, -1)


class PX4StartupError(RuntimeError):
    """仿真或 PX4 在建立初始遥测前退出或超时。"""


class PX4FlightLink:
    """专家采集和学生闭环共享协议实现，不负责轨迹的来源和选择。"""

    def __init__(self, args, experiment, session, *, on_phase=None):
        self.args, self.experiment, self.session = args, experiment, session
        self.on_phase = on_phase or (lambda phase: None)
        self.link = mavutil.mavlink_connection(args.endpoint, source_system=args.source_system,
                                               source_component=mavutil.mavlink.MAV_COMP_ID_MISSIONPLANNER)
        self.node = importlib.import_module(args.transport_module).Node()
        self.truth = None
        self.messages = {}
        self.pending_command = None
        self.command_response = None
        self.latest_status = []
        self.last_heartbeat = 0.0
        self.last_truth_wall = time.monotonic()
        self.period = self.experiment.timing.sample_period_s
        self.arrival = ArrivalMonitor(self.experiment.arrival,
            maximum_observation_gap_s=self.period + 2 * self.experiment.timing.maximum_camera_jitter_s)
        self.arrival_target = None
        self.arrived = False
        message_type = gazebo_message_types(args.messages_module)["odometry"]
        if not self.node.subscribe(message_type, self.session["topics"]["odometry"], self.receive_truth):
            raise RuntimeError("无法订阅采集任务真值。")

    def receive_truth(self, message):
        self.truth = message
        self.last_truth_wall = time.monotonic()
        if self.arrival_target is not None:
            p, v = message.pose.position, message.twist.linear
            # 到达判定跟随真实状态采样，不受 Python 控制循环的墙钟调度抖动影响。
            self.arrived = self.arrival.update(stamp_ns(message) / 1e9,
                self.arrival_target - (p.x, p.y, p.z), (v.x, v.y, v.z)).arrived

    def poll(self, *, check_truth_freshness=True):
        now = time.monotonic()
        if now - self.last_heartbeat >= self.args.heartbeat_period_s:
            mav = mavutil.mavlink
            self.link.mav.heartbeat_send(mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, mav.MAV_STATE_ACTIVE)
            self.last_heartbeat = now
        while (message := self.link.recv_match(blocking=False)) is not None:
            if message.get_srcSystem() != self.args.target_system:
                continue
            self.messages[message.get_type()] = message
            if (message.get_type() == 'COMMAND_ACK' and message.command == self.pending_command
                    and (self.command_response is None or
                         self.command_response.result == mavutil.mavlink.MAV_RESULT_IN_PROGRESS)):
                self.command_response = message
            if message.get_type() == "STATUSTEXT":
                self.latest_status.append(message.text)
                print(message.text, flush=True)
        if check_truth_freshness and now - self.last_truth_wall > self.args.wall_timeout_s:
            raise TimeoutError("Gazebo 真值流超时。")

    def wait(self, predicate, periodic=None, *, stage='px4.wait', check_truth_freshness=True, timeout_s=None):
        self.on_phase(stage)
        deadline = time.monotonic() + (self.args.wall_timeout_s if timeout_s is None else timeout_s)
        while time.monotonic() < deadline:
            check = getattr(self.args, 'process_health_check', None)
            if check is not None:
                check()
            self.poll(check_truth_freshness=check_truth_freshness)
            if periodic is not None:
                periodic()
            if predicate():
                return
            time.sleep(self.period)
        raise TimeoutError("等待 PX4 状态超时：" + "；".join(self.latest_status))

    def command(self, command, *values, periodic=None, check_truth_freshness=True):
        if self.pending_command is not None:
            raise RuntimeError('已有 PX4 命令等待确认，不能同时发送另一条命令。')
        # 先清空已到达的旧确认，再登记并发送当前命令。
        self.poll(check_truth_freshness=check_truth_freshness)
        self.pending_command, self.command_response = command, None
        next_send, attempts = 0., 0

        def service():
            nonlocal next_send, attempts
            if periodic is not None:
                periodic()
            if self.command_response is not None:
                return
            now = time.monotonic()
            if now >= next_send:
                confirmation = min(attempts, int(np.iinfo(np.uint8).max))
                self.link.mav.command_long_send(self.args.target_system, mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1,
                    command, confirmation, *(list(values) + [0.] * (7 - len(values))))
                attempts += 1
                next_send = now + self.args.heartbeat_period_s
                if attempts > 1:
                    print(f'PX4 命令 {command} 尚未确认，重发次数 {attempts - 1}。', flush=True)

        try:
            service()
            self.wait(lambda: self.command_response is not None and
                      self.command_response.result != mavutil.mavlink.MAV_RESULT_IN_PROGRESS,
                      service, stage=f'px4.command_ack/{command}', check_truth_freshness=check_truth_freshness)
            if self.command_response.result != mavutil.mavlink.MAV_RESULT_ACCEPTED:
                raise RuntimeError(f"PX4 拒绝命令 {command}：{self.command_response.result}。" + "；".join(self.latest_status))
        except TimeoutError as error:
            raise TimeoutError(f'PX4 命令 {command} 等待确认超时，发送 {attempts} 次：{error}') from error
        finally:
            self.pending_command, self.command_response = None, None

    def truth_state(self):
        message = self.truth
        p, v, q = message.pose.position, message.twist.linear, message.pose.orientation
        rotation = Rotation.from_quat((q.x, q.y, q.z, q.w))
        return stamp_ns(message) / 1e9, np.asarray((p.x, p.y, p.z)), rotation.apply((v.x, v.y, v.z))

    def setpoint(self, position, velocity, acceleration, yaw):
        mav = mavutil.mavlink
        local = self.messages["LOCAL_POSITION_NED"]
        self.link.mav.set_position_target_local_ned_send(
            local.time_boot_ms, self.args.target_system, mav.MAV_COMP_ID_AUTOPILOT1,
            mav.MAV_FRAME_LOCAL_NED, mav.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE,
            *enu_to_ned(position - self.origin), *enu_to_ned(velocity), *enu_to_ned(acceleration),
            float(np.pi / 2 - yaw), 0.)

    def initialize(self):
        mav = mavutil.mavlink
        try:
            self.wait(lambda: self.truth is not None and "HEARTBEAT" in self.messages,
                      stage='px4.telemetry', timeout_s=getattr(self.args, 'startup_timeout_s', None))
        except TimeoutError as error:
            raise PX4StartupError(f'PX4 初始遥测超时：真值={self.truth is not None}，'
                                  f'心跳={"HEARTBEAT" in self.messages}；{error}') from error
        if self.messages["HEARTBEAT"].autopilot != mav.MAV_AUTOPILOT_PX4:
            raise ValueError("执行器需要 PX4 SITL。")
        # uORB 会保留模块重启前的消息；只用本次初始化之后发布的估计建立坐标原点。
        not_before_us = stamp_ns(self.truth) // 1000
        self.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL, mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
                     self.period * 1e6)
        self.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL, mav.MAVLINK_MSG_ID_ESTIMATOR_STATUS,
                     self.period * 1e6)
        required = (mav.ESTIMATOR_ATTITUDE | mav.ESTIMATOR_VELOCITY_HORIZ | mav.ESTIMATOR_VELOCITY_VERT
                    | mav.ESTIMATOR_POS_HORIZ_REL | mav.ESTIMATOR_POS_VERT_ABS)
        self.wait(lambda: (status := self.messages.get('ESTIMATOR_STATUS')) is not None
                  and status.time_usec >= not_before_us and status.flags & required == required,
                  stage='px4.estimator_ready')
        self.wait(lambda: (local := self.messages.get('LOCAL_POSITION_NED')) is not None
                  and local.time_boot_ms * 1000 >= not_before_us, stage='px4.local_position')
        _, position, _ = self.truth_state()
        local = self.messages["LOCAL_POSITION_NED"]
        self.origin = position - enu_to_ned((local.x, local.y, local.z))

    def disarm_for_reset(self, advance):
        """只供 SITL 回合边界使用；21196 是 MAVLink 定义的强制解除武装值。"""
        mav = mavutil.mavlink
        self.command(mav.MAV_CMD_COMPONENT_ARM_DISARM, 0, 21196,
                     periodic=advance, check_truth_freshness=False)
        self.messages.pop('HEARTBEAT', None)
        self.wait(lambda: (message := self.messages.get('HEARTBEAT')) is not None
                  and not message.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED,
                  advance, stage='px4.disarmed', check_truth_freshness=False)

    def clear_episode(self):
        """估计器重置后丢弃旧遥测，下一次起飞重新建立局部坐标原点。"""
        while self.link.recv_match(blocking=False) is not None:
            pass
        self.messages.clear()
        self.latest_status.clear()
        self.arrival.reset()
        self.arrival_target, self.arrived = None, False
        self.last_truth_wall = time.monotonic()

    def takeoff(self, position, yaw, warmup_s):
        self.initialize()
        mav = mavutil.mavlink
        hold = lambda: self.setpoint(position, np.zeros(3), np.zeros(3), yaw)
        began = time.monotonic()
        self.wait(lambda: time.monotonic() - began > warmup_s, hold, stage='px4.offboard_stream')
        self.command(mav.MAV_CMD_DO_SET_MODE, *mavutil.px4_map["OFFBOARD"], periodic=hold)
        self.messages.pop("HEARTBEAT", None)
        self.wait(lambda: (heartbeat := self.messages.get("HEARTBEAT")) is not None
                  and heartbeat.system_status == mav.MAV_STATE_STANDBY, hold, stage='px4.standby')
        self.command(mav.MAV_CMD_COMPONENT_ARM_DISARM, 1, periodic=hold)
        self.arrival_target = np.asarray(position)
        self.wait(lambda: self.arrived, hold, stage='px4.takeoff')
        self.arrival_target = None
        self.arrival.reset()
        self.arrived = False

    def close(self):
        self.on_phase('cleanup.px4_link')
        self.node.unsubscribe(self.session["topics"]["odometry"])
        self.link.close()
