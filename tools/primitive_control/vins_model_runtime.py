"""VINS/PX4 runtime and frame adapter for model closed-loop evaluation."""
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from pymavlink import mavutil

from controller import FlightState
from tools.primitive_control.vins_container import VinsBridgeContainer
from tools.primitive_control.vins_stream import (
    BackgroundVinsStream, NativeImuStream, SimulationClock, StationaryImuGate, VinsSensorStream,
)
from tools.primitive_control.vins_px4 import BackgroundVinsOdometry, VinsPX4Odometry, verify_px4_visual_odometry
from tools.primitive_control.vins_offboard_hover import hover


class LocalizationRuntime:
    """Common PX4 takeoff and counters for optional external-vision forwarding."""

    def __init__(self, config, simulation, sim, physics, root):
        self.config, self.simulation, self.sim, self.physics = config, simulation, sim, physics
        self.root = Path(root)
        self.background = self.clock = self.forwarder = None
        self.diagnostics = {}

    def vision_messages(self):
        return self.forwarder.check() if self.forwarder is not None else 0

    @property
    def vision_timesync(self):
        return self.forwarder.sync_responses if self.forwarder is not None else 0

    def takeoff(self, plan):
        sensor = self.config.get('native_source') or ('vins' if self.forwarder is not None else 'gps')
        with (self.root / f'{sensor}-hover-telemetry.jsonl').open('w', buffering=1) as trace:
            result = hover(self.simulation, self.forwarder, plan, self.physics.timing.sample_period_s, trace)
        if sensor == 'gazebo_odometry':
            result.update(localization='Gazebo odometry through PX4 EKF; simulated absolute pose',
                          control_feedback='PX4 LOCAL_POSITION_NED; the EKF receives simulator odometry')
        elif sensor == 'optical_flow':
            result['localization'] = 'Downward image flow and range through PX4 EKF; GPS and VINS disabled'
        self.diagnostics['hover'] = result
        return result


class NativeModelRuntime(LocalizationRuntime):
    """Use simulator sensors and the EKF without the VINS process."""

    def start(self):
        plan = self.config['plan']
        self.clock = SimulationClock(**plan['simulation_clock'])
        self.background = NativeImuStream(plan['sensor'])
        link = self.simulation.link
        source = self.config['native_source']
        link.wait(lambda: 'HEARTBEAT' in link.messages and self.background.snapshot() is not None
                  and self.clock.now_ns() is not None, stage=f'{source}.heartbeat_and_imu',
                  timeout_s=self.sim['startup_timeout_s'])
        self.diagnostics.update(source=source, imu_topic=self.background.topic, vins_started=False)

    def close(self):
        if self.background is not None:
            self.background.close()
        if self.clock is not None:
            self.clock.close()


class GnssModelRuntime(NativeModelRuntime):
    """Wait for a real simulated GNSS fix in addition to the native IMU."""

    def start(self):
        self.config = dict(self.config, native_source='gps')
        super().start()
        link = self.simulation.link
        mav = mavutil.mavlink
        link.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL, mav.MAVLINK_MSG_ID_GPS_RAW_INT,
                     self.sim['heartbeat_period_s'] * 1e6)
        link.wait(lambda: (fix := link.messages.get('GPS_RAW_INT')) is not None and
                  fix.fix_type >= mav.GPS_FIX_TYPE_3D_FIX, stage='gps.fix', timeout_s=self.sim['startup_timeout_s'])
        fix = link.messages['GPS_RAW_INT']
        self.diagnostics.update(gps_fix_type=fix.fix_type, satellites=fix.satellites_visible)


class VinsModelRuntime(LocalizationRuntime):
    """Own the real VINS sensor stream, its container, and the PX4 EV feed."""

    def __init__(self, config, simulation, sim, physics, root):
        super().__init__(config, simulation, sim, physics, root)
        self.bridge = self.connection = None

    def start(self):
        plan = self.config['plan']
        sensor = dict(plan['sensor'])
        bridge = VinsBridgeContainer(image=self.config['image'], template=self.config['runtime_template'],
                                     runtime=self.root / 'vins-runtime',
                                     name=f"microfly-vins-model-{self.config['instance_id']}")
        try:
            self.bridge = bridge.__enter__()
            sensor['port'] = bridge.port
            gate = StationaryImuGate(transport_module=sensor['transport_module'],
                messages_module=sensor['messages_module'], topic=sensor['imu_topic'], **plan['imu_gate'])
            try:
                deadline = time.monotonic() + self.sim['startup_timeout_s']
                while not gate.ready():
                    self.simulation.check_processes()
                    if time.monotonic() >= deadline:
                        raise TimeoutError('IMU did not reach a stationary interval.')
                    time.sleep(self.physics.timing.sample_period_s)
            finally:
                gate.close()
            deadline = time.monotonic() + sensor['timeout_s']
            request_log = self.root / 'vins-sensor-requests.jsonl.gz' if self.config.get('record_sensor_requests') else None
            while True:
                try:
                    stream = VinsSensorStream(**{key: sensor[key] for key in ('transport_module', 'messages_module',
                        'image_topics', 'imu_topic', 'frame_ids', 'sensor_source', 'host', 'port',
                        'timeout_s', 'max_buffered_samples')}, request_log=request_log,
                        image_transport=self.config.get('image_transport', 'json'))
                    break
                except (ConnectionRefusedError, ConnectionResetError):
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(self.physics.timing.sample_period_s)
            self.background = BackgroundVinsStream(stream, poll_period_s=self.physics.timing.sample_period_s)
            odometry = plan['visual_odometry']
            self.connection = mavutil.mavlink_connection(odometry['endpoint'], source_system=odometry['source_system'])
            alignment = np.asarray(odometry['frd_from_vins_world'], dtype=float)
            link = self.simulation.link
            link.wait(lambda: 'ATTITUDE' in link.messages and
                (snapshot := self.background.snapshot()) is not None and snapshot.get('odometry') is not None,
                stage='vins.initial_heading_alignment', timeout_s=self.sim['startup_timeout_s'])
            initial = self.background.snapshot()['odometry']
            measured_yaw = float(link.messages['ATTITUDE'].yaw)
            orientation = Rotation.from_matrix(alignment) * Rotation.from_quat(initial['orientation_xyzw']) * Rotation.from_euler('x', np.pi)
            alignment = (Rotation.from_euler('z', measured_yaw - orientation.as_euler('xyz')[2]) * Rotation.from_matrix(alignment)).as_matrix()
            sender = VinsPX4Odometry(self.connection, frd_from_vins_world=alignment,
                                     local_origin_m=odometry['local_origin_m'])
            self.clock = SimulationClock(**plan['simulation_clock'])
            self.forwarder = BackgroundVinsOdometry(self.background, sender,
                period_s=odometry.get('forward_period_s', self.physics.timing.sample_period_s),
                simulation_clock=self.clock, timesync_request=odometry.get('timesync_request'))
            link.wait(lambda: self.forwarder.sync_responses >= odometry['minimum_timesync_responses'],
                      stage='vins.timesync', timeout_s=odometry['timesync_timeout_s'])
            verification = verify_px4_visual_odometry(self.simulation, self.forwarder,
                px4_binary=self.sim['px4_binary'], instance=self.config['instance_id'],
                timeout_s=odometry['timesync_timeout_s'], request_timeout_s=self.sim['sensor_timeout_s'],
                retry_period_s=odometry['timesync_request']['retry_period_s'],
                poll_period_s=self.physics.timing.sample_period_s)
            self.diagnostics = {'initial_vision_alignment': alignment.tolist(), 'timesync_responses': self.forwarder.sync_responses,
                                'sensor_source': sensor['sensor_source'], 'timesync_preflight': verification,
                                'image_transport': 'binary' if stream.binary_images else 'json'}
            return self
        except BaseException:
            self.close()
            raise

    @property
    def container(self):
        return self.bridge.name if self.bridge is not None else None

    def close(self):
        if self.forwarder is not None:
            self.forwarder.close(); self.forwarder = None
        if self.connection is not None:
            self.connection.close(); self.connection = None
        if self.clock is not None:
            self.clock.close(); self.clock = None
        if self.background is not None:
            self.background.close(); self.background = None
        if self.bridge is not None:
            self.bridge.close()
            self.bridge = None


class StateTimeMismatch(RuntimeError):
    """The camera and PX4/IMU samples cannot be paired at this timestamp."""


class VinsPX4Control:
    """Convert PX4 local NED state and PVA commands to the declared ENU mission frame."""

    def __init__(self, link, stream, *, launch_world, launch_local, launch_yaw_world,
                 launch_yaw_px4, gravity_mps2, maximum_lag_s, georeferenced_ned=False,
                 exposure_telemetry=None):
        self.link, self.stream = link, stream
        self.launch_world = np.asarray(launch_world, dtype=float)
        self.launch_local = np.asarray(launch_local, dtype=float)
        # GNSS local NED already has geographic axes. VIO's local heading
        # is arbitrary and needs the launch-attitude alignment.
        self.offset = 0. if georeferenced_ned else launch_yaw_px4 - (np.pi / 2 - launch_yaw_world)
        c, s = np.cos(self.offset), np.sin(self.offset)
        self.local_from_world = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[0,1,0],[1,0,0],[0,0,-1]])
        self.body_frd_from_flu = np.diag([1., -1., -1.])
        self.gravity, self.maximum_lag = float(gravity_mps2), float(maximum_lag_s)
        self.last_timing = None
        self.exposure_telemetry = exposure_telemetry

    def state(self, image_time_s, *, pair_raw_imu=False):
        self.link.poll(check_truth_freshness=False)
        if self.exposure_telemetry is None:
            local = self.link.messages.get('LOCAL_POSITION_NED')
            attitude = self.link.messages.get('ATTITUDE')
        else:
            local = self.exposure_telemetry.nearest('LOCAL_POSITION_NED', image_time_s)
            attitude = self.exposure_telemetry.nearest('ATTITUDE', image_time_s)
        if pair_raw_imu:
            imu = self.stream.imu_at(image_time_s)
        else:
            snapshot = self.stream.snapshot()
            imu = snapshot.get('latest_imu') if snapshot else None
        if local is None or attitude is None or imu is None:
            raise RuntimeError('PX4 local pose, attitude and the IMU sample are required.')
        local_time = local.time_boot_ms / 1000.
        attitude_time = attitude.time_boot_ms / 1000.
        imu_time = imu['stamp_ns'] / 1e9
        offsets = np.asarray((local_time, attitude_time, imu_time))-image_time_s
        if np.abs(offsets).max() > self.maximum_lag:
            raise StateTimeMismatch(f'Depth-to-state pairing exceeds the configured limit. '
                                    f'PX4 pose, attitude, IMU offsets in seconds: {offsets.tolist()}')
        position = self.launch_world + self.local_from_world.T @ (np.array([local.x, local.y, local.z]) - self.launch_local)
        velocity = self.local_from_world.T @ np.array([local.vx, local.vy, local.vz])
        local_from_frd = Rotation.from_euler('xyz', [attitude.roll, attitude.pitch, attitude.yaw]).as_matrix()
        world_from_body = self.local_from_world.T @ local_from_frd @ self.body_frd_from_flu
        acceleration = world_from_body @ np.asarray(imu['linear_acceleration'], dtype=float) + np.array([0., 0., -self.gravity])
        self.last_timing = {'image_s': image_time_s, 'px4_local_s': local_time,
                            'px4_attitude_s': attitude_time, 'imu_s': imu_time}
        return FlightState(image_time_s, position, velocity, acceleration, world_from_body)

    def setpoint(self, position, velocity, acceleration, yaw, *, yaw_rate=None):
        local = self.link.messages['LOCAL_POSITION_NED']
        mav = mavutil.mavlink
        p = self.launch_local + self.local_from_world @ (np.asarray(position) - self.launch_world)
        v = self.local_from_world @ np.asarray(velocity)
        a = self.local_from_world @ np.asarray(acceleration)
        yaw_local = (np.pi/2 - yaw + self.offset + np.pi) % (2*np.pi) - np.pi
        yaw_mask = mav.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE if yaw_rate is None else 0
        rate_ned = 0. if yaw_rate is None else -float(yaw_rate)
        self.link.link.mav.set_position_target_local_ned_send(local.time_boot_ms,
            self.link.args.target_system, mav.MAV_COMP_ID_AUTOPILOT1, mav.MAV_FRAME_LOCAL_NED,
            yaw_mask, *p, *v, *a, float(yaw_local), rate_ned)
