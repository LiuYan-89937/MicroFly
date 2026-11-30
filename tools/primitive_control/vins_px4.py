"""Forward VINS pose to PX4 with explicit world-frame alignment."""

import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
import re
import subprocess
import threading
import time


def verify_px4_visual_odometry(simulation, forwarder, *, px4_binary, instance,
                               timeout_s, request_timeout_s, retry_period_s, poll_period_s):
    """Verify PX4's received observation timestamps while keeping its link serviced."""
    deadline = time.monotonic() + timeout_s
    listener = Path(px4_binary).with_name('px4-listener')
    attempts = timed_out = 0

    def service():
        forwarder.check()
        simulation.check_processes()
        simulation.link.poll()

    while time.monotonic() < deadline:
        service()
        attempts += 1
        request_deadline = min(deadline, time.monotonic() + request_timeout_s)
        process = subprocess.Popen([str(listener), '--instance', str(instance), 'vehicle_visual_odometry', '1'],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        request_expired = False
        try:
            while process.poll() is None and time.monotonic() < request_deadline:
                service()
                time.sleep(min(poll_period_s, max(0., request_deadline - time.monotonic())))
            if process.poll() is None:
                process.kill()
                timed_out += 1
                request_expired = True
            stdout, stderr = process.communicate()
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        published = re.search(r'(?m)^\s*timestamp:\s*(\d+)', stdout)
        measured = re.search(r'(?m)^\s*timestamp_sample:\s*(\d+)', stdout)
        if process.returncode == 0 and published and measured and int(published.group(1)) > int(measured.group(1)) > 0:
            return {'px4_timestamp_us': int(published.group(1)),
                    'px4_sample_timestamp_us': int(measured.group(1)),
                    'responses': forwarder.sync_responses, 'listener_attempts': attempts,
                    'listener_timeouts': timed_out}
        if request_expired:
            print(f'PX4 视觉里程计读取暂未完成，继续等待（超时 {timed_out} 次）。', flush=True)
        retry_deadline = min(deadline, time.monotonic() + retry_period_s)
        while time.monotonic() < retry_deadline:
            service()
            time.sleep(min(poll_period_s, max(0., retry_deadline - time.monotonic())))
    raise TimeoutError(f'PX4 视觉里程计时间戳未通过检查：读取 {attempts} 次，其中超时 {timed_out} 次。')


class VinsPX4Pose:
    """Send only fresh VINS poses, retaining the original sensor timestamp.

    ``ned_from_vins_world`` is determined by the test's initial frame
    alignment, not by subsequent Gazebo ground truth. VINS reports the body
    orientation in a ROS FLU frame; PX4 expects an aircraft FRD frame. Pose
    covariance is supplied in the PX4 NED/FRD convention.
    """

    def __init__(self, mavlink, *, ned_from_vins_world, ned_origin_m, pose_covariance):
        self.mavlink = mavlink
        alignment = np.asarray(ned_from_vins_world, dtype=float)
        if (alignment.shape != (3, 3) or not np.isfinite(alignment).all()
                or not np.allclose(alignment.T @ alignment, np.eye(3))
                or not np.isclose(np.linalg.det(alignment), 1)):
            raise ValueError('World-frame alignment must be a proper rotation matrix.')
        self.rotation = Rotation.from_matrix(alignment)
        self.origin = np.asarray(ned_origin_m, dtype=float)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError('PX4 local-frame origin must contain three finite values.')
        self.flu_from_frd = Rotation.from_euler('x', np.pi)
        self.covariance = np.asarray(pose_covariance, dtype=float)
        if self.covariance.shape != (21,):
            raise ValueError('Pose covariance must contain the MAVLink upper triangle.')
        if not (np.isfinite(self.covariance).all() or np.isnan(self.covariance[0])):
            raise ValueError('Pose covariance must be finite or explicitly unknown.')
        self.last_stamp_ns = None

    def send(self, odometry):
        if odometry is None:
            return False
        stamp_ns = int(odometry['stamp_ns'])
        if self.last_stamp_ns is not None:
            if stamp_ns < self.last_stamp_ns:
                raise ValueError('VINS timestamp moved backwards; estimator reset requires re-alignment.')
            if stamp_ns == self.last_stamp_ns:
                return False
        position = np.asarray(odometry['position'], dtype=float)
        quaternion = np.asarray(odometry['orientation_xyzw'], dtype=float)
        if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all() or not np.isfinite(quaternion).all():
            raise ValueError('VINS pose must contain finite position and orientation.')
        ned_position = self.rotation.apply(position) + self.origin
        ned_from_frd = self.rotation * Rotation.from_quat(quaternion) * self.flu_from_frd
        roll, pitch, yaw = ned_from_frd.as_euler('xyz')
        self.mavlink.mav.vision_position_estimate_send(
            stamp_ns // 1000, *ned_position, roll, pitch, yaw, self.covariance.tolist())
        self.last_stamp_ns = stamp_ns
        return True


class VinsPX4Odometry:
    """Publish VINS pose and world velocity as MAVLink 2 visual odometry.

    The caller provides the fixed rotation and origin of the chosen local FRD
    frame. Unknown VINS covariance is marked as NaN so PX4 can use its own
    estimator noise settings; no Gazebo truth is used to construct a message.
    """

    def __init__(self, connection, *, frd_from_vins_world, local_origin_m):
        from pymavlink import mavutil
        matrix = np.asarray(frd_from_vins_world, dtype=float)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.allclose(matrix.T @ matrix, np.eye(3))
                or not np.isclose(np.linalg.det(matrix), 1)):
            raise ValueError('World-frame alignment must be a proper rotation.')
        self.rotation = Rotation.from_matrix(matrix)
        self.body_flu_from_frd = Rotation.from_euler('x', np.pi)
        self.origin = np.asarray(local_origin_m, dtype=float)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError('Local origin must be a finite 3D vector.')
        if not hasattr(connection.mav, 'odometry_send'):
            raise RuntimeError('MAVLink 2 is required for ODOMETRY.')
        self.connection, self.mav = connection, mavutil.mavlink
        self.covariance = [float('nan')]*21
        self.last_stamp_ns = None

    def send(self, odometry):
        if odometry is None:
            return False
        stamp_ns = int(odometry['stamp_ns'])
        if self.last_stamp_ns is not None:
            if stamp_ns < self.last_stamp_ns:
                raise ValueError('VINS restarted; reinitialize the frame alignment.')
            if stamp_ns == self.last_stamp_ns:
                return False
        position = np.asarray(odometry['position'], dtype=float)
        velocity = np.asarray(odometry['velocity_world'], dtype=float)
        quaternion = np.asarray(odometry['orientation_xyzw'], dtype=float)
        if (position.shape != (3,) or velocity.shape != (3,) or quaternion.shape != (4,)
                or not np.isfinite(position).all() or not np.isfinite(velocity).all()
                or not np.isfinite(quaternion).all()):
            raise ValueError('VINS odometry must contain finite pose and velocity.')
        position = self.rotation.apply(position) + self.origin
        velocity = self.rotation.apply(velocity)
        orientation = (self.rotation * Rotation.from_quat(quaternion) * self.body_flu_from_frd).as_quat()
        xyzw = orientation
        self.connection.mav.odometry_send(
            stamp_ns//1000, self.mav.MAV_FRAME_LOCAL_FRD, self.mav.MAV_FRAME_LOCAL_FRD,
            *position, [xyzw[3], xyzw[0], xyzw[1], xyzw[2]], *velocity,
            float('nan'), float('nan'), float('nan'), self.covariance, self.covariance,
            0, self.mav.MAV_ESTIMATOR_TYPE_VIO, 0)
        self.last_stamp_ns = stamp_ns
        return True


class BackgroundVinsOdometry:
    """Continuously forward fresh VINS measurements during PX4 control waits."""

    def __init__(self, stream, sender, *, period_s, simulation_clock=None, timesync_request=None):
        if not np.isfinite(period_s) or period_s <= 0:
            raise ValueError('VINS forwarding period must be positive and finite.')
        self.stream, self.sender, self.period = stream, sender, period_s
        self.clock = simulation_clock
        self.timesync_request = timesync_request
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.failure, self.sent, self.sync_responses = None, 0, 0
        self.thread = threading.Thread(target=self._run, name='vins-px4-odometry')
        self.thread.start()

    def _run(self):
        try:
            peer_seen = False
            next_request = 0.
            while not self.stop.is_set():
                if self.clock is not None:
                    while (message := self.sender.connection.recv_match(blocking=False)) is not None:
                        peer_seen = True
                        if message.get_type() == 'TIMESYNC' and message.tc1 == 0:
                            now_ns = self.clock.now_ns()
                            if now_ns is not None:
                                self.sender.connection.mav.timesync_send(now_ns, message.ts1)
                                with self.lock:
                                    self.sync_responses += 1
                                    count = self.sync_responses
                                if (self.timesync_request and self.timesync_request.get('report_every_responses')
                                        and count % self.timesync_request['report_every_responses'] == 0):
                                    print(f'PX4 TIMESYNC responses: {count}', flush=True)
                    if (peer_seen and self.timesync_request is not None and self.sync_responses == 0
                            and time.monotonic() >= next_request):
                        request = self.timesync_request
                        self.sender.connection.mav.command_long_send(
                            request['target_system'], self.sender.mav.MAV_COMP_ID_AUTOPILOT1,
                            self.sender.mav.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                            self.sender.mav.MAVLINK_MSG_ID_TIMESYNC, 1e6/request['rate_hz'],
                            0., 0., 0., 0., 0.)
                        next_request = time.monotonic()+request['retry_period_s']
                latest = self.stream.snapshot()
                if latest is not None and self.sender.send(latest.get('odometry')):
                    with self.lock:
                        self.sent += 1
                self.stop.wait(self.period)
        except Exception as error:
            with self.lock:
                self.failure = error

    def check(self):
        with self.lock:
            if self.failure is not None:
                raise RuntimeError('VINS to PX4 forwarding failed.') from self.failure
            return self.sent

    def close(self):
        self.stop.set()
        self.thread.join()
