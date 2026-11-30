"""真实动力学步进与在线曝光同步；不设置机体位姿，不合成传感器观测。"""

from bisect import bisect_left
import importlib
from threading import Condition
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .recording import gazebo_message_types, stamp_ns
from .synchronization import TruthSeries, _check_truth_header, _xyz
from .transport_requests import GazeboRequests


class LiveSimulation:
    def __init__(self, config, session, experiment, *, on_phase=None):
        self.config, self.session, self.experiment = config, session, experiment
        self.on_phase = on_phase or (lambda phase: None)
        self.node = importlib.import_module(config['transport_module']).Node()
        self.types = gazebo_message_types(config['messages_module'])
        self.requests = GazeboRequests(config['transport_module'], config['messages_module'], config['timeout_s'])
        self.control_type = getattr(importlib.import_module(config['messages_module'] + '.world_control_pb2'), 'WorldControl')
        self.boolean_type = getattr(importlib.import_module(config['messages_module'] + '.boolean_pb2'), 'Boolean')
        self.condition = Condition()
        self.statistics = None
        self.buffers = {name: {} for name in ('depth', 'odometry', 'acceleration')}
        self.camera_info = None
        self.callbacks = {}
        self.last_image_ns = None
        self.anchor_ns = None
        self.frame_index = 0
        self.exposures = []
        stats_type = getattr(importlib.import_module(config['messages_module'] + '.world_stats_pb2'), 'WorldStatistics')
        self.stats_topic = '/world/' + config['world_name'] + '/stats'
        def statistics_callback(message):
            with self.condition:
                self.statistics = message
                self.condition.notify_all()
        self.statistics_callback = statistics_callback
        self.node.subscribe(stats_type, self.stats_topic, statistics_callback)
        for name, topic in session['topics'].items():
            if name not in config.get('sensor_subscriptions', session['topics']):
                continue
            def callback(message, key=name):
                with self.condition:
                    if key == 'camera_info':
                        self.camera_info = message
                    else:
                        self.buffers[key][stamp_ns(message)] = message
                        # 批采可保留整段等待历史，实时执行只需要近期曝光。
                        rate = (experiment.timing.sample_rate_hz if key == 'depth'
                                else 1 / session['physics_step_s'])
                        limit = max(1, round(config.get('sensor_buffer_s', config['timeout_s']) * rate))
                        while len(self.buffers[key]) > limit:
                            self.buffers[key].pop(next(iter(self.buffers[key])))
                    self.condition.notify_all()
            self.callbacks[name] = callback
            if not self.node.subscribe(self.types[name], topic, callback):
                raise RuntimeError(f'无法订阅 {topic}')

    def control(self, *, paused, steps=0):
        self.on_phase('gazebo.control')
        result = self.requests.request('/world/' + self.config['world_name'] + '/control',
            self.control_type(pause=paused, multi_step=steps), self.boolean_type)
        if not result.data:
            raise RuntimeError('Gazebo 未接受世界步进请求。')

    def snapshot(self, *, latest=False):
        """只返回有真实位姿/加速度包围的曝光；缓存内容在同一锁内读取。"""
        with self.condition:
            common = sorted(self.buffers['odometry'].keys() & self.buffers['acceleration'].keys())
            images = sorted(self.buffers['depth'], reverse=latest)
            for stamp in images:
                if self.last_image_ns is not None and stamp <= self.last_image_ns:
                    continue
                index = bisect_left(common, stamp)
                if index == len(common) or (index == 0 and common[0] != stamp):
                    continue
                bracket = common[max(0, index - 1):index + 1]
                rows = []
                for key in bracket:
                    odom, accel = self.buffers['odometry'][key], self.buffers['acceleration'][key]
                    _check_truth_header(odom, self.config['body_frame'])
                    _check_truth_header(accel, self.config['body_frame'])
                    q = odom.pose.orientation
                    quaternion = [q.x, q.y, q.z, q.w]
                    rotation = Rotation.from_quat(quaternion)
                    rows.append((_xyz(odom.pose.position), quaternion,
                                 rotation.apply(_xyz(odom.twist.linear)), _xyz(accel),
                                 rotation.apply(_xyz(odom.twist.angular))))
                series = TruthSeries(bracket, *[np.asarray(column) for column in zip(*rows)], 0)
                state, error = series.at(stamp, self.experiment.timing.maximum_state_gap_s)
                if error:
                    raise RuntimeError(error)
                return self.buffers['depth'][stamp], stamp, state
        return None

    def observe(self, *, initialize=False):
        self.on_phase('sensors.synchronize')
        deadline = time.monotonic() + self.config['timeout_s']
        with self.condition:
            while (result := self.snapshot(latest=initialize)) is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    counts = {name: len(values) for name, values in self.buffers.items()}
                    raise TimeoutError(f'深度与状态未能同步：{counts}')
                self.condition.wait(remaining)
            image, stamp, state = result
            if initialize:
                self.anchor_ns, self.frame_index = stamp, 0
            expected = self.anchor_ns / 1e9 + self.frame_index * self.experiment.timing.sample_period_s
            self.exposures.append({'actual_s': stamp / 1e9, 'expected_s': expected,
                                   'latest_truth_s': max(self.buffers['odometry']) / 1e9})
            if abs(stamp / 1e9 - expected) > self.experiment.timing.maximum_camera_jitter_s:
                raise RuntimeError(f'连续曝光时间超限：实际 {stamp / 1e9}，预期 {expected}')
            self.last_image_ns = stamp
            self.frame_index += 1
            # 保留上一状态以供下一帧插值；已使用图像立即释放。
            for name, values in self.buffers.items():
                older = sorted(key for key in values if key <= stamp)
                for key in (older if name == 'depth' else older[:-1]):
                    del values[key]
            return image, stamp / 1e9, state

    def wait_until(self, predicate, message):
        self.on_phase('gazebo.wait_statistics')
        deadline = time.monotonic() + self.config['timeout_s']
        with self.condition:
            while not predicate():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(message)
                self.condition.wait(remaining)

    def start(self):
        """先确认暂停生效，再从未来曝光建立网格，排除自由运行结束时在途的旧图像。"""
        self.control(paused=True)
        self.wait_until(lambda: self.statistics is not None and self.statistics.paused,
                        '世界暂停状态未确认。')
        with self.condition:
            self.last_image_ns = max(self.buffers['odometry'])
        return self.advance(initialize=True)

    def advance(self, *, initialize=False):
        steps = round(self.experiment.timing.sample_period_s / self.session['physics_step_s'])
        with self.condition:
            start_ns = max(self.buffers['odometry'])
        # Gazebo duration_cast 将物理周期转换成整数纳秒，按同一规则核对完成时刻。
        end_ns = start_ns + steps * int(self.session['physics_step_s'] * 1e9)
        self.control(paused=True, steps=steps)
        self.wait_until(lambda: max(self.buffers['odometry']) >= end_ns,
                        'Gazebo 未完成请求的物理步。')
        return self.observe(initialize=initialize)

    def check_camera(self, camera):
        message, native = self.camera_info, camera['camera']
        expected = np.asarray([[native['fx'], 0, native['cx']], [0, native['fy'], native['cy']], [0, 0, 1]])
        if message is None or (message.height, message.width) != (native['height'], native['width']) or not np.allclose(
            np.asarray(message.intrinsics.k).reshape(3, 3), expected):
            raise RuntimeError('实时相机内参与模型相机资产不一致。')

    def close(self):
        self.on_phase('cleanup.sensor_subscriptions')
        for name in self.callbacks:
            self.node.unsubscribe(self.session['topics'][name])
        self.node.unsubscribe(self.stats_topic)
        self.on_phase('cleanup.transport_process')
        self.requests.close()

    def clear_episode(self):
        """回合重置保留订阅和世界时钟；新曝光重新建立 30 Hz 网格。"""
        with self.condition:
            self.buffers['depth'].clear()
            for name in ('odometry', 'acceleration'):
                values = self.buffers[name]
                if values:
                    latest = max(values)
                    self.buffers[name] = {latest: values[latest]}
            self.exposures.clear()
            self.last_image_ns, self.anchor_ns, self.frame_index = None, None, 0
