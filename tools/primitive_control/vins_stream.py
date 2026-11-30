"""Synchronize Gazebo stereo/IMU samples for the local VINS ROS adapter."""

from collections import deque
import gzip
import importlib
import json
import math
import socket
import threading

from PIL import Image

from tools.primitive_control.baselines.vins_bridge import encode_batch


def _stamp_ns(message):
    if not message.HasField('header') or not message.header.HasField('stamp'):
        raise ValueError('Sensor samples must include their simulation timestamp.')
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nsec


def imu_sample(message, stamp, frame):
    angular, acceleration = message.angular_velocity, message.linear_acceleration
    return {'kind': 'imu', 'stamp_ns': stamp, 'frame_id': frame,
            'angular_velocity': [angular.x, angular.y, angular.z],
            'linear_acceleration': [acceleration.x, acceleration.y, acceleration.z]}


def nearest_imu(history, stamp_s):
    target = round(stamp_s * 1e9)
    after = None
    for sample in reversed(history):
        if sample['stamp_ns'] <= target:
            if after is None or target - sample['stamp_ns'] <= after['stamp_ns'] - target:
                return sample
            return after
        after = sample
    return after


class NativeImuStream:
    """Read the same camera-rig IMU without a stereo odometry frontend."""

    def __init__(self, sensor):
        self.history = deque(maxlen=sensor['max_buffered_samples'])
        self.lock = threading.Lock()
        self.frame = sensor['frame_ids'][2]
        self.topic = sensor['imu_topic']
        self.node = importlib.import_module(sensor['transport_module']).Node()
        imu_type = importlib.import_module(sensor['messages_module'] + '.imu_pb2').IMU
        if not self.node.subscribe(imu_type, self.topic, self.receive):
            raise RuntimeError(f'Cannot subscribe to IMU {self.topic}.')

    def receive(self, message):
        value = imu_sample(message, _stamp_ns(message), self.frame)
        with self.lock:
            self.history.append(value)

    def imu_at(self, stamp_s):
        with self.lock:
            return nearest_imu(self.history, stamp_s)

    def snapshot(self):
        with self.lock:
            return {'latest_imu': self.history[-1]} if self.history else None

    def close(self):
        self.node.unsubscribe(self.topic)


class VinsBridgeClient:
    """Exchange a serialized sensor batch for the bridge's latest output."""

    def __init__(self, host, port, timeout_s):
        self.connection = socket.create_connection((host, port), timeout=timeout_s)
        self.stream = self.connection.makefile('rwb')
        try:
            greeting = self.stream.readline()
            if not greeting:
                raise ConnectionRefusedError('VINS bridge listener is still starting.')
            capabilities = json.loads(greeting)
            if not capabilities.get('ready'):
                raise RuntimeError('VINS bridge did not report readiness.')
            self.binary_images = bool(capabilities.get('binary_images'))
        except BaseException:
            self.close()
            raise

    def exchange(self, request, planes=()):
        self.stream.write(b''.join((request, *planes)) if planes else request)
        self.stream.flush()
        line = self.stream.readline()
        if not line:
            raise RuntimeError('VINS bridge closed the connection.')
        result = json.loads(line)
        if not result['alive']:
            raise RuntimeError('VINS-Fusion stopped; inspect the container logs.')
        return result

    def close(self):
        try:
            self.stream.close()
        finally:
            self.connection.close()


class StationaryImuGate:
    """Wait for a continuous IMU-only stationary interval before VINS starts."""

    def __init__(self, *, transport_module, messages_module, topic, gravity_mps2,
                 acceleration_tolerance_mps2, gyro_tolerance_rps, duration_s):
        values = (gravity_mps2, acceleration_tolerance_mps2, gyro_tolerance_rps, duration_s)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError('IMU stability limits and duration must be positive and finite.')
        self.gravity, self.accel_tolerance, self.gyro_tolerance, self.duration = values
        self.lock = threading.Lock()
        self.samples = deque()
        self.node = importlib.import_module(transport_module).Node()
        imu_type = importlib.import_module(messages_module + '.imu_pb2').IMU
        self.topic = topic
        if not self.node.subscribe(imu_type, topic, self._receive):
            raise RuntimeError(f'Cannot subscribe to Gazebo sensor topic {topic}.')

    def _receive(self, message):
        stamp = _stamp_ns(message)
        a, w = message.linear_acceleration, message.angular_velocity
        acc = math.sqrt(a.x*a.x + a.y*a.y + a.z*a.z)
        gyro = math.sqrt(w.x*w.x + w.y*w.y + w.z*w.z)
        with self.lock:
            if self.samples and stamp <= self.samples[-1][0]:
                self.samples.clear()
            self.samples.append((stamp, acc, gyro))
            while self.samples and stamp-self.samples[0][0] > self.duration*1e9:
                self.samples.popleft()

    def ready(self):
        with self.lock:
            if len(self.samples) < 2:
                return False
            elapsed = (self.samples[-1][0]-self.samples[0][0])/1e9
            # Sampling period quantizes the available window at its beginning.
            period = (self.samples[-1][0]-self.samples[0][0])/(len(self.samples)-1)/1e9
            return (elapsed+period >= self.duration and all(
                abs(acc-self.gravity) <= self.accel_tolerance and gyro <= self.gyro_tolerance
                for _, acc, gyro in self.samples))

    def close(self):
        self.node.unsubscribe(self.topic)


class SimulationClock:
    """Read Gazebo's shared simulation clock without using ground-truth pose."""

    def __init__(self, *, transport_module, messages_module, topic):
        self.lock = threading.Lock()
        self.stamp_ns = None
        self.topic = topic
        self.node = importlib.import_module(transport_module).Node()
        clock_type = importlib.import_module(messages_module + '.clock_pb2').Clock
        if not self.node.subscribe(clock_type, topic, self._receive):
            raise RuntimeError(f'Cannot subscribe to simulation clock {topic}.')

    def _receive(self, message):
        if not message.HasField('sim'):
            return
        stamp = message.sim.sec*1_000_000_000 + message.sim.nsec
        with self.lock:
            self.stamp_ns = stamp

    def now_ns(self):
        with self.lock:
            return self.stamp_ns

    def close(self):
        self.node.unsubscribe(self.topic)


class VinsSensorStream:
    """Forward real Gazebo sensor messages in simulation-time order.

    The supplied IMU topic identifies the sensor stream explicitly. When it is
    the Gazebo IMU sensor, it is not the MAVROS /imu/data message from a real
    flight controller; that distinction is preserved in the result metadata.
    """

    def __init__(self, *, transport_module, messages_module, image_topics,
                 imu_topic, frame_ids, sensor_source, host, port, timeout_s,
                 max_buffered_samples, request_log=None, image_transport='json'):
        if image_transport not in ('json', 'binary'):
            raise ValueError('VINS image transport must be json or binary.')
        if len(image_topics) != 2 or len(frame_ids) != 3:
            raise ValueError('Two image topics and three frame IDs are required.')
        if max_buffered_samples < 1:
            raise ValueError('The sensor buffer must be bounded and non-empty.')
        self.topics = [*image_topics, imu_topic]
        if len(set(self.topics)) != len(self.topics):
            raise ValueError('Stereo and IMU topics must be distinct.')
        self.frame_ids, self.sensor_source = frame_ids, sensor_source
        self.limit = max_buffered_samples
        self.lock = threading.Lock()
        self.pending = [[], [], []]
        self.latest = [None, None, None]
        self.latest_imu = None
        self.imu_history = deque(maxlen=self.limit)
        self.failure = None
        self.node = importlib.import_module(transport_module).Node()
        image_type = importlib.import_module(messages_module + '.image_pb2').Image
        imu_type = importlib.import_module(messages_module + '.imu_pb2').IMU
        self.mono_format = image_type.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_name['L_INT8'].number
        self.rgb_format = image_type.DESCRIPTOR.fields_by_name['pixel_format_type'].enum_type.values_by_name['RGB_INT8'].number
        self.callbacks = []
        self.bridge = None
        self.request_log = None
        try:
            for index, topic in enumerate(self.topics):
                def receive(message, channel=index):
                    try:
                        self._receive(channel, message)
                    except Exception as error:
                        with self.lock:
                            self.failure = error
                self.callbacks.append(receive)
                if not self.node.subscribe(image_type if index < 2 else imu_type, topic, receive):
                    raise RuntimeError(f'Cannot subscribe to Gazebo sensor topic {topic}.')
            self.bridge = VinsBridgeClient(host, port, timeout_s)
            self.binary_images = image_transport == 'binary' and self.bridge.binary_images
            if request_log is not None:
                self.request_log = gzip.open(request_log, 'xb', compresslevel=1)
        except BaseException:
            self.close()
            raise

    def _receive(self, channel, message):
        stamp = _stamp_ns(message)
        if channel < 2:
            pixels = self.mono8(message)
            sample = {'kind': 'image', 'stamp_ns': stamp, 'frame_id': self.frame_ids[channel],
                      'camera_index': channel, 'width': message.width, 'height': message.height,
                      'data': pixels}
        else:
            sample = imu_sample(message, stamp, self.frame_ids[channel])
        with self.lock:
            previous = self.latest[channel]
            if previous is not None and stamp <= previous:
                raise ValueError(f'Non-increasing sensor time on {self.topics[channel]}.')
            self.pending[channel].append(sample)
            self.latest[channel] = stamp
            if channel == 2:
                self.latest_imu = sample
                self.imu_history.append(sample)
            if sum(map(len, self.pending)) > self.limit:
                raise BufferError('VINS sensor buffer overflow; samples cannot be discarded silently.')

    def imu_at(self, stamp_s):
        with self.lock:
            return nearest_imu(self.imu_history, stamp_s)

    def mono8(self, message):
        """Convert Gazebo mono or RGB frames to ROS mono8 with the real stride."""
        if message.pixel_format_type == self.mono_format:
            mode, channels = 'L', 1
        elif message.pixel_format_type == self.rgb_format:
            mode, channels = 'RGB', 3
        else:
            raise ValueError('VINS stereo frames must be L8 or RGB8.')
        raw = bytes(message.data)
        if message.step < message.width*channels or len(raw) != message.step*message.height:
            raise ValueError('Gazebo image payload does not match its stride and height.')
        if mode == 'L' and message.step == message.width:
            return raw
        image = Image.frombytes(mode, (message.width, message.height), raw,
                                'raw', mode, message.step, 1)
        return image.convert('L').tobytes()

    def advance(self):
        with self.lock:
            if self.failure is not None:
                raise RuntimeError('VINS sensor stream failed.') from self.failure
            watermark = min(self.latest) if all(item is not None for item in self.latest) else None
            samples = []
            if watermark is not None:
                for channel in range(len(self.pending)):
                    selected = [item for item in self.pending[channel] if item['stamp_ns'] <= watermark]
                    self.pending[channel] = [item for item in self.pending[channel] if item['stamp_ns'] > watermark]
                    samples.extend(selected)
            latest_imu = None if self.latest_imu is None else dict(self.latest_imu)
        request, planes = encode_batch(samples, binary_images=self.binary_images)
        result = self.bridge.exchange(request, planes)
        if self.request_log is not None and samples:
            recorded = encode_batch(samples, binary_images=False)[0] if planes else request
            self.request_log.write(recorded)
        result['sensor_source'] = self.sensor_source
        result['samples_forwarded'] = len(samples)
        result['latest_imu'] = latest_imu
        return result

    def close(self):
        for topic in getattr(self, 'topics', []):
            self.node.unsubscribe(topic)
        if self.bridge is not None:
            self.bridge.close()
            self.bridge = None
        if self.request_log is not None:
            self.request_log.close()
            self.request_log = None


class BackgroundVinsStream:
    """Keep estimator input active during PX4 startup, takeoff, and flight."""

    def __init__(self, stream, *, poll_period_s):
        if poll_period_s <= 0:
            raise ValueError('Polling period must be positive.')
        self.stream, self.period = stream, poll_period_s
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest, self.failure = None, None
        self.thread = threading.Thread(target=self._run, name='vins-sensor-stream')
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                result = self.stream.advance()
                with self.lock:
                    self.latest = result
                self.stop.wait(self.period)
        except Exception as error:
            with self.lock:
                self.failure = error

    def snapshot(self):
        with self.lock:
            if self.failure is not None:
                raise RuntimeError('Background VINS sensor stream failed.') from self.failure
            return None if self.latest is None else dict(self.latest)

    def imu_at(self, stamp_s):
        return self.stream.imu_at(stamp_s)

    def close(self):
        self.stop.set()
        self.thread.join()
        self.stream.close()
