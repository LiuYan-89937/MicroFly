"""ROS 1 VINS-Fusion adapter; sensor samples arrive over a local TCP stream."""

import base64
import json
import socketserver
import subprocess
import threading
import time


def encode_batch(samples, *, binary_images):
    """Return a JSON header and optional lossless mono8 planes in sensor order."""
    entries, planes = [], []
    for sample in samples:
        if sample['kind'] != 'image':
            entries.append(sample)
            continue
        entry = sample.copy()
        data = entry.pop('data')
        if binary_images:
            entry['size_bytes'] = len(data)
            planes.append(data)
        else:
            entry['data'] = base64.b64encode(data).decode('ascii')
        entries.append(entry)
    return (json.dumps({'samples': entries}, separators=(',', ':')) + '\n').encode(), planes


def read_batch(header, stream):
    request = json.loads(header)
    for sample in request['samples']:
        if sample['kind'] != 'image':
            continue
        size = sample['width'] * sample['height']
        if size <= 0:
            raise ValueError('Invalid mono8 dimensions.')
        if 'size_bytes' in sample:
            if sample.pop('size_bytes') != size:
                raise ValueError('Raw plane length disagrees with mono8 dimensions.')
            data = stream.read(size)
        else:
            data = base64.b64decode(sample['data'], validate=True)
        if len(data) != size:
            raise ValueError('Incomplete mono8 plane.')
        sample['data'] = data
    return request


class VinsBridge:
    def __init__(self, config):
        import rospy
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, Imu
        self.config = config
        self.lock = threading.Lock()
        self.latest = None
        self.last_time_ns = -1
        self.velocity_frame = config.get('odometry_velocity_frame', 'world')
        if self.velocity_frame not in ('world', 'body'):
            raise ValueError('Odometry velocity frame must be world or body.')
        self.track = None
        self.delivery = None
        if config.get('record_bridge_odometry'):
            self.track = open('/vins_output/stamped_traj_estimate.txt', 'w', buffering=1)
            self.delivery = open('/vins_output/odometry_delivery.csv', 'w', buffering=1)
            self.delivery.write('sensor_ns,latest_input_ns,host_monotonic_ns\n')
        rospy.init_node('microfly_vins_bridge', disable_signals=True)
        rospy.set_param('/use_sim_time', True)
        self.clock = rospy.Publisher('/clock', Clock, queue_size=32)
        self.images = [rospy.Publisher(topic, Image, queue_size=32)
                       for topic in config['image_topics']]
        self.imu = rospy.Publisher(config['imu_topic'], Imu, queue_size=512)
        self.odometry = rospy.Subscriber(config['odometry_topic'], Odometry, self.receive,
                                         queue_size=32)
        self.process = subprocess.Popen([config['vins_executable'], config['vins_config']])

    def receive(self, message):
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        velocity = message.twist.twist.linear
        quaternion = [orientation.x, orientation.y, orientation.z, orientation.w]
        velocity_world = [velocity.x, velocity.y, velocity.z]
        if self.velocity_frame == 'body':
            from tf.transformations import quaternion_matrix
            velocity_world = (quaternion_matrix(quaternion)[:3, :3] @ velocity_world).tolist()
        stamp = message.header.stamp.to_nsec()
        with self.lock:
            self.latest = {
                'stamp_ns': stamp,
                'position': [position.x, position.y, position.z],
                'orientation_xyzw': quaternion,
                'velocity_world': velocity_world,
                'frame_id': message.header.frame_id,
            }
            if self.track is not None:
                pose = [*self.latest['position'], *quaternion]
                self.track.write(f'{stamp // 10**9}.{stamp % 10**9:09d} ' + ' '.join(map(str, pose)) + '\n')
                self.delivery.write(f'{stamp},{self.last_time_ns},{time.monotonic_ns()}\n')

    def update(self, request):
        import rospy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Image, Imu
        for sample in sorted(request['samples'], key=lambda item: item['stamp_ns']):
            stamp_ns = int(sample['stamp_ns'])
            if stamp_ns < self.last_time_ns:
                raise ValueError('Sensor timestamps must not move backwards.')
            self.last_time_ns = stamp_ns
            stamp = rospy.Time(stamp_ns // 1_000_000_000, stamp_ns % 1_000_000_000)
            self.clock.publish(Clock(clock=stamp))
            if sample['kind'] == 'imu':
                message = Imu()
                message.header.stamp = stamp
                message.header.frame_id = sample['frame_id']
                (message.angular_velocity.x, message.angular_velocity.y,
                 message.angular_velocity.z) = sample['angular_velocity']
                (message.linear_acceleration.x, message.linear_acceleration.y,
                 message.linear_acceleration.z) = sample['linear_acceleration']
                message.orientation_covariance[0] = -1
                self.imu.publish(message)
            elif sample['kind'] == 'image':
                image = Image()
                image.header.stamp = stamp
                image.header.frame_id = sample['frame_id']
                image.height, image.width = int(sample['height']), int(sample['width'])
                image.encoding, image.is_bigendian = 'mono8', False
                image.step = image.width
                image.data = sample['data']
                self.images[int(sample['camera_index'])].publish(image)
            else:
                raise ValueError('Unknown VINS sensor sample type.')
        with self.lock:
            latest = self.latest
        return {'alive': self.process.poll() is None, 'odometry': latest,
                'connections': {'imu': self.imu.get_num_connections(),
                                'images': [item.get_num_connections() for item in self.images]}}

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=self.config['shutdown_timeout_s'])
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        with self.lock:
            if self.track is not None:
                self.track.close()
                self.delivery.close()
                self.track = None


def main():
    import argparse
    import rosgraph

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as stream:
        config = json.load(stream)
    master = subprocess.Popen(['roscore'])
    bridge = None
    try:
        deadline = time.monotonic() + config['startup_timeout_s']
        while not rosgraph.is_master_online():
            if master.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('ROS master did not start.')
            time.sleep(.1)
        bridge = VinsBridge(config)

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.wfile.write(b'{"ready":true,"binary_images":true}\n')
                self.wfile.flush()
                for line in self.rfile:
                    response = bridge.update(read_batch(line, self.rfile))
                    self.wfile.write((json.dumps(response) + '\n').encode())
                    self.wfile.flush()

        with socketserver.TCPServer(('0.0.0.0', config['port']), Handler) as server:
            server.serve_forever()
    finally:
        if bridge is not None:
            bridge.close()
        master.terminate()
        master.wait()


if __name__ == '__main__':
    main()
