"""Match exposure times to actual buffered MAVLink samples in the SITL time domain."""
from collections import deque

import numpy as np


class HorizontalVelocityIntegral:
    """Displacement in local N/E from all timestamped PX4 velocity packets, in metres."""

    def __init__(self, link):
        self.link = link
        self.positions = {}
        self.previous_velocity = None
        self.last_ms = None
        self.distance = np.zeros(2)
        link.link.message_hooks.append(self.received)
        initial = link.messages.get('LOCAL_POSITION_NED')
        if initial is not None:
            self.received(None, initial)

    def received(self, connection, message):
        if message.get_type() != 'LOCAL_POSITION_NED' or message.get_srcSystem() != self.link.args.target_system:
            return
        stamp = int(message.time_boot_ms)
        if self.last_ms is not None and stamp <= self.last_ms:
            return
        velocity = np.array([message.vx, message.vy])
        if self.previous_velocity is not None:
            self.distance = self.distance + (velocity + self.previous_velocity) * ((stamp - self.last_ms) / 2000.)
        self.positions[stamp] = self.distance
        self.previous_velocity = velocity
        self.last_ms = stamp

    def lateral_from_launch(self, launch_stamp_ms, left_local_ne):
        origin = self.positions[launch_stamp_ms]
        def at(stamp_s):
            displacement = self.positions[round(stamp_s * 1000)] - origin
            return float(displacement @ left_local_ne)
        return at

    def close(self):
        self.link.link.message_hooks.remove(self.received)


class ExposureTelemetry:
    def __init__(self, link, history_s):
        self.history_s=history_s
        self.target=link.args.target_system
        self.samples={kind:deque() for kind in ("LOCAL_POSITION_NED","ATTITUDE")}
        link.link.message_hooks.append(self.received)

    def received(self, connection, message):
        kind=message.get_type()
        if kind not in self.samples or message.get_srcSystem()!=self.target:
            return
        queue=self.samples[kind]
        stamp=message.time_boot_ms/1000.
        queue.append((stamp,message))
        while queue and queue[0][0]<stamp-self.history_s:
            queue.popleft()

    def nearest(self, kind, time_s):
        samples=self.samples[kind]
        return min(samples,key=lambda item: abs(item[0]-time_s))[1] if samples else None
