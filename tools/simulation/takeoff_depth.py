"""Advance the takeoff depth sensor at the policy cadence, optionally recording its frames."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from threading import Event

import numpy as np

from tools.simulation.flight import measured_depth


class TakeoffDepth:
    def __init__(self, folder, live, policy, period_s, start_ns):
        self.folder, self.live, self.policy = folder, live, policy
        self.period_ns = round(period_s * 1e9)
        self.start_ns = start_ns
        self.last_stamp_ns = -1
        self.stop = Event()

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = self.pool.submit(self.record)
        return self

    def __exit__(self, kind, error, traceback):
        self.stop.set()
        with self.live.condition:
            self.live.condition.notify_all()
        self.pool.shutdown(wait=True)
        self.future.result()

    def record(self):
        live = self.live
        next_ns = self.start_ns
        def ready():
            images = live.buffers['depth']
            return self.stop.is_set() or (images and next(reversed(images)) >= next_ns)

        with ExitStack() as files:
            if self.folder is not None:
                stream = files.enter_context((self.folder / 'takeoff-depth.npyseq').open('wb'))
                index = files.enter_context((self.folder / 'takeoff-depth.jsonl').open('w'))
            while not self.stop.is_set():
                with live.condition:
                    live.condition.wait_for(ready)
                    if self.stop.is_set():
                        break
                    images = live.buffers['depth']
                    stamp_ns = next(t for t in images if t >= next_ns)
                    message = images[stamp_ns]
                stamp = stamp_ns / 1e9
                depth = measured_depth(self.policy.decoder, self.policy.disturbance,
                                       self.policy.encoding, message, stamp)
                if self.folder is not None:
                    offset = stream.tell()
                    np.save(stream, depth, allow_pickle=False)
                    index.write(json.dumps(dict(t=stamp, depth_offset=offset)) + '\n')
                self.last_stamp_ns = stamp_ns
                next_ns = self.start_ns + ((stamp_ns-self.start_ns)//self.period_ns+1)*self.period_ns
