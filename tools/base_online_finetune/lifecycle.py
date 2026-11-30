"""Graceful stopping at a complete optimizer/checkpoint boundary."""
from contextlib import contextmanager
import signal


@contextmanager
def stop_request():
    state = {'requested': False}
    previous = {}

    def handler(signum, frame):
        state['requested'] = True

    for number in (signal.SIGINT, signal.SIGTERM):
        previous[number] = signal.signal(number, handler)
    try:
        yield state
    finally:
        for number, callback in previous.items():
            signal.signal(number, callback)
