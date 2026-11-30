"""Feature-cache condition names and the shared training-writer lock."""
from contextlib import contextmanager
import fcntl
CONDITIONS = ('velocity', 'acceleration', 'goal_relative', 'desired_speed')


@contextmanager
def training_lock(output):
    # Same process-owned lock contract as the established trainer.
    with (output/'training.lock').open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
