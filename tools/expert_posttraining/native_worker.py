"""Preload native imports in a forkserver; isolate every planning request's RNG state."""
from contextlib import redirect_stderr, redirect_stdout
import multiprocessing
from multiprocessing.connection import Connection
from multiprocessing.util import Finalize
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback


class NativeWorker:
    def __init__(self, command, environment, log):
        self.channel, child = multiprocessing.Pipe()
        try:
            fd = child.fileno()
            self.process = subprocess.Popen([command[0], '-u', __file__, str(fd)], env=environment,
                        start_new_session=True, pass_fds=(fd,), stdout=log, stderr=subprocess.STDOUT)
        finally:
            child.close()
        self.finalize = Finalize(self, self.close, exitpriority=10)

    def close(self):
        self.channel.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()

    def execute(self, manifest, timeout, *, sync_outputs=True):
        self.channel.send((str(manifest), sync_outputs))
        if not self.channel.poll(timeout):
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
            raise subprocess.TimeoutExpired(self.process.args, timeout)
        error = self.channel.recv()
        if error is not None:
            raise RuntimeError(error)


_worker = None
_identity = None


def run_preloaded_batch(command, environment, log, manifest, timeout, *, sync_outputs=True):
    global _worker, _identity
    identity = (tuple(command), environment['PYTHONPATH'])
    launch = _worker is None or _identity != identity or _worker.process.poll() is not None
    if launch:
        if _worker is not None:
            _worker.finalize()
        _worker = NativeWorker(command, environment, log)
        _identity = identity
    _worker.execute(manifest, timeout, sync_outputs=sync_outputs)
    return int(launch)


def execute_manifest(manifest, sync_outputs=True):
    from minco_route_task import run_batch
    with (Path(manifest).parent/'planning-batch.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
        try:
            if sync_outputs:
                run_batch(manifest)
            else:
                run_batch(manifest, sync_outputs=False)
        except Exception:
            traceback.print_exc(file=log)
            raise


def serve(fd):
    context = multiprocessing.get_context('forkserver')
    context.set_forkserver_preload(['minco_route_task'])
    with Connection(fd) as channel:
        while True:
            try:
                request = channel.recv()
            except EOFError:
                return
            # Collectors already running when this worker is replaced send a path.
            manifest, sync_outputs = (request, True) if isinstance(request, str) else request
            child = context.Process(target=execute_manifest, args=(manifest, sync_outputs))
            child.start()
            child.join()
            code = child.exitcode
            child.close()
            channel.send(None if code == 0 else f'Native planner exited {code}. See {Path(manifest).parent}/planning-batch.log')


if __name__ == '__main__':
    serve(int(sys.argv[1]))
