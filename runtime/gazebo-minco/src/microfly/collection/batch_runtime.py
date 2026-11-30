"""批量任务的进程生命周期和阶段断点；不包含场景、飞行或专家算法。"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
from threading import Event
import time
import traceback

from ..artifacts import save_json


class BatchInterrupted(Exception):
    """用户停止批量任务，保留已完成的阶段与正在搜索的逐帧断点。"""


class StageFailed(Exception):
    """某个阶段失败，原因和完整日志保存在该阶段目录。"""


class Processes:
    def __init__(self, *, environment: dict, poll_s: float, stop_timeout_s: float):
        self.environment = {**os.environ, **environment}
        self.poll_s, self.stop_timeout_s = poll_s, stop_timeout_s
        self.stopping = Event()

    def check_running(self):
        if self.stopping.is_set():
            raise BatchInterrupted("批量任务收到停止请求。")

    def stop(self, process, *, on_phase=None, stop_signal=signal.SIGINT):
        began, forced = time.monotonic(), False
        if process.poll() is None:
            if on_phase is not None:
                on_phase('graceful_stop')
            try:
                os.killpg(process.pid, stop_signal)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=self.stop_timeout_s)
            except subprocess.TimeoutExpired:
                forced = True
                if on_phase is not None:
                    on_phase('forced_stop')
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=self.stop_timeout_s)
        return {'pid': process.pid, 'returncode': process.returncode, 'forced': forced,
                'stop_elapsed_s': time.monotonic() - began, 'finished_unix_s': time.time()}

    @contextmanager
    def start(self, command, log_path: Path, *, environment=None, on_phase=None,
              stop_signal=signal.SIGINT):
        self.check_running()
        command = [str(value) for value in command]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(log_path.with_suffix(".command.json"), command)
        with log_path.open("a", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, env={**self.environment, **(environment or {})}, start_new_session=True)
            try:
                save_json(log_path.with_suffix(".process.json"), {"pid": process.pid, "started_unix_s": time.time()})
                yield process
            finally:
                result = self.stop(process, on_phase=on_phase, stop_signal=stop_signal)
                save_json(log_path.with_suffix('.exit.json'), result)

    def run(self, command, log_path: Path, *, environment=None, companions=()):
        with self.start(command, log_path, environment=environment) as process:
            while process.poll() is None:
                self.check_running()
                if any(item.poll() is not None for item in companions):
                    raise StageFailed("仿真或 PX4 提前退出，请查看同目录日志。")
                try:
                    process.wait(timeout=self.poll_s)
                except subprocess.TimeoutExpired:
                    pass
            if process.returncode:
                raise StageFailed(f"命令退出码 {process.returncode}，日志：{log_path}")


class Stages:
    """完成的阶段直接复用；失败保留现场，只有显式 retry_failed 才重新尝试。"""

    def __init__(self, *, retry_failed: bool, processes: Processes):
        self.retry_failed, self.processes = retry_failed, processes

    def run(self, directory: Path, operation, *, resumable=False) -> dict:
        self.processes.check_running()
        directory.mkdir(parents=True, exist_ok=True)
        state_path = directory / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state.get("status") == "complete":
            return state["result"]
        if state.get("status") == "failed" and not self.retry_failed:
            raise StageFailed(f"已有失败阶段：{directory}；重试时显式使用 --retry-failed。")
        if resumable and state.get("attempt"):
            attempt = Path(state["attempt"])
        else:
            attempt = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1}"
            attempt.mkdir()
        state.update(status="running", attempt=str(attempt), started_unix_s=time.time())
        save_json(state_path, state)
        try:
            result = operation(attempt / "data", attempt / "command.log")
        except BaseException as error:
            status = "interrupted" if isinstance(error, (BatchInterrupted, KeyboardInterrupt)) else "failed"
            state.update(status=status, error=f"{type(error).__name__}: {error}", finished_unix_s=time.time())
            save_json(attempt / "error.json", {"error": state["error"], "traceback": traceback.format_exc()})
            save_json(state_path, state)
            raise
        state.update(status="complete", result=result, finished_unix_s=time.time())
        state.pop("error", None)
        save_json(state_path, state)
        return result


def cli(module: str, command: str | None = None, **options) -> list[str]:
    """复用现有命令入口，参数保持结构化，禁止通过 shell 拼接命令。"""
    import sys
    arguments = [sys.executable, "-u", "-m", module]
    if command:
        arguments.append(command)
    for name, value in options.items():
        if value is None or value is False:
            continue
        arguments.append("--" + name.replace("_", "-"))
        if value is not True:
            arguments.extend(str(item) for item in value) if isinstance(value, (tuple, list)) else arguments.append(str(value))
    return arguments
