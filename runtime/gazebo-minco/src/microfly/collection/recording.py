"""Gazebo Transport 原始流记录；SQLite 保留消息、仿真时间与接收顺序。"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib
import json
from math import isfinite
import os
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import sys
from threading import Event, Lock
import time
import zlib

from ..artifacts import save_json


@dataclass(frozen=True)
class CaptureConfig:
    topics: dict[str, str]
    transport_module: str
    messages_module: str
    queue_capacity: int
    maximum_wall_silence_s: float
    duration_s: float

    def __post_init__(self) -> None:
        if set(self.topics) != {"depth", "camera_info", "odometry", "acceleration"} or not all(self.topics.values()):
            raise ValueError("采集须明确提供深度、相机标定、真值里程计和加速度四个话题。")
        if self.queue_capacity <= 0 or any(not isfinite(value) or value <= 0 for value in (
            self.maximum_wall_silence_s, self.duration_s,
        )):
            raise ValueError("采集队列容量、墙钟无数据超时和仿真记录时长须显式提供正值。")


def gazebo_message_types(module: str) -> dict:
    return {name: getattr(importlib.import_module(f"{module}.{file}"), symbol) for name, file, symbol in (
        ("depth", "image_pb2", "Image"), ("camera_info", "camera_info_pb2", "CameraInfo"),
        ("odometry", "odometry_pb2", "Odometry"), ("acceleration", "vector3d_pb2", "Vector3d"),
    )}


def stamp_ns(message) -> int:
    if not message.HasField("header") or not message.header.HasField("stamp"):
        raise ValueError("采集消息缺少仿真时间，不能用接收墙钟代替。")
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nsec


class CaptureControl:
    """控制器与记录器交换仿真时间，不用启动线程的墙钟时刻猜测图像起点。"""

    def __init__(self):
        self._lock = Lock()
        self._first_depth_ns = None
        self._finish = None

    def observe_depth(self, timestamp_ns: int):
        with self._lock:
            if self._first_depth_ns is None:
                self._first_depth_ns = timestamp_ns

    def finish_at(self, timestamp_ns: int, reason: str):
        with self._lock:
            if self._finish is None:
                self._finish = (timestamp_ns, reason)

    def snapshot(self):
        with self._lock:
            return self._first_depth_ns, self._finish


class RawRecording:
    """在数据盘顺序写入无损压缩消息，完成后建立索引并发布数据库。

    每条记录都是新增页，一段采集使用一个事务；无需将全部图像先写 WAL
    再复制回主库。临时文件与最终文件位于同一目录，不占用其他磁盘。
    """

    def __init__(self, folder: Path, metadata: dict, *, maximum_pending: int) -> None:
        folder.mkdir(parents=True, exist_ok=False)
        self.folder = folder
        self.database = folder / ".raw.sqlite3.recording"
        self.payload_bytes = self.encoded_bytes = 0
        self.encode_wall_s = 0.
        self.maximum_pending = maximum_pending
        self.pending = deque()
        self.peak_encoding_queue = 0
        self.connection = sqlite3.connect(self.database)
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.connection.execute("CREATE TABLE messages (sequence INTEGER PRIMARY KEY, channel TEXT NOT NULL, "
                                "sim_time_ns INTEGER NOT NULL, received_time_ns INTEGER NOT NULL, payload BLOB NOT NULL)")
        for key, value in {**metadata, "schema_version": 2, "payload_codec": "zlib"}.items():
            self.connection.execute("INSERT INTO metadata VALUES (?,?)", (key, json.dumps(value, ensure_ascii=False, allow_nan=False)))
        self.connection.commit()
        # zlib 在编码时释放 GIL；线程只编码，SQLite 始终由当前单线程顺序写入。
        # 使用标准线程池按机器选择并发数，未完成任务数量沿用采集队列上限。
        self.encoder = ThreadPoolExecutor(thread_name_prefix="microfly-recording")

    @staticmethod
    def _encode(payload: bytes) -> tuple[bytes, float]:
        started = time.monotonic()
        encoded = zlib.compress(payload, level=zlib.Z_BEST_SPEED)
        return encoded, time.monotonic() - started

    def _write_next(self) -> None:
        channel, simulated_ns, received_ns, future = self.pending[0]
        encoded, elapsed = future.result()
        self.encode_wall_s += elapsed
        self.encoded_bytes += len(encoded)
        self.connection.execute("INSERT INTO messages(channel,sim_time_ns,received_time_ns,payload) VALUES (?,?,?,?)",
                                (channel, simulated_ns, received_ns, encoded))
        self.pending.popleft()

    def append(self, channel: str, simulated_ns: int, received_ns: int, payload: bytes) -> None:
        if len(self.pending) >= self.maximum_pending:
            self._write_next()
        self.payload_bytes += len(payload)
        self.pending.append((channel, simulated_ns, received_ns, self.encoder.submit(self._encode, payload)))
        self.peak_encoding_queue = max(self.peak_encoding_queue, len(self.pending))
        while self.pending and self.pending[0][-1].done():
            self._write_next()

    def close(self, report: dict) -> None:
        started = time.monotonic()
        try:
            while self.pending:
                self._write_next()
        finally:
            self.encoder.shutdown(wait=True)
        # 接收阶段仅追加数据，查询索引留到订阅结束后一次生成。
        self.connection.execute("CREATE INDEX message_channel_time ON messages(channel,sim_time_ns)")
        self.connection.commit()
        self.connection.close()
        os.replace(self.database, self.folder / "raw.sqlite3")
        report.update(finalize_wall_s=time.monotonic() - started, encode_wall_s=self.encode_wall_s,
                      payload_bytes=self.payload_bytes, encoded_bytes=self.encoded_bytes,
                      peak_encoding_queue=self.peak_encoding_queue,
                      recording_bytes=(self.folder / "raw.sqlite3").stat().st_size)
        save_json(self.folder / "capture.json", report)


def capture(config: CaptureConfig, output: Path, metadata: dict, *, stop: Event | None = None,
            control: CaptureControl | None = None) -> dict:
    """只记录已运行仿真的实际消息；不解锁飞机，不启动世界，不发送运动指令。"""
    types = gazebo_message_types(config.messages_module)
    node = importlib.import_module(config.transport_module).Node()
    messages = Queue(maxsize=config.queue_capacity)
    failed, external_stop = Event(), stop if stop is not None else Event()
    failures, subscriptions, callbacks = [], [], []
    last_seen, last_received, counts = {}, {}, {name: 0 for name in types}
    first_depth_ns = None
    finish_depth_ns = None
    started = time.monotonic()
    write_wall_s, peak_queue_size = 0., 0
    reason, detail = "external_stop", None
    recording = RawRecording(output, {**metadata, "topics": config.topics,
                             "transport_module": config.transport_module, "messages_module": config.messages_module,
                             "byteorder": sys.byteorder, "source": "gazebo_ground_truth",
                             "capture_duration_s": config.duration_s, "queue_capacity": config.queue_capacity},
                             maximum_pending=config.queue_capacity)

    def callback_for(channel):
        def receive(message):
            if failed.is_set():
                return
            try:
                messages.put_nowait((channel, stamp_ns(message), time.monotonic_ns(), message.SerializeToString()))
            except Exception as error:
                failures.append(f"{channel}: {type(error).__name__}: {error}")
                failed.set()
        return receive

    try:
        for channel, message_type in types.items():
            callback = callback_for(channel)
            callbacks.append(callback)  # 持有回调引用直到取消订阅。
            if not node.subscribe(message_type, config.topics[channel], callback):
                raise RuntimeError(f"Gazebo 话题订阅失败：{config.topics[channel]}")
            subscriptions.append(config.topics[channel])
        while not external_stop.is_set():
            if failed.is_set():
                reason, detail = "capture_error", failures
                break
            now = time.monotonic()
            stale = [name for name in types if now - last_received.get(name, started) > config.maximum_wall_silence_s]
            if stale:
                reason, detail = "wall_clock_silence", stale
                break
            remaining = min(config.maximum_wall_silence_s - (now - last_received.get(name, started)) for name in types)
            try:
                channel, simulated_ns, received_ns, payload = messages.get(timeout=max(remaining, 0))
            except Empty:
                continue
            # 同话题时间回退表示世界重置；结束该任务，禁止混成同一条训练轨迹。
            if channel in last_seen and simulated_ns < last_seen[channel]:
                reason, detail = "simulation_time_reset", channel
                break
            if finish_depth_ns is not None and channel == "depth":
                continue
            write_started = time.monotonic()
            recording.append(channel, simulated_ns, received_ns, payload)
            write_wall_s += time.monotonic() - write_started
            peak_queue_size = max(peak_queue_size, messages.qsize())
            last_seen[channel], last_received[channel] = simulated_ns, received_ns / 1e9
            counts[channel] += 1
            if channel == "depth":
                if first_depth_ns is None:
                    first_depth_ns = simulated_ns
                if control is not None:
                    control.observe_depth(simulated_ns)
                requested = control.snapshot()[1] if control is not None else None
                if requested is not None and simulated_ns >= requested[0]:
                    finish_depth_ns, reason = simulated_ns, requested[1]
                elif (simulated_ns - first_depth_ns) / 1e9 >= config.duration_s:
                    finish_depth_ns = simulated_ns
                    reason = "duration_reached"
            # 停止接收新图像后，等末帧的状态与标定到齐，保留完整的插值边界。
            if finish_depth_ns is not None and all(last_seen.get(name, -1) >= finish_depth_ns
                    for name in ("odometry", "acceleration", "camera_info")):
                break
    except KeyboardInterrupt:
        reason = "keyboard_interrupt"
    except Exception as error:
        reason, detail = "capture_error", f"{type(error).__name__}: {error}"
        raise
    finally:
        for topic in subscriptions:
            node.unsubscribe(topic)
        report = {"reason": reason, "detail": detail, "counts": counts,
                  "first_depth_ns": first_depth_ns, "last_simulation_time_ns": last_seen,
                  "elapsed_wall_s": time.monotonic() - started, "write_wall_s": write_wall_s,
                  "peak_queue_size": peak_queue_size}
        recording.close(report)
    return report


def open_recording(path: Path) -> tuple[sqlite3.Connection, dict]:
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    metadata = {key: json.loads(value) for key, value in connection.execute("SELECT key,value FROM metadata")}
    if metadata["schema_version"] not in (1, 2) or metadata["source"] != "gazebo_ground_truth" or (
        metadata["schema_version"] == 2 and metadata.get("payload_codec") != "zlib"
    ):
        connection.close()
        raise ValueError("原始记录的版本或状态来源不受支持。")
    return connection, metadata


def recorded_messages(connection: sqlite3.Connection, channel: str, message_type):
    """读取原始 protobuf；兼容既有未压缩记录，压缩不会改变浮点图像字节。"""
    version = json.loads(connection.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0])
    for timestamp, payload in connection.execute(
        "SELECT sim_time_ns,payload FROM messages WHERE channel=? ORDER BY sequence", (channel,),
    ):
        message = message_type()
        message.ParseFromString(zlib.decompress(payload) if version == 2 else payload)
        if stamp_ns(message) != timestamp:
            raise ValueError("原始消息的仿真时间与数据库索引不一致。")
        yield timestamp, message
