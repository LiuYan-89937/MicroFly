"""文件元数据与原子写入；不计算文件或数据哈希。"""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


_map_directory = ContextVar("map_artifact_directory", default=None)


def map_will_sync(path):
    directory = _map_directory.get()
    return directory is not None and Path(path).absolute().is_relative_to(directory)


@contextmanager
def map_write_group(directory):
    """Commit one map's node payloads before the caller publishes its completion receipt."""
    if sys.platform != "darwin":
        # Other hosts retain per-file synchronization.
        yield
        return
    import ctypes
    directory = Path(directory).absolute()
    directory.mkdir(parents=True, exist_ok=True)
    volume_sync = ctypes.CDLL(None, use_errno=True).fsync_volume_np
    volume_sync.argtypes = [ctypes.c_int, ctypes.c_int]
    volume_sync.restype = ctypes.c_int
    sync_volume_wait = 0x02  # Darwin unistd.h: wait for filesystem data and metadata.
    fd = os.open(directory, os.O_RDONLY)
    token = _map_directory.set(directory)
    try:
        yield
        if volume_sync(fd, sync_volume_wait) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(directory))
    finally:
        _map_directory.reset(token)
        os.close(fd)


def file_identity(path: str | Path):
    """轻量大小和修改时间记录，不读取文件内容。"""
    stat = Path(path).stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def atomic_write(path: str | Path, writer, *, sync=None) -> None:
    """同目录原子替换。地图批内的数据由提交地图的调用方统一同步。"""
    path = Path(path)
    if sync is None:
        sync = not map_will_sync(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            if sync:
                os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_json(path: str | Path, payload: Any, *, indent: int | None = 2, sync=None) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=False).encode("utf-8")
    atomic_write(path, lambda stream: stream.write(data), sync=sync)


def save_tensors(path: str | Path, payload: dict) -> None:
    import torch
    atomic_write(path, lambda stream: torch.save(payload, stream))
