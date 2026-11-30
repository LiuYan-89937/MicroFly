"""资产摘要与原子写入，供数据、训练检查点和部署导出共用。"""

import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(io.DEFAULT_BUFFER_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: str | Path, *, record_digest: bool):
    """显式选择内容摘要或文件元数据；运行中的新仿真资产无需扫描内容。"""
    if record_digest:
        return sha256_file(path)
    stat = Path(path).stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def atomic_write(path: str | Path, writer, *, sync=True) -> None:
    """同目录临时文件写完并同步后替换；异常时不会留下半个目标文件。"""
    path = Path(path)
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


def save_json(path: str | Path, payload: Any, *, sync=True) -> None:
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    atomic_write(path, lambda stream: stream.write(data), sync=sync)


def save_tensors(path: str | Path, payload: dict) -> None:
    import torch
    atomic_write(path, lambda stream: torch.save(payload, stream))
