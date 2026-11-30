"""Durable per-route depth frames shared by overlapping training windows."""
from pathlib import Path
import json
import os
import time

import numpy as np
import torch

from ..artifacts import atomic_write, save_json

SHARED_SEQUENCE_SCHEMA = 'primitive_sequence_shared_frames_v1'


class RouteFrameStore:
    """An atomically published route frame array and its exposure timestamps."""

    def __init__(self, index_path, index):
        self.index_path = Path(index_path)
        self.index = index
        if index.get('schema') != 'primitive_route_frames_v1' or Path(index['file']).name != index['file']:
            raise ValueError('共享帧索引格式或文件名无效。')
        self.frame_file = self.index_path.parent / index['file']
        self.indices = index['indices']
        self.offsets = {frame: offset for offset, frame in enumerate(self.indices)}
        if len(self.offsets) != len(self.indices) or len(index['timestamps_s']) != len(self.indices):
            raise ValueError('共享帧索引或时间戳数量无效。')
        if not self.frame_file.is_file():
            raise ValueError('共享帧文件不存在。')
        array = np.load(self.frame_file, mmap_mode='r', allow_pickle=False)
        if list(array.shape) != index['shape'] or str(array.dtype) != index['dtype'] or len(array) != len(self.indices):
            raise ValueError('共享帧文件与索引不一致。')

    @classmethod
    def open(cls, index_path):
        index_path = Path(index_path)
        return cls(index_path, json.loads(index_path.read_text()))

    @classmethod
    def publish(cls, index_path, indices, images, stamps):
        index_path = Path(index_path)
        if index_path.exists():
            raise ValueError('共享帧索引已存在，不能覆盖。')
        if not indices or len(indices) != len(images) or len(indices) != len(stamps):
            raise ValueError('共享帧和时间戳数量不一致。')
        if list(indices) != sorted(set(indices)):
            raise ValueError('共享帧索引须严格递增。')
        index_path.parent.mkdir(parents=True, exist_ok=True)
        frame_file = index_path.with_name(f'{index_path.stem}-{time.time_ns()}.npy')
        array = np.stack([image.detach().cpu().numpy() for image in images])
        atomic_write(frame_file, lambda stream: np.save(stream, array, allow_pickle=False))
        index = {'schema': 'primitive_route_frames_v1', 'file': frame_file.name,
                 'indices': list(indices), 'timestamps_s': list(stamps),
                 'shape': list(array.shape), 'dtype': str(array.dtype)}
        save_json(index_path, index)
        return cls(index_path, index)

    def window(self, frame, warmup_frames, sample_path):
        selected = list(range(frame - warmup_frames, frame + 1))
        try:
            offsets = [self.offsets[index] for index in selected]
        except KeyError as error:
            raise ValueError('共享帧不包含所需的完整预热窗口。') from error
        if offsets != list(range(offsets[0], offsets[0] + len(offsets))):
            raise ValueError('共享帧窗口不连续。')
        stamps = [self.index['timestamps_s'][offset] for offset in offsets]
        reference = {'file': os.path.relpath(self.frame_file, Path(sample_path).parent),
                     'offset': offsets[0], 'frames': len(offsets)}
        return stamps, reference


def load_shared_depth(reference, sample_path):
    """Read precisely one window without loading the rest of its route."""
    file = (Path(sample_path).parent / reference['file']).resolve(strict=True)
    offset, frames = reference['offset'], reference['frames']
    if type(offset) is not int or type(frames) is not int or offset < 0 or frames <= 0:
        raise ValueError('共享深度窗口范围无效。')
    array = np.load(file, mmap_mode='r', allow_pickle=False)
    if array.dtype != np.float32 or array.ndim != 4 or offset + frames > len(array):
        raise ValueError('共享深度文件形状、类型或窗口范围无效。')
    return torch.from_numpy(np.array(array[offset:offset + frames], copy=True))
