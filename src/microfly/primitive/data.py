"""显式单段系数数据合同；逐窗口读取，不扫描旧数据，不计算哈希。"""
from pathlib import Path
import json
import torch
from torch.utils.data import Dataset
from ..geometry import AnalyticDistanceField, SphericalEnvelope
from .trajectory import REPRESENTATION
from .teacher import validate_boundary
from .frame_store import SHARED_SEQUENCE_SCHEMA, load_shared_depth

DATA_SCHEMA = 'primitive_sequence_v1'
SINGLE_FRAME_SCHEMA = 'primitive_single_frame_v1'
MANIFEST_SCHEMA = 'primitive_manifest_v1'
CONDITIONS = ('velocity', 'acceleration', 'goal_relative', 'desired_speed')


def read_manifest(path, model):
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    if data.get('schema') != MANIFEST_SCHEMA or data.get('representation') != REPRESENTATION:
        raise ValueError('需要新单段秒制系数数据，旧完整路径数据不能直接用于此模型。')
    if data.get('horizon_s') != model.horizon_s:
        raise ValueError('数据与模型的预测时域不同。')
    entries, scene_splits, identifiers, sequence_files = [], {}, set(), set()
    for source in data['sequences']:
        row = dict(source)
        if row['split'] not in ('train', 'validation', 'test'):
            raise ValueError('数据划分须显式为 train、validation 或 test。')
        if row['id'] in identifiers:
            raise ValueError('窗口 ID 重复。')
        identifiers.add(row['id'])
        if scene_splits.setdefault(row['scene_id'], row['split']) != row['split']:
            raise ValueError('同一场景不能跨训练、验证和测试集合。')
        frames = row['frames']
        if type(frames) is not int or not (frames == 1 or frames > model.warmup_frames):
            raise ValueError('输入必须是一帧，或者包含完整历史与监督帧的窗口。')
        history = 0 if frames == 1 else model.warmup_frames
        if type(row['labels']) is not int or not 0 < row['labels'] <= frames-history:
            raise ValueError('监督标签数与输入帧数不一致。')
        for name in ('file', 'scene', 'vehicle'):
            row[name] = (path.parent / row[name]).resolve()
        if row['file'] in sequence_files:
            raise ValueError('同一窗口文件不能用不同 ID 重复登记。')
        sequence_files.add(row['file'])
        if scene_splits.setdefault(str(row['scene']), row['split']) != row['split']:
            raise ValueError('同一场景资产不能使用不同 ID 跨集合。')
        entries.append(row)
    return entries


class SequenceDataset(Dataset):
    def __init__(self, entries, model, loss):
        self.entries, self.model, self.loss = entries, model, loss

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        row = self.entries[index]
        data = torch.load(row['file'], map_location='cpu', weights_only=True)
        if data.get('schema') not in (DATA_SCHEMA, SHARED_SEQUENCE_SCHEMA, SINGLE_FRAME_SCHEMA) or data.get('representation') != REPRESENTATION:
            raise ValueError(f"窗口 {row['id']} 的标签表示无效。")
        if data['schema'] == SHARED_SEQUENCE_SCHEMA:
            data['depth_m'] = load_shared_depth(data['shared_depth'], row['file'])
        if data.get('horizon_s') != self.model.horizon_s or data.get('frame') != 'observation_body_flu':
            raise ValueError('窗口时域或坐标系与模型不一致。')
        frames = row['frames']
        if (data['schema'] == SINGLE_FRAME_SCHEMA) != (frames == 1):
            raise ValueError('单帧数据的记录类型与清单帧数不一致。')
        shapes = {'depth_m': (frames, 1, self.model.height, self.model.width),
                  'timestamp_s': (frames,), 'elapsed_s': (frames,),
                  'velocity': (frames, 3), 'acceleration': (frames, 3),
                  'goal_relative': (frames, 3), 'desired_speed': (frames, 1),
                  'teacher_coefficients': (frames, 6, 3), 'supervised': (frames,),
                  'world_from_body': (frames, 3, 3), 'origin_world': (frames, 3)}
        for name, shape in shapes.items():
            value = data[name]
            if not isinstance(value, torch.Tensor) or value.shape != shape:
                raise ValueError(f'{name} 需要形状 {shape}。')
            # 深度缺测由适配器处理；其余输入必须是有限数值。
            if name != 'depth_m' and not torch.isfinite(value).all():
                raise ValueError(f'{name} 含无效数值。')
        mask = data['supervised']
        history = 0 if data['schema'] == SINGLE_FRAME_SCHEMA else self.model.warmup_frames
        if mask.dtype != torch.bool or mask[:history].any() or int(mask.sum()) != row['labels']:
            raise ValueError('监督掩码不能包含预热帧，标签数须与清单一致。')
        elapsed = data['elapsed_s']
        if not (elapsed > 0).all() or not torch.allclose(data['timestamp_s'].diff().double(), elapsed[1:].double(),
                                                       atol=self.model.norm_eps, rtol=0):
            raise ValueError('输入间隔必须与实际曝光时间差一致。')
        if (data['desired_speed'] < 0).any():
            raise ValueError('期望速度不能为负。')
        rotation = data['world_from_body'].float()
        identity = torch.eye(3).expand(frames, -1, -1)
        if not torch.allclose(rotation.transpose(-1, -2) @ rotation, identity, atol=self.model.norm_eps, rtol=self.model.norm_eps) or not torch.allclose(torch.linalg.det(rotation), torch.ones(frames), atol=self.model.norm_eps, rtol=self.model.norm_eps):
            raise ValueError('世界姿态需要右手正交旋转矩阵。')
        validate_boundary(data['teacher_coefficients'][mask], data['velocity'][mask], data['acceleration'][mask],
                          self.loss.boundary_tolerance)
        return {name: data[name].bool() if name == 'supervised' else data[name].float()
                for name in shapes if name != 'timestamp_s'} | {'entry': row}


def collate_sequences(rows):
    return {name: torch.stack([row[name] for row in rows]) for name in rows[0] if name != 'entry'} | {
        'entries': [row['entry'] for row in rows]}


def length_batches(entries, batch_size, generator):
    """等长窗口合批，完整窗口随机排序，不填充神经递推、不丢尾批。"""
    groups = {}
    for index, row in enumerate(entries):
        groups.setdefault(row['frames'], []).append(index)
    batches = []
    for indices in groups.values():
        order = torch.randperm(len(indices), generator=generator).tolist()
        indices = [indices[i] for i in order]
        batches.extend(indices[start:start+batch_size] for start in range(0, len(indices), batch_size))
    return [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]


class SceneCache:
    def __init__(self, device):
        self.device, self.distances, self.radii = device, {}, {}

    def get(self, entry):
        path = entry['scene']
        if path not in self.distances:
            scene = json.loads(path.read_text())
            if scene.get('schema') != 'collision_scene_v1':
                raise ValueError('场景必须包含全部碰撞体及空间边界。')
            self.distances[path] = AnalyticDistanceField(scene['geometry'], scene['lower_m'], scene['upper_m'], enforce_bounds=scene.get('enforce_bounds', True)).to(self.device)
        vehicle = entry['vehicle']
        if vehicle not in self.radii:
            self.radii[vehicle] = SphericalEnvelope(json.loads(vehicle.read_text())['envelope']['radius_m']).radius_m
        return self.distances[path], self.radii[vehicle]
