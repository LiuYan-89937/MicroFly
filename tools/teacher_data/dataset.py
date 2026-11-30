"""Deterministic epoch windows and exact physical labels over full teacher routes."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch

from microfly.planner.trajectory import sample_polynomial
from microfly.planner.piecewise import PiecewiseQuintic, two_piece_minimum_jerk


class TeacherWindows:
    def __init__(self, output, split, epoch=None):
        self.output = Path(output).resolve(strict=True)
        self.manifest = json.loads((self.output/'manifest.json').read_text())
        if split not in self.manifest['splits']:
            raise ValueError(f'Unknown split {split}')
        self.split = split
        self.routes = json.loads((self.output/split/'routes.json').read_text())
        self.data = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False)
                     for p in (self.output/split/'anchors').glob('*.npy')}
        self.pieces = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False)
                       for p in (self.output/split/'teachers').glob('*.npy')}
        self.set_epoch(epoch)

    def __len__(self):
        return len(self.data['frame'])

    def input_conditions(self, indices, labels):
        """Physical conditions belonging to the same registered observation as its labels."""
        fields = dict(velocity='velocity_body_mps', acceleration='acceleration_body_mps2',
                      desired_speed='desired_speed_mps', world_from_body='world_from_body')
        return dict(goal_relative=labels['goal_relative_m'],
                    **{name: self.data[field][indices] for name, field in fields.items()})

    def set_epoch(self, epoch):
        settings = self.manifest['sampling']
        if self.split == 'test':
            epoch = settings['validation_epoch']
        elif type(epoch) is not int or epoch < 1:
            raise ValueError('Training windows require an explicit positive epoch.')
        self.epoch = epoch
        split_code = list(self.manifest['splits']).index(self.split)
        rng = np.random.default_rng(np.random.SeedSequence([settings['seed'], split_code, epoch]))
        lower = self.manifest['duration_range_s'][0]
        upper = self.data['maximum_teacher_horizon_s']
        self.durations = rng.uniform(lower, upper)

    @torch.no_grad()
    def evaluate(self, indices, offsets):
        """Offsets [B,S] are relative to each actual registered observation."""
        indices = np.asarray(indices, dtype=np.int64)
        offsets = np.asarray(offsets, dtype=np.float64)
        times = self.data['teacher_time_s'][indices, None]+offsets
        selected, normalized, durations = [], [], []
        for row, index in enumerate(indices):
            route = self.data['route_index'][index]
            first, last = self.pieces['offsets'][route:route+2]
            ds = self.pieces['durations_s'][first:last]
            ends = ds.cumsum()
            if np.any(times[row] < 0) or np.any(times[row] > ends[-1]):
                raise ValueError('Teacher request extends beyond its actual route.')
            piece = np.minimum(np.searchsorted(ends, times[row], side='right'), len(ds)-1)
            starts = np.r_[0., ends[:-1]]
            selected.append(self.pieces['coefficients'][first+piece])
            normalized.append((times[row]-starts[piece])/ds[piece])
            durations.append(ds[piece])
        shape = times.shape
        coefficients = torch.tensor(np.stack(selected).reshape(-1, 1, 6, 3), dtype=torch.float64)
        result = sample_polynomial(coefficients,
            torch.tensor(np.stack(durations).reshape(-1, 1), dtype=torch.float64),
            torch.tensor(np.stack(normalized).reshape(-1, 1), dtype=torch.float64))
        return {name: getattr(result, name).reshape(*shape, 3).numpy()
                for name in ('position', 'velocity', 'acceleration', 'jerk')}

    @torch.no_grad()
    def supervision(self, indices):
        """Physical supervision without reconstructing or evaluating a second trajectory."""
        indices = np.asarray(indices, dtype=np.int64)
        duration = self.durations[indices]
        fractions = np.linspace(0., 1., self.manifest['trajectory_sample_count'])
        teacher = self.evaluate(indices, duration[:, None]*fractions)
        rotation = np.asarray(self.data['world_from_body'][indices])
        origin = np.asarray(self.data['position_world_m'][indices])
        body = lambda world: np.einsum('bsi,bij->bsj', world, rotation)
        position = body(teacher['position']-origin[:, None])
        velocity = body(teacher['velocity'])
        acceleration = body(teacher['acceleration'])
        middle = len(fractions)//2
        goal = position[:, -1]
        midpoint = position[:, middle]
        return dict(observation_index=indices, duration_s=duration, goal_relative_m=goal,
            midpoint_relative_m=midpoint, midpoint_offset_m=midpoint-goal/2,
            terminal_velocity_mps=velocity[:, -1], terminal_acceleration_mps2=acceleration[:, -1],
            physical_target=np.concatenate((midpoint-goal/2, velocity[:, -1], acceleration[:, -1], duration[:, None]), -1),
            teacher_position_body_m=position, teacher_velocity_body_mps=velocity,
            teacher_acceleration_body_mps2=acceleration,
            crossed_teacher_piece=duration>self.data['remaining_piece_s'][indices])

    @torch.no_grad()
    def labels(self, indices):
        label = self.supervision(indices)
        indices, duration = label['observation_index'], label['duration_s']
        position, velocity, acceleration = (label[key] for key in
            ('teacher_position_body_m', 'teacher_velocity_body_mps', 'teacher_acceleration_body_mps2'))
        goal, midpoint = label['goal_relative_m'], label['midpoint_relative_m']
        rotation = np.asarray(self.data['world_from_body'][indices])
        origin = np.asarray(self.data['position_world_m'][indices])
        middle = (self.manifest['trajectory_sample_count']-1)//2
        tensor = lambda value: torch.tensor(np.array(value), dtype=torch.float64)
        coefficients = two_piece_minimum_jerk(torch.zeros_like(tensor(goal)), tensor(velocity[:, 0]),
            tensor(acceleration[:, 0]), tensor(midpoint), tensor(goal), tensor(velocity[:, -1]),
            tensor(acceleration[:, -1]), tensor(duration))
        reconstruction = PiecewiseQuintic(coefficients, tensor(duration))
        sampled = reconstruction.sample_pieces(torch.linspace(0., 1., middle+1, dtype=torch.float64))
        rebuilt = torch.cat((sampled.position[:, 0], sampled.position[:, 1, 1:]), dim=1).numpy()
        error = np.linalg.norm(rebuilt-position, axis=-1)
        chord_norm = np.linalg.norm(goal, axis=-1)
        direction = goal/np.maximum(chord_norm[:, None], np.finfo(float).tiny)
        along = np.einsum('bsi,bi->bs', position, direction)
        lateral = np.linalg.norm(position-along[..., None]*direction[:, None], axis=-1).max(-1)
        world_coefficients = torch.einsum('bij,bpnj->bpni', tensor(rotation), coefficients)
        world_coefficients[:, :, 0] += tensor(origin)[:, None]
        return dict(**label, reconstructed_position_body_m=rebuilt,
            normalized_coefficients=coefficients.numpy(), world_coefficients=world_coefficients.numpy(),
            reconstruction_max_error_m=error.max(-1), reconstruction_rms_error_m=np.sqrt((error**2).mean(-1)),
            maximum_lateral_deviation_m=lateral,
            arc_length_ratio=np.linalg.norm(np.diff(position, axis=1), axis=-1).sum(-1)/chord_norm)

    @lru_cache(maxsize=1)
    def _source(self, route):
        return torch.load(self.routes[route]['sequence'], map_location='cpu', weights_only=True, mmap=True)

    def history(self, index, include_depth=True):
        """Real recent depth for preview; this slice does not define a recurrent reset."""
        route = int(self.data['route_index'][index])
        frame = int(self.data['frame'][index])
        start = int(self.data['history_first_frame'][index])
        source = self._source(route)
        selection = slice(start, frame+1)
        result = {name: source[name][selection].clone() for name in
                  ('timestamp_s', 'trajectory_time_s', 'position_world', 'world_from_body', 'velocity', 'acceleration')}
        result['relative_time_s'] = result['trajectory_time_s']-source['trajectory_time_s'][frame]
        if include_depth:
            depth = np.load(self.routes[route]['depth'], mmap_mode='r', allow_pickle=False)
            result['depth_m'] = torch.from_numpy(np.array(depth[selection], copy=True))
        return result
