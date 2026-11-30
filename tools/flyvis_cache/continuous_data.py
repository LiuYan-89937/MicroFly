"""Read sequential route observations for feature extraction."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch


@dataclass(frozen=True)
class RegisteredRoute:
    identifier: str
    split: str
    scene_id: str
    sequence: Path
    label_frames: tuple[int, ...]


class ContinuousRoute:
    """One route is the recurrent stream; chunk boundaries do not reset its state."""
    FRAME_FIELDS = ('timestamp_s', 'elapsed_s', 'trajectory_time_s', 'position_world',
                    'world_from_body', 'velocity', 'acceleration', 'goal_relative',
                    'desired_speed', 'motion_displacement', 'motion_valid')

    def __init__(self, route, *, observation_contract, horizon_s):
        self.route = route
        self.payload = torch.load(route.sequence, map_location='cpu', weights_only=True)
        payload = self.payload
        if (payload.get('schema') != 'primitive_continuous_route_v1'
                or payload['representation'] != 'single_quintic_seconds_v1'
                or payload['horizon_s'] != horizon_s
                or payload['observation_contract'] != observation_contract
                or payload['motion_direction'] != 'current_to_previous'
                or payload['flow_units'] != 'image_fraction'):
            raise ValueError('Route, model and observation contracts differ.')
        reference = payload['shared_depth']
        if reference['offset'] != 0:
            raise ValueError('A recurrent route must start at its first observed frame.')
        self.length = reference['frames']
        camera = observation_contract['camera']
        path = (route.sequence.parent/reference['file']).resolve(strict=True)
        self.depth = np.load(path, mmap_mode='r', allow_pickle=False)
        if (self.depth.dtype != np.float32
                or self.depth.shape != (self.length, 1, camera['height'], camera['width'])
                or any(len(payload[name]) != self.length for name in self.FRAME_FIELDS)):
            raise ValueError('Continuous observations and states are not frame-aligned.')
        self.teacher_indices = {frame: index for index, frame in enumerate(payload['teacher_frames'].tolist())}
        if len(self.teacher_indices) != len(payload['teacher_frames']):
            raise ValueError('Duplicate teacher frame.')
        if any(frame not in self.teacher_indices or not 0 <= frame < self.length for frame in route.label_frames):
            raise ValueError('Registered labels are missing from the stored route.')
        self.registered = set(route.label_frames)

    def chunks(self, length, *, start_frame=0):
        """Yield every frame once, including frames with motion-only supervision.

        The caller preserves state between yielded chunks, detaches it at TBPTT
        boundaries, and resets it only when reset_state is true. Batching and
        chunk length belong to the eventual training configuration.
        """
        if type(length) is not int or length <= 0:
            raise ValueError('Chunk length must be a positive integer.')
        if type(start_frame) is not int or not 0 <= start_frame <= self.length:
            raise ValueError('Invalid continuous stream cursor.')
        for start in range(start_frame, self.length, length):
            end = min(start+length, self.length)
            batch = {name: self.payload[name][start:end] for name in self.FRAME_FIELDS}
            batch['depth_m'] = torch.from_numpy(np.array(self.depth[start:end], copy=True))
            batch['teacher_coefficients'] = torch.zeros((end-start, 6, 3), dtype=self.payload['teacher_coefficients'].dtype)
            batch['supervised'] = torch.zeros(end-start, dtype=torch.bool)
            for frame in range(start, end):
                if frame in self.registered:
                    batch['supervised'][frame-start] = True
                    batch['teacher_coefficients'][frame-start] = self.payload['teacher_coefficients'][self.teacher_indices[frame]]
            batch.update(route_id=self.route.identifier, frame_start=start, frame_end=end,
                         reset_state=start == 0, route_complete=end == self.length)
            yield batch
