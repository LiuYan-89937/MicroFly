"""Project synchronized pose onto one persistent horizontal mission axis."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FixedWorldAxis:
    origin_world_m: Tensor
    direction_world: Tensor

    def __post_init__(self):
        origin = torch.as_tensor(self.origin_world_m, dtype=torch.float64, device='cpu').detach()
        direction = torch.as_tensor(self.direction_world, dtype=torch.float64, device='cpu').detach()
        for vector in (origin, direction):
            if vector.shape != (3,) or not torch.isfinite(vector).all():
                raise ValueError('An axis requires one finite world origin and direction.')
        length = torch.linalg.vector_norm(direction)
        if direction[2] != 0 or not torch.isfinite(length) or length <= 0:
            raise ValueError('The world direction must be nonzero and horizontal.')
        object.__setattr__(self, 'origin_world_m', origin.clone())
        object.__setattr__(self, 'direction_world', direction / length)

    def at(self, position_world_m, world_from_body):
        """Return body direction (..., 3) and signed cross-track metres (..., 1)."""
        rotation = torch.as_tensor(world_from_body)
        if not rotation.is_floating_point():
            raise ValueError('Body-to-world orientation must be a floating-point rotation.')
        position = torch.as_tensor(position_world_m, device=rotation.device, dtype=rotation.dtype)
        if rotation.shape[-2:] != (3, 3) or position.shape != (*rotation.shape[:-2], 3):
            raise ValueError('World position and body-to-world rotation must share a pose batch.')
        direction = self.direction_world.to(rotation)
        left = torch.stack((-direction[1], direction[0], torch.zeros_like(direction[2])))
        return dict(direction_body=rotation.transpose(-2, -1) @ direction,
                    cross_track_m=((position - self.origin_world_m.to(rotation)) @ left).unsqueeze(-1))
