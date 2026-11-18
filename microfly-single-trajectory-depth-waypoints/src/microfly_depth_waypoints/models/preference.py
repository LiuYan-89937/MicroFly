"""Encode the active reference as a causal preference."""
import numpy as np
import torch
from torch import nn


class PreferenceEncoder(nn.Module):
    def __init__(self, points, hidden, fused):
        super().__init__()
        self.points = points
        self.layers = nn.Sequential(nn.Linear(points*3+11, hidden), nn.SiLU(), nn.Linear(hidden, fused))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(x.sign()*torch.log1p(x.abs()))


def reference_input(reference, state, points):
    if reference is None or not reference.start.time_s<=state.time_s<reference.start.time_s+reference.duration:
        return torch.zeros(points*3+11,dtype=torch.float64)
    remaining=reference.start.time_s+reference.duration-state.time_s
    times=np.linspace(state.time_s,state.time_s+remaining,points+1)
    position,velocity,acceleration=reference.kinematics(times)
    rotation=state.world_from_body.T
    future=(position[1:]-state.position_world)@state.world_from_body
    differences=[rotation@(position[0]-state.position_world),rotation@(velocity[0]-state.velocity_world),
                 rotation@(acceleration[0]-state.acceleration_world)]
    return torch.from_numpy(np.concatenate((future.reshape(-1),*differences,[remaining,1.])).astype(np.float64))
