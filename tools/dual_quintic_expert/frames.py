"""Express paired supervision and its conditioning vectors in one exposure frame."""
import numpy as np


def align_visual_frame(values, observation):
    rotation = np.asarray(observation['world_from_body'])
    previous = values['world_from_body']
    change = previous.transpose(0, 2, 1) @ rotation
    for key in ('expert_pva', 'velocity_body_mps', 'acceleration_body_mps2', 'goal_body_m'):
        values[key] = np.einsum('n...i,nij->n...j', values[key], change)
    if 'direction_body' in values:
        values['direction_body'] = values['goal_body_m']
    values['world_from_body'] = np.broadcast_to(rotation, previous.shape)
    values['frame'] = np.full_like(values['frame'], observation['tick'])
