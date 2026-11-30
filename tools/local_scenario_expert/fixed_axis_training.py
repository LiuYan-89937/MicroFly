"""Supervise two direct trajectories from one fixed-axis observation."""
import numpy as np
import torch

from microfly_fixed_axis.loading import INPUT_CONTRACT
from tools.dual_quintic_expert.paired import PairedObjective, PairedWindows


class FixedAxisWindows(PairedWindows):
    fixed_axis = True

    def read_labels(self, archive, record, local):
        if record['input_contract'] != INPUT_CONTRACT:
            raise ValueError('A fixed-axis training split contains another observation contract.')
        labels = super().read_labels(archive, record, local)
        direction = archive['direction_body'][local]
        offset = archive['cross_track_m'][local]
        free = archive['free_axis_path'][local]
        mask = labels['expert_mask']
        if (direction.shape != labels['goal_body_m'].shape or not np.allclose(direction, labels['goal_body_m'])
                or not np.allclose(np.linalg.norm(direction, axis=-1), 1.)
                or offset.shape != (len(local), 1) or not np.isfinite(offset).all()
                or free.dtype != np.bool_ or free.shape != (len(local),) or (mask[free].sum(-1) != 1).any()):
            raise ValueError('Invalid axis direction, signed offset, or free-axis expert mask.')
        world_axis = np.asarray(record['direction_world'])
        left_world = np.cross((0., 0., 1.), world_axis)
        actual_offset = (labels['origin_world_m'] - record['axis_origin_world_m']) @ left_world
        if (not np.isclose(world_axis[2], 0.) or not np.allclose(actual_offset, offset[:, 0]) or
                not np.allclose(np.einsum('bij,bj->bi', labels['world_from_body'], direction), world_axis)):
            raise ValueError('Body direction or signed offset disagrees with the recorded world axis.')
        labels.update(cross_track_m=offset, free_axis_path=free)
        if 'perturbation_source' in record:
            cross_error = archive['input_cross_track_error_m'][local]
            velocity_error = archive['input_velocity_error_world_mps'][local]
            if (cross_error.shape != offset.shape or velocity_error.shape != labels['velocity_body_mps'].shape
                    or not np.isfinite(cross_error).all() or not np.isfinite(velocity_error).all()):
                raise ValueError('Malformed fixed-axis observation error')
            labels['cross_track_m'] = offset + cross_error
            labels['velocity_body_mps'] = labels['velocity_body_mps'] + np.einsum(
                'ni,nij->nj', velocity_error, labels['world_from_body'])
        # Older fixed-axis collections have the complete 2 s futures but no comparison
        # beyond that horizon. An absent comparison contributes no long-route preference.
        if 'return_compared' in archive.keys() or 'expert_return_delay_s' in archive.keys():
            compared = archive['return_compared'][local]
            delays = archive['expert_return_delay_s'][local]
            if (compared.dtype != np.bool_ or compared.shape != free.shape or delays.shape != mask.shape
                    or not np.isfinite(delays).all() or (delays < 0).any()
                    or (compared & ~mask.all(-1)).any() or (delays[~compared] != 0).any()):
                raise ValueError('Invalid expert return comparison.')
        else:
            compared = np.zeros_like(free)
            delays = np.zeros(mask.shape)
        labels.update(return_compared=compared, expert_return_delay_s=delays)
        return labels

    def input_conditions(self, indices, labels):
        # align_visual_frame() transports goal_body_m, PVA and both derivatives together.
        return dict(velocity_body_mps=labels['velocity_body_mps'], acceleration_body_mps2=labels['acceleration_body_mps2'],
                    direction_body=labels['goal_body_m'], cross_track_m=labels['cross_track_m'],
                    desired_speed_mps=labels['desired_speed_mps'], world_from_body=labels['world_from_body'])


class FixedAxisObjective(PairedObjective):
    identity_fields = {'supervision': 'fixed_axis_full_horizon_pva_v1'}

    def both_heads_single(self, labels, valid):
        return torch.as_tensor(labels['free_axis_path'], device=valid.device)
