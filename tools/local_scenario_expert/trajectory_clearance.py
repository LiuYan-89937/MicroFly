"""Height-aligned imitation windows and swept body clearance for preference labels."""
import numpy as np
import torch

from microfly.planner.trajectory import restrict_polynomial
from microfly.primitive.loss import batched_clearance_bounds
from .fixed_axis_training import FixedAxisWindows


class ProjectedTrajectoryWindows(FixedAxisWindows):
    def read_labels(self, archive, record, local):
        labels = super().read_labels(archive, record, local)
        labels['height_offset_m'] = np.asarray(record['axis_origin_world_m'])[2] - labels['origin_world_m'][:, 2:3]
        return labels

    def input_conditions(self, indices, labels):
        return dict(super().input_conditions(indices, labels), height_offset_m=labels['height_offset_m'])


@torch.no_grad()
def segment_bounds(execution, contexts, segments, interval_count):
    """Enclose each signed minimum. A point on the polynomial witnesses contact."""
    c = execution.flatten(0, 1)
    rotation = torch.stack([ctx.rotation for ctx in contexts]).to(c)
    world = torch.einsum('bij,bpnj->bpni', rotation, c)
    pieces = world.shape[1]
    if segments % pieces or interval_count % segments:
        raise ValueError('Continuous clearance intervals must tile the physical-time score windows.')
    per_piece = interval_count // pieces
    lower, upper = batched_clearance_bounds(world, contexts, per_piece, with_witness=True)
    def by_segment(values):
        return values.reshape(len(world), segments, -1).amin(-1)
    # Refine only cells that can change the sign of their segment minimum.
    unknown = (by_segment(lower) <= 0) & (by_segment(upper) > 0)
    active = unknown.repeat_interleave(interval_count // segments, dim=1).reshape_as(lower) & (lower <= 0)
    row, piece, cell = active.nonzero(as_tuple=True)
    if row.numel():
        start = cell.to(world) / per_piece
        end = (cell.to(world) + 1) / per_piece
        curves = restrict_polynomial(world[row, piece], start, end)
        refined_lower, refined_upper = batched_clearance_bounds(curves[:, None], [contexts[i] for i in row.tolist()],
                                                               per_piece, with_witness=True)
        lower[row, piece, cell] = torch.maximum(lower[row, piece, cell], refined_lower.amin((1, 2)))
        upper[row, piece, cell] = torch.minimum(upper[row, piece, cell], refined_upper.amin((1, 2)))
    shape = (*execution.shape[:2], segments)
    return lower, by_segment(lower).reshape(shape), by_segment(upper).reshape(shape)
