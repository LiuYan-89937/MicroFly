"""Projection and conservative clearance labels for supervised preference."""
import unittest

import torch
from torch import nn

from microfly_fixed_axis.direct import level_coefficients
from microfly.primitive.loss import CollisionContext
from .trajectory_clearance import segment_bounds


class TrajectoryClearanceTest(unittest.TestCase):
    def test_projection_is_at_commanded_world_height_in_a_tilted_exposure(self):
        c = torch.randn(1, 2, 2, 6, 3, dtype=torch.float64)
        r = torch.tensor([[[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]], dtype=c.dtype)
        offset = torch.tensor([.37], dtype=c.dtype)
        level = level_coefficients(c, r, offset)
        world = level @ r[0].T
        torch.testing.assert_close(world[..., :2], (c @ r[0].T)[..., :2])
        torch.testing.assert_close(world[..., 0, 2], torch.full_like(world[..., 0, 2], .37))
        self.assertTrue(torch.equal(world[..., 1:, 2], torch.zeros_like(world[..., 1:, 2])))
        self.assertIs(level_coefficients(c, r, None), c)

    def test_actual_contact_and_close_parallel_pass(self):
        class Wall(nn.Module):
            def forward(self, points):
                return points[..., 1]
        field = Wall()
        c = torch.zeros(1, 2, 2, 6, 3, dtype=torch.float64)
        c[0, :, 1, 0, 0] = 1
        c[..., 1, 0] = 1
        c[0, 0, :, 0, 1] = .12
        c[0, 1, :, 0, 1] = .09
        ctx = CollisionContext(field, torch.eye(3).double(), torch.zeros(3).double(), .10)
        _, lower, upper = segment_bounds(c, [ctx, ctx], 8, 16)
        self.assertTrue((lower[0, 0] > 0).all())  # initial conservative cells straddled zero
        self.assertTrue((upper[0, 1] < 0).all())
        torch.testing.assert_close(upper[0, 0], torch.full_like(upper[0, 0], .02))
        self.assertTrue((lower <= upper).all())
