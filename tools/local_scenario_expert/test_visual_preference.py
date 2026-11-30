import unittest
from types import SimpleNamespace

import torch

from microfly_fixed_axis.observed_depth import exposure_depth_scales
from microfly_fixed_axis.visual_preference import VisualPreferenceHead, relative_paths
from .visual_preference_training import relative_preference_loss


class VisualPreferenceTest(unittest.TestCase):
    def test_scene_and_path_scale_share_units(self):
        paths = torch.tensor([[[[0., 0., 0.], [1., 0., 0.]], [[0., 0., 0.], [0., 2., 0.]]]])
        depth = torch.tensor([[3.]])
        expected = paths / 5
        torch.testing.assert_close(relative_paths(paths, depth), expected)
        torch.testing.assert_close(relative_paths(100 * paths, 100 * depth), expected)
        self.assertGreater(relative_paths(2 * paths, depth)[0, 1, 1, 1], expected[0, 1, 1, 1])
        torch.testing.assert_close(relative_paths(paths, depth*0), paths/2)
        torch.testing.assert_close(relative_paths(paths*0, depth*0), paths*0)

    def test_depth_statistic_uses_only_current_valid_pixels(self):
        frames = torch.tensor([[[[[1., 3.], [0., float('nan')]]], [[[0., -1.], [0., float('inf')]]]]])
        torch.testing.assert_close(exposure_depth_scales(frames), torch.tensor([[[2.], [0.]]]))

    def test_shared_head_swaps_and_stops_gradients(self):
        torch.manual_seed(17)
        head = VisualPreferenceHead(SimpleNamespace(visual_dim=8, head_hidden_dim=12, attention_heads=2), 3)
        visual = torch.randn(2, 9, 8, requires_grad=True)
        paths = torch.randn(2, 2, 3, 3, requires_grad=True)
        logits = head(visual, paths)
        torch.testing.assert_close(head(visual, paths.flip(1)), logits.flip(1))
        identical = head(visual, paths[:, :1].expand_as(paths))
        torch.testing.assert_close(identical[:, 0], identical[:, 1])
        (logits[:, 0] - logits[:, 1]).sum().backward()
        self.assertIsNone(visual.grad)
        self.assertIsNone(paths.grad)
        self.assertGreater(head.path_query.value_projection.weight.grad.abs().sum(), 0)

    def test_relative_labels_ties_and_ambiguous_bounds(self):
        # Mixed collision, two distinct passages, a clear straight pair, overlapping unknowns.
        lower = torch.tensor([[-.4, .2], [.5, .1], [.5, .1], [-.2, -.3]])
        upper = torch.tensor([[-.1, .5], [.7, .3], [.7, .3], [.4, .5]])
        free = torch.tensor([False, False, True, False])
        logits = torch.tensor([[0., 0.], [0., 0.], [.2, -.2], [.3, -.3]], requires_grad=True)
        loss, _, metrics = relative_preference_loss(logits, lower, upper, free)
        swapped, _, _ = relative_preference_loss(logits.flip(-1), lower.flip(-1), upper.flip(-1), free)
        torch.testing.assert_close(loss, swapped)
        larger_units, _, _ = relative_preference_loss(logits, lower*100, upper*100, free)
        torch.testing.assert_close(loss, larger_units)
        self.assertEqual(metrics['mixed_contact_pair_fraction'], .25)
        self.assertEqual(metrics['indeterminate_pair_fraction'], .25)
        loss.backward()
        self.assertGreater(logits.grad[0, 0], 0)
        self.assertLess(logits.grad[1, 0], 0)
        self.assertGreater(logits.grad[2, 0], 0)
        torch.testing.assert_close(logits.grad[3], torch.zeros(2))


if __name__ == '__main__':
    unittest.main()
