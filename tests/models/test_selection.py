"""Regression checks for fixed-axis dual-trajectory selection."""
import unittest

import torch

from microfly_fixed_axis import VisualPreferencePrediction


class RelativePreferenceSelectionTest(unittest.TestCase):
    def test_preferred_index_selects_the_execution_curve_for_each_observation(self):
        logits = torch.tensor([[0.14, 0.24], [1.2, 0.9], [0.3, 0.3]], dtype=torch.float64)
        horizons = torch.full_like(logits, 2.0)
        coefficients = torch.arange(logits.numel() * 36).reshape(*logits.shape, 2, 6, 3).double()
        execution = coefficients.clone()
        execution[..., 2] = 0
        forecast = VisualPreferencePrediction(coefficients, horizons, execution, logits)

        curve, indices, within_margin = forecast.preferred()
        torch.testing.assert_close(indices, torch.tensor([1, 0, 0]))
        self.assertIsNone(within_margin)
        torch.testing.assert_close(curve.normalized_coefficients, execution[torch.arange(len(indices)), indices])
        scalar_index, scalar_margin = forecast.select(1).preferred_indices()
        self.assertEqual(scalar_index.item(), 0)
        self.assertIsNone(scalar_margin)


if __name__ == "__main__":
    unittest.main()
