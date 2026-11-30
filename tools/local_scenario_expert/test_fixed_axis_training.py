"""Fixed-axis supervision on the physical prediction clock."""
from pathlib import Path
from types import SimpleNamespace
import tomllib
import unittest

import torch

from microfly.geometry import AnalyticDistanceField
from microfly.planner.piecewise import two_piece_minimum_jerk
from microfly_fixed_axis import VisualPreferencePrediction
from .visual_preference_training import VisualTrajectoryObjective


class FixedAxisImitationTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        sequence = root / 'configs/expert-trajectory-quality.toml'
        runtime = {'simulator': {'vehicle_asset': root / 'assets/models/fastlab_micro_d430/vehicle.json',
                                 'limits_config': root / 'configs/vehicle-limits.toml'}}
        collection = SimpleNamespace(output=root, manifest={'sequences': []})
        objective = VisualTrajectoryObjective(collection, {'sequence_config': sequence}, runtime,
                                      tomllib.loads(sequence.read_text())['loss'])
        objective.quality.fields['empty'] = AnalyticDistanceField([], [-10.] * 3, [10.] * 3)
        settings = tomllib.loads((root / 'configs/training/trajectory.toml').read_text())['loss']
        horizon = torch.full((1, 2), 2., dtype=torch.float64)
        axis = torch.tensor([1., 0., 0.], dtype=horizon.dtype)
        time = torch.linspace(0., 2., 61, dtype=horizon.dtype)
        velocity = axis.expand(1, 2, 3)
        zero = torch.zeros_like(velocity)
        middle = torch.tensor([[[1., .15, 0.], [1., -.3, 0.]]], dtype=horizon.dtype, requires_grad=True)
        coefficients = two_piece_minimum_jerk(zero, velocity, zero, middle, 2 * velocity, velocity, zero, horizon)
        prediction = VisualPreferencePrediction(coefficients, horizon, coefficients, torch.zeros_like(horizon))
        position = time[:, None] * axis
        expert = torch.stack((position, axis.expand_as(position), torch.zeros_like(position)))
        labels = dict(expert_pva=expert.expand(1, 2, *expert.shape), expert_mask=[[True, False]],
                      free_axis_path=[True], return_compared=[False], expert_return_delay_s=[[0., 0.]],
                      scene_id=['empty'], origin_world_m=[[0., 0., 0.]], world_from_body=torch.eye(3)[None],
                      goal_body_m=axis[None], desired_speed_mps=[[1.]], duration_s=[2.])

        self.objective, self.settings = objective, settings
        self.prediction, self.labels, self.time = prediction, labels, time
        self.grad_inputs = (middle,)

    def test_diagnostic_prefix_does_not_reweight_trajectory_or_gradients(self):
        objective, settings = self.objective, self.settings
        prediction, labels = self.prediction, self.labels

        def evaluate(prefix):
            loss, metrics = objective(prediction, labels, dict(settings, execution_prefix_s=prefix))
            for name in ('position', 'velocity', 'acceleration'):
                self.assertAlmostEqual(metrics['weighted_' + name],
                                       settings[name + '_weight'] * metrics[name + '_normalized_mse'])
            gradients = torch.autograd.grad(loss, self.grad_inputs, retain_graph=True)
            return loss, gradients, metrics['position_prefix_rmse']

        short, short_gradients, short_error = evaluate(.2)
        long, long_gradients, long_error = evaluate(1.)
        torch.testing.assert_close(short, long, rtol=0., atol=0.)
        for first, second in zip(short_gradients, long_gradients, strict=True):
            torch.testing.assert_close(first, second, rtol=0., atol=0.)
        self.assertNotEqual(short_error, long_error)

    def test_full_horizon_assignment_and_decayed_position_velocity_fit(self):
        root = Path(__file__).resolve().parents[2]
        recipe = tomllib.loads((root/'configs/fixed-axis-perturbed-production.toml').read_text())['loss']
        settings = dict(self.settings, **recipe)
        samples = self.prediction.sample_uniform(len(self.time))
        names = ('position', 'velocity', 'acceleration')
        candidates = torch.stack([getattr(samples, key).detach() for key in names], dim=2)
        # The crossed assignment fits better early. The direct assignment wins over the full horizon.
        expert = torch.where(self.time[None, None, None, :, None] < 1., candidates.flip(1), candidates)
        expert[:, :, 2] = candidates[:, :, 2].mean(1, keepdim=True)
        labels = dict(self.labels, expert_pva=expert, expert_mask=[[True, True]], free_axis_path=[False])
        _, metrics = self.objective(self.prediction, labels, settings)
        decay = 0.2 + 0.8 * 2.0 ** (-self.time / 0.5)
        full = torch.ones_like(self.time)
        full[[0, -1]] = .5
        direct_cost, crossed_cost = 0., 0.
        for d, (name, scale) in enumerate(zip(names, (2., 1., .5), strict=True)):
            weights = full if name == 'acceleration' else decay
            direct = ((candidates[:, :, d] - expert[:, :, d]) / scale).square().mean(-1)
            crossed = ((candidates[:, :, d] - expert.flip(1)[:, :, d]) / scale).square().mean(-1)
            error = (direct * weights).sum(-1).mean() / weights.sum()
            self.assertAlmostEqual(metrics[name + '_normalized_mse'], float(error))
            direct_cost += settings[name + '_weight'] * error
            crossed_cost += settings[name + '_weight'] * (crossed * weights).sum(-1).mean() / weights.sum()
        self.assertGreater(direct_cost, crossed_cost)
