"""Regression checks for physical prefixes, observation-only labels and quota identity."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from microfly.planner.route import evaluate_route
from .perturbations import execution_route, observation_error
from .sampling_grid import SamplingGrid
from .axis_recovery import MOTION_CONTRACT


class PerturbationTest(unittest.TestCase):
    def test_shared_prefix_and_paired_error(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = Path(directory)/'bank.npz'
            row = [0., .3, -.1, .14, -.08, -.2, .15, -.08, .17]
            values = np.array([row, row, row])
            values[:, 0] = [0., 1., 2.]
            caps = [.05, .10, .20, .12]
            np.savez(bank, observations=values, counts=[3], speeds=[1.], centers=[1.], limits=[caps])
            settings = dict(bank=str(bank))
            episode = dict(source='combined', flight=0, start_time_s=0., mirror=-1, limits=caps)
            task = dict(direction=[1., 0., 0.], disturbance=episode, sampling=dict(pattern='single'))
            times = np.linspace(0., 3., 121)
            poly = np.zeros((2, 6, 3))
            poly[:, 0, 0] = [0., 1.2]
            poly[:, 1, 0] = [1.2, 1.8]
            ref = dict(time_s=times.tolist(), durations_s=[1.2, 1.8], coefficients=poly.tolist())
            config = dict(fixed_axis=dict(perturbation=settings), local_collection=dict(history_s=1.))
            result = execution_route(ref, task, 0., config)
            actual = evaluate_route(result['coefficients'], result['durations_s'], times)
            original = evaluate_route(ref['coefficients'], ref['durations_s'], times)
            for name in ('position', 'velocity', 'acceleration'):
                np.testing.assert_allclose(actual[name][0], original[name][0], atol=1e-12)
            for name, cap in [('position', caps[2]), ('velocity', caps[3])]:
                delta = np.linalg.norm(actual[name]-original[name], axis=1)
                self.assertGreater(delta.max(), 0.)
                self.assertLessEqual(delta.max(), cap+1e-12)
            self.assertLess(actual['position'][-1, 1], 0.)
            cross, velocity = observation_error(task, settings, 1.)
            self.assertAlmostEqual(cross, caps[0])
            self.assertAlmostEqual(np.linalg.norm(velocity), caps[1])
            self.assertGreater(velocity[1], 0.)
            task['sampling']['pattern'] = 'straight'
            straight = execution_route(ref, task, 0., config)
            np.testing.assert_allclose(np.asarray(straight['position'])[:, 1:], 0.)

    def test_classify_by_executed_motion_and_opening_evidence(self):
        grid = SamplingGrid(dict(speed_motion_grid=dict(centers_mps=[1.], counts=[[100, 50, 25, 25]],
               avoidance_percent=[20,40,40], source_percent=[40,20,20,20])))
        row = dict(motion_contract=MOTION_CONTRACT, category='avoidance', root_pattern='through_gap',
                   axis_obstacle_count=2, speed_bin=0, perturbation_source='combined')
        self.assertEqual(grid.classify(row), '0/multi_module/combined')
        self.assertEqual(grid.classify(dict(row, selected_route_approaches_opening=True)), '0/through_gap/combined')
        self.assertEqual(grid.classify(dict(row, category='natural_recovery')), '0/natural_recovery/combined')
        self.assertIsNone(grid.classify(dict(row, category='unattributed_correction')))
        self.assertIsNone(grid.classify(dict(row, category='straight', straight_environment='outside_camera_view')))
