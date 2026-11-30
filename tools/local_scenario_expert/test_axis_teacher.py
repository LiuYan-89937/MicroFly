"""Behavioral checks for the geometry teacher without a simulator or checkpoint."""
import unittest

import numpy as np

from microfly.planner.route import evaluate_route
from .axis_teacher import expert_futures


class FixedAxisTeacherTest(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([4., -3., 1.5])
        self.d = np.array([0.6, 0.8, 0.])
        self.left = np.array([-0.8, 0.6, 0.])
        self.settings = dict(knot_period_s=.6, lateral_weights=[1., .35, .25, .15], obstacle_sections=19)

    def routes(self, station, pva, pillars):
        return [route for _, route in expert_futures(self.origin, self.d, self.left, 1., station,
                pva, 6., pillars, .3, self.settings)]

    def test_replan_inherits_motion_and_returns_to_original_translated_line(self):
        pva = [.8, -.2, .1]
        route, = self.routes(2., pva, [])
        samples = evaluate_route(route['coefficients'], route['durations_s'], np.array([0., 2., 6.]))
        cross = (samples['position']-self.origin) @ self.left
        np.testing.assert_allclose([cross[0], samples['velocity'][0] @ self.left,
                                    samples['acceleration'][0] @ self.left], pva, atol=1e-9)
        self.assertLess(abs(cross[1]), abs(cross[0]))
        np.testing.assert_allclose(samples['position'][-1], self.origin + 8*self.d, atol=1e-9)
        np.testing.assert_allclose(samples['velocity'][-1], self.d, atol=1e-9)
        np.testing.assert_allclose(samples['acceleration'][-1], 0., atol=1e-9)

    def test_cannot_switch_to_opposite_side_while_beside_a_pillar(self):
        pillars = [(2., 0., .4)]
        self.assertEqual(self.routes(2., [0., 0., 0.], pillars), [])
        routes = self.routes(2., [.9, 0., 0.], pillars)
        self.assertEqual([r['sides'] for r in routes], [[1]])

    def test_obstacle_beside_axis_can_still_block_the_return_path(self):
        pillars = [(3.6, 1., .25)]
        on_axis = self.routes(2., [0., 0., 0.], pillars)
        free, = [r for r in on_axis if r['free_axis_path']]
        sample = evaluate_route(free['coefficients'], free['durations_s'], np.linspace(0., 6., 61))
        np.testing.assert_allclose((sample['position']-self.origin) @ self.left, 0., atol=1e-9)
        off_axis = self.routes(2., [1.4, 0., 0.], pillars)
        self.assertTrue(off_axis)
        self.assertFalse(any(r['free_axis_path'] for r in off_axis))


if __name__ == '__main__':
    unittest.main()
