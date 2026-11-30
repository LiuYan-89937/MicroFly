"""Regression checks for recovery evidence, camera visits and mutually exclusive observation quotas."""
from pathlib import Path
import tempfile
import tomllib
import unittest

import numpy as np

from microfly.planner.route import evaluate_route
from .axis_mix import observation_quotas
from .axis_recovery import MOTION_CONTRACT, dwell_completed, primary_motion, return_motion
from .fixed_axis import recovery_visit_schedule
from .passage_batch import index_fixed_axis


class ExpertWindowMotionTest(unittest.TestCase):
    def setUp(self):
        self.task = dict(intent_origin=[-2., 3., 1.], direction=[0., 1., 0.],
                         axis_intervals_m=[[0., 1.]], axis_crossing_end_m=9., horizon_s=2.)
        self.policy = dict(axis_band_m=.1, lateral_speed_band_mps=.1, dwell_s=1.)
        self.tol = dict(boundary_position_tolerance_m=1e-6)

    def test_parallel_offset_and_fast_crossing_do_not_qualify_as_completed_return(self):
        times = np.linspace(0., 2., 61)
        for offset, lateral, inward in [(np.ones_like(times), 0., False), (.6-times, -1., True)]:
            states = dict(position=np.column_stack((-2.-offset, 5.+times, np.ones_like(times))),
                          velocity=np.broadcast_to([-lateral, 1., 0.], (len(times), 3)))
            motion = return_motion(states, times, self.task, self.policy, self.tol)
            self.assertEqual(motion['inward'], inward)
            self.assertTrue(motion['in_clear_gap'])
            self.assertFalse(motion['clear_return'])
            self.assertFalse(motion['settled'])

    def test_visit_captures_a_correction_and_one_second_of_actual_settling(self):
        # Heading is north; the first piece removes westward offset, the second cruises on the axis.
        c = np.zeros((2, 6, 3))
        c[:, 0] = [[-2.6, 5., 1.], [-2., 7., 1.]]
        c[:, 1, 1] = [2., 3.]
        c[0, 3:, 0] = .6 * np.array([10., -15., 6.])
        route = dict(coefficients=c, durations_s=[2., 3.], duration_s=5.)
        _, visits = recovery_visit_schedule(route, self.task, self.policy, 15)
        self.assertEqual(len(visits), 1)
        start, = visits
        self.assertAlmostEqual(start * 15, round(start * 15))
        times = np.linspace(0., self.task['horizon_s'], 61)
        states = evaluate_route(c, route['durations_s'], start+times)
        motion = return_motion(states, times, self.task, self.policy, self.tol)
        self.assertTrue(all(motion.values()))
        self.assertEqual(primary_motion([False], [motion], encountered=True, bypass=False, crosses_opening=False),
                         'natural_recovery')
        self.assertEqual(primary_motion([False], [motion], encountered=True, bypass=True, crosses_opening=False),
                         'avoidance')
        other = dict(motion, clear_return=False, in_clear_gap=False)
        self.assertEqual(primary_motion([False, False], [motion, other], encountered=True, bypass=False,
                                        crosses_opening=False), 'avoidance')
        approaching = dict(motion, clear_return=False)
        self.assertEqual(primary_motion([False], [approaching], encountered=True, bypass=False, crosses_opening=True),
                         'avoidance')
        _, no_visits = recovery_visit_schedule(route, dict(self.task, axis_intervals_m=[]), self.policy, 15)
        self.assertFalse(no_visits)

    def test_dwell_uses_elapsed_time_and_restarts_after_breaking_the_band(self):
        times = np.array([0., .6, .99, 1., 1.3, 1.8, 2.3, 2.79, 2.8])
        inside = np.array([True, True, True, True, False, True, True, True, True])
        np.testing.assert_array_equal(dwell_completed(times, inside, 1.), [False, False, False, True, False,
                                                                           False, False, False, True])

    def test_index_pays_for_each_observation_once_and_keeps_distinct_settled_roots(self):
        recipe = Path(__file__).parent/'fixtures/motion-quota.toml'
        mix = tomllib.loads(recipe.read_text())['training_mix']
        quotas = observation_quotas(mix)
        rows = []
        for category, quota in quotas.items():
            straight = category.endswith('_straight')
            for i in range(quota+2):
                rows.append(dict(id=f'{category}/{i}', scene_id='map', root_id=i % 2,
                    root_speed_mps=3.4, root_pattern='single', depth=1,
                    category='straight' if straight else category, straight_environment=category if straight else None,
                    free_axis_path=straight, expert_count=1 if straight else 2, motion_contract=MOTION_CONTRACT,
                    return_settled=category=='natural_recovery' and i<2, returning=not straight))
        with tempfile.TemporaryDirectory() as tmp:
            summary, selected = index_fixed_axis(Path(tmp), rows, dict(training_mix=mix), 7, target=sum(quotas.values()))
            self.assertEqual({name: summary[f'{name}_observations'] for name in quotas}, quotas)
            self.assertEqual(len({r['id'] for r in selected}), sum(quotas.values()))
            self.assertEqual({r['root_id'] for r in selected if r['return_settled']}, {0, 1})
            with self.assertRaisesRegex(ValueError, 'Recut'):
                index_fixed_axis(Path(tmp), [dict(rows[0], motion_contract=None), *rows[1:]],
                                 dict(training_mix=mix), 7, target=sum(quotas.values()))


if __name__ == '__main__':
    unittest.main()
