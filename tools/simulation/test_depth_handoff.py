import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from tools.primitive_control.reference import PiecewiseReference
from .configuration import handoff_arguments, read_profile
from .depth_handoff import DepthHandoff, EarlyReview, MeasuredFrame
from .handoff_selection import HandoffCost
from .takeoff_depth import TakeoffDepth


def pose(stamp=0.):
    return SimpleNamespace(time_s=stamp, position_world=np.zeros(3), world_from_body=np.eye(3))


def line(velocity, state=None):
    coefficients = np.zeros((2, 6, 3))
    coefficients[:, 1] = velocity
    coefficients[1, 0] = velocity
    return PiecewiseReference(pose() if state is None else state, coefficients, 2.)


class DepthHandoffTest(unittest.TestCase):
    def setUp(self):
        # One optical-axis pixel in an optical-to-body FLU installation.
        self.camera = dict(camera=dict(width=3, height=3, fx=3., fy=3., cx=1., cy=1.),
                           near_m=.2, far_m=10.,
                           body_from_optical=[[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]])
        self.cost = HandoffCost(1., 1., 1.)
        self.policy = DepthHandoff(self.camera, np.arange(3), np.arange(3), norm_eps=1.e-5,
                                   body_radius_m=.1, margin_m=0., command_period_s=.5, execution_s=1.,
                                   cost=self.cost)
        self.active = line([1.,0.,0.])
        self.alternate = line([0.,1.,0.])

    def test_substep_hit_and_clear_alternative(self):
        frame = MeasuredFrame(pose(), cKDTree([[.25,0.,0.]]), .1, .5)
        self.assertAlmostEqual(frame.first_hit(self.active, 0., 1.), .15)
        review = EarlyReview(frame, self.active, .15, 1., self.cost)
        choice, audit = review.select([self.active, self.alternate], [1., 0.], .01, 1., 11)
        self.assertEqual(choice, 1)
        self.assertTrue(audit['early_replacement_available'])
        self.assertIsNone(audit['candidate_observed_hit_s'][1])
        _, blocked = review.select([self.active, self.active], [0., 1.], .01, 1., 11)
        self.assertFalse(blocked['early_replacement_available'])
        choice, _ = review.select([self.alternate, self.alternate], [0., 1.], .01, 1., 11)
        self.assertEqual(choice, 1)

    def test_continuation_ranks_two_unobstructed_replacements(self):
        frame = MeasuredFrame(pose(), cKDTree([[.9, 0., 0.]]), .05, .1)
        hit = frame.first_hit(self.active, 0., 1.)
        self.assertIsNotNone(hit)
        review = EarlyReview(frame, self.active, hit, 1., self.cost)
        smoother = line([1., .2, 0.])
        choice, audit = review.select([smoother, self.alternate], [0., .2], .01, 1., 11)
        self.assertEqual(audit['candidate_observed_hit_s'], [None, None])
        self.assertEqual(audit['raw_preferred'], 1)
        self.assertEqual(choice, 0)

    def test_handoff_defaults_to_one_second_independently_of_episode(self):
        sim = read_profile()['simulation']
        expected = ['--depth-handoff', '1.0', '1.0', '1.0', '1.0']
        self.assertEqual(handoff_arguments(sim), expected)
        self.assertEqual(handoff_arguments({}), expected)

    def test_all_speeds_recheck_only_the_next_second(self):
        for speed in (.5, 1.5, 2.5, 3.5):
            with self.subTest(speed=speed):
                forward = line([speed, 0., 0.])
                state = pose(.1)
                state.position_world[0] = speed * state.time_s
                depth = np.zeros((3, 3))
                depth[1, 1] = speed * (1.3 - state.time_s)
                self.assertEqual(self.policy.request(state, depth, forward, 0., .12), (None, None))
                depth[1, 1] = speed * (.7 - state.time_s)
                trigger, review = self.policy.request(state, depth, forward, 0., .12)
                self.assertEqual(trigger, 'observed_obstacle')
                candidates = [line([speed, 0., 0.], state), line([0., speed, 0.], state)]
                index, audit = review.select(candidates, [1., 0.], .12, speed, 11)
                self.assertEqual(index, 1)
                self.assertTrue(audit['early_replacement_available'])

    def test_optional_recording_preserves_takeoff_sensor_sequence(self):
        stamps = [0, 100_000_000, 200_000_000]
        live = SimpleNamespace(condition=Condition(), buffers={'depth': {t: t for t in stamps}})
        sensor = SimpleNamespace(decoder=None, disturbance=None, encoding=None)

        def advance(folder):
            camera = TakeoffDepth(folder, live, sensor, .1, stamps[0])
            seen = []

            def measure(decoder, noise, encoding, message, stamp):
                seen.append(message)
                if message == stamps[-1]:
                    camera.stop.set()
                return np.array([[stamp]])

            with patch('tools.simulation.takeoff_depth.measured_depth', side_effect=measure):
                camera.record()
            self.assertEqual(camera.last_stamp_ns, stamps[-1])
            return seen

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(advance(None), stamps)
            self.assertEqual(advance(folder), stamps)
            saved = [json.loads(line) for line in (folder / 'takeoff-depth.jsonl').read_text().splitlines()]
            self.assertEqual([round(row['t'] * 1e9) for row in saved], stamps)

    def test_only_measured_hits_before_due_and_reset_after_switch(self):
        depth = np.zeros((3,3))
        depth[0,:] = [np.nan, -1., np.inf]
        s=pose(.25)
        self.assertIsNone(self.policy.request(s, depth, self.active, 0., .27)[0])
        depth[1,1]=10.
        self.assertIsNone(self.policy.request(s, depth, self.active, 0., .27)[0])
        depth[1,1]=1.8
        self.assertIsNone(self.policy.request(s, depth, self.active, 0., .27)[0])
        depth[1,1]=1.
        reason, review = self.policy.request(s, depth, self.active, 0., .27)
        self.assertEqual(reason, 'observed_obstacle')
        self.assertAlmostEqual(review.old_hit_s, .65)
        clear = np.zeros_like(depth)
        self.assertEqual(self.policy.request(pose(.99), clear, self.active, 0., 1.01)[0], 'scheduled')
        self.assertIsNone(self.policy.request(pose(.99), clear, self.active, .4, 1.01)[0])
        self.assertEqual(self.policy.request(pose(1.39), clear, self.active, .4, 1.41)[0], 'scheduled')
        self.assertEqual(self.policy.request(s, depth, None, None, .27)[0],'initial')

    def test_pose_rotation_and_calibrated_pixel(self):
        s=pose()
        s.world_from_body=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        depth=np.zeros((3,3)); depth[1,1]=.5
        frame=self.policy.frame(s,depth)
        np.testing.assert_allclose(frame.tree.data, [[.5,0.,0.]])
        self.assertIsNone(frame.first_hit(self.active, 0., 1.5))
        self.assertAlmostEqual(frame.first_hit(self.alternate, 0., 1.5), .4)
