import unittest

from .state_quota import classified_groups, eligible_for_capture


class CaptureQuotaTest(unittest.TestCase):
    def test_only_requested_side_is_sent_for_a_transition(self):
        cells = {("transition", "R")}
        self.assertTrue(eligible_for_capture(cells, -0.3, 0.1))
        self.assertFalse(eligible_for_capture(cells, 0.3, 0.1))
        self.assertFalse(eligible_for_capture(cells, -0.1, 0.1))
        self.assertTrue(eligible_for_capture(cells | {("straight", "")}, 0.0, 0.1))

    def test_closed_transition_still_classifies_neighbours_of_tracking_sample(self):
        cells = {("transition", "R"), ("tracking", "")}
        # Both decisions belong to a left transition. The second has tracking error
        # and would wrongly fill a tracking slot if its predecessor were discarded.
        records = [(str(index), dict(decision=index, exposure_s=float(index), speed_band=0,
                                     cross_track_m=0.3, free_axis_path=free,
                                     truth={"position": [0.0, 0.3, 1.0]}))
                   for index, free in [(1, False), (2, True)]]
        visible = [item for item in records if eligible_for_capture(cells, item[1]["cross_track_m"], 0.1)]
        command = {"ref": 1, "applied": 1.9, "p": [1.0, 0.3, 1.0]}
        limits = {"tracking_limits_m": [0.5], "axis_band_m": 0.1, "tracking_margin_m": 0.1}
        groups = list(classified_groups(visible, [command], lambda point: 1.0, limits, 1.0))
        self.assertEqual(groups, [{"band": 0, "state": "transition", "side": "L", "ids": ["1", "2"]}])
