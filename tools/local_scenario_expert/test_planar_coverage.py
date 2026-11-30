"""Regression checks for finite openings, expert admission and production indexing."""
from collections import defaultdict
from pathlib import Path
import tempfile
from threading import Event
import tomllib
import unittest
from unittest.mock import patch

import numpy as np

from microfly.artifacts import map_will_sync, map_write_group, save_json
from tools.expert_posttraining.clearance import endpoint_center_bounds, planning_region
from tools.expert_posttraining.route_selection import passage_backtrack
from tools.expert_posttraining.side_gate import SideGate
from .fixed_axis import continue_on_axis, first_crossing_window, initialize_axis, passage_proposals
from .fixed_axis_production import FixedAxisProduction
from .passage_batch import index_fixed_axis
from .planar_coverage import Opening, PlanarCoverage, coverage_report, root_record
from .planar_modules import balanced_root_schedule, indoor_bounds, planar_proposals
from .visits import bounded_axis_children
from .workflow import read


def route(points, durations):
    pieces = []
    for start, end in zip(points, points[1:]):
        c = np.zeros((6, 3))
        c[0, :2] = start
        c[1, :2] = np.subtract(end, start)
        pieces.append(c)
    return dict(coefficients=pieces, durations_s=durations)


def production_fixture():
    job = object.__new__(FixedAxisProduction)
    job.observation_attitude = None
    return job


def gap_task():
    return dict(start=[0., 0., 0.], direction=[1., 0., 0.], speed=.5,
                sampling=dict(policy='planar_passage', pattern='through_gap', approach_stratum='near', approach_distance_m=.75,
                              opening_world_m=[[1., -1., 0.], [1., 1., 0.]]))


class PlanarCoverageTest(unittest.TestCase):
    def test_map_durability_barrier_covers_only_node_files(self):
        with tempfile.TemporaryDirectory() as temp, patch('sys.platform', 'darwin'), \
                patch('ctypes.CDLL') as library, patch('microfly.artifacts.os.fsync') as sync_file:
            root = Path(temp)
            nodes = root / 'nodes'
            sync_volume = library.return_value.fsync_volume_np
            sync_volume.return_value = 0
            with map_write_group(nodes):
                save_json(nodes / 'route.json', {'route': 1})
                sync_file.assert_not_called()
                save_json(root / 'progress.json', {'complete': False})
                sync_file.assert_called_once()
                sync_volume.assert_not_called()
            sync_volume.assert_called_once()
            self.assertFalse(map_will_sync(nodes / 'route.json'))
            self.assertEqual(read(nodes / 'route.json'), {'route': 1})

    def test_failed_map_sync_prevents_completion_receipt(self):
        with tempfile.TemporaryDirectory() as temp, patch('sys.platform', 'darwin'), \
                patch('ctypes.CDLL') as library:
            root = Path(temp)
            library.return_value.fsync_volume_np.return_value = -1
            with self.assertRaises(OSError):
                with map_write_group(root / 'nodes'):
                    save_json(root / 'nodes' / 'route.json', {})
                save_json(root / 'tree.json', {'status': 'complete'})
            self.assertFalse((root / 'tree.json').exists())
            self.assertFalse(map_will_sync(root / 'nodes'))

    def test_body_clear_intervals_explore_inner_and_outer_passages_at_multiple_speeds(self):
        def column(y):
            pose = np.eye(4)
            pose[:3, 3] = [0, y, 1]
            return dict(kind='cylinder', dimensions=[.3, 2.], pose=pose)
        scene = dict(lower_m=[-6., -6., 0.], upper_m=[6., 6., 3.],
                     geometry=[column(0), column(2)])
        cfg = dict(pilot=dict(passage_search=dict(lateral_offsets_m=[0., .25, .5],
                                                  speed_fractions=[1., .75, .5])),
                   quality=dict(boundary_position_tolerance_m=1e-6), route_planning={})
        task = dict(axis_clearance_m=.2)
        gate = SideGate((0., 0., 1.), (1., 0., 0.))
        samples = passage_proposals(task, scene, gate, cfg)
        points = {p['position_world_m'][1] for p in samples}
        self.assertTrue(any(y < -.5 for y in points))
        self.assertTrue(any(.5 < y < 1.5 for y in points))
        self.assertTrue(any(y > 2.5 for y in points))
        for y in points:
            self.assertGreater(min(abs(y), abs(y-2)), .5)
            self.assertEqual({p['speed_fraction'] for p in samples if p['position_world_m'][1] == y}, {.5, .75, 1.})
        self.assertEqual(passage_proposals(task, scene, None, cfg), [])

    def test_designated_opening_only_guides_a_leg_that_can_reach_it(self):
        task = gap_task()
        cfg = dict(pilot=dict(passage_search=dict(use_designated_opening=True)))
        self.assertIsNone(Opening.on_current_leg(dict(task, goal=[.75, 0., 0.]), cfg))
        self.assertIsNotNone(Opening.on_current_leg(dict(task, goal=[2., 0., 0.]), cfg))
        self.assertIsNone(Opening.on_current_leg(dict(task, start=[1.1, 0., 0.], goal=[3., 0., 0.]), cfg))

    def test_backtrack_uses_motion_on_the_physical_passage(self):
        task = dict(direction=[1., 0., 0.], intent_origin=[0., 0., 0.], axis_intervals_m=[[.5, 1.5]])
        def motion(xs, ys):
            positions = np.column_stack((xs, ys, np.zeros(len(xs))))
            durations = [1.] * (len(xs)-1)
            candidate = route(positions[:, :2], durations)
            return dict(candidate, position=positions, time_s=np.arange(len(xs)), path=positions[::-1])
        self.assertAlmostEqual(passage_backtrack(motion([0., 1., 2.], [0., 1., 0.]), task), 0.)
        self.assertAlmostEqual(passage_backtrack(motion([0., 1., .5, 2.], [0.]*4), task), .5)

    def test_shared_map_queue_resumes_then_overlaps_without_requesting_an_extra_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = production_fixture()
            job.job, job.map_workers, job.counts = dict(maps_per_template=1), 2, {}
            job.group_node_writes = False
            job.quotas, job.balance_straight_roots = dict(obstacle=1), False
            job.templates = [dict(recursive_collection=dict(max_nodes=5))]
            job.settings = dict(run=dict(poll_s=.05))
            job.output, job.stop, job.trainer = root, root/'STOP', None
            job.publish = lambda **kw: None
            job.shard_location = lambda split, i: (root/str(i), i)
            save_json(root/'0/supervision/label-cut.json', dict(stage='labels'))
            successor_started = Event()
            active_pools = []

            def collect(directory, split, seed, *, map_pool=None, maps_queued=None):
                self.assertIsNotNone(map_pool)
                active_pools.append(map_pool)
                if seed == 0:
                    self.assertIsNone(maps_queued)
                    return dict(obstacle=3)
                self.assertIn(seed, (1, 2, 3))
                maps_queued()
                if seed == 1:
                    self.assertTrue(successor_started.wait(3))
                if seed == 2:
                    successor_started.set()
                return dict(obstacle=4)

            job.collect_shard = collect
            with patch('tools.local_scenario_expert.fixed_axis_production.require_storage'):
                shards = job.collect_shards(root, 'train', 12)
            self.assertEqual(shards, [root/str(i) for i in range(4)])
            self.assertEqual(len(set(active_pools)), 1)
            status = read(root/'collection-status.json')
            self.assertEqual(status['admitted'], 12)
            self.assertEqual(status['available_by_quota'], {'obstacle': 15})

    def test_room_expansion_moves_only_side_walls_after_fitting_the_approach(self):
        config = dict(scene_modules=dict(room_padding_m=[1., 3.], overhead_returns_above_camera_m=[1.75, 1.95],
                                         optical_origin_body_z_m=.1),
                      local_collection=dict(history_s=1., height_m=1.5),
                      quota=dict(speed_bands_mps=[[.5, 3.5]]),
                      pilot=dict(future_route_time_s=4., minimum_endpoint_clearance_m=.65),
                      crossing=dict(after_obstacle_m=[1., 2.]), maps=dict(wall_thickness_m=.2))
        wider = dict(config, scene_modules=dict(config['scene_modules'], wall_outset_m=1.))
        pillar = dict(kind='cylinder', pose=np.eye(4), dimensions=[.3, 4.])
        for geometry in ([], [pillar]):
            scene = dict(lower_m=np.array([-20., -20., 0.]), upper_m=np.array([20., 20., 4.]), geometry=geometry)
            original_rng, wider_rng = (np.random.default_rng(37) for _ in range(2))
            original = indoor_bounds(scene, config, original_rng)
            expanded = indoor_bounds(scene, wider, wider_rng)
            np.testing.assert_allclose(np.subtract(original['lower_m'], expanded['lower_m']), [1., 1., 0.])
            np.testing.assert_allclose(np.subtract(expanded['upper_m'], original['upper_m']), [1., 1., 0.])
            np.testing.assert_array_equal(scene['lower_m'], [-20., -20., 0.])
            np.testing.assert_array_equal(scene['upper_m'], [20., 20., 4.])
            self.assertEqual(original['enclosure'], expanded['enclosure'])
            self.assertEqual(original_rng.random(), wider_rng.random())

    def test_axis_goal_at_room_limit_clears_the_native_corridor_on_oblique_rays(self):
        scene = dict(lower_m=[-9.78, -11.11, 0.], upper_m=[11.64, 4.84, 3.48], geometry=[])
        config = dict(route_planning=dict(route_boundary_margin_m=1., route_max_height_m=3.),
                      quality=dict(boundary_position_tolerance_m=1e-6),
                      pilot=dict(minimum_endpoint_clearance_m=.65, future_route_time_s=4.,
                                 reaction_time_s=2., braking_acceleration_mps2=3.),
                      fixed_axis=dict(recovery_time_s=2.))
        clearance = .31213332009745515
        lower, upper = planning_region(scene, config['route_planning'])
        np.testing.assert_allclose(lower, [-8.78, -10.11, 0.])
        np.testing.assert_allclose(upper, [10.64, 3.84, 3.])
        center_min, center_max = endpoint_center_bounds(scene, config, clearance)
        self.assertTrue(np.all(center_min - lower >= clearance))
        self.assertTrue(np.all(upper - center_max >= clearance))
        origin = np.array([-3.75, -3.51, 1.5])
        for horizontal in ((-.31,-.95), (1.,0.), (0.,1.), (.1,.99)):
            direction = np.r_[horizontal, 0.]
            direction /= np.linalg.norm(direction)
            task = dict(start=origin, intent_origin=origin, direction=direction, speed=3.5,
                        velocity=3.5*direction, goal=origin+direction)
            initialize_axis(task, scene, config, clearance)
            position = np.asarray(task['goal'])
            self.assertTrue(task['axis_goal_available'])
            self.assertGreaterEqual(np.min(np.minimum(position-lower, upper-position)), clearance)
            self.assertAlmostEqual(task['axis_goal_station_m'], min(3.5*4, task['axis_limit_m']))
            task['axis_limit_m'] = task['axis_goal_station_m']
            tolerance = config['quality']['boundary_position_tolerance_m']
            for remaining, available in [(0., False), (tolerance / 2, False), (2 * tolerance, True)]:
                task['start'] = (position - remaining * direction).tolist()
                continue_on_axis(task, config)
                self.assertEqual(task['axis_goal_available'], available)

    def test_finite_forward_crossing_and_approach_tick(self):
        task = gap_task()
        self.assertIsNone(Opening.from_task(dict(sampling=None)))
        self.assertIsNone(Opening.from_task({}))
        opening = Opening.from_task(task)
        self.assertEqual(opening.crossing_time(route([(0, 0), (2, 0)], [4.])), 2.)
        for start, end in [((0, 2), (2, 2)), ((2, 0), (0, 0)), ((1, 0), (2, 0))]:
            self.assertIsNone(opening.crossing_time(route([start, end], [2.])))
        outside_then_inside = route([(0, 2), (2, 2), (0, 0), (2, 0)], [1., 1., 1.])
        self.assertEqual(opening.crossing_time(outside_then_inside), 2.5)
        tangent = route([(0, 0), (0, 0)], [1.])
        tangent['coefficients'][0][:3, 0] = [.75, 1., -1.]
        self.assertIsNone(opening.crossing_time(tangent))
        self.assertEqual(first_crossing_window(3.02, 2., 15), {16 / 15})
        self.assertEqual(first_crossing_window(1., 2., 15), set())

    def test_stages_count_the_same_task_and_keep_failed_starts(self):
        task = gap_task()
        tracker = PlanarCoverage('map', [dict(id=i, task=task) for i in range(2)], 1e-6)
        node = dict(root_id=0, depth=0, task=task, routes=[dict(candidate_index=i) for i in range(2)])
        labels = [dict(candidate_index=i) for i in range(2)]
        pool = dict(candidates=[route([(0, 0), (2, 0)], [6.]), route([(0, 2), (2, 2)], [2.])])
        initial = tracker.observe(node, pool, dict(labels=labels), 2.)
        self.assertEqual(initial['opening_crossing_s'], [None, None])
        # An admitted gap solution can be lost during short-label mode selection.
        child = dict(node, depth=1)
        pool['candidates'][0]['durations_s'] = [4.]
        outer = tracker.observe(child, pool, dict(labels=labels[1:], qualified_candidate_indices=[0, 1]), 2.)
        self.assertEqual(outer['opening_crossing_s'], [None])
        approach = tracker.observe(child, pool, dict(labels=labels), 2.)
        self.assertEqual(approach['opening_crossing_s'], [2., None])
        # This request never admitted a two-second prefix, but its full route still counts.
        tracker.observe(dict(node, root_id=1), pool, dict(labels=[]), 2.)
        missing = root_record('unplaced', 0, dict(task['sampling'], speed_mps=.5), placed=False)
        roots = [*tracker.roots.values(), missing]
        rows = [dict(r, scene_id='map', root_id=0, depth=d) for r, d in [(initial, 0), (approach, 1)]]
        report = coverage_report(roots, rows)
        p = report['passage']
        self.assertEqual([p[k] for k in ('requested_tasks', 'placed_tasks', 'root_route_crosses_tasks',
                                        'root_label_tasks', 'cut_crossing_tasks', 'indexed_crossing_tasks')],
                         [3, 2, 2, 1, 1, 1])
        self.assertEqual([p[k] for k in ('cut_crossing_windows', 'exported_crossing_windows',
                                        'indexed_approach_windows')], [2, 1, 1])
        self.assertEqual(coverage_report(report['roots'], [])['passage']['indexed_crossing_tasks'], 0)

    def test_schedule_represents_every_blocked_speed_and_distance_cell(self):
        configs = Path(__file__).resolve().parents[2] / 'configs'
        spec = tomllib.loads((configs/'fixed-axis-perturbed-production.toml').read_text())
        policy = tomllib.loads((configs/spec['policy']).read_text())
        policy['root_schedule'] = spec['root_schedule']
        families = len(tomllib.loads((configs/spec['workflow']).read_text())['sampling']['templates'])
        tables = balanced_root_schedule(policy, families, spec['maps_per_template'], spec['splits']['train_seed'])
        cells = defaultdict(list)
        for tasks in tables:
            for task in tasks:
                if task['pattern'] != 'straight':
                    cells[task['speed_mps'], task['pattern']].append(task['approach_stratum'])
        self.assertEqual(len(cells), 21)
        for strata in cells.values():
            self.assertCountEqual(strata, ['near', 'far', 'interior_1', 'interior_2', 'interior_3', 'interior_4'])

    def test_root_height_varies_per_task_and_is_relative_to_the_floor(self):
        config = dict(crossing=dict(avoidance_patterns=['single'], after_obstacle_m=[1., 2.],
                                    approach_by_speed=[[.5, .75, 2.5]]),
                      local_collection=dict(height_m=1.5), pilot=dict(state_trials=1),
                      root_schedule=dict(interior_strata=1, height_agl_range_m=[.5, 1.5]))
        floor = 2.
        pose = np.eye(4)
        pose[2, 3] = floor + 2.
        scene = dict(lower_m=[-5., -5., floor], geometry=[dict(kind='cylinder', pose=pose, dimensions=[.3, 4.])])
        schedule = balanced_root_schedule(config, 1, 3, seed=42)
        self.assertEqual(schedule, balanced_root_schedule(config, 1, 3, seed=42))
        for requests in schedule:
            self.assertNotEqual(requests[0]['height_agl_m'], requests[1]['height_agl_m'])
        for height in [.5, 1.5, schedule[0][0]['height_agl_m']]:
            request = dict(schedule[0][0], height_agl_m=height)
            start, goal, info = next(planar_proposals(config, scene, .5, True, .3, np.random.default_rng(3), request))
            np.testing.assert_allclose([start[2], goal[2], info['height_agl_m']], [floor + height, floor + height, height])

    def test_tight_recursive_budget_keeps_handoff_and_approaching_gap(self):
        def child(stamp, **via):
            return dict(root_id=0, parent_id=0, depth=1, continues_axis=False,
                        via=dict(branch=0, route_time_s=stamp, **via))
        handoff = dict(child(3.), continues_axis=True)
        opening = child(1., opening_approach_visit=True)
        settings = dict(root_tasks=1, max_nodes=5, max_depth=1)
        children = [child(.5), opening, child(1.2, turn_decision_visit=True), handoff]
        self.assertEqual(list(bounded_axis_children(children, settings, [dict(root_id=0)])), [handoff, opening])

    def test_close_start_wins_a_scarce_slot_without_changing_the_motion_quota(self):
        policy = dict(training_mix=dict(obstacle_observations_per_group=3, straight_observations_per_group=1))
        rows = [dict(id=str(i), scene_id='map', root_id=i, depth=0, free_axis_path=False, expert_count=1,
                     category='avoidance', root_pattern='single', root_speed_mps=speed, root_approach_stratum=cell)
                for i, (speed, cell) in enumerate([(s, c) for c in ('far', 'near') for s in (.5, 1., 1.5)])]
        rows.append(dict(rows[0], id='straight', category='straight', root_pattern='straight', free_axis_path=True))
        with tempfile.TemporaryDirectory() as tmp:
            summary, selected = index_fixed_axis(Path(tmp), rows, policy, 21)
        starts = [r for r in selected if r['category'] == 'avoidance']
        self.assertEqual({r['root_approach_stratum'] for r in starts}, {'near'})
        self.assertEqual({r['root_speed_mps'] for r in starts}, {.5, 1., 1.5})
        self.assertEqual(summary['straight_observations'], 1)

    def test_index_and_merge_protect_starts_and_decisions_within_motion_quotas(self):
        policy = dict(training_mix=dict(obstacle_observations_per_group=3, straight_observations_per_group=1))
        def row(i, root, depth, category, *, crossing=None):
            return dict(id=str(i), scene_id='map-7', root_id=root, depth=depth, category=category, expert_count=1,
                        free_axis_path=category != 'avoidance', root_speed_mps=.5, root_approach_stratum='near',
                        root_pattern=('straight' if category == 'straight' else 'through_gap' if root == 0 else 'single'),
                        opening_crossing_s=[crossing], opening_approach=crossing is not None)
        raw = [row(0, 0, 0, 'avoidance'), row(1, 1, 0, 'avoidance'), row(2, 0, 1, 'avoidance', crossing=1.8),
               row(3, 0, 1, 'avoidance', crossing=.05), row(4, 0, 2, 'natural_recovery'),
               row(5, 0, 2, 'natural_recovery'), row(6, 2, 0, 'straight'), row(7, 2, 1, 'straight')]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            dst = output/'train'
            shard = dst/'shards/00000'
            source = shard/'supervision/dataset'
            (source/'maps/map-7').mkdir(parents=True)
            index, admitted = index_fixed_axis(source, raw, policy, 9, target=4)
            self.assertEqual((index['obstacle_observations'], index['straight_observations']), (3, 1))
            expected = {'0', '1', '2'}
            self.assertEqual({r['id'] for r in admitted if r['category'] == 'avoidance'}, expected)
            self.assertEqual(index_fixed_axis(source, raw, policy, 9, target=4)[1], admitted)
            save_json(source/'maps/map-7/label-cut.json', dict(rows=raw))
            # Deliberately omit the close starts and early passage in this shard manifest.
            save_json(source/'manifest.json', dict(sequences=raw[3:]))
            roots = [root_record('map-7', i, dict(speed_mps=.5, pattern=r['root_pattern']), placed=True)
                     for i, r in [(0, raw[0]), (1, raw[1]), (2, raw[6])]]
            for r in roots:
                r.update(root_route=True, root_label=True)
            save_json(source.parent/'coverage.json', coverage_report(roots, admitted))
            job = production_fixture()
            job.policy, job.templates, job.settings = policy, [dict(dataset={})], dict(labels=dict(execution_prefix_s=.2))
            job.split_mix, job.straight_camera = policy['training_mix'], None
            job.cache_settings, job.output, job.path = {}, output, output/'workflow.toml'
            job.merge(dst, 'train', 4, 9, [shard])
            final = read(dst/'dataset/manifest.json')['sequences']
            self.assertEqual(final, admitted)
            self.assertEqual(read(dst/'coverage.json')['passage']['indexed_approach_tasks'], 1)

    def test_recovery_and_unseen_obstacles_do_not_fill_the_two_straight_quotas(self):
        mix = dict(obstacle_observations_per_group=3, empty_straight_observations_per_group=1,
                   visible_straight_observations_per_group=1)
        def row(i, category, environment=None):
            return dict(id=str(i), scene_id='map', root_id=i, category=category, expert_count=1,
                        free_axis_path=category != 'avoidance', straight_environment=environment)
        rows = [row(0, 'avoidance'), row(1, 'avoidance'), row(2, 'natural_recovery'),
                row(3, 'straight', 'empty_straight'), row(4, 'straight', 'visible_straight'),
                row(5, 'straight', 'outside_camera_view'), row(6, 'straight', 'obstacle')]
        with tempfile.TemporaryDirectory() as tmp:
            summary, selected = index_fixed_axis(Path(tmp), rows, dict(training_mix=mix), 9, target=5)
            self.assertEqual(summary['available_by_quota'], dict(obstacle=3, empty_straight=1, visible_straight=1))
            self.assertEqual({r['id']: r['quota_group'] for r in selected},
                             {'0':'obstacle', '1':'obstacle', '2':'obstacle', '3':'empty_straight', '4':'visible_straight'})
            with self.assertRaisesRegex(ValueError, 'Cannot select exactly'):
                index_fixed_axis(Path(tmp), [r for r in rows if r['id'] != '3'], dict(training_mix=mix), 9, target=5)


if __name__ == '__main__':
    unittest.main()
