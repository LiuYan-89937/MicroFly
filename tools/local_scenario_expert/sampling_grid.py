"""Exact fixed-axis observation quotas and matching root requests."""
from collections import Counter
from math import gcd
from functools import reduce
import numpy as np

from .perturbations import SOURCES


class SamplingGrid(dict):
    def __init__(self, mix):
        recipe = mix['speed_motion_grid']
        self.centers = np.array(recipe['centers_mps'])
        if (not np.all(np.diff(self.centers) > 0) or sum(recipe['avoidance_percent']) != 100
                or sum(recipe['source_percent']) != 100):
            raise ValueError('Inconsistent speed centers or observation fractions')
        self.actions = ('single', 'multi_module', 'through_gap')
        quantities = {}
        for b, counts in enumerate(recipe['counts']):
            avoid, recovery, empty, visible = counts
            actions = {k: avoid * p / 100 for k, p in zip(self.actions, recipe['avoidance_percent'], strict=True)}
            actions.update(natural_recovery=recovery, empty_straight=empty, visible_straight=visible)
            for motion, count in actions.items():
                for source, percent in zip(SOURCES, recipe['source_percent'], strict=True):
                    value = count * percent / 100
                    if not value.is_integer() or value <= 0:
                        raise ValueError('Each requested source/behavior/speed cell must have a positive integer target')
                    quantities[f'{b}/{motion}/{source}'] = int(value)
        if len(recipe['counts']) != len(self.centers):
            raise ValueError('Missing quota row for a calibrated speed')
        per_group = reduce(gcd, quantities.values())
        super().__init__((k, v // per_group) for k, v in quantities.items())

    @staticmethod
    def physical_cell(row):
        from .axis_recovery import MOTION_CONTRACT
        if row.get('motion_contract') != MOTION_CONTRACT:
            raise ValueError('Stratified sampling requires classified physical expert windows')
        motion = row['category']
        if motion == 'avoidance':
            if row.get('selected_route_approaches_opening') or any(x is not None for x in row.get('opening_crossing_s', [])):
                motion = 'through_gap'
            elif row['axis_obstacle_count'] >= 2:
                motion = 'multi_module'
            elif row['axis_obstacle_count'] == 1:
                motion = 'single'
            else:
                return None
        elif motion == 'straight':
            motion = row.get('straight_environment')
        return f"{row['speed_bin']}/{motion}/{row['perturbation_source']}"

    def classify(self, row):
        key = self.physical_cell(row)
        return key if key in self else None

    def schedule(self, policy, templates, rounds, seed, available):
        rng = np.random.default_rng(seed)
        edges = np.r_[self.centers[0], (self.centers[:-1]+self.centers[1:])/2, self.centers[-1]]
        approaches = np.asarray(policy['crossing']['approach_by_speed'])
        from .planar_modules import approach_range
        if not np.array_equal(approaches[:, 0], self.centers):
            raise ValueError('Sampling speed centers differ from calibrated approach distances')
        bins = policy['root_schedule']['interior_strata']
        levels = policy['root_schedule']['height_agl_range_m']
        projected = Counter(available)
        keys = list(self)
        rng.shuffle(keys)
        requests = []
        def least(options):
            return min(options, key=lambda key: projected[key] / self[key])
        for i in range(len(templates)*rounds):
            settings = templates[i % len(templates)]['recursive_collection']
            n = settings['root_tasks']
            empty_map = least(keys).split('/')[1] == 'empty_straight'
            compatible = [k for k in keys if (k.split('/')[1] == 'empty_straight') == empty_map]
            tasks = []
            for _ in range(n):
                k = least(compatible)
                band, action, source = k.split('/')
                b = int(band)
                speed = float(rng.uniform(*edges[b:b+2]))
                straight = action in ('empty_straight', 'visible_straight')
                pattern = str(rng.choice(self.actions)) if action == 'natural_recovery' else action
                task = dict(pattern='straight' if straight else pattern, speed_mps=speed,
                            height_agl_m=float(rng.uniform(*levels)), source=source, requested_motion=action)
                if straight:
                    task['environment'] = 'empty' if empty_map else 'obstacles'
                else:
                    lo, hi = approach_range(policy['crossing'], speed)
                    stratum = int(rng.integers(bins+2))
                    u = (0. if stratum == 0 else 1. if stratum == bins+1 else (stratum-1+rng.random())/bins)
                    task.update(approach_distance_m=float(np.clip(lo+(hi-lo)*u, lo, hi)),
                                approach_stratum='near' if u == 0 else 'far' if u == 1 else f'interior_{stratum}')
                tasks.append(task)
                projected[k] += settings['max_nodes'] / n
            requests.append(tasks)
        return requests
