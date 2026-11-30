"""Balance fixed-axis observations by demonstrated motion, independently of head supervision."""
from collections import Counter, defaultdict
from itertools import islice, zip_longest
import json

import numpy as np

from microfly.artifacts import save_json
from .axis_recovery import MOTION_CONTRACT
from .sampling_grid import SamplingGrid


MOTION_QUOTA = {'straight': 'straight', 'visible_straight': 'straight', 'open_view_straight': 'straight',
                'avoidance': 'obstacle', 'natural_recovery': 'obstacle'}


def sample_groups(groups, count, rng):
    shuffled = [[rows[index] for index in rng.permutation(len(rows))] for rows in groups.values()]
    batches = zip_longest(*shuffled)
    return list(islice((row for batch in batches for row in batch if row is not None), count))


def sample_planar_groups(groups, count, rng):
    """Reserve blocked starts, crossing windows and one demonstrated settling window per root within budget."""
    starts = defaultdict(list)
    passages = {}
    settled = defaultdict(list)
    for members in groups.values():
        for row in members:
            if 'root_pattern' not in row:
                continue
            if row.get('return_settled'):
                settled[row['scene_id'], row['root_id']].append(row)
            if row['depth'] == 0 and row['root_pattern'] != 'straight':
                starts[row['root_speed_mps'], row['root_approach_stratum']].append(row)
            crossings = [t for t in row.get('opening_crossing_s', ()) if t is not None]
            if crossings:
                key = row['scene_id'], row['root_id']
                rank = (row['opening_approach'], max(crossings), row['depth'] == 0)
                if key not in passages or rank > passages[key][0]:
                    passages[key] = rank, row

    # One pass through all speed/distance cells before a second start from any cell.
    # With a small remaining quota the near endpoints come first; speeds rotate with the seed.
    cells = list(starts)
    rng.shuffle(cells)
    cells.sort(key=lambda cell: cell[1] != 'near')
    roots = sample_groups({key: starts[key] for key in cells}, count, rng)
    gaps = [row for _, row in passages.values()]
    rng.shuffle(gaps)
    finishes = [members[int(rng.integers(len(members)))] for members in settled.values()]
    rng.shuffle(finishes)
    reserved = {}
    for pair in zip_longest(roots, gaps, finishes):
        for row in pair:
            if row is not None:
                reserved[row['id']] = row
                if len(reserved) == count:
                    return list(reserved.values())
    remaining = {key: [r for r in members if r['id'] not in reserved] for key, members in groups.items()}
    return [*reserved.values(), *sample_groups(remaining, count - len(reserved), rng)]


def straight_axis_windows(pva, rotation, direction, offset, tolerances):
    """Check every sample of an expert window in the original horizontal axis frame."""
    normal = np.array([-direction[1], direction[0], 0.]) @ rotation
    lateral = np.einsum('nktc,nc->nkt', pva, normal)
    lateral[:, 0] += np.asarray(offset)[:, None]
    limits = [tolerances['boundary_position_tolerance_m'], tolerances['boundary_velocity_tolerance_mps'],
              tolerances['boundary_acceleration_tolerance_mps2']]
    on_axis = (np.max(np.abs(lateral), axis=-1) <= limits).all(axis=1)
    forward = np.einsum('ntc,nc->nt', pva[:, 1], np.asarray(direction) @ rotation)
    return on_axis & (forward.min(axis=1) >= -limits[1]) & (forward.max(axis=1) > limits[1])


def observation_category(free, straight, obstacle_context):
    if free and straight:
        return 'straight'
    if obstacle_context:
        return 'natural_recovery' if free else 'avoidance'
    return 'unattributed_correction'


def observation_quotas(mix):
    if 'speed_motion_grid' in mix:
        return SamplingGrid(mix)
    if 'natural_recovery_observations_per_group' in mix:
        keys = ('avoidance', 'natural_recovery', 'empty_straight', 'visible_straight')
        quotas = {key: mix[f'{key}_observations_per_group'] for key in keys}
    elif 'empty_straight_observations_per_group' in mix or 'visible_straight_observations_per_group' in mix:
        quotas = {k: mix[f'{k}_observations_per_group'] for k in ('obstacle', 'empty_straight', 'visible_straight')}
    elif 'straight_observations_per_group' in mix or 'obstacle_observations_per_group' in mix:
        quotas = dict(obstacle=mix['obstacle_observations_per_group'], straight=mix['straight_observations_per_group'])
    else:
        # Saved route batches carry the original names. A newly cut index uses the new motion categories.
        quotas = dict(obstacle=mix['avoidance_observations_per_group'], straight=mix['free_axis_observations_per_group'])
    if any(type(count) is not int or count <= 0 for count in quotas.values()):
        raise ValueError('The training mix requires positive integer observation quotas.')
    return quotas


def available_groups(available, quotas):
    return min(available.get(key, 0) // count for key, count in quotas.items())


def observation_quota(row, quotas):
    if isinstance(quotas, SamplingGrid):
        return quotas.classify(row)
    category = MOTION_QUOTA.get(row['category'])
    if category == 'obstacle' and 'natural_recovery' in quotas:
        if row.get('motion_contract') != MOTION_CONTRACT:
            raise ValueError('Separate recovery quotas require expert motion evidence. Recut the saved routes.')
        return row['category']
    if category == 'straight' and 'visible_straight' in quotas:
        environment = row.get('straight_environment')
        return environment if environment in ('empty_straight', 'visible_straight') else None
    return category


def write_training_index(output, episodes, mix, tolerances, seed):
    rows = []
    for episode in episodes:
        directory = output / episode
        record = json.loads((directory/'record.json').read_text())
        with np.load(directory/'labels.npz', allow_pickle=False) as labels, \
                np.load(directory/'states.npz', allow_pickle=False) as states:
            frames = labels['frame']
            free = labels['free_axis_path']
            counts = labels['expert_mask'].sum(axis=1)
            straight = straight_axis_windows(labels['expert_pva'][:, 0], states['world_from_body'][frames],
                record['axis_direction_world'], labels['cross_track_m'][:, 0], tolerances)
            visible = states['visible_pillar_pixels'][frames] > 0
            hidden_recovery = labels['post_pass_off_axis']
        if free.dtype != np.bool_ or free.shape != frames.shape or not (counts[free] == 1).all():
            raise ValueError(f'{episode}: a free-axis observation must have exactly one admitted expert.')
        for i, frame in enumerate(frames):
            accepted_free_path = bool(free[i])
            # Nominal pilot episodes start on the axis; deliberately displaced probes are exported separately.
            category = observation_category(accepted_free_path, straight[i], bool(record['pillars_axis_m']))
            if category == 'straight':
                category = 'visible_straight' if visible[i] else 'open_view_straight'
            rows.append(dict(episode=episode, case=record['case'], label_index=i, frame=int(frame),
                free_axis_path=accepted_free_path, category=category, expert_count=int(counts[i]),
                post_pass_off_axis=bool(hidden_recovery[i])))

    summary, _ = balanced_observations(output, rows, mix, seed, ('category', 'case', 'post_pass_off_axis'))
    return summary


def balanced_observations(output, observations, mix, seed, group_fields, *, target=None, planar=False):
    quotas = observation_quotas(mix)
    groups = {name: defaultdict(list) for name in quotas}
    excluded = Counter()
    for row in observations:
        category = row['category']
        quota = observation_quota(row, quotas)
        if quota is None:
            excluded[category] += 1
            continue
        key = tuple(row[field] for field in group_fields)
        groups[quota][key].append(dict(row, quota_group=quota))
    available = {key: sum(map(len, grouped.values())) for key, grouped in groups.items()}
    group_count = available_groups(available, quotas)
    if target is not None:
        groups_needed, remainder = divmod(target, sum(quotas.values()))
        if target <= 0 or remainder or groups_needed > group_count:
            raise ValueError(f'Cannot select exactly {target} observations with quotas {quotas} from {available}.')
        group_count = groups_needed
    if group_count == 0:
        raise ValueError(f'Insufficient admitted observations for the fixed-axis mix: {available}.')
    rng = np.random.default_rng(seed)
    sampler = sample_planar_groups if planar else sample_groups
    rows = [row for key, quota in quotas.items() for row in sampler(groups[key], group_count*quota, rng)]
    rows = [rows[int(i)] for i in rng.permutation(len(rows))]
    totals = Counter(row['category'] for row in rows)
    summary = dict(observations=len(rows), available_by_quota=available,
                   excluded=dict(excluded), by_category=dict(totals),
                   free_axis_observations=sum(row['free_axis_path'] for row in rows),
                   dual_observations=sum(row['expert_count'] == 2 for row in rows))
    summary.update({f'{key}_observations': group_count*quantity for key, quantity in quotas.items()})
    if isinstance(quotas, SamplingGrid) or 'natural_recovery' in quotas:
        summary['obstacle_observations'] = totals['avoidance'] + totals['natural_recovery']
    summary['straight_observations'] = len(rows) - summary['obstacle_observations']
    if 'post_pass_off_axis' in group_fields:
        summary['post_pass_off_axis'] = sum(row['post_pass_off_axis'] for row in rows)
    save_json(output/'training-index.json', dict(schema='fixed_axis_training_index_v2', mix=quotas,
                                                summary=summary, observations=rows))
    return summary, rows
