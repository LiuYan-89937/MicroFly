"""Attribute a demonstrated straight window to an empty map or a visible physical obstacle."""
from collections import Counter
import json

import numpy as np

from microfly.artifacts import file_identity, save_json
from .axis_mix import MOTION_QUOTA, observation_quota
from .cruise import visible_obstacle_count


def camera_geometry(model):
    return {key: model[key] for key in ('camera', 'body_from_optical', 'near_m', 'far_m')}


def straight_environment(origin, rotation, *, scene, camera):
    if not scene['geometry']:
        return 'empty_straight'
    return 'visible_straight' if visible_obstacle_count(scene, origin, rotation, camera) else 'outside_camera_view'


def classify_shard(supervision, camera, quotas):
    receipt = supervision/'label-cut.json'
    output = supervision/'straight-environments.json'
    identity = dict(cut=file_identity(receipt), camera=camera_geometry(camera), quotas=quotas)
    if output.exists():
        saved = json.loads(output.read_text())
        if saved['source'] == identity:
            return saved
    counts = Counter()
    kinds = {}
    for result in sorted((supervision/'dataset/maps').glob('*/label-cut.json')):
        cut = json.loads(result.read_text())
        indexed = cut.get('straight_camera') == identity['camera']
        scene = None if indexed else json.loads((result.parent/'scene.json').read_text())
        for row in cut['rows']:
            if MOTION_QUOTA.get(row['category']) == 'straight':
                if indexed:
                    kind = row['straight_environment']
                elif scene['geometry']:
                    record = supervision/'dataset'/row['file']
                    labels = record.parent/json.loads(record.read_text())['label_file']
                    with np.load(labels, allow_pickle=False) as data:
                        kind = straight_environment(data['origin_world_m'][0], data['world_from_body'][0],
                                                    scene=scene, camera=camera)
                else:
                    kind = 'empty_straight'
                kinds[row['id']] = kind
                row['straight_environment'] = kind
            key = observation_quota(row, quotas)
            if key is not None:
                counts[key] += 1
    result = dict(source=identity, available_by_quota=counts, straight_environments=kinds)
    save_json(output, result)
    return result
