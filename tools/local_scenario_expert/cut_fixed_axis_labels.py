"""Cut a separate supervised dataset from a completed, immutable full-route batch."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import fcntl
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import time
import tomllib

import torch

from microfly.artifacts import file_identity, save_json
from tools.expert_behavior_pilot.labels import build_labels
from tools.expert_posttraining.configuration import load, require_storage
from tools.expert_posttraining.planning import quality_data
from .export import commit_map
from .passage_batch import index_fixed_axis, write_collection_config
from .planar_coverage import coverage_report
from .selection import select_labels
from .axis_mix import MOTION_QUOTA, observation_quota, observation_quotas
from .axis_recovery import MOTION_CONTRACT


def map_receipt(target, record):
    return target/'maps'/record['id']/'label-cut.json'


def map_source(record):
    return dict(tree=record['tree'], tree_file=file_identity(record['tree']), config_file=file_identity(record['config']))


def committed_cut(target, record):
    receipt = map_receipt(target, record)
    if not receipt.is_file():
        return False
    result = json.loads(receipt.read_text())
    if result['source'] != map_source(record):
        raise ValueError(f'Committed cut belongs to a different route tree: {receipt}')
    return result.get('motion_contract') == MOTION_CONTRACT


def cut_map(record, *, target):
    if committed_cut(target, record):
        return
    receipt = map_receipt(target, record)
    source = map_source(record)
    began = time.monotonic()
    rejections = Counter()
    path, config, runtime, tree_output, *_ = load(Path(record['config']))
    from tools.teacher_training.reconstruction import ReconstructionQuality

    scene = json.loads((tree_output/'maps/local-000/scene.json').read_text())
    torch.set_num_threads(config['rendering']['cpu_threads_per_worker'])
    quality = ReconstructionQuality({'sequence_config': (path.parent/config['dataset']['sequence']).resolve()},
                                    runtime, 2)
    dataset = config['dataset']

    def labels_for_visit(source, node, pool):
        routes = json.loads((source/'selected-routes.json').read_text())
        indices = routes['visit_candidate_indices']
        if indices != [r['candidate_index'] for r in node['routes']]:
            raise ValueError(f'Committed route indices differ at {source}')
        data = quality_data({'id': scene['scene_id']}, source, 1, dataset['trajectory_sample_count'])
        kept, rejected = build_labels(pool['candidates'], indices, node['task'], quality, data, config)
        for item in rejected:
            reasons = item['reason']
            rejections.update([reasons] if isinstance(reasons, str) else reasons)
        return dict(select_labels(pool, kept, scene, config), free_axis_path=routes['free_axis_path'],
                    qualified_candidate_indices=[label['candidate_index'] for label in kept])

    roots = []
    from .straight_environment import camera_geometry, straight_environment
    profile = config['rendering'].get('indoor_visibility')
    camera = json.loads(Path(profile).read_text()).get('observation_model') if profile else None
    classifier = partial(straight_environment, scene=scene, camera=camera) if camera else None
    rows = commit_map(tree_output, target, record['id'], None, dataset['horizon_s'],
                      dataset['trajectory_sample_count'], config['quality'],
                      axis_policy=config['fixed_axis'], label_provider=labels_for_visit, root_evidence=roots,
                      classify_straight=classifier)
    save_json(receipt, dict(source=source, motion_contract=MOTION_CONTRACT, rows=rows, roots=roots, rejected=dict(rejections),
                            straight_camera=camera_geometry(camera) if camera else None, wall_s=time.monotonic()-began))


def run(routes_dir, output, *, collect_routes=None, map_pool=None, defer_mix=False, training_mix=None):
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/'label-cut.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cut_batch(routes_dir, root, collect_routes, map_pool, defer_mix, training_mix)


def cut_batch(routes_dir, root, collect_routes, map_pool=None, defer_mix=False, training_mix=None):
    target = root/'dataset'
    source = str(routes_dir.resolve())
    progress = root/'label-cut.json'
    selection = dict(deferred=defer_mix, training_mix=training_mix)
    if progress.exists():
        existing = json.loads(progress.read_text())
        if existing['source'] != source:
            raise ValueError('This label directory belongs to another route batch.')
        if (existing['stage'] == 'labels' and existing.get('motion_contract') == MOTION_CONTRACT
                and existing.get('selection') == selection):
            return
    elif target.exists():
        raise FileExistsError(target)
    save_json(progress, dict(source=source, stage='cutting'))
    target.mkdir(exist_ok=True)
    batch = routes_dir/'routes-batch.json'
    if collect_routes is not None and not batch.is_file():
        collect_routes(after_routes=partial(cut_map, target=target))
    info = json.loads(batch.read_text())
    if info['stage'] != 'routes':
        raise ValueError('A completed full-route batch is required.')
    _, config, *_ = load(Path(info['maps'][0]['config']))
    require_storage(config, root)
    began = time.monotonic()
    pending = [record for record in info['maps'] if not committed_cut(target, record)]
    if pending:
        workers = nullcontext(map_pool) if map_pool is not None else ProcessPoolExecutor(
            max_workers=min(info['workers'], len(pending)), mp_context=get_context('spawn'))
        with workers as pool:
            for _ in pool.map(partial(cut_map, target=target), pending):
                pass
    raw, rejected, map_seconds = [], Counter(), 0.
    roots = list(info.get('unplaced_roots', []))
    for record in info['maps']:
        result = json.loads(map_receipt(target, record).read_text())
        if result['source'] != map_source(record):
            raise ValueError(f'Route tree changed after labels were cut: {record["id"]}')
        raw.extend(result['rows'])
        roots.extend(result.get('roots', ()))
        rejected.update(result['rejected'])
        map_seconds += result['wall_s']
    policy = info['policy'] if training_mix is None else dict(info['policy'], training_mix=training_mix)
    if defer_mix:
        # Production selects the final quotas across shards, including shards dedicated to straight flight.
        rows = [row for row in raw if row['category'] in MOTION_QUOTA]
        quotas = observation_quotas(policy['training_mix'])
        available = Counter(group for row in rows if (group := observation_quota(row, quotas)) is not None)
        mix = dict(observations=len(rows), available_by_quota={key: available[key] for key in quotas}, deferred=True)
        (target/'training-index.json').unlink(missing_ok=True)
    else:
        mix, rows = index_fixed_axis(target, raw, policy, info['seed'])
    if roots:
        save_json(root/'coverage.json', coverage_report(roots, rows))
    if not defer_mix:
        workflow = Path(info['workflow'])
        config['dataset']['collection_stage'] = 'labels'
        cache = tomllib.loads(workflow.read_text())['cache']
        write_collection_config(root, info['seed'], cache, config, policy, len(rows))
    save_json(target/'manifest.json', dict(sequences=rows, splits={info['split']: sorted({r['scene_id'] for r in rows})}))
    save_json(progress, dict(source=source, stage='labels', motion_contract=MOTION_CONTRACT, selection=selection,
              raw_observations=len(raw),
              training_mix=mix, rejected=dict(rejected), wall_s=time.monotonic()-began,
              post_batch_maps=len(pending), map_cut_worker_s=map_seconds))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mix-policy', type=Path, help='Use the training_mix table from this TOML for indexing.')
    parser.add_argument('--defer-mix', action='store_true', help='Report availability before enforcing split quotas.')
    args = parser.parse_args()
    mix = tomllib.loads(args.mix_policy.read_text())['training_mix'] if args.mix_policy else None
    run(args.routes, args.output, defer_mix=args.defer_mix, training_mix=mix)
