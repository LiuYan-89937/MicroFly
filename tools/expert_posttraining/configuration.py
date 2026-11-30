"""Explicit collection contracts and exact per-map quotas; no learner settings."""
from pathlib import Path
import json
import shutil
import tomllib

from tools.base_online_finetune.config import load_runtime, bootstrap


def collection_camera(model_config, config):
    camera = json.loads(model_config.camera.read_text())
    source = config['rendering'].get('indoor_visibility')
    calibration = json.loads(Path(source).read_text()) if source else None
    if calibration and (stereo := calibration.get('observation_model')):
        if stereo['sensor'] != camera['sensor']:
            raise ValueError('Recorded depth calibration belongs to a different sensor.')
        camera = dict(camera, camera=stereo['camera'], body_from_optical=stereo['body_from_optical'],
                      intrinsics_source=stereo['schema'])
    return camera, calibration


def load(path):
    path = Path(path).resolve(strict=True)
    config = tomllib.loads(path.read_text())
    resolve = lambda value: (path.parent/value).resolve()
    settings = config['dataset']
    if 'storage_mount' in settings:
        settings['storage_mount'] = str(resolve(settings['storage_mount']))
    if sum(config['quota']['families'].values()) != settings['training_labels']:
        raise ValueError('Family quotas must total the requested training observations.')
    bands = config['quota']['speed_bands_mps']
    if any(n % len(bands) for n in config['quota']['families'].values()):
        raise ValueError('Family quotas must divide equally between speed bands.')
    runtime = load_runtime(resolve(settings['runtime']))
    bootstrap(runtime)
    output = resolve(settings['output'])
    quotas = {('train', str(band), family): count//len(bands)
              for family, count in config['quota']['families'].items()
              for band in range(len(bands))}
    jobs = []
    count = config['maps']['maps_per_family']
    # Interleave families to expose representation/planning failures early in
    # the actual collection, not in a separate special-case experiment.
    for index in range(count):
        for family, target in config['quota']['families'].items():
            per_band = target//len(bands)
            prefix = settings.get('scene_prefix', '')
            jobs.append(dict(id=f'{prefix}{family}-{index:03d}', family=family, map_index=index,
                             targets=[per_band//count+int(index < per_band % count)]*len(bands)))
    return path, config, runtime, output, quotas, jobs


def require_storage(config, output):
    mount = Path(config['dataset']['storage_mount'])
    if not mount.is_dir() or not output.is_relative_to(mount):
        raise RuntimeError(f'Choose a collection output inside the configured storage root {mount}.')
    if shutil.disk_usage(mount).free < config['dataset']['minimum_free_gib']*1024**3:
        raise RuntimeError('Collection reached the configured free-space reserve.')
