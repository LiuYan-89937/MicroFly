"""Resolve collection assets and make required simulator interfaces available."""
import os
from pathlib import Path
import sys
import tomllib
from microfly.resources import recorded_asset_path


def load_runtime(path):
    path = Path(path).resolve(strict=True)
    config = tomllib.loads(path.read_text())
    for section, names in {
        'paths': ('model_variant', 'model_config'),
        'simulator': ('archive', 'vehicle_asset', 'limits_config', 'world_template'),
    }.items():
        for name in names:
            item = recorded_asset_path((path.parent / config[section][name]).resolve())
            config[section][name] = str(item.resolve(strict=True))
    for name in ('cpu_threads', 'history_frames'):
        if type(config['runtime'][name]) is not int or config['runtime'][name] < 1:
            raise ValueError(f'runtime.{name} must be a positive integer.')
    return config


def bootstrap(config):
    root = Path(__file__).resolve().parents[2]
    os.environ['MICROFLY_ARCHIVE_ROOT'] = config['simulator']['archive']
    for directory in (root / 'src', Path(config['paths']['model_variant']).parent, root / 'tools/primitive_control'):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    site = config['simulator']['python_site']
    if site and site not in sys.path:
        sys.path.append(site)
