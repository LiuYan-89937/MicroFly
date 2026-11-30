"""Resolve resource names stored in immutable experiment contracts."""
import json
from pathlib import Path


def recorded_asset_path(value):
    path = Path(value)
    if path.exists() or not path.is_absolute():
        return path
    for root in path.parents:
        registry = root / 'assets/relocations.json'
        if registry.is_file():
            aliases = json.loads(registry.read_text())
            relative = path.relative_to(root).as_posix()
            if relative in aliases:
                return (root / aliases[relative]).resolve(strict=True)
            break
    return path


def model_contract_matches(recorded, current):
    if recorded == current:
        return True
    if not isinstance(recorded.get('graph'), (str, Path)):
        return False
    return dict(recorded, graph=str(recorded_asset_path(recorded['graph']))) == current
