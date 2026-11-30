"""Continuous visual cache preparation for expert and on-policy observations."""

from pathlib import Path


def cache_source_files():
    import microfly_flyvis

    directories = (Path(__file__).parent, Path(microfly_flyvis.__file__).parent)
    return sorted(path for directory in directories for path in directory.glob("*.py"))
