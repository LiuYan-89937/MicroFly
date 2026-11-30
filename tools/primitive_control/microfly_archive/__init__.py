"""Expose the preserved simulator package to spawned Gazebo request workers."""

import os
from pathlib import Path

root = Path(os.environ['MICROFLY_ARCHIVE_ROOT']).resolve(strict=True)
__path__ = [str(root / 'src' / 'microfly')]
