"""Use the same model and simulator packages in tools tests as in expert collection."""
from pathlib import Path

from tools.base_online_finetune.config import bootstrap, load_runtime


def pytest_configure():
    config = Path(__file__).resolve().parents[1] / "configs/recursive-paired-runtime.toml"
    bootstrap(load_runtime(config))
