"""Construct an ordinary PyTorch reference model from an explicit contract."""

from pathlib import Path
import tomllib

import torch

from .config import PrimitiveConfig
from .preference import PreferenceEncoder
from .sequence import SingleTrajectoryModel


def load_profile(path):
    """Load this package's reference configuration and resolve its camera file."""
    path = Path(path).resolve(strict=True)
    with path.open('rb') as stream:
        profile = tomllib.load(stream)
    profile['camera'] = (path.parent / profile['camera']).resolve(strict=True)
    return profile


def build_model(profile, graph, checkpoint=None):
    """Build a CPU model. Pass a released checkpoint to compare learned outputs."""
    config = PrimitiveConfig(**profile['model'], graph=Path(graph).resolve(strict=True),
                             camera=profile['camera'])
    trajectory, dynamics = profile['trajectory'], profile['dynamics']
    model = SingleTrajectoryModel(config, trajectory, dynamics)
    model.preference_encoder = PreferenceEncoder(
        profile['reference_points'], config.condition_hidden_dim,
        model.coefficient_head.gate_projection.in_features,
    )

    model.fit_condition_statistics({})
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(payload['model'], strict=True)
        model.eval()
    return model
