"""Construction and strict checkpoint loading for the fixed-axis variant."""

from pathlib import Path
import tomllib

import torch

from microfly.resources import recorded_asset_path
from microfly_flyvis.config import PrimitiveConfig

from .visual_preference import VisualPreferenceModel


SCHEMA = VisualPreferenceModel.schema
INPUT_CONTRACT = 'fixed_world_axis_signed_cross_track_v1'


def direct_model_type(scoring):
    if scoring != VisualPreferenceModel.scoring_contract:
        raise ValueError(f'Unexpected fixed-axis preference contract: {scoring}')
    return VisualPreferenceModel


def load_profile(path):
    path = recorded_asset_path(Path(path).resolve())
    with path.open('rb') as stream:
        profile = tomllib.load(stream)
    if profile['schema'] != SCHEMA or profile['input_contract'] != INPUT_CONTRACT:
        raise ValueError('This profile does not declare the fixed-axis model and observation contracts.')
    profile['camera'] = (path.parent / profile['camera']).resolve(strict=True)
    return profile


def build_model(profile, graph, checkpoint=None):
    """Construct the current model and, when supplied, load its full checkpoint strictly."""
    if profile['schema'] != SCHEMA:
        raise ValueError(f"Expected the {SCHEMA} model profile.")
    graph = recorded_asset_path(Path(graph).resolve()).resolve(strict=True)
    config = PrimitiveConfig(**profile['model'], graph=graph, camera=profile['camera'])
    model_type = direct_model_type(profile['scoring'])
    model = model_type(config, profile['trajectory'], profile['dynamics'], profile['candidates'],
                       scoring=profile['scoring'])
    if checkpoint is not None:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(payload['model'], strict=True)
        model.eval()
    return model
