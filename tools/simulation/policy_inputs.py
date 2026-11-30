"""Inputs and diagnostics associated with one depth exposure."""
import torch

from microfly_fixed_axis import VisualPreferenceModel, VisualPreferencePrediction
from microfly_fixed_axis.direct import ExecutedBoundaryModel
from microfly_fixed_axis.observed_depth import median_observed_depth


def exposure_execution_inputs(model, depth_frame, height_offset_m):
    """Decoder inputs from the same immutable exposure as the visual snapshot."""
    inputs = {}
    if isinstance(model, VisualPreferenceModel):
        if depth_frame is None:
            raise ValueError('The visual preference model needs the depth image from this exposure.')
        inputs['scene_depth_m'] = torch.tensor([[median_observed_depth(depth_frame)]], dtype=torch.float32)
    if isinstance(model, ExecutedBoundaryModel) and height_offset_m is not None:
        inputs['height_offset_m'] = torch.tensor([[height_offset_m]], dtype=torch.float32)
    return inputs


def candidate_scores(forecast):
    if isinstance(forecast, VisualPreferencePrediction):
        return {'preference_logits': forecast.preference_logits.tolist()}
    return {'risks': forecast.collision_scores.tolist()}
