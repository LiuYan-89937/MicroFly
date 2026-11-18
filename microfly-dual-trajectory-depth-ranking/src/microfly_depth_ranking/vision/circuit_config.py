"""Configuration for fixed depth encoding and continuous FlyVis integration."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RetinaConfig:
    column_pitch_px: float
    aperture_px: int
    neutral_stimulus: float

    def __post_init__(self):
        if not isfinite(self.column_pitch_px) or self.column_pitch_px <= 0:
            raise ValueError('Retinal pitch must be finite and positive.')
        if type(self.aperture_px) is not int or self.aperture_px <= 0 or self.aperture_px % 2 != 1:
            raise ValueError('Retinal aperture must be a positive odd integer.')
        if not isfinite(self.neutral_stimulus) or not 0 <= self.neutral_stimulus <= 1:
            raise ValueError('Neutral stimulus must lie in [0, 1].')


@dataclass(frozen=True)
class CircuitConfig:
    sample_period_s: float
    integration_substeps: int
    warmup_frames: int
    strength_mode: str

    def __post_init__(self):
        if not isfinite(self.sample_period_s) or self.sample_period_s <= 0:
            raise ValueError('Sample period must be finite and positive.')
        if type(self.integration_substeps) is not int or self.integration_substeps <= 0:
            raise ValueError('Integration substeps must be a positive integer.')
        if type(self.warmup_frames) is not int or self.warmup_frames < 0:
            raise ValueError('Warmup frame count must be nonnegative.')
        if self.strength_mode != 'shared':
            raise ValueError('Preserve the official shared synaptic strength groups.')

    @property
    def integration_dt_s(self):
        return self.sample_period_s / self.integration_substeps
