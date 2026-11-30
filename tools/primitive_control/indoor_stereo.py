"""Rectified stereo visibility and surface dropout for the onboard indoor D430."""
import numpy as np
from scipy.special import ndtri

from .depth_disturbance import SpectrumDisturbance


def stereo_shadow(depth, columns, focal_baseline):
    """Left-view samples outside the right image or behind a nearer right-view silhouette."""
    finite = np.isfinite(depth) & (depth > 0)
    disparity = np.zeros_like(depth)
    np.divide(focal_baseline, depth, out=disparity, where=finite)
    right_u = np.where(finite, columns - disparity, np.inf)
    right_envelope = np.minimum.accumulate(right_u[:, ::-1], axis=1)[:, ::-1]
    shadow = right_u < 0
    shadow[:, :-1] |= right_u[:, :-1] >= right_envelope[:, 1:]
    return finite & shadow


class IndoorStereoDisturbance(SpectrumDisturbance):
    def __init__(self, configuration, shape, near, far, *, calibration, flight, strength):
        self.profile = calibration['profiles'][flight]
        if (list(shape) != calibration['shape'] or (near, far) != (calibration['near_m'], calibration['far_m'])
                or calibration['schema'] != 'd430-indoor-stereo-v2'):
            raise ValueError('Indoor stereo calibration does not match the depth raster or sensor range.')
        self.columns = np.asarray(calibration['columns'], dtype=np.float32)
        self.focal_baseline = calibration['camera']['fx'] * calibration['baseline_m']
        ranges = np.asarray(self.profile['range_centers_m'])
        probabilities = strength * np.asarray(self.profile['surface_loss_fraction'])
        if (len(self.columns) != shape[1] or ranges.ndim != 2 or ranges.shape[0] != 2
                or np.any(np.diff(ranges,axis=1) <= 0) or probabilities.shape != ranges.shape
                or not np.all((probabilities >= 0) & (probabilities <= 1))):
            raise ValueError('Invalid calibrated range response.')
        rho_x, rho_y, _ = self.profile['latent_correlation_xy_time']
        def amplitude(length, rho):
            # Spectrum of a field with lag-k correlation rho**k.
            return 1 / np.sqrt((1-rho)**2 + 4*rho*np.sin(np.pi*np.fft.fftfreq(length))**2)
        spectrum = np.outer(amplitude(shape[0],rho_y), amplitude(shape[1],rho_x))
        super().__init__(configuration, shape, near, far, spectrum=spectrum)
        self.step = self.config.depth_quantization_m
        if self.step <= 0:
            raise ValueError('Calibrated depth response requires the sensor quantization step.')
        samples = self.step*np.arange(int(np.ceil(far/self.step))+1)
        self.threshold = np.stack([ndtri(1-np.interp(samples, z, p)) for z,p in zip(ranges,probabilities,strict=True)])

    def _dropouts(self, raw, known, edges, edge_field, hole_field, select_holes):
        if select_holes is not None:
            raise ValueError('The calibrated stereo model already defines the missing-return process.')
        finite = known & np.isfinite(raw)
        shadow = stereo_shadow(raw, self.columns, self.focal_baseline)
        index = np.rint(np.minimum(np.where(finite,raw,0), self.far)/self.step).astype(np.intp)
        holes = finite & ~shadow & (hole_field > self.threshold[edges.astype(np.intp), index])
        return shadow, holes, {}
