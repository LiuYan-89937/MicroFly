"""Stratified random forests with an explicit surface-separation contract."""
import numpy as np


def separated_pillars(size, density_range, radius_range, surface_gap, rng):
    size = np.asarray(size, dtype=float)
    density = float(rng.uniform(*density_range))
    count = round(density*np.prod(size))
    if size.shape != (2,) or np.any(size <= 0) or count < 1 or surface_gap < 0:
        raise ValueError('Invalid forest dimensions, density or surface gap.')
    shape = np.ceil(np.sqrt(count/np.prod(size))*size).astype(int)
    pitch = size/shape
    jitter = (pitch-(2*radius_range[1]+surface_gap))/2
    if np.any(jitter < 0):
        raise ValueError('Requested density cannot satisfy stratified surface spacing.')
    cells = np.array(np.meshgrid(*[np.arange(n) for n in shape])).reshape(2, -1).T
    cells = cells[rng.choice(len(cells), count, replace=False)]
    centers = -size/2+(cells+.5)*pitch+rng.uniform(-jitter, jitter, (count, 2))
    radii = rng.uniform(*radius_range, count)
    return centers, radii, dict(requested_density_per_m2=density,
        actual_density_per_m2=count/float(np.prod(size)), count=count,
        surface_gap_m=surface_gap, distribution='stratified_uniform_jitter')
