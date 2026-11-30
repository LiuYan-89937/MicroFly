"""Analytic optical depth and the calibrated power spectrum of missing returns."""
import numpy as np


def radial_spectrum(mask):
    """Discard location and orientation, retaining only spatial scale power."""
    h, w = mask.shape
    radius = np.rint(np.hypot(np.fft.fftfreq(h)[:, None],
                             np.fft.fftfreq(w)[None, :]) * min(h, w)).astype(int)
    power = abs(np.fft.fft2(mask.astype(float) - mask.mean())) ** 2
    counts = np.bincount(radius.ravel())
    means = np.bincount(radius.ravel(), weights=power.ravel()) / np.maximum(counts, 1)
    means[0] = 0
    return np.sqrt(means[radius])


def scene_planes(scene):
    """Return the same inward-facing planes for depth and signed clearance."""
    yield (0., 0., scene['floor_z_m']), (0., 0., 1.)
    if scene.get('wall_x_m') is not None:
        yield (scene['wall_x_m'], 0., 0.), (-1., 0., 0.)
    for plane in scene.get('additional_planes', ()):
        point = np.asarray(plane['point_m'], dtype=float)
        normal = np.asarray(plane['normal'], dtype=float)
        length = np.linalg.norm(normal)
        if (point.shape != (3,) or normal.shape != (3,) or not np.isfinite(point).all()
                or not np.isfinite(length) or length == 0):
            raise ValueError('Scene planes require a finite point and a nonzero finite normal.')
        yield point.tolist(), (normal/length).tolist()


def cylinder_bounds(scene):
    cylinders = scene['cylinders']
    centers = np.asarray([c['xy_m'] for c in cylinders], dtype=float).reshape(-1, 2)
    radii = np.asarray([c['radius_m'] for c in cylinders], dtype=float)
    return centers - radii[:, None], centers + radii[:, None]


def scene_depth(rays, rotation, position, scene, near, far, *, cylinder_hits=None, bounds=None):
    """Analytic optical-Z depths for planes, upright cylinders and oriented boxes.

    No dynamics or flight-control simulation is performed by this renderer.
    Ray directions deliberately retain optical Z=1 (not unit range).
    """
    direction = rays @ rotation.T
    # Optical Z is not Euclidean range. This bound includes every pixel ray
    # up to far, so skipping more distant cylinders preserves all depth hits.
    lower, upper = cylinder_bounds(scene) if bounds is None else bounds
    horizontal = direction[..., :2]
    ray_min = np.minimum(0, far*horizontal.min(axis=(0, 1))) + position[:2]
    ray_max = np.maximum(0, far*horizontal.max(axis=(0, 1))) + position[:2]
    visible = np.all((lower <= np.nextafter(ray_max, np.inf)) &
                     (upper >= np.nextafter(ray_min, -np.inf)), axis=1)
    depth = np.full(rays.shape[:2], np.inf)
    if cylinder_hits is not None:
        cylinder_hits.fill(-1)

    def candidate(t, valid, cylinder_index=-1):
        hit = np.where(valid & (t > 0), t, np.inf)
        if cylinder_hits is not None:
            cylinder_hits[hit < depth] = cylinder_index
        np.minimum(depth, hit, out=depth)

    with np.errstate(divide='ignore', invalid='ignore'):
        for point, normal in scene_planes(scene):
            rate = direction @ normal
            numerator = (np.asarray(point)-position) @ normal
            candidate(numerator/rate, rate < 0)
        a = np.sum(horizontal**2, axis=-1)
        for index in np.flatnonzero(visible):
            cylinder = scene['cylinders'][index]
            offset = position[:2] - cylinder['xy_m']
            b = 2*np.sum(direction[..., :2]*offset, axis=-1)
            c = offset @ offset-cylinder['radius_m']**2
            discriminant = b*b-4*a*c
            for sign in (-1, 1):
                t = (-b+sign*np.sqrt(np.maximum(discriminant, 0)))/(2*a)
                z = position[2]+t*direction[..., 2]
                candidate(t, (discriminant >= 0) & (z >= scene['floor_z_m']) &
                          (z <= scene['floor_z_m']+cylinder['height_m']), index)
            t = (scene['floor_z_m']+cylinder['height_m']-position[2])/direction[..., 2]
            xy = position[:2]+t[..., None]*direction[..., :2]
            candidate(t, np.sum((xy-cylinder['xy_m'])**2, axis=-1) <= cylinder['radius_m']**2, index)
        for box in scene.get('boxes', ()):
            pose = np.asarray(box['pose'])
            half = np.asarray(box['dimensions']) / 2
            origin = (position - pose[:3, 3]) @ pose[:3, :3]
            local_rays = direction @ pose[:3, :3]
            entry = np.full(depth.shape, -np.inf)
            exit_ = np.full(depth.shape, np.inf)
            for component, coordinate, extent in zip(local_rays.transpose(2, 0, 1), origin, half, strict=True):
                parallel = component == 0
                low = (-extent-coordinate) / component
                high = (extent-coordinate) / component
                np.maximum(entry, np.where(parallel, -np.inf, np.minimum(low, high)), out=entry)
                np.minimum(exit_, np.where(parallel, np.inf, np.maximum(low, high)), out=exit_)
                if abs(coordinate) > extent:
                    exit_[parallel] = -np.inf
            candidate(np.where(entry > 0, entry, exit_), entry <= exit_)
    outside = (depth < near) | (depth > far)
    depth[outside] = 0
    if cylinder_hits is not None:
        cylinder_hits[outside] = -1
    return depth.astype(np.float32)
