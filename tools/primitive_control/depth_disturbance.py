"""Sequence-coherent depth-camera imperfections for closed-loop experiments.

The supplied values are experimental parameters, not a calibrated D430 model.
Images are perturbed after the existing native-to-model-size sampling. Invalid
pixels remain unknown; Gazebo's positive-infinity no-return rays are retained
only when they have not themselves been invalidated by the sensor model.
"""
from dataclasses import asdict, dataclass
from copy import deepcopy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter, minimum_filter
from scipy.special import ndtri
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class DepthDisturbanceConfig:
    seed: int
    clean_sequence_probability: float
    inverse_depth_std_per_m: float
    disparity_correlation_pixels: float
    disparity_correlation_time_s: float
    edge_jump_m: float
    edge_jump_relative: float
    edge_band_pixels: int
    edge_dropout_fraction: float
    edge_correlation_pixels: float
    edge_correlation_time_s: float
    hole_fraction: float
    hole_correlation_pixels: float
    hole_correlation_time_s: float
    edge_outlier_probability: float
    latency_frames_range: list[int]
    frame_drop_probability: float
    mount_translation_max_m: list[float]
    mount_rotation_max_deg: list[float]
    latency_change_probability: float = 0.01
    depth_quantization_m: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.clean_sequence_probability) or not 0 <= self.clean_sequence_probability <= 1:
            raise ValueError('clean_sequence_probability must be in [0, 1].')
        for name in ('edge_dropout_fraction', 'hole_fraction', 'edge_outlier_probability',
                     'frame_drop_probability', 'latency_change_probability'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f'{name} must be in [0, 1).')
        for name in ('inverse_depth_std_per_m', 'edge_jump_m', 'edge_jump_relative', 'depth_quantization_m'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative.')
        for name in ('disparity_correlation_pixels', 'disparity_correlation_time_s',
                     'edge_correlation_pixels', 'edge_correlation_time_s',
                     'hole_correlation_pixels', 'hole_correlation_time_s'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if type(self.seed) is not int or type(self.edge_band_pixels) is not int or self.edge_band_pixels < 0:
            raise ValueError('Seed and nonnegative edge band must be integers.')
        bounds = self.latency_frames_range
        if len(bounds) != 2 or any(type(x) is not int for x in bounds) or not 0 <= bounds[0] <= bounds[1]:
            raise ValueError('Latency must be an ordered, nonnegative integer frame range.')
        for name in ('mount_translation_max_m', 'mount_rotation_max_deg'):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all() or (value < 0).any():
                raise ValueError(f'{name} must contain three nonnegative finite limits.')


def depth_edges(geometry, known, jump_m, relative_jump, band):
    edges = np.zeros(geometry.shape, dtype=bool)
    for axis in (0, 1):
        left = [slice(None)]*2
        right = [slice(None)]*2
        left[axis], right[axis] = slice(None,-1), slice(1,None)
        left, right = tuple(left), tuple(right)
        discontinuity = (known[left] & known[right] & (np.abs(geometry[left]-geometry[right])
                         > np.maximum(jump_m, relative_jump*np.minimum(geometry[left], geometry[right]))))
        edges[left] |= discontinuity
        edges[right] |= discontinuity
    return binary_dilation(edges, iterations=band) if band else edges


class DepthDisturbance:
    """Sample one installation and evolve correlated image artifacts over a sequence."""

    def __init__(self, config, shape, near_m, far_m, *, hole_threshold=None):
        self.config = config if isinstance(config, DepthDisturbanceConfig) else DepthDisturbanceConfig(**config)
        self.shape = tuple(shape)
        self.near, self.far = float(near_m), float(far_m)
        if len(self.shape) != 2 or min(self.shape) <= 0 or not 0 < self.near < self.far:
            raise ValueError('Positive image shape and ordered camera clipping distances required.')
        seed = np.random.SeedSequence(self.config.seed)
        mount_seed, image_seed, timing_seed = seed.spawn(3)
        mount_rng = np.random.default_rng(mount_seed)
        self.rng = np.random.default_rng(image_seed)
        self.timing_rng = np.random.default_rng(timing_seed)
        self.clean = bool(mount_rng.random() < self.config.clean_sequence_probability)
        self.translation = (np.zeros(3) if self.clean else
                            mount_rng.uniform(-np.asarray(self.config.mount_translation_max_m),
                                              np.asarray(self.config.mount_translation_max_m)))
        self.rotation_deg = (np.zeros(3) if self.clean else
                             mount_rng.uniform(-np.asarray(self.config.mount_rotation_max_deg),
                                               np.asarray(self.config.mount_rotation_max_deg)))
        self.hole_threshold = self._threshold(self.config.hole_fraction) if hole_threshold is None else hole_threshold
        self.fields = {}
        self.previous_stamp = None
        self.frames = 0
        self.pixel_totals = dict(known=0, edge_candidates=0, edge_missing=0, hole_missing=0, edge_outliers=0)

    def description(self):
        return dict(configuration=asdict(self.config), clean_sequence=self.clean,
                    resolution=list(self.shape), mount_translation_delta_m=self.translation.tolist(),
                    mount_rotation_delta_deg=self.rotation_deg.tolist(),
                    calibration='nominal extrinsics used for inference; sampled physical pose used for rendering',
                    noise_domain='inverse metres, after native-to-model nearest-neighbour sampling',
                    calibration_status='experimental; not fitted to physical camera measurements')

    def _field(self, name, sigma, tau, dt):
        innovation = gaussian_filter(self.rng.standard_normal(self.shape).astype(np.float32), sigma, mode='reflect')
        innovation -= innovation.mean()
        deviation = float(innovation.std())
        if deviation == 0:
            raise ValueError('The correlated field has no spatial variation.')
        innovation /= deviation
        if name not in self.fields:
            self.fields[name] = innovation
        else:
            decay = math.exp(-dt/tau)
            self.fields[name] = decay*self.fields[name] + math.sqrt(1-decay*decay)*innovation
        return self.fields[name]

    @staticmethod
    def _threshold(fraction):
        return float('inf') if fraction == 0 else float(ndtri(1-fraction))

    def _dropouts(self, raw, known, edges, edge_field, hole_field, select_holes):
        edge_missing = edges & known & (edge_field > self._threshold(self.config.edge_dropout_fraction))
        if select_holes is None:
            return edge_missing, known & (hole_field > self.hole_threshold), {}
        holes, counters = select_holes(raw, known, edge_missing, hole_field)
        return edge_missing, holes, counters

    def apply(self, raw, capture_stamp_s, *, select_holes=None):
        """Return model depth, guidance depth and per-frame counters from one exposure."""
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape != self.shape or not math.isfinite(capture_stamp_s):
            raise ValueError('Depth frame shape and exposure timestamp must match the sequence.')
        if self.previous_stamp is not None and capture_stamp_s <= self.previous_stamp:
            raise ValueError('Depth exposure timestamps must strictly increase.')
        dt = 0. if self.previous_stamp is None else capture_stamp_s-self.previous_stamp
        self.previous_stamp = float(capture_stamp_s)
        finite = np.isfinite(raw) & (raw > 0)
        no_return = np.isposinf(raw)
        known = finite | no_return
        clean_depth = np.where(finite, raw, np.float32(0))
        if self.clean:
            self.frames += 1
            stats = dict(clean=True, known=int(known.sum()), edge_candidates=0,
                         edge_missing=0, hole_missing=0, edge_outliers=0)
            self.pixel_totals['known'] += stats['known']
            return clean_depth, np.where(no_return, self.far, clean_depth).astype(np.float32), stats

        cfg = self.config
        geometry = np.where(finite, raw, np.where(no_return, self.far, 0)).astype(np.float32)
        edges = depth_edges(geometry, known, cfg.edge_jump_m, cfg.edge_jump_relative, cfg.edge_band_pixels)
        disparity = self._field('disparity', cfg.disparity_correlation_pixels, cfg.disparity_correlation_time_s, dt)
        edge_field = self._field('edge', cfg.edge_correlation_pixels, cfg.edge_correlation_time_s, dt)
        hole_field = self._field('hole', cfg.hole_correlation_pixels, cfg.hole_correlation_time_s, dt)
        inverse = np.zeros(self.shape, dtype=np.float32)
        inverse[finite] = 1/clean_depth[finite] + cfg.inverse_depth_std_per_m*disparity[finite]
        perturbed = np.zeros(self.shape, dtype=np.float32)
        perturbed[finite] = 1/np.maximum(inverse[finite], 1/self.far)
        perturbed[finite] = np.clip(perturbed[finite], self.near, self.far)

        edge_missing, hole_missing, region_statistics = self._dropouts(
            raw, known, edges, edge_field, hole_field, select_holes)
        invalidated = edge_missing | hole_missing
        # Pick a neighbouring foreground/background depth only at real depth discontinuities.
        outliers = edges & finite & ~invalidated & (self.rng.random(self.shape) < cfg.edge_outlier_probability)
        if outliers.any():
            lower = minimum_filter(np.where(known, geometry, np.inf), size=5, mode='nearest')
            upper = maximum_filter(np.where(known, geometry, 0), size=5, mode='nearest')
            choices = self.rng.random(self.shape) < 0.5
            alternatives = np.where(choices, lower, upper)
            perturbed[outliers] = np.clip(alternatives[outliers], self.near, self.far)
        if cfg.depth_quantization_m > 0:
            step = cfg.depth_quantization_m
            perturbed[finite] = np.clip(np.rint(perturbed[finite] / step) * step, self.near, self.far)
        perturbed[invalidated] = 0
        guidance = np.where(no_return & ~invalidated, self.far, perturbed).astype(np.float32)
        stats = dict(clean=False, known=int(known.sum()), edge_candidates=int((edges & known).sum()),
                     edge_missing=int(edge_missing.sum()), hole_missing=int(hole_missing.sum()),
                     edge_outliers=int(outliers.sum()))
        self.frames += 1
        for key in self.pixel_totals:
            self.pixel_totals[key] += stats[key]
        stats.update(region_statistics)
        return perturbed, guidance, stats

    def summary(self):
        return dict(frames=self.frames, pixel_totals=dict(self.pixel_totals))

    def fork_innovations(self, seed):
        """Keep temporal fields and calibration, draw new innovations on this physical branch."""
        image, timing = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(image)
        self.timing_rng = np.random.default_rng(timing)

    def snapshot(self):
        """Serializable temporal state; resuming must not redraw image artifacts."""
        return dict(configuration=asdict(self.config), shape=list(self.shape), near_m=self.near,
                    far_m=self.far, rng=deepcopy(self.rng.bit_generator.state),
                    timing_rng=deepcopy(self.timing_rng.bit_generator.state),
                    fields={key: dict(dtype=str(value.dtype), values=value.copy())
                            for key, value in self.fields.items()},
                    previous_stamp=self.previous_stamp, frames=self.frames,
                    pixel_totals=dict(self.pixel_totals))

    def restore(self, saved):
        if (saved['configuration'] != asdict(self.config) or tuple(saved['shape']) != self.shape
                or saved['near_m'] != self.near or saved['far_m'] != self.far):
            raise ValueError('Depth disturbance checkpoint configuration differs.')
        self.rng.bit_generator.state = deepcopy(saved['rng'])
        self.timing_rng.bit_generator.state = deepcopy(saved['timing_rng'])
        self.fields = {key: np.asarray(value['values'], dtype=value['dtype'])
                       for key, value in saved['fields'].items()}
        self.previous_stamp = saved['previous_stamp']
        self.frames = saved['frames']
        self.pixel_totals = dict(saved['pixel_totals'])

    def perturb_session_mount(self, session, file_identity, save_json):
        """Change the rendered D430 pose only, keeping the consumer's nominal calibration."""
        session = Path(session)
        model_path = session/'vehicle/model.sdf'
        tree = ET.parse(model_path)
        sensors = tree.getroot().findall(".//link[@name='base_link']/sensor[@name='D430']")
        if len(sensors) != 1:
            raise ValueError('Expected one D430 sensor on base_link.')
        pose = sensors[0].find('pose')
        if pose is None or pose.get('relative_to') not in (None, '', 'base_link'):
            raise ValueError('D430 pose must be explicitly relative to base_link.')
        original = np.fromstring(pose.text or '', sep=' ')
        if original.shape != (6,) or not np.isfinite(original).all():
            raise ValueError('D430 pose must contain finite XYZ and RPY.')
        updated = original.copy()
        updated[:3] += self.translation
        updated[3:] = (Rotation.from_euler('xyz', original[3:]) *
                       Rotation.from_euler('xyz', self.rotation_deg, degrees=True)).as_euler('xyz')
        pose.text = ' '.join(repr(float(v)) for v in updated)
        tree.write(model_path, encoding='utf-8', xml_declaration=True)
        metadata_path = session/'session.json'
        import json
        metadata = json.loads(metadata_path.read_text())
        identity = file_identity(model_path, record_digest=metadata['schema_version'] == 1)
        metadata['files']['vehicle/model.sdf'] = identity
        metadata['depth_mount_perturbation'] = dict(nominal_xyz_rpy=original.tolist(), rendered_xyz_rpy=updated.tolist(),
                                                     inference_camera='vehicle/camera.json remains nominal')
        camera_path = session/'vehicle/camera.json'
        camera = json.loads(camera_path.read_text())
        camera['calibration_role'] = 'nominal pre-perturbation calibration, intentionally used for inference'
        save_json(camera_path, camera)
        metadata['files']['vehicle/camera.json'] = file_identity(camera_path, record_digest=metadata['schema_version'] == 1)
        randomization_path = session/'vehicle/randomization.json'
        randomization = json.loads(randomization_path.read_text())
        randomization['model_sdf_sha256' if metadata['schema_version'] == 1 else 'model_sdf_metadata'] = identity
        randomization['depth_mount_perturbation'] = metadata['depth_mount_perturbation']
        save_json(randomization_path, randomization)
        metadata['files']['vehicle/randomization.json'] = file_identity(randomization_path, record_digest=metadata['schema_version'] == 1)
        save_json(metadata_path, metadata)
        return metadata['depth_mount_perturbation']


class SpectrumDisturbance(DepthDisturbance):
    """Generated phases with a measured spatial spectrum, never a copied mask."""
    def __init__(self, *args, spectrum, **kwargs):
        super().__init__(*args, **kwargs)
        self.spectrum = np.asarray(spectrum, dtype=np.float64)
        if (self.spectrum.shape != self.shape or not np.isfinite(self.spectrum).all()
                or (self.spectrum < 0).any() or not self.spectrum.any()):
            raise ValueError('A finite, nonnegative, nonzero spectrum must match the image shape.')

    def _field(self, name, sigma, tau, dt):
        if name != 'hole':
            return super()._field(name, sigma, tau, dt)
        innovation = np.fft.ifft2(np.fft.fft2(self.rng.standard_normal(self.shape))*self.spectrum).real
        innovation -= innovation.mean()
        deviation = float(innovation.std())
        if deviation == 0:
            raise ValueError('The hole spectrum produced no spatial variation.')
        innovation /= deviation
        if name not in self.fields:
            self.fields[name] = innovation
        else:
            decay = math.exp(-dt/tau)
            self.fields[name] = decay*self.fields[name]+math.sqrt(1-decay*decay)*innovation
        return self.fields[name]


class GroundRangeDropout:
    """Threshold a correlated field on floor and distant depth observations."""

    def __init__(self, camera, rows, columns, missing_frequency=None, *, floor_z_m,
                 protected_range_m, score_threshold):
        intrinsics = camera['camera']
        transform = np.asarray(camera['body_from_optical'])
        self.rotation, self.translation = transform[:3, :3], transform[:3, 3]
        x, y = np.meshgrid((columns-intrinsics['cx'])/intrinsics['fx'],
                           (rows-intrinsics['cy'])/intrinsics['fy'])
        self.body_rays = np.stack((x,y,np.ones_like(x)), axis=-1) @ self.rotation.T
        self.pixel_scale = np.array([1/intrinsics['fx'],1/intrinsics['fy']])
        if not np.isfinite([floor_z_m, protected_range_m, score_threshold]).all() or protected_range_m <= 0:
            raise ValueError('A valid floor, protection distance and dropout field threshold are required.')
        self.row_bias = 0.
        if missing_frequency is not None:
            frequency = np.asarray(missing_frequency, dtype=float)
            if (frequency.shape != x.shape or not np.isfinite(frequency).all()
                    or (frequency < 0).any() or (frequency > 1).any()):
                raise ValueError('Measured missing frequency must match the model image and lie within [0, 1].')
            epsilon = 1/frequency.size
            self.row_bias = ndtri(np.clip(frequency.mean(axis=1),epsilon,1-epsilon))[:,None]
        self.floor_z = floor_z_m
        self.protected_range = protected_range_m
        self.score_threshold = score_threshold

    def select(self, state, raw, known, edge_missing, hole_field):
        world_z_from_body = state.world_from_body[2]
        optical_z_row = world_z_from_body @ self.rotation
        origin_z = state.position_world[2]+world_z_from_body @ self.translation
        finite = known & np.isfinite(raw)
        depth = np.where(finite, raw, 0.)
        height = origin_z+depth*(self.body_rays @ world_z_from_body)
        # One native pixel footprint accounts for the raster location of a return.
        height_tolerance = depth*(np.abs(optical_z_row[:2]) @ self.pixel_scale)
        height_tolerance += np.spacing(np.float32(abs(origin_z)))
        ground = finite & (np.abs(height-self.floor_z) <= height_tolerance)
        far = known & ~ground & (raw >= self.protected_range)
        near = finite & ~ground & ~far
        holes = (ground | far) & ~edge_missing & (hole_field+self.row_bias > self.score_threshold)
        invalid = edge_missing | holes
        regions = {key: dict(pixels=int(mask.sum()), missing=int((mask & invalid).sum()))
                   for key, mask in (('ground',ground),('far',far),('near_obstacle',near))}
        return holes, dict(region_missing=regions, unclassified_pixels=int((~known).sum()))


class DelayedDepthStream:
    """Deliver fresh exposures at simulated arrival times with current vehicle state.

    A bounded FIFO preserves exposure order across changes in camera latency.
    Frames are discarded only on random loss or when the backlog exceeds its bound.
    A dropped frame advances neither the FlyVis state nor its exposure timestamp.
    """

    def __init__(self, source, disturbance, period_s):
        self.source, self.disturbance, self.period = source, disturbance, float(period_s)
        if not math.isfinite(self.period) or self.period <= 0:
            raise ValueError('Camera period must be positive.')
        self.pending = []
        self.last_capture = -math.inf
        bounds = disturbance.config.latency_frames_range
        self.maximum_pending = bounds[1]+2
        self.delay_frames = (0 if disturbance.clean else
                             int(disturbance.timing_rng.integers(bounds[0], bounds[1]+1)))
        self.stats = dict(captured=0, random_drops=0, stale_or_superseded=0, delivered=0)

    def next(self):
        cfg = self.disturbance.config
        rng = self.disturbance.timing_rng
        while True:
            image, now, state, lag = self.source.next()
            self.stats['captured'] += 1
            dropped = not self.disturbance.clean and rng.random() < cfg.frame_drop_probability
            if dropped:
                self.stats['random_drops'] += 1
            else:
                if not self.disturbance.clean and rng.random() < cfg.latency_change_probability:
                    self.delay_frames = int(rng.integers(cfg.latency_frames_range[0], cfg.latency_frames_range[1]+1))
                self.pending.append((now+self.delay_frames*self.period, now, image))
            while len(self.pending) > self.maximum_pending:
                self.pending.pop(0)
                self.stats['stale_or_superseded'] += 1
            if not self.pending or self.pending[0][0] > now+1e-6:
                continue
            chosen = self.pending.pop(0)
            if chosen[1] <= self.last_capture:
                raise RuntimeError('Delayed depth exposures must remain strictly ordered.')
            self.last_capture = chosen[1]
            self.stats['delivered'] += 1
            return chosen[2], now, state, lag, chosen[1], dict(capture_s=chosen[1], arrival_s=now,
                depth_age_s=now-chosen[1], **self.stats)
