"""Simulation-only comparison of two level flight references against the cylinder map."""
import numpy as np

from tools.primitive_control.c2_reference import extrema


class MapContactSelection:
    def __init__(self, shapes, body_radius, height, mode):
        if mode not in ('shadow', 'replace'):
            raise ValueError('Expected shadow scoring or single-contact replacement.')
        centers, radii = [], []
        for shape in shapes:
            transform = np.asarray(shape['pose'])
            if shape['kind'] != 'cylinder' or not np.allclose(transform[:3, 2], (0., 0., 1.)):
                raise ValueError('This comparison uses vertical cylinders and level flight.')
            radius, length = shape['dimensions']
            if abs(height - transform[2, 3]) > length / 2:
                raise ValueError('Cruise height must intersect the vertical span of every test cylinder.')
            centers.append(transform[:2, 3])
            radii.append(radius + body_radius)
        self.centers = np.asarray(centers).reshape(-1, 2)
        self.radii = np.asarray(radii)
        self.mode = mode

    def minimum_gap(self, pieces):
        if not len(self.radii):
            return None
        best = float(np.min(np.linalg.norm(self.centers - pieces[0, 0], axis=1) - self.radii))
        for coefficients in pieces:
            # Discard only cylinders whose exact bounding-box lower bound exceeds a known gap.
            low, high = np.asarray([extrema(axis, 1.) for axis in coefficients.T]).T
            outside = np.maximum(np.maximum(low - self.centers, self.centers - high), 0.)
            possible = np.linalg.norm(outside, axis=1) - self.radii <= np.nextafter(best, np.inf)
            for center, radius in zip(self.centers[possible], self.radii[possible], strict=True):
                relative = coefficients.copy()
                relative[0] -= center
                x, y = relative.T
                squared = np.convolve(x, x) + np.convolve(y, y)
                minimum, _ = extrema(squared, 1.)
                best = min(best, float(np.sqrt(max(0., minimum)) - radius))
        return best

    def choose(self, prediction, state, risk_index):
        # Each quintic uses local normalized time [0, 1]. Level projection preserves world XY.
        xy = prediction.normalized_coefficients.numpy() @ state.world_from_body[:2].T
        xy[:, :, 0] += state.position_world[:2]
        if len(xy) != 2:
            raise ValueError('This contrast requires exactly two model candidates.')
        gaps = [self.minimum_gap(branch) for branch in xy]
        contact = [gap is not None and gap <= 0. for gap in gaps]
        alternate = 1 - risk_index
        should_switch = contact[risk_index] and not contact[alternate]
        selected = alternate if self.mode == 'replace' and should_switch else risk_index
        return selected, dict(risk_selected=risk_index, candidate_map_gap_m=gaps,
                              map_single_contact=sum(contact) == 1, map_would_override=should_switch,
                              map_overrode=selected != risk_index)
