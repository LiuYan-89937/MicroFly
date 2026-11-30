"""A transverse passage constraint for one side of an obstacle."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SideGate:
    origin_world_m: tuple[float, float, float]
    direction_world: tuple[float, float, float]

    @property
    def left(self):
        x, y, _ = self.direction_world
        return (-y, x, 0.)

    def coordinates(self, points):
        offset = np.asarray(points) - self.origin_world_m
        return offset @ self.direction_world, offset @ self.left

    def allowed_nodes(self, points, step, side):
        along, across = self.coordinates(points)
        # For every grid edge intersecting the section, at least one end is within this band.
        half_edge = step * np.abs(self.direction_world).sum() / 2
        return (np.abs(along) > half_edge) | (side * across > 0)

    def allows_segment(self, start, end, side):
        along, across = self.coordinates([start, end])
        if np.all(along > 0) or np.all(along < 0):
            return True
        if along[0] == along[1]:
            return bool(np.all(side * across > 0))
        fraction = -along[0] / (along[1] - along[0])
        return bool(side * (across[0] + fraction * (across[1] - across[0])) > 0)

    def forward_intersections(self, coefficients):
        """Yield the polynomial piece, local fraction and signed transverse distance."""
        tolerance = np.sqrt(np.finfo(float).eps)
        for index, piece in enumerate(np.asarray(coefficients)):
            along = piece @ self.direction_world
            along[0] -= np.dot(self.origin_world_m, self.direction_world)
            roots = np.polynomial.polynomial.polyroots(along)
            real = roots.real[(np.abs(roots.imag) <= tolerance)
                              & (roots.real >= -tolerance) & (roots.real <= 1 + tolerance)]
            derivative = np.polynomial.polynomial.polyder(along)
            for fraction in np.clip(np.sort(real), 0, 1):
                if np.polynomial.polynomial.polyval(fraction, derivative) > 0:
                    across = piece @ self.left
                    across[0] -= np.dot(self.origin_world_m, self.left)
                    yield index, fraction, float(np.polynomial.polynomial.polyval(fraction, across))

    def first_forward_crossing(self, coefficients):
        """Return the polynomial piece, its local fraction and the passing side."""
        for index, fraction, across in self.forward_intersections(coefficients):
            return index, fraction, int(np.sign(across))
        return None

    def crossing_side(self, coefficients):
        crossing = self.first_forward_crossing(coefficients)
        return crossing[2] if crossing is not None else 0
