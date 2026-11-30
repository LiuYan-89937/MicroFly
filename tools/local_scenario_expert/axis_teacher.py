"""Horizontal fixed-axis pilot expert. Solve longitudinally progressing, C² lateral splines."""
from itertools import product

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import null_space
from scipy.optimize import LinearConstraint, minimize


def expert_futures(origin, direction, left, speed, station, lateral_pva, duration, pillars, padding, settings):
    """Replan from one measured PVA. Side choices are teacher-only, never a guidance input."""
    spans = max(4, int(np.ceil(duration / settings['knot_period_s'])))
    breaks = np.linspace(0., duration, spans + 1)
    dt = np.diff(breaks)
    knots = np.r_[[0.] * 3, breaks, [duration] * 3]
    basis = BSpline(knots, np.eye(spans + 3), 3)
    # Exact integral of each squared cubic (and its derivatives) by Gauss quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    times = (breaks[:-1, None] + dt[:, None] * (1 + nodes) / 2).ravel()
    quadrature = (dt[:, None] * weights / 2).ravel()
    hessian = np.zeros((spans + 3, spans + 3))
    for order, cost in enumerate(settings['lateral_weights']):
        matrix = basis(times, nu=order)
        hessian += cost * (matrix.T * quadrature) @ matrix

    # Start at actual lateral P/V/A; finish on the ORIGINAL line at cruise velocity.
    boundary = np.vstack([basis(t, nu=k) for t in (0., duration) for k in range(3)])
    fixed = np.linalg.lstsq(boundary, np.r_[lateral_pva, 0., 0., 0.], rcond=None)[0]
    free = null_space(boundary)
    # Whiten the quadratic: the free-space optimum is z=0; only linear inequalities remain.
    factor = np.linalg.cholesky(free.T @ hessian @ free)
    transform = np.linalg.solve(factor, free.T).T
    fixed -= transform @ (transform.T @ hessian @ fixed)
    constraints = []
    for along, offset, radius in pillars:
        inflated = radius + padding
        low = max(station, along - inflated)
        high = min(station + speed * duration, along + inflated)
        if high < low:
            continue
        s = np.unique(np.r_[np.linspace(low, high, settings['obstacle_sections']),
                            np.clip(along, low, high)])
        width = np.sqrt(np.maximum(0., inflated**2 - (s - along)**2))
        constraints.append((basis((s - station) / speed), offset, width))

    # Each candidate faces EVERY remaining pillar. A gap may favor staying on the same
    # side or returning to the axis; neither a passage phase nor a hold time is prescribed.
    for sides in product((-1, 1), repeat=len(constraints)):
        control = fixed
        free_axis_path = True
        if constraints:
            matrix = np.vstack([side * b for side, (b, _, _) in zip(sides, constraints)])
            lower = np.concatenate([width + side * offset for side, (_, offset, width)
                                    in zip(sides, constraints)])
            a, b = matrix @ transform, lower - matrix @ fixed
            # At the current state a side may already be impossible (fixed P/V/A).
            variable = np.linalg.norm(a, axis=1) > 1e-10
            if np.any(b[~variable] > 1e-8):
                continue
            if np.any(b[variable] > 1e-9):
                result = minimize(lambda z: (0.5 * (z @ z), z), np.zeros(free.shape[1]),
                                  jac=True, method='SLSQP', constraints=LinearConstraint(
                                      a[variable], b[variable], np.inf),
                                  options={'maxiter': 100, 'ftol': 1e-10})
                if not result.success:
                    continue
                control = fixed + transform @ result.x
                free_axis_path = False
            if np.min(matrix @ control - lower) < -1e-7:
                continue
        spline = BSpline(knots, control, 3)
        # Exact normalized-time polynomial on each span; pad cubic to the shared quintic format.
        coeff = np.zeros((spans, 6, 3))
        coeff[:, 0] = origin + (station + speed * breaks[:-1, None]) * direction
        coeff[:, 1] = dt[:, None] * speed * direction
        for order, divisor in enumerate((1., 1., 2., 6.)):
            t = breaks[:-1] + dt / 2 if order == 3 else breaks[:-1]
            coeff[:, order] += ((spline(t, nu=order) * dt**order / divisor)[:, None] * left)
        yield float(control @ hessian @ control), dict(coefficients=coeff.tolist(),
            durations_s=dt.tolist(), duration_s=float(np.cumsum(dt)[-1]), sides=list(sides),
            free_axis_path=free_axis_path)
