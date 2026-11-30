"""Rank fresh visual proposals against the remaining, actually commanded horizontal path."""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid


@dataclass(frozen=True)
class HandoffCost:
    continuation: float
    direction: float
    lookahead_s: float

    def __post_init__(self):
        if not np.isfinite((self.continuation, self.direction, self.lookahead_s)).all():
            raise ValueError("Handoff coefficients and lookahead must be finite.")
        if min(self.continuation, self.direction) < 0 or self.lookahead_s <= 0:
            raise ValueError("Use nonnegative coefficients and a positive lookahead.")

    def rank(self, logits, references, active, handoff_s, speed_mps, samples):
        """All paths share the same world frame and future absolute timestamps."""
        logits = np.asarray(logits, dtype=float)
        if logits.shape != (len(references),) or speed_mps <= 0 or samples < 2:
            raise ValueError("Supply one logit per reference, a positive speed and a time grid.")
        separation = np.zeros_like(logits)
        turning = np.zeros_like(logits)
        duration = 0.
        if active is not None:
            paths = [active, *references]
            start = max(handoff_s, *(path.start.time_s for path in paths))
            end = min(start + self.lookahead_s, *(path.start.time_s + path.duration for path in paths))
            if end > start:
                duration = end - start
                times = np.linspace(start, end, samples)
                previous_p, previous_v, _ = active.kinematics(times)
                for index, path in enumerate(references):
                    p, v, _ = path.kinematics(times)
                    squared_error = np.sum((p[:, :2] - previous_p[:, :2]) ** 2, axis=1)
                    mean_square = trapezoid(squared_error, times) / duration
                    separation[index] = np.sqrt(mean_square) / (speed_mps * duration)
                    products = np.linalg.norm(v[:, :2], axis=1) * np.linalg.norm(previous_v[:, :2], axis=1)
                    weight = trapezoid(products, times)
                    if weight > 0:
                        dots = np.sum(v[:, :2] * previous_v[:, :2], axis=1)
                        cosine = trapezoid(dots, times) / weight
                        turning[index] = 1. - np.clip(cosine, -1., 1.)
        scores = logits - self.continuation * separation - self.direction * turning
        return int(np.argmax(scores)), dict(
            raw_preferred=int(logits.argmax()), continuation_cost=separation.tolist(),
            direction_cost=turning.tolist(), selection_scores=scores.tolist(), overlap_s=duration)
