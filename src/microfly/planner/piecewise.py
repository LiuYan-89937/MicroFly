"""Differentiable minimum-jerk trajectories and equal-time quintic evaluation."""
from dataclasses import dataclass
from functools import lru_cache

import torch

from .trajectory import TrajectorySamples, _evaluate_polynomial, quintic_coefficients, sample_polynomial


@lru_cache(maxsize=1)
def _junction_system():
    """Unit-total-time Hessian; endpoint derivatives are global-time derivatives."""
    zero, one = torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    half = 1 / 2
    basis = torch.stack((
        torch.stack((quintic_coefficients(zero, zero, zero, zero, one, zero, half),
                     quintic_coefficients(zero, zero, zero, zero, zero, one, half)), -1),
        torch.stack((quintic_coefficients(zero, one, zero, zero, zero, zero, half),
                     quintic_coefficients(zero, zero, one, zero, zero, zero, half)), -1),
    )).squeeze(-2)  # [piece, coefficient, junction derivative]
    orders = torch.arange(6, dtype=torch.float64)
    derivatives = orders * (orders-1) * (orders-2)
    gram = derivatives[:, None]*derivatives[None, :] / (orders[:, None]+orders[None, :]-5).clamp_min(1)
    hessian = torch.einsum('pni,nm,pmj->ij', basis, gram, basis)
    return basis, gram, hessian


def two_piece_minimum_jerk(p0, v0, a0, midpoint, endpoint, terminal_velocity, terminal_acceleration, duration):
    """Return normalized quintic coefficients [...,2,6,3]; no geometry is read."""
    scale = duration[..., None]
    zeros = torch.zeros_like(p0)
    base = torch.stack((
        quintic_coefficients(p0, v0*scale, a0*scale.square(), midpoint, zeros, zeros, 1/2),
        quintic_coefficients(midpoint, zeros, zeros, endpoint,
                             terminal_velocity*scale, terminal_acceleration*scale.square(), 1/2),
    ), -3)
    basis, gram, hessian = (value.to(base) for value in _junction_system())
    linear = torch.einsum('pni,nm,...pmd->...id', basis, gram, base)
    junction = torch.linalg.solve(hessian, -linear)
    return base + torch.einsum('pni,...id->...pnd', basis, junction)


@dataclass(frozen=True)
class PiecewiseQuintic:
    normalized_coefficients: torch.Tensor  # [...,piece,coefficient=6,xyz=3]
    horizon_s: torch.Tensor

    @property
    def piece_durations(self):
        count = self.normalized_coefficients.shape[-3]
        return self.horizon_s[..., None].expand(*self.horizon_s.shape, count)/count

    @property
    def coefficients(self):
        powers = torch.arange(6, device=self.horizon_s.device, dtype=self.horizon_s.dtype)
        return self.normalized_coefficients / self.piece_durations[..., None, None]**powers[:, None]

    @property
    def endpoint(self):
        return self.normalized_coefficients[..., -1, :, :].sum(-2)

    def select(self, index):
        return type(self)(self.normalized_coefficients[index], self.horizon_s[index])

    def unflatten(self, dim, sizes):
        return type(self)(self.normalized_coefficients.unflatten(dim, sizes), self.horizon_s.unflatten(dim, sizes))

    def sample_pieces(self, fractions):
        return sample_polynomial(self.normalized_coefficients, self.piece_durations, fractions)

    def _uniform_piece_times(self, sample_count):
        pieces = self.normalized_coefficients.shape[-3]
        if (sample_count-1) % pieces or sample_count <= pieces:
            raise ValueError('Uniform sample intervals must divide evenly among pieces.')
        return torch.linspace(0, 1, (sample_count-1)//pieces+1,
                              device=self.horizon_s.device, dtype=self.horizon_s.dtype)

    @staticmethod
    def _join_uniform_pieces(values):
        return torch.cat([values[..., 0, :, :]] +
                         [piece[..., 1:, :] for piece in values.unbind(-3)[1:]], dim=-2)

    def sample_uniform(self, sample_count):
        """Sample a complete curve, keeping each shared knot exactly once."""
        samples = self.sample_pieces(self._uniform_piece_times(sample_count))
        return TrajectorySamples(*(self._join_uniform_pieces(getattr(samples, name))
            for name in ('position', 'velocity', 'acceleration', 'jerk')))

    def sample_positions_uniform(self, sample_count):
        """Evaluate the same positions without differentiating the polynomial."""
        return self._join_uniform_pieces(_evaluate_polynomial(
            self.normalized_coefficients, self._uniform_piece_times(sample_count)))

    def at_elapsed(self, elapsed):
        """One elapsed time per trajectory, evaluated without time extrapolation."""
        fraction = elapsed.to(self.horizon_s)/self.horizon_s
        if bool(((fraction < 0) | (fraction > 1)).any()):
            raise ValueError('Piecewise trajectory evaluation is outside its complete horizon.')
        count = self.normalized_coefficients.shape[-3]
        piece = (fraction*count).long().clamp_max(count-1)
        index = piece[..., None, None, None].expand(*piece.shape, 1, 6, 3)
        selected = self.normalized_coefficients.gather(-3, index)
        values = sample_polynomial(selected, self.horizon_s[..., None]/count,
                                   (fraction*count-piece)[..., None])
        return TrajectorySamples(*(getattr(values, key).squeeze(-2).squeeze(-2)
                                   for key in ('position', 'velocity', 'acceleration', 'jerk')))
