"""秒制系数 MSE ＋整段连续净空风险；场景几何只进入损失。"""
from dataclasses import dataclass
from math import log
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from ..planner.trajectory import _evaluate_polynomial, polynomial_interval_bounds


@dataclass(frozen=True)
class CollisionContext:
    distance: nn.Module
    rotation: Tensor
    translation: Tensor
    body_radius_m: float

    def select(self, mask):
        return CollisionContext(self.distance, self.rotation[mask], self.translation[mask], self.body_radius_m)


def clearance_bounds(prediction, context, interval_count):
    coefficients = prediction.normalized_coefficients
    rotation = context.rotation.to(coefficients)
    translation = context.translation.to(coefficients)
    world = torch.einsum('...ij,...nj->...ni', rotation, coefficients)
    world = torch.cat((world[..., :1, :]+translation[..., None, :], world[..., 1:, :]), dim=-2)
    centers, radii = polynomial_interval_bounds(world.unsqueeze(-3), interval_count)
    return (context.distance(centers)-radii-context.body_radius_m).squeeze(-2)


def batched_clearance_bounds(world_coefficients, contexts, interval_count, *, with_witness=False):
    """World-oriented [batch,pieces,powers,xyz] coefficients, local origins.

    Build polynomial bounds once for the batch, then query each shared scene
    field once. Grouping changes execution only: every obstacle and continuous
    interval remains in the distance calculation, with gradients restored in
    the original trajectory order.
    """
    if len(contexts) != len(world_coefficients):
        raise ValueError('One collision context is required per trajectory.')
    translation = torch.stack([context.translation for context in contexts]).to(world_coefficients)
    world = torch.cat((world_coefficients[..., :1, :] + translation[:, None, None, :],
                       world_coefficients[..., 1:, :]), dim=-2)
    centers, radii = polynomial_interval_bounds(world, interval_count)
    points = centers
    if with_witness:
        times = torch.linspace(0, 1, interval_count + 1, device=world.device, dtype=world.dtype)
        points = torch.cat((centers, _evaluate_polynomial(world, times)), dim=-2)
    groups = {}
    for index, context in enumerate(contexts):
        groups.setdefault(context.distance, []).append(index)
    distances, order = [], []
    for field, indices in groups.items():
        distances.append(field(points[indices]))
        order.extend(indices)
    inverse = torch.as_tensor(order, device=centers.device).argsort()
    distance = torch.cat(distances, dim=0)[inverse]
    body_radius = world_coefficients.new_tensor([context.body_radius_m for context in contexts])
    center_distance = distance[..., :interval_count]
    lower = center_distance - radii - body_radius[:, None, None]
    if not with_witness:
        return lower
    edges = distance[..., interval_count:]
    upper = torch.minimum(center_distance, torch.minimum(edges[..., :-1], edges[..., 1:])) - body_radius[:, None, None]
    return lower, upper


class CoefficientCollisionLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, prediction, teacher_coefficients, context):
        if teacher_coefficients.shape != prediction.coefficients.shape:
            raise ValueError('教师和学生须使用相同单段五次系数形状。')
        coefficient = F.mse_loss(prediction.coefficients[..., 3:, :], teacher_coefficients[..., 3:, :])
        clearance = clearance_bounds(prediction, context, self.config.interval_count)
        risk = F.softplus((self.config.safety_margin_m-clearance)/self.config.risk_decay_m)
        mean = risk.mean()
        peak = (self.config.risk_temperature * (torch.logsumexp(risk/self.config.risk_temperature, dim=-1)
                                               - log(self.config.interval_count))).mean()
        total = (self.config.coefficient_weight*coefficient + self.config.collision_mean_weight*mean
                 + self.config.collision_peak_weight*peak)
        return {'total': total, 'coefficient': coefficient, 'collision_mean': mean,
                'collision_peak': peak, 'minimum_clearance_m': clearance.amin()}
