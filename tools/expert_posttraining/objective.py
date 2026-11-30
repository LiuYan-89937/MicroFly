"""Expert imitation plus existing continuous collision and vehicle constraints."""
from types import SimpleNamespace

import torch

from microfly.primitive.loss import CollisionContext
from tools.base_online_finetune.geometry_objective import geometry_terms
from tools.teacher_training.anchor_objective import trajectory_terms
from tools.teacher_training.reconstruction import ReconstructionQuality


class ExpertObjective:
    def __init__(self, collection, sources, runtime, geometry_settings, *, capture_measurements=False):
        self.quality = ReconstructionQuality(sources, runtime, pieces=2)
        self.capture_measurements = capture_measurements
        self.geometry_settings = dict(geometry_settings, speed_weight=0., speed_objective='overspeed_only',
            smoothness_weight=0., time_weight_per_s=0., length_weight=0.,
            smoothness_normalization='input_goal')
        self.geometry_settings.pop('speed_risk', None)
        self.data = SimpleNamespace(manifest={'scene_sources': {
            row['scene_id']: dict(file=str((collection.output/row['file']).parent/'../scene.json'),
                                 enforce_bounds=True) for row in collection.manifest['sequences']}})

    def __call__(self, prediction, labels, settings):
        terms, metrics = trajectory_terms(prediction, labels, reference_horizon_s=labels['duration_s'])
        tensor = lambda value: torch.as_tensor(value, dtype=prediction.horizon_s.dtype)
        target_duration = tensor(labels['duration_s'])
        terms['duration'] = ((prediction.horizon_s-target_duration)/target_duration).square().mean()
        contexts = [CollisionContext(self.quality.field(self.data, name), tensor(rotation), tensor(origin), self.quality.radius)
                    for name, rotation, origin in zip(labels['scene_id'], labels['world_from_body'],
                                                      labels['origin_world_m'], strict=True)]
        geometry = dict(self.geometry_settings, collision_weight=settings['collision_weight'],
                        dynamics_weight=settings['dynamics_weight'])
        geometric, measured = geometry_terms(prediction.normalized_coefficients, prediction.piece_durations,
            contexts, tensor(labels['desired_speed_mps']), geometry, self.quality.envelope.dynamics,
            [self.quality.profile]*len(contexts), self.quality.envelope,
            reference_displacement=tensor(labels['goal_body_m']))
        weighted = {name: settings[name+'_weight']*value for name, value in terms.items()}
        weighted.update(collision=geometric['collision'].mean(), dynamics=geometric['dynamics'].mean())
        self.weighted_terms = weighted
        loss = sum(weighted.values())
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite supervised post-training objective.')
        with torch.no_grad():
            safe = measured['minimum_clearance_m'] >= geometry['safety_margin_m']
            dynamic = measured['dynamics_valid']
            metrics.update(loss=float(loss), duration_mean_s=float(prediction.horizon_s.mean()),
                duration_mae_s=float((prediction.horizon_s-target_duration).abs().mean()),
                duration_normalized_mse=float(terms['duration']),
                collision_risk=float(measured['clearance_loss'].mean()),
                dynamics_cost=float(measured['dynamics_loss'].mean()),
                clearance_safe_fraction=float(safe.double().mean()),
                dynamics_valid_fraction=float(dynamic.double().mean()),
                jointly_feasible_fraction=float((safe & dynamic).double().mean()),
                endpoint_error_m=float((prediction.endpoint-tensor(labels['teacher_position_body_m'][:, -1])).norm(dim=-1).mean()),
                endpoint_displacement_m=float(prediction.endpoint.norm(dim=-1).mean()),
                teacher_endpoint_displacement_m=float(tensor(labels['teacher_position_body_m'][:, -1]).norm(dim=-1).mean()))
            for name, value in weighted.items():
                metrics['weighted_'+name] = float(value)
            if self.capture_measurements:
                samples = prediction.sample_uniform(labels['teacher_position_body_m'].shape[1])
                self.measurements = dict(clearance_m=measured['minimum_clearance_m'].cpu().numpy(),
                    clearance_safe=safe.cpu().numpy(), dynamics_valid=dynamic.cpu().numpy(),
                    jointly_feasible=(safe & dynamic).cpu().numpy(),
                    duration_s=prediction.horizon_s.cpu().numpy(),
                    duration_error_s=(prediction.horizon_s-target_duration).abs().cpu().numpy(),
                    collision_risk=measured['clearance_loss'].cpu().numpy())
                for name, key in (('position', 'teacher_position_body_m'), ('velocity', 'teacher_velocity_body_mps'),
                                  ('acceleration', 'teacher_acceleration_body_mps2')):
                    error = getattr(samples, name)-tensor(labels[key])
                    self.measurements[name+'_vector_mse'] = error.square().sum(-1).mean(-1).cpu().numpy()
        return loss, metrics
