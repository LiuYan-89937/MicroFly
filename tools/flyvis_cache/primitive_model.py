"""Single-trajectory adapter used by the feature-cache and teacher training utilities."""
import time

import torch

from microfly.primitive.trajectory import AXES, FREE_DIM, FREE_ORDERS, PrimitiveTrajectory
from microfly_flyvis.fusion import VisualConditionFusion


class GoalPrimitiveModel(VisualConditionFusion):
    def __init__(self, config):
        super().__init__(config, coefficient_dim=FREE_DIM)

    def _predict(self, temporal, velocity, acceleration, goal_relative, desired_speed):
        features = self.condition_features(temporal, velocity, acceleration, goal_relative, desired_speed)
        tail = self.coefficient_head(features).float().unflatten(-1, (len(FREE_ORDERS), AXES))
        return PrimitiveTrajectory.from_tail(tail, velocity.float(), acceleration.float(), self.config.horizon_s)

    def step(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, elapsed_s, state=None):
        if state is None:
            state = self.initial_visual_state(depth_m.shape[0], depth_m.device)
        temporal, state = self.flyvis(depth_m, state, elapsed_s)
        return self._predict(temporal, velocity, acceleration, goal_relative, desired_speed), state

    def forward_sequence(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, elapsed_s, state=None):
        prefix = depth_m.shape[:2]
        if any(x.shape[:2] != prefix for x in (velocity, acceleration, goal_relative, desired_speed)):
            raise ValueError('各条件必须逐帧对应深度观测。')
        if state is None:
            state = self.initial_visual_state(depth_m.shape[0], depth_m.device)
        temporal, state = self.flyvis.forward_sequence(depth_m, state, elapsed_s)
        prediction = self._predict(temporal, *(x.flatten(0, 1) for x in
                                              (velocity, acceleration, goal_relative, desired_speed)))
        return PrimitiveTrajectory(prediction.coefficients.unflatten(0, prefix), prediction.horizon_s), state

    def forward_cached(self, features, coverage, **conditions):
        temporal = self.flyvis.readout.project_features(features, coverage)
        return self._predict(temporal, **conditions)

    def forward_sequence_with_motion(self, depth_m, velocity, acceleration, goal_relative,
                                     desired_speed, *, elapsed_s, state=None):
        """Joint training path; ordinary inference does not evaluate the auxiliary head."""
        prefix = depth_m.shape[:2]
        if any(value.shape[:2] != prefix for value in (velocity, acceleration, goal_relative, desired_speed)):
            raise ValueError('Conditions must align with every observed depth frame.')
        started = time.perf_counter()
        values, coverage, state = self.flyvis.observe_sequence(depth_m, state, elapsed_s)
        features, measured = self.flyvis.readout.capture_features(values, coverage)
        after_circuit = time.perf_counter()
        head_device = self.token_types.weight.device
        features, measured = (item.to(head_device) for item in (features, measured))
        if self.profile_stages and head_device.type == 'mps':
            torch.mps.synchronize()
        after_transfer = time.perf_counter()
        temporal = self.flyvis.readout.project_features(features, measured)
        motion = self.flyvis.motion_readout(temporal.features).unflatten(0, prefix)
        prediction = self._predict(temporal, *(value.flatten(0, 1) for value in
                                              (velocity, acceleration, goal_relative, desired_speed)))
        if self.profile_stages and head_device.type == 'mps':
            torch.mps.synchronize()
        self.last_forward_times = {'circuit_forward_s': after_circuit-started,
                                   'feature_transfer_s': after_transfer-after_circuit,
                                   'heads_forward_s': time.perf_counter()-after_transfer}
        return PrimitiveTrajectory(prediction.coefficients.unflatten(0, prefix), prediction.horizon_s), motion, state

    def configure_training_devices(self, backbone_device, head_device, *, profile_stages):
        from microfly_flyvis.sparse_current import TrainableSynapticCurrent
        if torch.device(backbone_device).type != 'cpu':
            raise ValueError('Differentiable CSR backbone uses the CPU.')
        self.to(head_device)
        self.flyvis.to(backbone_device)
        self.flyvis.readout.encoder.to(head_device)
        self.flyvis.motion_readout.to(head_device)
        self.flyvis.circuit.current_operator = TrainableSynapticCurrent(self.flyvis.circuit)
        self.profile_stages = profile_stages
        self.last_forward_times = {}
        return self
