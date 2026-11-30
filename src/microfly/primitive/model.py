"""深度 → 共享 FlyVis → 空间读出 → 10 维状态指令拼接 → 9 个系数。"""
import torch
from torch import nn
from ..layers import FeedForward
from ..planner.vision import FlyVisEncoder
from .config import load_backbone
from .trajectory import FREE_DIM, FREE_ORDERS, AXES, PrimitiveTrajectory

STATE_DIM = 2 * AXES                 # 当前速度、平动加速度
COMMAND_DIM = AXES + 1               # 相对目标位置、期望速度


class GoalPrimitiveModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        graph, vision, retina, circuit = load_backbone(config)
        self.flyvis = FlyVisEncoder(graph, vision, retina, circuit)
        # 共享位置 MLP 先读活动和视线，再做 max pooling；无几何旁路或自注意力。
        self.spatial_readout = FeedForward(config.local_feature_dim+AXES,
                                          config.readout_hidden_dim, config.visual_dim)
        self.coefficient_head = FeedForward(config.visual_dim+STATE_DIM+COMMAND_DIM,
                                           config.head_hidden_dim, FREE_DIM)

    def _predict(self, temporal, velocity, acceleration, goal_relative, desired_speed):
        prefix = velocity.shape[:-1]
        if velocity.shape[-1:] != (AXES,) or any(x.shape != velocity.shape for x in (acceleration, goal_relative)) or desired_speed.shape != (*prefix, 1):
            raise ValueError('模型条件需要 v[3]、a[3]、相对目标[3]、期望速度[1]。')
        local = torch.cat((temporal.features, temporal.directions.to(temporal.features)), dim=-1)
        visual = self.spatial_readout(local).amax(dim=-2)
        condition = torch.cat((velocity, acceleration, goal_relative, desired_speed), dim=-1)
        # 状态、指令保留 SI 单位与目标距离；不做逐样本归一化。
        features = torch.cat((visual, condition.to(visual)), dim=-1)
        tail = self.coefficient_head(features).float().unflatten(-1, (len(FREE_ORDERS), AXES))
        return PrimitiveTrajectory.from_tail(tail, velocity.float(), acceleration.float(), self.config.horizon_s)

    def step(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, elapsed_s, state=None):
        temporal, state = self.flyvis(depth_m, state, elapsed_s)
        return self._predict(temporal, velocity, acceleration, goal_relative, desired_speed), state

    def forward_sequence(self, depth_m, velocity, acceleration, goal_relative, desired_speed, *, elapsed_s, state=None):
        prefix = depth_m.shape[:2]
        if any(x.shape[:2] != prefix for x in (velocity, acceleration, goal_relative, desired_speed)):
            raise ValueError('各条件必须逐帧对应深度观测。')
        temporal, state = self.flyvis.forward_sequence(depth_m, state, elapsed_s)
        prediction = self._predict(temporal, *(x.flatten(0, 1) for x in (velocity, acceleration, goal_relative, desired_speed)))
        return PrimitiveTrajectory(prediction.coefficients.unflatten(0, prefix), prediction.horizon_s), state

    def forward(self, **inputs):
        return self.forward_sequence(**inputs)

    @torch.no_grad()
    def warmup(self, depth_m, elapsed_s, state=None):
        if depth_m.shape[1] != self.config.warmup_frames:
            raise ValueError('预热必须使用配置要求的真实历史帧数。')
        return self.flyvis.advance_sequence(depth_m, state, elapsed_s).detach()

    @torch.no_grad()
    def project_parameters(self):
        self.flyvis.circuit.project_parameters()
