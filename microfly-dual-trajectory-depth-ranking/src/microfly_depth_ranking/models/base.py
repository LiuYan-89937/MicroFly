"""FlyVis spatial tokens and separate condition tokens for quintic prediction."""
import torch
from torch import nn

from ..vision.layers import FeedForward
from ..vision.encoder import FlyVisEncoder
from .config import load_backbone

AXES = 3
BASE_COEFFICIENT_DIM = AXES * 3


class GoalPrimitiveModel(nn.Module):
    """Fuse spatial observations and four independently encoded conditions."""

    CONDITION_DIMENSIONS = (('velocity', AXES), ('acceleration', AXES),
                            ('goal_relative', AXES), ('desired_speed', 1))

    def __init__(self, config):
        super().__init__()
        self.config = config
        graph, vision, retina, circuit = load_backbone(config)
        self.flyvis = FlyVisEncoder(graph, vision, retina, circuit)
        token_dim = config.visual_dim
        self.condition_encoders = nn.ModuleDict({
            name: FeedForward(width, config.condition_hidden_dim, token_dim)
            for name, width in self.CONDITION_DIMENSIONS
        })
        self.token_types = nn.Embedding(1 + len(self.CONDITION_DIMENSIONS), token_dim)
        self.condition_query_norm = nn.LayerNorm(token_dim, eps=config.norm_eps)
        self.visual_memory_norm = nn.LayerNorm(token_dim, eps=config.norm_eps)
        self.condition_attention = nn.MultiheadAttention(token_dim, config.attention_heads,
                                                         dropout=config.attention_dropout,
                                                         batch_first=True)
        self.condition_feedforward_norm = nn.LayerNorm(token_dim, eps=config.norm_eps)
        self.condition_feedforward = FeedForward(token_dim, config.attention_ffn_dim, token_dim)
        raw_condition_dim = sum(width for _, width in self.CONDITION_DIMENSIONS)
        self.register_buffer('condition_mean', torch.zeros(raw_condition_dim))
        self.register_buffer('condition_scale', torch.ones(raw_condition_dim))
        self.register_buffer('condition_statistics_ready', torch.tensor(False))
        fused_dim = token_dim * len(self.CONDITION_DIMENSIONS) + raw_condition_dim
        self.coefficient_head = FeedForward(fused_dim, config.head_hidden_dim, BASE_COEFFICIENT_DIM)

    def condition_features(self, temporal, velocity, acceleration, goal_relative, desired_speed, **extra_conditions):
        """Shared visual/condition fusion, independent of the trajectory output coordinates."""
        prefix = velocity.shape[:-1]
        supplied = dict(velocity=velocity, acceleration=acceleration,
                        goal_relative=goal_relative, desired_speed=desired_speed, **extra_conditions)
        if set(supplied) != {name for name, _ in self.CONDITION_DIMENSIONS}:
            raise ValueError('Supplied conditions differ from the model input contract.')
        if any(supplied[name].shape != (*prefix, width) for name, width in self.CONDITION_DIMENSIONS):
            raise ValueError('Condition batch shapes or dimensions differ from the model input contract.')
        visual = temporal.features + self.token_types.weight[0]
        conditions = tuple(supplied[name] for name, _ in self.CONDITION_DIMENSIONS)
        if not bool(self.condition_statistics_ready):
            raise RuntimeError('Fit condition statistics from training labels before using this model.')
        normalized_conditions = (torch.cat(conditions, dim=-1).to(visual)-self.condition_mean)/self.condition_scale
        encoded_conditions = normalized_conditions.split([width for _, width in self.CONDITION_DIMENSIONS], dim=-1)
        condition_tokens = torch.stack([
            self.condition_encoders[name](value.to(visual)) + self.token_types.weight[index + 1]
            for index, ((name, _), value) in enumerate(zip(self.CONDITION_DIMENSIONS, encoded_conditions, strict=True))
        ], dim=-2)
        queries = self.condition_query_norm(condition_tokens)
        memory = self.visual_memory_norm(visual)
        # Normalize attention keys while retaining visual amplitude in the transmitted values.
        attended, _ = self.condition_attention(queries, memory, visual, need_weights=False)
        condition_tokens = condition_tokens + attended
        condition_tokens = condition_tokens + self.condition_feedforward(
            self.condition_feedforward_norm(condition_tokens))
        condition_summary = condition_tokens.flatten(-2)
        return torch.cat((condition_summary, normalized_conditions), dim=-1)


    @torch.no_grad()
    def fit_condition_statistics(self, training_conditions):
        """Fixed training-only affine coordinates; physical trajectory boundaries are unchanged."""
        if self.config.condition_scaling == 'none':
            self.condition_mean.zero_()
            self.condition_scale.fill_(1)
            self.condition_statistics_ready.fill_(True)
            return
        values = torch.cat([training_conditions[name].detach().cpu().float()
                            for name, _ in self.CONDITION_DIMENSIONS], dim=-1)
        if values.ndim != 2 or not len(values) or not bool(torch.isfinite(values).all()):
            raise ValueError('Condition statistics require finite, registered training-label states.')
        mean = values.mean(0)
        scale = values.std(0, unbiased=False)
        scale = torch.where(scale > self.config.norm_eps, scale, torch.ones_like(scale))
        self.condition_mean.copy_(mean)
        self.condition_scale.copy_(scale)
        self.condition_statistics_ready.fill_(True)


    def forward(self, **inputs):
        return self.forward_sequence(**inputs)



    def initial_visual_state(self, batch_size, device):
        requested = torch.device(device)
        actual = self.flyvis.circuit.bias.device
        if requested.type != actual.type or (requested.index is not None and requested.index != actual.index):
            raise ValueError('Move the model to the input device before initializing stream state.')
        return self.flyvis.initial_state(batch_size)

    def reset_visual_state(self, state, reset_mask):
        return self.flyvis.reset_state(state, reset_mask)

    @torch.no_grad()
    def warmup(self, depth_m, elapsed_s, state=None):
        # Any explicit continuous history is allowed; there is no per-label fixed 30-frame replay.
        return self.flyvis.advance_sequence(depth_m, state, elapsed_s).detach()

    @torch.no_grad()
    def project_parameters(self):
        self.flyvis.circuit.project_parameters()
