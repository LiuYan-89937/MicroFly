"""Preserve retinotopic activity until learned, local spatial encoding."""
import torch
from torch import nn
from torch.nn import functional as F

from microfly.layers import FeedForward
from microfly.tokens import RetinalTokens


def retinal_neighbors(uv):
    """Self and adjacent columns on the axial hexagonal lattice; no padding neurons."""
    delta = uv[:, None] - uv[None, :]
    u, v = delta.unbind(-1)
    adjacent = (u.square() + u*v + v.square()) <= 1
    rows = [row.nonzero().flatten() for row in adjacent]
    width = max(row.numel() for row in rows)
    indices = torch.arange(len(uv))[:, None].expand(-1, width).clone()
    valid = torch.zeros_like(indices, dtype=torch.bool)
    for index, neighbors in enumerate(rows):
        indices[index, :len(neighbors)] = neighbors
        valid[index, :len(neighbors)] = True
    return indices, valid


class LocalRetinalAttention(nn.Module):
    """Gather only neighboring keys/values; never build a dense all-position attention map."""

    def __init__(self, width, heads, hidden_dim, dropout, norm_eps):
        super().__init__()
        if width % heads:
            raise ValueError('Retinal token width must be divisible by attention heads.')
        self.heads = heads
        self.head_width = width // heads
        self.dropout = dropout
        self.attention_norm = nn.LayerNorm(width, eps=norm_eps)
        self.qkv = nn.Linear(width, 3*width)
        self.relative_bias = nn.Linear(3, heads, bias=False)
        self.output = nn.Linear(width, width)
        self.feedforward_norm = nn.LayerNorm(width, eps=norm_eps)
        self.feedforward = FeedForward(width, hidden_dim, width)

    def forward(self, tokens, neighbors, valid, relative_directions):
        return self.attend(tokens, neighbors, valid, self.relative_bias(relative_directions))

    def attend(self, tokens, neighbors, valid, relative_bias):
        query, key, value = self.qkv(self.attention_norm(tokens)).chunk(3, dim=-1)
        query = query.unflatten(-1, (self.heads, self.head_width))
        key = key.unflatten(-1, (self.heads, self.head_width))[:, neighbors]
        value = value.unflatten(-1, (self.heads, self.head_width))[:, neighbors]
        scores = (query[:, :, None] * key).sum(-1) / self.head_width**0.5
        scores = scores + relative_bias[None]
        scores = scores.masked_fill(~valid[None, :, :, None], -torch.inf)
        weights = F.dropout(scores.softmax(dim=2), p=self.dropout, training=self.training)
        attended = (weights[..., None] * value).sum(dim=2).flatten(-2)
        tokens = tokens + self.output(attended)
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class RetinalFeatureEncoder(nn.Module):
    """Shared by trajectory and motion heads; retains one token for every retinal position."""

    def __init__(self, uv, present, directions, vision):
        super().__init__()
        self.register_buffer('present', present.T.clone())
        self.register_buffer('directions', directions.clone())
        neighbors, valid = retinal_neighbors(uv)
        self.register_buffer('neighbors', neighbors)
        self.register_buffer('neighbor_valid', valid)
        self.register_buffer('relative_directions', directions[neighbors]-directions[:, None])
        input_width = 2*present.shape[0]+1
        self.identity_projection = nn.Linear(input_width, vision.model_dim)
        self.projection = FeedForward(input_width, vision.ffn_dim, vision.model_dim)
        self.position_projection = nn.Linear(directions.shape[-1], vision.model_dim, bias=False)
        self.local_layers = nn.ModuleList([
            LocalRetinalAttention(vision.model_dim, vision.attention_heads,
                                  vision.attention_ffn_dim, vision.attention_dropout, vision.norm_eps)
            for _ in range(vision.local_attention_layers)
        ])

    def forward(self, activity, coverage):
        activity = activity.to(self.identity_projection.weight.dtype)
        coverage = coverage.to(activity)
        present = self.present[None].expand(activity.shape[0], -1, -1)
        features = torch.cat((activity*present, present.to(activity), coverage[..., None]), dim=-1)
        # The signed linear path preserves amplitude information around normalized residual branches.
        tokens = self.identity_projection(features) + self.projection(features)
        tokens = tokens + self.position_projection(self.directions)[None]
        for layer in self.local_layers:
            tokens = layer(tokens, self.neighbors, self.neighbor_valid, self.relative_directions)
        return RetinalTokens(tokens, self.directions[None].expand(activity.shape[0], -1, -1), coverage)


class RetinalReadout(nn.Module):
    """Cache raw signed activity; masks and geometry are static model metadata."""

    def __init__(self, uv, output_nodes, cell_types, directions, vision):
        super().__init__()
        self.cell_types = cell_types
        self.register_buffer('uv', uv.clone())
        self.register_buffer('output_nodes', output_nodes.clamp_min(0))
        self.register_buffer('output_present', output_nodes >= 0)
        self.encoder = RetinalFeatureEncoder(uv, self.output_present, directions, vision)

    @property
    def cache_feature_shape(self):
        return (self.uv.shape[0], len(self.cell_types))

    def cache_layout(self):
        return {'schema': 'signed_retinal_activity_v1', 'cell_types': list(self.cell_types),
                'uv': self.uv.tolist(), 'present': self.output_present.T.tolist()}

    def capture_features(self, activity, coverage):
        return (activity*self.output_present).transpose(-1, -2), coverage

    def project_features(self, features, coverage):
        if features.shape[1:] != self.cache_feature_shape or coverage.shape != features.shape[:2]:
            raise ValueError('Expected unpooled retinal activity and per-position coverage.')
        return self.encoder(features, coverage)

    def forward(self, activity, coverage):
        return self.project_features(*self.capture_features(activity, coverage))
