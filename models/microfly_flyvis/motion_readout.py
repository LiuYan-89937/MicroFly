"""Training-only motion supervision of the shared spatial visual representation."""
from torch import nn
from microfly.layers import FeedForward


class MotionReadout(nn.Module):
    def __init__(self, feature_dim, hidden_dim):
        super().__init__()
        self.projection = FeedForward(feature_dim, hidden_dim, 2)

    def forward(self, features):
        # No depths, camera poses, velocities or goals enter this head.
        return self.projection(features.to(self.projection.gate_projection.weight.dtype))
