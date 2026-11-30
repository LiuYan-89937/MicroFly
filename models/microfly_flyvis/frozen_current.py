"""Fixed signed synaptic sum as a compressed sparse matrix for frozen CPU inference."""
import torch
from torch import nn


class FrozenSynapticCurrent(nn.Module):
    """W[target, source] sums the same signed edge weights as scatter aggregation."""

    def __init__(self, circuit):
        super().__init__()
        if any(parameter.requires_grad for parameter in circuit.parameters()):
            raise ValueError('Fixed synaptic currents require frozen circuit parameters.')
        if circuit.source.device.type != 'cpu':
            raise ValueError('This compressed sparse cache backend requires CPU extraction.')
        weight = circuit.signed_count.float() * circuit._expand_strength(circuit.strength.float().clamp_min(0))
        indices = torch.stack((circuit.target, circuit.source))
        nodes = circuit.node_type.numel()
        adjacency = torch.sparse_coo_tensor(indices, weight.detach(), (nodes, nodes)).coalesce().to_sparse_csr()
        self.register_buffer('adjacency', adjacency, persistent=False)

    def prepare(self, edge_weights):
        """Match the circuit operator contract while reusing the immutable CSR matrix."""
        if edge_weights.requires_grad:
            raise ValueError('Frozen current preparation cannot receive trainable edge weights.')
        return self.adjacency

    def forward(self, activity, adjacency):
        if torch.is_grad_enabled():
            raise RuntimeError('Frozen current extraction must run without autograd.')
        return torch.sparse.mm(adjacency, activity.relu().T.contiguous()).T
