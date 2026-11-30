"""Differentiable CSR synaptic currents with fixed anatomical topology."""
import torch
from torch import nn
from torch.autograd.function import once_differentiable


class _SparseProduct(torch.autograd.Function):
    """CSR product whose gradients stay in the fixed topology's dense value vector."""

    @staticmethod
    def forward(ctx, values, rhs, crow, col, transpose_crow, transpose_col, transpose_order):
        ctx.save_for_backward(values, rhs, crow, col, transpose_crow, transpose_col, transpose_order)
        size = (crow.numel()-1, rhs.shape[0])
        matrix = torch.sparse_csr_tensor(crow, col, values, size=size)
        return torch.sparse.mm(matrix, rhs)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        values, rhs, crow, col, transpose_crow, transpose_col, transpose_order = ctx.saved_tensors
        size = (crow.numel()-1, rhs.shape[0])
        # dW_ij = dot(dY_i, X_j), evaluated only at existing anatomical edges.
        matrix = torch.sparse_csr_tensor(crow, col, values, size=size)
        value_gradient = torch.sparse.sampled_addmm(
            matrix, gradient.contiguous(), rhs.T.contiguous(), beta=0).values()
        # dX = W^T dY. The transpose pattern is static and prepared once.
        transpose = torch.sparse_csr_tensor(transpose_crow, transpose_col,
                                           values[transpose_order], size=size[::-1])
        rhs_gradient = torch.sparse.mm(transpose, gradient.contiguous())
        return value_gradient, rhs_gradient, None, None, None, None, None


class TrainableSynapticCurrent(nn.Module):
    def __init__(self, circuit):
        super().__init__()
        self.nodes = circuit.node_type.numel()
        pair = circuit.target * self.nodes + circuit.source
        unique, inverse = torch.unique(pair, sorted=True, return_inverse=True)
        rows = torch.div(unique, self.nodes, rounding_mode='floor')
        counts = torch.bincount(rows, minlength=self.nodes)
        self.register_buffer('crow', torch.cat((counts.new_zeros(1), counts.cumsum(0))), persistent=False)
        self.register_buffer('col', unique.remainder(self.nodes), persistent=False)
        self.register_buffer('edge_to_entry', inverse, persistent=False)
        transposed_pair = self.col * self.nodes + rows
        order = transposed_pair.argsort()
        counts = torch.bincount(self.col, minlength=self.nodes)
        self.register_buffer('transpose_crow', torch.cat((counts.new_zeros(1), counts.cumsum(0))), persistent=False)
        self.register_buffer('transpose_col', rows[order], persistent=False)
        self.register_buffer('transpose_order', order, persistent=False)

    def prepare(self, edge_weights):
        # Share dense values between time steps, so autograd accumulates dense gradients.
        # Sharing the CSR autograd node would require sparse addition (MKL on CPU).
        return edge_weights.new_zeros(self.col.numel()).scatter_add(0, self.edge_to_entry, edge_weights)

    def forward(self, activity, values):
        return _SparseProduct.apply(values, activity.relu().T.contiguous(), self.crow, self.col,
                                    self.transpose_crow, self.transpose_col, self.transpose_order).T
