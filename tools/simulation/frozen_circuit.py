"""Single-stream CPU evaluation preserving the checkpoint's float32 scatter-add order."""
import numpy as np
from numba import njit
import torch
from torch import nn


@njit(cache=True, fastmath=False)
def ordered_current(row_offsets, source, weight, firing):
    current=np.empty(len(row_offsets)-1,dtype=np.float32)
    for node in range(len(current)):
        total=np.float32(0.)
        for edge in range(row_offsets[node],row_offsets[node+1]):
            total += weight[edge]*firing[source[edge]]
        current[node]=total
    return current


class FrozenCircuit(nn.Module):
    def __init__(self, circuit):
        super().__init__()
        self.native=circuit
        self.config=circuit.config
        if circuit.source.device.type!='cpu' or any(p.requires_grad for p in circuit.parameters()):
            raise ValueError('Expected a frozen CPU circuit.')
        target=circuit.target.numpy()
        # Stable grouping keeps the checkpoint's original addition order inside each target neuron.
        order=np.argsort(target,kind='stable')
        nodes=circuit.node_type.numel()
        self.offsets=np.r_[0,np.cumsum(np.bincount(target,minlength=nodes))].astype(np.int32)
        self.source=circuit.source.numpy()[order].astype(np.int32)
        w=circuit.signed_count.float()*circuit._expand_strength(circuit.strength.float().clamp_min(0))
        self.weight=w.numpy()[order]
        self.bias=circuit.bias.float()[circuit.node_type]
        self.tau=circuit.time_constant.float()[circuit.node_type].clamp_min(circuit.config.integration_dt_s)

    def initial_state(self,batch):
        return self.native.initial_state(batch)

    def sequence_timing(self,*args):
        return self.native.sequence_timing(*args)

    def prepare_current(self):
        """The frozen CPU kernel reuses its target-ordered weights across all frames."""
        return self.weight

    def forward(self,stimulus,state,elapsed_s=None,*,timing=None,prepared_current=None):
        if timing is None or stimulus.shape[0]!=1:
            return self.native(stimulus,state,elapsed_s=elapsed_s,timing=timing)
        activity=state.activity.float()
        gain=timing.dt/self.tau
        weight = self.weight if prepared_current is None else prepared_current
        for _ in range(timing.steps):
            firing=activity[0].relu().numpy()
            current=torch.from_numpy(ordered_current(self.offsets,self.source,weight,firing))[None]
            activity=activity+gain*(-activity+self.bias+current+stimulus.float())
        return type(state)(activity)
