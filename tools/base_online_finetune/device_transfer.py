"""Own CPU/MPS transfer storage until both forward and backward copies finish."""
import torch


def _copy(value, device, dtype):
    device = torch.device(device)
    # MPS cannot represent float64: perform precision changes on the host.
    if value.device.type == 'mps':
        host = value.to('cpu', copy=True)
        torch.mps.synchronize()
    else:
        host = value
    host = host.to(dtype=dtype).contiguous()
    result = host.to(device=device, copy=True)
    if device.type == 'mps':
        # Keep host alive until the GPU has consumed the transfer.
        torch.mps.synchronize()
    return result


class _DeviceTransfer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, device, dtype):
        ctx.source_device, ctx.source_dtype = value.device, value.dtype
        return _copy(value, device, dtype)

    @staticmethod
    def backward(ctx, gradient):
        return _copy(gradient, ctx.source_device, ctx.source_dtype), None, None


def differentiable_transfer(value, device, dtype):
    """A precision/device conversion with an explicit gradient copy lifetime."""
    device = torch.device(device)
    if value.device == device:
        return value.to(dtype=dtype)
    if {value.device.type, device.type} != {'cpu', 'mps'}:
        return value.to(device=device, dtype=dtype)
    return _DeviceTransfer.apply(value, device, dtype)
