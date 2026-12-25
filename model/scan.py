import torch
import triton
import triton.language as tl
from spikingjelly.activation_based import surrogate


@triton.jit
def _scan(
    signals,
    resets,
    offsets,
    output,
    gamma,
    delta,
    threshold,
    reset,
    eta,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, block)
    start = tl.load(offsets + row)
    stop = tl.load(offsets + row + 1)
    voltage = tl.full((block,), 0.0, tl.float32)
    for token in range(start, stop):
        index = token * width + lane
        current = tl.load(signals + index, mask=lane < width, other=0.0)
        potential = gamma * voltage + delta * current
        spike = (potential >= threshold).to(tl.float32)
        voltage = tl.where(
            tl.load(resets + token),
            potential * (1.0 - spike) + reset * spike,
            potential - eta * threshold * spike,
        )
        tl.store(output + index, potential, mask=lane < width)


def spike_scan(neuron, currents, hard_reset, sizes):
    offsets = torch.tensor([0, *sizes], dtype=torch.int32, device=currents.device)
    offsets = offsets.cumsum(0, dtype=torch.int32)
    params = (neuron.gamma, neuron.delta, neuron.u_th, neuron.u_reset, neuron.eta)
    return _Spikes.apply(
        currents.contiguous(),
        hard_reset.contiguous(),
        offsets,
        tuple(p.item() for p in params),
        neuron.spike.alpha,
    )


@triton.jit
def _backprop(
    ds_du,
    dv_du,
    ds,
    dx,
    offsets,
    gamma: tl.constexpr,
    delta: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, block)
    start = tl.load(offsets + row)
    stop = tl.load(offsets + row + 1)
    carry = tl.full((block,), 0.0, tl.float32)
    for i in range(stop - start):
        idx = (stop - 1 - i) * width + lane
        slope = tl.load(ds_du + idx, mask=lane < width, other=0.0)
        dv = tl.load(dv_du + idx, mask=lane < width, other=0.0)
        grad = tl.load(ds + idx, mask=lane < width, other=0.0) * slope + carry * dv
        tl.store(dx + idx, delta * grad, mask=lane < width)
        carry = gamma * grad


class _Spikes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, current, resets, offsets, params, alpha):
        gamma, delta, threshold, reset, eta = params
        width = current.shape[-1]
        u = torch.empty_like(current)
        _scan[(len(offsets) - 1,)](
            current,
            resets,
            offsets,
            u,
            gamma,
            delta,
            threshold,
            reset,
            eta,
            width,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
        spikes = (u >= threshold).to(current.dtype)
        ctx.save_for_backward(u, spikes, resets, offsets)
        ctx.params, ctx.alpha = params, alpha
        return spikes

    @staticmethod
    def backward(ctx, grad_spikes):
        u, spikes, resets, offsets = ctx.saved_tensors
        gamma, delta, threshold, reset, eta = ctx.params
        ds_du, _ = surrogate.sigmoid_backward(torch.ones_like(u), u - threshold, ctx.alpha)
        dv_du = torch.where(
            resets[:, None], 1.0 - spikes + (reset - u) * ds_du, 1.0 - eta * threshold * ds_du
        )
        dx = torch.empty_like(u)
        width = u.shape[-1]
        _backprop[(len(offsets) - 1,)](
            ds_du,
            dv_du,
            grad_spikes.contiguous(),
            dx,
            offsets,
            gamma,
            delta,
            width,
            triton.next_power_of_2(width),
            enable_fp_fusion=False,
        )
        return dx, None, None, None, None
