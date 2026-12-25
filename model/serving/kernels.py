import torch
import triton
import triton.language as tl


@triton.jit
def _entropy_parts(
    logits,
    partial,
    stride: tl.constexpr,
    vocab: tl.constexpr,
    chunks: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = part * block + tl.arange(0, block)
    x = tl.load(logits + row * stride + col, mask=col < vocab, other=-float("inf")).to(tl.float32)
    maximum = tl.max(x, 0)
    weight = tl.exp(x - maximum)
    total = tl.sum(weight, 0)
    moment = tl.sum(weight * tl.where(col < vocab, x, 0.0), 0)
    offset = (row * chunks + part) * 3
    tl.store(partial + offset, maximum)
    tl.store(partial + offset + 1, total)
    tl.store(partial + offset + 2, moment)


@triton.jit
def _entropy_reduce(partial, output, chunks: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, block)
    offset = (row * chunks + part) * 3
    maximum = tl.load(partial + offset, mask=part < chunks, other=-float("inf"))
    total = tl.load(partial + offset + 1, mask=part < chunks, other=0.0)
    moment = tl.load(partial + offset + 2, mask=part < chunks, other=0.0)
    scale = tl.max(maximum, 0)
    factor = tl.exp(maximum - scale)
    norm = tl.sum(total * factor, 0)
    mean = tl.sum(moment * factor, 0) / norm
    tl.store(output + row, scale + tl.log(norm) - mean)


def full_entropy(logits):
    if logits.ndim != 2 or logits.stride(1) != 1 or not logits.is_cuda:
        x = logits.float()
        return torch.logsumexp(x, -1) - (x.softmax(-1) * x).sum(-1)
    rows, vocab = logits.shape
    chunks = triton.cdiv(vocab, 4096)
    partial = torch.empty((rows, chunks, 3), device=logits.device, dtype=torch.float32)
    output = torch.empty(rows, device=logits.device, dtype=torch.float32)
    _entropy_parts[(rows, chunks)](
        logits, partial, logits.stride(0), vocab, chunks, 4096, enable_fp_fusion=False
    )
    _entropy_reduce[(rows,)](
        partial, output, chunks, triton.next_power_of_2(chunks), enable_fp_fusion=False
    )
    return output


@triton.jit
def _decode_pool(
    hidden,
    entropy,
    slots,
    hidden_sum,
    mass_sum,
    stride: tl.constexpr,
    dim: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.program_id(1) * block + tl.arange(0, block)
    slot = tl.load(slots + row)
    mass = tl.exp(tl.load(entropy + row))
    x = tl.load(hidden + row * stride + lane, mask=lane < dim, other=0.0).to(tl.float32)
    old = tl.load(hidden_sum + slot * dim + lane, mask=lane < dim, other=0.0)
    tl.store(hidden_sum + slot * dim + lane, old + mass * x, mask=lane < dim)
    if tl.program_id(1) == 0:
        previous = tl.load(mass_sum + slot)
        tl.store(mass_sum + slot, previous + mass)


def accumulate_decode(hidden, entropy, slots, sums):
    _decode_pool[(len(slots), triton.cdiv(hidden.shape[1], 1024))](
        hidden,
        entropy,
        slots,
        sums["hidden"],
        sums["mass"],
        hidden.stride(0),
        hidden.shape[1],
        1024,
        enable_fp_fusion=False,
    )


@triton.jit
def _advance_spikes(
    current,
    entropy,
    offsets,
    slots,
    neuron_state,
    spike_sum,
    threshold: tl.constexpr,
    gamma: tl.constexpr,
    delta: tl.constexpr,
    u_th: tl.constexpr,
    u_reset: tl.constexpr,
    eta: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, block)
    slot = tl.load(slots + row)
    first = tl.load(offsets + row)
    end = tl.load(offsets + row + 1)
    location = slot * width + lane
    v = tl.load(neuron_state + location, mask=lane < width, other=0.0)
    n = tl.load(spike_sum + location, mask=lane < width, other=0.0)
    for j in range(first, end):
        x = tl.load(current + j * width + lane, mask=lane < width, other=0.0)
        e = tl.load(entropy + j)
        u = gamma * v + delta * x
        s = (u >= u_th).to(tl.float32)
        v = tl.where(e >= threshold, u * (1.0 - s) + u_reset * s, u - eta * u_th * s)
        n += s
    tl.store(neuron_state + location, v, mask=lane < width)
    tl.store(spike_sum + location, n, mask=lane < width)
