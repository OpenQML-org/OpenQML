"""CUDA trajectory sampling on the same CSR orbit consumed by Rust."""

import math
from contextlib import nullcontext

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..errors import BackendError, NumericalError, ResourceError, ValidationError

_BLOCK = 128


@triton.jit
def _mix(word):
    word = (word ^ (word >> 30)) * 0xBF58476D1CE4E5B9
    word = (word ^ (word >> 27)) * 0x94D049BB133111EB
    return word ^ (word >> 31)


@triton.jit
def _uniform(state):
    return ((_mix(state) >> 12).to(tl.float64) + 0.5) * (1.0 / 4503599627370496)


@triton.jit(do_not_specialize=["count", "base", "jump_limit"])
def _sample_csr(
    offsets,
    targets,
    signs,
    cumulative,
    potential,
    moments,
    parameters,
    seed,
    output,
    jump_output,
    count,
    base,
    jump_limit,
    BLOCK: tl.constexpr,
    CUDA: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    lane = block * BLOCK + tl.arange(0, BLOCK)
    valid = lane < count
    clock = tl.where(valid, tl.load(parameters), 0.0).to(tl.float64)
    log_bound = tl.load(parameters + 1)
    seed_word = tl.load(seed).to(tl.uint64)
    state = tl.full((BLOCK,), 0, tl.int64)
    random = _mix(seed_word ^ (lane.to(tl.uint64) + base.to(tl.uint64)))
    phase = tl.full((BLOCK,), 1.0, tl.float64)
    log_weight = tl.full((BLOCK,), 0.0, tl.float64)
    jumps = tl.full((), 0, tl.int64)
    exceeded = tl.full((), False, tl.int1)
    while (tl.sum((clock > 0).to(tl.int32), axis=0) > 0) & (~exceeded):
        active = clock > 0
        first = tl.load(offsets + state, active, 0)
        end = tl.load(offsets + state + 1, active, 0)
        edges = active & (first < end)
        rate = tl.load(cumulative + end - 1, edges, 1.0)
        growth = tl.load(potential + state, active, 0.0)
        random = random + 0x9E3779B97F4A7C15
        uniform = _uniform(random)
        if CUDA:
            wait = -libdevice.log(uniform) / rate
        else:
            wait = -tl.log(uniform) / rate
        take = edges & (wait < clock)
        log_weight += growth * tl.where(take, wait, clock)
        clock = tl.where(take, clock - wait, 0.0)
        step_jumps = tl.sum(take.to(tl.int32), axis=0).to(tl.int64)
        exceeded = step_jumps > jump_limit - jumps
        if not exceeded:
            jumps += step_jumps
            random = random + 0x9E3779B97F4A7C15
            draw = _uniform(random) * rate
            high = tl.where(take, end, first)
            low = first
            while tl.sum((low < high).to(tl.int32), axis=0) > 0:
                search = low < high
                middle = low + (high - low) // 2
                cutoff = tl.load(cumulative + middle, search, 0.0)
                right = search & (cutoff <= draw)
                low = tl.where(right, middle + 1, low)
                high = tl.where(search & (~right), middle, high)
            edge = tl.minimum(low, end - 1)
            state = tl.where(take, tl.load(targets + edge, take, 0), state)
            phase *= tl.load(signs + edge, take, 1).to(tl.float64)

    if CUDA:
        weight = libdevice.exp(log_weight - log_bound)
    else:
        weight = tl.exp(log_weight - log_bound)
    scores = phase * weight * tl.load(moments + state, valid, 0.0)
    count_in_block = tl.minimum(count - block * BLOCK, BLOCK)
    mean = tl.sum(scores, axis=0) / count_in_block
    delta = tl.where(valid, scores - mean, 0.0)
    tl.store(output + 3 * block, mean)
    tl.store(output + 3 * block + 1, tl.sum(delta * delta, axis=0))
    tl.store(jump_output + 3 * block + 2, tl.where(exceeded, -1, jumps))


def cuda_device(device):
    try:
        target = torch.device("cuda" if device is None else device)
    except (RuntimeError, TypeError) as exc:
        raise ValidationError("Provide a CUDA device such as 'cuda:0'.") from exc
    if target.type != "cuda":
        raise ValidationError("Triton trajectories require a CUDA device.")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise BackendError("Triton trajectories require an available NVIDIA CUDA GPU.")
    if target.index is not None and target.index >= torch.cuda.device_count():
        raise BackendError("The requested CUDA device is unavailable.")
    return target


def sample_orbit(orbit, moments, *, time, log_bound, samples, max_jumps, seed, workspace, device):
    # Keep indices signed on the device for portable Triton pointer arithmetic.
    offsets, targets, signs, cumulative, potential = orbit.csr()
    host = (
        offsets.astype(np.int64, copy=False),
        targets.astype(np.int64, copy=False),
        signs,
        cumulative,
        potential,
        moments,
        np.array([time, log_bound], dtype=np.float64),
        np.array([seed], dtype=np.uint64).view(np.int64),
    )
    blocks = min(8192, (workspace - sum(array.nbytes for array in host)) // 24)
    if blocks < 1:
        raise ResourceError("Triton trajectory workspace exceeds max_memory_mb.")
    count = jumps = 0
    mean = m2 = 0.0
    try:
        inputs = tuple(torch.from_numpy(array).to(device, non_blocking=True) for array in host)
        output = torch.empty((blocks, 3), dtype=torch.float64, device=device)
        jump_output = output.view(torch.int64)
        for start in range(0, samples, blocks * _BLOCK):
            size = min(samples - start, blocks * _BLOCK)
            grid = triton.cdiv(size, _BLOCK)
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                _sample_csr[(grid,)](
                    *inputs,
                    output,
                    jump_output,
                    size,
                    start,
                    max_jumps - jumps,
                    BLOCK=_BLOCK,
                    CUDA=device.type == "cuda",
                    num_warps=4,
                )
            # Transfer statistics for blocks, not the trajectories. Float and
            # integer parts share one host synchronization per bounded launch.
            data = output[:grid].cpu().numpy()
            block_jumps = data[:, 2].view(np.int64)
            jumps += sum(map(int, block_jumps))
            if np.any(block_jumps < 0) or jumps > max_jumps:
                raise ResourceError("Lindblad trajectories exceed max_jumps.")
            counts = np.minimum(size - _BLOCK * np.arange(grid), _BLOCK)
            batch_mean = float(np.dot(counts, data[:, 0]) / size)
            batch_m2 = float(np.sum(data[:, 1]) + np.dot(counts, (data[:, 0] - batch_mean) ** 2))
            delta = batch_mean - mean
            total = count + size
            mean += delta * (size / total)
            m2 += batch_m2 + delta * delta * count * (size / total)
            count = total
    except torch.cuda.OutOfMemoryError as exc:
        raise ResourceError("Triton trajectory workspace exceeds available CUDA memory.") from exc
    if not math.isfinite(mean) or not math.isfinite(m2):
        raise NumericalError("Triton trajectories produced nonfinite estimates.")
    return mean, math.sqrt(max(0.0, m2) / (count - 1) / count), jumps
