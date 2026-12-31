"""Indexed complex transfer products and tied-state gradients for CUDA."""

from contextlib import nullcontext

import numpy as np
import torch
import triton
import triton.language as tl

from ..errors import ValidationError


@triton.jit
def _product(
    W,
    X,
    Index,
    Out,
    D,
    REVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program contracts a column (or row) of the selected transfer block.
    pid = tl.program_id(0).to(tl.int64)
    b, j = pid // D, pid % D
    start = tl.load(Index + b) * D * D
    re = tl.full((BLOCK,), 0.0, tl.float64)
    im = tl.full((BLOCK,), 0.0, tl.float64)
    # Keep dynamic bounds on the device, including in the Triton interpreter.
    p = 0
    while p < D:
        i = p + tl.arange(0, BLOCK)
        valid = i < D
        x = 2 * (b * D + i)
        if REVERSE:
            w = 2 * (start + j * D + i)
        else:
            w = 2 * (start + i.to(tl.int64) * D + j)
        a = tl.load(X + x, valid, 0.0)
        c = tl.load(X + x + 1, valid, 0.0)
        u = tl.load(W + w, valid, 0.0)
        v = tl.load(W + w + 1, valid, 0.0)
        re += a * u - c * v
        im += a * v + c * u
        p += BLOCK
    tl.store(Out + 2 * pid, tl.sum(re, axis=0))
    tl.store(Out + 2 * pid + 1, tl.sum(im, axis=0))


@triton.jit
def _accumulate(G, Left, Right, Index, D, BLOCK: tl.constexpr):
    # Multiple examples can address the same state. Add both real coordinates.
    b = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    start = tl.load(Index + b) * D * D
    size = D.to(tl.int64) * D
    tile = k * BLOCK
    while tile < size:
        pos = tile + tl.arange(0, BLOCK)
        valid = pos < size
        x = 2 * (b * D + pos // D)
        y = 2 * (b * D + pos % D)
        a = tl.load(Left + x, valid, 0.0)
        c = tl.load(Left + x + 1, valid, 0.0)
        u = tl.load(Right + y, valid, 0.0)
        v = tl.load(Right + y + 1, valid, 0.0)
        offset = 2 * (start + pos)
        tl.atomic_add(G + offset, a * u + c * v, mask=valid, sem="relaxed")
        tl.atomic_add(G + offset + 1, a * v - c * u, mask=valid, sem="relaxed")
        tile += tl.num_programs(1) * BLOCK


def _launch_device(*tensors):
    device = tensors[0].device
    if any(tensor.device != device for tensor in tensors):
        raise ValidationError("Transfer operands must reside on the same device.")
    # Triton selects its launch stream from the current device. Enter a
    # scoped context for the selected tensor device and restore the caller's
    # device afterwards. CPU interpreter execution needs no CUDA context.
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def product(weights, vector, indices, *, reverse=False):
    batch, d = vector.shape
    with _launch_device(weights, vector, indices):
        out = torch.empty_like(vector, memory_format=torch.contiguous_format)
        tile = min(256, triton.next_power_of_2(d))
        _product[(batch * d,)](
            weights.view(torch.float64),
            vector.resolve_conj().contiguous().view(torch.float64),
            indices,
            out.view(torch.float64),
            d,
            reverse,
            tile,
            num_warps=1 if tile <= 32 else 4,
        )
    return out


def accumulate(gradient, left, right, indices):
    batch, d = left.shape
    with _launch_device(gradient, left, right, indices):
        tile = min(256, triton.next_power_of_2(d * d))
        _accumulate[(batch, min(65535, triton.cdiv(d * d, tile)))](
            gradient.view(torch.float64),
            left.contiguous().view(torch.float64),
            right.resolve_conj().contiguous().view(torch.float64),
            indices,
            d,
            tile,
            num_warps=1 if tile <= 32 else 4,
        )


class TransferBatch:
    """Keep the encoded data on the device through all optimizer evaluations."""

    def __init__(self, paths, device):
        groups = {}
        for path in paths:
            groups.setdefault(len(path), []).append(path)
        self.device = device
        self.groups = [
            torch.as_tensor(np.stack(rows).T.copy(), device=device, dtype=torch.long)
            for rows in groups.values()
        ]

    def evaluate(self, weights, grad):
        """Sum log losses and analytic real gradients of complete channel paths."""
        w = torch.as_tensor(weights, device=self.device, dtype=torch.complex128).contiguous()
        d = w.shape[-1]
        g = torch.zeros_like(w) if grad is not None else None
        loss = torch.zeros((), device=self.device, dtype=torch.float64)
        for group in self.groups:
            x = torch.zeros((group.shape[1], d), device=self.device, dtype=w.dtype)
            x[:, 0] = 1
            tape = []
            for indices in group.unbind():
                if g is not None:
                    tape.append((x, indices))
                out = product(w, x, indices)
                mass = out.real.square().sum(-1) + out.imag.square().sum(-1)
                loss = loss - mass.log().sum()
                x = out * mass.rsqrt()[:, None]
            if g is not None:
                suffix = x.conj().resolve_conj()
                for left, indices in reversed(tape):
                    nxt = product(w, suffix, indices, reverse=True)
                    overlap = (left * nxt).sum(-1, keepdim=True)
                    right = (-2 * suffix / overlap).conj()
                    accumulate(g, left, right, indices)
                    suffix = nxt / torch.linalg.vector_norm(nxt, dim=-1, keepdim=True)
        if g is not None:
            grad += g.cpu().numpy()
        return float(loss.item())


def evolve(weights, indices, *, device):
    """Evolve a basis input through all its controlled unitaries."""
    w = torch.as_tensor(weights, device=device, dtype=torch.complex128).contiguous()
    x = torch.zeros((1, w.shape[-1]), dtype=w.dtype, device=device)
    x[:, 0] = 1
    for index in torch.as_tensor(indices, dtype=torch.long, device=device).split(1):
        x = product(w, x, index)
    return x[0].cpu().numpy()


def born(weights, ket, *, device):
    """Born probabilities over the Kraus outcome register."""
    w = torch.as_tensor(weights, device=device, dtype=torch.complex128).contiguous()
    x = torch.as_tensor(ket, device=device, dtype=w.dtype).expand(w.shape[0], -1)
    indices = torch.arange(len(w), dtype=torch.long, device=device)
    z = product(w, x, indices)
    return (z.real.square() + z.imag.square()).sum(-1).cpu().numpy()
