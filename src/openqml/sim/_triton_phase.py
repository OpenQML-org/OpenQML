"""CUDA products of controlled phases, with a tiled angle pullback."""

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from ..errors import ValidationError


@triton.jit
def _diagonal_run(
    data,
    phases,
    result,
    output,
    partial,
    SIZE: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    LAST: tl.constexpr,
    CONJ: tl.constexpr,
    TERMS: tl.constexpr,
    ANGLES: tl.constexpr,
    WRITE_STATE: tl.constexpr,
    WRITE_ANGLES: tl.constexpr,
    INVERSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(SIZE, BLOCK)
    batch, block = tile // tiles, tile % tiles
    row, remainder = batch * 0, batch
    if len(SHAPE):
        for axis in tl.static_range(len(SHAPE) - 1):
            row += (remainder % SHAPE[axis]) * STRIDES[axis]
            remainder //= SHAPE[axis]
        row += remainder * STRIDES[-1]
    index = block * BLOCK + tl.arange(0, BLOCK)
    active = index < SIZE
    source = 2 * (row + LAST * index)
    x = tl.load(data + source, active, 0)
    y = tl.load(data + source + 1, active, 0)
    if CONJ:
        y = -y
    destination = 2 * (batch * SIZE + index)
    if WRITE_ANGLES:
        zr = tl.load(result + destination, active, 0)
        zi = tl.load(result + destination + 1, active, 0)
        torque = zr * y - zi * x
    if WRITE_STATE:
        real = tl.full((BLOCK,), 1, data.dtype.element_ty)
        imag = tl.full((BLOCK,), 0, data.dtype.element_ty)
    for i in tl.static_range(0, len(TERMS), 6):
        ones, a, b = TERMS[i], TERMS[i + 1], TERMS[i + 2]
        angle, fixed_real, fixed_imag = TERMS[i + 3], TERMS[i + 4], TERMS[i + 5]
        selected = (index & ones) == ones
        negative = ((index & a) == 0) == ((index & b) == 0) if a else index < 0
        if WRITE_STATE:
            if angle >= 0:
                position = 2 * (batch * ANGLES + angle)
                cosine = tl.load(phases + position)
                sine = tl.load(phases + position + 1)
            else:
                cosine = tl.full((), fixed_real, data.dtype.element_ty)
                sine = tl.full((), fixed_imag, data.dtype.element_ty)
            c = tl.where(selected, cosine, 1).to(data.dtype.element_ty)
            s = tl.where(selected, tl.where(negative, -sine, sine), 0).to(data.dtype.element_ty)
            if INVERSE:
                s = -s
            real, imag = real * c - imag * s, real * s + imag * c
        if WRITE_ANGLES and angle >= 0:
            value = tl.sum(tl.where(selected, tl.where(negative, -torque, torque), 0), axis=0)
            slot = partial + (batch * ANGLES + angle) * tiles + block
            prev = tl.load(slot)
            tl.store(slot, prev + value)
    if WRITE_STATE:
        tl.store(output + destination, x * real - y * imag, active)
        tl.store(output + destination + 1, x * imag + y * real, active)


def launch_diagonal(
    data, angles, terms, *, result=None, state_grad=True, angle_grad=False, inverse=False
):
    """Apply one phase run or accumulate its adjoint and real-angle derivatives."""
    if not data.is_complex() or data.ndim < 1:
        raise ValueError("launch_diagonal requires an at-least-1D complex tensor.")
    if not isinstance(angles, torch.Tensor) or angles.ndim < 1:
        raise ValueError("launch_diagonal requires an at-least-1D angles tensor.")
    if angles.device != data.device:
        raise ValidationError("launch_diagonal requires angles tensor on the same device as data.")
    if angle_grad and (
        result is None
        or not isinstance(result, torch.Tensor)
        or not result.is_complex()
        or result.shape != data.shape
        or result.device != data.device
    ):
        raise ValueError(
            "launch_diagonal with angle_grad=True requires a complex result tensor "
            "matching data shape and device."
        )
    shape, size = tuple(data.shape[:-1]), data.shape[-1]
    orig_angles_shape = tuple(angles.shape)
    target_angles_shape = shape + (angles.shape[-1],)
    try:
        angles_b = torch.broadcast_to(angles, target_angles_shape)
    except RuntimeError as exc:
        raise ValueError(
            f"launch_diagonal angles shape {orig_angles_shape} "
            f"cannot broadcast to {target_angles_shape}."
        ) from exc
    block = 256
    parts = triton.cdiv(size, block)
    output = torch.empty_like(data, memory_format=torch.contiguous_format) if state_grad else data
    partial = data.real.new_zeros(target_angles_shape + (parts,)) if angle_grad else data.real
    if not data.numel():
        return (
            output,
            torch.zeros_like(angles, dtype=data.real.dtype, device=data.device)
            if angle_grad
            else None,
        )
    if not angles.is_floating_point():
        raise ValidationError("launch_diagonal requires a floating-point angles tensor.")
    num_angles = int(angles.shape[-1])
    for term in terms:
        angle_index = int(term[3])
        if angle_index < -1 or angle_index >= num_angles:
            raise ValueError(
                f"launch_diagonal term angle index {angle_index} out of range [-1, {num_angles})."
            )
    data = data.resolve_neg()
    angles_c = angles_b.to(dtype=data.real.dtype).contiguous()
    # Compute trigonometric factors once per angle row, independent of state width.
    phases = (
        torch.polar(torch.ones_like(angles_c), angles_c).contiguous() if state_grad else angles_c
    )
    input_ = torch.view_as_real(data.conj() if data.is_conj() else data)
    with torch.cuda.device(data.device) if data.is_cuda else nullcontext():
        _diagonal_run[(data.numel() // size * parts,)](
            input_,
            torch.view_as_real(phases) if state_grad else angles_c,
            input_
            if result is None
            else torch.view_as_real(result.resolve_conj().resolve_neg().contiguous()),
            torch.view_as_real(output) if state_grad else input_,
            partial,
            size,
            (shape[:0:-1] + (1,)) if shape else (),
            data.stride()[:-1][::-1],
            data.stride(-1),
            data.is_conj(),
            tuple(value for term in terms for value in term),
            angles_c.shape[-1],
            state_grad,
            angle_grad,
            inverse,
            block,
            num_warps=4,
        )
    if not angle_grad:
        return output, None
    grad_angles = partial.sum(dim=-1)
    if orig_angles_shape != target_angles_shape:
        extra_dims = len(target_angles_shape) - len(orig_angles_shape)
        if extra_dims > 0:
            grad_angles = grad_angles.sum(dim=tuple(range(extra_dims)))
        reduced_dims = tuple(
            i
            for i, (orig_d, cur_d) in enumerate(
                zip(orig_angles_shape, grad_angles.shape, strict=True)
            )
            if orig_d == 1 and cur_d != 1
        )
        if reduced_dims:
            grad_angles = grad_angles.sum(dim=reduced_dims, keepdim=True)
    return output, grad_angles
