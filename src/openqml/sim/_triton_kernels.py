"""OpenQML CUDA statevector kernels. Import only after selecting a supported device."""

from collections.abc import Sequence
from contextlib import nullcontext
from math import cos, prod, sin

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _apply_gate(
    state,
    gate,
    output,
    GROUPS: tl.constexpr,
    MASKS: tl.constexpr,
    OFFSETS: tl.constexpr,
    BLOCK: tl.constexpr,
    BATCH_SHAPE: tl.constexpr,
    STATE_STRIDES: tl.constexpr,
    MATRIX_STRIDES: tl.constexpr,
    STATE_LAST: tl.constexpr,
    GATE_ROW: tl.constexpr,
    GATE_COL: tl.constexpr,
    STATE_CONJ: tl.constexpr,
    GATE_CONJ: tl.constexpr,
):
    # A lane owns every amplitude of one local subspace. Insert zero bits at
    # target positions, then OR in the local basis bits in circuit wire order.
    tile = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(GROUPS, BLOCK)
    batch = tile // tiles
    group = (tile % tiles) * BLOCK + tl.arange(0, BLOCK)
    active = group < GROUPS
    base = group
    for bit in tl.static_range(len(MASKS)):
        low = MASKS[bit] - 1
        base = ((base & ~low) << 1) | (base & low)
    dimension: tl.constexpr = len(OFFSETS)
    start = batch * (GROUPS * dimension)
    input_start, gate_start = batch * 0, batch * 0
    remainder = batch
    if len(BATCH_SHAPE):
        for axis in tl.static_range(len(BATCH_SHAPE) - 1):
            digit = remainder % BATCH_SHAPE[axis]
            input_start += digit * STATE_STRIDES[axis]
            gate_start += digit * MATRIX_STRIDES[axis]
            remainder = remainder // BATCH_SHAPE[axis]
        input_start += remainder * STATE_STRIDES[-1]
        gate_start += remainder * MATRIX_STRIDES[-1]
    matrix = gate + 2 * gate_start
    # Read each input amplitude once and reuse it across local output rows.
    re = ()
    im = ()
    for col in tl.static_range(dimension):
        index = 2 * (input_start + (base | OFFSETS[col]) * STATE_LAST)
        re += (tl.load(state + index, active, 0.0),)
        value = tl.load(state + index + 1, active, 0.0)
        im += (-value if STATE_CONJ else value,)
    for row in tl.static_range(dimension):
        yr = tl.full((BLOCK,), 0, state.dtype.element_ty)
        yi = tl.full((BLOCK,), 0, state.dtype.element_ty)
        for col in tl.static_range(dimension):
            element = matrix + 2 * (row * GATE_ROW + col * GATE_COL)
            mr, mi = tl.load(element), tl.load(element + 1)
            if GATE_CONJ:
                mi = -mi
            yr += mr * re[col] - mi * im[col]
            yi += mr * im[col] + mi * re[col]
        index = 2 * (start + (base | OFFSETS[row]))
        tl.store(output + index, yr, active)
        tl.store(output + index + 1, yi, active)


def _validate_gate_inputs(state, matrix, qubits, width):
    if not state.is_complex() or not matrix.is_complex():
        raise ValueError("Triton gate kernel requires complex state and matrix tensors.")
    if state.device != matrix.device:
        raise ValueError(
            f"state device {state.device} does not match matrix device {matrix.device}."
        )
    if state.dtype != matrix.dtype:
        raise ValueError(f"state dtype {state.dtype} does not match matrix dtype {matrix.dtype}.")
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width < 1
        or state.ndim < 1
        or state.shape[-1] != (1 << width)
    ):
        raise ValueError(
            f"state last dimension {state.shape[-1] if state.ndim >= 1 else None} "
            f"does not match 2^{width}."
        )
    if (
        len(qubits) < 1
        or any(isinstance(q, bool) or not isinstance(q, int) or q < 0 or q >= width for q in qubits)
        or len(set(qubits)) != len(qubits)
    ):
        raise ValueError(f"Invalid target qubits {tuple(qubits)} for width {width}.")
    dim = 1 << len(qubits)
    if matrix.ndim < 2 or matrix.shape[-2:] != (dim, dim):
        raise ValueError(
            f"matrix must have trailing shape ({dim}, {dim}), got {tuple(matrix.shape)}."
        )


def _validate_cotangent_inputs(state, grad, wires, width):
    if not state.is_complex() or not grad.is_complex():
        raise ValueError("Triton gate cotangent kernel requires complex state and grad tensors.")
    if state.device != grad.device:
        raise ValueError(f"state device {state.device} does not match grad device {grad.device}.")
    if state.dtype != grad.dtype:
        raise ValueError(f"state dtype {state.dtype} does not match grad dtype {grad.dtype}.")
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width < 1
        or state.ndim < 1
        or grad.ndim < 1
    ):
        raise ValueError("state and grad must be at least 1-dimensional.")
    expected_dim = 1 << width
    if state.shape[-1] != expected_dim or grad.shape[-1] != expected_dim:
        raise ValueError(
            f"state/grad last dimensions ({state.shape[-1]}, {grad.shape[-1]}) must "
            f"equal 2^{width}={expected_dim}."
        )
    if (
        len(wires) < 1
        or any(isinstance(q, bool) or not isinstance(q, int) or q < 0 or q >= width for q in wires)
        or len(set(wires)) != len(wires)
    ):
        raise ValueError(f"Invalid target wires {tuple(wires)} for width {width}.")


def launch_gate(state, matrix, qubits, width):
    from contextlib import nullcontext

    _validate_gate_inputs(state, matrix, qubits, width)
    dimension = 1 << len(qubits)
    groups = state.shape[-1] // dimension
    masks = tuple(1 << (width - 1 - q) for q in qubits)
    offsets = tuple(
        sum(mask for j, mask in enumerate(reversed(masks)) if (local >> j) & 1)
        for local in range(dimension)
    )
    batch = torch.broadcast_shapes(state.shape[:-1], matrix.shape[:-2])
    state = state.expand(batch + (state.shape[-1],))
    output = torch.empty_like(state, memory_format=torch.contiguous_format)
    if state.numel() == 0:
        return output
    state = state.resolve_neg()
    matrix = matrix.resolve_neg().expand(state.shape[:-1] + (dimension, dimension))
    block = 64
    grid = (state.numel() // state.shape[-1] * triton.cdiv(groups, block),)
    # The interpreter accepts host tensors. Production dispatch supplies CUDA tensors.
    with torch.cuda.device(state.device) if state.is_cuda else nullcontext():
        _apply_gate[grid](
            torch.view_as_real(state.conj() if state.is_conj() else state),
            torch.view_as_real(matrix.conj() if matrix.is_conj() else matrix),
            torch.view_as_real(output),
            groups,
            tuple(sorted(masks)),
            offsets,
            block,
            (tuple(reversed(state.shape[1:-1])) + (1,)) if state.ndim > 1 else (),
            state.stride()[:-1][::-1],
            matrix.stride()[:-2][::-1],
            state.stride(-1),
            matrix.stride(-2),
            matrix.stride(-1),
            state.is_conj(),
            matrix.is_conj(),
            num_warps=2,
        )
    return output


@triton.jit
def _gate_cotangent(
    state,
    grad,
    partial,
    GROUPS: tl.constexpr,
    COUNT: tl.constexpr,
    PARTS: tl.constexpr,
    DIM: tl.constexpr,
    MASKS: tl.constexpr,
    WIRE_BITS: tl.constexpr,
    SHAPE: tl.constexpr,
    BROADCAST: tl.constexpr,
    XS: tl.constexpr,
    GS: tl.constexpr,
    X_LAST: tl.constexpr,
    G_LAST: tl.constexpr,
    X_CONJ: tl.constexpr,
    G_CONJ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    element = pid // PARTS
    row, col = (element // DIM) % DIM, element % DIM
    x_local, g_local = col * 0, row * 0
    for i in tl.static_range(len(WIRE_BITS)):
        x_local += ((col >> i) & 1) * WIRE_BITS[i]
        g_local += ((row >> i) & 1) * WIRE_BITS[i]
    out_batch = element // (DIM * DIM)
    x_base, g_base = x_local * X_LAST, g_local * G_LAST
    for i in tl.static_range(len(SHAPE)):
        if not BROADCAST[i]:
            x_base += (out_batch % SHAPE[i]) * XS[i]
            g_base += (out_batch % SHAPE[i]) * GS[i]
            out_batch = out_batch // SHAPE[i]
    re = tl.full((BLOCK,), 0, state.dtype.element_ty)
    im = tl.full((BLOCK,), 0, state.dtype.element_ty)
    for tile in range(tl.cdiv(COUNT, PARTS * BLOCK)):
        index = ((pid % PARTS) + tile * PARTS) * BLOCK + tl.arange(0, BLOCK)
        group = index % GROUPS
        for i in tl.static_range(len(MASKS)):
            low = MASKS[i] - 1
            group = ((group & ~low) << 1) | (group & low)
        a, b = x_base + group * X_LAST, g_base + group * G_LAST
        replica = index // GROUPS
        for i in tl.static_range(len(SHAPE)):
            if BROADCAST[i]:
                a += (replica % SHAPE[i]) * XS[i]
                b += (replica % SHAPE[i]) * GS[i]
                replica = replica // SHAPE[i]
        xr = tl.load(state + 2 * a, index < COUNT, 0.0)
        xi = tl.load(state + 2 * a + 1, index < COUNT, 0.0)
        gr = tl.load(grad + 2 * b, index < COUNT, 0.0)
        gi = tl.load(grad + 2 * b + 1, index < COUNT, 0.0)
        if X_CONJ:
            xi = -xi
        if G_CONJ:
            gi = -gi
        re += gr * xr + gi * xi
        im += gi * xr - gr * xi
    tl.store(partial + 2 * pid, tl.sum(re, axis=0))
    tl.store(partial + 2 * pid + 1, tl.sum(im, axis=0))


def launch_gate_cotangent(state, grad, wires, width, matrix_shape):
    """Reduce spectator amplitudes and broadcast parameter batches directly into dU."""
    from contextlib import nullcontext

    _validate_cotangent_inputs(state, grad, wires, width)
    dim = 1 << len(wires)
    batch = tuple(torch.broadcast_shapes(state.shape[:-1], grad.shape[:-1]))
    state = state.expand(batch + (state.shape[-1],))
    grad = grad.expand(batch + (grad.shape[-1],))
    target = (1,) * (len(batch) + 2 - len(matrix_shape)) + tuple(matrix_shape[:-2])
    if state.numel() == 0:
        return state.new_zeros(matrix_shape)
    broadcast = tuple(m == 1 and n != 1 for m, n in zip(target, batch, strict=True))
    groups = state.shape[-1] // dim
    count = groups * prod(n for n, shared in zip(batch, broadcast, strict=True) if shared)
    block = 128
    parts = min(32, triton.cdiv(count, block))
    from ..compute.kernel import get_compute_kernel

    get_compute_kernel()._workspace((state, grad), tuple(matrix_shape) + (parts,), buffers=2)
    partial = state.new_empty(tuple(matrix_shape) + (parts,))
    bits = tuple(1 << (width - 1 - q) for q in reversed(wires))
    state, grad = state.resolve_neg(), grad.resolve_neg()
    with torch.cuda.device(state.device) if state.is_cuda else nullcontext():
        _gate_cotangent[(partial.numel(),)](
            torch.view_as_real(state.conj() if state.is_conj() else state),
            torch.view_as_real(grad.conj() if grad.is_conj() else grad),
            torch.view_as_real(partial),
            groups,
            count,
            parts,
            dim,
            tuple(sorted(bits)),
            bits,
            batch[::-1],
            broadcast[::-1],
            state.stride()[:-1][::-1],
            grad.stride()[:-1][::-1],
            state.stride(-1),
            grad.stride(-1),
            state.is_conj(),
            grad.is_conj(),
            block,
            num_warps=4,
        )
    return partial.squeeze(-1) if parts == 1 else partial.sum(dim=-1)


@triton.jit
def _contract(
    left,
    right,
    output,
    count,
    BATCH: tl.constexpr,
    LS: tl.constexpr,
    RS: tl.constexpr,
    FREE_L: tl.constexpr,
    FREE_R: tl.constexpr,
    SUM_L: tl.constexpr,
    SUM_R: tl.constexpr,
    CONJ_L: tl.constexpr,
    CONJ_R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    bits = index
    a = tl.full((BLOCK,), 0, tl.int64)
    b = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(FREE_R)):
        b += (bits & 1) * FREE_R[axis]
        bits = bits >> 1
    for axis in tl.static_range(len(FREE_L)):
        a += (bits & 1) * FREE_L[axis]
        bits = bits >> 1
    for axis in tl.static_range(len(BATCH)):
        digit = bits % BATCH[axis]
        a += digit * LS[axis]
        b += digit * RS[axis]
        bits = bits // BATCH[axis]
    yr = tl.full((BLOCK,), 0, left.dtype.element_ty)
    yi = tl.full((BLOCK,), 0, left.dtype.element_ty)
    for k in tl.static_range(len(SUM_L)):
        lhs = left + 2 * (a + SUM_L[k])
        rhs = right + 2 * (b + SUM_R[k])
        ar, ai = tl.load(lhs, index < count, 0.0), tl.load(lhs + 1, index < count, 0.0)
        br, bi = tl.load(rhs, index < count, 0.0), tl.load(rhs + 1, index < count, 0.0)
        if CONJ_L:
            ai = -ai
        if CONJ_R:
            bi = -bi
        yr += ar * br - ai * bi
        yi += ar * bi + ai * br
    tl.store(output + 2 * index, yr, index < count)
    tl.store(output + 2 * index + 1, yi, index < count)


def launch_contraction(plan, left, right):
    from contextlib import nullcontext

    def strides(value, rank, axes):
        n = value.ndim - rank
        expanded = value.expand(batch + value.shape[n:])
        return tuple(reversed(expanded.stride()[: len(batch)])), tuple(
            value.stride(n + axis) for axis in axes
        )

    def offsets(stride):
        return tuple(
            sum(s for bit, s in enumerate(reversed(stride)) if (i >> bit) & 1)
            for i in range(plan.k)
        )

    batch = torch.broadcast_shapes(
        left.shape[: left.ndim - plan.left_rank], right.shape[: right.ndim - plan.right_rank]
    )
    left = left.resolve_neg()
    right = right.resolve_neg()
    ls, la = strides(left, plan.left_rank, plan.left_axes)
    rs, ra = strides(right, plan.right_rank, plan.right_axes)
    contracted = plan.k.bit_length() - 1
    free_l = plan.left_rank - contracted
    result = left.new_empty(batch + (2,) * plan.output_rank)
    count, block = result.numel(), 128
    if count:
        with torch.cuda.device(left.device) if left.is_cuda else nullcontext():
            _contract[(triton.cdiv(count, block),)](
                torch.view_as_real(left.conj() if left.is_conj() else left),
                torch.view_as_real(right.conj() if right.is_conj() else right),
                torch.view_as_real(result),
                count,
                tuple(reversed(batch)),
                ls,
                rs,
                tuple(reversed(la[:free_l])),
                tuple(reversed(ra[contracted:])),
                offsets(la[free_l:]),
                offsets(ra[:contracted]),
                left.is_conj(),
                right.is_conj(),
                block,
            )
    return result


@triton.jit
def _pauli_pair(
    state,
    weight,
    output,
    PAIRS: tl.constexpr,
    FLIP: tl.constexpr,
    SIGNS: tl.constexpr,
    PIVOT: tl.constexpr,
    PHASES: tl.constexpr,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    WS: tl.constexpr,
    LAST: tl.constexpr,
    WEIGHT_LAST: tl.constexpr,
    CONJ: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(PAIRS, BLOCK)
    row = pid // tiles
    tile = pid % tiles
    pair = tile * BLOCK + tl.arange(0, BLOCK)
    a = ((pair & -PIVOT) << 1) | (pair & (PIVOT - 1)) if FLIP else pair
    active = pair < PAIRS
    start, scale_offset = row * 0, row * 0
    batch = row
    for axis in tl.static_range(len(SHAPE)):
        digit = batch % SHAPE[axis]
        start += digit * XS[axis]
        if BACKWARD:
            scale_offset += digit * WS[axis]
        batch = batch // SHAPE[axis]
    ar = tl.load(state + 2 * (start + a * LAST), active, 0)
    ai = tl.load(state + 2 * (start + a * LAST) + 1, active, 0)
    if CONJ:
        ai = -ai
    if FLIP:
        b = a ^ FLIP
        br = tl.load(state + 2 * (start + b * LAST), active, 0)
        bi = tl.load(state + 2 * (start + b * LAST) + 1, active, 0)
        if CONJ:
            bi = -bi
    if BACKWARD:
        real = tl.full((BLOCK,), 0, state.dtype.element_ty)
        imag = tl.full((BLOCK,), 0, state.dtype.element_ty)
    elif FLIP:
        dot = ar * br + ai * bi
        cross = ar * bi - ai * br
    else:
        dot = ar * ar + ai * ai
    for word in tl.static_range(len(SIGNS)):
        bits = a & SIGNS[word]
        for n in tl.static_range(4):
            if SIGNS[word] >> (32 >> n):
                bits = bits ^ (bits >> (32 >> n))
        odd = (0x6996 >> (bits & 15)) & 1
        scale = 2.0 if BACKWARD or FLIP else 1.0
        factor = tl.where(odd != 0, -scale, scale)
        if PHASES[word] >= 2:
            factor = -factor
        if BACKWARD:
            scaled = factor * tl.load(weight + scale_offset + word * WEIGHT_LAST)
            if PHASES[word] & 1:
                imag += scaled
            else:
                real += scaled
        else:
            component = cross if FLIP and PHASES[word] & 1 else dot
            partial = (row * len(SIGNS) + word) * tiles + tile
            tl.store(output + partial, tl.sum(factor * component, axis=0))
    if BACKWARD:
        dst = output + 2 * row * (2 * PAIRS if FLIP else PAIRS)
        if FLIP:
            # The matrix elements on the pair are complex conjugates.
            tl.store(dst + 2 * a, real * br + imag * bi, active)
            tl.store(dst + 2 * a + 1, real * bi - imag * br, active)
            tl.store(dst + 2 * b, real * ar - imag * ai, active)
            tl.store(dst + 2 * b + 1, real * ai + imag * ar, active)
        else:
            tl.store(dst + 2 * a, real * ar, active)
            tl.store(dst + 2 * a + 1, real * ai, active)


def launch_pauli_group(state, words, weight=None):
    """Read the amplitudes once for Pauli words with the same bit flips."""
    from contextlib import nullcontext

    from ..compute.kernel import get_compute_kernel
    from ..ir.observables import _masks

    if not state.is_complex() or state.ndim < 1:
        raise ValueError("launch_pauli_group requires an at-least-1D complex tensor.")
    if not words:
        batch = tuple(state.shape[:-1])
        if weight is None:
            return state.real.new_zeros(batch + (0,))
        batch = torch.broadcast_shapes(batch, weight.shape[:-1])
        return torch.zeros(batch + (state.shape[-1],), dtype=state.dtype, device=state.device)
    if any(not isinstance(word, str) or (1 << len(word)) != state.shape[-1] for word in words):
        raise ValueError("Each Pauli word length must match the state qubit width.")
    masks = tuple(_masks(word[::-1]) for word in words)
    flip = masks[0][0]
    if any(m[0] != flip for m in masks):
        raise ValueError("All Pauli words in a group must share the same flip mask.")
    pairs, block = state.shape[-1] // (2 if flip else 1), 256
    tiles = triton.cdiv(pairs, block)
    batch = tuple(state.shape[:-1])
    if weight is None:
        shape = batch + (len(words), tiles)
        get_compute_kernel()._workspace((state,), shape, buffers=2)
        output = state.real.new_empty(shape)
        raw_output = output
    else:
        weight = weight.resolve_neg()
        batch = torch.broadcast_shapes(batch, weight.shape[:-1])
        state = state.expand(batch + (state.shape[-1],))
        weight = weight.expand(batch + (len(words),))
        get_compute_kernel()._workspace((state, weight), state.shape)
        output = torch.empty_like(state, memory_format=torch.contiguous_format)
        raw_output = torch.view_as_real(output)
    if state.numel():
        state = state.resolve_neg()
        data = torch.view_as_real(state.conj() if state.is_conj() else state)
        with torch.cuda.device(state.device) if state.is_cuda else nullcontext():
            _pauli_pair[(prod(batch) * tiles,)](
                data,
                data if weight is None else weight,
                raw_output,
                pairs,
                flip,
                tuple(sign for _, sign in masks),
                1 << (flip.bit_length() - 1) if flip else 0,
                tuple(word.count("Y") % 4 for word in words),
                batch[::-1],
                state.stride()[:-1][::-1],
                () if weight is None else weight.stride()[:-1][::-1],
                state.stride(-1),
                0 if weight is None else weight.stride(-1),
                state.is_conj(),
                weight is not None,
                block,
            )
    if weight is not None:
        return output
    return output.squeeze(-1) if tiles == 1 else output.sum(dim=-1)


# GPU Triton/CUDA kernels:
# 1. Fused 3-Qubit Unitary Kernel (_gate_3q_kernel + _gate_3q_dU_kernel)
# 2. Zero-Allocation Pauli Inner-Product Kernel (_pauli_inner_product_kernel)
# 3. In-Place Batched MCWF Pauli-Jump Kernel (_trajectory_pauli_jump_kernel)


@triton.jit
def _gate_3q_kernel(
    state_ptr,
    gate_ptr,
    out_ptr,
    groups,
    state_row_stride,
    gate_row_stride,
    p0,
    p1,
    p2,
    bit0,
    bit1,
    bit2,
    SHARED_GATE: tl.constexpr,
    TRANSPOSE_GATE: tl.constexpr,
    CONJ_GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    g = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = g < groups

    m0 = (tl.full((), 1, tl.int64) << p0) - 1
    base = ((g & ~m0) << 1) | (g & m0)
    m1 = (tl.full((), 1, tl.int64) << p1) - 1
    base = ((base & ~m1) << 1) | (base & m1)
    m2 = (tl.full((), 1, tl.int64) << p2) - 1
    base = ((base & ~m2) << 1) | (base & m2)

    s_base = batch * state_row_stride
    g_base = 0 if SHARED_GATE else batch * gate_row_stride
    g_ptr = gate_ptr + 2 * g_base

    o0 = tl.full((), 0, tl.int64)
    o1, o2, o3 = bit2, bit1, bit1 | bit2
    o4, o5, o6, o7 = bit0, bit0 | bit2, bit0 | bit1, bit0 | bit1 | bit2

    r0 = tl.load(state_ptr + 2 * (s_base + (base | o0)), active, 0.0)
    i0 = tl.load(state_ptr + 2 * (s_base + (base | o0)) + 1, active, 0.0)
    r1 = tl.load(state_ptr + 2 * (s_base + (base | o1)), active, 0.0)
    i1 = tl.load(state_ptr + 2 * (s_base + (base | o1)) + 1, active, 0.0)
    r2 = tl.load(state_ptr + 2 * (s_base + (base | o2)), active, 0.0)
    i2 = tl.load(state_ptr + 2 * (s_base + (base | o2)) + 1, active, 0.0)
    r3 = tl.load(state_ptr + 2 * (s_base + (base | o3)), active, 0.0)
    i3 = tl.load(state_ptr + 2 * (s_base + (base | o3)) + 1, active, 0.0)
    r4 = tl.load(state_ptr + 2 * (s_base + (base | o4)), active, 0.0)
    i4 = tl.load(state_ptr + 2 * (s_base + (base | o4)) + 1, active, 0.0)
    r5 = tl.load(state_ptr + 2 * (s_base + (base | o5)), active, 0.0)
    i5 = tl.load(state_ptr + 2 * (s_base + (base | o5)) + 1, active, 0.0)
    r6 = tl.load(state_ptr + 2 * (s_base + (base | o6)), active, 0.0)
    i6 = tl.load(state_ptr + 2 * (s_base + (base | o6)) + 1, active, 0.0)
    r7 = tl.load(state_ptr + 2 * (s_base + (base | o7)), active, 0.0)
    i7 = tl.load(state_ptr + 2 * (s_base + (base | o7)) + 1, active, 0.0)

    re_tup = (r0, r1, r2, r3, r4, r5, r6, r7)
    im_tup = (i0, i1, i2, i3, i4, i5, i6, i7)
    off_tup = (o0, o1, o2, o3, o4, o5, o6, o7)

    for row in tl.static_range(8):
        yr = tl.zeros((BLOCK,), dtype=state_ptr.dtype.element_ty)
        yi = tl.zeros((BLOCK,), dtype=state_ptr.dtype.element_ty)
        for col in tl.static_range(8):
            elem = (col * 8 + row) if TRANSPOSE_GATE else (row * 8 + col)
            mr = tl.load(g_ptr + 2 * elem)
            mi = tl.load(g_ptr + 2 * elem + 1)
            if CONJ_GATE:
                mi = -mi
            yr += mr * re_tup[col] - mi * im_tup[col]
            yi += mr * im_tup[col] + mi * re_tup[col]
        dst = 2 * (s_base + (base | off_tup[row]))
        tl.store(out_ptr + dst, yr, active)
        tl.store(out_ptr + dst + 1, yi, active)


@triton.jit
def _gate_3q_dU_kernel(
    state_ptr,
    grad_ptr,
    partial_ptr,
    rows,
    groups,
    parts,
    state_row_stride,
    grad_row_stride,
    p0,
    p1,
    p2,
    bit0,
    bit1,
    bit2,
    SHARED_GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    elem_id = tl.program_id(0).to(tl.int64)
    part_id = tl.program_id(1).to(tl.int64)

    out_row = elem_id // 64
    rc = elem_id % 64
    row, col = rc // 8, rc % 8

    x_off = ((col >> 2) & 1) * bit0 | ((col >> 1) & 1) * bit1 | (col & 1) * bit2
    g_off = ((row >> 2) & 1) * bit0 | ((row >> 1) & 1) * bit1 | (row & 1) * bit2

    m0 = (tl.full((), 1, tl.int64) << p0) - 1
    m1 = (tl.full((), 1, tl.int64) << p1) - 1
    m2 = (tl.full((), 1, tl.int64) << p2) - 1

    count = rows * groups if SHARED_GATE else groups
    acc_re = tl.zeros((BLOCK,), dtype=state_ptr.dtype.element_ty)
    acc_im = tl.zeros((BLOCK,), dtype=state_ptr.dtype.element_ty)

    stride = parts * BLOCK
    for it in range(tl.cdiv(count, stride)):
        idx = (part_id + it * parts) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = idx < count
        b = (idx // groups) if SHARED_GATE else tl.full((BLOCK,), out_row, tl.int64)
        g = (idx % groups) if SHARED_GATE else idx

        base = ((g & ~m0) << 1) | (g & m0)
        base = ((base & ~m1) << 1) | (base & m1)
        base = ((base & ~m2) << 1) | (base & m2)

        x_idx = 2 * (b * state_row_stride + (base | x_off))
        g_idx = 2 * (b * grad_row_stride + (base | g_off))
        xr = tl.load(state_ptr + x_idx, active, 0.0)
        xi = tl.load(state_ptr + x_idx + 1, active, 0.0)
        gr = tl.load(grad_ptr + g_idx, active, 0.0)
        gi = tl.load(grad_ptr + g_idx + 1, active, 0.0)

        acc_re += gr * xr + gi * xi
        acc_im += gi * xr - gr * xi

    out_idx = 2 * (elem_id * parts + part_id)
    tl.store(partial_ptr + out_idx, tl.sum(acc_re, axis=0))
    tl.store(partial_ptr + out_idx + 1, tl.sum(acc_im, axis=0))


def _wire_bits_3q(wires, width):
    q0, q1, q2 = wires
    b0, b1, b2 = width - 1 - q0, width - 1 - q1, width - 1 - q2
    p0, p1, p2 = sorted((b0, b1, b2))
    return p0, p1, p2, 1 << b0, 1 << b1, 1 << b2


def launch_gate_3q(state, matrix, wires, width, *, adjoint=False):
    """Apply an 8x8 shared or batched gate on arbitrary 3-qubit wires."""
    from contextlib import nullcontext

    if len(wires) != 3 or width < 3:
        raise ValueError(
            f"launch_gate_3q requires 3 wires and width >= 3, got wires={tuple(wires)}"
            f", width={width}."
        )
    _validate_gate_inputs(state, matrix, wires, width)
    batch_shape = torch.broadcast_shapes(state.shape[:-1], matrix.shape[:-2])
    dim = state.shape[-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    shared = matrix.ndim == 2
    s2d = (
        state.expand(batch_shape + (dim,))
        .reshape(rows, dim)
        .resolve_conj()
        .resolve_neg()
        .contiguous()
    )
    g_in = matrix if shared else matrix.expand(batch_shape + (8, 8)).reshape(rows, 8, 8)
    g_in = g_in.resolve_conj().resolve_neg().contiguous()
    out = torch.empty_like(s2d)
    if s2d.numel() == 0:
        return out.reshape(batch_shape + (dim,))
    groups = dim >> 3
    p0, p1, p2, bit0, bit1, bit2 = _wire_bits_3q(wires, width)
    block = 64
    with torch.cuda.device(s2d.device) if s2d.is_cuda else nullcontext():
        _gate_3q_kernel[(rows, triton.cdiv(groups, block))](
            torch.view_as_real(s2d),
            torch.view_as_real(g_in),
            torch.view_as_real(out),
            groups,
            s2d.stride(0),
            0 if shared else g_in.stride(0),
            p0,
            p1,
            p2,
            bit0,
            bit1,
            bit2,
            SHARED_GATE=shared,
            TRANSPOSE_GATE=adjoint,
            CONJ_GATE=adjoint,
            BLOCK=block,
            num_warps=2,
        )
    return out.reshape(batch_shape + (dim,))


def launch_gate_3q_dU(state, grad, wires, width, matrix_shape):
    """Accumulate dU = sum_{groups} grad_local @ conj(state_local)^T."""
    from contextlib import nullcontext

    if len(wires) != 3 or width < 3:
        raise ValueError(
            f"launch_gate_3q_dU requires 3 wires and width >= 3, got wires="
            f"{tuple(wires)}, width={width}."
        )
    _validate_cotangent_inputs(state, grad, wires, width)
    dim = state.shape[-1]
    batch_shape = tuple(torch.broadcast_shapes(state.shape[:-1], grad.shape[:-1]))
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    shared = len(matrix_shape) == 2
    if rows == 0 or dim == 0:
        return state.new_zeros(matrix_shape)
    s2d = (
        state.expand(batch_shape + (dim,))
        .reshape(rows, dim)
        .resolve_conj()
        .resolve_neg()
        .contiguous()
    )
    g2d = (
        grad.expand(batch_shape + (dim,))
        .reshape(rows, dim)
        .resolve_conj()
        .resolve_neg()
        .contiguous()
    )
    groups = dim >> 3
    out_rows = 1 if shared else rows
    count = rows * groups if shared else groups
    block = 128
    parts = min(32, triton.cdiv(count, block))
    partial = s2d.new_empty((out_rows, 8, 8, parts))
    p0, p1, p2, bit0, bit1, bit2 = _wire_bits_3q(wires, width)
    with torch.cuda.device(s2d.device) if s2d.is_cuda else nullcontext():
        _gate_3q_dU_kernel[(out_rows * 64, parts)](
            torch.view_as_real(s2d),
            torch.view_as_real(g2d),
            torch.view_as_real(partial),
            rows,
            groups,
            parts,
            s2d.stride(0),
            g2d.stride(0),
            p0,
            p1,
            p2,
            bit0,
            bit1,
            bit2,
            SHARED_GATE=shared,
            BLOCK=block,
            num_warps=4,
        )
    dU = partial.squeeze(-1) if parts == 1 else partial.sum(dim=-1)
    return dU.squeeze(0) if shared else dU.reshape(batch_shape + (8, 8)).sum_to_size(matrix_shape)


@triton.jit
def _pauli_inner_product_kernel(
    bra_ptr,
    ket_ptr,
    flips_ptr,
    signs_ptr,
    y_mod4_ptr,
    partial_re_ptr,
    partial_im_ptr,
    num_paulis,
    dim,
    parts,
    bra_row_stride,
    ket_row_stride,
    BLOCK: tl.constexpr,
):
    bm = tl.program_id(0).to(tl.int64)
    part_id = tl.program_id(1).to(tl.int64)

    row = bm // num_paulis
    m = bm % num_paulis

    flip = tl.load(flips_ptr + m).to(tl.int64)
    sign = tl.load(signs_ptr + m).to(tl.int64)
    y_mod4 = tl.load(y_mod4_ptr + m).to(tl.int32) & 3

    bra_base = row * bra_row_stride
    ket_base = row * ket_row_stride

    acc_re = tl.zeros((BLOCK,), dtype=bra_ptr.dtype.element_ty)
    acc_im = tl.zeros((BLOCK,), dtype=bra_ptr.dtype.element_ty)

    stride = parts * BLOCK
    for it in range(tl.cdiv(dim, stride)):
        k = (part_id + it * parts) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = k < dim
        j = k ^ flip

        kr = tl.load(ket_ptr + 2 * (ket_base + k), active, 0.0)
        ki = tl.load(ket_ptr + 2 * (ket_base + k) + 1, active, 0.0)
        br = tl.load(bra_ptr + 2 * (bra_base + j), active, 0.0)
        bi = tl.load(bra_ptr + 2 * (bra_base + j) + 1, active, 0.0)

        bits = k & sign
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = (0x6996 >> (bits & 15)) & 1
        sgn = tl.where(odd != 0, -1.0, 1.0).to(bra_ptr.dtype.element_ty)

        acc_re += sgn * (br * kr + bi * ki)
        acc_im += sgn * (br * ki - bi * kr)

    sum_re = tl.sum(acc_re, axis=0)
    sum_im = tl.sum(acc_im, axis=0)

    out_re = tl.where(
        y_mod4 == 0,
        sum_re,
        tl.where(y_mod4 == 1, -sum_im, tl.where(y_mod4 == 2, -sum_re, sum_im)),
    )
    out_im = tl.where(
        y_mod4 == 0,
        sum_im,
        tl.where(y_mod4 == 1, sum_re, tl.where(y_mod4 == 2, -sum_im, -sum_re)),
    )

    out_idx = bm * parts + part_id
    tl.store(partial_re_ptr + out_idx, out_re)
    tl.store(partial_im_ptr + out_idx, out_im)


def launch_pauli_inner_product(bra, ket, flips, signs, y_mod4):
    """Return (Re(<bra|P_m|ket>), Im(<bra|P_m|ket>)) of shape (*batch, M)."""
    from contextlib import nullcontext

    if not bra.is_complex() or not ket.is_complex():
        raise ValueError("launch_pauli_inner_product requires complex bra and ket tensors.")
    if bra.device != ket.device:
        raise ValueError(f"bra device {bra.device} does not match ket device {ket.device}.")
    if bra.dtype != ket.dtype:
        raise ValueError(f"bra dtype {bra.dtype} does not match ket dtype {ket.dtype}.")
    if bra.ndim < 1 or ket.ndim < 1 or bra.shape[-1] != ket.shape[-1]:
        raise ValueError(
            f"bra and ket must have matching last dimension, got {tuple(bra.shape)} "
            f"vs {tuple(ket.shape)}."
        )
    flips = torch.as_tensor(flips, device=ket.device, dtype=torch.int64).reshape(-1).contiguous()
    signs = torch.as_tensor(signs, device=ket.device, dtype=torch.int64).reshape(-1).contiguous()
    y_mod4 = torch.as_tensor(y_mod4, device=ket.device, dtype=torch.int32).reshape(-1).contiguous()
    if flips.numel() != signs.numel() or flips.numel() != y_mod4.numel():
        raise ValueError(
            f"flips, signs, and y_mod4 must have equal length, got ({flips.numel()}, "
            f"{signs.numel()}, {y_mod4.numel()})."
        )
    batch_shape = torch.broadcast_shapes(bra.shape[:-1], ket.shape[:-1])
    dim = ket.shape[-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    num_paulis = int(flips.numel())
    if num_paulis and dim > 0 and bool(((flips < 0) | (flips >= dim)).any()):
        raise ValueError(f"flips must lie in [0, {dim}).")
    if rows == 0 or num_paulis == 0 or dim == 0:
        z = bra.real.new_zeros(batch_shape + (num_paulis,))
        return z, z.clone()

    b2d = (
        bra.expand(batch_shape + (dim,))
        .reshape(rows, dim)
        .resolve_conj()
        .resolve_neg()
        .contiguous()
    )
    k2d = (
        ket.expand(batch_shape + (dim,))
        .reshape(rows, dim)
        .resolve_conj()
        .resolve_neg()
        .contiguous()
    )

    block = 256
    parts = min(64, triton.cdiv(dim, block))
    pre = b2d.real.new_empty((rows, num_paulis, parts))
    pim = b2d.real.new_empty((rows, num_paulis, parts))
    with torch.cuda.device(k2d.device) if k2d.is_cuda else nullcontext():
        _pauli_inner_product_kernel[(rows * num_paulis, parts)](
            torch.view_as_real(b2d),
            torch.view_as_real(k2d),
            flips,
            signs,
            y_mod4,
            pre,
            pim,
            num_paulis,
            dim,
            parts,
            b2d.stride(0),
            k2d.stride(0),
            BLOCK=block,
            num_warps=4,
        )
    re = (pre.squeeze(-1) if parts == 1 else pre.sum(dim=-1)).reshape(batch_shape + (num_paulis,))
    im = (pim.squeeze(-1) if parts == 1 else pim.sum(dim=-1)).reshape(batch_shape + (num_paulis,))
    return re, im


@triton.jit
def _trajectory_pauli_jump_kernel(
    state_ptr,
    pauli_codes_ptr,
    n_qubits,
    half_dim,
    row_stride,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)

    code = tl.load(pauli_codes_ptr + batch).to(tl.int64)
    flip = tl.full((), 0, tl.int64)
    sign = tl.full((), 0, tl.int64)
    pivot = tl.full((), 0, tl.int64)
    y_count = tl.full((), 0, tl.int32)
    one = tl.full((), 1, tl.int64)

    for q in range(n_qubits):
        op = (code >> (2 * q)) & 3
        bit_mask = one << q
        is_flip = (op == 1) | (op == 2)
        is_sign = (op == 2) | (op == 3)
        flip = tl.where(is_flip, flip | bit_mask, flip)
        sign = tl.where(is_sign, sign | bit_mask, sign)
        pivot = tl.where(is_flip, bit_mask, pivot)
        y_count = y_count + tl.where(op == 2, 1, 0)

    y_mod4 = y_count & 3
    pair = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = pair < half_dim
    base = batch * row_stride

    if flip != 0:
        a = ((pair & -pivot) << 1) | (pair & (pivot - 1))
        b = a ^ flip

        ar = tl.load(state_ptr + 2 * (base + a), active, 0.0)
        ai = tl.load(state_ptr + 2 * (base + a) + 1, active, 0.0)
        br = tl.load(state_ptr + 2 * (base + b), active, 0.0)
        bi = tl.load(state_ptr + 2 * (base + b) + 1, active, 0.0)

        bits_b = b & sign
        bits_b = bits_b ^ (bits_b >> 32)
        bits_b = bits_b ^ (bits_b >> 16)
        bits_b = bits_b ^ (bits_b >> 8)
        bits_b = bits_b ^ (bits_b >> 4)
        sgn_b = tl.where(((0x6996 >> (bits_b & 15)) & 1) != 0, -1.0, 1.0).to(
            state_ptr.dtype.element_ty
        )

        bits_a = a & sign
        bits_a = bits_a ^ (bits_a >> 32)
        bits_a = bits_a ^ (bits_a >> 16)
        bits_a = bits_a ^ (bits_a >> 8)
        bits_a = bits_a ^ (bits_a >> 4)
        sgn_a = tl.where(((0x6996 >> (bits_a & 15)) & 1) != 0, -1.0, 1.0).to(
            state_ptr.dtype.element_ty
        )

        na_r = sgn_b * tl.where(
            y_mod4 == 0, br, tl.where(y_mod4 == 1, -bi, tl.where(y_mod4 == 2, -br, bi))
        )
        na_i = sgn_b * tl.where(
            y_mod4 == 0, bi, tl.where(y_mod4 == 1, br, tl.where(y_mod4 == 2, -bi, -br))
        )
        nb_r = sgn_a * tl.where(
            y_mod4 == 0, ar, tl.where(y_mod4 == 1, -ai, tl.where(y_mod4 == 2, -ar, ai))
        )
        nb_i = sgn_a * tl.where(
            y_mod4 == 0, ai, tl.where(y_mod4 == 1, ar, tl.where(y_mod4 == 2, -ai, -ar))
        )

        tl.store(state_ptr + 2 * (base + a), na_r, active)
        tl.store(state_ptr + 2 * (base + a) + 1, na_i, active)
        tl.store(state_ptr + 2 * (base + b), nb_r, active)
        tl.store(state_ptr + 2 * (base + b) + 1, nb_i, active)
    else:
        a = pair
        b = pair + half_dim

        ar = tl.load(state_ptr + 2 * (base + a), active, 0.0)
        ai = tl.load(state_ptr + 2 * (base + a) + 1, active, 0.0)
        br = tl.load(state_ptr + 2 * (base + b), active, 0.0)
        bi = tl.load(state_ptr + 2 * (base + b) + 1, active, 0.0)

        bits_a = a & sign
        bits_a = bits_a ^ (bits_a >> 32)
        bits_a = bits_a ^ (bits_a >> 16)
        bits_a = bits_a ^ (bits_a >> 8)
        bits_a = bits_a ^ (bits_a >> 4)
        sgn_a = tl.where(((0x6996 >> (bits_a & 15)) & 1) != 0, -1.0, 1.0).to(
            state_ptr.dtype.element_ty
        )

        bits_b = b & sign
        bits_b = bits_b ^ (bits_b >> 32)
        bits_b = bits_b ^ (bits_b >> 16)
        bits_b = bits_b ^ (bits_b >> 8)
        bits_b = bits_b ^ (bits_b >> 4)
        sgn_b = tl.where(((0x6996 >> (bits_b & 15)) & 1) != 0, -1.0, 1.0).to(
            state_ptr.dtype.element_ty
        )

        tl.store(state_ptr + 2 * (base + a), sgn_a * ar, active)
        tl.store(state_ptr + 2 * (base + a) + 1, sgn_a * ai, active)
        tl.store(state_ptr + 2 * (base + b), sgn_b * br, active)
        tl.store(state_ptr + 2 * (base + b) + 1, sgn_b * bi, active)


def launch_trajectory_pauli_jump_(states, pauli_codes, n_qubits):
    """Apply per-trajectory 2-bit-encoded Pauli jumps in-place on contiguous (B, 2^n)."""
    from contextlib import nullcontext

    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 0 or n_qubits > 32:
        raise ValueError("2-bit int64 Pauli encoding supports 0 <= n_qubits <= 32.")
    if not states.is_complex():
        raise ValueError("In-place trajectory jump requires a complex tensor.")
    if states.ndim != 2:
        raise ValueError(f"states must have shape (B, 2^n), got {tuple(states.shape)}.")
    rows, dim = states.shape
    expected_dim = 1 << n_qubits
    if dim != expected_dim:
        raise ValueError(f"states width {dim} does not match 2^{n_qubits}={expected_dim}.")
    if not states.is_contiguous() or states.is_conj() or states.is_neg():
        raise ValueError("In-place trajectory jump requires a contiguous, resolved complex tensor.")
    codes = torch.as_tensor(pauli_codes, device=states.device, dtype=torch.int64).contiguous()
    if codes.ndim != 1 or codes.shape[0] != rows:
        raise ValueError(f"pauli_codes must have shape ({rows},), got {tuple(codes.shape)}.")
    if n_qubits == 0 or states.numel() == 0:
        return states
    half_dim = dim >> 1
    block = 256
    with torch.cuda.device(states.device) if states.is_cuda else nullcontext():
        _trajectory_pauli_jump_kernel[(rows, triton.cdiv(half_dim, block))](
            torch.view_as_real(states),
            codes,
            n_qubits,
            half_dim,
            states.stride(0),
            BLOCK=block,
            num_warps=4,
        )
    return states


# GPU Triton/CUDA kernels:
# 1. In-Place Fused Diagonal-Phase Kernel (_apply_diagonal_phases_kernel)
# 2. In-Place Batched 1-Qubit Density-Matrix Kraus Kernel (_density_kraus_1q_kernel)


@triton.jit
def _apply_diagonal_phases_kernel(
    state_ptr,
    diag_re_ptr,
    diag_im_ptr,
    dim,
    state_row_stride,
    diag_row_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = idx < dim

    s_idx = 2 * (row * state_row_stride + idx)
    d_idx = row * diag_row_stride + idx

    sr = tl.load(state_ptr + s_idx, active, 0.0)
    si = tl.load(state_ptr + s_idx + 1, active, 0.0)
    dr = tl.load(diag_re_ptr + d_idx, active, 1.0)
    di = tl.load(diag_im_ptr + d_idx, active, 0.0)

    out_r = sr * dr - si * di
    out_i = sr * di + si * dr

    tl.store(state_ptr + s_idx, out_r, active)
    tl.store(state_ptr + s_idx + 1, out_i, active)


def launch_diagonal_phases_(state, diag_phases):
    """Apply precomputed diagonal phases in-place on contiguous (*batch, 2^n) state."""
    from contextlib import nullcontext

    if not state.is_complex() or state.ndim < 1:
        raise ValueError("In-place diagonal phase kernel requires an at-least-1D complex tensor.")
    if state.numel() == 0:
        return state
    if not state.is_contiguous() or state.is_conj() or state.is_neg():
        raise ValueError(
            "In-place diagonal phase kernel requires a contiguous, resolved complex tensor."
        )

    dim = state.shape[-1]
    batch_shape = state.shape[:-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    s2d = state.view(rows, dim)

    if isinstance(diag_phases, tuple) and len(diag_phases) == 2:
        diag_re, diag_im = diag_phases
        diag_re = torch.as_tensor(diag_re, device=state.device, dtype=state.real.dtype)
        diag_im = torch.as_tensor(diag_im, device=state.device, dtype=state.real.dtype)
    else:
        d = torch.as_tensor(diag_phases, device=state.device, dtype=state.dtype)
        d = d.resolve_conj().resolve_neg()
        diag_re = d.real
        diag_im = d.imag

    if diag_re.shape != diag_im.shape:
        raise ValueError("diag_re and diag_im must have identical shapes.")

    if diag_re.ndim == 0 or diag_re.shape[-1] not in (1, dim):
        raise ValueError(f"diag_phases last dimension must be {dim} or 1, got {diag_re.shape}.")

    if diag_re.shape[-1] == 1:
        diag_re = diag_re.expand(*diag_re.shape[:-1], dim)
        diag_im = diag_im.expand(*diag_im.shape[:-1], dim)

    diag_batch_numel = int(torch.Size(diag_re.shape[:-1]).numel()) if diag_re.ndim > 1 else 1
    if diag_batch_numel == 1:
        d_re = diag_re.reshape(dim).contiguous()
        d_im = diag_im.reshape(dim).contiguous()
        diag_row_stride = 0
    else:
        d_re = diag_re.expand(batch_shape + (dim,)).reshape(rows, dim).contiguous()
        d_im = diag_im.expand(batch_shape + (dim,)).reshape(rows, dim).contiguous()
        diag_row_stride = d_re.stride(0)

    block = 256
    with torch.cuda.device(state.device) if state.is_cuda else nullcontext():
        _apply_diagonal_phases_kernel[(rows, triton.cdiv(dim, block))](
            torch.view_as_real(s2d),
            d_re,
            d_im,
            dim,
            s2d.stride(0),
            diag_row_stride,
            BLOCK=block,
            num_warps=4,
        )
    return state


@triton.jit
def _density_kraus_1q_kernel(
    rho_ptr,
    kraus_ptr,
    half_dim,
    batch_stride,
    row_stride,
    bit_pos,
    bit_mask,
    NUM_KRAUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)

    total_pairs = half_dim * half_dim
    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = idx < total_pairs

    gi = idx // half_dim
    gj = idx % half_dim

    low_mask = (tl.full((), 1, tl.int64) << bit_pos) - 1
    i0 = ((gi & ~low_mask) << 1) | (gi & low_mask)
    i1 = i0 | bit_mask
    j0 = ((gj & ~low_mask) << 1) | (gj & low_mask)
    j1 = j0 | bit_mask

    b_base = batch * batch_stride
    p00 = 2 * (b_base + i0 * row_stride + j0)
    p01 = 2 * (b_base + i0 * row_stride + j1)
    p10 = 2 * (b_base + i1 * row_stride + j0)
    p11 = 2 * (b_base + i1 * row_stride + j1)

    r00 = tl.load(rho_ptr + p00, active, 0.0)
    i00 = tl.load(rho_ptr + p00 + 1, active, 0.0)
    r01 = tl.load(rho_ptr + p01, active, 0.0)
    i01 = tl.load(rho_ptr + p01 + 1, active, 0.0)
    r10 = tl.load(rho_ptr + p10, active, 0.0)
    i10 = tl.load(rho_ptr + p10 + 1, active, 0.0)
    r11 = tl.load(rho_ptr + p11, active, 0.0)
    i11 = tl.load(rho_ptr + p11 + 1, active, 0.0)

    acc_r00 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    acc_i00 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    acc_r01 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    acc_i01 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    acc_r10 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    acc_i10 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    acc_r11 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    acc_i11 = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)

    for k in tl.static_range(NUM_KRAUS):
        k_base = k * 8
        e00r = tl.load(kraus_ptr + k_base + 0)
        e00i = tl.load(kraus_ptr + k_base + 1)
        e01r = tl.load(kraus_ptr + k_base + 2)
        e01i = tl.load(kraus_ptr + k_base + 3)
        e10r = tl.load(kraus_ptr + k_base + 4)
        e10i = tl.load(kraus_ptr + k_base + 5)
        e11r = tl.load(kraus_ptr + k_base + 6)
        e11i = tl.load(kraus_ptr + k_base + 7)

        t00r = (e00r * r00 - e00i * i00) + (e01r * r10 - e01i * i10)
        t00i = (e00r * i00 + e00i * r00) + (e01r * i10 + e01i * r10)
        t01r = (e00r * r01 - e00i * i01) + (e01r * r11 - e01i * i11)
        t01i = (e00r * i01 + e00i * r01) + (e01r * i11 + e01i * r11)
        t10r = (e10r * r00 - e10i * i00) + (e11r * r10 - e11i * i10)
        t10i = (e10r * i00 + e10i * r00) + (e11r * i10 + e11i * r10)
        t11r = (e10r * r01 - e10i * i01) + (e11r * r11 - e11i * i11)
        t11i = (e10r * i01 + e10i * r01) + (e11r * i11 + e11i * r11)

        acc_r00 += (t00r * e00r + t00i * e00i) + (t01r * e01r + t01i * e01i)
        acc_i00 += (t00i * e00r - t00r * e00i) + (t01i * e01r - t01r * e01i)

        acc_r01 += (t00r * e10r + t00i * e10i) + (t01r * e11r + t01i * e11i)
        acc_i01 += (t00i * e10r - t00r * e10i) + (t01i * e11r - t01r * e11i)

        acc_r10 += (t10r * e00r + t10i * e00i) + (t11r * e01r + t11i * e01i)
        acc_i10 += (t10i * e00r - t10r * e00i) + (t11i * e01r - t11r * e01i)

        acc_r11 += (t10r * e10r + t10i * e10i) + (t11r * e11r + t11i * e11i)
        acc_i11 += (t10i * e10r - t10r * e10i) + (t11i * e11r - t11r * e11i)

    tl.store(rho_ptr + p00, acc_r00, active)
    tl.store(rho_ptr + p00 + 1, acc_i00, active)
    tl.store(rho_ptr + p01, acc_r01, active)
    tl.store(rho_ptr + p01 + 1, acc_i01, active)
    tl.store(rho_ptr + p10, acc_r10, active)
    tl.store(rho_ptr + p10 + 1, acc_i10, active)
    tl.store(rho_ptr + p11, acc_r11, active)
    tl.store(rho_ptr + p11 + 1, acc_i11, active)


def launch_density_kraus_1q_(rho, kraus_ops, qubit, n_qubits):
    """Apply a 1-qubit Kraus channel (K <= 4) in-place on batched density matrices (B, 2^n, 2^n)."""
    from contextlib import nullcontext

    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be >= 1 for 1-qubit Kraus channel.")
    if isinstance(qubit, bool) or not isinstance(qubit, int) or not (0 <= qubit < n_qubits):
        raise ValueError(f"qubit {qubit} out of range [0, {n_qubits}).")
    if not rho.is_complex():
        raise ValueError("In-place density Kraus kernel requires a complex tensor.")
    if rho.ndim != 3:
        raise ValueError(f"rho must have shape (B, 2^n, 2^n), got {tuple(rho.shape)}.")
    dim = 1 << n_qubits
    if rho.shape[1] != dim or rho.shape[2] != dim:
        raise ValueError(
            f"rho spatial shape {tuple(rho.shape[1:])} does not match 2^{n_qubits}={dim}."
        )
    if not rho.is_contiguous() or rho.is_conj() or rho.is_neg():
        raise ValueError(
            "In-place density Kraus kernel requires a contiguous, resolved complex tensor."
        )

    if isinstance(kraus_ops, (list, tuple)):
        if len(kraus_ops) == 0:
            raise ValueError("kraus_ops must be non-empty.")
        k_tensor = torch.stack(
            [torch.as_tensor(op, device=rho.device, dtype=rho.dtype) for op in kraus_ops],
            dim=0,
        )
    else:
        k_tensor = torch.as_tensor(kraus_ops, device=rho.device, dtype=rho.dtype)

    if k_tensor.ndim != 3 or k_tensor.shape[1:] != (2, 2):
        raise ValueError(f"kraus_ops must have shape (K, 2, 2), got {tuple(k_tensor.shape)}.")
    num_kraus = int(k_tensor.shape[0])
    if not (1 <= num_kraus <= 4):
        raise ValueError(f"Triton 1Q Kraus kernel supports 1 <= K <= 4, got K={num_kraus}.")

    if rho.numel() == 0:
        return rho

    k_tensor = k_tensor.resolve_conj().resolve_neg().contiguous()
    batches = rho.shape[0]
    half_dim = dim >> 1
    total_pairs = half_dim * half_dim
    bit_pos = n_qubits - 1 - qubit
    bit_mask = 1 << bit_pos
    block = 128

    with torch.cuda.device(rho.device) if rho.is_cuda else nullcontext():
        _density_kraus_1q_kernel[(batches, triton.cdiv(total_pairs, block))](
            torch.view_as_real(rho),
            torch.view_as_real(k_tensor),
            half_dim,
            rho.stride(0),
            rho.stride(1),
            bit_pos,
            bit_mask,
            NUM_KRAUS=num_kraus,
            BLOCK=block,
            num_warps=4,
        )
    return rho


# GPU Triton/CUDA kernel:
# Single-Launch Zero-Intermediate-Allocation Batched Z-Expectation Kernel


@triton.jit
def _batched_expectation_z_kernel(
    state_ptr,
    masks_ptr,
    out_ptr,
    dim,
    state_row_stride,
    out_row_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)

    z_mask = tl.load(masks_ptr + m).to(tl.int64)
    s_base = row * state_row_stride
    acc = tl.zeros((BLOCK,), dtype=state_ptr.dtype.element_ty)

    for tile in range(tl.cdiv(dim, BLOCK)):
        idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = idx < dim
        sr = tl.load(state_ptr + 2 * (s_base + idx), active, 0.0)
        si = tl.load(state_ptr + 2 * (s_base + idx) + 1, active, 0.0)
        prob = sr * sr + si * si

        bits = idx & z_mask
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = (0x6996 >> (bits & 15)) & 1
        sgn = tl.where(odd != 0, -1.0, 1.0).to(state_ptr.dtype.element_ty)
        acc += sgn * prob

    tl.store(out_ptr + row * out_row_stride + m, tl.sum(acc, axis=0))


def launch_batched_expectation_z(state, z_masks):
    """Compute <psi_b|Z_m|psi_b> for batched states (*batch, 2^n) and M Z-masks in one launch."""
    from contextlib import nullcontext

    if not state.is_complex() or state.ndim < 1:
        raise ValueError("launch_batched_expectation_z requires an at-least-1D complex tensor.")
    dim = state.shape[-1]
    batch_shape = state.shape[:-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    masks_t = (
        torch.as_tensor(z_masks, device=state.device, dtype=torch.int64).reshape(-1).contiguous()
    )
    num_masks = int(masks_t.numel())
    if rows == 0 or num_masks == 0 or dim == 0:
        return state.real.new_zeros(batch_shape + (num_masks,))

    s2d = state.reshape(rows, dim).resolve_conj().resolve_neg().contiguous()
    out = s2d.real.new_empty((rows, num_masks))
    block = 256
    with torch.cuda.device(s2d.device) if s2d.is_cuda else nullcontext():
        _batched_expectation_z_kernel[(rows, num_masks)](
            torch.view_as_real(s2d),
            masks_t,
            out,
            dim,
            s2d.stride(0),
            out.stride(0),
            BLOCK=block,
            num_warps=4,
        )
    return out.reshape(batch_shape + (num_masks,))


# GPU Triton/CUDA kernel:
# Single-Launch Batched 2-Qubit Fused Gate Kernel & General Batched Pauli Expectation Kernel


@triton.jit
def _fused_batched_2q_kernel(
    state_ptr,
    mat_ptr,
    out_ptr,
    row_stride,
    num_groups,
    low_mask,
    mid_mask,
    bit_hi,
    bit_lo,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    gid = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = gid < num_groups

    g_low = gid & low_mask
    g_mid = (gid & mid_mask) << 1
    base = (gid - (gid & (low_mask | mid_mask))) << 2 | g_mid | g_low
    i0 = row * row_stride + base
    i1 = i0 | bit_lo
    i2 = i0 | bit_hi
    i3 = i2 | bit_lo

    s0r = tl.load(state_ptr + 2 * i0, active, 0.0)
    s0i = tl.load(state_ptr + 2 * i0 + 1, active, 0.0)
    s1r = tl.load(state_ptr + 2 * i1, active, 0.0)
    s1i = tl.load(state_ptr + 2 * i1 + 1, active, 0.0)
    s2r = tl.load(state_ptr + 2 * i2, active, 0.0)
    s2i = tl.load(state_ptr + 2 * i2 + 1, active, 0.0)
    s3r = tl.load(state_ptr + 2 * i3, active, 0.0)
    s3i = tl.load(state_ptr + 2 * i3 + 1, active, 0.0)

    for r in range(4):
        m0r = tl.load(mat_ptr + 2 * (4 * r + 0))
        m0i = tl.load(mat_ptr + 2 * (4 * r + 0) + 1)
        m1r = tl.load(mat_ptr + 2 * (4 * r + 1))
        m1i = tl.load(mat_ptr + 2 * (4 * r + 1) + 1)
        m2r = tl.load(mat_ptr + 2 * (4 * r + 2))
        m2i = tl.load(mat_ptr + 2 * (4 * r + 2) + 1)
        m3r = tl.load(mat_ptr + 2 * (4 * r + 3))
        m3i = tl.load(mat_ptr + 2 * (4 * r + 3) + 1)

        orr = (
            (m0r * s0r - m0i * s0i)
            + (m1r * s1r - m1i * s1i)
            + (m2r * s2r - m2i * s2i)
            + (m3r * s3r - m3i * s3i)
        )
        ori = (
            (m0r * s0i + m0i * s0r)
            + (m1r * s1i + m1i * s1r)
            + (m2r * s2i + m2i * s2r)
            + (m3r * s3i + m3i * s3r)
        )
        dst = i0 if r == 0 else (i1 if r == 1 else (i2 if r == 2 else i3))
        tl.store(out_ptr + 2 * dst, orr, active)
        tl.store(out_ptr + 2 * dst + 1, ori, active)


def launch_fused_batched_2q(state, matrix, wires, width):
    """Apply a 4x4 two-qubit gate to batched state (*batch, 2^width) in a single fused launch."""
    if not state.is_complex() or state.ndim < 1:
        raise ValueError("launch_fused_batched_2q requires an at-least-1D complex tensor.")
    if len(wires) != 2 or wires[0] == wires[1]:
        raise ValueError("wires must contain two distinct qubit indices.")
    dim = 1 << width
    if state.shape[-1] != dim:
        raise ValueError(f"Expected trailing dimension {dim}, got {state.shape[-1]}.")
    q0, q1 = int(wires[0]), int(wires[1])
    if not (0 <= q0 < width and 0 <= q1 < width):
        raise ValueError("wires out of range for circuit width.")

    batch_shape = state.shape[:-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    if rows == 0:
        return state.clone()

    # Permute matrix rows/cols if q0 > q1 so bit_hi corresponds to q0 and bit_lo to q1
    mat = (
        torch.as_tensor(matrix, device=state.device, dtype=state.dtype)
        .reshape(4, 4)
        .resolve_conj()
        .resolve_neg()
        .contiguous()
    )
    if q0 < q1:
        hi_q, lo_q = q0, q1
    else:
        hi_q, lo_q = q1, q0
        perm = torch.tensor([0, 2, 1, 3], device=state.device, dtype=torch.int64)
        mat = mat[perm][:, perm].contiguous()

    bit_hi = 1 << (width - 1 - hi_q)
    bit_lo = 1 << (width - 1 - lo_q)

    s2d = state.reshape(rows, dim).resolve_conj().resolve_neg().contiguous()
    use_triton = s2d.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        # Portable PyTorch vectorized fallback
        t = s2d.reshape(rows, 1 << hi_q, 2, 1 << (lo_q - hi_q - 1), 2, 1 << (width - 1 - lo_q))
        t = t.permute(0, 1, 3, 5, 2, 4).reshape(rows, -1, 4)
        out = torch.einsum("ij,bnj->bni", mat, t)
        out = out.reshape(rows, 1 << hi_q, 1 << (lo_q - hi_q - 1), 1 << (width - 1 - lo_q), 2, 2)
        out = out.permute(0, 1, 4, 2, 5, 3).reshape(batch_shape + (dim,))
        return out

    low_mask = bit_lo - 1
    mid_mask = (bit_hi >> 1) - bit_lo
    num_groups = dim >> 2
    out_buf = torch.empty_like(s2d)
    block = 128
    grid = (rows, (num_groups + block - 1) // block)
    with torch.cuda.device(s2d.device) if s2d.is_cuda else nullcontext():
        _fused_batched_2q_kernel[grid](
            torch.view_as_real(s2d),
            torch.view_as_real(mat),
            torch.view_as_real(out_buf),
            dim,
            num_groups,
            low_mask,
            mid_mask,
            bit_hi,
            bit_lo,
            BLOCK=block,
            num_warps=4,
        )
    return out_buf.reshape(batch_shape + (dim,))


@triton.jit
def _fused_batched_pauli_exp_kernel(
    state_ptr,
    x_masks_ptr,
    z_masks_ptr,
    y_mod4_ptr,
    out_ptr,
    dim,
    state_row_stride,
    out_row_stride,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)

    x_mask = tl.load(x_masks_ptr + m).to(tl.int64)
    z_mask = tl.load(z_masks_ptr + m).to(tl.int64)
    ym4 = tl.load(y_mod4_ptr + m).to(tl.int64) & 3
    s_base = row * state_row_stride
    acc = tl.zeros((BLOCK,), dtype=state_ptr.dtype.element_ty)

    start = tl.full((), 0, tl.int64)
    while start < dim:
        idx = start + tl.arange(0, BLOCK).to(tl.int64)
        active = idx < dim
        partner = idx ^ x_mask

        ar = tl.load(state_ptr + 2 * (s_base + idx), active, 0.0)
        ai = tl.load(state_ptr + 2 * (s_base + idx) + 1, active, 0.0)
        kr = tl.load(state_ptr + 2 * (s_base + partner), active, 0.0)
        ki = tl.load(state_ptr + 2 * (s_base + partner) + 1, active, 0.0)

        # conj(a) * k
        re = ar * kr + ai * ki
        im = ar * ki - ai * kr

        # Multiply by (-i)^(y_mod4) since <j|Y|j^1> = -i*(-1)^j: 0->re, 1->im, 2->-re, 3->-im
        val = tl.where(ym4 == 0, re, tl.where(ym4 == 1, im, tl.where(ym4 == 2, -re, -im)))

        bits = idx & z_mask
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = (0x6996 >> (bits & 15)) & 1
        sgn = tl.where(odd != 0, -1.0, 1.0).to(state_ptr.dtype.element_ty)
        acc += sgn * val
        start += BLOCK

    tl.store(out_ptr + row * out_row_stride + m, tl.sum(acc, axis=0))


def launch_fused_batched_pauli_expectations(state, x_masks, z_masks, y_mod4):
    """Compute <psi_b|P_m|psi_b> for batched states (*batch, 2^n) and M general Pauli strings."""
    if not state.is_complex() or state.ndim < 1:
        raise ValueError(
            "launch_fused_batched_pauli_expectations requires an at-least-1D complex tensor."
        )
    dim = state.shape[-1]
    batch_shape = state.shape[:-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    xm = torch.as_tensor(x_masks, device=state.device, dtype=torch.int64).reshape(-1).contiguous()
    zm = torch.as_tensor(z_masks, device=state.device, dtype=torch.int64).reshape(-1).contiguous()
    ym = torch.as_tensor(y_mod4, device=state.device, dtype=torch.int64).reshape(-1).contiguous()
    num_obs = int(xm.numel())
    if rows == 0 or num_obs == 0 or dim == 0:
        return state.real.new_zeros(batch_shape + (num_obs,))

    s2d = state.reshape(rows, dim).resolve_conj().resolve_neg().contiguous()
    use_triton = s2d.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        idx = torch.arange(dim, device=state.device, dtype=torch.int64)
        out = s2d.real.new_empty((rows, num_obs))
        i_powers = (1.0 + 0j, -1j, -1.0 + 0j, 1j)
        for m in range(num_obs):
            partner = idx ^ xm[m]
            bits = idx & zm[m]
            # Popcount mod 2 via bit-folding
            bits = bits ^ (bits >> 32)
            bits = bits ^ (bits >> 16)
            bits = bits ^ (bits >> 8)
            bits = bits ^ (bits >> 4)
            odd = (0x6996 >> (bits & 15)) & 1
            sgn = torch.where(odd != 0, -1.0, 1.0).to(dtype=s2d.real.dtype)
            prod = (s2d.conj() * s2d[:, partner]) * i_powers[int(ym[m].item()) & 3]
            out[:, m] = torch.sum(prod.real * sgn[None, :], dim=-1)
        return out.reshape(batch_shape + (num_obs,))

    out = s2d.real.new_empty((rows, num_obs))
    block = 256
    with torch.cuda.device(s2d.device) if s2d.is_cuda else nullcontext():
        _fused_batched_pauli_exp_kernel[(rows, num_obs)](
            torch.view_as_real(s2d),
            xm,
            zm,
            ym,
            out,
            dim,
            s2d.stride(0),
            out.stride(0),
            BLOCK=block,
            num_warps=4,
        )
    return out.reshape(batch_shape + (num_obs,))


@triton.jit
def _grover_oracle_dot_kernel(
    psi_a_ptr,
    state_ptr,
    part_re_ptr,
    part_im_ptr,
    dim,
    mask,
    BLOCK: tl.constexpr,
):
    """Fused GPU oracle sign-flip S_chi + tile-reduced inner product <psi_a|S_chi phi>."""
    tile = tl.program_id(0).to(tl.int64)
    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = idx < dim

    pr = tl.load(state_ptr + 2 * idx, active, 0.0)
    pi = tl.load(state_ptr + 2 * idx + 1, active, 0.0)
    flipped = (idx & mask) != 0
    pr = tl.where(flipped, -pr, pr)
    pi = tl.where(flipped, -pi, pi)
    tl.store(state_ptr + 2 * idx, pr, active)
    tl.store(state_ptr + 2 * idx + 1, pi, active)

    ar = tl.load(psi_a_ptr + 2 * idx, active, 0.0)
    ai = tl.load(psi_a_ptr + 2 * idx + 1, active, 0.0)
    re = ar * pr + ai * pi
    im = ar * pi - ai * pr
    tl.store(part_re_ptr + tile, tl.sum(re, axis=0))
    tl.store(part_im_ptr + tile, tl.sum(im, axis=0))


@triton.jit
def _grover_reflect_kernel(
    psi_a_ptr,
    state_ptr,
    two_re,
    two_im,
    dim,
    BLOCK: tl.constexpr,
):
    """Fused GPU Householder reflection phi <- 2 <psi_a|phi'> psi_a - phi'."""
    tile = tl.program_id(0).to(tl.int64)
    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = idx < dim

    ar = tl.load(psi_a_ptr + 2 * idx, active, 0.0)
    ai = tl.load(psi_a_ptr + 2 * idx + 1, active, 0.0)
    pr = tl.load(state_ptr + 2 * idx, active, 0.0)
    pi = tl.load(state_ptr + 2 * idx + 1, active, 0.0)

    out_r = (two_re * ar - two_im * ai) - pr
    out_i = (two_re * ai + two_im * ar) - pi
    tl.store(state_ptr + 2 * idx, out_r, active)
    tl.store(state_ptr + 2 * idx + 1, out_i, active)


def launch_grover_power(psi_a, state, bit_shift: int, power: int):
    """Apply matrix-free Grover iterate Q^power = ((2|psi_a><psi_a| - I) S_chi)^power on GPU/CPU."""
    from contextlib import nullcontext

    if not isinstance(psi_a, torch.Tensor) or not isinstance(state, torch.Tensor):
        raise ValueError("launch_grover_power requires torch.Tensor inputs.")
    if not psi_a.is_complex() or not state.is_complex():
        raise ValueError("launch_grover_power requires complex tensors.")
    if psi_a.ndim != 1 or state.ndim != 1 or psi_a.shape != state.shape:
        raise ValueError("launch_grover_power requires 1D complex tensors of equal length.")
    if psi_a.device != state.device or psi_a.dtype != state.dtype:
        raise ValueError("psi_a and state must share the same device and complex dtype.")
    dim = int(state.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"state length must be a power of two >= 2; got {dim}.")
    if (
        isinstance(bit_shift, bool)
        or not isinstance(bit_shift, int)
        or bit_shift < 0
        or (1 << bit_shift) >= dim
    ):
        raise ValueError(f"bit_shift={bit_shift} out of range for dim={dim}.")
    if isinstance(power, bool) or not isinstance(power, int) or power < 0:
        raise ValueError(f"power must be a non-negative integer; got {power!r}.")

    pa = psi_a.resolve_conj().resolve_neg().contiguous()
    phi = state.resolve_conj().resolve_neg().contiguous().clone()
    if power == 0:
        return phi

    mask = 1 << bit_shift
    use_triton = pa.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        idx = torch.arange(dim, device=phi.device, dtype=torch.int64)
        flip = (idx & mask) != 0
        for _ in range(power):
            phi = torch.where(flip, -phi, phi)
            overlap = torch.vdot(pa, phi)
            phi = (2.0 * overlap) * pa - phi
        return phi

    block = 256
    num_tiles = triton.cdiv(dim, block)
    part_re = torch.empty((num_tiles,), device=phi.device, dtype=phi.real.dtype)
    part_im = torch.empty((num_tiles,), device=phi.device, dtype=phi.real.dtype)
    pa_real = torch.view_as_real(pa)
    phi_real = torch.view_as_real(phi)

    with torch.cuda.device(phi.device) if phi.is_cuda else nullcontext():
        for _ in range(power):
            _grover_oracle_dot_kernel[(num_tiles,)](
                pa_real,
                phi_real,
                part_re,
                part_im,
                dim,
                mask,
                BLOCK=block,
                num_warps=4,
            )
            two_re = float(2.0 * part_re.sum().item())
            two_im = float(2.0 * part_im.sum().item())
            _grover_reflect_kernel[(num_tiles,)](
                pa_real,
                phi_real,
                two_re,
                two_im,
                dim,
                BLOCK=block,
                num_warps=4,
            )
    return phi


@triton.jit
def _state_overlap_gram_kernel(
    states_ptr,
    out_ptr,
    batch,
    dim,
    BLOCK: tl.constexpr,
):
    """Fused GPU Hermitian overlap Gram matrix G_ij = <psi_i|psi_j> (upper-triangular symmetry)."""
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    if j < i:
        return
    base_i = i * dim
    base_j = j * dim
    acc_re = tl.zeros((BLOCK,), dtype=states_ptr.dtype.element_ty)
    acc_im = tl.zeros((BLOCK,), dtype=states_ptr.dtype.element_ty)
    for tile in range(tl.cdiv(dim, BLOCK)):
        k = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = k < dim
        ar = tl.load(states_ptr + 2 * (base_i + k), active, 0.0)
        ai = tl.load(states_ptr + 2 * (base_i + k) + 1, active, 0.0)
        br = tl.load(states_ptr + 2 * (base_j + k), active, 0.0)
        bi = tl.load(states_ptr + 2 * (base_j + k) + 1, active, 0.0)
        acc_re += ar * br + ai * bi
        acc_im += ar * bi - ai * br
    re = tl.sum(acc_re, axis=0)
    im = tl.where(i == j, 0.0, tl.sum(acc_im, axis=0)).to(states_ptr.dtype.element_ty)
    tl.store(out_ptr + 2 * (i * batch + j), re)
    tl.store(out_ptr + 2 * (i * batch + j) + 1, im)
    if i != j:
        tl.store(out_ptr + 2 * (j * batch + i), re)
        tl.store(out_ptr + 2 * (j * batch + i) + 1, -im)


def launch_state_overlap_gram(states):
    """Compute exact Hermitian overlap Gram matrix G_ij = <psi_i|psi_j> on GPU (Triton) or CPU."""
    from contextlib import nullcontext

    if not isinstance(states, torch.Tensor) or not states.is_complex() or states.ndim != 2:
        raise ValueError(
            "launch_state_overlap_gram requires a 2D complex torch.Tensor of shape (B, dim)."
        )
    batch, dim = int(states.shape[0]), int(states.shape[1])
    if batch == 0:
        return states.new_empty((0, 0))
    s = states.resolve_conj().resolve_neg().contiguous()
    use_triton = s.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        g = s.conj() @ s.T
        # Enforce exact Hermitian symmetry
        g = 0.5 * (g + g.conj().T)
        g.diagonal().imag.zero_()
        return g

    out = torch.empty((batch, batch), device=s.device, dtype=s.dtype)
    block = 256
    with torch.cuda.device(s.device) if s.is_cuda else nullcontext():
        _state_overlap_gram_kernel[(batch, batch)](
            torch.view_as_real(s),
            torch.view_as_real(out),
            batch,
            dim,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _apply_pauli_rotation_kernel(
    state_ptr,
    out_ptr,
    dim,
    x_mask,
    z_mask,
    c_val,
    base_re,
    base_im,
    BLOCK: tl.constexpr,
):
    """Fused GPU matrix-free k-body Pauli exponential exp(-i * (angle/2) * P) across batched
    states.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = idx < dim
    partner = idx ^ x_mask
    base = row * dim

    aj_r = tl.load(state_ptr + 2 * (base + idx), active, 0.0)
    aj_i = tl.load(state_ptr + 2 * (base + idx) + 1, active, 0.0)
    ak_r = tl.load(state_ptr + 2 * (base + partner), active, 0.0)
    ak_i = tl.load(state_ptr + 2 * (base + partner) + 1, active, 0.0)

    bits = idx & z_mask
    bits = bits ^ (bits >> 32)
    bits = bits ^ (bits >> 16)
    bits = bits ^ (bits >> 8)
    bits = bits ^ (bits >> 4)
    odd = (0x6996 >> (bits & 15)) & 1
    sgn = tl.where(odd != 0, -1.0, 1.0).to(state_ptr.dtype.element_ty)

    mr = sgn * base_re
    mi = sgn * base_im
    out_r = c_val * aj_r + (mr * ak_r - mi * ak_i)
    out_i = c_val * aj_i + (mr * ak_i + mi * ak_r)
    tl.store(out_ptr + 2 * (base + idx), out_r, active)
    tl.store(out_ptr + 2 * (base + idx) + 1, out_i, active)


def launch_pauli_rotation(state, x_mask: int, z_mask: int, y_mod4: int, angle: float):
    """Apply matrix-free k-body Pauli exponential exp(-i*(angle/2)*P) on GPU (Triton) or CPU."""
    import math
    from contextlib import nullcontext

    if not isinstance(state, torch.Tensor) or not state.is_complex() or state.ndim < 1:
        raise ValueError("launch_pauli_rotation requires an at-least-1D complex torch.Tensor.")
    dim = int(state.shape[-1])
    if dim < 1 or (dim & (dim - 1)) != 0:
        raise ValueError(f"state last dimension must be a power of two; got {dim}.")
    if x_mask < 0 or x_mask >= dim or z_mask < 0 or z_mask >= dim:
        raise ValueError("x_mask and z_mask must be in [0, dim).")
    if not math.isfinite(float(angle)):
        raise ValueError("angle must be finite.")

    batch_shape = state.shape[:-1]
    rows = int(torch.Size(batch_shape).numel()) if batch_shape else 1
    if rows == 0:
        return state.clone()

    c_val = math.cos(0.5 * float(angle))
    s_val = math.sin(0.5 * float(angle))
    m = (int(y_mod4) + 1) & 3
    base_re = s_val if m == 0 else (-s_val if m == 2 else 0.0)
    base_im = -s_val if m == 1 else (s_val if m == 3 else 0.0)

    s2d = state.reshape(rows, dim).resolve_conj().resolve_neg().contiguous()
    use_triton = s2d.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        idx = torch.arange(dim, device=s2d.device, dtype=torch.int64)
        partner = idx ^ int(x_mask)
        bits = idx & int(z_mask)
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = (0x6996 >> (bits & 15)) & 1
        sgn = torch.where(odd != 0, -1.0, 1.0).to(dtype=s2d.real.dtype)
        phase = complex(base_re, base_im)
        out = c_val * s2d + (phase * sgn[None, :]) * s2d[:, partner]
        return out.reshape(batch_shape + (dim,))

    out = torch.empty_like(s2d)
    block = 256
    num_tiles = triton.cdiv(dim, block)
    with torch.cuda.device(s2d.device) if s2d.is_cuda else nullcontext():
        _apply_pauli_rotation_kernel[(rows, num_tiles)](
            torch.view_as_real(s2d),
            torch.view_as_real(out),
            dim,
            int(x_mask),
            int(z_mask),
            c_val,
            base_re,
            base_im,
            BLOCK=block,
            num_warps=4,
        )
    return out.reshape(batch_shape + (dim,))


@triton.jit
def _fs_overlap_kernel(
    psi_ptr,
    dpsi_ptr,
    ov_re_ptr,
    ov_im_ptr,
    dim,
    BLOCK: tl.constexpr,
):
    """Compute complex overlaps ov[i] = <psi | dpsi_i> for i in [0, P)."""
    i = tl.program_id(0).to(tl.int64)
    base_i = i * dim
    acc_re = tl.zeros((BLOCK,), dtype=psi_ptr.dtype.element_ty)
    acc_im = tl.zeros((BLOCK,), dtype=psi_ptr.dtype.element_ty)
    for tile in range(tl.cdiv(dim, BLOCK)):
        k = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = k < dim
        pr = tl.load(psi_ptr + 2 * k, active, 0.0)
        pi = tl.load(psi_ptr + 2 * k + 1, active, 0.0)
        dr = tl.load(dpsi_ptr + 2 * (base_i + k), active, 0.0)
        di = tl.load(dpsi_ptr + 2 * (base_i + k) + 1, active, 0.0)
        acc_re += pr * dr + pi * di
        acc_im += pr * di - pi * dr
    tl.store(ov_re_ptr + i, tl.sum(acc_re, axis=0))
    tl.store(ov_im_ptr + i, tl.sum(acc_im, axis=0))


@triton.jit
def _fubini_study_gram_kernel(
    dpsi_ptr,
    ov_re_ptr,
    ov_im_ptr,
    out_ptr,
    n_params,
    dim,
    BLOCK: tl.constexpr,
):
    """Fused half-FLOP symmetric Fubini-Study metric tensor g_ij on GPU."""
    i = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    if j < i:
        return
    base_i = i * dim
    base_j = j * dim
    acc_re = tl.zeros((BLOCK,), dtype=dpsi_ptr.dtype.element_ty)
    for tile in range(tl.cdiv(dim, BLOCK)):
        k = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = k < dim
        air = tl.load(dpsi_ptr + 2 * (base_i + k), active, 0.0)
        aii = tl.load(dpsi_ptr + 2 * (base_i + k) + 1, active, 0.0)
        ajr = tl.load(dpsi_ptr + 2 * (base_j + k), active, 0.0)
        aji = tl.load(dpsi_ptr + 2 * (base_j + k) + 1, active, 0.0)
        acc_re += air * ajr + aii * aji
    oi_r = tl.load(ov_re_ptr + i)
    oi_i = tl.load(ov_im_ptr + i)
    oj_r = tl.load(ov_re_ptr + j)
    oj_i = tl.load(ov_im_ptr + j)
    val = tl.sum(acc_re, axis=0) - (oi_r * oj_r + oi_i * oj_i)
    tl.store(out_ptr + i * n_params + j, val)
    if i != j:
        tl.store(out_ptr + j * n_params + i, val)


def launch_fubini_study_gram(psi, dpsi):
    """Compute exact symmetric real Fubini-Study metric tensor g_ij on GPU (Triton) or CPU.

    Computes:
        g_ij = Re(<dpsi_i | dpsi_j> - <dpsi_i | psi><psi | dpsi_j>)
    for 1D complex ``psi`` of length ``dim`` and 2D complex ``dpsi`` of shape ``(P, dim)``.
    """
    from contextlib import nullcontext

    if not isinstance(psi, torch.Tensor) or not isinstance(dpsi, torch.Tensor):
        raise ValueError("launch_fubini_study_gram requires torch.Tensor inputs.")
    if not psi.is_complex() or not dpsi.is_complex():
        raise ValueError("launch_fubini_study_gram requires complex tensors.")
    if psi.ndim != 1 or dpsi.ndim != 2 or dpsi.shape[1] != psi.shape[0]:
        raise ValueError(
            "launch_fubini_study_gram requires psi shape (dim,) and dpsi shape (P, dim)."
        )
    if psi.device != dpsi.device or psi.dtype != dpsi.dtype:
        raise ValueError("psi and dpsi must share the same device and complex dtype.")

    n_params, dim = int(dpsi.shape[0]), int(dpsi.shape[1])
    if n_params == 0:
        return psi.real.new_empty((0, 0))

    p = psi.resolve_conj().resolve_neg().contiguous()
    dp = dpsi.resolve_conj().resolve_neg().contiguous()
    use_triton = p.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        # <psi | dpsi_i> = sum_k conj(psi[k]) * dpsi[i, k]
        ov = dp @ p.conj()
        gram = (dp.conj() @ dp.T).real - (
            ov.real[:, None] * ov.real[None, :] + ov.imag[:, None] * ov.imag[None, :]
        )
        return 0.5 * (gram + gram.T)

    ov_re = torch.empty((n_params,), device=p.device, dtype=p.real.dtype)
    ov_im = torch.empty((n_params,), device=p.device, dtype=p.real.dtype)
    out = torch.empty((n_params, n_params), device=p.device, dtype=p.real.dtype)
    block = 256
    with torch.cuda.device(p.device) if p.is_cuda else nullcontext():
        _fs_overlap_kernel[(n_params,)](
            torch.view_as_real(p),
            torch.view_as_real(dp),
            ov_re,
            ov_im,
            dim,
            BLOCK=block,
            num_warps=4,
        )
        _fubini_study_gram_kernel[(n_params, n_params)](
            torch.view_as_real(dp),
            ov_re,
            ov_im,
            out,
            n_params,
            dim,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _pauli_commutator_gradient_kernel(
    chi_ptr,
    psi_ptr,
    x_masks_ptr,
    z_masks_ptr,
    y_mod4s_ptr,
    out_ptr,
    dim,
    BLOCK: tl.constexpr,
):
    """Fused GPU matrix-free ADAPT-QNN commutator gradient g_m = 2 * Im(<chi | P_m | psi>)."""
    m = tl.program_id(0).to(tl.int64)
    x_mask = tl.load(x_masks_ptr + m).to(tl.int64)
    z_mask = tl.load(z_masks_ptr + m).to(tl.int64)
    ym = tl.load(y_mod4s_ptr + m).to(tl.int32) & 3
    use_re = (ym & 1) != 0
    scale = tl.where((ym == 1) | (ym == 2), -2.0, 2.0).to(chi_ptr.dtype.element_ty)

    acc = tl.zeros((BLOCK,), dtype=chi_ptr.dtype.element_ty)
    for tile in range(tl.cdiv(dim, BLOCK)):
        j = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = j < dim
        k = j ^ x_mask
        cr = tl.load(chi_ptr + 2 * j, active, 0.0)
        ci = tl.load(chi_ptr + 2 * j + 1, active, 0.0)
        pr = tl.load(psi_ptr + 2 * k, active, 0.0)
        pi = tl.load(psi_ptr + 2 * k + 1, active, 0.0)

        bits = j & z_mask
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = (0x6996 >> (bits & 15)) & 1
        sgn = tl.where(odd != 0, -1.0, 1.0).to(chi_ptr.dtype.element_ty)

        re_part = cr * pr + ci * pi
        im_part = cr * pi - ci * pr
        term = tl.where(use_re, re_part, im_part)
        acc += sgn * term

    tl.store(out_ptr + m, scale * tl.sum(acc, axis=0))


def launch_pauli_commutator_gradient(chi, psi, x_masks, z_masks, y_mod4s):
    """Compute matrix-free ADAPT-QNN commutator gradients g_m = 2*Im(<chi|P_m|psi>) on GPU/CPU."""
    from contextlib import nullcontext

    if not isinstance(chi, torch.Tensor) or not isinstance(psi, torch.Tensor):
        raise ValueError("launch_pauli_commutator_gradient requires torch.Tensor chi and psi.")
    if (
        not chi.is_complex()
        or not psi.is_complex()
        or chi.ndim != 1
        or psi.ndim != 1
        or chi.shape != psi.shape
    ):
        raise ValueError("chi and psi must be 1D complex tensors of equal power-of-two length.")
    dim = int(chi.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"state dimension must be a power of two >= 2; got {dim}.")
    if chi.device != psi.device or chi.dtype != psi.dtype:
        raise ValueError("chi and psi must share the same device and complex dtype.")

    xm = torch.as_tensor(x_masks, device=chi.device, dtype=torch.int64).reshape(-1).contiguous()
    zm = torch.as_tensor(z_masks, device=chi.device, dtype=torch.int64).reshape(-1).contiguous()
    ym = torch.as_tensor(y_mod4s, device=chi.device, dtype=torch.int32).reshape(-1).contiguous()
    n_ops = int(xm.shape[0])
    if zm.shape[0] != n_ops or ym.shape[0] != n_ops:
        raise ValueError("x_masks, z_masks, and y_mod4s must have equal length.")
    if n_ops == 0:
        return chi.real.new_empty((0,))
    if bool((xm < 0).any() or (xm >= dim).any() or (zm < 0).any() or (zm >= dim).any()):
        raise ValueError("x_masks and z_masks entries must be in [0, dim).")

    c_in = chi.resolve_conj().resolve_neg().contiguous()
    p_in = psi.resolve_conj().resolve_neg().contiguous()
    use_triton = c_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        idx = torch.arange(dim, device=c_in.device, dtype=torch.int64)
        out = torch.empty((n_ops,), device=c_in.device, dtype=c_in.real.dtype)
        for m in range(n_ops):
            k = idx ^ xm[m]
            bits = idx & zm[m]
            bits = bits ^ (bits >> 32)
            bits = bits ^ (bits >> 16)
            bits = bits ^ (bits >> 8)
            bits = bits ^ (bits >> 4)
            odd = (0x6996 >> (bits & 15)) & 1
            sgn = torch.where(odd != 0, -1.0, 1.0).to(dtype=c_in.real.dtype)
            prod = c_in.conj() * p_in[k]
            ym_i = int(ym[m].item()) & 3
            val = prod.real if (ym_i & 1) else prod.imag
            scale = -2.0 if ym_i in (1, 2) else 2.0
            out[m] = scale * torch.sum(sgn * val)
        return out

    out = torch.empty((n_ops,), device=c_in.device, dtype=c_in.real.dtype)
    block = 256
    with torch.cuda.device(c_in.device) if c_in.is_cuda else nullcontext():
        _pauli_commutator_gradient_kernel[(n_ops,)](
            torch.view_as_real(c_in),
            torch.view_as_real(p_in),
            xm,
            zm,
            ym,
            out,
            dim,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _density_pauli_expectation_kernel(
    rho_ptr,
    x_masks_ptr,
    z_masks_ptr,
    y_mod4s_ptr,
    out_ptr,
    dim,
    BLOCK: tl.constexpr,
):
    """Fused GPU matrix-free density-matrix Pauli expectation Tr(rho P_m) in O(2^n) per Pauli."""
    m = tl.program_id(0).to(tl.int64)
    x_mask = tl.load(x_masks_ptr + m).to(tl.int64)
    z_mask = tl.load(z_masks_ptr + m).to(tl.int64)
    ym = tl.load(y_mod4s_ptr + m).to(tl.int32) & 3
    use_im = (ym & 1) != 0
    scale = tl.where(ym >= 2, -1.0, 1.0).to(rho_ptr.dtype.element_ty)

    acc = tl.zeros((BLOCK,), dtype=rho_ptr.dtype.element_ty)
    for tile in range(tl.cdiv(dim, BLOCK)):
        j = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = j < dim
        k = j ^ x_mask
        off = 2 * (k * dim + j)
        vr = tl.load(rho_ptr + off, active, 0.0)
        vi = tl.load(rho_ptr + off + 1, active, 0.0)

        bits = j & z_mask
        bits = bits ^ (bits >> 32)
        bits = bits ^ (bits >> 16)
        bits = bits ^ (bits >> 8)
        bits = bits ^ (bits >> 4)
        odd = (0x6996 >> (bits & 15)) & 1
        sgn = tl.where(odd != 0, -1.0, 1.0).to(rho_ptr.dtype.element_ty)

        term = tl.where(use_im, vi, vr)
        acc += sgn * term

    tl.store(out_ptr + m, scale * tl.sum(acc, axis=0))


def launch_density_pauli_expectation(rho, x_masks, z_masks, y_mod4s):
    """Compute matrix-free density-matrix Pauli expectations Tr(rho P_m) on GPU (Triton) or CPU."""
    from contextlib import nullcontext

    if (
        not isinstance(rho, torch.Tensor)
        or not rho.is_complex()
        or rho.ndim != 2
        or rho.shape[0] != rho.shape[1]
    ):
        raise ValueError(
            "launch_density_pauli_expectation requires a square 2D complex torch.Tensor."
        )
    dim = int(rho.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"rho dimension must be a power of two >= 2; got {dim}.")

    xm = torch.as_tensor(x_masks, device=rho.device, dtype=torch.int64).reshape(-1).contiguous()
    zm = torch.as_tensor(z_masks, device=rho.device, dtype=torch.int64).reshape(-1).contiguous()
    ym = torch.as_tensor(y_mod4s, device=rho.device, dtype=torch.int32).reshape(-1).contiguous()
    n_ops = int(xm.shape[0])
    if zm.shape[0] != n_ops or ym.shape[0] != n_ops:
        raise ValueError("x_masks, z_masks, and y_mod4s must have equal length.")
    if n_ops == 0:
        return rho.real.new_empty((0,))
    if bool((xm < 0).any() or (xm >= dim).any() or (zm < 0).any() or (zm >= dim).any()):
        raise ValueError("x_masks and z_masks entries must be in [0, dim).")

    r_in = rho.resolve_conj().resolve_neg().contiguous()
    use_triton = r_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        idx = torch.arange(dim, device=r_in.device, dtype=torch.int64)
        out = torch.empty((n_ops,), device=r_in.device, dtype=r_in.real.dtype)
        for m in range(n_ops):
            k = idx ^ xm[m]
            bits = idx & zm[m]
            bits = bits ^ (bits >> 32)
            bits = bits ^ (bits >> 16)
            bits = bits ^ (bits >> 8)
            bits = bits ^ (bits >> 4)
            odd = (0x6996 >> (bits & 15)) & 1
            sgn = torch.where(odd != 0, -1.0, 1.0).to(dtype=r_in.real.dtype)
            vals = r_in[k, idx]
            ym_i = int(ym[m].item()) & 3
            comp = vals.imag if (ym_i & 1) else vals.real
            scale = -1.0 if ym_i >= 2 else 1.0
            out[m] = scale * torch.sum(sgn * comp)
        return out

    out = torch.empty((n_ops,), device=r_in.device, dtype=r_in.real.dtype)
    block = 256
    with torch.cuda.device(r_in.device) if r_in.is_cuda else nullcontext():
        _density_pauli_expectation_kernel[(n_ops,)](
            torch.view_as_real(r_in),
            xm,
            zm,
            ym,
            out,
            dim,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _apply_depolarizing_density_1q_kernel(
    rho_ptr,
    out_ptr,
    dim,
    half_dim,
    bit_shift,
    keep_diag,
    swap_diag,
    keep_off,
    BLOCK: tl.constexpr,
):
    """Fused GPU exact closed-form 1-qubit depolarizing channel E_p(rho) in one O(4^n) pass."""
    r_idx = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    c_idx = c_tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = c_idx < half_dim

    mask = tl.full((), 1, tl.int64) << bit_shift
    low_mask = mask - 1
    r0 = ((r_idx & ~low_mask) << 1) | (r_idx & low_mask)
    r1 = r0 | mask
    c0 = ((c_idx & ~low_mask) << 1) | (c_idx & low_mask)
    c1 = c0 | mask

    o00 = 2 * (r0 * dim + c0)
    o01 = 2 * (r0 * dim + c1)
    o10 = 2 * (r1 * dim + c0)
    o11 = 2 * (r1 * dim + c1)

    ar = tl.load(rho_ptr + o00, active, 0.0)
    ai = tl.load(rho_ptr + o00 + 1, active, 0.0)
    br = tl.load(rho_ptr + o01, active, 0.0)
    bi = tl.load(rho_ptr + o01 + 1, active, 0.0)
    cr = tl.load(rho_ptr + o10, active, 0.0)
    ci = tl.load(rho_ptr + o10 + 1, active, 0.0)
    dr = tl.load(rho_ptr + o11, active, 0.0)
    di = tl.load(rho_ptr + o11 + 1, active, 0.0)

    tl.store(out_ptr + o00, keep_diag * ar + swap_diag * dr, active)
    tl.store(out_ptr + o00 + 1, keep_diag * ai + swap_diag * di, active)
    tl.store(out_ptr + o11, swap_diag * ar + keep_diag * dr, active)
    tl.store(out_ptr + o11 + 1, swap_diag * ai + keep_diag * di, active)
    tl.store(out_ptr + o01, keep_off * br, active)
    tl.store(out_ptr + o01 + 1, keep_off * bi, active)
    tl.store(out_ptr + o10, keep_off * cr, active)
    tl.store(out_ptr + o10 + 1, keep_off * ci, active)


def launch_depolarizing_density_1q(rho, bit_shift: int, p: float):
    """Apply exact 1-qubit depolarizing channel E_p(rho) on GPU (Triton) or CPU in O(4^n)."""
    import math
    from contextlib import nullcontext

    if (
        not isinstance(rho, torch.Tensor)
        or not rho.is_complex()
        or rho.ndim != 2
        or rho.shape[0] != rho.shape[1]
    ):
        raise ValueError(
            "launch_depolarizing_density_1q requires a square 2D complex torch.Tensor."
        )
    dim = int(rho.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"rho dimension must be a power of two >= 2; got {dim}.")
    if (
        isinstance(bit_shift, bool)
        or not isinstance(bit_shift, int)
        or bit_shift < 0
        or (1 << bit_shift) >= dim
    ):
        raise ValueError(f"bit_shift={bit_shift} out of range for dim={dim}.")
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"p must be finite in [0.0, 1.0]; got {p!r}.")

    r_in = rho.resolve_conj().resolve_neg().contiguous()
    if p_val == 0.0:
        return r_in.clone()

    keep_diag = 1.0 - (2.0 * p_val) / 3.0
    swap_diag = (2.0 * p_val) / 3.0
    keep_off = 1.0 - (4.0 * p_val) / 3.0
    half_dim = dim >> 1

    use_triton = r_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        n_q = dim.bit_length() - 1
        q_axis = n_q - 1 - bit_shift
        t = r_in.reshape((2,) * (2 * n_q)).clone()
        # Move target bra/ket axes to front (0, 1)
        perm = (
            [q_axis, n_q + q_axis]
            + [i for i in range(n_q) if i != q_axis]
            + [n_q + i for i in range(n_q) if i != q_axis]
        )
        inv_perm = [0] * (2 * n_q)
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        tp = t.permute(perm)
        a, b, c, d = tp[0, 0].clone(), tp[0, 1].clone(), tp[1, 0].clone(), tp[1, 1].clone()
        tp[0, 0] = keep_diag * a + swap_diag * d
        tp[1, 1] = swap_diag * a + keep_diag * d
        tp[0, 1] = keep_off * b
        tp[1, 0] = keep_off * c
        return tp.permute(inv_perm).reshape(dim, dim).contiguous()

    out = torch.empty_like(r_in)
    block = 128
    with torch.cuda.device(r_in.device) if r_in.is_cuda else nullcontext():
        _apply_depolarizing_density_1q_kernel[(half_dim, triton.cdiv(half_dim, block))](
            torch.view_as_real(r_in),
            torch.view_as_real(out),
            dim,
            half_dim,
            int(bit_shift),
            keep_diag,
            swap_diag,
            keep_off,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _apply_amplitude_damping_density_1q_kernel(
    rho_ptr,
    out_ptr,
    dim,
    half_dim,
    bit_shift,
    gamma,
    one_m_g,
    sqrt_1mg,
    BLOCK: tl.constexpr,
):
    """Fused GPU exact closed-form 1-qubit T1 amplitude damping channel E_gamma(rho) in O(4^n)."""
    r_idx = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    c_idx = c_tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = c_idx < half_dim

    mask = tl.full((), 1, tl.int64) << bit_shift
    low_mask = mask - 1
    r0 = ((r_idx & ~low_mask) << 1) | (r_idx & low_mask)
    r1 = r0 | mask
    c0 = ((c_idx & ~low_mask) << 1) | (c_idx & low_mask)
    c1 = c0 | mask

    o00 = 2 * (r0 * dim + c0)
    o01 = 2 * (r0 * dim + c1)
    o10 = 2 * (r1 * dim + c0)
    o11 = 2 * (r1 * dim + c1)

    ar = tl.load(rho_ptr + o00, active, 0.0)
    ai = tl.load(rho_ptr + o00 + 1, active, 0.0)
    br = tl.load(rho_ptr + o01, active, 0.0)
    bi = tl.load(rho_ptr + o01 + 1, active, 0.0)
    cr = tl.load(rho_ptr + o10, active, 0.0)
    ci = tl.load(rho_ptr + o10 + 1, active, 0.0)
    dr = tl.load(rho_ptr + o11, active, 0.0)
    di = tl.load(rho_ptr + o11 + 1, active, 0.0)

    tl.store(out_ptr + o00, ar + gamma * dr, active)
    tl.store(out_ptr + o00 + 1, ai + gamma * di, active)
    tl.store(out_ptr + o11, one_m_g * dr, active)
    tl.store(out_ptr + o11 + 1, one_m_g * di, active)
    tl.store(out_ptr + o01, sqrt_1mg * br, active)
    tl.store(out_ptr + o01 + 1, sqrt_1mg * bi, active)
    tl.store(out_ptr + o10, sqrt_1mg * cr, active)
    tl.store(out_ptr + o10 + 1, sqrt_1mg * ci, active)


def launch_amplitude_damping_density_1q(rho, bit_shift: int, gamma: float):
    """Apply exact 1-qubit T1 amplitude damping channel E_gamma(rho) on GPU (Triton) or CPU."""
    import math
    from contextlib import nullcontext

    if (
        not isinstance(rho, torch.Tensor)
        or not rho.is_complex()
        or rho.ndim != 2
        or rho.shape[0] != rho.shape[1]
    ):
        raise ValueError(
            "launch_amplitude_damping_density_1q requires a square 2D complex torch.Tensor."
        )
    dim = int(rho.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"rho dimension must be a power of two >= 2; got {dim}.")
    if (
        isinstance(bit_shift, bool)
        or not isinstance(bit_shift, int)
        or bit_shift < 0
        or (1 << bit_shift) >= dim
    ):
        raise ValueError(f"bit_shift={bit_shift} out of range for dim={dim}.")
    g_val = float(gamma)
    if not math.isfinite(g_val) or g_val < 0.0 or g_val > 1.0:
        raise ValueError(f"gamma must be finite in [0.0, 1.0]; got {gamma!r}.")

    r_in = rho.resolve_conj().resolve_neg().contiguous()
    if g_val == 0.0:
        return r_in.clone()

    one_m_g = 1.0 - g_val
    sqrt_1mg = math.sqrt(one_m_g)
    half_dim = dim >> 1

    use_triton = r_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        n_q = dim.bit_length() - 1
        q_axis = n_q - 1 - bit_shift
        t = r_in.reshape((2,) * (2 * n_q)).clone()
        perm = (
            [q_axis, n_q + q_axis]
            + [i for i in range(n_q) if i != q_axis]
            + [n_q + i for i in range(n_q) if i != q_axis]
        )
        inv_perm = [0] * (2 * n_q)
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        tp = t.permute(perm)
        a, b, c, d = tp[0, 0].clone(), tp[0, 1].clone(), tp[1, 0].clone(), tp[1, 1].clone()
        tp[0, 0] = a + g_val * d
        tp[1, 1] = one_m_g * d
        tp[0, 1] = sqrt_1mg * b
        tp[1, 0] = sqrt_1mg * c
        return tp.permute(inv_perm).reshape(dim, dim).contiguous()

    out = torch.empty_like(r_in)
    block = 128
    with torch.cuda.device(r_in.device) if r_in.is_cuda else nullcontext():
        _apply_amplitude_damping_density_1q_kernel[(half_dim, triton.cdiv(half_dim, block))](
            torch.view_as_real(r_in),
            torch.view_as_real(out),
            dim,
            half_dim,
            int(bit_shift),
            g_val,
            one_m_g,
            sqrt_1mg,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _apply_phase_damping_density_1q_kernel(
    rho_ptr,
    out_ptr,
    dim,
    half_dim,
    bit_shift,
    sqrt_1mg,
    BLOCK: tl.constexpr,
):
    """Fused GPU exact closed-form 1-qubit T2 pure phase damping channel E_gamma(rho) in O(4^n)."""
    r_idx = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    c_idx = c_tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = c_idx < half_dim

    mask = tl.full((), 1, tl.int64) << bit_shift
    low_mask = mask - 1
    r0 = ((r_idx & ~low_mask) << 1) | (r_idx & low_mask)
    r1 = r0 | mask
    c0 = ((c_idx & ~low_mask) << 1) | (c_idx & low_mask)
    c1 = c0 | mask

    o00 = 2 * (r0 * dim + c0)
    o01 = 2 * (r0 * dim + c1)
    o10 = 2 * (r1 * dim + c0)
    o11 = 2 * (r1 * dim + c1)

    ar = tl.load(rho_ptr + o00, active, 0.0)
    ai = tl.load(rho_ptr + o00 + 1, active, 0.0)
    br = tl.load(rho_ptr + o01, active, 0.0)
    bi = tl.load(rho_ptr + o01 + 1, active, 0.0)
    cr = tl.load(rho_ptr + o10, active, 0.0)
    ci = tl.load(rho_ptr + o10 + 1, active, 0.0)
    dr = tl.load(rho_ptr + o11, active, 0.0)
    di = tl.load(rho_ptr + o11 + 1, active, 0.0)

    tl.store(out_ptr + o00, ar, active)
    tl.store(out_ptr + o00 + 1, ai, active)
    tl.store(out_ptr + o11, dr, active)
    tl.store(out_ptr + o11 + 1, di, active)
    tl.store(out_ptr + o01, sqrt_1mg * br, active)
    tl.store(out_ptr + o01 + 1, sqrt_1mg * bi, active)
    tl.store(out_ptr + o10, sqrt_1mg * cr, active)
    tl.store(out_ptr + o10 + 1, sqrt_1mg * ci, active)


def launch_phase_damping_density_1q(rho, bit_shift: int, gamma: float):
    """Apply exact 1-qubit T2 pure phase damping channel E_gamma(rho) on GPU (Triton) or CPU."""
    import math
    from contextlib import nullcontext

    if (
        not isinstance(rho, torch.Tensor)
        or not rho.is_complex()
        or rho.ndim != 2
        or rho.shape[0] != rho.shape[1]
    ):
        raise ValueError(
            "launch_phase_damping_density_1q requires a square 2D complex torch.Tensor."
        )
    dim = int(rho.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"rho dimension must be a power of two >= 2; got {dim}.")
    if (
        isinstance(bit_shift, bool)
        or not isinstance(bit_shift, int)
        or bit_shift < 0
        or (1 << bit_shift) >= dim
    ):
        raise ValueError(f"bit_shift={bit_shift} out of range for dim={dim}.")
    g_val = float(gamma)
    if not math.isfinite(g_val) or g_val < 0.0 or g_val > 1.0:
        raise ValueError(f"gamma must be finite in [0.0, 1.0]; got {gamma!r}.")

    r_in = rho.resolve_conj().resolve_neg().contiguous()
    if g_val == 0.0:
        return r_in.clone()

    sqrt_1mg = math.sqrt(1.0 - g_val)
    half_dim = dim >> 1

    use_triton = r_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        n_q = dim.bit_length() - 1
        q_axis = n_q - 1 - bit_shift
        t = r_in.reshape((2,) * (2 * n_q)).clone()
        perm = (
            [q_axis, n_q + q_axis]
            + [i for i in range(n_q) if i != q_axis]
            + [n_q + i for i in range(n_q) if i != q_axis]
        )
        inv_perm = [0] * (2 * n_q)
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        tp = t.permute(perm)
        tp[0, 1] = sqrt_1mg * tp[0, 1]
        tp[1, 0] = sqrt_1mg * tp[1, 0]
        return tp.permute(inv_perm).reshape(dim, dim).contiguous()

    out = torch.empty_like(r_in)
    block = 128
    with torch.cuda.device(r_in.device) if r_in.is_cuda else nullcontext():
        _apply_phase_damping_density_1q_kernel[(half_dim, triton.cdiv(half_dim, block))](
            torch.view_as_real(r_in),
            torch.view_as_real(out),
            dim,
            half_dim,
            int(bit_shift),
            sqrt_1mg,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _apply_depolarizing_density_2q_kernel(
    rho_ptr,
    out_ptr,
    dim,
    n_other,
    lo_shift,
    hi_shift,
    keep,
    mix,
    BLOCK: tl.constexpr,
):
    """Fused GPU exact closed-form 2-qubit 15-Pauli depolarizing channel E_p^(2)(rho) in one
    O(4^n) pass.
    """
    gr = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    gc = c_tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = gc < n_other

    mask_lo = tl.full((), 1, tl.int64) << lo_shift
    mask_hi = tl.full((), 1, tl.int64) << hi_shift
    low_mask = mask_lo - 1
    mid_mask = (mask_hi >> 1) - mask_lo
    hi_mask = ~(low_mask | mid_mask)

    r_base = ((gr & hi_mask) << 2) | ((gr & mid_mask) << 1) | (gr & low_mask)
    c_base = ((gc & hi_mask) << 2) | ((gc & mid_mask) << 1) | (gc & low_mask)

    r0 = r_base
    r1 = r_base | mask_lo
    r2 = r_base | mask_hi
    r3 = r2 | mask_lo

    c0 = c_base
    c1 = c_base | mask_lo
    c2 = c_base | mask_hi
    c3 = c2 | mask_lo

    # Load 4 diagonal entries to compute partial trace Tr_{a,b}(M)
    d0r = tl.load(rho_ptr + 2 * (r0 * dim + c0), active, 0.0)
    d0i = tl.load(rho_ptr + 2 * (r0 * dim + c0) + 1, active, 0.0)
    d1r = tl.load(rho_ptr + 2 * (r1 * dim + c1), active, 0.0)
    d1i = tl.load(rho_ptr + 2 * (r1 * dim + c1) + 1, active, 0.0)
    d2r = tl.load(rho_ptr + 2 * (r2 * dim + c2), active, 0.0)
    d2i = tl.load(rho_ptr + 2 * (r2 * dim + c2) + 1, active, 0.0)
    d3r = tl.load(rho_ptr + 2 * (r3 * dim + c3), active, 0.0)
    d3i = tl.load(rho_ptr + 2 * (r3 * dim + c3) + 1, active, 0.0)

    add_r = mix * (d0r + d1r + d2r + d3r)
    add_i = mix * (d0i + d1i + d2i + d3i)

    # Diagonal updates: keep * d_k + mix * tr
    tl.store(out_ptr + 2 * (r0 * dim + c0), keep * d0r + add_r, active)
    tl.store(out_ptr + 2 * (r0 * dim + c0) + 1, keep * d0i + add_i, active)
    tl.store(out_ptr + 2 * (r1 * dim + c1), keep * d1r + add_r, active)
    tl.store(out_ptr + 2 * (r1 * dim + c1) + 1, keep * d1i + add_i, active)
    tl.store(out_ptr + 2 * (r2 * dim + c2), keep * d2r + add_r, active)
    tl.store(out_ptr + 2 * (r2 * dim + c2) + 1, keep * d2i + add_i, active)
    tl.store(out_ptr + 2 * (r3 * dim + c3), keep * d3r + add_r, active)
    tl.store(out_ptr + 2 * (r3 * dim + c3) + 1, keep * d3i + add_i, active)

    # 12 off-diagonal updates: keep * M[a, b]
    for a in tl.static_range(4):
        ra = r0 if a == 0 else (r1 if a == 1 else (r2 if a == 2 else r3))
        for b in tl.static_range(4):
            if a != b:
                cb = c0 if b == 0 else (c1 if b == 1 else (c2 if b == 2 else c3))
                off = 2 * (ra * dim + cb)
                vr = tl.load(rho_ptr + off, active, 0.0)
                vi = tl.load(rho_ptr + off + 1, active, 0.0)
                tl.store(out_ptr + off, keep * vr, active)
                tl.store(out_ptr + off + 1, keep * vi, active)


def launch_depolarizing_density_2q(rho, bit_shift_a: int, bit_shift_b: int, p: float):
    """Apply exact 2-qubit 15-Pauli depolarizing channel E_p^(2)(rho) on GPU (Triton) or CPU."""
    import math
    from contextlib import nullcontext

    if (
        not isinstance(rho, torch.Tensor)
        or not rho.is_complex()
        or rho.ndim != 2
        or rho.shape[0] != rho.shape[1]
    ):
        raise ValueError(
            "launch_depolarizing_density_2q requires a square 2D complex torch.Tensor."
        )
    dim = int(rho.shape[0])
    if dim < 4 or (dim & (dim - 1)) != 0:
        raise ValueError(f"rho dimension must be a power of two >= 4; got {dim}.")
    if (
        isinstance(bit_shift_a, bool)
        or isinstance(bit_shift_b, bool)
        or not isinstance(bit_shift_a, int)
        or not isinstance(bit_shift_b, int)
        or bit_shift_a < 0
        or bit_shift_b < 0
        or bit_shift_a == bit_shift_b
        or (1 << bit_shift_a) >= dim
        or (1 << bit_shift_b) >= dim
    ):
        raise ValueError(
            f"bit shifts ({bit_shift_a}, {bit_shift_b}) must be distinct and in range "
            f"for dim={dim}."
        )
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"p must be finite in [0.0, 1.0]; got {p!r}.")

    r_in = rho.resolve_conj().resolve_neg().contiguous()
    if p_val == 0.0:
        return r_in.clone()

    keep = 1.0 - (16.0 / 15.0) * p_val
    mix = (4.0 / 15.0) * p_val
    lo_shift = min(bit_shift_a, bit_shift_b)
    hi_shift = max(bit_shift_a, bit_shift_b)
    n_other = dim >> 2

    use_triton = r_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        n_q = dim.bit_length() - 1
        qa = n_q - 1 - hi_shift
        qb = n_q - 1 - lo_shift
        t = r_in.reshape((2,) * (2 * n_q)).clone()
        other_r = [i for i in range(n_q) if i not in (qa, qb)]
        other_c = [n_q + i for i in range(n_q) if i not in (qa, qb)]
        perm = [qa, qb, n_q + qa, n_q + qb] + other_r + other_c
        inv_perm = [0] * (2 * n_q)
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        tp = t.permute(perm).reshape(4, 4, n_other, n_other)
        tr = tp[0, 0] + tp[1, 1] + tp[2, 2] + tp[3, 3]
        out_tp = keep * tp
        for k in range(4):
            out_tp[k, k] = out_tp[k, k] + mix * tr
        return (
            out_tp.reshape((2, 2, 2, 2) + (2,) * (2 * (n_q - 2)))
            .permute(inv_perm)
            .reshape(dim, dim)
            .contiguous()
        )

    out = torch.empty_like(r_in)
    block = 128
    with torch.cuda.device(r_in.device) if r_in.is_cuda else nullcontext():
        _apply_depolarizing_density_2q_kernel[(n_other, triton.cdiv(n_other, block))](
            torch.view_as_real(r_in),
            torch.view_as_real(out),
            dim,
            n_other,
            int(lo_shift),
            int(hi_shift),
            keep,
            mix,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _state_density_fidelity_batch_kernel(
    states_ptr,
    rho_ptr,
    out_ptr,
    dim,
    BLOCK: tl.constexpr,
):
    """Fused GPU batched state-density fidelity F_b = Re(<psi_b|rho|psi_b>) in O(B * D^2)."""
    b = tl.program_id(0).to(tl.int64)
    s_base = b * dim
    acc = tl.zeros((BLOCK,), dtype=states_ptr.dtype.element_ty)

    for i in range(dim):
        pir = tl.load(states_ptr + 2 * (s_base + i))
        pii = tl.load(states_ptr + 2 * (s_base + i) + 1)
        row_base = i * dim
        row_re = tl.zeros((BLOCK,), dtype=states_ptr.dtype.element_ty)
        row_im = tl.zeros((BLOCK,), dtype=states_ptr.dtype.element_ty)
        for tile in range(tl.cdiv(dim, BLOCK)):
            j = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            active = j < dim
            rr = tl.load(rho_ptr + 2 * (row_base + j), active, 0.0)
            ri = tl.load(rho_ptr + 2 * (row_base + j) + 1, active, 0.0)
            pjr = tl.load(states_ptr + 2 * (s_base + j), active, 0.0)
            pji = tl.load(states_ptr + 2 * (s_base + j) + 1, active, 0.0)
            row_re += rr * pjr - ri * pji
            row_im += rr * pji + ri * pjr
        acc += pir * row_re + pii * row_im

    tl.store(out_ptr + b, tl.sum(acc, axis=0))


def launch_state_density_fidelity_batch(states, rho):
    """Compute F_b = Re(<psi_b|rho|psi_b>) for batched pure states (B, D) and Hermitian rho (D,
    D).
    """
    from contextlib import nullcontext

    if not isinstance(states, torch.Tensor) or not isinstance(rho, torch.Tensor):
        raise ValueError("launch_state_density_fidelity_batch requires torch.Tensor inputs.")
    if not states.is_complex() or not rho.is_complex():
        raise ValueError("launch_state_density_fidelity_batch requires complex tensors.")
    if (
        states.ndim != 2
        or rho.ndim != 2
        or rho.shape[0] != rho.shape[1]
        or states.shape[1] != rho.shape[0]
    ):
        raise ValueError("Expected states(B, D) and square rho(D, D) with matching D.")
    if states.device != rho.device or states.dtype != rho.dtype:
        raise ValueError("states and rho must share device and dtype.")

    batch, dim = int(states.shape[0]), int(states.shape[1])
    if batch == 0 or dim == 0:
        return torch.empty((batch,), device=states.device, dtype=states.real.dtype)

    s_in = states.resolve_conj().resolve_neg().contiguous()
    r_in = rho.resolve_conj().resolve_neg().contiguous()

    use_triton = s_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        rp = torch.matmul(s_in, r_in.T)
        return torch.sum((s_in.conj() * rp).real, dim=-1)

    out = torch.empty((batch,), device=s_in.device, dtype=s_in.real.dtype)
    block = 64 if dim <= 64 else 128
    with torch.cuda.device(s_in.device) if s_in.is_cuda else nullcontext():
        _state_density_fidelity_batch_kernel[(batch,)](
            torch.view_as_real(s_in),
            torch.view_as_real(r_in),
            out,
            dim,
            BLOCK=block,
            num_warps=4,
        )
    return out


@triton.jit
def _apply_gad_density_1q_kernel(
    rho_ptr,
    out_ptr,
    dim,
    half_dim,
    bit_shift,
    c00,
    c01,
    c10,
    c11,
    sqrt_1mg,
    BLOCK: tl.constexpr,
):
    """Fused GPU exact finite-temperature 1-qubit Generalized Amplitude Damping (GAD) in O(4^n)."""
    r_idx = tl.program_id(0).to(tl.int64)
    c_tile = tl.program_id(1).to(tl.int64)
    c_idx = c_tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    active = c_idx < half_dim

    mask = tl.full((), 1, tl.int64) << bit_shift
    low_mask = mask - 1
    r0 = ((r_idx & ~low_mask) << 1) | (r_idx & low_mask)
    r1 = r0 | mask
    c0 = ((c_idx & ~low_mask) << 1) | (c_idx & low_mask)
    c1 = c0 | mask

    o00 = 2 * (r0 * dim + c0)
    o01 = 2 * (r0 * dim + c1)
    o10 = 2 * (r1 * dim + c0)
    o11 = 2 * (r1 * dim + c1)

    ar = tl.load(rho_ptr + o00, active, 0.0)
    ai = tl.load(rho_ptr + o00 + 1, active, 0.0)
    br = tl.load(rho_ptr + o01, active, 0.0)
    bi = tl.load(rho_ptr + o01 + 1, active, 0.0)
    cr = tl.load(rho_ptr + o10, active, 0.0)
    ci = tl.load(rho_ptr + o10 + 1, active, 0.0)
    dr = tl.load(rho_ptr + o11, active, 0.0)
    di = tl.load(rho_ptr + o11 + 1, active, 0.0)

    tl.store(out_ptr + o00, c00 * ar + c01 * dr, active)
    tl.store(out_ptr + o00 + 1, c00 * ai + c01 * di, active)
    tl.store(out_ptr + o11, c10 * ar + c11 * dr, active)
    tl.store(out_ptr + o11 + 1, c10 * ai + c11 * di, active)
    tl.store(out_ptr + o01, sqrt_1mg * br, active)
    tl.store(out_ptr + o01 + 1, sqrt_1mg * bi, active)
    tl.store(out_ptr + o10, sqrt_1mg * cr, active)
    tl.store(out_ptr + o10 + 1, sqrt_1mg * ci, active)


def launch_generalized_amplitude_damping_density_1q(
    rho, bit_shift: int, gamma: float, p_excited: float
):
    """Apply exact finite-temperature 1-qubit Generalized Amplitude Damping (GAD) on GPU (Triton)
    or CPU.
    """
    import math
    from contextlib import nullcontext

    if (
        not isinstance(rho, torch.Tensor)
        or not rho.is_complex()
        or rho.ndim != 2
        or rho.shape[0] != rho.shape[1]
    ):
        raise ValueError(
            "launch_generalized_amplitude_damping_density_1q requires a square 2D "
            "complex torch.Tensor."
        )
    dim = int(rho.shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"rho dimension must be a power of two >= 2; got {dim}.")
    if (
        isinstance(bit_shift, bool)
        or not isinstance(bit_shift, int)
        or bit_shift < 0
        or (1 << bit_shift) >= dim
    ):
        raise ValueError(f"bit_shift={bit_shift} out of range for dim={dim}.")
    g_val = float(gamma)
    p_ex = float(p_excited)
    if not math.isfinite(g_val) or g_val < 0.0 or g_val > 1.0:
        raise ValueError(f"gamma must be finite in [0.0, 1.0]; got {gamma!r}.")
    if not math.isfinite(p_ex) or p_ex < 0.0 or p_ex > 1.0:
        raise ValueError(f"p_excited must be finite in [0.0, 1.0]; got {p_excited!r}.")

    r_in = rho.resolve_conj().resolve_neg().contiguous()
    if g_val == 0.0:
        return r_in.clone()

    c00 = 1.0 - g_val * p_ex
    c01 = g_val * (1.0 - p_ex)
    c10 = g_val * p_ex
    c11 = 1.0 - g_val * (1.0 - p_ex)
    sqrt_1mg = math.sqrt(1.0 - g_val)
    half_dim = dim >> 1

    use_triton = r_in.is_cuda or bool(
        getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
    )
    if not use_triton:
        n_q = dim.bit_length() - 1
        q_axis = n_q - 1 - bit_shift
        t = r_in.reshape((2,) * (2 * n_q)).clone()
        perm = (
            [q_axis, n_q + q_axis]
            + [i for i in range(n_q) if i != q_axis]
            + [n_q + i for i in range(n_q) if i != q_axis]
        )
        inv_perm = [0] * (2 * n_q)
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        tp = t.permute(perm)
        a, b, c, d = tp[0, 0].clone(), tp[0, 1].clone(), tp[1, 0].clone(), tp[1, 1].clone()
        tp[0, 0] = c00 * a + c01 * d
        tp[1, 1] = c10 * a + c11 * d
        tp[0, 1] = sqrt_1mg * b
        tp[1, 0] = sqrt_1mg * c
        return tp.permute(inv_perm).reshape(dim, dim).contiguous()

    out = torch.empty_like(r_in)
    block = 128
    with torch.cuda.device(r_in.device) if r_in.is_cuda else nullcontext():
        _apply_gad_density_1q_kernel[(half_dim, triton.cdiv(half_dim, block))](
            torch.view_as_real(r_in),
            torch.view_as_real(out),
            dim,
            half_dim,
            int(bit_shift),
            c00,
            c01,
            c10,
            c11,
            sqrt_1mg,
            BLOCK=block,
            num_warps=4,
        )
    return out


def launch_gate_tape(
    state: "torch.Tensor",
    arities: "Sequence[int] | np.ndarray",
    qubits: "Sequence[Sequence[int]] | np.ndarray",
    matrices: "Sequence[torch.Tensor] | torch.Tensor",
    offsets: "Sequence[int] | np.ndarray | None" = None,
) -> "torch.Tensor":
    """Execute a fused sequence of 1Q/2Q/3Q/4Q gates on GPU via Triton kernels.

    Eliminates intermediate host round-trips by dispatching each gate directly
    to Triton GPU kernels (`launch_gate` / `launch_fused_batched_2q`) on the
    target device tensor.
    """
    import torch

    if not isinstance(state, torch.Tensor) or not state.is_complex():
        raise ValueError("launch_gate_tape requires a complex torch.Tensor state.")
    dim = int(state.shape[-1])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError("launch_gate_tape requires power-of-two last dimension >= 2.")
    width = dim.bit_length() - 1

    ar_list = [int(a) for a in arities]
    out = state
    for g, ar in enumerate(ar_list):
        if ar < 1 or ar > 4 or ar > width:
            raise ValueError(f"launch_gate_tape invalid gate arity {ar} for {width} qubits.")
        wires = tuple(int(qubits[g][k]) for k in range(ar))
        g_dim = 1 << ar
        if offsets is not None and hasattr(matrices, "ndim") and matrices.ndim == 1:
            off = int(offsets[g])
            raw_m = matrices[off : off + g_dim * g_dim]
            mat = (
                raw_m.to(device=out.device, dtype=out.dtype)
                if isinstance(raw_m, torch.Tensor)
                else torch.as_tensor(raw_m, dtype=out.dtype, device=out.device)
            ).reshape(g_dim, g_dim)
        else:
            mat = matrices[g]
            if not isinstance(mat, torch.Tensor):
                mat = torch.as_tensor(mat, dtype=out.dtype, device=out.device)
            elif mat.device != out.device or mat.dtype != out.dtype:
                mat = mat.to(device=out.device, dtype=out.dtype)
            mat = mat.reshape(g_dim, g_dim)
        if ar == 2 and out.ndim > 1:
            out = launch_fused_batched_2q(out, mat, wires, width)
        else:
            out = launch_gate(out, mat, wires, width)
    return out


@triton.jit
def _adjoint_1q_vjp_kernel(
    sr_ptr,
    si_ptr,
    cr_ptr,
    ci_ptr,
    mat_ptr,
    partial_ptr,
    half_dim,
    bit_shift,
    op_type,
    is_last,
    grid_n,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1).to(tl.int64)
    k = pid * BLOCK + tl.arange(0, BLOCK)
    mask = k < half_dim
    low_mask = (1 << bit_shift) - 1
    base_i0 = ((k >> bit_shift) << (bit_shift + 1)) | (k & low_mask)
    row_off = row * (2 * half_dim)
    i0 = row_off + base_i0
    i1 = row_off + (base_i0 | (1 << bit_shift))

    s0r = tl.load(sr_ptr + i0, mask=mask, other=0.0)
    s0i = tl.load(si_ptr + i0, mask=mask, other=0.0)
    s1r = tl.load(sr_ptr + i1, mask=mask, other=0.0)
    s1i = tl.load(si_ptr + i1, mask=mask, other=0.0)

    c0r = tl.load(cr_ptr + i0, mask=mask, other=0.0)
    c0i = tl.load(ci_ptr + i0, mask=mask, other=0.0)
    c1r = tl.load(cr_ptr + i1, mask=mask, other=0.0)
    c1i = tl.load(ci_ptr + i1, mask=mask, other=0.0)

    acc = tl.zeros([BLOCK], dtype=tl.float64)
    if op_type == 1:
        acc = (c0r * s0i - c0i * s0r) - (c1r * s1i - c1i * s1r)
    elif op_type == 2:
        acc = (c0r * s1i - c0i * s1r) + (c1r * s0i - c1i * s0r)
    elif op_type == 3:
        acc = (c1r * s0r + c1i * s0i) - (c0r * s1r + c0i * s1i)
    elif op_type == 4:
        acc = -2.0 * (c1r * s1i - c1i * s1r)
    acc = tl.where(mask, acc, 0.0)
    if op_type > 0:
        tl.store(partial_ptr + row * grid_n + pid, tl.sum(acc, axis=0))

    if is_last == 0:
        u00r = tl.load(mat_ptr + 0)
        u00i = tl.load(mat_ptr + 1)
        u01r = tl.load(mat_ptr + 2)
        u01i = tl.load(mat_ptr + 3)
        u10r = tl.load(mat_ptr + 4)
        u10i = tl.load(mat_ptr + 5)
        u11r = tl.load(mat_ptr + 6)
        u11i = tl.load(mat_ptr + 7)
        ns0r = u00r * s0r - u00i * s0i + u01r * s1r - u01i * s1i
        ns0i = u00r * s0i + u00i * s0r + u01r * s1i + u01i * s1r
        ns1r = u10r * s0r - u10i * s0i + u11r * s1r - u11i * s1i
        ns1i = u10r * s0i + u10i * s0r + u11r * s1i + u11i * s1r
        nc0r = u00r * c0r - u00i * c0i + u01r * c1r - u01i * c1i
        nc0i = u00r * c0i + u00i * c0r + u01r * c1i + u01i * c1r
        nc1r = u10r * c0r - u10i * c0i + u11r * c1r - u11i * c1i
        nc1i = u10r * c0i + u10i * c0r + u11r * c1i + u11i * c1r
        tl.store(sr_ptr + i0, ns0r, mask=mask)
        tl.store(si_ptr + i0, ns0i, mask=mask)
        tl.store(sr_ptr + i1, ns1r, mask=mask)
        tl.store(si_ptr + i1, ns1i, mask=mask)
        tl.store(cr_ptr + i0, nc0r, mask=mask)
        tl.store(ci_ptr + i0, nc0i, mask=mask)
        tl.store(cr_ptr + i1, nc1r, mask=mask)
        tl.store(ci_ptr + i1, nc1i, mask=mask)


def launch_adjoint_vjp_tape(
    state: "torch.Tensor",
    costate: "torch.Tensor",
    op_types: "Sequence[int] | np.ndarray",
    arities: "Sequence[int] | np.ndarray",
    qubits: "Sequence[Sequence[int]] | np.ndarray",
    inv_matrices: "Sequence[torch.Tensor] | torch.Tensor",
    offsets: "Sequence[int] | np.ndarray | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """GPU Triton fused reverse-mode adjoint VJP tape engine.

    Matches C99 `adjoint_vjp_tape` semantics for op_types 0..6:
      0=non-diff, 1=rz, 2=rx, 3=ry, 4=p, 5=cx, 6=cz.
    Returns `(state_out, costate_out, out_grads)` with `out_grads` of shape `(rows, G)`.
    """
    import torch

    if (
        not isinstance(state, torch.Tensor)
        or not isinstance(costate, torch.Tensor)
        or state.ndim != 2
        or costate.shape != state.shape
        or not state.is_complex()
        or not costate.is_complex()
    ):
        raise ValueError(
            "launch_adjoint_vjp_tape requires matching 2D complex torch.Tensors (rows, 2^n)."
        )
    rows, dim = int(state.shape[0]), int(state.shape[1])
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError("launch_adjoint_vjp_tape requires power-of-two state dimension >= 2.")
    width = dim.bit_length() - 1
    half_dim = dim >> 1

    ty_list = [int(t) for t in op_types]
    ar_list = [int(a) for a in arities]
    n_gates = len(ty_list)
    if len(ar_list) != n_gates:
        raise ValueError("launch_adjoint_vjp_tape op_types and arities length mismatch.")

    dev = state.device
    s_work = state.to(dtype=torch.complex128).clone().contiguous()
    c_work = costate.to(dtype=torch.complex128).clone().contiguous()
    out_grads = torch.zeros((rows, n_gates), dtype=torch.float64, device=dev)
    if rows == 0:
        return s_work.to(dtype=state.dtype), c_work.to(dtype=costate.dtype), out_grads

    block = min(1024, max(64, 1 << (half_dim - 1).bit_length()))
    grid_n = (half_dim + block - 1) // block
    partial = torch.empty((rows, grid_n), dtype=torch.float64, device=dev)

    for g in range(n_gates - 1, -1, -1):
        ty = ty_list[g]
        ar = ar_list[g]
        is_last = 1 if g == 0 else 0
        g_dim = 1 << ar
        if offsets is not None and hasattr(inv_matrices, "ndim") and inv_matrices.ndim == 1:
            off = int(offsets[g])
            mat = torch.as_tensor(
                inv_matrices[off : off + g_dim * g_dim], dtype=torch.complex128, device=dev
            ).reshape(g_dim, g_dim)
        else:
            mat = inv_matrices[g]
            if not isinstance(mat, torch.Tensor):
                mat = torch.as_tensor(mat, dtype=torch.complex128, device=dev)
            else:
                mat = mat.to(device=dev, dtype=torch.complex128)
            mat = mat.reshape(g_dim, g_dim)

        if ar == 1:
            q0 = int(qubits[g][0])
            bit_shift = width - 1 - q0
            mat_ri = torch.view_as_real(mat.contiguous()).reshape(-1)
            sr = s_work.real.contiguous()
            si = s_work.imag.contiguous()
            cr = c_work.real.contiguous()
            ci = c_work.imag.contiguous()
            with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
                _adjoint_1q_vjp_kernel[(rows, grid_n)](
                    sr,
                    si,
                    cr,
                    ci,
                    mat_ri,
                    partial,
                    half_dim,
                    bit_shift,
                    ty,
                    is_last,
                    grid_n,
                    BLOCK=block,
                    num_warps=4,
                )
            if ty > 0:
                out_grads[:, g] = partial.sum(dim=1)
            if is_last == 0:
                s_work = torch.complex(sr, si)
                c_work = torch.complex(cr, ci)
        elif ar == 2:
            if is_last == 0:
                wires = (int(qubits[g][0]), int(qubits[g][1]))
                s_work = launch_fused_batched_2q(s_work, mat, wires, width)
                c_work = launch_fused_batched_2q(c_work, mat, wires, width)
        else:
            raise ValueError(f"launch_adjoint_vjp_tape supports arity 1 or 2, got {ar}.")

    return s_work.to(dtype=state.dtype), c_work.to(dtype=costate.dtype), out_grads


@triton.jit
def _mps_apply_1q_site_kernel(
    site_re_ptr,
    site_im_ptr,
    chi_l,
    chi_r,
    u00r,
    u00i,
    u01r,
    u01i,
    u10r,
    u10i,
    u11r,
    u11i,
    BLOCK: tl.constexpr,
):
    """Apply a 2x2 unitary in-place to an MPS site tensor (chi_L, 2, chi_R)."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    total = chi_l * chi_r
    mask = idx < total
    a = idx // chi_r
    c = idx - a * chi_r
    off0 = (2 * a) * chi_r + c
    off1 = (2 * a + 1) * chi_r + c

    s0r = tl.load(site_re_ptr + off0, mask=mask, other=0.0)
    s0i = tl.load(site_im_ptr + off0, mask=mask, other=0.0)
    s1r = tl.load(site_re_ptr + off1, mask=mask, other=0.0)
    s1i = tl.load(site_im_ptr + off1, mask=mask, other=0.0)

    n0r = (u00r * s0r - u00i * s0i) + (u01r * s1r - u01i * s1i)
    n0i = (u00r * s0i + u00i * s0r) + (u01r * s1i + u01i * s1r)
    n1r = (u10r * s0r - u10i * s0i) + (u11r * s1r - u11i * s1i)
    n1i = (u10r * s0i + u10i * s0r) + (u11r * s1i + u11i * s1r)

    tl.store(site_re_ptr + off0, n0r, mask=mask)
    tl.store(site_im_ptr + off0, n0i, mask=mask)
    tl.store(site_re_ptr + off1, n1r, mask=mask)
    tl.store(site_im_ptr + off1, n1i, mask=mask)


def launch_mps_apply_1q_site(site, matrix):
    """Launch fused Triton GPU 1-qubit MPS site contraction on (chi_L, 2, chi_R) tensors."""
    import torch

    if not isinstance(site, torch.Tensor):
        raise TypeError("launch_mps_apply_1q_site requires a torch.Tensor site.")
    if site.ndim != 3 or site.shape[1] != 2:
        raise ValueError(f"Expected MPS site shape (chi_L, 2, chi_R), got {tuple(site.shape)}.")
    chi_l, _, chi_r = int(site.shape[0]), int(site.shape[1]), int(site.shape[2])
    if chi_l == 0 or chi_r == 0:
        return site
    mat_t = (
        matrix
        if isinstance(matrix, torch.Tensor)
        else torch.as_tensor(matrix, dtype=torch.complex128)
    )
    m_cpu = mat_t.detach().to(device="cpu", dtype=torch.complex128).reshape(2, 2)
    u00r, u00i = float(m_cpu[0, 0].real), float(m_cpu[0, 0].imag)
    u01r, u01i = float(m_cpu[0, 1].real), float(m_cpu[0, 1].imag)
    u10r, u10i = float(m_cpu[1, 0].real), float(m_cpu[1, 0].imag)
    u11r, u11i = float(m_cpu[1, 1].real), float(m_cpu[1, 1].imag)

    work = site.to(dtype=torch.complex128).contiguous()
    sr = work.real.contiguous()
    si = work.imag.contiguous()
    total = chi_l * chi_r
    block = 256 if total >= 256 else 64
    dev = site.device
    grid_n = (total + block - 1) // block
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        _mps_apply_1q_site_kernel[(grid_n,)](
            sr,
            si,
            chi_l,
            chi_r,
            u00r,
            u00i,
            u01r,
            u01i,
            u10r,
            u10i,
            u11r,
            u11i,
            BLOCK=block,
            num_warps=4,
        )
    return torch.complex(sr, si).to(dtype=site.dtype)


@triton.jit
def _mps_contract_2q_gate_kernel(
    lr_ptr,
    li_ptr,
    rr_ptr,
    ri_ptr,
    mr_ptr,
    mi_ptr,
    or_ptr,
    oi_ptr,
    chi_l,
    chi_m,
    chi_r,
    BLOCK_C: tl.constexpr,
):
    """Fused 2-site MPS contraction + 4x4 gate directly into (2*chi_L, 2*chi_R) SVD layout."""
    a = tl.program_id(0)
    c_blk = tl.program_id(1)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < chi_r

    b00r = tl.zeros((BLOCK_C,), dtype=tl.float64)
    b00i = tl.zeros((BLOCK_C,), dtype=tl.float64)
    b01r = tl.zeros((BLOCK_C,), dtype=tl.float64)
    b01i = tl.zeros((BLOCK_C,), dtype=tl.float64)
    b10r = tl.zeros((BLOCK_C,), dtype=tl.float64)
    b10i = tl.zeros((BLOCK_C,), dtype=tl.float64)
    b11r = tl.zeros((BLOCK_C,), dtype=tl.float64)
    b11i = tl.zeros((BLOCK_C,), dtype=tl.float64)

    l0_base = (2 * a) * chi_m
    l1_base = (2 * a + 1) * chi_m

    b = 0
    while b < chi_m:
        l0r = tl.load(lr_ptr + l0_base + b)
        l0i = tl.load(li_ptr + l0_base + b)
        l1r = tl.load(lr_ptr + l1_base + b)
        l1i = tl.load(li_ptr + l1_base + b)

        r0_off = (2 * b) * chi_r + c
        r1_off = (2 * b + 1) * chi_r + c
        r0r = tl.load(rr_ptr + r0_off, mask=mask, other=0.0)
        r0i = tl.load(ri_ptr + r0_off, mask=mask, other=0.0)
        r1r = tl.load(rr_ptr + r1_off, mask=mask, other=0.0)
        r1i = tl.load(ri_ptr + r1_off, mask=mask, other=0.0)

        b00r += l0r * r0r - l0i * r0i
        b00i += l0r * r0i + l0i * r0r
        b01r += l0r * r1r - l0i * r1i
        b01i += l0r * r1i + l0i * r1r
        b10r += l1r * r0r - l1i * r0i
        b10i += l1r * r0i + l1i * r0r
        b11r += l1r * r1r - l1i * r1i
        b11i += l1r * r1i + l1i * r1r
        b += 1

    out_cols = 2 * chi_r
    for uv in range(0, 4):
        u = uv // 2
        v = uv - 2 * u
        m0r = tl.load(mr_ptr + uv * 4 + 0)
        m0i = tl.load(mi_ptr + uv * 4 + 0)
        m1r = tl.load(mr_ptr + uv * 4 + 1)
        m1i = tl.load(mi_ptr + uv * 4 + 1)
        m2r = tl.load(mr_ptr + uv * 4 + 2)
        m2i = tl.load(mi_ptr + uv * 4 + 2)
        m3r = tl.load(mr_ptr + uv * 4 + 3)
        m3i = tl.load(mi_ptr + uv * 4 + 3)

        acc_r = (
            (m0r * b00r - m0i * b00i)
            + (m1r * b01r - m1i * b01i)
            + (m2r * b10r - m2i * b10i)
            + (m3r * b11r - m3i * b11i)
        )
        acc_i = (
            (m0r * b00i + m0i * b00r)
            + (m1r * b01i + m1i * b01r)
            + (m2r * b10i + m2i * b10r)
            + (m3r * b11i + m3i * b11r)
        )
        o_off = (2 * a + u) * out_cols + v * chi_r + c
        tl.store(or_ptr + o_off, acc_r, mask=mask)
        tl.store(oi_ptr + o_off, acc_i, mask=mask)


def launch_mps_contract_2q_gate(left, right, matrix):
    "Launch fused Triton GPU 2-site MPS contraction + 4x4 gate directly into (2*chi_L, 2*chi_R)."
    import torch

    if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
        raise TypeError("launch_mps_contract_2q_gate requires torch.Tensor left and right sites.")
    if left.ndim != 3 or left.shape[1] != 2 or right.ndim != 3 or right.shape[1] != 2:
        raise ValueError("Expected MPS sites of shape (chi_L, 2, chi_M) and (chi_M, 2, chi_R).")
    chi_l, _, chi_m = int(left.shape[0]), int(left.shape[1]), int(left.shape[2])
    chi_r = int(right.shape[2])
    if int(right.shape[0]) != chi_m:
        raise ValueError("MPS bond dimensions must match between left and right sites.")
    if chi_l == 0 or chi_r == 0:
        return torch.empty((2 * chi_l, 2 * chi_r), dtype=left.dtype, device=left.device)

    l_c = left.to(dtype=torch.complex128).contiguous()
    r_c = right.to(dtype=torch.complex128).contiguous()
    m_t = (
        matrix
        if isinstance(matrix, torch.Tensor)
        else torch.as_tensor(matrix, dtype=torch.complex128)
    )
    m_c = m_t.to(device=left.device, dtype=torch.complex128).reshape(4, 4).contiguous()

    lr, li = l_c.real.contiguous(), l_c.imag.contiguous()
    rr, ri = r_c.real.contiguous(), r_c.imag.contiguous()
    mr, mi = m_c.real.contiguous(), m_c.imag.contiguous()
    or_t = torch.empty((2 * chi_l, 2 * chi_r), dtype=torch.float64, device=left.device)
    oi_t = torch.empty((2 * chi_l, 2 * chi_r), dtype=torch.float64, device=left.device)

    dev = left.device
    block_c = 64 if chi_r <= 64 else 128
    grid = (chi_l, (chi_r + block_c - 1) // block_c)
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        _mps_contract_2q_gate_kernel[grid](
            lr,
            li,
            rr,
            ri,
            mr,
            mi,
            or_t,
            oi_t,
            chi_l,
            chi_m,
            chi_r,
            BLOCK_C=block_c,
            num_warps=4,
        )
    return torch.complex(or_t, oi_t).to(dtype=left.dtype)


@triton.jit
def _mps_transfer_step_kernel(
    er_ptr,
    ei_ptr,
    sr_ptr,
    si_ptr,
    or_ptr,
    oi_ptr,
    chi_l,
    chi_r,
    s_idx,
    t_idx,
    coeff_re,
    coeff_im,
    accumulate,
    BLOCK_C: tl.constexpr,
):
    """Compute one Pauli term coeff * A_s^H @ E @ A_t for MPS transfer matrix on GPU."""
    c = tl.program_id(0)
    cp_blk = tl.program_id(1)
    cp = cp_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cp < chi_r

    acc_r = tl.zeros((BLOCK_C,), dtype=tl.float64)
    acc_i = tl.zeros((BLOCK_C,), dtype=tl.float64)
    stride_a = 2 * chi_r

    a = 0
    while a < chi_l:
        # w = coeff * conj(site[a, s_idx, c])
        s_off = a * stride_a + s_idx * chi_r + c
        br = tl.load(sr_ptr + s_off)
        bi = -tl.load(si_ptr + s_off)
        wr = coeff_re * br - coeff_im * bi
        wi = coeff_re * bi + coeff_im * br

        # tmp_a[cp] = sum_{ap} env[a, ap] * site[ap, t_idx, cp]
        tr = tl.zeros((BLOCK_C,), dtype=tl.float64)
        ti = tl.zeros((BLOCK_C,), dtype=tl.float64)
        e_base = a * chi_l
        ap = 0
        while ap < chi_l:
            er = tl.load(er_ptr + e_base + ap)
            ei = tl.load(ei_ptr + e_base + ap)
            t_off = ap * stride_a + t_idx * chi_r + cp
            str_v = tl.load(sr_ptr + t_off, mask=mask, other=0.0)
            sti_v = tl.load(si_ptr + t_off, mask=mask, other=0.0)
            tr += er * str_v - ei * sti_v
            ti += er * sti_v + ei * str_v
            ap += 1

        acc_r += wr * tr - wi * ti
        acc_i += wr * ti + wi * tr
        a += 1

    o_off = c * chi_r + cp
    if accumulate != 0:
        acc_r += tl.load(or_ptr + o_off, mask=mask, other=0.0)
        acc_i += tl.load(oi_ptr + o_off, mask=mask, other=0.0)
    tl.store(or_ptr + o_off, acc_r, mask=mask)
    tl.store(oi_ptr + o_off, acc_i, mask=mask)


_TRITON_PAULI_TERMS = {
    0: ((0, 0, 1.0, 0.0), (1, 1, 1.0, 0.0)),  # I
    1: ((0, 1, 1.0, 0.0), (1, 0, 1.0, 0.0)),  # X
    2: ((0, 1, 0.0, -1.0), (1, 0, 0.0, 1.0)),  # Y
    3: ((0, 0, 1.0, 0.0), (1, 1, -1.0, 0.0)),  # Z
    4: ((0, 0, 1.0, 0.0),),  # |0><0|
    5: ((1, 1, 1.0, 0.0),),  # |1><1|
}


def launch_mps_transfer_left(env, site, pauli_code: int):
    """Launch fused Triton GPU MPS Pauli transfer-matrix contraction E' = sum P_st A_s^H E A_t."""
    import torch

    if not isinstance(env, torch.Tensor) or not isinstance(site, torch.Tensor):
        raise TypeError("launch_mps_transfer_left requires torch.Tensor env and site.")
    if pauli_code not in _TRITON_PAULI_TERMS:
        raise ValueError(f"pauli_code must be in 0..5, got {pauli_code}.")
    chi_l, _, chi_r = int(site.shape[0]), int(site.shape[1]), int(site.shape[2])
    e_c = env.to(dtype=torch.complex128).contiguous()
    s_c = site.to(dtype=torch.complex128).contiguous()
    er, ei = e_c.real.contiguous(), e_c.imag.contiguous()
    sr, si = s_c.real.contiguous(), s_c.imag.contiguous()
    or_t = torch.zeros((chi_r, chi_r), dtype=torch.float64, device=site.device)
    oi_t = torch.zeros((chi_r, chi_r), dtype=torch.float64, device=site.device)

    dev = site.device
    block_c = 64 if chi_r <= 64 else 128
    grid = (chi_r, (chi_r + block_c - 1) // block_c)
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        for idx, (s_i, t_i, c_re, c_im) in enumerate(_TRITON_PAULI_TERMS[pauli_code]):
            _mps_transfer_step_kernel[grid](
                er,
                ei,
                sr,
                si,
                or_t,
                oi_t,
                chi_l,
                chi_r,
                s_i,
                t_i,
                c_re,
                c_im,
                1 if idx > 0 else 0,
                BLOCK_C=block_c,
                num_warps=4,
            )
    return torch.complex(or_t, oi_t).to(dtype=site.dtype)


@triton.jit
def _mps_transfer_right_step_kernel(
    er_ptr,
    ei_ptr,
    sr_ptr,
    si_ptr,
    or_ptr,
    oi_ptr,
    chi_l,
    chi_r,
    s_idx,
    t_idx,
    coeff_re,
    coeff_im,
    accumulate,
    BLOCK_A: tl.constexpr,
):
    """Compute one Pauli term coeff * A_t @ E @ A_s^H for right MPS environment on GPU."""
    a = tl.program_id(0)
    ap_blk = tl.program_id(1)
    ap = ap_blk * BLOCK_A + tl.arange(0, BLOCK_A)
    mask = ap < chi_l

    acc_r = tl.zeros((BLOCK_A,), dtype=tl.float64)
    acc_i = tl.zeros((BLOCK_A,), dtype=tl.float64)
    stride_a = 2 * chi_r

    cp = 0
    while cp < chi_r:
        # tmp_a[cp] = sum_c site[a, t_idx, c] * env[c, cp]
        tr = tl.full((), 0.0, tl.float64)
        ti = tl.full((), 0.0, tl.float64)
        t_base = a * stride_a + t_idx * chi_r
        c = 0
        while c < chi_r:
            sr = tl.load(sr_ptr + t_base + c)
            si = tl.load(si_ptr + t_base + c)
            er = tl.load(er_ptr + c * chi_r + cp)
            ei = tl.load(ei_ptr + c * chi_r + cp)
            tr += sr * er - si * ei
            ti += sr * ei + si * er
            c += 1
        # Multiply by coeff: w = coeff * tmp_a[cp]
        wr = coeff_re * tr - coeff_im * ti
        wi = coeff_re * ti + coeff_im * tr

        s_off = ap * stride_a + s_idx * chi_r + cp
        br = tl.load(sr_ptr + s_off, mask=mask, other=0.0)
        bi = -tl.load(si_ptr + s_off, mask=mask, other=0.0)
        acc_r += wr * br - wi * bi
        acc_i += wr * bi + wi * br
        cp += 1

    o_off = a * chi_l + ap
    if accumulate != 0:
        acc_r += tl.load(or_ptr + o_off, mask=mask, other=0.0)
        acc_i += tl.load(oi_ptr + o_off, mask=mask, other=0.0)
    tl.store(or_ptr + o_off, acc_r, mask=mask)
    tl.store(oi_ptr + o_off, acc_i, mask=mask)


def launch_mps_transfer_right(env, site, pauli_code: int):
    """Launch fused Triton GPU MPS right-environment Pauli transfer E' = sum P_st A_t E A_s^H."""
    import torch

    if not isinstance(env, torch.Tensor) or not isinstance(site, torch.Tensor):
        raise TypeError("launch_mps_transfer_right requires torch.Tensor env and site.")
    if pauli_code not in _TRITON_PAULI_TERMS:
        raise ValueError(f"pauli_code must be in 0..5, got {pauli_code}.")
    chi_l, _, chi_r = int(site.shape[0]), int(site.shape[1]), int(site.shape[2])
    e_c = env.to(dtype=torch.complex128).contiguous()
    s_c = site.to(dtype=torch.complex128).contiguous()
    er, ei = e_c.real.contiguous(), e_c.imag.contiguous()
    sr, si = s_c.real.contiguous(), s_c.imag.contiguous()
    or_t = torch.zeros((chi_l, chi_l), dtype=torch.float64, device=site.device)
    oi_t = torch.zeros((chi_l, chi_l), dtype=torch.float64, device=site.device)

    dev = site.device
    block_a = 64 if chi_l <= 64 else 128
    grid = (chi_l, (chi_l + block_a - 1) // block_a)
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        for idx, (s_i, t_i, c_re, c_im) in enumerate(_TRITON_PAULI_TERMS[pauli_code]):
            _mps_transfer_right_step_kernel[grid](
                er,
                ei,
                sr,
                si,
                or_t,
                oi_t,
                chi_l,
                chi_r,
                s_i,
                t_i,
                c_re,
                c_im,
                1 if idx > 0 else 0,
                BLOCK_A=block_a,
                num_warps=4,
            )
    return torch.complex(or_t, oi_t).to(dtype=site.dtype)


@triton.jit
def _apply_phase_table_kernel(
    sr_ptr,
    si_ptr,
    pr_ptr,
    pi_ptr,
    shifts_ptr,
    dim,
    k_qubits,
    BLOCK: tl.constexpr,
):
    """In-place GPU diagonal phase-table multiplication across 2^n state amplitudes."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < dim

    p_idx = tl.zeros((BLOCK,), dtype=tl.int64)
    for j in range(0, k_qubits):
        sh = tl.load(shifts_ptr + j)
        bit = (idx >> sh) & 1
        p_idx = (p_idx << 1) | bit

    ar = tl.load(sr_ptr + idx, mask=mask, other=0.0)
    ai = tl.load(si_ptr + idx, mask=mask, other=0.0)
    pr = tl.load(pr_ptr + p_idx, mask=mask, other=1.0)
    pi = tl.load(pi_ptr + p_idx, mask=mask, other=0.0)

    tl.store(sr_ptr + idx, ar * pr - ai * pi, mask=mask)
    tl.store(si_ptr + idx, ar * pi + ai * pr, mask=mask)


def launch_apply_phase_table(state, qubits, phases):
    """Launch fused Triton GPU diagonal phase-table multiplication across (rows, 2^n) states."""
    import torch

    if not isinstance(state, torch.Tensor):
        raise TypeError("launch_apply_phase_table requires a torch.Tensor state.")
    dim = int(state.shape[-1])
    n_qubits = dim.bit_length() - 1
    q_list = [int(q) for q in qubits]
    k_q = len(q_list)
    shifts = torch.tensor(
        [n_qubits - 1 - q for q in q_list], dtype=torch.int64, device=state.device
    )
    p_t = (
        phases
        if isinstance(phases, torch.Tensor)
        else torch.as_tensor(phases, dtype=torch.complex128)
    )
    p_c = p_t.to(device=state.device, dtype=torch.complex128).reshape(-1).contiguous()
    pr, pi = p_c.real.contiguous(), p_c.imag.contiguous()

    work = state.to(dtype=torch.complex128).reshape(-1, dim).clone().contiguous()
    rows = int(work.shape[0])
    dev = state.device
    block = 256 if dim >= 256 else 64
    grid = ((dim + block - 1) // block,)
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        for r in range(rows):
            sr = work[r].real.contiguous()
            si = work[r].imag.contiguous()
            _apply_phase_table_kernel[grid](
                sr, si, pr, pi, shifts, dim, k_q, BLOCK=block, num_warps=4
            )
            work[r] = torch.complex(sr, si)
    return work.reshape(state.shape).to(dtype=state.dtype)


@triton.jit
def _mps_overlap_step_kernel(
    er_ptr,
    ei_ptr,
    ar_ptr,
    ai_ptr,
    br_ptr,
    bi_ptr,
    or_ptr,
    oi_ptr,
    al,
    ar,
    bl,
    br,
    BLOCK_BR: tl.constexpr,
):
    """
    Fused GPU MPS overlap transfer E'[aR, bR] = sum_{s, aL, bL} conj(A[aL, s, aR]) * E[aL, bL] *
    B[bL, s, bR].
    """
    a_r = tl.program_id(0)
    br_blk = tl.program_id(1)
    b_r = br_blk * BLOCK_BR + tl.arange(0, BLOCK_BR)
    mask = b_r < br

    acc_r = tl.zeros((BLOCK_BR,), dtype=tl.float64)
    acc_i = tl.zeros((BLOCK_BR,), dtype=tl.float64)
    a_stride = 2 * ar
    b_stride = 2 * br

    for s in range(0, 2):
        a_l = 0
        while a_l < al:
            a_off = a_l * a_stride + s * ar + a_r
            wr = tl.load(ar_ptr + a_off)
            wi = -tl.load(ai_ptr + a_off)
            b_l = 0
            while b_l < bl:
                e_off = a_l * bl + b_l
                er = tl.load(er_ptr + e_off)
                ei = tl.load(ei_ptr + e_off)
                # m = conj(A) * E
                mr = wr * er - wi * ei
                mi = wr * ei + wi * er
                b_off = b_l * b_stride + s * br + b_r
                b_re = tl.load(br_ptr + b_off, mask=mask, other=0.0)
                b_im = tl.load(bi_ptr + b_off, mask=mask, other=0.0)
                acc_r += mr * b_re - mi * b_im
                acc_i += mr * b_im + mi * b_re
                b_l += 1
            a_l += 1

    o_off = a_r * br + b_r
    tl.store(or_ptr + o_off, acc_r, mask=mask)
    tl.store(oi_ptr + o_off, acc_i, mask=mask)


def launch_mps_overlap(sites_a, sites_b):
    """Launch fused Triton GPU MPS-MPS exact overlap <phi | psi> across N sites."""
    import torch

    if len(sites_a) == 0 or len(sites_a) != len(sites_b):
        raise ValueError("launch_mps_overlap requires two non-empty sequences of equal length.")
    dev = sites_a[0].device
    er = torch.ones((1, 1), dtype=torch.float64, device=dev)
    ei = torch.zeros((1, 1), dtype=torch.float64, device=dev)

    for sa, sb in zip(sites_a, sites_b, strict=True):
        if not isinstance(sa, torch.Tensor) or not isinstance(sb, torch.Tensor):
            raise TypeError("launch_mps_overlap requires torch.Tensor MPS sites.")
        a_c = sa.to(device=dev, dtype=torch.complex128).contiguous()
        b_c = sb.to(device=dev, dtype=torch.complex128).contiguous()
        al, _, ar = int(a_c.shape[0]), int(a_c.shape[1]), int(a_c.shape[2])
        bl, _, br = int(b_c.shape[0]), int(b_c.shape[1]), int(b_c.shape[2])
        ar_t, ai_t = a_c.real.contiguous(), a_c.imag.contiguous()
        br_t, bi_t = b_c.real.contiguous(), b_c.imag.contiguous()
        or_t = torch.empty((ar, br), dtype=torch.float64, device=dev)
        oi_t = torch.empty((ar, br), dtype=torch.float64, device=dev)
        block_br = 64 if br <= 64 else 128
        grid = (ar, (br + block_br - 1) // block_br)
        with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
            _mps_overlap_step_kernel[grid](
                er,
                ei,
                ar_t,
                ai_t,
                br_t,
                bi_t,
                or_t,
                oi_t,
                al,
                ar,
                bl,
                br,
                BLOCK_BR=block_br,
                num_warps=4,
            )
        er, ei = or_t, oi_t
    return torch.complex(er[0, 0], ei[0, 0]).to(dtype=sites_a[0].dtype)


def launch_mps_pauli_expectation_batch(sites, codes, starts, stops):
    """Launch Triton GPU multi-term Pauli expectation batch with shared identity environments."""
    import torch

    n_sites = len(sites)
    if n_sites == 0:
        raise ValueError("launch_mps_pauli_expectation_batch requires at least 1 MPS site.")
    dev = sites[0].device
    sites_c = [s.to(device=dev, dtype=torch.complex128).contiguous() for s in sites]
    codes_t = (
        codes if isinstance(codes, torch.Tensor) else torch.as_tensor(codes, dtype=torch.int32)
    )
    starts_t = (
        starts if isinstance(starts, torch.Tensor) else torch.as_tensor(starts, dtype=torch.int32)
    )
    stops_t = (
        stops if isinstance(stops, torch.Tensor) else torch.as_tensor(stops, dtype=torch.int32)
    )
    codes_cpu = codes_t.to(device="cpu", dtype=torch.int32).tolist()
    starts_cpu = starts_t.to(device="cpu", dtype=torch.int32).tolist()
    stops_cpu = stops_t.to(device="cpu", dtype=torch.int32).tolist()

    n_words = len(starts_cpu)
    if n_words == 0:
        return torch.empty((0,), dtype=torch.float64, device=dev)

    max_start = max(starts_cpu)
    min_stop = min(stops_cpu)
    unit = torch.ones((1, 1), dtype=torch.complex128, device=dev)

    left_envs = {0: unit}
    env = unit
    for i in range(max_start):
        env = launch_mps_transfer_left(env, sites_c[i], 0)
        left_envs[i + 1] = env

    right_envs = {n_sites: unit}
    env = unit
    for i in range(n_sites - 1, min_stop - 1, -1):
        env = launch_mps_transfer_right(env, sites_c[i], 0)
        right_envs[i] = env

    out = torch.empty((n_words,), dtype=torch.float64, device=dev)
    for m in range(n_words):
        s0 = starts_cpu[m]
        s1 = stops_cpu[m]
        row = codes_cpu[m]
        cur = left_envs[s0]
        for j in range(s0, s1):
            cur = launch_mps_transfer_left(cur, sites_c[j], int(row[j]))
        r_env = right_envs[s1]
        out[m] = torch.sum(cur * r_env.T).real
    return out


def launch_mps_local_expectation(sites_a, sites_b, site_a: int, site_b: int, op_matrix):
    """Launch GPU exact <bra | O_{wires} | ket> for 1-site or adjacent 2-site operators."""
    import torch

    n_sites = len(sites_a)
    if n_sites == 0 or n_sites != len(sites_b):
        raise ValueError(
            "launch_mps_local_expectation requires two non-empty MPS sequences of equal length."
        )
    dev = sites_a[0].device
    op_t = (
        op_matrix
        if isinstance(op_matrix, torch.Tensor)
        else torch.as_tensor(op_matrix, dtype=torch.complex128)
    )
    op_c = op_t.to(device=dev, dtype=torch.complex128).contiguous()
    if site_b < 0:
        ket_mod = [s.to(device=dev, dtype=torch.complex128) for s in sites_b]
        ket_mod[site_a] = launch_mps_apply_1q_site(ket_mod[site_a], op_c)
        return launch_mps_overlap(sites_a, ket_mod)
    if site_b != site_a + 1:
        raise ValueError("For 2-site operator, site_b must equal site_a + 1.")
    # Exact left sweep via _mps_overlap_step_kernel up to site_a
    er = torch.ones((1, 1), dtype=torch.float64, device=dev)
    ei = torch.zeros((1, 1), dtype=torch.float64, device=dev)
    for idx in range(site_a):
        a_c = sites_a[idx].to(device=dev, dtype=torch.complex128).contiguous()
        b_c = sites_b[idx].to(device=dev, dtype=torch.complex128).contiguous()
        al, _, ar = int(a_c.shape[0]), int(a_c.shape[1]), int(a_c.shape[2])
        bl, _, br = int(b_c.shape[0]), int(b_c.shape[1]), int(b_c.shape[2])
        or_t = torch.empty((ar, br), dtype=torch.float64, device=dev)
        oi_t = torch.empty((ar, br), dtype=torch.float64, device=dev)
        blk = 64 if br <= 64 else 128
        with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
            _mps_overlap_step_kernel[(ar, (br + blk - 1) // blk)](
                er,
                ei,
                a_c.real.contiguous(),
                a_c.imag.contiguous(),
                b_c.real.contiguous(),
                b_c.imag.contiguous(),
                or_t,
                oi_t,
                al,
                ar,
                bl,
                br,
                BLOCK_BR=blk,
                num_warps=4,
            )
        er, ei = or_t, oi_t
    env = torch.complex(er, ei)
    # Fused 2-site GPU contraction for ket block with 4x4 operator
    a0 = sites_a[site_a].to(device=dev, dtype=torch.complex128).contiguous()
    a1 = sites_a[site_b].to(device=dev, dtype=torch.complex128).contiguous()
    b0 = sites_b[site_a].to(device=dev, dtype=torch.complex128).contiguous()
    b1 = sites_b[site_b].to(device=dev, dtype=torch.complex128).contiguous()
    ket_op = launch_mps_contract_2q_gate(b0, b1, op_c).reshape(b0.shape[0], 2, 2, b1.shape[2])
    bra_blk = torch.einsum("asb,btc->astc", a0.conj(), a1.conj())
    env = torch.einsum("ac,auvb,cuvd->bd", env, bra_blk, ket_op)
    er, ei = env.real.contiguous(), env.imag.contiguous()
    for idx in range(site_b + 1, n_sites):
        a_c = sites_a[idx].to(device=dev, dtype=torch.complex128).contiguous()
        b_c = sites_b[idx].to(device=dev, dtype=torch.complex128).contiguous()
        al, _, ar = int(a_c.shape[0]), int(a_c.shape[1]), int(a_c.shape[2])
        bl, _, br = int(b_c.shape[0]), int(b_c.shape[1]), int(b_c.shape[2])
        or_t = torch.empty((ar, br), dtype=torch.float64, device=dev)
        oi_t = torch.empty((ar, br), dtype=torch.float64, device=dev)
        blk = 64 if br <= 64 else 128
        with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
            _mps_overlap_step_kernel[(ar, (br + blk - 1) // blk)](
                er,
                ei,
                a_c.real.contiguous(),
                a_c.imag.contiguous(),
                b_c.real.contiguous(),
                b_c.imag.contiguous(),
                or_t,
                oi_t,
                al,
                ar,
                bl,
                br,
                BLOCK_BR=blk,
                num_warps=4,
            )
        er, ei = or_t, oi_t
    return torch.complex(er[0, 0], ei[0, 0])


@triton.jit
def _nqs_rbm_log_ratio_kernel(
    theta_r_ptr,
    theta_i_ptr,
    l2c_r_ptr,
    l2c_i_ptr,
    dtheta_r_ptr,
    dtheta_i_ptr,
    out_r_ptr,
    out_i_ptr,
    H,
    BLOCK_H: tl.constexpr,
):
    """
    GPU Triton kernel computing sum_h [log(2*cosh(theta + dtheta)) - log(2*cosh(theta))] per sample.
    """
    b_idx = tl.program_id(0).to(tl.int64)
    base = b_idx * H
    acc_r = tl.zeros((BLOCK_H,), dtype=tl.float64)
    acc_i = tl.zeros((BLOCK_H,), dtype=tl.float64)
    start = tl.full((), 0, tl.int64)
    while start < H:
        h = start + tl.arange(0, BLOCK_H).to(tl.int64)
        mask = h < H
        zr = tl.load(theta_r_ptr + base + h, mask, 0.0) + tl.load(
            dtheta_r_ptr + base + h, mask, 0.0
        )
        zi = tl.load(theta_i_ptr + base + h, mask, 0.0) + tl.load(
            dtheta_i_ptr + base + h, mask, 0.0
        )
        s = tl.where(zr >= 0.0, 1.0, -1.0)
        szr = s * zr
        szi = s * zi
        er = tl.exp(-2.0 * szr)
        ang = -2.0 * szi
        vr = 1.0 + er * tl.cos(ang)
        vi = er * tl.sin(ang)
        mag = tl.sqrt(vr * vr + vi * vi)
        nr = szr + tl.log(mag)
        # Portable IEEE-754 float64 atan2(vi, vr) via two-stage range reduction (works on CUDA,
        # ROCm, TRITON_INTERPRET)
        abs_x = tl.abs(vr)
        abs_y = tl.abs(vi)
        swap_xy = abs_y > abs_x
        num = tl.where(swap_xy, abs_x, abs_y)
        den = tl.where(swap_xy, abs_y, abs_x)
        u = num / tl.where(den > 0.0, den, 1.0)
        # Stage 2 reduction: u in [0, 1] -> t in [-0.26795, 0.26795]
        one = tl.full((), 1.0, tl.float64)
        sqrt3 = tl.full((), 1.7320508075688772, tl.float64)
        pi = tl.full((), 3.141592653589793, tl.float64)
        hi_u = u > 2.0 - sqrt3
        t = tl.where(hi_u, (sqrt3 * u - one) / (u + sqrt3), u)
        t2 = t * t
        # Horner evaluation of odd Taylor series up to t^23 (error < 3e-15 on |t| <= 0.268)
        poly = one / 23.0
        for degree in tl.static_range(21, 2, -2):
            poly = one / degree - t2 * poly
        at = t * (one - t2 * poly)
        at = tl.where(hi_u, at + pi / 6.0, at)
        at = tl.where(swap_xy, pi / 2.0 - at, at)
        at = tl.where(vr < 0.0, pi - at, at)
        at = tl.where(vi < 0.0, -at, at)
        at = tl.where((vr == 0.0) & (vi == 0.0), 0.0, at)
        ni = szi + at
        old_r = tl.load(l2c_r_ptr + base + h, mask, 0.0)
        old_i = tl.load(l2c_i_ptr + base + h, mask, 0.0)
        acc_r += tl.where(mask, nr - old_r, 0.0)
        acc_i += tl.where(mask, ni - old_i, 0.0)
        start += BLOCK_H
    tl.store(out_r_ptr + b_idx, tl.sum(acc_r, axis=0))
    tl.store(out_i_ptr + b_idx, tl.sum(acc_i, axis=0))


def launch_nqs_rbm_local_energy(
    spins,
    visible_bias,
    hidden_bias,
    weights,
    compiled_terms,
):
    """GPU Triton O(B*T*k*H) incremental Complex-RBM NQS local energy evaluation."""
    dev = weights.device if isinstance(weights, torch.Tensor) else torch.device("cpu")
    s_t = torch.as_tensor(spins, device=dev, dtype=torch.float64).contiguous()
    if s_t.ndim == 1:
        s_t = s_t.unsqueeze(0)
    a_t = torch.as_tensor(visible_bias, device=dev, dtype=torch.complex128).contiguous()
    b_t = torch.as_tensor(hidden_bias, device=dev, dtype=torch.complex128).contiguous()
    w_t = torch.as_tensor(weights, device=dev, dtype=torch.complex128).contiguous()
    B, _ = int(s_t.shape[0]), int(s_t.shape[1])
    H = int(w_t.shape[1])

    theta = (b_t.unsqueeze(0) + s_t.to(torch.complex128) @ w_t).contiguous()
    sign = torch.where(theta.real >= 0.0, 1.0, -1.0)
    sz = sign * theta
    l2c = (sz + torch.log1p(torch.exp(-2.0 * sz))).contiguous()

    th_r, th_i = theta.real.contiguous(), theta.imag.contiguous()
    l2_r, l2_i = l2c.real.contiguous(), l2c.imag.contiguous()
    e_loc = torch.zeros(B, dtype=torch.complex128, device=dev)
    blk = 64 if H <= 64 else 128

    for term in compiled_terms:
        me = torch.full((B,), complex(term.coeff), dtype=torch.complex128, device=dev)
        for q in term.z_indices:
            me = me * s_t[:, int(q)]
        for q in term.y_indices:
            me = me * ((-1.0j) * s_t[:, int(q)])
        if not term.flip_indices:
            e_loc = e_loc + me
        else:
            vis_lr = torch.zeros(B, dtype=torch.complex128, device=dev)
            dtheta = torch.zeros((B, H), dtype=torch.complex128, device=dev)
            for q in term.flip_indices:
                sq2 = -2.0 * s_t[:, int(q)]
                vis_lr = vis_lr + sq2 * a_t[int(q)]
                dtheta = dtheta + sq2.unsqueeze(1) * w_t[int(q)].unsqueeze(0)
            out_r = torch.empty(B, dtype=torch.float64, device=dev)
            out_i = torch.empty(B, dtype=torch.float64, device=dev)
            with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
                _nqs_rbm_log_ratio_kernel[(B,)](
                    th_r,
                    th_i,
                    l2_r,
                    l2_i,
                    dtheta.real.contiguous(),
                    dtheta.imag.contiguous(),
                    out_r,
                    out_i,
                    H,
                    BLOCK_H=blk,
                    num_warps=4,
                )
            log_ratio = vis_lr + torch.complex(out_r, out_i)
            e_loc = e_loc + me * torch.exp(log_ratio)
    return e_loc


@triton.jit
def _shadow_pauli_exp_kernel(
    bases_ptr,
    outcomes_ptr,
    p_off_ptr,
    p_q_ptr,
    p_ax_ptr,
    out_val_ptr,
    S,
    N,
    BLOCK_S: tl.constexpr,
):
    """
    GPU Triton kernel computing Classical Shadows Pauli expectations across S snapshots x M
    observables.
    """
    m = tl.program_id(0).to(tl.int64)
    st = tl.load(p_off_ptr + m).to(tl.int64)
    en = tl.load(p_off_ptr + m + 1).to(tl.int64)
    w = en - st
    if w == 0:
        tl.store(out_val_ptr + m, 1.0)
        return
    scale = tl.full((), 1.0, tl.float64)
    k = tl.full((), 0, tl.int64)
    while k < w:
        scale = scale * 3.0
        k += 1
    acc = tl.zeros((BLOCK_S,), dtype=tl.float64)
    start = tl.full((), 0, tl.int64)
    while start < S:
        s = start + tl.arange(0, BLOCK_S).to(tl.int64)
        active = s < S
        matched = active
        parity = tl.zeros((BLOCK_S,), dtype=tl.int32)
        k = tl.full((), 0, tl.int64)
        while k < w:
            q = tl.load(p_q_ptr + st + k).to(tl.int64)
            ax = tl.load(p_ax_ptr + st + k).to(tl.int32)
            b_val = tl.load(bases_ptr + s * N + q, active, 0).to(tl.int32)
            o_val = tl.load(outcomes_ptr + s * N + q, active, 0).to(tl.int32)
            matched = matched & (b_val == ax)
            parity = parity ^ (o_val & 1)
            k += 1
        signed = tl.where(parity == 0, scale, -scale)
        acc += tl.where(matched, signed, 0.0)
        start += BLOCK_S
    tl.store(out_val_ptr + m, tl.sum(acc, axis=0) / S.to(tl.float64))


def launch_shadow_pauli_expectation(bases, outcomes, p_off, p_q, p_ax):
    """GPU Triton Classical Shadows Pauli expectation kernel for arbitrary N qubits."""
    dev = bases.device if isinstance(bases, torch.Tensor) else torch.device("cpu")
    b_t = torch.as_tensor(bases, device=dev, dtype=torch.int8).contiguous()
    o_t = torch.as_tensor(outcomes, device=dev, dtype=torch.int8).contiguous()
    off_t = torch.as_tensor(p_off, device=dev, dtype=torch.int32).contiguous()
    q_t = torch.as_tensor(p_q, device=dev, dtype=torch.int32).contiguous()
    ax_t = torch.as_tensor(p_ax, device=dev, dtype=torch.int8).contiguous()
    S, N = int(b_t.shape[0]), int(b_t.shape[1])
    M = int(off_t.shape[0]) - 1
    out = torch.empty(M, dtype=torch.float64, device=dev)
    if M == 0:
        return out
    blk = 128 if S >= 128 else 64
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        _shadow_pauli_exp_kernel[(M,)](
            b_t, o_t, off_t, q_t, ax_t, out, S, N, BLOCK_S=blk, num_warps=4
        )
    return out


@triton.jit
def _qaoa_cost_phase_kernel(
    psi_r_ptr,
    psi_i_ptr,
    cost_ptr,
    gamma,
    dim,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < dim
    ar = tl.load(psi_r_ptr + idx, mask, 0.0)
    ai = tl.load(psi_i_ptr + idx, mask, 0.0)
    c = tl.load(cost_ptr + idx, mask, 0.0)
    ang = -gamma * c
    cr = tl.cos(ang)
    ci = tl.sin(ang)
    tl.store(psi_r_ptr + idx, ar * cr - ai * ci, mask)
    tl.store(psi_i_ptr + idx, ar * ci + ai * cr, mask)


@triton.jit
def _qaoa_x_mixer_bit_kernel(
    psi_r_ptr,
    psi_i_ptr,
    cb,
    sb,
    stride,
    num_pairs,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pair = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = pair < num_pairs
    blk = pair // stride
    off = pair - blk * stride
    i0 = blk * (stride * 2) + off
    i1 = i0 + stride
    r0 = tl.load(psi_r_ptr + i0, mask, 0.0)
    im0 = tl.load(psi_i_ptr + i0, mask, 0.0)
    r1 = tl.load(psi_r_ptr + i1, mask, 0.0)
    im1 = tl.load(psi_i_ptr + i1, mask, 0.0)
    tl.store(psi_r_ptr + i0, cb * r0 + sb * im1, mask)
    tl.store(psi_i_ptr + i0, cb * im0 - sb * r1, mask)
    tl.store(psi_r_ptr + i1, cb * r1 + sb * im0, mask)
    tl.store(psi_i_ptr + i1, cb * im1 - sb * r0, mask)


def launch_qaoa_ising_layer(state, cost_diag, gammas, betas):
    """
    GPU Triton p-layer QAOA Ising cost-phase + n-qubit X-mixer evolution returning (state, energy).
    """
    dev = state.device if isinstance(state, torch.Tensor) else torch.device("cpu")
    psi = torch.as_tensor(state, device=dev, dtype=torch.complex128).clone().contiguous()
    cost = torch.as_tensor(cost_diag, device=dev, dtype=torch.float64).contiguous()
    dim = int(psi.shape[0])
    n_qubits = dim.bit_length() - 1
    psi_r = psi.real.contiguous()
    psi_i = psi.imag.contiguous()
    blk = 256 if dim >= 256 else 64
    num_pairs = dim >> 1
    blk_p = 256 if num_pairs >= 256 else max(1, num_pairs)
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        for g_val, b_val in zip(gammas, betas, strict=False):
            gf = float(g_val)
            bf = float(b_val)
            if gf != 0.0:
                _qaoa_cost_phase_kernel[(triton.cdiv(dim, blk),)](
                    psi_r, psi_i, cost, gf, dim, BLOCK=blk, num_warps=4
                )
            if bf != 0.0:
                cb = float(cos(bf))
                sb = float(sin(bf))
                for q in range(n_qubits):
                    stride = 1 << q
                    _qaoa_x_mixer_bit_kernel[(triton.cdiv(num_pairs, blk_p),)](
                        psi_r, psi_i, cb, sb, stride, num_pairs, BLOCK=blk_p, num_warps=4
                    )
    out_state = torch.complex(psi_r, psi_i)
    energy = torch.sum((psi_r * psi_r + psi_i * psi_i) * cost)
    return out_state, energy


@triton.jit
def _qaoa_adjoint_x_mixer_bit_kernel(
    psi_r_ptr,
    psi_i_ptr,
    lam_r_ptr,
    lam_i_ptr,
    partial_out_ptr,
    cb,
    sb,
    stride,
    num_pairs,
    DO_UNCOMPUTE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pair = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = pair < num_pairs
    blk = pair // stride
    off = pair - blk * stride
    i0 = blk * (stride * 2) + off
    i1 = i0 + stride
    pr0 = tl.load(psi_r_ptr + i0, mask, 0.0)
    pi0 = tl.load(psi_i_ptr + i0, mask, 0.0)
    pr1 = tl.load(psi_r_ptr + i1, mask, 0.0)
    pi1 = tl.load(psi_i_ptr + i1, mask, 0.0)
    lr0 = tl.load(lam_r_ptr + i0, mask, 0.0)
    li0 = tl.load(lam_i_ptr + i0, mask, 0.0)
    lr1 = tl.load(lam_r_ptr + i1, mask, 0.0)
    li1 = tl.load(lam_i_ptr + i1, mask, 0.0)
    contrib = tl.where(mask, (lr0 * pi1 - li0 * pr1) + (lr1 * pi0 - li1 * pr0), 0.0)
    tl.store(partial_out_ptr + pid, tl.sum(contrib, axis=0))
    if DO_UNCOMPUTE:
        tl.store(psi_r_ptr + i0, cb * pr0 - sb * pi1, mask)
        tl.store(psi_i_ptr + i0, cb * pi0 + sb * pr1, mask)
        tl.store(psi_r_ptr + i1, cb * pr1 - sb * pi0, mask)
        tl.store(psi_i_ptr + i1, cb * pi1 + sb * pr0, mask)
        tl.store(lam_r_ptr + i0, cb * lr0 - sb * li1, mask)
        tl.store(lam_i_ptr + i0, cb * li0 + sb * lr1, mask)
        tl.store(lam_r_ptr + i1, cb * lr1 - sb * li0, mask)
        tl.store(lam_i_ptr + i1, cb * li1 + sb * lr0, mask)


@triton.jit
def _qaoa_adjoint_cost_phase_kernel(
    psi_r_ptr,
    psi_i_ptr,
    lam_r_ptr,
    lam_i_ptr,
    cost_ptr,
    partial_out_ptr,
    gamma,
    dim,
    DO_UNCOMPUTE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < dim
    c = tl.load(cost_ptr + idx, mask, 0.0)
    pr = tl.load(psi_r_ptr + idx, mask, 0.0)
    pi = tl.load(psi_i_ptr + idx, mask, 0.0)
    lr = tl.load(lam_r_ptr + idx, mask, 0.0)
    li = tl.load(lam_i_ptr + idx, mask, 0.0)
    contrib = tl.where(mask, c * (lr * pi - li * pr), 0.0)
    tl.store(partial_out_ptr + pid, tl.sum(contrib, axis=0))
    if DO_UNCOMPUTE:
        ang = gamma * c
        cr = tl.cos(ang)
        ci = tl.sin(ang)
        tl.store(psi_r_ptr + idx, pr * cr - pi * ci, mask)
        tl.store(psi_i_ptr + idx, pr * ci + pi * cr, mask)
        tl.store(lam_r_ptr + idx, lr * cr - li * ci, mask)
        tl.store(lam_i_ptr + idx, lr * ci + li * cr, mask)


def launch_qaoa_ising_adjoint_grad(state, cost_diag, gammas, betas):
    """GPU Triton O(p*2^n) exact reverse-mode adjoint gradient for p-layer QAOA Ising circuits."""
    dev = state.device if isinstance(state, torch.Tensor) else torch.device("cpu")
    psi = torch.as_tensor(state, device=dev, dtype=torch.complex128).clone().contiguous()
    cost = torch.as_tensor(cost_diag, device=dev, dtype=torch.float64).contiguous()
    dim = int(psi.shape[0])
    n_qubits = dim.bit_length() - 1
    p_layers = len(gammas)
    psi_r = psi.real.contiguous()
    psi_i = psi.imag.contiguous()
    blk = 256 if dim >= 256 else 64
    num_pairs = dim >> 1
    blk_p = 256 if num_pairs >= 256 else max(1, num_pairs)
    n_blocks_dim = triton.cdiv(dim, blk)
    n_blocks_pairs = triton.cdiv(num_pairs, blk_p)

    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        # 1. Forward pass
        for g_val, b_val in zip(gammas, betas, strict=False):
            gf = float(g_val)
            bf = float(b_val)
            if gf != 0.0:
                _qaoa_cost_phase_kernel[(n_blocks_dim,)](
                    psi_r, psi_i, cost, gf, dim, BLOCK=blk, num_warps=4
                )
            if bf != 0.0:
                cb = float(cos(bf))
                sb = float(sin(bf))
                for q in range(n_qubits):
                    stride = 1 << q
                    _qaoa_x_mixer_bit_kernel[(n_blocks_pairs,)](
                        psi_r, psi_i, cb, sb, stride, num_pairs, BLOCK=blk_p, num_warps=4
                    )

        energy = torch.sum((psi_r * psi_r + psi_i * psi_i) * cost)
        lam_r = (cost * psi_r).contiguous()
        lam_i = (cost * psi_i).contiguous()
        partial_dim = torch.empty((n_blocks_dim,), device=dev, dtype=torch.float64)
        partial_pairs = torch.empty((n_blocks_pairs,), device=dev, dtype=torch.float64)
        grad_gammas = torch.empty((p_layers,), device=dev, dtype=torch.float64)
        grad_betas = torch.empty((p_layers,), device=dev, dtype=torch.float64)

        # 2. Exact reverse-mode adjoint pass
        for layer in range(p_layers - 1, -1, -1):
            gf = float(gammas[layer])
            bf = float(betas[layer])
            cb = float(cos(bf))
            sb = float(sin(bf))
            gb_acc = torch.zeros((), device=dev, dtype=torch.float64)
            do_x = bf != 0.0
            for q in range(n_qubits):
                stride = 1 << q
                _qaoa_adjoint_x_mixer_bit_kernel[(n_blocks_pairs,)](
                    psi_r,
                    psi_i,
                    lam_r,
                    lam_i,
                    partial_pairs,
                    cb,
                    sb,
                    stride,
                    num_pairs,
                    DO_UNCOMPUTE=do_x,
                    BLOCK=blk_p,
                    num_warps=4,
                )
                gb_acc = gb_acc + torch.sum(partial_pairs)
            grad_betas[layer] = 2.0 * gb_acc

            do_c = gf != 0.0 and layer > 0
            _qaoa_adjoint_cost_phase_kernel[(n_blocks_dim,)](
                psi_r,
                psi_i,
                lam_r,
                lam_i,
                cost,
                partial_dim,
                gf,
                dim,
                DO_UNCOMPUTE=do_c,
                BLOCK=blk,
                num_warps=4,
            )
            grad_gammas[layer] = 2.0 * torch.sum(partial_dim)

    return energy, grad_gammas, grad_betas


@triton.jit
def _mps_heff_stage4_kernel(
    t3_r_ptr,
    t3_i_ptr,
    r_r_ptr,
    r_i_ptr,
    out_r_ptr,
    out_i_ptr,
    afh_total,
    chi_r,
    wr_chir,
    BLOCK_IE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    afh = pid // chi_r
    j = pid - afh * chi_r
    if afh >= afh_total:
        return
    acc_r = tl.full((), 0.0, tl.float64)
    acc_i = tl.full((), 0.0, tl.float64)
    base_t3 = afh * wr_chir
    base_r = j * wr_chir
    start = tl.full((), 0, tl.int64)
    while start < wr_chir:
        offs = start + tl.arange(0, BLOCK_IE).to(tl.int64)
        mask = offs < wr_chir
        tr = tl.load(t3_r_ptr + base_t3 + offs, mask, 0.0)
        ti = tl.load(t3_i_ptr + base_t3 + offs, mask, 0.0)
        rr = tl.load(r_r_ptr + base_r + offs, mask, 0.0)
        ri = tl.load(r_i_ptr + base_r + offs, mask, 0.0)
        acc_r += tl.sum(tr * rr - ti * ri, axis=0)
        acc_i += tl.sum(tr * ri + ti * rr, axis=0)
        start += BLOCK_IE
    tl.store(out_r_ptr + pid, acc_r)
    tl.store(out_i_ptr + pid, acc_i)


def launch_mps_mpo_heff_matvec(L, W1, W2, R, theta):
    """GPU Triton 2-site DMRG/TDVP effective Hamiltonian matvec across arbitrary qubits."""
    dev = theta.device if isinstance(theta, torch.Tensor) else torch.device("cpu")
    l_t = torch.as_tensor(L, device=dev, dtype=torch.complex128).contiguous()
    w1_t = torch.as_tensor(W1, device=dev, dtype=torch.complex128).contiguous()
    w2_t = torch.as_tensor(W2, device=dev, dtype=torch.complex128).contiguous()
    r_t = torch.as_tensor(R, device=dev, dtype=torch.complex128).contiguous()
    th_t = torch.as_tensor(theta, device=dev, dtype=torch.complex128).contiguous()

    chi_l, d1, d2, chi_r = th_t.shape
    w_r = r_t.shape[1]
    t1 = torch.einsum("abk,kcde->abcde", l_t, th_t)
    t2 = torch.einsum("abcde,bfcg->afdeg", t1, w1_t)
    t3 = torch.einsum("afdeg,ghdi->afhie", t2, w2_t).contiguous()
    afh_total = chi_l * d1 * d2
    wr_chir = w_r * chi_r
    out_r = torch.empty((afh_total * chi_r,), device=dev, dtype=torch.float64)
    out_i = torch.empty((afh_total * chi_r,), device=dev, dtype=torch.float64)
    blk_ie = 128 if wr_chir >= 128 else 32
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        _mps_heff_stage4_kernel[(afh_total * chi_r,)](
            t3.real.contiguous(),
            t3.imag.contiguous(),
            r_t.real.contiguous(),
            r_t.imag.contiguous(),
            out_r,
            out_i,
            afh_total,
            chi_r,
            wr_chir,
            BLOCK_IE=blk_ie,
            num_warps=4,
        )
    return torch.complex(out_r, out_i).reshape(chi_l, d1, d2, chi_r)


@triton.jit
def _clifford_rowsum_xor_kernel(
    x_tab_ptr,
    z_tab_ptr,
    mask_rows_ptr,
    pivot_x_ptr,
    pivot_z_ptr,
    n_rows,
    n_words,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    w_blk = tl.program_id(1).to(tl.int64)
    if row >= n_rows:
        return
    active = tl.load(mask_rows_ptr + row)
    if active == 0:
        return
    offs = w_blk * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
    w_mask = offs < n_words
    base = row * n_words + offs
    xv = tl.load(x_tab_ptr + base, w_mask, 0)
    zv = tl.load(z_tab_ptr + base, w_mask, 0)
    px = tl.load(pivot_x_ptr + offs, w_mask, 0)
    pz = tl.load(pivot_z_ptr + offs, w_mask, 0)
    tl.store(x_tab_ptr + base, xv ^ px, w_mask)
    tl.store(z_tab_ptr + base, zv ^ pz, w_mask)


def launch_clifford_rowsum_xor(x_tab, z_tab, mask_rows, pivot_row: int):
    """
    GPU Triton parallel 64-bit word-packed stabilizer rowsum XOR update across arbitrary N qubits.
    """
    dev = x_tab.device if isinstance(x_tab, torch.Tensor) else torch.device("cpu")
    xt = torch.as_tensor(x_tab, device=dev, dtype=torch.int64).clone().contiguous()
    zt = torch.as_tensor(z_tab, device=dev, dtype=torch.int64).clone().contiguous()
    mr = torch.as_tensor(mask_rows, device=dev, dtype=torch.int8).contiguous()
    n_rows, n_words = int(xt.shape[0]), int(xt.shape[1])
    if n_rows == 0 or n_words == 0:
        return xt, zt
    px = xt[int(pivot_row)].clone().contiguous()
    pz = zt[int(pivot_row)].clone().contiguous()
    blk_w = 64 if n_words >= 64 else max(1, 1 << (n_words - 1).bit_length())
    grid = (n_rows, triton.cdiv(n_words, blk_w))
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        _clifford_rowsum_xor_kernel[grid](
            xt, zt, mr, px, pz, n_rows, n_words, BLOCK_W=blk_w, num_warps=4
        )
    return xt, zt


@triton.jit
def _sb_symplectic_wall_kernel(
    x_ptr,
    y_ptr,
    field_ptr,
    detune,
    dt,
    a0,
    c0,
    total_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < total_elems
    xi = tl.load(x_ptr + idx, mask, 0.0)
    yi = tl.load(y_ptr + idx, mask, 0.0)
    fi = tl.load(field_ptr + idx, mask, 0.0)
    yi = yi + dt * (-detune * xi + c0 * fi)
    xi = xi + dt * a0 * yi
    hit_hi = xi > 1.0
    hit_lo = xi < -1.0
    xi = tl.where(hit_hi, 1.0, tl.where(hit_lo, -1.0, xi))
    yi = tl.where(hit_hi | hit_lo, 0.0, yi)
    tl.store(x_ptr + idx, xi, mask)
    tl.store(y_ptr + idx, yi, mask)


def launch_sb_symplectic_step(J, h, x_batch, y_batch, dt: float, a0: float, ak: float, c0: float):
    """
    GPU Triton one-step Discrete Simulated Bifurcation (dSB) symplectic + inelastic-wall update.
    """
    dev = x_batch.device if isinstance(x_batch, torch.Tensor) else torch.device("cpu")
    j_t = torch.as_tensor(J, device=dev, dtype=torch.float64).contiguous()
    h_t = torch.as_tensor(h, device=dev, dtype=torch.float64).contiguous()
    x_t = torch.as_tensor(x_batch, device=dev, dtype=torch.float64).clone().contiguous()
    y_t = torch.as_tensor(y_batch, device=dev, dtype=torch.float64).clone().contiguous()
    sgn = torch.where(x_t >= 0.0, 1.0, -1.0).to(torch.float64)
    field = (sgn @ j_t.T + h_t[None, :]).contiguous()
    total = int(x_t.numel())
    blk = 256 if total >= 256 else 64
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        _sb_symplectic_wall_kernel[(triton.cdiv(total, blk),)](
            x_t,
            y_t,
            field,
            float(a0 - ak),
            float(dt),
            float(a0),
            float(c0),
            total,
            BLOCK=blk,
            num_warps=4,
        )
    return x_t, y_t


@triton.jit
def _csr_complex_spmv_kernel(
    indptr_ptr,
    indices_ptr,
    dr_ptr,
    di_ptr,
    xr_ptr,
    xi_ptr,
    yr_ptr,
    yi_ptr,
    n_rows,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    start = tl.load(indptr_ptr + row).to(tl.int64)
    end = tl.load(indptr_ptr + row + 1).to(tl.int64)
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    acc_r = tl.zeros((BLOCK,), tl.float64)
    acc_i = tl.zeros((BLOCK,), tl.float64)
    while start < end:
        pos = start + lanes
        valid = pos < end
        col = tl.load(indices_ptr + pos, valid, other=0).to(tl.int64)
        dr = tl.load(dr_ptr + pos, valid, other=0.0)
        di = tl.load(di_ptr + pos, valid, other=0.0)
        xr = tl.load(xr_ptr + col, valid, other=0.0)
        xi = tl.load(xi_ptr + col, valid, other=0.0)
        acc_r += dr * xr - di * xi
        acc_i += dr * xi + di * xr
        start += BLOCK
    tl.store(yr_ptr + row, tl.sum(acc_r, axis=0))
    tl.store(yi_ptr + row, tl.sum(acc_i, axis=0))


def launch_csr_complex_spmv(indptr, indices, data, x_vec):
    """GPU Triton sparse-CSR real-or-complex matrix times complex128-vector product."""
    dev = x_vec.device if isinstance(x_vec, torch.Tensor) else torch.device("cpu")
    ip = torch.as_tensor(indptr, device=dev, dtype=torch.int32).contiguous()
    ix = torch.as_tensor(indices, device=dev, dtype=torch.int32).contiguous()
    raw_d = torch.as_tensor(data, device=dev)
    if raw_d.is_complex():
        dc = raw_d.to(dtype=torch.complex128).contiguous()
        dr = dc.real.contiguous()
        di = dc.imag.contiguous()
    else:
        dr = raw_d.to(dtype=torch.float64).contiguous()
        di = torch.zeros_like(dr)
    xv = torch.as_tensor(x_vec, device=dev, dtype=torch.complex128).contiguous()
    n_rows = int(ip.shape[0] - 1)
    yr = torch.empty((n_rows,), device=dev, dtype=torch.float64)
    yi = torch.empty((n_rows,), device=dev, dtype=torch.float64)
    if n_rows:
        with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
            _csr_complex_spmv_kernel[(n_rows,)](
                ip,
                ix,
                dr,
                di,
                xv.real.contiguous(),
                xv.imag.contiguous(),
                yr,
                yi,
                n_rows,
                BLOCK=32,
                num_warps=1,
            )
    return torch.complex(yr, yi)


@triton.jit
def _ising_cost_diag_kernel(
    j_ptr,
    h_ptr,
    out_ptr,
    offset,
    dim,
    N_QUBITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    z = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = z < dim
    acc = tl.full((BLOCK,), offset, dtype=tl.float64)
    for i in tl.static_range(N_QUBITS):
        si = tl.where(((z >> i) & 1) != 0, -1.0, 1.0)
        hi = tl.load(h_ptr + i)
        acc = acc + hi * si
        for j in tl.static_range(i + 1, N_QUBITS):
            sj = tl.where(((z >> j) & 1) != 0, -1.0, 1.0)
            jij = tl.load(j_ptr + i * N_QUBITS + j)
            acc = acc + jij * si * sj
    tl.store(out_ptr + z, acc, mask)


def launch_ising_cost_diag(J, h, offset: float = 0.0):
    """GPU Triton parallel Ising cost-diagonal evaluator C(z) for all 2^n basis states."""
    dev = J.device if isinstance(J, torch.Tensor) else torch.device("cpu")
    j_t = torch.as_tensor(J, device=dev, dtype=torch.float64).contiguous()
    h_t = torch.as_tensor(h, device=dev, dtype=torch.float64).contiguous()
    n = int(h_t.shape[0])
    dim = 1 << n
    out = torch.empty((dim,), device=dev, dtype=torch.float64)
    blk = 256 if dim >= 256 else max(1, dim)
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        _ising_cost_diag_kernel[(triton.cdiv(dim, blk),)](
            j_t, h_t, out, float(offset), dim, N_QUBITS=n, BLOCK=blk, num_warps=4
        )
    return out


@triton.jit
def _fwht_stage_kernel(
    x_ptr,
    half_len,
    n_pairs,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    p = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = p < n_pairs
    block_idx = p // half_len
    in_block = p - block_idx * half_len
    i0 = block_idx * (half_len * 2) + in_block
    i1 = i0 + half_len
    u = tl.load(x_ptr + i0, mask=mask, other=0.0)
    v = tl.load(x_ptr + i1, mask=mask, other=0.0)
    tl.store(x_ptr + i0, u + v, mask=mask)
    tl.store(x_ptr + i1, u - v, mask=mask)


def launch_fwht_real(data, normalize: int = 0):
    """GPU Triton in-place Fast Walsh-Hadamard Transform across float64 1D vector of length 2^n."""
    dev = data.device if isinstance(data, torch.Tensor) else torch.device("cpu")
    x = torch.as_tensor(data, device=dev, dtype=torch.float64).clone().contiguous()
    dim = int(x.numel())
    if dim < 1 or (dim & (dim - 1)) != 0:
        raise ValueError("Length must be a positive power of 2.")
    n_pairs = dim // 2
    blk = 256 if n_pairs >= 256 else max(1, n_pairs)
    half_len = 1
    with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
        while half_len < dim:
            _fwht_stage_kernel[(triton.cdiv(n_pairs, blk),)](
                x, half_len, n_pairs, BLOCK=blk, num_warps=4
            )
            half_len <<= 1
    if normalize == 1:
        x = x * (dim**-0.5)
    elif normalize == 2:
        x = x * (1.0 / float(dim))
    return x


def launch_fwht_complex(data, normalize: int = 1):
    """GPU Triton Complex Fast Walsh-Hadamard Transform H^n |psi> for 1D complex128 statevector."""
    dev = data.device if isinstance(data, torch.Tensor) else torch.device("cpu")
    z = torch.as_tensor(data, device=dev, dtype=torch.complex128).contiguous()
    re = launch_fwht_real(z.real.contiguous(), normalize=normalize)
    im = launch_fwht_real(z.imag.contiguous(), normalize=normalize)
    return torch.complex(re, im)
