"""JAX, Flax, and Optax ecosystem integration for quantum-inspired tensor-network and orthogonal
adapters.

Provides pure functional JAX primitives (compatible with ``jax.jit``, ``jax.vmap``,
``jax.grad``/``jax.value_and_grad``, and ``bfloat16``) alongside lazily constructed
Flax Linen modules with exact mathematical parity against the PyTorch adapters in
``openqml.qml.ecosystem``:

- Matrix Product Operator (MPO / Tensor-Train) factorized linear layers and exact TT-SVD
  initialization from dense weights (``jax_mpo_forward``, ``jax_mpo_dense_weight``,
  ``init_mpo_cores_from_dense``, ``FlaxMPOLinear``).
- MPO-LoRA tensor-network low-rank adaptation with zero-initialized final core and exact
  weight merge/unmerge (``merge_mpo_lora_weight``, ``unmerge_mpo_lora_weight``,
  ``FlaxMPOLoRALinear``).
- Butterfly-OFT special-orthogonal Givens-rotation circuits ``R(theta) in SO(d_out)``
  applied in ``O(d log B)`` without dense matrix materialization, preserving singular
  values and hyperspherical energy (``jax_butterfly_orthogonal_apply``,
  ``jax_butterfly_orthogonal_matrix``, ``merge_butterfly_oft_weight``,
  ``unmerge_butterfly_oft_weight``, ``FlaxButterflyOFTLinear``).

All JAX and Flax imports are strictly lazy so importing this module never eagerly loads
``jax``, ``flax``, ``optax``, or ``torch``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..errors import ValidationError
from .ecosystem import (
    _auto_mode_count,
    _mpo_bond_schedule,
    _tt_svd_decompose,
    _validate_finite_float,
    _validate_positive_int,
    factorize_dimension,
)


def _import_jax() -> tuple[Any, Any]:
    try:
        import jax
        import jax.numpy as jnp

        return jax, jnp
    except ImportError as exc:
        raise ImportError(
            "JAX is required for OpenQML JAX ecosystem primitives. "
            'Install with: python -m pip install "jax".'
        ) from exc


def _import_flax() -> tuple[Any, Any, Any]:
    jax, jnp = _import_jax()
    try:
        import flax.linen as nn

        return jax, jnp, nn
    except ImportError as exc:
        raise ImportError(
            "Flax is required for OpenQML Flax Linen modules. "
            'Install with: python -m pip install "flax".'
        ) from exc


def _validate_mode_tuple(dims: Sequence[int], name: str) -> tuple[int, ...]:
    if isinstance(dims, (str, bytes)) or not isinstance(dims, Sequence) or len(dims) == 0:
        raise ValidationError(f"{name} must be a non-empty sequence of positive integers.")
    return tuple(_validate_positive_int(d, f"{name}[{idx}]") for idx, d in enumerate(dims))


def _resolve_mpo_core_dims(
    cores: Sequence[Any],
    in_dims: Sequence[int] | None,
    out_dims: Sequence[int] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if isinstance(cores, (str, bytes)) or not isinstance(cores, Sequence) or len(cores) == 0:
        raise ValidationError("cores must be a non-empty sequence of 4D MPO core arrays.")
    inferred_out: list[int] = []
    inferred_in: list[int] = []
    prev_r = 1
    for idx, core in enumerate(cores):
        if getattr(core, "ndim", None) != 4:
            raise ValidationError(
                f"cores[{idx}] must be a 4D array of shape (r_left, out_k, in_k, r_right); "
                f"got shape {getattr(core, 'shape', None)!r}."
            )
        r_l, o_k, i_k, r_r = (int(d) for d in core.shape)
        if r_l != prev_r:
            raise ValidationError(
                f"Bond dimension mismatch at cores[{idx}]: expected left bond {prev_r}, got {r_l}."
            )
        inferred_out.append(o_k)
        inferred_in.append(i_k)
        prev_r = r_r
    if prev_r != 1:
        raise ValidationError(f"Final MPO core must have trailing bond dimension 1; got {prev_r}.")

    eff_out_dims = (
        tuple(inferred_out) if out_dims is None else _validate_mode_tuple(out_dims, "out_dims")
    )
    eff_in_dims = (
        tuple(inferred_in) if in_dims is None else _validate_mode_tuple(in_dims, "in_dims")
    )
    if eff_out_dims != tuple(inferred_out):
        raise ValidationError(
            f"out_dims {eff_out_dims} does not match core output modes {tuple(inferred_out)}."
        )
    if eff_in_dims != tuple(inferred_in):
        raise ValidationError(
            f"in_dims {eff_in_dims} does not match core input modes {tuple(inferred_in)}."
        )
    return eff_in_dims, eff_out_dims


def jax_mpo_forward(
    x: Any,
    cores: Sequence[Any],
    bias: Any = None,
    *,
    in_dims: Sequence[int] | None = None,
    out_dims: Sequence[int] | None = None,
    in_features: int | None = None,
    out_features: int | None = None,
) -> Any:
    """Apply an MPO-factorized linear map to ``x`` with arbitrary leading batch/sequence dims.

    Supports automatic zero-padding and output slicing for prime or non-factorizable
    dimensions, and is compatible with ``jax.jit``, ``jax.vmap``, ``jax.grad``, and
    ``bfloat16`` compute dtypes.
    """
    _, jnp = _import_jax()
    x_arr = jnp.asarray(x)
    if x_arr.ndim < 1:
        raise ValidationError(f"x must have at least 1 dimension; got shape {x_arr.shape}.")

    eff_in_dims, eff_out_dims = _resolve_mpo_core_dims(cores, in_dims, out_dims)
    in_padded = int(math.prod(eff_in_dims))
    out_padded = int(math.prod(eff_out_dims))

    eff_in_features = (
        int(x_arr.shape[-1])
        if in_features is None
        else _validate_positive_int(in_features, "in_features")
    )
    if int(x_arr.shape[-1]) != eff_in_features:
        raise ValidationError(
            f"Last dimension of x ({x_arr.shape[-1]}) does not match in_features "
            f"({eff_in_features})."
        )
    if eff_in_features > in_padded:
        raise ValidationError(
            f"in_features ({eff_in_features}) exceeds prod(in_dims) ({in_padded})."
        )

    bias_arr = None
    if bias is not None:
        bias_arr = jnp.asarray(bias)
        if bias_arr.ndim != 1:
            raise ValidationError(
                f"bias must be a 1D array of shape (out_features,); got shape {bias_arr.shape}."
            )

    if out_features is not None:
        eff_out_features = _validate_positive_int(out_features, "out_features")
        if bias_arr is not None and int(bias_arr.shape[0]) != eff_out_features:
            raise ValidationError(
                f"bias length ({bias_arr.shape[0]}) does not match out_features "
                f"({eff_out_features})."
            )
    elif bias_arr is not None:
        eff_out_features = _validate_positive_int(int(bias_arr.shape[0]), "out_features")
    else:
        eff_out_features = out_padded
    if eff_out_features > out_padded:
        raise ValidationError(
            f"out_features ({eff_out_features}) exceeds prod(out_dims) ({out_padded})."
        )

    batch_shape = x_arr.shape[:-1]
    n_rows = int(math.prod(batch_shape)) if batch_shape else 1
    h = x_arr.reshape(n_rows, eff_in_features)
    if in_padded > eff_in_features:
        h = jnp.pad(h, ((0, 0), (0, in_padded - eff_in_features)))

    out_prod = 1
    rem_in = in_padded
    h = h.reshape(n_rows, 1, 1, rem_in)
    for core, o_k, i_k in zip(cores, eff_out_dims, eff_in_dims, strict=True):
        c = jnp.asarray(core, dtype=h.dtype)
        r_k = int(c.shape[0])
        r_next = int(c.shape[3])
        next_rem = rem_in // i_k
        h = h.reshape(n_rows, out_prod, r_k, i_k, next_rem)
        h = jnp.einsum("nprij,roiq->npoqj", h, c)
        out_prod *= o_k
        rem_in = next_rem
        h = h.reshape(n_rows, out_prod, r_next, rem_in)

    y = h.reshape(n_rows, out_padded)
    if out_padded > eff_out_features:
        y = y[:, :eff_out_features]
    y = y.reshape(*batch_shape, eff_out_features)
    if bias_arr is not None:
        y = y + jnp.asarray(bias_arr, dtype=y.dtype)
    return y


def jax_mpo_dense_weight(
    cores: Sequence[Any],
    *,
    in_features: int | None = None,
    out_features: int | None = None,
) -> Any:
    """Materialize the dense ``(out_features, in_features)`` weight matrix from MPO cores."""
    _, jnp = _import_jax()
    in_dims, out_dims = _resolve_mpo_core_dims(cores, None, None)
    acc = jnp.asarray(cores[0])
    target_dtype = acc.dtype
    for core in cores[1:]:
        c = jnp.asarray(core, dtype=target_dtype)
        acc = jnp.tensordot(acc, c, axes=([-1], [0]))

    n_modes = len(out_dims)
    interleaved = tuple(d for pair in zip(out_dims, in_dims, strict=True) for d in pair)
    acc = acc.reshape(interleaved)
    out_axes = tuple(range(0, 2 * n_modes, 2))
    in_axes = tuple(range(1, 2 * n_modes, 2))
    acc = jnp.transpose(acc, out_axes + in_axes)

    out_padded = int(math.prod(out_dims))
    in_padded = int(math.prod(in_dims))
    dense = acc.reshape(out_padded, in_padded)

    eff_out = (
        out_padded if out_features is None else _validate_positive_int(out_features, "out_features")
    )
    eff_in = (
        in_padded if in_features is None else _validate_positive_int(in_features, "in_features")
    )
    if eff_out > out_padded:
        raise ValidationError(f"out_features ({eff_out}) exceeds prod(out_dims) ({out_padded}).")
    if eff_in > in_padded:
        raise ValidationError(f"in_features ({eff_in}) exceeds prod(in_dims) ({in_padded}).")
    return dense[:eff_out, :eff_in]


def init_mpo_cores_from_dense(
    weight: Any,
    *,
    bond_dim: int = 4,
    n_modes: int | None = None,
    in_dims: Sequence[int] | None = None,
    out_dims: Sequence[int] | None = None,
) -> tuple[tuple[Any, ...], tuple[int, ...], tuple[int, ...]]:
    """Decompose a dense ``(out_features, in_features)`` matrix into MPO cores via TT-SVD.

    Returns ``(cores, in_dims, out_dims)`` where ``cores`` is a tuple of 4D ``jnp.ndarray``
    tensors of shape ``(r_k, out_dims[k], in_dims[k], r_{k+1})``.
    """
    _, jnp = _import_jax()
    w_jnp = jnp.asarray(weight)
    if w_jnp.ndim != 2:
        raise ValidationError(
            f"weight must be a 2D array (out_features, in_features); got {w_jnp.shape}."
        )
    out_features, in_features = int(w_jnp.shape[0]), int(w_jnp.shape[1])
    b_dim = _validate_positive_int(bond_dim, "bond_dim")

    eff_in_dims: tuple[int, ...] | None = (
        None if in_dims is None else _validate_mode_tuple(in_dims, "in_dims")
    )
    eff_out_dims: tuple[int, ...] | None = (
        None if out_dims is None else _validate_mode_tuple(out_dims, "out_dims")
    )
    if eff_in_dims is not None and eff_out_dims is not None:
        if len(eff_in_dims) != len(eff_out_dims):
            raise ValidationError(
                f"in_dims ({eff_in_dims}) and out_dims ({eff_out_dims}) must have equal length."
            )
        if n_modes is not None and len(eff_in_dims) != _validate_positive_int(n_modes, "n_modes"):
            raise ValidationError(
                f"n_modes ({n_modes}) does not match length of in_dims/out_dims "
                f"({len(eff_in_dims)})."
            )
    elif eff_in_dims is not None:
        modes = len(eff_in_dims)
        if n_modes is not None and modes != _validate_positive_int(n_modes, "n_modes"):
            raise ValidationError(f"n_modes ({n_modes}) does not match len(in_dims) ({modes}).")
        eff_out_dims = factorize_dimension(out_features, modes)
    elif eff_out_dims is not None:
        modes = len(eff_out_dims)
        if n_modes is not None and modes != _validate_positive_int(n_modes, "n_modes"):
            raise ValidationError(f"n_modes ({n_modes}) does not match len(out_dims) ({modes}).")
        eff_in_dims = factorize_dimension(in_features, modes)
    else:
        modes = _auto_mode_count(in_features, out_features, n_modes)
        eff_in_dims = factorize_dimension(in_features, modes)
        eff_out_dims = factorize_dimension(out_features, modes)

    if int(math.prod(eff_in_dims)) < in_features:
        raise ValidationError(
            f"prod(in_dims) ({math.prod(eff_in_dims)}) must be >= in_features ({in_features})."
        )
    if int(math.prod(eff_out_dims)) < out_features:
        raise ValidationError(
            f"prod(out_dims) ({math.prod(eff_out_dims)}) must be >= out_features ({out_features})."
        )

    w_np = np.asarray(w_jnp, dtype=np.float64)
    np_cores = _tt_svd_decompose(w_np, eff_out_dims, eff_in_dims, b_dim)
    target_dtype = w_jnp.dtype if jnp.issubdtype(w_jnp.dtype, jnp.floating) else jnp.float32
    jax_cores = tuple(jnp.asarray(c, dtype=target_dtype) for c in np_cores)
    return jax_cores, eff_in_dims, eff_out_dims


def _resolve_butterfly_block_and_depth(
    out_features: int,
    block_size: int,
    depth: int | None = None,
) -> tuple[int, int, int]:
    req_block = _validate_positive_int(block_size, "block_size", minimum=2)
    if req_block & (req_block - 1) != 0:
        raise ValidationError(f"block_size must be a power of 2 >= 2; got {req_block}.")
    if out_features < 2:
        return 1, 0, 0
    eff_block = req_block
    while eff_block > out_features and eff_block > 2:
        eff_block //= 2
    max_depth = int(round(math.log2(eff_block)))
    if depth is None:
        eff_depth = max_depth
    else:
        eff_depth = min(_validate_positive_int(depth, "depth", minimum=1), max_depth)
    num_blocks = out_features // eff_block
    return eff_block, eff_depth, num_blocks


def _normalize_butterfly_angles(
    angles: Any,
    dim: int,
    block_size: int | None,
    jnp: Any,
) -> tuple[list[tuple[int, Any]], int, int]:
    """Normalize stacked ``(depth, n_blocks, block_size // 2)`` or per-stage angle sequences."""
    if block_size is not None:
        req_block = _validate_positive_int(block_size, "block_size", minimum=2)
        if req_block & (req_block - 1) != 0:
            raise ValidationError(f"block_size must be a power of 2 >= 2; got {req_block}.")
    else:
        req_block = None

    if hasattr(angles, "ndim"):
        arr = jnp.asarray(angles)
        if arr.ndim != 3:
            raise ValidationError(
                f"Stacked angles array must have shape (depth, n_blocks, block_size // 2); "
                f"got shape {arr.shape}."
            )
        if arr.size == 0 or int(arr.shape[0]) == 0:
            return [], (1 if req_block is None else req_block), 0
        depth, n_blocks, half_block = (int(d) for d in arr.shape)
        inferred_block = 2 * half_block
        eff_block = (
            inferred_block
            if block_size is None
            else _validate_positive_int(block_size, "block_size", minimum=2)
        )
        if eff_block & (eff_block - 1) != 0:
            raise ValidationError(f"block_size must be a power of 2 >= 2; got {eff_block}.")
        if eff_block != inferred_block:
            raise ValidationError(
                f"block_size ({eff_block}) does not match angles width ({inferred_block})."
            )
        max_depth = int(round(math.log2(eff_block)))
        if depth > max_depth:
            raise ValidationError(
                f"Butterfly depth ({depth}) exceeds log2(block_size) ({max_depth})."
            )
        if n_blocks * eff_block > dim:
            raise ValidationError(
                f"angles cover {n_blocks * eff_block} features, exceeding input dimension {dim}."
            )
        stages = []
        for s in range(depth):
            stride = 1 << s
            groups = eff_block // (2 * stride)
            stages.append((s, arr[s].reshape(n_blocks, groups, stride)))
        return stages, eff_block, n_blocks

    if isinstance(angles, (str, bytes)) or not isinstance(angles, Sequence):
        raise ValidationError(
            "angles must be a 3D array (depth, n_blocks, block_size // 2) or a sequence of stage "
            "arrays."
        )
    if len(angles) == 0:
        return [], (1 if req_block is None else req_block), 0

    stage_arrays = [jnp.asarray(theta) for theta in angles]
    first = stage_arrays[0]
    if first.ndim != 3:
        raise ValidationError(
            f"Each stage angle array must be 3D (n_blocks, groups, stride); got {first.shape}."
        )
    n_blocks = int(first.shape[0])
    inferred_block = 2 * int(first.shape[1]) * int(first.shape[2])
    eff_block = (
        inferred_block
        if block_size is None
        else _validate_positive_int(block_size, "block_size", minimum=2)
    )
    if eff_block & (eff_block - 1) != 0:
        raise ValidationError(f"block_size must be a power of 2 >= 2; got {eff_block}.")
    if eff_block != inferred_block:
        raise ValidationError(
            f"block_size ({eff_block}) does not match stage angle dimensions ({inferred_block})."
        )
    max_depth = int(round(math.log2(eff_block)))
    if len(stage_arrays) > max_depth:
        raise ValidationError(
            f"Number of stages ({len(stage_arrays)}) exceeds log2(block_size) ({max_depth})."
        )
    if n_blocks * eff_block > dim:
        raise ValidationError(
            f"angles cover {n_blocks * eff_block} features, exceeding input dimension {dim}."
        )
    stages = []
    for s, theta in enumerate(stage_arrays):
        stride = 1 << s
        groups = eff_block // (2 * stride)
        expected = (n_blocks, groups, stride)
        if tuple(int(d) for d in theta.shape) != expected:
            raise ValidationError(
                f"Stage {s} angle shape {theta.shape} does not match expected {expected}."
            )
        stages.append((s, theta))
    return stages, eff_block, n_blocks


def jax_butterfly_orthogonal_apply(
    x: Any,
    angles: Any,
    *,
    block_size: int | None = None,
    transpose: bool = False,
) -> Any:
    """Apply a depth-``log2(B)`` Givens-rotation butterfly operator in ``O(d log B)``.

    Operates along the last axis of ``x`` for arbitrary ``(*batch, d)`` shapes without
    allocating a dense ``d x d`` matrix. Setting ``transpose=True`` applies ``R(theta)^T``.
    """
    _, jnp = _import_jax()
    x_arr = jnp.asarray(x)
    if x_arr.ndim < 1:
        raise ValidationError(f"x must have at least 1 dimension; got shape {x_arr.shape}.")

    dim = int(x_arr.shape[-1])
    stages, eff_block, n_blocks = _normalize_butterfly_angles(angles, dim, block_size, jnp)
    if n_blocks == 0 or not stages:
        return x_arr

    active_dim = n_blocks * eff_block
    prefix_shape = x_arr.shape[:-1]
    head = x_arr[..., :active_dim].reshape(*prefix_shape, n_blocks, eff_block)
    tail = x_arr[..., active_dim:] if active_dim < dim else None

    ordered_stages = list(reversed(stages)) if transpose else stages
    for stage_idx, theta in ordered_stages:
        stride = 1 << stage_idx
        groups = eff_block // (2 * stride)
        ang = jnp.asarray(theta, dtype=head.dtype)
        if transpose:
            ang = -ang
        c = jnp.cos(ang)
        s = jnp.sin(ang)
        view = head.reshape(*prefix_shape, n_blocks, groups, 2, stride)
        x0 = view[..., 0, :]
        x1 = view[..., 1, :]
        y0 = c * x0 - s * x1
        y1 = s * x0 + c * x1
        head = jnp.stack((y0, y1), axis=-2).reshape(*prefix_shape, n_blocks, eff_block)

    head = head.reshape(*prefix_shape, active_dim)
    if tail is not None:
        return jnp.concatenate((head, tail), axis=-1)
    return head


def jax_butterfly_orthogonal_matrix(
    angles: Any,
    out_features: int,
    *,
    block_size: int | None = None,
) -> Any:
    """Materialize the exact special-orthogonal matrix ``R(theta) in SO(out_features)``."""
    _, jnp = _import_jax()
    dim = _validate_positive_int(out_features, "out_features")
    if hasattr(angles, "dtype"):
        ang_dtype = jnp.asarray(angles).dtype
        dtype = ang_dtype if jnp.issubdtype(ang_dtype, jnp.floating) else jnp.float32
    elif isinstance(angles, Sequence) and len(angles) > 0:
        ang_dtype = jnp.asarray(angles[0]).dtype
        dtype = ang_dtype if jnp.issubdtype(ang_dtype, jnp.floating) else jnp.float32
    else:
        dtype = jnp.float32
    eye = jnp.eye(dim, dtype=dtype)
    return jax_butterfly_orthogonal_apply(eye, angles, block_size=block_size, transpose=False).T


def merge_mpo_lora_weight(
    base_weight: Any,
    cores: Sequence[Any],
    *,
    scaling: float = 1.0,
) -> Any:
    """Fold an MPO-LoRA adapter update into a dense ``(out_features, in_features)`` weight."""
    _, jnp = _import_jax()
    scale = _validate_finite_float(scaling, "scaling")
    w = jnp.asarray(base_weight)
    if w.ndim != 2:
        raise ValidationError(f"base_weight must be 2D (out_features, in_features); got {w.shape}.")
    delta = jax_mpo_dense_weight(cores, in_features=int(w.shape[1]), out_features=int(w.shape[0]))
    return w + jnp.asarray(delta, dtype=w.dtype) * jnp.asarray(scale, dtype=w.dtype)


def unmerge_mpo_lora_weight(
    merged_weight: Any,
    cores: Sequence[Any],
    *,
    scaling: float = 1.0,
) -> Any:
    """Remove a folded MPO-LoRA update from a dense ``(out_features, in_features)`` weight."""
    _, jnp = _import_jax()
    scale = _validate_finite_float(scaling, "scaling")
    w = jnp.asarray(merged_weight)
    if w.ndim != 2:
        raise ValidationError(
            f"merged_weight must be 2D (out_features, in_features); got {w.shape}."
        )
    delta = jax_mpo_dense_weight(cores, in_features=int(w.shape[1]), out_features=int(w.shape[0]))
    return w - jnp.asarray(delta, dtype=w.dtype) * jnp.asarray(scale, dtype=w.dtype)


def merge_butterfly_oft_weight(
    base_weight: Any,
    angles: Any,
    *,
    block_size: int | None = None,
) -> Any:
    """Fold ``R(theta)`` into ``base_weight`` as ``R(theta) @ base_weight`` in ``O(d_out d_in log
    B)``.
    """
    _, jnp = _import_jax()
    w = jnp.asarray(base_weight)
    if w.ndim != 2:
        raise ValidationError(f"base_weight must be 2D (out_features, in_features); got {w.shape}.")
    return jax_butterfly_orthogonal_apply(w.T, angles, block_size=block_size, transpose=False).T


def unmerge_butterfly_oft_weight(
    merged_weight: Any,
    angles: Any,
    *,
    block_size: int | None = None,
) -> Any:
    """Apply ``R(theta)^T`` to restore ``base_weight`` from ``merged_weight``."""
    _, jnp = _import_jax()
    w = jnp.asarray(merged_weight)
    if w.ndim != 2:
        raise ValidationError(
            f"merged_weight must be 2D (out_features, in_features); got {w.shape}."
        )
    return jax_butterfly_orthogonal_apply(w.T, angles, block_size=block_size, transpose=True).T


def _build_flax_mpo_linear_cls() -> type:
    _, jnp, nn = _import_flax()

    class FlaxMPOLinear(nn.Module):
        """Flax Linen Matrix Product Operator (MPO) factorized linear layer."""

        out_features: int
        bond_dim: int = 4
        n_modes: int | None = None
        use_bias: bool = True
        dtype: Any = None
        param_dtype: Any = jnp.float32
        bias_init: Any = nn.initializers.zeros_init()

        @nn.compact
        def __call__(self, x: Any) -> Any:
            out_f = _validate_positive_int(self.out_features, "out_features")
            b_dim = _validate_positive_int(self.bond_dim, "bond_dim")
            x_arr = jnp.asarray(x)
            if x_arr.ndim < 1 or int(x_arr.shape[-1]) < 1:
                raise ValidationError(
                    f"Input x must have rank >= 1 and positive last dimension; got shape "
                    f"{x_arr.shape}."
                )
            in_f = int(x_arr.shape[-1])
            modes = _auto_mode_count(in_f, out_f, self.n_modes)
            in_dims = factorize_dimension(in_f, modes)
            out_dims = factorize_dimension(out_f, modes)
            bond_dims = _mpo_bond_schedule(out_dims, in_dims, b_dim)

            compute_dtype = (
                self.dtype
                if self.dtype is not None
                else jnp.result_type(x_arr.dtype, self.param_dtype)
            )
            x_compute = jnp.asarray(x_arr, dtype=compute_dtype)

            target_std = (1.0 / math.sqrt(float(in_f))) ** (1.0 / float(modes))
            cores = []
            for k in range(modes):
                r_l, r_r = bond_dims[k], bond_dims[k + 1]
                fan_scale = 1.0 / math.sqrt(float(max(1, r_l * in_dims[k])))
                std = min(target_std, fan_scale)
                core = self.param(
                    f"core_{k}",
                    nn.initializers.normal(stddev=std),
                    (r_l, out_dims[k], in_dims[k], r_r),
                    self.param_dtype,
                )
                cores.append(core)

            bias = (
                self.param("bias", self.bias_init, (out_f,), self.param_dtype)
                if self.use_bias
                else None
            )
            return jax_mpo_forward(
                x_compute,
                cores,
                bias=bias,
                in_dims=in_dims,
                out_dims=out_dims,
                in_features=in_f,
                out_features=out_f,
            )

    FlaxMPOLinear.__module__ = __name__
    return FlaxMPOLinear


def _build_flax_mpo_lora_linear_cls() -> type:
    jax, jnp, nn = _import_flax()

    class FlaxMPOLoRALinear(nn.Module):
        """Flax Linen MPO-LoRA adapter layer with zero-initialized final MPO core."""

        out_features: int
        bond_dim: int = 4
        alpha: float = 8.0
        n_modes: int | None = None
        use_bias: bool = True
        freeze_base: bool = True
        dtype: Any = None
        param_dtype: Any = jnp.float32
        kernel_init: Any = nn.initializers.lecun_normal()
        bias_init: Any = nn.initializers.zeros_init()

        @nn.compact
        def __call__(self, x: Any) -> Any:
            out_f = _validate_positive_int(self.out_features, "out_features")
            b_dim = _validate_positive_int(self.bond_dim, "bond_dim")
            alpha_f = _validate_finite_float(self.alpha, "alpha")
            if alpha_f <= 0.0:
                raise ValidationError(f"alpha must be strictly positive; got {alpha_f}.")

            x_arr = jnp.asarray(x)
            if x_arr.ndim < 1 or int(x_arr.shape[-1]) < 1:
                raise ValidationError(
                    f"Input x must have rank >= 1 and positive last dimension; got shape "
                    f"{x_arr.shape}."
                )
            in_f = int(x_arr.shape[-1])
            compute_dtype = (
                self.dtype
                if self.dtype is not None
                else jnp.result_type(x_arr.dtype, self.param_dtype)
            )
            x_compute = jnp.asarray(x_arr, dtype=compute_dtype)

            kernel = self.param("kernel", self.kernel_init, (in_f, out_f), self.param_dtype)
            if self.freeze_base:
                kernel = jax.lax.stop_gradient(kernel)
            base_out = jnp.matmul(x_compute, jnp.asarray(kernel, dtype=compute_dtype))
            if self.use_bias:
                bias = self.param("bias", self.bias_init, (out_f,), self.param_dtype)
                if self.freeze_base:
                    bias = jax.lax.stop_gradient(bias)
                base_out = base_out + jnp.asarray(bias, dtype=compute_dtype)

            modes = _auto_mode_count(in_f, out_f, self.n_modes)
            in_dims = factorize_dimension(in_f, modes)
            out_dims = factorize_dimension(out_f, modes)
            bond_dims = _mpo_bond_schedule(out_dims, in_dims, b_dim)

            cores = []
            for k in range(modes):
                r_l, r_r = bond_dims[k], bond_dims[k + 1]
                if k == modes - 1:
                    init_fn = nn.initializers.zeros_init()
                else:
                    std = 1.0 / math.sqrt(float(max(1, r_l * in_dims[k])))
                    init_fn = nn.initializers.normal(stddev=std)
                core = self.param(
                    f"mpo_core_{k}",
                    init_fn,
                    (r_l, out_dims[k], in_dims[k], r_r),
                    self.param_dtype,
                )
                cores.append(core)

            delta = jax_mpo_forward(
                x_compute,
                cores,
                in_dims=in_dims,
                out_dims=out_dims,
                in_features=in_f,
                out_features=out_f,
            )
            scaling = alpha_f / float(b_dim)
            return base_out + delta * jnp.asarray(scaling, dtype=compute_dtype)

    FlaxMPOLoRALinear.__module__ = __name__
    return FlaxMPOLoRALinear


def _build_flax_butterfly_oft_linear_cls() -> type:
    jax, jnp, nn = _import_flax()

    class FlaxButterflyOFTLinear(nn.Module):
        """Flax Linen Butterfly-OFT adapter applying a special-orthogonal Givens circuit."""

        out_features: int
        block_size: int = 16
        depth: int | None = None
        use_bias: bool = True
        freeze_base: bool = True
        dtype: Any = None
        param_dtype: Any = jnp.float32
        kernel_init: Any = nn.initializers.lecun_normal()
        bias_init: Any = nn.initializers.zeros_init()

        @nn.compact
        def __call__(self, x: Any) -> Any:
            out_f = _validate_positive_int(self.out_features, "out_features")
            eff_block, eff_depth, num_blocks = _resolve_butterfly_block_and_depth(
                out_f, self.block_size, self.depth
            )

            x_arr = jnp.asarray(x)
            if x_arr.ndim < 1 or int(x_arr.shape[-1]) < 1:
                raise ValidationError(
                    f"Input x must have rank >= 1 and positive last dimension; got shape "
                    f"{x_arr.shape}."
                )
            in_f = int(x_arr.shape[-1])
            compute_dtype = (
                self.dtype
                if self.dtype is not None
                else jnp.result_type(x_arr.dtype, self.param_dtype)
            )
            x_compute = jnp.asarray(x_arr, dtype=compute_dtype)

            kernel = self.param("kernel", self.kernel_init, (in_f, out_f), self.param_dtype)
            if self.freeze_base:
                kernel = jax.lax.stop_gradient(kernel)
            linear_out = jnp.matmul(x_compute, jnp.asarray(kernel, dtype=compute_dtype))

            if eff_depth > 0 and num_blocks > 0:
                angles = self.param(
                    "angles",
                    nn.initializers.zeros_init(),
                    (eff_depth, num_blocks, eff_block // 2),
                    self.param_dtype,
                )
                rotated = jax_butterfly_orthogonal_apply(
                    linear_out, angles, block_size=eff_block, transpose=False
                )
            else:
                rotated = linear_out

            if self.use_bias:
                bias = self.param("bias", self.bias_init, (out_f,), self.param_dtype)
                if self.freeze_base:
                    bias = jax.lax.stop_gradient(bias)
                rotated = rotated + jnp.asarray(bias, dtype=compute_dtype)
            return rotated

    FlaxButterflyOFTLinear.__module__ = __name__
    return FlaxButterflyOFTLinear


_FLAX_CLASS_CACHE: dict[str, type] = {}
_LAZY_FLAX_CLASSES = frozenset(
    {
        "FlaxButterflyOFTLinear",
        "FlaxMPOLinear",
        "FlaxMPOLoRALinear",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_FLAX_CLASSES:
        cached = _FLAX_CLASS_CACHE.get(name)
        if cached is not None:
            return cached
        builders = {
            "FlaxMPOLinear": _build_flax_mpo_linear_cls,
            "FlaxMPOLoRALinear": _build_flax_mpo_lora_linear_cls,
            "FlaxButterflyOFTLinear": _build_flax_butterfly_oft_linear_cls,
        }
        cls = builders[name]()
        _FLAX_CLASS_CACHE[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | _LAZY_FLAX_CLASSES)


__all__ = [
    "FlaxButterflyOFTLinear",  # noqa: F822
    "FlaxMPOLinear",  # noqa: F822
    "FlaxMPOLoRALinear",  # noqa: F822
    "init_mpo_cores_from_dense",
    "jax_butterfly_orthogonal_apply",
    "jax_butterfly_orthogonal_matrix",
    "jax_mpo_dense_weight",
    "jax_mpo_forward",
    "merge_butterfly_oft_weight",
    "merge_mpo_lora_weight",
    "unmerge_butterfly_oft_weight",
    "unmerge_mpo_lora_weight",
]
