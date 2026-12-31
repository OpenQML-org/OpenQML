"""Shared native compute primitives, numerical contracts and bounded plan reuse.

The kernel owns policies and immutable metadata, never model tensors or device
contexts. PyTorch and JAX continue to own their compiled graphs and gradients.
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
from functools import lru_cache, wraps
from numbers import Integral, Real
from pathlib import Path, PurePosixPath
from threading import RLock
from types import MappingProxyType
from typing import NamedTuple
from weakref import ReferenceType

import numpy as np

from ..errors import NumericalError, ResourceError, ValidationError
from ._cache import SingleFlightCache, _cache_key

_NUMPY_LEGACY_SOLVE = np.__version__.startswith("1.")
_NDARRAY = np.ndarray
_NP_GENERIC = np.generic
_SYS_MODULES = sys.modules
_FLOAT16 = np.dtype(np.float16)
_FLOAT32 = np.dtype(np.float32)
_FLOAT64 = np.dtype(np.float64)
_COMPLEX64 = np.dtype(np.complex64)
_COMPLEX128 = np.dtype(np.complex128)
_NP_FLOATING_PASSTHROUGH = frozenset((_FLOAT32, _FLOAT64))
_NP_LINALG_PASSTHROUGH = frozenset((_FLOAT32, _FLOAT64, _COMPLEX64, _COMPLEX128))
_SCIPY_EXPM = None
_NORM_FUNC = None

__all__ = (
    "ComputeKernel",
    "ComputePolicy",
    "KernelOps",
    "RealOps",
    "compute_context",
    "compute_operation",
    "configure_compute",
    "floating_array",
    "get_compute_kernel",
    "memory_budget",
    "check_qubit_memory_budget",
)


def _torch_compiling():
    if "torch._dynamo" not in _SYS_MODULES:
        return False
    from torch._dynamo import is_compiling

    if not is_compiling():
        return False
    from ._torch import _dynamo_tracing

    return _dynamo_tracing()


def _torch_transforming(torch):
    return torch._C._are_functorch_transforms_active()


def _jax_tracing():
    from jax._src.core import trace_state_clean

    return not trace_state_clean()


def _torch_stream_capturing(torch, device):
    if device.type != "cuda":
        return False
    try:
        if not torch.cuda.is_available():
            return False
        with torch.cuda.device(device):
            return torch.cuda.is_current_stream_capturing()
    except (RuntimeError, OSError, ValueError):
        return False


def _torch_capturing(value):
    if _torch_compiling():
        return True
    torch = _SYS_MODULES.get("torch")
    if torch is None:
        return False
    if (
        value.is_meta
        or isinstance(value, torch._subclasses.FakeTensor)
        or _torch_transforming(torch)
    ):
        return True
    # AOT Autograd can wrap fake inputs in functional tensors before tracing
    # the internals of a custom autograd function.
    from torch._subclasses.functional_tensor import FunctionalTensor

    return isinstance(value, FunctionalTensor) or _torch_stream_capturing(torch, value.device)


def _torch_checkpointing(value):
    torch = _SYS_MODULES["torch"]
    return torch.is_grad_enabled() and (
        _torch_compiling()
        or not (
            _torch_transforming(torch)
            or (isinstance(value, torch.Tensor) and _torch_capturing(value))
        )
    )


def _array_backend(value):
    """Recognize real native arrays without importing a framework for user data."""
    value_type = type(value)
    if value_type is _NDARRAY:
        return "numpy"
    torch = _SYS_MODULES.get("torch")
    if torch is not None and isinstance(value, getattr(torch, "Tensor", ())):
        return "torch"
    # Dynamo treats host sequences and NumPy constants specially. Their
    # backend is already known, including on versions that cannot inspect them.
    if isinstance(value, (_NDARRAY, _NP_GENERIC, tuple, list, int, float, complex, str, bytes)):
        return "numpy"
    if hasattr(value, "dtype") and value_type.__module__.startswith(("jax.", "jaxlib.")):
        jax = _SYS_MODULES.get("jax")
        if jax is not None and isinstance(value, (jax.Array, jax.core.Tracer)):
            return "jax"
    return "numpy"


def _namespace(xp, backend, *values):
    if backend is None:
        if xp is np:
            return np, "numpy"
        if xp is not None:
            return xp, "torch" if xp.__name__ == "torch" else "jax"
        backend = "numpy"
        for value in values:
            if type(value) is _NDARRAY or value is None:
                continue
            name = _array_backend(value)
            if name != "numpy":
                if backend != "numpy" and backend != name:
                    raise ValidationError("Use one tensor framework per computation.")
                backend = name
    if xp is None:
        if backend == "numpy":
            return np, "numpy"
        if backend == "torch":
            import torch as xp
        elif backend == "jax":
            import jax.numpy as xp
        else:
            xp = np
    return xp, backend


@lru_cache(maxsize=1)
def _jax_asarray_device():
    """Observe the installed converter instead of assuming a newer JAX API."""
    import inspect

    import jax.numpy as jnp

    return "device" in inspect.signature(jnp.asarray).parameters


def _positive(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValidationError(f"{name} must be a finite real number.")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"{name} must be a finite real number.") from exc
    if not -float("inf") < value < float("inf") or value < 0 or (value == 0 and not zero):
        raise ValidationError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}.")
    return value


def _is_numpy_finite(array):
    if array.size == 0 or array.dtype.kind in "biu":
        return True
    return bool(np.isfinite(array).all())


def _get_scipy_expm():
    global _SCIPY_EXPM
    if _SCIPY_EXPM is None:
        from scipy.linalg import expm as _expm

        _SCIPY_EXPM = _expm
    return _SCIPY_EXPM


def _get_vector_norm():
    global _NORM_FUNC
    if _NORM_FUNC is None:
        from ._norms import vector_norm

        _NORM_FUNC = vector_norm
    return _NORM_FUNC


@dataclass(frozen=True)
class ComputePolicy:
    """Process-wide ceilings; operation-specific budgets can always be tighter.

    max_memory_mb limits modeled primal workspaces, not process RSS, allocator
    pools, autodiff tapes or vendor workspaces. None preserves caller budgets.
    Numerical tolerances apply to provider validation, not approximation of
    circuits or stopping criteria selected by individual solvers.
    """

    max_memory_mb: float | None = None
    cache_entries: int = 256
    cache_bytes: int = 8 * 2**20
    validation_atol: float = 1e-6
    validation_rtol: float = 1e-7

    def __post_init__(self):
        if self.max_memory_mb is not None:
            object.__setattr__(
                self, "max_memory_mb", _positive(self.max_memory_mb, "max_memory_mb")
            )
        for name in ("cache_entries", "cache_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValidationError(f"{name} must be a nonnegative integer.")
            object.__setattr__(self, name, int(value))
        for name in ("validation_atol", "validation_rtol"):
            object.__setattr__(self, name, _positive(getattr(self, name), name, zero=True))


_METADATA_SCALAR_TYPES = frozenset((bool, int, float, complex, str, bytes))
_DATACLASS_FIELD_NAMES: dict[type, tuple[str, ...]] = {}


def _metadata_size(value):
    """Count retained Python metadata and reject tensor/autograd ownership."""
    pending, seen, size = [value], {}, 0
    scalar_types = _METADATA_SCALAR_TYPES
    field_cache = _DATACLASS_FIELD_NAMES
    getsizeof = sys.getsizeof
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in seen:
            continue
        # Retain visited objects until counting ends, including values returned
        # by descriptors, so temporary object IDs cannot be recycled.
        seen[identity] = current
        size += getsizeof(current)
        cls = type(current)
        if current is None or cls in scalar_types or cls is ReferenceType:
            continue
        if cls is tuple or cls is frozenset or isinstance(current, (tuple, frozenset)):
            pending.extend(current)
            continue
        fnames = field_cache.get(cls)
        if fnames is None:
            if is_dataclass(current) and current.__dataclass_params__.frozen:
                fnames = tuple(f.name for f in fields(cls))
                field_cache[cls] = fnames
            else:
                raise ValidationError(
                    "Shared compute caches accept immutable metadata, not arrays or tensors."
                )
        d = getattr(current, "__dict__", None)
        if d is not None:
            size += getsizeof(d)
            for name in fnames:
                pending.append(d[name] if name in d else getattr(current, name))
        else:
            for name in fnames:
                pending.append(getattr(current, name))
    return size


def _broadcast_shape(shapes):
    result = ()
    for shape in shapes:
        if not shape:
            continue
        if not result:
            result = shape
            continue
        if shape == result:
            continue
        lr = len(result)
        ls = len(shape)
        width = lr if lr >= ls else ls
        left = (1,) * (width - lr) + result if lr < width else result
        right = (1,) * (width - ls) + shape if ls < width else shape
        out = []
        for a, b in zip(left, right, strict=True):
            if a == b:
                out.append(a)
            elif a == 1:
                out.append(b)
            elif b == 1:
                out.append(a)
            else:
                raise ValidationError("Compute batch dimensions cannot be broadcast.")
        result = tuple(out)
    return result


def _parse_einsum_equation(equation, plans=None):
    if plans is None:
        return _build_einsum_equation(equation)
    return plans.get_direct(("einsum-equation", equation), lambda: _build_einsum_equation(equation))


def _build_einsum_equation(equation):
    compact = equation.replace(" ", "") if " " in equation else equation
    source, arrow, output = compact.partition("->")
    terms = tuple(source.split(","))
    parsed_terms = tuple(term.partition("...") for term in terms)
    out_parts = output.partition("...") if arrow else None
    out_labels = (out_parts[0] + out_parts[2]) if out_parts is not None else None
    out_unique = out_labels is None or len(set(out_labels)) == len(out_labels)
    single_labels = (
        tuple(sorted(c for c, n in Counter(source).items() if n == 1 and c not in ",."))
        if not arrow
        else None
    )
    return parsed_terms, arrow, out_parts, out_labels, out_unique, single_labels


def _einsum_shape(equation, shapes, plans=None):
    parsed_terms, arrow, out_parts, out_labels, out_unique, single_labels = _parse_einsum_equation(
        equation, plans
    )
    if len(parsed_terms) != len(shapes):
        raise ValidationError("Contraction operands do not match the equation.")
    ellipses = []
    sizes = {}
    for (before, ellipsis, after), shape in zip(parsed_terms, shapes, strict=True):
        lb = len(before)
        la = len(after)
        width = len(shape) - (lb + la)
        if width < 0 or (not ellipsis and width):
            raise ValidationError("Contraction dimensions do not match the equation.")
        if ellipsis:
            ellipses.append(shape[lb : lb + width])
        selected = shape[:lb] + (shape[-la:] if la else ())
        labels = before + after
        local = {}
        for label, extent in zip(labels, selected, strict=True):
            if label in local and local[label] != extent:
                raise ValidationError("Repeated contraction axes must have equal extents.")
            prev = sizes.get(label)
            if prev is not None and prev != extent and prev != 1 and extent != 1:
                raise ValidationError("Shared contraction axes cannot be broadcast.")
            local[label] = extent
            if prev is None or prev == 1:
                sizes[label] = extent
    batch = _broadcast_shape(ellipses) if ellipses else ()
    if not arrow:
        return batch + tuple(sizes[label] for label in single_labels if label in sizes)
    if not out_unique:
        raise ValidationError("Contraction output axes must be unique.")
    before, ellipsis, after = out_parts
    for label in out_labels:
        if label not in sizes:
            raise ValidationError("Contraction output references an unknown axis.")
    return (
        tuple(sizes[label] for label in before)
        + (batch if ellipsis else ())
        + tuple(sizes[label] for label in after)
    )


_HOST_TABLE_NAMESPACE = object()
_EXECUTION_PLAN_NAMESPACE = object()
_DIRECT_PLAN_LOOKUP = object()
_WAVEFORM_CACHE_SCOPES = ("GaussianDRAG", "CosineTapered", "Square")


def _host_table_size(value):
    """Account only immutable, owned numeric host tables, never live tensors."""
    if value is None:
        return sys.getsizeof(value)
    if isinstance(value, tuple):
        return sys.getsizeof(value) + sum(_host_table_size(item) for item in value)
    if (
        type(value) is not np.ndarray
        or value.flags.writeable
        or not value.flags.owndata
        or value.dtype.hasobject
    ):
        raise ValidationError("Host execution tables must be immutable owned numeric arrays.")
    return max(sys.getsizeof(value), value.nbytes)


def _execution_plan_size(key, value, limit):
    """Bound the owned structural graph without touching model/device state.

    Unlike public metadata plans, an adaptive plan retains its immutable IR,
    nested subplans and occasionally owned host tables. Unknown objects and
    mutable numerical buffers bypass the cache instead of breaking execution.
    """
    pending, seen, size = [key, value], {}, 256
    while pending and size <= limit:
        current = pending.pop()
        identity = id(current)
        if identity in seen:
            continue
        seen[identity] = current
        size += sys.getsizeof(current)
        if size > limit:
            return size
        cls = type(current)
        if current is None or cls in _METADATA_SCALAR_TYPES or cls is ReferenceType:
            continue
        if isinstance(current, np.generic) and not current.dtype.hasobject:
            continue
        if cls is np.ndarray:
            if current.flags.writeable or current.dtype.hasobject:
                return limit + 1
            if current.base is not None:
                # A borrowed buffer can be writable even when its view is not.
                # Only an inspectable immutable NumPy base is eligible.
                if type(current.base) is not np.ndarray:
                    return limit + 1
                pending.append(current.base)
            continue
        if isinstance(current, (tuple, frozenset)) or cls is list:
            pending.extend(current)
            continue
        if cls is dict or cls is MappingProxyType:
            if cls is MappingProxyType:
                size += 96 * len(current)
                if size > limit:
                    return size
            for k, v in current.items():
                pending.extend((k, v))
            continue
        if (
            not cls.__module__.startswith("openqml.")
            or not is_dataclass(current)
            or not current.__dataclass_params__.frozen
        ):
            return limit + 1
        data = getattr(current, "__dict__", None)
        if data is not None:
            pending.append(data)
        for spec in fields(current):
            if data is None or spec.name not in data:
                pending.append(getattr(current, spec.name))
    return size


def _plan_entry_size(key, value, limit):
    if key[0] is _HOST_TABLE_NAMESPACE:
        return 256 + _metadata_size(key[1:]) + _host_table_size(value)
    if key[0] is _EXECUTION_PLAN_NAMESPACE:
        return _execution_plan_size(key[1:], value, limit)
    return 256 + _metadata_size(key) + _metadata_size(value)


class _PlanCache(SingleFlightCache):
    def __init__(self, policy):
        max_bytes = policy.cache_bytes
        if policy.max_memory_mb is not None:
            max_bytes = min(max_bytes, _byte_budget(policy.max_memory_mb).max_bytes)
        super().__init__(
            policy.cache_entries,
            max_bytes,
            lambda key, value: _plan_entry_size(key, value, max_bytes),
            scopes=_WAVEFORM_CACHE_SCOPES,
        )

    def get_direct(self, key, build):
        # Separate direct plan keys from other cache namespaces while
        # preserving the types of all immutable shape components.
        return self._get(key, (_DIRECT_PLAN_LOOKUP, _cache_key(key)), build)


class _ByteBudget(NamedTuple):
    memory_mb: float
    max_bytes: int


def _byte_budget(memory_mb):
    numerator, denominator = memory_mb.as_integer_ratio()
    return _ByteBudget(memory_mb, (numerator << 20) // denominator)


@dataclass(frozen=True)
class _BinaryGEMM:
    left_axes: tuple
    right_axes: tuple
    left_expand: tuple
    right_expand: tuple
    left_matrix: tuple
    right_matrix: tuple
    natural_shape: tuple
    output_axes: tuple
    output_shape: tuple
    left_transpose: bool = True
    right_transpose: bool = True
    out_transpose: bool = True
    is_direct_matmul: bool = False

    @classmethod
    def compile(cls, equation, shapes):
        compact = equation.replace(" ", "") if " " in equation else equation
        source, arrow, target = compact.partition("->")
        terms = source.split(",")
        if len(terms) != 2:
            return None
        widths = [len(s) - len(t.replace("...", "")) for t, s in zip(terms, shapes, strict=True)]
        if min(widths) < 0:
            return None
        ellipsis = tuple(f"#{i}" for i in range(max(widths)))
        labels = []
        for term, width in zip(terms, widths, strict=True):
            before, dot, after = term.partition("...")
            if width and not dot:
                return None
            row = tuple(before) + (ellipsis[-width:] if width else ()) + tuple(after)
            if len(set(row)) != len(row):
                return None
            labels.append(row)
        if arrow:
            before, dot, after = target.partition("...")
            output = tuple(before) + (ellipsis if dot else ()) + tuple(after)
        else:
            counts = Counter(x for row in labels for x in row)
            output = ellipsis + tuple(
                sorted(x for x, n in counts.items() if n == 1 and x[0] != "#")
            )
        left, right = labels
        if len(set(output)) != len(output) or set(output) - set(left + right):
            return None
        sizes = {}
        for row, shape in zip(labels, shapes, strict=True):
            for label, extent in zip(row, shape, strict=True):
                if label in sizes and sizes[label] != extent and sizes[label] != 1 and extent != 1:
                    return None
                sizes[label] = extent if sizes.get(label, 1) == 1 else sizes[label]
        batch = tuple(x for x in output if x in left and x in right)
        contracted = tuple(x for x in left if x in right and x not in output)
        a = tuple(x for x in left if x not in batch + contracted)
        b = tuple(x for x in right if x not in batch + contracted)
        if set(a + b) - set(output):
            return None
        natural = batch + a + b
        if set(natural) != set(output):
            return None
        k = math.prod(sizes[x] for x in contracted)
        expand = tuple(
            tuple(sizes[x] if x in contracted else n for x, n in zip(row, shape, strict=True))
            for row, shape in zip(labels, shapes, strict=True)
        )
        batches = tuple(
            tuple(shape[row.index(x)] for x in batch)
            for row, shape in zip(labels, shapes, strict=True)
        )
        left_axes = tuple(left.index(x) for x in batch + a + contracted)
        right_axes = tuple(right.index(x) for x in batch + contracted + b)
        left_matrix = batches[0] + (math.prod(sizes[x] for x in a), k)
        right_matrix = batches[1] + (k, math.prod(sizes[x] for x in b))
        natural_shape = tuple(sizes[x] for x in natural)
        output_axes = tuple(natural.index(x) for x in output)
        output_shape = tuple(sizes[x] for x in output)
        left_t = left_axes != tuple(range(len(left_axes)))
        right_t = right_axes != tuple(range(len(right_axes)))
        out_t = output_axes != tuple(range(len(output_axes)))
        direct = (
            bool(output_shape)
            and not left_t
            and not right_t
            and not out_t
            and expand[0] == shapes[0] == left_matrix
            and expand[1] == shapes[1] == right_matrix
            and natural_shape == output_shape
        )
        return cls(
            left_axes,
            right_axes,
            expand[0],
            expand[1],
            left_matrix,
            right_matrix,
            natural_shape,
            output_axes,
            output_shape,
            left_t,
            right_t,
            out_t,
            direct,
        )

    def apply(self, left, right):
        if self.is_direct_matmul:
            return np.matmul(left, right)
        if left.shape != self.left_expand:
            left = np.broadcast_to(left, self.left_expand)
        if right.shape != self.right_expand:
            right = np.broadcast_to(right, self.right_expand)
        if self.left_transpose:
            left = left.transpose(self.left_axes)
        if left.shape != self.left_matrix:
            left = left.reshape(self.left_matrix)
        if self.right_transpose:
            right = right.transpose(self.right_axes)
        if right.shape != self.right_matrix:
            right = right.reshape(self.right_matrix)
        result = np.matmul(left, right)
        if result.shape != self.natural_shape:
            result = result.reshape(self.natural_shape)
        if not self.output_shape:
            return result[()]
        return result.transpose(self.output_axes) if self.out_transpose else result


def _fast_tiny_binary_einsum(equation, left, right):
    """Direct BLAS dispatch for common canonical 2-operand NumPy contractions."""
    if equation == "ij,jk->ik":
        if left.ndim == 2 and right.ndim == 2 and left.shape[1] == right.shape[0]:
            return np.matmul(left, right)
    elif equation == "ij,kj->ik":
        if left.ndim == 2 and right.ndim == 2 and left.shape[1] == right.shape[1]:
            return np.matmul(left, right.T)
    elif equation == "ji,jk->ik":
        if left.ndim == 2 and right.ndim == 2 and left.shape[0] == right.shape[0]:
            return np.matmul(left.T, right)
    elif equation == "ji,kj->ik":
        if left.ndim == 2 and right.ndim == 2 and left.shape[0] == right.shape[1]:
            return np.matmul(left.T, right.T)
    elif equation == "bij,bjk->bik":
        if (
            left.ndim == 3
            and right.ndim == 3
            and left.shape[0] == right.shape[0]
            and left.shape[2] == right.shape[1]
        ):
            return np.matmul(left, right)
    elif equation == "bij,bkj->bik":
        if (
            left.ndim == 3
            and right.ndim == 3
            and left.shape[0] == right.shape[0]
            and left.shape[2] == right.shape[2]
        ):
            return np.matmul(left, right.swapaxes(-1, -2))
    elif equation == "...ij,...jk->...ik":
        if left.ndim >= 2 and right.ndim >= 2 and left.shape[-1] == right.shape[-2]:
            return np.matmul(left, right)
    elif equation == "...ij,...kj->...ik":
        if left.ndim >= 2 and right.ndim >= 2 and left.shape[-1] == right.shape[-1]:
            return np.matmul(left, right.swapaxes(-1, -2))
    elif equation == "ij,j->i":
        if left.ndim == 2 and right.ndim == 1 and left.shape[1] == right.shape[0]:
            return np.matmul(left, right)
    elif equation == "i,i->":
        if left.ndim == 1 and right.ndim == 1 and left.shape[0] == right.shape[0]:
            return np.dot(left, right)
    return None


def _tensordot_plan(left_shape, right_shape, axes_key, plans=None):
    if plans is None:
        return _build_tensordot_plan(left_shape, right_shape, axes_key)
    return plans.get_direct(
        ("tensordot", (left_shape, right_shape, axes_key)),
        lambda: _build_tensordot_plan(left_shape, right_shape, axes_key),
    )


def _build_tensordot_plan(left_shape, right_shape, axes_key):
    """Precompute permutation and GEMM reshape metadata for NumPy tensordot."""
    na = len(left_shape)
    nb = len(right_shape)
    if type(axes_key) is int:
        if axes_key < 0:
            raise ValidationError("tensordot integer axes must be nonnegative.")
        if axes_key > na or axes_key > nb:
            raise ValidationError("tensordot axes exceed operand dimensions.")
        axes_a = tuple(range(na - axes_key, na))
        axes_b = tuple(range(0, axes_key))
    else:
        raw_a, raw_b = axes_key
        axes_a = tuple(a + na if a < 0 else a for a in raw_a)
        axes_b = tuple(b + nb if b < 0 else b for b in raw_b)
        if len(axes_a) != len(axes_b):
            raise ValidationError("tensordot axes sequences must have equal length.")
        if len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b):
            raise ValidationError("tensordot axes must be unique per operand.")
        if any(a < 0 or a >= na for a in axes_a) or any(b < 0 or b >= nb for b in axes_b):
            raise ValidationError("tensordot axis out of bounds.")
    for a, b in zip(axes_a, axes_b, strict=True):
        if left_shape[a] != right_shape[b]:
            raise ValidationError("shape-mismatch for sum in tensordot.")
    set_a = set(axes_a)
    set_b = set(axes_b)
    free_a = tuple(i for i in range(na) if i not in set_a)
    free_b = tuple(i for i in range(nb) if i not in set_b)
    perm_a = free_a + axes_a
    perm_b = axes_b + free_b
    need_ta = perm_a != tuple(range(na))
    need_tb = perm_b != tuple(range(nb))
    n2 = math.prod(left_shape[i] for i in axes_a)
    m = math.prod(left_shape[i] for i in free_a)
    n = math.prod(right_shape[i] for i in free_b)
    out_shape = tuple(left_shape[i] for i in free_a) + tuple(right_shape[i] for i in free_b)
    return perm_a, (m, n2), perm_b, (n2, n), out_shape, need_ta, need_tb


def _normalize_tensordot_axes(axes):
    if isinstance(axes, bool):
        raise ValidationError("tensordot axes cannot be boolean.")
    if isinstance(axes, Integral):
        return int(axes)
    try:
        axes_a, axes_b = axes
    except (TypeError, ValueError) as exc:
        raise ValidationError("tensordot axes must be an int or a pair of axis sequences.") from exc

    def _as_axis_tuple(spec):
        if isinstance(spec, bool):
            raise ValidationError("tensordot axes cannot be boolean.")
        if isinstance(spec, Integral):
            return (int(spec),)
        try:
            iterator = iter(spec)
        except TypeError as exc:
            raise ValidationError(
                "tensordot axes must be an int or a pair of axis sequences."
            ) from exc
        out = []
        for x in iterator:
            if isinstance(x, bool) or not isinstance(x, Integral):
                raise ValidationError("tensordot axis entries must be integers, not booleans.")
            out.append(int(x))
        return tuple(out)

    return (_as_axis_tuple(axes_a), _as_axis_tuple(axes_b))


def _numpy_kron_fast(left, right):
    """Broadcast-multiply Kronecker product without np.kron wrapper overhead."""
    nd_l = left.ndim
    nd_r = right.ndim
    if nd_l == 2 and nd_r == 2:
        m, n = left.shape
        p, q = right.shape
        return (left[:, None, :, None] * right[None, :, None, :]).reshape(m * p, n * q)
    if nd_l == 1 and nd_r == 1:
        return (left[:, None] * right[None, :]).reshape(left.shape[0] * right.shape[0])
    if nd_l == 0 or nd_r == 0:
        return left * right
    nd = nd_l if nd_l >= nd_r else nd_r
    sl = (1,) * (nd - nd_l) + left.shape if nd_l < nd else left.shape
    sr = (1,) * (nd - nd_r) + right.shape if nd_r < nd else right.shape
    l_view = left.reshape(tuple(d for x in sl for d in (x, 1)))
    r_view = right.reshape(tuple(d for x in sr for d in (1, x)))
    out_shape = tuple(a * b for a, b in zip(sl, sr, strict=True))
    return (l_view * r_view).reshape(out_shape)


def _randomized_svd_numpy(matrix, rank, oversampling, n_iter, rng):
    """Halko-Martinsson-Tropp randomized SVD with QR-stabilized subspace iteration."""
    rows, columns = matrix.shape
    k = min(rank + oversampling, min(rows, columns))
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    is_complex = matrix.dtype.kind == "c"
    transpose_mode = columns > rows
    work = (
        matrix.conj().T
        if (transpose_mode and is_complex)
        else (matrix.T if transpose_mode else matrix)
    )
    m, n = work.shape
    omega = gen.standard_normal((n, k))
    if is_complex:
        omega = omega + 1j * gen.standard_normal((n, k))
    if work.dtype == _FLOAT32:
        omega = omega.astype(_FLOAT32, copy=False)
    elif work.dtype == _COMPLEX64:
        omega = omega.astype(_COMPLEX64, copy=False)
    q, _ = np.linalg.qr(np.matmul(work, omega), mode="reduced")
    if n_iter > 0:
        wh = work.conj().T if is_complex else work.T
        for _ in range(n_iter):
            z, _ = np.linalg.qr(np.matmul(wh, q), mode="reduced")
            q, _ = np.linalg.qr(np.matmul(work, z), mode="reduced")
    qh = q.conj().T if is_complex else q.T
    b = np.matmul(qh, work)
    ub, s, vh = np.linalg.svd(b, full_matrices=False)
    u = np.matmul(q, ub)
    u = u[:, :rank]
    s = s[:rank]
    vh = vh[:rank, :]
    if transpose_mode:
        u_out = vh.conj().T if is_complex else vh.T
        vh_out = u.conj().T if is_complex else u.T
        return u_out, s, vh_out
    return u, s, vh


def _linalg_value(value, xp, backend):
    if backend == "numpy":
        if value.dtype in _NP_LINALG_PASSTHROUGH:
            return value
        if value.dtype == _FLOAT16:
            return value.astype(_FLOAT32)
        return value
    if backend == "torch":
        if value.dtype in (xp.float16, xp.bfloat16):
            return value.float()
        if hasattr(xp, "complex32") and value.dtype == xp.complex32:
            return value.to(xp.complex64)
        if not (value.dtype.is_floating_point or value.dtype.is_complex):
            return value.to(xp.float64)
        return value
    if backend == "jax" and (value.dtype == xp.float16 or value.dtype == xp.bfloat16):
        return value.astype(xp.float32)
    return value


def _promote_torch_pair(left, right, xp):
    if left.dtype == right.dtype:
        return left, right
    common = xp.result_type(left, right)
    if hasattr(xp, "complex32") and common == xp.complex32:
        common = xp.complex64
    return left.to(dtype=common), right.to(dtype=common)


class ComputeKernel:
    """One compute service for simulation, tensor networks, AI and finance."""

    _telemetry_enabled = False

    def __init__(self, policy=None):
        self._source_id = id(self)
        self._policy = ComputePolicy() if policy is None else policy
        if not isinstance(self.policy, ComputePolicy):
            raise ValidationError("policy must be ComputePolicy.")
        if self.policy.max_memory_mb is None:
            self._memory_bytes = None
        else:
            numerator, denominator = self.policy.max_memory_mb.as_integer_ratio()
            self._memory_bytes = (numerator << 20) // denominator
        self._default_budget = _ByteBudget(
            min(256.0, self.policy.max_memory_mb)
            if self.policy.max_memory_mb is not None
            else 256.0,
            min(256 << 20, self._memory_bytes) if self._memory_bytes is not None else 256 << 20,
        )
        self._plans = _PlanCache(self.policy)
        self._telemetry_lock = RLock()
        self._telemetry_enabled = False
        self._telemetry_counts = {}
        self._telemetry_bytes = {}

    @property
    def policy(self):
        return self._policy

    def enable_telemetry(self, enabled: bool = True):
        """Toggle lightweight per-operation call and byte accounting."""
        lock = getattr(self, "_telemetry_lock", None)
        if lock is None:
            lock = RLock()
            self._telemetry_lock = lock
        with lock:
            if not hasattr(self, "_telemetry_counts"):
                self._telemetry_counts = {}
                self._telemetry_bytes = {}
            self._telemetry_enabled = bool(enabled)

    def reset_telemetry(self):
        """Clear accumulated telemetry counters."""
        lock = getattr(self, "_telemetry_lock", None)
        if lock is None:
            if hasattr(self, "_telemetry_counts"):
                self._telemetry_counts.clear()
                self._telemetry_bytes.clear()
            return
        with lock:
            if hasattr(self, "_telemetry_counts"):
                self._telemetry_counts.clear()
                self._telemetry_bytes.clear()

    def telemetry_snapshot(self):
        """Return a detached snapshot of recorded kernel operation statistics."""
        lock = getattr(self, "_telemetry_lock", None)
        if lock is not None:
            with lock:
                counts = dict(getattr(self, "_telemetry_counts", ()))
                nbytes = dict(getattr(self, "_telemetry_bytes", ()))
                enabled = bool(self._telemetry_enabled)
        else:
            counts = dict(getattr(self, "_telemetry_counts", ()))
            nbytes = dict(getattr(self, "_telemetry_bytes", ()))
            enabled = bool(self._telemetry_enabled)
        return {
            "enabled": enabled,
            "calls": counts,
            "total_calls": sum(counts.values()),
            "bytes": nbytes,
            "total_bytes": sum(nbytes.values()),
        }

    def _record_telemetry(self, op, nbytes):
        lock = getattr(self, "_telemetry_lock", None)
        if lock is not None:
            with lock:
                counts = self._telemetry_counts
                counts[op] = counts.get(op, 0) + 1
                byte_map = self._telemetry_bytes
                byte_map[op] = byte_map.get(op, 0) + nbytes
        else:
            counts = self._telemetry_counts
            counts[op] = counts.get(op, 0) + 1
            byte_map = self._telemetry_bytes
            byte_map[op] = byte_map.get(op, 0) + nbytes

    def memory_budget(self, requested=None):
        cap = self.policy.max_memory_mb
        if requested is None:
            if cap is not None:
                return cap
            available = _available_memory() // 2
            if available < 1:
                raise ResourceError("No automatic memory workspace is available.")
            return available / 2**20
        requested = _positive(requested, "max_memory_mb")
        return requested if cap is None else min(requested, cap)

    def _prepare_budget(self, requested=None):
        if type(requested) in (int, float) and requested == 256:
            return self._default_budget
        return _byte_budget(self.memory_budget(requested))

    def admit(self, elements, max_memory_mb=None, *, itemsize=16, work=0, max_work=None):
        # Common eager/static dimensions need neither ABC dispatch nor repeated
        # float-to-byte conversion. Symbolic/native integers use the checked path.
        if (
            type(elements) is int
            and type(itemsize) is int
            and type(work) is int
            and elements >= 0
            and itemsize > 0
            and work >= 0
            and (max_work is None or (type(max_work) is int and max_work >= 0))
        ):
            if type(max_memory_mb) in (int, float) and max_memory_mb == 256:
                budget = self._default_budget
                if elements * itemsize > budget.max_bytes or (
                    max_work is not None and work > max_work
                ):
                    raise ResourceError(
                        "Compute workspace or arithmetic estimate exceeds the budget."
                    )
                return budget.memory_mb
            if not _torch_compiling():
                budget = self._prepare_budget(max_memory_mb)
                if elements * itemsize > budget.max_bytes or (
                    max_work is not None and work > max_work
                ):
                    raise ResourceError(
                        "Compute workspace or arithmetic estimate exceeds the budget."
                    )
                return budget.memory_mb
        for name, value in (("elements", elements), ("itemsize", itemsize), ("work", work)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValidationError(f"{name} must be a nonnegative integer.")
        if itemsize == 0:
            raise ValidationError("itemsize must be positive.")
        if max_work is not None and (
            isinstance(max_work, bool) or not isinstance(max_work, Integral) or max_work < 0
        ):
            raise ValidationError("max_work must be a nonnegative integer.")
        budget = self.memory_budget(max_memory_mb)
        if _torch_compiling():
            if elements * itemsize > budget * 2**20 or (max_work is not None and work > max_work):
                raise ResourceError("[OpenQML:ResourceError] Compute budget exceeded.")
            return budget
        numerator, denominator = budget.as_integer_ratio()
        if elements * itemsize > (numerator << 20) // denominator or (
            max_work is not None and work > max_work
        ):
            raise ResourceError("Compute workspace or arithmetic estimate exceeds the budget.")
        return budget

    def cache_info(self):
        return self._plans.info()

    def compile(self, function, *, backend, compiler=None, check_outputs=True, **options):
        from ..autodiff.compilation import compile_compute

        return compile_compute(
            function,
            backend=backend,
            compiler=compiler,
            kernel=self,
            check_outputs=check_outputs,
            **options,
        )

    def clear_cache(self):
        self._plans.clear()

    def plan(self, namespace, key, build):
        """Intern immutable structural metadata; bound values stay in each forward."""
        return self._plans.get((namespace, key), build)

    def _host_table(self, namespace, key, build):
        """Reuse read-only CPU index/phase tables within the same metadata budget."""
        return self._plans.get((_HOST_TABLE_NAMESPACE, namespace, key), build)

    def _waveform_table(self, scope, key, build):
        return self._plans.get_scoped(
            scope, (_HOST_TABLE_NAMESPACE, ("pulse-waveform", scope), key), build
        )

    def _waveform_cache_info(self):
        return {scope: self._plans.scope_info(scope) for scope in _WAVEFORM_CACHE_SCOPES}

    def _clear_waveform_cache(self):
        self._plans.clear_scopes(_WAVEFORM_CACHE_SCOPES)

    def _execution_plan(self, namespace, key, build):
        """Cache only admitted structural execution graphs under the shared ceiling."""
        plans = getattr(self, "_plans", None)
        if plans is None:
            return build()
        return plans.get((_EXECUTION_PLAN_NAMESPACE, namespace, key), build)

    def _cached_execution_plan(self, namespace, key):
        plans = getattr(self, "_plans", None)
        if plans is None:
            return None
        return plans._get_if_present((_EXECUTION_PLAN_NAMESPACE, namespace, key))

    def _workspace(self, values, output_shape, *, buffers=1, scratch_shapes=()):
        limit = self._memory_bytes
        if limit is None or not values:
            return
        itemsize = 0
        max_real_itemsize = 0
        has_complex = False
        elements = 0
        for v in values:
            dt = v.dtype
            sz = dt.itemsize
            if sz > itemsize:
                itemsize = sz
            kind = getattr(dt, "kind", None)
            is_c = (kind == "c") if kind is not None else bool(getattr(dt, "is_complex", False))
            if is_c:
                has_complex = True
            elif sz > max_real_itemsize:
                max_real_itemsize = sz
            elements += math.prod(v.shape)
        # Promoting a real array (e.g. float64) to match complex requires 2 * max_real_itemsize.
        if has_complex and max_real_itemsize:
            itemsize = max(itemsize, max_real_itemsize << 1)
        if scratch_shapes:
            for shape in scratch_shapes:
                elements += math.prod(shape)
        elements += buffers * math.prod(output_shape)
        if elements * itemsize > limit:
            raise ResourceError("[OpenQML:ResourceError] Compute workspace exceeds the budget.")

    def asarray(self, value, *, xp=None, backend=None, dtype=None, like=None, device=None):
        """Convert once, preserving native device placement and differentiation."""
        if (
            type(value) is _NDARRAY
            and (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and (like is None or type(like) is _NDARRAY)
        ):
            if dtype is None or value.dtype == dtype:
                return value
            return np.asarray(value, dtype=dtype)
        xp, backend = _namespace(xp, backend, value, like)
        if backend == "torch":
            if isinstance(value, _NDARRAY):
                if not _torch_compiling() and (
                    not value.flags.writeable or any(s < 0 for s in value.strides)
                ):
                    value = value.copy()
            if device is None and like is not None:
                device = like.device
            return xp.as_tensor(value, dtype=dtype, device=device)
        if backend == "jax" and (device is not None or like is not None):
            import jax

            traced = isinstance(value, jax.core.Tracer) or (
                isinstance(value, (list, tuple))
                and any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(value))
            )
            target_dev = device
            if (
                target_dev is None
                and like is not None
                and not isinstance(like, jax.core.Tracer)
                and getattr(like, "sharding", None) is not None
                and len(like.sharding.device_set) == 1
            ):
                target_dev = like.sharding
            if not traced and target_dev is not None:
                if _jax_asarray_device():
                    return xp.asarray(value, dtype=dtype, device=target_dev)
                return jax.device_put(xp.asarray(value, dtype=dtype), target_dev)
        return xp.asarray(value, dtype=dtype)

    def _torch_operands(self, operands, xp, *, like=None):
        for operand in operands:
            if isinstance(operand, xp.Tensor):
                like = operand
                break
        return tuple(
            operand
            if isinstance(operand, xp.Tensor)
            else self.asarray(operand, xp=xp, backend="torch", like=like)
            for operand in operands
        )

    def matmul(self, left, right, *, xp=None, out=None):
        if (
            (xp is None or xp is np)
            and type(left) is _NDARRAY
            and type(right) is _NDARRAY
            and (out is None or type(out) is _NDARRAY)
        ):
            if self._memory_bytes is not None and left.ndim and right.ndim:
                if left.ndim == 2 and right.ndim == 2:
                    shape = (left.shape[0], right.shape[1])
                else:
                    batch = _broadcast_shape((left.shape[:-2], right.shape[:-2]))
                    shape = (
                        batch
                        + ((left.shape[-2],) if left.ndim > 1 else ())
                        + ((right.shape[-1],) if right.ndim > 1 else ())
                    )
                self._workspace((left, right), shape)
            if self._telemetry_enabled:
                self._record_telemetry("matmul", left.nbytes + right.nbytes)
            return np.matmul(left, right) if out is None else np.matmul(left, right, out=out)
        xp, backend = _namespace(xp, None, left, right, out)
        if xp is np:
            if type(left) is not _NDARRAY:
                left = np.asarray(left)
            if type(right) is not _NDARRAY:
                right = np.asarray(right)
        elif backend == "torch":
            if not isinstance(left, xp.Tensor) or not isinstance(right, xp.Tensor):
                like = out if isinstance(out, xp.Tensor) else None
                left, right = self._torch_operands((left, right), xp, like=like)
            if left.dtype != right.dtype:
                left, right = _promote_torch_pair(left, right, xp)
        if self._memory_bytes is not None and left.ndim and right.ndim:
            batch = _broadcast_shape((tuple(left.shape[:-2]), tuple(right.shape[:-2])))
            shape = (
                batch
                + ((left.shape[-2],) if left.ndim > 1 else ())
                + ((right.shape[-1],) if right.ndim > 1 else ())
            )
            self._workspace((left, right), shape)
        if self._telemetry_enabled:
            nbytes = (
                math.prod(left.shape) * left.dtype.itemsize
                + math.prod(right.shape) * right.dtype.itemsize
            )
            self._record_telemetry("matmul", nbytes)
        return xp.matmul(left, right) if out is None else xp.matmul(left, right, out=out)

    def tensordot(self, left, right, axes=2, *, xp=None, backend=None):
        """Contract tensor axes via cached GEMM lowering on NumPy or native backend ops."""
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(left) is _NDARRAY
            and type(right) is _NDARRAY
        ):
            axes_key = _normalize_tensordot_axes(axes)
            perm_a, shape_a, perm_b, shape_b, out_shape, need_ta, need_tb = _tensordot_plan(
                left.shape, right.shape, axes_key, getattr(self, "_plans", None)
            )
            if self._memory_bytes is not None:
                self._workspace((left, right), out_shape)
            if self._telemetry_enabled:
                self._record_telemetry("tensordot", left.nbytes + right.nbytes)
            a_mat = left.transpose(perm_a) if need_ta else left
            b_mat = right.transpose(perm_b) if need_tb else right
            if a_mat.shape != shape_a:
                a_mat = a_mat.reshape(shape_a)
            if b_mat.shape != shape_b:
                b_mat = b_mat.reshape(shape_b)
            res = np.matmul(a_mat, b_mat)
            if not out_shape:
                return res.reshape(())
            return res.reshape(out_shape) if res.shape != out_shape else res
        xp, backend = _namespace(xp, backend, left, right)
        if backend == "numpy":
            if type(left) is not _NDARRAY:
                left = np.asarray(left)
            if type(right) is not _NDARRAY:
                right = np.asarray(right)
            return self.tensordot(left, right, axes=axes, xp=np, backend="numpy")
        if backend == "torch":
            if not isinstance(left, xp.Tensor) or not isinstance(right, xp.Tensor):
                left, right = self._torch_operands((left, right), xp)
            if left.dtype != right.dtype:
                left, right = _promote_torch_pair(left, right, xp)
        axes_key = _normalize_tensordot_axes(axes)
        _, _, _, _, out_shape, _, _ = _tensordot_plan(
            tuple(left.shape), tuple(right.shape), axes_key
        )
        if self._memory_bytes is not None:
            self._workspace((left, right), out_shape)
        if self._telemetry_enabled:
            nbytes = (
                math.prod(left.shape) * left.dtype.itemsize
                + math.prod(right.shape) * right.dtype.itemsize
            )
            self._record_telemetry("tensordot", nbytes)
        if backend == "torch":
            return xp.tensordot(left, right, dims=axes_key)
        return xp.tensordot(left, right, axes=axes_key)

    def kron(self, left, right, *, xp=None, backend=None):
        """Compute Kronecker product with zero-overhead broadcast-reshape fast paths."""
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(left) is _NDARRAY
            and type(right) is _NDARRAY
        ):
            if self._memory_bytes is not None:
                nd = left.ndim if left.ndim >= right.ndim else right.ndim
                sl = (1,) * (nd - left.ndim) + left.shape if left.ndim < nd else left.shape
                sr = (1,) * (nd - right.ndim) + right.shape if right.ndim < nd else right.shape
                out_shape = tuple(a * b for a, b in zip(sl, sr, strict=True))
                self._workspace((left, right), out_shape)
            if self._telemetry_enabled:
                self._record_telemetry("kron", left.nbytes + right.nbytes)
            return _numpy_kron_fast(left, right)
        xp, backend = _namespace(xp, backend, left, right)
        if backend == "numpy":
            if type(left) is not _NDARRAY:
                left = np.asarray(left)
            if type(right) is not _NDARRAY:
                right = np.asarray(right)
            return self.kron(left, right, xp=np, backend="numpy")
        if backend == "torch":
            if not isinstance(left, xp.Tensor) or not isinstance(right, xp.Tensor):
                left, right = self._torch_operands((left, right), xp)
            if left.dtype != right.dtype:
                left, right = _promote_torch_pair(left, right, xp)
        if self._memory_bytes is not None:
            nd = max(left.ndim, right.ndim)
            sl = (1,) * (nd - left.ndim) + tuple(left.shape)
            sr = (1,) * (nd - right.ndim) + tuple(right.shape)
            out_shape = tuple(a * b for a, b in zip(sl, sr, strict=True))
            self._workspace((left, right), out_shape)
        if self._telemetry_enabled:
            nbytes = (
                math.prod(left.shape) * left.dtype.itemsize
                + math.prod(right.shape) * right.dtype.itemsize
            )
            self._record_telemetry("kron", nbytes)
        return xp.kron(left, right)

    def einsum(self, equation, *operands, xp=None, backend=None):
        if not operands:
            raise ValidationError("Contraction requires at least one operand.")
        n_ops = len(operands)
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and (
                (n_ops == 2 and type(operands[0]) is _NDARRAY and type(operands[1]) is _NDARRAY)
                or (n_ops != 2 and all(type(v) is _NDARRAY for v in operands))
            )
        ):
            xp = np
            backend = "numpy"
        else:
            xp, backend = _namespace(xp, backend, *operands)
            if backend == "numpy":
                operands = tuple(v if type(v) is _NDARRAY else np.asarray(v) for v in operands)
            elif backend == "torch":
                operands = self._torch_operands(operands, xp)
        if self._memory_bytes is not None:
            shape = _einsum_shape(
                equation,
                tuple(tuple(v.shape) for v in operands),
                getattr(self, "_plans", None) if backend == "numpy" else None,
            )
            self._workspace(operands, shape)
        if self._telemetry_enabled:
            nbytes = sum(math.prod(v.shape) * v.dtype.itemsize for v in operands)
            self._record_telemetry("einsum", nbytes)
        if backend != "numpy" or n_ops < 2:
            if backend == "torch" and n_ops >= 2:
                dtypes = {v.dtype for v in operands}
                if len(dtypes) > 1:
                    common = operands[0].dtype
                    for v in operands[1:]:
                        common = xp.promote_types(common, v.dtype)
                    if hasattr(xp, "complex32") and common == xp.complex32:
                        common = xp.complex64
                    operands = tuple(v.to(dtype=common) for v in operands)
            return xp.einsum(equation, *operands)
        if n_ops == 2:
            left, right = operands
            if left.size < 2048 and right.size < 2048:
                if left.dtype.kind in "fc" and right.dtype.kind in "fc":
                    fast = _fast_tiny_binary_einsum(equation, left, right)
                    if fast is not None:
                        return fast
                return np.einsum(equation, left, right)
        if "..." in equation:
            source, arrow, target = equation.partition("->")
            if arrow and "..." in source and "..." not in target:
                return np.einsum(equation, *operands)
        # Search using scalar-backed shape views: no real operand, device value
        # or differentiation graph is retained by the process-wide cache.
        if n_ops == 2:
            left, right = operands
            shapes = (left.shape, right.shape)
            kinds = (left.dtype.kind, right.dtype.kind)
            li = left.dtype.itemsize
            ri = right.dtype.itemsize
            itemsize = li if li >= ri else ri
        else:
            shapes = tuple(v.shape for v in operands)
            kinds = tuple(v.dtype.kind for v in operands)
            itemsize = max(v.dtype.itemsize for v in operands)
        mem_bytes = self._memory_bytes
        limit = None if mem_bytes is None else mem_bytes // itemsize

        def build():
            if n_ops == 2 and kinds[0] in "fciub" and kinds[1] in "fciub":
                gemm = _BinaryGEMM.compile(equation, shapes)
                if gemm is not None:
                    return gemm
            views = tuple(np.broadcast_to(np.zeros((), dtype=np.uint8), s) for s in shapes)
            optimize = "greedy" if limit is None else ("greedy", limit)
            return tuple(np.einsum_path(equation, *views, optimize=optimize)[0])

        plan_key = ("einsum", (equation, shapes, kinds, limit))
        plans = getattr(self, "_plans", None)
        if plans is not None:
            path = plans.get_direct(plan_key, build)
        else:
            path = self.plan("einsum", (equation, shapes, kinds, limit), build)
        if isinstance(path, _BinaryGEMM):
            if mem_bytes is not None:
                # Broadcasting can expand contracted axes before reshape makes
                # copies. Admit those expanded shapes before entering GEMM.
                try:
                    self._workspace(
                        operands,
                        path.output_shape,
                        scratch_shapes=(path.left_expand, path.right_expand),
                    )
                except ResourceError:
                    # The inputs/output were already admitted. Direct einsum
                    # traverses broadcast strides without expanded copies.
                    return np.einsum(equation, *operands)
            return path.apply(operands[0], operands[1])
        return np.einsum(equation, *operands, optimize=list(path))

    def check(self, value, valid, message, *, xp=None, backend=None, error=ValidationError):
        """Raise eagerly; compiled invalid lanes remain visibly non-finite."""
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(value) is _NDARRAY
            and (type(valid) is _NDARRAY or type(valid) is bool)
        ):
            if not (valid if type(valid) is bool else bool(valid.all())):
                raise error(message)
            return value
        xp, backend = _namespace(xp, backend, value, valid)
        traced = False
        if backend == "torch":
            traced = _torch_capturing(valid)
        elif backend == "jax":
            import jax

            traced = isinstance(valid, jax.core.Tracer)
        if not traced:
            if not bool(xp.all(valid)):
                raise error(message)
            return value
        label = f"[OpenQML:{error.__name__}] {message}"
        if backend == "torch" and _torch_compiling():
            valid = xp.ops.openqml._validation_mask(valid, label)
        elif backend == "jax" and _CHECKED_JAX_CONTEXT.get():
            from jax.experimental import checkify

            checkify.debug_check(xp.all(valid), label)
        inexact = (
            value.dtype.is_floating_point or value.dtype.is_complex
            if backend == "torch"
            else xp.issubdtype(value.dtype, xp.inexact)
        )
        return xp.where(valid, value, float("nan") if inexact else xp.zeros_like(value))

    def finite(self, value, *, xp=None, backend=None, error=NumericalError):
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(value) is _NDARRAY
        ):
            if not _is_numpy_finite(value):
                raise error("Compute input or result is not finite.")
            return value
        xp, backend = _namespace(xp, backend, value)
        if backend == "numpy":
            arr = value if type(value) is _NDARRAY else np.asarray(value)
            if not _is_numpy_finite(arr):
                raise error("Compute input or result is not finite.")
            return value
        return self.check(
            value,
            xp.isfinite(value),
            "Compute input or result is not finite.",
            xp=xp,
            backend=backend,
            error=error,
        )

    def solve(self, matrix, rhs, *, xp=None, backend=None):
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(matrix) is _NDARRAY
            and type(rhs) is _NDARRAY
        ):
            if matrix.dtype not in _NP_LINALG_PASSTHROUGH and matrix.dtype == _FLOAT16:
                matrix = matrix.astype(_FLOAT32)
            if rhs.dtype not in _NP_LINALG_PASSTHROUGH and rhs.dtype == _FLOAT16:
                rhs = rhs.astype(_FLOAT32)
            if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
                raise ValidationError("Linear solves require square coefficient matrices.")
            if rhs.ndim < 1:
                raise ValidationError("Linear solve right-hand side must have at least one axis.")
            vector = rhs.ndim == 1
            if self._memory_bytes is not None:
                core = 1 if vector else 2
                batch = _broadcast_shape((matrix.shape[:-2], rhs.shape[:-core]))
                self._workspace(
                    (matrix, rhs),
                    batch + rhs.shape[-core:],
                    buffers=2,
                    scratch_shapes=(batch + matrix.shape[-2:],),
                )
            if not _is_numpy_finite(matrix) or not _is_numpy_finite(rhs):
                raise NumericalError("Compute input or result is not finite.")
            if self._telemetry_enabled:
                self._record_telemetry("solve", matrix.nbytes + rhs.nbytes)
            # NumPy 1.x infers vector batches from relative rank. Singleton
            # axes give it the same matrix RHS convention as NumPy 2.x.
            column = _NUMPY_LEGACY_SOLVE and vector and matrix.ndim > 2
            if column:
                rhs = rhs.reshape((1,) * (matrix.ndim - 2) + rhs.shape + (1,))
            elif _NUMPY_LEGACY_SOLVE and not vector and rhs.ndim == matrix.ndim - 1:
                rhs = rhs[None, ...]
            try:
                result = np.linalg.solve(matrix, rhs)
                if column:
                    result = result[..., 0]
            except np.linalg.LinAlgError as exc:
                raise NumericalError(
                    "Linear system is singular or its factorization failed."
                ) from exc
            if not _is_numpy_finite(result):
                raise NumericalError("Compute input or result is not finite.")
            return result
        xp, backend = _namespace(xp, backend, matrix, rhs)
        if backend == "numpy":
            if type(matrix) is not _NDARRAY:
                matrix = np.asarray(matrix)
            if type(rhs) is not _NDARRAY:
                rhs = np.asarray(rhs)
            return self.solve(matrix, rhs, xp=np, backend="numpy")
        if backend == "torch":
            if not isinstance(matrix, xp.Tensor) or not isinstance(rhs, xp.Tensor):
                matrix, rhs = self._torch_operands((matrix, rhs), xp)
        matrix = _linalg_value(matrix, xp, backend)
        rhs = _linalg_value(rhs, xp, backend)
        if backend == "torch" and matrix.dtype != rhs.dtype:
            matrix, rhs = _promote_torch_pair(matrix, rhs, xp)
        if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
            raise ValidationError("Linear solves require square coefficient matrices.")
        if rhs.ndim < 1:
            raise ValidationError("Linear solve right-hand side must have at least one axis.")
        if self._memory_bytes is not None and matrix.ndim >= 2 and rhs.ndim:
            vector = rhs.ndim == 1 or (
                backend == "torch" and tuple(rhs.shape) == tuple(matrix.shape[:-1])
            )
            core = 1 if vector else 2
            batch = _broadcast_shape((tuple(matrix.shape[:-2]), tuple(rhs.shape[:-core])))
            self._workspace(
                (matrix, rhs),
                batch + tuple(rhs.shape[-core:]),
                buffers=2,
                scratch_shapes=(batch + tuple(matrix.shape[-2:]),),
            )
        matrix = self.finite(matrix, xp=xp, backend=backend)
        rhs = self.finite(rhs, xp=xp, backend=backend)
        if self._telemetry_enabled:
            nbytes = (
                math.prod(matrix.shape) * matrix.dtype.itemsize
                + math.prod(rhs.shape) * rhs.dtype.itemsize
            )
            self._record_telemetry("solve", nbytes)
        try:
            if backend == "torch" and _torch_capturing(matrix):
                result, info = xp.linalg.solve_ex(matrix, rhs, check_errors=False)
                valid = (info == 0).reshape(info.shape + (1,) * (result.ndim - info.ndim))
                result = self.check(
                    result,
                    valid,
                    "Linear system is singular or its factorization failed.",
                    xp=xp,
                    backend=backend,
                    error=NumericalError,
                )
            else:
                result = xp.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError as exc:
            raise NumericalError("Linear system is singular or its factorization failed.") from exc
        except RuntimeError as exc:
            if backend != "torch" or type(exc).__name__ not in {"_LinAlgError", "LinAlgError"}:
                raise
            raise NumericalError("Linear system is singular or its factorization failed.") from exc
        return self.finite(result, xp=xp, backend=backend)

    def factorized_solve(self, matrix, *, xp=None, backend=None):
        """Reuse a native pivoted LU within one forward, never in a plan cache."""
        xp, backend = _namespace(xp, backend, matrix)
        if backend == "numpy":
            if type(matrix) is not _NDARRAY:
                matrix = np.asarray(matrix)
        elif backend == "torch":
            if not isinstance(matrix, xp.Tensor):
                matrix = self.asarray(matrix, xp=xp, backend="torch")
        matrix = _linalg_value(matrix, xp, backend)
        if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
            raise ValidationError("Linear solves require square coefficient matrices.")
        self._workspace((matrix,), tuple(matrix.shape), buffers=2)
        matrix = self.finite(matrix, xp=xp, backend=backend)
        if backend == "numpy":
            # NumPy exposes no reusable LU object. Keep its checked LAPACK solve.
            return lambda rhs: self.solve(matrix, rhs, xp=xp, backend=backend)
        if backend == "torch":
            lu, pivots, info = xp.linalg.lu_factor_ex(matrix, check_errors=False)
            valid = (info == 0) & xp.isfinite(lu).all(dim=(-1, -2))
        elif backend == "jax":
            from jax.scipy.linalg import lu_factor

            lu, pivots = lu_factor(matrix)
            valid = xp.all(xp.diagonal(lu, axis1=-2, axis2=-1) != 0, axis=-1)
            valid = valid & xp.all(xp.isfinite(lu), axis=(-1, -2))
        else:
            raise ValidationError("Linear solve backend must be numpy, torch or jax.")
        lu = self.check(
            lu,
            valid[..., None, None],
            "Linear system is singular or its factorization failed.",
            xp=xp,
            backend=backend,
            error=NumericalError,
        )

        def apply(rhs):
            if backend == "torch" and not isinstance(rhs, xp.Tensor):
                rhs = self.asarray(rhs, xp=xp, backend="torch", like=matrix)
            rhs = _linalg_value(rhs, xp, backend)
            vector = rhs.ndim == 1 or (
                backend == "torch" and tuple(rhs.shape) == tuple(matrix.shape[:-1])
            )
            core = 1 if vector else 2
            if rhs.ndim < core or rhs.shape[-core] != matrix.shape[-1]:
                raise ValidationError("Linear solve right-hand side has incompatible dimensions.")
            batch = _broadcast_shape((tuple(lu.shape[:-2]), tuple(rhs.shape[:-core])))
            if self._memory_bytes is not None:
                matrix_shape = batch + tuple(lu.shape[-2:])
                self._workspace(
                    (matrix, lu, pivots, rhs),
                    batch + tuple(rhs.shape[-core:]),
                    buffers=2,
                    scratch_shapes=(matrix_shape, batch + tuple(pivots.shape[-1:])),
                )
            rhs = self.finite(rhs, xp=xp, backend=backend)
            rhs = rhs[..., None] if vector else rhs
            if backend == "torch":
                lu_eff, rhs_eff = _promote_torch_pair(lu, rhs, xp)
                result = xp.linalg.lu_solve(lu_eff, pivots, rhs_eff)
            else:
                from jax.scipy.linalg import lu_solve

                rhs_eff = xp.broadcast_to(rhs, batch + tuple(rhs.shape[-2:]))
                result = lu_solve((lu, pivots), rhs_eff)
            if vector:
                result = result[..., 0]
            return self.finite(result, xp=xp, backend=backend)

        return apply

    def svd(
        self,
        matrix,
        *,
        xp=None,
        backend=None,
        full_matrices=False,
        rank=None,
        oversampling=8,
        n_iter=2,
        rng=None,
    ):
        if rank is not None:
            if isinstance(rank, bool) or not isinstance(rank, Integral) or rank <= 0:
                raise ValidationError("rank must be a positive integer.")
            rank = int(rank)
        if (
            isinstance(oversampling, bool)
            or not isinstance(oversampling, Integral)
            or oversampling < 0
        ):
            raise ValidationError("oversampling must be a non-negative integer.")
        oversampling = int(oversampling)
        if isinstance(n_iter, bool) or not isinstance(n_iter, Integral) or n_iter < 0:
            raise ValidationError("n_iter must be a non-negative integer.")
        n_iter = int(n_iter)
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(matrix) is _NDARRAY
        ):
            if matrix.dtype not in _NP_LINALG_PASSTHROUGH and matrix.dtype == _FLOAT16:
                matrix = matrix.astype(_FLOAT32)
            if matrix.ndim < 2:
                raise ValidationError("A singular-value decomposition requires at least two axes.")
            rows, columns = matrix.shape[-2:]
            min_dim = rows if rows <= columns else columns
            if rank is not None and rank > min_dim:
                raise ValidationError("rank cannot exceed min(rows, columns).")
            if self._memory_bytes is not None:
                eff_rank = min_dim if rank is None else rank
                outputs = (
                    rows * rows + columns * columns + min_dim
                    if (full_matrices and rank is None)
                    else (rows + columns + 1) * eff_rank
                )
                self._workspace((matrix,), matrix.shape[:-2] + (outputs,))
            if not _is_numpy_finite(matrix):
                raise NumericalError("Compute input or result is not finite.")
            if self._telemetry_enabled:
                self._record_telemetry("svd", matrix.nbytes)
            if rank is not None and matrix.ndim == 2 and min_dim >= 64 and rank < (min_dim >> 1):
                values = _randomized_svd_numpy(matrix, rank, oversampling, n_iter, rng)
            else:
                try:
                    values = np.linalg.svd(
                        matrix, full_matrices=(full_matrices if rank is None else False)
                    )
                except np.linalg.LinAlgError as exc:
                    try:
                        from scipy.linalg import svd as _scipy_svd

                        values = _scipy_svd(
                            matrix,
                            full_matrices=(full_matrices if rank is None else False),
                            lapack_driver="gesvd",
                        )
                    except Exception:
                        raise NumericalError(
                            "Singular-value decomposition did not converge."
                        ) from exc
                if rank is not None:
                    u, s, vh = values
                    values = (u[..., :, :rank], s[..., :rank], vh[..., :rank, :])
            for v in values:
                if not _is_numpy_finite(v):
                    raise NumericalError("Compute input or result is not finite.")
            return values
        xp, backend = _namespace(xp, backend, matrix)
        if backend == "numpy":
            if type(matrix) is not _NDARRAY:
                matrix = np.asarray(matrix)
            return self.svd(
                matrix,
                xp=np,
                backend="numpy",
                full_matrices=full_matrices,
                rank=rank,
                oversampling=oversampling,
                n_iter=n_iter,
                rng=rng,
            )
        matrix = _linalg_value(matrix, xp, backend)
        if matrix.ndim < 2:
            raise ValidationError("A singular-value decomposition requires at least two axes.")
        rows, columns = matrix.shape[-2:]
        min_dim = rows if rows <= columns else columns
        if rank is not None and rank > min_dim:
            raise ValidationError("rank cannot exceed min(rows, columns).")
        outputs = (
            rows * rows + columns * columns + min_dim
            if (full_matrices and rank is None)
            else (rows + columns + 1) * (min_dim if rank is None else rank)
        )
        self._workspace((matrix,), matrix.shape[:-2] + (outputs,))
        matrix = self.finite(matrix, xp=xp, backend=backend)
        if self._telemetry_enabled:
            self._record_telemetry("svd", math.prod(matrix.shape) * matrix.dtype.itemsize)
        try:
            values = xp.linalg.svd(matrix, full_matrices=(full_matrices if rank is None else False))
        except np.linalg.LinAlgError as exc:
            raise NumericalError("Singular-value decomposition did not converge.") from exc
        except RuntimeError as exc:
            if backend != "torch" or type(exc).__name__ not in {"_LinAlgError", "LinAlgError"}:
                raise
            raise NumericalError("Singular-value decomposition did not converge.") from exc
        if rank is not None:
            u, s, vh = values
            values = (u[..., :, :rank], s[..., :rank], vh[..., :rank, :])
        return tuple(self.finite(v, xp=xp, backend=backend) for v in values)

    def qr(self, matrix, *, xp=None, backend=None, mode="reduced"):
        """Compute QR factorization with zero-overhead NumPy fast path."""
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(matrix) is _NDARRAY
        ):
            if matrix.dtype not in _NP_LINALG_PASSTHROUGH and matrix.dtype == _FLOAT16:
                matrix = matrix.astype(_FLOAT32)
            if matrix.ndim < 2:
                raise ValidationError("QR decomposition requires at least two axes.")
            if self._memory_bytes is not None:
                rows, columns = matrix.shape[-2:]
                k = rows if rows <= columns else columns
                out_elems = (
                    rows * rows + rows * columns
                    if mode == "complete"
                    else (k * columns if mode == "r" else rows * k + k * columns)
                )
                self._workspace((matrix,), matrix.shape[:-2] + (out_elems,))
            if not _is_numpy_finite(matrix):
                raise NumericalError("Compute input or result is not finite.")
            if self._telemetry_enabled:
                self._record_telemetry("qr", matrix.nbytes)
            result = np.linalg.qr(matrix, mode=mode)
            if mode == "r":
                if not _is_numpy_finite(result):
                    raise NumericalError("Compute input or result is not finite.")
                return result
            q, r = result
            if not _is_numpy_finite(q) or not _is_numpy_finite(r):
                raise NumericalError("Compute input or result is not finite.")
            return q, r
        xp, backend = _namespace(xp, backend, matrix)
        if backend == "numpy":
            if type(matrix) is not _NDARRAY:
                matrix = np.asarray(matrix)
            return self.qr(matrix, xp=np, backend="numpy", mode=mode)
        matrix = _linalg_value(matrix, xp, backend)
        if matrix.ndim < 2:
            raise ValidationError("QR decomposition requires at least two axes.")
        if self._memory_bytes is not None:
            rows, columns = matrix.shape[-2:]
            k = min(rows, columns)
            out_elems = (
                rows * rows + rows * columns
                if mode == "complete"
                else (k * columns if mode == "r" else rows * k + k * columns)
            )
            self._workspace((matrix,), matrix.shape[:-2] + (out_elems,))
        matrix = self.finite(matrix, xp=xp, backend=backend)
        if self._telemetry_enabled:
            self._record_telemetry("qr", math.prod(matrix.shape) * matrix.dtype.itemsize)
        result = xp.linalg.qr(matrix, mode=mode)
        if mode == "r":
            r = result[1] if isinstance(result, tuple) else result
            return self.finite(r, xp=xp, backend=backend)
        q, r = result
        return self.finite(q, xp=xp, backend=backend), self.finite(r, xp=xp, backend=backend)

    def eigh(self, matrix, *, xp=None, backend=None, UPLO="L"):
        """Compute eigenvalues and eigenvectors of Hermitian or real symmetric matrices."""
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(matrix) is _NDARRAY
        ):
            if matrix.dtype not in _NP_LINALG_PASSTHROUGH and matrix.dtype == _FLOAT16:
                matrix = matrix.astype(_FLOAT32)
            if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
                raise ValidationError("Hermitian eigendecomposition requires square matrices.")
            if self._memory_bytes is not None:
                n = matrix.shape[-1]
                self._workspace((matrix,), matrix.shape[:-2] + (n * n + n,))
            if not _is_numpy_finite(matrix):
                raise NumericalError("Compute input or result is not finite.")
            if self._telemetry_enabled:
                self._record_telemetry("eigh", matrix.nbytes)
            try:
                w, v = np.linalg.eigh(matrix, UPLO=UPLO)
            except np.linalg.LinAlgError as exc:
                raise NumericalError("Hermitian eigendecomposition did not converge.") from exc
            if not _is_numpy_finite(w) or not _is_numpy_finite(v):
                raise NumericalError("Compute input or result is not finite.")
            return w, v
        xp, backend = _namespace(xp, backend, matrix)
        if backend == "numpy":
            if type(matrix) is not _NDARRAY:
                matrix = np.asarray(matrix)
            return self.eigh(matrix, xp=np, backend="numpy", UPLO=UPLO)
        matrix = _linalg_value(matrix, xp, backend)
        if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
            raise ValidationError("Hermitian eigendecomposition requires square matrices.")
        if self._memory_bytes is not None:
            n = matrix.shape[-1]
            self._workspace((matrix,), matrix.shape[:-2] + (n * n + n,))
        matrix = self.finite(matrix, xp=xp, backend=backend)
        if self._telemetry_enabled:
            self._record_telemetry("eigh", math.prod(matrix.shape) * matrix.dtype.itemsize)
        try:
            w, v = xp.linalg.eigh(matrix, UPLO=UPLO)
        except np.linalg.LinAlgError as exc:
            raise NumericalError("Hermitian eigendecomposition did not converge.") from exc
        except RuntimeError as exc:
            if backend != "torch" or type(exc).__name__ not in {"_LinAlgError", "LinAlgError"}:
                raise
            raise NumericalError("Hermitian eigendecomposition did not converge.") from exc
        return self.finite(w, xp=xp, backend=backend), self.finite(v, xp=xp, backend=backend)

    def expm(self, matrix, *, xp=None, backend=None, hermitian=False):
        """Compute matrix exponential with optional Hermitian spectral fast path."""
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(matrix) is _NDARRAY
        ):
            if matrix.dtype not in _NP_LINALG_PASSTHROUGH and matrix.dtype == _FLOAT16:
                matrix = matrix.astype(_FLOAT32)
            if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
                raise ValidationError("Matrix exponential requires square matrices.")
            if self._memory_bytes is not None:
                self._workspace((matrix,), matrix.shape, buffers=2)
            if not _is_numpy_finite(matrix):
                raise NumericalError("Compute input or result is not finite.")
            if self._telemetry_enabled:
                self._record_telemetry("expm", matrix.nbytes)
            if matrix.shape[-1] == 1:
                result = np.exp(matrix)
            elif hermitian:
                w, v = np.linalg.eigh(matrix)
                ew = np.exp(w)
                vh = v.conj().swapaxes(-1, -2) if v.dtype.kind == "c" else v.swapaxes(-1, -2)
                result = np.matmul(v * ew[..., None, :], vh)
            else:
                result = _get_scipy_expm()(matrix)
            if not _is_numpy_finite(result):
                raise NumericalError("Compute input or result is not finite.")
            return result
        xp, backend = _namespace(xp, backend, matrix)
        if backend == "numpy":
            if type(matrix) is not _NDARRAY:
                matrix = np.asarray(matrix)
            return self.expm(matrix, xp=np, backend="numpy", hermitian=hermitian)
        matrix = _linalg_value(matrix, xp, backend)
        if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
            raise ValidationError("Matrix exponential requires square matrices.")
        if self._memory_bytes is not None:
            self._workspace((matrix,), tuple(matrix.shape), buffers=2)
        matrix = self.finite(matrix, xp=xp, backend=backend)
        if self._telemetry_enabled:
            self._record_telemetry("expm", math.prod(matrix.shape) * matrix.dtype.itemsize)
        if hermitian:
            w, v = self.eigh(matrix, xp=xp, backend=backend)
            ew = xp.exp(w)
            if backend == "torch":
                vh = v.mH if v.is_complex() else v.transpose(-1, -2)
                result = xp.matmul(v * ew.unsqueeze(-2), vh)
            else:
                vh = xp.conj(v).swapaxes(-1, -2) if xp.iscomplexobj(v) else v.swapaxes(-1, -2)
                result = xp.matmul(v * ew[..., None, :], vh)
        elif backend == "torch":
            result = xp.linalg.matrix_exp(matrix)
        else:
            from jax.scipy.linalg import expm as _jax_expm

            result = _jax_expm(matrix)
        return self.finite(result, xp=xp, backend=backend)

    def norm(self, value, *, xp=None, backend=None, axis=None, keepdims=False):
        vector_norm = _get_vector_norm()
        if (
            (xp is None or xp is np)
            and (backend is None or backend == "numpy")
            and type(value) is _NDARRAY
        ):
            if self._memory_bytes is not None:
                self._workspace((value,), value.shape, buffers=2)
            if self._telemetry_enabled:
                self._record_telemetry("norm", value.nbytes)
            return vector_norm(value, np, "numpy", axis=axis, keepdims=keepdims)
        xp, backend = _namespace(xp, backend, value)
        if backend == "numpy" and type(value) is not _NDARRAY:
            value = np.asarray(value)
        if self._memory_bytes is not None:
            self._workspace((value,), value.shape, buffers=2)
        if self._telemetry_enabled:
            self._record_telemetry("norm", math.prod(value.shape) * value.dtype.itemsize)
        return vector_norm(value, xp, backend, axis=axis, keepdims=keepdims)


_KERNEL = ComputeKernel()
_COMPUTE_CONTEXT = ContextVar("openqml_compute_kernel", default=None)
_CHECKED_JAX_CONTEXT = ContextVar("openqml_checked_jax", default=False)
_CONFIG_LOCK = RLock()


def _reset_config_lock():
    global _CONFIG_LOCK
    _CONFIG_LOCK = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_config_lock)


def _current_kernel() -> ComputeKernel:
    return _COMPUTE_CONTEXT.get() or _KERNEL


def get_compute_kernel() -> ComputeKernel:
    """Return the shared process-local kernel without discovering devices."""
    if "torch._dynamo" in _SYS_MODULES and _torch_compiling():
        from ._torch import captured_kernel

        return captured_kernel()
    return _COMPUTE_CONTEXT.get() or _KERNEL


@contextmanager
def _checked_jax_context():
    token = _CHECKED_JAX_CONTEXT.set(True)
    try:
        yield
    finally:
        _CHECKED_JAX_CONTEXT.reset(token)


def configure_compute(*, policy=None) -> ComputeKernel:
    """Atomically install a new policy and empty shared metadata cache.

    Existing checked callables retain their captured kernel. Raw Torch graphs
    specialize on the current policy. Retrace raw JAX graphs after reconfiguration.
    No hardware or jobs are accessed.
    """
    global _KERNEL
    kernel = ComputeKernel(policy)
    with _CONFIG_LOCK:
        _KERNEL = kernel
    return kernel


@contextmanager
def compute_context(*, policy=None, kernel=None):
    """Isolate a kernel in the current thread/async task and restore it on exit."""
    if policy is not None and kernel is not None:
        raise ValidationError("Select a kernel or a policy, not both.")
    selected = ComputeKernel(policy) if policy is not None else kernel or get_compute_kernel()
    if not isinstance(selected, ComputeKernel):
        raise ValidationError("kernel must be ComputeKernel.")
    token = _COMPUTE_CONTEXT.set(selected)
    try:
        yield selected
    finally:
        _COMPUTE_CONTEXT.reset(token)


def compute_operation(function):
    """Pin one policy snapshot across eager execution and nested numerical calls."""

    @wraps(function)
    def call(*args, **kwargs):
        if "torch._dynamo" in _SYS_MODULES and _torch_compiling():
            return function(*args, **kwargs)
        if _COMPUTE_CONTEXT.get() is not None:
            return function(*args, **kwargs)
        with compute_context():
            return function(*args, **kwargs)

    return call


def memory_budget(requested=None):
    """Apply the shared ceiling to a caller's operation-specific workspace."""
    return get_compute_kernel().memory_budget(requested)


def _available_memory():
    """Host availability constrained by any applicable OS resource limit."""
    import psutil

    available = int(psutil.virtual_memory().available)
    return _cgroup_available_memory(available) if sys.platform.startswith("linux") else available


@lru_cache(maxsize=8)
def _cgroup_mounts(mountinfo):
    # mountinfo paths can contain escaped spaces, tabs, newlines and backslashes.
    def path(value):
        return PurePosixPath(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value))

    mounts = {"v1": [], "v2": []}
    for line in mountinfo.splitlines():
        before, sep, after = line.partition(" - ")
        fields, filesystem = before.split(), after.split()
        if not sep or len(fields) < 5 or len(filesystem) < 3:
            continue
        kind = (
            "v2"
            if filesystem[0] == "cgroup2"
            else "v1"
            if filesystem[0] == "cgroup" and "memory" in filesystem[2].split(",")
            else None
        )
        if kind is not None:
            root, mount = path(fields[3]), path(fields[4])
            if root.is_absolute() and mount.is_absolute():
                mounts[kind].append((root, mount))
    # Older/restricted environments can hide mountinfo. Only then fall back
    # to the conventional paths for a hierarchy.
    for kind, mount in (("v2", "/sys/fs/cgroup"), ("v1", "/sys/fs/cgroup/memory")):
        if not mounts[kind]:
            mounts[kind].append((PurePosixPath("/"), PurePosixPath(mount)))
    return tuple((kind, tuple(entries)) for kind, entries in mounts.items())


def _cgroup_available_memory(available):
    """Resolve inherited memory limits at their actual Linux cgroup mounts."""
    try:
        mountinfo = Path("/proc/self/mountinfo").read_text()
    except OSError:
        mountinfo = ""
    mounts = _cgroup_mounts(mountinfo)
    members = {"v1": [], "v2": []}
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            fields = line.split(":", 2)
            if len(fields) != 3:
                continue
            _, controllers, raw = fields
            relative = PurePosixPath(raw)
            if not relative.is_absolute() or ".." in relative.parts:
                continue
            if not controllers:
                members["v2"].append(relative)
            elif "memory" in controllers.split(","):
                members["v1"].append(relative)
    except OSError:
        pass

    checks = set()
    for kind, entries in mounts:
        names = (
            ("memory.max", "memory.current")
            if kind == "v2"
            else ("memory.limit_in_bytes", "memory.usage_in_bytes")
        )
        if not members[kind]:
            for root, mount in entries:
                if root == PurePosixPath("/") or len(entries) == 1:
                    checks.add((mount, *names))
        for member in members[kind]:
            matching = [(root, mount) for root, mount in entries if member.is_relative_to(root)]
            # A cgroup namespace can expose membership relative to its own
            # root even when mountinfo reports a host-side subtree.
            for root, mount in matching or entries:
                offset = member.relative_to(root) if matching else member.relative_to("/")
                group = mount / offset
                for parent in (group, *group.parents):
                    if not parent.is_relative_to(mount):
                        break
                    checks.add((parent, *names))
                    if parent == mount:
                        break
    for directory, limit_name, used_name in checks:
        directory = Path(directory.as_posix())
        try:
            limit = int((directory / limit_name).read_text().strip())
            used = int((directory / used_name).read_text().strip())
        except (OSError, ValueError):
            continue
        # cgroup v1 reports enormous sentinel values for unlimited memory.
        if 0 <= limit < 1 << 60 and used >= 0:
            available = min(available, max(0, limit - used))
    return available


def resolve_memory_budget_bytes(max_memory_mb: float | None = None) -> int:
    """Resolve the explicit budget or half of available host/container memory."""
    kernel = get_compute_kernel()
    if max_memory_mb is not None:
        return kernel._prepare_budget(max_memory_mb).max_bytes
    if kernel.policy.max_memory_mb is not None:
        return kernel._prepare_budget(kernel.policy.max_memory_mb).max_bytes
    available = _available_memory()
    if available < 2:
        raise ResourceError("No automatic memory workspace is available.")
    return available // 2


def resolve_branch_limit(max_branches=None, max_memory_mb=None) -> int:
    """Resolve the optional branch-count policy from working-memory capacity.

    The estimate reserves bookkeeping space per live record. Executing
    simulators still account for the actual state buffers and key storage.
    """
    if type(max_branches) is int:
        if max_branches < 1:
            raise ValidationError("max_branches must be an integer >= 1 or None.")
        return max_branches
    if max_branches is not None:
        if (
            isinstance(max_branches, bool)
            or not isinstance(max_branches, Integral)
            or max_branches < 1
        ):
            raise ValidationError("max_branches must be an integer >= 1 or None.")
        return int(max_branches)
    return max(1, resolve_memory_budget_bytes(max_memory_mb) // 256)


def check_qubit_memory_budget(
    num_qubits: int,
    *,
    exponent_scale: int = 1,
    itemsize: int = 16,
    copies: int = 1,
    max_memory_mb: float | None = None,
    max_qubits: int | None = None,
    label: str = "Quantum workspace",
) -> int:
    """Validate that a dense 2**(exponent_scale * num_qubits) allocation fits in memory budget.

    Uses ``max_memory_mb`` if given, else the active ``ComputeKernel`` policy ceiling,
    or half of currently available host/container RAM when no explicit process-wide
    ceiling is configured. Honors an optional caller-specified ``max_qubits`` override.
    Raises ``ResourceError`` when the required bytes exceed the memory budget.
    """
    if isinstance(num_qubits, bool) or not isinstance(num_qubits, int) or num_qubits < 0:
        raise ValidationError(f"num_qubits must be a non-negative integer; got {num_qubits!r}.")
    if (
        isinstance(exponent_scale, bool)
        or not isinstance(exponent_scale, int)
        or exponent_scale < 0
    ):
        raise ValidationError(
            f"exponent_scale must be a non-negative integer; got {exponent_scale!r}."
        )
    if isinstance(itemsize, bool) or not isinstance(itemsize, int) or itemsize < 1:
        raise ValidationError(f"itemsize must be a positive integer; got {itemsize!r}.")
    if isinstance(copies, bool) or not isinstance(copies, int) or copies < 1:
        raise ValidationError(f"copies must be a positive integer; got {copies!r}.")
    if max_qubits is not None:
        if isinstance(max_qubits, bool) or not isinstance(max_qubits, int) or max_qubits < 1:
            raise ValidationError(f"max_qubits must be a positive integer; got {max_qubits!r}.")
        if num_qubits > max_qubits:
            raise ResourceError(
                f"{label} requires {num_qubits} qubits, exceeding max_qubits={max_qubits}."
            )
    budget_bytes = resolve_memory_budget_bytes(max_memory_mb)

    unit_bytes = max(1, int(copies) * int(itemsize))
    exp = int(exponent_scale) * num_qubits
    max_elements = budget_bytes // unit_bytes
    if max_elements <= 0 or exp >= max_elements.bit_length():
        budget_mib = budget_bytes / float(1 << 20)
        raise ResourceError(
            f"{label} for {num_qubits} qubits (2^{exp} x {unit_bytes} B) exceeds "
            f"memory budget ({budget_mib:.1f} MiB)."
        )
    return budget_bytes


class KernelOps:
    """Native-array bridge shared by quantum, hybrid-model and financial code."""

    def __init__(self, kernel=None, *, xp=None, backend=None):
        self._kernel = get_compute_kernel() if kernel is None else kernel
        self.xp = xp
        self.backend = backend

    @property
    def kernel(self):
        return self._kernel

    def matmul(self, left, right, *, out=None):
        return self.kernel.matmul(left, right, xp=self.xp, out=out)

    def tensordot(self, left, right, axes=2):
        return self.kernel.tensordot(left, right, axes=axes, xp=self.xp, backend=self.backend)

    def kron(self, left, right):
        return self.kernel.kron(left, right, xp=self.xp, backend=self.backend)

    def einsum(self, equation, *operands):
        return self.kernel.einsum(equation, *operands, xp=self.xp, backend=self.backend)

    def solve(self, matrix, rhs):
        return self.kernel.solve(matrix, rhs, xp=self.xp, backend=self.backend)

    def svd(self, matrix, *, full_matrices=False, rank=None, oversampling=8, n_iter=2, rng=None):
        return self.kernel.svd(
            matrix,
            xp=self.xp,
            backend=self.backend,
            full_matrices=full_matrices,
            rank=rank,
            oversampling=oversampling,
            n_iter=n_iter,
            rng=rng,
        )

    def qr(self, matrix, *, mode="reduced"):
        return self.kernel.qr(matrix, xp=self.xp, backend=self.backend, mode=mode)

    def eigh(self, matrix, *, UPLO="L"):
        return self.kernel.eigh(matrix, xp=self.xp, backend=self.backend, UPLO=UPLO)

    def expm(self, matrix, *, hermitian=False):
        return self.kernel.expm(matrix, xp=self.xp, backend=self.backend, hermitian=hermitian)

    def broadcast_shape(self, *shapes):
        return _broadcast_shape(shapes)

    def check(self, value, valid, message, *, error=ValidationError):
        return self.kernel.check(
            value,
            valid,
            message,
            xp=self.xp,
            backend=self.backend,
            error=error,
        )

    def norm(self, value, axis=-1):
        return self.kernel.norm(value, xp=self.xp, backend=self.backend, axis=axis)

    def stop(self, value):
        if self.backend == "torch":
            return value.detach()
        if self.backend == "jax":
            import jax

            return jax.lax.stop_gradient(value)
        return value


class RealOps(KernelOps):
    def __init__(self, like):
        self._kernel = get_compute_kernel()
        backend = _array_backend(like)
        self.like = like
        if backend == "torch":
            import torch

            self.name, self.xp = "torch", torch
        elif backend == "jax":
            import jax.numpy as jnp

            self.name, self.xp = "jax", jnp
        else:
            self.name, self.xp = "numpy", np
        self.backend = self.name

    def array(self, value, *, boolean=False):
        return self.kernel.asarray(
            value,
            xp=self.xp,
            backend=self.backend,
            like=self.like,
            dtype=(self.xp.bool if self.name == "torch" else bool) if boolean else self.like.dtype,
        )

    def cat(self, values, axis=0):
        if self.name == "torch":
            return self.xp.cat(values, dim=axis)
        return self.xp.concatenate(values, axis=axis)

    def maximum(self, left, right):
        return self.xp.maximum(left, self.array(right))


def floating_array(value):
    if type(value) is _NDARRAY:
        dt = value.dtype
        if dt in _NP_FLOATING_PASSTHROUGH:
            return value
        if dt == _FLOAT16:
            return value.astype(_FLOAT32)
        raise ValidationError("Inputs must be real floating tensors.")
    backend = _array_backend(value)
    if backend == "numpy" and not isinstance(value, _NDARRAY):
        try:
            value = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError("Inputs must be real floating tensors.") from exc
    dtype_name = str(value.dtype).removeprefix("torch.")
    if dtype_name not in {"float16", "bfloat16", "float32", "float64"}:
        raise ValidationError("Inputs must be real floating tensors.")
    # Accumulate losses and traces in at least float32 under mixed precision.
    if dtype_name in {"float16", "bfloat16"}:
        return value.float() if backend == "torch" else value.astype("float32")
    return value
