"""Tensor-network simulator with greedy/branch-and-bound contraction and memory slicing."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from .dense import _gate_matrix, _TensorOps
from .subspace_sim import _normalize_scalar_bindings
from .tensor_ops import (
    ContractionCostReport,
    TensorContractionOptimizer,
    _plan_pair_contraction,
    _PlannedPath,
    _reduce_single_tensor_traces,
)
from .tensor_ops import (
    _contract_pair as _ops_contract_pair,
)
from .tensor_ops import (
    _execute_planned_path as _ops_execute_planned_path,
)


@dataclass(frozen=True)
class ContractionPlan:
    """Execution schedule produced by the contraction path optimizer."""

    num_tensors: int
    steps: tuple[tuple[int, int, tuple[str, ...]], ...]
    max_intermediate_rank: int
    max_intermediate_dim: int
    estimated_flops: int
    peak_memory_elements: int


@dataclass(frozen=True)
class TensorNetworkReport:
    """Summary of a tensor-network contraction evaluation."""

    num_qubits: int
    num_gates: int
    num_tensors: int
    lightcone_qubits: int
    plan: ContractionPlan
    value: complex | float
    elapsed_ms: float


_PAULI_MATRICES = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}

_INV_SQRT2 = math.sqrt(0.5)
_DIAG_FIXED_1Q: dict[str, tuple[complex, complex]] = {
    "z": (1.0 + 0.0j, -1.0 + 0.0j),
    "s": (1.0 + 0.0j, 1.0j),
    "sdg": (1.0 + 0.0j, -1.0j),
    "t": (1.0 + 0.0j, complex(_INV_SQRT2, _INV_SQRT2)),
    "tdg": (1.0 + 0.0j, complex(_INV_SQRT2, -_INV_SQRT2)),
}
_DIAG_1Q_GATES = frozenset({"z", "s", "sdg", "t", "tdg", "rz", "p"})
_ZERO_SKIP_1P_GATES = frozenset(
    {"rx", "ry", "rz", "p", "cp", "crx", "cry", "crz", "rxx", "ryy", "rzz"}
)
_Z_COMMUTING_GATES = frozenset({"z", "s", "sdg", "t", "tdg", "rz", "p", "cz", "cp", "crz", "rzz"})
_X_COMMUTING_GATES = frozenset({"x", "sx", "sxdg", "rx", "rxx"})
_Y_COMMUTING_GATES = frozenset({"y", "ry", "ryy"})
_CTRL_TARGET_COMMUTE: dict[str, str | None] = {
    "cx": "X",
    "cy": "Y",
    "crx": "X",
    "cry": "Y",
    "ch": None,
    "ccx": "X",
}


def _require_unitary_circuit(circuit: Circuit) -> None:
    if not isinstance(circuit, Circuit):
        raise ValidationError("Expected an openqml.ir.Circuit instance.")
    if circuit.has_effects:
        raise ValidationError("TensorNetworkSimulator requires a unitary circuit without effects.")


def _to_contraction_plan(planned: _PlannedPath) -> ContractionPlan:
    return ContractionPlan(
        num_tensors=planned.num_tensors,
        steps=tuple((a, b, tuple(str(e) for e in out)) for a, b, out in planned.steps),
        max_intermediate_rank=planned.max_intermediate_rank,
        max_intermediate_dim=planned.max_intermediate_dim,
        estimated_flops=planned.flops,
        peak_memory_elements=planned.peak_memory_elements,
    )


def _contract_pair(
    arr_a: np.ndarray,
    edges_a: tuple[str, ...],
    arr_b: np.ndarray,
    edges_b: tuple[str, ...],
    out_edges: tuple[str, ...],
) -> np.ndarray:
    return _ops_contract_pair(arr_a, edges_a, arr_b, edges_b, out_edges)


def _diag_1q_values(name: str, angle: float | None = None) -> tuple[complex, complex]:
    fixed = _DIAG_FIXED_1Q.get(name)
    if fixed is not None:
        return fixed
    assert angle is not None
    if name == "rz":
        half = 0.5 * angle
        c = math.cos(half)
        s = math.sin(half)
        return (complex(c, -s), complex(c, s))
    return (1.0 + 0.0j, complex(math.cos(angle), math.sin(angle)))


def _is_identity_op(name: str, pvals: Sequence[float]) -> bool:
    if name == "id":
        return True
    if name in _ZERO_SKIP_1P_GATES:
        return pvals[0] == 0.0
    if name == "u":
        return pvals[0] == 0.0 and pvals[1] == 0.0 and pvals[2] == 0.0
    return False


def _absorb_vec_into_axis(arr: np.ndarray, axis: int, vec: np.ndarray) -> np.ndarray:
    """Contract a length-2 vector into a specific axis of arr, reducing rank by 1."""
    ndim = arr.ndim
    if ndim == 1:
        return np.asarray(arr[0] * vec[0] + arr[1] * vec[1], dtype=arr.dtype)
    v0 = vec[0]
    v1 = vec[1]
    if axis == 0:
        return arr[0] * v0 + arr[1] * v1
    if axis == ndim - 1:
        return arr[..., 0] * v0 + arr[..., 1] * v1
    if ndim == 3 and axis == 1:
        return arr[:, 0, :] * v0 + arr[:, 1, :] * v1
    if ndim == 4:
        if axis == 1:
            return arr[:, 0, :, :] * v0 + arr[:, 1, :, :] * v1
        if axis == 2:
            return arr[:, :, 0, :] * v0 + arr[:, :, 1, :] * v1
    sl0 = [slice(None)] * ndim
    sl1 = [slice(None)] * ndim
    sl0[axis] = 0
    sl1[axis] = 1
    return arr[tuple(sl0)] * v0 + arr[tuple(sl1)] * v1


def _absorb_mat_left_on_axis(arr: np.ndarray, axis: int, mat: np.ndarray) -> np.ndarray:
    """Apply 2x2 matrix mat (new, old) to a specific axis of arr."""
    ndim = arr.ndim
    if ndim == 1:
        return mat @ arr
    if axis == 0:
        rest = arr.shape[1:]
        return (mat @ arr.reshape(2, -1)).reshape((2, *rest))
    if axis == ndim - 1:
        lead = arr.shape[:-1]
        return (arr.reshape(-1, 2) @ mat.T).reshape((*lead, 2))
    moved = np.moveaxis(arr, axis, 0)
    rest = moved.shape[1:]
    res = (mat @ moved.reshape(2, -1)).reshape((2, *rest))
    return np.moveaxis(res, 0, axis)


def _absorb_1q_into_gate_inputs(
    mat: np.ndarray,
    k: int,
    pending_diags: list[tuple[complex, complex] | None],
    pending_mats: list[np.ndarray | None],
    dtype: np.dtype,
) -> np.ndarray:
    """Absorb pending 1-qubit gates into the k input legs of a k-qubit gate matrix."""
    if k == 2:
        d0, d1 = pending_diags[0], pending_diags[1]
        m0, m1 = pending_mats[0], pending_mats[1]
        if d0 is None and d1 is None and m0 is None and m1 is None:
            return mat.reshape(2, 2, 2, 2)
        t = mat.reshape(4, 2, 2)
        copied = False
        if d1 is not None:
            t = t.copy()
            copied = True
            t[:, :, 0] *= d1[0]
            t[:, :, 1] *= d1[1]
        elif m1 is not None:
            t = np.matmul(t, m1)
            copied = True
        if d0 is not None:
            if not copied:
                t = t.copy()
            t[:, 0, :] *= d0[0]
            t[:, 1, :] *= d0[1]
        elif m0 is not None:
            t = np.matmul(t.swapaxes(1, 2), m0).swapaxes(1, 2)
        return t.reshape(2, 2, 2, 2)

    tensor = mat.reshape((2,) * (2 * k))
    copied = False
    for j in range(k):
        ax = k + j
        dj = pending_diags[j]
        mj = pending_mats[j]
        if dj is not None:
            if not copied:
                tensor = tensor.copy()
                copied = True
            sl0 = [slice(None)] * (2 * k)
            sl1 = [slice(None)] * (2 * k)
            sl0[ax] = 0
            sl1[ax] = 1
            tensor[tuple(sl0)] *= dj[0]
            tensor[tuple(sl1)] *= dj[1]
        elif mj is not None:
            moved = np.moveaxis(tensor, ax, -1)
            lead = moved.shape[:-1]
            res = (moved.reshape(-1, 2) @ mj).reshape((*lead, 2))
            tensor = np.moveaxis(res, -1, ax)
            copied = True
    return tensor.astype(dtype, copy=False)


def _swap_4x4_qubits(mat: np.ndarray) -> np.ndarray:
    """Conjugate a 4x4 two-qubit matrix by SWAP so (q1, q0) maps to (q0, q1)."""
    idx = (0, 2, 1, 3)
    return mat[np.ix_(idx, idx)]


def _compile_step_spec(
    edges_a: tuple[Any, ...],
    edges_b: tuple[Any, ...],
    out_edges: tuple[Any, ...],
    size_dict: Mapping[Any, int],
) -> tuple[Any, ...]:
    """Pre-compile a pairwise contraction step with known static edge dimensions."""
    plan = _plan_pair_contraction(edges_a, edges_b, out_edges)
    kind = plan[0]
    sa = tuple(size_dict[e] for e in edges_a)
    sb = tuple(size_dict[e] for e in edges_b)
    ndim_a = len(sa)
    ndim_b = len(sb)

    if kind == "gemm":
        (
            _,
            a_mode,
            b_mode,
            free_a,
            free_b,
            contract_a,
            contract_b,
            perm_a,
            perm_b,
            swap_out,
            out_perm,
        ) = plan
        if ndim_a <= 2 and ndim_b <= 2 and len(contract_a) == 1:
            a_tr = ndim_a == 2 and contract_a[0] == 0
            b_tr = ndim_b == 2 and contract_b[0] == 1
            swap_2d = bool(swap_out and ndim_a == 2 and ndim_b == 2)
            return ("gemm_2d", a_tr, b_tr, swap_2d, out_perm)
        fa_shape = tuple(sa[i] for i in free_a)
        fb_shape = tuple(sb[i] for i in free_b)
        m_dim = math.prod(fa_shape)
        n_dim = math.prod(fb_shape)
        c_dim = math.prod(sa[i] for i in contract_a)
        out_shape = (*fb_shape, *fa_shape) if swap_out else (*fa_shape, *fb_shape)
        return (
            "gemm",
            a_mode,
            b_mode,
            m_dim,
            n_dim,
            c_dim,
            perm_a,
            perm_b,
            swap_out,
            out_shape,
            out_perm,
        )

    if kind == "batched_gemm":
        (
            _,
            a_mode,
            b_mode,
            batch_a,
            free_a,
            free_b,
            contract_a,
            perm_a,
            perm_b,
            out_perm,
        ) = plan
        b_shape = tuple(sa[i] for i in batch_a)
        fa_shape = tuple(sa[i] for i in free_a)
        fb_shape = tuple(sb[i] for i in free_b)
        b_dim = math.prod(b_shape)
        m_dim = math.prod(fa_shape)
        n_dim = math.prod(fb_shape)
        c_dim = math.prod(sa[i] for i in contract_a)
        out_shape = (*b_shape, *fa_shape, *fb_shape)
        return (
            "batched_gemm",
            a_mode,
            b_mode,
            b_dim,
            m_dim,
            n_dim,
            c_dim,
            perm_a,
            perm_b,
            out_shape,
            out_perm,
        )

    if kind == "dot":
        _, same_order, contract_a, contract_b = plan
        a_id = contract_a == tuple(range(ndim_a))
        b_id = contract_b == tuple(range(ndim_b))
        return ("dot", same_order, a_id, b_id, contract_a, contract_b)

    if kind == "elemwise":
        _, perm_a_ew, perm_b_ew, out_perm = plan
        return ("elemwise", perm_a_ew, perm_b_ew, out_perm)

    if kind == "scalar":
        return ("scalar", plan[1])

    if kind == "outer":
        return ("outer", plan[1])

    _, subs_a, subs_b, subs_out = plan
    return ("einsum", list(subs_a), list(subs_b), list(subs_out))


def _execute_compiled_plan(
    tensors: Sequence[np.ndarray],
    compiled_steps: tuple[tuple[int, int, int, tuple[Any, ...]], ...],
    final_edges: tuple[Any, ...],
) -> np.ndarray:
    """Execute a pre-compiled contraction schedule using contiguous BLAS matmul/dot."""
    n = len(tensors)
    if n == 0:
        return np.array(1.0 + 0.0j)
    if n == 1:
        if not final_edges:
            return tensors[0]
        return _reduce_single_tensor_traces(tensors[0], final_edges, ())

    slots: list[np.ndarray | None] = [None] * (n + len(compiled_steps))
    slots[:n] = tensors

    for tid_a, tid_b, out_id, spec in compiled_steps:
        arr_a = slots[tid_a]
        arr_b = slots[tid_b]
        slots[tid_a] = None
        slots[tid_b] = None
        assert arr_a is not None and arr_b is not None
        kind = spec[0]

        if kind == "gemm_2d":
            _, a_tr, b_tr, swap_2d, out_perm = spec
            a_mat = arr_a.T if a_tr else arr_a
            b_mat = arr_b.T if b_tr else arr_b
            if swap_2d:
                slots[out_id] = np.matmul(b_mat.T, a_mat.T)
            else:
                res = np.matmul(a_mat, b_mat)
                if out_perm is None:
                    slots[out_id] = res
                elif res.ndim == 2:
                    slots[out_id] = res.T
                else:
                    slots[out_id] = np.transpose(res, out_perm)
        elif kind == "gemm":
            (
                _,
                a_mode,
                b_mode,
                m_dim,
                n_dim,
                c_dim,
                perm_a,
                perm_b,
                swap_out,
                out_shape,
                out_perm,
            ) = spec
            if a_mode == 0 and arr_a.flags.c_contiguous:
                a_2d = arr_a.reshape(m_dim, c_dim)
            elif a_mode == 1 and arr_a.flags.c_contiguous:
                a_2d = arr_a.reshape(c_dim, m_dim).T
            else:
                a_2d = np.transpose(arr_a, perm_a).reshape(m_dim, c_dim)

            if b_mode == 0 and arr_b.flags.c_contiguous:
                b_2d = arr_b.reshape(c_dim, n_dim)
            elif b_mode == 1 and arr_b.flags.c_contiguous:
                b_2d = arr_b.reshape(n_dim, c_dim).T
            else:
                b_2d = np.transpose(arr_b, perm_b).reshape(c_dim, n_dim)

            if swap_out:
                slots[out_id] = np.matmul(b_2d.T, a_2d.T).reshape(out_shape)
            else:
                res = np.matmul(a_2d, b_2d).reshape(out_shape)
                if out_perm is None:
                    slots[out_id] = res
                elif res.ndim == 2:
                    slots[out_id] = res.T
                else:
                    slots[out_id] = np.transpose(res, out_perm)
        elif kind == "dot":
            _, same_order, a_id, b_id, contract_a, contract_b = spec
            if same_order and arr_a.flags.c_contiguous and arr_b.flags.c_contiguous:
                slots[out_id] = np.asarray(np.dot(arr_a.ravel(), arr_b.ravel()))
            else:
                a_1d = (
                    arr_a.ravel()
                    if a_id and arr_a.flags.c_contiguous
                    else np.transpose(arr_a, contract_a).reshape(-1)
                )
                b_1d = (
                    arr_b.ravel()
                    if b_id and arr_b.flags.c_contiguous
                    else np.transpose(arr_b, contract_b).reshape(-1)
                )
                slots[out_id] = np.asarray(np.dot(a_1d, b_1d))
        elif kind == "batched_gemm":
            (
                _,
                a_mode,
                b_mode,
                b_dim,
                m_dim,
                n_dim,
                c_dim,
                perm_a,
                perm_b,
                out_shape,
                out_perm,
            ) = spec
            if a_mode == 0 and arr_a.flags.c_contiguous:
                a_3d = arr_a.reshape(b_dim, m_dim, c_dim)
            elif a_mode == 1 and arr_a.flags.c_contiguous:
                a_3d = arr_a.reshape(b_dim, c_dim, m_dim).swapaxes(1, 2)
            else:
                a_3d = np.transpose(arr_a, perm_a).reshape(b_dim, m_dim, c_dim)

            if b_mode == 0 and arr_b.flags.c_contiguous:
                b_3d = arr_b.reshape(b_dim, c_dim, n_dim)
            elif b_mode == 1 and arr_b.flags.c_contiguous:
                b_3d = arr_b.reshape(b_dim, n_dim, c_dim).swapaxes(1, 2)
            else:
                b_3d = np.transpose(arr_b, perm_b).reshape(b_dim, c_dim, n_dim)

            res = np.matmul(a_3d, b_3d).reshape(out_shape)
            slots[out_id] = res if out_perm is None else np.transpose(res, out_perm)
        elif kind == "elemwise":
            _, perm_a_ew, perm_b_ew, out_perm = spec
            a_ew = arr_a if perm_a_ew is None else np.transpose(arr_a, perm_a_ew)
            b_ew = arr_b if perm_b_ew is None else np.transpose(arr_b, perm_b_ew)
            res = a_ew * b_ew
            slots[out_id] = res if out_perm is None else np.transpose(res, out_perm)
        elif kind == "scalar":
            out_perm = spec[1]
            res = np.asarray(arr_a * arr_b)
            slots[out_id] = res if out_perm is None else np.transpose(res, out_perm)
        elif kind == "outer":
            out_perm = spec[1]
            res = np.multiply.outer(arr_a, arr_b)
            slots[out_id] = res if out_perm is None else np.transpose(res, out_perm)
        else:
            _, subs_a, subs_b, subs_out = spec
            slots[out_id] = np.einsum(arr_a, subs_a, arr_b, subs_b, subs_out, optimize=False)

    final_arr = slots[-1]
    assert final_arr is not None
    if final_edges:
        return _reduce_single_tensor_traces(final_arr, final_edges, ())
    return final_arr


@lru_cache(maxsize=1024)
def _compile_network_plan_cached(
    method: str,
    budget: int | None,
    itemsize: int,
    edges_key: tuple[tuple[str, ...], ...],
    dims_key: tuple[tuple[int, ...], ...],
) -> tuple[
    _PlannedPath,
    ContractionPlan,
    ContractionCostReport,
    tuple[tuple[int, int, int, tuple[Any, ...]], ...] | None,
    tuple[str, ...],
]:
    size_dict: dict[str, int] = {}
    for edges, dims in zip(edges_key, dims_key, strict=False):
        for e, d in zip(edges, dims, strict=False):
            size_dict[e] = d

    opt = TensorContractionOptimizer(method=method, max_memory_bytes=budget, itemsize=itemsize)
    planned, cost_rep, _, _ = opt.plan_with_report(
        edges_key,
        size_dict,
        max_memory_bytes=budget,
        itemsize=itemsize,
    )
    plan = _to_contraction_plan(planned)

    if planned.sliced_indices or len(edges_key) <= 1:
        final_e = edges_key[0] if len(edges_key) == 1 else ()
        return planned, plan, cost_rep, None, final_e

    active_edges: dict[int, tuple[str, ...]] = {i: edges for i, edges in enumerate(edges_key)}
    compiled: list[tuple[int, int, int, tuple[Any, ...]]] = []
    next_id = len(edges_key)
    for tid_a, tid_b, out_edges in planned.steps:
        ea = active_edges.pop(tid_a)
        eb = active_edges.pop(tid_b)
        out_str = tuple(str(e) for e in out_edges)
        spec = _compile_step_spec(ea, eb, out_str, size_dict)
        compiled.append((tid_a, tid_b, next_id, spec))
        active_edges[next_id] = out_str
        next_id += 1
    final_e = next(iter(active_edges.values()))
    return planned, plan, cost_rep, tuple(compiled), final_e


class TensorNetworkSimulator:
    """Exact local-gate tensor-network simulator backed by tensor_ops."""

    def __init__(
        self,
        *,
        dtype: str | np.dtype = "complex128",
        max_intermediate_dim: int | None = None,
        optimizer: str | TensorContractionOptimizer = "greedy",
        max_memory_bytes: int | None = None,
    ) -> None:
        try:
            self.dtype = np.dtype(dtype)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "TensorNetworkSimulator dtype must be complex64 or complex128."
            ) from exc
        if self.dtype not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValidationError("TensorNetworkSimulator dtype must be complex64 or complex128.")
        if max_intermediate_dim is not None:
            if (
                isinstance(max_intermediate_dim, bool)
                or not isinstance(max_intermediate_dim, (int, np.integer))
                or int(max_intermediate_dim) < 1
            ):
                raise ValidationError("max_intermediate_dim must be >= 1 when specified.")
            max_intermediate_dim = int(max_intermediate_dim)
        if max_memory_bytes is not None:
            if (
                isinstance(max_memory_bytes, bool)
                or not isinstance(max_memory_bytes, (int, np.integer))
                or int(max_memory_bytes) <= 0
            ):
                raise ValidationError("max_memory_bytes must be a positive integer.")
            max_memory_bytes = int(max_memory_bytes)
        self.max_intermediate_dim = max_intermediate_dim
        self.max_memory_bytes = max_memory_bytes
        if isinstance(optimizer, str):
            self.optimizer = TensorContractionOptimizer(
                method=optimizer,
                max_memory_bytes=max_memory_bytes,
                itemsize=int(self.dtype.itemsize),
            )
        elif isinstance(optimizer, TensorContractionOptimizer):
            self.optimizer = optimizer
        else:
            raise ValidationError("optimizer must be a method name or TensorContractionOptimizer.")
        self.last_report: TensorNetworkReport | None = None
        self.last_cost_report: ContractionCostReport | None = None
        self._tensor_ops = _TensorOps()
        self._ket0 = np.array([1.0, 0.0], dtype=self.dtype)
        self._ket1 = np.array([0.0, 1.0], dtype=self.dtype)
        self._pauli_mats = {k: v.astype(self.dtype, copy=False) for k, v in _PAULI_MATRICES.items()}

    def _contract_network(
        self,
        tensors: Sequence[np.ndarray],
        edges_list: Sequence[tuple[str, ...]],
        size_dict: Mapping[str, int],
        *,
        max_memory_bytes: int | None = None,
    ) -> tuple[np.ndarray, ContractionPlan, ContractionCostReport]:
        budget = self.max_memory_bytes if max_memory_bytes is None else max_memory_bytes
        if not tensors:
            plan = ContractionPlan(0, (), 0, 1, 0, 1)
            cost_rep = ContractionCostReport(
                flops=0,
                peak_memory_bytes=int(self.dtype.itemsize),
                intermediate_rank=0,
                sliced_indices=(),
                method=self.optimizer.method,
            )
            self.last_cost_report = cost_rep
            return np.array(1.0 + 0.0j, dtype=self.dtype), plan, cost_rep

        use_compiled = type(self.optimizer) is TensorContractionOptimizer
        if use_compiled:
            edges_key = tuple(tuple(e) for e in edges_list)
            dims_key = tuple(tuple(int(size_dict[e]) for e in edges) for edges in edges_key)
            planned, plan, cost_rep, compiled_steps, final_e = _compile_network_plan_cached(
                self.optimizer.method,
                budget,
                int(self.dtype.itemsize),
                edges_key,
                dims_key,
            )
        else:
            planned, cost_rep, _, _ = self.optimizer.plan_with_report(
                edges_list,
                size_dict,
                max_memory_bytes=budget,
                itemsize=int(self.dtype.itemsize),
            )
            plan = _to_contraction_plan(planned)
            compiled_steps = None
            final_e = ()

        if (
            self.max_intermediate_dim is not None
            and planned.max_intermediate_dim > self.max_intermediate_dim
        ):
            raise ValidationError(
                f"Contraction intermediate dimension {planned.max_intermediate_dim} "
                f"exceeds limit {self.max_intermediate_dim}."
            )

        if not planned.sliced_indices:
            if compiled_steps is not None:
                val_arr = _execute_compiled_plan(tensors, compiled_steps, final_e)
            elif len(tensors) == 1:
                val_arr = (
                    tensors[0]
                    if not edges_list[0]
                    else _reduce_single_tensor_traces(tensors[0], edges_list[0], ())
                )
            else:
                val_arr = _ops_execute_planned_path(tensors, edges_list, planned)
        else:
            val_arr, cost_rep = self.optimizer.contract(
                tensors,
                edges_list,
                size_dict,
                max_memory_bytes=budget,
            )
        self.last_cost_report = cost_rep
        return val_arr, plan, cost_rep

    def _build_ket_network(
        self,
        operations,
        active_qubits: Sequence[int],
        resolved: Mapping[str, object],
        *,
        bra_bits: Mapping[int, int] | None = None,
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int]]:
        ops = self._tensor_ops
        tensors: list[np.ndarray] = []
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        # Initial |0> state vectors on active qubits.
        ket0 = self._ket0
        wire_edge: dict[int, str] = {}
        for q in active_qubits:
            e = new_edge()
            wire_edge[q] = e
            tensors.append(ket0)
            edges_list.append((e,))

        # Local gate tensors.
        for op in operations:
            if op.name == "barrier":
                continue
            mat = _gate_matrix(
                op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
            ).astype(self.dtype, copy=False)
            k = len(op.qubits)
            gate_tensor = mat.reshape((2,) * (2 * k))
            in_edges = [wire_edge[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                wire_edge[q] = oe
            tensors.append(gate_tensor)
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        if bra_bits is not None:
            for q in active_qubits:
                bit = bra_bits[q]
                tensors.append(self._ket0 if bit == 0 else self._ket1)
                edges_list.append((wire_edge[q],))

        return tensors, edges_list, size_dict

    def _build_absorbed_amplitude_network(
        self,
        operations: Sequence,
        active_qubits: Sequence[int],
        resolved: Mapping[str, object],
        bra_bits: Mapping[int, int],
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int], complex]:
        """Build an amplitude tensor network with 1q fusion, 2q absorption, and boundary
        contraction.
        """
        dtype = self.dtype
        ops = self._tensor_ops
        init_vec: dict[int, np.ndarray | None] = {q: self._ket0 for q in active_qubits}
        pending_diag: dict[int, tuple[complex, complex] | None] = {q: None for q in active_qubits}
        pending_mat: dict[int, np.ndarray | None] = {q: None for q in active_qubits}
        wire_edge: dict[int, str | None] = {q: None for q in active_qubits}
        last_tid: dict[int, int] = {}
        last_pair_qubits: dict[int, tuple[int, int]] = {}

        tensors: list[np.ndarray] = []
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        for op in operations:
            name = op.name
            if name == "barrier":
                continue
            pvals = [float(p.evaluate(resolved)) for p in op.params] if op.params else []
            if _is_identity_op(name, pvals):
                continue

            qubits = op.qubits
            k = len(qubits)
            if k == 1:
                q = qubits[0]
                iv = init_vec[q]
                if iv is not None:
                    if name in _DIAG_1Q_GATES:
                        d0, d1 = _diag_1q_values(name, pvals[0] if pvals else None)
                        init_vec[q] = np.array([iv[0] * d0, iv[1] * d1], dtype=dtype)
                    else:
                        u = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
                        init_vec[q] = u @ iv
                else:
                    if name in _DIAG_1Q_GATES:
                        d0, d1 = _diag_1q_values(name, pvals[0] if pvals else None)
                        pm = pending_mat[q]
                        if pm is not None:
                            m = pm.copy()
                            m[0, :] *= d0
                            m[1, :] *= d1
                            pending_mat[q] = m
                        else:
                            pd = pending_diag[q]
                            if pd is not None:
                                pending_diag[q] = (d0 * pd[0], d1 * pd[1])
                            else:
                                pending_diag[q] = (d0, d1)
                    else:
                        u = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
                        pm = pending_mat[q]
                        if pm is not None:
                            pending_mat[q] = u @ pm
                        else:
                            pd = pending_diag[q]
                            if pd is not None:
                                m = np.empty((2, 2), dtype=dtype)
                                m[:, 0] = u[:, 0] * pd[0]
                                m[:, 1] = u[:, 1] * pd[1]
                                pending_mat[q] = m
                                pending_diag[q] = None
                            else:
                                pending_mat[q] = u
                continue

            mat = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
            p_diags = [pending_diag[q] for q in qubits]
            p_mats = [pending_mat[q] for q in qubits]
            for q in qubits:
                pending_diag[q] = None
                pending_mat[q] = None

            if k == 2:
                q0, q1 = qubits
                tid0 = last_tid.get(q0, -1)
                if tid0 >= 0 and tid0 == last_tid.get(q1, -2) and tid0 in last_pair_qubits:
                    prev_pair = last_pair_qubits[tid0]
                    absorbed_mat = _absorb_1q_into_gate_inputs(
                        mat, 2, p_diags, p_mats, dtype
                    ).reshape(4, 4)
                    if prev_pair != (q0, q1):
                        absorbed_mat = _swap_4x4_qubits(absorbed_mat)
                    prev_t = tensors[tid0]
                    rem_shape = prev_t.shape[2:]
                    tensors[tid0] = (absorbed_mat @ prev_t.reshape(4, -1)).reshape(
                        (2, 2, *rem_shape)
                    )
                    continue

            tensor = _absorb_1q_into_gate_inputs(mat, k, p_diags, p_mats, dtype)
            out_edges = [new_edge() for _ in range(k)]
            in_edges: list[str] = []
            contract_in: list[tuple[int, np.ndarray]] = []
            for j, q in enumerate(qubits):
                iv = init_vec[q]
                if iv is not None:
                    contract_in.append((k + j, iv))
                    init_vec[q] = None
                else:
                    we = wire_edge[q]
                    assert we is not None
                    in_edges.append(we)

            for ax, vec in reversed(contract_in):
                tensor = _absorb_vec_into_axis(tensor, ax, vec)

            tid = len(tensors)
            tensors.append(tensor)
            edges_list.append(tuple(out_edges) + tuple(in_edges))
            for q, oe in zip(qubits, out_edges, strict=False):
                wire_edge[q] = oe
                last_tid[q] = tid
            if k == 2:
                last_pair_qubits[tid] = (qubits[0], qubits[1])

        scalar_factor = 1.0 + 0.0j
        for q in active_qubits:
            bit = bra_bits[q]
            iv = init_vec[q]
            if iv is not None:
                scalar_factor *= complex(iv[bit])
                continue

            pm = pending_mat[q]
            pd = pending_diag[q]
            if pm is not None:
                bra_vec = pm[bit, :]
            elif pd is not None:
                bra_vec = (
                    np.array([pd[0], 0.0], dtype=dtype)
                    if bit == 0
                    else np.array([0.0, pd[1]], dtype=dtype)
                )
            else:
                bra_vec = self._ket0 if bit == 0 else self._ket1

            tid = last_tid[q]
            we = wire_edge[q]
            assert we is not None
            t_edges = edges_list[tid]
            ax = t_edges.index(we)
            tensors[tid] = _absorb_vec_into_axis(tensors[tid], ax, bra_vec)
            edges_list[tid] = t_edges[:ax] + t_edges[ax + 1 :]
            size_dict.pop(we, None)

        rem_tensors: list[np.ndarray] = []
        rem_edges: list[tuple[str, ...]] = []
        for t, e in zip(tensors, edges_list, strict=False):
            if not e:
                scalar_factor *= complex(t.item())
            else:
                rem_tensors.append(t)
                rem_edges.append(e)

        return rem_tensors, rem_edges, size_dict, scalar_factor

    def _build_overlap_network(
        self,
        ops_a: Sequence,
        ops_b: Sequence,
        num_qubits: int,
        resolved_a: Mapping[str, object],
        resolved_b: Mapping[str, object],
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int]]:
        ops = self._tensor_ops
        tensors: list[np.ndarray] = []
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        ket0 = self._ket0
        bra0 = self._ket0
        wire: dict[int, str] = {}
        for q in range(num_qubits):
            e = new_edge()
            wire[q] = e
            tensors.append(ket0)
            edges_list.append((e,))

        for op in ops_b:
            mat = _gate_matrix(
                op.name, [p.evaluate(resolved_b) for p in op.params], ops, op.matrix
            ).astype(self.dtype, copy=False)
            k = len(op.qubits)
            in_edges = [wire[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                wire[q] = oe
            tensors.append(mat.reshape((2,) * (2 * k)))
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        for op in reversed(ops_a):
            mat = _gate_matrix(
                op.name, [p.evaluate(resolved_a) for p in op.params], ops, op.matrix
            ).astype(self.dtype, copy=False)
            k = len(op.qubits)
            adj = mat.conj().T.reshape((2,) * (2 * k))
            in_edges = [wire[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                wire[q] = oe
            tensors.append(adj)
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        for q in range(num_qubits):
            tensors.append(bra0)
            edges_list.append((wire[q],))

        return tensors, edges_list, size_dict

    def _build_absorbed_overlap_network(
        self,
        ops_a: Sequence,
        ops_b: Sequence,
        num_qubits: int,
        resolved_a: Mapping[str, object],
        resolved_b: Mapping[str, object],
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int], complex]:
        """Build <0|U_a^H U_b|0> with suffix cancellation, 1q/2q fusion, and boundary absorption."""
        dtype = self.dtype
        ops = self._tensor_ops
        eval_a: list[tuple[Any, list[float]]] = [
            (op, [float(p.evaluate(resolved_a)) for p in op.params] if op.params else [])
            for op in ops_a
        ]
        eval_b: list[tuple[Any, list[float]]] = [
            (op, [float(p.evaluate(resolved_b)) for p in op.params] if op.params else [])
            for op in ops_b
        ]
        eval_a = [(op, pv) for op, pv in eval_a if not _is_identity_op(op.name, pv)]
        eval_b = [(op, pv) for op, pv in eval_b if not _is_identity_op(op.name, pv)]

        # Cancel identical trailing gates: G^H G = I.
        while eval_a and eval_b:
            op_a, pv_a = eval_a[-1]
            op_b, pv_b = eval_b[-1]
            if op_a.name != op_b.name or op_a.qubits != op_b.qubits or pv_a != pv_b:
                break
            if op_a.name == "unitary" and not np.array_equal(op_a.matrix, op_b.matrix):
                break
            eval_a.pop()
            eval_b.pop()

        if not eval_a and not eval_b:
            return [], [], {}, 1.0 + 0.0j

        init_vec: dict[int, np.ndarray | None] = {q: self._ket0 for q in range(num_qubits)}
        pending_diag: dict[int, tuple[complex, complex] | None] = {
            q: None for q in range(num_qubits)
        }
        pending_mat: dict[int, np.ndarray | None] = {q: None for q in range(num_qubits)}
        wire_edge: dict[int, str | None] = {q: None for q in range(num_qubits)}
        last_tid: dict[int, int] = {}
        last_pair_qubits: dict[int, tuple[int, int]] = {}

        tensors: list[np.ndarray] = []
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        def apply_gate(op, pvals: list[float], adjoint: bool) -> None:
            name = op.name
            qubits = op.qubits
            k = len(qubits)
            if k == 1:
                q = qubits[0]
                iv = init_vec[q]
                if name in _DIAG_1Q_GATES:
                    d0, d1 = _diag_1q_values(name, pvals[0] if pvals else None)
                    if adjoint:
                        d0, d1 = d0.conjugate(), d1.conjugate()
                    if iv is not None:
                        init_vec[q] = np.array([iv[0] * d0, iv[1] * d1], dtype=dtype)
                    else:
                        pm = pending_mat[q]
                        if pm is not None:
                            m = pm.copy()
                            m[0, :] *= d0
                            m[1, :] *= d1
                            pending_mat[q] = m
                        else:
                            pd = pending_diag[q]
                            if pd is not None:
                                pending_diag[q] = (d0 * pd[0], d1 * pd[1])
                            else:
                                pending_diag[q] = (d0, d1)
                else:
                    u = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
                    if adjoint:
                        u = u.conj().T
                    if iv is not None:
                        init_vec[q] = u @ iv
                    else:
                        pm = pending_mat[q]
                        if pm is not None:
                            pending_mat[q] = u @ pm
                        else:
                            pd = pending_diag[q]
                            if pd is not None:
                                m = np.empty((2, 2), dtype=dtype)
                                m[:, 0] = u[:, 0] * pd[0]
                                m[:, 1] = u[:, 1] * pd[1]
                                pending_mat[q] = m
                                pending_diag[q] = None
                            else:
                                pending_mat[q] = u
                return

            mat = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
            if adjoint:
                mat = mat.conj().T
            p_diags = [pending_diag[q] for q in qubits]
            p_mats = [pending_mat[q] for q in qubits]
            for q in qubits:
                pending_diag[q] = None
                pending_mat[q] = None

            if k == 2:
                q0, q1 = qubits
                tid0 = last_tid.get(q0, -1)
                if tid0 >= 0 and tid0 == last_tid.get(q1, -2) and tid0 in last_pair_qubits:
                    prev_pair = last_pair_qubits[tid0]
                    absorbed_mat = _absorb_1q_into_gate_inputs(
                        mat, 2, p_diags, p_mats, dtype
                    ).reshape(4, 4)
                    if prev_pair != (q0, q1):
                        absorbed_mat = _swap_4x4_qubits(absorbed_mat)
                    prev_t = tensors[tid0]
                    rem_shape = prev_t.shape[2:]
                    tensors[tid0] = (absorbed_mat @ prev_t.reshape(4, -1)).reshape(
                        (2, 2, *rem_shape)
                    )
                    return

            tensor = _absorb_1q_into_gate_inputs(mat, k, p_diags, p_mats, dtype)
            out_edges = [new_edge() for _ in range(k)]
            in_edges: list[str] = []
            contract_in: list[tuple[int, np.ndarray]] = []
            for j, q in enumerate(qubits):
                iv = init_vec[q]
                if iv is not None:
                    contract_in.append((k + j, iv))
                    init_vec[q] = None
                else:
                    we = wire_edge[q]
                    assert we is not None
                    in_edges.append(we)

            for ax, vec in reversed(contract_in):
                tensor = _absorb_vec_into_axis(tensor, ax, vec)

            tid = len(tensors)
            tensors.append(tensor)
            edges_list.append(tuple(out_edges) + tuple(in_edges))
            for q, oe in zip(qubits, out_edges, strict=False):
                wire_edge[q] = oe
                last_tid[q] = tid
            if k == 2:
                last_pair_qubits[tid] = (qubits[0], qubits[1])

        for op, pv in eval_b:
            apply_gate(op, pv, False)
        for op, pv in reversed(eval_a):
            apply_gate(op, pv, True)

        scalar_factor = 1.0 + 0.0j
        for q in range(num_qubits):
            iv = init_vec[q]
            if iv is not None:
                scalar_factor *= complex(iv[0])
                continue
            pm = pending_mat[q]
            pd = pending_diag[q]
            if pm is not None:
                bra_vec = pm[0, :]
            elif pd is not None:
                bra_vec = np.array([pd[0], 0.0], dtype=dtype)
            else:
                bra_vec = self._ket0
            tid = last_tid[q]
            we = wire_edge[q]
            assert we is not None
            t_edges = edges_list[tid]
            ax = t_edges.index(we)
            tensors[tid] = _absorb_vec_into_axis(tensors[tid], ax, bra_vec)
            edges_list[tid] = t_edges[:ax] + t_edges[ax + 1 :]
            size_dict.pop(we, None)

        rem_tensors: list[np.ndarray] = []
        rem_edges: list[tuple[str, ...]] = []
        for t, e in zip(tensors, edges_list, strict=False):
            if not e:
                scalar_factor *= complex(t.item())
            else:
                rem_tensors.append(t)
                rem_edges.append(e)

        return rem_tensors, rem_edges, size_dict, scalar_factor

    def _absorb_rank1_boundaries(
        self,
        tensors: list[np.ndarray],
        edges_list: list[tuple[str, ...]],
        size_dict: dict[str, int],
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int]]:
        """Contract rank-1 boundary vectors into adjacent gate tensors in O(N) before planning."""
        n_nodes = len(tensors)
        if n_nodes <= 1:
            return list(tensors), list(edges_list), size_dict

        has_rank1 = False
        for edges in edges_list:
            if len(edges) == 1:
                has_rank1 = True
                break
        if not has_rank1:
            return list(tensors), list(edges_list), size_dict

        arrs: list[np.ndarray | None] = list(tensors)
        edges_arr: list[tuple[str, ...]] = list(edges_list)
        alive = [True] * n_nodes

        edge_map: dict[str, list[int]] = {}
        queue: deque[int] = deque()
        for idx, edges in enumerate(edges_arr):
            for e in edges:
                edge_map.setdefault(e, []).append(idx)
            if len(edges) == 1:
                queue.append(idx)

        while queue:
            idx = queue.popleft()
            if not alive[idx]:
                continue
            edges = edges_arr[idx]
            if len(edges) != 1:
                continue
            e = edges[0]
            neighbors = [n for n in edge_map.get(e, ()) if n != idx and alive[n]]
            if len(neighbors) != 1:
                continue
            nb = neighbors[0]
            nb_edges = edges_arr[nb]
            nb_arr = arrs[nb]
            vec_arr = arrs[idx]
            assert nb_arr is not None and vec_arr is not None

            out_e = tuple(x for x in nb_edges if x != e)
            if nb_edges.count(e) == 1 and vec_arr.shape == (2,):
                pos = nb_edges.index(e)
                merged = _absorb_vec_into_axis(nb_arr, pos, vec_arr)
            elif nb_edges.count(e) == 1:
                pos = nb_edges.index(e)
                merged = np.tensordot(nb_arr, vec_arr, axes=([pos], [0]))
            else:
                merged = _contract_pair(nb_arr, nb_edges, vec_arr, edges, out_e)

            arrs[nb] = merged
            edges_arr[nb] = out_e
            alive[idx] = False
            arrs[idx] = None
            size_dict.pop(e, None)
            edge_map.pop(e, None)
            if len(out_e) == 1:
                queue.append(nb)

        cur_tensors = [a for a, ok in zip(arrs, alive, strict=False) if ok and a is not None]
        cur_edges = [e for e, ok in zip(edges_arr, alive, strict=False) if ok]
        return cur_tensors, cur_edges, size_dict

    def _parse_bitstring(
        self, bitstring: str | Sequence[int] | int, num_qubits: int
    ) -> dict[int, int]:
        if isinstance(bitstring, bool):
            raise ValidationError(
                "bitstring must be a string, sequence of 0/1, or integer (not bool)."
            )
        if isinstance(bitstring, (int, np.integer)):
            bit_int = int(bitstring)
            if bit_int < 0 or bit_int >= (1 << num_qubits):
                raise ValidationError(
                    f"bitstring integer {bit_int} out of range for {num_qubits} qubits."
                )
            s = f"{bit_int:0{num_qubits}b}"
            return {q: int(ch) for q, ch in enumerate(s)}
        if isinstance(bitstring, str):
            if len(bitstring) != num_qubits or set(bitstring) - {"0", "1"}:
                raise ValidationError(
                    f"bitstring must be a length-{num_qubits} string of '0' and '1'."
                )
            return {q: int(ch) for q, ch in enumerate(bitstring)}
        if isinstance(bitstring, Sequence):
            if len(bitstring) != num_qubits or any(
                isinstance(b, bool) or not isinstance(b, (int, np.integer)) or int(b) not in (0, 1)
                for b in bitstring
            ):
                raise ValidationError(
                    f"bitstring sequence must have length {num_qubits} with values 0 or 1."
                )
            return {q: int(b) for q, b in enumerate(bitstring)}
        raise ValidationError("bitstring must be a string, sequence of 0/1, or integer.")

    def cost_report(
        self,
        circuit: Circuit,
        *,
        max_memory_bytes: int | None = None,
    ) -> ContractionCostReport:
        """Estimate contraction FLOPs, peak memory bytes, rank, and slicing for a circuit."""
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        ops_list = [op for op in circuit.operations if op.name not in ("barrier", "id")]

        has_started: dict[int, bool] = {q: False for q in range(n)}
        wire: dict[int, str | None] = {q: None for q in range(n)}
        last_tid: dict[int, int] = {}
        last_pair_qubits: dict[int, tuple[int, int]] = {}
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        for op in ops_list:
            qubits = op.qubits
            k = len(qubits)
            if k == 1:
                continue
            if k == 2:
                q0, q1 = qubits
                tid0 = last_tid.get(q0, -1)
                if tid0 >= 0 and tid0 == last_tid.get(q1, -2) and tid0 in last_pair_qubits:
                    continue
            out_edges = [new_edge() for _ in range(k)]
            in_edges: list[str] = []
            for q in qubits:
                if not has_started[q]:
                    has_started[q] = True
                else:
                    we = wire[q]
                    assert we is not None
                    in_edges.append(we)
            tid = len(edges_list)
            edges_list.append(tuple(out_edges) + tuple(in_edges))
            for q, oe in zip(qubits, out_edges, strict=False):
                wire[q] = oe
                last_tid[q] = tid
            if k == 2:
                last_pair_qubits[tid] = (qubits[0], qubits[1])

        for q in range(n):
            if has_started[q]:
                tid = last_tid[q]
                we = wire[q]
                assert we is not None
                t_edges = edges_list[tid]
                ax = t_edges.index(we)
                edges_list[tid] = t_edges[:ax] + t_edges[ax + 1 :]
                size_dict.pop(we, None)

        edges_list = [e for e in edges_list if e]

        budget = self.max_memory_bytes if max_memory_bytes is None else max_memory_bytes
        _, report, _, _ = self.optimizer.plan_with_report(
            edges_list,
            size_dict,
            max_memory_bytes=budget,
            itemsize=int(self.dtype.itemsize),
        )
        self.last_cost_report = report
        return report

    def amplitude(
        self,
        circuit: Circuit,
        bitstring: str | Sequence[int] | int,
        bindings: Mapping[str, object] | None = None,
    ) -> complex:
        """Compute exact <bitstring|U|0...0> amplitude via tensor-network contraction."""
        t0 = time.perf_counter()
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        bra_bits = self._parse_bitstring(bitstring, n)
        resolved = _normalize_scalar_bindings(circuit, bindings)

        active_qubits = tuple(range(n))
        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        tensors, edges_list, size_dict, scalar_factor = self._build_absorbed_amplitude_network(
            ops_list, active_qubits, resolved, bra_bits
        )
        if len(tensors) > 1:
            tensors, edges_list, size_dict = self._absorb_rank1_boundaries(
                tensors, edges_list, size_dict
            )

        raw_val, plan, _ = self._contract_network(tensors, edges_list, size_dict)
        val = complex(raw_val.item()) * scalar_factor
        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            val *= complex(np.exp(1j * gp))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_report = TensorNetworkReport(
            num_qubits=n,
            num_gates=len(ops_list),
            num_tensors=plan.num_tensors,
            lightcone_qubits=n,
            plan=plan,
            value=val,
            elapsed_ms=elapsed_ms,
        )
        return val

    def overlap(
        self,
        circuit_a: Circuit,
        circuit_b: Circuit,
        *,
        bindings_a: Mapping[str, object] | None = None,
        bindings_b: Mapping[str, object] | None = None,
    ) -> complex:
        """Compute exact inner product <psi_a | psi_b> without allocating a 2^n statevector."""
        t0 = time.perf_counter()
        _require_unitary_circuit(circuit_a)
        _require_unitary_circuit(circuit_b)
        if circuit_a.num_qubits != circuit_b.num_qubits:
            raise ValidationError(
                f"Circuit qubit count mismatch: {circuit_a.num_qubits} vs {circuit_b.num_qubits}."
            )

        n = circuit_a.num_qubits
        resolved_a = _normalize_scalar_bindings(circuit_a, bindings_a)
        resolved_b = _normalize_scalar_bindings(circuit_b, bindings_b)
        ops_a = [op for op in circuit_a.operations if op.name != "barrier"]
        ops_b = [op for op in circuit_b.operations if op.name != "barrier"]

        tensors, edges_list, size_dict, scalar_factor = self._build_absorbed_overlap_network(
            ops_a, ops_b, n, resolved_a, resolved_b
        )
        if len(tensors) > 1:
            tensors, edges_list, size_dict = self._absorb_rank1_boundaries(
                tensors, edges_list, size_dict
            )

        raw_val, plan, _ = self._contract_network(tensors, edges_list, size_dict)
        val = complex(raw_val.item()) * scalar_factor
        gp_a = float(circuit_a.global_phase.evaluate(resolved_a))
        gp_b = float(circuit_b.global_phase.evaluate(resolved_b))
        if gp_a != 0.0 or gp_b != 0.0:
            val *= complex(np.exp(1j * (gp_b - gp_a)))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_report = TensorNetworkReport(
            num_qubits=n,
            num_gates=len(ops_a) + len(ops_b),
            num_tensors=plan.num_tensors,
            lightcone_qubits=n,
            plan=plan,
            value=val,
            elapsed_ms=elapsed_ms,
        )
        return val

    def fidelity(
        self,
        circuit_a: Circuit,
        circuit_b: Circuit,
        *,
        bindings_a: Mapping[str, object] | None = None,
        bindings_b: Mapping[str, object] | None = None,
    ) -> float:
        """Compute exact state fidelity |<psi_a | psi_b>|^2 without allocating a 2^n statevector."""
        ov = self.overlap(
            circuit_a,
            circuit_b,
            bindings_a=bindings_a,
            bindings_b=bindings_b,
        )
        return float(abs(ov) ** 2)

    def _lightcone_operations(
        self, operations: Sequence, target_qubits: set[int]
    ) -> tuple[list, tuple[int, ...]]:
        """Prune gates outside the causal lightcone of target_qubits."""
        kept_indexed, active_qubits = self._lightcone_indexed(operations, target_qubits, None)
        return [op for _, op in kept_indexed], active_qubits

    def _lightcone_indexed(
        self,
        operations: Sequence,
        target_qubits: set[int],
        site_map: Mapping[int, str] | None,
    ) -> tuple[list[tuple[int, Any]], tuple[int, ...]]:
        """Prune gates outside the causal lightcone (and commuting terminal gates)."""
        active = set(target_qubits)
        pure_pauli: dict[int, str] = dict(site_map) if site_map is not None else {}
        kept_rev: list[tuple[int, Any]] = []
        for idx in range(len(operations) - 1, -1, -1):
            op = operations[idx]
            name = op.name
            if name == "barrier" or name == "id":
                continue
            qubits = op.qubits
            k = len(qubits)
            if k == 1:
                q0 = qubits[0]
                if q0 not in active:
                    continue
                if pure_pauli:
                    p0 = pure_pauli.get(q0)
                    if p0 is not None:
                        if (
                            (p0 == "Z" and name in _Z_COMMUTING_GATES)
                            or (p0 == "X" and name in _X_COMMUTING_GATES)
                            or (p0 == "Y" and name in _Y_COMMUTING_GATES)
                        ):
                            continue
                        pure_pauli.pop(q0, None)
                kept_rev.append((idx, op))
                continue

            if k == 2:
                q0, q1 = qubits
                in0 = q0 in active
                in1 = q1 in active
                if not (in0 or in1):
                    continue
                if pure_pauli:
                    p0 = pure_pauli.get(q0) if in0 else None
                    p1 = pure_pauli.get(q1) if in1 else None
                    if (not in0 or p0 is not None) and (not in1 or p1 is not None):
                        if (
                            (
                                name in _Z_COMMUTING_GATES
                                and (not in0 or p0 == "Z")
                                and (not in1 or p1 == "Z")
                            )
                            or (
                                name in _X_COMMUTING_GATES
                                and (not in0 or p0 == "X")
                                and (not in1 or p1 == "X")
                            )
                            or (
                                name in _Y_COMMUTING_GATES
                                and (not in0 or p0 == "Y")
                                and (not in1 or p1 == "Y")
                            )
                        ):
                            continue
                        if name in _CTRL_TARGET_COMMUTE:
                            tp = _CTRL_TARGET_COMMUTE[name]
                            if (not in0 or p0 == "Z") and (
                                not in1 or (tp is not None and p1 == tp)
                            ):
                                continue
                    pure_pauli.pop(q0, None)
                    pure_pauli.pop(q1, None)
                active.add(q0)
                active.add(q1)
                kept_rev.append((idx, op))
                continue

            touched = [q for q in qubits if q in active]
            if not touched:
                continue
            if pure_pauli and all(q in pure_pauli for q in touched):
                if name in _Z_COMMUTING_GATES and all(pure_pauli[q] == "Z" for q in touched):
                    continue
                if name in _X_COMMUTING_GATES and all(pure_pauli[q] == "X" for q in touched):
                    continue
                if name in _Y_COMMUTING_GATES and all(pure_pauli[q] == "Y" for q in touched):
                    continue
                if name in _CTRL_TARGET_COMMUTE:
                    target_p = _CTRL_TARGET_COMMUTE[name]
                    ctrl_qs = qubits[:-1]
                    tgt_q = qubits[-1]
                    if all((c not in active or pure_pauli.get(c) == "Z") for c in ctrl_qs) and (
                        tgt_q not in active
                        or (target_p is not None and pure_pauli.get(tgt_q) == target_p)
                    ):
                        continue
            kept_rev.append((idx, op))
            for q in qubits:
                active.add(q)
                pure_pauli.pop(q, None)

        kept_rev.reverse()
        return kept_rev, tuple(sorted(active))

    def _expectation_pauli_term(
        self,
        ops_list: Sequence,
        sites: tuple[tuple[int, str], ...],
        coeff: float,
        resolved: Mapping[str, object],
        num_qubits: int,
        *,
        op_pvals: Sequence[list[float]] | None = None,
        gate_cache: list[np.ndarray | None] | None = None,
    ) -> tuple[float, TensorNetworkReport]:
        t0 = time.perf_counter()
        if not sites:
            plan = ContractionPlan(0, (), 0, 1, 0, 1)
            report = TensorNetworkReport(num_qubits, 0, 0, 0, plan, float(coeff), 0.0)
            return float(coeff), report

        site_map = dict(sites)
        kept_indexed, active_qubits = self._lightcone_indexed(
            ops_list, set(site_map.keys()), site_map
        )

        if not kept_indexed:
            val = 0.0 if any(p != "Z" for p in site_map.values()) else float(coeff)
            plan = ContractionPlan(0, (), 0, 1, 0, 1)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            report = TensorNetworkReport(
                num_qubits, 0, 0, len(active_qubits), plan, val, elapsed_ms
            )
            return val, report

        dtype = self.dtype
        ops = self._tensor_ops
        init_vec: dict[int, np.ndarray | None] = {q: self._ket0 for q in active_qubits}
        pending_diag: dict[int, tuple[complex, complex] | None] = {q: None for q in active_qubits}
        pending_mat: dict[int, np.ndarray | None] = {q: None for q in active_qubits}
        fwd_wire: dict[int, str | None] = {q: None for q in active_qubits}
        last_tid: dict[int, int] = {}
        last_pair_qubits: dict[int, tuple[int, int]] = {}

        fwd_tensors: list[np.ndarray] = []
        fwd_edges: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        for op_idx, op in kept_indexed:
            name = op.name
            if op_pvals is not None:
                pvals = op_pvals[op_idx]
            else:
                pvals = [float(p.evaluate(resolved)) for p in op.params] if op.params else []
            if _is_identity_op(name, pvals):
                continue

            qubits = op.qubits
            k = len(qubits)
            if k == 1:
                q = qubits[0]
                iv = init_vec[q]
                if iv is not None:
                    if name in _DIAG_1Q_GATES:
                        d0, d1 = _diag_1q_values(name, pvals[0] if pvals else None)
                        init_vec[q] = np.array([iv[0] * d0, iv[1] * d1], dtype=dtype)
                    else:
                        u = gate_cache[op_idx] if gate_cache is not None else None
                        if u is None:
                            u = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
                            if gate_cache is not None:
                                gate_cache[op_idx] = u
                        init_vec[q] = u @ iv
                else:
                    if name in _DIAG_1Q_GATES:
                        d0, d1 = _diag_1q_values(name, pvals[0] if pvals else None)
                        pm = pending_mat[q]
                        if pm is not None:
                            m = pm.copy()
                            m[0, :] *= d0
                            m[1, :] *= d1
                            pending_mat[q] = m
                        else:
                            pd = pending_diag[q]
                            if pd is not None:
                                pending_diag[q] = (d0 * pd[0], d1 * pd[1])
                            else:
                                pending_diag[q] = (d0, d1)
                    else:
                        u = gate_cache[op_idx] if gate_cache is not None else None
                        if u is None:
                            u = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
                            if gate_cache is not None:
                                gate_cache[op_idx] = u
                        pm = pending_mat[q]
                        if pm is not None:
                            pending_mat[q] = u @ pm
                        else:
                            pd = pending_diag[q]
                            if pd is not None:
                                m = np.empty((2, 2), dtype=dtype)
                                m[:, 0] = u[:, 0] * pd[0]
                                m[:, 1] = u[:, 1] * pd[1]
                                pending_mat[q] = m
                                pending_diag[q] = None
                            else:
                                pending_mat[q] = u
                continue

            mat = gate_cache[op_idx] if gate_cache is not None else None
            if mat is None:
                mat = _gate_matrix(name, pvals, ops, op.matrix).astype(dtype, copy=False)
                if gate_cache is not None:
                    gate_cache[op_idx] = mat
            p_diags = [pending_diag[q] for q in qubits]
            p_mats = [pending_mat[q] for q in qubits]
            for q in qubits:
                pending_diag[q] = None
                pending_mat[q] = None

            if k == 2:
                q0, q1 = qubits
                tid0 = last_tid.get(q0, -1)
                if tid0 >= 0 and tid0 == last_tid.get(q1, -2) and tid0 in last_pair_qubits:
                    prev_pair = last_pair_qubits[tid0]
                    absorbed_mat = _absorb_1q_into_gate_inputs(
                        mat, 2, p_diags, p_mats, dtype
                    ).reshape(4, 4)
                    if prev_pair != (q0, q1):
                        absorbed_mat = _swap_4x4_qubits(absorbed_mat)
                    prev_t = fwd_tensors[tid0]
                    rem_shape = prev_t.shape[2:]
                    fwd_tensors[tid0] = (absorbed_mat @ prev_t.reshape(4, -1)).reshape(
                        (2, 2, *rem_shape)
                    )
                    continue

            tensor = _absorb_1q_into_gate_inputs(mat, k, p_diags, p_mats, dtype)
            out_edges = [new_edge() for _ in range(k)]
            in_edges: list[str] = []
            contract_in: list[tuple[int, np.ndarray]] = []
            for j, q in enumerate(qubits):
                iv = init_vec[q]
                if iv is not None:
                    contract_in.append((k + j, iv))
                    init_vec[q] = None
                else:
                    we = fwd_wire[q]
                    assert we is not None
                    in_edges.append(we)

            for ax, vec in reversed(contract_in):
                tensor = _absorb_vec_into_axis(tensor, ax, vec)

            tid = len(fwd_tensors)
            fwd_tensors.append(tensor)
            fwd_edges.append(tuple(out_edges) + tuple(in_edges))
            for q, oe in zip(qubits, out_edges, strict=False):
                fwd_wire[q] = oe
                last_tid[q] = tid
            if k == 2:
                last_pair_qubits[tid] = (qubits[0], qubits[1])

        seam_edges: set[str] = set()
        for q in active_qubits:
            we = fwd_wire[q]
            if we is not None:
                seam_edges.add(we)

        bwd_edge_map: dict[str, str] = {}
        bwd_tensors: list[np.ndarray] = []
        bwd_edges: list[tuple[str, ...]] = []
        for t, edges in zip(fwd_tensors, fwd_edges, strict=False):
            bwd_tensors.append(t.conj())
            be_list: list[str] = []
            for e in edges:
                if e in seam_edges:
                    be_list.append(e)
                else:
                    mapped = bwd_edge_map.get(e)
                    if mapped is None:
                        mapped = new_edge()
                        bwd_edge_map[e] = mapped
                    be_list.append(mapped)
            bwd_edges.append(tuple(be_list))

        scalar_factor = 1.0 + 0.0j
        for q in active_qubits:
            pauli_ch = site_map.get(q)
            iv = init_vec[q]
            if iv is not None:
                if pauli_ch is not None:
                    pmat = self._pauli_mats[pauli_ch]
                    scalar_factor *= complex(np.vdot(iv, pmat @ iv))
                continue

            if pauli_ch is None:
                continue

            pmat = self._pauli_mats[pauli_ch]
            pm = pending_mat[q]
            pd = pending_diag[q]
            if pm is not None:
                seam_m = pm.conj().T @ pmat @ pm
            elif pd is not None:
                d0, d1 = pd
                if pauli_ch == "Z":
                    seam_m = pmat
                else:
                    seam_m = np.empty((2, 2), dtype=dtype)
                    seam_m[0, 0] = 0.0
                    seam_m[1, 1] = 0.0
                    seam_m[0, 1] = d0.conjugate() * pmat[0, 1] * d1
                    seam_m[1, 0] = d1.conjugate() * pmat[1, 0] * d0
            else:
                seam_m = pmat

            tid = last_tid[q]
            we = fwd_wire[q]
            assert we is not None
            ax = fwd_edges[tid].index(we)
            fwd_tensors[tid] = _absorb_mat_left_on_axis(fwd_tensors[tid], ax, seam_m)

        tensors = fwd_tensors + bwd_tensors
        edges_list = fwd_edges + bwd_edges

        if len(tensors) > 1:
            tensors, edges_list, size_dict = self._absorb_rank1_boundaries(
                tensors, edges_list, size_dict
            )

        raw_val, plan, _ = self._contract_network(tensors, edges_list, size_dict)
        val = float(np.real(complex(raw_val.item()) * scalar_factor) * coeff)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        report = TensorNetworkReport(
            num_qubits=num_qubits,
            num_gates=len(kept_indexed),
            num_tensors=plan.num_tensors,
            lightcone_qubits=len(active_qubits),
            plan=plan,
            value=val,
            elapsed_ms=elapsed_ms,
        )
        return val, report

    def _prepare_expectation_context(
        self,
        circuit: Circuit,
        bindings: Mapping[str, object] | None,
    ) -> tuple[list, Mapping[str, object], list[list[float]], list[np.ndarray | None]]:
        _require_unitary_circuit(circuit)
        resolved = _normalize_scalar_bindings(circuit, bindings)
        gp_val = float(circuit.global_phase.evaluate(resolved))
        if not math.isfinite(gp_val):
            raise ValidationError("Circuit global_phase evaluated to a non-finite value.")
        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        expr_cache: dict[int, float] = {}
        op_pvals: list[list[float]] = []
        for op in ops_list:
            if not op.params:
                op_pvals.append([])
            else:
                vals: list[float] = []
                for p in op.params:
                    key = id(p)
                    pval = expr_cache.get(key)
                    if pval is None:
                        pval = float(p.evaluate(resolved))
                        if not math.isfinite(pval):
                            raise ValidationError(
                                "Circuit gate parameter evaluated to a non-finite value."
                            )
                        expr_cache[key] = pval
                    vals.append(pval)
                op_pvals.append(vals)
        gate_cache: list[np.ndarray | None] = [None] * len(ops_list)
        return ops_list, resolved, op_pvals, gate_cache

    def _expectation_with_context(
        self,
        circuit: Circuit,
        observable,
        ops_list: Sequence,
        resolved: Mapping[str, object],
        op_pvals: Sequence[list[float]],
        gate_cache: list[np.ndarray | None],
    ) -> float:
        if isinstance(observable, str):
            observable = PauliString(observable)
        if not isinstance(
            observable, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        ):
            raise ValidationError(
                "observable must be a PauliString, SparsePauliString, Hamiltonian, or "
                "SparseHamiltonian."
            )

        total = 0.0
        last_rep: TensorNetworkReport | None = None
        for term in _pauli_terms(observable):
            if isinstance(term, PauliString) and len(term.paulis) != circuit.num_qubits:
                raise ValidationError(
                    f"PauliString width {len(term.paulis)} does not match circuit "
                    f"qubits {circuit.num_qubits}."
                )
            if isinstance(term, SparsePauliString) and term.num_qubits != circuit.num_qubits:
                raise ValidationError(
                    f"SparsePauliString width {term.num_qubits} does not match circuit "
                    f"qubits {circuit.num_qubits}."
                )
            sites = _pauli_sites(term)
            val, rep = self._expectation_pauli_term(
                ops_list,
                sites,
                float(term.coefficient),
                resolved,
                circuit.num_qubits,
                op_pvals=op_pvals,
                gate_cache=gate_cache,
            )
            total += val
            last_rep = rep
        self.last_report = last_rep
        return float(total)

    def expectation(
        self,
        circuit: Circuit,
        observable,
        bindings: Mapping[str, object] | None = None,
    ) -> float:
        """Compute exact expectation value <0|U^H O U|0> using causal lightcone + TN contraction."""
        ops_list, resolved, op_pvals, gate_cache = self._prepare_expectation_context(
            circuit, bindings
        )
        return self._expectation_with_context(
            circuit, observable, ops_list, resolved, op_pvals, gate_cache
        )

    def expectations(
        self,
        circuit: Circuit,
        observables: Sequence,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Compute expectation values for a sequence of observables."""
        if not observables:
            return np.array([], dtype=np.float64)
        ops_list, resolved, op_pvals, gate_cache = self._prepare_expectation_context(
            circuit, bindings
        )
        return np.array(
            [
                self._expectation_with_context(
                    circuit, ob, ops_list, resolved, op_pvals, gate_cache
                )
                for ob in observables
            ],
            dtype=np.float64,
        )
