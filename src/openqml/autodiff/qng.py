"""Quantum Natural Gradient Optimizer (Fubini-Study metric + damped Cholesky + Armijo line search).

Supports exact Fubini-Study metric via single-pass midpoint-split parameter Jacobian and
BLAS DSYRK/DGEMM Gram contraction, early-retirement block-diagonal and diagonal QFI/metric
evaluation, and O(P) 2-SPSA diagonal QFI approximation, paired with exact `adjoint_vjp`
gradients and adaptive Levenberg-Marquardt damping for monotone variational convergence.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..errors import ValidationError

try:
    from scipy.linalg import blas as _scipy_blas
    from scipy.linalg import cho_factor as _cho_factor
    from scipy.linalg import cho_solve as _cho_solve
except ImportError:  # pragma: no cover
    _scipy_blas = None
    _cho_factor = None
    _cho_solve = None

MetricMode = Literal["exact", "block_diagonal", "spsa_diagonal"]
FubiniStudyMode = Literal["exact", "full", "block_diagonal", "diagonal"]


@dataclass(frozen=True)
class QNGResult:
    params: np.ndarray
    loss: float
    converged: bool
    termination_reason: str
    n_steps: int
    n_loss_evals: int
    n_metric_evals: int
    loss_history: tuple[float, ...]
    grad_norm_history: tuple[float, ...]
    cond_number_history: tuple[float, ...]
    damping_history: tuple[float, ...]
    step_size_history: tuple[float, ...]
    wall_time_s: float
    step_times_s: tuple[float, ...] = field(default_factory=tuple)


def _is_bool(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _to_float64_1d(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        t = x.detach().cpu()
        if hasattr(t, "double"):
            t = t.double()
        x = t.numpy()
    raw = np.asarray(x)
    if raw.dtype == np.bool_ or np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValidationError(
            f"Parameters must contain real numeric values; got dtype {raw.dtype}."
        )
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValidationError("Parameters must contain only finite values.")
    return arr.copy()


def _materialize_blocks(
    blocks: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...] | None:
    if blocks is None:
        return None
    if isinstance(blocks, (str, bytes)):
        raise ValidationError(
            "blocks must be non-empty and contain non-empty integer index blocks."
        )
    try:
        raw_blocks = tuple(blocks)
    except TypeError as exc:
        raise ValidationError(
            "blocks must be non-empty and contain non-empty integer index blocks."
        ) from exc
    parsed_blocks: list[tuple[int, ...]] = []
    for b in raw_blocks:
        if isinstance(b, (str, bytes)):
            raise ValidationError(
                "blocks must be non-empty and contain non-empty integer index blocks."
            )
        try:
            block_items = tuple(b)
        except TypeError as exc:
            raise ValidationError(
                "blocks must be non-empty and contain non-empty integer index blocks."
            ) from exc
        if not block_items or any(
            _is_bool(i) or not isinstance(i, (int, np.integer)) for i in block_items
        ):
            raise ValidationError(
                "blocks must be non-empty and contain non-empty integer index blocks."
            )
        parsed_blocks.append(tuple(int(i) for i in block_items))
    if not parsed_blocks:
        raise ValidationError(
            "blocks must be non-empty and contain non-empty integer index blocks."
        )
    return tuple(parsed_blocks)


def _gram_from_jacobian(J: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Compute exact symmetric real Fubini-Study Gram matrix from (P, 2^n) Jacobian J and |psi>.

    Uses the zero-copy float64 real/imag interleaved view so Re(J @ J^H) reduces to a single
    real BLAS DSYRK/DGEMM with half the FLOPs of complex ZGEMM and zero conjugate copies.
    """
    p = J.shape[0]
    if p == 0:
        return np.zeros((0, 0), dtype=np.float64)
    J_c = np.ascontiguousarray(J, dtype=np.complex128)
    psi_c = np.ascontiguousarray(psi, dtype=np.complex128).reshape(-1)
    if p == 1:
        row = J_c[0]
        norm_sq = float(np.vdot(row, row).real)
        ov = complex(np.vdot(psi_c, row))
        val = norm_sq - (ov.real * ov.real + ov.imag * ov.imag)
        return np.array([[val]], dtype=np.float64)

    J_f64 = J_c.view(np.float64)
    if _scipy_blas is not None and p >= 4:
        m_upper = _scipy_blas.dsyrk(1.0, J_f64.T, trans=1, lower=0)
        m_full = np.triu(m_upper) + np.triu(m_upper, 1).T
    else:
        m_full = J_f64 @ J_f64.T

    v = J_c @ psi_c.conj()
    g = m_full - (np.outer(v.real, v.real) + np.outer(v.imag, v.imag))
    return 0.5 * (g + g.T)


def _apply_1row_gate(
    psi: np.ndarray,
    mat: np.ndarray,
    qubits: tuple[int, ...],
    width: int,
    out: np.ndarray,
    cpu_kernels: Any,
    apply_numpy: Callable[..., np.ndarray],
) -> np.ndarray:
    """Apply a single gate matrix to a (1, 2^width) complex128 statevector."""
    n_q = len(qubits)
    if cpu_kernels is not None and psi.dtype == np.complex128 and psi.flags.c_contiguous:
        if n_q == 1:
            cpu_kernels.apply(psi, mat, out, 1 << (width - 1 - qubits[0]), 0, True)
            return out
        if n_q == 2:
            cpu_kernels.apply(
                psi,
                mat,
                out,
                1 << (width - 1 - qubits[0]),
                1 << (width - 1 - qubits[1]),
                True,
            )
            return out
    return apply_numpy(psi, mat, qubits, width, out=out)


def _apply_slice_fallback(
    vec: np.ndarray,
    ops: list[Any],
    mats: list[np.ndarray],
    start: int,
    stop: int,
    width: int,
    tmp: np.ndarray,
    cpu_kernels: Any,
    apply_numpy: Callable[..., np.ndarray],
    *,
    reverse: bool = False,
) -> np.ndarray:
    """Apply a slice of gates (or inverse gates when reverse=True) to a (1, 2^n) vector."""
    cur = vec
    buf = tmp
    indices = range(stop - 1, start - 1, -1) if reverse else range(start, stop)
    for idx in indices:
        mat = (
            np.ascontiguousarray(mats[idx].conj().T, dtype=np.complex128) if reverse else mats[idx]
        )
        nxt = _apply_1row_gate(cur, mat, ops[idx].qubits, width, buf, cpu_kernels, apply_numpy)
        if nxt is buf:
            buf = cur
        cur = nxt
    if cur is not vec:
        vec[:] = cur
    return vec


class CompiledFubiniStudyMetric:
    """Compiled exact, block-diagonal, or diagonal Fubini-Study metric evaluator for a Circuit.

    - ``exact`` / ``full``: Single forward statevector sweep with midpoint-split L1-cache-resident
      tape-sliced Jacobian construction and single-call BLAS DSYRK/DGEMM Gram contraction.
    - ``block_diagonal`` / ``diagonal``: Early-retirement forward sweep that computes each block's
      exact Gram matrix at its last parameterized gate and immediately retires its rows.
    """

    def __init__(
        self,
        circuit: Any,
        *,
        parameters: Sequence[str] | None = None,
        mode: FubiniStudyMode = "exact",
        blocks: Sequence[Sequence[int]] | None = None,
    ) -> None:
        from ..ir._structure import split_circuit
        from ..ir.compiler import _check_circuit_limits
        from ..ir.core import _require_circuit
        from ..sim.dense import _numpy_gate_matrix
        from ._common import _names
        from .adjoint import _is_simple_param

        _require_circuit(circuit)
        _check_circuit_limits(circuit)
        if circuit.has_effects:
            raise ValidationError("Quantum geometry requires a unitary pure-state circuit.")
        if mode not in {"exact", "full", "block_diagonal", "diagonal"}:
            raise ValidationError(f"Unsupported metric mode {mode!r}.")

        self.circuit = circuit
        self.parameters: tuple[str, ...] = _names(parameters, circuit.parameters)
        self.mode: FubiniStudyMode = mode
        p_total = len(self.parameters)

        parsed_blocks = _materialize_blocks(blocks)
        if mode == "diagonal":
            parsed_blocks = tuple((i,) for i in range(p_total))
        elif mode == "block_diagonal":
            if parsed_blocks is None:
                parsed_blocks = tuple((i,) for i in range(p_total))
            elif p_total > 0:
                flat = [i for b in parsed_blocks for i in b]
                if len(flat) != p_total or set(flat) != set(range(p_total)):
                    raise ValidationError(f"blocks must partition range({p_total}) exactly once.")
        self.blocks: tuple[tuple[int, ...], ...] | None = parsed_blocks

        check_exprs = []
        gp = circuit.global_phase
        if not _is_simple_param(gp) and (gp.op is not None or gp.terms):
            check_exprs.append(gp)
        seen_exprs: set[int] = set()
        for op in circuit.operations:
            for angle in op.params:
                if not _is_simple_param(angle) and (angle.op is not None or angle.terms):
                    key = id(angle)
                    if key not in seen_exprs:
                        seen_exprs.add(key)
                        check_exprs.append(angle)
        self._check_exprs = tuple(check_exprs)

        positions = {name: i for i, name in enumerate(self.parameters)}
        components = split_circuit(circuit)
        comp_plans: list[dict[str, Any]] = []

        for _, _, child in components:
            global_indices = tuple(sorted(positions[p] for p in child.parameters if p in positions))
            if not global_indices:
                continue
            local_pos = {
                self.parameters[g_idx]: l_idx for l_idx, g_idx in enumerate(global_indices)
            }
            ops = []
            const_mats: list[np.ndarray | None] = []
            angle_derivs_list: list[tuple[tuple[int, tuple[tuple[int, Any], ...]], ...]] = []
            all_tape_arities = True
            for op in child.operations:
                if op.name == "barrier":
                    continue
                ops.append(op)
                if not (1 <= len(op.qubits) <= 4):
                    all_tape_arities = False
                has_free = any(bool(a.parameters) for a in op.params)
                if not has_free:
                    vals = [float(a.constant) for a in op.params]
                    const_mats.append(
                        np.ascontiguousarray(
                            _numpy_gate_matrix(op.name, vals, op.matrix), dtype=np.complex128
                        )
                    )
                else:
                    const_mats.append(None)
                a_derivs = []
                for a_idx, angle in enumerate(op.params):
                    shared = sorted(angle.parameters & local_pos.keys())
                    if shared:
                        a_derivs.append(
                            (a_idx, tuple((local_pos[n], angle.derivative(n)) for n in shared))
                        )
                angle_derivs_list.append(tuple(a_derivs))

            width = int(child.num_qubits)
            dim = 1 << width
            p_comp = len(global_indices)
            m_ops = len(ops)

            # Midpoint balancing parameterized operations for exact mode
            total_param_ops = sum(1 for ad in angle_derivs_list if ad)
            mid = m_ops // 2
            seen = 0
            for idx_op, ad in enumerate(angle_derivs_list):
                if ad:
                    seen += 1
                    if seen * 2 >= total_param_ops:
                        mid = idx_op + 1
                        break

            # Project global blocks onto this component for block_diagonal/diagonal mode
            comp_blocks: list[tuple[tuple[int, ...], tuple[int, ...], int, int]] = []
            if self.blocks is not None and mode in {"block_diagonal", "diagonal"}:
                g_to_l = {g_idx: l_idx for l_idx, g_idx in enumerate(global_indices)}
                # Precompute op indices per local parameter
                param_ops: list[list[int]] = [[] for _ in range(p_comp)]
                for k_op, ad in enumerate(angle_derivs_list):
                    for _, coeffs in ad:
                        for l_p, _ in coeffs:
                            if not param_ops[l_p] or param_ops[l_p][-1] != k_op:
                                param_ops[l_p].append(k_op)
                for blk in self.blocks:
                    local_blk = tuple(g_to_l[g] for g in blk if g in g_to_l)
                    if not local_blk:
                        continue
                    global_blk = tuple(global_indices[l_idx] for l_idx in local_blk)
                    touched_ops = [k for l_idx in local_blk for k in param_ops[l_idx]]
                    if not touched_ops:
                        continue
                    comp_blocks.append((local_blk, global_blk, min(touched_ops), max(touched_ops)))

            comp_plans.append(
                {
                    "width": width,
                    "dim": dim,
                    "p_comp": p_comp,
                    "global_indices": np.asarray(global_indices, dtype=np.intp),
                    "ops": ops,
                    "const_mats": const_mats,
                    "angle_derivs": angle_derivs_list,
                    "all_tape_arities": all_tape_arities,
                    "mid": mid,
                    "comp_blocks": tuple(comp_blocks),
                }
            )
        self._components = tuple(comp_plans)
        self._scratch = threading.local()

    def _get_scratch(
        self,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None], ...]:
        buffers = getattr(self._scratch, "buffers", None)
        if buffers is None:
            need_j = self.mode in {"exact", "full"}
            buffers = tuple(
                (
                    np.empty((1, comp["dim"]), dtype=np.complex128),
                    np.empty((1, comp["dim"]), dtype=np.complex128),
                    np.empty((1, comp["dim"]), dtype=np.complex128),
                    np.empty((1, comp["dim"]), dtype=np.complex128),
                    np.empty((comp["p_comp"], comp["dim"]), dtype=np.complex128)
                    if need_j
                    else None,
                )
                for comp in self._components
            )
            self._scratch.buffers = buffers
        return buffers

    def _normalize_bindings(self, bindings: Any) -> dict[str, float]:
        if isinstance(bindings, dict):
            out: dict[str, float] = {}
            for name in self.circuit.parameters:
                if name not in bindings:
                    raise ValidationError(f"Missing binding for parameter {name!r}.")
                val = float(bindings[name])
                if not math.isfinite(val):
                    raise ValidationError(f"Binding for parameter {name!r} must be finite.")
                out[name] = val
            return out
        arr = _to_float64_1d(bindings)
        if arr.shape[0] != len(self.parameters):
            raise ValidationError(
                f"Parameter vector length {arr.shape[0]} does not match {len(self.parameters)}."
            )
        if set(self.parameters) != set(self.circuit.parameters):
            raise ValidationError(
                "Dict bindings are required when circuit has additional non-differentiated "
                "parameters."
            )
        return {name: float(val) for name, val in zip(self.parameters, arr, strict=True)}

    def metric(self, bindings: Any) -> np.ndarray:
        """Evaluate the real Fubini-Study metric tensor g at the given parameter bindings."""
        from ..sim.dense import _apply_numpy, _cpu_kernels, _numpy_gate_matrix, _pack_cpu_tape
        from .adjoint import _derivative_matrix, _eval_expr

        bmap = self._normalize_bindings(bindings)
        for expr in self._check_exprs:
            val = float(expr.evaluate(bmap))
            if not math.isfinite(val):
                raise ValidationError("Quantum metric angle expressions must be finite.")

        p_total = len(self.parameters)
        result = np.zeros((p_total, p_total), dtype=np.float64)
        if p_total == 0:
            return result

        has_tape_kernel = _cpu_kernels is not None and hasattr(_cpu_kernels, "execute_gate_tape")
        scratch_list = self._get_scratch()

        for comp, (psi, psi_buf, row_buf, tmp_buf, jac_buf) in zip(
            self._components, scratch_list, strict=True
        ):
            width = comp["width"]
            dim = comp["dim"]
            ops = comp["ops"]
            const_mats = comp["const_mats"]
            angle_derivs = comp["angle_derivs"]
            m_ops = len(ops)

            mats: list[np.ndarray] = []
            deriv_entries: list[list[tuple[int, np.ndarray]] | tuple[()]] = []
            for k_op in range(m_ops):
                op = ops[k_op]
                cmat = const_mats[k_op]
                if cmat is not None:
                    mats.append(cmat)
                    deriv_entries.append(())
                    continue
                vals = [float(_eval_expr(expr, bmap)) for expr in op.params]
                if not all(math.isfinite(v) for v in vals):
                    raise ValidationError("Quantum metric gate parameters must be finite.")
                mat = np.ascontiguousarray(
                    _numpy_gate_matrix(op.name, vals, op.matrix), dtype=np.complex128
                )
                mats.append(mat)
                ad = angle_derivs[k_op]
                if ad:
                    d_by_p: dict[int, np.ndarray] = {}
                    for a_idx, coeffs in ad:
                        dmat_a = _derivative_matrix(op.name, vals, a_idx, mat)
                        for l_p, dexpr in coeffs:
                            c = float(_eval_expr(dexpr, bmap))
                            if not math.isfinite(c):
                                raise ValidationError(
                                    "Quantum metric derivatives exceed finite real precision."
                                )
                            if c != 0.0:
                                term = c * dmat_a
                                if l_p in d_by_p:
                                    d_by_p[l_p] = d_by_p[l_p] + term
                                else:
                                    d_by_p[l_p] = term
                    deriv_entries.append(
                        [
                            (l_p, np.ascontiguousarray(dm, dtype=np.complex128))
                            for l_p, dm in d_by_p.items()
                        ]
                        if d_by_p
                        else ()
                    )
                else:
                    deriv_entries.append(())

            use_tape = has_tape_kernel and comp["all_tape_arities"] and dim >= 8
            psi.fill(0.0)
            psi[0, 0] = 1.0

            if self.mode in {"exact", "full"}:
                self._eval_exact_component(
                    comp,
                    ops,
                    mats,
                    deriv_entries,
                    width,
                    m_ops,
                    use_tape,
                    psi,
                    psi_buf,
                    row_buf,
                    tmp_buf,
                    jac_buf,
                    _cpu_kernels,
                    _apply_numpy,
                    _pack_cpu_tape,
                    result,
                )
            else:
                self._eval_block_component(
                    comp,
                    ops,
                    mats,
                    deriv_entries,
                    width,
                    dim,
                    m_ops,
                    use_tape,
                    psi,
                    psi_buf,
                    row_buf,
                    tmp_buf,
                    _cpu_kernels,
                    _apply_numpy,
                    _pack_cpu_tape,
                    result,
                )

        if not np.all(np.isfinite(result)):
            raise ValidationError("Quantum metric products exceed finite real precision.")
        return 0.5 * (result + result.T)

    def _eval_exact_component(
        self,
        comp: dict[str, Any],
        ops: list[Any],
        mats: list[np.ndarray],
        deriv_entries: list[Any],
        width: int,
        m_ops: int,
        use_tape: bool,
        psi: np.ndarray,
        psi_buf: np.ndarray,
        row_buf: np.ndarray,
        tmp_buf: np.ndarray,
        J: np.ndarray,
        cpu_kernels: Any,
        apply_numpy: Callable[..., np.ndarray],
        pack_cpu_tape: Callable[..., Any],
        result: np.ndarray,
    ) -> None:
        mid = comp["mid"]
        J.fill(0.0)

        last_param_op = -1
        for k in range(m_ops - 1, -1, -1):
            if deriv_entries[k]:
                last_param_op = k
                break
        if last_param_op < 0:
            return
        if mid > last_param_op + 1:
            mid = last_param_op + 1

        if use_tape:
            if mid > 0:
                l_ar, l_qb, l_mt, l_of = pack_cpu_tape(
                    [(len(ops[k].qubits), ops[k].qubits, mats[k]) for k in range(mid)]
                )
            right_len = (last_param_op + 1) - mid
            if right_len > 0:
                r_ar, r_qb, r_mt, r_of = pack_cpu_tape(
                    [
                        (
                            len(ops[k].qubits),
                            ops[k].qubits,
                            np.ascontiguousarray(mats[k].conj().T, dtype=np.complex128),
                        )
                        for k in range(last_param_op, mid - 1, -1)
                    ]
                )

        # Left half: forward pass 0 .. mid-1
        for k in range(mid):
            dlist = deriv_entries[k]
            if dlist:
                q_k = ops[k].qubits
                for l_p, dmat in dlist:
                    out = _apply_1row_gate(psi, dmat, q_k, width, row_buf, cpu_kernels, apply_numpy)
                    if k + 1 < mid:
                        if use_tape:
                            cpu_kernels.execute_gate_tape(
                                out, l_ar[k + 1 :], l_qb[k + 1 :], l_mt, l_of[k + 1 :], True
                            )
                        else:
                            _apply_slice_fallback(
                                out, ops, mats, k + 1, mid, width, tmp_buf, cpu_kernels, apply_numpy
                            )
                    J[l_p] += out[0]
            psi_next = _apply_1row_gate(
                psi, mats[k], ops[k].qubits, width, psi_buf, cpu_kernels, apply_numpy
            )
            if psi_next is psi_buf:
                psi_buf = psi
            psi = psi_next

        psi_mid = psi[0].copy()

        # Right half: continue forward pass mid .. last_param_op, evolving each derivative back to
        # mid
        for k in range(mid, last_param_op + 1):
            dlist = deriv_entries[k]
            if dlist:
                q_k = ops[k].qubits
                rev_start = last_param_op - k
                for l_p, dmat in dlist:
                    out = _apply_1row_gate(psi, dmat, q_k, width, row_buf, cpu_kernels, apply_numpy)
                    if use_tape:
                        cpu_kernels.execute_gate_tape(
                            out,
                            r_ar[rev_start:],
                            r_qb[rev_start:],
                            r_mt,
                            r_of[rev_start:],
                            True,
                        )
                    else:
                        _apply_slice_fallback(
                            out,
                            ops,
                            mats,
                            mid,
                            k + 1,
                            width,
                            tmp_buf,
                            cpu_kernels,
                            apply_numpy,
                            reverse=True,
                        )
                    J[l_p] += out[0]
            if k < last_param_op:
                psi_next = _apply_1row_gate(
                    psi, mats[k], ops[k].qubits, width, psi_buf, cpu_kernels, apply_numpy
                )
                if psi_next is psi_buf:
                    psi_buf = psi
                psi = psi_next

        gram = _gram_from_jacobian(J, psi_mid)
        g_idx = comp["global_indices"]
        result[np.ix_(g_idx, g_idx)] += gram

    def _eval_block_component(
        self,
        comp: dict[str, Any],
        ops: list[Any],
        mats: list[np.ndarray],
        deriv_entries: list[Any],
        width: int,
        dim: int,
        m_ops: int,
        use_tape: bool,
        psi: np.ndarray,
        psi_buf: np.ndarray,
        row_buf: np.ndarray,
        tmp_buf: np.ndarray,
        cpu_kernels: Any,
        apply_numpy: Callable[..., np.ndarray],
        pack_cpu_tape: Callable[..., Any],
        result: np.ndarray,
    ) -> None:
        comp_blocks = comp["comp_blocks"]
        if not comp_blocks:
            return

        max_last_k = max(last_k for _, _, _, last_k in comp_blocks)

        # Map each local parameter to (block_id, slot_in_block, last_k_of_block)
        param_to_blk: dict[int, tuple[int, int, int]] = {}
        retire_at: dict[int, list[int]] = {}
        blk_bufs: list[np.ndarray | None] = [None] * len(comp_blocks)
        blk_is_single_op_diag: list[bool] = [False] * len(comp_blocks)

        for b_id, (local_blk, _global_blk, first_k, last_k) in enumerate(comp_blocks):
            is_fast_diag = len(local_blk) == 1 and first_k == last_k
            blk_is_single_op_diag[b_id] = is_fast_diag
            for slot, l_p in enumerate(local_blk):
                param_to_blk[l_p] = (b_id, slot, last_k)
            retire_at.setdefault(last_k, []).append(b_id)

        # Pack forward tape up to max_last_k + 1 only if any block spans > 1 gate
        need_tape = use_tape and any(not is_diag for is_diag in blk_is_single_op_diag)
        if need_tape:
            f_ar, f_qb, f_mt, f_of = pack_cpu_tape(
                [(len(ops[k].qubits), ops[k].qubits, mats[k]) for k in range(max_last_k + 1)]
            )

        for k in range(max_last_k + 1):
            dlist = deriv_entries[k]
            single_diag_vals: list[tuple[int, np.ndarray]] = []
            if dlist:
                q_k = ops[k].qubits
                for l_p, dmat in dlist:
                    info = param_to_blk.get(l_p)
                    if info is None:
                        continue
                    b_id, slot, last_k = info
                    out = _apply_1row_gate(psi, dmat, q_k, width, row_buf, cpu_kernels, apply_numpy)
                    if blk_is_single_op_diag[b_id]:
                        # Retire right after advancing psi through gate k
                        single_diag_vals.append((b_id, out[0].copy()))
                    else:
                        if k + 1 <= last_k:
                            if use_tape:
                                cpu_kernels.execute_gate_tape(
                                    out,
                                    f_ar[k + 1 : last_k + 1],
                                    f_qb[k + 1 : last_k + 1],
                                    f_mt,
                                    f_of[k + 1 : last_k + 1],
                                    True,
                                )
                            else:
                                _apply_slice_fallback(
                                    out,
                                    ops,
                                    mats,
                                    k + 1,
                                    last_k + 1,
                                    width,
                                    tmp_buf,
                                    cpu_kernels,
                                    apply_numpy,
                                )
                        buf_b = blk_bufs[b_id]
                        if buf_b is None:
                            buf_b = np.zeros((len(comp_blocks[b_id][0]), dim), dtype=np.complex128)
                            blk_bufs[b_id] = buf_b
                        buf_b[slot] += out[0]

            # Advance psi through gate k
            psi_next = _apply_1row_gate(
                psi, mats[k], ops[k].qubits, width, psi_buf, cpu_kernels, apply_numpy
            )
            if psi_next is psi_buf:
                psi_buf = psi
            psi = psi_next

            # Finalize single-op diagonal blocks at |psi_k>
            if single_diag_vals:
                psi_vec = psi[0]
                for b_id, dvec in single_diag_vals:
                    g_idx = comp_blocks[b_id][1][0]
                    norm_sq = float(np.vdot(dvec, dvec).real)
                    ov = complex(np.vdot(psi_vec, dvec))
                    result[g_idx, g_idx] += norm_sq - (ov.real * ov.real + ov.imag * ov.imag)

            # Retire multi-op blocks ending at k
            retiring = retire_at.get(k)
            if retiring:
                psi_vec = psi[0]
                for b_id in retiring:
                    if blk_is_single_op_diag[b_id]:
                        continue
                    buf_b = blk_bufs[b_id]
                    if buf_b is None:
                        continue
                    gram_b = _gram_from_jacobian(buf_b, psi_vec)
                    g_blk = np.asarray(comp_blocks[b_id][1], dtype=np.intp)
                    result[np.ix_(g_blk, g_blk)] += gram_b
                    blk_bufs[b_id] = None

    def matrix(self, bindings: Any) -> np.ndarray:
        """Alias for ``metric(bindings)`` matching ``QuantumMetricPlan.matrix``."""
        return self.metric(bindings)

    def qfi(self, bindings: Any) -> np.ndarray:
        """Evaluate the Quantum Fisher Information matrix ``4 * g``."""
        return 4.0 * self.metric(bindings)


def fubini_study_metric(
    circuit: Any,
    bindings: Any,
    *,
    parameters: Sequence[str] | None = None,
    mode: FubiniStudyMode = "exact",
    blocks: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Compute the exact, block-diagonal, or diagonal real Fubini-Study metric tensor."""
    return CompiledFubiniStudyMetric(
        circuit, parameters=parameters, mode=mode, blocks=blocks
    ).metric(bindings)


def quantum_fisher_information(
    circuit: Any,
    bindings: Any,
    *,
    parameters: Sequence[str] | None = None,
    mode: FubiniStudyMode = "exact",
    blocks: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Compute the Quantum Fisher Information matrix ``4 * g``."""
    return 4.0 * fubini_study_metric(
        circuit, bindings, parameters=parameters, mode=mode, blocks=blocks
    )


class QuantumNaturalGradientOptimizer:
    """Damped Quantum Natural Gradient optimizer with Armijo backtracking line search."""

    def __init__(
        self,
        *,
        metric_mode: MetricMode = "exact",
        blocks: Sequence[Sequence[int]] | None = None,
        lr: float = 1.0,
        damping_init: float = 1e-3,
        damping_bounds: tuple[float, float] = (1e-8, 1e4),
        damping_factors: tuple[float, float] = (2.0, 3.0),
        gain_thresholds: tuple[float, float] = (0.25, 0.75),
        armijo_c1: float = 1e-4,
        armijo_tau: float = 0.5,
        max_backtracks: int = 15,
        spsa_samples: int = 4,
        spsa_eps: float = 1e-2,
        spsa_ema: float = 0.85,
        max_step_norm: float | None = 1.0,
        seed: int | None = None,
    ) -> None:
        if metric_mode not in {"exact", "block_diagonal", "spsa_diagonal"}:
            raise ValidationError(f"Unsupported metric_mode {metric_mode!r}.")
        if (
            _is_bool(lr)
            or _is_bool(damping_init)
            or not (math.isfinite(lr) and lr > 0.0)
            or not (math.isfinite(damping_init) and damping_init > 0.0)
        ):
            raise ValidationError("lr and damping_init must be finite and strictly positive.")
        if (
            len(damping_bounds) != 2
            or _is_bool(damping_bounds[0])
            or _is_bool(damping_bounds[1])
            or not math.isfinite(damping_bounds[0])
            or not math.isfinite(damping_bounds[1])
            or damping_bounds[0] <= 0.0
            or damping_bounds[0] > damping_bounds[1]
        ):
            raise ValidationError("Invalid damping_bounds.")
        if (
            len(gain_thresholds) != 2
            or _is_bool(gain_thresholds[0])
            or _is_bool(gain_thresholds[1])
            or not math.isfinite(gain_thresholds[0])
            or not math.isfinite(gain_thresholds[1])
            or gain_thresholds[0] <= 0.0
            or gain_thresholds[0] >= gain_thresholds[1]
        ):
            raise ValidationError("gain_thresholds must be finite (lo, hi) with 0 < lo < hi.")
        if (
            _is_bool(max_backtracks)
            or not isinstance(max_backtracks, (int, np.integer))
            or int(max_backtracks) < 0
        ):
            raise ValidationError("max_backtracks must be a non-negative integer.")
        if (
            _is_bool(armijo_c1)
            or _is_bool(armijo_tau)
            or not (math.isfinite(armijo_c1) and 0.0 < armijo_c1 < 1.0)
            or not (math.isfinite(armijo_tau) and 0.0 < armijo_tau < 1.0)
        ):
            raise ValidationError("armijo_c1 and armijo_tau must be finite and lie in (0, 1).")
        if (
            _is_bool(spsa_samples)
            or not isinstance(spsa_samples, (int, np.integer))
            or int(spsa_samples) < 1
            or _is_bool(spsa_eps)
            or not (math.isfinite(spsa_eps) and spsa_eps > 0.0)
        ):
            raise ValidationError("spsa_samples must be >= 1 and spsa_eps must be finite and > 0.")
        if _is_bool(spsa_ema) or not (math.isfinite(spsa_ema) and 0.0 <= spsa_ema < 1.0):
            raise ValidationError("spsa_ema must be finite and lie in [0, 1).")
        if (
            len(damping_factors) != 2
            or _is_bool(damping_factors[0])
            or _is_bool(damping_factors[1])
            or not (math.isfinite(damping_factors[0]) and damping_factors[0] > 1.0)
            or not (math.isfinite(damping_factors[1]) and damping_factors[1] > 1.0)
        ):
            raise ValidationError("damping_factors must be finite and > 1.0.")
        if max_step_norm is not None and (
            _is_bool(max_step_norm) or not (math.isfinite(max_step_norm) and max_step_norm > 0.0)
        ):
            raise ValidationError("max_step_norm must be finite and strictly positive when set.")
        if seed is not None and (
            _is_bool(seed) or not isinstance(seed, (int, np.integer)) or int(seed) < 0
        ):
            raise ValidationError("seed must be a non-negative integer or None.")
        materialized_blocks = _materialize_blocks(blocks)

        self.metric_mode: MetricMode = metric_mode
        self.blocks = materialized_blocks
        self.lr = float(lr)
        self._damping_init = float(np.clip(damping_init, damping_bounds[0], damping_bounds[1]))
        self.damping = self._damping_init
        self.damping_bounds = (float(damping_bounds[0]), float(damping_bounds[1]))
        self.damping_factors = (float(damping_factors[0]), float(damping_factors[1]))
        self.gain_thresholds = (float(gain_thresholds[0]), float(gain_thresholds[1]))
        self.armijo_c1 = float(armijo_c1)
        self.armijo_tau = float(armijo_tau)
        self.max_backtracks = int(max_backtracks)
        self.spsa_samples = int(spsa_samples)
        self.spsa_eps = float(spsa_eps)
        self.spsa_ema = float(spsa_ema)
        self.max_step_norm = None if max_step_norm is None else float(max_step_norm)
        self._rng = np.random.default_rng(seed)
        self._spsa_diag_ema: np.ndarray | None = None

    def reset(self) -> None:
        """Reset adaptive damping and SPSA diagonal EMA state."""
        self.damping = self._damping_init
        self._spsa_diag_ema = None

    def _solve_damped_pd(
        self, g: np.ndarray, grad: np.ndarray, lam: float
    ) -> tuple[np.ndarray, float, float]:
        """Solve (g + lam * I) dx = grad via Cholesky with jitter escalation; return (dx,
        used_lam, cond).
        """
        n = grad.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64), lam, 1.0
        if not np.all(np.isfinite(g)):
            raise ValidationError("Metric matrix must contain only finite values.")

        # Fast O(1) closed-form path for 1x1 blocks (diagonal mode)
        if n == 1:
            g0 = float(g[0, 0])
            used_lam = lam
            for _ in range(8):
                denom = g0 + used_lam
                if denom > 0.0:
                    return np.array([float(grad[0]) / denom], dtype=np.float64), used_lam, 1.0
                used_lam = min(self.damping_bounds[1], max(10.0 * used_lam, 1e-6))
            denom = max(g0, 0.0) + used_lam
            return np.array([float(grad[0]) / denom], dtype=np.float64), used_lam, 1.0

        g_sym = 0.5 * (g + g.T)

        # Fast closed-form path for 2x2 blocks
        if n == 2:
            a = float(g_sym[0, 0])
            b = float(g_sym[0, 1])
            d = float(g_sym[1, 1])
            used_lam = lam
            for _ in range(8):
                a_l = a + used_lam
                d_l = d + used_lam
                det = a_l * d_l - b * b
                if a_l > 0.0 and det > 0.0:
                    g0, g1 = float(grad[0]), float(grad[1])
                    inv_det = 1.0 / det
                    dx = np.array(
                        [(d_l * g0 - b * g1) * inv_det, (-b * g0 + a_l * g1) * inv_det],
                        dtype=np.float64,
                    )
                    half_tr = 0.5 * (a + d)
                    disc = math.hypot(0.5 * (a - d), b)
                    lo = (half_tr - disc) + used_lam
                    hi = (half_tr + disc) + used_lam
                    return dx, used_lam, hi / max(lo, 1e-30)
                used_lam = min(self.damping_bounds[1], max(10.0 * used_lam, 1e-6))

        used_lam = lam
        diag_idx = np.arange(n)
        for _ in range(8):
            reg = g_sym.copy()
            reg[diag_idx, diag_idx] += used_lam
            try:
                if _cho_factor is not None and _cho_solve is not None:
                    c_fac = _cho_factor(reg, lower=True, overwrite_a=True, check_finite=False)
                    dx = _cho_solve(c_fac, grad, check_finite=False)
                else:
                    L = np.linalg.cholesky(reg)
                    dx = np.linalg.solve(L.T, np.linalg.solve(L, grad))
                evals = np.linalg.eigvalsh(g_sym)
                lo = float(evals[0]) + used_lam
                hi = float(evals[-1]) + used_lam
                return np.asarray(dx, dtype=np.float64), used_lam, hi / max(lo, 1e-30)
            except np.linalg.LinAlgError:
                used_lam = min(self.damping_bounds[1], max(10.0 * used_lam, 1e-6))

        # Eigendecomposition PSD fallback (with lstsq guard if eigh fails)
        try:
            evals, evecs = np.linalg.eigh(g_sym)
            evals_pos = np.maximum(evals, 0.0) + used_lam
            dx = (evecs * (1.0 / evals_pos)[None, :]) @ (evecs.T @ grad)
            return dx, used_lam, float(evals_pos[-1] / max(evals_pos[0], 1e-30))
        except np.linalg.LinAlgError:
            reg = g_sym.copy()
            reg[diag_idx, diag_idx] += used_lam
            dx, *_ = np.linalg.lstsq(reg, grad, rcond=None)
            return np.asarray(dx, dtype=np.float64), used_lam, 1.0

    def _estimate_spsa_diagonal(
        self,
        params: np.ndarray,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float],
    ) -> np.ndarray:
        p = params.shape[0]
        c = self.spsa_eps
        acc = np.zeros(p, dtype=np.float64)
        for _ in range(self.spsa_samples):
            d1 = self._rng.choice((-1.0, 1.0), size=p)
            d2 = self._rng.choice((-1.0, 1.0), size=p)
            f_pp = float(overlap_fn(params, params + c * d1 + c * d2))
            f_p0 = float(overlap_fn(params, params + c * d1))
            f_mp = float(overlap_fn(params, params - c * d1 + c * d2))
            f_m0 = float(overlap_fn(params, params - c * d1))
            if not (
                math.isfinite(f_pp)
                and math.isfinite(f_p0)
                and math.isfinite(f_mp)
                and math.isfinite(f_m0)
            ):
                raise ValidationError("overlap_fn must return finite values.")
            delta_f = f_pp - f_p0 - f_mp + f_m0
            acc += (-delta_f / (4.0 * c * c)) * (d1 * d2)
        est = acc / float(self.spsa_samples)
        if self._spsa_diag_ema is None or self._spsa_diag_ema.shape != est.shape:
            self._spsa_diag_ema = est
        else:
            self._spsa_diag_ema = self.spsa_ema * self._spsa_diag_ema + (1.0 - self.spsa_ema) * est
        return np.maximum(self._spsa_diag_ema, 0.0)

    def _validate_metric_matrix(self, g_raw: Any, p_dim: int) -> np.ndarray:
        arr = np.asarray(g_raw)
        if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
            raise ValidationError(
                f"metric_fn must return real numeric values; got dtype {arr.dtype}."
            )
        g_full = np.asarray(arr, dtype=np.float64)
        if g_full.shape != (p_dim, p_dim):
            raise ValidationError(
                f"metric_fn must return shape ({p_dim}, {p_dim}), got {g_full.shape}."
            )
        if not np.all(np.isfinite(g_full)):
            raise ValidationError("metric_fn must return only finite values.")
        return g_full

    def _compute_direction(
        self,
        params: np.ndarray,
        grad: np.ndarray,
        metric_fn: Callable[[np.ndarray], np.ndarray] | None,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float] | None,
        lam: float,
        *,
        cached_metric: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, float]:
        """Return (descent_dir p_t, used_lam, cond, p^T g p)."""
        p_dim = params.shape[0]
        if self.metric_mode == "spsa_diagonal":
            if overlap_fn is None:
                raise ValidationError("spsa_diagonal mode requires overlap_fn (or a Circuit).")
            diag_g = self._estimate_spsa_diagonal(params, overlap_fn)
            denom = diag_g + lam
            dx = grad / denom
            p_dir = -dx
            cond = float(np.max(denom) / max(float(np.min(denom)), 1e-30))
            pgp = float(np.sum(diag_g * p_dir * p_dir))
            return p_dir, lam, cond, pgp

        if cached_metric is not None:
            g_full = cached_metric
        else:
            if metric_fn is None:
                raise ValidationError(f"{self.metric_mode} mode requires metric_fn (or a Circuit).")
            g_full = self._validate_metric_matrix(metric_fn(params), p_dim)

        if self.metric_mode == "block_diagonal":
            blocks = self.blocks or tuple((i,) for i in range(p_dim))
            flat = [i for b in blocks for i in b]
            if len(flat) != p_dim or set(flat) != set(range(p_dim)):
                raise ValidationError(f"blocks must partition range({p_dim}) exactly once.")
            dx = np.zeros(p_dim, dtype=np.float64)
            cond_max = 1.0
            used_lam = lam
            pgp = 0.0
            for blk in blocks:
                if len(blk) == 1:
                    i = blk[0]
                    sub_dx, sub_lam, sub_cond = self._solve_damped_pd(
                        g_full[i : i + 1, i : i + 1], grad[i : i + 1], lam
                    )
                    dx[i] = sub_dx[0]
                    used_lam = max(used_lam, sub_lam)
                    cond_max = max(cond_max, sub_cond)
                    pgp += float(sub_dx[0] * g_full[i, i] * sub_dx[0])
                else:
                    idx = np.asarray(blk, dtype=np.intp)
                    sub_g = g_full[np.ix_(idx, idx)]
                    sub_dx, sub_lam, sub_cond = self._solve_damped_pd(sub_g, grad[idx], lam)
                    dx[idx] = sub_dx
                    used_lam = max(used_lam, sub_lam)
                    cond_max = max(cond_max, sub_cond)
                    pgp += float(sub_dx @ (0.5 * (sub_g + sub_g.T)) @ sub_dx)
            return -dx, used_lam, cond_max, pgp

        # Exact full metric
        dx, used_lam, cond = self._solve_damped_pd(g_full, grad, lam)
        p_dir = -dx
        pgp = float(p_dir @ (0.5 * (g_full + g_full.T)) @ p_dir)
        return p_dir, used_lam, cond, pgp

    def step(
        self,
        params: np.ndarray,
        loss_fn: Callable[[np.ndarray], float],
        grad_fn: Callable[[np.ndarray], np.ndarray],
        metric_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    ) -> tuple[np.ndarray, float, dict[str, float]]:
        """Execute a single damped QNG step with Armijo backtracking line search."""
        theta = _to_float64_1d(params)
        loss_0 = float(loss_fn(theta))
        if not math.isfinite(loss_0):
            raise ValidationError("loss_fn must return a finite value.")
        grad = _to_float64_1d(grad_fn(theta))
        if grad.shape != theta.shape:
            raise ValidationError(f"grad_fn returned shape {grad.shape}; expected {theta.shape}.")
        grad_norm = float(np.linalg.norm(grad))
        loss_evals = 1
        metric_evals = 0

        if grad_norm == 0.0:
            return (
                theta,
                loss_0,
                {
                    "grad_norm": 0.0,
                    "cond": 1.0,
                    "damping": self.damping,
                    "step_size": 0.0,
                    "loss_evals": float(loss_evals),
                    "metric_evals": 0.0,
                    "accepted": 1.0,
                },
            )

        cached_metric: np.ndarray | None = None
        if self.metric_mode != "spsa_diagonal":
            if metric_fn is None:
                raise ValidationError(f"{self.metric_mode} mode requires metric_fn (or a Circuit).")
            cached_metric = self._validate_metric_matrix(metric_fn(theta), theta.shape[0])
            metric_evals = 1

        for _attempt in range(2):
            if self.metric_mode == "spsa_diagonal":
                metric_evals += 1
            p_dir, used_lam, cond, pgp = self._compute_direction(
                theta,
                grad,
                metric_fn,
                overlap_fn,
                self.damping,
                cached_metric=cached_metric,
            )
            dir_deriv = float(np.dot(grad, p_dir))
            if not (math.isfinite(dir_deriv) and np.all(np.isfinite(p_dir))) or dir_deriv >= 0.0:
                p_dir = -grad
                dir_deriv = -grad_norm * grad_norm
                pgp = 0.0
            if self.max_step_norm is not None:
                p_norm = float(np.linalg.norm(p_dir))
                if p_norm > self.max_step_norm:
                    scale = self.max_step_norm / p_norm
                    p_dir = p_dir * scale
                    dir_deriv *= scale
                    pgp *= scale * scale

            eta = self.lr
            accepted = False
            next_theta = theta
            next_loss = loss_0
            backtracks = 0
            for m in range(self.max_backtracks + 1):
                cand = theta + eta * p_dir
                cand_loss = float(loss_fn(cand))
                loss_evals += 1
                if (
                    math.isfinite(cand_loss)
                    and cand_loss <= loss_0 + self.armijo_c1 * eta * dir_deriv
                ):
                    accepted = True
                    next_theta = cand
                    next_loss = cand_loss
                    backtracks = m
                    break
                eta *= self.armijo_tau

            if accepted:
                pred_red = max(-eta * dir_deriv - 0.5 * eta * eta * pgp, 1e-12)
                rho = (loss_0 - next_loss) / pred_red
                g_down, g_up = self.damping_factors
                r_lo, r_hi = self.gain_thresholds
                if rho > r_hi and backtracks == 0:
                    self.damping = max(self.damping_bounds[0], used_lam / g_down)
                elif rho < r_lo or backtracks > 2:
                    self.damping = min(self.damping_bounds[1], used_lam * g_up)
                else:
                    self.damping = used_lam
                return (
                    next_theta,
                    next_loss,
                    {
                        "grad_norm": grad_norm,
                        "cond": cond,
                        "damping": used_lam,
                        "step_size": eta,
                        "loss_evals": float(loss_evals),
                        "metric_evals": float(metric_evals),
                        "accepted": 1.0,
                    },
                )
            # Escalate damping and retry once
            self.damping = min(self.damping_bounds[1], used_lam * (self.damping_factors[1] ** 2))

        return (
            theta,
            loss_0,
            {
                "grad_norm": grad_norm,
                "cond": cond,
                "damping": self.damping,
                "step_size": 0.0,
                "loss_evals": float(loss_evals),
                "metric_evals": float(metric_evals),
                "accepted": 0.0,
            },
        )

    def minimize(
        self,
        circuit_or_loss: Any,
        init_params: np.ndarray,
        *,
        observable: Any | None = None,
        parameters: Sequence[str] | None = None,
        grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        metric_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        overlap_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        max_steps: int = 100,
        grad_tol: float = 1e-6,
        loss_tol: float = 1e-9,
        callback: Callable[[int, np.ndarray, float, dict[str, float]], None] | None = None,
    ) -> QNGResult:
        """Run full QNG optimization loop on a Circuit+Observable or callable loss."""
        from ..ir.core import Circuit

        if (
            _is_bool(max_steps)
            or not isinstance(max_steps, (int, np.integer))
            or int(max_steps) < 0
        ):
            raise ValidationError("max_steps must be a non-negative integer.")
        max_steps = int(max_steps)
        if (
            _is_bool(grad_tol)
            or _is_bool(loss_tol)
            or not isinstance(grad_tol, (int, float, np.integer, np.floating))
            or not isinstance(loss_tol, (int, float, np.integer, np.floating))
            or not (math.isfinite(grad_tol) and grad_tol >= 0.0)
            or not (math.isfinite(loss_tol) and loss_tol >= 0.0)
        ):
            raise ValidationError("grad_tol and loss_tol must be finite and non-negative.")
        grad_tol = float(grad_tol)
        loss_tol = float(loss_tol)
        theta = _to_float64_1d(init_params)

        if isinstance(circuit_or_loss, Circuit):
            if observable is None:
                raise ValidationError("observable is required when minimizing a Circuit.")
            circ = circuit_or_loss
            param_names = tuple(parameters) if parameters is not None else tuple(circ.parameters)
            if len(param_names) != theta.shape[0]:
                raise ValidationError(
                    f"init_params length {theta.shape[0]} does not match circuit "
                    f"parameters {len(param_names)}."
                )

            from ..sim.dense import expectation, statevector
            from .adjoint import adjoint_vjp

            def _bind(v: np.ndarray) -> dict[str, float]:
                return {name: float(val) for name, val in zip(param_names, v, strict=False)}

            def loss_fn(v: np.ndarray) -> float:
                return float(np.real(expectation(circ, observable, _bind(v))))

            def _default_grad(v: np.ndarray) -> np.ndarray:
                g = adjoint_vjp(
                    circ,
                    (observable,),
                    _bind(v),
                    np.ones((1, 1), dtype=np.float64),
                    parameters=param_names,
                )
                return np.asarray(g, dtype=np.float64).reshape(-1)

            compiled_metric = (
                CompiledFubiniStudyMetric(
                    circ,
                    parameters=param_names,
                    mode=self.metric_mode,
                    blocks=self.blocks if self.metric_mode == "block_diagonal" else None,
                )
                if (metric_fn is None and self.metric_mode != "spsa_diagonal")
                else None
            )

            def _default_metric(v: np.ndarray) -> np.ndarray:
                assert compiled_metric is not None
                return compiled_metric.metric(_bind(v))

            _overlap_cache: list[Any] = [None, None]

            def _default_overlap(v1: np.ndarray, v2: np.ndarray) -> float:
                k1 = np.asarray(v1, dtype=np.float64).tobytes()
                if _overlap_cache[0] == k1:
                    s1 = _overlap_cache[1]
                else:
                    s1 = statevector(circ, _bind(v1))
                    _overlap_cache[0] = k1
                    _overlap_cache[1] = s1
                s2 = statevector(circ, _bind(v2))
                ov = np.vdot(s1, s2)
                return float(ov.real * ov.real + ov.imag * ov.imag)

            grad_fn = grad_fn or _default_grad
            metric_fn = metric_fn or _default_metric
            overlap_fn = overlap_fn or _default_overlap
        else:
            loss_fn = circuit_or_loss
            if grad_fn is None:
                raise ValidationError("grad_fn is required when minimizing a custom callable.")

        t_start = time.perf_counter()
        cur_loss = float(loss_fn(theta))
        if not math.isfinite(cur_loss):
            raise ValidationError("loss_fn must return a finite value.")
        loss_hist = [cur_loss]
        grad_hist: list[float] = []
        cond_hist: list[float] = []
        damp_hist: list[float] = []
        step_hist: list[float] = []
        step_times: list[float] = []
        total_loss_evals = 1
        total_metric_evals = 0
        reason = "max_steps"
        converged = False

        for k in range(max_steps):
            ts = time.perf_counter()
            next_theta, next_loss, info = self.step(
                theta, loss_fn, grad_fn, metric_fn=metric_fn, overlap_fn=overlap_fn
            )
            step_times.append(time.perf_counter() - ts)
            total_loss_evals += int(info["loss_evals"])
            total_metric_evals += int(info["metric_evals"])
            grad_hist.append(float(info["grad_norm"]))
            cond_hist.append(float(info["cond"]))
            damp_hist.append(float(info["damping"]))
            step_hist.append(float(info["step_size"]))

            if callback is not None:
                callback(k, next_theta, next_loss, info)

            if info["grad_norm"] <= grad_tol:
                theta, cur_loss = next_theta, next_loss
                loss_hist.append(cur_loss)
                converged = True
                reason = "grad_tol"
                break
            if info["accepted"] < 0.5:
                reason = "line_search_failed"
                break

            d_loss = abs(cur_loss - next_loss)
            theta, cur_loss = next_theta, next_loss
            loss_hist.append(cur_loss)
            if d_loss <= loss_tol:
                converged = True
                reason = "loss_tol"
                break

        return QNGResult(
            params=theta,
            loss=cur_loss,
            converged=converged,
            termination_reason=reason,
            n_steps=len(grad_hist),
            n_loss_evals=total_loss_evals,
            n_metric_evals=total_metric_evals,
            loss_history=tuple(loss_hist),
            grad_norm_history=tuple(grad_hist),
            cond_number_history=tuple(cond_hist),
            damping_history=tuple(damp_hist),
            step_size_history=tuple(step_hist),
            wall_time_s=time.perf_counter() - t_start,
            step_times_s=tuple(step_times),
        )


__all__ = [
    "CompiledFubiniStudyMetric",
    "FubiniStudyMode",
    "MetricMode",
    "QNGResult",
    "QuantumNaturalGradientOptimizer",
    "fubini_study_metric",
    "quantum_fisher_information",
]
