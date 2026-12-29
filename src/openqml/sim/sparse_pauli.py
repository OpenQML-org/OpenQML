"""Noise-aware sparse Heisenberg propagation, bit-packed symplectic Pauli algebra,
observable grouping, and matrix-free Pauli statevector operations.

Rudolph et al., arXiv:2505.21606, Theory Box 3 (2026 revision): sum discarded
Pauli coefficient L1 norms. CPTP adjoints contract Hermitian operator norm, so
the bound holds for any input state; evaluation here uses the all-zero state.
No random-circuit/average-case assumptions establish these reported bounds.
Roundoff and approximate validation of supplied matrix payloads are excluded.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product
from typing import Any

import numpy as np

from .._math import _popcount_uint
from ..autodiff._common import _binding_columns
from ..compute.kernel import get_compute_kernel, memory_budget
from ..errors import ResourceError, ValidationError
from ..ir._structure import compact_pair
from ..ir.compiler import _check_circuit_limits
from ..ir.core import CHANNEL_GATES, integer
from ..ir.observables import Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString
from ..ir.parameters import real
from .dense import _I, _X, _Y, _Z, _gate_matrix, _TensorOps
from .pauli import _CLIFFORD, _ROTATIONS, _clifford, _clifford_table, _masks, _rotation_sign

_U64_ZERO = np.uint64(0)
_U64_ONE = np.uint64(1)
_U64_TWO = np.uint64(2)
_U64_THREE = np.uint64(3)
_U64_LOW32 = np.uint64(0xFFFFFFFF)
_PHASE_POWERS = np.array([1.0 + 0.0j, 0.0 + 1.0j, -1.0 + 0.0j, 0.0 - 1.0j], dtype=np.complex128)
_CONJ_PHASE_POWERS = np.array(
    [1.0 + 0.0j, 0.0 - 1.0j, -1.0 + 0.0j, 0.0 + 1.0j], dtype=np.complex128
)
_BITREV8 = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint64)


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Vectorized population count for uint64 arrays returning uint16 counts."""
    return _popcount_uint(arr).astype(np.uint16, copy=False)


def _bit_reverse_u64(arr: np.ndarray, num_qubits: int) -> np.ndarray:
    """Reverse the low ``num_qubits`` bits of each uint64 element."""
    if num_qubits <= 1:
        return arr
    x = np.asarray(arr, dtype=np.uint64)
    if num_qubits <= 8:
        return _BITREV8[x] >> np.uint64(8 - num_qubits)
    if num_qubits <= 16:
        rev = (_BITREV8[x & np.uint64(0xFF)] << np.uint64(8)) | _BITREV8[
            (x >> np.uint64(8)) & np.uint64(0xFF)
        ]
        return rev >> np.uint64(16 - num_qubits)
    if num_qubits <= 32:
        rev = (
            (_BITREV8[x & np.uint64(0xFF)] << np.uint64(24))
            | (_BITREV8[(x >> np.uint64(8)) & np.uint64(0xFF)] << np.uint64(16))
            | (_BITREV8[(x >> np.uint64(16)) & np.uint64(0xFF)] << np.uint64(8))
            | _BITREV8[(x >> np.uint64(24)) & np.uint64(0xFF)]
        )
        return rev >> np.uint64(32 - num_qubits)
    rev = np.zeros_like(x)
    for byte_idx in range(8):
        shift_in = np.uint64(8 * byte_idx)
        shift_out = np.uint64(56 - 8 * byte_idx)
        rev |= _BITREV8[(x >> shift_in) & np.uint64(0xFF)] << shift_out
    return rev >> np.uint64(64 - num_qubits)


@lru_cache(maxsize=len(_CLIFFORD))
def _clifford_vec_table(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Cached vectorized lookup arrays for Clifford Pauli conjugation."""
    table = _clifford_table(name)
    idx_arr = np.array([mapped for mapped, _ in table], dtype=np.uint64)
    sign_arr = np.array([float(sign) for _, sign in table], dtype=np.float64)
    return idx_arr, sign_arr


def _merge_pauli_arrays(
    xs: np.ndarray,
    zs: np.ndarray,
    cs: np.ndarray,
    num_qubits: int,
    *,
    tol: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate identical (x, z) symplectic keys by summing coefficients."""
    n = len(xs)
    if n == 0:
        return xs, zs, cs
    if n == 1:
        if (abs(cs[0]) <= tol) if tol > 0.0 else (cs[0] == 0):
            return xs[:0], zs[:0], cs[:0]
        return xs, zs, cs

    if num_qubits > 64 or xs.dtype == object or zs.dtype == object:
        acc: dict[tuple[int, int], complex] = {}
        for x_v, z_v, c_v in zip(xs.tolist(), zs.tolist(), cs.tolist(), strict=False):
            key = (int(x_v), int(z_v))
            acc[key] = acc.get(key, 0.0j) + complex(c_v)
        items = [
            (k[0], k[1], c) for k, c in acc.items() if (abs(c) > tol if tol > 0.0 else c != 0.0j)
        ]
        m = len(items)
        out_dtype = np.uint64 if num_qubits <= 64 else object
        mxs = np.empty(m, dtype=out_dtype)
        mzs = np.empty(m, dtype=out_dtype)
        mcs = np.empty(m, dtype=np.complex128)
        for i, (xv, zv, cv) in enumerate(items):
            mxs[i] = xv
            mzs[i] = zv
            mcs[i] = cv
        return mxs, mzs, mcs

    if num_qubits <= 32:
        keys = (xs << np.uint64(32)) | zs
        order = np.argsort(keys, kind="quicksort")
        skeys = keys[order]
        scs = cs[order]
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        is_new[1:] = skeys[1:] != skeys[:-1]
        if bool(is_new.all()):
            mxs, mzs, mcs = xs[order], zs[order], scs
        else:
            starts = np.flatnonzero(is_new)
            mcs = np.add.reduceat(scs, starts)
            ukeys = skeys[starts]
            mxs = ukeys >> np.uint64(32)
            mzs = ukeys & _U64_LOW32
    else:
        order = np.lexsort((zs, xs))
        sxs = xs[order]
        szs = zs[order]
        scs = cs[order]
        is_new = np.empty(n, dtype=bool)
        is_new[0] = True
        is_new[1:] = (sxs[1:] != sxs[:-1]) | (szs[1:] != szs[:-1])
        if bool(is_new.all()):
            mxs, mzs, mcs = sxs, szs, scs
        else:
            starts = np.flatnonzero(is_new)
            mcs = np.add.reduceat(scs, starts)
            mxs = sxs[starts]
            mzs = szs[starts]

    keep = (np.abs(mcs) > tol) if tol > 0.0 else (mcs != 0)
    if not bool(keep.all()):
        mxs = mxs[keep]
        mzs = mzs[keep]
        mcs = mcs[keep]
    return mxs, mzs, mcs


def _terms(observable, width):
    terms = (
        observable.terms
        if isinstance(observable, (Hamiltonian, SparseHamiltonian))
        else (observable,)
    )
    result = []
    for term in terms:
        if isinstance(term, PauliString) and len(term.paulis) == width:
            sites = tuple((q, p) for q, p in enumerate(term.paulis) if p != "I")
            result.append((sites, term.coefficient, len(term.paulis)))
        elif isinstance(term, SparsePauliString) and term.num_qubits == width:
            result.append((term.sites, term.coefficient, len(term.sites)))
        else:
            raise ValidationError("Sparse propagation observable width/type is invalid.")
    return tuple(result)


@dataclass(frozen=True)
class SparsePauliResult:
    values: np.ndarray
    error_bounds: np.ndarray
    peak_terms: tuple[int, ...]
    discarded_terms: tuple[int, ...]
    work: int
    active_qubits: int
    num_qubits: int

    def to_dict(self):
        return {
            "scope": "zero_state_expectations_of_unconditional_CPTP_circuit",
            "values": self.values.tolist(),
            "error_bounds": self.error_bounds.tolist(),
            "bound": "sum_discarded_coefficient_L1; "
            "excludes_floating_point_and_payload_validation_error",
            "peak_terms": list(self.peak_terms),
            "discarded_terms": list(self.discarded_terms),
            "work": self.work,
            "active_qubits": self.active_qubits,
            "num_qubits": self.num_qubits,
            "intentional_approximation": bool(np.any(self.error_bounds)),
            "hardware_execution_checked": False,
        }


@dataclass(frozen=True, eq=False)
class SparsePauliPlan:
    circuit: object
    observables: tuple
    max_error: float = 0.0
    max_terms: int = 4096
    coefficient_cutoff: float = 0.0
    max_memory_mb: float | None = None
    max_work: int = 2_000_000
    max_operations: int = 100_000
    max_qubits: int | None = None
    _circuit: object = field(init=False, repr=False)
    _initial: tuple = field(init=False, repr=False)
    _capacity: int = field(init=False, repr=False)
    _metadata: int = field(init=False, repr=False)
    _active_qubits: int = field(init=False, repr=False)

    def __post_init__(self):
        _check_circuit_limits(self.circuit, max_operations=self.max_operations)
        integer(self.max_terms, "max_terms", 1)
        integer(self.max_work, "max_work", 1)
        if self.max_qubits is not None:
            integer(self.max_qubits, "max_qubits", 1)
            if self.circuit.num_qubits > self.max_qubits:
                raise ResourceError("Sparse propagation exceeds the explicit max_qubits limit.")
        error, cutoff, budget = (
            real(self.max_error),
            real(self.coefficient_cutoff),
            memory_budget(self.max_memory_mb),
        )
        if error < 0 or cutoff < 0 or budget <= 0 or (cutoff and not error):
            raise ValidationError("Use nonnegative error/cutoff and a positive memory budget.")
        if self.circuit.has_runtime_control or any(
            op.condition is not None or op.name == "classical_set"
            for _, op in self.circuit.walk_operations()
        ):
            raise ValidationError(
                "Sparse propagation excludes classical feedback; use ComponentPlan."
            )
        if isinstance(self.observables, (str, bytes, Mapping, Set)):
            raise ValidationError("Sparse propagation requires ordered observables.")
        try:
            observables = tuple(self.observables)
        except TypeError as exc:
            raise ValidationError("Sparse propagation requires ordered observables.") from exc
        if not observables:
            raise ValidationError("Sparse propagation requires at least one observable.")
        work = 0

        def charge(amount):
            nonlocal work
            work += amount
            if work > self.max_work:
                raise ResourceError("Sparse propagation preparation exceeds max_work.")

        active = sorted(
            {q for op in self.circuit.operations if op.name != "barrier" for q in op.qubits}
        )
        quantum = {q: i for i, q in enumerate(active)}
        compact, _ = compact_pair(self.circuit, self.circuit, charge)
        initial = []
        for observable in observables:
            frontier = {}
            for sites, coefficient, cost in _terms(observable, self.circuit.num_qubits):
                charge(1 + cost)
                if not coefficient or any(q not in quantum and p in "XY" for q, p in sites):
                    continue
                x = z = 0
                for q, p in sites:
                    if q in quantum:
                        bit = 1 << quantum[q]
                        x |= bit if p in "XY" else 0
                        z |= bit if p in "YZ" else 0
                frontier[x, z] = frontier.get((x, z), 0) + coefficient
            initial.append(tuple(sorted((key, c) for key, c in frontier.items() if c)))
        metadata = 512 * (work + len(active) + sum(len(f) for f in initial))
        capacity_bytes = int(budget * 2**20)
        entry_bytes = 512 + 4 * ((len(active) + 7) // 8)
        capacity = min(self.max_terms, (capacity_bytes - metadata) // (4 * entry_bytes))
        if capacity < 1:
            raise ResourceError("Sparse propagation descriptors/frontier exceed max_memory_mb.")
        for name, value in (
            ("observables", observables),
            ("max_error", error),
            ("coefficient_cutoff", cutoff),
            ("max_memory_mb", budget),
            ("_circuit", compact),
            ("_initial", tuple(initial)),
            ("_capacity", capacity),
            ("_metadata", metadata),
            ("_active_qubits", len(active)),
        ):
            object.__setattr__(self, name, value)

    def to_dict(self):
        return {
            "num_qubits": self.circuit.num_qubits,
            "active_qubits": self._active_qubits,
            "max_error_per_output": self.max_error,
            "effective_max_terms": self._capacity,
            "max_work": self.max_work,
            "max_memory_mb": self.max_memory_mb,
            "approximation": "explicit_only; no_polynomial_runtime_or_average_case_guarantee",
            "autodiff": "numeric_report_only; truncation_does_not_obey_parameter_shift",
        }

    def evaluate(self, bindings=None):
        columns, count = _binding_columns(
            {} if bindings is None else bindings,
            self.circuit.parameters,
            None,
            label="Sparse Pauli",
        )
        if count != 1:
            raise ValidationError("Sparse propagation requires one scalar binding at a time.")
        bindings = {name: float(value[0]) for name, value in columns.items()}
        work = 0

        def charge(amount):
            nonlocal work
            work += amount
            if work > self.max_work:
                raise ResourceError("Sparse propagation exceeds max_work.")

        real(self.circuit.global_phase.evaluate(bindings))
        evaluated_params = []
        for op in self._circuit.operations:
            charge(1 + len(op.params))
            parameters = tuple(real(p.evaluate(bindings)) for p in op.params)
            if op.name in CHANNEL_GATES - {"kraus"} and not 0 <= parameters[0] <= 1:
                raise ValidationError("Channel probability must lie in [0, 1].")
            evaluated_params.append(parameters)

        if self._active_qubits <= 64:
            return self._evaluate_bitpacked(evaluated_params, charge, lambda: work)
        return self._evaluate_bigint(bindings, charge, lambda: work)

    def _evaluate_bitpacked(self, evaluated_params, charge, get_work):
        """Vectorized uint64 symplectic Heisenberg propagation for <= 64 active qubits."""
        n_active = self._active_qubits
        ops_rev = list(reversed(self._circuit.operations))
        params_rev = list(reversed(evaluated_params))
        capacity = self._capacity
        max_error = self.max_error
        cutoff = self.coefficient_cutoff

        # Lazily built per-operation PTM cache for arbitrary unitaries/Kraus ops
        ptm_caches: list[dict[str, Any] | None] = [None] * len(ops_rev)

        values, errors, peaks, discarded, memo = [], [], [], [], {}
        for initial in self._initial:
            if initial not in memo:
                if initial:
                    xs = np.array([k[0] for k, _ in initial], dtype=np.uint64)
                    zs = np.array([k[1] for k, _ in initial], dtype=np.uint64)
                    cs = np.array([float(c) for _, c in initial], dtype=np.float64)
                else:
                    xs = np.empty(0, dtype=np.uint64)
                    zs = np.empty(0, dtype=np.uint64)
                    cs = np.empty(0, dtype=np.float64)

                error = 0.0
                removed = 0
                peak = len(xs)

                def trim_vec(
                    fxs: np.ndarray, fzs: np.ndarray, fcs: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    nonlocal error, removed
                    n_terms = len(fcs)
                    if n_terms == 0:
                        return fxs, fzs, fcs
                    if not bool(np.all(np.isfinite(fcs))):
                        raise ResourceError("Sparse coefficients exceed finite precision.")
                    nz = fcs != 0.0
                    if not bool(nz.all()):
                        fxs, fzs, fcs = fxs[nz], fzs[nz], fcs[nz]
                        n_terms = len(fcs)
                        if n_terms == 0:
                            return fxs, fzs, fcs

                    required = n_terms - capacity if n_terms > capacity else 0
                    if required == 0:
                        if cutoff == 0.0:
                            return fxs, fzs, fcs
                        abs_c = np.abs(fcs)
                        below_mask = abs_c <= cutoff
                        if not bool(below_mask.any()):
                            return fxs, fzs, fcs
                        below_idx = np.flatnonzero(below_mask)
                        b_abs = abs_c[below_idx]
                        total_below = math.fsum(b_abs.tolist())
                        all_bound = (
                            math.nextafter(error + total_below, math.inf) if total_below else error
                        )
                        if all_bound <= max_error:
                            removed += len(below_idx)
                            error = all_bound
                            keep_mask = ~below_mask
                            return fxs[keep_mask], fzs[keep_mask], fcs[keep_mask]
                        b_ord = np.lexsort((fzs[below_idx], fxs[below_idx], b_abs))
                        cost = 0.0
                        bound = error
                        drop_count = 0
                        for pos in b_ord.tolist():
                            val = float(b_abs[pos])
                            trial = math.fsum((cost, val))
                            next_bound = math.nextafter(error + trial, math.inf)
                            if next_bound > max_error:
                                break
                            cost, bound = trial, next_bound
                            drop_count += 1
                        if drop_count == 0:
                            return fxs, fzs, fcs
                        keep_mask = np.ones(n_terms, dtype=bool)
                        keep_mask[below_idx[b_ord[:drop_count]]] = False
                        removed += drop_count
                        error = bound
                        return fxs[keep_mask], fzs[keep_mask], fcs[keep_mask]

                    if max_error == 0.0:
                        raise ResourceError("Sparse term capacity requires more than max_error.")
                    abs_c = np.abs(fcs)
                    order = np.lexsort((fzs, fxs, abs_c))
                    sorted_abs = abs_c[order]
                    cost = math.fsum(sorted_abs[:required].tolist())
                    bound = math.nextafter(error + cost, math.inf) if cost else error
                    if bound > max_error:
                        raise ResourceError("Sparse term capacity requires more than max_error.")
                    drop_count = required
                    if cutoff > 0.0 and required < n_terms:
                        for idx in range(required, n_terms):
                            val = float(sorted_abs[idx])
                            if val > cutoff:
                                break
                            trial = math.fsum((cost, val))
                            next_bound = math.nextafter(error + trial, math.inf)
                            if next_bound > max_error:
                                break
                            cost, bound = trial, next_bound
                            drop_count += 1
                    keep_idx = order[drop_count:]
                    removed += drop_count
                    error = bound
                    return fxs[keep_idx], fzs[keep_idx], fcs[keep_idx]

                xs, zs, cs = trim_vec(xs, zs, cs)

                for op_idx, (op, op_params) in enumerate(zip(ops_rev, params_rev, strict=False)):
                    n_front = len(xs)
                    wires = op.qubits
                    charge(1 + n_front + len(wires))
                    if n_front == 0 or op.name == "barrier":
                        continue
                    support = np.uint64(sum(1 << q for q in wires))
                    if not bool(np.any((xs | zs) & support)):
                        continue

                    name = op.name
                    if name in _CLIFFORD:
                        charge(n_front)
                        idx_arr, sign_arr = _clifford_vec_table(name)
                        if len(wires) == 1:
                            q0 = np.uint64(wires[0])
                            bit0 = _U64_ONE << q0
                            word = ((xs >> q0) & _U64_ONE) | (((zs >> q0) & _U64_ONE) << _U64_ONE)
                            mapped = idx_arr[word]
                            xs = (xs & ~bit0) | ((mapped & _U64_ONE) << q0)
                            zs = (zs & ~bit0) | (((mapped >> _U64_ONE) & _U64_ONE) << q0)
                            cs = cs * sign_arr[word]
                        else:
                            q0, q1 = np.uint64(wires[0]), np.uint64(wires[1])
                            w0 = ((xs >> q0) & _U64_ONE) | (((zs >> q0) & _U64_ONE) << _U64_ONE)
                            w1 = ((xs >> q1) & _U64_ONE) | (((zs >> q1) & _U64_ONE) << _U64_ONE)
                            word = (w0 << _U64_TWO) | w1
                            mapped = idx_arr[word]
                            d1 = mapped & _U64_THREE
                            d0 = (mapped >> _U64_TWO) & _U64_THREE
                            clear = (_U64_ONE << q0) | (_U64_ONE << q1)
                            xs = (xs & ~clear) | ((d0 & _U64_ONE) << q0) | ((d1 & _U64_ONE) << q1)
                            zs = (
                                (zs & ~clear)
                                | (((d0 >> _U64_ONE) & _U64_ONE) << q0)
                                | (((d1 >> _U64_ONE) & _U64_ONE) << q1)
                            )
                            cs = cs * sign_arr[word]
                        peak = max(peak, len(xs))
                        if cutoff > 0.0:
                            xs, zs, cs = trim_vec(xs, zs, cs)
                        continue

                    if name in _ROTATIONS:
                        angle = op_params[0]
                        axis = _ROTATIONS[name]
                        gx_int = sum(1 << q for q in wires) if axis != "Z" else 0
                        gz_int = sum(1 << q for q in wires) if axis != "X" else 0
                        gx = np.uint64(gx_int)
                        gz = np.uint64(gz_int)
                        anticomm = (_popcount_u64((xs & gz) ^ (zs & gx)) & np.uint16(1)) != 0
                        n_anti = int(np.count_nonzero(anticomm))
                        charge(n_front + n_anti)
                        if n_anti == 0:
                            peak = max(peak, n_front)
                            continue
                        cosine, sine = math.cos(angle), math.sin(angle)
                        comm = ~anticomm
                        xs_c, zs_c, cs_c = xs[comm], zs[comm], cs[comm]
                        xs_a, zs_a, cs_a = xs[anticomm], zs[anticomm], cs[anticomm]
                        nx = xs_a ^ gx
                        nz = zs_a ^ gz
                        g_pc = np.uint16((gx_int & gz_int).bit_count())
                        exp = (
                            g_pc
                            + _popcount_u64(xs_a & zs_a)
                            + np.uint16(3) * _popcount_u64(nx & nz)
                            + np.uint16(2) * _popcount_u64(gz & xs_a)
                            + np.uint16(1)
                        )
                        rot_sign = np.where((exp & np.uint16(3)) == 0, 1.0, -1.0)
                        # Anticommuting spawned terms always anticommute with G, so they
                        # never collide with commuting terms (xs_c, zs_c).
                        mxs, mzs, mcs = _merge_pauli_arrays(
                            np.concatenate((xs_a, nx)),
                            np.concatenate((zs_a, nz)),
                            np.concatenate((cs_a * cosine, cs_a * (sine * rot_sign))),
                            n_active,
                        )
                        if len(xs_c) == 0:
                            xs, zs, cs = mxs, mzs, mcs
                        elif len(mxs) == 0:
                            xs, zs, cs = xs_c, zs_c, cs_c
                        else:
                            xs = np.concatenate((xs_c, mxs))
                            zs = np.concatenate((zs_c, mzs))
                            cs = np.concatenate((cs_c, mcs))
                        peak = max(peak, len(xs))
                        xs, zs, cs = trim_vec(xs, zs, cs)
                        continue

                    if name in CHANNEL_GATES - {"kraus"} or name in {"measure", "reset"}:
                        p = op_params[0] if op_params else 0.0
                        q0 = np.uint64(wires[0])
                        bit = _U64_ONE << q0
                        xb = (xs >> q0) & _U64_ONE
                        zb = (zs >> q0) & _U64_ONE
                        digit = xb | (zb << _U64_ONE)

                        if name == "depolarizing":
                            charge(n_front)
                            factor = 1.0 - 4.0 * p / 3.0
                            cs = np.where(digit != 0, cs * factor, cs)
                            peak = max(peak, len(xs))
                            xs, zs, cs = trim_vec(xs, zs, cs)
                        elif name == "bit_flip":
                            charge(n_front)
                            factor = 1.0 - 2.0 * p
                            cs = np.where((digit == 2) | (digit == 3), cs * factor, cs)
                            peak = max(peak, len(xs))
                            xs, zs, cs = trim_vec(xs, zs, cs)
                        elif name == "phase_flip":
                            charge(n_front)
                            factor = 1.0 - 2.0 * p
                            cs = np.where((digit == 1) | (digit == 3), cs * factor, cs)
                            peak = max(peak, len(xs))
                            xs, zs, cs = trim_vec(xs, zs, cs)
                        elif name == "phase_damping":
                            charge(n_front)
                            factor = math.sqrt(1.0 - p)
                            cs = np.where(xb != 0, cs * factor, cs)
                            peak = max(peak, len(xs))
                            xs, zs, cs = trim_vec(xs, zs, cs)
                        elif name == "measure":
                            keep = xb == 0
                            charge(int(np.count_nonzero(keep)))
                            xs, zs, cs = xs[keep], zs[keep], cs[keep]
                            peak = max(peak, len(xs))
                            if cutoff > 0.0:
                                xs, zs, cs = trim_vec(xs, zs, cs)
                        elif name == "reset":
                            keep = xb == 0
                            charge(int(np.count_nonzero(keep)))
                            xs = xs[keep]
                            zs = zs[keep] & ~bit
                            cs = cs[keep]
                            xs, zs, cs = _merge_pauli_arrays(xs, zs, cs, n_active)
                            peak = max(peak, len(xs))
                            xs, zs, cs = trim_vec(xs, zs, cs)
                        else:  # amplitude_damping
                            is_z = digit == 2
                            n_z = int(np.count_nonzero(is_z))
                            charge(n_front + n_z)
                            sqrt_1mp = math.sqrt(1.0 - p)
                            scaled_cs = np.where(xb != 0, cs * sqrt_1mp, cs)
                            if n_z > 0:
                                scaled_cs = np.where(is_z, cs * (1.0 - p), scaled_cs)
                                xs_add = xs[is_z]
                                zs_add = zs[is_z] ^ bit
                                cs_add = cs[is_z] * p
                                all_x = np.concatenate((xs, xs_add))
                                all_z = np.concatenate((zs, zs_add))
                                all_c = np.concatenate((scaled_cs, cs_add))
                                xs, zs, cs = _merge_pauli_arrays(all_x, all_z, all_c, n_active)
                            else:
                                cs = scaled_cs
                            peak = max(peak, len(xs))
                            xs, zs, cs = trim_vec(xs, zs, cs)
                        continue

                    # Arbitrary local unitary or Kraus channel via local Pauli transfer matrix
                    arity = len(wires)
                    exponent = 4 * arity
                    ptm_cap = min(
                        self.max_work, int(memory_budget(self.max_memory_mb) * 2**20) // 64
                    )
                    if exponent >= ptm_cap.bit_length():
                        raise ResourceError(
                            "Local Pauli transfer expansion exceeds work/memory budget."
                        )
                    charge(1 << exponent)
                    ptm_state = ptm_caches[op_idx]
                    if ptm_state is None:
                        if name == "kraus":
                            matrices = tuple(np.asarray(k, complex) for k in op.kraus)
                        else:
                            matrices = (
                                _gate_matrix(name, list(op_params), _TensorOps(), op.matrix),
                            )
                        basis_list = []
                        for digits in product(range(4), repeat=arity):
                            mat = np.ones((1, 1), complex)
                            for d in digits:
                                mat = np.kron(mat, (_I, _X, _Z, _Y)[d])
                            basis_list.append(mat)
                        basis = np.asarray(basis_list)
                        # Precompute local (dx, dz) bitmasks for each 0..(4^arity - 1)
                        n_local = 1 << (2 * arity)
                        local_dx = np.zeros(n_local, dtype=np.uint64)
                        local_dz = np.zeros(n_local, dtype=np.uint64)
                        for idx_val in range(n_local):
                            lx = lz = 0
                            tmp = idx_val
                            for q in reversed(wires):
                                d, tmp = tmp & 3, tmp >> 2
                                lx |= (d & 1) << q
                                lz |= ((d >> 1) & 1) << q
                            local_dx[idx_val] = lx
                            local_dz[idx_val] = lz
                        ptm_state = {
                            "matrices": matrices,
                            "basis": basis,
                            "local_dx": local_dx,
                            "local_dz": local_dz,
                            "rows": {},
                        }
                        ptm_caches[op_idx] = ptm_state

                    local_codes = np.zeros(n_front, dtype=np.int64)
                    for q in wires:
                        q_u64 = np.uint64(q)
                        local_codes = (
                            (local_codes << 2)
                            | ((xs >> q_u64) & _U64_ONE).astype(np.int64)
                            | (((zs >> q_u64) & _U64_ONE).astype(np.int64) << 1)
                        )

                    rows = ptm_state["rows"]
                    matrices = ptm_state["matrices"]
                    basis = ptm_state["basis"]
                    local_dx = ptm_state["local_dx"]
                    local_dz = ptm_state["local_dz"]
                    uniq_codes = np.unique(local_codes)
                    for code in uniq_codes.tolist():
                        if code not in rows:
                            evolved = sum(
                                get_compute_kernel().matmul(
                                    get_compute_kernel().matmul(k.conj().T, basis[code]), k
                                )
                                for k in matrices
                            )
                            coeffs_row = get_compute_kernel().einsum(
                                "aij,ji->a", basis, evolved
                            ).real / len(evolved)
                            nz_idx = np.flatnonzero(coeffs_row != 0.0)
                            rows[code] = (
                                local_dx[nz_idx],
                                local_dz[nz_idx],
                                coeffs_row[nz_idx].astype(np.float64),
                            )
                            charge(len(coeffs_row) * len(evolved) ** 2 * max(1, len(matrices)))

                    clear = np.uint64(sum(1 << q for q in wires))
                    base_x = xs & ~clear
                    base_z = zs & ~clear
                    out_x_parts = []
                    out_z_parts = []
                    out_c_parts = []
                    emitted = 0
                    for code in uniq_codes.tolist():
                        dx_arr, dz_arr, fac_arr = rows[code]
                        if len(fac_arr) == 0:
                            continue
                        mask = local_codes == code
                        bx = base_x[mask]
                        bz = base_z[mask]
                        bc = cs[mask]
                        emitted += len(bx) * len(fac_arr)
                        out_x_parts.append((bx[:, None] | dx_arr[None, :]).ravel())
                        out_z_parts.append((bz[:, None] | dz_arr[None, :]).ravel())
                        out_c_parts.append((bc[:, None] * fac_arr[None, :]).ravel())
                    charge(emitted)
                    if out_x_parts:
                        xs, zs, cs = _merge_pauli_arrays(
                            np.concatenate(out_x_parts),
                            np.concatenate(out_z_parts),
                            np.concatenate(out_c_parts),
                            n_active,
                        )
                    else:
                        xs = np.empty(0, dtype=np.uint64)
                        zs = np.empty(0, dtype=np.uint64)
                        cs = np.empty(0, dtype=np.float64)
                    peak = max(peak, len(xs))
                    xs, zs, cs = trim_vec(xs, zs, cs)

                value = math.fsum(cs[xs == 0].tolist()) if len(cs) else 0.0
                memo[initial] = value, error, peak, removed
            value, error, peak, removed = memo[initial]
            values.append(value)
            errors.append(error)
            peaks.append(peak)
            discarded.append(removed)

        arrays = np.asarray(values, dtype=np.float64), np.asarray(errors, dtype=np.float64)
        for array in arrays:
            array.setflags(write=False)
        return SparsePauliResult(
            *arrays,
            tuple(peaks),
            tuple(discarded),
            get_work(),
            self._active_qubits,
            self.circuit.num_qubits,
        )

    def _evaluate_bigint(self, bindings, charge, get_work):
        """Arbitrary-precision fallback for > 64 active qubits."""
        values, errors, peaks, discarded, memo = [], [], [], [], {}
        for initial in self._initial:
            if initial not in memo:
                frontier, error, removed = dict(initial), 0.0, 0
                peak = len(frontier)

                def trim(frontier):
                    nonlocal error, removed
                    frontier = {key: c for key, c in frontier.items() if c}
                    if any(not math.isfinite(c) for c in frontier.values()):
                        raise ResourceError("Sparse coefficients exceed finite precision.")
                    required = max(0, len(frontier) - self._capacity)
                    if required == 0 and not self.coefficient_cutoff:
                        return frontier
                    candidates = sorted(frontier, key=lambda k: (abs(frontier[k]), k))
                    chosen = candidates[:required]
                    cost = math.fsum(abs(frontier[k]) for k in chosen)
                    bound = math.nextafter(error + cost, math.inf) if cost else error
                    if bound > self.max_error:
                        raise ResourceError("Sparse term capacity requires more than max_error.")
                    for key in candidates[required:]:
                        if (
                            not self.coefficient_cutoff
                            or abs(frontier[key]) > self.coefficient_cutoff
                        ):
                            break
                        trial = math.fsum((cost, abs(frontier[key])))
                        next_bound = math.nextafter(error + trial, math.inf)
                        if next_bound > self.max_error:
                            break
                        chosen.append(key)
                        cost, bound = trial, next_bound
                    for key in chosen:
                        del frontier[key]
                    removed += len(chosen)
                    error = bound
                    return frontier

                frontier = trim(frontier)
                for op in reversed(self._circuit.operations):
                    charge(1 + len(frontier) + len(op.qubits))
                    if not frontier or op.name == "barrier":
                        continue
                    support = sum(1 << q for q in op.qubits)
                    if all(not ((x | z) & support) for x, z in frontier):
                        continue
                    transitions = _transitions(
                        op, bindings, charge, self.max_work, self.max_memory_mb
                    )
                    output = {}
                    for (x, z), coefficient in frontier.items():
                        for key, factor in transitions(x, z):
                            charge(1)
                            output[key] = output.get(key, 0.0) + coefficient * factor
                        if len(output) > 2 * self._capacity:
                            peak = max(peak, len(output))
                            output = trim(output)
                    peak = max(peak, len(output))
                    frontier = trim(output)
                value = math.fsum(c for (x, _), c in frontier.items() if not x)
                memo[initial] = value, error, peak, removed
            value, error, peak, removed = memo[initial]
            values.append(value)
            errors.append(error)
            peaks.append(peak)
            discarded.append(removed)
        arrays = np.asarray(values), np.asarray(errors)
        for array in arrays:
            array.setflags(write=False)
        return SparsePauliResult(
            *arrays,
            tuple(peaks),
            tuple(discarded),
            get_work(),
            self._active_qubits,
            self.circuit.num_qubits,
        )


def _transitions(op, bindings, charge, max_work, max_memory_mb):
    name, wires = op.name, op.qubits
    if name in _CLIFFORD:
        table = _clifford_table(name)

        def clifford(x, z):
            key, sign = _clifford(x, z, wires, table)
            return ((key, sign),)

        return clifford
    if name in _ROTATIONS:
        angle = real(op.params[0].evaluate(bindings))
        gx, gz = _masks("".join(_ROTATIONS[name] for _ in wires))
        gx = sum(((gx >> i) & 1) << q for i, q in enumerate(wires))
        gz = sum(((gz >> i) & 1) << q for i, q in enumerate(wires))
        cosine, sine = math.cos(angle), math.sin(angle)

        def rotation(x, z):
            if ((gx & z).bit_count() + (gz & x).bit_count()) % 2 == 0:
                return (((x, z), 1.0),)
            return (
                ((x, z), cosine),
                ((x ^ gx, z ^ gz), sine * _rotation_sign(gx, gz, x, z)),
            )

        return rotation
    if name in CHANNEL_GATES - {"kraus"} or name in {"measure", "reset"}:
        p = real(op.params[0].evaluate(bindings)) if op.params else 0.0
        if not 0 <= p <= 1:
            raise ValidationError("Channel probability must lie in [0, 1].")
        bit = 1 << wires[0]

        def noise(x, z):
            digit = bool(x & bit) + 2 * bool(z & bit)
            key = (x, z)
            if not digit:
                return ((key, 1.0),)
            if name == "measure":
                return () if x & bit else ((key, 1.0),)
            if name == "reset":
                return () if x & bit else (((x, z ^ bit), 1.0),)
            if name == "amplitude_damping" and digit == 2:
                return ((key, 1 - p), ((x, z ^ bit), p))
            if name in {"amplitude_damping", "phase_damping"}:
                return ((key, math.sqrt(1 - p) if x & bit else 1.0),)
            if name == "depolarizing":
                return ((key, 1 - 4 * p / 3),)
            commutes = digit == (1 if name == "bit_flip" else 2)
            return ((key, 1.0 if commutes else 1 - 2 * p),)

        return noise
    arity = len(wires)
    exponent = 4 * arity
    capacity = min(max_work, int(memory_budget(max_memory_mb) * 2**20) // 64)
    if exponent >= capacity.bit_length():
        raise ResourceError("Local Pauli transfer expansion exceeds work/memory budget.")
    charge(1 << exponent)
    if name == "kraus":
        matrices = tuple(np.asarray(k, complex) for k in op.kraus)
    else:
        matrices = (
            _gate_matrix(name, [p.evaluate(bindings) for p in op.params], _TensorOps(), op.matrix),
        )
    basis = []
    for digits in product(range(4), repeat=arity):
        matrix = np.ones((1, 1), complex)
        for digit in digits:
            matrix = np.kron(matrix, (_I, _X, _Z, _Y)[digit])
        basis.append(matrix)
    basis = np.asarray(basis)
    cache = {}
    clear = sum(1 << q for q in wires)

    def transfer(x, z):
        local = 0
        for q in wires:
            local = (local << 2) | ((x >> q) & 1) | (((z >> q) & 1) << 1)
        if local not in cache:
            evolved = sum(
                get_compute_kernel().matmul(
                    get_compute_kernel().matmul(k.conj().T, basis[local]), k
                )
                for k in matrices
            )
            coefficients = get_compute_kernel().einsum("aij,ji->a", basis, evolved).real / len(
                evolved
            )
            cache[local] = tuple((i, float(c)) for i, c in enumerate(coefficients) if c)
            charge(len(coefficients) * len(evolved) ** 2 * max(1, len(matrices)))
        result = []
        for index, coefficient in cache[local]:
            xx, zz = x & ~clear, z & ~clear
            for q in reversed(wires):
                digit, index = index & 3, index >> 2
                xx |= (digit & 1) << q
                zz |= ((digit >> 1) & 1) << q
            result.append(((xx, zz), coefficient))
        return tuple(result)

    return transfer


def _fwht_numpy_inplace(arr: np.ndarray, normalize: int) -> np.ndarray:
    """Exact vectorized NumPy Fast Walsh-Hadamard Transform using radix-4 butterflies."""
    dim = arr.shape[-1]
    lead = arr.shape[:-1]
    step = 1
    while (step << 2) <= dim:
        reshaped = arr.reshape(*lead, dim // (4 * step), 4, step)
        x0 = reshaped[..., 0, :]
        x1 = reshaped[..., 1, :]
        x2 = reshaped[..., 2, :]
        x3 = reshaped[..., 3, :]
        t0 = x0 + x1
        t1 = x0 - x1
        t2 = x2 + x3
        t3 = x2 - x3
        reshaped[..., 0, :] = t0 + t2
        reshaped[..., 1, :] = t1 + t3
        reshaped[..., 2, :] = t0 - t2
        reshaped[..., 3, :] = t1 - t3
        step <<= 2
    if step < dim:
        reshaped = arr.reshape(*lead, dim // (2 * step), 2, step)
        x0 = reshaped[..., 0, :]
        x1 = reshaped[..., 1, :]
        u = x0 + x1
        reshaped[..., 1, :] = x0 - x1
        reshaped[..., 0, :] = u
    if normalize == 1:
        arr *= float(dim) ** -0.5
    elif normalize == 2:
        arr /= float(dim)
    return arr


def _fwht_inplace(data: np.ndarray, normalize: int) -> np.ndarray:
    """Transform an owned, contiguous float64 or complex128 work buffer."""
    try:
        from . import _cpu_kernels

        name = "fwht_complex_batch" if np.iscomplexobj(data) else "fwht_real_batch"
        kernel = getattr(_cpu_kernels, name, None)
        if kernel is not None:
            kernel(data, normalize)
            return data
    except Exception:
        pass
    return _fwht_numpy_inplace(data, normalize)


def fast_hadamard_transform(
    data: np.ndarray,
    *,
    normalize: str = "unitary",
) -> np.ndarray:
    r"""Fast Walsh-Hadamard Transform (H^{\otimes n}) dispatched to L1-blocked OpenMP C99 kernel.

    Parameters
    ----------
    data:
        1D ``(2^n,)`` or 2D ``(B, 2^n)`` real ``float64`` or complex ``complex128`` array.
    normalize:
        ``"none"`` (0), ``"unitary"`` (1, $1/\sqrt{2^n}$), or ``"inverse"`` (2, $1/2^n$).
    """
    norm_map = {"none": 0, "unitary": 1, "inverse": 2}
    if normalize not in norm_map:
        raise ValueError(f"normalize must be one of {tuple(norm_map)}, got {normalize!r}.")
    norm_code = norm_map[normalize]
    arr = np.asarray(data)
    if arr.ndim not in (1, 2):
        raise ValueError("data must be a 1D or 2D array.")
    dim = int(arr.shape[-1])
    if dim < 1 or (dim & (dim - 1)) != 0:
        raise ValueError("Last dimension of data must be a positive power of 2.")
    is_cplx = np.iscomplexobj(arr)
    out = np.ascontiguousarray(arr, dtype=np.complex128 if is_cplx else np.float64).copy()
    return _fwht_inplace(out, norm_code)


def walsh_pauli_z_decompose(
    cost_diagonal: np.ndarray,
    *,
    tol: float = 1e-12,
) -> dict[str, Any]:
    r"""Decompose an arbitrary n-qubit diagonal Hamiltonian/HUBO C(z) into exact sparse Pauli-Z
    terms.

    Uses the Fast Walsh-Hadamard Transform in $O(n 2^n)$ to compute
    $w_S = \frac{1}{2^n} \sum_{z=0}^{2^n-1} (-1)^{\mathrm{popcount}(S \land z)} C(z)$
    such that $C(z) = \sum_S w_S \prod_{q \in S} Z_q$ exactly.
    """
    tol_val = real(tol)
    if tol_val < 0.0:
        raise ValidationError(f"tol must be a finite non-negative real number; got {tol!r}.")
    raw = np.asarray(cost_diagonal)
    if raw.ndim != 1:
        raise ValidationError(f"cost_diagonal must be a 1D real array; got ndim={raw.ndim}.")
    if raw.dtype.kind not in "iuf":
        raise ValidationError(f"cost_diagonal must have a real numeric dtype; got {raw.dtype}.")
    diag = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(diag)):
        raise ValidationError("cost_diagonal entries must all be finite.")
    dim = int(diag.shape[0])
    if dim < 1 or (dim & (dim - 1)) != 0:
        raise ValidationError("cost_diagonal length must be a positive power of 2.")
    num_qubits = dim.bit_length() - 1
    spectrum = fast_hadamard_transform(diag, normalize="inverse")
    nz = np.flatnonzero(np.abs(spectrum) > tol_val)
    nz_vals = spectrum[nz]
    terms = list(zip(nz.tolist(), nz_vals.tolist(), strict=False))
    filtered = np.zeros_like(spectrum)
    filtered[nz] = nz_vals
    recon = fast_hadamard_transform(filtered, normalize="none")
    recon_err = float(np.max(np.abs(recon - diag)))
    max_locality = int(np.max(_popcount_u64(nz.astype(np.uint64)))) if len(nz) > 0 else 0
    return {
        "num_qubits": num_qubits,
        "num_terms": len(terms),
        "max_locality": max_locality,
        "l1_norm": float(np.sum(np.abs(nz_vals))) if len(nz) > 0 else 0.0,
        "terms": terms,
        "spectrum": spectrum,
        "reconstruction_error": recon_err,
    }


# ---------------------------------------------------------------------------
# Bit-packed symplectic Pauli algebra, grouping & matrix-free statevector ops
# ---------------------------------------------------------------------------


def _masks_need_object(*arrs: Any) -> bool:
    for a in arrs:
        raw = np.asarray(a)
        if raw.dtype == object:
            return True
    return False


def _object_pair_to_u64_words(xs_l: list[int], zs_l: list[int]) -> tuple[np.ndarray, np.ndarray]:
    m = len(xs_l)
    if m == 0:
        return np.empty((0, 1), dtype=np.uint64), np.empty((0, 1), dtype=np.uint64)
    max_bits = 1
    for x, z in zip(xs_l, zs_l, strict=False):
        b = (x | z).bit_length()
        if b > max_bits:
            max_bits = b
    n_words = (max_bits + 63) // 64
    n_bytes = n_words * 8
    x_buf = b"".join(x.to_bytes(n_bytes, "little") for x in xs_l)
    z_buf = b"".join(z.to_bytes(n_bytes, "little") for z in zs_l)
    return (
        np.frombuffer(x_buf, dtype=np.uint64).reshape(m, n_words).copy(),
        np.frombuffer(z_buf, dtype=np.uint64).reshape(m, n_words).copy(),
    )


def pauli_commutation_matrix(x_masks: np.ndarray, z_masks: np.ndarray) -> np.ndarray:
    """Return the symmetric (M, M) boolean general-commutation matrix for bit-packed Paulis."""
    if _masks_need_object(x_masks, z_masks):
        xs_arr = np.asarray(x_masks, dtype=object)
        zs_arr = np.asarray(z_masks, dtype=object)
        if xs_arr.ndim != 1 or zs_arr.ndim != 1 or xs_arr.shape != zs_arr.shape:
            raise ValidationError("x_masks and z_masks must be 1D arrays of equal length.")
        xs_l = [int(v) for v in xs_arr.tolist()]
        zs_l = [int(v) for v in zs_arr.tolist()]
        m = len(xs_l)
        if m == 0:
            return np.empty((0, 0), dtype=bool)
        xs_w, zs_w = _object_pair_to_u64_words(xs_l, zs_l)
        try:
            from . import _cpu_kernels

            fn = getattr(_cpu_kernels, "pauli_comm_qwc_mw", None)
            if fn is not None:
                return np.frombuffer(fn(xs_w, zs_w, 0), dtype=np.bool_).reshape(m, m).copy()
        except Exception:
            pass
        par = np.zeros((m, m), dtype=np.uint8)
        for w in range(xs_w.shape[1]):
            xw = xs_w[:, w]
            zw = zs_w[:, w]
            symp = (xw[:, None] & zw[None, :]) ^ (zw[:, None] & xw[None, :])
            par ^= (_popcount_u64(symp) & np.uint16(1)).astype(np.uint8, copy=False)
        return par == 0
    xs = np.asarray(x_masks, dtype=np.uint64)
    zs = np.asarray(z_masks, dtype=np.uint64)
    if xs.ndim != 1 or zs.ndim != 1 or xs.shape != zs.shape:
        raise ValidationError("x_masks and z_masks must be 1D arrays of equal length.")
    symp = (xs[:, None] & zs[None, :]) ^ (zs[:, None] & xs[None, :])
    return (_popcount_u64(symp) & np.uint16(1)) == 0


def pauli_qwc_matrix(x_masks: np.ndarray, z_masks: np.ndarray) -> np.ndarray:
    """Return the symmetric (M, M) boolean qubit-wise commutation (QWC) matrix."""
    if _masks_need_object(x_masks, z_masks):
        xs_arr = np.asarray(x_masks, dtype=object)
        zs_arr = np.asarray(z_masks, dtype=object)
        if xs_arr.ndim != 1 or zs_arr.ndim != 1 or xs_arr.shape != zs_arr.shape:
            raise ValidationError("x_masks and z_masks must be 1D arrays of equal length.")
        xs_l = [int(v) for v in xs_arr.tolist()]
        zs_l = [int(v) for v in zs_arr.tolist()]
        m = len(xs_l)
        if m == 0:
            return np.empty((0, 0), dtype=bool)
        xs_w, zs_w = _object_pair_to_u64_words(xs_l, zs_l)
        try:
            from . import _cpu_kernels

            fn = getattr(_cpu_kernels, "pauli_comm_qwc_mw", None)
            if fn is not None:
                return np.frombuffer(fn(xs_w, zs_w, 1), dtype=np.bool_).reshape(m, m).copy()
        except Exception:
            pass
        ok = np.ones((m, m), dtype=bool)
        for w in range(xs_w.shape[1]):
            xw = xs_w[:, w]
            zw = zs_w[:, w]
            sw = xw | zw
            conflict = (sw[:, None] & sw[None, :]) & (
                (xw[:, None] ^ xw[None, :]) | (zw[:, None] ^ zw[None, :])
            )
            ok &= conflict == _U64_ZERO
        return ok
    xs = np.asarray(x_masks, dtype=np.uint64)
    zs = np.asarray(z_masks, dtype=np.uint64)
    if xs.ndim != 1 or zs.ndim != 1 or xs.shape != zs.shape:
        raise ValidationError("x_masks and z_masks must be 1D arrays of equal length.")
    supp = xs | zs
    shared = supp[:, None] & supp[None, :]
    diff = (xs[:, None] ^ xs[None, :]) | (zs[:, None] ^ zs[None, :])
    return (shared & diff) == _U64_ZERO


def pauli_product_masks(
    x_a: np.ndarray,
    z_a: np.ndarray,
    x_b: np.ndarray,
    z_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Pauli product P_a * P_b = phase * P_c in bit-packed symplectic form."""
    if _masks_need_object(x_a, z_a, x_b, z_b):
        xa_b, za_b, xb_b, zb_b = np.broadcast_arrays(
            np.asarray(x_a, dtype=object),
            np.asarray(z_a, dtype=object),
            np.asarray(x_b, dtype=object),
            np.asarray(z_b, dtype=object),
        )
        shape = xa_b.shape
        xa_f = xa_b.ravel().tolist()
        za_f = za_b.ravel().tolist()
        xb_f = xb_b.ravel().tolist()
        zb_f = zb_b.ravel().tolist()
        n_el = len(xa_f)
        xc_arr = np.empty(n_el, dtype=object)
        zc_arr = np.empty(n_el, dtype=object)
        phases = np.empty(n_el, dtype=np.complex128)
        for i in range(n_el):
            xa_i, za_i, xb_i, zb_i = int(xa_f[i]), int(za_f[i]), int(xb_f[i]), int(zb_f[i])
            xc_i = xa_i ^ xb_i
            zc_i = za_i ^ zb_i
            exp = (
                (xa_i & za_i).bit_count()
                + (xb_i & zb_i).bit_count()
                + 3 * (xc_i & zc_i).bit_count()
                + 2 * (za_i & xb_i).bit_count()
            ) & 3
            xc_arr[i] = xc_i
            zc_arr[i] = zc_i
            phases[i] = _PHASE_POWERS[exp]
        return xc_arr.reshape(shape), zc_arr.reshape(shape), phases.reshape(shape)
    xa = np.asarray(x_a, dtype=np.uint64)
    za = np.asarray(z_a, dtype=np.uint64)
    xb = np.asarray(x_b, dtype=np.uint64)
    zb = np.asarray(z_b, dtype=np.uint64)
    xc = xa ^ xb
    zc = za ^ zb
    exp = (
        _popcount_u64(xa & za)
        + _popcount_u64(xb & zb)
        + np.uint16(3) * _popcount_u64(xc & zc)
        + np.uint16(2) * _popcount_u64(za & xb)
    ) & np.uint16(3)
    return xc, zc, _PHASE_POWERS[exp]


def _encode_pauli_string(pauli: str) -> tuple[int, int]:
    x = 0
    z = 0
    for q, ch in enumerate(pauli):
        if ch == "I":
            continue
        bit = 1 << q
        if ch == "X":
            x |= bit
        elif ch == "Z":
            z |= bit
        elif ch == "Y":
            x |= bit
            z |= bit
        else:
            raise ValidationError(f"Invalid Pauli character {ch!r}; expected I, X, Y, or Z.")
    return x, z


def _decode_pauli_string(x: int, z: int, num_qubits: int) -> str:
    chars = []
    for q in range(num_qubits):
        xb = (x >> q) & 1
        zb = (z >> q) & 1
        chars.append(("I", "X", "Z", "Y")[xb | (zb << 1)])
    return "".join(chars)


@dataclass(frozen=True)
class SparsePauliSum:
    """Bit-packed symplectic representation of a linear combination of Pauli strings.

    Qubit ``q`` occupies bit ``q`` (little-endian) of ``x_masks`` and ``z_masks``,
    matching ``openqml.ir.observables._masks``. Supports up to 64 qubits in
    vectorized ``uint64`` storage.
    """

    num_qubits: int
    x_masks: np.ndarray
    z_masks: np.ndarray
    coeffs: np.ndarray

    def __post_init__(self) -> None:
        n = integer(self.num_qubits, "num_qubits", 1)
        cs = np.ascontiguousarray(self.coeffs, dtype=np.complex128)
        if n <= 64:
            xs = np.ascontiguousarray(self.x_masks, dtype=np.uint64)
            zs = np.ascontiguousarray(self.z_masks, dtype=np.uint64)
            if xs.ndim != 1 or zs.ndim != 1 or cs.ndim != 1:
                raise ValidationError("x_masks, z_masks, and coeffs must be 1D arrays.")
            if not (len(xs) == len(zs) == len(cs)):
                raise ValidationError("x_masks, z_masks, and coeffs must have equal length.")
            if n < 64 and len(xs) > 0:
                limit = np.uint64(1 << n)
                if bool(np.any(xs >= limit)) or bool(np.any(zs >= limit)):
                    raise ValidationError("Bitmasks contain bits beyond num_qubits.")
        else:
            raw_x = np.asarray(self.x_masks, dtype=object)
            raw_z = np.asarray(self.z_masks, dtype=object)
            if raw_x.ndim != 1 or raw_z.ndim != 1 or cs.ndim != 1:
                raise ValidationError("x_masks, z_masks, and coeffs must be 1D arrays.")
            if not (len(raw_x) == len(raw_z) == len(cs)):
                raise ValidationError("x_masks, z_masks, and coeffs must have equal length.")
            limit_i = 1 << n
            xs = np.empty(len(raw_x), dtype=object)
            zs = np.empty(len(raw_z), dtype=object)
            for i, (xv, zv) in enumerate(zip(raw_x.tolist(), raw_z.tolist(), strict=False)):
                xi = int(xv)
                zi = int(zv)
                if xi < 0 or xi >= limit_i or zi < 0 or zi >= limit_i:
                    raise ValidationError("Bitmasks contain bits beyond num_qubits.")
                xs[i] = xi
                zs[i] = zi
        xs.setflags(write=False)
        zs.setflags(write=False)
        cs.setflags(write=False)
        object.__setattr__(self, "num_qubits", n)
        object.__setattr__(self, "x_masks", xs)
        object.__setattr__(self, "z_masks", zs)
        object.__setattr__(self, "coeffs", cs)

    def __len__(self) -> int:
        return int(len(self.coeffs))

    @classmethod
    def from_masks(
        cls,
        num_qubits: int,
        x_masks: Sequence[int] | np.ndarray,
        z_masks: Sequence[int] | np.ndarray,
        coeffs: Sequence[complex] | np.ndarray,
    ) -> SparsePauliSum:
        n = integer(num_qubits, "num_qubits", 1)
        dtype = np.uint64 if n <= 64 else object
        return cls(
            n,
            np.asarray(x_masks, dtype=dtype),
            np.asarray(z_masks, dtype=dtype),
            np.asarray(coeffs, dtype=np.complex128),
        )

    @classmethod
    def from_pauli_strings(
        cls,
        paulis: Sequence[str | PauliString | SparsePauliString],
        coeffs: Sequence[complex] | np.ndarray | None = None,
        *,
        num_qubits: int | None = None,
    ) -> SparsePauliSum:
        items = tuple(paulis)
        if not items:
            if num_qubits is None:
                raise ValidationError(
                    "num_qubits is required when constructing an empty SparsePauliSum."
                )
            n = integer(num_qubits, "num_qubits", 1)
            mask_dtype = np.uint64 if n <= 64 else object
            return cls(
                n,
                np.empty(0, dtype=mask_dtype),
                np.empty(0, dtype=mask_dtype),
                np.empty(0, dtype=np.complex128),
            )

        xs_list: list[int] = []
        zs_list: list[int] = []
        cs_list: list[complex] = []
        width = num_qubits
        if width is not None:
            width = integer(width, "num_qubits", 1)
        if coeffs is not None and len(coeffs) != len(items):
            raise ValidationError("coeffs length must match paulis length.")

        for i, item in enumerate(items):
            if isinstance(item, str):
                if not item:
                    raise ValidationError("Pauli string must be nonempty.")
                if width is None:
                    width = len(item)
                elif len(item) != width:
                    raise ValidationError("All Pauli strings must have the same width.")
                x, z = _encode_pauli_string(item)
                c = 1.0 if coeffs is None else complex(coeffs[i])
            elif isinstance(item, PauliString):
                if width is None:
                    width = len(item.paulis)
                elif len(item.paulis) != width:
                    raise ValidationError("All Pauli strings must have the same width.")
                x, z = _encode_pauli_string(item.paulis)
                c = (
                    complex(item.coefficient)
                    if coeffs is None
                    else complex(coeffs[i]) * item.coefficient
                )
            elif isinstance(item, SparsePauliString):
                if width is None:
                    width = item.num_qubits
                elif item.num_qubits != width:
                    raise ValidationError("All Pauli strings must have the same width.")
                x = z = 0
                for q, ch in item.sites:
                    bit = 1 << q
                    if ch in "XY":
                        x |= bit
                    if ch in "YZ":
                        z |= bit
                c = (
                    complex(item.coefficient)
                    if coeffs is None
                    else complex(coeffs[i]) * item.coefficient
                )
            else:
                raise ValidationError(f"Unsupported Pauli term type: {type(item).__name__}.")
            xs_list.append(x)
            zs_list.append(z)
            cs_list.append(c)

        assert width is not None
        if width <= 64:
            x_arr = np.asarray(xs_list, dtype=np.uint64)
            z_arr = np.asarray(zs_list, dtype=np.uint64)
        else:
            x_arr = np.empty(len(xs_list), dtype=object)
            z_arr = np.empty(len(zs_list), dtype=object)
            x_arr[:] = xs_list
            z_arr[:] = zs_list
        return cls(
            width,
            x_arr,
            z_arr,
            np.asarray(cs_list, dtype=np.complex128),
        )

    @classmethod
    def from_hamiltonian(
        cls, observable: PauliString | SparsePauliString | Hamiltonian | SparseHamiltonian
    ) -> SparsePauliSum:
        if isinstance(observable, (Hamiltonian, SparseHamiltonian)):
            return cls.from_pauli_strings(observable.terms, num_qubits=observable.num_qubits)
        if isinstance(observable, (PauliString, SparsePauliString)):
            return cls.from_pauli_strings((observable,))
        raise ValidationError(f"Unsupported observable type: {type(observable).__name__}.")

    def to_pauli_strings(self) -> tuple[str, ...]:
        return tuple(
            _decode_pauli_string(int(x), int(z), self.num_qubits)
            for x, z in zip(self.x_masks.tolist(), self.z_masks.tolist(), strict=False)
        )

    def to_hamiltonian(self, *, imag_tol: float = 1e-12) -> Hamiltonian:
        if len(self) == 0:
            return Hamiltonian((PauliString("I" * self.num_qubits, 0.0),))
        if float(np.max(np.abs(self.coeffs.imag))) > imag_tol:
            raise ValidationError("Hamiltonian requires real coefficients.")
        strings = self.to_pauli_strings()
        return Hamiltonian(
            tuple(
                PauliString(s, float(c))
                for s, c in zip(strings, self.coeffs.real.tolist(), strict=False)
            )
        )

    def simplify(self, *, tol: float = 1e-15) -> SparsePauliSum:
        """Combine duplicate Pauli terms and drop entries with ``|coeff| <= tol``."""
        mxs, mzs, mcs = _merge_pauli_arrays(
            self.x_masks, self.z_masks, self.coeffs, self.num_qubits, tol=tol
        )
        return SparsePauliSum(self.num_qubits, mxs, mzs, mcs)

    def adjoint(self) -> SparsePauliSum:
        return SparsePauliSum(self.num_qubits, self.x_masks, self.z_masks, np.conj(self.coeffs))

    def __neg__(self) -> SparsePauliSum:
        return SparsePauliSum(self.num_qubits, self.x_masks, self.z_masks, -self.coeffs)

    def __add__(self, other: SparsePauliSum) -> SparsePauliSum:
        if not isinstance(other, SparsePauliSum):
            return NotImplemented
        if self.num_qubits != other.num_qubits:
            raise ValidationError("Cannot add SparsePauliSum instances of different widths.")
        return SparsePauliSum(
            self.num_qubits,
            np.concatenate((self.x_masks, other.x_masks)),
            np.concatenate((self.z_masks, other.z_masks)),
            np.concatenate((self.coeffs, other.coeffs)),
        ).simplify()

    def __sub__(self, other: SparsePauliSum) -> SparsePauliSum:
        if not isinstance(other, SparsePauliSum):
            return NotImplemented
        return self + (-other)

    def __mul__(self, other: complex | float | int | SparsePauliSum) -> SparsePauliSum:
        if isinstance(other, SparsePauliSum):
            return self.compose(other)
        if isinstance(other, (int, float, complex, np.number)) and not isinstance(other, bool):
            return SparsePauliSum(
                self.num_qubits, self.x_masks, self.z_masks, self.coeffs * complex(other)
            )
        return NotImplemented

    def __rmul__(self, other: complex | float | int) -> SparsePauliSum:
        if isinstance(other, (int, float, complex, np.number)) and not isinstance(other, bool):
            return SparsePauliSum(
                self.num_qubits, self.x_masks, self.z_masks, complex(other) * self.coeffs
            )
        return NotImplemented

    def _empty_like(self) -> SparsePauliSum:
        mask_dtype = np.uint64 if self.num_qubits <= 64 else object
        return SparsePauliSum(
            self.num_qubits,
            np.empty(0, dtype=mask_dtype),
            np.empty(0, dtype=mask_dtype),
            np.empty(0, dtype=np.complex128),
        )

    def compose(self, other: SparsePauliSum, *, tol: float = 1e-15) -> SparsePauliSum:
        """Vectorized operator product ``self @ other`` using bit-packed symplectic algebra."""
        if not isinstance(other, SparsePauliSum):
            raise ValidationError("compose requires another SparsePauliSum.")
        if self.num_qubits != other.num_qubits:
            raise ValidationError("Cannot multiply SparsePauliSum instances of different widths.")
        if len(self) == 0 or len(other) == 0:
            return self._empty_like()
        xc, zc, phases = pauli_product_masks(
            self.x_masks[:, None],
            self.z_masks[:, None],
            other.x_masks[None, :],
            other.z_masks[None, :],
        )
        cs = (self.coeffs[:, None] * other.coeffs[None, :]) * phases
        mxs, mzs, mcs = _merge_pauli_arrays(
            xc.ravel(), zc.ravel(), cs.ravel(), self.num_qubits, tol=tol
        )
        return SparsePauliSum(self.num_qubits, mxs, mzs, mcs)

    def __matmul__(self, other: SparsePauliSum) -> SparsePauliSum:
        if not isinstance(other, SparsePauliSum):
            return NotImplemented
        return self.compose(other)

    def _symplectic_pairs(
        self, other: SparsePauliSum, *, want_odd: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.num_qubits <= 64:
            symp = (self.x_masks[:, None] & other.z_masks[None, :]) ^ (
                self.z_masks[:, None] & other.x_masks[None, :]
            )
            par = _popcount_u64(symp) & np.uint16(1)
            return np.nonzero(par) if want_odd else np.nonzero(par == 0)
        xs_a = self.x_masks.tolist()
        zs_a = self.z_masks.tolist()
        xs_b = other.x_masks.tolist()
        zs_b = other.z_masks.tolist()
        ai_l: list[int] = []
        bj_l: list[int] = []
        target = 1 if want_odd else 0
        for i, (xa, za) in enumerate(zip(xs_a, zs_a, strict=False)):
            for j, (xb, zb) in enumerate(zip(xs_b, zs_b, strict=False)):
                if (((xa & zb) ^ (za & xb)).bit_count() & 1) == target:
                    ai_l.append(i)
                    bj_l.append(j)
        return np.asarray(ai_l, dtype=np.intp), np.asarray(bj_l, dtype=np.intp)

    def commutator(self, other: SparsePauliSum, *, tol: float = 1e-15) -> SparsePauliSum:
        """Vectorized commutator ``[self, other] = self @ other - other @ self``."""
        if not isinstance(other, SparsePauliSum) or self.num_qubits != other.num_qubits:
            raise ValidationError("commutator requires a SparsePauliSum of matching width.")
        if len(self) == 0 or len(other) == 0:
            return self._empty_like()
        ai, bj = self._symplectic_pairs(other, want_odd=True)
        if len(ai) == 0:
            return self._empty_like()
        xc, zc, phases = pauli_product_masks(
            self.x_masks[ai], self.z_masks[ai], other.x_masks[bj], other.z_masks[bj]
        )
        cs = (2.0 * self.coeffs[ai] * other.coeffs[bj]) * phases
        mxs, mzs, mcs = _merge_pauli_arrays(xc, zc, cs, self.num_qubits, tol=tol)
        return SparsePauliSum(self.num_qubits, mxs, mzs, mcs)

    def anticommutator(self, other: SparsePauliSum, *, tol: float = 1e-15) -> SparsePauliSum:
        """Vectorized anticommutator ``{self, other} = self @ other + other @ self``."""
        if not isinstance(other, SparsePauliSum) or self.num_qubits != other.num_qubits:
            raise ValidationError("anticommutator requires a SparsePauliSum of matching width.")
        if len(self) == 0 or len(other) == 0:
            return self._empty_like()
        ai, bj = self._symplectic_pairs(other, want_odd=False)
        if len(ai) == 0:
            return self._empty_like()
        xc, zc, phases = pauli_product_masks(
            self.x_masks[ai], self.z_masks[ai], other.x_masks[bj], other.z_masks[bj]
        )
        cs = (2.0 * self.coeffs[ai] * other.coeffs[bj]) * phases
        mxs, mzs, mcs = _merge_pauli_arrays(xc, zc, cs, self.num_qubits, tol=tol)
        return SparsePauliSum(self.num_qubits, mxs, mzs, mcs)

    def commutation_matrix(self) -> np.ndarray:
        return pauli_commutation_matrix(self.x_masks, self.z_masks)

    def qwc_matrix(self) -> np.ndarray:
        return pauli_qwc_matrix(self.x_masks, self.z_masks)

    def group_commuting(
        self,
        *,
        mode: str = "qwc",
        strategy: str = "sorted_insertion",
    ) -> list[SparsePauliSum]:
        """Partition terms into commuting cliques using bit-packed compatibility checks."""
        index_groups = group_pauli_terms(self, mode=mode, strategy=strategy)
        return [
            SparsePauliSum(
                self.num_qubits,
                self.x_masks[grp],
                self.z_masks[grp],
                self.coeffs[grp],
            )
            for grp in index_groups
        ]

    def apply_to_statevector(self, statevector: np.ndarray) -> np.ndarray:
        """Matrix-free action ``H |psi>`` using bit-XOR permutation and fused diagonal Z-terms."""
        return apply_pauli_sum_to_statevector(self, statevector)

    def expectation_value(self, statevector: np.ndarray) -> complex | np.ndarray:
        """Matrix-free expectation ``<psi| H |psi>`` without constructing a 2^n x 2^n matrix."""
        return pauli_expectation_value(self, statevector)

    def to_dense_matrix(self) -> np.ndarray:
        """Materialize the exact 2^n x 2^n dense matrix (memory-budgeted)."""
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            self.num_qubits,
            exponent_scale=2,
            itemsize=16,
            copies=2,
            label="SparsePauliSum.to_dense_matrix",
        )
        dim = 1 << self.num_qubits
        eye = np.eye(dim, dtype=np.complex128)
        # Apply to each computational basis vector via batched matrix-free action
        return self.apply_to_statevector(eye).T


def group_pauli_terms(
    pauli_sum: SparsePauliSum | Hamiltonian | SparseHamiltonian | Sequence[str | PauliString],
    *,
    mode: str = "qwc",
    strategy: str = "sorted_insertion",
) -> list[list[int]]:
    """Partition Pauli terms into mutually commuting index cliques.

    Parameters
    ----------
    pauli_sum:
        ``SparsePauliSum``, ``Hamiltonian``, ``SparseHamiltonian``, or sequence of Pauli strings.
    mode:
        ``"qwc"`` (qubit-wise commuting) or ``"commuting"`` (general commuting).
    strategy:
        ``"sorted_insertion"`` (descending ``|coeff|``) or ``"lf"`` (largest-first degree order).

    Returns
    -------
    list[list[int]]
        Partition of ``range(M)`` into commuting cliques of term indices.
    """
    if mode not in ("qwc", "commuting"):
        raise ValidationError(f"mode must be 'qwc' or 'commuting'; got {mode!r}.")
    if strategy not in ("sorted_insertion", "lf"):
        raise ValidationError(f"strategy must be 'sorted_insertion' or 'lf'; got {strategy!r}.")

    if isinstance(pauli_sum, SparsePauliSum):
        sps = pauli_sum
    elif isinstance(pauli_sum, (Hamiltonian, SparseHamiltonian)):
        sps = SparsePauliSum.from_hamiltonian(pauli_sum)
    else:
        sps = SparsePauliSum.from_pauli_strings(pauli_sum)

    m = len(sps)
    if m == 0:
        return []
    if m == 1:
        return [[0]]

    xs = sps.x_masks
    zs = sps.z_masks
    abs_c = np.abs(sps.coeffs)

    if mode == "qwc" and strategy == "sorted_insertion":
        # O(M * G) bit-mask clique tracking without allocating an M x M matrix.
        order = np.argsort(-abs_c, kind="stable").tolist()
        if sps.num_qubits > 64 or xs.dtype == object:
            xs_l = [int(v) for v in xs.tolist()]
            zs_l = [int(v) for v in zs.tolist()]
            group_xl: list[int] = []
            group_zl: list[int] = []
            group_sl: list[int] = []
            groups = []
            for idx in order:
                xi = xs_l[idx]
                zi = zs_l[idx]
                si = xi | zi
                placed = False
                for g in range(len(groups)):
                    if ((group_sl[g] & si) & ((group_xl[g] ^ xi) | (group_zl[g] ^ zi))) == 0:
                        groups[g].append(idx)
                        group_xl[g] |= xi
                        group_zl[g] |= zi
                        group_sl[g] |= si
                        placed = True
                        break
                if not placed:
                    group_xl.append(xi)
                    group_zl.append(zi)
                    group_sl.append(si)
                    groups.append([idx])
            return groups
        supps = xs | zs
        group_x = np.empty(m, dtype=np.uint64)
        group_z = np.empty(m, dtype=np.uint64)
        group_s = np.empty(m, dtype=np.uint64)
        groups = []
        n_groups = 0
        for idx in order:
            xi = xs[idx]
            zi = zs[idx]
            si = supps[idx]
            if n_groups > 0:
                gx = group_x[:n_groups]
                gz = group_z[:n_groups]
                gs = group_s[:n_groups]
                conflict = (gs & si) & ((gx ^ xi) | (gz ^ zi))
                compat = conflict == _U64_ZERO
                if bool(compat.any()):
                    g = int(np.argmax(compat))
                    groups[g].append(idx)
                    group_x[g] |= xi
                    group_z[g] |= zi
                    group_s[g] |= si
                    continue
            group_x[n_groups] = xi
            group_z[n_groups] = zi
            group_s[n_groups] = si
            groups.append([idx])
            n_groups += 1
        return groups

    compat = pauli_qwc_matrix(xs, zs) if mode == "qwc" else pauli_commutation_matrix(xs, zs)
    if strategy == "sorted_insertion":
        order = np.argsort(-abs_c, kind="stable").tolist()
    else:
        # Largest-first (Welsh-Powell): order by descending conflict degree, tie-break by |coeff|
        degrees = np.sum(~compat, axis=1)
        order = np.lexsort((-abs_c, -degrees)).tolist()

    # Maintain per-group eligibility bitmask: eligible[g, j] is True iff term j commutes with all
    # current members of group g. Checking compatibility across all groups is a single slice lookup.
    eligible = np.ones((m, m), dtype=bool)
    groups = []
    n_groups = 0
    for idx in order:
        if n_groups > 0:
            col = eligible[:n_groups, idx]
            if bool(col.any()):
                g = int(np.argmax(col))
                groups[g].append(idx)
                eligible[g] &= compat[idx]
                continue
        eligible[n_groups] = compat[idx]
        groups.append([idx])
        n_groups += 1
    return groups


def _coerce_pauli_sum(
    pauli_sum: SparsePauliSum | Hamiltonian | SparseHamiltonian | PauliString | SparsePauliString,
) -> SparsePauliSum:
    if isinstance(pauli_sum, SparsePauliSum):
        return pauli_sum
    return SparsePauliSum.from_hamiltonian(pauli_sum)


def _diagonal_z_vector(
    z_sv: np.ndarray,
    coeffs: np.ndarray,
    num_qubits: int,
    dim: int,
    idx: np.ndarray,
) -> np.ndarray:
    """Evaluate sum_k c_k (-1)^popcount(idx & z_k) in a single fused vectorized pass."""
    if len(z_sv) > num_qubits:
        is_real = not bool(np.any(coeffs.imag))
        spec = np.zeros(dim, dtype=np.float64 if is_real else np.complex128)
        np.add.at(spec, z_sv, coeffs.real if is_real else coeffs)
        return fast_hadamard_transform(spec, normalize="none")

    is_real = not bool(np.any(coeffs.imag))
    diag = np.zeros(dim, dtype=np.float64 if is_real else np.complex128)
    for z_val, c_val in zip(
        z_sv.tolist(), (coeffs.real if is_real else coeffs).tolist(), strict=False
    ):
        if z_val == 0:
            diag += c_val
        else:
            parity = _popcount_u64(idx & np.uint64(z_val)) & np.uint16(1)
            diag += np.where(parity == 0, c_val, -c_val)
    return diag


def apply_pauli_sum_to_statevector(
    pauli_sum: SparsePauliSum | Hamiltonian | SparseHamiltonian | PauliString | SparsePauliString,
    statevector: np.ndarray,
) -> np.ndarray:
    """Apply a Pauli sum to a 1D ``(2^n,)`` or batched 2D ``(B, 2^n)`` statevector matrix-free."""
    sps = _coerce_pauli_sum(pauli_sum)
    psi = np.asarray(statevector, dtype=np.complex128)
    if psi.ndim not in (1, 2):
        raise ValidationError(f"statevector must be 1D or 2D; got ndim={psi.ndim}.")
    n = sps.num_qubits
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n,
        exponent_scale=1,
        itemsize=16,
        copies=2,
        label="apply_pauli_sum_to_statevector",
    )
    dim = 1 << n
    if psi.shape[-1] != dim:
        raise ValidationError(
            f"statevector last dimension {psi.shape[-1]} does not match 2^{n} = {dim}."
        )
    out = np.zeros_like(psi)
    if len(sps) == 0:
        return out

    idx = np.arange(dim, dtype=np.uint64)
    x_sv = _bit_reverse_u64(sps.x_masks, n)
    z_sv = _bit_reverse_u64(sps.z_masks, n)
    cs = sps.coeffs

    # 1. Fused diagonal Z-terms (x == 0)
    diag_mask = x_sv == _U64_ZERO
    if bool(diag_mask.any()):
        diag_vec = _diagonal_z_vector(z_sv[diag_mask], cs[diag_mask], n, dim, idx)
        out += psi * diag_vec

    # 2. Non-diagonal terms grouped by identical x_mask (single permutation per unique x_mask)
    off_mask = ~diag_mask
    if bool(off_mask.any()):
        ox = x_sv[off_mask]
        oz = z_sv[off_mask]
        oc = cs[off_mask]
        y_counts = _popcount_u64(ox & oz) & np.uint16(3)
        # (-i)^{y_count} * c
        eff_c = oc * _CONJ_PHASE_POWERS[y_counts]

        order = np.argsort(ox, kind="quicksort")
        sox = ox[order]
        soz = oz[order]
        sec = eff_c[order]
        is_new = np.empty(len(sox), dtype=bool)
        is_new[0] = True
        is_new[1:] = sox[1:] != sox[:-1]
        starts = np.flatnonzero(is_new)
        ends = np.append(starts[1:], len(sox))

        for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
            x_val = int(sox[s_idx])
            perm = idx ^ np.uint64(x_val)
            psi_perm = psi[..., perm]
            if e_idx - s_idx == 1:
                z_val = int(soz[s_idx])
                c_val = sec[s_idx]
                if z_val == 0:
                    out += c_val * psi_perm
                else:
                    parity = _popcount_u64(idx & np.uint64(z_val)) & np.uint16(1)
                    phase = np.where(parity == 0, c_val, -c_val)
                    out += psi_perm * phase
            else:
                phase = _diagonal_z_vector(soz[s_idx:e_idx], sec[s_idx:e_idx], n, dim, idx)
                out += psi_perm * phase

    return out


def pauli_expectation_value(
    pauli_sum: SparsePauliSum | Hamiltonian | SparseHamiltonian | PauliString | SparsePauliString,
    statevector: np.ndarray,
) -> complex | np.ndarray:
    """Compute exact matrix-free expectation ``<psi| H |psi>`` for 1D or batched 2D statevectors."""
    sps = _coerce_pauli_sum(pauli_sum)
    psi = np.asarray(statevector, dtype=np.complex128)
    if psi.ndim not in (1, 2):
        raise ValidationError(f"statevector must be 1D or 2D; got ndim={psi.ndim}.")
    n = sps.num_qubits
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n,
        exponent_scale=1,
        itemsize=16,
        copies=2,
        label="pauli_expectation_value",
    )
    dim = 1 << n
    if psi.shape[-1] != dim:
        raise ValidationError(
            f"statevector last dimension {psi.shape[-1]} does not match 2^{n} = {dim}."
        )
    batched = psi.ndim == 2
    if len(sps) == 0:
        return np.zeros(psi.shape[0], dtype=np.complex128) if batched else 0.0j

    idx = np.arange(dim, dtype=np.uint64)
    x_sv = _bit_reverse_u64(sps.x_masks, n)
    z_sv = _bit_reverse_u64(sps.z_masks, n)
    cs = sps.coeffs

    total = np.zeros(psi.shape[0], dtype=np.complex128) if batched else 0.0 + 0.0j

    # 1. Fused diagonal Z-terms via probability vector (and FWHT for dense Z-sums)
    diag_mask = x_sv == _U64_ZERO
    if bool(diag_mask.any()):
        probs = psi.real * psi.real + psi.imag * psi.imag
        z_diag = z_sv[diag_mask]
        c_diag = cs[diag_mask]
        if len(z_diag) > n:
            wht = fast_hadamard_transform(probs, normalize="none")
            total = total + (wht[..., z_diag] @ c_diag)
        else:
            diag_vec = _diagonal_z_vector(z_diag, c_diag, n, dim, idx)
            total = total + (probs @ diag_vec)

    # 2. Non-diagonal terms grouped by identical x_mask
    off_mask = ~diag_mask
    if bool(off_mask.any()):
        ox = x_sv[off_mask]
        oz = z_sv[off_mask]
        oc = cs[off_mask]
        y_counts = _popcount_u64(ox & oz) & np.uint16(3)
        eff_c = oc * _CONJ_PHASE_POWERS[y_counts]
        psi_conj = np.conj(psi)

        order = np.argsort(ox, kind="quicksort")
        sox = ox[order]
        soz = oz[order]
        sec = eff_c[order]
        is_new = np.empty(len(sox), dtype=bool)
        is_new[0] = True
        is_new[1:] = sox[1:] != sox[:-1]
        starts = np.flatnonzero(is_new)
        ends = np.append(starts[1:], len(sox))

        for s_idx, e_idx in zip(starts.tolist(), ends.tolist(), strict=False):
            x_val = int(sox[s_idx])
            cross = psi_conj * psi[..., idx ^ np.uint64(x_val)]
            group_len = e_idx - s_idx
            if group_len > n:
                wht_c = fast_hadamard_transform(cross, normalize="none")
                total = total + (wht_c[..., soz[s_idx:e_idx]] @ sec[s_idx:e_idx])
            elif group_len == 1:
                z_val = int(soz[s_idx])
                c_val = sec[s_idx]
                if z_val == 0:
                    total = total + c_val * np.sum(cross, axis=-1)
                else:
                    parity = _popcount_u64(idx & np.uint64(z_val)) & np.uint16(1)
                    signed = np.where(parity == 0, 1.0, -1.0)
                    total = total + c_val * (cross @ signed)
            else:
                phase = _diagonal_z_vector(soz[s_idx:e_idx], sec[s_idx:e_idx], n, dim, idx)
                total = total + (cross @ phase)

    return total if batched else complex(total)
