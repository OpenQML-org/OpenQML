"""Unified cross-framework error mitigation pipeline: Adaptive ZNE, Sparse Pauli-Lindblad PEC,
Ridge CDR, Matrix-Free M3 Readout Mitigation, and Vectorized Pauli Twirling.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import numpy as np

from .._math import as_ir_circuit as _to_ir
from ..compute.kernel import get_compute_kernel
from ..errors import NumericalError, ResourceError, ValidationError, _as_tuple
from ..ir.core import CHANNEL_GATES, UNITARY_GATES, Circuit, Operation, integer
from ..ir.observables import Hamiltonian, PauliString, SparsePauliString, _pauli_terms
from ..ir.parameters import Expression, real
from ..runtime._dependencies import scipy_tolerance
from .dense import expectation as exact_expectation
from .density import density_matrix

_CONTROL_FLOW_OPS = frozenset(
    {
        "if_else",
        "while_loop",
        "break_loop",
        "continue_loop",
        "classical_set",
        "index_error",
    }
)

_SELF_INVERSE_GATES = frozenset(
    {"id", "x", "y", "z", "h", "cx", "cy", "cz", "swap", "ch", "ccx", "cswap"}
)
_ADJOINT_GATES = {
    "s": "sdg",
    "sdg": "s",
    "t": "tdg",
    "tdg": "t",
    "sx": "sxdg",
    "sxdg": "sx",
}
_ROTATION_GATES = frozenset({"rx", "ry", "rz", "p", "rxx", "ryy", "rzz", "crx", "cry", "crz", "cp"})

_PAULI_CODES = ("i", "x", "y", "z")
_PAULI_STR_TO_CODE = {"i": 0, "x": 1, "y": 2, "z": 3}


# Precomputed 2-qubit Clifford Pauli-twirling conjugation tables:
# table[p0, p1] = (q0, q1) such that (Q0 x Q1) G (P0 x P1) = e^{i phi} G.
# Codes: 0=I, 1=X, 2=Y, 3=Z.
def _build_twirl_tables() -> dict[str, np.ndarray]:
    # Generators on (p0, p1): (X,I), (Z,I), (I,X), (I,Z)
    def _from_generators(
        xi: tuple[int, int],
        zi: tuple[int, int],
        ix: tuple[int, int],
        iz: tuple[int, int],
    ) -> np.ndarray:
        tbl = np.zeros((4, 4, 2), dtype=np.int8)
        for p0 in range(4):
            for p1 in range(4):
                # Decompose p in {0,1,2,3} into x-bit and z-bit:
                # 0(I): (0,0), 1(X): (1,0), 2(Y): (1,1), 3(Z): (0,1)
                x0 = 1 if p0 in (1, 2) else 0
                z0 = 1 if p0 in (2, 3) else 0
                x1 = 1 if p1 in (1, 2) else 0
                z1 = 1 if p1 in (2, 3) else 0
                q0 = 0
                q1 = 0
                if x0:
                    q0 ^= xi[0]
                    q1 ^= xi[1]
                if z0:
                    q0 ^= zi[0]
                    q1 ^= zi[1]
                if x1:
                    q0 ^= ix[0]
                    q1 ^= ix[1]
                if z1:
                    q0 ^= iz[0]
                    q1 ^= iz[1]
                tbl[p0, p1, 0] = q0
                tbl[p0, p1, 1] = q1
        return tbl

    return {
        "cx": _from_generators((1, 1), (3, 0), (0, 1), (3, 3)),
        "cz": _from_generators((1, 3), (3, 0), (3, 1), (0, 3)),
        "cy": _from_generators((1, 2), (3, 0), (3, 1), (3, 3)),
        "swap": _from_generators((0, 1), (0, 3), (1, 0), (3, 0)),
    }


_TWIRL_TABLES = _build_twirl_tables()


def _z_sign_vector(z_mask: int, n_qubits: int) -> np.ndarray:
    """Return length-2^n vector of (-1)^{popcount(x & z_mask)} in O(2^n) time."""
    signs = np.ones(1, dtype=np.float64)
    for q in range(n_qubits):
        if z_mask & (1 << q):
            signs = np.concatenate((signs, -signs))
        else:
            signs = np.concatenate((signs, signs))
    return signs


def _compile_pauli_observable(
    observable: PauliString | Hamiltonian, n_qubits: int
) -> tuple[np.ndarray | None, list[tuple[complex, np.ndarray, np.ndarray, np.ndarray]]]:
    """Compile a PauliString or Hamiltonian into fast O(2^n) trace evaluators."""
    terms = (observable,) if isinstance(observable, PauliString) else observable.terms
    dim = 1 << n_qubits
    diag_weights: np.ndarray | None = None
    offdiag_terms: list[tuple[complex, np.ndarray, np.ndarray, np.ndarray]] = []
    row_idx: np.ndarray | None = None

    for term in terms:
        coeff = complex(term.coefficient)
        if coeff == 0.0:
            continue
        x_mask = 0
        z_mask = 0
        n_y = 0
        for q, ch in enumerate(term.paulis):
            bit = 1 << (n_qubits - 1 - q)
            if ch == "X":
                x_mask |= bit
            elif ch == "Y":
                x_mask |= bit
                z_mask |= bit
                n_y += 1
            elif ch == "Z":
                z_mask |= bit
        if x_mask == 0:
            vec = _z_sign_vector(z_mask, n_qubits) * float(np.real(coeff))
            if diag_weights is None:
                diag_weights = vec
            else:
                diag_weights += vec
        else:
            if row_idx is None:
                row_idx = np.arange(dim, dtype=np.intp)
            col_idx = row_idx ^ x_mask
            y_phase = (1.0, 1.0j, -1.0, -1.0j)[n_y & 3]
            signs = _z_sign_vector(z_mask, n_qubits)
            offdiag_terms.append((coeff * y_phase, row_idx, col_idx, signs))

    return diag_weights, offdiag_terms


def _eval_compiled_pauli_trace(
    rho: np.ndarray,
    compiled: tuple[np.ndarray | None, list[tuple[complex, np.ndarray, np.ndarray, np.ndarray]]],
) -> float:
    """Compute Re(Tr(rho @ O)) in O(|terms| * 2^n) without forming O."""
    diag_weights, offdiag_terms = compiled
    total = 0.0
    if diag_weights is not None:
        total += float(np.dot(np.real(np.diag(rho)), diag_weights))
    for scale, row_idx, col_idx, signs in offdiag_terms:
        total += float(np.real(scale * np.dot(rho[row_idx, col_idx], signs)))
    return total


def _circuit_cache_key(circuit: Circuit) -> tuple[Any, ...] | None:
    """Return a hashable structural key for a circuit, or None if unhashable."""
    op_keys: list[tuple[Any, ...]] = []
    for op in circuit.operations:
        if op.matrix is not None or op.kraus is not None or op.condition is not None or op.blocks:
            return None
        op_keys.append((op.name, op.qubits, op.params, op.clbits))
    virtual_indices = getattr(circuit, "_pec_virtual_op_indices", ())
    return (
        circuit.num_qubits,
        circuit.num_clbits,
        circuit.global_phase,
        tuple(op_keys),
        virtual_indices,
    )


def _invert_operation(op: Operation, num_qubits: int) -> tuple[Operation, ...]:
    """Invert a single unitary Operation without allocating a temporary Circuit when possible."""
    if op.condition is None and not op.blocks:
        name = op.name
        if name in _SELF_INVERSE_GATES:
            return (op,)
        if name in _ADJOINT_GATES:
            return (replace(op, name=_ADJOINT_GATES[name]),)
        if name in _ROTATION_GATES:
            return (replace(op, params=tuple(-p for p in op.params)),)
        if name == "unitary" and op.matrix is not None:
            return (replace(op, matrix=np.asarray(op.matrix).conj().T),)
    return Circuit(num_qubits, operations=(op,)).inverse().operations


def _is_diagonal_observable(observable: PauliString | Hamiltonian) -> bool:
    if isinstance(observable, PauliString):
        terms = (observable,)
    elif isinstance(observable, Hamiltonian):
        terms = observable.terms
    else:
        raise ValidationError(
            f"observable must be a PauliString or Hamiltonian; got {type(observable).__name__}."
        )
    return all(ch in {"I", "Z"} for term in terms for ch in term.paulis)


def _validate_circuit_ops(
    circuit: Circuit,
    *,
    label: str,
    observable: PauliString | Hamiltonian | None = None,
    reject_mid_measure: bool = True,
) -> None:
    seen_measure = False
    for op in circuit.operations:
        if op.name == "reset":
            raise ValidationError(f"{label} does not support non-unitary 'reset' operations.")
        if op.condition is not None or op.blocks or op.name in _CONTROL_FLOW_OPS:
            raise ValidationError(
                f"{label} does not support mid-circuit control flow or classical "
                f"operation {op.name!r}."
            )
        if reject_mid_measure:
            if op.name == "measure":
                seen_measure = True
            elif seen_measure and op.name != "barrier":
                raise ValidationError(f"{label} does not support mid-circuit 'measure' operations.")
    if (
        reject_mid_measure
        and seen_measure
        and observable is not None
        and not _is_diagonal_observable(observable)
    ):
        raise ValidationError(
            f"{label} cannot strip terminal 'measure' operations for non-diagonal observable "
            "(only I/Z observables are preserved under Z-basis measurement)."
        )


class MitigationExecutor(Protocol):
    """Backend-agnostic expectation executor for cross-framework error mitigation."""

    def run_expectation(
        self,
        circuits: Sequence[Circuit],
        observable: PauliString | Hamiltonian,
        *,
        shots: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (means, std_errors) of shape (len(circuits),)."""


class NoisyDensityExecutor:
    """Built-in local depolarizing noisy executor for benchmarking and testing mitigation."""

    def __init__(
        self,
        *,
        single_qubit_error: float = 0.002,
        two_qubit_error: float = 0.01,
        seed: int | None = None,
    ) -> None:
        for label, val in (
            ("single_qubit_error", single_qubit_error),
            ("two_qubit_error", two_qubit_error),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
                or not (0.0 <= float(val) <= 1.0)
            ):
                raise ValidationError(f"{label} must be a finite real number in [0, 1].")
        self.single_qubit_error = float(single_qubit_error)
        self.two_qubit_error = float(two_qubit_error)
        self.rng = np.random.default_rng(seed)
        self._rng_lock = threading.Lock()

    def _inject_noise(self, circuit: Circuit) -> Circuit:
        ops_out: list[Operation] = []
        virtual_indices = getattr(circuit, "_pec_virtual_op_indices", ())
        p1 = self.single_qubit_error
        p2 = self.two_qubit_error
        skip_names = {"barrier", "measure", "reset", "id"}
        for idx, op in enumerate(circuit.operations):
            if op.condition is not None or op.blocks or op.name in _CONTROL_FLOW_OPS:
                raise ValidationError(
                    f"NoisyDensityExecutor does not support control flow or classical "
                    f"operation {op.name!r}."
                )
            ops_out.append(op)
            if idx in virtual_indices or op.name in skip_names or op.name in CHANNEL_GATES:
                continue
            nq = len(op.qubits)
            if nq == 1 and p1 > 0.0:
                ops_out.append(Operation("depolarizing", (op.qubits[0],), (p1,)))
            elif nq >= 2 and p2 > 0.0:
                # Independent local depolarizing on each participating qubit of a multi-qubit gate
                for q in op.qubits:
                    ops_out.append(Operation("depolarizing", (q,), (p2,)))
        return Circuit(
            circuit.num_qubits,
            operations=tuple(ops_out),
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )

    def _obs_matrix(self, observable: PauliString | Hamiltonian, n: int) -> np.ndarray:
        mats = {
            "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
            "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
            "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
            "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
        }
        terms = (observable,) if isinstance(observable, PauliString) else observable.terms
        d = 1 << n
        total = np.zeros((d, d), dtype=np.complex128)
        for term in terms:
            m = mats[term.paulis[0]]
            for ch in term.paulis[1:]:
                m = np.kron(m, mats[ch])
            total += term.coefficient * m
        return total

    def _obs_spectral_bound(
        self,
        observable: PauliString | Hamiltonian,
        n: int,
        compiled: tuple[
            np.ndarray | None, list[tuple[complex, np.ndarray, np.ndarray, np.ndarray]]
        ],
    ) -> float:
        if isinstance(observable, PauliString):
            return abs(float(observable.coefficient))
        diag_weights, offdiag_terms = compiled
        if not offdiag_terms:
            return float(np.max(np.abs(diag_weights))) if diag_weights is not None else 0.0
        return float(np.linalg.norm(self._obs_matrix(observable, n), ord=2))

    def run_expectation(
        self,
        circuits: Sequence[Circuit],
        observable: PauliString | Hamiltonian,
        *,
        shots: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if shots is not None:
            if (
                isinstance(shots, bool)
                or not isinstance(shots, (int, np.integer))
                or int(shots) < 1
            ):
                raise ValidationError("shots must be a positive integer or None.")
            shots = int(shots)
        num_circuits = len(circuits)
        means = np.empty(num_circuits, dtype=np.float64)
        ses = np.empty(num_circuits, dtype=np.float64)
        if num_circuits == 0:
            return means, ses

        n_qubits = circuits[0].num_qubits
        compiled = _compile_pauli_observable(observable, n_qubits)
        obs_bound: float | None = (
            self._obs_spectral_bound(observable, n_qubits, compiled)
            if shots is not None and shots > 0
            else None
        )
        val_cache: dict[tuple[Any, ...], float] = {}

        for idx, c in enumerate(circuits):
            if c.num_qubits != n_qubits:
                n_qubits = c.num_qubits
                compiled = _compile_pauli_observable(observable, n_qubits)
                if shots is not None and shots > 0:
                    obs_bound = self._obs_spectral_bound(observable, n_qubits, compiled)
            key = _circuit_cache_key(c)
            if key is not None and key in val_cache:
                val = val_cache[key]
            else:
                rho = np.asarray(density_matrix(self._inject_noise(c)), dtype=np.complex128)
                val = _eval_compiled_pauli_trace(rho, compiled)
                if key is not None:
                    val_cache[key] = val

            if shots is not None and shots > 0 and obs_bound is not None:
                var = max(obs_bound * obs_bound - val * val, 1e-6) / shots
                se = math.sqrt(var)
                with self._rng_lock:
                    noise_sample = float(self.rng.normal(0.0, se))
                val = float(np.clip(val + noise_sample, -obs_bound, obs_bound))
                ses[idx] = se
            else:
                ses[idx] = 0.0
            means[idx] = val
        return means, ses


@dataclass(frozen=True)
class MitigationResult:
    """Unified output of ZNE, PEC, or CDR error mitigation."""

    value: float
    std_error: float
    unmitigated_value: float
    sampling_overhead: float
    method: str
    diagnostics: dict[str, Any]


def _validate_mitigation_inputs(
    circuit: Circuit,
    observable: PauliString | Hamiltonian,
    shots: int | None,
    *,
    label: str,
    allow_parameters: bool = False,
) -> None:
    if circuit.parameters and not allow_parameters:
        raise ValidationError(f"{label} requires a bound circuit (no free parameters).")
    if shots is not None:
        if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or int(shots) < 1:
            raise ValidationError("shots must be a positive integer or None.")
    if isinstance(observable, PauliString):
        if len(observable.paulis) != circuit.num_qubits:
            raise ValidationError(
                f"Observable length {len(observable.paulis)} != circuit num_qubits="
                f"{circuit.num_qubits}."
            )
    elif isinstance(observable, Hamiltonian):
        for term in observable.terms:
            if len(term.paulis) != circuit.num_qubits:
                raise ValidationError(
                    f"Hamiltonian term length {len(term.paulis)} != circuit "
                    f"num_qubits={circuit.num_qubits}."
                )
    else:
        raise ValidationError(f"Unsupported observable type {type(observable).__name__}.")


def _validate_executor_output(
    vals: Any,
    ses: Any,
    expected_len: int,
    *,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        vals_arr = np.asarray(vals, dtype=np.float64)
        ses_arr = np.asarray(ses, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{label} executor must return real numeric arrays.") from exc
    if vals_arr.shape != (expected_len,) or ses_arr.shape != (expected_len,):
        raise ValidationError(
            f"{label} executor returned shapes {vals_arr.shape} and {ses_arr.shape}; "
            f"expected ({expected_len},)."
        )
    if not np.isfinite(vals_arr).all() or not np.isfinite(ses_arr).all():
        raise ValidationError(
            f"{label} executor returned non-finite expectation values or standard errors."
        )
    if np.any(ses_arr < 0.0):
        raise ValidationError(f"{label} executor returned negative standard errors.")
    return vals_arr, ses_arr


def _parse_unitary_blocks(
    circuit: Circuit,
) -> tuple[list[Operation], list[Operation], list[tuple[Operation, list[Operation]]]]:
    ops = [op for op in circuit.operations if op.name not in {"barrier", "measure"}]
    leading_channels: list[Operation] = []
    unitary_blocks: list[tuple[Operation, list[Operation]]] = []
    for op in ops:
        if op.name in CHANNEL_GATES:
            if unitary_blocks:
                unitary_blocks[-1][1].append(op)
            else:
                leading_channels.append(op)
        else:
            unitary_blocks.append((op, []))
    return ops, leading_channels, unitary_blocks


def _fold_from_parsed(
    num_qubits: int,
    num_clbits: int,
    global_phase: Any,
    ops: list[Operation],
    leading_channels: list[Operation],
    unitary_blocks: list[tuple[Operation, list[Operation]]],
    inv_cache: list[tuple[Operation, ...] | None],
    scale_factor: float,
    strategy: Literal["global", "local_left", "local_random"],
    seed: int | None,
) -> tuple[Circuit, float]:
    d = len(unitary_blocks)
    if d == 0 or abs(scale_factor - 1.0) < 1e-9:
        cleaned = Circuit(
            num_qubits,
            operations=tuple(ops),
            num_clbits=num_clbits,
            global_phase=global_phase,
        )
        return cleaned, 1.0

    k = int(math.floor(d * (scale_factor - 1.0) / 2.0 + 0.5))
    n_full, s = divmod(k, d)
    eff_scale = 1.0 + (2.0 * k) / d

    def _get_inv(idx: int) -> tuple[Operation, ...]:
        cached = inv_cache[idx]
        if cached is None:
            cached = _invert_operation(unitary_blocks[idx][0], num_qubits)
            inv_cache[idx] = cached
        return cached

    if strategy == "global":
        out_ops: list[Operation] = list(ops)
        if n_full > 0:
            full_cycle: list[Operation] = []
            for idx in range(d - 1, -1, -1):
                _, ch_ops = unitary_blocks[idx]
                full_cycle.extend(_get_inv(idx))
                if ch_ops:
                    full_cycle.extend(ch_ops)
            for u_op, ch_ops in unitary_blocks:
                full_cycle.append(u_op)
                if ch_ops:
                    full_cycle.extend(ch_ops)
            for _ in range(n_full):
                out_ops.extend(full_cycle)
        if s > 0:
            for idx in range(s - 1, -1, -1):
                _, ch_ops = unitary_blocks[idx]
                out_ops.extend(_get_inv(idx))
                if ch_ops:
                    out_ops.extend(ch_ops)
            for idx in range(s):
                u_op, ch_ops = unitary_blocks[idx]
                out_ops.append(u_op)
                if ch_ops:
                    out_ops.extend(ch_ops)
        return (
            Circuit(
                num_qubits,
                operations=tuple(out_ops),
                num_clbits=num_clbits,
                global_phase=global_phase,
            ),
            eff_scale,
        )

    # Local gate folding
    if strategy == "local_left":
        chosen = set(range(s))
    else:
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(d, size=s, replace=False).tolist())

    out_ops = list(leading_channels)
    for idx, (u_op, ch_ops) in enumerate(unitary_blocks):
        folds = n_full + (1 if idx in chosen else 0)
        out_ops.append(u_op)
        if ch_ops:
            out_ops.extend(ch_ops)
        if folds > 0:
            inv_ops = _get_inv(idx)
            if not ch_ops:
                pair = (*inv_ops, u_op)
                for _ in range(folds):
                    out_ops.extend(pair)
            else:
                pair_list = [*inv_ops, *ch_ops, u_op, *ch_ops]
                for _ in range(folds):
                    out_ops.extend(pair_list)
    return (
        Circuit(
            num_qubits,
            operations=tuple(out_ops),
            num_clbits=num_clbits,
            global_phase=global_phase,
        ),
        eff_scale,
    )


def fold_circuit_unitary(
    circuit: Circuit,
    scale_factor: float,
    *,
    strategy: Literal["global", "local_left", "local_random"] = "local_left",
    seed: int | None = None,
) -> tuple[Circuit, float]:
    """Continuous unitary folding U -> U (U^dag U)^n (L_s^dag L_s) achieving effective scale
    lambda.
    """
    if (
        isinstance(scale_factor, bool)
        or not isinstance(scale_factor, (int, float, np.number))
        or not math.isfinite(float(scale_factor))
        or float(scale_factor) < 1.0
    ):
        raise ValidationError("scale_factor must be finite and >= 1.0.")
    if strategy not in ("global", "local_left", "local_random"):
        raise ValidationError("strategy must be 'global', 'local_left', or 'local_random'.")
    _validate_circuit_ops(circuit, label="fold_circuit_unitary")
    ops, leading_channels, unitary_blocks = _parse_unitary_blocks(circuit)
    inv_cache: list[tuple[Operation, ...] | None] = [None] * len(unitary_blocks)
    return _fold_from_parsed(
        circuit.num_qubits,
        circuit.num_clbits,
        circuit.global_phase,
        ops,
        leading_channels,
        unitary_blocks,
        inv_cache,
        float(scale_factor),
        strategy,
        seed,
    )


def mitigate_zne(
    program: Any,
    observable: PauliString | Hamiltonian,
    executor: MitigationExecutor,
    *,
    scale_factors: Sequence[float] = (1.0, 2.0, 3.0),
    folding: Literal["global", "local_left", "local_random"] = "local_left",
    extrapolator: Literal["richardson", "exponential", "linear"] = "richardson",
    shots: int | None = None,
    seed: int | None = None,
) -> MitigationResult:
    """Zero-Noise Extrapolation (ZNE) with continuous folding and barycentric
    Richardson/exponential fit.
    """
    circuit = _to_ir(program)
    _validate_mitigation_inputs(circuit, observable, shots, label="mitigate_zne")
    _validate_circuit_ops(circuit, label="mitigate_zne", observable=observable)
    templates, eff_scales, reference_index = _prepare_zne(
        circuit, scale_factors, folding, extrapolator, seed
    )
    count = len(eff_scales)
    raw_vals, raw_ses = executor.run_expectation(templates[:count], observable, shots=shots)
    vals, ses = _validate_executor_output(raw_vals, raw_ses, count, label="mitigate_zne")
    if reference_index == count:
        raw_u, raw_u_se = executor.run_expectation(templates[count:], observable, shots=shots)
        u_vals, _ = _validate_executor_output(raw_u, raw_u_se, 1, label="mitigate_zne")
        unmit = float(u_vals[0])
    else:
        unmit = float(vals[reference_index])
    return _finish_zne(observable, extrapolator, eff_scales, vals, ses, unmit)


def mitigate_zne_batch(
    program: Any,
    observable: PauliString | Hamiltonian,
    executor: MitigationExecutor,
    bindings: Sequence[Mapping[str, float]],
    *,
    scale_factors: Sequence[float] = (1.0, 2.0, 3.0),
    folding: Literal["global", "local_left", "local_random"] = "local_left",
    extrapolator: Literal["richardson", "exponential", "linear"] = "richardson",
    shots: int | None = None,
    seed: int | None = None,
    batch_size: int = 32,
) -> tuple[MitigationResult, ...]:
    """Fold a symbolic circuit once and evaluate bounded batches of parameter rows.

    The executor receives bound circuits in row-major order. Random local folding
    uses the same selected gate positions for every row, so parameter comparisons
    are not confounded by changes to the folding topology. Each row is fitted
    independently, including its own shot uncertainty.
    """
    circuit = _to_ir(program)
    _validate_mitigation_inputs(
        circuit, observable, shots, label="mitigate_zne_batch", allow_parameters=True
    )
    _validate_circuit_ops(circuit, label="mitigate_zne_batch", observable=observable)
    integer(batch_size, "batch_size", 1)
    rows = _as_tuple(bindings, "bindings")
    templates, eff_scales, reference_index = _prepare_zne(
        circuit, scale_factors, folding, extrapolator, seed
    )
    count = len(eff_scales)
    width = len(templates)
    names = [template.parameters for template in templates]
    results = []
    for start in range(0, len(rows), batch_size):
        group = rows[start : start + batch_size]
        jobs = []
        for row in group:
            # Validate against the source, even if a transformation eliminated a parameter.
            circuit.bind(row)
            jobs.extend(
                template.bind({name: row[name] for name in params})
                for template, params in zip(templates, names, strict=True)
            )
        raw_vals, raw_ses = executor.run_expectation(jobs, observable, shots=shots)
        vals, ses = _validate_executor_output(
            raw_vals, raw_ses, len(jobs), label="mitigate_zne_batch"
        )
        for v, se in zip(vals.reshape(-1, width), ses.reshape(-1, width), strict=True):
            results.append(
                _finish_zne(
                    observable,
                    extrapolator,
                    eff_scales,
                    v[:count],
                    se[:count],
                    float(v[reference_index]),
                )
            )
    return tuple(results)


def _prepare_zne(circuit, scale_factors, folding, extrapolator, seed):
    if extrapolator not in ("richardson", "exponential", "linear"):
        raise ValidationError("extrapolator must be 'richardson', 'exponential', or 'linear'.")
    if folding not in ("global", "local_left", "local_random"):
        raise ValidationError("folding must be 'global', 'local_left', or 'local_random'.")
    scales_raw = list(scale_factors)
    if len(scales_raw) < 2:
        raise ValidationError("scale_factors must have at least 2 distinct values >= 1.0.")
    scales: list[float] = []
    for s in scales_raw:
        if (
            isinstance(s, bool)
            or not isinstance(s, (int, float, np.number))
            or not math.isfinite(float(s))
            or float(s) < 1.0
        ):
            raise ValidationError("scale_factors must contain finite values >= 1.0.")
        scales.append(float(s))
    if max(scales) - min(scales) < 1e-12:
        raise ValidationError("scale_factors must have at least 2 distinct values >= 1.0.")

    ops, leading_channels, unitary_blocks = _parse_unitary_blocks(circuit)
    d_unitary = len(unitary_blocks)
    if d_unitary == 0:
        cleaned = Circuit(
            circuit.num_qubits,
            operations=tuple(ops),
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )
        return [cleaned], (1.0,), 0

    inv_cache: list[tuple[Operation, ...] | None] = [None] * d_unitary
    folded_circuits: list[Circuit] = []
    eff_scales: list[float] = []
    seen_req_scales: list[float] = []
    used_ks: set[int] = set()
    for i, sf in enumerate(scales):
        req_is_dup = any(abs(sf - prev) < 1e-12 for prev in seen_req_scales)
        target_sf = sf
        k_cand = 0 if abs(sf - 1.0) < 1e-9 else int(math.floor(d_unitary * (sf - 1.0) / 2.0 + 0.5))
        if not req_is_dup and k_cand in used_ks:
            while k_cand in used_ks:
                k_cand += 1
            target_sf = 1.0 + (2.0 * k_cand) / d_unitary
        used_ks.add(k_cand)
        seen_req_scales.append(sf)
        fc, es = _fold_from_parsed(
            circuit.num_qubits,
            circuit.num_clbits,
            circuit.global_phase,
            ops,
            leading_channels,
            unitary_blocks,
            inv_cache,
            target_sf,
            folding,
            None if seed is None else seed + i,
        )
        folded_circuits.append(fc)
        eff_scales.append(es)

    idx_unit = int(np.argmin(np.abs(np.asarray(eff_scales) - 1.0)))
    if abs(eff_scales[idx_unit] - 1.0) > 1e-6:
        idx_unit = len(folded_circuits)
        folded_circuits.append(circuit)
    return folded_circuits, tuple(eff_scales), idx_unit


def _finish_zne(observable, extrapolator, eff_scales, vals, ses, unmit):
    if len(eff_scales) == 1:
        return MitigationResult(
            value=unmit,
            std_error=float(ses[0]),
            unmitigated_value=unmit,
            sampling_overhead=1.0,
            method=f"zne_{extrapolator}",
            diagnostics={
                "effective_scales": (1.0,),
                "raw_values": vals.tolist(),
                "unclamped_value": unmit,
            },
        )
    lam = np.asarray(eff_scales, dtype=np.float64)
    if extrapolator == "linear":
        if np.ptp(lam) < 1e-12:
            raise ValidationError(
                "Effective scale factors must contain at least 2 distinct values for linear ZNE."
            )
        # Weighted linear regression E(lambda) = a + b * lambda
        w = 1.0 / np.maximum(ses * ses, 1e-12)
        s00 = float(np.sum(w))
        s01 = float(np.dot(w, lam))
        s11 = float(np.dot(w, lam * lam))
        det = s00 * s11 - s01 * s01
        if abs(det) > 0.0:
            w0_lin = (s11 * w - s01 * (w * lam)) / det
            val0 = float(np.dot(w0_lin, vals))
        else:
            X = np.column_stack([np.ones_like(lam), lam])
            XtW = X.T * w
            proj = np.linalg.pinv(XtW @ X) @ XtW
            w0_lin = proj[0]
            val0 = float(np.dot(w0_lin, vals))
        se0 = float(math.sqrt(float(np.sum((w0_lin**2) * (ses**2))))) if np.any(ses > 0) else 0.0
        overhead = float(np.sum(np.abs(w0_lin)) ** 2)
    elif extrapolator == "exponential":
        if np.ptp(lam) < 1e-12:
            raise ValidationError(
                "Effective scale factors must contain at least 2 distinct values for "
                "exponential ZNE."
            )
        # Fit E(lambda) = a + b * exp(-alpha * lambda) via vectorized profile search over alpha > 0
        w = 1.0 / np.maximum(ses * ses, 1e-12)
        w_sum = float(np.sum(w))
        mean_const = float(np.dot(w, vals) / w_sum)
        if np.ptp(vals) < 1e-12:
            w0_const = w / w_sum
            val0 = mean_const
            se0 = (
                float(math.sqrt(float(np.sum((w0_const**2) * (ses**2)))))
                if np.any(ses > 0)
                else 0.0
            )
            overhead = 1.0
        else:
            # Linear baseline (alpha -> 0+ limit of a + b * exp(-alpha * lam))
            s01_lin = float(np.dot(w, lam))
            s11_lin = float(np.dot(w, lam * lam))
            det_lin = w_sum * s11_lin - s01_lin * s01_lin
            if abs(det_lin) > 0.0:
                w0_lin = (s11_lin * w - s01_lin * (w * lam)) / det_lin
                w1_lin = (-s01_lin * w + w_sum * (w * lam)) / det_lin
                beta0_lin = float(np.dot(w0_lin, vals))
                beta1_lin = float(np.dot(w1_lin, vals))
            else:
                X_lin = np.column_stack([np.ones_like(lam), lam])
                XtW_lin = X_lin.T * w
                proj_lin = np.linalg.pinv(XtW_lin @ X_lin) @ XtW_lin
                w0_lin = proj_lin[0]
                beta_lin = proj_lin @ vals
                beta0_lin = float(beta_lin[0])
                beta1_lin = float(beta_lin[1])
            val_lin = beta0_lin
            resid_lin = vals - (beta0_lin + beta1_lin * lam)
            sse_lin = float(np.dot(w, resid_lin * resid_lin))
            resid_const = vals - mean_const
            sse_const = float(np.dot(w, resid_const * resid_const))
            distinct = len(np.unique(np.round(lam, 12)))

            if distinct < 3:
                best_val, best_w0 = val_lin, w0_lin
            elif np.any(ses > 0) and sse_const <= len(lam):
                if sse_const - sse_lin < 1.0:
                    best_val, best_w0 = mean_const, w / w_sum
                else:
                    best_val, best_w0 = val_lin, w0_lin
            else:
                lam_min = float(np.min(lam))
                alpha_max = min(2.5, math.log(12.0) / max(lam_min, 1e-6))
                alphas = np.geomspace(1e-3, max(alpha_max, 2e-3), 120)

                # Vectorized 2x2 weighted normal equations across all 120 alphas
                B = np.exp(-alphas[:, None] * lam[None, :])  # (A, m)
                Bw = B * w[None, :]  # (A, m)
                s00 = w_sum
                s01 = np.sum(Bw, axis=1)  # (A,)
                s11 = np.sum(Bw * B, axis=1)  # (A,)

                # Exact eigenvalues and condition number of symmetric 2x2 PSD matrix [[s00, s01],
                # [s01, s11]]
                tr = s00 + s11
                diff_diag = s00 - s11
                disc = np.sqrt(diff_diag * diff_diag + 4.0 * s01 * s01)
                eig_max = 0.5 * (tr + disc)
                eig_min = 0.5 * (tr - disc)
                det = s00 * s11 - s01 * s01
                cond_ok = (eig_min > 0.0) & (eig_max <= 1e10 * eig_min) & (det > 0.0)

                best_val = val_lin
                best_w0 = w0_lin
                if np.any(cond_ok):
                    inv_det = np.where(cond_ok, 1.0 / np.where(cond_ok, det, 1.0), 0.0)
                    proj0 = inv_det[:, None] * (s11[:, None] * w[None, :] - s01[:, None] * Bw)
                    proj1 = inv_det[:, None] * (-s01[:, None] * w[None, :] + s00 * Bw)
                    w0_all = proj0 + proj1
                    l1_amp = np.sum(np.abs(w0_all), axis=1)

                    a_hat = proj0 @ vals
                    b_hat = proj1 @ vals
                    resid = vals[None, :] - (a_hat[:, None] + b_hat[:, None] * B)
                    sse_all = (resid * resid) @ w

                    valid = cond_ok & (l1_amp <= 20.0)
                    if sse_const > 0.0:
                        valid &= ~((sse_all > 0.5 * sse_const) & (l1_amp > 4.0))
                    valid &= sse_all < sse_lin

                    if np.any(valid):
                        masked_sse = np.where(valid, sse_all, np.inf)
                        best_idx = int(np.argmin(masked_sse))
                        best_val = float(a_hat[best_idx] + b_hat[best_idx])
                        best_w0 = w0_all[best_idx]

            val0 = best_val
            se0 = (
                float(math.sqrt(float(np.sum((best_w0**2) * (ses**2))))) if np.any(ses > 0) else 0.0
            )
            overhead = float(np.sum(np.abs(best_w0)) ** 2)
    elif extrapolator == "richardson":
        # Vectorized barycentric Lagrange weights at lambda = 0: c_j = prod_{k != j} lam_k / (lam_k
        # - lam_j)
        m = len(lam)
        diff = lam[:, None] - lam[None, :]  # diff[k, j] = lam[k] - lam[j]
        diag_mask = np.eye(m, dtype=bool)
        if np.any(np.abs(diff[~diag_mask]) < 1e-12):
            raise ValidationError(
                "Effective scale factors must be distinct for Richardson extrapolation."
            )
        diff_safe = np.where(diag_mask, 1.0, diff)
        ratio = np.where(diag_mask, 1.0, lam[:, None] / diff_safe)
        coeffs = np.prod(ratio, axis=0)
        val0 = float(np.dot(coeffs, vals))
        se0 = float(math.sqrt(float(np.sum((coeffs**2) * (ses**2)))))
        overhead = float(np.sum(np.abs(coeffs)) ** 2)
    else:
        raise ValidationError("extrapolator must be 'richardson', 'exponential', or 'linear'.")

    if isinstance(observable, PauliString):
        obs_bound = abs(float(observable.coefficient))
    else:
        obs_bound = float(sum(abs(float(t.coefficient)) for t in observable.terms))
    val0_clamped = float(np.clip(val0, -obs_bound, obs_bound))

    return MitigationResult(
        value=val0_clamped,
        std_error=se0,
        unmitigated_value=unmit,
        sampling_overhead=overhead,
        method=f"zne_{extrapolator}",
        diagnostics={
            "effective_scales": tuple(eff_scales),
            "raw_values": vals.tolist(),
            "unclamped_value": float(val0),
        },
    )


def mitigate_zne_grouped(
    program,
    components: Mapping[str, PauliString | Hamiltonian],
    executor: MitigationExecutor,
    *,
    folding: str | Mapping[str, str] = "local_left",
    scale_factors: Sequence[float] = (1.0, 2.0, 3.0),
    extrapolator: Literal["richardson", "exponential", "linear"] = "richardson",
    shots: int | None = None,
    seed: int | None = None,
    aggregate_weights: Mapping[str, float] | None = None,
    reference_values: Mapping[str, float] | None = None,
) -> MitigationResult:
    """Extrapolate named observable groups and retain each group's diagnostics.

    Every group uses the original circuit with its specified folding strategy.
    The aggregate defaults to their sum. An aggregate weight map can select
    components of an energy and leave other observables as diagnostics.
    Explicit reference values enable signed bias and cancellation diagnostics.
    """
    if (
        not isinstance(components, Mapping)
        or not components
        or any(not isinstance(name, str) or not name for name in components)
    ):
        raise ValidationError("Provide a nonempty mapping of names to ZNE observables.")
    components = dict(components)
    if isinstance(folding, str):
        strategies = dict.fromkeys(components, folding)
    elif isinstance(folding, Mapping) and set(folding) == set(components):
        strategies = dict(folding)
    else:
        raise ValidationError("Provide a folding strategy for every named component.")
    if any(s not in ("global", "local_left", "local_random") for s in strategies.values()):
        raise ValidationError("Invalid folding strategy in the component map.")
    if aggregate_weights is None:
        weights = dict.fromkeys(components, 1.0)
    elif isinstance(aggregate_weights, Mapping) and set(aggregate_weights) <= set(components):
        weights = {name: real(aggregate_weights.get(name, 0.0)) for name in components}
    else:
        raise ValidationError("Aggregate weights must name existing components.")
    if reference_values is None:
        references = None
    elif isinstance(reference_values, Mapping) and set(reference_values) == set(components):
        references = {name: real(reference_values[name]) for name in components}
    else:
        raise ValidationError("Reference values must cover every named component.")

    circuit = _to_ir(program)
    for observable in components.values():
        _validate_mitigation_inputs(circuit, observable, shots, label="mitigate_zne_grouped")
        _validate_circuit_ops(circuit, label="mitigate_zne_grouped", observable=observable)
    scales = tuple(scale_factors)
    results = {
        name: mitigate_zne(
            circuit,
            observable,
            executor,
            folding=strategies[name],
            scale_factors=scales,
            extrapolator=extrapolator,
            shots=shots,
            seed=seed,
        )
        for name, observable in components.items()
    }
    diagnostics = {
        "components": {
            name: {
                **result.diagnostics,
                "folding": strategies[name],
                "value": result.value,
                "unmitigated_value": result.unmitigated_value,
                "std_error": result.std_error,
                "sampling_overhead": result.sampling_overhead,
            }
            for name, result in results.items()
        }
    }
    if references is not None:
        signed, absolute = [], []
        for name, result in results.items():
            bias = result.value - references[name]
            diagnostics["components"][name].update(
                signed_bias=bias,
                unmitigated_signed_bias=result.unmitigated_value - references[name],
            )
            signed.append(weights[name] * bias)
            absolute.append(abs(signed[-1]))
        diagnostics["aggregate_signed_bias"] = math.fsum(signed)
        diagnostics["sum_abs_weighted_component_bias"] = math.fsum(absolute)
    return MitigationResult(
        value=math.fsum(weights[name] * result.value for name, result in results.items()),
        std_error=math.fsum(
            abs(weights[name]) * result.std_error for name, result in results.items()
        ),
        unmitigated_value=math.fsum(
            weights[name] * result.unmitigated_value for name, result in results.items()
        ),
        sampling_overhead=math.fsum(result.sampling_overhead for result in results.values()),
        method=f"zne_grouped_{extrapolator}",
        diagnostics=diagnostics,
    )


@dataclass(frozen=True)
class SparsePauliLindbladModel:
    """Pauli-Lindblad rates for errors applied after each ideal gate.

    Supply operation_rates to use a calibrated mapping of operation indices to
    sparse Pauli generators, with each coefficient interpreted as a rate.
    Unlisted operations then have no modeled errors. Without this mapping,
    layer_rates supplies the local per-gate defaults.
    """

    single_qubit_rates: tuple[float, float, float] = (0.001, 0.001, 0.001)  # (lam_X, lam_Y, lam_Z)
    two_qubit_rate: float = 0.005  # per-Pauli local rate on each qubit of a 2Q gate
    operation_rates: Mapping[int, Sequence[SparsePauliString]] | None = field(
        default=None, compare=False, hash=False
    )
    _operation_terms: tuple | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.single_qubit_rates) != 3:
            raise ValidationError("single_qubit_rates must be a 3-tuple (lam_X, lam_Y, lam_Z).")
        for r in self.single_qubit_rates:
            if (
                isinstance(r, bool)
                or not isinstance(r, (int, float, np.number))
                or not math.isfinite(float(r))
                or float(r) < 0.0
            ):
                raise ValidationError("single_qubit_rates must be finite and >= 0.")
        if (
            isinstance(self.two_qubit_rate, bool)
            or not isinstance(self.two_qubit_rate, (int, float, np.number))
            or not math.isfinite(float(self.two_qubit_rate))
            or float(self.two_qubit_rate) < 0.0
        ):
            raise ValidationError("two_qubit_rate must be finite and >= 0.")
        terms = None
        if self.operation_rates is not None:
            if not isinstance(self.operation_rates, Mapping):
                raise ValidationError("operation_rates requires a mapping from operation indices.")
            terms = []
            for index, generators in self.operation_rates.items():
                index = integer(index, "noise operation index")
                try:
                    generators = tuple(generators)
                except TypeError as exc:
                    raise ValidationError("Supply a sequence of sparse Pauli generators.") from exc
                if any(
                    not isinstance(p, SparsePauliString) or not p.sites or p.coefficient < 0
                    for p in generators
                ):
                    raise ValidationError(
                        "Supply nonidentity sparse Paulis with nonnegative rates."
                    )
                terms.append((index, generators))
            terms = tuple(sorted(terms))
        object.__setattr__(self, "_operation_terms", terms)

    def layer_rates(self, op: Operation) -> list[tuple[int, str, float]]:
        if op.condition is not None or op.blocks or op.name in _CONTROL_FLOW_OPS:
            raise ValidationError(
                f"SparsePauliLindbladModel does not support control flow or classical "
                f"operation {op.name!r}."
            )
        if op.name in {"barrier", "measure", "reset", "id"} or op.name in CHANNEL_GATES:
            return []
        out: list[tuple[int, str, float]] = []
        if len(op.qubits) == 1:
            q = op.qubits[0]
            for axis, r in zip(("x", "y", "z"), self.single_qubit_rates, strict=False):
                if r > 0.0:
                    out.append((q, axis, float(r)))
        elif len(op.qubits) >= 2:
            for q in op.qubits:
                for axis in ("x", "y", "z"):
                    if self.two_qubit_rate > 0.0:
                        out.append((q, axis, float(self.two_qubit_rate)))
        return out

    def _channels(self, circuit):
        if self._operation_terms is None:
            return [
                (index, ((q, axis.upper()),), rate)
                for index, op in enumerate(circuit.operations)
                for q, axis, rate in self.layer_rates(op)
            ]
        channels = []
        for index, terms in self._operation_terms:
            if (
                index >= len(circuit.operations)
                or circuit.operations[index].name not in UNITARY_GATES
            ):
                raise ValidationError("Noise operation index must identify a unitary gate.")
            for pauli in terms:
                if pauli.num_qubits != circuit.num_qubits:
                    raise ValidationError("Noise Pauli and circuit widths must match.")
                if pauli.coefficient:
                    channels.append((index, pauli.sites, pauli.coefficient))
        return channels


def mitigate_pec(
    program: Any,
    observable: PauliString | Hamiltonian,
    executor: MitigationExecutor,
    noise_model: SparsePauliLindbladModel,
    *,
    num_samples: int = 128,
    max_overhead: float = 1000.0,
    shots: int | None = None,
    seed: int | None = None,
    bias_tolerance: float | None = None,
    slc_max_terms: int = 4096,
    slc_max_work: int = 10_000_000,
    max_memory_mb: float = 256,
) -> MitigationResult:
    """Cancel modeled Pauli-Lindblad noise by quasi-probability sampling.

    Set bias_tolerance to spend an absolute expectation-error budget on
    partial cancellation, using conservative shaded lightcone bounds for a
    bound unitary circuit. The executor must preserve the modeled noise on
    the original gates and apply recovery Paulis without additional noise.
    An overhead budget is checked before submitting any circuits.
    """
    if (
        isinstance(num_samples, bool)
        or not isinstance(num_samples, (int, np.integer))
        or int(num_samples) < 1
    ):
        raise ValidationError("num_samples must be an integer >= 1.")
    num_samples = int(num_samples)
    if (
        isinstance(max_overhead, bool)
        or not isinstance(max_overhead, (int, float, np.number))
        or not math.isfinite(float(max_overhead))
        or float(max_overhead) < 1.0
    ):
        raise ValidationError("max_overhead must be finite and >= 1.0.")
    if not isinstance(noise_model, SparsePauliLindbladModel):
        raise ValidationError("noise_model must be a SparsePauliLindbladModel instance.")
    circuit = _to_ir(program)
    _validate_mitigation_inputs(circuit, observable, shots, label="mitigate_pec")
    _validate_circuit_ops(circuit, label="mitigate_pec", reject_mid_measure=False)
    rng = np.random.default_rng(seed)

    base_ops = circuit.operations
    channels = noise_model._channels(circuit)
    budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
    site_count = sum(len(sites) for _, sites, _ in channels)
    used = 80 * num_samples + 320 * len(channels) + 128 * site_count
    if used > budget:
        raise ResourceError("PEC sampling workspace exceeds max_memory_mb.")
    rates = [rate for _, _, rate in channels]
    diagnostics = {}
    method = "pec_pauli_lindblad"
    if bias_tolerance is not None:
        from ._shaded_lightcone import correction_rates

        tolerance = real(bias_tolerance)
        if tolerance < 0 or circuit.has_effects:
            raise ValidationError("Shaded PEC needs a nonnegative bias budget and unitary circuit.")
        max_work = integer(slc_max_work, "slc_max_work")
        term_limit = integer(slc_max_terms, "slc_max_terms", 1)
        mask_bytes = (circuit.num_qubits + 7) // 8
        plan_bytes = (len(channels) + len(_pauli_terms(observable))) * (256 + 2 * mask_bytes)
        capacity = (budget - used - plan_bytes) // (640 + 8 * mask_bytes)
        if capacity < 1:
            raise ResourceError("Shaded lightcone workspace exceeds max_memory_mb.")
        selected, bias = correction_rates(
            circuit, observable, channels, tolerance, min(term_limit, capacity), max_work
        )
        diagnostics.update(
            bias_tolerance=tolerance,
            bias_bound=bias,
            full_log_sampling_overhead=4.0 * sum(rates),
            omitted_channels=sum(rate == 0.0 for rate in selected),
            partial_channels=sum(
                0.0 < new < full for new, full in zip(selected, rates, strict=True)
            ),
        )
        retained = [(ch, r) for ch, r in zip(channels, selected, strict=True) if r]
        channels = [ch for ch, _ in retained]
        rates = [r for _, r in retained]
        method = "pec_shaded_lightcone"
    rates_arr = np.asarray(rates, dtype=np.float64)
    log_gamma = 2.0 * float(np.sum(rates_arr))
    if 2.0 * log_gamma > math.log(max_overhead):
        overhead_str = (
            f"{math.exp(2.0 * log_gamma):.2f}"
            if 2.0 * log_gamma < math.log(np.finfo(float).max)
            else f"exp({2.0 * log_gamma:.2f})"
        )
        raise ResourceError(
            f"PEC sampling overhead gamma^2 = {overhead_str} exceeds max_overhead="
            f"{max_overhead} or float64 precision."
        )
    gamma = math.exp(log_gamma)

    if not channels:
        sampled_circuits = [circuit] * num_samples
        signs = np.ones(num_samples, dtype=np.float64)
    else:
        p_ins = -0.5 * np.expm1(-2.0 * rates_arr)
        signs = np.ones(num_samples)
        pauli_ops = {}
        base_clean = Circuit(
            circuit.num_qubits,
            operations=base_ops,
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )
        circuit_cache: dict[tuple[tuple[int, int, int], ...], Circuit] = {(): base_clean}
        sampled_circuits = []
        n_base_ops = len(base_ops)

        for s_idx in range(num_samples):
            hits = np.flatnonzero(rng.random(len(channels)) < p_ins)
            if hits.size == 0:
                sampled_circuits.append(base_clean)
                continue
            signs[s_idx] = -1.0 if hits.size & 1 else 1.0

            per_op: dict[int, dict[int, int]] = {}
            for h in hits.tolist():
                oi, sites, _ = channels[h]
                qmap = per_op.setdefault(oi, {})
                for q, axis in sites:
                    code = _PAULI_STR_TO_CODE[axis.lower()]
                    qmap[q] = qmap.get(q, 0) ^ code

            sig_items: list[tuple[int, int, int]] = []
            for oi in sorted(per_op):
                for q, code in per_op[oi].items():
                    if code != 0:
                        sig_items.append((oi, q, code))
            sig = tuple(sig_items)
            cached_circ = circuit_cache.get(sig)
            if cached_circ is not None:
                sampled_circuits.append(cached_circ)
                continue
            used += 320 + 16 * n_base_ops + 384 * len(sig)
            if used > budget:
                raise ResourceError("PEC randomized circuits exceed max_memory_mb.")

            ops_list: list[Operation] = []
            virtual_indices: set[int] = set()
            cursor = 0
            sig_pos = 0
            n_sig = len(sig)
            while sig_pos < n_sig:
                oi = sig[sig_pos][0]
                ops_list.extend(base_ops[cursor : oi + 1])
                cursor = oi + 1
                while sig_pos < n_sig and sig[sig_pos][0] == oi:
                    _, q, code = sig[sig_pos]
                    virtual_indices.add(len(ops_list))
                    key = code, q
                    if key not in pauli_ops:
                        pauli_ops[key] = Operation(_PAULI_CODES[code], (q,))
                    ops_list.append(pauli_ops[key])
                    sig_pos += 1
            if cursor < n_base_ops:
                ops_list.extend(base_ops[cursor:])

            c = Circuit(
                circuit.num_qubits,
                operations=tuple(ops_list),
                num_clbits=circuit.num_clbits,
                global_phase=circuit.global_phase,
            )
            if virtual_indices:
                object.__setattr__(c, "_pec_virtual_op_indices", frozenset(virtual_indices))
            circuit_cache[sig] = c
            sampled_circuits.append(c)

    raw_unmit, raw_unmit_se = executor.run_expectation([circuit], observable, shots=shots)
    unmit_vals, _ = _validate_executor_output(raw_unmit, raw_unmit_se, 1, label="mitigate_pec")
    raw_vals, raw_ses = executor.run_expectation(sampled_circuits, observable, shots=shots)
    vals, ses = _validate_executor_output(
        raw_vals, raw_ses, len(sampled_circuits), label="mitigate_pec"
    )
    weighted = gamma * signs * vals
    est = float(np.mean(weighted))
    se = (
        float(np.std(weighted, ddof=1) / math.sqrt(num_samples))
        if num_samples > 1
        else float(gamma * ses[0])
    )
    return MitigationResult(
        value=est,
        std_error=se,
        unmitigated_value=float(unmit_vals[0]),
        sampling_overhead=float(gamma * gamma),
        method=method,
        diagnostics={"gamma": gamma, "num_samples": num_samples, **diagnostics},
    )


def mitigate_cdr(
    program: Any,
    observable: PauliString | Hamiltonian,
    executor: MitigationExecutor,
    *,
    num_training_circuits: int = 16,
    max_non_clifford: int = 2,
    ridge_alpha: float = 1e-3,
    shots: int | None = None,
    seed: int | None = None,
) -> MitigationResult:
    """Clifford Data Regression (CDR) with near-Clifford training circuits and ridge
    stabilization.
    """
    if (
        isinstance(num_training_circuits, bool)
        or not isinstance(num_training_circuits, (int, np.integer))
        or int(num_training_circuits) < 3
    ):
        raise ValidationError("num_training_circuits must be an integer >= 3.")
    num_training_circuits = int(num_training_circuits)
    if (
        isinstance(max_non_clifford, bool)
        or not isinstance(max_non_clifford, (int, np.integer))
        or int(max_non_clifford) < 0
    ):
        raise ValidationError("max_non_clifford must be an integer >= 0.")
    max_non_clifford = int(max_non_clifford)
    if (
        isinstance(ridge_alpha, bool)
        or not isinstance(ridge_alpha, (int, float, np.number))
        or not math.isfinite(float(ridge_alpha))
        or float(ridge_alpha) < 0.0
    ):
        raise ValidationError("ridge_alpha must be finite and >= 0.0.")
    ridge_alpha = float(ridge_alpha)
    circuit = _to_ir(program)
    _validate_mitigation_inputs(circuit, observable, shots, label="mitigate_cdr")
    _validate_circuit_ops(circuit, label="mitigate_cdr", observable=observable)
    rng = np.random.default_rng(seed)

    # Identify non-Clifford gate indices (parameterized rotations/u/controlled rotations +
    # fixed/multi-qubit non-Clifford gates t/tdg/ch/ccx/cswap/unitary)
    controlled_param_non_clifford = frozenset({"crx", "cry", "crz", "cp"})
    param_non_clifford = frozenset(
        {
            "rx",
            "ry",
            "rz",
            "p",
            "rxx",
            "ryy",
            "rzz",
            "u",
            *controlled_param_non_clifford,
        }
    )
    fixed_non_clifford = frozenset({"t", "tdg", "ch", "ccx", "cswap", "unitary"})
    base_ops = circuit.operations
    non_clifford = [
        i
        for i, op in enumerate(base_ops)
        if op.name in param_non_clifford or op.name in fixed_non_clifford
    ]
    non_clifford_set = frozenset(non_clifford)
    clifford_t_replacements = ("s", "sdg", "z", "id")
    clifford_1q_replacements = ("s", "sdg", "h", "x", "y", "z", "id")
    clifford_2q_replacements = ("cx", "cz", "cy", "swap")

    # Pre-evaluate parameterized gate angles and 3q Clifford templates once
    pre_angles: dict[int, tuple[float, list[int]]] = {}
    pre_3q_templates: dict[int, tuple[tuple[Operation, Operation], ...]] = {}
    for i in non_clifford:
        op = base_ops[i]
        if op.name in {"ccx", "cswap"}:
            q0, q1, q2 = op.qubits
            pre_3q_templates[i] = (
                (Operation("cx", (q0, q2)), Operation("cx", (q1, q2))),
                (Operation("cz", (q0, q2)), Operation("cz", (q1, q2))),
                (Operation("cx", (q0, q1)), Operation("cz", (q1, q2))),
                (Operation("swap", (q1, q2)), Operation("cz", (q0, q1))),
            )
        elif op.name in param_non_clifford:
            step = math.pi if op.name in controlled_param_non_clifford else 0.5 * math.pi
            k_nears = [
                int(
                    round((float(p.evaluate({})) if isinstance(p, Expression) else float(p)) / step)
                )
                for p in op.params
            ]
            pre_angles[i] = (step, k_nears)

    keep_count = min(max(len(non_clifford) - 1, 0), max_non_clifford)
    eval_train_circuits: list[Circuit] = []
    exact_train_circuits: list[Circuit] = []
    skip_effect_names = {"barrier", "measure"}

    for _ in range(num_training_circuits):
        keep_set = (
            set(rng.choice(non_clifford, size=keep_count, replace=False).tolist())
            if keep_count > 0
            else set()
        )
        ops_eval: list[Operation] = []
        ops_exact: list[Operation] = []
        for i, op in enumerate(base_ops):
            if i in non_clifford_set and i not in keep_set:
                if op.name in {"t", "tdg"}:
                    new_op = Operation(clifford_t_replacements[int(rng.integers(0, 4))], op.qubits)
                    ops_eval.append(new_op)
                    ops_exact.append(new_op)
                elif op.name == "ch":
                    new_op = Operation(clifford_2q_replacements[int(rng.integers(0, 4))], op.qubits)
                    ops_eval.append(new_op)
                    ops_exact.append(new_op)
                elif op.name in {"ccx", "cswap"}:
                    tmpl = pre_3q_templates[i][int(rng.integers(0, 4))]
                    ops_eval.extend(tmpl)
                    ops_exact.extend(tmpl)
                elif op.name == "unitary":
                    nq = len(op.qubits)
                    if nq == 1:
                        new_op = Operation(
                            clifford_1q_replacements[int(rng.integers(0, 7))], op.qubits
                        )
                        ops_eval.append(new_op)
                        ops_exact.append(new_op)
                    elif nq == 2:
                        new_op = Operation(
                            clifford_2q_replacements[int(rng.integers(0, 4))], op.qubits
                        )
                        ops_eval.append(new_op)
                        ops_exact.append(new_op)
                    else:
                        for q in op.qubits:
                            new_op = Operation(
                                clifford_1q_replacements[int(rng.integers(0, 7))], (q,)
                            )
                            ops_eval.append(new_op)
                            ops_exact.append(new_op)
                        for j in range(nq - 1):
                            new_op = Operation(
                                clifford_2q_replacements[int(rng.integers(0, 2))],
                                (op.qubits[j], op.qubits[j + 1]),
                            )
                            ops_eval.append(new_op)
                            ops_exact.append(new_op)
                else:
                    step, k_nears = pre_angles[i]
                    snapped_params = []
                    for k_near in k_nears:
                        if rng.random() < 0.3:
                            k_near = k_near + int(rng.choice([-1, 1]))
                        snapped_params.append(k_near * step)
                    new_op = Operation(op.name, op.qubits, tuple(snapped_params))
                    ops_eval.append(new_op)
                    ops_exact.append(new_op)
            else:
                if op.name not in skip_effect_names:
                    ops_eval.append(op)
                    if op.name not in CHANNEL_GATES:
                        ops_exact.append(op)

        eval_train_circuits.append(
            Circuit(circuit.num_qubits, operations=tuple(ops_eval), num_clbits=circuit.num_clbits)
        )
        exact_train_circuits.append(
            Circuit(circuit.num_qubits, operations=tuple(ops_exact), num_clbits=circuit.num_clbits)
        )

    eval_target_circuit = Circuit(
        circuit.num_qubits,
        operations=tuple(op for op in base_ops if op.name not in skip_effect_names),
        num_clbits=circuit.num_clbits,
        global_phase=circuit.global_phase,
    )
    y_exact = np.array(
        [float(exact_expectation(c, observable)) for c in exact_train_circuits],
        dtype=np.float64,
    )
    raw_y_noisy, raw_y_se = executor.run_expectation(eval_train_circuits, observable, shots=shots)
    y_noisy, _ = _validate_executor_output(
        raw_y_noisy, raw_y_se, len(eval_train_circuits), label="mitigate_cdr"
    )
    raw_target, raw_target_se = executor.run_expectation(
        [eval_target_circuit], observable, shots=shots
    )
    target_noisy_arr, target_se_arr = _validate_executor_output(
        raw_target, raw_target_se, 1, label="mitigate_cdr"
    )
    target_noisy = float(target_noisy_arr[0])

    # Ridge-stabilized linear regression: min sum (y_exact - a y_noisy - b)^2 + ridge * (a - 1)^2
    X = np.column_stack([y_noisy, np.ones_like(y_noisy)])
    reg = np.array([[ridge_alpha, 0.0], [0.0, 1e-9]], dtype=np.float64)
    rhs = X.T @ y_exact + np.array([ridge_alpha, 0.0], dtype=np.float64)
    try:
        a_hat, b_hat = np.linalg.solve(X.T @ X + reg, rhs)
    except np.linalg.LinAlgError:
        a_hat, b_hat = np.linalg.lstsq(X, y_exact, rcond=None)[0]
    mitigated = float(a_hat * target_noisy + b_hat)
    if isinstance(observable, PauliString):
        obs_bound = abs(float(observable.coefficient))
    else:
        obs_bound = float(sum(abs(float(t.coefficient)) for t in observable.terms))
    mitigated_clamped = float(np.clip(mitigated, -obs_bound, obs_bound))
    resid_std = float(np.std(y_exact - (a_hat * y_noisy + b_hat), ddof=1))
    se = math.sqrt(
        (float(a_hat) * float(target_se_arr[0])) ** 2 + (resid_std**2) / num_training_circuits
    )
    return MitigationResult(
        value=mitigated_clamped,
        std_error=se,
        unmitigated_value=target_noisy,
        sampling_overhead=float(num_training_circuits + 1),
        method="cdr_ridge",
        diagnostics={
            "slope": float(a_hat),
            "intercept": float(b_hat),
            "train_rmse": resid_std,
            "unclamped_value": float(mitigated),
        },
    )


def _project_probability_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the probability simplex {p >= 0, sum(p) = 1} in O(K log K)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, v.size + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.full_like(v, 1.0 / v.size)
    rho = int(np.flatnonzero(cond)[-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def _counts_to_bitmasks(
    counts: Mapping[str, int | float] | tuple[np.ndarray, np.ndarray],
    n_qubits: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert a bitstring counts dict or (bitmasks, counts) pair into integer bitmask arrays."""
    if isinstance(counts, tuple) and len(counts) == 2:
        raw_src = counts[0]
        vals = np.asarray(counts[1], dtype=np.float64)
        if isinstance(raw_src, np.ndarray):
            raw_bm = raw_src
            if raw_bm.ndim != 1 or vals.ndim != 1 or raw_bm.shape[0] != vals.shape[0]:
                raise ValidationError("bitmasks and counts must be 1D arrays of equal length.")
            if raw_bm.size == 0:
                raise ValidationError("counts must be non-empty.")
            if raw_bm.dtype == object or n_qubits > 64:
                limit = 1 << n_qubits
                items_bm = raw_bm.tolist()
                clean_bm: list[int] = []
                for item in items_bm:
                    if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                        raise ValidationError("bitmasks must contain integer values.")
                    v = int(item)
                    if v < 0 or v >= limit:
                        raise ValidationError(f"bitmasks must be in [0, 2^{n_qubits}).")
                    clean_bm.append(v)
                if n_qubits <= 64:
                    bitmasks = np.array(clean_bm, dtype=np.uint64)
                else:
                    bitmasks = np.empty(len(clean_bm), dtype=object)
                    bitmasks[:] = clean_bm
            else:
                if raw_bm.dtype == np.bool_ or not np.issubdtype(raw_bm.dtype, np.integer):
                    raise ValidationError("bitmasks must contain integer values.")
                if np.issubdtype(raw_bm.dtype, np.signedinteger) and np.any(raw_bm < 0):
                    raise ValidationError(f"bitmasks must be in [0, 2^{n_qubits}).")
                bitmasks = raw_bm.astype(np.uint64, copy=False)
                if n_qubits < 64 and np.any(bitmasks >= np.uint64(1 << n_qubits)):
                    raise ValidationError(f"bitmasks must be in [0, 2^{n_qubits}).")
        else:
            items_bm = list(raw_src)
            if vals.ndim != 1 or len(items_bm) != vals.shape[0]:
                raise ValidationError("bitmasks and counts must be 1D arrays of equal length.")
            if not items_bm:
                raise ValidationError("counts must be non-empty.")
            limit = 1 << n_qubits
            clean_bm = []
            for item in items_bm:
                if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                    raise ValidationError("bitmasks must contain integer values.")
                v = int(item)
                if v < 0 or v >= limit:
                    raise ValidationError(f"bitmasks must be in [0, 2^{n_qubits}).")
                clean_bm.append(v)
            if n_qubits <= 64:
                bitmasks = np.array(clean_bm, dtype=np.uint64)
            else:
                bitmasks = np.empty(len(clean_bm), dtype=object)
                bitmasks[:] = clean_bm
        if np.any(vals < 0.0) or not np.isfinite(vals).all():
            raise ValidationError("counts must contain finite non-negative values.")
        total = float(np.sum(vals))
        if total <= 0.0:
            raise ValidationError("Total counts must be positive.")
        pos = vals > 0.0
        if not np.all(pos):
            bitmasks = bitmasks[pos]
            vals = vals[pos]
        uniq_bm, inv = np.unique(bitmasks, return_inverse=True)
        if uniq_bm.size != bitmasks.size:
            agg_vals = np.zeros(uniq_bm.size, dtype=np.float64)
            np.add.at(agg_vals, inv, vals)
            bitmasks = uniq_bm
            vals = agg_vals
        return bitmasks, vals / total, total

    if not isinstance(counts, Mapping) or len(counts) == 0:
        raise ValidationError("counts must be a non-empty mapping or (bitmasks, counts) tuple.")
    keys = list(counts.keys())
    vals = np.fromiter((float(counts[k]) for k in keys), dtype=np.float64, count=len(keys))
    if np.any(vals < 0.0) or not np.isfinite(vals).all():
        raise ValidationError("counts must contain finite non-negative values.")
    total = float(np.sum(vals))
    if total <= 0.0:
        raise ValidationError("Total counts must be positive.")
    if n_qubits <= 64:
        bitmasks = np.empty(len(keys), dtype=np.uint64)
        for i, bs in enumerate(keys):
            if not isinstance(bs, str) or len(bs) != n_qubits:
                raise ValidationError(f"Expected bitstring of length {n_qubits}, got {bs!r}.")
            try:
                bitmasks[i] = int(bs, 2)
            except ValueError as exc:
                raise ValidationError(
                    f"Expected binary bitstring of length {n_qubits}, got {bs!r}."
                ) from exc
    else:
        bitmasks = np.empty(len(keys), dtype=object)
        for i, bs in enumerate(keys):
            if not isinstance(bs, str) or len(bs) != n_qubits:
                raise ValidationError(f"Expected bitstring of length {n_qubits}, got {bs!r}.")
            try:
                bitmasks[i] = int(bs, 2)
            except ValueError as exc:
                raise ValidationError(
                    f"Expected binary bitstring of length {n_qubits}, got {bs!r}."
                ) from exc
    pos = vals > 0.0
    bitmasks = bitmasks[pos]
    vals = vals[pos]
    return bitmasks, vals / total, total


def _extract_bit_matrix(bitmasks: np.ndarray, n_qubits: int) -> np.ndarray:
    """Return (K, n_qubits) uint8 array of bit values for integer bitmasks (MSB = qubit 0)."""
    if n_qubits <= 64 and bitmasks.dtype != object:
        shifts = np.arange(n_qubits - 1, -1, -1, dtype=np.uint64)
        return ((bitmasks[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8)
    k = bitmasks.size
    fmt = f"0{n_qubits}b"
    raw = "".join(format(int(bm), fmt) for bm in bitmasks.tolist()).encode("ascii")
    return (np.frombuffer(raw, dtype=np.uint8).reshape(k, n_qubits) - np.uint8(48)).copy()


class M3ReadoutMitigator:
    """Matrix-free and subspace-restricted M3 readout error mitigator.

    Operates directly on observed bitstring subspaces (O(K^2) or matrix-free iterative O(K^2)
    tiled matvecs) and factored O(K * n) tensor-product expectation estimators without ever
    allocating dense 2^n x 2^n assignment matrices.
    """

    def __init__(self, cal_matrices: np.ndarray | Sequence[np.ndarray]) -> None:
        arr = np.asarray(cal_matrices, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[0] < 1 or arr.shape[1:] != (2, 2):
            raise ValidationError("cal_matrices must have shape (n_qubits, 2, 2).")
        if not np.isfinite(arr).all() or np.any(arr < 0.0):
            raise ValidationError("cal_matrices must contain finite non-negative probabilities.")
        col_sums = np.sum(arr, axis=1)
        if not np.allclose(col_sums, 1.0, atol=1e-6):
            raise ValidationError("Each column of cal_matrices[q] must sum to 1.")
        dets = arr[:, 0, 0] * arr[:, 1, 1] - arr[:, 0, 1] * arr[:, 1, 0]
        if np.any(np.abs(dets) < 1e-12):
            raise ValidationError("Each 2x2 calibration matrix must be non-singular.")
        self.cal_matrices = arr
        self.num_qubits = int(arr.shape[0])
        # Analytic 2x2 inverses for tensor-product expectation & factored solves
        inv = np.empty_like(arr)
        inv[:, 0, 0] = arr[:, 1, 1] / dets
        inv[:, 0, 1] = -arr[:, 0, 1] / dets
        inv[:, 1, 0] = -arr[:, 1, 0] / dets
        inv[:, 1, 1] = arr[:, 0, 0] / dets
        self.inv_cal_matrices = inv
        # Precomputed Z-parity weights: w[q, m] = (A_q^{-1})[0, m] - (A_q^{-1})[1, m]
        self._z_weights = inv[:, 0, :] - inv[:, 1, :]

    def _log_bilinear_params(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (a_sum, r_vec, c_vec, d_vec) for log A_q[u, v] = a_q + u*r_q + v*c_q + u*v*d_q."""
        cal = self.cal_matrices
        if np.any(cal <= 0.0):
            return None
        log_cal = np.log(cal)
        a = log_cal[:, 0, 0]
        r = log_cal[:, 1, 0] - a
        c = log_cal[:, 0, 1] - a
        d = log_cal[:, 1, 1] - log_cal[:, 1, 0] - log_cal[:, 0, 1] + a
        return float(np.sum(a)), r, c, d

    def _build_reduced_matrix(self, bits: np.ndarray) -> np.ndarray:
        """Build K x K reduced assignment matrix M_red[i, j] = prod_q A_q[bits[i, q],
        bits[j, q]].
        """
        lb = self._log_bilinear_params()
        if lb is not None:
            a_sum, r_vec, c_vec, d_vec = lb
            bf = bits.astype(np.float64, copy=False)
            log_mat = (bf * d_vec) @ bf.T
            log_mat += (a_sum + bf @ r_vec)[:, None]
            log_mat += (bf @ c_vec)[None, :]
            return np.exp(log_mat)
        k = bits.shape[0]
        mat = np.ones((k, k), dtype=np.float64)
        for q in range(self.num_qubits):
            bq = bits[:, q]
            mat *= self.cal_matrices[q][bq[:, None], bq[None, :]]
        return mat

    def apply(
        self,
        counts: Mapping[str, int | float] | tuple[np.ndarray, np.ndarray],
        *,
        method: Literal["auto", "direct", "iterative"] = "auto",
        tol: float = 1e-10,
        max_iter: int = 200,
        project_simplex: bool = False,
        return_bitmasks: bool = False,
        max_memory_mb: float = 256,
    ) -> dict[str, float] | tuple[np.ndarray, np.ndarray]:
        """Mitigate readout errors on the observed bitstring subspace."""
        if method not in ("auto", "direct", "iterative"):
            raise ValidationError("method must be 'auto', 'direct', or 'iterative'.")
        if (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float, np.number))
            or not math.isfinite(float(tol))
            or float(tol) <= 0.0
        ):
            raise ValidationError(f"tol must be a positive finite number; got {tol!r}.")
        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer))
            or int(max_iter) < 1
        ):
            raise ValidationError(f"max_iter must be an integer >= 1; got {max_iter!r}.")
        bitmasks, probs_raw, _ = _counts_to_bitmasks(counts, self.num_qubits)
        k = bitmasks.size
        # Include input bits, float encodings and solver vectors before
        # assigning the remaining budget to a dense matrix or a row tile.
        budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
        available = budget - k * (40 * self.num_qubits + 192)
        if available < 32 * k:
            raise ResourceError("M3 readout workspace exceeds max_memory_mb.")
        dense_fits = 32 * k * k <= available
        if method == "direct" and not dense_fits:
            raise ResourceError("M3 reduced assignment matrix exceeds max_memory_mb.")
        bits = _extract_bit_matrix(bitmasks, self.num_qubits)
        use_iterative = method == "iterative" or (
            method == "auto" and (not dense_fits or k > 2 * max_iter)
        )

        if not use_iterative:
            m_red = self._build_reduced_matrix(bits)
            try:
                probs_mit = np.linalg.solve(m_red, probs_raw)
            except np.linalg.LinAlgError:
                probs_mit = np.linalg.lstsq(m_red, probs_raw, rcond=None)[0]
        else:
            from scipy.sparse.linalg import LinearOperator, bicgstab

            cal = self.cal_matrices
            nq = self.num_qubits
            # Diagonal entries of M_red for Jacobi preconditioning: prod_q A_q[b_iq, b_iq]
            diag = np.ones(k, dtype=np.float64)
            for q in range(nq):
                bq = bits[:, q]
                diag *= cal[q][bq, bq]
            inv_diag = 1.0 / np.where(np.abs(diag) > 1e-15, diag, 1.0)
            tile_size = min(k, available // (32 * k))
            m_cached = None

            if dense_fits:
                m_cached = self._build_reduced_matrix(bits)

                def _matvec(vec: np.ndarray) -> np.ndarray:
                    return m_cached @ vec
            elif (lb := self._log_bilinear_params()) is not None:
                a_sum, r_vec, c_vec, d_vec = lb
                bf = bits.astype(np.float64, copy=False)
                row_log = a_sum + bf @ r_vec
                col_log = bf @ c_vec
                bd = np.ascontiguousarray(bf * d_vec)
                bt = np.ascontiguousarray(bf.T)

                def _matvec(vec: np.ndarray) -> np.ndarray:
                    out = np.empty(k, dtype=np.float64)
                    for start in range(0, k, tile_size):
                        end = min(start + tile_size, k)
                        log_blk = bd[start:end] @ bt
                        log_blk += row_log[start:end, None]
                        log_blk += col_log[None, :]
                        out[start:end] = np.exp(log_blk) @ vec
                    return out
            else:

                def _matvec(vec: np.ndarray) -> np.ndarray:
                    out = np.empty(k, dtype=np.float64)
                    for start in range(0, k, tile_size):
                        end = min(start + tile_size, k)
                        block = np.ones((end - start, k), dtype=np.float64)
                        for q in range(nq):
                            bq = bits[:, q]
                            block *= cal[q][bq[start:end, None], bq[None, :]]
                        out[start:end] = block @ vec
                    return out

            linop = LinearOperator((k, k), matvec=_matvec, dtype=np.float64)
            precond = LinearOperator((k, k), matvec=lambda v: inv_diag * v, dtype=np.float64)
            probs_mit, info = bicgstab(
                linop,
                probs_raw,
                x0=probs_raw,
                M=precond,
                atol=tol,
                maxiter=max_iter,
                **scipy_tolerance(bicgstab, tol),
            )
            if info != 0:
                if m_cached is None:
                    raise NumericalError(
                        "Matrix-free M3 did not converge within the supplied solver budget."
                    )
                probs_mit = np.linalg.lstsq(m_cached, probs_raw, rcond=None)[0]

        if project_simplex:
            probs_mit = _project_probability_simplex(probs_mit)

        if return_bitmasks:
            return bitmasks, probs_mit

        fmt = f"0{self.num_qubits}b"
        return {format(int(bm), fmt): float(p) for bm, p in zip(bitmasks, probs_mit, strict=False)}

    def expectation(
        self,
        counts: Mapping[str, int | float] | tuple[np.ndarray, np.ndarray],
        observable: PauliString | Hamiltonian,
    ) -> float:
        """Exact tensor-product readout-mitigated expectation for diagonal I/Z observables in
        O(K * |support|) time without forming any 2^n x 2^n matrix.
        """
        if not _is_diagonal_observable(observable):
            raise ValidationError(
                "M3ReadoutMitigator.expectation requires a diagonal (I/Z) observable."
            )
        terms = (observable,) if isinstance(observable, PauliString) else observable.terms
        for term in terms:
            if len(term.paulis) != self.num_qubits:
                raise ValidationError(
                    f"Observable length {len(term.paulis)} != num_qubits={self.num_qubits}."
                )
        bitmasks, probs_raw, _ = _counts_to_bitmasks(counts, self.num_qubits)
        bits = _extract_bit_matrix(bitmasks, self.num_qubits)
        total = 0.0
        for term in terms:
            coeff = float(np.real(term.coefficient))
            if coeff == 0.0:
                continue
            term_weights = np.ones(bitmasks.size, dtype=np.float64)
            for q, ch in enumerate(term.paulis):
                if ch == "Z":
                    term_weights *= self._z_weights[q, bits[:, q]]
            total += coeff * float(np.dot(probs_raw, term_weights))
        return total


def mitigate_readout_m3(
    counts: Mapping[str, int | float] | tuple[np.ndarray, np.ndarray],
    cal_matrices: np.ndarray | Sequence[np.ndarray],
    *,
    method: Literal["auto", "direct", "iterative"] = "auto",
    tol: float = 1e-10,
    max_iter: int = 200,
    project_simplex: bool = False,
    return_bitmasks: bool = False,
    max_memory_mb: float = 256,
) -> dict[str, float] | tuple[np.ndarray, np.ndarray]:
    """Matrix-free M3 readout mitigation on observed bitstring counts."""
    mitigator = M3ReadoutMitigator(cal_matrices)
    return mitigator.apply(
        counts,
        method=method,
        tol=tol,
        max_iter=max_iter,
        project_simplex=project_simplex,
        return_bitmasks=return_bitmasks,
        max_memory_mb=max_memory_mb,
    )


def pauli_twirl_circuit(
    program: Any,
    *,
    num_samples: int = 16,
    seed: int | None = None,
) -> list[Circuit]:
    """Vectorized Pauli twirling of 2-qubit Clifford entanglers (cx, cz, cy, swap)."""
    if (
        isinstance(num_samples, bool)
        or not isinstance(num_samples, (int, np.integer))
        or int(num_samples) < 1
    ):
        raise ValidationError("num_samples must be an integer >= 1.")
    num_samples = int(num_samples)
    circuit = _to_ir(program)
    _validate_circuit_ops(circuit, label="pauli_twirl_circuit", reject_mid_measure=False)

    base_ops = circuit.operations
    twirl_positions = [i for i, op in enumerate(base_ops) if op.name in _TWIRL_TABLES]
    n_twirl = len(twirl_positions)
    if n_twirl == 0:
        return [circuit] * num_samples

    rng = np.random.default_rng(seed)
    # Vectorized sampling of (p0, p1) in {0, 1, 2, 3} for all samples and all entanglers
    pre_codes = rng.integers(0, 4, size=(num_samples, n_twirl, 2), dtype=np.int8)
    post_codes = np.empty_like(pre_codes)
    for j, pos in enumerate(twirl_positions):
        tbl = _TWIRL_TABLES[base_ops[pos].name]
        post_codes[:, j, :] = tbl[pre_codes[:, j, 0], pre_codes[:, j, 1]]

    pauli_ops = {
        (code, q): Operation(_PAULI_CODES[code], (q,))
        for code in (1, 2, 3)
        for q in range(circuit.num_qubits)
    }
    n_base = len(base_ops)
    twirled: list[Circuit] = []
    for s_idx in range(num_samples):
        ops_list: list[Operation] = []
        cursor = 0
        pre_s = pre_codes[s_idx]
        post_s = post_codes[s_idx]
        for j, pos in enumerate(twirl_positions):
            if pos > cursor:
                ops_list.extend(base_ops[cursor:pos])
            ent_op = base_ops[pos]
            q0, q1 = ent_op.qubits
            p0 = int(pre_s[j, 0])
            p1 = int(pre_s[j, 1])
            if p0 != 0:
                ops_list.append(pauli_ops[(p0, q0)])
            if p1 != 0:
                ops_list.append(pauli_ops[(p1, q1)])
            ops_list.append(ent_op)
            r0 = int(post_s[j, 0])
            r1 = int(post_s[j, 1])
            if r0 != 0:
                ops_list.append(pauli_ops[(r0, q0)])
            if r1 != 0:
                ops_list.append(pauli_ops[(r1, q1)])
            cursor = pos + 1
        if cursor < n_base:
            ops_list.extend(base_ops[cursor:])
        twirled.append(
            Circuit(
                circuit.num_qubits,
                operations=tuple(ops_list),
                num_clbits=circuit.num_clbits,
                global_phase=circuit.global_phase,
            )
        )
    return twirled


__all__ = [
    "M3ReadoutMitigator",
    "MitigationExecutor",
    "MitigationResult",
    "NoisyDensityExecutor",
    "SparsePauliLindbladModel",
    "fold_circuit_unitary",
    "mitigate_cdr",
    "mitigate_pec",
    "mitigate_readout_m3",
    "mitigate_zne",
    "mitigate_zne_grouped",
    "pauli_twirl_circuit",
]
