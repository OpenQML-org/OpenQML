"""Unified cross-framework error mitigation pipeline: Adaptive ZNE, Sparse Pauli-Lindblad PEC, and
Ridge CDR.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from .._math import as_ir_circuit as _to_ir
from ..errors import ResourceError, ValidationError
from ..ir.core import CHANNEL_GATES, Circuit, Operation
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Expression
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


def _is_diagonal_observable(observable: PauliString | Hamiltonian) -> bool:
    terms = (observable,) if isinstance(observable, PauliString) else observable.terms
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
        noisy = Circuit(
            circuit.num_qubits, num_clbits=circuit.num_clbits, global_phase=circuit.global_phase
        )
        virtual_indices = getattr(circuit, "_pec_virtual_op_indices", ())
        for idx, op in enumerate(circuit.operations):
            if op.condition is not None or op.blocks or op.name in _CONTROL_FLOW_OPS:
                raise ValidationError(
                    f"NoisyDensityExecutor does not support control flow or classical "
                    f"operation {op.name!r}."
                )
            noisy = noisy.append(op)
            if (
                idx in virtual_indices
                or op.name in {"barrier", "measure", "reset", "id"}
                or op.name in CHANNEL_GATES
            ):
                continue
            if len(op.qubits) == 1 and self.single_qubit_error > 0.0:
                noisy = noisy.depolarizing(self.single_qubit_error, op.qubits[0])
            elif len(op.qubits) >= 2 and self.two_qubit_error > 0.0:
                # Independent local depolarizing on each participating qubit of a multi-qubit gate
                for q in op.qubits:
                    noisy = noisy.depolarizing(self.two_qubit_error, q)
        return noisy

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
        means = np.empty(len(circuits), dtype=np.float64)
        ses = np.empty(len(circuits), dtype=np.float64)
        obs_mat = None
        for idx, c in enumerate(circuits):
            if obs_mat is None:
                obs_mat = self._obs_matrix(observable, c.num_qubits)
            rho = np.asarray(density_matrix(self._inject_noise(c)), dtype=np.complex128)
            val = float(np.real(np.trace(rho @ obs_mat)))
            if shots is not None and shots > 0:
                obs_bound = float(np.linalg.norm(obs_mat, ord=2))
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
) -> None:
    if circuit.parameters:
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
    ops = [op for op in circuit.operations if op.name not in {"barrier", "measure"}]
    # Group each unitary gate with any immediately-following noise channels so folding
    # never attempts to take the unitary inverse of non-unitary quantum channels.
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

    d = len(unitary_blocks)
    if d == 0 or abs(scale_factor - 1.0) < 1e-9:
        cleaned = Circuit(
            circuit.num_qubits,
            operations=tuple(ops),
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )
        return cleaned, 1.0

    k = int(math.floor(d * (scale_factor - 1.0) / 2.0 + 0.5))
    n_full, s = divmod(k, d)
    eff_scale = 1.0 + (2.0 * k) / d

    if strategy == "global":
        out = Circuit(
            circuit.num_qubits, num_clbits=circuit.num_clbits, global_phase=circuit.global_phase
        )
        for op in ops:
            out = out.append(op)
        for _ in range(n_full):
            for u_op, ch_ops in reversed(unitary_blocks):
                for io in Circuit(circuit.num_qubits, operations=(u_op,)).inverse().operations:
                    out = out.append(io)
                for ch in ch_ops:
                    out = out.append(ch)
            for u_op, ch_ops in unitary_blocks:
                out = out.append(u_op)
                for ch in ch_ops:
                    out = out.append(ch)
        if s > 0:
            sub_blocks = unitary_blocks[:s]
            for u_op, ch_ops in reversed(sub_blocks):
                for io in Circuit(circuit.num_qubits, operations=(u_op,)).inverse().operations:
                    out = out.append(io)
                for ch in ch_ops:
                    out = out.append(ch)
            for u_op, ch_ops in sub_blocks:
                out = out.append(u_op)
                for ch in ch_ops:
                    out = out.append(ch)
        return out, eff_scale

    # Local gate folding
    rng = np.random.default_rng(seed)
    chosen = (
        set(range(s))
        if strategy == "local_left"
        else set(rng.choice(d, size=s, replace=False).tolist())
    )
    out = Circuit(
        circuit.num_qubits, num_clbits=circuit.num_clbits, global_phase=circuit.global_phase
    )
    for ch in leading_channels:
        out = out.append(ch)
    for idx, (u_op, ch_ops) in enumerate(unitary_blocks):
        folds = n_full + (1 if idx in chosen else 0)
        out = out.append(u_op)
        for ch in ch_ops:
            out = out.append(ch)
        if folds > 0:
            inv_op = Circuit(circuit.num_qubits, operations=(u_op,)).inverse().operations
            for _ in range(folds):
                for io in inv_op:
                    out = out.append(io)
                for ch in ch_ops:
                    out = out.append(ch)
                out = out.append(u_op)
                for ch in ch_ops:
                    out = out.append(ch)
    return out, eff_scale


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
    if extrapolator not in ("richardson", "exponential", "linear"):
        raise ValidationError("extrapolator must be 'richardson', 'exponential', or 'linear'.")
    if folding not in ("global", "local_left", "local_random"):
        raise ValidationError("folding must be 'global', 'local_left', or 'local_random'.")
    circuit = _to_ir(program)
    _validate_mitigation_inputs(circuit, observable, shots, label="mitigate_zne")
    _validate_circuit_ops(circuit, label="mitigate_zne", observable=observable)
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

    d_unitary = sum(
        1
        for op in circuit.operations
        if op.name not in {"barrier", "measure", "reset"} and op.name not in CHANNEL_GATES
    )
    if d_unitary == 0:
        cleaned, _ = fold_circuit_unitary(circuit, 1.0, strategy=folding, seed=seed)
        raw_vals, raw_ses = executor.run_expectation([cleaned], observable, shots=shots)
        vals, ses = _validate_executor_output(raw_vals, raw_ses, 1, label="mitigate_zne")
        unmit = float(vals[0])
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
    folded_circuits: list[Circuit] = []
    eff_scales: list[float] = []
    seen_req_scales: list[float] = []
    used_ks: set[int] = set()
    for i, sf in enumerate(scales):
        req_is_dup = any(abs(sf - prev) < 1e-12 for prev in seen_req_scales)
        target_sf = sf
        if d_unitary > 0:
            k_cand = (
                0 if abs(sf - 1.0) < 1e-9 else int(math.floor(d_unitary * (sf - 1.0) / 2.0 + 0.5))
            )
            if not req_is_dup and k_cand in used_ks:
                while k_cand in used_ks:
                    k_cand += 1
                target_sf = 1.0 + (2.0 * k_cand) / d_unitary
            used_ks.add(k_cand)
        seen_req_scales.append(sf)
        fc, es = fold_circuit_unitary(
            circuit, target_sf, strategy=folding, seed=None if seed is None else seed + i
        )
        folded_circuits.append(fc)
        eff_scales.append(es)

    lam = np.asarray(eff_scales, dtype=np.float64)
    raw_vals, raw_ses = executor.run_expectation(folded_circuits, observable, shots=shots)
    vals, ses = _validate_executor_output(
        raw_vals, raw_ses, len(folded_circuits), label="mitigate_zne"
    )
    unmit = float(vals[int(np.argmin(lam))])

    if extrapolator == "linear":
        if np.ptp(lam) < 1e-12:
            raise ValidationError(
                "Effective scale factors must contain at least 2 distinct values for linear ZNE."
            )
        # Weighted linear regression E(lambda) = a + b * lambda
        w = 1.0 / np.maximum(ses * ses, 1e-12)
        X = np.column_stack([np.ones_like(lam), lam])
        XtW = X.T * w
        xtwx = XtW @ X
        try:
            proj = np.linalg.solve(xtwx, XtW)
        except np.linalg.LinAlgError:
            proj = np.linalg.pinv(xtwx) @ XtW
        beta = proj @ vals
        val0 = float(beta[0])
        se0 = float(math.sqrt(float(np.sum((proj[0] ** 2) * (ses**2))))) if np.any(ses > 0) else 0.0
        overhead = float(np.sum(np.abs(proj[0])) ** 2)
    elif extrapolator == "exponential":
        if np.ptp(lam) < 1e-12:
            raise ValidationError(
                "Effective scale factors must contain at least 2 distinct values for "
                "exponential ZNE."
            )
        # Fit E(lambda) = a + b * exp(-alpha * lambda) via stabilized profile search over alpha > 0
        w = 1.0 / np.maximum(ses * ses, 1e-12)
        w_sum = float(np.sum(w))
        mean_const = float(np.sum(w * vals) / w_sum)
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
            X_lin = np.column_stack([np.ones_like(lam), lam])
            XtW_lin = X_lin.T * w
            xtwx_lin = XtW_lin @ X_lin
            try:
                proj_lin = np.linalg.solve(xtwx_lin, XtW_lin)
            except np.linalg.LinAlgError:
                proj_lin = np.linalg.pinv(xtwx_lin) @ XtW_lin
            beta_lin = proj_lin @ vals
            val_lin = float(beta_lin[0])
            sse_lin = float(np.sum(w * (vals - X_lin @ beta_lin) ** 2))
            w0_lin = proj_lin[0]
            sse_const = float(np.sum(w * (vals - mean_const) ** 2))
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
                best_sse = sse_lin
                best_val = val_lin
                best_w0 = w0_lin
                for alpha in alphas:
                    basis = np.exp(-alpha * lam)
                    X = np.column_stack([np.ones_like(lam), basis])
                    XtW = X.T * w
                    xtwx = XtW @ X
                    if np.linalg.cond(xtwx) > 1e10:
                        continue
                    try:
                        proj = np.linalg.solve(xtwx, XtW)
                    except np.linalg.LinAlgError:
                        continue
                    w0 = proj[0] + proj[1]
                    l1_amp = float(np.sum(np.abs(w0)))
                    if l1_amp > 20.0:
                        continue
                    ab = proj @ vals
                    resid = vals - (X @ ab)
                    sse = float(np.sum(w * resid * resid))
                    if sse_const > 0.0 and sse > 0.5 * sse_const and l1_amp > 4.0:
                        continue
                    if sse < best_sse:
                        best_sse = sse
                        best_val = float(ab[0] + ab[1])
                        best_w0 = w0
            val0 = best_val
            se0 = (
                float(math.sqrt(float(np.sum((best_w0**2) * (ses**2))))) if np.any(ses > 0) else 0.0
            )
            overhead = float(np.sum(np.abs(best_w0)) ** 2)
    elif extrapolator == "richardson":
        # Barycentric Lagrange weights at lambda = 0: c_j = prod_{k != j} lam_k / (lam_k - lam_j)
        m = len(lam)
        coeffs = np.ones(m, dtype=np.float64)
        for j in range(m):
            for k in range(m):
                if k != j:
                    diff = lam[k] - lam[j]
                    if abs(diff) < 1e-12:
                        raise ValidationError(
                            "Effective scale factors must be distinct for Richardson extrapolation."
                        )
                    coeffs[j] *= lam[k] / diff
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


@dataclass(frozen=True)
class SparsePauliLindbladModel:
    """Sparse Pauli-Lindblad noise rates lambda_k >= 0 per qubit/gate for PEC."""

    single_qubit_rates: tuple[float, float, float] = (0.001, 0.001, 0.001)  # (lam_X, lam_Y, lam_Z)
    two_qubit_rate: float = 0.005  # per-Pauli local rate on each qubit of a 2Q gate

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
) -> MitigationResult:
    """Probabilistic Error Cancellation (PEC) via Sparse Pauli-Lindblad quasi-probability sampling.

    Inverts Lambda(rho) = prod_k ((1 + e^{-2 lam_k})/2 I + (1 - e^{-2 lam_k})/2 P_k)
    via unbiased Monte Carlo with log-space gamma budget guard (ResourceError if gamma >
    max_overhead).
    """
    if (
        isinstance(num_samples, bool)
        or not isinstance(num_samples, (int, np.integer))
        or int(num_samples) < 1
    ):
        raise ValidationError("num_samples must be an integer >= 1.")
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

    # Compute exact log(gamma) = 2 * sum_{l, k} lambda_{l, k}
    op_channels = [noise_model.layer_rates(op) for op in circuit.operations]
    log_gamma = 2.0 * sum(r for ch in op_channels for (_, _, r) in ch)
    if log_gamma > math.log(max_overhead) or 2.0 * log_gamma > 700.0:
        gamma_str = f"{math.exp(log_gamma):.2f}" if log_gamma < 700.0 else f"exp({log_gamma:.2f})"
        raise ResourceError(
            f"PEC sampling overhead gamma = {gamma_str} exceeds max_overhead="
            f"{max_overhead} or float64 precision."
        )
    gamma = math.exp(log_gamma)

    pauli_mul = {
        ("i", "i"): "i",
        ("i", "x"): "x",
        ("i", "y"): "y",
        ("i", "z"): "z",
        ("x", "i"): "x",
        ("x", "x"): "i",
        ("x", "y"): "z",
        ("x", "z"): "y",
        ("y", "i"): "y",
        ("y", "x"): "z",
        ("y", "y"): "i",
        ("y", "z"): "x",
        ("z", "i"): "z",
        ("z", "x"): "y",
        ("z", "y"): "x",
        ("z", "z"): "i",
    }
    sampled_circuits: list[Circuit] = []
    signs = np.empty(num_samples, dtype=np.float64)
    for s_idx in range(num_samples):
        c = Circuit(
            circuit.num_qubits, num_clbits=circuit.num_clbits, global_phase=circuit.global_phase
        )
        sign = 1.0
        virtual_indices: set[int] = set()
        for op, ch in zip(circuit.operations, op_channels, strict=False):
            c = c.append(op)
            net_pauli: dict[int, str] = {}
            for q, axis, rate in ch:
                # Sample Pauli insertion with probability (1 - e^{-2 rate}) / 2
                p_ins = 0.5 * (1.0 - math.exp(-2.0 * rate))
                if rng.random() < p_ins:
                    net_pauli[q] = pauli_mul[(net_pauli.get(q, "i"), axis)]
                    sign = -sign
            for q, axis in net_pauli.items():
                if axis != "i":
                    virtual_indices.add(len(c.operations))
                    c = c.gate(axis, q)
        if virtual_indices:
            object.__setattr__(c, "_pec_virtual_op_indices", frozenset(virtual_indices))
        sampled_circuits.append(c)
        signs[s_idx] = sign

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
        method="pec_pauli_lindblad",
        diagnostics={"gamma": gamma, "num_samples": num_samples},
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
    if (
        isinstance(max_non_clifford, bool)
        or not isinstance(max_non_clifford, (int, np.integer))
        or int(max_non_clifford) < 0
    ):
        raise ValidationError("max_non_clifford must be an integer >= 0.")
    if (
        isinstance(ridge_alpha, bool)
        or not isinstance(ridge_alpha, (int, float, np.number))
        or not math.isfinite(float(ridge_alpha))
        or float(ridge_alpha) < 0.0
    ):
        raise ValidationError("ridge_alpha must be finite and >= 0.0.")
    circuit = _to_ir(program)
    _validate_mitigation_inputs(circuit, observable, shots, label="mitigate_cdr")
    _validate_circuit_ops(circuit, label="mitigate_cdr", observable=observable)
    rng = np.random.default_rng(seed)

    # Identify non-Clifford gate indices (parameterized rotations/u/controlled rotations +
    # fixed/multi-qubit non-Clifford gates t/tdg/ch/ccx/cswap/unitary)
    controlled_param_non_clifford = {"crx", "cry", "crz", "cp"}
    param_non_clifford = {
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
    fixed_non_clifford = {"t", "tdg", "ch", "ccx", "cswap", "unitary"}
    non_clifford = [
        i
        for i, op in enumerate(circuit.operations)
        if op.name in param_non_clifford or op.name in fixed_non_clifford
    ]
    clifford_t_replacements = ("s", "sdg", "z", "id")
    clifford_1q_replacements = ("s", "sdg", "h", "x", "y", "z", "id")
    clifford_2q_replacements = ("cx", "cz", "cy", "swap")

    train_circuits: list[Circuit] = []
    for _ in range(num_training_circuits):
        # Always replace at least one non-Clifford gate when present so training circuits
        # are never exact clones of the target circuit.
        keep_count = min(max(len(non_clifford) - 1, 0), max_non_clifford)
        keep_set = (
            set(rng.choice(non_clifford, size=keep_count, replace=False).tolist())
            if keep_count > 0
            else set()
        )
        ops_new: list[Operation] = []
        for i, op in enumerate(circuit.operations):
            if i in non_clifford and i not in keep_set:
                if op.name in {"t", "tdg"}:
                    cliff_name = clifford_t_replacements[int(rng.integers(0, 4))]
                    ops_new.append(Operation(cliff_name, op.qubits))
                elif op.name == "ch":
                    cliff_name = clifford_2q_replacements[
                        int(rng.integers(0, len(clifford_2q_replacements)))
                    ]
                    ops_new.append(Operation(cliff_name, op.qubits))
                elif op.name in {"ccx", "cswap"}:
                    q0, q1, q2 = op.qubits
                    templates = (
                        (Operation("cx", (q0, q2)), Operation("cx", (q1, q2))),
                        (Operation("cz", (q0, q2)), Operation("cz", (q1, q2))),
                        (Operation("cx", (q0, q1)), Operation("cz", (q1, q2))),
                        (Operation("swap", (q1, q2)), Operation("cz", (q0, q1))),
                    )
                    ops_new.extend(templates[int(rng.integers(0, len(templates)))])
                elif op.name == "unitary":
                    if len(op.qubits) == 1:
                        cliff_name = clifford_1q_replacements[
                            int(rng.integers(0, len(clifford_1q_replacements)))
                        ]
                        ops_new.append(Operation(cliff_name, op.qubits))
                    elif len(op.qubits) == 2:
                        cliff_name = clifford_2q_replacements[
                            int(rng.integers(0, len(clifford_2q_replacements)))
                        ]
                        ops_new.append(Operation(cliff_name, op.qubits))
                    else:
                        for q in op.qubits:
                            cliff_name = clifford_1q_replacements[
                                int(rng.integers(0, len(clifford_1q_replacements)))
                            ]
                            ops_new.append(Operation(cliff_name, (q,)))
                        for j in range(len(op.qubits) - 1):
                            cliff_2q = clifford_2q_replacements[int(rng.integers(0, 2))]
                            ops_new.append(Operation(cliff_2q, (op.qubits[j], op.qubits[j + 1])))
                else:
                    # Controlled rotations (crx/cry/crz/cp) are Clifford only at multiples of pi;
                    # single-qubit and Pauli-product rotations are Clifford at multiples of pi/2.
                    step = math.pi if op.name in controlled_param_non_clifford else 0.5 * math.pi
                    snapped_params = []
                    for p in op.params:
                        ang = float(p.evaluate({})) if isinstance(p, Expression) else float(p)
                        k_near = int(round(ang / step))
                        if rng.random() < 0.3:
                            k_near += int(rng.choice([-1, 1]))
                        snapped_params.append(k_near * step)
                    ops_new.append(Operation(op.name, op.qubits, tuple(snapped_params)))
            else:
                ops_new.append(op)
        train_circuits.append(
            Circuit(circuit.num_qubits, operations=tuple(ops_new), num_clbits=circuit.num_clbits)
        )

    def _strip_effects(circ: Circuit, *, strip_channels: bool) -> Circuit:
        kept = tuple(
            op
            for op in circ.operations
            if op.name not in {"barrier", "measure"}
            and (not strip_channels or op.name not in CHANNEL_GATES)
        )
        return Circuit(
            circ.num_qubits,
            operations=kept,
            num_clbits=circ.num_clbits,
            global_phase=circ.global_phase,
        )

    eval_train_circuits = [_strip_effects(c, strip_channels=False) for c in train_circuits]
    eval_target_circuit = _strip_effects(circuit, strip_channels=False)
    y_exact = np.array(
        [
            float(exact_expectation(_strip_effects(c, strip_channels=True), observable))
            for c in train_circuits
        ],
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


__all__ = [
    "MitigationExecutor",
    "MitigationResult",
    "NoisyDensityExecutor",
    "SparsePauliLindbladModel",
    "fold_circuit_unitary",
    "mitigate_cdr",
    "mitigate_pec",
    "mitigate_zne",
]
