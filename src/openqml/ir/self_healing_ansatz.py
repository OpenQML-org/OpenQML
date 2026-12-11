"""Self-healing adaptive quantum circuit compiler for barren plateau mitigation.

Pure NumPy + native OpenQML IR / Autodiff / Statevector implementation.
Provides online trainability diagnosis (local gradient variance, entangling
gate density, empirical QFIM effective rank, and composite barren-plateau risk)
and two surgical healing passes:
  1. ``lightcone_prune``: strictly semantics-preserving backward causal
     lightcone pruning (expectation error < 1e-11).
  2. ``identity_block``: function-preserving identity-block surgical
     restructuring (calibrated shallow core + V(alpha) V^dagger(beta) blocks
     initialized at beta = alpha) to restore local gradient variance.
  3. ``auto``: adaptive combination guided by online diagnosis.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..autodiff.adjoint import AdjointPlan
from ..autodiff.geometry import QuantumMetricPlan
from ..errors import ValidationError, _require_choice
from ..sim.dense import expectation as dense_expectation
from .core import Circuit, CircuitBuilder, _require_circuit, integer
from .observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from .parameters import Parameter, expression, real

__all__ = (
    "HealingReport",
    "SelfHealingAnsatzCompiler",
    "TrainabilityDiagnosis",
)

_STRATEGIES = ("auto", "lightcone_prune", "identity_block")
_OBSERVABLE_TYPES = (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)


def _observable_num_qubits(observable: Any) -> int:
    if not isinstance(observable, _OBSERVABLE_TYPES):
        raise ValidationError(
            "observable must be a PauliString, Hamiltonian, SparsePauliString, or "
            f"SparseHamiltonian; got {type(observable).__name__}."
        )
    if isinstance(observable, PauliString):
        return len(observable.paulis)
    return observable.num_qubits


def _observable_support(observable: Any) -> tuple[int, ...]:
    """Return sorted qubit indices carrying non-identity Pauli support."""
    support: set[int] = set()
    for term in _pauli_terms(observable):
        if term.coefficient == 0.0:
            continue
        for wire, pauli in _pauli_sites(term):
            if pauli != "I":
                support.add(int(wire))
    return tuple(sorted(support))


def _dominant_pauli_map(observable: Any) -> dict[int, str]:
    """Return the per-qubit Pauli basis of the largest-magnitude non-identity term."""
    best_term = None
    best_mag = -1.0
    for term in _pauli_terms(observable):
        if term.coefficient == 0.0:
            continue
        sites = _pauli_sites(term)
        if not sites:
            continue
        mag = abs(float(term.coefficient))
        if mag > best_mag:
            best_mag = mag
            best_term = sites
    if best_term is None:
        return {}
    return {int(wire): str(pauli) for wire, pauli in best_term}


def _validate_circuit_and_observable(circuit: Circuit, observable: Any) -> int:
    _require_circuit(circuit)
    if circuit.has_effects:
        raise ValidationError(
            "SelfHealingAnsatzCompiler requires a unitary pure-state circuit without "
            "measurements, noise channels, or classical control."
        )
    obs_qubits = _observable_num_qubits(observable)
    if obs_qubits != circuit.num_qubits:
        raise ValidationError(
            f"Observable width ({obs_qubits}) does not match circuit width ({circuit.num_qubits})."
        )
    return circuit.num_qubits


def _normalize_params(
    circuit: Circuit,
    params: Mapping[str, float] | Sequence[float] | np.ndarray | None,
) -> dict[str, float]:
    """Normalize parameter bindings into a validated ``{name: float}`` mapping."""
    names = circuit.parameters
    if params is None:
        if names:
            raise ValidationError(
                f"params cannot be None for a circuit with {len(names)} parameters."
            )
        return {}
    if isinstance(params, Mapping):
        missing = [name for name in names if name not in params]
        if missing:
            raise ValidationError(f"Missing parameter bindings: {missing[:5]}.")
        return {name: float(real(params[name])) for name in names}
    if isinstance(params, (str, bytes)):
        raise ValidationError(
            f"params must be a mapping or 1D sequence of real numbers; got {type(params).__name__}."
        )
    if isinstance(params, Sequence) and not isinstance(params, np.ndarray):
        if any(isinstance(v, (bool, np.bool_)) for v in params):
            raise ValidationError("Parameter values must be finite real numbers, not booleans.")
    try:
        arr = np.asarray(params)
    except Exception as exc:
        raise ValidationError("params must be a mapping or 1D numeric sequence.") from exc
    if arr.ndim != 1 or arr.shape[0] != len(names):
        raise ValidationError(f"Expected {len(names)} parameter values; got shape {arr.shape}.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValidationError("Parameter values must be finite real numbers, not booleans.")
    return {name: float(real(arr[idx])) for idx, name in enumerate(names)}


def _backward_lightcone_mask(circuit: Circuit, observable: Any) -> tuple[bool, ...]:
    """Compute exact backward causal lightcone retention mask for circuit operations.

    An operation outside the active support set ``A`` commutes with the
    Heisenberg-evolved observable ``U_after^dagger O U_after``, so removing it
    preserves ``<0|U^dagger O U|0>`` identically.
    """
    active = set(_observable_support(observable))
    ops = circuit.operations
    keep = [False] * len(ops)
    for idx in range(len(ops) - 1, -1, -1):
        op = ops[idx]
        if op.name in {"barrier", "id"}:
            continue
        qset = set(op.qubits)
        if qset & active:
            keep[idx] = True
            active.update(qset)
    return tuple(keep)


def _prune_lightcone_circuit(circuit: Circuit, observable: Any) -> tuple[Circuit, int]:
    """Return a semantically equivalent circuit pruned to the backward causal lightcone."""
    mask = _backward_lightcone_mask(circuit, observable)
    kept_ops = tuple(op for op, keep in zip(circuit.operations, mask, strict=True) if keep)
    total_quantum_ops = sum(1 for op in circuit.operations if op.name != "barrier")
    pruned_count = total_quantum_ops - len(kept_ops)
    pruned = replace(circuit, operations=kept_ops, global_phase=expression(0.0))
    return pruned, pruned_count


def _spectral_effective_rank(eigenvalues: np.ndarray, tol: float) -> tuple[float, int, float]:
    """Compute von Neumann/Shannon spectral effective rank, numerical rank, and trace."""
    eigs = np.maximum(np.asarray(eigenvalues, dtype=np.float64), 0.0)
    trace = float(np.sum(eigs))
    numerical_rank = int(np.sum(eigs > tol))
    if trace <= tol:
        return 0.0, 0, trace
    probs = eigs / trace
    positive = probs[probs > 1e-15]
    entropy = max(0.0, float(-np.sum(positive * np.log(positive))))
    eff_rank = float(math.exp(entropy))
    return eff_rank, numerical_rank, trace


def _empirical_qfim_spectrum(
    circuit: Circuit,
    bindings: dict[str, float],
    *,
    max_exact_params: int,
    seed: int,
) -> np.ndarray:
    """Estimate empirical QFIM eigenvalues (exact for small p, orthonormal sketch for large p)."""
    n_params = len(circuit.parameters)
    if n_params == 0:
        return np.zeros(0, dtype=np.float64)
    qm = QuantumMetricPlan(circuit)
    if n_params <= max_exact_params:
        # Pure-state QFIM is 4 * Re(QGT) = 4 * Fubini-Study metric.
        f_mat = 4.0 * qm.matrix(bindings)
        f_mat = 0.5 * (f_mat + f_mat.T)
        try:
            return np.linalg.eigvalsh(f_mat)
        except np.linalg.LinAlgError as exc:
            raise ValidationError("QFIM eigendecomposition failed to converge.") from exc

    # Randomized orthonormal subspace projection for large parameter counts.
    rng = np.random.default_rng(seed + 104729)
    sketch_dim = min(n_params, max_exact_params)
    gaussian = rng.standard_normal((n_params, sketch_dim))
    q_basis, _ = np.linalg.qr(gaussian, mode="reduced")
    projected = np.empty((n_params, sketch_dim), dtype=np.float64)
    for col in range(sketch_dim):
        projected[:, col] = 4.0 * qm.matvec(bindings, q_basis[:, col])
    small = q_basis.T @ projected
    small = 0.5 * (small + small.T)
    # Rescale trace-preservingly to represent the full parameter space.
    return np.linalg.eigvalsh(small) * (n_params / sketch_dim)


def _eval_expectation(circuit: Circuit, observable: Any, bindings: Mapping[str, float]) -> float:
    return float(np.real(dense_expectation(circuit, observable, bindings)))


@dataclass(frozen=True)
class TrainabilityDiagnosis:
    """Online barren-plateau and trainability diagnosis for a parameterized circuit."""

    num_qubits: int
    num_parameters: int
    num_operations: int
    num_entangling_gates: int
    entangling_density: float
    local_grad_variance: float
    mean_grad_norm: float
    mean_sq_grad: float
    grad_variances: tuple[tuple[str, float], ...]
    qfim_effective_rank: float
    qfim_numerical_rank: int
    qfim_rank_ratio: float
    qfim_trace: float
    lightcone_gates: int
    prunable_gates: int
    barren_plateau_risk: float
    barren_plateau_detected: bool
    recommended_strategy: str
    n_probes: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_qubits": self.num_qubits,
            "num_parameters": self.num_parameters,
            "num_operations": self.num_operations,
            "num_entangling_gates": self.num_entangling_gates,
            "entangling_density": self.entangling_density,
            "local_grad_variance": self.local_grad_variance,
            "mean_grad_norm": self.mean_grad_norm,
            "mean_sq_grad": self.mean_sq_grad,
            "grad_variances": dict(self.grad_variances),
            "qfim_effective_rank": self.qfim_effective_rank,
            "qfim_numerical_rank": self.qfim_numerical_rank,
            "qfim_rank_ratio": self.qfim_rank_ratio,
            "qfim_trace": self.qfim_trace,
            "lightcone_gates": self.lightcone_gates,
            "prunable_gates": self.prunable_gates,
            "barren_plateau_risk": self.barren_plateau_risk,
            "barren_plateau_detected": self.barren_plateau_detected,
            "recommended_strategy": self.recommended_strategy,
            "n_probes": self.n_probes,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class HealingReport:
    """Structured result of a self-healing compilation pass."""

    original_circuit: Circuit
    healed_circuit: Circuit
    original_params: dict[str, float]
    healed_params: dict[str, float]
    requested_strategy: str
    strategy_applied: str
    diagnosis_before: TrainabilityDiagnosis
    diagnosis_after: TrainabilityDiagnosis
    expectation_before: float
    expectation_after: float
    expectation_error: float
    gates_before: int
    gates_after: int
    gates_pruned: int
    grad_variance_ratio: float
    risk_reduction: float
    semantics_preserved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_strategy": self.requested_strategy,
            "strategy_applied": self.strategy_applied,
            "expectation_before": self.expectation_before,
            "expectation_after": self.expectation_after,
            "expectation_error": self.expectation_error,
            "gates_before": self.gates_before,
            "gates_after": self.gates_after,
            "gates_pruned": self.gates_pruned,
            "grad_variance_ratio": self.grad_variance_ratio,
            "risk_reduction": self.risk_reduction,
            "semantics_preserved": self.semantics_preserved,
            "diagnosis_before": self.diagnosis_before.to_dict(),
            "diagnosis_after": self.diagnosis_after.to_dict(),
        }


class SelfHealingAnsatzCompiler:
    """Adaptive barren-plateau diagnosing and self-healing quantum circuit compiler."""

    def __init__(
        self,
        *,
        risk_threshold: float = 0.55,
        probe_radius: float = 0.3,
        qfim_tol: float = 1e-10,
        qfim_max_exact_params: int = 48,
        n_identity_blocks: int = 1,
        default_n_probes: int = 8,
    ) -> None:
        threshold = float(real(risk_threshold))
        if not 0.0 < threshold < 1.0:
            raise ValidationError("risk_threshold must lie strictly in (0, 1).")
        radius = float(real(probe_radius))
        if radius <= 0.0:
            raise ValidationError("probe_radius must be strictly positive.")
        tol = float(real(qfim_tol))
        if tol <= 0.0:
            raise ValidationError("qfim_tol must be strictly positive.")
        self.risk_threshold = threshold
        self.probe_radius = radius
        self.qfim_tol = tol
        self.qfim_max_exact_params = integer(qfim_max_exact_params, "qfim_max_exact_params", 1)
        self.n_identity_blocks = integer(n_identity_blocks, "n_identity_blocks", 1)
        self.default_n_probes = integer(default_n_probes, "default_n_probes", 2)

    @staticmethod
    def backward_lightcone_mask(circuit: Circuit, observable: Any) -> tuple[bool, ...]:
        """Return boolean mask of operations inside the observable's backward causal lightcone."""
        _validate_circuit_and_observable(circuit, observable)
        return _backward_lightcone_mask(circuit, observable)

    def diagnose(
        self,
        circuit: Circuit,
        observable: Any,
        params: Mapping[str, float] | Sequence[float] | np.ndarray | None,
        *,
        n_probes: int = 8,
        seed: int = 42,
    ) -> TrainabilityDiagnosis:
        """Online diagnosis of local gradient variance, entangling density, QFIM rank, and BP
        risk.
        """
        num_qubits = _validate_circuit_and_observable(circuit, observable)
        probes_count = integer(n_probes, "n_probes", 2)
        seed_val = integer(seed, "seed", 0)
        bindings = _normalize_params(circuit, params)

        param_names = circuit.parameters
        num_params = len(param_names)
        quantum_ops = [op for op in circuit.operations if op.name != "barrier"]
        num_ops = len(quantum_ops)
        num_entangling = sum(1 for op in quantum_ops if len(op.qubits) >= 2)
        entangling_density = float(num_entangling / num_ops) if num_ops > 0 else 0.0

        mask = _backward_lightcone_mask(circuit, observable)
        lightcone_gates = int(sum(mask))
        prunable_gates = max(0, num_ops - lightcone_gates)

        if num_params == 0:
            prunable_ratio = float(prunable_gates / num_ops) if num_ops > 0 else 0.0
            risk = float(np.clip(0.2 * prunable_ratio, 0.0, 1.0))
            recommended = "lightcone_prune" if prunable_gates > 0 else "none"
            return TrainabilityDiagnosis(
                num_qubits=num_qubits,
                num_parameters=0,
                num_operations=num_ops,
                num_entangling_gates=num_entangling,
                entangling_density=entangling_density,
                local_grad_variance=0.0,
                mean_grad_norm=0.0,
                mean_sq_grad=0.0,
                grad_variances=(),
                qfim_effective_rank=0.0,
                qfim_numerical_rank=0,
                qfim_rank_ratio=0.0,
                qfim_trace=0.0,
                lightcone_gates=lightcone_gates,
                prunable_gates=prunable_gates,
                barren_plateau_risk=risk,
                barren_plateau_detected=risk > self.risk_threshold,
                recommended_strategy=recommended,
                n_probes=probes_count,
                seed=seed_val,
            )

        # Build local probe batch: probe 0 is the exact operating point; remaining probes
        # sample local Gaussian perturbations around params.
        rng = np.random.default_rng(seed_val)
        base_vec = np.array([bindings[name] for name in param_names], dtype=np.float64)
        deltas = rng.normal(0.0, self.probe_radius, size=(probes_count - 1, num_params))
        probe_matrix = np.vstack([base_vec[None, :], base_vec[None, :] + deltas])
        probe_bindings = {name: probe_matrix[:, idx] for idx, name in enumerate(param_names)}

        plan = AdjointPlan(circuit, (observable,))
        cotangents = np.ones((probes_count, 1), dtype=np.float64)
        grads = np.asarray(plan.vjp(probe_bindings, cotangents), dtype=np.float64)

        per_param_var = np.var(grads, axis=0, ddof=1)
        local_grad_var = float(np.mean(per_param_var))
        mean_grad_norm = float(np.mean(np.linalg.norm(grads, axis=1)))
        mean_sq_grad = float(np.mean(grads**2))
        grad_variances = tuple(
            (name, float(per_param_var[idx])) for idx, name in enumerate(param_names)
        )

        eigs = _empirical_qfim_spectrum(
            circuit,
            bindings,
            max_exact_params=self.qfim_max_exact_params,
            seed=seed_val,
        )
        eff_rank, num_rank, qfim_trace = _spectral_effective_rank(eigs, self.qfim_tol)
        spec_dim = max(int(eigs.size), 1)
        rank_ratio = float(np.clip(eff_rank / spec_dim, 0.0, 1.0))

        # Composite barren-plateau risk score in [0, 1]:
        #   1) Vanishing gradient signal (dominant factor)
        grad_signal = max(local_grad_var, 0.5 * mean_sq_grad)
        grad_risk = 1.0 / (1.0 + (grad_signal / 0.015) ** 0.8)

        #   2) Empirical QFIM rank collapse / degeneracy
        trace_activity = 1.0 - math.exp(-qfim_trace / max(float(num_params), 1.0))
        qfim_risk = 1.0 - rank_ratio * trace_activity

        #   3) Structural entanglement depth & out-of-lightcone redundancy
        depth_factor = 1.0 - math.exp(-num_entangling / max(2.0 * num_qubits, 1.0))
        prunable_ratio = float(prunable_gates / num_ops) if num_ops > 0 else 0.0
        struct_risk = float(
            np.clip(0.65 * entangling_density * depth_factor + 0.35 * prunable_ratio, 0.0, 1.0)
        )

        bp_risk = float(np.clip(0.58 * grad_risk + 0.22 * qfim_risk + 0.20 * struct_risk, 0.0, 1.0))
        bp_detected = bp_risk > self.risk_threshold

        if bp_detected and prunable_gates > 0:
            recommended = "lightcone_prune+identity_block"
        elif bp_detected:
            recommended = "identity_block"
        elif prunable_gates > 0:
            recommended = "lightcone_prune"
        else:
            recommended = "none"

        return TrainabilityDiagnosis(
            num_qubits=num_qubits,
            num_parameters=num_params,
            num_operations=num_ops,
            num_entangling_gates=num_entangling,
            entangling_density=entangling_density,
            local_grad_variance=local_grad_var,
            mean_grad_norm=mean_grad_norm,
            mean_sq_grad=mean_sq_grad,
            grad_variances=grad_variances,
            qfim_effective_rank=eff_rank,
            qfim_numerical_rank=num_rank,
            qfim_rank_ratio=rank_ratio,
            qfim_trace=qfim_trace,
            lightcone_gates=lightcone_gates,
            prunable_gates=prunable_gates,
            barren_plateau_risk=bp_risk,
            barren_plateau_detected=bp_detected,
            recommended_strategy=recommended,
            n_probes=probes_count,
            seed=seed_val,
        )

    def _build_identity_block_ansatz(
        self,
        num_qubits: int,
        active_qubits: tuple[int, ...],
        observable: Any,
        target_expectation: float,
        seed: int,
    ) -> tuple[Circuit, dict[str, float]]:
        """Construct a function-preserving shallow core + identity-initialized V(a) V^dagger(b)
        blocks.
        """
        if not active_qubits:
            return Circuit(num_qubits), {}

        rng = np.random.default_rng(seed)
        core_builder = CircuitBuilder(num_qubits)
        core_param_names: list[str] = []
        for q in active_qubits:
            ry_name = f"heal_core_ry_{q}"
            rz_name = f"heal_core_rz_{q}"
            core_builder.ry(Parameter(ry_name), q)
            core_builder.rz(Parameter(rz_name), q)
            core_param_names.extend((ry_name, rz_name))
        core_circuit = core_builder.build()

        # Calibrate shallow core parameters to match target_expectation.
        core_params, residual = self._calibrate_core_params(
            core_circuit, active_qubits, observable, target_expectation, rng
        )

        # Build full healed circuit: calibrated shallow core + identity blocks V(a) V^dagger(b).
        full_builder = CircuitBuilder(num_qubits)
        for q in active_qubits:
            full_builder.ry(Parameter(f"heal_core_ry_{q}"), q)
            full_builder.rz(Parameter(f"heal_core_rz_{q}"), q)

        healed_params = dict(core_params)
        for blk in range(self.n_identity_blocks):
            f_rxx_names: list[tuple[str, str, int, int]] = []
            for idx in range(len(active_qubits) - 1):
                qa, qb = active_qubits[idx], active_qubits[idx + 1]
                f_name = f"heal_ib{blk}_f_rxx_{qa}_{qb}"
                b_name = f"heal_ib{blk}_b_rxx_{qa}_{qb}"
                full_builder.rxx(Parameter(f_name), qa, qb)
                f_rxx_names.append((f_name, b_name, qa, qb))

            f_ry_names: list[tuple[str, str, int]] = []
            for q in active_qubits:
                f_name = f"heal_ib{blk}_f_ry_{q}"
                b_name = f"heal_ib{blk}_b_ry_{q}"
                full_builder.ry(Parameter(f_name), q)
                f_ry_names.append((f_name, b_name, q))

            # Exact reverse adjoint V^dagger(beta) with independent parameters beta initialized =
            # alpha.
            for f_name, b_name, q in reversed(f_ry_names):
                full_builder.ry(-Parameter(b_name), q)
                val = float(rng.uniform(-0.25, 0.25))
                healed_params[f_name] = val
                healed_params[b_name] = val

            for f_name, b_name, qa, qb in reversed(f_rxx_names):
                full_builder.rxx(-Parameter(b_name), qa, qb)
                val = float(rng.uniform(-0.25, 0.25))
                healed_params[f_name] = val
                healed_params[b_name] = val

        healed_circuit = full_builder.build()

        # If target_expectation lay outside product-state energies (e.g. an entangled
        # multi-term Hamiltonian eigenstate), refine via adjoint gradient descent on the full
        # circuit.
        if residual > 1e-9:
            healed_params = self._refine_entangled_expectation(
                healed_circuit, observable, healed_params, target_expectation, seed=seed
            )

        return healed_circuit, healed_params

    def _calibrate_core_params(
        self,
        core_circuit: Circuit,
        active_qubits: tuple[int, ...],
        observable: Any,
        target_expectation: float,
        rng: np.random.Generator,
    ) -> tuple[dict[str, float], float]:
        """Find shallow core parameters matching target_expectation with non-vanishing slope."""
        names = core_circuit.parameters
        pauli_map = _dominant_pauli_map(observable)
        pivot = active_qubits[0]

        def make_aligned_vec(pivot_ry: float, pivot_rz: float) -> np.ndarray:
            vec = np.zeros(len(names), dtype=np.float64)
            name_to_idx = {n: i for i, n in enumerate(names)}
            for q in active_qubits:
                if q == pivot:
                    vec[name_to_idx[f"heal_core_ry_{q}"]] = pivot_ry
                    vec[name_to_idx[f"heal_core_rz_{q}"]] = pivot_rz
                else:
                    basis = pauli_map.get(q, "Z")
                    if basis == "X":
                        vec[name_to_idx[f"heal_core_ry_{q}"]] = 0.5 * math.pi
                    elif basis == "Y":
                        vec[name_to_idx[f"heal_core_ry_{q}"]] = 0.5 * math.pi
                        vec[name_to_idx[f"heal_core_rz_{q}"]] = 0.5 * math.pi
            return vec

        def eval_vec(vec: np.ndarray) -> float:
            b = {name: float(vec[i]) for i, name in enumerate(names)}
            return _eval_expectation(core_circuit, observable, b)

        # Structured pivot candidates first (preserves O(1) slope without cos^(n-1) decay).
        pivot_basis = pauli_map.get(pivot, "Z")
        if pivot_basis == "X":
            structured = [
                make_aligned_vec(-0.5 * math.pi, 0.0),
                make_aligned_vec(0.0, 0.0),
                make_aligned_vec(0.5 * math.pi, 0.0),
            ]
        elif pivot_basis == "Y":
            structured = [
                make_aligned_vec(0.5 * math.pi, -0.5 * math.pi),
                make_aligned_vec(0.5 * math.pi, 0.0),
                make_aligned_vec(0.5 * math.pi, 0.5 * math.pi),
            ]
        else:
            structured = [
                make_aligned_vec(0.0, 0.0),
                make_aligned_vec(0.5 * math.pi, 0.0),
                make_aligned_vec(math.pi, 0.0),
            ]

        candidates: list[tuple[np.ndarray, float]] = [(v, eval_vec(v)) for v in structured]

        def find_bracket(pool: list[tuple[np.ndarray, float]]):
            lo_pair = None
            hi_pair = None
            for vec, val in pool:
                if val <= target_expectation:
                    if lo_pair is None or val > lo_pair[1]:
                        lo_pair = (vec, val)
                if val >= target_expectation:
                    if hi_pair is None or val < hi_pair[1]:
                        hi_pair = (vec, val)
            return lo_pair, hi_pair

        lo_pair, hi_pair = find_bracket(candidates)
        if lo_pair is None or hi_pair is None:
            for _ in range(24):
                v = rng.uniform(-math.pi, math.pi, size=len(names))
                candidates.append((v, eval_vec(v)))
            lo_pair, hi_pair = find_bracket(candidates)

        if lo_pair is not None and hi_pair is not None:
            v_lo, f_lo = lo_pair
            v_hi, f_hi = hi_pair
            if abs(f_lo - target_expectation) <= 1e-13:
                best_vec, best_err = v_lo, abs(f_lo - target_expectation)
            elif abs(f_hi - target_expectation) <= 1e-13:
                best_vec, best_err = v_hi, abs(f_hi - target_expectation)
            else:
                t_lo, t_hi = 0.0, 1.0
                best_vec = v_lo
                best_err = abs(f_lo - target_expectation)
                for _ in range(60):
                    t_mid = 0.5 * (t_lo + t_hi)
                    v_mid = (1.0 - t_mid) * v_lo + t_mid * v_hi
                    f_mid = eval_vec(v_mid)
                    err = abs(f_mid - target_expectation)
                    if err < best_err:
                        best_err = err
                        best_vec = v_mid
                    if err < 1e-13:
                        break
                    if f_mid < target_expectation:
                        t_lo = t_mid
                    else:
                        t_hi = t_mid
            return {name: float(best_vec[i]) for i, name in enumerate(names)}, best_err

        # Pick closest candidate if target lies outside product-state range.
        best_vec, best_val = min(candidates, key=lambda pair: abs(pair[1] - target_expectation))
        return {name: float(best_vec[i]) for i, name in enumerate(names)}, abs(
            best_val - target_expectation
        )

    def _refine_entangled_expectation(
        self,
        circuit: Circuit,
        observable: Any,
        params: dict[str, float],
        target_expectation: float,
        *,
        seed: int = 42,
    ) -> dict[str, float]:
        """Damped Newton/gradient refinement when target_expectation requires entanglement."""
        names = circuit.parameters
        init_vec = np.array([params[n] for n in names], dtype=np.float64)
        plan = AdjointPlan(circuit, (observable,))
        cotangent = np.ones((1, 1), dtype=np.float64)
        rng = np.random.default_rng(seed + 7919)

        best_vec = init_vec.copy()
        best_err = abs(_eval_expectation(circuit, observable, params) - target_expectation)

        for restart in range(6):
            vec = init_vec.copy() if restart == 0 else rng.uniform(-0.8, 0.8, size=len(names))
            stalled = 0
            for _ in range(150):
                cur_map = {n: float(vec[i]) for i, n in enumerate(names)}
                cur_val = _eval_expectation(circuit, observable, cur_map)
                diff = cur_val - target_expectation
                err = abs(diff)
                if err < best_err:
                    best_err = err
                    best_vec = vec.copy()
                if err < 1e-10:
                    return {n: float(best_vec[i]) for i, n in enumerate(names)}
                grad = np.asarray(plan.vjp((cur_map,), cotangent), dtype=np.float64)[0]
                gnorm_sq = float(np.dot(grad, grad))
                if gnorm_sq < 1e-14:
                    # Escape stationary product-state extremum or identity-block saddle point.
                    vec = vec + rng.normal(0.0, 0.25, size=len(names))
                    stalled += 1
                    if stalled >= 3:
                        break
                    continue
                damping = max(1e-14, min(1e-8, 0.1 * gnorm_sq))
                step = (diff / (gnorm_sq + damping)) * grad
                step_norm = float(np.linalg.norm(step))
                if step_norm > 0.6:
                    step *= 0.6 / step_norm
                alpha = 1.0
                accepted = False
                for _ in range(6):
                    cand = vec - alpha * step
                    cand_map = {n: float(cand[i]) for i, n in enumerate(names)}
                    cand_val = _eval_expectation(circuit, observable, cand_map)
                    if abs(cand_val - target_expectation) < err:
                        vec = cand
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    vec = vec - 0.1 * step
            if best_err < 1e-10:
                break

        return {n: float(best_vec[i]) for i, n in enumerate(names)}

    def heal(
        self,
        circuit: Circuit,
        observable: Any,
        params: Mapping[str, float] | Sequence[float] | np.ndarray | None,
        *,
        strategy: str = "auto",
        seed: int = 42,
    ) -> HealingReport:
        """Apply self-healing compilation pass to mitigate barren plateaus."""
        num_qubits = _validate_circuit_and_observable(circuit, observable)
        chosen = _require_choice(strategy, _STRATEGIES, "strategy")
        seed_val = integer(seed, "seed", 0)
        orig_bindings = _normalize_params(circuit, params)

        exp_before = _eval_expectation(circuit, observable, orig_bindings)
        diag_before = self.diagnose(
            circuit,
            observable,
            orig_bindings,
            n_probes=self.default_n_probes,
            seed=seed_val,
        )
        gates_before = diag_before.num_operations

        if chosen == "lightcone_prune":
            healed_circuit, _ = _prune_lightcone_circuit(circuit, observable)
            healed_bindings = {name: orig_bindings[name] for name in healed_circuit.parameters}
            applied = "lightcone_prune"
            tol_semantics = 1e-11
        elif chosen == "identity_block":
            active_qubits = _observable_support(observable)
            healed_circuit, healed_bindings = self._build_identity_block_ansatz(
                num_qubits,
                active_qubits,
                observable,
                exp_before,
                seed_val,
            )
            applied = "identity_block"
            tol_semantics = 1e-8
        else:
            # strategy == "auto"
            pruned_circuit, pruned_count = _prune_lightcone_circuit(circuit, observable)
            pruned_bindings = {name: orig_bindings[name] for name in pruned_circuit.parameters}
            if pruned_count > 0:
                diag_pruned = self.diagnose(
                    pruned_circuit,
                    observable,
                    pruned_bindings,
                    n_probes=self.default_n_probes,
                    seed=seed_val,
                )
                if not diag_pruned.barren_plateau_detected:
                    healed_circuit = pruned_circuit
                    healed_bindings = pruned_bindings
                    applied = "lightcone_prune"
                    tol_semantics = 1e-11
                else:
                    active_qubits = _observable_support(observable)
                    healed_circuit, healed_bindings = self._build_identity_block_ansatz(
                        num_qubits,
                        active_qubits,
                        observable,
                        exp_before,
                        seed_val,
                    )
                    applied = "lightcone_prune+identity_block"
                    tol_semantics = 1e-8
            elif not diag_before.barren_plateau_detected:
                healed_circuit = circuit
                healed_bindings = dict(orig_bindings)
                applied = "none"
                tol_semantics = 1e-11
            else:
                active_qubits = _observable_support(observable)
                healed_circuit, healed_bindings = self._build_identity_block_ansatz(
                    num_qubits,
                    active_qubits,
                    observable,
                    exp_before,
                    seed_val,
                )
                applied = "identity_block"
                tol_semantics = 1e-8

        exp_after = _eval_expectation(healed_circuit, observable, healed_bindings)
        exp_error = float(abs(exp_after - exp_before))
        diag_after = self.diagnose(
            healed_circuit,
            observable,
            healed_bindings,
            n_probes=self.default_n_probes,
            seed=seed_val,
        )
        gates_after = diag_after.num_operations
        gates_pruned = max(0, gates_before - gates_after)
        grad_var_ratio = float(
            diag_after.local_grad_variance / max(diag_before.local_grad_variance, 1e-15)
        )
        risk_reduction = float(diag_before.barren_plateau_risk - diag_after.barren_plateau_risk)

        return HealingReport(
            original_circuit=circuit,
            healed_circuit=healed_circuit,
            original_params=dict(orig_bindings),
            healed_params=dict(healed_bindings),
            requested_strategy=chosen,
            strategy_applied=applied,
            diagnosis_before=diag_before,
            diagnosis_after=diag_after,
            expectation_before=exp_before,
            expectation_after=exp_after,
            expectation_error=exp_error,
            gates_before=gates_before,
            gates_after=gates_after,
            gates_pruned=gates_pruned,
            grad_variance_ratio=grad_var_ratio,
            risk_reduction=risk_reduction,
            semantics_preserved=exp_error < tol_semantics,
        )
