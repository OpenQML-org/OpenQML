"""Barren-Plateau-Aware Variational Initialization & Trainability Diagnostics.

Implements:
1. `identity_block_init`: Grant et al. (2019) identity-block initialization pairing
   random half-blocks with their exact inverse plus small symmetry-breaking noise.
2. `gaussian_small_angle_init`: Wang et al. / Zhang et al. depth-scaled Gaussian
   initialization sigma = O(1 / sqrt(L)) preventing exponential variance decay.
3. `diagnose_barren_plateau`: Scale-invariant gradient variance & log-scaling
   estimator returning `TrainabilityDiagnosis` and initialization recommendations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..errors import NumericalError, ValidationError

InitStrategy = Literal["uniform", "identity_block", "gaussian"]
TrainabilityStatus = Literal["trainable", "marginal", "barren_plateau"]


@dataclass(frozen=True)
class TrainabilityDiagnosis:
    n_qubits: int
    n_params: int
    n_samples: int
    init_strategy: InitStrategy
    mean_grad_norm: float
    mean_grad_var: float
    per_param_var: np.ndarray
    observable_scale_sq: float
    log_var_scaling: float
    active_param_fraction: float
    trainability_score: float
    status: TrainabilityStatus
    recommended_strategy: InitStrategy
    exact_identity_pairing_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_qubits": int(self.n_qubits),
            "n_params": int(self.n_params),
            "n_samples": int(self.n_samples),
            "init_strategy": self.init_strategy,
            "mean_grad_norm": float(self.mean_grad_norm),
            "mean_grad_var": float(self.mean_grad_var),
            "per_param_var": [float(v) for v in self.per_param_var],
            "observable_scale_sq": float(self.observable_scale_sq),
            "log_var_scaling": None
            if not math.isfinite(self.log_var_scaling)
            else float(self.log_var_scaling),
            "active_param_fraction": float(self.active_param_fraction),
            "trainability_score": float(self.trainability_score),
            "status": self.status,
            "recommended_strategy": self.recommended_strategy,
            "exact_identity_pairing_ratio": self.exact_identity_pairing_ratio,
        }


def _make_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
            raise ValidationError("seed must be a non-negative integer, numpy Generator, or None.")
        seed = int(seed)
    return np.random.default_rng(np.random.SeedSequence(seed))


def _circuit_depth_estimate(circuit: Any, n_params: int) -> int:
    if hasattr(circuit, "operations") and hasattr(circuit, "num_qubits"):
        n_q = max(1, int(circuit.num_qubits))
        layers = [0] * n_q
        for op in circuit.operations:
            if op.name.lower() == "barrier":
                continue
            wires = tuple(op.qubits)
            if wires:
                nxt = max(layers[w] for w in wires) + 1
                for w in wires:
                    layers[w] = nxt
        return max(1, max(layers, default=1))
    return max(1, n_params)


def _param_gate_records(
    circuit: Any,
) -> tuple[tuple[str, ...], list[tuple[int, str, tuple[int, ...]]]]:
    """Extract ordered parameter names and (param_idx, gate_name, qubits) occurrences."""
    param_names = tuple(circuit.parameters)
    name_to_idx = {name: i for i, name in enumerate(param_names)}
    records: list[tuple[int, str, tuple[int, ...]]] = []
    seen: set[int] = set()
    for op in getattr(circuit, "operations", ()):
        for expr in getattr(op, "params", ()):
            for pname in getattr(expr, "parameters", ()):
                idx = name_to_idx[pname]
                if idx not in seen:
                    seen.add(idx)
                    records.append((idx, op.name.lower(), tuple(op.qubits)))
    # Append any trailing parameters not matched directly
    for i in range(len(param_names)):
        if i not in seen:
            records.append((i, "rz", (0,)))
    return param_names, records


def _compute_identity_pairing_ratio(circuit: Any) -> float:
    """Compute the true fraction of circuit parameters paired by (gate_name, qubits)."""
    param_names, records = _param_gate_records(circuit)
    n_params = len(param_names)
    if n_params == 0:
        return 1.0
    by_key: dict[tuple[str, tuple[int, ...]], int] = {}
    for _, gname, qs in records:
        by_key[(gname, qs)] = by_key.get((gname, qs), 0) + 1
    paired = sum((cnt // 2) * 2 for cnt in by_key.values())
    return float(paired) / float(n_params)


def identity_block_init(
    circuit: Any,
    *,
    block_depth: int = 2,
    noise_std: float = 1e-2,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Grant et al. (2019) identity-block initialization for barren-plateau mitigation."""
    if (
        isinstance(block_depth, bool)
        or not isinstance(block_depth, (int, np.integer))
        or int(block_depth) < 1
    ):
        raise ValidationError("block_depth must be an integer >= 1.")
    block_depth = int(block_depth)
    if (
        isinstance(noise_std, bool)
        or not isinstance(noise_std, (int, float, np.number))
        or not math.isfinite(float(noise_std))
        or float(noise_std) < 0.0
    ):
        raise ValidationError("noise_std must be finite and non-negative.")
    noise_std = float(noise_std)
    rng = _make_rng(seed)

    param_names, records = _param_gate_records(circuit)
    n_params = len(param_names)
    if n_params == 0:
        return np.empty(0, dtype=np.float64)
    theta = np.zeros(n_params, dtype=np.float64)
    n_q = max(1, int(getattr(circuit, "num_qubits", 1)))
    params_per_half = max(1, block_depth * n_q)

    # Pair parameters matching (gate_name, qubits): first try mirrored block, else greedy
    # same-(gate, qubits) pairs
    pos = 0
    while pos + 2 <= len(records):
        half = min(params_per_half, (len(records) - pos) // 2)
        if half < 1:
            break
        first_half = records[pos : pos + half]
        second_half = records[pos + half : pos + 2 * half]
        mirrored = all(
            (a[1], a[2]) == (b[1], b[2])
            for a, b in zip(first_half, reversed(second_half), strict=False)
        )
        if mirrored:
            phi = rng.uniform(-math.pi, math.pi, size=half)
            for j, (p_idx, _, _) in enumerate(first_half):
                theta[p_idx] = phi[j] + (rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0)
            for j, (p_idx, _, _) in enumerate(reversed(second_half)):
                theta[p_idx] = -phi[j] + (rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0)
            pos += 2 * half
        else:
            # Non-mirrored repeating ansatz: pair consecutive occurrences of identical (gate_name,
            # qubits)
            used: set[int] = set()
            by_key: dict[tuple[str, tuple[int, ...]], list[int]] = {}
            for p_idx, gname, qs in records[pos:]:
                by_key.setdefault((gname, qs), []).append(p_idx)
            for key_list in by_key.values():
                for j in range(0, len(key_list) - 1, 2):
                    p1, p2 = key_list[j], key_list[j + 1]
                    val = float(rng.uniform(-math.pi, math.pi))
                    theta[p1] = val + (rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0)
                    theta[p2] = -val + (rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0)
                    used.add(p1)
                    used.add(p2)
            for p_idx, _, _ in records[pos:]:
                if p_idx not in used:
                    theta[p_idx] = rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0
            pos = len(records)

    while pos < len(records):
        p_idx, _, _ = records[pos]
        theta[p_idx] = rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0
        pos += 1

    return theta


def gaussian_small_angle_init(
    circuit: Any,
    *,
    depth: int | None = None,
    scale: float | None = None,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Depth-scaled Gaussian small-angle initialization sigma = clip(scale / sqrt(L), 1e-6, pi)."""
    if depth is not None:
        if isinstance(depth, bool) or not isinstance(depth, (int, np.integer)) or int(depth) < 1:
            raise ValidationError("depth must be an integer >= 1.")
        depth = int(depth)
    if scale is not None:
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float, np.number))
            or not math.isfinite(float(scale))
            or float(scale) <= 0.0
        ):
            raise ValidationError("scale must be finite and strictly positive.")
        scale = float(scale)
    rng = _make_rng(seed)

    param_names = tuple(circuit.parameters)
    n_params = len(param_names)
    if n_params == 0:
        return np.empty(0, dtype=np.float64)

    l_eff = depth if depth is not None else _circuit_depth_estimate(circuit, n_params)
    alpha = 1.0 if scale is None else scale
    sigma = float(np.clip(alpha / math.sqrt(max(1, l_eff)), 1e-6, math.pi))
    return rng.normal(0.0, sigma, size=n_params).astype(np.float64)


def _observable_scale_sq(observable: Any, n_qubits: int) -> float:
    from ..ir.observables import Hamiltonian, PauliString

    if isinstance(observable, PauliString):
        return float(abs(observable.coefficient) ** 2)
    if isinstance(observable, Hamiltonian):
        return float(sum(abs(t.coefficient) ** 2 for t in observable.terms))
    if isinstance(observable, np.ndarray):
        return float(np.sum(np.abs(observable) ** 2) / max(1, 1 << n_qubits))
    return 1.0


def diagnose_barren_plateau(
    circuit: Any,
    observable: Any,
    *,
    n_samples: int = 16,
    init_strategy: InitStrategy = "uniform",
    seed: int | np.random.Generator | None = None,
    grad_method: Literal["auto", "adjoint", "parameter_shift"] = "auto",
) -> TrainabilityDiagnosis:
    """Estimate gradient variance scaling and recommend an initialization strategy."""
    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, (int, np.integer))
        or int(n_samples) < 2
    ):
        raise ValidationError(
            "n_samples must be an integer >= 2 to compute unbiased gradient variance."
        )
    n_samples = int(n_samples)
    if init_strategy not in {"uniform", "identity_block", "gaussian"}:
        raise ValidationError(f"Unsupported init_strategy {init_strategy!r}.")
    if grad_method not in {"auto", "adjoint", "parameter_shift"}:
        raise ValidationError(f"Unsupported grad_method {grad_method!r}.")
    rng = _make_rng(seed)

    from ..autodiff.adjoint import adjoint_vjp
    from ..sim.dense import expectation

    param_names = tuple(circuit.parameters)
    n_params = len(param_names)
    n_qubits = int(circuit.num_qubits)
    s_h_sq = _observable_scale_sq(observable, n_qubits)

    if n_params == 0:
        return TrainabilityDiagnosis(
            n_qubits=n_qubits,
            n_params=0,
            n_samples=n_samples,
            init_strategy=init_strategy,
            mean_grad_norm=0.0,
            mean_grad_var=0.0,
            per_param_var=np.empty(0, dtype=np.float64),
            observable_scale_sq=s_h_sq,
            log_var_scaling=float("-inf"),
            active_param_fraction=0.0,
            trainability_score=0.0,
            status="barren_plateau",
            recommended_strategy="gaussian",
        )
    use_adjoint = grad_method == "adjoint" or (
        grad_method == "auto" and not circuit.has_runtime_control and not circuit.has_effects
    )
    cot = np.ones((1, 1), dtype=np.float64)

    # Welford online accumulation in float64
    mean_g = np.zeros(n_params, dtype=np.float64)
    m2_g = np.zeros(n_params, dtype=np.float64)
    norm_acc = 0.0

    for m in range(n_samples):
        if init_strategy == "uniform":
            theta = rng.uniform(-math.pi, math.pi, size=n_params)
        elif init_strategy == "identity_block":
            theta = identity_block_init(circuit, seed=rng)
        else:
            theta = gaussian_small_angle_init(circuit, seed=rng)

        bindings = {name: float(val) for name, val in zip(param_names, theta, strict=False)}
        if use_adjoint:
            grad = np.asarray(
                adjoint_vjp(circuit, (observable,), bindings, cot, parameters=param_names),
                dtype=np.float64,
            ).reshape(-1)
        else:
            grad = np.empty(n_params, dtype=np.float64)
            # Central finite-difference fallback handles scaled expressions (e.g. 2*p) & multi-use
            # params
            eps_fd = 1e-6
            for k, pname in enumerate(param_names):
                bp = dict(bindings)
                bm = dict(bindings)
                bp[pname] += eps_fd
                bm[pname] -= eps_fd
                ep = float(np.real(expectation(circuit, observable, bp)))
                em = float(np.real(expectation(circuit, observable, bm)))
                grad[k] = (ep - em) / (2.0 * eps_fd)

        if not np.all(np.isfinite(grad)):
            raise NumericalError(f"Non-finite gradient encountered at sample {m}.")
        norm_acc += float(np.linalg.norm(grad))
        delta = grad - mean_g
        mean_g += delta / float(m + 1)
        m2_g += delta * (grad - mean_g)

    per_var = m2_g / float(n_samples - 1)
    mean_var = float(np.mean(per_var))
    mean_norm = norm_acc / float(n_samples)

    norm_vars = per_var / max(s_h_sq, 1e-30)
    mean_norm_var = float(np.mean(norm_vars))
    # Compare against expected single-qubit variance ~0.25 so shallow trainable circuits score high
    rel_var = mean_norm_var / 0.25
    lambda_log = math.log2(max(mean_norm_var, 1e-30)) / float(max(1, n_qubits))
    effective_rate = math.log2(max(rel_var, 1e-30)) / float(max(1, n_qubits))
    active_frac = float(np.mean(norm_vars > 1e-8))
    sigmoid_term = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, 6.0 * (effective_rate + 0.75)))))
    t_eff = float(active_frac * sigmoid_term)

    if t_eff >= 0.65 and mean_norm_var >= 1e-3:
        status: TrainabilityStatus = "trainable"
        rec: InitStrategy = "uniform"
    else:
        status = "marginal" if t_eff >= 0.30 else "barren_plateau"
        l_eff = _circuit_depth_estimate(circuit, n_params)
        rec = "identity_block" if l_eff >= 4 else "gaussian"

    return TrainabilityDiagnosis(
        n_qubits=n_qubits,
        n_params=n_params,
        n_samples=n_samples,
        init_strategy=init_strategy,
        mean_grad_norm=mean_norm,
        mean_grad_var=mean_var,
        per_param_var=per_var,
        observable_scale_sq=s_h_sq,
        log_var_scaling=lambda_log,
        active_param_fraction=active_frac,
        trainability_score=t_eff,
        status=status,
        recommended_strategy=rec,
        exact_identity_pairing_ratio=(
            _compute_identity_pairing_ratio(circuit) if init_strategy == "identity_block" else None
        ),
    )


__all__ = [
    "InitStrategy",
    "TrainabilityDiagnosis",
    "TrainabilityStatus",
    "diagnose_barren_plateau",
    "gaussian_small_angle_init",
    "identity_block_init",
]
