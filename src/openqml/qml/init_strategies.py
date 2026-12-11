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
    """Compute the fraction of circuit parameters covered by exact inverse-mirror pairs."""
    param_names = tuple(circuit.parameters)
    n_params = len(param_names)
    if n_params == 0:
        return 1.0
    mirror_pairs = _extract_exact_mirror_pairs(circuit, param_names, max_block_depth=None)
    if mirror_pairs is None:
        return 0.0
    paired_indices: set[int] = set()
    for p1, p2 in mirror_pairs:
        paired_indices.add(p1)
        paired_indices.add(p2)
    return float(len(paired_indices)) / float(n_params)


_SELF_INVERSE_FIXED_GATES = frozenset(
    {
        "x",
        "y",
        "z",
        "h",
        "cx",
        "cnot",
        "cy",
        "cz",
        "swap",
        "ccx",
        "toffoli",
        "cswap",
        "fredkin",
        "id",
        "i",
    }
)
_INVERSE_FIXED_GATE_PAIRS = {
    "s": "sdg",
    "sdg": "s",
    "t": "tdg",
    "tdg": "t",
    "sx": "sxdg",
    "sxdg": "sx",
}
_NEGATABLE_PARAM_GATES = frozenset(
    {"rx", "ry", "rz", "p", "phase", "rxx", "ryy", "rzz", "crx", "cry", "crz", "cp", "cphase"}
)
_SYMMETRIC_2Q_GATES = frozenset({"cz", "swap", "rxx", "ryy", "rzz", "cp", "cphase"})


def _match_inverse_ops(
    op_a: Any,
    op_b: Any,
    name_to_idx: dict[str, int],
    param_counts: dict[str, int],
) -> tuple[bool, tuple[int, int] | None]:
    """Check whether op_b is the exact inverse of op_a (up to negating a single free param)."""
    ga = op_a.name.lower()
    gb = op_b.name.lower()
    qa = tuple(op_a.qubits)
    qb = tuple(op_b.qubits)
    if ga == gb and ga in _SYMMETRIC_2Q_GATES and len(qa) == 2 and len(qb) == 2:
        if frozenset(qa) != frozenset(qb):
            return False, None
    elif qa != qb:
        return False, None
    params_a = tuple(getattr(op_a, "params", ()))
    params_b = tuple(getattr(op_b, "params", ()))
    if not params_a and not params_b:
        if (ga == gb and ga in _SELF_INVERSE_FIXED_GATES) or (
            _INVERSE_FIXED_GATE_PAIRS.get(ga) == gb
        ):
            return True, None
        return False, None
    if ga == gb and ga in _NEGATABLE_PARAM_GATES and len(params_a) == 1 and len(params_b) == 1:
        ea, eb = params_a[0], params_b[0]
        p_a = tuple(getattr(ea, "parameters", ()))
        p_b = tuple(getattr(eb, "parameters", ()))
        if not p_a and not p_b:
            va = float(ea.evaluate({}))
            vb = float(eb.evaluate({}))
            if abs(va + vb) < 1e-12:
                return True, None
            return False, None
        if len(p_a) == 1 and len(p_b) == 1:
            na, nb = p_a[0], p_b[0]
            if na != nb and param_counts.get(na, 0) == 1 and param_counts.get(nb, 0) == 1:
                a0 = float(ea.evaluate({na: 0.0}))
                b0 = float(eb.evaluate({nb: 0.0}))
                a1 = float(ea.evaluate({na: 1.0}))
                am1 = float(ea.evaluate({na: -1.0}))
                b1 = float(eb.evaluate({nb: 1.0}))
                bm1 = float(eb.evaluate({nb: -1.0}))
                if (
                    abs(a0) < 1e-12
                    and abs(b0) < 1e-12
                    and abs(a1 + am1) < 1e-12
                    and abs(b1 + bm1) < 1e-12
                    and abs(a1 - b1) < 1e-12
                    and abs(a1) > 1e-12
                ):
                    return True, (name_to_idx[na], name_to_idx[nb])
    return False, None


def _ops_depth(ops_slice: list[Any]) -> int:
    layers: dict[int, int] = {}
    max_d = 0
    for op in ops_slice:
        wires = tuple(op.qubits)
        if not wires:
            continue
        nxt = max((layers.get(w, 0) for w in wires), default=0) + 1
        for w in wires:
            layers[w] = nxt
        if nxt > max_d:
            max_d = nxt
    return max(1, max_d)


def _group_asap_layers(ops: list[Any]) -> list[list[Any]]:
    wire_layer: dict[int, int] = {}
    layers: list[list[Any]] = []
    for op in ops:
        wires = tuple(op.qubits)
        lvl = max((wire_layer.get(w, -1) for w in wires), default=-1) + 1
        while len(layers) <= lvl:
            layers.append([])
        layers[lvl].append(op)
        for w in wires:
            wire_layer[w] = lvl
    return layers


def _extract_exact_mirror_pairs(
    circuit: Any,
    param_names: tuple[str, ...],
    *,
    max_block_depth: int | None = None,
) -> list[tuple[int, int]] | None:
    """
    Return exact opposite-sign parameter pairs if the full circuit is inverse-mirror symmetric.
    """
    if not hasattr(circuit, "operations"):
        return None
    ops = [op for op in circuit.operations if op.name.lower() != "barrier"]
    m = len(ops)
    if m == 0 or (m % 2) != 0:
        return None

    name_to_idx = {name: i for i, name in enumerate(param_names)}
    param_counts: dict[str, int] = {}
    for op in ops:
        for expr in getattr(op, "params", ()):
            for pname in getattr(expr, "parameters", ()):
                param_counts[pname] = param_counts.get(pname, 0) + 1

    def _check_block(start: int, half: int) -> list[tuple[int, int]] | None:
        if max_block_depth is not None and _ops_depth(ops[start : start + half]) > max_block_depth:
            return None
        pairs: list[tuple[int, int]] = []
        for offset in range(half):
            ok, pair = _match_inverse_ops(
                ops[start + offset],
                ops[start + 2 * half - 1 - offset],
                name_to_idx,
                param_counts,
            )
            if not ok:
                return None
            if pair is not None:
                pairs.append(pair)
        return pairs

    # Fast path: single full-circuit inverse-mirror block V V^dagger
    full_pairs = _check_block(0, m // 2)
    if full_pairs is not None:
        return full_pairs

    # General path: partition ops into consecutive exact inverse-mirror blocks V_1 V_1^dagger ...
    memo: dict[int, list[tuple[int, int]] | None] = {m: []}

    def _solve(pos: int) -> list[tuple[int, int]] | None:
        if pos in memo:
            return memo[pos]
        max_half = (m - pos) // 2
        for half in range(max_half, 0, -1):
            block_pairs = _check_block(pos, half)
            if block_pairs is not None:
                rest = _solve(pos + 2 * half)
                if rest is not None:
                    res = block_pairs + rest
                    memo[pos] = res
                    return res
        memo[pos] = None
        return None

    op_result = _solve(0)
    if op_result is not None:
        return op_result

    # Layer-level fallback: handles commuting disjoint-qubit gates within each layer
    layers = _group_asap_layers(ops)
    n_layers = len(layers)
    if n_layers == 0 or (n_layers % 2) != 0:
        return None

    def _match_inverse_layers(
        layer_a: list[Any], layer_b: list[Any]
    ) -> list[tuple[int, int]] | None:
        if len(layer_a) != len(layer_b):
            return None
        by_qset = {frozenset(op.qubits): op for op in layer_b}
        if len(by_qset) != len(layer_b):
            return None
        pairs: list[tuple[int, int]] = []
        for op_a in layer_a:
            op_b = by_qset.get(frozenset(op_a.qubits))
            if op_b is None:
                return None
            ok, pair = _match_inverse_ops(op_a, op_b, name_to_idx, param_counts)
            if not ok:
                return None
            if pair is not None:
                pairs.append(pair)
        return pairs

    def _check_layer_block(start_l: int, half_l: int) -> list[tuple[int, int]] | None:
        if max_block_depth is not None and half_l > max_block_depth:
            return None
        pairs: list[tuple[int, int]] = []
        for offset in range(half_l):
            lp = _match_inverse_layers(
                layers[start_l + offset],
                layers[start_l + 2 * half_l - 1 - offset],
            )
            if lp is None:
                return None
            pairs.extend(lp)
        return pairs

    full_layer_pairs = _check_layer_block(0, n_layers // 2)
    if full_layer_pairs is not None:
        return full_layer_pairs

    layer_memo: dict[int, list[tuple[int, int]] | None] = {n_layers: []}

    def _solve_layers(pos_l: int) -> list[tuple[int, int]] | None:
        if pos_l in layer_memo:
            return layer_memo[pos_l]
        max_half_l = (n_layers - pos_l) // 2
        if max_block_depth is not None:
            max_half_l = min(max_half_l, max_block_depth)
        for half_l in range(max_half_l, 0, -1):
            bp = _check_layer_block(pos_l, half_l)
            if bp is not None:
                rest = _solve_layers(pos_l + 2 * half_l)
                if rest is not None:
                    res = bp + rest
                    layer_memo[pos_l] = res
                    return res
        layer_memo[pos_l] = None
        return None

    return _solve_layers(0)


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

    param_names = tuple(circuit.parameters)
    n_params = len(param_names)
    if n_params == 0:
        return np.empty(0, dtype=np.float64)
    theta = np.zeros(n_params, dtype=np.float64)

    mirror_pairs = _extract_exact_mirror_pairs(circuit, param_names, max_block_depth=block_depth)
    if mirror_pairs is not None and len(mirror_pairs) * 2 == n_params:
        phi = rng.uniform(-math.pi, math.pi, size=len(mirror_pairs))
        for j, (p1, p2) in enumerate(mirror_pairs):
            theta[p1] = phi[j] + (rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0)
            theta[p2] = -phi[j] + (rng.normal(0.0, noise_std) if noise_std > 0.0 else 0.0)
    else:
        # Non-mirrored or entangler-separated circuit: fall back to zero + Gaussian noise
        if noise_std > 0.0:
            theta = rng.normal(0.0, noise_std, size=n_params).astype(np.float64)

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
