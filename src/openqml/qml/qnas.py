"""Differentiable Quantum Neural Architecture Search (QNAS) and structured circuit pruning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..autodiff import adjoint_vjp
from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes
from ..errors import ValidationError, _require_choice, _require_instance
from ..ir import Circuit, Operation
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_terms,
)
from ..ir.parameters import Expression
from ..sim import expectations_batch, statevector
from ..sim.dense import _numpy_pauli_expectation

_VALID_SINGLE_QUBIT_OPS = ("rx", "ry", "rz", "identity")
_VALID_ENTANGLER_OPS = ("cx_ring", "cx_linear", "cz_ring", "rzz_ring")
_VALID_TAU_SCHEDULES = ("exponential", "linear", "cosine")
_VALID_PRUNE_STRATEGIES = ("magnitude", "fisher", "gradient", "hybrid")
_ROTATION_GATES = frozenset(
    {"rx", "ry", "rz", "rxx", "ryy", "rzz", "p", "u", "crx", "cry", "crz", "cp"}
)
_CONTROLLED_PAULI_ROTATION_GATES = frozenset({"crx", "cry", "crz"})

ObservableType = PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian


def _softmax(logits: np.ndarray, tau: float) -> np.ndarray:
    scaled = logits / float(tau)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=-1, keepdims=True)


def _validate_observable(observable: Any, n_qubits: int) -> ObservableType:
    if observable is None:
        return PauliString("Z" * n_qubits)
    if not isinstance(observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        raise ValidationError(
            "observable must be a PauliString, Hamiltonian, SparsePauliString, or "
            "SparseHamiltonian."
        )
    terms = _pauli_terms(observable)
    if not terms:
        raise ValidationError("observable must contain at least one term.")
    for term in terms:
        width = term.num_qubits if isinstance(term, SparsePauliString) else len(term.paulis)
        if width != n_qubits:
            raise ValidationError(
                f"observable qubit width ({width}) must match circuit n_qubits ({n_qubits})."
            )
    return observable


def _validate_dataset(
    X: Any,
    y: Any,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(X, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    if x_arr.ndim != 2 or x_arr.shape[0] == 0 or x_arr.shape[1] == 0:
        raise ValidationError(f"{name} features X must be a non-empty 2D array with >= 1 feature.")
    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr[:, 0]
    if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValidationError(
            f"{name} y must be 1D with length {x_arr.shape[0]}; got shape {y_arr.shape}."
        )
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValidationError(f"{name} X and y must contain only finite values.")
    return x_arr, y_arr


def _entangler_pairs(n_qubits: int, topology: str) -> list[tuple[int, int]]:
    if n_qubits < 2:
        return []
    if topology == "cx_linear":
        return [(q, q + 1) for q in range(n_qubits - 1)]
    if n_qubits == 2:
        return [(0, 1)]
    return [(q, (q + 1) % n_qubits) for q in range(n_qubits)]


def _wrapped_angle_distance(angle: float, *, period: float = 2.0 * np.pi) -> float:
    half = 0.5 * period
    return float(abs((angle + half) % period - half))


def _param_expr(pname: str) -> Expression:
    return Expression(terms=((pname, 1.0),), constant=0.0)


def _const_expr(val: float) -> Expression:
    return Expression(terms=(), constant=float(val))


def _circuit_structural_metrics(circuit: Circuit) -> tuple[int, int, int]:
    """Compute (gate_count, two_qubit_count, depth) in a single O(G) pass."""
    ops = circuit.operations
    gate_count = len(ops)
    if gate_count == 0:
        return 0, 0, 0
    two_qubit_count = 0
    qubit_depth = [0] * circuit.num_qubits
    max_depth = 0
    for op in ops:
        qs = op.qubits
        nq = len(qs)
        if nq == 2:
            two_qubit_count += 1
            q0, q1 = qs[0], qs[1]
            d = (qubit_depth[q0] if qubit_depth[q0] >= qubit_depth[q1] else qubit_depth[q1]) + 1
            qubit_depth[q0] = d
            qubit_depth[q1] = d
        elif nq == 1:
            q0 = qs[0]
            d = qubit_depth[q0] + 1
            qubit_depth[q0] = d
        elif nq > 2:
            d = max(qubit_depth[q] for q in qs) + 1
            for q in qs:
                qubit_depth[q] = d
        else:
            continue
        if d > max_depth:
            max_depth = d
    return gate_count, two_qubit_count, max_depth


class _CompiledObservable:
    """Precomputed vectorized Pauli observable operator for dense statevector batches."""

    __slots__ = ("n_qubits", "has_diag", "is_pure_diag", "diag", "off_terms")

    def __init__(self, obs: ObservableType, n_qubits: int) -> None:
        self.n_qubits = n_qubits
        dim = 1 << n_qubits
        idx = np.arange(dim, dtype=np.int64)
        diag = np.zeros(dim, dtype=np.float64)
        has_diag = False
        off_terms: list[tuple[np.ndarray, np.ndarray]] = []

        for term in _pauli_terms(obs):
            coeff = float(term.coefficient)
            x_mask = 0
            z_mask = 0
            y_count = 0
            if isinstance(term, SparsePauliString):
                for q, p in term.sites:
                    bit = 1 << (n_qubits - 1 - q)
                    if p == "X":
                        x_mask |= bit
                    elif p == "Z":
                        z_mask |= bit
                    elif p == "Y":
                        x_mask |= bit
                        z_mask |= bit
                        y_count += 1
            else:
                for q, p in enumerate(term.paulis):
                    bit = 1 << (n_qubits - 1 - q)
                    if p == "X":
                        x_mask |= bit
                    elif p == "Z":
                        z_mask |= bit
                    elif p == "Y":
                        x_mask |= bit
                        z_mask |= bit
                        y_count += 1

            if z_mask == 0:
                signs = np.ones(dim, dtype=np.float64)
            else:
                v = idx & z_mask
                parity = np.zeros(dim, dtype=np.int64)
                tmp = z_mask
                while tmp:
                    lsb = tmp & -tmp
                    parity ^= (v & lsb) != 0
                    tmp ^= lsb
                signs = np.where(parity == 0, 1.0, -1.0)

            if x_mask == 0:
                diag += coeff * signs
                has_diag = True
            else:
                perm = idx ^ x_mask
                phase = (coeff * ((-1j) ** y_count)) * signs
                off_terms.append((perm, phase))

        self.has_diag = has_diag
        self.is_pure_diag = len(off_terms) == 0
        self.diag = diag if has_diag else None
        self.off_terms = tuple(off_terms)

    def apply(self, psi: np.ndarray) -> np.ndarray:
        if self.has_diag:
            out = psi * self.diag
        else:
            out = np.zeros_like(psi)
        for perm, phase in self.off_terms:
            out += psi[..., perm] * phase
        return out

    def expectation(self, psi: np.ndarray) -> np.ndarray:
        if self.is_pure_diag:
            if not self.has_diag:
                return np.zeros(psi.shape[:-1], dtype=np.float64)
            probs = psi.real * psi.real + psi.imag * psi.imag
            return np.sum(probs * self.diag, axis=-1)
        o_psi = self.apply(psi)
        return np.sum(psi.real * o_psi.real + psi.imag * o_psi.imag, axis=-1)


def _compile_cx_permutation(
    n_qubits: int, pairs: Sequence[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return (gather_idx, inv_gather_idx) for a sequence of CNOT gates."""
    dim = 1 << n_qubits
    fwd = np.arange(dim, dtype=np.int64)
    for ctrl, tgt in pairs:
        ctrl_bit = 1 << (n_qubits - 1 - ctrl)
        tgt_bit = 1 << (n_qubits - 1 - tgt)
        mask = (fwd & ctrl_bit) != 0
        fwd[mask] ^= tgt_bit
    gather = np.empty(dim, dtype=np.int64)
    gather[fwd] = np.arange(dim, dtype=np.int64)
    return gather, fwd


def _compile_cz_diagonal(n_qubits: int, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """Return real +/-1 diagonal vector for a sequence of CZ gates."""
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    parity = np.zeros(dim, dtype=np.int64)
    for q0, q1 in pairs:
        b0 = 1 << (n_qubits - 1 - q0)
        b1 = 1 << (n_qubits - 1 - q1)
        parity ^= ((idx & b0) != 0) & ((idx & b1) != 0)
    return np.where(parity == 0, 1.0, -1.0)


def _compile_rzz_signs(n_qubits: int, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    """Return (n_pairs, 2**n_qubits) +/-1 ZZ parity matrix for RZZ gates."""
    dim = 1 << n_qubits
    if not pairs:
        return np.empty((0, dim), dtype=np.float64)
    idx = np.arange(dim, dtype=np.int64)
    signs = np.empty((len(pairs), dim), dtype=np.float64)
    for e_idx, (q0, q1) in enumerate(pairs):
        b0 = 1 << (n_qubits - 1 - q0)
        b1 = 1 << (n_qubits - 1 - q1)
        diff = ((idx & b0) != 0) ^ ((idx & b1) != 0)
        signs[e_idx] = np.where(diff, -1.0, 1.0)
    return signs


def _encode_feature_states(
    X: np.ndarray | None,
    n_qubits: int,
    *,
    encode_features: bool,
) -> np.ndarray:
    """Build initial statevector batch of shape (n_samples, 2**n_qubits)."""
    dim = 1 << n_qubits
    if not encode_features or X is None:
        psi = np.zeros((1, dim), dtype=np.complex128)
        psi[0, 0] = 1.0
        return psi

    n_samples, n_feats = X.shape
    angles = np.empty((n_samples, n_qubits), dtype=np.float64)
    if n_feats <= n_qubits:
        for q in range(n_qubits):
            angles[:, q] = X[:, q % n_feats]
    else:
        for q in range(n_qubits):
            angles[:, q] = np.mean(X[:, q::n_qubits], axis=1)

    half = 0.5 * angles
    cos_h = np.cos(half)
    sin_h = np.sin(half)
    state = np.ones((n_samples, 1), dtype=np.float64)
    for q in range(n_qubits):
        c_col = cos_h[:, q : q + 1]
        s_col = sin_h[:, q : q + 1]
        out = np.empty((n_samples, state.shape[1] * 2), dtype=np.float64)
        out[:, 0::2] = state * c_col
        out[:, 1::2] = state * s_col
        state = out
    return state.astype(np.complex128)


@dataclass(frozen=True)
class _CandidatePlan:
    """Cached deduplicated candidate schedule for a fixed base architecture."""

    unique_c1: np.ndarray
    unique_ce: np.ndarray
    slots: tuple[tuple[str, tuple[int, ...], tuple[tuple[int, int], ...]], ...]
    sq_groups: tuple[tuple[tuple[np.ndarray, tuple[tuple[int, str, np.ndarray], ...]], ...], ...]
    ent_groups: tuple[tuple[tuple[str, np.ndarray], ...], ...]


@dataclass(frozen=True)
class QNASConfig:
    """Configuration for DARTS-style differentiable quantum architecture search."""

    n_qubits: int = 2
    n_layers: int = 2
    single_qubit_ops: tuple[str, ...] = _VALID_SINGLE_QUBIT_OPS
    entangler_ops: tuple[str, ...] = _VALID_ENTANGLER_OPS
    steps: int = 30
    inner_steps: int = 2
    lr_theta: float = 0.1
    lr_alpha: float = 0.1
    tau_start: float = 1.0
    tau_end: float = 0.2
    tau_schedule: str = "exponential"
    l2_reg: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.n_qubits, (bool, np.bool_))
            or not isinstance(self.n_qubits, (int, np.integer))
            or int(self.n_qubits) < 1
        ):
            raise ValidationError("n_qubits must be an integer >= 1.")
        object.__setattr__(self, "n_qubits", int(self.n_qubits))
        if (
            isinstance(self.n_layers, (bool, np.bool_))
            or not isinstance(self.n_layers, (int, np.integer))
            or int(self.n_layers) < 1
        ):
            raise ValidationError("n_layers must be an integer >= 1.")
        object.__setattr__(self, "n_layers", int(self.n_layers))
        if isinstance(self.single_qubit_ops, (str, bytes)):
            raise ValidationError(
                f"single_qubit_ops must be a sequence of gate names, not "
                f"{type(self.single_qubit_ops).__name__}."
            )
        try:
            sq_ops = tuple(self.single_qubit_ops)
        except TypeError as exc:
            raise ValidationError(
                f"single_qubit_ops must be a non-empty subset of {_VALID_SINGLE_QUBIT_OPS}."
            ) from exc
        if not sq_ops or any(
            not isinstance(op, str) or op not in _VALID_SINGLE_QUBIT_OPS for op in sq_ops
        ):
            raise ValidationError(
                f"single_qubit_ops must be a non-empty subset of {_VALID_SINGLE_QUBIT_OPS}."
            )
        if len(set(sq_ops)) != len(sq_ops):
            raise ValidationError("single_qubit_ops must not contain duplicates.")
        object.__setattr__(self, "single_qubit_ops", sq_ops)

        if isinstance(self.entangler_ops, (str, bytes)):
            raise ValidationError(
                f"entangler_ops must be a sequence of entangler names, not "
                f"{type(self.entangler_ops).__name__}."
            )
        try:
            ent_ops = tuple(self.entangler_ops)
        except TypeError as exc:
            raise ValidationError(
                f"entangler_ops must be a non-empty subset of {_VALID_ENTANGLER_OPS}."
            ) from exc
        if not ent_ops or any(
            not isinstance(op, str) or op not in _VALID_ENTANGLER_OPS for op in ent_ops
        ):
            raise ValidationError(
                f"entangler_ops must be a non-empty subset of {_VALID_ENTANGLER_OPS}."
            )
        if len(set(ent_ops)) != len(ent_ops):
            raise ValidationError("entangler_ops must not contain duplicates.")
        object.__setattr__(self, "entangler_ops", ent_ops)
        if (
            isinstance(self.steps, (bool, np.bool_))
            or not isinstance(self.steps, (int, np.integer))
            or int(self.steps) < 1
        ):
            raise ValidationError("steps must be an integer >= 1.")
        object.__setattr__(self, "steps", int(self.steps))
        if (
            isinstance(self.inner_steps, (bool, np.bool_))
            or not isinstance(self.inner_steps, (int, np.integer))
            or int(self.inner_steps) < 1
        ):
            raise ValidationError("inner_steps must be an integer >= 1.")
        object.__setattr__(self, "inner_steps", int(self.inner_steps))
        for name, val in (
            ("lr_theta", self.lr_theta),
            ("lr_alpha", self.lr_alpha),
            ("tau_start", self.tau_start),
            ("tau_end", self.tau_end),
        ):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.integer, np.floating))
                or not np.isfinite(val)
                or float(val) <= 0.0
            ):
                raise ValidationError(f"{name} must be a finite positive float.")
        _require_choice(self.tau_schedule, _VALID_TAU_SCHEDULES, "tau_schedule")
        if (
            isinstance(self.l2_reg, (bool, np.bool_))
            or not isinstance(self.l2_reg, (int, float, np.integer, np.floating))
            or not np.isfinite(self.l2_reg)
            or float(self.l2_reg) < 0.0
        ):
            raise ValidationError("l2_reg must be a finite non-negative float.")
        if self.seed is not None and (
            isinstance(self.seed, (bool, np.bool_))
            or not isinstance(self.seed, (int, np.integer))
            or int(self.seed) < 0
        ):
            raise ValidationError(
                f"seed must be a non-negative integer or None; got {self.seed!r}."
            )


@dataclass(frozen=True)
class QNASReport:
    """Output summary from differentiable quantum architecture search."""

    train_losses: tuple[float, ...]
    val_losses: tuple[float, ...]
    arch_probs: dict[str, np.ndarray]
    selected_ops: dict[str, Any]
    exported_circuit: Circuit
    gate_count: int
    two_qubit_count: int
    theta: dict[str, float]
    final_tau: float


@dataclass(frozen=True)
class PruningReport:
    """Output summary from structured quantum circuit pruning."""

    pruned_circuit: Circuit
    kept_indices: tuple[int, ...]
    pruned_indices: tuple[int, ...]
    compression_ratio: float
    state_fidelity: float
    expectation_drift: float
    rebound_params: dict[str, float]
    gate_scores: tuple[float, ...]


class DifferentiableQuantumNAS:
    """DARTS-style continuous relaxation differentiable quantum neural architecture search.

    Search space per layer:
    - Single-qubit candidate gates per qubit: ``rx``, ``ry``, ``rz``, ``identity``.
    - Inter-qubit entangler topologies: ``cx_ring``, ``cx_linear``, ``cz_ring``, ``rzz_ring``.

    Expectation values of candidate subcircuits are mixed via ``softmax(alpha / tau)``.
    Inner optimization updates variational parameters ``theta`` using ``adjoint_vjp``,
    while outer optimization updates architecture logits ``alpha`` on the validation set
    using exact softmax-weighted gradients.
    """

    def __init__(
        self,
        config: QNASConfig,
        observable: ObservableType | None = None,
    ) -> None:
        self.config = _require_instance(config, QNASConfig, "config")
        self.observable = _validate_observable(observable, self.config.n_qubits)
        self._rng = np.random.default_rng(self.config.seed)

        n_1q = len(self.config.single_qubit_ops)
        n_ent = len(self.config.entangler_ops)
        self.alpha_1q = np.zeros((self.config.n_layers, self.config.n_qubits, n_1q), dtype=float)
        self.alpha_ent = np.zeros((self.config.n_layers, n_ent), dtype=float)

        self.theta: dict[str, float] = {}
        self._init_theta()
        self._current_tau: float = float(self.config.tau_start)

        self._pairs_cache: dict[str, tuple[tuple[int, int], ...]] = {
            ent: tuple(_entangler_pairs(self.config.n_qubits, ent))
            for ent in self.config.entangler_ops
        }
        self._ent_canonical: tuple[str, ...] = self._build_canonical_entangler_keys()
        self._obs_cache: dict[int, tuple[ObservableType, _CompiledObservable]] = {}
        self._ent_op_tables: dict[str, Any] | None = None
        self._param_expr_cache: dict[str, Expression] = {}
        self._plan_cache: dict[tuple[tuple[int, ...], tuple[int, ...]], _CandidatePlan] = {}

        # Precompute parameter name lookup tables to avoid per-step string formatting
        self._theta_1q_names: tuple[tuple[tuple[str | None, ...], ...], ...] = tuple(
            tuple(
                tuple(
                    None if op == "identity" else f"theta_1q_l{layer}_q{q}_{op}"
                    for op in self.config.single_qubit_ops
                )
                for q in range(self.config.n_qubits)
            )
            for layer in range(self.config.n_layers)
        )
        rzz_n_pairs = len(self._pairs_cache.get("rzz_ring", ()))
        self._theta_rzz_names: tuple[tuple[str, ...], ...] = tuple(
            tuple(f"theta_ent_l{layer}_rzz_e{e_idx}" for e_idx in range(rzz_n_pairs))
            for layer in range(self.config.n_layers)
        )

    def _build_canonical_entangler_keys(self) -> tuple[str, ...]:
        n_q = self.config.n_qubits
        keys: list[str] = []
        for ent in self.config.entangler_ops:
            if n_q < 2:
                keys.append("empty")
            elif n_q == 2 and ent in ("cx_ring", "cx_linear"):
                keys.append("cx_2q")
            else:
                keys.append(ent)
        return tuple(keys)

    def _get_ent_tables(self) -> dict[str, Any]:
        if self._ent_op_tables is not None:
            return self._ent_op_tables
        n_q = self.config.n_qubits
        tables: dict[str, Any] = {}
        for ent in self.config.entangler_ops:
            pairs = self._pairs_cache[ent]
            if not pairs:
                tables[ent] = None
            elif ent in ("cx_ring", "cx_linear"):
                tables[ent] = _compile_cx_permutation(n_q, pairs)
            elif ent == "cz_ring":
                tables[ent] = _compile_cz_diagonal(n_q, pairs)
            elif ent == "rzz_ring":
                tables[ent] = _compile_rzz_signs(n_q, pairs)
        self._ent_op_tables = tables
        return tables

    def _get_compiled_observable(self, obs: ObservableType) -> _CompiledObservable:
        key = id(obs)
        cached = self._obs_cache.get(key)
        if cached is not None and cached[0] is obs:
            return cached[1]
        self._obs_cache.clear()
        compiled = _CompiledObservable(obs, self.config.n_qubits)
        self._obs_cache[key] = (obs, compiled)
        return compiled

    def _init_theta(self) -> None:
        self.theta.clear()
        for layer in range(self.config.n_layers):
            for q in range(self.config.n_qubits):
                for op in self.config.single_qubit_ops:
                    if op != "identity":
                        pname = f"theta_1q_l{layer}_q{q}_{op}"
                        self.theta[pname] = float(self._rng.uniform(-0.3, 0.3))
            if "rzz_ring" in self.config.entangler_ops:
                pairs = _entangler_pairs(self.config.n_qubits, "rzz_ring")
                for e_idx in range(len(pairs)):
                    pname = f"theta_ent_l{layer}_rzz_e{e_idx}"
                    self.theta[pname] = float(self._rng.uniform(-0.2, 0.2))

    def _temperature(self, step: int) -> float:
        if self.config.steps <= 1:
            return float(self.config.tau_end)
        frac = float(step) / float(self.config.steps - 1)
        t0, t1 = float(self.config.tau_start), float(self.config.tau_end)
        if self.config.tau_schedule == "exponential":
            return float(math.exp((1.0 - frac) * math.log(t0) + frac * math.log(t1)))
        if self.config.tau_schedule == "linear":
            return float((1.0 - frac) * t0 + frac * t1)
        return float(t1 + 0.5 * (t0 - t1) * (1.0 + math.cos(math.pi * frac)))

    def current_probs(self, tau: float | None = None) -> dict[str, np.ndarray]:
        t = self._current_tau if tau is None else float(tau)
        if not np.isfinite(t) or t <= 0.0:
            raise ValidationError(f"tau must be a finite positive float; got {t}.")
        return {
            "single_qubit": _softmax(self.alpha_1q, t),
            "entangler": _softmax(self.alpha_ent, t),
        }

    def _get_param_expr(self, pname: str) -> Expression:
        expr = self._param_expr_cache.get(pname)
        if expr is None:
            expr = _param_expr(pname)
            self._param_expr_cache[pname] = expr
        return expr

    def _build_circuit(
        self,
        choices_1q: np.ndarray,
        choices_ent: np.ndarray,
        *,
        encode_features: bool,
        skip_identity: bool = False,
        bind_theta: bool = False,
    ) -> Circuit:
        n_q = self.config.n_qubits
        n_l = self.config.n_layers
        sq_ops = self.config.single_qubit_ops
        ent_ops = self.config.entangler_ops
        pairs_cache = self._pairs_cache
        theta = self.theta
        get_pexpr = self._get_param_expr
        sq_names = self._theta_1q_names
        rzz_names = self._theta_rzz_names

        ops: list[Operation] = []
        if encode_features:
            for q in range(n_q):
                ops.append(Operation("ry", (q,), (get_pexpr(f"__x_{q}"),)))

        for layer in range(n_l):
            c1_row = choices_1q[layer]
            layer_sq_names = sq_names[layer]
            for q in range(n_q):
                k = int(c1_row[q])
                op_name = sq_ops[k]
                if op_name == "identity":
                    if not skip_identity:
                        ops.append(Operation("id", (q,)))
                else:
                    pname = layer_sq_names[q][k]
                    assert pname is not None
                    pexpr = _const_expr(theta[pname]) if bind_theta else get_pexpr(pname)
                    ops.append(Operation(op_name, (q,), (pexpr,)))

            ent_name = ent_ops[int(choices_ent[layer])]
            pairs = pairs_cache[ent_name]
            if ent_name in ("cx_ring", "cx_linear"):
                for q0, q1 in pairs:
                    ops.append(Operation("cx", (q0, q1)))
            elif ent_name == "cz_ring":
                for q0, q1 in pairs:
                    ops.append(Operation("cz", (q0, q1)))
            elif ent_name == "rzz_ring":
                layer_rzz = rzz_names[layer]
                for e_idx, (q0, q1) in enumerate(pairs):
                    pname = layer_rzz[e_idx]
                    pexpr = _const_expr(theta[pname]) if bind_theta else get_pexpr(pname)
                    ops.append(Operation("rzz", (q0, q1), (pexpr,)))

        return Circuit(n_q, tuple(ops))

    def _make_bindings_batch(
        self,
        X: np.ndarray | None,
        circuit: Circuit,
    ) -> list[dict[str, float]]:
        c_params = set(circuit.parameters)
        theta_sub = {k: v for k, v in self.theta.items() if k in c_params}
        if X is None:
            return [dict(theta_sub)]
        n_samples, n_feats = X.shape
        n_q = self.config.n_qubits
        x_names = [(q, f"__x_{q}") for q in range(n_q) if f"__x_{q}" in c_params]
        batch: list[dict[str, float]] = []
        for i in range(n_samples):
            b = dict(theta_sub)
            for q, x_name in x_names:
                b[x_name] = (
                    float(X[i, q % n_feats]) if n_feats <= n_q else float(np.mean(X[i, q::n_q]))
                )
            batch.append(b)
        return batch

    def _get_candidate_plan(
        self,
        base_1q: np.ndarray,
        base_ent: np.ndarray,
    ) -> _CandidatePlan:
        """Build or retrieve cached deduplicated candidate plan for a base architecture."""
        base_1q_flat = tuple(int(v) for v in base_1q.flat)
        base_ent_flat = tuple(int(v) for v in base_ent.flat)
        cache_key = (base_1q_flat, base_ent_flat)
        cached = self._plan_cache.get(cache_key)
        if cached is not None:
            return cached

        n_l = self.config.n_layers
        n_q = self.config.n_qubits
        sq_ops = self.config.single_qubit_ops
        ent_ops = self.config.entangler_ops
        n_1q = len(sq_ops)
        n_ent = len(ent_ops)
        ent_canon = self._ent_canonical
        base_ent_canon = tuple(ent_canon[v] for v in base_ent_flat)

        unique_map: dict[tuple[tuple[int, ...], tuple[str, ...]], int] = {}
        unique_c1_list: list[np.ndarray] = []
        unique_ce_list: list[np.ndarray] = []

        def _register(
            c1: np.ndarray, ce: np.ndarray, key: tuple[tuple[int, ...], tuple[str, ...]]
        ) -> int:
            uid = unique_map.get(key)
            if uid is None:
                uid = len(unique_c1_list)
                unique_map[key] = uid
                unique_c1_list.append(c1)
                unique_ce_list.append(ce)
            return uid

        base_uid = _register(base_1q, base_ent, (base_1q_flat, base_ent_canon))
        slots: list[tuple[str, tuple[int, ...], tuple[tuple[int, int], ...]]] = []

        for layer in range(n_l):
            row_offset = layer * n_q
            for q in range(n_q):
                base_k = int(base_1q[layer, q])
                pos = row_offset + q
                cands: list[tuple[int, int]] = []
                for k in range(n_1q):
                    if k == base_k:
                        uid = base_uid
                    else:
                        c1 = base_1q.copy()
                        c1[layer, q] = k
                        key_1q = base_1q_flat[:pos] + (k,) + base_1q_flat[pos + 1 :]
                        uid = _register(c1, base_ent, (key_1q, base_ent_canon))
                    cands.append((k, uid))
                slots.append(("1q", (layer, q), tuple(cands)))

            base_ek = int(base_ent[layer])
            cands_e: list[tuple[int, int]] = []
            for k in range(n_ent):
                if k == base_ek:
                    uid = base_uid
                else:
                    key_ent = base_ent_canon[:layer] + (ent_canon[k],) + base_ent_canon[layer + 1 :]
                    if key_ent == base_ent_canon:
                        uid = base_uid
                    else:
                        ce = base_ent.copy()
                        ce[layer] = k
                        uid = _register(base_1q, ce, (base_1q_flat, key_ent))
                cands_e.append((k, uid))
            slots.append(("ent", (layer,), tuple(cands_e)))

        unique_c1 = np.stack(unique_c1_list, axis=0)
        unique_ce = np.stack(unique_ce_list, axis=0)

        sq_groups: list[tuple[tuple[np.ndarray, tuple[tuple[int, str, np.ndarray], ...]], ...]] = []
        ent_groups: list[tuple[tuple[str, np.ndarray], ...]] = []
        for layer in range(n_l):
            layer_sq: list[tuple[np.ndarray, tuple[tuple[int, str, np.ndarray], ...]]] = []
            for q in range(n_q):
                op_ids = unique_c1[:, layer, q].copy()
                non_id = []
                for k, op_name in enumerate(sq_ops):
                    if op_name == "identity":
                        continue
                    grp = np.flatnonzero(op_ids == k)
                    if grp.size > 0:
                        non_id.append((k, op_name, grp))
                layer_sq.append((op_ids, tuple(non_id)))
            sq_groups.append(tuple(layer_sq))

            ent_ids = unique_ce[:, layer]
            e_grps: list[tuple[str, np.ndarray]] = []
            for k, ent_name in enumerate(ent_ops):
                if not self._pairs_cache[ent_name]:
                    continue
                grp = np.flatnonzero(ent_ids == k)
                if grp.size > 0:
                    e_grps.append((ent_name, grp))
            ent_groups.append(tuple(e_grps))

        plan = _CandidatePlan(
            unique_c1=unique_c1,
            unique_ce=unique_ce,
            slots=tuple(slots),
            sq_groups=tuple(sq_groups),
            ent_groups=tuple(ent_groups),
        )
        if len(self._plan_cache) >= 32:
            self._plan_cache.clear()
        self._plan_cache[cache_key] = plan
        return plan

    def _eval_candidates_dense(
        self,
        psi_init: np.ndarray,
        y: np.ndarray | None,
        compiled_obs: _CompiledObservable,
        plan: _CandidatePlan,
        probs_1q: np.ndarray,
        probs_ent: np.ndarray,
        *,
        need_theta_grad: bool,
    ) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
        """Vectorized batched forward + adjoint pass over all deduplicated candidates."""
        n_u = plan.unique_c1.shape[0]
        n_samples = psi_init.shape[0]
        n_q = self.config.n_qubits
        n_l = self.config.n_layers
        n_1q = len(self.config.single_qubit_ops)
        dim = 1 << n_q
        ent_tables = self._get_ent_tables()
        theta = self.theta
        sq_names = self._theta_1q_names
        rzz_names = self._theta_rzz_names

        psi = np.broadcast_to(psi_init[None, :, :], (n_u, n_samples, dim)).copy()

        sq_unitaries: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]] = []
        rzz_phase_cache: list[np.ndarray | None] = [None] * n_l

        for layer in range(n_l):
            layer_sq_groups = plan.sq_groups[layer]
            layer_sq_names = sq_names[layer]
            layer_u: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = []

            for q in range(n_q):
                op_ids, non_id_groups = layer_sq_groups[q]
                if not non_id_groups:
                    layer_u.append(None)
                    continue

                u00_lut = np.ones(n_1q, dtype=np.complex128)
                u01_lut = np.zeros(n_1q, dtype=np.complex128)
                u10_lut = np.zeros(n_1q, dtype=np.complex128)
                u11_lut = np.ones(n_1q, dtype=np.complex128)
                q_names = layer_sq_names[q]

                for k, op_name, _ in non_id_groups:
                    pname = q_names[k]
                    assert pname is not None
                    ang = 0.5 * theta[pname]
                    c = math.cos(ang)
                    s = math.sin(ang)
                    if op_name == "rx":
                        u00_lut[k] = c
                        u01_lut[k] = complex(0.0, -s)
                        u10_lut[k] = complex(0.0, -s)
                        u11_lut[k] = c
                    elif op_name == "ry":
                        u00_lut[k] = c
                        u01_lut[k] = -s
                        u10_lut[k] = s
                        u11_lut[k] = c
                    else:  # "rz"
                        u00_lut[k] = complex(c, -s)
                        u11_lut[k] = complex(c, s)

                u00 = u00_lut[op_ids]
                u01 = u01_lut[op_ids]
                u10 = u10_lut[op_ids]
                u11 = u11_lut[op_ids]

                left = 1 << q
                right = 1 << (n_q - 1 - q)
                view = psi.reshape(n_u, n_samples, left, 2, right)
                p0 = view[:, :, :, 0, :]
                p1 = view[:, :, :, 1, :]
                a00 = u00[:, None, None, None]
                a01 = u01[:, None, None, None]
                a10 = u10[:, None, None, None]
                a11 = u11[:, None, None, None]
                new0 = a00 * p0 + a01 * p1
                new1 = a10 * p0 + a11 * p1
                view[:, :, :, 0, :] = new0
                view[:, :, :, 1, :] = new1
                layer_u.append((u00, u01, u10, u11))
            sq_unitaries.append(layer_u)

            for ent_name, grp in plan.ent_groups[layer]:
                table = ent_tables[ent_name]
                if ent_name in ("cx_ring", "cx_linear"):
                    psi[grp] = psi[grp][:, :, table[0]]
                elif ent_name == "cz_ring":
                    psi[grp] *= table
                elif ent_name == "rzz_ring":
                    layer_rzz = rzz_names[layer]
                    t_vec = np.fromiter(
                        (theta[pname] for pname in layer_rzz),
                        dtype=np.float64,
                        count=len(layer_rzz),
                    )
                    phi = -0.5 * (t_vec @ table)
                    phase = np.cos(phi) + 1j * np.sin(phi)
                    rzz_phase_cache[layer] = phase
                    psi[grp] *= phase

        if compiled_obs.is_pure_diag:
            exps_unique = compiled_obs.expectation(psi)
            o_psi = compiled_obs.apply(psi) if need_theta_grad else None
        else:
            o_psi = compiled_obs.apply(psi)
            exps_unique = np.sum(psi.real * o_psi.real + psi.imag * o_psi.imag, axis=-1)

        slots = plan.slots
        num_slots = len(slots)
        inv_num_slots = 1.0 / float(num_slots)
        y_hat = np.zeros(n_samples, dtype=np.float64)
        for kind, idx, cands in slots:
            slot_pred = np.zeros(n_samples, dtype=np.float64)
            if kind == "1q":
                l_idx, q_idx = idx
                p_row = probs_1q[l_idx, q_idx]
                for k, uid in cands:
                    slot_pred += float(p_row[k]) * exps_unique[uid]
            else:
                p_row = probs_ent[idx[0]]
                for k, uid in cands:
                    slot_pred += float(p_row[k]) * exps_unique[uid]
            y_hat += slot_pred * inv_num_slots

        if y is None:
            loss = float(y_hat[0])
            dL_dy = np.ones(1, dtype=np.float64)
        else:
            diff = y_hat - y
            loss = float(np.mean(diff * diff))
            dL_dy = (2.0 / float(n_samples)) * diff

        if self.config.l2_reg > 0.0:
            theta_sq = sum(v * v for v in theta.values())
            loss += 0.5 * float(self.config.l2_reg) * float(theta_sq)

        grad_theta: dict[str, float] = {k: 0.0 for k in theta}
        grad_p_1q = np.zeros_like(probs_1q)
        grad_p_ent = np.zeros_like(probs_ent)

        cand_weights = np.zeros((n_u, n_samples), dtype=np.float64) if need_theta_grad else None
        g_unique = (exps_unique @ dL_dy) * inv_num_slots

        for kind, idx, cands in slots:
            if kind == "1q":
                l_idx, q_idx = idx
                p_row = probs_1q[l_idx, q_idx]
                for k, uid in cands:
                    grad_p_1q[l_idx, q_idx, k] = float(g_unique[uid])
                    if cand_weights is not None:
                        prob = float(p_row[k])
                        if prob > 0.0:
                            cand_weights[uid] += dL_dy * (prob * inv_num_slots)
            else:
                l_idx = idx[0]
                p_row = probs_ent[l_idx]
                for k, uid in cands:
                    grad_p_ent[l_idx, k] = float(g_unique[uid])
                    if cand_weights is not None:
                        prob = float(p_row[k])
                        if prob > 0.0:
                            cand_weights[uid] += dL_dy * (prob * inv_num_slots)

        if need_theta_grad:
            assert o_psi is not None and cand_weights is not None
            lam = o_psi * cand_weights[:, :, None]

            for layer in range(n_l - 1, -1, -1):
                for ent_name, grp in plan.ent_groups[layer]:
                    table = ent_tables[ent_name]
                    if ent_name in ("cx_ring", "cx_linear"):
                        inv_gather = table[1]
                        psi[grp] = psi[grp][:, :, inv_gather]
                        lam[grp] = lam[grp][:, :, inv_gather]
                    elif ent_name == "cz_ring":
                        psi[grp] *= table
                        lam[grp] *= table
                    elif ent_name == "rzz_ring":
                        lam_g = lam[grp]
                        psi_g = psi[grp]
                        im_overlap = lam_g.real * psi_g.imag - lam_g.imag * psi_g.real
                        im_sum = np.sum(im_overlap, axis=(0, 1))
                        edge_grads = table @ im_sum
                        layer_rzz = rzz_names[layer]
                        for e_idx, pname in enumerate(layer_rzz):
                            grad_theta[pname] += float(edge_grads[e_idx])
                        phase_conj = np.conj(rzz_phase_cache[layer])
                        psi[grp] *= phase_conj
                        lam[grp] *= phase_conj

                layer_sq_groups = plan.sq_groups[layer]
                layer_u = sq_unitaries[layer]
                layer_sq_names = sq_names[layer]

                for q in range(n_q - 1, -1, -1):
                    u_entry = layer_u[q]
                    if u_entry is None:
                        continue
                    _, non_id_groups = layer_sq_groups[q]
                    u00, u01, u10, u11 = u_entry
                    left = 1 << q
                    right = 1 << (n_q - 1 - q)
                    p_view = psi.reshape(n_u, n_samples, left, 2, right)
                    l_view = lam.reshape(n_u, n_samples, left, 2, right)
                    p0 = p_view[:, :, :, 0, :]
                    p1 = p_view[:, :, :, 1, :]
                    l0 = l_view[:, :, :, 0, :]
                    l1 = l_view[:, :, :, 1, :]
                    q_names = layer_sq_names[q]

                    for k, op_name, grp in non_id_groups:
                        p0g = p0[grp]
                        p1g = p1[grp]
                        l0g = l0[grp]
                        l1g = l1[grp]
                        if op_name == "rx":
                            g_val = float(
                                np.sum(
                                    l0g.real * p1g.imag
                                    - l0g.imag * p1g.real
                                    + l1g.real * p0g.imag
                                    - l1g.imag * p0g.real
                                )
                            )
                        elif op_name == "ry":
                            g_val = float(
                                np.sum(
                                    l1g.real * p0g.real
                                    + l1g.imag * p0g.imag
                                    - l0g.real * p1g.real
                                    - l0g.imag * p1g.imag
                                )
                            )
                        else:  # "rz"
                            g_val = float(
                                np.sum(
                                    l0g.real * p0g.imag
                                    - l0g.imag * p0g.real
                                    - l1g.real * p1g.imag
                                    + l1g.imag * p1g.real
                                )
                            )
                        pname = q_names[k]
                        assert pname is not None
                        grad_theta[pname] += g_val

                    if layer > 0:
                        d00 = np.conj(u00)[:, None, None, None]
                        d01 = np.conj(u10)[:, None, None, None]
                        d10 = np.conj(u01)[:, None, None, None]
                        d11 = np.conj(u11)[:, None, None, None]
                        new_p0 = d00 * p0 + d01 * p1
                        new_p1 = d10 * p0 + d11 * p1
                        p_view[:, :, :, 0, :] = new_p0
                        p_view[:, :, :, 1, :] = new_p1
                        new_l0 = d00 * l0 + d01 * l1
                        new_l1 = d10 * l0 + d11 * l1
                        l_view[:, :, :, 0, :] = new_l0
                        l_view[:, :, :, 1, :] = new_l1

            if self.config.l2_reg > 0.0:
                l2 = float(self.config.l2_reg)
                for pname, val in theta.items():
                    grad_theta[pname] += l2 * float(val)

        return loss, grad_theta, grad_p_1q, grad_p_ent

    def _dense_workspace_fits(
        self,
        n_candidates: int,
        n_samples: int,
        obs: ObservableType,
        *,
        feature_cache_bytes: int = 0,
    ) -> bool:
        """Estimate state, adjoint, feature and compiled Pauli/entangler storage."""
        cfg = self.config
        # State-sized arrays include advanced-index gathers, forward/adjoint
        # vectors, derivatives and contraction temporaries.
        per_element = 256 * n_candidates * n_samples + 32 * n_samples
        per_element += 24 * len(_pauli_terms(obs)) + 64
        for ent, pairs in self._pairs_cache.items():
            per_element += 8 * max(2, len(pairs)) if ent == "rzz_ring" else 16
        per_element += 16 * (cfg.n_layers + 1)
        available = resolve_memory_budget_bytes() - feature_cache_bytes
        return cfg.n_qubits < (max(0, available) // per_element).bit_length()

    def _eval_candidates(
        self,
        X: np.ndarray | None,
        y: np.ndarray | None,
        obs: ObservableType,
        probs_1q: np.ndarray,
        probs_ent: np.ndarray,
        *,
        encode_features: bool,
        need_theta_grad: bool,
        _psi_init: np.ndarray | None = None,
        _feature_cache_bytes: int = 0,
    ) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
        base_1q = np.argmax(probs_1q, axis=-1)
        base_ent = np.argmax(probs_ent, axis=-1)
        plan = self._get_candidate_plan(base_1q, base_ent)

        n_u = plan.unique_c1.shape[0]
        n_samples = 1 if X is None else X.shape[0]
        n_q = self.config.n_qubits

        if self._dense_workspace_fits(
            n_u,
            n_samples,
            obs,
            feature_cache_bytes=_feature_cache_bytes,
        ):
            psi_init = (
                _psi_init
                if _psi_init is not None
                else _encode_feature_states(X, n_q, encode_features=encode_features)
            )
            compiled_obs = self._get_compiled_observable(obs)
            return self._eval_candidates_dense(
                psi_init,
                y,
                compiled_obs,
                plan,
                probs_1q,
                probs_ent,
                need_theta_grad=need_theta_grad,
            )

        # Release optional dense tables when routing to the general simulator.
        self._ent_op_tables = None
        self._obs_cache.clear()
        unique_circuits = [
            self._build_circuit(
                plan.unique_c1[u], plan.unique_ce[u], encode_features=encode_features
            )
            for u in range(n_u)
        ]
        unique_batches = [self._make_bindings_batch(X, circ) for circ in unique_circuits]
        exps_unique = np.empty((n_u, n_samples), dtype=float)
        for u in range(n_u):
            exps_unique[u] = np.asarray(
                expectations_batch(unique_circuits[u], [obs], unique_batches[u]), dtype=float
            ).reshape(-1)

        slots = plan.slots
        num_slots = len(slots)
        inv_num_slots = 1.0 / float(num_slots)
        y_hat = np.zeros(n_samples, dtype=float)
        for kind, idx, cands in slots:
            slot_pred = np.zeros(n_samples, dtype=float)
            if kind == "1q":
                p_row = probs_1q[idx[0], idx[1]]
            else:
                p_row = probs_ent[idx[0]]
            for k, uid in cands:
                slot_pred += float(p_row[k]) * exps_unique[uid]
            y_hat += slot_pred * inv_num_slots

        if y is None:
            loss = float(y_hat[0])
            dL_dy = np.ones(1, dtype=float)
        else:
            diff = y_hat - y
            loss = float(np.mean(diff**2))
            dL_dy = (2.0 / float(n_samples)) * diff

        if self.config.l2_reg > 0.0:
            theta_vec = np.array(list(self.theta.values()), dtype=float)
            loss += 0.5 * float(self.config.l2_reg) * float(np.dot(theta_vec, theta_vec))

        grad_theta: dict[str, float] = {k: 0.0 for k in self.theta}
        grad_p_1q = np.zeros_like(probs_1q)
        grad_p_ent = np.zeros_like(probs_ent)
        cand_weights = np.zeros((n_u, n_samples), dtype=float) if need_theta_grad else None
        g_unique = (exps_unique @ dL_dy) * inv_num_slots

        for kind, idx, cands in slots:
            if kind == "1q":
                l_idx, q_idx = idx
                p_row = probs_1q[l_idx, q_idx]
                for k, uid in cands:
                    grad_p_1q[l_idx, q_idx, k] = float(g_unique[uid])
                    if cand_weights is not None:
                        prob = float(p_row[k])
                        if prob > 0.0:
                            cand_weights[uid] += dL_dy * (prob * inv_num_slots)
            else:
                l_idx = idx[0]
                p_row = probs_ent[l_idx]
                for k, uid in cands:
                    grad_p_ent[l_idx, k] = float(g_unique[uid])
                    if cand_weights is not None:
                        prob = float(p_row[k])
                        if prob > 0.0:
                            cand_weights[uid] += dL_dy * (prob * inv_num_slots)

        if need_theta_grad and cand_weights is not None:
            for u in range(n_u):
                w_u = cand_weights[u]
                if not np.any(w_u):
                    continue
                circ = unique_circuits[u]
                trainable_params = [p for p in circ.parameters if p in self.theta]
                if not trainable_params:
                    continue
                cotangents = [[float(w_u[i])] for i in range(n_samples)]
                vjp = np.asarray(
                    adjoint_vjp(
                        circ,
                        [obs],
                        unique_batches[u],
                        cotangents,
                        parameters=trainable_params,
                    ),
                    dtype=float,
                )
                if vjp.ndim == 1:
                    vjp = vjp.reshape(n_samples, len(trainable_params))
                summed = np.sum(vjp, axis=0)
                for j, pname in enumerate(trainable_params):
                    grad_theta[pname] += float(summed[j])

            if self.config.l2_reg > 0.0:
                l2 = float(self.config.l2_reg)
                for pname, val in self.theta.items():
                    grad_theta[pname] += l2 * float(val)

        return loss, grad_theta, grad_p_1q, grad_p_ent

    def search(
        self,
        X_train: Sequence[Sequence[float]] | np.ndarray | None = None,
        y_train: Sequence[float] | np.ndarray | None = None,
        X_val: Sequence[Sequence[float]] | np.ndarray | None = None,
        y_val: Sequence[float] | np.ndarray | None = None,
        *,
        observable: ObservableType | None = None,
    ) -> QNASReport:
        """Run bilevel DARTS-style architecture search and return ``QNASReport``."""
        obs = (
            self.observable
            if observable is None
            else _validate_observable(observable, self.config.n_qubits)
        )

        if (X_train is None) != (y_train is None):
            raise ValidationError("X_train and y_train must both be provided or both be None.")
        if (X_val is None) != (y_val is None):
            raise ValidationError("X_val and y_val must both be provided or both be None.")

        if X_train is None and X_val is not None:
            raise ValidationError("X_val and y_val cannot be provided without X_train and y_train.")

        encode_features = X_train is not None
        if encode_features:
            x_tr, y_tr = _validate_dataset(X_train, y_train, "train")
            if X_val is None:
                n_total = x_tr.shape[0]
                if n_total >= 4:
                    split = max(1, int(0.75 * n_total))
                    x_va, y_va = x_tr[split:], y_tr[split:]
                    x_tr, y_tr = x_tr[:split], y_tr[:split]
                else:
                    x_va, y_va = x_tr, y_tr
            else:
                x_va, y_va = _validate_dataset(X_val, y_val, "val")
                if x_va.shape[1] != x_tr.shape[1]:
                    raise ValidationError(
                        "X_train and X_val must have the same number of features."
                    )
        else:
            x_tr = y_tr = x_va = y_va = None

        psi_tr: np.ndarray | None = None
        psi_va: np.ndarray | None = None
        # Conservatively charge the entire training/validation feature cache;
        # if it cannot coexist with the candidate workspace, encode on demand.
        n_train = 1 if x_tr is None else len(x_tr)
        n_val = 1 if x_va is None else len(x_va)
        n_encoded = n_train + (0 if x_va is x_tr else n_val)
        candidate_bound = 1 + self.config.n_layers * (
            self.config.n_qubits * len(self.config.single_qubit_ops)
            + len(self.config.entangler_ops)
        )
        feature_cache_bytes = 0
        if self._dense_workspace_fits(candidate_bound, n_encoded, obs):
            psi_tr = _encode_feature_states(
                x_tr, self.config.n_qubits, encode_features=encode_features
            )
            psi_va = (
                psi_tr
                if x_va is x_tr
                else _encode_feature_states(
                    x_va, self.config.n_qubits, encode_features=encode_features
                )
            )

        if psi_tr is not None and psi_va is not None:
            feature_cache_bytes = psi_tr.nbytes + (0 if psi_va is psi_tr else psi_va.nbytes)

        train_losses: list[float] = []
        val_losses: list[float] = []

        # Adam state for theta and alpha for stable bilevel optimization
        theta_keys = list(self.theta.keys())
        m_theta = np.zeros(len(theta_keys), dtype=np.float64)
        v_theta = np.zeros(len(theta_keys), dtype=np.float64)
        theta_vec = np.array([self.theta[k] for k in theta_keys], dtype=np.float64)
        m_a1 = np.zeros_like(self.alpha_1q)
        v_a1 = np.zeros_like(self.alpha_1q)
        m_ae = np.zeros_like(self.alpha_ent)
        v_ae = np.zeros_like(self.alpha_ent)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t_theta = 0

        for step in range(self.config.steps):
            tau = self._temperature(step)
            self._current_tau = tau
            probs = self.current_probs(tau)
            p_1q, p_ent = probs["single_qubit"], probs["entangler"]

            # Inner loop: update variational parameters theta on training set
            tr_loss = 0.0
            for _ in range(self.config.inner_steps):
                t_theta += 1
                tr_loss, grad_theta, _, _ = self._eval_candidates(
                    x_tr,
                    y_tr,
                    obs,
                    p_1q,
                    p_ent,
                    encode_features=encode_features,
                    need_theta_grad=True,
                    _psi_init=psi_tr,
                    _feature_cache_bytes=feature_cache_bytes,
                )
                if theta_keys:
                    g_vec = np.fromiter(
                        (grad_theta[k] for k in theta_keys),
                        dtype=np.float64,
                        count=len(theta_keys),
                    )
                    m_theta = beta1 * m_theta + (1.0 - beta1) * g_vec
                    v_theta = beta2 * v_theta + (1.0 - beta2) * (g_vec * g_vec)
                    m_hat = m_theta / (1.0 - beta1**t_theta)
                    v_hat = v_theta / (1.0 - beta2**t_theta)
                    theta_vec -= self.config.lr_theta * m_hat / (np.sqrt(v_hat) + eps)
                    for idx_k, pname in enumerate(theta_keys):
                        self.theta[pname] = float(theta_vec[idx_k])

            # Outer loop: update architecture logits alpha on validation set
            val_loss, _, grad_p_1q, grad_p_ent = self._eval_candidates(
                x_va,
                y_va,
                obs,
                p_1q,
                p_ent,
                encode_features=encode_features,
                need_theta_grad=False,
                _psi_init=psi_va,
                _feature_cache_bytes=feature_cache_bytes,
            )

            # Exact softmax Jacobian-vector product: dL/dalpha = (1/tau) * p * (g_p - sum(p * g_p))
            dot_1q = np.sum(p_1q * grad_p_1q, axis=-1, keepdims=True)
            grad_a1 = (p_1q * (grad_p_1q - dot_1q)) / tau

            dot_ent = np.sum(p_ent * grad_p_ent, axis=-1, keepdims=True)
            grad_ae = (p_ent * (grad_p_ent - dot_ent)) / tau

            t_alpha = step + 1
            b1_corr = 1.0 - beta1**t_alpha
            b2_corr = 1.0 - beta2**t_alpha
            m_a1 = beta1 * m_a1 + (1.0 - beta1) * grad_a1
            v_a1 = beta2 * v_a1 + (1.0 - beta2) * (grad_a1**2)
            self.alpha_1q -= (
                self.config.lr_alpha * (m_a1 / b1_corr) / (np.sqrt(v_a1 / b2_corr) + eps)
            )

            m_ae = beta1 * m_ae + (1.0 - beta1) * grad_ae
            v_ae = beta2 * v_ae + (1.0 - beta2) * (grad_ae**2)
            self.alpha_ent -= (
                self.config.lr_alpha * (m_ae / b1_corr) / (np.sqrt(v_ae / b2_corr) + eps)
            )

            train_losses.append(float(tr_loss))
            val_losses.append(float(val_loss))

        final_probs = self.current_probs(self._current_tau)
        exported = self.export_circuit(encode_features=encode_features)
        gate_count, two_qubit_count, _ = _circuit_structural_metrics(exported)

        selected_1q = [
            [
                self.config.single_qubit_ops[int(np.argmax(self.alpha_1q[layer, q]))]
                for q in range(self.config.n_qubits)
            ]
            for layer in range(self.config.n_layers)
        ]
        selected_ent = [
            self.config.entangler_ops[int(np.argmax(self.alpha_ent[layer]))]
            for layer in range(self.config.n_layers)
        ]

        return QNASReport(
            train_losses=tuple(train_losses),
            val_losses=tuple(val_losses),
            arch_probs={
                "single_qubit": final_probs["single_qubit"].copy(),
                "entangler": final_probs["entangler"].copy(),
            },
            selected_ops={
                "single_qubit": selected_1q,
                "entangler": selected_ent,
            },
            exported_circuit=exported,
            gate_count=gate_count,
            two_qubit_count=two_qubit_count,
            theta=dict(self.theta),
            final_tau=float(self._current_tau),
        )

    fit = search

    def export_circuit(
        self,
        *,
        encode_features: bool = False,
        bind_params: bool = False,
    ) -> Circuit:
        """Discretize learned architecture logits into a standard ``openqml.ir.Circuit``."""
        choices_1q = np.argmax(self.alpha_1q, axis=-1)
        choices_ent = np.argmax(self.alpha_ent, axis=-1)
        return self._build_circuit(
            choices_1q,
            choices_ent,
            encode_features=encode_features,
            skip_identity=True,
            bind_theta=bind_params,
        )


class QuantumCircuitPruner:
    """Structured circuit pruner using parameter magnitude, gradient, and Fisher sensitivity."""

    def __init__(
        self,
        *,
        angle_threshold: float = 1e-2,
        sensitivity_threshold: float = 1e-2,
        strategy: str = "hybrid",
        prune_identity: bool = True,
    ) -> None:
        if (
            isinstance(angle_threshold, (bool, np.bool_))
            or not isinstance(angle_threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(angle_threshold)
            or float(angle_threshold) < 0.0
        ):
            raise ValidationError("angle_threshold must be a finite non-negative float.")
        if (
            isinstance(sensitivity_threshold, (bool, np.bool_))
            or not isinstance(sensitivity_threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(sensitivity_threshold)
            or float(sensitivity_threshold) < 0.0
        ):
            raise ValidationError("sensitivity_threshold must be a finite non-negative float.")
        _require_choice(strategy, _VALID_PRUNE_STRATEGIES, "strategy")
        if not isinstance(prune_identity, bool):
            raise ValidationError(f"prune_identity must be a bool; got {prune_identity!r}.")
        self.angle_threshold = float(angle_threshold)
        self.sensitivity_threshold = float(sensitivity_threshold)
        self.strategy = strategy
        self.prune_identity = prune_identity

    def _normalize_params(
        self,
        circuit: Circuit,
        params: Mapping[str, float] | Sequence[float] | np.ndarray | None,
    ) -> dict[str, float]:
        c_params = circuit.parameters
        if params is None:
            if c_params:
                raise ValidationError("params must be provided for a parameterized circuit.")
            return {}
        if isinstance(params, Mapping):
            out: dict[str, float] = {}
            for name in c_params:
                if name not in params:
                    if name.startswith("__x_"):
                        out[name] = 0.0
                        continue
                    raise ValidationError(f"Missing parameter binding for '{name}'.")
                val = float(params[name])
                if not np.isfinite(val):
                    raise ValidationError(f"Parameter '{name}' must be finite; got {val}.")
                out[name] = val
            return out

        arr = np.asarray(params, dtype=float).reshape(-1)
        if arr.shape[0] != len(c_params):
            raise ValidationError(
                f"Expected {len(c_params)} parameter values aligned with "
                f"circuit.parameters; got {arr.shape[0]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValidationError("All parameter values must be finite.")
        return {name: float(val) for name, val in zip(c_params, arr, strict=False)}

    def prune(
        self,
        circuit: Circuit,
        params: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        observable: ObservableType | None = None,
        *,
        bindings_batch: Sequence[Mapping[str, float]] | None = None,
    ) -> PruningReport:
        """Prune near-identity redundant rotation gates and rebind remaining parameters."""
        _require_instance(circuit, Circuit, "circuit")
        bindings = self._normalize_params(circuit, params)
        obs = _validate_observable(observable, circuit.num_qubits)

        c_params = list(circuit.parameters)
        grad_mag_map: dict[str, float] = {p: 0.0 for p in c_params}
        fisher_map: dict[str, float] = {p: 0.0 for p in c_params}

        if bindings_batch is not None and len(bindings_batch) == 0:
            raise ValidationError("bindings_batch must not be empty when provided.")

        if c_params:
            batch = (
                [bindings]
                if bindings_batch is None
                else [self._normalize_params(circuit, b) for b in bindings_batch]
            )
            if self.strategy != "magnitude":
                vjp = np.asarray(
                    adjoint_vjp(
                        circuit,
                        [obs],
                        batch,
                        [[1.0]] * len(batch),
                        parameters=c_params,
                    ),
                    dtype=float,
                )
                if vjp.ndim == 1:
                    vjp = vjp.reshape(len(batch), len(c_params))
                grad_means = np.mean(np.abs(vjp), axis=0)
                fisher_means = np.mean(vjp * vjp, axis=0)
                for j, pname in enumerate(c_params):
                    grad_mag_map[pname] = float(grad_means[j])
                    fisher_map[pname] = float(fisher_means[j])

        kept_indices: list[int] = []
        pruned_indices: list[int] = []
        gate_scores: list[float] = []
        ops = circuit.operations

        for idx, op in enumerate(ops):
            if op.name == "id" and self.prune_identity:
                pruned_indices.append(idx)
                gate_scores.append(0.0)
                continue

            if op.name not in _ROTATION_GATES or not op.params:
                kept_indices.append(idx)
                gate_scores.append(float("inf"))
                continue

            angle_dists: list[float] = []
            op_param_names: set[str] = set()
            period = 4.0 * np.pi if op.name in _CONTROLLED_PAULI_ROTATION_GATES else 2.0 * np.pi
            for p_expr in op.params:
                if hasattr(p_expr, "evaluate"):
                    val = float(p_expr.evaluate(bindings))
                    op_param_names.update(p_expr.parameters)
                else:
                    val = float(p_expr)
                angle_dists.append(_wrapped_angle_distance(val, period=period))

            if any(p.startswith("__x_") for p in op_param_names):
                kept_indices.append(idx)
                gate_scores.append(float("inf"))
                continue

            max_angle = max(angle_dists)
            if op_param_names:
                max_grad = max(grad_mag_map[p] for p in op_param_names)
                max_fisher = max(fisher_map[p] for p in op_param_names)
            else:
                max_grad = 0.0
                max_fisher = 0.0

            if not op_param_names or self.strategy == "magnitude":
                score = max_angle
                should_prune = max_angle <= self.angle_threshold
            elif self.strategy == "gradient":
                score = (
                    max_angle * max(max_grad, 1e-12) if max_angle > self.angle_threshold else 0.0
                )
                should_prune = (max_angle <= self.angle_threshold) or (
                    max_angle <= 5.0 * self.angle_threshold
                    and max_grad <= self.sensitivity_threshold
                )
            elif self.strategy == "fisher":
                score = max_angle * math.sqrt(max(max_fisher, 0.0))
                should_prune = (max_angle <= self.angle_threshold) or (
                    max_angle <= 5.0 * self.angle_threshold
                    and max_fisher <= self.sensitivity_threshold
                )
            else:  # "hybrid"
                sensitivity = 0.5 * (max_grad + math.sqrt(max(max_fisher, 0.0)))
                score = max_angle * (1.0 + sensitivity)
                should_prune = (max_angle <= self.angle_threshold) or (
                    max_angle <= 5.0 * self.angle_threshold
                    and sensitivity <= self.sensitivity_threshold
                )

            gate_scores.append(float(score))
            if should_prune:
                pruned_indices.append(idx)
            else:
                kept_indices.append(idx)

        kept_ops = tuple(ops[idx] for idx in kept_indices)
        pruned_circuit = Circuit(
            circuit.num_qubits,
            operations=kept_ops,
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )

        kept_params = set(pruned_circuit.parameters)
        rebound_params = {k: v for k, v in bindings.items() if k in kept_params}

        if not pruned_indices:
            fidelity = 1.0
            drift = 0.0
        else:
            check_qubit_memory_budget(
                circuit.num_qubits, copies=8, label="Circuit pruning fidelity workspace"
            )
            sv_orig = np.asarray(statevector(circuit, bindings), dtype=np.complex128)
            sv_pruned = np.asarray(statevector(pruned_circuit, rebound_params), dtype=np.complex128)
            overlap = np.vdot(sv_orig, sv_pruned)
            fidelity = float(min(1.0, max(0.0, np.abs(overlap) ** 2)))

            # Both states are already available for fidelity. Evaluate each
            # Pauli directly rather than compiling large tables or resimulating.
            exp_orig = exp_pruned = 0.0
            for term in _pauli_terms(obs):
                if isinstance(term, SparsePauliString):
                    chars = ["I"] * circuit.num_qubits
                    for q, pauli in term.sites:
                        chars[q] = pauli
                    label = "".join(chars)
                else:
                    label = term.paulis
                exp_orig += float(term.coefficient) * float(
                    _numpy_pauli_expectation(sv_orig, label)
                )
                exp_pruned += float(term.coefficient) * float(
                    _numpy_pauli_expectation(sv_pruned, label)
                )
            drift = float(abs(exp_orig - exp_pruned))

        total_ops = len(ops)
        compression_ratio = float(len(pruned_indices) / total_ops) if total_ops > 0 else 0.0

        return PruningReport(
            pruned_circuit=pruned_circuit,
            kept_indices=tuple(kept_indices),
            pruned_indices=tuple(pruned_indices),
            compression_ratio=compression_ratio,
            state_fidelity=fidelity,
            expectation_drift=drift,
            rebound_params=rebound_params,
            gate_scores=tuple(gate_scores),
        )


__all__ = [
    "QNASConfig",
    "QNASReport",
    "PruningReport",
    "DifferentiableQuantumNAS",
    "QuantumCircuitPruner",
]
