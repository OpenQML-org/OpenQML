"""Differentiable Quantum Neural Architecture Search (QNAS) and structured circuit pruning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..autodiff import adjoint_vjp
from ..errors import ValidationError, _require_choice, _require_instance
from ..ir import Circuit, Parameter
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_terms,
)
from ..sim import expectation, expectations_batch, statevector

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
    seed: int | None = 42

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
        return float(t1 + 0.5 * (t0 - t1) * (1.0 + np.cos(np.pi * frac)))

    def current_probs(self, tau: float | None = None) -> dict[str, np.ndarray]:
        t = self._current_tau if tau is None else float(tau)
        if not np.isfinite(t) or t <= 0.0:
            raise ValidationError(f"tau must be a finite positive float; got {t}.")
        return {
            "single_qubit": _softmax(self.alpha_1q, t),
            "entangler": _softmax(self.alpha_ent, t),
        }

    def _build_circuit(
        self,
        choices_1q: np.ndarray,
        choices_ent: np.ndarray,
        *,
        encode_features: bool,
        skip_identity: bool = False,
        bind_theta: bool = False,
    ) -> Circuit:
        c = Circuit(self.config.n_qubits)
        if encode_features:
            for q in range(self.config.n_qubits):
                c = c.ry(Parameter(f"__x_{q}"), q)

        for layer in range(self.config.n_layers):
            for q in range(self.config.n_qubits):
                op_name = self.config.single_qubit_ops[int(choices_1q[layer, q])]
                if op_name == "identity":
                    if not skip_identity:
                        c = c.id(q)
                else:
                    pname = f"theta_1q_l{layer}_q{q}_{op_name}"
                    param: Parameter | float = (
                        float(self.theta[pname]) if bind_theta else Parameter(pname)
                    )
                    c = getattr(c, op_name)(param, q)

            ent_name = self.config.entangler_ops[int(choices_ent[layer])]
            pairs = _entangler_pairs(self.config.n_qubits, ent_name)
            for e_idx, (q0, q1) in enumerate(pairs):
                if ent_name in ("cx_ring", "cx_linear"):
                    c = c.cx(q0, q1)
                elif ent_name == "cz_ring":
                    c = c.cz(q0, q1)
                elif ent_name == "rzz_ring":
                    pname = f"theta_ent_l{layer}_rzz_e{e_idx}"
                    param = float(self.theta[pname]) if bind_theta else Parameter(pname)
                    c = c.rzz(param, q0, q1)
        return c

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
        batch: list[dict[str, float]] = []
        for i in range(n_samples):
            b = dict(theta_sub)
            n_q = self.config.n_qubits
            for q in range(n_q):
                x_name = f"__x_{q}"
                if x_name in c_params:
                    b[x_name] = (
                        float(X[i, q % n_feats]) if n_feats <= n_q else float(np.mean(X[i, q::n_q]))
                    )
            batch.append(b)
        return batch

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
    ) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
        base_1q = np.argmax(probs_1q, axis=-1)
        base_ent = np.argmax(probs_ent, axis=-1)

        slots: list[tuple[str, tuple[int, ...], list[tuple[int, Circuit, float]]]] = []
        for layer in range(self.config.n_layers):
            for q in range(self.config.n_qubits):
                cands = []
                for k in range(len(self.config.single_qubit_ops)):
                    c1 = base_1q.copy()
                    c1[layer, q] = k
                    circ = self._build_circuit(c1, base_ent, encode_features=encode_features)
                    cands.append((k, circ, float(probs_1q[layer, q, k])))
                slots.append(("1q", (layer, q), cands))
            cands_e = []
            for k in range(len(self.config.entangler_ops)):
                ce = base_ent.copy()
                ce[layer] = k
                circ = self._build_circuit(base_1q, ce, encode_features=encode_features)
                cands_e.append((k, circ, float(probs_ent[layer, k])))
            slots.append(("ent", (layer,), cands_e))

        num_slots = len(slots)
        n_samples = 1 if X is None else X.shape[0]
        slot_exps: list[list[tuple[int, Circuit, float, np.ndarray]]] = []
        y_hat = np.zeros(n_samples, dtype=float)

        for _, _, cands in slots:
            slot_pred = np.zeros(n_samples, dtype=float)
            cand_records = []
            for k, circ, prob in cands:
                batch = self._make_bindings_batch(X, circ)
                exps = np.asarray(expectations_batch(circ, [obs], batch), dtype=float).reshape(-1)
                slot_pred += prob * exps
                cand_records.append((k, circ, prob, exps))
            y_hat += slot_pred / float(num_slots)
            slot_exps.append(cand_records)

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

        for (kind, idx, _), cand_records in zip(slots, slot_exps, strict=False):
            for k, circ, prob, exps in cand_records:
                g_p = float(np.dot(dL_dy, exps)) / float(num_slots)
                if kind == "1q":
                    grad_p_1q[idx[0], idx[1], k] = g_p
                else:
                    grad_p_ent[idx[0], k] = g_p

                if need_theta_grad and prob > 0.0:
                    trainable_params = [p for p in circ.parameters if p in self.theta]
                    if trainable_params:
                        batch = self._make_bindings_batch(X, circ)
                        cotangents = [
                            [float(dL_dy[i] * prob / float(num_slots))] for i in range(n_samples)
                        ]
                        vjp = np.asarray(
                            adjoint_vjp(
                                circ,
                                [obs],
                                batch,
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

        if need_theta_grad and self.config.l2_reg > 0.0:
            for pname, val in self.theta.items():
                grad_theta[pname] += float(self.config.l2_reg) * float(val)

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

        train_losses: list[float] = []
        val_losses: list[float] = []

        # Adam state for theta and alpha for stable bilevel optimization
        m_theta = {k: 0.0 for k in self.theta}
        v_theta = {k: 0.0 for k in self.theta}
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

            # Inner loop: update variational parameters theta on training set via adjoint_vjp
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
                )
                for pname, g in grad_theta.items():
                    m_theta[pname] = beta1 * m_theta[pname] + (1.0 - beta1) * g
                    v_theta[pname] = beta2 * v_theta[pname] + (1.0 - beta2) * (g * g)
                    m_hat = m_theta[pname] / (1.0 - beta1**t_theta)
                    v_hat = v_theta[pname] / (1.0 - beta2**t_theta)
                    self.theta[pname] -= self.config.lr_theta * m_hat / (np.sqrt(v_hat) + eps)

            # Outer loop: update architecture logits alpha on validation set
            val_loss, _, grad_p_1q, grad_p_ent = self._eval_candidates(
                x_va,
                y_va,
                obs,
                p_1q,
                p_ent,
                encode_features=encode_features,
                need_theta_grad=False,
            )

            # Exact softmax Jacobian-vector product: dL/dalpha = (1/tau) * p * (g_p - sum(p * g_p))
            dot_1q = np.sum(p_1q * grad_p_1q, axis=-1, keepdims=True)
            grad_a1 = (p_1q * (grad_p_1q - dot_1q)) / tau

            dot_ent = np.sum(p_ent * grad_p_ent, axis=-1, keepdims=True)
            grad_ae = (p_ent * (grad_p_ent - dot_ent)) / tau

            t_alpha = step + 1
            m_a1 = beta1 * m_a1 + (1.0 - beta1) * grad_a1
            v_a1 = beta2 * v_a1 + (1.0 - beta2) * (grad_a1**2)
            self.alpha_1q -= (
                self.config.lr_alpha
                * (m_a1 / (1.0 - beta1**t_alpha))
                / (np.sqrt(v_a1 / (1.0 - beta2**t_alpha)) + eps)
            )

            m_ae = beta1 * m_ae + (1.0 - beta1) * grad_ae
            v_ae = beta2 * v_ae + (1.0 - beta2) * (grad_ae**2)
            self.alpha_ent -= (
                self.config.lr_alpha
                * (m_ae / (1.0 - beta1**t_alpha))
                / (np.sqrt(v_ae / (1.0 - beta2**t_alpha)) + eps)
            )

            train_losses.append(float(tr_loss))
            val_losses.append(float(val_loss))

        final_probs = self.current_probs(self._current_tau)
        exported = self.export_circuit(encode_features=encode_features)
        gate_count = len(exported.operations)
        two_qubit_count = sum(1 for op in exported.operations if len(op.qubits) == 2)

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
            for j, pname in enumerate(c_params):
                col = vjp[:, j]
                grad_mag_map[pname] = float(np.mean(np.abs(col)))
                fisher_map[pname] = float(np.mean(col**2))

        kept_indices: list[int] = []
        pruned_indices: list[int] = []
        gate_scores: list[float] = []

        for idx, op in enumerate(circuit.operations):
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
                score = max_angle * np.sqrt(max(max_fisher, 0.0))
                should_prune = (max_angle <= self.angle_threshold) or (
                    max_angle <= 5.0 * self.angle_threshold
                    and max_fisher <= self.sensitivity_threshold
                )
            else:  # "hybrid"
                sensitivity = 0.5 * (max_grad + float(np.sqrt(max(max_fisher, 0.0))))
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

        pruned_circuit = Circuit(
            circuit.num_qubits,
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )
        for idx in kept_indices:
            pruned_circuit = pruned_circuit.append(circuit.operations[idx])

        kept_params = set(pruned_circuit.parameters)
        rebound_params = {k: v for k, v in bindings.items() if k in kept_params}

        sv_orig = np.asarray(statevector(circuit, bindings), dtype=np.complex128)
        sv_pruned = np.asarray(statevector(pruned_circuit, rebound_params), dtype=np.complex128)
        overlap = np.vdot(sv_orig, sv_pruned)
        fidelity = float(min(1.0, max(0.0, np.abs(overlap) ** 2)))

        exp_orig = float(expectation(circuit, obs, bindings))
        exp_pruned = float(expectation(pruned_circuit, obs, rebound_params))
        drift = float(abs(exp_orig - exp_pruned))

        total_ops = len(circuit.operations)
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
