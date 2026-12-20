"""Native Trainable Quantum-State-Weight AI (Zero Transformer, Zero Autoregression).

A genuinely quantum-native AI architecture where:
  1. Every user input (natural language text or continuous vector) is immediately
     encoded into a normalized n-qubit Matrix Product State (MPS) quantum state
     ``|psi_in>`` via non-commuting brickwall Ry/Rz/Rzz entangling circuits.
  2. All trainable model weights are stored directly as normalized n-qubit MPS
     quantum states ``{|omega_c>}`` (``<omega_c|omega_c> = 1``), never as classical
     dense weight matrices.
  3. Inference runs via one-shot parallel Hilbert-space quantum interference
     ``alpha_c = <omega_c|psi_in>`` and p-copy coherent Born-rule collapse
     ``P(c) = |alpha_c|^(2p) / sum_k |alpha_k|^(2p)`` — zero Transformer self-attention,
     zero classical softmax, and zero autoregressive token-by-token generation.
  4. Training optimizes the quantum weight states directly on the normalized MPS /
     Fubini-Study manifold via exact MPS linear combinations (``_mps_add``) and
     QR+SVD compression (``_mps_compress``), scaling polynomially in O(n * chi^3)
     with no hardcoded qubit ceiling (bounded only by ``max_bond_dim`` and RAM).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit, Operation
from ..sim._mps import (
    _apply_1q_site,
    _move_center,
    _mps_add,
    _mps_compress,
    _two_site,
    mps_inner_product,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _extract_tokens(text: str) -> list[str]:
    """Extract ordered multilingual semantic tokens (words, CJK chars, bigrams)."""
    raw = _TOKEN_RE.findall(text.lower())
    if not raw:
        return ["<empty>"]
    units: list[str] = []
    for i, tok in enumerate(raw):
        units.append(tok)
        if i + 1 < len(raw):
            units.append(f"{tok}:{raw[i + 1]}")
    return units


@lru_cache(maxsize=16384)
def _token_gate_spec(
    unit: str, num_qubits: int
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[tuple[int, float], ...]]:
    """Deterministic O(1)-wire non-commuting gate angles for a semantic token."""
    digest = hashlib.blake2b(unit.encode("utf-8"), digest_size=32).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    k_active = min(3, num_qubits)
    wires = tuple(int(w) for w in rng.choice(num_qubits, size=k_active, replace=False))
    ry_vals = tuple(float(v) for v in rng.uniform(-0.95, 0.95, size=k_active))
    rz_vals = tuple(float(v) for v in rng.uniform(-0.95, 0.95, size=k_active))
    bond_acc: dict[int, float] = {}
    if num_qubits >= 2:
        for w in wires:
            bond = w if w < num_qubits - 1 else num_qubits - 2
            bond_acc[bond] = bond_acc.get(bond, 0.0) + float(rng.uniform(-0.6, 0.6))
    bonds = tuple(sorted((b, ang) for b, ang in bond_acc.items() if abs(ang) > 1e-12))
    return wires, ry_vals, rz_vals, bonds


def _ry_mat(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz_mat(theta: float) -> np.ndarray:
    e_neg = complex(math.cos(0.5 * theta), -math.sin(0.5 * theta))
    e_pos = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    return np.array([[e_neg, 0.0], [0.0, e_pos]], dtype=np.complex128)


def _rzz_mat(theta: float) -> np.ndarray:
    e_neg = complex(math.cos(0.5 * theta), -math.sin(0.5 * theta))
    e_pos = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    return np.diag(np.array([e_neg, e_pos, e_pos, e_neg], dtype=np.complex128))


def _mps_scale(sites: list[np.ndarray], factor: complex) -> list[np.ndarray]:
    """Scale an MPS state by a complex scalar factor on site 0."""
    out = [s.copy() for s in sites]
    out[0] = out[0] * complex(factor)
    return out


def _mps_normalize(sites: list[np.ndarray]) -> list[np.ndarray]:
    """Normalize an MPS state in place to exact unit norm <psi|psi> = 1."""
    norm_sq = float(np.real(mps_inner_product(sites, sites)))
    if not math.isfinite(norm_sq) or norm_sq <= 1e-30:
        raise ValidationError("Cannot normalize a zero or non-finite MPS quantum state.")
    inv_norm = 1.0 / math.sqrt(norm_sq)
    out = [s.copy() for s in sites]
    out[0] = out[0] * inv_norm
    return out


def _mps_center_entropy_bits(sites: list[np.ndarray]) -> float:
    """Compute bipartite von Neumann entanglement entropy (bits) across the middle cut."""
    n = len(sites)
    if n < 2:
        return 0.0
    work = [s.copy() for s in sites]
    # Left-canonicalize up to mid-1, right-canonicalize from mid
    mid = n // 2
    for k in range(mid - 1):
        chi_l, phys, chi_r = work[k].shape
        q, r = np.linalg.qr(work[k].reshape(chi_l * phys, chi_r), mode="reduced")
        rk = q.shape[1]
        work[k] = q.reshape(chi_l, phys, rk)
        work[k + 1] = np.tensordot(r, work[k + 1], axes=([1], [0]))
    for k in range(n - 1, mid, -1):
        chi_l, phys, chi_r = work[k].shape
        q, r = np.linalg.qr(work[k].reshape(chi_l, phys * chi_r).T, mode="reduced")
        rk = q.shape[1]
        work[k] = np.ascontiguousarray(q.T).reshape(rk, phys, chi_r)
        work[k - 1] = np.tensordot(work[k - 1], r.T, axes=([2], [0]))
    # Bond SVD between mid-1 and mid
    left = work[mid - 1]
    right = work[mid]
    chi_l, phys_l, chi_m = left.shape
    _, phys_r, chi_r = right.shape
    mat = np.tensordot(left, right, axes=([2], [0])).reshape(chi_l * phys_l, phys_r * chi_r)
    svals = np.linalg.svd(mat, compute_uv=False)
    probs = svals**2
    total = float(np.sum(probs))
    if total <= 1e-30:
        return 0.0
    probs = probs / total
    probs = probs[probs > 1e-15]
    return float(-np.sum(probs * np.log2(probs)))


@dataclass(frozen=True, slots=True)
class NativeQuantumAIConfig:
    """Configuration for the trainable Native Quantum-State-Weight AI model."""

    num_qubits: int = 16
    max_bond_dim: int = 16
    svd_tolerance: float = 1e-10
    born_order: int = 2
    encoding_layers: int = 2
    max_encoded_tokens: int = 64

    def __post_init__(self) -> None:
        if isinstance(self.num_qubits, bool) or self.num_qubits < 2:
            raise ValidationError(f"num_qubits must be >= 2; got {self.num_qubits!r}.")
        if isinstance(self.max_bond_dim, bool) or self.max_bond_dim < 1:
            raise ValidationError(f"max_bond_dim must be >= 1; got {self.max_bond_dim!r}.")
        if not math.isfinite(self.svd_tolerance) or self.svd_tolerance < 0.0:
            raise ValidationError("svd_tolerance must be finite and >= 0.")
        if isinstance(self.born_order, bool) or self.born_order < 1:
            raise ValidationError(f"born_order must be >= 1; got {self.born_order!r}.")
        if isinstance(self.encoding_layers, bool) or self.encoding_layers < 1:
            raise ValidationError(f"encoding_layers must be >= 1; got {self.encoding_layers!r}.")
        if isinstance(self.max_encoded_tokens, bool) or self.max_encoded_tokens < 1:
            raise ValidationError("max_encoded_tokens must be >= 1.")


@dataclass(slots=True)
class QuantumWeightState:
    """A single trainable model weight stored directly as a normalized n-qubit MPS state."""

    label: str
    sites: list[np.ndarray]
    response: str | None = None

    @property
    def num_qubits(self) -> int:
        return len(self.sites)

    @property
    def max_bond_dim(self) -> int:
        return max((max(s.shape[0], s.shape[2]) for s in self.sites), default=1)

    def norm_squared(self) -> float:
        return float(np.real(mps_inner_product(self.sites, self.sites)))


@dataclass(frozen=True, slots=True)
class NativeQuantumPrediction:
    """Result of one-shot parallel quantum interference & Born-rule collapse."""

    predicted_label: str
    response: str | None
    probabilities: dict[str, float]
    fidelities: dict[str, float]
    amplitudes: dict[str, complex]
    input_entanglement_bits: float
    num_qubits: int
    max_bond_dim: int


@dataclass(frozen=True, slots=True)
class NativeQuantumTrainReport:
    """Training history on the normalized MPS quantum-state manifold."""

    epochs: int
    loss_history: tuple[float, ...]
    accuracy_history: tuple[float, ...]
    mean_target_fidelity_history: tuple[float, ...]
    num_weight_states: int
    num_qubits: int
    max_weight_norm_error: float


class NativeQuantumStateAI:
    """Trainable Native Quantum AI whose weights are normalized MPS quantum states.

    Unlike classical Transformers or autoregressive LLMs:
      - User input (text or vector) is encoded directly into an n-qubit entangled
        quantum state ``|psi_in>`` from step 0.
      - Model weights are stored as normalized n-qubit MPS quantum states
        ``{|omega_c>}`` rather than classical floating-point weight matrices.
      - Training updates ``|omega_c>`` directly on the Fubini-Study / MPS manifold
        via coherent attractive + orthogonal repulsive MPS superposition and SVD
        compression.
      - Inference executes one-shot parallel quantum fidelity interference and
        p-copy Born-rule collapse (zero attention, zero softmax, zero autoregression).
    """

    def __init__(self, config: NativeQuantumAIConfig | None = None) -> None:
        self.config: NativeQuantumAIConfig = config or NativeQuantumAIConfig()
        self._weights: list[QuantumWeightState] = []
        self._label_to_idx: dict[str, int] = {}

    @property
    def num_qubits(self) -> int:
        return self.config.num_qubits

    @property
    def weight_states(self) -> tuple[QuantumWeightState, ...]:
        """Read-only tuple of all trainable quantum weight states ``|omega_c>``."""
        return tuple(self._weights)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(w.label for w in self._weights)

    # ------------------------------------------------------------------
    # 1. Input-to-Quantum-State Encoding (Text or Continuous Vector)
    # ------------------------------------------------------------------
    def _init_zero_mps(self) -> list[np.ndarray]:
        ket0 = np.array([1.0, 0.0], dtype=np.complex128).reshape(1, 2, 1)
        return [ket0.copy() for _ in range(self.config.num_qubits)]

    def _vector_angles(self, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(vector, dtype=np.float64).reshape(-1)
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise ValidationError("Input vector must be non-empty and finite.")
        n = self.config.num_qubits
        layers = self.config.encoding_layers
        scale = float(np.linalg.norm(x))
        x_norm = x / scale if scale > 1e-12 else x
        ry = np.zeros((layers, n), dtype=np.float64)
        rz = np.zeros((layers, n), dtype=np.float64)
        rzz = np.zeros((layers, max(1, n - 1)), dtype=np.float64)
        for ell in range(layers):
            for q in range(n):
                idx_a = (ell * n + q) % x_norm.size
                idx_b = (ell * n + q + 1) % x_norm.size
                ry[ell, q] = math.pi * math.tanh(1.5 * x_norm[idx_a] + 0.35 * (ell + 1))
                rz[ell, q] = math.pi * math.tanh(1.2 * x_norm[idx_b] - 0.25 * (q % 5))
            for b in range(n - 1):
                idx_c = (ell * (n - 1) + b) % x_norm.size
                idx_d = (idx_c + 1) % x_norm.size
                rzz[ell, b] = 0.75 * math.tanh(x_norm[idx_c] * x_norm[idx_d] + 0.2 * (ell + 1))
        return ry, rz, rzz

    def encode_input(self, user_input: str | Sequence[float] | np.ndarray) -> list[np.ndarray]:
        """Encode raw user text or continuous vector directly into a normalized n-qubit MPS."""
        n = self.config.num_qubits
        chi = self.config.max_bond_dim
        tol = self.config.svd_tolerance
        sites = self._init_zero_mps()
        center = 0

        if isinstance(user_input, str):
            tokens = _extract_tokens(user_input)[: self.config.max_encoded_tokens]
            for pos, tok in enumerate(tokens):
                wires, ry_vals, rz_vals, bonds = _token_gate_spec(tok, n)
                pos_phase = 1.0 + 0.08 * math.sin(0.7 * (pos + 1))
                for w, ry_a, rz_a in zip(wires, ry_vals, rz_vals, strict=True):
                    sites[w] = _apply_1q_site(sites[w], _ry_mat(ry_a * pos_phase))
                    sites[w] = _apply_1q_site(sites[w], _rz_mat(rz_a * pos_phase))
                for b, rzz_a in bonds:
                    if center != b:
                        _move_center(sites, center, b)
                        center = b
                    _two_site(sites, (b, b + 1), _rzz_mat(rzz_a), chi, tol)
                    center = b + 1
            return _mps_normalize(sites)

        ry, rz, rzz = self._vector_angles(np.asarray(user_input, dtype=np.float64))
        for ell in range(self.config.encoding_layers):
            for q in range(n):
                sites[q] = _apply_1q_site(sites[q], _ry_mat(float(ry[ell, q])))
                sites[q] = _apply_1q_site(sites[q], _rz_mat(float(rz[ell, q])))
            parity = ell % 2
            for b in range(parity, n - 1, 2):
                if center != b:
                    _move_center(sites, center, b)
                    center = b
                _two_site(sites, (b, b + 1), _rzz_mat(float(rzz[ell, b])), chi, tol)
                center = b + 1
        return _mps_normalize(sites)

    def to_circuit(self, user_input: str | Sequence[float] | np.ndarray) -> Circuit:
        """Export the exact OpenQML quantum circuit encoding ``user_input``."""
        n = self.config.num_qubits
        ops: list[Operation] = []
        if isinstance(user_input, str):
            tokens = _extract_tokens(user_input)[: self.config.max_encoded_tokens]
            for pos, tok in enumerate(tokens):
                wires, ry_vals, rz_vals, bonds = _token_gate_spec(tok, n)
                pos_phase = 1.0 + 0.08 * math.sin(0.7 * (pos + 1))
                for w, ry_a, rz_a in zip(wires, ry_vals, rz_vals, strict=True):
                    ops.append(Operation("ry", (w,), (ry_a * pos_phase,)))
                    ops.append(Operation("rz", (w,), (rz_a * pos_phase,)))
                for b, rzz_a in bonds:
                    ops.append(Operation("rzz", (b, b + 1), (rzz_a,)))
            return Circuit(n, tuple(ops))

        ry, rz, rzz = self._vector_angles(np.asarray(user_input, dtype=np.float64))
        for ell in range(self.config.encoding_layers):
            for q in range(n):
                ops.append(Operation("ry", (q,), (float(ry[ell, q]),)))
                ops.append(Operation("rz", (q,), (float(rz[ell, q]),)))
            parity = ell % 2
            for b in range(parity, n - 1, 2):
                ops.append(Operation("rzz", (b, b + 1), (float(rzz[ell, b]),)))
        return Circuit(n, tuple(ops))

    # ------------------------------------------------------------------
    # 2. One-Shot Parallel Quantum Interference & Born-Rule Collapse
    # ------------------------------------------------------------------
    def _interference_from_mps(
        self, psi_sites: list[np.ndarray]
    ) -> tuple[list[complex], list[float], list[float]]:
        if not self._weights:
            raise ValidationError(
                "Model has no trained quantum weight states yet. Call fit() first."
            )
        amps = [complex(mps_inner_product(w.sites, psi_sites)) for w in self._weights]
        fids = [min(1.0, float(abs(a) ** 2)) for a in amps]
        p = self.config.born_order
        raw = [max(f, 0.0) ** p for f in fids]
        total = float(sum(raw))
        if total <= 1e-30:
            probs = [1.0 / len(raw)] * len(raw)
        else:
            probs = [r / total for r in raw]
        return amps, fids, probs

    def predict(
        self,
        user_input: str | Sequence[float] | np.ndarray,
        *,
        compute_entropy: bool = False,
    ) -> NativeQuantumPrediction:
        """Encode user input to an n-qubit MPS and collapse via one-shot quantum interference."""
        psi = self.encode_input(user_input)
        amps, fids, probs = self._interference_from_mps(psi)
        best_idx = int(np.argmax(probs))
        best_w = self._weights[best_idx]
        ent = _mps_center_entropy_bits(psi) if compute_entropy else 0.0
        return NativeQuantumPrediction(
            predicted_label=best_w.label,
            response=best_w.response,
            probabilities={w.label: probs[i] for i, w in enumerate(self._weights)},
            fidelities={w.label: fids[i] for i, w in enumerate(self._weights)},
            amplitudes={w.label: amps[i] for i, w in enumerate(self._weights)},
            input_entanglement_bits=ent,
            num_qubits=self.config.num_qubits,
            max_bond_dim=self.config.max_bond_dim,
        )

    def ask(self, user_input: str) -> NativeQuantumPrediction:
        """One-shot non-autoregressive quantum response collapse for natural language input."""
        return self.predict(user_input, compute_entropy=True)

    # ------------------------------------------------------------------
    # 3. Quantum-State-Manifold Training (Riemannian MPS Updates)
    # ------------------------------------------------------------------
    def _ensure_weight_state(
        self,
        label: str,
        init_psi: list[np.ndarray],
        response: str | None = None,
    ) -> int:
        if label in self._label_to_idx:
            idx = self._label_to_idx[label]
            if response is not None:
                self._weights[idx].response = response
            return idx
        idx = len(self._weights)
        self._label_to_idx[label] = idx
        self._weights.append(
            QuantumWeightState(
                label=label,
                sites=[s.copy() for s in init_psi],
                response=response,
            )
        )
        return idx

    def _mps_geodesic_attract(
        self, weight_sites: list[np.ndarray], target_psi: list[np.ndarray], step: float
    ) -> list[np.ndarray]:
        """Move normalized MPS |omega> toward |psi> along phase-aligned Fubini-Study direction."""
        eta = max(0.0, min(0.95, float(step)))
        if eta <= 1e-12:
            return weight_sites
        overlap = complex(mps_inner_product(weight_sites, target_psi))
        phase_align = np.conj(overlap) / abs(overlap) if abs(overlap) > 1e-12 else 1.0 + 0.0j
        a = _mps_scale(weight_sites, 1.0 - eta)
        b = _mps_scale(target_psi, eta * phase_align)
        combined = _mps_add(a, b)
        compressed = _mps_compress(combined, self.config.max_bond_dim, self.config.svd_tolerance)
        return _mps_normalize(compressed)

    def _mps_geodesic_repel(
        self, weight_sites: list[np.ndarray], away_psi: list[np.ndarray], step: float
    ) -> list[np.ndarray]:
        """Push normalized MPS |omega> orthogonally away from |psi> to reduce interference."""
        eta = max(0.0, min(0.85, float(step)))
        if eta <= 1e-12:
            return weight_sites
        overlap = complex(mps_inner_product(away_psi, weight_sites))
        if abs(overlap) <= 1e-10:
            return weight_sites
        b = _mps_scale(away_psi, -eta * overlap)
        combined = _mps_add(weight_sites, b)
        norm_sq = float(np.real(mps_inner_product(combined, combined)))
        if not math.isfinite(norm_sq) or norm_sq <= 1e-14:
            return weight_sites
        compressed = _mps_compress(combined, self.config.max_bond_dim, self.config.svd_tolerance)
        return _mps_normalize(compressed)

    def train_step(
        self,
        user_input: str | Sequence[float] | np.ndarray,
        label: str,
        *,
        learning_rate: float = 0.25,
        repulsion_scale: float = 0.5,
        response: str | None = None,
    ) -> tuple[float, bool, float]:
        """Execute one online quantum-state weight update on the MPS manifold."""
        psi = self.encode_input(user_input)
        tgt_idx = self._ensure_weight_state(label, psi, response=response)
        _, fids, probs = self._interference_from_mps(psi)
        p_tgt = probs[tgt_idx]
        loss = -math.log(max(p_tgt, 1e-12))
        correct = int(np.argmax(probs)) == tgt_idx

        # Attractive update on target quantum weight state |omega_y>
        attract_step = learning_rate * (1.0 - p_tgt)
        self._weights[tgt_idx].sites = self._mps_geodesic_attract(
            self._weights[tgt_idx].sites, psi, attract_step
        )

        # Orthogonal repulsive update on competing quantum weight states |omega_k> (k != y)
        for k, w_state in enumerate(self._weights):
            if k == tgt_idx or probs[k] < 1e-3:
                continue
            repel_step = learning_rate * repulsion_scale * probs[k]
            w_state.sites = self._mps_geodesic_repel(w_state.sites, psi, repel_step)

        return loss, correct, fids[tgt_idx]

    def fit(
        self,
        inputs: Sequence[str | Sequence[float] | np.ndarray],
        labels: Sequence[str],
        *,
        responses: dict[str, str] | None = None,
        epochs: int = 8,
        learning_rate: float = 0.30,
        repulsion_scale: float = 0.60,
        lr_decay: float = 0.90,
        seed: int = 42,
    ) -> NativeQuantumTrainReport:
        """Train normalized MPS quantum weight states directly from raw inputs & labels."""
        if len(inputs) == 0 or len(inputs) != len(labels):
            raise ValidationError("inputs and labels must be non-empty and have equal length.")
        if epochs < 1:
            raise ValidationError("epochs must be >= 1.")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValidationError("learning_rate must be finite and positive.")

        resp_map = responses or {}
        # Pre-encode all user inputs immediately into n-qubit MPS quantum states
        encoded_states = [self.encode_input(x) for x in inputs]
        str_labels = [str(lb) for lb in labels]

        # Initialize each unseen concept's quantum weight state from its first input state
        for psi, lb in zip(encoded_states, str_labels, strict=True):
            self._ensure_weight_state(lb, psi, response=resp_map.get(lb))

        rng = np.random.default_rng(seed)
        n_samples = len(encoded_states)
        loss_hist: list[float] = []
        acc_hist: list[float] = []
        fid_hist: list[float] = []

        lr = float(learning_rate)
        for _ in range(epochs):
            order = rng.permutation(n_samples)
            ep_loss = 0.0
            ep_correct = 0
            ep_fid = 0.0
            for idx in order:
                psi = encoded_states[int(idx)]
                tgt_idx = self._label_to_idx[str_labels[int(idx)]]
                _, fids, probs = self._interference_from_mps(psi)
                p_tgt = probs[tgt_idx]
                ep_loss += -math.log(max(p_tgt, 1e-12))
                ep_correct += int(int(np.argmax(probs)) == tgt_idx)
                ep_fid += fids[tgt_idx]

                self._weights[tgt_idx].sites = self._mps_geodesic_attract(
                    self._weights[tgt_idx].sites, psi, lr * (1.0 - p_tgt)
                )
                for k, w_state in enumerate(self._weights):
                    if k == tgt_idx or probs[k] < 1e-3:
                        continue
                    w_state.sites = self._mps_geodesic_repel(
                        w_state.sites, psi, lr * repulsion_scale * probs[k]
                    )

            loss_hist.append(ep_loss / float(n_samples))
            acc_hist.append(ep_correct / float(n_samples))
            fid_hist.append(ep_fid / float(n_samples))
            lr *= float(lr_decay)

        max_err = max(abs(w.norm_squared() - 1.0) for w in self._weights)
        return NativeQuantumTrainReport(
            epochs=epochs,
            loss_history=tuple(loss_hist),
            accuracy_history=tuple(acc_hist),
            mean_target_fidelity_history=tuple(fid_hist),
            num_weight_states=len(self._weights),
            num_qubits=self.config.num_qubits,
            max_weight_norm_error=float(max_err),
        )

    def evaluate(
        self,
        inputs: Sequence[str | Sequence[float] | np.ndarray],
        labels: Sequence[str],
    ) -> dict[str, float]:
        """Evaluate accuracy, mean Born NLL loss, and mean target fidelity."""
        if len(inputs) == 0 or len(inputs) != len(labels):
            raise ValidationError("inputs and labels must be non-empty and have equal length.")
        total_loss = 0.0
        correct = 0
        total_fid = 0.0
        for x, y in zip(inputs, labels, strict=True):
            pred = self.predict(x)
            y_str = str(y)
            p_y = pred.probabilities.get(y_str, 1e-12)
            total_loss += -math.log(max(p_y, 1e-12))
            correct += int(pred.predicted_label == y_str)
            total_fid += pred.fidelities.get(y_str, 0.0)
        n = float(len(inputs))
        return {
            "accuracy": correct / n,
            "loss": total_loss / n,
            "mean_target_fidelity": total_fid / n,
        }

    # ------------------------------------------------------------------
    # 4. Quantum Weight Inspection & Serialization
    # ------------------------------------------------------------------
    def verify_quantum_weights(self, *, atol: float = 1e-8) -> dict[str, Any]:
        """Verify that every stored weight is a valid normalized MPS quantum state."""
        norms: dict[str, float] = {}
        max_err = 0.0
        max_chi = 1
        for w in self._weights:
            nsq = w.norm_squared()
            err = abs(nsq - 1.0)
            norms[w.label] = nsq
            max_err = max(max_err, err)
            max_chi = max(max_chi, w.max_bond_dim)
            if not math.isfinite(nsq) or err > atol:
                raise ValidationError(
                    f"Quantum weight state {w.label!r} is not unit-normalized: <w|w>={nsq}."
                )
        return {
            "valid": True,
            "num_weight_states": len(self._weights),
            "num_qubits": self.config.num_qubits,
            "max_norm_error": max_err,
            "max_bond_dim": max_chi,
            "norms": norms,
        }

    def weight_fidelity_matrix(self) -> np.ndarray:
        """Compute the C x C quantum fidelity matrix |<omega_i | omega_j>|^2."""
        c = len(self._weights)
        mat = np.zeros((c, c), dtype=np.float64)
        for i in range(c):
            mat[i, i] = 1.0
            for j in range(i + 1, c):
                ov = mps_inner_product(self._weights[i].sites, self._weights[j].sites)
                val = float(abs(ov) ** 2)
                mat[i, j] = val
                mat[j, i] = val
        return mat

    def weight_entanglement_entropies(self) -> dict[str, float]:
        """Return bipartite von Neumann entanglement entropy (bits) of each weight state."""
        return {w.label: _mps_center_entropy_bits(w.sites) for w in self._weights}

    def save_quantum_weights(self, path: str | Path) -> Path:
        """Persist all trained MPS quantum weight states & config to a ``.npz`` checkpoint."""
        target = Path(path)
        meta = {
            "config": {
                "num_qubits": self.config.num_qubits,
                "max_bond_dim": self.config.max_bond_dim,
                "svd_tolerance": self.config.svd_tolerance,
                "born_order": self.config.born_order,
                "encoding_layers": self.config.encoding_layers,
                "max_encoded_tokens": self.config.max_encoded_tokens,
            },
            "weights": [
                {"label": w.label, "response": w.response, "num_sites": len(w.sites)}
                for w in self._weights
            ],
        }
        arrays: dict[str, np.ndarray] = {"__meta__": np.array(json.dumps(meta), dtype=object)}
        for wi, w in enumerate(self._weights):
            for si, site in enumerate(w.sites):
                arrays[f"w{wi}_s{si}"] = np.asarray(site, dtype=np.complex128)
        np.savez(target, **arrays)
        return target if target.suffix == ".npz" else target.with_suffix(".npz")

    @classmethod
    def load_quantum_weights(cls, path: str | Path) -> NativeQuantumStateAI:
        """Load a trained ``NativeQuantumStateAI`` with all normalized MPS quantum weights."""
        data = np.load(Path(path), allow_pickle=True)
        meta = json.loads(str(data["__meta__"].item()))
        cfg = NativeQuantumAIConfig(**meta["config"])
        model = cls(cfg)
        for wi, w_info in enumerate(meta["weights"]):
            n_sites = int(w_info["num_sites"])
            sites = [np.asarray(data[f"w{wi}_s{si}"], dtype=np.complex128) for si in range(n_sites)]
            model._label_to_idx[w_info["label"]] = len(model._weights)
            model._weights.append(
                QuantumWeightState(
                    label=str(w_info["label"]),
                    sites=sites,
                    response=w_info.get("response"),
                )
            )
        model.verify_quantum_weights()
        return model


__all__ = [
    "NativeQuantumAIConfig",
    "NativeQuantumPrediction",
    "NativeQuantumStateAI",
    "NativeQuantumTrainReport",
    "QuantumWeightState",
]
