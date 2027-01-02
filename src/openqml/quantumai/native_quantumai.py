"""Trainable quantum-state prototype model.

The model uses the following representation and update rule:
  1. Every user input (natural language text or continuous vector) is immediately
     encoded into a normalized n-qubit Matrix Product State (MPS) quantum state
     ``|psi_in>`` via non-commuting brickwall Ry/Rz/Rzz entangling circuits.
  2. All trainable model weights are stored directly as normalized n-qubit MPS
     quantum states ``{|omega_c>}`` (``<omega_c|omega_c> = 1``), never as classical
     dense weight matrices.
  3. Inference scores Hilbert-space overlaps
     ``alpha_c = <omega_c|psi_in>`` and normalized fidelity measurement scores
     ``P(c) = |alpha_c|^(2p) / sum_k |alpha_k|^(2p)`` — no Transformer attention,
     no learned classical softmax head or autoregressive generation.
  4. Training optimizes the quantum weight states directly on the normalized MPS /
     Fubini-Study manifold via exact MPS linear combinations (``_mps_add``) and
     QR+SVD compression (``_mps_compress``), scaling polynomially in O(n * chi^3)
     with no hardcoded qubit ceiling (subject to the memory budget and optional bond truncation).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import ValidationError
from ..ir.core import Circuit, Operation, integer
from ..qml._archive import atomic_write, checked_npz
from ..sim._mps import (
    _apply_1q_site,
    _move_center,
    _shift_center_to_pair,
    _two_site,
    _validate_factorization_device,
    mps_inner_product,
    mps_log_inner_product,
)
from ._state_workspace import (
    budget_bytes,
    coherent_sum,
    normalize_state,
    require_bytes,
    state_bytes,
    state_factorization,
)

if TYPE_CHECKING:
    from ..sim.tensor_train import TensorTrainState
    from .momentum_qfi import MomentumQFIResult

_TOKEN_RE = re.compile(
    r"[\u3400-\u9fff\u3040-\u30ff]|(?:(?![\u3400-\u9fff\u3040-\u30ff])\w)+|[^\w\s]"
)


def _extract_tokens(text: str):
    """Stream ordered multilingual tokens and bigrams without storing the corpus."""
    prior = None
    for match in _TOKEN_RE.finditer(text):
        token = match.group().lower()
        if prior is not None:
            yield f"{prior}:{token}"
        yield token
        prior = token
    if prior is None:
        yield "<empty>"


def _token_gate_spec(
    unit: str, num_qubits: int
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[tuple[int, float], ...]]:
    """Use the UTF-8 length to size a sparse set of non-commuting rotations."""
    content = unit.encode("utf-8")
    digest = hashlib.blake2b(content, digest_size=32).digest()
    return get_compute_kernel().plan(
        "quantumai-token-rotations",
        (digest, len(content), num_qubits),
        lambda: _token_gate_spec_from_digest(digest, len(content), num_qubits),
    )


def _token_gate_spec_from_digest(digest, length, num_qubits):
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    k_active = min(max(length.bit_length(), 1), num_qubits)
    # Bound the squared rotation norm independently of token length.
    angle = math.pi / math.sqrt(2 * k_active)
    wires = tuple(int(w) for w in rng.choice(num_qubits, size=k_active, replace=False))
    ry_vals = tuple(float(v) for v in rng.uniform(-angle, angle, size=k_active))
    rz_vals = tuple(float(v) for v in rng.uniform(-angle, angle, size=k_active))
    bond_acc: dict[int, float] = {}
    if num_qubits >= 2:
        for w in wires:
            bond = w if w < num_qubits - 1 else num_qubits - 2
            bond_acc[bond] = bond_acc.get(bond, 0.0) + float(rng.uniform(-angle, angle))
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
    return np.array(
        [[e_neg, 0, 0, 0], [0, e_pos, 0, 0], [0, 0, e_pos, 0], [0, 0, 0, e_neg]],
        dtype=np.complex128,
    )


def _ry_rz_mat(ry: float, rz: float) -> np.ndarray:
    c, s = math.cos(0.5 * ry), math.sin(0.5 * ry)
    e = complex(math.cos(0.5 * rz), -math.sin(0.5 * rz))
    return np.array([[e * c, -e * s], [e.conjugate() * s, e.conjugate() * c]])


def _mps_center_entropy_bits(sites: list[np.ndarray]) -> float:
    """Compute bipartite von Neumann entanglement entropy (bits) across the middle cut."""
    n = len(sites)
    if n < 2:
        return 0.0
    mid = n // 2
    if sites[mid - 1].shape[2] == 1:
        return 0.0
    # Unit bonds separate tensor-product components. Only the component
    # spanning the requested cut contributes to its normalized spectrum.
    start, stop = mid - 1, mid + 1
    while start > 0 and sites[start].shape[0] != 1:
        start -= 1
    while stop < n and sites[stop - 1].shape[2] != 1:
        stop += 1
    work = [s.copy() for s in sites[start:stop]]
    mid -= start
    n = len(work)
    # Left-canonicalize up to mid-1, right-canonicalize from mid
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

    num_qubits: int
    born_order: int
    encoding_layers: int
    max_bond_dim: int | None = None
    svd_tolerance: float = 1e-10
    max_encoded_tokens: int | None = None
    max_memory_mb: float | None = None
    factorization_device: str = "cpu"

    def __post_init__(self) -> None:
        _validate_factorization_device(self.factorization_device)
        integer(self.num_qubits, "num_qubits", 1)
        if self.max_bond_dim is not None:
            integer(self.max_bond_dim, "max_bond_dim", 1)
        if not math.isfinite(self.svd_tolerance) or not 0.0 <= self.svd_tolerance < 1.0:
            raise ValidationError("svd_tolerance must be finite and in [0, 1).")
        integer(self.born_order, "born_order", 1)
        integer(self.encoding_layers, "encoding_layers", 1)
        if self.max_encoded_tokens is not None:
            integer(self.max_encoded_tokens, "max_encoded_tokens", 1)
        if self.max_memory_mb is not None:
            if not math.isfinite(self.max_memory_mb) or self.max_memory_mb <= 0:
                raise ValidationError("max_memory_mb must be finite and positive.")


@dataclass(slots=True)
class QuantumWeightState:
    """A single trainable model weight stored directly as a normalized n-qubit MPS state."""

    label: str
    sites: list[np.ndarray]

    @property
    def num_qubits(self) -> int:
        return len(self.sites)

    @property
    def max_bond_dim(self) -> int:
        return max((max(s.shape[0], s.shape[2]) for s in self.sites), default=1)

    def norm_squared(self) -> float:
        return float(np.real(mps_inner_product(self.sites, self.sites)))

    def momentum_qfi_spectrum(
        self,
        generators: np.ndarray | Sequence[np.ndarray],
        *,
        modes: Sequence[int] | None = None,
        max_memory_mb: float | None = None,
        factorization_device: str = "cpu",
    ) -> MomentumQFIResult:
        """Inspect spatial quantum information in this learned pure-state weight.

        The diagnostic neither modifies the learned tensors nor expands their
        Hilbert space. Contiguous weight buffers are shared with the simulator
        for the duration of the contraction.
        """
        from ..sim.tensor_train import TensorTrainState
        from .momentum_qfi import momentum_qfi_spectrum

        budget = budget_bytes(max_memory_mb)
        extra = 256 * len(self.sites) + sum(
            site.nbytes for site in self.sites if not site.flags.c_contiguous
        )
        require_bytes(state_bytes(self.sites) + extra, budget, "Weight momentum QFI")
        return momentum_qfi_spectrum(
            TensorTrainState(self.sites),
            generators,
            modes=modes,
            max_memory_mb=(budget - extra) / (1024**2),
            factorization_device=factorization_device,
        )

    def to_mps(self, *, max_memory_mb=None) -> TensorTrainState:
        """Copy the learned weight into the simulator's tensor-train representation."""
        from ..sim.tensor_train import TensorTrainState

        require_bytes(2 * state_bytes(self.sites), budget_bytes(max_memory_mb), "Tensor train")
        return TensorTrainState([site.copy() for site in self.sites])


@dataclass(frozen=True, slots=True)
class NativeQuantumPrediction:
    """Result of normalized quantum-state overlap scoring."""

    predicted_label: str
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

    Model representation and training:
      - User input (text or vector) is encoded directly into an n-qubit entangled
        quantum state ``|psi_in>`` from step 0.
      - Model weights are stored as normalized n-qubit MPS quantum states
        ``{|omega_c>}`` rather than classical floating-point weight matrices.
      - Training updates ``|omega_c>`` directly on the Fubini-Study / MPS manifold
        via coherent attractive + orthogonal repulsive MPS superposition and SVD
        compression.
      - Inference contracts quantum-state overlaps and
        normalizes their fidelity scores without an autoregressive decoder.
    """

    def __init__(
        self,
        config: NativeQuantumAIConfig,
        *,
        tokenizer=None,
        token_encoder=None,
    ) -> None:
        self.config: NativeQuantumAIConfig = config
        self._tokenizer = _extract_tokens if tokenizer is None else tokenizer
        self._token_encoder = _token_gate_spec if token_encoder is None else token_encoder
        self._weights: list[QuantumWeightState] = []
        self._label_to_idx: dict[str, int] = {}
        self._cached_bytes = 0
        self._budget = budget_bytes(self.config.max_memory_mb)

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
        # One contiguous allocation, disjoint writable site views.
        payload = np.zeros((self.config.num_qubits, 1, 2, 1), dtype=np.complex128)
        payload[:, 0, 0, 0] = 1
        return list(payload)

    def _resident_bytes(self) -> int:
        return self._cached_bytes + sum(state_bytes(w.sites) for w in self._weights)

    def _encoding_plan(self, user_input):
        """Yield fused local rotations and nearest-neighbour interactions."""
        n = self.num_qubits
        if isinstance(user_input, str):
            limit = self.config.max_encoded_tokens
            for pos, tok in enumerate(self._tokenizer(user_input)):
                if limit is not None and pos >= limit:
                    raise ValidationError("Input exceeds the explicitly configured token budget.")
                wires, ry_vals, rz_vals, bonds = self._token_encoder(tok, n)
                yield from zip(wires, ry_vals, rz_vals, strict=True)
                for b, angle in bonds:
                    yield b, angle, None
            return
        x = np.asarray(user_input, dtype=np.float64).reshape(-1)
        require_bytes(
            self._resident_bytes() + 32 * x.size + 64 * n, self._budget, "Vector encoding workspace"
        )
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise ValidationError("Input vector must be non-empty and finite.")
        # atan retains magnitude without overflowing for large finite coordinates.
        x = np.arctan(x)
        # Extra encoding layers consume every feature instead of silently
        # dropping a suffix when the input is longer than the register.
        layers = max(self.config.encoding_layers, (x.size + n - 1) // n)
        indices = np.arange(n, dtype=np.int64)
        for ell in range(layers):
            a = x[(ell * n + indices) % x.size]
            b = x[(ell * n + indices + 1) % x.size]
            ry = 2 * a / (ell + 1)
            rz = 2 * b / (ell + 1)
            for q in range(n):
                yield q, float(ry[q]), float(rz[q])
            for q in range(ell % 2, n - 1, 2):
                angle = float(a[q] * b[q] / (ell + 1))
                yield q, angle, None

    def encode_input(self, user_input: str | Sequence[float] | np.ndarray) -> list[np.ndarray]:
        """Encode raw text or a vector into a normalized MPS under the memory budget."""
        return self._encode_sites(user_input)[0]

    @state_factorization
    def _encode_sites(self, user_input):
        n = self.num_qubits
        resident = self._resident_bytes()
        # Reserve initial sites, Python overhead and vector angle workspace.
        require_bytes(resident + n * 448, self._budget, "Input encoding")
        sites = self._init_zero_mps()
        # Initial product sites all have the same shape; avoid an extra scan.
        allocated = n * state_bytes(sites[:1])
        # Maintain a separate canonical center in each connected component.
        # Sparse text can touch distant wires without sweeping inactive sites.
        parent: dict[int, int] = {}
        centers: dict[int, int] = {}
        sizes: dict[int, int] = {}
        angle_bound = 0.0

        def root(q):
            r = q
            while parent.get(r, r) != r:
                r = parent[r]
            while q != r:
                nxt = parent[q]
                parent[q] = r
                q = nxt
            return r

        for wire, angle, phase in self._encoding_plan(user_input):
            if phase is not None:
                sites[wire] = _apply_1q_site(sites[wire], _ry_rz_mat(angle, phase))
                continue
            a, b = root(wire), root(wire + 1)
            if a == b:
                # A canonical center on either of the gate's sites is sufficient.
                _shift_center_to_pair(sites, centers.get(a, a), wire, wire + 1)
            else:
                _move_center(sites, centers.get(a, a), wire)
                _move_center(sites, centers.get(b, b), wire + 1)
            left, right = sites[wire], sites[wire + 1]
            rows, cols = 2 * left.shape[0], 2 * right.shape[2]
            rank = min(rows, cols)
            chi = rank if self.config.max_bond_dim is None else min(rank, self.config.max_bond_dim)
            require_bytes(
                resident + allocated + 16 * (24 * rows * cols + (rows + cols) * chi),
                self._budget,
                "Input entangling gate",
            )
            before = left.nbytes + right.nbytes
            discarded, _ = _two_site(
                sites, (wire, wire + 1), _rzz_mat(angle), chi, self.config.svd_tolerance
            )
            angle_bound += math.asin(math.sqrt(discarded))
            allocated += sites[wire].nbytes + sites[wire + 1].nbytes - before
            if a != b:
                if sizes.get(a, 1) < sizes.get(b, 1):
                    a, b = b, a
                parent[b] = a
                sizes[a] = sizes.get(a, 1) + sizes.pop(b, 1)
                centers.pop(b, None)
            centers[a] = wire + 1
        return normalize_state(sites), math.sin(min(angle_bound, math.pi / 2))

    def to_circuit(self, user_input: str | Sequence[float] | np.ndarray) -> Circuit:
        """Export the untruncated unitary encoding circuit in OpenQML wire order."""
        ops: list[Operation] = []
        for wire, angle, phase in self._encoding_plan(user_input):
            if phase is None:
                ops.append(Operation("rzz", (wire, wire + 1), (angle,)))
            else:
                ops.append(Operation("ry", (wire,), (angle,)))
                ops.append(Operation("rz", (wire,), (phase,)))
            require_bytes(len(ops) * 512, self._budget, "Encoding circuit")
        return Circuit(self.num_qubits, tuple(ops))

    def encode_mps(self, user_input: str | Sequence[float] | np.ndarray) -> TensorTrainState:
        """Prepare a simulator tensor train with the encoding trace-distance bound."""
        from ..sim.tensor_train import TensorTrainState

        sites, bound = self._encode_sites(user_input)
        require_bytes(self._resident_bytes() + 2 * state_bytes(sites), self._budget, "Tensor train")
        return TensorTrainState(sites, truncation_error=bound)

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
        log_overlaps = [mps_log_inner_product(w.sites, psi_sites) for w in self._weights]
        mags = [min(0.0, log_mag) for _, log_mag in log_overlaps]
        amps = [
            phase * math.exp(log_mag)
            for (phase, _), log_mag in zip(log_overlaps, mags, strict=True)
        ]
        fids = [math.exp(2.0 * log_mag) for log_mag in mags]
        peak = max(mags)
        if peak == -math.inf:
            probs = [1.0 / len(fids)] * len(fids)
        else:
            # Subtract before multiplying by the Born order to avoid overflow
            # or underflow from forming the absolute power.
            raw = [math.exp(2.0 * self.config.born_order * (m - peak)) for m in mags]
            denom = math.fsum(raw)
            probs = [r / denom for r in raw]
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
            probabilities={w.label: probs[i] for i, w in enumerate(self._weights)},
            fidelities={w.label: fids[i] for i, w in enumerate(self._weights)},
            amplitudes={w.label: amps[i] for i, w in enumerate(self._weights)},
            input_entanglement_bits=ent,
            num_qubits=self.config.num_qubits,
            max_bond_dim=max(max(s.shape[0], s.shape[2]) for s in psi),
        )

    def ask(self, user_input: str) -> NativeQuantumPrediction:
        """Score text against quantum-state prototypes and return its associated label."""
        return self.predict(user_input, compute_entropy=True)

    # ------------------------------------------------------------------
    # 3. Quantum-State-Manifold Training (Riemannian MPS Updates)
    # ------------------------------------------------------------------
    def _ensure_weight_state(
        self,
        label: str,
        init_psi: list[np.ndarray],
    ) -> int:
        if label in self._label_to_idx:
            idx = self._label_to_idx[label]
            return idx
        require_bytes(
            self._resident_bytes() + 2 * state_bytes(init_psi),
            self._budget,
            "Quantum weight initialization",
        )
        idx = len(self._weights)
        self._label_to_idx[label] = idx
        self._weights.append(
            QuantumWeightState(
                label=label,
                sites=[s.copy() for s in init_psi],
            )
        )
        return idx

    @state_factorization
    def _mps_geodesic_attract(
        self,
        weight_sites: list[np.ndarray],
        target_psi: list[np.ndarray],
        step: float,
        overlap: complex,
    ) -> list[np.ndarray]:
        """Move normalized MPS |omega> toward |psi> along phase-aligned Fubini-Study direction."""
        eta = max(0.0, min(1.0, float(step)))
        if eta <= 1e-12:
            return weight_sites
        phase_align = np.conj(overlap) / abs(overlap) if abs(overlap) > 1e-12 else 1.0 + 0.0j
        # A retraction of the phase-aligned tangent direction (not a
        # classical dense parameter update).
        return coherent_sum(
            weight_sites,
            target_psi,
            1.0 - eta,
            eta * phase_align,
            max_bond=self.config.max_bond_dim,
            tolerance=self.config.svd_tolerance,
            budget=self._budget,
            resident=self._resident_bytes() + state_bytes(target_psi),
        )

    @state_factorization
    def _mps_geodesic_repel(
        self,
        weight_sites: list[np.ndarray],
        away_psi: list[np.ndarray],
        step: float,
        overlap: complex,
    ) -> list[np.ndarray]:
        """Push normalized MPS |omega> orthogonally away from |psi> to reduce interference."""
        eta = max(0.0, min(1.0, float(step)))
        if eta <= 1e-12:
            return weight_sites
        if abs(overlap) <= 1e-10 or (eta == 1 and abs(overlap) >= 1 - 1e-12):
            return weight_sites
        # For normalized states the norm of w - eta <psi|w> psi is
        # 1 - eta(2-eta)|<psi|w>|², so it cannot vanish for eta < 1.
        return coherent_sum(
            weight_sites,
            away_psi,
            1.0,
            -eta * overlap,
            max_bond=self.config.max_bond_dim,
            tolerance=self.config.svd_tolerance,
            budget=self._budget,
            resident=self._resident_bytes() + state_bytes(away_psi),
        )

    @staticmethod
    def _validate_optimizer(learning_rate, repulsion_scale, lr_decay=1.0):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValidationError("learning_rate must be finite and positive.")
        if not math.isfinite(repulsion_scale) or repulsion_scale < 0:
            raise ValidationError("repulsion_scale must be finite and non-negative.")
        if not math.isfinite(lr_decay) or not 0 < lr_decay <= 1:
            raise ValidationError("lr_decay must be in (0, 1].")

    def _update_encoded(self, psi, tgt_idx, learning_rate, repulsion_scale):
        overlaps, fids, probs = self._interference_from_mps(psi)
        p_tgt = probs[tgt_idx]
        loss = -math.log(max(p_tgt, 1e-300))
        correct = int(np.argmax(probs)) == tgt_idx
        self._weights[tgt_idx].sites = self._mps_geodesic_attract(
            self._weights[tgt_idx].sites,
            psi,
            learning_rate * (1.0 - p_tgt * fids[tgt_idx]),
            overlaps[tgt_idx],
        )
        for k, w_state in enumerate(self._weights):
            if k != tgt_idx and probs[k] > 0 and repulsion_scale > 0:
                w_state.sites = self._mps_geodesic_repel(
                    w_state.sites,
                    psi,
                    learning_rate * repulsion_scale * probs[k],
                    overlaps[k].conjugate(),
                )
        return loss, correct, fids[tgt_idx]

    def train_step(
        self,
        user_input: str | Sequence[float] | np.ndarray,
        label: str,
        *,
        learning_rate: float,
        repulsion_scale: float,
    ) -> tuple[float, bool, float]:
        """Execute one online quantum-state weight update on the MPS manifold."""
        self._validate_optimizer(learning_rate, repulsion_scale)
        psi = self.encode_input(user_input)
        tgt_idx = self._ensure_weight_state(str(label), psi)
        return self._update_encoded(psi, tgt_idx, learning_rate, repulsion_scale)

    def fit(
        self,
        inputs: Sequence[str | Sequence[float] | np.ndarray],
        labels: Sequence[str],
        *,
        epochs: int,
        learning_rate: float,
        repulsion_scale: float,
        lr_decay: float,
        seed: int | None = None,
    ) -> NativeQuantumTrainReport:
        """Train normalized MPS quantum weight states directly from raw inputs & labels."""
        if len(inputs) == 0 or len(inputs) != len(labels):
            raise ValidationError("inputs and labels must be non-empty and have equal length.")
        integer(epochs, "epochs", 1)
        self._validate_optimizer(learning_rate, repulsion_scale, lr_decay)
        str_labels = [str(lb) for lb in labels]
        rng = np.random.default_rng(seed)
        n_samples = len(inputs)
        loss_hist: list[float] = []
        acc_hist: list[float] = []
        fid_hist: list[float] = []
        # Cache only within one eighth of the budget, including Python object
        # overhead. Every other example is encoded on demand in each epoch.
        cache: dict[int, list[np.ndarray]] = {}
        try:
            for i, (x, label) in enumerate(zip(inputs, str_labels, strict=True)):
                psi = self.encode_input(x)
                self._ensure_weight_state(label, psi)
                size = state_bytes(psi)
                if self._cached_bytes + size <= self._budget // 8:
                    cache[i] = psi
                    self._cached_bytes += size
            lr = float(learning_rate)
            for _ in range(epochs):
                ep_loss = ep_correct = ep_fid = 0.0
                for idx in rng.permutation(n_samples):
                    i = int(idx)
                    psi = cache.get(i)
                    if psi is None:
                        psi = self.encode_input(inputs[i])
                    loss, correct, fid = self._update_encoded(
                        psi, self._label_to_idx[str_labels[i]], lr, repulsion_scale
                    )
                    ep_loss += loss
                    ep_correct += int(correct)
                    ep_fid += fid
                loss_hist.append(ep_loss / n_samples)
                acc_hist.append(ep_correct / n_samples)
                fid_hist.append(ep_fid / n_samples)
                lr *= lr_decay
        finally:
            cache.clear()
            self._cached_bytes = 0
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
            if len(w.sites) != self.num_qubits:
                raise ValidationError("Quantum weight has a different register width.")
            previous = 1
            for site in w.sites:
                if (
                    site.ndim != 3
                    or site.shape[:2] != (previous, 2)
                    or site.shape[2] < 1
                    or not np.isfinite(site).all()
                ):
                    raise ValidationError("Invalid quantum weight MPS tensor or bond.")
                previous = site.shape[2]
            if previous != 1:
                raise ValidationError("MPS must have open boundary bonds of dimension one.")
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
        require_bytes(self._resident_bytes() + 8 * c * c, self._budget, "Weight fidelity matrix")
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
        """Persist complex MPS amplitudes and configuration in a pickle-free checkpoint."""
        target = Path(path)
        meta = {
            "format": 2,
            "encoding": "angular",
            "config": asdict(self.config),
            "weights": [{"label": w.label, "num_sites": len(w.sites)} for w in self._weights],
        }
        arrays: dict[str, np.ndarray] = {"__meta__": np.array(json.dumps(meta))}
        for wi, w in enumerate(self._weights):
            for si, site in enumerate(w.sites):
                arrays[f"w{wi}_s{si}"] = np.asarray(site, dtype=np.complex128)
        target = target if target.suffix == ".npz" else Path(str(target) + ".npz")
        return atomic_write(target, lambda stream: np.savez(stream, **arrays))

    @classmethod
    def load_quantum_weights(
        cls,
        path: str | Path,
        *,
        max_memory_mb: float | None = None,
        trusted_legacy: bool = False,
        factorization_device: str | None = None,
    ) -> NativeQuantumStateAI:
        """Load state amplitudes, refusing pickled legacy metadata by default."""
        limit = budget_bytes(max_memory_mb)
        with checked_npz(path, limit, trusted_legacy=trusted_legacy) as (data, stored):
            archive_bytes = stored + 256 * len(data.files)
            require_bytes(archive_bytes, limit, "Quantum checkpoint")
            try:
                meta = json.loads(str(data["__meta__"].item()))
            except ValueError as exc:
                raise ValidationError(
                    "Cannot load pickled or malformed quantum checkpoint metadata. "
                    "Use trusted_legacy=True only for a trusted old checkpoint."
                ) from exc
            if meta.get("encoding") != "angular":
                raise ValidationError(
                    "This checkpoint uses an incompatible input encoding. Retrain the prototype "
                    "model from the original data to use angular encoding."
                )
            config = dict(meta["config"])
            if factorization_device is not None:
                config["factorization_device"] = factorization_device
            if max_memory_mb is not None:
                config["max_memory_mb"] = max_memory_mb
            model = cls(NativeQuantumAIConfig(**config))
            require_bytes(archive_bytes, model._budget, "Quantum checkpoint")
            for wi, info in enumerate(meta["weights"]):
                n_sites = integer(info["num_sites"], "num_sites", 1)
                label = str(info["label"])
                if n_sites != model.num_qubits or label in model._label_to_idx:
                    raise ValidationError("Invalid or duplicate checkpoint weight register.")
                sites = [
                    np.asarray(data[f"w{wi}_s{si}"], dtype=np.complex128) for si in range(n_sites)
                ]
                require_bytes(
                    model._resident_bytes() + state_bytes(sites),
                    model._budget,
                    "Quantum checkpoint",
                )
                model._label_to_idx[label] = len(model._weights)
                model._weights.append(QuantumWeightState(label, sites))
        model.verify_quantum_weights()
        return model


__all__ = [
    "NativeQuantumAIConfig",
    "NativeQuantumPrediction",
    "NativeQuantumStateAI",
    "NativeQuantumTrainReport",
    "QuantumWeightState",
]
