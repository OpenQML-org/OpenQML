"""Quantum Magic (Stabilizer Rényi Entropy M_2), Pauli Complexity & Feedback-QRC / TD-QELM.

Implements:
- Exact O(n 4^n) Fast Walsh-Hadamard Transform (FWHT) Stabilizer Rényi Entropy M_2 for both
  pure and mixed n-qubit states (Sierant et al., arXiv:2601.07824, Jan 2026; Plodzien,
  arXiv:2609.32025, Sep 2026; Maronese et al., arXiv:2506.13605).
- Unified Entanglement-Magic Operator Complexity R_4 = W(O) + S_4(O) for Pauli-propagation
  resistance auditing (Kaneyasu & Hasegawa, arXiv:2508.11969, Aug 2026).
- Measurement-Feedback Quantum Reservoir Computing (QRC) & Non-Autoregressive Time-Delayed
  Quantum Extreme Learning Machine (TD-QELM) with closed-form ridge readout (Monomi et al.,
  arXiv:2503.17939; Kawanabe et al., arXiv:2602.21544; Ramon-Escandell et al., arXiv:2608.28440).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ..errors import NumericalError, ValidationError
from ..sim._mps_trajectory import MPSTrajectory
from ..sim.tensor_train import TensorTrainState
from ._state_workspace import budget_bytes, require_bytes, state_bytes


@dataclass(frozen=True, slots=True)
class MagicAuditResult:
    """Joint magic & simulability audit for an n-qubit quantum state."""

    num_qubits: int
    m2_sre: float  # Stabilizer Rényi Entropy M_2 (0 for all Clifford/stabilizer states)
    product_magic_ceiling: float  # n * log2(3/2) ~= 0.585 * n
    exceeds_product_magic_ceiling: bool
    is_non_clifford: bool


def _fwht_inplace(a: np.ndarray) -> np.ndarray:
    """Unnormalized Fast Walsh-Hadamard Transform along the last axis in O(n 2^n)."""
    out = np.asarray(a, dtype=np.complex128).copy()
    n = out.shape[-1]
    h = 1
    while h < n:
        out = out.reshape(*out.shape[:-1], -1, 2 * h)
        u = out[..., :h].copy()
        v = out[..., h:]
        out[..., :h] = u + v
        out[..., h:] = u - v
        out = out.reshape(*out.shape[:-2], n)
        h <<= 1
    return out


def exact_m2_pure_fwht(psi: np.ndarray) -> float:
    """Exact M_2 Stabilizer Rényi Entropy for an n-qubit pure state in O(n 4^n).

    M_2(|psi>) = -log2( (1/2^n) * sum_{P in P_n} <psi|P|psi>^4 ).
    Satisfies M_2 = 0 iff |psi> is a stabilizer (Clifford) state, and
    M_2(product) <= n * log2(3/2) ~= 0.585 * n.
    """
    vec = np.asarray(psi, dtype=np.complex128).ravel()
    dim = vec.size
    if dim == 0 or (dim & (dim - 1)) != 0:
        raise ValueError("Statevector dimension must be a power of 2.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Statevector must contain only finite entries.")
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Statevector must have finite non-zero norm.")
    vec = vec / norm

    idx = np.arange(dim, dtype=np.int64)
    sum_p4 = 0.0
    for x_mask in range(dim):
        v = np.conj(vec) * vec[idx ^ x_mask]
        pauli_exp = _fwht_inplace(v)
        sum_p4 += float(np.sum(np.abs(pauli_exp) ** 4))
    return float(max(0.0, -np.log2(max(sum_p4 / dim, 1e-15))))


def exact_m2_mixed_fwht(rho: np.ndarray) -> float:
    """Exact mixed-state M_2 SRE: M2_tilde(rho) = -log2(sum_P Tr(P rho)^4 / (2^n Tr(rho^2))).

    Vanishes identically for pure stabilizer states and uniform stabilizer projectors
    including maximally mixed I / 2^n.
    """
    mat = np.asarray(rho, dtype=np.complex128)
    if (
        mat.ndim != 2
        or mat.shape[0] == 0
        or mat.shape[1] != mat.shape[0]
        or (mat.shape[0] & (mat.shape[0] - 1) != 0)
    ):
        raise ValueError("rho must be a (2^n, 2^n) density matrix.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("rho must contain only finite entries.")
    dim = mat.shape[0]
    purity = float(np.real(np.trace(mat @ mat)))
    if not np.isfinite(purity) or purity <= 1e-15:
        raise ValueError("rho must have strictly positive finite purity.")
    idx = np.arange(dim, dtype=np.int64)
    sum_p4 = 0.0
    for x_mask in range(dim):
        diag_x = mat[idx ^ x_mask, idx]
        pauli_exp = _fwht_inplace(diag_x)
        sum_p4 += float(np.sum(np.abs(pauli_exp) ** 4))
    return float(max(0.0, -np.log2(max(sum_p4 / max(dim * purity, 1e-15), 1e-15))))


def _exact_m2_mps(state: TensorTrainState, budget: int) -> float:
    """Contract the normalized four-replica Pauli moment in virtual-bond space.

    On each site (I^4 + X^4 + Y^4 + Z^4)/2 is the sum of four projectors
    onto unnormalized even-parity complementary bit-pair vectors. Contracting
    these physical legs leaves only the four-copy virtual bonds. Rescaling
    the environment at each site avoids underflow on wide magic states.
    """
    if any(d != 2 for d in state.phys_dims):
        raise ValidationError("Stabilizer Rényi entropy requires qubit MPS cores.")
    # Reject large replica environments before any four-copy allocation.
    input_bytes = state_bytes(state.cores)
    for a in state.cores:
        left, right = a.shape[0] ** 4, a.shape[2] ** 4
        require_bytes(
            3 * input_bytes + 128 * (left**2 + left * right + right**2),
            budget,
            "Four-replica magic contraction",
        )
    normalized = MPSTrajectory(state.n_sites, budget, initial=state).sites
    env = np.ones((1, 1), dtype=complex)
    log_scale = 0.0
    for a in normalized:
        right = a.shape[2] ** 4
        out = np.zeros((right, right), dtype=complex)
        # Select the four complementary pairs with first bit zero and even parity.
        for bits in ((0, 0, 0, 0), (0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)):
            block = np.ones((1, 1), dtype=complex)
            inverse = block.copy()
            for bit in bits:
                block = np.kron(block, a[:, bit, :])
                inverse = np.kron(inverse, a[:, 1 - bit, :])
            block += inverse
            out += block.conj().T @ (env @ block)
        scale = float(np.max(np.abs(out)))
        if not np.isfinite(scale) or scale <= 0:
            raise NumericalError("Four-replica Pauli moment is zero or nonfinite.")
        env = out / scale
        log_scale += math.log(scale)
    value = float(env[0, 0].real)
    if value <= 0 or not np.isfinite(value):
        raise NumericalError("Invalid normalized Pauli moment.")
    return max(0.0, -(log_scale + math.log(value)) / math.log(2))


def audit_quantum_magic(
    state_or_rho: np.ndarray | TensorTrainState,
    *,
    max_memory_mb: float | None = None,
) -> MagicAuditResult:
    """Audit magic directly on a qubit MPS or an explicit dense quantum state."""
    budget = budget_bytes(max_memory_mb)
    if isinstance(state_or_rho, TensorTrainState):
        n_qubits = state_or_rho.n_sites
        m2 = _exact_m2_mps(state_or_rho, budget)
    else:
        shape = np.shape(state_or_rho)
        if len(shape) not in (1, 2) or not all(shape):
            raise ValidationError("Magic audit requires a statevector or density matrix.")
        require_bytes(128 * int(np.prod(shape, dtype=object)), budget, "Dense magic audit")
        arr = np.asarray(state_or_rho, dtype=np.complex128)
        dim = arr.shape[0]
        m2 = exact_m2_pure_fwht(arr) if arr.ndim == 1 else exact_m2_mixed_fwht(arr)
        n_qubits = dim.bit_length() - 1
    ceiling = float(n_qubits * np.log2(1.5))
    return MagicAuditResult(
        num_qubits=n_qubits,
        m2_sre=m2,
        product_magic_ceiling=ceiling,
        exceeds_product_magic_ceiling=m2 > ceiling,
        is_non_clifford=m2 > 1e-6,
    )


def pauli_operator_complexity(
    pauli_coeffs: np.ndarray, pauli_weights: np.ndarray
) -> dict[str, float]:
    """Kaneyasu-Hasegawa (arXiv:2508.11969) entanglement W(O), magic S_4(O) & total R_4(O)."""
    p = np.abs(np.asarray(pauli_coeffs, dtype=np.complex128)) ** 2
    p = p / max(float(np.sum(p)), 1e-15)
    w_arr = np.asarray(pauli_weights, dtype=np.float64)
    nz = p[p > 1e-15]
    w_ent = float(np.sum(p * w_arr))
    s4_mag = float(-np.sum(nz * (np.log(nz) / np.log(4.0))))
    return {"W_entanglement": w_ent, "S4_magic": s4_mag, "R4_total": w_ent + s4_mag}


class FeedbackQRCAndTDQELM:
    """1D Mixed-Field Ising Quantum Reservoir supporting Feedback-QRC & Non-AR TD-QELM.

    Operates at the edge-of-chaos regime (J=1.0, hx=1.05, hz=0.5) with zero quantum
    backpropagation: trains via a single closed-form ridge solve W* = (X^T X + lam I)^{-1} X^T Y
    and projects an entire sequence window to all target outputs in 1 parallel shot.
    """

    def __init__(
        self,
        num_qubits: int,
        *,
        j_coupling: float,
        hx: float,
        hz: float,
        dt: float,
        a_in: float,
        a_fb: float,
    ) -> None:
        self.num_qubits = int(num_qubits)
        self.a_in = float(a_in)
        self.a_fb = float(a_fb)
        self.u_res = self._build_mfim_unitary(self.num_qubits, j_coupling, hx, hz, dt)
        self.readout_weight: np.ndarray | None = None

    @staticmethod
    def _build_mfim_unitary(n: int, j_c: float, hx: float, hz: float, dt: float) -> np.ndarray:
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            n, exponent_scale=2, itemsize=16, copies=4, label="Magic Reservoir MFIM unitary"
        )
        eye = np.eye(2, dtype=np.complex128)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

        def kron_op(op_map: dict[int, np.ndarray]) -> np.ndarray:
            out = op_map.get(0, eye)
            for q in range(1, n):
                out = np.kron(out, op_map.get(q, eye))
            return out

        h_mat = np.zeros((1 << n, 1 << n), dtype=np.complex128)
        for q in range(n):
            h_mat += hx * kron_op({q: sx}) + hz * kron_op({q: sz})
            if q < n - 1:
                h_mat += j_c * kron_op({q: sx, q + 1: sx})
        return expm(-1j * h_mat * dt)

    def _encode_ry_product(self, angles: np.ndarray) -> np.ndarray:
        """Prepare batch (B, n) -> (B, 2^n) product states."""
        ang = np.asarray(angles, dtype=np.float64)
        bsz = ang.shape[0]
        state = np.stack([np.cos(0.5 * ang[:, 0]), np.sin(0.5 * ang[:, 0])], axis=-1)
        for q in range(1, self.num_qubits):
            qs = np.stack([np.cos(0.5 * ang[:, q]), np.sin(0.5 * ang[:, q])], axis=-1)
            state = (state[:, :, None] * qs[:, None, :]).reshape(bsz, -1)
        return state.astype(np.complex128)

    def _measure_z_and_zz(self, state: np.ndarray) -> np.ndarray:
        """Extract local <Z_i> and nearest-neighbor <Z_i Z_{i+1}> features: (B, 2n - 1)."""
        bsz = state.shape[0]
        probs = (state.real**2 + state.imag**2).reshape(bsz, *([2] * self.num_qubits))
        feats: list[np.ndarray] = []
        for q in range(self.num_qubits):
            axes = tuple(i + 1 for i in range(self.num_qubits) if i != q)
            p0 = np.take(probs, 0, axis=q + 1).sum(
                axis=tuple(a - (1 if a > q + 1 else 0) for a in axes)
            )
            feats.append(2.0 * p0 - 1.0)
        for q in range(self.num_qubits - 1):
            p00 = np.take(np.take(probs, 0, axis=q + 1), 0, axis=q + 1)
            p11 = np.take(np.take(probs, 1, axis=q + 1), 1, axis=q + 1)
            p_same = p00 + p11
            if p_same.ndim > 1:
                p_same = p_same.sum(axis=tuple(range(1, p_same.ndim)))
            feats.append(2.0 * p_same - 1.0)
        return np.stack(feats, axis=-1)

    def extract_parallel_td_qelm(self, windows: np.ndarray) -> np.ndarray:
        """Non-autoregressive single-pass TD-QELM feature map: (B, n) -> (B, 2n - 1)."""
        psi = (
            self._encode_ry_product(self.a_in * np.asarray(windows, dtype=np.float64))
            @ self.u_res.T
        )
        return self._measure_z_and_zz(psi)

    def extract_feedback_qrc(self, seq_batch: np.ndarray) -> np.ndarray:
        """Measurement-feedback QRC: (B, T, n) -> (B, T, 2n - 1)."""
        seq = np.asarray(seq_batch, dtype=np.float64)
        bsz, steps, _ = seq.shape
        z_prev = np.zeros((bsz, self.num_qubits), dtype=np.float64)
        outputs: list[np.ndarray] = []
        for t in range(steps):
            angles = self.a_in * seq[:, t] + self.a_fb * z_prev
            psi = self._encode_ry_product(angles) @ self.u_res.T
            feats = self._measure_z_and_zz(psi)
            z_prev = feats[:, : self.num_qubits]
            outputs.append(feats)
        return np.stack(outputs, axis=1)

    def fit_ridge(self, features: np.ndarray, targets: np.ndarray, lam: float) -> np.ndarray:
        """Closed-form ridge readout W* = (X^T X + lam I)^{-1} X^T Y (zero quantum backprop)."""
        x_raw = np.asarray(features, dtype=np.float64)
        x = np.concatenate([x_raw, np.ones((x_raw.shape[0], 1), dtype=np.float64)], axis=1)
        y = np.asarray(targets, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        d = x.shape[1]
        reg = lam * np.eye(d)
        reg[-1, -1] = 1e-9
        self.readout_weight = np.linalg.solve(x.T @ x + reg, x.T @ y)
        return self.readout_weight

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.readout_weight is None:
            raise RuntimeError("Call fit_ridge() before predict().")
        x_raw = np.asarray(features, dtype=np.float64)
        x = np.concatenate([x_raw, np.ones((x_raw.shape[0], 1), dtype=np.float64)], axis=1)
        return x @ self.readout_weight
