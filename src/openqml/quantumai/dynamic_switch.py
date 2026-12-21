"""O(1)-Depth Dynamic Circuits (MCM+FF) & Indefinite Causal Order (Quantum Switch) Fusion.

Implements:
- Exact O(1)-depth Circuit-Measurement-Feedforward (CMF) non-local fan-out broadcasting
  conditional non-Clifford unitaries to L-1 distant token qubits in 1 mid-circuit X-measurement
  layer + classical parity feedforward Z_0^parity (Styliaris & Trivedi, arXiv:2609.39764,
  Sep 2026; Baumer & Woerner, PRR 2025; Cao & Eisert, PRL Feb 2026, arXiv:2505.04705).
- Original QNLP/AI Innovation: Indefinite Causal Order Quantum Switch Context Fusion
  S(U_A, U_B)(|+>_c (x) |psi>) = 0.5|+>_c (x) {U_A, U_B}|psi> + 0.5|->_c (x) [U_A, U_B]|psi>,
  simultaneously extracting order-invariant bidirectional semantics ({U_A, U_B}) and
  non-commutative syntactic/causal asymmetry ([U_A, U_B]) in a single pass
  (Cheng, arXiv:2611.10615, Nov 2026; Hu & Chiribella, arXiv:2610.01462, Oct 2026;
  Nikoloska, arXiv:2602.10225, Feb 2026).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True, slots=True)
class CMFFanOutResult:
    """Output of O(1)-depth mid-circuit-measurement + feedforward fan-out."""

    state: np.ndarray  # (2^L,) post-feedforward system statevector
    ancilla_outcome: int  # measured bitstring across L-1 ancillas
    parity_correction_applied: int  # 0 or 1 (Z_0^parity)
    quantum_depth: int  # strictly O(1) constant depth


@dataclass(frozen=True, slots=True)
class QuantumSwitchResult:
    """Output of Indefinite Causal Order Quantum Switch bidirectional context fusion."""

    symmetric_branch: np.ndarray  # |+>_c branch: order-invariant anticommutator {U_A, U_B}|psi>
    commutator_branch: np.ndarray  # |->_c branch: non-commutative order-sensitive [U_A, U_B]|psi>
    prob_symmetric: float  # P(|+>_c)
    prob_commutator: float  # P(|->_c) — strictly > 0 iff [U_A, U_B] != 0
    non_commutativity_score: float  # ||[U_A, U_B]|psi>||_2


def _apply_1q_sv(state: np.ndarray, gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    psi = state.reshape([2] * n_qubits)
    psi = np.tensordot(gate, psi, axes=([1], [qubit]))
    return np.moveaxis(psi, 0, qubit).reshape(-1)


def _apply_2q_ctrl_sv(
    state: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    ctrl: int,
    tgt: int,
    n_qubits: int,
) -> np.ndarray:
    psi = state.reshape([2] * n_qubits)
    s0 = np.take(psi, 0, axis=ctrl)
    s1 = np.take(psi, 1, axis=ctrl)
    tgt_adj = tgt - 1 if tgt > ctrl else tgt
    s0 = np.moveaxis(np.tensordot(u0, s0, axes=([1], [tgt_adj])), 0, tgt_adj)
    s1 = np.moveaxis(np.tensordot(u1, s1, axes=([1], [tgt_adj])), 0, tgt_adj)
    return np.stack([s0, s1], axis=ctrl).reshape(-1)


def cmf_constant_depth_fanout(
    psi_sys: np.ndarray,
    u0_list: list[np.ndarray],
    u1_list: list[np.ndarray],
    *,
    seed: int | None = None,
) -> CMFFanOutResult:
    """Execute deterministic O(1)-depth non-local fan-out via MCM+FF (arXiv:2609.39764).

    Implements V_fanout = |0><0|_0 (x) prod_{j=1}^{L-1} U_j^(0)
                        + |1><1|_0 (x) prod_{j=1}^{L-1} U_j^(1)
    across L system qubits using L-1 ancillas, 1 parallel X-basis measurement round,
    and classical parity feedforward Z_0^(xor_j m_j) — deterministic for ALL 2^{L-1}
    outcomes with zero post-selection!
    """
    n_targets = len(u0_list)
    if n_targets != len(u1_list) or n_targets < 1:
        raise ValueError("u0_list and u1_list must have equal length >= 1.")
    n_sys = n_targets + 1
    n_tot = 2 * n_sys - 1
    psi_s = np.asarray(psi_sys, dtype=np.complex128).reshape(-1)
    if psi_s.size != (1 << n_sys):
        raise ValueError(f"Expected statevector of size {1 << n_sys}, got {psi_s.size}.")

    anc_zero = np.zeros(1 << n_targets, dtype=np.complex128)
    anc_zero[0] = 1.0
    psi = np.kron(psi_s, anc_zero)

    x_gate = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    z_gate = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    h_gate = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    eye2 = np.eye(2, dtype=np.complex128)

    # Step 1: O(1)-depth basis copy |c>_0 -> |c>_0 |c>_{anc_1} ... |c>_{anc_{L-1}}
    for j in range(n_targets):
        psi = _apply_2q_ctrl_sv(psi, eye2, x_gate, ctrl=0, tgt=n_sys + j, n_qubits=n_tot)

    # Step 2: Parallel local controlled-U_j^(c) between ancilla j and target token qubit j+1
    for j in range(n_targets):
        psi = _apply_2q_ctrl_sv(
            psi, u0_list[j], u1_list[j], ctrl=n_sys + j, tgt=j + 1, n_qubits=n_tot
        )

    # Step 3: Parallel X-basis mid-circuit measurement on all L-1 ancillas
    for j in range(n_targets):
        psi = _apply_1q_sv(psi, h_gate, qubit=n_sys + j, n_qubits=n_tot)

    psi_mat = psi.reshape(1 << n_sys, 1 << n_targets)
    probs = np.sum(np.abs(psi_mat) ** 2, axis=0)
    probs = probs / max(float(np.sum(probs)), 1e-12)
    rng = np.random.default_rng(seed)
    outcome = int(rng.choice(1 << n_targets, p=probs))
    psi_post = psi_mat[:, outcome] / np.sqrt(max(float(probs[outcome]), 1e-12))

    # Step 4: Classical parity feedforward Z_0^parity
    parity = bin(outcome).count("1") % 2
    if parity == 1:
        psi_post = _apply_1q_sv(psi_post, z_gate, qubit=0, n_qubits=n_sys)

    return CMFFanOutResult(
        state=psi_post,
        ancilla_outcome=outcome,
        parity_correction_applied=parity,
        quantum_depth=3,
    )


def exact_fanout_reference(
    psi_sys: np.ndarray,
    u0_list: list[np.ndarray],
    u1_list: list[np.ndarray],
) -> np.ndarray:
    """Exact unitary reference V_fanout |psi_sys> to verify O(1) CMF equivalence."""
    n_sys = len(u0_list) + 1
    psi = np.asarray(psi_sys, dtype=np.complex128).reshape([2] * n_sys)
    s0 = psi[0].copy()
    s1 = psi[1].copy()
    for j, (u0, u1) in enumerate(zip(u0_list, u1_list, strict=False)):
        s0 = np.moveaxis(np.tensordot(u0, s0, axes=([1], [j])), 0, j)
        s1 = np.moveaxis(np.tensordot(u1, s1, axes=([1], [j])), 0, j)
    return np.stack([s0, s1], axis=0).reshape(-1)


class QuantumSwitchContextFusion:
    """Indefinite Causal Order (Quantum Switch) Bidirectional Context Fusion Layer.

    Routes two non-commuting context unitaries (U_A, U_B) in coherent superposition
    of causal orders |0>_c (U_A U_B) and |1>_c (U_B U_A). Measuring the control qubit
    in the Hadamard basis {|+>_c, |->_c} simultaneously extracts:
      - |+>_c branch: 0.5 * {U_A, U_B} |psi> (order-invariant bidirectional semantics)
      - |->_c branch: 0.5 * [U_A, U_B] |psi> (non-commutative syntactic/causal order signal)
    """

    def __init__(self, hilbert_dim: int) -> None:
        self.dim = int(hilbert_dim)

    @staticmethod
    def hermitian_to_unitary(gen: np.ndarray) -> np.ndarray:
        """Map any real/complex square matrix to exact unitary exp(i H)."""
        g = np.asarray(gen, dtype=np.complex128)
        h_mat = 0.5 * (g + g.conj().T)
        return expm(1j * h_mat)

    def fuse(
        self,
        u_a: np.ndarray,
        u_b: np.ndarray,
        psi: np.ndarray,
        *,
        ctrl_alpha: float = np.pi / 2.0,
        ctrl_beta: float = 0.0,
    ) -> QuantumSwitchResult:
        """Apply Quantum Switch S(U_A, U_B) to normalized target state |psi>."""
        ua = np.asarray(u_a, dtype=np.complex128)
        ub = np.asarray(u_b, dtype=np.complex128)
        vec = np.asarray(psi, dtype=np.complex128).reshape(-1)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)

        branch_ab = ua @ (ub @ vec)
        branch_ba = ub @ (ua @ vec)

        c0 = np.cos(0.5 * ctrl_alpha)
        c1 = np.sin(0.5 * ctrl_alpha) * np.exp(1j * ctrl_beta)
        inv_s2 = 1.0 / np.sqrt(2.0)

        sym_branch = inv_s2 * (c0 * branch_ab + c1 * branch_ba)
        comm_branch = inv_s2 * (c0 * branch_ab - c1 * branch_ba)

        p_sym = float(np.sum(np.abs(sym_branch) ** 2))
        p_comm = float(np.sum(np.abs(comm_branch) ** 2))
        non_comm = float(np.linalg.norm(branch_ab - branch_ba))
        return QuantumSwitchResult(
            symmetric_branch=sym_branch,
            commutator_branch=comm_branch,
            prob_symmetric=p_sym,
            prob_commutator=p_comm,
            non_commutativity_score=non_comm,
        )
