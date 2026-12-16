"""HQ-QID v13.0 Pillar 4: Two-State Vector Formalism (TSVF), Weak-Value Amplification & Cheshire
Cat.

Pure-quantum-physics-native retro-causal goal-conditioned reasoning built on:
1. Exact Aharonov-Albert-Vaidman (AAV) Anomalous Weak Value Amplification
   |A_w| >> ||A||_op verified against exact FFT von Neumann pointer evolution.
2. Exact Quantum Cheshire Cat (complete separation of particle presence in Left
   arm from its spin/semantic attribute in Right arm).
3. Exact Quantum Pigeonhole Paradox (3 qubits in 2 boxes with zero pairwise
   same-box ABL/weak probability across all three pairs).
4. Time-symmetric Aharonov-Bergmann-Lebowitz (ABL) retro-causal goal inference + Born collapse.

Theoretical anchors (2025-2026):
- TSVF & Born rule from backward-evolving states: https://arxiv.org/abs/2604.11968
- Coherence as resource for quantum pigeonhole paradoxes: https://arxiv.org/abs/2607.24282
- Anomalous weak pointer shifts as history interference: https://arxiv.org/abs/2608.15209
- Shot-noise-limit weak-value amplification: https://arxiv.org/abs/2602.17035
- Two-state generator extraction & Quantum Cheshire Cat: https://arxiv.org/abs/2607.26999
- Bipartite fermionic Quantum Cheshire Cat: https://arxiv.org/abs/2510.10091
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_I2 = np.eye(2, dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)


@dataclass
class TwoStateWeakValueReport:
    """Exact verification metrics for AAV weak values, Cheshire Cat, Pigeonhole, and ABL
    reasoning.
    """

    aav_weak_value: float
    pointer_effective_weak_value: float
    pointer_relative_error: float
    cheshire_pi_left: float
    cheshire_pi_right: float
    cheshire_spin_left: float
    cheshire_spin_right: float
    pigeonhole_max_same_box_prob: float
    pigeonhole_pair_probs: dict[str, float]
    forward_born_probs: np.ndarray
    retrocausal_abl_probs: np.ndarray


class TwoStateWeakValueEngine:
    """Retro-causal TSVF, weak-value amplification, Cheshire Cat, and ABL reasoning engine."""

    def run_tsvf_cognition(self, eps: float = 0.05) -> TwoStateWeakValueReport:
        """Execute AAV pointer check, Quantum Cheshire Cat, Pigeonhole, and ABL retro-causal
        inference.
        """
        # 1. Exact AAV Weak Value & exact FFT von Neumann pointer evolution exp(-i g sz (x) P)
        psi_i = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        psi_f = np.array(
            [np.sin(np.pi / 4.0 + eps), -np.cos(np.pi / 4.0 + eps)],
            dtype=np.complex128,
        )
        a_w = float(np.real(np.vdot(psi_f, _SZ @ psi_i) / np.vdot(psi_f, psi_i)))

        n_grid, half_l = 1024, 80.0
        x = np.linspace(-half_l, half_l, n_grid, endpoint=False)
        dx = float(x[1] - x[0])
        k = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=dx)

        sigma_p, g_coup = 10.0, 0.005
        phi0 = (2.0 * np.pi * sigma_p**2) ** (-0.25) * np.exp(-(x**2) / (4.0 * sigma_p**2))
        phi0_k = np.fft.fft(phi0)
        phi_plus = np.fft.ifft(np.exp(-1.0j * g_coup * k) * phi0_k)
        phi_minus = np.fft.ifft(np.exp(1.0j * g_coup * k) * phi0_k)

        phi_post = (
            np.conj(psi_f[0]) * psi_i[0] * phi_plus + np.conj(psi_f[1]) * psi_i[1] * phi_minus
        )
        prob_post = float(np.sum(np.abs(phi_post) ** 2) * dx)
        phi_norm = phi_post / np.sqrt(max(prob_post, 1e-15))
        eff_aw = float((np.sum(x * np.abs(phi_norm) ** 2) * dx) / g_coup)
        rel_err = float(abs(eff_aw - a_w) / max(abs(a_w), 1e-15))

        # 2. Exact Quantum Cheshire Cat: particle in Left arm, sigma_z spin in Right arm
        ket_l = np.array([1.0, 0.0], dtype=np.complex128)
        ket_r = np.array([0.0, 1.0], dtype=np.complex128)
        ket_px = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        ket_mx = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)

        qcc_i = np.kron((ket_l + ket_r) / np.sqrt(2.0), ket_px)
        qcc_f = (np.kron(ket_l, ket_px) + np.kron(ket_r, ket_mx)) / np.sqrt(2.0)
        qcc_ov = np.vdot(qcc_f, qcc_i)

        pi_l = np.kron(np.outer(ket_l, ket_l.conj()), _I2)
        pi_r = np.kron(np.outer(ket_r, ket_r.conj()), _I2)
        sz_l = np.kron(np.outer(ket_l, ket_l.conj()), _SZ)
        sz_r = np.kron(np.outer(ket_r, ket_r.conj()), _SZ)

        w_pi_l = float(np.real(np.vdot(qcc_f, pi_l @ qcc_i) / qcc_ov))
        w_pi_r = float(np.real(np.vdot(qcc_f, pi_r @ qcc_i) / qcc_ov))
        w_sz_l = float(np.real(np.vdot(qcc_f, sz_l @ qcc_i) / qcc_ov))
        w_sz_r = float(np.real(np.vdot(qcc_f, sz_r @ qcc_i) / qcc_ov))

        # 3. Exact Quantum Pigeonhole Paradox (3 qubits in 2 boxes)
        ket_plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        ket_pi = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
        pigeon_i = np.kron(np.kron(ket_plus, ket_plus), ket_plus)
        pigeon_f = np.kron(np.kron(ket_pi, ket_pi), ket_pi)

        i8 = np.eye(8, dtype=np.complex128)
        z1z2 = np.kron(np.kron(_SZ, _SZ), _I2)
        z2z3 = np.kron(np.kron(_I2, _SZ), _SZ)
        z1z3 = np.kron(np.kron(_SZ, _I2), _SZ)

        pair_probs: dict[str, float] = {}
        for label, zz in (("(1,2)", z1z2), ("(2,3)", z2z3), ("(1,3)", z1z3)):
            p_same = 0.5 * (i8 + zz)
            p_diff = i8 - p_same
            n_same = float(np.abs(np.vdot(pigeon_f, p_same @ pigeon_i)) ** 2)
            n_diff = float(np.abs(np.vdot(pigeon_f, p_diff @ pigeon_i)) ** 2)
            pair_probs[label] = n_same / max(n_same + n_diff, 1e-15)

        # 4. Retro-Causal Goal-Conditioned ABL Reasoning + Born Collapse
        x1 = np.kron(np.kron(_SX, _I2), _I2)
        x2 = np.kron(np.kron(_I2, _SX), _I2)
        x3 = np.kron(np.kron(_I2, _I2), _SX)
        h_reason = 0.8 * (z1z2 + z2z3) + 0.6 * (x1 + x2 + x3)
        evals, evecs = np.linalg.eigh(h_reason)
        u_half = (evecs * np.exp(-1.0j * evals * 0.7)) @ evecs.conj().T

        prior = np.zeros(8, dtype=np.complex128)
        prior[0] = 1.0
        goal = np.zeros(8, dtype=np.complex128)
        goal[7] = 1.0

        psi_fwd = u_half @ prior
        psi_bwd = u_half.conj().T @ goal

        p_fwd = np.abs(psi_fwd) ** 2
        p_fwd = p_fwd / max(float(np.sum(p_fwd)), 1e-15)

        abl_w = np.abs(np.conj(psi_bwd) * psi_fwd) ** 2
        p_abl = abl_w / max(float(np.sum(abl_w)), 1e-15)

        return TwoStateWeakValueReport(
            aav_weak_value=a_w,
            pointer_effective_weak_value=eff_aw,
            pointer_relative_error=rel_err,
            cheshire_pi_left=w_pi_l,
            cheshire_pi_right=w_pi_r,
            cheshire_spin_left=w_sz_l,
            cheshire_spin_right=w_sz_r,
            pigeonhole_max_same_box_prob=float(max(pair_probs.values())),
            pigeonhole_pair_probs=pair_probs,
            forward_born_probs=p_fwd,
            retrocausal_abl_probs=p_abl,
        )
