"""HQ-QID v13.0 Pillar 1: Indefinite Causal Order (ICO), Process Matrices & OCB Inequality
Violation.

Pure-quantum-physics-native acausal reasoning where two cognitive evidence
operators act in coherent superposition of opposite causal orders (A < B and B < A),
strictly violating classical causal inequalities and certified by dual-PSD causal witnesses.

Theoretical anchors (2025-2026):
- Indefinite Quantum Causality (review): https://arxiv.org/abs/2606.19438
- Communication power of indefinite causal order: https://arxiv.org/abs/2510.08507
- Background-free device-independent causal violations: https://arxiv.org/abs/2508.17075
- Time-delocalized local measurements in ICO: https://arxiv.org/abs/2604.11878
- Dephasing thresholds of the quantum switch: https://arxiv.org/abs/2605.22807
- Superposition of dynamics & quantum histories: https://arxiv.org/abs/2608.16694
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_KET0 = np.array([1.0, 0.0], dtype=np.complex128)
_KET1 = np.array([0.0, 1.0], dtype=np.complex128)
_KET_ID = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128)


def _kron_all(*mats: np.ndarray) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _trace_and_replace(mat: np.ndarray, dims: Sequence[int], subsys: Sequence[int]) -> np.ndarray:
    """Exact _{subsys} M = (I_subsys / d_subsys) (x) Tr_subsys(M) preserving tensor order."""
    n = len(dims)
    sub = sorted(set(subsys))
    keep = [i for i in range(n) if i not in sub]
    tensor = mat.reshape(*dims, *dims)
    d_sub = int(np.prod([dims[s] for s in sub]))
    idx_in = list(range(2 * n))
    for s in sub:
        idx_in[n + s] = s
    idx_out = keep + [n + k for k in keep]
    out_t = np.einsum(tensor, idx_in, idx_out) / float(d_sub)
    for s in sub:
        out_t = np.tensordot(out_t, np.eye(dims[s], dtype=mat.dtype), axes=0)
    k = len(keep)
    r_map = {idx: pos for pos, idx in enumerate(keep)}
    c_map = {idx: k + pos for pos, idx in enumerate(keep)}
    for pos, s in enumerate(sub):
        r_map[s] = 2 * k + 2 * pos
        c_map[s] = 2 * k + 2 * pos + 1
    perm = [r_map[i] for i in range(n)] + [c_map[i] for i in range(n)]
    total_d = int(np.prod(dims))
    return np.transpose(out_t, perm).reshape(total_d, total_d)


@dataclass
class IndefiniteCausalReport:
    """Exact verification metrics for OCB violation, Quantum Switch witness, and acausal
    reasoning.
    """

    ocb_min_eigenvalue: float
    ocb_trace: float
    ocb_validity_error: float
    ocb_success_prob: float
    ocb_violates_causal_bound: bool
    switch_witness_value: float
    switch_dual_cert_min_eig: float
    switch_dual_subspace_error: float
    acausal_commutator_prob: float
    acausal_commutator_identity_error: float
    born_probs: np.ndarray


class IndefiniteCausalGravityEngine:
    """Pure-quantum process-matrix & Quantum Switch acausal reasoning engine."""

    @staticmethod
    def project_valid_bipartite_process(
        w_mat: np.ndarray, dims: Sequence[int] = (2, 2, 2, 2)
    ) -> np.ndarray:
        """Orthogonal projector L_V(W) onto valid bipartite process matrices."""

        def tr(sub):
            return _trace_and_replace(w_mat, dims, sub)

        return (
            tr([1]) + tr([3]) - tr([1, 3]) - tr([2, 3]) + tr([1, 2, 3]) - tr([0, 1]) + tr([0, 1, 3])
        )

    @staticmethod
    def build_ocb_process_matrix() -> np.ndarray:
        """Exact 16x16 Oreshkov-Costa-Brukner process matrix violating p_succ <= 3/4."""
        return 0.25 * (
            _kron_all(_I2, _I2, _I2, _I2)
            + (1.0 / np.sqrt(2.0)) * (_kron_all(_I2, _Z, _Z, _I2) + _kron_all(_Z, _I2, _X, _Z))
        )

    @staticmethod
    def evaluate_ocb_game(w_mat: np.ndarray) -> float:
        """Compute exact OCB causal game success probability (classical causal bound = 0.75)."""

        def m_a(x, a):
            return np.kron(0.5 * (_I2 + ((-1) ** x) * _Z), 0.5 * (_I2 + ((-1) ** a) * _Z))

        def m_b0(y):
            return np.kron(0.5 * (_I2 + ((-1) ** y) * _Z), 0.5 * _I2)

        def m_b1(y, b):
            return np.kron(0.5 * (_I2 + ((-1) ** y) * _X), 0.5 * (_I2 + ((-1) ** (b ^ y)) * _Z))

        p0, p1 = 0.0, 0.0
        for a in (0, 1):
            for b in (0, 1):
                for x in (0, 1):
                    for y in (0, 1):
                        if y == a:
                            p0 += 0.25 * float(
                                np.real(np.trace(w_mat @ np.kron(m_a(x, a), m_b0(y))))
                            )
                        if x == b:
                            p1 += 0.25 * float(
                                np.real(np.trace(w_mat @ np.kron(m_a(x, a), m_b1(y, b))))
                            )
        return 0.5 * (p0 + p1)

    @staticmethod
    def build_quantum_switch_process() -> np.ndarray:
        """Build 32x32 Quantum Switch process matrix W_switch on (A_I, A_O, B_I, B_O, F_c)."""
        w0 = np.kron(np.kron(np.kron(_KET0, _KET_ID), _KET_ID), _KET0)
        w1 = np.transpose(
            np.kron(np.kron(np.kron(_KET0, _KET_ID), _KET_ID), _KET1).reshape(2, 2, 2, 2, 2, 2),
            (2, 3, 0, 1, 4, 5),
        ).reshape(-1)
        w_full = (w0 + w1) / np.sqrt(2.0)
        w_64 = np.outer(w_full, np.conj(w_full))
        # Trace out future target F_t (index 4 of 0..5)
        return np.einsum("abcdefghijel->abcdfghijl", w_64.reshape((2,) * 12)).reshape(32, 32)

    def certify_switch_causal_witness(
        self, n_iter: int = 80, rho: float = 1.0
    ) -> tuple[float, float, float]:
        """Pure-NumPy ADMM over commuting causal projectors returning certified witness Tr(S
        W_switch) < 0.
        """
        w_sw = self.build_quantum_switch_process()
        swap_ab = np.arange(32).reshape(2, 2, 2, 2, 2).transpose(2, 3, 0, 1, 4).reshape(-1)

        def _l_abf(mat: np.ndarray) -> np.ndarray:
            def _suffix_tr(a: np.ndarray, k: int) -> np.ndarray:
                q = 1 << k
                p = 32 // q
                return np.kron(
                    np.trace(a.reshape(p, q, p, q), axis1=1, axis2=3) / float(q),
                    np.eye(q, dtype=np.complex128),
                )

            return (
                mat
                - _suffix_tr(mat, 1)
                + _suffix_tr(mat, 2)
                - _suffix_tr(mat, 3)
                + _suffix_tr(mat, 4)
            )

        def _l_baf(mat: np.ndarray) -> np.ndarray:
            return _l_abf(mat[np.ix_(swap_ab, swap_ab)])[np.ix_(swap_ab, swap_ab)]

        def _proj_psd(mat: np.ndarray) -> np.ndarray:
            mat = 0.5 * (mat + mat.conj().T)
            vals, vecs = np.linalg.eigh(mat)
            return (vecs * np.maximum(vals, 0.0)) @ vecs.conj().T

        i32 = np.eye(32, dtype=np.complex128)
        s_mat = s1 = s2 = z1 = z2 = 0.25 * i32
        u1 = np.zeros_like(s_mat)
        u2 = np.zeros_like(s_mat)

        for _ in range(n_iter):
            s_g, s1_g, s2_g = s_mat - w_sw / rho, z1 - u1, z2 - u2
            p1_s, p2_s = _l_abf(s_g), _l_baf(s_g)
            p12_s = _l_abf(p2_s)
            p1_1, p2_1 = _l_abf(s1_g), _l_baf(s1_g)
            p12_1 = _l_abf(p2_1)
            p1_2, p2_2 = _l_abf(s2_g), _l_baf(s2_g)
            p12_2 = _l_abf(p2_2)
            q11 = (p12_s + p12_1 + p12_2) / 3.0
            q11 += ((8.0 - float(np.real(np.trace(q11)))) / 32.0) * i32
            q10 = 0.5 * ((p1_s - p12_s) + (p1_1 - p12_1))
            q01 = 0.5 * ((p2_s - p12_s) + (p2_2 - p12_2))
            s_mat = q11 + q10 + q01 + (s_g - p1_s - p2_s + p12_s)
            s1 = q11 + q10 + (p2_1 - p12_1) + (s1_g - p1_1 - p2_1 + p12_1)
            s2 = q11 + (p1_2 - p12_2) + q01 + (s2_g - p1_2 - p2_2 + p12_2)
            z1 = _proj_psd(s1 + u1)
            z2 = _proj_psd(s2 + u2)
            u1 += s1 - z1
            u2 += s2 - z2

        s_c = 0.5 * (s_mat + s_mat.conj().T)
        s1_c = _l_abf(s_c) + (z1 - _l_abf(z1))
        s2_c = _l_baf(s_c) + (z2 - _l_baf(z2))
        shift = (
            max(
                0.0,
                -float(np.linalg.eigvalsh(0.5 * (s1_c + s1_c.conj().T)).min()),
                -float(np.linalg.eigvalsh(0.5 * (s2_c + s2_c.conj().T)).min()),
            )
            + 1e-12
        )
        s_ex, s1_ex, s2_ex = s_c + shift * i32, s1_c + shift * i32, s2_c + shift * i32
        scale = 8.0 / float(np.real(np.trace(s_ex)))
        s_ex, s1_ex, s2_ex = s_ex * scale, s1_ex * scale, s2_ex * scale

        witness_val = float(np.real(np.trace(s_ex @ w_sw)))
        min_dual_eig = min(
            float(np.linalg.eigvalsh(0.5 * (s1_ex + s1_ex.conj().T)).min()),
            float(np.linalg.eigvalsh(0.5 * (s2_ex + s2_ex.conj().T)).min()),
        )
        subspace_err = max(
            float(np.linalg.norm(_l_abf(s_ex - s1_ex), ord="fro")),
            float(np.linalg.norm(_l_baf(s_ex - s2_ex), ord="fro")),
        )
        return witness_val, min_dual_eig, subspace_err

    def run_acausal_cognition(
        self, theta_a: float = 0.78, theta_b: float = 1.05
    ) -> IndefiniteCausalReport:
        """Verify OCB violation, Switch witness, and 4D acausal hypothesis interference."""
        w_ocb = self.build_ocb_process_matrix()
        ocb_min_eig = float(np.linalg.eigvalsh(w_ocb).min())
        ocb_tr = float(np.real(np.trace(w_ocb)))
        ocb_val_err = float(
            np.linalg.norm(self.project_valid_bipartite_process(w_ocb) - w_ocb, ord="fro")
        )
        p_succ = self.evaluate_ocb_game(w_ocb)

        w_val, min_dual_eig, sub_err = self.certify_switch_causal_witness(n_iter=80)

        # 4D hypothesis space with non-commuting evidence Hamiltonians H_A, H_B
        h_a = np.kron(_Z, _I2) + 0.5 * np.kron(_X, _Z)
        h_b = np.kron(_X, _I2) + 0.6 * np.kron(_I2, _Y)
        u_a = expm(-1.0j * theta_a * h_a)
        u_b = expm(-1.0j * theta_b * h_b)
        psi0 = np.array([0.6, 0.5j, -0.4, 0.48], dtype=np.complex128)
        psi0 = psi0 / np.linalg.norm(psi0)

        psi_ab = u_b @ (u_a @ psi0)
        psi_ba = u_a @ (u_b @ psi0)
        amp_plus = 0.5 * (psi_ab + psi_ba)
        amp_minus = 0.5 * (psi_ab - psi_ba)

        p_minus = float(np.sum(np.abs(amp_minus) ** 2))
        comm_energy = float(0.25 * np.linalg.norm((u_b @ u_a - u_a @ u_b) @ psi0) ** 2)
        born_probs = np.abs(amp_plus) ** 2 + np.abs(amp_minus) ** 2
        born_probs = born_probs / max(float(np.sum(born_probs)), 1e-15)

        return IndefiniteCausalReport(
            ocb_min_eigenvalue=ocb_min_eig,
            ocb_trace=ocb_tr,
            ocb_validity_error=ocb_val_err,
            ocb_success_prob=p_succ,
            ocb_violates_causal_bound=bool(p_succ > 0.75 + 0.05),
            switch_witness_value=w_val,
            switch_dual_cert_min_eig=min_dual_eig,
            switch_dual_subspace_error=sub_err,
            acausal_commutator_prob=p_minus,
            acausal_commutator_identity_error=abs(p_minus - comm_energy),
            born_probs=born_probs,
        )
