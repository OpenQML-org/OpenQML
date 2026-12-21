"""Locally Purified Density Operator (LPDO) Tensor-Network Open-System Engine (2025-2026 SOTA).

Scales dissipative open-quantum-system sequence modeling to 16-64+ qubits in O(n d kappa chi^2)
memory instead of O(4^n) dense density matrices, while guaranteeing rho = X X^dag >= 0
by construction.

Grounded in:
- Sakai et al. (Dec 2026), "Low-entanglement tensor-network reservoir computing with memory
  provided by width", arXiv:2612.06309 (64-qubit LPDO with smooth singular-value tapering
  preserving echo-state stability).
- Sakai & Yamashiro (Apr 2026), "Quantum hardware noise learning via differentiable Kraus
  representation on tensor networks", arXiv:2604.20804.
"""

from __future__ import annotations

import numpy as np


class LPDOState:
    """Pure-NumPy Locally Purified Density Operator: list of rank-4 tensors [chi_l, 2, kappa,
    chi_r].
    """

    def __init__(
        self,
        num_qubits: int,
        chi_max: int = 8,
        kappa_max: int = 8,
    ) -> None:
        self.num_qubits = num_qubits
        self.chi_max = chi_max
        self.kappa_max = kappa_max
        self.tensors: list[np.ndarray] = []
        for _ in range(num_qubits):
            a = np.zeros((1, 2, 1, 1), dtype=np.complex128)
            a[0, 0, 0, 0] = 1.0
            self.tensors.append(a)

    def apply_gate_1q(self, site: int, u_1q: np.ndarray) -> None:
        """Apply a 2x2 single-qubit unitary gate to ``site``."""
        a = self.tensors[site]
        self.tensors[site] = np.einsum("po,loar->lpar", u_1q, a)

    def apply_kraus_1q(self, site: int, kraus_ops: list[np.ndarray] | np.ndarray) -> None:
        """Apply single-qubit CPTP Kraus channel {K_k} and SVD-compress purification dim kappa."""
        k_arr = np.asarray(kraus_ops, dtype=np.complex128)
        a = self.tensors[site]  # [cl, d, k_old, cr]
        a_new = np.einsum("kpo,loar->lpakr", k_arr, a)
        cl, d, k_old, nk, cr = a_new.shape
        k_tot = k_old * nk
        mat = a_new.transpose(0, 1, 4, 2, 3).reshape(cl * d * cr, k_tot)
        if k_tot > self.kappa_max:
            u_svd, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
            k_keep = min(self.kappa_max, s_vals.size)
            a_trunc = (u_svd[:, :k_keep] * s_vals[:k_keep]).reshape(cl, d, cr, k_keep)
            self.tensors[site] = a_trunc.transpose(0, 1, 3, 2)
            tr = self.trace()
            if tr > 0.0 and np.isfinite(tr):
                self.tensors[site] = self.tensors[site] / np.sqrt(tr)
        else:
            self.tensors[site] = mat.reshape(cl, d, cr, k_tot).transpose(0, 1, 3, 2)

    def apply_gate_2q(
        self,
        site: int,
        u_2q: np.ndarray,
        *,
        taper_p: float = 0.0,
    ) -> None:
        """Apply a 4x4 nearest-neighbor unitary on (site, site+1) with optional smooth tapering."""
        a = self.tensors[site]
        b = self.tensors[site + 1]
        cl, _, ka, _ = a.shape
        _, _, kb, cr = b.shape
        u4 = np.asarray(u_2q, dtype=np.complex128).reshape(2, 2, 2, 2)
        theta = np.einsum("pqij,liam,mjbr->lpaqbr", u4, a, b)
        mat = theta.reshape(cl * 2 * ka, 2 * kb * cr)
        u_svd, s_vals, vh = np.linalg.svd(mat, full_matrices=False)
        chi = min(self.chi_max, s_vals.size)
        s_keep = s_vals[:chi].copy()
        if taper_p > 0.0 and chi > 1:
            # Smooth singular-value taper (Sakai et al., arXiv:2612.06309) for echo-state stability
            idx = np.arange(chi, dtype=np.float64)
            s_keep *= 1.0 - (idx / chi) ** taper_p
        sq_s = np.sqrt(np.maximum(s_keep, 1e-14))
        self.tensors[site] = (u_svd[:, :chi] * sq_s).reshape(cl, 2, ka, chi)
        self.tensors[site + 1] = (sq_s[:, None] * vh[:chi, :]).reshape(chi, 2, kb, cr)
        if s_vals.size > chi or (taper_p > 0.0 and chi > 1):
            tr = self.trace()
            if tr > 0.0 and np.isfinite(tr):
                self.tensors[site] = self.tensors[site] / np.sqrt(tr)

    def trace(self) -> float:
        """Compute exact Tr(rho) in O(n d kappa chi^3)."""
        env = np.ones((1, 1), dtype=np.complex128)
        for a in self.tensors:
            env = np.einsum("ab,apkr,bpks->rs", env, a, a.conj())
        return float(np.real(env.squeeze()))

    def born_probability(self, bitstring: list[int] | tuple[int, ...]) -> float:
        """Compute exact Born-rule probability Tr[rho |x><x|] in O(n kappa chi^3)."""
        env = np.ones((1, 1), dtype=np.complex128)
        for i, bit in enumerate(bitstring):
            ai = self.tensors[i][:, int(bit), :, :]  # [cl, k, cr]
            env = np.einsum("ab,akr,bks->rs", env, ai, ai.conj())
        return float(np.real(env.squeeze()))

    def local_z_expectations(self) -> np.ndarray:
        """Compute all n single-qubit <Z_i> expectations in O(n kappa chi^3)."""
        n = self.num_qubits
        # Precompute right environments
        right_envs: list[np.ndarray] = [np.ones((1, 1), dtype=np.complex128)] * (n + 1)
        for i in range(n - 1, -1, -1):
            a = self.tensors[i]
            right_envs[i] = np.einsum("apkr,bpks,rs->ab", a, a.conj(), right_envs[i + 1])

        z_exp = np.empty(n, dtype=np.float64)
        left_env = np.ones((1, 1), dtype=np.complex128)
        z_diag = np.array([1.0, -1.0], dtype=np.float64)
        for i in range(n):
            a = self.tensors[i]
            # Weighted contraction with Z eigenvalues (+1 for |0>, -1 for |1>)
            val = np.einsum(
                "ab,p,apkr,bpks,rs->",
                left_env,
                z_diag,
                a,
                a.conj(),
                right_envs[i + 1],
            )
            z_exp[i] = float(np.real(val))
            left_env = np.einsum("ab,apkr,bpks->rs", left_env, a, a.conj())
        return z_exp

    def memory_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)
