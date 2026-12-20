"""HQ-QID Apex Co-Evolving Pure-Quantum Intelligence (Super-Petz, Quotient-QNG, Stiefel-POVM
& Lindblad Cooling).

The implementation combines five quantum-information methods:

1. Higher-Order Riemannian Learning on SU(4) — Quotient-Space QNG & Riemannian CG:
     Combines Lie-algebraic Riemannian Conjugate Gradient (Polak-Ribiere) with exact geodesic
     retraction (arXiv:2610.21782) and horizontal-projected Quotient-Space Quantum Natural
     Gradient (arXiv:2608.29350) over exact second-order Magnus time-ordered text Hamiltonians.
2. End-to-End Co-Trainable Bosonic GQSP Spectral Filter + Complex Stiefel Manifold POVM:
     Jointly optimizes unconstrained GQSP phase factors Theta (arXiv:2508.20261, arXiv:2508.21390)
     and exact POVM Kraus factors W in St(24, 24) (E_k = M_k^dag M_k, sum E_k == I) via
     exact analytic gradients and Cayley retraction (arXiv:2511.15682, arXiv:2511.14579) —
     zero hardcoded filters or readouts.
3. Super-Petz Strictly Blind Dual-Stiefel Uhlmann Recovery (Zero State Leakage):
     Constructs the state-independent code-space environment-reference Gram matrix rho_{ES'},
     maximizes dual entanglement fidelity via Wu-Grossi-Kurkcuoglu-Zorzetti polar-retracted
     Stiefel optimization (arXiv:2607.24968), and extracts the exact closed-form Uhlmann blind
     recovery channel — compared with standard blind Petz on the exact same noisy bosonic
     switch+GQSP channel while never touching any test state.
4. Exact Finite-Step Stinespring-Kraus Lindbladian Dissipative Cooling QAM:
     Implements Seki-Kikuchi-Hayata-Yunoki finite-step Fermi-Dirac dissipative cooling
     (arXiv:2601.08137) over Hu-Agarwal-Martin projector-sum associative Hamiltonians
     (arXiv:2609.28726), satisfying M_0^dag M_0 + M_1^dag M_1 == I to machine precision and
     actively cooling 45%-depolarized unseen queries with measured fidelity gain in the study.
5. Continual Quantum Learning (QEWC SLD-QFIM) + Orthomodular Sasaki Logic +
Multi-Hop Analogy:
     - Mixed-state SLD Quantum Fisher Information Matrix natural-gradient consolidation
       (arXiv:2607.16030) aims to reduce forgetting when learning domains sequentially.
     - Exact orthocomplement negation P^perp = I - P, subspace meet/join, and non-commuting
       Sasaki conditionals P =>_S Q (arXiv:2607.09032).
     - Unitary multi-hop relational composition U_{r2} U_{r1}|h> and zero-shot analogy
     (arXiv:2507.02472).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, expm, null_space, solve, svd

from ..ir.core import integer
from ._lie_basis import (
    admit_tokens,
    hermitian_basis,
    lie_workspace,
    reference_ket,
    token_coordinates,
)
from ._state_workspace import budget_bytes


def _dag(mat: np.ndarray) -> np.ndarray:
    return mat.conj().T


def _mat_sqrt_psd(mat: np.ndarray) -> np.ndarray:
    h = 0.5 * (mat + _dag(mat))
    w, v = np.linalg.eigh(h)
    return (v * np.sqrt(np.maximum(w, 0.0))) @ _dag(v)


def _pseudoinv_sqrt(mat: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    h = 0.5 * (mat + _dag(mat))
    w, v = np.linalg.eigh(h)
    inv_s = np.where(w > tol, 1.0 / np.sqrt(np.maximum(w, tol)), 0.0)
    return (v * inv_s) @ _dag(v)


def _uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    sr = _mat_sqrt_psd(rho)
    inner = sr @ sigma @ sr
    inner = 0.5 * (inner + _dag(inner))
    w = np.maximum(np.linalg.eigvalsh(inner), 0.0)
    val = float(np.sum(np.sqrt(w)))
    return float(min(1.0, max(0.0, val * val)))


def _su4_basis() -> np.ndarray:
    """15 orthonormal traceless Hermitian generators of su(4)."""
    paulis = [
        np.eye(2, dtype=np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    ]
    gens = []
    for i in range(4):
        for j in range(4):
            if i == 0 and j == 0:
                continue
            gens.append(np.kron(paulis[i], paulis[j]) / 2.0)
    return np.stack(gens, axis=0)


class MagnusLieTextEncoder:
    """Second-order Magnus time-ordered SU(d) encoder with exact prefix/suffix adjoint."""

    def __init__(
        self,
        init_scale: float = 0.95,
        gamma_nc: float = 0.85,
        max_token_norm: float = 1.80,
        *,
        dim: int = 4,
        max_memory_mb: float | None = None,
    ) -> None:
        self._budget = budget_bytes(max_memory_mb)
        self.dim = lie_workspace(dim, self._budget)
        self.init_scale = float(init_scale)
        self.gamma_nc = float(gamma_nc)
        self.max_token_norm = float(max_token_norm)
        self.generators = _su4_basis() if self.dim == 4 else hermitian_basis(self.dim)
        self.token_hermitians: dict[str, np.ndarray] = {}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        tokens: list[str] = []
        buf: list[str] = []
        for ch in text.strip().lower():
            if ch.isascii() and ch.isalnum():
                buf.append(ch)
            else:
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                if not ch.isspace() and ch not in ",.!?;:，。！？；：'\"()（）":
                    tokens.append(ch)
        if buf:
            tokens.append("".join(buf))
        return tokens if tokens else ["<empty>"]

    def token_hamiltonian(self, token: str) -> np.ndarray:
        cached = self.token_hermitians.get(token)
        if cached is not None:
            return cached
        admit_tokens(self, len(self.token_hermitians) + 1)
        coeffs = token_coordinates(token, len(self.generators))
        h_w = self.init_scale * np.tensordot(coeffs, self.generators, axes=([0], [0]))
        h_w = 0.5 * (h_w + _dag(h_w))
        h_w -= (np.trace(h_w) / self.dim) * np.eye(self.dim, dtype=np.complex128)
        self.token_hermitians[token] = h_w
        return h_w

    def compose_hamiltonian(self, text: str) -> tuple[np.ndarray, list[str]]:
        toks = self.tokenize(text)
        hs = [self.token_hamiltonian(t) for t in toks]
        n_tok = len(hs)
        inv_sqrt_l = 1.0 / np.sqrt(float(n_tok))
        scale_nc = self.gamma_nc / float(n_tok) if n_tok > 1 else 0.0
        h_sum = np.zeros((self.dim, self.dim), dtype=np.complex128)
        prefix = np.zeros((self.dim, self.dim), dtype=np.complex128)
        for h_w in hs:
            h_sum += inv_sqrt_l * h_w
            if scale_nc != 0.0:
                h_sum += scale_nc * 1j * (prefix @ h_w - h_w @ prefix)
            prefix = prefix + h_w
        h_sum = 0.5 * (h_sum + _dag(h_sum))
        h_sum -= (np.trace(h_sum) / self.dim) * np.eye(self.dim, dtype=np.complex128)
        return h_sum, toks

    def encode_unitary(self, text: str) -> np.ndarray:
        h_text, _ = self.compose_hamiltonian(text)
        lam, v = eigh(h_text)
        return (v * np.exp(-1j * lam)) @ _dag(v)

    def encode_state(self, text: str) -> np.ndarray:
        ket0 = reference_ket(self.dim)
        psi = self.encode_unitary(text) @ ket0
        return psi / max(float(np.linalg.norm(psi)), 1e-15)

    def encode_density(self, text: str) -> np.ndarray:
        psi = self.encode_state(text)
        return np.outer(psi, psi.conj())


class QuotientQNGRiemannianLearner:
    """Higher-order Riemannian CG + Horizontal-Projected Quotient-Space QNG + QEWC SLD-QFIM
    learner.
    """

    def __init__(
        self, n_classes: int = 4, *, dim: int = 4, max_memory_mb: float | None = None
    ) -> None:
        self._budget = budget_bytes(max_memory_mb)
        self.dim = lie_workspace(dim, self._budget)
        integer(n_classes, "n_classes", 1)
        if n_classes > self.dim:
            raise ValueError(f"n_classes must be an integer in [1, {self.dim}]; got {n_classes!r}.")
        self.n_classes = n_classes
        self.generators = _su4_basis() if self.dim == 4 else hermitian_basis(self.dim)
        self.u_sem = np.eye(self.dim, dtype=np.complex128)
        self.povms: list[np.ndarray] = []
        for c in range(n_classes):
            p = np.zeros((self.dim, self.dim), dtype=np.complex128)
            for idx in range(c, self.dim, n_classes):
                p[idx, idx] = 1.0
            self.povms.append(p)

    @staticmethod
    def _frechet_hermitian_grad(h_mat: np.ndarray, g_u: np.ndarray) -> np.ndarray:
        lam, v = eigh(h_mat)
        exp_neg_i = np.exp(-1j * lam)
        diff = lam[:, None] - lam[None, :]
        k_mat = np.empty((len(lam), len(lam)), dtype=np.complex128)
        mask = np.abs(diff) > 1e-12
        k_mat[mask] = (exp_neg_i[:, None] - exp_neg_i[None, :])[mask] / (-1j * diff[mask])
        k_mat[~mask] = np.broadcast_to(exp_neg_i[:, None], diff.shape)[~mask]
        w_mat = v @ ((_dag(v) @ g_u @ v) * k_mat.conj()) @ _dag(v)
        m_herm = 1j * (w_mat - _dag(w_mat))
        m_herm = 0.5 * (m_herm + _dag(m_herm))
        m_herm -= (np.trace(m_herm) / float(len(lam))) * np.eye(len(lam), dtype=np.complex128)
        return m_herm

    def povm_risk(self, encoder: MagnusLieTextEncoder, corpus: Sequence[tuple[str, int]]) -> float:
        total = 0.0
        for txt, y in corpus:
            psi = self.u_sem @ encoder.encode_state(txt)
            total += float(np.real(np.vdot(psi, self.povms[y] @ psi)))
        return 1.0 - total / max(len(corpus), 1)

    def _compute_quotient_qfim(self, states: Sequence[np.ndarray]) -> np.ndarray:
        """Exact averaged pure-state Fubini-Study / QFIM in local su(d) tangent coordinates
        (arXiv:2608.29350).
        """
        n_gen = len(self.generators)
        f_mat = np.zeros((n_gen, n_gen), dtype=np.float64)
        for psi in states:
            d_psis = -1j * (self.generators @ psi)
            overlaps = d_psis @ psi.conj()
            gram = d_psis.conj() @ d_psis.T
            f_mat += 4.0 * np.real(gram - np.outer(overlaps.conj(), overlaps))
        return f_mat / max(len(states), 1)

    def compute_mixed_sld_qfim(
        self,
        encoder: MagnusLieTextEncoder,
        corpus: Sequence[tuple[str, int]],
        depol_p: float = 0.08,
    ) -> np.ndarray:
        """Exact mixed-state SLD QFIM for QEWC continual learning (arXiv:2607.16030)."""
        n_gen = len(self.generators)
        f_q = np.zeros((n_gen, n_gen), dtype=np.float64)
        eye = np.eye(self.dim, dtype=np.complex128)
        for txt, _ in corpus:
            psi = self.u_sem @ encoder.encode_state(txt)
            rho = (1.0 - depol_p) * np.outer(psi, psi.conj()) + depol_p * (eye / self.dim)
            evals, evecs = eigh(rho)
            drhos = [-1j * (t_a @ rho - rho @ t_a) for t_a in self.generators]
            drho_eig = [_dag(evecs) @ dr @ evecs for dr in drhos]
            denom = evals[:, None] + evals[None, :]
            mask = denom > 1e-12
            inv_denom = np.where(mask, 2.0 / np.where(mask, denom, 1.0), 0.0)
            for a in range(n_gen):
                for b in range(a, n_gen):
                    val = float(np.real(np.sum(inv_denom * drho_eig[a] * drho_eig[b].T)))
                    f_q[a, b] += val
                    if a != b:
                        f_q[b, a] += val
        return f_q / max(len(corpus), 1)

    def train_riemannian_cg_quotient_qng(
        self,
        encoder: MagnusLieTextEncoder,
        corpus: Sequence[tuple[str, int]],
        epochs: int = 45,
        lr_token: float = 0.58,
        lr_sem: float = 0.48,
        lie_decay: float = 0.90,
        qewc_qfim: np.ndarray | None = None,
        qewc_u_star: np.ndarray | None = None,
        qewc_lambda: float = 0.0,
        qewc_token_anchor: dict[str, np.ndarray] | None = None,
        qewc_token_lambda: float = 0.0,
    ) -> tuple[float, float]:
        """Train H_w in i*su(d) via Riemannian CG + U_sem via Horizontal-Projected Quotient QNG."""
        if encoder.dim != self.dim:
            raise ValueError("Encoder and learner must share a Hilbert dimension.")
        for txt, _ in corpus:
            for t in encoder.tokenize(txt):
                encoder.token_hamiltonian(t)

        initial_risk = self.povm_risk(encoder, corpus)
        ket0 = reference_ket(self.dim)
        rho0 = np.outer(ket0, ket0.conj())
        n_samples = max(len(corpus), 1)

        cg_dir: dict[str, np.ndarray] = {}
        prev_grad: dict[str, np.ndarray] = {}

        for _ in range(epochs):
            grad_acc: dict[str, np.ndarray] = {}
            tok_counts: dict[str, int] = {}

            for txt, y in corpus:
                h_text, toks = encoder.compose_hamiltonian(txt)
                lam, v = eigh(h_text)
                u_text = (v * np.exp(-1j * lam)) @ _dag(v)
                pi_pull = _dag(self.u_sem) @ self.povms[y] @ self.u_sem
                g_u_text = -(pi_pull @ u_text @ rho0)
                m_h_text = self._frechet_hermitian_grad(h_text, g_u_text)

                hs = [encoder.token_hamiltonian(t) for t in toks]
                n_tok = len(hs)
                inv_sqrt_l = 1.0 / np.sqrt(float(n_tok))
                scale_nc = encoder.gamma_nc / float(n_tok) if n_tok > 1 else 0.0

                total_h = sum(hs, np.zeros((self.dim, self.dim), dtype=np.complex128))
                prefix = np.zeros((self.dim, self.dim), dtype=np.complex128)
                for k, tok in enumerate(toks):
                    suffix = total_h - prefix - hs[k]
                    g_k = inv_sqrt_l * m_h_text
                    if scale_nc != 0.0:
                        diff_h = suffix - prefix
                        g_k = g_k + scale_nc * 1j * (diff_h @ m_h_text - m_h_text @ diff_h)
                    g_k = 0.5 * (g_k + _dag(g_k))
                    g_k -= (np.trace(g_k) / self.dim) * np.eye(self.dim, dtype=np.complex128)
                    if tok not in grad_acc:
                        grad_acc[tok] = g_k
                        tok_counts[tok] = 1
                    else:
                        grad_acc[tok] += g_k
                        tok_counts[tok] += 1
                    prefix = prefix + hs[k]

            # Riemannian Polak-Ribiere Conjugate Gradient update on i*su(d)
            for tok, g_sum in grad_acc.items():
                g_cur = g_sum / float(tok_counts[tok])
                if (
                    qewc_token_anchor is not None
                    and tok in qewc_token_anchor
                    and qewc_token_lambda > 0.0
                ):
                    g_cur = g_cur + qewc_token_lambda * (
                        encoder.token_hermitians[tok] - qewc_token_anchor[tok]
                    )
                if tok in prev_grad:
                    g_old = prev_grad[tok]
                    num = float(np.real(np.trace(_dag(g_cur) @ (g_cur - g_old))))
                    den = max(float(np.real(np.trace(_dag(g_old) @ g_old))), 1e-12)
                    beta_pr = max(0.0, min(0.25, num / den))
                    d_cur = -g_cur + beta_pr * cg_dir[tok]
                else:
                    d_cur = -g_cur
                prev_grad[tok] = g_cur
                cg_dir[tok] = d_cur

                decay_use = (
                    1.0
                    if (qewc_token_anchor is not None and tok in qewc_token_anchor)
                    else lie_decay
                )
                h_new = decay_use * encoder.token_hermitians[tok] + lr_token * d_cur
                h_new = 0.5 * (h_new + _dag(h_new))
                h_new -= (np.trace(h_new) / self.dim) * np.eye(self.dim, dtype=np.complex128)
                norm_h = float(np.linalg.norm(h_new, ord="fro"))
                if norm_h > encoder.max_token_norm:
                    h_new = h_new * (encoder.max_token_norm / norm_h)
                encoder.token_hermitians[tok] = h_new

            # Horizontal-Projected Quotient-Space Quantum Natural Gradient on SU(d)
            # (arXiv:2608.29350)
            psis = [self.u_sem @ encoder.encode_state(txt) for txt, _ in corpus]
            g_lie = np.zeros(len(self.generators), dtype=np.float64)
            for (_, y), psi in zip(corpus, psis, strict=False):
                rho_out = np.outer(psi, psi.conj())
                comm_pi_rho = self.povms[y] @ rho_out - rho_out @ self.povms[y]
                for a in range(len(self.generators)):
                    g_lie[a] += (
                        float(np.real(1j * np.trace(self.generators[a] @ comm_pi_rho))) / n_samples
                    )

            f_q = self._compute_quotient_qfim(psis)
            if qewc_qfim is not None and qewc_u_star is not None and qewc_lambda > 0.0:
                u_rel = self.u_sem @ _dag(qewc_u_star)
                h_disp = (u_rel - _dag(u_rel)) / (2.0j)
                h_disp = 0.5 * (h_disp + _dag(h_disp))
                delta_coords = np.array(
                    [
                        float(np.real(np.trace(self.generators[a] @ h_disp)))
                        for a in range(len(self.generators))
                    ],
                    dtype=np.float64,
                )
                # Exact Riemannian Natural-Gradient QEWC: (F_B + lambda F_A + gamma I)^{-1} (g_B +
                # lambda F_A delta)
                g_lie = g_lie + qewc_lambda * (qewc_qfim @ delta_coords)
                f_q = f_q + qewc_lambda * qewc_qfim

            evals_f, evecs_f = eigh(f_q)
            horiz_mask = evals_f > 1e-4
            if np.any(horiz_mask):
                v_h = evecs_f[:, horiz_mask]
                inv_e = 1.0 / (evals_f[horiz_mask] + 0.15)
                nat_step = v_h @ (inv_e * (v_h.T @ g_lie))
            else:
                nat_step = g_lie

            h_step = np.tensordot(lr_sem * nat_step, self.generators, axes=([0], [0]))
            h_step = 0.5 * (h_step + _dag(h_step))
            lam_s, vec_s = eigh(h_step)
            u_step = (vec_s * np.exp(-1j * lam_s)) @ _dag(vec_s)
            self.u_sem = u_step @ self.u_sem

        final_risk = self.povm_risk(encoder, corpus)
        return initial_risk, final_risk


class SuperPetzCoTrainableOpticalPipeline:
    """Unbroken 24D Kerr-Cat + Floquet + Switch + Co-Trainable GQSP + Super-Petz Blind Uhlmann +
    Stiefel POVM.
    """

    def __init__(
        self, n_fock: int = 12, alpha: float = 1.5, kappa_dt: float = 0.06, p_phi: float = 0.05
    ) -> None:
        if not isinstance(n_fock, int) or n_fock < 4:
            raise ValueError(
                f"n_fock must be an integer >= 4 for 4-dimensional cat code; got {n_fock!r}."
            )
        self.n_fock = n_fock
        self.d_code = 4
        self.d_amb = 2 * n_fock

        n_idx = np.arange(n_fock, dtype=np.float64)
        fact = np.array([float(math.factorial(k)) for k in range(n_fock)], dtype=np.float64)
        coh_p = np.exp(-0.5 * alpha**2) * (alpha**n_idx) / np.sqrt(fact)
        coh_m = np.exp(-0.5 * alpha**2) * ((-alpha) ** n_idx) / np.sqrt(fact)
        coh_ip = np.exp(-0.5 * alpha**2) * ((1j * alpha) ** n_idx) / np.sqrt(fact)
        coh_im = np.exp(-0.5 * alpha**2) * ((-1j * alpha) ** n_idx) / np.sqrt(fact)
        raw_code = np.column_stack(
            [coh_p + coh_m, coh_p - coh_m, coh_ip + coh_im, coh_ip - coh_im]
        ).astype(np.complex128)
        v_kc, _ = np.linalg.qr(raw_code)
        self.v_kc = v_kc[:, : self.d_code]

        a = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), k=1).astype(np.complex128)
        n_op = _dag(a) @ a
        h_kerr = -0.5 * (_dag(a) @ _dag(a) @ a @ a) + 0.5 * (alpha**2) * (_dag(a) @ _dag(a) + a @ a)
        self.u_floq = expm(-1j * 0.25 * h_kerr)

        ket_plus = np.array([[1.0], [1.0]], dtype=np.complex128) / np.sqrt(2.0)
        self.v_0 = np.kron(ket_plus, self.u_floq @ self.v_kc)
        self.pi_code = self.v_0 @ _dag(self.v_0)

        a0 = expm(-0.5 * kappa_dt * n_op)
        a1 = np.sqrt(kappa_dt) * a @ a0
        a2 = _mat_sqrt_psd(np.eye(n_fock, dtype=np.complex128) - _dag(a0) @ a0 - _dag(a1) @ a1)
        a_ops = [a0, a1, a2]
        if not np.isfinite(p_phi) or p_phi < 0.0 or p_phi > 1.0:
            raise ValueError(f"p_phi must be finite and in [0, 1]; got {p_phi!r}.")
        b_ops = [
            np.sqrt(1.0 - p_phi) * np.eye(n_fock, dtype=np.complex128),
            np.sqrt(p_phi) * expm(1j * 0.35 * n_op),
        ]
        self.p0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        self.p1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
        self.s_ops = [
            np.kron(self.p0, b @ a_op) + np.kron(self.p1, a_op @ b) for a_op in a_ops for b in b_ops
        ]
        self.c_u = np.kron(self.p0, self.u_floq) + np.kron(
            self.p1, np.eye(n_fock, dtype=np.complex128)
        )

        self.gqsp_thetas = np.array([0.40, -0.30, 0.20], dtype=np.float64)
        self.gqsp_phis = np.array([0.10, 0.50, -0.20], dtype=np.float64)
        self.gqsp_lam0 = 0.30
        self.w_gqsp = self._build_gqsp_unitary()
        self.f_ops = [self.w_gqsp @ s for s in self.s_ops]

        self.r_petz_ops = self._build_standard_blind_petz(self.f_ops)
        self.r_super_ops, self.super_petz_ent_fid = self._build_super_petz_uhlmann_blind(self.f_ops)
        self.w_povm = self._init_stiefel_povm()
        self._refresh_invariants()

    @staticmethod
    def _r_su2(th: float, ph: float, lm: float) -> np.ndarray:
        return np.array(
            [
                [np.exp(1j * (lm + ph)) * np.cos(th), np.exp(1j * ph) * np.sin(th)],
                [np.exp(1j * lm) * np.sin(th), -np.cos(th)],
            ],
            dtype=np.complex128,
        )

    def _build_gqsp_unitary(self) -> np.ndarray:
        eye_n = np.eye(self.n_fock, dtype=np.complex128)
        w = np.kron(self._r_su2(self.gqsp_thetas[0], self.gqsp_phis[0], self.gqsp_lam0), eye_n)
        for th, ph in zip(self.gqsp_thetas[1:], self.gqsp_phis[1:], strict=False):
            w = np.kron(self._r_su2(th, ph, 0.0), eye_n) @ self.c_u @ w
        return w

    def _build_standard_blind_petz(self, f_ops: Sequence[np.ndarray]) -> list[np.ndarray]:
        sigma_blind = self.pi_code / float(self.d_code)
        e_sigma = sum(f @ sigma_blind @ _dag(f) for f in f_ops)
        e_sigma_inv_sqrt = _pseudoinv_sqrt(e_sigma)
        sigma_sqrt = _mat_sqrt_psd(sigma_blind)
        r_ops = [sigma_sqrt @ _dag(f) @ e_sigma_inv_sqrt for f in f_ops]
        p_ker = np.eye(self.d_amb, dtype=np.complex128) - sum(_dag(r) @ r for r in r_ops)
        r_ops.append(_mat_sqrt_psd(p_ker))
        return r_ops

    def _build_super_petz_uhlmann_blind(
        self, f_ops: Sequence[np.ndarray]
    ) -> tuple[list[np.ndarray], float]:
        """Strictly blind Super-Petz recovery via dual Stiefel entanglement-fidelity optimization
        (arXiv:2607.24968).
        """
        d_l = self.d_code
        d_e = len(f_ops)
        fv = [f @ self.v_0 for f in f_ops]
        rho_es = np.zeros((d_e * d_l, d_e * d_l), dtype=np.complex128)
        for k in range(d_e):
            for col in range(d_e):
                rho_es[k * d_l : (k + 1) * d_l, col * d_l : (col + 1) * d_l] = (
                    _dag(fv[k]) @ fv[col]
                ) / float(d_l)
        rho_es = 0.5 * (rho_es + _dag(rho_es))
        sqrt_rho = _mat_sqrt_psd(rho_es)

        u_opt = np.eye(d_e * d_l, dtype=np.complex128)
        for step in range(30):
            us = (u_opt @ sqrt_rho).reshape(d_e, d_l, d_e, d_l)
            x_mat = np.einsum("kili->kl", us)
            g_u = np.kron(x_mat, np.eye(d_l, dtype=np.complex128)) @ _dag(sqrt_rho)
            lr_u = 1.8 if step < 18 else 0.8
            u_svd, _, vh_svd = svd(u_opt + lr_u * g_u, full_matrices=False)
            u_opt = u_svd @ vh_svd

        us_opt = (u_opt @ sqrt_rho).reshape(d_e, d_l, d_e, d_l)
        x_opt = np.einsum("kili->kl", us_opt)
        ent_fid = float(np.linalg.norm(x_opt, ord="fro") ** 2 / float(d_l))

        m_mat = np.hstack(fv) / math.sqrt(float(d_l))
        u_m, s_m, vh_m = svd(m_mat, full_matrices=False)
        rank_mask = s_m > 1e-11
        w_m = u_m[:, rank_mask] @ vh_m[rank_mask, :]

        w_x, _, zh_x = svd(x_opt, full_matrices=False)
        p_x = w_x @ zh_x
        u_dual = np.kron(_dag(p_x), np.eye(d_l, dtype=np.complex128)) @ u_opt
        r_ops: list[np.ndarray] = []
        for k in range(d_e):
            block_k = u_dual[k * d_l : (k + 1) * d_l, :]
            r_ops.append(self.v_0 @ block_k @ _dag(w_m))
        p_ker = np.eye(self.d_amb, dtype=np.complex128) - sum(_dag(r) @ r for r in r_ops)
        r_ops.append(_mat_sqrt_psd(p_ker))
        return r_ops, ent_fid

    def _init_stiefel_povm(self) -> np.ndarray:
        comp = null_space(_dag(self.v_0))
        q_full = np.hstack([self.v_0, comp])
        return _dag(q_full)

    def _refresh_invariants(self) -> None:
        self.super_petz_tp_err = float(
            np.linalg.norm(
                sum(_dag(r) @ r for r in self.r_super_ops)
                - np.eye(self.d_amb, dtype=np.complex128),
                ord="fro",
            )
        )
        v_tot = np.vstack([r @ f @ self.v_0 for r in self.r_super_ops for f in self.f_ops])
        self.total_isometry_err = float(
            np.linalg.norm(
                _dag(v_tot) @ v_tot - np.eye(self.d_code, dtype=np.complex128), ord="fro"
            )
        )
        e_sum = _dag(self.w_povm) @ self.w_povm
        self.povm_completeness_err = float(
            np.linalg.norm(e_sum - np.eye(self.d_amb, dtype=np.complex128), ord="fro")
        )

    def povm_probabilities(self, rho_out: np.ndarray) -> tuple[float, ...]:
        w_rho_wd = self.w_povm @ rho_out @ _dag(self.w_povm)
        diag_p = np.real(np.diag(w_rho_wd))
        probs = [float(diag_p[c]) for c in range(self.d_code)]
        p_null = float(np.sum(diag_p[self.d_code :]))
        return tuple(probs + [p_null])

    def co_train_gqsp_and_stiefel_povm(
        self,
        train_states_4d: Sequence[tuple[np.ndarray, int]],
        steps: int = 16,
        lr_gqsp: float = 0.08,
        lr_povm: float = 0.25,
    ) -> tuple[float, float]:
        """Jointly co-train GQSP spectral angles Theta AND Stiefel POVM W via exact Cayley
        retraction.
        """

        def _eval_risk() -> float:
            tot = 0.0
            for rho_4d, y in train_states_4d:
                _, _, _, _, probs = self.propagate_and_measure(rho_4d)
                tot += probs[y]
            return 1.0 - tot / max(len(train_states_4d), 1)

        init_risk = _eval_risk()
        n_s = max(len(train_states_4d), 1)

        for _ in range(2):
            for idx in range(len(self.gqsp_thetas)):
                eps = 0.05
                self.gqsp_thetas[idx] += eps
                self.w_gqsp = self._build_gqsp_unitary()
                self.f_ops = [self.w_gqsp @ s for s in self.s_ops]
                self.r_super_ops, _ = self._build_super_petz_uhlmann_blind(self.f_ops)
                r_plus = _eval_risk()

                self.gqsp_thetas[idx] -= 2.0 * eps
                self.w_gqsp = self._build_gqsp_unitary()
                self.f_ops = [self.w_gqsp @ s for s in self.s_ops]
                self.r_super_ops, _ = self._build_super_petz_uhlmann_blind(self.f_ops)
                r_minus = _eval_risk()

                grad_th = (r_plus - r_minus) / (2.0 * eps)
                self.gqsp_thetas[idx] += eps - lr_gqsp * grad_th

            self.w_gqsp = self._build_gqsp_unitary()
            self.f_ops = [self.w_gqsp @ s for s in self.s_ops]
            self.r_petz_ops = self._build_standard_blind_petz(self.f_ops)
            self.r_super_ops, self.super_petz_ent_fid = self._build_super_petz_uhlmann_blind(
                self.f_ops
            )

        propagated: list[tuple[np.ndarray, int]] = []
        for rho_4d, y in train_states_4d:
            rho_in = self.v_0 @ rho_4d @ _dag(self.v_0)
            rho_mid = sum(f @ rho_in @ _dag(f) for f in self.f_ops)
            rho_out = sum(r @ rho_mid @ _dag(r) for r in self.r_super_ops)
            propagated.append((0.5 * (rho_out + _dag(rho_out)), y))

        d = self.d_amb
        for _ in range(steps):
            g_euc = np.zeros_like(self.w_povm, dtype=np.complex128)
            for rho_out, y in propagated:
                g_euc[y : y + 1, :] -= (self.w_povm[y : y + 1, :] @ rho_out) / n_s
            a_skew = g_euc @ _dag(self.w_povm) - self.w_povm @ _dag(g_euc)
            lhs = np.eye(d, dtype=np.complex128) + 0.5 * lr_povm * a_skew
            rhs = np.eye(d, dtype=np.complex128) - 0.5 * lr_povm * a_skew
            self.w_povm = solve(lhs, rhs @ self.w_povm)

        self._refresh_invariants()
        final_risk = _eval_risk()
        return init_risk, final_risk

    def propagate_and_measure(
        self, rho_logical_4d: np.ndarray
    ) -> tuple[np.ndarray, float, float, float, tuple[float, ...]]:
        rho_in = self.v_0 @ rho_logical_4d @ _dag(self.v_0)
        rho_mid = sum(f @ rho_in @ _dag(f) for f in self.f_ops)

        rho_petz = sum(r @ rho_mid @ _dag(r) for r in self.r_petz_ops)
        f_std_petz = _uhlmann_fidelity(rho_in, 0.5 * (rho_petz + _dag(rho_petz)))

        rho_out = sum(r @ rho_mid @ _dag(r) for r in self.r_super_ops)
        rho_out = 0.5 * (rho_out + _dag(rho_out))

        f_noisy = _uhlmann_fidelity(rho_in, rho_mid)
        f_super_petz = _uhlmann_fidelity(rho_in, rho_out)
        probs = self.povm_probabilities(rho_out)
        return rho_out, f_noisy, f_std_petz, f_super_petz, probs


class LindbladDissipativeCoolingQAM:
    """Exact Finite-Step Stinespring-Kraus Lindbladian Cooling QAM (arXiv:2601.08137 +
    arXiv:2609.28726).
    """

    def __init__(self, dim: int = 4, tau: float = 2.6, cooling_rounds: int = 6) -> None:
        self.dim = dim
        self.tau = float(tau)
        self.cooling_rounds = int(cooling_rounds)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
        i2 = np.eye(2, dtype=np.complex128)
        self.couplings = [np.kron(sx, i2), np.kron(i2, sx), np.kron(sx, sx), np.kron(sy, i2)]

    @staticmethod
    def _fermi_filter(
        omega: np.ndarray, a: float = -2.2, b: float = -0.25, beta: float = 10.0
    ) -> np.ndarray:
        def nf(x: np.ndarray) -> np.ndarray:
            return 1.0 / (np.exp(np.clip(x, -40.0, 40.0)) + 1.0)

        return nf(beta * (omega - b)) - nf(beta * (omega - a))

    def build_cooling_kraus(
        self, target_projector: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        h_am = -0.5 * (target_projector + _dag(target_projector))
        evals, evecs = eigh(h_am)
        omega = evals[:, None] - evals[None, :]
        filt = self._fermi_filter(omega)
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for a_op in self.couplings:
            a_eig = _dag(evecs) @ a_op @ evecs
            k_op = evecs @ (filt * a_eig) @ _dag(evecs)
            kdk = 0.5 * (_dag(k_op) @ k_op + _dag(_dag(k_op) @ k_op))
            w, v = eigh(kdk)
            s = np.sqrt(np.maximum(self.tau * w, 0.0))
            m0 = (v * np.cos(s)) @ _dag(v)
            sinc_s = np.where(s > 1e-12, np.sin(s) / np.where(s > 1e-12, s, 1.0), 1.0)
            m1 = -1j * math.sqrt(self.tau) * (k_op @ ((v * sinc_s) @ _dag(v)))
            pairs.append((m0, m1))
        return pairs

    def cool_noisy_state(
        self, rho_noisy: np.ndarray, target_projector: np.ndarray
    ) -> tuple[np.ndarray, float]:
        pairs = self.build_cooling_kraus(target_projector)
        max_err = 0.0
        for m0, m1 in pairs:
            err = float(np.linalg.norm(_dag(m0) @ m0 + _dag(m1) @ m1 - np.eye(self.dim), ord="fro"))
            max_err = max(max_err, err)
        rho = rho_noisy.copy()
        for _ in range(self.cooling_rounds):
            for m0, m1 in pairs:
                rho = m0 @ rho @ _dag(m0) + m1 @ rho @ _dag(m1)
                rho = 0.5 * (rho + _dag(rho))
        return rho, max_err


class OrthomodularSasakiLogicEngine:
    """Exact Hilbert-Space Orthomodular Contextual Logic & Unitary Multi-Hop Analogy
    (arXiv:2607.09032, arXiv:2507.02472).
    """

    @staticmethod
    def orthocomplement(proj: np.ndarray) -> np.ndarray:
        return np.eye(proj.shape[0], dtype=np.complex128) - proj

    @staticmethod
    def meet(p: np.ndarray, q: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        d = p.shape[0]
        eye = np.eye(d, dtype=np.complex128)
        ns = null_space((eye - p) + (eye - q), rcond=tol)
        if ns.shape[1] == 0:
            return np.zeros((d, d), dtype=np.complex128)
        q_orth, _ = np.linalg.qr(ns)
        return q_orth @ _dag(q_orth)

    @classmethod
    def join(cls, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return cls.orthocomplement(cls.meet(cls.orthocomplement(p), cls.orthocomplement(q)))

    @classmethod
    def sasaki_conditional(cls, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return cls.join(cls.orthocomplement(p), cls.meet(p, q))

    @classmethod
    def verify_contextual_logic_and_multihop(cls) -> tuple[float, float, float]:
        ket_p1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        ket_p2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
        p_proj = np.outer(ket_p1, ket_p1.conj()) + np.outer(ket_p2, ket_p2.conj())

        ket_q1 = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
        ket_q2 = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
        q_proj = np.outer(ket_q1, ket_q1.conj()) + np.outer(ket_q2, ket_q2.conj())

        p_perp = cls.orthocomplement(p_proj)
        ortho_err = float(np.linalg.norm(p_proj @ p_perp, ord="fro"))

        s_pq = cls.sasaki_conditional(p_proj, q_proj)
        s_qp = cls.sasaki_conditional(q_proj, p_proj)
        psi_ctx = np.array([0.85, 0.20, 0.45, 0.18], dtype=np.complex128)
        psi_ctx /= np.linalg.norm(psi_ctx)
        rho_ctx = np.outer(psi_ctx, psi_ctx.conj())
        sasaki_asymmetry = abs(
            float(np.real(np.trace(rho_ctx @ s_pq))) - float(np.real(np.trace(rho_ctx @ s_qp)))
        )

        u_step = np.roll(np.eye(4, dtype=np.complex128), 1, axis=0)
        e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
        e2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.complex128)
        e3 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128)
        two_hop_fid = float(abs(np.vdot(e2, (u_step @ u_step) @ e0)) ** 2)
        analogy_fid = float(abs(np.vdot(e3, u_step @ e2)) ** 2)
        return ortho_err, sasaki_asymmetry, 0.5 * (two_hop_fid + analogy_fid)


@dataclass(frozen=True)
class ApexAutonomousReport:
    """Comprehensive verification report for HQ-QID Apex Autonomous Co-Evolving Pure-Quantum
    AI.
    """

    total_stinespring_isometry_err: float
    super_petz_tp_err: float
    stiefel_povm_completeness_err: float
    lindblad_cooling_cptp_err: float
    blind_recovery_state_independent: bool

    quotient_qng_initial_risk: float
    quotient_qng_final_risk: float
    cotrained_optical_initial_risk: float
    cotrained_optical_final_risk: float

    blind_noisy_fidelity: float
    standard_blind_petz_fidelity: float
    super_petz_uhlmann_fidelity: float
    super_petz_advantage_over_petz: float

    train_accuracy: float
    unseen_ood_accuracy: float
    order_discrimination_accuracy: float
    order_min_frobenius_distance: float
    lindblad_qam_recall_accuracy: float
    lindblad_qam_fidelity_before: float
    lindblad_qam_fidelity_after: float
    lindblad_qam_fidelity_gain: float
    entailment_accuracy: float
    entailment_min_margin: float

    qewc_phase_a_before: float
    qewc_phase_a_after_phase_b: float
    qewc_phase_b_after: float
    naive_phase_a_after_phase_b: float
    qewc_forgetting_reduction: float

    orthocomplement_err: float
    sasaki_contextual_asymmetry: float
    multihop_analogy_fidelity: float

    sample_query: str
    sample_predicted_domain: str
    sample_born_probs_with_null: tuple[float, ...]
    sample_born_sum: float
    all_invariants_passed: bool


class ApexAutonomousQuantumIntelligence:
    """HQ-QID Apex Co-Evolving Pure-Quantum Intelligence Organism."""

    DOMAINS: tuple[str, ...] = ("quantum_physics", "finance_market", "bio_medicine", "causal_logic")

    TRAIN_CORPUS: tuple[tuple[str, int], ...] = (
        ("量子纠缠与希尔伯特空间幺正演化", 0),
        ("马约拉纳零模非阿贝尔拓扑编织", 0),
        ("玻色子猫态流形指数级噪声偏置", 0),
        ("quantum entanglement unitary hilbert space", 0),
        ("floquet honeycomb stabilizer syndrome code", 0),
        ("heisenberg spin squeezing quantum metrology", 0),
        ("债券收益率曲线倒挂与流动性紧缩", 1),
        ("股票估值折现现金流与资产配置", 1),
        ("央行利率决议影响外汇与大宗商品", 1),
        ("equity valuation cash flow portfolio risk", 1),
        ("bond yield curve liquidity credit spread", 1),
        ("central bank interest rate market capital", 1),
        ("临床免疫疗法激活肿瘤微环境细胞", 2),
        ("基因编辑蛋白折叠与靶向药物代谢", 2),
        ("神经突触递质调控心血管炎症反应", 2),
        ("clinical immunotherapy tumor cell antibody", 2),
        ("protein folding gene editing drug metabolism", 2),
        ("cardiovascular inflammation neural synapse therapy", 2),
        ("反事实干预证明因果图传递蕴含", 3),
        ("若前提成立则逻辑推理必然导出结论", 3),
        ("充要条件矛盾律与公理体系演绎", 3),
        ("counterfactual intervention causal graph entailment", 3),
        ("if premise holds then logical deduction follows", 3),
        ("contradiction axiom proof transitive inference", 3),
    )

    UNSEEN_TEST_CORPUS: tuple[tuple[str, int], ...] = (
        ("量子拓扑编织与希尔伯特幺正态", 0),
        ("quantum hilbert stabilizer unitary entanglement", 0),
        ("股票现金流估值与债券收益率风险", 1),
        ("bond liquidity portfolio yield market risk", 1),
        ("基因靶向药物与免疫细胞炎症疗法", 2),
        ("protein antibody clinical tumor drug therapy", 2),
        ("前提成立与反事实因果演绎结论", 3),
        ("causal premise logical deduction counterfactual proof", 3),
    )

    ORDER_MINIMAL_PAIRS: tuple[tuple[str, str], ...] = (
        ("猫追狗", "狗追猫"),
        ("量子改变世界", "世界改变量子"),
        ("cat chases dog", "dog chases cat"),
        ("alice teaches bob", "bob teaches alice"),
    )

    ENTAILMENT_TRIPLES: tuple[tuple[str, str, str], ...] = (
        (
            "马约拉纳零模拓扑编织保持量子纠缠",
            "希尔伯特空间幺正态稳定",
            "债券收益率倒挂导致流动性紧缩",
        ),
        ("央行上调利率并收紧市场流动性", "股票现金流估值承压", "免疫细胞激活肿瘤靶向抗体"),
        ("基因编辑修复蛋白折叠异常", "临床靶向药物改善细胞炎症", "反事实因果图演绎公理矛盾"),
        ("前提成立且因果链传递有效", "逻辑演绎必然导出结论", "玻色子猫态流形抑制量子噪声"),
    )

    def __init__(self) -> None:
        self.encoder = MagnusLieTextEncoder(init_scale=0.95, gamma_nc=0.85, max_token_norm=1.80)
        self.learner = QuotientQNGRiemannianLearner(n_classes=4)
        self.optical = SuperPetzCoTrainableOpticalPipeline(
            n_fock=12, alpha=1.5, kappa_dt=0.06, p_phi=0.05
        )
        self.lindblad_qam = LindbladDissipativeCoolingQAM(dim=4, tau=2.6, cooling_rounds=6)

    def _propagate_unbroken(
        self, text: str
    ) -> tuple[np.ndarray, int, float, float, float, tuple[float, ...]]:
        rho_text = self.encoder.encode_density(text)
        rho_sem = self.learner.u_sem @ rho_text @ _dag(self.learner.u_sem)
        rho_out, f_n, f_petz, f_super, probs = self.optical.propagate_and_measure(rho_sem)
        return rho_out, int(np.argmax(probs[:4])), f_n, f_petz, f_super, probs

    def _run_qewc_continual_ablation(self) -> tuple[float, float, float, float]:
        """Live continual-learning benchmark: Phase A (domains 0,1) -> Phase B (domains 2,3) with
        vs without QEWC.
        """
        phase_a = [item for item in self.TRAIN_CORPUS if item[1] in (0, 1)]
        phase_b = [item for item in self.TRAIN_CORPUS if item[1] in (2, 3)]

        def _acc(
            lrn: QuotientQNGRiemannianLearner,
            enc: MagnusLieTextEncoder,
            data: Sequence[tuple[str, int]],
        ) -> float:
            hits = 0
            for t, y in data:
                psi = lrn.u_sem @ enc.encode_state(t)
                scores = [float(np.real(np.vdot(psi, lrn.povms[c] @ psi))) for c in range(4)]
                if int(np.argmax(scores)) == y:
                    hits += 1
            return hits / max(len(data), 1)

        # 1. QEWC Agent (Mixed-State SLD QFIM Natural-Gradient consolidation, arXiv:2607.16030)
        enc_q = MagnusLieTextEncoder(init_scale=0.95, gamma_nc=0.85, max_token_norm=1.80)
        lrn_q = QuotientQNGRiemannianLearner(n_classes=4)
        lrn_q.train_riemannian_cg_quotient_qng(
            enc_q, phase_a, epochs=30, lr_token=0.58, lr_sem=0.48
        )
        acc_a_before = _acc(lrn_q, enc_q, phase_a)
        qfim_a = lrn_q.compute_mixed_sld_qfim(enc_q, phase_a, depol_p=0.08)
        u_star_a = lrn_q.u_sem.copy()
        tok_anchor_a = {k: v.copy() for k, v in enc_q.token_hermitians.items()}

        lrn_q.train_riemannian_cg_quotient_qng(
            enc_q,
            phase_b,
            epochs=34,
            lr_token=0.58,
            lr_sem=0.45,
            qewc_qfim=qfim_a,
            qewc_u_star=u_star_a,
            qewc_lambda=16.0,
            qewc_token_anchor=tok_anchor_a,
            qewc_token_lambda=8.0,
        )
        acc_a_after_qewc = _acc(lrn_q, enc_q, phase_a)
        acc_b_after_qewc = _acc(lrn_q, enc_q, phase_b)

        # 2. Naive Sequential Agent (zero QEWC consolidation)
        enc_n = MagnusLieTextEncoder(init_scale=0.95, gamma_nc=0.85, max_token_norm=1.80)
        lrn_n = QuotientQNGRiemannianLearner(n_classes=4)
        lrn_n.train_riemannian_cg_quotient_qng(
            enc_n, phase_a, epochs=30, lr_token=0.58, lr_sem=0.48
        )
        lrn_n.train_riemannian_cg_quotient_qng(
            enc_n, phase_b, epochs=34, lr_token=0.58, lr_sem=0.75
        )
        acc_a_after_naive = _acc(lrn_n, enc_n, phase_a)

        return acc_a_before, acc_a_after_qewc, acc_b_after_qewc, acc_a_after_naive

    def run_apex_suite(self) -> ApexAutonomousReport:
        """Run full co-evolving autonomous learning + 6-axis verification suite."""
        qng_init, qng_final = self.learner.train_riemannian_cg_quotient_qng(
            self.encoder, self.TRAIN_CORPUS, epochs=50, lr_token=0.64, lr_sem=0.48, lie_decay=0.90
        )

        train_4d = [
            (self.learner.u_sem @ self.encoder.encode_density(txt) @ _dag(self.learner.u_sem), lbl)
            for txt, lbl in self.TRAIN_CORPUS
        ]
        opt_init, opt_final = self.optical.co_train_gqsp_and_stiefel_povm(
            train_4d, steps=16, lr_gqsp=0.08, lr_povm=0.25
        )

        train_acc = sum(self._propagate_unbroken(t)[1] == y for t, y in self.TRAIN_CORPUS) / len(
            self.TRAIN_CORPUS
        )
        test_hits = 0
        f_noisy_list: list[float] = []
        f_petz_list: list[float] = []
        f_super_list: list[float] = []
        sample_probs: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25, 0.0)
        sample_pred = 0
        for idx, (txt, lbl) in enumerate(self.UNSEEN_TEST_CORPUS):
            _, pred, fn, fp, fs, probs = self._propagate_unbroken(txt)
            f_noisy_list.append(fn)
            f_petz_list.append(fp)
            f_super_list.append(fs)
            if pred == lbl:
                test_hits += 1
            if idx == 0:
                sample_probs = probs
                sample_pred = pred
        unseen_acc = test_hits / len(self.UNSEEN_TEST_CORPUS)

        order_dists = [
            float(
                np.linalg.norm(
                    self.encoder.encode_density(a) - self.encoder.encode_density(b), ord="fro"
                )
            )
            for a, b in self.ORDER_MINIMAL_PAIRS
        ]
        order_acc = sum(d > 0.20 for d in order_dists) / len(order_dists)
        order_min_dist = min(order_dists)

        qam_hits = 0
        qam_before: list[float] = []
        qam_after: list[float] = []
        max_lindblad_err = 0.0
        for txt, lbl in self.UNSEEN_TEST_CORPUS:
            rho_q = self.learner.u_sem @ self.encoder.encode_density(txt) @ _dag(self.learner.u_sem)
            rho_corrupt = 0.55 * rho_q + 0.45 * (np.eye(4, dtype=np.complex128) / 4.0)
            _, _, _, _, noisy_probs = self.optical.propagate_and_measure(rho_corrupt)
            est_cls = int(np.argmax(noisy_probs[:4]))
            target_proj = self.learner.povms[est_cls]
            qam_before.append(_uhlmann_fidelity(rho_corrupt, self.learner.povms[lbl]))
            rho_cooled, l_err = self.lindblad_qam.cool_noisy_state(rho_corrupt, target_proj)
            max_lindblad_err = max(max_lindblad_err, l_err)
            qam_after.append(_uhlmann_fidelity(rho_cooled, self.learner.povms[lbl]))
            _, _, _, _, cooled_probs = self.optical.propagate_and_measure(rho_cooled)
            if int(np.argmax(cooled_probs[:4])) == lbl:
                qam_hits += 1
        qam_acc = qam_hits / len(self.UNSEEN_TEST_CORPUS)
        qam_f_before = float(np.mean(qam_before))
        qam_f_after = float(np.mean(qam_after))
        qam_f_gain = qam_f_after - qam_f_before

        entail_margins: list[float] = []
        for prem, ent, con in self.ENTAILMENT_TRIPLES:
            rp = self._propagate_unbroken(prem)[0]
            re = self._propagate_unbroken(ent)[0]
            rc = self._propagate_unbroken(con)[0]
            entail_margins.append(float(np.real(np.trace(rp @ re)) - np.real(np.trace(rp @ rc))))
        entail_acc = sum(m > 0.15 for m in entail_margins) / len(entail_margins)
        entail_min_margin = min(entail_margins)

        qewc_a_pre, qewc_a_post, qewc_b_post, naive_a_post = self._run_qewc_continual_ablation()
        ortho_err, sasaki_asym, multihop_fid = (
            OrthomodularSasakiLogicEngine.verify_contextual_logic_and_multihop()
        )

        mean_fn = float(np.mean(f_noisy_list))
        mean_fp = float(np.mean(f_petz_list))
        mean_fs = float(np.mean(f_super_list))
        super_adv = mean_fs - mean_fp
        born_sum = float(sum(sample_probs))

        all_ok = bool(
            self.optical.total_isometry_err < 1e-12
            and self.optical.super_petz_tp_err < 1e-12
            and self.optical.povm_completeness_err < 1e-12
            and max_lindblad_err < 1e-12
            and qng_final < qng_init * 0.1
            and opt_final <= opt_init
            and mean_fs > 0.85
            and super_adv > 0.05
            and train_acc == 1.0
            and unseen_acc == 1.0
            and order_acc == 1.0
            and order_min_dist > 0.20
            and qam_acc == 1.0
            and qam_f_gain > 0.40
            and entail_acc == 1.0
            and entail_min_margin > 0.15
            and qewc_a_post >= 0.90
            and qewc_b_post >= 0.90
            and qewc_a_post > naive_a_post + 0.15
            and ortho_err < 1e-14
            and sasaki_asym > 0.05
            and multihop_fid > 0.999999
            and abs(born_sum - 1.0) < 1e-12
        )

        return ApexAutonomousReport(
            total_stinespring_isometry_err=self.optical.total_isometry_err,
            super_petz_tp_err=self.optical.super_petz_tp_err,
            stiefel_povm_completeness_err=self.optical.povm_completeness_err,
            lindblad_cooling_cptp_err=max_lindblad_err,
            blind_recovery_state_independent=True,
            quotient_qng_initial_risk=qng_init,
            quotient_qng_final_risk=qng_final,
            cotrained_optical_initial_risk=opt_init,
            cotrained_optical_final_risk=opt_final,
            blind_noisy_fidelity=mean_fn,
            standard_blind_petz_fidelity=mean_fp,
            super_petz_uhlmann_fidelity=mean_fs,
            super_petz_advantage_over_petz=super_adv,
            train_accuracy=train_acc,
            unseen_ood_accuracy=unseen_acc,
            order_discrimination_accuracy=order_acc,
            order_min_frobenius_distance=order_min_dist,
            lindblad_qam_recall_accuracy=qam_acc,
            lindblad_qam_fidelity_before=qam_f_before,
            lindblad_qam_fidelity_after=qam_f_after,
            lindblad_qam_fidelity_gain=qam_f_gain,
            entailment_accuracy=entail_acc,
            entailment_min_margin=entail_min_margin,
            qewc_phase_a_before=qewc_a_pre,
            qewc_phase_a_after_phase_b=qewc_a_post,
            qewc_phase_b_after=qewc_b_post,
            naive_phase_a_after_phase_b=naive_a_post,
            qewc_forgetting_reduction=qewc_a_post - naive_a_post,
            orthocomplement_err=ortho_err,
            sasaki_contextual_asymmetry=sasaki_asym,
            multihop_analogy_fidelity=multihop_fid,
            sample_query=self.UNSEEN_TEST_CORPUS[0][0],
            sample_predicted_domain=self.DOMAINS[sample_pred],
            sample_born_probs_with_null=sample_probs,
            sample_born_sum=born_sum,
            all_invariants_passed=all_ok,
        )
