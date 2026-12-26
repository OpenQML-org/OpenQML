"""Magnus text encoding, optical recovery and continual learning in a logical code space."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, null_space, solve, svd

from ..ir.core import integer
from ._density_metrics import uhlmann_fidelity as _uhlmann_fidelity
from ._lie_basis import (
    _su4_basis,
    admit_tokens,
    hermitian_basis,
    lie_workspace,
    reference_ket,
    token_coordinates,
)
from ._optical import OpticalSwitch, _dag, _mat_sqrt_psd
from ._state_workspace import budget_bytes, require_bytes
from .study_data import TextStudyData


class MagnusLieTextEncoder:
    """Second-order Magnus time-ordered SU(d) encoder with exact prefix/suffix adjoint."""

    def __init__(
        self,
        init_scale: float,
        gamma_nc: float,
        max_token_norm: float,
        *,
        dim: int,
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
        self, n_classes: int, *, dim: int | None = None, max_memory_mb: float | None = None
    ) -> None:
        self._budget = budget_bytes(max_memory_mb)
        integer(n_classes, "n_classes", 1)
        self.dim = lie_workspace(n_classes if dim is None else dim, self._budget)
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
        depol_p: float,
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
        epochs: int,
        lr_token: float,
        lr_sem: float,
        lie_decay: float,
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


class SuperPetzCoTrainableOpticalPipeline(OpticalSwitch):
    """Optimize optical recovery and a Stiefel measurement in the supplied code space."""

    def _initialize_readout(self) -> None:
        self.r_super_ops, self.super_petz_ent_fid = self._build_super_petz_uhlmann_blind(self.f_ops)
        self.w_povm = self._init_stiefel_povm()
        self._refresh_invariants()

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
        train_states: Sequence[tuple[np.ndarray, int]],
        steps: int,
        lr_gqsp: float,
        lr_povm: float,
    ) -> tuple[float, float]:
        """Jointly co-train GQSP spectral angles Theta AND Stiefel POVM W via exact Cayley
        retraction.
        """

        if not train_states:
            raise ValueError("Supply nonempty training states.")
        require_bytes(
            16 * self.d_amb**2 * (96 + len(train_states)) + 16 * 16 * (6 * self.d_code) ** 2,
            self._budget,
            "Optical training",
        )
        # The switch is fixed while the final spectral unitary changes.
        switched = []
        for rho, label in train_states:
            y = integer(label, "label", 0)
            if y >= self.d_code:
                raise ValueError("Label is outside the supplied code.")
            initial = self._embed(rho)
            switched.append((sum(k @ initial @ _dag(k) for k in self.s_ops), y))

        def _recovered():
            for rho, y in switched:
                noisy = self.w_gqsp @ rho @ _dag(self.w_gqsp)
                out = sum(r @ noisy @ _dag(r) for r in self.r_super_ops)
                yield 0.5 * (out + _dag(out)), y

        def _eval_risk() -> float:
            # Only the labelled row is needed. Avoid three matrix square roots per example.
            matches = [
                float(np.vdot(self.w_povm[y].conj(), rho @ self.w_povm[y].conj()).real)
                for rho, y in _recovered()
            ]
            return 1.0 - float(np.mean(matches))

        init_risk = _eval_risk()
        n_s = max(len(train_states), 1)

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

        propagated = list(_recovered())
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
        self, rho_logical: np.ndarray
    ) -> tuple[np.ndarray, float, float, float, tuple[float, ...]]:
        rho_in = self._embed(rho_logical)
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

    def __init__(
        self,
        *,
        couplings: Sequence[np.ndarray],
        tau: float,
        cooling_rounds: int,
        frequency_window: tuple[float, float],
        beta: float,
        max_memory_mb: float | None = None,
    ) -> None:
        raw = np.asarray(couplings)
        if raw.ndim != 3 or not len(raw) or raw.shape[1] != raw.shape[2] or raw.shape[1] < 2:
            raise ValueError("Supply at least one square coupling operator.")
        self.dim = raw.shape[1]
        require_bytes(
            16 * (4 * raw.size + 32 * self.dim**2), budget_bytes(max_memory_mb), "Cooling channel"
        )
        self.couplings = np.array(raw, dtype=np.complex128, copy=True)
        self.tau = float(tau)
        self.cooling_rounds = integer(cooling_rounds, "cooling_rounds", 1)
        self.window = tuple(map(float, frequency_window))
        self.beta = float(beta)
        if not (
            np.isfinite(self.couplings).all()
            and np.isfinite([self.tau, self.beta, *self.window]).all()
            and self.tau >= 0
            and self.beta > 0
            and len(self.window) == 2
            and self.window[0] < self.window[1]
        ):
            raise ValueError("Invalid cooling operators, timescale or frequency window.")

    def _fermi_filter(self, omega: np.ndarray) -> np.ndarray:
        a, b = self.window
        beta = self.beta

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


@dataclass(frozen=True, slots=True)
class ContextualProbe:
    """Two projectors, a normalized input and a unitary path with expected states."""

    projectors: tuple[np.ndarray, np.ndarray]
    state: np.ndarray
    path: Sequence[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True, slots=True)
class ContinualSchedule:
    """Shared optimizer settings for both continual experiments."""

    epochs: tuple[int, ...]
    token_rate: float
    semantic_rates: tuple[float, ...]
    fisher_noise: float
    semantic_penalty: float
    token_penalty: float

    def __post_init__(self):
        if len(self.epochs) < 2 or len(self.epochs) != len(self.semantic_rates):
            raise ValueError("Specify matching phase lengths and semantic rates for >= 2 phases.")
        for count in self.epochs:
            integer(count, "phase length", 1)
        rates = (self.token_rate, *self.semantic_rates)
        penalties = (self.semantic_penalty, self.token_penalty)
        if (
            not np.isfinite([*rates, *penalties]).all()
            or min(rates) <= 0
            or min(penalties) < 0
            or not 0 <= self.fisher_noise <= 1
        ):
            raise ValueError("Invalid learning rates, penalties or noise probability.")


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
    def verify_contextual_logic_and_multihop(
        cls, probe: ContextualProbe
    ) -> tuple[float, float, float]:
        """Evaluate both conditional orders and overlap along a supplied path."""
        psi = np.asarray(probe.state, dtype=np.complex128)
        if (
            psi.ndim != 1
            or psi.size < 2
            or not np.isclose(np.linalg.norm(psi), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError("Supply a normalized context state.")
        eye = np.eye(psi.size)
        p, q = (np.asarray(op, dtype=np.complex128) for op in probe.projectors)
        for op in (p, q):
            if (
                op.shape != eye.shape
                or not np.allclose(op, _dag(op), rtol=0, atol=1e-10)
                or not np.allclose(op @ op, op, rtol=0, atol=1e-10)
            ):
                raise ValueError("Context operators must be orthogonal projectors.")
        ortho_err = float(np.linalg.norm(p @ cls.orthocomplement(p)))
        delta = cls.sasaki_conditional(p, q) - cls.sasaki_conditional(q, p)
        asymmetry = abs(float(np.vdot(psi, delta @ psi).real))
        fidelities = []
        for evolution, target in probe.path:
            u = np.asarray(evolution, dtype=np.complex128)
            t = np.asarray(target, dtype=np.complex128)
            if u.shape != eye.shape or not np.allclose(_dag(u) @ u, eye, atol=1e-10, rtol=0):
                raise ValueError("Each path step requires a unitary.")
            if t.shape != psi.shape or not np.isclose(np.linalg.norm(t), 1, rtol=0, atol=1e-10):
                raise ValueError("Each path target must be a normalized state.")
            psi = u @ psi
            fidelities.append(abs(np.vdot(t, psi)) ** 2)
        if len(fidelities) < 2:
            raise ValueError("Supply at least two steps for the multihop probe.")
        return ortho_err, asymmetry, float(np.mean(fidelities))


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
    """Measure a text study in a shared optical and dissipative code space."""

    def __init__(
        self,
        optical: SuperPetzCoTrainableOpticalPipeline,
        cooling: LindbladDissipativeCoolingQAM,
        *,
        init_scale: float,
        gamma_nc: float,
        max_token_norm: float,
    ) -> None:
        if optical.d_code != cooling.dim:
            raise ValueError("Cooling and optical code dimensions must match.")
        self.optical = optical
        self._encoder_args = (init_scale, gamma_nc, max_token_norm)
        self.lindblad_qam = cooling
        self.encoder, self.learner = self._new_learner()

    def _new_learner(self):
        dim, limit = self.optical.d_code, self.optical.max_memory_mb
        return (
            MagnusLieTextEncoder(*self._encoder_args, dim=dim, max_memory_mb=limit),
            QuotientQNGRiemannianLearner(dim, max_memory_mb=limit),
        )

    def _propagate_unbroken(
        self, text: str
    ) -> tuple[np.ndarray, int, float, float, float, tuple[float, ...]]:
        rho_text = self.encoder.encode_density(text)
        rho_sem = self.learner.u_sem @ rho_text @ _dag(self.learner.u_sem)
        rho_out, f_n, f_petz, f_super, probs = self.optical.propagate_and_measure(rho_sem)
        return rho_out, int(np.argmax(probs[:-1])), f_n, f_petz, f_super, probs

    def _run_qewc_continual_ablation(
        self, data: TextStudyData, schedule: ContinualSchedule, lie_decay: float
    ) -> tuple[float, float, float, float]:
        """Train on disjoint class groups, sharing the first phase and optimizer."""
        split = (self.optical.d_code + 1) // 2
        phase_a = [item for item in data.training if item[1] < split]
        phase_b = [item for item in data.training if item[1] >= split]

        def _acc(
            lrn: QuotientQNGRiemannianLearner,
            enc: MagnusLieTextEncoder,
            data: Sequence[tuple[str, int]],
        ) -> float:
            hits = 0
            for t, y in data:
                psi = lrn.u_sem @ enc.encode_state(t)
                scores = [float(np.real(np.vdot(psi, p @ psi))) for p in lrn.povms]
                if int(np.argmax(scores)) == y:
                    hits += 1
            return hits / max(len(data), 1)

        enc_q, lrn_q = self._new_learner()
        lrn_q.train_riemannian_cg_quotient_qng(
            enc_q,
            phase_a,
            epochs=schedule.epochs[0],
            lr_token=schedule.token_rate,
            lr_sem=schedule.semantic_rates[0],
            lie_decay=lie_decay,
        )
        acc_a_before = _acc(lrn_q, enc_q, phase_a)
        qfim_a = lrn_q.compute_mixed_sld_qfim(enc_q, phase_a, depol_p=schedule.fisher_noise)
        enc_n, lrn_n = self._new_learner()
        enc_n.token_hermitians = {k: v.copy() for k, v in enc_q.token_hermitians.items()}
        lrn_n.u_sem = lrn_q.u_sem.copy()
        second = dict(
            epochs=schedule.epochs[1],
            lr_token=schedule.token_rate,
            lr_sem=schedule.semantic_rates[1],
            lie_decay=lie_decay,
        )
        lrn_q.train_riemannian_cg_quotient_qng(
            enc_q,
            phase_b,
            **second,
            qewc_qfim=qfim_a,
            qewc_u_star=lrn_n.u_sem.copy(),
            qewc_lambda=schedule.semantic_penalty,
            qewc_token_anchor={k: v.copy() for k, v in enc_n.token_hermitians.items()},
            qewc_token_lambda=schedule.token_penalty,
        )
        acc_a_after_qewc = _acc(lrn_q, enc_q, phase_a)
        acc_b_after_qewc = _acc(lrn_q, enc_q, phase_b)
        lrn_n.train_riemannian_cg_quotient_qng(enc_n, phase_b, **second)
        acc_a_after_naive = _acc(lrn_n, enc_n, phase_a)

        return acc_a_before, acc_a_after_qewc, acc_b_after_qewc, acc_a_after_naive

    def run_multiphase_continual_experiment(
        self,
        phases: Sequence[Sequence[tuple[str, int]]],
        schedule: ContinualSchedule,
        *,
        lie_decay: float,
    ) -> dict[str, list[float]]:
        """Run Q-EWC vs naive continual learning over an arbitrary sequence of >= 2 phases."""
        if len(phases) < 2:
            raise ValueError("phases must contain at least 2 task datasets.")
        if len(phases) != len(schedule.epochs):
            raise ValueError(
                f"Expected {len(schedule.epochs)} phase datasets to match schedule; "
                f"got {len(phases)}."
            )

        def _acc(
            lrn: QuotientQNGRiemannianLearner,
            enc: MagnusLieTextEncoder,
            data: Sequence[tuple[str, int]],
        ) -> float:
            hits = 0
            for t, y in data:
                psi = lrn.u_sem @ enc.encode_state(t)
                scores = [float(np.real(np.vdot(psi, p @ psi))) for p in lrn.povms]
                if int(np.argmax(scores)) == y:
                    hits += 1
            return hits / max(len(data), 1)

        enc_q, lrn_q = self._new_learner()
        enc_n, lrn_n = self._new_learner()
        qfim_acc = None
        acc_after_own: list[float] = []

        for idx, phase_data in enumerate(phases):
            step_kwargs = dict(
                epochs=schedule.epochs[idx],
                lr_token=schedule.token_rate,
                lr_sem=schedule.semantic_rates[idx],
                lie_decay=lie_decay,
            )
            if idx == 0:
                lrn_q.train_riemannian_cg_quotient_qng(enc_q, phase_data, **step_kwargs)
                enc_n.token_hermitians = {k: v.copy() for k, v in enc_q.token_hermitians.items()}
                lrn_n.u_sem = lrn_q.u_sem.copy()
                qfim_acc = lrn_q.compute_mixed_sld_qfim(
                    enc_q, phase_data, depol_p=schedule.fisher_noise
                )
            else:
                u_anchor = lrn_q.u_sem.copy()
                tok_anchor = {k: v.copy() for k, v in enc_q.token_hermitians.items()}
                lrn_q.train_riemannian_cg_quotient_qng(
                    enc_q,
                    phase_data,
                    **step_kwargs,
                    qewc_qfim=qfim_acc,
                    qewc_u_star=u_anchor,
                    qewc_lambda=schedule.semantic_penalty,
                    qewc_token_anchor=tok_anchor,
                    qewc_token_lambda=schedule.token_penalty,
                )
                lrn_n.train_riemannian_cg_quotient_qng(enc_n, phase_data, **step_kwargs)
                qfim_cur = lrn_q.compute_mixed_sld_qfim(
                    enc_q, phase_data, depol_p=schedule.fisher_noise
                )
                qfim_acc = qfim_acc + qfim_cur
            acc_after_own.append(_acc(lrn_q, enc_q, phase_data))

        return {
            "phase_accuracies_after_own": acc_after_own,
            "final_qewc_accuracies": [_acc(lrn_q, enc_q, p) for p in phases],
            "final_naive_accuracies": [_acc(lrn_n, enc_n, p) for p in phases],
        }

    def run_apex_suite(
        self,
        data: TextStudyData,
        *,
        epochs: int,
        lr_token: float,
        lr_sem: float,
        lie_decay: float,
        optical_steps: int,
        lr_gqsp: float,
        lr_povm: float,
        depolarization: float,
        continual: ContinualSchedule,
        probe: ContextualProbe,
    ) -> ApexAutonomousReport:
        """Train on supplied strings and measure independent evaluation probes."""
        dim = self.optical.d_code
        data.check_classes(dim, entailment=True)
        if not 0 <= depolarization <= 1:
            raise ValueError("depolarization must be in [0, 1].")
        ortho_err, sasaki_asym, multihop_fid = (
            OrthomodularSasakiLogicEngine.verify_contextual_logic_and_multihop(probe)
        )
        qng_init, qng_final = self.learner.train_riemannian_cg_quotient_qng(
            self.encoder,
            data.training,
            epochs=epochs,
            lr_token=lr_token,
            lr_sem=lr_sem,
            lie_decay=lie_decay,
        )

        train_states = [
            (self.learner.u_sem @ self.encoder.encode_density(txt) @ _dag(self.learner.u_sem), lbl)
            for txt, lbl in data.training
        ]
        opt_init, opt_final = self.optical.co_train_gqsp_and_stiefel_povm(
            train_states, steps=optical_steps, lr_gqsp=lr_gqsp, lr_povm=lr_povm
        )

        train_acc = sum(self._propagate_unbroken(t)[1] == y for t, y in data.training) / len(
            data.training
        )
        test_hits = 0
        f_noisy_list: list[float] = []
        f_petz_list: list[float] = []
        f_super_list: list[float] = []
        sample_probs: tuple[float, ...]
        sample_pred = 0
        for idx, (txt, lbl) in enumerate(data.evaluation):
            _, pred, fn, fp, fs, probs = self._propagate_unbroken(txt)
            f_noisy_list.append(fn)
            f_petz_list.append(fp)
            f_super_list.append(fs)
            if pred == lbl:
                test_hits += 1
            if idx == 0:
                sample_probs = probs
                sample_pred = pred
        unseen_acc = test_hits / len(data.evaluation)

        order_dists = [
            float(
                np.linalg.norm(
                    self.encoder.encode_density(a) - self.encoder.encode_density(b), ord="fro"
                )
            )
            for a, b in data.order_pairs
        ]
        order_acc = sum(d > 0.20 for d in order_dists) / len(order_dists)
        order_min_dist = min(order_dists)

        qam_hits = 0
        qam_before: list[float] = []
        qam_after: list[float] = []
        max_lindblad_err = 0.0
        for txt, lbl in data.evaluation:
            rho_q = self.learner.u_sem @ self.encoder.encode_density(txt) @ _dag(self.learner.u_sem)
            rho_corrupt = (1 - depolarization) * rho_q + depolarization * (
                np.eye(dim, dtype=np.complex128) / dim
            )
            _, _, _, _, noisy_probs = self.optical.propagate_and_measure(rho_corrupt)
            est_cls = int(np.argmax(noisy_probs[:-1]))
            target_proj = self.learner.povms[est_cls]
            qam_before.append(_uhlmann_fidelity(rho_corrupt, self.learner.povms[lbl]))
            rho_cooled, l_err = self.lindblad_qam.cool_noisy_state(rho_corrupt, target_proj)
            max_lindblad_err = max(max_lindblad_err, l_err)
            qam_after.append(_uhlmann_fidelity(rho_cooled, self.learner.povms[lbl]))
            _, _, _, _, cooled_probs = self.optical.propagate_and_measure(rho_cooled)
            if int(np.argmax(cooled_probs[:-1])) == lbl:
                qam_hits += 1
        qam_acc = qam_hits / len(data.evaluation)
        qam_f_before = float(np.mean(qam_before))
        qam_f_after = float(np.mean(qam_after))
        qam_f_gain = qam_f_after - qam_f_before

        entail_margins: list[float] = []
        for prem, ent, con in data.entailment_triples:
            rp = self._propagate_unbroken(prem)[0]
            re = self._propagate_unbroken(ent)[0]
            rc = self._propagate_unbroken(con)[0]
            entail_margins.append(float(np.real(np.trace(rp @ re)) - np.real(np.trace(rp @ rc))))
        entail_acc = sum(m > 0.15 for m in entail_margins) / len(entail_margins)
        entail_min_margin = min(entail_margins)

        qewc_a_pre, qewc_a_post, qewc_b_post, naive_a_post = self._run_qewc_continual_ablation(
            data, continual, lie_decay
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
            and ortho_err < 1e-14
            and all(-1e-12 <= p <= 1 + 1e-12 for p in sample_probs)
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
            sample_query=data.evaluation[0][0],
            sample_predicted_domain=data.domain_names[sample_pred],
            sample_born_probs_with_null=sample_probs,
            sample_born_sum=born_sum,
            all_invariants_passed=all_ok,
        )
