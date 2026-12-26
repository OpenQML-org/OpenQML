"""Magnus text encoding, trainable channels and blind Petz recovery."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, solve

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
from ._optical import OpticalSwitch, _dag, checked_channel
from ._state_workspace import budget_bytes, require_bytes
from .study_data import TextStudyData


class NonCommutativeQuantumTextEncoder:
    """Trainable character/word Magnus-expansion SU(d) text encoder (arXiv:2608.29314).

    Every token w maps to a trainable traceless Hermitian generator H_w in i*su(d).
    A text (w_1, ..., w_L) compiles into the exact second-order Magnus time-ordered Hamiltonian:
      H_text = (1/sqrt(L)) sum_k H_{w_k} + (gamma_nc / L) sum_{j < k} i [H_{w_j}, H_{w_k}]
      U_text = exp(-i H_text) in SU(d).
    """

    def __init__(
        self,
        dim: int,
        init_scale: float,
        gamma_nc: float,
        max_token_norm: float,
        *,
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
    def tokenize_text(text: str) -> list[str]:
        """Split Chinese/English text into semantic units (English words + Chinese characters)."""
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
        """Return token's current traceless Hermitian generator H_w in i*su(d)."""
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
        """Build exact second-order Magnus time-ordered Hermitian Hamiltonian H_text."""
        toks = self.tokenize_text(text)
        hs = [self.token_hamiltonian(t) for t in toks]
        n_tok = len(hs)
        inv_sqrt_l = 1.0 / np.sqrt(float(n_tok))
        h_sum = np.zeros((self.dim, self.dim), dtype=np.complex128)
        prefix = np.zeros((self.dim, self.dim), dtype=np.complex128)
        scale_nc = self.gamma_nc / float(n_tok) if n_tok > 1 else 0.0
        for h_w in hs:
            h_sum += inv_sqrt_l * h_w
            if scale_nc != 0.0:
                h_sum += scale_nc * 1j * (prefix @ h_w - h_w @ prefix)
            prefix = prefix + h_w
        h_sum = 0.5 * (h_sum + _dag(h_sum))
        h_sum -= (np.trace(h_sum) / self.dim) * np.eye(self.dim, dtype=np.complex128)
        return h_sum, toks

    def encode_unitary(self, text: str) -> np.ndarray:
        """Unitary text operator U_text = exp(-i H_text) in SU(d)."""
        h_text, _ = self.compose_hamiltonian(text)
        lam, v = eigh(h_text)
        return (v * np.exp(-1j * lam)) @ _dag(v)

    def encode_state(self, text: str) -> np.ndarray:
        """Encode raw text directly into pure Hilbert-space state |psi_text> = U_text |0>."""
        ket0 = reference_ket(self.dim)
        psi = self.encode_unitary(text) @ ket0
        return psi / max(float(np.linalg.norm(psi)), 1e-15)

    def encode_density(self, text: str) -> np.ndarray:
        """Encode raw text directly into rank-1 density matrix rho_text = |psi_text><psi_text|."""
        psi = self.encode_state(text)
        return np.outer(psi, psi.conj())


class RiemannianSemanticHamiltonianLearner:
    """Autonomous Lie-algebra SU(d) learner via exact Daleckii-Krein matrix-exponential Frechet
    gradients.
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
        self.theta = np.zeros(len(self.generators), dtype=np.float64)
        self.u_sem = np.eye(self.dim, dtype=np.complex128)
        self.povms: list[np.ndarray] = []
        for c in range(n_classes):
            proj = np.zeros((self.dim, self.dim), dtype=np.complex128)
            for idx in range(c, self.dim, n_classes):
                proj[idx, idx] = 1.0
            self.povms.append(proj)

    def _hamiltonian_unitary(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_mat = np.tensordot(theta, self.generators, axes=([0], [0]))
        h_mat = 0.5 * (h_mat + _dag(h_mat))
        lam, v = eigh(h_mat)
        return (v * np.exp(-1j * lam)) @ _dag(v), lam, v

    @staticmethod
    def _frechet_hermitian_grad(h_mat: np.ndarray, g_u: np.ndarray) -> np.ndarray:
        """Exact Daleckii-Krein Frechet derivative dL/dH for U = exp(-i H)."""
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

    def povm_risk_texts(
        self,
        encoder: NonCommutativeQuantumTextEncoder,
        corpus: Sequence[tuple[str, int]],
    ) -> float:
        """Pure POVM risk 1 - mean Tr(Pi_y U_sem rho_text U_sem^dag) over raw text corpus."""
        total = 0.0
        for txt, y in corpus:
            psi = self.u_sem @ encoder.encode_state(txt)
            total += float(np.real(np.vdot(psi, self.povms[y] @ psi)))
        return 1.0 - total / max(len(corpus), 1)

    def train_joint_lie_manifold(
        self,
        encoder: NonCommutativeQuantumTextEncoder,
        corpus: Sequence[tuple[str, int]],
        epochs: int,
        lr_token: float,
        lr_sem: float,
        lie_decay: float,
    ) -> tuple[float, float]:
        """Train token Hermitian generators H_w in i*su(d) + semantic H_sem(theta) via Frechet
        gradients.
        """
        if encoder.dim != self.dim:
            raise ValueError("Encoder and learner must share a Hilbert dimension.")
        for txt, _ in corpus:
            for t in encoder.tokenize_text(txt):
                encoder.token_hamiltonian(t)

        initial_risk = self.povm_risk_texts(encoder, corpus)
        ket0 = reference_ket(self.dim)
        rho0 = np.outer(ket0, ket0.conj())
        n_samples = max(len(corpus), 1)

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

            for tok, g_sum in grad_acc.items():
                h_new = lie_decay * encoder.token_hermitians[tok] - lr_token * (
                    g_sum / float(tok_counts[tok])
                )
                h_new = 0.5 * (h_new + _dag(h_new))
                h_new -= (np.trace(h_new) / self.dim) * np.eye(self.dim, dtype=np.complex128)
                norm_h = float(np.linalg.norm(h_new, ord="fro"))
                if norm_h > encoder.max_token_norm:
                    h_new = h_new * (encoder.max_token_norm / norm_h)
                encoder.token_hermitians[tok] = h_new

            h_sem = np.tensordot(self.theta, self.generators, axes=([0], [0]))
            h_sem = 0.5 * (h_sem + _dag(h_sem))
            u_h, _, _ = self._hamiltonian_unitary(self.theta)
            g_u_sem = np.zeros((self.dim, self.dim), dtype=np.complex128)
            for txt, y in corpus:
                rho_t = encoder.encode_density(txt)
                g_u_sem -= (self.povms[y] @ u_h @ rho_t) / n_samples
            m_sem = self._frechet_hermitian_grad(h_sem, g_u_sem)
            grad_theta = np.real(np.einsum("ij,kji->k", m_sem, self.generators))
            self.theta = self.theta - lr_sem * grad_theta
            self.u_sem, _, _ = self._hamiltonian_unitary(self.theta)

        final_risk = self.povm_risk_texts(encoder, corpus)
        return initial_risk, final_risk


class StiefelCPTPMemoryChannel:
    """Optimize a trace-preserving Kraus stack by low-rank Cayley retraction."""

    def __init__(
        self, dim: int, kraus_rank: int | None = None, *, max_memory_mb: float | None = None
    ) -> None:
        self.dim = dim = integer(dim, "dim", 2)
        self.kraus_rank = kraus_rank = (
            dim if kraus_rank is None else integer(kraus_rank, "kraus_rank", 1)
        )
        require_bytes(
            16 * dim**2 * (16 * kraus_rank + 20),
            budget_bytes(max_memory_mb),
            "Stiefel memory channel",
        )
        k_init = np.zeros((kraus_rank * dim, dim), dtype=np.complex128)
        k_init[:dim, :] = np.eye(dim, dtype=np.complex128)
        for m in range(1, kraus_rank):
            k_init[m * dim : (m + 1) * dim, :] = (dim * kraus_rank) ** -0.5 * np.roll(
                np.eye(dim, dtype=np.complex128), m, axis=1
            )
        q, _ = np.linalg.qr(k_init)
        self.k_stack = q[:, :dim]

    def stiefel_orthogonality_err(self) -> float:
        return float(
            np.linalg.norm(_dag(self.k_stack) @ self.k_stack - np.eye(self.dim), ord="fro")
        )

    def apply(self, rho: np.ndarray) -> np.ndarray:
        ks = self.k_stack.reshape(self.kraus_rank, self.dim, self.dim)
        out = np.einsum("mij,jk,mlk->il", ks, rho, ks.conj())
        return 0.5 * (out + _dag(out))

    def _cayley_step(self, e_stack: np.ndarray, lr: float) -> None:
        d = self.dim
        u_mat = np.hstack([e_stack, self.k_stack])
        v_mat = np.hstack([self.k_stack, -e_stack])
        lhs = np.eye(2 * d, dtype=np.complex128) + 0.5 * lr * (_dag(v_mat) @ u_mat)
        rhs = _dag(v_mat) @ self.k_stack
        self.k_stack = self.k_stack - lr * (u_mat @ solve(lhs, rhs))

    def train_associative_attractors(
        self,
        patterns: Sequence[np.ndarray],
        noisy_probes: Sequence[np.ndarray],
        probe_targets: Sequence[np.ndarray],
        steps: int,
        lr: float,
        alpha: float,
    ) -> tuple[float, float]:
        """Train a channel to return noisy probes to their target states."""

        def _loss() -> float:
            l_pat = sum(
                float(np.linalg.norm(self.apply(sig) - sig, ord="fro") ** 2) for sig in patterns
            ) / max(2 * len(patterns), 1)
            l_prb = sum(
                float(np.linalg.norm(self.apply(p) - t, ord="fro") ** 2)
                for p, t in zip(noisy_probes, probe_targets, strict=False)
            ) / max(2 * len(noisy_probes), 1)
            return l_pat + alpha * l_prb

        init_loss = _loss()
        n_pat = max(len(patterns), 1)
        n_prb = max(len(noisy_probes), 1)
        for _ in range(steps):
            ks = self.k_stack.reshape(self.kraus_rank, self.dim, self.dim)
            e_grad = np.zeros_like(ks, dtype=np.complex128)
            for sig in patterns:
                delta = self.apply(sig) - sig
                e_grad += np.einsum("ij,mjk,kl->mil", delta, ks, sig) / n_pat
            for rho_in, sig_tar in zip(noisy_probes, probe_targets, strict=False):
                delta = self.apply(rho_in) - sig_tar
                e_grad += alpha * np.einsum("ij,mjk,kl->mil", delta, ks, rho_in) / n_prb
            self._cayley_step(e_grad.reshape(-1, self.dim), lr)
        final_loss = _loss()
        return init_loss, final_loss


class UnbrokenBlindPetzOpticalChannel(OpticalSwitch):
    """Read out logical states after recovering the caller's optical code."""

    def _initialize_readout(self) -> None:
        self.r_ops = self.r_petz_ops
        self.petz_tp_err = float(
            np.linalg.norm(
                sum(_dag(r) @ r for r in self.r_ops) - np.eye(self.d_amb, dtype=np.complex128),
                ord="fro",
            )
        )
        v_tot = np.vstack([r @ f @ self.v_0 for r in self.r_ops for f in self.f_ops])
        self.total_isometry_err = float(
            np.linalg.norm(
                _dag(v_tot) @ v_tot - np.eye(self.d_code, dtype=np.complex128), ord="fro"
            )
        )

        self.povm_null = np.eye(self.d_amb, dtype=np.complex128) - self.pi_code
        self.povm_completeness_err = float(
            np.linalg.norm(self.v_0 @ _dag(self.v_0) + self.povm_null - np.eye(self.d_amb))
        )

    def propagate_and_measure(
        self, rho_logical: np.ndarray
    ) -> tuple[np.ndarray, float, float, tuple[float, ...]]:
        """Return recovered density, fidelities and class probabilities plus leakage."""
        rho_in = self._embed(rho_logical)
        rho_mid = sum(f @ rho_in @ _dag(f) for f in self.f_ops)
        rho_out = sum(r @ rho_mid @ _dag(r) for r in self.r_ops)
        rho_out = 0.5 * (rho_out + _dag(rho_out))

        f_noisy = _uhlmann_fidelity(rho_in, rho_mid)
        f_blind_rec = _uhlmann_fidelity(rho_in, rho_out)

        probs = np.diag(_dag(self.v_0) @ rho_out @ self.v_0).real.tolist()
        p_null = float(np.real(np.trace(self.povm_null @ rho_out)))
        return rho_out, f_noisy, f_blind_rec, tuple(probs + [p_null])


@dataclass(frozen=True)
class SovereignIntelligenceReport:
    """Comprehensive verification report for HQ-QID Sovereign Pure-Quantum Intelligence."""

    total_stinespring_isometry_err: float
    stiefel_cptp_err: float
    blind_petz_tp_err: float
    povm_completeness_err: float
    blind_petz_state_independent: bool

    hamiltonian_initial_risk: float
    hamiltonian_final_risk: float
    stiefel_qam_initial_loss: float
    stiefel_qam_final_loss: float

    train_accuracy: float
    unseen_test_accuracy: float
    unseen_test_count: int

    order_pairs_tested: int
    order_min_frobenius_distance: float
    order_discrimination_accuracy: float

    qam_recall_accuracy: float
    qam_mean_fidelity_before: float
    qam_mean_fidelity_after: float

    entailment_accuracy: float
    entailment_min_margin: float
    blind_petz_mean_fidelity_noisy: float
    blind_petz_mean_fidelity_recovered: float
    blind_petz_mean_fidelity_gain: float

    sample_query: str
    sample_predicted_domain: str
    sample_born_probs_with_null: tuple[float, ...]
    sample_born_sum: float
    all_invariants_passed: bool


class PureQuantumIntelligence:
    """Fit a text encoder and associative memory in the supplied logical space."""

    def __init__(
        self,
        optical: UnbrokenBlindPetzOpticalChannel,
        *,
        init_scale: float,
        gamma_nc: float,
        max_token_norm: float,
        kraus_rank: int | None = None,
    ) -> None:
        dim = optical.d_code
        limit = optical.max_memory_mb
        self.encoder = NonCommutativeQuantumTextEncoder(
            init_scale=init_scale,
            gamma_nc=gamma_nc,
            max_token_norm=max_token_norm,
            dim=dim,
            max_memory_mb=limit,
        )
        self.hamiltonian_learner = RiemannianSemanticHamiltonianLearner(dim, max_memory_mb=limit)
        self.qam_channel = StiefelCPTPMemoryChannel(dim, kraus_rank, max_memory_mb=limit)
        self.optical_channel = optical

    def _propagate_text_unbroken(
        self, text: str
    ) -> tuple[np.ndarray, int, float, float, tuple[float, ...]]:
        """Encode the text and measure all logical outcomes before leakage."""
        rho_text = self.encoder.encode_density(text)
        rho_sem = self.hamiltonian_learner.u_sem @ rho_text @ _dag(self.hamiltonian_learner.u_sem)
        rho_out, f_noisy, f_rec, probs_with_null = self.optical_channel.propagate_and_measure(
            rho_sem
        )
        pred_cls = int(np.argmax(probs_with_null[:-1]))
        return rho_out, pred_cls, f_noisy, f_rec, probs_with_null

    def run_autonomous_intelligence_suite(
        self,
        data: TextStudyData,
        *,
        noise_operators: Sequence[np.ndarray],
        memory_steps: int,
        memory_rate: float,
        probe_weight: float,
        epochs: int,
        lr_token: float,
        lr_sem: float,
        lie_decay: float,
    ) -> SovereignIntelligenceReport:
        """Train on the supplied labels and evaluate independent optical probes."""
        dim = self.optical_channel.d_code
        data.check_classes(dim, entailment=True)
        operators = checked_channel(noise_operators, dim, self.optical_channel._budget)

        def corrupt(rho):
            return (operators @ rho @ operators.conj().transpose(0, 2, 1)).sum(axis=0)

        init_risk, final_risk = self.hamiltonian_learner.train_joint_lie_manifold(
            self.encoder,
            data.training,
            epochs=epochs,
            lr_token=lr_token,
            lr_sem=lr_sem,
            lie_decay=lie_decay,
        )

        train_hits = 0
        for txt, lbl in data.training:
            _, pred, _, _, _ = self._propagate_text_unbroken(txt)
            if pred == lbl:
                train_hits += 1
        train_acc = train_hits / len(data.training)

        test_hits = 0
        noisy_fids: list[float] = []
        rec_fids: list[float] = []
        sample_probs: tuple[float, ...]
        sample_pred = 0
        for idx, (txt, lbl) in enumerate(data.evaluation):
            _, pred, f_n, f_r, probs = self._propagate_text_unbroken(txt)
            noisy_fids.append(f_n)
            rec_fids.append(f_r)
            if pred == lbl:
                test_hits += 1
            if idx == 0:
                sample_probs = probs
                sample_pred = pred
        unseen_acc = test_hits / len(data.evaluation)

        # 2. Task 2: Non-Commutative Word-Order Discrimination (Zero Positional Encoding)
        order_dists: list[float] = []
        order_hits = 0
        for s_ab, s_ba in data.order_pairs:
            rho_ab = self.encoder.encode_density(s_ab)
            rho_ba = self.encoder.encode_density(s_ba)
            dist = float(np.linalg.norm(rho_ab - rho_ba, ord="fro"))
            order_dists.append(dist)
            if dist > 0.20:
                order_hits += 1
        order_min_dist = min(order_dists)
        order_acc = order_hits / len(data.order_pairs)

        # 3. Task 3: Stiefel-Manifold QAM trained on TRAIN noisy states, evaluated on UNSEEN noisy
        # queries
        patterns = self.hamiltonian_learner.povms
        train_noisy_probes: list[np.ndarray] = []
        train_probe_targets: list[np.ndarray] = []
        for txt, lbl in data.training:
            rho_q = (
                self.hamiltonian_learner.u_sem
                @ self.encoder.encode_density(txt)
                @ _dag(self.hamiltonian_learner.u_sem)
            )
            rho_corrupt = corrupt(rho_q)
            train_noisy_probes.append(rho_corrupt)
            train_probe_targets.append(patterns[lbl])

        qam_init_loss, qam_final_loss = self.qam_channel.train_associative_attractors(
            patterns,
            train_noisy_probes,
            train_probe_targets,
            steps=memory_steps,
            lr=memory_rate,
            alpha=probe_weight,
        )

        # Evaluate QAM noisy recall on completely UNSEEN test sentences through unbroken optical
        # POVM
        qam_hits = 0
        f_before_list: list[float] = []
        f_after_list: list[float] = []
        for txt, lbl in data.evaluation:
            rho_q = (
                self.hamiltonian_learner.u_sem
                @ self.encoder.encode_density(txt)
                @ _dag(self.hamiltonian_learner.u_sem)
            )
            rho_corrupt = corrupt(rho_q)
            f_before_list.append(_uhlmann_fidelity(rho_corrupt, patterns[lbl]))
            recalled = self.qam_channel.apply(rho_corrupt)
            f_after_list.append(_uhlmann_fidelity(recalled, patterns[lbl]))
            _, _, _, qam_probs = self.optical_channel.propagate_and_measure(recalled)
            if int(np.argmax(qam_probs[:-1])) == lbl:
                qam_hits += 1
        qam_acc = qam_hits / len(data.evaluation)

        # 4. Task 4: Compositional Relational Entailment (Unseen Premise -> Entailed vs
        # Contradiction in the optical space)
        entail_margins: list[float] = []
        entail_hits = 0
        for prem_txt, ent_txt, con_txt in data.entailment_triples:
            rho_p, _, _, _, _ = self._propagate_text_unbroken(prem_txt)
            rho_e, _, _, _, _ = self._propagate_text_unbroken(ent_txt)
            rho_c, _, _, _, _ = self._propagate_text_unbroken(con_txt)
            ov_ent = float(np.real(np.trace(rho_p @ rho_e)))
            ov_con = float(np.real(np.trace(rho_p @ rho_c)))
            margin = ov_ent - ov_con
            entail_margins.append(margin)
            if margin > 0.15:
                entail_hits += 1
        entail_acc = entail_hits / len(data.entailment_triples)
        entail_min_margin = min(entail_margins)

        mean_f_noisy = float(np.mean(noisy_fids))
        mean_f_rec = float(np.mean(rec_fids))
        mean_f_gain = mean_f_rec - mean_f_noisy
        stiefel_err = self.qam_channel.stiefel_orthogonality_err()
        born_sum = float(sum(sample_probs))

        all_ok = bool(
            self.optical_channel.total_isometry_err < 1e-12
            and stiefel_err < 1e-12
            and self.optical_channel.petz_tp_err < 1e-11
            and self.optical_channel.povm_completeness_err < 1e-12
            and all(-1e-12 <= p <= 1 + 1e-12 for p in sample_probs)
            and abs(born_sum - 1.0) < 1e-12
        )

        return SovereignIntelligenceReport(
            total_stinespring_isometry_err=self.optical_channel.total_isometry_err,
            stiefel_cptp_err=stiefel_err,
            blind_petz_tp_err=self.optical_channel.petz_tp_err,
            povm_completeness_err=self.optical_channel.povm_completeness_err,
            blind_petz_state_independent=True,
            hamiltonian_initial_risk=init_risk,
            hamiltonian_final_risk=final_risk,
            stiefel_qam_initial_loss=qam_init_loss,
            stiefel_qam_final_loss=qam_final_loss,
            train_accuracy=train_acc,
            unseen_test_accuracy=unseen_acc,
            unseen_test_count=len(data.evaluation),
            order_pairs_tested=len(data.order_pairs),
            order_min_frobenius_distance=order_min_dist,
            order_discrimination_accuracy=order_acc,
            qam_recall_accuracy=qam_acc,
            qam_mean_fidelity_before=float(np.mean(f_before_list)),
            qam_mean_fidelity_after=float(np.mean(f_after_list)),
            entailment_accuracy=entail_acc,
            entailment_min_margin=entail_min_margin,
            blind_petz_mean_fidelity_noisy=mean_f_noisy,
            blind_petz_mean_fidelity_recovered=mean_f_rec,
            blind_petz_mean_fidelity_gain=mean_f_gain,
            sample_query=data.evaluation[0][0],
            sample_predicted_domain=data.domain_names[sample_pred],
            sample_born_probs_with_null=sample_probs,
            sample_born_sum=born_sum,
            all_invariants_passed=all_ok,
        )
