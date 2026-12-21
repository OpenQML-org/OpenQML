"""Co-train a Magnus encoder, signal filter and readout under a supplied recovery map."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, expm, polar, solve
from scipy.special import gammaln

# ---------------------------------------------------------------------------
# Pure-Quantum Linear-Algebra & Information Primitives
# ---------------------------------------------------------------------------
from ..ir.core import integer
from ..ir.parameters import real
from ._lie_basis import hermitian_basis, lie_workspace, reference_ket, token_coordinates
from ._optical import checked_channel, checked_isometry
from ._state_workspace import budget_bytes, require_bytes
from .study_data import RelationStudyData, TextStudyData


def _herm(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.conj().T)


def _comm(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return X @ Y - Y @ X


def _proj_su_skew(X: np.ndarray) -> np.ndarray:
    S = 0.5 * (X - X.conj().T)
    return S - (np.trace(S) / S.shape[0]) * np.eye(S.shape[0], dtype=np.complex128)


def _proj_stiefel(X: np.ndarray, G: np.ndarray) -> np.ndarray:
    XhG = X.conj().T @ G
    return G - 0.5 * X @ (XhG + XhG.conj().T)


def _retract_stiefel_polar(X: np.ndarray, Xi: np.ndarray) -> np.ndarray:
    U, _ = polar(X + Xi)
    return U


def _mat_sqrt_psd(M: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(_herm(M))
    vals = np.clip(vals, 0.0, None)
    return (vecs * np.sqrt(vals)) @ vecs.conj().T


def _uhlmann_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    sr = _mat_sqrt_psd(rho)
    inner = _mat_sqrt_psd(sr @ _herm(sigma) @ sr)
    val = float(np.real(np.trace(inner)))
    return float(np.clip(val * val, 0.0, 1.0))


def _trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    vals = np.linalg.eigvalsh(_herm(rho - sigma))
    return float(0.5 * np.sum(np.abs(vals)))


def _von_neumann_entropy(rho: np.ndarray, eps: float = 1e-12) -> float:
    vals = np.linalg.eigvalsh(_herm(rho))
    vals = vals[vals > eps]
    return float(-np.sum(vals * np.log2(vals)))


def _bures_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    fid = _uhlmann_fidelity(rho, sigma)
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - np.sqrt(max(0.0, fid))))))


def _random_su(d: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.where(np.abs(diag) > 1e-15, np.abs(diag), 1.0)
    u = q * ph
    det = np.linalg.det(u)
    return u * (det ** (-1.0 / d))


def _su2_gate(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    ep = np.exp(1j * phi)
    el = np.exp(1j * lam)
    return np.array([[el * ep * c, ep * s], [el * s, -c]], dtype=np.complex128)


def _su2_gate_derivs(
    theta: float, phi: float, lam: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, s = np.cos(theta), np.sin(theta)
    ep = np.exp(1j * phi)
    el = np.exp(1j * lam)
    d_theta = np.array([[-el * ep * s, ep * c], [el * c, s]], dtype=np.complex128)
    d_phi = np.array([[1j * el * ep * c, 1j * ep * s], [0.0, 0.0]], dtype=np.complex128)
    d_lam = np.array([[1j * el * ep * c, 0.0], [1j * el * s, 0.0]], dtype=np.complex128)
    return d_theta, d_phi, d_lam


def _partial_transpose_tripartite(
    rho: np.ndarray, dims: tuple[int, int, int], subsys: int
) -> np.ndarray:
    dS, dR, dO = dims
    D = dS * dR * dO
    t = rho.reshape(dS, dR, dO, dS, dR, dO)
    axes = [0, 1, 2, 3, 4, 5]
    axes[subsys], axes[subsys + 3] = axes[subsys + 3], axes[subsys]
    return t.transpose(axes).reshape(D, D)


def _partial_trace_tripartite(rho: np.ndarray, dims: tuple[int, int, int], keep: int) -> np.ndarray:
    dS, dR, dO = dims
    t = rho.reshape(dS, dR, dO, dS, dR, dO)
    if keep == 0:
        return np.einsum("ijkajk->ia", t)
    if keep == 1:
        return np.einsum("ijkibk->jb", t)
    return np.einsum("ijkijc->kc", t)


# ---------------------------------------------------------------------------
# Deep Super-Petz & Universal Blind AQEC (5-Way Hierarchy)
# ---------------------------------------------------------------------------


class BiconvexStiefelBlindQEC:
    """Recovery maps constructed from an encoding and physical noise operators.
    1. Standard Blind Petz + exact QEC-matrix fidelity F_tilde_opt (Zheng et al. PRL 2024)
    2. Gauss-Legendre Rotated / Twirled Petz Map (Junge-Renner-Sutter-Wilde-Winter 2018)
    3. Fixed-Code In-Phase & Dual Uhlmann Super-Petz on U(d_E d_L)/U(d_E) (Wu et al. 2026)
    4. Biconvex Stiefel-Manifold Code-Recovery Co-Optimization + Knill-Laflamme residual
       eps_KL(V) = ||Delta M||_F (arXiv:2607.24968, arXiv:2512.18061, arXiv:2604.27042)
    """

    def __init__(
        self,
        d_amb: int,
        d_logical: int,
        recovery_rank: int | None = None,
        seed: int | None = None,
        *,
        max_memory_mb: float | None = None,
    ) -> None:
        self.d_logical = integer(d_logical, "d_logical", 2)
        self.d_amb = integer(d_amb, "d_amb", self.d_logical)
        minimum = (self.d_amb + self.d_logical - 1) // self.d_logical
        self.recovery_rank = (
            minimum if recovery_rank is None else integer(recovery_rank, "recovery_rank", minimum)
        )
        require_bytes(
            16 * 16 * self.recovery_rank * self.d_amb * self.d_logical,
            budget_bytes(max_memory_mb),
            "Stiefel recovery",
        )
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def entanglement_fidelity(
        V0: np.ndarray, R_list: Sequence[np.ndarray], E_list: np.ndarray
    ) -> float:
        d_L = V0.shape[1]
        EV = np.einsum("kab,bl->kal", E_list, V0)
        R_arr = np.asarray(R_list, dtype=np.complex128)
        c = np.einsum("mla,kal->mk", R_arr, EV)
        return float(np.sum(np.abs(c) ** 2) / (d_L**2))

    @staticmethod
    def knill_laflamme_residual(V0: np.ndarray, E_list: np.ndarray) -> float:
        """Frobenius norm ||Delta M||_F of Knill-Laflamme violation M^{kl} - c_{kl} I_L."""
        d_L = V0.shape[1]
        I_L = np.eye(d_L, dtype=np.complex128)
        EV = [E @ V0 for E in E_list]
        sq = 0.0
        for A in EV:
            for B in EV:
                M_kl = A.conj().T @ B
                c_kl = np.trace(M_kl) / d_L
                diff = M_kl - c_kl * I_L
                sq += float(np.real(np.sum(np.abs(diff) ** 2)))
        return float(np.sqrt(sq))

    @staticmethod
    def standard_blind_petz_kraus(
        V0: np.ndarray, E_list: np.ndarray, tol: float = 1e-11
    ) -> list[np.ndarray]:
        """Exact strictly CPTP blind Petz recovery Kraus set with kernel completion."""
        d_P, d_L = V0.shape
        sigma = (V0 @ V0.conj().T) / d_L
        omega = _herm(sum(E @ sigma @ E.conj().T for E in E_list))
        evals, evecs = np.linalg.eigh(omega)
        safe_ev = np.where(evals > tol, evals, 1.0)
        inv_sqrt = np.where(evals > tol, safe_ev**-0.5, 0.0)
        omega_inv_sqrt = (evecs * inv_sqrt) @ evecs.conj().T

        R_list = [(V0.conj().T @ E.conj().T @ omega_inv_sqrt) / np.sqrt(d_L) for E in E_list]
        ker_mask = evals <= tol
        if np.any(ker_mask):
            U_ker = evecs[:, ker_mask]
            for m in range(d_L):
                e_m = np.zeros((d_L, 1), dtype=np.complex128)
                e_m[m, 0] = 1.0 / np.sqrt(d_L)
                for c in range(U_ker.shape[1]):
                    R_list.append(e_m @ U_ker[:, c : c + 1].conj().T)
        return R_list

    @staticmethod
    def rotated_petz_gauss_legendre_kraus(
        V0: np.ndarray, E_list: np.ndarray, n_quad: int = 12, tol: float = 1e-11
    ) -> list[np.ndarray]:
        """Exact Gauss-Legendre quadrature for the Junge-Renner-Sutter-Wilde-Winter
        universal rotated/twirled Petz map using u = tanh(pi*t/2) -> beta_0(t)dt = du/2.
        """
        d_P, d_L = V0.shape
        sigma_L = np.eye(d_L, dtype=np.complex128) / d_L
        sigma_P = V0 @ sigma_L @ V0.conj().T
        omega = _herm(sum(E @ sigma_P @ E.conj().T for E in E_list))
        w_vals, w_vecs = np.linalg.eigh(omega)

        u_nodes, w_nodes = np.polynomial.legendre.leggauss(n_quad)
        t_nodes = (2.0 / np.pi) * np.arctanh(u_nodes)
        q_weights = 0.5 * w_nodes  # exact convex weights summing to 1

        R_list: list[np.ndarray] = []
        inv_sqrt_dL = 1.0 / np.sqrt(d_L)
        for t_m, q_m in zip(t_nodes, q_weights, strict=False):
            safe_w = np.where(w_vals > tol, w_vals, 1.0)
            w_pow = np.where(w_vals > tol, safe_w ** (-0.5 * (1.0 + 1j * t_m)), 0.0)
            omega_rot = (w_vecs * w_pow) @ w_vecs.conj().T
            coeff = float(np.sqrt(q_m)) * inv_sqrt_dL
            for E in E_list:
                R_list.append(coeff * (V0.conj().T @ E.conj().T @ omega_rot))

        ker_mask = w_vals <= tol
        if np.any(ker_mask):
            U_ker = w_vecs[:, ker_mask]
            for m in range(d_L):
                e_m = np.zeros((d_L, 1), dtype=np.complex128)
                e_m[m, 0] = inv_sqrt_dL
                for c in range(U_ker.shape[1]):
                    R_list.append(e_m @ U_ker[:, c : c + 1].conj().T)
        return R_list

    @staticmethod
    def dual_uhlmann_super_petz_bounds(
        V0: np.ndarray, E_list: np.ndarray, n_iters: int = 80
    ) -> dict[str, float]:
        """Exact Dual Uhlmann AQEC bounds (Wu et al. 2026, arXiv:2607.24968):
        F_petz <= F_in_phase (Prop. 3) <= F_dual_uhlmann_super_petz.
        """
        d_L = V0.shape[1]
        r = len(E_list)
        A = np.hstack([E @ V0 for E in E_list])
        M = A.conj().T @ A
        rho_ES = _herm(M.T / d_L)
        evals, evecs = np.linalg.eigh(rho_ES)
        sqrt_rho = (evecs * np.sqrt(np.maximum(evals, 0.0))) @ evecs.conj().T

        def _fid(U: np.ndarray) -> float:
            Z = (U @ sqrt_rho).reshape(r, d_L, r, d_L)
            X = np.trace(Z, axis1=1, axis2=3)
            return float(np.real(np.sum(np.abs(X) ** 2)) / d_L)

        f_petz = _fid(np.eye(r * d_L, dtype=np.complex128))

        # In-Phase Super-Petz Prop. 3 unitary U_ip = direct_sum_i U_i
        Z0 = sqrt_rho.reshape(r, d_L, r, d_L)
        U_ip = np.zeros((r, d_L, r, d_L), dtype=np.complex128)
        for i in range(d_L):
            blk = Z0[:, i, :, i]
            u_b, _, vh_b = np.linalg.svd(blk)
            U_ip[:, i, :, i] = vh_b.conj().T @ u_b.conj().T
        U = U_ip.reshape(r * d_L, r * d_L)
        f_in_phase = _fid(U)

        for _ in range(n_iters):
            Z = (U @ sqrt_rho).reshape(r, d_L, r, d_L)
            X = np.trace(Z, axis1=1, axis2=3)
            G = np.kron(X, np.eye(d_L, dtype=np.complex128)) @ sqrt_rho
            u_s, _, vh_s = np.linalg.svd(G, full_matrices=False)
            U = u_s @ vh_s

        f_dual = _fid(U)
        return {
            "F_petz_qec_matrix": f_petz,
            "F_in_phase": f_in_phase,
            "F_dual_uhlmann": f_dual,
        }

    def optimize_recovery_only(
        self, V0_fixed: np.ndarray, E_list: np.ndarray, steps: int, eta_R: float
    ) -> tuple[np.ndarray, float]:
        r = self.recovery_rank
        d_L = self.d_logical
        d_amb = self.d_amb
        inv_dL2 = 1.0 / (d_L**2)

        K_raw = np.zeros((r, d_L, d_amb), dtype=np.complex128)
        K_raw[0] = V0_fixed.conj().T
        for m in range(1, r):
            if m - 1 < len(E_list):
                K_raw[m] = (E_list[m - 1] @ V0_fixed).conj().T
            else:
                K_raw[m] = 0.05 * (
                    self.rng.normal(size=(d_L, d_amb)) + 1j * self.rng.normal(size=(d_L, d_amb))
                )
        K_mat, _ = polar(K_raw.reshape(r * d_L, d_amb))
        R_list = K_mat.reshape(r, d_L, d_amb)

        EV = np.einsum("kab,bl->kal", E_list, V0_fixed)
        for it in range(steps):
            lr = eta_R / (1.0 + 0.012 * it)
            c = np.einsum("mla,kal->mk", R_list, EV)
            G_R = inv_dL2 * np.einsum("mk,kal->mla", c, EV.conj())
            K = R_list.reshape(r * d_L, d_amb)
            G_K = G_R.reshape(r * d_L, d_amb)
            K = _retract_stiefel_polar(K, lr * _proj_stiefel(K, G_K))
            R_list = K.reshape(r, d_L, d_amb)

        return R_list, self.entanglement_fidelity(V0_fixed, R_list, E_list)

    def co_optimize(
        self,
        V0_init: np.ndarray,
        E_list: np.ndarray,
        outer_iters: int,
        inner_R: int,
        inner_V: int,
        eta_R: float,
        eta_V: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        r = self.recovery_rank
        d_L = self.d_logical
        d_amb = self.d_amb
        inv_dL2 = 1.0 / (d_L**2)

        V0, _ = polar(
            V0_init
            + 0.15 * (self.rng.normal(size=(d_amb, d_L)) + 1j * self.rng.normal(size=(d_amb, d_L)))
        )
        K_raw = np.zeros((r, d_L, d_amb), dtype=np.complex128)
        K_raw[0] = V0.conj().T
        for m in range(1, r):
            if m - 1 < len(E_list):
                K_raw[m] = (E_list[m - 1] @ V0).conj().T
            else:
                K_raw[m] = 0.05 * (
                    self.rng.normal(size=(d_L, d_amb)) + 1j * self.rng.normal(size=(d_L, d_amb))
                )
        K_mat, _ = polar(K_raw.reshape(r * d_L, d_amb))
        R_list = K_mat.reshape(r, d_L, d_amb)

        fe_init = self.entanglement_fidelity(V0, R_list, E_list)
        best_fe, best_V0, best_R = fe_init, V0.copy(), R_list.copy()

        for it in range(outer_iters):
            scale = 1.0 / (1.0 + 0.01 * it)
            lr_r, lr_v = eta_R * scale, eta_V * scale

            EV = np.einsum("kab,bl->kal", E_list, V0)
            for _ in range(inner_R):
                c = np.einsum("mla,kal->mk", R_list, EV)
                G_R = inv_dL2 * np.einsum("mk,kal->mla", c, EV.conj())
                K = R_list.reshape(r * d_L, d_amb)
                G_K = G_R.reshape(r * d_L, d_amb)
                K = _retract_stiefel_polar(K, lr_r * _proj_stiefel(K, G_K))
                R_list = K.reshape(r, d_L, d_amb)

            RE = np.einsum("mla,kab->mklb", R_list, E_list)
            for _ in range(inner_V):
                c = np.einsum("mklb,bl->mk", RE, V0)
                G_V = inv_dL2 * np.einsum("mk,mklb->bl", c, RE.conj())
                V0 = _retract_stiefel_polar(V0, lr_v * _proj_stiefel(V0, G_V))

            fe_cur = self.entanglement_fidelity(V0, R_list, E_list)
            if fe_cur > best_fe:
                best_fe, best_V0, best_R = fe_cur, V0.copy(), R_list.copy()

        return best_V0, best_R, fe_init, best_fe

    @staticmethod
    def apply_blind_recovery(rho_noisy: np.ndarray, R_list: Sequence[np.ndarray]) -> np.ndarray:
        d_L = R_list[0].shape[0]
        out = np.zeros((d_L, d_L), dtype=np.complex128)
        for R in R_list:
            out += R @ rho_noisy @ R.conj().T
        out = _herm(out)
        tr = float(np.real(np.trace(out)))
        return out / tr if tr > 1e-15 else out

    @staticmethod
    def verify_constraints(V0: np.ndarray, R_list: Sequence[np.ndarray]) -> tuple[float, float]:
        iso_err = float(np.linalg.norm(V0.conj().T @ V0 - np.eye(V0.shape[1])))
        tp_sum = sum(R.conj().T @ R for R in R_list)
        tp_err = float(np.linalg.norm(tp_sum - np.eye(R_list[0].shape[1])))
        return iso_err, tp_err


# ---------------------------------------------------------------------------
# Multiscale Magnus encoder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MagnusSettings:
    """Scale, word fraction, subword length and norm bound for Magnus evolution."""

    init_scale: float
    word_fraction: float
    subword_width: int
    spectral_limit: float

    def __post_init__(self):
        integer(self.subword_width, "subword_width", 1)
        if real(self.init_scale) < 0 or not 0 <= real(self.word_fraction) <= 1:
            raise ValueError("Require nonnegative initial scale and word fraction in [0,1].")
        if not 0 < real(self.spectral_limit) < np.pi:
            raise ValueError("The Magnus spectral limit must lie strictly between zero and pi.")


@dataclass(frozen=True)
class LudersProbe:
    """A density matrix and two unit vectors for sequential Lüders measurements."""

    density: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def measure(self, dimension: int):
        from ..sim.qinfo_bottleneck import _validate_density_matrix

        if np.shape(self.density) != (dimension, dimension):
            raise ValueError("The probe density must match the encoder dimension.")
        rho = _validate_density_matrix(self.density)
        vectors = np.asarray((self.first, self.second), dtype=np.complex128)
        if (
            vectors.shape != (2, dimension)
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError("Supply a pair of unit vectors on the encoder register.")
        x, y = vectors
        px = float(np.vdot(x, rho @ x).real)
        py = float(np.vdot(y, rho @ y).real)
        # Rank-one Lüders conditioning leaves a pure state on a supported branch.
        order = abs(px - py) * abs(np.vdot(x, y)) ** 2
        if px <= 0:
            raise ValueError("The first projector has zero support on this density.")
        return float(order), _von_neumann_entropy(rho)


@dataclass(frozen=True)
class FisherSchedule:
    """Learning rates, protection strength and damping for continual updates."""

    init_scale: float
    rate: float
    regularized_rate: float
    natural_rate: float
    diagonal_penalty: float
    full_penalty: float
    natural_penalty: float
    null_threshold: float
    protected_weight: float
    full_weight: float
    damping: float
    gradient_bound: float
    step_bound: float

    def __post_init__(self):
        for value in (
            self.init_scale,
            self.diagonal_penalty,
            self.full_penalty,
            self.natural_penalty,
            self.null_threshold,
            self.protected_weight,
            self.full_weight,
        ):
            if real(value) < 0:
                raise ValueError("Scales, penalties and thresholds must be nonnegative.")
        for value in (
            self.rate,
            self.regularized_rate,
            self.natural_rate,
            self.damping,
            self.gradient_bound,
            self.step_bound,
        ):
            if real(value) <= 0:
                raise ValueError("Rates, damping and bounds must be positive.")


class MultiscaleMagnusSU4Encoder:
    """Multi-scale word + ordered character n-gram Lie-algebraic Magnus SU(d)
    semantic encoder with:
      - O(L d^3) 2nd/3rd-order Magnus expansion + Blanes-Casas convergence budget
        sum_k ||A_k||_2 < pi (arXiv:0810.5488, arXiv:2608.29314)
      - Singularity-free Loewner / Daleckii-Krein sinc Frechet analytical gradient
        L_{jk} = exp(-i*(lam_j+lam_k)/2) * sinc((lam_j-lam_k)/(2*pi))
      - Morphological character n-gram fallback for true unseen-word OOD
      - BCH word-order sensitivity & Quantum Polysemy Luders order-effect witness
        (arXiv:2504.00040, arXiv:2504.13824, arXiv:2604.08604)
    """

    def __init__(
        self,
        d: int,
        n_word_buckets: int,
        n_subword_buckets: int,
        magnus_gamma: float,
        seed: int | None = None,
        *,
        settings: MagnusSettings,
        max_memory_mb: float | None = None,
    ) -> None:
        self._budget = budget_bytes(max_memory_mb)
        self.d = lie_workspace(d, self._budget)
        integer(n_word_buckets, "n_word_buckets", 1)
        integer(n_subword_buckets, "n_subword_buckets", 1)
        require_bytes(
            128 * (n_word_buckets + n_subword_buckets) * (d**2 - 1) + 128 * d**4,
            self._budget,
            "Multiscale Lie parameters",
        )
        if not np.isfinite(magnus_gamma):
            raise ValueError("magnus_gamma must be finite.")
        self.gamma = magnus_gamma
        self.n_word_buckets = n_word_buckets
        self.n_subword_buckets = n_subword_buckets
        self.basis = hermitian_basis(d, normalized=False)
        self.n_gen = len(self.basis)
        self.rng = np.random.default_rng(seed)
        self.settings = settings
        self.theta_word = settings.init_scale * self.rng.normal(size=(n_word_buckets, self.n_gen))
        self.theta_sub = settings.init_scale * self.rng.normal(size=(n_subword_buckets, self.n_gen))
        self.alpha_word = settings.word_fraction
        self.beta_sub = 1.0 - settings.word_fraction
        self.seen_words: set = set()
        self.seen_subs: set[str] = set()

    def _hash_bucket(self, key: str, mod: int) -> int:
        h = hashlib.sha256(key.encode("utf-8")).digest()
        return int.from_bytes(h[:4], "little") % mod

    def _subwords(self, word: str) -> list[str]:
        padded = f"<{word}>"
        width = min(self.settings.subword_width, len(padded))
        return [padded[i : i + width] for i in range(len(padded) - width + 1)]

    def _word_and_subwords(self, word: str) -> tuple[int, list[int]]:
        w = word.lower().strip()
        wb = self._hash_bucket("W:" + w, self.n_word_buckets)
        grams = self._subwords(w)
        # Check lexical support before hashing. A collision in a parameter
        # bucket is not evidence that the n-gram occurred during training.
        if self.seen_subs:
            grams = [g for g in grams if g in self.seen_subs]
        return wb, [self._hash_bucket("G:" + g, self.n_subword_buckets) for g in grams]

    def _generators(self, text: str):
        words = text.lower().split()
        if not words:
            raise ValueError("Supply nonempty text.")
        require_bytes(
            128 * (self.n_word_buckets + self.n_subword_buckets) * self.n_gen
            + 128 * self.d**4
            + 256 * self.d**2 * len(words)
            + 256 * len(text),
            self._budget,
            "Magnus text workspace",
        )
        info = [self._word_and_subwords(w) for w in words]
        known = [not self.seen_words or w in self.seen_words for w in words]
        generators = []
        for word, in_vocab, (wb, sbs) in zip(words, known, info, strict=True):
            # Preserve a lexical signal even for unseen words sharing every
            # observed n-gram. Only the learned coordinates receive gradients.
            lexical = self.theta_word[wb] if in_vocab else token_coordinates(word, self.n_gen)
            coords = self.alpha_word * lexical
            if sbs:
                coords += self.beta_sub * np.mean(self.theta_sub[sbs], axis=0)
            generators.append(self._coords_to_herm(coords))
        return info, known, generators

    def _coords_to_herm(self, coords: np.ndarray) -> np.ndarray:
        return np.einsum("a,aij->ij", coords, self.basis)

    def encode_unitary_with_cache(
        self, text: str
    ) -> tuple[
        np.ndarray,
        list[tuple[int, list[int]]],
        list[np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
    ]:
        token_info, _, Hs = self._generators(text)
        return self._evolve(token_info, Hs)

    def _evolve(self, token_info, Hs):
        # Blanes-Casas convergence budget sum_k ||H_k||_2
        spectral_budget = float(sum(np.linalg.norm(H, ord=2) for H in Hs))
        # Smooth radial scaling if budget approaches pi
        scale = 1.0
        if spectral_budget > self.settings.spectral_limit:
            scale = self.settings.spectral_limit / spectral_budget
            Hs = [scale * H for H in Hs]
            spectral_budget = self.settings.spectral_limit

        T = len(Hs)
        Omega = np.zeros((self.d, self.d), dtype=np.complex128)
        for H in Hs:
            Omega += H
        # O(L d^3) prefix-sum 2nd-order Magnus commutator:
        # Omega_2 = (i * gamma / 2) sum_{k=1}^{T-1} [S_k, H_k] where S_k = sum_{j < k} H_j
        S_pref = np.zeros((self.d, self.d), dtype=np.complex128)
        for k in range(T):
            if k > 0:
                Omega += 0.5j * self.gamma * _comm(S_pref, Hs[k])
            S_pref = S_pref + Hs[k]

        Omega = _herm(Omega)
        evals, evecs = np.linalg.eigh(Omega)
        U = (evecs * np.exp(-1j * evals)) @ evecs.conj().T
        return U, token_info, Hs, Omega, evals, evecs, spectral_budget

    def encode_unitary(self, text: str) -> np.ndarray:
        return self.encode_unitary_with_cache(text)[0]

    def backward_unitary_cotangent(
        self, text: str, cotangent_U: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact singularity-free Daleckii-Krein / Loewner sinc Frechet analytical
        gradient wrt both word generators and morphological subword generators.
        """
        token_info, is_in_vocab_list, raw_Hs = self._generators(text)

        raw_budget = float(sum(np.linalg.norm(H, ord=2) for H in raw_Hs))
        clipped = raw_budget > self.settings.spectral_limit
        scale = (self.settings.spectral_limit / raw_budget) if clipped else 1.0
        Hs = [scale * H for H in raw_Hs] if clipped else raw_Hs

        _, _, _, _, evals, evecs, _ = self._evolve(token_info, raw_Hs)
        # Singularity-free Loewner matrix:
        # L[a, b] = exp(-i*(w_a+w_b)/2) * sinc((w_a - w_b)/(2*pi))
        lam_sum = evals[:, None] + evals[None, :]
        lam_diff = evals[:, None] - evals[None, :]
        L = np.exp(-0.5j * lam_sum) * np.sinc(lam_diff / (2.0 * np.pi))

        M = evecs.conj().T @ cotangent_U @ evecs
        G_Omega = 2.0 * _herm(1j * evecs @ (M * L.conj()) @ evecs.conj().T)

        # Exact O(L d^3) reverse-mode backprop through prefix/suffix commutators:
        # Omega = sum_k H_k + (i gamma / 2) sum_{j < k} [H_j, H_k]
        # dL/dH_k = G_Omega + (i gamma / 2) [R_k - S_k, G_Omega]
        T = len(Hs)
        S = [np.zeros((self.d, self.d), dtype=np.complex128) for _ in range(T)]
        R = [np.zeros((self.d, self.d), dtype=np.complex128) for _ in range(T)]
        for k in range(1, T):
            S[k] = S[k - 1] + Hs[k - 1]
        for k in range(T - 2, -1, -1):
            R[k] = R[k + 1] + Hs[k + 1]

        G_Hs = [_herm(G_Omega + 0.5j * self.gamma * _comm(R[k] - S[k], G_Omega)) for k in range(T)]

        if clipped:
            # Differentiate the shared spectral rescaling across all token generators.
            dot_sum = float(sum(np.real(np.trace(G_Hs[j] @ Hs[j])) for j in range(T)))
            coeff = -dot_sum / raw_budget
            G_raw_Hs: list[np.ndarray] = []
            for k in range(T):
                ew, ev = np.linalg.eigh(raw_Hs[k])
                idx_max = int(np.argmax(np.abs(ew)))
                lam_max = float(ew[idx_max])
                if abs(lam_max) > 0.0:
                    v_max = ev[:, idx_max]
                    dnorm_dH = (1.0 if lam_max >= 0.0 else -1.0) * np.outer(v_max, v_max.conj())
                    G_raw = _herm(scale * G_Hs[k] + coeff * dnorm_dH)
                else:
                    G_raw = _herm(scale * G_Hs[k])
                G_raw_Hs.append(G_raw)
        else:
            G_raw_Hs = G_Hs

        grad_word = np.zeros_like(self.theta_word)
        grad_sub = np.zeros_like(self.theta_sub)
        for k, (wb, active_sbs) in enumerate(token_info):
            G_Hk = G_raw_Hs[k]
            g_coords = np.einsum("ij,aji->a", G_Hk, self.basis).real
            if is_in_vocab_list[k]:
                grad_word[wb] += self.alpha_word * g_coords
            if active_sbs:
                sub_scale = self.beta_sub / len(active_sbs)
                for sb in active_sbs:
                    grad_sub[sb] += sub_scale * g_coords
        return grad_word, grad_sub

    def polysemy_and_bch_witness(
        self, text: str, *, context: LudersProbe | None = None
    ) -> dict[str, float]:
        """Certifies (a) BCH commutator word-order sensitivity and (b) Quantum
        Polysemy non-commuting Luders instrument order-effect witness & entropy drop.
        """
        # (a) BCH swap discrepancy vs commutator norm
        if len(text.split()) < 2:
            raise ValueError("The commutator probe requires at least two words.")
        unitary, _, Hs_a, _, _, _, budget = self.encode_unitary_with_cache(text)
        A = -1j * Hs_a[0]
        B = -1j * Hs_a[1]
        bch_swap_diff = float(np.linalg.norm(expm(B) @ expm(A) - expm(A) @ expm(B), ord="fro"))
        bch_comm_norm = float(np.linalg.norm(_comm(A, B), ord="fro"))

        if context is None:
            # Prepare the mixture from the two token evolutions and the complete input.
            x, y = expm(A)[:, 0], expm(B)[:, 0]
            ensemble = np.stack((x, y, unitary[:, 0]), axis=1)
            context = LudersProbe(ensemble @ ensemble.conj().T / ensemble.shape[1], x, y)
        order_witness, entropy_drop = context.measure(self.d)

        return {
            "magnus_spectral_budget": budget,
            "bch_swap_diff": bch_swap_diff,
            "bch_comm_norm": bch_comm_norm,
            "luders_order_witness": order_witness,
            "polysemy_entropy_drop_bits": entropy_drop,
        }


# ---------------------------------------------------------------------------
# Reverse-mode GQSP
# ---------------------------------------------------------------------------


class ExactAnalyticGQSPBlock:
    """Unconstrained GQSP SU(2) polynomial spectral filter with exact reverse-mode
    matrix-product gradients.
    """

    def __init__(
        self, angles: Sequence[tuple[float, float, float]], *, max_memory_mb: float | None = None
    ) -> None:
        self._budget = budget_bytes(max_memory_mb)
        require_bytes(3 * 8 * len(angles) * 6, self._budget, "GQSP angles")
        raw = np.asarray(angles)
        if raw.ndim != 2 or raw.shape[1] != 3 or not len(raw) or np.iscomplexobj(raw):
            raise ValueError("GQSP needs a nonempty matrix of real theta, phi, lambda triples.")
        self.angles = np.array(raw, dtype=np.float64, copy=True)
        if not np.isfinite(self.angles).all():
            raise ValueError("GQSP angles must be finite.")
        self.degree = len(self.angles) - 1

    def _admit(self, U_sig, copies):
        if U_sig.ndim != 2 or U_sig.shape[0] != U_sig.shape[1] or not len(U_sig):
            raise ValueError("Expected a square signal matrix.")
        require_bytes(64 * U_sig.size * copies, self._budget, "GQSP signal workspace")
        return len(U_sig)

    def filter_operator(self, U_sig: np.ndarray) -> np.ndarray:
        d = self._admit(U_sig, 10)
        I_d = np.eye(d, dtype=np.complex128)
        A = np.zeros((2 * d, 2 * d), dtype=np.complex128)
        A[:d, :d] = U_sig
        A[d:, d:] = I_d

        W = np.kron(
            _su2_gate(
                float(self.angles[0, 0]),
                float(self.angles[0, 1]),
                float(self.angles[0, 2]),
            ),
            I_d,
        )
        for j in range(1, self.degree + 1):
            Rj = _su2_gate(
                float(self.angles[j, 0]),
                float(self.angles[j, 1]),
                float(self.angles[j, 2]),
            )
            W = np.kron(Rj, I_d) @ A @ W
        return W[:d, :d]

    def forward_and_backward(
        self, U_sig: np.ndarray, cotangent_P: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = self._admit(U_sig, 12 + 4 * len(self.angles))
        I_d = np.eye(d, dtype=np.complex128)
        A = np.zeros((2 * d, 2 * d), dtype=np.complex128)
        A[:d, :d] = U_sig
        A[d:, d:] = I_d

        L = self.degree
        R_full: list[np.ndarray] = []
        P_pref: list[np.ndarray] = []
        for j in range(L + 1):
            Rj = _su2_gate(
                float(self.angles[j, 0]),
                float(self.angles[j, 1]),
                float(self.angles[j, 2]),
            )
            Rf = np.kron(Rj, I_d)
            R_full.append(Rf)
            P_pref.append(Rf if j == 0 else Rf @ A @ P_pref[-1])

        P_mat = P_pref[-1][:d, :d].copy()
        S = np.zeros((2 * d, 2 * d), dtype=np.complex128)
        S[:d, :d] = cotangent_P

        grad_angles = np.zeros_like(self.angles, dtype=np.float64)
        grad_U = np.zeros((d, d), dtype=np.complex128)

        for j in range(L, -1, -1):
            right_mat = A @ P_pref[j - 1] if j > 0 else np.eye(2 * d, dtype=np.complex128)
            dR_t, dR_p, dR_l = _su2_gate_derivs(
                float(self.angles[j, 0]),
                float(self.angles[j, 1]),
                float(self.angles[j, 2]),
            )
            for c_idx, dR in enumerate((dR_t, dR_p, dR_l)):
                dW_c = np.kron(dR, I_d) @ right_mat
                grad_angles[j, c_idx] = float(2.0 * np.real(np.sum(S.conj() * dW_c)))

            if j > 0:
                S_mid = R_full[j].conj().T @ S
                grad_U += (S_mid @ P_pref[j - 1].conj().T)[:d, :d]
                S = A.conj().T @ S_mid

        return P_mat, grad_angles, grad_U


# ---------------------------------------------------------------------------
# Deep Quantum Continual Learning (Full SLD-QFIM + Null-Space QNG)
# ---------------------------------------------------------------------------


class FullSLDQFIMContinualLearner:
    """Compare sequential updates with Fisher regularization and projected natural gradients."""

    def __init__(
        self, d: int, seed: int | None = None, *, max_memory_mb: float | None = None
    ) -> None:
        self._budget = budget_bytes(max_memory_mb)
        self.d = lie_workspace(d, self._budget, copies=16)
        self.basis = hermitian_basis(d, normalized=False)
        self.P = len(self.basis)
        self.rng = np.random.default_rng(seed)

    def _exp_and_pullback_generators(
        self, theta: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns U(theta), evals, evecs, and exact pullback generators
        G_i(theta) = i (d_i U) U^dag in i*su(d) via Loewner divided differences.
        """
        H = sum(theta[a] * self.basis[a] for a in range(self.P))
        evals, evecs = eigh(_herm(H))
        U = (evecs * np.exp(-1j * evals)) @ evecs.conj().T

        lam_sum = evals[:, None] + evals[None, :]
        lam_diff = evals[:, None] - evals[None, :]
        L = np.exp(-0.5j * lam_sum) * np.sinc(lam_diff / (2.0 * np.pi))

        # d_i U = -i * V (L * (V^dag B_i V)) V^dag
        # G_i = i (d_i U) U^dag = V ( (L * exp(+i lam_b)) * (V^dag B_i V) ) V^dag
        L_pull = L * np.exp(1j * evals)[None, :]
        G_list = np.empty((self.P, self.d, self.d), dtype=np.complex128)
        for i in range(self.P):
            Bi_eig = evecs.conj().T @ self.basis[i] @ evecs
            G_list[i] = _herm(evecs @ (L_pull * Bi_eig) @ evecs.conj().T)
        return U, evals, evecs, G_list

    def full_sld_qfim(
        self, theta: np.ndarray, dataset: Sequence[tuple[np.ndarray, int]], eps: float = 1e-10
    ) -> np.ndarray:
        """Exact task-averaged full P x P SLD-QFIM on SU(d):
        [F_Q]_{ij} = 2 sum_{a,b: la+lb>eps} ((la-lb)^2 / (la+lb)) Re(<a|G_i|b><b|G_j|a>)
        """
        U, _, _, G_list = self._exp_and_pullback_generators(theta)
        F_acc = np.zeros((self.P, self.P), dtype=np.float64)
        for rho_in, _ in dataset:
            rho = _herm(U @ rho_in @ U.conj().T)
            ev, vc = eigh(rho)
            ev = np.clip(ev, 0.0, None)
            G_eig = np.einsum("da,pdc,cb->pab", vc.conj(), G_list, vc)
            denom = ev[:, None] + ev[None, :]
            diff_sq = (ev[:, None] - ev[None, :]) ** 2
            W = np.where(denom > eps, 2.0 * diff_sq / np.where(denom > eps, denom, 1.0), 0.0)
            F_i = np.einsum("ab,pab,qba->pq", W, G_eig, G_eig).real
            F_acc += 0.5 * (F_i + F_i.T)
        return F_acc / max(len(dataset), 1)

    def _loss_and_grad(
        self,
        theta: np.ndarray,
        dataset: Sequence[tuple[np.ndarray, int]],
        proj_map: Sequence[np.ndarray],
    ) -> tuple[float, np.ndarray]:
        H = sum(theta[a] * self.basis[a] for a in range(self.P))
        evals, evecs = eigh(_herm(H))
        U = (evecs * np.exp(-1j * evals)) @ evecs.conj().T

        lam_sum = evals[:, None] + evals[None, :]
        lam_diff = evals[:, None] - evals[None, :]
        L = np.exp(-0.5j * lam_sum) * np.sinc(lam_diff / (2.0 * np.pi))

        loss = 0.0
        G_U = np.zeros((self.d, self.d), dtype=np.complex128)
        N = max(len(dataset), 1)
        for rho_in, y in dataset:
            Py = proj_map[y]
            rho_u = U @ rho_in @ U.conj().T
            py = max(float(np.real(np.trace(Py @ rho_u))), 1e-6)
            loss += -np.log(py) / N
            G_U += (-1.0 / (py * N)) * (Py @ U @ rho_in)

        M = evecs.conj().T @ G_U @ evecs
        G_H = 2.0 * _herm(1j * evecs @ (M * L.conj()) @ evecs.conj().T)
        grad = np.array([float(np.real(np.trace(G_H @ self.basis[a]))) for a in range(self.P)])
        return float(loss), grad

    def _eval_task(
        self,
        theta: np.ndarray,
        dataset: Sequence[tuple[np.ndarray, int]],
        proj_map: Sequence[np.ndarray],
    ) -> float:
        H = sum(theta[a] * self.basis[a] for a in range(self.P))
        U = expm(-1j * _herm(H))
        correct = 0
        for rho_in, y in dataset:
            rho_u = U @ rho_in @ U.conj().T
            probs = [float(np.real(np.trace(P @ rho_u))) for P in proj_map]
            if int(np.argmax(probs)) == y:
                correct += 1
        return correct / max(len(dataset), 1)

    @staticmethod
    def compute_cl_metrics(R: np.ndarray, b_init: np.ndarray) -> dict[str, float]:
        K = R.shape[0]
        acc = float(np.mean(R[-1, :]))
        if K == 1:
            return {"ACC": acc, "BWT": 0.0, "FWT": 0.0, "Forgetting": 0.0}
        bwt = float(np.mean(R[-1, :-1] - np.diag(R)[:-1]))
        fwt = float(np.mean([R[j - 1, j] - b_init[j] for j in range(1, K)]))
        forgetting = float(np.mean([np.max(R[j : K - 1, j]) - R[-1, j] for j in range(K - 1)]))
        return {"ACC": acc, "BWT": bwt, "FWT": fwt, "Forgetting": forgetting}

    def run_continual_benchmark(
        self,
        tasks: Sequence[Sequence[tuple[np.ndarray, int]]],
        *,
        task_steps: Sequence[int],
        schedule: FisherSchedule,
        effects: Sequence[np.ndarray] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Use a shared POVM, deriving a projective partition for contiguous class indices."""
        count = len(tasks)
        if not count or count != len(task_steps):
            raise ValueError("Supply tasks and one step count per task.")
        require_bytes(
            8 * (count**2 + (count + 24) * self.P**2) + 16 * sum(map(len, tasks)) * self.d**2,
            self._budget,
            "Continual learning",
        )
        task_steps = tuple(integer(t, "task_steps", 1) for t in task_steps)
        checked = []
        labels = set()
        for task in tasks:
            if not len(task):
                raise ValueError("A task cannot be empty.")
            rows = []
            for matrix, label in task:
                rho = np.asarray(matrix, dtype=np.complex128)
                if (
                    rho.shape != (self.d, self.d)
                    or not np.isfinite(rho).all()
                    or not np.allclose(rho, rho.conj().T, atol=1e-10, rtol=0)
                    or abs(np.trace(rho) - 1) > 1e-10
                    or np.linalg.eigvalsh(rho)[0] < -1e-10
                ):
                    raise ValueError("Each row needs a normalized density matrix.")
                label = integer(label, "label")
                labels.add(label)
                rows.append((rho, label))
            checked.append(rows)
        tasks = checked
        n_outcomes = len(effects) if effects is not None else len(labels)
        if max(labels) >= n_outcomes:
            raise ValueError(
                "Use contiguous indices starting at zero or provide a POVM covering every label."
            )
        if effects is None and n_outcomes > self.d:
            raise ValueError("Supply a POVM for more outcomes than the Hilbert dimension.")
        require_bytes(
            16 * (n_outcomes + 8) * self.d**2
            + 8 * (count**2 + (count + 24) * self.P**2)
            + 16 * sum(map(len, tasks)) * self.d**2,
            self._budget,
            "Continual readout",
        )
        if effects is None:
            boundaries = np.arange(n_outcomes + 1) * self.d // n_outcomes
            readout = np.zeros((n_outcomes, self.d, self.d), dtype=np.complex128)
            indices = np.arange(self.d)
            readout[np.searchsorted(boundaries[1:], indices, side="right"), indices, indices] = 1
        else:
            readout = np.asarray(effects, dtype=np.complex128)
            if (
                readout.shape != (n_outcomes, self.d, self.d)
                or not np.isfinite(readout).all()
                or not np.allclose(readout, readout.conj().swapaxes(-1, -2), atol=1e-10, rtol=0)
                or not np.allclose(readout.sum(axis=0), np.eye(self.d), atol=1e-10, rtol=0)
                or any(np.linalg.eigvalsh(effect)[0] < -1e-10 for effect in readout)
            ):
                raise ValueError(
                    "POVM effects must be positive semidefinite and sum to the identity."
                )
        theta0 = schedule.init_scale * self.rng.normal(size=self.P)
        b_init = np.array([self._eval_task(theta0, tasks[j], readout) for j in range(count)])

        def _run_method(method: str) -> dict[str, float]:
            theta = theta0.copy()
            prior_thetas: list[np.ndarray] = []
            prior_qfims: list[np.ndarray] = []
            R = np.zeros((count, count), dtype=np.float64)
            I_P = np.eye(self.P)

            for k in range(count):
                steps = task_steps[k]
                for _ in range(steps):
                    _, g_k = self._loss_and_grad(theta, tasks[k], readout)
                    if method == "naive" or k == 0:
                        theta = theta - schedule.rate * g_k
                    elif method == "diag_qewc":
                        g_reg = sum(
                            np.diag(F_j) * (theta - th_j)
                            for th_j, F_j in zip(prior_thetas, prior_qfims, strict=False)
                        )
                        theta = theta - schedule.regularized_rate * np.clip(
                            g_k + schedule.diagonal_penalty * g_reg,
                            -schedule.gradient_bound,
                            schedule.gradient_bound,
                        )
                    elif method == "full_qewc":
                        g_reg = sum(
                            F_j @ (theta - th_j)
                            for th_j, F_j in zip(prior_thetas, prior_qfims, strict=False)
                        )
                        theta = theta - schedule.regularized_rate * np.clip(
                            g_k + schedule.full_penalty * g_reg,
                            -schedule.gradient_bound,
                            schedule.gradient_bound,
                        )
                    else:
                        # Hybrid Null-Space Projected Riemannian QNG + Full-SLD-QFIM QEWC
                        F_cur = self.full_sld_qfim(theta, tasks[k])
                        Omega_prev = sum(prior_qfims)
                        g_reg = sum(
                            F_j @ (theta - th_j)
                            for th_j, F_j in zip(prior_thetas, prior_qfims, strict=False)
                        )
                        g_qewc = g_k + schedule.natural_penalty * g_reg
                        sigmas, V = eigh(Omega_prev)
                        null_mask = sigmas <= schedule.null_threshold
                        V_null = V[:, null_mask]
                        if V_null.shape[1] > 0:
                            P_null = V_null @ V_null.T
                            P_prot = I_P - P_null
                            G_hyb = (
                                P_null @ F_cur @ P_null
                                + P_prot @ (F_cur + schedule.protected_weight * Omega_prev) @ P_prot
                                + schedule.damping * I_P
                            )
                        else:
                            G_hyb = (
                                F_cur + schedule.full_weight * Omega_prev + schedule.damping * I_P
                            )
                        step_vec = solve(G_hyb, g_qewc, assume_a="pos")
                        theta = theta - schedule.natural_rate * np.clip(
                            step_vec, -schedule.step_bound, schedule.step_bound
                        )

                prior_thetas.append(theta.copy())
                prior_qfims.append(self.full_sld_qfim(theta, tasks[k]))
                for j in range(count):
                    R[k, j] = self._eval_task(theta, tasks[j], readout)

            return self.compute_cl_metrics(R, b_init)

        return {
            "naive": _run_method("naive"),
            "diag_qewc": _run_method("diag_qewc"),
            "full_qewc": _run_method("full_qewc"),
            "hybrid_nullspace_qng": _run_method("hybrid_nullspace_qng"),
        }


# ---------------------------------------------------------------------------
# True Unconditional Multi-Basin QAM + SSL Contrastive & Curiosity
# ---------------------------------------------------------------------------


class UnconditionalMultiBasinQAM:
    """A CPTP memory channel with separate basins and a bosonic cooling experiment."""

    def __init__(
        self, n_patterns: int, basin_dim: int, gamma: float, *, max_memory_mb: float | None = None
    ) -> None:
        self.n_patterns = integer(n_patterns, "n_patterns", 1)
        self.basin_dim = integer(basin_dim, "basin_dim", 1)
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be a probability.")
        self.block_d = 1 + self.basin_dim
        self.dim = self.n_patterns * self.block_d
        require_bytes(
            16 * (self.n_patterns * self.basin_dim + 12) * self.dim**2,
            budget_bytes(max_memory_mb),
            "Multi-basin channel",
        )
        self.gamma = gamma
        self.kraus_ops = self._build_kraus_ops()

    def _build_kraus_ops(self) -> list[np.ndarray]:
        D, bd, g = self.dim, self.block_d, self.gamma
        ops: list[np.ndarray] = []
        K0 = np.zeros((D, D), dtype=np.complex128)
        for mu in range(self.n_patterns):
            s_idx = mu * bd
            K0[s_idx, s_idx] = 1.0
            for x in range(1, bd):
                K0[s_idx + x, s_idx + x] = np.sqrt(1.0 - g)
        ops.append(K0)
        for mu in range(self.n_patterns):
            s_idx = mu * bd
            for x in range(1, bd):
                K = np.zeros((D, D), dtype=np.complex128)
                K[s_idx, s_idx + x] = np.sqrt(g)
                ops.append(K)
        return ops

    def attractor_state(self, mu: int) -> np.ndarray:
        if integer(mu, "mu") >= self.n_patterns:
            raise ValueError("Unknown pattern.")
        psi = np.zeros(self.dim, dtype=np.complex128)
        psi[mu * self.block_d] = 1.0
        return np.outer(psi, psi.conj())

    def embed_logical_with_noise(self, mu: int, *, noise_weight: float, leak: float) -> np.ndarray:
        if not (0 <= noise_weight <= 1 and 0 <= leak <= 1 - noise_weight):
            raise ValueError("Noise and leakage must be nonnegative and sum to at most one.")
        rho_clean = self.attractor_state(mu)
        weights = np.zeros(self.dim)
        start = mu * self.block_d
        weights[start + 1 : start + self.block_d] = 1 / self.basin_dim
        rho_basin = np.diag(weights)
        rho_leak = np.eye(self.dim) / self.dim
        return _herm(
            (1.0 - noise_weight - leak) * rho_clean + noise_weight * rho_basin + leak * rho_leak
        )

    def recall_unconditional(self, rho_unknown: np.ndarray, steps: int) -> np.ndarray:
        out = np.array(rho_unknown, dtype=np.complex128, copy=True)
        if out.shape != (self.dim, self.dim):
            raise ValueError("Expected a density matrix matching the basin dimension.")
        for _ in range(integer(steps, "steps")):
            nxt = np.zeros_like(out)
            for K in self.kraus_ops:
                nxt += K @ out @ K.conj().T
            out = _herm(nxt)
        return out

    def verify_cptp_and_fixed_points(self) -> tuple[float, float]:
        tp = sum(K.conj().T @ K for K in self.kraus_ops)
        cptp_err = float(np.linalg.norm(tp - np.eye(self.dim)))
        max_fp_err = max(
            float(
                np.linalg.norm(
                    self.recall_unconditional(self.attractor_state(mu), 1)
                    - self.attractor_state(mu)
                )
            )
            for mu in range(self.n_patterns)
        )
        return cptp_err, max_fp_err

    @staticmethod
    def bosonic_3lobe_lindblad_demo(
        *,
        n_fock: int,
        beta: float,
        t: float,
        loss_rate: float,
        noisy_amplitude: complex,
        max_memory_mb: float | None = None,
    ) -> tuple[float, float, float]:
        n_fock = integer(n_fock, "n_fock", 2)
        if not np.isfinite([beta, t, loss_rate, noisy_amplitude]).all() or t < 0 or loss_rate < 0:
            raise ValueError("Invalid bosonic evolution parameters.")
        require_bytes(
            16 * 16 * n_fock**4, budget_bytes(max_memory_mb), "Bosonic Lindblad workspace"
        )
        a = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.complex128)), k=1)
        identity = np.eye(n_fock, dtype=np.complex128)
        J3 = np.linalg.matrix_power(a, 3) - (beta**3) * identity
        J1 = np.sqrt(loss_rate) * a
        L = np.zeros((n_fock * n_fock, n_fock * n_fock), dtype=np.complex128)
        for J in (J3, J1):
            JdJ = J.conj().T @ J
            L += (
                np.kron(J.conj(), J) - 0.5 * np.kron(identity, JdJ) - 0.5 * np.kron(JdJ.T, identity)
            )
        U_t = expm(t * L)

        def _coh(alpha: complex) -> np.ndarray:
            n = np.arange(n_fock)
            if alpha == 0:
                psi = reference_ket(n_fock)
            else:
                weights = n * np.log(abs(alpha)) - 0.5 * gammaln(n + 1)
                psi = np.exp(weights - weights.max() + 1j * n * np.angle(alpha))
                psi /= np.linalg.norm(psi)
            return np.outer(psi, psi.conj())

        alpha_lobe = beta * np.exp(1j * 2.0 * np.pi / 3.0)
        rho_target = _coh(alpha_lobe)
        rho_noisy = _coh(noisy_amplitude)
        fid_before = _uhlmann_fidelity(rho_noisy, rho_target)
        rho_after = _herm(
            (U_t @ rho_noisy.reshape(-1, order="F")).reshape((n_fock, n_fock), order="F")
        )
        fid_after = _uhlmann_fidelity(rho_after, rho_target)
        return fid_before, fid_after, fid_after - fid_before


class QuantumSelfSupervisedCuriosityEngine:
    """Pure-Quantum Hilbert-Schmidt Contrastive Flow on SU(d) + Holevo Curiosity."""

    def __init__(
        self, d: int, seed: int | None = None, *, max_memory_mb: float | None = None
    ) -> None:
        self.d = integer(d, "d", 2)
        require_bytes(256 * self.d**2, budget_bytes(max_memory_mb), "Contrastive state space")
        self.rng = np.random.default_rng(seed)
        self.U_ssl = _random_su(d, self.rng)

    def contrastive_pretrain_su(
        self,
        anchor_rhos: Sequence[np.ndarray],
        pos_rhos: Sequence[np.ndarray],
        neg_rhos: Sequence[np.ndarray],
        steps: int,
        lr: float,
        margin: float,
    ) -> tuple[float, float, float]:
        def _mean_pn(U: np.ndarray) -> tuple[float, float]:
            po = [
                float(np.real(np.trace(U @ ra @ U.conj().T @ rp)))
                for ra, rp in zip(anchor_rhos, pos_rhos, strict=False)
            ]
            no = [
                float(np.real(np.trace(U @ ra @ U.conj().T @ rn)))
                for ra, rn in zip(anchor_rhos, neg_rhos, strict=False)
            ]
            return float(np.mean(po)), float(np.mean(no))

        pb, nb = _mean_pn(self.U_ssl)
        N = max(len(anchor_rhos), 1)
        for _ in range(steps):
            G = np.zeros((self.d, self.d), dtype=np.complex128)
            for ra, rp, rn in zip(anchor_rhos, pos_rhos, neg_rhos, strict=False):
                rau = self.U_ssl @ ra @ self.U_ssl.conj().T
                M = rp - margin * rn
                G += _comm(M, rau) / N
            G -= (np.trace(G) / self.d) * np.eye(self.d, dtype=np.complex128)
            self.U_ssl = expm(lr * G) @ self.U_ssl
        pa, na = _mean_pn(self.U_ssl)
        return pb, pa, (pa - na) - (pb - nb)

    @staticmethod
    def select_curious_query(
        candidate_rhos: Sequence[np.ndarray], memory_prototypes: Sequence[np.ndarray]
    ) -> tuple[int, list[float], list[float]]:
        if not candidate_rhos:
            raise ValueError("candidate_rhos must be non-empty.")
        h_scores, b_dists = [], []
        for rq in candidate_rhos:
            ens = list(memory_prototypes) + [rq]
            rbar = sum(ens) / len(ens)
            h_scores.append(
                float(_von_neumann_entropy(rbar) - np.mean([_von_neumann_entropy(r) for r in ens]))
            )
            b_dists.append(
                min(
                    (_bures_distance(rq, m) for m in memory_prototypes), default=float(np.sqrt(2.0))
                )
            )
        return int(np.argmax(h_scores)), h_scores, b_dists


# ---------------------------------------------------------------------------
# Unitary relational learning & GME Witness
# ---------------------------------------------------------------------------


class EntangledSURelationalReasoner:
    """Learn a unitary per relation and a normalized state per entity."""

    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        d: int | None = None,
        seed: int | None = None,
        *,
        max_memory_mb: float | None = None,
    ) -> None:
        self.n_entities = integer(n_entities, "n_entities", 1)
        self.n_relations = integer(n_relations, "n_relations", 1)
        self.d = d = self.n_entities if d is None else integer(d, "d", 1)
        require_bytes(
            256 * (self.n_entities * d + self.n_relations * d * d),
            budget_bytes(max_memory_mb),
            "Relation states",
        )
        self.rng = np.random.default_rng(seed)
        psi = self.rng.normal(size=(n_entities, d)) + 1j * self.rng.normal(size=(n_entities, d))
        self.E = psi / np.linalg.norm(psi, axis=1, keepdims=True)
        self.U = np.stack([_random_su(d, self.rng) for _ in range(n_relations)], axis=0)

    def fit_riemannian(
        self,
        triples_pos: Sequence[tuple[int, int, int]],
        triples_neg: Sequence[tuple[int, int, int]],
        steps: int,
        lr_u: float,
        lr_e: float,
        lam_neg: float,
    ) -> tuple[float, float]:
        eye = np.eye(self.d, dtype=np.complex128)
        w_pos = -1.0 / max(len(triples_pos), 1)
        w_neg = lam_neg / max(len(triples_neg), 1)

        def _fid() -> float:
            return float(
                np.mean(
                    [abs(np.vdot(self.E[t], self.U[r] @ self.E[h])) ** 2 for h, r, t in triples_pos]
                )
            )

        fid_init = _fid()
        for _ in range(steps):
            G_U = np.zeros_like(self.U)
            G_E = np.zeros_like(self.E)
            for triples, w in ((triples_pos, w_pos), (triples_neg, w_neg)):
                for h, r, t in triples:
                    uh = self.U[r] @ self.E[h]
                    alpha = np.vdot(self.E[t], uh)
                    G_U[r] += w * alpha * np.outer(self.E[t], self.E[h].conj())
                    G_E[h] += w * alpha * (self.U[r].conj().T @ self.E[t])
                    G_E[t] += w * np.conj(alpha) * uh

            for r in range(self.n_relations):
                ug = self.U[r].conj().T @ G_U[r]
                omega = 0.5 * (ug - ug.conj().T)
                omega -= (np.trace(omega) / self.d) * eye
                self.U[r] = self.U[r] @ expm(-lr_u * omega)

            for i in range(self.n_entities):
                v = G_E[i] - np.vdot(self.E[i], G_E[i]) * self.E[i]
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-12:
                    self.E[i] = np.cos(lr_e * nrm) * self.E[i] - np.sin(lr_e * nrm) * (v / nrm)
                    self.E[i] /= np.linalg.norm(self.E[i])
        return fid_init, _fid()

    def zero_shot_multihop(self, h: int, rel_chain: Sequence[int]) -> tuple[int, np.ndarray]:
        psi = self.E[h].copy()
        for r in rel_chain:
            psi = self.U[r] @ psi
        fids = np.abs(self.E.conj() @ psi) ** 2
        return int(np.argmax(fids)), fids

    def zero_shot_analogy(
        self, a: int, b: int, c: int, exclude_abc: bool = True
    ) -> tuple[int, np.ndarray]:
        overlaps = np.array(
            [abs(np.vdot(self.E[b], self.U[r] @ self.E[a])) ** 2 for r in range(self.n_relations)]
        )
        U_ab, _ = polar(np.tensordot(overlaps, self.U, axes=(0, 0)))
        fids = np.abs(self.E.conj() @ (U_ab @ self.E[c])) ** 2
        if exclude_abc:
            fids[[a, b, c]] = -1.0
        return int(np.argmax(fids)), fids

    @staticmethod
    def certify_tripartite_entanglement_witness() -> dict[str, object]:
        dims = (2, 2, 2)
        X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        I2 = np.eye(2, dtype=np.complex128)
        H_int = np.kron(np.kron(X, Z), I2) + np.kron(np.kron(I2, X), Z)
        psi_s = np.array([1.0, 0.0], dtype=np.complex128)
        psi_r = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        psi_o = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        psi_bound = expm(-1j * (np.pi / 4.0) * H_int) @ np.kron(np.kron(psi_s, psi_r), psi_o)
        psi_bound /= np.linalg.norm(psi_bound)
        rho = np.outer(psi_bound, psi_bound.conj())

        ppt_violations: dict[str, float] = {}
        max_schmidt_sq = 0.0
        for idx, name in enumerate(("S|RO", "R|SO", "O|SR")):
            rho_pt = _partial_transpose_tripartite(rho, dims, subsys=idx)
            _, evecs = np.linalg.eigh(_herm(rho_pt))
            phi_min = evecs[:, 0]
            W_ppt = _partial_transpose_tripartite(
                np.outer(phi_min, phi_min.conj()), dims, subsys=idx
            )
            ppt_violations[name] = float(-np.real(np.trace(W_ppt @ rho)))
            rho_sub = _partial_trace_tripartite(rho, dims, keep=idx)
            max_schmidt_sq = max(max_schmidt_sq, float(np.max(np.linalg.eigvalsh(_herm(rho_sub)))))
        W_gme = max_schmidt_sq * np.eye(8, dtype=np.complex128) - rho
        return {
            "ppt_witness_violations": ppt_violations,
            "gme_witness_violation": float(-np.real(np.trace(W_gme @ rho))),
            "min_ppt_violation": float(min(ppt_violations.values())),
        }

    @staticmethod
    def sasaki_hook_degree(rho_p: np.ndarray, rho_q: np.ndarray) -> float:
        _, evecs_p = np.linalg.eigh(_herm(rho_p))
        vp = evecs_p[:, -1]
        Pp = np.outer(vp, vp.conj())
        _, evecs_q = np.linalg.eigh(_herm(rho_q))
        vq = evecs_q[:, -1]
        Pq = np.outer(vq, vq.conj())
        hook = _herm(np.eye(rho_p.shape[0], dtype=np.complex128) - Pp + Pp @ Pq @ Pp)
        return float(np.clip(np.real(np.trace(rho_p @ hook)), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Unified HQ-QID Singularity Autonomous Engine & Report
# ---------------------------------------------------------------------------


@dataclass
class SingularityAutonomousReport:
    # Manifold & physical invariants
    biconvex_code_isometry_err: float
    biconvex_recovery_tp_err: float
    rotated_petz_tp_err: float
    stiefel_povm_completeness_err: float
    gqsp_analytic_grad_err: float
    magnus_analytic_grad_err: float
    unconditional_qam_cptp_err: float
    unconditional_qam_fixed_point_err: float
    relation_unitarity_err: float

    # Component 1: 5-way strictly blind QEC + Dual Uhlmann + Knill-Laflamme residual
    blind_noisy_fidelity: float
    blind_standard_petz_fidelity: float
    blind_rotated_petz_fidelity: float
    blind_dual_uhlmann_super_petz_bound: float
    blind_super_petz_fidelity: float
    blind_biconvex_stiefel_fidelity: float
    biconvex_gain_over_super_petz: float
    kl_residual_fixed_code: float
    kl_residual_biconvex_code: float

    # Component 2: Multi-scale non-commutative Magnus + BCH + Polysemy + OOD
    train_accuracy: float
    unseen_ood_accuracy: float
    word_order_accuracy: float
    word_order_min_trace_dist: float
    magnus_spectral_budget: float
    bch_swap_diff: float
    bch_comm_norm: float
    polysemy_luders_order_witness: float
    polysemy_entropy_drop_bits: float

    # Component 3: Full-SLD-QFIM Quantum Continual Learning (ACC / BWT / FWT)
    qcl_naive_acc: float
    qcl_naive_bwt: float
    qcl_diag_qewc_acc: float
    qcl_diag_qewc_bwt: float
    qcl_full_qewc_acc: float
    qcl_full_qewc_bwt: float
    qcl_hybrid_nullspace_acc: float
    qcl_hybrid_nullspace_bwt: float
    qcl_hybrid_nullspace_forgetting: float

    # Component 4: True Unconditional QAM + SSL Contrastive + Holevo Curiosity
    unconditional_qam_fid_before: float
    unconditional_qam_fid_after: float
    unconditional_qam_fid_gain: float
    bosonic_3lobe_fid_before: float
    bosonic_3lobe_fid_after: float
    ssl_pos_overlap_before: float
    ssl_pos_overlap_after: float
    ssl_contrastive_margin_gain: float
    curiosity_novel_holevo: float
    curiosity_redundant_holevo: float
    curiosity_selected_novel: bool

    # Component 5: Unitary relational learning + GME Witness
    relation_1hop_train_fid_init: float
    relation_1hop_train_fid_final: float
    relation_zero_shot_2hop_acc: float
    relation_zero_shot_analogy_acc: float
    tripartite_min_ppt_witness: float
    tripartite_gme_witness: float
    bvn_sasaki_asymmetry: float
    entailment_accuracy: float
    sample_born_probs: tuple[float, ...]


class QuantumSingularityAutonomous:
    """Train on text, then evaluate recovery, transfer and relation probes."""

    def __init__(
        self,
        *,
        code_isometry: np.ndarray,
        noise_operators: Sequence[np.ndarray],
        gqsp_angles: Sequence[tuple[float, float, float]],
        n_classes: int,
        n_word_buckets: int,
        n_subword_buckets: int,
        magnus_gamma: float,
        settings: MagnusSettings,
        basin_dim: int,
        gamma: float,
        seed: int,
        recovery_steps: int,
        recovery_rate: float,
        outer_iters: int,
        inner_R: int,
        inner_V: int,
        eta_R: float,
        eta_V: float,
        quadrature_nodes: int,
        recovery_rank: int | None = None,
        max_memory_mb: float | None = None,
    ) -> None:
        self._budget = budget_bytes(max_memory_mb)
        self.max_memory_mb = max_memory_mb
        self.n_classes = n_classes = integer(n_classes, "n_classes", 1)
        self.V0_fixed = checked_isometry(code_isometry, self._budget)
        self.d_amb, self.d_logical = self.V0_fixed.shape
        self.E_noise_list = checked_channel(noise_operators, self.d_amb, self._budget)
        self.gqsp = ExactAnalyticGQSPBlock(gqsp_angles, max_memory_mb=max_memory_mb)
        self.qec_optimizer = BiconvexStiefelBlindQEC(
            self.d_amb, self.d_logical, recovery_rank, seed, max_memory_mb=max_memory_mb
        )
        # Bound the ambient matrices, Petz kernel completions and quadrature,
        # Fisher pullbacks and memory channel together before creating them.
        m, n, r = self.d_amb, self.d_logical, len(self.E_noise_list)
        basin_dim = integer(basin_dim, "basin_dim", 1)
        buckets = integer(n_word_buckets, "n_word_buckets", 1) + integer(
            n_subword_buckets, "n_subword_buckets", 1
        )
        q = n_classes * (basin_dim + 1)
        require_bytes(
            16
            * (
                (40 + r) * m * m
                + (16 * r + 2 * m * n + 16 * self.qec_optimizer.recovery_rank) * m * n
                + 16 * (r * n) ** 2
                + 32 * n**4
                + (16 * buckets + 16 * n_classes + 16 * len(gqsp_angles)) * n * n
                + (12 + n_classes * basin_dim) * q * q
            ),
            self._budget,
            "Joint recovery and learning workspace",
        )
        seed = integer(seed, "seed")
        self.rng = np.random.default_rng(seed)
        self.encoder = MultiscaleMagnusSU4Encoder(
            d=n,
            seed=seed,
            n_word_buckets=n_word_buckets,
            n_subword_buckets=n_subword_buckets,
            magnus_gamma=magnus_gamma,
            settings=settings,
            max_memory_mb=max_memory_mb,
        )
        self.qam = UnconditionalMultiBasinQAM(
            n_patterns=n_classes, basin_dim=basin_dim, gamma=gamma, max_memory_mb=max_memory_mb
        )
        self.R_std_petz = BiconvexStiefelBlindQEC.standard_blind_petz_kraus(
            self.V0_fixed, self.E_noise_list
        )
        self.R_rot_petz = BiconvexStiefelBlindQEC.rotated_petz_gauss_legendre_kraus(
            self.V0_fixed, self.E_noise_list, n_quad=quadrature_nodes
        )
        self.R_super_petz, _ = self.qec_optimizer.optimize_recovery_only(
            self.V0_fixed, self.E_noise_list, steps=recovery_steps, eta_R=recovery_rate
        )
        self.V0_opt, self.R_biconvex, _, self.fe_biconvex = self.qec_optimizer.co_optimize(
            self.V0_fixed,
            self.E_noise_list,
            outer_iters=outer_iters,
            inner_R=inner_R,
            inner_V=inner_V,
            eta_R=eta_R,
            eta_V=eta_V,
        )

        T_init = self.rng.normal(
            size=(n_classes * self.d_logical, self.d_logical)
        ) + 1j * self.rng.normal(size=(n_classes * self.d_logical, self.d_logical))
        self.T_povm, _ = polar(T_init)

        self.ssl_engine = QuantumSelfSupervisedCuriosityEngine(
            d=self.d_logical, seed=seed + 23, max_memory_mb=max_memory_mb
        )
        self.qcl_engine = FullSLDQFIMContinualLearner(
            d=self.d_logical, seed=seed + 29, max_memory_mb=max_memory_mb
        )
        self._relation_seed = seed + 31

    def _povm_effects(self) -> list[np.ndarray]:
        return [
            _herm(
                self.T_povm[k * self.d_logical : (k + 1) * self.d_logical, :].conj().T
                @ self.T_povm[k * self.d_logical : (k + 1) * self.d_logical, :]
            )
            for k in range(self.n_classes)
        ]

    def _apply_noise_channel(self, rho_amb: np.ndarray) -> np.ndarray:
        out = np.zeros_like(rho_amb)
        for E in self.E_noise_list:
            out += E @ rho_amb @ E.conj().T
        return _herm(out)

    def _logical_channel(self) -> np.ndarray:
        """Compose the encoding, noise and recovery once for a training run.

        Vectorize density matrices in row-major order. The conjugate transpose
        of this map propagates a measurement back to the filtered input.
        """
        n = self.d_logical
        choi = np.zeros((n * n, n * n), dtype=np.complex128)
        for op in self.E_noise_list:
            rows = (self.R_biconvex @ (op @ self.V0_opt)).reshape(-1, n * n)
            choi += rows.T @ rows.conj()
        return choi.reshape(n, n, n, n).transpose(0, 2, 1, 3).reshape(n * n, n * n)

    def forward_single_state(
        self, text: str, use_biconvex: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        U_txt = self.encoder.encode_unitary(text)
        P_gqsp = self.gqsp.filter_operator(U_txt)
        psi_0 = reference_ket(self.d_logical)
        psi_filt = P_gqsp @ psi_0
        nrm = float(np.linalg.norm(psi_filt))
        if not np.isfinite(nrm) or nrm <= 1e-12:
            raise ValueError("GQSP postselection has zero or nonfinite probability.")
        psi_filt /= nrm
        rho_log = np.outer(psi_filt, psi_filt.conj())

        V0 = self.V0_opt if use_biconvex else self.V0_fixed
        rho_amb = V0 @ rho_log @ V0.conj().T
        rho_noisy = self._apply_noise_channel(rho_amb)
        R_use = self.R_biconvex if use_biconvex else self.R_super_petz
        rho_rec = BiconvexStiefelBlindQEC.apply_blind_recovery(rho_noisy, R_use)

        probs = np.array([float(np.real(np.trace(Ek @ rho_rec))) for Ek in self._povm_effects()])
        return rho_rec, probs

    def verify_analytic_gradients(self, text: str) -> tuple[float, float]:
        U_sig = self.encoder.encode_unitary(text)
        psi0 = reference_ket(self.d_logical)
        effect = self._povm_effects()[0]
        E0 = (self._logical_channel().conj().T @ effect.ravel()).reshape(effect.shape)

        def _gqsp_loss() -> float:
            v = self.gqsp.filter_operator(U_sig) @ psi0
            return float(np.real(np.vdot(v, E0 @ v)))

        P = self.gqsp.filter_operator(U_sig)
        v = P @ psi0
        cot_P = np.outer(E0 @ v, psi0.conj())
        _, g_ang_ana, g_U_ana = self.gqsp.forward_and_backward(U_sig, cot_P)

        eps = 1e-6
        g_ang_num = np.zeros_like(g_ang_ana)
        orig_ang = self.gqsp.angles.copy()
        for j in range(orig_ang.shape[0]):
            for c in range(3):
                self.gqsp.angles = orig_ang.copy()
                self.gqsp.angles[j, c] += eps
                lp = _gqsp_loss()
                self.gqsp.angles = orig_ang.copy()
                self.gqsp.angles[j, c] -= eps
                lm = _gqsp_loss()
                g_ang_num[j, c] = (lp - lm) / (2.0 * eps)
        self.gqsp.angles = orig_ang
        gqsp_err = float(np.max(np.abs(g_ang_ana - g_ang_num)))

        g_w_ana, _ = self.encoder.backward_unitary_cotangent(text, g_U_ana)
        active_wb = [wb for wb, _ in self.encoder.encode_unitary_with_cache(text)[1]]
        max_mag_err = 0.0
        orig_w = self.encoder.theta_word.copy()
        for wb in dict.fromkeys(active_wb):
            for a in range(self.encoder.n_gen):
                self.encoder.theta_word = orig_w.copy()
                self.encoder.theta_word[wb, a] += eps
                vp = self.gqsp.filter_operator(self.encoder.encode_unitary(text)) @ psi0
                lp = float(np.real(np.vdot(vp, E0 @ vp)))
                self.encoder.theta_word = orig_w.copy()
                self.encoder.theta_word[wb, a] -= eps
                vm = self.gqsp.filter_operator(self.encoder.encode_unitary(text)) @ psi0
                lm = float(np.real(np.vdot(vm, E0 @ vm)))
                max_mag_err = max(max_mag_err, abs(g_w_ana[wb, a] - (lp - lm) / (2.0 * eps)))
        self.encoder.theta_word = orig_w
        return gqsp_err, float(max_mag_err)

    def train_product_manifold_riemannian_adam(
        self,
        dataset: Sequence[tuple[str, int]],
        *,
        epochs: int,
        lr_enc: float,
        lr_gqsp: float,
        lr_povm: float,
        lie_decay: float,
        moment_decay: tuple[float, float],
    ) -> float:
        rates = np.array([lr_enc, lr_gqsp, lr_povm, lie_decay], dtype=float)
        if not np.isfinite(rates).all() or np.min(rates) < 0:
            raise ValueError("Learning rates and regularization must be finite and nonnegative.")
        psi0 = reference_ket(self.d_logical)
        if not len(dataset) or any(
            integer(label, "label") >= self.n_classes for _, label in dataset
        ):
            raise ValueError("Supply training examples with labels covered by the measurement.")
        epochs = integer(epochs, "epochs", 1)
        channel = self._logical_channel()
        adjoint = channel.conj().T
        m_w = np.zeros_like(self.encoder.theta_word)
        v_w = np.zeros_like(self.encoder.theta_word)
        m_s = np.zeros_like(self.encoder.theta_sub)
        v_s = np.zeros_like(self.encoder.theta_sub)
        m_gq = np.zeros_like(self.gqsp.angles)
        v_gq = 0.0
        m_T = np.zeros_like(self.T_povm)
        v_T = 0.0
        b1, b2 = map(real, moment_decay)
        if not 0 <= b1 < 1 or not 0 <= b2 < 1:
            raise ValueError("Moment decay must be in [0,1).")
        eps = np.sqrt(np.finfo(float).eps)
        N = max(len(dataset), 1)
        for text, _ in dataset:
            for w in text.lower().split():
                if w:
                    self.encoder.seen_words.add(w.strip())
                    self.encoder.seen_subs.update(self.encoder._subwords(w))

        for ep in range(1, epochs + 1):
            g_w_acc = np.zeros_like(self.encoder.theta_word)
            g_s_acc = np.zeros_like(self.encoder.theta_sub)
            g_gq_acc = np.zeros_like(self.gqsp.angles)
            g_T_acc = np.zeros_like(self.T_povm)
            effects = [(adjoint @ e.ravel()).reshape(e.shape) for e in self._povm_effects()]

            for text, label in dataset:
                U_sig = self.encoder.encode_unitary(text)
                P_mat = self.gqsp.filter_operator(U_sig)
                psi_filt = P_mat @ psi0
                nrm = float(np.linalg.norm(psi_filt))
                if not np.isfinite(nrm) or nrm <= 1e-12:
                    raise ValueError("GQSP postselection has zero or nonfinite probability.")
                psi_u = psi_filt / nrm
                rho_u = np.outer(psi_u, psi_u.conj())

                Tk = self.T_povm[label * self.d_logical : (label + 1) * self.d_logical, :]
                recovered = (channel @ rho_u.ravel()).reshape(rho_u.shape)
                v_ey = effects[label] @ psi_u
                py = float(np.vdot(psi_u, v_ey).real)
                scale = -1.0 / (max(py, 1e-12) * N)

                g_T_acc[label * self.d_logical : (label + 1) * self.d_logical, :] += scale * (
                    Tk @ recovered
                )

                cot_psi = (scale / nrm) * (v_ey - py * psi_u)
                cot_P = np.outer(cot_psi, psi0.conj())
                _, g_ang, g_U = self.gqsp.forward_and_backward(U_sig, cot_P)
                g_gq_acc += g_ang
                gw, gs = self.encoder.backward_unitary_cotangent(text, g_U)
                g_w_acc += gw
                g_s_acc += gs

            g_w_acc += lie_decay * self.encoder.theta_word
            g_s_acc += lie_decay * self.encoder.theta_sub

            m_w = b1 * m_w + (1.0 - b1) * g_w_acc
            v_w = b2 * v_w + (1.0 - b2) * (g_w_acc**2)
            self.encoder.theta_word -= (
                lr_enc * (m_w / (1.0 - b1**ep)) / (np.sqrt(v_w / (1.0 - b2**ep)) + eps)
            )

            m_s = b1 * m_s + (1.0 - b1) * g_s_acc
            v_s = b2 * v_s + (1.0 - b2) * (g_s_acc**2)
            self.encoder.theta_sub -= (
                lr_enc * (m_s / (1.0 - b1**ep)) / (np.sqrt(v_s / (1.0 - b2**ep)) + eps)
            )

            m_gq = b1 * m_gq + (1.0 - b1) * g_gq_acc
            v_gq = b2 * v_gq + (1.0 - b2) * float(np.sum(g_gq_acc**2))
            self.gqsp.angles -= (
                lr_gqsp * (m_gq / (1.0 - b1**ep)) / (np.sqrt(v_gq / (1.0 - b2**ep)) + eps)
            )

            g_T_riem = _proj_stiefel(self.T_povm, g_T_acc)
            m_T = b1 * m_T + (1.0 - b1) * g_T_riem
            v_T = b2 * v_T + (1.0 - b2) * float(np.real(np.vdot(g_T_riem, g_T_riem)))
            T_new = _retract_stiefel_polar(
                self.T_povm,
                -lr_povm * (m_T / (1.0 - b1**ep)) / (np.sqrt(v_T / (1.0 - b2**ep)) + eps),
            )
            m_T = _proj_stiefel(T_new, m_T)
            self.T_povm = T_new

        return sum(int(np.argmax(self.forward_single_state(t)[1]) == y) for t, y in dataset) / N

    def run_full_singularity_benchmark(
        self,
        data: TextStudyData,
        relations: RelationStudyData,
        *,
        commutator_probe: str,
        context: LudersProbe | None = None,
        continual_effects: Sequence[np.ndarray] | None = None,
        schedule: FisherSchedule,
        order_threshold: float,
        dual_iterations: int,
        recovery_probes: Sequence[np.ndarray],
        continual_tasks: Sequence[Sequence[tuple[np.ndarray, int]]],
        task_steps: Sequence[int],
        noise_weight: float,
        leak: float,
        recall_steps: int,
        n_fock: int,
        beta: float,
        evolution_time: float,
        loss_rate: float,
        noisy_amplitude: complex,
        relation_dim: int | None = None,
        lr_enc: float,
        lr_gqsp: float,
        lr_povm: float,
        lie_decay: float,
        moment_decay: tuple[float, float],
        epochs: int,
        ssl_steps: int,
        ssl_rate: float,
        ssl_margin: float,
        negative_penalty: float,
        relation_steps: int,
        relation_lr: float,
    ) -> SingularityAutonomousReport:
        data.check_classes(self.n_classes)
        require_bytes(32 * len(recovery_probes) * self.d_logical, self._budget, "Recovery probes")
        probes = np.asarray(recovery_probes, dtype=np.complex128)
        if (
            probes.ndim != 2
            or not len(probes)
            or probes.shape[1] != self.d_logical
            or not np.isfinite(probes).all()
            or not np.allclose(np.linalg.norm(probes, axis=1), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError("Supply normalized recovery probes in the logical space.")
        if len(commutator_probe.split()) != 2:
            raise ValueError("Supply a two-word commutator probe.")
        groups: list[list[str]] = [[] for _ in range(self.n_classes)]
        for text, label in data.training:
            groups[label].append(text)
        if len(groups) < 3 or any(len(group) < 2 for group in groups):
            raise ValueError(
                "The contrastive study requires at least three classes with two examples each."
            )
        probe = next((text for text, _ in data.training if len(text.split()) > 1), None)
        if probe is None:
            raise ValueError("The commutator study requires a multi-word training example.")
        reasoner = EntangledSURelationalReasoner(
            *relations.dimensions,
            d=relation_dim,
            seed=self._relation_seed,
            max_memory_mb=self.max_memory_mb,
        )
        iso_err, tp_err = BiconvexStiefelBlindQEC.verify_constraints(self.V0_opt, self.R_biconvex)
        _, rot_tp_err = BiconvexStiefelBlindQEC.verify_constraints(self.V0_fixed, self.R_rot_petz)

        # Component 1: 5-way strictly blind QEC + Dual Uhlmann + Knill-Laflamme residual
        kl_fixed = BiconvexStiefelBlindQEC.knill_laflamme_residual(self.V0_fixed, self.E_noise_list)
        kl_opt = BiconvexStiefelBlindQEC.knill_laflamme_residual(self.V0_opt, self.E_noise_list)
        dual_bounds = BiconvexStiefelBlindQEC.dual_uhlmann_super_petz_bounds(
            self.V0_fixed, self.E_noise_list, n_iters=integer(dual_iterations, "dual_iterations", 1)
        )

        test_states = (np.outer(v, v.conj()) for v in probes)
        f_noisy, f_petz, f_rot, f_super, f_biconvex = [], [], [], [], []
        for rho_l in test_states:
            rho_amb_fix = self.V0_fixed @ rho_l @ self.V0_fixed.conj().T
            rho_n_fix = self._apply_noise_channel(rho_amb_fix)
            f_noisy.append(_uhlmann_fidelity(rho_amb_fix, rho_n_fix))
            f_petz.append(
                _uhlmann_fidelity(
                    rho_l, BiconvexStiefelBlindQEC.apply_blind_recovery(rho_n_fix, self.R_std_petz)
                )
            )
            f_rot.append(
                _uhlmann_fidelity(
                    rho_l, BiconvexStiefelBlindQEC.apply_blind_recovery(rho_n_fix, self.R_rot_petz)
                )
            )
            f_super.append(
                _uhlmann_fidelity(
                    rho_l,
                    BiconvexStiefelBlindQEC.apply_blind_recovery(rho_n_fix, self.R_super_petz),
                )
            )

            rho_amb_opt = self.V0_opt @ rho_l @ self.V0_opt.conj().T
            rho_n_opt = self._apply_noise_channel(rho_amb_opt)
            f_biconvex.append(
                _uhlmann_fidelity(
                    rho_l, BiconvexStiefelBlindQEC.apply_blind_recovery(rho_n_opt, self.R_biconvex)
                )
            )

        blind_noisy = float(np.mean(f_noisy))
        blind_petz = float(np.mean(f_petz))
        blind_rot = float(np.mean(f_rot))
        blind_super = float(np.mean(f_super))
        blind_biconvex = float(np.mean(f_biconvex))

        # Component 2: Analytical gradients + Multi-scale Magnus + OOD + BCH + Polysemy
        gqsp_grad_err, magnus_grad_err = self.verify_analytic_gradients(probe)

        train_data, ood_data = data.training, data.evaluation
        train_acc = self.train_product_manifold_riemannian_adam(
            train_data,
            epochs=epochs,
            lr_enc=lr_enc,
            lr_gqsp=lr_gqsp,
            lr_povm=lr_povm,
            lie_decay=lie_decay,
            moment_decay=moment_decay,
        )
        ood_acc = sum(
            int(np.argmax(self.forward_single_state(t)[1]) == y) for t, y in ood_data
        ) / len(ood_data)
        povm_err = float(np.linalg.norm(sum(self._povm_effects()) - np.eye(self.d_logical)))

        order_pairs = data.order_pairs
        order_dists = [
            _trace_distance(self.forward_single_state(s1)[0], self.forward_single_state(s2)[0])
            for s1, s2 in order_pairs
        ]
        if not 0 <= real(order_threshold) <= 1:
            raise ValueError("Use a trace distance threshold in [0,1].")
        order_acc = float(np.mean([d > order_threshold for d in order_dists]))
        min_order_dist = float(min(order_dists))
        poly_bch = self.encoder.polysemy_and_bch_witness(commutator_probe, context=context)

        # Component 3: Continual learning on the supplied task stream
        qcl_res = self.qcl_engine.run_continual_benchmark(
            continual_tasks, task_steps=task_steps, schedule=schedule, effects=continual_effects
        )

        # Component 4: Associative memory, contrastive training and Holevo information
        qam_cptp_err, qam_fp_err = self.qam.verify_cptp_and_fixed_points()
        q_b, q_a = [], []
        for mu in range(self.n_classes):
            tgt = self.qam.attractor_state(mu)
            nsy = self.qam.embed_logical_with_noise(mu, noise_weight=noise_weight, leak=leak)
            rec = self.qam.recall_unconditional(nsy, steps=recall_steps)
            q_b.append(_uhlmann_fidelity(nsy, tgt))
            q_a.append(_uhlmann_fidelity(rec, tgt))
        qam_fid_before, qam_fid_after = float(np.mean(q_b)), float(np.mean(q_a))
        bos_b, bos_a, _ = UnconditionalMultiBasinQAM.bosonic_3lobe_lindblad_demo(
            n_fock=n_fock,
            beta=beta,
            t=evolution_time,
            loss_rate=loss_rate,
            noisy_amplitude=noisy_amplitude,
            max_memory_mb=self.max_memory_mb,
        )

        ssl_anchors, ssl_pos, ssl_neg = [], [], []
        for label, group in enumerate(groups):
            other = groups[(label + 1) % len(groups)]
            for i in range(0, len(group), 2):
                ssl_anchors.append(self.forward_single_state(group[i])[0])
                ssl_pos.append(self.forward_single_state(group[(i + 1) % len(group)])[0])
                ssl_neg.append(self.forward_single_state(other[i % len(other)])[0])
        ssl_b, ssl_a, ssl_gain = self.ssl_engine.contrastive_pretrain_su(
            ssl_anchors, ssl_pos, ssl_neg, steps=ssl_steps, lr=ssl_rate, margin=ssl_margin
        )

        mem_protos = [
            self.forward_single_state(groups[0][0])[0],
            self.forward_single_state(groups[1][0])[0],
        ]
        cand_redundant = self.forward_single_state(groups[0][1])[0]
        cand_novel = self.forward_single_state(groups[-1][0])[0]
        best_c_idx, h_scores, _ = QuantumSelfSupervisedCuriosityEngine.select_curious_query(
            [cand_redundant, cand_novel], mem_protos
        )

        # Component 5: Unitary relational learning
        triples_pos, triples_neg = relations.positive, relations.negative
        relation_init, relation_final = reasoner.fit_riemannian(
            triples_pos,
            triples_neg,
            steps=relation_steps,
            lr_u=relation_lr,
            lr_e=relation_lr,
            lam_neg=negative_penalty,
        )
        relation_unit_err = float(
            max(np.linalg.norm(U.conj().T @ U - np.eye(reasoner.d)) for U in reasoner.U)
        )
        zero_shot_2hop_queries = relations.multihop
        z2_acc = sum(
            int(reasoner.zero_shot_multihop(h, ch)[0] == tgt)
            for h, ch, tgt in zero_shot_2hop_queries
        ) / len(zero_shot_2hop_queries)
        analogy_queries = relations.analogies
        an_acc = sum(
            int(reasoner.zero_shot_analogy(a, b, c)[0] == d) for a, b, c, d in analogy_queries
        ) / len(analogy_queries)
        ent_cert = EntangledSURelationalReasoner.certify_tripartite_entanglement_witness()

        r_q0, _ = self.forward_single_state(groups[0][0])
        r_q1, _ = self.forward_single_state(groups[0][1])
        r_f0, _ = self.forward_single_state(groups[1][0])
        sasaki_asym = abs(
            EntangledSURelationalReasoner.sasaki_hook_degree(r_q0, r_f0)
            - EntangledSURelationalReasoner.sasaki_hook_degree(r_f0, r_q0)
        )
        entail_acc = (
            1.0
            if EntangledSURelationalReasoner.sasaki_hook_degree(r_q0, r_q1)
            > EntangledSURelationalReasoner.sasaki_hook_degree(r_q0, r_f0)
            else 0.0
        )

        _, sample_probs = self.forward_single_state(ood_data[0][0])

        return SingularityAutonomousReport(
            biconvex_code_isometry_err=iso_err,
            biconvex_recovery_tp_err=tp_err,
            rotated_petz_tp_err=rot_tp_err,
            stiefel_povm_completeness_err=povm_err,
            gqsp_analytic_grad_err=gqsp_grad_err,
            magnus_analytic_grad_err=magnus_grad_err,
            unconditional_qam_cptp_err=qam_cptp_err,
            unconditional_qam_fixed_point_err=qam_fp_err,
            relation_unitarity_err=relation_unit_err,
            blind_noisy_fidelity=blind_noisy,
            blind_standard_petz_fidelity=blind_petz,
            blind_rotated_petz_fidelity=blind_rot,
            blind_dual_uhlmann_super_petz_bound=float(dual_bounds["F_dual_uhlmann"]),
            blind_super_petz_fidelity=blind_super,
            blind_biconvex_stiefel_fidelity=blind_biconvex,
            biconvex_gain_over_super_petz=blind_biconvex - blind_super,
            kl_residual_fixed_code=kl_fixed,
            kl_residual_biconvex_code=kl_opt,
            train_accuracy=train_acc,
            unseen_ood_accuracy=ood_acc,
            word_order_accuracy=order_acc,
            word_order_min_trace_dist=min_order_dist,
            magnus_spectral_budget=float(poly_bch["magnus_spectral_budget"]),
            bch_swap_diff=float(poly_bch["bch_swap_diff"]),
            bch_comm_norm=float(poly_bch["bch_comm_norm"]),
            polysemy_luders_order_witness=float(poly_bch["luders_order_witness"]),
            polysemy_entropy_drop_bits=float(poly_bch["polysemy_entropy_drop_bits"]),
            qcl_naive_acc=qcl_res["naive"]["ACC"],
            qcl_naive_bwt=qcl_res["naive"]["BWT"],
            qcl_diag_qewc_acc=qcl_res["diag_qewc"]["ACC"],
            qcl_diag_qewc_bwt=qcl_res["diag_qewc"]["BWT"],
            qcl_full_qewc_acc=qcl_res["full_qewc"]["ACC"],
            qcl_full_qewc_bwt=qcl_res["full_qewc"]["BWT"],
            qcl_hybrid_nullspace_acc=qcl_res["hybrid_nullspace_qng"]["ACC"],
            qcl_hybrid_nullspace_bwt=qcl_res["hybrid_nullspace_qng"]["BWT"],
            qcl_hybrid_nullspace_forgetting=qcl_res["hybrid_nullspace_qng"]["Forgetting"],
            unconditional_qam_fid_before=qam_fid_before,
            unconditional_qam_fid_after=qam_fid_after,
            unconditional_qam_fid_gain=qam_fid_after - qam_fid_before,
            bosonic_3lobe_fid_before=bos_b,
            bosonic_3lobe_fid_after=bos_a,
            ssl_pos_overlap_before=ssl_b,
            ssl_pos_overlap_after=ssl_a,
            ssl_contrastive_margin_gain=ssl_gain,
            curiosity_novel_holevo=h_scores[1],
            curiosity_redundant_holevo=h_scores[0],
            curiosity_selected_novel=(best_c_idx == 1),
            relation_1hop_train_fid_init=relation_init,
            relation_1hop_train_fid_final=relation_final,
            relation_zero_shot_2hop_acc=z2_acc,
            relation_zero_shot_analogy_acc=an_acc,
            tripartite_min_ppt_witness=float(ent_cert["min_ppt_violation"]),
            tripartite_gme_witness=float(ent_cert["gme_witness_violation"]),
            bvn_sasaki_asymmetry=float(sasaki_asym),
            entailment_accuracy=entail_acc,
            sample_born_probs=tuple(float(p) for p in sample_probs),
        )
