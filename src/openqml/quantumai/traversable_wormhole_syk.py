"""SYK_4 Quantum Scrambling & Traversable Wormhole Teleportation.

Pure-quantum-physics-native holographic associative memory powered by exact
Jordan-Wigner Majorana fermions, Sachdev-Ye-Kitaev (SYK_4) maximal scrambling,
Thermofield Double (TFD) entanglement, and Gao-Jafferis-Wall bilateral shockwave
exp(i g V_LR) traversable wormhole teleportation.

Theoretical anchors (2025-2026):
- Beta-regime SYK wormhole teleportation (PRA Dec 2025): https://arxiv.org/abs/2506.15373
- Algebraic traversable wormholes (JHEP 2026): https://arxiv.org/abs/2508.13283
- Gravitational-wave scrambling delay in SYK wormholes: https://arxiv.org/abs/2603.18509
- Sparse binary SYK wormhole simulation: https://arxiv.org/abs/2604.10090
- Wormhole signals under 98% coupling deletion: https://arxiv.org/abs/2605.13241
- Feedback preparation of Maldacena-Qi TFD states: https://arxiv.org/abs/2607.01653
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._random import resolve_seed

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron_chain(ops: list[np.ndarray]) -> np.ndarray:
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def _vn_entropy_bits(rho: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    ev = ev[ev > 1e-12]
    return float(-np.sum(ev * np.log2(ev)))


@dataclass
class TraversableWormholeReport:
    """Exact verification metrics for SYK_4 scrambling and traversable wormhole teleportation."""

    n_majoranas: int
    clifford_algebra_error: float
    tfd_boost_invariance_error: float
    otoc_initial: float
    otoc_scrambled: float
    wormhole_mutual_info_bits: float
    wormhole_avg_fidelity: float
    opposite_sign_mutual_info_bits: float
    no_wormhole_mutual_info_bits: float
    no_wormhole_avg_fidelity: float
    exceeds_classical_teleport_limit: bool
    decoded_born_probs: np.ndarray


class TraversableWormholeSYKEngine:
    """Exact N-Majorana SYK_4 + matrix-free Gao-Jafferis-Wall traversable wormhole engine."""

    def __init__(self, n_majoranas: int, j_coupling: float = 1.0, seed: int | None = None) -> None:
        seed = resolve_seed(seed)
        if n_majoranas < 6 or n_majoranas % 2 != 0:
            raise ValueError("n_majoranas must be an even integer >= 6.")
        self.n_majoranas = int(n_majoranas)
        self.n_qubits_side = self.n_majoranas // 2
        self.dim = 1 << self.n_qubits_side
        self.j_coupling = float(j_coupling)
        self.seed = int(seed)
        self.gammas = self._build_majoranas()
        self.h_left = self._build_syk4()

    def _build_majoranas(self) -> list[np.ndarray]:
        n = self.n_qubits_side
        gammas: list[np.ndarray] = []
        for k in range(n):
            gammas.append(_kron_chain([_Z] * k + [_X] + [_I2] * (n - 1 - k)))
            gammas.append(_kron_chain([_Z] * k + [_Y] + [_I2] * (n - 1 - k)))
        return gammas

    def _build_syk4(self) -> np.ndarray:
        n_m = self.n_majoranas
        rng = np.random.default_rng(self.seed)
        sigma = np.sqrt(6.0) * self.j_coupling / (n_m**1.5)
        h = np.zeros((self.dim, self.dim), dtype=np.complex128)
        for i in range(n_m):
            for j in range(i + 1, n_m):
                g_ij = self.gammas[i] @ self.gammas[j]
                for k in range(j + 1, n_m):
                    g_ijk = g_ij @ self.gammas[k]
                    for last in range(k + 1, n_m):
                        h += rng.normal(0.0, sigma) * (g_ijk @ self.gammas[last])
        return 0.5 * (h + h.conj().T)

    def verify_clifford_algebra(self) -> float:
        """Verify {gamma_i, gamma_j} = 2 delta_ij I to machine precision."""
        eye_d = np.eye(self.dim, dtype=np.complex128)
        max_err = 0.0
        for i, gi in enumerate(self.gammas):
            for j, gj in enumerate(self.gammas):
                target = 2.0 * eye_d if i == j else np.zeros_like(eye_d)
                err = float(np.max(np.abs(gi @ gj + gj @ gi - target)))
                if err > max_err:
                    max_err = err
        return max_err

    def _apply_shockwave(self, mat: np.ndarray, g_val: float) -> np.ndarray:
        """Matrix-free exact bilateral shockwave exp(i g V_LR) on carrier modes 2..N-1."""
        k_carriers = self.n_majoranas - 2
        c = np.cos(g_val / float(k_carriers))
        s = 1.0j * np.sin(g_val / float(k_carriers))
        cur = mat
        for i in range(2, self.n_majoranas):
            gi = self.gammas[i]
            cur = c * cur + s * (gi @ cur @ gi)
        return cur

    def run_wormhole_teleportation(
        self,
        beta: float = 2.0,
        t0: float = 4.0,
        t1: float = 4.0,
        g_shock: float = -2.5,
    ) -> TraversableWormholeReport:
        """Execute OTOC scrambling + exact Gao-Jafferis-Wall wormhole teleportation vs g=0."""
        cliff_err = self.verify_clifford_algebra()
        evals, evecs = np.linalg.eigh(self.h_left)

        w = np.exp(-0.5 * beta * (evals - evals[0]))
        z_beta = float(np.sum(w**2))
        m_tfd = (evecs * (w / np.sqrt(z_beta))) @ evecs.conj().T
        rho_beta = (evecs * ((w**2) / z_beta)) @ evecs.conj().T

        # Boost invariance: (H_L (x) I - I (x) H_R) |TFD> = H_L M_TFD - M_TFD H_L = 0
        boost_err = float(np.linalg.norm(self.h_left @ m_tfd - m_tfd @ self.h_left, ord="fro"))

        # Exact OTOC F(t) = Re Tr[rho_beta W(t) V(0) W(t) V(0)] for W=Z_0, V=Z_1
        n = self.n_qubits_side
        w_z = _kron_chain([_Z] + [_I2] * (n - 1))
        v_z = _kron_chain([_I2, _Z] + [_I2] * (n - 2))

        def _otoc(t_val: float) -> float:
            u_t = (evecs * np.exp(-1.0j * evals * t_val)) @ evecs.conj().T
            w_t = u_t.conj().T @ w_z @ u_t
            return float(np.real(np.trace(rho_beta @ w_t @ v_z @ w_t @ v_z)))

        otoc_0 = _otoc(0.0)
        otoc_scr = _otoc(5.0)

        u_l_back = (evecs * np.exp(1.0j * evals * t0)) @ evecs.conj().T
        u_l_fwd = (evecs * np.exp(-1.0j * evals * t0)) @ evecs.conj().T
        u_r_t = (evecs * np.exp(-1.0j * evals * t1)) @ evecs.conj().T
        d = self.dim
        m_back = (u_l_back @ m_tfd).reshape(2, d // 2, d)

        def _teleport(g_val: float) -> tuple[float, float, np.ndarray]:
            rho_qr0 = np.zeros((4, 4), dtype=np.complex128)
            for m in range(2):
                branches = []
                for q in range(2):
                    mat = np.zeros((2, d // 2, d), dtype=np.complex128)
                    mat[q, :, :] = m_back[m, :, :] / np.sqrt(2.0)
                    mat = u_l_fwd @ mat.reshape(d, d)
                    mat = self._apply_shockwave(mat, g_val)
                    mat = mat @ u_r_t
                    branches.append(mat.reshape(d, 2, d // 2))
                b_arr = np.stack([b.transpose(1, 0, 2).reshape(2, -1) for b in branches], axis=0)
                b_flat = b_arr.reshape(4, -1)
                rho_qr0 += b_flat @ b_flat.conj().T

            rho_qr0 = 0.5 * (rho_qr0 + rho_qr0.conj().T)
            r4 = rho_qr0.reshape(2, 2, 2, 2)
            i_qr0 = (
                _vn_entropy_bits(np.trace(r4, axis1=1, axis2=3))
                + _vn_entropy_bits(np.trace(r4, axis1=0, axis2=2))
                - _vn_entropy_bits(rho_qr0)
            )
            paulis = [_X, _Y, _Z]
            t_mat = np.array(
                [
                    [
                        float(np.real(np.trace(np.kron(paulis[a], paulis[b]) @ rho_qr0)))
                        for b in range(3)
                    ]
                    for a in range(3)
                ],
                dtype=np.float64,
            )
            _, sv, _ = np.linalg.svd(t_mat)
            if np.linalg.det(t_mat) > 0.0:
                sv[-1] = -sv[-1]
            f_ent = float(0.25 * (1.0 + np.sum(sv)))
            f_avg = float((2.0 * f_ent + 1.0) / 3.0)
            born = np.real(np.diag(rho_qr0))
            born = np.clip(born, 0.0, 1.0)
            born = born / max(float(np.sum(born)), 1e-15)
            return i_qr0, f_avg, born

        i_wh, f_wh, born_wh = _teleport(g_shock)
        i_opp, _, _ = _teleport(-g_shock)
        i_zero, f_zero, _ = _teleport(0.0)

        return TraversableWormholeReport(
            n_majoranas=self.n_majoranas,
            clifford_algebra_error=cliff_err,
            tfd_boost_invariance_error=boost_err,
            otoc_initial=otoc_0,
            otoc_scrambled=otoc_scr,
            wormhole_mutual_info_bits=i_wh,
            wormhole_avg_fidelity=f_wh,
            opposite_sign_mutual_info_bits=i_opp,
            no_wormhole_mutual_info_bits=i_zero,
            no_wormhole_avg_fidelity=f_zero,
            exceeds_classical_teleport_limit=bool(f_wh > (2.0 / 3.0) and i_wh > i_zero + 0.1),
            decoded_born_probs=born_wh,
        )
