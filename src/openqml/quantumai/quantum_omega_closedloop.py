"""HQ-QID simulations for recovery, learning, and readout.

The studies cover Petz recovery with a fixed prior, continual learning on four
SU(8) tasks, few-shot transfer and active sampling on synthetic state ensembles,
and associative memory with a subword encoder. The dense kernels support the
OpenQML CPU extension, CUDA with Triton, and a portable NumPy path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from ..errors import ValidationError
from ..ir import Circuit
from ..ir.core import integer
from ..ir.parameters import real
from ._classifier import QuantumStateClassifier
from ._lie_basis import _su4_basis, hermitian_basis, lie_workspace, token_coordinates
from ._native_dense import DenseQuantumKernels, adjoint, trace
from ._native_dense import hermitian as _hermitianize
from ._state_workspace import budget_bytes, require_bytes
from .study_data import TextStudyData


class _ClosedLoopStudy:
    def __init__(self, *, backend: str = "auto") -> None:
        self._kernels = DenseQuantumKernels(backend)

    @property
    def backend(self) -> str:
        """The selected execution backend."""
        return self._kernels.backend


# ---------------------------------------------------------------------------
# Pure-Quantum Linear Algebra Primitives (Exact, Warning-Free)
# ---------------------------------------------------------------------------


def _cptp_error(kernels: DenseQuantumKernels, kraus) -> float:
    dim = kraus.shape[-1]
    total = kernels.matmul(adjoint(kraus), kraus).sum(axis=0)
    return float(kernels.xp.linalg.norm(total - kernels.eye(dim)))


def _von_neumann_entropy_bits(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(_hermitianize(rho))
    pos = evals[evals > 1e-12]
    if pos.size == 0:
        return 0.0
    return float(-np.sum(pos * np.log2(pos)))


def _holevo_chi_bits(states: Sequence[np.ndarray]) -> float:
    if not states:
        return 0.0
    avg = sum(states) / float(len(states))
    s_avg = _von_neumann_entropy_bits(avg)
    s_mean = sum(_von_neumann_entropy_bits(r) for r in states) / float(len(states))
    return max(0.0, s_avg - s_mean)


def _sld_qfi_density(kernels, rho, hamiltonian):
    """The mixed-state SLD Fisher information for a batch of density matrices."""
    xp = kernels.xp
    values, vectors = xp.linalg.eigh(_hermitianize(rho))
    values = xp.clip(values, 0.0, None)
    h_eig = kernels.matmul(kernels.matmul(adjoint(vectors), hamiltonian), vectors)
    diff = values[..., :, None] - values[..., None, :]
    denom = values[..., :, None] + values[..., None, :]
    mask = denom > 1e-12
    coeff = xp.where(mask, diff**2 / xp.where(mask, denom, 1.0), 0.0)
    return 2.0 * (coeff * xp.abs(h_eig) ** 2).sum(axis=(-2, -1))


def _make_pauli_dict() -> dict[str, np.ndarray]:
    return {
        "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }


def _kron3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(a, b), c)


# ---------------------------------------------------------------------------
# Component 1: Adaptive Mirrored Polar-MM Petz & KL-Collapse Biconvex Seesaw
# ---------------------------------------------------------------------------


class AdaptiveMirroredPetzAndKLSeesaw(_ClosedLoopStudy):
    """Fit recovery maps and code isometries for the simulated noise channels."""

    @staticmethod
    def build_biased_2qubit_channel(gamma_ad: float = 0.25, p_z: float = 0.15) -> list[np.ndarray]:
        """2-qubit coherent-drift + biased amplitude-damping + dephasing channel."""
        gamma_ad, p_z = real(gamma_ad), real(p_z)
        if not (0 <= gamma_ad <= 1 and 0 <= p_z <= 1):
            raise ValidationError("gamma_ad and p_z must both lie in [0, 1].")
        paulis = _make_pauli_dict()
        # Coherent unitary drift U_drift = exp(-i * 0.55 * (X x I + 0.6 Z x X))
        h_drift = 0.55 * (
            np.kron(paulis["X"], paulis["I"]) + 0.6 * np.kron(paulis["Z"], paulis["X"])
        )
        ev, ec = np.linalg.eigh(_hermitianize(h_drift))
        u_drift = (ec * np.exp(-1j * ev)) @ ec.conj().T

        k0_ad = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma_ad)]], dtype=np.complex128)
        k1_ad = np.array([[0.0, math.sqrt(gamma_ad)], [0.0, 0.0]], dtype=np.complex128)
        k0_z = math.sqrt(1.0 - p_z) * np.eye(2, dtype=np.complex128)
        k1_z = math.sqrt(p_z) * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        q1_ops = [kz @ kad for kz in (k0_z, k1_z) for kad in (k0_ad, k1_ad)]
        g2 = 0.12
        q2_ops = [
            np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - g2)]], dtype=np.complex128),
            np.array([[0.0, math.sqrt(g2)], [0.0, 0.0]], dtype=np.complex128),
        ]
        kraus = [u_drift @ np.kron(a, b) for a in q1_ops for b in q2_ops]
        return [k for k in kraus if np.linalg.norm(k, "fro") > 1e-12]

    def to_circuit(
        self,
        *,
        gamma_ad: float = 0.25,
        p_z: float = 0.15,
        sigma: np.ndarray | None = None,
        t: float = 0.0,
    ) -> Circuit:
        """Return the two-wire noise channel, optionally followed by Petz recovery.

        Supply a 4 × 4 prior density matrix as ``sigma`` to enable recovery.
        The default ``t=0`` gives the standard map. Wire 0 receives the biased noise.
        """
        t = real(t)
        noise = self.build_biased_2qubit_channel(gamma_ad, p_z)
        circuit = Circuit(2).channel(noise, 0, 1)
        if sigma is None:
            if t:
                raise ValidationError("A nonzero Petz rotation t requires a prior sigma.")
            return circuit

        from ..sim.qinfo_bottleneck import _to_complex_array, _validate_density_matrix

        prior = _to_complex_array(sigma, "sigma")
        if prior.shape != (4, 4):
            raise ValidationError("sigma must be a 4 × 4 density matrix.")
        kernels = self._kernels
        recovery = self._rotated_petz(
            kernels,
            kernels.array(np.stack(noise)),
            kernels.array(_validate_density_matrix(prior)),
            t,
        )
        return circuit.channel(kernels.host(recovery), 0, 1)

    @staticmethod
    def rotated_petz_kraus(
        kraus: Sequence[np.ndarray], sigma: np.ndarray, t: float = 0.0, *, backend: str = "auto"
    ) -> list[np.ndarray]:
        """Rotated Petz recovery map (t=0 gives standard Petz)."""
        kernels = DenseQuantumKernels(backend)
        result = AdaptiveMirroredPetzAndKLSeesaw._rotated_petz(
            kernels, kernels.array(np.stack(kraus)), kernels.array(sigma), t
        )
        return list(kernels.host(result))

    @staticmethod
    def _rotated_petz(kernels, kraus, sigma, t):
        xp = kernels.xp
        d_out, d_in = kraus.shape[-2:]
        e_sigma = kernels.kraus(sigma, kraus)
        sig_pow = kernels.psd_power(sigma, 0.5 - 0.5j * t)
        esig_pow = kernels.psd_power(e_sigma, -0.5 + 0.5j * t)
        rec = kernels.matmul(kernels.matmul(sig_pow, adjoint(kraus)), esig_pow)

        total = kernels.matmul(adjoint(rec), rec).sum(axis=0)
        rem = _hermitianize(kernels.eye(d_out) - total)
        evals, evecs = xp.linalg.eigh(rem)
        residual = kernels.host(evals)
        if residual[-1] > 1e-10:
            rem_sqrt = kernels.matmul(evecs * xp.sqrt(xp.clip(evals, 0.0, None)), adjoint(evecs))
            # Embed the residual factor in Kraus operators with d_in output rows.
            n_blocks = (d_out + d_in - 1) // d_in
            pad = n_blocks * d_in - d_out
            if pad:
                zeros = kernels.array(np.zeros((pad, d_out), dtype=np.complex128))
                rem_sqrt = xp.concatenate((rem_sqrt, zeros), axis=0)
            rec = xp.concatenate((rec, rem_sqrt.reshape(n_blocks, d_in, d_out)), axis=0)
        if residual[0] < -1e-12:
            # An ill-conditioned inverse can make the stacked recovery slightly expansive.
            rec = kernels.polar(rec.reshape(-1, d_out)).reshape(rec.shape)
        return rec

    @staticmethod
    def prior_weighted_fidelity(
        rec: Sequence[np.ndarray],
        kraus: Sequence[np.ndarray],
        sigma: np.ndarray,
        *,
        backend: str = "auto",
    ) -> float:
        """Blind prior-weighted entanglement fidelity, sum_{r,k} |Tr(sigma R_r E_k)|²."""
        if len(rec) == 0 or len(kraus) == 0:
            return 0.0
        kernels = DenseQuantumKernels(backend)
        a_ops = kernels.matmul(kernels.array(np.stack(kraus)), kernels.array(sigma))
        return AdaptiveMirroredPetzAndKLSeesaw._prior_fidelity(
            kernels, kernels.array(np.stack(rec)), a_ops
        )

    @staticmethod
    def _prior_fidelity(kernels, rec, a_ops):
        n_rec, d_in, d_out = rec.shape
        a_t_flat = a_ops.swapaxes(-1, -2).reshape(len(a_ops), d_in * d_out).T
        values = kernels.matmul(rec.reshape(n_rec, d_in * d_out), a_t_flat)
        return float((kernels.xp.abs(values) ** 2).sum())

    @staticmethod
    def polar_recovery_mm_step(
        rec: Sequence[np.ndarray],
        a_ops: Sequence[np.ndarray],
        n_iters: int = 12,
        *,
        backend: str = "auto",
    ) -> list[np.ndarray]:
        """Project the stacked recovery operators onto the complex Stiefel manifold."""
        if n_iters <= 0:
            return [r.copy() for r in rec]
        kernels = DenseQuantumKernels(backend)
        current = kernels.array(np.stack(rec))
        if len(a_ops) == 0:
            result = kernels.polar(current.reshape(-1, current.shape[-1])).reshape(current.shape)
        else:
            result = AdaptiveMirroredPetzAndKLSeesaw._polar_mm(
                kernels, current, kernels.array(np.stack(a_ops)), n_iters
            )
        return list(kernels.host(result))

    @staticmethod
    def _polar_mm(kernels, current, a_ops, n_iters):
        n_rec, d_in, d_out = current.shape
        directions = adjoint(a_ops).reshape(len(a_ops), d_in * d_out)
        a_t_flat = a_ops.swapaxes(-1, -2).reshape(len(a_ops), d_in * d_out).T
        for _ in range(n_iters):
            weights = kernels.matmul(current.reshape(n_rec, d_in * d_out), a_t_flat)
            blocks = kernels.matmul(weights, directions)
            # A proximal term keeps the previous isometry on unconstrained directions.
            # The current iterate is feasible, so this term preserves MM monotonicity.
            scale = kernels.xp.linalg.norm(blocks)
            strength = kernels.xp.where(scale > 0, 1e-5 * scale, 1.0)
            blocks = blocks + strength * current.reshape(n_rec, d_in * d_out)
            current = kernels.polar(blocks.reshape(n_rec * d_in, d_out)).reshape(current.shape)
        return current

    @staticmethod
    def build_bosonic_photon_loss(n_fock: int = 11, gamma: float = 0.015) -> list[np.ndarray]:
        """Truncated Fock-space photon-loss channel (l = 0, 1, 2)."""
        kraus: list[np.ndarray] = []
        for loss in range(3):
            k_op = np.zeros((n_fock, n_fock), dtype=np.complex128)
            for n in range(loss, n_fock):
                coeff = math.sqrt(
                    math.comb(n, loss) * (gamma**loss) * ((1.0 - gamma) ** (n - loss))
                )
                k_op[n - loss, n] = coeff
            kraus.append(k_op)
        sum_k = sum(k.conj().T @ k for k in kraus)
        rem = _hermitianize(np.eye(n_fock, dtype=np.complex128) - sum_k)
        evals, evecs = np.linalg.eigh(rem)
        if float(np.max(evals)) > 1e-12:
            kraus.append((evecs * np.sqrt(np.clip(evals, 0.0, None))) @ evecs.conj().T)
        return kraus

    def _kl_residual_and_grad(self, v_mat, prod_ops):
        """Exact Knill-Laflamme residual and Euclidean gradient."""
        k = self._kernels
        dim = v_mat.shape[-1]
        mv = k.matmul(prod_ops, v_mat)
        compressed = k.matmul(adjoint(v_mat), mv)
        diff = compressed - (trace(compressed) / dim)[:, None, None] * k.eye(dim)
        gradient = k.matmul(mv, adjoint(diff)) + k.matmul(k.matmul(adjoint(prod_ops), v_mat), diff)
        return float(k.xp.linalg.norm(diff)), 2.0 * gradient.sum(axis=0)

    def _fent_and_grad(self, v_mat, products):
        """Blind entanglement fidelity and Euclidean gradient."""
        k = self._kernels
        scale = 1.0 / v_mat.shape[-1] ** 2
        mv = k.matmul(products, v_mat)
        weights = trace(k.matmul(adjoint(v_mat), mv))
        gradient = weights.conj()[:, None, None] * mv + weights[:, None, None] * k.matmul(
            adjoint(products), v_mat
        )
        return scale * float((k.xp.abs(weights) ** 2).sum()), scale * gradient.sum(axis=0)

    def run(self, seed: int = 21) -> dict[str, float]:
        rng = np.random.default_rng(seed)

        k = self._kernels
        xp = k.xp

        kraus = k.array(np.stack(self.build_biased_2qubit_channel(gamma_ad=0.25, p_z=0.15)))
        sigma = k.array(np.diag([0.55, 0.25, 0.12, 0.08]))
        a_ops = k.matmul(kraus, sigma)

        rec_std = self._rotated_petz(k, kraus, sigma, 0.0)
        f_sigma_std = self._prior_fidelity(k, rec_std, a_ops)
        best_t, best_rot_rec, best_rot_f = 0.0, rec_std, f_sigma_std
        for t_val in np.linspace(-2.0, 2.0, 25):
            r_try = self._rotated_petz(k, kraus, sigma, float(t_val))
            f_try = self._prior_fidelity(k, r_try, a_ops)
            if f_try > best_rot_f:
                best_t, best_rot_rec, best_rot_f = float(t_val), r_try, f_try

        rec_polar = self._polar_mm(k, best_rot_rec, a_ops, n_iters=18)
        f_sigma_polar = self._prior_fidelity(k, rec_polar, a_ops)
        polar_cptp_err = _cptp_error(k, rec_polar)

        # Draw holdout states only after the recovery operators have been fitted.
        vectors = k.array(
            np.stack([rng.standard_normal(4) + 1j * rng.standard_normal(4) for _ in range(24)])
        )
        psi = k.matmul(vectors, k.psd_power(sigma, 0.5).T)
        psi /= xp.linalg.norm(psi, axis=1)[:, None]
        rho = psi[..., :, None] * psi.conj()[..., None, :]
        noisy = k.kraus(rho, kraus)
        std_out = k.kraus(noisy, rec_std)
        pol_out = k.kraus(noisy, rec_polar)
        blind_raw, blind_std, blind_polar = (
            float(trace(k.matmul(rho, states)).real.mean()) for states in (noisy, std_out, pol_out)
        )
        infid_reduction = ((1.0 - blind_std) - (1.0 - blind_polar)) / max(1e-12, 1.0 - blind_std)

        n_fock = 11
        bos_kraus = k.array(np.stack(self.build_bosonic_photon_loss(n_fock=n_fock, gamma=0.015)))
        kl_kraus = bos_kraus[:3]
        prod_ops = k.matmul(adjoint(kl_kraus)[:, None], kl_kraus).reshape(-1, n_fock, n_fock)

        v0 = np.zeros((n_fock, 2), dtype=np.complex128)
        v0[0, 0] = 1.0 / math.sqrt(2.0)
        v0[4, 0] = 1.0 / math.sqrt(2.0)
        v0[2, 1] = 1.0
        perturbation = rng.standard_normal((n_fock, 2)) + 1j * rng.standard_normal((n_fock, 2))
        v_init = k.polar(k.array(v0 + 0.18 * perturbation))
        kl_before, _ = self._kl_residual_and_grad(v_init, prod_ops)

        sigma_code = k.matmul(v_init, adjoint(v_init)) / 2.0
        rec_b = self._rotated_petz(k, bos_kraus, sigma_code, 0.0)

        def products(rec):
            return k.matmul(rec[:, None], bos_kraus).reshape(-1, n_fock, n_fock)

        f_ent_before, _ = self._fent_and_grad(v_init, products(rec_b))

        v_cur = v_init
        for mu in (20.0, 12.0, 8.0):
            for _outer in range(12):
                a_bos = k.matmul(k.matmul(bos_kraus, v_cur), adjoint(v_cur)) / 2.0
                rec_b = self._polar_mm(k, rec_b, a_bos, n_iters=5)
                rec_products = products(rec_b)

                step = 0.5
                prev_v = None
                prev_rgrad = None
                for _inner in range(14):
                    f_val, g_f = self._fent_and_grad(v_cur, rec_products)
                    kl_val, g_kl_sq = self._kl_residual_and_grad(v_cur, prod_ops)
                    obj = f_val - mu * (kl_val**2)
                    egrad = g_f - mu * g_kl_sq
                    rgrad = egrad - k.matmul(v_cur, _hermitianize(k.matmul(adjoint(v_cur), egrad)))
                    gnorm2 = float((xp.abs(rgrad) ** 2).sum())
                    if gnorm2 < 1e-14:
                        break
                    if prev_v is not None and prev_rgrad is not None:
                        sv = v_cur - prev_v
                        yk = prev_rgrad - rgrad
                        denom = float((sv.conj() * yk).sum().real)
                        if denom > 1e-12:
                            step = float(np.clip(float((xp.abs(sv) ** 2).sum()) / denom, 1e-3, 2.5))
                    alpha = step
                    for _ls in range(8):
                        v_try = k.polar(v_cur + alpha * rgrad)
                        f_try, _ = self._fent_and_grad(v_try, rec_products)
                        kl_try, _ = self._kl_residual_and_grad(v_try, prod_ops)
                        obj_try = f_try - mu * (kl_try**2)
                        if obj_try >= obj + 1e-4 * alpha * gnorm2:
                            prev_v, prev_rgrad, v_cur = v_cur, rgrad, v_try
                            break
                        alpha *= 0.5
                    else:
                        break

        a_bos = k.matmul(k.matmul(bos_kraus, v_cur), adjoint(v_cur)) / 2.0
        rec_b = self._polar_mm(k, rec_b, a_bos, n_iters=10)
        kl_after, _ = self._kl_residual_and_grad(v_cur, prod_ops)
        f_ent_after, _ = self._fent_and_grad(v_cur, products(rec_b))
        stiefel_err = float(xp.linalg.norm(k.matmul(adjoint(v_cur), v_cur) - k.eye(2)))
        seesaw_cptp_err = _cptp_error(k, rec_b)

        return {
            "f_sigma_std": f_sigma_std,
            "f_sigma_rot_best": best_rot_f,
            "rot_best_t": best_t,
            "f_sigma_polar": f_sigma_polar,
            "blind_raw_fid": blind_raw,
            "blind_std_petz_fid": blind_std,
            "blind_polar_petz_fid": blind_polar,
            "polar_infidelity_reduction": infid_reduction,
            "polar_cptp_err": polar_cptp_err,
            "bosonic_kl_before": kl_before,
            "bosonic_kl_after": kl_after,
            "bosonic_f_ent_before": f_ent_before,
            "bosonic_f_ent_after": f_ent_after,
            "bosonic_stiefel_err": stiefel_err,
            "bosonic_cptp_err": seesaw_cptp_err,
        }


# ---------------------------------------------------------------------------
# Component 2: Zero-Forgetting 4-Task Overparameterized SU(8) Continual Engine
# ---------------------------------------------------------------------------


class ZeroForgettingSU8ContinualEngine(_ClosedLoopStudy):
    """Train a shared SU(8) model on four tasks using Fisher geometry and replay."""

    def __init__(self, *, backend: str = "auto") -> None:
        super().__init__(backend=backend)
        paulis = _make_pauli_dict()
        xyz = ["X", "Y", "Z"]
        one_body: list[np.ndarray] = []
        for q in range(3):
            for p in xyz:
                ops = ["I", "I", "I"]
                ops[q] = p
                one_body.append(_kron3(paulis[ops[0]], paulis[ops[1]], paulis[ops[2]]))

        two_body: list[np.ndarray] = []
        for q1, q2 in ((0, 1), (1, 2), (0, 2)):
            for p1 in xyz:
                for p2 in xyz:
                    ops = ["I", "I", "I"]
                    ops[q1] = p1
                    ops[q2] = p2
                    two_body.append(_kron3(paulis[ops[0]], paulis[ops[1]], paulis[ops[2]]))

        three_body: list[np.ndarray] = []
        for p1 in xyz:
            for p2 in xyz:
                for p3 in xyz:
                    three_body.append(_kron3(paulis[p1], paulis[p2], paulis[p3]))

        self.generators: list[np.ndarray] = one_body + two_body + three_body + one_body + two_body
        self.n_params = len(self.generators)  # 99

    def _forward_states(self, theta: np.ndarray, x_batch: np.ndarray) -> list[np.ndarray]:
        states = [x_batch]
        cur = x_batch
        for k in range(self.n_params):
            c = math.cos(float(theta[k]))
            s = math.sin(float(theta[k]))
            cur = c * cur - 1j * s * (cur @ self.generators[k].T)
            states.append(cur)
        return states

    def _predict_probs_and_acc(
        self, theta: np.ndarray, x_batch: np.ndarray, y_batch: np.ndarray
    ) -> tuple[np.ndarray, float]:
        psi = self._forward_states(theta, x_batch)[-1]
        p0 = np.clip(np.sum(np.abs(psi[:, :4]) ** 2, axis=1), 0.0, 1.0)
        preds = (p0 < 0.5).astype(int)
        acc = float(np.mean(preds == y_batch))
        return p0, acc

    def _task_grad(
        self, theta: np.ndarray, x_batch: np.ndarray, y_batch: np.ndarray
    ) -> tuple[float, np.ndarray]:
        states = self._forward_states(theta, x_batch)
        psi_out = states[-1]
        p0 = np.sum(np.abs(psi_out[:, :4]) ** 2, axis=1)
        target_p0 = 1.0 - y_batch.astype(np.float64)
        diff = p0 - target_p0
        loss = float(np.mean(diff**2))
        bsz = float(x_batch.shape[0])

        chi = np.zeros_like(psi_out)
        chi[:, :4] = ((2.0 / bsz) * diff[:, None]) * psi_out[:, :4]

        grad = np.zeros(self.n_params, dtype=np.float64)
        for k in range(self.n_params - 1, -1, -1):
            g_k = self.generators[k]
            g_psi = states[k + 1] @ g_k.T
            grad[k] = float(2.0 * np.real(np.sum(np.conj(chi) * (-1j * g_psi))))
            c = math.cos(float(theta[k]))
            s = math.sin(float(theta[k]))
            chi = c * chi + 1j * s * (chi @ g_k.T)
        return loss, grad

    def _replay_grad(
        self,
        theta: np.ndarray,
        anchor_x: np.ndarray,
        anchor_psi_ref: np.ndarray,
        anchor_p0_ref: np.ndarray,
        fid_weight: float,
        distill_weight: float,
    ) -> np.ndarray:
        a_states = self._forward_states(theta, anchor_x)
        a_out = a_states[-1]
        m_anc = float(anchor_x.shape[0])
        chi_a = np.zeros_like(a_out)

        if fid_weight > 0.0:
            ov = np.sum(np.conj(anchor_psi_ref) * a_out, axis=1)
            chi_a += -(fid_weight / m_anc) * (ov[:, None] * anchor_psi_ref)

        if distill_weight > 0.0:
            a_p0 = np.sum(np.abs(a_out[:, :4]) ** 2, axis=1)
            a_diff = a_p0 - anchor_p0_ref
            chi_a[:, :4] += ((2.0 * distill_weight / m_anc) * a_diff[:, None]) * a_out[:, :4]

        grad = np.zeros(self.n_params, dtype=np.float64)
        for k in range(self.n_params - 1, -1, -1):
            g_k = self.generators[k]
            g_psi = a_states[k + 1] @ g_k.T
            grad[k] = float(2.0 * np.real(np.sum(np.conj(chi_a) * (-1j * g_psi))))
            c = math.cos(float(theta[k]))
            s = math.sin(float(theta[k]))
            chi_a = c * chi_a + 1j * s * (chi_a @ g_k.T)
        return grad

    def _compute_full_sld_qfim(self, theta: np.ndarray, x_batch: np.ndarray) -> np.ndarray:
        xs = x_batch[:12]
        bsz = xs.shape[0]
        states = self._forward_states(theta, xs)
        psi_final = states[-1]

        u_after = np.eye(8, dtype=np.complex128)
        dpsi = np.zeros((self.n_params, bsz, 8), dtype=np.complex128)
        for k in range(self.n_params - 1, -1, -1):
            g_k = self.generators[k]
            local_deriv = -1j * (states[k + 1] @ g_k.T)
            dpsi[k] = local_deriv @ u_after.T
            c = math.cos(float(theta[k]))
            s = math.sin(float(theta[k]))
            u_k = c * np.eye(8, dtype=np.complex128) - 1j * s * g_k
            u_after = u_after @ u_k

        return self._kernels.pure_sld_qfim(psi_final, dpsi)

    @staticmethod
    def _build_4_tasks(
        rng: np.random.Generator,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Generate 4 jointly representable, non-trivial entangled quantum tasks in C^8.

        An unknown global Haar unitary U_world in SU(8) rotates 4 distinct 2D sectors:
        Task t classifies U_world |t> (class 0) vs U_world |t + 4> (class 1) under
        realistic coherent state dispersion. A single unitary U = U_world^H solves all
        4 tasks simultaneously, isolating true continual-learning forgetting vs plasticity.
        """
        h_raw = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        q_mat, r_mat = np.linalg.qr(h_raw)
        phases = np.diag(r_mat) / np.maximum(np.abs(np.diag(r_mat)), 1e-12)
        u_world = q_mat * phases

        tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for task in range(4):

            def _sample_split(n_per_class: int, task_index: int) -> tuple[np.ndarray, np.ndarray]:
                xs = []
                ys = []
                for cls in (0, 1):
                    idx = task_index + 4 * cls
                    base = u_world[:, idx]
                    for _ in range(n_per_class):
                        noise = 0.16 * (rng.standard_normal(8) + 1j * rng.standard_normal(8))
                        vec = base + noise
                        vec /= np.linalg.norm(vec)
                        xs.append(vec)
                        ys.append(cls)
                return np.array(xs, dtype=np.complex128), np.array(ys, dtype=int)

            x_tr, y_tr = _sample_split(12, task)
            x_te, y_te = _sample_split(10, task)
            tasks.append((x_tr, y_tr, x_te, y_te))
        return tasks

    def _run_regime(
        self,
        regime: str,
        tasks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        theta_init: np.ndarray,
    ) -> dict[str, float]:
        theta = theta_init.copy()
        n_tasks = len(tasks)
        acc_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)

        f_cum = np.zeros((self.n_params, self.n_params), dtype=np.float64)
        past_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        past_qewc_refs: list[tuple[np.ndarray, np.ndarray]] = []

        n_steps = 65
        lr_base = 0.20

        for t_idx, (x_tr, y_tr, _, _) in enumerate(tasks):
            p_null = np.eye(self.n_params, dtype=np.float64)
            if regime == "hybrid_nullspace_qfish" and t_idx > 0:
                evals, evecs = np.linalg.eigh(0.5 * (f_cum + f_cum.T))
                evals = np.clip(evals, 0.0, None)
                lmax = float(np.max(evals))
                gamma = 0.25 * max(lmax, 1e-6)
                weights = gamma / (evals + gamma)
                p_null = (evecs * weights) @ evecs.T

            anc_x = None
            anc_psi = None
            anc_p0 = None
            if regime == "hybrid_nullspace_qfish" and past_anchors:
                anc_x = np.vstack([a[0] for a in past_anchors])
                anc_psi = np.vstack([a[1] for a in past_anchors])
                anc_p0 = np.concatenate([a[2] for a in past_anchors])

            vel = np.zeros_like(theta)
            for step in range(n_steps):
                _, g_task = self._task_grad(theta, x_tr, y_tr)
                if regime == "diag_qewc" and past_qewc_refs:
                    g_pen = np.zeros_like(theta)
                    for th_star, f_t in past_qewc_refs:
                        g_pen += 0.45 * np.diag(f_t) * (theta - th_star)
                    grad = g_task + g_pen
                elif regime == "full_sld_qewc" and past_qewc_refs:
                    g_pen = np.zeros_like(theta)
                    for th_star, f_t in past_qewc_refs:
                        g_pen += 0.28 * (f_t @ (theta - th_star))
                    grad = g_task + g_pen
                elif regime == "hybrid_nullspace_qfish" and t_idx > 0:
                    # Spectral Soft Null-Space Quotient projection on new-task gradient
                    # + unprojected Fidelity-Anchored Quantum Functional Replay
                    g_rep = self._replay_grad(
                        theta, anc_x, anc_psi, anc_p0, fid_weight=0.85, distill_weight=1.60
                    )
                    grad = (p_null @ g_task) + g_rep
                else:
                    grad = g_task

                lr = lr_base * (0.985**step)
                vel = 0.55 * vel + grad
                theta = theta - lr * vel

            for j in range(t_idx + 1):
                _, acc_j = self._predict_probs_and_acc(theta, tasks[j][2], tasks[j][3])
                acc_mat[t_idx, j] = acc_j

            if regime in ("diag_qewc", "full_sld_qewc", "hybrid_nullspace_qfish"):
                f_task = self._compute_full_sld_qfim(theta, x_tr)
                f_cum += f_task
                past_qewc_refs.append((theta.copy(), f_task))

            if regime == "hybrid_nullspace_qfish":
                idx0 = np.where(y_tr == 0)[0][:4]
                idx1 = np.where(y_tr == 1)[0][:4]
                idx = np.concatenate([idx0, idx1])
                x_anc = x_tr[idx]
                psi_anc = self._forward_states(theta, x_anc)[-1]
                p0_anc = np.sum(np.abs(psi_anc[:, :4]) ** 2, axis=1)
                past_anchors.append((x_anc, psi_anc, p0_anc))

        final_acc = float(np.mean(acc_mat[n_tasks - 1, :]))
        bwt = float(np.mean([acc_mat[n_tasks - 1, j] - acc_mat[j, j] for j in range(n_tasks - 1)]))
        return {"acc": final_acc, "bwt": bwt}

    def run(self, seed: int = 21) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        tasks = self._build_4_tasks(rng)
        theta_init = rng.normal(0.0, 0.12, size=self.n_params)

        naive = self._run_regime("naive", tasks, theta_init)
        diag = self._run_regime("diag_qewc", tasks, theta_init)
        full = self._run_regime("full_sld_qewc", tasks, theta_init)
        hybrid = self._run_regime("hybrid_nullspace_qfish", tasks, theta_init)

        return {
            "su8_n_params": float(self.n_params),
            "su8_lie_dim": 63.0,
            "su8_naive_acc": naive["acc"],
            "su8_naive_bwt": naive["bwt"],
            "su8_diag_qewc_acc": diag["acc"],
            "su8_diag_qewc_bwt": diag["bwt"],
            "su8_full_qewc_acc": full["acc"],
            "su8_full_qewc_bwt": full["bwt"],
            "su8_hybrid_qfish_acc": hybrid["acc"],
            "su8_hybrid_qfish_bwt": hybrid["bwt"],
        }


# ---------------------------------------------------------------------------
# Component 3: Closed-Loop Pure-Quantum SSL Transfer & Active Learning
# ---------------------------------------------------------------------------


class ClosedLoopQuantumSSLAndActiveEngine(_ClosedLoopStudy):
    """Evaluate subspace transfer and active labeling on synthetic state ensembles."""

    @staticmethod
    def _sample_subspace_states(
        rng: np.random.Generator,
        d_total: int,
        d_sig: int,
        class_protos: Sequence[np.ndarray],
        n_per_class: int,
        nuisance_weight: float = 0.80,
        sig_jitter: float = 0.10,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        states: list[np.ndarray] = []
        labels: list[int] = []
        d_nuis = d_total - d_sig
        for c_idx, proto in enumerate(class_protos):
            for _ in range(n_per_class):
                z_s = rng.standard_normal(d_sig) + 1j * rng.standard_normal(d_sig)
                psi_s = proto + sig_jitter * z_s
                psi_s /= np.linalg.norm(psi_s)
                rho_s = np.outer(psi_s, psi_s.conj())

                z_n = rng.standard_normal(d_nuis) + 1j * rng.standard_normal(d_nuis)
                z_n /= np.linalg.norm(z_n)
                rho_n = np.outer(z_n, z_n.conj())

                rho = np.zeros((d_total, d_total), dtype=np.complex128)
                rho[:d_sig, :d_sig] = (1.0 - nuisance_weight) * rho_s
                rho[d_sig:, d_sig:] = nuisance_weight * rho_n
                states.append(_hermitianize(rho))
                labels.append(c_idx)
        return states, np.array(labels, dtype=int)

    def classifier(self, circuit=None, *, wires=None, max_memory_mb=256) -> QuantumStateClassifier:
        """Use the study's Bures classifier on labeled states or a circuit feature map."""
        return QuantumStateClassifier(
            circuit, wires=wires, backend=self.backend, max_memory_mb=max_memory_mb
        )

    def _bw_barycenter_classify(self, train_states, train_labels, test_states, test_labels):
        k = self._kernels
        centers = k.xp.stack(
            [k.bures_barycenter(train_states[train_labels == c]) for c in range(4)]
        )
        distances = k.host(k.bures_distances(test_states, centers))
        return float(np.mean(distances.argmin(axis=1) == test_labels))

    def _pgm_povm_classify(self, train_states, train_labels, test_states, test_labels):
        """Pure Born-rule Pretty Good Measurement (PGM) POVM classification."""
        k = self._kernels
        dim = train_states.shape[-1]
        eye = k.eye(dim)
        class_means = []
        for c in range(4):
            selected = train_states[train_labels == c]
            class_means.append(selected.mean(axis=0) if len(selected) else eye / dim)
        means = k.xp.stack(class_means) + (1e-6 / 4) * eye
        inv_half = k.psd_power(means.sum(axis=0), -0.5)
        povms = _hermitianize(k.sandwich(inv_half, means))
        predictions = k.host(k.born(test_states, povms)).argmax(axis=1)
        return float(np.mean(predictions == test_labels))

    def run(self, seed: int = 21) -> dict[str, float]:
        rng = np.random.default_rng(seed)

        # --- Part 3A: Closed-Form HS Contrastive Pretraining -> OOD Few-Shot BW Transfer ---
        k = self._kernels
        xp = k.xp
        d_total, d_sig = 12, 4
        h_mix = rng.standard_normal((d_total, d_total)) + 1j * rng.standard_normal(
            (d_total, d_total)
        )
        u_mix = k.array(np.linalg.qr(h_mix)[0])

        def _rotate(states):
            return _hermitianize(k.sandwich(u_mix, k.array(np.stack(states))))

        pre_protos = [np.eye(d_sig, dtype=np.complex128)[i] for i in range(d_sig)]
        n_pairs = 120
        pos_a: list[np.ndarray] = []
        pos_b: list[np.ndarray] = []
        for i in range(n_pairs):
            p_vec = pre_protos[i % d_sig]
            s_a, _ = self._sample_subspace_states(
                rng, d_total, d_sig, [p_vec], 1, nuisance_weight=0.80, sig_jitter=0.08
            )
            s_b, _ = self._sample_subspace_states(
                rng, d_total, d_sig, [p_vec], 1, nuisance_weight=0.80, sig_jitter=0.08
            )
            pos_a.append(s_a[0])
            pos_b.append(s_b[0])

        pos_a_rot, pos_b_rot = _rotate(pos_a), _rotate(pos_b)
        all_pre = xp.concatenate((pos_a_rot, pos_b_rot), axis=0)
        pos_diff = pos_a_rot - pos_b_rot
        all_diff = all_pre - all_pre.mean(axis=0)
        m_pos = _hermitianize(k.matmul(pos_diff, pos_diff).mean(axis=0))
        m_tot = _hermitianize(k.matmul(all_diff, all_diff).mean(axis=0))

        w_inv_half = k.psd_power(m_pos + 1e-4 * k.eye(d_total), -0.5)
        gen_mat = _hermitianize(k.sandwich(w_inv_half, m_tot))
        _, evecs = xp.linalg.eigh(gen_mat)
        v_pre = k.polar(k.matmul(w_inv_half, evecs[:, -d_sig:]))

        h4 = (
            np.array(
                [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
                dtype=np.complex128,
            )
            / 2.0
        )
        ood_protos = [h4[i] for i in range(4)]

        ood_tr_raw, ood_y_tr = self._sample_subspace_states(
            rng, d_total, d_sig, ood_protos, n_per_class=2, nuisance_weight=0.82, sig_jitter=0.10
        )
        ood_te_raw, ood_y_te = self._sample_subspace_states(
            rng, d_total, d_sig, ood_protos, n_per_class=25, nuisance_weight=0.82, sig_jitter=0.10
        )
        ood_tr = _rotate(ood_tr_raw)
        ood_te = _rotate(ood_te_raw)

        ood_scratch_acc = self._bw_barycenter_classify(ood_tr, ood_y_tr, ood_te, ood_y_te)

        def _compress(states):
            compressed = _hermitianize(k.sandwich(adjoint(v_pre), states))
            mass = xp.clip(trace(compressed).real, 1e-12, None)
            return compressed / mass[:, None, None]

        ood_ssl_acc = self._bw_barycenter_classify(
            _compress(ood_tr), ood_y_tr, _compress(ood_te), ood_y_te
        )
        ood_transfer_gain = ood_ssl_acc - ood_scratch_acc

        # --- Part 3B: Closed-Loop Pure-Quantum Active Learning (Low-Budget Query Regime) ---
        d_al = 4
        u_al, _ = np.linalg.qr(
            rng.standard_normal((d_al, d_al)) + 1j * rng.standard_normal((d_al, d_al))
        )
        al_protos = [u_al[:, i] for i in range(4)]

        pool_states: list[np.ndarray] = []
        pool_labels: list[int] = []
        counts = (60, 12, 12, 12)
        for c_idx, cnt in enumerate(counts):
            for _ in range(cnt):
                jit = 0.24 if c_idx == 0 else 0.16
                psi = al_protos[c_idx] + jit * (
                    rng.standard_normal(d_al) + 1j * rng.standard_normal(d_al)
                )
                psi /= np.linalg.norm(psi)
                p_mix = 0.18 if c_idx == 0 else 0.08
                rho = (1.0 - p_mix) * np.outer(psi, psi.conj()) + p_mix * np.eye(d_al) / d_al
                pool_states.append(_hermitianize(rho))
                pool_labels.append(c_idx)
        pool_labels_arr = np.array(pool_labels, dtype=int)

        al_test_states: list[np.ndarray] = []
        al_test_labels: list[int] = []
        for c_idx in range(4):
            for _ in range(30):
                psi = al_protos[c_idx] + 0.22 * (
                    rng.standard_normal(d_al) + 1j * rng.standard_normal(d_al)
                )
                psi /= np.linalg.norm(psi)
                rho = 0.90 * np.outer(psi, psi.conj()) + 0.10 * np.eye(d_al) / d_al
                al_test_states.append(_hermitianize(rho))
                al_test_labels.append(c_idx)
        al_test_labels_arr = np.array(al_test_labels, dtype=int)

        h_probe = u_al @ np.diag([1.5, 0.5, -0.5, -1.5]).astype(np.complex128) @ u_al.conj().T

        seed_idx = [0, 60]
        budget = 5  # Low-budget active learning regime

        n_pool = len(pool_states)
        pool = k.array(np.stack(pool_states))
        test = k.array(np.stack(al_test_states))
        gram_hs = k.host(k.overlap_gram(pool.reshape(n_pool, -1)).real)
        qfi_cache = k.host(_sld_qfi_density(k, pool, k.array(h_probe)))

        labeled = list(seed_idx)
        unlabeled = [i for i in range(n_pool) if i not in labeled]
        active_curve: list[float] = []
        lam_reg = 0.05

        for _ in range(budget):
            l_idx = np.array(labeled, dtype=int)
            k_ll = gram_hs[np.ix_(l_idx, l_idx)] + lam_reg * np.eye(len(labeled))
            k_ll_inv = np.linalg.inv(k_ll)
            l_states = [pool_states[i] for i in labeled]
            base_chi = _holevo_chi_bits(l_states)

            best_u = unlabeled[0]
            best_score = -1.0
            for u in unlabeled:
                k_ul = gram_hs[u, l_idx]
                schur = max(0.0, float(gram_hs[u, u] - k_ul @ k_ll_inv @ k_ul))
                d_opt = math.log1p(schur / lam_reg)
                delta_chi = max(1e-4, _holevo_chi_bits(l_states + [pool_states[u]]) - base_chi)
                score = d_opt * delta_chi * math.sqrt(qfi_cache[u] + 1e-6)
                if score > best_score:
                    best_score = score
                    best_u = u

            labeled.append(best_u)
            unlabeled.remove(best_u)
            acc_now = self._pgm_povm_classify(
                pool[labeled],
                pool_labels_arr[labeled],
                test,
                al_test_labels_arr,
            )
            active_curve.append(acc_now)

        # Uniform random baseline averaged over 8 seeds up to 10 queries to measure queries-to-85%
        rand_curves = []
        for r_seed in range(8):
            r_rng = np.random.default_rng(100 + r_seed)
            r_lab = list(seed_idx)
            r_unlab = [i for i in range(n_pool) if i not in r_lab]
            r_rng.shuffle(r_unlab)
            curve = []
            for step in range(10):
                r_lab.append(r_unlab[step])
                acc_r = self._pgm_povm_classify(
                    pool[r_lab],
                    pool_labels_arr[r_lab],
                    test,
                    al_test_labels_arr,
                )
                curve.append(acc_r)
            rand_curves.append(curve)
        mean_rand_curve = np.mean(np.array(rand_curves), axis=0)

        target_acc = 0.85
        active_q_to_target = next(
            (i + 1 for i, a in enumerate(active_curve) if a >= target_acc), budget
        )
        rand_q_to_target = next(
            (i + 1 for i, a in enumerate(mean_rand_curve) if a >= target_acc), 11
        )

        return {
            "ssl_ood_scratch_acc": ood_scratch_acc,
            "ssl_ood_pretrained_acc": ood_ssl_acc,
            "ssl_ood_transfer_gain": ood_transfer_gain,
            "active_final_acc": float(active_curve[-1]),
            "random_final_acc": float(mean_rand_curve[budget - 1]),
            "active_acc_gain": float(active_curve[-1] - mean_rand_curve[budget - 1]),
            "active_queries_to_85": float(active_q_to_target),
            "random_queries_to_85": float(rand_q_to_target),
        }


# ---------------------------------------------------------------------------
# Component 4: Associative memory and subword encoding
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QAMReadout:
    """Noise probabilities, readout standard deviation and independent trials per label."""

    p_flip: float
    p_depolarize: float
    readout_std: float
    trials_per_class: int

    def __post_init__(self):
        if not (0 <= real(self.p_flip) <= 1 and 0 <= real(self.p_depolarize) <= 1):
            raise ValidationError("Readout channel probabilities must lie in [0, 1].")
        if real(self.readout_std) < 0:
            raise ValidationError("Readout standard deviation must be nonnegative.")
        integer(self.trials_per_class, "trials_per_class", 1)


class ClosedLoopQAMDenoisedPipeline(_ClosedLoopStudy):
    """Study associative memory denoising and subword encoding on simulated states."""

    def to_circuit(self, n_classes: int, *, max_memory_mb: float | None = None) -> Circuit:
        """Use a low-order noise bit and leave unused basis states unchanged."""
        kraus, _ = self.build_unconditional_multibasin_qam_kraus(
            n_classes, max_memory_mb=max_memory_mb
        )
        width = (kraus[0].shape[0] - 1).bit_length()
        return Circuit(width).channel(kraus, *range(width))

    @staticmethod
    def build_unconditional_multibasin_qam_kraus(
        n_classes: int, *, max_memory_mb: float | None = None
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build the reset channel and one success projector per label."""
        count = integer(n_classes, "n_classes", 1)
        d = 2 << (count - 1).bit_length()
        require_bytes(
            16 * (6 * count + 10) * d * d, budget_bytes(max_memory_mb), "Associative memory channel"
        )
        keep = np.eye(d, dtype=np.complex128)
        kraus = [keep]
        povms = []
        for c in range(count):
            idx = 2 * c
            keep[idx + 1, idx + 1] = 0
            jump = np.zeros_like(keep)
            jump[idx, idx + 1] = 1
            kraus.append(jump)
            success = np.zeros_like(keep)
            success[idx, idx] = 1
            povms.append(success)
        return kraus, povms

    def encode_subword_state(
        self, phrase: str, dim: int, *, max_memory_mb: float | None = None
    ) -> np.ndarray:
        """Encode a phrase as a density matrix using a path-ordered SU(d) product."""
        psi = self._kernels.host(self._encode_subwords([phrase], dim, budget_bytes(max_memory_mb)))[
            0
        ]
        return np.outer(psi, psi.conj())

    def _encode_subwords(self, phrases: Sequence[str], dim: int, budget: int):
        k = self._kernels
        dim = lie_workspace(dim, budget)
        paths = [
            [
                (word[i : i + 3], 0.55 * math.exp(-0.55 * i))
                for word in phrase.lower().split()
                for i in range(max(1, len(word) - 2))
            ]
            for phrase in phrases
        ]
        length = max(map(len, paths))
        n = len(paths)
        require_bytes(
            16 * (dim**4 * 2 + (10 * max(length, 1) + 4) * n * dim**2),
            budget,
            "Subword state preparation",
        )
        basis = 2 * _su4_basis() if dim == 4 else hermitian_basis(dim, normalized=False)
        psi = k.xp.broadcast_to(k.eye(dim)[:, :1], (n, dim, 1))
        if length:
            hamiltonians = np.zeros((n, length, dim, dim), dtype=np.complex128)
            cache = {}
            for row, path in enumerate(paths):
                for step, (ngram, angle) in enumerate(path):
                    if ngram not in cache:
                        if dim == 4:
                            # Preserve the two-qubit Pauli coordinates.
                            h = 2166136261
                            for ch in ngram.encode("utf-8"):
                                h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
                            coeffs = np.random.default_rng(h).normal(size=len(basis))
                            coeffs /= np.linalg.norm(coeffs)
                        else:
                            coeffs = token_coordinates(ngram, len(basis))
                        cache[ngram] = (coeffs @ basis.reshape(len(basis), -1)).reshape(dim, dim)
                    hamiltonians[row, step] = angle * cache[ngram]
            values, vectors = k.xp.linalg.eigh(k.array(hamiltonians))
            gates = k.matmul(vectors * k.xp.exp(-1j * values)[..., None, :], adjoint(vectors))
            for step in range(length):
                psi = k.matmul(gates[:, step], psi)
        return psi[..., 0]

    def run(
        self,
        data: TextStudyData,
        *,
        readout: QAMReadout,
        seed: int,
        max_memory_mb: float | None = None,
    ) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        k = self._kernels
        budget = budget_bytes(max_memory_mb)
        count = len(data.domain_names)
        d = 2 << (count - 1).bit_length()
        n_trials = count * int(readout.trials_per_class)
        require_bytes(
            16 * (12 * count + 12) * d * d + 64 * n_trials * count,
            budget,
            "Associative memory readout",
        )
        qam_ops, _ = self.build_unconditional_multibasin_qam_kraus(
            count, max_memory_mb=max_memory_mb
        )
        qam_cptp_err = _cptp_error(k, k.array(np.stack(qam_ops)))
        del qam_ops
        p_flip, p_dep = readout.p_flip, readout.p_depolarize
        labels = np.arange(n_trials) % count
        # The success projectors are diagonal. Under the reset channel their
        # adjoints sum both populations in each occupied basin. Coherences
        # never enter the trace, so no batch of dense noisy states is needed.
        populations = np.full((n_trials, count, 2), p_dep / d)
        populations[np.arange(n_trials), labels] += (1 - p_dep) * np.array([1 - p_flip, p_flip])
        noise = rng.normal(0.0, readout.readout_std, (n_trials, count))

        def measure(probs, noise, labels):
            fidelity = probs[np.arange(n_trials), labels].mean()
            accuracy = ((probs + noise).argmax(axis=1) == labels).mean()
            return float(accuracy), float(fidelity)

        raw_acc, raw_fid = measure(populations[:, :, 0], noise, labels)
        qam_acc, qam_fid = measure(populations.sum(axis=-1), noise, labels)
        del populations, noise, labels

        training, labels = zip(*data.training, strict=True)
        queries, expected_labels = zip(*data.evaluation, strict=True)
        dim = max(2, count)
        probes = [t for pair in data.order_pairs for t in pair]
        size = len(training) + len(queries) + len(probes)
        state_bytes = 16 * size * dim
        require_bytes(4 * state_bytes + 48 * len(training), budget, "Subword readout")
        states = self._encode_subwords([*training, *queries, *probes], dim, budget)
        prototypes = states[: len(training)]
        rho_test = states[len(training) : len(training) + len(queries)]
        pairs = states[-len(probes) :]
        # On pure states the squared Bures distance is 2 - 2 |<x|y>|.
        # Block the query axis to avoid a full query-by-training matrix.
        chunk = max(1, (budget - 4 * state_bytes) // (48 * len(training)))
        nearest = []
        for start in range(0, len(queries), chunk):
            overlaps = k.matmul(rho_test[start : start + chunk], adjoint(prototypes))
            nearest.extend(k.host(k.xp.abs(overlaps).argmax(axis=1)))
        pred = np.asarray(labels)[nearest]
        oov_acc = float(np.mean(pred == expected_labels))
        overlaps = k.xp.abs((pairs[::2].conj() * pairs[1::2]).sum(axis=-1))
        order_dist = float(k.xp.sqrt(k.xp.clip(2.0 - 2.0 * overlaps**2, 0.0, None)).mean())

        return {
            "qam_cptp_err": qam_cptp_err,
            "qam_raw_noisy_acc": raw_acc,
            "qam_denoised_acc": qam_acc,
            "qam_acc_gain": qam_acc - raw_acc,
            "qam_raw_fid": raw_fid,
            "qam_denoised_fid": qam_fid,
            "subword_oov_acc": oov_acc,
            "subword_order_dist": order_dist,
        }


# ---------------------------------------------------------------------------
# Unified HQ-QID Report & Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OmegaClosedLoopReport:
    # Component 1: Adaptive Mirrored Polar-MM Petz & KL-Collapse Seesaw
    f_sigma_std: float
    f_sigma_rot_best: float
    rot_best_t: float
    f_sigma_polar: float
    blind_raw_fid: float
    blind_std_petz_fid: float
    blind_polar_petz_fid: float
    polar_infidelity_reduction: float
    polar_cptp_err: float
    bosonic_kl_before: float
    bosonic_kl_after: float
    bosonic_f_ent_before: float
    bosonic_f_ent_after: float
    bosonic_stiefel_err: float
    bosonic_cptp_err: float

    # Component 2: Zero-Forgetting 4-Task Overparameterized SU(8) QCL
    su8_n_params: float
    su8_lie_dim: float
    su8_naive_acc: float
    su8_naive_bwt: float
    su8_diag_qewc_acc: float
    su8_diag_qewc_bwt: float
    su8_full_qewc_acc: float
    su8_full_qewc_bwt: float
    su8_hybrid_qfish_acc: float
    su8_hybrid_qfish_bwt: float

    # Component 3: Closed-Loop Quantum SSL Transfer & Active Learning
    ssl_ood_scratch_acc: float
    ssl_ood_pretrained_acc: float
    ssl_ood_transfer_gain: float
    active_final_acc: float
    random_final_acc: float
    active_acc_gain: float
    active_queries_to_85: float
    random_queries_to_85: float

    # Component 4: Closed-Loop QAM-Denoised Readout & Subword SU(4) OOV
    qam_cptp_err: float
    qam_raw_noisy_acc: float
    qam_denoised_acc: float
    qam_acc_gain: float
    qam_raw_fid: float
    qam_denoised_fid: float
    subword_oov_acc: float
    subword_order_dist: float

    def to_dict(self) -> dict[str, float]:
        """Return the study metrics as JSON-compatible numbers."""
        return asdict(self)


class QuantumOmegaClosedLoop:
    """Run the four local HQ-QID simulation studies and collect their metrics."""

    def __init__(self, *, backend: str = "auto") -> None:
        self.petz_kl = AdaptiveMirroredPetzAndKLSeesaw(backend=backend)
        self.qcl_su8 = ZeroForgettingSU8ContinualEngine(backend=backend)
        self.ssl_active = ClosedLoopQuantumSSLAndActiveEngine(backend=backend)
        self.qam_oov = ClosedLoopQAMDenoisedPipeline(backend=backend)

    @property
    def backend(self) -> str:
        """The selected execution backend."""
        return self.petz_kl.backend

    def run_full_closedloop_benchmark(
        self,
        data: TextStudyData,
        *,
        readout: QAMReadout,
        seed: int,
        max_memory_mb: float | None = None,
    ) -> OmegaClosedLoopReport:
        p1 = self.petz_kl.run(seed=seed)
        p2 = self.qcl_su8.run(seed=seed)
        p3 = self.ssl_active.run(seed=seed)
        p4 = self.qam_oov.run(data, seed=seed, readout=readout, max_memory_mb=max_memory_mb)
        return OmegaClosedLoopReport(**p1, **p2, **p3, **p4)
