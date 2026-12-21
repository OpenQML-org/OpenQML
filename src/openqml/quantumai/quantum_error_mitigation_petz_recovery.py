"""Petz recovery and Bayesian retrodiction for a supplied instrument.

Kraus matrices act on column kets. The transpose map is completed outside
the output support by preparing the prior. Uhlmann fidelity here is the
root fidelity used in the Bures distance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ._channel_validation import _check_identity, _density, _operators
from ._state_workspace import budget_bytes, require_bytes


@dataclass(frozen=True)
class PetzRecoveryResult:
    """Exact verification metrics for Petz transpose channel & Bayesian retrodiction."""

    tp_err: float
    choi_min_eigenvalue: float
    fixed_point_err: float
    relative_entropy_in: float
    relative_entropy_out: float
    dpi_drop_delta_d: float | None
    noisy_fidelity: float | None
    petz_recovered_fidelity: float
    fidelity_gain: float | None
    bures_distance: float
    recovered_state: np.ndarray
    functorial_composition_err: float
    bayesian_total_prob_err: float
    born_probs: tuple[float, ...]
    prior_probs: tuple[float, ...]
    posterior_states: tuple[np.ndarray | None, ...]


class PetzBayesianRetrodictionEngine:
    """Universal Petz transpose channel & reverse-time quantum Bayesian retrodiction engine."""

    @staticmethod
    def herm_sqrt_inv(mat: np.ndarray, tol: float = 1e-15) -> tuple[np.ndarray, np.ndarray]:
        m_h = 0.5 * (mat + mat.conj().T)
        evals, evecs = np.linalg.eigh(m_h)
        evals_pos = np.maximum(evals, 0.0)
        sqrt_m = (evecs * np.sqrt(evals_pos)) @ evecs.conj().T
        safe_evals = np.where(evals_pos > tol, evals_pos, 1.0)
        inv_sqrt_evals = np.where(evals_pos > tol, 1.0 / np.sqrt(safe_evals), 0.0)
        inv_sqrt_m = (evecs * inv_sqrt_evals) @ evecs.conj().T
        return sqrt_m, inv_sqrt_m

    @staticmethod
    def apply_channel(rho: np.ndarray, kraus_ops: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((kraus_ops[0].shape[0],) * 2, dtype=np.complex128)
        for k in kraus_ops:
            out += k @ rho @ k.conj().T
        return out

    @staticmethod
    def apply_adjoint(op: np.ndarray, kraus_ops: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((kraus_ops[0].shape[1],) * 2, dtype=np.complex128)
        for k in kraus_ops:
            out += k.conj().T @ op @ k
        return out

    def petz_kraus_ops(
        self, sigma: np.ndarray, kraus_ops: list[np.ndarray], *, max_memory_mb=None
    ) -> list[np.ndarray]:
        sqrt_sig, _ = self.herm_sqrt_inv(sigma)
        n_sig = self.apply_channel(sigma, kraus_ops)
        _, inv_sqrt_nsig = self.herm_sqrt_inv(n_sig)
        r_ops = [sqrt_sig @ k.conj().T @ inv_sqrt_nsig for k in kraus_ops]
        d_out = n_sig.shape[0]
        gram = sum((r.conj().T @ r for r in r_ops), np.zeros((d_out, d_out), dtype=np.complex128))
        rem = 0.5 * (
            (np.eye(d_out, dtype=np.complex128) - gram)
            + (np.eye(d_out, dtype=np.complex128) - gram).conj().T
        )
        e_rem, v_rem = np.linalg.eigh(rem)
        pos_rem = np.where(e_rem > 1e-12)[0]
        if len(pos_rem) > 0:
            sig_h = 0.5 * (sigma + sigma.conj().T)
            e_sig, v_sig = np.linalg.eigh(sig_h)
            pos_sig = np.where(e_sig > 1e-15)[0]
            require_bytes(
                16 * (len(r_ops) + len(pos_rem) * len(pos_sig)) * len(sigma) * d_out,
                budget_bytes(max_memory_mb),
                "Petz support completion",
            )
            sig_weights = e_sig[pos_sig] / max(float(np.sum(e_sig[pos_sig])), 1e-15)
            for idx_s, w_s in zip(pos_sig, sig_weights, strict=False):
                ket_s = v_sig[:, idx_s]
                for idx_r in pos_rem:
                    bra_r = v_rem[:, idx_r].conj()
                    r_ops.append(np.sqrt(w_s * float(e_rem[idx_r])) * np.outer(ket_s, bra_r))
        return r_ops

    def petz_recovery(
        self, y_state: np.ndarray, sigma: np.ndarray, kraus_ops: list[np.ndarray]
    ) -> np.ndarray:
        r_ops = self.petz_kraus_ops(sigma, kraus_ops)
        return self.apply_channel(y_state, r_ops)

    @staticmethod
    def quantum_relative_entropy(rho: np.ndarray, sigma: np.ndarray, tol: float = 1e-15) -> float:
        rho_h = 0.5 * (rho + rho.conj().T)
        sig_h = 0.5 * (sigma + sigma.conj().T)
        e_r, v_r = np.linalg.eigh(rho_h)
        e_s, v_s = np.linalg.eigh(sig_h)
        pos_r = e_r > tol
        if not np.any(pos_r):
            return 0.0
        r_pos = e_r[pos_r]
        overlap_sq = np.abs(v_r[:, pos_r].conj().T @ v_s) ** 2
        null_s = e_s <= tol
        if np.any(null_s) and float(np.dot(r_pos, np.sum(overlap_sq[:, null_s], axis=1))) > max(
            tol, 1e-12
        ):
            return float("inf")
        pos_s = ~null_s
        s_term = float(np.sum(r_pos * np.log(r_pos)))
        cross = float(np.dot(r_pos, overlap_sq[:, pos_s] @ np.log(e_s[pos_s])))
        return float(max(0.0, s_term - cross))

    def uhlmann_fidelity(self, rho: np.ndarray, tau: np.ndarray) -> float:
        def root(state):
            vals, vecs = np.linalg.eigh(0.5 * (state + state.conj().T))
            vals = np.where(vals > len(vals) * np.finfo(float).eps, vals, 0)
            return (vecs * np.sqrt(vals)) @ vecs.conj().T

        value = np.linalg.svd(root(rho) @ root(tau), compute_uv=False).sum()
        return float(np.clip(value, 0, 1))

    @staticmethod
    def choi_matrix(kraus_ops: list[np.ndarray]) -> np.ndarray:
        d_out, d_in = kraus_ops[0].shape
        j_mat = np.zeros((d_out * d_in, d_out * d_in), dtype=np.complex128)
        for k in kraus_ops:
            vec_k = k.reshape(-1, order="F")
            j_mat += np.outer(vec_k, vec_k.conj())
        return j_mat

    def run_petz_retrodiction_audit(
        self, *, state, reference, kraus, effects, max_memory_mb=None
    ) -> PetzRecoveryResult:
        """Recover a query and return the prior-conditioned states for each POVM outcome.

        Both inputs can be normalized kets or density matrices. The output
        dimension comes from the channel. Comparisons with the unrecovered
        state are defined only when both spaces have the same dimension.
        """
        prior = np.asarray(reference)
        if prior.ndim not in (1, 2) or len(prior) < 2:
            raise ValidationError("Supply a reference ket or density matrix.")
        d = len(prior)
        ops = _operators(kraus, "Kraus operators", d, square=False)
        out = ops.shape[1]
        povm = _operators(effects, "POVM effects", out, square=True)
        budget = budget_bytes(max_memory_mb)
        work = 16 * (48 * max(d, out) ** 2 + 5 * ops.size + 3 * povm.size + len(povm) * d * d)
        require_bytes(work, budget, "Petz recovery and posterior states")
        sigma = _density(prior, d)
        rho = _density(state, d)
        _check_identity(sum(k.conj().T @ k for k in ops), "Kraus operators must preserve trace.")
        _check_identity(povm.sum(axis=0), "The effects must sum to the identity.")
        if (
            not np.allclose(povm, povm.conj().transpose(0, 2, 1), atol=1e-10, rtol=0)
            or np.linalg.eigvalsh(povm).min() < -1e-10
        ):
            raise ValidationError("POVM effects must be positive semidefinite.")
        reverse = self.petz_kraus_ops(
            sigma, ops, max_memory_mb=(budget - work + ops.nbytes) / (1 << 20)
        )
        gram = sum(k.conj().T @ k for k in reverse)
        tp_err = float(np.linalg.norm(gram - np.eye(out)))
        # A Choi matrix is a sum of rank-one outer products. If the number
        # of terms is smaller than its dimension it has a null space.
        cp_min = 0.0
        if len(reverse) >= d * out:
            require_bytes(
                work + 16 * (len(reverse) * d * out + 4 * (d * out) ** 2),
                budget,
                "Petz Choi spectrum",
            )
            cp_min = float(np.linalg.eigvalsh(self.choi_matrix(reverse))[0])
        n_sigma = self.apply_channel(sigma, ops)
        n_rho = self.apply_channel(rho, ops)
        restored = self.apply_channel(n_rho, reverse)
        fixed_error = float(np.linalg.norm(self.apply_channel(n_sigma, reverse) - sigma))
        initial = self.quantum_relative_entropy(rho, sigma)
        final = self.quantum_relative_entropy(n_rho, n_sigma)
        drop = None if np.isinf(initial) and np.isinf(final) else initial - final
        f_raw = self.uhlmann_fidelity(rho, n_rho) if d == out else None
        f_rec = self.uhlmann_fidelity(rho, restored)

        sqrt_out, _ = self.herm_sqrt_inv(n_sigma)
        sqrt_in, _ = self.herm_sqrt_inv(sigma)
        prior_sum = np.zeros_like(sigma)
        posteriors = []
        prior_probs = []
        probs = []
        error = 0.0
        for effect in povm:
            p = max(float(np.trace(effect @ n_sigma).real), 0.0)
            probs.append(max(float(np.trace(effect @ n_rho).real), 0.0))
            prior_probs.append(p)
            if p <= np.finfo(float).eps:
                posteriors.append(None)
                continue
            posterior = self.apply_channel(sqrt_out @ effect @ sqrt_out / p, reverse)
            direct = sqrt_in @ self.apply_adjoint(effect, ops) @ sqrt_in / p
            posteriors.append(posterior)
            prior_sum += p * posterior
            error = max(error, float(np.linalg.norm(posterior - direct)))

        return PetzRecoveryResult(
            tp_err=tp_err,
            choi_min_eigenvalue=cp_min,
            fixed_point_err=fixed_error,
            relative_entropy_in=initial,
            relative_entropy_out=final,
            dpi_drop_delta_d=drop,
            noisy_fidelity=f_raw,
            petz_recovered_fidelity=f_rec,
            fidelity_gain=None if f_raw is None else f_rec - f_raw,
            bures_distance=float(np.sqrt(2 * (1 - f_rec))),
            recovered_state=restored,
            functorial_composition_err=error,
            bayesian_total_prob_err=float(np.linalg.norm(prior_sum - sigma)),
            born_probs=tuple(probs),
            prior_probs=tuple(prior_probs),
            posterior_states=tuple(posteriors),
        )


__all__ = ["PetzRecoveryResult", "PetzBayesianRetrodictionEngine"]
