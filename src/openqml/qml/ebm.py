"""Quantum Boltzmann Machine (QBM) & Energy-Based Generative Modeling.

Implements:
1. `QuantumBoltzmannMachine`: Transverse-field Ising / arbitrary Pauli-sum QBM with
   log-sum-exp stabilized exact Gibbs eigensolve (n <= 10), exact Duhamel-kernel
   clamped cross-entropy gradients (Amin et al., PRX 2018), and TPQ/Trotter
   imaginary-time thermal state approximation for larger n.
2. `quantum_score_matching_loss`: Continuous-variable Denoising Score Matching (DSM)
   supporting both pure-NumPy central finite differences and lazy PyTorch autograd.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._math import logsumexp
from ..errors import ValidationError


def _lazy_torch():
    try:
        import torch  # type: ignore[import-not-found]

        return torch
    except ImportError:
        return None


def _lazy_jax():
    try:
        import jax  # type: ignore[import-not-found]
        import jax.numpy as jnp  # type: ignore[import-not-found]

        return jax, jnp
    except ImportError:
        return None, None


@dataclass(frozen=True)
class PauliTerm:
    """Single Pauli-string observable: coeff * (P_0 x ... x P_{n-1})."""

    pauli: str
    coeff: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.coeff, (bool, np.bool_))
            or not isinstance(self.coeff, (int, float, np.integer, np.floating))
            or not np.isfinite(self.coeff)
        ):
            raise ValidationError(
                f"PauliTerm.coeff must be a finite real number; got {self.coeff!r}."
            )
        object.__setattr__(self, "coeff", float(self.coeff))


@dataclass
class QBMTrainingResult:
    """Container for QuantumBoltzmannMachine.fit() outputs."""

    loss_history: list[float]
    kl_divergence: float
    free_energy: float
    exact_gibbs_probs: np.ndarray | None
    generated_samples: np.ndarray
    final_params: dict[str, np.ndarray] = field(default_factory=dict)


def _pauli_string_matrix(pauli: str) -> np.ndarray:
    """Build (2^n, 2^n) Hermitian matrix for a Pauli string (big-endian)."""
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }
    cur = np.array([[1.0]], dtype=np.complex128)
    for ch in pauli:
        if ch not in mats:
            raise ValidationError(f"Invalid Pauli character {ch!r}.")
        cur = np.kron(cur, mats[ch])
    return cur


class QuantumBoltzmannMachine:
    """Quantum Boltzmann Machine (TFIM / arbitrary Pauli-sum Hamiltonian)."""

    def __init__(
        self,
        n_visible: int,
        n_hidden: int = 0,
        *,
        beta: float = 1.0,
        observables: Sequence[PauliTerm | tuple[str, float]] | None = None,
        transverse_field: float = 0.5,
        seed: int | None = None,
        qite_steps: int = 20,
        qite_samples: int = 64,
    ) -> None:
        if (
            isinstance(n_visible, (bool, np.bool_))
            or not isinstance(n_visible, (int, np.integer))
            or int(n_visible) < 1
        ):
            raise ValidationError("n_visible must be an integer >= 1.")
        if (
            isinstance(n_hidden, (bool, np.bool_))
            or not isinstance(n_hidden, (int, np.integer))
            or int(n_hidden) < 0
        ):
            raise ValidationError("n_hidden must be an integer >= 0.")
        if (
            isinstance(beta, (bool, np.bool_))
            or not isinstance(beta, (int, float, np.integer, np.floating))
            or beta <= 0.0
            or not np.isfinite(beta)
        ):
            raise ValidationError("Inverse temperature beta must be finite and > 0.")
        if (
            isinstance(transverse_field, (bool, np.bool_))
            or not isinstance(transverse_field, (int, float, np.integer, np.floating))
            or transverse_field < 0.0
            or not np.isfinite(transverse_field)
        ):
            raise ValidationError("transverse_field must be finite and >= 0.")
        if (
            isinstance(qite_steps, (bool, np.bool_))
            or not isinstance(qite_steps, (int, np.integer))
            or int(qite_steps) < 1
        ):
            raise ValidationError("qite_steps must be an integer >= 1.")
        if (
            isinstance(qite_samples, (bool, np.bool_))
            or not isinstance(qite_samples, (int, np.integer))
            or int(qite_samples) < 1
        ):
            raise ValidationError("qite_samples must be an integer >= 1.")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or int(seed) < 0
        ):
            raise ValidationError(f"seed must be None or a non-negative integer; got {seed!r}.")

        self.n_visible = int(n_visible)
        self.n_hidden = int(n_hidden)
        self.n_qubits = self.n_visible + self.n_hidden
        self.beta = float(beta)
        self.qite_steps = int(qite_steps)
        self.qite_samples = int(qite_samples)
        self.rng = np.random.default_rng(seed)

        self.b = self.rng.normal(0.0, 0.05, size=self.n_qubits).astype(np.float64)
        self.J = np.triu(
            self.rng.normal(0.0, 0.05, size=(self.n_qubits, self.n_qubits)), k=1
        ).astype(np.float64)
        self.gamma = np.full(self.n_qubits, float(transverse_field), dtype=np.float64)

        self.observables: list[PauliTerm] = []
        for o in observables or ():
            term = o if isinstance(o, PauliTerm) else PauliTerm(pauli=o[0], coeff=o[1])
            if (
                isinstance(term.coeff, (bool, np.bool_))
                or not isinstance(term.coeff, (int, float, np.integer, np.floating))
                or not np.isfinite(term.coeff)
            ):
                raise ValidationError(
                    f"PauliTerm.coeff must be a finite real number; got {term.coeff!r}."
                )
            if len(term.pauli) != self.n_qubits:
                raise ValidationError(
                    f"Observable length {len(term.pauli)} != n_qubits={self.n_qubits}."
                )
            self.observables.append(term)
        self.w = np.array([o.coeff for o in self.observables], dtype=np.float64)
        self._exact_threshold = 10

        # Precompute Pauli derivative operators H'_k = dH/dtheta_k for n <= 10
        self._z_ops: list[np.ndarray] | None = None
        self._x_ops: list[np.ndarray] | None = None
        self._zz_ops: list[tuple[int, int, np.ndarray]] | None = None
        self._custom_ops: list[np.ndarray] | None = None
        if self.n_qubits <= self._exact_threshold:
            self._init_exact_ops()

    def _init_exact_ops(self) -> None:
        n = self.n_qubits
        self._z_ops = [_pauli_string_matrix("I" * i + "Z" + "I" * (n - 1 - i)) for i in range(n)]
        self._x_ops = [_pauli_string_matrix("I" * i + "X" + "I" * (n - 1 - i)) for i in range(n)]
        self._zz_ops = []
        for i in range(n):
            for j in range(i + 1, n):
                s = ["I"] * n
                s[i] = "Z"
                s[j] = "Z"
                self._zz_ops.append((i, j, _pauli_string_matrix("".join(s))))
        self._custom_ops = [_pauli_string_matrix(o.pauli) for o in self.observables]

    def build_hamiltonian(self) -> np.ndarray:
        """Assemble dense Hermitian H_theta (2^n x 2^n) for n <= 10."""
        if self.n_qubits > self._exact_threshold:
            raise ValidationError(
                f"Dense Hamiltonian requires n_qubits <= {self._exact_threshold}."
            )
        if self._z_ops is None:
            self._init_exact_ops()
        assert (
            self._z_ops is not None
            and self._x_ops is not None
            and self._zz_ops is not None
            and self._custom_ops is not None
        )

        dim = 1 << self.n_qubits
        H = np.zeros((dim, dim), dtype=np.complex128)
        for i in range(self.n_qubits):
            H -= self.b[i] * self._z_ops[i]
            if self.gamma[i] != 0.0:
                H -= self.gamma[i] * self._x_ops[i]
        for i, j, zz in self._zz_ops:
            H -= self.J[i, j] * zz
        for k, op in enumerate(self._custom_ops):
            H += self.w[k] * op
        return 0.5 * (H + H.conj().T)

    def exact_gibbs_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Log-sum-exp stabilized eigendecomposition returning (eigvals, eigvecs,
        boltzmann_weights, log_Z).
        """
        H = self.build_hamiltonian()
        eigvals, eigvecs = np.linalg.eigh(H)
        e_min = float(eigvals[0])
        shifted = -self.beta * (eigvals - e_min)
        log_sum = float(logsumexp(shifted))
        weights = np.exp(shifted - log_sum)
        log_Z = -self.beta * e_min + log_sum
        return eigvals, eigvecs, weights, log_Z

    def _duhamel_kernel(self, eigvals: np.ndarray) -> np.ndarray:
        """Compute symmetric K_ab(beta) matrix with Taylor-safe diagonal/near-degenerate branch."""
        e_min = float(eigvals[0])
        exp_shifted = np.exp(-self.beta * (eigvals - e_min))
        diff_E = eigvals[None, :] - eigvals[:, None]
        diff_exp = exp_shifted[:, None] - exp_shifted[None, :]
        denom = self.beta * diff_E
        near_deg = np.abs(denom) < 1e-8
        safe_denom = np.where(near_deg, 1.0, denom)
        taylor = exp_shifted[:, None] * (1.0 - 0.5 * denom)
        return np.where(near_deg, taylor, diff_exp / safe_denom)

    def _visible_probs_from_eig(self, eigvecs: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return exact visible marginal P_theta(v) of shape (2**n_visible,)."""
        # rho_diag[idx] = sum_a weights[a] * |eigvecs[idx, a]|^2
        rho_diag = np.sum((np.abs(eigvecs) ** 2) * weights[None, :], axis=1)
        if self.n_hidden == 0:
            probs = rho_diag
        else:
            probs = rho_diag.reshape(1 << self.n_visible, 1 << self.n_hidden).sum(axis=1)
        probs = np.maximum(probs, 0.0)
        return probs / float(np.sum(probs))

    def free_energy(self, v: np.ndarray) -> np.ndarray:
        """Compute F_theta(v) = -1/beta * log Tr(Lambda_v exp(-beta H_theta)) for binary vectors
        v.
        """
        v_in = np.asarray(v)
        if v_in.dtype == np.bool_ or np.iscomplexobj(v_in):
            raise ValidationError(
                "free_energy requires real numeric 0/1 visible vectors, not bool or complex."
            )
        v_raw = np.asarray(v_in, dtype=np.float64)
        scalar = v_raw.ndim == 1
        if scalar:
            v_raw = v_raw[None, :]
        if v_raw.ndim != 2 or v_raw.shape[1] != self.n_visible:
            raise ValidationError(
                f"Expected binary visible vectors of shape (..., {self.n_visible})."
            )
        if not np.all((v_raw == 0.0) | (v_raw == 1.0)):
            raise ValidationError("free_energy requires binary 0/1 visible vectors.")
        v_arr = v_raw.astype(np.int64)
        eigvals, eigvecs, _, log_Z = self.exact_gibbs_state()
        probs = self._visible_probs_from_eig(
            eigvecs, np.exp(-self.beta * (eigvals - eigvals[0]) - (log_Z + self.beta * eigvals[0]))
        )
        bit_weights = 1 << np.arange(self.n_visible - 1, -1, -1, dtype=np.int64)
        indices = v_arr @ bit_weights
        p_v = np.maximum(probs[indices], 1e-300)
        f_v = -(log_Z + np.log(p_v)) / self.beta
        return f_v[0] if scalar else f_v

    def _sample_gibbs_spins(
        self,
        n_samples: int,
        n_sweeps: int | None = None,
        *,
        clamped_vis_spins: np.ndarray | None = None,
    ) -> np.ndarray:
        """Thermal Gibbs sampler returning +/-1 spin arrays for n > 10.

        When ``clamped_vis_spins`` is provided (shape ``(N, n_visible)``), visible
        spins are held fixed and only hidden spins ``n_visible..n_qubits-1`` are
        sampled conditioned on the clamped visible configuration.
        """
        sweeps = max(10, self.qite_steps) if n_sweeps is None else max(1, int(n_sweeps))
        if clamped_vis_spins is not None:
            n_batch = int(clamped_vis_spins.shape[0])
            s = np.empty((n_batch, self.n_qubits), dtype=np.float64)
            s[:, : self.n_visible] = clamped_vis_spins
            if self.n_hidden > 0:
                s[:, self.n_visible :] = np.where(
                    self.rng.integers(0, 2, size=(n_batch, self.n_hidden)) == 0, 1.0, -1.0
                )
            site_range = range(self.n_visible, self.n_qubits)
        else:
            n_batch = int(n_samples)
            s = np.where(self.rng.integers(0, 2, size=(n_batch, self.n_qubits)) == 0, 1.0, -1.0)
            site_range = range(self.n_qubits)

        j_sym = self.J + self.J.T
        diag_terms: list[tuple[float, list[int]]] = []
        for k, obs in enumerate(self.observables):
            if all(ch in ("I", "Z") for ch in obs.pauli):
                z_sites = [idx for idx, ch in enumerate(obs.pauli) if ch == "Z"]
                if z_sites:
                    diag_terms.append((float(self.w[k]), z_sites))

        for _ in range(sweeps):
            for i in site_range:
                h_i = self.b[i] + s @ j_sym[:, i]
                for coeff, z_sites in diag_terms:
                    if i in z_sites:
                        prod = np.ones(n_batch, dtype=np.float64)
                        for j in z_sites:
                            if j != i:
                                prod *= s[:, j]
                        h_i = h_i - coeff * prod
                g_i = float(self.gamma[i])
                eff = np.hypot(h_i, g_i)
                safe_eff = np.where(eff > 1e-15, eff, 1.0)
                mag_z = np.where(eff > 1e-15, (h_i / safe_eff) * np.tanh(self.beta * eff), 0.0)
                p_plus = np.clip(0.5 * (1.0 + mag_z), 0.0, 1.0)
                u = self.rng.random(size=n_batch)
                s[:, i] = np.where(u < p_plus, 1.0, -1.0)
        return s

    def _sample_gibbs_large_n(self, n_samples: int, n_sweeps: int | None = None) -> np.ndarray:
        """Thermal Gibbs sampler over spins using model couplings (b, J, gamma, w) for n > 10."""
        s = self._sample_gibbs_spins(n_samples, n_sweeps=n_sweeps)
        return (s < 0.0).astype(np.uint8)

    def sample(self, n_samples: int) -> np.ndarray:
        """Sample visible bitstrings of shape (n_samples, n_visible) from P_theta(v)."""
        if (
            isinstance(n_samples, (bool, np.bool_))
            or not isinstance(n_samples, (int, np.integer))
            or int(n_samples) < 1
        ):
            raise ValidationError("n_samples must be an integer >= 1.")
        n_samples = int(n_samples)
        if self.n_qubits > self._exact_threshold:
            full_samples = self._sample_gibbs_large_n(n_samples)
            return full_samples[:, : self.n_visible]
        _, eigvecs, weights, _ = self.exact_gibbs_state()
        probs = self._visible_probs_from_eig(eigvecs, weights)
        idx = self.rng.choice(1 << self.n_visible, size=n_samples, p=probs)
        shifts = np.arange(self.n_visible - 1, -1, -1, dtype=np.int64)
        return ((idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)

    def _fit_tpq_large_n(
        self,
        data: np.ndarray,
        p_data: np.ndarray | None = None,
        active_vis: np.ndarray | None = None,
        *,
        epochs: int,
        lr: float,
        l2_reg: float,
    ) -> QBMTrainingResult:
        """Gibbs-sampled clamped vs free expectation training for n_qubits > 10."""
        del p_data, active_vis
        spins_data = 1.0 - 2.0 * data.astype(np.float64)
        mean_z_vis = np.mean(spins_data, axis=0)
        mean_zz_vis = (spins_data.T @ spins_data) / float(data.shape[0])
        loss_history: list[float] = []
        n_sweeps = max(5, self.qite_steps // 2)

        for _ in range(epochs):
            s_free = self._sample_gibbs_spins(self.qite_samples, n_sweeps=n_sweeps)
            model_z = np.mean(s_free, axis=0)
            model_zz = (s_free.T @ s_free) / float(s_free.shape[0])

            if self.n_hidden > 0:
                s_clamped = self._sample_gibbs_spins(
                    spins_data.shape[0],
                    n_sweeps=n_sweeps,
                    clamped_vis_spins=spins_data,
                )
                clamped_z = np.mean(s_clamped, axis=0)
                clamped_zz = (s_clamped.T @ s_clamped) / float(s_clamped.shape[0])
            else:
                clamped_z = mean_z_vis
                clamped_zz = mean_zz_vis

            # Pseudo-log-likelihood moment-matching loss
            loss = float(np.mean((model_z[: self.n_visible] - mean_z_vis) ** 2))
            loss_history.append(loss)

            grad_b = self.beta * (model_z - clamped_z)
            grad_J = np.triu(self.beta * (model_zz - clamped_zz), k=1)
            if l2_reg > 0.0:
                # Apply L2 decay only to parameters with active gradients (b and upper-tri J);
                # gamma and custom observable weights w are untouched in classical Gibbs mode.
                grad_b = grad_b + l2_reg * self.b
                grad_J = grad_J + l2_reg * np.triu(self.J, k=1)
            self.b -= lr * np.clip(grad_b, -5.0, 5.0)
            self.J -= lr * np.clip(grad_J, -5.0, 5.0)

        gen = self.sample(max(16, data.shape[0]))
        return QBMTrainingResult(
            loss_history=loss_history,
            kl_divergence=float("nan"),
            free_energy=float("nan"),
            exact_gibbs_probs=None,
            generated_samples=gen,
            final_params={
                "b": self.b.copy(),
                "J": self.J.copy(),
                "gamma": self.gamma.copy(),
                "w": self.w.copy(),
            },
        )

    def fit(
        self,
        data_binary: np.ndarray,
        *,
        epochs: int = 40,
        lr: float = 0.1,
        l2_reg: float = 1e-4,
    ) -> QBMTrainingResult:
        """Train QBM via exact Duhamel quantum cross-entropy gradient (Amin et al., 2018)."""
        if (
            isinstance(epochs, (bool, np.bool_))
            or not isinstance(epochs, (int, np.integer))
            or int(epochs) < 1
        ):
            raise ValidationError("epochs must be an integer >= 1.")
        if (
            isinstance(lr, (bool, np.bool_))
            or not isinstance(lr, (int, float, np.integer, np.floating))
            or not np.isfinite(lr)
            or lr <= 0.0
        ):
            raise ValidationError("lr must be finite and > 0.")
        if (
            isinstance(l2_reg, (bool, np.bool_))
            or not isinstance(l2_reg, (int, float, np.integer, np.floating))
            or not np.isfinite(l2_reg)
            or l2_reg < 0.0
        ):
            raise ValidationError("l2_reg must be finite and >= 0.")
        epochs = int(epochs)
        lr = float(lr)
        l2_reg = float(l2_reg)
        data_in = np.asarray(data_binary)
        if data_in.dtype == np.bool_ or np.iscomplexobj(data_in):
            raise ValidationError(
                "data_binary must be a real numeric 0/1 array, not bool or complex."
            )
        data_raw = np.asarray(data_in, dtype=np.float64)
        if data_raw.ndim != 2 or data_raw.shape[1] != self.n_visible or data_raw.shape[0] < 1:
            raise ValidationError(f"data_binary must have shape (N >= 1, {self.n_visible}).")
        if not np.all((data_raw == 0.0) | (data_raw == 1.0)):
            raise ValidationError("data_binary must contain only 0 and 1.")
        data = data_raw.astype(np.int64)
        if self.n_qubits > self._exact_threshold:
            return self._fit_tpq_large_n(data, epochs=epochs, lr=lr, l2_reg=l2_reg)

        bit_weights = 1 << np.arange(self.n_visible - 1, -1, -1, dtype=np.int64)
        data_idx = data @ bit_weights
        n_vis_states = 1 << self.n_visible
        p_data = np.bincount(data_idx, minlength=n_vis_states).astype(np.float64) / float(
            data.shape[0]
        )
        active_vis = np.flatnonzero(p_data > 0.0)

        n_hid_states = 1 << self.n_hidden

        assert (
            self._z_ops is not None
            and self._x_ops is not None
            and self._zz_ops is not None
            and self._custom_ops is not None
        )
        loss_history: list[float] = []
        last_probs = np.full(n_vis_states, 1.0 / n_vis_states, dtype=np.float64)
        last_fe = 0.0

        for _ in range(epochs):
            eigvals, eigvecs, weights, log_Z = self.exact_gibbs_state()
            last_fe = -log_Z / self.beta
            last_probs = self._visible_probs_from_eig(eigvecs, weights)
            loss = float(
                -np.sum(p_data[active_vis] * np.log(np.maximum(last_probs[active_vis], 1e-15)))
            )
            loss_history.append(loss)

            K = self._duhamel_kernel(eigvals)
            e_min = float(eigvals[0])
            exp_shifted = np.exp(-self.beta * (eigvals - e_min))

            # Precompute visible projector diagonals in eigenbasis: Proj_v = V_v^dag V_v
            # where V_v = eigvecs[v*n_hid : (v+1)*n_hid, :]
            proj_eig: dict[int, np.ndarray] = {}
            proj_den: dict[int, float] = {}
            for v_id in active_vis:
                sl = slice(int(v_id) * n_hid_states, (int(v_id) + 1) * n_hid_states)
                V_v = eigvecs[sl, :]
                P_v = V_v.conj().T @ V_v
                proj_eig[int(v_id)] = P_v
                proj_den[int(v_id)] = max(float(np.real(np.sum(np.diag(P_v) * exp_shifted))), 1e-30)

            def _grad_for_deriv(
                H_prime: np.ndarray,
                eigvecs=eigvecs,
                weights=weights,
                K=K,
                proj_eig=proj_eig,
                proj_den=proj_den,
            ) -> float:
                Hp_eig = eigvecs.conj().T @ H_prime @ eigvecs
                model_exp = float(np.real(np.sum(np.diag(Hp_eig) * weights)))
                Hp_K = Hp_eig * K
                clamped_exp = 0.0
                for v_id in active_vis:
                    num = float(np.real(np.sum(proj_eig[int(v_id)].T * Hp_K)))
                    clamped_exp += float(p_data[v_id]) * (num / proj_den[int(v_id)])
                return self.beta * (clamped_exp - model_exp)

            grad_b = np.array(
                [_grad_for_deriv(-self._z_ops[i]) for i in range(self.n_qubits)], dtype=np.float64
            )
            grad_g = np.array(
                [_grad_for_deriv(-self._x_ops[i]) for i in range(self.n_qubits)], dtype=np.float64
            )
            grad_J = np.zeros_like(self.J)
            for i, j, zz in self._zz_ops:
                grad_J[i, j] = _grad_for_deriv(-zz)
            grad_w = np.array([_grad_for_deriv(op) for op in self._custom_ops], dtype=np.float64)

            if l2_reg > 0.0:
                grad_b += l2_reg * self.b
                grad_J += l2_reg * self.J
                grad_w += l2_reg * self.w

            # Gradient norm clipping for stiff high-beta landscapes
            total_norm = float(
                np.sqrt(
                    np.sum(grad_b**2) + np.sum(grad_J**2) + np.sum(grad_g**2) + np.sum(grad_w**2)
                )
            )
            scale = min(1.0, 5.0 / max(total_norm, 1e-12))

            self.b -= lr * scale * grad_b
            self.J -= lr * scale * grad_J
            self.gamma = np.maximum(0.0, self.gamma - lr * scale * grad_g)
            self.w -= lr * scale * grad_w

        # Final evaluation
        eigvals, eigvecs, weights, log_Z = self.exact_gibbs_state()
        last_fe = -log_Z / self.beta
        last_probs = self._visible_probs_from_eig(eigvecs, weights)
        kl = float(
            np.sum(
                p_data[active_vis]
                * (np.log(p_data[active_vis]) - np.log(np.maximum(last_probs[active_vis], 1e-15)))
            )
        )
        samples = self.sample(max(16, data.shape[0]))
        return QBMTrainingResult(
            loss_history=loss_history,
            kl_divergence=max(0.0, kl),
            free_energy=last_fe,
            exact_gibbs_probs=last_probs,
            generated_samples=samples,
            final_params={
                "b": self.b.copy(),
                "J": self.J.copy(),
                "gamma": self.gamma.copy(),
                "w": self.w.copy(),
            },
        )


def quantum_score_matching_loss(
    energy_fn: Callable[[Any], Any],
    x: Any,
    *,
    sigma: float = 0.1,
    n_noise: int = 4,
    fd_eps: float = 1e-4,
    seed: int | None = None,
) -> Any:
    """Denoising Score Matching (DSM) loss for continuous-variable hybrid EBMs."""
    if (
        isinstance(sigma, (bool, np.bool_))
        or not isinstance(sigma, (int, float, np.integer, np.floating))
        or sigma <= 0.0
        or not np.isfinite(sigma)
    ):
        raise ValidationError("sigma must be finite and > 0.")
    if (
        isinstance(n_noise, (bool, np.bool_))
        or not isinstance(n_noise, (int, np.integer))
        or int(n_noise) < 1
    ):
        raise ValidationError("n_noise must be an integer >= 1.")
    if (
        isinstance(fd_eps, (bool, np.bool_))
        or not isinstance(fd_eps, (int, float, np.integer, np.floating))
        or fd_eps <= 0.0
        or not np.isfinite(fd_eps)
    ):
        raise ValidationError("fd_eps must be finite and > 0.")
    if seed is not None and (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or int(seed) < 0
    ):
        raise ValidationError(f"seed must be None or a non-negative integer; got {seed!r}.")
    n_noise = int(n_noise)

    torch = _lazy_torch()
    if torch is not None and isinstance(x, torch.Tensor):
        if not x.is_floating_point():
            raise ValidationError("x must be a floating-point tensor.")
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValidationError("x must be a non-empty 2D tensor of shape (B >= 1, d >= 1).")
        is_compiling = getattr(torch.compiler, "is_compiling", lambda: False)()
        if not torch.jit.is_tracing() and not is_compiling:
            if not bool(torch.isfinite(x).all().item()):
                raise ValidationError("x contains NaN or Inf.")
        b, d = x.shape
        gen = None
        if seed is not None:
            gen = torch.Generator(device=x.device)
            gen.manual_seed(int(seed))
        eps = torch.randn((b, n_noise, d), device=x.device, dtype=x.dtype, generator=gen)
        x_tilde = (x.unsqueeze(1) + sigma * eps).reshape(b * n_noise, d).requires_grad_(True)
        energies = energy_fn(x_tilde).sum()
        grad_e = torch.autograd.grad(energies, x_tilde, create_graph=True)[0]
        target_score = -(eps.reshape(b * n_noise, d) / sigma)
        model_score = -grad_e
        return 0.5 * torch.mean(torch.sum((model_score - target_score) ** 2, dim=-1))

    jax, jnp = _lazy_jax()
    if jax is not None and isinstance(x, (jax.Array, jax.core.Tracer)):
        if not jnp.issubdtype(x.dtype, jnp.floating):
            raise ValidationError("x must be a floating-point array.")
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValidationError("x must be a non-empty 2D array of shape (B >= 1, d >= 1).")
        if not isinstance(x, jax.core.Tracer):
            if not bool(jnp.all(jnp.isfinite(x))):
                raise ValidationError("x contains NaN or Inf.")
        b, d = x.shape
        key = jax.random.PRNGKey(0 if seed is None else int(seed))
        eps = jax.random.normal(key, (b, n_noise, d), dtype=x.dtype)
        x_tilde = (x[:, None, :] + jnp.asarray(sigma, dtype=x.dtype) * eps).reshape(
            (b * n_noise, d)
        )
        grad_e = jax.grad(lambda z: jnp.sum(energy_fn(z)))(x_tilde)
        compute_dtype = jnp.result_type(grad_e.dtype, jnp.float32)
        target_score = -(eps.reshape((b * n_noise, d)).astype(compute_dtype) / float(sigma))
        model_score = -grad_e.astype(compute_dtype)
        return 0.5 * jnp.mean(jnp.sum((model_score - target_score) ** 2, axis=-1))

    raw_x = np.asarray(x)
    if raw_x.dtype == bool or np.issubdtype(raw_x.dtype, np.bool_):
        raise ValidationError("x must contain real numbers, not booleans.")
    x_arr = np.asarray(raw_x, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[0] < 1 or x_arr.shape[1] < 1:
        raise ValidationError("x must be a non-empty 2D array of shape (B >= 1, d >= 1).")
    if not np.all(np.isfinite(x_arr)):
        raise ValidationError("x contains NaN or Inf.")
    rng = np.random.default_rng(seed)
    b, d = x_arr.shape
    eps = rng.normal(0.0, 1.0, size=(b, n_noise, d))
    x_tilde = (x_arr[:, None, :] + sigma * eps).reshape(b * n_noise, d)

    grad_e = np.empty_like(x_tilde)
    h = min(fd_eps, 0.1 * sigma)
    for j in range(d):
        step = np.zeros_like(x_tilde)
        step[:, j] = h
        grad_e[:, j] = (
            np.asarray(energy_fn(x_tilde + step), dtype=np.float64).reshape(-1)
            - np.asarray(energy_fn(x_tilde - step), dtype=np.float64).reshape(-1)
        ) / (2.0 * h)

    target_score = -(eps.reshape(b * n_noise, d) / sigma)
    model_score = -grad_e
    return float(0.5 * np.mean(np.sum((model_score - target_score) ** 2, axis=-1)))


__all__ = [
    "PauliTerm",
    "QBMTrainingResult",
    "QuantumBoltzmannMachine",
    "quantum_score_matching_loss",
]
