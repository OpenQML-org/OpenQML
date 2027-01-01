"""Quantum Boltzmann Machine (QBM) & Energy-Based Generative Modeling.

Implements:
1. `QuantumBoltzmannMachine`: Transverse-field Ising / arbitrary Pauli-sum QBM with
   log-sum-exp stabilized exact Gibbs eigensolve (n <= 10), exact Duhamel-kernel
   clamped cross-entropy gradients (Amin et al., PRX 2018), and TPQ/Trotter
   imaginary-time thermal state approximation for larger n.
2. `quantum_score_matching_loss`: Continuous-variable Denoising Score Matching (DSM)
   supporting both pure-NumPy central finite differences and lazy PyTorch/JAX autograd.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._math import logsumexp
from .._random import resolve_seed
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


def _pauli_string_sparse(
    pauli: str,
    z_mat: np.ndarray | None = None,
) -> tuple[int, np.ndarray, bool]:
    """Return 1-sparse representation (x_mask, row_phase, is_real) for a Pauli string.

    For each basis row ``r`` in ``0 .. 2^n - 1``, the sole nonzero entry in row ``r``
    is at column ``r ^ x_mask`` with value ``row_phase[r]``.
    """
    n = len(pauli)
    dim = 1 << n
    x_mask = 0
    z_indices: list[int] = []
    n_y = 0
    for q, ch in enumerate(pauli):
        if ch == "I":
            continue
        if ch == "Z":
            z_indices.append(q)
        elif ch == "X":
            x_mask |= 1 << (n - 1 - q)
        elif ch == "Y":
            x_mask |= 1 << (n - 1 - q)
            z_indices.append(q)
            n_y += 1
        else:
            raise ValidationError(f"Invalid Pauli character {ch!r}.")

    sign = np.ones(dim, dtype=np.float64)
    if z_indices:
        if z_mat is not None:
            for q in z_indices:
                sign *= z_mat[:, q]
        else:
            rows = np.arange(dim, dtype=np.intp)
            for q in z_indices:
                sign *= np.where((rows >> (n - 1 - q)) & 1, -1.0, 1.0)

    rem = n_y & 3
    if rem == 0:
        return x_mask, sign, True
    if rem == 2:
        return x_mask, -sign, True
    if rem == 1:
        return x_mask, (-1j) * sign, False
    return x_mask, (1j) * sign, False


def _pauli_string_matrix(pauli: str) -> np.ndarray:
    """Build (2^n, 2^n) Hermitian matrix for a Pauli string (big-endian)."""
    n = len(pauli)
    if n == 0:
        return np.array([[1.0]], dtype=np.complex128)
    x_mask, phase, _ = _pauli_string_sparse(pauli)
    dim = 1 << n
    rows = np.arange(dim, dtype=np.intp)
    out = np.zeros((dim, dim), dtype=np.complex128)
    out[rows, rows ^ x_mask] = phase
    return out


def _fd_grad_loop(
    energy_fn: Callable[[Any], Any],
    x_tilde: np.ndarray,
    h: float,
) -> np.ndarray:
    """Central finite-difference gradient using a single reusable work buffer."""
    m, d = x_tilde.shape
    grad_e = np.empty((m, d), dtype=np.float64)
    x_work = x_tilde.copy()
    inv_2h = 0.5 / h
    for j in range(d):
        orig_col = x_tilde[:, j]
        x_work[:, j] = orig_col + h
        e_plus = np.asarray(energy_fn(x_work), dtype=np.float64).reshape(-1)
        x_work[:, j] = orig_col - h
        e_minus = np.asarray(energy_fn(x_work), dtype=np.float64).reshape(-1)
        x_work[:, j] = orig_col
        grad_e[:, j] = (e_plus - e_minus) * inv_2h
    return grad_e


class QuantumBoltzmannMachine:
    """Quantum Boltzmann Machine (TFIM / arbitrary Pauli-sum Hamiltonian)."""

    def __init__(
        self,
        n_visible: int,
        n_hidden: int,
        *,
        beta: float,
        observables: Sequence[PauliTerm | tuple[str, float]] | None = None,
        transverse_field: float,
        seed: int | None = None,
        qite_steps: int,
        qite_samples: int,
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

        # Precompute compact O(n * 2^n) Pauli operator structure for n <= 10
        self._rows: np.ndarray | None = None
        self._z_mat: np.ndarray | None = None
        self._x_masks: np.ndarray | None = None
        self._custom_paulis: list[tuple[int, np.ndarray, bool]] | None = None
        if self.n_qubits <= self._exact_threshold:
            self._init_exact_ops()

    def _init_exact_ops(self) -> None:
        n = self.n_qubits
        dim = 1 << n
        rows = np.arange(dim, dtype=np.intp)
        shifts = np.arange(n - 1, -1, -1, dtype=np.intp)
        self._rows = rows
        self._z_mat = np.where((rows[:, None] >> shifts[None, :]) & 1, -1.0, 1.0)
        self._x_masks = (1 << shifts).astype(np.intp)
        self._custom_paulis = [_pauli_string_sparse(o.pauli, self._z_mat) for o in self.observables]

    def _ensure_exact_ops(self) -> None:
        if self.n_qubits > self._exact_threshold:
            raise ValidationError(
                f"Dense Hamiltonian requires n_qubits <= {self._exact_threshold}."
            )
        if self._z_mat is None:
            self._init_exact_ops()

    def _is_diagonal_hamiltonian(self) -> bool:
        assert self._custom_paulis is not None
        if np.any(self.gamma):
            return False
        for k, (x_mask, _, _) in enumerate(self._custom_paulis):
            if x_mask != 0 and self.w[k] != 0.0:
                return False
        return True

    def _is_real_hamiltonian(self) -> bool:
        assert self._custom_paulis is not None
        for k, (_, _, is_real) in enumerate(self._custom_paulis):
            if not is_real and self.w[k] != 0.0:
                return False
        return True

    def _diagonal_energies(self) -> np.ndarray:
        """Compute diagonal Ising + diagonal custom Pauli energies in O(n^2 * 2^n)."""
        assert self._z_mat is not None and self._custom_paulis is not None
        Z = self._z_mat
        diag = -(Z @ self.b)
        J_upper = np.triu(self.J, k=1)
        if np.any(J_upper):
            diag = diag - np.sum((Z @ J_upper) * Z, axis=1)
        for k, (x_mask, phase, _) in enumerate(self._custom_paulis):
            if x_mask == 0:
                wk = float(self.w[k])
                if wk != 0.0:
                    diag = diag + wk * np.real(phase)
        return diag

    def _build_hamiltonian_raw(self) -> tuple[np.ndarray, bool]:
        """Assemble dense H_theta as float64 (when real symmetric) or complex128."""
        self._ensure_exact_ops()
        assert (
            self._rows is not None and self._x_masks is not None and self._custom_paulis is not None
        )
        rows = self._rows
        dim = rows.size
        is_real = self._is_real_hamiltonian()
        H = np.zeros((dim, dim), dtype=np.float64 if is_real else np.complex128)
        H[rows, rows] = self._diagonal_energies()
        for i in range(self.n_qubits):
            g_i = float(self.gamma[i])
            if g_i != 0.0:
                H[rows, rows ^ int(self._x_masks[i])] -= g_i
        for k, (x_mask, phase, _) in enumerate(self._custom_paulis):
            if x_mask != 0:
                wk = float(self.w[k])
                if wk != 0.0:
                    H[rows, rows ^ x_mask] += wk * phase
        return H, is_real

    def build_hamiltonian(self) -> np.ndarray:
        """Assemble dense Hermitian H_theta (2^n x 2^n) for n <= 10."""
        H, is_real = self._build_hamiltonian_raw()
        if is_real:
            return H.astype(np.complex128)
        return H

    def estimate_partition_function(
        self,
        *,
        samples: int,
        stop_probability: float = 0.5,
        seed: int | None = None,
        max_memory_mb: float | None = None,
        backend: str = "auto",
        workers: int | None = None,
    ):
        """Matrix-free partition estimate for all model couplings, including higher-order Pauli ties.

        This does not replace Gibbs-state sampling or its training gradients.
        """
        from ..ir.observables import SparseHamiltonian, SparsePauliString
        from ..sim.thermal import estimate_thermal_partition

        width = self.n_qubits
        terms = []
        for i in range(width):
            if self.b[i]:
                terms.append(SparsePauliString(width, ((i, "Z"),), -self.b[i]))
            if self.gamma[i]:
                terms.append(SparsePauliString(width, ((i, "X"),), -self.gamma[i]))
        for i, row in enumerate(self.J):
            for j in np.flatnonzero(row[i + 1 :]) + i + 1:
                terms.append(SparsePauliString(width, ((i, "Z"), (int(j), "Z")), -row[j]))
        for obs, coefficient in zip(self.observables, self.w, strict=True):
            if coefficient:
                sites = tuple((i, axis) for i, axis in enumerate(obs.pauli) if axis != "I")
                terms.append(SparsePauliString(width, sites, coefficient))
        if not terms:
            terms.append(SparsePauliString(width, (), 0.0))
        return estimate_thermal_partition(
            SparseHamiltonian(tuple(terms)),
            self.beta,
            samples=samples,
            stop_probability=stop_probability,
            seed=seed,
            max_memory_mb=max_memory_mb,
            backend=backend,
            workers=workers,
        )

    def exact_gibbs_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Log-sum-exp stabilized eigendecomposition returning (eigvals, eigvecs,
        boltzmann_weights, log_Z).
        """
        self._ensure_exact_ops()
        assert self._rows is not None
        if self._is_diagonal_hamiltonian():
            diag = self._diagonal_energies()
            order = np.argsort(diag, kind="mergesort")
            eigvals = diag[order]
            e_min = float(eigvals[0])
            shifted = -self.beta * (eigvals - e_min)
            log_sum = float(logsumexp(shifted))
            weights = np.exp(shifted - log_sum)
            log_Z = -self.beta * e_min + log_sum
            dim = diag.size
            eigvecs = np.zeros((dim, dim), dtype=np.float64)
            eigvecs[order, self._rows] = 1.0
            return eigvals, eigvecs, weights, log_Z

        H, _ = self._build_hamiltonian_raw()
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
        scaled_E = self.beta * eigvals
        denom = scaled_E[None, :] - scaled_E[:, None]
        diff_exp = exp_shifted[:, None] - exp_shifted[None, :]
        near_deg = np.abs(denom) < 1e-8
        safe_denom = np.where(near_deg, 1.0, denom)
        taylor = exp_shifted[:, None] * (1.0 - 0.5 * denom)
        return np.where(near_deg, taylor, diff_exp / safe_denom)

    def _visible_probs_from_eig(self, eigvecs: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Return exact visible marginal P_theta(v) of shape (2**n_visible,)."""
        if np.isrealobj(eigvecs):
            rho_diag = (eigvecs * eigvecs) @ weights
        else:
            rho_diag = (eigvecs.real * eigvecs.real + eigvecs.imag * eigvecs.imag) @ weights
        if self.n_hidden == 0:
            probs = rho_diag
        else:
            probs = rho_diag.reshape(1 << self.n_visible, 1 << self.n_hidden).sum(axis=1)
        probs = np.maximum(probs, 0.0)
        return probs / float(np.sum(probs))

    def _exact_visible_probs_and_log_z(self) -> tuple[np.ndarray, float]:
        """Compute exact visible marginal P_theta(v) and log Z without full eigvecs
        when diagonal.
        """
        self._ensure_exact_ops()
        if self._is_diagonal_hamiltonian():
            diag = self._diagonal_energies()
            e_min = float(np.min(diag))
            shifted = -self.beta * (diag - e_min)
            log_sum = float(logsumexp(shifted))
            log_Z = -self.beta * e_min + log_sum
            rho_diag = np.exp(shifted - log_sum)
            if self.n_hidden == 0:
                probs = rho_diag
            else:
                probs = rho_diag.reshape(1 << self.n_visible, 1 << self.n_hidden).sum(axis=1)
            probs = np.maximum(probs, 0.0)
            return probs / float(np.sum(probs)), log_Z

        _, eigvecs, weights, log_Z = self.exact_gibbs_state()
        return self._visible_probs_from_eig(eigvecs, weights), log_Z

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
        probs, log_Z = self._exact_visible_probs_and_log_z()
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
        if any(
            coefficient != 0.0 and any(axis in "XY" for axis in obs.pauli)
            for obs, coefficient in zip(self.observables, self.w, strict=True)
        ):
            raise ValidationError(
                "The spin Gibbs approximation cannot sample non-diagonal custom Pauli terms. "
                "Use the exact Gibbs path for admitted models or estimate_partition_function "
                "for a matrix-free partition estimate."
            )
        sweeps = max(10, self.qite_steps) if n_sweeps is None else max(1, int(n_sweeps))
        if clamped_vis_spins is not None:
            n_batch = int(clamped_vis_spins.shape[0])
            s = np.empty((n_batch, self.n_qubits), dtype=np.float64)
            s[:, : self.n_visible] = clamped_vis_spins
            if self.n_hidden > 0:
                s[:, self.n_visible :] = np.where(
                    self.rng.integers(0, 2, size=(n_batch, self.n_hidden)) == 0, 1.0, -1.0
                )
            site_list = list(range(self.n_visible, self.n_qubits))
        else:
            n_batch = int(n_samples)
            s = np.where(self.rng.integers(0, 2, size=(n_batch, self.n_qubits)) == 0, 1.0, -1.0)
            site_list = list(range(self.n_qubits))

        if not site_list:
            return s

        j_sym = np.ascontiguousarray(self.J + self.J.T)
        diag_terms_by_site: list[list[tuple[float, np.ndarray]]] = [
            [] for _ in range(self.n_qubits)
        ]
        has_diag_terms = False
        for k, obs in enumerate(self.observables):
            if all(ch in ("I", "Z") for ch in obs.pauli):
                z_sites = [idx for idx, ch in enumerate(obs.pauli) if ch == "Z"]
                if z_sites:
                    wk = float(self.w[k])
                    if wk != 0.0:
                        has_diag_terms = True
                        for site in z_sites:
                            others = np.array([j for j in z_sites if j != site], dtype=np.intp)
                            diag_terms_by_site[site].append((wk, others))

        beta = self.beta
        b_list = self.b.tolist()
        g_list = self.gamma.tolist()

        # Fast bipartite / RBM block-Gibbs path when no intra-layer couplings or diagonal Paulis
        # exist
        if not has_diag_terms and self.n_hidden > 0:
            nv = self.n_visible
            j_hh = j_sym[nv:, nv:]
            if clamped_vis_spins is not None and not np.any(j_hh):
                # Hidden units are conditionally independent given clamped visible units
                h_hid = self.b[nv:][None, :] + s[:, :nv] @ j_sym[:nv, nv:]
                g_hid = self.gamma[nv:][None, :]
                eff = np.hypot(h_hid, g_hid)
                safe_eff = np.where(eff > 1e-15, eff, 1.0)
                mag_z = np.where(eff > 1e-15, (h_hid / safe_eff) * np.tanh(beta * eff), 0.0)
                p_plus = np.clip(0.5 * (1.0 + mag_z), 0.0, 1.0)
                u = self.rng.random(size=(n_batch, self.n_hidden))
                s[:, nv:] = np.where(u < p_plus, 1.0, -1.0)
                return s
            if clamped_vis_spins is None and not np.any(j_hh) and not np.any(j_sym[:nv, :nv]):
                j_vh = np.ascontiguousarray(j_sym[:nv, nv:])
                j_hv = np.ascontiguousarray(j_sym[nv:, :nv])
                b_vis = self.b[:nv][None, :]
                b_hid = self.b[nv:][None, :]
                g_vis = self.gamma[:nv][None, :]
                g_hid = self.gamma[nv:][None, :]
                s_vis = s[:, :nv]
                s_hid = s[:, nv:]
                for _ in range(sweeps):
                    h_v = b_vis + s_hid @ j_hv
                    eff_v = np.hypot(h_v, g_vis)
                    safe_v = np.where(eff_v > 1e-15, eff_v, 1.0)
                    mag_v = np.where(eff_v > 1e-15, (h_v / safe_v) * np.tanh(beta * eff_v), 0.0)
                    p_v = np.clip(0.5 * (1.0 + mag_v), 0.0, 1.0)
                    s_vis[:] = np.where(self.rng.random(size=s_vis.shape) < p_v, 1.0, -1.0)

                    h_h = b_hid + s_vis @ j_vh
                    eff_h = np.hypot(h_h, g_hid)
                    safe_h = np.where(eff_h > 1e-15, eff_h, 1.0)
                    mag_h = np.where(eff_h > 1e-15, (h_h / safe_h) * np.tanh(beta * eff_h), 0.0)
                    p_h = np.clip(0.5 * (1.0 + mag_h), 0.0, 1.0)
                    s_hid[:] = np.where(self.rng.random(size=s_hid.shape) < p_h, 1.0, -1.0)
                return s

        u_all = self.rng.random(size=(sweeps, len(site_list), n_batch))
        h_buf = np.empty(n_batch, dtype=np.float64)
        eff_buf = np.empty(n_batch, dtype=np.float64)
        p_buf = np.empty(n_batch, dtype=np.float64)

        # When visible spins are clamped, precompute their constant contribution to hidden fields
        if clamped_vis_spins is not None:
            nv = self.n_visible
            s_hid = np.ascontiguousarray(s[:, nv:])
            base_hid = self.b[nv:][None, :] + clamped_vis_spins @ j_sym[:nv, nv:]
            j_hh_rows = [np.ascontiguousarray(j_sym[nv + idx, nv:]) for idx in range(self.n_hidden)]
            for sw in range(sweeps):
                u_sw = u_all[sw]
                for local_idx, i in enumerate(site_list):
                    np.matmul(s_hid, j_hh_rows[local_idx], out=h_buf)
                    h_buf += base_hid[:, local_idx]
                    terms = diag_terms_by_site[i]
                    if terms:
                        s[:, nv:] = s_hid
                        for coeff, others in terms:
                            if others.size == 0:
                                h_buf -= coeff
                            elif others.size == 1:
                                h_buf -= coeff * s[:, others[0]]
                            else:
                                h_buf -= coeff * np.prod(s[:, others], axis=1)
                    g_i = g_list[i]
                    if g_i > 1e-15:
                        np.hypot(h_buf, g_i, out=eff_buf)
                        np.multiply(eff_buf, beta, out=p_buf)
                        np.tanh(p_buf, out=p_buf)
                        np.divide(h_buf, eff_buf, out=eff_buf)
                        p_buf *= eff_buf
                        p_buf += 1.0
                        p_buf *= 0.5
                    elif g_i == 0.0:
                        np.multiply(h_buf, beta, out=p_buf)
                        np.tanh(p_buf, out=p_buf)
                        p_buf += 1.0
                        p_buf *= 0.5
                    else:
                        np.hypot(h_buf, g_i, out=eff_buf)
                        safe_eff = np.where(eff_buf > 1e-15, eff_buf, 1.0)
                        mag_z = np.where(
                            eff_buf > 1e-15, (h_buf / safe_eff) * np.tanh(beta * eff_buf), 0.0
                        )
                        np.clip(0.5 * (1.0 + mag_z), 0.0, 1.0, out=p_buf)
                    s_hid[:, local_idx] = np.where(u_sw[local_idx] < p_buf, 1.0, -1.0)
            s[:, nv:] = s_hid
            return s

        j_rows = [j_sym[i] for i in range(self.n_qubits)]
        for sw in range(sweeps):
            u_sw = u_all[sw]
            for local_idx, i in enumerate(site_list):
                np.matmul(s, j_rows[i], out=h_buf)
                h_buf += b_list[i]
                terms = diag_terms_by_site[i]
                if terms:
                    for coeff, others in terms:
                        if others.size == 0:
                            h_buf -= coeff
                        elif others.size == 1:
                            h_buf -= coeff * s[:, others[0]]
                        else:
                            h_buf -= coeff * np.prod(s[:, others], axis=1)
                g_i = g_list[i]
                if g_i > 1e-15:
                    np.hypot(h_buf, g_i, out=eff_buf)
                    np.multiply(eff_buf, beta, out=p_buf)
                    np.tanh(p_buf, out=p_buf)
                    np.divide(h_buf, eff_buf, out=eff_buf)
                    p_buf *= eff_buf
                    p_buf += 1.0
                    p_buf *= 0.5
                elif g_i == 0.0:
                    np.multiply(h_buf, beta, out=p_buf)
                    np.tanh(p_buf, out=p_buf)
                    p_buf += 1.0
                    p_buf *= 0.5
                else:
                    np.hypot(h_buf, g_i, out=eff_buf)
                    safe_eff = np.where(eff_buf > 1e-15, eff_buf, 1.0)
                    mag_z = np.where(
                        eff_buf > 1e-15, (h_buf / safe_eff) * np.tanh(beta * eff_buf), 0.0
                    )
                    np.clip(0.5 * (1.0 + mag_z), 0.0, 1.0, out=p_buf)
                s[:, i] = np.where(u_sw[local_idx] < p_buf, 1.0, -1.0)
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
        probs, _ = self._exact_visible_probs_and_log_z()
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
        epochs: int,
        lr: float,
        l2_reg: float,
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

        self._ensure_exact_ops()
        assert (
            self._rows is not None
            and self._z_mat is not None
            and self._x_masks is not None
            and self._custom_paulis is not None
        )

        bit_weights = 1 << np.arange(self.n_visible - 1, -1, -1, dtype=np.int64)
        data_idx = data @ bit_weights
        n_vis_states = 1 << self.n_visible
        p_data = np.bincount(data_idx, minlength=n_vis_states).astype(np.float64) / float(
            data.shape[0]
        )
        active_vis = np.flatnonzero(p_data > 0.0)
        n_hid_states = 1 << self.n_hidden
        rows = self._rows
        Z = self._z_mat
        x_masks = self._x_masks
        custom_paulis = self._custom_paulis
        n_custom = len(custom_paulis)

        # Indices of rows in computational basis belonging to active_vis
        if self.n_hidden == 0:
            active_comp_rows = active_vis.astype(np.intp)
        else:
            active_comp_rows = (
                (
                    active_vis[:, None] * n_hid_states
                    + np.arange(n_hid_states, dtype=np.int64)[None, :]
                )
                .reshape(-1)
                .astype(np.intp)
            )

        loss_history: list[float] = []
        last_probs = np.full(n_vis_states, 1.0 / n_vis_states, dtype=np.float64)
        last_fe = 0.0

        for _ in range(epochs):
            if self._is_diagonal_hamiltonian():
                diag = self._diagonal_energies()
                e_min = float(np.min(diag))
                shifted = -self.beta * (diag - e_min)
                log_sum = float(logsumexp(shifted))
                log_Z = -self.beta * e_min + log_sum
                last_fe = -log_Z / self.beta
                exp_shifted_comp = np.exp(shifted)
                rho_diag = np.exp(shifted - log_sum)
                if self.n_hidden == 0:
                    unnorm_vis = exp_shifted_comp
                    last_probs = rho_diag
                else:
                    unnorm_vis = exp_shifted_comp.reshape(n_vis_states, n_hid_states).sum(axis=1)
                    last_probs = rho_diag.reshape(n_vis_states, n_hid_states).sum(axis=1)
                last_probs = np.maximum(last_probs, 0.0)
                last_probs = last_probs / float(np.sum(last_probs))
                loss = float(
                    -np.sum(p_data[active_vis] * np.log(np.maximum(last_probs[active_vis], 1e-15)))
                )
                loss_history.append(loss)

                d_vis = np.zeros(n_vis_states, dtype=np.float64)
                d_vis[active_vis] = p_data[active_vis] / np.maximum(unnorm_vis[active_vis], 1e-30)
                d_clamped = d_vis if self.n_hidden == 0 else np.repeat(d_vis, n_hid_states)
                g_diag = d_clamped * exp_shifted_comp - rho_diag

                grad_b = -self.beta * (g_diag @ Z)
                grad_g = np.zeros(self.n_qubits, dtype=np.float64)
                grad_J = -self.beta * np.triu((Z.T * g_diag[None, :]) @ Z, k=1)
                grad_w = np.zeros(n_custom, dtype=np.float64)
                for k, (x_mask, phase, _) in enumerate(custom_paulis):
                    if x_mask == 0:
                        grad_w[k] = self.beta * float(np.dot(g_diag, np.real(phase)))
            else:
                eigvals, eigvecs, weights, log_Z = self.exact_gibbs_state()
                last_fe = -log_Z / self.beta
                is_real_eig = np.isrealobj(eigvecs)
                if is_real_eig:
                    abs_sq = eigvecs * eigvecs
                else:
                    abs_sq = eigvecs.real * eigvecs.real + eigvecs.imag * eigvecs.imag

                rho_diag = abs_sq @ weights
                if self.n_hidden == 0:
                    last_probs = rho_diag
                else:
                    last_probs = rho_diag.reshape(n_vis_states, n_hid_states).sum(axis=1)
                last_probs = np.maximum(last_probs, 0.0)
                last_probs = last_probs / float(np.sum(last_probs))
                loss = float(
                    -np.sum(p_data[active_vis] * np.log(np.maximum(last_probs[active_vis], 1e-15)))
                )
                loss_history.append(loss)

                K = self._duhamel_kernel(eigvals)
                e_min = float(eigvals[0])
                exp_shifted = np.exp(-self.beta * (eigvals - e_min))

                # Unnormalized visible weights Z_v = Tr(Lambda_v exp(-beta (H - e_min)))
                unnorm_rho = abs_sq @ exp_shifted
                if self.n_hidden == 0:
                    unnorm_vis = unnorm_rho
                else:
                    unnorm_vis = unnorm_rho.reshape(n_vis_states, n_hid_states).sum(axis=1)

                d_active_vis = p_data[active_vis] / np.maximum(unnorm_vis[active_vis], 1e-30)
                d_active = (
                    d_active_vis if self.n_hidden == 0 else np.repeat(d_active_vis, n_hid_states)
                )

                # Factorized Duhamel gradient matrix:
                # A_eig = sum_v (p_data[v] / proj_den[v]) * V_v^dag V_v
                # G_comp = U @ ((A_eig * K) - diag(weights)) @ U^dag
                U_act = eigvecs[active_comp_rows, :]
                if is_real_eig:
                    A_eig = (U_act.T * d_active[None, :]) @ U_act
                    G_eig = A_eig * K
                    G_eig[rows, rows] -= weights
                    G_comp = (eigvecs @ G_eig) @ eigvecs.T
                    g_diag = np.diag(G_comp)
                else:
                    A_eig = (U_act.conj().T * d_active[None, :]) @ U_act
                    G_eig = A_eig * K
                    G_eig[rows, rows] -= weights
                    G_comp = (eigvecs @ G_eig) @ eigvecs.conj().T
                    g_diag = np.real(np.diag(G_comp))

                grad_b = -self.beta * (g_diag @ Z)
                grad_J = -self.beta * np.triu((Z.T * g_diag[None, :]) @ Z, k=1)
                grad_g = np.empty(self.n_qubits, dtype=np.float64)
                for i in range(self.n_qubits):
                    grad_g[i] = -self.beta * float(
                        np.real(np.sum(G_comp[rows, rows ^ int(x_masks[i])]))
                    )
                grad_w = np.empty(n_custom, dtype=np.float64)
                for k, (x_mask, phase, is_real_p) in enumerate(custom_paulis):
                    if x_mask == 0:
                        grad_w[k] = self.beta * float(np.dot(g_diag, np.real(phase)))
                    else:
                        vals = G_comp[rows, rows ^ x_mask]
                        if is_real_p:
                            grad_w[k] = self.beta * float(np.real(np.dot(vals, phase)))
                        else:
                            grad_w[k] = self.beta * float(np.real(np.vdot(phase, vals)))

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
        last_probs, log_Z = self._exact_visible_probs_and_log_z()
        last_fe = -log_Z / self.beta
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

    if not isinstance(x, (np.ndarray, list, tuple)):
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
            key = jax.random.PRNGKey(resolve_seed(seed))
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
    m = b * n_noise
    eps = rng.normal(0.0, 1.0, size=(b, n_noise, d))
    x_tilde = (x_arr[:, None, :] + sigma * eps).reshape(m, d)

    h = min(fd_eps, 0.1 * sigma)
    grad_e = _fd_grad_loop(energy_fn, x_tilde, h)

    target_score = -(eps.reshape(m, d) / sigma)
    model_score = -grad_e
    return float(0.5 * np.mean(np.sum((model_score - target_score) ** 2, axis=-1)))


__all__ = [
    "PauliTerm",
    "QBMTrainingResult",
    "QuantumBoltzmannMachine",
    "quantum_score_matching_loss",
]
