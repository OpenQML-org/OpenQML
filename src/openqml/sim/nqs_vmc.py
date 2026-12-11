"""Neural Quantum States (Complex RBM) & Variational Monte Carlo with Stochastic Reconfiguration.

Pure-NumPy implementation integrated with OpenQML's native Pauli/Hamiltonian IR
(`PauliString`, `Hamiltonian`, `SparsePauliString`, `SparseHamiltonian`).

References
----------
- G. Carleo & M. Troyer, "Solving the quantum many-body problem with artificial
  neural networks", Science 355, 602-606 (2017).
- S. Sorella, "Green Function Monte Carlo with Stochastic Reconfiguration",
  Phys. Rev. Lett. 80, 4558 (1998).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)

__all__ = [
    "ComplexRBMWavefunction",
    "VMCReport",
    "QuantumVMCSolver",
    "tfim_hamiltonian",
    "hamiltonian_to_matrix",
    "exact_ground_state",
]

_Observable = Hamiltonian | SparseHamiltonian | PauliString | SparsePauliString


# Internal validation & numerical helpers


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(item) for item in obj)
    return False


def _require_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {type(value).__name__}.")
    ival = int(value)
    if ival < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {ival}.")
    return ival


def _require_float(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationError(f"{name} must be a real number; got {type(value).__name__}.")
    fval = float(value)
    if not np.isfinite(fval):
        raise ValidationError(f"{name} must be finite; got {fval}.")
    if strictly_positive and fval <= 0.0:
        raise ValidationError(f"{name} must be strictly positive; got {fval}.")
    if minimum is not None and fval < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {fval}.")
    return fval


def _stable_log2cosh(z: np.ndarray) -> np.ndarray:
    """Overflow-free complex log(2 * cosh(z)) = s*z + log(1 + exp(-2*s*z)).

    Choosing s = +1 if Re(z) >= 0 else -1 guarantees Re(-2*s*z) = -2*|Re(z)| <= 0,
    so |exp(-2*s*z)| <= 1 everywhere in the complex plane without overflow.
    """
    z = np.asarray(z, dtype=np.complex128)
    sign = np.where(z.real >= 0.0, 1.0, -1.0)
    sz = sign * z
    return sz + np.log1p(np.exp(-2.0 * sz))


def _stable_tanh(z: np.ndarray) -> np.ndarray:
    """Overflow-free complex tanh(z) = s * (1 - exp(-2*s*z)) / (1 + exp(-2*s*z)).

    Analytically identical to tanh(z) while avoiding sinh/cosh overflow for large |Re(z)|.
    """
    z = np.asarray(z, dtype=np.complex128)
    sign = np.where(z.real >= 0.0, 1.0, -1.0)
    e_neg = np.exp(-2.0 * sign * z)
    return sign * (1.0 - e_neg) / (1.0 + e_neg)


def _safe_norm(vec: np.ndarray) -> float:
    """Overflow-safe Euclidean norm for complex or real vectors."""
    a = np.abs(vec)
    if a.size == 0:
        return 0.0
    m = float(np.max(a))
    if m == 0.0 or not np.isfinite(m):
        return m
    return m * float(np.linalg.norm(a / m))


def _observable_num_qubits(observable: _Observable) -> int:
    if isinstance(observable, (Hamiltonian, SparseHamiltonian)):
        return int(observable.num_qubits)
    if isinstance(observable, PauliString):
        return len(observable.paulis)
    if isinstance(observable, SparsePauliString):
        return int(observable.num_qubits)
    raise ValidationError(
        "observable must be a PauliString, SparsePauliString, Hamiltonian, or SparseHamiltonian; "
        f"got {type(observable).__name__}."
    )


def _all_spin_configurations(num_qubits: int) -> np.ndarray:
    """Return all 2^N spin configurations in big-endian qubit order (q0 = MSB).

    Bit 0 -> spin +1 (|0>), bit 1 -> spin -1 (|1>).
    """
    dim = 1 << num_qubits
    indices = np.arange(dim, dtype=np.uint64)
    shifts = np.arange(num_qubits - 1, -1, -1, dtype=np.uint64)
    bits = (indices[:, None] >> shifts[None, :]) & np.uint64(1)
    return np.where(bits == 0, 1.0, -1.0).astype(np.float64)


# Native OpenQML Hamiltonian helpers


def tfim_hamiltonian(
    num_qubits: int,
    j_coupling: float = 1.0,
    h_field: float = 1.0,
    *,
    periodic: bool = False,
) -> Hamiltonian:
    """Construct the 1D Transverse-Field Ising Model (TFIM) Hamiltonian in OpenQML IR.

    .. math::
        H = -J \\sum_{\\langle i, j \\rangle} Z_i Z_j - h \\sum_{i=0}^{N-1} X_i

    Parameters
    ----------
    num_qubits:
        Number of spins/qubits ``N >= 1``.
    j_coupling:
        Nearest-neighbor ZZ coupling strength ``J``.
    h_field:
        Transverse X magnetic field strength ``h``.
    periodic:
        If True and ``num_qubits >= 3``, includes the wrap-around bond ``(N-1, 0)``.
    """
    n = _require_int(num_qubits, "num_qubits", minimum=1)
    j = _require_float(j_coupling, "j_coupling")
    h = _require_float(h_field, "h_field")
    if not isinstance(periodic, bool):
        raise ValidationError(f"periodic must be a bool; got {type(periodic).__name__}.")

    terms: list[PauliString] = []
    if j != 0.0 and n >= 2:
        bonds = [(i, i + 1) for i in range(n - 1)]
        if periodic and n >= 3:
            bonds.append((n - 1, 0))
        for q0, q1 in bonds:
            chars = ["I"] * n
            chars[q0] = "Z"
            chars[q1] = "Z"
            terms.append(PauliString("".join(chars), -j))

    if h != 0.0:
        for q in range(n):
            chars = ["I"] * n
            chars[q] = "X"
            terms.append(PauliString("".join(chars), -h))

    if not terms:
        terms.append(PauliString("I" * n, 0.0))
    return Hamiltonian(tuple(terms))


def hamiltonian_to_matrix(observable: _Observable, *, max_qubits: int = 12) -> np.ndarray:
    """Convert an OpenQML Pauli observable or Hamiltonian to a dense Hermitian matrix."""
    n = _observable_num_qubits(observable)
    max_q = _require_int(max_qubits, "max_qubits", minimum=1)
    if n > max_q:
        raise ValidationError(
            f"Exact matrix construction supports at most {max_q} qubits; got {n}."
        )

    dim = 1 << n
    mat = np.zeros((dim, dim), dtype=np.complex128)
    pauli_mats = {
        "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    }

    for term in _pauli_terms(observable):
        if term.coefficient == 0.0:
            continue
        sites = dict(_pauli_sites(term))
        op = np.array([[1.0]], dtype=np.complex128)
        for q in range(n):
            op = np.kron(op, pauli_mats[sites.get(q, "I")])
        mat += term.coefficient * op
    return mat


def exact_ground_state(
    observable: _Observable, *, max_qubits: int = 12
) -> tuple[float, np.ndarray]:
    """Compute the exact ground state energy E0 and normalized eigenvector via diagonalization."""
    mat = hamiltonian_to_matrix(observable, max_qubits=max_qubits)
    evals, evecs = np.linalg.eigh(mat)
    return float(evals[0].real), np.asarray(evecs[:, 0], dtype=np.complex128)


# Complex RBM Neural Quantum State


class ComplexRBMWavefunction:
    """Complex Restricted Boltzmann Machine (RBM) Neural Quantum State ansatz.

    .. math::
        \\log \\psi_\\theta(s) = \\sum_{j=0}^{N-1} a_j s_j
            + \\sum_{i=0}^{M-1} \\log\\!\\left(2 \\cosh\\!\\left(b_i + \\sum_{j=0}^{N-1} s_j
            W_{ji}\\right)\\right)

    where spins :math:`s \\in \\{-1, +1\\}^N` and complex variational parameters
    :math:`\\theta = (a, b, W) \\in \\mathbb{C}^{N + M + NM}` are holomorphic.
    """

    def __init__(
        self,
        num_qubits: int,
        *,
        alpha: int | float | None = None,
        num_hidden: int | None = None,
        init_scale: float = 0.05,
        seed: int | None = None,
        visible_bias: np.ndarray | None = None,
        hidden_bias: np.ndarray | None = None,
        weights: np.ndarray | None = None,
    ) -> None:
        self.num_qubits = _require_int(num_qubits, "num_qubits", minimum=1)
        scale = _require_float(init_scale, "init_scale", minimum=0.0)

        if num_hidden is not None and alpha is not None:
            raise ValidationError("Specify either alpha or num_hidden, not both.")
        if num_hidden is not None:
            self.num_hidden = _require_int(num_hidden, "num_hidden", minimum=1)
            self.alpha = self.num_hidden / self.num_qubits
        else:
            alpha_val = (
                2.0 if alpha is None else _require_float(alpha, "alpha", strictly_positive=True)
            )
            m = int(round(alpha_val * self.num_qubits))
            if m < 1:
                raise ValidationError(
                    f"alpha * num_qubits must be >= 1; got alpha={alpha_val}, "
                    f"num_qubits={self.num_qubits}."
                )
            self.num_hidden = m
            self.alpha = self.num_hidden / self.num_qubits

        if seed is not None:
            seed = _require_int(seed, "seed", minimum=0)
        rng = np.random.default_rng(seed)

        def _init_complex(shape: tuple[int, ...]) -> np.ndarray:
            if scale == 0.0:
                return np.zeros(shape, dtype=np.complex128)
            re = rng.normal(0.0, scale, size=shape)
            im = rng.normal(0.0, scale, size=shape)
            return (re + 1.0j * im).astype(np.complex128)

        self.visible_bias = self._validate_array(
            visible_bias if visible_bias is not None else _init_complex((self.num_qubits,)),
            (self.num_qubits,),
            "visible_bias",
        )
        self.hidden_bias = self._validate_array(
            hidden_bias if hidden_bias is not None else _init_complex((self.num_hidden,)),
            (self.num_hidden,),
            "hidden_bias",
        )
        self.weights = self._validate_array(
            weights if weights is not None else _init_complex((self.num_qubits, self.num_hidden)),
            (self.num_qubits, self.num_hidden),
            "weights",
        )

    @staticmethod
    def _validate_array(arr: object, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
        if isinstance(arr, (str, bytes, Mapping)) or _contains_bool(arr):
            raise ValidationError(f"{name} must be a numeric array (not bool/str).")
        try:
            raw = np.asarray(arr)
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{name} must be a numeric array.") from exc
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            raise ValidationError(f"{name} must be a numeric array; got dtype {raw.dtype}.")
        out = raw.astype(np.complex128, copy=True)
        if out.shape != expected_shape:
            raise ValidationError(f"{name} must have shape {expected_shape}; got {out.shape}.")
        if not np.all(np.isfinite(out)):
            raise ValidationError(f"{name} must contain only finite values.")
        return out

    def _validate_spins(self, spins: np.ndarray | Sequence[float]) -> tuple[np.ndarray, bool]:
        if isinstance(spins, (str, bytes, Mapping)) or _contains_bool(spins):
            raise ValidationError("spins must be a 1D or 2D array of +1/-1 values (not bool/str).")
        try:
            raw = np.asarray(spins)
        except (TypeError, ValueError) as exc:
            raise ValidationError("spins must be a 1D or 2D numeric array.") from exc
        if (
            raw.dtype == np.bool_
            or np.issubdtype(raw.dtype, np.complexfloating)
            or not np.issubdtype(raw.dtype, np.number)
        ):
            raise ValidationError(f"spins must contain real +1/-1 values; got dtype {raw.dtype}.")
        arr = raw.astype(np.float64, copy=True)
        if arr.ndim == 1:
            if arr.shape[0] != self.num_qubits:
                raise ValidationError(
                    f"spins must have length {self.num_qubits}; got {arr.shape[0]}."
                )
            arr2d = arr[None, :]
            is_single = True
        elif arr.ndim == 2:
            if arr.shape[1] != self.num_qubits:
                raise ValidationError(
                    f"spins must have shape (batch, {self.num_qubits}); got {arr.shape}."
                )
            if arr.shape[0] == 0:
                raise ValidationError("spins batch must be non-empty.")
            arr2d = arr
            is_single = False
        else:
            raise ValidationError(f"spins must be a 1D or 2D array; got {arr.ndim}D array.")

        if not np.all(np.isfinite(arr2d)) or not np.all(np.abs(np.abs(arr2d) - 1.0) <= 1e-12):
            raise ValidationError("spins entries must be +1 or -1.")
        return arr2d, is_single

    @property
    def num_parameters(self) -> int:
        return self.num_qubits + self.num_hidden + self.num_qubits * self.num_hidden

    @property
    def parameters(self) -> np.ndarray:
        """Return a flat complex128 parameter vector ``[a, b, W.ravel()]``."""
        return np.concatenate([self.visible_bias, self.hidden_bias, self.weights.ravel()]).astype(
            np.complex128
        )

    def set_parameters(self, params: np.ndarray | Sequence[complex]) -> None:
        """Update ``(visible_bias, hidden_bias, weights)`` from a flat complex parameter vector."""
        if isinstance(params, (str, bytes, Mapping)) or _contains_bool(params):
            raise ValidationError("params must be a 1D numeric vector (not bool/str).")
        try:
            raw = np.asarray(params)
        except (TypeError, ValueError) as exc:
            raise ValidationError("params must be a 1D numeric vector.") from exc
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            raise ValidationError(f"params must be a numeric vector; got dtype {raw.dtype}.")
        vec = raw.astype(np.complex128, copy=False)
        if vec.ndim != 1 or vec.shape[0] != self.num_parameters:
            raise ValidationError(
                f"params must be a 1D vector of length {self.num_parameters}; got "
                f"shape {vec.shape}."
            )
        if not np.all(np.isfinite(vec)):
            raise ValidationError("params must contain only finite values.")
        n, m = self.num_qubits, self.num_hidden
        self.visible_bias = vec[:n].copy()
        self.hidden_bias = vec[n : n + m].copy()
        self.weights = vec[n + m :].reshape(n, m).copy()

    def copy(self) -> ComplexRBMWavefunction:
        return ComplexRBMWavefunction(
            self.num_qubits,
            num_hidden=self.num_hidden,
            init_scale=0.0,
            visible_bias=self.visible_bias.copy(),
            hidden_bias=self.hidden_bias.copy(),
            weights=self.weights.copy(),
        )

    def _effective_angles(self, spins_2d: np.ndarray) -> np.ndarray:
        return spins_2d @ self.weights + self.hidden_bias[None, :]

    def log_psi(self, spins: np.ndarray | Sequence[float]) -> np.ndarray | np.complex128:
        """Compute numerically stable ``log(psi_theta(s))`` for one spin config or a batch."""
        s2d, is_single = self._validate_spins(spins)
        theta = self._effective_angles(s2d)
        visible_term = s2d @ self.visible_bias
        hidden_term = np.sum(_stable_log2cosh(theta), axis=1)
        out = visible_term + hidden_term
        return np.complex128(out[0]) if is_single else out

    def psi(self, spins: np.ndarray | Sequence[float]) -> np.ndarray | np.complex128:
        """Compute ``psi_theta(s) = exp(log_psi(s))``."""
        lp = self.log_psi(spins)
        return np.complex128(np.exp(lp)) if np.ndim(lp) == 0 else np.exp(lp)

    def log_derivatives(self, spins: np.ndarray | Sequence[float]) -> np.ndarray:
        """Compute exact analytical holomorphic logarithmic derivatives ``O_k(s) = d log psi / d
        theta_k``.

        Ordering matches :attr:`parameters`: ``[d/da_j, d/db_i, d/dW_{ji}]`` where:
        - ``d log psi / d a_j = s_j``
        - ``d log psi / d b_i = tanh(theta_i(s))``
        - ``d log psi / d W_{ji} = s_j * tanh(theta_i(s))``
        """
        s2d, is_single = self._validate_spins(spins)
        theta = self._effective_angles(s2d)
        tanh_theta = _stable_tanh(theta)  # (B, M)
        d_a = s2d.astype(np.complex128)  # (B, N)
        d_b = tanh_theta  # (B, M)
        d_w = (s2d[:, :, None] * tanh_theta[:, None, :]).reshape(s2d.shape[0], -1)  # (B, N*M)
        out = np.concatenate([d_a, d_b, d_w], axis=1)
        return out[0] if is_single else out

    def statevector(self, *, max_qubits: int = 14) -> np.ndarray:
        """Return the normalized dense statevector in big-endian computational basis."""
        max_q = _require_int(max_qubits, "max_qubits", minimum=1)
        if self.num_qubits > max_q:
            raise ValidationError(
                f"statevector() supports at most {max_q} qubits; got {self.num_qubits}."
            )
        all_spins = _all_spin_configurations(self.num_qubits)
        lp = self.log_psi(all_spins)
        shift = float(np.max(lp.real))
        amps = np.exp(lp - shift)
        norm = float(np.linalg.norm(amps))
        if norm == 0.0 or not np.isfinite(norm):
            raise ValidationError("Wavefunction has zero or non-finite norm.")
        return (amps / norm).astype(np.complex128)


# Precompiled Pauli term representation for fast vectorized local energy


@dataclass(frozen=True)
class _CompiledPauliTerm:
    coeff: float
    z_indices: tuple[int, ...]
    y_indices: tuple[int, ...]
    flip_indices: tuple[int, ...]


def _compile_observable(observable: _Observable) -> tuple[int, tuple[_CompiledPauliTerm, ...]]:
    n = _observable_num_qubits(observable)
    compiled: list[_CompiledPauliTerm] = []
    for term in _pauli_terms(observable):
        if term.coefficient == 0.0:
            continue
        sites = _pauli_sites(term)
        z_idx = tuple(q for q, p in sites if p == "Z")
        y_idx = tuple(q for q, p in sites if p == "Y")
        flip_idx = tuple(q for q, p in sites if p in ("X", "Y"))
        compiled.append(
            _CompiledPauliTerm(
                coeff=float(term.coefficient),
                z_indices=z_idx,
                y_indices=y_idx,
                flip_indices=flip_idx,
            )
        )
    return n, tuple(compiled)


# VMC Report


@dataclass(frozen=True)
class VMCReport:
    """Immutable report produced by :class:`QuantumVMCSolver`."""

    energy: float
    energy_variance: float
    energy_error: float
    energy_history: tuple[float, ...]
    variance_history: tuple[float, ...]
    gradient_norm_history: tuple[float, ...]
    iterations: int
    converged: bool
    optimizer: str
    sampler: str
    num_qubits: int
    num_parameters: int
    acceptance_rate: float | None = None
    exact_energy: float | None = None
    exact_ground_energy: float | None = None
    relative_error: float | None = None
    ground_state_fidelity: float | None = None


# Quantum VMC + Stochastic Reconfiguration Solver


class QuantumVMCSolver:
    """Variational Monte Carlo (VMC) solver with Stochastic Reconfiguration (SR).

    Supports:
    - Any OpenQML native ``Hamiltonian``, ``SparseHamiltonian``, ``PauliString``,
      or ``SparsePauliString`` (including TFIM, Heisenberg, and general Pauli sums).
    - Exact full-Hilbert-space evaluation (``sampler="exact"``) and vectorized
      multi-chain Metropolis-Hastings MCMC (``sampler="metropolis"``).
    - Quantum Geometric Tensor (Fubini-Study metric) Stochastic Reconfiguration
      (``optimizer="sr"``) and vanilla gradient descent (``optimizer="sgd"``).
    """

    def __init__(
        self,
        hamiltonian: _Observable,
        wavefunction: ComplexRBMWavefunction,
        *,
        optimizer: str = "sr",
        sampler: str = "exact",
        learning_rate: float = 0.05,
        diag_shift: float = 1e-3,
        num_samples: int = 512,
        burn_in: int = 50,
        num_chains: int = 16,
        sweep_steps: int | None = None,
        max_step_norm: float | None = 1.0,
        seed: int | None = None,
    ) -> None:
        if not isinstance(wavefunction, ComplexRBMWavefunction):
            raise ValidationError(
                f"wavefunction must be a ComplexRBMWavefunction; got {type(wavefunction).__name__}."
            )
        n_ham, compiled_terms = _compile_observable(hamiltonian)
        if wavefunction.num_qubits != n_ham:
            raise ValidationError(
                f"wavefunction num_qubits ({wavefunction.num_qubits}) does not match "
                f"hamiltonian num_qubits ({n_ham})."
            )

        if optimizer not in ("sr", "sgd"):
            raise ValidationError(f"optimizer must be 'sr' or 'sgd'; got {optimizer!r}.")
        if sampler not in ("exact", "metropolis"):
            raise ValidationError(f"sampler must be 'exact' or 'metropolis'; got {sampler!r}.")
        if sampler == "exact" and n_ham > 14:
            raise ValidationError(
                f"Exact sampler supports at most 14 qubits; got {n_ham}. Use sampler='metropolis'."
            )

        self.hamiltonian = hamiltonian
        self.wavefunction = wavefunction
        self.num_qubits = n_ham
        self._compiled_terms = compiled_terms
        self.optimizer = optimizer
        self.sampler = sampler
        self.learning_rate = _require_float(learning_rate, "learning_rate", strictly_positive=True)
        self.diag_shift = _require_float(diag_shift, "diag_shift", minimum=0.0)
        self.num_samples = _require_int(num_samples, "num_samples", minimum=1)
        self.burn_in = _require_int(burn_in, "burn_in", minimum=0)
        self.num_chains = _require_int(num_chains, "num_chains", minimum=1)
        self.sweep_steps = (
            self.num_qubits
            if sweep_steps is None
            else _require_int(sweep_steps, "sweep_steps", minimum=1)
        )
        self.max_step_norm = (
            None
            if max_step_norm is None
            else _require_float(max_step_norm, "max_step_norm", strictly_positive=True)
        )

        if seed is not None:
            seed = _require_int(seed, "seed", minimum=0)
        self._rng = np.random.default_rng(seed)
        self._all_spins: np.ndarray | None = (
            _all_spin_configurations(self.num_qubits) if self.num_qubits <= 14 else None
        )
        # Prepack compiled Pauli terms into flat CSR buffers for O(B*T*k*H) C99/incremental local
        # energy
        self._csr_coeffs = np.array([complex(t.coeff) for t in compiled_terms], dtype=np.complex128)
        z_off, z_idx = [0], []
        y_off, y_idx = [0], []
        f_off, f_idx = [0], []
        for t in compiled_terms:
            z_idx.extend(int(q) for q in t.z_indices)
            z_off.append(len(z_idx))
            y_idx.extend(int(q) for q in t.y_indices)
            y_off.append(len(y_idx))
            f_idx.extend(int(q) for q in t.flip_indices)
            f_off.append(len(f_idx))
        self._csr_z_off = np.array(z_off, dtype=np.int32)
        self._csr_z_idx = np.array(z_idx, dtype=np.int32)
        self._csr_y_off = np.array(y_off, dtype=np.int32)
        self._csr_y_idx = np.array(y_idx, dtype=np.int32)
        self._csr_f_off = np.array(f_off, dtype=np.int32)
        self._csr_f_idx = np.array(f_idx, dtype=np.int32)

    @classmethod
    def for_tfim(
        cls,
        num_qubits: int,
        *,
        j_coupling: float = 1.0,
        h_field: float = 1.0,
        periodic: bool = False,
        alpha: int | float = 2,
        init_scale: float = 0.05,
        seed: int | None = None,
        **solver_kwargs,
    ) -> QuantumVMCSolver:
        """Convenience constructor for a 1D TFIM ground-state VMC solver."""
        ham = tfim_hamiltonian(
            num_qubits, j_coupling=j_coupling, h_field=h_field, periodic=periodic
        )
        wf = ComplexRBMWavefunction(num_qubits, alpha=alpha, init_scale=init_scale, seed=seed)
        return cls(ham, wf, seed=seed, **solver_kwargs)

    # Local energy & observables

    def local_energy(self, spins: np.ndarray | Sequence[float]) -> np.ndarray | np.complex128:
        """
        Compute local energy ``E_loc(s) = <s|H|psi> / <s|psi>`` using O(B*T*k*H) C99/incremental
        updates.
        """
        s2d, is_single = self.wavefunction._validate_spins(spins)
        batch_size = s2d.shape[0]
        a = np.ascontiguousarray(self.wavefunction.visible_bias, dtype=np.complex128)
        b = np.ascontiguousarray(self.wavefunction.hidden_bias, dtype=np.complex128)
        w = np.ascontiguousarray(self.wavefunction.weights, dtype=np.complex128)
        s_c = np.ascontiguousarray(s2d, dtype=np.float64)

        # Precompute hidden pre-activations theta(s) = b + s @ W and log(2*cosh(theta)) ONCE per
        # batch
        theta = np.ascontiguousarray(b[None, :] + s_c @ w, dtype=np.complex128)
        l2c = np.ascontiguousarray(_stable_log2cosh(theta), dtype=np.complex128)

        try:
            from . import _cpu_kernels as _ck

            c_fn = getattr(_ck, "nqs_rbm_local_energy_batch", None)
        except ImportError:
            c_fn = None

        if c_fn is not None and len(self._compiled_terms) > 0:
            e_loc = np.empty(batch_size, dtype=np.complex128)
            c_fn(
                s_c,
                a,
                w,
                theta,
                l2c,
                self._csr_coeffs,
                self._csr_z_off,
                self._csr_z_idx,
                self._csr_y_off,
                self._csr_y_idx,
                self._csr_f_off,
                self._csr_f_idx,
                e_loc,
            )
            if np.all(np.isfinite(e_loc)) and (
                batch_size == 0 or float(np.max(np.abs(e_loc))) < 1e300
            ):
                return np.complex128(e_loc[0]) if is_single else e_loc

        # Fast O(B*T*k*H) incremental NumPy fallback (avoids full O(B*N*H) matmul per term)
        e_loc = np.zeros(batch_size, dtype=np.complex128)
        for term in self._compiled_terms:
            me = np.full(batch_size, term.coeff, dtype=np.complex128)
            for q in term.z_indices:
                me *= s_c[:, q]
            for q in term.y_indices:
                me *= (-1.0j) * s_c[:, q]

            if not term.flip_indices:
                e_loc += me
            else:
                flips = term.flip_indices
                log_ratio = np.zeros(batch_size, dtype=np.complex128)
                dtheta = np.zeros_like(theta)
                for q in flips:
                    sq2 = -2.0 * s_c[:, q]
                    log_ratio += sq2 * a[q]
                    dtheta += sq2[:, None] * w[q][None, :]
                log_ratio += np.sum(_stable_log2cosh(theta + dtheta) - l2c, axis=1)
                max_re = max(0.0, 680.0 - math.log(max(abs(term.coeff), 1.0)))
                re = np.clip(log_ratio.real, -700.0, max_re)
                im = log_ratio.imag
                e_loc += me * (np.exp(re) * (np.cos(im) + 1.0j * np.sin(im)))

        return np.complex128(e_loc[0]) if is_single else e_loc

    def _exact_statevector(self) -> np.ndarray:
        if self._all_spins is None:
            raise ValidationError(
                f"Exact energy evaluation supports at most 14 qubits; got {self.num_qubits}."
            )
        lp = self.wavefunction.log_psi(self._all_spins)
        max_re = float(np.max(lp.real))
        if not np.isfinite(max_re):
            raise ValidationError("Wavefunction has zero or non-finite norm over all spin states.")
        psi = np.exp(lp - max_re)
        norm = float(np.linalg.norm(psi))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValidationError("Wavefunction has zero or non-finite norm over all spin states.")
        psi /= norm
        return psi

    def _apply_hamiltonian_to_state(self, psi: np.ndarray) -> np.ndarray:
        assert self._all_spins is not None
        dim = psi.shape[0]
        indices = np.arange(dim, dtype=np.intp)
        s_all = self._all_spins
        h_psi = np.zeros(dim, dtype=np.complex128)
        n = self.num_qubits
        for term in self._compiled_terms:
            me = np.full(dim, term.coeff, dtype=np.complex128)
            for q in term.z_indices:
                me *= s_all[:, q]
            for q in term.y_indices:
                me *= (-1.0j) * s_all[:, q]
            if not term.flip_indices:
                h_psi += me * psi
            else:
                flip_mask = 0
                for q in term.flip_indices:
                    flip_mask |= 1 << (n - 1 - q)
                h_psi += me * psi[indices ^ flip_mask]
        return h_psi

    def _exact_qgt_and_force(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        assert self._all_spins is not None
        psi = self._exact_statevector()
        h_psi = self._apply_hamiltonian_to_state(psi)
        e_mean_complex = np.vdot(psi, h_psi)
        energy = float(e_mean_complex.real)
        h2_mean = float(np.vdot(h_psi, h_psi).real)
        variance = max(0.0, h2_mean - energy * energy)

        active = (psi.real != 0.0) | (psi.imag != 0.0)
        psi_act = psi[active]
        h_psi_act = h_psi[active]
        w_act = (psi_act.real * psi_act.real) + (psi_act.imag * psi_act.imag)
        s_act = self._all_spins[active]

        o_mat = self.wavefunction.log_derivatives(s_act)  # (B_act, P)
        o_mean = np.sum(w_act[:, None] * o_mat, axis=0)  # (P,)
        delta_o = o_mat - o_mean[None, :]  # (B_act, P)

        # psi(s)^* * (H|psi>(s) - E * psi(s)) avoids dividing by underflowed psi(s)
        w_delta_e = psi_act.conj() * (h_psi_act - e_mean_complex * psi_act)  # (B_act,)
        force = np.sum(w_delta_e[:, None] * delta_o.conj(), axis=0)  # (P,)

        weighted_delta_o = delta_o * w_act[:, None]
        qgt = delta_o.conj().T @ weighted_delta_o
        qgt = 0.5 * (qgt + qgt.conj().T)
        return qgt, force, energy, variance

    def exact_energy(self) -> tuple[float, float]:
        """Compute exact variational energy ``<H>`` and variance ``Var(H)`` over all 2^N states.

        Strictly obeys the Rayleigh-Ritz variational principle ``<H> >= E_0`` for any
        Hermitian Hamiltonian.
        """
        psi = self._exact_statevector()
        h_psi = self._apply_hamiltonian_to_state(psi)
        energy = float(np.vdot(psi, h_psi).real)
        h2_mean = float(np.vdot(h_psi, h_psi).real)
        variance = h2_mean - energy * energy
        return energy, max(0.0, variance)

    # Vectorized multi-chain Metropolis-Hastings sampler

    def sample_metropolis(
        self,
        num_samples: int | None = None,
        *,
        burn_in: int | None = None,
        num_chains: int | None = None,
        sweep_steps: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Draw spin configurations distributed as ``|psi(s)|^2`` via Metropolis-Hastings MCMC."""
        n_samp = (
            self.num_samples
            if num_samples is None
            else _require_int(num_samples, "num_samples", minimum=1)
        )
        n_burn = self.burn_in if burn_in is None else _require_int(burn_in, "burn_in", minimum=0)
        n_chains = (
            self.num_chains
            if num_chains is None
            else _require_int(num_chains, "num_chains", minimum=1)
        )
        n_sweep = (
            self.sweep_steps
            if sweep_steps is None
            else _require_int(sweep_steps, "sweep_steps", minimum=1)
        )

        spins = self._rng.choice(np.array([-1.0, 1.0]), size=(n_chains, self.num_qubits))
        log_psi_cur = self.wavefunction.log_psi(spins)

        steps_per_chain = int(np.ceil(n_samp / n_chains))
        collected = np.empty((steps_per_chain, n_chains, self.num_qubits), dtype=np.float64)

        total_proposals = 0
        total_accepted = 0
        chain_idx = np.arange(n_chains)

        for step_idx in range(n_burn + steps_per_chain):
            for _ in range(n_sweep):
                flip_sites = self._rng.integers(0, self.num_qubits, size=n_chains)
                proposed = spins.copy()
                proposed[chain_idx, flip_sites] *= -1.0
                log_psi_prop = self.wavefunction.log_psi(proposed)

                log_ratio = 2.0 * (log_psi_prop.real - log_psi_cur.real)
                u = self._rng.random(n_chains)
                accept = (log_ratio >= 0.0) | (np.log(np.maximum(u, 1e-300)) < log_ratio)

                spins[accept] = proposed[accept]
                log_psi_cur[accept] = log_psi_prop[accept]
                total_proposals += n_chains
                total_accepted += int(np.sum(accept))

            if step_idx >= n_burn:
                collected[step_idx - n_burn] = spins

        flat_samples = collected.reshape(-1, self.num_qubits)[:n_samp]
        acceptance_rate = total_accepted / max(1, total_proposals)
        return flat_samples, float(acceptance_rate)

    # Quantum Geometric Tensor (QGT) & Energy Force Vector

    def compute_qgt_and_force(
        self,
        spins: np.ndarray,
        *,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Compute the Quantum Geometric Tensor ``S`` and energy force vector ``F``.

        For holomorphic complex parameters ``theta``:
        - ``F_k = <O_k^* E_loc> - <O_k^*><E_loc> = dE / d(theta_k^*)``
        - ``S_{kk'} = <O_k^* O_{k'}> - <O_k^*><O_{k'}>`` (Hermitian PSD)
        """
        s2d, _ = self.wavefunction._validate_spins(spins)
        n_samp = s2d.shape[0]
        if weights is None:
            w = np.full(n_samp, 1.0 / n_samp, dtype=np.float64)
        else:
            if isinstance(weights, (str, bytes, Mapping)) or _contains_bool(weights):
                raise ValidationError("weights must be a finite non-negative 1D real array.")
            try:
                raw_w = np.asarray(weights)
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "weights must be a finite non-negative 1D real array."
                ) from exc
            if (
                raw_w.dtype == np.bool_
                or np.issubdtype(raw_w.dtype, np.complexfloating)
                or not np.issubdtype(raw_w.dtype, np.number)
            ):
                raise ValidationError("weights must be a finite non-negative 1D real array.")
            w = raw_w.astype(np.float64, copy=False)
            if w.shape != (n_samp,) or np.any(w < 0.0) or not np.all(np.isfinite(w)):
                raise ValidationError(
                    "weights must be a finite non-negative 1D array matching spins."
                )
            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                raise ValidationError("weights must have strictly positive sum.")
            w = w / w_sum

        if (
            self.sampler == "exact"
            and self._all_spins is not None
            and weights is not None
            and s2d.shape == self._all_spins.shape
            and np.array_equal(s2d, self._all_spins)
        ):
            psi = self._exact_statevector()
            psi_w = (psi.real * psi.real) + (psi.imag * psi.imag)
            if np.allclose(w, psi_w, rtol=1e-10, atol=1e-12):
                return self._exact_qgt_and_force()

        active = w > 0.0
        w_act = w[active]
        s_act = s2d[active]
        e_loc = self.local_energy(s_act)  # (B_act,)
        o_mat = self.wavefunction.log_derivatives(s_act)  # (B_act, P)

        e_mean_complex = np.sum(w_act * e_loc)
        energy = float(e_mean_complex.real)
        diff = np.abs(e_loc - energy)
        with np.errstate(over="ignore"):
            variance = float(np.sum(w_act * (diff * diff)).real)
        if not np.isfinite(variance):
            variance = float(np.finfo(np.float64).max)

        o_mean = np.sum(w_act[:, None] * o_mat, axis=0)  # (P,)
        delta_o = o_mat - o_mean[None, :]  # (B_act, P)
        delta_e = e_loc - e_mean_complex  # (B_act,)

        force = np.sum((w_act * delta_e)[:, None] * delta_o.conj(), axis=0)  # (P,)
        # Hermitian QGT: S = sum_s w(s) delta_O(s)^* delta_O(s)^T
        weighted_delta_o = delta_o * w_act[:, None]
        qgt = delta_o.conj().T @ weighted_delta_o
        # Enforce exact numerical Hermiticity
        qgt = 0.5 * (qgt + qgt.conj().T)

        return qgt, force, energy, max(0.0, variance)

    # Optimization Step & Full VMC Solve Loop

    def _compute_update(self, qgt: np.ndarray, force: np.ndarray, diag_shift: float) -> np.ndarray:
        if not np.all(np.isfinite(force)) or not np.all(np.isfinite(qgt)):
            raise ValidationError(
                "Non-finite values encountered in VMC force or Quantum Geometric Tensor."
            )
        f_scale = float(np.max(np.abs(force))) if force.size else 0.0
        if not np.isfinite(f_scale) or f_scale == 0.0:
            if not np.isfinite(f_scale):
                raise ValidationError("Non-finite force scale encountered in VMC update.")
            return np.zeros_like(force)
        f_scaled = force / f_scale
        if self.optimizer == "sgd":
            u = f_scaled.copy()
        else:
            p = qgt.shape[0]
            reg_qgt = qgt + diag_shift * np.eye(p, dtype=np.complex128)
            try:
                u = np.linalg.solve(reg_qgt, f_scaled)
            except np.linalg.LinAlgError:
                u, *_ = np.linalg.lstsq(reg_qgt, f_scaled, rcond=1e-10)
            if not np.all(np.isfinite(u)):
                u, *_ = np.linalg.lstsq(reg_qgt, f_scaled, rcond=1e-8)
            if not np.all(np.isfinite(u)):
                raise ValidationError("Non-finite VMC parameter update encountered.")

        u_norm = _safe_norm(u)
        if not np.isfinite(u_norm):
            raise ValidationError("Non-finite VMC parameter update norm encountered.")
        if self.max_step_norm is not None and u_norm > 0.0:
            if f_scale > self.max_step_norm / u_norm:
                return u * (self.max_step_norm / u_norm)
        step_vec = u * f_scale
        if not np.all(np.isfinite(step_vec)):
            raise ValidationError("Non-finite VMC parameter update encountered.")
        return step_vec

    def step(
        self,
        *,
        learning_rate: float | None = None,
        diag_shift: float | None = None,
    ) -> tuple[float, float, float, float, float | None]:
        """Perform a single VMC optimization step.

        Returns ``(energy, variance, energy_error, grad_norm, acceptance_rate)``.
        """
        lr = (
            self.learning_rate
            if learning_rate is None
            else _require_float(learning_rate, "learning_rate", strictly_positive=True)
        )
        shift = (
            self.diag_shift
            if diag_shift is None
            else _require_float(diag_shift, "diag_shift", minimum=0.0)
        )

        if self.sampler == "exact":
            assert self._all_spins is not None
            qgt, force, energy, variance = self._exact_qgt_and_force()
            energy_error = 0.0
            acceptance_rate = None
        else:
            samples, acceptance_rate = self.sample_metropolis()
            qgt, force, energy, variance = self.compute_qgt_and_force(samples)
            energy_error = float(np.sqrt(variance / samples.shape[0]))

        grad_norm = _safe_norm(force)
        delta = self._compute_update(qgt, force, shift)
        new_params = self.wavefunction.parameters - lr * delta
        self.wavefunction.set_parameters(new_params)
        return energy, variance, energy_error, grad_norm, acceptance_rate

    def solve(
        self,
        num_steps: int = 100,
        *,
        tol: float = 1e-6,
        diag_shift_decay: float = 1.0,
        min_diag_shift: float = 1e-6,
        exact_reference: bool = False,
    ) -> VMCReport:
        """Run VMC optimization to find the variational ground state of the Hamiltonian.

        Parameters
        ----------
        num_steps:
            Maximum number of optimization iterations.
        tol:
            Convergence tolerance on the energy gradient norm (and variance for exact sampler).
        diag_shift_decay:
            Multiplicative decay factor applied to ``diag_shift`` each step (in ``(0, 1]``).
        min_diag_shift:
            Lower bound on decayed ``diag_shift``.
        exact_reference:
            If True and ``num_qubits <= 12``, also computes exact diagonalization ground
            energy ``E_0``, relative error, and ground-state fidelity ``|<psi_0|psi_RBM>|^2``.
        """
        n_steps = _require_int(num_steps, "num_steps", minimum=1)
        tol_val = _require_float(tol, "tol", minimum=0.0)
        decay = _require_float(diag_shift_decay, "diag_shift_decay", strictly_positive=True)
        if decay > 1.0:
            raise ValidationError(f"diag_shift_decay must be in (0, 1]; got {decay}.")
        min_shift = _require_float(min_diag_shift, "min_diag_shift", minimum=0.0)
        if not isinstance(exact_reference, bool):
            raise ValidationError(
                f"exact_reference must be a bool; got {type(exact_reference).__name__}."
            )

        energy_hist: list[float] = []
        var_hist: list[float] = []
        grad_hist: list[float] = []
        acc_rates: list[float] = []

        cur_shift = self.diag_shift
        converged = False
        last_err = 0.0

        for _ in range(n_steps):
            energy, variance, energy_err, grad_norm, acc = self.step(diag_shift=cur_shift)
            energy_hist.append(energy)
            var_hist.append(variance)
            grad_hist.append(grad_norm)
            last_err = energy_err
            if acc is not None:
                acc_rates.append(acc)

            if grad_norm <= tol_val:
                converged = True
                break
            cur_shift = max(min_shift, cur_shift * decay)

        # Final fresh evaluation at the updated parameters
        if self.sampler == "exact":
            final_energy, final_var = self.exact_energy()
            final_err = 0.0
            exact_e: float | None = final_energy
        else:
            samples, acc = self.sample_metropolis()
            acc_rates.append(acc)
            _, _, final_energy, final_var = self.compute_qgt_and_force(samples)
            final_err = float(np.sqrt(final_var / samples.shape[0]))
            exact_e = self.exact_energy()[0] if self._all_spins is not None else None

        mean_acc = float(np.mean(acc_rates)) if acc_rates else None

        exact_e0: float | None = None
        rel_err: float | None = None
        fidelity: float | None = None
        if exact_reference and self.num_qubits <= 12:
            h_mat = hamiltonian_to_matrix(self.hamiltonian, max_qubits=12)
            evals, evecs = np.linalg.eigh(h_mat)
            exact_e0 = float(evals[0].real)
            ref_e = exact_e if exact_e is not None else final_energy
            denom = max(abs(exact_e0), 1e-12)
            rel_err = float(abs(ref_e - exact_e0) / denom)
            psi_rbm = self.wavefunction.statevector()
            gs_mask = (evals - evals[0]) <= 1e-10
            overlaps = evecs[:, gs_mask].conj().T @ psi_rbm
            fidelity = float(np.clip(np.sum(np.abs(overlaps) ** 2), 0.0, 1.0))

        return VMCReport(
            energy=final_energy,
            energy_variance=final_var,
            energy_error=final_err if self.sampler == "metropolis" else last_err,
            energy_history=tuple(energy_hist),
            variance_history=tuple(var_hist),
            gradient_norm_history=tuple(grad_hist),
            iterations=len(energy_hist),
            converged=converged,
            optimizer=self.optimizer,
            sampler=self.sampler,
            num_qubits=self.num_qubits,
            num_parameters=self.wavefunction.num_parameters,
            acceptance_rate=mean_acc,
            exact_energy=exact_e,
            exact_ground_energy=exact_e0,
            relative_error=rel_err,
            ground_state_fidelity=fidelity,
        )
