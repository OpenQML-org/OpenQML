"""Neural Quantum States (Complex RBM) & Variational Monte Carlo with Stochastic Reconfiguration.

Pure-NumPy/SciPy implementation integrated with OpenQML's native Pauli/Hamiltonian IR
(`PauliString`, `Hamiltonian`, `SparsePauliString`, `SparseHamiltonian`).

References
----------
- G. Carleo & M. Troyer, "Solving the quantum many-body problem with artificial
  neural networks", Science 355, 602-606 (2017).
- S. Sorella, "Green Function Monte Carlo with Stochastic Reconfiguration",
  Phys. Rev. Lett. 80, 4558 (1998).
- A. Chen & M. Heyl, "Empowering deep neural quantum states through efficient
  optimization" (MinSR), Nature Physics 20, 1476-1481 (2024).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ResourceError, ValidationError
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
_LOG2 = math.log(2.0)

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


def _real_complex_matmul(a_real: np.ndarray, b_complex: np.ndarray) -> np.ndarray:
    """Compute real @ complex matrix product using real BLAS DGEMM on interleaved float64 view."""
    a_c = np.ascontiguousarray(a_real, dtype=np.float64)
    b_c = np.ascontiguousarray(b_complex, dtype=np.complex128)
    if b_c.ndim == 1:
        b_f64 = b_c.view(np.float64).reshape(b_c.shape[0], 2)
        out_f64 = a_c @ b_f64
        return np.ascontiguousarray(out_f64).view(np.complex128).reshape(a_c.shape[:-1])
    b_f64 = b_c.view(np.float64).reshape(b_c.shape[0], 2 * b_c.shape[1])
    out_f64 = a_c @ b_f64
    out_shape = a_c.shape[:-1] + (b_c.shape[1],)
    return np.ascontiguousarray(out_f64).view(np.complex128).reshape(out_shape)


def _stable_log2cosh(z: np.ndarray) -> np.ndarray:
    """Overflow-free complex log(2 * cosh(z)) = s*z + log(1 + exp(-2*s*z)).

    Choosing s = +1 if Re(z) >= 0 else -1 guarantees Re(-2*s*z) = -2*|Re(z)| <= 0,
    so |exp(-2*s*z)| <= 1 everywhere in the complex plane without overflow.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    sz = np.where(z_arr.real >= 0.0, z_arr, -z_arr)
    out = -2.0 * sz
    np.exp(out, out=out)
    np.log1p(out, out=out)
    out += sz
    return out


def _stable_log2cosh_real(z: np.ndarray) -> np.ndarray:
    """Overflow-free real part Re(log(2 * cosh(z))) using real float64 operations.

    Uses Re(log(2 * cosh(x + i y))) = |x| + 0.5 * log1p(e * (2 * cos(2y) + e))
    where e = exp(-2 * |x|) in (0, 1].
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    ax = np.abs(z_arr.real)
    e = np.exp(-2.0 * ax)
    arg = 2.0 * np.cos(2.0 * z_arr.imag)
    arg += e
    arg *= e
    np.maximum(arg, -1.0, out=arg)
    np.log1p(arg, out=arg)
    arg *= 0.5
    arg += ax
    return arg


def _stable_tanh(z: np.ndarray) -> np.ndarray:
    """Overflow-free complex tanh(z) = s * (1 - exp(-2*s*z)) / (1 + exp(-2*s*z)).

    Analytically identical to tanh(z) while avoiding sinh/cosh overflow for large |Re(z)|.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    sign = np.where(z_arr.real >= 0.0, 1.0, -1.0)
    e_neg = (-2.0 * sign) * z_arr
    np.exp(e_neg, out=e_neg)
    denom = 1.0 + e_neg
    np.negative(e_neg, out=e_neg)
    e_neg += 1.0
    e_neg /= denom
    e_neg *= sign
    return e_neg


def _safe_norm(vec: np.ndarray) -> float:
    """Overflow-safe Euclidean norm for complex or real vectors."""
    a = np.abs(vec)
    if a.size == 0:
        return 0.0
    m = float(np.max(a))
    if m == 0.0 or not np.isfinite(m):
        return m
    return m * float(np.linalg.norm(a / m))


def _hermitian_gram(a_mat: np.ndarray, *, dual: bool, full: bool) -> np.ndarray:
    """Compute A^H A or its sample-space dual, filling only the lower triangle by default."""
    a = np.ascontiguousarray(a_mat, dtype=np.complex128)
    if not a.size:
        size = a.shape[0 if dual else 1]
        return np.zeros((size, size), dtype=np.complex128)
    from scipy.linalg.blas import zherk

    # The Fortran-contiguous transpose gives the conjugate of the desired Gram matrix.
    gram = zherk(1.0, a.T, trans=2 if dual else 0, lower=1)
    np.conjugate(gram, out=gram)
    if full:
        triu = np.triu_indices(gram.shape[0], k=1)
        gram[triu] = gram.T[triu].conj()
    return gram


def _mirror_lower_to_full_hermitian(mat: np.ndarray) -> np.ndarray:
    """Populate the upper triangle of a lower-triangular Hermitian matrix."""
    n = mat.shape[0]
    out = mat.copy()
    triu = np.triu_indices(n, k=1)
    out[triu] = out.T[triu].conj()
    out[np.arange(n), np.arange(n)] = out.diagonal().real
    return out


def _solve_hermitian_shifted(
    gram_lower: np.ndarray,
    rhs: np.ndarray,
    diag_shift: float,
    *,
    is_full: bool = False,
) -> np.ndarray:
    """Solve (G + diag_shift * I) x = rhs for Hermitian PSD G via Cholesky with safe fallbacks."""
    n = gram_lower.shape[0]
    mat = gram_lower.copy()
    idx = np.arange(n)
    mat[idx, idx] = mat[idx, idx].real + diag_shift

    if diag_shift > 0.0 and n:
        from scipy.linalg import cho_factor, cho_solve

        try:
            c_fac, lower = cho_factor(mat, lower=True, overwrite_a=False, check_finite=False)
            sol = cho_solve((c_fac, lower), rhs, check_finite=False)
            if np.all(np.isfinite(sol)):
                return sol
        except np.linalg.LinAlgError:
            pass

    full_mat = mat if is_full else _mirror_lower_to_full_hermitian(mat)
    try:
        sol = np.linalg.solve(full_mat, rhs)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(full_mat, rhs, rcond=1e-10)
    if not np.all(np.isfinite(sol)):
        sol, *_ = np.linalg.lstsq(full_mat, rhs, rcond=1e-8)
    if not np.all(np.isfinite(sol)):
        raise ValidationError("Non-finite VMC parameter update encountered.")
    return sol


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


def hamiltonian_to_matrix(
    observable: _Observable, *, max_qubits: int | None = None, max_memory_mb: float | None = None
) -> np.ndarray:
    """Convert an OpenQML Pauli observable or Hamiltonian to a dense Hermitian matrix."""
    from ..compute.kernel import check_qubit_memory_budget

    n = _observable_num_qubits(observable)
    max_q = None if max_qubits is None else _require_int(max_qubits, "max_qubits", minimum=1)
    check_qubit_memory_budget(
        n,
        exponent_scale=2,
        itemsize=16,
        copies=2,
        max_memory_mb=max_memory_mb,
        max_qubits=max_q,
        label="Dense Hamiltonian matrix",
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
    observable: _Observable, *, max_qubits: int | None = None, max_memory_mb: float | None = None
) -> tuple[float, np.ndarray]:
    """Compute the exact ground state energy E0 and normalized eigenvector via diagonalization."""
    mat = hamiltonian_to_matrix(observable, max_qubits=max_qubits, max_memory_mb=max_memory_mb)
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
        return _real_complex_matmul(spins_2d, self.weights) + self.hidden_bias[None, :]

    def _log_psi_unchecked(self, s2d: np.ndarray) -> np.ndarray:
        theta = self._effective_angles(s2d)
        visible_term = _real_complex_matmul(s2d, self.visible_bias)
        hidden_term = np.sum(_stable_log2cosh(theta), axis=1)
        return visible_term + hidden_term

    def log_psi(self, spins: np.ndarray | Sequence[float]) -> np.ndarray | np.complex128:
        """Compute numerically stable ``log(psi_theta(s))`` for one spin config or a batch."""
        s2d, is_single = self._validate_spins(spins)
        out = self._log_psi_unchecked(s2d)
        return np.complex128(out[0]) if is_single else out

    def psi(self, spins: np.ndarray | Sequence[float]) -> np.ndarray | np.complex128:
        """Compute ``psi_theta(s) = exp(log_psi(s))``."""
        lp = self.log_psi(spins)
        return np.complex128(np.exp(lp)) if np.ndim(lp) == 0 else np.exp(lp)

    def _log_derivatives_from_tanh(self, s2d: np.ndarray, tanh_theta: np.ndarray) -> np.ndarray:
        batch, n = s2d.shape
        m = self.num_hidden
        out = np.empty((batch, n + m + n * m), dtype=np.complex128)
        out[:, :n] = s2d
        out[:, n : n + m] = tanh_theta
        np.multiply(
            s2d[:, :, None],
            tanh_theta[:, None, :],
            out=out[:, n + m :].reshape(batch, n, m),
        )
        return out

    def _log_derivatives_unchecked(self, s2d: np.ndarray) -> np.ndarray:
        theta = self._effective_angles(s2d)
        return self._log_derivatives_from_tanh(s2d, _stable_tanh(theta))

    def log_derivatives(self, spins: np.ndarray | Sequence[float]) -> np.ndarray:
        """Compute exact analytical holomorphic logarithmic derivatives ``O_k(s) = d log psi / d
        theta_k``.

        Ordering matches :attr:`parameters`: ``[d/da_j, d/db_i, d/dW_{ji}]`` where:
        - ``d log psi / d a_j = s_j``
        - ``d log psi / d b_i = tanh(theta_i(s))``
        - ``d log psi / d W_{ji} = s_j * tanh(theta_i(s))``
        """
        s2d, is_single = self._validate_spins(spins)
        out = self._log_derivatives_unchecked(s2d)
        return out[0] if is_single else out

    def statevector(
        self, *, max_qubits: int | None = None, max_memory_mb: float | None = None
    ) -> np.ndarray:
        """Return the normalized dense statevector in big-endian computational basis."""
        from ..compute.kernel import check_qubit_memory_budget

        max_q = None if max_qubits is None else _require_int(max_qubits, "max_qubits", minimum=1)
        check_qubit_memory_budget(
            self.num_qubits,
            exponent_scale=1,
            itemsize=128 + 32 * self.num_qubits + 128 * self.num_hidden,
            max_memory_mb=max_memory_mb,
            max_qubits=max_q,
            label="NQS dense statevector",
        )
        all_spins = _all_spin_configurations(self.num_qubits)
        lp = self._log_psi_unchecked(all_spins)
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


@dataclass(frozen=True)
class _FlipSubTerm:
    eff_coeff: complex
    sign_indices: tuple[int, ...]


@dataclass(frozen=True)
class _FlipGroup:
    flip_indices: tuple[int, ...]
    subterms: tuple[_FlipSubTerm, ...]
    const_coeff: complex | None  # Non-None when matrix element is spin-independent
    max_re: float
    max_abs_coeff: float


@dataclass(frozen=True)
class _GroupedObservable:
    diag_const: float
    diag_1_vec: np.ndarray | None  # (N,) float64 for single-Z terms
    diag_2_q0: np.ndarray  # (D2,) intp
    diag_2_q1: np.ndarray  # (D2,) intp
    diag_2_coeff: np.ndarray  # (D2,) float64
    diag_general: tuple[_CompiledPauliTerm, ...]
    flip1_groups: tuple[_FlipGroup, ...]
    flip1_sites: np.ndarray  # (K1,) intp
    flip1_const_coeffs: np.ndarray | None  # (K1,) complex128 if all 1-flip groups are constant
    flip2_groups: tuple[_FlipGroup, ...]
    flip2_q0: np.ndarray  # (K2,) intp
    flip2_q1: np.ndarray  # (K2,) intp
    flipk_groups: tuple[_FlipGroup, ...]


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


def _group_compiled_observable(
    num_qubits: int, compiled_terms: tuple[_CompiledPauliTerm, ...]
) -> _GroupedObservable:
    diag_const = 0.0
    diag_1_vec = np.zeros(num_qubits, dtype=np.float64)
    has_diag_1 = False
    diag_2_map: dict[tuple[int, int], float] = {}
    diag_general: list[_CompiledPauliTerm] = []
    off_diag_map: dict[tuple[int, ...], list[_CompiledPauliTerm]] = {}

    for term in compiled_terms:
        if not term.flip_indices:
            nz = len(term.z_indices)
            if nz == 0:
                diag_const += term.coeff
            elif nz == 1:
                diag_1_vec[term.z_indices[0]] += term.coeff
                has_diag_1 = True
            elif nz == 2:
                q0, q1 = term.z_indices
                key = (q0, q1) if q0 <= q1 else (q1, q0)
                diag_2_map[key] = diag_2_map.get(key, 0.0) + term.coeff
            else:
                diag_general.append(term)
        else:
            fkey = tuple(sorted(term.flip_indices))
            off_diag_map.setdefault(fkey, []).append(term)

    diag_2_items = [(k[0], k[1], c) for k, c in diag_2_map.items() if c != 0.0]
    if diag_2_items:
        diag_2_q0 = np.array([x[0] for x in diag_2_items], dtype=np.intp)
        diag_2_q1 = np.array([x[1] for x in diag_2_items], dtype=np.intp)
        diag_2_coeff = np.array([x[2] for x in diag_2_items], dtype=np.float64)
    else:
        diag_2_q0 = np.empty(0, dtype=np.intp)
        diag_2_q1 = np.empty(0, dtype=np.intp)
        diag_2_coeff = np.empty(0, dtype=np.float64)

    flip1: list[_FlipGroup] = []
    flip2: list[_FlipGroup] = []
    flipk: list[_FlipGroup] = []

    for fkey, grp_terms in off_diag_map.items():
        # Combine subterms that share the exact same sign_indices
        sub_map: dict[tuple[int, ...], complex] = {}
        abs_sum = 0.0
        for t in grp_terms:
            eff_c = complex(t.coeff) * ((-1.0j) ** len(t.y_indices))
            s_idx = tuple(sorted(t.z_indices + t.y_indices))
            sub_map[s_idx] = sub_map.get(s_idx, 0.0j) + eff_c
            abs_sum += abs(t.coeff)

        subterms = tuple(
            _FlipSubTerm(eff_coeff=c, sign_indices=s_idx)
            for s_idx, c in sub_map.items()
            if c != 0.0
        )
        if not subterms:
            continue
        const_coeff: complex | None = None
        if len(subterms) == 1 and not subterms[0].sign_indices:
            const_coeff = subterms[0].eff_coeff
        max_re = max(0.0, 680.0 - math.log(max(abs_sum, 1.0)))
        grp = _FlipGroup(
            flip_indices=fkey,
            subterms=subterms,
            const_coeff=const_coeff,
            max_re=max_re,
            max_abs_coeff=abs_sum,
        )
        if len(fkey) == 1:
            flip1.append(grp)
        elif len(fkey) == 2:
            flip2.append(grp)
        else:
            flipk.append(grp)

    flip1_sites = np.array([g.flip_indices[0] for g in flip1], dtype=np.intp)
    if flip1 and all(g.const_coeff is not None for g in flip1):
        flip1_const_coeffs: np.ndarray | None = np.array(
            [g.const_coeff for g in flip1], dtype=np.complex128
        )
    else:
        flip1_const_coeffs = None

    flip2_q0 = np.array([g.flip_indices[0] for g in flip2], dtype=np.intp)
    flip2_q1 = np.array([g.flip_indices[1] for g in flip2], dtype=np.intp)

    return _GroupedObservable(
        diag_const=diag_const,
        diag_1_vec=diag_1_vec if has_diag_1 else None,
        diag_2_q0=diag_2_q0,
        diag_2_q1=diag_2_q1,
        diag_2_coeff=diag_2_coeff,
        diag_general=tuple(diag_general),
        flip1_groups=tuple(flip1),
        flip1_sites=flip1_sites,
        flip1_const_coeffs=flip1_const_coeffs,
        flip2_groups=tuple(flip2),
        flip2_q0=flip2_q0,
        flip2_q1=flip2_q1,
        flipk_groups=tuple(flipk),
    )


def _eval_group_me(grp: _FlipGroup, s_c: np.ndarray) -> np.ndarray:
    """Evaluate combined matrix element for a flip group over spin batch ``s_c``."""
    batch = s_c.shape[0]
    if grp.const_coeff is not None:
        return np.full(batch, grp.const_coeff, dtype=np.complex128)
    me = np.zeros(batch, dtype=np.complex128)
    for st in grp.subterms:
        n_s = len(st.sign_indices)
        if n_s == 0:
            me += st.eff_coeff
        elif n_s == 1:
            me += st.eff_coeff * s_c[:, st.sign_indices[0]]
        elif n_s == 2:
            me += st.eff_coeff * (s_c[:, st.sign_indices[0]] * s_c[:, st.sign_indices[1]])
        else:
            prod = s_c[:, st.sign_indices[0]].copy()
            for q in st.sign_indices[1:]:
                prod *= s_c[:, q]
            me += st.eff_coeff * prod
    return me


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
    """Variational Monte Carlo (VMC) solver with Stochastic Reconfiguration (SR) and MinSR.

    Supports:
    - Any OpenQML native ``Hamiltonian``, ``SparseHamiltonian``, ``PauliString``,
      or ``SparsePauliString`` (including TFIM, Heisenberg, and general Pauli sums).
    - Exact full-Hilbert-space evaluation (``sampler="exact"``) and vectorized
      multi-chain incremental Metropolis-Hastings MCMC (``sampler="metropolis"``).
    - Quantum Geometric Tensor (Fubini-Study metric) Stochastic Reconfiguration
      (``optimizer="sr"``) with automatic dual sample-space MinSR dispatch when
      ``num_parameters > num_samples`` and BLAS ZHERK/Cholesky primal SR when
      ``num_parameters <= num_samples``, plus vanilla gradient descent (``optimizer="sgd"``).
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
        sr_solver: str = "auto",
        max_memory_mb: float | None = None,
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
        if sr_solver not in ("auto", "minsr", "primal"):
            raise ValidationError(
                f"sr_solver must be 'auto', 'minsr', or 'primal'; got {sr_solver!r}."
            )
        self.hamiltonian = hamiltonian
        self.wavefunction = wavefunction
        self.num_qubits = n_ham
        self._compiled_terms = compiled_terms
        self._grouped_obs = _group_compiled_observable(n_ham, compiled_terms)
        self.optimizer = optimizer
        self.sampler = sampler
        self.sr_solver = sr_solver
        from ..compute.kernel import memory_budget

        self.max_memory_mb = memory_budget(max_memory_mb) if max_memory_mb is not None else None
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
        self._all_spins: np.ndarray | None = None
        if self.sampler == "exact":
            self._admit_exact()
            self._all_spins = _all_spin_configurations(self.num_qubits)
        # Prepack compiled Pauli terms into flat CSR buffers for optional native C99 kernel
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

    def _local_energy_unchecked(
        self,
        s_c: np.ndarray,
        *,
        theta: np.ndarray | None = None,
        tanh_theta: np.ndarray | None = None,
    ) -> np.ndarray:
        batch_size = s_c.shape[0]
        a = np.ascontiguousarray(self.wavefunction.visible_bias, dtype=np.complex128)
        b = np.ascontiguousarray(self.wavefunction.hidden_bias, dtype=np.complex128)
        w = np.ascontiguousarray(self.wavefunction.weights, dtype=np.complex128)

        if theta is None:
            theta = np.ascontiguousarray(
                b[None, :] + _real_complex_matmul(s_c, w), dtype=np.complex128
            )
        else:
            theta = np.ascontiguousarray(theta, dtype=np.complex128)

        try:
            from . import _cpu_kernels as _ck

            c_fn = getattr(_ck, "nqs_rbm_local_energy_batch", None)
        except ImportError:
            c_fn = None

        if c_fn is not None and len(self._compiled_terms) > 0:
            l2c = np.ascontiguousarray(_stable_log2cosh(theta), dtype=np.complex128)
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
                return e_loc

        obs = self._grouped_obs
        m_hidden = w.shape[1]

        # 1. Vectorized diagonal contribution (constant + 1-body Z + 2-body ZZ + k-body Z)
        e_diag = np.full(batch_size, obs.diag_const, dtype=np.float64)
        if obs.diag_1_vec is not None:
            e_diag += s_c @ obs.diag_1_vec
        if obs.diag_2_q0.size > 0:
            e_diag += (s_c[:, obs.diag_2_q0] * s_c[:, obs.diag_2_q1]) @ obs.diag_2_coeff
        for term in obs.diag_general:
            prod = np.full(batch_size, term.coeff, dtype=np.float64)
            for q in term.z_indices:
                prod *= s_c[:, q]
            e_diag += prod
        e_loc = e_diag.astype(np.complex128)

        if not obs.flip1_groups and not obs.flip2_groups and not obs.flipk_groups:
            return e_loc

        # Check whether the exact cosh/tanh multiplicative ratio identity is overflow-safe
        th = _stable_tanh(theta) if tanh_theta is None else tanh_theta
        max_abs_th = float(np.max(np.abs(th))) if th.size > 0 else 0.0
        max_abs_2a = float(2.0 * np.max(np.abs(a.real))) if a.size > 0 else 0.0
        base_fast_ok = np.isfinite(max_abs_th) and max_abs_th <= 8.0 and max_abs_2a <= 200.0

        l2c_sum: np.ndarray | None = None

        def _get_l2c_sum() -> np.ndarray:
            nonlocal l2c_sum
            if l2c_sum is None:
                l2c_sum = np.sum(_stable_log2cosh(theta), axis=1)
            return l2c_sum

        # 2. Vectorized 1-spin flip groups
        if obs.flip1_groups:
            sites = obs.flip1_sites
            k1 = sites.size
            two_w = 2.0 * w[sites]  # (K1, M)
            tanh_2w = _stable_tanh(two_w)
            max_abs_t2w = float(np.max(np.abs(tanh_2w))) if tanh_2w.size > 0 else 0.0
            log_cosh_2w = np.sum(_stable_log2cosh(two_w), axis=1) - m_hidden * _LOG2
            max_abs_lc = float(np.max(np.abs(log_cosh_2w.real))) if log_cosh_2w.size > 0 else 0.0
            max_c1 = max(g.max_abs_coeff for g in obs.flip1_groups)

            use_fast_1 = (
                base_fast_ok
                and np.isfinite(max_abs_t2w)
                and max_abs_t2w <= 8.0
                and np.isfinite(max_abs_lc)
                and max_abs_lc <= 200.0
                and max_c1 < 1e100
                and m_hidden * math.log(1.0 + max_abs_th * max_abs_t2w) < 400.0
            )
            if use_fast_1:
                s_x = s_c[:, sites]  # (B, K1)
                vis_exp = np.exp(-2.0 * s_x * a[sites][None, :] + log_cosh_2w[None, :])
                if obs.flip1_const_coeffs is not None:
                    # Pure X-type terms (e.g., TFIM): chunk over K1 for L2 cache locality
                    coeffs = obs.flip1_const_coeffs
                    chunk_k = max(1, min(k1, 4))
                    for k0 in range(0, k1, chunk_k):
                        k_end = min(k0 + chunk_k, k1)
                        tmp = th[None, :, :] * tanh_2w[k0:k_end, None, :]
                        tmp *= (-s_x[:, k0:k_end].T)[:, :, None]
                        tmp += 1.0
                        e_loc += coeffs[k0:k_end] @ (vis_exp[:, k0:k_end].T * np.prod(tmp, axis=2))
                else:
                    buf = np.empty_like(th)
                    for idx_k, grp in enumerate(obs.flip1_groups):
                        np.multiply(th, tanh_2w[idx_k], out=buf)
                        buf *= (-s_x[:, idx_k])[:, None]
                        buf += 1.0
                        ratio = vis_exp[:, idx_k] * np.prod(buf, axis=1)
                        me = _eval_group_me(grp, s_c)
                        e_loc += me * ratio
            else:
                l2c_s = _get_l2c_sum()
                for grp in obs.flip1_groups:
                    q = grp.flip_indices[0]
                    sq2 = -2.0 * s_c[:, q]
                    log_ratio = sq2 * a[q]
                    theta_flip = theta + sq2[:, None] * w[q][None, :]
                    log_ratio += np.sum(_stable_log2cosh(theta_flip), axis=1) - l2c_s
                    re = np.clip(log_ratio.real, -700.0, grp.max_re)
                    ratio = np.exp(re + 1.0j * log_ratio.imag)
                    me = _eval_group_me(grp, s_c)
                    e_loc += me * ratio

        # 3. Vectorized 2-spin flip groups (e.g., Heisenberg XX + YY merged per bond)
        if obs.flip2_groups:
            q0_arr = obs.flip2_q0
            q1_arr = obs.flip2_q1
            w_plus = 2.0 * (w[q0_arr] + w[q1_arr])  # (K2, M)
            w_minus = 2.0 * (w[q0_arr] - w[q1_arr])  # (K2, M)
            tanh_wp = _stable_tanh(w_plus)
            tanh_wm = _stable_tanh(w_minus)
            max_abs_t2 = max(
                float(np.max(np.abs(tanh_wp))) if tanh_wp.size > 0 else 0.0,
                float(np.max(np.abs(tanh_wm))) if tanh_wm.size > 0 else 0.0,
            )
            lc_p = np.sum(_stable_log2cosh(w_plus), axis=1) - m_hidden * _LOG2
            lc_m = np.sum(_stable_log2cosh(w_minus), axis=1) - m_hidden * _LOG2
            max_abs_lc2 = max(
                float(np.max(np.abs(lc_p.real))) if lc_p.size > 0 else 0.0,
                float(np.max(np.abs(lc_m.real))) if lc_m.size > 0 else 0.0,
            )
            max_c2 = max(g.max_abs_coeff for g in obs.flip2_groups)

            use_fast_2 = (
                base_fast_ok
                and (2.0 * max_abs_2a) <= 200.0
                and np.isfinite(max_abs_t2)
                and max_abs_t2 <= 8.0
                and np.isfinite(max_abs_lc2)
                and max_abs_lc2 <= 200.0
                and max_c2 < 1e100
                and m_hidden * math.log(1.0 + max_abs_th * max_abs_t2) < 400.0
            )
            if use_fast_2:
                a_plus = a[q0_arr] + a[q1_arr]
                a_minus = a[q0_arr] - a[q1_arr]
                ratio = np.empty(batch_size, dtype=np.complex128)
                for idx_k, grp in enumerate(obs.flip2_groups):
                    s0 = s_c[:, q0_arr[idx_k]]
                    s1 = s_c[:, q1_arr[idx_k]]
                    same = s0 == s1
                    if np.any(same):
                        s0_s = s0[same]
                        tmp_s = th[same] * tanh_wp[idx_k][None, :]
                        tmp_s *= (-s0_s)[:, None]
                        tmp_s += 1.0
                        ratio[same] = np.exp(-2.0 * s0_s * a_plus[idx_k] + lc_p[idx_k]) * np.prod(
                            tmp_s, axis=1
                        )
                    diff_mask = ~same
                    if np.any(diff_mask):
                        s0_d = s0[diff_mask]
                        tmp_d = th[diff_mask] * tanh_wm[idx_k][None, :]
                        tmp_d *= (-s0_d)[:, None]
                        tmp_d += 1.0
                        ratio[diff_mask] = np.exp(
                            -2.0 * s0_d * a_minus[idx_k] + lc_m[idx_k]
                        ) * np.prod(tmp_d, axis=1)
                    me = _eval_group_me(grp, s_c)
                    e_loc += me * ratio
            else:
                l2c_s = _get_l2c_sum()
                for grp in obs.flip2_groups:
                    q0, q1 = grp.flip_indices
                    sq2_0 = -2.0 * s_c[:, q0]
                    sq2_1 = -2.0 * s_c[:, q1]
                    log_ratio = sq2_0 * a[q0] + sq2_1 * a[q1]
                    theta_flip = (
                        theta + sq2_0[:, None] * w[q0][None, :] + sq2_1[:, None] * w[q1][None, :]
                    )
                    log_ratio += np.sum(_stable_log2cosh(theta_flip), axis=1) - l2c_s
                    re = np.clip(log_ratio.real, -700.0, grp.max_re)
                    ratio = np.exp(re + 1.0j * log_ratio.imag)
                    me = _eval_group_me(grp, s_c)
                    e_loc += me * ratio

        # 4. General k >= 3 spin flip groups
        if obs.flipk_groups:
            l2c_s = _get_l2c_sum()
            for grp in obs.flipk_groups:
                log_ratio = np.zeros(batch_size, dtype=np.complex128)
                theta_flip = theta.copy()
                for q in grp.flip_indices:
                    sq2 = -2.0 * s_c[:, q]
                    log_ratio += sq2 * a[q]
                    theta_flip += sq2[:, None] * w[q][None, :]
                log_ratio += np.sum(_stable_log2cosh(theta_flip), axis=1) - l2c_s
                re = np.clip(log_ratio.real, -700.0, grp.max_re)
                ratio = np.exp(re + 1.0j * log_ratio.imag)
                me = _eval_group_me(grp, s_c)
                e_loc += me * ratio

        return e_loc

    def local_energy(self, spins: np.ndarray | Sequence[float]) -> np.ndarray | np.complex128:
        """Compute local energy ``E_loc(s) = <s|H|psi> / <s|psi>`` using vectorized updates."""
        s2d, is_single = self.wavefunction._validate_spins(spins)
        s_c = np.ascontiguousarray(s2d, dtype=np.float64)
        e_loc = self._local_energy_unchecked(s_c)
        return np.complex128(e_loc[0]) if is_single else e_loc

    def _admit_exact(self, *, derivatives=False, full_metric=False):
        from ..compute.kernel import check_qubit_memory_budget

        n = self.num_qubits
        p = self.wavefunction.num_parameters
        row_bytes = 128 + 32 * n + 128 * self.wavefunction.num_hidden
        if derivatives:
            row_bytes += 96 * p
        budget = check_qubit_memory_budget(
            n, itemsize=row_bytes, max_memory_mb=self.max_memory_mb, label="NQS exact workspace"
        )
        rows = 1 << n
        if full_metric or (derivatives and self.optimizer == "sr"):
            if full_metric or self.sr_solver == "primal":
                metric_dim = p
            elif self.sr_solver == "minsr":
                metric_dim = rows
            else:
                metric_dim = min(p, rows)
            if rows * row_bytes + 96 * metric_dim**2 > budget:
                raise ResourceError("NQS exact quantum geometric tensor exceeds the memory budget.")
        return budget

    def _exact_statevector(self) -> np.ndarray:
        self._admit_exact()
        if self._all_spins is None:
            self._all_spins = _all_spin_configurations(self.num_qubits)
        lp = self.wavefunction._log_psi_unchecked(self._all_spins)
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
        obs = self._grouped_obs
        n = self.num_qubits

        # Vectorized diagonal action
        e_diag = np.full(dim, obs.diag_const, dtype=np.float64)
        if obs.diag_1_vec is not None:
            e_diag += s_all @ obs.diag_1_vec
        if obs.diag_2_q0.size > 0:
            e_diag += (s_all[:, obs.diag_2_q0] * s_all[:, obs.diag_2_q1]) @ obs.diag_2_coeff
        for term in obs.diag_general:
            prod = np.full(dim, term.coeff, dtype=np.float64)
            for q in term.z_indices:
                prod *= s_all[:, q]
            e_diag += prod
        h_psi = e_diag * psi

        # Grouped off-diagonal action (single gather per unique flip mask)
        for grp in (*obs.flip1_groups, *obs.flip2_groups, *obs.flipk_groups):
            flip_mask = 0
            for q in grp.flip_indices:
                flip_mask |= 1 << (n - 1 - q)
            if grp.const_coeff is not None:
                h_psi += grp.const_coeff * psi[indices ^ flip_mask]
            else:
                h_psi += _eval_group_me(grp, s_all) * psi[indices ^ flip_mask]
        return h_psi

    def _exact_qgt_and_force(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        self._admit_exact(derivatives=True, full_metric=True)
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

        o_mat = self.wavefunction._log_derivatives_unchecked(s_act)  # (B_act, P)
        o_mean = _real_complex_matmul(w_act, o_mat)  # (P,)
        delta_o = o_mat - o_mean[None, :]  # (B_act, P)

        # psi(s)^* * (H|psi>(s) - E * psi(s)) avoids dividing by underflowed psi(s)
        w_delta_e = psi_act.conj() * (h_psi_act - e_mean_complex * psi_act)  # (B_act,)
        force = delta_o.conj().T @ w_delta_e  # (P,)

        a_mat = delta_o * np.abs(psi_act)[:, None]
        qgt = _hermitian_gram(a_mat, dual=False, full=True)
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

    # Vectorized multi-chain incremental Metropolis-Hastings sampler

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
        a_re = np.ascontiguousarray(self.wavefunction.visible_bias.real, dtype=np.float64)
        b = np.ascontiguousarray(self.wavefunction.hidden_bias, dtype=np.complex128)
        w = np.ascontiguousarray(self.wavefunction.weights, dtype=np.complex128)

        theta = b[None, :] + _real_complex_matmul(spins, w)
        l2c_re_cur = np.sum(_stable_log2cosh_real(theta), axis=1)
        vis_re_cur = spins @ a_re
        log_psi_re_cur = vis_re_cur + l2c_re_cur

        steps_per_chain = int(np.ceil(n_samp / n_chains))
        collected = np.empty((steps_per_chain, n_chains, self.num_qubits), dtype=np.float64)

        total_proposals = 0
        total_accepted = 0
        chain_idx = np.arange(n_chains)
        n_qubits = self.num_qubits

        for step_idx in range(n_burn + steps_per_chain):
            for _ in range(n_sweep):
                flip_sites = self._rng.integers(0, n_qubits, size=n_chains)
                sq2 = -2.0 * spins[chain_idx, flip_sites]
                theta_prop = theta + sq2[:, None] * w[flip_sites]
                l2c_re_prop = np.sum(_stable_log2cosh_real(theta_prop), axis=1)
                vis_re_prop = vis_re_cur + sq2 * a_re[flip_sites]
                log_psi_re_prop = vis_re_prop + l2c_re_prop

                log_ratio = 2.0 * (log_psi_re_prop - log_psi_re_cur)
                u = self._rng.random(n_chains)
                accept = (log_ratio >= 0.0) | (np.log(np.maximum(u, 1e-300)) < log_ratio)

                if np.any(accept):
                    acc_idx = chain_idx[accept]
                    spins[acc_idx, flip_sites[accept]] *= -1.0
                    theta[accept] = theta_prop[accept]
                    vis_re_cur[accept] = vis_re_prop[accept]
                    log_psi_re_cur[accept] = log_psi_re_prop[accept]
                    total_accepted += int(acc_idx.size)
                total_proposals += n_chains

            if (step_idx + 1) % 64 == 0:
                # Periodically refresh incremental state to eliminate floating-point drift
                theta = b[None, :] + _real_complex_matmul(spins, w)
                vis_re_cur = spins @ a_re
                log_psi_re_cur = vis_re_cur + np.sum(_stable_log2cosh_real(theta), axis=1)

            if step_idx >= n_burn:
                collected[step_idx - n_burn] = spins

        flat_samples = collected.reshape(-1, n_qubits)[:n_samp]
        acceptance_rate = total_accepted / max(1, total_proposals)
        return flat_samples, float(acceptance_rate)

    # Quantum Geometric Tensor (QGT), Energy Force Vector & MinSR

    def _validate_weights(self, n_samp: int, weights: np.ndarray | None) -> np.ndarray:
        if weights is None:
            return np.full(n_samp, 1.0 / n_samp, dtype=np.float64)
        if isinstance(weights, (str, bytes, Mapping)) or _contains_bool(weights):
            raise ValidationError("weights must be a finite non-negative 1D real array.")
        try:
            raw_w = np.asarray(weights)
        except (TypeError, ValueError) as exc:
            raise ValidationError("weights must be a finite non-negative 1D real array.") from exc
        if (
            raw_w.dtype == np.bool_
            or np.issubdtype(raw_w.dtype, np.complexfloating)
            or not np.issubdtype(raw_w.dtype, np.number)
        ):
            raise ValidationError("weights must be a finite non-negative 1D real array.")
        w = raw_w.astype(np.float64, copy=False)
        if w.shape != (n_samp,) or np.any(w < 0.0) or not np.all(np.isfinite(w)):
            raise ValidationError("weights must be a finite non-negative 1D array matching spins.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValidationError("weights must have strictly positive sum.")
        return w / w_sum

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
        w = self._validate_weights(n_samp, weights)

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
        s_act = np.ascontiguousarray(s2d[active], dtype=np.float64)

        theta = self.wavefunction._effective_angles(s_act)
        tanh_theta = _stable_tanh(theta)
        e_loc = self._local_energy_unchecked(s_act, theta=theta, tanh_theta=tanh_theta)
        o_mat = self.wavefunction._log_derivatives_from_tanh(s_act, tanh_theta)

        e_mean_complex = np.sum(w_act * e_loc)
        energy = float(e_mean_complex.real)
        diff = np.abs(e_loc - energy)
        with np.errstate(over="ignore"):
            variance = float(np.sum(w_act * (diff * diff)).real)
        if not np.isfinite(variance):
            variance = float(np.finfo(np.float64).max)

        o_mean = _real_complex_matmul(w_act, o_mat)  # (P,)
        delta_o = o_mat - o_mean[None, :]  # (B_act, P)
        delta_e = e_loc - e_mean_complex  # (B_act,)

        force = delta_o.conj().T @ (w_act * delta_e)  # (P,)
        a_mat = delta_o * np.sqrt(w_act)[:, None]
        qgt = _hermitian_gram(a_mat, dual=False, full=True)

        return qgt, force, energy, max(0.0, variance)

    def _compute_sr_or_sgd_update(
        self,
        delta_o: np.ndarray,
        sqrt_w: np.ndarray | float,
        b_vec: np.ndarray,
        diag_shift: float,
        *,
        sr_solver: str | None = None,
    ) -> tuple[np.ndarray, float]:
        """Compute SR (primal or dual MinSR) or SGD parameter update from centered O and residual.

        Given ``A = sqrt(w) * delta_O`` (shape ``(N_s, P)``) and ``b = sqrt(w) * delta_E``
        (shape ``(N_s,)``):
        - Force vector: ``F = A^H b``.
        - Primal SR (``P <= N_s``): solves ``(A^H A + lambda I_P) u = F`` via ZHERK + Cholesky.
        - Dual MinSR (``P > N_s``): solves ``(A A^H + lambda I_{N_s}) y = b`` via ZHERK + Cholesky
          and recovers ``u = A^H y``, which is algebraically identical to exact primal SR.
        """
        if isinstance(sqrt_w, float):
            a_mat = np.ascontiguousarray(delta_o * sqrt_w, dtype=np.complex128)
        else:
            a_mat = np.ascontiguousarray(delta_o * sqrt_w[:, None], dtype=np.complex128)
        b_c = np.ascontiguousarray(b_vec, dtype=np.complex128)

        if not np.all(np.isfinite(a_mat)) or not np.all(np.isfinite(b_c)):
            raise ValidationError(
                "Non-finite values encountered in VMC force or Quantum Geometric Tensor."
            )

        force = a_mat.conj().T @ b_c
        if not np.all(np.isfinite(force)):
            raise ValidationError(
                "Non-finite values encountered in VMC force or Quantum Geometric Tensor."
            )
        grad_norm = _safe_norm(force)

        f_scale = float(np.max(np.abs(force))) if force.size else 0.0
        if not np.isfinite(f_scale):
            raise ValidationError("Non-finite force scale encountered in VMC update.")
        if f_scale == 0.0:
            return np.zeros_like(force), grad_norm

        if self.optimizer == "sgd":
            u = force / f_scale
            scale = f_scale
        else:
            mode = self.sr_solver if sr_solver is None else sr_solver
            if mode not in ("auto", "minsr", "primal"):
                raise ValidationError(
                    f"sr_solver must be 'auto', 'minsr', or 'primal'; got {mode!r}."
                )
            n_s, p = a_mat.shape
            use_minsr = (mode == "minsr") or (mode == "auto" and p > n_s)

            if use_minsr:
                b_scale = float(np.max(np.abs(b_c))) if b_c.size else 0.0
                if not np.isfinite(b_scale):
                    raise ValidationError("Non-finite force scale encountered in VMC update.")
                if b_scale == 0.0:
                    return np.zeros_like(force), grad_norm
                b_scaled = b_c / b_scale
                t_lower = _hermitian_gram(a_mat, dual=True, full=False)
                y = _solve_hermitian_shifted(t_lower, b_scaled, diag_shift, is_full=False)
                u = a_mat.conj().T @ y
                scale = b_scale
            else:
                s_lower = _hermitian_gram(a_mat, dual=False, full=False)
                f_scaled = force / f_scale
                u = _solve_hermitian_shifted(s_lower, f_scaled, diag_shift, is_full=False)
                scale = f_scale

        if not np.all(np.isfinite(u)):
            raise ValidationError("Non-finite VMC parameter update encountered.")
        u_norm = _safe_norm(u)
        if not np.isfinite(u_norm):
            raise ValidationError("Non-finite VMC parameter update norm encountered.")
        if self.max_step_norm is not None and u_norm > 0.0:
            if scale > self.max_step_norm / u_norm:
                return u * (self.max_step_norm / u_norm), grad_norm
        step_vec = u * scale
        if not np.all(np.isfinite(step_vec)):
            raise ValidationError("Non-finite VMC parameter update encountered.")
        return step_vec, grad_norm

    def compute_sr_update(
        self,
        spins: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        diag_shift: float | None = None,
        sr_solver: str | None = None,
    ) -> tuple[np.ndarray, float, float, float]:
        """Compute the SR/MinSR parameter update ``delta`` without materializing ``S`` when ``P >
        N_s``.

        Returns ``(delta, energy, variance, grad_norm)``.
        """
        s2d, _ = self.wavefunction._validate_spins(spins)
        n_samp = s2d.shape[0]
        w = self._validate_weights(n_samp, weights)
        shift = (
            self.diag_shift
            if diag_shift is None
            else _require_float(diag_shift, "diag_shift", minimum=0.0)
        )

        active = w > 0.0
        w_act = w[active]
        s_act = np.ascontiguousarray(s2d[active], dtype=np.float64)

        theta = self.wavefunction._effective_angles(s_act)
        tanh_theta = _stable_tanh(theta)
        e_loc = self._local_energy_unchecked(s_act, theta=theta, tanh_theta=tanh_theta)
        o_mat = self.wavefunction._log_derivatives_from_tanh(s_act, tanh_theta)

        e_mean_complex = np.sum(w_act * e_loc)
        energy = float(e_mean_complex.real)
        diff = np.abs(e_loc - energy)
        with np.errstate(over="ignore"):
            variance = float(np.sum(w_act * (diff * diff)).real)
        if not np.isfinite(variance):
            variance = float(np.finfo(np.float64).max)

        o_mean = _real_complex_matmul(w_act, o_mat)
        delta_o = o_mat - o_mean[None, :]
        sqrt_w = np.sqrt(w_act)
        b_vec = sqrt_w * (e_loc - e_mean_complex)

        delta, grad_norm = self._compute_sr_or_sgd_update(
            delta_o, sqrt_w, b_vec, shift, sr_solver=sr_solver
        )
        return delta, energy, max(0.0, variance), grad_norm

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
            u = _solve_hermitian_shifted(qgt, f_scaled, diag_shift, is_full=True)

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
            self._admit_exact(derivatives=True)
            psi = self._exact_statevector()
            h_psi = self._apply_hamiltonian_to_state(psi)
            e_mean_complex = np.vdot(psi, h_psi)
            energy = float(e_mean_complex.real)
            h2_mean = float(np.vdot(h_psi, h_psi).real)
            variance = max(0.0, h2_mean - energy * energy)

            active = (psi.real != 0.0) | (psi.imag != 0.0)
            psi_act = psi[active]
            h_psi_act = h_psi[active]
            abs_psi = np.abs(psi_act)
            w_act = (psi_act.real * psi_act.real) + (psi_act.imag * psi_act.imag)
            s_act = self._all_spins[active]

            o_mat = self.wavefunction._log_derivatives_unchecked(s_act)
            o_mean = _real_complex_matmul(w_act, o_mat)
            delta_o = o_mat - o_mean[None, :]
            # Unit-modulus phase factor avoids dividing by underflowed |psi_act|
            phase_conj = psi_act.conj() / abs_psi
            b_vec = phase_conj * (h_psi_act - e_mean_complex * psi_act)

            delta, grad_norm = self._compute_sr_or_sgd_update(delta_o, abs_psi, b_vec, shift)
            energy_error = 0.0
            acceptance_rate = None
        else:
            samples, acceptance_rate = self.sample_metropolis()
            s_c = np.ascontiguousarray(samples, dtype=np.float64)
            n_samp = s_c.shape[0]
            sqrt_inv_n = 1.0 / math.sqrt(n_samp)

            theta = self.wavefunction._effective_angles(s_c)
            tanh_theta = _stable_tanh(theta)
            e_loc = self._local_energy_unchecked(s_c, theta=theta, tanh_theta=tanh_theta)
            o_mat = self.wavefunction._log_derivatives_from_tanh(s_c, tanh_theta)

            e_mean_complex = np.mean(e_loc)
            energy = float(e_mean_complex.real)
            diff = np.abs(e_loc - energy)
            with np.errstate(over="ignore"):
                variance = float(np.mean(diff * diff).real)
            if not np.isfinite(variance):
                variance = float(np.finfo(np.float64).max)
            variance = max(0.0, variance)

            o_mean = np.mean(o_mat, axis=0)
            delta_o = o_mat - o_mean[None, :]
            b_vec = (e_loc - e_mean_complex) * sqrt_inv_n

            delta, grad_norm = self._compute_sr_or_sgd_update(delta_o, sqrt_inv_n, b_vec, shift)
            energy_error = float(np.sqrt(variance / n_samp))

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
            If True and the dense workspace fits the memory budget, also computes exact
            ground energy, relative error and ground-state fidelity.
            Metropolis sampling does not enumerate the Hilbert space by default.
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
            e_loc = self._local_energy_unchecked(np.ascontiguousarray(samples, dtype=np.float64))
            final_energy = float(np.mean(e_loc).real)
            diff = np.abs(e_loc - final_energy)
            with np.errstate(over="ignore"):
                final_var = float(np.mean(diff * diff).real)
            if not np.isfinite(final_var):
                final_var = float(np.finfo(np.float64).max)
            final_var = max(0.0, final_var)
            final_err = float(np.sqrt(final_var / samples.shape[0]))
            exact_e = None
            if exact_reference or self._all_spins is not None:
                try:
                    exact_e = self.exact_energy()[0]
                except ResourceError:
                    pass

        mean_acc = float(np.mean(acc_rates)) if acc_rates else None

        exact_e0: float | None = None
        rel_err: float | None = None
        fidelity: float | None = None
        if exact_reference:
            try:
                from ..compute.kernel import check_qubit_memory_budget

                # Account for dense eigensolver buffers in addition to the matrix.
                budget = check_qubit_memory_budget(
                    self.num_qubits,
                    exponent_scale=2,
                    itemsize=128,
                    max_memory_mb=self.max_memory_mb,
                    label="NQS exact ground state",
                )
                dim = 1 << self.num_qubits
                if 128 * dim**2 + 16 * dim * (self.num_qubits + 2) > budget:
                    raise ResourceError(
                        "NQS exact ground-state workspace exceeds the memory budget."
                    )
                # Compute amplitudes before the dense eigensolver workspace is live.
                psi_rbm = self._exact_statevector()
                h_mat = hamiltonian_to_matrix(self.hamiltonian, max_memory_mb=budget / 2**20)
            except ResourceError:
                h_mat = None
        else:
            h_mat = None
        if h_mat is not None:
            evals, evecs = np.linalg.eigh(h_mat)
            exact_e0 = float(evals[0].real)
            ref_e = exact_e if exact_e is not None else final_energy
            denom = max(abs(exact_e0), 1e-12)
            rel_err = float(abs(ref_e - exact_e0) / denom)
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
