"""Quantum Singular Value Transformation (QSVT), Quantum Signal Processing (QSP),
and exact 1-ancilla Block-Encoding over pure NumPy and OpenQML IR.

Implements:
- ``BlockEncoding``: Exact 1-ancilla unitary block-encoding
  ``U_A = [[A/alpha, sqrt(I - (A/alpha)(A/alpha)^dag)],
           [sqrt(I - (A/alpha)^dag(A/alpha)), -(A/alpha)^dag]]``
  for arbitrary matrices with ``||A||_2 <= alpha``.
- ``QSPPhaseFinder`` / ``QSPPhaseResult``: Symmetric QSP phase-factor solver
  (damped Gauss-Newton / Levenberg-Marquardt and pure-NumPy L-BFGS) with exact
  vectorized Cayley-Klein analytical Jacobian over Chebyshev collocation nodes,
  plus Chebyshev target builders (monomials, smooth sign/threshold filters, and
  Jacobi-Anger Hamiltonian evolution ``cos(tau * x)`` / ``sin(tau * x)``).
- ``QSVTTransform`` / ``QSVTReport``: Interleaved projector-controlled phase
  reflections ``Pi_phi`` and ``U_A / U_A^dag`` applying target polynomials
  ``P^(SV)(A/alpha)`` to singular values of Hermitian and non-Hermitian
  matrices, with exact OpenQML ``Circuit`` export.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.polynomial import chebyshev as cheb

from ..errors import ValidationError
from .core import Circuit

__all__ = [
    "BlockEncoding",
    "QSPPhaseResult",
    "QSPPhaseFinder",
    "QSVTReport",
    "QSVTTransform",
]


def _as_real_scalar(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValidationError(f"{name} must be a real number; got {type(value).__name__}.")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValidationError(f"{name} must be a real number; got complex.")
    out = float(value)
    if not np.isfinite(out):
        raise ValidationError(f"{name} must be finite; got {value!r}.")
    return out


def _as_positive_int(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {type(value).__name__}.")
    out = int(value)
    if out < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {out}.")
    return out


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(item) for item in obj)
    return False


def _as_1d_real_array(values: object, name: str) -> np.ndarray:
    if isinstance(values, (str, bytes, Mapping)) or _contains_bool(values):
        raise ValidationError(f"{name} must be a 1D sequence of real numbers (not bool/str).")
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a 1D sequence of real numbers.") from exc
    if (
        raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValidationError(f"{name} must contain finite real numbers; got dtype {raw.dtype}.")
    arr = raw.astype(np.float64, copy=True)
    if arr.ndim != 1 or arr.size == 0:
        raise ValidationError(f"{name} must be a non-empty 1D array; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must contain only finite real values.")
    return arr


def _as_real_array_or_scalar(values: object, name: str) -> np.ndarray:
    if isinstance(values, (str, bytes, Mapping)) or _contains_bool(values):
        raise ValidationError(f"{name} must be a finite real number or array (not bool/str).")
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a finite real number or array.") from exc
    if (
        raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValidationError(f"{name} must contain finite real values; got dtype {raw.dtype}.")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValidationError(f"{name} must contain only finite real values.")
    return arr


def _chebval_lobatto(coeffs: np.ndarray, n_grid: int) -> np.ndarray:
    """Evaluate a Chebyshev series on the ``n_grid + 1`` Chebyshev-Lobatto nodes via FFT."""
    d = coeffs.size - 1
    if d <= 0:
        return np.full(n_grid + 1, float(coeffs[0]), dtype=np.float64)
    if d <= 2:
        nodes = np.cos(np.pi * np.arange(n_grid + 1, dtype=np.float64) / n_grid)
        return cheb.chebval(nodes, coeffs)
    u = np.zeros(n_grid + 1, dtype=np.float64)
    u[0] = coeffs[0]
    end = min(d, n_grid)
    u[1 : end + 1] = 0.5 * coeffs[1 : end + 1]
    if d >= n_grid:
        u[n_grid] = coeffs[n_grid]
    return (2.0 * n_grid) * np.fft.irfft(u, n=2 * n_grid)[: n_grid + 1]


def _cheb_project_lobatto(vals: np.ndarray, degree: int, parity: int) -> np.ndarray:
    """Project values sampled on Chebyshev-Lobatto nodes onto Chebyshev basis via Type-I DCT."""
    n_proj = vals.size - 1
    ext = np.concatenate([vals, vals[-2:0:-1]])
    raw = np.real(np.fft.rfft(ext)) / n_proj
    raw[0] *= 0.5
    raw[-1] *= 0.5
    coeffs = np.zeros(degree + 1, dtype=np.float64)
    coeffs[: degree + 1] = raw[: degree + 1]
    coeffs[1 - parity :: 2] = 0.0
    return coeffs


def _enforce_chebyshev_bound(coeffs: np.ndarray, max_abs: float) -> np.ndarray:
    """Rescale Chebyshev coefficients if Gibbs ringing exceeds ``max_abs`` on ``[-1, 1]``."""
    n_check = max(2048, 16 * coeffs.size)
    peak = float(np.max(np.abs(_chebval_lobatto(coeffs, n_check))))
    if peak > max_abs and peak > 0.0:
        coeffs = coeffs * (max_abs / peak)
    return coeffs


def _expand_symmetric_phases(reduced: np.ndarray, degree: int) -> np.ndarray:
    """Expand reduced symmetric phase vector to full length ``degree + 1``."""
    if degree == 0:
        return np.array([float(reduced[0])], dtype=np.float64)
    if degree % 2 == 0:
        return np.concatenate([reduced, reduced[-2::-1]]).astype(np.float64, copy=False)
    return np.concatenate([reduced, reduced[::-1]]).astype(np.float64, copy=False)


def _qsp_to_qsvt_phases(phases: np.ndarray) -> np.ndarray:
    """Convert W_X-convention QSP phases to R(x)-convention QSVT reflection phases.

    Uses the exact identity ``W(x) = i * exp(-i * pi/4 * Z) * R(x) * exp(-i * pi/4 * Z)``,
    so ``U_QSP(Phi) = i^d * U_QSVT(Phi_tilde)`` where:
    - ``Phi_tilde[0] = Phi[0] - pi/4``
    - ``Phi_tilde[k] = Phi[k] - pi/2`` for ``0 < k < d``
    - ``Phi_tilde[d] = Phi[d] - pi/4``
    (and ``Phi_tilde[0] = Phi[0]`` for ``d == 0``).
    """
    d = phases.size - 1
    tilde = phases.astype(np.float64, copy=True)
    if d == 0:
        return tilde
    tilde[0] -= np.pi / 4.0
    tilde[-1] -= np.pi / 4.0
    if d > 1:
        tilde[1:-1] -= np.pi / 2.0
    return tilde


def _eval_qsp_ab(phases: np.ndarray, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Cayley-Klein SU(2) entries ``(a(x), b(x))`` of ``U_Phi(x)`` on 1D ``flat``."""
    n = flat.size
    ep = np.exp(1j * phases)
    ep_c = np.conj(ep)
    a = np.full(n, ep[0], dtype=np.complex128)
    b = np.zeros(n, dtype=np.complex128)
    if phases.size == 1 or n == 0:
        return a, b
    is_ = 1j * np.sqrt(np.maximum(0.0, (1.0 - flat) * (1.0 + flat)))
    for k in range(1, phases.size):
        a_next = (a * flat + b * is_) * ep[k]
        b = (a * is_ + b * flat) * ep_c[k]
        a = a_next
    return a, b


def _eval_symmetric_qsp_poly_half(
    reduced: np.ndarray, flat: np.ndarray, is_: np.ndarray, degree: int
) -> np.ndarray:
    """Evaluate complex ``P_Phi(x)`` for symmetric phases in ``degree // 2`` Cayley-Klein steps."""
    n = flat.size
    if degree == 0:
        return np.full(n, np.exp(1j * reduced[0]), dtype=np.complex128)
    r = degree // 2
    ep = np.exp(1j * reduced)
    ep_c = np.conj(ep)
    a = np.full(n, ep[0], dtype=np.complex128)
    b = np.zeros(n, dtype=np.complex128)
    for k in range(1, r + 1):
        a_next = (a * flat + b * is_) * ep[k]
        b = (a * is_ + b * flat) * ep_c[k]
        a = a_next
    if degree % 2 == 0:
        return a * a * ep_c[r] + b * b * ep[r]
    return flat * (a * a + b * b) + (2.0 * is_) * (a * b)


def _eval_qsp_poly(phases: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate the complex QSP polynomial ``P_Phi(x) = (U_Phi(x))_{00}``."""
    x_arr = np.asarray(x, dtype=np.float64)
    flat = x_arr.ravel()
    if flat.size > 0:
        if not np.all(np.isfinite(flat)):
            raise ValidationError("x must contain only finite values in [-1, 1].")
        if np.any(np.abs(flat) > 1.0 + 1e-12):
            raise ValidationError("QSP polynomial evaluation requires x in [-1, 1].")
    flat = np.clip(flat, -1.0, 1.0)
    if flat.size == 0:
        return np.empty(x_arr.shape, dtype=np.complex128)

    d = phases.size - 1
    if d == 0:
        return np.full(x_arr.shape, np.exp(1j * phases[0]), dtype=np.complex128)

    if d >= 3 and np.array_equal(phases, phases[::-1]):
        is_ = 1j * np.sqrt(np.maximum(0.0, (1.0 - flat) * (1.0 + flat)))
        m = (d // 2) + 1
        out = _eval_symmetric_qsp_poly_half(phases[:m], flat, is_, d)
        return out.reshape(x_arr.shape)

    a, _ = _eval_qsp_ab(phases, flat)
    return a.reshape(x_arr.shape)


def _eval_symmetric_qsp_and_jacobian(
    reduced: np.ndarray,
    x: np.ndarray,
    degree: int,
    *,
    _is: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``Re(P_Phi(x))`` and its exact Jacobian w.r.t. reduced symmetric phases."""
    phases = _expand_symmetric_phases(reduced, degree)
    n = x.size
    d = degree
    is_ = 1j * np.sqrt(np.maximum(0.0, (1.0 - x) * (1.0 + x))) if _is is None else _is

    ep = np.exp(1j * phases)
    ep_c = np.conj(ep)

    # Single Cayley-Klein forward sweep storing prefix entries (a_k, b_k)
    A = np.empty((d + 1, n), dtype=np.complex128)
    B = np.empty((d + 1, n), dtype=np.complex128)
    a = np.full(n, ep[0], dtype=np.complex128)
    b = np.zeros(n, dtype=np.complex128)
    A[0] = a
    B[0] = b
    for k in range(1, d + 1):
        a_next = (a * x + b * is_) * ep[k]
        b = (a * is_ + b * x) * ep_c[k]
        a = a_next
        A[k] = a
        B[k] = b

    # By symmetric QSP transpose identity: R[k]_{0,0} = a_{d-k} e^{-i phi_k},
    # R[k]_{1,0} = b_{d-k} e^{i phi_k}, and dP/dphi_k == dP/dphi_{d-k}.
    m = reduced.size
    dP_over_i = A[:m] * A[::-1][:m] * ep_c[:m, None] - B[:m] * B[::-1][:m] * ep[:m, None]
    J = (-2.0 * np.imag(dP_over_i)).T  # (n, m)
    if d % 2 == 0:
        J[:, m - 1] *= 0.5

    return np.real(A[d]), J


def _to_python_matrix(matrix: np.ndarray) -> tuple[tuple[complex, ...], ...]:
    """Convert a 2D complex ndarray to immutable nested Python complex tuples for OpenQML IR."""
    return tuple(tuple(complex(v) for v in row) for row in matrix)


def _build_exact_block_unitary_from_svd(
    A_norm: np.ndarray,
    W: np.ndarray,
    s_clipped: np.ndarray,
    Vh: np.ndarray,
) -> np.ndarray:
    """Construct exact 1-ancilla block-encoding unitary U_A from precomputed SVD factors."""
    m, n = A_norm.shape
    sq = np.sqrt(np.maximum(0.0, (1.0 - s_clipped) * (1.0 + s_clipped)))

    k = min(m, n)
    dm = np.ones(m, dtype=np.float64)
    dn = np.ones(n, dtype=np.float64)
    dm[:k] = sq
    dn[:k] = sq

    top_right = (W * dm) @ W.conj().T
    bottom_left = (Vh.conj().T * dn) @ Vh

    U_A = np.empty((m + n, m + n), dtype=np.complex128)
    U_A[:m, :n] = A_norm
    U_A[:m, n:] = top_right
    U_A[m:, :n] = bottom_left
    U_A[m:, n:] = -A_norm.conj().T
    return U_A


def _build_exact_block_unitary(A_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact 1-ancilla block-encoding unitary U_A from normalized A_norm (||A_norm||_2
    <= 1).

    Returns ``(U_A, singular_values)``.
    """
    W, s, Vh = np.linalg.svd(A_norm, full_matrices=True)
    s_clipped = np.clip(s, 0.0, 1.0)
    U_A = _build_exact_block_unitary_from_svd(A_norm, W, s_clipped, Vh)
    return U_A, s_clipped


@dataclass(frozen=True)
class BlockEncoding:
    """Exact 1-ancilla unitary block encoding of a matrix ``A / alpha``.

    The encoded unitary has the block structure::

        U_A = [[A / alpha,                     sqrt(I - (A/alpha)(A/alpha)^dag)],
               [sqrt(I - (A/alpha)^dag(A/alpha)), -(A / alpha)^dag             ]]

    satisfying ``U_A^dag U_A = I`` to machine precision.
    """

    matrix: np.ndarray
    alpha: float
    unitary: np.ndarray
    unitarity_error: float
    spectral_norm: float
    ancilla_qubits: int = 1

    @property
    def system_shape(self) -> tuple[int, int]:
        return (int(self.matrix.shape[0]), int(self.matrix.shape[1]))

    @property
    def normalized_matrix(self) -> np.ndarray:
        return self.matrix / self.alpha

    @property
    def top_left_block(self) -> np.ndarray:
        m, n = self.system_shape
        return self.unitary[:m, :n].copy()

    @classmethod
    def from_matrix(
        cls,
        A: np.ndarray | Sequence[Sequence[complex]],
        alpha: float | None = None,
        *,
        tol: float = 1e-11,
    ) -> BlockEncoding:
        """Construct an exact 1-ancilla unitary block encoding for matrix ``A``.

        Args:
            A: 2D complex or real matrix of shape ``(m, n)``.
            alpha: Subnormalization factor satisfying ``||A||_2 <= alpha``.
                If ``None``, uses ``1.0`` when ``||A||_2 <= 1.0`` and ``||A||_2`` otherwise.
            tol: Maximum allowed Frobenius unitarity error ``||U_A^dag U_A - I||_F``.

        Raises:
            ValidationError: If ``A`` is invalid, ``alpha < ||A||_2``, or unitarity fails.
        """
        tol_val = _as_real_scalar(tol, "tol")
        if tol_val <= 0.0:
            raise ValidationError(f"tol must be positive; got {tol_val}.")

        if isinstance(A, (str, bytes, Mapping)) or _contains_bool(A):
            raise ValidationError("A must be a 2D numeric matrix (not bool/str).")
        try:
            raw_A = np.asarray(A)
        except (TypeError, ValueError) as exc:
            raise ValidationError("A must be a 2D numeric matrix.") from exc
        if raw_A.dtype == np.bool_ or not np.issubdtype(raw_A.dtype, np.number):
            raise ValidationError(f"A must be a 2D numeric matrix; got dtype {raw_A.dtype}.")
        A_arr = raw_A.astype(np.complex128, copy=True)

        if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[1] == 0:
            raise ValidationError(f"A must be a non-empty 2D matrix; got shape {A_arr.shape}.")
        if not np.all(np.isfinite(A_arr)):
            raise ValidationError("A must contain only finite entries.")

        try:
            W, s, Vh = np.linalg.svd(A_arr, full_matrices=True)
        except np.linalg.LinAlgError as exc:
            raise ValidationError("SVD failed while computing spectral norm of A.") from exc
        spectral_norm = float(s[0]) if s.size > 0 else 0.0

        if alpha is None:
            alpha_val = 1.0 if spectral_norm <= 1.0 else spectral_norm
        else:
            alpha_val = _as_real_scalar(alpha, "alpha")
            if alpha_val <= 0.0:
                raise ValidationError(f"alpha must be strictly positive; got {alpha_val}.")
            if spectral_norm > alpha_val * (1.0 + 1e-12):
                raise ValidationError(
                    f"Matrix spectral norm ||A||_2={spectral_norm:.6g} exceeds alpha="
                    f"{alpha_val:.6g}."
                )

        A_norm = A_arr / alpha_val
        s_norm = np.clip(s / alpha_val, 0.0, 1.0)
        U_A = _build_exact_block_unitary_from_svd(A_norm, W, s_norm, Vh)
        dim = U_A.shape[0]
        unitarity_error = float(np.linalg.norm(U_A.conj().T @ U_A - np.eye(dim), ord="fro"))
        if unitarity_error > tol_val:
            raise ValidationError(
                f"Block-encoding unitarity check failed: ||U^dag U - I||_F="
                f"{unitarity_error:.3e} > {tol_val:.3e}."
            )

        obj = cls(
            matrix=A_arr.copy(),
            alpha=alpha_val,
            unitary=U_A,
            unitarity_error=unitarity_error,
            spectral_norm=spectral_norm,
            ancilla_qubits=1,
        )
        object.__setattr__(obj, "_svd_cache", (W, s_norm, Vh))
        return obj

    def verify_unitarity(self, tol: float = 1e-11) -> float:
        """Recompute and verify ``||U_A^dag U_A - I||_F <= tol``."""
        tol_val = _as_real_scalar(tol, "tol")
        if tol_val <= 0.0:
            raise ValidationError(f"tol must be positive; got {tol_val}.")
        dim = self.unitary.shape[0]
        err = float(np.linalg.norm(self.unitary.conj().T @ self.unitary - np.eye(dim), ord="fro"))
        if err > tol_val:
            raise ValidationError(
                f"Block-encoding unitarity error {err:.3e} exceeds tolerance {tol_val:.3e}."
            )
        return err

    def to_padded_unitary(
        self, *, max_qubits: int | None = None, max_memory_mb: float | None = None
    ) -> tuple[np.ndarray, int]:
        """Return ``(U_pad, n_sys_qubits)`` padded to power-of-2 system dimension."""
        from ..compute.kernel import check_qubit_memory_budget

        max_q = (
            None if max_qubits is None else _as_positive_int(max_qubits, "max_qubits", minimum=2)
        )
        m, n = self.system_shape
        max_dim = max(m, n)
        n_sys = 1 if max_dim <= 2 else int(np.ceil(np.log2(max_dim)))
        check_qubit_memory_budget(
            n_sys + 1,
            exponent_scale=2,
            itemsize=16,
            copies=2,
            max_memory_mb=max_memory_mb,
            max_qubits=max_q,
            label="Block-encoding unitary",
        )
        target_dim = 1 << n_sys
        if m == target_dim and n == target_dim:
            return self.unitary.copy(), n_sys

        padded = np.zeros((target_dim, target_dim), dtype=np.complex128)
        padded[:m, :n] = self.normalized_matrix
        U_pad, _ = _build_exact_block_unitary(padded)
        return U_pad, n_sys

    def to_circuit(
        self, *, max_qubits: int | None = None, max_memory_mb: float | None = None
    ) -> Circuit:
        """Export the block encoding as an OpenQML ``Circuit`` with a custom unitary gate."""
        U_pad, n_sys = self.to_padded_unitary(max_qubits=max_qubits, max_memory_mb=max_memory_mb)
        total_qubits = 1 + n_sys
        return Circuit(total_qubits).unitary(_to_python_matrix(U_pad), *range(total_qubits))


@dataclass(frozen=True)
class QSPPhaseResult:
    """Result of symmetric QSP phase-factor synthesis."""

    phases: np.ndarray
    qsvt_phases: np.ndarray
    chebyshev_coeffs: np.ndarray
    degree: int
    parity: int
    max_error: float
    l2_error: float
    iterations: int
    converged: bool
    method: str

    def evaluate(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate the complex QSP polynomial ``P_Phi(x)`` at points ``x`` in ``[-1, 1]``."""
        x_arr = _as_real_array_or_scalar(x, "x")
        return _eval_qsp_poly(self.phases, x_arr)

    def evaluate_real(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate ``Re(P_Phi(x))`` at points ``x`` in ``[-1, 1]``."""
        return np.real(self.evaluate(x))

    def target_value(self, x: np.ndarray | float) -> np.ndarray:
        """Evaluate the target Chebyshev polynomial ``P(x)`` at points ``x``."""
        x_arr = _as_real_array_or_scalar(x, "x")
        return cheb.chebval(x_arr, self.chebyshev_coeffs)


class QSPPhaseFinder:
    """Symmetric Quantum Signal Processing (QSP) phase-factor solver.

    Solves for symmetric phase angles ``Phi = (phi_0, ..., phi_d)`` with
    ``phi_k = phi_{d-k}`` such that ``Re(P_Phi(x))`` approximates a definite-parity
    Chebyshev target polynomial ``P(x)`` bounded by ``|P(x)| <= 1 - delta`` on
    ``[-1, 1]``. Supports damped Gauss-Newton / Levenberg-Marquardt and pure-NumPy
    L-BFGS optimization with analytical Cayley-Klein Jacobians.
    """

    def __init__(
        self,
        *,
        tol: float = 1e-10,
        max_iter: int = 200,
        method: str = "gauss_newton",
        max_target_norm: float = 1.0 - 1e-6,
        lbfgs_memory: int = 12,
        validation_points: int = 512,
    ) -> None:
        self.tol = _as_real_scalar(tol, "tol")
        if self.tol <= 0.0:
            raise ValidationError(f"tol must be positive; got {self.tol}.")
        self.max_iter = _as_positive_int(max_iter, "max_iter", minimum=1)
        if method not in ("gauss_newton", "lbfgs"):
            raise ValidationError(f"method must be 'gauss_newton' or 'lbfgs'; got {method!r}.")
        self.method = method
        self.max_target_norm = _as_real_scalar(max_target_norm, "max_target_norm")
        if not (0.0 < self.max_target_norm <= 1.0):
            raise ValidationError(f"max_target_norm must be in (0, 1]; got {self.max_target_norm}.")
        self.lbfgs_memory = _as_positive_int(lbfgs_memory, "lbfgs_memory", minimum=1)
        self.validation_points = _as_positive_int(
            validation_points, "validation_points", minimum=16
        )

    def find_phases(
        self,
        chebyshev_coeffs: Sequence[float] | np.ndarray,
        *,
        parity: int | None = None,
        tol: float | None = None,
        max_iter: int | None = None,
        method: str | None = None,
    ) -> QSPPhaseResult:
        """Find symmetric QSP phases approximating the Chebyshev polynomial ``chebyshev_coeffs``.

        Args:
            chebyshev_coeffs: Chebyshev basis coefficients ``[c_0, c_1, ..., c_d]``
                defining ``P(x) = sum_k c_k T_k(x)``. Must have definite parity.
            parity: Optional explicit parity (``0`` for even, ``1`` for odd).
            tol: Optional override for convergence tolerance.
            max_iter: Optional override for maximum optimizer iterations.
            method: Optional override (``"gauss_newton"`` or ``"lbfgs"``).

        Returns:
            ``QSPPhaseResult`` containing symmetric QSP phases, QSVT phases,
            and dense-grid approximation error diagnostics.

        Raises:
            ValidationError: If coefficients violate definite parity, exceed
                the boundedness constraint ``|P(x)| <= max_target_norm``, or are invalid.
        """
        coeffs = _as_1d_real_array(chebyshev_coeffs, "chebyshev_coeffs")
        tol_val = self.tol if tol is None else _as_real_scalar(tol, "tol")
        if tol_val <= 0.0:
            raise ValidationError(f"tol must be positive; got {tol_val}.")
        max_it = self.max_iter if max_iter is None else _as_positive_int(max_iter, "max_iter", 1)
        opt_method = self.method if method is None else method
        if opt_method not in ("gauss_newton", "lbfgs"):
            raise ValidationError(f"method must be 'gauss_newton' or 'lbfgs'; got {opt_method!r}.")

        parity_tol = 1e-12
        even_energy = float(np.max(np.abs(coeffs[0::2]))) if coeffs.size > 0 else 0.0
        odd_energy = float(np.max(np.abs(coeffs[1::2]))) if coeffs.size > 1 else 0.0

        if parity is not None:
            if isinstance(parity, bool) or parity not in (0, 1):
                raise ValidationError(f"parity must be 0 (even) or 1 (odd); got {parity!r}.")
            inferred_parity = int(parity)
            if inferred_parity == 0 and odd_energy > parity_tol:
                raise ValidationError(
                    f"Even parity requested, but odd Chebyshev coefficients are "
                    f"non-zero (max={odd_energy:.3e})."
                )
            if inferred_parity == 1 and even_energy > parity_tol:
                raise ValidationError(
                    f"Odd parity requested, but even Chebyshev coefficients are "
                    f"non-zero (max={even_energy:.3e})."
                )
        else:
            if even_energy > parity_tol and odd_energy > parity_tol:
                raise ValidationError(
                    "Target Chebyshev polynomial must have definite parity (either "
                    "purely even or purely odd)."
                )
            if odd_energy > parity_tol:
                inferred_parity = 1
            elif even_energy > parity_tol:
                inferred_parity = 0
            else:
                inferred_parity = (coeffs.size - 1) % 2

        # Clean machine-zero off-parity terms and determine effective degree
        cleaned = coeffs.copy()
        cleaned[1 - inferred_parity :: 2] = 0.0

        nz = np.flatnonzero(np.abs(cleaned) > 0.0)
        if nz.size == 0:
            degree = inferred_parity
        else:
            degree = int(nz[-1])
            if degree % 2 != inferred_parity:
                degree += 1
        trimmed = np.zeros(degree + 1, dtype=np.float64)
        trimmed[: min(cleaned.size, degree + 1)] = cleaned[: min(cleaned.size, degree + 1)]

        # Verify boundedness |P(x)| <= max_target_norm on dense Chebyshev-Lobatto grid
        n_check = max(2048, 16 * (degree + 1))
        check_vals = _chebval_lobatto(trimmed, n_check)
        max_abs = float(np.max(np.abs(check_vals)))
        if max_abs > self.max_target_norm + 1e-12:
            raise ValidationError(
                f"Target polynomial exceeds bound |P(x)| <= {self.max_target_norm:.6g} "
                f"on [-1, 1] (observed max={max_abs:.6g})."
            )

        # Degree-0 closed-form solution: Re(e^{i phi_0}) = cos(phi_0) = c_0
        if degree == 0:
            phi0 = float(np.arccos(np.clip(trimmed[0], -1.0, 1.0)))
            phases = np.array([phi0], dtype=np.float64)
            qsvt_phases = _qsp_to_qsvt_phases(phases)
            diff0 = float(np.cos(phi0) - trimmed[0])
            max_err = abs(diff0)
            l2_err = abs(diff0)
            return QSPPhaseResult(
                phases=phases,
                qsvt_phases=qsvt_phases,
                chebyshev_coeffs=trimmed,
                degree=0,
                parity=0,
                max_error=max_err,
                l2_error=l2_err,
                iterations=0,
                converged=max_err <= tol_val,
                method=opt_method,
            )

        # Reduced symmetric dimension m = (d // 2) + 1 and positive Chebyshev nodes
        m = (degree // 2) + 1
        j = np.arange(1, m + 1, dtype=np.float64)
        x_nodes = np.cos((2.0 * j - 1.0) * np.pi / (4.0 * m))
        target_nodes = cheb.chebval(x_nodes, trimmed)

        # Symmetric QSP initialization (Dong et al. 2021): Phi^(0) = (pi/4, 0, ..., 0, pi/4)
        reduced = np.zeros(m, dtype=np.float64)
        reduced[0] = np.pi / 4.0

        if opt_method == "gauss_newton":
            reduced, iterations = self._solve_gauss_newton(
                reduced, x_nodes, target_nodes, degree, tol_val, max_it
            )
        else:
            reduced, iterations = self._solve_lbfgs(
                reduced, x_nodes, target_nodes, degree, tol_val, max_it
            )

        phases = _expand_symmetric_phases(reduced, degree)
        qsvt_phases = _qsp_to_qsvt_phases(phases)

        # Independent dense-grid validation exploiting definite parity on symmetric linspace(-1, 1)
        n_val = self.validation_points
        val_grid = np.linspace(-1.0, 1.0, n_val)
        val_half = val_grid[n_val // 2 :]
        is_half = 1j * np.sqrt(np.maximum(0.0, (1.0 - val_half) * (1.0 + val_half)))
        qsp_half = np.real(_eval_symmetric_qsp_poly_half(reduced, val_half, is_half, degree))
        diff_half = qsp_half - cheb.chebval(val_half, trimmed)
        max_err = float(np.max(np.abs(diff_half)))
        if n_val % 2 == 0:
            l2_err = float(np.sqrt(np.mean(diff_half * diff_half)))
        else:
            sq = diff_half * diff_half
            l2_err = float(np.sqrt((sq[0] + 2.0 * float(np.sum(sq[1:]))) / n_val))

        return QSPPhaseResult(
            phases=phases,
            qsvt_phases=qsvt_phases,
            chebyshev_coeffs=trimmed,
            degree=degree,
            parity=inferred_parity,
            max_error=max_err,
            l2_error=l2_err,
            iterations=iterations,
            converged=max_err <= tol_val,
            method=opt_method,
        )

    def _solve_gauss_newton(
        self,
        reduced: np.ndarray,
        x_nodes: np.ndarray,
        target_nodes: np.ndarray,
        degree: int,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, int]:
        """Damped Gauss-Newton / Levenberg-Marquardt solver with adaptive damping."""
        m = reduced.size
        is_nodes = 1j * np.sqrt(np.maximum(0.0, (1.0 - x_nodes) * (1.0 + x_nodes)))
        lam = 1e-6
        val, J = _eval_symmetric_qsp_and_jacobian(reduced, x_nodes, degree, _is=is_nodes)
        r = val - target_nodes
        cost = 0.5 * float(np.dot(r, r))
        node_tol = tol * 0.1

        iterations = 0
        for it in range(1, max_iter + 1):
            iterations = it
            if float(np.max(np.abs(r))) <= node_tol:
                break

            H = J.T @ J
            H.flat[:: m + 1] += lam
            g = J.T @ r
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                step = -np.linalg.lstsq(H, g, rcond=None)[0]

            cand = reduced + step
            c_val, c_J = _eval_symmetric_qsp_and_jacobian(cand, x_nodes, degree, _is=is_nodes)
            c_r = c_val - target_nodes
            c_cost = 0.5 * float(np.dot(c_r, c_r))

            if c_cost < cost:
                reduced = cand
                val, J, r, cost = c_val, c_J, c_r, c_cost
                lam = max(lam * 0.2, 1e-14)
            else:
                # Backtracking line search along damped step before increasing lambda
                accepted = False
                alpha = 0.5
                for _ in range(6):
                    cand_bt = reduced + alpha * step
                    bt_val = np.real(
                        _eval_symmetric_qsp_poly_half(cand_bt, x_nodes, is_nodes, degree)
                    )
                    bt_r = bt_val - target_nodes
                    bt_cost = 0.5 * float(np.dot(bt_r, bt_r))
                    if bt_cost < cost:
                        reduced = cand_bt
                        val, J = _eval_symmetric_qsp_and_jacobian(
                            reduced, x_nodes, degree, _is=is_nodes
                        )
                        r = val - target_nodes
                        cost = 0.5 * float(np.dot(r, r))
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    lam = max(lam * 0.5, 1e-14)
                else:
                    lam = min(lam * 10.0, 1e6)
                    if lam >= 1e6:
                        break

        return reduced, iterations

    def _solve_lbfgs(
        self,
        reduced: np.ndarray,
        x_nodes: np.ndarray,
        target_nodes: np.ndarray,
        degree: int,
        tol: float,
        max_iter: int,
    ) -> tuple[np.ndarray, int]:
        """Pure-NumPy two-loop L-BFGS solver with Armijo backtracking line search."""
        is_nodes = 1j * np.sqrt(np.maximum(0.0, (1.0 - x_nodes) * (1.0 + x_nodes)))
        val, J = _eval_symmetric_qsp_and_jacobian(reduced, x_nodes, degree, _is=is_nodes)
        r = val - target_nodes
        cost = 0.5 * float(np.dot(r, r))
        g = J.T @ r
        node_tol = tol * 0.1

        s_hist: list[np.ndarray] = []
        y_hist: list[np.ndarray] = []
        rho_hist: list[float] = []
        mem = self.lbfgs_memory

        iterations = 0
        for it in range(1, max_iter + 1):
            iterations = it
            if float(np.max(np.abs(r))) <= node_tol:
                break

            # Two-loop recursion to compute search direction d = -H_k g
            q = g.copy()
            k_len = len(s_hist)
            alphas = [0.0] * k_len
            for i in range(k_len - 1, -1, -1):
                a_i = rho_hist[i] * float(np.dot(s_hist[i], q))
                alphas[i] = a_i
                q -= a_i * y_hist[i]

            if k_len > 0:
                sy = float(np.dot(s_hist[-1], y_hist[-1]))
                yy = float(np.dot(y_hist[-1], y_hist[-1]))
                gamma = sy / yy if yy > 1e-30 else 1.0
            else:
                gnorm = float(np.linalg.norm(g))
                gamma = min(1.0, 0.25 / gnorm) if gnorm > 0.25 else 1.0

            z = gamma * q
            for i in range(k_len):
                beta = rho_hist[i] * float(np.dot(y_hist[i], z))
                z += s_hist[i] * (alphas[i] - beta)

            direction = -z
            slope = float(np.dot(g, direction))
            if slope >= 0.0:
                gnorm = float(np.linalg.norm(g))
                scale = min(1.0, 0.25 / gnorm) if gnorm > 0.25 else 1.0
                direction = -scale * g
                slope = float(np.dot(g, direction))
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()

            # Armijo backtracking line search using half-degree forward evaluation
            step_size = 1.0
            c1 = 1e-4
            accepted = False
            cand = reduced
            for _ in range(30):
                cand = reduced + step_size * direction
                c_val = np.real(_eval_symmetric_qsp_poly_half(cand, x_nodes, is_nodes, degree))
                c_r = c_val - target_nodes
                c_cost = 0.5 * float(np.dot(c_r, c_r))
                if c_cost <= cost + c1 * step_size * slope:
                    accepted = True
                    break
                step_size *= 0.5

            if not accepted and len(s_hist) > 0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                gnorm = float(np.linalg.norm(g))
                scale = min(1.0, 0.25 / gnorm) if gnorm > 0.25 else 1.0
                direction = -scale * g
                slope = float(np.dot(g, direction))
                step_size = 1.0
                for _ in range(30):
                    cand = reduced + step_size * direction
                    c_val = np.real(_eval_symmetric_qsp_poly_half(cand, x_nodes, is_nodes, degree))
                    c_r = c_val - target_nodes
                    c_cost = 0.5 * float(np.dot(c_r, c_r))
                    if c_cost <= cost + c1 * step_size * slope:
                        accepted = True
                        break
                    step_size *= 0.5

            if not accepted:
                break

            c_val, c_J = _eval_symmetric_qsp_and_jacobian(cand, x_nodes, degree, _is=is_nodes)
            c_r = c_val - target_nodes
            c_cost = 0.5 * float(np.dot(c_r, c_r))
            c_g = c_J.T @ c_r
            s_vec = cand - reduced
            y_vec = c_g - g
            sy = float(np.dot(s_vec, y_vec))
            sn = float(np.linalg.norm(s_vec))
            yn = float(np.linalg.norm(y_vec))
            if sy > 1e-12 * sn * yn and sy > 0.0:
                if len(s_hist) >= mem:
                    s_hist.pop(0)
                    y_hist.pop(0)
                    rho_hist.pop(0)
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                rho_hist.append(1.0 / sy)

            reduced = cand
            val, J, r, cost, g = c_val, c_J, c_r, c_cost, c_g

        return reduced, iterations

    @staticmethod
    def monomial_chebyshev(degree: int, *, scale: float = 0.9) -> np.ndarray:
        """Exact Chebyshev coefficients of ``scale * x^degree``."""
        d = _as_positive_int(degree, "degree", minimum=0)
        sc = _as_real_scalar(scale, "scale")
        if not (0.0 < abs(sc) < 1.0):
            raise ValidationError(f"|scale| must be in (0, 1); got {sc}.")
        poly = np.zeros(d + 1, dtype=np.float64)
        poly[d] = sc
        coeffs = cheb.poly2cheb(poly).astype(np.float64)
        coeffs[1 - (d % 2) :: 2] = 0.0
        return coeffs

    @staticmethod
    def jacobi_anger_cos(
        tau: float,
        *,
        degree: int | None = None,
        scale: float = 0.8,
        eps: float = 1e-10,
    ) -> np.ndarray:
        """Even Chebyshev expansion of ``scale * cos(tau * x)`` (Jacobi-Anger series)."""
        tau_val = _as_real_scalar(tau, "tau")
        sc = _as_real_scalar(scale, "scale")
        if not (0.0 < abs(sc) < 1.0):
            raise ValidationError(f"|scale| must be in (0, 1); got {sc}.")
        eps_val = _as_real_scalar(eps, "eps")
        if eps_val <= 0.0:
            raise ValidationError(f"eps must be positive; got {eps_val}.")

        if degree is None:
            est = int(np.ceil(np.e * abs(tau_val) / 2.0 + np.log(2.0 / eps_val))) + 4
            d = max(2, est + (est % 2))
        else:
            d = _as_positive_int(degree, "degree", minimum=0)
            if d % 2 != 0:
                raise ValidationError(f"degree for cos(tau * x) must be even; got {d}.")

        # High-order Chebyshev projection on Chebyshev-Lobatto grid
        n_proj = max(128, 4 * d + 16, int(np.ceil(4.0 * abs(tau_val))) + 64)
        x = np.cos(np.pi * np.arange(n_proj + 1, dtype=np.float64) / n_proj)
        vals = sc * np.cos(tau_val * x)
        coeffs = _cheb_project_lobatto(vals, d, parity=0)
        return _enforce_chebyshev_bound(coeffs, abs(sc))

    @staticmethod
    def jacobi_anger_sin(
        tau: float,
        *,
        degree: int | None = None,
        scale: float = 0.8,
        eps: float = 1e-10,
    ) -> np.ndarray:
        """Odd Chebyshev expansion of ``scale * sin(tau * x)`` (Jacobi-Anger series)."""
        tau_val = _as_real_scalar(tau, "tau")
        sc = _as_real_scalar(scale, "scale")
        if not (0.0 < abs(sc) < 1.0):
            raise ValidationError(f"|scale| must be in (0, 1); got {sc}.")
        eps_val = _as_real_scalar(eps, "eps")
        if eps_val <= 0.0:
            raise ValidationError(f"eps must be positive; got {eps_val}.")

        if degree is None:
            est = int(np.ceil(np.e * abs(tau_val) / 2.0 + np.log(2.0 / eps_val))) + 5
            d = max(1, est + (1 - (est % 2)))
        else:
            d = _as_positive_int(degree, "degree", minimum=1)
            if d % 2 != 1:
                raise ValidationError(f"degree for sin(tau * x) must be odd; got {d}.")

        n_proj = max(128, 4 * d + 16, int(np.ceil(4.0 * abs(tau_val))) + 64)
        x = np.cos(np.pi * np.arange(n_proj + 1, dtype=np.float64) / n_proj)
        vals = sc * np.sin(tau_val * x)
        coeffs = _cheb_project_lobatto(vals, d, parity=1)
        return _enforce_chebyshev_bound(coeffs, abs(sc))

    @staticmethod
    def sign_filter_chebyshev(degree: int, *, beta: float = 6.0, scale: float = 0.9) -> np.ndarray:
        """Odd Chebyshev approximation to the smooth sign filter ``scale * tanh(beta * x)``."""
        d = _as_positive_int(degree, "degree", minimum=1)
        if d % 2 != 1:
            raise ValidationError(f"degree for sign filter must be odd; got {d}.")
        b = _as_real_scalar(beta, "beta")
        if b <= 0.0:
            raise ValidationError(f"beta must be positive; got {b}.")
        sc = _as_real_scalar(scale, "scale")
        if not (0.0 < abs(sc) < 1.0):
            raise ValidationError(f"|scale| must be in (0, 1); got {sc}.")

        n_proj = max(128, 4 * d + 16)
        x = np.cos(np.pi * np.arange(n_proj + 1, dtype=np.float64) / n_proj)
        vals = sc * np.tanh(b * x)
        coeffs = _cheb_project_lobatto(vals, d, parity=1)
        return _enforce_chebyshev_bound(coeffs, abs(sc))

    @staticmethod
    def threshold_filter_chebyshev(
        degree: int,
        *,
        threshold: float = 0.5,
        sharpness: float = 10.0,
        scale: float = 0.9,
    ) -> np.ndarray:
        """Even Chebyshev approximation to a smooth threshold filter on ``|x| < threshold``."""
        d = _as_positive_int(degree, "degree", minimum=2)
        if d % 2 != 0:
            raise ValidationError(f"degree for threshold filter must be even; got {d}.")
        th = _as_real_scalar(threshold, "threshold")
        if not (0.0 < th < 1.0):
            raise ValidationError(f"threshold must be in (0, 1); got {th}.")
        sh = _as_real_scalar(sharpness, "sharpness")
        if sh <= 0.0:
            raise ValidationError(f"sharpness must be positive; got {sh}.")
        sc = _as_real_scalar(scale, "scale")
        if not (0.0 < abs(sc) < 1.0):
            raise ValidationError(f"|scale| must be in (0, 1); got {sc}.")

        n_proj = max(128, 4 * d + 16)
        x = np.cos(np.pi * np.arange(n_proj + 1, dtype=np.float64) / n_proj)
        exponent = np.clip(sh * (x * x - th * th), -500.0, 500.0)
        vals = sc / (1.0 + np.exp(exponent))
        coeffs = _cheb_project_lobatto(vals, d, parity=0)
        return _enforce_chebyshev_bound(coeffs, abs(sc))


@dataclass(frozen=True)
class QSVTReport:
    """Output report from executing a ``QSVTTransform``."""

    transformed_matrix: np.ndarray
    full_unitary: np.ndarray
    degree: int
    parity: int
    alpha: float
    real_part: bool
    unitarity_error: float
    phase_error: float | None
    input_singular_values: np.ndarray
    output_singular_values: np.ndarray


def _build_qsvt_unitary_from_svd(
    W: np.ndarray,
    s_norm: np.ndarray,
    Vh: np.ndarray,
    phases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, complex]:
    """Construct exact QSVT sequence unitary in the SVD block-diagonal basis.

    Returns ``(U, a_sv, a0)`` where ``U`` is the ``(m + n, m + n)`` QSVT unitary,
    ``a_sv`` are the QSP polynomial values on ``s_norm``, and ``a0`` is the value at ``0``.
    """
    m = W.shape[0]
    n = Vh.shape[0]
    k = min(m, n)
    d = phases.size - 1

    pts = np.empty(k + 1, dtype=np.float64)
    pts[:k] = s_norm
    pts[k] = 0.0
    a_all, b_all = _eval_qsp_ab(phases, pts)
    a_sv = a_all[:k]
    b_sv = b_all[:k]
    a0 = a_all[k]
    b0 = b_all[k]

    V = Vh.conj().T
    Wh = W.conj().T
    U = np.empty((m + n, m + n), dtype=np.complex128)

    if d % 2 == 1:
        U[:m, :n] = (W[:, :k] * a_sv) @ Vh[:k, :]
        bm = np.full(m, b0, dtype=np.complex128)
        bm[:k] = b_sv
        U[:m, n:] = (W * bm) @ Wh
        bn = np.full(n, -np.conj(b0), dtype=np.complex128)
        bn[:k] = -np.conj(b_sv)
        U[m:, :n] = (V * bn) @ Vh
        U[m:, n:] = (V[:, :k] * np.conj(a_sv)) @ Wh[:k, :]
    else:
        an = np.full(n, a0, dtype=np.complex128)
        an[:k] = a_sv
        U[:n, :n] = (V * an) @ Vh
        U[:n, n:] = (V[:, :k] * b_sv) @ Wh[:k, :]
        U[n:, :n] = (W[:, :k] * (-np.conj(b_sv))) @ Vh[:k, :]
        am = np.full(m, np.conj(a0), dtype=np.complex128)
        am[:k] = np.conj(a_sv)
        U[n:, n:] = (W * am) @ Wh

    return U, a_sv, complex(a0)


class QSVTTransform:
    """Quantum Singular Value Transformation over a ``BlockEncoding`` and QSP phases.

    Applies the alternating sequence of projector-controlled phase reflections
    ``Pi_phi = exp(i * phi * (2 * Pi - I))`` and ``U_A / U_A^dag`` to realize
    ``P^(SV)(A / alpha)`` in the top-left sub-block.

    When ``real_part=True`` (default), uses the LCU linear combination of ``+Phi``
    and ``-Phi`` QSVT sequences so that the top-left block implements the exact
    real target polynomial ``Re(P_Phi)^(SV)(A / alpha) = f^(SV)(A / alpha)``.
    When ``real_part=False``, implements the single-sequence complex QSP
    polynomial ``P_Phi^(SV)(A / alpha)``.
    """

    def __init__(
        self,
        block_encoding: BlockEncoding,
        phases: QSPPhaseResult | Sequence[float] | np.ndarray,
        *,
        real_part: bool = True,
    ) -> None:
        if not isinstance(block_encoding, BlockEncoding):
            raise ValidationError(
                f"block_encoding must be a BlockEncoding instance; got "
                f"{type(block_encoding).__name__}."
            )
        if not isinstance(real_part, bool):
            raise ValidationError(f"real_part must be a bool; got {type(real_part).__name__}.")

        self.block_encoding = block_encoding
        self.real_part = real_part

        if isinstance(phases, QSPPhaseResult):
            self.phase_result: QSPPhaseResult | None = phases
            self.phases = _as_1d_real_array(phases.phases, "phases")
        else:
            self.phase_result = None
            self.phases = _as_1d_real_array(phases, "phases")

        self.degree = int(self.phases.size - 1)
        self.parity = self.degree % 2

    @classmethod
    def from_polynomial(
        cls,
        A: np.ndarray | Sequence[Sequence[complex]],
        chebyshev_coeffs: Sequence[float] | np.ndarray,
        *,
        alpha: float | None = None,
        finder: QSPPhaseFinder | None = None,
        real_part: bool = True,
    ) -> QSVTTransform:
        """Convenience constructor combining ``BlockEncoding`` and ``QSPPhaseFinder``."""
        be = BlockEncoding.from_matrix(A, alpha=alpha)
        phase_finder = QSPPhaseFinder() if finder is None else finder
        if not isinstance(phase_finder, QSPPhaseFinder):
            raise ValidationError(
                f"finder must be a QSPPhaseFinder instance; got {type(phase_finder).__name__}."
            )
        phase_res = phase_finder.find_phases(chebyshev_coeffs)
        return cls(be, phase_res, real_part=real_part)

    @staticmethod
    def _apply_single_sequence(U_A: np.ndarray, phases: np.ndarray, m: int, n: int) -> np.ndarray:
        """Compute ``i^d * Pi_{tilde_0} U_A^(dag) ... U_A Pi_{tilde_d}``."""
        d = phases.size - 1
        tilde = _qsp_to_qsvt_phases(phases)
        U_dag = U_A.conj().T
        dim = m + n
        ep = np.exp(1j * tilde)
        ep_c = np.conj(ep)

        def _pi_diag(k_idx: int, top_dim: int) -> np.ndarray:
            diag = np.empty(dim, dtype=np.complex128)
            diag[:top_dim] = ep[k_idx]
            diag[top_dim:] = ep_c[k_idx]
            return diag

        # Right-to-left: input starts in space with top subspace dimension n
        M = np.diag(_pi_diag(d, n))
        for step_idx in range(1, d + 1):
            phi_idx = d - step_idx
            if step_idx % 2 == 1:
                M = U_A @ M
                M *= _pi_diag(phi_idx, m)[:, None]
            else:
                M = U_dag @ M
                M *= _pi_diag(phi_idx, n)[:, None]

        return (1j**d) * M

    def apply(self) -> QSVTReport:
        """Execute the QSVT sequence and return a ``QSVTReport``."""
        m, n = self.block_encoding.system_shape
        out_rows = m if self.parity == 1 else n
        out_cols = n
        svd_cache = getattr(self.block_encoding, "_svd_cache", None)

        if svd_cache is not None:
            W, s_norm, Vh = svd_cache
            U_plus, a_sv_p, a0_p = _build_qsvt_unitary_from_svd(W, s_norm, Vh, self.phases)
            dim_sub = m + n
            eye_sub = np.eye(dim_sub, dtype=np.complex128)
            if self.real_part:
                U_minus, a_sv_m, a0_m = _build_qsvt_unitary_from_svd(W, s_norm, Vh, -self.phases)
                U_sum = 0.5 * (U_plus + U_minus)
                U_diff = 0.5 * (U_plus - U_minus)
                full_unitary = np.empty((2 * dim_sub, 2 * dim_sub), dtype=np.complex128)
                full_unitary[:dim_sub, :dim_sub] = U_sum
                full_unitary[:dim_sub, dim_sub:] = U_diff
                full_unitary[dim_sub:, :dim_sub] = U_diff
                full_unitary[dim_sub:, dim_sub:] = U_sum
                transformed = U_sum[:out_rows, :out_cols].copy()

                # Block-Hadamard similarity preserves Frobenius norm:
                # ||F^H F - I||_F^2 == ||U_+^H U_+ - I||_F^2 + ||U_-^H U_- - I||_F^2
                err_p = U_plus.conj().T @ U_plus - eye_sub
                err_m = U_minus.conj().T @ U_minus - eye_sub
                unitarity_error = float(
                    np.hypot(
                        np.linalg.norm(err_p, ord="fro"),
                        np.linalg.norm(err_m, ord="fro"),
                    )
                )
                a_sv_eff = 0.5 * (a_sv_p + a_sv_m)
                a0_eff = 0.5 * (a0_p + a0_m)
            else:
                full_unitary = U_plus
                transformed = U_plus[:out_rows, :out_cols].copy()
                unitarity_error = float(
                    np.linalg.norm(U_plus.conj().T @ U_plus - eye_sub, ord="fro")
                )
                a_sv_eff = a_sv_p
                a0_eff = a0_p

            in_sv = s_norm.copy()
            if self.parity == 1:
                out_sv = np.sort(np.abs(a_sv_eff))[::-1].astype(np.float64, copy=False)
            else:
                k = min(m, n)
                an_eff = np.full(n, abs(a0_eff), dtype=np.float64)
                an_eff[:k] = np.abs(a_sv_eff)
                out_sv = np.sort(an_eff)[::-1]
        else:
            U_A = self.block_encoding.unitary
            U_plus = self._apply_single_sequence(U_A, self.phases, m, n)
            if self.real_part:
                U_minus = self._apply_single_sequence(U_A, -self.phases, m, n)
                U_sum = 0.5 * (U_plus + U_minus)
                U_diff = 0.5 * (U_plus - U_minus)
                full_unitary = np.block([[U_sum, U_diff], [U_diff, U_sum]])
                transformed = U_sum[:out_rows, :out_cols].copy()
            else:
                full_unitary = U_plus
                transformed = U_plus[:out_rows, :out_cols].copy()

            dim = full_unitary.shape[0]
            unitarity_error = float(
                np.linalg.norm(full_unitary.conj().T @ full_unitary - np.eye(dim), ord="fro")
            )
            in_sv = np.linalg.svd(self.block_encoding.normalized_matrix, compute_uv=False)
            out_sv = np.linalg.svd(transformed, compute_uv=False)

        return QSVTReport(
            transformed_matrix=transformed,
            full_unitary=full_unitary,
            degree=self.degree,
            parity=self.parity,
            alpha=self.block_encoding.alpha,
            real_part=self.real_part,
            unitarity_error=unitarity_error,
            phase_error=(self.phase_result.max_error if self.phase_result is not None else None),
            input_singular_values=in_sv,
            output_singular_values=out_sv,
        )

    def transformed_matrix(self) -> np.ndarray:
        """Return the top-left transformed sub-block ``P^(SV)(A / alpha)``."""
        svd_cache = getattr(self.block_encoding, "_svd_cache", None)
        if svd_cache is None:
            return self.apply().transformed_matrix

        W, s_norm, Vh = svd_cache
        m = W.shape[0]
        n = Vh.shape[0]
        k = min(m, n)

        if self.parity == 1:
            a_p, _ = _eval_qsp_ab(self.phases, s_norm)
            if self.real_part:
                a_m, _ = _eval_qsp_ab(-self.phases, s_norm)
                a_eff = 0.5 * (a_p + a_m)
            else:
                a_eff = a_p
            return (W[:, :k] * a_eff) @ Vh[:k, :]

        pts = np.empty(k + 1, dtype=np.float64)
        pts[:k] = s_norm
        pts[k] = 0.0
        a_p, _ = _eval_qsp_ab(self.phases, pts)
        if self.real_part:
            a_m, _ = _eval_qsp_ab(-self.phases, pts)
            a_eff_all = 0.5 * (a_p + a_m)
        else:
            a_eff_all = a_p
        an = np.full(n, a_eff_all[k], dtype=np.complex128)
        an[:k] = a_eff_all[:k]
        return (Vh.conj().T * an) @ Vh

    def to_circuit(
        self, *, max_qubits: int | None = None, max_memory_mb: float | None = None
    ) -> Circuit:
        """Export the QSVT sequence as an OpenQML ``Circuit`` using custom unitary gates.

        When ``real_part=False``, uses ``1 + n_sys`` qubits (qubit 0 is the block-encoding
        ancilla). When ``real_part=True``, uses ``2 + n_sys`` qubits (qubit 0 is the LCU
        ancilla, qubit 1 is the block-encoding ancilla) with zero controlled-``U_A`` calls.
        """
        extra_ancilla = 1 if self.real_part else 0
        max_q = (
            None
            if max_qubits is None
            else _as_positive_int(max_qubits, "max_qubits", minimum=2 + extra_ancilla)
        )
        U_pad, n_sys = self.block_encoding.to_padded_unitary(
            max_qubits=None if max_q is None else max_q - extra_ancilla,
            max_memory_mb=max_memory_mb,
        )
        U_pad_py = _to_python_matrix(U_pad)
        U_pad_dag_py = _to_python_matrix(U_pad.conj().T)
        d = self.degree

        if not self.real_part:
            tilde = _qsp_to_qsvt_phases(self.phases)
            nq = 1 + n_sys
            all_q = tuple(range(nq))
            circ = Circuit(nq).rz(-2.0 * float(tilde[d]), 0)
            for step_idx in range(1, d + 1):
                phi_idx = d - step_idx
                U_op = U_pad_py if step_idx % 2 == 1 else U_pad_dag_py
                circ = circ.unitary(U_op, *all_q)
                circ = circ.rz(-2.0 * float(tilde[phi_idx]), 0)
            if d > 0:
                circ = circ.with_global_phase(d * np.pi / 2.0)
            return circ

        # LCU real-part circuit: qubit 0 = LCU ancilla, qubit 1 = BE ancilla, 2..nq-1 = system
        nq = 2 + n_sys
        be_q = tuple(range(1, nq))
        circ = Circuit(nq).h(0)

        def _apply_lcu_phase(c: Circuit, angle: float, shift: float) -> Circuit:
            if shift != 0.0:
                c = c.rz(2.0 * shift, 1)
            return c.cx(0, 1).rz(-2.0 * angle, 1).cx(0, 1)

        shift_end = np.pi / 4.0 if d > 0 else 0.0
        circ = _apply_lcu_phase(circ, float(self.phases[d]), shift_end)
        for step_idx in range(1, d + 1):
            phi_idx = d - step_idx
            U_op = U_pad_py if step_idx % 2 == 1 else U_pad_dag_py
            circ = circ.unitary(U_op, *be_q)
            shift = np.pi / 4.0 if phi_idx == 0 else np.pi / 2.0
            circ = _apply_lcu_phase(circ, float(self.phases[phi_idx]), shift)

        circ = circ.h(0)
        if d > 0:
            circ = circ.with_global_phase(d * np.pi / 2.0)
        return circ
