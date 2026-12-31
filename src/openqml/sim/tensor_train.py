"""Pure-NumPy Tensor-Train / Matrix Product State (MPS) & MPO linear algebra engine."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.parameters import real

_PAULI_MATS: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}

_CPU_KERNELS_SENTINEL: Any = object()
_CPU_KERNELS_CACHE: Any = _CPU_KERNELS_SENTINEL
_SCIPY_LINALG_CACHE: Any = None


def _get_cpu_kernel(name: str) -> Any:
    """Resolve an optional compiled CPU kernel once per process."""
    global _CPU_KERNELS_CACHE
    if _CPU_KERNELS_CACHE is _CPU_KERNELS_SENTINEL:
        try:
            from . import _cpu_kernels as _ck

            _CPU_KERNELS_CACHE = _ck
        except ImportError:
            _CPU_KERNELS_CACHE = None
    if _CPU_KERNELS_CACHE is None:
        return None
    return getattr(_CPU_KERNELS_CACHE, name, None)


def _get_scipy_linalg() -> Any:
    """Lazily import scipy.linalg once and cache the module reference."""
    global _SCIPY_LINALG_CACHE
    if _SCIPY_LINALG_CACHE is None:
        from scipy import linalg as _sp_linalg

        _SCIPY_LINALG_CACHE = _sp_linalg
    return _SCIPY_LINALG_CACHE


def _work_dtype(dtype: np.dtype) -> np.dtype:
    if dtype in (np.float32, np.float64, np.complex64, np.complex128):
        return dtype
    return np.result_type(dtype, np.float64)


def _fast_qr(mat: np.ndarray, *, overwrite_a: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Reduced QR factorization using LAPACK without redundant finiteness scans."""
    m, n = mat.shape
    if m == 1 or n == 1:
        dt = _work_dtype(mat.dtype)
        a = np.asarray(mat, dtype=dt)
        if n == 1:
            nrm = float(np.linalg.norm(a))
            if nrm > 0.0:
                q = a / nrm
            else:
                q = np.zeros((m, 1), dtype=dt)
                q[0, 0] = 1.0
            r = np.array([[nrm]], dtype=dt)
            return q, r
        # m == 1, n > 1
        q = np.ones((1, 1), dtype=dt)
        r = a.copy() if not overwrite_a else a
        return q, r

    sp_linalg = _get_scipy_linalg()
    q, r = sp_linalg.qr(mat, mode="economic", check_finite=False, overwrite_a=overwrite_a)
    return q, r


def _fast_svd_2d(
    mat: np.ndarray,
    *,
    overwrite_a: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reduced SVD oriented to the tall side (m >= n) using LAPACK gesdd with gesvd fallback."""
    sp_linalg = _get_scipy_linalg()
    m, n = mat.shape
    if m < n and n > 64:
        # Transpose large wide matrices to tall orientation to avoid wide-matrix LAPACK slowdowns.
        mat_t = np.ascontiguousarray(mat.T)
        try:
            u_t, s, vh_t = sp_linalg.svd(
                mat_t,
                full_matrices=False,
                check_finite=False,
                lapack_driver="gesdd",
                overwrite_a=True,
            )
        except np.linalg.LinAlgError:
            u_t, s, vh_t = sp_linalg.svd(
                mat_t,
                full_matrices=False,
                check_finite=False,
                lapack_driver="gesvd",
                overwrite_a=True,
            )
        return vh_t.T, s, u_t.T

    try:
        u, s, vh = sp_linalg.svd(
            mat,
            full_matrices=False,
            check_finite=False,
            lapack_driver="gesdd",
            overwrite_a=overwrite_a,
        )
    except np.linalg.LinAlgError:
        u, s, vh = sp_linalg.svd(
            mat,
            full_matrices=False,
            check_finite=False,
            lapack_driver="gesvd",
            overwrite_a=overwrite_a,
        )
    return u, s, vh


def _randomized_hmt_svd_2d(
    mat: np.ndarray,
    *,
    max_rank: int,
    oversampling: int = 8,
    n_power_iter: int = 1,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Halko-Martinsson-Tropp randomized truncated SVD for large bond dimensions."""
    m, n = mat.shape
    k_min = min(m, n)
    r = min(k_min, max_rank + max(0, oversampling))
    if r >= k_min:
        return _fast_svd_2d(mat)

    gen = np.random.default_rng([*mat.shape, r]) if rng is None else rng
    dt = _work_dtype(mat.dtype)
    is_complex = bool(np.issubdtype(dt, np.complexfloating))
    a = np.ascontiguousarray(mat, dtype=dt)

    if m <= n:
        # Sketch row space from the left: Y = A^H @ Omega_l -> (n, r)
        if is_complex:
            omega = (gen.standard_normal((m, r)) + 1j * gen.standard_normal((m, r))).astype(
                dt, copy=False
            )
            y = a.conj().T @ omega
        else:
            omega = gen.standard_normal((m, r)).astype(dt, copy=False)
            y = a.T @ omega
        q, _ = _fast_qr(y, overwrite_a=True)
        for _ in range(n_power_iter):
            z = a @ q
            q_z, _ = _fast_qr(z, overwrite_a=True)
            y = (a.conj().T if is_complex else a.T) @ q_z
            q, _ = _fast_qr(y, overwrite_a=True)
        b = a @ q  # (m, r)
        u_b, s, vh_b = _fast_svd_2d(b, overwrite_a=True)
        vh = vh_b @ (q.conj().T if is_complex else q.T)
        return u_b, s, vh

    # Sketch column space from the right: Y = A @ Omega -> (m, r)
    if is_complex:
        omega = (gen.standard_normal((n, r)) + 1j * gen.standard_normal((n, r))).astype(
            dt, copy=False
        )
    else:
        omega = gen.standard_normal((n, r)).astype(dt, copy=False)
    y = a @ omega
    q, _ = _fast_qr(y, overwrite_a=True)
    for _ in range(n_power_iter):
        z = (a.conj().T if is_complex else a.T) @ q
        q_z, _ = _fast_qr(z, overwrite_a=True)
        y = a @ q_z
        q, _ = _fast_qr(y, overwrite_a=True)
    b = (q.conj().T if is_complex else q.T) @ a  # (r, n)
    u_b, s, vh = _fast_svd_2d(b, overwrite_a=True)
    u = q @ u_b
    return u, s, vh


def _svd_truncate_matrix(
    mat: np.ndarray,
    *,
    max_rank: int | None = None,
    cutoff: float = 1e-12,
    method: str = "svd",
    oversampling: int = 8,
    rng: np.random.Generator | None = None,
    overwrite_a: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute truncated SVD of a 2D matrix returning (U, S, Vh, truncation_error)."""
    m, n = mat.shape
    dt = _work_dtype(mat.dtype)
    real_dt = np.finfo(dt).dtype

    # Rank-1 boundary fast path
    if m == 1 or n == 1:
        v = np.asarray(mat, dtype=dt).reshape(-1)
        sigma = float(np.linalg.norm(v))
        s_trunc = np.array([sigma], dtype=real_dt)
        if m == 1:
            u_trunc = np.ones((1, 1), dtype=dt)
            if sigma > 0.0:
                vh_trunc = (v / sigma).reshape(1, n)
            else:
                vh_trunc = np.zeros((1, n), dtype=dt)
                vh_trunc[0, 0] = 1.0
        else:
            vh_trunc = np.ones((1, 1), dtype=dt)
            if sigma > 0.0:
                u_trunc = (v / sigma).reshape(m, 1)
            else:
                u_trunc = np.zeros((m, 1), dtype=dt)
                u_trunc[0, 0] = 1.0
        return u_trunc, s_trunc, vh_trunc, 0.0

    a = np.asarray(mat, dtype=dt)
    k_min = min(m, n)

    if (
        method == "randomized"
        and max_rank is not None
        and (max_rank + oversampling) * 3 <= k_min * 2
    ):
        frob_sq = float(np.real(np.vdot(a, a)))
        u, s, vh = _randomized_hmt_svd_2d(
            a,
            max_rank=max_rank,
            oversampling=oversampling,
            rng=rng,
        )
        keep = int(np.count_nonzero(s > cutoff))
        if keep == 0 and s.shape[0] > 0:
            keep = 1
        keep = min(keep, max_rank, s.shape[0])
        kept_sq = float(np.dot(s[:keep], s[:keep]))
        trunc_err = math.sqrt(max(0.0, frob_sq - kept_sq))
        return (
            np.ascontiguousarray(u[:, :keep]),
            s[:keep],
            np.ascontiguousarray(vh[:keep, :]),
            trunc_err,
        )

    u, s, vh = _fast_svd_2d(a, overwrite_a=overwrite_a)
    keep = int(np.count_nonzero(s > cutoff))
    if keep == 0 and s.shape[0] > 0:
        keep = 1
    if max_rank is not None:
        keep = min(keep, int(max_rank))
    trunc_err = 0.0 if keep >= s.shape[0] else float(np.linalg.norm(s[keep:]))
    u_out = u if keep == u.shape[1] else np.ascontiguousarray(u[:, :keep])
    vh_out = vh if keep == vh.shape[0] else np.ascontiguousarray(vh[:keep, :])
    return u_out, s[:keep], vh_out, trunc_err


def _tt_svd_step_left(
    mat: np.ndarray,
    *,
    max_rank: int | None = None,
    cutoff: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute left-isometric factor U (m, k) and absorbed remainder S * Vh (k, n) for TT-SVD.

    Uses Gram eigendecomposition on wide double-precision matrices (n >= 4 * m) whenever
    the kept spectrum is well-separated above the squared-condition floor, falling back
    to tall-oriented LAPACK gesdd otherwise for guaranteed machine precision.
    """
    m, n = mat.shape
    dt = _work_dtype(mat.dtype)
    a = np.asarray(mat, dtype=dt)

    if m == 1 or n == 1:
        u, s, vh, err = _svd_truncate_matrix(a, max_rank=max_rank, cutoff=cutoff)
        return u, s[:, None] * vh, err

    # Fast exact Gram eigendecomposition for wide double-precision unfoldings
    if dt in (np.float64, np.complex128) and n >= 4 * m and m <= 32:
        is_complex = dt == np.complex128
        sp_linalg = _get_scipy_linalg()
        gram = a @ (a.conj().T if is_complex else a.T)
        evals, evecs = sp_linalg.eigh(gram, check_finite=False, overwrite_a=True)
        evals = evals[::-1]
        u_all = evecs[:, ::-1]
        s_sq = np.maximum(evals, 0.0)
        s = np.sqrt(s_sq)
        keep = int(np.count_nonzero(s > cutoff))
        if keep == 0:
            keep = 1
        if max_rank is not None:
            keep = min(keep, int(max_rank))

        # Exact if no rank is dropped (U is full unitary) or if the smallest kept
        # singular value is safely above the Gram precision floor (~1e-6 * s_0).
        s0_sq = float(s_sq[0])
        gram_safe = (
            keep == m
            or s0_sq == 0.0
            or (
                float(s_sq[keep - 1]) > 1e-11 * s0_sq
                and (keep == m or float(s_sq[keep]) > 1e-11 * s0_sq or cutoff == 0.0)
            )
        )
        if gram_safe:
            u_keep = np.ascontiguousarray(u_all[:, :keep])
            rem = (u_keep.conj().T if is_complex else u_keep.T) @ a
            trunc_err = 0.0 if keep >= m else math.sqrt(float(np.sum(s_sq[keep:])))
            return u_keep, rem, trunc_err

    u, s, vh, trunc_err = _svd_truncate_matrix(a, max_rank=max_rank, cutoff=cutoff)
    return u, s[:, None] * vh, trunc_err


@dataclass(frozen=True)
class TTReport:
    """Summary metrics for a Tensor-Train / MPS representation."""

    n_sites: int
    bond_dims: tuple[int, ...]
    max_bond_dim: int
    norm: float
    truncation_error: float = 0.0


class TensorTrainState:
    """Matrix Product State (MPS / Tensor-Train) representation with cores (chi_left, 2,
    chi_right).
    """

    def __init__(
        self,
        cores: Sequence[np.ndarray],
        *,
        truncation_error: float = 0.0,
    ) -> None:
        if not cores:
            raise ValidationError("TensorTrainState requires at least one core.")
        trunc_err = real(truncation_error)
        if trunc_err < 0.0:
            raise ValidationError("truncation_error must be a finite non-negative real number.")

        validated: list[np.ndarray] = []
        for idx, core in enumerate(cores):
            arr = np.asarray(core)
            if arr.ndim != 3:
                raise ValidationError(
                    f"MPS core {idx} must be 3-dimensional (chi_left, d, chi_right), "
                    f"got ndim={arr.ndim}."
                )
            if not np.issubdtype(arr.dtype, np.number):
                raise ValidationError(f"MPS core {idx} must have a numeric dtype, got {arr.dtype}.")
            if any(dim < 1 for dim in arr.shape):
                raise ValidationError(
                    f"MPS core {idx} dimensions must all be >= 1, got shape {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValidationError(f"MPS core {idx} must contain only finite values.")
            if idx == 0 and arr.shape[0] != 1:
                raise ValidationError(
                    f"First MPS core must have chi_left == 1, got {arr.shape[0]}."
                )
            if idx == len(cores) - 1 and arr.shape[2] != 1:
                raise ValidationError(
                    f"Last MPS core must have chi_right == 1, got {arr.shape[2]}."
                )
            if idx > 0 and validated[-1].shape[2] != arr.shape[0]:
                raise ValidationError(
                    f"Bond dimension mismatch between site {idx - 1} ("
                    f"{validated[-1].shape[2]}) and site {idx} ({arr.shape[0]})."
                )
            validated.append(np.ascontiguousarray(arr))

        self.cores: list[np.ndarray] = validated
        self.truncation_error: float = trunc_err

    @property
    def n_sites(self) -> int:
        return len(self.cores)

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(int(self.cores[i].shape[2]) for i in range(len(self.cores) - 1))

    @property
    def max_bond_dim(self) -> int:
        return max(self.bond_dims, default=1)

    @property
    def phys_dims(self) -> tuple[int, ...]:
        return tuple(int(c.shape[1]) for c in self.cores)

    @property
    def dtype(self) -> np.dtype:
        return np.result_type(*(c.dtype for c in self.cores))

    def norm(self) -> float:
        inner = tt_inner(self, self)
        return math.sqrt(max(0.0, float(inner.real)))

    def to_dense(self) -> np.ndarray:
        return tt_to_dense(self)

    def eval(self, indices: Sequence[int] | Sequence[Sequence[int]] | np.ndarray) -> Any:
        """Evaluate the Tensor-Train at a single multi-index or a batch of multi-indices."""
        return tt_eval(self, indices)

    def report(self) -> TTReport:
        return TTReport(
            n_sites=self.n_sites,
            bond_dims=self.bond_dims,
            max_bond_dim=self.max_bond_dim,
            norm=self.norm(),
            truncation_error=self.truncation_error,
        )

    def operator_moments(
        self,
        operator: TensorTrainOperator,
        *,
        max_memory_mb: float | None = None,
        factorization_device: str = "cpu",
    ) -> tuple[complex, float]:
        """Normalized mean and centered squared norm for a general MPO."""
        from ..compute.kernel import resolve_memory_budget_bytes

        budget = resolve_memory_budget_bytes(max_memory_mb)
        if factorization_device == "cpu":
            return _operator_moments(self.cores, operator, budget)
        from ._mps import _mps_qr, mps_factorization_device

        with mps_factorization_device(factorization_device):
            return _operator_moments(self.cores, operator, budget, qr=_mps_qr)

    def canonicalize(self, center: int = 0) -> TensorTrainState:
        """Return a mixed-canonical MPS with orthogonality center at `center`."""
        return tt_canonicalize(self, center=center)

    def sample(self, *, shots, seed=None, backend="auto", workers=0, max_memory_mb=None):
        """Draw normalized joint qubit measurements as ``(shots, n_sites)`` bits."""
        from ._mps_sampling import _sample_tensor_train

        return _sample_tensor_train(
            self,
            shots=shots,
            seed=seed,
            backend=backend,
            workers=workers,
            max_memory_mb=max_memory_mb,
        )

    def apply_two_qubit_gate(
        self,
        site: int,
        gate: np.ndarray,
        *,
        max_bond_dim: int | None = None,
        cutoff: float = 1e-12,
    ) -> TensorTrainState:
        """Apply a two-site gate on adjacent sites (site, site + 1) with SVD truncation."""
        return tt_apply_two_qubit_gate(
            self,
            site,
            gate,
            max_bond_dim=max_bond_dim,
            cutoff=cutoff,
        )


def _compress_mpo_cores(cores: list[np.ndarray], *, rel_cutoff: float = 1e-14) -> list[np.ndarray]:
    """Losslessly compress MPO bond dimensions via QR + SVD canonical sweep."""
    n = len(cores)
    if n <= 1:
        return cores

    work = [np.ascontiguousarray(c) for c in cores]
    # Left-to-right QR sweep
    for i in range(n - 1):
        c_i = work[i]
        chi_l, d_out, d_in, chi_r = c_i.shape
        q, r = _fast_qr(c_i.reshape(chi_l * d_out * d_in, chi_r), overwrite_a=(i > 0))
        k = q.shape[1]
        work[i] = np.ascontiguousarray(q).reshape(chi_l, d_out, d_in, k)
        c_next = work[i + 1]
        _, d_o2, d_i2, chi_r2 = c_next.shape
        work[i + 1] = (r @ c_next.reshape(chi_r, d_o2 * d_i2 * chi_r2)).reshape(
            k, d_o2, d_i2, chi_r2
        )

    # Right-to-left SVD sweep
    for i in range(n - 1, 0, -1):
        c_i = work[i]
        chi_l, d_out, d_in, chi_r = c_i.shape
        u, s, vh = _fast_svd_2d(c_i.reshape(chi_l, d_out * d_in * chi_r))
        s0 = float(s[0]) if s.shape[0] > 0 else 0.0
        thresh = rel_cutoff * s0
        keep = int(np.count_nonzero(s > thresh))
        if keep == 0 and s.shape[0] > 0:
            keep = 1
        work[i] = np.ascontiguousarray(vh[:keep, :]).reshape(keep, d_out, d_in, chi_r)
        us = u[:, :keep] * s[:keep]
        c_prev = work[i - 1]
        l0, d_o0, d_i0, _ = c_prev.shape
        work[i - 1] = (c_prev.reshape(l0 * d_o0 * d_i0, chi_l) @ us).reshape(l0, d_o0, d_i0, keep)

    return work


def _parse_pauli_terms(n_qubits: int, terms: Any, budget: int):
    """Normalize terms into sparse supports; retain no width-sized padding."""
    if hasattr(terms, "terms"):
        raw_terms = terms.terms
    elif isinstance(terms, Mapping):
        raw_terms = terms.items()
    else:
        raw_terms = terms
    merged = {}
    resident = 0
    for item in raw_terms:
        if hasattr(item, "paulis") and hasattr(item, "coefficient"):
            label, coeff = item.paulis, complex(item.coefficient)
        elif (
            hasattr(item, "sites") and hasattr(item, "num_qubits") and hasattr(item, "coefficient")
        ):
            if item.num_qubits != n_qubits:
                raise ValidationError("Sparse Pauli term width does not match the register.")
            label, coeff = dict(item.sites), complex(item.coefficient)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = item
            if isinstance(a, str) and not isinstance(b, str):
                label, coeff = a, complex(b)
            elif isinstance(b, (str, Mapping)):
                label, coeff = b, complex(a)
            else:
                raise ValidationError(f"Unsupported Pauli term format: {item!r}.")
        else:
            raise ValidationError(f"Unsupported Pauli term format: {item!r}.")
        if isinstance(label, str):
            if len(label) != n_qubits or set(label) - _PAULI_MATS.keys():
                raise ValidationError("Pauli word must match the register and use I/X/Y/Z.")
            sites = tuple((q, ch) for q, ch in enumerate(label) if ch != "I")
        else:
            sites = []
            for q, ch in label.items():
                q = integer(q, "Pauli wire", 0)
                if q >= n_qubits or ch not in _PAULI_MATS:
                    raise ValidationError("Invalid Pauli site or label.")
                if ch != "I":
                    sites.append((q, ch))
            sites = tuple(sorted(sites))
        if not np.isfinite(coeff):
            raise ValidationError("Pauli term coefficient must be finite.")
        if sites not in merged:
            resident += 256 + 96 * len(sites)
            if resident > budget:
                raise ResourceError("Pauli sum metadata exceeds the memory budget.")
        total = merged.get(sites, 0j) + coeff
        if not np.isfinite(total):
            raise ValidationError("Merged Pauli term coefficient must be finite.")
        merged[sites] = total
    if not merged:
        raise ValidationError("from_pauli_sum requires at least one Pauli term.")
    return [(c, sites) for sites, c in merged.items() if c] or [(0j, ())], resident


def _interval_mpo(n, terms, budget, metadata):
    """Exact finite-state MPO with one live channel per intersected term span."""
    starts, ends = {}, {}
    for t, (coeff, sites) in enumerate(terms):
        # A constant is an on-site identity term at site zero.
        support = sites or ((0, "I"),)
        starts.setdefault(support[0][0], []).append((t, coeff, dict(support)))
        ends.setdefault(support[-1][0], []).append(t)
    active, left, elements = 0, 1, 0
    for q in range(n):
        active += len(starts.get(q, ())) - len(ends.get(q, ()))
        right = 1 if q == n - 1 else active + 2
        elements += 4 * left * right
        left = right
    raw_elements = 4 * (2 * len(terms) + max(0, n - 2) * len(terms) ** 2)
    # Prefer the span construction only when it avoids the larger direct
    # sum; otherwise retain the compact scale-bucket QR/SVD route.
    if elements >= raw_elements:
        return None
    if metadata + 512 * n + 32 * elements > budget:
        return None
    running = {}
    left_keys = (-1,)  # pending branch; -2 is the completed branch
    cores = []
    for q in range(n):
        new = starts.get(q, ())
        ending = set(ends.get(q, ()))
        for t, coeff, support in new:
            running[t] = (coeff, support)
        right_keys = (-2,) if q == n - 1 else (-2, -1, *(t for t in running if t not in ending))
        ri = {t: i for i, t in enumerate(right_keys)}
        li = {t: i for i, t in enumerate(left_keys)}
        core = np.zeros((len(li), 2, 2, len(ri)), dtype=np.complex128)
        for branch in (-2, -1):
            if branch in li and branch in ri:
                core[li[branch], :, :, ri[branch]] = _PAULI_MATS["I"]
        for t, (coeff, support) in running.items():
            first = t not in li
            src = -1 if first else t
            dst = -2 if t in ending else t
            core[li[src], :, :, ri[dst]] += (coeff if first else 1) * _PAULI_MATS[
                support.get(q, "I")
            ]
        cores.append(core)
        for t in ending:
            del running[t]
        left_keys = right_keys
    return cores


class TensorTrainOperator:
    """Matrix Product Operator (MPO) representation with cores (chi_left, 2, 2, chi_right)."""

    def __init__(self, cores: Sequence[np.ndarray]) -> None:
        if not cores:
            raise ValidationError("TensorTrainOperator requires at least one core.")

        validated: list[np.ndarray] = []
        for idx, core in enumerate(cores):
            arr = np.asarray(core)
            if arr.ndim != 4:
                raise ValidationError(
                    f"MPO core {idx} must be 4-dimensional (chi_left, d_out, d_in, "
                    f"chi_right), got ndim={arr.ndim}."
                )
            if not np.issubdtype(arr.dtype, np.number):
                raise ValidationError(f"MPO core {idx} must have a numeric dtype, got {arr.dtype}.")
            if any(dim < 1 for dim in arr.shape):
                raise ValidationError(
                    f"MPO core {idx} dimensions must all be >= 1, got shape {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValidationError(f"MPO core {idx} must contain only finite values.")
            if arr.shape[1] != arr.shape[2]:
                raise ValidationError(
                    f"MPO core {idx} physical dimensions must match, got "
                    f"{arr.shape[1]} vs {arr.shape[2]}."
                )
            if idx == 0 and arr.shape[0] != 1:
                raise ValidationError(
                    f"First MPO core must have chi_left == 1, got {arr.shape[0]}."
                )
            if idx == len(cores) - 1 and arr.shape[3] != 1:
                raise ValidationError(
                    f"Last MPO core must have chi_right == 1, got {arr.shape[3]}."
                )
            if idx > 0 and validated[-1].shape[3] != arr.shape[0]:
                raise ValidationError(
                    f"Bond dimension mismatch between MPO site {idx - 1} ("
                    f"{validated[-1].shape[3]}) and site {idx} ({arr.shape[0]})."
                )
            validated.append(np.ascontiguousarray(arr))

        self.cores: list[np.ndarray] = validated

    @property
    def n_sites(self) -> int:
        return len(self.cores)

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(int(self.cores[i].shape[3]) for i in range(len(self.cores) - 1))

    @property
    def max_bond_dim(self) -> int:
        return max(self.bond_dims, default=1)

    @property
    def phys_dims(self) -> tuple[int, ...]:
        return tuple(int(c.shape[1]) for c in self.cores)

    def to_dense(self) -> np.ndarray:
        """Expand the MPO into a dense (2^n, 2^n) matrix (intended for small n)."""
        n = self.n_sites
        mat = self.cores[0][0]  # (d_out, d_in, chi_1)
        dim_out = mat.shape[0]
        dim_in = mat.shape[1]
        for idx in range(1, n):
            core = self.cores[idx]  # (chi_l, d_o, d_i, chi_r)
            chi_l, d_o, d_i, chi_r = core.shape
            tmp = (
                mat.reshape(dim_out * dim_in, chi_l) @ core.reshape(chi_l, d_o * d_i * chi_r)
            ).reshape(dim_out, dim_in, d_o, d_i, chi_r)
            tmp = np.transpose(tmp, (0, 2, 1, 3, 4))
            dim_out *= d_o
            dim_in *= d_i
            mat = np.ascontiguousarray(tmp).reshape(dim_out, dim_in, chi_r)
        return mat[:, :, 0]

    def apply_src(
        self,
        mps: TensorTrainState,
        *,
        max_bond_dim: int,
        oversampling: int | None = None,
        final_round: bool = True,
        cutoff: float = 0.0,
        seed: int | None = None,
    ) -> TensorTrainState:
        """Apply this MPO to an MPS via Successive Randomized Compression (SRC)."""
        return mpo_mps_src_contract(
            self,
            mps,
            max_bond_dim=max_bond_dim,
            oversampling=oversampling,
            final_round=final_round,
            cutoff=cutoff,
            seed=seed,
        )

    @classmethod
    def from_pauli_sum(
        cls,
        n_qubits: int,
        terms: Any,
        *,
        max_memory_mb: float | None = None,
    ) -> TensorTrainOperator:
        """Construct an MPO from Pauli terms with memory-aware span routing.

        Sparse local interactions keep a small finite-state bond; dense
        overlaps fall back to the scale-separated numerical compression.
        """
        from ..compute.kernel import resolve_memory_budget_bytes

        n = integer(n_qubits, "n_qubits", 1)
        budget = resolve_memory_budget_bytes(max_memory_mb)
        if 512 * n > budget:
            raise ResourceError("MPO register storage exceeds the memory budget.")
        parsed, metadata = _parse_pauli_terms(n, terms, budget - 512 * n)

        if n == 1:
            core = np.zeros((1, 2, 2, 1), dtype=np.complex128)
            for coeff, sites in parsed:
                core[0, :, :, 0] += coeff * _PAULI_MATS[sites[0][1] if sites else "I"]
            return cls([core])

        def _build_bucket_cores(bucket) -> list[np.ndarray]:
            m = len(bucket)
            scale = max((abs(c) for c, _ in bucket), default=0.0)
            words = [(coeff, dict(sites)) for coeff, sites in bucket]
            b_cores: list[np.ndarray] = []
            c0 = np.zeros((1, 2, 2, m), dtype=np.complex128)
            for k, (coeff, sites) in enumerate(words):
                c0[0, :, :, k] = (coeff / scale if scale > 0 else coeff) * _PAULI_MATS[
                    sites.get(0, "I")
                ]
            b_cores.append(c0)

            for site in range(1, n - 1):
                ci = np.zeros((m, 2, 2, m), dtype=np.complex128)
                for k, (_, sites) in enumerate(words):
                    ci[k, :, :, k] = _PAULI_MATS[sites.get(site, "I")]
                b_cores.append(ci)

            cl = np.zeros((m, 2, 2, 1), dtype=np.complex128)
            for k, (_, sites) in enumerate(words):
                cl[k, :, :, 0] = _PAULI_MATS[sites.get(n - 1, "I")]
            b_cores.append(cl)

            if m > 1:
                b_cores = _compress_mpo_cores(b_cores, rel_cutoff=1e-14)
            if scale > 0.0:
                b_cores[0] = b_cores[0] * scale
            return b_cores

        # Partition terms into narrow dynamic-range scale buckets (ratio <= 1e3)
        # so relative SVD compression within each bucket never annihilates smaller-scale terms.
        ordered = sorted(parsed, key=lambda item: abs(item[0]), reverse=True)
        buckets = []
        bucket_max = 0.0
        for item in ordered:
            mag = abs(item[0])
            if not buckets or (bucket_max > 0.0 and mag < bucket_max * 1e-3):
                buckets.append([item])
                bucket_max = mag
            else:
                buckets[-1].append(item)

        # Preserve scale separation while admitting each bucket against the
        # actual persistent cores and current construction workspace.
        bucket_mpos = []
        resident = metadata
        for bucket in buckets:
            cores = _interval_mpo(n, bucket, budget, resident)
            if cores is None:
                m = len(bucket)
                raw = 64 * (2 * m + max(0, n - 2) * m * m)
                if resident + 512 * n + 5 * raw > budget:
                    raise ResourceError("Pauli MPO construction and compression exceed memory.")
                cores = _build_bucket_cores(bucket)
            resident += sum(c.nbytes + 256 for c in cores)
            bucket_mpos.append(cores)
        if len(bucket_mpos) == 1:
            return cls(bucket_mpos[0])

        # Size the exact block-diagonal direct sum from actual compressed
        # ranks, not the number of input terms.
        combined = 0
        for q in range(n):
            left = 1 if q == 0 else sum(bm[q].shape[0] for bm in bucket_mpos)
            right = 1 if q == n - 1 else sum(bm[q].shape[-1] for bm in bucket_mpos)
            combined += 64 * left * right + 256
        if resident + 2 * combined > budget:
            raise ResourceError("Combined scale-bucket MPO exceeds memory.")
        cores: list[np.ndarray] = []
        cores.append(np.concatenate([bm[0] for bm in bucket_mpos], axis=3))
        for site in range(1, n - 1):
            tot_l = sum(bm[site].shape[0] for bm in bucket_mpos)
            tot_r = sum(bm[site].shape[3] for bm in bucket_mpos)
            merged_core = np.zeros((tot_l, 2, 2, tot_r), dtype=np.complex128)
            off_l = 0
            off_r = 0
            for bm in bucket_mpos:
                c = bm[site]
                dl, _, _, dr = c.shape
                merged_core[off_l : off_l + dl, :, :, off_r : off_r + dr] = c
                off_l += dl
                off_r += dr
            cores.append(merged_core)
        cores.append(np.concatenate([bm[-1] for bm in bucket_mpos], axis=0))
        return cls(cores)


def tt_from_dense(
    statevector: np.ndarray,
    *,
    max_bond_dim: int | None = None,
    cutoff: float = 1e-12,
) -> TensorTrainState:
    """Convert a dense 2^n statevector into a TensorTrainState via sequential TT-SVD."""
    arr = np.asarray(statevector)
    if arr.ndim == 0:
        raise ValidationError("statevector must have at least 1 dimension.")
    if arr.ndim > 1:
        if any(d != 2 for d in arr.shape):
            raise ValidationError(
                f"Multi-dimensional statevector must have all axes of size 2, got {arr.shape}."
            )
        n_sites = arr.ndim
        flat = arr.reshape(-1)
    else:
        size = int(arr.shape[0])
        if size < 2 or (size & (size - 1)) != 0:
            raise ValidationError(f"1D statevector length must be a power of 2 >= 2, got {size}.")
        n_sites = size.bit_length() - 1
        flat = arr

    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValidationError("max_bond_dim must be >= 1 when specified.")
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValidationError("cutoff must be finite and non-negative.")
    if not np.issubdtype(flat.dtype, np.number) or not np.all(np.isfinite(flat)):
        raise ValidationError("statevector must contain only finite numeric values.")

    if n_sites == 1:
        return TensorTrainState([flat.reshape(1, 2, 1).copy()], truncation_error=0.0)

    dt = _work_dtype(flat.dtype)
    cores: list[np.ndarray] = []
    rem = np.ascontiguousarray(flat, dtype=dt).reshape(2, 1 << (n_sites - 1))
    chi_left = 1
    trunc_err_sq = 0.0

    for site in range(n_sites - 1):
        u_trunc, next_mat, trunc_err = _tt_svd_step_left(
            rem,
            max_rank=max_bond_dim,
            cutoff=cutoff,
        )
        trunc_err_sq += trunc_err * trunc_err
        chi_right = int(u_trunc.shape[1])
        cores.append(u_trunc.reshape(chi_left, 2, chi_right))
        chi_left = chi_right
        if site < n_sites - 2:
            rem = next_mat.reshape(chi_left * 2, -1)
        else:
            cores.append(next_mat.reshape(chi_left, 2, 1))

    return TensorTrainState(cores, truncation_error=math.sqrt(trunc_err_sq))


def tt_to_dense(tt: TensorTrainState) -> np.ndarray:
    """Contract a TensorTrainState into a 1D dense statevector of length prod(phys_dims)."""
    if not isinstance(tt, TensorTrainState):
        raise ValidationError("tt must be a TensorTrainState.")
    vec = tt.cores[0][0]  # (d_0, chi_1)
    for core in tt.cores[1:]:
        # vec: (D_prev, chi_l), core: (chi_l, d_i, chi_r)
        chi_l, d_i, chi_r = core.shape
        vec = (vec @ core.reshape(chi_l, d_i * chi_r)).reshape(-1, chi_r)
    return vec[:, 0]


def tt_eval(
    tt: TensorTrainState,
    indices: Sequence[int] | Sequence[Sequence[int]] | np.ndarray,
) -> Any:
    """Evaluate a TensorTrainState at a single multi-index or a batch of multi-indices.

    Uses L2-cache-tiled grouped BLAS GEMMs across the batch dimension without
    materializing (batch, chi_l, chi_r) intermediate buffers.
    """
    if not isinstance(tt, TensorTrainState):
        raise ValidationError("tt_eval requires a TensorTrainState.")
    idx = np.asarray(indices)
    if idx.ndim not in (1, 2):
        raise ValidationError(
            f"indices must be 1D (n_sites,) or 2D (batch, n_sites), got ndim={idx.ndim}."
        )
    if not np.issubdtype(idx.dtype, np.integer) or idx.dtype == np.bool_:
        raise ValidationError(f"indices must have an integer dtype, got {idx.dtype}.")

    n = tt.n_sites
    phys = tt.phys_dims
    is_single = idx.ndim == 1
    if is_single:
        if idx.shape[0] != n:
            raise ValidationError(f"Index length {idx.shape[0]} does not match n_sites={n}.")
        for i in range(n):
            val_i = int(idx[i])
            if val_i < 0 or val_i >= phys[i]:
                raise ValidationError(f"Index {val_i} at site {i} out of range [0, {phys[i] - 1}].")
        v = tt.cores[0][0, int(idx[0]), :]
        for i in range(1, n):
            v = v @ tt.cores[i][:, int(idx[i]), :]
        scalar = v[0]
        return complex(scalar) if np.issubdtype(tt.dtype, np.complexfloating) else float(scalar)

    batch_size, n_cols = idx.shape
    if n_cols != n:
        raise ValidationError(f"Index width {n_cols} does not match n_sites={n}.")
    dtype = tt.dtype
    if batch_size == 0:
        return np.empty((0,), dtype=dtype)

    if np.any(idx < 0):
        raise ValidationError("indices must be non-negative.")
    if len(set(phys)) == 1:
        if np.any(idx >= phys[0]):
            raise ValidationError(f"indices out of range [0, {phys[0] - 1}].")
    else:
        for i, d_i in enumerate(phys):
            if np.any(idx[:, i] >= d_i):
                raise ValidationError(f"indices at site {i} out of range [0, {d_i - 1}].")

    if n == 1:
        return np.ascontiguousarray(tt.cores[0][0, idx[:, 0], 0], dtype=dtype)

    # Pre-extract contiguous (chi_l, chi_r) slices per physical index at each site
    core_slices: list[tuple[np.ndarray, ...]] = [
        tuple(np.ascontiguousarray(c[:, s, :], dtype=dtype) for s in range(c.shape[1]))
        for c in tt.cores[1:]
    ]
    c0 = np.ascontiguousarray(tt.cores[0][0], dtype=dtype)  # (d_0, chi_1)

    out = np.empty(batch_size, dtype=dtype)
    # Process in cache-friendly chunks to keep working buffers in L2 and avoid BLAS thread thrashing
    chunk_size = 64
    for start in range(0, batch_size, chunk_size):
        end = min(start + chunk_size, batch_size)
        sub_idx = idx[start:end]
        m_chunk = end - start
        v = np.ascontiguousarray(c0[sub_idx[:, 0]])  # (m_chunk, chi_1)
        for site_offset, slices in enumerate(core_slices):
            col = sub_idx[:, site_offset + 1]
            d_i = len(slices)
            cr = slices[0].shape[1]
            nxt = np.empty((m_chunk, cr), dtype=dtype)
            if d_i == 2:
                mask0 = col == 0
                if np.any(mask0):
                    nxt[mask0] = v[mask0] @ slices[0]
                mask1 = ~mask0
                if np.any(mask1):
                    nxt[mask1] = v[mask1] @ slices[1]
            else:
                for s, mat in enumerate(slices):
                    mask = col == s
                    if np.any(mask):
                        nxt[mask] = v[mask] @ mat
            v = nxt
        out[start:end] = v[:, 0]
    return out


def tt_inner(tt_a: TensorTrainState, tt_b: TensorTrainState) -> complex:
    """Compute <tt_a | tt_b> in O(n * chi^3) without expanding to dense statevectors."""
    if not isinstance(tt_a, TensorTrainState) or not isinstance(tt_b, TensorTrainState):
        raise ValidationError("tt_inner requires two TensorTrainState instances.")
    if tt_a.n_sites != tt_b.n_sites:
        raise ValidationError(f"Site count mismatch in tt_inner: {tt_a.n_sites} vs {tt_b.n_sites}.")
    if tt_a.phys_dims != tt_b.phys_dims:
        raise ValidationError(
            f"Physical dimension mismatch in tt_inner: {tt_a.phys_dims} vs {tt_b.phys_dims}."
        )

    dtype = np.result_type(tt_a.dtype, tt_b.dtype)
    if dtype == np.complex128 and all(d == 2 for d in tt_a.phys_dims):
        c_ov = _get_cpu_kernel("mps_overlap")
        if c_ov is not None:
            cores_a = [np.ascontiguousarray(c, dtype=np.complex128) for c in tt_a.cores]
            cores_b = [np.ascontiguousarray(c, dtype=np.complex128) for c in tt_b.cores]
            return complex(c_ov(cores_a, cores_b))

    is_complex = bool(np.issubdtype(dtype, np.complexfloating))
    env = np.ones((1, 1), dtype=dtype)  # (a_l, b_l)
    for core_a, core_b in zip(tt_a.cores, tt_b.cores, strict=False):
        ca = core_a if core_a.flags.c_contiguous else np.ascontiguousarray(core_a)
        cb = core_b if core_b.flags.c_contiguous else np.ascontiguousarray(core_b)
        a_l, d, a_r = ca.shape
        b_l, _, b_r = cb.shape
        # (a_l, b_l) @ (b_l, d * b_r) -> (a_l * d, b_r)
        tmp = (env @ cb.reshape(b_l, d * b_r)).reshape(a_l * d, b_r)
        # (a_r, a_l * d) @ (a_l * d, b_r) -> (a_r, b_r)
        ca_mat = ca.reshape(a_l * d, a_r)
        env = (ca_mat.conj().T if is_complex else ca_mat.T) @ tmp
    return complex(env[0, 0])


def tt_add(tt_a: TensorTrainState, tt_b: TensorTrainState) -> TensorTrainState:
    """Exact MPS addition |psi_a> + |psi_b> via direct-sum core concatenation."""
    if not isinstance(tt_a, TensorTrainState) or not isinstance(tt_b, TensorTrainState):
        raise ValidationError("tt_add requires two TensorTrainState instances.")
    if tt_a.n_sites != tt_b.n_sites:
        raise ValidationError(f"Site count mismatch in tt_add: {tt_a.n_sites} vs {tt_b.n_sites}.")
    if tt_a.phys_dims != tt_b.phys_dims:
        raise ValidationError(
            f"Physical dimension mismatch in tt_add: {tt_a.phys_dims} vs {tt_b.phys_dims}."
        )

    n = tt_a.n_sites
    dtype = np.result_type(tt_a.dtype, tt_b.dtype)
    if n == 1:
        core = tt_a.cores[0].astype(dtype, copy=False) + tt_b.cores[0].astype(dtype, copy=False)
        return TensorTrainState([core])

    cores: list[np.ndarray] = []
    for idx, (ca, cb) in enumerate(zip(tt_a.cores, tt_b.cores, strict=False)):
        a_arr = ca.astype(dtype, copy=False)
        b_arr = cb.astype(dtype, copy=False)
        if idx == 0:
            cores.append(np.concatenate([a_arr, b_arr], axis=2))
        elif idx == n - 1:
            cores.append(np.concatenate([a_arr, b_arr], axis=0))
        else:
            la, d, ra = a_arr.shape
            lb, _, rb = b_arr.shape
            out = np.zeros((la + lb, d, ra + rb), dtype=dtype)
            out[:la, :, :ra] = a_arr
            out[la:, :, ra:] = b_arr
            cores.append(out)
    return TensorTrainState(cores)


def tt_hadamard(
    tt_a: TensorTrainState,
    tt_b: TensorTrainState,
    *,
    max_bond_dim: int | None = None,
    cutoff: float | None = None,
) -> TensorTrainState:
    """Elementwise (Hadamard) product of two TensorTrainState instances."""
    if not isinstance(tt_a, TensorTrainState) or not isinstance(tt_b, TensorTrainState):
        raise ValidationError("tt_hadamard requires two TensorTrainState instances.")
    if tt_a.n_sites != tt_b.n_sites:
        raise ValidationError(
            f"Site count mismatch in tt_hadamard: {tt_a.n_sites} vs {tt_b.n_sites}."
        )
    if tt_a.phys_dims != tt_b.phys_dims:
        raise ValidationError(
            f"Physical dimension mismatch in tt_hadamard: {tt_a.phys_dims} vs {tt_b.phys_dims}."
        )
    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValidationError("max_bond_dim must be >= 1 when specified.")
    if cutoff is not None and (not math.isfinite(cutoff) or cutoff < 0):
        raise ValidationError("cutoff must be finite and non-negative.")

    cores: list[np.ndarray] = []
    for ca, cb in zip(tt_a.cores, tt_b.cores, strict=False):
        a_l, d, a_r = ca.shape
        b_l, _, b_r = cb.shape
        # (a_l, 1, d, a_r, 1) * (1, b_l, d, 1, b_r) -> (a_l * b_l, d, a_r * b_r)
        prod = ca[:, None, :, :, None] * cb[None, :, :, None, :]
        cores.append(prod.reshape(a_l * b_l, d, a_r * b_r))
    out = TensorTrainState(cores)
    if max_bond_dim is not None or cutoff is not None:
        return tt_compress(
            out,
            max_bond_dim=max_bond_dim,
            cutoff=0.0 if cutoff is None else cutoff,
        )
    return out


def tt_canonicalize(
    tt: TensorTrainState,
    *,
    center: int = 0,
) -> TensorTrainState:
    """Bring an MPS into mixed-canonical form with orthogonality center at `center`."""
    if not isinstance(tt, TensorTrainState):
        raise ValidationError("tt_canonicalize requires a TensorTrainState.")
    n = tt.n_sites
    c_idx = center + n if center < 0 else center
    if c_idx < 0 or c_idx >= n:
        raise ValidationError(f"center {center} out of range [0, {n - 1}].")
    if n == 1:
        return TensorTrainState([tt.cores[0].copy()], truncation_error=tt.truncation_error)

    cores = [c if c.flags.c_contiguous else np.ascontiguousarray(c) for c in tt.cores]

    # Left-to-right QR sweep up to center
    for i in range(c_idx):
        ci = cores[i]
        chi_l, d, chi_r = ci.shape
        q, r = _fast_qr(ci.reshape(chi_l * d, chi_r), overwrite_a=(i > 0))
        k = q.shape[1]
        cores[i] = np.ascontiguousarray(q).reshape(chi_l, d, k)
        c_next = cores[i + 1]
        _, d_n, chi_rn = c_next.shape
        cores[i + 1] = (r @ c_next.reshape(chi_r, d_n * chi_rn)).reshape(k, d_n, chi_rn)

    # Right-to-left LQ sweep (via QR on transpose) down to center
    for i in range(n - 1, c_idx, -1):
        ci = cores[i]
        chi_l, d, chi_r = ci.shape
        q_t, r_t = _fast_qr(np.ascontiguousarray(ci.reshape(chi_l, d * chi_r).T), overwrite_a=True)
        k = q_t.shape[1]
        cores[i] = np.ascontiguousarray(q_t.T).reshape(k, d, chi_r)
        l_mat = r_t.T  # (chi_l, k)
        c_prev = cores[i - 1]
        prev_l, prev_d, _ = c_prev.shape
        cores[i - 1] = (c_prev.reshape(prev_l * prev_d, chi_l) @ l_mat).reshape(prev_l, prev_d, k)

    return TensorTrainState(cores, truncation_error=tt.truncation_error)


def tt_apply_two_qubit_gate(
    tt: TensorTrainState,
    site: int,
    gate: np.ndarray,
    *,
    max_bond_dim: int | None = None,
    cutoff: float = 1e-12,
) -> TensorTrainState:
    """Apply a two-site gate on adjacent sites (site, site + 1) using BLAS matmul + SVD."""
    if not isinstance(tt, TensorTrainState):
        raise ValidationError("tt_apply_two_qubit_gate requires a TensorTrainState.")
    n = tt.n_sites
    if site < 0 or site >= n - 1:
        raise ValidationError(f"site {site} out of range [0, {n - 2}] for two-qubit gate.")
    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValidationError("max_bond_dim must be >= 1 when specified.")
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValidationError("cutoff must be finite and non-negative.")

    a = tt.cores[site]
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    b = tt.cores[site + 1]
    if not b.flags.c_contiguous:
        b = np.ascontiguousarray(b)
    chi_l, d1, chi_m = a.shape
    _, d2, chi_r = b.shape
    d12 = d1 * d2

    g_arr = np.asarray(gate)
    if g_arr.shape == (d1, d2, d1, d2):
        g_mat = np.ascontiguousarray(g_arr).reshape(d12, d12)
    elif g_arr.shape == (d12, d12):
        g_mat = np.ascontiguousarray(g_arr)
    else:
        raise ValidationError(
            f"Two-site gate must have shape ({d12}, {d12}) or ({d1}, {d2}, {d1}, {d2}"
            f"), got {g_arr.shape}."
        )

    theta_2d: np.ndarray | None = None
    if d1 == 2 and d2 == 2 and np.result_type(a.dtype, b.dtype, g_mat.dtype) == np.complex128:
        c_2q = _get_cpu_kernel("mps_contract_2q_gate")
        if c_2q is not None:
            out_2d = np.empty((2 * chi_l, 2 * chi_r), dtype=np.complex128)
            c_2q(
                np.ascontiguousarray(a, dtype=np.complex128),
                np.ascontiguousarray(b, dtype=np.complex128),
                np.ascontiguousarray(g_mat, dtype=np.complex128),
                out_2d,
                True,
            )
            theta_2d = out_2d
    if theta_2d is None:
        theta = (a.reshape(chi_l * d1, chi_m) @ b.reshape(chi_m, d2 * chi_r)).reshape(
            chi_l, d12, chi_r
        )
        theta_2d = np.matmul(g_mat, theta).reshape(chi_l * d1, d2 * chi_r)

    u_trunc, s_trunc, vh_trunc, trunc_err = _svd_truncate_matrix(
        theta_2d,
        max_rank=max_bond_dim,
        cutoff=cutoff,
        overwrite_a=True,
    )
    keep = int(s_trunc.shape[0])
    new_a = u_trunc.reshape(chi_l, d1, keep)
    new_b = (s_trunc[:, None] * vh_trunc).reshape(keep, d2, chi_r)

    new_cores = list(tt.cores)
    new_cores[site] = new_a
    new_cores[site + 1] = new_b
    total_err = math.hypot(tt.truncation_error, trunc_err)
    return TensorTrainState(new_cores, truncation_error=total_err)


def tt_compress(
    tt: TensorTrainState,
    *,
    max_bond_dim: int | None = None,
    cutoff: float = 1e-12,
    method: str = "svd",
    oversampling: int = 8,
    seed: int | None = None,
) -> TensorTrainState:
    """Compress an MPS via left-to-right QR canonicalization and right-to-left SVD truncation.

    Supports exact reduced SVD (`method="svd"` or `"exact"`) and Halko-Martinsson-Tropp
    randomized SVD (`method="randomized"`) for large bond dimensions.
    """
    if not isinstance(tt, TensorTrainState):
        raise ValidationError("tt_compress requires a TensorTrainState.")
    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValidationError("max_bond_dim must be >= 1 when specified.")
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValidationError("cutoff must be finite and non-negative.")
    if method not in ("svd", "exact", "randomized"):
        raise ValidationError(f"method must be 'svd', 'exact', or 'randomized', got {method!r}.")

    n = tt.n_sites
    if n == 1:
        return TensorTrainState([tt.cores[0].copy()], truncation_error=0.0)

    cores = [c if c.flags.c_contiguous else np.ascontiguousarray(c) for c in tt.cores]

    # Left-to-right QR sweep brings orthogonality center to site n - 1.
    for i in range(n - 1):
        ci = cores[i]
        chi_l, d, chi_r = ci.shape
        q, r = _fast_qr(ci.reshape(chi_l * d, chi_r), overwrite_a=(i > 0))
        k = q.shape[1]
        cores[i] = np.ascontiguousarray(q).reshape(chi_l, d, k)
        c_next = cores[i + 1]
        _, d_n, chi_rn = c_next.shape
        cores[i + 1] = (r @ c_next.reshape(chi_r, d_n * chi_rn)).reshape(k, d_n, chi_rn)

    rng = np.random.default_rng(seed) if method == "randomized" else None

    # Right-to-left SVD truncation sweep across exact Schmidt spectra.
    trunc_err_sq = 0.0
    for i in range(n - 1, 0, -1):
        ci = cores[i]
        chi_l, d_i, chi_r = ci.shape
        u_trunc, s_trunc, vh_trunc, trunc_err = _svd_truncate_matrix(
            ci.reshape(chi_l, d_i * chi_r),
            max_rank=max_bond_dim,
            cutoff=cutoff,
            method=method,
            oversampling=oversampling,
            rng=rng,
            overwrite_a=True,
        )
        trunc_err_sq += trunc_err * trunc_err
        keep = int(s_trunc.shape[0])
        cores[i] = vh_trunc.reshape(keep, d_i, chi_r)
        c_prev = cores[i - 1]
        prev_l, prev_d, prev_r = c_prev.shape
        cores[i - 1] = (c_prev.reshape(prev_l * prev_d, prev_r) @ (u_trunc * s_trunc)).reshape(
            prev_l, prev_d, keep
        )

    return TensorTrainState(cores, truncation_error=math.sqrt(trunc_err_sq))


def tt_apply_mpo(
    mpo: TensorTrainOperator,
    tt: TensorTrainState,
    *,
    max_bond_dim: int | None = None,
    cutoff: float | None = None,
) -> TensorTrainState:
    """Apply an MPO operator to an MPS state, returning a new TensorTrainState."""
    if not isinstance(mpo, TensorTrainOperator) or not isinstance(tt, TensorTrainState):
        raise ValidationError("tt_apply_mpo requires a TensorTrainOperator and a TensorTrainState.")
    if mpo.n_sites != tt.n_sites:
        raise ValidationError(
            f"Site count mismatch in tt_apply_mpo: {mpo.n_sites} vs {tt.n_sites}."
        )
    if mpo.phys_dims != tt.phys_dims:
        raise ValidationError(
            f"Physical dimension mismatch in tt_apply_mpo: {mpo.phys_dims} vs {tt.phys_dims}."
        )
    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValidationError("max_bond_dim must be >= 1 when specified.")
    if cutoff is not None and (not math.isfinite(cutoff) or cutoff < 0):
        raise ValidationError("cutoff must be finite and non-negative.")

    out_dtype = np.result_type(tt.dtype, *(c.dtype for c in mpo.cores))
    new_cores: list[np.ndarray] = []
    for w_core, a_core in zip(mpo.cores, tt.cores, strict=False):
        # w_core: (w_l, d_out, d_in, w_r), a_core: (a_l, d_in, a_r)
        w_l, d_out, d_in, w_r = w_core.shape
        if w_l == 1 and w_r == 1:
            # Fast-path for bond-1 MPO cores: broadcasted matmul without 5D transpose
            new_cores.append(np.matmul(w_core[0, :, :, 0], a_core))
        elif d_in <= 4:
            # Direct accumulation into final C-contiguous layout avoids 5D transpose copies
            a_l, _, a_r = a_core.shape
            buf = np.empty((w_l, a_l, d_out, w_r, a_r), dtype=out_dtype)
            np.multiply(
                w_core[:, None, :, 0, :, None],
                a_core[:, 0, :][None, :, None, None, :],
                out=buf,
            )
            for s in range(1, d_in):
                buf += w_core[:, None, :, s, :, None] * a_core[:, s, :][None, :, None, None, :]
            new_cores.append(buf.reshape(w_l * a_l, d_out, w_r * a_r))
        else:
            a_l, _, a_r = a_core.shape
            w_mat = np.transpose(w_core, (0, 1, 3, 2)).reshape(w_l * d_out * w_r, d_in)
            a_mat = np.transpose(a_core, (1, 0, 2)).reshape(d_in, a_l * a_r)
            contracted = (w_mat @ a_mat).reshape(w_l, d_out, w_r, a_l, a_r)
            new_cores.append(
                np.ascontiguousarray(np.transpose(contracted, (0, 3, 1, 2, 4))).reshape(
                    w_l * a_l, d_out, w_r * a_r
                )
            )
    out = TensorTrainState(new_cores)
    if max_bond_dim is not None or cutoff is not None:
        return tt_compress(
            out,
            max_bond_dim=max_bond_dim,
            cutoff=0.0 if cutoff is None else cutoff,
        )
    return out


def tt_expectation(
    tt: TensorTrainState,
    mpo: TensorTrainOperator,
    *,
    max_bond_dim: int | None = None,
    cutoff: float | None = None,
) -> complex:
    """Compute <psi | H_MPO | psi> in O(n * chi^3) without expanding the 2^n statevector."""
    if not isinstance(tt, TensorTrainState) or not isinstance(mpo, TensorTrainOperator):
        raise ValidationError(
            "tt_expectation requires a TensorTrainState and a TensorTrainOperator."
        )
    if tt.n_sites != mpo.n_sites:
        raise ValidationError(
            f"Site count mismatch in tt_expectation: {tt.n_sites} vs {mpo.n_sites}."
        )
    if tt.phys_dims != mpo.phys_dims:
        raise ValidationError(
            f"Physical dimension mismatch in tt_expectation: {tt.phys_dims} vs {mpo.phys_dims}."
        )
    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValidationError("max_bond_dim must be >= 1 when specified.")
    if cutoff is not None and (not math.isfinite(cutoff) or cutoff < 0):
        raise ValidationError("cutoff must be finite and non-negative.")

    if max_bond_dim is not None or cutoff is not None:
        tt = tt_compress(
            tt,
            max_bond_dim=max_bond_dim,
            cutoff=0.0 if cutoff is None else cutoff,
        )

    dtype = np.result_type(tt.dtype, *(c.dtype for c in mpo.cores))
    is_complex = bool(np.issubdtype(dtype, np.complexfloating))

    # Fast-path for product (bond-1) MPOs: 2D environment, pure BLAS matmul, zero 4D transposes
    if mpo.max_bond_dim == 1:
        env2 = np.ones((1, 1), dtype=dtype)  # (bra_l, ket_l)
        for a_core, w_core in zip(tt.cores, mpo.cores, strict=False):
            ac = a_core if a_core.flags.c_contiguous else np.ascontiguousarray(a_core)
            chi_l, d, chi_r = ac.shape
            t1 = (env2 @ ac.reshape(chi_l, d * chi_r)).reshape(chi_l, d, chi_r)
            t2 = np.matmul(w_core[0, :, :, 0], t1).reshape(chi_l * d, chi_r)
            ac_mat = ac.reshape(chi_l * d, chi_r)
            env2 = (ac_mat.conj().T if is_complex else ac_mat.T) @ t2
        return complex(env2[0, 0])

    # General MPO contraction with optimal O(chi^3 * w * d) order and BLAS GEMM
    env = np.ones((1, 1, 1), dtype=dtype)  # (bra_l, mpo_l, ket_l)
    for a_core, w_core in zip(tt.cores, mpo.cores, strict=False):
        ac = a_core if a_core.flags.c_contiguous else np.ascontiguousarray(a_core)
        chi_l, d, chi_r = ac.shape
        mpo_l, _, _, mpo_r = w_core.shape
        # (bra_l * mpo_l, ket_l) @ (ket_l, d * ket_r) -> (bra_l, mpo_l, d, ket_r)
        t1 = (env.reshape(chi_l * mpo_l, chi_l) @ ac.reshape(chi_l, d * chi_r)).reshape(
            chi_l, mpo_l, d, chi_r
        )
        # Contract (mpo_l, d_in) with w_core (mpo_l, d_out, d_in, mpo_r)
        t1_mat = np.transpose(t1, (0, 3, 1, 2)).reshape(chi_l * chi_r, mpo_l * d)
        w_mat = np.transpose(w_core, (0, 2, 1, 3)).reshape(mpo_l * d, d * mpo_r)
        t2 = (t1_mat @ w_mat).reshape(chi_l, chi_r, d, mpo_r)
        # Contract (bra_l, d_out) with a_core.conj() -> (bra_r, mpo_r, ket_r)
        t2_mat = np.transpose(t2, (0, 2, 3, 1)).reshape(chi_l * d, mpo_r * chi_r)
        ac_mat = ac.reshape(chi_l * d, chi_r)
        env = ((ac_mat.conj().T if is_complex else ac_mat.T) @ t2_mat).reshape(chi_r, mpo_r, chi_r)
    return complex(env[0, 0, 0])


def _operator_moments(sites, operator, budget, *, qr=_fast_qr):
    """Stream <A> and ||(A-<A>) psi||² for an MPS or a local purification.

    The MPO acts on the physical leg only. Carry a reduced QR of the centered
    state instead of subtracting two potentially almost equal large moments.
    No full applied MPO, squared MPO, or statevector is retained.
    """
    if not isinstance(operator, TensorTrainOperator) or len(sites) != operator.n_sites:
        raise ValidationError("Provide an MPO on the same register as the state.")
    resident = sum(a.nbytes + 256 for a in sites) + sum(w.nbytes + 256 for w in operator.cores)
    for a, w in zip(sites, operator.cores, strict=True):
        if a.shape[1] != w.shape[1]:
            raise ValidationError("State and MPO physical dimensions must agree.")
        al, ar = a.shape[0], a.shape[-1]
        d = math.prod(a.shape[1:-1])
        bl, br = al * w.shape[0], ar * w.shape[-1]
        left, right = al + bl, ar + br
        # Include applied local core, both residual blocks, environment
        # products, and the LAPACK QR factorization workspace.
        peak = 128 * (left * d * right + left**2 + right**2 + a.size + w.size)
        if resident + peak > budget:
            raise ResourceError("MPO moments exceed the state and contraction memory budget.")

    def local(a, w):
        a = np.asarray(a, dtype=np.complex128).reshape(a.shape[0], a.shape[1], -1, a.shape[-1])
        w = np.asarray(w, dtype=np.complex128)
        b = np.einsum("uoir,aikb->uaokrb", w, a, optimize=True)
        return a.reshape(a.shape[0], -1, a.shape[-1]), b.reshape(
            w.shape[0] * a.shape[0], w.shape[1] * a.shape[2], w.shape[-1] * a.shape[-1]
        )

    def transfer(env, bra, ket):
        tmp = (env @ ket.reshape(ket.shape[0], -1)).reshape(-1, ket.shape[-1])
        return bra.reshape(-1, bra.shape[-1]).conj().T @ tmp

    norm_env = cross_env = np.ones((1, 1), dtype=np.complex128)
    for a, w in zip(sites, operator.cores, strict=True):
        x, y = local(a, w)
        norm_env = transfer(norm_env, x, x)
        cross_env = transfer(cross_env, x, y)
    norm = float(norm_env[0, 0].real)
    if not math.isfinite(norm) or norm <= 0:
        raise ValidationError("MPO moments require a finite nonzero state.")
    mean = complex(cross_env[0, 0] / norm)
    if not np.isfinite(mean):
        raise NumericalError("Non-finite MPO expectation.")

    # QR of a direct sum of A|psi> and -mean|psi>, with only one site's
    # blocks materialized. At the final boundary the branches interfere.
    carry = np.array([[-mean, 1]], dtype=np.complex128)
    for q, (a, w) in enumerate(zip(sites, operator.cores, strict=True)):
        x, y = local(a, w)
        u = (carry[:, : x.shape[0]] @ x.reshape(x.shape[0], -1)).reshape(-1, x.shape[-1])
        v = (carry[:, x.shape[0] :] @ y.reshape(y.shape[0], -1)).reshape(-1, y.shape[-1])
        if q == len(sites) - 1:
            variance = float(np.linalg.norm(u + v) ** 2 / norm)
            if not math.isfinite(variance):
                raise NumericalError("Non-finite centered MPO moment.")
            return mean, variance
        _, carry = qr(np.concatenate((u, v), axis=1))
    raise ValidationError("MPO moments require a nonempty register.")


@dataclass(frozen=True)
class DMRGResult:
    """Result of two-site DMRG ground-state optimization on a TensorTrainOperator."""

    state: TensorTrainState
    energy: float
    energy_history: tuple[float, ...]
    sweeps: int
    max_bond_dim: int
    truncation_error: float


def _dmrg_left_env(L: np.ndarray, A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Update left environment L(bra_l, w_l, ket_l) -> L_next(bra_r, w_r, ket_r) via BLAS GEMM."""
    L_c = L if L.flags.c_contiguous else np.ascontiguousarray(L)
    A_c = A if A.flags.c_contiguous else np.ascontiguousarray(A)
    bra_l, w_l, ket_l = L_c.shape
    _, p_out, p_in, w_r = W.shape
    _, _, ket_r = A_c.shape
    is_complex = bool(np.issubdtype(A_c.dtype, np.complexfloating))
    # (bra_l * w_l, ket_l) @ (ket_l, p_in * ket_r) -> (bra_l, w_l, p_in, ket_r)
    t1 = (L_c.reshape(bra_l * w_l, ket_l) @ A_c.reshape(ket_l, p_in * ket_r)).reshape(
        bra_l, w_l, p_in, ket_r
    )
    # Contract (w_l, p_in) with W(w_l, p_out, p_in, w_r)
    t1_mat = np.transpose(t1, (0, 3, 1, 2)).reshape(bra_l * ket_r, w_l * p_in)
    w_mat = np.transpose(W, (0, 2, 1, 3)).reshape(w_l * p_in, p_out * w_r)
    t2 = (t1_mat @ w_mat).reshape(bra_l, ket_r, p_out, w_r)
    # Contract (bra_l, p_out) with conj(A) -> (bra_r, w_r, ket_r)
    t2_mat = np.transpose(t2, (0, 2, 3, 1)).reshape(bra_l * p_out, w_r * ket_r)
    a_mat = A_c.reshape(bra_l * p_out, ket_r)
    return ((a_mat.conj().T if is_complex else a_mat.T) @ t2_mat).reshape(ket_r, w_r, ket_r)


def _dmrg_right_env(R: np.ndarray, B: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Update right environment R(bra_r, w_r, ket_r) -> R_next(bra_l, w_l, ket_l) via BLAS GEMM."""
    R_c = R if R.flags.c_contiguous else np.ascontiguousarray(R)
    B_c = B if B.flags.c_contiguous else np.ascontiguousarray(B)
    bra_r, w_r, ket_r = R_c.shape
    w_l, p_out, p_in, _ = W.shape
    bra_l = B_c.shape[0]
    is_complex = bool(np.issubdtype(B_c.dtype, np.complexfloating))
    # (bra_l * p_out, bra_r) @ (bra_r, w_r * ket_r) -> (bra_l, p_out, w_r, ket_r)
    b_lmat = B_c.reshape(bra_l * p_out, bra_r)
    t1 = ((b_lmat.conj() if is_complex else b_lmat) @ R_c.reshape(bra_r, w_r * ket_r)).reshape(
        bra_l, p_out, w_r, ket_r
    )
    # Contract (p_out, w_r) with W(w_l, p_out, p_in, w_r)
    t1_mat = np.transpose(t1, (0, 3, 1, 2)).reshape(bra_l * ket_r, p_out * w_r)
    w_mat = np.transpose(W, (1, 3, 0, 2)).reshape(p_out * w_r, w_l * p_in)
    t2 = (t1_mat @ w_mat).reshape(bra_l, ket_r, w_l, p_in)
    # Contract (p_in, ket_r) with B(ket_l, p_in, ket_r) -> (bra_l, w_l, ket_l)
    t2_mat = np.transpose(t2, (0, 2, 3, 1)).reshape(bra_l * w_l, p_in * ket_r)
    return (t2_mat @ B_c.reshape(bra_l, p_in * ket_r).T).reshape(bra_l, w_l, bra_l)


def _apply_two_site_heff_prepared(
    L_mat: np.ndarray,
    w1_mat: np.ndarray,
    w2_mat: np.ndarray,
    R_mat_t: np.ndarray,
    dims: tuple[int, int, int, int, int, int, int, int, int, int],
    theta: np.ndarray,
) -> np.ndarray:
    """Apply pre-transposed 2-site H_eff factors to theta via 4 contiguous BLAS GEMMs."""
    a, b, k, f, c, g, h, d, i_dim, j, e = (
        dims[0],
        dims[1],
        dims[2],
        dims[3],
        dims[4],
        dims[5],
        dims[6],
        dims[7],
        dims[8],
        dims[9],
        theta.shape[3],
    )
    th_c = theta if theta.flags.c_contiguous else np.ascontiguousarray(theta)
    # Step 1: L(a*b, k) @ theta(k, c*d*e) -> (a, b, c, d, e)
    t1 = (L_mat @ th_c.reshape(k, c * d * e)).reshape(a, b, c, d, e)
    # Step 2: Contract (b, c) with W1(b*c, f*g) -> (a, d, e, f, g)
    t1_mat = np.transpose(t1, (0, 3, 4, 1, 2)).reshape(a * d * e, b * c)
    t2 = (t1_mat @ w1_mat).reshape(a, d, e, f, g)
    # Step 3: Contract (g, d) with W2(g*d, h*i) -> (a, f, e, h, i)
    t2_mat = np.transpose(t2, (0, 3, 2, 4, 1)).reshape(a * f * e, g * d)
    t3 = (t2_mat @ w2_mat).reshape(a, f, e, h, i_dim)
    # Step 4: Contract (i, e) with R^T(i*e, j) -> (a, f, h, j)
    t3_mat = np.transpose(t3, (0, 1, 3, 4, 2)).reshape(a * f * h, i_dim * e)
    return (t3_mat @ R_mat_t).reshape(a, f, h, j)


def _apply_two_site_heff(
    L: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """Apply 2-site effective Hamiltonian to theta(chi_l, d1, d2, chi_r) via C99 OpenMP or BLAS."""
    c_fn = _get_cpu_kernel("mps_mpo_heff_matvec")
    if c_fn is not None and max(theta.shape[0], theta.shape[3]) <= 24:
        l_c = np.ascontiguousarray(L, dtype=np.complex128)
        w1_c = np.ascontiguousarray(W1, dtype=np.complex128)
        w2_c = np.ascontiguousarray(W2, dtype=np.complex128)
        r_c = np.ascontiguousarray(R, dtype=np.complex128)
        th_c = np.ascontiguousarray(theta, dtype=np.complex128)
        out = np.empty_like(th_c)
        c_fn(l_c, w1_c, w2_c, r_c, th_c, out)
        return out
    L_c = L if L.flags.c_contiguous else np.ascontiguousarray(L)
    R_c = R if R.flags.c_contiguous else np.ascontiguousarray(R)
    a, b, k = L_c.shape
    _, f, c, g = W1.shape
    _, h, d, i_dim = W2.shape
    j, _, e = R_c.shape
    w1_mat = np.ascontiguousarray(np.transpose(W1, (0, 2, 1, 3))).reshape(b * c, f * g)
    w2_mat = np.ascontiguousarray(np.transpose(W2, (0, 2, 1, 3))).reshape(g * d, h * i_dim)
    r_mat_t = np.ascontiguousarray(R_c.reshape(j, i_dim * e).T)
    return _apply_two_site_heff_prepared(
        L_c.reshape(a * b, k),
        w1_mat,
        w2_mat,
        r_mat_t,
        (a, b, k, f, c, g, h, d, i_dim, j),
        theta,
    )


def _build_dense_two_site_heff(
    L: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    """Build dense 2-site H_eff matrix via 3 contiguous BLAS GEMMs (zero einsum)."""
    L_c = L if L.flags.c_contiguous else np.ascontiguousarray(L)
    R_c = R if R.flags.c_contiguous else np.ascontiguousarray(R)
    a, b, k = L_c.shape
    _, f, c, g = W1.shape
    _, h, d, i_dim = W2.shape
    j, _, e = R_c.shape
    # Step 1: L(a, k, b) @ W1(b, f, c, g) -> (a, k, f, c, g)
    l_mat = np.transpose(L_c, (0, 2, 1)).reshape(a * k, b)
    t1 = (l_mat @ W1.reshape(b, f * c * g)).reshape(a, k, f, c, g)
    # Step 2: (a*k*f*c, g) @ W2(g, h*d*i) -> (a, k, f, c, h, d, i)
    t2 = (t1.reshape(a * k * f * c, g) @ W2.reshape(g, h * d * i_dim)).reshape(
        a, k, f, c, h, d, i_dim
    )
    # Step 3: (a*k*f*c*h*d, i) @ R_t(i, j*e) -> (a, k, f, c, h, d, j, e)
    r_mat = np.transpose(R_c, (1, 0, 2)).reshape(i_dim, j * e)
    t3 = (t2.reshape(a * k * f * c * h * d, i_dim) @ r_mat).reshape(a, k, f, c, h, d, j, e)
    # Reorder to (a, f, h, j, k, c, d, e) -> (dim, dim)
    dim = a * f * h * j
    return np.ascontiguousarray(np.transpose(t3, (0, 2, 4, 6, 1, 3, 5, 7))).reshape(dim, dim)


def _solve_two_site_ground(
    L: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R: np.ndarray,
    theta_init: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Find lowest eigenpair of 2-site H_eff using dense eigh (small dim) or Lanczos."""
    sp_linalg = _get_scipy_linalg()
    shape = theta_init.shape
    dim = int(np.prod(shape))
    if dim <= 64:
        heff = _build_dense_two_site_heff(L, W1, W2, R)
        heff = 0.5 * (heff + heff.conj().T)
        evals, evecs = sp_linalg.eigh(
            heff,
            subset_by_index=[0, 0],
            check_finite=False,
            overwrite_a=True,
        )
        return float(np.real(evals[0])), evecs[:, 0].reshape(shape)

    # Matrix-free Lanczos with pre-transposed H_eff factors and BLAS GEMV re-orthogonalization
    L_c = L if L.flags.c_contiguous else np.ascontiguousarray(L)
    R_c = R if R.flags.c_contiguous else np.ascontiguousarray(R)
    a, b, k_dim = L_c.shape
    _, f, c, g = W1.shape
    _, h, d, i_dim = W2.shape
    j_dim, _, e_dim = R_c.shape

    c_fn = _get_cpu_kernel("mps_mpo_heff_matvec")
    use_c_kernel = c_fn is not None and max(shape[0], shape[3]) <= 24
    if use_c_kernel:
        l_ck = np.ascontiguousarray(L_c, dtype=np.complex128)
        w1_ck = np.ascontiguousarray(W1, dtype=np.complex128)
        w2_ck = np.ascontiguousarray(W2, dtype=np.complex128)
        r_ck = np.ascontiguousarray(R_c, dtype=np.complex128)
        out_ck = np.empty(shape, dtype=np.complex128)
    else:
        l_mat = L_c.reshape(a * b, k_dim)
        w1_mat = np.ascontiguousarray(np.transpose(W1, (0, 2, 1, 3))).reshape(b * c, f * g)
        w2_mat = np.ascontiguousarray(np.transpose(W2, (0, 2, 1, 3))).reshape(g * d, h * i_dim)
        r_mat_t = np.ascontiguousarray(R_c.reshape(j_dim, i_dim * e_dim).T)
        dims = (a, b, k_dim, f, c, g, h, d, i_dim, j_dim)

    max_iter = min(32, dim)
    v0 = theta_init.reshape(-1).astype(np.complex128, copy=False)
    nrm = float(np.linalg.norm(v0))
    if nrm <= 1e-15:
        v0 = np.ones(dim, dtype=np.complex128) / math.sqrt(dim)
    else:
        v0 = v0 / nrm

    Q = np.empty((max_iter, dim), dtype=np.complex128)
    alphas = np.empty(max_iter, dtype=np.float64)
    betas = np.empty(max_iter, dtype=np.float64)
    Q[0] = v0
    m_actual = max_iter
    restarted = False
    for k in range(max_iter):
        if use_c_kernel:
            c_fn(l_ck, w1_ck, w2_ck, r_ck, Q[k].reshape(shape), out_ck)
            w = out_ck.reshape(-1).copy()
        else:
            w = _apply_two_site_heff_prepared(
                l_mat, w1_mat, w2_mat, r_mat_t, dims, Q[k].reshape(shape)
            ).reshape(-1)
        if k > 0:
            w -= betas[k - 1] * Q[k - 1]
        alpha = float(np.real(np.vdot(Q[k], w)))
        alphas[k] = alpha
        w -= alpha * Q[k]
        # Two-pass classical Gram-Schmidt via BLAS GEMV for full Krylov orthogonality
        Q_k = Q[: k + 1]
        proj = Q_k.conj() @ w
        w -= proj @ Q_k
        proj2 = Q_k.conj() @ w
        w -= proj2 @ Q_k
        beta = float(np.linalg.norm(w))
        if k == max_iter - 1:
            m_actual = k + 1
            break
        if beta < 1e-12:
            betas[k] = 0.0
            rng = np.random.default_rng(dim + k)
            restart_vector = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            orthogonal_basis = Q_k.conj()
            for _ in range(2):
                restart_vector -= (orthogonal_basis @ restart_vector) @ Q_k
            restart_norm = float(np.linalg.norm(restart_vector))
            if restart_norm < 1e-12:
                m_actual = k + 1
                break
            Q[k + 1] = restart_vector / restart_norm
            restarted = True
            continue
        betas[k] = beta
        Q[k + 1] = w / beta

        # Check Ritz residual periodically for early convergence
        if not restarted and k >= 6 and (k & 3) == 2:
            _, ev_chk = sp_linalg.eigh_tridiagonal(
                alphas[: k + 1],
                betas[:k],
                select="i",
                select_range=(0, 0),
                check_finite=False,
            )
            if abs(beta * float(ev_chk[-1, 0])) < 1e-10:
                m_actual = k + 1
                break

    if m_actual == 1:
        vec = Q[0].reshape(shape).copy()
        return float(alphas[0]), vec

    evals, evecs = sp_linalg.eigh_tridiagonal(
        alphas[:m_actual],
        betas[: m_actual - 1],
        select="i",
        select_range=(0, 0),
        check_finite=False,
    )
    vec = (evecs[:, 0] @ Q[:m_actual]).reshape(shape)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-15)
    return float(evals[0]), vec


def tt_dmrg_ground_state(
    mpo: TensorTrainOperator,
    *,
    max_bond: int = 16,
    sweeps: int = 4,
    tol: float = 1e-7,
    cutoff: float = 1e-12,
    seed: int | None = None,
    initial_state: TensorTrainState | None = None,
) -> DMRGResult:
    """Two-site DMRG variational ground-state optimizer for a TensorTrainOperator (MPO)."""
    if not isinstance(mpo, TensorTrainOperator):
        raise ValidationError("mpo must be a TensorTrainOperator.")
    n = mpo.n_sites
    if n < 2:
        raise ValidationError("DMRG requires at least 2 sites.")
    max_bond = integer(max_bond, "max_bond", 1)
    sweeps = integer(sweeps, "sweeps", 1)
    cutoff_val = real(cutoff)
    if cutoff_val < 0.0:
        raise ValidationError("cutoff must be a finite non-negative real number.")
    tol_val = real(tol)
    if tol_val < 0.0:
        raise ValidationError("tol must be a finite non-negative real number.")

    if initial_state is None:
        rng = np.random.default_rng(seed)
        cores = []
        for i in range(n):
            chi_l = 1 if i == 0 else min(max_bond, 2 ** min(i, n - i))
            chi_r = 1 if i == n - 1 else min(max_bond, 2 ** min(i + 1, n - i - 1))
            d = mpo.phys_dims[i]
            arr = rng.normal(size=(chi_l, d, chi_r)) + 1j * rng.normal(size=(chi_l, d, chi_r))
            cores.append(arr.astype(np.complex128))
        tt = tt_canonicalize(TensorTrainState(cores), center=0)
    else:
        if not isinstance(initial_state, TensorTrainState):
            raise ValidationError("initial_state must be a TensorTrainState or None.")
        if initial_state.n_sites != mpo.n_sites:
            raise ValidationError(
                f"initial_state.n_sites ({initial_state.n_sites}) must match "
                f"mpo.n_sites ({mpo.n_sites})."
            )
        if initial_state.phys_dims != mpo.phys_dims:
            raise ValidationError(
                f"initial_state.phys_dims ({initial_state.phys_dims}) must match "
                f"mpo.phys_dims ({mpo.phys_dims})."
            )
        tt = tt_canonicalize(initial_state, center=0)

    cores = [np.ascontiguousarray(c, dtype=np.complex128) for c in tt.cores]
    cores[0] = cores[0] / max(float(np.linalg.norm(cores[0])), 1e-15)
    W = [np.ascontiguousarray(w, dtype=np.complex128) for w in mpo.cores]

    # Build right environments R[i] for sites i = n-1 down to 1
    R_envs: list[np.ndarray | None] = [None] * (n + 1)
    R_envs[n] = np.ones((1, 1, 1), dtype=np.complex128)
    for i in range(n - 1, 0, -1):
        R_envs[i] = _dmrg_right_env(R_envs[i + 1], cores[i], W[i])

    L_envs: list[np.ndarray | None] = [None] * (n + 1)
    L_envs[0] = np.ones((1, 1, 1), dtype=np.complex128)

    energy_history: list[float] = []
    total_trunc = 0.0
    prev_e = float("inf")

    for _sw in range(sweeps):
        # Rightward sweep: i = 0 .. n-2
        for i in range(n - 1):
            c0, c1 = cores[i], cores[i + 1]
            theta = (
                c0.reshape(c0.shape[0] * c0.shape[1], c0.shape[2])
                @ c1.reshape(c1.shape[0], c1.shape[1] * c1.shape[2])
            ).reshape(c0.shape[0], c0.shape[1], c1.shape[1], c1.shape[2])
            e_val, theta_opt = _solve_two_site_ground(
                L_envs[i], W[i], W[i + 1], R_envs[i + 2], theta
            )
            chi_l, d1, d2, chi_r = theta_opt.shape
            u, s, vh = _fast_svd_2d(theta_opt.reshape(chi_l * d1, d2 * chi_r), overwrite_a=True)
            keep = int(np.sum(s > cutoff_val * max(float(s[0]), 1.0)))
            keep = max(1, min(keep, max_bond, s.shape[0]))
            if keep < s.shape[0]:
                total_trunc += float(np.sum(s[keep:] ** 2))
            s_k = s[:keep] / max(float(np.linalg.norm(s[:keep])), 1e-15)
            cores[i] = np.ascontiguousarray(u[:, :keep]).reshape(chi_l, d1, keep)
            cores[i + 1] = (s_k[:, None] * vh[:keep, :]).reshape(keep, d2, chi_r)
            L_envs[i + 1] = _dmrg_left_env(L_envs[i], cores[i], W[i])

        # Leftward sweep: i = n-2 down to 0
        for i in range(n - 2, -1, -1):
            c0, c1 = cores[i], cores[i + 1]
            theta = (
                c0.reshape(c0.shape[0] * c0.shape[1], c0.shape[2])
                @ c1.reshape(c1.shape[0], c1.shape[1] * c1.shape[2])
            ).reshape(c0.shape[0], c0.shape[1], c1.shape[1], c1.shape[2])
            e_val, theta_opt = _solve_two_site_ground(
                L_envs[i], W[i], W[i + 1], R_envs[i + 2], theta
            )
            chi_l, d1, d2, chi_r = theta_opt.shape
            u, s, vh = _fast_svd_2d(theta_opt.reshape(chi_l * d1, d2 * chi_r), overwrite_a=True)
            keep = int(np.sum(s > cutoff_val * max(float(s[0]), 1.0)))
            keep = max(1, min(keep, max_bond, s.shape[0]))
            if keep < s.shape[0]:
                total_trunc += float(np.sum(s[keep:] ** 2))
            s_k = s[:keep] / max(float(np.linalg.norm(s[:keep])), 1e-15)
            cores[i] = (u[:, :keep] * s_k[None, :]).reshape(chi_l, d1, keep)
            cores[i + 1] = np.ascontiguousarray(vh[:keep, :]).reshape(keep, d2, chi_r)
            R_envs[i + 1] = _dmrg_right_env(R_envs[i + 2], cores[i + 1], W[i + 1])

        energy_history.append(float(e_val))
        if abs(prev_e - e_val) < tol_val:
            break
        prev_e = e_val

    final_state = TensorTrainState(cores, truncation_error=total_trunc)
    return DMRGResult(
        state=final_state,
        energy=float(energy_history[-1]),
        energy_history=tuple(energy_history),
        sweeps=len(energy_history),
        max_bond_dim=final_state.max_bond_dim,
        truncation_error=total_trunc,
    )


def mpo_mps_src_contract(
    mpo: TensorTrainOperator,
    mps: TensorTrainState,
    *,
    max_bond_dim: int,
    oversampling: int | None = None,
    final_round: bool = True,
    cutoff: float = 0.0,
    seed: int | None = None,
) -> TensorTrainState:
    """Compressed MPO-MPS product via Successive Randomized Compression (SRC).

    Implements the randomized MPO-MPS contraction algorithm (arXiv:2504.06475v2),
    avoiding the O(n * d * (chi * D)^3) exact-product SVD bottleneck:
      1. Right-to-left Gaussian MPS sketch environment construction R_k using
         contiguous BLAS GEMM contractions with per-site normalization.
      2. Left-to-right randomized QB sweep (reduced QR on small sketched site
         matrices) yielding a left-canonical MPS of oversampled rank chi_bar'.
      3. Optional cheap right-to-left TT-SVD rounding from chi_bar' down to
         `max_bond_dim`.

    Guarantees machine-precision exact recovery when the exact MPO-MPS product
    bond rank is <= chi_bar'.
    """
    if not isinstance(mpo, TensorTrainOperator) or not isinstance(mps, TensorTrainState):
        raise ValidationError(
            "mpo_mps_src_contract requires a TensorTrainOperator and a TensorTrainState."
        )
    if mpo.n_sites != mps.n_sites:
        raise ValidationError(
            f"Site count mismatch in mpo_mps_src_contract: {mpo.n_sites} vs {mps.n_sites}."
        )
    if mpo.phys_dims != mps.phys_dims:
        raise ValidationError(
            f"Physical dimension mismatch in mpo_mps_src_contract: "
            f"{mpo.phys_dims} vs {mps.phys_dims}."
        )
    target_rank = integer(max_bond_dim, "max_bond_dim", 1)
    if oversampling is None:
        sketch_dim = max(math.ceil(1.5 * target_rank), target_rank + 10)
    else:
        os_val = integer(oversampling, "oversampling", 0)
        sketch_dim = target_rank + os_val
    if not isinstance(final_round, bool):
        raise ValidationError("final_round must be a boolean.")
    cutoff_val = real(cutoff)
    if cutoff_val < 0.0:
        raise ValidationError("cutoff must be a finite non-negative real number.")
    if seed is not None:
        seed = integer(seed, "seed", 0)

    n = mpo.n_sites
    dtype = np.result_type(mps.dtype, *(c.dtype for c in mpo.cores))
    if not (np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.complexfloating)):
        dtype = np.dtype(np.float64)
    is_complex = bool(np.issubdtype(dtype, np.complexfloating))

    w_cores = [np.ascontiguousarray(c, dtype=dtype) for c in mpo.cores]
    a_cores = [np.ascontiguousarray(c, dtype=dtype) for c in mps.cores]

    # 1-site fast path (exact, no sketching needed)
    if n == 1:
        w0 = w_cores[0][0, :, :, 0]  # (d, d)
        a0 = a_cores[0][0, :, :]  # (d, 1)
        out_core = (w0 @ a0).reshape(1, w0.shape[0], 1)
        return TensorTrainState([out_core], truncation_error=0.0)

    rng = np.random.default_rng(seed)

    # Phase 1: Right-to-left sketch environments R_envs[k] of shape (D_k, chi_k, r_k)
    R_envs: list[np.ndarray | None] = [None] * (n + 1)
    R_envs[n] = np.ones((1, 1, 1), dtype=dtype)
    r_next = 1
    for k in range(n - 1, 0, -1):
        w_k = w_cores[k]  # (D_l, d_out, d_in, D_r)
        a_k = a_cores[k]  # (chi_l, d_in, chi_r)
        d_l, d_out, d_in, d_r = w_k.shape
        chi_l, _, chi_r = a_k.shape
        r_prev_env = R_envs[k + 1]  # (d_r, chi_r, r_next)
        assert r_prev_env is not None

        # Step 1a: Contract a_k(chi_l * d_in, chi_r) with R_{k+1}(chi_r, d_r * r_next)
        r_mat = np.transpose(r_prev_env, (1, 0, 2)).reshape(chi_r, d_r * r_next)
        t1 = (a_k.reshape(chi_l * d_in, chi_r) @ r_mat).reshape(chi_l, d_in, d_r, r_next)

        # Step 1b: Contract w_k(d_l * d_out, d_in * d_r) with t1(d_in * d_r, chi_l * r_next)
        t1_mat = np.transpose(t1, (1, 2, 0, 3)).reshape(d_in * d_r, chi_l * r_next)
        t2 = (w_k.reshape(d_l * d_out, d_in * d_r) @ t1_mat).reshape(d_l, d_out, chi_l, r_next)

        # Step 1c: Sketch over (d_out, r_next) -> r_k
        full_right = d_out * r_next
        if full_right <= sketch_dim:
            # Exact lossless identity sketch near the right boundary (kappa = 1)
            r_k = full_right
            r_cur = np.transpose(t2, (0, 2, 1, 3)).reshape(d_l, chi_l, r_k)
        else:
            r_k = sketch_dim
            if is_complex:
                scale = 1.0 / math.sqrt(2.0 * full_right)
                omega_t = (
                    rng.standard_normal((full_right, r_k))
                    + 1j * rng.standard_normal((full_right, r_k))
                ).astype(dtype, copy=False) * scale
            else:
                scale = 1.0 / math.sqrt(full_right)
                omega_t = rng.standard_normal((full_right, r_k)).astype(dtype, copy=False) * scale
            t2_mat = np.transpose(t2, (0, 2, 1, 3)).reshape(d_l * chi_l, full_right)
            r_cur = (t2_mat @ omega_t).reshape(d_l, chi_l, r_k)

        # Normalize right environment (invariant for column space of Y_k; prevents
        # overflow/underflow)
        r_norm = float(np.linalg.norm(r_cur))
        if r_norm > 0.0:
            r_cur = r_cur / r_norm
        R_envs[k] = r_cur
        r_next = r_k

    # Phase 2: Left-to-right randomized QB sweep (zero full (chi*D)x(chi*D) SVD)
    cores: list[np.ndarray] = []
    c_env = np.ones((1, 1, 1), dtype=dtype)  # (q_k, D_k, chi_k)
    for k in range(n - 1):
        w_k = w_cores[k]  # (D_l, d_out, d_in, D_r)
        a_k = a_cores[k]  # (chi_l, d_in, chi_r)
        q_l, d_l, chi_l = c_env.shape
        _, d_out, d_in, d_r = w_k.shape
        _, _, chi_r = a_k.shape

        # Form B_k(q_l, d_out, d_r, chi_r) via two contiguous BLAS GEMMs
        u1 = (c_env.reshape(q_l * d_l, chi_l) @ a_k.reshape(chi_l, d_in * chi_r)).reshape(
            q_l, d_l, d_in, chi_r
        )
        u1_mat = np.transpose(u1, (0, 3, 1, 2)).reshape(q_l * chi_r, d_l * d_in)
        w_mat = np.transpose(w_k, (0, 2, 1, 3)).reshape(d_l * d_in, d_out * d_r)
        b_tmp = (u1_mat @ w_mat).reshape(q_l, chi_r, d_out, d_r)
        b_mat = np.transpose(b_tmp, (0, 2, 3, 1)).reshape(q_l * d_out, d_r * chi_r)

        # Sketch B_k with R_{k+1} and extract orthonormal basis Q_k via reduced QR
        r_right = R_envs[k + 1]
        assert r_right is not None
        r_k1 = r_right.shape[2]
        y_k = b_mat @ r_right.reshape(d_r * chi_r, r_k1)
        q_mat, _ = _fast_qr(y_k, overwrite_a=True)
        q_r = q_mat.shape[1]
        cores.append(np.ascontiguousarray(q_mat).reshape(q_l, d_out, q_r))

        # Project B_k onto Q_k to form C_{k+1}
        c_env = ((q_mat.conj().T if is_complex else q_mat.T) @ b_mat).reshape(q_r, d_r, chi_r)

    # Final site k = n - 1 (d_r == 1, chi_r == 1)
    w_last = w_cores[n - 1]
    a_last = a_cores[n - 1]
    q_l, d_l, chi_l = c_env.shape
    _, d_out, d_in, _ = w_last.shape
    u1_last = (c_env.reshape(q_l * d_l, chi_l) @ a_last.reshape(chi_l, d_in)).reshape(
        q_l, d_l * d_in
    )
    w_last_mat = np.transpose(w_last, (0, 2, 1, 3)).reshape(d_l * d_in, d_out)
    cores.append((u1_last @ w_last_mat).reshape(q_l, d_out, 1))

    if not final_round:
        return TensorTrainState(cores, truncation_error=0.0)

    # Phase 3: Single right-to-left TT-SVD truncation sweep (cores are already left-canonical)
    trunc_err_sq = 0.0
    for i in range(n - 1, 0, -1):
        ci = cores[i]
        chi_l, d_i, chi_r = ci.shape
        u_trunc, s_trunc, vh_trunc, trunc_err = _svd_truncate_matrix(
            ci.reshape(chi_l, d_i * chi_r),
            max_rank=target_rank,
            cutoff=cutoff_val,
            overwrite_a=True,
        )
        trunc_err_sq += trunc_err * trunc_err
        keep = int(s_trunc.shape[0])
        cores[i] = vh_trunc.reshape(keep, d_i, chi_r)
        c_prev = cores[i - 1]
        prev_l, prev_d, prev_r = c_prev.shape
        cores[i - 1] = (c_prev.reshape(prev_l * prev_d, prev_r) @ (u_trunc * s_trunc)).reshape(
            prev_l, prev_d, keep
        )

    return TensorTrainState(cores, truncation_error=math.sqrt(trunc_err_sq))


__all__ = [
    "DMRGResult",
    "TTReport",
    "TensorTrainOperator",
    "TensorTrainState",
    "mpo_mps_src_contract",
    "tt_add",
    "tt_apply_mpo",
    "tt_apply_two_qubit_gate",
    "tt_canonicalize",
    "tt_compress",
    "tt_dmrg_ground_state",
    "tt_eval",
    "tt_expectation",
    "tt_from_dense",
    "tt_hadamard",
    "tt_inner",
    "tt_to_dense",
]
