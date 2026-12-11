"""Pure-NumPy Tensor-Train / Matrix Product State (MPS) & MPO linear algebra engine."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir.core import integer
from ..ir.parameters import real
from .tensor_ops import svd_truncate_tensor

_PAULI_MATS: dict[str, np.ndarray] = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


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
            validated.append(arr)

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

    def report(self) -> TTReport:
        return TTReport(
            n_sites=self.n_sites,
            bond_dims=self.bond_dims,
            max_bond_dim=self.max_bond_dim,
            norm=self.norm(),
            truncation_error=self.truncation_error,
        )

    def canonicalize(self, center: int = 0) -> TensorTrainState:
        """Return a mixed-canonical MPS with orthogonality center at `center`."""
        return tt_canonicalize(self, center=center)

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

    work = list(cores)
    # Left-to-right QR sweep
    for i in range(n - 1):
        c_i = np.ascontiguousarray(work[i])
        chi_l, d_out, d_in, chi_r = c_i.shape
        q, r = np.linalg.qr(c_i.reshape(chi_l * d_out * d_in, chi_r), mode="reduced")
        k = q.shape[1]
        work[i] = q.reshape(chi_l, d_out, d_in, k)
        c_next = np.ascontiguousarray(work[i + 1])
        _, d_o2, d_i2, chi_r2 = c_next.shape
        work[i + 1] = (r @ c_next.reshape(chi_r, d_o2 * d_i2 * chi_r2)).reshape(
            k, d_o2, d_i2, chi_r2
        )

    # Right-to-left SVD sweep
    for i in range(n - 1, 0, -1):
        c_i = np.ascontiguousarray(work[i])
        chi_l, d_out, d_in, chi_r = c_i.shape
        u, s, vh = np.linalg.svd(c_i.reshape(chi_l, d_out * d_in * chi_r), full_matrices=False)
        s0 = float(s[0]) if s.shape[0] > 0 else 0.0
        thresh = rel_cutoff * s0
        keep = int(np.count_nonzero(s > thresh))
        if keep == 0 and s.shape[0] > 0:
            keep = 1
        work[i] = vh[:keep, :].reshape(keep, d_out, d_in, chi_r)
        us = u[:, :keep] * s[:keep]
        c_prev = np.ascontiguousarray(work[i - 1])
        l0, d_o0, d_i0, _ = c_prev.shape
        work[i - 1] = (c_prev.reshape(l0 * d_o0 * d_i0, chi_l) @ us).reshape(l0, d_o0, d_i0, keep)

    return work


def _parse_pauli_terms(
    n_qubits: int,
    terms: Any,
) -> list[tuple[complex, str]]:
    """Normalize Pauli sum inputs into [(coeff, pauli_str), ...]."""
    if hasattr(terms, "terms"):
        raw_terms = terms.terms
    elif isinstance(terms, Mapping):
        raw_terms = list(terms.items())
    else:
        raw_terms = list(terms)

    if not raw_terms:
        raise ValidationError("from_pauli_sum requires at least one Pauli term.")

    parsed: list[tuple[complex, str]] = []
    for item in raw_terms:
        if hasattr(item, "paulis") and hasattr(item, "coefficient"):
            p_str = str(item.paulis)
            coeff = complex(item.coefficient)
        elif (
            hasattr(item, "sites") and hasattr(item, "coefficient") and hasattr(item, "num_qubits")
        ):
            if int(item.num_qubits) != n_qubits:
                raise ValidationError(
                    f"SparsePauliString width {item.num_qubits} does not match n_qubits={n_qubits}."
                )
            chars = ["I"] * n_qubits
            for wire, p in item.sites:
                chars[int(wire)] = str(p)
            p_str = "".join(chars)
            coeff = complex(item.coefficient)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            a, b = item
            if isinstance(a, str) and not isinstance(b, str):
                p_str, coeff = a, complex(b)
            elif isinstance(b, str) and not isinstance(a, str):
                coeff, p_str = complex(a), b
            elif isinstance(b, Mapping):
                chars = ["I"] * n_qubits
                for wire, p in b.items():
                    w = int(wire)
                    if w < 0 or w >= n_qubits:
                        raise ValidationError(f"Qubit index {w} out of range [0, {n_qubits - 1}].")
                    chars[w] = str(p)
                p_str = "".join(chars)
                coeff = complex(a)
            else:
                raise ValidationError(f"Unsupported Pauli term format: {item!r}.")
        else:
            raise ValidationError(f"Unsupported Pauli term format: {item!r}.")

        if len(p_str) != n_qubits:
            raise ValidationError(
                f"Pauli string {p_str!r} length {len(p_str)} does not match n_qubits={n_qubits}."
            )
        if set(p_str) - {"I", "X", "Y", "Z"}:
            raise ValidationError(f"Invalid Pauli characters in {p_str!r}; expected I/X/Y/Z.")
        if not (math.isfinite(coeff.real) and math.isfinite(coeff.imag)):
            raise ValidationError(f"Pauli term coefficient must be finite, got {coeff!r}.")
        parsed.append((coeff, p_str))

    merged: dict[str, complex] = {}
    for coeff, p_str in parsed:
        total = merged.get(p_str, 0.0 + 0.0j) + coeff
        if not (math.isfinite(total.real) and math.isfinite(total.imag)):
            raise ValidationError(
                f"Merged Pauli term coefficient for {p_str!r} must be finite, got {total!r}."
            )
        merged[p_str] = total

    deduped = [(coeff, p_str) for p_str, coeff in merged.items() if coeff != 0.0]
    if not deduped:
        return [(0.0 + 0.0j, "I" * n_qubits)]
    return deduped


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
            validated.append(arr)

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
            chi_r = core.shape[3]
            d_o, d_i = core.shape[1], core.shape[2]
            tmp = np.tensordot(mat, core, axes=([2], [0]))  # (dim_out, dim_in, d_o, d_i, chi_r)
            tmp = np.transpose(tmp, (0, 2, 1, 3, 4))
            dim_out *= d_o
            dim_in *= d_i
            mat = tmp.reshape(dim_out, dim_in, chi_r)
        return mat[:, :, 0]

    @classmethod
    def from_pauli_sum(
        cls,
        n_qubits: int,
        terms: Any,
    ) -> TensorTrainOperator:
        """Construct an exact MPO representation of a sum of Pauli strings."""
        n = integer(n_qubits, "n_qubits", 1)

        parsed = _parse_pauli_terms(n, terms)
        len(parsed)

        if n == 1:
            core = np.zeros((1, 2, 2, 1), dtype=np.complex128)
            for coeff, p_str in parsed:
                core[0, :, :, 0] += coeff * _PAULI_MATS[p_str[0]]
            return cls([core])

        def _build_bucket_cores(bucket: list[tuple[complex, str]]) -> list[np.ndarray]:
            m = len(bucket)
            scale = max((abs(c) for c, _ in bucket), default=0.0)
            inv_scale = 1.0 / scale if scale > 0.0 else 1.0
            b_cores: list[np.ndarray] = []
            c0 = np.zeros((1, 2, 2, m), dtype=np.complex128)
            for k, (coeff, p_str) in enumerate(bucket):
                c0[0, :, :, k] = (coeff * inv_scale) * _PAULI_MATS[p_str[0]]
            b_cores.append(c0)

            for site in range(1, n - 1):
                ci = np.zeros((m, 2, 2, m), dtype=np.complex128)
                for k, (_, p_str) in enumerate(bucket):
                    ci[k, :, :, k] = _PAULI_MATS[p_str[site]]
                b_cores.append(ci)

            cl = np.zeros((m, 2, 2, 1), dtype=np.complex128)
            for k, (_, p_str) in enumerate(bucket):
                cl[k, :, :, 0] = _PAULI_MATS[p_str[-1]]
            b_cores.append(cl)

            if m > 1:
                b_cores = _compress_mpo_cores(b_cores, rel_cutoff=1e-14)
            if scale > 0.0:
                b_cores[0] = b_cores[0] * scale
            return b_cores

        # Partition terms into narrow dynamic-range scale buckets (ratio <= 1e3)
        # so relative SVD compression within each bucket never annihilates smaller-scale terms.
        ordered = sorted(parsed, key=lambda item: abs(item[0]), reverse=True)
        buckets: list[list[tuple[complex, str]]] = []
        bucket_max = 0.0
        for item in ordered:
            mag = abs(item[0])
            if not buckets or (bucket_max > 0.0 and mag < bucket_max * 1e-3):
                buckets.append([item])
                bucket_max = mag
            else:
                buckets[-1].append(item)

        bucket_mpos = [_build_bucket_cores(b) for b in buckets]
        if len(bucket_mpos) == 1:
            return cls(bucket_mpos[0])

        # Exact block-diagonal direct sum of compressed scale-bucket MPOs.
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

    cores: list[np.ndarray] = []
    rem = flat.reshape(1, 2, 2 ** (n_sites - 1))
    chi_left = 1
    trunc_err_sq = 0.0

    for site in range(n_sites - 1):
        u_trunc, s_trunc, vh_trunc, trunc_err = svd_truncate_tensor(
            rem,
            left_axes=[0, 1],
            max_rank=max_bond_dim,
            cutoff=cutoff,
        )
        trunc_err_sq += trunc_err**2
        cores.append(u_trunc)
        chi_left = int(u_trunc.shape[2])
        next_mat = s_trunc[:, None] * vh_trunc
        if site < n_sites - 2:
            rem = next_mat.reshape(chi_left, 2, -1)
        else:
            cores.append(next_mat.reshape(chi_left, 2, 1))

    return TensorTrainState(cores, truncation_error=math.sqrt(trunc_err_sq))


def tt_to_dense(tt: TensorTrainState) -> np.ndarray:
    """Contract a TensorTrainState into a 1D dense statevector of length prod(phys_dims)."""
    if not isinstance(tt, TensorTrainState):
        raise ValidationError("tt must be a TensorTrainState.")
    vec = np.ascontiguousarray(tt.cores[0][0])  # (d_0, chi_1)
    for core in tt.cores[1:]:
        # vec: (D_prev, chi_l), core: (chi_l, d_i, chi_r)
        c = np.ascontiguousarray(core)
        chi_l, d_i, chi_r = c.shape
        vec = (vec @ c.reshape(chi_l, d_i * chi_r)).reshape(-1, chi_r)
    return vec[:, 0]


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
        try:
            from . import _cpu_kernels as _ck

            c_ov = getattr(_ck, "mps_overlap", None)
        except ImportError:
            c_ov = None
        if c_ov is not None:
            cores_a = [np.ascontiguousarray(c, dtype=np.complex128) for c in tt_a.cores]
            cores_b = [np.ascontiguousarray(c, dtype=np.complex128) for c in tt_b.cores]
            return complex(c_ov(cores_a, cores_b))
    env = np.ones((1, 1), dtype=dtype)  # (a_l, b_l)
    for core_a, core_b in zip(tt_a.cores, tt_b.cores, strict=False):
        ca = np.ascontiguousarray(core_a)
        cb = np.ascontiguousarray(core_b)
        a_l, d, a_r = ca.shape
        b_l, _, b_r = cb.shape
        # (a_l, b_l) @ (b_l, d * b_r) -> (a_l * d, b_r)
        tmp = (env @ cb.reshape(b_l, d * b_r)).reshape(a_l * d, b_r)
        # (a_r, a_l * d) @ (a_l * d, b_r) -> (a_r, b_r)
        env = ca.reshape(a_l * d, a_r).conj().T @ tmp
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

    cores = list(tt.cores)

    # Left-to-right QR sweep up to center
    for i in range(c_idx):
        ci = np.ascontiguousarray(cores[i])
        chi_l, d, chi_r = ci.shape
        q, r = np.linalg.qr(ci.reshape(chi_l * d, chi_r), mode="reduced")
        k = q.shape[1]
        cores[i] = q.reshape(chi_l, d, k)
        c_next = np.ascontiguousarray(cores[i + 1])
        _, d_n, chi_rn = c_next.shape
        cores[i + 1] = (r @ c_next.reshape(chi_r, d_n * chi_rn)).reshape(k, d_n, chi_rn)

    # Right-to-left LQ sweep (via QR on conjugate transpose) down to center
    for i in range(n - 1, c_idx, -1):
        ci = np.ascontiguousarray(cores[i])
        chi_l, d, chi_r = ci.shape
        q_t, r_t = np.linalg.qr(ci.reshape(chi_l, d * chi_r).T, mode="reduced")
        k = q_t.shape[1]
        cores[i] = np.ascontiguousarray(q_t.T).reshape(k, d, chi_r)
        l_mat = r_t.T  # (chi_l, k)
        c_prev = np.ascontiguousarray(cores[i - 1])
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

    a = np.ascontiguousarray(tt.cores[site])
    b = np.ascontiguousarray(tt.cores[site + 1])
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

    theta_out = None
    if d1 == 2 and d2 == 2 and np.result_type(a.dtype, b.dtype, g_mat.dtype) == np.complex128:
        try:
            from . import _cpu_kernels as _ck

            c_2q = getattr(_ck, "mps_contract_2q_gate", None)
        except ImportError:
            c_2q = None
        if c_2q is not None:
            out_2d = np.empty((2 * chi_l, 2 * chi_r), dtype=np.complex128)
            c_2q(
                np.ascontiguousarray(a, dtype=np.complex128),
                np.ascontiguousarray(b, dtype=np.complex128),
                np.ascontiguousarray(g_mat, dtype=np.complex128),
                out_2d,
                True,
            )
            theta_out = out_2d.reshape(chi_l, 2, 2, chi_r)
    if theta_out is None:
        theta = (a.reshape(chi_l * d1, chi_m) @ b.reshape(chi_m, d2 * chi_r)).reshape(
            chi_l, d12, chi_r
        )
        theta_out = np.matmul(g_mat, theta).reshape(chi_l, d1, d2, chi_r)

    u_trunc, s_trunc, vh_trunc, trunc_err = svd_truncate_tensor(
        theta_out,
        left_axes=[0, 1],
        max_rank=max_bond_dim,
        cutoff=cutoff,
    )
    keep = int(s_trunc.shape[0])
    new_b = (s_trunc[:, None] * vh_trunc.reshape(keep, d2 * chi_r)).reshape(keep, d2, chi_r)

    new_cores = list(tt.cores)
    new_cores[site] = u_trunc
    new_cores[site + 1] = new_b
    total_err = math.hypot(tt.truncation_error, trunc_err)
    return TensorTrainState(new_cores, truncation_error=total_err)


def tt_compress(
    tt: TensorTrainState,
    *,
    max_bond_dim: int | None = None,
    cutoff: float = 1e-12,
) -> TensorTrainState:
    """Compress an MPS via left-to-right QR canonicalization and right-to-left SVD truncation."""
    if not isinstance(tt, TensorTrainState):
        raise ValidationError("tt_compress requires a TensorTrainState.")
    if max_bond_dim is not None and max_bond_dim < 1:
        raise ValidationError("max_bond_dim must be >= 1 when specified.")
    if not math.isfinite(cutoff) or cutoff < 0:
        raise ValidationError("cutoff must be finite and non-negative.")

    n = tt.n_sites
    if n == 1:
        return TensorTrainState([tt.cores[0].copy()], truncation_error=0.0)

    cores = list(tt.cores)

    # Left-to-right QR sweep brings orthogonality center to site n - 1.
    for i in range(n - 1):
        ci = np.ascontiguousarray(cores[i])
        chi_l, d, chi_r = ci.shape
        q, r = np.linalg.qr(ci.reshape(chi_l * d, chi_r), mode="reduced")
        k = q.shape[1]
        cores[i] = q.reshape(chi_l, d, k)
        c_next = np.ascontiguousarray(cores[i + 1])
        _, d_n, chi_rn = c_next.shape
        cores[i + 1] = (r @ c_next.reshape(chi_r, d_n * chi_rn)).reshape(k, d_n, chi_rn)

    # Right-to-left SVD truncation sweep across exact Schmidt spectra.
    trunc_err_sq = 0.0
    for i in range(n - 1, 0, -1):
        u_trunc, s_trunc, vh_trunc, trunc_err = svd_truncate_tensor(
            cores[i],
            left_axes=[0],
            max_rank=max_bond_dim,
            cutoff=cutoff,
        )
        trunc_err_sq += trunc_err**2
        cores[i] = vh_trunc
        c_prev = np.ascontiguousarray(cores[i - 1])
        prev_l, prev_d, prev_r = c_prev.shape
        keep = int(s_trunc.shape[0])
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

    new_cores: list[np.ndarray] = []
    for w_core, a_core in zip(mpo.cores, tt.cores, strict=False):
        # w_core: (w_l, d_out, d_in, w_r), a_core: (a_l, d_in, a_r)
        w_l, d_out, _, w_r = w_core.shape
        if w_l == 1 and w_r == 1:
            # Fast-path for bond-1 MPO cores: broadcasted matmul without 5D transpose
            new_cores.append(np.matmul(w_core[0, :, :, 0], a_core))
        else:
            a_l, _, a_r = a_core.shape
            contracted = np.tensordot(
                w_core, a_core, axes=([2], [1])
            )  # (w_l, d_out, w_r, a_l, a_r)
            transposed = np.transpose(contracted, (0, 3, 1, 2, 4))
            new_cores.append(transposed.reshape(w_l * a_l, d_out, w_r * a_r))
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

    # Fast-path for product (bond-1) MPOs: 2D environment, pure BLAS matmul, zero 4D transposes
    if mpo.max_bond_dim == 1:
        env2 = np.ones((1, 1), dtype=dtype)  # (bra_l, ket_l)
        for a_core, w_core in zip(tt.cores, mpo.cores, strict=False):
            ac = np.ascontiguousarray(a_core)
            chi_l, d, chi_r = ac.shape
            t1 = (env2 @ ac.reshape(chi_l, d * chi_r)).reshape(chi_l, d, chi_r)
            t2 = np.matmul(w_core[0, :, :, 0], t1).reshape(chi_l * d, chi_r)
            env2 = ac.reshape(chi_l * d, chi_r).conj().T @ t2
        return complex(env2[0, 0])

    # General MPO contraction with optimal O(chi^3 * w * d) order and BLAS GEMM
    env = np.ones((1, 1, 1), dtype=dtype)  # (bra_l, mpo_l, ket_l)
    for a_core, w_core in zip(tt.cores, mpo.cores, strict=False):
        ac = np.ascontiguousarray(a_core)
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
        env = (ac.reshape(chi_l * d, chi_r).conj().T @ t2_mat).reshape(chi_r, mpo_r, chi_r)
    return complex(env[0, 0, 0])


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
    """Update left environment L(bra_l, w_l, ket_l) -> L_next(bra_r, w_r, ket_r)."""
    # T1(w_l, ket_l, p_out, bra_r) = sum_{bra_l} L(bra_l, w_l, ket_l) * conj(A(bra_l, p_out, bra_r))
    t1 = np.einsum("lwk,lpb->wkpb", L, np.conj(A), optimize=True)
    # T2(ket_l, p_in, w_r, bra_r) = sum_{w_l, p_out} t1 * W(w_l, p_out, p_in, w_r)
    t2 = np.einsum("wkpb,wpqr->kqrb", t1, W, optimize=True)
    # L_next(bra_r, w_r, ket_r) = sum_{ket_l, p_in} t2 * A(ket_l, p_in, ket_r)
    return np.einsum("kqrb,kqc->brc", t2, A, optimize=True)


def _dmrg_right_env(R: np.ndarray, B: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Update right environment R(bra_r, w_r, ket_r) -> R_next(bra_l, w_l, ket_l)."""
    t1 = np.einsum("rwk,lpr->lwpk", R, np.conj(B), optimize=True)
    t2 = np.einsum("lwpk,apqw->laqk", t1, W, optimize=True)
    return np.einsum("laqk,mqk->lam", t2, B, optimize=True)


def _apply_two_site_heff(
    L: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """
    Apply 2-site effective Hamiltonian to theta(chi_l, d1, d2, chi_r) via C99 OpenMP or einsum.
    """
    try:
        from . import _cpu_kernels as _ck

        c_fn = getattr(_ck, "mps_mpo_heff_matvec", None)
    except ImportError:
        c_fn = None
    if c_fn is not None and max(theta.shape[0], theta.shape[3]) <= 24:
        l_c = np.ascontiguousarray(L, dtype=np.complex128)
        w1_c = np.ascontiguousarray(W1, dtype=np.complex128)
        w2_c = np.ascontiguousarray(W2, dtype=np.complex128)
        r_c = np.ascontiguousarray(R, dtype=np.complex128)
        th_c = np.ascontiguousarray(theta, dtype=np.complex128)
        out = np.empty_like(th_c)
        c_fn(l_c, w1_c, w2_c, r_c, th_c, out)
        return out
    t1 = np.einsum("abk,kcde->abcde", L, theta, optimize=True)
    t2 = np.einsum("abcde,bfcg->afdeg", t1, W1, optimize=True)
    t3 = np.einsum("afdeg,ghdi->afhei", t2, W2, optimize=True)
    return np.einsum("afhei,jie->afhj", t3, R, optimize=True)


def _solve_two_site_ground(
    L: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R: np.ndarray,
    theta_init: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Find lowest eigenpair of 2-site H_eff using dense eigh or Lanczos."""
    shape = theta_init.shape
    dim = int(np.prod(shape))
    if dim <= 256:
        heff = np.einsum(
            "abk,bfcg,ghdi,jie->afhjkcde",
            L,
            W1,
            W2,
            R,
            optimize=True,
        ).reshape(dim, dim)
        heff = 0.5 * (heff + heff.conj().T)
        evals, evecs = np.linalg.eigh(heff)
        return float(np.real(evals[0])), evecs[:, 0].reshape(shape)

    # Matrix-free Lanczos for large 2-site spaces (chi^2 * 4 > 256)
    max_iter = min(32, dim)
    v0 = theta_init.reshape(-1).astype(np.complex128)
    nrm = float(np.linalg.norm(v0))
    if nrm <= 1e-15:
        v0 = np.ones(dim, dtype=np.complex128) / math.sqrt(dim)
    else:
        v0 = v0 / nrm

    Q = np.zeros((max_iter, dim), dtype=np.complex128)
    alphas = np.zeros(max_iter, dtype=np.float64)
    betas = np.zeros(max_iter, dtype=np.float64)
    Q[0] = v0
    m_actual = max_iter
    for k in range(max_iter):
        w = _apply_two_site_heff(L, W1, W2, R, Q[k].reshape(shape)).reshape(-1)
        if k > 0:
            w = w - betas[k - 1] * Q[k - 1]
        alpha = float(np.real(np.vdot(Q[k], w)))
        alphas[k] = alpha
        w = w - alpha * Q[k]
        # Re-orthogonalize
        for j in range(k + 1):
            w = w - np.vdot(Q[j], w) * Q[j]
        beta = float(np.linalg.norm(w))
        if k == max_iter - 1:
            m_actual = k + 1
            break
        if beta < 1e-12:
            betas[k] = 0.0
            rng = np.random.default_rng(k + dim)
            r = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            for _ in range(2):
                for j in range(k + 1):
                    r = r - np.vdot(Q[j], r) * Q[j]
            r_norm = float(np.linalg.norm(r))
            if r_norm < 1e-12:
                m_actual = k + 1
                break
            Q[k + 1] = r / r_norm
            continue
        betas[k] = beta
        Q[k + 1] = w / beta

    T = np.diag(alphas[:m_actual])
    if m_actual > 1:
        off = betas[: m_actual - 1]
        T = T + np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(T)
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
    seed: int = 0,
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

    cores = [c.astype(np.complex128, copy=True) for c in tt.cores]
    cores[0] = cores[0] / max(float(np.linalg.norm(cores[0])), 1e-15)
    W = [w.astype(np.complex128, copy=False) for w in mpo.cores]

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
            theta = np.einsum("lpc,cqr->lpqr", cores[i], cores[i + 1], optimize=True)
            e_val, theta_opt = _solve_two_site_ground(
                L_envs[i], W[i], W[i + 1], R_envs[i + 2], theta
            )
            chi_l, d1, d2, chi_r = theta_opt.shape
            u, s, vh = np.linalg.svd(theta_opt.reshape(chi_l * d1, d2 * chi_r), full_matrices=False)
            keep = int(np.sum(s > cutoff_val * max(float(s[0]), 1.0)))
            keep = max(1, min(keep, max_bond, s.shape[0]))
            if keep < s.shape[0]:
                total_trunc += float(np.sum(s[keep:] ** 2))
            s_k = s[:keep] / max(float(np.linalg.norm(s[:keep])), 1e-15)
            cores[i] = u[:, :keep].reshape(chi_l, d1, keep)
            cores[i + 1] = (s_k[:, None] * vh[:keep, :]).reshape(keep, d2, chi_r)
            L_envs[i + 1] = _dmrg_left_env(L_envs[i], cores[i], W[i])

        # Leftward sweep: i = n-2 down to 0
        for i in range(n - 2, -1, -1):
            theta = np.einsum("lpc,cqr->lpqr", cores[i], cores[i + 1], optimize=True)
            e_val, theta_opt = _solve_two_site_ground(
                L_envs[i], W[i], W[i + 1], R_envs[i + 2], theta
            )
            chi_l, d1, d2, chi_r = theta_opt.shape
            u, s, vh = np.linalg.svd(theta_opt.reshape(chi_l * d1, d2 * chi_r), full_matrices=False)
            keep = int(np.sum(s > cutoff_val * max(float(s[0]), 1.0)))
            keep = max(1, min(keep, max_bond, s.shape[0]))
            if keep < s.shape[0]:
                total_trunc += float(np.sum(s[keep:] ** 2))
            s_k = s[:keep] / max(float(np.linalg.norm(s[:keep])), 1e-15)
            cores[i] = (u[:, :keep] * s_k[None, :]).reshape(chi_l, d1, keep)
            cores[i + 1] = vh[:keep, :].reshape(keep, d2, chi_r)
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
