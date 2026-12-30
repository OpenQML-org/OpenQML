"""Routed matrix-product simulation with exact or canonical Schmidt readouts."""

import math
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from .._random import resolve_seed
from ..compute.kernel import get_compute_kernel, resolve_memory_budget_bytes
from ..errors import (
    BackendError,
    MissingDependencyError,
    NumericalError,
    ResourceError,
    ValidationError,
)
from ..ir.compiler import _check_circuit_limits
from ..ir.core import UNITARY_GATES, _require_circuit, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from ..ir.parameters import real
from ..runtime.backends import BackendCapabilities, ExecutionOptions


def _load_mps_c_kernels():
    """
    Return compiled C99 MPS kernels (1q, 2q, move_center_step, overlap, local_exp) if available.
    """
    try:
        from . import _cpu_kernels as _ck
    except ImportError:
        return None, None, None, None, None
    fn1 = getattr(_ck, "mps_apply_1q_site", None)
    fn2 = getattr(_ck, "mps_contract_2q_gate", None)
    fn3 = getattr(_ck, "mps_move_center_step", None)
    fn4 = getattr(_ck, "mps_overlap", None)
    fn5 = getattr(_ck, "mps_local_expectation", None)
    return fn1, fn2, fn3, fn4, fn5


_MPS_1Q_C, _MPS_2Q_C, _MPS_MOVE_C, _MPS_OVERLAP_C, _MPS_LOCAL_EXP_C = _load_mps_c_kernels()
# Scalar native Householder QR avoids LAPACK dispatch for small *workloads*.
# This is a tunable crossover estimate, not an allowed bond dimension.
_NATIVE_QR_WORK = ContextVar("openqml_native_qr_work", default=32768)


def _native_center_preferred(cur, nbr, direction: int) -> bool:
    left, _, right = cur.shape
    rows, cols = (2 * left, right) if direction > 0 else (2 * right, left)
    other = 2 * (nbr.shape[2] if direction > 0 else nbr.shape[0])
    work = min(rows, cols) * cols * (rows + other)
    return work <= _NATIVE_QR_WORK.get()


def _apply_1q_site(site: np.ndarray, matrix: np.ndarray, *, in_place: bool = True) -> np.ndarray:
    "Apply a 2x2 operator to an MPS site tensor (chi_L, 2, chi_R) via C99 SIMD or BLAS matmul."
    if _MPS_1Q_C is not None and isinstance(site, np.ndarray) and site.dtype == np.complex128:
        work = (
            site
            if (in_place and site.flags.c_contiguous and site.flags.writeable)
            else np.array(site, dtype=np.complex128, order="C", copy=True)
        )
        mat_c = np.ascontiguousarray(matrix, dtype=np.complex128)
        _MPS_1Q_C(work, mat_c, True)
        return work
    if isinstance(site, np.ndarray) and isinstance(matrix, np.ndarray):
        kernel = get_compute_kernel()
        if kernel.policy.max_memory_mb is not None:
            kernel._workspace((matrix, site), site.shape)
        # (2, 2) @ (chi_L, 2, chi_R) -> (chi_L, 2, chi_R) via zero-copy batched BLAS matmul.
        return np.matmul(matrix, site)
    return get_compute_kernel().einsum("st,atb->asb", matrix, site)


def _contract_2q_block(left: np.ndarray, right: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    "Fuse adjacent MPS site contraction and 4x4 gate directly into (2*chi_L, 2*chi_R) SVD layout."
    rows, columns = 2 * left.shape[0], 2 * right.shape[2]
    if (
        _MPS_2Q_C is not None
        and isinstance(left, np.ndarray)
        and isinstance(right, np.ndarray)
        and left.dtype == np.complex128
        and right.dtype == np.complex128
        and max(left.shape + right.shape) <= 24
    ):
        left_c = np.ascontiguousarray(left, dtype=np.complex128)
        right_c = np.ascontiguousarray(right, dtype=np.complex128)
        mat_c = np.ascontiguousarray(matrix, dtype=np.complex128)
        out = np.empty((rows, columns), dtype=np.complex128)
        _MPS_2Q_C(left_c, right_c, mat_c, out, True)
        return out
    if (
        isinstance(left, np.ndarray)
        and isinstance(right, np.ndarray)
        and isinstance(matrix, np.ndarray)
    ):
        kernel = get_compute_kernel()
        if kernel.policy.max_memory_mb is not None:
            kernel._workspace((left, right, matrix), (rows, columns))
        chi_l, _, chi_m = left.shape
        chi_r = right.shape[2]
        # Contiguous ZGEMM: (chi_l*2, chi_m) @ (chi_m, 2*chi_r) -> (chi_l, 4, chi_r),
        # then batched 4x4 gate application (4, 4) @ (chi_l, 4, chi_r) -> (2*chi_l, 2*chi_r).
        theta = (left.reshape(chi_l * 2, chi_m) @ right.reshape(chi_m, 2 * chi_r)).reshape(
            chi_l, 4, chi_r
        )
        return np.matmul(matrix, theta).reshape(rows, columns)
    block = get_compute_kernel().einsum("asb,btc->astc", left, right)
    transformed = get_compute_kernel().einsum("uvst,astc->auvc", matrix.reshape(2, 2, 2, 2), block)
    return transformed.reshape(rows, columns)


def _routed(circuit, order, *, multisite=False, restore_order=False):
    """Maintain a logical-to-site permutation, including across remote gates."""
    position = [0] * len(order)
    for site, wire in enumerate(order):
        position[wire] = site

    def exchange(a, b):
        order[a], order[b] = order[b], order[a]
        position[order[a]], position[order[b]] = a, b

    for gate in circuit.operations:
        if gate.name == "barrier":
            continue
        qs = gate.qubits
        nq = len(qs)
        if nq == 1:
            yield gate, (position[qs[0]],)
            continue
        if nq > 2 and multisite:
            # Preserve existing site order and collect the selected wires into
            # one interval. Return the gate's declared wire order independently.
            selected = sorted(qs, key=position.__getitem__)
            start = position[selected[0]]
            for offset, wire in enumerate(selected[1:], 1):
                target = start + offset
                while position[wire] > target:
                    site = position[wire]
                    yield None, (site - 1, site)
                    exchange(site - 1, site)
            yield gate, tuple(position[q] for q in qs)
            continue
        if nq != 2:
            raise ResourceError("This MPS execution path requires one/two-wire gates.")
        a, b = position[qs[0]], position[qs[1]]
        if gate.name == "swap":
            exchange(a, b)
            continue
        step = 1 if a < b else -1
        while abs(a - b) > 1:
            yield None, (a, a + step)
            exchange(a, a + step)
            a += step
        yield gate, (a, b)

    if restore_order:
        for wire in range(len(order)):
            while position[wire] > wire:
                site = position[wire]
                yield None, (site - 1, site)
                exchange(site - 1, site)


def _interaction_order(circuit):
    """Pack frequent two-site interactions into disjoint open chains."""
    width = circuit.num_qubits
    counts = {}
    for gate in circuit.operations:
        if len(gate.qubits) == 2 and gate.name not in {"swap", "barrier"}:
            edge = tuple(sorted(gate.qubits))
            counts[edge] = counts.get(edge, 0) + 1
    neighbors = [[] for _ in range(width)]
    roots = list(range(width))

    def root(q):
        while roots[q] != q:
            roots[q] = roots[roots[q]]
            q = roots[q]
        return q

    for a, b in sorted(counts, key=lambda edge: (-counts[edge], edge)):
        if len(neighbors[a]) == 2 or len(neighbors[b]) == 2:
            continue
        x, y = root(a), root(b)
        if x != y:
            neighbors[a].append(b)
            neighbors[b].append(a)
            roots[y] = x
    ordered, seen = [], set()
    for start, linked in enumerate(neighbors):
        if len(linked) != 1 or start in seen:
            continue
        current, prev = start, None
        while current is not None:
            ordered.append(current)
            seen.add(current)
            other = next((q for q in neighbors[current] if q != prev), None)
            prev, current = current, other
    ordered.extend(q for q in range(width) if q not in seen)
    return tuple(ordered)


def _layout(
    circuit,
    max_bond_dimension,
    max_work,
    *,
    truncate=False,
    initial_order=None,
    initial_bonds=None,
    multisite=False,
    restore_order=False,
):
    width = circuit.num_qubits
    if width > max_work or len(circuit.operations) > max_work:
        return None, "MPS site or operation bookkeeping exceeds max_work."
    if circuit.has_effects:
        return None, "MPS requires a unitary circuit."
    if not multisite and any(len(g.qubits) > 2 and g.name != "barrier" for g in circuit.operations):
        return None, "MPS requires one/two-wire gates."
    order = list(range(width) if initial_order is None else initial_order)
    work, swaps, center, splits = len(circuit.operations), 0, 0, 0
    bonds = [1] * (width + 1) if initial_bonds is None else list(initial_bonds)
    maximum = max(bonds)
    if maximum > max_bond_dimension:
        return None, "Input bond dimension exceeds max_bond_dimension."
    payload = 256 * width + 32 * sum(a * b for a, b in zip(bonds[:-1], bonds[1:], strict=True))
    peak = payload + 128
    split_work, svd_work = 0, 0
    for op, wires in _routed(circuit, order, multisite=multisite, restore_order=restore_order):
        if op is None:
            swaps += 1
            work += 1
        if len(wires) >= 2 and truncate:
            a = min(wires)
            work += abs(a - center)
            center = a + len(wires) - 1
        if work > max_work:
            return None, "MPS routing and canonical movement exceed max_work."
        if len(wires) == 1:
            q = wires[0]
            peak = max(peak, payload + 128 * bonds[q] * bonds[q + 1])
            continue
        if len(wires) > 2:
            start, arity = min(wires), len(wires)
            end = start + arity
            dim = 1 << arity
            left, right = bonds[start], bonds[end]
            # Contract only the contiguous gate interval, including the
            # rectangular intermediate products and local gate matrix.
            largest = max(left * (1 << span) * bonds[start + span] for span in range(1, arity + 1))
            peak = max(peak, payload + 64 * dim * dim + 512 * largest + 1024)
            split_work += dim * dim * left * right
            for span in range(1, arity):
                split_work += left * (1 << span) * bonds[start + span] * 2 * bonds[start + span + 1]
            old_payload = 32 * sum(bonds[i] * bonds[i + 1] for i in range(start, end))
            work += arity - 2
            if work > max_work:
                return None, "MPS multi-site factorization exceeds max_work."
            partial = 0
            for cut in range(start + 1, end):
                rows = 2 * bonds[cut - 1]
                columns = (1 << (end - cut)) * right
                size = min(rows, columns)
                splits += 1
                factor_work = rows * columns * size
                if truncate:
                    svd_work += factor_work
                    size = min(size, max_bond_dimension)
                split_work += factor_work
                maximum = max(maximum, size)
                if size > max_bond_dimension:
                    return {
                        "max_bond": size,
                        "max_log2_bond": size.bit_length() - 1,
                        "workspace_bytes": None,
                        "analysis_complete": False,
                    }, "Exact bond dimension exceeds max_bond_dimension."
                peak = max(peak, payload + partial + 64 * dim * dim + 512 * rows * columns + 1024)
                partial += 32 * bonds[cut - 1] * size
                bonds[cut] = size
            new_payload = 32 * sum(bonds[i] * bonds[i + 1] for i in range(start, end))
            # Old sites can coexist with the newly split tensors.
            peak = max(peak, payload + new_payload + 64 * dim * dim)
            payload += new_payload - old_payload
            continue
        splits += 1
        cut = min(wires) + 1
        left, old, right = bonds[cut - 1], bonds[cut], bonds[cut + 1]
        # Exact splitting retains the full smaller dimension in either gauge.
        size = 2 * min(left, right)
        factor_work = 4 * left * right * size
        split_work += 4 * left * right * (old + 4)
        if truncate or left > right:
            split_work += factor_work
        if truncate:
            svd_work += factor_work
            size = min(size, max_bond_dimension)
        maximum = max(maximum, size)
        if size > max_bond_dimension:
            return {
                "max_bond": size,
                "max_log2_bond": size.bit_length() - 1,
                "workspace_bytes": None,
                "analysis_complete": False,
            }, "Exact bond dimension exceeds max_bond_dimension."
        # Includes both two-site contractions, SVD copies/output and a large
        # reserve for vendor LAPACK workspace. Small fixed matrices are extra.
        peak = max(peak, payload + 2048 * left * right + 1024)
        payload += 32 * (left + right) * (size - old)
        bonds[cut] = size
        peak = max(peak, payload)
    # Pauli transfer contractions retain at most a few bond-square buffers.
    peak = max(peak, payload + (512 if truncate else 256) * maximum * maximum + 1024)
    return {
        "max_bond": maximum,
        "max_log2_bond": maximum.bit_length() - 1,
        "workspace_bytes": peak,
        "resident_bytes": payload,
        "analysis_complete": True,
        "routing_swaps": swaps,
        "svd_work": svd_work,
        "split_work": split_work,
        "splits": splits,
        "truncation": "canonical_Schmidt" if truncate else "none_full_bond_retained",
    }, "Routed MPS tensor shapes and workspace admitted."


_FACTORIZATION_TORCH = ContextVar("openqml_mps_factorization_torch", default=None)


def _validate_factorization_device(device: str) -> str:
    if not isinstance(device, str):
        raise ValidationError("factorization_device must be a device string.")
    if device == "cpu":
        return device
    kind, sep, ordinal = device.partition(":")
    if kind not in ("cuda", "xpu") or (sep and (not ordinal.isascii() or not ordinal.isdigit())):
        raise ValidationError("Use cpu, cuda[:index] or xpu[:index] for MPS factorization.")
    return device


@contextmanager
def mps_factorization_device(
    device: str, *, native_qr_work_limit: int = 32768, accelerator_min_work: int = 1 << 20
):
    """Optionally offload large local factorizations; MPS remains host-resident.

    CUDA is the primary accelerator path (including PyTorch's ROCm CUDA alias);
    XPU is optional when the installed PyTorch build exposes it. Explicit device
    ordinals are preserved without changing the process-global current device.
    Work estimates control dispatch only, never the supported bond dimension.
    """
    _validate_factorization_device(device)
    native_qr_work_limit = integer(native_qr_work_limit, "native_qr_work_limit", 0)
    accelerator_min_work = integer(accelerator_min_work, "accelerator_min_work", 0)
    selected = None
    if device != "cpu":
        try:
            import torch
        except ImportError as exc:
            raise MissingDependencyError(
                "Install openqml[gpu] for accelerator MPS factorization."
            ) from exc
        requested = torch.device(device)
        module = getattr(torch, requested.type, None)
        if module is None or not module.is_available():
            raise BackendError(f"MPS factorization requires an available {requested.type} device.")
        index = module.current_device() if requested.index is None else requested.index
        if index < 0 or index >= module.device_count():
            raise BackendError(f"MPS factorization device {requested} is unavailable.")
        target = torch.device(requested.type, index)
        selected = (torch, target, module, accelerator_min_work)
    token = _FACTORIZATION_TORCH.set(selected)
    qr_token = _NATIVE_QR_WORK.set(native_qr_work_limit)
    try:
        yield
    finally:
        _NATIVE_QR_WORK.reset(qr_token)
        _FACTORIZATION_TORCH.reset(token)


def _mps_accelerator_factor(matrix: np.ndarray, method: str):
    selected = _FACTORIZATION_TORCH.get()
    if selected is None:
        return None
    torch, target, module, minimum_work = selected
    rows, cols = matrix.shape
    rank = min(rows, cols)
    # Arithmetic must amortize the host/device transfer and factor outputs.
    work = rows * cols * rank
    if work < max(minimum_work, 32 * (matrix.size + (rows + cols) * rank)):
        return None
    from ..runtime.environment import _torch_free_device_memory

    free_bytes = _torch_free_device_memory(torch, target, module)
    if free_bytes is None or 32 * matrix.nbytes > free_bytes:
        return None
    oom_types = tuple(
        cls
        for cls in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(module, "OutOfMemoryError", None),
        )
        if isinstance(cls, type) and issubclass(cls, BaseException)
    )
    try:
        device = torch.as_tensor(matrix, device=target, dtype=torch.complex128)
        kernel = get_compute_kernel()
        if method == "svd":
            factors = kernel.svd(device, xp=torch, backend="torch", full_matrices=False)
        else:
            factors = kernel.qr(device, xp=torch, backend="torch", mode="reduced")
        return tuple(t.detach().resolve_conj().resolve_neg().cpu().numpy() for t in factors)
    except oom_types:
        # A transient device allocation failure does not impose a width limit.
        return None


def _mps_qr(matrix):
    result = _mps_accelerator_factor(matrix, "qr")
    return np.linalg.qr(matrix, mode="reduced") if result is None else result


_SCIPY_SVD = None
_LAPACK_ZGESDD = None
_FLOAT64_TINY = np.finfo(np.float64).tiny
_SQRT_FLOAT64_TINY = math.sqrt(_FLOAT64_TINY)


def _get_scipy_svd():
    global _SCIPY_SVD
    if _SCIPY_SVD is None:
        from scipy.linalg import svd

        _SCIPY_SVD = svd
    return _SCIPY_SVD


def _svd_gesdd(block: np.ndarray, *, recompute=None):
    """Fast LAPACK gesdd SVD with automatic gesvd fallback on convergence failure."""
    result = _mps_accelerator_factor(block, "svd")
    if result is not None:
        return result
    global _LAPACK_ZGESDD
    svd = _get_scipy_svd()

    try:
        if min(block.shape) < 32:
            if block.dtype == np.complex128:
                if _LAPACK_ZGESDD is None:
                    from scipy.linalg.lapack import zgesdd

                    _LAPACK_ZGESDD = zgesdd
                # The direct LAPACK entry avoids NumPy's generalized ufunc
                # dispatch for frequent small MPS factorizations.
                u, singular, vh, info = _LAPACK_ZGESDD(
                    block, compute_uv=1, full_matrices=0, overwrite_a=0
                )
                if info == 0:
                    return u, singular, vh
                raise np.linalg.LinAlgError(f"gesdd failed with info={info}")
            return np.linalg.svd(block, full_matrices=False)
        return svd(
            block,
            full_matrices=False,
            check_finite=False,
            overwrite_a=recompute is not None,
            lapack_driver="gesdd",
        )
    except np.linalg.LinAlgError:
        try:
            return svd(
                recompute() if recompute is not None else block,
                full_matrices=False,
                check_finite=False,
                overwrite_a=recompute is not None,
                lapack_driver="gesvd",
            )
        except np.linalg.LinAlgError as exc:
            raise NumericalError("Singular-value decomposition did not converge.") from exc


def _schmidt_tail(singular):
    """Accumulate the smallest weights first and preserve nonzero subnormal tails."""
    ascending = singular[::-1]
    if ascending.size and ascending[0] < _SQRT_FLOAT64_TINY:
        with np.errstate(under="ignore"):
            weights = np.square(ascending, dtype=np.float64)
            tiny = (weights < _FLOAT64_TINY) & (ascending != 0)
            np.nextafter(weights, np.inf, out=weights, where=tiny)
    else:
        weights = np.square(ascending, dtype=np.float64)
    return np.cumsum(weights, out=weights)


def _hmt_qb_svd(
    block: np.ndarray,
    max_bond: int,
    tolerance: float | None,
    *,
    oversample: int = 12,
    n_iter: int = 1,
):
    """Deterministic Halko-Martinsson-Tropp QB-SVD with exact Frobenius residual verification.

    Returns ``(u, kept_singular, vh, discarded, size)`` when the verified range residual
    guarantees exact truncation accounting, or ``None`` to fall back to exact LAPACK gesdd.
    """
    rows, columns = block.shape
    min_dim = min(rows, columns)
    ell = min(min_dim, max_bond + oversample)
    if ell >= min_dim:
        return None
    total_weight = float(np.vdot(block, block).real)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        return None

    rng = np.random.default_rng([*block.shape, ell])
    if np.iscomplexobj(block):
        omega = rng.standard_normal((columns, ell)) + 1j * rng.standard_normal((columns, ell))
    else:
        omega = rng.standard_normal((columns, ell))

    # Randomized range finder with subspace power iterations.
    q, _ = np.linalg.qr(block @ omega, mode="reduced")
    for _ in range(n_iter):
        z, _ = np.linalg.qr(block.conj().T @ q, mode="reduced")
        q, _ = np.linalg.qr(block @ z, mode="reduced")

    b_proj = q.conj().T @ block
    # Subtraction of the total and captured weights loses small orthogonal components.
    residual = q @ b_proj
    residual -= block
    residual_weight = float(np.vdot(residual, residual).real)
    if residual_weight < np.finfo(float).tiny and np.any(residual):
        return None
    del residual

    # Verify sketch captured all significant spectrum; otherwise fall back to exact SVD.
    if tolerance is not None and tolerance > 0.0 and residual_weight > tolerance * total_weight:
        return None
    u_b, singular, vh = _svd_gesdd(b_proj)
    eps_floor = 64.0 * np.finfo(np.float64).eps * total_weight
    if max_bond < len(singular) and residual_weight > eps_floor:
        boundary_sq = float(singular[max_bond - 1] * singular[max_bond - 1])
        if boundary_sq > 0.0 and residual_weight > 0.5 * boundary_sq:
            return None

    # Tail weights include the exact orthogonal complement weight ||M - Q B||_F^2.
    tail = _schmidt_tail(singular) + residual_weight
    drop = (
        0 if tolerance is None else int(tail.searchsorted(tolerance * total_weight, side="right"))
    )
    size = min(max_bond, max(1, len(singular) - drop))
    kept = singular[:size]
    lost = float(tail[len(singular) - size - 1]) if size < len(singular) else residual_weight
    discarded = min(1.0, lost / total_weight)
    u = q @ u_b[:, :size]
    return u, kept, vh[:size, :], discarded, size


def _two_site(sites, qubits, matrix, max_bond, tolerance, *, center_left: bool = False):
    a, b = sorted(qubits)
    if qubits[0] != a:
        matrix = matrix.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    left, right = sites[a], sites[b]
    rows, columns = 2 * left.shape[0], 2 * right.shape[2]
    block = _contract_2q_block(left, right, matrix)
    kernel = get_compute_kernel()
    min_dim = min(rows, columns)
    if tolerance is None and min_dim <= max_bond:
        size = min_dim
        if kernel.policy.max_memory_mb is not None:
            kernel._workspace((block,), ((rows + columns) * size,))
        if not np.isfinite(block).all():
            raise NumericalError("Compute input or result is not finite.")
        if not center_left:
            if rows <= columns:
                # The left space fits on the bond: I @ block is already left-isometric.
                u, remainder = np.eye(rows, dtype=block.dtype), block
            else:
                try:
                    u, remainder = _mps_qr(block)
                except np.linalg.LinAlgError as exc:
                    raise NumericalError("MPS QR decomposition did not converge.") from exc
        else:
            if columns <= rows:
                u, remainder = block, np.eye(columns, dtype=block.dtype)
            else:
                try:
                    q, r = _mps_qr(block.T)
                except np.linalg.LinAlgError as exc:
                    raise NumericalError("MPS QR decomposition did not converge.") from exc
                u, remainder = r.T, q.T
        discarded = 0.0
    else:
        if kernel.policy.max_memory_mb is not None:
            kernel._workspace((block,), ((rows + columns + 1) * min_dim,))
        if not np.isfinite(block).all():
            raise NumericalError("Compute input or result is not finite.")
        hmt_res = None
        if min_dim >= 48 and max_bond <= min_dim // 3:
            hmt_res = _hmt_qb_svd(block, max_bond, tolerance)
        elif min_dim >= 96 and max_bond <= min_dim // 2 and tolerance == 0.0:
            hmt_res = _hmt_qb_svd(block, max_bond, tolerance)

        if hmt_res is not None:
            u, kept, vh_kept, discarded, size = hmt_res
        else:
            u_full, singular, vh_full = _svd_gesdd(
                block,
                recompute=lambda: _contract_2q_block(left, right, matrix),
            )
            tail = _schmidt_tail(singular)
            total_weight = float(tail[-1]) if tail.size > 0 else 0.0
            if not math.isfinite(total_weight) or total_weight <= 0.0:
                raise NumericalError(
                    "MPS SVD singular values collapsed to non-finite or zero norm."
                )
            drop = (
                0
                if tolerance is None
                else int(tail.searchsorted(tolerance * total_weight, side="right"))
            )
            size = min(max_bond, max(1, len(singular) - drop))
            discarded = (
                min(1.0, float(tail[len(singular) - size - 1]) / total_weight)
                if size < len(singular)
                else 0.0
            )
            u = u_full[:, :size]
            kept = singular[:size]
            vh_kept = vh_full[:size, :]

        kept_norm = float(np.linalg.norm(kept))
        if not math.isfinite(kept_norm) or kept_norm <= 0.0:
            raise NumericalError("MPS SVD singular values collapsed to non-finite or zero norm.")
        scaled = kept / kept_norm
        if center_left:
            u = u * scaled[None, :]
            remainder = vh_kept
        else:
            remainder = scaled[:, None] * vh_kept
    sites[a] = np.ascontiguousarray(u).reshape(left.shape[0], 2, size)
    sites[b] = np.ascontiguousarray(remainder).reshape(size, 2, right.shape[2])
    return discarded, size


def _ordered_multisite_matrix(matrix, wires):
    """Move local matrix row/column bits into increasing physical site order."""
    arity = len(wires)
    permutation = tuple(sorted(range(arity), key=wires.__getitem__))
    if permutation == tuple(range(arity)):
        return matrix
    # Permute basis indices instead of materializing a rank-2*arity tensor.
    # This also works on array runtimes with a fixed maximum number of axes.
    source = np.arange(matrix.shape[-1], dtype=np.intp)
    order = np.zeros_like(source)
    for site, original in enumerate(permutation):
        order |= ((source >> (arity - 1 - site)) & 1) << (arity - 1 - original)
    if hasattr(matrix, "index_select"):
        import torch

        indices = torch.as_tensor(order, dtype=torch.long, device=matrix.device)
        return matrix.index_select(-2, indices).index_select(-1, indices)
    return np.take(np.take(matrix, order, axis=-2), order, axis=-1)


def _interval_tensor(sites, start, end):
    """Contract a contiguous interval into (left bond, physical space, right bond)."""
    left = sites[start].shape[0]
    block = sites[start].reshape(2 * left, -1)
    for site in sites[start + 1 : end]:
        block = (block @ site.reshape(site.shape[0], -1)).reshape(
            block.shape[0] * 2, site.shape[-1]
        )
    return block.reshape(left, 1 << (end - start), sites[end - 1].shape[-1])


def _multisite_rank_bound(left, right, arity):
    """Largest full rank of successive exact splits, using only boundary bonds."""
    peak = 1
    for remaining in range(arity - 1, 0, -1):
        left = min(2 * left, (1 << remaining) * right)
        peak = max(peak, left)
    return peak


def _multi_site(sites, wires, matrix, max_bond, tolerance, *, cutoff=None, normalize=True):
    """Apply a local gate without expanding the rest of the MPS register.

    Yield each split's Schmidt loss and retained rank, in left-to-right order.
    """
    start, arity = min(wires), len(wires)
    end = start + arity
    left, right = sites[start].shape[0], sites[end - 1].shape[-1]
    matrix = _ordered_multisite_matrix(matrix, wires)
    block = matrix @ _interval_tensor(sites, start, end)
    for index in range(start, end - 1):
        rows = 2 * left
        block = block.reshape(rows, -1)
        columns = block.shape[1]
        if not np.isfinite(block).all():
            raise NumericalError("MPS multi-site contraction produced nonfinite results.")
        size = min(rows, columns)
        loss = 0.0
        if tolerance is None and size <= max_bond:
            if rows <= columns:
                u, rem = np.eye(rows, dtype=block.dtype), block
            else:
                try:
                    u, rem = _mps_qr(block)
                except np.linalg.LinAlgError as exc:
                    raise NumericalError(
                        "MPS multi-site QR decomposition did not converge."
                    ) from exc
        else:
            current = min(tolerance, cutoff()) if cutoff is not None else tolerance
            u, singular, vh = _svd_gesdd(block)
            tail = _schmidt_tail(singular)
            total = float(tail[-1])
            if not math.isfinite(total) or (normalize and total <= 0):
                raise NumericalError("MPS multi-site factorization lost the state norm.")
            drop = 0 if current is None else int(tail.searchsorted(current * total, side="right"))
            size = min(max_bond, max(1, len(singular) - drop)) if total else 1
            loss = (
                float(tail[len(singular) - size - 1] / total)
                if total and size < len(singular)
                else 0.0
            )
            u, kept = u[:, :size], singular[:size]
            if normalize:
                kept = kept / np.linalg.norm(kept)
            rem = kept[:, None] * vh[:size]
        sites[index] = np.ascontiguousarray(u).reshape(left, 2, size)
        block, left = rem, size
        yield min(max(loss, 0.0), 1.0), size
    sites[end - 1] = np.ascontiguousarray(block).reshape(left, 2, right)


def _gate_splits(sites, wires, matrix, max_bond, tolerance):
    if len(wires) == 2:
        return (_two_site(sites, wires, matrix, max_bond, tolerance),)
    return _multi_site(sites, wires, matrix, max_bond, tolerance)


def _gate_rank_bound(sites, wires):
    return _multisite_rank_bound(
        sites[min(wires)].shape[0], sites[max(wires)].shape[-1], len(wires)
    )


def _apply_unnormalized_gate(sites, wires, matrix, max_bond, tolerance):
    if len(wires) == 2:
        _mps_apply_two_site_unnormalized(sites, wires, matrix, max_bond, tolerance)
    else:
        for _ in _multi_site(sites, wires, matrix, max_bond, tolerance, normalize=False):
            pass


def _move_center(sites, center, target):
    # Thin QR moves the orthogonality center without changing the state.
    move_c = _MPS_MOVE_C
    while center < target:
        cur = sites[center]
        nxt = sites[center + 1]
        left, _, right = cur.shape
        if right == 1:
            norm = float(np.linalg.norm(cur))
            if norm > 0.0:
                sites[center] = cur / norm
                sites[center + 1] = nxt * norm
            else:
                sites[center] = np.eye(2 * left, 1, dtype=cur.dtype).reshape(left, 2, 1)
                sites[center + 1] = np.zeros_like(nxt)
        elif 2 * left <= right:
            # Left index space already fits on the bond: I is left-isometric without QR.
            k = 2 * left
            sites[center] = np.eye(k, dtype=cur.dtype).reshape(left, 2, k)
            sites[center + 1] = (cur.reshape(k, right) @ nxt.reshape(right, -1)).reshape(
                k, 2, nxt.shape[2]
            )
        elif (
            move_c is not None
            and isinstance(cur, np.ndarray)
            and isinstance(nxt, np.ndarray)
            and cur.dtype == np.complex128
            and nxt.dtype == np.complex128
            and _native_center_preferred(cur, nxt, 1)
        ):
            k = min(2 * left, right)
            cur_c = np.ascontiguousarray(cur, dtype=np.complex128)
            nxt_c = np.ascontiguousarray(nxt, dtype=np.complex128)
            out_cur = np.empty((left, 2, k), dtype=np.complex128)
            out_nxt = np.empty((k, 2, nxt_c.shape[2]), dtype=np.complex128)
            move_c(cur_c, nxt_c, out_cur, out_nxt, 1, True)
            sites[center] = out_cur
            sites[center + 1] = out_nxt
        else:
            q, r = _mps_qr(cur.reshape(2 * left, right))
            k = q.shape[1]
            sites[center] = np.ascontiguousarray(q).reshape(left, 2, k)
            sites[center + 1] = (r @ nxt.reshape(right, -1)).reshape(k, 2, nxt.shape[2])
        center += 1
    while center > target:
        cur = sites[center]
        prv = sites[center - 1]
        left, _, right = cur.shape
        if left == 1:
            norm = float(np.linalg.norm(cur))
            if norm > 0.0:
                sites[center] = cur / norm
                sites[center - 1] = prv * norm
            else:
                sites[center] = np.eye(1, 2 * right, dtype=cur.dtype).reshape(1, 2, right)
                sites[center - 1] = np.zeros_like(prv)
        elif 2 * right <= left:
            # Right index space already fits on the bond: I is right-isometric without QR.
            k = 2 * right
            sites[center] = np.eye(k, dtype=cur.dtype).reshape(k, 2, right)
            sites[center - 1] = (prv.reshape(-1, left) @ cur.reshape(left, k)).reshape(
                prv.shape[0], 2, k
            )
        elif (
            move_c is not None
            and isinstance(cur, np.ndarray)
            and isinstance(prv, np.ndarray)
            and cur.dtype == np.complex128
            and prv.dtype == np.complex128
            and _native_center_preferred(cur, prv, -1)
        ):
            k = min(left, 2 * right)
            cur_c = np.ascontiguousarray(cur, dtype=np.complex128)
            prv_c = np.ascontiguousarray(prv, dtype=np.complex128)
            out_cur = np.empty((k, 2, right), dtype=np.complex128)
            out_prv = np.empty((prv_c.shape[0], 2, k), dtype=np.complex128)
            move_c(cur_c, prv_c, out_cur, out_prv, -1, True)
            sites[center] = out_cur
            sites[center - 1] = out_prv
        else:
            q, r = _mps_qr(cur.reshape(left, 2 * right).T)
            k = q.shape[1]
            sites[center] = np.ascontiguousarray(q.T).reshape(k, 2, right)
            sites[center - 1] = (prv.reshape(-1, left) @ r.T).reshape(prv.shape[0], 2, k)
        center -= 1


def _shift_center_to_pair(sites, center: int, a: int, b: int) -> None:
    """Shift orthogonality center into {a, b} with minimal QR steps."""
    if center < a:
        _move_center(sites, center, a)
    elif center > b:
        _move_center(sites, center, b)


def mps_encode_amplitudes(
    values,
    *,
    num_qubits=None,
    max_bond_dimension=None,
    cutoff=0.0,
    max_memory_mb=256,
    max_work=None,
):
    """Normalize a finite real or complex vector and split it into qubit MPS cores.

    A non-power-of-two input is zero-padded to its next power of two. Extra
    leading qubits are product zeros. The result's truncation_error is the
    norm of the discarded component before the final renormalization.
    """
    from .tensor_train import TensorTrainState, tt_from_dense

    try:
        data = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise ValidationError("Amplitude data must be a finite numeric vector.") from exc
    if data.ndim != 1 or not data.size or data.dtype.kind not in "iufc":
        raise ValidationError("Amplitude data must be a nonempty real or complex vector.")
    active = max(1, (data.size - 1).bit_length())
    width = active if num_qubits is None else integer(num_qubits, "num_qubits", 1)
    if width < active:
        raise ValidationError("The data does not fit in the specified qubit register.")
    rank_limit = (
        None if max_bond_dimension is None else integer(max_bond_dimension, "max_bond_dimension", 1)
    )
    if max_work is not None:
        max_work = integer(max_work, "max_work", 1)
    cutoff = real(cutoff)
    if cutoff < 0:
        raise ValidationError("cutoff must be nonnegative.")
    kernel = get_compute_kernel()
    reserve = data.nbytes + 320 * width
    peak, retained, work, rank = reserve + 64 * (1 << active), 0, 0, 1
    for site in range(active - 1):
        rows, cols = 2 * rank, 1 << (active - 1 - site)
        smaller = min(rows, cols)
        next_rank = smaller if rank_limit is None else min(rank_limit, smaller)
        peak = max(peak, reserve + retained + 128 * rows * cols + 64 * smaller**2)
        work += rows * cols * smaller
        retained += 16 * rows * next_rank
        rank = next_rank
    kernel.admit(peak, max_memory_mb, itemsize=1, work=work, max_work=max_work)
    if not np.isfinite(data).all():
        raise ValidationError("Amplitude data must be finite.")
    dtype = np.complex128 if np.iscomplexobj(data) else np.float64
    real_part = np.asarray(data.real, dtype=np.float64)
    imag_part = np.asarray(data.imag, dtype=np.float64)
    scale = max(float(np.max(np.abs(real_part))), float(np.max(np.abs(imag_part))))
    if not math.isfinite(scale):
        raise ValidationError("Amplitude data exceeds float64 precision.")
    if not scale:
        raise ValidationError("A zero vector cannot be normalized as an amplitude state.")
    amplitudes = np.zeros(1 << active, dtype=dtype)
    amplitudes[: data.size].real = real_part / scale
    if np.iscomplexobj(data):
        amplitudes[: data.size].imag = imag_part / scale
    amplitudes /= np.linalg.norm(amplitudes)
    tt = tt_from_dense(amplitudes, max_bond_dim=rank_limit, cutoff=cutoff)
    cores = tt.cores.copy()
    norm = float(np.linalg.norm(cores[-1]))
    if not math.isfinite(norm) or norm == 0:
        raise ResourceError("The requested Schmidt truncation removed the amplitude state.")
    cores[-1] = cores[-1] / norm
    zero = np.array([[[1], [0]]], dtype=dtype)
    return TensorTrainState(
        [zero.copy() for _ in range(width - active)] + cores, truncation_error=tt.truncation_error
    )


@dataclass(frozen=True)
class MPSReadout:
    """Observable values and truncation-only error bounds in input order."""

    values: tuple[float, ...]
    absolute_error_bounds: tuple[float, ...]
    trace_distance_bound: float
    max_bond_dimension: int
    routing_swaps: int
    simulated_wires: tuple[int, ...] | None = None
    readout_transfers: int = 0
    discarded_weight: float = 0.0


def _admit_layout(backend, circuit, budget, work_limit, bond_limit, tolerance, input_bonds=None):
    profile, reason = _layout(
        circuit,
        bond_limit,
        work_limit,
        truncate=tolerance is not None,
        initial_bonds=input_bonds,
        multisite=True,
    )
    initial_order = range(circuit.num_qubits)
    inputs = len(circuit.operations)
    if (
        input_bonds is None
        and backend.layout == "auto"
        and 384 * (circuit.num_qubits + inputs) <= budget
        and 4 * circuit.num_qubits + inputs * (4 + inputs.bit_length()) <= work_limit
    ):
        candidate = _interaction_order(circuit)
        if any(q != i for i, q in enumerate(candidate)):
            trial, trial_reason = _layout(
                circuit,
                bond_limit,
                work_limit,
                truncate=tolerance is not None,
                initial_order=candidate,
                multisite=True,
            )

            def score(p):
                if p is None or not p["analysis_complete"]:
                    return (True, True)
                return (
                    False,
                    p["workspace_bytes"] > budget,
                    p["split_work"],
                    p["routing_swaps"],
                    p["workspace_bytes"],
                )

            if score(trial) < score(profile):
                initial_order, profile, reason = candidate, trial, trial_reason
    if profile is None or not profile["analysis_complete"]:
        raise ResourceError("MPS admission rejected the circuit: " + reason)
    if profile["workspace_bytes"] > budget:
        raise ResourceError("Routed MPS working tensors exceed max_memory_mb.")
    return profile, initial_order


def _evolve_sites(
    circuit, sites, order, bond_limit, tolerance, controller, input_bonds, *, restore_order=False
):
    from .dense import _FIXED, _gate_matrix, _TensorOps

    ops, center, angle = _TensorOps(), 0, 0.0
    peak = 1 if input_bonds is None else max(input_bonds)
    total_discarded = 0.0
    for gate, wires in _routed(circuit, order, multisite=True, restore_order=restore_order):
        matrix = (
            _FIXED["swap"]
            if gate is None
            else _gate_matrix(
                gate.name,
                tuple(v.evaluate({}) for v in gate.params),
                ops,
                gate.matrix,
            )
        )
        if len(wires) == 1:
            q = wires[0]
            sites[q] = _apply_1q_site(sites[q], matrix, in_place=True)
        else:
            a_w = min(wires)
            if tolerance is not None:
                if len(wires) == 2:
                    _shift_center_to_pair(sites, center, a_w, a_w + 1)
                else:
                    _move_center(sites, center, a_w)
                center = a_w + len(wires) - 1
            if len(wires) == 2:
                cutoff = (
                    min(tolerance, controller.cutoff()) if controller is not None else tolerance
                )
                updates = (_two_site(sites, wires, matrix, bond_limit, cutoff),)
            else:
                updates = _multi_site(
                    sites,
                    wires,
                    matrix,
                    bond_limit,
                    tolerance,
                    cutoff=None if controller is None else controller.cutoff,
                )
            for weight, size in updates:
                if controller is not None:
                    controller.record(weight)
                total_discarded += max(float(weight), 0.0)
                angle += math.asin(math.sqrt(min(max(weight, 0.0), 1.0)))
                peak = max(peak, size)
    distance = math.sin(min(angle, math.pi / 2))
    return distance, peak, total_discarded


def _canonical_mps_layout(circuit, max_bond_dimension, budget):
    """Plan the complete state, including restoring canonical logical wire order."""
    _require_circuit(circuit)
    if circuit.parameters or circuit.has_effects:
        raise ValidationError("Canonical MPS state preparation requires a bound unitary circuit.")
    if 256 * circuit.num_qubits + 512 * len(circuit.operations) > budget:
        raise ResourceError("Canonical MPS planning exceeds memory.")
    cap = MPSBackend(max_bond_dimension=max_bond_dimension)._effective_bond_limit(budget)
    profile, reason = _layout(circuit, cap, math.inf, multisite=True, restore_order=True)
    if profile is None or not profile["analysis_complete"]:
        raise ResourceError("Canonical MPS admission rejected the circuit: " + reason)
    if profile["workspace_bytes"] > budget:
        raise ResourceError("Canonical MPS tensors exceed memory.")
    return profile


def _canonical_mps_state(circuit, max_bond_dimension=None, *, budget=None):
    """Exact state in source wire order using the same variable-arity MPS engine."""
    if budget is None:
        budget = resolve_memory_budget_bytes()
    profile = _canonical_mps_layout(circuit, max_bond_dimension, budget)
    order = list(range(circuit.num_qubits))
    sites = [np.array([[[1], [0]]], dtype=np.complex128) for _ in order]
    _evolve_sites(
        circuit,
        sites,
        order,
        profile["max_bond"],
        None,
        None,
        None,
        restore_order=True,
    )
    phase = real(circuit.global_phase.evaluate({}))
    if phase:
        sites[0] *= np.exp(1j * phase)
    return sites


@dataclass(frozen=True)
class MPSBackend:
    """Route unitary gates on an MPS; None bond limit derives capacity from memory."""

    name: str = "mps"
    max_bond_dimension: int | None = None
    max_operations: int | None = None
    max_work: int | None = None
    capabilities: BackendCapabilities = BackendCapabilities(
        gates=UNITARY_GATES,
        native_expectations=True,
        deterministic_expectations=True,
        exact_expectations=True,
        sparse_observables=True,
        native_sampling=True,
        classical_writes=True,
    )
    max_discarded_weight: float | None = None
    layout: str = "source"
    device: str = "cpu"
    cuda_truncation: str = "svd"

    def __post_init__(self):
        if self.layout not in ("source", "auto"):
            raise ValidationError("MPS layout must be source or auto.")
        if self.cuda_truncation not in ("svd", "randomized"):
            raise ValidationError("cuda_truncation must be 'svd' or 'randomized'.")
        if not isinstance(self.device, str) or (
            self.device not in ("cpu", "cuda")
            and not (
                self.device.startswith("cuda:")
                and self.device[5:].isascii()
                and self.device[5:].isdigit()
            )
        ):
            raise ValidationError("MPS device must be 'cpu', 'cuda', or 'cuda:<index>'.")
        if self.max_bond_dimension is not None:
            integer(self.max_bond_dimension, "max_bond_dimension", 1)
        for name in ("max_operations", "max_work"):
            if getattr(self, name) is not None:
                integer(getattr(self, name), name, 1)
        if self.max_discarded_weight is not None:
            tolerance = real(self.max_discarded_weight)
            if not 0 <= tolerance < 1:
                raise ValidationError("max_discarded_weight must be in [0, 1).")
            object.__setattr__(self, "max_discarded_weight", tolerance)
            object.__setattr__(
                self,
                "capabilities",
                replace(self.capabilities, exact_expectations=False, native_sampling=False),
            )
        if self.device != "cpu":
            object.__setattr__(
                self, "capabilities", replace(self.capabilities, native_sampling=False)
            )

    def _effective_bond_limit(self, budget: int) -> int:
        # Every admitted plan reserves at least 256 bytes per bond-square
        # entry for transfer workspaces. The planner also budgets every site
        # and factorization; this ceiling is derived, not a fixed rank/width.
        budget_rank = max(1, math.isqrt(budget // 256))
        if self.max_bond_dimension is None:
            return budget_rank
        return min(self.max_bond_dimension, budget_rank)

    def _effective_operation_limit(self, budget: int) -> int:
        capacity = max(1, budget // 512)
        return capacity if self.max_operations is None else min(capacity, self.max_operations)

    @property
    def _work_limit(self):
        return math.inf if self.max_work is None else self.max_work

    def readout(
        self,
        circuit,
        observables,
        *,
        options=None,
        absolute_error=None,
        strict=True,
        initial_state=None,
    ):
        """Reduce sparse readouts to their union cone and optionally bound Schmidt loss."""
        from ._mps_readout import projector_word, read_words, readout_word, sparse_readout_cone
        from .batch import _observables

        _require_circuit(circuit)
        options = ExecutionOptions() if options is None else options
        if not isinstance(options, ExecutionOptions):
            raise ValidationError("options must be ExecutionOptions.")
        if circuit.has_effects or circuit.has_runtime_control:
            raise ResourceError("MPS requires a unitary circuit.")
        operations_limit = self.max_operations
        if operations_limit is None:
            operations_limit = max(1, len(circuit.operations))
        _check_circuit_limits(circuit, max_operations=operations_limit)
        if circuit.parameters:
            raise ValidationError("Bind parameters before numeric MPS execution.")
        if options.max_qubits is not None and circuit.num_qubits > options.max_qubits:
            raise ResourceError("MPS source exceeds the explicit max_qubits limit.")
        budget = get_compute_kernel()._prepare_budget(options.max_memory_mb).max_bytes
        bond_limit = self._effective_bond_limit(budget)
        work_limit = self._work_limit
        if self.max_operations is None and 512 * len(circuit.operations) > budget:
            raise ResourceError("MPS circuit planning exceeds max_memory_mb.")
        observables = _observables(
            observables, (circuit,), max_items=min(work_limit, budget // 8), allow_sparse=True
        )
        if self.device != "cpu":
            from ._mps_cuda import cuda_device, resident_readout
            from ._readout_error import readout_targets

            if type(strict) is not bool:
                raise ValidationError("strict must be boolean.")
            targets = (
                None
                if absolute_error is None
                else readout_targets(absolute_error, len(observables))
            )
            torch, device = cuda_device(self.device)
            result = resident_readout(
                self,
                (circuit,),
                observables,
                options,
                torch,
                device,
                initial=initial_state,
                truncate=absolute_error is not None or self.max_discarded_weight is not None,
            )[0]
            if (
                strict
                and targets is not None
                and any(
                    bound > target
                    for bound, target in zip(result.absolute_error_bounds, targets, strict=True)
                )
            ):
                raise ResourceError(
                    "MPS bond or workspace did not meet the requested readout tolerance."
                )
            return result
        simulated_wires = None
        input_bonds = None
        if initial_state is not None:
            from .tensor_train import TensorTrainState

            if (
                not isinstance(initial_state, TensorTrainState)
                or initial_state.n_sites != circuit.num_qubits
                or any(dim != 2 for dim in initial_state.phys_dims)
            ):
                raise ValidationError("initial_state must be a qubit MPS of the circuit width.")
            input_bonds = (1, *initial_state.bond_dims, 1)
            if 64 * sum(core.size for core in initial_state.cores) > budget:
                raise ResourceError("Initial MPS workspace exceeds max_memory_mb.")
            observables = tuple(
                SparseHamiltonian(
                    tuple(
                        SparsePauliString(circuit.num_qubits, _pauli_sites(term), term.coefficient)
                        for term in _pauli_terms(observable)
                    )
                )
                for observable in observables
            )
        elif any(isinstance(ob, (SparsePauliString, SparseHamiltonian)) for ob in observables):
            circuit, observables, simulated_wires, budget = sparse_readout_cone(
                circuit,
                observables,
                max_work=work_limit,
                budget=budget,
            )
        elif sum(len(_pauli_terms(o)) for o in observables) * circuit.num_qubits > work_limit:
            raise ResourceError("MPS readout descriptions exceed max_work.")
        # Allow for order/inverse maps, bond counts and site references before planning.
        if 256 * circuit.num_qubits > budget:
            raise ResourceError("MPS site bookkeeping exceeds max_memory_mb.")
        tolerance = self.max_discarded_weight
        if type(strict) is not bool:
            raise ValidationError("strict must be boolean.")
        if absolute_error is not None and tolerance is None:
            tolerance = 1.0
        profile, initial_order = _admit_layout(
            self, circuit, budget, work_limit, bond_limit, tolerance, input_bonds
        )
        controller = None
        if absolute_error is not None:
            from ._readout_error import ReadoutErrorBudget

            controller = ReadoutErrorBudget(
                circuit,
                observables,
                absolute_error,
                profile["splits"],
                work_limit,
                budget - profile["workspace_bytes"],
                initial_order,
            )
        order = list(initial_order)
        if initial_state is None:
            sites = [np.array([[[1], [0]]], dtype=complex) for _ in order]
        else:
            if not math.isclose(initial_state.norm(), 1.0, rel_tol=1e-10, abs_tol=1e-10):
                raise ValidationError("initial_state must have unit norm.")
            canonical = initial_state if tolerance is None else initial_state.canonicalize(center=0)
            sites = [
                np.array(core, dtype=np.complex128, order="C", copy=True)
                for core in canonical.cores
            ]
        distance, peak, total_discarded = _evolve_sites(
            circuit, sites, order, bond_limit, tolerance, controller, input_bonds
        )
        targets = achieved = None
        if controller is not None:
            targets, achieved = controller.targets, controller.used
            del controller
        terms_by_output = tuple(map(_pauli_terms, observables))
        projectors = tuple(projector_word(row) for row in terms_by_output)
        words = {}
        for row, projector in zip(terms_by_output, projectors, strict=True):
            if projector is not None:
                words[projector] = None
            else:
                for term in row:
                    if term.coefficient and (word := readout_word(term)):
                        words[word] = None
        cache, transfers = read_words(
            sites, order, words, budget - profile["workspace_bytes"], max_work=work_limit
        )
        values, bounds = [], []
        for terms, projector in zip(terms_by_output, projectors, strict=True):
            if projector is not None:
                values.append(cache[projector])
                bounds.append(distance)
                continue
            value, norm = 0.0, 0.0
            for term in terms:
                if not term.coefficient:
                    continue
                word = readout_word(term)
                if not word:
                    value += term.coefficient
                    continue
                value += term.coefficient * cache[word]
                norm += abs(term.coefficient)
            if not math.isfinite(value) or not math.isfinite(norm):
                raise ValidationError("MPS observable exceeds finite precision.")
            values.append(value)
            bounds.append(2 * distance * norm)
        if achieved is not None:
            bounds = np.minimum(bounds, achieved)
        if strict and targets is not None and np.any(np.asarray(bounds) > targets):
            raise ResourceError(
                "MPS bond or workspace did not meet the requested readout tolerance."
            )
        return MPSReadout(
            tuple(float(v) for v in values),
            tuple(float(b) for b in bounds),
            float(distance),
            int(peak),
            int(profile["routing_swaps"]),
            simulated_wires=simulated_wires,
            readout_transfers=int(transfers),
            discarded_weight=float(total_discarded),
        )

    def _sample_bits(self, circuit, keep, shots, rng, budget):
        """Evolve once and stream selected logical bits from the shared sampler."""
        from ..ir.compiler import decompose
        from ._mps_sampling import _CanonicalMPSSampler

        if not self.capabilities.native_sampling or circuit.has_effects or circuit.parameters:
            raise ValidationError("MPS sampling requires an exact CPU unitary circuit.")
        circuit = decompose(
            circuit,
            basis=self.capabilities.gates,
            max_operations=self._effective_operation_limit(budget),
        )
        if 256 * circuit.num_qubits > budget:
            raise ResourceError("MPS site bookkeeping exceeds max_memory_mb.")
        bond_limit = self._effective_bond_limit(budget)
        _, initial_order = _admit_layout(self, circuit, budget, self._work_limit, bond_limit, None)
        order = list(initial_order)
        sites = [np.array([[[1.0], [0.0]]], dtype=complex) for _ in order]
        _evolve_sites(circuit, sites, order, bond_limit, None, None, None)
        resident = sum(site.nbytes + 256 for site in sites)
        rank = max(max(site.shape) for site in sites)
        if resident + 512 * rank**2 > budget:
            raise ResourceError("MPS measurement canonicalization exceeds max_memory_mb.")
        for k in range(len(sites) - 1, 0, -1):
            _move_center(sites, k, k - 1)
        inverse = [0] * len(order)
        for pos, wire in enumerate(order):
            inverse[wire] = pos
        selected = [inverse[q] for q in keep]
        # Reserve the selected-bit output and bit-packing scratch in addition
        # to the complete joint measurement batch.
        sampler = _CanonicalMPSSampler(sites, (budget - resident) * 3 // 4)
        for block in sampler.batches(shots, rng):
            yield block[:, selected]

    def sample_batch(self, circuits, shots, *, options):
        """Sample exact terminal circuit records without dense statevectors."""
        from ._sparse_sampling import sample_components

        if not self.capabilities.native_sampling:
            raise ValidationError("MPS sampling requires the exact CPU backend.")
        shots = integer(shots, "shots", 1)
        if not isinstance(options, ExecutionOptions):
            raise ValidationError("options must be ExecutionOptions.")
        available = get_compute_kernel()._prepare_budget(options.max_memory_mb).max_bytes
        result = []
        for i, circuit in enumerate(circuits):
            _require_circuit(circuit)
            if options.max_qubits is not None and circuit.num_qubits > options.max_qubits:
                raise ResourceError("Circuit exceeds the requested qubit limit.")
            if available <= 0:
                raise ResourceError("MPS sample batch exceeds max_memory_mb.")
            local = replace(
                options,
                max_memory_mb=available / 2**20,
                seed=None if options.seed is None else options.seed + i,
            )
            counts = sample_components(circuit, shots, local, None, mps=self)
            if counts is None:
                raise ValidationError(
                    "MPS sampling requires a unitary circuit with terminal writes."
                )
            available -= sum(len(bits) + 128 for bits in counts) + 128
            if available < 0:
                raise ResourceError("MPS sample batch exceeds max_memory_mb.")
            result.append(counts)
        return result

    def expectations_batch(self, circuits, observables, *, options):
        from .batch import _observables

        observables = _observables(observables, circuits, allow_sparse=True)
        if not circuits:
            return np.empty((0, len(observables)))
        budget = get_compute_kernel()._prepare_budget(options.max_memory_mb).max_bytes
        if len(circuits) * len(observables) * 48 > budget:
            raise ResourceError("MPS batch readout output exceeds max_memory_mb.")
        if self.device == "cpu":
            reports = (self.readout(circuit, observables, options=options) for circuit in circuits)
        else:
            from ._mps_cuda import cuda_device, resident_readout

            torch, device = cuda_device(self.device)
            reports = resident_readout(
                self,
                circuits,
                observables,
                options,
                torch,
                device,
                truncate=self.max_discarded_weight is not None,
            )
        values = []
        for result in reports:
            if self.max_discarded_weight is not None and result.trace_distance_bound > (
                math.sqrt(self.max_discarded_weight) * (1 + 16 * np.finfo(float).eps)
            ):
                raise ResourceError(
                    "MPS truncation exceeds max_discarded_weight. Use readout() for error bounds."
                )
            values.append(result.values)
        return np.asarray(values)


@dataclass(frozen=True)
class CutEntanglement:
    """Exact bipartition Schmidt spectrum and entanglement entropies at MPS cut `cut`."""

    cut: int
    left_wires: tuple[int, ...]
    right_wires: tuple[int, ...]
    bond_dimension: int
    effective_rank: int
    schmidt_values: tuple[float, ...]
    von_neumann_entropy: float
    renyi2_entropy: float


@dataclass(frozen=True)
class MPSEntanglementReport:
    """Bipartition entanglement spectrum and certified truncation fidelity bounds for an MPS."""

    cuts: tuple[CutEntanglement, ...]
    wire_order: tuple[int, ...]
    max_bond_dimension: int
    peak_bond_dimension: int
    max_von_neumann_entropy: float
    max_renyi2_entropy: float
    product_fidelity_bound: float
    certified_fidelity_lower_bound: float
    trace_distance_bound: float
    truncation_steps: int
    routing_swaps: int
    log_base: float


def mps_entanglement_report(
    circuit,
    *,
    backend=None,
    options=None,
    log_base: float = 2.0,
    rank_tol: float = 1e-12,
    include_schmidt_values: bool = True,
) -> MPSEntanglementReport:
    "Evolve a circuit and report Schmidt spectra, entropies, and fidelity bounds."
    if log_base <= 0.0 or log_base == 1.0 or not math.isfinite(log_base):
        raise ValidationError("log_base must be finite, positive, and not equal to 1.0.")
    if rank_tol < 0.0 or not math.isfinite(rank_tol):
        raise ValidationError("rank_tol must be finite and non-negative.")

    from .._math import as_ir_circuit
    from .dense import _FIXED, _gate_matrix, _TensorOps

    circ = as_ir_circuit(circuit)
    if circ.has_runtime_control or circ.has_effects:
        raise ValidationError(
            "mps_entanglement_report supports pure unitary circuits without runtime "
            "control/effects."
        )
    if circ.parameters:
        raise ValidationError("mps_entanglement_report requires bound numeric parameters.")

    mps = backend if backend is not None else MPSBackend()
    opts = options if options is not None else ExecutionOptions()
    if not isinstance(opts, ExecutionOptions):
        raise ValidationError("options must be ExecutionOptions.")
    operations_limit = mps.max_operations
    if operations_limit is None:
        operations_limit = max(1, len(circ.operations))
    _check_circuit_limits(circ, max_operations=operations_limit)
    if opts.max_qubits is not None and circ.num_qubits > opts.max_qubits:
        raise ResourceError("MPS source exceeds the explicit max_qubits limit.")
    tolerance = mps.max_discarded_weight
    budget = get_compute_kernel()._prepare_budget(opts.max_memory_mb).max_bytes
    if 256 * circ.num_qubits > budget:
        raise ResourceError("MPS site bookkeeping exceeds max_memory_mb.")
    bond_limit = mps._effective_bond_limit(budget)
    work_limit = mps._work_limit
    if mps.max_operations is None and 512 * len(circ.operations) > budget:
        raise ResourceError("MPS circuit planning exceeds max_memory_mb.")

    initial_order = tuple(range(circ.num_qubits))
    profile, reason = _layout(
        circ,
        bond_limit,
        work_limit,
        truncate=tolerance is not None,
        initial_order=initial_order,
        multisite=True,
    )
    inputs = len(circ.operations)
    if (
        mps.layout == "auto"
        and 384 * (circ.num_qubits + inputs) <= budget
        and 4 * circ.num_qubits + inputs * (4 + inputs.bit_length()) <= work_limit
    ):
        candidate = _interaction_order(circ)
        if any(q != i for i, q in enumerate(candidate)):
            trial, trial_reason = _layout(
                circ,
                bond_limit,
                work_limit,
                truncate=tolerance is not None,
                initial_order=candidate,
                multisite=True,
            )

            def _score(p):
                if p is None or not p["analysis_complete"]:
                    return (True, True)
                return (
                    False,
                    p["workspace_bytes"] > budget,
                    p["split_work"],
                    p["routing_swaps"],
                    p["workspace_bytes"],
                )

            if _score(trial) < _score(profile):
                initial_order, profile, reason = candidate, trial, trial_reason
    if profile is None or not profile["analysis_complete"]:
        raise ResourceError("MPS admission rejected the circuit: " + str(reason))
    if profile["workspace_bytes"] > budget:
        raise ResourceError("Routed MPS working tensors exceed max_memory_mb.")

    order = list(initial_order)
    sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in order]
    ops, center, angle, peak = _TensorOps(), 0, 0.0, 1
    discarded_weights: list[float] = []
    routing_swaps = 0

    for gate, wires in _routed(circ, order, multisite=True):
        if gate is None:
            routing_swaps += 1
        matrix = (
            _FIXED["swap"]
            if gate is None
            else _gate_matrix(
                gate.name,
                tuple(v.evaluate({}) for v in gate.params),
                ops,
                gate.matrix,
            )
        )
        if len(wires) == 1:
            q = wires[0]
            sites[q] = _apply_1q_site(sites[q], matrix, in_place=True)
        else:
            a_w = min(wires)
            if tolerance is not None:
                if len(wires) == 2:
                    _shift_center_to_pair(sites, center, a_w, a_w + 1)
                else:
                    _move_center(sites, center, a_w)
                center = a_w + len(wires) - 1
            updates = (
                (_two_site(sites, wires, matrix, bond_limit, tolerance),)
                if len(wires) == 2
                else _multi_site(sites, wires, matrix, bond_limit, tolerance)
            )
            for weight, size in updates:
                if weight > 0.0:
                    discarded_weights.append(float(min(max(weight, 0.0), 1.0)))
                angle += math.asin(math.sqrt(min(max(weight, 0.0), 1.0)))
                peak = max(peak, size)

    # Canonical sweep from site 0 to n-1 extracting exact bipartition Schmidt spectra
    n = len(sites)
    cuts: list[CutEntanglement] = []
    log_denom = math.log(log_base)
    if n >= 2:
        # Always perform a full right-to-left QR sweep to guarantee strict right-canonical
        # form even when max_discarded_weight is None (where center was not tracked).
        for k in range(n - 1, 0, -1):
            _move_center(sites, k, k - 1)
        kernel = get_compute_kernel()
        for c in range(1, n):
            left_t = sites[c - 1]
            chi_l, phys, chi_r = left_t.shape
            mat = left_t.reshape(chi_l * phys, chi_r)
            u, s, vh = kernel.svd(mat, full_matrices=False)
            s_arr = np.asarray(s, dtype=np.float64)
            norm2 = float(np.dot(s_arr, s_arr))
            if not math.isfinite(norm2) or norm2 <= 0.0:
                raise NumericalError("MPS Schmidt spectrum collapsed to non-finite or zero norm.")
            s_norm = s_arr / math.sqrt(norm2)
            probs = np.clip(s_norm * s_norm, 0.0, 1.0)
            pos_mask = probs > np.finfo(np.float64).tiny
            s1 = float(math.fsum((-probs[pos_mask] * np.log(probs[pos_mask]) / log_denom).tolist()))
            s1 = max(0.0, s1)
            purity = float(math.fsum((probs * probs).tolist()))
            s2 = max(0.0, -math.log(max(purity, np.finfo(np.float64).tiny)) / log_denom)
            eff_rank = int(np.sum(probs > rank_tol))
            cuts.append(
                CutEntanglement(
                    cut=c,
                    left_wires=tuple(order[:c]),
                    right_wires=tuple(order[c:]),
                    bond_dimension=int(len(s_norm)),
                    effective_rank=eff_rank,
                    schmidt_values=tuple(float(v) for v in s_norm)
                    if include_schmidt_values
                    else (),
                    von_neumann_entropy=s1,
                    renyi2_entropy=s2,
                )
            )
            # Advance orthogonality center from c-1 to c
            sites[c - 1] = np.ascontiguousarray(u).reshape(chi_l, phys, len(s_arr))
            svh = s_arr[:, None] * vh
            nxt_c = sites[c]
            sites[c] = (svh @ nxt_c.reshape(svh.shape[1], -1)).reshape(
                svh.shape[0], phys, nxt_c.shape[2]
            )

    # Fidelity bounds
    if any(w >= 1.0 for w in discarded_weights):
        prod_fid = 0.0
    else:
        prod_fid = float(math.exp(math.fsum(math.log1p(-w) for w in discarded_weights)))
    clamped_angle = min(angle, math.pi / 2.0)
    trace_dist = float(math.sin(clamped_angle))
    cert_fid = float(math.cos(clamped_angle) ** 2)

    return MPSEntanglementReport(
        cuts=tuple(cuts),
        wire_order=tuple(order),
        max_bond_dimension=max((c.bond_dimension for c in cuts), default=1),
        peak_bond_dimension=int(peak),
        max_von_neumann_entropy=max((c.von_neumann_entropy for c in cuts), default=0.0),
        max_renyi2_entropy=max((c.renyi2_entropy for c in cuts), default=0.0),
        product_fidelity_bound=prod_fid,
        certified_fidelity_lower_bound=cert_fid,
        trace_distance_bound=trace_dist,
        truncation_steps=len(discarded_weights),
        routing_swaps=routing_swaps,
        log_base=float(log_base),
    )


@dataclass(frozen=True)
class MPSTrainingResult:
    """Result of large-scale low-entanglement variational MPS circuit training."""

    params: np.ndarray
    loss_history: tuple[float, ...]
    final_energy: float
    max_bond_used: int
    max_discarded_weight: float
    n_qubits: int
    steps: int


class MPSVariationalTrainer:
    """Variational trainer for parameterized circuits on MPSBackend (scales to N >= 20+ qubits).

    Supports exact batched parameter-shift gradients (``grad_method='parameter_shift'``)
    and simultaneous perturbation stochastic approximation (``grad_method='spsa'``)
    with Adam updates and bounded bond-dimension SVD truncation.
    """

    def __init__(
        self,
        circuit,
        observables,
        *,
        max_bond_dimension: int | None = None,
        max_discarded_weight: float = 1e-10,
        grad_method: str = "parameter_shift",
        learning_rate: float = 0.08,
        qng_damping: float = 1e-2,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        if grad_method not in {"adjoint", "qng", "parameter_shift", "spsa"}:
            raise ValidationError(
                "grad_method must be 'adjoint', 'qng', 'parameter_shift', or 'spsa'."
            )
        self.circuit = circuit
        self.param_names = tuple(str(p) for p in circuit.parameters)
        if isinstance(observables, (PauliString, Hamiltonian)):
            self.observables = (observables,)
        else:
            self.observables = tuple(observables)
        if not self.observables:
            raise ValidationError("observables must be non-empty.")
        self.backend = MPSBackend(
            max_bond_dimension=max_bond_dimension,
            max_discarded_weight=max_discarded_weight,
        )
        self.grad_method = grad_method
        self.learning_rate = float(learning_rate)
        self.qng_damping = float(qng_damping)
        self.seed = int(seed)

    def _eval_batch(self, param_rows: np.ndarray) -> tuple[np.ndarray, int, float]:
        circuits = [
            self.circuit.bind({name: float(row[j]) for j, name in enumerate(self.param_names)})
            for row in param_rows
        ]
        # Evaluate using MPSBackend.expectations_batch
        vals = self.backend.expectations_batch(
            circuits, self.observables, options=ExecutionOptions()
        )
        # Sum across observables (or Hamiltonian expectation)
        energies = np.sum(vals, axis=1)
        last_readout = self.backend.readout(circuits[-1], self.observables[:1])
        return (
            energies,
            int(last_readout.max_bond_dimension),
            float(last_readout.trace_distance_bound),
        )

    def fit(
        self,
        init_params: np.ndarray | None = None,
        *,
        steps: int = 15,
        spsa_c: float = 0.08,
    ) -> MPSTrainingResult:
        if steps < 1:
            raise ValidationError("steps must be >= 1.")
        n_params = len(self.param_names)
        rng = np.random.default_rng(self.seed)
        if init_params is None:
            theta = rng.uniform(-0.2, 0.2, size=n_params).astype(np.float64)
        else:
            theta = np.asarray(init_params, dtype=np.float64).reshape(n_params).copy()

        m = np.zeros(n_params, dtype=np.float64)
        v = np.zeros(n_params, dtype=np.float64)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        loss_history: list[float] = []
        max_bond_used = 1
        max_disc = 0.0

        for t in range(1, steps + 1):
            if n_params == 0:
                e_arr, b_used, d_w = self._eval_batch(np.zeros((1, 0), dtype=np.float64))
                loss_history.append(float(e_arr[0]))
                max_bond_used = max(max_bond_used, b_used)
                max_disc = max(max_disc, d_w)
                break

            if self.grad_method in {"adjoint", "qng"}:
                binding = {name: float(theta[j]) for j, name in enumerate(self.param_names)}
                cot = np.ones(len(self.observables), dtype=np.float64)
                vals, grad, b_used, d_w = mps_adjoint_vjp(
                    self.circuit,
                    self.observables,
                    binding,
                    cot,
                    self.param_names,
                    max_bond_dimension=self.backend.max_bond_dimension,
                    max_discarded_weight=self.backend.max_discarded_weight,
                )
                loss = float(np.sum(vals))
                if self.grad_method == "qng":
                    metric = mps_fubini_study_metric(
                        self.circuit,
                        binding,
                        self.param_names,
                        max_bond_dimension=self.backend.max_bond_dimension,
                        max_discarded_weight=self.backend.max_discarded_weight,
                    )
                    reg = metric + self.qng_damping * np.eye(n_params, dtype=np.float64)
                    grad = np.linalg.solve(reg, grad)
            elif self.grad_method == "parameter_shift":
                _simple_ps = True
                _counts: dict[str, int] = {}
                _two_eig = {"rx", "ry", "rz", "p", "rxx", "ryy", "rzz"}
                for _op in self.circuit.operations:
                    for _expr in _op.params:
                        _pnames = getattr(_expr, "parameters", frozenset())
                        if not _pnames:
                            continue
                        if _op.name not in _two_eig or len(_pnames) != 1:
                            _simple_ps = False
                            break
                        _pname = next(iter(_pnames))
                        _counts[_pname] = _counts.get(_pname, 0) + 1
                        if _counts[_pname] > 1:
                            _simple_ps = False
                            break
                        _v0 = float(_expr.evaluate({_pname: 0.0}))
                        _v1 = float(_expr.evaluate({_pname: 1.0}))
                        _v2 = float(_expr.evaluate({_pname: 2.0}))
                        if not (abs((_v1 - _v0) - 1.0) < 1e-12 and abs((_v2 - _v1) - 1.0) < 1e-12):
                            _simple_ps = False
                            break
                    if not _simple_ps:
                        break
                if _simple_ps:
                    shift = 0.5 * math.pi
                    batch = np.repeat(theta[None, :], 1 + 2 * n_params, axis=0)
                    for j in range(n_params):
                        batch[1 + 2 * j, j] += shift
                        batch[2 + 2 * j, j] -= shift
                    e_arr, b_used, d_w = self._eval_batch(batch)
                    loss = float(e_arr[0])
                    grad = 0.5 * (e_arr[1::2] - e_arr[2::2])
                else:
                    binding = {name: float(theta[j]) for j, name in enumerate(self.param_names)}
                    cot = np.ones(len(self.observables), dtype=np.float64)
                    vals, grad, b_used, d_w = mps_adjoint_vjp(
                        self.circuit,
                        self.observables,
                        binding,
                        cot,
                        self.param_names,
                        max_bond_dimension=self.backend.max_bond_dimension,
                        max_discarded_weight=self.backend.max_discarded_weight,
                    )
                    loss = float(np.sum(vals))
            else:
                delta = rng.choice([-1.0, 1.0], size=n_params)
                ck = spsa_c / (t**0.101)
                batch = np.stack([theta, theta + ck * delta, theta - ck * delta], axis=0)
                e_arr, b_used, d_w = self._eval_batch(batch)
                loss = float(e_arr[0])
                grad = ((e_arr[1] - e_arr[2]) / (2.0 * ck)) * delta

            loss_history.append(loss)
            max_bond_used = max(max_bond_used, b_used)
            max_disc = max(max_disc, d_w)

            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * (grad * grad)
            m_hat = m / (1.0 - beta1**t)
            v_hat = v / (1.0 - beta2**t)
            theta = theta - self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        e_final, b_used, d_w = self._eval_batch(theta[None, :])
        final_e = float(e_final[0])
        max_bond_used = max(max_bond_used, b_used)
        max_disc = max(max_disc, d_w)

        return MPSTrainingResult(
            params=theta,
            loss_history=tuple(loss_history),
            final_energy=final_e,
            max_bond_used=max_bond_used,
            max_discarded_weight=max_disc,
            n_qubits=self.circuit.num_qubits,
            steps=len(loss_history),
        )


# Native Reverse-Mode MPS Adjoint Differentiation Engine (O(1) backward pass)

_PAULI_MATS = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _mps_inner_product(bra_sites: list[np.ndarray], ket_sites: list[np.ndarray]) -> complex:
    """Exact MPS overlap <bra|ket> in O(n * chi^3), accelerated by C99 when available."""
    if (
        _MPS_OVERLAP_C is not None
        and len(bra_sites) > 0
        and len(bra_sites) == len(ket_sites)
        and all(
            isinstance(b, np.ndarray) and b.dtype == np.complex128 and max(b.shape) <= 24
            for b in bra_sites
        )
        and all(
            isinstance(k, np.ndarray) and k.dtype == np.complex128 and max(k.shape) <= 24
            for k in ket_sites
        )
    ):
        bra_c = [np.ascontiguousarray(b, dtype=np.complex128) for b in bra_sites]
        ket_c = [np.ascontiguousarray(k, dtype=np.complex128) for k in ket_sites]
        return complex(_MPS_OVERLAP_C(bra_c, ket_c, True))
    env = np.ones((1, 1), dtype=np.complex128)
    for b, k in zip(bra_sites, ket_sites, strict=False):
        bl, _, br = b.shape
        kl, _, kr = k.shape
        # Contiguous BLAS GEMM: env[a, c] * conj(b[a, s, a']) * k[c, s, c'] -> env[a', c']
        tmp = (env.T @ np.conj(b).reshape(bl, 2 * br)).reshape(kl * 2, br)
        env = tmp.T @ k.reshape(kl * 2, kr)
    return complex(env[0, 0])


def _mps_local_matrix_element(
    bra_sites: list[np.ndarray],
    ket_sites: list[np.ndarray],
    wires: tuple[int, ...],
    op_matrix: np.ndarray,
) -> complex:
    """Compute <bra| O_{wires} |ket> without mutating bra_sites or ket_sites (C99-accelerated)."""
    if len(wires) > 2:
        if max(wires) - min(wires) + 1 != len(wires):
            raise ValidationError("A local MPS operator requires a contiguous routed interval.")
        rank = _gate_rank_bound(ket_sites, wires)
        updated = list(ket_sites)
        # Only the local sites are replaced; outside tensors are shared.
        for _ in _multi_site(updated, wires, op_matrix, rank, None, normalize=False):
            pass
        return _mps_inner_product(bra_sites, updated)
    if (
        _MPS_LOCAL_EXP_C is not None
        and len(bra_sites) > 0
        and len(bra_sites) == len(ket_sites)
        and all(isinstance(b, np.ndarray) and b.dtype == np.complex128 for b in bra_sites)
        and all(isinstance(k, np.ndarray) and k.dtype == np.complex128 for k in ket_sites)
    ):
        bra_c = [np.ascontiguousarray(b, dtype=np.complex128) for b in bra_sites]
        ket_c = [np.ascontiguousarray(k, dtype=np.complex128) for k in ket_sites]
        if len(wires) == 1:
            op_c = np.ascontiguousarray(op_matrix, dtype=np.complex128)
            return complex(_MPS_LOCAL_EXP_C(bra_c, ket_c, int(wires[0]), -1, op_c, True))
        a, b_wire = sorted(wires)
        if b_wire == a + 1:
            mat = op_matrix
            if wires[0] != a:
                mat = mat.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
            op_c = np.ascontiguousarray(mat, dtype=np.complex128)
            return complex(_MPS_LOCAL_EXP_C(bra_c, ket_c, int(a), int(b_wire), op_c, True))
    if len(wires) == 1:
        q = wires[0]
        env = np.ones((1, 1), dtype=np.complex128)
        for idx, (b, k) in enumerate(zip(bra_sites, ket_sites, strict=False)):
            k_eff = _apply_1q_site(k, op_matrix, in_place=False) if idx == q else k
            bl, _, br = b.shape
            kl, _, kr = k_eff.shape
            tmp = (env.T @ np.conj(b).reshape(bl, 2 * br)).reshape(kl * 2, br)
            env = tmp.T @ k_eff.reshape(kl * 2, kr)
        return complex(env[0, 0])

    a, b_wire = sorted(wires)
    mat = op_matrix
    if wires[0] != a:
        mat = mat.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)

    n = len(bra_sites)
    # Contract left of a
    left_env = np.ones((1, 1), dtype=np.complex128)
    for idx in range(a):
        b_s, k_s = bra_sites[idx], ket_sites[idx]
        bl, _, br = b_s.shape
        kl, _, kr = k_s.shape
        tmp = (left_env.T @ np.conj(b_s).reshape(bl, 2 * br)).reshape(kl * 2, br)
        left_env = tmp.T @ k_s.reshape(kl * 2, kr)

    # Contract right of b_wire
    right_env = np.ones((1, 1), dtype=np.complex128)
    for idx in range(n - 1, b_wire, -1):
        b_s, k_s = bra_sites[idx], ket_sites[idx]
        bl, _, br = b_s.shape
        kl, _, kr = k_s.shape
        tmp = (np.conj(b_s).reshape(bl * 2, br) @ right_env).reshape(bl, 2 * kr)
        right_env = tmp @ k_s.reshape(kl, 2 * kr).T

    # Contract two-site block (a, b_wire = a + 1) via contiguous BLAS GEMM
    ba, bb = bra_sites[a], bra_sites[b_wire]
    ka, kb = ket_sites[a], ket_sites[b_wire]
    al, _, am = ba.shape
    ar = bb.shape[2]
    cl, _, _ = ka.shape
    cr = kb.shape[2]
    ket_op = _contract_2q_block(ka, kb, mat).reshape(cl * 4, cr)
    bra_blk = (np.conj(ba).reshape(al * 2, am) @ np.conj(bb).reshape(am, 2 * ar)).reshape(
        al, 4 * ar
    )
    t1 = (left_env.T @ bra_blk).reshape(cl * 4, ar)
    t2 = t1.T @ ket_op  # (ar, cr)
    return complex(np.sum(t2 * right_env))


def _mps_compress(
    sites: list[np.ndarray],
    max_bond: int,
    tolerance: float | None = None,
) -> list[np.ndarray]:
    """Right-to-left QR + left-to-right SVD compression preserving exact unnormalized norm."""
    n = len(sites)
    if n <= 1:
        return sites
    out = list(sites)
    # Right-to-left QR sweep puts orthogonality center at site 0
    for k in range(n - 1, 0, -1):
        cur = out[k]
        chi_l, phys, chi_r = cur.shape
        prv = out[k - 1]
        if phys * chi_r <= chi_l:
            rk = phys * chi_r
            out[k] = np.eye(rk, dtype=cur.dtype).reshape(rk, phys, chi_r)
            out[k - 1] = (prv.reshape(-1, chi_l) @ cur.reshape(chi_l, rk)).reshape(
                prv.shape[0], phys, rk
            )
        else:
            q, r = _mps_qr(cur.reshape(chi_l, phys * chi_r).T)
            rk = q.shape[1]
            out[k] = np.ascontiguousarray(q.T).reshape(rk, phys, chi_r)
            out[k - 1] = (prv.reshape(-1, chi_l) @ r.T).reshape(prv.shape[0], phys, rk)
    # Left-to-right SVD truncation preserving norm (no renormalization!)
    tol = 0.0 if tolerance is None else float(tolerance)
    for k in range(n - 1):
        chi_l, phys, chi_r = out[k].shape
        mat = out[k].reshape(chi_l * phys, chi_r)
        if chi_r == 1:
            norm = float(np.linalg.norm(mat))
            if norm > 0.0:
                out[k] = (mat / norm).reshape(chi_l, phys, 1)
                out[k + 1] = out[k + 1] * norm
                continue
        u, s, vh = _svd_gesdd(mat)
        total = float(np.dot(s, s))
        if total <= 0.0:
            keep = 1
        else:
            tail = _schmidt_tail(s)
            drop = int(np.searchsorted(tail, tol * total, side="right"))
            keep = min(max_bond, max(1, len(s) - drop))
        out[k] = np.ascontiguousarray(u[:, :keep]).reshape(chi_l, phys, keep)
        svh = s[:keep, None] * vh[:keep, :]
        nxt = out[k + 1]
        out[k + 1] = (svh @ nxt.reshape(chi_r, -1)).reshape(keep, phys, nxt.shape[2])
    return out


def _mps_add(a_sites: list[np.ndarray], b_sites: list[np.ndarray]) -> list[np.ndarray]:
    """Exact direct-sum addition of two MPS states |a> + |b>."""
    n = len(a_sites)
    if n == 1:
        return [a_sites[0] + b_sites[0]]
    out: list[np.ndarray] = []
    for k in range(n):
        a = a_sites[k]
        b = b_sites[k]
        if k == 0:
            out.append(np.concatenate([a, b], axis=2))
        elif k == n - 1:
            out.append(np.concatenate([a, b], axis=0))
        else:
            al, phys, ar = a.shape
            bl, _, br = b.shape
            block = np.zeros((al + bl, phys, ar + br), dtype=np.complex128)
            block[:al, :, :ar] = a
            block[al:, :, ar:] = b
            out.append(block)
    return out


def _mps_apply_two_site_unnormalized(
    sites: list[np.ndarray],
    wires: tuple[int, int],
    matrix: np.ndarray,
    max_bond: int,
    tolerance: float | None,
) -> None:
    """Apply a 2-site unitary to an unnormalized co-state MPS without renormalizing norm."""
    a, b = sorted(wires)
    mat = matrix
    if wires[0] != a:
        mat = mat.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    left, right = sites[a], sites[b]
    rows, cols = 2 * left.shape[0], 2 * right.shape[2]
    mat2d = _contract_2q_block(left, right, mat)
    if tolerance is None and min(rows, cols) <= max_bond:
        if rows <= cols:
            u = np.eye(rows, dtype=mat2d.dtype)
            rem = mat2d
            size = rows
        else:
            u, rem = np.linalg.qr(mat2d, mode="reduced")
            size = cols
    else:
        u, s, vh = _svd_gesdd(mat2d, recompute=lambda: _contract_2q_block(left, right, mat))
        total = float(np.dot(s, s))
        if total <= 0.0:
            size = 1
        else:
            tol = 0.0 if tolerance is None else float(tolerance)
            tail = np.cumsum(np.square(s[::-1]))
            drop = int(np.searchsorted(tail, tol * total, side="right"))
            size = min(max_bond, max(1, len(s) - drop))
        u = u[:, :size]
        rem = s[:size, None] * vh[:size, :]
    sites[a] = np.ascontiguousarray(u).reshape(left.shape[0], 2, size)
    sites[b] = np.ascontiguousarray(rem).reshape(size, 2, right.shape[2])


def _differential_resident(states):
    """Count live tensor buffers once, including state-list bookkeeping."""
    tensors = {id(t): t for row in states if row is not None for t in row}
    return sum(t.nbytes + 256 for t in tensors.values())


def _differential_admission(circuit, max_bond, tolerance, budget, *, record_tape):
    if circuit.has_effects or circuit.has_runtime_control:
        raise ResourceError("MPS differentiation requires a unitary circuit.")
    if 256 * circuit.num_qubits + 512 * len(circuit.operations) > budget:
        raise ResourceError("MPS differentiation bookkeeping exceeds available memory.")
    # An omitted bond ceiling means retain all admitted ranks. A bond larger
    # than budget / sizeof(complex128 site elements) cannot fit in any MPS.
    limit = max(1, budget // 32) if max_bond is None else max_bond
    profile, reason = _layout(
        circuit,
        limit,
        math.inf,
        truncate=max_bond is not None or tolerance is not None,
        multisite=True,
    )
    if profile is None or not profile["analysis_complete"]:
        raise ResourceError("MPS differentiation admission failed: " + reason)
    tape = 0
    if record_tape:
        tape = 512 * (len(circuit.operations) + profile["routing_swaps"])
        tape += sum(
            16 * (1 << (2 * len(g.qubits))) for g in circuit.operations if g.name != "barrier"
        )
    if tape + profile["workspace_bytes"] > budget:
        raise ResourceError("MPS differentiation workspace exceeds available memory.")
    return limit, tape


def _auxiliary_gate_rank(sites, wires, states, budget, reserve=0):
    """Admit the actual local contraction and all its full-rank splits."""
    start, end = min(wires), max(wires) + 1
    arity = len(wires)
    dim = 1 << arity
    left, right = sites[start].shape[0], sites[end - 1].shape[-1]
    largest = max(
        left * (1 << span) * sites[start + span - 1].shape[-1] for span in range(1, arity + 1)
    )
    split_peak = 0
    partial = 0
    rank = 1
    for cut in range(1, arity):
        rows, cols = 2 * left, (1 << (arity - cut)) * right
        size = min(rows, cols)
        split_peak = max(split_peak, partial + 512 * rows * cols)
        partial += 32 * left * size
        rank = max(rank, size)
        left = size
    # Include overlap products, matrix and factorization workspace.
    needed = max(512 * largest, split_peak) + 64 * dim * dim
    if reserve + _differential_resident(states) + needed > budget:
        raise ResourceError("Full-rank MPS derivative contraction exceeds available memory.")
    return rank


def _auxiliary_sum(a, b, states, budget, reserve, tolerance):
    """Sum two derivative states at their actual bond dimensions."""
    n = len(a)
    if n == 1:
        if reserve + _differential_resident(states) + a[0].nbytes > budget:
            raise ResourceError("MPS derivative sum exceeds available memory.")
        return [a[0] + b[0]]
    # Direct-sum block dimensions, with the open boundary bonds unchanged.
    shapes = [
        (x.shape[0] + y.shape[0] if i else 1, x.shape[-1] + y.shape[-1] if i < n - 1 else 1)
        for i, (x, y) in enumerate(zip(a, b, strict=True))
    ]
    payload = 32 * sum(left * right for left, right in shapes)
    peak = max(1024 * left * right for left, right in shapes)
    if reserve + _differential_resident(states) + 4 * payload + peak > budget:
        raise ResourceError("Full-rank MPS derivative sum exceeds available memory.")
    return _mps_compress(_mps_add(a, b), max(r for _, r in shapes), tolerance)


def _build_costate_mps(
    psi_sites: list[np.ndarray],
    observables: tuple[PauliString | Hamiltonian, ...],
    cotangent: np.ndarray,
    wire_to_site: dict[int, int],
    budget: int,
    reserve: int,
    tolerance: float | None,
) -> list[np.ndarray]:
    """Construct the costate from grouped Pauli terms without a fixed auxiliary rank."""
    n = len(psi_sites)
    # Group identities, one-site matrices, and multi-site Pauli strings.
    id_coeff = 0.0 + 0.0j
    single_site_ops: dict[int, np.ndarray] = {}
    multi_terms: list[tuple[complex, tuple[tuple[int, str], ...]]] = []

    for obs, c_val in zip(observables, cotangent, strict=False):
        c_f = complex(c_val)
        if c_f == 0.0:
            continue
        terms = _pauli_terms(obs)
        for term in terms:
            w = c_f * complex(term.coefficient)
            if w == 0.0:
                continue
            active = tuple((wire_to_site[q], p) for q, p in _pauli_sites(term))
            if len(active) == 0:
                id_coeff += w
            elif len(active) == 1:
                site_idx, p_char = active[0]
                if site_idx not in single_site_ops:
                    single_site_ops[site_idx] = np.zeros((2, 2), dtype=np.complex128)
                single_site_ops[site_idx] += w * _PAULI_MATS[p_char]
            else:
                multi_terms.append((w, active))

    lam_sites: list[np.ndarray] | None = None

    def _accumulate(term_sites: list[np.ndarray]) -> None:
        nonlocal lam_sites
        if lam_sites is None:
            lam_sites = term_sites
        else:
            lam_sites = _auxiliary_sum(
                lam_sites,
                term_sites,
                (psi_sites, lam_sites, term_sites),
                budget,
                reserve,
                tolerance,
            )

    def copy_state():
        if (
            reserve
            + _differential_resident((psi_sites, lam_sites))
            + _differential_resident((psi_sites,))
        ) > budget:
            raise ResourceError("MPS costate tensors exceed available memory.")
        return [s.copy() for s in psi_sites]

    if id_coeff != 0.0:
        t_sites = copy_state()
        t_sites[0] = id_coeff * t_sites[0]
        _accumulate(t_sites)

    for site_idx, op2 in single_site_ops.items():
        if not np.any(op2):
            continue
        t_sites = copy_state()
        t_sites[site_idx] = _apply_1q_site(t_sites[site_idx], op2, in_place=True)
        _accumulate(t_sites)

    for w, active in multi_terms:
        t_sites = copy_state()
        t_sites[0] = w * t_sites[0]
        for site_idx, p_char in active:
            t_sites[site_idx] = _apply_1q_site(
                t_sites[site_idx], _PAULI_MATS[p_char], in_place=True
            )
        _accumulate(t_sites)

    if lam_sites is None:
        return [np.zeros((1, 2, 1), dtype=np.complex128) for _ in range(n)]
    return lam_sites


def _validate_mps_truncation_params(
    max_bond_dimension: int,
    max_discarded_weight: float | None,
) -> tuple[int, float | None]:
    max_bond = integer(max_bond_dimension, "max_bond_dimension", 1)
    if max_discarded_weight is None:
        return max_bond, None
    tol = real(max_discarded_weight)
    if not 0.0 <= tol < 1.0:
        raise ValidationError("max_discarded_weight must be in [0, 1).")
    return max_bond, tol


def mps_adjoint_vjp(
    circuit,
    observables,
    binding: dict[str, float],
    cotangent: np.ndarray,
    param_names: tuple[str, ...] | list[str],
    *,
    max_bond_dimension: int | None = None,
    max_discarded_weight: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Reverse-mode adjoint VJP on Matrix Product States (exact without truncation).

    Computes both the forward expectation values ``y_m = <psi| O_m |psi>`` and the
    exact vector-Jacobian product ``g_p = d/d(theta_p) sum_m c_m y_m`` for all
    parameters (including shared/data-reuploading and nonlinear parameter expressions)
    in a single forward sweep and a single reverse adjoint sweep.

    Returns
    -------
    values : np.ndarray of shape (M,)
        Forward expectation values for each observable.
    grads : np.ndarray of shape (P,)
        Reverse-mode gradients w.r.t. ``param_names`` (approximate under truncation).
    peak_bond : int
        Maximum MPS bond dimension reached during forward simulation.
    trace_distance_bound : float
        Certified truncation trace-distance bound from forward SVD truncations.
    """
    from ..autodiff.adjoint import _derivative_matrix
    from ._mps_readout import projector_word, read_words, readout_word, sparse_readout_cone
    from .batch import _observables
    from .dense import _FIXED, _gate_matrix, _TensorOps

    _require_circuit(circuit)
    _, tolerance = _validate_mps_truncation_params(
        1 if max_bond_dimension is None else max_bond_dimension, max_discarded_weight
    )
    budget = resolve_memory_budget_bytes()
    if circuit.has_effects or circuit.has_runtime_control:
        raise ResourceError("MPS differentiation requires a unitary circuit.")
    obs_tuple = _observables(observables, (circuit,), max_items=budget // 8, allow_sparse=True)
    if any(isinstance(o, (SparseHamiltonian, SparsePauliString)) for o in obs_tuple):
        circuit, obs_tuple, _, budget = sparse_readout_cone(
            circuit, obs_tuple, max_work=budget // 8, budget=budget
        )
    max_bond_dimension, tape_reserve = _differential_admission(
        circuit, max_bond_dimension, tolerance, budget, record_tape=True
    )
    cot = np.asarray(cotangent, dtype=np.float64).reshape(-1)
    if not np.isfinite(cot).all():
        raise ValidationError("MPS cotangent must be finite.")
    if cot.shape[0] != len(obs_tuple):
        raise ValidationError(
            f"cotangent length ({cot.shape[0]}) must match observables length ({len(obs_tuple)})."
        )
    pnames = tuple(str(p) for p in param_names)
    p_index = {name: i for i, name in enumerate(pnames)}

    # 1. Single forward pass recording routed gate tape
    order = list(range(circuit.num_qubits))
    psi_sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in order]
    ops = _TensorOps()
    center, angle, peak = 0, 0.0, 1
    tape: list[
        tuple[
            object | None,
            tuple[int, ...],
            np.ndarray,
            tuple[float, ...],
            tuple[tuple[int, int, float], ...],
        ]
    ] = []

    canonical = True
    n_sites_fwd = len(psi_sites)
    for gate, wires in _routed(circuit, order, multisite=True):
        if gate is None:
            matrix = _FIXED["swap"]
            eval_params: tuple[float, ...] = ()
            deriv_entries: tuple[tuple[int, int, float], ...] = ()
        else:
            eval_params = tuple(float(v.evaluate(binding)) for v in gate.params)
            matrix = _gate_matrix(gate.name, eval_params, ops, gate.matrix)
            d_list: list[tuple[int, int, float]] = []
            for p_slot, expr in enumerate(gate.params):
                expr_params = getattr(expr, "parameters", ())
                for pname in expr_params:
                    if pname in p_index:
                        dval = float(expr.derivative(pname).evaluate(binding))
                        if dval != 0.0:
                            d_list.append((p_slot, p_index[pname], dval))
            deriv_entries = tuple(d_list)

        tape.append((gate, wires, matrix, eval_params, deriv_entries))

        if len(wires) == 1:
            q = wires[0]
            psi_sites[q] = _apply_1q_site(psi_sites[q], matrix, in_place=True)
        else:
            a, b = min(wires), max(wires)
            will_truncate = _gate_rank_bound(psi_sites, wires) > max_bond_dimension
            if tolerance is not None or will_truncate:
                if canonical:
                    _move_center(psi_sites, center, a)
                else:
                    _move_center(psi_sites, 0, a)
                    _move_center(psi_sites, n_sites_fwd - 1, a)
                    canonical = True
                center = b
            elif a == center:
                center = b
            else:
                canonical = False
            for weight, size in _gate_splits(
                psi_sites, wires, matrix, max_bond_dimension, tolerance
            ):
                angle += math.asin(math.sqrt(min(max(weight, 0.0), 1.0)))
                peak = max(peak, size)

    # Read forward expectation values directly from final psi_sites
    wire_to_site = {wire: site for site, wire in enumerate(order)}
    if any(isinstance(o, (SparseHamiltonian, SparsePauliString)) for o in obs_tuple):
        obs_tuple = tuple(
            SparseHamiltonian(
                tuple(
                    SparsePauliString(circuit.num_qubits, _pauli_sites(term), term.coefficient)
                    for term in _pauli_terms(o)
                )
            )
            for o in obs_tuple
        )
    terms_by_output = tuple(map(_pauli_terms, obs_tuple))
    projectors = tuple(projector_word(row) for row in terms_by_output)
    words = {}
    for row, proj in zip(terms_by_output, projectors, strict=True):
        if proj is not None:
            words[proj] = None
        else:
            words.update((word, None) for t in row if t.coefficient and (word := readout_word(t)))
    resident_bytes = _differential_resident((psi_sites,))
    workspace = budget - tape_reserve - resident_bytes
    if workspace <= 0:
        raise ResourceError("MPS adjoint readout exceeds available memory.")
    cache, _ = read_words(psi_sites, order, words, workspace)
    val_list: list[float] = []
    for terms, proj in zip(terms_by_output, projectors, strict=True):
        if proj is not None:
            val_list.append(float(cache[proj]))
            continue
        v_acc = 0.0
        for term in terms:
            if not term.coefficient:
                continue
            word = readout_word(term)
            if not word:
                v_acc += float(term.coefficient)
            else:
                v_acc += float(term.coefficient) * float(cache[word])
        val_list.append(v_acc)
    values = np.asarray(val_list, dtype=np.float64)
    trace_dist = float(math.sin(min(angle, math.pi / 2.0)))

    grads = np.zeros(len(pnames), dtype=np.float64)
    if not pnames or not np.any(cot):
        return values, grads, int(peak), trace_dist

    # 2. Construct co-state |lambda> = sum_m c_m O_m |psi>
    lam_sites = _build_costate_mps(
        psi_sites, obs_tuple, cot, wire_to_site, budget, tape_reserve, tolerance
    )

    # 3. Single reverse adjoint pass with O(1) incremental left/right environment cache
    #    Drops total complexity from O(G * N * chi^3) to O(G * chi^3) across unlimited qubits.
    n_sites = len(psi_sites)
    unit_env = np.ones((1, 1), dtype=np.complex128)
    left_envs: list[np.ndarray | None] = [None] * (n_sites + 1)
    right_envs: list[np.ndarray | None] = [None] * (n_sites + 1)
    left_envs[0] = unit_env
    right_envs[n_sites] = unit_env
    valid_left = 0
    valid_right = n_sites
    lam_canonical = False
    lam_center = 0

    for gate, wires, matrix, eval_params, deriv_entries in reversed(tape):
        mat_dag = matrix.conj().T
        a = min(wires)
        b_stop = max(wires) + 1
        env_bytes = sum(env.nbytes for env in (*left_envs, *right_envs) if env is not None)
        _auxiliary_gate_rank(
            psi_sites, wires, (psi_sites, lam_sites), budget, tape_reserve + env_bytes
        )
        _auxiliary_gate_rank(
            lam_sites, wires, (psi_sites, lam_sites), budget, tape_reserve + env_bytes
        )
        if gate is not None and deriv_entries:
            while valid_left < a:
                b_s = lam_sites[valid_left]
                k_s = psi_sites[valid_left]
                bl, _, br = b_s.shape
                kl, _, kr = k_s.shape
                tmp_l = (left_envs[valid_left].T @ np.conj(b_s).reshape(bl, 2 * br)).reshape(
                    kl * 2, br
                )
                left_envs[valid_left + 1] = tmp_l.T @ k_s.reshape(kl * 2, kr)
                valid_left += 1
            while valid_right > b_stop:
                k = valid_right - 1
                b_s = lam_sites[k]
                k_s = psi_sites[k]
                bl, _, br = b_s.shape
                kl, _, kr = k_s.shape
                tmp_r = (np.conj(b_s).reshape(bl * 2, br) @ right_envs[valid_right]).reshape(
                    bl, 2 * kr
                )
                right_envs[k] = tmp_r @ k_s.reshape(kl, 2 * kr).T
                valid_right = k

            l_env = left_envs[a]
            r_env = right_envs[b_stop]
            slot_cache: dict[int, np.ndarray] = {}
            for p_slot, p_idx, d_expr in deriv_entries:
                if p_slot not in slot_cache:
                    dU = _derivative_matrix(gate.name, eval_params, p_slot, matrix)
                    slot_cache[p_slot] = dU @ mat_dag
                op_d = slot_cache[p_slot]
                if len(wires) == 1:
                    k_eff = _apply_1q_site(psi_sites[a], op_d, in_place=False)
                    b_s = lam_sites[a]
                    bl, _, br = b_s.shape
                    kl, _, kr = k_eff.shape
                    t1 = (l_env.T @ np.conj(b_s).reshape(bl, 2 * br)).reshape(kl * 2, br)
                    t2 = t1.T @ k_eff.reshape(kl * 2, kr)
                    overlap = complex(np.sum(t2 * r_env))
                elif len(wires) == 2:
                    mat_d = op_d
                    if wires[0] != a:
                        mat_d = mat_d.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
                    ka, kb = psi_sites[a], psi_sites[a + 1]
                    ba, bb = lam_sites[a], lam_sites[a + 1]
                    al, _, am = ba.shape
                    ar = bb.shape[2]
                    cl, cr = ka.shape[0], kb.shape[2]
                    ket_op = _contract_2q_block(ka, kb, mat_d).reshape(cl * 4, cr)
                    bra_blk = (
                        np.conj(ba).reshape(al * 2, am) @ np.conj(bb).reshape(am, 2 * ar)
                    ).reshape(al, 4 * ar)
                    t1 = (l_env.T @ bra_blk).reshape(cl * 4, ar)
                    t2 = t1.T @ ket_op
                    overlap = complex(np.sum(t2 * r_env))
                else:
                    dim = 1 << len(wires)
                    bra = _interval_tensor(lam_sites, a, b_stop)
                    ket = _interval_tensor(psi_sites, a, b_stop)
                    ket_op = (_ordered_multisite_matrix(op_d, wires) @ ket).reshape(
                        -1, ket.shape[-1]
                    )
                    t1 = (l_env.T @ bra.conj().reshape(bra.shape[0], -1)).reshape(
                        ket.shape[0] * dim, bra.shape[-1]
                    )
                    overlap = complex(np.sum((t1.T @ ket_op) * r_env))
                grads[p_idx] += 2.0 * float(overlap.real) * d_expr

        # Uncompute both |psi> and |lambda> by U^\dagger and invalidate only touched sites
        if len(wires) == 1:
            q = wires[0]
            psi_sites[q] = _apply_1q_site(psi_sites[q], mat_dag, in_place=True)
            lam_sites[q] = _apply_1q_site(lam_sites[q], mat_dag, in_place=True)
            if valid_left > q:
                valid_left = q
            if valid_right < q + 1:
                valid_right = q + 1
        else:
            b = b_stop - 1
            will_truncate = _gate_rank_bound(psi_sites, wires) > max_bond_dimension
            if tolerance is not None or will_truncate:
                if canonical:
                    lo_mod = min(center, a)
                    hi_mod = max(center + 1, b_stop)
                    _move_center(psi_sites, center, a)
                else:
                    lo_mod = 0
                    hi_mod = n_sites
                    _move_center(psi_sites, 0, a)
                    _move_center(psi_sites, n_sites - 1, a)
                    canonical = True
                center = b
                if valid_left > lo_mod:
                    valid_left = lo_mod
                if valid_right < hi_mod:
                    valid_right = hi_mod
            else:
                if a == center:
                    center = b
                else:
                    canonical = False
                if valid_left > a:
                    valid_left = a
                if valid_right < b_stop:
                    valid_right = b_stop
            for _ in _gate_splits(psi_sites, wires, mat_dag, max_bond_dimension, tolerance):
                pass
            if tolerance is not None:
                if lam_canonical:
                    lo_lam = min(lam_center, a)
                    hi_lam = max(lam_center + 1, b_stop)
                    _move_center(lam_sites, lam_center, a)
                else:
                    lo_lam = 0
                    hi_lam = n_sites
                    _move_center(lam_sites, 0, a)
                    _move_center(lam_sites, n_sites - 1, a)
                    lam_canonical = True
                lam_center = b
                if valid_left > lo_lam:
                    valid_left = lo_lam
                if valid_right < hi_lam:
                    valid_right = hi_lam
            else:
                if a == lam_center:
                    lam_center = b
                else:
                    lam_canonical = False
            max_bond_costate = _auxiliary_gate_rank(
                lam_sites, wires, (psi_sites, lam_sites), budget, tape_reserve + env_bytes
            )
            _apply_unnormalized_gate(lam_sites, wires, mat_dag, max_bond_costate, tolerance)

    return values, grads, int(peak), trace_dist


def _mps_apply_local_op_copy(
    sites: list[np.ndarray],
    wires: tuple[int, ...],
    op_matrix: np.ndarray,
    max_bond: int,
    tolerance: float | None,
) -> list[np.ndarray]:
    """Return a new unnormalized MPS obtained by applying a local operator to sites."""
    out = [s.copy() for s in sites]
    if len(wires) == 1:
        q = wires[0]
        out[q] = _apply_1q_site(out[q], op_matrix, in_place=True)
        return out
    _apply_unnormalized_gate(out, wires, op_matrix, max_bond, tolerance)
    return out


def mps_fubini_study_metric(
    circuit,
    binding: dict[str, float],
    param_names: tuple[str, ...] | list[str],
    *,
    max_bond_dimension: int | None = None,
    max_discarded_weight: float | None = None,
) -> np.ndarray:
    """Fubini-Study metric tensor g_{ij} directly on Matrix Product States.

    Exact when no state or derivative bond truncation occurs.

    Computes ``g_{ij} = Re(<d_i psi | d_j psi> - <d_i psi | psi><psi | d_j psi>)``
    (with Quantum Fisher Information Matrix ``F = 4 * g``) in O(n * chi^3) memory,
    scaling Quantum Natural Gradient (QNG) and QFI diagnostics to 20-64+ qubits
    without dense 2^n statevector allocation. Supports shared/repeated parameters
    and nonlinear parameter expressions exactly.
    """
    from ..autodiff.adjoint import _derivative_matrix
    from .dense import _FIXED, _gate_matrix, _TensorOps

    _require_circuit(circuit)
    _, tolerance = _validate_mps_truncation_params(
        1 if max_bond_dimension is None else max_bond_dimension, max_discarded_weight
    )
    pnames = tuple(str(p) for p in param_names)
    n_p = len(pnames)
    if n_p == 0:
        return np.zeros((0, 0), dtype=np.float64)
    p_index = {name: i for i, name in enumerate(pnames)}
    if circuit.has_effects or circuit.has_runtime_control:
        raise ResourceError("MPS differentiation requires a unitary circuit.")
    from ..ir._structure import remap_circuit

    budget = resolve_memory_budget_bytes()
    metric_bytes = 8 * n_p * n_p + 32 * n_p
    if metric_bytes > budget:
        raise ResourceError("MPS geometry matrix exceeds available memory.")
    if 512 * len(circuit.operations) > budget - metric_bytes:
        raise ResourceError("MPS geometry bookkeeping exceeds available memory.")
    active = sorted(
        {q for gate in circuit.operations if gate.name != "barrier" for q in gate.qubits}
    )
    if not active:
        return np.zeros((n_p, n_p), dtype=np.float64)
    if len(active) < circuit.num_qubits:
        circuit = remap_circuit(
            circuit,
            {q: i for i, q in enumerate(active)},
            {},
            operations=(g for g in circuit.operations if g.name != "barrier"),
        )
    budget -= metric_bytes
    max_bond_dimension, _ = _differential_admission(
        circuit, max_bond_dimension, tolerance, budget, record_tape=False
    )

    order = list(range(circuit.num_qubits))
    psi_sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in order]
    dpsi: list[list[np.ndarray] | None] = [None] * n_p
    dpsi_canonical: list[bool] = [False] * n_p
    dpsi_center: list[int] = [0] * n_p
    ops = _TensorOps()
    center = 0
    canonical = True
    n_sites = len(psi_sites)

    for gate, wires in _routed(circuit, order, multisite=True):
        if gate is None:
            matrix = _FIXED["swap"]
            eval_params: tuple[float, ...] = ()
            deriv_entries: list[tuple[int, int, float]] = []
        else:
            eval_params = tuple(float(v.evaluate(binding)) for v in gate.params)
            matrix = _gate_matrix(gate.name, eval_params, ops, gate.matrix)
            deriv_entries = []
            for p_slot, expr in enumerate(gate.params):
                for pname in getattr(expr, "parameters", ()):
                    if pname in p_index:
                        dval = float(expr.derivative(pname).evaluate(binding))
                        if dval != 0.0:
                            deriv_entries.append((p_slot, p_index[pname], dval))

        # 1. Propagate existing derivative MPS states forward by U_t
        for idx_p in range(n_p):
            cur = dpsi[idx_p]
            if cur is None:
                continue
            if len(wires) == 1:
                q = wires[0]
                cur[q] = _apply_1q_site(cur[q], matrix, in_place=True)
            else:
                a_d, b_d = min(wires), max(wires)
                if tolerance is not None:
                    if dpsi_canonical[idx_p]:
                        _move_center(cur, dpsi_center[idx_p], a_d)
                    else:
                        _move_center(cur, 0, a_d)
                        _move_center(cur, n_sites - 1, a_d)
                        dpsi_canonical[idx_p] = True
                    dpsi_center[idx_p] = b_d
                else:
                    if a_d == dpsi_center[idx_p]:
                        dpsi_center[idx_p] = b_d
                    else:
                        dpsi_canonical[idx_p] = False
                max_bond_deriv = _auxiliary_gate_rank(cur, wires, (psi_sites, *dpsi), budget)
                _apply_unnormalized_gate(cur, wires, matrix, max_bond_deriv, tolerance)

        # 2. Propagate |psi> forward by U_t
        if len(wires) == 1:
            q = wires[0]
            psi_sites[q] = _apply_1q_site(psi_sites[q], matrix, in_place=True)
        else:
            a, b = min(wires), max(wires)
            will_truncate = _gate_rank_bound(psi_sites, wires) > max_bond_dimension
            if tolerance is not None or will_truncate:
                if canonical:
                    _move_center(psi_sites, center, a)
                else:
                    _move_center(psi_sites, 0, a)
                    _move_center(psi_sites, n_sites - 1, a)
                    canonical = True
                center = b
            elif a == center:
                center = b
            else:
                canonical = False
            for _ in _gate_splits(psi_sites, wires, matrix, max_bond_dimension, tolerance):
                pass

        # 3. Inject local derivative contributions D = (dU/dtheta) U^dagger |psi_{t+1}>
        if gate is not None and deriv_entries:
            mat_dag = matrix.conj().T
            slot_cache: dict[int, np.ndarray] = {}
            for p_slot, p_idx, d_expr in deriv_entries:
                if p_slot not in slot_cache:
                    dU = _derivative_matrix(gate.name, eval_params, p_slot, matrix)
                    slot_cache[p_slot] = dU @ mat_dag
                max_bond_deriv = _auxiliary_gate_rank(
                    psi_sites,
                    wires,
                    (psi_sites, *dpsi),
                    budget,
                    reserve=_differential_resident((psi_sites,)),
                )
                delta = _mps_apply_local_op_copy(
                    psi_sites, wires, d_expr * slot_cache[p_slot], max_bond_deriv, tolerance
                )
                if dpsi[p_idx] is None:
                    dpsi[p_idx] = delta
                    dpsi_canonical[p_idx] = False
                else:
                    dpsi[p_idx] = _auxiliary_sum(
                        dpsi[p_idx], delta, (psi_sites, *dpsi, delta), budget, 0, tolerance
                    )
                    dpsi_canonical[p_idx] = False

    # 4. Assemble exact Fubini-Study metric g_{ij} = Re(<d_i psi | d_j psi> - alpha_i^* alpha_j)
    alpha = np.zeros(n_p, dtype=np.complex128)
    for i in range(n_p):
        if dpsi[i] is not None:
            alpha[i] = _mps_inner_product(psi_sites, dpsi[i])

    metric = np.zeros((n_p, n_p), dtype=np.float64)
    for i in range(n_p):
        if dpsi[i] is None:
            continue
        for j in range(i, n_p):
            if dpsi[j] is None:
                continue
            ov = _mps_inner_product(dpsi[i], dpsi[j])
            val = float((ov - np.conj(alpha[i]) * alpha[j]).real)
            metric[i, j] = val
            metric[j, i] = val

    return 0.5 * (metric + metric.T)


def mps_inner_product(bra_sites: list[np.ndarray], ket_sites: list[np.ndarray]) -> complex:
    """Compute exact MPS overlap <bra | ket> across arbitrary qubit counts in O(n * chi^3)."""
    if len(bra_sites) == 0 or len(bra_sites) != len(ket_sites):
        raise ValidationError(
            "bra_sites and ket_sites must be non-empty sequences of equal length."
        )
    return _mps_inner_product(bra_sites, ket_sites)


def mps_log_inner_product(
    bra_sites: list[np.ndarray], ket_sites: list[np.ndarray]
) -> tuple[complex, float]:
    """Return (unit phase, log absolute overlap), including subnormal overlaps.

    The environment is power-of-magnitude rescaled only when necessary.
    This keeps the contraction finite on long registers without 2**n storage.
    """
    if len(bra_sites) == 0 or len(bra_sites) != len(ket_sites):
        raise ValidationError("MPS sequences must have equal nonzero length.")
    if _MPS_OVERLAP_C is not None and all(
        isinstance(t, np.ndarray) and t.dtype == np.complex128 and max(t.shape) <= 24
        for row in (bra_sites, ket_sites)
        for t in row
    ):
        bra = [np.ascontiguousarray(t) for t in bra_sites]
        ket = [np.ascontiguousarray(t) for t in ket_sites]
        try:
            z, log_scale = _MPS_OVERLAP_C(bra, ket, True, True)
        except TypeError:
            pass  # An older optional extension may not expose scaled overlap.
        else:
            mag = abs(z)
            return (z / mag, log_scale + math.log(mag)) if mag else (0j, -math.inf)
    env = np.ones((1, 1), dtype=np.complex128)
    log_scale = 0.0
    for b, k in zip(bra_sites, ket_sites, strict=True):
        bl, _, br = b.shape
        kl, _, kr = k.shape
        tmp = (env.T @ b.conj().reshape(bl, 2 * br)).reshape(kl * 2, br)
        env = tmp.T @ k.reshape(kl * 2, kr)
        peak = float(max(np.max(np.abs(env.real)), np.max(np.abs(env.imag))))
        if not math.isfinite(peak):
            raise NumericalError("MPS overlap contraction is not finite.")
        if peak == 0:
            return 0j, -math.inf
        if peak < 1e-100 or peak > 1e100:
            env = env / peak
            log_scale += math.log(peak)
    z = complex(env[0, 0])
    mag = abs(z)
    if mag == 0:
        return 0j, -math.inf
    return z / mag, log_scale + math.log(mag)


def mps_fidelity(bra_sites: list[np.ndarray], ket_sites: list[np.ndarray]) -> float:
    """Compute exact MPS state fidelity |<bra | ket>|^2 / (<bra|bra><ket|ket>)."""
    ov = mps_inner_product(bra_sites, ket_sites)
    na = float(mps_inner_product(bra_sites, bra_sites).real)
    nb = float(mps_inner_product(ket_sites, ket_sites).real)
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(min(1.0, max(0.0, (abs(ov) ** 2) / (na * nb))))


def _local_hermitian_spectrum(h_mat, arity):
    h_arr = np.asarray(h_mat, dtype=np.complex128)
    dim = 1 << arity
    if h_arr.shape != (dim, dim):
        raise ValidationError(
            f"Local Hamiltonian must have shape ({dim}, {dim}), got {h_arr.shape}."
        )
    if not np.all(np.isfinite(h_arr)):
        raise ValidationError("Local Hamiltonian must contain only finite entries.")
    if not np.allclose(h_arr, h_arr.conj().T, atol=1e-10, rtol=1e-8):
        raise ValidationError("Local Hamiltonian must be Hermitian.")
    return np.linalg.eigh(0.5 * h_arr + 0.5 * h_arr.conj().T)


def _hermitian_expm_4x4(h_mat: np.ndarray, factor: complex) -> np.ndarray:
    """Compatibility helper for a two-wire Hermitian exponential."""
    values, vectors = _local_hermitian_spectrum(h_mat, 2)
    return (vectors * np.exp(factor * values)[None, :]) @ vectors.conj().T


def _local_hamiltonian_terms(terms, n_sites, budget):
    """Normalize legacy bond indices and general ordered wire tuples."""
    if isinstance(terms, Mapping):
        items = terms.items()
    else:
        if len(terms) != n_sites - 1:
            raise ValidationError(f"Expected {n_sites - 1} nearest-neighbor bond Hamiltonians.")
        items = enumerate(terms)
    result = []
    seen = set()
    resident = 0
    for key, matrix in items:
        if isinstance(key, tuple):
            wires = tuple(integer(q, "Hamiltonian wire", 0) for q in key)
        else:
            bond = integer(key, "Bond index", 0)
            wires = (bond, bond + 1)
        if not wires or len(set(wires)) != len(wires) or max(wires) >= n_sites:
            raise ValidationError("Hamiltonian wires must be distinct and within the MPS.")
        if wires in seen:
            raise ValidationError("Duplicate ordered Hamiltonian wire tuple.")
        seen.add(wires)
        arity = len(wires)
        if 2 * arity > max(0, budget).bit_length():
            raise ResourceError("Local Hamiltonian matrix exceeds memory.")
        dim = 1 << arity
        resident += 16 * dim * dim + 256 * (1 + arity)
        if resident + 256 * dim * dim > budget:
            raise ResourceError("Local Hamiltonian eigensystem workspace exceeds memory.")
        h = np.asarray(matrix, dtype=np.complex128)
        if h.shape != (dim, dim):
            raise ValidationError(f"Local Hamiltonian must have shape ({dim}, {dim}).")
        result.append((wires, h))
    return result


def _mps_live_bytes(sites):
    return sum(256 + 16 * math.prod(site.shape) for site in sites)


def _admit_mps_sites(sites, budget):
    if not sites:
        raise ValidationError("MPS must have at least one site.")
    shapes = [np.shape(core) for core in sites]
    if (
        any(len(shape) != 3 or shape[1] != 2 or min(shape) < 1 for shape in shapes)
        or shapes[0][0] != 1
        or shapes[-1][-1] != 1
        or any(a[-1] != b[0] for a, b in zip(shapes, shapes[1:], strict=False))
    ):
        raise ValidationError("MPS cores must have compatible open-boundary qubit shapes.")
    resident = sum(256 + 32 * a * b for a, _, b in shapes)
    max_core = max(a * b for a, _, b in shapes)
    if 2 * resident + 1024 * max_core > budget:
        raise ResourceError("MPS input and canonicalization workspace exceed memory.")
    if any(not np.isfinite(core).all() for core in sites):
        raise ValidationError("MPS cores must be finite.")
    return resident


def _local_mps_gate_admission(sites, wires, budget):
    """Bound the contraction and full-rank factorization from current core shapes."""
    arity = len(wires)
    start, end = min(wires), max(wires) + 1
    left, right = sites[start].shape[0], sites[end - 1].shape[-1]
    dim = 1 << arity
    largest = max(
        left * (1 << span) * sites[start + span - 1].shape[-1] for span in range(1, arity + 1)
    )
    if arity == 1:
        needed = 128 * left * right + 256
    else:
        needed = 512 * largest + 64 * dim * dim
        split_left = left
        partial = 0
        for remaining in range(arity - 1, 0, -1):
            rows, cols = 2 * split_left, (1 << remaining) * right
            rank = min(rows, cols)
            needed = max(needed, partial + 512 * rows * cols + 64 * dim * dim)
            partial += 32 * split_left * rank
            split_left = rank
    if _mps_live_bytes(sites) + needed > budget:
        raise ResourceError("Local MPS contraction or factorization exceeds memory.")
    return _gate_rank_bound(sites, wires) if arity > 1 else 1


def _routed_mps_matrix_element(bra, ket, wires, matrix, workspace):
    """Apply an arbitrary ordered local operator without changing the input MPS."""
    from .dense import _FIXED

    if workspace <= 0:
        raise ResourceError("Krylov MPS matrix element exceeds memory.")
    if max(wires) - min(wires) + 1 == len(wires):
        # Existing adjacent kernels avoid copying the rest of the state.
        _local_mps_gate_admission(ket, wires, workspace + _mps_live_bytes(ket))
        return _mps_local_matrix_element(bra, ket, wires, matrix)
    order = list(range(len(ket)))
    plan = SimpleNamespace(operations=[SimpleNamespace(name="local", qubits=wires, matrix=matrix)])
    out = list(ket)
    for gate, local in _routed(plan, order, multisite=True, restore_order=True):
        op = _FIXED["swap"] if gate is None else gate.matrix
        # Count borrowed tensors conservatively as resident here.
        rank = _local_mps_gate_admission(out, local, workspace)
        if len(local) == 1:
            out[local[0]] = _apply_1q_site(out[local[0]], op, in_place=False)
        else:
            _apply_unnormalized_gate(out, local, op, rank, None)
    return _mps_inner_product(bra, out)


def _apply_canonical_local(sites, wires, matrix, center, cap, tolerance, budget):
    """Apply a contiguous operator to a normalized canonical MPS."""
    _local_mps_gate_admission(sites, wires, budget)
    a, b = min(wires), max(wires)
    if a == b:
        sites[a] = _apply_1q_site(sites[a], matrix, in_place=False)
        return center, 0.0
    # QR center movement may coexist with a dense local buffer of the
    # largest current site; it cannot increase any intervening bond.
    if _mps_live_bytes(sites) + 1024 * max(s.shape[0] * s.shape[2] for s in sites) > budget:
        raise ResourceError("MPS canonical movement exceeds memory.")
    _shift_center_to_pair(sites, center, a, b) if len(wires) == 2 else _move_center(
        sites, center, a
    )
    rank = _local_mps_gate_admission(sites, wires, budget)
    limit = rank if cap is None else min(cap, rank)
    updates = _gate_splits(sites, wires, matrix, limit, tolerance)
    return b, sum(float(loss) for loss, _ in updates)


def mps_tebd_evolve(
    sites: list[np.ndarray],
    bond_hamiltonians: Mapping[int | tuple[int, ...], np.ndarray] | list[np.ndarray],
    *,
    dt: float,
    n_steps: int = 1,
    max_bond_dimension: int | None = None,
    max_discarded_weight: float | None = 1e-12,
    imaginary_time: bool = False,
    max_memory_mb: float | None = None,
) -> tuple[list[np.ndarray], float]:
    """Symmetric second-order local-Hamiltonian evolution of an open MPS.

    Integer keys denote legacy adjacent bonds; ordered tuples denote arbitrary
    distinct wires, including single-site or nonadjacent multi-site terms.
    Disjoint terms share a Trotter layer; routing restores original wire order.
    An omitted rank ceiling retains every rank required by the truncation
    tolerance, or raises if its actual working tensors cannot fit in memory.
    Imaginary-time evolution returns a normalized state.
    """
    n_sites = len(sites)
    n_steps = integer(n_steps, "n_steps", 1)
    cap = (
        None if max_bond_dimension is None else integer(max_bond_dimension, "max_bond_dimension", 1)
    )
    _, tol = _validate_mps_truncation_params(1, max_discarded_weight)
    dt_val = real(dt)
    budget = resolve_memory_budget_bytes(max_memory_mb)
    original_bytes = _admit_mps_sites(sites, budget)
    budget -= original_bytes
    terms = _local_hamiltonian_terms(bond_hamiltonians, n_sites, budget)
    # Greedy disjoint layers reduce to the ordinary even/odd schedule on a chain.
    layers = []
    supports = []
    for wires, h in terms:
        support = set(wires)
        for i, occupied in enumerate(supports):
            if support.isdisjoint(occupied):
                layers[i].append((wires, h))
                occupied.update(support)
                break
        else:
            supports.append(support)
            layers.append([(wires, h)])
    if not layers:
        return [np.array(s, dtype=np.complex128, copy=True) for s in sites], 0.0
    storage = sum(3 * h.nbytes + 512 for _, h in terms)
    if storage + original_bytes + 256 * max(h.size for _, h in terms) > budget:
        raise ResourceError("TEBD local exponentials and state exceed memory.")
    budget -= storage
    schedule = []
    for i, layer in enumerate(layers):
        step = dt_val if i == len(layers) - 1 else 0.5 * dt_val
        factor = -step if imaginary_time else -1j * step
        block = []
        for wires, h in layer:
            values, vectors = _local_hermitian_spectrum(h, len(wires))
            if imaginary_time:
                # A scalar factor cancels under normalization and prevents overflow.
                values = values - (values[0] if step >= 0 else values[-1])
            matrix = (vectors * np.exp(factor * values)[None, :]) @ vectors.conj().T
            block.append(SimpleNamespace(name="local", qubits=wires, matrix=matrix))
        schedule.append(block)
    operations = [op for block in schedule for op in block]
    operations += [op for block in reversed(schedule[:-1]) for op in reversed(block)]
    plan = SimpleNamespace(operations=operations)
    from .dense import _FIXED

    work = [np.array(s, dtype=np.complex128, order="C", copy=True) for s in sites]
    if cap is not None and any(max(s.shape[0], s.shape[2]) > cap for s in work):
        raise ValidationError("Initial MPS bond exceeds the explicit max_bond_dimension.")
    for k in range(n_sites - 1, 0, -1):
        _move_center(work, k, k - 1)
    center, total_discarded = 0, 0.0
    if imaginary_time:
        norm = np.linalg.norm(work[0])
        if not np.isfinite(norm) or norm <= 0:
            raise NumericalError("MPS state must have finite nonzero norm.")
        work[0] /= norm
    for _ in range(n_steps):
        order = list(range(n_sites))
        for op, wires in _routed(plan, order, multisite=True, restore_order=True):
            matrix = _FIXED["swap"] if op is None else op.matrix
            if imaginary_time and len(wires) == 1:
                if (
                    _mps_live_bytes(work) + 1024 * max(s.shape[0] * s.shape[2] for s in work)
                    > budget
                ):
                    raise ResourceError("MPS canonical movement exceeds memory.")
                _move_center(work, center, wires[0])
                center = wires[0]
            center, loss = _apply_canonical_local(work, wires, matrix, center, cap, tol, budget)
            total_discarded += loss
            if imaginary_time:
                norm = np.linalg.norm(work[center])
                if not np.isfinite(norm) or norm <= 0:
                    raise NumericalError("MPS imaginary-time state norm became non-finite or zero.")
                work[center] /= norm
    return work, float(total_discarded)
