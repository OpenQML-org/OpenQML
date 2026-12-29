"""Shared Pauli measurement plans, total shot budgets and covariance-aware estimates."""

import math
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, replace

import numpy as np

from .._math import _popcount_uint
from ..compute.kernel import get_compute_kernel
from ..errors import BackendError, NumericalError, ValidationError, _as_tuple
from ..ir.core import integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from ..ir.parameters import real
from ..runtime.backends import BackendCapabilities, ExecutionOptions, get_backend

_CODE_TO_PAULI = ("I", "X", "Z", "Y")


def _pack_bits_compact(bits: np.ndarray) -> np.ndarray:
    """Pack a 2D (N, width) binary array into the tightest unsigned integer dtype.

    Returns 1D uint8/uint16/uint32/uint64 for width <= 64, else 2D (N, n_words) uint64.
    """
    n_rows, width = bits.shape
    packed = np.packbits(bits, axis=1, bitorder="little")
    n_bytes = packed.shape[1]
    if width <= 8:
        return np.ascontiguousarray(packed).ravel()
    if width <= 16:
        target_bytes, dtype = 2, np.uint16
    elif width <= 32:
        target_bytes, dtype = 4, np.uint32
    elif width <= 64:
        target_bytes, dtype = 8, np.uint64
    else:
        n_words = (width + 63) // 64
        target_bytes, dtype = n_words * 8, np.uint64
    if n_bytes < target_bytes:
        padded = np.zeros((n_rows, target_bytes), dtype=np.uint8)
        padded[:, :n_bytes] = packed
        packed = padded
    words = np.ascontiguousarray(packed).view(dtype)
    if width <= 64:
        return words.ravel()
    return words


def _infer_num_qubits(length: int, num_qubits: int | None) -> int:
    """Validate and infer qubit count from a 2^n state or probability array length."""
    if length <= 0 or (length & (length - 1)) != 0:
        raise ValidationError("Array length must be a positive power of two.")
    inferred = length.bit_length() - 1
    if num_qubits is not None:
        n = integer(num_qubits, "num_qubits", 0)
        if n != inferred:
            raise ValidationError(f"Expected array length {1 << n} for {n} qubits, got {length}.")
        return n
    return inferred


def format_bitstring_counts(
    outcomes: np.ndarray,
    counts: np.ndarray,
    num_qubits: int,
) -> dict[str, int]:
    """Format observed integer outcomes and shot counts as canonical bitstring counts.

    Only non-zero outcomes are formatted, avoiding allocation of a 2^n string table.
    """
    n = integer(num_qubits, "num_qubits", 1)
    out_arr = np.asarray(outcomes)
    cnt_arr = np.asarray(counts)
    if out_arr.ndim != 1 or cnt_arr.ndim != 1 or out_arr.shape[0] != cnt_arr.shape[0]:
        raise ValidationError("outcomes and counts must be 1D arrays of equal length.")
    if out_arr.size == 0:
        return {}
    if np.any(cnt_arr < 0):
        raise ValidationError("Shot counts must be nonnegative.")
    nz = cnt_arr > 0
    if not np.all(nz):
        out_arr = out_arr[nz]
        cnt_arr = cnt_arr[nz]
    if out_arr.size == 0:
        return {}
    fmt = f"0{n}b"
    return {
        format(int(k), fmt): int(c)
        for k, c in zip(out_arr.tolist(), cnt_arr.tolist(), strict=False)
    }


def sample_outcomes(
    probabilities: np.ndarray,
    shots: int,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample measurement outcomes from a discrete probability distribution.

    Uses multinomial sampling for dense small-to-medium state spaces and
    vectorized inverse-CDF sampling with bincount/unique aggregation for large
    state spaces.

    Returns ``(unique_outcomes, counts)`` as 1D ``int64`` arrays containing only
    outcomes with positive shot counts.
    """
    n_shots = integer(shots, "shots", 0)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0:
        raise ValidationError("probabilities must be a non-empty 1D array.")
    if not np.isfinite(probs).all() or np.any(probs < -1e-12):
        raise ValidationError("probabilities must be finite and nonnegative.")
    if np.any(probs < 0.0):
        probs = np.maximum(probs, 0.0)
    total = float(probs.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValidationError("probabilities must have a positive finite sum.")
    if abs(total - 1.0) > 1e-12:
        probs = probs / total

    if n_shots == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    gen = np.random.default_rng(seed) if rng is None else rng
    n_states = probs.size

    if n_states <= 16384 and (n_shots >= n_states // 2 or (n_states <= 1024 and n_shots >= 64)):
        if total != 1.0:
            probs = probs / float(probs.sum())
        draws = gen.multinomial(n_shots, probs)
        nz = np.flatnonzero(draws)
        return nz.astype(np.int64), draws[nz].astype(np.int64)

    cdf = np.cumsum(probs, dtype=np.float64)
    cdf[-1] = 1.0
    u = gen.random(n_shots)
    samples = np.searchsorted(cdf, u, side="right")
    if samples.size:
        np.minimum(samples, n_states - 1, out=samples)

    if n_states <= 65536 and n_shots >= n_states // 4:
        counts_full = np.bincount(samples, minlength=n_states)
        nz = np.flatnonzero(counts_full)
        return nz.astype(np.int64), counts_full[nz].astype(np.int64)

    unique_out, unique_cnt = np.unique(samples, return_counts=True)
    return unique_out.astype(np.int64), unique_cnt.astype(np.int64)


def sample_counts_from_probabilities(
    probabilities: np.ndarray,
    shots: int,
    *,
    num_qubits: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, int]:
    """Sample canonical bitstring counts directly from a 2^n probability vector."""
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1:
        raise ValidationError("probabilities must be a 1D array.")
    n = _infer_num_qubits(probs.size, num_qubits)
    if n < 1:
        raise ValidationError("At least 1 qubit is required for bitstring counts.")
    outcomes, counts = sample_outcomes(probs, shots, seed=seed, rng=rng)
    return format_bitstring_counts(outcomes, counts, n)


def sample_counts_from_statevector(
    statevector: np.ndarray,
    shots: int,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, int]:
    """Sample canonical bitstring counts from a statevector without complex abs copies."""
    state = np.asarray(statevector)
    if state.ndim != 1:
        raise ValidationError("statevector must be a 1D array.")
    n = _infer_num_qubits(state.size, None)
    if n < 1:
        raise ValidationError("At least 1 qubit is required for bitstring counts.")
    if np.iscomplexobj(state):
        re = state.real
        im = state.imag
        probs = re * re + im * im
    else:
        real_state = np.asarray(state, dtype=np.float64)
        probs = real_state * real_state
    outcomes, counts = sample_outcomes(probs, shots, seed=seed, rng=rng)
    return format_bitstring_counts(outcomes, counts, n)


def reverse_bit_order(
    array: np.ndarray,
    *,
    num_qubits: int | None = None,
) -> np.ndarray:
    """Reverse qubit bit order of a 2^n statevector or probability vector."""
    arr = np.asarray(array)
    if arr.ndim != 1:
        raise ValidationError("array must be 1D.")
    n = _infer_num_qubits(arr.size, num_qubits)
    if n <= 1:
        return arr.copy()
    return np.ascontiguousarray(
        arr.reshape((2,) * n).transpose(tuple(range(n - 1, -1, -1)))
    ).ravel()


def marginal_probabilities(
    probabilities: np.ndarray,
    qubits: Sequence[int],
    *,
    num_qubits: int | None = None,
) -> np.ndarray:
    """Compute exact marginal probabilities over an ordered subset of qubits.

    Uses a single tensor reshape and axis reduction rather than looping over 2^n states.
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1:
        raise ValidationError("probabilities must be a 1D array.")
    n = _infer_num_qubits(probs.size, num_qubits)
    keep = tuple(integer(q, "qubit", 0) for q in qubits)
    if any(q >= n for q in keep):
        raise ValidationError(f"Qubit indices must lie in [0, {n - 1}].")
    if len(set(keep)) != len(keep):
        raise ValidationError("Marginal qubit indices must be unique.")
    if not keep:
        return np.array([float(probs.sum())], dtype=np.float64)
    if keep == tuple(range(n)):
        return probs.copy()

    keep_set = set(keep)
    trace_axes = tuple(q for q in range(n) if q not in keep_set)
    tensor = probs.reshape((2,) * n)
    reduced = tensor.sum(axis=trace_axes) if trace_axes else tensor
    kept_sorted = tuple(q for q in range(n) if q in keep_set)
    if keep != kept_sorted:
        axis_map = {q: idx for idx, q in enumerate(kept_sorted)}
        perm = tuple(axis_map[q] for q in keep)
        reduced = np.ascontiguousarray(reduced.transpose(perm))
    return reduced.ravel()


def marginal_counts(
    counts: Mapping[str, int],
    qubits: Sequence[int],
    *,
    num_qubits: int | None = None,
) -> dict[str, int]:
    """Compute marginal bitstring counts over an ordered subset of qubits."""
    if not counts:
        return {}
    keys = []
    vals = []
    width = num_qubits
    for bits, count in counts.items():
        if (
            not isinstance(bits, str)
            or isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
        ):
            raise ValidationError("counts must map bitstrings to nonnegative integers.")
        if width is None:
            width = len(bits)
        elif len(bits) != width:
            raise ValidationError("All bitstrings in counts must share the same width.")
        if count != 0:
            keys.append(bits)
            vals.append(int(count))
    if width is None or width == 0:
        return {}
    keep = tuple(integer(q, "qubit", 0) for q in qubits)
    if any(q >= width for q in keep):
        raise ValidationError(f"Qubit indices must lie in [0, {width - 1}].")
    if len(set(keep)) != len(keep):
        raise ValidationError("Marginal qubit indices must be unique.")
    if not keys:
        return {}
    if not keep:
        return {"": sum(vals)}

    try:
        raw = np.frombuffer("".join(keys).encode("ascii"), dtype=np.uint8).reshape(len(keys), width)
    except UnicodeEncodeError as exc:
        raise ValidationError("Bitstrings must contain only '0' and '1'.") from exc
    if not np.all((raw == 48) | (raw == 49)):
        raise ValidationError("Bitstrings must contain only '0' and '1'.")

    k = len(keep)
    sub_bits = raw[:, np.asarray(keep, dtype=np.intp)] - np.uint8(48)
    counts_arr = np.asarray(vals, dtype=np.int64)

    if k <= 64:
        weights = np.uint64(1) << np.arange(k - 1, -1, -1, dtype=np.uint64)
        sub_ints = (sub_bits.astype(np.uint64) * weights[None, :]).sum(axis=1)
        if k <= 16 and len(keys) >= (1 << k) // 8:
            acc = np.zeros(1 << k, dtype=np.int64)
            np.add.at(acc, sub_ints, counts_arr)
            nz = np.flatnonzero(acc)
            return format_bitstring_counts(nz, acc[nz], k)
        uniq, inv = np.unique(sub_ints, return_inverse=True)
        agg = np.zeros(uniq.size, dtype=np.int64)
        np.add.at(agg, inv, counts_arr)
        return format_bitstring_counts(uniq, agg, k)

    sub_ascii = (sub_bits + np.uint8(48)).tobytes()
    out: dict[str, int] = {}
    for idx, c in enumerate(vals):
        s = sub_ascii[idx * k : (idx + 1) * k].decode("ascii")
        out[s] = out.get(s, 0) + c
    return out


def _compact_uint_dtype(width: int) -> np.dtype:
    if width <= 8:
        return np.uint8
    if width <= 16:
        return np.uint16
    if width <= 32:
        return np.uint32
    return np.uint64


def _counts_to_packed_outcomes(
    counts: Mapping[str, int] | tuple[np.ndarray, np.ndarray],
    num_qubits: int | None,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Convert bitstring counts or (outcomes, counts) arrays to packed unsigned outcomes.

    Returns ``(outcomes_packed, counts_f64, width, is_big_endian_int)``.
    """
    if isinstance(counts, Mapping):
        if not counts:
            raise ValidationError("counts must be non-empty.")
        keys = []
        vals = []
        width = num_qubits
        for bits, count in counts.items():
            if (
                not isinstance(bits, str)
                or isinstance(count, bool)
                or not isinstance(count, (int, np.integer))
                or count < 0
            ):
                raise ValidationError("counts must map bitstrings to nonnegative integers.")
            if width is None:
                width = len(bits)
            elif len(bits) != width:
                raise ValidationError("All bitstrings in counts must share the same width.")
            if count != 0:
                keys.append(bits)
                vals.append(int(count))
        if not keys or width is None or width == 0:
            raise ValidationError("counts must contain at least one positive shot.")
        try:
            raw = np.frombuffer("".join(keys).encode("ascii"), dtype=np.uint8).reshape(
                len(keys), width
            )
        except UnicodeEncodeError as exc:
            raise ValidationError("Bitstrings must contain only '0' and '1'.") from exc
        if not np.all((raw == 48) | (raw == 49)):
            raise ValidationError("Bitstrings must contain only '0' and '1'.")
        return (
            _pack_bits_compact(raw - np.uint8(48)),
            np.asarray(vals, dtype=np.float64),
            width,
            False,
        )

    if isinstance(counts, tuple) and len(counts) == 2:
        cnt_arr = np.asarray(counts[1], dtype=np.float64)
        raw_out = np.asarray(counts[0])
        if raw_out.ndim != 1 or cnt_arr.ndim != 1 or raw_out.shape[0] != cnt_arr.shape[0]:
            raise ValidationError("Integer counts tuple must contain equal-length 1D arrays.")
        if raw_out.size == 0 or np.any(cnt_arr < 0) or float(cnt_arr.sum()) <= 0.0:
            raise ValidationError("counts must contain positive total shots.")
        if num_qubits is None:
            raise ValidationError("num_qubits is required when passing integer outcome arrays.")
        width = integer(num_qubits, "num_qubits", 1)
        if width > 64:
            return _ints_to_words(raw_out.tolist(), width, big_endian=True), cnt_arr, width, True
        out_arr = raw_out.astype(_compact_uint_dtype(width), copy=False)
        return out_arr, cnt_arr, width, True

    raise ValidationError("counts must be a bitstring mapping or an (outcomes, counts) tuple.")


def _ints_to_words(
    items: Sequence[int | np.integer],
    width: int,
    *,
    big_endian: bool,
) -> np.ndarray:
    """Convert arbitrary-width non-negative integers in [0, 2^width) to (N, n_words) uint64."""
    limit = 1 << width
    clean: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValidationError("Integer outcome/mask sequences must contain integers.")
        v = int(item)
        if v < 0 or v >= limit:
            raise ValidationError(f"Integer values must be in [0, 2^{width}).")
        clean.append(v)
    if big_endian:
        n_words = (width + 63) // 64
        n_bytes = n_words * 8
        buf = b"".join(v.to_bytes(n_bytes, "little") for v in clean)
        return np.frombuffer(buf, dtype=np.uint64).reshape(len(clean), n_words).copy()
    fmt = f"0{width}b"
    raw = "".join(format(v, fmt) for v in clean).encode("ascii")
    bits = np.frombuffer(raw, dtype=np.uint8).reshape(len(clean), width) - np.uint8(48)
    return _pack_bits_compact(bits)


def _paulis_to_masks(
    paulis: Sequence[str | int | np.integer],
    width: int,
    big_endian: bool,
) -> np.ndarray:
    """Convert Pauli strings or integer Z-masks into packed unsigned masks."""
    if not paulis:
        return np.empty(0, dtype=np.uint64)
    first = paulis[0]
    if isinstance(first, str):
        if any(not isinstance(p, str) or len(p) != width for p in paulis):
            raise ValidationError(f"All Pauli words must be strings of length {width}.")
        try:
            p_raw = np.frombuffer("".join(paulis).encode("ascii"), dtype=np.uint8).reshape(
                len(paulis), width
            )
        except UnicodeEncodeError as exc:
            raise ValidationError("Diagonal Pauli words must contain only 'I' and 'Z'.") from exc
        if not np.all((p_raw == 73) | (p_raw == 90)):
            raise ValidationError("Diagonal Pauli words must contain only 'I' and 'Z'.")
        support = p_raw != 73  # 73 == ord('I')
        if big_endian:
            if width > 64:
                return _pack_bits_compact(support[:, ::-1].astype(np.uint8, copy=False))
            dtype = _compact_uint_dtype(width)
            weights = dtype(1) << np.arange(width - 1, -1, -1, dtype=dtype)
            return (support.astype(dtype) * weights[None, :]).sum(axis=1, dtype=dtype)
        return _pack_bits_compact(support)

    if width > 64:
        if isinstance(paulis, np.ndarray):
            if paulis.ndim != 1:
                raise ValidationError("Integer Z-masks must be a 1D sequence.")
            items_m = paulis.tolist()
        else:
            items_m = list(paulis)
        return _ints_to_words(items_m, width, big_endian=big_endian)
    dtype = _compact_uint_dtype(width)
    if isinstance(paulis, np.ndarray):
        raw_masks = paulis
        if raw_masks.ndim != 1:
            raise ValidationError("Integer Z-masks must be a 1D sequence.")
        if raw_masks.dtype == object:
            limit = 1 << width
            items_m = raw_masks.tolist()
            for item in items_m:
                if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                    raise ValidationError("Integer Z-masks must contain integers.")
                if int(item) < 0 or int(item) >= limit:
                    raise ValidationError(f"Integer Z-masks must be in [0, 2^{width}).")
            int_masks = np.array(items_m, dtype=dtype)
        else:
            if raw_masks.dtype == np.bool_ or not np.issubdtype(raw_masks.dtype, np.integer):
                raise ValidationError("Integer Z-masks must contain integers.")
            if np.issubdtype(raw_masks.dtype, np.signedinteger) and np.any(raw_masks < 0):
                raise ValidationError(f"Integer Z-masks must be in [0, 2^{width}).")
            u64 = raw_masks.astype(np.uint64, copy=False)
            if width < 64 and np.any(u64 >= np.uint64(1 << width)):
                raise ValidationError(f"Integer Z-masks must be in [0, 2^{width}).")
            int_masks = u64.astype(dtype, copy=False)
    else:
        limit = 1 << width
        for item in paulis:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise ValidationError("Integer Z-masks must contain integers.")
            if int(item) < 0 or int(item) >= limit:
                raise ValidationError(f"Integer Z-masks must be in [0, 2^{width}).")
        int_masks = np.array(paulis, dtype=dtype)
    if big_endian:
        return int_masks
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    bits = ((int_masks.astype(np.uint64)[:, None] >> shifts[None, :]) & np.uint64(1)).astype(
        np.uint8
    )
    return _pack_bits_compact(bits)


def diagonal_expectations_from_counts(
    counts: Mapping[str, int] | tuple[np.ndarray, np.ndarray],
    paulis: Sequence[str | int | np.integer],
    *,
    num_qubits: int | None = None,
) -> np.ndarray:
    """Compute diagonal Pauli-Z expectations from counts via vectorized popcount.

    Accepts either a ``dict[str, int]`` of canonical bitstring counts or a tuple
    ``(outcomes, counts)`` of integer outcome arrays.
    """
    pauli_list = list(paulis)
    if not pauli_list:
        return np.empty(0, dtype=np.float64)
    if num_qubits is None and isinstance(pauli_list[0], str):
        num_qubits = len(pauli_list[0])
    outcomes, cnt_arr, width, big_endian = _counts_to_packed_outcomes(counts, num_qubits)
    masks = _paulis_to_masks(pauli_list, width, big_endian)
    weights = cnt_arr / float(cnt_arr.sum())

    p_count = masks.shape[0]
    n_unique = outcomes.shape[0]
    multi_word = outcomes.ndim == 2
    if multi_word:
        try:
            from . import _cpu_kernels

            fn = getattr(_cpu_kernels, "diagonal_exp_mw", None)
            if fn is not None:
                raw = fn(
                    np.ascontiguousarray(outcomes, dtype=np.uint64),
                    np.ascontiguousarray(weights, dtype=np.float64),
                    np.ascontiguousarray(masks, dtype=np.uint64),
                )
                return np.frombuffer(raw, dtype=np.float64).copy()
        except Exception:
            pass
    chunk_size = max(128, min(512, n_unique))
    odd_prob = np.zeros(p_count, dtype=np.float64)

    for start in range(0, n_unique, chunk_size):
        end = min(start + chunk_size, n_unique)
        out_chunk = outcomes[start:end]
        if not multi_word:
            parities = _popcount_uint(out_chunk[:, None] & masks[None, :]) & np.uint8(1)
        else:
            n_words = out_chunk.shape[1]
            parities = np.zeros((end - start, p_count), dtype=np.uint8)
            for w in range(n_words):
                parities ^= (
                    _popcount_uint(out_chunk[:, None, w] & masks[None, :, w]) & np.uint8(1)
                ).astype(np.uint8, copy=False)
        odd_prob += weights[start:end] @ parities.astype(np.float64)
    return 1.0 - 2.0 * odd_prob


def pauli_z_expectation_from_counts(
    counts: Mapping[str, int] | tuple[np.ndarray, np.ndarray],
    pauli_or_mask: str | int | np.integer,
    *,
    num_qubits: int | None = None,
) -> float:
    """Compute a single diagonal Pauli-Z expectation from bitstring or integer counts."""
    return float(
        diagonal_expectations_from_counts(counts, (pauli_or_mask,), num_qubits=num_qubits)[0]
    )


def _allocate_shots(shots, importance):
    """Largest remainder allocation with exact conservation of integer shots."""
    if not np.isfinite(importance).all() or np.any(importance < 0) or not np.any(importance > 0):
        raise ValidationError(
            "Measurement importance must be finite, nonnegative, and positive in total."
        )
    ratios = [float(value).as_integer_ratio() for value in importance]
    denominator = max(d for _, d in ratios)
    weights = [n * (denominator // d) for n, d in ratios]
    count = len(weights)
    total = sum(weights)
    quotas = [divmod((shots - 2 * count) * weight, total) for weight in weights]
    allocation = [whole + 2 for whole, _ in quotas]
    remaining = shots - sum(allocation)
    order = sorted(range(count), key=lambda i: -quotas[i][1])
    for index in order[:remaining]:
        allocation[index] += 1
    return tuple(allocation)


@dataclass(frozen=True)
class MeasurementGroup:
    basis: str
    paulis: tuple[str, ...]
    coefficients: tuple[tuple[float, ...], ...]  # observables by terms


@dataclass(frozen=True)
class MeasurementPlan:
    num_qubits: int
    num_observables: int
    constants: tuple[float, ...]
    groups: tuple[MeasurementGroup, ...]

    def allocate(self, shots):
        """Distribute a total per-input-circuit budget, with >=2 shots per group."""
        integer(shots, "shots", 1)
        if shots > np.iinfo(np.int64).max:
            raise ValidationError("shots must fit in a signed 64-bit integer.")
        count = len(self.groups)
        if not count:
            return ()
        if shots < 2 * count:
            raise ValidationError(f"At least {2 * count} shots are needed for {count} groups.")
        scale = max(np.abs(g.coefficients).max() for g in self.groups)
        importance = np.asarray([np.abs(g.coefficients / scale).sum() for g in self.groups])
        return _allocate_shots(shots, importance)


@dataclass(frozen=True)
class EstimateResult:
    values: np.ndarray  # batch by observables
    covariance: np.ndarray  # covariance of the estimated means, batch by observables^2
    shots_per_group: tuple[int, ...]
    plan: MeasurementPlan
    group_sample_variances: np.ndarray | None = None

    @property
    def standard_errors(self):
        return np.sqrt(np.maximum(0, np.diagonal(self.covariance, axis1=-2, axis2=-1)))

    @property
    def shots_per_circuit(self):
        return sum(self.shots_per_group)

    @property
    def execution_count(self):
        return self.values.shape[0] * len(self.plan.groups)


def _measurement_observables(observables):
    if isinstance(observables, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        return (observables,)
    return _as_tuple(observables, "observables")


def _encode_pauli_words_xz(
    sorted_words: list[str], width: int
) -> tuple[list[int], list[int], list[int]]:
    """Encode Pauli words as (x_mask, z_mask, support_mask) Python integers."""
    n_words = len(sorted_words)
    raw = np.frombuffer("".join(sorted_words).encode("ascii"), dtype=np.uint8).reshape(
        n_words, width
    )
    is_x = (raw == 88) | (raw == 89)  # 'X' or 'Y'
    is_z = (raw == 90) | (raw == 89)  # 'Z' or 'Y'
    if width <= 64:
        wx_arr = _pack_bits_compact(is_x)
        wz_arr = _pack_bits_compact(is_z)
        ws_arr = wx_arr | wz_arr
        return wx_arr.tolist(), wz_arr.tolist(), ws_arr.tolist()
    px = np.packbits(is_x, axis=1, bitorder="little")
    pz = np.packbits(is_z, axis=1, bitorder="little")
    wx = [int.from_bytes(px[i].tobytes(), "little") for i in range(n_words)]
    wz = [int.from_bytes(pz[i].tobytes(), "little") for i in range(n_words)]
    ws = [x | z for x, z in zip(wx, wz, strict=True)]
    return wx, wz, ws


def _decode_basis_xz(gx: int, gz: int, width: int) -> str:
    """Reconstruct a Pauli basis string from (x_mask, z_mask) bitmasks."""
    return "".join(_CODE_TO_PAULI[((gx >> q) & 1) | (((gz >> q) & 1) << 1)] for q in range(width))


def _measurement_groups(sorted_words, width):
    if len(sorted_words) >= 16:
        from ._rust import group_measurements

        native = group_measurements(sorted_words, width)
        if native is not None:
            bases, assignments = native
            rows = [[] for _ in bases]
            for word, index in zip(sorted_words, assignments, strict=True):
                rows[index].append(word)
            return tuple(zip(bases, rows, strict=True))
    wx, wz, ws = _encode_pauli_words_xz(sorted_words, width)
    g_x: list[int] = []
    g_z: list[int] = []
    g_s: list[int] = []
    g_paulis: list[list[str]] = []
    for word, x, z, s in zip(sorted_words, wx, wz, ws, strict=True):
        for idx in range(len(g_s)):
            if (((g_x[idx] ^ x) | (g_z[idx] ^ z)) & (g_s[idx] & s)) == 0:
                g_x[idx] |= x
                g_z[idx] |= z
                g_s[idx] |= s
                g_paulis[idx].append(word)
                break
        else:
            g_x.append(x)
            g_z.append(z)
            g_s.append(s)
            g_paulis.append([word])
    return tuple(
        (_decode_basis_xz(x, z, width), items)
        for x, z, items in zip(g_x, g_z, g_paulis, strict=True)
    )


def measurement_plan(observables):
    """Greedy qubit-wise commuting groups shared across every output observable.

    Equal Pauli words are measured once even when reused in many Hamiltonians.
    Identity contributions are analytic and consume no shots. Grouping preserves
    covariance between outputs reconstructed from the same measurement record.
    """
    observables = _measurement_observables(observables)
    if not observables:
        raise ValidationError("A measurement plan needs at least one observable.")
    num_obs = len(observables)
    words, width = {}, None
    if num_obs == 1:
        observable = observables[0]
        if not isinstance(
            observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
        ):
            raise ValidationError("Measurement plans require Pauli observables.")
        for term in _pauli_terms(observable):
            if not isinstance(term, (PauliString, SparsePauliString)):
                raise ValidationError("Measurement plans require Pauli observables.")
            word = _dense_word(term)
            term_width = len(word)
            if width is not None and term_width != width:
                raise ValidationError("All measured observables must share a width.")
            width = term_width
            combined = words.get(word, 0.0) + term.coefficient
            if not math.isfinite(combined):
                raise NumericalError("Combined Pauli coefficient exceeds finite precision.")
            words[word] = combined
        constants = (words.pop("I" * width, 0.0),)
        words = {word: coeff for word, coeff in words.items() if coeff != 0.0}
        if not words:
            return MeasurementPlan(width, 1, constants, ())
        scale = max(abs(coeff) for coeff in words.values())
        sorted_words = sorted(words, key=lambda w: (-abs(words[w] / scale), w))
    else:
        for index, observable in enumerate(observables):
            if not isinstance(
                observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
            ):
                raise ValidationError("Measurement plans require Pauli observables.")
            for term in _pauli_terms(observable):
                if not isinstance(term, (PauliString, SparsePauliString)):
                    raise ValidationError("Measurement plans require Pauli observables.")
                word = _dense_word(term)
                term_width = len(word)
                if width is not None and term_width != width:
                    raise ValidationError("All measured observables must share a width.")
                width = term_width
                coefficients = words.get(word)
                if coefficients is None:
                    coefficients = np.zeros(num_obs)
                    words[word] = coefficients
                combined = float(coefficients[index]) + term.coefficient
                if not math.isfinite(combined):
                    raise NumericalError("Combined Pauli coefficient exceeds finite precision.")
                coefficients[index] = combined
        constants = tuple(words.pop("I" * width, np.zeros(num_obs)))
        words = {word: c for word, c in words.items() if np.any(c)}
        if not words:
            return MeasurementPlan(width, num_obs, constants, ())
        scale = max(float(np.abs(c).max()) for c in words.values())
        sort_weights = {w: -float(np.abs(c / scale).sum()) for w, c in words.items()}
        sorted_words = sorted(words, key=lambda w: (sort_weights[w], w))

    groups = _measurement_groups(sorted_words, width)

    if num_obs == 1:
        built_groups = tuple(
            MeasurementGroup(
                basis,
                tuple(paulis),
                (tuple(words[p] for p in paulis),),
            )
            for basis, paulis in groups
        )
    else:
        built_groups = tuple(
            MeasurementGroup(
                basis,
                tuple(paulis),
                tuple(tuple(row) for row in np.stack([words[p] for p in paulis], axis=1)),
            )
            for basis, paulis in groups
        )
    return MeasurementPlan(width, num_obs, constants, built_groups)


def _rotate(circuit, basis, measured_wires=None):
    offset = circuit.num_clbits
    for wire, pauli in enumerate(basis):
        if pauli == "Y":
            circuit = circuit.sdg(wire).h(wire)
        elif pauli == "X":
            circuit = circuit.h(wire)
    if measured_wires is None:
        measured_wires = range(circuit.num_qubits)
    for index, wire in enumerate(measured_wires):
        circuit = circuit.measure(wire, offset + index)
    return circuit


def _prepare_group_statistics(group, width):
    """Precompute scaled coefficients, exponents, and packed Pauli support masks."""
    coefficients = np.asarray(group.coefficients, dtype=np.float64)
    _, exponent = np.frexp(np.max(np.abs(coefficients), axis=1))
    scaled = np.ldexp(coefficients, -exponent[:, None])
    p_count = len(group.paulis)
    p_raw = np.frombuffer("".join(group.paulis).encode("ascii"), dtype=np.uint8).reshape(
        p_count, width
    )
    masks = _pack_bits_compact(p_raw != 73)  # 73 == ord('I')
    return scaled, exponent, masks


def _statistics(counts, group, width, shots, *, _prepared=None):
    if _prepared is None:
        coefficients, exponent, masks = _prepare_group_statistics(group, width)
    else:
        coefficients, exponent, masks = _prepared

    all_keys = []
    nz_indices = []
    nz_counts = []
    total = 0
    for idx, (bits, count) in enumerate(counts.items()):
        if (
            not isinstance(bits, str)
            or len(bits) != width
            or isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or count < 0
        ):
            raise BackendError("A sampler returned invalid canonical measurement counts.")
        all_keys.append(bits)
        if count != 0:
            c_int = int(count)
            nz_indices.append(idx)
            nz_counts.append(c_int)
            total += c_int

    if all_keys:
        try:
            raw_all = np.frombuffer("".join(all_keys).encode("ascii"), dtype=np.uint8)
        except UnicodeEncodeError as exc:
            raise BackendError("A sampler returned invalid canonical measurement counts.") from exc
        if not np.all((raw_all == 48) | (raw_all == 49)):
            raise BackendError("A sampler returned invalid canonical measurement counts.")

    if total != shots:
        raise BackendError("Measurement counts do not match the requested shot allocation.")

    raw_2d = raw_all.reshape(len(all_keys), width)
    if len(nz_indices) == len(all_keys):
        bits_nz = raw_2d - np.uint8(48)
    else:
        bits_nz = raw_2d[np.asarray(nz_indices, dtype=np.intp)] - np.uint8(48)

    outcomes = _pack_bits_compact(bits_nz)
    counts_arr = np.asarray(nz_counts, dtype=np.float64)
    n_unique = len(nz_counts)
    n_obs = coefficients.shape[0]
    kernel = get_compute_kernel()
    multi_word = outcomes.ndim == 2

    def _chunk_parities(out_chunk):
        if not multi_word:
            return _popcount_uint(out_chunk[:, None] & masks[None, :]) & np.uint8(1)
        return (_popcount_uint(out_chunk[:, None, :] & masks[None, :, :]).sum(axis=-1) & 1).astype(
            np.uint8
        )

    # Subtract reference signs before scoring so constant contributions
    # cannot erase the variation in a different Pauli term:
    # signs - origin = -2 * origin * (parities ^ p0).
    p0 = _chunk_parities(outcomes[:1])[0]
    origin = 1.0 - 2.0 * p0.astype(np.float64)
    mean = np.zeros(n_obs, dtype=np.float64)
    m2 = np.zeros((n_obs, n_obs), dtype=np.float64)

    if n_unique > 1:
        scaled_coeff_T = np.ascontiguousarray((-2.0 * origin)[:, None] * coefficients.T)
        chunk_size = max(128, min(512, n_unique))
        inv_shots = 1.0 / float(shots)
        running_total = 0.0
        for start in range(0, n_unique, chunk_size):
            end = min(start + chunk_size, n_unique)
            c_chunk = counts_arr[start:end]
            c_sum = float(c_chunk.sum())
            par = _chunk_parities(outcomes[start:end])
            flipped = (par ^ p0).astype(np.float64)
            shifted_scores = flipped @ scaled_coeff_T
            w_chunk = c_chunk / c_sum
            chunk_mean = w_chunk @ shifted_scores
            dev = shifted_scores - chunk_mean
            chunk_m2 = (dev * (c_chunk * inv_shots)[:, None]).T @ dev
            if running_total == 0.0:
                mean = chunk_mean
                m2 = chunk_m2
                running_total = c_sum
            else:
                delta = chunk_mean - mean
                combined = running_total + c_sum
                weight = c_sum / combined
                m2 += chunk_m2 + (running_total * inv_shots * weight) * np.outer(delta, delta)
                mean += weight * delta
                running_total = combined

    with np.errstate(over="ignore"):
        mean = np.ldexp(mean + kernel.matmul(coefficients, origin), exponent)
        covariance = np.ldexp(m2 / (shots - 1), exponent[:, None] + exponent[None, :])
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise NumericalError("Measurement mean or covariance exceeds finite precision.")
    return mean, covariance


def estimate(
    circuits,
    observables,
    bindings=None,
    *,
    shots=1024,
    backend="numpy",
    seed=None,
    max_qubits=None,
    max_memory_mb=256,
    max_branches=None,
    shots_per_group=None,
    trim_measurements=True,
):
    """Sample grouped readouts with a total shot budget per original input circuit.

    The returned covariance includes shared-term correlations within each group.
    Independent random streams are used between groups. Standard errors are
    sample-based uncertainty estimates, not guaranteed confidence bounds.
    The default reads only the group's Pauli support. Set trim_measurements
    to False when the sampler needs a full-register readout. Old program
    records remain available until feedback has consumed them.
    """
    from .batch import _bound

    if not isinstance(trim_measurements, bool):
        raise ValidationError("trim_measurements must be a boolean.")
    max_branches = ExecutionOptions(max_qubits, max_memory_mb, seed, max_branches).max_branches
    get_backend(backend)
    plan = measurement_plan(observables)
    allocation = plan.allocate(shots)
    if shots_per_group is not None:
        if isinstance(shots_per_group, (str, bytes, bytearray, Mapping, Set)):
            raise ValidationError("shots_per_group must be an ordered iterable of integers.")
        allocation = tuple(
            integer(n, "group shots", 2) for n in _as_tuple(shots_per_group, "shots_per_group")
        )
        if len(allocation) != len(plan.groups) or (allocation and sum(allocation) != shots):
            raise ValidationError("Group allocations must match the plan and total shot budget.")
    circuits = _bound(circuits, bindings)
    return _estimate_plan(
        circuits,
        plan,
        allocation,
        backend=backend,
        seed=seed,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
        max_branches=max_branches,
        trim_measurements=trim_measurements,
    )


def _estimate_plan(
    circuits,
    plan,
    allocation,
    *,
    backend,
    seed,
    max_qubits,
    max_memory_mb,
    max_branches,
    trim_measurements=True,
):
    from .batch import execute_batch

    if any(c.num_qubits != plan.num_qubits for c in circuits):
        raise ValidationError("Estimate requires circuits of the observable width.")
    values = np.broadcast_to(plan.constants, (len(circuits), plan.num_observables)).copy()
    covariance = np.zeros((len(circuits), plan.num_observables, plan.num_observables))
    group_variances = np.zeros((len(circuits), len(plan.groups)))
    if not circuits:
        return EstimateResult(values, covariance, allocation, plan, group_variances)
    streams = np.random.SeedSequence(seed).spawn(len(plan.groups))
    for group_index, (group, count, stream) in enumerate(
        zip(plan.groups, allocation, streams, strict=True)
    ):
        wires = (
            tuple(q for q, axis in enumerate(group.basis) if axis != "I")
            if trim_measurements
            else tuple(range(plan.num_qubits))
        )
        width = len(wires)
        statistics_group = group
        if width != plan.num_qubits:
            statistics_group = replace(
                group, paulis=tuple("".join(word[q] for q in wires) for word in group.paulis)
            )
        prepared = _prepare_group_statistics(statistics_group, width)
        offsets = {}
        for row, c in enumerate(circuits):
            offsets.setdefault(c.num_clbits, []).append((row, _rotate(c, group.basis, wires)))
        # Readout marginals do not need old program records once feedback has
        # consumed them. Group differing classical widths to preserve batching.
        substreams = stream.spawn(len(offsets)) if len(offsets) > 1 else (stream,)
        for (offset, items), substream in zip(offsets.items(), substreams, strict=True):
            results = execute_batch(
                [c for _, c in items],
                backend=backend,
                shots=count,
                seed=int(substream.generate_state(1)[0]),
                max_qubits=max_qubits,
                max_memory_mb=max_memory_mb,
                max_branches=max_branches,
                classical_bits=tuple(range(offset, offset + width)),
            )
            for (row, _), result in zip(items, results, strict=True):
                mean, cov = _statistics(
                    result.counts, statistics_group, width, count, _prepared=prepared
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    values[row] += mean
                    covariance[row] += cov
                    variance = np.trace(cov) * count
                if not math.isfinite(variance):
                    raise NumericalError("Measurement group variance exceeds finite precision.")
                group_variances[row, group_index] = max(0.0, variance)
    if not np.isfinite(values).all() or not np.isfinite(covariance).all():
        raise NumericalError("Combined measurement mean or covariance exceeds finite precision.")
    return EstimateResult(values, covariance, allocation, plan, group_variances)


@dataclass(frozen=True)
class AdaptiveEstimateResult:
    """Independent estimate; pilot variances are in units of variance_scale squared."""

    production: EstimateResult
    pilot_shots_per_group: tuple[int, ...]
    allocation_variances: tuple[float, ...]
    variance_scale: float = 1.0

    @property
    def values(self):
        return self.production.values

    @property
    def covariance(self):
        return self.production.covariance

    @property
    def standard_errors(self):
        return self.production.standard_errors

    @property
    def shots_per_circuit(self):
        return self.production.shots_per_circuit + sum(self.pilot_shots_per_group)

    @property
    def execution_count(self):
        return self.production.execution_count * (2 if self.pilot_shots_per_group else 1)


def estimate_adaptive(
    circuits,
    observables,
    bindings=None,
    *,
    shots=1024,
    pilot_shots=16,
    variance_floor=0.01,
    backend="numpy",
    seed=None,
    max_qubits=None,
    max_memory_mb=256,
    max_branches=None,
    trim_measurements=True,
):
    """Allocate production shots by pilot covariance (Neyman allocation).

    The objective is the sum of output variances, averaged across batch rows.
    A positive bounded-score floor prevents zero pilot variance from starving
    a group. Independent production samples preserve conditional unbiasedness;
    pilot samples are NOT reused in the reported mean or covariance.
    This is an ideal-sampler allocation method, not hardware error mitigation or
    the full Bayesian/qudit AQUIRE algorithm (arXiv:2605.00682).
    """
    from .batch import _bound

    if not isinstance(trim_measurements, bool):
        raise ValidationError("trim_measurements must be a boolean.")
    shots, pilot_shots = integer(shots, "shots", 1), integer(pilot_shots, "pilot_shots", 2)
    variance_floor = real(variance_floor)
    if not np.isfinite(variance_floor) or not 0 < variance_floor <= 1:
        raise ValidationError("variance_floor must lie in (0, 1].")
    observables = _measurement_observables(observables)
    plan = measurement_plan(observables)
    plan.allocate(shots)  # Validate the total budget before pilot execution.
    groups = len(plan.groups)
    bound = _bound(circuits, bindings)
    options = dict(
        backend=backend,
        max_qubits=max_qubits,
        max_memory_mb=max_memory_mb,
        max_branches=max_branches,
        trim_measurements=trim_measurements,
    )
    if not groups or not bound:
        return AdaptiveEstimateResult(
            estimate(bound, observables, shots=shots, seed=seed, **options), (), ()
        )
    production_shots = shots - groups * pilot_shots
    if production_shots < 2 * groups:
        raise ValidationError(
            "Total shots must cover pilot shots and at least two production shots per group."
        )
    streams = np.random.SeedSequence(seed).spawn(2)
    scale = max(np.abs(g.coefficients).max() for g in plan.groups)
    # Scale only when direct squaring can lose the entire allocation or overflow.
    if not np.finfo(float).tiny ** 0.5 <= scale <= np.finfo(float).max ** 0.25:
        scaled_plan = replace(
            plan,
            constants=(0.0,) * plan.num_observables,
            groups=tuple(
                replace(
                    group, coefficients=tuple(map(tuple, np.asarray(group.coefficients) / scale))
                )
                for group in plan.groups
            ),
        )
    else:
        scale, scaled_plan = 1.0, plan
    pilot = _estimate_plan(
        bound,
        scaled_plan,
        (pilot_shots,) * groups,
        seed=int(streams[0].generate_state(1)[0]),
        **options,
    )
    bounds = np.asarray(
        [np.square(np.abs(g.coefficients).sum(axis=1)).sum() for g in scaled_plan.groups]
    )
    variance = np.maximum(pilot.group_sample_variances.mean(axis=0), variance_floor * bounds)
    if not np.isfinite(variance).all() or not np.any(variance > 0):
        raise ValidationError("Adaptive measurement variance exceeds finite precision.")
    allocation = _allocate_shots(production_shots, np.sqrt(variance))
    production = estimate(
        bound,
        observables,
        shots=production_shots,
        shots_per_group=allocation,
        seed=int(streams[1].generate_state(1)[0]),
        **options,
    )
    return AdaptiveEstimateResult(
        production, (pilot_shots,) * groups, tuple(float(v) for v in variance), scale
    )


@dataclass(frozen=True)
class ShotBackend:
    """Use any registered sampler for quantum-layer forwards and shift-rule backwards."""

    backend: object = "numpy"
    shots: int = 1024
    seed: int | None = None
    name: str = "shot-estimator"

    def __post_init__(self):
        integer(self.shots, "shots", 1)
        if self.shots > np.iinfo(np.int64).max:
            raise ValidationError("shots must fit in a signed 64-bit integer.")
        ExecutionOptions(seed=self.seed)
        sampler = get_backend(self.backend)
        caps = sampler.capabilities
        if not (
            caps.native_sampling
            or callable(getattr(sampler, "run", None))
            or (caps.density_matrix and callable(getattr(sampler, "run_density", None)))
        ):
            raise ValidationError("ShotBackend requires a sampling or state simulation backend.")

    @property
    def capabilities(self):
        native = get_backend(self.backend).capabilities
        return BackendCapabilities(
            gates=native.gates,
            max_qubits=native.max_qubits,
            native_expectations=True,
            native_sampling=True,
            density_matrix=native.density_matrix,
            channels=native.channels,
            reset=native.reset,
            classical_control=native.classical_control,
            classical_writes=native.classical_writes,
            runtime_loops=native.runtime_loops,
            runtime_index_checks=native.runtime_index_checks,
            mid_circuit_measurements=native.mid_circuit_measurements,
            measurement_expectations=native.mid_circuit_measurements,
            sparse_observables=True,
            device_type=native.device_type,
        )

    def expectations_batch(self, circuits, observables, *, options: ExecutionOptions):
        return estimate(
            circuits,
            observables,
            backend=self.backend,
            shots=self.shots,
            seed=self.seed if options.seed is None else options.seed,
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
            max_branches=options.max_branches,
        ).values

    def prepare_gradient_circuit(self, circuit):
        native = get_backend(self.backend)
        prepare = getattr(native, "prepare_gradient_circuit", None)
        return circuit if prepare is None else prepare(circuit)

    def sample_batch(self, circuits, shots, *, options):
        from ..runtime._validation import validate_shots
        from .batch import execute_batch

        return [
            result.counts
            for result in execute_batch(
                circuits,
                backend=self.backend,
                shots=validate_shots(shots),
                seed=self.seed if options.seed is None else options.seed,
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
            )
        ]

    def run(self, circuit, *, options):
        wrapped = get_backend(self.backend)
        if not callable(getattr(wrapped, "run", None)):
            backend_name = getattr(wrapped, "name", self.backend)
            raise ValidationError(
                f"ShotBackend(backend={backend_name!r}) only supports sample() and expectations() "
                "for this backend (statevector run() is unsupported)."
            )
        from .dense import statevector

        return statevector(
            circuit,
            backend=self.backend,
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
        )

    def run_density(self, circuit, *, options):
        wrapped = get_backend(self.backend)
        if not (
            self.capabilities.density_matrix and callable(getattr(wrapped, "run_density", None))
        ):
            backend_name = getattr(wrapped, "name", self.backend)
            raise ValidationError(
                f"ShotBackend(backend={backend_name!r}) only supports sample() and expectations() "
                "for this backend (density-matrix run_density() is unsupported)."
            )
        from .density import density_matrix

        return density_matrix(
            circuit,
            backend=self.backend,
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
            max_branches=options.max_branches,
        )
