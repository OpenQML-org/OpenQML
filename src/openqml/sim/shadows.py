"""Correlated one/two-site locally optimal dual-frame classical shadows.

Independent pilot tomography selects disjoint correlated blocks. Positive,
regularized block states determine weighted dual frames; production samples
alone determine readouts. Every dual is checked against its POVM frame.
Research basis: https://arxiv.org/abs/2511.02555 (v2, June 2026).
This implementation uses bounded blocks and greedy pair matching, not the
paper's full graph-partitioning pipeline.
"""

import math
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from ..compute.kernel import get_compute_kernel, memory_budget
from ..errors import BackendError, NumericalError, ResourceError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.observables import _dense_word, _pauli_terms
from ..ir.parameters import real
from ..runtime.backends import ExecutionOptions
from .dense import _I, _X, _Y, _Z
from .measurement import _measurement_observables, _rotate, measurement_plan

_PAULIS = (_I, _X, _Y, _Z)


def _frame(width):
    local = np.zeros((6, 4))
    for axis in range(3):
        for bit in range(2):
            local[2 * axis + bit, 0] = 1 / 6
            local[2 * axis + bit, axis + 1] = (1 - 2 * bit) / 6
    result = np.ones((1, 1))
    for _ in range(width):
        result = np.kron(result, local)
    return result


def _pauli_basis(width):
    result = []
    for axes in product(range(4), repeat=width):
        matrix = np.ones((1, 1))
        for axis in axes:
            matrix = np.kron(matrix, _PAULIS[axis])
        result.append(matrix)
    return np.asarray(result)


def _density(data, qubits, regularization):
    basis = _pauli_basis(len(qubits))
    coefficients = []
    for axes in product(range(4), repeat=len(qubits)):
        scores = np.ones(len(data[0]))
        for q, axis in zip(qubits, axes, strict=True):
            if axis:
                scores *= (data[0][:, q] == axis - 1) * 3 * (1 - 2 * data[1][:, q].astype(float))
        coefficients.append(float(scores.mean()))
    rho = get_compute_kernel().einsum("p,pij->ij", coefficients, basis) / (1 << len(qubits))
    rho = (rho + rho.conj().T) / 2
    eigenvalues, vectors = np.linalg.eigh(rho)
    eigenvalues = np.maximum(eigenvalues, 0)
    eig_sum = float(eigenvalues.sum())
    if eig_sum > 0.0 and np.isfinite(eig_sum):
        eigenvalues /= eig_sum
    else:
        eigenvalues = np.full_like(eigenvalues, 1.0 / len(eigenvalues))
    rho = get_compute_kernel().matmul(vectors * eigenvalues, vectors.conj().T)
    return (1 - regularization) * rho + regularization * np.eye(len(rho)) / len(rho)


def _entropy(rho):
    values = np.linalg.eigvalsh(rho)
    values = values[values > 0]
    return float(-np.sum(values * np.log(values)))


def _dual(rho):
    width = len(rho).bit_length() - 1
    basis, frame = _pauli_basis(width), _frame(width)
    coordinates = get_compute_kernel().einsum("pij,ji->p", basis, rho).real
    probability = get_compute_kernel().matmul(frame, coordinates)
    floor = 32 * np.finfo(float).eps * np.max(probability)
    if floor <= 0 or np.min(probability) < -floor:
        raise ValidationError("Dual-frame reference state has invalid POVM probabilities.")
    probability = np.maximum(probability, floor)
    weight = 1 / np.sqrt(probability[:, None])
    q, r = np.linalg.qr(weight * frame, mode="reduced")
    dual = np.linalg.solve(r, (weight * q).T).T
    # Identity has an exact constant estimator, and retains this simpler column.
    dual[:, 0] = 1
    residual = float(np.max(np.abs(get_compute_kernel().matmul(frame.T, dual) - np.eye(4**width))))
    if not np.isfinite(dual).all() or residual > 1e-9:
        raise ValidationError("Local dual frame failed its reconstruction check.")
    return dual, residual


def _collect(circuit, shots, stream, backend, options, max_settings, max_work):
    from .batch import execute_batch

    width = circuit.num_qubits
    if shots * width > max_work:
        raise ResourceError("Shadow basis/outcome storage exceeds max_work.")
    basis_stream, sample_stream = stream.spawn(2)
    rng = np.random.default_rng(basis_stream)
    bases = rng.integers(0, 3, size=(shots, width), dtype=np.int8)
    settings, labels = np.unique(bases, axis=0, return_inverse=True)
    if len(settings) > max_settings:
        raise ResourceError("Shadow acquisition exceeds max_settings.")
    outcomes = np.zeros_like(bases)
    sizes = np.bincount(labels)
    rows_by_setting = np.split(np.argsort(labels, kind="stable"), np.cumsum(sizes)[:-1])
    groups = {}
    for setting, rows in zip(settings, rows_by_setting, strict=True):
        groups.setdefault(len(rows), []).append((setting, rows))
    offset = circuit.num_clbits
    marginal = tuple(range(offset, offset + width))
    batch_size = max(1, int(memory_budget(options.max_memory_mb) * 2**20) // (768 * width))
    for shots_per_setting, items in groups.items():
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            results = execute_batch(
                [
                    _rotate(circuit, "".join("XYZ"[axis] for axis in setting))
                    for setting, _ in batch
                ],
                backend=backend,
                shots=shots_per_setting,
                seed=int(sample_stream.spawn(1)[0].generate_state(1)[0]),
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
                classical_bits=marginal,
            )
            for (_, rows), result in zip(batch, results, strict=True):
                if sum(result.counts.values()) != len(rows):
                    raise BackendError("Shadow counts do not match the requested allocation.")
                cursor = 0
                for bits, count in result.counts.items():
                    outcomes[rows[cursor : cursor + count]] = np.asarray(tuple(bits), dtype=np.int8)
                    cursor += count
    return bases, outcomes


@dataclass(frozen=True)
class ShadowEstimate:
    values: np.ndarray
    covariance: np.ndarray
    blocks: tuple[tuple[int, ...], ...]
    shots: int
    pilot_shots: int
    frame_residual: float
    basis_settings: int
    _production: tuple = field(repr=False)
    _duals: tuple = field(repr=False)
    _max_work: int = field(repr=False)
    _max_memory_mb: float = field(repr=False)

    @property
    def standard_errors(self):
        return np.sqrt(np.maximum(0, np.diag(self.covariance)))

    def reestimate(self, observables):
        """Estimate additional Pauli observables from the retained production data."""
        return _readouts(
            self._production,
            observables,
            self.blocks,
            self._duals,
            self.shots,
            self.pilot_shots,
            self.frame_residual,
            self._max_work,
            self._max_memory_mb,
        )


def _readouts(
    production, observables, blocks, duals, shots, pilot_shots, residual, max_work, max_memory_mb
):
    observables = _measurement_observables(observables)
    plan = measurement_plan(observables)
    width, count = production[0].shape[1], len(production[0])
    if plan.num_qubits != width:
        raise ValidationError("Shadow observable width must match its samples.")
    terms = sum(len(_pauli_terms(o)) for o in observables)
    if terms * count * width > max_work:
        raise ResourceError("Shadow postprocessing exceeds max_work.")
    if (3 * count * len(observables) + 4 * len(observables) ** 2) * 8 > memory_budget(
        max_memory_mb
    ) * 2**20:
        raise ResourceError("Shadow postprocessing exceeds max_memory_mb.")
    indices = []
    for block in blocks:
        outcome = np.zeros(count, dtype=int)
        for q in block:
            outcome = outcome * 6 + 2 * production[0][:, q] + production[1][:, q]
        indices.append(outcome)
    scores = np.zeros((count, len(observables)))
    for column, observable in enumerate(observables):
        for term in _pauli_terms(observable):
            word = _dense_word(term)
            value = np.full(count, term.coefficient)
            for block, dual, outcome in zip(blocks, duals, indices, strict=True):
                target = 0
                for q in block:
                    target = target * 4 + "IXYZ".index(word[q])
                if target == 0:
                    continue
                value *= dual[outcome, target]
            scores[:, column] += value
    mean = scores.mean(axis=0)
    centered = scores - mean
    covariance = get_compute_kernel().matmul(centered.T, centered) / (count * (count - 1))
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValidationError("Shadow readouts exceed finite precision.")
    settings = len(np.unique(production[0], axis=0))
    return ShadowEstimate(
        mean,
        covariance,
        blocks,
        shots,
        pilot_shots,
        residual,
        settings,
        production,
        tuple(duals),
        max_work,
        max_memory_mb,
    )


def shadow_estimate(
    circuit,
    observables,
    bindings=None,
    *,
    shots=1024,
    pilot_shots=128,
    block_size=2,
    regularization=0.05,
    backend="numpy",
    seed=None,
    max_settings=1024,
    max_work=5_000_000,
    max_qubits=None,
    max_memory_mb=256,
    max_branches=None,
):
    """Use independent pilot-fitted block duals for unbiased Pauli readouts.

    shots includes pilot and production. block_size is one or two. With zero
    pilot shots, use canonical one-site shadows. The reported covariance is
    sample-based, conditional on the pilot, and excludes hardware bias.
    Different observables share the SAME production measurement records.
    """
    if not isinstance(circuit, Circuit):
        raise ValidationError("Shadow acquisition requires a Circuit.")
    shots, pilot_shots = integer(shots, "shots", 2), integer(pilot_shots, "pilot_shots")
    block_size = integer(block_size, "block_size", 1)
    integer(max_settings, "max_settings", 1)
    integer(max_work, "max_work", 1)
    regularization = real(regularization)
    if block_size > 2 or not 0 < regularization <= 1:
        raise ValidationError("Use block_size 1 or 2 and regularization in (0, 1].")
    if shots - pilot_shots < 2 or pilot_shots == 1:
        raise ValidationError("Require zero or >=2 pilot shots and >=2 production shots.")
    observables = _measurement_observables(observables)
    plan = measurement_plan(observables)
    if plan.num_qubits != circuit.num_qubits:
        raise ValidationError("Shadow observable width must match the circuit.")
    circuit = circuit.bind(bindings) if bindings is not None else circuit
    if circuit.parameters:
        raise ValidationError("Bind all parameters before shadow acquisition.")
    width = circuit.num_qubits
    terms = sum(len(_pauli_terms(o)) for o in observables)
    if terms * (shots - pilot_shots) * width > max_work:
        raise ResourceError("Shadow postprocessing exceeds max_work.")
    if shots * (width + len(observables)) + pilot_shots * width**2 * 16 > max_work:
        raise ResourceError("Shadow tomography/readout descriptions exceed max_work.")
    workspace = (
        16 * shots * width
        + 24 * (shots - pilot_shots) * len(observables)
        + 32 * len(observables) ** 2
        + 512 * width**2
        + 8192
    )
    if workspace > memory_budget(max_memory_mb) * 2**20:
        raise ResourceError("Shadow records/readouts exceed max_memory_mb.")
    options = ExecutionOptions(max_qubits, max_memory_mb, seed, max_branches)
    max_branches = options.max_branches
    if max_qubits is not None and width > max_qubits:
        raise ResourceError("Shadow acquisition exceeds max_qubits.")
    streams = np.random.SeedSequence(seed).spawn(2)
    singles, pairs, blocks = {}, {}, []
    if pilot_shots:
        pilot = _collect(circuit, pilot_shots, streams[0], backend, options, max_settings, max_work)
        singles = {q: _density(pilot, (q,), regularization) for q in range(width)}
        if block_size == 2:
            candidates = []
            for a in range(width):
                for b in range(a + 1, width):
                    rho = _density(pilot, (a, b), regularization)
                    tensor = rho.reshape(2, 2, 2, 2)
                    mutual = (
                        _entropy(np.trace(tensor, axis1=1, axis2=3))
                        + _entropy(np.trace(tensor, axis1=0, axis2=2))
                        - _entropy(rho)
                    )
                    pairs[a, b] = rho
                    candidates.append((-mutual, a, b))
            used = set()
            for _, a, b in sorted(candidates):
                if a not in used and b not in used:
                    blocks.append((a, b))
                    used.update((a, b))
    used = {q for block in blocks for q in block}
    blocks.extend((q,) for q in range(width) if q not in used)
    blocks = tuple(sorted(blocks))
    duals, residual = [], 0.0
    for block in blocks:
        rho = pairs[block] if len(block) == 2 else singles.get(block[0], np.eye(2) / 2)
        dual, error = _dual(rho)
        duals.append(dual)
        residual = max(residual, error)
    production = _collect(
        circuit, shots - pilot_shots, streams[1], backend, options, max_settings, max_work
    )
    for array in production:
        array.flags.writeable = False
    return _readouts(
        production,
        observables,
        blocks,
        duals,
        shots,
        pilot_shots,
        residual,
        max_work,
        max_memory_mb,
    )


def _scale_pauli_statistic(value: float, coefficient: float, weight: int) -> float:
    """Apply the coefficient and 3**weight without an overflowing intermediate."""
    if value == 0.0 or coefficient == 0.0:
        return 0.0
    mantissa, exponent = math.frexp(value)
    c_mantissa, c_exponent = math.frexp(coefficient)
    mantissa *= c_mantissa
    exponent += c_exponent
    # Apply bounded factors and retain an unbounded integer binary exponent.
    # This also avoids premature underflow when a small coefficient is supplied.
    remaining = weight
    while remaining:
        step = min(remaining, 512)
        scale, shift = math.frexp(3.0**step)
        mantissa, extra = math.frexp(mantissa * scale)
        exponent += shift + extra
        remaining -= step
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError as exc:
        raise NumericalError("Shadow estimate or standard error exceeds finite precision.") from exc


def shadow_pauli_expectation_fast(
    bases: np.ndarray,
    outcomes: np.ndarray,
    observables,
    *,
    num_groups: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate M Pauli observables from S randomized Pauli shadow snapshots on arbitrary N qubits.

    Uses the GIL-free OpenMP C99 ``shadow_pauli_expectation_batch`` kernel when compiled,
    computing exact Huang-Kueng-Preskill Median-of-Means (``num_groups > 1``) or unbiased
    mean (``num_groups == 1``) expectations and empirical standard errors in ``O(S * M * w)``.

    Parameters
    ----------
    bases:
        ``int8`` array of shape ``(S, N)`` with entries ``0=X, 1=Y, 2=Z``.
    outcomes:
        ``int8`` array of shape ``(S, N)`` with measurement bits ``0`` (+1) or ``1`` (-1).
    observables:
        Sequence of Pauli strings (e.g. ``"IXYZ"``), ``PauliString``, or ``dict[int, str]``.
    num_groups:
        Number of Median-of-Means groups ``K >= 1``.
    """
    try:
        raw_bases = np.asarray(bases)
        raw_outcomes = np.asarray(outcomes)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "bases and outcomes must be 2D integer arrays of matching shape (S, N)."
        ) from exc
    if raw_bases.dtype == np.bool_ or not np.issubdtype(raw_bases.dtype, np.integer):
        raise ValidationError("bases must be an integer array with entries in {0, 1, 2}.")
    if raw_outcomes.dtype == np.bool_ or not np.issubdtype(raw_outcomes.dtype, np.integer):
        raise ValidationError("outcomes must be an integer array with entries in {0, 1}.")
    if raw_bases.ndim != 2 or raw_outcomes.shape != raw_bases.shape:
        raise ValidationError("bases and outcomes must be 2D arrays of matching shape (S, N).")
    S, N = raw_bases.shape
    if S < 1 or N < 1:
        raise ValidationError("bases and outcomes must have shape (S, N) with S >= 1 and N >= 1.")
    if not np.all((raw_bases >= 0) & (raw_bases <= 2)):
        raise ValidationError("bases entries must be in {0 (X), 1 (Y), 2 (Z)}.")
    if not np.all((raw_outcomes == 0) | (raw_outcomes == 1)):
        raise ValidationError("outcomes entries must be in {0, 1}.")
    b_arr = np.ascontiguousarray(raw_bases, dtype=np.int8)
    o_arr = np.ascontiguousarray(raw_outcomes, dtype=np.int8)
    K = integer(num_groups, "num_groups", 1)

    if isinstance(observables, (str, bytes, bytearray, Mapping, Set)):
        raise ValidationError(
            "observables must be an ordered sequence of Pauli observables, not a bare string, "
            "bytes, mapping, or set."
        )

    axis_map = {"X": 0, "Y": 1, "Z": 2}
    p_off = [0]
    p_q: list[int] = []
    p_ax: list[int] = []
    coeffs: list[float] = []
    for obs in observables:
        coeff = 1.0
        if isinstance(obs, dict):
            items = []
            for q, ch in obs.items():
                if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                    raise ValidationError(f"Invalid qubit index {q!r} in observable dict.")
                ch_u = str(ch).upper()
                if ch_u != "I":
                    items.append((int(q), ch_u))
        elif hasattr(obs, "paulis"):
            if len(obs.paulis) != N:
                raise ValidationError(
                    f"Observable width {len(obs.paulis)} does not match shadow qubit count {N}."
                )
            coeff = float(getattr(obs, "coefficient", 1.0))
            items = [(q, ch) for q, ch in enumerate(obs.paulis) if ch != "I"]
        elif isinstance(obs, str):
            if len(obs) != N:
                raise ValidationError(
                    f"Observable width {len(obs)} does not match shadow qubit count {N}."
                )
            items = [(q, ch) for q, ch in enumerate(obs.upper()) if ch != "I"]
        else:
            raise ValidationError(f"Unsupported observable type {type(obs).__name__}.")
        if not math.isfinite(coeff):
            raise ValidationError("Pauli coefficients must be finite.")
        for q, ch in items:
            if q < 0 or q >= N or ch not in axis_map:
                raise ValidationError(f"Invalid Pauli entry ({q}, {ch!r}) for {N} qubits.")
            p_q.append(q)
            p_ax.append(axis_map[ch])
        p_off.append(len(p_q))
        coeffs.append(coeff)

    M = len(coeffs)
    if M == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    native_indices = max(N - 1, len(p_q)) <= np.iinfo(np.int32).max
    index_dtype = np.int32 if native_indices else np.intp
    off_arr = np.array(p_off, dtype=index_dtype)
    q_arr = np.array(p_q, dtype=index_dtype)
    ax_arr = np.array(p_ax, dtype=np.int8)
    c_arr = np.array(coeffs, dtype=np.float64)
    out_val = np.empty(M, dtype=np.float64)
    out_err = np.empty(M, dtype=np.float64)

    try:
        from . import _cpu_kernels as _ck

        c_fn = getattr(_ck, "shadow_pauli_expectation_batch", None)
    except ImportError:
        c_fn = None

    K_eff = min(int(K), S)
    if c_fn is not None and native_indices:
        try:
            c_fn(b_arr, o_arr, off_arr, q_arr, ax_arr, K_eff, out_val, out_err, True)
        except TypeError:
            # Editable installations can contain an older optional extension.
            c_fn = None
    else:
        c_fn = None

    # Vectorized NumPy fallback
    for m in range(M):
        st, en = int(off_arr[m]), int(off_arr[m + 1])
        w = en - st
        if c_fn is None:
            if w == 0:
                out_val[m], out_err[m] = 1.0, 0.0
            else:
                qs = q_arr[st:en]
                axs = ax_arr[st:en]
                matched = np.all(b_arr[:, qs] == axs[None, :], axis=1)
                parity = np.sum(o_arr[:, qs] & 1, axis=1) & 1
                raw = np.where(matched, np.where(parity == 0, 1.0, -1.0), 0.0)
                if K_eff == 1:
                    out_val[m] = float(np.mean(raw))
                else:
                    splits = [
                        float(np.mean(raw[(g * S) // K_eff : ((g + 1) * S) // K_eff]))
                        for g in range(K_eff)
                    ]
                    out_val[m] = float(np.median(splits))
                out_err[m] = float(np.std(raw, ddof=1) / np.sqrt(S)) if S > 1 else 0.0
        out_val[m] = _scale_pauli_statistic(float(out_val[m]), float(c_arr[m]), w)
        out_err[m] = _scale_pauli_statistic(float(out_err[m]), abs(float(c_arr[m])), w)
    return out_val, out_err
