"""Private C-ABI bindings to the optional OpenQML Rust CPU library."""

from ctypes import (
    CDLL,
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_double,
    c_int8,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
from itertools import chain
from pathlib import Path
from typing import NamedTuple
from weakref import finalize

import numpy as np

from ..errors import BackendError, NumericalError, ResourceError, ValidationError


class _ThermalInput(Structure):
    _fields_ = [
        ("words", c_void_p),
        ("cdf", c_void_p),
        ("factors", c_void_p),
        ("terms", c_size_t),
        ("width", c_size_t),
        ("entries", c_size_t),
        ("samples", c_uint64),
        ("seed", c_uint64),
        ("workers", c_size_t),
        ("stop", c_double),
    ]


class _ThermalOutput(Structure):
    _fields_ = [
        ("mean", c_double),
        ("standard_error", c_double),
        ("workers", c_size_t),
    ]


class _LindbladModel(Structure):
    _fields_ = [
        ("terms", c_void_p),
        ("coefficients", c_void_p),
        ("decay", c_void_p),
        ("initial", c_void_p),
        ("term_count", c_size_t),
        ("wires", c_size_t),
        ("row_limit", c_size_t),
    ]


class _BuiltOrbit(Structure):
    _fields_ = [("orbit", c_void_p), ("rows", c_size_t), ("growth", c_double)]


class _OrbitCsr(Structure):
    _fields_ = [
        ("offsets", POINTER(c_size_t)),
        ("targets", POINTER(c_size_t)),
        ("signs", POINTER(c_int8)),
        ("cumulative", POINTER(c_double)),
        ("potential", POINTER(c_double)),
        ("moments", POINTER(c_double)),
        ("edges", c_size_t),
    ]


class _LindbladJvpInput(Structure):
    _fields_ = [
        (name, c_void_p) for name in ("terms", "weights", "decay", "decay_direction", "seed")
    ]
    _fields_ += [
        (name, c_size_t)
        for name in ("term_count", "wires", "row_limit", "edge_limit", "work_limit")
    ]


class _LindbladJvpOutput(Structure):
    _fields_ = [("handle", c_void_p), ("labels", POINTER(c_uint64))]
    for _prefix in ("base", "tangent"):
        _fields_ += [
            (f"{_prefix}_offsets", POINTER(c_size_t)),
            (f"{_prefix}_targets", POINTER(c_int32)),
            (f"{_prefix}_values", POINTER(c_double)),
        ]
    _fields_ += [
        (name, c_size_t) for name in ("rows", "base_rows", "base_edges", "tangent_edges", "work")
    ]


class _LindbladInput(Structure):
    _fields_ = [
        ("moments", c_void_p),
        ("moment_count", c_size_t),
        ("time", c_double),
        ("log_bound", c_double),
        ("samples", c_uint64),
        ("max_jumps", c_uint64),
        ("seed", c_uint64),
        ("workers", c_size_t),
    ]


class _LindbladOutput(Structure):
    _fields_ = [
        ("mean", c_double),
        ("standard_error", c_double),
        ("jumps", c_uint64),
        ("workers", c_size_t),
    ]


class _RewindInput(Structure):
    _fields_ = [
        ("words", c_void_p),
        ("offsets", c_void_p),
        ("term_ids", c_void_p),
        ("coefficients", c_void_p),
        ("gates", c_void_p),
        ("angles", c_void_p),
        ("cotangents", c_void_p),
        ("word_count", c_size_t),
        ("term_count", c_size_t),
        ("observables", c_size_t),
        ("rows", c_size_t),
        ("blocks", c_size_t),
        ("gate_count", c_size_t),
        ("capacity", c_size_t),
        ("total_slots", c_size_t),
        ("scratch_slots", c_size_t),
        ("workers", c_size_t),
        ("work", c_uint64),
        ("reverse", c_uint8),
    ]


class _PropagationInput(Structure):
    _fields_ = [
        ("words", c_void_p),
        ("coefficients", c_void_p),
        ("observables", c_void_p),
        ("gates", c_void_p),
        ("angles", c_void_p),
        ("steps", c_void_p),
        ("term_count", c_size_t),
        ("observable_count", c_size_t),
        ("gate_count", c_size_t),
        ("step_count", c_size_t),
        ("blocks", c_size_t),
        ("max_terms", c_size_t),
        ("max_weight", c_size_t),
        ("capacity", c_size_t),
        ("scratch_slots", c_size_t),
        ("tau", c_double),
        ("noise", c_double),
        ("overlap", c_uint8),
    ]


_PROPAGATION_ESTIMATE = np.dtype(
    [(name, np.float64) for name in ("expectation", "hs", "op", "deficit")]
    + [(name, np.uintp) for name in ("peak", "terms", "dropped")],
    align=True,
)


class _SampleInput(Structure):
    _fields_ = [
        ("order", c_void_p),
        ("parents", c_void_p),
        ("parent_offsets", c_void_p),
        ("probabilities", c_void_p),
        ("probability_offsets", c_void_p),
        ("width", c_size_t),
        ("parent_count", c_size_t),
        ("probability_count", c_size_t),
        ("shots", c_size_t),
        ("workers", c_size_t),
        ("seed", c_uint64),
    ]


class _KrylovInput(Structure):
    _fields_ = [
        ("diagonal_masks", c_void_p),
        ("diagonal_values", c_void_p),
        ("flips", c_void_p),
        ("phase_masks", c_void_p),
        ("phase_values", c_void_p),
        ("group_offsets", c_void_p),
        ("seeds", c_void_p),
        ("blocks", c_size_t),
        ("diagonal_count", c_size_t),
        ("groups", c_size_t),
        ("terms", c_size_t),
        ("seed_count", c_size_t),
        ("limit", c_size_t),
        ("time", c_double),
    ]


class _MPSSamplingInput(Structure):
    _fields_ = [(name, c_void_p) for name in ("bonds", "tensors", "draws")]
    _fields_ += [(name, c_size_t) for name in ("sites", "amplitudes", "shots", "workers")]


class _KrylovOutput(Structure):
    _fields_ = [
        (name, c_void_p) for name in ("basis", "diagonal", "offsets", "targets", "couplings")
    ]
    _fields_.append(("count", c_size_t))


class _TannerInput(Structure):
    _fields_ = [
        ("offsets", c_void_p),
        ("variables", c_void_p),
        ("syndromes", c_void_p),
        ("prior", c_void_p),
        ("checks", c_size_t),
        ("edges", c_size_t),
        ("bits", c_size_t),
        ("shots", c_size_t),
        ("iterations", c_size_t),
        ("workers", c_size_t),
        ("scale", c_double),
        ("sum_product", c_uint8),
    ]


class _TannerRelay(Structure):
    _fields_ = [
        ("strengths", c_void_p),
        ("iterations", c_void_p),
        ("legs", c_size_t),
        ("solutions", c_size_t),
    ]


class _TannerLsdInput(Structure):
    _fields_ = [(name, c_void_p) for name in ("offsets", "variables", "residual", "order")] + [
        (name, c_size_t) for name in ("checks", "edges", "bits", "budget")
    ]


class _TannerLsdBatchInput(Structure):
    _fields_ = [
        (name, c_void_p) for name in ("offsets", "variables", "residuals", "orders", "costs")
    ] + [
        (name, c_size_t)
        for name in (
            "checks",
            "edges",
            "bits",
            "shots",
            "budget",
            "workers",
            "refine_order",
            "max_trials",
        )
    ]


class _TannerOutput(Structure):
    _fields_ = [(field, c_void_p) for field in ("hard", "posterior", "iterations", "converged")]


class _FusionStats(Structure):
    _fields_ = [(field, c_size_t) for field in ("fused", "conjugations", "work")]


_MergeRotation = CFUNCTYPE(c_int32, c_size_t, c_size_t, c_int32)


class _AffineReduction(Structure):
    _fields_ = [(field, c_void_p) for field in ("x", "z", "signs", "masks", "offsets")]
    _fields_ += [("rows", c_size_t), ("words", c_size_t)]


class _AffineDraw(Structure):
    _fields_ = [(field, c_void_p) for field in ("masks", "offsets", "random")]
    _fields_ += [(field, c_size_t) for field in ("width", "rank", "shots", "workers")]


REWIND_GATE_DTYPE = np.dtype(
    [
        ("wires", np.uintp, 2),
        ("table", np.int8, 16),
        ("arity", np.uint8),
        ("axis", np.uint8),
    ],
    align=True,
)


class RewindProgram(NamedTuple):
    words: np.ndarray
    offsets: np.ndarray
    term_ids: np.ndarray
    coefficients: np.ndarray
    gates: np.ndarray


@lru_cache(maxsize=1)
def _library():
    for suffix in EXTENSION_SUFFIXES:
        path = Path(__file__).with_name(f"_rust_kernels{suffix}")
        if not path.is_file():
            continue
        try:
            library = CDLL(str(path))
            version = library.openqml_rust_abi_version
            version.argtypes = []
            version.restype = c_uint32
            if version() != 10:
                continue
        except (OSError, AttributeError):
            continue
        return library
    return None


def _check_native_panic(result, function, _arguments):
    if (function.restype is c_int32 and result == -(1 << 31)) or (
        function.restype is c_size_t and result == np.iinfo(np.uintp).max - 1
    ):
        raise BackendError("Rust kernel panicked; native output was discarded.")
    return result


def _entrypoint(name, argtypes, restype=c_int32):
    function = getattr(_library(), name, None)
    if function is not None:
        function.argtypes = argtypes
        function.restype = restype
        if restype in (c_int32, c_size_t):
            function.errcheck = _check_native_panic
    return function


@lru_cache(maxsize=1)
def thermal_partition_kernel():
    return _entrypoint(
        "openqml_thermal_partition", [POINTER(_ThermalInput), POINTER(_ThermalOutput)]
    )


def thermal_partition(words, cdf, factors, width, entries, samples, seed, workers, stop):
    kernel = thermal_partition_kernel()
    if kernel is None:
        raise BackendError("Rust thermal partition estimator is unavailable.")
    words = _native_array(words, np.uint64)
    cdf = _native_array(cdf, np.float64)
    factors = _native_array(factors, np.float64)
    blocks = (width + 63) // 64
    if cdf.ndim != 1 or factors.shape != cdf.shape or words.shape != (cdf.size, 2 * blocks):
        raise ValidationError("Invalid packed thermal Pauli Hamiltonian.")
    request = _ThermalInput(
        words.ctypes.data,
        cdf.ctypes.data,
        factors.ctypes.data,
        cdf.size,
        width,
        entries,
        samples,
        seed,
        workers,
        stop,
    )
    result = _ThermalOutput()
    status = kernel(byref(request), byref(result))
    if status == 1:
        raise ValidationError("Rust received an invalid thermal Hamiltonian.")
    if status == 2:
        raise ResourceError("Rust thermal walk workspace exceeds available memory.")
    if status == 3:
        raise NumericalError("Rust thermal walk statistics exceed finite precision.")
    if status:
        raise BackendError("Rust thermal walk workers could not complete.")
    return result.mean, result.standard_error, result.workers


@lru_cache(maxsize=1)
def iqp_phase_kernel():
    return _entrypoint("openqml_iqp_phases", [c_void_p, c_void_p, c_size_t], c_size_t)


def iqp_phases(angles):
    kernel = iqp_phase_kernel()
    if kernel is None:
        return None, 0
    angles = _native_array(angles, np.float64)
    if angles.ndim != 1:
        raise ValidationError("IQP phases require a one-dimensional angle array.")
    output = np.empty(angles.size, dtype=np.complex128)
    workers = kernel(angles.ctypes.data, output.ctypes.data, angles.size)
    return (output if workers else None), workers


@lru_cache(maxsize=1)
def tanner_kernel():
    return _entrypoint("openqml_qldpc_bp", [POINTER(_TannerInput), POINTER(_TannerOutput)])


@lru_cache(maxsize=1)
def tanner_relay_kernel():
    return _entrypoint(
        "openqml_qldpc_relay",
        [POINTER(_TannerInput), POINTER(_TannerOutput), POINTER(_TannerRelay)],
    )


@lru_cache(maxsize=1)
def tanner_lsd_kernel():
    return _entrypoint("openqml_qldpc_lsd", [POINTER(_TannerLsdInput), c_void_p])


@lru_cache(maxsize=1)
def tanner_lsd_refine_kernel():
    return _entrypoint(
        "openqml_qldpc_lsd_refine",
        [POINTER(_TannerLsdInput), c_void_p, c_size_t, c_size_t, c_void_p],
    )


def tanner_lsd(
    kernel,
    offsets,
    variables,
    residual,
    order,
    budget,
    *,
    costs=None,
    refine_order=0,
    max_trials=None,
):
    offsets = _native_array(offsets, np.intp)
    variables = _native_array(variables, np.intp)
    residual = _native_array(residual, np.uint8)
    order = _native_array(order, np.intp)
    if offsets.shape != (residual.size + 1,) or any(
        a.ndim != 1 for a in (residual, order, variables)
    ):
        raise ValidationError("Invalid packed Tanner graph dimensions for LSD.")
    correction = np.zeros(order.size, dtype=np.uint8)
    data = _TannerLsdInput(
        offsets.ctypes.data,
        variables.ctypes.data,
        residual.ctypes.data,
        order.ctypes.data,
        residual.size,
        variables.size,
        order.size,
        min(budget, np.iinfo(np.uintp).max),
    )
    if refine_order:
        costs = _native_array(costs, np.float64)
        if costs.shape != order.shape:
            raise ValidationError("Invalid LSD refinement cost dimensions.")
        status = kernel(
            byref(data),
            costs.ctypes.data,
            refine_order,
            0 if max_trials is None else max_trials,
            correction.ctypes.data,
        )
    else:
        status = kernel(byref(data), correction.ctypes.data)
    if status == 3:
        raise ResourceError("Rust LSD refinement trial budget exhausted.")
    if status == 1:
        raise ValidationError("Invalid packed Tanner graph or reliability order for LSD.")
    if status:
        raise ResourceError("Rust LSD workspace exceeds available memory.")
    return correction


@lru_cache(maxsize=1)
def tanner_lsd_batch_kernel():
    return _entrypoint("openqml_qldpc_lsd_batch", [POINTER(_TannerLsdBatchInput), c_void_p])


def tanner_lsd_batch(
    offsets,
    variables,
    residuals,
    orders,
    budget,
    *,
    workers=0,
    costs=None,
    refine_order=0,
    max_trials=None,
):
    kernel = tanner_lsd_batch_kernel()
    if kernel is None:
        raise BackendError("Rust batch LSD is unavailable.")
    offsets = _native_array(offsets, np.intp)
    variables = _native_array(variables, np.intp)
    residuals = _native_array(residuals, np.uint8)
    orders = _native_array(orders, np.intp)
    if (
        residuals.ndim != 2
        or orders.ndim != 2
        or variables.ndim != 1
        or offsets.shape != (residuals.shape[1] + 1,)
        or residuals.shape[0] != orders.shape[0]
        or not residuals.shape[1]
        or not orders.shape[1]
    ):
        raise ValidationError("Invalid packed batch Tanner graph dimensions for LSD.")
    shots, bits = orders.shape
    for value in (budget, workers, refine_order, 0 if max_trials is None else max_trials):
        if not isinstance(value, (int, np.integer)) or value < 0 or value > np.iinfo(np.uintp).max:
            raise ValidationError("Invalid batch LSD resource or order parameter.")
    if refine_order:
        costs = _native_array(costs, np.float64)
        if costs.shape != (bits,):
            raise ValidationError("Invalid batch LSD refinement cost dimensions.")
    else:
        costs = None
    if shots == 0:
        return np.empty((0, bits), dtype=np.uint8)
    base = 512 * (residuals.shape[1] + bits + 1) + 128 * variables.size
    if base + shots * bits > budget:
        raise ResourceError("Rust batch LSD workspace exceeds available memory.")
    correction = np.zeros((shots, bits), dtype=np.uint8)
    data = _TannerLsdBatchInput(
        offsets.ctypes.data,
        variables.ctypes.data,
        residuals.ctypes.data,
        orders.ctypes.data,
        None if costs is None else costs.ctypes.data,
        residuals.shape[1],
        variables.size,
        bits,
        shots,
        budget - correction.nbytes,
        workers,
        min(refine_order, bits),
        0 if max_trials is None else max_trials,
    )
    status = kernel(byref(data), correction.ctypes.data)
    if status == 1:
        raise ValidationError("Invalid packed batch Tanner graph or reliability order for LSD.")
    if status == 3:
        raise ResourceError("Rust LSD refinement trial budget exhausted.")
    if status:
        raise ResourceError("Rust batch LSD workspace exceeds available memory.")
    return correction


def tanner_decode(
    kernel,
    offsets,
    variables,
    syndromes,
    prior,
    *,
    iterations,
    workers,
    scale,
    sum_product,
    relay_memory=None,
    relay_iterations=None,
    relay_solutions=1,
):
    offsets = _native_array(offsets, np.intp)
    variables = _native_array(variables, np.intp)
    syndromes = _native_array(syndromes, np.uint8)
    prior = _native_array(prior, np.float64)
    shots, checks = syndromes.shape
    if offsets.shape != (checks + 1,) or variables.ndim != 1 or prior.ndim != 1:
        raise ValidationError("Invalid packed Tanner graph dimensions.")
    from ..compute.kernel import resolve_memory_budget_bytes

    budget = resolve_memory_budget_bytes()
    output_bytes = shots * (9 * prior.size + np.dtype(np.intp).itemsize + 1)
    relay = None
    if relay_memory is not None:
        relay_memory = _native_array(relay_memory, np.float64)
        relay_iterations = _native_array(relay_iterations, np.intp)
        if (
            relay_memory.ndim != 2
            or relay_memory.shape[1] != prior.size
            or relay_iterations.shape != (relay_memory.shape[0],)
        ):
            raise ValidationError("Invalid packed relay schedule.")
        relay = _TannerRelay(
            relay_memory.ctypes.data,
            relay_iterations.ctypes.data,
            relay_memory.shape[0],
            relay_solutions,
        )
        budget -= relay_memory.nbytes + relay_iterations.nbytes
    if output_bytes > budget:
        raise ResourceError("Rust BP decoder outputs exceed available memory.")
    # The native graph shares CSR storage, but each worker owns incoming and
    # outgoing messages and (for sum-product) its local check scratch.
    degrees = np.diff(offsets)
    max_degree = int(degrees.max(initial=0))
    worker_bytes = 16 * (variables.size + (max_degree if sum_product else 0))
    if relay is not None:
        worker_bytes += 9 * prior.size
    available = budget - output_bytes
    if worker_bytes > available:
        raise ResourceError("Rust BP decoder messages exceed available memory.")
    admitted_workers = min(shots, available // max(1, worker_bytes))
    if workers:
        admitted_workers = min(workers, admitted_workers)
    # Passing zero would restore the unrestricted native CPU default.
    workers = max(1, admitted_workers)
    hard = np.zeros((shots, prior.size), dtype=np.uint8)
    posterior = np.zeros((shots, prior.size))
    counts = np.zeros(shots, dtype=np.intp)
    converged = np.zeros(shots, dtype=np.uint8)
    inputs = _TannerInput(
        offsets.ctypes.data,
        variables.ctypes.data,
        syndromes.ctypes.data,
        prior.ctypes.data,
        checks,
        variables.size,
        prior.size,
        shots,
        iterations,
        workers,
        scale,
        sum_product,
    )
    outputs = _TannerOutput(
        hard.ctypes.data, posterior.ctypes.data, counts.ctypes.data, converged.ctypes.data
    )
    status = (
        kernel(byref(inputs), byref(outputs))
        if relay is None
        else kernel(byref(inputs), byref(outputs), byref(relay))
    )
    if status == 1:
        raise ValidationError("The Rust BP decoder received an invalid Tanner graph or syndrome.")
    if status == 3:
        raise NumericalError("Nonfinite marginal in the Rust BP decoder.")
    if status:
        raise ResourceError("Could not allocate or start the Rust BP decoder workers.")
    return hard, converged.view(np.bool_), counts, posterior


@lru_cache(maxsize=1)
def fusion_kernel():
    return _entrypoint(
        "openqml_fuse_pauli",
        [c_void_p, c_size_t, c_size_t, c_size_t, c_void_p, _MergeRotation, POINTER(_FusionStats)],
    )


def fuse_rotations(kernel, gates, width, max_work, merge):
    gates = _native_array(gates, REWIND_GATE_DTYPE)
    if gates.ndim != 1:
        raise ValidationError("Invalid Pauli fusion gate buffer.")
    keep = np.zeros(gates.size, dtype=np.uint8)
    stats = _FusionStats()
    error = None

    @_MergeRotation
    def merge_angles(previous, incoming, sign):
        nonlocal error
        try:
            return int(merge(previous, incoming, sign))
        except BaseException as exc:
            error = exc
            return -1

    status = kernel(
        gates.ctypes.data,
        gates.size,
        width,
        min(max_work, int(np.iinfo(np.uintp).max)),
        keep.ctypes.data,
        merge_angles,
        byref(stats),
    )
    if error is not None:
        raise error
    if status == 2:
        raise ResourceError("Pauli fusion exceeds max_work.")
    if status:
        raise ValidationError("Rust Pauli fusion received an invalid circuit program.")
    return keep, stats.fused, stats.conjugations, stats.work


@lru_cache(maxsize=1)
def affine_reduction_kernel():
    return _entrypoint("openqml_stabilizer_affine", [POINTER(_AffineReduction)], c_size_t)


def affine_reduce(kernel, x, z, signs):
    x = np.require(x, dtype=np.uint64, requirements=("C", "A", "W"))
    z = np.require(z, dtype=np.uint64, requirements=("C", "A", "W"))
    signs = _native_array(signs, np.uint8)
    if x.ndim != 2 or z.shape != x.shape or signs.shape != (x.shape[0],):
        raise ValidationError("Invalid packed stabilizer rows.")
    if np.may_share_memory(x, z):
        z = z.copy()
    if np.may_share_memory(signs, x) or np.may_share_memory(signs, z):
        signs = signs.copy()
    rows, words = x.shape
    masks = np.zeros((rows, (rows + 63) // 64), dtype=np.uint64)
    offsets = np.zeros(rows, dtype=np.uint8)
    inputs = _AffineReduction(
        x.ctypes.data,
        z.ctypes.data,
        signs.ctypes.data,
        masks.ctypes.data,
        offsets.ctypes.data,
        rows,
        words,
    )
    rank = kernel(byref(inputs))
    if rank > rows:
        raise ValidationError("Rust affine reduction received invalid stabilizer rows.")
    return np.ascontiguousarray(masks[:, : max(1, (rank + 63) // 64)]), offsets, rank


@lru_cache(maxsize=1)
def affine_draw_kernel():
    return _entrypoint("openqml_stabilizer_draw", [POINTER(_AffineDraw), c_void_p])


def affine_draw(kernel, masks, offsets, random, rank, count):
    masks = _native_array(masks, np.uint64)
    offsets = _native_array(offsets, np.uint8)
    random = _native_array(random, np.uint64)
    width = offsets.size
    if (
        offsets.ndim != 1
        or masks.shape != (width, (rank + 63) // 64)
        or random.shape != (rank, (count + 63) // 64)
    ):
        raise ValidationError("Invalid packed stabilizer sampling tables.")
    output = np.zeros((count, width), dtype=np.uint8)
    inputs = _AffineDraw(
        masks.ctypes.data, offsets.ctypes.data, random.ctypes.data, width, rank, count, 0
    )
    status = kernel(byref(inputs), output.ctypes.data)
    if status == 1:
        raise ValidationError("Rust affine sampling received invalid measurement data.")
    if status:
        raise ResourceError("Could not start the Rust stabilizer sampling workers.")
    return output


@lru_cache(maxsize=1)
def lindblad_kernel():
    return _entrypoint(
        "openqml_lindblad_estimate", [c_void_p, POINTER(_LindbladInput), POINTER(_LindbladOutput)]
    )


@lru_cache(maxsize=1)
def rewind_kernel():
    return _entrypoint("openqml_pauli_rewind", [POINTER(_RewindInput), c_void_p])


@lru_cache(maxsize=1)
def propagation_kernel():
    return _entrypoint("openqml_propagate_pauli", [POINTER(_PropagationInput), c_void_p])


def _propagation_input(
    words, coefficients, offsets, program, angles, *, tau, weight, limit, slots, noise, overlap
):
    gates, steps = program.gates, program.steps
    arrays = (
        _native_array(words, np.uint64),
        _native_array(coefficients, np.float64),
        _native_array(offsets, np.uintp),
        _native_array(gates, REWIND_GATE_DTYPE),
        _native_array(angles, np.float64),
        _native_array(steps, np.uintp),
    )
    words, coefficients, offsets, gates, angles, steps = arrays
    blocks = program.blocks
    if (
        words.shape != (coefficients.size, 2 * blocks)
        or coefficients.ndim != 1
        or offsets.ndim != 1
        or offsets.size < 2
        or steps.ndim != 1
        or steps.size == 0
        or gates.ndim != 1
        or angles.shape != gates.shape
    ):
        raise ValidationError("Invalid packed Pauli propagation buffers.")
    maximum = int(np.iinfo(np.uintp).max)
    limit = min(maximum, limit)
    slots = min(maximum, slots)
    capacity = max(
        1, coefficients.size if offsets.size == 2 else int(np.diff(offsets).max()), 3 * limit
    )
    inputs = _PropagationInput(
        *(arr.ctypes.data for arr in arrays),
        coefficients.size,
        offsets.size - 1,
        gates.size,
        steps.size - 1,
        blocks,
        limit,
        maximum if weight is None else min(weight, maximum),
        min(capacity, maximum),
        slots,
        tau,
        noise,
        overlap,
    )
    return inputs, arrays


def _propagation_status(status):
    if status == 1:
        raise ValidationError("Rust Pauli propagation received an invalid program.")
    if status == 3:
        raise NumericalError("Pauli coefficients or error bounds exceed finite precision.")
    if status == 2:
        raise ResourceError("Rust Pauli support exceeds its memory budget.")
    if status:
        raise ResourceError("Could not run the Rust Pauli workers.")


def propagate_pauli(
    words,
    coefficients,
    offsets,
    program,
    angles,
    *,
    tau,
    weight,
    limit,
    slots,
    noise=0.0,
    overlap=False,
):
    inputs, buffers = _propagation_input(
        words,
        coefficients,
        offsets,
        program,
        angles,
        tau=tau,
        weight=weight,
        limit=limit,
        slots=slots,
        noise=noise,
        overlap=overlap,
    )
    result = np.zeros(inputs.observable_count, dtype=_PROPAGATION_ESTIMATE)
    _propagation_status(propagation_kernel()(byref(inputs), result.ctypes.data))
    # Keep the backing arrays alive until the native call returns.
    del buffers
    return result


@lru_cache(maxsize=1)
def shaded_kernel():
    return _entrypoint(
        "openqml_shaded_lightcone",
        [POINTER(_PropagationInput), c_void_p, c_void_p, c_size_t, c_size_t, c_double, c_void_p],
    )


def shaded_bounds(
    words, coefficients, program, channels, masks, limit, slots, work, observable_bound
):
    inputs, buffers = _propagation_input(
        words,
        coefficients,
        [0, len(coefficients)],
        program,
        program.angles({}),
        tau=0.0,
        weight=None,
        limit=limit,
        slots=slots,
        noise=0.0,
        overlap=False,
    )
    order = _native_array(channels, np.uintp)
    masks = _native_array(masks, np.uint64)
    if order.ndim != 1 or masks.shape != (order.size, 2 * program.blocks):
        raise ValidationError("Invalid packed shaded lightcone channels.")
    result = np.zeros(order.size)
    _propagation_status(
        shaded_kernel()(
            byref(inputs),
            order.ctypes.data,
            masks.ctypes.data,
            order.size,
            min(work, int(np.iinfo(np.uintp).max)),
            observable_bound,
            result.ctypes.data,
        )
    )
    del buffers
    return result


@lru_cache(maxsize=1)
def sample_kernel():
    return _entrypoint("openqml_sample_pauli", [POINTER(_SampleInput), c_void_p])


def sample_pauli(tables, shots, seed, workers):
    arrays = tuple(
        _native_array(values, dtype)
        for values, dtype in zip(
            tables, (np.uintp, np.uintp, np.uintp, np.float64, np.uintp), strict=True
        )
    )
    order, parents, parent_offsets, probabilities, probability_offsets = arrays
    if any(array.ndim != 1 for array in arrays) or (
        parent_offsets.size != order.size + 1 or probability_offsets.size != order.size + 1
    ):
        raise ValidationError("Invalid packed Pauli sampling tables.")
    output = np.zeros((shots, order.size), dtype=np.uint8)
    inputs = _SampleInput(
        *(array.ctypes.data for array in arrays),
        order.size,
        parents.size,
        probabilities.size,
        shots,
        workers,
        seed,
    )
    _propagation_status(sample_kernel()(byref(inputs), output.ctypes.data))
    return output


@lru_cache(maxsize=1)
def mps_sampling_kernel():
    return _entrypoint("openqml_sample_mps", [POINTER(_MPSSamplingInput), c_void_p])


def sample_mps(bonds, tensors, draws, workers):
    bonds = _native_array(bonds, np.uintp)
    tensors = _native_array(tensors, np.complex128)
    draws = _native_array(draws, np.float64)
    if draws.ndim != 2 or bonds.shape != (draws.shape[1] + 1,) or tensors.ndim != 1:
        raise ValidationError("Invalid packed MPS measurement dimensions.")
    output = np.zeros(draws.shape, dtype=np.uint8)
    shots, width = draws.shape
    request = _MPSSamplingInput(
        bonds.ctypes.data,
        tensors.ctypes.data,
        draws.ctypes.data,
        width,
        tensors.size,
        shots,
        workers,
    )
    status = mps_sampling_kernel()(byref(request), output.ctypes.data)
    if status == -1:
        raise ValidationError("Rust received an invalid MPS measurement layout.")
    if status == -3:
        raise NumericalError("Invalid conditional MPS measurement probability.")
    if status <= 0:
        raise ResourceError("Could not run the Rust MPS measurement workers.")
    return output, status


@lru_cache(maxsize=1)
def krylov_kernel():
    return _entrypoint("openqml_bitstring_krylov", [POINTER(_KrylovInput), POINTER(_KrylovOutput)])


def krylov_project(model, limit, time):
    arrays = tuple(
        _native_array(values, dtype)
        for values, dtype in zip(
            model,
            (np.uint64, np.float64, np.uint64, np.uint64, np.float64, np.uintp, np.uint64),
            strict=True,
        )
    )
    diagonal_masks, diagonal_values, flips, phase_masks, phase_values, group_offsets, seeds = arrays
    if seeds.ndim != 2 or flips.ndim != 2 or phase_values.ndim != 2:
        raise ValidationError("Invalid packed bitstring Krylov model.")
    seed_count, blocks = seeds.shape
    degree, terms = len(flips), len(phase_values)
    if (
        diagonal_masks.shape != (diagonal_values.size, blocks)
        or diagonal_values.ndim != 1
        or flips.shape != (degree, blocks)
        or phase_masks.shape != (terms, blocks)
        or phase_values.shape != (terms, 2)
        or group_offsets.shape != (degree + 1,)
    ):
        raise ValidationError("Invalid packed bitstring Krylov model.")
    outputs = (
        np.zeros((limit, blocks), dtype=np.uint64),
        np.zeros(limit),
        np.zeros(limit + 1, dtype=np.uintp),
        np.zeros(limit * degree, dtype=np.intp),
        np.zeros((limit * degree, 2)),
    )
    request = _KrylovInput(
        *(array.ctypes.data for array in arrays),
        blocks,
        diagonal_values.size,
        degree,
        terms,
        seed_count,
        limit,
        time,
    )
    response = _KrylovOutput(*(array.ctypes.data for array in outputs), 0)
    status = krylov_kernel()(byref(request), byref(response))
    if status == 2:
        raise ResourceError("Could not allocate the Rust bitstring Krylov workspace.")
    if status == 3:
        raise NumericalError("Bitstring Krylov matrix elements or scores exceed finite precision.")
    if status:
        raise ValidationError("Rust bitstring Krylov received an invalid model.")
    basis, diagonal, offsets, targets, couplings = outputs
    count = response.count
    if not 0 < count <= limit:
        raise NumericalError("Rust bitstring Krylov returned an invalid basis size.")
    edges = int(offsets[count])
    if edges > len(targets):
        raise NumericalError("Rust bitstring Krylov returned an invalid edge count.")
    return basis[:count], diagonal[:count], offsets[: count + 1], targets[:edges], couplings[:edges]


@lru_cache(maxsize=1)
def _group_kernel():
    return _entrypoint(
        "openqml_group_measurements", [c_void_p, c_size_t, c_size_t, c_void_p, c_void_p], c_size_t
    )


def group_measurements(words, width):
    kernel = _group_kernel()
    if kernel is None:
        return None
    raw = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
    if raw.size != len(words) * width:
        raise ValidationError("Rust measurement grouping requires a common Pauli width.")
    assignment = np.zeros(len(words), dtype=np.uintp)
    bases = np.zeros((len(words), width), dtype=np.uint8)
    groups = kernel(raw.ctypes.data, len(words), width, assignment.ctypes.data, bases.ctypes.data)
    if not groups:
        raise ValidationError("Rust measurement grouping received invalid Pauli words.")
    return tuple(row.tobytes().decode("ascii") for row in bases[:groups]), assignment


def _native_array(values, dtype):
    # ctypes only transfers an address. Fix strides, endianness and alignment
    # on the owning NumPy array before there is a native borrow.
    if isinstance(values, np.ndarray) and values.dtype == dtype:
        flags = values.flags
        if flags.c_contiguous and flags.aligned:
            return values
    return np.require(values, dtype=dtype, requirements=("C", "A"))


@lru_cache(maxsize=1)
def _orbit_api():
    return (
        _entrypoint("openqml_lindblad_compile", [POINTER(_LindbladModel), POINTER(_BuiltOrbit)]),
        _entrypoint("openqml_lindblad_orbit_drop", [c_void_p], None),
        _entrypoint("openqml_lindblad_orbit_words", [c_void_p], POINTER(c_uint64)),
        _entrypoint("openqml_lindblad_orbit_csr", [c_void_p, POINTER(_OrbitCsr)]),
    )


def _set_bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _physical_pauli_words(words, wires):
    for row in words:
        x = z = 0
        for block in range(len(row) // 2):
            base = 64 * block
            for q in _set_bits(int(row[2 * block])):
                x |= 1 << wires[base + q]
            for q in _set_bits(int(row[2 * block + 1])):
                z |= 1 << wires[base + q]
        yield x, z


def _pack_lindblad_words(keys):
    active = 0
    for x, z in keys:
        active |= x | z
    wires = tuple(_set_bits(active))
    blocks = (len(wires) + 63) // 64
    positions = {
        wire: (2 * (index // 64), np.uint64(1 << (index % 64))) for index, wire in enumerate(wires)
    }
    packed = np.zeros((len(keys), 2 * blocks), dtype=np.uint64)
    for row, (x, z) in zip(packed, keys, strict=True):
        for mask, axis in ((x, 0), (z, 1)):
            for wire in _set_bits(mask):
                block, bit = positions[wire]
                row[block + axis] |= bit
    return packed, wires


def _lindblad_local_decay(wires, rates):
    return np.fromiter(
        (rates.get((wire, axis), 0.0) for wire in wires for axis in "IXZY"),
        dtype=np.float64,
        count=4 * len(wires),
    )


@lru_cache(maxsize=1)
def lindblad_jvp_api():
    return (
        _entrypoint(
            "openqml_lindblad_jvp_compile",
            [POINTER(_LindbladJvpInput), POINTER(_LindbladJvpOutput)],
        ),
        _entrypoint("openqml_lindblad_jvp_drop", [c_void_p], None),
    )


def lindblad_jvp_graph(api, terms, tangent_terms, rates, tangent_rates, initial, limits):
    compile_graph, drop = api
    weights = {}
    for column, generator in enumerate((terms, tangent_terms)):
        for x, z, coefficient in generator:
            weights.setdefault((x, z), [0.0, 0.0])[column] = coefficient
    packed, wires = _pack_lindblad_words((*weights, initial))
    values = np.asarray(tuple(weights.values()), dtype=np.float64).reshape(-1, 2)
    base_decay = _lindblad_local_decay(wires, rates)
    tangent_decay = _lindblad_local_decay(wires, tangent_rates)
    limit = int(np.iinfo(np.uintp).max)
    inputs = _LindbladJvpInput(
        packed.ctypes.data,
        values.ctypes.data,
        base_decay.ctypes.data,
        tangent_decay.ctypes.data,
        packed[-1].ctypes.data,
        len(weights),
        len(wires),
        *(min(bound, limit) for bound in limits),
    )
    output = _LindbladJvpOutput()
    status = compile_graph(byref(inputs), byref(output))
    if status == 2:
        raise ResourceError("Pauli Lindblad sensitivity exceeds its orbit, memory or work budget.")
    if status == 3:
        raise NumericalError("Pauli Lindblad sensitivity coefficients exceed finite precision.")
    if status or output.handle is None:
        raise ValidationError("Rust received an invalid Pauli Lindblad sensitivity model.")
    try:
        stride = packed.shape[1]
        blocks = np.ctypeslib.as_array(output.labels, shape=(output.rows * stride,)).reshape(
            output.rows, stride
        )
        labels = tuple(_physical_pauli_words(blocks, wires))
        matrices = []
        for prefix in ("base", "tangent"):
            rows = output.rows if prefix == "base" else output.base_rows
            edges = getattr(output, f"{prefix}_edges")
            offsets = np.ctypeslib.as_array(
                getattr(output, f"{prefix}_offsets"), shape=(rows + 1,)
            ).copy()
            targets = np.ctypeslib.as_array(
                getattr(output, f"{prefix}_targets"), shape=(edges,)
            ).copy()
            data = np.ctypeslib.as_array(getattr(output, f"{prefix}_values"), shape=(edges,)).copy()
            matrices.append((data, targets, offsets))
        return labels, *matrices, output.work
    finally:
        drop(output.handle)


class _NativeOrbit:
    def __init__(self, prepared, wires, blocks, drop, word_pointer, csr_pointer):
        self.rows = prepared.rows
        self.growth = prepared.growth
        self._handle = prepared.orbit
        self._wires = wires
        self._blocks = blocks
        self._word_pointer = word_pointer
        self._csr_pointer = csr_pointer
        finalize(self, drop, self._handle)

    def labels(self):
        words = self._word_pointer(self._handle)
        width = 2 * self._blocks
        view = np.ctypeslib.as_array(words, shape=(self.rows * width,)).reshape(self.rows, width)

        yield from _physical_pauli_words(view, self._wires)

    def _csr_buffers(self):
        buffers = _OrbitCsr()
        if self._csr_pointer(self._handle, byref(buffers)):
            raise ValidationError("Rust received an invalid Lindblad orbit.")
        return buffers

    def csr(self):
        buffers = self._csr_buffers()
        # Copies own their storage independently of the cached native handle,
        # including when an asynchronous device upload outlives this call.
        return tuple(
            np.ctypeslib.as_array(getattr(buffers, field), shape=(size,)).copy()
            for field, size in (
                ("offsets", self.rows + 1),
                ("targets", buffers.edges),
                ("signs", buffers.edges),
                ("cumulative", buffers.edges),
                ("potential", self.rows),
            )
        )

    def moments(self, expectation=None):
        if expectation is None:
            buffers = self._csr_buffers()
            return np.ctypeslib.as_array(buffers.moments, shape=(self.rows,)).copy()
        moments = (expectation(x, z) for x, z in self.labels())
        return np.fromiter(moments, dtype=np.float64, count=self.rows)


def prepare_lindblad(terms, rates, initial, limit):
    compile_orbit, drop, word_pointer, csr_pointer = _orbit_api()
    packed, wires = _pack_lindblad_words(tuple(chain(((x, z) for x, z, _ in terms), (initial,))))
    blocks = packed.shape[1] // 2
    coefficients = np.fromiter((v for _, _, v in terms), dtype=np.float64, count=len(terms))
    decay = _lindblad_local_decay(wires, rates)
    model = _LindbladModel(
        packed.ctypes.data,
        coefficients.ctypes.data,
        decay.ctypes.data,
        packed[-1].ctypes.data,
        len(terms),
        len(wires),
        limit,
    )
    outcome = _BuiltOrbit()
    status = compile_orbit(byref(model), byref(outcome))
    if status == 5:
        return None
    if status == 3:
        raise ResourceError("Lindblad orbit dynamics exceed finite precision.")
    if status or outcome.orbit is None:
        raise ValidationError("Rust received an invalid Lindblad model.")
    try:
        return _NativeOrbit(outcome, wires, blocks, drop, word_pointer, csr_pointer)
    except BaseException:
        drop(outcome.orbit)
        raise


def lindblad_estimate(kernel, orbit, moments, *, duration, log_bound, count, limit, seed, workers):
    if moments is not None:
        moments = _native_array(moments, np.float64)
        if moments.shape != (orbit.rows,):
            raise ValidationError("Initial expectations must match the reachable orbit.")
    job = _LindbladInput(
        moments.ctypes.data if moments is not None else None,
        orbit.rows if moments is not None else 0,
        duration,
        log_bound,
        count,
        limit,
        seed,
        workers,
    )
    result = _LindbladOutput()
    status = kernel(orbit._handle, byref(job), byref(result))
    if status == 2:
        raise ResourceError("Lindblad trajectories exceed max_jumps.")
    if status == 3:
        raise NumericalError("Lindblad trajectories produced nonfinite estimates.")
    if status == 4:
        raise ResourceError("The Rust trajectory workers could not be started.")
    if status:
        raise ValidationError("Rust Lindblad kernel received an invalid trajectory plan.")
    return result.mean, result.standard_error, result.jumps, result.workers


def rewind_sweep(program, angles, cotangents, capacity, slots, scratch_slots, work, workers):
    reverse = cotangents is not None
    words, offsets, term_ids, coefficients, gates = (
        _native_array(value, dtype)
        for value, dtype in zip(
            program,
            (np.uint64, np.uintp, np.uintp, np.float64, REWIND_GATE_DTYPE),
            strict=True,
        )
    )
    angles = _native_array(angles, np.float64)
    if (
        words.ndim != 2
        or words.shape[1] < 2
        or words.shape[1] % 2
        or offsets.ndim != 1
        or offsets.size < 2
        or term_ids.ndim != 1
        or coefficients.shape != term_ids.shape
        or gates.ndim != 1
        or angles.ndim != 2
        or angles.shape[1] != len(gates)
    ):
        raise ValidationError("Rust Pauli rewind buffers have inconsistent shapes.")
    observables = len(offsets) - 1
    if reverse:
        cotangents = _native_array(cotangents, np.float64)
        if cotangents.shape != (len(angles), observables):
            raise ValidationError("Rust Pauli rewind cotangents must match the binding batch.")
    output = np.zeros((len(angles), len(gates) + 1 if reverse else observables), dtype=np.float64)
    job = _RewindInput(
        words.ctypes.data,
        offsets.ctypes.data,
        term_ids.ctypes.data,
        coefficients.ctypes.data,
        gates.ctypes.data,
        angles.ctypes.data,
        cotangents.ctypes.data if reverse else None,
        len(words),
        len(term_ids),
        observables,
        len(angles),
        words.shape[1] // 2,
        len(gates),
        capacity,
        slots,
        scratch_slots,
        workers,
        work,
        reverse,
    )
    status = rewind_kernel()(byref(job), output.ctypes.data)
    if status == 2:
        raise ResourceError("Reversible Pauli support exceeds its term or memory budget.")
    if status == 4:
        raise ResourceError("Reversible Pauli evolution exceeds max_work.")
    if status == 3:
        raise NumericalError("Reversible Pauli evolution exceeds finite precision.")
    if status == 5:
        raise ResourceError("Rust Pauli rewind workers could not be started.")
    if status:
        raise ValidationError("Rust Pauli rewind kernel received an invalid plan.")
    return output
