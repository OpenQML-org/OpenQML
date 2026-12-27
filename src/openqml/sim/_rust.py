"""Private C-ABI bindings to the optional OpenQML Rust CPU library."""

from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_double,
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

from ..errors import NumericalError, ResourceError, ValidationError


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
            if version() != 4:
                continue
        except (OSError, AttributeError):
            continue
        return library
    return None


def _entrypoint(name, argtypes, restype=c_int32):
    function = getattr(_library(), name, None)
    if function is not None:
        function.argtypes = argtypes
        function.restype = restype
    return function


@lru_cache(maxsize=1)
def lindblad_kernel():
    return _entrypoint(
        "openqml_lindblad_estimate", [c_void_p, POINTER(_LindbladInput), POINTER(_LindbladOutput)]
    )


@lru_cache(maxsize=1)
def rewind_kernel():
    return _entrypoint("openqml_pauli_rewind", [POINTER(_RewindInput), c_void_p])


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
    )


def _set_bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class _NativeOrbit:
    def __init__(self, prepared, wires, blocks, drop, word_pointer):
        self.rows = prepared.rows
        self.growth = prepared.growth
        self._handle = prepared.orbit
        self._wires = wires
        self._blocks = blocks
        self._word_pointer = word_pointer
        finalize(self, drop, self._handle)

    def moments(self, expectation):
        words = self._word_pointer(self._handle)
        width = 2 * self._blocks
        view = np.ctypeslib.as_array(words, shape=(self.rows * width,)).reshape(self.rows, width)

        def from_blocks():
            for row in view:
                x = z = 0
                for block in range(self._blocks):
                    base = 64 * block
                    for q in _set_bits(int(row[2 * block])):
                        x |= 1 << self._wires[base + q]
                    for q in _set_bits(int(row[2 * block + 1])):
                        z |= 1 << self._wires[base + q]
                yield expectation(x, z)

        return np.fromiter(from_blocks(), dtype=np.float64, count=self.rows)


def prepare_lindblad(terms, rates, initial, limit):
    compile_orbit, drop, word_pointer = _orbit_api()
    active = initial[0] | initial[1]
    for x, z, _ in terms:
        active |= x | z
    wires = tuple(_set_bits(active))
    blocks = (len(wires) + 63) // 64
    masks = {
        wire: (2 * (index // 64), np.uint64(1 << (index % 64))) for index, wire in enumerate(wires)
    }
    packed = np.zeros((len(terms) + 1, 2 * blocks), dtype=np.uint64)
    coefficients = np.empty(len(terms), dtype=np.float64)
    for row, (x, z, weight) in enumerate(chain(terms, ((*initial, 0.0),))):
        if row < len(terms):
            coefficients[row] = weight
        for mask, axis in ((x, 0), (z, 1)):
            for wire in _set_bits(mask):
                block, bit = masks[wire]
                packed[row, block + axis] |= bit
    decay = np.fromiter(
        (rates.get((wire, axis), 0.0) for wire in wires for axis in "IXZY"),
        dtype=np.float64,
        count=4 * len(wires),
    )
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
        return _NativeOrbit(outcome, wires, blocks, drop, word_pointer)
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
