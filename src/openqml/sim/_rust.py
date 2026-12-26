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
from pathlib import Path

import numpy as np

from ..errors import NumericalError, ResourceError, ValidationError


class _LindbladInput(Structure):
    _fields_ = [
        ("row_count", c_size_t),
        ("edge_count", c_size_t),
        ("offsets", c_void_p),
        ("targets", c_void_p),
        ("signs", c_void_p),
        ("cumulative", c_void_p),
        ("potential", c_void_p),
        ("moments", c_void_p),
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
        ("weights", c_void_p),
        ("gates", c_void_p),
        ("angles", c_void_p),
        ("word_count", c_size_t),
        ("blocks", c_size_t),
        ("gate_count", c_size_t),
        ("capacity", c_size_t),
        ("work", c_uint64),
        ("reverse", c_uint8),
    ]


class _RewindOutput(Structure):
    _fields_ = [("value", c_double), ("work", c_uint64)]


REWIND_GATE_DTYPE = np.dtype(
    [
        ("wires", np.uintp, 2),
        ("table", np.int8, 16),
        ("arity", np.uint8),
        ("axis", np.uint8),
    ],
    align=True,
)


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
            if version() != 2:
                continue
        except (OSError, AttributeError):
            continue
        return library
    return None


def _entrypoint(name, argtypes):
    function = getattr(_library(), name, None)
    if function is not None:
        function.argtypes = argtypes
        function.restype = c_int32
    return function


@lru_cache(maxsize=1)
def lindblad_kernel():
    return _entrypoint(
        "openqml_lindblad_estimate", [POINTER(_LindbladInput), POINTER(_LindbladOutput)]
    )


@lru_cache(maxsize=1)
def rewind_kernel():
    return _entrypoint(
        "openqml_pauli_rewind", [POINTER(_RewindInput), POINTER(_RewindOutput), c_void_p]
    )


def lindblad_estimate(kernel, orbit, moments, *, duration, log_bound, count, limit, seed, workers):
    arrays = (
        orbit.offsets,
        orbit.targets,
        orbit.signs,
        orbit.cumulative,
        orbit.potential,
        moments,
    )
    job = _LindbladInput(
        len(orbit.labels),
        orbit.targets.size,
        *(array.ctypes.data for array in arrays),
        duration,
        log_bound,
        count,
        limit,
        seed,
        workers,
    )
    result = _LindbladOutput()
    status = kernel(byref(job), byref(result))
    if status == 2:
        raise ResourceError("Lindblad trajectories exceed max_jumps.")
    if status == 3:
        raise NumericalError("Lindblad trajectories produced nonfinite estimates.")
    if status == 4:
        raise ResourceError("The Rust trajectory workers could not be started.")
    if status:
        raise ValidationError("Rust Lindblad kernel received an invalid trajectory plan.")
    return result.mean, result.standard_error, result.jumps, result.workers


def rewind_sweep(words, weights, gates, angles, capacity, work, *, reverse):
    job = _RewindInput(
        words.ctypes.data,
        weights.ctypes.data,
        gates.ctypes.data,
        angles.ctypes.data,
        len(weights),
        words.shape[1] // 2,
        len(gates),
        capacity,
        work,
        reverse,
    )
    result = _RewindOutput()
    derivative = np.empty(len(gates) if reverse else 0, dtype=np.float64)
    status = rewind_kernel()(byref(job), byref(result), derivative.ctypes.data)
    if status == 2:
        raise ResourceError("Reversible Pauli support exceeds its term or memory budget.")
    if status == 4:
        raise ResourceError("Reversible Pauli evolution exceeds max_work.")
    if status == 3:
        raise NumericalError("Reversible Pauli evolution exceeds finite precision.")
    if status:
        raise ValidationError("Rust Pauli rewind kernel received an invalid plan.")
    return result.value, result.work, derivative
