"""Private C-ABI bindings to the optional OpenQML Rust CPU library."""

from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_double,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from functools import lru_cache
from importlib.machinery import EXTENSION_SUFFIXES
from math import isfinite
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
    ]


class _LindbladOutput(Structure):
    _fields_ = [
        ("mean", c_double),
        ("standard_error", c_double),
        ("jumps", c_uint64),
    ]


@lru_cache(maxsize=1)
def lindblad_kernel():
    for suffix in EXTENSION_SUFFIXES:
        path = Path(__file__).with_name(f"_rust_kernels{suffix}")
        if not path.is_file():
            continue
        try:
            library = CDLL(str(path))
            version = library.openqml_rust_abi_version
            version.argtypes = []
            version.restype = c_uint32
            if version() != 1:
                continue
            kernel = library.openqml_lindblad_estimate
        except (OSError, AttributeError):
            continue
        kernel.argtypes = [POINTER(_LindbladInput), POINTER(_LindbladOutput)]
        kernel.restype = c_int32
        return kernel
    return None


def lindblad_estimate(kernel, labels, row, terminal, *, duration, log_bound, count, limit, seed):
    positions = {word: i for i, word in enumerate(labels)}
    offsets, targets, signs, cumulative, potential, moments = [0], [], [], [], [], []
    for x, z in labels:
        jumps, rates, growth = row(x, z)
        if len(rates) and not isfinite(rates[-1]):
            raise ResourceError("Jump intensity exceeds finite precision.")
        for px, pz, sign in jumps:
            targets.append(positions[(px, pz)])
            signs.append(sign)
        cumulative.extend(rates)
        offsets.append(len(targets))
        potential.append(growth)
        moments.append(terminal(x, z))
    arrays = (
        np.asarray(offsets, dtype=np.uintp),
        np.asarray(targets, dtype=np.uintp),
        np.asarray(signs, dtype=np.int8),
        np.asarray(cumulative, dtype=np.float64),
        np.asarray(potential, dtype=np.float64),
        np.asarray(moments, dtype=np.float64),
    )
    job = _LindbladInput(
        len(labels),
        len(targets),
        *(array.ctypes.data for array in arrays),
        duration,
        log_bound,
        count,
        limit,
        seed,
    )
    result = _LindbladOutput()
    status = kernel(byref(job), byref(result))
    if status == 2:
        raise ResourceError("Lindblad trajectories exceed max_jumps.")
    if status == 3:
        raise NumericalError("Lindblad trajectories produced nonfinite estimates.")
    if status:
        raise ValidationError("Rust Lindblad kernel received an invalid trajectory plan.")
    return result.mean, result.standard_error, result.jumps
