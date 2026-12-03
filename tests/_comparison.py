"""Boolean comparisons for NumPy and native Torch results."""

import numpy as np


def _compatible(actual, expected):
    return actual.shape == expected.shape or actual.ndim == 0 or expected.ndim == 0


def arrays_close(actual, desired, rtol=1e-7, atol=0):
    actual, desired = np.asanyarray(actual), np.asanyarray(desired)
    return _compatible(actual, desired) and bool(
        np.allclose(actual, desired, rtol=rtol, atol=atol, equal_nan=True)
    )


def arrays_equal(actual, desired):
    actual, desired = np.asanyarray(actual), np.asanyarray(desired)
    if not _compatible(actual, desired):
        return False
    actual, desired = np.broadcast_arrays(actual, desired)
    equal_nan = actual.dtype.kind in "fc" and desired.dtype.kind in "fc"
    return np.array_equal(actual, desired, equal_nan=equal_nan)


def tensors_close(actual, expected, *, rtol=None, atol=None):
    import torch

    if isinstance(actual, (tuple, list)) and isinstance(expected, (tuple, list)):
        return len(actual) == len(expected) and all(
            tensors_close(left, right, rtol=rtol, atol=atol)
            for left, right in zip(actual, expected, strict=True)
        )
    if (
        actual.shape != expected.shape
        or actual.device != expected.device
        or actual.dtype != expected.dtype
        or actual.layout != expected.layout
    ):
        return False
    if rtol is None and atol is None:
        rtol, atol = {
            torch.float16: (1e-3, 1e-5),
            torch.bfloat16: (1.6e-2, 1e-5),
            torch.float32: (1.3e-6, 1e-5),
            torch.float64: (1e-7, 1e-7),
            torch.complex32: (1e-3, 1e-5),
            torch.complex64: (1.3e-6, 1e-5),
            torch.complex128: (1e-7, 1e-7),
        }.get(actual.dtype, (0, 0))
    if rtol == 0 and atol == 0:
        return torch.equal(actual, expected)
    return bool(torch.isclose(actual, expected, rtol=rtol, atol=atol).all())
