"""Precision and batching boundaries shared by native implicit solvers."""

from functools import wraps

import torch


def without_autocast(function):
    @wraps(function)
    def call(*args, **kwargs):
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            return function(*args, **kwargs)

    return call


def batch_solve(function, info, in_dims, core_dims, *args):
    prefix_rank = max(
        value.ndim - (dimension is not None) - core
        for value, dimension, core in zip(args, in_dims, core_dims, strict=True)
        if core is not None
    )
    values = []
    for value, dimension, core in zip(args, in_dims, core_dims, strict=True):
        if core is not None:
            value = value.unsqueeze(0) if dimension is None else value.movedim(dimension, 0)
            for _ in range(prefix_rank - (value.ndim - 1 - core)):
                value = value.unsqueeze(1)
            value = value.expand(info.batch_size, *value.shape[1:])
        values.append(value)
    return function.apply(*values), 0
