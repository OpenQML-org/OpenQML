"""Precision and batching boundaries shared by native implicit solvers."""

from functools import wraps

import torch


def without_autocast(function):
    @wraps(function)
    def call(*args, **kwargs):
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            return function(*args, **kwargs)

    return call


def batch_solve(function, info, in_dims, *args):
    # The solver already owns arbitrary leading batch axes. Move the mapped
    # axis outside its asset/trajectory dimensions and reuse one native solve.
    values = []
    for value, dimension in zip(args, in_dims, strict=True):
        if dimension is not None:
            value = value.movedim(dimension, 0)
        elif isinstance(value, torch.Tensor):
            value = value.expand((info.batch_size,) + value.shape)
        values.append(value)
    return function.apply(*values), 0
