"""Isometric memory channels for shared-state sequence transformations."""

from __future__ import annotations

import math

import numpy as np

from ..errors import NumericalError, ValidationError
from ._native_dense import adjoint
from ._state_transfer import split_register


def _rows(w):
    x, _, d, _ = w.shape
    return w.swapaxes(1, 2).reshape(x, d, -1)


def _blocks(rows):
    x, d, _ = rows.shape
    return np.ascontiguousarray(rows.reshape(x, d, -1, d).swapaxes(1, 2))


def polar_channel(w):
    """Encode row isometries in a unit vector and return the analytic pullback.

    For each input, W = H Q with Q Q* = I. The tangential derivative of Q
    solves a Sylvester equation in the eigenbasis of H. Its denominators
    are sums of singular values, so repeated positive values are regular.
    """
    rows = _rows(w)
    u, values, vh = np.linalg.svd(rows, full_matrices=False)
    if np.any(values[:, -1] <= np.finfo(float).eps * rows.shape[-1] * values[:, 0]):
        raise NumericalError("The channel parameterization lost row rank.")
    q = u @ vh
    normalization = math.sqrt(rows.shape[0] * rows.shape[1])
    uh = adjoint(u)

    def pullback(gradient):
        g = _rows(gradient)
        inner = g @ adjoint(q)
        normal = (uh @ (g - inner @ q)) / values[..., None]
        skew = uh @ (inner - adjoint(inner)) @ u
        skew /= values[..., None] + values[:, None, :]
        return _blocks(u @ (normal + skew @ vh)) / normalization

    return _blocks(q) / normalization, pullback


def check_channel(w):
    """Validate each instrument independently of the global weight norm."""
    rows = _rows(w)
    n, d, _ = rows.shape
    gram = (n * d) * (rows @ adjoint(rows))
    if not np.allclose(gram, np.eye(d), atol=1e-10, rtol=0):
        raise ValidationError("Transfer weights do not define a trace-preserving channel.")


def _binary_sites(block, width):
    """Split one isometry locally so identical symbols share factorization work."""
    if width == 0:
        return []
    sites = []
    factor = split_register(block, width, sites)
    sites[-1] = (factor @ sites[-1].reshape(factor.shape[1], -1)).reshape(block.shape[0], 2, -1)
    return sites[::-1]


def _memory_sites(d):
    # Purify the final memory explicitly so the output remains an open MPS.
    return _binary_sites(np.eye(d, dtype=np.complex128)[:, :, None], (d - 1).bit_length())


def basis_output(w, codes, width):
    """Apply the controlled isometries without postselecting any outcome."""
    n, _, d, _ = w.shape
    factor = math.sqrt(n * d)
    cache = {}
    sites = []
    for code in codes:
        if code not in cache:
            cache[code] = _binary_sites(w[code].swapaxes(0, 1) * factor, width)
        sites.extend(site.copy() for site in cache[code])
    sites[0] = sites[0][:1].copy()
    sites.extend(_memory_sites(d))
    return sites


def coherent_output(w, inputs, in_width, out_width):
    """Keep each quantum control next to its emitted register in a purification."""
    n, symbols, d, _ = w.shape
    scale = math.sqrt(n * d)
    sites = _memory_sites(d)[::-1]
    carry = np.eye(d, dtype=np.complex128)
    log_norm = 0.0
    for start in range(len(inputs) - in_width, -1, -in_width):
        block = np.asarray(inputs[start], dtype=np.complex128)
        for item in inputs[start + 1 : start + in_width]:
            block = (block @ item.reshape(item.shape[0], -1)).reshape(
                block.shape[0], -1, item.shape[2]
            )
        left, _, right = block.shape
        # Each |x> is retained, so superpositions of controls stay coherent.
        cell = np.zeros((left, d, 1 << out_width, 1 << in_width, right, d), dtype=np.complex128)
        np.einsum("axb,xyij->aiyxbj", block[:, :n], w, out=cell[:, :, :symbols, :n])
        flat = cell.reshape(left * d, -1, right * d)
        if start == 0:
            flat = flat[:1]
        carry = split_register((flat @ carry) * scale, in_width + out_width, sites)
        norm = float(np.linalg.norm(carry))
        if not math.isfinite(norm) or norm <= 0:
            raise ValidationError("Input state has no support on the trained alphabet.")
        log_norm += math.log(norm)
        carry /= norm
    if abs(log_norm) > 1e-8:
        raise ValidationError("Input state has support outside the trained alphabet.")
    sites[-1] *= carry.item()
    return sites[::-1]
