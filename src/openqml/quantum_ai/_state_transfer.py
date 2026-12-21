"""Exact transfer contractions for a shared complex input/output state."""

from __future__ import annotations

import math

import numpy as np

from ..errors import NumericalError
from ..sim._mps import _mps_qr


def _positive(value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        raise NumericalError("Zero or non-finite support in the quantum transfer chain.")
    return value


def sequence_loss(
    state: np.ndarray, inputs: list[int], targets: list[int], grad: np.ndarray | None = None
) -> float:
    """Return -log P(targets | inputs) and optionally accumulate its real gradient.

    For a fixed input, the output amplitude is e0.T @ A1 ... An @ e0.
    The two density environments sum squared amplitudes over all valid
    strings. After the first padding symbol only padding may follow.
    Separate rescaling of numerator and denominator keeps long chains stable.
    """
    bond = state.shape[-1]
    edge = np.zeros(bond, dtype=np.complex128)
    edge[0] = 1
    active = np.outer(edge, edge)
    ended = np.zeros_like(active)
    prefix = edge
    tape = []
    loss = 0.0
    for x, y in zip(inputs, targets, strict=True):
        if grad is not None:
            tape.append((active, ended, prefix))
        cell = state[x]
        adj = cell.conj().transpose(0, 2, 1)
        ended = adj[0] @ (active + ended) @ cell[0]
        active = (adj[1:] @ active @ cell[1:]).sum(axis=0)
        mass = _positive(float(np.trace(active + ended).real))
        active /= mass
        ended /= mass
        prefix = prefix @ cell[y]
        scale = float(np.linalg.norm(prefix))
        if grad is None and scale == 0:
            return math.inf
        prefix /= _positive(scale)
        loss += math.log(mass) - 2 * math.log(scale)
    mass = _positive(float((active[0, 0] + ended[0, 0]).real))
    amplitude = float(abs(prefix[0]))
    if grad is None and amplitude == 0:
        return math.inf
    loss += math.log(mass) - 2 * math.log(_positive(amplitude))
    if grad is None:
        return max(0.0, loss)

    # The derivative of log Z at each site uses local left/right environments.
    # Their positive rescaling factors cancel in each quotient.
    right = right_end = np.outer(edge, edge)
    suffix = edge
    for pos in reversed(range(len(inputs))):
        x, y = inputs[pos], targets[pos]
        cell = state[x]
        active, ended, prefix = tape[pos]
        tmp = cell[1:] @ right
        last = cell[0] @ right_end
        g = np.empty_like(cell)
        g[0] = (active + ended) @ last
        g[1:] = active @ tmp
        z = _positive(float(np.vdot(cell, g).real))
        g /= z
        overlap = prefix @ cell[y] @ suffix
        _positive(float(abs(overlap)))
        g[y] -= (np.outer(prefix, suffix) / overlap).conj()
        grad[x] += 2.0 * g
        adj = cell.conj().transpose(0, 2, 1)
        right_end = last @ adj[0]
        right = (tmp @ adj[1:]).sum(axis=0) + right_end
        scale = _positive(float(np.trace(right).real))
        right /= scale
        right_end /= scale
        suffix = cell[y] @ suffix
        suffix /= _positive(float(np.linalg.norm(suffix)))
    return max(0.0, loss)


def frame_block(cell: np.ndarray, first: bool, last: bool) -> np.ndarray:
    """Project onto the subspace of strings with a unique padding suffix.

    cell has axes (left, symbol, right) and already incorporates input
    contraction and open boundary vectors. The extra bond flag is deterministic.
    """
    left, symbols, right = cell.shape
    if last:
        if first:
            return cell
        end = np.zeros_like(cell)
        end[:, 0] = cell[:, 0]
        return np.concatenate((cell, end), axis=0)
    block = np.zeros((left if first else 2 * left, symbols, 2 * right), dtype=cell.dtype)
    block[:left, 1:, :right] = cell[:, 1:]
    block[:left, 0, right:] = cell[:, 0]
    if not first:
        block[left:, 0, right:] = cell[:, 0]
    return block


def split_register(block: np.ndarray, width: int, output: list[np.ndarray]) -> np.ndarray:
    """Emit right-isometric binary sites in reverse order and return the left factor."""
    left, size, right = block.shape
    if size != 1 << width:
        block = np.pad(block, ((0, 0), (0, (1 << width) - size), (0, 0)))
    work = block.reshape(left, -1, right)
    for _ in range(width):
        matrix = work.reshape(-1, 2 * right)
        if matrix.shape[0] >= matrix.shape[1]:
            # Rows span at most 2 * right dimensions. No QR is needed.
            factor = matrix
            site = np.eye(2 * right, dtype=matrix.dtype)
        else:
            q, r = _mps_qr(matrix.T)
            site, factor = q.T, r.T
        output.append(np.ascontiguousarray(site).reshape(-1, 2, right))
        right = site.shape[0]
        work = factor.reshape(left, -1, right)
    return work.reshape(left, right)
