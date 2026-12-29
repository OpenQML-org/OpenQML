"""Manifold training of local CPTP process networks."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping

import numpy as np

from ..errors import NumericalError, ValidationError, _as_tuple
from ..ir.core import integer
from ..ir.parameters import real
from ._channel_validation import _density
from ._native_dense import DenseQuantumKernels, adjoint, hermitian
from ._state_workspace import require_bytes
from .channel_program import (
    QuantumChannelFitReport,
    QuantumChannelProgram,
    QuantumChannelStep,
    _dim,
    _permute,
    _reorder,
    _transform,
)


def _groups(program, specification):
    """A mapping ties stages to equal isometries; an index sequence trains independently."""
    if specification is None:
        specification = range(len(program._nodes))
    if isinstance(specification, Mapping):
        pairs = specification.items()
    else:
        stages = _as_tuple(specification, "trainable steps")
        pairs = ((stage, i) for i, stage in enumerate(stages))
    groups, seen = {}, set()
    for stage, label in pairs:
        index = integer(stage, "trainable step")
        if index >= len(program._nodes) or index in seen:
            raise ValidationError("Select distinct existing trainable steps.")
        if not isinstance(label, (str, int)) or isinstance(label, bool):
            raise ValidationError("A shared weight label must be a string or integer.")
        seen.add(index)
        group = groups.setdefault(label, [])
        if group:
            a, b = program._nodes[group[0]].operators, program._nodes[index].operators
            if a.shape != b.shape or not np.allclose(a, b, atol=1e-10, rtol=0):
                raise ValidationError("Shared stages must start with the same Kraus isometry.")
        group.append(index)
    if not groups:
        raise ValidationError("Select at least one trainable channel step.")
    return tuple(tuple(indices) for indices in groups.values())


def _apply(k, node, rho, operators, *, reverse=False):
    if reverse:
        return _transform(
            k,
            rho,
            adjoint(operators),
            node.after,
            node.produced,
            node.selected,
            node.untouched,
            node.before,
        )
    return _transform(
        k,
        rho,
        operators,
        node.before,
        node.selected,
        node.produced,
        node.untouched,
        node.after,
    )


def _local_gradient(k, node, rho, effect, operators):
    """Real differential of Tr(effect E(rho)) in the complex Kraus entries."""
    din, dout, rest = _dim(node.selected), _dim(node.produced), _dim(node.untouched)
    batch = rho.shape[:-2]
    source = _reorder(rho, node.before, node.selected + node.untouched)
    source = source.reshape(batch + (din, rest * din * rest))
    target = _reorder(effect, node.after, node.produced + node.untouched)
    target = target.reshape((-1, dout, rest, dout, rest))
    effect_matrix = _permute(target, (1, 0, 2, 3, 4)).reshape(dout, -1)
    result = []
    for operator in operators:
        left = k.matmul(operator, source).reshape((-1, dout, rest, din, rest))
        # Sum the spectator and example axes; no globally embedded operator.
        source_matrix = _permute(left, (0, 4, 1, 2, 3)).reshape(-1, din)
        result.append(2 * k.matmul(effect_matrix, source_matrix))
    return k.xp.stack(result)


def _tangent(k, weight, gradient):
    """Orthogonal projection onto the complex column-Stiefel tangent space."""
    v, g = weight.reshape(-1, weight.shape[-1]), gradient.reshape(-1, gradient.shape[-1])
    return (g - k.matmul(v, hermitian(k.matmul(adjoint(v), g)))).reshape(weight.shape)


def _retract(k, weight, tangent, step):
    # The polar factor of a full-column-rank matrix is an exact isometry.
    trial = (weight - step * tangent).reshape(-1, weight.shape[-1])
    u, _, vh = k.xp.linalg.svd(trial, full_matrices=False)
    return k.matmul(u, vh).reshape(weight.shape)


class _Training:
    def __init__(self, program, records, specification, backend, batch_size):
        if not callable(records):
            raise ValidationError(
                "Provide a callable yielding the same paired states on each pass."
            )
        self.program, self.records = program, records
        self.k = DenseQuantumKernels(backend)
        self.groups = _groups(program, specification)
        self.index = {i: group for group, stages in enumerate(self.groups) for i in stages}
        available = program._budget
        if self.k.device is not None:
            free, _ = self.k.xp.cuda.mem_get_info(self.k.device)
            available = min(available, free)
        # Include original/candidate weights, gradients, SVD factors, host
        # state validation, fixed local operators, and forward/reverse buffers.
        fixed = 16 * program._operator_bytes
        per_sample = (
            160 * program._max_dim**2 + 64 * (program.input_dim**2 + program.output_dim**2) + 512
        )
        tape = 16 * sum(_dim(program._nodes[i].before) ** 2 for i in self.index)
        require_bytes(fixed + per_sample, available, "Quantum channel training")
        self.use_tape = fixed + per_sample + tape <= available
        capacity = (available - fixed) // (per_sample + (tape if self.use_tape else 0))
        self.batch_size = (
            capacity if batch_size is None else min(capacity, integer(batch_size, "batch_size", 1))
        )
        self.fixed = {
            i: self.k.array(node.operators.copy())
            for i, node in enumerate(program._nodes)
            if i not in self.index
        }
        self.weights = tuple(
            self.k.array(program._nodes[indices[0]].operators.copy()) for indices in self.groups
        )
        self.signature = None
        self.samples = 0

    def _batches(self):
        inputs, targets = [], []
        digest = hashlib.sha256()
        count = 0
        for record in self.records():
            try:
                source, target = record
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "Each training record must contain two quantum states."
                ) from exc
            a, b = (
                _density(source, self.program.input_dim),
                _density(target, self.program.output_dim),
            )
            digest.update(np.ascontiguousarray(a))
            digest.update(np.ascontiguousarray(b))
            inputs.append(a)
            targets.append(b)
            count += 1
            if len(inputs) == self.batch_size:
                yield self.k.array(np.stack(inputs)), self.k.array(np.stack(targets))
                inputs, targets = [], []
        if inputs:
            yield self.k.array(np.stack(inputs)), self.k.array(np.stack(targets))
        if not count:
            raise ValidationError("Provide a nonempty training dataset.")
        signature = digest.digest()
        if self.signature is not None and (signature != self.signature or count != self.samples):
            raise ValidationError("Training records changed between optimization passes.")
        self.signature, self.samples = signature, count

    def _operators(self, weights):
        return tuple(
            weights[self.index[i]] if i in self.index else self.fixed[i]
            for i in range(len(self.program._nodes))
        )

    def objective(self, weights, *, differentiate):
        k, program = self.k, self.program
        nodes, operators = program._nodes, self._operators(weights)
        gradients = [k.xp.zeros_like(w) for w in weights] if differentiate else None
        loss = 0.0
        for inputs, targets in self._batches():
            rho, saved = inputs, {}
            for i, (node, ops) in enumerate(zip(nodes, operators, strict=True)):
                if differentiate and self.use_tape and i in self.index:
                    saved[i] = rho
                rho = _apply(k, node, rho, ops)
            rho = _reorder(rho, program._final, program.output_registers)
            residual = rho - targets
            loss += float(k.host((residual.conj() * residual).real.sum())) / 2
            if not differentiate:
                continue
            effect = _reorder(residual, program.output_registers, program._final)
            for i in range(len(nodes) - 1, -1, -1):
                node, ops = nodes[i], operators[i]
                if i in self.index:
                    if self.use_tape:
                        prior = saved.pop(i)
                    else:
                        prior = inputs
                        for j in range(i):
                            prior = _apply(k, nodes[j], prior, operators[j])
                    gradients[self.index[i]] += _local_gradient(k, node, prior, effect, ops)
                effect = _apply(k, node, effect, ops, reverse=True)
        loss /= self.samples
        if not math.isfinite(loss):
            raise NumericalError("Non-finite quantum channel training loss.")
        return loss, None if gradients is None else tuple(g / self.samples for g in gradients)

    def trained_program(self, weights):
        steps = [
            QuantumChannelStep(
                tuple(name for name, _ in node.selected), dict(node.produced), self.k.host(ops)
            )
            for node, ops in zip(self.program._nodes, self._operators(weights), strict=True)
        ]
        return QuantumChannelProgram(
            dict(self.program.input_registers),
            steps,
            output_order=tuple(name for name, _ in self.program.output_registers),
            max_memory_mb=self.program._budget / 2**20,
        )


def fit_program(
    program, records, *, trainable_steps, iterations, learning_rate, tolerance, batch_size, backend
):
    iterations = integer(iterations, "iterations", 0)
    learning_rate, tolerance = real(learning_rate), real(tolerance)
    if learning_rate <= 0:
        raise ValidationError("learning_rate must be finite and positive.")
    if tolerance < 0:
        raise ValidationError("tolerance must be finite and nonnegative.")
    model = _Training(program, records, trainable_steps, backend, batch_size)
    weights = model.weights
    loss, gradients = model.objective(weights, differentiate=True)
    history, converged = [loss], loss <= tolerance
    for _ in range(iterations):
        if converged:
            break
        directions = tuple(_tangent(model.k, w, g) for w, g in zip(weights, gradients, strict=True))
        norm2 = sum(float(model.k.host((d.conj() * d).real.sum())) for d in directions)
        if not math.isfinite(norm2):
            raise NumericalError("Non-finite channel manifold gradient.")
        if norm2 <= tolerance**2:
            converged = True
            break
        step = learning_rate
        accepted = False
        while step > np.finfo(float).eps * max(1.0, learning_rate):
            candidate = tuple(
                _retract(model.k, w, d, step) for w, d in zip(weights, directions, strict=True)
            )
            value, _ = model.objective(candidate, differentiate=False)
            if value <= loss - 0.1 * step * norm2:
                accepted = True
                break
            step /= 2
        if not accepted:
            break
        improvement = loss - value
        weights = candidate
        loss, gradients = model.objective(weights, differentiate=True)
        history.append(loss)
        converged = loss <= tolerance or improvement <= tolerance * max(1.0, loss)
    report = QuantumChannelFitReport(
        tuple(history), model.samples, len(history) - 1, converged, model.k.backend, model.groups
    )
    return model.trained_program(weights), report
