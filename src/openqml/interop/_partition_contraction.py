"""Streamed exact bipartition contractions, including nonphysical Schmidt maps."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..autodiff.adjoint import _NUMPY_OPS
from ..compute.kernel import check_qubit_memory_budget
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import _pauli_sites, _pauli_terms
from ..sim.dense import _numpy_gate_matrix
from ..sim.density import _density_pauli_expectation
from .circuit_cutting import (
    _CUTTABLE_TWO_QUBIT_GATES,
    _GATE_TOKEN_BRANCHES,
    _gate_cut_decomposition,
)


def _map(rho, left, right, wires, width):
    """Apply left @ rho @ right† on ordered local wires."""
    k = len(wires)
    shape = (2,) * (2 * k)
    axes = list(range(k))
    mat = rho.reshape((2,) * (2 * width))
    mat = np.tensordot(left.reshape(shape), mat, axes=(list(range(k, 2 * k)), wires))
    mat = np.moveaxis(mat, axes, wires)
    bra = tuple(width + q for q in wires)
    mat = np.tensordot(right.conj().reshape(shape), mat, axes=(list(range(k, 2 * k)), bra))
    mat = np.moveaxis(mat, axes, bra)
    return mat.reshape(rho.shape)


def _token_map(rho, token, wires, width):
    value = None
    for matrix, sign in _GATE_TOKEN_BRANCHES[token]:
        term = _map(rho, matrix, matrix, wires, width) * sign
        value = term if value is None else value + term
    return value


@dataclass(frozen=True)
class _SchmidtCut:
    weights: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @property
    def terms(self):
        return len(self.weights) ** 2

    @property
    def l1(self):
        return 2 * float(self.weights.sum()) ** 2 - float(self.weights @ self.weights)

    def choice(self, index):
        i, j = divmod(index, len(self.weights))
        if i == j:
            return i, j, 0, float(self.weights[i] ** 2)
        if i < j:
            return i, j, 1, float(2 * self.weights[i] * self.weights[j])
        return j, i, 2, float(-2 * self.weights[i] * self.weights[j])

    def apply(self, rho, index, side, wires, width):
        i, j, kind, _ = self.choice(index)
        matrices = self.left if side == 0 else self.right
        value = _map(rho, matrices[i], matrices[j], wires, width)
        if kind == 1:
            return 0.5 * (value + value.conj().T)
        if kind == 2:
            return (value - value.conj().T) / (2j)
        return value


def _schmidt(matrix, first, second):
    """Reshape the ordered unitary into operator space A x B and factor it."""
    k = len(first) + len(second)
    da, db = 1 << len(first), 1 << len(second)
    axes = (*first, *(k + i for i in first), *second, *(k + i for i in second))
    reshaped = matrix.reshape((2,) * (2 * k)).transpose(axes).reshape(da * da, db * db)
    try:
        u, values, vh = np.linalg.svd(reshaped, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise NumericalError("Circuit cutting operator-Schmidt factorization failed.") from exc
    # Retain every positive singular value. Do not silently truncate a weak
    # interaction to reduce enumeration work.
    rank = int(np.count_nonzero(values > 0))
    if rank == 0 or not np.isfinite(values).all():
        raise NumericalError("Invalid operator-Schmidt singular values.")
    return _SchmidtCut(
        values[:rank].copy(),
        np.ascontiguousarray(u[:, :rank].T).reshape(rank, da, da),
        np.ascontiguousarray(vh[:rank]).reshape(rank, db, db),
    )


@dataclass(frozen=True)
class _Stage:
    kind: str
    wires: tuple[tuple[int, ...], tuple[int, ...]]
    payload: object


def _compile(bound, maps, remaining, budget, reserved):
    stages, radices = [], []
    pairs, l1, physical = 1, 1.0, True
    resident = reserved
    for op in bound.operations:
        if op.name == "barrier":
            continue
        first = tuple(i for i, q in enumerate(op.qubits) if q in maps[0])
        second = tuple(i for i, q in enumerate(op.qubits) if q in maps[1])
        wires = tuple(
            tuple(maps[s][op.qubits[i]] for i in ids) for s, ids in enumerate((first, second))
        )
        k = len(op.qubits)
        if not k:
            continue
        if first and second and k == 2 and op.name in _CUTTABLE_TWO_QUBIT_GATES:
            decomp = _gate_cut_decomposition(op)
            # Decomposition tokens refer to the original gate's wire order.
            if first != (0,):
                decomp = tuple((w, b, a) for w, a, b in decomp)
            stages.append(_Stage("qpd", wires, decomp))
            count, factor = len(decomp), math.fsum(abs(row[0]) for row in decomp)
        else:
            size = 16 * (1 << (2 * k))
            # Factorization and layout copies are on the local gate, not the
            # entire circuit. Admit them before constructing the matrix.
            need = size * (24 if first and second else 3)
            if resident + need > budget:
                raise ResourceError(
                    "Circuit cutting local matrix/factorization exceeds memory budget."
                )
            matrix = _numpy_gate_matrix(
                op.name, [float(p.evaluate({})) for p in op.params], op.matrix
            )
            if not first or not second:
                stages.append(_Stage("local", wires, matrix))
                resident += matrix.nbytes
                continue
            cut = _schmidt(matrix, first, second)
            resident += cut.left.nbytes + cut.right.nbytes + cut.weights.nbytes
            stages.append(_Stage("schmidt", wires, cut))
            count, factor, physical = cut.terms, cut.l1, False
        if remaining is not None and pairs > remaining // count:
            raise ResourceError(
                "Exact circuit cutting exceeds max_subcircuit_pairs; "
                "increase the caller's enumeration budget or reduce the cuts."
            )
        pairs *= count
        l1 *= factor
        radices.append(count)
    if remaining is not None and pairs > remaining:
        raise ResourceError("Exact circuit cutting exceeds max_subcircuit_pairs.")
    return stages, radices, pairs, l1, physical


def _partition(stages, choices, side, width):
    dim = 1 << width
    rho = np.zeros((dim, dim), dtype=complex)
    rho[0, 0] = 1
    cut_index = 0
    for stage in stages:
        wires = stage.wires[side]
        if stage.kind == "local":
            if wires:
                rho = _map(rho, stage.payload, stage.payload, wires, width)
        else:
            choice = choices[cut_index]
            cut_index += 1
            if stage.kind == "qpd":
                rho = _token_map(rho, stage.payload[choice][1 + side], wires, width)
            else:
                rho = stage.payload.apply(rho, choice, side, wires, width)
    return rho


def _coefficient(stages, choices):
    cut_index, value = 0, 1.0
    for stage in stages:
        if stage.kind == "local":
            continue
        choice = choices[cut_index]
        cut_index += 1
        weight = (
            stage.payload[choice][0] if stage.kind == "qpd" else stage.payload.choice(choice)[3]
        )
        value *= weight
    return value


def _terms(observables, maps, widths):
    groups = []
    for observable in observables:
        group = []
        for term in _pauli_terms(observable):
            words = [list("I" * width) for width in widths]
            for q, axis in _pauli_sites(term):
                side = 0 if q in maps[0] else 1
                words[side][maps[side][q]] = axis
            group.append((float(term.coefficient), "".join(words[0]), "".join(words[1])))
        groups.append(tuple(group))
    return tuple(groups)


def _contract(stages, radices, pairs, groups, widths):
    total = np.zeros(len(groups))
    correction = np.zeros_like(total)
    words_a = tuple(dict.fromkeys(a for group in groups for _, a, _ in group))
    words_b = tuple(dict.fromkeys(b for group in groups for _, _, b in group))
    for flat in range(pairs):
        choices = []
        for radix in radices:
            flat, choice = divmod(flat, radix)
            choices.append(choice)
        coefficient = _coefficient(stages, choices)
        if coefficient == 0:
            continue
        rho_a = _partition(stages, choices, 0, widths[0])
        oa = {
            word: float(_density_pauli_expectation(rho_a, word, widths[0], _NUMPY_OPS))
            for word in words_a
        }
        del rho_a
        rho_b = _partition(stages, choices, 1, widths[1])
        ob = {
            word: float(_density_pauli_expectation(rho_b, word, widths[1], _NUMPY_OPS))
            for word in words_b
        }
        del rho_b
        contribution = coefficient * np.array(
            [math.fsum(w * oa[a] * ob[b] for w, a, b in group) for group in groups]
        )
        # Compensated sums shared across observables; no enumeration tensor.
        y = contribution - correction
        updated = total + y
        correction = (updated - total) - y
        total = updated
    if not np.isfinite(total).all():
        raise NumericalError("Circuit cutting produced a nonfinite reconstruction.")
    return total


def cut_and_evaluate(
    bridge, param_values, *, partition_a, max_subcircuit_pairs, max_memory_mb, verify, expectation
):
    if max_subcircuit_pairs is not None:
        max_subcircuit_pairs = integer(max_subcircuit_pairs, "max_subcircuit_pairs", 1)
    if not isinstance(verify, bool):
        raise ValidationError("verify must be a bool.")
    if bridge.circuit.has_effects or bridge.circuit.has_runtime_control:
        raise ValidationError("cut_and_evaluate requires a pure unitary circuit.")
    width = bridge.circuit.num_qubits
    try:
        part_a = tuple(sorted(integer(q, "partition_a index", 0) for q in partition_a))
    except TypeError as exc:
        raise ValidationError("partition_a must be a sequence of wire indices.") from exc
    if len(set(part_a)) != len(part_a):
        raise ValidationError("partition_a must not contain repeated indices.")
    if not part_a or len(part_a) >= width or part_a[-1] >= width:
        raise ValidationError(f"partition_a must be a non-empty proper subset of range({width}).")
    selected = set(part_a)
    part_b = tuple(q for q in range(width) if q not in selected)
    maps = ({q: i for i, q in enumerate(part_a)}, {q: i for i, q in enumerate(part_b)})
    widths = (len(part_a), len(part_b))
    budget = check_qubit_memory_budget(
        max(widths),
        exponent_scale=2,
        itemsize=16,
        copies=8,
        max_memory_mb=max_memory_mb,
        label="Circuit cutting workspace",
    )
    if verify:
        check_qubit_memory_budget(
            width,
            itemsize=16,
            copies=4,
            max_memory_mb=max_memory_mb,
            label="Circuit cutting verification",
        )
    columns, batch, scalar = bridge._prepare_batch(param_values)
    num_obs = len(bridge.observables)
    num_terms = sum(len(_pauli_terms(o)) for o in bridge.observables)
    reserved = (
        16 * 8 * (1 << (2 * max(widths)))
        + sum(v.nbytes for v in columns.values())
        + 64 * batch * (num_obs + 2)
        + (width + 512) * num_terms
        + 256 * len(bridge.circuit.operations)
    )
    if reserved > budget:
        raise ResourceError("Circuit cutting readout and batch workspace exceeds memory budget.")
    groups = _terms(bridge.observables, maps, widths)
    output = np.empty((batch, num_obs))
    exact = np.empty_like(output) if verify else None
    counts, coefficients, gamma = [], [], []
    num_cuts = 0
    used = 0
    for i in range(batch):
        bind = {name: float(columns[name][i]) for name in bridge.free_parameters}
        bound = bridge.circuit.bind(bind)
        remaining = None if max_subcircuit_pairs is None else max_subcircuit_pairs - used
        stages, radices, pairs, l1, physical = _compile(bound, maps, remaining, budget, reserved)
        output[i] = _contract(stages, radices, pairs, groups, widths)
        num_cuts = len(radices)
        counts.append(pairs)
        used += pairs
        coefficients.append(l1)
        gamma.append(l1 if physical else None)
        del stages
        if verify:
            exact[i] = [
                float(np.real(expectation(bound, o, {}, max_memory_mb=max_memory_mb)))
                for o in bridge.observables
            ]

    def shape(values):
        if values is None:
            return None
        if not bridge._multi_observable:
            values = values[:, 0]
        return (
            (float(values[0]) if not bridge._multi_observable else values[0]) if scalar else values
        )

    return {
        "reconstructed_value": shape(output),
        "exact_value": shape(exact),
        "abs_error": shape(np.abs(output - exact)) if verify else None,
        "num_cuts": num_cuts,
        "sampling_overhead_gamma": gamma[0] if scalar else tuple(gamma),
        "expansion_coefficient_l1": coefficients[0] if scalar else np.asarray(coefficients),
        "num_subcircuit_pairs": used,
        "subcircuit_pairs_per_point": tuple(counts),
        "partition_a": part_a,
        "partition_b": part_b,
    }
