"""Exact adjoint products on disconnected factors of individual readout cones."""

import math
from dataclasses import dataclass

import numpy as np

from ..errors import ResourceError, ValidationError
from ..ir.observables import PauliString, _pauli_sites, _pauli_terms
from ..sim.execution import _components, _materialize
from ..sim.readout import _backward_cone, _gate_index
from ._common import _real_array


def _cone_components(circuit, support, positions, max_width):
    """Stop tracing when a connected factor must exceed the state budget."""
    live = set(support)
    indices = []
    # Each connected factor contains at least one readout wire, so disjoint
    # factors can use more wires in total than fit in a single state.
    limit = max_width * len(support)
    for i in _backward_cone(circuit.operations, live, positions):
        if len(live) > limit or 2 * len(circuit.operations[i].qubits) > max_width:
            raise ResourceError("Adjoint state or local matrix exceeds max_memory_mb.")
        indices.append(i)
    indices.reverse()
    return _components(circuit, indices)[1]


@dataclass(frozen=True, eq=False)
class LocalAdjoint:
    groups: tuple
    terms: tuple
    factor_count: int
    output_count: int
    row_mib: float

    @classmethod
    def prepare(cls, circuit, observables, names, budget):
        from .adjoint import AdjointPlan, _check_adjoint

        # One complex128 vector is a lower bound. Check the complete workspace
        # of each new factor before spelling out the corresponding Pauli words.
        max_width = math.floor(math.log2(budget) + 20) - 4
        scratch = 8 * (len(observables) + 1) / (1 << 20)
        if scratch >= budget:
            raise ResourceError("Adjoint readout contraction exceeds max_memory_mb.")
        positions = _gate_index(circuit.operations)
        cones, drafts, terms, products = {}, {}, [], set()
        factor_count = 0
        peak = 0.0
        for output, observable in enumerate(observables):
            for term in _pauli_terms(observable):
                if not term.coefficient:
                    continue
                sites = _pauli_sites(term)
                if any(q not in positions and p != "Z" for q, p in sites):
                    continue
                labels = {q: p for q, p in sites if q in positions}
                support = tuple(labels)
                if support not in cones:
                    components = _cone_components(circuit, support, positions, max_width)
                    if scratch + 3 * 8 * len(components) / (1 << 20) >= budget:
                        raise ResourceError("Adjoint readout contraction exceeds max_memory_mb.")
                    parts = []
                    for wires, indices in components:
                        key = (wires, indices)
                        if key not in drafts:
                            if len(wires) > max_width:
                                raise ResourceError("Adjoint state exceeds max_memory_mb.")
                            child = _materialize(circuit, wires, indices)
                            peak = max(peak, _check_adjoint(child, None, budget - scratch))
                            drafts[key] = child, {}
                        # Share the factor without retaining duplicate gate indices.
                        parts.append((wires, drafts[key][1]))
                    cones[support] = parts
                factors = []
                for wires, queries in cones[support]:
                    word = "".join(labels.get(q, "I") for q in wires)
                    if word not in queries:
                        queries[word] = factor_count
                        factor_count += 1
                        scratch += 4 * 8 / (1 << 20)
                    scratch += 3 * 8 / (1 << 20)
                    if peak > budget - scratch:
                        raise ResourceError("Adjoint readout contraction exceeds max_memory_mb.")
                    factors.append(queries[word])
                if len(factors) > 1:
                    products.update(factors)
                terms.append((output, term.coefficient, tuple(factors)))

        available = budget - scratch
        selected = set(names)
        groups = []
        for child, queries in drafts.values():
            params = tuple(p for p in child.parameters if p in selected)
            local = AdjointPlan(
                child, tuple(map(PauliString, queries)), params, max_memory_mb=available
            )
            slots = tuple(queries.values())
            groups.append((local, slots, not products.isdisjoint(slots)))
        return cls(tuple(groups), tuple(terms), factor_count, len(observables), peak + scratch)

    def _values(self, bindings, count, *, products_only):
        values = np.empty((count, self.factor_count))
        for plan, slots, in_product in self.groups:
            if in_product or not products_only:
                local = {p: bindings[p] for p in plan.circuit.parameters}
                values[:, slots] = plan.expectations(local, batch_size=count)
        return values

    def _expectations(self, values):
        outputs = np.zeros((len(values), self.output_count))
        for output, coefficient, factors in self.terms:
            value = coefficient
            for i in factors:
                value = value * values[:, i]
            outputs[:, output] += value
        if not np.isfinite(outputs).all():
            raise ValidationError("Expectation values exceed finite real precision.")
        return outputs

    def _partials(self, values):
        """Differentiate products without division, including exactly zero factors."""
        partials = [[] for _ in range(self.factor_count)]
        for output, coefficient, factors in self.terms:
            if not factors:
                continue
            if len(factors) == 1:
                partials[factors[0]].append((output, coefficient))
                continue
            prefixes = [coefficient]
            for factor in factors[:-1]:
                prefixes.append(prefixes[-1] * values[:, factor])
            suffix = 1.0
            for i in reversed(factors):
                partials[i].append((output, prefixes.pop() * suffix))
                suffix = suffix * values[:, i]
        return partials

    def _product(self, result, mode, bindings, columns, vectors, values):
        partials = self._partials(values)
        for plan, slots, _ in self.groups:
            names = tuple(p for p in plan.parameters if p in columns)
            if not names:
                continue
            selected = tuple(columns[p] for p in names)
            local = {p: bindings[p] for p in plan.circuit.parameters}
            if mode == "vjp":
                cot = np.zeros((len(result), len(slots)))
                for j, slot in enumerate(slots):
                    for output, weight in partials[slot]:
                        cot[:, j] += vectors[:, output] * weight
                result[:, selected] += plan.vjp(local, cot, parameters=names)
            elif mode == "jvp":
                tangent = plan.jvp(local, vectors[:, selected], parameters=names)
                for j, slot in enumerate(slots):
                    for output, weight in partials[slot]:
                        result[:, output] += tangent[:, j] * weight
            else:
                jac = plan.jacobian(local, parameters=names)
                for j, slot in enumerate(slots):
                    for output, weight in partials[slot]:
                        result[:, output, selected] += jac[:, j] * np.asarray(weight)[..., None]
        if not np.isfinite(result).all():
            raise ValidationError("Adjoint products exceed finite real precision.")

    def evaluate(self, mode, bindings, count, size, names=(), vectors=None):
        shape = {
            "expectations": (count, self.output_count),
            "vjp": (count, len(names)),
            "jvp": (count, self.output_count),
            "jacobian": (count, self.output_count, len(names)),
        }[mode]
        result = np.zeros(shape)
        columns = {name: i for i, name in enumerate(names)}
        for start in range(0, count, size):
            rows = slice(start, min(start + size, count))
            vec = vectors[rows] if vectors is not None else None
            if vec is not None and not vec.any():
                continue
            local = {p: x[rows] for p, x in bindings.items()}
            values = self._values(local, rows.stop - start, products_only=mode != "expectations")
            if mode == "expectations":
                result[rows] = self._expectations(values)
            else:
                self._product(result[rows], mode, local, columns, vec, values)
        return result

    def training_batches(self, bindings, count, size, names, output_gradient):
        columns = {name: i for i, name in enumerate(names)}
        for start in range(0, count, size):
            rows = slice(start, min(start + size, count))
            local = {p: x[rows] for p, x in bindings.items()}
            values = self._values(local, rows.stop - start, products_only=False)
            outputs = self._expectations(values)
            cot = _real_array(output_gradient(rows, outputs), outputs.shape, "Cotangents")
            if cot.any():
                result = np.zeros((len(cot), len(names)))
                self._product(result, "vjp", local, columns, cot, values)
                yield rows, result
