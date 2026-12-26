"""Z-basis sampling from local I/Z Pauli marginals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Set

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir._structure import split_circuit
from ..ir.core import Circuit, integer
from ..ir.observables import SparsePauliString
from ..ir.parameters import real
from .pauli_prop import PauliPropagationPlan
from .sparse_pauli import fast_hadamard_transform


class PauliZSamplingPlan:
    """Prepare reusable conditional tables for a bound, unitary OpenQML circuit.

    With full contexts, disjoint circuit components factor exactly, including
    when the register has more wires than fit in one machine word. Setting
    context_size discards earlier bits within each component. Short contexts
    are an approximation when the missing bits still carry conditional
    information about the current bit.
    """

    def __init__(
        self,
        circuit: Circuit,
        *,
        qubits=None,
        context_size: int | None = None,
        tau: float = 0.0,
        max_terms: int = 4096,
        max_memory_mb: float = 256,
        max_work: int = 25_000_000,
    ):
        if not isinstance(circuit, Circuit) or circuit.has_effects or circuit.parameters:
            raise ValidationError("Pauli sampling requires a bound unitary Circuit.")
        if qubits is None:
            qubits = range(circuit.num_qubits)
        if isinstance(qubits, (str, bytes, Mapping, Set)):
            raise ValidationError("qubits must be an ordered sequence.")
        context = None if context_size is None else integer(context_size, "context_size")
        limit = integer(max_terms, "max_terms", 1)
        remaining = integer(max_work, "max_work", 1)
        cutoff = real(tau)
        if cutoff < 0:
            raise ValidationError("tau must be nonnegative.")
        kernel = get_compute_kernel()
        budget = kernel._prepare_budget(max_memory_mb).max_bytes
        positions = {}
        for q in qubits:
            wire = integer(q, "qubit")
            if wire >= circuit.num_qubits or wire in positions:
                raise ValidationError("qubits must be distinct and within the circuit register.")
            if 192 * (len(positions) + 1) > budget:
                raise ResourceError("Pauli sample layout exceeds max_memory_mb.")
            positions[wire] = len(positions)
        if not positions:
            raise ValidationError("Select at least one qubit.")
        self.qubits = tuple(positions)
        self._max_memory_mb = max_memory_mb
        self.discarded_context = False
        rows, error = [], 0.0
        retained = 192 * len(positions) + 384 * len(circuit.operations)
        if retained > budget:
            raise ResourceError("Pauli sampling setup exceeds max_memory_mb.")
        for wires, _, block in split_circuit(circuit):
            requested = sorted(
                ((positions[wire], local) for local, wire in enumerate(wires) if wire in positions)
            )
            if not requested:
                continue
            n_words = (len(wires) + 63) // 64
            workspace = 16 * limit * (8 + 2 * n_words) * 16 + 384 * len(block.operations)
            cached = {}
            cache_budget = min(budget // 8, 2_000_000)
            cache_bytes = 0
            for i, (output, local_q) in enumerate(requested):
                start = 0 if context is None else max(0, i - context)
                self.discarded_context |= start > 0
                parents = requested[start:i]
                local = [q for _, q in parents] + [local_q]
                width = len(local)
                available = budget - retained - workspace - cache_bytes
                n_entries = available // (48 + (len(wires) + 7) // 8)
                if width >= max(0, n_entries).bit_length():
                    raise ResourceError("Pauli context table exceeds max_memory_mb.")
                length = 1 << width
                remaining -= length * width
                if remaining < 0:
                    raise ResourceError("Pauli marginal evaluation exceeds max_work.")
                moments = np.empty(length)
                moments[0] = 1
                moment_errors = []
                for mask in range(1, length):
                    key = tuple(
                        sorted(local[j] for j in range(width) if mask >> (width - 1 - j) & 1)
                    )
                    value = cached.get(key)
                    if value is None:
                        if remaining < max(1, len(block.operations)):
                            raise ResourceError("Pauli propagation exceeds max_work.")
                        word = SparsePauliString(block.num_qubits, tuple((q, "Z") for q in key))
                        estimate = PauliPropagationPlan(
                            block, word, tau=cutoff, w_max=None, max_terms=limit
                        ).run()
                        value = estimate.expectation, estimate.eps_trunc_op
                        remaining -= max(1, len(block.operations)) * max(1, estimate.peak_terms)
                        if remaining < 0:
                            raise ResourceError("Pauli propagation exceeds max_work.")
                        # Reuse overlapping moments without allowing cache growth to own the budget.
                        needed = 224 + 32 * len(key)
                        if cache_bytes + needed <= cache_budget and needed <= available // 8:
                            cached[key] = value
                            cache_bytes += needed
                            available -= needed
                    moments[mask] = value[0]
                    moment_errors.append(value[1])
                marginal = fast_hadamard_transform(moments, normalize="inverse").reshape(-1, 2)
                if not np.isfinite(marginal).all() or not all(map(math.isfinite, moment_errors)):
                    raise ResourceError("Pauli marginal evaluation produced a nonfinite result.")
                mass = np.abs(marginal)
                total = mass.sum(axis=1)
                probability = np.divide(
                    mass[:, 1], total, out=np.full(len(total), 0.5), where=total > 0
                )
                probability.setflags(write=False)
                rows.append((output, tuple(parent_out for parent_out, _ in parents), probability))
                retained += probability.nbytes + 128 + 8 * len(parents)
                error = min(1.0, error + math.fsum(moment_errors))
        self._conditionals = tuple(rows)
        self._storage = retained
        # Bounds propagation truncation relative to the exact same contexts,
        # without estimating the information discarded by context shortening.
        self.truncation_tv_bound = error

    def draw(self, shots: int, *, seed: int | None = None) -> np.ndarray:
        """Return a (shots, len(qubits)) uint8 array in the selected wire order."""
        count = integer(shots, "shots", 1)
        get_compute_kernel().admit(
            self._storage + count * (len(self.qubits) + 40), self._max_memory_mb, itemsize=1
        )
        result = np.zeros((count, len(self.qubits)), dtype=np.uint8)
        rng = np.random.default_rng(seed)
        indices = np.zeros(count, dtype=np.intp)
        for output, parents, probability in self._conditionals:
            indices.fill(0)
            for parent in parents:
                indices = (indices << 1) | result[:, parent]
            result[:, output] = rng.random(count) < probability[indices]
        return result
