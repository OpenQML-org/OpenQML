"""Z-basis sampling from local I/Z Pauli marginals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Set

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import BackendError, ResourceError, ValidationError
from ..ir._structure import split_circuit
from ..ir.core import Circuit, integer
from ..ir.observables import SparsePauliString
from ..ir.parameters import real
from . import _rust
from ._pauli_native import PackedPauliCircuit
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
        backend: str = "auto",
    ):
        if not isinstance(circuit, Circuit) or circuit.has_effects or circuit.parameters:
            raise ValidationError("Pauli sampling requires a bound unitary Circuit.")
        real(circuit.global_phase.evaluate({}))
        if backend not in ("auto", "rust", "python"):
            raise ValidationError("backend must be 'auto', 'rust', or 'python'.")
        native = backend != "python" and _rust.sample_kernel() is not None
        if backend == "rust" and not native:
            raise BackendError("The Rust Pauli sampling kernel is unavailable.")
        self.backend = "rust" if native else "python"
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
            gate_cost = max(1, len(block.operations))
            program = (
                PackedPauliCircuit.compile(block, (q for _, q in requested)) if native else None
            )
            if backend == "rust" and program is None:
                raise ValidationError(
                    "The circuit contains a gate unsupported by Rust Pauli sampling."
                )
            if program is not None:
                angles = program.angles({})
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
                moment_errors = np.empty(length - 1)
                wire_bits = [1 << q for q in reversed(local)]
                chunk = min(64, max(1, available // (128 + 16 * n_words))) if program else 1
                for first in range(1, length, chunk):
                    missing = []
                    for mask in range(first, min(first + chunk, length)):
                        key = sum(wire_bits[j] for j in _rust._set_bits(mask))
                        value = cached.get(key)
                        if value is None:
                            missing.append((mask, key))
                        else:
                            moments[mask], moment_errors[mask - 1] = value
                    if not missing:
                        continue
                    if remaining < gate_cost * len(missing):
                        raise ResourceError("Pauli propagation exceeds max_work.")
                    if program is None:
                        _, key = missing[0]
                        word = SparsePauliString(
                            block.num_qubits, tuple((q, "Z") for q in _rust._set_bits(key))
                        )
                        estimate = PauliPropagationPlan(
                            block,
                            word,
                            tau=cutoff,
                            w_max=None,
                            max_terms=limit,
                            backend="python" if backend == "python" else "auto",
                        ).run()
                        values = (
                            (estimate.expectation, estimate.eps_trunc_op, estimate.peak_terms),
                        )
                    else:
                        count = len(missing)
                        estimates = _rust.propagate_pauli(
                            program.words([(0, key) for _, key in missing]),
                            np.ones(count),
                            np.arange(count + 1, dtype=np.uintp),
                            program,
                            angles,
                            tau=cutoff,
                            weight=None,
                            limit=limit,
                            slots=program.scratch_slots(workspace),
                        )
                        values = zip(
                            estimates["expectation"],
                            estimates["op"],
                            estimates["peak"],
                            strict=True,
                        )
                    for (mask, key), (expectation, bound, peak) in zip(
                        missing, values, strict=True
                    ):
                        remaining -= gate_cost * max(1, int(peak))
                        if remaining < 0:
                            raise ResourceError("Pauli propagation exceeds max_work.")
                        needed = 224 + 4 * ((key.bit_length() + 29) // 30)
                        if cache_bytes + needed <= cache_budget and needed <= available // 8:
                            cached[key] = (expectation, bound)
                            cache_bytes += needed
                            available -= needed
                        moments[mask] = expectation
                        moment_errors[mask - 1] = bound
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
        self._packed = None
        if native:
            used = {wire for wire, _, _ in rows}
            rows.extend(
                (wire, (), np.zeros(1)) for wire in range(len(positions)) if wire not in used
            )
            order, parents, probabilities = zip(*rows, strict=True)
            parent_offsets = np.cumsum([0, *(len(p) for p in parents)], dtype=np.uintp)
            probability_offsets = np.cumsum([0, *(p.size for p in probabilities)], dtype=np.uintp)
            packed_bytes = 8 * (len(order) + int(parent_offsets[-1]) + int(probability_offsets[-1]))
            if (
                retained + packed_bytes + parent_offsets.nbytes + probability_offsets.nbytes
                > budget
            ):
                raise ResourceError("Pauli conditional tables exceed max_memory_mb.")
            self._packed = (
                np.asarray(order, dtype=np.uintp),
                np.fromiter((q for row in parents for q in row), dtype=np.uintp),
                parent_offsets,
                np.concatenate(probabilities),
                probability_offsets,
            )
            self._conditionals = ()
            retained += sum(array.nbytes for array in self._packed) - 8 * int(
                probability_offsets[-1]
            )
        self._storage = retained
        # Bounds propagation truncation relative to the exact same contexts,
        # without estimating the information discarded by context shortening.
        self.truncation_tv_bound = error

    def draw(
        self, shots: int, *, seed: int | None = None, workers: int | None = None
    ) -> np.ndarray:
        """Draw uint8 bitstrings in the selected wire order.

        Rust uses available CPUs by default. A seed fixes the Rust stream across worker counts.
        """
        count = integer(shots, "shots", 1)
        threads = 0 if workers is None else integer(workers, "workers", 1)
        if threads > np.iinfo(np.uintp).max or (threads and self._packed is None):
            raise ValidationError(
                "workers must be in the platform integer range and requires Rust."
            )
        get_compute_kernel().admit(
            self._storage + count * (len(self.qubits) + (40 if self._packed is None else 0)),
            self._max_memory_mb,
            itemsize=1,
        )
        rng = np.random.default_rng(seed)
        if self._packed is not None and _rust.sample_kernel() is not None:
            return _rust.sample_pauli(
                self._packed, count, int(rng.bit_generator.random_raw()), threads
            )
        result = np.zeros((count, len(self.qubits)), dtype=np.uint8)
        indices = np.zeros(count, dtype=np.intp)
        conditionals = self._conditionals
        if self._packed is not None:
            order, parents, parent_offsets, probabilities, probability_offsets = self._packed
            conditionals = (
                (
                    wire,
                    parents[parent_offsets[i] : parent_offsets[i + 1]],
                    probabilities[probability_offsets[i] : probability_offsets[i + 1]],
                )
                for i, wire in enumerate(order)
            )
        for output, parents, probability in conditionals:
            indices.fill(0)
            for parent in parents:
                indices = (indices << 1) | result[:, parent]
            result[:, output] = rng.random(count) < probability[indices]
        return result
