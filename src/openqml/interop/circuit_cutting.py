"""Cross-framework distributed circuit cutting and quantum circuit knitting.

Implements:
- Wire Cutting (Peng et al. 2020 / CutQC): splits cross-partition wires into
  upstream Pauli-basis projections {I, X, Y, Z} and downstream eigenstate
  preparations {|0>, |1>, |+>, |->, |+i>, |-i>}, with automatic bisection
  min-cut or explicit ``cut_wires`` / ``partitions``.
- Gate Cutting (Mitarai-Fujii 2021): quasi-probability decomposition of
  cross-partition ``cx``, ``cz``, and ``rzz`` two-qubit gates into local
  single-qubit operations and projective measurements, returning exact term
  coefficients and sampling variance overhead ``gamma_squared``.
- Classical reconstruction matching ``openqml.sim.dense.expectation`` and
  OpenQASM export for distributed subcircuit execution.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ValidationError, _require_mapping
from ..ir.core import (
    CHANNEL_GATES,
    Circuit,
    Operation,
    _require_circuit,
    integer,
)
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _dense_word,
    _pauli_terms,
)
from ..sim import dense

_CUTTABLE_TWO_QUBIT_GATES = frozenset({"cx", "cz", "rzz"})
_CONTROL_FLOW_GATES = frozenset({"if_else", "while_loop", "break_loop", "continue_loop"})

# Peng et al. (2020) wire-cut decomposition:
# I(rho) = 1/2 * sum_{P in {I,X,Y,Z}} sum_{s in {+1,-1}} coeff(P,s) * Tr(P rho)
# |psi_{P,s}><psi_{P,s}|
# State labels: "0", "1", "+", "-", "+i", "-i"
_WIRE_CUT_TERMS: tuple[tuple[str, str, float], ...] = (
    ("I", "0", 0.5),
    ("I", "1", 0.5),
    ("Z", "0", 0.5),
    ("Z", "1", -0.5),
    ("X", "+", 0.5),
    ("X", "-", -0.5),
    ("Y", "+i", 0.5),
    ("Y", "-i", -0.5),
)
_PREP_STATES: tuple[str, ...] = ("0", "1", "+", "-", "+i", "-i")


def _prepend_state_prep(circuit: Circuit, local_qubit: int, state_label: str) -> list[Operation]:
    """Return single-qubit operations preparing |0>, |1>, |+>, |->, |+i>, or |-i> from |0>."""
    if state_label == "0":
        return []
    if state_label == "1":
        return [Operation("x", (local_qubit,))]
    if state_label == "+":
        return [Operation("h", (local_qubit,))]
    if state_label == "-":
        return [Operation("x", (local_qubit,)), Operation("h", (local_qubit,))]
    if state_label == "+i":
        return [Operation("h", (local_qubit,)), Operation("s", (local_qubit,))]
    if state_label == "-i":
        return [
            Operation("x", (local_qubit,)),
            Operation("h", (local_qubit,)),
            Operation("s", (local_qubit,)),
        ]
    raise ValidationError(f"Unknown state preparation label: {state_label!r}.")


@dataclass(frozen=True)
class SubcircuitSpec:
    """Specification of a single cut subcircuit on local qubit indices."""

    subcircuit_id: int
    circuit: Circuit
    qubit_map: dict[int, int] = field(default_factory=dict)
    input_cut_wires: tuple[int, ...] = ()
    output_cut_wires: tuple[int, ...] = ()
    final_qubits: dict[int, int] = field(default_factory=dict)
    measure_signs: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    local_to_global: dict[int, int] = field(default_factory=dict)

    @property
    def num_qubits(self) -> int:
        return self.circuit.num_qubits


@dataclass(frozen=True)
class _WireSegment:
    """A contiguous wire segment on a global qubit assigned to one partition."""

    segment_id: int
    global_qubit: int
    partition_id: int
    local_qubit: int
    op_indices: tuple[int, ...]
    incoming_cut: int | None = None
    outgoing_cut: int | None = None


@dataclass(frozen=True)
class _WireCutEdge:
    """A directed wire cut connecting an upstream segment to a downstream segment."""

    cut_id: int
    global_qubit: int
    op_index: int
    upstream_partition: int
    upstream_local_qubit: int
    downstream_partition: int
    downstream_local_qubit: int


@dataclass(frozen=True)
class _WirePartitionData:
    """Internal structural data for executing and reconstructing wire cuts."""

    segments: tuple[_WireSegment, ...]
    cut_edges: tuple[_WireCutEdge, ...]
    partition_ops: tuple[tuple[int, ...], ...]
    partition_segments: tuple[tuple[_WireSegment, ...], ...]
    idle_qubits: tuple[int, ...]
    final_segment_by_qubit: dict[int, _WireSegment]


@dataclass(frozen=True)
class _GateCutTerm:
    """One term in the Mitarai-Fujii quasi-probability gate-cut expansion."""

    term_id: int
    coeff: float
    subcircuits: tuple[SubcircuitSpec, ...]


@dataclass(frozen=True)
class CutPlan:
    """Complete cutting plan for Wire Cutting or Gate Cutting."""

    method: str
    original_circuit: Circuit
    subcircuits: tuple[SubcircuitSpec, ...]
    cut_wires: tuple[tuple[int, int], ...] = ()
    cut_gates: tuple[int, ...] = ()
    partitions: tuple[tuple[int, ...], ...] = ()
    coeffs: tuple[float, ...] = ()
    gamma: float = 1.0
    gamma_squared: float = 1.0
    _wire_data: _WirePartitionData | None = field(default=None, repr=False)
    _gate_terms: tuple[_GateCutTerm, ...] = field(default=(), repr=False)

    @property
    def max_subcircuit_qubits(self) -> int:
        if not self.subcircuits:
            return 0
        return max(spec.num_qubits for spec in self.subcircuits)

    @property
    def num_cuts(self) -> int:
        return len(self.cut_wires) if self.method == "wire" else len(self.cut_gates)


@dataclass(frozen=True)
class CircuitCutResult:
    """Result of executing subcircuits and reconstructing the target expectation."""

    expectation: float
    method: str
    num_subcircuits: int
    num_terms: int
    max_subcircuit_qubits: int
    original_num_qubits: int
    gamma: float
    gamma_squared: float
    coeffs: tuple[float, ...]


def _validate_unitary_circuit(circuit: Circuit) -> Circuit:
    _require_circuit(circuit)
    if circuit.num_qubits < 2:
        raise ValidationError(
            f"Circuit cutting requires at least 2 qubits; got {circuit.num_qubits}."
        )
    if not circuit.operations:
        raise ValidationError("Cannot cut an empty circuit with no operations.")
    for op in circuit.operations:
        if op.name in _CONTROL_FLOW_GATES:
            raise ValidationError(f"Circuit cutting does not support control flow ({op.name!r}).")
        if op.name in CHANNEL_GATES or op.name in {
            "measure",
            "reset",
            "classical_set",
            "index_error",
        }:
            raise ValidationError(
                f"Circuit cutting requires unitary circuits without {op.name!r} operations."
            )
    return circuit


def _validate_observable(observable: Any, num_qubits: int) -> tuple[PauliString, ...]:
    if isinstance(observable, str):
        observable = PauliString(observable)
    elif not isinstance(
        observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
    ):
        raise ValidationError(
            "observable must be a PauliString, Hamiltonian, SparsePauliString, "
            "SparseHamiltonian, or Pauli string."
        )
    terms = _pauli_terms(observable)
    dense_terms: list[PauliString] = []
    for term in terms:
        word = _dense_word(term)
        if len(word) != num_qubits:
            raise ValidationError(
                f"Observable width {len(word)} does not match circuit num_qubits {num_qubits}."
            )
        dense_terms.append(PauliString(word, term.coefficient))
    return tuple(dense_terms)


def _evaluate_circuit_with_measure_signs(
    circuit: Circuit,
    observable: PauliString,
    measure_signs: tuple[int, ...],
    bindings: dict[str, Any] | None,
) -> float:
    """Evaluate Tr(O * E(rho_0)) where each classical bit in measure_signs applies (-1)^c_k."""
    if not measure_signs:
        return float(dense.expectation(circuit, observable, bindings=bindings))

    bound = {} if bindings is None else dict(bindings)
    if set(bound) != set(circuit.parameters):
        raise ValidationError(f"Expected exactly these parameter bindings: {circuit.parameters}.")

    ops = dense._TensorOps("numpy")
    sign_bits = set(measure_signs)
    n = circuit.num_qubits

    # State list: (unnormalized_statevector, branch_sign)
    init_state = dense._initial_state(n, (), ops)
    branches: list[tuple[np.ndarray, int]] = [(init_state, 1)]

    for op in circuit.operations:
        if op.name == "barrier":
            continue
        if op.name == "measure":
            q = op.qubits[0]
            c = op.clbits[0]
            apply_sign = c in sign_bits
            next_branches: list[tuple[np.ndarray, int]] = []
            for state, branch_sign in branches:
                reshaped = state.reshape((2,) * n)
                slicer_0 = [slice(None)] * n
                slicer_0[q] = 0
                slicer_1 = [slice(None)] * n
                slicer_1[q] = 1

                state_0 = np.zeros_like(reshaped)
                state_0[tuple(slicer_0)] = reshaped[tuple(slicer_0)]
                state_1 = np.zeros_like(reshaped)
                state_1[tuple(slicer_1)] = reshaped[tuple(slicer_1)]

                s0 = state_0.reshape(-1)
                s1 = state_1.reshape(-1)
                if np.any(s0):
                    next_branches.append((s0, branch_sign))
                if np.any(s1):
                    next_branches.append((s1, -branch_sign if apply_sign else branch_sign))
            branches = next_branches
        else:
            branches = [
                (dense._apply_operation(state, op, bound, n, ops), branch_sign)
                for state, branch_sign in branches
            ]

    total = 0.0
    for state, branch_sign in branches:
        val = float(np.real(dense._expectation_from_state(state, observable, n, ops)))
        total += branch_sign * val
    return float(total)


# Wire Cutting Helpers


def _build_wire_partition_data(
    circuit: Circuit, partitions: tuple[tuple[int, ...], ...]
) -> _WirePartitionData:
    """Convert operation-index partitions into wire segments and cut edges."""
    op_to_part: dict[int, int] = {}
    for p_id, op_list in enumerate(partitions):
        for op_idx in op_list:
            op_to_part[op_idx] = p_id

    # Trace each global qubit across operations in circuit order (barriers are no-ops)
    qubit_ops: dict[int, list[tuple[int, int]]] = {q: [] for q in range(circuit.num_qubits)}
    for op_idx, op in enumerate(circuit.operations):
        if op.name == "barrier":
            continue
        p_id = op_to_part[op_idx]
        for q in op.qubits:
            qubit_ops[q].append((op_idx, p_id))

    segments: list[_WireSegment] = []
    cut_edges: list[_WireCutEdge] = []
    idle_qubits: list[int] = []
    final_segment_by_qubit: dict[int, _WireSegment] = {}
    part_local_counts = [0] * len(partitions)

    for q in range(circuit.num_qubits):
        trace = qubit_ops[q]
        if not trace:
            idle_qubits.append(q)
            continue

        # Group consecutive ops on qubit q that stay in the same partition
        groups: list[tuple[int, list[int]]] = []
        for op_idx, p_id in trace:
            if groups and groups[-1][0] == p_id:
                groups[-1][1].append(op_idx)
            else:
                groups.append((p_id, [op_idx]))

        prev_seg_idx: int | None = None
        for g_idx, (p_id, op_indices) in enumerate(groups):
            local_q = part_local_counts[p_id]
            part_local_counts[p_id] += 1
            seg_idx = len(segments)
            in_cut = len(cut_edges) if g_idx > 0 else None

            if g_idx > 0:
                prev_seg = segments[prev_seg_idx]
                cut_id = len(cut_edges)
                # Update previous segment's outgoing_cut
                segments[prev_seg_idx] = _WireSegment(
                    segment_id=prev_seg.segment_id,
                    global_qubit=prev_seg.global_qubit,
                    partition_id=prev_seg.partition_id,
                    local_qubit=prev_seg.local_qubit,
                    op_indices=prev_seg.op_indices,
                    incoming_cut=prev_seg.incoming_cut,
                    outgoing_cut=cut_id,
                )
                cut_edges.append(
                    _WireCutEdge(
                        cut_id=cut_id,
                        global_qubit=q,
                        op_index=op_indices[0],
                        upstream_partition=prev_seg.partition_id,
                        upstream_local_qubit=prev_seg.local_qubit,
                        downstream_partition=p_id,
                        downstream_local_qubit=local_q,
                    )
                )

            seg = _WireSegment(
                segment_id=seg_idx,
                global_qubit=q,
                partition_id=p_id,
                local_qubit=local_q,
                op_indices=tuple(op_indices),
                incoming_cut=in_cut,
                outgoing_cut=None,
            )
            segments.append(seg)
            prev_seg_idx = seg_idx

        final_segment_by_qubit[q] = segments[prev_seg_idx]

    part_segs: list[list[_WireSegment]] = [[] for _ in partitions]
    for seg in segments:
        part_segs[seg.partition_id].append(seg)

    return _WirePartitionData(
        segments=tuple(segments),
        cut_edges=tuple(cut_edges),
        partition_ops=partitions,
        partition_segments=tuple(tuple(s) for s in part_segs),
        idle_qubits=tuple(idle_qubits),
        final_segment_by_qubit=final_segment_by_qubit,
    )


def _evaluate_wire_partition_cost(
    circuit: Circuit, op_to_part: list[int]
) -> tuple[int, int, int] | None:
    """Return (num_cuts, max_qubits, size_diff) or None if any partition is empty or >= n qubits."""
    n = circuit.num_qubits
    counts = [0, 0]
    for op_idx, p in enumerate(op_to_part):
        if circuit.operations[op_idx].name == "barrier":
            continue
        counts[p] += 1
    if counts[0] == 0 or counts[1] == 0:
        return None

    local_qubits = [0, 0]
    num_cuts = 0
    for q in range(n):
        last_p = None
        for op_idx, op in enumerate(circuit.operations):
            if op.name == "barrier":
                continue
            if q in op.qubits:
                p = op_to_part[op_idx]
                if last_p is None:
                    local_qubits[p] += 1
                elif p != last_p:
                    num_cuts += 1
                    local_qubits[p] += 1
                last_p = p

    max_q = max(local_qubits)
    if max_q >= n or local_qubits[0] == 0 or local_qubits[1] == 0:
        return None
    return (num_cuts, max_q, abs(counts[0] - counts[1]))


def _auto_bisect_wire_cut(circuit: Circuit) -> tuple[tuple[int, ...], ...]:
    """Find a bisection of circuit operations minimizing cut wires with max_qubits < n."""
    n = circuit.num_qubits
    m = len(circuit.operations)
    if sum(1 for op in circuit.operations if op.name != "barrier") < 2:
        raise ValidationError("Automatic wire cutting requires at least 2 operations to bisect.")

    best_score: tuple[int, int, int] | None = None
    best_assign: list[int] | None = None

    def consider(assign: list[int]) -> None:
        nonlocal best_score, best_assign
        score = _evaluate_wire_partition_cost(circuit, assign)
        if score is not None and (best_score is None or score < best_score):
            best_score = score
            best_assign = list(assign)

    # 1. Check temporal bisections (acyclic P0 -> P1)
    for t in range(1, m):
        assign = [0 if i < t else 1 for i in range(m)]
        consider(assign)

    # 2. Check qubit-component / balanced qubit-guided bisections
    # Build qubit adjacency (barriers do not entangle qubits)
    adj: dict[int, set[int]] = {q: set() for q in range(n)}
    for op in circuit.operations:
        if op.name == "barrier":
            continue
        for i in range(len(op.qubits)):
            for j in range(i + 1, len(op.qubits)):
                a, b = op.qubits[i], op.qubits[j]
                adj[a].add(b)
                adj[b].add(a)

    # Connected components of qubits
    visited = set()
    components: list[list[int]] = []
    for q in range(n):
        if q not in visited:
            comp = []
            dq = deque([q])
            visited.add(q)
            while dq:
                u = dq.popleft()
                comp.append(u)
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        dq.append(v)
            components.append(comp)

    if len(components) >= 2:
        # Pack components into two balanced halves
        q_part = {}
        c0, c1 = 0, 0
        for comp in sorted(components, key=len, reverse=True):
            target = 0 if c0 <= c1 else 1
            for q in comp:
                q_part[q] = target
            if target == 0:
                c0 += len(comp)
            else:
                c1 += len(comp)
        assign = [q_part[op.qubits[0]] if op.qubits else 0 for op in circuit.operations]
        consider(assign)
    else:
        # BFS-based qubit bisection + local refinement
        for start_q in range(n):
            order = []
            seen = {start_q}
            dq = deque([start_q])
            while dq:
                u = dq.popleft()
                order.append(u)
                for v in sorted(adj[u]):
                    if v not in seen:
                        seen.add(v)
                        dq.append(v)
            half = n // 2
            q_side = {q: (0 if idx < half else 1) for idx, q in enumerate(order)}
            # Assign single-qubit ops to their qubit's side, multi-qubit ops to majority/first
            assign = [
                0
                if sum(1 for q in op.qubits if q_side[q] == 0)
                >= sum(1 for q in op.qubits if q_side[q] == 1)
                else 1
                for op in circuit.operations
            ]
            consider(assign)

    # Local 1-op move refinement on best_assign
    if best_assign is not None:
        improved = True
        while improved:
            improved = False
            for idx in range(m):
                trial = list(best_assign)
                trial[idx] = 1 - trial[idx]
                score = _evaluate_wire_partition_cost(circuit, trial)
                if score is not None and score < best_score:
                    best_score = score
                    best_assign = trial
                    improved = True

    if best_assign is None:
        raise ValidationError(
            f"Unable to automatically bisect circuit into subcircuits with fewer than {n} qubits."
        )

    p0 = tuple(i for i, p in enumerate(best_assign) if p == 0)
    p1 = tuple(i for i, p in enumerate(best_assign) if p == 1)
    return (p0, p1)


def _partitions_from_cut_wires(circuit: Circuit, cut_wires: Any) -> tuple[tuple[int, ...], ...]:
    """Derive connected-component operation partitions from explicit cut_wires."""
    if isinstance(cut_wires, (str, bytes)):
        raise ValidationError("cut_wires must be a sequence of (qubit, op_index) pairs or qubits.")
    try:
        items = list(cut_wires)
    except TypeError as exc:
        raise ValidationError("cut_wires must be an iterable.") from exc
    if not items:
        raise ValidationError("cut_wires cannot be empty.")

    m = len(circuit.operations)
    n = circuit.num_qubits
    cut_edges_set: set[tuple[int, int, int]] = set()  # (qubit, prev_op_idx, next_op_idx)

    if all(isinstance(x, int) and not isinstance(x, bool) for x in items):
        # User supplied qubit indices to cut: find optimal cut points on those qubits
        target_qubits = set(items)
        for q in target_qubits:
            if not 0 <= q < n:
                raise ValidationError(f"Cut qubit {q} out of range [0, {n}).")
        # Try splitting at every occurrence of target_qubits
        qubit_positions: dict[int, list[int]] = {q: [] for q in target_qubits}
        for idx, op in enumerate(circuit.operations):
            if op.name == "barrier":
                continue
            for q in op.qubits:
                if q in target_qubits:
                    qubit_positions[q].append(idx)
        for q, pos in qubit_positions.items():
            if len(pos) < 2:
                raise ValidationError(
                    f"Qubit {q} participates in fewer than 2 operations and cannot be cut."
                )
        # Pick midpoint cut on each target qubit
        for q, pos in qubit_positions.items():
            mid = len(pos) // 2
            cut_edges_set.add((q, pos[mid - 1], pos[mid]))
    else:
        for item in items:
            if (
                not isinstance(item, (tuple, list))
                or len(item) != 2
                or isinstance(item[0], bool)
                or isinstance(item[1], bool)
            ):
                raise ValidationError(
                    "Each cut_wires entry must be a (qubit, op_index) pair or qubit int."
                )
            q = integer(item[0], "cut qubit")
            op_idx = integer(item[1], "cut op_index")
            if q >= n:
                raise ValidationError(f"Cut qubit {q} out of range [0, {n}).")
            if not 0 < op_idx < m:
                raise ValidationError(f"Cut op_index {op_idx} must satisfy 0 < op_index < {m}.")
            # Find the last op on q strictly before op_idx and first op on q at/after op_idx
            prev_op = max(
                (
                    i
                    for i in range(op_idx)
                    if circuit.operations[i].name != "barrier" and q in circuit.operations[i].qubits
                ),
                default=None,
            )
            next_op = min(
                (
                    i
                    for i in range(op_idx, m)
                    if circuit.operations[i].name != "barrier" and q in circuit.operations[i].qubits
                ),
                default=None,
            )
            if prev_op is None or next_op is None:
                raise ValidationError(
                    f"No wire segment on qubit {q} crosses operation index {op_idx}."
                )
            cut_edges_set.add((q, prev_op, next_op))

    # Build undirected graph of operations with cut_edges_set removed
    adj: list[list[int]] = [[] for _ in range(m)]
    for q in range(n):
        q_ops = [
            i for i, op in enumerate(circuit.operations) if op.name != "barrier" and q in op.qubits
        ]
        for a, b in zip(q_ops, q_ops[1:], strict=False):
            if (q, a, b) not in cut_edges_set:
                adj[a].append(b)
                adj[b].append(a)

    visited = [False] * m
    components: list[tuple[int, ...]] = []
    for start in range(m):
        if not visited[start]:
            comp = []
            dq = deque([start])
            visited[start] = True
            while dq:
                u = dq.popleft()
                comp.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        dq.append(v)
            components.append(tuple(sorted(comp)))

    if len(components) < 2:
        raise ValidationError(
            "Specified cut_wires do not disconnect the circuit into multiple subcircuits."
        )
    return tuple(components)


def _validate_wire_partitions(circuit: Circuit, partitions: Any) -> tuple[tuple[int, ...], ...]:
    if isinstance(partitions, (str, bytes)):
        raise ValidationError("partitions must be a sequence of operation-index sequences.")
    try:
        raw_parts = list(partitions)
    except TypeError as exc:
        raise ValidationError("partitions must be an iterable.") from exc
    if len(raw_parts) < 2:
        raise ValidationError("Wire cutting requires at least 2 partitions.")

    m = len(circuit.operations)
    seen: set[int] = set()
    cleaned: list[tuple[int, ...]] = []
    for part in raw_parts:
        if isinstance(part, (str, bytes)):
            raise ValidationError("Each partition must be a sequence of operation indices.")
        try:
            indices = tuple(sorted(integer(i, "operation index") for i in part))
        except TypeError as exc:
            raise ValidationError(
                "Each partition must be an iterable of operation indices."
            ) from exc
        if not indices:
            raise ValidationError("Partitions cannot be empty.")
        for idx in indices:
            if idx >= m:
                raise ValidationError(f"Operation index {idx} out of range [0, {m}).")
            if idx in seen:
                raise ValidationError(f"Duplicate operation index {idx} in partitions.")
            seen.add(idx)
        cleaned.append(indices)

    if len(seen) != m:
        missing = sorted(set(range(m)) - seen)
        raise ValidationError(f"Partitions must cover all operations; missing {missing}.")
    return tuple(cleaned)


def _build_wire_subcircuit(
    original: Circuit,
    part_id: int,
    segments: tuple[_WireSegment, ...],
    op_indices: tuple[int, ...],
    prep_states: dict[int, str],
) -> Circuit:
    """Build an OpenQML Circuit for one partition with given incoming state preparations."""
    seg_by_op: dict[tuple[int, int], int] = {}
    for seg in segments:
        for op_idx in seg.op_indices:
            seg_by_op[(op_idx, seg.global_qubit)] = seg.local_qubit

    num_local = len(segments)
    ops: list[Operation] = []
    for seg in segments:
        if seg.incoming_cut is not None:
            label = prep_states.get(seg.incoming_cut, "0")
            ops.extend(_prepend_state_prep(original, seg.local_qubit, label))

    for op_idx in op_indices:
        orig_op = original.operations[op_idx]
        if orig_op.name == "barrier":
            continue
        local_qubits = tuple(seg_by_op[(op_idx, q)] for q in orig_op.qubits)
        ops.append(
            Operation(
                name=orig_op.name,
                qubits=local_qubits,
                params=orig_op.params,
                clbits=orig_op.clbits,
                matrix=orig_op.matrix,
                kraus=orig_op.kraus,
            )
        )

    return Circuit(num_local, ops)


# Gate Cutting Helpers (Mitarai-Fujii 2021)


def _validate_qubit_partitions(circuit: Circuit, partitions: Any) -> tuple[tuple[int, ...], ...]:
    if isinstance(partitions, (str, bytes)):
        raise ValidationError("partitions must be a sequence of qubit-index sequences.")
    try:
        raw_parts = list(partitions)
    except TypeError as exc:
        raise ValidationError("partitions must be an iterable.") from exc
    if len(raw_parts) < 2:
        raise ValidationError("Gate cutting requires at least 2 qubit partitions.")

    n = circuit.num_qubits
    seen: set[int] = set()
    cleaned: list[tuple[int, ...]] = []
    for part in raw_parts:
        if isinstance(part, (str, bytes)):
            raise ValidationError("Each qubit partition must be a sequence of integers.")
        try:
            qubits = tuple(sorted(integer(q, "qubit") for q in part))
        except TypeError as exc:
            raise ValidationError("Each qubit partition must be an iterable of integers.") from exc
        if not qubits:
            raise ValidationError("Qubit partitions cannot be empty.")
        for q in qubits:
            if q >= n:
                raise ValidationError(f"Qubit {q} out of range [0, {n}).")
            if q in seen:
                raise ValidationError(f"Duplicate qubit {q} in partitions.")
            seen.add(q)
        cleaned.append(qubits)

    if len(seen) != n:
        missing = sorted(set(range(n)) - seen)
        raise ValidationError(f"Partitions must cover all qubits; missing {missing}.")
    return tuple(cleaned)


def _auto_bisect_qubits_for_gate_cut(circuit: Circuit) -> tuple[tuple[int, ...], ...]:
    """Bisect qubits into two balanced partitions minimizing cross-partition two-qubit gates."""
    n = circuit.num_qubits
    weights: dict[tuple[int, int], int] = {}
    for op in circuit.operations:
        if len(op.qubits) >= 2:
            for i in range(len(op.qubits)):
                for j in range(i + 1, len(op.qubits)):
                    a, b = sorted((op.qubits[i], op.qubits[j]))
                    weights[(a, b)] = weights.get((a, b), 0) + 1

    half = n // 2
    if n <= 14:
        best_cost = None
        best_part = None
        all_qubits = set(range(n))
        for subset in itertools.combinations(range(n), half):
            s0 = set(subset)
            cost = sum(w for (a, b), w in weights.items() if (a in s0) != (b in s0))
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_part = (tuple(sorted(s0)), tuple(sorted(all_qubits - s0)))
        return best_part

    # Greedy + Kernighan-Lin for larger n
    s0 = set(range(half))
    s1 = set(range(half, n))
    improved = True
    while improved:
        improved = False
        best_gain = 0
        best_pair = None
        for a in list(s0):
            for b in list(s1):
                gain = 0
                for q in s0 - {a}:
                    gain -= weights.get(tuple(sorted((a, q))), 0)
                    gain += weights.get(tuple(sorted((b, q))), 0)
                for q in s1 - {b}:
                    gain += weights.get(tuple(sorted((a, q))), 0)
                    gain -= weights.get(tuple(sorted((b, q))), 0)
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (a, b)
        if best_pair is not None:
            a, b = best_pair
            s0.remove(a)
            s0.add(b)
            s1.remove(b)
            s1.add(a)
            improved = True
    return (tuple(sorted(s0)), tuple(sorted(s1)))


def _gate_cut_decomposition(
    op: Operation,
) -> tuple[tuple[float, tuple[str, ...], tuple[str, ...]], ...]:
    """Return Mitarai-Fujii (2021) 6-term decomposition for cx, cz, or rzz.

    Each item is (weight, ops_on_qubit_0, ops_on_qubit_1), where ops are gate names
    or 'PZ_diff' / 'PX_diff' or 'rz_pos_half_pi' / 'rz_neg_half_pi'.
    """
    if op.name == "cz":
        return (
            (0.5, ("s",), ("s",)),
            (0.5, ("sdg",), ("sdg",)),
            (0.5, ("id",), ("PZ_diff",)),
            (-0.5, ("z",), ("PZ_diff",)),
            (0.5, ("PZ_diff",), ("id",)),
            (-0.5, ("PZ_diff",), ("z",)),
        )
    if op.name == "cx":
        return (
            (0.5, ("s",), ("h", "s", "h")),
            (0.5, ("sdg",), ("h", "sdg", "h")),
            (0.5, ("id",), ("PX_diff",)),
            (-0.5, ("z",), ("PX_diff",)),
            (0.5, ("PZ_diff",), ("id",)),
            (-0.5, ("PZ_diff",), ("x",)),
        )
    if op.name == "rzz":
        expr = op.params[0]
        if expr.parameters:
            raise ValidationError(
                "Gate cutting of rzz requires a bound numeric angle; "
                f"got symbolic parameters {expr.parameters}."
            )
        theta = float(expr.evaluate({}))
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return (
            (c * c, ("id",), ("id",)),
            (s * s, ("z",), ("z",)),
            (-s * c, ("rz_neg_half_pi",), ("PZ_diff",)),
            (s * c, ("rz_pos_half_pi",), ("PZ_diff",)),
            (-s * c, ("PZ_diff",), ("rz_neg_half_pi",)),
            (s * c, ("PZ_diff",), ("rz_pos_half_pi",)),
        )
    raise ValidationError(f"Gate cutting does not support {op.name!r} gates.")


def _emit_local_cut_ops(
    tokens: tuple[str, ...],
    local_qubit: int,
    next_clbit: int,
    ops_out: list[Operation],
    measure_signs_out: list[int],
) -> int:
    """Append local operations for one side of a gate-cut term; return updated clbit index."""
    for tok in tokens:
        if tok == "id":
            continue
        elif tok == "rz_pos_half_pi":
            ops_out.append(Operation("rz", (local_qubit,), params=(math.pi / 2.0,)))
        elif tok == "rz_neg_half_pi":
            ops_out.append(Operation("rz", (local_qubit,), params=(-math.pi / 2.0,)))
        elif tok == "PZ_diff":
            ops_out.append(Operation("measure", (local_qubit,), clbits=(next_clbit,)))
            measure_signs_out.append(next_clbit)
            next_clbit += 1
        elif tok == "PX_diff":
            ops_out.append(Operation("h", (local_qubit,)))
            ops_out.append(Operation("measure", (local_qubit,), clbits=(next_clbit,)))
            measure_signs_out.append(next_clbit)
            ops_out.append(Operation("h", (local_qubit,)))
            next_clbit += 1
        else:
            ops_out.append(Operation(tok, (local_qubit,)))
    return next_clbit


# Public CircuitCutter API


class CircuitCutter:
    """Decompose OpenQML circuits via Wire Cutting or Gate Cutting and reconstruct expectations."""

    def __init__(self, *, max_cuts: int | None = None):
        if max_cuts is not None:
            integer(max_cuts, "max_cuts", 1)
        self.max_cuts = max_cuts

    def cut(
        self,
        circuit: Circuit,
        *,
        method: str = "wire",
        cut_wires: Any = None,
        partitions: Any = None,
    ) -> CutPlan:
        """Cut ``circuit`` using either ``'wire'`` (Peng/CutQC) or ``'gate'`` (Mitarai-Fujii)."""
        if not isinstance(method, str) or method not in {"wire", "gate"}:
            raise ValidationError(f"method must be 'wire' or 'gate'; got {method!r}.")
        if method == "wire":
            return self.cut_wires(circuit, cut_wires=cut_wires, partitions=partitions)
        if cut_wires is not None:
            raise ValidationError("cut_wires is only valid when method='wire'.")
        return self.cut_gates(circuit, partitions=partitions)

    def cut_wires(
        self,
        circuit: Circuit,
        *,
        cut_wires: Any = None,
        partitions: Any = None,
    ) -> CutPlan:
        """Partition a circuit via Peng et al. (2020) / CutQC wire cutting."""
        _validate_unitary_circuit(circuit)

        if partitions is not None:
            op_partitions = _validate_wire_partitions(circuit, partitions)
        elif cut_wires is not None:
            op_partitions = _partitions_from_cut_wires(circuit, cut_wires)
        else:
            op_partitions = _auto_bisect_wire_cut(circuit)

        wire_data = _build_wire_partition_data(circuit, op_partitions)
        if not wire_data.cut_edges:
            # Disconnected partitions with 0 cuts is valid, but check qubit reduction
            pass
        if self.max_cuts is not None and len(wire_data.cut_edges) > self.max_cuts:
            raise ValidationError(
                f"Wire cut count {len(wire_data.cut_edges)} exceeds max_cuts={self.max_cuts}."
            )

        subcircuits: list[SubcircuitSpec] = []
        for p_id, segs in enumerate(wire_data.partition_segments):
            if not segs:
                raise ValidationError(f"Partition {p_id} has no active qubits.")
            circ = _build_wire_subcircuit(circuit, p_id, segs, wire_data.partition_ops[p_id], {})
            qmap = {seg.global_qubit: seg.local_qubit for seg in segs}
            local_to_global = {seg.local_qubit: seg.global_qubit for seg in segs}
            in_cuts = tuple(seg.local_qubit for seg in segs if seg.incoming_cut is not None)
            out_cuts = tuple(seg.local_qubit for seg in segs if seg.outgoing_cut is not None)
            final_q = {
                q: seg.local_qubit
                for q, seg in wire_data.final_segment_by_qubit.items()
                if seg.partition_id == p_id
            }
            subcircuits.append(
                SubcircuitSpec(
                    subcircuit_id=p_id,
                    circuit=circ,
                    qubit_map=qmap,
                    input_cut_wires=in_cuts,
                    output_cut_wires=out_cuts,
                    final_qubits=final_q,
                    local_to_global=local_to_global,
                )
            )

        num_cuts = len(wire_data.cut_edges)
        if num_cuts == 0:
            coeffs: tuple[float, ...] = (1.0,)
        else:
            # 8^num_cuts terms, each with |coeff| = 0.5^num_cuts
            coeffs = tuple(
                math.prod(term[2] for term in combo)
                for combo in itertools.product(_WIRE_CUT_TERMS, repeat=num_cuts)
            )
        gamma = float(sum(abs(c) for c in coeffs))
        gamma_sq = gamma * gamma

        return CutPlan(
            method="wire",
            original_circuit=circuit,
            subcircuits=tuple(subcircuits),
            cut_wires=tuple((e.global_qubit, e.op_index) for e in wire_data.cut_edges),
            partitions=op_partitions,
            coeffs=coeffs,
            gamma=gamma,
            gamma_squared=gamma_sq,
            _wire_data=wire_data,
        )

    def cut_gates(
        self,
        circuit: Circuit,
        *,
        partitions: Any = None,
    ) -> CutPlan:
        """Partition a circuit via Mitarai-Fujii (2021) two-qubit gate cutting."""
        _validate_unitary_circuit(circuit)

        if partitions is None:
            qubit_partitions = _auto_bisect_qubits_for_gate_cut(circuit)
        else:
            qubit_partitions = _validate_qubit_partitions(circuit, partitions)

        q_to_part: dict[int, int] = {}
        q_to_local: dict[int, int] = {}
        for p_id, q_tuple in enumerate(qubit_partitions):
            for local_idx, g_q in enumerate(q_tuple):
                q_to_part[g_q] = p_id
                q_to_local[g_q] = local_idx

        cut_gate_indices: list[int] = []
        cut_decomps: list[tuple[tuple[float, tuple[str, ...], tuple[str, ...]], ...]] = []
        for op_idx, op in enumerate(circuit.operations):
            if op.name == "barrier":
                continue
            parts_touched = {q_to_part[q] for q in op.qubits}
            if len(parts_touched) > 1:
                if len(op.qubits) != 2 or op.name not in _CUTTABLE_TWO_QUBIT_GATES:
                    raise ValidationError(
                        f"Cross-partition gate {op.name!r} at index {op_idx} cannot be cut; "
                        f"supported gates are {sorted(_CUTTABLE_TWO_QUBIT_GATES)}."
                    )
                cut_gate_indices.append(op_idx)
                cut_decomps.append(_gate_cut_decomposition(op))

        if self.max_cuts is not None and len(cut_gate_indices) > self.max_cuts:
            raise ValidationError(
                f"Gate cut count {len(cut_gate_indices)} exceeds max_cuts={self.max_cuts}."
            )

        cut_lookup = {op_idx: k for k, op_idx in enumerate(cut_gate_indices)}

        # Enumerate quasi-probability terms
        term_combos = [()] if not cut_decomps else list(itertools.product(*cut_decomps))
        gate_terms: list[_GateCutTerm] = []
        coeffs: list[float] = []

        for term_id, combo in enumerate(term_combos):
            coeff = 1.0
            for item in combo:
                coeff *= item[0]
            coeffs.append(float(coeff))

            num_parts = len(qubit_partitions)
            part_ops: list[list[Operation]] = [[] for _ in range(num_parts)]
            part_clbits: list[int] = [0] * num_parts
            part_signs: list[list[int]] = [[] for _ in range(num_parts)]

            for op_idx, op in enumerate(circuit.operations):
                if op_idx in cut_lookup:
                    k = cut_lookup[op_idx]
                    _, ops_0, ops_1 = combo[k]
                    q0, q1 = op.qubits
                    p0, p1 = q_to_part[q0], q_to_part[q1]
                    part_clbits[p0] = _emit_local_cut_ops(
                        ops_0, q_to_local[q0], part_clbits[p0], part_ops[p0], part_signs[p0]
                    )
                    part_clbits[p1] = _emit_local_cut_ops(
                        ops_1, q_to_local[q1], part_clbits[p1], part_ops[p1], part_signs[p1]
                    )
                elif op.name == "barrier":
                    by_part: dict[int, list[int]] = {}
                    for q in op.qubits:
                        by_part.setdefault(q_to_part[q], []).append(q_to_local[q])
                    for p_id, lqs in by_part.items():
                        part_ops[p_id].append(Operation(name="barrier", qubits=tuple(lqs)))
                else:
                    p_id = q_to_part[op.qubits[0]]
                    local_qubits = tuple(q_to_local[q] for q in op.qubits)
                    part_ops[p_id].append(
                        Operation(
                            name=op.name,
                            qubits=local_qubits,
                            params=op.params,
                            clbits=op.clbits,
                            matrix=op.matrix,
                            kraus=op.kraus,
                        )
                    )

            specs = []
            for p_id, q_tuple in enumerate(qubit_partitions):
                sub_circ = Circuit(len(q_tuple), part_ops[p_id], num_clbits=part_clbits[p_id])
                qmap = {g_q: q_to_local[g_q] for g_q in q_tuple}
                local_to_global = {q_to_local[g_q]: g_q for g_q in q_tuple}
                specs.append(
                    SubcircuitSpec(
                        subcircuit_id=p_id,
                        circuit=sub_circ,
                        qubit_map=qmap,
                        final_qubits=qmap,
                        measure_signs=tuple(part_signs[p_id]),
                        local_to_global=local_to_global,
                    )
                )
            gate_terms.append(
                _GateCutTerm(term_id=term_id, coeff=float(coeff), subcircuits=tuple(specs))
            )

        gamma = float(sum(abs(c) for c in coeffs))
        gamma_sq = gamma * gamma

        return CutPlan(
            method="gate",
            original_circuit=circuit,
            subcircuits=gate_terms[0].subcircuits,
            cut_gates=tuple(cut_gate_indices),
            partitions=qubit_partitions,
            coeffs=tuple(coeffs),
            gamma=gamma,
            gamma_squared=gamma_sq,
            _gate_terms=tuple(gate_terms),
        )

    def execute_and_reconstruct(
        self,
        cut_plan: CutPlan,
        observable: Any,
        bindings: dict[str, Any] | None = None,
    ) -> CircuitCutResult:
        """Execute cut subcircuits and classically reconstruct the target expectation value."""
        if not isinstance(cut_plan, CutPlan):
            raise ValidationError(
                f"cut_plan must be a CutPlan instance; got {type(cut_plan).__name__}."
            )
        if bindings is not None:
            _require_mapping(bindings)

        pauli_terms = _validate_observable(observable, cut_plan.original_circuit.num_qubits)

        if cut_plan.method == "wire":
            expectation_val = self._reconstruct_wire(cut_plan, pauli_terms, bindings)
            num_terms = len(cut_plan.coeffs)
        elif cut_plan.method == "gate":
            expectation_val = self._reconstruct_gate(cut_plan, pauli_terms, bindings)
            num_terms = len(cut_plan._gate_terms)
        else:
            raise ValidationError(f"Unknown cut_plan method: {cut_plan.method!r}.")

        return CircuitCutResult(
            expectation=float(expectation_val),
            method=cut_plan.method,
            num_subcircuits=len(cut_plan.subcircuits),
            num_terms=num_terms,
            max_subcircuit_qubits=cut_plan.max_subcircuit_qubits,
            original_num_qubits=cut_plan.original_circuit.num_qubits,
            gamma=cut_plan.gamma,
            gamma_squared=cut_plan.gamma_squared,
            coeffs=cut_plan.coeffs,
        )

    def _reconstruct_wire(
        self,
        cut_plan: CutPlan,
        pauli_terms: tuple[PauliString, ...],
        bindings: dict[str, Any] | None,
    ) -> float:
        wire_data = cut_plan._wire_data
        if wire_data is None:
            raise ValidationError("CutPlan is missing wire-cutting structural metadata.")

        num_parts = len(wire_data.partition_ops)
        num_cuts = len(wire_data.cut_edges)

        # Group incoming & outgoing cuts by partition
        part_in_cuts: list[list[_WireCutEdge]] = [[] for _ in range(num_parts)]
        part_out_cuts: list[list[_WireCutEdge]] = [[] for _ in range(num_parts)]
        for edge in wire_data.cut_edges:
            part_out_cuts[edge.upstream_partition].append(edge)
            part_in_cuts[edge.downstream_partition].append(edge)

        total_expectation = 0.0

        for p_term in pauli_terms:
            word = p_term.paulis
            term_coeff = float(p_term.coefficient)

            # Idle qubits stay in |0>: <0|I|0>=1, <0|Z|0>=1, <0|X|0>=0, <0|Y|0>=0
            idle_factor = 1.0
            for q in wire_data.idle_qubits:
                if word[q] in {"X", "Y"}:
                    idle_factor = 0.0
                    break
            if idle_factor == 0.0:
                continue

            # Precompute base Pauli string for each partition's final qubits
            part_base_pauli: list[list[str]] = []
            for p_id, segs in enumerate(wire_data.partition_segments):
                chars = ["I"] * len(segs)
                for q, seg in wire_data.final_segment_by_qubit.items():
                    if seg.partition_id == p_id:
                        chars[seg.local_qubit] = word[q]
                part_base_pauli.append(chars)

            # Cache partition evaluations:
            # key = (p_id, tuple(in_prep_states), tuple(out_paulis)) -> float
            eval_cache: dict[tuple[int, tuple[str, ...], tuple[str, ...]], float] = {}

            for p_id in range(num_parts):
                in_edges = part_in_cuts[p_id]
                out_edges = part_out_cuts[p_id]
                in_combos = (
                    [()]
                    if not in_edges
                    else list(itertools.product(_PREP_STATES, repeat=len(in_edges)))
                )
                out_combos = (
                    [()]
                    if not out_edges
                    else list(itertools.product(("I", "X", "Y", "Z"), repeat=len(out_edges)))
                )

                # Build all PauliString observables for this partition
                obs_list: list[PauliString] = []
                for out_paulis in out_combos:
                    chars = list(part_base_pauli[p_id])
                    for edge, p_label in zip(out_edges, out_paulis, strict=False):
                        chars[edge.upstream_local_qubit] = p_label
                    obs_list.append(PauliString("".join(chars)))

                for in_states in in_combos:
                    prep_map = {
                        edge.cut_id: state_lbl
                        for edge, state_lbl in zip(in_edges, in_states, strict=False)
                    }
                    circ = _build_wire_subcircuit(
                        cut_plan.original_circuit,
                        p_id,
                        wire_data.partition_segments[p_id],
                        wire_data.partition_ops[p_id],
                        prep_map,
                    )
                    # Filter bindings to parameters present in this subcircuit
                    sub_bindings = (
                        {k: v for k, v in bindings.items() if k in circ.parameters}
                        if bindings is not None
                        else None
                    )
                    vals = dense.expectations(circ, obs_list, bindings=sub_bindings)
                    for out_paulis, val in zip(out_combos, vals, strict=False):
                        eval_cache[(p_id, in_states, out_paulis)] = float(val)

            # Sum over all 8^num_cuts wire-cut terms
            if num_cuts == 0:
                prod_val = 1.0
                for p_id in range(num_parts):
                    prod_val *= eval_cache[(p_id, (), ())]
                total_expectation += term_coeff * idle_factor * prod_val
            else:
                term_sum = 0.0
                for combo in itertools.product(_WIRE_CUT_TERMS, repeat=num_cuts):
                    weight = 1.0
                    cut_pauli = {}
                    cut_state = {}
                    for edge, (p_lbl, s_lbl, w) in zip(wire_data.cut_edges, combo, strict=False):
                        weight *= w
                        cut_pauli[edge.cut_id] = p_lbl
                        cut_state[edge.cut_id] = s_lbl

                    prod_val = 1.0
                    for p_id in range(num_parts):
                        in_key = tuple(cut_state[e.cut_id] for e in part_in_cuts[p_id])
                        out_key = tuple(cut_pauli[e.cut_id] for e in part_out_cuts[p_id])
                        prod_val *= eval_cache[(p_id, in_key, out_key)]
                    term_sum += weight * prod_val

                total_expectation += term_coeff * idle_factor * term_sum

        return float(total_expectation)

    def _reconstruct_gate(
        self,
        cut_plan: CutPlan,
        pauli_terms: tuple[PauliString, ...],
        bindings: dict[str, Any] | None,
    ) -> float:
        if not cut_plan._gate_terms:
            raise ValidationError("CutPlan is missing gate-cutting term metadata.")

        total_expectation = 0.0
        for p_term in pauli_terms:
            word = p_term.paulis
            term_coeff = float(p_term.coefficient)

            term_sum = 0.0
            for g_term in cut_plan._gate_terms:
                prod_val = 1.0
                for spec in g_term.subcircuits:
                    chars = ["I"] * spec.num_qubits
                    for g_q, l_q in spec.final_qubits.items():
                        chars[l_q] = word[g_q]
                    local_obs = PauliString("".join(chars))
                    sub_bindings = (
                        {k: v for k, v in bindings.items() if k in spec.circuit.parameters}
                        if bindings is not None
                        else None
                    )
                    val = _evaluate_circuit_with_measure_signs(
                        spec.circuit, local_obs, spec.measure_signs, sub_bindings
                    )
                    prod_val *= val
                term_sum += g_term.coeff * prod_val

            total_expectation += term_coeff * term_sum

        return float(total_expectation)

    def export_subcircuits_qasm(
        self,
        cut_plan: CutPlan,
        *,
        version: int = 3,
    ) -> list[str]:
        """Export subcircuits in ``cut_plan`` to a list of OpenQASM strings."""
        if not isinstance(cut_plan, CutPlan):
            raise ValidationError(
                f"cut_plan must be a CutPlan instance; got {type(cut_plan).__name__}."
            )
        if type(version) is not int or version not in {2, 3}:
            raise ValidationError(f"OpenQASM version must be 2 or 3; got {version!r}.")

        from .conversion import convert

        target_fmt = f"openqasm{version}"
        return [
            convert(spec.circuit, source="ir", target=target_fmt).value
            for spec in cut_plan.subcircuits
        ]


__all__ = [
    "CircuitCutResult",
    "CircuitCutter",
    "CutPlan",
    "SubcircuitSpec",
]
