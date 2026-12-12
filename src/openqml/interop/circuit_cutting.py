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
from functools import lru_cache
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

_WIRE_TERM_WEIGHTS = np.array([t[2] for t in _WIRE_CUT_TERMS], dtype=np.float64)

# Minimal tomographically complete 4-state prep basis {|0>, |1>, |+>, |+i>}
# for wire cutting:
#   1/2 I = 0.5 |0><0| + 0.5 |1><1|
#   1/2 X = -0.5 |0><0| - 0.5 |1><1| + |+><+|
#   1/2 Y = -0.5 |0><0| - 0.5 |1><1| + |+i><+i|
#   1/2 Z = 0.5 |0><0| - 0.5 |1><1|
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_WIRE_PREP_4_STATES = np.array(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [_INV_SQRT2, _INV_SQRT2],
        [_INV_SQRT2, 1j * _INV_SQRT2],
    ],
    dtype=np.complex128,
)
_WIRE_PREP_TO_PAULI = np.array(
    [
        [0.5, 0.5, 0.0, 0.0],
        [-0.5, -0.5, 1.0, 0.0],
        [-0.5, -0.5, 0.0, 1.0],
        [0.5, -0.5, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# Maps flattened 2x2 reduced density matrix (rho_00, rho_01, rho_10, rho_11)
# to (Tr(I rho), Tr(X rho), Tr(Y rho), Tr(Z rho)).
_PAULI_OUT_TRANSFORM = np.array(
    [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 1j, -1j, 0.0],
        [1.0, 0.0, 0.0, -1.0],
    ],
    dtype=np.complex128,
)

# Maximum complex128 elements per batched statevector evolution chunk (~32 MB).
_MAX_BATCH_ELEMENTS = 2_000_000

# Precomputed 2x2 branch matrices for Mitarai-Fujii local gate-cut tokens.
_MAT_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_MAT_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_MAT_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_MAT_S = np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128)
_MAT_SDG = np.array([[1.0, 0.0], [0.0, -1j]], dtype=np.complex128)
_MAT_HSH = 0.5 * np.array([[1.0 + 1j, 1.0 - 1j], [1.0 - 1j, 1.0 + 1j]], dtype=np.complex128)
_MAT_HSDGH = 0.5 * np.array([[1.0 - 1j, 1.0 + 1j], [1.0 + 1j, 1.0 - 1j]], dtype=np.complex128)
_E_NEG_PI4 = complex(math.cos(math.pi / 4.0), -math.sin(math.pi / 4.0))
_E_POS_PI4 = complex(math.cos(math.pi / 4.0), math.sin(math.pi / 4.0))
_MAT_RZ_POS = np.array([[_E_NEG_PI4, 0.0], [0.0, _E_POS_PI4]], dtype=np.complex128)
_MAT_RZ_NEG = np.array([[_E_POS_PI4, 0.0], [0.0, _E_NEG_PI4]], dtype=np.complex128)
_MAT_P0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
_MAT_P1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_MAT_PPLUS = 0.5 * np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.complex128)
_MAT_PMINUS = 0.5 * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.complex128)

_GATE_TOKEN_BRANCHES: dict[tuple[str, ...], tuple[tuple[np.ndarray, float], ...]] = {
    ("id",): ((_MAT_I, 1.0),),
    ("x",): ((_MAT_X, 1.0),),
    ("z",): ((_MAT_Z, 1.0),),
    ("s",): ((_MAT_S, 1.0),),
    ("sdg",): ((_MAT_SDG, 1.0),),
    ("h", "s", "h"): ((_MAT_HSH, 1.0),),
    ("h", "sdg", "h"): ((_MAT_HSDGH, 1.0),),
    ("rz_pos_half_pi",): ((_MAT_RZ_POS, 1.0),),
    ("rz_neg_half_pi",): ((_MAT_RZ_NEG, 1.0),),
    ("PZ_diff",): ((_MAT_P0, 1.0), (_MAT_P1, -1.0)),
    ("PX_diff",): ((_MAT_PPLUS, 1.0), (_MAT_PMINUS, -1.0)),
}


@lru_cache(maxsize=64)
def _build_slot_branch_plan(
    term_tokens: tuple[tuple[str, ...], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate local cut-gate tokens into stacked 2x2 branch matrices and a reduction map."""
    unique_tokens: list[tuple[str, ...]] = []
    token_to_branches: dict[tuple[str, ...], list[tuple[int, float]]] = {}
    matrices: list[np.ndarray] = []

    for tok in term_tokens:
        if tok not in token_to_branches:
            unique_tokens.append(tok)
            branches = _GATE_TOKEN_BRANCHES[tok]
            entries: list[tuple[int, float]] = []
            for mat, sign in branches:
                b_idx = len(matrices)
                matrices.append(mat)
                entries.append((b_idx, sign))
            token_to_branches[tok] = entries

    num_terms = len(term_tokens)
    num_branches = len(matrices)
    branch_mats = np.ascontiguousarray(np.stack(matrices, axis=0), dtype=np.complex128)
    reduction = np.zeros((num_terms, num_branches), dtype=np.float64)
    for t_idx, tok in enumerate(term_tokens):
        for b_idx, sign in token_to_branches[tok]:
            reduction[t_idx, b_idx] = sign
    return branch_mats, reduction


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
class _GatePartitionData:
    """Compact segmented partition representation for batched gate-cut reconstruction."""

    num_parts: int
    part_num_qubits: tuple[int, ...]
    part_final_qubits: tuple[dict[int, int], ...]
    part_params: tuple[frozenset[str], ...]
    part_segments: tuple[tuple[tuple[Operation, ...], ...], ...]
    part_cut_slots: tuple[tuple[tuple[int, int, tuple[tuple[str, ...], ...]], ...], ...]
    cut_weights: tuple[np.ndarray, ...]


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
    _gate_plan: _GatePartitionData | None = field(default=None, repr=False)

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


def _kronecker_coeffs(weight_vectors: list[np.ndarray]) -> tuple[float, ...]:
    """Compute Kronecker product of 1D QPD weight vectors as a flat Python float tuple."""
    if not weight_vectors:
        return (1.0,)
    acc = weight_vectors[0]
    for w in weight_vectors[1:]:
        acc = np.outer(acc, w).ravel()
    return tuple(acc.tolist())


def _evolve_batch_unitary(
    states: np.ndarray,
    operations: tuple[Operation, ...] | list[Operation],
    bindings: dict[str, Any],
    n_qubits: int,
    ops_backend: Any,
) -> np.ndarray:
    """Evolve a batch of statevectors (B, 2^n) through unitary operations with chunking."""
    if not operations:
        return states
    dim = 1 << n_qubits
    batch_size = states.shape[0]
    if batch_size * dim <= _MAX_BATCH_ELEMENTS:
        return dense._evolve_unitary(
            states,
            operations,
            bindings,
            n_qubits,
            ops_backend,
            checkpoint_interval=None,
            fusion=True,
        )
    chunk_size = max(1, _MAX_BATCH_ELEMENTS // dim)
    chunks: list[np.ndarray] = []
    for start in range(0, batch_size, chunk_size):
        chunk = np.ascontiguousarray(states[start : start + chunk_size])
        evolved = dense._evolve_unitary(
            chunk,
            operations,
            bindings,
            n_qubits,
            ops_backend,
            checkpoint_interval=None,
            fusion=True,
        )
        chunks.append(evolved)
    return np.ascontiguousarray(np.concatenate(chunks, axis=0))


def _apply_pauli_string_to_batch(states: np.ndarray, word: str) -> np.ndarray:
    """Apply a Pauli string P to batched statevectors (B, 2^n), returning P|psi_b>."""
    flip, sign = dense._masks(word[::-1])
    if flip == 0 and sign == 0:
        return states
    dim = states.shape[-1]
    idx = np.arange(dim, dtype=np.uint64)
    src = idx ^ np.uint64(flip)
    out = states[:, src] if flip else states
    if sign:
        parity = dense._numpy_parity(src, sign)
        n_y = word.count("Y")
        phase = np.where(parity, -1.0, 1.0)
        if n_y:
            y_phase = (1.0, 1j, -1.0, -1j)[n_y & 3]
            return out * (phase * y_phase)
        return out * phase
    return out


def _apply_slot_branches(
    states: np.ndarray,
    branch_mats: np.ndarray,
    local_qubit: int,
    n_qubits: int,
) -> np.ndarray:
    """Apply (S, 2, 2) branch matrices on local_qubit to (B, 2^n) states -> (B*S, 2^n)."""
    batch_size = states.shape[0]
    num_branches = branch_mats.shape[0]
    left = 1 << local_qubit
    right = 1 << (n_qubits - local_qubit - 1)
    reshaped = states.reshape(batch_size, left, 2, right)
    # Contract branch_mats (S, i, j) with reshaped (B, L, j, R) -> (B, S, L, i, R)
    out = np.einsum("sij,bljr->bslir", branch_mats, reshaped, optimize=False)
    return np.ascontiguousarray(out.reshape(batch_size * num_branches, 1 << n_qubits))


def _contract_axis_matrix(tensor: np.ndarray, matrix: np.ndarray, axis: int) -> np.ndarray:
    """Contract matrix (M, N) with axis of tensor (size N), keeping the result at the same axis."""
    res = np.tensordot(matrix, tensor, axes=([1], [axis]))
    return np.moveaxis(res, 0, axis)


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


def _prepare_wire_cost_arrays(
    circuit: Circuit,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute CSR-like wire-edge arrays for vectorized partition cost scoring."""
    n = circuit.num_qubits
    non_barrier: list[int] = []
    q_ops: list[list[int]] = [[] for _ in range(n)]
    for op_idx, op in enumerate(circuit.operations):
        if op.name == "barrier":
            continue
        non_barrier.append(op_idx)
        for q in op.qubits:
            q_ops[q].append(op_idx)

    first_ops: list[int] = []
    edge_u: list[int] = []
    edge_v: list[int] = []
    for ops_on_q in q_ops:
        if ops_on_q:
            first_ops.append(ops_on_q[0])
            for idx in range(len(ops_on_q) - 1):
                edge_u.append(ops_on_q[idx])
                edge_v.append(ops_on_q[idx + 1])

    return (
        np.asarray(non_barrier, dtype=np.int32),
        np.asarray(first_ops, dtype=np.int32),
        np.asarray(edge_u, dtype=np.int32),
        np.asarray(edge_v, dtype=np.int32),
    )


def _score_wire_assignments_batch(
    assigns: np.ndarray,
    n_qubits: int,
    non_barrier: np.ndarray,
    first_ops: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
) -> tuple[tuple[int, int, int], np.ndarray] | None:
    """Vectorized scoring of (B, m) binary partition assignments; returns best (score, assign)."""
    if assigns.shape[0] == 0:
        return None
    num_nb = non_barrier.size
    counts_1 = assigns[:, non_barrier].sum(axis=1, dtype=np.int32)
    counts_0 = num_nb - counts_1

    if edge_u.size:
        v_side = assigns[:, edge_v]
        diff = assigns[:, edge_u] != v_side
        num_cuts = diff.sum(axis=1, dtype=np.int32)
        cut_to_1 = (diff & (v_side == 1)).sum(axis=1, dtype=np.int32)
        cut_to_0 = num_cuts - cut_to_1
    else:
        num_cuts = np.zeros(assigns.shape[0], dtype=np.int32)
        cut_to_1 = np.zeros(assigns.shape[0], dtype=np.int32)
        cut_to_0 = np.zeros(assigns.shape[0], dtype=np.int32)

    if first_ops.size:
        f1 = assigns[:, first_ops].sum(axis=1, dtype=np.int32)
        f0 = first_ops.size - f1
    else:
        f1 = np.zeros(assigns.shape[0], dtype=np.int32)
        f0 = np.zeros(assigns.shape[0], dtype=np.int32)

    local_q0 = f0 + cut_to_0
    local_q1 = f1 + cut_to_1
    max_q = np.maximum(local_q0, local_q1)

    valid = (counts_0 > 0) & (counts_1 > 0) & (local_q0 > 0) & (local_q1 > 0) & (max_q < n_qubits)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return None

    size_diff = np.abs(counts_0[valid_idx] - counts_1[valid_idx])
    nc_v = num_cuts[valid_idx]
    mq_v = max_q[valid_idx]
    # Lexicographic minimum of (num_cuts, max_q, size_diff)
    stride_diff = num_nb + 1
    stride_q = (n_qubits + 1) * stride_diff
    composite = (
        nc_v.astype(np.int64) * stride_q
        + mq_v.astype(np.int64) * stride_diff
        + size_diff.astype(np.int64)
    )
    best_rel = int(np.argmin(composite))
    best_i = int(valid_idx[best_rel])
    best_score = (int(nc_v[best_rel]), int(mq_v[best_rel]), int(size_diff[best_rel]))
    return best_score, assigns[best_i].copy()


def _evaluate_wire_partition_cost(
    circuit: Circuit, op_to_part: list[int]
) -> tuple[int, int, int] | None:
    """Return (num_cuts, max_qubits, size_diff) or None if any partition is empty or >= n qubits."""
    non_barrier, first_ops, edge_u, edge_v = _prepare_wire_cost_arrays(circuit)
    assign_arr = np.asarray(op_to_part, dtype=np.uint8).reshape(1, -1)
    res = _score_wire_assignments_batch(
        assign_arr, circuit.num_qubits, non_barrier, first_ops, edge_u, edge_v
    )
    return None if res is None else res[0]


def _auto_bisect_wire_cut(circuit: Circuit) -> tuple[tuple[int, ...], ...]:
    """Find a bisection of circuit operations minimizing cut wires with max_qubits < n."""
    n = circuit.num_qubits
    m = len(circuit.operations)
    non_barrier, first_ops, edge_u, edge_v = _prepare_wire_cost_arrays(circuit)
    if non_barrier.size < 2:
        raise ValidationError("Automatic wire cutting requires at least 2 operations to bisect.")

    best_score: tuple[int, int, int] | None = None
    best_assign: np.ndarray | None = None

    def consider_batch(assigns: np.ndarray) -> None:
        nonlocal best_score, best_assign
        res = _score_wire_assignments_batch(assigns, n, non_barrier, first_ops, edge_u, edge_v)
        if res is not None and (best_score is None or res[0] < best_score):
            best_score, best_assign = res

    # 1. Check all temporal bisections (acyclic P0 -> P1) in one vectorized pass
    if m > 1:
        idx_row = np.arange(m, dtype=np.int32)[None, :]
        cuts_col = np.arange(1, m, dtype=np.int32)[:, None]
        temporal = (idx_row >= cuts_col).astype(np.uint8)
        consider_batch(temporal)

    # 2. Check qubit-component / balanced qubit-guided bisections using bitmask adjacency
    adj_mask = [0] * n
    for op in circuit.operations:
        if op.name == "barrier" or len(op.qubits) < 2:
            continue
        op_mask = 0
        for q in op.qubits:
            op_mask |= 1 << q
        for q in op.qubits:
            adj_mask[q] |= op_mask ^ (1 << q)

    visited_mask = 0
    components: list[list[int]] = []
    for q in range(n):
        if not (visited_mask & (1 << q)):
            comp: list[int] = []
            dq = deque([q])
            visited_mask |= 1 << q
            while dq:
                u = dq.popleft()
                comp.append(u)
                nbrs = adj_mask[u] & ~visited_mask
                while nbrs:
                    lsb = nbrs & -nbrs
                    v = lsb.bit_length() - 1
                    visited_mask |= lsb
                    dq.append(v)
                    nbrs ^= lsb
            components.append(comp)

    if len(components) >= 2:
        q_part = [0] * n
        c0, c1 = 0, 0
        for comp in sorted(components, key=len, reverse=True):
            target = 0 if c0 <= c1 else 1
            for q in comp:
                q_part[q] = target
            if target == 0:
                c0 += len(comp)
            else:
                c1 += len(comp)
        assign = np.array(
            [q_part[op.qubits[0]] if op.qubits else 0 for op in circuit.operations],
            dtype=np.uint8,
        ).reshape(1, m)
        consider_batch(assign)
    else:
        # BFS-based qubit bisections evaluated together in one vectorized pass
        half = n // 2
        bfs_assigns = np.empty((n, m), dtype=np.uint8)
        for start_q in range(n):
            order: list[int] = []
            seen_mask = 1 << start_q
            dq = deque([start_q])
            while dq:
                u = dq.popleft()
                order.append(u)
                nbrs = adj_mask[u] & ~seen_mask
                while nbrs:
                    lsb = nbrs & -nbrs
                    v = lsb.bit_length() - 1
                    seen_mask |= lsb
                    dq.append(v)
                    nbrs ^= lsb
            q_side = [0] * n
            for idx_o, q in enumerate(order):
                if idx_o >= half:
                    q_side[q] = 1
            row = bfs_assigns[start_q]
            for op_i, op in enumerate(circuit.operations):
                n0 = 0
                n1 = 0
                for q in op.qubits:
                    if q_side[q] == 0:
                        n0 += 1
                    else:
                        n1 += 1
                row[op_i] = 0 if n0 >= n1 else 1
        consider_batch(bfs_assigns)

    # 3. Vectorized local 1-op move refinement on best_assign
    if best_assign is not None and best_score is not None:
        nb_list = non_barrier
        k_nb = nb_list.size
        flip_eye = np.zeros((k_nb, m), dtype=np.uint8)
        flip_eye[np.arange(k_nb), nb_list] = 1
        while True:
            trials = best_assign[None, :] ^ flip_eye
            res = _score_wire_assignments_batch(trials, n, non_barrier, first_ops, edge_u, edge_v)
            if res is not None and res[0] < best_score:
                best_score, best_assign = res
            else:
                break

    if best_assign is None:
        raise ValidationError(
            f"Unable to automatically bisect circuit into subcircuits with fewer than {n} qubits."
        )

    assign_list = best_assign.tolist()
    p0 = tuple(i for i, p in enumerate(assign_list) if p == 0)
    p1 = tuple(i for i, p in enumerate(assign_list) if p == 1)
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
    q_ops_all: list[list[int]] = [[] for _ in range(n)]
    for i, op in enumerate(circuit.operations):
        if op.name == "barrier":
            continue
        for q in op.qubits:
            q_ops_all[q].append(i)
    for q in range(n):
        q_ops = q_ops_all[q]
        for a, b in zip(q_ops, q_ops[1:], strict=False):
            if (q, a, b) not in cut_edges_set:
                adj[a].append(b)
                adj[b].append(a)

    barrier_indices = [i for i, op in enumerate(circuit.operations) if op.name == "barrier"]
    visited = [op.name == "barrier" for op in circuit.operations]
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
    if barrier_indices:
        components[0] = tuple(sorted(components[0] + tuple(barrier_indices)))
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


@lru_cache(maxsize=32)
def _balanced_bisection_masks(n: int) -> np.ndarray:
    """Return bitmasks of size-floor(n/2) subsets of range(n) (halved by symmetry if n is even)."""
    half = n // 2
    if n % 2 == 0:
        # Fix qubit 0 in s0 to break complement symmetry without changing the minimum
        masks = [
            1 | sum(1 << q for q in comb)
            for comb in itertools.combinations(range(1, n), half - 1)
        ]
    else:
        masks = [sum(1 << q for q in comb) for comb in itertools.combinations(range(n), half)]
    return np.asarray(masks, dtype=np.uint32)


def _auto_bisect_qubits_for_gate_cut(circuit: Circuit) -> tuple[tuple[int, ...], ...]:
    """Bisect qubits into two balanced partitions minimizing cross-partition two-qubit gates."""
    n = circuit.num_qubits
    weights: dict[tuple[int, int], int] = {}
    for op in circuit.operations:
        if len(op.qubits) >= 2:
            for i in range(len(op.qubits)):
                for j in range(i + 1, len(op.qubits)):
                    a, b = op.qubits[i], op.qubits[j]
                    if a > b:
                        a, b = b, a
                    weights[(a, b)] = weights.get((a, b), 0) + 1

    half = n // 2
    if n <= 14:
        masks = _balanced_bisection_masks(n)
        costs = np.zeros(masks.shape[0], dtype=np.int64)
        for (a, b), w in weights.items():
            costs += (((masks >> a) ^ (masks >> b)) & 1) * w
        best_mask = int(masks[int(np.argmin(costs))])
        p0 = tuple(q for q in range(n) if best_mask & (1 << q))
        p1 = tuple(q for q in range(n) if not (best_mask & (1 << q)))
        return (p0, p1)

    # Vectorized Kernighan-Lin refinement for n > 14
    W = np.zeros((n, n), dtype=np.int64)
    for (a, b), w in weights.items():
        W[a, b] = w
        W[b, a] = w

    side = np.zeros(n, dtype=np.int8)
    side[half:] = 1
    while True:
        # D[i] = external_cost(i) - internal_cost(i)
        sign_vec = 1 - 2 * side  # +1 for side 0, -1 for side 1
        signed_sum = W @ sign_vec
        D = np.where(side == 0, -signed_sum, signed_sum)
        idx0 = np.flatnonzero(side == 0)
        idx1 = np.flatnonzero(side == 1)
        gain_mat = D[idx0][:, None] + D[idx1][None, :] - 2 * W[np.ix_(idx0, idx1)]
        flat_best = int(np.argmax(gain_mat))
        r, c = divmod(flat_best, idx1.size)
        if gain_mat[r, c] > 0:
            side[idx0[r]] = 1
            side[idx1[c]] = 0
        else:
            break

    p0 = tuple(int(q) for q in np.flatnonzero(side == 0))
    p1 = tuple(int(q) for q in np.flatnonzero(side == 1))
    return (p0, p1)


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
            gamma = 1.0
        else:
            coeffs = _kronecker_coeffs([_WIRE_TERM_WEIGHTS] * num_cuts)
            gamma = float(4.0**num_cuts)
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

        num_parts = len(qubit_partitions)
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

        # Build segmented unitary streams per partition and representative term-0 subcircuits
        part_segments_list: list[list[list[Operation]]] = [[[]] for _ in range(num_parts)]
        part_slots_list: list[list[tuple[int, int, tuple[tuple[str, ...], ...]]]] = [
            [] for _ in range(num_parts)
        ]
        part_params_list: list[set[str]] = [set() for _ in range(num_parts)]

        term0_ops: list[list[Operation]] = [[] for _ in range(num_parts)]
        term0_clbits: list[int] = [0] * num_parts
        term0_signs: list[list[int]] = [[] for _ in range(num_parts)]

        for op_idx, op in enumerate(circuit.operations):
            if op_idx in cut_lookup:
                k = cut_lookup[op_idx]
                decomp = cut_decomps[k]
                q0, q1 = op.qubits
                p0, p1 = q_to_part[q0], q_to_part[q1]
                l0, l1 = q_to_local[q0], q_to_local[q1]

                tokens_0 = tuple(item[1] for item in decomp)
                tokens_1 = tuple(item[2] for item in decomp)
                part_slots_list[p0].append((k, l0, tokens_0))
                part_segments_list[p0].append([])
                part_slots_list[p1].append((k, l1, tokens_1))
                part_segments_list[p1].append([])

                _, ops_0, ops_1 = decomp[0]
                term0_clbits[p0] = _emit_local_cut_ops(
                    ops_0, l0, term0_clbits[p0], term0_ops[p0], term0_signs[p0]
                )
                term0_clbits[p1] = _emit_local_cut_ops(
                    ops_1, l1, term0_clbits[p1], term0_ops[p1], term0_signs[p1]
                )
            elif op.name == "barrier":
                by_part: dict[int, list[int]] = {}
                for q in op.qubits:
                    by_part.setdefault(q_to_part[q], []).append(q_to_local[q])
                for p_id, lqs in by_part.items():
                    term0_ops[p_id].append(Operation(name="barrier", qubits=tuple(lqs)))
            else:
                p_id = q_to_part[op.qubits[0]]
                local_qubits = tuple(q_to_local[q] for q in op.qubits)
                local_op = Operation(
                    name=op.name,
                    qubits=local_qubits,
                    params=op.params,
                    clbits=op.clbits,
                    matrix=op.matrix,
                    kraus=op.kraus,
                )
                part_segments_list[p_id][-1].append(local_op)
                term0_ops[p_id].append(local_op)
                for p_expr in op.params:
                    part_params_list[p_id].update(p_expr.parameters)

        specs: list[SubcircuitSpec] = []
        part_final_qubits: list[dict[int, int]] = []
        for p_id, q_tuple in enumerate(qubit_partitions):
            sub_circ = Circuit(len(q_tuple), term0_ops[p_id], num_clbits=term0_clbits[p_id])
            qmap = {g_q: q_to_local[g_q] for g_q in q_tuple}
            local_to_global = {q_to_local[g_q]: g_q for g_q in q_tuple}
            part_final_qubits.append(qmap)
            specs.append(
                SubcircuitSpec(
                    subcircuit_id=p_id,
                    circuit=sub_circ,
                    qubit_map=qmap,
                    final_qubits=qmap,
                    measure_signs=tuple(term0_signs[p_id]),
                    local_to_global=local_to_global,
                )
            )

        cut_weights = tuple(
            np.array([item[0] for item in decomp], dtype=np.float64) for decomp in cut_decomps
        )
        coeffs = _kronecker_coeffs(list(cut_weights))
        gamma = (
            1.0
            if not cut_weights
            else float(math.prod(float(np.sum(np.abs(w))) for w in cut_weights))
        )
        gamma_sq = gamma * gamma

        gate_plan = _GatePartitionData(
            num_parts=num_parts,
            part_num_qubits=tuple(len(qt) for qt in qubit_partitions),
            part_final_qubits=tuple(part_final_qubits),
            part_params=tuple(frozenset(ps) for ps in part_params_list),
            part_segments=tuple(
                tuple(tuple(seg) for seg in segs) for segs in part_segments_list
            ),
            part_cut_slots=tuple(tuple(slots) for slots in part_slots_list),
            cut_weights=cut_weights,
        )

        return CutPlan(
            method="gate",
            original_circuit=circuit,
            subcircuits=tuple(specs),
            cut_gates=tuple(cut_gate_indices),
            partitions=qubit_partitions,
            coeffs=coeffs,
            gamma=gamma,
            gamma_squared=gamma_sq,
            _gate_plan=gate_plan,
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
            num_terms = (
                len(cut_plan.coeffs) if cut_plan._gate_plan is not None else len(cut_plan._gate_terms)
            )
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

        # Filter Pauli terms with nonzero idle-qubit expectation (<0|X|0> = <0|Y|0> = 0)
        active_terms: list[tuple[str, float]] = []
        for p_term in pauli_terms:
            word = p_term.paulis
            if any(word[q] in ("X", "Y") for q in wire_data.idle_qubits):
                continue
            active_terms.append((word, float(p_term.coefficient)))
        if not active_terms:
            return 0.0

        # Group incoming & outgoing cuts by partition
        part_in_cuts: list[list[_WireCutEdge]] = [[] for _ in range(num_parts)]
        part_out_cuts: list[list[_WireCutEdge]] = [[] for _ in range(num_parts)]
        for edge in wire_data.cut_edges:
            part_out_cuts[edge.upstream_partition].append(edge)
            part_in_cuts[edge.downstream_partition].append(edge)

        # Precompute each active term's local base Pauli string on each partition
        part_final_items: list[list[tuple[int, int]]] = [[] for _ in range(num_parts)]
        for q, seg in wire_data.final_segment_by_qubit.items():
            part_final_items[seg.partition_id].append((q, seg.local_qubit))

        term_part_base: list[list[str]] = []
        unique_part_bases: list[dict[str, None]] = [{} for _ in range(num_parts)]
        for word, _ in active_terms:
            row_bases: list[str] = []
            for p_id in range(num_parts):
                chars = ["I"] * len(wire_data.partition_segments[p_id])
                for g_q, l_q in part_final_items[p_id]:
                    chars[l_q] = word[g_q]
                base_str = "".join(chars)
                row_bases.append(base_str)
                unique_part_bases[p_id][base_str] = None
            term_part_base.append(row_bases)

        ops_backend = dense._TensorOps("numpy")
        bound_all = {} if bindings is None else dict(bindings)

        # For each partition, evolve all 4^k_in minimal prep states ONCE and extract
        # the (4,)*k_incident QPD tensor for every unique base Pauli string.
        part_tensors: list[dict[str, np.ndarray]] = []
        part_sorted_cut_ids: list[list[int]] = []

        for p_id in range(num_parts):
            segs = wire_data.partition_segments[p_id]
            n_local = len(segs)
            in_edges = part_in_cuts[p_id]
            out_edges = part_out_cuts[p_id]
            k_in = len(in_edges)
            k_out = len(out_edges)

            base_circ = cut_plan.subcircuits[p_id].circuit
            req_params = base_circ.parameters
            sub_bindings = {k: bound_all[k] for k in req_params if k in bound_all}
            if set(sub_bindings) != set(req_params):
                raise ValidationError(
                    f"Expected exactly these parameter bindings: {req_params}."
                )

            # Build (4^k_in, 2^n_local) minimal prep state batch
            states = np.zeros((1, 1 << n_local), dtype=np.complex128)
            states[0, 0] = 1.0
            for edge in in_edges:
                lq = edge.downstream_local_qubit
                left = 1 << lq
                right = 1 << (n_local - lq - 1)
                reshaped = states.reshape(states.shape[0], left, 2, right)
                active = reshaped[:, :, 0, :]  # qubit lq is currently |0>
                # Broadcast (B, 1, L, 1, R) * (1, 4, 1, 2, 1) -> (B*4, 2^n_local)
                expanded = active[:, None, :, None, :] * _WIRE_PREP_4_STATES[None, :, None, :, None]
                states = np.ascontiguousarray(expanded.reshape(states.shape[0] * 4, 1 << n_local))

            states = _evolve_batch_unitary(
                states, base_circ.operations, sub_bindings, n_local, ops_backend
            )
            batch_size = states.shape[0]

            # Axis permutation setup for outgoing partial-trace extraction
            raw_cut_ids = [e.cut_id for e in in_edges] + [e.cut_id for e in out_edges]
            sort_order = sorted(range(len(raw_cut_ids)), key=raw_cut_ids.__getitem__)
            sorted_cut_ids = [raw_cut_ids[i] for i in sort_order]
            part_sorted_cut_ids.append(sorted_cut_ids)
            needs_transpose = sort_order != list(range(len(raw_cut_ids)))

            if k_out > 0:
                out_lqs = [e.upstream_local_qubit for e in out_edges]
                out_set = set(out_lqs)
                rest_lqs = [q for q in range(n_local) if q not in out_set]
                perm_axes = [0] + [1 + q for q in out_lqs] + [1 + q for q in rest_lqs]
                dim_out = 1 << k_out
                dim_rest = 1 << (n_local - k_out)
                states_nd = states.reshape((batch_size,) + (2,) * n_local)
                states_conj_T = np.ascontiguousarray(
                    np.transpose(states_nd, perm_axes)
                    .reshape(batch_size, dim_out, dim_rest)
                    .conj()
                    .swapaxes(-1, -2)
                )
                # Permutation pairing (ket_0, bra_0, ket_1, bra_1, ...) on (B, 2^k_out, 2^k_out)
                rho_pair_perm = [0]
                for idx_o in range(k_out):
                    rho_pair_perm.append(1 + idx_o)
                    rho_pair_perm.append(1 + k_out + idx_o)

            cache_p: dict[str, np.ndarray] = {}
            for base_str in unique_part_bases[p_id]:
                if k_out == 0:
                    exp_vals = np.asarray(
                        dense._numpy_pauli_expectation(states, base_str), dtype=np.float64
                    )
                    tensor = exp_vals.reshape((4,) * k_in)
                else:
                    phi = _apply_pauli_string_to_batch(states, base_str)
                    phi_perm = np.transpose(
                        phi.reshape((batch_size,) + (2,) * n_local), perm_axes
                    ).reshape(batch_size, dim_out, dim_rest)
                    # Batched partial trace over non-cut qubits: (B, 2^k_out, 2^k_out)
                    rho_out = np.matmul(phi_perm, states_conj_T)
                    rho_paired = np.transpose(
                        rho_out.reshape((batch_size,) + (2,) * (2 * k_out)), rho_pair_perm
                    ).reshape((batch_size,) + (4,) * k_out)
                    # Transform each outgoing cut axis from 2x2 basis to {I, X, Y, Z}
                    pauli_t = rho_paired
                    for ax in range(1, 1 + k_out):
                        pauli_t = _contract_axis_matrix(pauli_t, _PAULI_OUT_TRANSFORM, ax)
                    tensor = np.real(pauli_t).reshape((4,) * (k_in + k_out))

                # Transform each incoming cut axis from minimal 4-prep basis to {I, X, Y, Z}
                for ax in range(k_in):
                    tensor = _contract_axis_matrix(tensor, _WIRE_PREP_TO_PAULI, ax)

                if needs_transpose:
                    tensor = np.transpose(tensor, sort_order)
                cache_p[base_str] = np.ascontiguousarray(tensor, dtype=np.float64)

            part_tensors.append(cache_p)

        # Contract partition QPD tensors for every active Pauli term
        total_expectation = 0.0
        if num_cuts == 0:
            for (word, term_coeff), row_bases in zip(active_terms, term_part_base, strict=False):
                prod_val = 1.0
                for p_id in range(num_parts):
                    prod_val *= float(part_tensors[p_id][row_bases[p_id]])
                total_expectation += term_coeff * prod_val
        elif num_parts == 2:
            for (word, term_coeff), row_bases in zip(active_terms, term_part_base, strict=False):
                t0 = part_tensors[0][row_bases[0]].ravel()
                t1 = part_tensors[1][row_bases[1]].ravel()
                total_expectation += term_coeff * float(np.dot(t0, t1))
        else:
            for (word, term_coeff), row_bases in zip(active_terms, term_part_base, strict=False):
                scalar_factor = 1.0
                einsum_args: list[Any] = []
                for p_id in range(num_parts):
                    tp = part_tensors[p_id][row_bases[p_id]]
                    sub_ids = part_sorted_cut_ids[p_id]
                    if not sub_ids:
                        scalar_factor *= float(tp)
                    else:
                        einsum_args.append(tp)
                        einsum_args.append(sub_ids)
                if einsum_args:
                    einsum_args.append([])
                    val = float(np.einsum(*einsum_args, optimize=True))
                else:
                    val = 1.0
                total_expectation += term_coeff * scalar_factor * val

        return float(total_expectation)

    def _reconstruct_gate(
        self,
        cut_plan: CutPlan,
        pauli_terms: tuple[PauliString, ...],
        bindings: dict[str, Any] | None,
    ) -> float:
        gate_plan = cut_plan._gate_plan
        if gate_plan is not None:
            return self._reconstruct_gate_batched(gate_plan, pauli_terms, bindings)

        if not cut_plan._gate_terms:
            raise ValidationError("CutPlan is missing gate-cutting term metadata.")

        # Fallback path for manually constructed CutPlans using _gate_terms
        eval_cache: dict[tuple[int, tuple[int, ...], str], float] = {}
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
                    local_word = "".join(chars)
                    cache_key = (id(spec.circuit), spec.measure_signs, local_word)
                    val = eval_cache.get(cache_key)
                    if val is None:
                        sub_bindings = (
                            {k: v for k, v in bindings.items() if k in spec.circuit.parameters}
                            if bindings is not None
                            else None
                        )
                        val = _evaluate_circuit_with_measure_signs(
                            spec.circuit, PauliString(local_word), spec.measure_signs, sub_bindings
                        )
                        eval_cache[cache_key] = val
                    prod_val *= val
                term_sum += g_term.coeff * prod_val

            total_expectation += term_coeff * term_sum

        return float(total_expectation)

    def _reconstruct_gate_batched(
        self,
        gate_plan: _GatePartitionData,
        pauli_terms: tuple[PauliString, ...],
        bindings: dict[str, Any] | None,
    ) -> float:
        num_parts = gate_plan.num_parts
        num_cuts = len(gate_plan.cut_weights)
        bound_all = {} if bindings is None else dict(bindings)
        ops_backend = dense._TensorOps("numpy")

        # Deduplicate local Pauli observables per partition across all Hamiltonian terms
        term_local_words: list[list[str]] = []
        unique_local_words: list[dict[str, None]] = [{} for _ in range(num_parts)]
        for p_term in pauli_terms:
            word = p_term.paulis
            row_words: list[str] = []
            for p_id in range(num_parts):
                chars = ["I"] * gate_plan.part_num_qubits[p_id]
                for g_q, l_q in gate_plan.part_final_qubits[p_id].items():
                    chars[l_q] = word[g_q]
                local_word = "".join(chars)
                row_words.append(local_word)
                unique_local_words[p_id][local_word] = None
            term_local_words.append(row_words)

        # Execute each partition with prefix-sharing batched branching ONCE
        part_tensors: list[dict[str, np.ndarray]] = []
        part_cut_ids: list[list[int]] = []

        for p_id in range(num_parts):
            n_p = gate_plan.part_num_qubits[p_id]
            req_params = gate_plan.part_params[p_id]
            sub_bindings = {k: bound_all[k] for k in req_params if k in bound_all}
            if set(sub_bindings) != set(req_params):
                raise ValidationError(
                    f"Expected exactly these parameter bindings: {tuple(sorted(req_params))}."
                )

            segments = gate_plan.part_segments[p_id]
            slots = gate_plan.part_cut_slots[p_id]
            part_cut_ids.append([slot[0] for slot in slots])

            states = np.zeros((1, 1 << n_p), dtype=np.complex128)
            states[0, 0] = 1.0
            states = _evolve_batch_unitary(states, segments[0], sub_bindings, n_p, ops_backend)

            branch_shape: list[int] = []
            slot_reductions: list[np.ndarray] = []
            for slot_idx, (_, local_q, term_tokens) in enumerate(slots):
                branch_mats, reduction = _build_slot_branch_plan(term_tokens)
                branch_shape.append(branch_mats.shape[0])
                slot_reductions.append(reduction)
                states = _apply_slot_branches(states, branch_mats, local_q, n_p)
                states = _evolve_batch_unitary(
                    states, segments[slot_idx + 1], sub_bindings, n_p, ops_backend
                )

            cache_p: dict[str, np.ndarray] = {}
            for local_word in unique_local_words[p_id]:
                branch_exps = np.asarray(
                    dense._numpy_pauli_expectation(states, local_word), dtype=np.float64
                )
                if not slots:
                    cache_p[local_word] = branch_exps.reshape(())
                else:
                    tensor = branch_exps.reshape(tuple(branch_shape))
                    for ax, reduction in enumerate(slot_reductions):
                        tensor = _contract_axis_matrix(tensor, reduction, ax)
                    cache_p[local_word] = np.ascontiguousarray(tensor, dtype=np.float64)

            part_tensors.append(cache_p)

        # Vectorized tensor-contraction QPD reconstruction across all Pauli terms
        total_expectation = 0.0
        if num_cuts == 0:
            for p_term, row_words in zip(pauli_terms, term_local_words, strict=False):
                prod_val = 1.0
                for p_id in range(num_parts):
                    prod_val *= float(part_tensors[p_id][row_words[p_id]])
                total_expectation += float(p_term.coefficient) * prod_val
        elif num_parts == 2:
            # Both partitions see every cut gate in identical circuit order 0..K-1
            w_flat = gate_plan.cut_weights[0]
            for w in gate_plan.cut_weights[1:]:
                w_flat = np.outer(w_flat, w).ravel()
            for p_term, row_words in zip(pauli_terms, term_local_words, strict=False):
                e0 = part_tensors[0][row_words[0]].ravel()
                e1 = part_tensors[1][row_words[1]].ravel()
                total_expectation += float(p_term.coefficient) * float(np.dot(w_flat * e0, e1))
        else:
            for p_term, row_words in zip(pauli_terms, term_local_words, strict=False):
                scalar_factor = 1.0
                einsum_args: list[Any] = []
                for p_id in range(num_parts):
                    tp = part_tensors[p_id][row_words[p_id]]
                    sub_ids = part_cut_ids[p_id]
                    if not sub_ids:
                        scalar_factor *= float(tp)
                    else:
                        einsum_args.append(tp)
                        einsum_args.append(sub_ids)
                for k_idx, w_vec in enumerate(gate_plan.cut_weights):
                    einsum_args.append(w_vec)
                    einsum_args.append([k_idx])
                einsum_args.append([])
                val = float(np.einsum(*einsum_args, optimize=True))
                total_expectation += float(p_term.coefficient) * scalar_factor * val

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
