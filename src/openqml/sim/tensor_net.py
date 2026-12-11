"""Tensor-network simulator with greedy/branch-and-bound contraction and memory slicing."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from .dense import _gate_matrix, _TensorOps
from .subspace_sim import _normalize_scalar_bindings
from .tensor_ops import (
    ContractionCostReport,
    TensorContractionOptimizer,
    _PlannedPath,
)
from .tensor_ops import (
    _contract_pair as _ops_contract_pair,
)
from .tensor_ops import (
    _execute_planned_path as _ops_execute_planned_path,
)


@dataclass(frozen=True)
class ContractionPlan:
    """Execution schedule produced by the contraction path optimizer."""

    num_tensors: int
    steps: tuple[tuple[int, int, tuple[str, ...]], ...]
    max_intermediate_rank: int
    max_intermediate_dim: int
    estimated_flops: int
    peak_memory_elements: int


@dataclass(frozen=True)
class TensorNetworkReport:
    """Summary of a tensor-network contraction evaluation."""

    num_qubits: int
    num_gates: int
    num_tensors: int
    lightcone_qubits: int
    plan: ContractionPlan
    value: complex | float
    elapsed_ms: float


_PAULI_MATRICES = {
    "I": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def _require_unitary_circuit(circuit: Circuit) -> None:
    if not isinstance(circuit, Circuit):
        raise ValidationError("Expected an openqml.ir.Circuit instance.")
    if circuit.has_effects:
        raise ValidationError("TensorNetworkSimulator requires a unitary circuit without effects.")


def _to_contraction_plan(planned: _PlannedPath) -> ContractionPlan:
    return ContractionPlan(
        num_tensors=planned.num_tensors,
        steps=tuple((a, b, tuple(str(e) for e in out)) for a, b, out in planned.steps),
        max_intermediate_rank=planned.max_intermediate_rank,
        max_intermediate_dim=planned.max_intermediate_dim,
        estimated_flops=planned.flops,
        peak_memory_elements=planned.peak_memory_elements,
    )


def _contract_pair(
    arr_a: np.ndarray,
    edges_a: tuple[str, ...],
    arr_b: np.ndarray,
    edges_b: tuple[str, ...],
    out_edges: tuple[str, ...],
) -> np.ndarray:
    return _ops_contract_pair(arr_a, edges_a, arr_b, edges_b, out_edges)


class TensorNetworkSimulator:
    """Exact local-gate tensor-network simulator backed by tensor_ops."""

    def __init__(
        self,
        *,
        dtype: str | np.dtype = "complex128",
        max_intermediate_dim: int | None = None,
        optimizer: str | TensorContractionOptimizer = "greedy",
        max_memory_bytes: int | None = None,
    ) -> None:
        try:
            self.dtype = np.dtype(dtype)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                "TensorNetworkSimulator dtype must be complex64 or complex128."
            ) from exc
        if self.dtype not in (np.dtype("complex64"), np.dtype("complex128")):
            raise ValidationError("TensorNetworkSimulator dtype must be complex64 or complex128.")
        if max_intermediate_dim is not None:
            if (
                isinstance(max_intermediate_dim, bool)
                or not isinstance(max_intermediate_dim, (int, np.integer))
                or int(max_intermediate_dim) < 1
            ):
                raise ValidationError("max_intermediate_dim must be >= 1 when specified.")
            max_intermediate_dim = int(max_intermediate_dim)
        if max_memory_bytes is not None:
            if (
                isinstance(max_memory_bytes, bool)
                or not isinstance(max_memory_bytes, (int, np.integer))
                or int(max_memory_bytes) <= 0
            ):
                raise ValidationError("max_memory_bytes must be a positive integer.")
            max_memory_bytes = int(max_memory_bytes)
        self.max_intermediate_dim = max_intermediate_dim
        self.max_memory_bytes = max_memory_bytes
        if isinstance(optimizer, str):
            self.optimizer = TensorContractionOptimizer(
                method=optimizer,
                max_memory_bytes=max_memory_bytes,
                itemsize=int(self.dtype.itemsize),
            )
        elif isinstance(optimizer, TensorContractionOptimizer):
            self.optimizer = optimizer
        else:
            raise ValidationError("optimizer must be a method name or TensorContractionOptimizer.")
        self.last_report: TensorNetworkReport | None = None
        self.last_cost_report: ContractionCostReport | None = None
        self._tensor_ops = _TensorOps()
        self._ket0 = np.array([1.0, 0.0], dtype=self.dtype)
        self._ket1 = np.array([0.0, 1.0], dtype=self.dtype)
        self._pauli_mats = {k: v.astype(self.dtype, copy=False) for k, v in _PAULI_MATRICES.items()}

    def _contract_network(
        self,
        tensors: Sequence[np.ndarray],
        edges_list: Sequence[tuple[str, ...]],
        size_dict: Mapping[str, int],
        *,
        max_memory_bytes: int | None = None,
    ) -> tuple[np.ndarray, ContractionPlan, ContractionCostReport]:
        budget = self.max_memory_bytes if max_memory_bytes is None else max_memory_bytes
        planned, cost_rep, _, _ = self.optimizer.plan_with_report(
            edges_list,
            size_dict,
            max_memory_bytes=budget,
            itemsize=int(self.dtype.itemsize),
        )
        if (
            self.max_intermediate_dim is not None
            and planned.max_intermediate_dim > self.max_intermediate_dim
        ):
            raise ValidationError(
                f"Contraction intermediate dimension {planned.max_intermediate_dim} "
                f"exceeds limit {self.max_intermediate_dim}."
            )
        if not planned.sliced_indices:
            val_arr = _ops_execute_planned_path(tensors, edges_list, planned)
        else:
            val_arr, cost_rep = self.optimizer.contract(
                tensors,
                edges_list,
                size_dict,
                max_memory_bytes=budget,
            )
        self.last_cost_report = cost_rep
        return val_arr, _to_contraction_plan(planned), cost_rep

    def _build_ket_network(
        self,
        operations,
        active_qubits: Sequence[int],
        resolved: Mapping[str, object],
        *,
        bra_bits: Mapping[int, int] | None = None,
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int]]:
        ops = self._tensor_ops
        tensors: list[np.ndarray] = []
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        # Initial |0> state vectors on active qubits.
        ket0 = self._ket0
        wire_edge: dict[int, str] = {}
        for q in active_qubits:
            e = new_edge()
            wire_edge[q] = e
            tensors.append(ket0)
            edges_list.append((e,))

        # Local gate tensors.
        for op in operations:
            if op.name == "barrier":
                continue
            mat = _gate_matrix(
                op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
            ).astype(self.dtype, copy=False)
            k = len(op.qubits)
            gate_tensor = mat.reshape((2,) * (2 * k))
            in_edges = [wire_edge[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                wire_edge[q] = oe
            tensors.append(gate_tensor)
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        if bra_bits is not None:
            for q in active_qubits:
                bit = bra_bits[q]
                tensors.append(self._ket0 if bit == 0 else self._ket1)
                edges_list.append((wire_edge[q],))

        return tensors, edges_list, size_dict

    def _build_overlap_network(
        self,
        ops_a: Sequence,
        ops_b: Sequence,
        num_qubits: int,
        resolved_a: Mapping[str, object],
        resolved_b: Mapping[str, object],
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int]]:
        ops = self._tensor_ops
        tensors: list[np.ndarray] = []
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        ket0 = self._ket0
        bra0 = self._ket0
        wire: dict[int, str] = {}
        for q in range(num_qubits):
            e = new_edge()
            wire[q] = e
            tensors.append(ket0)
            edges_list.append((e,))

        # Forward U_b
        for op in ops_b:
            mat = _gate_matrix(
                op.name, [p.evaluate(resolved_b) for p in op.params], ops, op.matrix
            ).astype(self.dtype, copy=False)
            k = len(op.qubits)
            in_edges = [wire[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                wire[q] = oe
            tensors.append(mat.reshape((2,) * (2 * k)))
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        # Backward U_a^\dagger
        for op in reversed(ops_a):
            mat = _gate_matrix(
                op.name, [p.evaluate(resolved_a) for p in op.params], ops, op.matrix
            ).astype(self.dtype, copy=False)
            k = len(op.qubits)
            adj = mat.conj().T.reshape((2,) * (2 * k))
            in_edges = [wire[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                wire[q] = oe
            tensors.append(adj)
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        # Final <0| bra vectors
        for q in range(num_qubits):
            tensors.append(bra0)
            edges_list.append((wire[q],))

        return tensors, edges_list, size_dict

    def _absorb_rank1_boundaries(
        self,
        tensors: list[np.ndarray],
        edges_list: list[tuple[str, ...]],
        size_dict: dict[str, int],
    ) -> tuple[list[np.ndarray], list[tuple[str, ...]], dict[str, int]]:
        """Contract rank-1 boundary vectors into adjacent gate tensors in O(N) before planning."""
        n_nodes = len(tensors)
        if n_nodes <= 1:
            return list(tensors), list(edges_list), size_dict

        arrs: list[np.ndarray | None] = list(tensors)
        edges_arr: list[tuple[str, ...]] = list(edges_list)
        alive = [True] * n_nodes

        edge_map: dict[str, list[int]] = {}
        queue: deque[int] = deque()
        for idx, edges in enumerate(edges_arr):
            for e in edges:
                edge_map.setdefault(e, []).append(idx)
            if len(edges) == 1:
                queue.append(idx)

        while queue:
            idx = queue.popleft()
            if not alive[idx]:
                continue
            edges = edges_arr[idx]
            if len(edges) != 1:
                continue
            e = edges[0]
            neighbors = [n for n in edge_map.get(e, ()) if n != idx and alive[n]]
            if len(neighbors) != 1:
                continue
            nb = neighbors[0]
            nb_edges = edges_arr[nb]
            nb_arr = arrs[nb]
            vec_arr = arrs[idx]
            assert nb_arr is not None and vec_arr is not None

            out_e = tuple(x for x in nb_edges if x != e)
            if nb_edges.count(e) == 1:
                pos = nb_edges.index(e)
                merged = np.tensordot(nb_arr, vec_arr, axes=([pos], [0]))
            else:
                merged = _contract_pair(nb_arr, nb_edges, vec_arr, edges, out_e)

            arrs[nb] = merged
            edges_arr[nb] = out_e
            alive[idx] = False
            arrs[idx] = None
            size_dict.pop(e, None)
            edge_map.pop(e, None)
            if len(out_e) == 1:
                queue.append(nb)

        cur_tensors = [a for a, ok in zip(arrs, alive, strict=False) if ok and a is not None]
        cur_edges = [e for e, ok in zip(edges_arr, alive, strict=False) if ok]
        return cur_tensors, cur_edges, size_dict

    def _parse_bitstring(
        self, bitstring: str | Sequence[int] | int, num_qubits: int
    ) -> dict[int, int]:
        if isinstance(bitstring, bool):
            raise ValidationError(
                "bitstring must be a string, sequence of 0/1, or integer (not bool)."
            )
        if isinstance(bitstring, (int, np.integer)):
            bit_int = int(bitstring)
            if bit_int < 0 or bit_int >= (1 << num_qubits):
                raise ValidationError(
                    f"bitstring integer {bit_int} out of range for {num_qubits} qubits."
                )
            s = f"{bit_int:0{num_qubits}b}"
            return {q: int(ch) for q, ch in enumerate(s)}
        if isinstance(bitstring, str):
            if len(bitstring) != num_qubits or set(bitstring) - {"0", "1"}:
                raise ValidationError(
                    f"bitstring must be a length-{num_qubits} string of '0' and '1'."
                )
            return {q: int(ch) for q, ch in enumerate(bitstring)}
        if isinstance(bitstring, Sequence):
            if len(bitstring) != num_qubits or any(
                isinstance(b, bool) or not isinstance(b, (int, np.integer)) or int(b) not in (0, 1)
                for b in bitstring
            ):
                raise ValidationError(
                    f"bitstring sequence must have length {num_qubits} with values 0 or 1."
                )
            return {q: int(b) for q, b in enumerate(bitstring)}
        raise ValidationError("bitstring must be a string, sequence of 0/1, or integer.")

    def cost_report(
        self,
        circuit: Circuit,
        *,
        max_memory_bytes: int | None = None,
    ) -> ContractionCostReport:
        """Estimate contraction FLOPs, peak memory bytes, rank, and slicing for a circuit."""
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        ops_list = [op for op in circuit.operations if op.name != "barrier"]

        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        wire: dict[int, str] = {}
        for q in range(n):
            e = new_edge()
            wire[q] = e
            edges_list.append((e,))

        for op in ops_list:
            in_edges = [wire[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                wire[q] = oe
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        for q in range(n):
            edges_list.append((wire[q],))

        # Plan over the full gate + boundary tensor network.

        budget = self.max_memory_bytes if max_memory_bytes is None else max_memory_bytes
        _, report, _, _ = self.optimizer.plan_with_report(
            edges_list,
            size_dict,
            max_memory_bytes=budget,
            itemsize=int(self.dtype.itemsize),
        )
        self.last_cost_report = report
        return report

    def amplitude(
        self,
        circuit: Circuit,
        bitstring: str | Sequence[int] | int,
        bindings: Mapping[str, object] | None = None,
    ) -> complex:
        """Compute exact <bitstring|U|0...0> amplitude via tensor-network contraction."""
        t0 = time.perf_counter()
        _require_unitary_circuit(circuit)
        n = circuit.num_qubits
        bra_bits = self._parse_bitstring(bitstring, n)
        resolved = _normalize_scalar_bindings(circuit, bindings)

        active_qubits = tuple(range(n))
        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        tensors, edges_list, size_dict = self._build_ket_network(
            ops_list, active_qubits, resolved, bra_bits=bra_bits
        )
        tensors, edges_list, size_dict = self._absorb_rank1_boundaries(
            tensors, edges_list, size_dict
        )

        raw_val, plan, _ = self._contract_network(tensors, edges_list, size_dict)
        val = complex(raw_val.item())
        gp = float(circuit.global_phase.evaluate(resolved))
        if gp != 0.0:
            val *= complex(np.exp(1j * gp))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_report = TensorNetworkReport(
            num_qubits=n,
            num_gates=len(ops_list),
            num_tensors=plan.num_tensors,
            lightcone_qubits=n,
            plan=plan,
            value=val,
            elapsed_ms=elapsed_ms,
        )
        return val

    def overlap(
        self,
        circuit_a: Circuit,
        circuit_b: Circuit,
        *,
        bindings_a: Mapping[str, object] | None = None,
        bindings_b: Mapping[str, object] | None = None,
    ) -> complex:
        """Compute exact inner product <psi_a | psi_b> without allocating a 2^n statevector."""
        t0 = time.perf_counter()
        _require_unitary_circuit(circuit_a)
        _require_unitary_circuit(circuit_b)
        if circuit_a.num_qubits != circuit_b.num_qubits:
            raise ValidationError(
                f"Circuit qubit count mismatch: {circuit_a.num_qubits} vs {circuit_b.num_qubits}."
            )

        n = circuit_a.num_qubits
        resolved_a = _normalize_scalar_bindings(circuit_a, bindings_a)
        resolved_b = _normalize_scalar_bindings(circuit_b, bindings_b)
        ops_a = [op for op in circuit_a.operations if op.name != "barrier"]
        ops_b = [op for op in circuit_b.operations if op.name != "barrier"]

        tensors, edges_list, size_dict = self._build_overlap_network(
            ops_a, ops_b, n, resolved_a, resolved_b
        )
        tensors, edges_list, size_dict = self._absorb_rank1_boundaries(
            tensors, edges_list, size_dict
        )

        raw_val, plan, _ = self._contract_network(tensors, edges_list, size_dict)
        val = complex(raw_val.item())
        gp_a = float(circuit_a.global_phase.evaluate(resolved_a))
        gp_b = float(circuit_b.global_phase.evaluate(resolved_b))
        if gp_a != 0.0 or gp_b != 0.0:
            val *= complex(np.exp(1j * (gp_b - gp_a)))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_report = TensorNetworkReport(
            num_qubits=n,
            num_gates=len(ops_a) + len(ops_b),
            num_tensors=plan.num_tensors,
            lightcone_qubits=n,
            plan=plan,
            value=val,
            elapsed_ms=elapsed_ms,
        )
        return val

    def fidelity(
        self,
        circuit_a: Circuit,
        circuit_b: Circuit,
        *,
        bindings_a: Mapping[str, object] | None = None,
        bindings_b: Mapping[str, object] | None = None,
    ) -> float:
        """Compute exact state fidelity |<psi_a | psi_b>|^2 without allocating a 2^n statevector."""
        ov = self.overlap(
            circuit_a,
            circuit_b,
            bindings_a=bindings_a,
            bindings_b=bindings_b,
        )
        return float(abs(ov) ** 2)

    def _lightcone_operations(
        self, operations: Sequence, target_qubits: set[int]
    ) -> tuple[list, tuple[int, ...]]:
        """Prune gates outside the causal lightcone of target_qubits."""
        active = set(target_qubits)
        kept_rev = []
        for op in reversed(operations):
            if op.name == "barrier":
                continue
            qset = set(op.qubits)
            if qset & active:
                kept_rev.append(op)
                active |= qset
        kept_rev.reverse()
        return kept_rev, tuple(sorted(active))

    def _expectation_pauli_term(
        self,
        ops_list: Sequence,
        sites: tuple[tuple[int, str], ...],
        coeff: float,
        resolved: Mapping[str, object],
        num_qubits: int,
    ) -> tuple[float, TensorNetworkReport]:
        t0 = time.perf_counter()
        if not sites:
            plan = ContractionPlan(0, (), 0, 1, 0, 1)
            report = TensorNetworkReport(num_qubits, 0, 0, 0, plan, float(coeff), 0.0)
            return float(coeff), report

        site_map = {q: p for q, p in sites}
        kept_ops, active_qubits = self._lightcone_operations(ops_list, set(site_map.keys()))

        ops = self._tensor_ops
        tensors: list[np.ndarray] = []
        edges_list: list[tuple[str, ...]] = []
        size_dict: dict[str, int] = {}
        edge_counter = 0

        def new_edge() -> str:
            nonlocal edge_counter
            name = f"e{edge_counter}"
            edge_counter += 1
            size_dict[name] = 2
            return name

        ket0 = self._ket0
        bra0 = self._ket0

        # Forward ket |0> -> U_cone
        fwd_wire: dict[int, str] = {}
        for q in active_qubits:
            e = new_edge()
            fwd_wire[q] = e
            tensors.append(ket0)
            edges_list.append((e,))

        gate_mats: list[tuple[tuple[int, ...], np.ndarray]] = []
        for op in kept_ops:
            mat = _gate_matrix(
                op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
            ).astype(self.dtype, copy=False)
            gate_mats.append((op.qubits, mat))
            k = len(op.qubits)
            in_edges = [fwd_wire[q] for q in op.qubits]
            out_edges = [new_edge() for _ in op.qubits]
            for q, oe in zip(op.qubits, out_edges, strict=False):
                fwd_wire[q] = oe
            tensors.append(mat.reshape((2,) * (2 * k)))
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        # Observable layer connecting forward wires to backward wires.
        bwd_wire: dict[int, str] = {}
        for q in active_qubits:
            if q in site_map:
                e_out = new_edge()
                bwd_wire[q] = e_out
                pmat = self._pauli_mats[site_map[q]]
                tensors.append(pmat)
                edges_list.append((e_out, fwd_wire[q]))
            else:
                bwd_wire[q] = fwd_wire[q]

        # Backward U_cone^\dagger
        for qubits, mat in reversed(gate_mats):
            k = len(qubits)
            adj = mat.conj().T.reshape((2,) * (2 * k))
            in_edges = [bwd_wire[q] for q in qubits]
            out_edges = [new_edge() for _ in qubits]
            for q, oe in zip(qubits, out_edges, strict=False):
                bwd_wire[q] = oe
            tensors.append(adj)
            edges_list.append(tuple(out_edges) + tuple(in_edges))

        # Final <0| bra vectors.
        for q in active_qubits:
            tensors.append(bra0)
            edges_list.append((bwd_wire[q],))

        tensors, edges_list, size_dict = self._absorb_rank1_boundaries(
            tensors, edges_list, size_dict
        )
        raw_val, plan, _ = self._contract_network(tensors, edges_list, size_dict)
        val = float(np.real(complex(raw_val.item())) * coeff)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        report = TensorNetworkReport(
            num_qubits=num_qubits,
            num_gates=len(kept_ops),
            num_tensors=plan.num_tensors,
            lightcone_qubits=len(active_qubits),
            plan=plan,
            value=val,
            elapsed_ms=elapsed_ms,
        )
        return val, report

    def expectation(
        self,
        circuit: Circuit,
        observable,
        bindings: Mapping[str, object] | None = None,
    ) -> float:
        """Compute exact expectation value <0|U^H O U|0> using causal lightcone + TN contraction."""
        _require_unitary_circuit(circuit)
        if isinstance(observable, str):
            observable = PauliString(observable)
        if not isinstance(
            observable, (PauliString, SparsePauliString, Hamiltonian, SparseHamiltonian)
        ):
            raise ValidationError(
                "observable must be a PauliString, SparsePauliString, Hamiltonian, or "
                "SparseHamiltonian."
            )
        resolved = _normalize_scalar_bindings(circuit, bindings)
        gp_val = float(circuit.global_phase.evaluate(resolved))
        if not math.isfinite(gp_val):
            raise ValidationError("Circuit global_phase evaluated to a non-finite value.")
        ops_list = [op for op in circuit.operations if op.name != "barrier"]
        seen_exprs: set[int] = set()
        for op in ops_list:
            for p in op.params:
                key = id(p)
                if key not in seen_exprs:
                    seen_exprs.add(key)
                    pval = float(p.evaluate(resolved))
                    if not math.isfinite(pval):
                        raise ValidationError(
                            "Circuit gate parameter evaluated to a non-finite value."
                        )

        total = 0.0
        last_rep: TensorNetworkReport | None = None
        for term in _pauli_terms(observable):
            if isinstance(term, PauliString) and len(term.paulis) != circuit.num_qubits:
                raise ValidationError(
                    f"PauliString width {len(term.paulis)} does not match circuit "
                    f"qubits {circuit.num_qubits}."
                )
            if isinstance(term, SparsePauliString) and term.num_qubits != circuit.num_qubits:
                raise ValidationError(
                    f"SparsePauliString width {term.num_qubits} does not match "
                    f"circuit qubits {circuit.num_qubits}."
                )
            sites = _pauli_sites(term)
            val, rep = self._expectation_pauli_term(
                ops_list, sites, float(term.coefficient), resolved, circuit.num_qubits
            )
            total += val
            last_rep = rep
        self.last_report = last_rep
        return float(total)

    def expectations(
        self,
        circuit: Circuit,
        observables: Sequence,
        bindings: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        """Compute expectation values for a sequence of observables."""
        return np.array(
            [self.expectation(circuit, ob, bindings) for ob in observables], dtype=np.float64
        )
