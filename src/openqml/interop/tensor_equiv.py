"""Cross-framework tensor-network equivalence verification and DAG lightcone pruning."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit, Operation
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from ..sim.dense import _gate_matrix, _TensorOps, expectation

_NON_UNITARY_OPS = (
    set(CHANNEL_GATES)
    | set(LOOP_OPERATIONS)
    | {"measure", "reset", "if_else", "classical_set", "index_error"}
)
_NOOP_GATES = {"id", "barrier"}


@dataclass(frozen=True)
class LightConeReport:
    """Result of backward DAG causal lightcone pruning."""

    reduced_circuit: Circuit
    kept_gate_indices: tuple[int, ...]
    active_qubits: tuple[int, ...]
    reduction_ratio: float
    qubit_map: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class EquivalenceReport:
    """Result of unitary or observable equivalence verification."""

    equivalent: bool
    process_fidelity: float | None = None
    global_phase_diff: float | None = None
    operator_norm_diff: float | None = None
    max_error: float = 0.0
    witness_state: np.ndarray | None = None
    details: dict[str, Any] = field(default_factory=dict)


def _normalize_circuit(program: Any) -> Circuit:
    """Normalize an OpenQML Circuit, OpenQASM 2/3 string, or external circuit to IR."""
    if isinstance(program, Circuit):
        return program
    from .conversion import convert

    return convert(program, target="ir").value


def _validate_unitary_circuit(circuit: Circuit) -> None:
    for op in circuit.operations:
        if op.name in _NON_UNITARY_OPS:
            raise ValidationError(
                f"Unitary equivalence does not support non-unitary operation {op.name!r}."
            )


def _bind_available(circuit: Circuit, bindings: Mapping[str, float]) -> Circuit:
    if not circuit.parameters:
        return circuit
    relevant = {k: float(v) for k, v in bindings.items() if k in circuit.parameters}
    if not relevant:
        return circuit
    return circuit.bind(relevant, partial=True)


def _circuit_unitary_tensor(circuit: Circuit) -> np.ndarray:
    """Contract local gate tensors into the 2^n x 2^n circuit unitary matrix."""
    _validate_unitary_circuit(circuit)
    if circuit.parameters:
        raise ValidationError(
            f"Circuit still has unbound parameters: {sorted(circuit.parameters)}."
        )
    n = circuit.num_qubits
    dim = 1 << n
    ops_backend = _TensorOps("numpy")
    u_tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * (2 * n))

    for op in circuit.operations:
        if op.name in _NOOP_GATES:
            continue
        k = len(op.qubits)
        params = [float(p.evaluate({})) for p in op.params]
        gate_mat = np.asarray(
            _gate_matrix(op.name, params, ops_backend, op.matrix),
            dtype=np.complex128,
        ).reshape((2,) * (2 * k))
        contracted = np.tensordot(
            gate_mat,
            u_tensor,
            axes=(list(range(k, 2 * k)), list(op.qubits)),
        )
        u_tensor = np.moveaxis(contracted, list(range(k)), list(op.qubits))

    phase = float(circuit.global_phase.evaluate({}))
    if phase != 0.0:
        u_tensor = u_tensor * np.exp(1.0j * phase)
    return u_tensor.reshape(dim, dim)


def lightcone_reduce(
    circuit: Circuit | str | Any,
    target_qubits: Iterable[int],
) -> LightConeReport:
    """Extract the minimal causal subcircuit affecting ``target_qubits`` via backward DAG
    traversal.
    """
    circ = _normalize_circuit(circuit)
    n = circ.num_qubits

    validated_targets: list[int] = []
    seen_targets: set[int] = set()
    for q in target_qubits:
        if isinstance(q, bool) or not isinstance(q, int):
            raise ValidationError(f"target_qubits must contain integers, got {q!r}.")
        if q < 0 or q >= n:
            raise ValidationError(f"Target qubit {q} out of range for {n}-qubit circuit.")
        if q not in seen_targets:
            seen_targets.add(q)
            validated_targets.append(q)

    ops = circ.operations
    total_gates = len(ops)

    if not validated_targets:
        return LightConeReport(
            reduced_circuit=Circuit(1, global_phase=circ.global_phase),
            kept_gate_indices=(),
            active_qubits=(),
            reduction_ratio=1.0 if total_gates > 0 else 0.0,
            qubit_map={},
        )

    def _op_qubits_and_clbits(op: Operation) -> tuple[set[int], set[int], set[int]]:
        qs: set[int] = set(op.qubits)
        read_cb: set[int] = set(op.condition.bits) if op.condition is not None else set()
        write_cb: set[int] = set(op.clbits)
        for blk in op.blocks:
            for sub in blk.operations:
                sub_q, sub_r, sub_w = _op_qubits_and_clbits(sub)
                qs.update(sub_q)
                read_cb.update(sub_r)
                write_cb.update(sub_w)
        return qs, read_cb, write_cb

    def _remap_op(op: Operation, qmap: Mapping[int, int], width: int, n_clbits: int) -> Operation:
        remapped_blocks = tuple(
            Circuit(
                width,
                operations=tuple(_remap_op(sub, qmap, width, n_clbits) for sub in blk.operations),
                num_clbits=n_clbits,
                global_phase=blk.global_phase,
            )
            for blk in op.blocks
        )
        return Operation(
            name=op.name,
            qubits=tuple(qmap[q] for q in op.qubits),
            params=op.params,
            clbits=op.clbits,
            matrix=op.matrix,
            kraus=op.kraus,
            condition=op.condition,
            blocks=remapped_blocks,
        )

    cone = set(validated_targets)
    needed_clbits: set[int] = set()
    kept_rev: list[int] = []

    for idx in range(total_gates - 1, -1, -1):
        op = ops[idx]
        if op.name in _NOOP_GATES:
            continue
        op_qs, read_cb, write_cb = _op_qubits_and_clbits(op)
        if (op_qs & cone) or (write_cb & needed_clbits):
            kept_rev.append(idx)
            cone.update(op_qs)
            needed_clbits.update(read_cb)

    kept_gate_indices = tuple(reversed(kept_rev))
    active_qubits = tuple(sorted(cone))
    qubit_map = {orig_q: new_q for new_q, orig_q in enumerate(active_qubits)}

    remapped_ops = tuple(
        _remap_op(ops[idx], qubit_map, len(active_qubits), circ.num_clbits)
        for idx in kept_gate_indices
    )
    reduced_circuit = Circuit(
        len(active_qubits),
        operations=remapped_ops,
        num_clbits=circ.num_clbits,
        global_phase=circ.global_phase,
    )
    reduction_ratio = 1.0 - (len(kept_gate_indices) / total_gates) if total_gates > 0 else 0.0

    return LightConeReport(
        reduced_circuit=reduced_circuit,
        kept_gate_indices=kept_gate_indices,
        active_qubits=active_qubits,
        reduction_ratio=float(reduction_ratio),
        qubit_map=qubit_map,
    )


def _parse_observable(
    observable: str | PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian,
    num_qubits: int,
) -> PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian:
    if isinstance(observable, str):
        obs: PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian = PauliString(
            observable
        )
    elif isinstance(observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        obs = observable
    else:
        raise ValidationError(f"Unsupported observable type: {type(observable).__name__}.")

    if isinstance(obs, (PauliString, Hamiltonian)):
        first = _pauli_terms(obs)[0]
        width = len(first.paulis)
    else:
        width = obs.num_qubits

    if width != num_qubits:
        raise ValidationError(
            f"Observable width {width} does not match circuit qubit count {num_qubits}."
        )
    return obs


def _remap_observable(
    observable: PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian,
    qubit_map: Mapping[int, int],
) -> SparsePauliString | SparseHamiltonian:
    width = len(qubit_map)
    terms = _pauli_terms(observable)
    remapped_terms = tuple(
        SparsePauliString(
            num_qubits=width,
            sites=tuple((qubit_map[q], p) for q, p in _pauli_sites(term)),
            coefficient=term.coefficient,
        )
        for term in terms
    )
    if len(remapped_terms) == 1:
        return remapped_terms[0]
    return SparseHamiltonian(remapped_terms)


class CircuitEquivalenceChecker:
    """Tensor-network unitary and lightcone-accelerated observable equivalence checker."""

    @staticmethod
    def _validate_atol(atol: float) -> float:
        if isinstance(atol, bool) or not isinstance(atol, (int, float, np.integer, np.floating)):
            raise ValidationError(f"atol must be a finite nonnegative real number; got {atol!r}.")
        val = float(atol)
        if not np.isfinite(val) or val < 0.0:
            raise ValidationError(f"atol must be a finite nonnegative real number; got {atol!r}.")
        return val

    @staticmethod
    def _validate_seed(seed: int | None) -> int | None:
        if seed is None:
            return None
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValidationError(f"seed must be an integer or None; got {seed!r}.")
        return int(seed)

    @staticmethod
    def _validate_binding_value(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Binding values must be finite real numbers; got {value!r}.")
        val = float(value)
        if not np.isfinite(val):
            raise ValidationError(f"Binding values must be finite real numbers; got {value!r}.")
        return val

    def __init__(
        self,
        *,
        atol: float = 1e-8,
        n_random_params: int = 5,
        seed: int | None = None,
    ) -> None:
        if (
            isinstance(n_random_params, bool)
            or not isinstance(n_random_params, int)
            or n_random_params < 1
        ):
            raise ValidationError("n_random_params must be an integer >= 1.")
        self.atol = self._validate_atol(atol)
        self.n_random_params = int(n_random_params)
        self.seed = self._validate_seed(seed)

    def check_unitary_equivalence(
        self,
        circuit_a: Circuit | str | Any,
        circuit_b: Circuit | str | Any,
        *,
        atol: float | None = None,
        bindings: Mapping[str, float] | Sequence[Mapping[str, float]] | None = None,
    ) -> EquivalenceReport:
        eff_atol = self.atol if atol is None else self._validate_atol(atol)
        (
            "Verify global-phase-invariant unitary equivalence via tensor contraction and "
            "SVD witness."
        )
        c_a = _normalize_circuit(circuit_a)
        c_b = _normalize_circuit(circuit_b)
        if c_a.num_qubits != c_b.num_qubits:
            raise ValidationError(f"Qubit count mismatch: {c_a.num_qubits} != {c_b.num_qubits}.")
        _validate_unitary_circuit(c_a)
        _validate_unitary_circuit(c_b)

        n = c_a.num_qubits
        dim = 1 << n

        binding_list: list[dict[str, float]]
        if bindings is None:
            all_params = sorted(set(c_a.parameters) | set(c_b.parameters))
            if not all_params:
                binding_list = [{}]
            else:
                rng = np.random.default_rng(self.seed)
                binding_list = [
                    {
                        name: float(val)
                        for name, val in zip(
                            all_params, rng.uniform(0.0, 2.0 * np.pi, len(all_params)), strict=False
                        )
                    }
                    for _ in range(self.n_random_params)
                ]
        elif isinstance(bindings, Mapping):
            base = {str(k): self._validate_binding_value(v) for k, v in bindings.items()}
            rem_a = _bind_available(c_a, base)
            rem_b = _bind_available(c_b, base)
            rem_params = sorted(set(rem_a.parameters) | set(rem_b.parameters))
            if not rem_params:
                binding_list = [base]
            else:
                rng = np.random.default_rng(self.seed)
                binding_list = [
                    {
                        **base,
                        **{
                            name: float(val)
                            for name, val in zip(
                                rem_params,
                                rng.uniform(0.0, 2.0 * np.pi, len(rem_params)),
                                strict=False,
                            )
                        },
                    }
                    for _ in range(self.n_random_params)
                ]
        else:
            binding_list = [
                {str(k): self._validate_binding_value(v) for k, v in b.items()} for b in bindings
            ]
            if not binding_list:
                raise ValidationError("bindings sequence must not be empty.")

        min_f_pro = 1.0
        worst_op_norm = -1.0
        worst_phase = 0.0
        worst_witness: np.ndarray | None = None
        worst_binding: dict[str, float] = {}

        for b in binding_list:
            bound_a = _bind_available(c_a, b)
            bound_b = _bind_available(c_b, b)
            u_a = _circuit_unitary_tensor(bound_a)
            u_b = _circuit_unitary_tensor(bound_b)

            tau = np.vdot(u_a, u_b)
            f_pro = min(1.0, float((abs(tau) / dim) ** 2))
            phase = float(np.angle(tau)) if abs(tau) > 1e-15 else 0.0
            delta = u_b - np.exp(1.0j * phase) * u_a
            _, svals, vh = np.linalg.svd(delta, full_matrices=False)
            op_norm = float(svals[0])

            min_f_pro = min(min_f_pro, f_pro)
            if op_norm > worst_op_norm:
                worst_op_norm = op_norm
                worst_phase = phase
                worst_witness = vh[0].conj()
                worst_binding = dict(b)

        is_equiv = worst_op_norm <= eff_atol
        return EquivalenceReport(
            equivalent=is_equiv,
            process_fidelity=min_f_pro,
            global_phase_diff=worst_phase,
            operator_norm_diff=worst_op_norm,
            max_error=worst_op_norm,
            witness_state=None if is_equiv else worst_witness,
            details={
                "num_qubits": n,
                "tested_bindings": len(binding_list),
                "worst_binding": worst_binding,
            },
        )

    def check_observable_equivalence(
        self,
        circuit_a: Circuit | str | Any,
        circuit_b: Circuit | str | Any,
        observable: str | PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian,
        *,
        n_random_params: int | None = None,
        atol: float | None = None,
        seed: int | None = None,
    ) -> EquivalenceReport:
        """Verify observable expectation equivalence after DAG lightcone pruning."""
        eff_n_params = self.n_random_params if n_random_params is None else n_random_params
        if isinstance(eff_n_params, bool) or not isinstance(eff_n_params, int) or eff_n_params < 1:
            raise ValidationError("n_random_params must be >= 1.")
        eff_atol = self.atol if atol is None else self._validate_atol(atol)

        c_a = _normalize_circuit(circuit_a)
        c_b = _normalize_circuit(circuit_b)
        if c_a.num_qubits != c_b.num_qubits:
            raise ValidationError(f"Qubit count mismatch: {c_a.num_qubits} != {c_b.num_qubits}.")

        obs = _parse_observable(observable, c_a.num_qubits)
        target_qubits = sorted({q for term in _pauli_terms(obs) for q, _ in _pauli_sites(term)})

        if not target_qubits:
            return EquivalenceReport(
                equivalent=True,
                process_fidelity=None,
                global_phase_diff=None,
                operator_norm_diff=None,
                max_error=0.0,
                witness_state=None,
                details={
                    "tested_bindings": 0,
                    "target_qubits": (),
                    "note": "identity_observable",
                },
            )

        lc_a = lightcone_reduce(c_a, target_qubits)
        lc_b = lightcone_reduce(c_b, target_qubits)
        obs_a = _remap_observable(obs, lc_a.qubit_map)
        obs_b = _remap_observable(obs, lc_b.qubit_map)

        all_params = sorted(
            set(lc_a.reduced_circuit.parameters) | set(lc_b.reduced_circuit.parameters)
        )
        if not all_params:
            binding_list: list[dict[str, float]] = [{}]
        else:
            effective_seed = self.seed if seed is None else self._validate_seed(seed)
            rng = np.random.default_rng(effective_seed)
            binding_list = [
                {
                    name: float(val)
                    for name, val in zip(
                        all_params, rng.uniform(0.0, 2.0 * np.pi, len(all_params)), strict=False
                    )
                }
                for _ in range(eff_n_params)
            ]

        max_err = 0.0
        worst_pair: tuple[float, float] = (0.0, 0.0)
        worst_binding: dict[str, float] = {}

        for b in binding_list:
            bound_a = _bind_available(lc_a.reduced_circuit, b)
            bound_b = _bind_available(lc_b.reduced_circuit, b)
            val_a = float(expectation(bound_a, obs_a))
            val_b = float(expectation(bound_b, obs_b))
            err = abs(val_a - val_b)
            if err >= max_err:
                max_err = err
                worst_pair = (val_a, val_b)
                worst_binding = dict(b)

        is_equiv = max_err <= eff_atol
        return EquivalenceReport(
            equivalent=is_equiv,
            process_fidelity=None,
            global_phase_diff=None,
            operator_norm_diff=None,
            max_error=max_err,
            witness_state=None,
            details={
                "tested_bindings": len(binding_list),
                "target_qubits": tuple(target_qubits),
                "active_qubits_a": lc_a.active_qubits,
                "active_qubits_b": lc_b.active_qubits,
                "reduction_ratio_a": lc_a.reduction_ratio,
                "reduction_ratio_b": lc_b.reduction_ratio,
                "worst_binding": worst_binding,
                "worst_values": worst_pair,
            },
        )


__all__ = [
    "CircuitEquivalenceChecker",
    "EquivalenceReport",
    "LightConeReport",
    "lightcone_reduce",
]
