"""Symmetry-equivariant quantum neural network ansatzes and Reynolds twirling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Parameter

SymmetryKind = Literal["su2", "z2_flip", "z2_parity", "sn"]
TopologyKind = Literal["ring", "line", "all_to_all"]


def _edges_for_topology(num_qubits: int, topology: TopologyKind) -> list[tuple[int, int]]:
    if num_qubits < 2:
        return []
    if topology == "line":
        return [(i, i + 1) for i in range(num_qubits - 1)]
    if topology == "ring":
        edges = [(i, i + 1) for i in range(num_qubits - 1)]
        if num_qubits > 2:
            edges.append((num_qubits - 1, 0))
        return edges
    if topology == "all_to_all":
        return [(i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits)]
    raise ValidationError(
        f"Unsupported topology {topology!r}. Expected 'ring', 'line', or 'all_to_all'."
    )


def equivariant_ansatz(
    num_qubits: int,
    symmetry: SymmetryKind = "su2",
    *,
    depth: int = 2,
    topology: TopologyKind = "ring",
    prefix: str = "theta",
) -> Circuit:
    """Build a symmetry-equivariant parameterized quantum circuit.

    Supported symmetries (Nguyen et al., PRX Quantum 2024; Schatzki et al., 2024):
    - ``"su2"``: Global SU(2) spin-rotation symmetry via Heisenberg exchange
      exp(-i theta/2 (XX + YY + ZZ)) = RXX(theta) RYY(theta) RZZ(theta) on each edge.
    - ``"z2_flip"``: Global bit-flip symmetry X^{\\otimes n} using {RX, RZZ}.
    - ``"z2_parity"``: Global parity symmetry Z^{\\otimes n} using {RZ, RXX+RYY}.
    - ``"sn"``: Full qubit-permutation symmetry S_n with tied layer parameters
      (dim(g) = O(n^3), polynomial-dimensional dynamical Lie algebra mitigating exponential
      gradient concentration under matching observables).
    """
    if (
        isinstance(num_qubits, (bool, np.bool_))
        or not isinstance(num_qubits, (int, np.integer))
        or int(num_qubits) < 1
    ):
        raise ValidationError("num_qubits must be an integer >= 1.")
    if (
        isinstance(depth, (bool, np.bool_))
        or not isinstance(depth, (int, np.integer))
        or int(depth) < 1
    ):
        raise ValidationError("depth must be an integer >= 1.")
    num_qubits = int(num_qubits)
    depth = int(depth)

    circuit = Circuit(num_qubits)
    edges = _edges_for_topology(num_qubits, topology)
    p_idx = 0

    def _param() -> Parameter:
        nonlocal p_idx
        p = Parameter(f"{prefix}_{p_idx}")
        p_idx += 1
        return p

    if symmetry == "su2":
        if num_qubits < 2:
            raise ValidationError("SU(2)-equivariant ansatz requires at least 2 qubits.")
        for _ in range(depth):
            for i, j in edges:
                theta = _param()
                # XX, YY, ZZ mutually commute on the same pair (i, j)
                circuit = circuit.rxx(theta, i, j).ryy(theta, i, j).rzz(theta, i, j)
        return circuit

    if symmetry == "z2_flip":
        for _ in range(depth):
            for q in range(num_qubits):
                circuit = circuit.rx(_param(), q)
            for i, j in edges:
                circuit = circuit.rzz(_param(), i, j)
        return circuit

    if symmetry == "z2_parity":
        for _ in range(depth):
            for q in range(num_qubits):
                circuit = circuit.rz(_param(), q)
            for i, j in edges:
                theta = _param()
                # XX + YY commutes with Z_i Z_j and preserves Hamming weight parity
                circuit = circuit.rxx(theta, i, j).ryy(theta, i, j)
        return circuit

    if symmetry == "sn":
        # Permutation-equivariant S_n ansatz: all single-qubit gates share one
        # parameter per axis, and all pairs share one parameter per layer.
        all_edges = _edges_for_topology(num_qubits, "all_to_all")
        for _ in range(depth):
            tx = _param()
            for q in range(num_qubits):
                circuit = circuit.rx(tx, q)
            tz = _param()
            for q in range(num_qubits):
                circuit = circuit.rz(tz, q)
            if all_edges:
                tzz = _param()
                for i, j in all_edges:
                    circuit = circuit.rzz(tzz, i, j)
        return circuit

    raise ValidationError(
        f"Unsupported symmetry {symmetry!r}. Expected 'su2', 'z2_flip', 'z2_parity', or 'sn'."
    )


def _permute_pauli(paulis: str, perm: Sequence[int]) -> str:
    return "".join(paulis[i] for i in perm)


def twirl_observable(
    observable: PauliString | Hamiltonian,
    symmetry: Literal["z2_flip", "z2_parity", "sn"],
) -> Hamiltonian:
    """Project an observable onto the symmetry-invariant subspace via Reynolds twirling.

    T_S(O) = (1/|S|) sum_{s in S} R(s) O R^dag(s).
    """
    if not isinstance(observable, (PauliString, Hamiltonian)):
        raise ValidationError(
            f"observable must be a PauliString or Hamiltonian; got {type(observable).__name__}."
        )
    terms = (observable,) if isinstance(observable, PauliString) else observable.terms
    if not terms:
        return Hamiltonian(())
    n = len(terms[0].paulis)
    accum: dict[str, complex] = {}

    if symmetry == "z2_flip":
        # Conjugating by X^{\\otimes n} flips sign of Y and Z on every qubit.
        for term in terms:
            yz_count = sum(1 for ch in term.paulis if ch in {"Y", "Z"})
            if yz_count % 2 == 0:
                accum[term.paulis] = accum.get(term.paulis, 0.0) + term.coefficient
    elif symmetry == "z2_parity":
        # Conjugating by Z^{\\otimes n} flips sign of X and Y on every qubit.
        for term in terms:
            xy_count = sum(1 for ch in term.paulis if ch in {"X", "Y"})
            if xy_count % 2 == 0:
                accum[term.paulis] = accum.get(term.paulis, 0.0) + term.coefficient
    elif symmetry == "sn":
        # Average over all unique qubit permutations (orbit of each Pauli word).
        from itertools import permutations

        if n > 8:
            raise ValidationError("Exact S_n twirling supports up to 8 qubits.")
        perms = list(permutations(range(n)))
        inv_size = 1.0 / len(perms)
        for term in terms:
            for perm in perms:
                p_str = _permute_pauli(term.paulis, perm)
                accum[p_str] = accum.get(p_str, 0.0) + term.coefficient * inv_size
    else:
        raise ValidationError(
            f"Unsupported symmetry {symmetry!r}. Expected 'z2_flip', 'z2_parity', or 'sn'."
        )

    out_terms = tuple(
        PauliString(p, float(np.real(c)) if abs(np.imag(c)) < 1e-12 else c)
        for p, c in sorted(accum.items())
        if abs(c) > 1e-12
    )
    if not out_terms:
        return Hamiltonian((PauliString("I" * n, 0.0),))
    return Hamiltonian(out_terms)


__all__ = [
    "SymmetryKind",
    "TopologyKind",
    "equivariant_ansatz",
    "twirl_observable",
]
