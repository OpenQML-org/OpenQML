"""Convert real Pauli operators between OpenFermion and the sparse IR."""

import math

from ...errors import ValidationError
from ...ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from ._common import dependency


def from_openfermion(operator, *, num_qubits=None):
    """Keep the width explicit when the operator omits trailing identity wires."""
    sdk = dependency("openfermion", "openfermion")
    if not isinstance(operator, sdk.QubitOperator):
        raise ValidationError("Expected an OpenFermion QubitOperator.")
    if num_qubits is None:
        num_qubits = max((wire + 1 for word in operator.terms for wire, _ in word), default=1)
    terms = []
    for word, weight in operator.terms.items():
        if isinstance(weight, (bool, str, bytes)):
            raise ValidationError("OpenFermion Pauli coefficients must be numeric.")
        try:
            weight = complex(weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError("OpenFermion Pauli coefficients must be numeric.") from exc
        if not (math.isfinite(weight.real) and math.isfinite(weight.imag)):
            raise ValidationError("OpenFermion Pauli coefficients must be finite.")
        if abs(weight.imag) > 1e-12:
            raise ValidationError("An OpenQML observable requires real Pauli coefficients.")
        terms.append(SparsePauliString(num_qubits, word, weight.real))
    return SparseHamiltonian(tuple(terms) or (SparsePauliString(num_qubits, (), 0),))


def to_openfermion(observable):
    """Export a Pauli observable without expanding identity strings."""
    if not isinstance(observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        raise ValidationError("Expected an OpenQML Pauli observable.")
    sdk = dependency("openfermion", "openfermion")
    result = sdk.QubitOperator()
    for term in _pauli_terms(observable):
        if term.coefficient:
            result += sdk.QubitOperator(_pauli_sites(term), term.coefficient)
    return result
