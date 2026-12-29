"""Trainable OpenQML layers for quantum AI circuits."""

from __future__ import annotations

from collections.abc import Iterable

from ..errors import ResourceError, ValidationError
from ..ir._serialization import resolve_operation_limit
from ..ir.core import CircuitBuilder, integer
from ..ir.observables import Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString
from ..ir.parameters import Parameter
from ..qml.layers import LayerSpec
from .primitives import _append_ansatz


def hardware_efficient_layer_spec(
    num_qubits: int,
    layers: int = 1,
    *,
    input_layers: int = 0,
    observables: Iterable[PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian]
    | None = None,
    max_operations: int | None = None,
) -> LayerSpec:
    """Build the character encoder's RZ–RY–RZ and CNOT-ring circuit as a layer.

    For angles with shape (layers, num_qubits, 3), flatten the first
    ``input_layers`` slices as inputs and the remaining slices as weights.
    Each triple is ordered (phi, theta, omega). By default all angles are
    trainable and the layer reads Z on each wire in ascending order.
    """
    n = integer(num_qubits, "num_qubits", 1)
    layers = integer(layers, "layers", 1)
    input_layers = integer(input_layers, "input_layers")
    if input_layers > layers:
        raise ValidationError("input_layers cannot exceed layers.")
    gates = layers * n * (4 if n > 1 else 3)
    if gates > resolve_operation_limit(max_operations):
        raise ResourceError("Quantum AI layer construction exceeds max_operations.")

    count = 3 * n * layers
    digits = len(str(count - 1))
    names = tuple(f"angle_{i:0{digits}d}" for i in range(count))

    def rotations(layer):
        for wire in range(n):
            first = 3 * (layer * n + wire)
            yield tuple(Parameter(name) for name in names[first : first + 3])

    builder = CircuitBuilder(n)
    _append_ansatz(builder, (rotations(layer) for layer in range(layers)))
    if observables is None:
        observables = tuple(SparsePauliString(n, {wire: "Z"}) for wire in range(n))
    split = 3 * n * input_layers
    return LayerSpec(builder.build(), names[:split], names[split:], observables)
