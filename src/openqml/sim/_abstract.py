"""Shape-only gate decomposition counting for execution admission."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..compute.kernel import check_qubit_memory_budget
from ..errors import ResourceError, ValidationError
from ..ir.core import GATES, UNITARY_GATES, integer

# Alternative exact gate identities (up to global phase). Each tuple is a
# multiset of children, never an instantiated circuit or parameter tensor.
_RULES = {
    "id": ((),),
    "swap": (("cx", "cx", "cx"),),
    "cx": (("h", "cz", "h"),),
    "cz": (("h", "cx", "h"),),
    "cy": (("sdg", "cx", "s"),),
    "rzz": (("cx", "rz", "cx"),),
    "rxx": (("h", "h", "rzz", "h", "h"),),
    "ryy": (("sx", "sx", "rzz", "sxdg", "sxdg"),),
    "p": (("rz",),),
    "u": (("rz", "ry", "rz"),),
    "rx": (("h", "rz", "h"),),
    "ry": (("sdg", "rx", "s"), ("sx", "rz", "sxdg")),
    "x": (("rx",), ("h", "z", "h")),
    "y": (("ry",), ("s", "x", "sdg")),
    "z": (("rz",), ("s", "s")),
    "s": (("rz",), ("t", "t")),
    "sdg": (("rz",), ("tdg", "tdg")),
    "t": (("rz",),),
    "tdg": (("rz",),),
    "sx": (("rx",), ("h", "s", "h")),
    "sxdg": (("rx",), ("h", "sdg", "h")),
    "ccx": (
        ("h", "h", "cx", "cx", "cx", "cx", "cx", "cx", "t", "t", "t", "t", "tdg", "tdg", "tdg"),
    ),
}


@dataclass(frozen=True)
class AbstractCircuitEstimate:
    num_qubits: int
    source_operations: int
    target_operations: int
    weighted_cost: int
    gate_counts: Mapping[str, int]
    statevector_fits: bool
    density_fits: bool
    within_operation_budget: bool


def estimate_abstract(
    num_qubits,
    gate_counts,
    *,
    target_costs,
    batch_size=1,
    max_memory_mb=256,
    max_operations=100_000,
    max_qubits=None,
):
    """Optimize abstract gate counts over supported decomposition identities.

    All target costs are positive integer weights. Counts are exact for the
    selected local identities; no value-dependent cancellation, connectivity,
    depth, ancilla allocation or full process-memory prediction is implied.
    """
    width = integer(num_qubits, "num_qubits", 1)
    batch = integer(batch_size, "batch_size", 1)
    op_limit = integer(max_operations, "max_operations", 1)
    if (
        not isinstance(gate_counts, Mapping)
        or not isinstance(target_costs, Mapping)
        or not target_costs
    ):
        raise ValidationError("Supply source gate counts and nonempty target gate costs.")
    costs = {}
    for gate, cost in target_costs.items():
        if gate not in UNITARY_GATES:
            raise ValidationError(f"Unsupported target gate {gate!r}.")
        costs[gate] = integer(cost, "target cost", 1)
    source = {}
    for gate, count in gate_counts.items():
        if gate not in UNITARY_GATES or GATES[gate][0] is None:
            raise ValidationError(f"Unsupported abstract gate {gate!r}.")
        count = integer(count, "gate count")
        if count and GATES[gate][0] > width:
            raise ValidationError(f"Gate {gate!r} exceeds the circuit width.")
        if count:
            source[gate] = count
    best = {name: (cost, Counter({name: 1})) for name, cost in costs.items()}
    # A minimum-cost finite derivation never needs a repeated nonterminal on
    # a path: all leaves have positive cost, so cycles cannot improve it.
    for _ in range(len(_RULES) + 1):
        changed = False
        for name, alternatives in _RULES.items():
            for children in alternatives:
                if not all(child in best for child in children):
                    continue
                cost = sum(best[child][0] for child in children)
                if name in best and best[name][0] <= cost:
                    continue
                counts = Counter()
                for child in children:
                    counts.update(best[child][1])
                best[name] = cost, counts
                changed = True
        if not changed:
            break
    result = Counter()
    weighted = 0
    for name, multiplicity in source.items():
        if name not in best:
            raise ValidationError(f"No known decomposition of {name!r} into the selected basis.")
        cost, counts = best[name]
        weighted += cost * multiplicity
        for gate, count in counts.items():
            result[gate] += count * multiplicity

    def fits(exponent):
        if max_qubits is not None and width > max_qubits:
            return False
        try:
            check_qubit_memory_budget(
                width,
                exponent_scale=exponent,
                copies=4 * batch,
                max_memory_mb=max_memory_mb,
                max_qubits=max_qubits,
            )
        except ResourceError:
            return False
        return True

    total = sum(result.values())
    return AbstractCircuitEstimate(
        width,
        sum(source.values()),
        total,
        weighted,
        MappingProxyType(dict(result)),
        fits(1),
        fits(2),
        total <= op_limit,
    )
