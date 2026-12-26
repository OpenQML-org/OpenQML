"""Shape-only gate decomposition counting for execution admission."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from ..compute.kernel import check_qubit_memory_budget
from ..errors import ResourceError, ValidationError
from ..ir.core import GATES, UNITARY_GATES, integer

# Alternative exact gate identities (up to global phase). Each tuple is a
# multiset of children, never an instantiated circuit or parameter tensor.
DEFAULT_DECOMPOSITION_RULES: Mapping[str, tuple[tuple[str, ...], ...]] = MappingProxyType(
    {
        "id": ((),),
        "swap": (("cx", "cx", "cx"),),
        "iswap": (("s", "s", "h", "cx", "cx", "h"),),
        "cx": (("h", "cz", "h"),),
        "cz": (("h", "cx", "h"),),
        "cy": (("sdg", "cx", "s"),),
        "ch": (("ry", "cz", "ry"), ("s", "h", "t", "cx", "tdg", "h", "sdg")),
        "cp": (("p", "cx", "p", "cx", "p"), ("rz", "cx", "rz", "cx", "rz")),
        "crz": (("rz", "cx", "rz", "cx"),),
        "crx": (("h", "crz", "h"),),
        "cry": (("ry", "cx", "ry", "cx"),),
        "rzz": (("cx", "rz", "cx"),),
        "rxx": (("h", "h", "rzz", "h", "h"),),
        "ryy": (("sx", "sx", "rzz", "sxdg", "sxdg"),),
        "h": (("rz", "sx", "rz"), ("s", "sx", "s"), ("rz", "rx", "rz")),
        "p": (("rz",),),
        "rz": (("p",),),
        "u": (("rz", "ry", "rz"),),
        "rx": (("h", "rz", "h"),),
        "ry": (("sdg", "rx", "s"), ("sx", "rz", "sxdg")),
        "x": (("rx",), ("h", "z", "h"), ("sx", "sx")),
        "y": (("ry",), ("s", "x", "sdg")),
        "z": (("rz",), ("s", "s")),
        "s": (("rz",), ("t", "t")),
        "sdg": (("rz",), ("tdg", "tdg")),
        "t": (("rz",),),
        "tdg": (("rz",),),
        "sx": (("rx",), ("h", "s", "h")),
        "sxdg": (("rx",), ("h", "sdg", "h"), ("x", "sx"), ("rz", "sx", "rz")),
        "ccx": (
            ("h", "h", "cx", "cx", "cx", "cx", "cx", "cx", "t", "t", "t", "t", "tdg", "tdg", "tdg"),
        ),
        "cswap": (("cx", "ccx", "cx"),),
    }
)

_RULES = DEFAULT_DECOMPOSITION_RULES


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


def _merge_rules(
    rules: Mapping[str, Sequence[Sequence[str]]] | None,
    *,
    merge_default_rules: bool,
) -> dict[str, tuple[tuple[str, ...], ...]]:
    merged: dict[str, list[tuple[str, ...]]] = {}
    if merge_default_rules:
        for name, alts in DEFAULT_DECOMPOSITION_RULES.items():
            merged[name] = list(alts)
    if rules is None:
        return {k: tuple(v) for k, v in merged.items()}
    if not isinstance(rules, Mapping):
        raise ValidationError("Decomposition rules must be a mapping from gate name to sequences.")
    for name, alts in rules.items():
        if not isinstance(name, str) or not name:
            raise ValidationError(f"Invalid rule gate name {name!r}.")
        if isinstance(alts, (str, bytes)) or not isinstance(alts, Sequence):
            raise ValidationError(f"Decomposition alternatives for {name!r} must be a sequence.")
        parsed: list[tuple[str, ...]] = []
        for alt in alts:
            if isinstance(alt, (str, bytes)) or not isinstance(alt, Sequence):
                raise ValidationError(
                    f"Each decomposition for {name!r} must be a sequence of gate names."
                )
            children = tuple(alt)
            if any(not isinstance(c, str) or not c for c in children):
                raise ValidationError(f"Invalid child gate name in decomposition of {name!r}.")
            parsed.append(children)
        existing = merged.setdefault(name, [])
        for item in parsed:
            if item not in existing:
                existing.append(item)
    return {k: tuple(v) for k, v in merged.items()}


def estimate_abstract(
    num_qubits,
    gate_counts,
    *,
    target_costs,
    batch_size=1,
    max_memory_mb=256,
    max_operations=100_000,
    max_qubits=None,
    rules=None,
    merge_default_rules=True,
    memory_copies=4,
):
    """Optimize abstract gate counts over default and/or custom decomposition identities.

    All target costs are positive integer weights. Counts are exact for the
    selected local identities; no value-dependent cancellation, connectivity,
    depth, ancilla allocation or full process-memory prediction is implied.
    """
    width = integer(num_qubits, "num_qubits", 1)
    batch = integer(batch_size, "batch_size", 1)
    op_limit = integer(max_operations, "max_operations", 1)
    copies = integer(memory_copies, "memory_copies", 1)
    if (
        not isinstance(gate_counts, Mapping)
        or not isinstance(target_costs, Mapping)
        or not target_costs
    ):
        raise ValidationError("Supply source gate counts and nonempty target gate costs.")
    active_rules = _merge_rules(rules, merge_default_rules=merge_default_rules)
    custom_names = set()
    if rules is not None:
        custom_names.update(rules.keys())
        for alts in rules.values():
            for alt in alts:
                custom_names.update(alt)
    costs = {}
    for gate, cost in target_costs.items():
        if gate not in UNITARY_GATES and gate not in custom_names:
            raise ValidationError(f"Unsupported target gate {gate!r}.")
        costs[gate] = integer(cost, "target cost", 1)
    source = {}
    for gate, count in gate_counts.items():
        known_builtin = gate in UNITARY_GATES and GATES[gate][0] is not None
        if not known_builtin and gate not in custom_names and gate not in costs:
            raise ValidationError(f"Unsupported abstract gate {gate!r}.")
        count = integer(count, "gate count")
        if count and known_builtin and GATES[gate][0] > width:
            raise ValidationError(f"Gate {gate!r} exceeds the circuit width.")
        if count:
            source[gate] = count
    best = {name: (cost, Counter({name: 1})) for name, cost in costs.items()}
    # A minimum-cost finite derivation never needs a repeated nonterminal on
    # a path: all leaves have positive cost, so cycles cannot improve it.
    for _ in range(len(active_rules) + 1):
        changed = False
        for name, alternatives in active_rules.items():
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
                copies=copies * batch,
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
