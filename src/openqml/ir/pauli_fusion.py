"""Exact rotation fusion through commuting Pauli words and Clifford frames."""

from dataclasses import dataclass, replace

import numpy as np

from ..errors import BackendError, ResourceError, ValidationError
from ..sim import _rust
from ..sim.pauli import _CLIFFORD, _ROTATIONS, _clifford, _clifford_table
from .compiler import _check_circuit_limits, _sum_angles, circuit_stats, simplify
from .core import integer
from .parameters import expression

_GADGETS = frozenset({"rx", "ry", "rz", "rxx", "ryy", "rzz"})
_ZERO_EXPR = expression(0)
_AXIS_DIGITS = {"X": 1, "Y": 3, "Z": 2}


def _qubit_mask(qubits):
    n = len(qubits)
    if n == 1:
        return 1 << qubits[0]
    if n == 2:
        return (1 << qubits[0]) | (1 << qubits[1])
    mask = 0
    for q in qubits:
        mask |= 1 << q
    return mask


def _generator(op):
    axis = _ROTATIONS[op.name]
    mask = _qubit_mask(op.qubits)
    return (mask if axis != "Z" else 0), (mask if axis != "X" else 0)


@dataclass(frozen=True)
class PauliFusionResult:
    circuit: object
    before: object
    after: object
    fused_rotations: int
    conjugations: int
    work: int


def _native_fusion(circuit, kernel, max_work):
    ops = circuit.operations
    wires = {q for op in ops if op.name in _GADGETS or op.name in _CLIFFORD for q in op.qubits}
    positions = {wire: index for index, wire in enumerate(sorted(wires))}
    gates = np.zeros(len(ops), dtype=_rust.REWIND_GATE_DTYPE)
    output = list(ops)
    for gate, op in zip(gates, ops, strict=True):
        name = op.name
        if name in _GADGETS and op.params[0] == _ZERO_EXPR:
            gate["axis"] = 1
            continue
        if name in _GADGETS:
            gate["axis"] = _AXIS_DIGITS[_ROTATIONS[name]]
        elif name in _CLIFFORD:
            table = _clifford_table(name)
            gate["table"][: len(table)] = [(target + 1) * sign for target, sign in table]
        else:
            continue
        gate["arity"] = len(op.qubits)
        gate["wires"][: len(op.qubits)] = [positions[q] for q in op.qubits]

    def merge(previous, incoming, sign):
        op = output[previous]
        angle = _sum_angles((op.params[0], sign * ops[incoming].params[0]))
        if angle == _ZERO_EXPR:
            return True
        output[previous] = replace(op, params=(angle,))
        return False

    keep, fused, conjugations, work = _rust.fuse_rotations(
        kernel, gates, len(wires), max_work, merge
    )
    before = circuit_stats(circuit)
    candidate = (
        circuit
        if keep.all()
        else replace(
            circuit,
            operations=tuple(op for op, retained in zip(output, keep, strict=True) if retained),
        )
    )
    result = simplify(candidate)
    after = before if result is circuit else circuit_stats(result)
    return PauliFusionResult(result, before, after, fused, conjugations, work)


def fuse_pauli_rotations(circuit, *, max_work=1_000_000, max_operations=100_000, backend="auto"):
    """Fuse equal Pauli rotations across exact Clifford conjugations.

    Binary symplectic masks avoid matrices of size 2**n. An incoming rotation
    moves left only through commuting rotations or fixed Clifford gates. Its
    signed generator is tracked in the Clifford frame until a matching gate
    is found. Fusion preserves exact angles and uses the existing gate order.
    Barriers and unsupported gates stop the search.
    The indexed Rust pass charges work for dependency lookups and skips
    operations on disjoint wires.
    """
    max_work = integer(max_work, "max_work", 1)
    _check_circuit_limits(circuit, max_operations=max_operations)
    if circuit.has_effects:
        raise ValidationError("Pauli fusion requires a unitary circuit without effects.")
    if backend not in ("auto", "rust", "python"):
        raise ValidationError("backend must be 'auto', 'rust', or 'python'.")
    if backend == "rust" or (backend == "auto" and len(circuit.operations) >= 64):
        kernel = _rust.fusion_kernel()
        if kernel is not None:
            return _native_fusion(circuit, kernel, max_work)
        if backend == "rust":
            raise BackendError("The Rust Pauli fusion pass is unavailable.")

    # Parallel arrays cache per-entry metadata (kind, Pauli masks, Clifford tables)
    # so backward scans never recompute generators, masks, or table lookups.
    # kind: 0 = blocker, 1 = gadget, 2 = clifford, -1 = deleted
    output = []
    kinds = []
    meta = []

    work = 0
    fused = 0
    conjugations = 0
    last_blocker = -1
    active_gadgets = 0
    changed = False
    has_removed = False

    for op in circuit.operations:
        name = op.name
        if name not in _GADGETS:
            if name in _CLIFFORD:
                output.append(op)
                kinds.append(2)
                meta.append((op.qubits, _clifford_table(name), _qubit_mask(op.qubits)))
            else:
                last_blocker = len(output)
                active_gadgets = 0
                output.append(op)
                kinds.append(0)
                meta.append(None)
            continue

        param0 = op.params[0]
        if param0 == _ZERO_EXPR:
            changed = True
            continue

        orig_x, orig_z = _generator(op)
        orig_support = orig_x | orig_z
        x, z, support = orig_x, orig_z, orig_support
        sign = 1
        matched = False

        if active_gadgets > 0:
            stop = last_blocker - 1 if last_blocker >= 0 else -1
            for i in range(len(output) - 1, stop, -1):
                work += 1
                if work > max_work:
                    raise ResourceError("Pauli fusion exceeds max_work.")
                kind = kinds[i]
                if kind == -1:
                    continue
                if kind == 1:
                    gx, gz, prev_support = meta[i]
                    if (support & prev_support) == 0:
                        continue
                    if x == gx and z == gz:
                        previous = output[i]
                        angle = _sum_angles((previous.params[0], sign * param0))
                        if angle == _ZERO_EXPR:
                            output[i] = None
                            kinds[i] = -1
                            active_gadgets -= 1
                            has_removed = True
                        else:
                            output[i] = replace(previous, params=(angle,))
                        fused += 1
                        matched = True
                        changed = True
                        break
                    if ((x & gz).bit_count() + (z & gx).bit_count()) & 1:
                        break
                elif kind == 2:
                    qubits, table, prev_support = meta[i]
                    if (support & prev_support) == 0:
                        continue
                    (x, z), factor = _clifford(x, z, qubits, table)
                    support = x | z
                    sign *= factor
                    conjugations += 1
                else:
                    break

        if not matched:
            output.append(op)
            kinds.append(1)
            meta.append((orig_x, orig_z, orig_support))
            active_gadgets += 1

    before_stats = circuit_stats(circuit)
    if not changed:
        result = simplify(circuit)
    elif has_removed:
        result = simplify(replace(circuit, operations=tuple(op for op in output if op is not None)))
    else:
        result = simplify(replace(circuit, operations=tuple(output)))

    after_stats = before_stats if result is circuit else circuit_stats(result)
    return PauliFusionResult(result, before_stats, after_stats, fused, conjugations, work)
