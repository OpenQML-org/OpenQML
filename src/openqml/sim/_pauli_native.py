"""Pack active wires and gate steps for the shared sparse Rust kernels."""

import math

import numpy as np

from ..ir.parameters import real
from ._rust import REWIND_GATE_DTYPE, _set_bits
from .pauli import _CLIFFORD, _ROTATIONS, _clifford_table

_AXIS = {"X": 1, "Z": 2, "Y": 3}


def pack_bitstrings(values, blocks):
    packed = b"".join(value.to_bytes(8 * blocks, "little") for value in values)
    return np.frombuffer(packed, dtype="<u8").reshape(-1, blocks)


class PackedPauliCircuit:
    def __init__(self, operations, wires):
        self.positions = {wire: index for index, wire in enumerate(sorted(wires))}
        self.blocks = max(1, (len(wires) + 63) // 64)
        self._identity_layout = all(wire == index for wire, index in self.positions.items())
        self.gates = np.zeros(3 * len(operations), dtype=REWIND_GATE_DTYPE)
        self.steps = np.empty(len(operations) + 1, dtype=np.uintp)
        self.steps[0] = 0
        self.parameters = []
        count = 0
        for step, op in enumerate(reversed(operations), 1):
            name = op.name
            if name in {"id", "barrier"}:
                rotations = ()
            elif name in _CLIFFORD:
                gate = self.gates[count]
                gate["arity"] = len(op.qubits)
                gate["wires"][: len(op.qubits)] = [self.positions[q] for q in op.qubits]
                table = _clifford_table(name)
                gate["table"][: len(table)] = [(target + 1) * sign for target, sign in table]
                count += 1
                rotations = ()
            elif name == "u":
                theta, phi, lam = op.params
                rotations = (("Z", phi), ("Y", theta), ("Z", lam))
            elif name in {"t", "tdg"}:
                rotations = (("Z", math.pi / 4 if name == "t" else -math.pi / 4),)
            else:
                rotations = ((_ROTATIONS[name], op.params[0]),)
            for axis, angle in rotations:
                gate = self.gates[count]
                gate["arity"] = len(op.qubits)
                gate["wires"][: len(op.qubits)] = [self.positions[q] for q in op.qubits]
                gate["axis"] = _AXIS[axis]
                self.parameters.append((count, angle))
                count += 1
            self.steps[step] = count
        self.gates = self.gates[:count].copy()
        self.gates.setflags(write=False)
        self.steps.setflags(write=False)

    @classmethod
    def compile(cls, circuit, extra_wires, *, fewer_than_blocks=None):
        operations = circuit.operations
        supported = _CLIFFORD | _ROTATIONS.keys() | {"barrier", "u", "t", "tdg"}
        if any(op.name not in supported for op in operations):
            return None
        wires = set(extra_wires)
        for op in operations:
            if op.name not in {"id", "barrier"}:
                wires.update(op.qubits)
        blocks = max(1, (len(wires) + 63) // 64)
        if fewer_than_blocks is not None and blocks >= fewer_than_blocks:
            return None
        return cls(operations, wires)

    def angles(self, bindings):
        result = np.zeros(len(self.gates), dtype=np.float64)
        for index, p in self.parameters:
            result[index] = real(p.evaluate(bindings) if hasattr(p, "evaluate") else p)
        return result

    def mask(self, mask):
        if self._identity_layout:
            return mask
        return sum(1 << self.positions[q] for q in _set_bits(mask))

    def words(self, keys):
        # Store x and z together in each 64-qubit block.
        packed = pack_bitstrings((self.mask(mask) for key in keys for mask in key), self.blocks)
        pairs = packed.reshape(len(keys), 2, self.blocks).transpose(0, 2, 1)
        return np.ascontiguousarray(pairs.reshape(len(keys), 2 * self.blocks))

    def scratch_slots(self, available):
        return max(0, available // (256 + 64 * self.blocks))
