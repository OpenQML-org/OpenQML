"""Canonical MPS with U(1) or parity charge sectors on every virtual bond."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.observables import _pauli_sites, _pauli_terms
from ._mps import MPSReadout, _routed, _schmidt_tail, _svd_gesdd
from ._mps_readout import _ELEMENTS


@dataclass(frozen=True)
class SymmetryMPSReadout(MPSReadout):
    """Readout and final bond dimensions keyed by charge in routed site order."""

    symmetry: str = "u1"
    total_charge: int = 0
    bond_sectors: tuple[tuple[tuple[int, int], ...], ...] = ()
    stored_elements: int = 0
    dense_elements: int = 0


def _slices(parts):
    start = 0
    cuts = {}
    for key, size in parts:
        cuts[key] = slice(start, start + size)
        start += size
    return cuts, start


def _size(site):
    return sum(block.size for block in site.values())


class _ChargeMPS:
    def __init__(self, bits, symmetry, bond_limit, memory, work):
        self.symmetry = symmetry
        self.bond_limit = bond_limit
        self.memory = memory
        self.work = work
        self.bonds = [{0: 1}]
        self.sites = []
        self.center = 0
        charge = 0
        unit = np.ones((1, 1), dtype=np.complex128)
        for bit in bits:
            self.sites.append({(charge, bit): unit})
            charge = self.charge(charge + bit)
            self.bonds.append({charge: 1})
        self.total_charge = charge
        self.elements = len(bits)
        self.blocks = len(bits)
        self.peak_bond = 1
        self.transfers = 0
        self.discarded = 0.0
        self.distance = 0.0

    def charge(self, number):
        return number if self.symmetry == "u1" else number % 2

    def admit(self, temporary, work):
        # Charge labels and small dense arrays need metadata in addition to data.
        if 64 * self.elements + 192 * self.blocks + 96 * temporary > self.memory:
            raise ResourceError("Symmetry MPS blocks exceed max_memory_mb.")
        self.work -= work
        if self.work < 0:
            raise ResourceError("Symmetry MPS exceeds max_work.")

    def replace(self, a, b, left, right, bond):
        self.elements += _size(left) + _size(right) - _size(self.sites[a]) - _size(self.sites[b])
        self.blocks += len(left) + len(right) - len(self.sites[a]) - len(self.sites[b])
        self.sites[a], self.sites[b] = left, right
        self.bonds[max(a, b)] = bond

    def move_center(self, target):
        step = 1 if self.center < target else -1
        for q in range(self.center, target, step):
            neighbor = q + step
            site, other = self.sites[q], self.sites[neighbor]
            workspace = 5 * (_size(site) + _size(other))
            self.admit(workspace, 1)
            groups = defaultdict(list)
            for (charge, bit), tile in site.items():
                sector = self.charge(charge + bit) if step == 1 else charge
                groups[sector].append(((charge, bit), tile if step == 1 else tile.T))
            new, factors, bond = {}, {}, {}
            for sector, blocks in groups.items():
                cuts, rows = _slices((key, tile.shape[0]) for key, tile in blocks)
                columns = blocks[0][1].shape[1]
                self.admit(workspace, rows * columns * min(rows, columns))
                qf, r = np.linalg.qr(
                    np.concatenate([tile for _, tile in blocks], axis=0), mode="reduced"
                )
                factors[sector] = r
                bond[sector] = qf.shape[1]
                for key, region in cuts.items():
                    new[key] = qf[region] if step == 1 else qf[region].T
            moved = {}
            for (charge, bit), tile in other.items():
                sector = charge if step == 1 else self.charge(charge + bit)
                r = factors.get(sector)
                if r is None:
                    # A neighboring split can discard every path through this sector.
                    continue
                self.admit(workspace, tile.size * r.shape[0])
                moved[charge, bit] = r @ tile if step == 1 else tile @ r.T
            self.replace(q, neighbor, new, moved, bond)
        self.center = target

    def apply_one(self, q, matrix):
        site = self.sites[q]
        self.admit(_size(site), _size(site))
        self.sites[q] = {key: matrix[key[1], key[1]] * tile for key, tile in site.items()}

    def apply_pair(self, a, matrix):
        b = a + 1
        self.move_center(a)
        left, right = self.sites[a], self.sites[b]
        row_groups, column_groups = defaultdict(list), defaultdict(list)
        for charge, size in self.bonds[a].items():
            for bit in (0, 1):
                row_groups[self.charge(charge + bit)].append(((charge, bit), size))
        for charge, size in self.bonds[b + 1].items():
            for bit in (0, 1):
                column_groups[self.charge(charge - bit)].append(((charge, bit), size))
        sectors = sorted(row_groups.keys() & column_groups.keys())
        rows = {s: _slices(row_groups[s]) for s in sectors}
        columns = {s: _slices(column_groups[s]) for s in sectors}
        elements = sum(rows[s][1] * columns[s][1] for s in sectors)
        self.admit(12 * elements, 1)
        blocks = {s: np.zeros((rows[s][1], columns[s][1]), dtype=np.complex128) for s in sectors}
        transitions = tuple(
            tuple(
                (p, q, matrix[2 * p + q, column])
                for p in (0, 1)
                for q in (0, 1)
                if matrix[2 * p + q, column] != 0
            )
            for column in range(4)
        )
        for (left_charge, p), first in left.items():
            mid = self.charge(left_charge + p)
            for q in (0, 1):
                other = right.get((mid, q))
                choices = transitions[2 * p + q]
                if other is None or not choices:
                    continue
                right_charge = self.charge(mid + q)
                self.admit(
                    12 * elements, first.shape[0] * other.shape[1] * (first.shape[1] + len(choices))
                )
                tile = first @ other
                for po, qo, coefficient in choices:
                    sector = self.charge(left_charge + po)
                    left_slice = rows[sector][0][left_charge, po]
                    right_slice = columns[sector][0][right_charge, qo]
                    blocks[sector][left_slice, right_slice] += coefficient * tile

        factors = {}
        weights = []
        for sector, block in blocks.items():
            if not np.any(block):
                continue
            m, n = block.shape
            self.admit(12 * elements, m * n * min(m, n))
            u, singular, vh = _svd_gesdd(block)
            factors[sector] = u, singular, vh
            weights.extend((float(s), sector, i) for i, s in enumerate(singular) if s > 0.0)
        weights.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
        if not weights:
            raise NumericalError("Symmetry MPS lost its normalized state.")
        keep = min(self.bond_limit, len(weights)) if self.bond_limit is not None else len(weights)
        kept_norm = math.hypot(*(value for value, _, _ in weights[:keep]))
        if not kept_norm or not math.isfinite(kept_norm):
            raise NumericalError("Symmetry MPS Schmidt weights exceed finite precision.")
        if keep < len(weights):
            ascending = np.asarray([s for s, _, _ in weights], dtype=np.float64)
            tail = _schmidt_tail(ascending)
            loss = min(1.0, float(tail[len(weights) - keep - 1] / tail[-1]))
            self.discarded += loss
            self.distance += math.asin(math.sqrt(loss))

        bond = {}
        for _, sector, index in weights[:keep]:
            bond[sector] = index + 1
        new_left, new_right = {}, {}
        for sector, size in bond.items():
            u, singular, vh = factors[sector]
            uf = u[:, :size]
            right_factor = (singular[:size] / kept_norm)[:, None] * vh[:size]
            for key, region in rows[sector][0].items():
                new_left[key] = np.ascontiguousarray(uf[region, :])
            for (_, bit), region in columns[sector][0].items():
                new_right[sector, bit] = np.ascontiguousarray(right_factor[:, region])
        self.replace(a, b, new_left, new_right, bond)
        self.peak_bond = max(self.peak_bond, keep)
        self.center = b

    def moment(self, word):
        if not word:
            return 1.0
        first = min(min(word), self.center)
        stop = 1 + max(max(word), self.center)
        count = sum(dimension * dimension for dimension in self.bonds[first].values())
        self.admit(count, count)
        # Canonical blocks outside this window contract to sector identities.
        env = {
            (charge, charge): np.eye(dimension, dtype=np.complex128)
            for charge, dimension in self.bonds[first].items()
        }
        for q in range(first, stop):
            self.transfers += 1
            site = self.sites[q]
            result = {}
            entries = 0
            resident = sum(value.size for value in env.values())
            for (bra_charge, ket_charge), value in env.items():
                for p, r, factor in _ELEMENTS[word.get(q, "I")]:
                    bra = site.get((bra_charge, p))
                    ket = site.get((ket_charge, r))
                    if bra is None or ket is None:
                        continue
                    key = self.charge(bra_charge + p), self.charge(ket_charge + r)
                    rows, columns = bra.shape[1], ket.shape[1]
                    temp = rows * (ket.shape[0] + 2 * columns)
                    self.admit(
                        resident + entries + temp, rows * ket.shape[0] * (bra.shape[0] + columns)
                    )
                    new = factor * (bra.conj().T @ value @ ket)
                    if key in result:
                        result[key] += new
                    else:
                        result[key] = new
                        entries += rows * columns
            env = result
            if not env:
                return 0.0
        return math.fsum(
            float(np.trace(tile).real) for (bra, ket), tile in env.items() if bra == ket
        )


def symmetry_mps_readout(
    circuit: Circuit,
    observables,
    *,
    initial_basis: str,
    symmetry: str = "u1",
    max_bond_dimension: int | None = None,
    max_memory_mb: float = 256,
    max_work: int = 100_000_000,
) -> SymmetryMPSReadout:
    """Evaluate a charge-preserving circuit from a computational-basis state.

    Bits follow the original wire order. U(1) conserves the number of ones,
    while Z2 conserves its parity. The bond rank is shared across all sectors.
    Schmidt loss is accumulated in canonical gauge to bound readout errors.
    """
    from .batch import _observables
    from .dense import _FIXED, _gate_matrix, _TensorOps

    if (
        not isinstance(circuit, Circuit)
        or circuit.has_effects
        or circuit.has_runtime_control
        or circuit.parameters
    ):
        raise ValidationError("Symmetry MPS requires a bound unitary circuit.")
    width = circuit.num_qubits
    if (
        not isinstance(initial_basis, str)
        or len(initial_basis) != width
        or set(initial_basis) - {"0", "1"}
    ):
        raise ValidationError("initial_basis needs one binary character per original wire.")
    if symmetry not in ("u1", "z2"):
        raise ValidationError("symmetry must be 'u1' or 'z2'.")
    bond_limit = (
        None if max_bond_dimension is None else integer(max_bond_dimension, "max_bond_dimension", 1)
    )
    work = integer(max_work, "max_work", 1)
    budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
    if (
        544 * width + 128 * len(circuit.operations) > budget
        or width + len(circuit.operations) > work
    ):
        raise ResourceError("Symmetry MPS circuit bookkeeping exceeds its budget.")
    observables = _observables(
        observables, (circuit,), max_items=min(work, budget // 8), allow_sparse=True
    )
    state = _ChargeMPS(
        tuple(map(int, initial_basis)),
        symmetry,
        bond_limit,
        budget - 288 * width - 128 * len(circuit.operations),
        work - width - len(circuit.operations),
    )
    charges = np.asarray([state.charge(x) for x in (0, 1, 1, 2)])
    forbidden = charges[:, None] != charges[None, :]
    order, swaps = list(range(width)), 0
    tensor_ops = _TensorOps()
    for op, wires in _routed(circuit, order):
        if op is None:
            swaps += 1
            state.admit(0, 1)
            matrix = _FIXED["swap"]
        else:
            matrix = _gate_matrix(
                op.name, tuple(param.evaluate({}) for param in op.params), tensor_ops, op.matrix
            )
        if len(wires) == 1:
            if matrix[0, 1] != 0 or matrix[1, 0] != 0:
                raise ValidationError(f"Gate {op.name!r} mixes {symmetry.upper()} charge sectors.")
            state.apply_one(wires[0], matrix)
        else:
            if np.any(matrix[forbidden] != 0):
                raise ValidationError(f"Gate {op.name!r} mixes {symmetry.upper()} charge sectors.")
            if wires[0] > wires[1]:
                matrix = matrix.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
            state.apply_pair(min(wires), matrix)
    positions = {wire: site for site, wire in enumerate(order)}
    moments = {(): 1.0}
    cache_bytes, cache_limit = 0, budget // 8
    values, bounds = [], []
    distance = math.sin(min(math.pi / 2, state.distance))
    for observable in observables:
        terms = []
        weight = []
        for term in _pauli_terms(observable):
            word = tuple((positions[q], axis) for q, axis in _pauli_sites(term))
            state.admit(0, 1 + len(word))
            value = moments.get(word)
            if value is None:
                value = state.moment(dict(word))
                entry_bytes = 192 + 64 * len(word)
                if cache_bytes + entry_bytes <= cache_limit:
                    moments[word] = value
                    cache_bytes += entry_bytes
            terms.append(term.coefficient * value)
            if word:
                weight.append(abs(term.coefficient))
        values.append(math.fsum(terms))
        bounds.append(2 * distance * math.fsum(weight))
    if not all(map(math.isfinite, (*values, *bounds))):
        raise NumericalError("Symmetry MPS readout produced nonfinite results.")
    dense_dimensions = [sum(bond.values()) for bond in state.bonds]
    dense = 2 * sum(
        left * right
        for left, right in zip(dense_dimensions[:-1], dense_dimensions[1:], strict=True)
    )
    return SymmetryMPSReadout(
        tuple(values),
        tuple(bounds),
        distance,
        state.peak_bond,
        swaps,
        simulated_wires=tuple(order),
        readout_transfers=state.transfers,
        discarded_weight=state.discarded,
        symmetry=symmetry,
        total_charge=state.total_charge,
        bond_sectors=tuple(tuple(sorted(bond.items())) for bond in state.bonds[1:-1]),
        stored_elements=state.elements,
        dense_elements=dense,
    )
