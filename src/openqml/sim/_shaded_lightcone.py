"""Conservative suffix bounds for local probabilistic error cancellation."""

import math
from heapq import nlargest

from ..compute.kernel import get_compute_kernel
from ..errors import NumericalError
from ..ir.observables import _pauli_sites, _pauli_terms, _site_masks
from . import _rust
from ._pauli_native import PackedPauliCircuit
from .pauli import _CLIFFORD, _ROTATIONS, _clifford, _clifford_table, _rotation_sign


def _truncate(terms, limit):
    if len(terms) <= limit:
        return terms, 0.0
    keep = dict(nlargest(limit, terms.items(), key=lambda item: abs(item[1])))
    return keep, math.fsum(abs(v) for key, v in terms.items() if key not in keep)


def _rotate(terms, gx, gz, angle):
    cosine, sine = math.cos(angle), math.sin(angle)
    updated = {}
    for (x, z), value in terms.items():
        if ((gx & z) ^ (gz & x)).bit_count() & 1:
            word, other = (x, z), (x ^ gx, z ^ gz)
            updated[word] = updated.get(word, 0.0) + cosine * value
            updated[other] = updated.get(other, 0.0) + sine * _rotation_sign(gx, gz, x, z) * value
        else:
            updated[(x, z)] = value
    return {key: value for key, value in updated.items() if value}


def _rotations(op):
    name = op.name
    if name == "u":
        theta, phi, lam = (p.evaluate({}) for p in op.params)
        return (("Z", phi), ("Y", theta), ("Z", lam))
    if name in {"t", "tdg"}:
        return (("Z", math.pi / 4 if name == "t" else -math.pi / 4),)
    if name in _ROTATIONS:
        return ((_ROTATIONS[name], op.params[0].evaluate({})),)
    return ()


def _coalesce_observable(observable):
    terms = {}
    for term in _pauli_terms(observable):
        x, z = key = _site_masks(_pauli_sites(term))
        if x or z:
            terms[key] = terms.get(key, 0.0) + term.coefficient
    return {key: value for key, value in terms.items() if value}


def _native_bounds(circuit, terms, channels, channel_masks, max_terms, max_work, observable_bound):
    wires = {
        q for masks in (terms, channel_masks) for x, z in masks for q in _rust._set_bits(x | z)
    }
    program = PackedPauliCircuit.compile(circuit, wires)
    if program is None:
        return None
    packed_bytes = 24 * (1 + len(terms) + len(channels)) * program.blocks
    packed_bytes += program.steps.nbytes + program.gates.nbytes + 24 * program.gates.size
    budget = get_compute_kernel()._prepare_budget().max_bytes
    slots = program.scratch_slots(budget - packed_bytes)
    if slots < max(len(terms), 2 * max_terms):
        return None
    return _rust.shaded_bounds(
        program.words(terms),
        tuple(terms.values()),
        program,
        [index for index, _, _ in channels],
        program.words(channel_masks),
        max_terms,
        slots,
        max_work,
        observable_bound,
    )


def _bounds(circuit, observable, channels, max_terms, max_work, *, native=True):
    """Bound ||P O P - O|| / 2 at each channel, using ideal suffixes."""
    terms = _coalesce_observable(observable)
    observable_bound = math.fsum(abs(v) for v in terms.values())
    channel_masks = tuple(_site_masks(sites) for _, sites, _ in channels)
    if native and len(channels) >= 16 and _rust.shaded_kernel() is not None:
        result = _native_bounds(
            circuit, terms, channels, channel_masks, max_terms, max_work, observable_bound
        )
        if result is not None:
            return result
    live = 0
    for x, z in terms:
        live |= x | z
    terms, discarded = _truncate(terms, max_terms)
    bounds = [0.0] * len(channels)
    cursor = len(channels) - 1
    for index in range(len(circuit.operations) - 1, -1, -1):
        while cursor >= 0 and channels[cursor][0] == index:
            px, pz = channel_masks[cursor]
            if live & (px | pz):
                if terms is not None and max_work >= len(terms):
                    max_work -= len(terms)
                    anticommuting = math.fsum(
                        abs(v)
                        for (x, z), v in terms.items()
                        if ((x & pz) ^ (z & px)).bit_count() & 1
                    )
                    bounds[cursor] = min(observable_bound, anticommuting + discarded)
                else:
                    bounds[cursor] = observable_bound
            cursor -= 1
        if cursor < 0:
            break
        op = circuit.operations[index]
        mask = sum(1 << q for q in op.qubits)
        if op.name in {"id", "barrier"} or not (live & mask):
            continue
        live |= mask
        if terms is None:
            continue
        if op.name in _CLIFFORD and max_work >= len(terms):
            max_work -= len(terms)
            updated = {}
            table = _clifford_table(op.name)
            for (x, z), val in terms.items():
                word, sign = _clifford(x, z, op.qubits, table)
                updated[word] = sign * val
            terms = updated
            continue
        rotations = _rotations(op)
        if not rotations:
            terms = None
            continue
        for axis, angle in rotations:
            if max_work < len(terms):
                terms = None
                break
            max_work -= len(terms)
            updated = _rotate(terms, mask if axis != "Z" else 0, mask if axis != "X" else 0, angle)
            if not all(map(math.isfinite, updated.values())):
                raise NumericalError("Shaded lightcone coefficients exceed finite precision.")
            terms, loss = _truncate(updated, max_terms)
            discarded = math.fsum((discarded, loss))
    return bounds


def correction_rates(circuit, observable, channels, tolerance, max_terms, max_work):
    """Spend a residual bias budget on the least sensitive channels first."""
    bounds = _bounds(circuit, observable, channels, max_terms, max_work)
    corrected = [rate for _, _, rate in channels]
    spent = 0.0
    for i in sorted(range(len(bounds)), key=bounds.__getitem__):
        bound, rate = bounds[i], corrected[i]
        if bound == 0.0:
            corrected[i] = 0.0
            continue
        available = max(0.0, tolerance - spent)
        full = -math.expm1(-2.0 * rate) * bound
        if full <= available:
            corrected[i] = 0.0
            spent += full
        elif available > 0.0:
            fraction = min(math.nextafter(1.0, 0.0), available / bound)
            residual = -0.5 * math.log1p(-fraction)
            remaining_rate = max(0.0, rate - residual)
            cost = -math.expm1(-2.0 * (rate - remaining_rate)) * bound
            if cost > available:
                remaining_rate = math.nextafter(remaining_rate, rate)
                cost = -math.expm1(-2.0 * (rate - remaining_rate)) * bound
            if cost <= available:
                corrected[i] = remaining_rate
                spent += cost
    return corrected, spent
