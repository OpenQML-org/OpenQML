"""Bounded classical addressing and structured OpenQASM control."""

import re
from dataclasses import dataclass, field
from operator import eq, ge, gt, le, lt, ne

from ...errors import conversion_error
from ...ir._traversal import run_frames
from ...ir.core import Circuit, ClassicalCondition
from .._qasm import _UNSIGNED_LITERAL, decimal_integer, unsigned_literal
from ._classical_predicate import _BDD, _BitVectors, decision_circuit
from ._qasm_expressions import expression_bits, unsigned_bits

_REGISTER = r"[A-Za-z_]\w*(?:\s*\[\s*\d+\s*\])?"
_CAST = rf"uint(?:\[\s*\d+\s*\])?\s*\(\s*{_REGISTER}\s*\)"
_SIMPLE_WORD = re.compile(rf"(?:{_REGISTER}|{_CAST})", re.ASCII)


def unsigned_word(text, registers, limit, location):
    """Return physical bits and their unsigned weights, omitting known zeroes."""
    source = text.strip()
    mask = re.fullmatch(rf"(.+?)\s*&\s*({_UNSIGNED_LITERAL})", source, re.S | re.ASCII)
    if mask:
        source, mask = mask[1].strip(), unsigned_literal(mask[2], location)
    cast = re.fullmatch(r"uint(?:\[\s*(\d+)\s*\])?\s*\(\s*(.*?)\s*\)", source, re.S)
    if cast:
        source = cast[2]
    ref = re.fullmatch(r"([A-Za-z_]\w*)(?:\s*\[\s*(\d+)\s*\])?", source, re.ASCII)
    if not ref or ref[1] not in registers:
        raise conversion_error(
            "REGISTER_REFERENCE", f"Unsupported unsigned operand {text!r}.", location
        )
    start, width = registers[ref[1]]
    if ref[2] is not None:
        index = decimal_integer(ref[2], location)
        if index >= width:
            raise conversion_error(
                "REGISTER_BOUNDS", "Classical bit is outside the register.", location
            )
        start, width = start + index, 1
    if cast:
        if cast[1] is None and width > 32:
            raise conversion_error(
                "UNSUPPORTED_STATEMENT", "Specify the cast width above 32 bits.", location
            )
        width = min(width, decimal_integer(cast[1], location) if cast[1] else 32)
        if width == 0:
            raise conversion_error(
                "REGISTER_REFERENCE", "An unsigned cast needs positive width.", location
            )
    if mask is not None:
        width = min(width, mask.bit_length())
    if width > limit:
        raise conversion_error(
            "OPERATION_LIMIT", "Unsigned operand exceeds the work budget.", location
        )
    return tuple((start + i, i) for i in range(width) if mask is None or (mask >> i) & 1)


@dataclass(frozen=True)
class Address:
    start: int
    digits: tuple
    extent: int
    high_bits: tuple = ()
    checked: bool = False


@dataclass(frozen=True)
class ComputedAddress:
    start: int
    extent: int
    source: str
    registers: dict
    known_zero: frozenset


def runtime_address(text, registers, classical, bounds, limit, location):
    ref = re.fullmatch(r"([A-Za-z_]\w*)\s*\[(.+)\]", text.strip(), re.S | re.ASCII)
    if not ref or ref[1] not in registers:
        raise conversion_error(
            "REGISTER_REFERENCE", f"Unknown register reference {text!r}.", location
        )
    base, width = registers[ref[1]]
    selector = ref[2].strip()
    operand = re.sub(r"\s*&\s*\d+\s*$", "", selector)
    if _SIMPLE_WORD.fullmatch(operand) is None:
        known_zero = frozenset(
            bit
            for digits, upper in bounds.items()
            for bit, position in digits
            if position >= max(0, upper - 1).bit_length()
        )
        return ComputedAddress(base, width, selector, classical, known_zero)
    digits = unsigned_word(selector, classical, limit, location)
    upper = bounds.get(digits)
    if upper is not None:
        digits = tuple((b, i) for b, i in digits if i < max(0, upper - 1).bit_length())
    extent = width if upper is None else min(width, upper)
    if upper is not None and upper <= width:
        return Address(base, digits, extent)
    size = (width - 1).bit_length()
    low = tuple((b, i) for b, i in digits if i < size)
    high = tuple(b for b, i in digits if i >= size)
    return Address(base, low, extent, high, bool(high) or sum(1 << i for _, i in low) >= width)


def split_operands(text):
    depth = start = 0
    for i, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == "," and not depth:
            yield text[start:i]
            start = i + 1
    yield text[start:]


def addressed(groups, emit, nq, nc, limit, depth, location):
    if any(isinstance(group, ComputedAddress) for group in groups):
        yield from _computed_dispatch(groups, emit, nq, nc, limit, depth, location)
        return
    indices = [g for g in groups if isinstance(g, Address)]
    if not indices:
        yield from emit(groups)
        return
    high = {b for g in indices for b in g.high_bits}
    bits = tuple(sorted({b for g in indices for b, _ in g.digits} - high))
    if len(bits) + bool(high) > depth or len(bits) >= (limit + 1).bit_length():
        raise conversion_error(
            "OPERATION_LIMIT", "Dynamic dispatch exceeds the depth/work budget.", location
        )
    work = 2 if high else 0
    empty = Circuit(nq, num_clbits=nc)
    invalid = empty.gate("index_error")

    def visit(level, ones):
        nonlocal work
        work += 1
        if work > limit:
            raise conversion_error(
                "OPERATION_LIMIT", "Dynamic address expansion exceeds max_operations.", location
            )
        if level < len(bits):
            bit = bits[level]
            true = yield (level + 1, ones | {bit})
            false = yield (level + 1, ones)
            return empty.if_else(ClassicalCondition((bit,), 1), true, false)
        targets = []
        for group in groups:
            if isinstance(group, Address):
                index = sum(1 << i for b, i in group.digits if b in ones)
                if index >= group.extent:
                    return invalid if group.checked else empty
                targets.append((group.start + index,))
            else:
                targets.append(group)
        ops = []
        for op in emit(targets):
            work += 1
            if work > limit:
                raise conversion_error(
                    "OPERATION_LIMIT", "Expanded operands exceed the budget.", location
                )
            ops.append(op)
        return Circuit(nq, tuple(ops), nc)

    result = run_frames(visit, 0, frozenset())
    if high:
        result = empty.if_else(ClassicalCondition(tuple(sorted(high)), 0), result, invalid)
    yield from result.operations


def _computed_dispatch(groups, emit, nq, nc, limit, depth, location):
    """Decode quantum and classical operands together so shared index bits stay correlated."""
    bdd = _BDD(limit, depth, location)
    vectors = _BitVectors(bdd)
    valid, starts, selectors = 1, [], []
    for group in groups:
        if isinstance(group, ComputedAddress):
            roots = expression_bits(group.source, group.registers, bdd, known_zero=group.known_zero)
        elif isinstance(group, Address):
            digits = {position: bit for bit, position in group.digits}
            roots = tuple(
                bdd.node(digits[i], 0, 1) if i in digits else 0
                for i in range(max(digits, default=-1) + 1)
            )
            high = bdd.truth(tuple(bdd.node(bit, 0, 1) for bit in group.high_bits))
            valid = bdd.apply("and", valid, bdd.apply("xor", high, 1))
        else:
            starts.append(group)
            continue
        starts.append(group.start)
        if len(roots) >= group.extent.bit_length():
            in_range = vectors.compare("<", roots, unsigned_bits(group.extent))
            valid = bdd.apply("and", valid, in_range)
        selectors.append(roots[: (group.extent - 1).bit_length()])

    valid = bdd.apply("and", valid, bdd.apply("xor", bdd.index_error, 1))
    empty = Circuit(nq, num_clbits=nc)
    invalid = empty.gate("index_error")

    def visit(valid, selectors, remaining):
        bdd.charge()
        if valid == 0:
            return invalid
        variables = (root for roots in ((valid,), *selectors) for root in roots if root >= 2)
        top = min((bdd.nodes[root][0] for root in variables), default=-1)
        if top == -1:
            indices = iter(sum(root << i for i, root in enumerate(roots)) for roots in selectors)
            wires = [
                (start + next(indices),) if isinstance(start, int) else start for start in starts
            ]
            operations = []
            for op in emit(wires):
                bdd.charge()
                operations.append(op)
            return Circuit(nq, tuple(operations), nc)
        if not remaining:
            raise conversion_error(
                "CONTROL_DEPTH_LIMIT", "Computed index dispatch exceeds max_depth.", location
            )

        def child(root, branch):
            return bdd.nodes[root][branch] if root >= 2 and bdd.nodes[root][0] == top else root

        children = []
        for branch in (1, 2):
            children.append(
                (
                    yield (
                        child(valid, branch),
                        tuple(tuple(child(root, branch) for root in roots) for roots in selectors),
                        remaining - 1,
                    )
                )
            )
        low, high = children
        return empty.if_else(ClassicalCondition((top,), 1), high, low)

    yield from run_frames(visit, valid, tuple(selectors), depth).operations


@dataclass(frozen=True)
class Predicate:
    digits: tuple
    high: int | None
    low: int | None
    equality: ClassicalCondition | None = None
    inverted: bool = False
    bdd: object = None
    root: int = 0

    def select(self, yes, no, nq, nc, limit, depth, location):
        if self.equality is not None:
            if self.inverted:
                yes, no = no, yes
            return Circuit(nq, num_clbits=nc).if_else(self.equality, yes, no)
        bdd = self.bdd
        result = decision_circuit(bdd, self.root, (yes, no), nq, nc, limit, depth, location)
        if bdd.index_error:
            invalid = Circuit(nq, num_clbits=nc).gate("index_error")
            return decision_circuit(
                bdd, bdd.index_error, (invalid, result), nq, nc, limit, depth, location
            )
        return result


def comparison(text, registers, limit, depth, location, *, bounds=None):
    m = re.fullmatch(r"(.+?)\s*(==|!=|<=|>=|<|>)\s*(\d+|true|false)", text.strip(), re.S)
    if m is None or _SIMPLE_WORD.fullmatch(m[1].strip()) is None:
        bdd = _BDD(limit, depth, location)
        vectors = _BitVectors(bdd)
        for digits, upper in (bounds or {}).items():
            width = max((i for _, i in digits), default=-1) + 1
            if width and upper.bit_length() <= width:
                word = [0] * width
                for wire, i in digits:
                    word[i] = bdd.node(wire, 0, 1)
                fact = vectors.compare("<", tuple(word), unsigned_bits(upper, width))
                bdd.reachable = bdd.apply("and", bdd.reachable, fact)
        bits = expression_bits(text, registers, bdd)
        return Predicate((), None, None, bdd=bdd, root=bdd.truth(bits))
    digits = unsigned_word(m[1], registers, limit, location)
    op = m[2]
    if m[3] in {"true", "false"}:
        if len(digits) != 1:
            raise conversion_error(
                "CLASSICAL_CONDITION", "Boolean comparison requires one bit.", location
            )
        v = int(m[3] == "true")
    else:
        v = decimal_integer(m[3], location)
    high = {"<": v, "<=": v + 1, "==": v + 1}.get(op)
    low = {">=": v, ">": v + 1, "!=": v + 1}.get(op)
    threshold = v + int(op in {"<=", ">"})
    if op in {"<", "<=", ">", ">="} and threshold > 0 and threshold & (threshold - 1) == 0:
        bits = tuple(bit for bit, i in digits if i >= threshold.bit_length() - 1)
        if bits:
            return Predicate(digits, high, low, ClassicalCondition(bits, 0), op in {">", ">="})
    bdd = _BDD(limit, depth, location)
    wires = {i: b for b, i in digits}
    equal, less = 1, 0
    if v.bit_length() > max(wires, default=-1) + 1:
        equal, less = 0, 1
    else:
        for i in range(max(wires, default=-1) + 1):
            bit = bdd.node(wires[i], 0, 1) if i in wires else 0
            one = (v >> i) & 1
            same = bit if one else bdd.apply("xor", bit, 1)
            less = bdd.apply(
                "or", bdd.apply("xor", bit, 1) if one else 0, bdd.apply("and", same, less)
            )
            equal = bdd.apply("and", same, equal)
    root = (
        equal if op in {"==", "!="} else less if op in {"<", ">="} else bdd.apply("or", less, equal)
    )
    if op in {"!=", ">=", ">"}:
        root = bdd.apply("xor", root, 1)
    return Predicate(digits, high, low, bdd=bdd, root=root)


def signed_comparison(text, signed, registers, limit, depth, location):
    match = re.fullmatch(
        rf"([A-Za-z_]\w*)\s*(==|!=|<=|>=|<|>)\s*(-?)\s*({_UNSIGNED_LITERAL})",
        text.strip(),
    )
    if match is None or match[1] not in signed:
        raise conversion_error(
            "UNSUPPORTED_STATEMENT",
            "Use a signed register compared with an integer literal.",
            location,
        )
    start, width = registers[match[1]]
    value = unsigned_literal(match[4], location) * (-1 if match[3] else 1)
    shift = 1 << (width - 1)
    if not -shift <= value < shift:
        return {"==": eq, "!=": ne, "<": lt, "<=": le, ">": gt, ">=": ge}[match[2]](0, value)
    bdd = _BDD(limit, depth, location)
    bdd.charge(width)
    bits = tuple(bdd.node(start + i, 0, 1) for i in range(width))
    ordered = bits[:-1] + (bdd.apply("xor", bits[-1], 1),)
    root = _BitVectors(bdd).compare(match[2], ordered, unsigned_bits(value + shift, width))
    return Predicate((), None, None, bdd=bdd, root=root)


def counter(start, width, value, subtract, nq, nc, limit, depth, location):
    value %= 1 << width
    if value == 0:
        return
    empty = Circuit(nq, num_clbits=nc)
    if value & (value - 1) == 0:
        first = value.bit_length() - 1
        length = width - first
        if length * (length + 1) // 2 + 4 * length - 1 > limit:
            raise conversion_error(
                "OPERATION_LIMIT", "Counter carry tests exceed the work budget.", location
            )
        for i in reversed(range(first, width)):
            bit = start + i
            toggle = empty.if_else(
                ClassicalCondition((bit,), 1),
                empty.classical_set(bit, 0),
                empty.classical_set(bit, 1),
            )
            if i > first:
                lower = tuple(range(start + first, bit))
                toggle = empty.if_else(
                    ClassicalCondition(lower, 0 if subtract else (1 << len(lower)) - 1), toggle
                )
            yield from toggle.operations
        return
    bdd = _BDD(limit, depth, location)
    bdd.charge(width)
    bits = tuple(bdd.node(start + i, 0, 1) for i in range(width))
    roots = _BitVectors(bdd).add(
        bits, tuple((value >> i) & 1 for i in range(width)), subtract=subtract
    )
    for i in reversed(range(width)):
        if bits[i] != roots[i]:
            body = decision_circuit(
                bdd,
                roots[i],
                (empty.classical_set(start + i, 1), empty.classical_set(start + i, 0)),
                nq,
                nc,
                limit,
                depth,
                location,
            )
            limit -= sum(1 for _ in body.walk_operations())
            yield from body.operations


@dataclass
class Switch:
    digits: tuple
    cases: dict = field(default_factory=dict)
    default: Circuit | None = None

    def add(self, labels, body, location):
        if labels is None:
            if self.default is not None:
                raise conversion_error("CLASSICAL_SWITCH_LABEL", "Duplicate default.", location)
            self.default = body
        else:
            for label in labels:
                if isinstance(label, bool) or not isinstance(label, int) or label < 0:
                    raise conversion_error(
                        "CLASSICAL_SWITCH_LABEL",
                        "Switch labels must be non-negative integers.",
                        location,
                    )
                if label in self.cases:
                    raise conversion_error(
                        "CLASSICAL_SWITCH_LABEL", "Duplicate switch label.", location
                    )
                self.cases[label] = body

    def lower(self, nq, nc, limit, depth, location):
        from ...ir.compiler import _check_circuit_limits

        empty = Circuit(nq, num_clbits=nc)
        result = self.default if self.default is not None else empty
        bits = tuple(b for b, _ in self.digits)
        if not bits:
            return self.cases.get(0, result)
        mask = sum(1 << i for _, i in self.digits)
        cases = [(v, b) for v, b in self.cases.items() if v & ~mask == 0]
        if len(cases) > depth:
            raise conversion_error(
                "CONTROL_DEPTH_LIMIT", "Switch expansion exceeds max_depth.", location
            )
        for value, body in reversed(cases):
            packed = sum(((value >> i) & 1) << j for j, (_, i) in enumerate(self.digits))
            result = empty.if_else(ClassicalCondition(bits, packed), body, result)
        _check_circuit_limits(result, max_operations=max(1, limit), max_depth=depth)
        return result
