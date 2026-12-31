"""Bounded Cirq classical predicates lowered to atomic IR decisions.

Only documented key conditions and a small, explicit SymPy grammar are read.
No caller-defined Condition.resolve method or generated Python is evaluated.
"""

from dataclasses import replace
from itertools import groupby, product
from math import prod
from sys import getsizeof

from ...compute.kernel import resolve_memory_budget_bytes
from ...errors import conversion_error
from ...ir.core import Circuit, ClassicalCondition, Operation
from ._common import dependency


def lower_controls(
    operation, body, keys, *, max_bits, max_operations, max_depth, location, max_work=None
):
    cirq = dependency("cirq", "cirq")
    sp = dependency("sympy", "cirq")
    expressions = []
    symbols = set()
    nodes = 0
    literal_bytes = 0
    workspace = resolve_memory_budget_bytes()
    # Metadata, traversal stacks and compiled predicate instructions share
    # the active compute workspace. Do not impose a fixed expression size.
    node_budget = workspace // 256
    work_budget = workspace // 64 if max_work is None else min(max_work, workspace // 64)
    allowed = {
        sp.And,
        sp.Or,
        sp.Not,
        sp.Xor,
        sp.Equivalent,
        sp.Implies,
        sp.Eq,
        sp.Ne,
        sp.Lt,
        sp.Le,
        sp.Gt,
        sp.Ge,
        sp.Add,
        sp.Mul,
    }
    controls = operation.classical_controls
    if len(controls) > min(node_budget, work_budget):
        raise conversion_error(
            "CONDITION_RESOURCE_LIMIT", "Too many classical predicates for the workspace.", location
        )
    if any(
        type(condition) not in {cirq.KeyCondition, cirq.SympyCondition} for condition in controls
    ):
        raise conversion_error(
            "CLASSICAL_CONDITION", "Custom Cirq conditions cannot be converted.", location
        )
    for condition in sorted(controls, key=str):
        if type(condition) is cirq.KeyCondition:
            if condition.index not in {-1, 0}:
                raise conversion_error(
                    "MEASUREMENT_HISTORY",
                    "Only the sole recorded key occurrence is supported.",
                    location,
                )
            expr = sp.Ne(sp.Symbol(str(condition.key)), 0)
        elif type(condition) is cirq.SympyCondition:
            expr = condition.expr
        else:
            raise conversion_error(
                "CLASSICAL_CONDITION", "Custom Cirq conditions cannot be converted.", location
            )
        pending = [expr]
        while pending:
            node = pending.pop()
            nodes += 1
            if (nodes + len(pending)) * 256 + literal_bytes > workspace or nodes > work_budget:
                raise conversion_error(
                    "CONDITION_RESOURCE_LIMIT",
                    "Classical predicate exceeds the node budget.",
                    location,
                )
            if type(node) is sp.Symbol:
                symbols.add(node)
            elif isinstance(node, sp.Integer):
                literal_bytes += getsizeof(int(node))
                if literal_bytes > workspace - nodes * 256:
                    raise conversion_error(
                        "CONDITION_RESOURCE_LIMIT",
                        "Predicate integer exceeds the memory budget.",
                        location,
                    )
            elif node is sp.true or node is sp.false:
                pass
            elif node.func in allowed:
                if nodes + len(pending) + len(node.args) > min(node_budget, work_budget):
                    raise conversion_error(
                        "CONDITION_RESOURCE_LIMIT",
                        "Classical predicate exceeds the node or work budget.",
                        location,
                    )
                pending.extend(node.args)
            else:
                raise conversion_error(
                    "CLASSICAL_EXPRESSION",
                    "Unsupported classical predicate expression.",
                    location,
                    "Use key truth, integer comparisons, And/Or/Not/Xor or integer sums/products.",
                )
        expressions.append(expr)
    missing = sorted(str(symbol) for symbol in symbols if str(symbol) not in keys)
    if missing:
        raise conversion_error(
            "CLASSICAL_KEY_UNDEFINED", f"Keys have not been measured: {missing}.", location
        )
    bit_visits = sum(len(keys[str(symbol)]) for symbol in symbols)
    metadata_bytes = nodes * 256 + literal_bytes
    if nodes + bit_visits > work_budget or bit_visits > max(0, workspace - metadata_bytes) // 64:
        raise conversion_error(
            "CONDITION_RESOURCE_LIMIT",
            "Predicate bit storage exceeds the work or memory budget.",
            location,
        )
    bits = tuple(sorted({bit for symbol in symbols for bit in keys[str(symbol)]}))
    metadata_bytes += 64 * len(bits)
    if max_bits is not None and len(bits) > max_bits:
        raise conversion_error(
            "CONDITION_RESOURCE_LIMIT",
            f"Predicate uses {len(bits)} bits; max_condition_bits is {max_bits}.",
            location,
        )

    # Equality against a measured word (or a conjunction of equalities) is
    # already an atomic IR predicate. Cirq's measurement order is MSB-first;
    # the IR stores the same bits LSB-first. Avoid building 2**width rows.
    terms = []
    pending = list(expressions)
    while pending:
        expr = pending.pop()
        if expr.func is sp.And:
            pending.extend(expr.args)
        else:
            terms.append(expr)

    def compact():
        assignment = {}
        inverted = False
        for expr in terms:
            if expr is sp.true:
                continue
            if expr is sp.false:
                return False, False
            if expr.func not in {sp.Eq, sp.Ne}:
                return None
            symbol, value = expr.args
            if isinstance(symbol, sp.Integer):
                symbol, value = value, symbol
            if type(symbol) is not sp.Symbol or not isinstance(value, sp.Integer):
                return None
            wires = tuple(reversed(keys[str(symbol)]))
            value = int(value)
            if value < 0 or value.bit_length() > len(wires):
                if expr.func is sp.Eq:
                    return False, False
                continue
            if expr.func is sp.Ne:
                if len(wires) == 1:
                    value ^= 1
                elif len(terms) == 1:
                    inverted = True
                else:
                    return None
            for i, wire in enumerate(wires):
                digit = (value >> i) & 1
                if wire in assignment and assignment[wire] != digit:
                    return False, False
                assignment[wire] = digit
        if not assignment:
            return True, False
        return ClassicalCondition(
            tuple(assignment), sum(digit << i for i, digit in enumerate(assignment.values()))
        ), inverted

    direct = compact()
    if direct is not None:
        condition, inverted = direct
        depth = int(isinstance(condition, ClassicalCondition))
        if depth > max_depth:
            raise conversion_error(
                "CONTROL_DEPTH_LIMIT", "Classical decision expansion exceeds max_depth.", location
            )
        child = body(max_depth - depth)
        width = max(child.num_clbits, max(bits, default=-1) + 1)
        empty = Circuit(child.num_qubits, num_clbits=width)
        work = depth + (max(1, sum(1 for _ in child.walk_operations())) if condition else 0)
        if work > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Classical decision expansion exceeds max_operations.", location
            )
        if not depth:
            return (child if condition else empty), work
        high, low = (empty, child) if inverted else (child, empty)
        return Circuit(
            child.num_qubits,
            (Operation("if_else", (), condition=condition, blocks=(high, low)),),
            width,
        ), work

    # A comparison with a constant can be decided lexicographically. Group
    # runs of equal threshold bits into atomic IR predicates, avoiding an
    # exponential truth table and avoiding rechecking after body side effects.
    def ordered_comparison():
        if len(terms) != 1 or terms[0].func not in {sp.Lt, sp.Le, sp.Gt, sp.Ge}:
            return None
        expr = terms[0]
        kind = expr.func
        symbol, value = expr.args
        if isinstance(symbol, sp.Integer):
            symbol, value = value, symbol
            kind = {sp.Lt: sp.Gt, sp.Le: sp.Ge, sp.Gt: sp.Lt, sp.Ge: sp.Le}[kind]
        if type(symbol) is not sp.Symbol or not isinstance(value, sp.Integer):
            return None
        wires = keys[str(symbol)]  # Cirq measures the word MSB first.
        threshold = int(value) + int(kind in {sp.Le, sp.Gt})
        invert = kind in {sp.Ge, sp.Gt}
        n = len(wires)
        if threshold <= 0:
            return (), invert
        if threshold.bit_length() > n:
            return (), not invert
        # Trailing zero bits cannot alter a strict less-than comparison.
        digits = format(threshold, f"0{n}b").rstrip("0")
        wires = wires[: len(digits)]
        groups = []
        terminal = invert
        suffix = ()
        if digits.endswith("01"):
            # A final single one after a run of zeros can be checked as
            # one all-zero equality: any differing suffix is not smaller.
            start = len(digits) - 2
            while start > 0 and digits[start - 1] == "0":
                start -= 1
            suffix = wires[start:]
            wires, digits = wires[:start], digits[:start]
            terminal = not invert
        for digit, grouped in groupby(zip(wires, digits, strict=True), key=lambda pair: pair[1]):
            selected = tuple(wire for wire, _ in grouped)
            expected = (1 << len(selected)) - 1 if digit == "1" else 0
            # A first differing digit is smaller exactly when the threshold
            # digit is one. The all-equal terminal is not strictly smaller.
            groups.append((ClassicalCondition(selected, expected), (digit == "1") != invert))
            if len(groups) > max_depth or len(groups) > max_operations:
                raise conversion_error(
                    "CONTROL_DEPTH_LIMIT" if len(groups) > max_depth else "EXPANSION_LIMIT",
                    "Classical comparison exceeds the decision expansion budget.",
                    location,
                )
        if suffix:
            groups.append((ClassicalCondition(suffix, 0), invert))
        if len(groups) > max_depth or len(groups) > max_operations:
            raise conversion_error(
                "CONTROL_DEPTH_LIMIT" if len(groups) > max_depth else "EXPANSION_LIMIT",
                "Classical comparison exceeds the decision expansion budget.",
                location,
            )
        return tuple(groups), terminal

    comparison = ordered_comparison()
    if comparison is not None:
        groups, terminal = comparison
        depth = len(groups)
        leaves = int(terminal) + sum(int(on_difference) for _, on_difference in groups)
        child = body(max_depth - depth)
        work = depth + leaves * max(1, sum(1 for _ in child.walk_operations()))
        if work > max_operations:
            raise conversion_error(
                "EXPANSION_LIMIT", "Classical comparison exceeds max_operations.", location
            )
        width = max(child.num_clbits, max(bits, default=-1) + 1)
        empty = Circuit(child.num_qubits, num_clbits=width)
        result = child if terminal else empty
        for condition, on_difference in reversed(groups):
            result = Circuit(
                child.num_qubits,
                (
                    Operation(
                        "if_else",
                        (),
                        condition=condition,
                        blocks=(result, child if on_difference else empty),
                    ),
                ),
                width,
            )
        return result, work

    # For general expressions the existing truth-table lowering remains exact,
    # but its work must fit the caller's budget before allocating the table.
    # Work grows with the expression size as well as assignment count.
    # Reserve traversal metadata before the truth table; count each visit and
    # each measured-bit extraction rather than only counting emitted branches.
    row_work = max(1, nodes + bit_visits)
    table_budget = min(
        max_operations,
        max(0, workspace - metadata_bytes) // 32,
        max(0, work_budget - nodes) // row_work,
    )
    if table_budget < 1 or len(bits) >= table_budget.bit_length():
        raise conversion_error(
            "EXPANSION_LIMIT",
            "Classical predicate truth table exceeds the operation, work or memory budget.",
            location,
        )

    evaluation_bytes = workspace - metadata_bytes - 32 * (1 << len(bits))
    programs = []
    for expr in expressions:
        pending, instructions = [(expr, False)], []
        while pending:
            node, ready = pending.pop()
            if not ready and node.args:
                pending.append((node, True))
                pending.extend((arg, False) for arg in reversed(node.args))
            else:
                instructions.append(node)
        programs.append(tuple(instructions))

    def evaluate(program, values):
        stack = []
        for node in program:
            if type(node) is sp.Symbol:
                stack.append(values[node])
                continue
            if isinstance(node, sp.Integer):
                stack.append(int(node))
                continue
            if node is sp.true or node is sp.false:
                stack.append(node is sp.true)
                continue
            count = len(node.args)
            args = stack[-count:]
            del stack[-count:]
            kind = node.func
            if kind is sp.And:
                result = all(args)
            elif kind is sp.Or:
                result = any(args)
            elif kind is sp.Not:
                result = not args[0]
            elif kind is sp.Xor:
                result = sum(bool(arg) for arg in args) % 2 == 1
            elif kind is sp.Equivalent:
                result = len({bool(arg) for arg in args}) < 2
            elif kind is sp.Implies:
                result = not args[0] or bool(args[1])
            elif kind in {sp.Add, sp.Mul}:
                # Bound intermediate arbitrary-precision integer storage
                # before constructing it, including adversarial products.
                lengths = [int(arg).bit_length() for arg in args]
                result_bits = (
                    max(lengths, default=0) + count.bit_length() if kind is sp.Add else sum(lengths)
                )
                if (result_bits + 7) // 8 > evaluation_bytes // 4:
                    raise conversion_error(
                        "CONDITION_RESOURCE_LIMIT",
                        "Predicate arithmetic exceeds the memory budget.",
                        location,
                    )
                result = sum(args) if kind is sp.Add else prod(args)
            else:
                a, b = args
                if kind is sp.Eq:
                    result = a == b
                elif kind is sp.Ne:
                    result = a != b
                elif kind is sp.Lt:
                    result = a < b
                elif kind is sp.Le:
                    result = a <= b
                elif kind is sp.Gt:
                    result = a > b
                else:
                    result = a >= b
            stack.append(result)
        return stack[0]

    table = []
    for assignment in product((0, 1), repeat=len(bits)):
        storage = dict(zip(bits, assignment, strict=True))
        values = {
            symbol: sum(storage[bit] << i for i, bit in enumerate(reversed(keys[str(symbol)])))
            for symbol in symbols
        }
        table.append(all(bool(evaluate(program, values)) for program in programs))

    # Count expanded IR work before constructing any decision Circuits. Shared
    # leaf objects do not hide their repeated cost from walkers/serializers.
    def cost(values):
        if all(values):
            return 0, 1, 0
        if not any(values):
            return 0, 0, 0
        half = len(values) // 2
        left, right = values[:half], values[half:]
        if left == right:
            return cost(left)
        a, al, ad = cost(left)
        b, bl, bd = cost(right)
        return 1 + a + b, al + bl, 1 + max(ad, bd)

    decisions, leaves, depth = cost(table)
    if depth > max_depth:
        raise conversion_error(
            "CONTROL_DEPTH_LIMIT", "Classical decision expansion exceeds max_depth.", location
        )
    body = body(max_depth - depth)
    work = decisions + leaves * max(1, sum(1 for _ in body.walk_operations()))
    if work > max_operations:
        raise conversion_error(
            "EXPANSION_LIMIT", "Classical decision expansion exceeds max_operations.", location
        )
    width = max(body.num_clbits, max(bits, default=-1) + 1)
    empty = Circuit(body.num_qubits, num_clbits=width)

    def build(values, depth=0):
        if all(values):
            return body
        if not any(values):
            return empty
        half = len(values) // 2
        left, right = values[:half], values[half:]
        if left == right:
            return build(left, depth + 1)
        return Circuit(
            body.num_qubits,
            (
                Operation(
                    "if_else",
                    (),
                    condition=ClassicalCondition((bits[depth],), 1),
                    blocks=(build(right, depth + 1), build(left, depth + 1)),
                ),
            ),
            width,
        )

    return build(table), work


def remap_storage_block(block, latest, width):
    result = []
    for op in block.operations:
        if op.name != "if_else":
            if op.name != "barrier":
                result.append(op)
            continue
        pairs = [(bit, (op.condition.value >> i) & 1) for i, bit in enumerate(op.condition.bits)]
        if any(bit not in latest and value for bit, value in pairs):
            selected = remap_storage_block(op.blocks[1], latest, width)
        else:
            active = [(latest[bit], value) for bit, value in pairs if bit in latest]
            if active:
                value = sum(v << i for i, (_, v) in enumerate(active))
                result.append(
                    replace(
                        op,
                        condition=ClassicalCondition(tuple(b for b, _ in active), value),
                        blocks=tuple(remap_storage_block(b, latest, width) for b in op.blocks),
                    )
                )
                continue
            selected = remap_storage_block(op.blocks[0], latest, width)
        # Keep a statically selected block's phase at its scope.
        result.extend(selected.operations)
        block = replace(block, global_phase=block.global_phase + selected.global_phase)
    return replace(block, operations=tuple(result), num_clbits=width)
