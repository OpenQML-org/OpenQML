"""Lexical scope and control-flow threading for runtime programs."""

from dataclasses import replace
from numbers import Integral

from ..errors import ResourceError, ValidationError, conversion_error
from ._traversal import run_frames
from .compiler import _check_circuit_limits, simplify
from .core import integer
from .parameters import Expression

INDEX_RANGE_ERROR = "CLASSICAL_INDEX_RANGE: A runtime index is outside its register."


class RuntimeIndexError(ValidationError):
    """Execution reached an invalid runtime address."""


def validate_loop_scope(circuit):
    pending, seen = [(circuit, False)], set()
    while pending:
        body, inside = pending.pop()
        identity = id(body), inside
        if identity in seen:
            continue
        seen.add(identity)
        for op in body.operations:
            if op.name in {"break_loop", "continue_loop"} and not inside:
                raise conversion_error(
                    "CLASSICAL_CONTROL", f"{op.name} requires an enclosing loop."
                )
            pending.extend((b, inside or op.name == "while_loop") for b in op.blocks)


def control_program(circuit, limit):
    if isinstance(limit, bool) or not isinstance(limit, Integral):
        raise ValidationError("limit must be an integer.")
    if limit < 1:
        raise ResourceError("Runtime control metadata exceeds max_memory_mb.")
    _check_circuit_limits(circuit, max_operations=limit)
    validate_loop_scope(circuit)
    if any(op.name == "index_error" for op in circuit._unique_operations()):
        circuit = simplify(circuit)
    code, compiled = [], {}

    def block(body, entry, exits=None):
        key = id(body), entry, exits
        if key in compiled:
            return compiled[key]
        for op in reversed(body.operations):
            if op.name == "break_loop":
                entry = exits[0]
            elif op.name == "continue_loop":
                entry = exits[1]
            elif op.name == "while_loop":
                head = len(code)
                code.append(None)
                loop = yield (op.blocks[0], head, (entry, head))
                code[head] = op, loop, entry
                entry = head
            elif op.name == "if_else":
                high = yield (op.blocks[0], entry, exits)
                low = yield (op.blocks[1], entry, exits)
                entry = len(code)
                code.append((op, high, low))
            else:
                code.append((op, entry, -1))
                entry = len(code) - 1
        compiled[key] = entry
        return entry

    entry = run_frames(block, circuit, -1)
    return entry, tuple(code)


def flatten_static_control(circuit, max_work=100_000):
    """Resolve loops whose execution and exits are independent of measurement."""
    max_work = integer(max_work, "max_work", 0)
    if not circuit.has_runtime_control:
        return circuit
    for _ in circuit._postorder_blocks():
        pass
    validate_loop_scope(circuit)
    unknown, ones, operations = set(), set(), []
    phase, work = Expression(), 0

    class Unresolved(Exception):
        pass

    def guard(condition):
        if condition is None:
            return True
        if unknown.intersection(condition.bits):
            raise Unresolved
        return condition.matches(ones)

    def block(body):
        nonlocal phase, work
        phase += body.global_phase
        for op in body.operations:
            work += 1
            if work > max_work:
                raise Unresolved
            match op.name:
                case "if_else":
                    exit_kind = yield (op.blocks[0 if guard(op.condition) else 1],)
                    if exit_kind:
                        return exit_kind
                case "while_loop":
                    while guard(op.condition):
                        before = frozenset(ones), frozenset(unknown)
                        exit_kind = yield (op.blocks[0],)
                        work += 1
                        if exit_kind == "break_loop":
                            break
                        if work > max_work or before == (ones, unknown):
                            raise Unresolved
                case "break_loop" | "continue_loop":
                    return op.name
                case "classical_set":
                    target = op.clbits[0]
                    unknown.discard(target)
                    if op.params[0].constant:
                        ones.add(target)
                    else:
                        ones.discard(target)
                    operations.append(op)
                case "index_error":
                    raise Unresolved
                case _:
                    if op.name == "measure":
                        unknown.update(op.clbits)
                    operations.append(op)
        return None

    try:
        run_frames(block, circuit)
    except Unresolved:
        return circuit
    return replace(circuit, operations=tuple(operations), global_phase=phase)


def coalesce_complementary_if_else(operations, num_qubits: int, num_clbits: int):
    """Merge adjacent complementary if_else(cond, A, empty) + if_else(cond, empty, B) blocks."""
    from .core import Circuit, Operation

    def _inspect_block(body) -> tuple[set[int], bool]:
        written: set[int] = set()
        has_jump = False
        stack = [body]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if id(cur) in seen:
                continue
            seen.add(id(cur))
            for sub_op in cur.operations:
                if sub_op.name in {"measure", "classical_set"}:
                    written.update(sub_op.clbits)
                elif sub_op.name in {"break_loop", "continue_loop"}:
                    has_jump = True
                if sub_op.blocks:
                    stack.extend(sub_op.blocks)
        return written, has_jump

    def _can_coalesce(prev, op) -> bool:
        if op.condition is None:
            return False
        cond_bits = set(op.condition.bits)
        for idx, blk in enumerate(prev.blocks):
            if blk.operations:
                written, has_jump = _inspect_block(blk)
                if written.intersection(cond_bits):
                    return False
                if idx == 0 and has_jump:
                    return False
        return True

    merged = []
    for op in operations:
        if (
            merged
            and op.name == "if_else"
            and merged[-1].name == "if_else"
            and op.condition == merged[-1].condition
            and len(op.blocks) == 2
            and len(merged[-1].blocks) == 2
        ):
            prev = merged[-1]
            # Case 1: prev has only then_block, op has only else_block
            if (
                prev.blocks[0].operations
                and not prev.blocks[1].operations
                and not op.blocks[0].operations
                and op.blocks[1].operations
                and _can_coalesce(prev, op)
            ):
                merged[-1] = Operation(
                    "if_else",
                    (),
                    condition=prev.condition,
                    blocks=(
                        prev.blocks[0].with_global_phase(
                            prev.blocks[0].global_phase + op.blocks[0].global_phase
                        ),
                        op.blocks[1].with_global_phase(
                            op.blocks[1].global_phase + prev.blocks[1].global_phase
                        ),
                    ),
                )
                continue
            # Case 2: prev has only then_block, op also has only then_block -> merge then_blocks
            if (
                prev.blocks[0].operations
                and not prev.blocks[1].operations
                and op.blocks[0].operations
                and not op.blocks[1].operations
                and _can_coalesce(prev, op)
            ):
                merged[-1] = Operation(
                    "if_else",
                    (),
                    condition=prev.condition,
                    blocks=(
                        Circuit(
                            num_qubits,
                            prev.blocks[0].operations + op.blocks[0].operations,
                            num_clbits=num_clbits,
                            global_phase=prev.blocks[0].global_phase + op.blocks[0].global_phase,
                        ),
                        prev.blocks[1].with_global_phase(
                            prev.blocks[1].global_phase + op.blocks[1].global_phase
                        ),
                    ),
                )
                continue
        if (
            merged
            and op.name == "if_else"
            and merged[-1].name == "if_else"
            and len(op.blocks) == 2
            and len(merged[-1].blocks) == 2
            and op.condition is not None
            and merged[-1].condition is not None
            and op.condition.bits == merged[-1].condition.bits
            and len(op.condition.bits) == 1
            and op.condition.value == (1 - merged[-1].condition.value)
            and merged[-1].blocks[0].operations
            and not merged[-1].blocks[1].operations
            and op.blocks[0].operations
            and not op.blocks[1].operations
            and _can_coalesce(merged[-1], op)
        ):
            prev = merged[-1]
            merged[-1] = Operation(
                "if_else",
                (),
                condition=prev.condition,
                blocks=(
                    prev.blocks[0].with_global_phase(
                        prev.blocks[0].global_phase + op.blocks[1].global_phase
                    ),
                    op.blocks[0].with_global_phase(
                        op.blocks[0].global_phase + prev.blocks[1].global_phase
                    ),
                ),
            )
            continue
        merged.append(op)
    return tuple(merged)
