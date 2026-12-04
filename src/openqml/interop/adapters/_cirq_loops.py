"""Native Cirq repeat-until forms that retain the final classical record."""

from dataclasses import replace

from ...ir.core import ClassicalCondition
from ...ir.parameters import Expression


def _reads_before_measurement(body, measured, written):
    written = written.copy()
    for operation in body.operations:
        condition = operation.condition
        if condition is not None and (measured - written).intersection(condition.bits):
            return True
        if operation.name == "measure":
            written.update(operation.clbits)
        elif operation.name == "if_else" and any(
            _reads_before_measurement(block, measured, written) for block in operation.blocks
        ):
            return True
    return False


def _exit_condition(operation):
    tests = {}
    while operation.name == "if_else":
        yes, no = operation.blocks
        if yes.global_phase != Expression() or no.global_phase != Expression():
            return None
        condition = operation.condition
        if len(yes.operations) == 1 and not no.operations:
            selected, value = yes, condition.value
        elif not yes.operations and len(no.operations) == 1 and len(condition.bits) == 1:
            selected, value = no, 1 - condition.value
        else:
            return None
        for i, bit in enumerate(condition.bits):
            expected = (value >> i) & 1
            if tests.setdefault(bit, expected) != expected:
                return None
        operation = selected.operations[0]
    if operation.name == "break_loop" and tests:
        return ClassicalCondition(tuple(tests), sum(v << i for i, v in enumerate(tests.values())))
    return None


def repeat_forms(circuit):
    forms, written = {}, set()
    for index, op in enumerate(circuit.operations):
        if op.name == "while_loop":
            body = op.blocks[0]
            condition, inverted = op.condition, True
            if condition is None and body.operations:
                condition = _exit_condition(body.operations[-1])
                if condition is not None:
                    body = replace(body, operations=tuple(body.operations[:-1]))
                    inverted = False
            measured = {item.clbits[0] for item in body.operations if item.name == "measure"}
            if (
                condition is not None
                and len(condition.bits) <= 10
                and measured.issuperset(condition.bits)
                and not body.has_runtime_control
                and not _reads_before_measurement(body, measured, set())
                and (not inverted or (condition.value == 0 and written.isdisjoint(condition.bits)))
            ):
                forms[index] = body, condition, inverted
        written.update(op.clbits)
        for block in op.blocks:
            written.update(sub_bit for _, sub in block.walk_operations() for sub_bit in sub.clbits)
    return forms
