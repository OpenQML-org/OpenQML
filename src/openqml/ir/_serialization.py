"""Bound serialized IR work before constructing expressions, matrices or operations."""

import json
import math

from ..errors import ValidationError

DEFAULT_CIRCUIT_DEPTH = 128


def matrix_entry_budget(limit=None):
    """Allow space for decoded complex entries, copies and validation work arrays."""
    from ..compute.kernel import resolve_memory_budget_bytes
    from .core import integer

    capacity = resolve_memory_budget_bytes() // (8 * 16)
    return capacity if limit is None else min(capacity, integer(limit, "max_matrix_entries"))


def matrix_qubit_budget(limit=None):
    """A dense gate on n wires needs 4**n entries."""
    from .core import integer

    capacity = max(0, (matrix_entry_budget().bit_length() - 1) // 2)
    return capacity if limit is None else min(capacity, integer(limit, "max_matrix_qubits", 1))


def register_bit_budget(max_register_bits=None):
    """Derive a conservative register-storage limit from the active memory policy."""
    from ..compute.kernel import resolve_memory_budget_bytes
    from .core import integer

    # SDK imports may materialize per-wire objects and index tables. Charge a
    # conservative amount even for sparse IR so subsequent conversions fit.
    capacity = resolve_memory_budget_bytes() // 512
    if max_register_bits is not None:
        capacity = min(capacity, integer(max_register_bits, "max_register_bits", 1))
    return capacity


def load_json(text, max_bytes, *, label="IR"):
    from .core import integer

    max_bytes = integer(max_bytes, "max_bytes", 1)
    if not isinstance(text, str):
        raise ValidationError(f"{label} JSON must be text.")
    try:
        if len(text) > max_bytes or len(text.encode("utf-8")) > max_bytes:
            raise ValidationError(f"{label} JSON exceeds max_bytes.")

        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValidationError(f"Duplicate JSON field {key!r}.")
                result[key] = value
            return result

        def bounded_integer(value):
            # Older Python runtimes do not cap expensive decimal-to-integer
            # conversion. Apply a consistent source budget before int().
            if len(value.lstrip("-")) > 4300:
                raise ValidationError(f"{label} JSON integer literal exceeds its digit budget.")
            return int(value)

        def finite_float(text):
            number = float(text)
            if not math.isfinite(number):
                raise ValidationError(f"{label} JSON numbers must be finite.")
            return number

        return json.loads(
            text,
            object_pairs_hook=unique_object,
            parse_int=bounded_integer,
            parse_float=finite_float,
            parse_constant=finite_float,
        )
    except ValidationError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ValidationError(f"Invalid {label} JSON.") from exc


def check_expression_payload(value, location="expression", *, max_nodes=None):
    from .parameters import _expression_node_budget

    if max_nodes is None:
        max_nodes = _expression_node_budget()
    pending, active, counts = [(value, False)], set(), {}
    while pending:
        node, ready = pending.pop()
        identity = id(node)
        if identity in counts:
            continue
        if ready:
            count = (
                1
                + len(node.get("terms", {}))
                + sum(counts[id(arg)] for arg in node.get("args", []))
            )
            if count > max_nodes:
                raise ValidationError(f"IR exceeds expression node budget at {location}.")
            counts[identity] = count
            active.remove(identity)
            continue
        if identity in active:
            raise ValidationError(f"IR contains an expression cycle at {location}.")
        if not isinstance(node, dict):
            raise ValidationError(f"Invalid expression at {location}.")
        args = node.get("args", [])
        if not isinstance(args, list):
            raise ValidationError(f"Expression arguments must be a JSON array at {location}.")
        if len(args) > 2:
            raise ValidationError(f"Invalid expression arity at {location}.")
        terms = node.get("terms", {})
        if not isinstance(terms, dict):
            raise ValidationError(f"Expression terms must be a JSON object at {location}.")
        if len(terms) + len(active) + len(counts) >= max_nodes:
            raise ValidationError(f"IR exceeds expression node budget at {location}.")
        active.add(identity)
        pending.append((node, True))
        pending.extend((arg, False) for arg in reversed(args))


def check_ir_payload(
    payload, *, max_operations, max_depth, max_matrix_qubits, max_matrix_entries, max_register_bits
):
    from .core import integer
    from .parameters import _expression_node_budget

    expression_limit = _expression_node_budget()
    max_operations = integer(max_operations, "max_operations")
    max_depth = integer(max_depth, "max_depth")
    if max_matrix_qubits is not None:
        max_matrix_qubits = integer(max_matrix_qubits, "max_matrix_qubits")
    if max_matrix_entries is not None:
        max_matrix_entries = integer(max_matrix_entries, "max_matrix_entries")
    entry_limit = None
    # Sparse IR stores only declared widths and active indices, not one
    # object per register bit. A caller may still impose an explicit limit.
    effective_register_bits = (
        None if max_register_bits is None else integer(max_register_bits, "max_register_bits", 1)
    )

    def fail(limit, location):
        raise ValidationError(f"IR exceeds {limit} at {location}.")

    pending, count, matrix_entries = [(payload, 0, "")], 0, 0
    while pending:
        body, depth, prefix = pending.pop()
        if depth > min(max_depth, 128):
            fail("max_depth", prefix or "circuit")
        if not isinstance(body, dict) or not isinstance(body.get("operations"), list):
            raise ValidationError("Operations must be a JSON array.")
        width = integer(body.get("num_qubits"), "num_qubits", 1) + integer(
            body.get("num_clbits"), "num_clbits"
        )
        if effective_register_bits is not None and width > effective_register_bits:
            fail("max_register_bits", prefix or "circuit")
        check_expression_payload(
            body.get("global_phase"), prefix + "global_phase", max_nodes=expression_limit
        )
        for index, op in enumerate(body["operations"]):
            location = f"{prefix}operations[{index}]"
            count += 1
            if count > max_operations:
                fail("max_operations", location)
            if not isinstance(op, dict):
                raise ValidationError(f"Invalid operation at {location}.")
            if any(not isinstance(op.get(key), list) for key in ("qubits", "clbits", "params")):
                raise ValidationError("Operation operands and parameters must be JSON arrays.")
            for i, value in enumerate(op["params"]):
                check_expression_payload(
                    value, f"{location}.params[{i}]", max_nodes=expression_limit
                )
            matrices = []
            if op.get("matrix") is not None:
                matrices.append(op["matrix"])
            if op.get("kraus") is not None:
                if not isinstance(op["kraus"], list):
                    raise ValidationError(f"Kraus payload must be a JSON array at {location}.")
                matrices.extend(op["kraus"])
            if matrices:
                if max_matrix_qubits is not None and len(op["qubits"]) > max_matrix_qubits:
                    fail("max_matrix_qubits", location)
                # Check the aggregate before walking entries or decoding complex numbers.
                if entry_limit is None:
                    entry_limit = matrix_entry_budget(max_matrix_entries)
                remaining = entry_limit - matrix_entries
                if remaining < 1 or 2 * len(op["qubits"]) >= remaining.bit_length():
                    fail("max_matrix_entries", location)
                dimension = 2 ** len(op["qubits"])
                matrix_entries += len(matrices) * dimension**2
                if matrix_entries > entry_limit:
                    fail("max_matrix_entries", location)
                for matrix in matrices:
                    if (
                        not isinstance(matrix, list)
                        or len(matrix) != dimension
                        or any(not isinstance(row, list) or len(row) != dimension for row in matrix)
                    ):
                        raise ValidationError(f"Invalid matrix dimensions at {location}.")
            blocks = op.get("blocks", [])
            if not isinstance(blocks, list):
                raise ValidationError("Blocks must be a JSON array.")
            if len(blocks) > 2:
                raise ValidationError(f"Invalid branch count at {location}.")
            pending.extend(
                (block, depth + 1, f"{location}.blocks[{i}].") for i, block in enumerate(blocks)
            )


def bounded_circuit_json(circuit, maximum, *, indent=2, collect=True):
    """Admit expanded IR output before constructing nested dictionaries."""
    from .core import integer
    from .parameters import _expression_node_budget, _postorder, _tree_profile

    maximum = integer(maximum, "max_bytes", 1)
    if indent is not None:
        if isinstance(indent, bool) or not isinstance(indent, (int, str)):
            raise ValidationError(
                "IR JSON indent must be None, a non-negative integer, or a short string."
            )
        if isinstance(indent, int):
            if indent < 0 or indent > 64:
                raise ValidationError("IR JSON indent must be between 0 and 64.")
        elif len(indent.encode("utf-8")) > 64:
            raise ValidationError("IR JSON indent string exceeds 64 bytes.")
    expression_limit = _expression_node_budget()
    pending, profile, checked_names, lower = [(circuit, 0)], {}, set(), 0
    while pending:
        body, depth = pending.pop()
        if depth > 128:
            raise ValidationError("Serialized IR exceeds its control-depth budget.")
        lower += 64
        roots = [body.global_phase]
        for operation in body.operations:
            lower += 64 + len(operation.qubits) + len(operation.clbits)
            if operation.condition is not None:
                lower += len(operation.condition.bits)
            if operation.matrix is not None:
                lower += 9 * len(operation.matrix) ** 2
            if operation.kraus is not None:
                lower += 9 * sum(len(matrix) ** 2 for matrix in operation.kraus)
            roots.extend(operation.params)
            pending.extend((block, depth + 1) for block in operation.blocks)
            if lower > maximum:
                raise ValidationError("IR JSON exceeds max_bytes.")
        for root in roots:
            lower += 6 * _tree_profile(root, profile, max_nodes=expression_limit)[0]
            if lower > maximum:
                raise ValidationError("IR JSON exceeds max_bytes.")
            for value in _postorder((root,), checked_names):
                checked_names.add(id(value))
                if any(len(name) > maximum for name, _ in value.terms):
                    raise ValidationError("IR JSON exceeds max_bytes.")
    pieces, size = [], 0
    try:
        encoder = json.JSONEncoder(indent=indent, allow_nan=False)
        for piece in encoder.iterencode(circuit.to_dict()):
            size += len(piece.encode("utf-8"))
            if size > maximum:
                raise ValidationError("IR JSON exceeds max_bytes.")
            if collect:
                pieces.append(piece)
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError("IR JSON exceeds its serialization limits.") from exc
    return "".join(pieces) if collect else None
