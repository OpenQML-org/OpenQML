"""OpenQASM 2/3 standard-gate and conditional-control conversion."""

from __future__ import annotations

import keyword
import math
import re
from collections import Counter, deque
from dataclasses import replace

from ...errors import ConversionError, ValidationError, conversion_error
from ...ir._serialization import resolve_operation_limit, resolve_serialization_limit
from ...ir._traversal import run_frames
from ...ir.core import GATES_V3, UNITARY_GATES, Circuit, ClassicalCondition, Operation, integer
from ...ir.parameters import Expression, expression, parameter_name
from .._qasm import (
    _DECIMAL,
    _MAX_INTEGER_LITERAL_CHARS,
    _QASM_KEYWORDS,
    _UNSIGNED_LITERAL,
    decimal_integer,
    unsigned_literal,
)
from ._common import bound_for_export
from ._common import parse_angle_expression as _angle

# Precompiled lexical and grammar patterns.
_CLEAN_SCAN_RE = re.compile(
    r"""(?:"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|//[^\n]*|/\*[\s\S]*?\*/|["']|/\*)"""
)
_STMT_TOKEN_RE = re.compile(
    r"""(?:"(?:\\[\s\S]|[^"\\])*(?:"|$)|'(?:\\[\s\S]|[^'\\])*(?:'|$)|[\[\];{}])"""
)
_HEADER_RE = re.compile(r"OPENQASM\s+(2(?:\.0)?|3(?:\.[01])?)")
_DECL3_RE = re.compile(rf"(qubit|bit)(?:\[\s*({_DECIMAL})\s*\])?\s+([A-Za-z_]\w*)", re.ASCII)
_DECL2_RE = re.compile(r"(qreg|creg)\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]", re.ASCII)
_REF_RE = re.compile(
    r"([A-Za-z_]\w*)(?:\s*\[\s*(\d+|\{\s*\d+(?:\s*,\s*\d+)*\s*\})\s*\])?",
    re.ASCII,
)
_IDENT_RE = re.compile(r"\b[A-Za-z_]\w*\b")
_UNSIGNED_LITERAL_RE = re.compile(_UNSIGNED_LITERAL)
_CAST_RE = re.compile(rf"(uint(?:\[\s*({_DECIMAL})\s*\])?|bool)\s*\(\s*({_UNSIGNED_LITERAL})\s*\)")
_GUARD_ATOM_RE = re.compile(
    r"([A-Za-z_]\w*(?:\[\s*(?:\d+|\{\s*\d+(?:\s*,\s*\d+)*\s*\})\s*\])?)"
    rf"\s*(?:==\s*(true|false|{_UNSIGNED_LITERAL}))?",
    re.ASCII,
)
_ELSE_IF_RE = re.compile(r"else\s+if\b")
_GUARD_RE = re.compile(r"(if|while|switch)\s*\(\s*(.*?)\s*\)", re.S)
_CASE_RE = re.compile(r"case\s+(\d+(?:\s*,\s*\d+)*)|default")
_UINT_BOOL_WORD_RE = re.compile(r"\b(?:uint|bool)\b")
_INCLUDE_RE = re.compile(r"""include\s+(?:"([^"\n]+)"|'([^'\n]+)')""")
_TYPED_RE = re.compile(
    rf"((?:uint|int)(?:\[\s*({_DECIMAL})\s*\])?|bool)\s+([A-Za-z_]\w*)(?:\s*=\s*(.+))?",
    re.ASCII | re.S,
)
_INPUT_RE = re.compile(r"input\s+float(?:\[64\])?\s+([A-Za-z_]\w*)", re.ASCII)
_MEAS2_RE = re.compile(r"measure\s+(.+?)\s*->\s*(.+)")
_MEAS3_RE = re.compile(r"(.+?)\s*=\s*measure\s+(.+)")
_UPDATE1_RE = re.compile(r"([A-Za-z_]\w*)\s*([+-])=\s*(\d+)", re.ASCII)
_UPDATE2_RE = re.compile(r"([A-Za-z_]\w*)\s*=\s*\1\s*([+-])\s*(\d+)", re.ASCII)
_ASSIGN_RE = re.compile(r"(.+?)\s*=\s*(.+)")
_BIT_REF_PAT = r"([A-Za-z_]\w*(?:\s*\[.+\])?)"
_COPY_RE = re.compile(_BIT_REF_PAT + r"\s*=\s*" + _BIT_REF_PAT)
_UINT_CAST_START_RE = re.compile(r"uint\s*(?:\[|\()")
_GPHASE_RE = re.compile(r"gphase\s*\((.*)\)", re.S)
_PREFIX_RE = re.compile(r"([A-Za-z_]\w*)", re.ASCII)

# Fast-path patterns for standard indexed gates and measurements.
_GATE_ALIASES = {"u1": "p", "i": "id", "CX": "cx", "U": "u", "u3": "u"}
_ALLOWED_GATES = frozenset((GATES_V3 | {"reset"}) - {"measure", "unitary"})
_QASM2_FORBIDDEN_U = frozenset({"U", "u", "u2", "u3"})
_FAST_GATE_NAMES = frozenset((_ALLOWED_GATES | _GATE_ALIASES.keys()) - {"barrier"})
_FAST_GATE_RE = re.compile(
    r"([A-Za-z_]\w*)"
    r"(?:\s*\((.*)\))?"
    r"\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]"
    r"(?:\s*,\s*([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\])?\Z",
    re.ASCII | re.S,
)
_FAST_MEAS3_RE = re.compile(
    r"([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*=\s*measure\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\Z",
    re.ASCII,
)
_FAST_MEAS2_RE = re.compile(
    r"measure\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*->\s*([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\Z",
    re.ASCII,
)

# Precomputed angle constants and fast-path numeric / pi-multiple patterns.
_EXPR_ZERO = expression(0)
_EXPR_PI = expression(math.pi)
_EXPR_TAU = expression(math.tau)
_EXPR_EULER = expression(math.e)
_CONST_FLOAT = {"pi": math.pi, "tau": math.tau, "euler": math.e}
_ANGLE_CONSTS = {
    "0": _EXPR_ZERO,
    "0.0": _EXPR_ZERO,
    "pi": _EXPR_PI,
    "tau": _EXPR_TAU,
    "euler": _EXPR_EULER,
    "-pi": expression(-math.pi),
    "-tau": expression(-math.tau),
    "-euler": expression(-math.e),
    "pi/2": expression(math.pi / 2),
    "-pi/2": expression(-math.pi / 2),
    "pi/4": expression(math.pi / 4),
    "-pi/4": expression(-math.pi / 4),
    "pi/8": expression(math.pi / 8),
    "-pi/8": expression(-math.pi / 8),
    "2*pi": expression(2 * math.pi),
    "-2*pi": expression(-2 * math.pi),
}
_SIMPLE_FLOAT_RE = re.compile(
    r"[+-]?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z",
    re.ASCII,
)
_PI_EXPR_RE = re.compile(
    r"([+-])?\s*(?:((?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)\s*\*\s*)?(pi|tau|euler)"
    r"(?:\s*/\s*((?:0|[1-9]\d*)(?:\.\d*)?|\.\d+))?\Z",
    re.ASCII,
)
_SUPPORTED_FUNCS = frozenset({"sin", "cos", "tan", "exp", "log", "sqrt"})
_FORMAT_BINOPS = {"add": "+", "mul": "*", "div": "/", "pow": "**"}


def _check_angle_name(name):
    if (
        not name.isascii()
        or not name.isidentifier()
        or keyword.iskeyword(name)
        or name in _QASM_KEYWORDS
    ):
        raise conversion_error(
            "INVALID_PARAMETER", "Parameter name is not a portable OpenQASM identifier."
        )


def _clean_source_fast(text, max_source_bytes=2_000_000):
    """Strip comments while preserving strings, line numbers, and byte budgets."""
    integer(max_source_bytes, "max_source_bytes", 1)
    if not isinstance(text, str):
        raise conversion_error("SOURCE_TYPE", "OpenQASM source must be a string.")
    if len(text) > max_source_bytes:
        raise conversion_error("SOURCE_LIMIT", "OpenQASM source exceeds the configured byte limit.")
    if text.isascii():
        size = len(text)
    else:
        try:
            size = len(text.encode("utf-8"))
        except UnicodeError as exc:
            raise conversion_error(
                "SOURCE_ENCODING", "OpenQASM source must be valid UTF-8."
            ) from exc
    if size > max_source_bytes:
        raise conversion_error("SOURCE_LIMIT", "OpenQASM source exceeds the configured byte limit.")
    if "//" not in text and "/*" not in text and '"' not in text and "'" not in text:
        return text
    has_comments = "//" in text or "/*" in text
    if not has_comments:
        for match in _CLEAN_SCAN_RE.finditer(text):
            token = match.group(0)
            if len(token) == 1:
                raise conversion_error("SYNTAX", "Unterminated source string.")
        return text
    pieces = []
    last = 0
    for match in _CLEAN_SCAN_RE.finditer(text):
        token = match.group(0)
        first = token[0]
        if first == '"' or first == "'":
            if len(token) == 1:
                raise conversion_error("SYNTAX", "Unterminated source string.")
            continue
        if token == "/*":
            raise conversion_error("SYNTAX", "Unterminated block comment.")
        start, end = match.span()
        pieces.append(text[last:start])
        if first == "/" and token[1] == "*":
            if "\n" in token:
                pieces.append("\n".join(" " * len(part) for part in token.split("\n")))
            else:
                pieces.append(" " * (end - start))
        else:
            pieces.append(" " * (end - start))
        last = end
    if not pieces:
        return text
    pieces.append(text[last:])
    return "".join(pieces)


def _statements(text):
    """Split semicolons/braces outside strings, retaining original source lines."""
    tokens = []
    start = 0
    line = 1
    start_line = 1
    brackets = 0
    last_pos = 0
    append_token = tokens.append
    count_nl = text.count
    for match in _STMT_TOKEN_RE.finditer(text):
        pos = match.start()
        char = text[pos]
        if char == '"' or char == "'":
            continue
        if char == "[":
            brackets += 1
            continue
        if char == "]":
            brackets -= 1
            if brackets < 0:
                line += count_nl("\n", last_pos, pos)
                raise conversion_error("SYNTAX", "Unmatched closing bracket.", f"line {line}")
            continue
        if brackets:
            continue
        line += count_nl("\n", last_pos, pos)
        last_pos = pos
        piece = text[start:pos]
        stripped = piece.strip()
        if char == "}":
            if stripped:
                leading_len = len(piece) - len(piece.lstrip())
                location = start_line + piece.count("\n", 0, leading_len)
                raise conversion_error(
                    "SYNTAX", "Missing semicolon before closing brace.", f"line {location}"
                )
            append_token(("close", "", line))
        elif stripped:
            leading_len = len(piece) - len(piece.lstrip())
            location = start_line + piece.count("\n", 0, leading_len)
            append_token(("open" if char == "{" else "statement", stripped, location))
        else:
            raise conversion_error("SYNTAX", "Empty statement or block header.", f"line {line}")
        start = pos + 1
        start_line = line
    if brackets:
        line += count_nl("\n", last_pos)
        raise conversion_error("SYNTAX", "Unclosed square bracket.", f"line {line}")
    if text[start:].strip():
        raise conversion_error(
            "SYNTAX", "Every statement must end with a semicolon.", f"line {start_line}"
        )
    return tokens


def _phase_sum(values):
    while len(values) > 1:
        values = [values[i] + values[i + 1] for i in range(0, len(values) - 1, 2)] + (
            values[-1:] if len(values) % 2 else []
        )
    return values[0] if values else Expression()


def _balanced_parens(text):
    """Return True if parentheses in text stay non-negative and end balanced."""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def from_openqasm(
    text: str,
    *,
    expected_version=None,
    max_source_bytes=None,
    max_operations=None,
    max_register_bits=None,
    max_depth=None,
) -> Circuit:
    max_source_bytes = (
        resolve_serialization_limit()
        if max_source_bytes is None
        else integer(max_source_bytes, "max_source_bytes", 1)
    )
    max_operations = resolve_operation_limit(max_operations)
    if max_register_bits is not None:
        integer(max_register_bits, "max_register_bits", 1)
    # Each nested control consumes work. The work budget is a derived upper
    # bound on depth, not a fixed language/recursion limit.
    max_depth = (
        max_operations
        if max_depth is None
        else min(max_operations, integer(max_depth, "max_depth"))
    )
    text = _clean_source_fast(text, max_source_bytes)
    statements = _statements(text)
    if not statements:
        raise conversion_error("QASM_VERSION", "Missing OPENQASM header.")
    header = _HEADER_RE.fullmatch(statements[0][1])
    if not header:
        raise conversion_error("QASM_VERSION", "Expected an OpenQASM 2.0, 3.0 or 3.1 header.")
    version = int(header.group(1)[0])
    if expected_version is not None and (
        type(expected_version) is not int or version != expected_version
    ):
        raise conversion_error(
            "QASM_VERSION", "Source header differs from requested source format."
        )
    from ._qasm_runtime import (
        Predicate,
        Switch,
        addressed,
        comparison,
        counter,
        runtime_address,
        split_operands,
        unsigned_word,
    )

    qregs, cregs, symbols, unsigned, signed = {}, {}, set(), set(), set()
    declaration_re = _DECL2_RE if version == 2 else _DECL3_RE
    user_bits = 0
    if version == 3:
        for k, stmt_text, line in statements:
            if k == "statement" and stmt_text.startswith("bit"):
                m = _DECL3_RE.fullmatch(stmt_text)
                if m and m[1] == "bit":
                    user_bits += decimal_integer(m[2] or "1", f"line {line}")
    if max_register_bits is not None and user_bits > max_register_bits:
        raise conversion_error("REGISTER_LIMIT", "Register size exceeds the configured limit.")
    next_bit = 0
    bounds, saved = {}, []

    nq, nc, operations, phase = 0, 0, [], []
    stack, work, skip_else = [], 0, False
    angle_cache = {}
    op_cache = {}
    qasm_reserved = None

    def parse_angle(raw, location):
        if len(raw) > 16_384:
            raise conversion_error("EXPRESSION_LIMIT", "Angle expression is too long.", location)
        key = raw.strip()
        cached = angle_cache.get(key)
        if cached is not None:
            return cached
        res = _angle(key, symbols, location)
        if len(angle_cache) < 4096:
            angle_cache[key] = res
        return res

    def reference(token, registers, location, *, dynamic=False):
        match = _REF_RE.fullmatch(token.strip())
        if not match and dynamic and version == 3:
            if signed and signed.intersection(_IDENT_RE.findall(token)):
                raise conversion_error(
                    "UNSUPPORTED_STATEMENT",
                    "This signed dynamic address requires the SDK frontend.",
                    location,
                )
            return runtime_address(token, registers, cregs, bounds, max_operations - work, location)
        if not match or match.group(1) not in registers:
            raise conversion_error(
                "REGISTER_REFERENCE", f"Unknown register reference {token!r}.", location
            )
        start, width = registers[match.group(1)]
        if match.group(2) is None:
            if width > max_operations - work:
                raise conversion_error(
                    "OPERATION_LIMIT",
                    "Register expansion exceeds the remaining work budget.",
                    location,
                )
            return tuple(range(start, start + width))
        selector = match.group(2)
        indices = (
            tuple(decimal_integer(i.strip(), location) for i in selector[1:-1].split(","))
            if selector.startswith("{")
            else (decimal_integer(selector, location),)
        )
        if len(indices) > max_operations - work:
            raise conversion_error(
                "OPERATION_LIMIT", "Index set exceeds the work budget.", location
            )
        if any(index >= width for index in indices):
            raise conversion_error("REGISTER_BOUNDS", "Register index is out of bounds.", location)
        return tuple(start + index for index in indices)

    def append(op, location):
        nonlocal work
        work += 1
        if work > max_operations:
            raise conversion_error(
                "OPERATION_LIMIT", "Expanded gate count exceeds limit.", location
            )
        operations.append(op)

    def add_bound(condition, truth):
        if isinstance(condition, Predicate):
            digits, upper = condition.digits, condition.high if truth else condition.low
        elif isinstance(condition, ClassicalCondition) and truth:
            digits, upper = tuple((b, i) for i, b in enumerate(condition.bits)), condition.value + 1
        else:
            return
        if upper is not None:
            bounds[digits] = min(upper, bounds.get(digits, upper))

    def extend(new_ops, location):
        nonlocal work
        for op in new_ops:
            writes = set(op.clbits) if op.clbits else None
            if op.blocks:
                if writes is None:
                    writes = set()
                for child in op.blocks:
                    for _, sub in child.walk_operations():
                        work += 1
                        if work >= max_operations:
                            raise conversion_error(
                                "OPERATION_LIMIT", "Control exceeds max_operations.", location
                            )
                        writes.update(sub.clbits)
            if writes and (bounds or saved):
                for scope in (*saved, bounds):
                    for digits in tuple(scope):
                        if any(b in writes for b, _ in digits):
                            del scope[digits]
            append(op, location)

    def emit(groups, factory, location):
        extend(
            addressed(
                groups,
                factory,
                nq or 1,
                nc,
                max_operations - work,
                max_depth - len(stack),
                location,
            ),
            location,
        )

    def copy_bit(source, target):
        empty = Circuit(nq or 1, num_clbits=nc)
        return Operation(
            "if_else",
            (),
            condition=ClassicalCondition((source,), 1),
            blocks=(empty.classical_set(target, 1), empty.classical_set(target, 0)),
        )

    def copy_word(destinations, sources, location):
        if len(destinations) != len(sources) or len(set(destinations)) != len(destinations):
            raise conversion_error(
                "CLASSICAL_STORE_WIDTH",
                "Register assignments need equal, distinct targets.",
                location,
            )
        pending = {dst: src for dst, src in zip(destinations, sources, strict=True) if dst != src}
        uses = Counter(pending.values())
        ready = deque(bit for bit in pending if not uses[bit])
        while ready:
            dst = ready.popleft()
            src = pending.pop(dst)
            yield copy_bit(src, dst)
            uses[src] -= 1
            if src in pending and not uses[src]:
                ready.append(src)
        empty = Circuit(nq or 1, num_clbits=nc)
        for start in destinations:
            dst = start
            while dst in pending:
                src = pending.pop(dst)
                if src == start:
                    break
                swap = empty.if_else(
                    ClassicalCondition((dst, src), 2),
                    empty.classical_set(dst, 1).classical_set(src, 0),
                    empty.if_else(
                        ClassicalCondition((dst, src), 1),
                        empty.classical_set(dst, 0).classical_set(src, 1),
                    ),
                )
                yield from swap.operations
                dst = src

    def literal_value(source, location):
        if source.startswith("-") and _UNSIGNED_LITERAL_RE.fullmatch(source[1:].lstrip()):
            return -unsigned_literal(source[1:].lstrip(), location)
        if _UNSIGNED_LITERAL_RE.fullmatch(source):
            return unsigned_literal(source, location)
        if source in {"true", "false"}:
            return int(source == "true")
        cast = _CAST_RE.fullmatch(source)
        if cast:
            value = unsigned_literal(cast[3], location)
            if cast[1] == "bool":
                return int(bool(value))
            width = decimal_integer(cast[2] or "32", location)
            if not width:
                raise conversion_error(
                    "CLASSICAL_STORE_WIDTH", "A cast needs positive width.", location
                )
            return value if width >= value.bit_length() else value % (1 << width)
        return None

    def classical_guard(source, location):
        """Parse equality conjunctions without expanding their branch bodies."""
        position, depth, expect_term, terms = 0, 0, True, 0
        assignments = {}
        possible = True
        while position < len(source):
            if source[position].isspace():
                position += 1
                continue
            if expect_term and source[position] == "(":
                depth += 1
                if depth > max_operations:
                    raise conversion_error(
                        "EXPRESSION_LIMIT", "Guard grouping exceeds its work budget.", location
                    )
                position += 1
                continue
            if not expect_term and source[position] == ")" and depth:
                depth -= 1
                position += 1
                continue
            if not expect_term and source.startswith("&&", position):
                expect_term, position = True, position + 2
                continue
            match = _GUARD_ATOM_RE.match(source, position) if expect_term else None
            if match is None:
                raise conversion_error(
                    "UNSUPPORTED_STATEMENT",
                    "Use bit/register equality guards joined by &&.",
                    location,
                )
            literal = match.group(2)
            if not literal and match[1] in {"true", "false"}:
                possible &= match[1] == "true"
                position, expect_term = match.end(), False
                terms += 1
                continue
            bits = reference(match[1], cregs, location)
            if literal in {"true", "false"} and len(bits) != 1:
                raise conversion_error(
                    "CLASSICAL_CONDITION", "Boolean equality requires one bit.", location
                )
            if literal is None and len(bits) != 1:
                raise conversion_error(
                    "UNSUPPORTED_STATEMENT", "Bare guards require a single bit.", location
                )
            value = (
                1
                if literal in {None, "true"}
                else 0
                if literal == "false"
                else unsigned_literal(literal, location)
            )
            if len(set(bits)) != len(bits):
                raise conversion_error("CLASSICAL_CONDITION", "Repeated condition bits.", location)
            possible &= value.bit_length() <= len(bits)
            for i, bit in enumerate(bits):
                wanted = (value >> i) & 1
                if bit in assignments:
                    possible &= assignments[bit] == wanted
                assignments[bit] = wanted
            terms += 1
            if terms > max_operations:
                raise conversion_error(
                    "EXPRESSION_LIMIT", "Guard exceeds its term budget.", location
                )
            position, expect_term = match.end(), False
        if expect_term or depth:
            raise conversion_error("SYNTAX", "Incomplete conditional guard.", location)
        if terms > max_operations:
            raise conversion_error("EXPRESSION_LIMIT", "Guard exceeds its term budget.", location)
        if not possible or not assignments:
            return possible
        return ClassicalCondition(
            tuple(assignments), sum(value << i for i, value in enumerate(assignments.values()))
        )

    fast_gate_match = _FAST_GATE_RE.match
    fast_meas3_match = _FAST_MEAS3_RE.match
    fast_meas2_match = _FAST_MEAS2_RE.match
    qregs_get = qregs.get
    cregs_get = cregs.get
    gate_aliases_get = _GATE_ALIASES.get

    for index, (kind, statement, line) in enumerate(statements[1:], 1):
        if skip_else:
            skip_else = False
            continue
        if kind == "statement" and not (stack and stack[-1][0] == "switch"):
            # Fast path for standard indexed 1q/2q gates and single-bit measurements.
            gm = fast_gate_match(statement)
            if gm is not None:
                raw_name = gm.group(1)
                if raw_name in _FAST_GATE_NAMES and not (
                    version == 2 and raw_name in _QASM2_FORBIDDEN_U
                ):
                    reg1 = qregs_get(gm.group(3))
                    i1_s = gm.group(4)
                    if reg1 is not None and len(i1_s) <= 10:
                        idx1 = int(i1_s)
                        if idx1 < reg1[1]:
                            r2 = gm.group(5)
                            if r2 is None:
                                qubits = (reg1[0] + idx1,)
                                regs_ok = True
                            else:
                                reg2 = qregs_get(r2)
                                i2_s = gm.group(6)
                                if reg2 is not None and len(i2_s) <= 10:
                                    idx2 = int(i2_s)
                                    if idx2 < reg2[1]:
                                        qubits = (reg1[0] + idx1, reg2[0] + idx2)
                                        regs_ok = True
                                    else:
                                        regs_ok = False
                                else:
                                    regs_ok = False
                            if regs_ok:
                                params_s = gm.group(2)
                                if params_s is None:
                                    params = ()
                                    params_ok = True
                                elif ")" not in params_s or _balanced_parens(params_s):
                                    location = f"line {line}"
                                    if "," not in params_s:
                                        params = (parse_angle(params_s, location),)
                                    else:
                                        params = tuple(
                                            parse_angle(p, location) for p in params_s.split(",")
                                        )
                                    params_ok = True
                                else:
                                    params_ok = False
                                if params_ok:
                                    canon = gate_aliases_get(raw_name, raw_name)
                                    if not params:
                                        op_key = (canon, qubits)
                                    elif len(params) == 1:
                                        op_key = (canon, qubits, id(params[0]))
                                    else:
                                        op_key = (canon, qubits, tuple(id(p) for p in params))
                                    op = op_cache.get(op_key)
                                    if op is None:
                                        try:
                                            op = Operation(canon, qubits, params)
                                        except ValidationError as exc:
                                            raise conversion_error(
                                                "INVALID_OPERATION", str(exc), f"line {line}"
                                            ) from exc
                                        if len(op_cache) < 8192:
                                            op_cache[op_key] = op
                                    work += 1
                                    if work > max_operations:
                                        raise conversion_error(
                                            "OPERATION_LIMIT",
                                            "Expanded gate count exceeds limit.",
                                            f"line {line}",
                                        )
                                    operations.append(op)
                                    continue
            if version == 3 and "measure" in statement:
                mm = fast_meas3_match(statement)
                if mm is not None:
                    creg = cregs_get(mm.group(1))
                    qreg = qregs_get(mm.group(3))
                    ci_s, qi_s = mm.group(2), mm.group(4)
                    if (
                        creg is not None
                        and qreg is not None
                        and len(ci_s) <= 10
                        and len(qi_s) <= 10
                    ):
                        ci, qi = int(ci_s), int(qi_s)
                        if ci < creg[1] and qi < qreg[1]:
                            c_bit = creg[0] + ci
                            if bounds or saved:
                                for scope in (*saved, bounds):
                                    for digits in tuple(scope):
                                        if any(b == c_bit for b, _ in digits):
                                            del scope[digits]
                            work += 1
                            if work > max_operations:
                                raise conversion_error(
                                    "OPERATION_LIMIT",
                                    "Expanded gate count exceeds limit.",
                                    f"line {line}",
                                )
                            operations.append(
                                Operation("measure", (qreg[0] + qi,), clbits=(c_bit,))
                            )
                            continue
            if statement.startswith("measure"):
                mm = fast_meas2_match(statement)
                if mm is not None:
                    qreg = qregs_get(mm.group(1))
                    creg = cregs_get(mm.group(3))
                    qi_s, ci_s = mm.group(2), mm.group(4)
                    if (
                        qreg is not None
                        and creg is not None
                        and len(qi_s) <= 10
                        and len(ci_s) <= 10
                    ):
                        qi, ci = int(qi_s), int(ci_s)
                        if qi < qreg[1] and ci < creg[1]:
                            c_bit = creg[0] + ci
                            if bounds or saved:
                                for scope in (*saved, bounds):
                                    for digits in tuple(scope):
                                        if any(b == c_bit for b, _ in digits):
                                            del scope[digits]
                            work += 1
                            if work > max_operations:
                                raise conversion_error(
                                    "OPERATION_LIMIT",
                                    "Expanded gate count exceeds limit.",
                                    f"line {line}",
                                )
                            operations.append(
                                Operation("measure", (qreg[0] + qi,), clbits=(c_bit,))
                            )
                            continue

        location = f"line {line}"
        if kind == "close":
            if not stack:
                raise conversion_error("SYNTAX", "Unmatched closing brace.", location)
            control, parent_ops, parent_phase, condition, true_body = stack.pop()
            child = Circuit(nq, tuple(operations), nc, _phase_sum(phase))
            if (
                control == "if"
                and true_body is None
                and index + 1 < len(statements)
                and statements[index + 1][:2] == ("open", "else")
            ):
                stack.append((control, parent_ops, parent_phase, condition, child))
                bounds = saved[-1].copy()
                add_bound(condition, False)
                operations, phase, skip_else = [], [], True
                continue
            operations, phase = parent_ops, parent_phase
            bounds = saved.pop()
            if control == "case":
                stack[-1][3].add(condition, child, location)
                continue
            empty = Circuit(nq, num_clbits=nc)
            if control == "switch":
                part = condition.lower(
                    nq, nc, max_operations - true_body, max_depth - len(stack), location
                )
                work = max(work, true_body + sum(1 for _ in part.walk_operations()))
                operations.extend(part.operations)
                phase.append(part.global_phase)
            elif control == "while":
                if isinstance(condition, Predicate):
                    if condition.equality is not None and not condition.inverted:
                        condition = condition.equality
                    else:
                        original_work = sum(1 for _ in child.walk_operations())
                        child = condition.select(
                            child,
                            empty.break_loop(),
                            nq,
                            nc,
                            max_operations - work + original_work,
                            max_depth - len(stack) - 1,
                            location,
                        )
                        work += sum(1 for _ in child.walk_operations()) - original_work
                        condition = None
                if condition is not False:
                    operations.append(
                        Operation("while_loop", (), condition=condition, blocks=(child,))
                    )
            else:
                high, low = (child, empty) if true_body is None else (true_body, child)
                if isinstance(condition, Predicate):
                    charged = sum(1 for body in (high, low) for _ in body.walk_operations())
                    part = condition.select(
                        high,
                        low,
                        nq,
                        nc,
                        max_operations - work + charged + 1,
                        max_depth - len(stack),
                        location,
                    )
                    work += max(0, sum(1 for _ in part.walk_operations()) - charged - 1)
                elif isinstance(condition, bool):
                    part = high if condition else low
                else:
                    part = empty.if_else(condition, high, low)
                operations.extend(part.operations)
                phase.append(part.global_phase)
            if work > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "Control expansion exceeds max_operations.", location
                )
            continue
        in_switch = bool(stack and stack[-1][0] == "switch")
        if in_switch and kind != "open":
            raise conversion_error(
                "SYNTAX", "A switch must contain case or default arms.", location
            )
        if kind == "open":
            if version == 3 and _ELSE_IF_RE.match(statement):
                raise conversion_error(
                    "UNSUPPORTED_STATEMENT",
                    "Use a nested if inside an else block with the built-in frontend.",
                    location,
                )
            guard = _GUARD_RE.fullmatch(statement)
            case = _CASE_RE.fullmatch(statement)
            if version != 3 or not (case or guard) or bool(case) != in_switch:
                raise conversion_error(
                    "UNSUPPORTED_STATEMENT",
                    "Expected a braced if, while, switch or case.",
                    location,
                )
            if not nq:
                raise conversion_error(
                    "NO_QUBITS", "Declare qubits before control blocks.", location
                )
            if len(stack) >= max_depth:
                raise conversion_error(
                    "CONTROL_DEPTH_LIMIT", "Control nesting exceeds max_depth.", location
                )
            checkpoint = work
            if case:
                control = "case"
                condition = (
                    None
                    if not case[1]
                    else tuple(decimal_integer(v.strip(), location) for v in case[1].split(","))
                )
                work += len(condition) if condition else 1
            else:
                control, test = guard.groups()
                uses_signed = bool(signed and signed.intersection(_IDENT_RE.findall(test)))
                if control == "switch":
                    if uses_signed:
                        raise conversion_error(
                            "UNSUPPORTED_STATEMENT",
                            "Signed switch selectors require the SDK frontend.",
                            location,
                        )
                    condition = Switch(unsigned_word(test, cregs, max_operations - work, location))
                elif uses_signed:
                    from ._qasm_runtime import signed_comparison

                    condition = signed_comparison(
                        test, signed, cregs, max_operations - work, max_depth - len(stack), location
                    )
                elif test.strip() in {"true", "false"}:
                    condition = test.strip() == "true"
                    if condition and control == "while":
                        condition = None
                else:
                    try:
                        condition = classical_guard(test, location)
                    except ConversionError as error:
                        code = error.diagnostics[0].code
                        if code != "UNSUPPORTED_STATEMENT" and not (
                            code == "REGISTER_REFERENCE" and _UINT_BOOL_WORD_RE.search(test)
                        ):
                            raise
                        condition = comparison(
                            test,
                            cregs,
                            max_operations - work,
                            max_depth - len(stack),
                            location,
                            bounds=None if control == "while" else bounds,
                        )
                if control == "while" and condition is True:
                    condition = None
            work += 1
            if work > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "Control exceeds the operation limit.", location
                )
            stack.append(
                (control, operations, phase, condition, checkpoint if control == "switch" else None)
            )
            saved.append(bounds)
            bounds = {} if control == "while" else bounds.copy()
            add_bound(condition, True)
            operations, phase = [], []
            continue
        if version == 3 and statement in {"break", "continue"}:
            if not any(f[0] == "while" for f in stack):
                raise conversion_error(
                    "CLASSICAL_CONTROL", f"{statement} needs an enclosing loop.", location
                )
            append(Operation(statement + "_loop", ()), location)
            continue
        if statement.startswith("include"):
            include = _INCLUDE_RE.fullmatch(statement)
            if include:
                if stack:
                    raise conversion_error(
                        "BLOCK_DECLARATION", "Includes must be top-level.", location
                    )
                expected = "qelib1.inc" if version == 2 else "stdgates.inc"
                if (include[1] or include[2]) != expected or (version == 2 and include[2]):
                    raise conversion_error(
                        "INCLUDE_UNSUPPORTED",
                        "Only the standard gate include is allowed.",
                        location,
                        "External includes are never read from disk.",
                    )
                continue
        if version == 3 and statement.startswith(("uint", "int", "bool")):
            typed = _TYPED_RE.fullmatch(statement)
            if typed:
                if qasm_reserved is None:
                    from ..conversion import _QASM_RESERVED as qasm_reserved

                width = 1 if typed[1] == "bool" else decimal_integer(typed[2] or "32", location)
                name, initial = typed[3], (typed[4] or "0").strip()
                is_signed = typed[1].startswith("int")
                if (
                    stack
                    or width < 1
                    or name in (qasm_reserved | symbols | qregs.keys() | cregs.keys())
                ):
                    raise conversion_error(
                        "REGISTER_DECLARATION",
                        "Expected a new top-level unsigned register.",
                        location,
                    )
                start = max(nc, user_bits)
                if width > max_operations - work or (
                    max_register_bits is not None and nq + start + width > max_register_bits
                ):
                    raise conversion_error(
                        "REGISTER_LIMIT", "Unsigned storage exceeds the import budget.", location
                    )
                literal = literal_value(initial, location)
                if (
                    literal is None
                    and (is_signed or initial in signed)
                    and (initial not in signed or not is_signed or cregs[initial][1] != width)
                ):
                    raise conversion_error(
                        "CLASSICAL_STORE_WIDTH",
                        "Signed storage copies require matching signed widths.",
                        location,
                    )
                digits = (
                    {}
                    if literal is not None
                    else {
                        i: b
                        for b, i in unsigned_word(initial, cregs, max_operations - work, location)
                    }
                )
                if digits and max(digits) >= width:
                    raise conversion_error(
                        "CLASSICAL_STORE_WIDTH", "Initializer exceeds its width.", location
                    )
                if literal is not None:
                    floor = -(1 << (width - 1)) if is_signed else 0
                    if not floor <= literal < (1 << width) + floor:
                        raise conversion_error(
                            "CLASSICAL_STORE_WIDTH", "Initializer exceeds its width.", location
                        )
                nc = start + width
                cregs[name] = (start, width)
                if is_signed:
                    signed.add(name)
                elif typed[1] != "bool":
                    unsigned.add(name)
                for i in range(width):
                    if i in digits:
                        extend((copy_bit(digits[i], start + i),), location)
                    else:
                        append(
                            Operation(
                                "classical_set",
                                (),
                                (expression(((literal or 0) >> i) & 1),),
                                (start + i,),
                            ),
                            location,
                        )
                continue
        declaration = declaration_re.fullmatch(statement)
        if declaration:
            if stack:
                raise conversion_error(
                    "BLOCK_DECLARATION", "Register declarations must be top-level.", location
                )
            if version == 2:
                kind_reg, name, width = declaration.groups()
            else:
                kind_reg, width, name = declaration.groups()
                width = width or "1"
            width = decimal_integer(width, location)
            if name in (_QASM_KEYWORDS | symbols | qregs.keys() | cregs.keys()) or width < 1:
                raise conversion_error(
                    "REGISTER_DECLARATION", "Invalid or duplicate register.", location
                )
            total = (
                nq + nc + width if kind_reg in {"qreg", "qubit"} else nq + max(nc, next_bit + width)
            )
            if max_register_bits is not None and total > max_register_bits:
                raise conversion_error(
                    "REGISTER_LIMIT", "Register size exceeds the configured limit.", location
                )
            if kind_reg in {"qreg", "qubit"}:
                qregs[name] = (nq, width)
                nq += width
            else:
                if version == 3 and next_bit + width > user_bits:
                    raise conversion_error(
                        "REGISTER_DECLARATION", "Inconsistent classical register layout.", location
                    )
                cregs[name] = (next_bit, width)
                next_bit += width
                nc = max(nc, next_bit)
            continue
        if version == 3 and statement.startswith("input"):
            symbol = _INPUT_RE.fullmatch(statement)
            if symbol:
                if stack:
                    raise conversion_error(
                        "BLOCK_DECLARATION", "Input declarations must be top-level.", location
                    )
                name = symbol.group(1)
                if qasm_reserved is None:
                    from ..conversion import _QASM_RESERVED as qasm_reserved

                if (
                    name in symbols
                    or name in qregs
                    or name in cregs
                    or name in (qasm_reserved - {"q", "c"})
                ):
                    raise conversion_error(
                        "PARAMETER_DECLARATION", "Duplicate/reserved parameter.", location
                    )
                parameter_name(name)
                symbols.add(name)
                angle_cache.clear()
                op_cache.clear()
                continue
        has_eq = "=" in statement
        measurement2 = _MEAS2_RE.fullmatch(statement) if "->" in statement else None
        measurement3 = (
            _MEAS3_RE.fullmatch(statement)
            if (has_eq and version == 3 and "measure" in statement)
            else None
        )
        if measurement2 or measurement3:
            qref, cref = measurement2.groups() if measurement2 else reversed(measurement3.groups())

            def measure(groups, location=location):
                qs, cs = groups
                if len(qs) != len(cs):
                    raise conversion_error(
                        "MEASUREMENT_WIDTH", "Measurement register widths differ.", location
                    )
                if len(cs) != len(set(cs)):
                    raise conversion_error(
                        "MEASUREMENT_TARGET", "Measurement targets must be distinct.", location
                    )
                return (
                    Operation("measure", (q,), clbits=(c,)) for q, c in zip(qs, cs, strict=True)
                )

            emit(
                (
                    reference(qref, qregs, location, dynamic=True),
                    reference(cref, cregs, location, dynamic=True),
                ),
                measure,
                location,
            )
            continue
        if has_eq and version == 3:
            update = _UPDATE1_RE.fullmatch(statement) or _UPDATE2_RE.fullmatch(statement)
            if update and (update[1] in unsigned or update[1] in signed):
                start, width = cregs[update[1]]
                extend(
                    counter(
                        start,
                        width,
                        decimal_integer(update[3], location),
                        update[2] == "-",
                        nq or 1,
                        nc,
                        max_operations - work,
                        max_depth - len(stack),
                        location,
                    ),
                    location,
                )
                continue
            assignment = _ASSIGN_RE.fullmatch(statement)
            value = literal_value(assignment[2], location) if assignment else None
            if value is not None:
                boolean = assignment[2] in {"true", "false"} or assignment[2].startswith("bool(")
                is_signed = assignment[1].strip() in signed

                def assign(
                    groups, value=value, boolean=boolean, is_signed=is_signed, location=location
                ):
                    bits = groups[0]
                    if len(bits) != len(set(bits)):
                        raise conversion_error(
                            "CLASSICAL_STORE_TARGET",
                            "Assignment targets must be distinct.",
                            location,
                        )
                    if boolean and len(bits) != 1:
                        raise conversion_error(
                            "CLASSICAL_STORE_WIDTH",
                            "Boolean assignment requires one bit.",
                            location,
                        )
                    floor = -(1 << (len(bits) - 1)) if is_signed else 0
                    if not floor <= value < (1 << len(bits)) + floor:
                        raise conversion_error(
                            "CLASSICAL_STORE_WIDTH", "Assigned value exceeds its width.", location
                        )
                    return (
                        Operation("classical_set", (), (expression((value >> i) & 1),), (bit,))
                        for i, bit in enumerate(bits)
                    )

                emit((reference(assignment[1], cregs, location, dynamic=True),), assign, location)
                continue
            copy = _COPY_RE.fullmatch(statement)
            if copy:
                if (copy[1] in signed) != (copy[2] in signed):
                    raise conversion_error(
                        "CLASSICAL_STORE_WIDTH",
                        "Signed storage copies require matching signed widths.",
                        location,
                    )
                emit(
                    tuple(reference(v, cregs, location, dynamic=True) for v in copy.groups()),
                    lambda groups, location=location: copy_word(*groups, location),
                    location,
                )
                continue
            if assignment and _UINT_CAST_START_RE.match(assignment[2]):
                if signed and signed.intersection(_IDENT_RE.findall(assignment[2])):
                    raise conversion_error(
                        "UNSUPPORTED_STATEMENT",
                        "This unsigned cast requires the SDK frontend.",
                        location,
                    )
                digits = dict(
                    (i, bit)
                    for bit, i in unsigned_word(
                        assignment[2], cregs, max_operations - work, location
                    )
                )
                destinations = reference(assignment[1], cregs, location)
                if digits and max(digits) >= len(destinations):
                    raise conversion_error(
                        "CLASSICAL_STORE_WIDTH", "Cast exceeds assignment width.", location
                    )
                extend(
                    copy_word(
                        tuple(destinations[i] for i in digits), tuple(digits.values()), location
                    ),
                    location,
                )
                for i, bit in enumerate(destinations):
                    if i not in digits:
                        extend((Operation("classical_set", (), (_EXPR_ZERO,), (bit,)),), location)
                continue
        if version == 3 and statement.startswith("gphase"):
            global_phase = _GPHASE_RE.fullmatch(statement)
            if global_phase:
                work += 1
                if work > max_operations:
                    raise conversion_error(
                        "OPERATION_LIMIT", "Phase statements exceed limit.", location
                    )
                phase.append(parse_angle(global_phase.group(1), location))
                continue
        prefix = _PREFIX_RE.match(statement)
        if not prefix:
            raise conversion_error("SYNTAX", "Expected a supported gate statement.", location)
        name = prefix.group(1)
        rest = statement[prefix.end() :].strip()
        if version == 2 and name == "if":
            raise conversion_error(
                "UNSUPPORTED_STATEMENT",
                "OpenQASM 2 conditionals require the SDK frontend.",
                location,
            )
        if version == 3 and name == "barrier" and not rest:
            if not nq:
                raise conversion_error("NO_QUBITS", "Declare qubits before a barrier.", location)
            if nq > max_operations - work:
                raise conversion_error(
                    "OPERATION_LIMIT", "Barrier operands exceed max_operations.", location
                )
            append(Operation("barrier", tuple(range(nq))), location)
            continue
        parameters = ()
        if rest.startswith("("):
            depth, end = 0, None
            for i, char in enumerate(rest):
                depth += (char == "(") - (char == ")")
                if depth == 0:
                    end = i
                    break
            if end is None:
                raise conversion_error("SYNTAX", "Unclosed gate parameters.", location)
            parameters = tuple(parse_angle(p, location) for p in rest[1:end].split(","))
            rest = rest[end + 1 :].strip()
        if version == 2 and name in _QASM2_FORBIDDEN_U:
            raise conversion_error(
                "QASM2_U_PHASE_CONVENTION",
                "OpenQASM 2 U conventions differ by a global phase across dialects.",
                location,
                "Import the native Qiskit circuit, or lower U to explicit phase/rotation gates.",
            )
        name = gate_aliases_get(name, name)
        if name not in _ALLOWED_GATES:
            raise conversion_error(
                "UNSUPPORTED_STATEMENT",
                f"Unsupported gate or language feature {name!r}.",
                location,
                "Use standard gates/reset; definitions and control flow need the SDK frontend.",
            )
        groups = [reference(token, qregs, location, dynamic=True) for token in split_operands(rest)]

        def gates(groups, name=name, parameters=parameters, location=location):
            if name == "barrier":
                yield Operation(name, tuple(b for group in groups for b in group), parameters)
                return
            width = max(map(len, groups))
            if any(len(group) not in {1, width} for group in groups):
                raise conversion_error("BROADCAST_WIDTH", "Gate register widths differ.", location)
            for row in range(width):
                yield Operation(
                    name,
                    tuple(group[0 if len(group) == 1 else row] for group in groups),
                    parameters,
                )

        try:
            emit(groups, gates, location)
        except ValidationError as exc:
            raise conversion_error("INVALID_OPERATION", str(exc), location) from exc
    if stack:
        raise conversion_error("SYNTAX", "Unclosed conditional block.")
    if nq == 0:
        raise conversion_error("NO_QUBITS", "Declare at least one qubit.")

    resized = {}

    def widths(body):
        key = id(body)
        if key not in resized:
            body_ops = []
            for op in body.operations:
                if op.blocks:
                    children = []
                    for block in op.blocks:
                        children.append((yield (block,)))
                    blocks = tuple(children)
                    body_ops.append(
                        op
                        if all(a is b for a, b in zip(op.blocks, blocks, strict=True))
                        else replace(op, blocks=blocks)
                    )
                else:
                    body_ops.append(op)
            resized[key] = (
                body
                if body.num_qubits == nq
                and body.num_clbits == nc
                and all(a is b for a, b in zip(body.operations, body_ops, strict=True))
                else replace(body, num_qubits=nq, num_clbits=nc, operations=tuple(body_ops))
            )
        return resized[key]

    circuit = Circuit(
        nq,
        tuple(
            replace(op, blocks=tuple(run_frames(widths, b) for b in op.blocks)) if op.blocks else op
            for op in operations
        ),
        nc,
        _phase_sum(phase),
    )
    from ...ir.compiler import _check_circuit_limits

    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    if symbols:
        unused = symbols - set(circuit.parameters)
        if unused:
            raise conversion_error(
                "UNUSED_INPUT_DECLARATION",
                f"IR cannot retain unused input declarations: {sorted(unused)}.",
                "parameters",
                "Remove unused inputs before conversion.",
            )
    return circuit


def _format_angle(angle, cache=None, maximum=None):
    if cache is None:
        cache = {}
    if maximum is None:
        from ...compute.kernel import resolve_memory_budget_bytes

        maximum = resolve_memory_budget_bytes()
    key = id(angle)
    cached = cache.get(key)
    if cached is not None:
        if len(cached.encode("utf-8")) > maximum:
            raise conversion_error("EXPRESSION_LIMIT", "Angle exceeds the output byte budget.")
        return cached
    pending, pieces, size = [angle], [], 0
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            size += len(value.encode("utf-8"))
            if size > maximum:
                raise conversion_error("EXPRESSION_LIMIT", "Angle exceeds the output byte budget.")
            pieces.append(value)
        elif value.op is None:
            parts = [repr(value.constant)] if value.constant or not value.terms else []
            for name, coefficient in value.terms:
                _check_angle_name(name)
                parts.append(f"({coefficient!r}*{name})")
            # Preserve the portable spelling and precedence of affine expressions.
            if len(parts) > 1 or parts[0].startswith("-"):
                pending.append(")")
                for i, part in reversed(list(enumerate(parts))):
                    pending.append(part)
                    if i:
                        pending.append(" + ")
                pending.append("(")
            else:
                pending.append(parts[0])
        elif value.op in _FORMAT_BINOPS:
            pending.extend(
                (")", value.args[1], f" {_FORMAT_BINOPS[value.op]} ", value.args[0], "(")
            )
        else:
            pending.extend((")", value.args[0], f"{value.op}("))
    result = "".join(pieces)
    cache[key] = result
    return result


def _emit_qasm(
    circuit, version, *, max_output_statements, max_output_bytes, collect=True, repetitions=1
):
    """Use one bounded emitter for planning and artifact construction."""
    lines, cache, count, size = [], {}, 0, 0
    lines_append = lines.append
    is_v2 = version == 2
    nq = circuit.num_qubits
    nc = circuit.num_clbits
    q_strs = tuple(f"q[{i}]" for i in range(nq)) if nq <= 4096 else None
    c_strs = tuple(f"c[{i}]" for i in range(nc)) if nc <= 4096 else None
    zero_param = (_EXPR_ZERO,)

    def write(line):
        nonlocal count, size
        count += 1
        size += (len(line) if line.isascii() else len(line.encode("utf-8"))) + 1
        if count > max_output_statements or size > max_output_bytes:
            raise conversion_error(
                "QASM_EXPORT_LIMIT",
                "OpenQASM exceeds its output statement or byte budget.",
            )
        if collect:
            lines_append(line)

    write(f"OPENQASM {version}.0;")
    write('include "qelib1.inc";' if is_v2 else 'include "stdgates.inc";')
    if not is_v2:
        for name in circuit.parameters:
            _check_angle_name(name)
            write(f"input float[64] {name};")
    write(f"qreg q[{nq}];" if is_v2 else f"qubit[{nq}] q;")
    if nc:
        write(f"creg c[{nc}];" if is_v2 else f"bit[{nc}] c;")

    def emit_body(body, indent=""):
        nonlocal count, size
        if not is_v2 and (body.global_phase.parameters or body.global_phase.constant):
            write(
                indent
                + f"gphase({_format_angle(body.global_phase, cache, max_output_bytes - size)});"
            )
        for op in body.operations:
            name = op.name
            if name in {"while_loop", "if_else"}:
                if is_v2:
                    raise conversion_error(
                        "CONTROL_FLOW_UNSUPPORTED", "Conditional control requires OpenQASM 3."
                    )
                bits, value = (
                    ((), 0) if op.condition is None else (op.condition.bits, op.condition.value)
                )
                if not bits:
                    guard = "true"
                elif len(bits) == 1:
                    guard = f"c[{bits[0]}] == {'true' if value else 'false'}"
                else:
                    # Prefer a single ordered equality, including wide words.
                    # Hexadecimal literals bypass Python's decimal digit limit.
                    # Split only when the source parser's literal budget requires
                    # it, retaining one atomic branch/loop guard.
                    literal_bits = 4 * (_MAX_INTEGER_LITERAL_CHARS - 2)
                    group_width = len(bits) if value.bit_length() <= literal_bits else literal_bits
                    parts = []
                    guard_size = 0
                    for start in range(0, len(bits), group_width):
                        group = bits[start : start + group_width]
                        expected = (
                            value
                            if group_width == len(bits)
                            else ((value >> start) & ((1 << len(group)) - 1))
                        )
                        if len(group) == 1:
                            part = f"c[{group[0]}] == {'true' if expected else 'false'}"
                        else:
                            if len(group) == nc and all(bit == i for i, bit in enumerate(group)):
                                selector = "c"
                            else:
                                if size + guard_size + len(group) > max_output_bytes:
                                    raise conversion_error(
                                        "QASM_EXPORT_LIMIT",
                                        "OpenQASM exceeds its output byte budget.",
                                    )
                                selector = "c[{" + ", ".join(str(bit) for bit in group) + "}]"
                            literal = (
                                str(expected) if expected.bit_length() <= 64 else hex(expected)
                            )
                            part = f"{selector} == {literal}"
                        guard_size += len(part) + (4 if parts else 0)
                        if size + guard_size > max_output_bytes:
                            raise conversion_error(
                                "QASM_EXPORT_LIMIT", "OpenQASM exceeds its output byte budget."
                            )
                        parts.append(part)
                    guard = " && ".join(parts)
                keyword_str = "while" if name == "while_loop" else "if"
                write(f"{indent}{keyword_str} ({guard}) {{")
                yield (op.blocks[0], indent + "  ")
                if name == "if_else":
                    write(f"{indent}}} else {{")
                    yield (op.blocks[1], indent + "  ")
                write(f"{indent}}}")
                continue
            if name == "measure":
                q, c = op.qubits[0], op.clbits[0]
                qs = q_strs[q] if q_strs is not None else f"q[{q}]"
                cs = c_strs[c] if c_strs is not None else f"c[{c}]"
                line = (
                    f"{indent}measure {qs} -> {cs};" if is_v2 else f"{indent}{cs} = measure {qs};"
                )
            elif name == "classical_set":
                if is_v2:
                    raise conversion_error("CLASSICAL_STORE_UNSUPPORTED", "Stores require QASM 3.")
                c = op.clbits[0]
                cs = c_strs[c] if c_strs is not None else f"c[{c}]"
                line = f"{indent}{cs} = {int(op.params[0].constant)};"
            elif name == "break_loop" or name == "continue_loop":
                line = f"{indent}{'break' if name == 'break_loop' else 'continue'};"
            else:
                params = op.params
                if name == "p" and is_v2:
                    name = "u1"
                elif name == "id":
                    name, params = "rx", zero_param
                qubits = op.qubits
                n_q = len(qubits)
                if not params:
                    if n_q == 1:
                        q0 = q_strs[qubits[0]] if q_strs is not None else f"q[{qubits[0]}]"
                        line = f"{indent}{name} {q0};"
                    elif n_q == 2:
                        if q_strs is not None:
                            line = f"{indent}{name} {q_strs[qubits[0]]}, {q_strs[qubits[1]]};"
                        else:
                            line = f"{indent}{name} q[{qubits[0]}], q[{qubits[1]}];"
                    else:
                        qargs = (
                            ", ".join(q_strs[q] for q in qubits)
                            if q_strs is not None
                            else ", ".join(f"q[{q}]" for q in qubits)
                        )
                        line = f"{indent}{name} {qargs};"
                elif len(params) == 1:
                    p0 = params[0]
                    if p0.op is None and not p0.terms:
                        a0 = repr(p0.constant)
                        if a0.startswith("-"):
                            a0 = "(" + a0 + ")"
                    else:
                        a0 = _format_angle(p0, cache, max_output_bytes - size)
                    if n_q == 1:
                        q0 = q_strs[qubits[0]] if q_strs is not None else f"q[{qubits[0]}]"
                        line = f"{indent}{name}({a0}) {q0};"
                    elif n_q == 2:
                        if q_strs is not None:
                            line = f"{indent}{name}({a0}) {q_strs[qubits[0]]}, {q_strs[qubits[1]]};"
                        else:
                            line = f"{indent}{name}({a0}) q[{qubits[0]}], q[{qubits[1]}];"
                    else:
                        qargs = (
                            ", ".join(q_strs[q] for q in qubits)
                            if q_strs is not None
                            else ", ".join(f"q[{q}]" for q in qubits)
                        )
                        line = f"{indent}{name}({a0}) {qargs};"
                else:
                    args = (
                        "("
                        + ", ".join(
                            _format_angle(p, cache, max_output_bytes - size) for p in params
                        )
                        + ")"
                    )
                    if n_q == 1:
                        q0 = q_strs[qubits[0]] if q_strs is not None else f"q[{qubits[0]}]"
                        line = f"{indent}{name}{args} {q0};"
                    elif n_q == 2:
                        if q_strs is not None:
                            line = f"{indent}{name}{args} {q_strs[qubits[0]]}, {q_strs[qubits[1]]};"
                        else:
                            line = f"{indent}{name}{args} q[{qubits[0]}], q[{qubits[1]}];"
                    else:
                        qargs = (
                            ", ".join(q_strs[q] for q in qubits)
                            if q_strs is not None
                            else ", ".join(f"q[{q}]" for q in qubits)
                        )
                        line = f"{indent}{name}{args} {qargs};"
            count += 1
            size += (len(line) if line.isascii() else len(line.encode("utf-8"))) + 1
            if count > max_output_statements or size > max_output_bytes:
                raise conversion_error(
                    "QASM_EXPORT_LIMIT",
                    "OpenQASM exceeds its output statement or byte budget.",
                )
            if collect:
                lines_append(line)

    if repetitions != 1 and (circuit.operations or circuit.global_phase.constant):
        write(f"for int[64] openqml_iteration in [0:{repetitions - 1}] {{")
        run_frames(emit_body, circuit, "  ")
        write("}")
    else:
        run_frames(emit_body, circuit)
    return "\n".join(lines) + "\n" if collect else None


def _synthesize_matrices(circuit, *, max_operations, max_depth):
    if not any(op.name == "unitary" for _, op in circuit.walk_operations()):
        return circuit
    from dataclasses import replace as _dc_replace

    from ...ir import Circuit as _Circuit
    from ...ir import Operation as _Operation
    from ..gate_synthesis import qsd_decompose

    count = 0
    two_pi = 2.0 * math.pi

    def _rewrite(body, depth):
        nonlocal count
        if max_depth is not None and depth > max_depth:
            raise conversion_error(
                "CONTROL_FLOW_DEPTH",
                f"Control-flow nesting exceeds max_depth={max_depth}.",
            )
        new_ops = []
        added_phase = 0.0
        for op in body.operations:
            if op.name == "unitary" and op.matrix is not None:
                sub = qsd_decompose(op.matrix, op.qubits)
                sub_ops = list(sub.operations)
                raw_phase = float(sub.global_phase.evaluate({}))
                phase = ((raw_phase + math.pi) % two_pi) - math.pi
                if abs(phase) > 1e-12:
                    if depth == 0:
                        added_phase += phase
                    else:
                        q0 = op.qubits[0]
                        sub_ops.append(_Operation("rz", (q0,), (-2.0 * phase,)))
                        sub_ops.append(_Operation("p", (q0,), (2.0 * phase,)))
                count += len(sub_ops)
                if count > max_operations:
                    raise conversion_error(
                        "DECOMPOSITION_LIMIT",
                        "Synthesized circuit exceeds max_operations.",
                    )
                new_ops.extend(sub_ops)
            else:
                count += 1
                if count > max_operations:
                    raise conversion_error(
                        "DECOMPOSITION_LIMIT",
                        "Synthesized circuit exceeds max_operations.",
                    )
                if op.blocks:
                    new_blocks = []
                    for blk in op.blocks:
                        new_blocks.append((yield (blk, depth + 1)))
                    op = _dc_replace(op, blocks=tuple(new_blocks))
                new_ops.append(op)
        out_phase = (
            body.global_phase + added_phase if abs(added_phase) > 1e-12 else body.global_phase
        )
        return _Circuit(
            body.num_qubits,
            tuple(new_ops),
            num_clbits=body.num_clbits,
            global_phase=out_phase,
        )

    return run_frames(_rewrite, circuit, 0)


def _needs_qasm_decomposition(circuit, qasm_basis):
    stack = [circuit]
    while stack:
        body = stack.pop()
        for op in body.operations:
            name = op.name
            if name not in qasm_basis and name in UNITARY_GATES:
                return True
            if op.blocks:
                stack.extend(op.blocks)
    return False


def to_openqasm(
    circuit: Circuit,
    *,
    version=3,
    bindings=None,
    repetitions=1,
    max_operations=None,
    max_depth=None,
    max_output_statements=None,
    max_output_bytes=None,
) -> str:
    if type(version) is not int or version not in {2, 3}:
        raise conversion_error("QASM_VERSION", "Only versions 2 and 3 are supported.")
    from ...ir.compiler import QASM_BASIS, _check_circuit_limits, _qasm_basis, decompose

    max_operations = resolve_operation_limit(max_operations)
    max_output_statements = resolve_operation_limit(max_output_statements)
    max_output_bytes = (
        resolve_serialization_limit()
        if max_output_bytes is None
        else integer(max_output_bytes, "max_output_bytes", 1)
    )
    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    circuit = bound_for_export(circuit, bindings)
    repetitions = integer(repetitions, "repetitions", 1)
    if repetitions != 1 and (
        version != 3 or circuit.parameters or circuit.has_effects or repetitions > 1 << 63
    ):
        raise conversion_error(
            "QASM_REPEAT_UNSUPPORTED",
            "Counted repeats require bound, unitary OpenQASM 3 and a signed 64-bit range.",
        )
    if version == 2:
        from ...ir._control import flatten_static_control

        circuit = flatten_static_control(circuit)
    from ..conversion import diagnose

    limits = {
        "max_operations": max_operations,
        "max_depth": max_depth,
        "max_output_statements": max_output_statements,
        "max_output_bytes": max_output_bytes,
    }
    diagnostics = diagnose(circuit, f"openqasm{version}", **limits)
    if diagnostics:
        raise ConversionError(diagnostics)
    if _needs_qasm_decomposition(circuit, QASM_BASIS):
        circuit = decompose(
            circuit, basis=_qasm_basis(circuit), max_operations=max_operations, max_depth=max_depth
        )
        circuit = _synthesize_matrices(circuit, max_operations=max_operations, max_depth=max_depth)
        circuit = decompose(
            circuit, basis=QASM_BASIS, max_operations=max_operations, max_depth=max_depth
        )
        diagnostics = diagnose(circuit, f"openqasm{version}", **limits)
        if diagnostics:
            raise ConversionError(diagnostics)
    return _emit_qasm(
        circuit,
        version,
        max_output_statements=max_output_statements,
        max_output_bytes=max_output_bytes,
        repetitions=repetitions,
    )
