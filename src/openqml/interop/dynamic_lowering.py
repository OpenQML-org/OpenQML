"""Cross-Framework Dynamic Control Flow & Deferred Measurement Lowering.

Pure NumPy + OpenQML native IR implementation supporting:
- Programmatic ``DynamicProgramIR`` construction and OpenQASM 3.0/3.1 dynamic control-flow parsing
  (``measure q[i] -> c[j];``, ``reset q[i];``, ``if (c[j] == 1) { ... } else { ... }``,
  ``for int i in [0:n] { ... }``).
- Canonical OpenQASM 3.0 export (``lower_to_openqasm3``).
- Bounded loop unrolling (``unroll_loops``).
- Deferred Measurement Principle lowering (``lower_by_deferred_measurement``) to pure static
  ``openqml.ir.Circuit`` with controlled gates and clean ancilla allocation for mid-circuit
  resets and reused/overwritten classical registers.
- Exact pure-NumPy statevector + projective collapse dynamic sampler (``simulate_dynamic``).
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir._serialization import register_bit_budget
from ..ir.core import CHANNEL_GATES, GATES, LOOP_OPERATIONS, Circuit, Operation
from .qasm31 import _emit_ctrl_1q_unitary, _emit_multi_ctrl_1q_unitary, _op_unitary

_UNSUPPORTED_DYNAMIC_OPS = (
    frozenset(CHANNEL_GATES)
    | frozenset(LOOP_OPERATIONS)
    | {
        "if_else",
        "classical_set",
        "index_error",
    }
)

_MAX_UNROLL_OPS = 100_000
_MAX_SOURCE_BYTES = 2_000_000
_MAX_CONTROL_DEPTH = 64
_MAX_EXPR_LENGTH = 16_384
_MAX_EXPR_DEPTH = 64

_ALLOWED_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "tau": math.tau,
    "e": math.e,
}

_MATH_FUNCS: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}

_GATE_ALIASES: dict[str, str] = {
    "cnot": "cx",
    "phase": "p",
    "u1": "p",
    "u3": "u",
    "i": "id",
    "cu1": "cp",
    "toffoli": "ccx",
    "fredkin": "cswap",
}

_1Q_FIXED_MATRICES: dict[str, np.ndarray] = {
    "id": np.eye(2, dtype=np.complex128),
    "x": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    "h": np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0),
    "s": np.diag([1.0, 1.0j]).astype(np.complex128),
    "sdg": np.diag([1.0, -1.0j]).astype(np.complex128),
    "t": np.diag([1.0, np.exp(1.0j * math.pi / 4.0)]).astype(np.complex128),
    "tdg": np.diag([1.0, np.exp(-1.0j * math.pi / 4.0)]).astype(np.complex128),
    "sx": np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128) / 2.0,
    "sxdg": np.array([[1.0 - 1.0j, 1.0 + 1.0j], [1.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128)
    / 2.0,
}


def _validate_int(value: Any, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{label} must be an integer; got {value!r}.")
    iv = int(value)
    if minimum is not None and iv < minimum:
        raise ValidationError(f"{label} must be >= {minimum}; got {iv}.")
    return iv


class _BoundedRegIndex(str):
    """String index expression carrying per-register (offset, size, reg_name) bounds."""

    local_expr: str
    offset: int
    size: int
    reg_name: str

    def __new__(cls, local_expr: str, offset: int, size: int, reg_name: str) -> _BoundedRegIndex:
        display = f"({offset}) + ({local_expr})" if offset != 0 else local_expr
        obj = super().__new__(cls, display)
        obj.local_expr = local_expr
        obj.offset = offset
        obj.size = size
        obj.reg_name = reg_name
        return obj


def _validate_index(value: Any, label: str) -> int | str:
    if isinstance(value, _BoundedRegIndex):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValidationError(f"{label} expression cannot be empty.")
        return stripped
    return _validate_int(value, label, minimum=0)


def _validate_param(value: Any, label: str) -> float | str:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValidationError(f"{label} expression cannot be empty.")
        return stripped
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationError(f"{label} must be a finite number or expression; got {value!r}.")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValidationError(f"{label} must be finite; got {value!r}.")
    return fv


def _eval_ast_node(node: ast.AST, env: Mapping[str, int | float], depth: int = 0) -> float:
    if depth > _MAX_EXPR_DEPTH:
        raise ValidationError(f"Expression exceeds maximum nesting depth ({_MAX_EXPR_DEPTH}).")
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValidationError(f"Unsupported constant {node.value!r} in expression.")
        fv = float(node.value)
        if not math.isfinite(fv):
            raise ValidationError(f"Non-finite constant {node.value!r} in expression.")
        return fv
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _MATH_CONSTS:
            return _MATH_CONSTS[node.id]
        raise ValidationError(f"Unknown identifier {node.id!r} in expression.")
    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARYOPS.get(type(node.op))
        if op_fn is None:
            raise ValidationError(f"Unsupported unary operator {type(node.op).__name__}.")
        val = float(op_fn(_eval_ast_node(node.operand, env, depth + 1)))
        if not math.isfinite(val):
            raise ValidationError(f"Expression evaluated to non-finite value {val!r}.")
        return val
    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BINOPS.get(type(node.op))
        if op_fn is None:
            raise ValidationError(f"Unsupported binary operator {type(node.op).__name__}.")
        left = _eval_ast_node(node.left, env, depth + 1)
        right = _eval_ast_node(node.right, env, depth + 1)
        try:
            res = op_fn(left, right)
            if isinstance(res, complex):
                raise ValidationError("Complex value is not supported in real numeric expression.")
            val = float(res)
        except ZeroDivisionError as exc:
            raise ValidationError("Division by zero in expression.") from exc
        except (OverflowError, ValueError, TypeError) as exc:
            raise ValidationError(f"Invalid numeric operation in expression: {exc}") from exc
        if not math.isfinite(val):
            raise ValidationError(f"Expression evaluated to non-finite value {val!r}.")
        return val
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _MATH_FUNCS or node.keywords:
            raise ValidationError("Unsupported function call in expression.")
        if len(node.args) != 1:
            raise ValidationError("Math functions in expressions take exactly 1 argument.")
        arg = _eval_ast_node(node.args[0], env, depth + 1)
        try:
            val = float(_MATH_FUNCS[node.func.id](arg))
        except (OverflowError, ValueError, TypeError) as exc:
            raise ValidationError(
                f"Math function {node.func.id!r} failed on {arg!r}: {exc}"
            ) from exc
        if not math.isfinite(val):
            raise ValidationError(
                f"Math function {node.func.id!r} produced non-finite value {val!r}."
            )
        return val
    raise ValidationError("Unsupported expression syntax.")


def _eval_numeric_expr(expr: int | float | str, env: Mapping[str, int | float]) -> float:
    if isinstance(expr, (int, float, np.integer, np.floating)) and not isinstance(expr, bool):
        fv = float(expr)
        if not math.isfinite(fv):
            raise ValidationError(f"Parameter must be finite; got {expr!r}.")
        return fv
    if not isinstance(expr, str):
        raise ValidationError(f"Expected numeric or string expression; got {expr!r}.")
    stripped = expr.strip()
    if len(stripped) > _MAX_EXPR_LENGTH:
        raise ValidationError(f"Expression exceeds {_MAX_EXPR_LENGTH} characters.")
    try:
        tree = ast.parse(stripped, mode="eval")
        val = _eval_ast_node(tree, env)
    except ValidationError:
        raise
    except (SyntaxError, RecursionError) as exc:
        raise ValidationError(f"Invalid expression {expr!r}.") from exc
    if not math.isfinite(val):
        raise ValidationError(f"Expression {expr!r} evaluated to non-finite value {val!r}.")
    return val


def _eval_int_expr(expr: int | str, env: Mapping[str, int | float], label: str) -> int:
    if isinstance(expr, _BoundedRegIndex):
        local_idx = _eval_int_expr(expr.local_expr, env, label)
        if local_idx >= expr.size:
            raise ValidationError(
                f"{label} index {local_idx} out of bounds for register "
                f"{expr.reg_name}[{expr.size}]."
            )
        return expr.offset + local_idx
    if not isinstance(expr, str):
        return _validate_int(expr, label, minimum=0)
    val = _eval_numeric_expr(expr, env)
    rounded = int(round(val))
    if abs(val - rounded) > 1e-9:
        raise ValidationError(
            f"{label} expression {expr!r} did not evaluate to an integer (got {val})."
        )
    if rounded < 0:
        raise ValidationError(f"{label} index must be >= 0; got {rounded}.")
    return rounded


@dataclass(frozen=True)
class DynamicOp:
    """Single quantum or dynamic operation (gate, ``measure``, or ``reset``)."""

    name: str
    qubits: tuple[int | str, ...]
    params: tuple[float | str, ...] = ()
    clbits: tuple[int | str, ...] = ()
    matrix: tuple[tuple[complex, ...], ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("DynamicOp.name must be a non-empty string.")
        norm_name = _GATE_ALIASES.get(self.name.strip().lower(), self.name.strip().lower())
        if norm_name not in GATES or norm_name in _UNSUPPORTED_DYNAMIC_OPS:
            raise ValidationError(f"Unsupported operation {self.name!r}.")
        object.__setattr__(self, "name", norm_name)

        if isinstance(self.qubits, (str, bytes)) or not isinstance(self.qubits, Iterable):
            raise ValidationError("DynamicOp.qubits must be an iterable of qubit indices.")
        qubits = tuple(_validate_index(q, "qubit") for q in self.qubits)
        if not qubits:
            raise ValidationError(f"DynamicOp {norm_name!r} requires at least one qubit.")
        object.__setattr__(self, "qubits", qubits)

        if isinstance(self.params, (str, bytes)) or not isinstance(self.params, Iterable):
            raise ValidationError("DynamicOp.params must be an iterable of parameters.")
        params = tuple(_validate_param(p, "param") for p in self.params)
        object.__setattr__(self, "params", params)

        if isinstance(self.clbits, (str, bytes)) or not isinstance(self.clbits, Iterable):
            raise ValidationError("DynamicOp.clbits must be an iterable of classical bit indices.")
        clbits = tuple(_validate_index(c, "clbit") for c in self.clbits)
        object.__setattr__(self, "clbits", clbits)

        arity, nparams = GATES[norm_name]
        if arity is not None and len(qubits) != arity:
            raise ValidationError(f"{norm_name!r} expects {arity} qubit(s); got {len(qubits)}.")
        if len(params) != nparams:
            raise ValidationError(
                f"{norm_name!r} expects {nparams} parameter(s); got {len(params)}."
            )
        if norm_name == "measure":
            if len(clbits) != 1:
                raise ValidationError("'measure' requires exactly 1 classical bit.")
        elif clbits:
            raise ValidationError(f"{norm_name!r} does not accept classical bits.")
        if self.matrix is not None:
            try:
                mat = np.asarray(self.matrix, dtype=np.complex128)
            except (TypeError, ValueError) as exc:
                raise ValidationError("DynamicOp.matrix must be a complex 2D matrix.") from exc
            dim = 1 << len(qubits)
            if mat.ndim != 2 or mat.shape != (dim, dim):
                raise ValidationError(
                    f"DynamicOp.matrix must have shape ({dim}, {dim}); got {mat.shape}."
                )
            if not np.all(np.isfinite(mat)):
                raise ValidationError("DynamicOp.matrix contains non-finite entries.")


@dataclass(frozen=True)
class ClassicalAssignOp:
    """Classical bit assignment ``c[target] = expr`` (boolean/constant subset: 0, 1, ~c[j], c[j] ^
    c[k], &, |).
    """

    target: int | str
    op: str  # "const", "copy", "not", "xor", "and", "or"
    value: int | None = None
    sources: tuple[int | str, ...] = ()

    def __post_init__(self) -> None:
        target = _validate_index(self.target, "clbit")
        object.__setattr__(self, "target", target)
        if self.op not in {"const", "copy", "not", "xor", "and", "or"}:
            raise ValidationError(f"Unsupported classical assignment op {self.op!r}.")
        if self.op == "const":
            if self.value not in (0, 1):
                raise ValidationError("Classical constant assignment value must be 0 or 1.")
            if self.sources:
                raise ValidationError("Classical constant assignment takes no source clbits.")
        elif self.op in {"copy", "not"}:
            if len(self.sources) != 1:
                raise ValidationError(
                    f"Classical '{self.op}' assignment requires exactly 1 source clbit."
                )
            object.__setattr__(self, "sources", (_validate_index(self.sources[0], "clbit"),))
        else:
            if len(self.sources) != 2:
                raise ValidationError(
                    f"Classical '{self.op}' assignment requires exactly 2 source clbits."
                )
            object.__setattr__(
                self,
                "sources",
                (
                    _validate_index(self.sources[0], "clbit"),
                    _validate_index(self.sources[1], "clbit"),
                ),
            )


@dataclass(frozen=True)
class IfElseBlock:
    """Classical conditional branch ``if (c[clbit] == value) { then_ops } else { else_ops }``."""

    clbit: int | str
    value: int = 1
    then_ops: tuple[DynamicStatement, ...] = ()
    else_ops: tuple[DynamicStatement, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "clbit", _validate_index(self.clbit, "clbit"))
        val = _validate_int(self.value, "value", minimum=0)
        if val not in (0, 1):
            raise ValidationError(f"IfElseBlock.value must be 0 or 1; got {val}.")
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "then_ops", _validate_statements(self.then_ops, "then_ops"))
        object.__setattr__(self, "else_ops", _validate_statements(self.else_ops, "else_ops"))


@dataclass(frozen=True)
class ForLoopBlock:
    """Bounded OpenQASM 3.0 ``for int var in [start:stop]`` (inclusive) loop block."""

    var: str
    start: int
    stop: int
    step: int = 1
    body: tuple[DynamicStatement, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.var, str) or not self.var.strip().isidentifier():
            raise ValidationError(f"ForLoopBlock.var must be a valid identifier; got {self.var!r}.")
        object.__setattr__(self, "var", self.var.strip())
        object.__setattr__(self, "start", _validate_int(self.start, "start"))
        object.__setattr__(self, "stop", _validate_int(self.stop, "stop"))
        step = _validate_int(self.step, "step")
        if step == 0:
            raise ValidationError("ForLoopBlock.step cannot be 0.")
        object.__setattr__(self, "step", step)
        object.__setattr__(self, "body", _validate_statements(self.body, "body"))

    def indices(self) -> range:
        """Return OpenQASM 3.0 inclusive integer range."""
        if self.step > 0:
            return range(self.start, self.stop + 1, self.step)
        return range(self.start, self.stop - 1, self.step)


DynamicStatement = DynamicOp | IfElseBlock | ForLoopBlock


def _validate_statements(stmts: Any, label: str) -> tuple[DynamicStatement, ...]:
    if isinstance(stmts, (str, bytes)) or not isinstance(stmts, Iterable):
        raise ValidationError(f"{label} must be an iterable of dynamic statements.")
    out = tuple(stmts)
    for item in out:
        if not isinstance(item, (DynamicOp, ClassicalAssignOp, IfElseBlock, ForLoopBlock)):
            raise ValidationError(
                f"{label} elements must be DynamicOp, IfElseBlock, or ForLoopBlock; "
                f"got {type(item).__name__}."
            )
    return out


@dataclass(frozen=True)
class DynamicProgramIR:
    """Intermediate representation for dynamic quantum-classical programs."""

    num_qubits: int
    num_clbits: int = 0
    operations: tuple[DynamicStatement, ...] = ()
    qreg_name: str = "q"
    creg_name: str = "c"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "num_qubits", _validate_int(self.num_qubits, "num_qubits", minimum=1)
        )
        object.__setattr__(
            self, "num_clbits", _validate_int(self.num_clbits, "num_clbits", minimum=0)
        )
        object.__setattr__(self, "operations", _validate_statements(self.operations, "operations"))
        if not isinstance(self.qreg_name, str) or not self.qreg_name.isidentifier():
            raise ValidationError(f"qreg_name must be a valid identifier; got {self.qreg_name!r}.")
        if not isinstance(self.creg_name, str) or not self.creg_name.isidentifier():
            raise ValidationError(f"creg_name must be a valid identifier; got {self.creg_name!r}.")

    def append(self, stmt: DynamicStatement) -> DynamicProgramIR:
        if not isinstance(stmt, (DynamicOp, ClassicalAssignOp, IfElseBlock, ForLoopBlock)):
            raise ValidationError(
                f"Expected DynamicOp/IfElseBlock/ForLoopBlock; got {type(stmt).__name__}."
            )
        return DynamicProgramIR(
            num_qubits=self.num_qubits,
            num_clbits=self.num_clbits,
            operations=self.operations + (stmt,),
            qreg_name=self.qreg_name,
            creg_name=self.creg_name,
        )

    def gate(
        self,
        name: str,
        *qubits: int | str,
        params: Sequence[float | str] = (),
    ) -> DynamicProgramIR:
        return self.append(DynamicOp(name=name, qubits=tuple(qubits), params=tuple(params)))

    def measure(self, qubit: int | str, clbit: int | str) -> DynamicProgramIR:
        return self.append(DynamicOp(name="measure", qubits=(qubit,), clbits=(clbit,)))

    def reset(self, qubit: int | str) -> DynamicProgramIR:
        return self.append(DynamicOp(name="reset", qubits=(qubit,)))

    def classical_assign(
        self,
        target: int | str,
        *,
        op: str = "const",
        value: int | None = None,
        sources: tuple[int | str, ...] = (),
    ) -> DynamicProgramIR:
        return self.append(ClassicalAssignOp(target=target, op=op, value=value, sources=sources))

    def if_else(
        self,
        clbit: int | str,
        then_ops: Sequence[DynamicStatement],
        else_ops: Sequence[DynamicStatement] = (),
        *,
        value: int = 1,
    ) -> DynamicProgramIR:
        return self.append(
            IfElseBlock(
                clbit=clbit, value=value, then_ops=tuple(then_ops), else_ops=tuple(else_ops)
            )
        )

    def for_loop(
        self,
        var: str,
        start: int,
        stop: int,
        body: Sequence[DynamicStatement],
        *,
        step: int = 1,
    ) -> DynamicProgramIR:
        return self.append(
            ForLoopBlock(var=var, start=start, stop=stop, step=step, body=tuple(body))
        )

    @classmethod
    def from_openqasm3(
        cls, source: str, *, max_register_bits: int | None = None
    ) -> DynamicProgramIR:
        """Parse an OpenQASM 3.0/3.1 source string into a DynamicProgramIR."""
        return DynamicControlFlowLowerer().parse_openqasm3(
            source, max_register_bits=max_register_bits
        )


@dataclass(frozen=True)
class DynamicLoweringReport:
    """Structured audit report produced by DynamicControlFlowLowerer."""

    mode: str
    original_qubits: int
    lowered_qubits: int
    ancilla_qubits_allocated: int
    mid_circuit_measurements: int
    resets_eliminated: int
    conditionals_lowered: int
    loops_unrolled: int
    shots: int | None = None
    seed: int | None = None
    counts: dict[str, int] | None = None
    probabilities: dict[str, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# OpenQASM 3.0 / 3.1 Tokenizer & Recursive-Descent Parser


def _strip_qasm_comments(source: str) -> str:
    if not isinstance(source, str):
        raise ValidationError(f"OpenQASM source must be a string; got {type(source).__name__}.")
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in {'"', "'"}:
            start = i
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                elif source[i] == ch:
                    i += 1
                    break
                else:
                    i += 1
            else:
                raise ValidationError("Unterminated string literal in OpenQASM source.")
            out.append(source[start:i])
        elif source.startswith("//", i):
            nl = source.find("\n", i)
            i = n if nl < 0 else nl
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            if end < 0:
                raise ValidationError("Unterminated block comment in OpenQASM source.")
            i = end + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    bracket = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        elif ch == "," and depth == 0 and bracket == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


class _Qasm3Parser:
    def __init__(
        self,
        source: str,
        *,
        max_source_bytes: int = _MAX_SOURCE_BYTES,
        max_register_bits: int | None = None,
        max_depth: int = _MAX_CONTROL_DEPTH,
    ) -> None:
        if not isinstance(source, str):
            raise ValidationError(f"OpenQASM source must be a string; got {type(source).__name__}.")
        if (
            len(source) > max_source_bytes
            or len(source.encode("utf-8", errors="replace")) > max_source_bytes
        ):
            raise ValidationError(f"OpenQASM 3 source exceeds max_source_bytes={max_source_bytes}.")
        self.max_register_bits = register_bit_budget(max_register_bits)
        self.max_depth = _validate_int(max_depth, "max_depth", minimum=1)
        self.clean = _strip_qasm_comments(source).strip()
        self.pos = 0
        self.length = len(self.clean)
        self.qregs: dict[str, tuple[int, int]] = {}
        self.cregs: dict[str, tuple[int, int]] = {}
        self.num_qubits = 0
        self.num_clbits = 0
        self.primary_qreg: str | None = None
        self.primary_creg: str | None = None

    def _skip_ws(self) -> None:
        while self.pos < self.length and self.clean[self.pos].isspace():
            self.pos += 1

    def _peek_char(self) -> str:
        self._skip_ws()
        return self.clean[self.pos] if self.pos < self.length else ""

    def _consume_until(self, stop_chars: str) -> str:
        start = self.pos
        depth_p = 0
        depth_b = 0
        while self.pos < self.length:
            ch = self.clean[self.pos]
            if ch == "(":
                depth_p += 1
            elif ch == ")":
                depth_p = max(0, depth_p - 1)
            elif ch == "[":
                depth_b += 1
            elif ch == "]":
                depth_b = max(0, depth_b - 1)
            elif depth_p == 0 and depth_b == 0 and ch in stop_chars:
                break
            self.pos += 1
        return self.clean[start : self.pos].strip()

    def _expect_char(self, ch: str) -> None:
        self._skip_ws()
        if self.pos >= self.length or self.clean[self.pos] != ch:
            ctx = self.clean[self.pos : self.pos + 24]
            raise ValidationError(f"Expected {ch!r} in OpenQASM 3 source near {ctx!r}.")
        self.pos += 1

    def _read_paren_expr(self) -> str:
        self._expect_char("(")
        start = self.pos
        depth = 1
        while self.pos < self.length and depth > 0:
            ch = self.clean[self.pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    expr = self.clean[start : self.pos].strip()
                    self.pos += 1
                    return expr
            self.pos += 1
        raise ValidationError("Unterminated '(' in OpenQASM 3 source.")

    def _resolve_reg_arg(
        self, arg: str, regs: Mapping[str, tuple[int, int]], kind: str
    ) -> int | str:
        arg = arg.strip()
        m = re.fullmatch(r"([A-Za-z_]\w*)\s*\[\s*(.+?)\s*\]", arg)
        if m:
            reg_name, idx_expr = m.group(1), m.group(2).strip()
            if reg_name not in regs:
                raise ValidationError(f"Undeclared {kind} register {reg_name!r}.")
            offset, size = regs[reg_name]
            try:
                idx = _eval_int_expr(idx_expr, {}, kind)
            except ValidationError:
                if len(idx_expr) > _MAX_EXPR_LENGTH:
                    raise ValidationError(
                        f"Index expression exceeds {_MAX_EXPR_LENGTH} characters."
                    ) from None
                try:
                    tree = ast.parse(idx_expr, mode="eval")
                except (SyntaxError, RecursionError) as exc:
                    raise ValidationError(f"Invalid {kind} index expression {idx_expr!r}.") from exc
                has_free_var = any(
                    isinstance(n, ast.Name) and n.id not in _MATH_CONSTS and n.id not in _MATH_FUNCS
                    for n in ast.walk(tree)
                )
                if not has_free_var:
                    raise
                return _BoundedRegIndex(idx_expr, offset, size, reg_name)
            if idx >= size:
                raise ValidationError(
                    f"{kind} index {idx} out of bounds for register {reg_name}[{size}]."
                )
            return offset + idx
        if re.fullmatch(r"[A-Za-z_]\w*", arg):
            if arg not in regs:
                raise ValidationError(f"Undeclared {kind} register {arg!r}.")
            offset, size = regs[arg]
            if size != 1:
                raise ValidationError(f"Bare register {arg!r} requires size 1; got {size}.")
            return offset
        raise ValidationError(f"Invalid {kind} reference {arg!r}.")

    def parse(self) -> DynamicProgramIR:
        stmts = self._parse_block(top_level=True, depth=0)
        if self.num_qubits < 1:
            raise ValidationError("OpenQASM 3 program must declare at least 1 qubit.")
        return DynamicProgramIR(
            num_qubits=self.num_qubits,
            num_clbits=self.num_clbits,
            operations=stmts,
            qreg_name=self.primary_qreg or "q",
            creg_name=self.primary_creg or "c",
        )

    def _parse_block(self, *, top_level: bool, depth: int = 0) -> tuple[DynamicStatement, ...]:
        if depth > self.max_depth:
            raise ValidationError(f"OpenQASM 3 control nesting exceeds max_depth={self.max_depth}.")
        ops: list[DynamicStatement] = []
        while True:
            self._skip_ws()
            if self.pos >= self.length:
                if not top_level:
                    raise ValidationError("Unexpected end of OpenQASM 3 source inside block.")
                break
            if not top_level and self.clean[self.pos] == "}":
                self.pos += 1
                break

            rest = self.clean[self.pos :]
            # Header / include
            if top_level and re.match(r"OPENQASM\b", rest):
                stmt = self._consume_until(";")
                self._expect_char(";")
                m = re.fullmatch(r"OPENQASM\s+(3(?:\.[01])?)", stmt)
                if not m:
                    raise ValidationError(f"Expected OpenQASM 3.0/3.1 header; got {stmt!r}.")
                continue
            if top_level and re.match(r"include\b", rest):
                self._consume_until(";")
                self._expect_char(";")
                continue
            if top_level and re.match(r"gate\b(?![A-Za-z0-9_])", rest):
                self._parse_gate_decl()
                continue

            # Register declarations
            if top_level and re.match(r"(?:qubit|qreg)\b", rest):
                stmt = self._consume_until(";")
                self._expect_char(";")
                self._parse_reg_decl(stmt, is_quantum=True)
                continue
            if top_level and re.match(r"(?:bit|creg)\b", rest):
                stmt = self._consume_until(";")
                self._expect_char(";")
                self._parse_reg_decl(stmt, is_quantum=False)
                continue

            # Control flow: if (...) { ... } else { ... }
            if re.match(r"if\b(?![A-Za-z0-9_])", rest):
                ops.append(self._parse_if_else(depth=depth))
                continue

            # Control flow: for int i in [start:stop] { ... }
            if re.match(r"for\b(?![A-Za-z0-9_])", rest):
                ops.append(self._parse_for_loop(depth=depth))
                continue
            if re.match(r"(?:while|switch)\b(?![A-Za-z0-9_])", rest):
                kw = rest.split(None, 1)[0].split("(", 1)[0]
                raise ValidationError(
                    f"Unsupported OpenQASM 3 control flow {kw!r} in dynamic lowering."
                )

            # Regular statement terminated by ';'
            stmt = self._consume_until(";")
            self._expect_char(";")
            if stmt:
                ops.extend(self._parse_simple_stmt(stmt))
        return tuple(ops)

    def _parse_gate_decl(self) -> None:
        header = self._consume_until("{")
        self._expect_char("{")
        m = re.match(r"gate\s+([A-Za-z_]\w*)\b", header)
        if not m:
            raise ValidationError(f"Invalid gate declaration header {header!r}.")
        gname = _GATE_ALIASES.get(m.group(1).lower(), m.group(1).lower())
        if gname not in GATES:
            raise ValidationError(
                f"Unsupported custom gate declaration {m.group(1)!r} in dynamic lowering."
            )
        brace_depth = 1
        while self.pos < self.length and brace_depth > 0:
            ch = self.clean[self.pos]
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            self.pos += 1
        if brace_depth != 0:
            raise ValidationError(f"Unterminated gate declaration {header!r}.")

    def _parse_reg_decl(self, stmt: str, *, is_quantum: bool) -> None:
        m3 = re.fullmatch(r"(?:qubit|bit)\s*(?:\[\s*(.+?)\s*\])?\s+([A-Za-z_]\w*)", stmt)
        m2 = re.fullmatch(r"(?:qreg|creg)\s+([A-Za-z_]\w*)\s*\[\s*(.+?)\s*\]", stmt)
        if m3:
            size = _eval_int_expr(m3.group(1), {}, "register size") if m3.group(1) else 1
            name = m3.group(2)
        elif m2:
            name = m2.group(1)
            size = _eval_int_expr(m2.group(2), {}, "register size")
        else:
            raise ValidationError(f"Invalid register declaration {stmt!r}.")
        if size < 1:
            raise ValidationError(f"Register {name!r} size must be >= 1; got {size}.")
        if is_quantum:
            if name in self.qregs:
                raise ValidationError(f"Duplicate quantum register {name!r}.")
            if self.num_qubits + self.num_clbits + size > self.max_register_bits:
                raise ValidationError(
                    f"Quantum register size exceeds max_register_bits={self.max_register_bits}."
                )
            self.qregs[name] = (self.num_qubits, size)
            self.num_qubits += size
            if self.primary_qreg is None:
                self.primary_qreg = name
        else:
            if name in self.cregs:
                raise ValidationError(f"Duplicate classical register {name!r}.")
            if self.num_qubits + self.num_clbits + size > self.max_register_bits:
                raise ValidationError(
                    f"Classical register size exceeds max_register_bits={self.max_register_bits}."
                )
            self.cregs[name] = (self.num_clbits, size)
            self.num_clbits += size
            if self.primary_creg is None:
                self.primary_creg = name

    def _parse_if_else(self, *, depth: int = 0) -> IfElseBlock:
        if depth >= self.max_depth:
            raise ValidationError(f"OpenQASM 3 control nesting exceeds max_depth={self.max_depth}.")
        self.pos += 2  # consume 'if'
        cond_expr = self._read_paren_expr()
        m_eq = re.fullmatch(r"(.+?)\s*(==|!=)\s*(0|1|true|false)", cond_expr)
        m_eq_rev = re.fullmatch(r"(0|1|true|false)\s*(==|!=)\s*(.+)", cond_expr)
        m_not = re.fullmatch(r"!\s*(.+)", cond_expr)
        if m_eq:
            clbit_ref = self._resolve_reg_arg(m_eq.group(1), self.cregs, "classical")
            op_str, rhs = m_eq.group(2), m_eq.group(3)
            rhs_val = 1 if rhs in {"1", "true"} else 0
            val = rhs_val if op_str == "==" else (1 - rhs_val)
        elif m_eq_rev:
            lhs, op_str = m_eq_rev.group(1), m_eq_rev.group(2)
            clbit_ref = self._resolve_reg_arg(m_eq_rev.group(3), self.cregs, "classical")
            lhs_val = 1 if lhs in {"1", "true"} else 0
            val = lhs_val if op_str == "==" else (1 - lhs_val)
        elif m_not:
            clbit_ref = self._resolve_reg_arg(m_not.group(1), self.cregs, "classical")
            val = 0
        else:
            clbit_ref = self._resolve_reg_arg(cond_expr, self.cregs, "classical")
            val = 1

        then_ops = self._parse_branch_body(depth=depth + 1)
        else_ops: tuple[DynamicStatement, ...] = ()
        self._skip_ws()
        if re.match(r"else\b(?![A-Za-z0-9_])", self.clean[self.pos :]):
            self.pos += 4
            else_ops = self._parse_branch_body(depth=depth + 1)
        return IfElseBlock(clbit=clbit_ref, value=val, then_ops=then_ops, else_ops=else_ops)

    def _parse_branch_body(self, *, depth: int = 0) -> tuple[DynamicStatement, ...]:
        if depth > self.max_depth:
            raise ValidationError(f"OpenQASM 3 control nesting exceeds max_depth={self.max_depth}.")
        if self._peek_char() == "{":
            self.pos += 1
            return self._parse_block(top_level=False, depth=depth)
        rest = self.clean[self.pos :]
        if re.match(r"if\b(?![A-Za-z0-9_])", rest):
            return (self._parse_if_else(depth=depth),)
        if re.match(r"for\b(?![A-Za-z0-9_])", rest):
            return (self._parse_for_loop(depth=depth),)
        if re.match(r"(?:while|switch)\b(?![A-Za-z0-9_])", rest):
            kw = rest.split(None, 1)[0].split("(", 1)[0]
            raise ValidationError(
                f"Unsupported OpenQASM 3 control flow {kw!r} in dynamic lowering."
            )
        stmt = self._consume_until(";")
        self._expect_char(";")
        if not stmt:
            raise ValidationError("Empty statement in conditional branch body.")
        return self._parse_simple_stmt(stmt)

    def _parse_for_loop(self, *, depth: int = 0) -> ForLoopBlock:
        if depth >= self.max_depth:
            raise ValidationError(f"OpenQASM 3 control nesting exceeds max_depth={self.max_depth}.")
        self.pos += 3  # consume 'for'
        header = self._consume_until("{")
        self._expect_char("{")
        m = re.fullmatch(
            r"(?:int|uint)\s+([A-Za-z_]\w*)\s+in\s+\[\s*(.+?)\s*\]",
            header,
        )
        if not m:
            raise ValidationError(f"Unsupported OpenQASM 3 for-loop syntax: {header!r}.")
        var = m.group(1)

        def _eval_signed_int(expr_s: str, label: str) -> int:
            val = _eval_numeric_expr(expr_s, {})
            rounded = int(round(val))
            if abs(val - rounded) > 1e-9:
                raise ValidationError(
                    f"For-loop {label} expression {expr_s!r} must be an integer (got {val})."
                )
            return rounded

        range_parts = [p.strip() for p in m.group(2).split(":")]
        if len(range_parts) == 2:
            start = _eval_signed_int(range_parts[0], "start")
            stop = _eval_signed_int(range_parts[1], "stop")
            step = 1
        elif len(range_parts) == 3:
            start = _eval_signed_int(range_parts[0], "start")
            step = _eval_signed_int(range_parts[1], "step")
            stop = _eval_signed_int(range_parts[2], "stop")
        else:
            raise ValidationError(f"Invalid for-loop range [{m.group(2)}].")
        body = self._parse_block(top_level=False, depth=depth + 1)
        return ForLoopBlock(var=var, start=start, stop=stop, step=step, body=body)

    def _resolve_reg_group(
        self, arg: str, regs: Mapping[str, tuple[int, int]], kind: str
    ) -> tuple[int | str, ...]:
        stripped = arg.strip()
        if re.fullmatch(r"[A-Za-z_]\w*", stripped):
            if stripped not in regs:
                raise ValidationError(f"Undeclared {kind} register {stripped!r}.")
            offset, size = regs[stripped]
            return tuple(range(offset, offset + size))
        return (self._resolve_reg_arg(stripped, regs, kind),)

    def _parse_simple_stmt(self, stmt: str) -> tuple[DynamicOp, ...]:
        # measure q[i] -> c[j]  OR  measure q -> c
        m_meas_arrow = re.fullmatch(r"measure\s+(.+?)\s*->\s*(.+)", stmt)
        if m_meas_arrow:
            q_refs = self._resolve_reg_group(m_meas_arrow.group(1), self.qregs, "quantum")
            c_refs = self._resolve_reg_group(m_meas_arrow.group(2), self.cregs, "classical")
            if len(q_refs) != len(c_refs):
                raise ValidationError(
                    f"Measurement register width mismatch: {len(q_refs)} qubit(s) vs "
                    f"{len(c_refs)} classical bit(s)."
                )
            return tuple(
                DynamicOp(name="measure", qubits=(q_ref,), clbits=(c_ref,))
                for q_ref, c_ref in zip(q_refs, c_refs, strict=True)
            )

        # c[j] = measure q[i]  OR  c = measure q
        m_meas_assign = re.fullmatch(r"(.+?)\s*=\s*measure\s+(.+)", stmt)
        if m_meas_assign:
            c_refs = self._resolve_reg_group(m_meas_assign.group(1), self.cregs, "classical")
            q_refs = self._resolve_reg_group(m_meas_assign.group(2), self.qregs, "quantum")
            if len(q_refs) != len(c_refs):
                raise ValidationError(
                    f"Measurement register width mismatch: {len(q_refs)} qubit(s) vs "
                    f"{len(c_refs)} classical bit(s)."
                )
            return tuple(
                DynamicOp(name="measure", qubits=(q_ref,), clbits=(c_ref,))
                for q_ref, c_ref in zip(q_refs, c_refs, strict=True)
            )

        # reset q[i]  OR  reset q
        m_reset = re.fullmatch(r"reset\s+(.+)", stmt)
        if m_reset:
            q_refs = self._resolve_reg_group(m_reset.group(1), self.qregs, "quantum")
            return tuple(DynamicOp(name="reset", qubits=(q_ref,)) for q_ref in q_refs)

        # bare barrier;
        if re.fullmatch(r"barrier", stmt):
            if self.num_qubits < 1:
                raise ValidationError("Declare qubits before a barrier statement.")
            return (DynamicOp(name="barrier", qubits=tuple(range(self.num_qubits))),)

        # Classical bit assignment: c[i] = 0|1 | ~c[j] | c[j] ^ c[k] | c[j] & c[k] | c[j] | c[k] |
        # c[j]
        if "=" in stmt and "==" not in stmt and "!=" not in stmt:
            lhs_s, rhs_s = stmt.split("=", 1)
            lhs_s, rhs_s = lhs_s.strip(), rhs_s.strip()
            if not rhs_s.startswith("measure"):
                target_c = self._resolve_reg_arg(lhs_s, self.cregs, "classical")
                if rhs_s in {"0", "1", "true", "false"}:
                    val = 1 if rhs_s in {"1", "true"} else 0
                    return (ClassicalAssignOp(target=target_c, op="const", value=val),)
                m_not = re.fullmatch(r"[~!]\s*(.+)", rhs_s)
                if m_not:
                    src = self._resolve_reg_arg(m_not.group(1), self.cregs, "classical")
                    return (ClassicalAssignOp(target=target_c, op="not", sources=(src,)),)
                m_bin = re.fullmatch(r"(.+?)\s*([\^&|])\s*(.+)", rhs_s)
                if m_bin:
                    op_map = {"^": "xor", "&": "and", "|": "or"}
                    s0 = self._resolve_reg_arg(m_bin.group(1), self.cregs, "classical")
                    s1 = self._resolve_reg_arg(m_bin.group(3), self.cregs, "classical")
                    return (
                        ClassicalAssignOp(
                            target=target_c, op=op_map[m_bin.group(2)], sources=(s0, s1)
                        ),
                    )
                try:
                    src = self._resolve_reg_arg(rhs_s, self.cregs, "classical")
                    return (ClassicalAssignOp(target=target_c, op="copy", sources=(src,)),)
                except ValidationError as exc:
                    raise ValidationError(
                        f"Unsupported classical assignment expression {stmt!r}. "
                        "OpenQML supports constant/boolean bit assignments (0, 1, ~, ^, &, |); "
                        "arbitrary classical arithmetic is outside lossless IR scope."
                    ) from exc

        # gate(params) qargs  OR  gate qargs (with balanced parenthesis scanning)
        m_name = re.match(r"([A-Za-z_]\w*)\s*", stmt)
        if not m_name:
            raise ValidationError(f"Unrecognized OpenQASM 3 statement: {stmt!r}.")
        gate_name = m_name.group(1)
        rem = stmt[m_name.end() :]
        param_str: str | None = None
        if rem.startswith("("):
            p_depth = 0
            close_idx = -1
            for idx_ch, ch in enumerate(rem):
                if ch == "(":
                    p_depth += 1
                elif ch == ")":
                    p_depth -= 1
                    if p_depth == 0:
                        close_idx = idx_ch
                        break
            if close_idx < 0:
                raise ValidationError(f"Unmatched '(' in gate statement: {stmt!r}.")
            param_str = rem[1:close_idx]
            qarg_str = rem[close_idx + 1 :].strip()
        else:
            if m_name.end() == len(gate_name):
                raise ValidationError(f"Unrecognized OpenQASM 3 statement: {stmt!r}.")
            qarg_str = rem.strip()
        if not qarg_str:
            raise ValidationError(f"Unrecognized OpenQASM 3 statement: {stmt!r}.")

        params: list[float | str] = []
        if param_str is not None and param_str.strip():
            for p_raw in _split_top_level_commas(param_str):
                try:
                    params.append(_eval_numeric_expr(p_raw, {}))
                except ValidationError:
                    if len(p_raw) > _MAX_EXPR_LENGTH:
                        raise
                    try:
                        tree = ast.parse(p_raw.strip(), mode="eval")
                    except (SyntaxError, RecursionError) as exc:
                        raise ValidationError(
                            f"Invalid gate parameter expression {p_raw!r}."
                        ) from exc
                    has_free_var = any(
                        isinstance(n, ast.Name)
                        and n.id not in _MATH_CONSTS
                        and n.id not in _MATH_FUNCS
                        for n in ast.walk(tree)
                    )
                    if not has_free_var:
                        raise
                    params.append(p_raw)

        if gate_name.strip().lower() == "u2":
            if len(params) != 2:
                raise ValidationError(f"'u2' expects 2 parameter(s); got {len(params)}.")
            gate_name = "u"
            params = [math.pi / 2.0, params[0], params[1]]

        if gate_name.strip().lower() == "barrier":
            qargs_flat: list[int | str] = []
            for q_raw in _split_top_level_commas(qarg_str):
                qargs_flat.extend(self._resolve_reg_group(q_raw, self.qregs, "quantum"))
            return (DynamicOp(name="barrier", qubits=tuple(qargs_flat)),)

        qargs = tuple(
            self._resolve_reg_arg(q_raw, self.qregs, "quantum")
            for q_raw in _split_top_level_commas(qarg_str)
        )
        return (DynamicOp(name=gate_name, qubits=qargs, params=tuple(params)),)


# Controlled Gate Lowering Helpers


def _dynamic_op_to_static_op(op: DynamicOp, wire_map: Mapping[int, int]) -> Operation:
    phys_qubits = tuple(wire_map[int(q)] for q in op.qubits)
    params = tuple(float(p) for p in op.params)
    return Operation(op.name, phys_qubits, params=params, matrix=op.matrix)


def _op_1q_matrix(op: DynamicOp) -> np.ndarray:
    if op.name in _1Q_FIXED_MATRICES:
        return _1Q_FIXED_MATRICES[op.name]
    static_op = Operation(
        op.name, (0,), params=tuple(float(p) for p in op.params), matrix=op.matrix
    )
    return _op_unitary(static_op)


def _emit_controlled_op(
    op: DynamicOp,
    controls: Sequence[int],
    wire_map: Mapping[int, int],
) -> list[Operation]:
    """Emit standard OpenQML IR operations for ``op`` controlled on ``controls``."""
    if op.name == "barrier":
        return [Operation("barrier", tuple(wire_map[int(q)] for q in op.qubits))]
    if len(controls) == 0:
        return [_dynamic_op_to_static_op(op, wire_map)]

    phys_qubits = tuple(wire_map[int(q)] for q in op.qubits)
    params = tuple(float(p) for p in op.params)

    if len(controls) == 1:
        c = controls[0]
        if len(phys_qubits) == 1:
            t = phys_qubits[0]
            if c == t:
                raise ValidationError(
                    "Control wire cannot equal target wire in deferred measurement."
                )
            if op.name == "id":
                return []
            if op.name in {"x", "y", "z", "h"}:
                return [Operation(f"c{op.name}", (c, t))]
            if op.name in {"rx", "ry", "rz", "p"}:
                return [Operation(f"c{op.name}", (c, t), params=params)]
            if op.name == "s":
                return [Operation("cp", (c, t), params=(math.pi / 2.0,))]
            if op.name == "sdg":
                return [Operation("cp", (c, t), params=(-math.pi / 2.0,))]
            if op.name == "t":
                return [Operation("cp", (c, t), params=(math.pi / 4.0,))]
            if op.name == "tdg":
                return [Operation("cp", (c, t), params=(-math.pi / 4.0,))]
            return _emit_ctrl_1q_unitary(c, t, _op_1q_matrix(op))

        if len(phys_qubits) == 2:
            a, b = phys_qubits
            if c in (a, b):
                raise ValidationError("Control wire cannot collide with 2-qubit gate wires.")
            if op.name == "cx":
                return [Operation("ccx", (c, a, b))]
            if op.name == "swap":
                return [Operation("cswap", (c, a, b))]
            if op.name == "cz":
                return [Operation("h", (b,)), Operation("ccx", (c, a, b)), Operation("h", (b,))]
            if op.name == "cy":
                return [Operation("sdg", (b,)), Operation("ccx", (c, a, b)), Operation("s", (b,))]
            if op.name in {"crx", "cry", "crz", "cp", "ch"}:
                base_name = op.name[1:]
                base_op = DynamicOp(base_name, (op.qubits[1],), params=op.params)
                return _emit_multi_ctrl_1q_unitary((c, a), b, _op_1q_matrix(base_op))
            if op.name in {"rzz", "rxx", "ryy"}:
                center = [
                    Operation("cx", (a, b)),
                    Operation("crz", (c, b), params=params),
                    Operation("cx", (a, b)),
                ]
                if op.name == "rzz":
                    return center
                if op.name == "rxx":
                    outer = [Operation("h", (a,)), Operation("h", (b,))]
                    return outer + center + outer
                before = [
                    Operation("sdg", (a,)),
                    Operation("sdg", (b,)),
                    Operation("h", (a,)),
                    Operation("h", (b,)),
                ]
                after = [
                    Operation("h", (a,)),
                    Operation("h", (b,)),
                    Operation("s", (a,)),
                    Operation("s", (b,)),
                ]
                return before + center + after
            if op.name == "iswap":
                return [
                    Operation("cswap", (c, a, b)),
                    Operation("cp", (c, a), params=(math.pi / 2.0,)),
                    Operation("cp", (c, b), params=(math.pi / 2.0,)),
                    Operation("h", (b,)),
                    Operation("ccx", (c, a, b)),
                    Operation("h", (b,)),
                ]
            raise ValidationError(
                f"Controlled lowering of 2-qubit gate {op.name!r} is not supported."
            )

        raise ValidationError(
            f"Controlled lowering of {len(phys_qubits)}-qubit gate {op.name!r} is not supported."
        )

    # Multi-control (nested if-else)
    if len(phys_qubits) == 1:
        t = phys_qubits[0]
        if t in controls:
            raise ValidationError(
                "Control wire cannot equal target wire in nested deferred measurement."
            )
        if op.name == "id":
            return []
        return _emit_multi_ctrl_1q_unitary(tuple(controls), t, _op_1q_matrix(op))

    if len(phys_qubits) == 2:
        a, b = phys_qubits
        if a in controls or b in controls:
            raise ValidationError(
                f"Control wire cannot collide with target {op.name.upper()} wires."
            )
        if op.name == "cx":
            return _emit_multi_ctrl_1q_unitary(tuple(controls) + (a,), b, _1Q_FIXED_MATRICES["x"])
        if op.name == "cz":
            return (
                [Operation("h", (b,))]
                + _emit_multi_ctrl_1q_unitary(tuple(controls) + (a,), b, _1Q_FIXED_MATRICES["x"])
                + [Operation("h", (b,))]
            )
        if op.name == "cy":
            return (
                [Operation("sdg", (b,))]
                + _emit_multi_ctrl_1q_unitary(tuple(controls) + (a,), b, _1Q_FIXED_MATRICES["x"])
                + [Operation("s", (b,))]
            )
        if op.name == "swap":
            return (
                [Operation("cx", (b, a))]
                + _emit_multi_ctrl_1q_unitary(tuple(controls) + (a,), b, _1Q_FIXED_MATRICES["x"])
                + [Operation("cx", (b, a))]
            )
        if op.name in {"crx", "cry", "crz", "cp", "ch"}:
            base_name = op.name[1:]
            base_op = DynamicOp(base_name, (op.qubits[1],), params=op.params)
            return _emit_multi_ctrl_1q_unitary(tuple(controls) + (a,), b, _op_1q_matrix(base_op))
        if op.name in {"rzz", "rxx", "ryy"}:
            rz_mat = _op_1q_matrix(DynamicOp("rz", (op.qubits[1],), params=op.params))
            ctrl_rz = _emit_multi_ctrl_1q_unitary(tuple(controls), b, rz_mat)
            center = [Operation("cx", (a, b))] + ctrl_rz + [Operation("cx", (a, b))]
            if op.name == "rzz":
                return center
            if op.name == "rxx":
                outer = [Operation("h", (a,)), Operation("h", (b,))]
                return outer + center + outer
            before = [
                Operation("sdg", (a,)),
                Operation("sdg", (b,)),
                Operation("h", (a,)),
                Operation("h", (b,)),
            ]
            after = [
                Operation("h", (a,)),
                Operation("h", (b,)),
                Operation("s", (a,)),
                Operation("s", (b,)),
            ]
            return before + center + after
        if op.name == "iswap":
            ctrl_swap = (
                [Operation("cx", (b, a))]
                + _emit_multi_ctrl_1q_unitary(tuple(controls) + (a,), b, _1Q_FIXED_MATRICES["x"])
                + [Operation("cx", (b, a))]
            )
            ctrl_sa = _emit_multi_ctrl_1q_unitary(tuple(controls), a, _1Q_FIXED_MATRICES["s"])
            ctrl_sb = _emit_multi_ctrl_1q_unitary(tuple(controls), b, _1Q_FIXED_MATRICES["s"])
            ctrl_cz = (
                [Operation("h", (b,))]
                + _emit_multi_ctrl_1q_unitary(tuple(controls) + (a,), b, _1Q_FIXED_MATRICES["x"])
                + [Operation("h", (b,))]
            )
            return ctrl_swap + ctrl_sa + ctrl_sb + ctrl_cz

    raise ValidationError(f"Nested multi-control lowering does not support {op.name!r}.")


# Pure-NumPy Exact Statevector & Projective Collapse Helpers


def _gate_matrix_for_sim(op: DynamicOp) -> np.ndarray:
    if op.name in _1Q_FIXED_MATRICES:
        return _1Q_FIXED_MATRICES[op.name]
    static_op = Operation(
        op.name,
        tuple(range(len(op.qubits))),
        params=tuple(float(p) for p in op.params),
        matrix=op.matrix,
    )
    return _op_unitary(static_op)


def _apply_unitary_to_state(
    state: np.ndarray, matrix: np.ndarray, qubits: tuple[int, ...]
) -> np.ndarray:
    k = len(qubits)
    if k == 0:
        return state
    u_tensor = matrix.reshape((2,) * (2 * k))
    axes_u = list(range(k, 2 * k))
    axes_s = list(qubits)
    out = np.tensordot(u_tensor, state, axes=(axes_u, axes_s))
    return np.moveaxis(out, list(range(k)), axes_s)


def _measure_qubit(
    state: np.ndarray, qubit: int, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    slice_1 = state.take(1, axis=qubit)
    p1 = float(np.sum(np.abs(slice_1) ** 2))
    p1 = min(1.0, max(0.0, p1))
    outcome = 1 if rng.random() < p1 else 0
    prob = p1 if outcome == 1 else max(0.0, 1.0 - p1)
    if prob <= 0.0:
        outcome = 1 - outcome
        prob = 1.0 - p1 if outcome == 0 else p1
    new_state = np.zeros_like(state)
    idx = [slice(None)] * state.ndim
    idx[qubit] = outcome
    new_state[tuple(idx)] = state.take(outcome, axis=qubit) / math.sqrt(max(prob, 1e-30))
    return new_state, outcome


# Main Lowerer Class


class DynamicControlFlowLowerer:
    """Parse, unroll, lower (OpenQASM 3.0 / Deferred Measurement), and simulate dynamic programs."""

    def __init__(self, *, max_unroll_ops: int = _MAX_UNROLL_OPS) -> None:
        self.max_unroll_ops = _validate_int(max_unroll_ops, "max_unroll_ops", minimum=1)

    def parse_openqasm3(
        self, source: str, *, max_register_bits: int | None = None
    ) -> DynamicProgramIR:
        """Parse OpenQASM 3.0/3.1 dynamic control flow source into DynamicProgramIR."""
        return _Qasm3Parser(source, max_register_bits=max_register_bits).parse()

    def unroll_loops(self, program: DynamicProgramIR) -> DynamicProgramIR:
        """Unroll all bounded ForLoopBlock statements into flat concrete operations/conditionals."""
        if not isinstance(program, DynamicProgramIR):
            raise ValidationError(f"Expected DynamicProgramIR; got {type(program).__name__}.")
        op_budget = [0]
        unrolled, loop_count = self._unroll_seq(
            program.operations,
            env={},
            num_qubits=program.num_qubits,
            num_clbits=program.num_clbits,
            op_budget=op_budget,
        )
        return DynamicProgramIR(
            num_qubits=program.num_qubits,
            num_clbits=program.num_clbits,
            operations=unrolled,
            qreg_name=program.qreg_name,
            creg_name=program.creg_name,
        )

    def _unroll_seq(
        self,
        stmts: tuple[DynamicStatement, ...],
        *,
        env: Mapping[str, int],
        num_qubits: int,
        num_clbits: int,
        op_budget: list[int],
        depth: int = 0,
    ) -> tuple[tuple[DynamicStatement, ...], int]:
        if depth > 128:
            raise ValidationError("Dynamic program control nesting exceeds maximum depth (128).")
        out: list[DynamicStatement] = []
        loops_unrolled = 0
        for stmt in stmts:
            if isinstance(stmt, ForLoopBlock):
                loops_unrolled += 1
                for idx in stmt.indices():
                    if not stmt.body:
                        op_budget[0] += 1
                        if op_budget[0] > self.max_unroll_ops:
                            raise ValidationError(
                                f"Loop unrolling exceeded max_unroll_ops={self.max_unroll_ops}."
                            )
                    child_env = dict(env)
                    child_env[stmt.var] = idx
                    body_out, nested_loops = self._unroll_seq(
                        stmt.body,
                        env=child_env,
                        num_qubits=num_qubits,
                        num_clbits=num_clbits,
                        op_budget=op_budget,
                        depth=depth + 1,
                    )
                    out.extend(body_out)
                    loops_unrolled += nested_loops
            elif isinstance(stmt, ClassicalAssignOp):
                op_budget[0] += 1
                if op_budget[0] > self.max_unroll_ops:
                    raise ValidationError(
                        f"Loop unrolling exceeded max_unroll_ops={self.max_unroll_ops}."
                    )
                t_idx = _eval_int_expr(stmt.target, env, "clbit")
                if t_idx >= num_clbits:
                    raise ValidationError(
                        f"Classical bit {t_idx} out of bounds for num_clbits={num_clbits}."
                    )
                srcs = tuple(_eval_int_expr(s, env, "clbit") for s in stmt.sources)
                if any(s >= num_clbits for s in srcs):
                    raise ValidationError(
                        f"Classical source bit out of bounds for num_clbits={num_clbits}."
                    )
                out.append(
                    ClassicalAssignOp(target=t_idx, op=stmt.op, value=stmt.value, sources=srcs)
                )
            elif isinstance(stmt, IfElseBlock):
                c_idx = _eval_int_expr(stmt.clbit, env, "clbit")
                if c_idx >= num_clbits:
                    raise ValidationError(
                        f"Classical bit {c_idx} out of bounds for num_clbits={num_clbits}."
                    )
                then_out, n_then = self._unroll_seq(
                    stmt.then_ops,
                    env=env,
                    num_qubits=num_qubits,
                    num_clbits=num_clbits,
                    op_budget=op_budget,
                    depth=depth + 1,
                )
                else_out, n_else = self._unroll_seq(
                    stmt.else_ops,
                    env=env,
                    num_qubits=num_qubits,
                    num_clbits=num_clbits,
                    op_budget=op_budget,
                    depth=depth + 1,
                )
                loops_unrolled += n_then + n_else
                out.append(
                    IfElseBlock(clbit=c_idx, value=stmt.value, then_ops=then_out, else_ops=else_out)
                )
            else:
                op_budget[0] += 1
                if op_budget[0] > self.max_unroll_ops:
                    raise ValidationError(
                        f"Loop unrolling exceeded max_unroll_ops={self.max_unroll_ops}."
                    )
                qubits = tuple(_eval_int_expr(q, env, "qubit") for q in stmt.qubits)
                if any(q >= num_qubits for q in qubits):
                    raise ValidationError(
                        f"Qubit index out of bounds in {stmt!r} for num_qubits={num_qubits}."
                    )
                if len(set(qubits)) != len(qubits):
                    raise ValidationError(
                        f"Operation {stmt.name!r} cannot target the same qubit twice: {qubits}."
                    )
                clbits = tuple(_eval_int_expr(c, env, "clbit") for c in stmt.clbits)
                if any(c >= num_clbits for c in clbits):
                    raise ValidationError(
                        f"Classical bit index out of bounds in {stmt!r} for "
                        f"num_clbits={num_clbits}."
                    )
                params = tuple(_eval_numeric_expr(p, env) for p in stmt.params)
                out.append(
                    DynamicOp(
                        name=stmt.name,
                        qubits=qubits,
                        params=params,
                        clbits=clbits,
                        matrix=stmt.matrix,
                    )
                )
        return tuple(out), loops_unrolled

    _QASM3_NON_STDGATE_DEFS: dict[str, str] = {
        "sxdg": "gate sxdg a { h a; sdg a; h a; }",
        "iswap": "gate iswap a, b { s a; s b; h a; cx a, b; cx b, a; h b; }",
        "rxx": "gate rxx(theta) a, b { h a; h b; cx a, b; rz(theta) b; cx a, b; h a; h b; }",
        "ryy": (
            "gate ryy(theta) a, b { rx(pi/2) a; rx(pi/2) b; "
            "cx a, b; rz(theta) b; cx a, b; rx(-pi/2) a; rx(-pi/2) b; }"
        ),
        "rzz": "gate rzz(theta) a, b { cx a, b; rz(theta) b; cx a, b; }",
    }

    @classmethod
    def _collect_used_gates(
        cls, stmts: tuple[DynamicStatement, ...], used: set[str], depth: int = 0
    ) -> None:
        if depth > 128:
            return
        for stmt in stmts:
            if isinstance(stmt, DynamicOp):
                used.add(stmt.name)
            elif isinstance(stmt, IfElseBlock):
                cls._collect_used_gates(stmt.then_ops, used, depth + 1)
                if stmt.else_ops:
                    cls._collect_used_gates(stmt.else_ops, used, depth + 1)
            elif isinstance(stmt, ForLoopBlock):
                cls._collect_used_gates(stmt.body, used, depth + 1)

    def lower_to_openqasm3(self, program: DynamicProgramIR) -> str:
        """Export DynamicProgramIR to canonical OpenQASM 3.0 dynamic circuit text."""
        if not isinstance(program, DynamicProgramIR):
            raise ValidationError(f"Expected DynamicProgramIR; got {type(program).__name__}.")
        used_gates: set[str] = set()
        self._collect_used_gates(program.operations, used_gates)
        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
        ]
        for gname, gdef in self._QASM3_NON_STDGATE_DEFS.items():
            if gname in used_gates:
                lines.append(gdef)
        lines.append(f"qubit[{program.num_qubits}] {program.qreg_name};")
        if program.num_clbits > 0:
            lines.append(f"bit[{program.num_clbits}] {program.creg_name};")
        self._emit_qasm3_block(
            program.operations, lines, indent="", qreg=program.qreg_name, creg=program.creg_name
        )
        return "\n".join(lines) + "\n"

    def _emit_qasm3_block(
        self,
        stmts: tuple[DynamicStatement, ...],
        lines: list[str],
        *,
        indent: str,
        qreg: str,
        creg: str,
        depth: int = 0,
    ) -> None:
        if depth > 128:
            raise ValidationError("OpenQASM 3 export control nesting exceeds maximum depth (128).")
        for stmt in stmts:
            if isinstance(stmt, DynamicOp):
                if stmt.name == "measure":
                    lines.append(
                        f"{indent}measure {qreg}[{stmt.qubits[0]}] -> {creg}[{stmt.clbits[0]}];"
                    )
                elif stmt.name == "reset":
                    lines.append(f"{indent}reset {qreg}[{stmt.qubits[0]}];")
                elif stmt.name == "unitary":
                    raise ValidationError(
                        "Cannot export arbitrary 'unitary' matrix DynamicOp to OpenQASM 3."
                    )
                else:
                    qasm_name = "U" if stmt.name == "u" else stmt.name
                    q_str = ", ".join(f"{qreg}[{q}]" for q in stmt.qubits)
                    if stmt.params:
                        p_str = ", ".join(
                            f"{float(p):.12g}" if isinstance(p, (int, float)) else str(p)
                            for p in stmt.params
                        )
                        lines.append(f"{indent}{qasm_name}({p_str}) {q_str};")
                    else:
                        lines.append(f"{indent}{qasm_name} {q_str};")
            elif isinstance(stmt, ClassicalAssignOp):
                if stmt.op == "const":
                    lines.append(f"{indent}{creg}[{stmt.target}] = {stmt.value};")
                elif stmt.op == "copy":
                    lines.append(f"{indent}{creg}[{stmt.target}] = {creg}[{stmt.sources[0]}];")
                elif stmt.op == "not":
                    lines.append(f"{indent}{creg}[{stmt.target}] = ~{creg}[{stmt.sources[0]}];")
                else:
                    sym = {"xor": "^", "and": "&", "or": "|"}[stmt.op]
                    lines.append(
                        f"{indent}{creg}[{stmt.target}] = {creg}[{stmt.sources[0]}] "
                        f"{sym} {creg}[{stmt.sources[1]}];"
                    )
            elif isinstance(stmt, IfElseBlock):
                bool_lit = "true" if stmt.value == 1 else "false"
                lines.append(f"{indent}if ({creg}[{stmt.clbit}] == {bool_lit}) {{")
                self._emit_qasm3_block(
                    stmt.then_ops,
                    lines,
                    indent=indent + "  ",
                    qreg=qreg,
                    creg=creg,
                    depth=depth + 1,
                )
                if stmt.else_ops:
                    lines.append(f"{indent}}} else {{")
                    self._emit_qasm3_block(
                        stmt.else_ops,
                        lines,
                        indent=indent + "  ",
                        qreg=qreg,
                        creg=creg,
                        depth=depth + 1,
                    )
                lines.append(f"{indent}}}")
            elif isinstance(stmt, ForLoopBlock):
                if stmt.step == 1:
                    rng = f"[{stmt.start}:{stmt.stop}]"
                else:
                    rng = f"[{stmt.start}:{stmt.step}:{stmt.stop}]"
                lines.append(f"{indent}for int {stmt.var} in {rng} {{")
                self._emit_qasm3_block(
                    stmt.body, lines, indent=indent + "  ", qreg=qreg, creg=creg, depth=depth + 1
                )
                lines.append(f"{indent}}}")
            else:
                raise ValidationError(
                    f"Unsupported statement {type(stmt).__name__!r} in OpenQASM 3 export."
                )

    def lower_by_deferred_measurement(self, program: DynamicProgramIR) -> Circuit:
        """Lower dynamic control flow to a pure static OpenQML Circuit via Deferred Measurement."""
        circuit, _ = self.lower_by_deferred_measurement_with_report(program)
        return circuit

    def lower_by_deferred_measurement_with_report(
        self, program: DynamicProgramIR
    ) -> tuple[Circuit, DynamicLoweringReport]:
        """Lower via Deferred Measurement and return both the static Circuit and
        DynamicLoweringReport.
        """
        if not isinstance(program, DynamicProgramIR):
            raise ValidationError(f"Expected DynamicProgramIR; got {type(program).__name__}.")

        op_budget = [0]
        unrolled_ops, loops_unrolled = self._unroll_seq(
            program.operations,
            env={},
            num_qubits=program.num_qubits,
            num_clbits=program.num_clbits,
            op_budget=op_budget,
        )

        # Precompute whether each wire is modified after a given top-level index
        # so we only allocate a measurement-copy ancilla when needed.
        wire_map: dict[int, int] = {q: q for q in range(program.num_qubits)}
        clbit_wire: dict[int, int] = {}
        next_ancilla = program.num_qubits
        static_ops: list[Operation] = []

        counters = {
            "mid_circuit_measurements": 0,
            "resets_eliminated": 0,
            "conditionals_lowered": 0,
        }

        def _lower_stmts(
            stmts: tuple[DynamicStatement, ...],
            controls: tuple[int, ...],
            active_wire_values: Mapping[int, int],
        ) -> None:
            nonlocal next_ancilla
            for _idx, stmt in enumerate(stmts):
                if isinstance(stmt, DynamicOp):
                    if stmt.name == "measure":
                        if controls:
                            raise ValidationError(
                                "Mid-circuit measurement inside an active classical "
                                "branch is not supported in deferred lowering."
                            )
                        counters["mid_circuit_measurements"] += 1
                        lq = int(stmt.qubits[0])
                        lc = int(stmt.clbits[0])
                        phys_q = wire_map[lq]
                        # Always copy measurement outcome to a clean ancilla so tracing out
                        # ancillas yields exact Z-basis decoherence (reduced density matrix
                        # equivalence) and avoids control-target wire collisions.
                        anc = next_ancilla
                        next_ancilla += 1
                        static_ops.append(Operation("cx", (phys_q, anc)))
                        clbit_wire[lc] = anc
                    elif stmt.name == "reset":
                        counters["resets_eliminated"] += 1
                        lq = int(stmt.qubits[0])
                        anc = next_ancilla
                        next_ancilla += 1
                        if controls:
                            # Conditional reset: if all controls are 1, keep fresh |0> anc;
                            # otherwise preserve old state on anc.
                            old_wire = wire_map[lq]
                            if len(controls) == 1:
                                c_w = controls[0]
                                static_ops.append(Operation("x", (c_w,)))
                                static_ops.append(Operation("cswap", (c_w, old_wire, anc)))
                                static_ops.append(Operation("x", (c_w,)))
                            else:
                                static_ops.append(Operation("swap", (old_wire, anc)))
                                static_ops.append(Operation("cx", (anc, old_wire)))
                                static_ops.extend(
                                    _emit_multi_ctrl_1q_unitary(
                                        tuple(controls) + (old_wire,),
                                        anc,
                                        _1Q_FIXED_MATRICES["x"],
                                    )
                                )
                                static_ops.append(Operation("cx", (anc, old_wire)))
                        wire_map[lq] = anc
                    else:
                        static_ops.extend(_emit_controlled_op(stmt, controls, wire_map))
                elif isinstance(stmt, ClassicalAssignOp):
                    raise ValidationError(
                        "Cannot lower runtime ClassicalAssignOp to a static deferred-measurement "
                        "circuit without loss. Use lower_to_openqasm3() or simulate()."
                    )
                elif isinstance(stmt, IfElseBlock):
                    counters["conditionals_lowered"] += 1
                    lc = int(stmt.clbit)
                    if lc not in clbit_wire:
                        raise ValidationError(
                            f"Classical bit c[{lc}] used in condition before any measurement."
                        )
                    c_wire = clbit_wire[lc]
                    if c_wire in active_wire_values:
                        # Condition wire is already constrained by an enclosing branch.
                        known_val = active_wire_values[c_wire]
                        if known_val == stmt.value:
                            if stmt.then_ops:
                                _lower_stmts(stmt.then_ops, controls, active_wire_values)
                        else:
                            if stmt.else_ops:
                                _lower_stmts(stmt.else_ops, controls, active_wire_values)
                    else:
                        if stmt.then_ops:
                            if stmt.value == 0:
                                static_ops.append(Operation("x", (c_wire,)))
                            then_active = dict(active_wire_values)
                            then_active[c_wire] = stmt.value
                            _lower_stmts(stmt.then_ops, controls + (c_wire,), then_active)
                            if stmt.value == 0:
                                static_ops.append(Operation("x", (c_wire,)))
                        if stmt.else_ops:
                            if stmt.value == 1:
                                static_ops.append(Operation("x", (c_wire,)))
                            else_active = dict(active_wire_values)
                            else_active[c_wire] = 1 - stmt.value
                            _lower_stmts(stmt.else_ops, controls + (c_wire,), else_active)
                            if stmt.value == 1:
                                static_ops.append(Operation("x", (c_wire,)))
                else:
                    raise ValidationError(
                        f"Unsupported statement {type(stmt).__name__!r} in deferred "
                        f"measurement lowering."
                    )

        _lower_stmts(unrolled_ops, (), {})

        # Permute final logical qubits back onto wires 0..num_qubits-1 via SWAPs if any reset moved
        # them
        current_pos = dict(wire_map)
        inv_pos = {phys: log for log, phys in current_pos.items()}
        for target_wire in range(program.num_qubits):
            cur_wire = current_pos[target_wire]
            if cur_wire != target_wire:
                static_ops.append(Operation("swap", (cur_wire, target_wire)))
                for k_c, v_w in list(clbit_wire.items()):
                    if v_w == cur_wire:
                        clbit_wire[k_c] = target_wire
                    elif v_w == target_wire:
                        clbit_wire[k_c] = cur_wire
                other_log = inv_pos.get(target_wire)
                current_pos[target_wire] = target_wire
                if other_log is not None:
                    current_pos[other_log] = cur_wire
                    inv_pos[cur_wire] = other_log
                else:
                    inv_pos.pop(cur_wire, None)
                inv_pos[target_wire] = target_wire

        total_qubits = next_ancilla
        circuit = Circuit(total_qubits, operations=tuple(static_ops), num_clbits=0)
        report = DynamicLoweringReport(
            mode="deferred_measurement",
            original_qubits=program.num_qubits,
            lowered_qubits=total_qubits,
            ancilla_qubits_allocated=total_qubits - program.num_qubits,
            mid_circuit_measurements=counters["mid_circuit_measurements"],
            resets_eliminated=counters["resets_eliminated"],
            conditionals_lowered=counters["conditionals_lowered"],
            loops_unrolled=loops_unrolled,
            metadata={"clbit_wires": dict(clbit_wire)},
        )
        return circuit, report

    def simulate_dynamic(
        self,
        program: DynamicProgramIR,
        *,
        shots: int = 2048,
        seed: int | None = None,
    ) -> tuple[dict[str, int], DynamicLoweringReport]:
        """Exact pure-NumPy statevector + projective collapse dynamic sampler."""
        if not isinstance(program, DynamicProgramIR):
            raise ValidationError(f"Expected DynamicProgramIR; got {type(program).__name__}.")
        n_shots = _validate_int(shots, "shots", minimum=1)
        if seed is not None:
            seed_val = _validate_int(seed, "seed")
        else:
            seed_val = None

        op_budget = [0]
        unrolled_ops, loops_unrolled = self._unroll_seq(
            program.operations,
            env={},
            num_qubits=program.num_qubits,
            num_clbits=program.num_clbits,
            op_budget=op_budget,
        )

        # Precompile gate matrices once across all shots
        gate_cache: dict[tuple[str, tuple[float, ...]], np.ndarray] = {}

        def _get_matrix(op: DynamicOp) -> np.ndarray:
            if op.matrix is not None:
                return np.asarray(op.matrix, dtype=np.complex128)
            key = (op.name, tuple(float(p) for p in op.params))
            mat = gate_cache.get(key)
            if mat is None:
                mat = _gate_matrix_for_sim(op)
                gate_cache[key] = mat
            return mat

        rng = np.random.default_rng(seed_val)
        n_q = program.num_qubits
        n_c = program.num_clbits
        counts: dict[str, int] = {}

        stat_counters = {
            "mid_circuit_measurements": 0,
            "resets_eliminated": 0,
            "conditionals_lowered": 0,
        }

        def _exec_stmts(
            stmts: tuple[DynamicStatement, ...],
            state: np.ndarray,
            clbits: list[int],
            *,
            count_stats: bool,
        ) -> np.ndarray:
            for stmt in stmts:
                if isinstance(stmt, DynamicOp):
                    if stmt.name == "barrier":
                        continue
                    if stmt.name == "measure":
                        if count_stats:
                            stat_counters["mid_circuit_measurements"] += 1
                        state, outcome = _measure_qubit(state, int(stmt.qubits[0]), rng)
                        clbits[int(stmt.clbits[0])] = outcome
                    elif stmt.name == "reset":
                        if count_stats:
                            stat_counters["resets_eliminated"] += 1
                        q = int(stmt.qubits[0])
                        state, outcome = _measure_qubit(state, q, rng)
                        if outcome == 1:
                            state = _apply_unitary_to_state(state, _1Q_FIXED_MATRICES["x"], (q,))
                    else:
                        mat = _get_matrix(stmt)
                        state = _apply_unitary_to_state(
                            state, mat, tuple(int(q) for q in stmt.qubits)
                        )
                elif isinstance(stmt, ClassicalAssignOp):
                    t_c = int(stmt.target)
                    if stmt.op == "const":
                        clbits[t_c] = int(stmt.value)
                    elif stmt.op == "copy":
                        clbits[t_c] = int(clbits[int(stmt.sources[0])])
                    elif stmt.op == "not":
                        clbits[t_c] = 1 - int(clbits[int(stmt.sources[0])])
                    elif stmt.op == "xor":
                        clbits[t_c] = int(clbits[int(stmt.sources[0])]) ^ int(
                            clbits[int(stmt.sources[1])]
                        )
                    elif stmt.op == "and":
                        clbits[t_c] = int(clbits[int(stmt.sources[0])]) & int(
                            clbits[int(stmt.sources[1])]
                        )
                    elif stmt.op == "or":
                        clbits[t_c] = int(clbits[int(stmt.sources[0])]) | int(
                            clbits[int(stmt.sources[1])]
                        )
                elif isinstance(stmt, IfElseBlock):
                    if count_stats:
                        stat_counters["conditionals_lowered"] += 1
                    c_val = clbits[int(stmt.clbit)]
                    if c_val == stmt.value:
                        state = _exec_stmts(stmt.then_ops, state, clbits, count_stats=count_stats)
                    elif stmt.else_ops:
                        state = _exec_stmts(stmt.else_ops, state, clbits, count_stats=count_stats)
                else:
                    raise ValidationError(
                        f"Unsupported statement {type(stmt).__name__!r} in dynamic simulation."
                    )
            return state

        init_state = np.zeros((2,) * n_q, dtype=np.complex128)
        init_state[(0,) * n_q] = 1.0

        for shot_idx in range(n_shots):
            state = init_state.copy()
            clbits = [0] * n_c
            state = _exec_stmts(unrolled_ops, state, clbits, count_stats=(shot_idx == 0))
            if n_c > 0:
                bitstring = "".join("1" if b else "0" for b in clbits)
            else:
                # Sample computational basis from final statevector if no classical bits declared
                probs = np.abs(state.reshape(-1)) ** 2
                total_p = float(np.sum(probs))
                if not np.isfinite(total_p) or total_p <= 0.0:
                    raise ValidationError(
                        "Statevector has zero or non-finite norm during dynamic simulation."
                    )
                probs = probs / total_p
                idx = int(rng.choice(len(probs), p=probs))
                bitstring = format(idx, f"0{n_q}b")
            counts[bitstring] = counts.get(bitstring, 0) + 1

        probabilities = {k: v / n_shots for k, v in sorted(counts.items())}
        sorted_counts = {k: counts[k] for k in sorted(counts)}
        report = DynamicLoweringReport(
            mode="simulate_dynamic",
            original_qubits=n_q,
            lowered_qubits=n_q,
            ancilla_qubits_allocated=0,
            mid_circuit_measurements=stat_counters["mid_circuit_measurements"],
            resets_eliminated=stat_counters["resets_eliminated"],
            conditionals_lowered=stat_counters["conditionals_lowered"],
            loops_unrolled=loops_unrolled,
            shots=n_shots,
            seed=seed_val,
            counts=sorted_counts,
            probabilities=probabilities,
        )
        return sorted_counts, report

    def expressiveness_report(self, program: DynamicProgramIR) -> dict[str, Any]:
        """Audit a DynamicProgramIR for classical mutations, control flow, and lossless lowering
        limits.
        """
        if not isinstance(program, DynamicProgramIR):
            raise ValidationError(f"Expected DynamicProgramIR; got {type(program).__name__}.")
        has_assign = False
        has_if_else = False
        has_nested_if = False
        has_loops = False
        has_resets = False
        has_mcm = False

        def _walk(stmts: tuple[DynamicStatement, ...], in_if: bool) -> None:
            nonlocal has_assign, has_if_else, has_nested_if, has_loops, has_resets, has_mcm
            for s in stmts:
                if isinstance(s, ClassicalAssignOp):
                    has_assign = True
                elif isinstance(s, ForLoopBlock):
                    has_loops = True
                    _walk(s.body, in_if)
                elif isinstance(s, IfElseBlock):
                    has_if_else = True
                    if in_if:
                        has_nested_if = True
                    _walk(s.then_ops, True)
                    _walk(s.else_ops, True)
                elif isinstance(s, DynamicOp):
                    if s.name == "reset":
                        has_resets = True
                    elif s.name == "measure":
                        has_mcm = True

        _walk(program.operations, False)
        static_lowerable = not has_assign
        lossless_targets = ["openqasm3"]
        if not has_assign and not has_nested_if:
            lossless_targets.append("qiskit")
        if not has_assign and not has_if_else and not has_resets:
            lossless_targets.extend(["cirq", "pennylane"])
        return {
            "is_lossless_universal_compiler": False,
            "static_deferred_measurement_lowerable": static_lowerable,
            "has_classical_assignments": has_assign,
            "has_if_else": has_if_else,
            "has_nested_if": has_nested_if,
            "has_for_loops": has_loops,
            "has_resets": has_resets,
            "has_measurements": has_mcm,
            "lossless_targets": tuple(lossless_targets),
        }


__all__ = [
    "DynamicControlFlowLowerer",
    "DynamicLoweringReport",
    "DynamicOp",
    "ClassicalAssignOp",
    "DynamicProgramIR",
    "ForLoopBlock",
    "IfElseBlock",
]
