import ast
import math
import re
import threading
from numbers import Real

from ...errors import ConversionError, ValidationError, conversion_error
from ...ir.core import _require_circuit
from ...ir.parameters import Expression, Parameter, _postorder, expression, node, real
from ...runtime._dependencies import load_dependency as dependency


def is_autodiff_value(value):
    return getattr(value, "requires_grad", False) or "Tracer" in type(value).__name__


def numeric(value, location="parameter"):
    if is_autodiff_value(value):
        raise conversion_error(
            "AUTODIFF_GRAPH",
            "Conversion cannot preserve this gradient graph.",
            location,
            "Use native OpenQML layers or explicitly bind constants.",
        )
    try:
        if not isinstance(value, Real):
            if hasattr(value, "item"):
                value = value.item()
            elif not isinstance(value, (str, bytes, complex, bool)):
                value = float(value)
        return real(value)
    except (
        ValueError,
        TypeError,
        RuntimeError,
        OverflowError,
        ZeroDivisionError,
        ValidationError,
    ) as exc:
        raise conversion_error(
            "NONREAL_PARAMETER", "Expected a finite real scalar.", location
        ) from exc


def sympy_expression(value, location="parameter"):
    sympy = dependency("sympy", "symbolic")
    if isinstance(value, Real):
        return Expression(constant=numeric(value, location))
    if not isinstance(value, sympy.Expr):
        raise conversion_error(
            "SYMBOLIC_OPERATION", "Expected a real scalar or a SymPy expression.", location
        )
    functions = {
        sympy.sin: "sin",
        sympy.cos: "cos",
        sympy.tan: "tan",
        sympy.exp: "exp",
        sympy.log: "log",
    }
    values, active, pending = {}, {}, [(value, False)]
    while pending:
        current, ready = pending.pop()
        key = id(current)
        if key in values:
            continue
        if current.args and current.func not in {sympy.Add, sympy.Mul, sympy.Pow, *functions}:
            if not current.free_symbols:
                values[key] = Expression(constant=numeric(current, location))
                active[key] = False
                continue
            raise conversion_error(
                "SYMBOLIC_OPERATION",
                f"Unsupported real symbolic function {current.func}.",
                location,
            )
        if not ready and current.args:
            pending.append((current, True))
            pending.extend((arg, False) for arg in reversed(current.args))
            continue
        if isinstance(current, sympy.Symbol):
            result, has_symbols = expression(Parameter(str(current))), True
        else:
            has_symbols = any(active[id(arg)] for arg in current.args)
            if not has_symbols:
                result = Expression(constant=numeric(current, location))
            elif current.func in {sympy.Add, sympy.Mul}:
                parts = [values[id(arg)] for arg in current.args]
                if current.func is sympy.Add and all(part.is_affine for part in parts):
                    coefficients = {}
                    for part in parts:
                        for name, coefficient in part.terms:
                            coefficients.setdefault(name, []).append(coefficient)
                    result = Expression(
                        tuple((name, math.fsum(items)) for name, items in coefficients.items()),
                        math.fsum(part.constant for part in parts),
                    )
                    values[key], active[key] = result, has_symbols
                    continue
                while len(parts) > 1:
                    parts = [
                        parts[i] + parts[i + 1]
                        if current.func is sympy.Add
                        else parts[i] * parts[i + 1]
                        for i in range(0, len(parts) - 1, 2)
                    ] + (parts[-1:] if len(parts) % 2 else [])
                result = parts[0]
            elif current.func is sympy.Pow:
                result = values[id(current.args[0])] ** values[id(current.args[1])]
            elif current.func in functions:
                result = node(functions[current.func], values[id(current.args[0])])
            else:
                raise conversion_error(
                    "SYMBOLIC_OPERATION",
                    f"Unsupported real symbolic function {current.func}.",
                    location,
                )
        values[key], active[key] = result, has_symbols
    return values[id(value)]


def to_sympy(expr, *, real_symbols=True):
    sympy = dependency("sympy", "symbolic")
    assumptions = {"real": True} if real_symbols else {}
    values = {}
    for current in _postorder((expr,)):
        if current.op is None:
            result = sympy.Add(
                current.constant,
                *(c * sympy.Symbol(name, **assumptions) for name, c in current.terms),
            )
        else:
            args = [values[id(arg)] for arg in current.args]
            if current.op == "add":
                result = args[0] + args[1]
            elif current.op == "mul":
                result = args[0] * args[1]
            elif current.op == "div":
                result = args[0] / args[1]
            elif current.op == "pow":
                result = args[0] ** args[1]
            else:
                result = getattr(sympy, current.op)(args[0])
        values[id(current)] = result
    return values[id(expr)]


def reverse_local_basis(matrix):
    import numpy as np

    value = np.asarray(matrix, dtype=complex)
    width = int(np.log2(value.shape[0]))
    axes = tuple(reversed(range(width))) + tuple(reversed(range(width, 2 * width)))
    return value.reshape((2,) * (2 * width)).transpose(axes).reshape(value.shape)


def bound_for_export(circuit, bindings):
    _require_circuit(circuit)
    if bindings is not None:
        return circuit.bind(bindings)
    if circuit.global_phase._raw_constants or any(
        any(value._raw_constants for value in operation.params)
        or any(block.global_phase._raw_constants for block in operation.blocks)
        for _, operation in circuit.walk_operations()
    ):
        return circuit.bind({}, partial=True)
    return circuit


def check_matrix_width(width, limit, location):
    from ...ir._serialization import matrix_qubit_budget

    limit = matrix_qubit_budget(limit)
    if width > limit:
        raise conversion_error(
            "MATRIX_RESOURCE_LIMIT",
            f"Dense matrix fallback needs {width} qubits. The budget admits {limit}.",
            location,
            "Decompose into local gates or review memory and matrix width budgets.",
        )


_ANGLE_AST_LOCK = threading.Lock()
_ANGLE_EXPR_ZERO = expression(0)
_ANGLE_CONST_FLOAT = {"pi": math.pi, "tau": math.tau, "euler": math.e}
_ANGLE_CONSTS = {
    "0": _ANGLE_EXPR_ZERO,
    "0.0": _ANGLE_EXPR_ZERO,
    "pi": expression(math.pi),
    "tau": expression(math.tau),
    "euler": expression(math.e),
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
_ANGLE_SIMPLE_FLOAT_RE = re.compile(
    r"[+-]?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z",
    re.ASCII,
)
_ANGLE_PI_EXPR_RE = re.compile(
    r"([+-])?\s*(?:((?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)\s*\*\s*)?(pi|tau|euler)"
    r"(?:\s*/\s*((?:0|[1-9]\d*)(?:\.\d*)?|\.\d+))?\Z",
    re.ASCII,
)
_ANGLE_UNARY_OPS = (ast.UAdd, ast.USub)
_ANGLE_SUPPORTED_FUNCS = frozenset({"sin", "cos", "tan", "exp", "log", "sqrt"})


def parse_angle_expression(text, symbols, location):
    if len(text) > 16_384:
        raise conversion_error("EXPRESSION_LIMIT", "Angle expression is too long.", location)
    stripped = text.strip()
    const_expr = _ANGLE_CONSTS.get(stripped)
    if const_expr is not None:
        return const_expr
    if stripped in symbols:
        return expression(Parameter(stripped))
    if _ANGLE_SIMPLE_FLOAT_RE.match(stripped) is not None:
        try:
            val = float(stripped)
        except (ValueError, OverflowError) as exc:
            raise conversion_error(
                "ANGLE_EXPRESSION",
                f"Unsupported angle expression: {text!r}.",
                location,
                "Use supported real arithmetic/functions within expression budgets.",
            ) from exc
        if not math.isfinite(val):
            raise conversion_error(
                "ANGLE_EXPRESSION",
                f"Unsupported angle expression: {text!r}.",
                location,
                "Use supported real arithmetic/functions within expression budgets.",
            )
        return expression(val)
    pi_match = _ANGLE_PI_EXPR_RE.match(stripped)
    if pi_match is not None:
        sign, num_s, const_name, den_s = pi_match.groups()
        val = _ANGLE_CONST_FLOAT[const_name]
        if num_s is not None:
            num = float(num_s)
            if sign == "-":
                num = -num
            val = num * val
        elif sign == "-":
            val = -val
        if den_s is not None:
            den = float(den_s)
            if den == 0.0:
                raise conversion_error(
                    "ANGLE_EXPRESSION",
                    f"Unsupported angle expression: {text!r}.",
                    location,
                    "Use supported real arithmetic/functions within expression budgets.",
                )
            val = val / den
        if math.isfinite(val):
            return expression(val)
        raise conversion_error(
            "ANGLE_EXPRESSION",
            f"Unsupported angle expression: {text!r}.",
            location,
            "Use supported real arithmetic/functions within expression budgets.",
        )
    try:
        with _ANGLE_AST_LOCK:
            tree = ast.parse(stripped, mode="eval")
        pending, nodes = [(tree, 0)], 0
        while pending:
            part, depth = pending.pop()
            nodes += 1
            if nodes > 4096 or depth > 64:
                raise conversion_error(
                    "EXPRESSION_LIMIT", "Angle exceeds the 4096-node/64-level budget.", location
                )
            pending.extend((child, depth + 1) for child in ast.iter_child_nodes(part))

        def visit(part):
            if isinstance(part, ast.Constant) and type(part.value) in {int, float}:
                return expression(part.value)
            if isinstance(part, ast.Name):
                if part.id in _ANGLE_CONST_FLOAT:
                    return expression(_ANGLE_CONST_FLOAT[part.id])
                if part.id in symbols:
                    return expression(Parameter(part.id))
            if isinstance(part, ast.UnaryOp) and isinstance(part.op, _ANGLE_UNARY_OPS):
                value = visit(part.operand)
                return value if isinstance(part.op, ast.UAdd) else -value
            if isinstance(part, ast.BinOp):
                left, right = visit(part.left), visit(part.right)
                op = part.op
                if isinstance(op, ast.Add):
                    return left + right
                if isinstance(op, ast.Sub):
                    return left - right
                if isinstance(op, ast.Mult):
                    return left * right
                if isinstance(op, ast.Pow):
                    return left**right
                if isinstance(op, ast.Div):
                    return left / right
            if (
                isinstance(part, ast.Call)
                and isinstance(part.func, ast.Name)
                and len(part.args) == 1
                and not part.keywords
            ):
                func_id = part.func.id
                name = "log" if func_id == "ln" else func_id
                if name in _ANGLE_SUPPORTED_FUNCS:
                    return getattr(visit(part.args[0]), name)()
            raise ValueError("unsupported expression")

        return visit(tree.body)
    except ConversionError:
        raise
    except RecursionError as exc:
        raise conversion_error(
            "EXPRESSION_LIMIT", "Angle exceeds parser recursion limits.", location
        ) from exc
    except (
        SyntaxError,
        ValueError,
        TypeError,
        OverflowError,
        ZeroDivisionError,
        ValidationError,
    ) as exc:
        raise conversion_error(
            "ANGLE_EXPRESSION",
            f"Unsupported angle expression: {text!r}.",
            location,
            "Use supported real arithmetic/functions within expression budgets.",
        ) from exc
