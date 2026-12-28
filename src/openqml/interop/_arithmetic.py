"""Non-recursive, restricted real arithmetic shared by the QASM frontends."""

import ast
import math
import operator
import re

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import ValidationError

_DIGITS = r"[0-9](?:_?[0-9])*"
_NUMBER = re.compile(
    rf"(?:0[xX](?:_?[0-9a-fA-F])+|0[bB](?:_?[01])+|0[oO](?:_?[0-7])+|"
    rf"(?:{_DIGITS}(?:\.(?:{_DIGITS})?)?|\.{_DIGITS})(?:[eE][+-]?{_DIGITS})?)"
)
_SPACE = re.compile(r"\s*")
_BINARY = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
}
_PRIORITY = {"+": 1, "-": 1, "*": 2, "/": 2, "//": 2, "%": 2, "u+": 3, "u-": 3, "**": 4}
_UNARY = {"u+": lambda value: value, "u-": operator.neg}
REAL_OPERATORS = frozenset({"+", "-", "*", "/", "**"})


class ExpressionLimit(ValidationError):
    """An expression exceeds the available parsing workspace."""


def expression_budget():
    return resolve_memory_budget_bytes()


def check_expression_source(text):
    budget = expression_budget()
    if len(text) > budget or len(text.encode("utf-8")) > budget:
        raise ExpressionLimit("Arithmetic expression exceeds the available memory budget.")
    return budget


def _tokens(text):
    pos = 0
    while pos < len(text):
        pos = _SPACE.match(text, pos).end()
        if pos == len(text):
            break
        c = text[pos]
        if c.isidentifier():
            end = pos + 1
            while end < len(text) and ("a" + text[end]).isidentifier():
                end += 1
            yield "name", text[pos:end]
            pos = end
            continue
        number = _NUMBER.match(text, pos)
        if number is not None:
            yield "number", number.group()
            pos = number.end()
            continue
        op = text[pos : pos + 2]
        if op in {"**", "//"}:
            yield "operator", op
            pos += 2
        elif c in "+-*/%()":
            yield "operator", c
            pos += 1
        else:
            raise ValidationError(f"Unsupported arithmetic token {c!r}.")
    yield "end", ""


def parse_arithmetic(text, *, literal, identifier, unary, binary, functions):
    """Parse a single arithmetic expression with an explicit operator stack.

    Only permitted scalar literals, names, operators and single-argument
    functions are accepted. Python's parser nesting and recursion limits do
    not apply; neither arbitrary calls nor attribute access are admitted.
    """
    budget = check_expression_source(text)
    tokens = iter(_tokens(text))
    values, operators = [], []
    expecting_value = True
    count = 0

    def apply():
        op = operators.pop()
        if isinstance(op, tuple):
            values[-1] = functions[op[1]](values[-1])
        elif op in _UNARY:
            values[-1] = unary[op](values[-1])
        else:
            right = values.pop()
            values[-1] = binary[op](values[-1], right)

    current = next(tokens)
    try:
        while current[0] != "end":
            count += 1
            if count * 256 > budget:
                raise ExpressionLimit("Arithmetic expression exceeds the parsing workspace.")
            kind, token = current
            following = next(tokens)
            if expecting_value:
                if kind == "number":
                    # literal_eval is applied only to one lexed numeric token.
                    number = ast.literal_eval(token)
                    if type(number) not in {int, float}:
                        raise ValidationError("Only real numeric literals are supported.")
                    values.append(literal(number))
                    expecting_value = False
                elif kind == "name":
                    if following == ("operator", "("):
                        if token not in functions:
                            raise ValidationError(f"Unsupported arithmetic function {token!r}.")
                        operators.append(("function", token))
                        operators.append("(")
                        following = next(tokens)
                        count += 1
                    else:
                        values.append(identifier(token))
                        expecting_value = False
                elif token in {"+", "-"}:
                    operators.append("u" + token)
                elif token == "(":
                    operators.append(token)
                else:
                    raise ValidationError("Expected an arithmetic operand.")
            elif kind == "operator" and token in binary:
                while (
                    operators
                    and operators[-1] in _PRIORITY
                    and (
                        _PRIORITY[operators[-1]] > _PRIORITY[token]
                        or (_PRIORITY[operators[-1]] == _PRIORITY[token] and token != "**")
                    )
                ):
                    apply()
                operators.append(token)
                expecting_value = True
            elif kind == "operator" and token == ")":
                while operators and operators[-1] != "(":
                    apply()
                if not operators:
                    raise ValidationError("Unmatched closing parenthesis.")
                operators.pop()
                if operators and isinstance(operators[-1], tuple):
                    apply()
            else:
                raise ValidationError("Expected an arithmetic operator.")
            current = following
        if expecting_value:
            raise ValidationError("Missing arithmetic operand.")
        while operators:
            if operators[-1] == "(" or isinstance(operators[-1], tuple):
                raise ValidationError("Unclosed arithmetic parenthesis.")
            apply()
        if len(values) != 1:
            raise ValidationError("Invalid arithmetic expression.")
        return values[0]
    except ValidationError:
        raise
    except (
        SyntaxError,
        ValueError,
        TypeError,
        OverflowError,
        ZeroDivisionError,
        IndexError,
    ) as exc:
        raise ValidationError("Invalid real arithmetic expression.") from exc


def numeric_expression(
    text, env, constants, functions, *, operators=REAL_OPERATORS, allow_unknown=False
):
    def finite(value):
        if isinstance(value, (bool, complex)):
            raise ValidationError("Expected a finite real number.")
        result = float(value)
        if not math.isfinite(result):
            raise ValidationError("Arithmetic expression produced a non-finite value.")
        return result

    def name(value):
        if value in env:
            return finite(env[value])
        if value in constants:
            return finite(constants[value])
        if allow_unknown:
            return None
        raise ValidationError(f"Unknown arithmetic identifier {value!r}.")

    def wrap(fn):
        def evaluate(*args):
            if any(arg is None for arg in args):
                return None
            return finite(fn(*args))

        return evaluate

    return parse_arithmetic(
        text,
        literal=finite,
        identifier=name,
        unary={op: wrap(fn) for op, fn in _UNARY.items()},
        binary={op: wrap(_BINARY[op]) for op in operators},
        functions={key: wrap(fn) for key, fn in functions.items()},
    )
