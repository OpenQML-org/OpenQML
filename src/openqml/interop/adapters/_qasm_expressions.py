"""Parse unsigned OpenQASM expressions directly into the shared bit-vector compiler."""

import operator
import re

from ...errors import conversion_error
from .._qasm import _DECIMAL, _UNSIGNED_LITERAL, decimal_integer, unsigned_literal
from ._classical_predicate import _BitVectors

_TOKEN = re.compile(rf"{_UNSIGNED_LITERAL}|[A-Za-z_]\w*|<<|>>|<=|>=|==|!=|&&|\|\||\S", re.ASCII)
_PRECEDENCE = {
    "||": 1,
    "&&": 2,
    "|": 3,
    "^": 4,
    "&": 5,
    "==": 6,
    "!=": 6,
    "<": 7,
    ">": 7,
    "<=": 7,
    ">=": 7,
    "<<": 8,
    ">>": 8,
    "+": 9,
    "-": 9,
    "*": 10,
    "/": 10,
}
_COMPARISON = {"==", "!=", "<", ">", "<=", ">="}
_BITWISE = {"&": "and", "^": "xor", "|": "or"}
_ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.floordiv}
_LITERALS = {**_ARITHMETIC, "&": operator.and_, "^": operator.xor, "|": operator.or_}


def unsigned_bits(value, width=None):
    if width is None:
        width = max(1, value.bit_length())
    return tuple((value >> i) & 1 for i in range(width))


class _Parser:
    def __init__(self, text, registers, bdd, known_zero):
        self.tokens = (match[0] for match in _TOKEN.finditer(text))
        self.token = next(self.tokens, "")
        self.registers = registers
        self.bdd = bdd
        self.vectors = _BitVectors(bdd)
        self.known_zero = known_zero

    def bit(self, wire):
        return 0 if wire in self.known_zero else self.bdd.node(wire, 0, 1)

    def fail(self, message, code="UNSUPPORTED_STATEMENT"):
        raise conversion_error(code, message, self.bdd.location)

    def take(self, expected=None):
        current = self.token
        if expected is not None and current != expected:
            self.fail(f"Expected {expected!r} in a classical expression.")
        self.bdd.charge()
        self.token = next(self.tokens, "")
        return current

    def constant(self, value):
        self.bdd.charge(max(1, value.bit_length()))
        return unsigned_bits(value), value

    def primary(self, depth):
        token = self.take()
        if token == "(":
            result = self.expression(depth=depth + 1)
            self.take(")")
            return result
        if token in {"!", "~"}:
            bits, literal = self.expression(11, depth + 1)
            if token == "!":
                return (self.bdd.apply("xor", self.bdd.truth(bits), 1),), None
            if literal is not None:
                self.fail("Bitwise negation needs an explicit unsigned width.")
            return tuple(self.bdd.apply("xor", bit, 1) for bit in bits), None
        if token in {"true", "false"}:
            return (int(token == "true"),), None
        if re.fullmatch(_UNSIGNED_LITERAL, token):
            return self.constant(unsigned_literal(token, self.bdd.location))
        if token in {"uint", "bool"}:
            width = 32
            if token == "uint" and self.token == "[":
                self.take("[")
                size = self.take()
                if not re.fullmatch(_DECIMAL, size):
                    self.fail("An unsigned cast requires a literal width.")
                width = decimal_integer(size, self.bdd.location)
                self.take("]")
            self.take("(")
            bits, _ = self.expression(depth=depth + 1)
            self.take(")")
            if token == "bool":
                return (self.bdd.truth(bits),), None
            if not width:
                self.fail("An unsigned cast needs positive width.", "REGISTER_REFERENCE")
            self.bdd.charge(width)
            return bits[:width] + (0,) * max(0, width - len(bits)), None
        if token not in self.registers:
            self.fail(f"Unknown classical operand {token!r}.", "REGISTER_REFERENCE")
        start, width = self.registers[token]
        if self.token == "[":
            self.take("[")
            index, literal = self.expression(depth=depth + 1)
            self.take("]")
            if literal is not None:
                if literal >= width:
                    self.fail("Classical bit is outside the register.", "REGISTER_BOUNDS")
                return (self.bit(start + literal),), None
        else:
            index = None
        self.bdd.charge(width)
        bits = tuple(self.bit(start + i) for i in range(width))
        if index is not None:
            return self.vectors.shift(bits, index, index=True)[:1], None
        return bits, None

    def expression(self, minimum=1, depth=0):
        if depth >= 64:
            self.fail("Classical expression nesting exceeds 64 levels.", "EXPRESSION_LIMIT")
        left, literal = self.primary(depth)
        while (precedence := _PRECEDENCE.get(self.token, 0)) >= minimum:
            op = self.take()
            if op in {"&&", "||"}:
                condition = self.bdd.truth(left)
                reachable = self.bdd.reachable
                needed = condition if op == "&&" else self.bdd.apply("xor", condition, 1)
                self.bdd.reachable = self.bdd.apply("and", reachable, needed)
                right, _ = self.expression(precedence + 1, depth + 1)
                self.bdd.reachable = reachable
                logic = "and" if op == "&&" else "or"
                left, literal = (self.bdd.apply(logic, condition, self.bdd.truth(right)),), None
            else:
                right, other = self.expression(precedence + 1, depth + 1)
                left, literal = self.binary(op, left, right, literal, other)
        return left, literal

    def binary(self, op, left, right, literal, other):
        if op in _COMPARISON:
            return (self.vectors.compare(op, left, right),), None
        if op in {"<<", ">>"}:
            if literal is not None:
                self.fail("A shift needs an explicit unsigned width on its left operand.")
            return self.vectors.shift(left, right, left=op == "<<", checked=False), None
        if op in _LITERALS and literal is not None and other is not None:
            if op == "/" and other == 0:
                if not self.bdd.reachable:
                    return self.constant(0)
                self.fail("Integer divisors must be nonzero.", "CLASSICAL_DIVISOR_DOMAIN")
            value = _LITERALS[op](literal, other)
            if value < 0:
                self.fail("Negative results require a signed expression.")
            return self.constant(value)
        if len(left) != len(right) and (
            (literal is None and other is None)
            or (literal is not None and len(left) > len(right))
            or (other is not None and len(right) > len(left))
        ):
            self.fail("Unsigned operands need matching widths.", "CLASSICAL_OPERAND_WIDTH")
        width = max(len(left), len(right))
        left = left + (0,) * (width - len(left))
        right = right + (0,) * (width - len(right))
        if op in _BITWISE:
            return tuple(
                self.bdd.apply(_BITWISE[op], a, b) for a, b in zip(left, right, strict=True)
            ), None
        if op == "*":
            return self.vectors.multiply(left, right), None
        if op == "/":
            return self.vectors.divide(left, right), None
        return self.vectors.add(left, right, subtract=op == "-"), None


def expression_bits(text, registers, bdd, *, known_zero=frozenset()):
    parser = _Parser(text, registers, bdd, known_zero)
    bits, _ = parser.expression()
    if parser.token:
        parser.fail(f"Unexpected {parser.token!r} in a classical expression.")
    return bits
