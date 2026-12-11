"""Serializable real expression graphs with native tensor evaluation and symbolic derivatives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any

import numpy as np

from ..errors import ValidationError, _as_tuple, _require_choice, _require_mapping


def real(value: Any) -> float:
    try:
        valid = not isinstance(value, bool) and isinstance(value, Real) and isfinite(float(value))
    except (ValueError, OverflowError, TypeError):
        valid = False
    if not valid:
        raise ValidationError(f"Expected a finite real scalar, got {value!r}.")
    return float(value)


def parameter_name(name):
    if not isinstance(name, str) or not name or any(ord(c) < 32 for c in name):
        raise ValidationError("Parameter names must be nonempty text without control characters.")
    return name


def _namespace(value):
    from ..compute.kernel import _array_backend

    backend = _array_backend(value)
    if backend == "torch":
        import torch

        return torch
    if backend == "jax":
        import jax.numpy as jnp

        return jnp
    return np


_SCALAR_FAST_TYPES = (float, int, np.float64, np.float32, np.int64, np.int32)
_NUMPY_OR_SCALAR_TYPES = (float, int, np.float64, np.float32, np.int64, np.int32, np.ndarray)


def _checked(value):
    t = type(value)
    if t is float or t is int:
        try:
            finite = isfinite(value)
        except (OverflowError, ValueError) as exc:
            raise ValidationError("Parameter expression exceeds finite real precision.") from exc
        if not finite:
            raise ValidationError("Parameter expression is undefined over finite real values.")
        return value
    if t is np.float64 or t is np.float32:
        if not isfinite(float(value)):
            raise ValidationError("Parameter expression is undefined over finite real values.")
        return value
    if t is np.int64 or t is np.int32:
        return value
    if (
        t is bool
        or t is complex
        or t is str
        or t is bytes
        or isinstance(value, (bool, complex, str, bytes))
    ):
        raise ValidationError("Parameter expressions require real numeric scalars or arrays.")
    if t is np.ndarray:
        kind = value.dtype.kind
        if kind not in "iuf":
            raise ValidationError("Parameter expressions require real numeric scalars or arrays.")
        if kind == "f":
            if value.ndim == 0:
                if not isfinite(float(value.item())):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
            elif not bool(np.isfinite(value).all()):
                raise ValidationError("Parameter expression is undefined over finite real values.")
        return value
    if isinstance(value, np.floating):
        if not isfinite(float(value)):
            raise ValidationError("Parameter expression is undefined over finite real values.")
        return value
    if isinstance(value, np.integer):
        return value
    if isinstance(value, np.generic):
        raise ValidationError("Parameter expressions require real numeric scalars or arrays.")
    if isinstance(value, Real):
        real(value)
        return value
    from ..compute.kernel import _array_backend, _jax_tracing, _torch_capturing

    backend = _array_backend(value)
    if backend == "torch":
        xp = _namespace(value)
        # Dynamo 2.2 cannot trace Tensor.is_complex() returning a Python bool.
        # Direct dtype comparisons are static guards, including under torch.func.
        if value.dtype not in (xp.bool, xp.complex32, xp.complex64, xp.complex128):
            if not _torch_capturing(value) and not bool(xp.isfinite(value).all()):
                raise ValidationError("Parameter expression is undefined over finite real values.")
            return value
    elif backend == "jax":
        xp = _namespace(value)
        if xp.issubdtype(value.dtype, xp.floating) or xp.issubdtype(value.dtype, xp.integer):
            if not _jax_tracing() and not bool(xp.isfinite(value).all()):
                raise ValidationError("Parameter expression is undefined over finite real values.")
            return value
    raise ValidationError("Parameter expressions require real numeric scalars or arrays.")


def _broadcast_operands(left, right):
    # Operands have already passed _checked. Scalars broadcast to every shape;
    # every other admitted value is an array. Avoid hasattr on native tensors,
    # which breaks fullgraph capture in older Dynamo versions.
    if (
        type(left) in _SCALAR_FAST_TYPES
        or type(right) in _SCALAR_FAST_TYPES
        or isinstance(left, (Real, np.generic))
        or isinstance(right, (Real, np.generic))
    ):
        return
    from ..compute.kernel import _broadcast_shape

    _broadcast_shape((tuple(left.shape), tuple(right.shape)))


_ARITY = {
    "add": 2,
    "mul": 2,
    "div": 2,
    "pow": 2,
    "sin": 1,
    "cos": 1,
    "tan": 1,
    "exp": 1,
    "log": 1,
    "sqrt": 1,
}


def _constant(value):
    # Older pickled expressions do not contain this derived constant flag.
    cached = getattr(value, "_parameter_free", None)
    return not value.parameters if cached is None else cached


def _postorder(roots, known=()):
    """Visit each immutable node once, without recursive hashing or tree expansion."""
    seen, pending = set(), [(value, False) for value in reversed(roots)]
    while pending:
        value, ready = pending.pop()
        identity = id(value)
        if identity in seen or identity in known:
            continue
        if ready or value.op is None:
            seen.add(identity)
            yield value
        else:
            pending.append((value, True))
            pending.extend((arg, False) for arg in reversed(value.args))


def _tree_profile(value, profile=None):
    """Bound expanded interchange trees while visiting each shared node once."""
    profile = {} if profile is None else profile
    for current in _postorder((value,), profile):
        children = [profile[id(arg)] for arg in current.args]
        count = 1 + len(current.terms) + sum(child[0] for child in children)
        depth = 1 + max((child[1] for child in children), default=-1)
        if count > 4096 or depth > 64:
            raise ValidationError("Serialized expression exceeds its 4096-node/64-level budget.")
        profile[id(current)] = (count, depth)
    return profile[id(value)]


def _native_scalar(value, like):
    if type(like) in _NUMPY_OR_SCALAR_TYPES or not isinstance(value, (int, float, np.generic)):
        return value
    from ..compute.kernel import _array_backend

    if _array_backend(like) == "torch":
        xp = _namespace(like)
        if like.dtype in (xp.float32, xp.float64):
            return xp.as_tensor(value, dtype=like.dtype, device=like.device)
    return value


class _ParameterColumns(dict):
    """Finite occurrence columns already checked before device transfer."""


def _leaf_value(value, bindings):
    terms = value.terms
    if not terms:
        return value.constant
    if len(terms) == 1 and value.constant == 0.0:
        name, coefficient = terms[0]
        if name not in bindings:
            raise ValidationError(f"Missing parameter binding: {name}.")
        if type(bindings) is _ParameterColumns and coefficient == 1.0:
            return bindings[name]
        bound = _checked(bindings[name])
        if coefficient == 1.0:
            return bound
        tb = type(bound)
        if tb is float or tb is int or tb is np.float64 or tb is np.float32:
            res = coefficient * bound
            if not isfinite(float(res)):
                raise ValidationError("Parameter expression is undefined over finite real values.")
            return res
        try:
            return _checked(_native_scalar(coefficient, bound) * bound)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(
                f"Parameter binding {name!r} cannot be evaluated as broadcastable real values."
            ) from exc
    result = None if value.constant == 0.0 else value.constant
    for name, coefficient in terms:
        if name not in bindings:
            raise ValidationError(f"Missing parameter binding: {name}.")
        bound = _checked(bindings[name])
        if result is not None:
            _broadcast_operands(result, bound)
        try:
            term = bound if coefficient == 1.0 else _native_scalar(coefficient, bound) * bound
            result = term if result is None else _native_scalar(result, term) + term
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(
                f"Parameter binding {name!r} cannot be evaluated as broadcastable real values."
            ) from exc
    return _checked(result)


def _apply(op, args):
    if len(args) == 2:
        _broadcast_operands(*args)
        if op != "pow":
            args = _native_scalar(args[0], args[1]), _native_scalar(args[1], args[0])
    try:
        if op == "add":
            result = args[0] + args[1]
        elif op == "mul":
            result = args[0] * args[1]
        elif op == "div":
            num, denom = args
            if (
                isinstance(num, (np.ndarray, np.generic))
                or isinstance(denom, (np.ndarray, np.generic))
            ) and isinstance(denom, (np.ndarray, np.generic, Real)):
                if np.any(denom == 0):
                    raise ZeroDivisionError("Division by zero in parameter expression.")
            result = num / denom
        elif op == "pow":
            base, exponent = args
            if (
                isinstance(base, (np.ndarray, np.integer))
                and base.dtype.kind in "iu"
                and (isinstance(exponent, (np.ndarray, np.integer, int)) and np.any(exponent < 0))
            ):
                base = base.astype(float)
            result = base**exponent
        else:
            result = getattr(_namespace(args[0]), op)(args[0])
    except (TypeError, ZeroDivisionError, OverflowError, ValueError) as exc:
        raise ValidationError("Parameter expression is undefined over real values.") from exc
    return _checked(result)


def _evaluate_graph(value, bindings):
    nodes, uses = tuple(_postorder((value,))), {}
    for node in nodes:
        for arg in node.args:
            uses[id(arg)] = uses.get(id(arg), 0) + 1
    values = {}
    for node in nodes:
        values[id(node)] = (
            _leaf_value(node, bindings)
            if node.op is None
            else _apply(node.op, tuple(values[id(arg)] for arg in node.args))
        )
        for arg in node.args:
            key = id(arg)
            uses[key] -= 1
            if not uses[key]:
                del values[key]
    return values[id(value)]


def _evaluate(value, bindings):
    # Unary chains need neither graph indexing nor reference counts. A binary
    # tail still uses the shared evaluator, keeping arbitrarily deep paths flat.
    chain = []
    while value.op is not None and len(value.args) == 1:
        chain.append(value.op)
        value = value.args[0]
    result = _leaf_value(value, bindings) if value.op is None else _evaluate_graph(value, bindings)
    for op in reversed(chain):
        result = _apply(op, (result,))
    return result


def _rewrite_expression(value, mapping, *, substitute=False, memo=None):
    """Share rewrites across a circuit forest; replacement graphs remain simultaneous."""
    memo = {} if memo is None else memo
    if (existing := memo.get(id(value))) is not None:
        return existing
    for current in _postorder((value,), memo):
        if current.op is not None:
            args = tuple(memo[id(arg)] for arg in current.args)
            result = (
                current
                if not _constant(current)
                and all(a is b for a, b in zip(args, current.args, strict=True))
                else node(current.op, *args)
            )
        elif not any(name in mapping for name, _ in current.terms):
            result = current
        elif substitute:
            result = expression(current.constant)
            for name, coefficient in current.terms:
                result += coefficient * expression(mapping.get(name, Parameter(name)))
        else:
            result = Expression(
                tuple((k, v) for k, v in current.terms if k not in mapping),
                current.constant
                + sum(v * real(mapping[k]) for k, v in current.terms if k in mapping),
            )
        if current.op is None and result == current:
            result = current
        memo[id(current)] = result
    return memo[id(value)]


def _differentiate(value, name):
    derivatives, active = {}, {}
    for current in _postorder((value,)):
        key = id(current)
        if current.op is None:
            coefficient = dict(current.terms).get(name, 0)
            active[key], derivatives[key] = bool(coefficient), expression(coefficient)
            continue
        active[key] = any(active[id(arg)] for arg in current.args)
        if not active[key]:
            derivatives[key] = expression(0)
            continue
        a, da = current.args[0], derivatives[id(current.args[0])]
        if current.op == "sin":
            result = a.cos() * da
        elif current.op == "cos":
            result = -a.sin() * da
        elif current.op == "tan":
            result = da / a.cos() ** 2
        elif current.op == "exp":
            result = a.exp() * da
        elif current.op == "log":
            result = da / a
        elif current.op == "sqrt":
            result = da / (2 * a.sqrt())
        else:
            b, db = current.args[1], derivatives[id(current.args[1])]
            if current.op == "add":
                result = da + db
            elif current.op == "mul":
                result = da * b + a * db
            elif current.op == "div":
                result = (da * b - a * db) / b**2
            else:
                db_val = (
                    (db.constant if db.is_affine else db.evaluate({})) if _constant(db) else None
                )
                b_val = (b.constant if b.is_affine else b.evaluate({})) if _constant(b) else None
                a_val = (a.constant if a.is_affine else a.evaluate({})) if _constant(a) else None
                da_val = (
                    (da.constant if da.is_affine else da.evaluate({})) if _constant(da) else None
                )
                if db_val == 0:
                    if b_val == 0:
                        result = expression(0)
                    elif b_val == 1:
                        result = da
                    else:
                        result = b * a ** (b - 1) * da
                elif a_val == 0:
                    result = current * 0
                elif da_val == 0:
                    result = current * db * a.log()
                else:
                    result = current * (db * a.log() + b * da / a)
        derivatives[key] = result
    return derivatives[id(value)]


@dataclass(frozen=True, eq=False)
class Expression:
    """Canonical affine terms and shared nonlinear graphs with native tensor evaluation.

    Evaluation, differentiation and rewrites visit each reachable node once.
    Evaluation releases temporary values after their final graph use. Numeric
    values and autodiff graphs are never cached between calls.
    """

    terms: tuple[tuple[str, float], ...] = ()
    constant: float = 0.0
    op: str | None = None
    args: tuple[Expression, ...] = ()

    def __repr__(self) -> str:
        if self.op is None:
            return f"Expression(terms={self.terms!r}, constant={self.constant!r}, op=None, args=())"
        rendered: dict[int, str] = {}
        for current in _postorder((self,)):
            if current.op is None:
                rendered[id(current)] = (
                    f"Expression(terms={current.terms!r}, constant={current.constant!r}, "
                    f"op=None, args=())"
                )
            else:
                arg_str = ", ".join(rendered[id(a)] for a in current.args)
                if len(current.args) == 1:
                    arg_str += ","
                rendered[id(current)] = (
                    f"Expression(terms={current.terms!r}, constant={current.constant!r}, "
                    f"op={current.op!r}, args=({arg_str}))"
                )
        return rendered[id(self)]

    def __post_init__(self):
        if self.op is not None:
            _require_choice(self.op, _ARITY, "Expression op")
        args = (
            self.args if isinstance(self.args, tuple) else _as_tuple(self.args, "Expression args")
        )
        terms = (
            self.terms
            if isinstance(self.terms, tuple)
            else _as_tuple(self.terms, "Expression terms")
        )
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "constant", real(self.constant))
        if self.op is not None:
            if len(args) != _ARITY[self.op]:
                raise ValidationError("Unknown expression node or invalid arity.")
            if terms or self.constant != 0:
                raise ValidationError("A nonlinear node cannot also contain affine terms.")
            object.__setattr__(self, "args", tuple(expression(v) for v in self.args))
            object.__setattr__(self, "_parameter_free", all(_constant(v) for v in self.args))
            object.__setattr__(
                self,
                "_raw_constants",
                self._parameter_free or any(v._raw_constants for v in self.args),
            )
            if self._parameter_free:
                real(self.evaluate({}))
            return
        if self.args:
            raise ValidationError("Affine expressions cannot contain graph arguments.")
        combined = {}
        for term in terms:
            pair = term if isinstance(term, tuple) else _as_tuple(term, "Expression term")
            if len(pair) != 2:
                raise ValidationError(
                    "Expression terms require (parameter name, coefficient) pairs."
                )
            name, coefficient = pair
            name, coefficient = parameter_name(name), real(coefficient)
            combined[name] = combined.get(name, 0) + coefficient
        object.__setattr__(
            self, "terms", tuple((k, real(v)) for k, v in sorted(combined.items()) if v)
        )
        object.__setattr__(self, "_parameter_free", not self.terms)
        object.__setattr__(self, "_raw_constants", False)

    def __eq__(self, other):
        if other.__class__ is not self.__class__:
            return NotImplemented
        if self is other:
            return True
        if (
            self.terms != other.terms
            or self.constant != other.constant
            or self.op != other.op
            or len(self.args) != len(other.args)
        ):
            return False
        if self.op is None:
            return True
        pending, seen = [(self, other)], set()
        while pending:
            left, right = pending.pop()
            key = id(left), id(right)
            if left is right or key in seen:
                continue
            if (
                left.__class__ is not right.__class__
                or left.terms != right.terms
                or left.constant != right.constant
                or left.op != right.op
                or len(left.args) != len(right.args)
            ):
                return False
            seen.add(key)
            pending.extend(zip(left.args, right.args, strict=True))
        return True

    def __hash__(self):
        if self.op is None:
            return hash((self.terms, self.constant, self.op, ()))
        hashes = {}
        for value in _postorder((self,)):
            hashes[id(value)] = hash(
                (value.terms, value.constant, value.op, tuple(hashes[id(a)] for a in value.args))
            )
        return hashes[id(self)]

    @property
    def parameters(self):
        if self.op is None:
            return frozenset(k for k, _ in self.terms)
        names, seen, pending = set(), set(), [self]
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if value.op is None:
                names.update(k for k, _ in value.terms)
            else:
                pending.extend(value.args)
        return frozenset(names)

    @property
    def is_affine(self):
        return self.op is None

    def evaluate(self, bindings: Mapping[str, Any]):
        if type(bindings) is not dict and type(bindings) is not _ParameterColumns:
            _require_mapping(bindings)
        if self.op is None:
            return _leaf_value(self, bindings)
        if all(arg.op is None for arg in self.args):
            first = _leaf_value(self.args[0], bindings)
            args = (first,)
            if len(self.args) == 2:
                second = (
                    first if self.args[1] is self.args[0] else _leaf_value(self.args[1], bindings)
                )
                args = first, second
            return _apply(self.op, args)
        return _evaluate(self, bindings)

    def bind(self, bindings):
        _require_mapping(bindings)
        return _rewrite_expression(self, {parameter_name(k): real(v) for k, v in bindings.items()})

    def derivative(self, name):
        return _differentiate(self, parameter_name(name))

    def substitute(self, mapping):
        _require_mapping(mapping, "substitutions")
        values = {parameter_name(k): expression(v) for k, v in mapping.items()}
        return _rewrite_expression(self, values, substitute=True)

    def to_dict(self):
        _tree_profile(self)

        def encode(value):
            if value.op is None:
                return {"constant": value.constant, "terms": dict(value.terms)}
            return {"op": value.op, "args": [encode(arg) for arg in value.args]}

        return encode(self)

    @classmethod
    def from_dict(cls, data):
        from ._serialization import check_expression_payload

        check_expression_payload(data)

        def decode(value):
            if not isinstance(value, dict):
                raise ValidationError("Expression must be an object.")
            if set(value) == {"constant", "terms"} and isinstance(value["terms"], dict):
                return cls(tuple(value["terms"].items()), value["constant"])
            if set(value) == {"op", "args"} and isinstance(value["args"], list):
                return node(value["op"], *(decode(v) for v in value["args"]))
            raise ValidationError("Invalid expression fields.")

        return decode(data)

    def __add__(self, other):
        other = expression(other)
        if self.is_affine and other.is_affine:
            return Expression(self.terms + other.terms, self.constant + other.constant)
        return node("add", self, other)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = expression(other)
        return expression(0) if self.is_affine and self == other else self + -other

    def __rsub__(self, other):
        return expression(other) - self

    def __mul__(self, other):
        other = expression(other)
        if self.is_affine and other.is_affine and (not self.terms or not other.terms):
            if other.terms:
                return other * self.constant
            return Expression(
                tuple((k, v * other.constant) for k, v in self.terms),
                self.constant * other.constant,
            )
        return node("mul", self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = expression(other)
        if _constant(other):
            value = real(other.evaluate({}))
            if value == 0:
                raise ValidationError("Division by zero.")
            reciprocal = 1 / value
            if isfinite(reciprocal):
                return self * reciprocal
        return node("div", self, other)

    def __rtruediv__(self, other):
        return expression(other) / self

    def __pow__(self, other):
        return node("pow", self, expression(other))

    def __rpow__(self, other):
        return node("pow", expression(other), self)

    def sin(self):
        return node("sin", self)

    def cos(self):
        return node("cos", self)

    def tan(self):
        return node("tan", self)

    def exp(self):
        return node("exp", self)

    def log(self):
        return node("log", self)

    def sqrt(self):
        return node("sqrt", self)


def node(op, *args):
    _require_choice(op, _ARITY, "Expression op")
    if len(args) != _ARITY[op]:
        raise ValidationError("Unknown expression node or invalid arity.")
    args = tuple(expression(arg) for arg in args)
    if op == "div" and _constant(args[1]) and args[1].evaluate({}) == 0:
        raise ValidationError("Division by zero.")
    if all(_constant(arg) for arg in args):
        return expression(Expression(op=op, args=args).evaluate({}))
    if op == "add":
        if args[0] == expression(0):
            return args[1]
        if args[1] == expression(0):
            return args[0]
    if op == "mul":
        if expression(0) in args and all(arg.is_affine for arg in args):
            return expression(0)
        if args[0] == expression(1):
            return args[1]
        if args[1] == expression(1):
            return args[0]
    if op == "pow":
        if args[1] == expression(0) and args[0].is_affine:
            return expression(1)
        if args[1] == expression(1):
            return args[0]
    return Expression(op=op, args=args)


@dataclass(frozen=True)
class Parameter:
    name: str

    def __post_init__(self):
        parameter_name(self.name)

    def __add__(self, other):
        return expression(self) + other

    __radd__ = __add__

    def __neg__(self):
        return -expression(self)

    def __sub__(self, other):
        return expression(self) - other

    def __rsub__(self, other):
        return expression(other) - self

    def __mul__(self, other):
        return expression(self) * other

    __rmul__ = __mul__

    def __truediv__(self, other):
        return expression(self) / other

    def __rtruediv__(self, other):
        return expression(other) / self

    def __pow__(self, other):
        return expression(self) ** other

    def __rpow__(self, other):
        return expression(other) ** expression(self)

    def sin(self):
        return expression(self).sin()

    def cos(self):
        return expression(self).cos()

    def tan(self):
        return expression(self).tan()

    def exp(self):
        return expression(self).exp()

    def log(self):
        return expression(self).log()

    def sqrt(self):
        return expression(self).sqrt()


def expression(value):
    if isinstance(value, Expression):
        return value
    if isinstance(value, Parameter):
        return Expression(((value.name, 1.0),))
    return Expression(constant=real(value))
