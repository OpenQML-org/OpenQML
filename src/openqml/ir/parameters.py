"""Serializable real expression graphs with native tensor evaluation and symbolic derivatives."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Any

import numpy as np

from ..errors import ValidationError, _as_tuple, _require_choice, _require_mapping

_EMPTY_FROZENSET: frozenset[str] = frozenset()

_OP_CONST = 0
_OP_PARAM = 1
_OP_SCALED_PARAM = 2
_OP_AFFINE = 3
_OP_SIN = 4
_OP_COS = 5
_OP_TAN = 6
_OP_EXP = 7
_OP_LOG = 8
_OP_SQRT = 9
_OP_ADD = 10
_OP_MUL = 11
_OP_DIV = 12
_OP_POW = 13

_NAME_TO_OPCODE = {
    "sin": _OP_SIN,
    "cos": _OP_COS,
    "tan": _OP_TAN,
    "exp": _OP_EXP,
    "log": _OP_LOG,
    "sqrt": _OP_SQRT,
    "add": _OP_ADD,
    "mul": _OP_MUL,
    "div": _OP_DIV,
    "pow": _OP_POW,
}

_OPCODE_TO_NAME = {v: k for k, v in _NAME_TO_OPCODE.items()}


def real(value: Any) -> float:
    t = type(value)
    if t is float:
        if isfinite(value):
            return value
        raise ValidationError(f"Expected a finite real scalar, got {value!r}.")
    if t is int:
        try:
            f = float(value)
        except OverflowError as exc:
            raise ValidationError(f"Expected a finite real scalar, got {value!r}.") from exc
        if isfinite(f):
            return f
        raise ValidationError(f"Expected a finite real scalar, got {value!r}.")
    try:
        valid = not isinstance(value, bool) and isinstance(value, Real) and isfinite(float(value))
    except (ValueError, OverflowError, TypeError):
        valid = False
    if not valid:
        raise ValidationError(f"Expected a finite real scalar, got {value!r}.")
    return float(value)


def parameter_name(name):
    if type(name) is str:
        if name and min(name) >= " ":
            return name
        raise ValidationError("Parameter names must be nonempty text without control characters.")
    if not isinstance(name, str) or not name or min(name) < " ":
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


def _expression_node_budget():
    from ..compute.kernel import resolve_memory_budget_bytes

    # Expanded dictionaries, expressions and pending traversal records
    # consume more than the scalar values they store.
    return max(1, resolve_memory_budget_bytes() // 256)


def _tree_profile(value, profile=None, *, max_nodes=None):
    """Bound expanded interchange trees while visiting each shared node once."""
    profile = {} if profile is None else profile
    if max_nodes is None:
        max_nodes = _expression_node_budget()
    for current in _postorder((value,), profile):
        children = [profile[id(arg)] for arg in current.args]
        count = 1 + len(current.terms) + sum(child[0] for child in children)
        depth = 1 + max((child[1] for child in children), default=-1)
        if count > max_nodes:
            raise ValidationError("Serialized expression exceeds its memory-derived node budget.")
        profile[id(current)] = (count, depth)
    result = profile[id(value)]
    if result[0] > max_nodes:
        raise ValidationError("Serialized expression exceeds its memory-derived node budget.")
    return result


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


class _EvalPlan:
    """Flat, slot-indexed DAG evaluation plan compiled once per Expression."""

    __slots__ = ("param_names", "instructions", "num_slots")

    def __init__(
        self,
        param_names: tuple[str, ...],
        instructions: tuple[tuple[Any, ...], ...],
        num_slots: int,
    ) -> None:
        self.param_names = param_names
        self.instructions = instructions
        self.num_slots = num_slots


def _compile_eval_plan(root: Expression) -> _EvalPlan:
    nodes = list(_postorder((root,)))
    num_slots = len(nodes)
    slot_of = {id(n): i for i, n in enumerate(nodes)}

    last_use = [-1] * num_slots
    for idx, node_obj in enumerate(nodes):
        for arg in node_obj.args:
            last_use[slot_of[id(arg)]] = idx

    param_index: dict[str, int] = {}
    param_list: list[str] = []
    instructions: list[tuple[Any, ...]] = []

    for idx, node_obj in enumerate(nodes):
        op = node_obj.op
        if op is None:
            terms = node_obj.terms
            if not terms:
                instructions.append((_OP_CONST, idx, node_obj.constant, 0, -1, -1))
            elif len(terms) == 1 and node_obj.constant == 0.0:
                name, coeff = terms[0]
                pidx = param_index.get(name)
                if pidx is None:
                    pidx = len(param_list)
                    param_index[name] = pidx
                    param_list.append(name)
                if coeff == 1.0:
                    instructions.append((_OP_PARAM, idx, pidx, 0, -1, -1))
                else:
                    instructions.append((_OP_SCALED_PARAM, idx, pidx, coeff, -1, -1))
            else:
                compiled_terms = []
                for name, coeff in terms:
                    pidx = param_index.get(name)
                    if pidx is None:
                        pidx = len(param_list)
                        param_index[name] = pidx
                        param_list.append(name)
                    compiled_terms.append((pidx, coeff))
                instructions.append(
                    (_OP_AFFINE, idx, node_obj.constant, tuple(compiled_terms), -1, -1)
                )
        else:
            opcode = _NAME_TO_OPCODE[op]
            args = node_obj.args
            sa = slot_of[id(args[0])]
            fa = sa if last_use[sa] == idx else -1
            if len(args) == 1:
                instructions.append((opcode, idx, sa, 0, fa, -1))
            else:
                sb = slot_of[id(args[1])]
                fb = sb if (sb != sa and last_use[sb] == idx) else -1
                instructions.append((opcode, idx, sa, sb, fa, fb))

    return _EvalPlan(tuple(param_list), tuple(instructions), num_slots)


def _run_plan_scalar(instructions: tuple[tuple[Any, ...], ...], num_slots: int, pvals: list[Any]):
    slots: list[Any] = [0.0] * num_slots
    _sin = math.sin
    _cos = math.cos
    _tan = math.tan
    _exp = math.exp
    _log = math.log
    _sqrt = math.sqrt
    _isfinite = math.isfinite
    try:
        for opcode, dst, a, b, _fa, _fb in instructions:
            if opcode == _OP_PARAM:
                slots[dst] = pvals[a]
            elif opcode == _OP_CONST:
                slots[dst] = a
            elif opcode == _OP_SCALED_PARAM:
                res = b * pvals[a]
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            elif opcode == _OP_AFFINE:
                acc = a
                for pidx, coeff in b:
                    acc += coeff * pvals[pidx]
                if not _isfinite(acc):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = acc
            elif opcode == _OP_SIN:
                slots[dst] = _sin(slots[a])
            elif opcode == _OP_COS:
                slots[dst] = _cos(slots[a])
            elif opcode == _OP_ADD:
                res = slots[a] + slots[b]
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            elif opcode == _OP_MUL:
                res = slots[a] * slots[b]
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            elif opcode == _OP_DIV:
                res = slots[a] / slots[b]
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            elif opcode == _OP_POW:
                res = slots[a] ** slots[b]
                if type(res) is complex or not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            elif opcode == _OP_EXP:
                res = _exp(slots[a])
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            elif opcode == _OP_LOG:
                res = _log(slots[a])
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            elif opcode == _OP_SQRT:
                res = _sqrt(slots[a])
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
            else:  # _OP_TAN
                res = _tan(slots[a])
                if not _isfinite(res):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                slots[dst] = res
    except (TypeError, ZeroDivisionError, OverflowError, ValueError) as exc:
        raise ValidationError("Parameter expression is undefined over finite real values.") from exc
    return slots[-1]


def _check_np_result(res: Any) -> Any:
    tr = type(res)
    if tr is float or tr is int:
        if not isfinite(res):
            raise ValidationError("Parameter expression is undefined over finite real values.")
        return res
    if tr is np.ndarray:
        kind = res.dtype.kind
        if kind == "f":
            if res.ndim == 0:
                if not isfinite(float(res.item())):
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
            elif not bool(np.isfinite(res).all()):
                raise ValidationError("Parameter expression is undefined over finite real values.")
        elif kind not in "iu":
            raise ValidationError("Parameter expressions require real numeric scalars or arrays.")
        return res
    if tr is np.float64 or tr is np.float32:
        if not isfinite(float(res)):
            raise ValidationError("Parameter expression is undefined over finite real values.")
        return res
    if tr is np.int64 or tr is np.int32:
        return res
    return _checked(res)


def _run_plan_numpy(instructions: tuple[tuple[Any, ...], ...], num_slots: int, pvals: list[Any]):
    slots: list[Any] = [None] * num_slots
    np_sin = np.sin
    np_cos = np.cos
    np_tan = np.tan
    np_exp = np.exp
    np_log = np.log
    np_sqrt = np.sqrt
    try:
        for opcode, dst, a, b, fa, fb in instructions:
            if opcode == _OP_PARAM:
                slots[dst] = pvals[a]
            elif opcode == _OP_CONST:
                slots[dst] = a
            elif opcode == _OP_SCALED_PARAM:
                slots[dst] = _check_np_result(b * pvals[a])
            elif opcode == _OP_AFFINE:
                acc = None if a == 0.0 else a
                for pidx, coeff in b:
                    bound = pvals[pidx]
                    term = bound if coeff == 1.0 else coeff * bound
                    acc = term if acc is None else acc + term
                slots[dst] = _check_np_result(acc)
            elif opcode == _OP_SIN:
                res = np_sin(slots[a])
                if fa >= 0:
                    slots[fa] = None
                slots[dst] = res
            elif opcode == _OP_COS:
                res = np_cos(slots[a])
                if fa >= 0:
                    slots[fa] = None
                slots[dst] = res
            elif opcode == _OP_ADD:
                res = _check_np_result(slots[a] + slots[b])
                if fa >= 0:
                    slots[fa] = None
                if fb >= 0:
                    slots[fb] = None
                slots[dst] = res
            elif opcode == _OP_MUL:
                res = _check_np_result(slots[a] * slots[b])
                if fa >= 0:
                    slots[fa] = None
                if fb >= 0:
                    slots[fb] = None
                slots[dst] = res
            elif opcode == _OP_DIV:
                va = slots[a]
                vb = slots[b]
                if (
                    isinstance(va, (np.ndarray, np.generic))
                    or isinstance(vb, (np.ndarray, np.generic))
                ) and isinstance(vb, (np.ndarray, np.generic, Real)):
                    if np.any(vb == 0):
                        raise ZeroDivisionError("Division by zero in parameter expression.")
                res = _check_np_result(va / vb)
                va = vb = None
                if fa >= 0:
                    slots[fa] = None
                if fb >= 0:
                    slots[fb] = None
                slots[dst] = res
            elif opcode == _OP_POW:
                va = slots[a]
                vb = slots[b]
                if (
                    isinstance(va, (np.ndarray, np.integer))
                    and va.dtype.kind in "iu"
                    and (isinstance(vb, (np.ndarray, np.integer, int)) and np.any(vb < 0))
                ):
                    va = va.astype(float)
                res = _check_np_result(va**vb)
                va = vb = None
                if fa >= 0:
                    slots[fa] = None
                if fb >= 0:
                    slots[fb] = None
                slots[dst] = res
            elif opcode == _OP_EXP:
                res = _check_np_result(np_exp(slots[a]))
                if fa >= 0:
                    slots[fa] = None
                slots[dst] = res
            elif opcode == _OP_LOG:
                res = _check_np_result(np_log(slots[a]))
                if fa >= 0:
                    slots[fa] = None
                slots[dst] = res
            elif opcode == _OP_SQRT:
                res = _check_np_result(np_sqrt(slots[a]))
                if fa >= 0:
                    slots[fa] = None
                slots[dst] = res
            else:  # _OP_TAN
                res = _check_np_result(np_tan(slots[a]))
                if fa >= 0:
                    slots[fa] = None
                slots[dst] = res
    except (TypeError, ZeroDivisionError, OverflowError, ValueError) as exc:
        msg = str(exc)
        if "broadcast" in msg:
            raise ValidationError(
                f"Parameter expression could not broadcast operands: {msg}"
            ) from exc
        raise ValidationError("Parameter expression is undefined over finite real values.") from exc
    return slots[-1]


def _run_plan_general(instructions: tuple[tuple[Any, ...], ...], num_slots: int, pvals: list[Any]):
    slots: list[Any] = [None] * num_slots
    for opcode, dst, a, b, fa, fb in instructions:
        if opcode == _OP_PARAM:
            slots[dst] = pvals[a]
        elif opcode == _OP_CONST:
            slots[dst] = a
        elif opcode == _OP_SCALED_PARAM:
            bound = pvals[a]
            try:
                slots[dst] = _checked(_native_scalar(b, bound) * bound)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValidationError(
                    "Parameter binding cannot be evaluated as broadcastable real values."
                ) from exc
        elif opcode == _OP_AFFINE:
            result = None if a == 0.0 else a
            for pidx, coeff in b:
                bound = pvals[pidx]
                if result is not None:
                    _broadcast_operands(result, bound)
                try:
                    term = bound if coeff == 1.0 else _native_scalar(coeff, bound) * bound
                    result = term if result is None else _native_scalar(result, term) + term
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValidationError(
                        "Parameter binding cannot be evaluated as broadcastable real values."
                    ) from exc
            slots[dst] = _checked(result)
        elif opcode <= _OP_SQRT:
            res = _apply(_OPCODE_TO_NAME[opcode], (slots[a],))
            if fa >= 0:
                slots[fa] = None
            slots[dst] = res
        else:
            res = _apply(_OPCODE_TO_NAME[opcode], (slots[a], slots[b]))
            if fa >= 0:
                slots[fa] = None
            if fb >= 0:
                slots[fb] = None
            slots[dst] = res
    return slots[-1]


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
        raise ValidationError("Parameter expression is undefined over finite real values.") from exc
    return _checked(result)


_DEFAULT_APPLY = _apply


def _evaluate_graph(value, bindings):
    nodes, uses = tuple(_postorder((value,))), {}
    for node_obj in nodes:
        for arg in node_obj.args:
            uses[id(arg)] = uses.get(id(arg), 0) + 1
    values = {}
    for node_obj in nodes:
        values[id(node_obj)] = (
            _leaf_value(node_obj, bindings)
            if node_obj.op is None
            else _apply(node_obj.op, tuple(values[id(arg)] for arg in node_obj.args))
        )
        for arg in node_obj.args:
            key = id(arg)
            uses[key] -= 1
            if not uses[key]:
                del values[key]
    return values[id(value)]


def _evaluate(value, bindings):
    from ..compute.kernel import _torch_compiling

    if _torch_compiling():
        return _evaluate_torch_trace(value, bindings)
    plan = getattr(value, "_eval_plan", None)
    if plan is None:
        plan = _compile_eval_plan(value)
        object.__setattr__(value, "_eval_plan", plan)

    param_names = plan.param_names
    is_columns = type(bindings) is _ParameterColumns
    pvals: list[Any] = []
    all_py_scalar = True
    all_np_or_scalar = True

    for name in param_names:
        if name not in bindings:
            raise ValidationError(f"Missing parameter binding: {name}.")
        raw = bindings[name]
        if is_columns:
            val = raw
            t = type(val)
            if t is float or t is int:
                pass
            elif (
                t is np.ndarray
                or t is np.float64
                or t is np.float32
                or t is np.int64
                or t is np.int32
            ):
                all_py_scalar = False
            else:
                all_py_scalar = False
                all_np_or_scalar = False
        else:
            t = type(raw)
            if t is float or t is int:
                try:
                    finite = isfinite(raw)
                except (OverflowError, ValueError) as exc:
                    raise ValidationError(
                        "Parameter expression exceeds finite real precision."
                    ) from exc
                if not finite:
                    raise ValidationError(
                        "Parameter expression is undefined over finite real values."
                    )
                val = raw
            elif t is np.ndarray:
                all_py_scalar = False
                val = _checked(raw)
            elif t is np.float64 or t is np.float32 or t is np.int64 or t is np.int32:
                all_py_scalar = False
                val = _checked(raw)
            else:
                all_py_scalar = False
                val = _checked(raw)
                if not isinstance(val, (np.ndarray, np.generic)):
                    all_np_or_scalar = False
        pvals.append(val)

    if _apply is _DEFAULT_APPLY:
        if all_py_scalar:
            return _run_plan_scalar(plan.instructions, plan.num_slots, pvals)
        if all_np_or_scalar:
            return _run_plan_numpy(plan.instructions, plan.num_slots, pvals)
    return _run_plan_general(plan.instructions, plan.num_slots, pvals)


def _evaluate_torch_trace(value, bindings):
    pending = [(value, False)]
    results = []
    while pending:
        node, ready = pending.pop()
        if node.op is None:
            results.append(_leaf_value(node, bindings))
        elif ready:
            inputs = [results.pop() for _ in node.args]
            results.append(_apply(node.op, tuple(inputs[::-1])))
        else:
            pending.append((node, True))
            pending.extend((child, False) for child in reversed(node.args))
    return results[0]


def _rewrite_expression(value, mapping, *, substitute=False, memo=None):
    """Share rewrites across a circuit forest; replacement graphs remain simultaneous."""
    memo = {} if memo is None else memo
    if (existing := memo.get(id(value))) is not None:
        return existing

    if not substitute:
        if value.op is None:
            terms = value.terms
            if not terms:
                memo[id(value)] = value
                return value
            if len(terms) == 1:
                name, coeff = terms[0]
                if name not in mapping:
                    memo[id(value)] = value
                    return value
                val = real(mapping[name])
                result = expression(coeff * val + value.constant)
                memo[id(value)] = result
                return result
            if value.parameters.isdisjoint(mapping):
                memo[id(value)] = value
                return value
        else:
            params = value.parameters
            if not value._raw_constants and params.isdisjoint(mapping):
                memo[id(value)] = value
                return value
            if params.issubset(mapping):
                result = expression(value.evaluate(mapping))
                memo[id(value)] = result
                return result
    elif not value._raw_constants and value.parameters.isdisjoint(mapping):
        memo[id(value)] = value
        return value

    for current in _postorder((value,), memo):
        cid = id(current)
        if not substitute:
            if current.op is None:
                if not current.terms or current.parameters.isdisjoint(mapping):
                    memo[cid] = current
                    continue
            else:
                cparams = current.parameters
                if not current._raw_constants and cparams.isdisjoint(mapping):
                    memo[cid] = current
                    continue
                if cparams.issubset(mapping):
                    memo[cid] = expression(current.evaluate(mapping))
                    continue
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
        memo[cid] = result
    return memo[id(value)]


def _differentiate(value, name):
    if name not in value.parameters:
        return _ZERO
    derivatives: dict[int, Expression] = {}
    # Walk only nodes that depend on `name`, skipping inactive subtrees completely.
    seen: set[int] = set()
    pending: list[tuple[Expression, bool]] = [(value, False)]
    order: list[Expression] = []
    while pending:
        curr, ready = pending.pop()
        cid = id(curr)
        if cid in seen:
            continue
        if name not in curr.parameters:
            seen.add(cid)
            derivatives[cid] = _ZERO
            continue
        if ready or curr.op is None:
            seen.add(cid)
            order.append(curr)
        else:
            pending.append((curr, True))
            for arg in reversed(curr.args):
                if id(arg) not in seen:
                    pending.append((arg, False))

    for current in order:
        key = id(current)
        if current.op is None:
            terms = current.terms
            if len(terms) == 1:
                coeff = terms[0][1] if terms[0][0] == name else 0.0
            else:
                coeff = 0.0
                for k, v in terms:
                    if k == name:
                        coeff = v
                        break
            derivatives[key] = expression(coeff)
            continue
        a = current.args[0]
        da = derivatives[id(a)]
        op = current.op
        if op == "sin":
            result = a.cos() * da
        elif op == "cos":
            result = -a.sin() * da
        elif op == "tan":
            result = da / a.cos() ** 2
        elif op == "exp":
            result = a.exp() * da
        elif op == "log":
            result = da / a
        elif op == "sqrt":
            result = da / (2 * a.sqrt())
        else:
            b = current.args[1]
            db = derivatives[id(b)]
            if op == "add":
                if da is _ZERO:
                    result = db
                elif db is _ZERO:
                    result = da
                else:
                    result = da + db
            elif op == "mul":
                if da is _ZERO:
                    result = a * db
                elif db is _ZERO:
                    result = da * b
                else:
                    result = da * b + a * db
            elif op == "div":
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
                        result = _ZERO
                    elif b_val == 1:
                        result = da
                    else:
                        result = b * a ** (b - 1) * da
                elif a_val == 0:
                    result = current * _ZERO
                elif da_val == 0:
                    result = current * db * a.log()
                else:
                    result = current * (db * a.log() + b * da / a)
        derivatives[key] = result
    return derivatives[id(value)]


def _expr_order_key(expr: Expression) -> tuple[int, Any, Any]:
    """Deterministic O(1)-amortized structural ordering key without O(2^N) repr()."""
    cached = getattr(expr, "_order_key_cache", None)
    if cached is not None:
        return cached
    if expr.op is None:
        key: tuple[int, Any, Any] = (0, expr.terms, expr.constant)
    else:
        h = hashlib.blake2b(digest_size=16)
        h.update(expr.op.encode("ascii"))
        for child in expr.args:
            ck = _expr_order_key(child)
            if ck[0] == 0:
                h.update(b"\x00")
                h.update(repr(ck[1]).encode("utf-8"))
                h.update(b"\x01")
                h.update(repr(ck[2]).encode("utf-8"))
            else:
                h.update(b"\x02")
                h.update(ck[2])
        key = (1, expr.op, h.digest())
    object.__setattr__(expr, "_order_key_cache", key)
    return key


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

    def __getstate__(self):
        return {
            "terms": self.terms,
            "constant": self.constant,
            "op": self.op,
            "args": self.args,
            "_parameter_free": self._parameter_free,
            "_raw_constants": self._raw_constants,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)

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
            coerced = tuple(expression(v) for v in self.args)
            if self.op in ("add", "mul") and len(coerced) == 2:
                if coerced[0] is not coerced[1] and _expr_order_key(coerced[0]) > _expr_order_key(
                    coerced[1]
                ):
                    coerced = (coerced[1], coerced[0])
            object.__setattr__(self, "args", coerced)
            if len(coerced) == 1:
                params = coerced[0].parameters
            else:
                p0, p1 = coerced[0].parameters, coerced[1].parameters
                params = p0 if (p0 is p1 or not p1) else (p1 if not p0 else p0 | p1)
            object.__setattr__(self, "_parameters_cache", params)
            pfree = not params
            object.__setattr__(self, "_parameter_free", pfree)
            object.__setattr__(
                self,
                "_raw_constants",
                pfree or any(v._raw_constants for v in coerced),
            )
            return
        if self.args:
            raise ValidationError("Affine expressions cannot contain graph arguments.")
        combined: dict[str, float] = {}
        for term in terms:
            pair = term if isinstance(term, tuple) else _as_tuple(term, "Expression term")
            if len(pair) != 2:
                raise ValidationError(
                    "Expression terms require (parameter name, coefficient) pairs."
                )
            name, coefficient = pair
            name, coefficient = parameter_name(name), real(coefficient)
            combined[name] = combined.get(name, 0.0) + coefficient
        canonical = tuple((k, real(v)) for k, v in sorted(combined.items()) if v)
        object.__setattr__(self, "terms", canonical)
        params = frozenset(k for k, _ in canonical) if canonical else _EMPTY_FROZENSET
        object.__setattr__(self, "_parameters_cache", params)
        object.__setattr__(self, "_parameter_free", not canonical)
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
        cached = getattr(self, "_hash_cache", None)
        if cached is not None:
            return cached
        if self.op is None:
            h = hash((self.terms, self.constant, self.op, ()))
            object.__setattr__(self, "_hash_cache", h)
            return h
        hashes: dict[int, int] = {}
        pending: list[tuple[Expression, bool]] = [(self, False)]
        seen: set[int] = set()
        while pending:
            val, ready = pending.pop()
            vid = id(val)
            if vid in hashes:
                continue
            existing = getattr(val, "_hash_cache", None)
            if existing is not None:
                hashes[vid] = existing
                continue
            if ready or val.op is None:
                h = hash(
                    (
                        val.terms,
                        val.constant,
                        val.op,
                        tuple(hashes[id(a)] for a in val.args),
                    )
                )
                hashes[vid] = h
                object.__setattr__(val, "_hash_cache", h)
            elif vid not in seen:
                seen.add(vid)
                pending.append((val, True))
                for arg in reversed(val.args):
                    if id(arg) not in hashes:
                        pending.append((arg, False))
        return hashes[id(self)]

    @property
    def parameters(self) -> frozenset[str]:
        cached = getattr(self, "_parameters_cache", None)
        if cached is not None:
            return cached
        if self.op is None:
            result = frozenset(k for k, _ in self.terms) if self.terms else _EMPTY_FROZENSET
            object.__setattr__(self, "_parameters_cache", result)
            return result
        names: set[str] = set()
        seen: set[int] = set()
        pending = [self]
        while pending:
            value = pending.pop()
            vid = id(value)
            if vid in seen:
                continue
            seen.add(vid)
            sub_cached = getattr(value, "_parameters_cache", None)
            if sub_cached is not None:
                names.update(sub_cached)
            elif value.op is None:
                names.update(k for k, _ in value.terms)
            else:
                pending.extend(value.args)
        result = frozenset(names) if names else _EMPTY_FROZENSET
        object.__setattr__(self, "_parameters_cache", result)
        return result

    @property
    def is_affine(self):
        return self.op is None

    def evaluate(self, bindings: Mapping[str, Any]):
        if type(bindings) is not dict and type(bindings) is not _ParameterColumns:
            _require_mapping(bindings)
        if self.op is None:
            return _leaf_value(self, bindings)
        return _evaluate(self, bindings)

    def evaluate_batch(
        self,
        batch: Any,
        *,
        names: tuple[str, ...] | list[str] | None = None,
    ) -> np.ndarray:
        """Evaluate over a batch of bindings (mapping of arrays, 2D array, or sequence
        of mappings).
        """
        if isinstance(batch, Mapping):
            return np.asarray(self.evaluate(batch))
        if isinstance(batch, np.ndarray):
            if batch.ndim != 2:
                raise ValidationError(
                    "Array parameter batch must be 2-dimensional (batch, params)."
                )
            param_names = (
                tuple(sorted(self.parameters))
                if names is None
                else tuple(parameter_name(n) for n in names)
            )
            if len(set(param_names)) != len(param_names):
                raise ValidationError("Duplicate parameter names in batch names.")
            if batch.shape[1] != len(param_names):
                raise ValidationError(
                    f"Parameter batch has {batch.shape[1]} columns, expected {len(param_names)}."
                )
            if batch.shape[0] == 0:
                return np.empty(0, dtype=np.float64)
            col_bindings = {name: batch[:, i] for i, name in enumerate(param_names)}
            result = self.evaluate(col_bindings)
            if np.ndim(result) == 0:
                return np.full(batch.shape[0], float(result), dtype=np.float64)
            return np.asarray(result)
        if isinstance(batch, (str, bytes)) or not hasattr(batch, "__iter__"):
            raise ValidationError(
                "Expected a mapping, 2D array, or sequence of parameter mappings."
            )
        rows = list(batch)
        if not rows:
            return np.empty(0, dtype=np.float64)
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValidationError("Each batch entry must be a parameter mapping.")
        req = self.parameters
        if not req:
            val = float(self.evaluate({}))
            return np.full(len(rows), val, dtype=np.float64)
        col_bindings = {}
        for name in req:
            try:
                col_bindings[name] = np.array([real(row[name]) for row in rows], dtype=np.float64)
            except KeyError as exc:
                raise ValidationError(f"Missing parameter binding: {name}.") from exc
        result = self.evaluate(col_bindings)
        if np.ndim(result) == 0:
            return np.full(len(rows), float(result), dtype=np.float64)
        return np.asarray(result)

    def bind(self, bindings):
        if type(bindings) is not dict:
            _require_mapping(bindings)
        if not bindings and not self._raw_constants:
            return self
        validated: dict[str, float] = {}
        for k, v in bindings.items():
            if type(k) is str:
                if not k or min(k) < " ":
                    raise ValidationError(
                        "Parameter names must be nonempty text without control characters."
                    )
            else:
                k = parameter_name(k)
            if type(v) is float:
                if not isfinite(v):
                    raise ValidationError(f"Expected a finite real scalar, got {v!r}.")
                validated[k] = v
            else:
                validated[k] = real(v)
        return _rewrite_expression(self, validated)

    def derivative(self, name):
        name = parameter_name(name)
        if name not in self.parameters:
            return _ZERO
        cache = getattr(self, "_deriv_cache", None)
        if cache is not None:
            cached = cache.get(name)
            if cached is not None:
                return cached
        else:
            cache = {}
            object.__setattr__(self, "_deriv_cache", cache)
        result = _differentiate(self, name)
        cache[name] = result
        return result

    def substitute(self, mapping):
        _require_mapping(mapping, "substitutions")
        values = {parameter_name(k): expression(v) for k, v in mapping.items()}
        return _rewrite_expression(self, values, substitute=True)

    def to_dict(self):
        _tree_profile(self)
        result = {}
        pending = [(self, result)]
        while pending:
            value, out = pending.pop()
            if value.op is None:
                out.update(constant=value.constant, terms=dict(value.terms))
            else:
                children = [{} for _ in value.args]
                out.update(op=value.op, args=children)
                pending.extend(zip(value.args, children, strict=True))
        return result

    @classmethod
    def from_dict(cls, data):
        from ._serialization import check_expression_payload

        check_expression_payload(data)
        decoded, pending = {}, [(data, False)]
        while pending:
            value, ready = pending.pop()
            identity = id(value)
            if identity in decoded:
                continue
            if set(value) == {"constant", "terms"}:
                decoded[identity] = cls(tuple(value["terms"].items()), value["constant"])
            elif set(value) == {"op", "args"}:
                if ready:
                    decoded[identity] = node(
                        value["op"], *(decoded[id(arg)] for arg in value["args"])
                    )
                else:
                    pending.append((value, True))
                    pending.extend((arg, False) for arg in reversed(value["args"]))
            else:
                raise ValidationError("Invalid expression fields.")
        return decoded[id(data)]

    def __add__(self, other):
        other = expression(other)
        if self.op is None and not self.terms and self.constant == 0.0:
            return other
        if other.op is None and not other.terms and other.constant == 0.0:
            return self
        if self.op is None and other.op is None:
            return Expression(self.terms + other.terms, self.constant + other.constant)
        return _make_or_fold_node("add", (self, other))

    __radd__ = __add__

    def __neg__(self):
        return self * _NEG_ONE

    def __sub__(self, other):
        other = expression(other)
        if other.op is None and not other.terms and other.constant == 0.0:
            return self
        return _ZERO if self.op is None and self == other else self + -other

    def __rsub__(self, other):
        return expression(other) - self

    def __mul__(self, other):
        other = expression(other)
        if self.op is None and not self.terms:
            c = self.constant
            if c == 1.0:
                return other
            if c == 0.0 and other.op is None:
                return _ZERO
            if other.op is None:
                return _make_affine(
                    tuple((k, real(v * c)) for k, v in other.terms if v * c),
                    real(other.constant * c),
                )
        if other.op is None and not other.terms:
            c = other.constant
            if c == 1.0:
                return self
            if c == 0.0 and self.op is None:
                return _ZERO
            if self.op is None:
                return _make_affine(
                    tuple((k, real(v * c)) for k, v in self.terms if v * c),
                    real(self.constant * c),
                )
        return _make_or_fold_node("mul", (self, other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = expression(other)
        if _constant(other):
            value = real(other.constant if other.op is None else other.evaluate({}))
            if value == 0.0:
                raise ValidationError("Division by zero.")
            if value == 1.0:
                return self
            reciprocal = 1.0 / value
            if isfinite(reciprocal):
                return self * reciprocal
        return _make_or_fold_node("div", (self, other))

    def __rtruediv__(self, other):
        return expression(other) / self

    def __pow__(self, other):
        return _make_or_fold_node("pow", (self, expression(other)))

    def __rpow__(self, other):
        return _make_or_fold_node("pow", (expression(other), self))

    def sin(self):
        return _make_or_fold_node("sin", (self,))

    def cos(self):
        return _make_or_fold_node("cos", (self,))

    def tan(self):
        return _make_or_fold_node("tan", (self,))

    def exp(self):
        return _make_or_fold_node("exp", (self,))

    def log(self):
        return _make_or_fold_node("log", (self,))

    def sqrt(self):
        return _make_or_fold_node("sqrt", (self,))


def _make_const(val: float) -> Expression:
    obj = object.__new__(Expression)
    object.__setattr__(obj, "terms", ())
    object.__setattr__(obj, "constant", val)
    object.__setattr__(obj, "op", None)
    object.__setattr__(obj, "args", ())
    object.__setattr__(obj, "_parameters_cache", _EMPTY_FROZENSET)
    object.__setattr__(obj, "_parameter_free", True)
    object.__setattr__(obj, "_raw_constants", False)
    return obj


def _make_param_expr(name: str) -> Expression:
    obj = object.__new__(Expression)
    object.__setattr__(obj, "terms", ((name, 1.0),))
    object.__setattr__(obj, "constant", 0.0)
    object.__setattr__(obj, "op", None)
    object.__setattr__(obj, "args", ())
    object.__setattr__(obj, "_parameters_cache", frozenset((name,)))
    object.__setattr__(obj, "_parameter_free", False)
    object.__setattr__(obj, "_raw_constants", False)
    return obj


def _make_affine(terms: tuple[tuple[str, float], ...], constant: float) -> Expression:
    if not terms:
        if constant == 0.0:
            return _ZERO
        if constant == 1.0:
            return _ONE
        if constant == -1.0:
            return _NEG_ONE
        return _make_const(constant)
    obj = object.__new__(Expression)
    object.__setattr__(obj, "terms", terms)
    object.__setattr__(obj, "constant", constant)
    object.__setattr__(obj, "op", None)
    object.__setattr__(obj, "args", ())
    object.__setattr__(obj, "_parameters_cache", frozenset(k for k, _ in terms))
    object.__setattr__(obj, "_parameter_free", False)
    object.__setattr__(obj, "_raw_constants", False)
    return obj


def _make_node(op: str, args: tuple[Expression, ...]) -> Expression:
    if (
        op in ("add", "mul")
        and len(args) == 2
        and args[0] is not args[1]
        and _expr_order_key(args[0]) > _expr_order_key(args[1])
    ):
        args = (args[1], args[0])
    obj = object.__new__(Expression)
    object.__setattr__(obj, "terms", ())
    object.__setattr__(obj, "constant", 0.0)
    object.__setattr__(obj, "op", op)
    object.__setattr__(obj, "args", args)
    if len(args) == 1:
        params = args[0].parameters
    else:
        p0, p1 = args[0].parameters, args[1].parameters
        params = p0 if (p0 is p1 or not p1) else (p1 if not p0 else p0 | p1)
    pfree = not params
    object.__setattr__(obj, "_parameters_cache", params)
    object.__setattr__(obj, "_parameter_free", pfree)
    object.__setattr__(obj, "_raw_constants", pfree or any(v._raw_constants for v in args))
    return obj


def _make_or_fold_node(op: str, args: tuple[Expression, ...]) -> Expression:
    if op == "div":
        a1 = args[1]
        if _constant(a1):
            v1 = a1.constant if a1.op is None else a1.evaluate({})
            if v1 == 0.0:
                raise ValidationError("Division by zero.")
            if v1 == 1.0 and not _constant(args[0]):
                return args[0]
    if all(_constant(arg) for arg in args):
        return expression(_make_node(op, args).evaluate({}))
    if op == "add":
        a0, a1 = args
        if a0.op is None and not a0.terms and a0.constant == 0.0:
            return a1
        if a1.op is None and not a1.terms and a1.constant == 0.0:
            return a0
    elif op == "mul":
        a0, a1 = args
        if a0.op is None and not a0.terms:
            if a0.constant == 1.0:
                return a1
            if a0.constant == 0.0 and a1.op is None:
                return _ZERO
        if a1.op is None and not a1.terms:
            if a1.constant == 1.0:
                return a0
            if a1.constant == 0.0 and a0.op is None:
                return _ZERO
    elif op == "pow":
        a0, a1 = args
        if a1.op is None and not a1.terms:
            if a1.constant == 1.0:
                return a0
            if a1.constant == 0.0 and a0.op is None:
                return _ONE
        if a0.op is None and not a0.terms and a0.constant == 1.0 and a1.op is None:
            return _ONE
    return _make_node(op, args)


_ZERO = _make_const(0.0)
_ONE = _make_const(1.0)
_NEG_ONE = _make_const(-1.0)


def node(op, *args):
    _require_choice(op, _ARITY, "Expression op")
    if len(args) != _ARITY[op]:
        raise ValidationError("Unknown expression node or invalid arity.")
    coerced = tuple(expression(arg) for arg in args)
    return _make_or_fold_node(op, coerced)


@dataclass(frozen=True)
class Parameter:
    name: str

    def __post_init__(self):
        parameter_name(self.name)
        object.__setattr__(self, "_expr", _make_param_expr(self.name))

    def __getstate__(self):
        return {"name": self.name}

    def __setstate__(self, state):
        self.__dict__.update(state)
        object.__setattr__(self, "_expr", _make_param_expr(self.name))

    def __add__(self, other):
        return self._expr + other

    __radd__ = __add__

    def __neg__(self):
        return -self._expr

    def __sub__(self, other):
        return self._expr - other

    def __rsub__(self, other):
        return expression(other) - self._expr

    def __mul__(self, other):
        return self._expr * other

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._expr / other

    def __rtruediv__(self, other):
        return expression(other) / self._expr

    def __pow__(self, other):
        return self._expr**other

    def __rpow__(self, other):
        return expression(other) ** self._expr

    def sin(self):
        return self._expr.sin()

    def cos(self):
        return self._expr.cos()

    def tan(self):
        return self._expr.tan()

    def exp(self):
        return self._expr.exp()

    def log(self):
        return self._expr.log()

    def sqrt(self):
        return self._expr.sqrt()


def expression(value):
    t = type(value)
    if t is Expression:
        return value
    if t is Parameter:
        return value._expr
    if t is float or t is int:
        if value == 0:
            return _ZERO
        if value == 1:
            return _ONE
        if value == -1:
            return _NEG_ONE
        try:
            f = float(value)
        except OverflowError as exc:
            raise ValidationError(f"Expected a finite real scalar, got {value!r}.") from exc
        if isfinite(f):
            return _make_const(f)
        raise ValidationError(f"Expected a finite real scalar, got {value!r}.")
    if isinstance(value, Expression):
        return value
    if isinstance(value, Parameter):
        return value._expr
    return _make_const(real(value))
