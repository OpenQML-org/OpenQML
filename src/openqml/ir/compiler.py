"""Exact local circuit transformations with explicit phase accounting and limits."""

from cmath import phase as _cphase
from dataclasses import dataclass, replace
from math import atan2, cos, isfinite, pi, sin

from ..errors import ConversionError, ValidationError, _require_mapping, conversion_error
from ._buffer import OperationBuffer
from ._traversal import operation_path, run_frames
from .core import (
    CHANNEL_GATES,
    GATES_V1,
    UNITARY_GATES,
    Circuit,
    Operation,
    _fast_op,
    _require_circuit,
    integer,
)
from .parameters import Expression, expression

_obj_new = object.__new__
_obj_setattr = object.__setattr__

_ZERO_EXPR = expression(0)


def _make_const_expr(value: float) -> Expression:
    if value == 0.0:
        return _ZERO_EXPR
    expr = _obj_new(Expression)
    _obj_setattr(
        expr,
        "__dict__",
        {
            "terms": (),
            "constant": float(value),
            "op": None,
            "args": (),
            "_parameter_free": True,
            "_raw_constants": False,
        },
    )
    return expr


def _make_affine_expr(terms: tuple[tuple[str, float], ...], constant: float) -> Expression:
    if not terms and constant == 0.0:
        return _ZERO_EXPR
    expr = _obj_new(Expression)
    _obj_setattr(
        expr,
        "__dict__",
        {
            "terms": terms,
            "constant": float(constant),
            "op": None,
            "args": (),
            "_parameter_free": not terms,
            "_raw_constants": False,
        },
    )
    return expr


def _is_zero_expr(expr: Expression) -> bool:
    return expr.op is None and not expr.terms and expr.constant == 0.0


def _neg_expr(expr: Expression) -> Expression:
    if expr.op is None:
        terms = expr.terms
        if not terms:
            c = -expr.constant
            return _ZERO_EXPR if c == 0.0 else _make_const_expr(c)
        return _make_affine_expr(tuple((k, -v) for k, v in terms), -expr.constant)
    return -expr


def _scale_expr(expr: Expression, factor: float) -> Expression:
    if expr.op is None:
        terms = expr.terms
        c = expr.constant * factor
        if not terms:
            if isfinite(c):
                return _ZERO_EXPR if c == 0.0 else _make_const_expr(c)
        else:
            scaled = tuple((k, v * factor) for k, v in terms if v * factor != 0.0)
            if isfinite(c) and all(isfinite(v) for _, v in scaled):
                return _make_affine_expr(scaled, c)
    return expr * factor


def _add_affine(a: Expression, b: Expression) -> Expression:
    a_terms = a.terms
    b_terms = b.terms
    c = a.constant + b.constant
    if not a_terms and not b_terms:
        if isfinite(c):
            return _ZERO_EXPR if c == 0.0 else _make_const_expr(c)
        return a + b
    if not b_terms:
        if isfinite(c):
            return _make_affine_expr(a_terms, c)
        return a + b
    if not a_terms:
        if isfinite(c):
            return _make_affine_expr(b_terms, c)
        return a + b
    if len(a_terms) == 1 and len(b_terms) == 1 and a_terms[0][0] == b_terms[0][0]:
        coeff = a_terms[0][1] + b_terms[0][1]
        if isfinite(coeff) and isfinite(c):
            return _make_affine_expr(((a_terms[0][0], coeff),) if coeff != 0.0 else (), c)
        return a + b
    combined: dict[str, float] = dict(a_terms)
    for k, v in b_terms:
        combined[k] = combined.get(k, 0.0) + v
    merged = tuple((k, v) for k, v in sorted(combined.items()) if v != 0.0)
    if isfinite(c) and all(isfinite(v) for _, v in merged):
        return _make_affine_expr(merged, c)
    return a + b


def rename_parameters(circuit, names):
    from .parameters import Parameter

    _require_circuit(circuit)
    _require_mapping(names, "names")
    if not names:
        return circuit
    mapping = {name: Parameter(value) for name, value in names.items()}
    active = set(circuit.parameters)
    filtered = {name: value for name, value in mapping.items() if name in active}
    if not filtered:
        return circuit
    return circuit.substitute(filtered)


PORTABLE_BASIS = (GATES_V1 | {"unitary"}) - {"measure", "barrier"}
QASM_BASIS = PORTABLE_BASIS - {"sx", "swap", "rxx", "ryy", "rzz", "unitary"}
_PORTABLE_OR_BARRIER = PORTABLE_BASIS | {"barrier"}
_SELF_INVERSE = frozenset("id x y z h cx cy cz swap ccx ch cswap".split())
_SYMMETRIC_2Q = frozenset("cz swap rxx ryy rzz cp".split())
_ADJOINT = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
_ROTATIONS = frozenset("rx ry rz p rxx ryy rzz crx cry crz cp".split())
_EXPR_PI = _make_const_expr(pi)
_EXPR_HALF_PI = _make_const_expr(pi / 2)
_EXPR_NEG_HALF_PI = _make_const_expr(-pi / 2)
_EXPR_QUARTER_PI = _make_const_expr(pi / 4)
_EXPR_NEG_QUARTER_PI = _make_const_expr(-pi / 4)
_P_PI = (_EXPR_PI,)
_P_HALF_PI = (_EXPR_HALF_PI,)
_P_NEG_HALF_PI = (_EXPR_NEG_HALF_PI,)
_P_QUARTER_PI = (_EXPR_QUARTER_PI,)
_P_NEG_QUARTER_PI = (_EXPR_NEG_QUARTER_PI,)
_U_ANGLES = {
    "x": (_EXPR_PI, _ZERO_EXPR, _EXPR_PI),
    "y": (_EXPR_PI, _EXPR_HALF_PI, _EXPR_HALF_PI),
    "h": (_EXPR_HALF_PI, _ZERO_EXPR, _EXPR_PI),
}
_Z_ANGLES = {
    "z": _P_PI,
    "s": _P_HALF_PI,
    "sdg": _P_NEG_HALF_PI,
    "t": _P_QUARTER_PI,
    "tdg": _P_NEG_QUARTER_PI,
}
_STATIC_ARITY = {
    "id": 1,
    "x": 1,
    "y": 1,
    "z": 1,
    "h": 1,
    "s": 1,
    "sdg": 1,
    "t": 1,
    "tdg": 1,
    "sx": 1,
    "sxdg": 1,
    "cx": 2,
    "cy": 2,
    "cz": 2,
    "swap": 2,
    "ccx": 3,
    "ch": 2,
    "cswap": 3,
    "iswap": 2,
}
_STATIC_PLAN_CACHE: dict[tuple[str, frozenset[str]], tuple[tuple, float] | str] = {}

_Z_DIAG_1Q = frozenset({"z", "s", "sdg", "t", "tdg", "rz", "p"})
_Z_DIAG_ALL_Q = frozenset({"cz", "cp", "rzz"})
_Z_DIAG_1Q_OR_ALL = _Z_DIAG_1Q | _Z_DIAG_ALL_Q
_Z_DIAG_CTRL1 = frozenset({"cx", "cy", "crx", "cry", "crz", "ch", "cswap"})
_Z_DIAG_CTRL2 = frozenset({"ccx"})
_X_DIAG_1Q = frozenset({"x", "rx"})
_X_DIAG_1Q_OR_RXX = frozenset({"x", "rx", "rxx"})
_COMMUTABLE_2Q = frozenset({"cx", "cz", "cp", "rzz", "rxx"})
_DENSE_QUBIT_LIMIT = 4096
_FRONTIER_LOOKBACK = 16


def _gate(name, *qubits, params=()):
    return _fast_op(name, qubits, params)


def _qasm_basis(circuit):
    # Multi-qubit matrices require SDK synthesis. Leave those matrices intact
    # until export; circuits containing only one-qubit matrices use pure Python.
    return QASM_BASIS | (
        {"unitary"}
        if any(op.name == "unitary" and len(op.qubits) > 1 for _, op in circuit.walk_operations())
        else set()
    )


def _decompose_1q_matrix_to_u_params(
    m00: complex, m01: complex, m10: complex, m11: complex
) -> tuple[float, float, float, float]:
    """Closed-form ZYZ/U3 Euler decomposition of a 2x2 unitary with full global phase."""
    cosine, sine = abs(m00), abs(m10)
    theta = 2.0 * atan2(sine, cosine)
    phase = _cphase(m00) if cosine else 0.0
    phi = _cphase(m10) - phase if sine else 0.0
    if cosine >= sine:
        # Diagonal phases remain well determined when off-diagonal entries are tiny.
        lam = _cphase(m11) - phase - phi
    else:
        lam = _cphase(-m01) - phase
    return theta, phi, lam, phase


def _rule(op, basis):
    """Return chronological operations and an added global angle."""
    name, q, p = op.name, op.qubits, op.params

    if name == "unitary" and len(q) == 1:
        mat = op.matrix
        theta, phi, lam, phase = _decompose_1q_matrix_to_u_params(
            mat[0][0], mat[0][1], mat[1][0], mat[1][1]
        )
        return (
            _fast_op(
                "u",
                q,
                (_make_const_expr(theta), _make_const_expr(phi), _make_const_expr(lam)),
            ),
        ), _make_const_expr(phase)
    if name == "id":
        return (), _ZERO_EXPR
    if name == "u":
        theta, phi, lam = p
        return (
            _fast_op("p", q, (lam,)),
            _fast_op("ry", q, (theta,)),
            _fast_op("p", q, (phi,)),
        ), _ZERO_EXPR
    if name in _U_ANGLES:
        return (_fast_op("u", q, _U_ANGLES[name]),), _ZERO_EXPR
    if name in _Z_ANGLES:
        return (_fast_op("p", q, _Z_ANGLES[name]),), _ZERO_EXPR
    if "u" in basis and name in {"rx", "ry", "rz", "p"}:
        angle = p[0]
        if name == "rx":
            return (_fast_op("u", q, (angle, _EXPR_NEG_HALF_PI, _EXPR_HALF_PI)),), _ZERO_EXPR
        if name == "ry":
            return (_fast_op("u", q, (angle, _ZERO_EXPR, _ZERO_EXPR)),), _ZERO_EXPR
        return (_fast_op("u", q, (_ZERO_EXPR, _ZERO_EXPR, angle)),), _scale_expr(
            angle, -0.5
        ) if name == "rz" else _ZERO_EXPR
    if name in {"sx", "sxdg"}:
        middle = "s" if name == "sx" else "sdg"
        return (_fast_op("h", q), _fast_op(middle, q), _fast_op("h", q)), _ZERO_EXPR
    if name == "rz":
        return (_fast_op("p", q, p),), _scale_expr(p[0], -0.5)
    if name == "p":
        return (_fast_op("rz", q, p),), _scale_expr(p[0], 0.5)
    if name in {"rx", "ry"}:
        if "sx" in basis and ("rz" in basis or "p" in basis):
            theta_plus_pi = p[0] + _EXPR_PI
            if name == "rx":
                return (
                    _fast_op("rz", q, (_EXPR_HALF_PI,)),
                    _fast_op("sx", q),
                    _fast_op("rz", q, (theta_plus_pi,)),
                    _fast_op("sx", q),
                    _fast_op("rz", q, (_EXPR_HALF_PI,)),
                ), _EXPR_HALF_PI
            return (
                _fast_op("sx", q),
                _fast_op("rz", q, (theta_plus_pi,)),
                _fast_op("sx", q),
                _fast_op("rz", q, (_EXPR_PI,)),
            ), _EXPR_HALF_PI
        first_p, last_p = (
            (_P_HALF_PI, _P_NEG_HALF_PI) if name == "rx" else (_P_NEG_HALF_PI, _P_HALF_PI)
        )
        other = "ry" if name == "rx" else "rx"
        return (
            _fast_op("p", q, first_p),
            _fast_op(other, q, p),
            _fast_op("p", q, last_p),
        ), _ZERO_EXPR
    if name == "swap":
        a, b = q
        qab, qba = (a, b), (b, a)
        return (_fast_op("cx", qab), _fast_op("cx", qba), _fast_op("cx", qab)), _ZERO_EXPR
    if name == "cx":
        a, b = q
        qb = (b,)
        return (_fast_op("h", qb), _fast_op("cz", q), _fast_op("h", qb)), _ZERO_EXPR
    if name == "cy":
        a, b = q
        qb = (b,)
        return (_fast_op("sdg", qb), _fast_op("cx", q), _fast_op("s", qb)), _ZERO_EXPR
    if name == "cz":
        a, b = q
        qb = (b,)
        return (_fast_op("h", qb), _fast_op("cx", q), _fast_op("h", qb)), _ZERO_EXPR
    if name == "ccx":
        a, b, t = q
        qa, qb, qt = (a,), (b,), (t,)
        qbt, qat, qab = (b, t), (a, t), (a, b)
        return (
            _fast_op("h", qt),
            _fast_op("cx", qbt),
            _fast_op("tdg", qt),
            _fast_op("cx", qat),
            _fast_op("t", qt),
            _fast_op("cx", qbt),
            _fast_op("tdg", qt),
            _fast_op("cx", qat),
            _fast_op("t", qb),
            _fast_op("t", qt),
            _fast_op("h", qt),
            _fast_op("cx", qab),
            _fast_op("t", qa),
            _fast_op("tdg", qb),
            _fast_op("cx", qab),
        ), _ZERO_EXPR
    if name in {"rxx", "ryy", "rzz"}:
        a, b = q
        cx_ab = _fast_op("cx", q)
        center = (cx_ab, _fast_op("rz", (b,), p), cx_ab)
        if name == "rzz":
            return center, _ZERO_EXPR
        qa, qb = (a,), (b,)
        ha, hb = _fast_op("h", qa), _fast_op("h", qb)
        if name == "rxx":
            return (ha, hb) + center + (ha, hb), _ZERO_EXPR
        return (
            (_fast_op("sdg", qa), _fast_op("sdg", qb), ha, hb)
            + center
            + (ha, hb, _fast_op("s", qa), _fast_op("s", qb))
        ), _ZERO_EXPR
    if name in {"cry", "crz"}:
        a, b = q
        axis = name[1:]
        half = _scale_expr(p[0], 0.5)
        neg_half = _neg_expr(half)
        qb = (b,)
        cx_ab = _fast_op("cx", q)
        return (
            _fast_op(axis, qb, (half,)),
            cx_ab,
            _fast_op(axis, qb, (neg_half,)),
            cx_ab,
        ), _ZERO_EXPR
    if name == "crx":
        a, b = q
        hb = _fast_op("h", (b,))
        return (hb, _fast_op("crz", q, p), hb), _ZERO_EXPR
    if name == "cp":
        a, b = q
        half = _scale_expr(p[0], 0.5)
        neg_half = _neg_expr(half)
        qa, qb = (a,), (b,)
        cx_ab = _fast_op("cx", q)
        return (
            _fast_op("p", qa, (half,)),
            _fast_op("p", qb, (half,)),
            cx_ab,
            _fast_op("p", qb, (neg_half,)),
            cx_ab,
        ), _ZERO_EXPR
    if name == "ch":
        return (_fast_op("cz", q), _fast_op("cry", q, _P_HALF_PI)), _ZERO_EXPR
    if name == "cswap":
        c, a, b = q
        cx_ba = _fast_op("cx", (b, a))
        return (cx_ba, _fast_op("ccx", (c, a, b)), cx_ba), _ZERO_EXPR
    if name == "iswap":
        a, b = q
        return (
            _fast_op("swap", q),
            _fast_op("s", (a,)),
            _fast_op("s", (b,)),
            _fast_op("cz", q),
        ), _ZERO_EXPR
    raise conversion_error("DECOMPOSITION_UNAVAILABLE", f"Cannot lower gate {name!r}.")


def _compile_static_plan(name: str, basis: frozenset[str]):
    """Compile and cache a flat lowering template for a non-parameterized gate."""
    key = (name, basis)
    cached = _STATIC_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    arity = _STATIC_ARITY[name]
    dummy = _fast_op(name, tuple(range(arity)))
    steps = []
    phase = 0.0
    error_msg = None

    def expand(op, ancestors):
        nonlocal phase, error_msg
        nm = op.name
        if nm in basis:
            qs = op.qubits
            nq = len(qs)
            if nq == 1:
                steps.append((1, nm, qs[0], op.params))
            elif nq == 2:
                steps.append((2, nm, qs[0], qs[1], op.params))
            else:
                steps.append((3, nm, qs[0], qs[1], qs[2], op.params))
            return
        if nm in ancestors:
            error_msg = f"Gate {nm!r} cannot be expressed in this basis."
            return
        try:
            children, delta = _rule(op, basis)
        except ConversionError as exc:
            error_msg = exc.diagnostics[0].message if exc.diagnostics else str(exc)
            return
        if not _is_zero_expr(delta):
            phase += delta.constant
        nxt = ancestors | {nm}
        for child in children:
            expand(child, nxt)
            if error_msg is not None:
                return

    expand(dummy, frozenset())
    result = error_msg if error_msg is not None else (tuple(steps), phase)
    if len(_STATIC_PLAN_CACHE) >= 4096:
        _STATIC_PLAN_CACHE.clear()
    _STATIC_PLAN_CACHE[key] = result
    return result


def _operation_location(path):
    if len(path) == 1:
        return f"operations[{path[0]}]"
    return f"operations[{path[0]}]" + "".join(
        f".blocks[{block}].operations[{index}]"
        for block, index in zip(path[1::2], path[2::2], strict=True)
    )


def _check_circuit_limits(circuit, *, max_operations=None, max_depth=None):
    """Bound work before recursive transforms or parameter traversal start."""
    _require_circuit(circuit)
    if max_operations is None:
        from ._serialization import circuit_operation_budget

        max_operations = circuit_operation_budget()
    integer(max_operations, "max_operations")
    if max_depth is not None:
        integer(max_depth, "max_depth")
    ops = circuit.operations
    n_ops = len(ops)
    if n_ops > max_operations:
        raise conversion_error(
            "DECOMPOSITION_LIMIT",
            "Circuit exceeds max_operations.",
            _operation_location((max_operations,)),
        )
    pending = None
    for index, op in enumerate(ops):
        if op.blocks:
            if pending is None:
                pending = []
            for i, block in enumerate(op.blocks):
                pending.append((block, (None, index, i), 1))
    if pending is None:
        return
    if max_depth is None:
        for _ in circuit._postorder_blocks():
            pass
    depth_ceiling = max_depth
    count = n_ops
    while pending:
        body, prefix, depth = pending.pop()
        if depth_ceiling is not None and depth > depth_ceiling:
            raise conversion_error(
                "CONTROL_DEPTH_LIMIT",
                "Circuit exceeds max_depth.",
                _operation_location(operation_path(prefix)[:-1]),
            )
        b_ops = body.operations
        bn = len(b_ops)
        if count + bn > max_operations:
            raise conversion_error(
                "DECOMPOSITION_LIMIT",
                "Circuit exceeds max_operations.",
                _operation_location(operation_path(prefix, max_operations - count)),
            )
        count += bn
        next_depth = depth + 1
        for index, op in enumerate(b_ops):
            if op.blocks:
                for i, block in enumerate(op.blocks):
                    pending.append((block, (prefix, index, i), next_depth))


def _fold_phase(
    base_phase: Expression, const_delta: float, sym_deltas: list[Expression]
) -> Expression:
    phase = base_phase
    if const_delta != 0.0:
        if phase.op is None:
            phase = _add_affine(phase, _make_const_expr(const_delta))
        else:
            phase = phase + _make_const_expr(const_delta)
    if sym_deltas:
        sym_sum = _sum_angles(sym_deltas)
        if phase.op is None and sym_sum.op is None:
            phase = _add_affine(phase, sym_sum)
        else:
            phase = phase + sym_sum
    return phase


def decompose(
    circuit: Circuit, *, basis=PORTABLE_BASIS, max_operations=None, max_depth=None
) -> Circuit:
    """Lower to a requested gate set, preserving symbolic angles and full phase.

    Barriers and measurements are retained. A cyclic or unavailable decomposition
    fails explicitly. No approximation or phase-modulo simplification is applied.
    """
    if isinstance(basis, (str, bytes)):
        raise ValidationError("Provide a collection of unitary gate names for basis.")
    basis = frozenset(basis)
    if not basis or basis - UNITARY_GATES:
        raise ValidationError(
            "basis must be a nonempty collection of supported unitary gate names."
        )
    if max_operations is None:
        from ._serialization import circuit_operation_budget

        max_operations = circuit_operation_budget()
    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    if basis == UNITARY_GATES:
        return circuit
    count = 0
    empty_ancestors = frozenset()
    has_u = "u" in basis
    has_p = "p" in basis
    has_ry = "ry" in basis
    has_rz = "rz" in basis
    has_cx = "cx" in basis
    static_cache: dict[str, tuple[tuple, float] | str] = {}
    static_arity = _STATIC_ARITY
    unitary_gates = UNITARY_GATES

    def lower(body, prefix):
        nonlocal count
        output = []
        out_append = output.append
        const_phase = 0.0
        sym_deltas = []
        changed = False

        def add_delta(delta: Expression):
            nonlocal const_phase
            if delta.op is None and not delta.terms:
                const_phase += delta.constant
            else:
                sym_deltas.append(delta)

        def emit_general(op, ancestors, index):
            nonlocal count, changed
            name = op.name
            if name in basis or name not in unitary_gates:
                count += 1
                if count > max_operations:
                    path = (index,) if not prefix else prefix + (index,)
                    raise conversion_error(
                        "DECOMPOSITION_LIMIT",
                        "Expanded circuit exceeds max_operations.",
                        _operation_location(path),
                    )
                if op.blocks:
                    path = (index,) if not prefix else prefix + (index,)
                    blocks = []
                    for i, block in enumerate(op.blocks):
                        blocks.append((yield (block, path + (i,))))
                    new_blocks = tuple(blocks)
                    if any(nb is not ob for nb, ob in zip(new_blocks, op.blocks, strict=False)):
                        op = replace(op, blocks=new_blocks)
                        changed = True
                out_append(op)
                return
            if name in ancestors:
                path = (index,) if not prefix else prefix + (index,)
                raise conversion_error(
                    "DECOMPOSITION_UNAVAILABLE",
                    f"Gate {name!r} cannot be expressed in this basis.",
                    _operation_location(path),
                )
            try:
                children, delta = _rule(op, basis)
            except ConversionError as exc:
                path = (index,) if not prefix else prefix + (index,)
                loc = _operation_location(path)
                raise ConversionError(
                    tuple(replace(d, location=loc) for d in exc.diagnostics)
                ) from exc
            changed = True
            if not _is_zero_expr(delta):
                add_delta(delta)
            next_ancestors = ancestors | {name}
            for child in children:
                yield from emit_general(child, next_ancestors, index)

        for index, op in enumerate(body.operations):
            name = op.name
            if name in basis or name not in unitary_gates:
                count += 1
                if count > max_operations:
                    path = (index,) if not prefix else prefix + (index,)
                    raise conversion_error(
                        "DECOMPOSITION_LIMIT",
                        "Expanded circuit exceeds max_operations.",
                        _operation_location(path),
                    )
                if op.blocks:
                    path = (index,) if not prefix else prefix + (index,)
                    blocks = []
                    for i, block in enumerate(op.blocks):
                        blocks.append((yield (block, path + (i,))))
                    new_blocks = tuple(blocks)
                    if any(nb is not ob for nb, ob in zip(new_blocks, op.blocks, strict=False)):
                        op = replace(op, blocks=new_blocks)
                        changed = True
                out_append(op)
                continue

            # Fast path 1: pre-compiled static gate template.
            if name in static_arity:
                plan = static_cache.get(name)
                if plan is None:
                    plan = _compile_static_plan(name, basis)
                    static_cache[name] = plan
                if type(plan) is str:
                    path = (index,) if not prefix else prefix + (index,)
                    raise conversion_error(
                        "DECOMPOSITION_UNAVAILABLE",
                        plan,
                        _operation_location(path),
                    )
                steps, d_phase = plan
                count += len(steps)
                if count > max_operations:
                    path = (index,) if not prefix else prefix + (index,)
                    raise conversion_error(
                        "DECOMPOSITION_LIMIT",
                        "Expanded circuit exceeds max_operations.",
                        _operation_location(path),
                    )
                changed = True
                const_phase += d_phase
                qs = op.qubits
                for step in steps:
                    arity = step[0]
                    if arity == 1:
                        out_append(_fast_op(step[1], (qs[step[2]],), step[3]))
                    elif arity == 2:
                        out_append(_fast_op(step[1], (qs[step[2]], qs[step[3]]), step[4]))
                    else:
                        out_append(
                            _fast_op(step[1], (qs[step[2]], qs[step[3]], qs[step[4]]), step[5])
                        )
                continue

            # Fast path 2: common single- and two-qubit parameterized gates.
            if not has_u:
                if name == "rz" and has_p:
                    count += 1
                    if count > max_operations:
                        path = (index,) if not prefix else prefix + (index,)
                        raise conversion_error(
                            "DECOMPOSITION_LIMIT",
                            "Expanded circuit exceeds max_operations.",
                            _operation_location(path),
                        )
                    changed = True
                    p0 = op.params[0]
                    out_append(_fast_op("p", op.qubits, op.params))
                    if p0.op is None and not p0.terms:
                        const_phase += p0.constant * -0.5
                    else:
                        sym_deltas.append(_scale_expr(p0, -0.5))
                    continue
                if name == "p" and has_rz:
                    count += 1
                    if count > max_operations:
                        path = (index,) if not prefix else prefix + (index,)
                        raise conversion_error(
                            "DECOMPOSITION_LIMIT",
                            "Expanded circuit exceeds max_operations.",
                            _operation_location(path),
                        )
                    changed = True
                    p0 = op.params[0]
                    out_append(_fast_op("rz", op.qubits, op.params))
                    if p0.op is None and not p0.terms:
                        const_phase += p0.constant * 0.5
                    else:
                        sym_deltas.append(_scale_expr(p0, 0.5))
                    continue
                if name == "rx" and has_p and has_ry:
                    count += 3
                    if count > max_operations:
                        path = (index,) if not prefix else prefix + (index,)
                        raise conversion_error(
                            "DECOMPOSITION_LIMIT",
                            "Expanded circuit exceeds max_operations.",
                            _operation_location(path),
                        )
                    changed = True
                    qs = op.qubits
                    out_append(_fast_op("p", qs, _P_HALF_PI))
                    out_append(_fast_op("ry", qs, op.params))
                    out_append(_fast_op("p", qs, _P_NEG_HALF_PI))
                    continue
                if name == "rzz" and has_cx and (has_rz or has_p):
                    count += 3
                    if count > max_operations:
                        path = (index,) if not prefix else prefix + (index,)
                        raise conversion_error(
                            "DECOMPOSITION_LIMIT",
                            "Expanded circuit exceeds max_operations.",
                            _operation_location(path),
                        )
                    changed = True
                    qs = op.qubits
                    cx_op = _fast_op("cx", qs)
                    out_append(cx_op)
                    if has_rz:
                        out_append(_fast_op("rz", (qs[1],), op.params))
                    else:
                        p0 = op.params[0]
                        out_append(_fast_op("p", (qs[1],), op.params))
                        if p0.op is None and not p0.terms:
                            const_phase += p0.constant * -0.5
                        else:
                            sym_deltas.append(_scale_expr(p0, -0.5))
                    out_append(cx_op)
                    continue
                if name == "u" and has_p and has_ry:
                    count += 3
                    if count > max_operations:
                        path = (index,) if not prefix else prefix + (index,)
                        raise conversion_error(
                            "DECOMPOSITION_LIMIT",
                            "Expanded circuit exceeds max_operations.",
                            _operation_location(path),
                        )
                    changed = True
                    qs = op.qubits
                    theta, phi, lam = op.params
                    out_append(_fast_op("p", qs, (lam,)))
                    out_append(_fast_op("ry", qs, (theta,)))
                    out_append(_fast_op("p", qs, (phi,)))
                    continue

            yield from emit_general(op, empty_ancestors, index)

        if not changed:
            return body
        phase = _fold_phase(body.global_phase, const_phase, sym_deltas)
        return body._spawn(OperationBuffer.from_tuple(tuple(output)), global_phase=phase)

    return run_frames(lower, circuit, ())


def inverse(circuit: Circuit) -> Circuit:
    _require_circuit(circuit)
    if circuit.has_effects:
        raise ValidationError(
            "Quantum channels, reset, measurement and classical control have no unitary inverse."
        )
    ops = circuit.operations
    operations = []
    out_append = operations.append
    sym_neg_memo: dict[int, Expression] = {}
    self_inv = _SELF_INVERSE
    adjoint = _ADJOINT
    rotations = _ROTATIONS
    fast_basis = _PORTABLE_OR_BARRIER
    fast_ok = True

    for op in reversed(ops):
        name = op.name
        if name not in fast_basis:
            fast_ok = False
            break
        if name in self_inv or name == "barrier":
            out_append(op)
        elif name in rotations:
            p0 = op.params[0]
            if p0.op is None and not p0.terms:
                c = -p0.constant
                neg = _ZERO_EXPR if c == 0.0 else _make_const_expr(c)
            else:
                pid = id(p0)
                neg = sym_neg_memo.get(pid)
                if neg is None:
                    neg = _neg_expr(p0)
                    sym_neg_memo[pid] = neg
            out_append(_fast_op(name, op.qubits, (neg,)))
        elif name in adjoint:
            out_append(_fast_op(adjoint[name], op.qubits))
        elif name == "unitary":
            mat = op.matrix
            inv_mat = tuple(tuple(z.conjugate() for z in col) for col in zip(*mat, strict=False))
            out_append(_fast_op("unitary", op.qubits, matrix=inv_mat))
        else:
            fast_ok = False
            break

    if fast_ok:
        return circuit._spawn(
            OperationBuffer.from_tuple(tuple(operations)),
            global_phase=_neg_expr(circuit.global_phase),
        )

    lowered = decompose(circuit)
    operations = []
    out_append = operations.append
    sym_neg_memo.clear()
    for op in reversed(lowered.operations):
        name = op.name
        if name in self_inv or name == "barrier":
            out_append(op)
        elif name in rotations:
            p0 = op.params[0]
            if p0.op is None and not p0.terms:
                c = -p0.constant
                neg = _ZERO_EXPR if c == 0.0 else _make_const_expr(c)
            else:
                pid = id(p0)
                neg = sym_neg_memo.get(pid)
                if neg is None:
                    neg = _neg_expr(p0)
                    sym_neg_memo[pid] = neg
            out_append(_fast_op(name, op.qubits, (neg,)))
        elif name in adjoint:
            out_append(_fast_op(adjoint[name], op.qubits))
        elif name == "unitary":
            mat = op.matrix
            inv_mat = tuple(tuple(z.conjugate() for z in col) for col in zip(*mat, strict=False))
            out_append(_fast_op("unitary", op.qubits, matrix=inv_mat))
        else:
            raise ValidationError(f"No inverse rule for {name!r}.")
    return lowered._spawn(
        OperationBuffer.from_tuple(tuple(operations)),
        global_phase=_neg_expr(lowered.global_phase),
    )


def simplify(circuit: Circuit) -> Circuit:
    """Cancel inverses and combine equal-axis rotations with exact global phase.

    Uses a single-pass per-qubit frontier DAG to cancel inverse pairs, fuse
    same-axis rotations, and commute Z-diagonal / CX-target gates in O(G) time.
    A rotation of 2*pi is retained because it may carry a global minus sign.
    There are no tolerance-based removals and no cancellation across barriers.
    """
    _require_circuit(circuit)
    transformed = {}
    for body in circuit._postorder_blocks():
        transformed[id(body)] = _simplify(body, transformed)
    return transformed[id(circuit)]


def _simplify(circuit: Circuit, transformed) -> Circuit:
    ops = circuit.operations
    if not ops:
        return circuit

    num_qubits = circuit.num_qubits
    dense = num_qubits <= _DENSE_QUBIT_LIMIT
    if dense:
        stacks: list[list[int]] | dict[int, list[int]] = [[] for _ in range(num_qubits)]
    else:
        stacks = {}

    def get_stack(q: int) -> list[int]:
        if dense:
            return stacks[q]  # type: ignore[index]
        st = stacks.get(q)  # type: ignore[union-attr]
        if st is None:
            st = []
            stacks[q] = st  # type: ignore[index]
        return st

    def clear_all_stacks() -> None:
        if dense:
            for st in stacks:  # type: ignore[union-attr]
                if st:
                    st.clear()
        else:
            stacks.clear()  # type: ignore[union-attr]

    nodes: list[Operation | _RotationRun | None] = []
    nodes_append = nodes.append
    changed = False
    has_runs = False
    rotations = _ROTATIONS
    self_inv = _SELF_INVERSE
    adjoint = _ADJOINT
    sym_2q = _SYMMETRIC_2Q
    z_diag_1q = _Z_DIAG_1Q
    z_diag_1q_or_all = _Z_DIAG_1Q_OR_ALL
    z_diag_ctrl1 = _Z_DIAG_CTRL1
    z_diag_ctrl2 = _Z_DIAG_CTRL2
    x_diag_1q = _X_DIAG_1Q
    x_diag_1q_or_rxx = _X_DIAG_1Q_OR_RXX
    comm_2q = _COMMUTABLE_2Q
    unitary_gates = UNITARY_GATES
    lookback = _FRONTIER_LOOKBACK
    rot_run_cls = _RotationRun

    for op in ops:
        if op.blocks:
            new_blocks = tuple(transformed[id(b)] for b in op.blocks)
            if any(nb is not ob for nb, ob in zip(new_blocks, op.blocks, strict=False)):
                op = replace(op, blocks=new_blocks)
                changed = True
            nodes_append(op)
            clear_all_stacks()
            continue

        name = op.name
        if name == "id":
            changed = True
            continue

        qs = op.qubits
        nq = len(qs)

        if name == "barrier" or name == "unitary" or name not in unitary_gates:
            nodes_append(op)
            if nq:
                if dense:
                    for q in qs:
                        st = stacks[q]  # type: ignore[index]
                        if st:
                            st.clear()
                else:
                    for q in qs:
                        st = stacks.get(q)  # type: ignore[union-attr]
                        if st:
                            st.clear()
            else:
                clear_all_stacks()
            continue

        if name == "u":
            p0, p1, p2 = op.params
            if (
                p0.op is None
                and not p0.terms
                and p0.constant == 0.0
                and p1.op is None
                and not p1.terms
                and p1.constant == 0.0
                and p2.op is None
                and not p2.terms
                and p2.constant == 0.0
            ):
                changed = True
                continue
            idx = len(nodes)
            nodes_append(op)
            (stacks[qs[0]] if dense else get_stack(qs[0])).append(idx)  # type: ignore[index]
            continue

        is_rot = name in rotations
        if is_rot:
            angle0 = op.params[0]
            if angle0.op is None and not angle0.terms and angle0.constant == 0.0:
                changed = True
                continue

        if nq == 1:
            q0 = qs[0]
            st = stacks[q0] if dense else get_stack(q0)  # type: ignore[index]
            if st:
                is_z = name in z_diag_1q
                is_x = name in x_diag_1q
                pos = len(st) - 1
                min_pos = pos - lookback if pos > lookback else 0
                matched = False
                while pos >= min_pos:
                    prev_idx = st[pos]
                    prev = nodes[prev_idx]
                    if has_runs and type(prev) is rot_run_cls:
                        prev_op = prev.operation
                        if is_rot and prev_op.name == name and len(prev_op.qubits) == 1:
                            changed = True
                            prev.angles.append(angle0)
                            matched = True
                            break
                    else:
                        prev_op = prev
                        p_name = prev_op.name
                        if len(prev_op.qubits) == 1:
                            if is_rot:
                                if p_name == name:
                                    changed = True
                                    pa0 = prev_op.params[0]
                                    if pa0.op is None and angle0.op is None:
                                        if not pa0.terms and not angle0.terms:
                                            c = pa0.constant + angle0.constant
                                            if c == 0.0:
                                                nodes[prev_idx] = None
                                                del st[pos]
                                            elif isfinite(c):
                                                nodes[prev_idx] = _fast_op(
                                                    name, qs, (_make_const_expr(c),)
                                                )
                                            else:
                                                nodes[prev_idx] = _fast_op(
                                                    name, qs, (pa0 + angle0,)
                                                )
                                        else:
                                            merged = _add_affine(pa0, angle0)
                                            if (
                                                merged.op is None
                                                and not merged.terms
                                                and merged.constant == 0.0
                                            ):
                                                nodes[prev_idx] = None
                                                del st[pos]
                                            else:
                                                nodes[prev_idx] = _fast_op(name, qs, (merged,))
                                    else:
                                        nodes[prev_idx] = rot_run_cls(prev_op, [pa0, angle0])
                                        has_runs = True
                                    matched = True
                                    break
                            elif (name == p_name and name in self_inv) or adjoint.get(
                                p_name
                            ) == name:
                                nodes[prev_idx] = None
                                del st[pos]
                                changed = True
                                matched = True
                                break
                    p_name = prev_op.name
                    if is_z:
                        if p_name in z_diag_1q_or_all:
                            pos -= 1
                            continue
                        if p_name in z_diag_ctrl1 and prev_op.qubits[0] == q0:
                            pos -= 1
                            continue
                        if p_name in z_diag_ctrl2:
                            pqs = prev_op.qubits
                            if pqs[0] == q0 or pqs[1] == q0:
                                pos -= 1
                                continue
                    elif is_x:
                        if p_name in x_diag_1q_or_rxx:
                            pos -= 1
                            continue
                        if p_name == "cx" and prev_op.qubits[1] == q0:
                            pos -= 1
                            continue
                        if p_name == "ccx" and prev_op.qubits[2] == q0:
                            pos -= 1
                            continue
                    break
                if matched:
                    continue

            idx = len(nodes)
            nodes_append(op)
            st.append(idx)
            continue

        if nq == 2:
            qa, qb = qs
            st_a = stacks[qa] if dense else get_stack(qa)  # type: ignore[index]
            st_b = stacks[qb] if dense else get_stack(qb)  # type: ignore[index]
            if st_a and st_b:
                pa = st_a[-1]
                pb = st_b[-1]
                pos_a = len(st_a) - 1
                pos_b = len(st_b) - 1
                if pa != pb and name in comm_2q:
                    if name == "cx":
                        comm_a, comm_b = z_diag_1q, x_diag_1q
                    elif name == "rxx":
                        comm_a, comm_b = x_diag_1q, x_diag_1q
                    else:
                        comm_a, comm_b = z_diag_1q, z_diag_1q

                    min_a = pos_a - 8 if pos_a > 8 else 0
                    while pos_a >= min_a:
                        cand = nodes[st_a[pos_a]]
                        c_op = cand.operation if (has_runs and type(cand) is rot_run_cls) else cand
                        if len(c_op.qubits) == 1 and c_op.name in comm_a:
                            pos_a -= 1
                        else:
                            break
                    min_b = pos_b - 8 if pos_b > 8 else 0
                    while pos_b >= min_b:
                        cand = nodes[st_b[pos_b]]
                        c_op = cand.operation if (has_runs and type(cand) is rot_run_cls) else cand
                        if len(c_op.qubits) == 1 and c_op.name in comm_b:
                            pos_b -= 1
                        else:
                            break
                    if pos_a >= 0 and pos_b >= 0:
                        pa = st_a[pos_a]
                        pb = st_b[pos_b]
                    else:
                        pa = -1
                        pb = -2

                if pa == pb and pa >= 0:
                    prev = nodes[pa]
                    if has_runs and type(prev) is rot_run_cls:
                        prev_op = prev.operation
                        if (
                            is_rot
                            and prev_op.name == name
                            and (
                                prev_op.qubits == qs
                                or (name in sym_2q and prev_op.qubits == (qb, qa))
                            )
                        ):
                            changed = True
                            prev.angles.append(angle0)
                            continue
                    elif prev.name == name and (
                        prev.qubits == qs or (name in sym_2q and prev.qubits == (qb, qa))
                    ):
                        if is_rot:
                            changed = True
                            pa0 = prev.params[0]
                            if pa0.op is None and angle0.op is None:
                                if not pa0.terms and not angle0.terms:
                                    c = pa0.constant + angle0.constant
                                    if c == 0.0:
                                        nodes[pa] = None
                                        del st_a[pos_a]
                                        del st_b[pos_b]
                                    elif isfinite(c):
                                        nodes[pa] = _fast_op(
                                            name, prev.qubits, (_make_const_expr(c),)
                                        )
                                    else:
                                        nodes[pa] = _fast_op(name, prev.qubits, (pa0 + angle0,))
                                else:
                                    merged = _add_affine(pa0, angle0)
                                    if (
                                        merged.op is None
                                        and not merged.terms
                                        and merged.constant == 0.0
                                    ):
                                        nodes[pa] = None
                                        del st_a[pos_a]
                                        del st_b[pos_b]
                                    else:
                                        nodes[pa] = _fast_op(name, prev.qubits, (merged,))
                            else:
                                nodes[pa] = rot_run_cls(prev, [pa0, angle0])
                                has_runs = True
                            continue
                        if name in self_inv:
                            nodes[pa] = None
                            del st_a[pos_a]
                            del st_b[pos_b]
                            changed = True
                            continue

            idx = len(nodes)
            nodes_append(op)
            st_a.append(idx)
            st_b.append(idx)
            continue

        # 3-qubit gates (ccx, cswap)
        qa, qb, qc = qs
        st_a = stacks[qa] if dense else get_stack(qa)  # type: ignore[index]
        st_b = stacks[qb] if dense else get_stack(qb)  # type: ignore[index]
        st_c = stacks[qc] if dense else get_stack(qc)  # type: ignore[index]
        if st_a and st_b and st_c:
            pa = st_a[-1]
            if pa == st_b[-1] and pa == st_c[-1]:
                prev = nodes[pa]
                if (
                    (not has_runs or type(prev) is not rot_run_cls)
                    and name in self_inv
                    and prev.name == name
                    and prev.qubits == qs
                ):
                    nodes[pa] = None
                    st_a.pop()
                    st_b.pop()
                    st_c.pop()
                    changed = True
                    continue

        idx = len(nodes)
        nodes_append(op)
        st_a.append(idx)
        st_b.append(idx)
        st_c.append(idx)

    if not changed:
        return circuit
    if not has_runs:
        final_ops = tuple(item for item in nodes if item is not None)
        return circuit._spawn(OperationBuffer.from_tuple(final_ops))

    final_list = []
    final_append = final_list.append
    for item in nodes:
        if item is None:
            continue
        if type(item) is rot_run_cls:
            orig_op = item.operation
            final_append(_fast_op(orig_op.name, orig_op.qubits, (_sum_angles(item.angles),)))
        else:
            final_append(item)
    return circuit._spawn(OperationBuffer.from_tuple(tuple(final_list)))


_INV_SQRT2 = 0.7071067811865475
_T_PHASE = complex(_INV_SQRT2, _INV_SQRT2)
_TDG_PHASE = complex(_INV_SQRT2, -_INV_SQRT2)
_SX_DIAG = complex(0.5, 0.5)
_SX_OFF = complex(0.5, -0.5)
_STATIC_1Q_MATRICES: dict[str, tuple[complex, complex, complex, complex]] = {
    "id": (1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j),
    "x": (0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 0.0j),
    "y": (0.0j, -1.0j, 1.0j, 0.0j),
    "z": (1.0 + 0.0j, 0.0j, 0.0j, -1.0 + 0.0j),
    "h": (_INV_SQRT2 + 0.0j, _INV_SQRT2 + 0.0j, _INV_SQRT2 + 0.0j, -_INV_SQRT2 + 0.0j),
    "s": (1.0 + 0.0j, 0.0j, 0.0j, 1.0j),
    "sdg": (1.0 + 0.0j, 0.0j, 0.0j, -1.0j),
    "t": (1.0 + 0.0j, 0.0j, 0.0j, _T_PHASE),
    "tdg": (1.0 + 0.0j, 0.0j, 0.0j, _TDG_PHASE),
    "sx": (_SX_DIAG, _SX_OFF, _SX_OFF, _SX_DIAG),
    "sxdg": (_SX_OFF, _SX_DIAG, _SX_DIAG, _SX_OFF),
}


def _1q_op_matrix(op: Operation) -> tuple[complex, complex, complex, complex] | None:
    """Return exact 2x2 matrix (u00, u01, u10, u11) for a constant 1-qubit gate, or None."""
    name = op.name
    static = _STATIC_1Q_MATRICES.get(name)
    if static is not None:
        return static
    if name == "unitary":
        mat = op.matrix
        return (mat[0][0], mat[0][1], mat[1][0], mat[1][1])
    params = op.params
    if not params:
        return None
    if name == "u":
        p0, p1, p2 = params
        if (
            p0.op is not None
            or p0.terms
            or p1.op is not None
            or p1.terms
            or p2.op is not None
            or p2.terms
        ):
            return None
        half = 0.5 * p0.constant
        ct, st = cos(half), sin(half)
        phi, lam = p1.constant, p2.constant
        pl = phi + lam
        return (
            complex(ct, 0.0),
            -complex(cos(lam), sin(lam)) * st,
            complex(cos(phi), sin(phi)) * st,
            complex(cos(pl), sin(pl)) * ct,
        )
    p0 = params[0]
    if p0.op is not None or p0.terms:
        return None
    ang = p0.constant
    if name == "p":
        return (1.0 + 0.0j, 0.0j, 0.0j, complex(cos(ang), sin(ang)))
    half = 0.5 * ang
    c, s = cos(half), sin(half)
    if name == "rz":
        return (complex(c, -s), 0.0j, 0.0j, complex(c, s))
    if name == "rx":
        return (complex(c, 0.0), complex(0.0, -s), complex(0.0, -s), complex(c, 0.0))
    if name == "ry":
        return (complex(c, 0.0), complex(-s, 0.0), complex(s, 0.0), complex(c, 0.0))
    return None


def fuse_1q_gates(circuit: Circuit) -> Circuit:
    """Fuse consecutive constant 1-qubit runs per wire into single U gates with exact phase."""
    _require_circuit(circuit)
    transformed = {}
    for body in circuit._postorder_blocks():
        transformed[id(body)] = _fuse_1q_gates(body, transformed)
    return transformed[id(circuit)]


def _fuse_1q_gates(circuit: Circuit, transformed) -> Circuit:
    ops = circuit.operations
    if not ops:
        return circuit

    num_qubits = circuit.num_qubits
    dense = num_qubits <= _DENSE_QUBIT_LIMIT
    pending: (
        list[tuple[list[Operation], tuple[complex, complex, complex, complex]] | None]
        | dict[int, tuple[list[Operation], tuple[complex, complex, complex, complex]]]
    ) = ([None] * num_qubits) if dense else {}
    output: list[Operation] = []
    out_append = output.append
    const_phase = 0.0
    changed = False

    def flush_qubit(q: int) -> None:
        nonlocal const_phase, changed
        if dense:
            entry = pending[q]  # type: ignore[index]
            if entry is None:
                return
            pending[q] = None  # type: ignore[index]
        else:
            entry = pending.pop(q, None)  # type: ignore[union-attr]
            if entry is None:
                return
        run_ops, (m00, m01, m10, m11) = entry
        if len(run_ops) == 1:
            out_append(run_ops[0])
            return
        changed = True
        theta, phi, lam, phase = _decompose_1q_matrix_to_u_params(m00, m01, m10, m11)
        const_phase += phase
        out_append(
            _fast_op(
                "u",
                (q,),
                (_make_const_expr(theta), _make_const_expr(phi), _make_const_expr(lam)),
            )
        )

    def flush_all() -> None:
        if dense:
            for q in range(num_qubits):
                if pending[q] is not None:  # type: ignore[index]
                    flush_qubit(q)
        else:
            for q in tuple(pending):  # type: ignore[arg-type]
                flush_qubit(q)

    for op in ops:
        if op.blocks:
            flush_all()
            new_blocks = tuple(transformed[id(b)] for b in op.blocks)
            if any(nb is not ob for nb, ob in zip(new_blocks, op.blocks, strict=False)):
                op = replace(op, blocks=new_blocks)
                changed = True
            out_append(op)
            continue

        qs = op.qubits
        if len(qs) == 1 and op.name in UNITARY_GATES:
            mat = _1q_op_matrix(op)
            if mat is not None:
                q0 = qs[0]
                entry = pending[q0] if dense else pending.get(q0)  # type: ignore[index, union-attr]
                if entry is None:
                    pending[q0] = ([op], mat)  # type: ignore[index]
                else:
                    run_ops, (a00, a01, a10, a11) = entry
                    b00, b01, b10, b11 = mat
                    run_ops.append(op)
                    pending[q0] = (  # type: ignore[index]
                        run_ops,
                        (
                            b00 * a00 + b01 * a10,
                            b00 * a01 + b01 * a11,
                            b10 * a00 + b11 * a10,
                            b10 * a01 + b11 * a11,
                        ),
                    )
                continue
            flush_qubit(qs[0])
            out_append(op)
            continue

        if qs:
            for q in qs:
                flush_qubit(q)
        else:
            flush_all()
        out_append(op)

    flush_all()
    if not changed:
        return circuit
    phase = _fold_phase(circuit.global_phase, const_phase, [])
    return circuit._spawn(OperationBuffer.from_tuple(tuple(output)), global_phase=phase)


@dataclass(slots=True)
class _RotationRun:
    operation: Operation
    angles: list


def _sum_angles(angles):
    """Sum in a balanced graph; keep phase constants, without modulo reduction."""
    n = len(angles)
    if n == 0:
        return _ZERO_EXPR
    if n == 1:
        return angles[0]
    if n == 2:
        a, b = angles[0], angles[1]
        if a.op is None and b.op is None:
            return _add_affine(a, b)
        return 2 * a if a == b else a + b
    runs = []
    for angle in angles:
        if runs and angle == runs[-1][0]:
            runs[-1][1] += 1
        else:
            runs.append([angle, 1])
    # Compress adjacent duplicates without changing term order.
    values = [angle if count == 1 else count * angle for angle, count in runs]
    while len(values) > 1:
        nxt = [
            _add_affine(values[i], values[i + 1])
            if values[i].op is None and values[i + 1].op is None
            else values[i] + values[i + 1]
            for i in range(0, len(values) - 1, 2)
        ]
        if len(values) & 1:
            nxt.append(values[-1])
        values = nxt
    return values[0]


@dataclass(frozen=True)
class CircuitStats:
    num_qubits: int
    num_clbits: int
    num_parameters: int
    gates: int
    multi_qubit_gates: int
    measurements: int
    depth: int
    channels: int = 0
    resets: int = 0
    conditionals: int = 0


def circuit_stats(circuit: Circuit) -> CircuitStats:
    """Static counts include both branches; depth follows the longest dependency path.

    A classical decision adds one layer. Barriers synchronize without a gate
    layer. Sparse index maps avoid allocating storage for unused wire/register bits.
    """
    _require_circuit(circuit)
    from ._serialization import circuit_operation_budget

    # Existing IR metadata is not newly allocated simulation workspace. In
    # particular, a per-rank tensor memory budget may be smaller than the
    # circuit object itself. Charge only additional expanded graph work.
    stored_operations = sum(len(body.operations) for body in circuit._postorder_blocks())
    _check_circuit_limits(
        circuit, max_operations=max(stored_operations, circuit_operation_budget())
    )
    gates = 0
    multi = 0
    measurements = 0
    channels = 0
    resets = 0
    conditionals = 0

    cached_params = getattr(circuit, "_parameter_names", None)
    collect_params = cached_params is None
    param_names: set[str] | None = set() if collect_params else None

    if collect_params:
        gp = circuit.global_phase
        if gp.op is None:
            if gp.terms:
                for k, _ in gp.terms:
                    param_names.add(k)  # type: ignore[union-attr]
        else:
            param_names.update(gp.parameters)  # type: ignore[union-attr]

    num_qubits = circuit.num_qubits
    num_clbits = circuit.num_clbits
    dense = num_qubits <= _DENSE_QUBIT_LIMIT and num_clbits <= _DENSE_QUBIT_LIMIT
    channel_gates = CHANNEL_GATES

    def walk_dense(body, q_lv: list[int], c_lv: list[int], floor: int = 0):
        nonlocal gates, multi, measurements, channels, resets, conditionals
        end = floor
        for op in body.operations:
            if collect_params:
                params = op.params
                if params:
                    if len(params) == 1:
                        p0 = params[0]
                        if p0.op is None:
                            if p0.terms:
                                for k, _ in p0.terms:
                                    param_names.add(k)  # type: ignore[union-attr]
                        else:
                            param_names.update(p0.parameters)  # type: ignore[union-attr]
                    else:
                        for p in params:
                            if p.op is None:
                                if p.terms:
                                    for k, _ in p.terms:
                                        param_names.add(k)  # type: ignore[union-attr]
                            else:
                                param_names.update(p.parameters)  # type: ignore[union-attr]
            if op.blocks:
                guard_bits = op.condition.bits if op.condition is not None else ()
                entry = floor
                for c in guard_bits:
                    lv = c_lv[c]
                    if lv > entry:
                        entry = lv
                entry += 1
                conditionals += 1
                branches = []
                for b in op.blocks:
                    if collect_params:
                        bgp = b.global_phase
                        if bgp.op is None:
                            if bgp.terms:
                                for k, _ in bgp.terms:
                                    param_names.add(k)  # type: ignore[union-attr]
                        else:
                            param_names.update(bgp.parameters)  # type: ignore[union-attr]
                    branches.append((yield (b, list(q_lv), list(c_lv), entry)))
                for bq, bc, bend in branches:
                    for i, v in enumerate(bq):
                        if v > q_lv[i]:
                            q_lv[i] = v
                    for i, v in enumerate(bc):
                        if v > c_lv[i]:
                            c_lv[i] = v
                    if bend > end:
                        end = bend
                for c in guard_bits:
                    if entry > c_lv[c]:
                        c_lv[c] = entry
                continue

            qs = op.qubits
            clbits = op.clbits
            name = op.name
            nq = len(qs)
            if not clbits and name != "barrier":
                if nq == 1:
                    q0 = qs[0]
                    lv = q_lv[q0]
                    level = (lv if lv > floor else floor) + 1
                    q_lv[q0] = level
                    gates += 1
                    if name in channel_gates:
                        channels += 1
                    elif name == "reset":
                        resets += 1
                    if level > end:
                        end = level
                    continue
                if nq == 2:
                    q0, q1 = qs
                    lv = q_lv[q0]
                    lv1 = q_lv[q1]
                    if lv1 > lv:
                        lv = lv1
                    level = (lv if lv > floor else floor) + 1
                    q_lv[q0] = level
                    q_lv[q1] = level
                    gates += 1
                    multi += 1
                    if name in channel_gates:
                        channels += 1
                    if level > end:
                        end = level
                    continue

            level = floor
            for q in qs:
                lv = q_lv[q]
                if lv > level:
                    level = lv
            if clbits:
                for c in clbits:
                    lv = c_lv[c]
                    if lv > level:
                        level = lv
            if name != "barrier":
                level += 1
                if name == "measure":
                    measurements += 1
                else:
                    gates += 1
                    if nq > 1:
                        multi += 1
                if name in channel_gates:
                    channels += 1
                elif name == "reset":
                    resets += 1
            for q in qs:
                q_lv[q] = level
            if clbits:
                for c in clbits:
                    c_lv[c] = level
            if level > end:
                end = level
        return q_lv, c_lv, end

    def walk_sparse(body, quantum, classical, floor=0):
        nonlocal gates, multi, measurements, channels, resets, conditionals
        end = floor
        q_get = quantum.get
        c_get = classical.get
        for op in body.operations:
            if collect_params:
                params = op.params
                if params:
                    for p in params:
                        if p.op is None:
                            if p.terms:
                                for k, _ in p.terms:
                                    param_names.add(k)  # type: ignore[union-attr]
                        else:
                            param_names.update(p.parameters)  # type: ignore[union-attr]
            if op.blocks:
                guard_bits = op.condition.bits if op.condition is not None else ()
                entry = floor
                for c in guard_bits:
                    lv = c_get(c, 0)
                    if lv > entry:
                        entry = lv
                entry += 1
                conditionals += 1
                branches = []
                for b in op.blocks:
                    if collect_params:
                        bgp = b.global_phase
                        if bgp.op is None:
                            if bgp.terms:
                                for k, _ in bgp.terms:
                                    param_names.add(k)  # type: ignore[union-attr]
                        else:
                            param_names.update(bgp.parameters)  # type: ignore[union-attr]
                    branches.append((yield (b, dict(quantum), dict(classical), entry)))
                for mapping, position in ((quantum, 0), (classical, 1)):
                    for branch in branches:
                        for k, v in branch[position].items():
                            prev = mapping.get(k, 0)
                            if v > prev:
                                mapping[k] = v
                for c in guard_bits:
                    if entry > c_get(c, 0):
                        classical[c] = entry
                for branch in branches:
                    if branch[2] > end:
                        end = branch[2]
                continue
            level = floor
            for q in op.qubits:
                lv = q_get(q, 0)
                if lv > level:
                    level = lv
            if op.clbits:
                for c in op.clbits:
                    lv = c_get(c, 0)
                    if lv > level:
                        level = lv
            name = op.name
            if name != "barrier":
                level += 1
                if name == "measure":
                    measurements += 1
                else:
                    gates += 1
                    if len(op.qubits) > 1:
                        multi += 1
                if name in channel_gates:
                    channels += 1
                elif name == "reset":
                    resets += 1
            for q in op.qubits:
                quantum[q] = level
            if op.clbits:
                for c in op.clbits:
                    classical[c] = level
            if level > end:
                end = level
        return quantum, classical, end

    if dense:
        _, _, depth = run_frames(walk_dense, circuit, [0] * num_qubits, [0] * num_clbits)
    else:
        _, _, depth = run_frames(walk_sparse, circuit, {}, {})

    num_params = len(cached_params) if cached_params is not None else len(param_names)  # type: ignore[arg-type]
    return CircuitStats(
        num_qubits,
        num_clbits,
        num_params,
        gates,
        multi,
        measurements,
        depth,
        channels,
        resets,
        conditionals,
    )
