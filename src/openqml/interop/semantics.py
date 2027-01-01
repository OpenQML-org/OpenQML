"""Bounded algebraic circuit equivalence, separate from numerical verification.

The trusted kernel contains exact circuit identities, affine Boolean maps with
symbolic phase polynomials, and binary Pauli conjugation. No sampled parameter
bindings, tolerances, numerical state vectors or target-runtime calls establish
a proof. An unsuccessful normal-form comparison is inconclusive.
"""

import hashlib
import heapq
import json
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import zip_longest
from math import gcd as _gcd
from math import pi as _pi

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import ConversionError, Diagnostic, ResourceError, ValidationError
from ..ir._clifford import CLIFFORD_GATES as _CLIFFORD
from ..ir._clifford import PackedPaulis
from ..ir.compiler import _check_circuit_limits
from ..ir.core import (
    IR_VERSION,
    LOOP_OPERATIONS,
    UNITARY_GATES,
    Circuit,
    ClassicalCondition,
    Operation,
    integer,
)
from ..ir.parameters import Expression, _postorder, _tree_profile
from .verification import _expression_work

_PHASE = frozenset("id x y z s sdg t tdg p rz cx cz cp swap rzz barrier".split())
_PHASE_SKIP = frozenset(("id", "barrier"))
_PHASE_XY = frozenset(("x", "y"))
_PHASE_TWO = frozenset(("cz", "cp", "rzz"))
_PI = ("pi",)
_ONE = ("constant",)

_NAMED_PHASE_RAT = {
    "z": (1, 1),
    "s": (1, 2),
    "sdg": (-1, 2),
    "t": (1, 4),
    "tdg": (-1, 4),
}
_PI_HALF_RAT = {_PI: (1, 2)}
_PI_ONE_RAT = {_PI: (1, 1)}

_WORD_SKIP = frozenset(("barrier", "id"))
_WORD_INVERSE = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}
_WORD_SELF_INVERSE = frozenset(("h", "x", "y", "z", "cx", "ccx", "ch", "cswap"))
_WORD_REWRITE = frozenset(
    (
        "sx",
        "sxdg",
        "cz",
        "cy",
        "swap",
        "iswap",
        "rx",
        "ry",
        "rxx",
        "ryy",
        "rzz",
        "u",
        "crx",
        "cry",
        "crz",
        "cp",
        "ch",
    )
)
_RESET_KRAUS_PAIR = frozenset(("kraus", "reset"))
_RESET_KRAUS_MATRICES = (((1, 0), (0, 0)), ((0, 1), (0, 0)))
_CONTROL_SKIP = frozenset(("id", "barrier"))
_CONTROL_BRANCH = frozenset(("if_else", "while_loop"))

# Preserve legacy JSON fingerprints for small circuits. Larger circuits use
# the structural digest below, independent of their serialized JSON size.
_JSON_FAST_PATH_BYTES = 2_000_000
_ZERO_PHASE = Expression()


_EXACT_COEFFICIENT_BITS: ContextVar[int | None] = ContextVar(
    "openqml_exact_coefficient_bits", default=None
)


def _resolve_coefficient_bits(max_terms, max_work, max_coefficient_bits, max_memory_mb):
    terms = integer(max_terms, "max_terms", 1)
    work = integer(max_work, "max_work", 1)
    requested = (
        None
        if max_coefficient_bits is None
        else integer(max_coefficient_bits, "max_coefficient_bits", 1)
    )
    # Reserve eight integer-sized slots per possible live term (four
    # cyclotomic rational coordinates). Work also bounds the maximum integer
    # size even when only a small number of terms are allowed.
    budget = resolve_memory_budget_bytes(max_memory_mb)
    capacity = max(1, min(work, budget // min(terms, work)))
    return capacity if requested is None else min(capacity, requested)


def _check_exact_bits(num, den=0, *, label="Exact proof coefficient complexity"):
    limit = _EXACT_COEFFICIENT_BITS.get()
    if limit is None:
        # Internal callers outside a public proof still observe host policy.
        limit = _resolve_coefficient_bits(100_000, 2_000_000, None, None)
    if num.bit_length() > limit or den.bit_length() > limit:
        raise ResourceError(f"{label} exceeds the configured {limit}-bit limit.")


def _bounded_coefficient(value):
    _check_exact_bits(value.numerator, value.denominator)
    return value


def _to_rat(value):
    if isinstance(value, int):
        num, den = value, 1
    elif isinstance(value, float):
        num, den = value.as_integer_ratio()
    else:
        frac = Fraction(value)
        num, den = frac.numerator, frac.denominator
    _check_exact_bits(num, den)
    return num, den


def _rat_scale(value, sn, sd):
    if not sn or not value:
        return {}
    if sd < 0:
        sn = -sn
        sd = -sd
    result = {}
    for key, (rn, rd) in value.items():
        num = rn * sn
        den = rd * sd
        if den != 1:
            g = _gcd(num, den)
            if g > 1:
                num //= g
                den //= g
        _check_exact_bits(num, den)
        result[key] = (num, den)
    return result


def _rat_accumulate(result, right, sn=1, sd=1):
    if not sn or not right:
        return
    if sd < 0:
        sn = -sn
        sd = -sd
    scaled = sn != 1 or sd != 1
    for atom, (rn, rd) in right.items():
        if scaled:
            rn *= sn
            rd *= sd
        cur = result.get(atom)
        if cur is None:
            num, den = rn, rd
        else:
            cn, cd = cur
            if cd == rd:
                num, den = cn + rn, cd
            else:
                num = cn * rd + rn * cd
                den = cd * rd
        if not num:
            if cur is not None:
                del result[atom]
            continue
        if den != 1:
            g = _gcd(num, den)
            if g > 1:
                num //= g
                den //= g
        _check_exact_bits(num, den)
        result[atom] = (num, den)


def _angle_rat(value, cache):
    """Exact binary-rational (num, den) coefficients; nonlinear functions remain opaque atoms."""
    key = id(value)
    cached = cache.get(key)
    if cached is not None and cached[0] is value:
        return cached[1]
    op = value.op
    if op is None:
        result = {}
        for name, coefficient in value.terms:
            rn, rd = _to_rat(coefficient)
            if rn:
                result[("parameter", name)] = (rn, rd)
        if value.constant:
            result[_ONE] = _to_rat(value.constant)
        cache[key] = (value, result)
        return result
    if op == "add":
        result = dict(_angle_rat(value.args[0], cache))
        _rat_accumulate(result, _angle_rat(value.args[1], cache))
        cache[key] = (value, result)
        return result
    if op == "mul" or op == "div":
        a, b = value.args
        if b.op is None and not b.terms and (op == "mul" or b.constant):
            fn, fd = _to_rat(b.constant)
            if op == "mul":
                result = _rat_scale(_angle_rat(a, cache), fn, fd)
            else:
                result = _rat_scale(_angle_rat(a, cache), fd, fn)
            cache[key] = (value, result)
            return result
        if op == "mul" and a.op is None and not a.terms:
            fn, fd = _to_rat(a.constant)
            result = _rat_scale(_angle_rat(b, cache), fn, fd)
            cache[key] = (value, result)
            return result
    try:
        atom = json.dumps(value.to_dict(), sort_keys=True)
    except ValidationError:
        atom = _expression_digest(value, {}).hex()
    result = {("expression", atom): (1, 1)}
    cache[key] = (value, result)
    return result


def _frozen_angle_rat(value):
    if not value:
        return ()
    items = []
    for atom, (num, den) in value.items():
        if atom == _PI:
            num %= 2 * den
            if not num:
                continue
        items.append((atom, Fraction(num, den)))
    if len(items) > 1:
        items.sort()
    return tuple(items)


def _add(left, right, scale=Fraction(1)):
    result = dict(left)
    _accumulate(result, right, scale)
    return result


def _accumulate(result, right, scale=Fraction(1)):
    for atom, coefficient in right.items():
        value = _bounded_coefficient(result.get(atom, 0) + coefficient * scale)
        if value:
            result[atom] = value
        else:
            result.pop(atom, None)


def _scale(value, factor):
    return {
        key: _bounded_coefficient(coefficient * factor)
        for key, coefficient in value.items()
        if coefficient * factor
    }


def _angle(value):
    """Exact binary-rational coefficients; nonlinear functions remain opaque atoms."""
    if value.op is None:
        result = {
            ("parameter", name): _bounded_coefficient(Fraction(coefficient))
            for name, coefficient in value.terms
        }
        if value.constant:
            result[_ONE] = _bounded_coefficient(Fraction(value.constant))
        return result
    if value.op == "add":
        return _add(_angle(value.args[0]), _angle(value.args[1]))
    if value.op in {"mul", "div"}:
        a, b = value.args
        if b.op is None and not b.terms and (value.op == "mul" or b.constant):
            factor = Fraction(b.constant)
            return _scale(_angle(a), factor if value.op == "mul" else 1 / factor)
        if value.op == "mul" and a.op is None and not a.terms:
            return _scale(_angle(b), Fraction(a.constant))
    # Equal atom syntax is sufficient for equality even when two different
    # expressions denote the same function. Never assume atoms independent.
    try:
        atom = json.dumps(value.to_dict(), sort_keys=True)
    except ValidationError:
        atom = _expression_digest(value, {}).hex()
    return {("expression", atom): Fraction(1)}


def _expression_digest(root, memo):
    root_id = id(root)
    cached = memo.get(root_id)
    if cached is not None:
        return cached
    sha256 = hashlib.sha256
    for value in _postorder((root,), memo):
        payload = (value.op, value.terms, value.constant, tuple(memo[id(a)] for a in value.args))
        memo[id(value)] = sha256(repr(payload).encode()).digest()
    return memo[root_id]


def _fast_json_bytes(circuit, maximum=_JSON_FAST_PATH_BYTES):
    """Build exact UTF-8 JSON bytes matching bounded_circuit_json(..., indent=None), or None."""
    # Every serialized operation requires at least 120 bytes; reject oversized flat circuits in
    # O(1).
    if len(circuit.operations) * 120 > maximum:
        return None
    pending = [(circuit, 0)]
    profile = {}
    checked_names = set()
    body_versions = {}
    lower = 0
    loop_ops = LOOP_OPERATIONS
    while pending:
        body, depth = pending.pop()
        if depth > 128:
            return None
        lower += 64
        ops = body.operations
        if len(ops) * 64 + lower > maximum:
            return None
        roots = [body.global_phase]
        version = 5
        has_blocks = False
        for op in ops:
            name = op.name
            if version != IR_VERSION:
                if name == "index_error":
                    version = IR_VERSION
                elif name in loop_ops:
                    version = 6
            lower += 64 + len(op.qubits) + len(op.clbits)
            if op.condition is not None:
                lower += len(op.condition.bits)
            if op.matrix is not None:
                lower += 9 * len(op.matrix) ** 2
            if op.kraus is not None:
                lower += 9 * sum(len(matrix) ** 2 for matrix in op.kraus)
            if op.params:
                roots.extend(op.params)
            if op.blocks:
                has_blocks = True
                next_depth = depth + 1
                for block in op.blocks:
                    pending.append((block, next_depth))
            if lower > maximum:
                return None
        if has_blocks and version != IR_VERSION:
            for op in body._unique_operations():
                if op.name == "index_error":
                    version = IR_VERSION
                    break
                if op.name in loop_ops:
                    version = 6
        body_versions[id(body)] = version
        for root in roots:
            rid = id(root)
            prof = profile.get(rid)
            if prof is None:
                if root.op is None:
                    prof = (1 + 2 * len(root.terms), 0)
                    profile[rid] = prof
                else:
                    try:
                        prof = _tree_profile(root, profile, max_nodes=maximum // 6)
                    except ValidationError:
                        return None
            lower += 6 * prof[0]
            if lower > maximum:
                return None
            if rid not in checked_names:
                if root.op is None:
                    checked_names.add(rid)
                    if root.terms and any(len(name) > maximum for name, _ in root.terms):
                        return None
                else:
                    for value in _postorder((root,), checked_names):
                        checked_names.add(id(value))
                        if value.terms and any(len(name) > maximum for name, _ in value.terms):
                            return None

    dumps = json.dumps
    expr_json = {}
    name_json = {}

    def enc_expr(expr):
        eid = id(expr)
        text = expr_json.get(eid)
        if text is None:
            text = dumps(expr.to_dict(), indent=None, allow_nan=False)
            expr_json[eid] = text
        return text

    def enc_name(name):
        text = name_json.get(name)
        if text is None:
            text = dumps(name, allow_nan=False)
            name_json[name] = text
        return text

    byte_budget = [maximum]

    def serialize_body(body):
        version = body_versions[id(body)]
        header = (
            f'{{"schema": "openqml.ir", "version": {version}, "bit_order": "q0-msb", '
            f'"num_qubits": {body.num_qubits}, "num_clbits": {body.num_clbits}, '
            f'"global_phase": {enc_expr(body.global_phase)}, "operations": ['
        )
        byte_budget[0] -= len(header) + 2
        if byte_budget[0] < 0:
            return None
        op_chunks = []
        append = op_chunks.append
        ops = body.operations
        for idx, op in enumerate(ops):
            q = op.qubits
            nq = len(q)
            if nq == 1:
                q_str = str(q[0])
            elif nq == 2:
                q_str = f"{q[0]}, {q[1]}"
            elif nq == 0:
                q_str = ""
            else:
                q_str = ", ".join(map(str, q))
            c_bits = op.clbits
            ps = op.params
            mat = op.matrix
            kr = op.kraus
            cond = op.condition
            blks = op.blocks
            if not c_bits and not ps and mat is None and kr is None and cond is None and not blks:
                chunk = (
                    f'{{"name": {enc_name(op.name)}, "qubits": [{q_str}], "clbits": [], '
                    f'"params": [], "matrix": null, "kraus": null, "condition": null, "blocks": '
                    f"[]}}"
                )
            elif (
                not c_bits
                and len(ps) == 1
                and mat is None
                and kr is None
                and cond is None
                and not blks
            ):
                chunk = (
                    f'{{"name": {enc_name(op.name)}, "qubits": [{q_str}], "clbits": [], '
                    f'"params": [{enc_expr(ps[0])}], "matrix": null, "kraus": null, '
                    f'"condition": null, "blocks": []}}'
                )
            else:
                nc = len(c_bits)
                if nc == 0:
                    c_str = ""
                elif nc == 1:
                    c_str = str(c_bits[0])
                else:
                    c_str = ", ".join(map(str, c_bits))
                p_str = ", ".join(enc_expr(p) for p in ps) if ps else ""
                m_str = (
                    "null"
                    if mat is None
                    else dumps(
                        [[[z.real, z.imag] for z in row] for row in mat],
                        indent=None,
                        allow_nan=False,
                    )
                )
                k_str = (
                    "null"
                    if kr is None
                    else dumps(
                        [[[[z.real, z.imag] for z in row] for row in matrix] for matrix in kr],
                        indent=None,
                        allow_nan=False,
                    )
                )
                cd_str = (
                    "null"
                    if cond is None
                    else f'{{"bits": [{", ".join(map(str, cond.bits))}], "value": {cond.value}}}'
                )
                if blks:
                    blk_chunks = []
                    for block in blks:
                        b_text = serialize_body(block)
                        if b_text is None:
                            return None
                        blk_chunks.append(b_text)
                    b_str = ", ".join(blk_chunks)
                    if len(blk_chunks) > 1:
                        byte_budget[0] -= 2 * (len(blk_chunks) - 1)
                else:
                    b_str = ""
                chunk = (
                    f'{{"name": {enc_name(op.name)}, "qubits": [{q_str}], "clbits": [{c_str}], '
                    f'"params": [{p_str}], "matrix": {m_str}, "kraus": {k_str}, '
                    f'"condition": {cd_str}, "blocks": [{b_str}]}}'
                )
            extra = len(chunk) + (2 if idx else 0)
            if blks:
                # Child block lengths were already subtracted from byte_budget.
                extra -= len(b_str)
            byte_budget[0] -= extra
            if byte_budget[0] < 0:
                return None
            append(chunk)
        return header + ", ".join(op_chunks) + "]}"

    try:
        text = serialize_body(circuit)
    except (ValueError, RecursionError):
        return None
    if text is None:
        return None
    raw = text.encode("utf-8")
    if len(raw) > maximum:
        return None
    return raw


def _fingerprint(circuit):
    sha256 = hashlib.sha256
    raw = _fast_json_bytes(circuit, _JSON_FAST_PATH_BYTES)
    if raw is not None:
        return sha256(raw).hexdigest()
    memo, expressions, pending = {}, {}, [(circuit, False)]
    while pending:
        body, expanded = pending.pop()
        body_id = id(body)
        if body_id in memo:
            continue
        if not expanded:
            pending.append((body, True))
            for op in body.operations:
                if op.blocks:
                    for child in op.blocks:
                        pending.append((child, False))
            continue
        digest = sha256(repr((body.num_qubits, body.num_clbits)).encode())
        update = digest.update
        update(_expression_digest(body.global_phase, expressions))
        for op in body.operations:
            ps = op.params
            blks = op.blocks
            p_digests = (
                tuple(
                    expressions[id(p)]
                    if id(p) in expressions
                    else _expression_digest(p, expressions)
                    for p in ps
                )
                if ps
                else ()
            )
            b_digests = tuple(memo[id(child)] for child in blks) if blks else ()
            payload = (
                op.name,
                op.qubits,
                op.clbits,
                op.condition,
                op.matrix,
                op.kraus,
                p_digests,
                b_digests,
            )
            update(sha256(repr(payload).encode()).digest())
        memo[body_id] = digest.digest()
    return memo[id(circuit)].hex()


@dataclass(frozen=True)
class EquivalenceProof:
    proven: bool
    method: str
    semantics: str
    source_fingerprint: str
    target_fingerprint: str
    parameters: tuple[str, ...]
    checked_operations: int
    work: int
    normal_form_fingerprint: str | None
    diagnostics: tuple[Diagnostic, ...] = ()
    coefficient_limit_bits: int | None = None

    def raise_for_errors(self):
        if not self.proven:
            raise ConversionError(self.diagnostics)

    def check(self, source, target, **limits):
        """Recompute the exact decision; reject stale source/target associations."""
        limits.setdefault("max_coefficient_bits", self.coefficient_limit_bits)
        checked = prove_equivalence(
            source, target, phase_sensitive=self.semantics != "projective_unitary", **limits
        )
        return (
            checked.proven
            and checked.source_fingerprint == self.source_fingerprint
            and checked.target_fingerprint == self.target_fingerprint
        )

    def to_dict(self):
        return {
            "scope": "IR_algebraic_equivalence",
            "parameter_domain": "all_real_bindings_where_expressions_are_defined",
            "numeric_constants": "exact_stored_binary_rationals",
            "requires_valid_IR_parameters": True,
            "named_gate_angles": "mathematical_pi",
            "global_phase": (
                "unobservable_for_quantum_instruments"
                if self.semantics == "quantum_instrument"
                else "ignored"
                if self.semantics == "projective_unitary"
                else "compared"
            ),
            "classical_initialization": "all_zero",
            "classical_outputs": "all_final_bits",
            "target_execution_checked": False,
            "inconclusive_is_inequivalent": False,
            **asdict(self),
        }

    def to_json(self, *, indent=2):
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def _exact_repr(value):
    """Preserve ordinary fingerprints; avoid Python's decimal-digit guard for big integers."""
    try:
        return repr(value)
    except ValueError:
        if isinstance(value, int):
            return hex(value)
        if isinstance(value, Fraction):
            return f"Fraction({hex(value.numerator)}, {hex(value.denominator)})"
        if isinstance(value, tuple):
            return "(" + ", ".join(map(_exact_repr, value)) + ("," if len(value) == 1 else "") + ")"
        if isinstance(value, list):
            return "[" + ", ".join(map(_exact_repr, value)) + "]"
        raise


def _digest(form):
    # Hashes identify a result for auditing. The decision compares full forms.
    return hashlib.sha256(_exact_repr(form).encode()).hexdigest()


def _phase_form(circuit, max_terms, max_work):
    angle_cache = {}
    wires = {}
    global_angle = dict(_angle_rat(circuit.global_phase, angle_cache))
    phases = {0: global_angle}
    work = 0
    atom_count = len(global_angle)
    gcd = _gcd

    def accumulate_single(target, atom, rn, rd):
        nonlocal atom_count
        cur = target.get(atom)
        if cur is None:
            num, den = rn, rd
            if den != 1:
                g = gcd(num, den)
                if g > 1:
                    num //= g
                    den //= g
            _check_exact_bits(num, den)
            target[atom] = (num, den)
            atom_count += 1
        else:
            cn, cd = cur
            if cd == rd:
                num, den = cn + rn, cd
            else:
                num = cn * rd + rn * cd
                den = cd * rd
            if not num:
                del target[atom]
                atom_count -= 1
                return
            if den != 1:
                g = gcd(num, den)
                if g > 1:
                    num //= g
                    den //= g
            _check_exact_bits(num, den)
            target[atom] = (num, den)

    def accumulate(mask, angle, sn=1, sd=1):
        nonlocal atom_count
        old = global_angle if mask == 0 else phases.get(mask)
        if old is None:
            old = {}
            phases[mask] = old
        if len(angle) == 1:
            atom, (rn, rd) = next(iter(angle.items()))
            if sn != 1 or sd != 1:
                rn *= sn
                rd *= sd
            accumulate_single(old, atom, rn, rd)
        else:
            size = len(old)
            _rat_accumulate(old, angle, sn, sd)
            atom_count += len(old) - size
        if len(phases) + atom_count > max_terms:
            raise ResourceError("Phase-polynomial proof exceeds max_terms.")

    def add(mask, offset, angle, sn=1, sd=1):
        nonlocal work
        work += 1 + len(angle)
        if work > max_work:
            raise ResourceError("Phase-polynomial proof exceeds max_work.")
        if offset:
            accumulate(0, angle, sn, sd)
            sn = -sn
        if mask:
            accumulate(mask, angle, sn, sd)

    phase_ops = _PHASE
    phase_skip = _PHASE_SKIP
    phase_xy = _PHASE_XY
    phase_two = _PHASE_TWO
    named_rat = _NAMED_PHASE_RAT
    pi_half = _PI_HALF_RAT
    pi_one = _PI_ONE_RAT
    wires_get = wires.get
    wires_pop = wires.pop

    for op in circuit.operations:
        name = op.name
        if name not in phase_ops or op.condition or op.blocks or op.kraus is not None:
            return None, work
        q = op.qubits
        nq = len(q)
        if nq == 1:
            max_q = q[0]
        elif nq == 2:
            q0, q1 = q
            max_q = q0 if q0 >= q1 else q1
        elif nq:
            max_q = max(q)
        else:
            max_q = 0
        work += 1 + (max_q >> 6)
        if work > max_work:
            raise ResourceError("Phase-polynomial proof exceeds max_work.")
        if name in phase_skip:
            continue
        q0 = q[0]
        a = wires_get(q0)
        if a is None:
            a = (1 << q0, 0)
        if name in phase_xy:
            if name == "y":
                accumulate(0, pi_half)
                add(a[0], a[1], pi_one)
            val = (a[0], a[1] ^ 1)
            if val == (1 << q0, 0):
                wires_pop(q0, None)
            else:
                wires[q0] = val
        elif name == "cx":
            q1 = q[1]
            b = wires_get(q1)
            if b is None:
                b = (1 << q1, 0)
            val = (a[0] ^ b[0], a[1] ^ b[1])
            if val == (1 << q1, 0):
                wires_pop(q1, None)
            else:
                wires[q1] = val
        elif name == "swap":
            q1 = q[1]
            b = wires_get(q1)
            if b is None:
                b = (1 << q1, 0)
            if b == (1 << q0, 0):
                wires_pop(q0, None)
            else:
                wires[q0] = b
            if a == (1 << q1, 0):
                wires_pop(q1, None)
            else:
                wires[q1] = a
        elif name in phase_two:
            q1 = q[1]
            b = wires_get(q1)
            if b is None:
                b = (1 << q1, 0)
            pmask = a[0] ^ b[0]
            poff = a[1] ^ b[1]
            angle = pi_one if name == "cz" else _angle_rat(op.params[0], angle_cache)
            if name == "rzz":
                accumulate(0, angle, -1, 2)
                add(pmask, poff, angle)
            else:
                add(a[0], a[1], angle, 1, 2)
                add(b[0], b[1], angle, 1, 2)
                add(pmask, poff, angle, -1, 2)
        else:
            nr = named_rat.get(name)
            angle = {_PI: nr} if nr is not None else _angle_rat(op.params[0], angle_cache)
            if name == "rz":
                accumulate(0, angle, -1, 2)
            add(a[0], a[1], angle)
    terms = tuple(
        (mask, frozen)
        for mask, angle in sorted(phases.items())
        if (frozen := _frozen_angle_rat(angle))
    )
    return (tuple(sorted(wires.items())), terms), work


def _tableau(circuit, max_work):
    clifford = _CLIFFORD
    operations = []
    append = operations.append
    for op in circuit.operations:
        name = op.name
        if name == "barrier":
            continue
        if name not in clifford or op.condition or op.blocks:
            return None, 0
        append(op)
    width = circuit.num_qubits
    work = 2 * width * len(operations)
    if work > max_work:
        raise ResourceError("Clifford conjugation proof exceeds max_work.")
    tableau = PackedPaulis()
    tableau.columns = {q: (1 << q, 1 << (width + q)) for q in range(width)}
    tableau.propagate(operations)
    return tuple(tableau.rows(range(width), 2 * width)), work


def _word_ops(operations, global_phase, max_terms, max_work):
    """Exact rewrites plus disjoint-wire commutation and inverse cancellation.

    A token chain on each wire is a canonical representation of a partially
    commutative word. This is deliberately not a complete universal normal form.
    """
    angle_cache = {}
    pending = list(reversed(operations))
    tokens = []
    stacks = {}
    phase = dict(_angle_rat(global_phase, angle_cache))
    work = 0

    word_skip = _WORD_SKIP
    word_rewrite = _WORD_REWRITE
    word_inverse = _WORD_INVERSE
    word_self_inverse = _WORD_SELF_INVERSE
    unitary_gates = UNITARY_GATES

    while pending:
        item = pending.pop()
        work += 1
        if work > max_work or len(tokens) + len(pending) > max_terms:
            raise ResourceError("Algebraic word proof exceeds max_work or max_terms.")
        if item.__class__ is tuple:
            name, q, p, matrix = item
            is_raw = True
        else:
            name, q, p, matrix = item.name, item.qubits, item.params, item.matrix
            is_raw = False
        if name in word_skip:
            continue
        if name in word_rewrite:
            if name == "sx" or name == "sxdg":
                pending.append(("h", q, (), None))
                pending.append(("s" if name == "sx" else "sdg", q, (), None))
                pending.append(("h", q, (), None))
            elif name == "cz" or name == "cy":
                a, b = q
                if name == "cz":
                    pending.append(("h", (b,), (), None))
                    pending.append(("cx", (a, b), (), None))
                    pending.append(("h", (b,), (), None))
                else:
                    pending.append(("s", (b,), (), None))
                    pending.append(("cx", (a, b), (), None))
                    pending.append(("sdg", (b,), (), None))
            elif name == "swap":
                a, b = q
                pending.append(("cx", (a, b), (), None))
                pending.append(("cx", (b, a), (), None))
                pending.append(("cx", (a, b), (), None))
            elif name == "iswap":
                a, b = q
                pending.append(("cz", q, (), None))
                pending.append(("s", (b,), (), None))
                pending.append(("s", (a,), (), None))
                pending.append(("swap", q, (), None))
            elif name == "rx":
                pending.append(("h", q, (), None))
                pending.append(("rz", q, p, None))
                pending.append(("h", q, (), None))
            elif name == "ry":
                pending.append(("s", q, (), None))
                pending.append(("h", q, (), None))
                pending.append(("rz", q, p, None))
                pending.append(("h", q, (), None))
                pending.append(("sdg", q, (), None))
            elif name == "rzz":
                a, b = q
                pending.append(("cx", q, (), None))
                pending.append(("rz", (b,), p, None))
                pending.append(("cx", q, (), None))
            elif name == "rxx":
                a, b = q
                pending.append(("h", (b,), (), None))
                pending.append(("h", (a,), (), None))
                pending.append(("cx", q, (), None))
                pending.append(("rz", (b,), p, None))
                pending.append(("cx", q, (), None))
                pending.append(("h", (b,), (), None))
                pending.append(("h", (a,), (), None))
            elif name == "ryy":
                a, b = q
                pending.append(("s", (b,), (), None))
                pending.append(("s", (a,), (), None))
                pending.append(("h", (b,), (), None))
                pending.append(("h", (a,), (), None))
                pending.append(("cx", q, (), None))
                pending.append(("rz", (b,), p, None))
                pending.append(("cx", q, (), None))
                pending.append(("h", (b,), (), None))
                pending.append(("h", (a,), (), None))
                pending.append(("sdg", (b,), (), None))
                pending.append(("sdg", (a,), (), None))
            elif name == "u":
                pending.append(("p", q, (p[1],), None))
                pending.append(("ry", q, (p[0],), None))
                pending.append(("p", q, (p[2],), None))
            elif name == "crx":
                a, b = q
                pending.append(("h", (b,), (), None))
                pending.append(("crz", q, p, None))
                pending.append(("h", (b,), (), None))
            elif name == "ch":
                a, b = q
                qpi = Expression(constant=_pi / 4.0)
                neg_qpi = Expression(constant=-_pi / 4.0)
                pending.append(("cx", q, (), None))
                pending.append(("ry", (b,), (neg_qpi,), None))
                pending.append(("cx", q, (), None))
                pending.append(("ry", (b,), (qpi,), None))
                pending.append(("cz", q, (), None))
            elif name == "cp":
                a, b = q
                half = p[0] / 2
                neg_half = -half
                pending.append(("cx", q, (), None))
                pending.append(("p", (b,), (neg_half,), None))
                pending.append(("cx", q, (), None))
                pending.append(("p", (b,), (half,), None))
                pending.append(("p", (a,), (half,), None))
            else:
                a, b = q
                axis = name[1:]
                half = p[0] / 2
                neg_half = -half
                pending.append(("cx", q, (), None))
                pending.append((axis, (b,), (neg_half,), None))
                pending.append(("cx", q, (), None))
                pending.append((axis, (b,), (half,), None))
            continue
        if not is_raw and (
            name not in unitary_gates or item.condition or item.blocks or item.kraus is not None
        ):
            return None, work
        if name == "p":
            angle = _angle_rat(p[0], angle_cache)
            _rat_accumulate(phase, angle, 1, 2)
            name = "rz"
        elif name == "rz":
            angle = _angle_rat(p[0], angle_cache)
        else:
            angle = None
        if name == "rz" and not angle:
            continue

        # Check whether all wires share the exact same top token on their stacks.
        nq = len(q)
        common = -1
        if nq == 1:
            st0 = stacks.get(q[0])
            if st0:
                common = st0[-1]
        elif nq == 2:
            st0 = stacks.get(q[0])
            if st0:
                st1 = stacks.get(q[1])
                if st1 and st0[-1] == st1[-1]:
                    common = st0[-1]
        elif nq:
            st0 = stacks.get(q[0])
            if st0:
                cand = st0[-1]
                matched = True
                for wire in q[1:]:
                    stw = stacks.get(wire)
                    if not stw or stw[-1] != cand:
                        matched = False
                        break
                if matched:
                    common = cand

        if common >= 0:
            old = tokens[common]
            if old is not None:
                if name == "rz" and old[0] == "rz" and old[1] == q:
                    merged = old[2]
                    _rat_accumulate(merged, angle)
                    if merged:
                        tokens[common] = ("rz", q, merged, None)
                    else:
                        tokens[common] = None
                        stacks[q[0]].pop()
                    continue
                if old[1] == q and old[2] == angle and old[3] == matrix:
                    if (name in word_self_inverse and old[0] == name) or old[0] == word_inverse.get(
                        name
                    ):
                        tokens[common] = None
                        for wire in q:
                            stacks[wire].pop()
                        continue

        index = len(tokens)
        tokens.append((name, q, dict(angle) if angle is not None else None, matrix))
        for wire in q:
            st = stacks.get(wire)
            if st is None:
                stacks[wire] = [index]
            else:
                st.append(index)

    # Independent token numbering must not affect the canonical word. A
    # deterministic topological sort preserves every shared-wire dependency.
    n_tokens = len(tokens)
    frozen_tokens = [
        None
        if token is None
        else (
            token[0],
            token[1],
            _frozen_angle_rat(token[2]) if token[2] is not None else None,
            token[3],
        )
        for token in tokens
    ]
    degree = [-1] * n_tokens
    successors = [None] * n_tokens
    for stack in stacks.values():
        prev = -1
        for index in stack:
            if degree[index] < 0:
                degree[index] = 0
            if prev >= 0:
                edges = successors[prev]
                if edges is None:
                    successors[prev] = [index]
                    degree[index] += 1
                elif len(edges) == 1:
                    if edges[0] != index:
                        edges.append(index)
                        degree[index] += 1
                elif index not in edges:
                    edges.append(index)
                    degree[index] += 1
            prev = index
    ready = [(_exact_repr(frozen_tokens[i]), i) for i in range(n_tokens) if degree[i] == 0]
    heapq.heapify(ready)
    result = []
    heappop = heapq.heappop
    heappush = heapq.heappush
    while ready:
        _, index = heappop(ready)
        result.append(frozen_tokens[index])
        edges = successors[index]
        if edges is not None:
            for next_index in edges:
                deg = degree[next_index] - 1
                degree[next_index] = deg
                if deg == 0:
                    heappush(ready, (_exact_repr(frozen_tokens[next_index]), next_index))
    return (tuple(result), _frozen_angle_rat(phase)), work


def _word(circuit, max_terms, max_work):
    return _word_ops(circuit.operations, circuit.global_phase, max_terms, max_work)


def _instrument_word(source, target, max_terms, max_work):
    """Compare aligned unitary segments around identical effects."""
    unitary = UNITARY_GATES
    reset_kraus = _RESET_KRAUS_PAIR
    reset_matrices = _RESET_KRAUS_MATRICES

    def stages(circuit):
        buf = []
        append = buf.append
        for op in circuit.operations:
            name = op.name
            if (name in unitary and op.condition is None) or name == "barrier":
                append(op)
            else:
                yield tuple(buf), op
                buf = []
                append = buf.append
        yield tuple(buf), None

    def matches(left, right):
        if left == right:
            return True
        if left is None or right is None:
            return False
        if {left.name, right.name} != reset_kraus:
            return False
        reset, kraus = (left, right) if left.name == "reset" else (right, left)
        return reset.qubits == kraus.qubits and kraus.kraus == reset_matrices

    work, normal = 0, []
    zero_phase = _ZERO_PHASE
    for a, b in zip_longest(stages(source), stages(target)):
        if a is None or b is None or not matches(a[1], b[1]):
            return None, work
        left_ops, effect = a
        right_ops = b[0]
        work += 1 + len(left_ops) + len(right_ops)
        if work > max_work:
            raise ResourceError("Compositional instrument proof exceeds max_work.")
        if left_ops != right_ops:
            left, charge = _word_ops(left_ops, zero_phase, max_terms, max_work - work)
            work += charge
            right, charge = _word_ops(right_ops, zero_phase, max_terms, max_work - work)
            work += charge
            # A segment's scalar phase cancels in the density operation.
            if left is None or right is None or left[0] != right[0]:
                return None, work
            segment = left[0]
        else:
            segment = left_ops
        normal.append((segment, effect))
    return tuple(normal), work


def _control_bisimulation(source, target, max_operations, max_work):
    """Match reachable instruction graphs, including cyclic continuations."""
    from ..ir._control import control_program

    first, left = control_program(source, max_operations)
    second, right = control_program(target, max_operations)
    work = len(left) + len(right)
    skip_ops = _CONTROL_SKIP
    branch_ops = _CONTROL_BRANCH

    def charge(amount=1):
        nonlocal work
        work += amount
        if work > max_work:
            raise ResourceError("Runtime equivalence proof exceeds max_work.")

    def live(code, pc, memo):
        if pc < 0:
            return pc
        cached = memo[pc]
        if cached != -3:
            return cached
        chain = []
        visited = set()
        while pc >= 0 and memo[pc] == -3:
            if pc in visited:
                pc = -2  # An unconditional control cycle cannot return an output.
                break
            charge()
            op, following, other = code[pc]
            name = op.name
            if not (
                name in skip_ops
                or (name in branch_ops and (op.condition is None or following == other))
            ):
                break
            chain.append(pc)
            visited.add(pc)
            pc = following
        if pc >= 0 and memo[pc] != -3:
            pc = memo[pc]
        for entry in chain:
            memo[entry] = pc
        return pc

    def transition(code, pc):
        if pc < 0:
            return pc, ()
        op, following, other = code[pc]
        if op.name not in branch_ops:
            return op, (following,)
        bits, value = op.condition.bits, op.condition.value
        charge(len(bits))
        if len(bits) == 1 and value == 0:
            return ("guard", ((bits[0], 1),)), (other, following)
        assignments = tuple(sorted((bit, (value >> i) & 1) for i, bit in enumerate(bits)))
        return ("guard", assignments), (following, other)

    a_cache = [-3] * len(left)
    b_cache = [-3] * len(right)
    seen = set()
    pending, labels = [(first, second)], []
    while pending:
        charge()
        a, b = pending.pop()
        pair = live(left, a, a_cache), live(right, b, b_cache)
        if pair in seen:
            continue
        seen.add(pair)
        left_label, left_edges = transition(left, pair[0])
        right_label, right_edges = transition(right, pair[1])
        if left_label != right_label:
            return None, work
        labels.append((pair, left_label, left_edges, right_edges))
        pending.extend(zip(left_edges, right_edges, strict=True))
    return tuple(labels), work


def _count_operations(circuit):
    """Iterative operation counter matching sum(1 for _ in circuit.walk_operations())."""
    total = 0
    pending = [circuit]
    while pending:
        ops = pending.pop().operations
        total += len(ops)
        for op in ops:
            if op.blocks:
                pending.extend(op.blocks)
    return total


def _compact_pair_fast(source, target, charge):
    """Single-pass wire/clbit compaction equivalent to ir._structure.compact_pair."""
    used_q = set()
    used_c = set()
    has_barrier = [False, False]
    block_res_cache = {}

    def block_resources(body):
        key = id(body)
        cached = block_res_cache.get(key)
        if cached is not None:
            return cached
        bq = set()
        bc = set()
        for op in body.operations:
            if op.name == "barrier":
                continue
            bq.update(op.qubits)
            if op.clbits:
                bc.update(op.clbits)
            if op.condition is not None:
                bc.update(op.condition.bits)
            for blk in op.blocks:
                sq, sc = block_resources(blk)
                bq.update(sq)
                bc.update(sc)
        res = (frozenset(bq), frozenset(bc))
        block_res_cache[key] = res
        return res

    for idx, circuit in enumerate((source, target)):
        for op in circuit.operations:
            if op.name == "barrier":
                has_barrier[idx] = True
                charge(1)
                continue
            qs = op.qubits
            cs = op.clbits
            cond = op.condition
            blks = op.blocks
            if not blks and not cs and cond is None:
                used_q.update(qs)
                charge(1 + len(qs))
            elif not blks:
                used_q.update(qs)
                if cond is None:
                    used_c.update(cs)
                    charge(1 + len(qs) + len(cs))
                elif not cs:
                    cbits = cond.bits
                    used_c.update(cbits)
                    charge(1 + len(qs) + len(cbits))
                else:
                    cset = set(cs)
                    cset.update(cond.bits)
                    used_c.update(cset)
                    charge(1 + len(qs) + len(cset))
            else:
                oq = set(qs)
                oc = set(cs)
                if cond is not None:
                    oc.update(cond.bits)
                for blk in blks:
                    sq, sc = block_resources(blk)
                    oq.update(sq)
                    oc.update(sc)
                used_q.update(oq)
                used_c.update(oc)
                charge(1 + len(oq) + len(oc))

    n_q = len(used_q)
    n_c = len(used_c)
    width = n_q if n_q > 1 else 1
    q_identity = n_q == 0 or max(used_q) == n_q - 1
    c_identity = n_c == 0 or max(used_c) == n_c - 1

    if q_identity and c_identity:
        src_ok = not has_barrier[0] and source.num_qubits == width and source.num_clbits == n_c
        tgt_ok = not has_barrier[1] and target.num_qubits == width and target.num_clbits == n_c
        if src_ok and tgt_ok:
            return source, target

    quantum = {q: i for i, q in enumerate(sorted(used_q))}
    classical = {c: i for i, c in enumerate(sorted(used_c))}

    def remap(circuit, has_bar):
        if (
            q_identity
            and c_identity
            and not has_bar
            and circuit.num_qubits == width
            and circuit.num_clbits == n_c
        ):
            return circuit
        memo = {}

        def remap_body(body):
            key = id(body)
            cached = memo.get(key)
            if cached is not None:
                return cached
            mapped = []
            append = mapped.append
            for op in body.operations:
                if op.name == "barrier":
                    continue
                old_q = op.qubits
                new_q = tuple(quantum[q] for q in old_q) if old_q else ()
                old_c = op.clbits
                new_c = tuple(classical[c] for c in old_c) if old_c else ()
                cond = op.condition
                new_cond = (
                    None
                    if cond is None
                    else ClassicalCondition(tuple(classical[c] for c in cond.bits), cond.value)
                )
                blks = op.blocks
                new_blks = tuple(remap_body(b) for b in blks) if blks else ()
                if new_q == old_q and new_c == old_c and new_cond == cond and new_blks == blks:
                    append(op)
                else:
                    append(
                        Operation(
                            op.name,
                            new_q,
                            op.params,
                            new_c,
                            op.matrix,
                            op.kraus,
                            new_cond,
                            new_blks,
                        )
                    )
            result = Circuit(width, tuple(mapped), n_c, body.global_phase)
            memo[key] = result
            return result

        return remap_body(circuit)

    return remap(source, has_barrier[0]), remap(target, has_barrier[1])


def prove_equivalence(
    source,
    target,
    *,
    phase_sensitive=True,
    max_qubits=None,
    max_operations=100_000,
    max_terms=100_000,
    max_work=2_000_000,
    max_component_qubits=None,
    max_coefficient_bits=None,
    max_memory_mb=None,
):
    """Prove a supported identity for every binding; never promote a numeric check.

    Stored floats are exact binary rationals. Near multiples of pi are never
    rounded to Clifford gates. Nonlinear expression atoms require identical
    syntax. Failure is inconclusive, including differently normalized but equal
    circuits. phase_sensitive=False additionally enables projective Clifford
    proofs, which intentionally do not certify a circuit's global phase.
    Effectful programs use factored exact density kernels with initially zero
    classical storage. All final bits and the full quantum output are retained.
    Each connected component has an explicit width/term/work budget.
    Coefficient and real-atom power sizes use the memory/work policy; an
    optional max_coefficient_bits can further tighten the exact arithmetic.
    """
    limit = _resolve_coefficient_bits(max_terms, max_work, max_coefficient_bits, max_memory_mb)
    token = _EXACT_COEFFICIENT_BITS.set(limit)
    try:
        return _prove_equivalence(
            source,
            target,
            phase_sensitive=phase_sensitive,
            max_qubits=max_qubits,
            max_operations=max_operations,
            max_terms=max_terms,
            max_work=max_work,
            max_component_qubits=max_component_qubits,
        )
    finally:
        _EXACT_COEFFICIENT_BITS.reset(token)


def _prove_equivalence(
    source,
    target,
    *,
    phase_sensitive,
    max_qubits,
    max_operations,
    max_terms,
    max_work,
    max_component_qubits,
):

    if type(phase_sensitive) is not bool:
        raise ValidationError("phase_sensitive must be a boolean.")
    for value, label in ((max_terms, "max_terms"), (max_work, "max_work")):
        integer(value, label, 1)
    if max_component_qubits is not None:
        integer(max_component_qubits, "max_component_qubits", 1)
    if max_qubits is not None:
        integer(max_qubits, "max_qubits", 1)
    same_object = source is target
    if same_object:
        _check_circuit_limits(source, max_operations=max_operations)
        if max_qubits is not None and source.num_qubits > max_qubits:
            raise ResourceError("Equivalence proof exceeds the explicit max_qubits limit.")
        work = _expression_work(source, max_work) * 2
        if work >= max_work:
            raise ResourceError("Equivalence proof exceeds max_work.")
    else:
        for circuit in (source, target):
            _check_circuit_limits(circuit, max_operations=max_operations)
            if max_qubits is not None and circuit.num_qubits > max_qubits:
                raise ResourceError("Equivalence proof exceeds the explicit max_qubits limit.")
        # Preflight expression expansion before serialization/fingerprinting.
        work = _expression_work(source, max_work)
        work += _expression_work(target, max_work - work)
        if work >= max_work:
            raise ResourceError("Equivalence proof exceeds max_work.")
    original_source, original_target = source, target
    dimensions = same_object or (
        source.num_qubits == target.num_qubits and source.num_clbits == target.num_clbits
    )
    structural = same_object or source == target
    runtime = (
        source.has_runtime_control
        if same_object
        else (source.has_runtime_control or target.has_runtime_control)
    )
    if dimensions and not structural and not runtime:

        def charge(amount):
            nonlocal work
            work += amount
            if work > max_work:
                raise ResourceError("Semantic dependency analysis exceeds max_work.")

        source, target = _compact_pair_fast(source, target, charge)
    has_effects = source.has_effects if same_object else (source.has_effects or target.has_effects)
    semantics = "quantum_instrument" if has_effects else "unitary"
    semantics = (
        "projective_unitary" if not phase_sensitive and semantics == "unitary" else semantics
    )
    notes = []
    method, normal = "inconclusive", None
    cached_src_fp = None
    if not dimensions:
        notes.append(
            Diagnostic("SEMANTIC_REGISTER_MISMATCH", "Quantum or classical register widths differ.")
        )
    elif structural or source == target:
        if structural:
            cached_src_fp = _fingerprint(original_source)
            method, normal = "structural_identity", (source.num_qubits, cached_src_fp)
        else:
            method, normal = "structural_identity", (source.num_qubits, _fingerprint(source))
    elif runtime:
        normal, cost = _control_bisimulation(source, target, max_operations, max_work - work)
        work += cost
        if normal is not None:
            method = "control_bisimulation"
        else:
            notes.append(
                Diagnostic(
                    "SEMANTIC_RUNTIME_LOOP",
                    "The reachable control graphs have different transitions.",
                )
            )
    elif has_effects:
        from ..sim._instrument import instrument_form

        normal, cost = _instrument_word(source, target, max_terms, max_work - work)
        work += cost
        if normal is not None:
            method = "compositional_instrument"
        else:
            normal, cost = instrument_form(
                source, target, max_terms, max_work - work, max_component_qubits
            )
            work += cost
            if normal is not None:
                method = "factored_density_kernel"
    else:
        methods = (("phase_polynomial", _phase_form), ("algebraic_word", _word))
        for name, builder in methods:
            left, cost = builder(source, max_terms, max_work - work)
            work += cost
            right, cost = builder(target, max_terms, max_work - work)
            work += cost
            if left is not None and right is not None:
                if not phase_sensitive:
                    left = (
                        (left[0], tuple(t for t in left[1] if t[0] != 0))
                        if name == "phase_polynomial"
                        else (left[0], ())
                    )
                    right = (
                        (right[0], tuple(t for t in right[1] if t[0] != 0))
                        if name == "phase_polynomial"
                        else (right[0], ())
                    )
                if left == right:
                    method, normal = name, left
                    break
        if normal is None and not phase_sensitive:
            left, cost = _tableau(source, max_work - work)
            work += cost
            right, cost = _tableau(target, max_work - work)
            work += cost
            if left is not None and left == right:
                method, normal = "clifford_conjugation", left
        if normal is None:
            from ..sim._instrument import instrument_form, operator_form

            builder = operator_form if phase_sensitive else instrument_form
            normal, cost = builder(source, target, max_terms, max_work - work, max_component_qubits)
            work += cost
            if normal is not None:
                method = (
                    "factored_operator_kernel" if phase_sensitive else "factored_projective_kernel"
                )
    if normal is None:
        notes.append(
            Diagnostic(
                "SEMANTIC_PROOF_INCONCLUSIVE",
                "Exact normal-form comparison is inconclusive for this circuit and budget.",
                hint="Use bounded native differential checks at explicit bindings, "
                "or retain a supported exact rewrite path.",
            )
        )
    src_fp = cached_src_fp if cached_src_fp is not None else _fingerprint(original_source)
    tgt_fp = src_fp if structural else _fingerprint(original_target)
    if same_object:
        params = original_source.parameters
        checked_ops = 2 * _count_operations(original_source)
    else:
        src_params = original_source.parameters
        tgt_params = original_target.parameters
        params = (
            src_params
            if src_params == tgt_params
            else tuple(sorted(set(src_params) | set(tgt_params)))
        )
        checked_ops = _count_operations(original_source) + _count_operations(original_target)
    return EquivalenceProof(
        normal is not None,
        method,
        semantics,
        src_fp,
        tgt_fp,
        params,
        checked_ops,
        work,
        _digest(normal) if normal is not None else None,
        tuple(notes),
        _EXACT_COEFFICIENT_BITS.get(),
    )


@dataclass(frozen=True)
class CertifiedConversion:
    value: object
    proof: EquivalenceProof
    source_format: str
    target_format: str


def semantic_coverage():
    """Report representative export-admissibility probes without importing SDKs.

    These rows cover the displayed IR features, not every dialect or arbitrary
    native object. Runtime and algebraic verification remain independent layers.
    """
    from ..ir.core import Circuit, ClassicalCondition
    from ..ir.parameters import Parameter
    from .conversion import diagnose

    probes = {
        "clifford_unitary": Circuit(2).h(0).sx(1).cx(0, 1),
        "symbolic_rotations": Circuit(2).ry(Parameter("theta"), 0).rzz(Parameter("phi"), 0, 1),
        "explicit_global_phase": Circuit(1).h(0).with_global_phase(Parameter("phase")),
        "terminal_measurements": Circuit(2).h(0).measure_all(),
        "measurement_feedback": Circuit(2)
        .h(0)
        .measure(0, 0)
        .if_else(ClassicalCondition((0,), 1), Circuit(2).x(1), Circuit(2).z(1)),
        "reset": Circuit(1).reset(0),
        "explicit_noise_channel": Circuit(1).amplitude_damping(0.2, 0),
        "matrix_defined_unitary": Circuit(1).unitary(((0, 1), (1, 0)), 0),
    }
    formats = ("ir", "json", "qiskit", "pennylane", "cirq", "openqasm2", "openqasm3")
    rows = []
    for feature, circuit in probes.items():
        cells = {}
        for target in formats:
            notes = diagnose(circuit, target)
            cells[target] = {
                "supported": not any(note.severity == "error" for note in notes),
                "diagnostics": [note.code for note in notes],
            }
        rows.append({"feature": feature, "targets": cells})
    return {
        "scope": "representative_IR_feature_export_admissibility",
        "native_execution_checked": False,
        "source_programs": "circuit_objects_only",
        "external_backend_context": "not_represented",
        "proof_methods": [
            "structural_identity",
            "phase_polynomial",
            "algebraic_word",
            "projective_clifford_conjugation",
            "compositional_instrument",
            "control_bisimulation",
            "factored_density_kernel",
            "factored_operator_kernel",
            "factored_projective_kernel",
        ],
        "rows": rows,
    }


def _certify_plan(
    plan,
    *,
    phase_sensitive=True,
    max_terms=100_000,
    max_work=2_000_000,
    max_component_qubits=None,
    max_coefficient_bits=None,
    max_memory_mb=None,
    source_options=None,
):
    from ..ir.compiler import rename_parameters
    from .conversion import _roundtrip_options, plan_conversion

    exported = plan.export()
    restored = plan_conversion(
        exported.value,
        source=plan.target_format,
        target="ir",
        source_options=_roundtrip_options(plan, source_options),
        max_operations=plan.max_operations,
        max_depth=plan.max_depth,
    ).circuit
    if plan.parameter_map:
        restored = rename_parameters(
            restored, {value: key for key, value in plan.parameter_map.items()}
        )
    proof = prove_equivalence(
        plan.circuit,
        restored,
        phase_sensitive=phase_sensitive,
        max_operations=plan.max_operations,
        max_terms=max_terms,
        max_work=max_work,
        max_component_qubits=max_component_qubits,
        max_coefficient_bits=max_coefficient_bits,
        max_memory_mb=max_memory_mb,
    )
    proof.raise_for_errors()
    return CertifiedConversion(exported.value, proof, plan.source_format, plan.target_format)


def compile_verified(
    value,
    *,
    target,
    phase_sensitive=True,
    max_terms=100_000,
    max_work=2_000_000,
    max_component_qubits=None,
    max_coefficient_bits=None,
    max_memory_mb=None,
    **conversion_options,
):
    """Export only when the imported artifact has an algebraic IR certificate.

    The adapter/IR interpretation is the trust boundary. Certificates do not
    establish native SDK or physical-hardware behavior. Mutating a native
    artifact invalidates the original association; certify it again after edits.
    """
    from .conversion import plan_conversion

    return _certify_plan(
        plan_conversion(value, target=target, **conversion_options),
        phase_sensitive=phase_sensitive,
        max_terms=max_terms,
        max_work=max_work,
        max_component_qubits=max_component_qubits,
        max_coefficient_bits=max_coefficient_bits,
        max_memory_mb=max_memory_mb,
    )
