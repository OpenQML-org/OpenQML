"""Bounded algebraic circuit equivalence, separate from numerical verification.

The trusted kernel contains exact circuit identities, affine Boolean maps with
symbolic phase polynomials, and binary Pauli conjugation. No sampled parameter
bindings, tolerances, numerical state vectors or target-runtime calls establish
a proof. An unsuccessful normal-form comparison is inconclusive.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import zip_longest

from ..errors import ConversionError, Diagnostic, ResourceError, ValidationError
from ..ir._clifford import CLIFFORD_GATES as _CLIFFORD
from ..ir._clifford import PackedPaulis
from ..ir.compiler import _check_circuit_limits
from ..ir.core import UNITARY_GATES, Circuit, integer
from ..ir.parameters import _postorder
from .verification import _expression_work

_PHASE = frozenset("id x y z s sdg t tdg p rz cx cz cp swap rzz barrier".split())
_PI = ("pi",)
_ONE = ("constant",)


def _bounded_coefficient(value):
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 4096:
        raise ResourceError("Exact proof coefficient complexity exceeds the 4096-bit kernel limit.")
    return value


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
        result = {("parameter", name): Fraction(coefficient) for name, coefficient in value.terms}
        if value.constant:
            result[_ONE] = Fraction(value.constant)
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


def _frozen_angle(value):
    result = dict(value)
    if _PI in result:
        result[_PI] %= 2
        if not result[_PI]:
            del result[_PI]
    return tuple(sorted(result.items()))


def _expression_digest(root, memo):
    for value in _postorder((root,), memo):
        payload = (value.op, value.terms, value.constant, tuple(memo[id(a)] for a in value.args))
        memo[id(value)] = hashlib.sha256(repr(payload).encode()).digest()
    return memo[id(root)]


def _fingerprint(circuit):
    try:
        return hashlib.sha256(circuit.to_json(indent=None).encode()).hexdigest()
    except ValidationError:
        pass
    memo, expressions, pending = {}, {}, [(circuit, False)]
    while pending:
        body, expanded = pending.pop()
        if id(body) in memo:
            continue
        if not expanded:
            pending.append((body, True))
            pending.extend((child, False) for op in body.operations for child in op.blocks)
            continue
        digest = hashlib.sha256(repr((body.num_qubits, body.num_clbits)).encode())
        digest.update(_expression_digest(body.global_phase, expressions))
        for op in body.operations:
            payload = (
                op.name,
                op.qubits,
                op.clbits,
                op.condition,
                op.matrix,
                op.kraus,
                tuple(_expression_digest(p, expressions) for p in op.params),
                tuple(memo[id(child)] for child in op.blocks),
            )
            digest.update(hashlib.sha256(repr(payload).encode()).digest())
        memo[id(body)] = digest.digest()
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

    def raise_for_errors(self):
        if not self.proven:
            raise ConversionError(self.diagnostics)

    def check(self, source, target, **limits):
        """Recompute the exact decision; reject stale source/target associations."""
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
            "coefficient_limit_bits": 4096,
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


def _digest(form):
    # Hashes identify a result for auditing. The decision compares full forms.
    return hashlib.sha256(repr(form).encode()).hexdigest()


def _phase_form(circuit, max_terms, max_work):
    wires = {}
    phases = {0: _angle(circuit.global_phase)}
    work = 0
    atom_count = len(phases[0])

    def wire(q):
        return wires.get(q, (1 << q, 0))

    def put(q, value):
        if value == (1 << q, 0):
            wires.pop(q, None)
        else:
            wires[q] = value

    def accumulate(mask, angle, scale=Fraction(1)):
        nonlocal atom_count
        old = phases.setdefault(mask, {})
        size = len(old)
        _accumulate(old, angle, scale)
        atom_count += len(old) - size
        if len(phases) + atom_count > max_terms:
            raise ResourceError("Phase-polynomial proof exceeds max_terms.")

    def add(bit, angle):
        nonlocal work
        mask, offset = bit
        work += 1 + len(angle)
        if work > max_work:
            raise ResourceError("Phase-polynomial proof exceeds max_work.")
        if offset:
            accumulate(0, angle)
            angle = _scale(angle, -1)
        if mask:
            accumulate(mask, angle)

    for op in circuit.operations:
        if op.name not in _PHASE or op.condition or op.blocks or op.kraus is not None:
            return None, work
        name, q = op.name, op.qubits
        work += 1 + max(q, default=0) // 64
        if work > max_work:
            raise ResourceError("Phase-polynomial proof exceeds max_work.")
        if name in {"id", "barrier"}:
            continue
        a = wire(q[0])
        if name in {"x", "y"}:
            if name == "y":
                accumulate(0, {_PI: Fraction(1, 2)})
                add(a, {_PI: Fraction(1)})
            put(q[0], (a[0], a[1] ^ 1))
        elif name == "cx":
            b = wire(q[1])
            put(q[1], (a[0] ^ b[0], a[1] ^ b[1]))
        elif name == "swap":
            b = wire(q[1])
            put(q[0], b)
            put(q[1], a)
        elif name in {"cz", "cp", "rzz"}:
            b = wire(q[1])
            parity = a[0] ^ b[0], a[1] ^ b[1]
            angle = {_PI: Fraction(1)} if name == "cz" else _angle(op.params[0])
            if name == "rzz":
                accumulate(0, angle, Fraction(-1, 2))
                add(parity, angle)
            else:
                add(a, _scale(angle, Fraction(1, 2)))
                add(b, _scale(angle, Fraction(1, 2)))
                add(parity, _scale(angle, Fraction(-1, 2)))
        else:
            named = {
                "z": 1,
                "s": Fraction(1, 2),
                "sdg": Fraction(-1, 2),
                "t": Fraction(1, 4),
                "tdg": Fraction(-1, 4),
            }
            angle = {_PI: Fraction(named[name])} if name in named else _angle(op.params[0])
            if name == "rz":
                accumulate(0, angle, Fraction(-1, 2))
            add(a, angle)
    terms = tuple(
        (mask, frozen) for mask, angle in sorted(phases.items()) if (frozen := _frozen_angle(angle))
    )
    return (tuple(sorted(wires.items())), terms), work


def _tableau(circuit, max_work):
    operations = tuple(op for op in circuit.operations if op.name != "barrier")
    if any(op.name not in _CLIFFORD or op.condition or op.blocks for op in operations):
        return None, 0
    width = circuit.num_qubits
    work = 2 * width * len(operations)
    if work > max_work:
        raise ResourceError("Clifford conjugation proof exceeds max_work.")
    tableau = PackedPaulis()
    tableau.columns = {q: (1 << q, 1 << (width + q)) for q in range(width)}
    tableau.propagate(operations)
    return tuple(tableau.rows(range(width), 2 * width)), work


def _word(circuit, max_terms, max_work):
    """Exact rewrites plus disjoint-wire commutation and inverse cancellation.

    A token chain on each wire is a canonical representation of a partially
    commutative word. This is deliberately not a complete universal normal form.
    """
    from ..ir.core import Operation

    pending = list(reversed(circuit.operations))
    tokens, stacks, phase, work = [], {}, _angle(circuit.global_phase), 0

    def gate(name, qubits, params=()):
        return Operation(name, tuple(qubits), tuple(params))

    while pending:
        op = pending.pop()
        work += 1
        if work > max_work or len(tokens) + len(pending) > max_terms:
            raise ResourceError("Algebraic word proof exceeds max_work or max_terms.")
        q, p, name = op.qubits, op.params, op.name
        if name in {"barrier", "id"}:
            continue
        rules = None
        if name in {"sx", "sxdg"}:
            rules = (gate("h", q), gate("s" if name == "sx" else "sdg", q), gate("h", q))
        elif name in {"cz", "cy"}:
            a, b = q
            first, last = ("h", "h") if name == "cz" else ("sdg", "s")
            rules = (gate(first, (b,)), gate("cx", (a, b)), gate(last, (b,)))
        elif name == "swap":
            a, b = q
            rules = (gate("cx", (a, b)), gate("cx", (b, a)), gate("cx", (a, b)))
        elif name == "iswap":
            a, b = q
            rules = (gate("swap", q), gate("s", (a,)), gate("s", (b,)), gate("cz", q))
        elif name == "rx":
            rules = (gate("h", q), gate("rz", q, p), gate("h", q))
        elif name == "ry":
            rules = (gate("sdg", q), gate("h", q), gate("rz", q, p), gate("h", q), gate("s", q))
        elif name in {"rxx", "ryy", "rzz"}:
            a, b = q
            center = (gate("cx", q), gate("rz", (b,), p), gate("cx", q))
            if name == "rxx":
                outer = (gate("h", (a,)), gate("h", (b,)))
                rules = outer + center + outer
            elif name == "ryy":
                before = (gate("sdg", (a,)), gate("sdg", (b,)), gate("h", (a,)), gate("h", (b,)))
                after = (gate("h", (a,)), gate("h", (b,)), gate("s", (a,)), gate("s", (b,)))
                rules = before + center + after
            else:
                rules = center
        elif name == "u":
            rules = (gate("p", q, (p[2],)), gate("ry", q, (p[0],)), gate("p", q, (p[1],)))
        elif name in {"crx", "cry", "crz", "cp"}:
            a, b = q
            if name == "crx":
                rules = (gate("h", (b,)), gate("crz", q, p), gate("h", (b,)))
            elif name == "cp":
                half = p[0] / 2
                rules = (
                    gate("p", (a,), (half,)),
                    gate("p", (b,), (half,)),
                    gate("cx", q),
                    gate("p", (b,), (-half,)),
                    gate("cx", q),
                )
            else:
                axis = name[1:]
                half = p[0] / 2
                rules = (
                    gate(axis, (b,), (half,)),
                    gate("cx", q),
                    gate(axis, (b,), (-half,)),
                    gate("cx", q),
                )
        if rules is not None:
            pending.extend(reversed(rules))
            continue
        if op.name not in UNITARY_GATES or op.condition or op.blocks or op.kraus is not None:
            return None, work
        if name == "p":
            _accumulate(phase, _angle(p[0]), Fraction(1, 2))
            name = "rz"
        angle = _angle(p[0]) if name == "rz" else None
        if name == "rz" and not angle:
            continue
        token = name, q, angle, op.matrix
        previous = [stacks.get(wire, [])[-1] if stacks.get(wire) else None for wire in q]
        inverse = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t"}
        if previous and previous[0] is not None and all(index == previous[0] for index in previous):
            index = previous[0]
            old = tokens[index]
            if name == "rz" and old is not None and old[0] == "rz" and old[1] == q:
                merged = old[2]
                _accumulate(merged, angle)
                tokens[index] = ("rz", q, merged, None) if merged else None
                if not merged:
                    stacks[q[0]].pop()
                continue
            cancel = (
                old is not None
                and old[1:] == token[1:]
                and (
                    name in {"h", "x", "y", "z", "cx", "ccx", "ch", "cswap"}
                    and old[0] == name
                    or old[0] == inverse.get(name)
                )
            )
            if cancel:
                tokens[index] = None
                for wire in q:
                    stacks[wire].pop()
                continue
        index = len(tokens)
        tokens.append(token)
        for wire in q:
            stacks.setdefault(wire, []).append(index)
    # Independent token numbering must not affect the canonical word. A
    # deterministic topological sort preserves every shared-wire dependency.
    import heapq

    tokens = [
        None
        if token is None
        else (
            token[0],
            token[1],
            _frozen_angle(token[2]) if token[2] is not None else None,
            token[3],
        )
        for token in tokens
    ]
    successors, degree = {}, {}
    for stack in stacks.values():
        for index in stack:
            degree.setdefault(index, 0)
        for a, b in zip(stack, stack[1:], strict=False):
            edges = successors.setdefault(a, set())
            if b not in edges:
                edges.add(b)
                degree[b] += 1
    ready = [(repr(tokens[index]), index) for index, value in degree.items() if value == 0]
    heapq.heapify(ready)
    result = []
    while ready:
        _, index = heapq.heappop(ready)
        result.append(tokens[index])
        for next_index in successors.get(index, ()):
            degree[next_index] -= 1
            if not degree[next_index]:
                heapq.heappush(ready, (repr(tokens[next_index]), next_index))
    return (tuple(result), _frozen_angle(phase)), work


def _instrument_word(source, target, max_terms, max_work):
    """Compare aligned unitary segments around identical effects."""

    def stages(circuit):
        unitary = []
        for op in circuit.operations:
            if (op.name in UNITARY_GATES and op.condition is None) or op.name == "barrier":
                unitary.append(op)
            else:
                yield tuple(unitary), op
                unitary = []
        yield tuple(unitary), None

    def matches(left, right):
        if left == right:
            return True
        if left is None or right is None or {left.name, right.name} != {"kraus", "reset"}:
            return False
        reset, kraus = (left, right) if left.name == "reset" else (right, left)
        return reset.qubits == kraus.qubits and kraus.kraus == (
            ((1, 0), (0, 0)),
            ((0, 1), (0, 0)),
        )

    work, normal = 0, []
    for a, b in zip_longest(stages(source), stages(target)):
        if a is None or b is None or not matches(a[1], b[1]):
            return None, work
        left_ops, effect = a
        right_ops = b[0]
        work += 1 + len(left_ops) + len(right_ops)
        if work > max_work:
            raise ResourceError("Compositional instrument proof exceeds max_work.")
        if left_ops != right_ops:
            left, charge = _word(Circuit(source.num_qubits, left_ops), max_terms, max_work - work)
            work += charge
            right, charge = _word(Circuit(target.num_qubits, right_ops), max_terms, max_work - work)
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

    def charge(amount=1):
        nonlocal work
        work += amount
        if work > max_work:
            raise ResourceError("Runtime equivalence proof exceeds max_work.")

    def live(code, pc, memo):
        chain, visited = [], set()
        while pc >= 0 and pc not in memo:
            if pc in visited:
                pc = -2  # An unconditional control cycle cannot return an output.
                break
            charge()
            op, following, other = code[pc]
            if not (
                op.name in {"id", "barrier"}
                or (
                    op.name in {"if_else", "while_loop"}
                    and (op.condition is None or following == other)
                )
            ):
                break
            chain.append(pc)
            visited.add(pc)
            pc = following
        pc = memo.get(pc, pc)
        memo.update(dict.fromkeys(chain, pc))
        return pc

    def transition(code, pc):
        if pc < 0:
            return pc, ()
        op, following, other = code[pc]
        if op.name not in {"while_loop", "if_else"}:
            return op, (following,)
        bits, value = op.condition.bits, op.condition.value
        charge(len(bits))
        if len(bits) == 1 and value == 0:
            return ("guard", ((bits[0], 1),)), (other, following)
        assignments = tuple(sorted((bit, (value >> i) & 1) for i, bit in enumerate(bits)))
        return ("guard", assignments), (following, other)

    a_cache, b_cache, seen = {}, {}, set()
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
    """
    if type(phase_sensitive) is not bool:
        raise ValidationError("phase_sensitive must be a boolean.")
    for value, label in ((max_terms, "max_terms"), (max_work, "max_work")):
        integer(value, label, 1)
    if max_component_qubits is not None:
        integer(max_component_qubits, "max_component_qubits", 1)
    if max_qubits is not None:
        integer(max_qubits, "max_qubits", 1)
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
    dimensions = source.num_qubits == target.num_qubits and source.num_clbits == target.num_clbits
    structural = source == target
    runtime = source.has_runtime_control or target.has_runtime_control
    if dimensions and not structural and not runtime:
        from ..ir._structure import compact_pair

        def charge(amount):
            nonlocal work
            work += amount
            if work > max_work:
                raise ResourceError("Semantic dependency analysis exceeds max_work.")

        source, target = compact_pair(source, target, charge)
    semantics = "quantum_instrument" if source.has_effects or target.has_effects else "unitary"
    semantics = (
        "projective_unitary" if not phase_sensitive and semantics == "unitary" else semantics
    )
    notes = []
    method, normal = "inconclusive", None
    if not dimensions:
        notes.append(
            Diagnostic("SEMANTIC_REGISTER_MISMATCH", "Quantum or classical register widths differ.")
        )
    elif source == target:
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
    elif source.has_effects or target.has_effects:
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
    elif not source.has_effects and not target.has_effects:
        methods = [("phase_polynomial", _phase_form), ("algebraic_word", _word)]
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
    return EquivalenceProof(
        normal is not None,
        method,
        semantics,
        _fingerprint(original_source),
        _fingerprint(original_target),
        tuple(sorted(set(original_source.parameters) | set(original_target.parameters))),
        sum(1 for c in (original_source, original_target) for _ in c.walk_operations()),
        work,
        _digest(normal) if normal is not None else None,
        tuple(notes),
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
    )
