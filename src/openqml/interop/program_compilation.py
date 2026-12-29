"""Structured SDK compilation alongside the strict portable circuit IR path.

Native control flow is not flattened or converted into guessed finite loops.
The SDK imports its supported OpenQASM subset; export preserves scope-local
phase explicitly instead of relying on the SDK's phase-dropping exporter.
"""

import ast as _py_ast
import hashlib
import math
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass

from ..errors import ConversionError, MissingDependencyError, conversion_error
from ..ir._serialization import (
    matrix_qubit_budget,
    resolve_operation_limit,
    resolve_serialization_limit,
)
from ..ir.core import integer

_TWO_PI = 2.0 * math.pi
_PI = math.pi
_HALF_PI = 0.5 * math.pi
_QUARTER_PI = 0.25 * math.pi
_THREE_QUARTER_PI = 0.75 * math.pi
_SEVEN_QUARTER_PI = 1.75 * math.pi
_THREE_HALF_PI = 1.5 * math.pi

_CONTROL_FLOW_OPS = frozenset(
    {
        "if_else",
        "while_loop",
        "for_loop",
        "switch_case",
        "break_loop",
        "continue_loop",
        "store",
        "delay",
    }
)

_COMPILATION_CACHE_MAX = 128
_COMPILATION_CACHE: OrderedDict = OrderedDict()
_IR_COMPILATION_CACHE: OrderedDict = OrderedDict()

_CONST_ANGLE_CACHE_MAX = 4096
_CONST_ANGLE_CACHE: OrderedDict = OrderedDict()

_FAST_QASM3_REJECT_RE = re.compile(
    r"[{}]|"
    r"\b(?:input|output|gate|def|for|while|if|else|switch|case|default|"
    r"cal|defcal|extern|pragma|stretch|let|const|uint|int|float|angle|"
    r"bool|complex|duration|ctrl|negctrl|inv|pow|box|delay|end|return|"
    r"break|continue|alias|oldstyle|in)\b"
)

_IDENT_RE = r"[A-Za-z_][A-Za-z0-9_]*"
_BIT_REF_RE = rf"{_IDENT_RE}(?:\[\d+\])?"

_FLAT_HEADER_RE = re.compile(r"^OPENQASM\s+3(?:\.0)?\s*$")
_FLAT_INCLUDE_RE = re.compile(r'^include\s+"stdgates\.inc"\s*$')
_FLAT_DECL_RE = re.compile(rf"^(qubit|bit)(?:\[(\d+)\])?\s+({_IDENT_RE})\s*$")
_FLAT_INPUT_RE = re.compile(rf"^input\s+(?:float|angle)\[\d+\]\s+{_IDENT_RE}\s*;$")
_FLAT_U_RE = re.compile(rf"^U\((.+)\)\s+({_BIT_REF_RE})\s*;$")
_FLAT_CX_RE = re.compile(rf"^cx\s+({_BIT_REF_RE})\s*,\s*({_BIT_REF_RE})\s*;$")
_FLAT_GPHASE_RE = re.compile(r"^gphase\((.+)\)\s*$")
_FLAT_RESET_RE = re.compile(rf"^reset\s+({_BIT_REF_RE})\s*$")
_FLAT_BARRIER_RE = re.compile(rf"^barrier(?:\s+{_BIT_REF_RE}(?:\s*,\s*{_BIT_REF_RE})*)?\s*$")
_FLAT_MEASURE_RE = re.compile(rf"^({_BIT_REF_RE})\s*=\s*measure\s+({_BIT_REF_RE})\s*$")
_FLAT_MEASURE_ARROW_RE = re.compile(rf"^measure\s+({_BIT_REF_RE})\s*->\s*({_BIT_REF_RE})\s*$")
_FLAT_GATE_CALL_RE = re.compile(
    rf"^({_IDENT_RE})(?:\(([^;]*)\))?\s+({_BIT_REF_RE}(?:\s*,\s*{_BIT_REF_RE})*)\s*$"
)
_FLAT_EXPR_TOKENS_RE = re.compile(r"^[A-Za-z0-9_.\s+\-*/,()]+$")
_BIT_INDEX_RE = re.compile(rf"^({_IDENT_RE})(?:\[(\d+)\])?$")

_ANGLE_CONSTS = {
    "pi": math.pi,
    "π": math.pi,
    "tau": 2.0 * math.pi,
    "τ": 2.0 * math.pi,
    "euler": math.e,
    "ℇ": math.e,
}

# Lazy caches populated only after Qiskit is imported.
_QISKIT_GATE_SPECS = None
_QISKIT_PARSE_SPECS = None


@dataclass(frozen=True)
class ProgramConversion:
    value: object
    source_format: str
    target_format: str
    route: str
    static_work: int
    features: tuple = ()

    @property
    def semantic_scope(self):
        return {
            "unit": "captured_quantum_program",
            "host_python": "executes_before_capture; not_translated",
            "native_control_flow": "retained_on_supported_SDK_route; not_unrolled",
            "global_phase": "explicit_scoped_gphase_on_native_OpenQASM_export",
            "runtime_loop_iterations": "not_bounded_or_executed_by_compilation",
            "external_backend_and_calibrations": "not_converted",
            "verification": "target_syntax_checked; no_whole_program_equivalence_theorem",
        }

    def to_dict(self):
        return {
            "schema": "openqml.program_conversion",
            "version": 1,
            "source_format": self.source_format,
            "target_format": self.target_format,
            "route": self.route,
            "static_work": self.static_work,
            "features": self.features,
            "semantic_scope": self.semantic_scope,
        }


_CACHE_LOCK = threading.RLock()


def _cache_get(cache, key):
    with _CACHE_LOCK:
        value = cache.get(key)
        if value is not None:
            cache.move_to_end(key)
        return value


def _cache_put(cache, key, value, maxsize):
    with _CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > maxsize:
            cache.popitem(last=False)


def _format_qasm3_angle(value, parameter_type):
    if type(value) is parameter_type:
        return value.name
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    if fval == 0.0:
        return "0"
    if abs(fval - _HALF_PI) <= 1e-15:
        return "pi/2"
    if abs(fval + _HALF_PI) <= 1e-15:
        return "-pi/2"
    if abs(fval - _PI) <= 1e-15:
        return "pi"
    if abs(fval + _PI) <= 1e-15:
        return "-pi"
    if abs(fval - _QUARTER_PI) <= 1e-15:
        return "pi/4"
    if abs(fval + _QUARTER_PI) <= 1e-15:
        return "-pi/4"
    if abs(fval - _THREE_QUARTER_PI) <= 1e-15:
        return "3*pi/4"
    if abs(fval - _SEVEN_QUARTER_PI) <= 1e-15:
        return "7*pi/4"
    if abs(fval - _THREE_HALF_PI) <= 1e-15:
        return "3*pi/2"
    return repr(fval)


def _balanced_expr_ok(expr_text, expected_commas=0):
    if not _FLAT_EXPR_TOKENS_RE.match(expr_text):
        return False
    depth = 0
    top_commas = 0
    for ch in expr_text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
        elif ch == "," and depth == 0:
            top_commas += 1
    return depth == 0 and top_commas == expected_commas


def _verify_flat_qasm3(text):
    """Linear-time OpenQASM 3 syntax verifier for flat lowered programs.

    Returns True only when every statement matches the verified flat OpenQASM 3
    grammar. Control-flow or non-standard statements return False so the caller
    falls back to the full parser.
    """
    seen_header = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not line.endswith(";"):
            return False
        body = line[:-1].rstrip()
        if not seen_header:
            if not _FLAT_HEADER_RE.match(body):
                return False
            seen_header = True
            continue
        first = line[0]
        if first == "U":
            m = _FLAT_U_RE.match(line)
            if m is None or not _balanced_expr_ok(m.group(1), expected_commas=2):
                return False
        elif first == "c":
            if _FLAT_CX_RE.match(line) is None and _FLAT_MEASURE_RE.match(body) is None:
                return False
        elif first == "g":
            m = _FLAT_GPHASE_RE.match(body)
            if m is None or not _balanced_expr_ok(m.group(1), expected_commas=0):
                return False
        elif first == "q" or first == "b":
            if (
                _FLAT_DECL_RE.match(body) is None
                and _FLAT_BARRIER_RE.match(body) is None
                and _FLAT_MEASURE_RE.match(body) is None
            ):
                return False
        elif first == "i":
            if (
                _FLAT_INCLUDE_RE.match(body) is None
                and _FLAT_INPUT_RE.match(line) is None
                and _FLAT_MEASURE_RE.match(body) is None
            ):
                return False
        elif first == "r":
            if _FLAT_RESET_RE.match(body) is None and _FLAT_MEASURE_RE.match(body) is None:
                return False
        else:
            if _FLAT_MEASURE_RE.match(body) is None:
                return False
    return seen_header


def _eval_const_angle(expr_str):
    s = expr_str.strip()
    cached = _cache_get(_CONST_ANGLE_CACHE, s)
    if cached is not None:
        return cached
    try:
        val = float(s)
        if math.isfinite(val):
            _cache_put(_CONST_ANGLE_CACHE, s, val, _CONST_ANGLE_CACHE_MAX)
            return val
    except ValueError:
        pass
    if s in _ANGLE_CONSTS:
        val = _ANGLE_CONSTS[s]
        _cache_put(_CONST_ANGLE_CACHE, s, val, _CONST_ANGLE_CACHE_MAX)
        return val
    try:
        tree = _py_ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval_node(node):
        if isinstance(node, _py_ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                return None
            return float(node.value)
        if isinstance(node, _py_ast.Name):
            return _ANGLE_CONSTS.get(node.id)
        if isinstance(node, _py_ast.UnaryOp):
            operand = _eval_node(node.operand)
            if operand is None:
                return None
            if isinstance(node.op, _py_ast.UAdd):
                return +operand
            if isinstance(node.op, _py_ast.USub):
                return -operand
            return None
        if isinstance(node, _py_ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, _py_ast.Add):
                return left + right
            if isinstance(node.op, _py_ast.Sub):
                return left - right
            if isinstance(node.op, _py_ast.Mult):
                return left * right
            if isinstance(node.op, _py_ast.Div):
                if right == 0.0:
                    return None
                return left / right
            if isinstance(node.op, _py_ast.Pow):
                return left**right
            return None
        return None

    val = _eval_node(tree.body)
    if val is None or not math.isfinite(val):
        return None
    _cache_put(_CONST_ANGLE_CACHE, s, val, _CONST_ANGLE_CACHE_MAX)
    return val


def _get_qiskit_gate_specs():
    global _QISKIT_GATE_SPECS
    if _QISKIT_GATE_SPECS is not None:
        return _QISKIT_GATE_SPECS
    from qiskit.circuit import Barrier, Measure, Parameter, Reset
    from qiskit.circuit.library import (
        CXGate,
        CZGate,
        GlobalPhaseGate,
        HGate,
        PhaseGate,
        RXGate,
        RYGate,
        RZGate,
        RZZGate,
        SdgGate,
        SGate,
        SwapGate,
        SXdgGate,
        SXGate,
        TdgGate,
        TGate,
        U1Gate,
        U2Gate,
        U3Gate,
        UGate,
        XGate,
        YGate,
        ZGate,
    )

    _QISKIT_GATE_SPECS = (
        Parameter,
        {
            UGate: ("u", 1),
            CXGate: ("cx", 1),
            GlobalPhaseGate: ("gphase", 1),
            Measure: ("measure", 1),
            Reset: ("reset", 1),
            Barrier: ("barrier", 1),
            HGate: ("h", 2),
            XGate: ("x", 2),
            YGate: ("y", 2),
            ZGate: ("z", 3),
            SGate: ("s", 3),
            SdgGate: ("sdg", 3),
            TGate: ("t", 3),
            TdgGate: ("tdg", 3),
            SXGate: ("sx", 9),
            SXdgGate: ("sxdg", 9),
            RXGate: ("rx", 3),
            RYGate: ("ry", 3),
            RZGate: ("rz", 3),
            PhaseGate: ("p", 2),
            U1Gate: ("u1", 3),
            U2Gate: ("u2", 2),
            U3Gate: ("u3", 2),
            CZGate: ("cz", 6),
            SwapGate: ("swap", 4),
            RZZGate: ("rzz", 6),
        },
    )
    return _QISKIT_GATE_SPECS


def _get_qiskit_parse_specs():
    global _QISKIT_PARSE_SPECS
    if _QISKIT_PARSE_SPECS is not None:
        return _QISKIT_PARSE_SPECS
    from qiskit.circuit import (
        Barrier,
        CircuitInstruction,
        ClassicalRegister,
        Clbit,
        Measure,
        QuantumCircuit,
        QuantumRegister,
        Qubit,
        Reset,
    )
    from qiskit.circuit.library import (
        CCXGate,
        CHGate,
        CPhaseGate,
        CRXGate,
        CRYGate,
        CRZGate,
        CSwapGate,
        CXGate,
        CYGate,
        CZGate,
        ECRGate,
        HGate,
        IGate,
        PhaseGate,
        RXGate,
        RXXGate,
        RYGate,
        RYYGate,
        RZGate,
        RZZGate,
        SdgGate,
        SGate,
        SwapGate,
        SXdgGate,
        SXGate,
        TdgGate,
        TGate,
        U2Gate,
        UGate,
        XGate,
        YGate,
        ZGate,
        iSwapGate,
    )

    zero_param = {
        "h": (1, HGate()),
        "x": (1, XGate()),
        "y": (1, YGate()),
        "z": (1, ZGate()),
        "s": (1, SGate()),
        "sdg": (1, SdgGate()),
        "t": (1, TGate()),
        "tdg": (1, TdgGate()),
        "sx": (1, SXGate()),
        "sxdg": (1, SXdgGate()),
        "id": (1, IGate()),
        "cx": (2, CXGate()),
        "cz": (2, CZGate()),
        "cy": (2, CYGate()),
        "ch": (2, CHGate()),
        "swap": (2, SwapGate()),
        "ecr": (2, ECRGate()),
        "iswap": (2, iSwapGate()),
        "ccx": (3, CCXGate()),
        "cswap": (3, CSwapGate()),
    }
    param_gates = {
        "U": (3, 1, UGate),
        "u": (3, 1, UGate),
        "u3": (3, 1, UGate),
        "u2": (2, 1, U2Gate),
        "u1": (1, 1, PhaseGate),
        "p": (1, 1, PhaseGate),
        "rx": (1, 1, RXGate),
        "ry": (1, 1, RYGate),
        "rz": (1, 1, RZGate),
        "rxx": (1, 2, RXXGate),
        "ryy": (1, 2, RYYGate),
        "rzz": (1, 2, RZZGate),
        "crx": (1, 2, CRXGate),
        "cry": (1, 2, CRYGate),
        "crz": (1, 2, CRZGate),
        "cp": (1, 2, CPhaseGate),
    }
    _QISKIT_PARSE_SPECS = (
        QuantumCircuit,
        QuantumRegister,
        ClassicalRegister,
        Qubit,
        Clbit,
        CircuitInstruction,
        Measure(),
        Reset(),
        Barrier,
        zero_param,
        param_gates,
        UGate,
        CXGate(),
    )
    return _QISKIT_PARSE_SPECS


def _try_fast_flat_export(circuit, *, max_operations, max_depth, max_output_bytes, emit_text=True):
    """Single-pass O(G + n) flat export for standard Qiskit circuits.

    Returns (text, work, features) on success, or None when the circuit needs
    the general structured lowering / QASM 3 exporter path.
    """
    if getattr(circuit, "calibrations", None):
        raise conversion_error(
            "HARDWARE_CALIBRATION_UNSUPPORTED",
            "Native calibration semantics cannot be exported.",
        )
    if max_depth is not None and max_depth < 4:
        return None
    iter_vars = getattr(circuit, "iter_vars", None)
    if callable(iter_vars):
        for _ in iter_vars():
            return None
    data = circuit.data
    n_ops = len(data)
    if n_ops > max_operations:
        raise conversion_error("PROGRAM_WORK_LIMIT", "Native program exceeds max_operations.")

    parameter_type, gate_specs = _get_qiskit_gate_specs()

    # Check global phase.
    gphase = circuit.global_phase
    gphase_str = None
    if isinstance(gphase, bool):
        return None
    if isinstance(gphase, (int, float)):
        if not math.isfinite(float(gphase)):
            return None
        if float(gphase) != 0.0:
            gphase_str = _format_qasm3_angle(gphase, parameter_type)
            if gphase_str is None:
                return None
    elif type(gphase) is parameter_type:
        gphase_str = gphase.name
    else:
        return None

    # Validate register layout and build O(n) bit-label maps when emitting text.
    qregs = circuit.qregs
    cregs = circuit.cregs
    qubit_labels = {}
    clbit_labels = {}
    if emit_text:
        for reg in qregs:
            rname = reg.name
            for idx, bit in enumerate(reg):
                if bit in qubit_labels:
                    return None
                qubit_labels[bit] = f"{rname}[{idx}]"
        if len(qubit_labels) != circuit.num_qubits:
            return None
        for reg in cregs:
            rname = reg.name
            for idx, bit in enumerate(reg):
                if bit in clbit_labels:
                    return None
                clbit_labels[bit] = f"{rname}[{idx}]"
        if len(clbit_labels) != circuit.num_clbits:
            return None
    else:
        total_q = sum(len(reg) for reg in qregs)
        total_c = sum(len(reg) for reg in cregs)
        if total_q != circuit.num_qubits or total_c != circuit.num_clbits:
            return None

    work = n_ops
    has_scoped_phase = gphase_str is not None
    lines = None
    est_bytes = 64 + 24 * (len(qregs) + len(cregs))
    if emit_text:
        lines = ["OPENQASM 3.0;", 'include "stdgates.inc";']
        params = circuit.parameters
        if params:
            for p in sorted(params, key=lambda x: x.name):
                lines.append(f"input float[64] {p.name};")
        for reg in cregs:
            lines.append(f"bit[{len(reg)}] {reg.name};")
        for reg in qregs:
            lines.append(f"qubit[{len(reg)}] {reg.name};")
        if gphase_str is not None:
            lines.append(f"gphase({gphase_str});")
    elif gphase_str is not None:
        est_bytes += 32

    fmt_angle = _format_qasm3_angle
    append_line = lines.append if emit_text else None
    get_spec = gate_specs.get

    for instruction in data:
        op = instruction.operation
        cls = getattr(op, "base_class", type(op))
        spec = get_spec(cls)
        if spec is None:
            return None
        if getattr(op, "mutable", True) and getattr(op, "_definition", None) is not None:
            return None
        if getattr(op, "condition", None) is not None:
            return None
        kind, cost = spec
        work += cost
        if work > max_operations:
            raise conversion_error("PROGRAM_WORK_LIMIT", "Native lowering exceeds max_operations.")

        if not emit_text:
            if kind in ("rx", "ry", "rz", "p", "u1", "u2", "u3", "u", "rzz", "gphase"):
                for p in op.params:
                    if type(p) is parameter_type:
                        continue
                    if (
                        isinstance(p, bool)
                        or not isinstance(p, (int, float))
                        or not math.isfinite(float(p))
                    ):
                        return None
                if kind == "rz" or kind == "rzz":
                    p0 = op.params[0]
                    if type(p0) is parameter_type:
                        has_scoped_phase = True
                    elif ((-0.5 * float(p0)) % _TWO_PI) != 0.0:
                        has_scoped_phase = True
                elif kind == "gphase":
                    p0 = op.params[0]
                    if type(p0) is parameter_type or float(p0) != 0.0:
                        has_scoped_phase = True
            elif kind == "sx" or kind == "sxdg":
                has_scoped_phase = True
            est_bytes += 64 * cost
            continue

        qubits = instruction.qubits
        if kind == "u":
            p0, p1, p2 = op.params
            a = fmt_angle(p0, parameter_type)
            b = fmt_angle(p1, parameter_type)
            c = fmt_angle(p2, parameter_type)
            if a is None or b is None or c is None:
                return None
            append_line(f"U({a}, {b}, {c}) {qubit_labels[qubits[0]]};")
        elif kind == "cx":
            append_line(f"cx {qubit_labels[qubits[0]]}, {qubit_labels[qubits[1]]};")
        elif kind == "h":
            append_line(f"U(pi/2, 0, pi) {qubit_labels[qubits[0]]};")
        elif kind == "x":
            append_line(f"U(pi, 0, pi) {qubit_labels[qubits[0]]};")
        elif kind == "y":
            append_line(f"U(pi, pi/2, pi/2) {qubit_labels[qubits[0]]};")
        elif kind == "z":
            append_line(f"U(0, 0, pi) {qubit_labels[qubits[0]]};")
        elif kind == "s":
            append_line(f"U(0, 0, pi/2) {qubit_labels[qubits[0]]};")
        elif kind == "sdg":
            append_line(f"U(0, 0, -pi/2) {qubit_labels[qubits[0]]};")
        elif kind == "t":
            append_line(f"U(0, 0, pi/4) {qubit_labels[qubits[0]]};")
        elif kind == "tdg":
            append_line(f"U(0, 0, -pi/4) {qubit_labels[qubits[0]]};")
        elif kind == "sx":
            has_scoped_phase = True
            q0 = qubit_labels[qubits[0]]
            append_line("gphase(pi/4);")
            append_line(f"U(0, 0, -pi/2) {q0};")
            append_line(f"U(pi/2, 0, pi) {q0};")
            append_line(f"U(0, 0, -pi/2) {q0};")
        elif kind == "sxdg":
            has_scoped_phase = True
            q0 = qubit_labels[qubits[0]]
            append_line("gphase(7*pi/4);")
            append_line(f"U(0, 0, pi/2) {q0};")
            append_line(f"U(pi/2, 0, pi) {q0};")
            append_line(f"U(0, 0, pi/2) {q0};")
        elif kind == "rx":
            a = fmt_angle(op.params[0], parameter_type)
            if a is None:
                return None
            append_line(f"U({a}, -pi/2, pi/2) {qubit_labels[qubits[0]]};")
        elif kind == "ry":
            a = fmt_angle(op.params[0], parameter_type)
            if a is None:
                return None
            append_line(f"U({a}, 0, 0) {qubit_labels[qubits[0]]};")
        elif kind == "rz":
            p0 = op.params[0]
            a = fmt_angle(p0, parameter_type)
            if a is None:
                return None
            if type(p0) is parameter_type:
                has_scoped_phase = True
                append_line(f"gphase((-0.5)*{p0.name});")
            else:
                gp = (-0.5 * float(p0)) % _TWO_PI
                if gp != 0.0:
                    has_scoped_phase = True
                    append_line(f"gphase({fmt_angle(gp, parameter_type)});")
            append_line(f"U(0, 0, {a}) {qubit_labels[qubits[0]]};")
        elif kind == "p" or kind == "u1":
            a = fmt_angle(op.params[0], parameter_type)
            if a is None:
                return None
            append_line(f"U(0, 0, {a}) {qubit_labels[qubits[0]]};")
        elif kind == "u2":
            a = fmt_angle(op.params[0], parameter_type)
            b = fmt_angle(op.params[1], parameter_type)
            if a is None or b is None:
                return None
            append_line(f"U(pi/2, {a}, {b}) {qubit_labels[qubits[0]]};")
        elif kind == "u3":
            a = fmt_angle(op.params[0], parameter_type)
            b = fmt_angle(op.params[1], parameter_type)
            c = fmt_angle(op.params[2], parameter_type)
            if a is None or b is None or c is None:
                return None
            append_line(f"U({a}, {b}, {c}) {qubit_labels[qubits[0]]};")
        elif kind == "cz":
            q0 = qubit_labels[qubits[0]]
            q1 = qubit_labels[qubits[1]]
            append_line(f"U(pi/2, 0, pi) {q1};")
            append_line(f"cx {q0}, {q1};")
            append_line(f"U(pi/2, 0, pi) {q1};")
        elif kind == "swap":
            q0 = qubit_labels[qubits[0]]
            q1 = qubit_labels[qubits[1]]
            append_line(f"cx {q0}, {q1};")
            append_line(f"cx {q1}, {q0};")
            append_line(f"cx {q0}, {q1};")
        elif kind == "rzz":
            p0 = op.params[0]
            a = fmt_angle(p0, parameter_type)
            if a is None:
                return None
            q0 = qubit_labels[qubits[0]]
            q1 = qubit_labels[qubits[1]]
            append_line(f"cx {q0}, {q1};")
            if type(p0) is parameter_type:
                has_scoped_phase = True
                append_line(f"gphase((-0.5)*{p0.name});")
            else:
                gp = (-0.5 * float(p0)) % _TWO_PI
                if gp != 0.0:
                    has_scoped_phase = True
                    append_line(f"gphase({fmt_angle(gp, parameter_type)});")
            append_line(f"U(0, 0, {a}) {q1};")
            append_line(f"cx {q0}, {q1};")
        elif kind == "gphase":
            p0 = op.params[0]
            a = fmt_angle(p0, parameter_type)
            if a is None:
                return None
            if type(p0) is parameter_type or float(p0) != 0.0:
                has_scoped_phase = True
                append_line(f"gphase({a});")
        elif kind == "measure":
            append_line(
                f"{clbit_labels[instruction.clbits[0]]} = measure {qubit_labels[qubits[0]]};"
            )
        elif kind == "reset":
            append_line(f"reset {qubit_labels[qubits[0]]};")
        elif kind == "barrier":
            if qubits:
                append_line(f"barrier {', '.join(qubit_labels[q] for q in qubits)};")
            else:
                append_line("barrier;")
        else:
            return None

    features = ("scoped_global_phase",) if has_scoped_phase else ()
    if not emit_text:
        if est_bytes > max_output_bytes // 2:
            return _try_fast_flat_export(
                circuit,
                max_operations=max_operations,
                max_depth=max_depth,
                max_output_bytes=max_output_bytes,
                emit_text=True,
            )
        return "", work, features

    text = "\n".join(lines) + "\n"
    if len(text.encode("utf-8")) > max_output_bytes:
        raise conversion_error("PROGRAM_OUTPUT_LIMIT", "OpenQASM output exceeds max_output_bytes.")
    return text, work, features


def _native_export(
    circuit,
    *,
    max_operations,
    max_depth,
    max_matrix_qubits,
    max_output_bytes,
    lower_switches=False,
    emit_text=True,
):
    from .adapters._common import dependency

    parser = dependency("openqasm3", "qasm")

    fast = _try_fast_flat_export(
        circuit,
        max_operations=max_operations,
        max_depth=max_depth,
        max_output_bytes=max_output_bytes,
        emit_text=emit_text,
    )
    if fast is not None:
        return fast

    from qiskit import circuit as qiskit_circuit
    from qiskit import qasm3
    from qiskit.circuit import (
        CASE_DEFAULT,
        AnnotatedOperation,
        Barrier,
        BreakLoopOp,
        CircuitInstruction,
        ClassicalRegister,
        Clbit,
        ContinueLoopOp,
        Delay,
        Gate,
        IfElseOp,
        Measure,
        Reset,
        SwitchCaseOp,
    )
    from qiskit.circuit.classical import expr
    from qiskit.circuit.library import CXGate, GlobalPhaseGate, UGate

    # Choose an exporter-only basis symbol that cannot collide with any source
    # register, parameter, instruction or classical variable name.
    names, visited, features, work = set(), {}, set(), 0
    pending = [(circuit, 0)]
    while pending:
        body, depth = pending.pop()
        if max_depth is not None and depth > max_depth:
            raise conversion_error("PROGRAM_DEPTH", "Structured program exceeds max_depth.")
        body_id = id(body)
        seen_depth = visited.get(body_id)
        if seen_depth is not None and (max_depth is None or seen_depth >= depth):
            continue
        visited[body_id] = depth
        if getattr(body, "calibrations", None):
            raise conversion_error(
                "HARDWARE_CALIBRATION_UNSUPPORTED",
                "Native calibration semantics cannot be exported.",
            )
        names.update(register.name for register in (*body.qregs, *body.cregs))
        names.update(p.name for p in body.parameters)
        iter_vars = getattr(body, "iter_vars", None)
        if callable(iter_vars):
            names.update(variable.name for variable in iter_vars())
        for instruction in body.data:
            work += 1
            if work > max_operations:
                raise conversion_error(
                    "PROGRAM_WORK_LIMIT", "Native program exceeds max_operations."
                )
            operation = instruction.operation
            op_name = operation.name
            names.add(op_name)
            if op_name in _CONTROL_FLOW_OPS:
                features.add(op_name)
            pending.extend((block, depth + 1) for block in getattr(operation, "blocks", ()))

    marker = "_openqml_scoped_phase"
    while marker in names:
        marker += "_"
    primitives = {UGate, CXGate, Measure, Reset, Barrier, Delay, BreakLoopOp, ContinueLoopOp}
    if hasattr(qiskit_circuit, "Store"):
        primitives.add(qiskit_circuit.Store)

    def charge(count):
        nonlocal work
        work += count
        if work > max_operations:
            raise conversion_error("PROGRAM_WORK_LIMIT", "Native lowering exceeds max_operations.")

    def inline_expanded(result, expanded, qubits, clbits):
        exp_iter_vars = getattr(expanded, "iter_vars", None)
        if callable(exp_iter_vars) and any(exp_iter_vars()):
            result.compose(expanded, qubits=qubits, clbits=clbits, inplace=True)
            return
        qmap = dict(zip(expanded.qubits, qubits, strict=False))
        cmap = dict(zip(expanded.clbits, clbits, strict=False))
        append_raw = result._append
        for sub_inst in expanded.data:
            append_raw(
                CircuitInstruction(
                    sub_inst.operation,
                    tuple(qmap[q] for q in sub_inst.qubits),
                    tuple(cmap[c] for c in sub_inst.clbits),
                )
            )

    def lower_switch(instruction, depth):
        # Guard the branches with the original bit selector. A selected body
        # may modify that selector without letting another case run.
        arms, default = [], None
        operation = instruction.operation
        bit_target = isinstance(operation.target, Clbit)
        expression_target = isinstance(operation.target, expr.Expr)
        outer_bits = (
            ()
            if expression_target
            else (operation.target,)
            if bit_target
            else tuple(operation.target)
        )
        positions = tuple(instruction.clbits.index(bit) for bit in outer_bits)
        for labels, block in operation.cases_specifier():
            if CASE_DEFAULT in labels:
                default = block
                continue
            depth += len(labels)
            charge(len(labels))
            start = work
            body = yield (block, depth)
            charge((len(labels) - 1) * (work - start))
            arms.extend((bool(label) if bit_target else label, body) for label in labels)
        branch = (yield (default, depth)) if default is not None else None
        for label, body in reversed(arms):
            parent = body.copy_empty_like()
            wires = tuple(parent.clbits[index] for index in positions)
            if expression_target:
                for var in expr.iter_vars(operation.target):
                    if var.standalone and not parent.has_var(var):
                        parent.add_capture(var)
                condition = expr.equal(operation.target, label)
            elif bit_target:
                condition = (wires[0], label)
            else:
                target = next(
                    (register for register in parent.cregs if tuple(register) == wires), None
                )
                if target is None:
                    target = ClassicalRegister(name=operation.target.name, bits=list(wires))
                    parent.add_register(target)
                condition = (target, label)
            parent.append(IfElseOp(condition, body, branch), parent.qubits, parent.clbits)
            branch = parent
        return branch

    def lower(body, depth):
        if max_depth is not None and depth > max_depth:
            raise conversion_error("PROGRAM_DEPTH", "Gate/control lowering exceeds max_depth.")
        result = body.copy_empty_like()
        result.global_phase = 0

        def emit_phase(angle):
            if angle != 0:
                result.append(Gate(marker, 0, [angle]), [])
                features.add("scoped_global_phase")

        # A phase belongs to this scope, including a loop's individual body
        # invocation. Keep instruction phases at their original positions.
        emit_phase(body.global_phase)
        for instruction in body.data:
            charge(1)
            operation = instruction.operation
            blocks = getattr(operation, "blocks", ())
            if (
                lower_switches
                and isinstance(operation, SwitchCaseOp)
                and isinstance(operation.target, (ClassicalRegister, Clbit, expr.Expr))
            ):
                branch = yield from lower_switch(instruction, depth)
                if branch is not None:
                    result.compose(
                        branch,
                        qubits=instruction.qubits,
                        clbits=instruction.clbits,
                        inplace=True,
                        inline_captures=True,
                    )
            elif blocks:
                children = []
                for block in blocks:
                    children.append((yield (block, depth + 1)))
                operation = operation.replace_blocks(tuple(children))
                result.append(operation, instruction.qubits, instruction.clbits)
            elif isinstance(operation, GlobalPhaseGate):
                emit_phase(operation.params[0])
            elif getattr(operation, "base_class", type(operation)) in primitives:
                result.append(operation, instruction.qubits, instruction.clbits)
            else:
                if operation.name == "unitary" and (
                    operation.num_qubits > matrix_qubit_budget(max_matrix_qubits)
                    or 3 * operation.num_qubits * 4**operation.num_qubits > max_operations - work
                ):
                    raise conversion_error(
                        "MATRIX_SYNTHESIS_LIMIT", "Unitary synthesis exceeds its width/work budget."
                    )
                if isinstance(operation, AnnotatedOperation):
                    from .adapters._qiskit_annotations import annotated_definition

                    definition = annotated_definition(
                        operation,
                        max_operations=max_operations - work,
                        max_depth=None if max_depth is None else max_depth - depth,
                        max_matrix_qubits=max_matrix_qubits,
                        location=operation.name,
                    )
                else:
                    definition = getattr(operation, "definition", None)
                if definition is None:
                    raise conversion_error(
                        "OPAQUE_INSTRUCTION", f"No lossless definition for {operation.name!r}."
                    )
                expanded = yield (definition, depth + 1)
                inline_expanded(result, expanded, instruction.qubits, instruction.clbits)
        return result

    # An explicit continuation stack avoids a Python call frame for each
    # nested control body or custom gate definition.
    frames = [(id(circuit), lower(circuit, 0))]
    active = {id(circuit)}
    lowered = None
    while frames:
        key, frame = frames[-1]
        try:
            child, depth = frame.send(lowered)
        except StopIteration as done:
            active.remove(key)
            frames.pop()
            lowered = done.value
            continue
        key = id(child)
        if key in active:
            raise conversion_error("PROGRAM_CYCLE", "Cyclic native circuit definition.")
        active.add(key)
        frames.append((key, lower(child, depth)))
        lowered = None
    # SDKs currently discard Circuit.global_phase and emit invalid definitions
    # for zero-wire custom gates. An explicitly declared synthetic basis gate
    # avoids both issues. Rename only that generated token to QASM's primitive.
    text = qasm3.dumps(lowered, basis_gates=("U", marker))
    text = re.sub(r"(?<!\w)" + re.escape(marker) + r"(?!\w)", "gphase", text)
    if len(text.encode("utf-8")) > max_output_bytes:
        raise conversion_error("PROGRAM_OUTPUT_LIMIT", "OpenQASM output exceeds max_output_bytes.")
    if not _verify_flat_qasm3(text):
        parser.parse(text)
    return text, work, tuple(sorted(features))


def _try_fast_parse_flat_qasm3(cleaned, *, max_operations, max_depth, max_matrix_qubits):
    """Linear-time O(G + n) parser for flat standard OpenQASM 3 programs.

    Returns a QuantumProgram on success, or None when the source contains
    control flow, symbolic inputs, custom gates, or syntax needing the full
    OpenQASM 3 AST frontend.
    """
    if _FAST_QASM3_REJECT_RE.search(cleaned) is not None:
        return None

    from ..ir._serialization import register_bit_budget
    from ._qasm import validate_header
    from .adapters._common import dependency
    from .program import QuantumProgram

    validate_header(cleaned, 3)
    dependency("qiskit", "qasm")

    (
        QuantumCircuit,
        QuantumRegister,
        ClassicalRegister,
        Qubit,
        Clbit,
        CircuitInstruction,
        measure_op,
        reset_op,
        Barrier,
        zero_param,
        param_gates,
        UGate,
        cx_op,
    ) = _get_qiskit_parse_specs()

    qc = QuantumCircuit()
    qreg_bits = {}
    creg_bits = {}
    qbit_single = {}
    cbit_single = {}
    total_bits = 0
    register_limit = register_bit_budget()
    op_count = 0
    seen_header = False

    def resolve_qbit(ref):
        lb = ref.find("[")
        if lb == -1:
            return qbit_single.get(ref)
        if not ref.endswith("]"):
            return None
        bits = qreg_bits.get(ref[:lb])
        if bits is None:
            return None
        idx_str = ref[lb + 1 : -1]
        if not idx_str.isdigit():
            return None
        idx = int(idx_str)
        if idx >= len(bits):
            return None
        return bits[idx]

    def resolve_cbit(ref):
        lb = ref.find("[")
        if lb == -1:
            return cbit_single.get(ref)
        if not ref.endswith("]"):
            return None
        bits = creg_bits.get(ref[:lb])
        if bits is None:
            return None
        idx_str = ref[lb + 1 : -1]
        if not idx_str.isdigit():
            return None
        idx = int(idx_str)
        if idx >= len(bits):
            return None
        return bits[idx]

    append_raw = qc._append
    eval_angle = _eval_const_angle

    parts = cleaned.split(";")
    if parts and parts[-1].strip():
        return None
    for raw_stmt in parts[:-1]:
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        if not seen_header:
            if not _FLAT_HEADER_RE.match(stmt):
                return None
            seen_header = True
            continue
        first = stmt[0]
        # Hot path 1: U(a, b, c) q[i]
        if first == "U" and len(stmt) > 2 and stmt[1] == "(":
            rp = stmt.find(")")
            if rp == -1:
                return None
            arg_str = stmt[2:rp]
            q_ref = stmt[rp + 1 :].strip()
            qbit = resolve_qbit(q_ref)
            if qbit is None:
                return None
            raw_args = arg_str.split(",")
            if len(raw_args) != 3:
                return None
            a0 = eval_angle(raw_args[0])
            a1 = eval_angle(raw_args[1])
            a2 = eval_angle(raw_args[2])
            if a0 is None or a1 is None or a2 is None:
                return None
            op_count += 1
            if op_count > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
                )
            append_raw(CircuitInstruction(UGate(a0, a1, a2), (qbit,), ()))
            continue
        # Hot path 2: cx q[i], q[j]
        if first == "c" and stmt.startswith("cx "):
            comma = stmt.find(",", 3)
            if comma == -1:
                return None
            q0 = resolve_qbit(stmt[3:comma].strip())
            q1 = resolve_qbit(stmt[comma + 1 :].strip())
            if q0 is None or q1 is None or q0 is q1:
                return None
            op_count += 1
            if op_count > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
                )
            append_raw(CircuitInstruction(cx_op, (q0, q1), ()))
            continue
        # Hot path 3: gphase(a)
        if first == "g" and stmt.startswith("gphase("):
            if not stmt.endswith(")"):
                return None
            angle = eval_angle(stmt[7:-1])
            if angle is None:
                return None
            qc.global_phase = (qc.global_phase + angle) % _TWO_PI
            continue
        if first == "i" and stmt.startswith("include"):
            if not _FLAT_INCLUDE_RE.match(stmt):
                return None
            continue
        if (first == "q" or first == "b") and stmt.startswith(("qubit", "bit")):
            m = _FLAT_DECL_RE.match(stmt)
            if m is not None:
                kind, size_str, name = m.group(1), m.group(2), m.group(3)
                if (
                    name in qreg_bits
                    or name in creg_bits
                    or name in qbit_single
                    or name in cbit_single
                ):
                    return None
                if size_str is not None:
                    size = int(size_str)
                    if size <= 0:
                        return None
                    total_bits += size
                    if total_bits > register_limit:
                        raise conversion_error(
                            "REGISTER_LIMIT", "SDK register sizes exceed the configured limit."
                        )
                    if kind == "qubit":
                        reg = QuantumRegister(size, name)
                        qc.add_register(reg)
                        qreg_bits[name] = tuple(reg)
                    else:
                        reg = ClassicalRegister(size, name)
                        qc.add_register(reg)
                        creg_bits[name] = tuple(reg)
                else:
                    total_bits += 1
                    if total_bits > register_limit:
                        raise conversion_error(
                            "REGISTER_LIMIT", "SDK register sizes exceed the configured limit."
                        )
                    if kind == "qubit":
                        bit = Qubit()
                        qc.add_bits([bit])
                        qbit_single[name] = bit
                    else:
                        bit = Clbit()
                        qc.add_bits([bit])
                        cbit_single[name] = bit
                continue

        if "=" in stmt:
            m = _FLAT_MEASURE_RE.match(stmt)
            if m is None:
                return None
            cbit = resolve_cbit(m.group(1))
            qbit = resolve_qbit(m.group(2))
            if cbit is None or qbit is None:
                return None
            op_count += 1
            if op_count > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
                )
            append_raw(CircuitInstruction(measure_op, (qbit,), (cbit,)))
            continue

        if first == "m" and stmt.startswith("measure"):
            m = _FLAT_MEASURE_ARROW_RE.match(stmt)
            if m is None:
                return None
            qbit = resolve_qbit(m.group(1))
            cbit = resolve_cbit(m.group(2))
            if qbit is None or cbit is None:
                return None
            op_count += 1
            if op_count > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
                )
            append_raw(CircuitInstruction(measure_op, (qbit,), (cbit,)))
            continue

        if first == "r" and stmt.startswith("reset"):
            m = _FLAT_RESET_RE.match(stmt)
            if m is None:
                return None
            qbit = resolve_qbit(m.group(1))
            if qbit is None:
                return None
            op_count += 1
            if op_count > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
                )
            append_raw(CircuitInstruction(reset_op, (qbit,), ()))
            continue

        if first == "b" and stmt.startswith("barrier"):
            if _FLAT_BARRIER_RE.match(stmt) is None:
                return None
            rest = stmt[7:].strip()
            if rest:
                qbits = tuple(resolve_qbit(tok.strip()) for tok in rest.split(","))
                if any(q is None for q in qbits):
                    return None
            else:
                qbits = tuple(qc.qubits)
            op_count += 1
            if op_count > max_operations:
                raise conversion_error(
                    "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
                )
            append_raw(CircuitInstruction(Barrier(len(qbits)), qbits, ()))
            continue

        m = _FLAT_GATE_CALL_RE.match(stmt)
        if m is None:
            return None
        gname, arg_str, q_str = m.group(1), m.group(2), m.group(3)
        qbits = tuple(resolve_qbit(tok.strip()) for tok in q_str.split(","))
        if any(q is None for q in qbits):
            return None
        nq = len(qbits)
        if nq == 2 and qbits[0] is qbits[1]:
            return None
        if nq > 2 and len(set(qbits)) != nq:
            return None

        if arg_str is None:
            spec = zero_param.get(gname)
            if spec is None or spec[0] != nq:
                return None
            op = spec[1]
        else:
            spec = param_gates.get(gname)
            if spec is None or spec[1] != nq:
                return None
            raw_args = arg_str.split(",")
            if len(raw_args) != spec[0]:
                return None
            vals = []
            for raw_arg in raw_args:
                val = eval_angle(raw_arg)
                if val is None:
                    return None
                vals.append(val)
            op = spec[2](*vals)

        op_count += 1
        if op_count > max_operations:
            raise conversion_error(
                "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
            )
        append_raw(CircuitInstruction(op, qbits, ()))

    if not seen_header:
        return None
    options = [("max_operations", max_operations), ("max_matrix_qubits", max_matrix_qubits)]
    if max_depth is not None:
        options.append(("max_depth", max_depth))
    return QuantumProgram(qc, "qiskit", tuple(options))


def _import_structured_qasm(
    source, *, max_source_bytes, max_operations, max_depth, max_matrix_qubits
):
    """Stage pure input-angle expressions before the SDK's restricted resolver.

    Host parameters can remain nonlinear ParameterExpressions without becoming
    runtime classical instructions. Expressions involving loop indices/variables
    stay in their scope; no host evaluation or dynamic-loop unrolling occurs.
    """
    from ._qasm import clean_source
    from .adapters._common import dependency
    from .program import QuantumProgram

    cleaned = clean_source(source, max_source_bytes)
    dependency("openqasm3", "qasm")

    fast_program = _try_fast_parse_flat_qasm3(
        cleaned,
        max_operations=max_operations,
        max_depth=max_depth,
        max_matrix_qubits=max_matrix_qubits,
    )
    if fast_program is not None:
        return fast_program, False

    from dataclasses import fields

    import openqasm3
    from openqasm3 import ast
    from qiskit.circuit import Parameter

    from ..ir.core import CircuitBuilder
    from .adapters.openqasm import _angle
    from .adapters.qiskit import to_qiskit

    tree = openqasm3.parse(cleaned)
    inputs = {
        node.identifier.name
        for node in tree.statements
        if isinstance(node, ast.IODeclaration)
        and node.io_identifier == ast.IOKeyword.input
        and isinstance(node.type, (ast.FloatType, ast.AngleType))
    }
    fields_cache = {}

    def node_fields(node):
        cls = type(node)
        res = fields_cache.get(cls)
        if res is None:
            res = tuple(f.name for f in fields(cls) if f.name not in {"span", "annotations"})
            fields_cache[cls] = res
        return res

    names, nodes, pending = set(), 0, [(tree, 0)]
    max_ast_depth = None if max_depth is None else max_depth + 16
    max_ast_nodes = max_operations * 16
    while pending:
        node, depth = pending.pop()
        if not isinstance(node, ast.QASMNode):
            continue
        nodes += 1
        if (max_ast_depth is not None and depth > max_ast_depth) or nodes > max_ast_nodes:
            raise conversion_error(
                "PROGRAM_WORK_LIMIT", "OpenQASM syntax tree exceeds depth/work budget."
            )
        if isinstance(node, ast.Identifier):
            names.add(node.name)
        next_depth = depth + 1
        for fname in node_fields(node):
            value = getattr(node, fname)
            if isinstance(value, list):
                pending.extend((x, next_depth) for x in value)
            elif isinstance(value, ast.QASMNode):
                pending.append((value, next_depth))

    if not inputs:
        program = QuantumProgram.from_qasm(
            cleaned,
            version=3,
            max_source_bytes=max_source_bytes,
            max_operations=max_operations,
            max_depth=max_depth,
            max_matrix_qubits=max_matrix_qubits,
        )
        return program, False

    replacements, cache = {}, {}

    def lift(node, allowed):
        try:
            text = openqasm3.dumps(node)
            value = _angle(text, allowed, "native_parameter_expression")
        except ConversionError:
            return descend(node, True, allowed)
        if value.op is not None and value.parameters:
            if text not in cache:
                name = f"_openqml_angle_{len(replacements)}"
                while name in names:
                    name += "_"
                names.add(name)
                replacements[name], cache[text] = value, name
            return ast.Identifier(cache[text])
        return descend(node, True, allowed)

    def descend(node, angle=False, allowed=None):
        allowed = inputs if allowed is None else allowed
        if not isinstance(node, ast.QASMNode):
            return node
        if isinstance(node, (ast.QuantumGateDefinition, ast.SubroutineDefinition)):
            return node
        if isinstance(node, ast.ForInLoop):
            allowed = allowed - {node.identifier.name}
        if isinstance(node, ast.QuantumGate):
            node.arguments = [lift(value, allowed) for value in node.arguments]
            return node
        if isinstance(node, ast.QuantumPhase):
            node.argument = lift(node.argument, allowed)
            return node
        for fname in node_fields(node):
            value = getattr(node, fname)
            if isinstance(value, list):
                available, children = set(allowed), []
                for child in value:
                    children.append(descend(child, angle, available))
                    if isinstance(child, (ast.ClassicalDeclaration, ast.ConstantDeclaration)):
                        available = available - {child.identifier.name}
                setattr(node, fname, children)
            elif isinstance(value, ast.QASMNode):
                setattr(
                    node,
                    fname,
                    lift(value, allowed)
                    if angle and isinstance(value, ast.Expression)
                    else descend(value, angle, allowed),
                )
        return node

    descend(tree)
    if replacements:
        declarations = [
            ast.IODeclaration(
                ast.IOKeyword.input, ast.FloatType(ast.IntegerLiteral(64)), ast.Identifier(name)
            )
            for name in replacements
        ]
        # Include statements and other input declarations can follow these;
        # every synthetic declaration precedes its first use.
        tree.statements = declarations + tree.statements
        staged = openqasm3.dumps(tree)
    else:
        staged = cleaned
    program = QuantumProgram.from_qasm(
        staged,
        version=3,
        max_source_bytes=max_source_bytes,
        max_operations=max_operations,
        max_depth=max_depth,
        max_matrix_qubits=max_matrix_qubits,
    )
    if replacements:
        lookup = {p.name: p for p in program.native.parameters}
        symbols = {name: lookup.get(name, Parameter(name)) for name in inputs}
        angles = {}
        for name, value in replacements.items():
            # Reuse the portable expression graph's SDK lowering instead of a
            # second symbolic evaluator or unchecked string substitution.
            single = CircuitBuilder(1).rx(value, 0).build()
            angles[lookup[name]] = to_qiskit(single, _symbols=symbols).data[0].operation.params[0]
        program = QuantumProgram.capture(
            program.native.assign_parameters(angles), framework="qiskit"
        )
    return program, bool(replacements)


def _freeze_bindings(bindings):
    if bindings is None:
        return None
    if not isinstance(bindings, dict):
        return False
    items = []
    for k, v in bindings.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        items.append((k, float(v)))
    items.sort()
    return tuple(items)


def _clone_cached_conversion(cached):
    if cached.target_format == "qiskit":
        return ProgramConversion(
            cached.value.copy(),
            cached.source_format,
            cached.target_format,
            cached.route,
            cached.static_work,
            cached.features,
        )
    return cached


def compile_program(
    value,
    *,
    target,
    source=None,
    bindings=None,
    strategy="auto",
    max_operations=None,
    max_depth=None,
    max_source_bytes=None,
    max_output_bytes=None,
    max_matrix_qubits=None,
):
    """Compile a captured program, retaining supported native dynamic structure.

    strategy='ir' requests the existing strict Circuit conversion/certification
    path. 'auto'/'native' use Qiskit's structured route for Qiskit/OpenQASM 3;
    other pairs use portable IR (or fail when native was explicitly required).
    Source text uses bounded syntax frontends; host Python runs before capture.
    """
    from ..ir.core import Circuit
    from .conversion import _format, convert
    from .program import QuantumProgram, detect_framework

    max_operations = resolve_operation_limit(max_operations)
    max_source_bytes = resolve_serialization_limit(max_source_bytes)
    max_output_bytes = resolve_serialization_limit(max_output_bytes)
    if max_matrix_qubits is not None:
        max_matrix_qubits = integer(max_matrix_qubits, "max_matrix_qubits", 1)
    if max_depth is not None:
        max_depth = integer(max_depth, "max_depth")
    if not isinstance(strategy, str) or strategy not in {"auto", "native", "ir"}:
        raise conversion_error("PROGRAM_STRATEGY", "strategy must be auto, native or ir.")
    captured, import_options = None, {}
    if isinstance(value, QuantumProgram):
        if source is not None and _format(source) != value.framework:
            raise conversion_error("SOURCE_FORMAT", "Source differs from the captured framework.")
        captured = value
        import_options = dict(value.import_options)
        max_operations = min(
            max_operations,
            integer(import_options.get("max_operations", max_operations), "max_operations", 1),
        )
        if import_options.get("max_depth") is not None:
            captured_depth = integer(import_options["max_depth"], "max_depth")
            max_depth = captured_depth if max_depth is None else min(max_depth, captured_depth)
        if import_options.get("max_matrix_qubits") is not None:
            captured_width = integer(import_options["max_matrix_qubits"], "max_matrix_qubits", 1)
            max_matrix_qubits = (
                captured_width
                if max_matrix_qubits is None
                else min(max_matrix_qubits, captured_width)
            )
        source = value.framework
        value = value.native
    if source is None:
        source = detect_framework(value)
    source, target = _format(source), _format(target)

    # Bounded LRU cache lookup for immutable sources (OpenQASM 3 text and frozen IR Circuits).
    frozen_bindings = _freeze_bindings(bindings)
    str_cache_key = None
    ir_cache_key = None
    if frozen_bindings is not False and not import_options:
        if source == "openqasm3" and isinstance(value, str) and target in {"qiskit", "openqasm3"}:
            digest = hashlib.blake2b(value.encode("utf-8"), digest_size=16).digest()
            str_cache_key = (
                digest,
                len(value),
                source,
                target,
                strategy,
                frozen_bindings,
                max_operations,
                max_depth,
                max_source_bytes,
                max_output_bytes,
                max_matrix_qubits,
            )
            cached = _cache_get(_COMPILATION_CACHE, str_cache_key)
            if cached is not None:
                return _clone_cached_conversion(cached)
        elif (
            source == "ir"
            and isinstance(value, Circuit)
            and target in {"openqasm2", "openqasm3", "json", "qiskit"}
        ):
            ir_cache_key = (
                id(value),
                source,
                target,
                strategy,
                frozen_bindings,
                max_operations,
                max_depth,
                max_output_bytes,
                max_matrix_qubits,
            )
            entry = _cache_get(_IR_COMPILATION_CACHE, ir_cache_key)
            if entry is not None:
                ref, cached = entry
                if ref() is value:
                    return _clone_cached_conversion(cached)
                _IR_COMPILATION_CACHE.pop(ir_cache_key, None)

    native = (
        source in {"qiskit", "openqasm3"} and target in {"qiskit", "openqasm3"} and strategy != "ir"
    )
    if source == "qiskit" and getattr(value, "layout", None) is not None:
        native = native and strategy == "native" and target == "qiskit"

    def portable(*, builtin=False):
        options = {}
        if source in {"openqasm2", "openqasm3"}:
            options.update(max_source_bytes=max_source_bytes)
            if max_matrix_qubits is not None:
                options["max_matrix_qubits"] = max_matrix_qubits
            if builtin:
                options["parser"] = "builtin"
        elif source == "qiskit" and max_matrix_qubits is not None:
            options["max_matrix_qubits"] = max_matrix_qubits
        result = convert(
            captured if captured is not None else value,
            source=source,
            target=target,
            bindings=bindings,
            source_options=options,
            max_operations=max_operations,
            max_depth=max_depth,
            max_output_bytes=max_output_bytes,
        )
        out = ProgramConversion(
            result.value,
            source,
            target,
            "circuit_ir",
            sum(1 for _ in result.circuit.walk_operations()),
        )
        if ir_cache_key is not None:
            _cache_put(
                _IR_COMPILATION_CACHE,
                ir_cache_key,
                (weakref.ref(value), out),
                _COMPILATION_CACHE_MAX,
            )
        elif str_cache_key is not None:
            _cache_put(_COMPILATION_CACHE, str_cache_key, out, _COMPILATION_CACHE_MAX)
        return _clone_cached_conversion(out) if (ir_cache_key or str_cache_key) else out

    if not native:
        if strategy == "native":
            raise conversion_error(
                "NATIVE_ROUTE_UNAVAILABLE", "This format pair requires the portable IR path."
            )
        return portable()
    if set(import_options) - {"max_operations", "max_depth", "max_matrix_qubits"}:
        raise conversion_error(
            "NATIVE_SOURCE_OPTIONS", "Native compilation cannot preserve these source options."
        )
    try:
        lifted = False
        if source == "openqasm3":
            try:
                program, lifted = _import_structured_qasm(
                    value,
                    max_source_bytes=max_source_bytes,
                    max_operations=max_operations,
                    max_depth=max_depth,
                    max_matrix_qubits=max_matrix_qubits,
                )
            except (MissingDependencyError, ImportError):
                if strategy == "auto":
                    return portable(builtin=True)
                raise
            except ConversionError as exc:
                if strategy == "auto" and all(d.code == "SDK_QASM_PARSE" for d in exc.diagnostics):
                    return portable(builtin=True)
                raise
        else:
            from qiskit import QuantumCircuit

            if not isinstance(value, QuantumCircuit):
                raise conversion_error("SOURCE_TYPE", "Expected a native Qiskit QuantumCircuit.")
            program = QuantumProgram.capture(value, framework="qiskit")
        if bindings is not None:
            program = program.bind(bindings)
        if target == "qiskit":
            # Import has already parsed the SDK's supported structured subset.
            # Audit/export also checks scope depth and phase-bearing definitions.
            _, work, features = _native_export(
                program.native,
                max_operations=max_operations,
                max_depth=max_depth,
                max_matrix_qubits=max_matrix_qubits,
                max_output_bytes=max_output_bytes,
                emit_text=False,
            )
            features = tuple(
                sorted(set(features) | ({"symbolic_angle_lifting"} if lifted else set()))
            )
            out = ProgramConversion(
                program.native.copy(), source, target, "native_qiskit", work, features
            )
            if str_cache_key is not None:
                _cache_put(_COMPILATION_CACHE, str_cache_key, out, _COMPILATION_CACHE_MAX)
                return _clone_cached_conversion(out)
            return out
        text, work, features = _native_export(
            program.native,
            max_operations=max_operations,
            max_depth=max_depth,
            max_matrix_qubits=max_matrix_qubits,
            max_output_bytes=max_output_bytes,
            lower_switches=True,
        )
        features = tuple(sorted(set(features) | ({"symbolic_angle_lifting"} if lifted else set())))
        out = ProgramConversion(text, source, target, "native_openqasm3", work, features)
        if str_cache_key is not None:
            _cache_put(_COMPILATION_CACHE, str_cache_key, out, _COMPILATION_CACHE_MAX)
        return out
    except (ConversionError, MissingDependencyError):
        raise
    except ImportError as exc:
        raise MissingDependencyError("Structured compilation requires openqml[qasm].") from exc
    except Exception as exc:
        raise conversion_error("NATIVE_PROGRAM_COMPILATION", str(exc)) from exc
