"""Universal cross-framework quantum IR hub.

Supports multi-dialect detection, bidirectional conversion across OpenQML IR,
OpenQASM 2.0, OpenQASM 3.0/3.1 (including gate modifiers), QIR, JSON-IR,
Qiskit, Cirq, and PennyLane, automatic basis lowering (ZYZ, KAK/CNOT,
Toffoli/Fredkin, GateModifier), and optional roundtrip fidelity certification.
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from ..errors import (
    ConversionError,
    MissingDependencyError,
    ResourceError,
    ValidationError,
    _require_mapping,
)
from ..ir._control import flatten_static_control
from ..ir._serialization import (
    circuit_operation_budget,
    load_json,
    register_bit_budget,
    resolve_serialization_limit,
)
from ..ir._traversal import run_frames
from ..ir.core import (
    CHANNEL_GATES,
    LOOP_OPERATIONS,
    Circuit,
    Operation,
)
from ..ir.parameters import Expression
from ._qasm import clean_source, validate_header
from .portable import PortableProgram
from .qasm31 import (
    GateModifier,
    GateModifierLowerer,
    _emit_multi_ctrl_1q_unitary,
    zyz_decompose,
)
from .qir import export_qir
from .transpile import kak_decompose

DialectKind = Literal[
    "openqml",
    "openqasm2",
    "openqasm3",
    "qir",
    "json_ir",
    "qiskit",
    "cirq",
    "pennylane",
]

SUPPORTED_DIALECTS: tuple[str, ...] = (
    "openqml",
    "openqasm2",
    "openqasm3",
    "qir",
    "json_ir",
    "qiskit",
    "cirq",
    "pennylane",
)

_DIALECT_ALIASES: dict[str, DialectKind] = {
    "ir": "openqml",
    "openqml": "openqml",
    "qasm2": "openqasm2",
    "openqasm2": "openqasm2",
    "qasm3": "openqasm3",
    "qasm31": "openqasm3",
    "openqasm3": "openqasm3",
    "openqasm31": "openqasm3",
    "qir": "qir",
    "llvm": "qir",
    "json": "json_ir",
    "json_ir": "json_ir",
    "qiskit": "qiskit",
    "cirq": "cirq",
    "pennylane": "pennylane",
    "qml": "pennylane",
}

_NON_UNITARY_OPS = frozenset(
    set(CHANNEL_GATES)
    | set(LOOP_OPERATIONS)
    | {"measure", "reset", "if_else", "classical_set", "index_error"}
)

# Legal native gate sets per target dialect (used by Auto-Lowering).
_ALL_1Q_CLIFFORD_ROT = frozenset(
    {"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "p"}
)
_MODIFIER_BASE_BASIS = _ALL_1Q_CLIFFORD_ROT | frozenset({"cx"})
_QASM2_BASIS = _ALL_1Q_CLIFFORD_ROT | frozenset(
    {"u", "cx", "cy", "cz", "swap", "ccx", "measure", "reset", "barrier"}
)
_QASM3_BASIS = _QASM2_BASIS | frozenset(
    {"if_else", "while_loop", "break_loop", "continue_loop", "classical_set"}
)
_QIR_BASIS = _ALL_1Q_CLIFFORD_ROT | frozenset(
    {"cx", "cz", "swap", "measure", "reset", "barrier", "if_else"}
)
_FULL_IR_BASIS = frozenset(
    set(_QASM3_BASIS)
    | set(CHANNEL_GATES)
    | {"sxdg", "rxx", "ryy", "rzz", "iswap", "cp", "crx", "cry", "crz", "ch", "cswap", "unitary"}
)

_TARGET_LEGAL_BASIS: dict[str, frozenset[str]] = {
    "openqml": _FULL_IR_BASIS,
    "json_ir": _FULL_IR_BASIS,
    "openqasm2": _QASM2_BASIS,
    "openqasm3": _QASM3_BASIS,
    "qir": _QIR_BASIS,
    "qiskit": _QASM3_BASIS
    | set(CHANNEL_GATES)
    | {"sxdg", "rxx", "ryy", "rzz", "iswap", "cp", "crx", "cry", "crz", "ch", "cswap", "unitary"},
    "cirq": _QASM2_BASIS
    | set(CHANNEL_GATES)
    | {"rxx", "ryy", "rzz", "iswap", "cswap", "unitary", "if_else", "while_loop"},
    "pennylane": _QASM2_BASIS
    | set(CHANNEL_GATES)
    | {"rxx", "ryy", "rzz", "iswap", "cp", "crx", "cry", "crz", "cswap", "unitary"},
}

_JSON_IR_SCHEMAS = frozenset({"openqml.universal_ir", "openqml.ir", "openqml.portable_program"})

# Standard ECR unitary matrix in MSB qubit order (matching Qiskit ECRGate up to wire convention).
_ECR_MATRIX = (1.0 / math.sqrt(2.0)) * np.array(
    [
        [0.0, 0.0, 1.0, 1.0j],
        [0.0, 0.0, 1.0j, 1.0],
        [1.0, -1.0j, 0.0, 0.0],
        [-1.0j, 1.0, 0.0, 0.0],
    ],
    dtype=np.complex128,
)
_X_MAT = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)

# Precompiled regexes for OpenQASM 3.0/3.1 preprocessing, QIR parsing, and dialect detection.
_MODIFIER_TOKEN_RE = re.compile(
    r"^(ctrl|negctrl)(?:\s*\(\s*(.+?)\s*\))?$"
    r"|^inv$"
    r"|^pow\s*\(\s*(.+?)\s*\)$"
)
_QUBIT_DECL_RE = re.compile(r"^\s*qubit\s*(?:\[\s*(\d+)\s*\])?\s+([A-Za-z_]\w*)\s*$")
_QREG_OLD_RE = re.compile(r"^\s*qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*$")
_QUBIT_INDEX_RE = re.compile(r"^([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]$")
_ECR_WORD_RE = re.compile(r"\becr\b")
_ECR_STMT_RE = re.compile(r"^ecr\s+(.+);$")
_GATE_CALL_RE = re.compile(r"^([A-Za-z_]\w*)(?:\s*\((.*)\))?\s+(.+)$")
_CUSTOM_GATE_DECL_RE = re.compile(
    r"\bgate\s+([A-Za-z_]\w*)(?:\s*\(([^)]*)\))?\s+([^{;]+?)\s*\{([^}]*)\}",
    re.DOTALL,
)

_QIR_NUM_QUBITS_RE = re.compile(r'"required_num_qubits"="(\d+)"')
_QIR_NUM_RESULTS_RE = re.compile(r'"required_num_results"="(\d+)"')
_QIR_CALL_RE = re.compile(
    r"(?:(?:tail|musttail|notail)\s+)?call\s+void\s+@(__quantum__qis__\w+)\((.*)\)"
    r"(?:\s+#\d+)?"
)
_QIR_DOUBLE_RE = re.compile(
    r"double\s+(?:noundef\s+)?([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    r"|0x[0-9a-fA-F]{16})"
)


def _qir_static_pointer(argument, kind):
    # LLVM opaque pointers carry no qubit/result distinction. The QIS
    # signature supplies that distinction; typed pointer kinds must agree.
    pointer = rf"(?:%{kind}\*|ptr)"
    match = re.fullmatch(
        rf"(?P<type>{pointer})\s+(?:noundef\s+)?"
        rf"(?:inttoptr\s*\(\s*i(?:32|64)\s+(?P<index>\d+)\s+to\s+"
        rf"(?P=type)\s*\)|null)",
        argument,
    )
    if not match:
        raise ValidationError(f"Expected static QIR {kind} pointer, got {argument!r}.")
    return int(match.group("index") or 0)


def _qir_static_angle(argument):
    match = _QIR_DOUBLE_RE.fullmatch(argument)
    if not match:
        raise ValidationError(f"Expected a constant QIR double, got {argument!r}.")
    token = match.group(1)
    value = (
        struct.unpack(">d", bytes.fromhex(token[2:]))[0] if token.startswith("0x") else float(token)
    )
    if not math.isfinite(value):
        raise ValidationError("QIR rotation angles must be finite.")
    return value


_QASM3_HEURISTIC_RE = re.compile(
    r"\b(qubit|bit|input\s+float|ctrl\s*@|negctrl\s*@|inv\s*@|pow\s*\()\b"
)
_QASM2_HEURISTIC_RE = re.compile(r"\b(qreg|creg)\b")

# Pre-allocated numeric constants and math functions for safe AST evaluation.
_NUMERIC_CONSTS: dict[str, float] = {"pi": math.pi, "tau": math.tau, "e": math.e}
_NUMERIC_FUNCS: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}

# Pre-allocated QIR QIS lookup tables.
_QIR_QIS_1Q: dict[str, str] = {
    "__quantum__qis__h__body": "h",
    "__quantum__qis__x__body": "x",
    "__quantum__qis__y__body": "y",
    "__quantum__qis__z__body": "z",
    "__quantum__qis__s__body": "s",
    "__quantum__qis__s__adj": "sdg",
    "__quantum__qis__t__body": "t",
    "__quantum__qis__t__adj": "tdg",
    "__quantum__qis__sx__body": "sx",
    "__quantum__qis__sx__adj": "sxdg",
    "__quantum__qis__reset__body": "reset",
}
_QIR_QIS_ROT: dict[str, str] = {
    "__quantum__qis__rx__body": "rx",
    "__quantum__qis__ry__body": "ry",
    "__quantum__qis__rz__body": "rz",
}
_QIR_QIS_2Q: dict[str, str] = {
    "__quantum__qis__cnot__body": "cx",
    "__quantum__qis__cz__body": "cz",
    "__quantum__qis__swap__body": "swap",
    "__quantum__qis__cy__body": "cy",
    "__quantum__qis__ch__body": "ch",
}
_QIR_QIS_3Q = {
    "__quantum__qis__ccx__body": "ccx",
    "__quantum__qis__ccnot__body": "ccx",
    "__quantum__qis__cswap__body": "cswap",
}
_QIR_QIS_ROT_2Q = {
    "__quantum__qis__rxx__body": "rxx",
    "__quantum__qis__ryy__body": "ryy",
    "__quantum__qis__rzz__body": "rzz",
    "__quantum__qis__crx__body": "crx",
    "__quantum__qis__cry__body": "cry",
    "__quantum__qis__crz__body": "crz",
}


@dataclass(frozen=True)
class ConversionDiagnostics:
    """Diagnostics emitted during universal cross-framework conversion and lowering."""

    source_dialect: str
    target_dialect: str
    lowered_gates: dict[str, int] = field(default_factory=dict)
    decomposition_depth_delta: int = 0
    preserved_semantics: bool = True
    notes: tuple[str, ...] = ()
    fallback_used: str | None = None
    parameter_map: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class UniversalConversionResult:
    """Result returned by UniversalConverter.convert and universal_convert."""

    output: Any
    source_dialect: str
    target_dialect: str
    ir_circuit: Circuit
    diagnostics: ConversionDiagnostics
    roundtrip_verified: bool = False
    roundtrip_fidelity: float | None = None
    roundtrip_passed: bool | None = None


def _normalize_dialect(dialect: str, *, label: str = "dialect") -> DialectKind:
    if not isinstance(dialect, str):
        raise ValidationError(f"{label} must be a string; got {type(dialect).__name__}.")
    key = dialect.strip().lower()
    if key not in _DIALECT_ALIASES:
        raise ValidationError(
            f"Unsupported {label} {dialect!r}. Supported dialects: {SUPPORTED_DIALECTS}."
        )
    return _DIALECT_ALIASES[key]


def _circuit_depth(circuit: Circuit) -> int:
    """Compute ASAP layer depth across qubits and classical bits."""
    if not circuit.operations:
        return 0
    n_q = max(1, circuit.num_qubits)
    n_c = max(1, circuit.num_clbits)
    q_depth = [0] * n_q
    c_depth = [0] * n_c
    max_d = 0
    for op in circuit.operations:
        if op.name == "barrier":
            continue
        cur = 0
        qubits = op.qubits
        for q in qubits:
            if q < n_q:
                dq = q_depth[q]
                if dq > cur:
                    cur = dq
        clbits = op.clbits
        if clbits:
            for c in clbits:
                if c < n_c:
                    dc = c_depth[c]
                    if dc > cur:
                        cur = dc
        if op.condition is not None:
            for c in op.condition.bits:
                if c < n_c:
                    dc = c_depth[c]
                    if dc > cur:
                        cur = dc
        nxt = cur + 1
        if op.blocks:
            sub_d = max((_circuit_depth(b) for b in op.blocks), default=0)
            nxt = cur + (sub_d if sub_d > 1 else 1)
        for q in qubits:
            if q < n_q:
                q_depth[q] = nxt
        if clbits:
            for c in clbits:
                if c < n_c:
                    c_depth[c] = nxt
        if nxt > max_d:
            max_d = nxt
    return max_d


def _is_unitary_circuit(circuit: Circuit) -> bool:
    for _, op in circuit.walk_operations():
        if op.name in _NON_UNITARY_OPS:
            return False
    return True


def _circuit_process_fidelity(left: Circuit, right: Circuit) -> float:
    """Multiply squared normalized traces on joint connected components."""
    from ..compute.kernel import check_qubit_memory_budget, get_compute_kernel
    from ..ir._structure import connected_components, remap_circuit
    from .tensor_equiv import _circuit_unitary_tensor, _ops_structurally_equal

    if left.num_qubits != right.num_qubits:
        return 0.0
    if left is right:
        return 1.0
    groups = connected_components((left, right))
    owner = {q: i for i, group in enumerate(groups) for kind, q in group if kind == 0}

    def partition(circuit):
        parts = [[] for _ in groups]
        for op in circuit.operations:
            if op.name != "barrier" and op.qubits:
                parts[owner[op.qubits[0]]].append(op)
        return parts

    result = 1.0
    budget = get_compute_kernel().policy.max_memory_mb or 256
    for group, a, b in zip(groups, partition(left), partition(right), strict=True):
        if len(a) == len(b) and all(
            _ops_structurally_equal(x, y, tol=0.0) for x, y in zip(a, b, strict=True)
        ):
            continue
        wires = {q: i for i, (kind, q) in enumerate(group) if kind == 0}
        check_qubit_memory_budget(
            len(wires),
            exponent_scale=2,
            copies=6,
            max_memory_mb=budget,
            label="Roundtrip process fidelity",
        )
        # Identity factors on idle wires and global phases cancel in |Tr|².
        ua = _circuit_unitary_tensor(remap_circuit(left, wires, {}, operations=a, keep_phase=False))
        ub = _circuit_unitary_tensor(
            remap_circuit(right, wires, {}, operations=b, keep_phase=False)
        )
        result *= min(1.0, float(abs(np.vdot(ua, ub)) / ua.shape[0]) ** 2)
        del ua, ub
    return result


def _append_1q_zyz(ops: list[Operation], q: int, mat: np.ndarray, *, atol: float) -> float:
    alpha, beta, gamma, delta = zyz_decompose(mat, atol=atol)
    if abs(delta) > atol:
        ops.append(Operation("rz", (q,), (delta,)))
    if abs(gamma) > atol:
        ops.append(Operation("ry", (q,), (gamma,)))
    if abs(beta) > atol:
        ops.append(Operation("rz", (q,), (beta,)))
    return float(alpha)


def _synthesize_2q_unitary_with_phase(
    mat: np.ndarray, q0: int, q1: int, *, atol: float
) -> tuple[list[Operation], float]:
    """Exact pure-NumPy KAK + ZYZ synthesis of any 4x4 unitary into {rz, ry, rx, h, cx}."""
    kd = kak_decompose(mat)
    cx_w, cy_w, cz_w = kd.coordinates
    a1, b1 = kd.left_single
    a2, b2 = kd.right_single
    ops: list[Operation] = []
    phase = float(kd.global_phase)
    phase += _append_1q_zyz(ops, q0, a2, atol=atol)
    phase += _append_1q_zyz(ops, q1, b2, atol=atol)
    if abs(cz_w) > atol:
        ops.append(Operation("cx", (q0, q1)))
        ops.append(Operation("rz", (q1,), (-2.0 * cz_w,)))
        ops.append(Operation("cx", (q0, q1)))
    if abs(cx_w) > atol:
        ops.append(Operation("h", (q0,)))
        ops.append(Operation("h", (q1,)))
        ops.append(Operation("cx", (q0, q1)))
        ops.append(Operation("rz", (q1,), (-2.0 * cx_w,)))
        ops.append(Operation("cx", (q0, q1)))
        ops.append(Operation("h", (q0,)))
        ops.append(Operation("h", (q1,)))
    if abs(cy_w) > atol:
        ops.append(Operation("rx", (q0,), (math.pi / 2.0,)))
        ops.append(Operation("rx", (q1,), (math.pi / 2.0,)))
        ops.append(Operation("cx", (q0, q1)))
        ops.append(Operation("rz", (q1,), (-2.0 * cy_w,)))
        ops.append(Operation("cx", (q0, q1)))
        ops.append(Operation("rx", (q0,), (-math.pi / 2.0,)))
        ops.append(Operation("rx", (q1,), (-math.pi / 2.0,)))
    phase += _append_1q_zyz(ops, q0, a1, atol=atol)
    phase += _append_1q_zyz(ops, q1, b1, atol=atol)
    return ops, phase


def _synthesize_2q_unitary(mat: np.ndarray, q0: int, q1: int, *, atol: float) -> list[Operation]:
    ops, _ = _synthesize_2q_unitary_with_phase(mat, q0, q1, atol=atol)
    return ops


def _synthesize_nq_unitary(
    mat: np.ndarray, qubits: tuple[int, ...], *, atol: float
) -> list[Operation]:
    """Pure-NumPy two-level Givens + Gray-code synthesis for n >= 3 qubit unitaries."""
    U = np.asarray(mat, dtype=np.complex128).copy()
    n = len(qubits)
    dim = 1 << n
    if U.shape != (dim, dim) or not np.all(np.isfinite(U)):
        raise ValidationError(f"Expected finite ({dim}, {dim}) unitary matrix; got {U.shape}.")
    if float(np.linalg.norm(U.conj().T @ U - np.eye(dim), ord="fro")) > 1e-8:
        raise ValidationError("Matrix passed to unitary synthesis is not unitary.")

    factors: list[tuple[int, int, np.ndarray]] = []
    cur = U
    for col in range(dim - 1):
        for row in range(col + 1, dim):
            val = cur[row, col]
            if abs(val) <= atol:
                continue
            piv = cur[col, col]
            norm = math.hypot(abs(piv), abs(val))
            if norm <= atol:
                continue
            c_val = piv / norm
            s_val = val / norm
            G = np.array(
                [[c_val, -np.conj(s_val)], [s_val, np.conj(c_val)]],
                dtype=np.complex128,
            )
            r_col = cur[col, :].copy()
            r_row = cur[row, :].copy()
            cur[col, :] = np.conj(G[0, 0]) * r_col + np.conj(G[1, 0]) * r_row
            cur[row, :] = np.conj(G[0, 1]) * r_col + np.conj(G[1, 1]) * r_row
            factors.append((col, row, G))

    diag_phases = np.diag(cur)
    ops: list[Operation] = []

    def _emit_two_level(i0: int, i1: int, mat2: np.ndarray) -> None:
        diff = i0 ^ i1
        if diff == 0:
            return
        steps: list[tuple[int, int]] = []
        state = i0
        for b in range(n - 1, -1, -1):
            mask = 1 << b
            if diff & mask:
                nxt = state ^ mask
                if nxt != i1:
                    steps.append((state, nxt))
                    state = nxt

        def _mcx_pair(s_a: int, s_b: int) -> list[Operation]:
            bit_diff = s_a ^ s_b
            tgt_bit = n - 1 - (bit_diff.bit_length() - 1)
            tgt_q = qubits[tgt_bit]
            ctrls: list[int] = []
            pre_x: list[Operation] = []
            for idx_b in range(n):
                if idx_b == tgt_bit:
                    continue
                q_w = qubits[idx_b]
                bit_val = (s_a >> (n - 1 - idx_b)) & 1
                ctrls.append(q_w)
                if bit_val == 0:
                    pre_x.append(Operation("x", (q_w,)))
            core = _emit_multi_ctrl_1q_unitary(ctrls, tgt_q, _X_MAT, atol=atol)
            return pre_x + core + pre_x

        swap_ops: list[Operation] = []
        for sa, sb in steps:
            swap_ops.extend(_mcx_pair(sa, sb))
        inv_swap_ops: list[Operation] = []
        for sa, sb in reversed(steps):
            inv_swap_ops.extend(_mcx_pair(sa, sb))

        bit_diff = state ^ i1
        tgt_bit = n - 1 - (bit_diff.bit_length() - 1)
        tgt_q = qubits[tgt_bit]
        eff_mat = mat2
        if ((state >> (n - 1 - tgt_bit)) & 1) == 1:
            eff_mat = _X_MAT @ mat2 @ _X_MAT
        ctrls = []
        pre_x = []
        for idx_b in range(n):
            if idx_b == tgt_bit:
                continue
            q_w = qubits[idx_b]
            bit_val = (state >> (n - 1 - idx_b)) & 1
            ctrls.append(q_w)
            if bit_val == 0:
                pre_x.append(Operation("x", (q_w,)))

        ops.extend(swap_ops)
        ops.extend(pre_x)
        ops.extend(_emit_multi_ctrl_1q_unitary(ctrls, tgt_q, eff_mat, atol=atol))
        ops.extend(pre_x)
        ops.extend(inv_swap_ops)

    ph0 = diag_phases[0]
    if abs(ph0 - 1.0) > atol:
        _emit_two_level(0, 1, np.diag([ph0, 1.0 + 0.0j]))
    for idx in range(1, dim):
        ph = diag_phases[idx]
        if abs(ph - 1.0) > atol:
            _emit_two_level(0, idx, np.diag([1.0 + 0.0j, ph]))

    for col, row, G in reversed(factors):
        _emit_two_level(col, row, G)

    return ops


def _lower_operation_with_phase(
    op: Operation,
    legal_basis: frozenset[str],
    *,
    atol: float = 1e-10,
) -> tuple[list[Operation], list[str], Any]:
    """Lower a single Operation recursively into legal_basis.

    Returns (lowered_ops, lowered_gate_names, phase_delta).
    """
    name = op.name
    if op.kraus is not None:
        if name in legal_basis and op.condition is None and not op.blocks:
            return [op], [], 0.0
        raise ValidationError(f"Operation {name!r} with Kraus operators cannot be lowered.")
    if op.condition is not None and name != "if_else":
        raise ValidationError(
            f"Classically conditioned operation {name!r} is not supported without if_else."
        )
    if op.blocks and name != "if_else":
        raise ValidationError(f"Operation {name!r} with control blocks cannot be lowered.")
    if name == "if_else" and "if_else" in legal_basis:
        if op.condition is None:
            raise ValidationError("if_else operation requires a valid classical condition.")
        new_blocks = []
        lowered_names: list[str] = []
        for blk in op.blocks:
            sub_ops: list[Operation] = []
            blk_phase: Any = 0.0
            for sop in blk.operations:
                l_ops, l_names, l_phase = _lower_operation_with_phase(sop, legal_basis, atol=atol)
                sub_ops.extend(l_ops)
                lowered_names.extend(l_names)
                if l_phase != 0.0:
                    blk_phase = blk_phase + l_phase
            new_blocks.append(
                Circuit(
                    blk.num_qubits,
                    operations=tuple(sub_ops),
                    num_clbits=blk.num_clbits,
                    global_phase=blk.global_phase + blk_phase
                    if blk_phase != 0.0
                    else blk.global_phase,
                )
            )
        return (
            [
                Operation(
                    op.name,
                    op.qubits,
                    op.params,
                    op.clbits,
                    op.matrix,
                    op.kraus,
                    op.condition,
                    tuple(new_blocks),
                )
            ],
            lowered_names,
            0.0,
        )

    if name in legal_basis:
        return [op], [], 0.0

    q = op.qubits
    p = op.params
    expanded: list[Operation] = []
    phase_delta: Any = 0.0

    if name == "unitary":
        mat = np.asarray(op.matrix, dtype=np.complex128)
        if len(q) == 1:
            phase_delta = _append_1q_zyz(expanded, q[0], mat, atol=atol)
        elif len(q) == 2:
            expanded, phase_delta = _synthesize_2q_unitary_with_phase(mat, q[0], q[1], atol=atol)
        else:
            expanded = _synthesize_nq_unitary(mat, q, atol=atol)
    elif name == "u":
        theta, phi, lam = p
        expanded = [
            Operation("rz", q, (lam,)),
            Operation("ry", q, (theta,)),
            Operation("rz", q, (phi,)),
        ]
        phase_delta = 0.5 * (phi + lam)
    elif name == "sxdg":
        expanded = [
            Operation("h", q),
            Operation("sdg", q),
            Operation("h", q),
        ]
    elif name == "sx":
        expanded = [
            Operation("h", q),
            Operation("s", q),
            Operation("h", q),
        ]
    elif name == "cy":
        a, b = q
        expanded = [
            Operation("sdg", (b,)),
            Operation("cx", (a, b)),
            Operation("s", (b,)),
        ]
    elif name == "cz":
        a, b = q
        expanded = [
            Operation("h", (b,)),
            Operation("cx", (a, b)),
            Operation("h", (b,)),
        ]
    elif name == "swap":
        a, b = q
        expanded = [
            Operation("cx", (a, b)),
            Operation("cx", (b, a)),
            Operation("cx", (a, b)),
        ]
    elif name == "rzz":
        theta = p[0]
        a, b = q
        expanded = [
            Operation("cx", (a, b)),
            Operation("rz", (b,), (theta,)),
            Operation("cx", (a, b)),
        ]
    elif name == "rxx":
        theta = p[0]
        a, b = q
        expanded = [
            Operation("h", (a,)),
            Operation("h", (b,)),
            Operation("cx", (a, b)),
            Operation("rz", (b,), (theta,)),
            Operation("cx", (a, b)),
            Operation("h", (a,)),
            Operation("h", (b,)),
        ]
    elif name == "ryy":
        theta = p[0]
        a, b = q
        expanded = [
            Operation("rx", (a,), (math.pi / 2.0,)),
            Operation("rx", (b,), (math.pi / 2.0,)),
            Operation("cx", (a, b)),
            Operation("rz", (b,), (theta,)),
            Operation("cx", (a, b)),
            Operation("rx", (a,), (-math.pi / 2.0,)),
            Operation("rx", (b,), (-math.pi / 2.0,)),
        ]
    elif name == "iswap":
        a, b = q
        expanded = [
            Operation("s", (a,)),
            Operation("s", (b,)),
            Operation("h", (a,)),
            Operation("cx", (a, b)),
            Operation("cx", (b, a)),
            Operation("h", (b,)),
        ]
    elif name == "cp":
        theta = p[0]
        a, b = q
        half = theta / 2.0
        expanded = [
            Operation("p", (a,), (half,)),
            Operation("cx", (a, b)),
            Operation("p", (b,), (-half,)),
            Operation("cx", (a, b)),
            Operation("p", (b,), (half,)),
        ]
    elif name == "crz":
        theta = p[0]
        a, b = q
        half = theta / 2.0
        expanded = [
            Operation("rz", (b,), (half,)),
            Operation("cx", (a, b)),
            Operation("rz", (b,), (-half,)),
            Operation("cx", (a, b)),
        ]
    elif name == "cry":
        theta = p[0]
        a, b = q
        half = theta / 2.0
        expanded = [
            Operation("ry", (b,), (half,)),
            Operation("cx", (a, b)),
            Operation("ry", (b,), (-half,)),
            Operation("cx", (a, b)),
        ]
    elif name == "crx":
        theta = p[0]
        a, b = q
        half = theta / 2.0
        expanded = [
            Operation("rz", (b,), (math.pi / 2.0,)),
            Operation("ry", (b,), (half,)),
            Operation("cx", (a, b)),
            Operation("ry", (b,), (-half,)),
            Operation("cx", (a, b)),
            Operation("rz", (b,), (-math.pi / 2.0,)),
        ]
    elif name == "ch":
        a, b = q
        expanded = [
            Operation("s", (b,)),
            Operation("h", (b,)),
            Operation("t", (b,)),
            Operation("cx", (a, b)),
            Operation("tdg", (b,)),
            Operation("h", (b,)),
            Operation("sdg", (b,)),
        ]
    elif name == "ccx":
        a, b, t = q
        expanded = [
            Operation("h", (t,)),
            Operation("cx", (b, t)),
            Operation("tdg", (t,)),
            Operation("cx", (a, t)),
            Operation("t", (t,)),
            Operation("cx", (b, t)),
            Operation("tdg", (t,)),
            Operation("cx", (a, t)),
            Operation("t", (b,)),
            Operation("t", (t,)),
            Operation("h", (t,)),
            Operation("cx", (a, b)),
            Operation("t", (a,)),
            Operation("tdg", (b,)),
            Operation("cx", (a, b)),
        ]
    elif name == "cswap":
        c, a, b = q
        expanded = [
            Operation("cx", (b, a)),
            Operation("ccx", (c, a, b)),
            Operation("cx", (b, a)),
        ]
    else:
        raise ValidationError(
            f"Operation {name!r} is not supported in target basis and has no lowering rule."
        )

    final_ops: list[Operation] = []
    lowered_names: list[str] = [name]
    for sop in expanded:
        sub_ops, sub_names, sub_phase = _lower_operation_with_phase(sop, legal_basis, atol=atol)
        final_ops.extend(sub_ops)
        lowered_names.extend(sub_names)
        if sub_phase != 0.0:
            phase_delta = phase_delta + sub_phase
    return final_ops, lowered_names, phase_delta


def _lower_operation(
    op: Operation,
    legal_basis: frozenset[str],
    *,
    atol: float = 1e-10,
) -> tuple[list[Operation], list[str]]:
    """Lower a single Operation recursively into legal_basis."""
    ops, names, _ = _lower_operation_with_phase(op, legal_basis, atol=atol)
    return ops, names


def _lower_circuit_to_dialect(
    circuit: Circuit,
    target: DialectKind,
    *,
    atol: float = 1e-10,
) -> tuple[Circuit, dict[str, int], int, bool, tuple[str, ...]]:
    """Lower circuit operations into the legal basis of `target`."""
    legal_basis = _TARGET_LEGAL_BASIS[target]
    notes: list[str] = []
    preserved_semantics = True

    work = circuit
    flattened = False
    if target in {"openqasm2", "pennylane"} and work.has_runtime_control:
        work = flatten_static_control(work)
        flattened = True
        if work.has_runtime_control:
            preserved_semantics = False
            notes.append(f"{target} cannot represent general runtime if/else control flow.")

    lowered_counts: dict[str, int] = {}
    out_ops: list[Operation] = []
    any_changed = False
    total_phase_delta: Any = 0.0
    for op in work.operations:
        if op.blocks and op.name in legal_basis:
            new_blocks: list[Circuit] = []
            block_changed = False
            for child_block in op.blocks:
                low_block, b_counts, _, b_preserved, b_notes = _lower_circuit_to_dialect(
                    child_block, target, atol=atol
                )
                new_blocks.append(low_block)
                if low_block is not child_block:
                    block_changed = True
                if not b_preserved:
                    preserved_semantics = False
                for note in b_notes:
                    if note not in notes:
                        notes.append(note)
                for g, cnt in b_counts.items():
                    lowered_counts[g] = lowered_counts.get(g, 0) + cnt
            if block_changed:
                out_ops.append(replace(op, blocks=tuple(new_blocks)))
                any_changed = True
            else:
                out_ops.append(op)
            continue
        if (
            op.name in legal_basis
            and (op.kraus is None or op.name == "kraus")
            and op.condition is None
            and not op.blocks
        ):
            out_ops.append(op)
            continue
        l_ops, l_names, l_phase = _lower_operation_with_phase(op, legal_basis, atol=atol)
        out_ops.extend(l_ops)
        if l_phase != 0.0:
            total_phase_delta = total_phase_delta + l_phase
            any_changed = True
        if l_names or len(l_ops) != 1 or l_ops[0] is not op:
            any_changed = True
        for g in l_names:
            lowered_counts[g] = lowered_counts.get(g, 0) + 1

    if not any_changed and not flattened:
        return work, lowered_counts, 0, preserved_semantics, tuple(notes)

    orig_depth = _circuit_depth(circuit)
    new_global_phase = (
        work.global_phase + total_phase_delta if total_phase_delta != 0.0 else work.global_phase
    )
    lowered = Circuit(
        work.num_qubits,
        operations=tuple(out_ops),
        num_clbits=work.num_clbits,
        global_phase=new_global_phase,
    )
    new_depth = _circuit_depth(lowered)
    depth_delta = new_depth - orig_depth
    return lowered, lowered_counts, depth_delta, preserved_semantics, tuple(notes)


# OpenQASM 3.0 / 3.1 Gate-Modifier & ECR Preprocessor


def _eval_numeric_expr(expr: str, env: Mapping[str, float] | None = None) -> float:
    from ._arithmetic import numeric_expression

    return numeric_expression(expr.strip(), env or {}, _NUMERIC_CONSTS, _NUMERIC_FUNCS)


def _preprocess_qasm3_extensions(source: str, *, atol: float = 1e-10) -> str:
    """Lower OpenQASM 3.1 modifiers (ctrl/negctrl/inv/pow @) and `ecr` into stdgates QASM 3."""
    if "@" not in source and not _ECR_WORD_RE.search(source):
        return source

    cleaned = clean_source(source)
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        if ";" not in raw_line and "{" not in raw_line and "}" not in raw_line:
            lines.append(raw_line)
            continue
        if ("{" in raw_line or "}" in raw_line) and ";" in raw_line:
            indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
            buf_b: list[str] = []
            quote_b: str | None = None
            esc_b = False
            for ch in raw_line:
                if quote_b is not None:
                    buf_b.append(ch)
                    if esc_b:
                        esc_b = False
                    elif ch == "\\":
                        esc_b = True
                    elif ch == quote_b:
                        quote_b = None
                elif ch in ('"', "'"):
                    quote_b = ch
                    buf_b.append(ch)
                elif ch == "{":
                    buf_b.append(ch)
                    seg = "".join(buf_b).strip()
                    if seg:
                        lines.append(indent + seg)
                    buf_b = []
                elif ch == "}":
                    seg = "".join(buf_b).strip()
                    if seg:
                        lines.append(indent + "  " + seg)
                    lines.append(indent + "}")
                    buf_b = []
                elif ch == ";":
                    buf_b.append(ch)
                    seg = "".join(buf_b).strip()
                    if seg:
                        lines.append(indent + seg)
                    buf_b = []
                else:
                    buf_b.append(ch)
            rem_b = "".join(buf_b).strip()
            if rem_b:
                lines.append(indent + rem_b)
            continue
        if ";" not in raw_line:
            lines.append(raw_line)
            continue
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
        buf: list[str] = []
        quote: str | None = None
        escaped = False
        for ch in raw_line:
            buf.append(ch)
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            elif ch in {'"', "'"}:
                quote = ch
            elif ch == ";":
                seg = "".join(buf).strip()
                if seg:
                    lines.append(indent + seg)
                buf.clear()
        tail = "".join(buf).strip()
        if tail:
            lines.append(indent + tail)

    # Single pass to collect qubit register offsets and sizes in O(1) per register.
    qreg_offsets: dict[str, int] = {}
    qreg_sizes: dict[str, int] = {}
    qreg_spans: list[tuple[int, int, str, bool]] = []
    total_qubits = 0
    register_limit = register_bit_budget()
    for line in lines:
        stmt = line.strip().rstrip(";").strip()
        if not stmt:
            continue
        if stmt.startswith("qubit"):
            m_new = _QUBIT_DECL_RE.match(stmt)
            if m_new:
                size_str = m_new.group(1)
                if size_str is not None and len(size_str) > 16:
                    raise ValidationError("Qubit register size exceeds the configured limit.")
                size = int(size_str) if size_str is not None else 1
                if size < 1 or total_qubits + size > register_limit:
                    raise ValidationError("Qubit register size exceeds the configured limit.")
                name = m_new.group(2)
                if name not in qreg_offsets:
                    qreg_offsets[name] = total_qubits
                    qreg_sizes[name] = size
                    qreg_spans.append((total_qubits, total_qubits + size, name, size_str is None))
                    total_qubits += size
        elif stmt.startswith("qreg"):
            m_old = _QREG_OLD_RE.match(stmt)
            if m_old:
                name = m_old.group(1)
                size_str = m_old.group(2)
                if len(size_str) > 16:
                    raise ValidationError("Qubit register size exceeds the configured limit.")
                size = int(size_str)
                if size < 1 or total_qubits + size > register_limit:
                    raise ValidationError("Qubit register size exceeds the configured limit.")
                if name not in qreg_offsets:
                    qreg_offsets[name] = total_qubits
                    qreg_sizes[name] = size
                    qreg_spans.append((total_qubits, total_qubits + size, name, False))
                    total_qubits += size

    def _qubit_name(idx: int) -> str:
        for lo, hi, rname, is_scalar in qreg_spans:
            if lo <= idx < hi:
                return rname if is_scalar else f"{rname}[{idx - lo}]"
        raise ValidationError(f"Qubit index {idx} out of range.")

    def _resolve_qubit(token: str) -> int:
        tok = token.strip()
        m = _QUBIT_INDEX_RE.match(tok)
        if m:
            rname, idx = m.group(1), int(m.group(2))
            if rname not in qreg_offsets:
                raise ValidationError(f"Unknown qubit register {rname!r} in modified gate.")
            if idx < 0 or idx >= qreg_sizes[rname]:
                raise ValidationError(
                    f"Qubit index {idx} out of range for register {rname!r} of size "
                    f"{qreg_sizes[rname]}."
                )
            return qreg_offsets[rname] + idx
        if tok in qreg_offsets:
            if qreg_sizes[tok] != 1:
                raise ValidationError(f"Array operand {tok!r} must be broadcast before lowering.")
            return qreg_offsets[tok]
        raise ValidationError(f"Unsupported qubit operand {token!r} in modified gate.")

    scalar_registers = {name for _, _, name, scalar in qreg_spans if scalar}

    def _broadcast_statement(raw, match, gate_call, modifiers):
        """Expand register operands lane by lane before modifier synthesis."""
        tokens = [token.strip() for token in match.group(3).split(",")]
        widths = {
            qreg_sizes[token]
            for token in tokens
            if token in qreg_sizes and token not in scalar_registers
        }
        if not widths:
            return None
        if len(widths) != 1:
            raise ValidationError("Modified gate array operands must have matching lengths.")
        width = widths.pop()
        indent = raw[: len(raw) - len(raw.lstrip())]
        prefix = (" @ ".join(modifiers) + " @ ") if modifiers else ""
        prefix += gate_call[: match.start(3)]
        return (
            indent
            + prefix
            + ", ".join(
                f"{token}[{i}]" if token in qreg_sizes and token not in scalar_registers else token
                for token in tokens
            )
            + ";"
            for i in range(width)
        )

    def _fmt_op(op: Operation) -> str:
        qubits = op.qubits
        qargs = (
            _qubit_name(qubits[0])
            if len(qubits) == 1
            else (
                f"{_qubit_name(qubits[0])}, {_qubit_name(qubits[1])}"
                if len(qubits) == 2
                else ", ".join(_qubit_name(q) for q in qubits)
            )
        )
        if op.params:
            pargs = ", ".join(
                f"{float(pr.evaluate({})) if isinstance(pr, Expression) else float(pr):.16g}"
                for pr in op.params
            )
            return f"{op.name}({pargs}) {qargs};"
        return f"{op.name} {qargs};"

    # Parse user-defined `gate name[(params)] qargs { body }` declarations.
    custom_gates: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
    for m_gate in _CUSTOM_GATE_DECL_RE.finditer(cleaned):
        cg_name = m_gate.group(1).lower()
        cg_params = (
            tuple(pt.strip() for pt in m_gate.group(2).split(",") if pt.strip())
            if m_gate.group(2) is not None
            else ()
        )
        cg_qubits = tuple(qt.strip() for qt in m_gate.group(3).split(",") if qt.strip())
        cg_body = tuple(st.strip() for st in m_gate.group(4).split(";") if st.strip())
        custom_gates[cg_name] = (cg_params, cg_qubits, cg_body)

    lowerer = GateModifierLowerer(atol=atol)

    def _parse_modifier_tokens(
        mod_tokens: Sequence[str], param_env: Mapping[str, float] | None = None
    ) -> tuple[list[GateModifier], int]:
        mods: list[GateModifier] = []
        ctrl_count = 0
        for mt in mod_tokens:
            mm = _MODIFIER_TOKEN_RE.match(mt)
            if not mm:
                raise ValidationError(f"Unsupported OpenQASM 3.1 gate modifier {mt!r}.")
            if mm.group(1) in {"ctrl", "negctrl"}:
                if mm.group(2):
                    nc_val = _eval_numeric_expr(mm.group(2), env=param_env)
                    if abs(nc_val - round(nc_val)) > 1e-9 or int(round(nc_val)) < 1:
                        raise ValidationError(
                            f"{mm.group(1)} modifier requires a positive integer "
                            f"control count; got {mm.group(2)!r}."
                        )
                    nc = int(round(nc_val))
                else:
                    nc = 1
                mods.append(GateModifier(mm.group(1), num_controls=nc))
                ctrl_count += nc
            elif mt == "inv":
                mods.append(GateModifier("inv"))
            elif mm.group(3) is not None:
                exp_val = _eval_numeric_expr(mm.group(3), env=param_env)
                mods.append(GateModifier("pow", exponent=exp_val))
        return mods, ctrl_count

    _GPHASE_ZERO_RE = re.compile(r"^gphase\s*\((.+)\)$", re.IGNORECASE)

    def _lower_modified_gphase(
        params_gp: tuple[float, ...],
        all_q_gp: list[int],
        mods_gp: list[GateModifier],
        ctrl_n_gp: int,
    ) -> tuple[list[Operation], float | None]:
        if len(all_q_gp) != ctrl_n_gp:
            raise ValidationError(
                f"Gate 'gphase' with {ctrl_n_gp} control(s) expects "
                f"{ctrl_n_gp} qubit(s), got {len(all_q_gp)}."
            )
        if len(params_gp) != 1:
            raise ValidationError(f"Gate 'gphase' expects 1 angle parameter; got {len(params_gp)}.")
        theta_gp = float(params_gp[0])
        eff_mods = []
        for mod in mods_gp:
            if mod.kind == "inv":
                theta_gp = -theta_gp
            elif mod.kind == "pow":
                theta_gp *= float(mod.exponent)
            else:
                eff_mods.append(mod)
        if ctrl_n_gp == 0:
            return [], theta_gp
        last_ctrl_q = all_q_gp[-1]
        outer_ctrls = tuple(all_q_gp[:-1])
        ctrl_polarities: list[bool] = []
        for mod in eff_mods:
            ctrl_polarities.extend([mod.kind == "ctrl"] * mod.num_controls)
        last_is_neg = not ctrl_polarities[-1]
        rem_mods = [
            GateModifier("ctrl" if pol else "negctrl", num_controls=1)
            for pol in ctrl_polarities[:-1]
        ]
        base_p_ops = [Operation("p", (last_ctrl_q,), (theta_gp,))]
        if last_is_neg:
            base_p_ops = [
                Operation("x", (last_ctrl_q,)),
                Operation("p", (last_ctrl_q,), (theta_gp,)),
                Operation("x", (last_ctrl_q,)),
            ]
        if rem_mods:
            sub_gp = Circuit(max(all_q_gp) + 1, operations=tuple(base_p_ops))
            ops_gp = list(
                lowerer.lower_circuit(sub_gp, rem_mods, control_wires=outer_ctrls).operations
            )
        else:
            ops_gp = base_p_ops
        return ops_gp, None

    remaining = circuit_operation_budget()
    active_gates: set[str] = set()

    def charge(amount):
        nonlocal remaining
        remaining -= amount
        if remaining < 0:
            raise ResourceError("Custom gate expansion exceeds the configured operation workspace.")

    def inline_frame(
        cg_name: str,
        actual_params: tuple[float, ...],
        actual_qubits: tuple[int, ...],
    ):
        if cg_name in active_gates:
            raise ValidationError(f"Recursive custom gate dependency involving {cg_name!r}.")
        charge(1)
        active_gates.add(cg_name)
        try:
            formal_params, formal_qubits, body_stmts = custom_gates[cg_name]
            if len(actual_params) != len(formal_params):
                raise ValidationError(
                    f"Custom gate {cg_name!r} expects {len(formal_params)} parameter(s); "
                    f"got {len(actual_params)}."
                )
            if len(actual_qubits) != len(formal_qubits):
                raise ValidationError(
                    f"Custom gate {cg_name!r} expects {len(formal_qubits)} qubit(s); "
                    f"got {len(actual_qubits)}."
                )
            p_env = dict(zip(formal_params, actual_params, strict=True))
            q_env = dict(zip(formal_qubits, actual_qubits, strict=True))
            ops_out: list[Operation] = []
            gphase_acc = 0.0
            for bstmt in body_stmts:
                charge(1)
                if "@" in bstmt:
                    bparts = [pt.strip() for pt in bstmt.split("@")]
                    bmods, bctrl_n = _parse_modifier_tokens(bparts[:-1], param_env=p_env)
                    bcall = bparts[-1]
                else:
                    bmods, bctrl_n = [], 0
                    bcall = bstmt
                bmg0 = _GPHASE_ZERO_RE.match(bcall)
                if bmg0:
                    gp_params = tuple(
                        _eval_numeric_expr(a, env=p_env)
                        for a in bmg0.group(1).split(",")
                        if a.strip()
                    )
                    gp_ops, theta_zero = _lower_modified_gphase(gp_params, [], bmods, bctrl_n)
                    charge(len(gp_ops))
                    ops_out.extend(gp_ops)
                    if theta_zero is not None:
                        gphase_acc += float(theta_zero)
                    continue
                bmg = _GATE_CALL_RE.match(bcall)
                if not bmg:
                    raise ValidationError(
                        f"Invalid statement {bstmt!r} in custom gate {cg_name!r}."
                    )
                sname = bmg.group(1).lower()
                if sname == "u3":
                    sname = "u"
                if sname in _NON_UNITARY_OPS or sname == "barrier":
                    raise ValidationError(
                        f"Non-unitary operation {sname!r} is not supported in modified custom gate "
                        f"{cg_name!r}."
                    )
                sparams = (
                    tuple(
                        _eval_numeric_expr(a, env=p_env)
                        for a in bmg.group(2).split(",")
                        if a.strip()
                    )
                    if bmg.group(2) is not None
                    else ()
                )
                sq_tokens = [t.strip() for t in bmg.group(3).split(",") if t.strip()]
                sall_q: list[int] = []
                for qt in sq_tokens:
                    if qt not in q_env:
                        raise ValidationError(
                            f"Unknown formal qubit {qt!r} in custom gate {cg_name!r}."
                        )
                    sall_q.append(q_env[qt])
                if len(set(sall_q)) != len(sall_q):
                    raise ValidationError(
                        f"Duplicate qubit wire in custom gate {cg_name!r} body: {sall_q}."
                    )
                if sname == "gphase":
                    gp_ops, theta_zero = _lower_modified_gphase(sparams, sall_q, bmods, bctrl_n)
                    charge(len(gp_ops))
                    ops_out.extend(gp_ops)
                    if theta_zero is not None:
                        gphase_acc += float(theta_zero)
                    continue
                if bmods:
                    if len(sall_q) <= bctrl_n:
                        raise ValidationError(
                            f"Gate {sname!r} with {bctrl_n} control(s) received only "
                            f"{len(sall_q)} qubit(s)."
                        )
                    sctrl = tuple(sall_q[:bctrl_n])
                    stgt = tuple(sall_q[bctrl_n:])
                else:
                    sctrl = ()
                    stgt = tuple(sall_q)

                sub_gp = 0.0
                if sname in custom_gates:
                    sub_ops, sub_gp = yield (sname, sparams, stgt)
                elif sname == "ecr":
                    sub_ops, sub_gp = _synthesize_2q_unitary_with_phase(
                        _ECR_MATRIX, stgt[0], stgt[1], atol=atol
                    )
                elif len(stgt) == 1:
                    sub_ops = [Operation(sname, stgt, sparams)]
                else:
                    sub_ops, _, sub_gp_val = _lower_operation_with_phase(
                        Operation(sname, stgt, sparams),
                        _MODIFIER_BASE_BASIS,
                        atol=atol,
                    )
                    sub_gp = float(sub_gp_val)

                if sname not in custom_gates:
                    charge(len(sub_ops))
                if bmods:
                    sub_c = Circuit(max(sall_q) + 1, operations=tuple(sub_ops), global_phase=sub_gp)
                    lowered_sub = lowerer.lower_circuit(sub_c, bmods, control_wires=sctrl)
                    sub_ops = list(lowered_sub.operations)
                    charge(len(sub_ops))
                    gphase_acc += float(lowered_sub.global_phase.constant)
                else:
                    gphase_acc += sub_gp
                ops_out.extend(sub_ops)
            return ops_out, gphase_acc
        finally:
            active_gates.remove(cg_name)

    def _inline_custom_gate(cg_name, actual_params, actual_qubits):
        return run_frames(inline_frame, cg_name, actual_params, actual_qubits)

    out_lines: list[str] = []
    remaining_bytes = resolve_serialization_limit()

    def emit(line):
        nonlocal remaining_bytes
        remaining_bytes -= len(line.encode("utf-8")) + 1
        if remaining_bytes < 0:
            raise ResourceError("Lowered OpenQASM source exceeds the configured byte workspace.")
        out_lines.append(line)

    def emit_all(rows):
        for line in rows:
            emit(line)

    gate_brace_depth = 0
    pending = [iter(lines)]
    while pending:
        raw_line = next(pending[-1], None)
        if raw_line is None:
            pending.pop()
            continue
        stripped = raw_line.strip()
        if gate_brace_depth > 0:
            emit(raw_line)
            gate_brace_depth += stripped.count("{") - stripped.count("}")
            if gate_brace_depth < 0:
                gate_brace_depth = 0
            continue
        if stripped.startswith("gate ") and ("{" in stripped or not stripped.endswith(";")):
            emit(raw_line)
            gate_brace_depth += stripped.count("{") - stripped.count("}")
            if gate_brace_depth < 0:
                gate_brace_depth = 0
            continue
        if "@" not in raw_line and "ecr" not in raw_line:
            emit(raw_line)
            continue
        if not stripped:
            emit(raw_line)
            continue
        if stripped.endswith(";"):
            parts = [part.strip() for part in stripped[:-1].split("@")]
            call = parts[-1]
            broadcast_match = _GATE_CALL_RE.fullmatch(call)
            if broadcast_match and (len(parts) > 1 or broadcast_match.group(1).lower() == "ecr"):
                expanded = _broadcast_statement(raw_line, broadcast_match, call, parts[:-1])
                if expanded is not None:
                    pending.append(iter(expanded))
                    continue
        # Handle `ecr q[0], q[1];` without modifiers
        if "@" not in stripped:
            m_ecr = _ECR_STMT_RE.match(stripped)
            if m_ecr:
                q_tokens = [t.strip() for t in m_ecr.group(1).split(",")]
                if len(q_tokens) != 2:
                    raise ValidationError(f"ecr expects 2 qubits; got {len(q_tokens)}.")
                q0, q1 = _resolve_qubit(q_tokens[0]), _resolve_qubit(q_tokens[1])
                ops = _synthesize_2q_unitary(_ECR_MATRIX, q0, q1, atol=atol)
                indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
                emit_all(indent + _fmt_op(o) for o in ops)
                continue
            emit(raw_line)
            continue

        if not stripped.endswith(";"):
            emit(raw_line)
            continue

        # Parse modifier chain: mod1 @ mod2 @ ... @ gate(params) qargs;
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
        parts = [pt.strip() for pt in stripped[:-1].split("@")]
        mod_tokens, gate_call = parts[:-1], parts[-1]
        modifiers, total_ctrl_wires = _parse_modifier_tokens(mod_tokens)

        mg0 = _GPHASE_ZERO_RE.match(gate_call)
        if mg0:
            params = tuple(_eval_numeric_expr(a) for a in mg0.group(1).split(",") if a.strip())
            gp_ops, theta_zero = _lower_modified_gphase(params, [], modifiers, total_ctrl_wires)
            if theta_zero is not None:
                emit(indent + f"gphase({theta_zero!r});")
            else:
                emit_all(indent + _fmt_op(o) for o in gp_ops)
            continue
        mg = _GATE_CALL_RE.match(gate_call)
        if not mg:
            raise ValidationError(f"Invalid gate call in modified statement: {gate_call!r}.")
        gname = mg.group(1).lower()
        if gname in _NON_UNITARY_OPS or gname == "barrier":
            raise ValidationError(
                f"Gate modifier cannot be applied to non-unitary operation {gname!r}."
            )
        raw_param_strs = (
            tuple(a.strip() for a in mg.group(2).split(",") if a.strip())
            if mg.group(2) is not None
            else ()
        )
        all_q = [_resolve_qubit(t) for t in mg.group(3).split(",")]
        try:
            params = tuple(_eval_numeric_expr(a) for a in raw_param_strs)
        except ValidationError:
            if len(raw_param_strs) == 1 and len(set(all_q)) == len(all_q):
                inv_parity = sum(1 for md in modifiers if md.kind == "inv") % 2
                non_inv = [md for md in modifiers if md.kind != "inv"]
                expr_s = f"-({raw_param_strs[0]})" if inv_parity else raw_param_strs[0]
                q_str = ", ".join(t.strip() for t in mg.group(3).split(",") if t.strip())
                if not non_inv and gname in {
                    "rx",
                    "ry",
                    "rz",
                    "p",
                    "rxx",
                    "ryy",
                    "rzz",
                    "crx",
                    "cry",
                    "crz",
                    "cp",
                }:
                    emit(indent + f"{gname}({expr_s}) {q_str};")
                    continue
                if (
                    len(non_inv) == 1
                    and non_inv[0].kind == "ctrl"
                    and non_inv[0].num_controls == 1
                    and gname in {"rx", "ry", "rz", "p"}
                    and len(all_q) == 2
                ):
                    emit(indent + f"c{gname}({expr_s}) {q_str};")
                    continue
            raise
        if len(set(all_q)) != len(all_q):
            raise ValidationError(f"Duplicate qubit wire in modified gate {gname!r}: {all_q}.")
        if gname == "gphase":
            gp_ops, theta_zero = _lower_modified_gphase(params, all_q, modifiers, total_ctrl_wires)
            if theta_zero is not None:
                emit(indent + f"gphase({theta_zero!r});")
            else:
                emit_all(indent + _fmt_op(o) for o in gp_ops)
            continue
        if len(all_q) <= total_ctrl_wires:
            raise ValidationError(
                f"Gate {gname!r} with {total_ctrl_wires} control(s) received only "
                f"{len(all_q)} qubit(s)."
            )
        ctrl_wires = tuple(all_q[:total_ctrl_wires])
        tgt_wires = tuple(all_q[total_ctrl_wires:])

        emitted_gp = 0.0
        if gname in custom_gates:
            base_ops, cg_gp = _inline_custom_gate(gname, params, tgt_wires)
            sub = Circuit(max(all_q) + 1, operations=tuple(base_ops), global_phase=cg_gp)
            lowered_c = lowerer.lower_circuit(sub, modifiers, control_wires=ctrl_wires)
            lowered_ops = list(lowered_c.operations)
            emitted_gp = float(lowered_c.global_phase.constant)
        elif len(tgt_wires) == 1:
            base_op = Operation(gname, tgt_wires, params)
            if not ctrl_wires:
                sub = Circuit(max(all_q) + 1, operations=(base_op,))
                lowered_c = lowerer.lower_circuit(sub, modifiers, control_wires=())
                lowered_ops = list(lowered_c.operations)
                emitted_gp = float(lowered_c.global_phase.constant)
            else:
                lowered_ops = lowerer.lower_operation(base_op, modifiers, control_wires=ctrl_wires)
        else:
            sub_gp = 0.0
            if gname == "ecr":
                base_ops, sub_gp = _synthesize_2q_unitary_with_phase(
                    _ECR_MATRIX, tgt_wires[0], tgt_wires[1], atol=atol
                )
            else:
                base_ops, _, sub_gp_val = _lower_operation_with_phase(
                    Operation(gname, tgt_wires, params),
                    _MODIFIER_BASE_BASIS,
                    atol=atol,
                )
                sub_gp = float(sub_gp_val)
            sub = Circuit(max(all_q) + 1, operations=tuple(base_ops), global_phase=sub_gp)
            lowered_c = lowerer.lower_circuit(sub, modifiers, control_wires=ctrl_wires)
            lowered_ops = list(lowered_c.operations)
            emitted_gp = float(lowered_c.global_phase.constant)

        if abs(emitted_gp) > atol:
            emit(indent + f"gphase({emitted_gp!r});")
        emit_all(indent + _fmt_op(o) for o in lowered_ops)

    return "\n".join(out_lines) + "\n"


# Lightweight QIR -> OpenQML IR Parser (for roundtrip verification)


def _parse_qir_to_ir(qir_text: str) -> Circuit:
    """Parse canonical OpenQML QIR LLVM-IR text back into an OpenQML Circuit."""
    m_nq = _QIR_NUM_QUBITS_RE.search(qir_text)
    m_nr = _QIR_NUM_RESULTS_RE.search(qir_text)
    ops: list[Operation] = []
    max_q = -1
    max_r = -1

    definitions = 0
    for line in qir_text.splitlines():
        s = line.split(";", 1)[0].strip()
        if not s:
            continue
        if s.startswith("define "):
            definitions += 1
            if definitions > 1:
                raise ValidationError("Static QIR import requires a single entry function.")
        if re.match(r"^(?:br|switch|indirectbr|invoke|callbr)\b", s) or (
            "@__quantum__rt__read_result" in s and not s.startswith("declare ")
        ):
            raise ValidationError(
                "Adaptive QIR control flow cannot be parsed into a flat static Circuit."
            )
        if s.startswith("declare "):
            continue
        m_fn = _QIR_CALL_RE.fullmatch(s)
        if not m_fn:
            if re.search(r"\bcall\b", s):
                # Output recording only describes how to serialize result
                # registers; it does not change the quantum evolution.
                if re.match(
                    r"^(?:(?:tail|musttail|notail)\s+)?call\s+void\s+"
                    r"@__quantum__rt__(?:tuple_record_output|array_record_output|"
                    r"result_record_output|initialize)\(",
                    s,
                ):
                    continue
                raise ValidationError(f"Unsupported or malformed static QIR call: {s!r}.")
            continue
        fn_name, args_str = m_fn.group(1), m_fn.group(2)
        args = [arg.strip() for arg in args_str.split(",")] if args_str.strip() else []
        params = ()
        r_idxs = ()
        adjoint = fn_name.endswith("__adj")
        rotation_body = fn_name.removesuffix("__adj") + "__body" if adjoint else fn_name
        if fn_name in _QIR_QIS_1Q:
            gate, arity = _QIR_QIS_1Q[fn_name], 1
        elif fn_name in _QIR_QIS_2Q:
            gate, arity = _QIR_QIS_2Q[fn_name], 2
        elif fn_name in _QIR_QIS_3Q:
            gate, arity = _QIR_QIS_3Q[fn_name], 3
        elif rotation_body in _QIR_QIS_ROT or rotation_body in _QIR_QIS_ROT_2Q:
            if not args:
                raise ValidationError(f"Missing QIR rotation angle: {s!r}.")
            if rotation_body in _QIR_QIS_ROT:
                gate, arity = _QIR_QIS_ROT[rotation_body], 1
            else:
                gate, arity = _QIR_QIS_ROT_2Q[rotation_body], 2
            angle = _qir_static_angle(args.pop(0))
            params = (-angle if adjoint else angle,)
        elif fn_name == "__quantum__qis__mz__body":
            if len(args) != 2:
                raise ValidationError(f"Invalid QIR measurement arity: {s!r}.")
            gate, arity = "measure", 1
            r_idxs = (_qir_static_pointer(args.pop(), "Result"),)
        else:
            raise ValidationError(f"Unsupported QIR QIS instruction {fn_name!r}: {s!r}.")
        if len(args) != arity:
            raise ValidationError(f"Invalid QIR instruction arity: {s!r}.")
        q_idxs = tuple(_qir_static_pointer(arg, "Qubit") for arg in args)
        max_q = max(max_q, *q_idxs)
        if r_idxs:
            max_r = max(max_r, *r_idxs)
        ops.append(Operation(gate, q_idxs, params, clbits=r_idxs))

    nq = int(m_nq.group(1)) if m_nq else max(1, max_q + 1)
    nr = int(m_nr.group(1)) if m_nr else max(0, max_r + 1)
    if max_q >= nq or max_r >= nr:
        raise ValidationError("QIR static pointer index exceeds the declared register size.")
    return Circuit(max(1, nq), operations=tuple(ops), num_clbits=nr)


# JSON-IR Serialization / Deserialization


def to_json_ir(
    program: Any,
    *,
    source: str | None = None,
    indent: int | None = None,
    as_dict: bool = False,
) -> str | dict[str, Any]:
    """Serialize any supported quantum program into lossless Universal JSON-IR."""
    if isinstance(program, Circuit) and (
        source is None or _normalize_dialect(source, label="source") == "openqml"
    ):
        circuit = program
    else:
        converter = UniversalConverter()
        circuit, _, _ = converter.to_ir(program, source=source)
    payload: dict[str, Any] = {
        "schema": "openqml.universal_ir",
        "version": 1,
        "dialect": "json_ir",
        "num_qubits": circuit.num_qubits,
        "num_clbits": circuit.num_clbits,
        "parameters": list(circuit.parameters),
        "circuit": circuit.to_dict(),
    }
    if as_dict:
        return payload
    return json.dumps(payload, indent=indent, allow_nan=False)


def from_json_ir(
    payload: str | Mapping[str, Any],
    *,
    max_bytes: int = 2_000_000,
) -> Circuit:
    """Deserialize Universal JSON-IR (or OpenQML IR / PortableProgram JSON) losslessly."""
    if isinstance(payload, str):
        data = load_json(payload, max_bytes, label="Universal JSON-IR")
    elif isinstance(payload, Mapping):
        data = dict(payload)
    else:
        raise ValidationError(
            f"JSON-IR payload must be a JSON string or mapping; got {type(payload).__name__}."
        )

    schema = data.get("schema")
    if schema == "openqml.universal_ir":
        version = data.get("version")
        if (
            isinstance(version, bool)
            or version != 1
            or not isinstance(data.get("circuit"), Mapping)
        ):
            raise ValidationError("Invalid openqml.universal_ir payload version or circuit field.")
        circuit = Circuit.from_dict(dict(data["circuit"]))
        if "num_qubits" in data:
            nq = data["num_qubits"]
            if isinstance(nq, bool) or not isinstance(nq, int) or nq != circuit.num_qubits:
                raise ValidationError(
                    f"openqml.universal_ir num_qubits ({nq!r}) does not match "
                    f"circuit.num_qubits ({circuit.num_qubits})."
                )
        if "num_clbits" in data:
            nc_bits = data["num_clbits"]
            if (
                isinstance(nc_bits, bool)
                or not isinstance(nc_bits, int)
                or nc_bits != circuit.num_clbits
            ):
                raise ValidationError(
                    f"openqml.universal_ir num_clbits ({nc_bits!r}) does not match "
                    f"circuit.num_clbits ({circuit.num_clbits})."
                )
        return circuit
    if schema == "openqml.portable_program":
        if not isinstance(data.get("circuit"), Mapping):
            raise ValidationError("Invalid openqml.portable_program payload.")
        return Circuit.from_dict(dict(data["circuit"]))
    if schema == "openqml.ir" or "operations" in data:
        return Circuit.from_dict(data)
    raise ValidationError(f"Unrecognized JSON-IR schema {schema!r}.")


# UniversalConverter & Functional Entry Point


def _bind_validated(circuit: Circuit, bindings: Mapping[str, float]) -> Circuit:
    bmap = _require_mapping(bindings, "bindings")
    param_set = set(circuit.parameters)
    relevant: dict[str, float] = {}
    for k, v in bmap.items():
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Binding for {k!r} must be a finite real number; got {v!r}.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValidationError(f"Binding for {k!r} must be finite; got {v!r}.")
        if k in param_set:
            relevant[k] = fv
    if relevant:
        return circuit.bind(relevant, partial=True)
    return circuit


class UniversalConverter:
    """Universal cross-framework quantum IR conversion and lowering hub."""

    def __init__(
        self,
        *,
        atol: float = 1e-10,
        fidelity_threshold: float = 1.0 - 1e-8,
        allow_fallback: bool = True,
    ) -> None:
        if (
            isinstance(atol, bool)
            or not isinstance(atol, (int, float))
            or atol <= 0
            or not math.isfinite(atol)
        ):
            raise ValidationError("atol must be a finite positive float.")
        if (
            isinstance(fidelity_threshold, bool)
            or not isinstance(fidelity_threshold, (int, float))
            or not (0.0 < fidelity_threshold <= 1.0)
        ):
            raise ValidationError("fidelity_threshold must lie in (0, 1].")
        self.atol = float(atol)
        self.fidelity_threshold = float(fidelity_threshold)
        self.allow_fallback = bool(allow_fallback)

    def detect_dialect(self, program: Any) -> DialectKind:
        """Infer the source dialect of a quantum circuit, source string, or IR payload."""
        if isinstance(program, Circuit):
            return "openqml"
        if isinstance(program, PortableProgram):
            return "openqml"
        if isinstance(program, Mapping):
            schema = program.get("schema")
            if schema in _JSON_IR_SCHEMAS or "operations" in program:
                return "json_ir"
            raise ValidationError("Mapping input does not match any supported JSON-IR schema.")
        if isinstance(program, str):
            stripped = program.lstrip()
            if stripped.startswith("{"):
                try:
                    parsed = load_json(stripped, 8_000_000, label="Dialect detection")
                    if isinstance(parsed, dict) and (
                        parsed.get("schema") in _JSON_IR_SCHEMAS or "operations" in parsed
                    ):
                        return "json_ir"
                except (ValidationError, ValueError, RecursionError):
                    pass
            try:
                cleaned = clean_source(program)
                ver = validate_header(cleaned)
                return "openqasm2" if ver == 2 else "openqasm3"
            except ConversionError as exc:
                if "%Qubit" in program or "@__quantum__qis__" in program:
                    return "qir"
                if _QASM3_HEURISTIC_RE.search(program):
                    return "openqasm3"
                if _QASM2_HEURISTIC_RE.search(program):
                    return "openqasm2"
                raise ValidationError("Could not detect dialect from string input.") from exc

        modules = tuple(base.__module__ for base in type(program).__mro__)
        if any(m.startswith("qiskit") for m in modules):
            return "qiskit"
        if any(m.startswith("cirq") for m in modules):
            return "cirq"
        if any(m.startswith("pennylane") for m in modules):
            return "pennylane"

        # Duck-typed external objects
        if hasattr(program, "circuit") and isinstance(program.circuit, Circuit):
            return "openqml"
        if hasattr(program, "to_qasm") or hasattr(program, "qasm"):
            if hasattr(program, "moments") or hasattr(program, "all_qubits"):
                return "cirq"
            return "qiskit"
        if hasattr(program, "operations") and hasattr(program, "wires"):
            return "pennylane"
        raise ValidationError(
            f"Cannot detect quantum dialect for object of type {type(program).__name__}."
        )

    def to_ir(
        self,
        program: Any,
        *,
        source: str | None = None,
        bindings: Mapping[str, float] | None = None,
    ) -> tuple[Circuit, DialectKind, tuple[str, ...]]:
        """Convert any supported source dialect into normalized OpenQML IR."""
        src_dialect: DialectKind = (
            _normalize_dialect(source, label="source")
            if source is not None
            else self.detect_dialect(program)
        )
        notes: list[str] = []

        if src_dialect == "openqml":
            if isinstance(program, PortableProgram):
                circuit = program.circuit
            elif isinstance(program, Circuit):
                circuit = program
            elif hasattr(program, "circuit") and isinstance(program.circuit, Circuit):
                circuit = program.circuit
            else:
                raise ValidationError(
                    f"Expected OpenQML Circuit or PortableProgram; got {type(program).__name__}."
                )
        elif src_dialect == "json_ir":
            circuit = from_json_ir(program)
        elif src_dialect == "qir":
            if not isinstance(program, str):
                raise ValidationError("QIR source must be a string.")
            circuit = _parse_qir_to_ir(program)
        elif src_dialect in {"openqasm2", "openqasm3"}:
            if not isinstance(program, str):
                raise ValidationError(f"{src_dialect} source must be a string.")
            qasm_src = (
                _preprocess_qasm3_extensions(program, atol=self.atol)
                if src_dialect == "openqasm3"
                else program
            )
            from .conversion import convert as _legacy_convert

            try:
                circuit = _legacy_convert(qasm_src, source=src_dialect, target="ir").value
            except ConversionError as exc:
                raise ValidationError(str(exc)) from exc
        elif src_dialect in {"qiskit", "cirq", "pennylane"}:
            circuit, ext_notes = self._import_external(program, src_dialect)
            notes.extend(ext_notes)
        else:
            raise ValidationError(f"Unsupported source dialect {src_dialect!r}.")

        if bindings is not None:
            circuit = _bind_validated(circuit, bindings)

        return circuit, src_dialect, tuple(notes)

    def _import_external(
        self, program: Any, dialect: Literal["qiskit", "cirq", "pennylane"]
    ) -> tuple[Circuit, list[str]]:
        if isinstance(program, PortableProgram):
            return program.circuit, [f"Imported {dialect} PortableProgram directly into IR."]

        from .conversion import convert as _legacy_convert

        try:
            res = _legacy_convert(program, source=dialect, target="ir")
            return res.value, []
        except (MissingDependencyError, ImportError, RuntimeError, SystemError, OSError) as exc:
            if not self.allow_fallback:
                raise MissingDependencyError(
                    f"Cannot import {dialect} dependency ({exc})."
                ) from exc
            if hasattr(program, "to_qasm") and callable(program.to_qasm):
                qasm_text = program.to_qasm()
                c, _, _ = self.to_ir(qasm_text)
                return c, [f"Fallback: imported duck-typed {dialect} object via to_qasm()."]
            if hasattr(program, "qasm") and callable(program.qasm):
                qasm_text = program.qasm()
                c, _, _ = self.to_ir(qasm_text)
                return c, [f"Fallback: imported duck-typed {dialect} object via qasm()."]
            if hasattr(program, "circuit") and isinstance(program.circuit, Circuit):
                return program.circuit, [f"Fallback: extracted Circuit from {dialect} wrapper."]
            raise MissingDependencyError(
                f"Cannot load {dialect} ({exc}) and input has no QASM/PortableProgram fallback."
            ) from exc
        except ConversionError as exc:
            if self.allow_fallback:
                if hasattr(program, "to_qasm") and callable(program.to_qasm):
                    qasm_text = program.to_qasm()
                    c, _, _ = self.to_ir(qasm_text)
                    return c, [f"Fallback: imported duck-typed {dialect} object via to_qasm()."]
                if hasattr(program, "qasm") and callable(program.qasm):
                    qasm_text = program.qasm()
                    c, _, _ = self.to_ir(qasm_text)
                    return c, [f"Fallback: imported duck-typed {dialect} object via qasm()."]
                if hasattr(program, "circuit") and isinstance(program.circuit, Circuit):
                    return program.circuit, [f"Fallback: extracted Circuit from {dialect} wrapper."]
            raise ValidationError(str(exc)) from exc

    def from_ir(
        self,
        circuit: Circuit,
        target: DialectKind,
        *,
        source_dialect: str = "openqml",
        bindings: Mapping[str, float] | None = None,
        json_as_dict: bool = False,
    ) -> tuple[Any, ConversionDiagnostics, Circuit]:
        """Lower OpenQML IR to target's legal basis and export to `target`."""
        if not isinstance(circuit, Circuit):
            raise ValidationError(f"Expected Circuit; got {type(circuit).__name__}.")
        tgt_dialect = _normalize_dialect(target, label="target")

        work = _bind_validated(circuit, bindings) if bindings is not None else circuit

        lowered, lowered_counts, depth_delta, preserved, notes_list = _lower_circuit_to_dialect(
            work, tgt_dialect, atol=self.atol
        )
        notes = list(notes_list)
        fallback_used: str | None = None
        param_map: dict[str, str] = {}

        if tgt_dialect == "openqml":
            output = lowered
        elif tgt_dialect == "json_ir":
            output = to_json_ir(lowered, source="openqml", as_dict=json_as_dict)
        elif tgt_dialect == "qir":
            from .qir import _requires_adaptive_profile

            profile: Literal["base", "adaptive"] = (
                "adaptive" if _requires_adaptive_profile(lowered) else "base"
            )
            output = export_qir(lowered, profile=profile)

            def _has_nonzero_gp(circ: Circuit) -> bool:
                if abs(float(circ.global_phase.constant)) > self.atol:
                    return True
                for op in circ.operations:
                    for blk in op.blocks:
                        if _has_nonzero_gp(blk):
                            return True
                return False

            has_gp = _has_nonzero_gp(lowered)
            has_qir_lossy = any(
                op.name in {"p", "u", "cp", "barrier"} for _, op in lowered.walk_operations()
            )
            if has_gp or has_qir_lossy:
                preserved = False
                notes.append(
                    "QIR Base/Adaptive Profile does not encode global phase or scheduling barriers."
                )
        elif tgt_dialect in {"openqasm2", "openqasm3"}:
            from .conversion import convert as _legacy_convert

            try:
                res = _legacy_convert(lowered, source="ir", target=tgt_dialect)
                output = res.value
                if getattr(res, "parameter_map", None):
                    param_map = dict(res.parameter_map)
                    for orig_p, new_p in param_map.items():
                        notes.append(
                            f"Parameter {orig_p!r} renamed to {new_p!r} for {tgt_dialect}."
                        )
            except ConversionError as exc:
                raise ValidationError(str(exc)) from exc
        elif tgt_dialect in {"qiskit", "cirq", "pennylane"}:
            from .conversion import convert as _legacy_convert

            try:
                res = _legacy_convert(lowered, source="ir", target=tgt_dialect)
                output = res.value
            except (MissingDependencyError, ImportError, RuntimeError, SystemError, OSError) as exc:
                if not self.allow_fallback:
                    raise MissingDependencyError(f"Cannot export to {tgt_dialect}: {exc}") from exc
                output = PortableProgram(lowered, tgt_dialect)
                fallback_used = "portable_program"
                notes.append(
                    f"Fallback: {tgt_dialect} runtime unavailable ("
                    f"{type(exc).__name__}); returned PortableProgram."
                )
        else:
            raise ValidationError(f"Unsupported target dialect {tgt_dialect!r}.")

        diag = ConversionDiagnostics(
            source_dialect=source_dialect,
            target_dialect=tgt_dialect,
            lowered_gates=lowered_counts,
            decomposition_depth_delta=depth_delta,
            preserved_semantics=preserved,
            notes=tuple(notes),
            fallback_used=fallback_used,
            parameter_map=param_map,
        )
        return output, diag, lowered

    def _verify_roundtrip(
        self,
        source_ir: Circuit,
        output: Any,
        target_dialect: DialectKind,
    ) -> tuple[bool, float | None, bool | None]:
        """Verify unitary or distribution equivalence across source_ir and re-imported output."""
        if source_ir.parameters:
            return False, None, None

        if target_dialect == "qir" and (
            source_ir.has_runtime_control
            or any(op.name == "if_else" for _, op in source_ir.walk_operations())
        ):
            return False, None, None
        if isinstance(output, PortableProgram):
            rt_circuit = output.circuit
        elif target_dialect == "openqml":
            rt_circuit = output
        else:
            rt_circuit, _, _ = self.to_ir(output, source=target_dialect)

        if _is_unitary_circuit(source_ir) and _is_unitary_circuit(rt_circuit):
            try:
                fidelity = _circuit_process_fidelity(source_ir, rt_circuit)
            except ResourceError:
                return False, None, None
            return True, fidelity, fidelity >= self.fidelity_threshold

        if not source_ir.has_runtime_control and not rt_circuit.has_runtime_control:
            from ..sim.dense import execute

            if source_ir.has_measurements or rt_circuit.has_measurements:
                if source_ir.num_clbits != rt_circuit.num_clbits:
                    return True, 0.0, False
                from .._random import resolve_seed

                shared_seed = resolve_seed(None)
                res_src = execute(source_ir, shots=4096, seed=shared_seed)
                res_rt = execute(rt_circuit, shots=4096, seed=shared_seed)
                c_src = dict(res_src.counts)
                c_rt = dict(res_rt.counts)
                tot_src = float(sum(c_src.values()))
                tot_rt = float(sum(c_rt.values()))
                if tot_src <= 0.0 or tot_rt <= 0.0:
                    return True, 0.0, False
                keys = set(c_src) | set(c_rt)
                bc = sum(
                    math.sqrt((c_src.get(k, 0) / tot_src) * (c_rt.get(k, 0) / tot_rt)) for k in keys
                )
                fid = min(1.0, bc * bc)
                return True, fid, bool(fid > self.fidelity_threshold)
            p_src = np.asarray(execute(source_ir).probabilities, dtype=np.float64)
            p_rt = np.asarray(execute(rt_circuit).probabilities, dtype=np.float64)
            if p_src.shape == p_rt.shape:
                bc = float(np.sum(np.sqrt(np.maximum(p_src, 0.0) * np.maximum(p_rt, 0.0))))
                fid = min(1.0, bc * bc)
                return True, fid, bool(fid > self.fidelity_threshold)

        return False, None, None

    def convert(
        self,
        program: Any,
        target: DialectKind | str,
        *,
        source: str | None = None,
        bindings: Mapping[str, float] | None = None,
        verify_roundtrip: bool = False,
        json_as_dict: bool = False,
    ) -> UniversalConversionResult:
        """Convert `program` from any supported dialect to `target` with auto-lowering."""
        if not isinstance(verify_roundtrip, bool):
            raise ValidationError("verify_roundtrip must be a boolean.")
        if not isinstance(json_as_dict, bool):
            raise ValidationError("json_as_dict must be a boolean.")

        tgt_dialect = _normalize_dialect(target, label="target")
        src_ir, src_dialect, import_notes = self.to_ir(program, source=source, bindings=bindings)
        # bindings were already validated and applied in to_ir; skip duplicate binding pass.
        output, diag, lowered_ir = self.from_ir(
            src_ir,
            tgt_dialect,
            source_dialect=src_dialect,
            bindings=None,
            json_as_dict=json_as_dict,
        )
        if import_notes:
            diag = ConversionDiagnostics(
                source_dialect=diag.source_dialect,
                target_dialect=diag.target_dialect,
                lowered_gates=diag.lowered_gates,
                decomposition_depth_delta=diag.decomposition_depth_delta,
                preserved_semantics=diag.preserved_semantics,
                notes=tuple(import_notes) + diag.notes,
                fallback_used=diag.fallback_used,
                parameter_map=diag.parameter_map,
            )

        rt_verified = False
        rt_fidelity: float | None = None
        rt_passed: bool | None = None
        if verify_roundtrip:
            rt_verified, rt_fidelity, rt_passed = self._verify_roundtrip(
                src_ir, output, tgt_dialect
            )

        return UniversalConversionResult(
            output=output,
            source_dialect=src_dialect,
            target_dialect=tgt_dialect,
            ir_circuit=lowered_ir,
            diagnostics=diag,
            roundtrip_verified=rt_verified,
            roundtrip_fidelity=rt_fidelity,
            roundtrip_passed=rt_passed,
        )


def universal_convert(
    program: Any,
    target: DialectKind | str,
    *,
    source: str | None = None,
    bindings: Mapping[str, float] | None = None,
    verify_roundtrip: bool = False,
    allow_fallback: bool = True,
    json_as_dict: bool = False,
    atol: float = 1e-10,
) -> UniversalConversionResult:
    """Functional entry point for universal cross-framework quantum IR conversion."""
    converter = UniversalConverter(atol=atol, allow_fallback=allow_fallback)
    return converter.convert(
        program,
        target,
        source=source,
        bindings=bindings,
        verify_roundtrip=verify_roundtrip,
        json_as_dict=json_as_dict,
    )


__all__ = [
    "ConversionDiagnostics",
    "DialectKind",
    "SUPPORTED_DIALECTS",
    "UniversalConversionResult",
    "UniversalConverter",
    "from_json_ir",
    "to_json_ir",
    "universal_convert",
]
