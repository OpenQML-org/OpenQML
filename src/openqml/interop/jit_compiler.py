"""Multi-target quantum-classical hybrid JIT compiler and cached execution plan."""

from __future__ import annotations

import copy
import hashlib
import math
import re
import struct
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..autodiff.adjoint import adjoint_vjp
from ..compute.kernel import check_qubit_memory_budget, get_compute_kernel
from ..errors import OpenQMLError, ResourceError, ValidationError, conversion_error
from ..ir.core import UNITARY_GATES, Circuit, Operation
from ..ir.observables import Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString
from ..ir.parameters import Expression, expression
from ..sim._fusion import (
    _DIAGONAL,
    FixedMatrix,
    FusedGateBlock,
    _mask_to_qubits,
    _window_wire_bits,
    embed_numpy_nd,
    fuse_circuit_gates,
)
from ..sim.dense import (
    _apply_matrix,
    _dense_capacity,
    _expectation_from_state,
    _gate_matrix,
    _resource_check,
    _TensorOps,
)
from ..sim.dense import (
    statevector as _dense_statevector,
)

if TYPE_CHECKING:
    from .mlir_bridge import HybridSSAGraph

_Observable = PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian | str
_VALID_TARGETS = frozenset({"fused_ir", "c99", "qir", "openqasm3", "ssa"})
_ADMITTED_OPS = UNITARY_GATES | {"barrier"}
_DYNAMIC_CONTROL_OPS = frozenset(
    {"if_else", "while_loop", "break_loop", "continue_loop", "classical_set", "index_error"}
)
_NUMPY_OPS = _TensorOps("numpy")
_STRUCT_D = struct.Struct("<d")
_STRUCT_I = struct.Struct("<I")
_STRUCT_2I = struct.Struct("<II")
_STRUCT_3I = struct.Struct("<III")
_STRUCT_CDI = struct.Struct("<cdI")
_OP_NAME_TAG_CACHE: dict[str, bytes] = {}
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_EXP_PI_4 = complex(_INV_SQRT2, _INV_SQRT2)
_EXP_M_PI_4 = complex(_INV_SQRT2, -_INV_SQRT2)
_FIXED_1Q_SCALARS: dict[str, tuple[complex, complex, complex, complex]] = {
    "id": (1.0 + 0j, 0j, 0j, 1.0 + 0j),
    "x": (0j, 1.0 + 0j, 1.0 + 0j, 0j),
    "y": (0j, -1j, 1j, 0j),
    "z": (1.0 + 0j, 0j, 0j, -1.0 + 0j),
    "h": (_INV_SQRT2 + 0j, _INV_SQRT2 + 0j, _INV_SQRT2 + 0j, -_INV_SQRT2 + 0j),
    "s": (1.0 + 0j, 0j, 0j, 1j),
    "sdg": (1.0 + 0j, 0j, 0j, -1j),
    "t": (1.0 + 0j, 0j, 0j, _EXP_PI_4),
    "tdg": (1.0 + 0j, 0j, 0j, _EXP_M_PI_4),
    "sx": (0.5 + 0.5j, 0.5 - 0.5j, 0.5 - 0.5j, 0.5 + 0.5j),
    "sxdg": (0.5 - 0.5j, 0.5 + 0.5j, 0.5 + 0.5j, 0.5 - 0.5j),
}


def _const_angle(expr: Expression) -> float | None:
    if expr.op is None:
        return None if expr.terms else expr.constant
    if expr._parameter_free:
        return float(expr.evaluate({}))
    return None


def _build_block_index_tables() -> tuple[
    dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    pairs_1q: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    quads_2q: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in (1, 2, 3, 4):
        dim = 1 << k
        all_idx = np.arange(dim, dtype=np.intp)
        for p in range(k):
            bit = 1 << (k - 1 - p)
            i0 = all_idx[(all_idx & bit) == 0]
            pairs_1q[(k, p)] = (i0, i0 | bit)
        if k >= 2:
            for p0 in range(k):
                b0 = 1 << (k - 1 - p0)
                for p1 in range(k):
                    if p0 == p1:
                        continue
                    b1 = 1 << (k - 1 - p1)
                    i00 = all_idx[((all_idx & b0) == 0) & ((all_idx & b1) == 0)]
                    quads_2q[(k, p0, p1)] = (i00, i00 | b1, i00 | b0, i00 | b0 | b1)
    return pairs_1q, quads_2q


_BLOCK_PAIRS_1Q, _BLOCK_QUADS_2Q = _build_block_index_tables()


@dataclass(frozen=True)
class JITCompileConfig:
    """Configuration for QuantumJITCompiler."""

    opt_level: int = 2
    target: Literal["fused_ir", "c99", "qir", "openqasm3", "ssa"] = "fused_ir"
    enable_cache: bool = True
    verify_equivalence: bool = True
    max_fused_qubits: int = 3
    max_cache_size: int = 128

    def __post_init__(self) -> None:
        if (
            isinstance(self.opt_level, bool)
            or not isinstance(self.opt_level, int)
            or self.opt_level not in {0, 1, 2, 3}
        ):
            raise ValidationError(
                f"opt_level must be an integer in {{0, 1, 2, 3}}; got {self.opt_level!r}."
            )
        if not isinstance(self.target, str) or self.target not in _VALID_TARGETS:
            raise ValidationError(
                f"target must be one of {tuple(sorted(_VALID_TARGETS))}; got {self.target!r}."
            )
        if type(self.enable_cache) is not bool:
            raise ValidationError("enable_cache must be a bool.")
        if type(self.verify_equivalence) is not bool:
            raise ValidationError("verify_equivalence must be a bool.")
        if (
            isinstance(self.max_fused_qubits, bool)
            or not isinstance(self.max_fused_qubits, int)
            or self.max_fused_qubits < 1
        ):
            raise ValidationError("max_fused_qubits must be a positive integer.")
        if (
            isinstance(self.max_cache_size, bool)
            or not isinstance(self.max_cache_size, int)
            or self.max_cache_size < 1
        ):
            raise ValidationError("max_cache_size must be an integer >= 1.")


@dataclass(frozen=True)
class JITReport:
    """Compilation metrics and verification summary."""

    original_gate_count: int
    compiled_gate_count: int
    fused_blocks: int
    cache_hit: bool
    compile_time_ms: float
    fidelity_verified: bool
    target: str


@dataclass(frozen=True)
class _CompiledBlock:
    """Internal pre-lowered execution block for fast statevector evolution."""

    qubits: tuple[int, ...]
    fixed_matrix: np.ndarray | None
    pieces: tuple[np.ndarray | Operation, ...]


def _compile_blocks(blocks: tuple[FusedGateBlock, ...]) -> tuple[_CompiledBlock, ...]:
    compiled: list[_CompiledBlock] = []
    for block in blocks:
        pieces = block.pieces
        if pieces and all(type(piece) is FixedMatrix for piece in pieces):
            if len(pieces) == 1:
                frozen_mat = pieces[0].as_numpy()
            else:
                combined: np.ndarray | None = None
                for piece in pieces:
                    mat = piece.as_numpy()
                    combined = mat if combined is None else mat @ combined
                frozen_mat = np.ascontiguousarray(combined)
                frozen_mat.setflags(write=False)
            compiled.append(
                _CompiledBlock(
                    qubits=block.qubits,
                    fixed_matrix=frozen_mat,
                    pieces=(),
                )
            )
        else:
            pre_list: list[np.ndarray | Operation] = []
            for piece in pieces:
                if type(piece) is FixedMatrix:
                    pre_list.append(piece.as_numpy())
                else:
                    pre_list.append(piece)
            compiled.append(
                _CompiledBlock(
                    qubits=block.qubits,
                    fixed_matrix=None,
                    pieces=tuple(pre_list),
                )
            )
    return tuple(compiled)


def _append_expr_bytes(chunks: list[bytes], expr: Expression) -> None:
    append = chunks.append
    pack_i = _STRUCT_I.pack
    pack_d = _STRUCT_D.pack
    pack_cdi = _STRUCT_CDI.pack
    if expr.op is None:
        c = float(expr.constant)
        if c == 0.0:
            c = 0.0
        terms = expr.terms
        if not terms:
            append(pack_cdi(b"A", c, 0))
            return
        append(pack_cdi(b"A", c, len(terms)))
        for name, coeff in terms:
            cf = float(coeff)
            if cf == 0.0:
                cf = 0.0
            nb = name.encode("utf-8")
            append(pack_i(len(nb)))
            append(nb)
            append(pack_d(cf))
        return
    stack: list[Expression] = [expr]
    while stack:
        cur = stack.pop()
        c = float(cur.constant)
        if c == 0.0:
            c = 0.0
        terms = cur.terms
        if cur.op is None:
            append(pack_cdi(b"A", c, len(terms)))
            for name, coeff in terms:
                cf = float(coeff)
                if cf == 0.0:
                    cf = 0.0
                nb = name.encode("utf-8")
                append(pack_i(len(nb)))
                append(nb)
                append(pack_d(cf))
        else:
            append(pack_cdi(b"N", c, len(terms)))
            for name, coeff in terms:
                cf = float(coeff)
                if cf == 0.0:
                    cf = 0.0
                nb = name.encode("utf-8")
                append(pack_i(len(nb)))
                append(nb)
                append(pack_d(cf))
            ob = cur.op.encode("utf-8")
            append(pack_i(len(ob)))
            append(ob)
            append(pack_i(len(cur.args)))
            for arg in reversed(cur.args):
                stack.append(arg)


def _hash_expr(hasher: Any, expr: Expression) -> None:
    chunks: list[bytes] = []
    _append_expr_bytes(chunks, expr)
    hasher.update(b"".join(chunks))


def _circuit_fingerprint(circuit: Circuit) -> bytes:
    """Compact 160-bit structural fingerprint of a unitary circuit."""
    chunks: list[bytes] = []
    append = chunks.append
    pack_i = _STRUCT_I.pack
    pack_2i = _STRUCT_2I.pack
    pack_3i = _STRUCT_3I.pack
    pack_cdi = _STRUCT_CDI.pack
    tag_cache = _OP_NAME_TAG_CACHE

    nq, nc = circuit.num_qubits, circuit.num_clbits
    wide = max(nq, nc) > 0xFFFFFFFF
    if wide:
        field_bytes = (max(nq, nc).bit_length() + 7) // 8
        append(pack_2i(0, field_bytes))
        append(nq.to_bytes(field_bytes, "little"))
        append(nc.to_bytes(field_bytes, "little"))
    else:
        append(pack_2i(nq, nc))
    _append_expr_bytes(chunks, circuit.global_phase)
    ops = circuit.operations
    append(pack_i(len(ops)))
    for op in ops:
        name = op.name
        tag = tag_cache.get(name)
        if tag is None:
            nb = name.encode("ascii")
            tag = pack_i(len(nb)) + nb
            tag_cache[name] = tag
        append(tag)
        qs = op.qubits
        k = len(qs)
        if wide:
            append(pack_i(k))
            for q in qs:
                append(q.to_bytes(field_bytes, "little"))
        elif k == 1:
            append(pack_2i(1, qs[0]))
        elif k == 2:
            append(pack_3i(2, qs[0], qs[1]))
        else:
            append(pack_i(k))
            for q in qs:
                append(pack_i(q))
        ps = op.params
        if not ps:
            append(b"\x00\x00\x00\x00")
        elif len(ps) == 1 and ps[0].op is None and not ps[0].terms:
            c = float(ps[0].constant)
            if c == 0.0:
                c = 0.0
            append(b"\x01\x00\x00\x00" + pack_cdi(b"A", c, 0))
        else:
            append(pack_i(len(ps)))
            for p in ps:
                _append_expr_bytes(chunks, p)
        if op.matrix is None:
            append(b"0")
        else:
            arr = np.asarray(op.matrix, dtype=np.complex128)
            re_part = np.where(arr.real == 0.0, 0.0, arr.real)
            im_part = np.where(arr.imag == 0.0, 0.0, arr.imag)
            norm_arr = np.ascontiguousarray(re_part + 1j * im_part, dtype=np.complex128)
            append(b"M")
            append(pack_2i(norm_arr.shape[0], norm_arr.shape[1]))
            append(norm_arr.tobytes())
    return hashlib.blake2b(b"".join(chunks), digest_size=20).digest()


def _validate_jit_circuit(circuit: Circuit) -> None:
    if circuit.has_runtime_control:
        raise ValidationError("QuantumJITCompiler does not support dynamic classical control flow.")
    if circuit.has_effects:
        raise ValidationError(
            "QuantumJITCompiler only supports unitary circuits (measurements, resets, "
            "and channels are not supported)."
        )
    admitted = _ADMITTED_OPS
    dyn_ops = _DYNAMIC_CONTROL_OPS
    for op in circuit.operations:
        name = op.name
        if name not in admitted or op.condition is not None or op.blocks or op.kraus is not None:
            if name in dyn_ops or op.condition is not None or op.blocks:
                raise ValidationError(
                    f"Dynamic control flow operation {name!r} is not supported by "
                    f"QuantumJITCompiler."
                )
            if op.kraus is not None:
                raise ValidationError(
                    f"Non-unitary Kraus operation {name!r} is not supported by QuantumJITCompiler."
                )
            raise ValidationError(f"Operation {name!r} is not supported by QuantumJITCompiler.")


def _parse_program(program: Any) -> Circuit:
    if isinstance(program, Circuit):
        return program
    if isinstance(program, str):
        text = program.strip()
        if not text:
            raise conversion_error("EMPTY_SOURCE", "OpenQASM 3.0 source string is empty.")
        # Reject obvious dynamic control flow before or during conversion
        # Strip // line comments, /* */ block comments, and string literals first
        stripped = re.sub(
            r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/',
            " ",
            text,
        )
        if re.search(r"\b(if|else|while|for|switch|break|continue)\b", stripped):
            raise conversion_error(
                "UNSUPPORTED_CONTROL_FLOW",
                "OpenQASM 3.0 dynamic control flow is not supported by QuantumJITCompiler.",
            )
        from .conversion import convert

        try:
            result = convert(text, target="ir")
        except OpenQMLError:
            raise
        except Exception as exc:
            raise conversion_error(
                "QASM_PARSE_ERROR", f"Failed to parse OpenQASM 3.0 source: {exc}"
            ) from exc
        if not isinstance(result.value, Circuit):
            raise conversion_error(
                "QASM_PARSE_ERROR", "OpenQASM 3.0 conversion did not produce a Circuit."
            )
        return result.value
    raise ValidationError(
        f"program must be an openqml.ir.Circuit or OpenQASM 3.0 string; got "
        f"{type(program).__name__}."
    )


def _c99_expr(expr: Expression, param_map: dict[str, str]) -> str:
    op_map = {
        "add": lambda a, b: f"({a} + {b})",
        "sub": lambda a, b: f"({a} - {b})",
        "mul": lambda a, b: f"({a} * {b})",
        "div": lambda a, b: f"({a} / {b})",
        "pow": lambda a, b: f"pow({a}, {b})",
        "neg": lambda a: f"(-{a})",
        "sin": lambda a: f"sin({a})",
        "cos": lambda a: f"cos({a})",
        "tan": lambda a: f"tan({a})",
        "exp": lambda a: f"exp({a})",
        "log": lambda a: f"log({a})",
        "sqrt": lambda a: f"sqrt({a})",
    }
    rendered: dict[int, str] = {}
    stack: list[tuple[Expression, bool]] = [(expr, False)]
    while stack:
        node, ready = stack.pop()
        nid = id(node)
        if nid in rendered:
            continue
        if not node.parameters:
            rendered[nid] = f"{float(node.evaluate({})):.17g}"
            continue
        if node.op is None:
            parts: list[str] = []
            for name, coeff in node.terms:
                c_name = param_map[name]
                if coeff == 1.0:
                    parts.append(c_name)
                elif coeff == -1.0:
                    parts.append(f"(-{c_name})")
                else:
                    parts.append(f"({float(coeff):.17g} * {c_name})")
            if node.constant:
                parts.append(f"({float(node.constant):.17g})")
            rendered[nid] = "(" + " + ".join(parts) + ")" if len(parts) > 1 else parts[0]
            continue
        if ready:
            if node.op not in op_map:
                raise ValidationError(
                    f"Expression operator {node.op!r} is not supported in C99 codegen."
                )
            args = [rendered[id(a)] for a in node.args]
            rendered[nid] = op_map[node.op](*args)
        else:
            stack.append((node, True))
            for a in reversed(node.args):
                if id(a) not in rendered:
                    stack.append((a, False))
    return rendered[id(expr)]


def _emit_c99_apply_matrix(
    lines: list[str],
    block_idx: int,
    piece_idx: int,
    qubits: tuple[int, ...],
    num_qubits: int,
    mat_re_exprs: list[list[str]],
    mat_im_exprs: list[list[str]],
) -> None:
    k = len(qubits)
    dim = 1 << k
    total_dim = 1 << num_qubits
    # Bit position in MSB-first OpenQML convention: qubit q corresponds to bit (num_qubits - 1 - q)
    bit_masks = [1 << (num_qubits - 1 - q) for q in qubits]
    lines.append(f"    /* Block {block_idx}, Piece {piece_idx} on qubits {qubits} */")
    lines.append("    {")
    lines.append(f"        const double U_re[{dim}][{dim}] = {{")
    for row in mat_re_exprs:
        lines.append("            {" + ", ".join(row) + "},")
    lines.append("        };")
    lines.append(f"        const double U_im[{dim}][{dim}] = {{")
    for row in mat_im_exprs:
        lines.append("            {" + ", ".join(row) + "},")
    lines.append("        };")
    lines.append(
        f"        const size_t masks[{k}] = {{" + ", ".join(f"{m}ULL" for m in bit_masks) + "};"
    )
    all_mask = sum(bit_masks)
    lines.append(f"        for (size_t base = 0; base < {total_dim}ULL; ++base) {{")
    lines.append(f"            if ((base & {all_mask}ULL) != 0ULL) continue;")
    lines.append(f"            double in_re[{dim}], in_im[{dim}];")
    lines.append(f"            size_t idx[{dim}];")
    lines.append(f"            for (size_t r = 0; r < {dim}; ++r) {{")
    lines.append("                size_t pos = base;")
    lines.append(f"                for (size_t b = 0; b < {k}; ++b) {{")
    lines.append(f"                    if ((r >> ({k - 1} - b)) & 1ULL) pos |= masks[b];")
    lines.append("                }")
    lines.append("                idx[r] = pos;")
    lines.append("                in_re[r] = state_re[pos];")
    lines.append("                in_im[r] = state_im[pos];")
    lines.append("            }")
    lines.append(f"            for (size_t r = 0; r < {dim}; ++r) {{")
    lines.append("                double acc_re = 0.0, acc_im = 0.0;")
    lines.append(f"                for (size_t c = 0; c < {dim}; ++c) {{")
    lines.append("                    acc_re += U_re[r][c] * in_re[c] - U_im[r][c] * in_im[c];")
    lines.append("                    acc_im += U_re[r][c] * in_im[c] + U_im[r][c] * in_re[c];")
    lines.append("                }")
    lines.append("                state_re[idx[r]] = acc_re;")
    lines.append("                state_im[idx[r]] = acc_im;")
    lines.append("            }")
    lines.append("        }")
    lines.append("    }")


def _c99_param_gate_matrices(
    op: Operation, param_map: dict[str, str]
) -> tuple[list[list[str]], list[list[str]]]:
    name = op.name
    args = [_c99_expr(p, param_map) for p in op.params]
    if name == "rx":
        t = args[0]
        c, s = f"cos(0.5 * {t})", f"sin(0.5 * {t})"
        return [[c, "0.0"], ["0.0", c]], [["0.0", f"(-{s})"], [f"(-{s})", "0.0"]]
    if name == "ry":
        t = args[0]
        c, s = f"cos(0.5 * {t})", f"sin(0.5 * {t})"
        return [[c, f"(-{s})"], [s, c]], [["0.0", "0.0"], ["0.0", "0.0"]]
    if name == "rz":
        t = args[0]
        c, s = f"cos(0.5 * {t})", f"sin(0.5 * {t})"
        return [[c, "0.0"], ["0.0", c]], [[f"(-{s})", "0.0"], ["0.0", s]]
    if name == "p":
        t = args[0]
        return [["1.0", "0.0"], ["0.0", f"cos({t})"]], [["0.0", "0.0"], ["0.0", f"sin({t})"]]
    if name == "u":
        th, ph, la = args
        ct, st = f"cos(0.5 * {th})", f"sin(0.5 * {th})"
        return (
            [[ct, f"(-cos({la}) * {st})"], [f"(cos({ph}) * {st})", f"(cos({ph} + {la}) * {ct})"]],
            [
                ["0.0", f"(-sin({la}) * {st})"],
                [f"(sin({ph}) * {st})", f"(sin({ph} + {la}) * {ct})"],
            ],
        )
    if name == "cp":
        t = args[0]
        re = [
            ["1.0", "0.0", "0.0", "0.0"],
            ["0.0", "1.0", "0.0", "0.0"],
            ["0.0", "0.0", "1.0", "0.0"],
            ["0.0", "0.0", "0.0", f"cos({t})"],
        ]
        im = [
            ["0.0", "0.0", "0.0", "0.0"],
            ["0.0", "0.0", "0.0", "0.0"],
            ["0.0", "0.0", "0.0", "0.0"],
            ["0.0", "0.0", "0.0", f"sin({t})"],
        ]
        return re, im
    if name == "rzz":
        t = args[0]
        c, s = f"cos(0.5 * {t})", f"sin(0.5 * {t})"
        re = [
            [c, "0.0", "0.0", "0.0"],
            ["0.0", c, "0.0", "0.0"],
            ["0.0", "0.0", c, "0.0"],
            ["0.0", "0.0", "0.0", c],
        ]
        im = [
            [f"(-{s})", "0.0", "0.0", "0.0"],
            ["0.0", s, "0.0", "0.0"],
            ["0.0", "0.0", s, "0.0"],
            ["0.0", "0.0", "0.0", f"(-{s})"],
        ]
        return re, im
    if name == "rxx":
        t = args[0]
        c, s = f"cos(0.5 * {t})", f"sin(0.5 * {t})"
        re = [
            [c, "0.0", "0.0", "0.0"],
            ["0.0", c, "0.0", "0.0"],
            ["0.0", "0.0", c, "0.0"],
            ["0.0", "0.0", "0.0", c],
        ]
        im = [
            ["0.0", "0.0", "0.0", f"(-{s})"],
            ["0.0", "0.0", f"(-{s})", "0.0"],
            ["0.0", f"(-{s})", "0.0", "0.0"],
            [f"(-{s})", "0.0", "0.0", "0.0"],
        ]
        return re, im
    if name == "ryy":
        t = args[0]
        c, s = f"cos(0.5 * {t})", f"sin(0.5 * {t})"
        re = [
            [c, "0.0", "0.0", "0.0"],
            ["0.0", c, "0.0", "0.0"],
            ["0.0", "0.0", c, "0.0"],
            ["0.0", "0.0", "0.0", c],
        ]
        im = [
            ["0.0", "0.0", "0.0", s],
            ["0.0", "0.0", f"(-{s})", "0.0"],
            ["0.0", f"(-{s})", "0.0", "0.0"],
            [s, "0.0", "0.0", "0.0"],
        ]
        return re, im
    if name in {"crx", "cry", "crz"}:
        sub_op = Operation(name[1:], op.qubits[1:], op.params)
        sub_re, sub_im = _c99_param_gate_matrices(sub_op, param_map)
        re = [
            ["1.0", "0.0", "0.0", "0.0"],
            ["0.0", "1.0", "0.0", "0.0"],
            ["0.0", "0.0", sub_re[0][0], sub_re[0][1]],
            ["0.0", "0.0", sub_re[1][0], sub_re[1][1]],
        ]
        im = [
            ["0.0", "0.0", "0.0", "0.0"],
            ["0.0", "0.0", "0.0", "0.0"],
            ["0.0", "0.0", sub_im[0][0], sub_im[0][1]],
            ["0.0", "0.0", sub_im[1][0], sub_im[1][1]],
        ]
        return re, im
    raise ValidationError(f"Parameterized gate {name!r} is not supported in C99 codegen.")


def _emit_c99_code(circuit: Circuit, blocks: tuple[FusedGateBlock, ...]) -> str:
    max_elements = np.iinfo(np.uintp).max // np.dtype(np.float64).itemsize
    if not max_elements >> circuit.num_qubits:
        raise ResourceError("Dense C99 state buffers exceed the target address space.")
    params = circuit.parameters
    param_map: dict[str, str] = {}
    used_c_names: set[str] = set()
    for p in params:
        base = f"param_{re.sub(r'[^A-Za-z0-9_]', '_', p)}"
        cand = base
        suffix = 1
        while cand in used_c_names:
            cand = f"{base}_{suffix}"
            suffix += 1
        used_c_names.add(cand)
        param_map[p] = cand
    sig_params = ["double * restrict state_re", "double * restrict state_im"]
    for p in params:
        sig_params.append(f"const double {param_map[p]}")
    lines = [
        "/* Generated by OpenQML QuantumJITCompiler (C99 + OpenMP target) */",
        "#include <math.h>",
        "#include <stddef.h>",
        "#ifdef _OPENMP",
        "#include <omp.h>",
        "#endif",
        "",
        f"void openqml_jit_kernel({', '.join(sig_params)}) {{",
        "    (void)state_re;",
        "    (void)state_im;",
        *[f"    (void){param_map[p]};" for p in params],
    ]
    for b_idx, block in enumerate(blocks):
        if block.pieces and all(isinstance(p, FixedMatrix) for p in block.pieces):
            combined: np.ndarray | None = None
            for piece in block.pieces:
                mat = piece.as_numpy()
                combined = mat if combined is None else mat @ combined
            re_exprs = [[f"{float(v.real):.17g}" for v in row] for row in combined]
            im_exprs = [[f"{float(v.imag):.17g}" for v in row] for row in combined]
            _emit_c99_apply_matrix(
                lines, b_idx, 0, block.qubits, circuit.num_qubits, re_exprs, im_exprs
            )
        else:
            for p_idx, piece in enumerate(block.pieces):
                if isinstance(piece, FixedMatrix):
                    mat = piece.as_numpy()
                    re_exprs = [[f"{float(v.real):.17g}" for v in row] for row in mat]
                    im_exprs = [[f"{float(v.imag):.17g}" for v in row] for row in mat]
                    _emit_c99_apply_matrix(
                        lines, b_idx, p_idx, block.qubits, circuit.num_qubits, re_exprs, im_exprs
                    )
                elif not any(p.parameters for p in piece.params):
                    eval_params = [float(p.evaluate({})) for p in piece.params]
                    mat = np.asarray(
                        _gate_matrix(piece.name, eval_params, _NUMPY_OPS, piece.matrix),
                        dtype=np.complex128,
                    )
                    re_exprs = [[f"{float(v.real):.17g}" for v in row] for row in mat]
                    im_exprs = [[f"{float(v.imag):.17g}" for v in row] for row in mat]
                    _emit_c99_apply_matrix(
                        lines, b_idx, p_idx, piece.qubits, circuit.num_qubits, re_exprs, im_exprs
                    )
                else:
                    re_exprs, im_exprs = _c99_param_gate_matrices(piece, param_map)
                    _emit_c99_apply_matrix(
                        lines, b_idx, p_idx, piece.qubits, circuit.num_qubits, re_exprs, im_exprs
                    )
    total_dim = 1 << circuit.num_qubits
    if circuit.global_phase.parameters or circuit.global_phase.constant:
        gp = _c99_expr(circuit.global_phase, param_map)
        lines.append("    /* Global phase */")
        lines.append(f"    const double gp_re = cos({gp}), gp_im = sin({gp});")
        lines.append(f"    for (size_t i = 0; i < {total_dim}ULL; ++i) {{")
        lines.append("        const double r = state_re[i], im = state_im[i];")
        lines.append("        state_re[i] = gp_re * r - gp_im * im;")
        lines.append("        state_im[i] = gp_re * im + gp_im * r;")
        lines.append("    }")
    lines.append("}")
    lines.append("")

    batch_sig = [
        "size_t batch_size",
        "double * restrict batch_state_re",
        "double * restrict batch_state_im",
    ]
    for p in params:
        batch_sig.append(f"const double * restrict {param_map[p]}")
    call_args = [
        f"batch_state_re + b * {total_dim}ULL",
        f"batch_state_im + b * {total_dim}ULL",
    ]
    for p in params:
        call_args.append(f"{param_map[p]}[b]")
    lines.extend(
        [
            f"void openqml_jit_kernel_batch({', '.join(batch_sig)}) {{",
            "#ifdef _OPENMP",
            "#pragma omp parallel for schedule(static)",
            "#endif",
            "    for (size_t b = 0; b < batch_size; ++b) {",
            f"        openqml_jit_kernel({', '.join(call_args)});",
            "    }",
            "}",
        ]
    )
    return "\n".join(lines) + "\n"


def _emit_fused_ir_code(circuit: Circuit, blocks: tuple[FusedGateBlock, ...]) -> str:
    lines = [
        f"// OpenQML FusedIR (num_qubits={circuit.num_qubits}, blocks={len(blocks)})",
    ]
    for i, block in enumerate(blocks):
        piece_desc = [
            f"FixedMatrix({p._shape[0]}x{p._shape[1]})"
            if isinstance(p, FixedMatrix)
            else f"{p.name}{p.qubits}"
            for p in block.pieces
        ]
        lines.append(
            f"block[{i}] qubits={block.qubits} diagonal={block.is_diagonal} pieces=["
            f"{', '.join(piece_desc)}]"
        )
    return "\n".join(lines) + "\n"


_Z_AXIS_GATES = frozenset({"rz", "z", "s", "sdg", "t", "tdg"})
_Z_FIXED_ANGLES = {
    "z": math.pi,
    "s": math.pi / 2.0,
    "sdg": -math.pi / 2.0,
    "t": math.pi / 4.0,
    "tdg": -math.pi / 4.0,
}
# Fixed Z-axis gate G satisfies G = exp(i * phase) * RZ(angle)
_Z_FIXED_GLOBAL_PHASES = {
    "z": math.pi / 2.0,
    "s": math.pi / 4.0,
    "sdg": -math.pi / 4.0,
    "t": math.pi / 8.0,
    "tdg": -math.pi / 8.0,
}
_SELF_INVERSE_OPT = frozenset({"x", "y", "z", "h", "cx", "cy", "cz", "swap", "ccx", "ch", "cswap"})
_SYMMETRIC_SELF_INVERSE = frozenset({"cz", "swap"})
_ADJOINT_PAIRS = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
_MERGEABLE_ROTATIONS = frozenset(
    {"rx", "ry", "rz", "p", "rxx", "ryy", "rzz", "cp", "crx", "cry", "crz"}
)
_SYMMETRIC_ROTATIONS = frozenset({"rxx", "ryy", "rzz", "cp"})
_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi


_RZ_LIKE_ID_GATES = frozenset({"rx", "ry", "rz", "rxx", "ryy", "rzz"})
_P_LIKE_ID_GATES = frozenset({"p", "cp"})
_CR_ID_GATES = frozenset({"crx", "cry", "crz"})
_Z_COMMUTE_ALL = frozenset({"cz", "cp", "rzz"})
_Z_COMMUTE_CTRL0 = frozenset({"cy", "crx", "cry", "crz", "ch", "cswap"})
_DIAG_1Q_FIXED = {
    "z": (1.0 + 0j, -1.0 + 0j),
    "s": (1.0 + 0j, 1j),
    "sdg": (1.0 + 0j, -1j),
    "t": (1.0 + 0j, _EXP_PI_4),
    "tdg": (1.0 + 0j, _EXP_M_PI_4),
}


def _angle_identity_phase(name: str, val: float, atol: float = 1e-12) -> float | None:
    if name in _RZ_LIKE_ID_GATES:
        rem4 = math.remainder(val, _FOUR_PI)
        if abs(rem4) <= atol:
            return 0.0
        if abs(abs(rem4) - _TWO_PI) <= atol:
            return math.pi
        return None
    if name in _P_LIKE_ID_GATES:
        if abs(math.remainder(val, _TWO_PI)) <= atol:
            return 0.0
        return None
    if name in _CR_ID_GATES:
        if abs(math.remainder(val, _FOUR_PI)) <= atol:
            return 0.0
        return None
    return None


def _identity_rotation_phase(op: Operation, *, atol: float = 1e-12) -> float | None:
    """If op is a constant identity rotation up to global phase, return that phase; else None."""
    params = op.params
    if not params:
        return 0.0 if op.name == "id" else None
    name = op.name
    if len(params) == 1:
        val = _const_angle(params[0])
        if val is None:
            return None
        return _angle_identity_phase(name, val, atol)
    if name == "u":
        th = _const_angle(params[0])
        if th is None:
            return None
        ph = _const_angle(params[1])
        if ph is None:
            return None
        la = _const_angle(params[2])
        if la is None:
            return None
        rem_th = math.remainder(th, _FOUR_PI)
        if abs(math.remainder(ph + la, _TWO_PI)) <= atol:
            if abs(rem_th) <= atol:
                return 0.0
            if abs(abs(rem_th) - _TWO_PI) <= atol:
                return math.pi
        return None
    return None


def _commutes_with_z_on_qubit(op: Operation, qubit: int) -> bool:
    if op.name == "barrier":
        return bool(op.qubits) and qubit not in op.qubits
    if qubit not in op.qubits:
        return True
    name = op.name
    if name in _Z_COMMUTE_ALL:
        return True
    if name in {"cx", "cy", "crx", "cry", "crz", "ch", "cswap"} and op.qubits[0] == qubit:
        return True
    if name == "ccx" and qubit in op.qubits[:2]:
        return True
    return False


def _commutes_with_x_on_qubit(op: Operation, qubit: int) -> bool:
    if op.name == "barrier":
        return bool(op.qubits) and qubit not in op.qubits
    if qubit not in op.qubits:
        return True
    name = op.name
    if name == "rxx":
        return True
    if name == "cx" and op.qubits[1] == qubit:
        return True
    if name == "ccx" and op.qubits[2] == qubit:
        return True
    return False


def _merge_same_axis_op(
    name: str, qubits: tuple[int, ...], expr1: Expression, expr2: Expression
) -> tuple[Operation | None, float]:
    """Merge two same-axis rotation expressions; returns (merged_op_or_None, phase_delta)."""
    v1 = _const_angle(expr1)
    v2 = _const_angle(expr2)
    if v1 is not None and v2 is not None:
        total = v1 + v2
        m_phase = _angle_identity_phase(name, total)
        if m_phase is not None:
            return None, m_phase
        return Operation(name, qubits, (expression(total),)), 0.0
    ang = expr1 + expr2
    v = _const_angle(ang)
    if v is not None:
        m_phase = _angle_identity_phase(name, v)
        if m_phase is not None:
            return None, m_phase
    return Operation(name, qubits, (ang,)), 0.0


def _merge_z_axis_ops(q: int, prev: Operation, op: Operation) -> tuple[Operation | None, float]:
    """Merge two Z-axis 1Q ops (rz, z, s, sdg, t, tdg) into rz or identity."""
    p_name = prev.name
    o_name = op.name
    phase = _Z_FIXED_GLOBAL_PHASES.get(p_name, 0.0) + _Z_FIXED_GLOBAL_PHASES.get(o_name, 0.0)
    v1 = _Z_FIXED_ANGLES.get(p_name)
    v2 = _Z_FIXED_ANGLES.get(o_name)
    if v1 is None:
        v1 = _const_angle(prev.params[0])
    if v2 is None:
        v2 = _const_angle(op.params[0])
    if v1 is not None and v2 is not None:
        total = v1 + v2
        m_phase = _angle_identity_phase("rz", total)
        if m_phase is not None:
            return None, phase + m_phase
        return Operation("rz", (q,), (expression(total),)), phase
    e1 = expression(_Z_FIXED_ANGLES[p_name]) if p_name in _Z_FIXED_ANGLES else prev.params[0]
    e2 = expression(_Z_FIXED_ANGLES[o_name]) if o_name in _Z_FIXED_ANGLES else op.params[0]
    ang = e1 + e2
    v = _const_angle(ang)
    if v is not None:
        m_phase = _angle_identity_phase("rz", v)
        if m_phase is not None:
            return None, phase + m_phase
    return Operation("rz", (q,), (ang,)), phase


def _cancel_wire_adjacent_ops(
    ops: list[Operation], num_qubits: int
) -> tuple[list[Operation], float]:
    """Single-pass O(G) wire-adjacent inverse cancellation and same-axis rotation fusion.

    Handles H-H, X-X, Y-Y, Z-Z, CNOT-CNOT, CZ-CZ, SWAP-SWAP (including symmetric qubit order),
    adjoint pairs (S/Sdg, T/Tdg, SX/SXdg), cascading cancellations across disjoint qubits,
    and same-axis 1Q/2Q rotation merging with exact 2k*pi global-phase elimination.
    """
    out: list[Operation | None] = []
    stacks = [[] for _ in range(num_qubits)] if num_qubits <= 4096 else defaultdict(list)
    phase_delta = 0.0
    has_removed = False
    self_inv = _SELF_INVERSE_OPT
    sym_self_inv = _SYMMETRIC_SELF_INVERSE
    adj_pairs = _ADJOINT_PAIRS
    mergeable = _MERGEABLE_ROTATIONS
    sym_rot = _SYMMETRIC_ROTATIONS
    z_gates = _Z_AXIS_GATES

    for op in ops:
        name = op.name
        if name == "barrier":
            idx = len(out)
            out.append(op)
            for q in op.qubits:
                stacks[q].append(idx)
            continue

        if op.params or name == "id":
            id_phase = _identity_rotation_phase(op)
            if id_phase is not None:
                phase_delta += id_phase
                continue

        qs = op.qubits
        k = len(qs)
        prev_idx = -1
        if k == 1:
            st = stacks[qs[0]]
            if st:
                prev_idx = st[-1]
        elif k == 2:
            st0 = stacks[qs[0]]
            if st0:
                cand = st0[-1]
                st1 = stacks[qs[1]]
                if st1 and st1[-1] == cand:
                    prev_idx = cand
        else:
            st0 = stacks[qs[0]]
            if st0:
                cand = st0[-1]
                same = True
                for q in qs[1:]:
                    stq = stacks[q]
                    if not stq or stq[-1] != cand:
                        same = False
                        break
                if same:
                    prev_idx = cand

        if prev_idx != -1:
            prev = out[prev_idx]
            if prev is not None and len(prev.qubits) == k:
                prev_name = prev.name
                same_order = prev.qubits == qs
                rev_order = (k == 2) and (prev.qubits[0] == qs[1] and prev.qubits[1] == qs[0])

                # 1. Self-inverse cancellation (H-H, X-X, CX-CX, CZ-CZ, SWAP-SWAP, ...)
                if (
                    prev_name == name
                    and name in self_inv
                    and (same_order or (rev_order and name in sym_self_inv))
                ):
                    out[prev_idx] = None
                    has_removed = True
                    for q in qs:
                        stacks[q].pop()
                    continue

                # 2. Adjoint pair cancellation (S-Sdg, T-Tdg, SX-SXdg)
                if same_order and adj_pairs.get(prev_name) == name:
                    out[prev_idx] = None
                    has_removed = True
                    for q in qs:
                        stacks[q].pop()
                    continue

                # 3. Same-axis rotation merging (1Q and 2Q)
                if (
                    prev_name == name
                    and name in mergeable
                    and (same_order or (rev_order and name in sym_rot))
                ):
                    merged_op, m_phase = _merge_same_axis_op(
                        name, prev.qubits, prev.params[0], op.params[0]
                    )
                    phase_delta += m_phase
                    if merged_op is None:
                        out[prev_idx] = None
                        has_removed = True
                        for q in qs:
                            stacks[q].pop()
                    else:
                        out[prev_idx] = merged_op
                    continue

                # 4. Z-axis fixed gate + RZ merging
                if k == 1 and same_order and prev_name in z_gates and name in z_gates:
                    merged_op, z_phase = _merge_z_axis_ops(qs[0], prev, op)
                    phase_delta += z_phase
                    if merged_op is None:
                        out[prev_idx] = None
                        has_removed = True
                        stacks[qs[0]].pop()
                    else:
                        out[prev_idx] = merged_op
                    continue

        idx = len(out)
        out.append(op)
        if k == 1:
            stacks[qs[0]].append(idx)
        elif k == 2:
            stacks[qs[0]].append(idx)
            stacks[qs[1]].append(idx)
        else:
            for q in qs:
                stacks[q].append(idx)

    if has_removed:
        return [op for op in out if op is not None], phase_delta
    return out, phase_delta  # type: ignore[return-value]


def _commute_and_merge_rotations(
    ops: list[Operation], num_qubits: int | None = None
) -> tuple[list[Operation], float]:
    """Single-pass O(G) frontier-tracked commutation and merging of diagonal Z/P, X, and Y gates."""
    if not ops:
        return [], 0.0
    if num_qubits is None:
        num_qubits = max((q for op in ops for q in op.qubits), default=-1) + 1
    out: list[Operation | None] = []

    def slots():
        return [-1] * num_qubits if num_qubits <= 4096 else defaultdict(lambda: -1)

    z_slot, p_slot, x_slot, y_slot = slots(), slots(), slots(), slots()
    phase_delta = 0.0
    has_removed = False
    z_gates = _Z_AXIS_GATES
    z_comm_all = _Z_COMMUTE_ALL
    z_comm_c0 = _Z_COMMUTE_CTRL0

    for op in ops:
        name = op.name
        if op.params or name == "id":
            id_phase = _identity_rotation_phase(op)
            if id_phase is not None:
                phase_delta += id_phase
                continue

        if name == "barrier":
            for q in op.qubits:
                z_slot[q] = -1
                p_slot[q] = -1
                x_slot[q] = -1
                y_slot[q] = -1
            out.append(op)
            continue

        qs = op.qubits
        if len(qs) == 1:
            q = qs[0]
            if name in z_gates:
                x_slot[q] = -1
                y_slot[q] = -1
                slot = z_slot[q]
                if slot != -1:
                    prev = out[slot]
                    if prev is not None:
                        merged_op, z_phase = _merge_z_axis_ops(q, prev, op)
                        phase_delta += z_phase
                        if merged_op is None:
                            out[slot] = None
                            z_slot[q] = -1
                            has_removed = True
                        else:
                            out[slot] = merged_op
                        continue
                z_slot[q] = len(out)
                out.append(op)
                continue

            if name == "p":
                x_slot[q] = -1
                y_slot[q] = -1
                slot = p_slot[q]
                if slot != -1:
                    prev = out[slot]
                    if prev is not None:
                        merged_op, p_phase = _merge_same_axis_op(
                            "p", (q,), prev.params[0], op.params[0]
                        )
                        phase_delta += p_phase
                        if merged_op is None:
                            out[slot] = None
                            p_slot[q] = -1
                            has_removed = True
                        else:
                            out[slot] = merged_op
                        continue
                z_s = z_slot[q]
                if z_s != -1:
                    pval = _const_angle(op.params[0])
                    if pval is not None:
                        prev = out[z_s]
                        if prev is not None:
                            phase_delta += 0.5 * pval
                            rz_equiv = Operation("rz", (q,), (expression(pval),))
                            merged_op, z_phase = _merge_z_axis_ops(q, prev, rz_equiv)
                            phase_delta += z_phase
                            if merged_op is None:
                                out[z_s] = None
                                z_slot[q] = -1
                                has_removed = True
                            else:
                                out[z_s] = merged_op
                            continue
                p_slot[q] = len(out)
                out.append(op)
                continue

            if name == "rx":
                z_slot[q] = -1
                p_slot[q] = -1
                y_slot[q] = -1
                slot = x_slot[q]
                if slot != -1:
                    prev = out[slot]
                    if prev is not None:
                        merged_op, x_phase = _merge_same_axis_op(
                            "rx", (q,), prev.params[0], op.params[0]
                        )
                        phase_delta += x_phase
                        if merged_op is None:
                            out[slot] = None
                            x_slot[q] = -1
                            has_removed = True
                        else:
                            out[slot] = merged_op
                        continue
                x_slot[q] = len(out)
                out.append(op)
                continue

            if name == "ry":
                z_slot[q] = -1
                p_slot[q] = -1
                x_slot[q] = -1
                slot = y_slot[q]
                if slot != -1:
                    prev = out[slot]
                    if prev is not None:
                        merged_op, y_phase = _merge_same_axis_op(
                            "ry", (q,), prev.params[0], op.params[0]
                        )
                        phase_delta += y_phase
                        if merged_op is None:
                            out[slot] = None
                            y_slot[q] = -1
                            has_removed = True
                        else:
                            out[slot] = merged_op
                        continue
                y_slot[q] = len(out)
                out.append(op)
                continue

            if name == "x":
                z_slot[q] = -1
                p_slot[q] = -1
                y_slot[q] = -1
                out.append(op)
                continue

            if name == "y":
                z_slot[q] = -1
                p_slot[q] = -1
                x_slot[q] = -1
                out.append(op)
                continue

            z_slot[q] = -1
            p_slot[q] = -1
            x_slot[q] = -1
            y_slot[q] = -1
            out.append(op)
            continue

        # Multi-qubit gate: invalidate non-commuting per-wire frontiers in O(k)
        out.append(op)
        if name == "cx":
            q0, q1 = qs
            x_slot[q0] = -1
            y_slot[q0] = -1
            z_slot[q1] = -1
            p_slot[q1] = -1
            y_slot[q1] = -1
        elif name in z_comm_all:
            for q in qs:
                x_slot[q] = -1
                y_slot[q] = -1
        elif name == "rxx":
            for q in qs:
                z_slot[q] = -1
                p_slot[q] = -1
                y_slot[q] = -1
        elif name == "ryy":
            for q in qs:
                z_slot[q] = -1
                p_slot[q] = -1
                x_slot[q] = -1
        elif name in z_comm_c0:
            q0 = qs[0]
            x_slot[q0] = -1
            y_slot[q0] = -1
            for q in qs[1:]:
                z_slot[q] = -1
                p_slot[q] = -1
                x_slot[q] = -1
                y_slot[q] = -1
        elif name == "ccx":
            q0, q1, q2 = qs
            x_slot[q0] = -1
            y_slot[q0] = -1
            x_slot[q1] = -1
            y_slot[q1] = -1
            z_slot[q2] = -1
            p_slot[q2] = -1
            y_slot[q2] = -1
        else:
            for q in qs:
                z_slot[q] = -1
                p_slot[q] = -1
                x_slot[q] = -1
                y_slot[q] = -1

    if has_removed:
        return [op for op in out if op is not None], phase_delta
    return out, phase_delta  # type: ignore[return-value]


def _gate_2x2_scalars(op: Operation) -> tuple[complex, complex, complex, complex]:
    """Return (g00, g01, g10, g11) for a constant 1Q operation without NumPy overhead."""
    name = op.name
    fixed = _FIXED_1Q_SCALARS.get(name)
    if fixed is not None:
        return fixed
    if name == "rz":
        h = 0.5 * float(_const_angle(op.params[0]))  # type: ignore[arg-type]
        c, s = math.cos(h), math.sin(h)
        return complex(c, -s), 0j, 0j, complex(c, s)
    if name == "ry":
        h = 0.5 * float(_const_angle(op.params[0]))  # type: ignore[arg-type]
        c, s = math.cos(h), math.sin(h)
        return complex(c, 0.0), complex(-s, 0.0), complex(s, 0.0), complex(c, 0.0)
    if name == "rx":
        h = 0.5 * float(_const_angle(op.params[0]))  # type: ignore[arg-type]
        c, s = math.cos(h), math.sin(h)
        ms = complex(0.0, -s)
        return complex(c, 0.0), ms, ms, complex(c, 0.0)
    if name == "p":
        a = float(_const_angle(op.params[0]))  # type: ignore[arg-type]
        return 1.0 + 0j, 0j, 0j, complex(math.cos(a), math.sin(a))
    if name == "u":
        th = float(_const_angle(op.params[0]))  # type: ignore[arg-type]
        ph = float(_const_angle(op.params[1]))  # type: ignore[arg-type]
        la = float(_const_angle(op.params[2]))  # type: ignore[arg-type]
        c, s = math.cos(0.5 * th), math.sin(0.5 * th)
        ep = complex(math.cos(ph), math.sin(ph))
        el = complex(math.cos(la), math.sin(la))
        return complex(c, 0.0), -el * s, ep * s, (ep * el) * c
    params = [float(p.evaluate({})) for p in op.params]
    mat = np.asarray(_gate_matrix(name, params, _NUMPY_OPS, op.matrix), dtype=np.complex128)
    return complex(mat[0, 0]), complex(mat[0, 1]), complex(mat[1, 0]), complex(mat[1, 1])


def _zyz_decompose_scalars(
    u00: complex, u01: complex, u10: complex, u11: complex, *, atol: float = 1e-12
) -> tuple[float, float, float, float]:
    """Fast scalar ZYZ decomposition of a 2x2 unitary: u = exp(i alpha) RZ(beta) RY(gamma)
    RZ(delta).
    """
    det = u00 * u11 - u01 * u10
    alpha = 0.5 * math.atan2(det.imag, det.real)
    inv_phase = complex(math.cos(alpha), -math.sin(alpha))
    v00 = u00 * inv_phase
    v10 = u10 * inv_phase
    v11 = u11 * inv_phase
    abs_a = abs(v00)
    abs_b = abs(v10)
    if abs_b <= atol:
        gamma = 0.0
        delta = 0.0
        beta = 2.0 * math.atan2(v11.imag, v11.real)
    elif abs_a <= atol:
        gamma = math.pi
        delta = 0.0
        beta = 2.0 * math.atan2(v10.imag, v10.real)
    else:
        gamma = 2.0 * math.atan2(abs_b, abs_a)
        phi_sum = math.atan2(v11.imag, v11.real)
        phi_diff = math.atan2(v10.imag, v10.real)
        beta = phi_sum + phi_diff
        delta = phi_sum - phi_diff

    # SU(2) sign cover check against first column of U
    cg, sg = math.cos(0.5 * gamma), math.sin(0.5 * gamma)
    hb, hd = 0.5 * beta, 0.5 * delta
    p00 = alpha - hb - hd
    p10 = alpha + hb - hd
    r00 = complex(math.cos(p00) * cg, math.sin(p00) * cg)
    r10 = complex(math.cos(p10) * sg, math.sin(p10) * sg)
    if abs(u00 - r00) + abs(u10 - r10) > 1.0:
        alpha = math.remainder(alpha + math.pi, _TWO_PI)
    return alpha, beta, gamma, delta


def _fuse_1q_euler_chains(ops: list[Operation], num_qubits: int) -> tuple[list[Operation], float]:
    """Compress consecutive constant 1Q gate chains via fast scalar RY-RZ (ZYZ) Euler synthesis."""
    pending: dict[int, list[Operation]] = defaultdict(list)
    out: list[Operation] = []
    phase_delta = 0.0

    def _flush(q: int) -> None:
        nonlocal phase_delta
        chain = pending.pop(q, None)
        if not chain:
            return
        n_chain = len(chain)
        if n_chain == 1:
            op0 = chain[0]
            if op0.params or op0.name == "id":
                id_phase = _identity_rotation_phase(op0)
                if id_phase is not None:
                    phase_delta += id_phase
                    return
            out.append(op0)
            return
        if n_chain == 2:
            n0, n1 = chain[0].name, chain[1].name
            if (n0 == "ry" and n1 == "rz") or (n0 == "rz" and n1 == "ry"):
                a0 = _const_angle(chain[0].params[0])
                a1 = _const_angle(chain[1].params[0])
                if (
                    a0 is not None
                    and a1 is not None
                    and abs(math.remainder(a0, _TWO_PI)) > 1e-12
                    and abs(math.remainder(a1, _TWO_PI)) > 1e-12
                ):
                    out.extend(chain)
                    return

        u00, u01, u10, u11 = _gate_2x2_scalars(chain[0])
        for sop in chain[1:]:
            g00, g01, g10, g11 = _gate_2x2_scalars(sop)
            u00, u01, u10, u11 = (
                g00 * u00 + g01 * u10,
                g00 * u01 + g01 * u11,
                g10 * u00 + g11 * u10,
                g10 * u01 + g11 * u11,
            )
        if abs(u01) <= 1e-12 and abs(u10) <= 1e-12 and abs(u00 - u11) <= 1e-12:
            phase_delta += math.atan2(u00.imag, u00.real)
            return
        alpha, beta, gamma, delta = _zyz_decompose_scalars(u00, u01, u10, u11, atol=1e-12)
        euler_spec: list[tuple[str, float]] = []
        extra_phase = alpha
        for ang, gname in ((delta, "rz"), (gamma, "ry"), (beta, "rz")):
            rem = math.remainder(ang, _FOUR_PI)
            if abs(rem) <= 1e-12:
                continue
            if abs(abs(rem) - _TWO_PI) <= 1e-12:
                extra_phase += math.pi
                continue
            euler_spec.append((gname, rem))
        if len(euler_spec) < n_chain:
            for gname, rem in euler_spec:
                out.append(Operation(gname, (q,), (expression(rem),)))
            phase_delta += extra_phase
        else:
            out.extend(chain)

    for op in ops:
        if op.name == "barrier":
            for q in sorted(pending):
                _flush(q)
            out.append(op)
            continue
        qs = op.qubits
        if len(qs) == 1 and (not op.params or all(p._parameter_free for p in op.params)):
            pending[qs[0]].append(op)
        else:
            for q in qs:
                _flush(q)
            out.append(op)

    for q in sorted(pending):
        _flush(q)
    return out, phase_delta


def _optimize_level1_circuit(circuit: Circuit) -> Circuit:
    """Level-1 optimization: single-pass O(G) wire-adjacent peephole simplification."""
    ops_in = list(circuit.operations)
    ops, phase = _cancel_wire_adjacent_ops(ops_in, circuit.num_qubits)
    if (
        len(ops) == len(ops_in)
        and abs(phase) <= 1e-15
        and all(a is b for a, b in zip(ops, ops_in, strict=False))
    ):
        return circuit
    new_gp = circuit.global_phase + phase if abs(phase) > 1e-15 else circuit.global_phase
    return replace(circuit, operations=tuple(ops), global_phase=new_gp)


def _optimize_level2_circuit(circuit: Circuit) -> Circuit:
    """Level-2 optimization: O(G) wire-adjacent peephole + O(G) commutation-aware merging."""
    num_qubits = circuit.num_qubits
    ops_in = list(circuit.operations)
    ops, p0 = _cancel_wire_adjacent_ops(ops_in, num_qubits)
    n_after_p0 = len(ops)
    ops, p1 = _commute_and_merge_rotations(ops, num_qubits)
    p2 = 0.0
    if len(ops) < n_after_p0:
        ops, p2 = _cancel_wire_adjacent_ops(ops, num_qubits)
    total_phase = p0 + p1 + p2
    if (
        len(ops) == len(ops_in)
        and abs(total_phase) <= 1e-15
        and all(a is b for a, b in zip(ops, ops_in, strict=False))
    ):
        return circuit
    new_gp = (
        circuit.global_phase + total_phase if abs(total_phase) > 1e-15 else circuit.global_phase
    )
    return replace(circuit, operations=tuple(ops), global_phase=new_gp)


def _optimize_level3_circuit(circuit: Circuit) -> Circuit:
    """Level-3 optimization: O(G) peephole + O(G) commutative merge + scalar 1Q Euler fusion."""
    num_qubits = circuit.num_qubits
    ops_in = list(circuit.operations)
    ops = ops_in
    total_phase = 0.0
    for it in range(4):
        prev_len = len(ops)
        if it == 0:
            ops, p0 = _cancel_wire_adjacent_ops(ops, num_qubits)
            total_phase += p0
        n_before_comm = len(ops)
        ops, p1 = _commute_and_merge_rotations(ops, num_qubits)
        total_phase += p1
        if len(ops) < n_before_comm:
            ops, p2 = _cancel_wire_adjacent_ops(ops, num_qubits)
            total_phase += p2
        n_before_euler = len(ops)
        ops, p3 = _fuse_1q_euler_chains(ops, num_qubits)
        total_phase += p3
        if len(ops) < n_before_euler:
            ops, p4 = _cancel_wire_adjacent_ops(ops, num_qubits)
            total_phase += p4
        if len(ops) == prev_len:
            break
    if (
        len(ops) == len(ops_in)
        and abs(total_phase) <= 1e-15
        and all(a is b for a, b in zip(ops, ops_in, strict=False))
    ):
        return circuit
    new_gp = (
        circuit.global_phase + total_phase if abs(total_phase) > 1e-15 else circuit.global_phase
    )
    return replace(circuit, operations=tuple(ops), global_phase=new_gp)


def _apply_const_op_to_block_matrix(
    combined: np.ndarray,
    op: Operation,
    local_pos: dict[int, int],
    k: int,
    block_qubits: tuple[int, ...],
) -> np.ndarray:
    """Left-multiply small (2^k, 2^k) block unitary by a constant op in-place without
    embed_numpy_nd.
    """
    name = op.name
    qs = op.qubits
    if len(qs) == 1:
        p = local_pos[qs[0]]
        i0, i1 = _BLOCK_PAIRS_1Q[(k, p)]
        if name == "rz":
            h = 0.5 * float(_const_angle(op.params[0]))  # type: ignore[arg-type]
            c, s = math.cos(h), math.sin(h)
            combined[i0] *= complex(c, -s)
            combined[i1] *= complex(c, s)
            return combined
        if name == "p":
            a = float(_const_angle(op.params[0]))  # type: ignore[arg-type]
            combined[i1] *= complex(math.cos(a), math.sin(a))
            return combined
        diag = _DIAG_1Q_FIXED.get(name)
        if diag is not None:
            combined[i1] *= diag[1]
            return combined
        if name == "x":
            tmp = combined[i0].copy()
            combined[i0] = combined[i1]
            combined[i1] = tmp
            return combined
        if name == "id":
            return combined
        g00, g01, g10, g11 = _gate_2x2_scalars(op)
        r0 = combined[i0].copy()
        r1 = combined[i1]
        combined[i0] = g00 * r0 + g01 * r1
        combined[i1] = g10 * r0 + g11 * r1
        return combined

    if len(qs) == 2:
        p0, p1 = local_pos[qs[0]], local_pos[qs[1]]
        i00, i01, i10, i11 = _BLOCK_QUADS_2Q[(k, p0, p1)]
        if name == "cx":
            tmp = combined[i10].copy()
            combined[i10] = combined[i11]
            combined[i11] = tmp
            return combined
        if name == "cz":
            combined[i11] *= -1.0
            return combined
        if name == "cp":
            a = float(_const_angle(op.params[0]))  # type: ignore[arg-type]
            combined[i11] *= complex(math.cos(a), math.sin(a))
            return combined
        if name == "rzz":
            h = 0.5 * float(_const_angle(op.params[0]))  # type: ignore[arg-type]
            c, s = math.cos(h), math.sin(h)
            em, ep = complex(c, -s), complex(c, s)
            combined[i00] *= em
            combined[i11] *= em
            combined[i01] *= ep
            combined[i10] *= ep
            return combined
        if name == "swap":
            tmp = combined[i01].copy()
            combined[i01] = combined[i10]
            combined[i10] = tmp
            return combined

    eval_params = [float(p.evaluate({})) for p in op.params]
    mat = np.asarray(_gate_matrix(name, eval_params, _NUMPY_OPS, op.matrix), dtype=np.complex128)
    mat = embed_numpy_nd(mat, qs, block_qubits)
    return np.ascontiguousarray(mat @ combined)


def _fast_fold_block(
    block_ops: list[Operation],
    qubits: tuple[int, ...],
    max_qubits: int,
) -> tuple[FusedGateBlock, _CompiledBlock]:
    ops_tuple = tuple(block_ops)
    k = len(qubits)
    is_diag = all(op.name in _DIAGONAL for op in ops_tuple)
    if k > max_qubits:
        params = tuple(sorted({n for op in ops_tuple for p in op.params for n in p.parameters}))
        q0 = ops_tuple[0].qubits
        return (
            FusedGateBlock(q0, ops_tuple, ops_tuple, params, is_diag),
            _CompiledBlock(q0, None, ops_tuple),
        )

    has_param_op = any(
        op.params and any(not p._parameter_free for p in op.params) for op in ops_tuple
    )
    dim = 1 << k
    local_pos = {q: idx for idx, q in enumerate(qubits)}

    if not has_param_op:
        combined = np.eye(dim, dtype=np.complex128)
        for op in ops_tuple:
            combined = _apply_const_op_to_block_matrix(combined, op, local_pos, k, qubits)
        if not combined.flags.c_contiguous:
            combined = np.ascontiguousarray(combined)
        combined.setflags(write=False)
        fm = FixedMatrix(None, combined.tobytes(), combined.shape)
        return (
            FusedGateBlock(qubits, ops_tuple, (fm,), (), is_diag),
            _CompiledBlock(qubits, combined, ()),
        )

    param_names: set[str] = set()
    fused_pieces: list[FixedMatrix | Operation] = []
    compiled_pieces: list[np.ndarray | Operation] = []
    combined_opt: np.ndarray | None = None

    for op in ops_tuple:
        if op.params and any(not p._parameter_free for p in op.params):
            if combined_opt is not None:
                if not combined_opt.flags.c_contiguous:
                    combined_opt = np.ascontiguousarray(combined_opt)
                combined_opt.setflags(write=False)
                fused_pieces.append(FixedMatrix(None, combined_opt.tobytes(), combined_opt.shape))
                compiled_pieces.append(combined_opt)
                combined_opt = None
            for p in op.params:
                if not p._parameter_free:
                    param_names.update(p.parameters)
            fused_pieces.append(op)
            compiled_pieces.append(op)
        else:
            if combined_opt is None:
                combined_opt = np.eye(dim, dtype=np.complex128)
            combined_opt = _apply_const_op_to_block_matrix(combined_opt, op, local_pos, k, qubits)

    if combined_opt is not None:
        if not combined_opt.flags.c_contiguous:
            combined_opt = np.ascontiguousarray(combined_opt)
        combined_opt.setflags(write=False)
        fused_pieces.append(FixedMatrix(None, combined_opt.tobytes(), combined_opt.shape))
        compiled_pieces.append(combined_opt)

    return (
        FusedGateBlock(qubits, ops_tuple, tuple(fused_pieces), tuple(sorted(param_names)), is_diag),
        _CompiledBlock(qubits, None, tuple(compiled_pieces)),
    )


def _fast_fuse_window(
    gates: list[Operation],
    num_qubits: int,
    *,
    max_qubits: int = 3,
    max_block_ops: int = 64,
) -> tuple[list[FusedGateBlock], list[_CompiledBlock]]:
    """Fast O(W * Q) greedy DAG gate fusion without quadratic lookahead."""
    n_g = len(gates)
    if n_g == 0:
        return [], []
    previous: dict[int, int] = {}
    successors: list[list[int]] = [[] for _ in range(n_g)]
    indegree = [0] * n_g
    ready: set[int] = set()
    support_masks = [0] * n_g
    support_sizes = [0] * n_g
    wire_bits, wires_by_bit = _window_wire_bits(gates, num_qubits)

    for i, op in enumerate(gates):
        mask = 0
        qs = op.qubits
        if len(qs) == 1:
            q0 = qs[0]
            mask = wire_bits[q0]
            prev = previous.get(q0)
            if prev is not None:
                indegree[i] = 1
                successors[prev].append(i)
            else:
                ready.add(i)
            previous[q0] = i
            support_sizes[i] = 1
        elif len(qs) == 2:
            q0, q1 = qs
            mask = wire_bits[q0] | wire_bits[q1]
            p0 = previous.get(q0)
            p1 = previous.get(q1)
            previous[q0] = i
            previous[q1] = i
            if p0 is None and p1 is None:
                ready.add(i)
            elif p0 is not None and (p1 is None or p0 == p1):
                indegree[i] = 1
                successors[p0].append(i)
            elif p0 is None and p1 is not None:
                indegree[i] = 1
                successors[p1].append(i)
            else:
                indegree[i] = 2
                successors[p0].append(i)
                successors[p1].append(i)
            support_sizes[i] = 2
        else:
            parents: set[int] = set()
            for q in qs:
                mask |= wire_bits[q]
                prev = previous.get(q)
                if prev is not None:
                    parents.add(prev)
                previous[q] = i
            if parents:
                indegree[i] = len(parents)
                for parent in parents:
                    successors[parent].append(i)
            else:
                ready.add(i)
            support_sizes[i] = len(qs)
        support_masks[i] = mask

    fused_blocks: list[FusedGateBlock] = []
    compiled_blocks: list[_CompiledBlock] = []

    while ready:
        seed = min(ready)
        wire_mask = support_masks[seed]
        wire_count = support_sizes[seed]
        block = [gates[seed]]
        ready.remove(seed)
        for ch in successors[seed]:
            deg = indegree[ch] - 1
            indegree[ch] = deg
            if deg == 0:
                ready.add(ch)

        while len(block) < max_block_ops and ready:
            inv_mask = ~wire_mask
            zero_exp = [i for i in ready if (support_masks[i] & inv_mask) == 0]
            if zero_exp:
                if len(zero_exp) > 1:
                    zero_exp.sort()
                for idx in zero_exp:
                    if len(block) >= max_block_ops:
                        break
                    block.append(gates[idx])
                    ready.remove(idx)
                    for ch in successors[idx]:
                        deg = indegree[ch] - 1
                        indegree[ch] = deg
                        if deg == 0:
                            ready.add(ch)
                continue

            if wire_count >= max_qubits:
                break

            best = -1
            best_nw = 0
            best_nwc = max_qubits + 1
            best_gap = 2
            for idx in ready:
                nw = wire_mask | support_masks[idx]
                nwc = nw.bit_count()
                if nwc > max_qubits or nwc > best_nwc:
                    continue
                is_gap = 1 if (nw.bit_length() - (nw & -nw).bit_length() + 1) > nwc else 0
                if (
                    nwc < best_nwc
                    or (nwc == best_nwc and is_gap < best_gap)
                    or (nwc == best_nwc and is_gap == best_gap and idx < best)
                ):
                    best = idx
                    best_nw = nw
                    best_nwc = nwc
                    best_gap = is_gap
            if best < 0:
                break
            wire_mask = best_nw
            wire_count = best_nwc
            block.append(gates[best])
            ready.remove(best)
            for ch in successors[best]:
                deg = indegree[ch] - 1
                indegree[ch] = deg
                if deg == 0:
                    ready.add(ch)

        wires = _mask_to_qubits(wire_mask, wires_by_bit)
        fb, cb = _fast_fold_block(block, tuple(wires), max_qubits)
        fused_blocks.append(fb)
        compiled_blocks.append(cb)

    return fused_blocks, compiled_blocks


def _fast_fuse_and_compile(
    operations: Sequence[Operation],
    num_qubits: int,
    *,
    max_fused_qubits: int = 3,
    max_block_ops: int = 64,
) -> tuple[tuple[FusedGateBlock, ...], tuple[_CompiledBlock, ...]]:
    """Fast JIT gate fusion producing both FusedGateBlock and _CompiledBlock tuples in one pass."""
    max_fused_qubits = min(max_fused_qubits, num_qubits)
    # The small-block fast path has precomputed index tables up to four wires.
    # Larger requested blocks use the general, memory-checked fusion engine.
    if max_fused_qubits > 4 or get_compute_kernel().policy.max_memory_mb is not None:
        blocks = fuse_circuit_gates(
            operations,
            num_qubits,
            max_fused_qubits=max_fused_qubits,
            max_block_ops=max_block_ops,
            fold_constants=True,
        )
        return blocks, _compile_blocks(blocks)

    fused: list[FusedGateBlock] = []
    compiled: list[_CompiledBlock] = []
    window: list[Operation] = []

    for op in operations:
        if op.name == "barrier" or len(op.qubits) > max_fused_qubits:
            if window:
                fb, cb = _fast_fuse_window(
                    window,
                    num_qubits,
                    max_qubits=max_fused_qubits,
                    max_block_ops=max_block_ops,
                )
                fused.extend(fb)
                compiled.extend(cb)
                window.clear()
            if op.name != "barrier":
                fb_one, cb_one = _fast_fold_block([op], op.qubits, max_fused_qubits)
                fused.append(fb_one)
                compiled.append(cb_one)
        else:
            window.append(op)
            if len(window) >= 128:
                fb, cb = _fast_fuse_window(
                    window,
                    num_qubits,
                    max_qubits=max_fused_qubits,
                    max_block_ops=max_block_ops,
                )
                fused.extend(fb)
                compiled.extend(cb)
                window.clear()

    if window:
        fb, cb = _fast_fuse_window(
            window,
            num_qubits,
            max_qubits=max_fused_qubits,
            max_block_ops=max_block_ops,
        )
        fused.extend(fb)
        compiled.extend(cb)

    return tuple(fused), tuple(compiled)


class CompiledKernelPlan:
    """Compiled and fused quantum-classical execution plan."""

    def __init__(
        self,
        circuit: Circuit,
        optimized_circuit: Circuit,
        blocks: tuple[FusedGateBlock, ...],
        compiled_blocks: tuple[_CompiledBlock, ...],
        report: JITReport,
        ssa_graph: HybridSSAGraph | None = None,
    ) -> None:
        self.circuit = circuit
        self.optimized_circuit = optimized_circuit
        self.blocks = blocks
        self._compiled_blocks = compiled_blocks
        self.report = report
        self.ssa_graph = ssa_graph
        self._num_qubits = optimized_circuit.num_qubits
        self._params = optimized_circuit.parameters
        self._source_params = circuit.parameters
        self._global_phase = optimized_circuit.global_phase
        self._has_global_phase = bool(self._global_phase.parameters or self._global_phase.constant)

    @staticmethod
    def _normalize_binding_value(name: str, value: Any) -> Any:
        if isinstance(value, (bool, str, bytes)):
            raise ValidationError(
                f"Parameter {name!r} must be a real numeric scalar or array; got "
                f"{type(value).__name__}."
            )
        if isinstance(value, (list, tuple)):
            arr = np.asarray(value)
            if arr.dtype.kind not in "iuf":
                raise ValidationError(
                    f"Parameter {name!r} must contain real numeric values; got dtype {arr.dtype}."
                )
            arr_f64 = np.ascontiguousarray(arr, dtype=np.float64)
            if not np.all(np.isfinite(arr_f64)):
                raise ValidationError(f"Parameter {name!r} values must be finite.")
            return arr_f64
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "iuf":
                raise ValidationError(
                    f"Parameter {name!r} must contain real numeric values; got dtype {value.dtype}."
                )
            if value.dtype != np.float64 or not value.flags.c_contiguous:
                arr_f64 = np.ascontiguousarray(value, dtype=np.float64)
            else:
                arr_f64 = value
            if not np.all(np.isfinite(arr_f64)):
                raise ValidationError(f"Parameter {name!r} values must be finite.")
            return arr_f64
        if isinstance(value, np.generic):
            if value.dtype.kind not in "iuf":
                raise ValidationError(
                    f"Parameter {name!r} must be a real numeric scalar; got dtype {value.dtype}."
                )
            fval = float(value)
            if not math.isfinite(fval):
                raise ValidationError(f"Parameter {name!r} must be finite.")
            return fval
        if isinstance(value, (int, float)):
            fval = float(value)
            if not math.isfinite(fval):
                raise ValidationError(f"Parameter {name!r} must be finite.")
            return fval
        return value

    @classmethod
    def _normalize_binding_mapping(cls, bindings: Mapping[str, Any]) -> dict[str, Any]:
        return {k: cls._normalize_binding_value(k, v) for k, v in bindings.items()}

    def run(self, bindings: Mapping[str, Any] | None = None) -> np.ndarray:
        """Execute compiled fused blocks on |0...0> and return the full statevector."""
        bound, shape = self._prepare_bindings(bindings)
        return self._run_fused(bound, shape, self.optimized_circuit)

    def _prepare_bindings(self, bindings):
        if bindings is None:
            bound: dict[str, Any] = {}
        elif isinstance(bindings, Mapping):
            bound = self._normalize_binding_mapping(bindings)
        else:
            raise ValidationError(
                f"bindings must be a mapping or None; got {type(bindings).__name__}."
            )
        batch_shape: tuple[int, ...] = ()
        required_params = self._source_params if self._source_params else self._params
        if required_params:
            shapes = []
            for name in required_params:
                if name not in bound:
                    raise ValidationError(f"Missing parameter binding for {name!r}.")
                shapes.append(np.shape(bound[name]))
            batch_shape = np.broadcast_shapes(*shapes)

        return bound, batch_shape

    def _run_fused(self, bound, batch_shape, circuit, wire_map=None):
        num_qubits = circuit.num_qubits
        ops = _NUMPY_OPS
        budget = get_compute_kernel().policy.max_memory_mb or 256
        _resource_check(circuit, None, budget, math.prod(batch_shape))
        state = np.zeros(batch_shape + (1 << num_qubits,), dtype=np.complex128)
        state[..., 0] = 1.0

        for block in self._compiled_blocks:
            b_qubits = block.qubits
            # Embed pieces in their original block order. Only the state axes
            # change when verifying on a register with idle wires removed.
            target = b_qubits if wire_map is None else tuple(wire_map[q] for q in b_qubits)
            if block.fixed_matrix is not None:
                state = _apply_matrix(state, block.fixed_matrix, target, num_qubits, ops)
                continue
            combined: np.ndarray | None = None
            for piece in block.pieces:
                if isinstance(piece, np.ndarray):
                    matrix = piece
                else:
                    params = [p.evaluate(bound) for p in piece.params]
                    matrix = _gate_matrix(piece.name, params, ops, piece.matrix)
                    if piece.qubits != b_qubits:
                        matrix = embed_numpy_nd(matrix, piece.qubits, b_qubits)
                combined = matrix if combined is None else np.matmul(matrix, combined)
            if combined is not None:
                state = _apply_matrix(state, combined, target, num_qubits, ops)

        if self._has_global_phase:
            phase = self._global_phase.evaluate(bound)
            state = state * np.exp(1.0j * np.asarray(phase))[..., None]
        return state

    def run_batch(
        self, bindings_list: Sequence[Mapping[str, Any]] | Mapping[str, Any]
    ) -> np.ndarray:
        """Vectorized batch execution over a sequence of parameter binding mappings."""
        if isinstance(bindings_list, Mapping):
            return self.run(bindings_list)
        if isinstance(bindings_list, (str, bytes)):
            raise ValidationError(
                f"bindings_list must be a sequence of mappings; got {type(bindings_list).__name__}."
            )
        try:
            rows = list(bindings_list)
        except TypeError as exc:
            raise ValidationError(
                f"bindings_list must be a sequence of mappings; got {type(bindings_list).__name__}."
            ) from exc

        num_qubits = self._num_qubits
        budget = get_compute_kernel().policy.max_memory_mb or 256
        _resource_check(self.optimized_circuit, None, budget, len(rows))
        dim = 1 << num_qubits
        if not rows:
            return np.zeros((0, dim), dtype=np.complex128)

        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValidationError(
                    f"bindings_list[{idx}] must be a mapping; got {type(row).__name__}."
                )

        params = self._source_params if self._source_params else self._params
        if not params:
            single = self.run(None)
            return np.broadcast_to(single[None, :], (len(rows), dim)).copy()

        batched: dict[str, np.ndarray] = {}
        for name in params:
            vals = []
            for idx, row in enumerate(rows):
                if name not in row:
                    raise ValidationError(
                        f"Missing parameter binding for {name!r} at batch index {idx}."
                    )
                v = row[name]
                if isinstance(v, (bool, str, bytes, complex)):
                    raise ValidationError(
                        f"Parameter {name!r} at batch index {idx} must be a real "
                        f"numeric scalar; got {type(v).__name__}."
                    )
                vals.append(v)
            arr = np.asarray(vals)
            if arr.dtype.kind not in "iuf":
                raise ValidationError(
                    f"Parameter {name!r} must contain real numeric values; got dtype {arr.dtype}."
                )
            arr_f64 = np.asarray(arr, dtype=np.float64)
            if not np.all(np.isfinite(arr_f64)):
                raise ValidationError(f"Parameter {name!r} values must be finite.")
            batched[name] = arr_f64
        return self.run(batched)

    def expectation(
        self,
        observable: _Observable,
        bindings: Mapping[str, Any] | None = None,
    ) -> float | np.ndarray:
        """Use exact adaptive evaluation for sparse readouts or oversized states."""
        obs = PauliString(observable) if isinstance(observable, str) else observable
        if not isinstance(obs, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
            raise ValidationError(
                f"observable must be a Pauli string, Hamiltonian, or str; got "
                f"{type(observable).__name__}."
            )
        if obs.num_qubits != self._num_qubits:
            raise ValidationError("Observable width must match the circuit.")
        bound, shape = self._prepare_bindings(bindings)
        kernel = get_compute_kernel()
        budget = kernel.policy.max_memory_mb or 256
        if isinstance(obs, (SparsePauliString, SparseHamiltonian)) or max(
            1, math.prod(shape)
        ) > _dense_capacity(self._num_qubits, kernel._prepare_budget(budget)):
            from ..sim.adaptive import plan_execution

            plan = plan_execution(self.optimized_circuit, (obs,), max_memory_mb=budget)
            # Canceled gates may remove source parameters but never their batch axes.
            local = {name: bound[name] for name in self._params}
            val = plan.evaluate(local, batch_shape=shape)[..., 0]
        else:
            state = self._run_fused(bound, shape, self.optimized_circuit)
            val = _expectation_from_state(state, obs, self._num_qubits, _NUMPY_OPS)
        arr = np.asarray(np.real(val), dtype=np.float64)
        return float(arr) if arr.ndim == 0 else arr

    def vjp(
        self,
        bindings: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        observables: _Observable | Sequence[_Observable],
        cotangents: Any,
    ) -> np.ndarray:
        """Compute exact reverse-mode vector-Jacobian product via adjoint_vjp."""
        if isinstance(
            observables, (str, PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)
        ):
            obs_tuple = (PauliString(observables) if isinstance(observables, str) else observables,)
        else:
            obs_tuple = tuple(PauliString(o) if isinstance(o, str) else o for o in observables)
        circuit_params = set(self.circuit.parameters)
        if isinstance(bindings, Mapping):
            filtered_bindings: Any = self._normalize_binding_mapping(
                {k: v for k, v in bindings.items() if k in circuit_params}
            )
            if filtered_bindings:
                b_shape = np.broadcast_shapes(*(np.shape(v) for v in filtered_bindings.values()))
                batch_count = (
                    int(b_shape[0])
                    if len(b_shape) == 1
                    else (int(np.prod(b_shape)) if b_shape else 1)
                )
            else:
                batch_count = 1
        else:
            filtered_bindings = [
                self._normalize_binding_mapping(
                    {k: v for k, v in row.items() if k in circuit_params}
                )
                for row in bindings
            ]
            batch_count = len(filtered_bindings)
        cot = np.ascontiguousarray(np.asarray(cotangents, dtype=np.float64))
        if cot.ndim == 0:
            cot = np.full((batch_count, len(obs_tuple)), float(cot), dtype=np.float64)
        elif cot.ndim == 1:
            if len(obs_tuple) == 1 and cot.shape[0] == batch_count:
                cot = cot[:, None]
            elif batch_count == 1 and cot.shape[0] == len(obs_tuple):
                cot = cot[None, :]
        return adjoint_vjp(self.circuit, obs_tuple, filtered_bindings, cot)

    def benchmark(
        self,
        bindings: Mapping[str, Any] | None = None,
        repeats: int = 10,
    ) -> dict[str, float | int]:
        """Measure execution latency (ms) and throughput (runs/sec) for this compiled plan."""
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValidationError(f"repeats must be an integer >= 1; got {repeats!r}.")
        # Warmup and validate bindings before timing
        self.run(bindings)
        latencies_ms: list[float] = []
        t_start = time.perf_counter()
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.run(bindings)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        mean_ms = sum(latencies_ms) / float(repeats)
        return {
            "repeats": int(repeats),
            "mean_latency_ms": float(mean_ms),
            "min_latency_ms": float(min(latencies_ms)),
            "max_latency_ms": float(max(latencies_ms)),
            "total_time_ms": float(total_ms),
            "throughput_ops_per_sec": float(repeats / max(total_ms / 1000.0, 1e-12)),
        }

    def emit_code(self) -> str:
        """Emit target source code (C99, QIR LLVM-IR, OpenQASM 3.0, FusedIR, or SSA MLIR)."""
        target = self.report.target
        if target == "c99":
            return _emit_c99_code(self.optimized_circuit, self.blocks)
        if target == "qir":
            from .qir import export_qir

            return export_qir(self.optimized_circuit, profile="base")
        if target == "openqasm3":
            from .conversion import convert

            return convert(self.optimized_circuit, target="openqasm3").value
        if target == "fused_ir":
            return _emit_fused_ir_code(self.optimized_circuit, self.blocks)
        if target == "ssa":
            if self.ssa_graph is not None:
                return self.ssa_graph.to_mlir_text()
            from .mlir_bridge import lower_to_ssa, ssa_dead_code_eliminate

            graph = ssa_dead_code_eliminate(
                lower_to_ssa(self.optimized_circuit, name="hybrid_kernel")
            )
            return graph.to_mlir_text()
        raise ValidationError(f"Unsupported emit_code target {target!r}.")


class QuantumJITCompiler:
    "Multi-target quantum-classical hybrid JIT compiler with structural-fingerprint LRU caching."

    def __init__(self, config: JITCompileConfig | None = None) -> None:
        if config is None:
            config = JITCompileConfig()
        elif not isinstance(config, JITCompileConfig):
            raise ValidationError(
                f"config must be a JITCompileConfig instance or None; got {type(config).__name__}."
            )
        self.config = config
        self._cache: OrderedDict[
            tuple,
            tuple[
                Circuit,
                Circuit,
                tuple[FusedGateBlock, ...],
                tuple[_CompiledBlock, ...],
                JITReport,
                HybridSSAGraph | None,
            ],
        ] = OrderedDict()
        # O(1) secondary lookup indices into self._cache (validated against live entry)
        self._id_key_cache: OrderedDict[tuple[int, str, int, int, bool], tuple] = OrderedDict()
        self._source_key_cache: OrderedDict[tuple[str, str, int, int, bool], tuple] = OrderedDict()
        self._lock = threading.RLock()
        self._epoch: int = 0
        self._pending: dict[tuple[int, tuple], tuple[Future, int]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @staticmethod
    def _clone_ssa(ssa_graph: HybridSSAGraph | None) -> HybridSSAGraph | None:
        return None if ssa_graph is None else copy.deepcopy(ssa_graph)

    def clear_cache(self) -> None:
        """Clear all cached compilation plans."""
        with self._lock:
            self._epoch += 1
            self._cache.clear()
            self._id_key_cache.clear()
            self._source_key_cache.clear()

    def cache_info(self) -> dict[str, int | float]:
        """Return LRU cache statistics (hits, misses, size, max_size, hit_rate)."""
        with self._lock:
            total = self.cache_hits + self.cache_misses
            return {
                "hits": self.cache_hits,
                "misses": self.cache_misses,
                "size": len(self._cache),
                "max_size": self.config.max_cache_size,
                "hit_rate": float(self.cache_hits / total) if total > 0 else 0.0,
            }

    def _hit_plan_locked(self, cache_key: tuple, t0: float) -> CompiledKernelPlan:
        self._cache.move_to_end(cache_key)
        self.cache_hits += 1
        orig_c, opt_c, blocks, compiled_blocks, cached_report, cached_ssa = self._cache[cache_key]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CompiledKernelPlan(
            circuit=orig_c,
            optimized_circuit=opt_c,
            blocks=blocks,
            compiled_blocks=compiled_blocks,
            report=replace(cached_report, cache_hit=True, compile_time_ms=elapsed_ms),
            ssa_graph=self._clone_ssa(cached_ssa),
        )

    def compile(
        self,
        program: Circuit | str,
        *,
        target: Literal["fused_ir", "c99", "qir", "openqasm3", "ssa"] | None = None,
    ) -> CompiledKernelPlan:
        """Compile an OpenQML Circuit or OpenQASM 3.0 string into a CompiledKernelPlan."""
        t0 = time.perf_counter()
        cfg = self.config
        effective_target = cfg.target if target is None else target
        if not isinstance(effective_target, str) or effective_target not in _VALID_TARGETS:
            raise ValidationError(
                f"target must be one of {tuple(sorted(_VALID_TARGETS))}; got {effective_target!r}."
            )

        enable_cache = cfg.enable_cache
        opt_level = cfg.opt_level
        max_fused = cfg.max_fused_qubits
        verify_eq = cfg.verify_equivalence

        # Fast-path 1: identical OpenQASM 3.0 source string (skips parsing & validation)
        if enable_cache and isinstance(program, str):
            src_key = (program, effective_target, opt_level, max_fused, verify_eq)
            with self._lock:
                cached_ck = self._source_key_cache.get(src_key)
                if cached_ck is not None:
                    if cached_ck in self._cache:
                        self._source_key_cache.move_to_end(src_key)
                        return self._hit_plan_locked(cached_ck, t0)
                    self._source_key_cache.pop(src_key, None)

        # Fast-path 2: identical Circuit instance (O(1) identity check against live cache entry)
        if enable_cache and isinstance(program, Circuit):
            id_key = (id(program), effective_target, opt_level, max_fused, verify_eq)
            with self._lock:
                cached_ck = self._id_key_cache.get(id_key)
                if cached_ck is not None:
                    entry = self._cache.get(cached_ck)
                    if entry is not None and entry[0] is program:
                        self._id_key_cache.move_to_end(id_key)
                        return self._hit_plan_locked(cached_ck, t0)
                    self._id_key_cache.pop(id_key, None)

        circuit = _parse_program(program)
        _validate_jit_circuit(circuit)

        # Fast-path 3: structural-fingerprint LRU cache (matches rebuilt identical-topology
        # circuits); skipped when enable_cache=False
        cache_key: tuple | None = None
        flight: tuple[int, tuple] | None = None
        future: Future | None = None
        waiting_future: Future | None = None
        epoch = 0
        if enable_cache:
            cache_key = (
                _circuit_fingerprint(circuit),
                effective_target,
                opt_level,
                max_fused,
                verify_eq,
            )
            with self._lock:
                if cache_key in self._cache:
                    if isinstance(program, str):
                        src_key = (program, effective_target, opt_level, max_fused, verify_eq)
                        self._source_key_cache[src_key] = cache_key
                        self._source_key_cache.move_to_end(src_key)
                        while len(self._source_key_cache) > cfg.max_cache_size * 2:
                            self._source_key_cache.popitem(last=False)
                    return self._hit_plan_locked(cache_key, t0)
                epoch = self._epoch
                flight = (epoch, cache_key)
                pending = self._pending.get(flight)
                if pending is None:
                    future = Future()
                    self._pending[flight] = (future, threading.get_ident())
                    self.cache_misses += 1
                else:
                    waiting_future, owner = pending
                    if owner == threading.get_ident():
                        raise ValidationError("Recursive compilation of the same cache key.")
                    self.cache_hits += 1
        else:
            with self._lock:
                self.cache_misses += 1

        if waiting_future is not None:
            orig_c, opt_c, blocks, compiled_blocks, cached_report, cached_ssa = (
                waiting_future.result()
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CompiledKernelPlan(
                circuit=orig_c,
                optimized_circuit=opt_c,
                blocks=blocks,
                compiled_blocks=compiled_blocks,
                report=replace(cached_report, cache_hit=True, compile_time_ms=elapsed_ms),
                ssa_graph=self._clone_ssa(cached_ssa),
            )
        try:
            original_gate_count = sum(1 for op in circuit.operations if op.name != "barrier")

            if opt_level >= 3:
                opt_circuit = _optimize_level3_circuit(circuit)
            elif opt_level == 2:
                opt_circuit = _optimize_level2_circuit(circuit)
            elif opt_level == 1:
                opt_circuit = _optimize_level1_circuit(circuit)
            else:
                opt_circuit = circuit

            if opt_level >= 2:
                blocks, compiled_blocks = _fast_fuse_and_compile(
                    opt_circuit.operations,
                    opt_circuit.num_qubits,
                    max_fused_qubits=max_fused,
                )
            else:
                blocks_list: list[FusedGateBlock] = []
                compiled_list: list[_CompiledBlock] = []
                for op in opt_circuit.operations:
                    if op.name == "barrier":
                        continue
                    params = (
                        tuple(sorted({n for p in op.params for n in p.parameters}))
                        if op.params and any(not p._parameter_free for p in op.params)
                        else ()
                    )
                    blocks_list.append(
                        FusedGateBlock(
                            qubits=op.qubits,
                            operations=(op,),
                            pieces=(op,),
                            parameters=params,
                            is_diagonal=False,
                        )
                    )
                    compiled_list.append(
                        _CompiledBlock(qubits=op.qubits, fixed_matrix=None, pieces=(op,))
                    )
                blocks = tuple(blocks_list)
                compiled_blocks = tuple(compiled_list)
            compiled_gate_count = sum(len(b.pieces) for b in blocks)

            ssa_graph: HybridSSAGraph | None = None
            if effective_target == "ssa":
                from .mlir_bridge import lower_to_ssa, ssa_dead_code_eliminate

                ssa_graph = ssa_dead_code_eliminate(lower_to_ssa(opt_circuit, name="hybrid_kernel"))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            report = JITReport(
                original_gate_count=original_gate_count,
                compiled_gate_count=compiled_gate_count,
                fused_blocks=len(blocks),
                cache_hit=False,
                compile_time_ms=elapsed_ms,
                fidelity_verified=False,
                target=effective_target,
            )
            plan = CompiledKernelPlan(
                circuit=circuit,
                optimized_circuit=opt_circuit,
                blocks=blocks,
                compiled_blocks=compiled_blocks,
                report=report,
                ssa_graph=ssa_graph,
            )

            fidelity_verified = False
            can_verify = verify_eq
            if verify_eq:
                budget = get_compute_kernel().policy.max_memory_mb or 256
                try:
                    check_qubit_memory_budget(
                        max(1, len(circuit.active_wires)),
                        copies=8,
                        max_memory_mb=budget,
                        label="JIT equivalence verification",
                    )
                except ResourceError:
                    can_verify = False
            if can_verify:
                reference = circuit
                wire_map = None
                if len(circuit.active_wires) < circuit.num_qubits:
                    from ..ir._structure import remap_circuit

                    wire_map = {q: i for i, q in enumerate(circuit.active_wires)}
                    reference = remap_circuit(circuit, wire_map, {})
                test_bindings: dict[str, float] | None = None
                if circuit.parameters:
                    test_bindings = {
                        name: math.atan2(idx + 1, len(circuit.parameters))
                        for idx, name in enumerate(circuit.parameters)
                    }
                ref_state = np.asarray(
                    _dense_statevector(
                        reference, test_bindings, backend="numpy", max_memory_mb=budget
                    ),
                    dtype=np.complex128,
                )
                jit_state = plan._run_fused(test_bindings or {}, (), reference, wire_map)
                fidelity = float(abs(np.vdot(ref_state, jit_state)) ** 2)
                if not math.isfinite(fidelity) or fidelity <= 1.0 - 1e-10:
                    raise ValidationError(
                        f"JIT equivalence verification failed: fidelity="
                        f"{fidelity:.12f} <= 1 - 1e-10."
                    )
                fidelity_verified = True

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            report = replace(
                report, fidelity_verified=fidelity_verified, compile_time_ms=elapsed_ms
            )
            cached_ssa = self._clone_ssa(ssa_graph) if enable_cache else None
            plan = CompiledKernelPlan(
                circuit=circuit,
                optimized_circuit=opt_circuit,
                blocks=blocks,
                compiled_blocks=compiled_blocks,
                report=report,
                ssa_graph=ssa_graph,
            )
            entry = (
                circuit,
                opt_circuit,
                blocks,
                compiled_blocks,
                report,
                cached_ssa,
            )
        except BaseException as exc:
            if flight is not None:
                with self._lock:
                    self._pending.pop(flight, None)
                if future is not None:
                    future.set_exception(exc)
            raise

        if enable_cache and cache_key is not None:
            with self._lock:
                if epoch == self._epoch:
                    self._cache[cache_key] = entry
                    self._cache.move_to_end(cache_key)
                    id_key = (id(circuit), effective_target, opt_level, max_fused, verify_eq)
                    self._id_key_cache[id_key] = cache_key
                    self._id_key_cache.move_to_end(id_key)
                    while len(self._id_key_cache) > cfg.max_cache_size * 2:
                        self._id_key_cache.popitem(last=False)
                    if isinstance(program, str):
                        src_key = (program, effective_target, opt_level, max_fused, verify_eq)
                        self._source_key_cache[src_key] = cache_key
                        self._source_key_cache.move_to_end(src_key)
                        while len(self._source_key_cache) > cfg.max_cache_size * 2:
                            self._source_key_cache.popitem(last=False)
                    while len(self._cache) > cfg.max_cache_size:
                        evicted_key, evicted_val = self._cache.popitem(last=False)
                        evicted_id_key = (
                            id(evicted_val[0]),
                            evicted_key[1],
                            evicted_key[2],
                            evicted_key[3],
                            evicted_key[4],
                        )
                        if self._id_key_cache.get(evicted_id_key) == evicted_key:
                            self._id_key_cache.pop(evicted_id_key, None)
                if flight is not None:
                    self._pending.pop(flight, None)
            if future is not None:
                future.set_result(entry)

        return plan


__all__ = [
    "CompiledKernelPlan",
    "JITCompileConfig",
    "JITReport",
    "QuantumJITCompiler",
]
