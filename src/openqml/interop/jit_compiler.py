"""Multi-target quantum-classical hybrid JIT compiler and cached execution plan."""

from __future__ import annotations

import copy
import hashlib
import math
import re
import struct
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..autodiff.adjoint import adjoint_vjp
from ..errors import OpenQMLError, ValidationError, conversion_error
from ..ir.compiler import simplify
from ..ir.core import UNITARY_GATES, Circuit, Operation
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Expression, expression
from ..sim._fusion import FixedMatrix, FusedGateBlock, embed_numpy_nd, fuse_circuit_gates
from ..sim.dense import (
    _apply_matrix,
    _expectation_from_state,
    _gate_matrix,
    _TensorOps,
)
from ..sim.dense import (
    statevector as _dense_statevector,
)
from .qasm31 import zyz_decompose

if TYPE_CHECKING:
    from .mlir_bridge import HybridSSAGraph

_VALID_TARGETS = frozenset({"fused_ir", "c99", "qir", "openqasm3", "ssa"})
_ADMITTED_OPS = UNITARY_GATES | {"barrier"}
_DYNAMIC_CONTROL_OPS = frozenset(
    {"if_else", "while_loop", "break_loop", "continue_loop", "classical_set", "index_error"}
)
_NUMPY_OPS = _TensorOps("numpy")
_STRUCT_D = struct.Struct("<d")
_STRUCT_I = struct.Struct("<I")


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
            or self.max_fused_qubits not in {2, 3, 4}
        ):
            raise ValidationError("max_fused_qubits must be 2, 3, or 4.")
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
        if block.pieces and all(isinstance(piece, FixedMatrix) for piece in block.pieces):
            combined: np.ndarray | None = None
            for piece in block.pieces:
                mat = np.asarray(piece.values, dtype=np.complex128)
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
            for piece in block.pieces:
                if isinstance(piece, FixedMatrix):
                    arr = np.ascontiguousarray(np.asarray(piece.values, dtype=np.complex128))
                    arr.setflags(write=False)
                    pre_list.append(arr)
                else:
                    pre_list.append(piece)
            pre_pieces = tuple(pre_list)
            compiled.append(
                _CompiledBlock(
                    qubits=block.qubits,
                    fixed_matrix=None,
                    pieces=pre_pieces,
                )
            )
    return tuple(compiled)


def _hash_expr(hasher: Any, expr: Expression) -> None:
    update = hasher.update
    stack: list[Expression] = [expr]
    while stack:
        cur = stack.pop()
        if cur.op is None:
            c = float(cur.constant)
            if c == 0.0:
                c = 0.0
            update(b"A")
            update(_STRUCT_D.pack(c))
            terms = cur.terms
            if terms:
                update(_STRUCT_I.pack(len(terms)))
                for name, coeff in terms:
                    cf = float(coeff)
                    if cf == 0.0:
                        cf = 0.0
                    nb = name.encode("utf-8")
                    update(_STRUCT_I.pack(len(nb)))
                    update(nb)
                    update(_STRUCT_D.pack(cf))
            else:
                update(b"\x00\x00\x00\x00")
        else:
            update(b"N")
            c = float(cur.constant)
            if c == 0.0:
                c = 0.0
            update(_STRUCT_D.pack(c))
            terms = cur.terms
            if terms:
                update(_STRUCT_I.pack(len(terms)))
                for name, coeff in terms:
                    cf = float(coeff)
                    if cf == 0.0:
                        cf = 0.0
                    nb = name.encode("utf-8")
                    update(_STRUCT_I.pack(len(nb)))
                    update(nb)
                    update(_STRUCT_D.pack(cf))
            else:
                update(b"\x00\x00\x00\x00")
            ob = cur.op.encode("utf-8")
            update(_STRUCT_I.pack(len(ob)))
            update(ob)
            update(_STRUCT_I.pack(len(cur.args)))
            for arg in reversed(cur.args):
                stack.append(arg)


def _circuit_fingerprint(circuit: Circuit) -> bytes:
    """Compact 160-bit structural fingerprint of a unitary circuit."""
    hasher = hashlib.blake2b(digest_size=20)
    update = hasher.update
    pack_i = _STRUCT_I.pack
    update(pack_i(circuit.num_qubits))
    update(pack_i(circuit.num_clbits))
    _hash_expr(hasher, circuit.global_phase)
    ops = circuit.operations
    update(pack_i(len(ops)))
    for op in ops:
        nb = op.name.encode("ascii")
        update(pack_i(len(nb)))
        update(nb)
        qs = op.qubits
        update(pack_i(len(qs)))
        for q in qs:
            update(pack_i(q))
        ps = op.params
        if ps:
            update(pack_i(len(ps)))
            for p in ps:
                _hash_expr(hasher, p)
        else:
            update(b"\x00\x00\x00\x00")
        if op.matrix is not None:
            arr = np.asarray(op.matrix, dtype=np.complex128)
            re_part = np.where(arr.real == 0.0, 0.0, arr.real)
            im_part = np.where(arr.imag == 0.0, 0.0, arr.imag)
            norm_arr = np.ascontiguousarray(re_part + 1j * im_part, dtype=np.complex128)
            update(b"M")
            update(pack_i(norm_arr.shape[0]))
            update(pack_i(norm_arr.shape[1]))
            update(norm_arr.tobytes())
        else:
            update(b"0")
    return hasher.digest()


def _validate_jit_circuit(circuit: Circuit) -> None:
    if circuit.has_runtime_control:
        raise ValidationError("QuantumJITCompiler does not support dynamic classical control flow.")
    if circuit.has_effects:
        raise ValidationError(
            "QuantumJITCompiler only supports unitary circuits (measurements, resets, "
            "and channels are not supported)."
        )
    for op in circuit.operations:
        if op.name in _DYNAMIC_CONTROL_OPS or op.condition is not None or op.blocks:
            raise ValidationError(
                f"Dynamic control flow operation {op.name!r} is not supported by "
                f"QuantumJITCompiler."
            )
        if op.kraus is not None:
            raise ValidationError(
                f"Non-unitary Kraus operation {op.name!r} is not supported by QuantumJITCompiler."
            )
        if op.name not in _ADMITTED_OPS:
            raise ValidationError(f"Operation {op.name!r} is not supported by QuantumJITCompiler.")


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
                mat = np.asarray(piece.values, dtype=np.complex128)
                combined = mat if combined is None else mat @ combined
            re_exprs = [[f"{float(v.real):.17g}" for v in row] for row in combined]
            im_exprs = [[f"{float(v.imag):.17g}" for v in row] for row in combined]
            _emit_c99_apply_matrix(
                lines, b_idx, 0, block.qubits, circuit.num_qubits, re_exprs, im_exprs
            )
        else:
            for p_idx, piece in enumerate(block.pieces):
                if isinstance(piece, FixedMatrix):
                    mat = np.asarray(piece.values, dtype=np.complex128)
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
            f"FixedMatrix({len(p.values)}x{len(p.values)})"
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


def _identity_rotation_phase(op: Operation, *, atol: float = 1e-12) -> float | None:
    """If op is a constant identity rotation up to global phase, return that phase; else None."""
    name = op.name
    if name == "id":
        return 0.0
    if name in {"p", "cp"}:
        expr = op.params[0]
        if expr.parameters:
            return None
        if abs(math.remainder(float(expr.evaluate({})), _TWO_PI)) <= atol:
            return 0.0
        return None
    if name in {"rx", "ry", "rz", "rxx", "ryy", "rzz"}:
        expr = op.params[0]
        if expr.parameters:
            return None
        val = float(expr.evaluate({}))
        rem4 = math.remainder(val, _FOUR_PI)
        if abs(rem4) <= atol:
            return 0.0
        if abs(abs(rem4) - _TWO_PI) <= atol:
            return math.pi
        return None
    if name in {"crx", "cry", "crz"}:
        expr = op.params[0]
        if expr.parameters:
            return None
        val = float(expr.evaluate({}))
        if abs(math.remainder(val, _FOUR_PI)) <= atol:
            return 0.0
        return None
    if name == "u":
        if any(p.parameters for p in op.params):
            return None
        th = float(op.params[0].evaluate({}))
        ph = float(op.params[1].evaluate({}))
        la = float(op.params[2].evaluate({}))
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
    if name in {"cz", "cp", "rzz"}:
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
    return False


def _cancel_wire_adjacent_ops(
    ops: list[Operation], num_qubits: int
) -> tuple[list[Operation], float]:
    """Single-pass O(N) wire-adjacent inverse cancellation and same-axis rotation fusion.

    Handles H-H, X-X, Y-Y, Z-Z, CNOT-CNOT, CZ-CZ, SWAP-SWAP (including symmetric qubit order),
    adjoint pairs (S/Sdg, T/Tdg, SX/SXdg), cascading cancellations across disjoint qubits,
    and same-axis 1Q/2Q rotation merging with exact 2k*pi global-phase elimination.
    """
    out: list[Operation | None] = []
    stacks: list[list[int]] = [[] for _ in range(num_qubits)]
    phase_delta = 0.0
    has_removed = False

    for op in ops:
        name = op.name
        if name == "barrier":
            idx = len(out)
            out.append(op)
            targets = op.qubits if op.qubits else range(num_qubits)
            for q in targets:
                stacks[q].append(idx)
            continue

        id_phase = _identity_rotation_phase(op)
        if id_phase is not None:
            phase_delta += id_phase
            continue

        qs = op.qubits
        k = len(qs)
        # Find common wire-adjacent predecessor across all qubits touched by op
        prev_idx = -1
        if k == 1:
            st = stacks[qs[0]]
            if st:
                prev_idx = st[-1]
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
                    and name in _SELF_INVERSE_OPT
                    and (same_order or (rev_order and name in _SYMMETRIC_SELF_INVERSE))
                ):
                    out[prev_idx] = None
                    has_removed = True
                    for q in qs:
                        stacks[q].pop()
                    continue

                # 2. Adjoint pair cancellation (S-Sdg, T-Tdg, SX-SXdg)
                if same_order and _ADJOINT_PAIRS.get(prev_name) == name:
                    out[prev_idx] = None
                    has_removed = True
                    for q in qs:
                        stacks[q].pop()
                    continue

                # 3. Same-axis rotation merging (1Q and 2Q)
                if (
                    prev_name == name
                    and name in _MERGEABLE_ROTATIONS
                    and (same_order or (rev_order and name in _SYMMETRIC_ROTATIONS))
                ):
                    ang = prev.params[0] + op.params[0]
                    merged_op = Operation(name, prev.qubits, (ang,))
                    m_phase = _identity_rotation_phase(merged_op)
                    if m_phase is not None:
                        phase_delta += m_phase
                        out[prev_idx] = None
                        has_removed = True
                        for q in qs:
                            stacks[q].pop()
                    else:
                        out[prev_idx] = merged_op
                    continue

                # 4. Z-axis fixed gate + RZ merging
                if k == 1 and same_order and prev_name in _Z_AXIS_GATES and name in _Z_AXIS_GATES:
                    ang1 = (
                        expression(_Z_FIXED_ANGLES[prev_name])
                        if prev_name in _Z_FIXED_ANGLES
                        else prev.params[0]
                    )
                    ang2 = (
                        expression(_Z_FIXED_ANGLES[name])
                        if name in _Z_FIXED_ANGLES
                        else op.params[0]
                    )
                    phase_delta += _Z_FIXED_GLOBAL_PHASES.get(prev_name, 0.0)
                    phase_delta += _Z_FIXED_GLOBAL_PHASES.get(name, 0.0)
                    merged_op = Operation("rz", qs, (ang1 + ang2,))
                    m_phase = _identity_rotation_phase(merged_op)
                    if m_phase is not None:
                        phase_delta += m_phase
                        out[prev_idx] = None
                        has_removed = True
                        stacks[qs[0]].pop()
                    else:
                        out[prev_idx] = merged_op
                    continue

        idx = len(out)
        out.append(op)
        for q in qs:
            stacks[q].append(idx)

    if has_removed:
        return [op for op in out if op is not None], phase_delta
    return out, phase_delta  # type: ignore[return-value]


def _commute_and_merge_rotations(ops: list[Operation]) -> tuple[list[Operation], float]:
    """Commute diagonal Z/X-axis gates across commuting multi-qubit gates and merge."""
    out: list[Operation | None] = []
    phase_delta = 0.0
    has_removed = False

    for op in ops:
        id_phase = _identity_rotation_phase(op)
        if id_phase is not None:
            phase_delta += id_phase
            continue
        name = op.name
        if len(op.qubits) == 1 and (name in _Z_AXIS_GATES or name == "p"):
            q = op.qubits[0]
            merged = False
            for idx in range(len(out) - 1, -1, -1):
                prev = out[idx]
                if prev is None:
                    continue
                if prev.qubits == (q,):
                    if name == "p" and prev.name == "p":
                        ang = prev.params[0] + op.params[0]
                        cand = Operation("p", (q,), (ang,))
                        p_phase = _identity_rotation_phase(cand)
                        if p_phase is not None:
                            phase_delta += p_phase
                            out[idx] = None
                            has_removed = True
                        else:
                            out[idx] = cand
                        merged = True
                        break
                    if name in _Z_AXIS_GATES and prev.name in _Z_AXIS_GATES:
                        ang1 = (
                            expression(_Z_FIXED_ANGLES[prev.name])
                            if prev.name in _Z_FIXED_ANGLES
                            else prev.params[0]
                        )
                        ang2 = (
                            expression(_Z_FIXED_ANGLES[name])
                            if name in _Z_FIXED_ANGLES
                            else op.params[0]
                        )
                        phase_delta += _Z_FIXED_GLOBAL_PHASES.get(prev.name, 0.0)
                        phase_delta += _Z_FIXED_GLOBAL_PHASES.get(name, 0.0)
                        new_op = Operation("rz", (q,), (ang1 + ang2,))
                        z_phase = _identity_rotation_phase(new_op)
                        if z_phase is not None:
                            phase_delta += z_phase
                            out[idx] = None
                            has_removed = True
                        else:
                            out[idx] = new_op
                        merged = True
                        break
                    break
                if not _commutes_with_z_on_qubit(prev, q):
                    break
            if not merged:
                out.append(op)
            continue

        if name == "rx":
            q = op.qubits[0]
            merged = False
            for idx in range(len(out) - 1, -1, -1):
                prev = out[idx]
                if prev is None:
                    continue
                if prev.qubits == (q,):
                    if prev.name == "rx":
                        new_op = Operation("rx", (q,), (prev.params[0] + op.params[0],))
                        x_phase = _identity_rotation_phase(new_op)
                        if x_phase is not None:
                            phase_delta += x_phase
                            out[idx] = None
                            has_removed = True
                        else:
                            out[idx] = new_op
                        merged = True
                    break
                if not _commutes_with_x_on_qubit(prev, q):
                    break
            if not merged:
                out.append(op)
            continue

        if name == "ry":
            q = op.qubits[0]
            merged = False
            for idx in range(len(out) - 1, -1, -1):
                prev = out[idx]
                if prev is None:
                    continue
                if prev.qubits == (q,):
                    if prev.name == "ry":
                        new_op = Operation("ry", (q,), (prev.params[0] + op.params[0],))
                        y_phase = _identity_rotation_phase(new_op)
                        if y_phase is not None:
                            phase_delta += y_phase
                            out[idx] = None
                            has_removed = True
                        else:
                            out[idx] = new_op
                        merged = True
                    break
                if prev.name == "barrier" and (not prev.qubits or q in prev.qubits):
                    break
                if q in prev.qubits and prev.name != "ryy":
                    break
            if not merged:
                out.append(op)
            continue

        out.append(op)

    if has_removed:
        return [op for op in out if op is not None], phase_delta
    return out, phase_delta  # type: ignore[return-value]


def _fuse_1q_euler_chains(ops: list[Operation], num_qubits: int) -> tuple[list[Operation], float]:
    """Compress consecutive constant 1Q gate chains via RY-RZ (ZYZ) Euler synthesis."""
    pending: list[list[Operation]] = [[] for _ in range(num_qubits)]
    out: list[Operation] = []
    phase_delta = 0.0

    def _flush(q: int) -> None:
        nonlocal phase_delta
        chain = pending[q]
        if not chain:
            return
        pending[q] = []
        if len(chain) == 1:
            id_phase = _identity_rotation_phase(chain[0])
            if id_phase is not None:
                phase_delta += id_phase
            else:
                out.append(chain[0])
            return
        mat = np.eye(2, dtype=np.complex128)
        for sop in chain:
            params = [float(p.evaluate({})) for p in sop.params]
            gmat = np.asarray(
                _gate_matrix(sop.name, params, _NUMPY_OPS, sop.matrix), dtype=np.complex128
            )
            mat = gmat @ mat
        # Fast path: chain collapsed to global phase * I
        if (
            abs(mat[0, 1]) <= 1e-12
            and abs(mat[1, 0]) <= 1e-12
            and abs(mat[0, 0] - mat[1, 1]) <= 1e-12
        ):
            phase_delta += math.atan2(float(mat[0, 0].imag), float(mat[0, 0].real))
            return
        alpha, beta, gamma, delta = zyz_decompose(mat, atol=1e-12)
        euler_ops: list[Operation] = []
        extra_phase = float(alpha)
        for ang, gname in ((delta, "rz"), (gamma, "ry"), (beta, "rz")):
            rem = math.remainder(float(ang), _FOUR_PI)
            if abs(rem) <= 1e-12:
                continue
            if abs(abs(rem) - _TWO_PI) <= 1e-12:
                extra_phase += math.pi
                continue
            euler_ops.append(Operation(gname, (q,), (expression(rem),)))
        if len(euler_ops) < len(chain):
            out.extend(euler_ops)
            phase_delta += extra_phase
        else:
            out.extend(chain)

    for op in ops:
        if op.name == "barrier":
            for q in range(num_qubits):
                _flush(q)
            out.append(op)
            continue
        is_const_1q = len(op.qubits) == 1 and all(not p.parameters for p in op.params)
        if is_const_1q:
            pending[op.qubits[0]].append(op)
        else:
            for q in op.qubits:
                _flush(q)
            out.append(op)

    for q in range(num_qubits):
        _flush(q)
    return out, phase_delta


def _optimize_level3_circuit(circuit: Circuit) -> Circuit:
    """Level-3 optimization: wire-adjacent cancellation + commutative merge + 1Q Euler fusion."""
    work = simplify(circuit)
    ops = list(work.operations)
    num_qubits = work.num_qubits
    total_phase = 0.0
    for _ in range(4):
        prev_len = len(ops)
        ops, p0 = _cancel_wire_adjacent_ops(ops, num_qubits)
        ops, p1 = _commute_and_merge_rotations(ops)
        ops, p2 = _cancel_wire_adjacent_ops(ops, num_qubits)
        ops, p3 = _fuse_1q_euler_chains(ops, num_qubits)
        ops, p4 = _cancel_wire_adjacent_ops(ops, num_qubits)
        total_phase += p0 + p1 + p2 + p3 + p4
        if len(ops) == prev_len:
            break
    new_gp = work.global_phase + total_phase if abs(total_phase) > 1e-15 else work.global_phase
    return replace(work, operations=tuple(ops), global_phase=new_gp)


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
        """Execute compiled fused blocks on |0...0> and return the statevector."""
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

        num_qubits = self._num_qubits
        ops = _NUMPY_OPS
        state = np.zeros(batch_shape + (1 << num_qubits,), dtype=np.complex128)
        state[..., 0] = 1.0

        for block in self._compiled_blocks:
            b_qubits = block.qubits
            if block.fixed_matrix is not None:
                state = _apply_matrix(state, block.fixed_matrix, b_qubits, num_qubits, ops)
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
                state = _apply_matrix(state, combined, b_qubits, num_qubits, ops)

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
        observable: PauliString | Hamiltonian | str,
        bindings: Mapping[str, Any] | None = None,
    ) -> float | np.ndarray:
        """Evaluate expectation value <psi|observable|psi> using compiled fused execution."""
        obs = PauliString(observable) if isinstance(observable, str) else observable
        if not isinstance(obs, (PauliString, Hamiltonian)):
            raise ValidationError(
                f"observable must be a PauliString, Hamiltonian, or str; got "
                f"{type(observable).__name__}."
            )
        state = self.run(bindings)
        val = _expectation_from_state(state, obs, self._num_qubits, _NUMPY_OPS)
        arr = np.asarray(np.real(val), dtype=np.float64)
        return float(arr) if arr.ndim == 0 else arr

    def vjp(
        self,
        bindings: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        observables: PauliString | Hamiltonian | str | Sequence[PauliString | Hamiltonian | str],
        cotangents: Any,
    ) -> np.ndarray:
        """Compute exact reverse-mode vector-Jacobian product via adjoint_vjp."""
        if isinstance(observables, (str, PauliString, Hamiltonian)):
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

    def _hit_plan(self, cache_key: tuple, t0: float) -> CompiledKernelPlan:
        with self._lock:
            return self._hit_plan_locked(cache_key, t0)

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
        # circuits)
        cache_key = (
            _circuit_fingerprint(circuit),
            effective_target,
            opt_level,
            max_fused,
            verify_eq,
        )

        flight: tuple[int, tuple] | None = None
        future: Future | None = None
        waiting_future: Future | None = None
        epoch = 0
        if enable_cache:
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
            elif opt_level >= 1:
                opt_circuit = simplify(circuit)
            else:
                opt_circuit = circuit

            if opt_level >= 2:
                blocks = fuse_circuit_gates(
                    opt_circuit.operations,
                    opt_circuit.num_qubits,
                    max_fused_qubits=max_fused,
                    fold_constants=True,
                )
            else:
                blocks = tuple(
                    FusedGateBlock(
                        qubits=op.qubits,
                        operations=(op,),
                        pieces=(op,),
                        parameters=tuple(sorted({n for p in op.params for n in p.parameters})),
                        is_diagonal=False,
                    )
                    for op in opt_circuit.operations
                    if op.name != "barrier"
                )

            compiled_blocks = _compile_blocks(blocks)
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
            if verify_eq and circuit.num_qubits <= 10:
                test_bindings: dict[str, float] | None = None
                if circuit.parameters:
                    test_bindings = {
                        name: 0.37 + 0.13 * idx for idx, name in enumerate(circuit.parameters)
                    }
                ref_state = np.asarray(
                    _dense_statevector(circuit, test_bindings, backend="numpy"),
                    dtype=np.complex128,
                )
                jit_state = plan.run(test_bindings)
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

        if enable_cache:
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
