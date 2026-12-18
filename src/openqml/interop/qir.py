"""Zero-dependency QIR (Quantum Intermediate Representation / LLVM-IR) Base & Adaptive profile
emitter.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from ..errors import ValidationError
from ..ir.core import Circuit, Operation
from ..ir.parameters import Expression

_QIR_1Q_MAP = {
    "h": "__quantum__qis__h__body",
    "x": "__quantum__qis__x__body",
    "y": "__quantum__qis__y__body",
    "z": "__quantum__qis__z__body",
    "s": "__quantum__qis__s__body",
    "sdg": "__quantum__qis__s__adj",
    "t": "__quantum__qis__t__body",
    "tdg": "__quantum__qis__t__adj",
    "sx": "__quantum__qis__sx__body",
    "reset": "__quantum__qis__reset__body",
}
_QIR_ROT_MAP = {
    "rx": "__quantum__qis__rx__body",
    "ry": "__quantum__qis__ry__body",
    "rz": "__quantum__qis__rz__body",
}
_QIR_2Q_MAP = {
    "cx": "__quantum__qis__cnot__body",
    "cz": "__quantum__qis__cz__body",
    "swap": "__quantum__qis__swap__body",
}


def _eval_double(param: float | Expression) -> str:
    if isinstance(param, Expression):
        if param.parameters:
            raise ValidationError("QIR export requires all circuit parameters to be bound.")
        val = float(param.evaluate({}))
    elif isinstance(param, bool):
        raise ValidationError(f"QIR parameter must be real numeric; got {type(param).__name__}.")
    else:
        val = float(param)
    if not math.isfinite(val):
        raise ValidationError(f"QIR parameter must be finite; got {val!r}.")
    return f"{val:.17e}"


def _qptr(idx: int) -> str:
    return f"%Qubit* inttoptr (i64 {idx} to %Qubit*)"


def _rptr(idx: int) -> str:
    return f"%Result* inttoptr (i64 {idx} to %Result*)"


def _requires_adaptive_profile(circuit: Circuit) -> bool:
    """Return True if exporting *circuit* to QIR requires the adaptive profile."""
    if circuit.has_runtime_control:
        return True
    seen_measure = False
    for _, op in circuit.walk_operations():
        name = op.name
        if name in ("if_else", "reset"):
            return True
        if name == "measure":
            seen_measure = True
        elif seen_measure and op.qubits and name not in ("measure", "barrier", "id"):
            return True
    return False


def export_qir(
    program: Any,
    *,
    profile: Literal["base", "adaptive"] = "base",
    entry_name: str = "main",
) -> str:
    """Emit canonical LLVM-IR (.ll) conforming to QIR Alliance Base or Adaptive Profile.

    Accepts an OpenQML Circuit or any convertible framework program (Qiskit, PennyLane,
    Cirq, OpenQASM 3). Uses static inttoptr addressing for %Qubit* and %Result*,
    deterministic declaration ordering, and LLVM SSA basic blocks for adaptive if_else.
    Extended gates (rxx, ryy, rzz, iswap, ccx, cswap, unitary, multi-controlled gates, etc.)
    are decomposed into the QIR native basis before emission; unsupported operations raise
    ValidationError explicitly.
    """
    from .universal_ir import _QIR_BASIS, _lower_operation, _preprocess_qasm3_extensions

    if isinstance(program, Circuit):
        circuit = program
    else:
        from .conversion import convert

        src_prog = program
        if isinstance(src_prog, str) and ("@" in src_prog or re.search(r"\becr\b", src_prog)):
            src_prog = _preprocess_qasm3_extensions(src_prog)
        circuit = convert(src_prog, target="ir").value

    if not isinstance(entry_name, str) or not re.fullmatch(
        r"[A-Za-z_.$][A-Za-z0-9_.$]*", entry_name
    ):
        raise ValidationError(f"entry_name must be a valid LLVM IR identifier; got {entry_name!r}.")
    if profile not in {"base", "adaptive"}:
        raise ValidationError("profile must be 'base' or 'adaptive'.")
    if profile == "base" and circuit.has_runtime_control:
        raise ValidationError(
            "Circuit contains classical control flow; use profile='adaptive' for QIR export."
        )

    lowered_ops: list[Operation] = []
    for op in circuit.operations:
        if op.kraus is not None:
            raise ValidationError(
                f"Operation {op.name!r} with Kraus operators is not supported in QIR export."
            )
        if op.condition is not None and op.name != "if_else":
            raise ValidationError(
                f"Classically conditioned operation {op.name!r} must be represented "
                f"as 'if_else' for QIR export."
            )
        if op.blocks and op.name != "if_else":
            raise ValidationError(
                f"Operation {op.name!r} with control blocks is not supported in QIR export."
            )
        l_ops, _ = _lower_operation(op, _QIR_BASIS)
        lowered_ops.extend(l_ops)

    decls: set[str] = set()
    body: list[str] = []
    label_counter = 0
    ssa_counter = 0
    measured_results: set[int] = set()
    referenced_results: set[int] = set()

    def _next_ssa() -> str:
        nonlocal ssa_counter
        ssa_counter += 1
        return f"%v{ssa_counter}"

    def _next_label(prefix: str) -> str:
        nonlocal label_counter
        label_counter += 1
        return f"{prefix}_{label_counter}"

    seen_measure = False

    def _emit_ops(ops: tuple[Operation, ...]) -> None:
        nonlocal seen_measure
        for op in ops:
            name = op.name
            if op.kraus is not None:
                raise ValidationError(
                    f"Operation {name!r} with Kraus operators is not supported in QIR export."
                )
            if op.condition is not None and name != "if_else":
                raise ValidationError(
                    f"Classically conditioned operation {name!r} must be represented "
                    f"as 'if_else' for QIR export."
                )
            if op.blocks and name != "if_else":
                raise ValidationError(
                    f"Operation {name!r} with control blocks is not supported in QIR export."
                )
            if profile == "base":
                if name == "reset":
                    raise ValidationError(
                        "Operation 'reset' is not supported in QIR base profile; "
                        "use profile='adaptive'."
                    )
                if seen_measure and (
                    name in _QIR_1Q_MAP
                    or name in _QIR_ROT_MAP
                    or name == "p"
                    or name in _QIR_2Q_MAP
                ):
                    raise ValidationError(
                        f"Quantum operation {name!r} after measurement is not supported in "
                        "QIR base profile; use profile='adaptive'."
                    )
            if name == "id":
                body.append("  ; id")
            elif name == "sx" and profile == "base":
                h_fn = _QIR_1Q_MAP["h"]
                s_fn = _QIR_1Q_MAP["s"]
                q_arg = _qptr(op.qubits[0])
                decls.add(f"declare void @{h_fn}(%Qubit*)")
                decls.add(f"declare void @{s_fn}(%Qubit*)")
                body.append(f"  call void @{h_fn}({q_arg})")
                body.append(f"  call void @{s_fn}({q_arg})")
                body.append(f"  call void @{h_fn}({q_arg})")
            elif name in _QIR_1Q_MAP:
                fn = _QIR_1Q_MAP[name]
                decls.add(f"declare void @{fn}(%Qubit*)")
                body.append(f"  call void @{fn}({_qptr(op.qubits[0])})")
            elif name in _QIR_ROT_MAP:
                fn = _QIR_ROT_MAP[name]
                decls.add(f"declare void @{fn}(double, %Qubit*)")
                ang = _eval_double(op.params[0])
                body.append(f"  call void @{fn}(double {ang}, {_qptr(op.qubits[0])})")
            elif name == "p":
                fn = _QIR_ROT_MAP["rz"]
                decls.add(f"declare void @{fn}(double, %Qubit*)")
                ang = _eval_double(op.params[0])
                body.append(f"  call void @{fn}(double {ang}, {_qptr(op.qubits[0])})")
            elif name in _QIR_2Q_MAP:
                fn = _QIR_2Q_MAP[name]
                decls.add(f"declare void @{fn}(%Qubit*, %Qubit*)")
                body.append(f"  call void @{fn}({_qptr(op.qubits[0])}, {_qptr(op.qubits[1])})")
            elif name == "measure":
                seen_measure = True
                decls.add("declare void @__quantum__qis__mz__body(%Qubit*, %Result*)")
                cbit = (
                    op.clbits[0]
                    if op.clbits
                    else ((max(measured_results) + 1) if measured_results else 0)
                )
                measured_results.add(cbit)
                referenced_results.add(cbit)
                body.append(
                    f"  call void @__quantum__qis__mz__body({_qptr(op.qubits[0])}, {_rptr(cbit)})"
                )
            elif name == "barrier":
                body.append("  ; barrier")
            elif name == "if_else":
                if profile != "adaptive":
                    raise ValidationError("if_else requires profile='adaptive'.")
                if op.condition is None or not op.condition.bits:
                    raise ValidationError("if_else operation requires a valid classical condition.")
                decls.add("declare i1 @__quantum__rt__read_result(%Result*)")
                bits = op.condition.bits
                target_val = int(op.condition.value)
                then_lbl = _next_label("then")
                else_lbl = _next_label("else")
                merge_lbl = _next_label("merge")
                # Evaluate exact multi-bit equality: AND_k (read_result(bits[k]) == ((target_val >>
                # k) & 1))
                cond_vars = []
                for bit_idx, cbit in enumerate(bits):
                    referenced_results.add(cbit)
                    raw_v = _next_ssa()
                    body.append(f"  {raw_v} = call i1 @__quantum__rt__read_result({_rptr(cbit)})")
                    expected_bit = (target_val >> bit_idx) & 1
                    if expected_bit == 1:
                        cond_vars.append(raw_v)
                    else:
                        eq_v = _next_ssa()
                        body.append(f"  {eq_v} = xor i1 {raw_v}, true")
                        cond_vars.append(eq_v)
                final_cond = cond_vars[0]
                for cv in cond_vars[1:]:
                    and_v = _next_ssa()
                    body.append(f"  {and_v} = and i1 {final_cond}, {cv}")
                    final_cond = and_v
                body.append(f"  br i1 {final_cond}, label %{then_lbl}, label %{else_lbl}")
                body.append(f"{then_lbl}:")
                if len(op.blocks) >= 1:
                    _emit_ops(op.blocks[0].operations)
                body.append(f"  br label %{merge_lbl}")
                body.append(f"{else_lbl}:")
                if len(op.blocks) >= 2:
                    _emit_ops(op.blocks[1].operations)
                body.append(f"  br label %{merge_lbl}")
                body.append(f"{merge_lbl}:")
            else:
                raise ValidationError(
                    f"Operation {name!r} is not supported in QIR {profile} profile export."
                )

    _emit_ops(tuple(lowered_ops))

    recorded_results = sorted(measured_results)
    required_num_results = (max(referenced_results) + 1) if referenced_results else 0

    # Record outputs per QIR Base/Adaptive specification
    if recorded_results:
        decls.add("declare void @__quantum__rt__tuple_record_output(i64, i8*)")
        decls.add("declare void @__quantum__rt__result_record_output(%Result*, i8*)")
        body.append(
            "  call void @__quantum__rt__tuple_record_output("
            f"i64 {len(recorded_results)}, i8* null)"
        )
        for r in recorded_results:
            body.append(f"  call void @__quantum__rt__result_record_output({_rptr(r)}, i8* null)")
    body.append("  ret void")

    profile_attr = "base_profile" if profile == "base" else "adaptive_profile"
    lines = [
        "; ModuleID = 'openqml_qir'",
        "%Qubit = type opaque",
        "%Result = type opaque",
        "",
        f"define void @{entry_name}() #0 {{",
        "entry:",
        *body,
        "}",
        "",
        *sorted(decls),
        "",
        (
            f'attributes #0 = {{ "entry_point" "output_labeling_schema"="schema_id" '
            f'"qir_profiles"="{profile_attr}" "required_num_qubits"="{circuit.num_qubits}" '
            f'"required_num_results"="{required_num_results}" }}'
        ),
        "",
    ]
    return "\n".join(lines)


__all__ = ["export_qir"]
