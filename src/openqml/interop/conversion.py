"""Explicit import -> IR -> export with diagnostics and no silent lossy mode."""

import json
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from ..errors import (
    ConversionError,
    Diagnostic,
    MissingDependencyError,
    ValidationError,
    _require_instance,
    _require_mapping,
    conversion_error,
)
from ..ir._serialization import resolve_operation_limit, resolve_serialization_limit
from ..ir._traversal import operation_path, run_frames
from ..ir.compiler import _check_circuit_limits, _operation_location
from ..ir.core import CHANNEL_GATES, UNITARY_GATES, Circuit, _require_circuit, integer
from ._qasm import _QASM_KEYWORDS
from .frontends import BUILTIN_FORMATS, get_adapter, import_native, list_formats

FORMATS = BUILTIN_FORMATS
_BUILTIN_FORMAT_SET = frozenset(BUILTIN_FORMATS)
_ALIASES = {"qasm2": "openqasm2", "qasm3": "openqasm3", "openqml": "ir"}
_QASM_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
# stdgates.inc shares the global namespace with input declarations. Include the
# QASM 3.0 names and documented QASM-2 compatibility aliases used by SDK parsers.
_QASM_RESERVED = (
    set(_QASM_KEYWORDS)
    | {"q", "c"}
    | set(
        "p x y z h s sdg t tdg sx rx ry rz cx cy cz cp crx cry crz ch swap ccx cswap "
        "cu CX phase cphase id u1 u2 u3 U sin cos tan exp log sqrt".split()
    )
)
_QASM_RESERVED_FROZEN = frozenset(_QASM_RESERVED)

_OPTIMIZATION_OPTIONS = frozenset(
    (
        "max_operations",
        "max_depth",
        "max_passes",
        "pauli_fusion",
        "max_pauli_work",
        "phase_folding",
        "max_phase_work",
    )
)
_EXTERNAL_CONTEXT_OPTIONS = frozenset(
    ("noise_model", "backend", "calibrations", "execution_context", "hardware_options")
)
_JSON_IMPORT_OPTIONS = frozenset(
    (
        "max_source_bytes",
        "max_operations",
        "max_depth",
        "max_matrix_qubits",
        "max_matrix_entries",
        "max_register_bits",
    )
)
_QASM_IMPORT_OPTIONS = frozenset(
    (
        "max_source_bytes",
        "max_operations",
        "max_register_bits",
        "max_depth",
        "include_paths",
        "max_matrix_qubits",
        "max_include_depth",
    )
)
_QASM_RETRYABLE_CODES = frozenset(
    (
        "UNSUPPORTED_STATEMENT",
        "SYNTAX",
        "ANGLE_EXPRESSION",
        "QASM2_U_PHASE_CONVENTION",
        "REGISTER_REFERENCE",
    )
)
_QASM_BUILTIN_SKIP_OPTIONS = frozenset(("include_paths", "max_matrix_qubits", "max_include_depth"))
_QASM_PARSERS = frozenset(("auto", "builtin", "qiskit"))
_SDK_TARGETS = frozenset(("qiskit", "cirq", "pennylane"))
_STATIC_FLATTEN_TARGETS = frozenset(("openqasm2", "pennylane"))
_QASM_TARGETS = frozenset(("openqasm2", "openqasm3"))
_DIAG_NO_OP_TARGETS = frozenset(("ir", "json"))
_LOOP_OPS = frozenset(("while_loop", "break_loop", "continue_loop"))
_LOOP_UNSUPPORTED_TARGETS = frozenset(("cirq", "openqasm2", "pennylane"))
_DIAG_INTERESTING_OPS = {
    "ir": frozenset(),
    "json": frozenset(),
    "qiskit": frozenset(("index_error",)) | CHANNEL_GATES,
    "pennylane": frozenset(
        (
            "index_error",
            "classical_set",
            "while_loop",
            "break_loop",
            "continue_loop",
            "if_else",
            "barrier",
            "measure",
        )
    )
    | CHANNEL_GATES,
    "cirq": frozenset(
        (
            "index_error",
            "classical_set",
            "while_loop",
            "break_loop",
            "continue_loop",
            "if_else",
            "barrier",
            "measure",
        )
    )
    | CHANNEL_GATES,
    "openqasm2": frozenset(
        (
            "index_error",
            "classical_set",
            "while_loop",
            "break_loop",
            "continue_loop",
            "if_else",
        )
    )
    | CHANNEL_GATES,
    "openqasm3": frozenset(("index_error", "if_else", "while_loop")) | CHANNEL_GATES,
}


def _format(value):
    _require_instance(value, str, "format")
    value = _ALIASES.get(value, value)
    if value in _BUILTIN_FORMAT_SET:
        return value
    formats = list_formats()
    if value not in formats:
        shown = repr(value[:80]) + ("..." if len(value) > 80 else "")
        raise conversion_error(
            "UNKNOWN_FORMAT",
            f"Unsupported format {shown}. Supported formats: {', '.join(formats)}.",
        )
    return value


def _has_raw_constants(circuit: Circuit) -> bool:
    if circuit.global_phase._raw_constants:
        return True
    stack = [circuit.operations]
    while stack:
        for op in stack.pop():
            for value in op.params:
                if value._raw_constants:
                    return True
            if op.blocks:
                for block in op.blocks:
                    if block.global_phase._raw_constants:
                        return True
                    stack.append(block.operations)
    return False


def _bound_for_export(circuit: Circuit, bindings) -> Circuit:
    _require_circuit(circuit)
    if bindings is not None:
        return circuit.bind(bindings)
    if _has_raw_constants(circuit):
        return circuit.bind({}, partial=True)
    return circuit


def _qasm_output_diagnostics(
    circuit, target, max_output_statements, max_output_bytes, *, collect=False
):
    if target in _QASM_TARGETS:
        from .adapters.openqasm import _emit_qasm

        try:
            output = _emit_qasm(
                circuit,
                int(target[-1]),
                max_output_statements=max_output_statements,
                max_output_bytes=max_output_bytes,
                collect=collect,
            )
            return (), output
        except ConversionError as exc:
            return exc.diagnostics, None
    return (), None


def _diagnose_operations(circuit: Circuit, target: str, diagnostics: list[Diagnostic]) -> None:
    if target in _DIAG_NO_OP_TARGETS:
        return
    interesting = _DIAG_INTERESTING_OPS[target]
    is_qasm = target in _QASM_TARGETS
    is_sdk = target in _SDK_TARGETS
    is_cirq = target == "cirq"
    is_pennylane = target == "pennylane"
    blocks_loops = target in _LOOP_UNSUPPORTED_TARGETS
    blocks_if_else = target in _STATIC_FLATTEN_TARGETS
    channel_gates = CHANNEL_GATES
    loop_ops = _LOOP_OPS

    repeat_forms = {}
    if is_cirq and circuit.has_runtime_control:
        from .adapters._cirq_loops import repeat_forms as cirq_repeats

        repeat_forms = cirq_repeats(circuit)

    written_bits: set[int] = set()
    max_written = -1
    append = diagnostics.append

    def _visit(ops, prefix, top_index):
        nonlocal max_written
        for idx, op in enumerate(ops):
            name = op.name
            if name in interesting:
                loc = None

                def _loc(idx=idx):
                    nonlocal loc
                    if loc is None:
                        loc = (
                            f"operations[{idx}]"
                            if prefix is None
                            else _operation_location(operation_path(prefix, idx))
                        )
                    return loc

                if name == "index_error":
                    append(
                        Diagnostic(
                            "RUNTIME_INDEX_CHECK_UNSUPPORTED",
                            f"{target} cannot carry the runtime invalid-index error.",
                            _loc(),
                        )
                    )
                elif name == "classical_set":
                    append(
                        Diagnostic(
                            "CLASSICAL_STORE_UNSUPPORTED",
                            f"{target} cannot preserve runtime classical assignments.",
                            _loc(),
                        )
                    )
                elif name in channel_gates:
                    if is_qasm:
                        append(
                            Diagnostic(
                                "CHANNEL_UNSUPPORTED",
                                "OpenQASM cannot preserve this quantum channel.",
                                _loc(),
                            )
                        )
                    elif is_sdk and any(p.parameters for p in op.params):
                        append(
                            Diagnostic(
                                "UNBOUND_CHANNEL",
                                "Bind channel probabilities before native export.",
                                _loc(),
                            )
                        )
                elif name in loop_ops:
                    cur_top = idx if top_index is None else top_index
                    if blocks_loops and cur_top not in repeat_forms:
                        append(
                            Diagnostic(
                                "CONTROL_FLOW_UNSUPPORTED",
                                f"{target} cannot encode runtime loops.",
                                _loc(),
                            )
                        )
                elif name == "if_else":
                    if blocks_if_else or (is_cirq and any(b.has_measurements for b in op.blocks)):
                        append(
                            Diagnostic(
                                "CONTROL_FLOW_UNSUPPORTED",
                                f"{target} cannot preserve this atomic if/else block"
                                + (" containing measurements." if is_cirq else "."),
                                _loc(),
                            )
                        )
                elif name == "barrier":
                    append(
                        Diagnostic(
                            "BARRIER_UNSUPPORTED",
                            f"{target} cannot preserve this scheduling barrier.",
                            _loc(),
                        )
                    )
                elif name == "measure":
                    if is_pennylane:
                        append(
                            Diagnostic(
                                "MEASUREMENT_UNSUPPORTED",
                                "A classical bit write cannot be represented by an "
                                "operation-only tape.",
                                _loc(),
                            )
                        )
                    elif is_cirq:
                        target_bit = op.clbits[0]
                        if target_bit in written_bits:
                            append(
                                Diagnostic(
                                    "REPEATED_MEASUREMENT_KEY",
                                    "Repeated bit writes would change Cirq measurement record "
                                    "semantics.",
                                    _loc(),
                                )
                            )
                        else:
                            written_bits.add(target_bit)
                            if target_bit > max_written:
                                max_written = target_bit
            if op.blocks:
                cur_top = idx if top_index is None else top_index
                for bi, blk in enumerate(op.blocks):
                    yield (blk.operations, (prefix, idx, bi), cur_top)

    run_frames(_visit, circuit.operations, None, None)

    if is_cirq and circuit.num_clbits != (max_written + 1 if written_bits else 0):
        append(
            Diagnostic(
                "CLASSICAL_REGISTER_UNSUPPORTED",
                "Cirq cannot preserve unused trailing classical register bits.",
            )
        )


def _diagnose_checked(
    circuit: Circuit,
    target: str,
    *,
    max_operations=None,
    max_depth=None,
    max_output_statements=None,
    max_output_bytes=None,
    already_checked_limits=False,
    already_bound=False,
    already_flattened=False,
    check_qasm_output=True,
    collect_json=False,
):
    max_operations = resolve_operation_limit(max_operations)
    max_output_statements = (
        resolve_operation_limit()
        if max_output_statements is None
        else integer(max_output_statements, "max_output_statements", 1)
    )
    max_output_bytes = (
        resolve_serialization_limit()
        if max_output_bytes is None
        else integer(max_output_bytes, "max_output_bytes", 1)
    )
    if not already_checked_limits:
        try:
            _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
            if circuit.has_runtime_control:
                from ..ir._control import validate_loop_scope

                validate_loop_scope(circuit)
        except ConversionError as exc:
            return exc.diagnostics, None

    if not already_bound:
        circuit = _bound_for_export(circuit, None)
    if not already_flattened and target in _STATIC_FLATTEN_TARGETS:
        from ..ir._control import flatten_static_control

        circuit = flatten_static_control(circuit)
    if target not in _BUILTIN_FORMAT_SET:
        adapter = get_adapter(target)
        diagnostics = () if adapter.diagnose is None else tuple(adapter.diagnose(circuit))
        if any(not isinstance(item, Diagnostic) for item in diagnostics):
            raise ValidationError("Adapter diagnostics must contain Diagnostic objects.")
        return diagnostics, None

    diagnostics: list[Diagnostic] = []
    collected_json = None
    if target == "json":
        from ..ir._serialization import bounded_circuit_json

        try:
            collected_json = bounded_circuit_json(circuit, max_output_bytes, collect=collect_json)
        except ValidationError as exc:
            diagnostics.append(
                Diagnostic(
                    "EXPRESSION_LIMIT" if "expression" in str(exc).lower() else "JSON_EXPORT_LIMIT",
                    str(exc),
                )
            )
    elif target == "openqasm2":
        if circuit.parameters:
            diagnostics.append(
                Diagnostic(
                    "UNBOUND_PARAMETER",
                    "OpenQASM 2 requires bound angles.",
                    hint="Bind circuit.parameters before exporting.",
                )
            )
        if circuit.global_phase.parameters or circuit.global_phase.constant:
            diagnostics.append(
                Diagnostic(
                    "GLOBAL_PHASE_UNSUPPORTED",
                    "OpenQASM 2 cannot preserve an explicit global phase.",
                    "global_phase",
                    hint="Use OpenQASM 3 or a framework export.",
                )
            )
    elif target == "openqasm3":
        reserved = _QASM_RESERVED_FROZEN
        ident_fullmatch = _QASM_IDENT_RE.fullmatch
        for name in circuit.parameters:
            if name in reserved or not ident_fullmatch(name):
                diagnostics.append(
                    Diagnostic(
                        "RESERVED_IDENTIFIER",
                        f"Parameter {name!r} conflicts with an OpenQASM identifier.",
                        "parameters",
                        hint="Rename the parameter before exporting.",
                    )
                )
    elif target == "pennylane":
        if circuit.parameters:
            diagnostics.append(
                Diagnostic(
                    "UNBOUND_PARAMETER",
                    "PennyLane tape export requires bound angles.",
                    hint="Supply bindings.",
                )
            )
        if circuit.num_clbits:
            diagnostics.append(
                Diagnostic(
                    "CLASSICAL_REGISTER_UNSUPPORTED",
                    "Operation-only PennyLane tapes cannot preserve classical bit registers.",
                )
            )

    _diagnose_operations(circuit, target, diagnostics)

    if check_qasm_output and target in _QASM_TARGETS:
        qasm_diags, _ = _qasm_output_diagnostics(
            circuit, target, max_output_statements, max_output_bytes, collect=False
        )
        return tuple(diagnostics) + qasm_diags, collected_json
    return tuple(diagnostics), collected_json


def _scan_basis_and_notes(circuit: Circuit, target: str, cirq_basis, qasm_basis):
    """Single-pass pre-order scan for basis lowering and matrix synthesis notes."""
    unitary_gates = UNITARY_GATES
    if target == "cirq":
        basis = cirq_basis
        decomp_notes: list[Diagnostic] = []

        def _visit_cirq(ops, prefix):
            for idx, op in enumerate(ops):
                name = op.name
                if name not in basis and name in unitary_gates:
                    loc = (
                        f"operations[{idx}]"
                        if prefix is None
                        else _operation_location(operation_path(prefix, idx))
                    )
                    decomp_notes.append(
                        Diagnostic(
                            "EXACT_GATE_DECOMPOSITION",
                            f"{name} is lowered to the target basis with full phase.",
                            loc,
                            severity="info",
                        )
                    )
                if op.blocks:
                    for bi, blk in enumerate(op.blocks):
                        yield (blk.operations, (prefix, idx, bi))

        run_frames(_visit_cirq, circuit.operations, None)
        return basis, tuple(decomp_notes), (), bool(decomp_notes)

    if target in _QASM_TARGETS:
        entries: list[tuple[str, str, bool]] = []
        has_multi_unitary = False

        def _visit_qasm(ops, prefix):
            nonlocal has_multi_unitary
            for idx, op in enumerate(ops):
                name = op.name
                if name not in qasm_basis and name in unitary_gates:
                    loc = (
                        f"operations[{idx}]"
                        if prefix is None
                        else _operation_location(operation_path(prefix, idx))
                    )
                    is_multi = name == "unitary" and len(op.qubits) > 1
                    if is_multi:
                        has_multi_unitary = True
                    entries.append((name, loc, is_multi))
                if op.blocks:
                    for bi, blk in enumerate(op.blocks):
                        yield (blk.operations, (prefix, idx, bi))

        run_frames(_visit_qasm, circuit.operations, None)
        if not entries:
            return qasm_basis, (), (), False
        if has_multi_unitary:
            basis = qasm_basis | {"unitary"}
            decomp_notes_t = tuple(
                Diagnostic(
                    "EXACT_GATE_DECOMPOSITION",
                    f"{name} is lowered to the target basis with full phase.",
                    loc,
                    severity="info",
                )
                for name, loc, _ in entries
                if name != "unitary"
            )
            matrix_notes_t = tuple(
                Diagnostic(
                    "MATRIX_SYNTHESIS_REQUIRED",
                    "Matrix synthesis uses Qiskit at export; final gate count and phase are "
                    "deferred.",
                    loc,
                    severity="info",
                    hint='Install matrix synthesis with: python -m pip install "openqml[qiskit]".',
                )
                for name, loc, _ in entries
                if name == "unitary"
            )
            return basis, decomp_notes_t, matrix_notes_t, bool(decomp_notes_t)
        decomp_notes_t = tuple(
            Diagnostic(
                "EXACT_GATE_DECOMPOSITION",
                f"{name} is lowered to the target basis with full phase.",
                loc,
                severity="info",
            )
            for name, loc, _ in entries
        )
        return qasm_basis, decomp_notes_t, (), True

    return None, (), (), False


def diagnose(
    circuit: Circuit,
    target: str,
    *,
    max_operations=None,
    max_depth=None,
    max_output_statements=None,
    max_output_bytes=None,
) -> tuple[Diagnostic, ...]:
    """Check representability without importing any optional framework."""
    _require_circuit(circuit)
    target = _format(target)
    if max_depth is None and target in _SDK_TARGETS:
        max_depth = 64
    diagnostics, _ = _diagnose_checked(
        circuit,
        target,
        max_operations=max_operations,
        max_depth=max_depth,
        max_output_statements=max_output_statements,
        max_output_bytes=max_output_bytes,
        already_checked_limits=False,
        already_bound=False,
        already_flattened=False,
        check_qasm_output=True,
        collect_json=False,
    )
    return diagnostics


@dataclass(frozen=True)
class ConversionResult:
    value: Any
    circuit: Circuit
    source_format: str
    target_format: str
    diagnostics: tuple[Diagnostic, ...] = ()
    parameter_map: dict[str, str] = field(default_factory=dict)
    optimization: Any = None


@dataclass(frozen=True)
class ConversionPlan:
    """Prepared IR and representability report without loading the target SDK.

    Import, binding and optimization errors still raise immediately. Target
    incompatibilities remain in diagnostics until export() is requested.
    OpenQASM 2 checks matrix synthesis before confirming phase compatibility.
    """

    circuit: Circuit
    source_format: str
    target_format: str
    diagnostics: tuple[Diagnostic, ...] = ()
    parameter_map: dict[str, str] = field(default_factory=dict)
    optimization: Any = None
    prepared_circuit: Circuit | None = field(default=None, repr=False)
    max_operations: int = field(default_factory=resolve_operation_limit)
    max_depth: int | None = None
    max_output_statements: int = field(default_factory=resolve_operation_limit)
    max_output_bytes: int = field(default_factory=resolve_serialization_limit)
    portable: bool = False

    def __post_init__(self):
        if self.max_depth is None and not self.portable and self.target_format in _SDK_TARGETS:
            object.__setattr__(self, "max_depth", 64)

    @property
    def preparation_complete(self):
        """False when an error or deferred SDK synthesis prevents final resource estimates."""
        return self.compatible and not any(
            d.code == "MATRIX_SYNTHESIS_REQUIRED" for d in self.diagnostics
        )

    @property
    def required_extras(self):
        """Installation extras needed to export, independent of current availability."""
        return self.required_integrations

    @property
    def required_integrations(self):
        """Integrations used at export, without importing or probing their packages."""
        if self.portable:
            return ()
        extras = {self.target_format} if self.target_format in _SDK_TARGETS else set()
        if any(d.code == "MATRIX_SYNTHESIS_REQUIRED" for d in self.diagnostics):
            extras.add("qiskit")
        return tuple(sorted(extras))

    @property
    def compatible(self):
        return not any(d.severity == "error" for d in self.diagnostics)

    @property
    def semantic_scope(self):
        """A compatible plan covers circuit IR, not its surrounding Python runtime."""
        return {
            "unit": "circuit",
            "python_program": (
                "declared_circuit_boundary" if self.source_format == "python" else "not_converted"
            ),
            "dynamic_control": "portable_IR_runtime"
            if self.portable
            else "representable_IR_subset_only",
            "custom_instructions": "supported_definition_matrix_or_adapter_required",
            "noise": "explicit_supported_IR_channels_only",
            "external_backend_configuration": "not_preserved",
            "hardware_calibrations": "not_preserved",
            "numerical_verification": "not_run_by_planning",
        }

    def raise_for_errors(self):
        if not self.compatible:
            raise ConversionError(self.diagnostics)

    def to_dict(self):
        from ..ir.compiler import circuit_stats

        resources = asdict(circuit_stats(self.circuit))
        if not self.preparation_complete:
            prepared_resources = None
        elif self.prepared_circuit is None or self.prepared_circuit is self.circuit:
            prepared_resources = dict(resources)
        else:
            prepared_resources = asdict(circuit_stats(self.prepared_circuit))
        return {
            "schema": "openqml.conversion_plan",
            "version": 1,
            "source_format": self.source_format,
            "target_format": self.target_format,
            "portable": self.portable,
            "compatible": self.compatible,
            "semantic_scope": self.semantic_scope,
            "preparation_complete": self.preparation_complete,
            "required_extras": list(self.required_extras),
            "required_integrations": list(self.required_integrations),
            "parameters": list(self.circuit.parameters),
            "parameter_map": dict(self.parameter_map),
            "resources": resources,
            "prepared_resources": prepared_resources,
            "limits": {
                "max_operations": self.max_operations,
                "max_depth": self.max_depth,
                "max_output_statements": self.max_output_statements,
                "max_output_bytes": self.max_output_bytes,
            },
            "diagnostics": [
                {
                    "code": d.code,
                    "message": d.message,
                    "location": d.location,
                    "severity": d.severity,
                    "hint": d.hint,
                }
                for d in self.diagnostics
            ],
        }

    def to_json(self, *, indent=2):
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def verify(
        self,
        bindings=None,
        *,
        atol=1e-10,
        rtol=1e-10,
        max_qubits=None,
        max_memory_mb=64,
        max_work=10_000_000,
        max_branches=None,
        basis_chunk_size=16,
        source_options=None,
        mode="roundtrip",
    ):
        """Numerically check export/reimport over a complete quantum input basis.

        Unitary checks retain phase. Effectful checks retain final classical
        storage and compare linear maps on every matrix unit, with classical
        input zero. This checks the adapters at one binding through the IR
        simulator; it is not a target-runtime test or an all-parameter proof.
        Basis chunks, work, width and branch counts are explicitly bounded.
        mode='native' executes the exported SDK artifact without reimporting it.
        It supports unitary circuits and channels/reset without recorded
        measurement or feedback. OpenQASM uses Qiskit's official frontend.
        """
        from .verification import _verify_conversion

        return _verify_conversion(
            self,
            bindings,
            atol=atol,
            rtol=rtol,
            max_qubits=max_qubits,
            max_memory_mb=max_memory_mb,
            max_work=max_work,
            max_branches=max_branches,
            basis_chunk_size=basis_chunk_size,
            source_options=source_options,
            mode=mode,
        )

    def certify(
        self,
        *,
        phase_sensitive=True,
        max_terms=100_000,
        max_work=2_000_000,
        max_component_qubits=None,
        max_coefficient_bits=None,
        max_memory_mb=None,
        source_options=None,
    ):
        """Export with an exact algebraic certificate within the selected proof budget.

        This checks the adapter's imported artifact semantics. Native runtime
        differential verification remains a separate ``verify(mode='native')``
        check at selected bindings.
        """
        from .semantics import _certify_plan

        return _certify_plan(
            self,
            phase_sensitive=phase_sensitive,
            max_terms=max_terms,
            max_work=max_work,
            max_component_qubits=max_component_qubits,
            max_coefficient_bits=max_coefficient_bits,
            max_memory_mb=max_memory_mb,
            source_options=source_options,
        )

    def _bind_impl(self, bindings, *, partial=False, collect_output=False):
        _require_mapping(bindings)
        if type(partial) is not bool:
            raise ValidationError("partial must be a boolean.")
        bound = self.circuit.bind(bindings, partial=partial)
        if self.portable or not self.compatible:
            plan = _plan_conversion(
                bound,
                target=self.target_format,
                max_operations=self.max_operations,
                max_depth=self.max_depth,
                max_output_statements=self.max_output_statements,
                max_output_bytes=self.max_output_bytes,
                portable=self.portable,
                _collect_output=collect_output,
            )
            cached = getattr(plan, "_cached_output", None)
            qasm_ready = getattr(plan, "_qasm_ready", False)
            from_plan = getattr(plan, "_from_plan", False)
            out = replace(plan, source_format=self.source_format, optimization=self.optimization)
            if from_plan:
                object.__setattr__(out, "_from_plan", True)
            if qasm_ready:
                object.__setattr__(out, "_qasm_ready", True)
            if cached is not None:
                object.__setattr__(out, "_cached_output", cached)
            return out

        prepared = self.prepared_circuit if self.prepared_circuit is not None else self.circuit
        if prepared is self.circuit and not self.parameter_map:
            prepared = bound
        else:
            prepared_params = set(prepared.parameters)
            if self.parameter_map:
                param_map_get = self.parameter_map.get
                filtered = {
                    alias: v
                    for k, v in bindings.items()
                    if (alias := param_map_get(k, k)) in prepared_params
                }
            else:
                filtered = {k: v for k, v in bindings.items() if k in prepared_params}
            prepared = prepared.bind(filtered, partial=partial)

        from_plan = getattr(self, "_from_plan", False)
        qasm_ready = getattr(self, "_qasm_ready", False)
        is_qasm = self.target_format in _QASM_TARGETS
        collect_qasm = collect_output and is_qasm and qasm_ready
        collect_json = collect_output and self.target_format == "json"

        diagnostics, collected_output = _diagnose_checked(
            prepared,
            self.target_format,
            max_operations=self.max_operations,
            max_depth=self.max_depth,
            max_output_statements=self.max_output_statements,
            max_output_bytes=self.max_output_bytes,
            already_checked_limits=False,
            already_bound=from_plan,
            already_flattened=from_plan and self.target_format in _STATIC_FLATTEN_TARGETS,
            check_qasm_output=not collect_qasm,
            collect_json=collect_json,
        )
        if collect_qasm:
            qasm_diags, qasm_text = _qasm_output_diagnostics(
                prepared,
                self.target_format,
                self.max_output_statements,
                self.max_output_bytes,
                collect=not any(d.severity == "error" for d in diagnostics),
            )
            diagnostics = diagnostics + qasm_diags
            if qasm_text is not None:
                collected_output = qasm_text

        if self.parameter_map:
            remaining = set(bound.parameters)
            parameter_map = {
                name: alias for name, alias in self.parameter_map.items() if name in remaining
            }
        else:
            parameter_map = {}
        notes = tuple(
            d for d in self.diagnostics if d.severity == "info" and d.code != "PARAMETER_RENAMED"
        )
        result = replace(
            self,
            circuit=bound,
            prepared_circuit=prepared,
            parameter_map=parameter_map,
            diagnostics=diagnostics + notes + _parameter_notes(parameter_map),
        )
        if from_plan:
            object.__setattr__(result, "_from_plan", True)
        if qasm_ready and result.preparation_complete:
            object.__setattr__(result, "_qasm_ready", True)
        if collected_output is not None and result.compatible:
            object.__setattr__(result, "_cached_output", collected_output)
        return result

    def bind(self, bindings, *, partial=False):
        """Bind source parameter names while reusing compatible target preparation.

        A target requiring concrete angles is prepared after binding. Compatible
        symbolic targets reuse their lowered topology and parameter aliases.
        Every bound artifact receives a fresh representability check.
        """
        return self._bind_impl(bindings, partial=partial, collect_output=False)

    def iter_exports(self, binding_sets, *, max_bindings=1024):
        """Stream checked parameter-sweep exports after importing the source once.

        Rows use the source's parameter names. Outputs follow input order and
        are independent SDK artifacts. max_bindings bounds exported rows.
        """
        maximum = integer(max_bindings, "max_bindings", 1)
        if isinstance(binding_sets, (dict, str, bytes)):
            raise ValidationError("Provide an iterable of parameter-binding mappings.")
        try:
            iterator = iter(binding_sets)
        except TypeError as exc:
            raise ValidationError("Provide an iterable of parameter-binding mappings.") from exc
        for index, bindings in enumerate(iterator):
            if index >= maximum:
                from ..errors import ResourceError

                raise ResourceError("Parameter sweep exceeds max_bindings.")
            yield self._bind_impl(bindings, collect_output=True).export()

    def export_many(self, binding_sets, *, max_bindings=1024):
        """Collect a bounded sweep; use iter_exports to keep one artifact in memory."""
        return tuple(self.iter_exports(binding_sets, max_bindings=max_bindings))

    def export(self):
        """Export exactly this plan, refusing every reported incompatibility."""
        self.raise_for_errors()
        cached_output = getattr(self, "_cached_output", None)
        if cached_output is not None:
            return ConversionResult(
                cached_output,
                self.circuit,
                self.source_format,
                self.target_format,
                self.diagnostics,
                dict(self.parameter_map),
                self.optimization,
            )
        circuit = self.prepared_circuit if self.prepared_circuit is not None else self.circuit
        if self.portable:
            from .portable import PortableProgram

            value = PortableProgram(circuit, self.target_format)
        elif self.target_format == "ir":
            value = circuit
        elif self.target_format == "json":
            value = circuit.to_json(max_bytes=self.max_output_bytes)
        elif self.target_format in _QASM_TARGETS:
            if (
                getattr(self, "_qasm_ready", False)
                and self.prepared_circuit is not None
                and self.preparation_complete
            ):
                from .adapters.openqasm import _emit_qasm

                value = _emit_qasm(
                    circuit,
                    int(self.target_format[-1]),
                    max_output_statements=self.max_output_statements,
                    max_output_bytes=self.max_output_bytes,
                    collect=True,
                )
            else:
                from .adapters.openqasm import to_openqasm

                value = to_openqasm(
                    circuit,
                    version=int(self.target_format[-1]),
                    max_operations=self.max_operations,
                    max_depth=self.max_depth,
                    max_output_statements=self.max_output_statements,
                    max_output_bytes=self.max_output_bytes,
                )
        elif self.target_format in {"cirq", "pennylane"}:
            value = get_adapter(self.target_format).exporter(
                circuit, max_operations=self.max_operations, max_depth=self.max_depth
            )
        else:
            value = get_adapter(self.target_format).exporter(circuit)
        return ConversionResult(
            value,
            self.circuit,
            self.source_format,
            self.target_format,
            self.diagnostics,
            dict(self.parameter_map),
            self.optimization,
        )


def _parameter_notes(parameter_map):
    if not parameter_map:
        return ()
    return tuple(
        Diagnostic(
            "PARAMETER_RENAMED",
            f"{name!r} is represented by {alias!r}.",
            "parameters",
            severity="info",
        )
        for name, alias in parameter_map.items()
    )


def _roundtrip_options(plan, source_options):
    options = (
        {} if source_options is None else dict(_require_mapping(source_options, "source_options"))
    )
    if plan.target_format in _QASM_TARGETS:
        options.setdefault("max_source_bytes", plan.max_output_bytes)
    elif plan.target_format == "json" and "max_bytes" not in options:
        options.setdefault("max_source_bytes", plan.max_output_bytes)
    return options


def _plan_conversion(
    value,
    *,
    source: str | None = None,
    target: str,
    bindings=None,
    source_options=None,
    optimize=False,
    optimization_options=None,
    max_operations=None,
    max_depth=None,
    max_output_statements=None,
    max_output_bytes=None,
    portable=False,
    _collect_output=False,
) -> ConversionPlan:
    from .portable import _TARGETS, PortableProgram
    from .program import QuantumProgram, detect_framework

    max_operations = resolve_operation_limit(max_operations)
    if max_depth is not None:
        max_depth = integer(max_depth, "max_depth")
    max_output_statements = (
        resolve_operation_limit()
        if max_output_statements is None
        else integer(max_output_statements, "max_output_statements", 1)
    )
    max_output_bytes = (
        resolve_serialization_limit()
        if max_output_bytes is None
        else integer(max_output_bytes, "max_output_bytes", 1)
    )
    if type(optimize) is not bool:
        raise ValidationError("optimize must be a boolean.")
    if type(portable) is not bool:
        raise ValidationError("portable must be a boolean.")
    try:
        optimization_options = {} if optimization_options is None else dict(optimization_options)
    except (TypeError, ValueError) as exc:
        raise ValidationError("optimization_options must be a mapping of pass settings.") from exc
    if optimization_options and not optimize:
        raise ValidationError("optimization_options requires optimize=True.")
    if optimization_options and set(optimization_options) - _OPTIMIZATION_OPTIONS:
        raise ValidationError("Unknown optimization option.")

    if source_options is not None:
        _require_mapping(source_options, "source_options")
    if isinstance(value, QuantumProgram):
        if source is not None and _format(source) != value.framework:
            raise conversion_error("SOURCE_FORMAT", "Source differs from the captured framework.")
        program = value if bindings is None else value.bind(bindings)
        value, source, bindings = program.native, program.framework, None
        source_options = dict(program.import_options) | dict(source_options or {})
    if isinstance(value, ConversionResult):
        if source is not None and _format(source) != _format(value.target_format):
            raise conversion_error("SOURCE_FORMAT", "ConversionResult target metadata differs.")
        value, source = value.value, value.target_format
    if isinstance(value, PortableProgram):
        if source is not None and _format(source) not in {"ir", value.target_format}:
            raise conversion_error("SOURCE_FORMAT", "Portable program target metadata differs.")
        value, source = value.circuit, "ir"
    python_source = source == "python" and "python" not in list_formats()
    if python_source:
        _require_mapping(source_options if source_options is not None else {}, "source_options")
        options = dict(source_options or {})
        if callable(value):
            args, kwargs = options.pop("args", ()), options.pop("kwargs", {})
            framework = options.pop("framework", None)
            if not isinstance(args, (tuple, list)) or not isinstance(kwargs, dict):
                raise ValidationError("Pass callable args as a sequence and kwargs as a mapping.")
            program = QuantumProgram.from_callable(value, *args, framework=framework, **kwargs)
            value, source = program.native, program.framework
            source_options = options
        else:
            from ._python_circuit import from_python

            options["max_operations"] = min(
                integer(options.get("max_operations", max_operations), "max_operations", 1),
                max_operations,
            )
            value, source, source_options = from_python(value, **options), "ir", None
    if source is None:
        source = detect_framework(value)
    source, target = _format(source), _format(target)
    if max_depth is None and (source in _SDK_TARGETS or (not portable and target in _SDK_TARGETS)):
        max_depth = 64
    if portable and target not in _TARGETS:
        raise ValidationError("Portable export requires a native target.")
    source_options = {} if source_options is None else dict(source_options)
    if source in _BUILTIN_FORMAT_SET:
        if source_options:
            context = set(source_options) & _EXTERNAL_CONTEXT_OPTIONS
            if context:
                raise ConversionError(
                    tuple(
                        Diagnostic(
                            "EXTERNAL_EXECUTION_CONTEXT_UNSUPPORTED",
                            "Circuit conversion does not preserve external noise, calibration or "
                            "backend context. Represent supported channels/control explicitly in "
                            "IR.",
                            f"source_options.{name}",
                        )
                        for name in sorted(context)
                    )
                )
        if source == "qiskit" and getattr(value, "calibrations", None):
            raise conversion_error(
                "HARDWARE_CALIBRATION_UNSUPPORTED",
                "Native pulse calibrations cannot be represented by circuit IR.",
                "calibrations",
            )
    # Bound expansion inside built-in frontends, before their returned IR exists.
    # Custom adapters retain their declared option contracts and the final check.
    if source in _BUILTIN_FORMAT_SET and source != "ir":
        for name, bound, minimum in (
            ("max_operations", max_operations, 1),
            ("max_depth", max_depth, 0),
        ):
            if bound is None:
                if name in source_options and source_options[name] is not None:
                    source_options[name] = integer(source_options[name], name, minimum)
                continue
            chosen = source_options.get(name)
            source_options[name] = (
                bound if chosen is None else min(integer(chosen, name, minimum), bound)
            )
    frontend_notes = ()
    program = None
    if source == "ir":
        if not isinstance(value, Circuit):
            raise conversion_error("SOURCE_TYPE", "Expected an OpenQML Circuit.")
        circuit = value
    elif source == "json":
        if set(source_options) - _JSON_IMPORT_OPTIONS:
            raise conversion_error("IR_FRONTEND", "Unknown JSON IR import option.")
        options = dict(source_options)
        if "max_source_bytes" in options:
            options["max_bytes"] = options.pop("max_source_bytes")
        circuit = Circuit.from_json(value, **options)
    elif source in _QASM_TARGETS:
        from .adapters.openqasm import from_openqasm

        parser = source_options.pop("parser", "auto")
        if not isinstance(parser, str) or parser not in _QASM_PARSERS:
            raise conversion_error("QASM_FRONTEND", "parser must be auto, builtin or qiskit.")
        unknown_opts = set(source_options) - _QASM_IMPORT_OPTIONS
        if unknown_opts:
            raise conversion_error(
                "QASM_FRONTEND",
                f"Unknown frontend options: {sorted(unknown_opts)}",
            )
        native_only = bool(source_options.get("include_paths"))
        if parser == "builtin" and native_only:
            raise conversion_error(
                "QASM_FRONTEND", "Custom includes require the qiskit or auto frontend."
            )
        if source_options.get("max_depth") is None:
            # The native QASM parser derives depth from work; an SDK fallback
            # must retain its own independent admission policy.
            source_options.pop("max_depth", None)
        else:
            integer(source_options["max_depth"], "max_depth")
        if source_options.get("max_matrix_qubits") is not None:
            integer(source_options["max_matrix_qubits"], "max_matrix_qubits", 1)
        if source_options.get("max_include_depth") is not None:
            integer(source_options["max_include_depth"], "max_include_depth")
        if parser == "qiskit" or native_only:
            program = QuantumProgram.from_qasm(value, version=int(source[-1]), **source_options)
            circuit = program.to_ir()
            frontend_notes = (
                Diagnostic(
                    "SDK_FRONTEND",
                    "Parsed with Qiskit's QASM frontend and dialect.",
                    severity="info",
                ),
            )
        else:
            try:
                builtin_options = {
                    k: v for k, v in source_options.items() if k not in _QASM_BUILTIN_SKIP_OPTIONS
                }
                circuit = from_openqasm(value, expected_version=int(source[-1]), **builtin_options)
            except ConversionError as original:
                if parser == "builtin" or any(
                    d.code not in _QASM_RETRYABLE_CODES for d in original.diagnostics
                ):
                    raise
                try:
                    program = QuantumProgram.from_qasm(
                        value, version=int(source[-1]), **source_options
                    )
                except MissingDependencyError:
                    raise original from None
                except ConversionError as error:
                    if any(
                        d.code.endswith("_LIMIT") or d.code in {"QASM_VERSION", "INCLUDE_PATH"}
                        for d in error.diagnostics
                    ):
                        raise
                    raise original from None
                # The source parsed successfully: report actual representability
                # failures rather than hiding them behind the fast parser's error.
                circuit = program.to_ir()
                frontend_notes = (
                    Diagnostic(
                        "SDK_FRONTEND",
                        "Parsed with Qiskit's QASM frontend and dialect.",
                        severity="info",
                    ),
                )
    else:
        circuit = import_native(value, source, **source_options)
    _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
    if circuit.has_runtime_control:
        from ..ir._control import validate_loop_scope

        validate_loop_scope(circuit)

    if source == "qiskit" or (program is not None and program.framework == "qiskit"):
        from .adapters.qiskit import classical_storage_notes, static_loop_notes

        original = value if source == "qiskit" else program.native
        frontend_notes += static_loop_notes(original)
        frontend_notes += classical_storage_notes(original, circuit.num_clbits)
    if source == "cirq" and source_options.get("measurement_map"):
        frontend_notes += tuple(
            Diagnostic(
                "MEASUREMENT_KEY_MAPPED",
                f"Cirq key {key!r} maps to IR bits {tuple(bits)} in measurement qubit order.",
                "measurement_map",
                severity="info",
            )
            for key, bits in source_options["measurement_map"].items()
        )
    if python_source:
        frontend_notes += (
            Diagnostic(
                "PYTHON_CIRCUIT_CAPTURE", "Imported the declared circuit boundary.", severity="info"
            ),
        )
    circuit = _bound_for_export(circuit, bindings)
    optimization = None
    if optimize:
        from ..autodiff.optimization import optimize as optimize_circuit

        optimization = optimize_circuit(circuit, **optimization_options)
        circuit = optimization.circuit
        frontend_notes += optimization.diagnostics
    original_circuit = circuit
    if portable:
        diagnostics, _ = _diagnose_checked(
            circuit,
            "json",
            max_operations=max_operations,
            max_depth=max_depth,
            max_output_bytes=max_output_bytes,
            already_checked_limits=not optimize,
            already_bound=True,
            already_flattened=False,
            check_qasm_output=False,
            collect_json=False,
        )
        try:
            PortableProgram(circuit, target).to_json(max_bytes=max_output_bytes)
        except ValidationError as exc:
            diagnostics += (Diagnostic("PORTABLE_OUTPUT_LIMIT", str(exc)),)
        plan = ConversionPlan(
            circuit=circuit,
            source_format="python" if python_source else source,
            target_format=target,
            diagnostics=frontend_notes + diagnostics,
            optimization=optimization,
            prepared_circuit=circuit,
            max_operations=max_operations,
            max_depth=max_depth,
            max_output_statements=max_output_statements,
            max_output_bytes=max_output_bytes,
            portable=True,
        )
        object.__setattr__(plan, "_from_plan", True)
        return plan

    flattened = False
    if target in _STATIC_FLATTEN_TARGETS:
        from ..ir._control import flatten_static_control

        circuit = flatten_static_control(circuit)
        flattened = True

    parameter_map = {}
    if target == "openqasm3":
        params = circuit.parameters
        if params:
            reserved = _QASM_RESERVED_FROZEN
            ident_fullmatch = _QASM_IDENT_RE.fullmatch
            used = None
            for index, name in enumerate(params):
                if name in reserved or not ident_fullmatch(name):
                    if used is None:
                        used = set(params) | reserved
                    alias = f"parameter_{index}"
                    while alias in used:
                        alias += "_"
                    used.add(alias)
                    parameter_map[name] = alias
            if parameter_map:
                from ..ir.compiler import rename_parameters

                circuit = rename_parameters(circuit, parameter_map)

    is_qasm = target in _QASM_TARGETS
    diagnostics, collected_output = _diagnose_checked(
        circuit,
        target,
        max_operations=max_operations,
        max_depth=max_depth,
        max_output_statements=max_output_statements,
        max_output_bytes=max_output_bytes,
        already_checked_limits=not optimize and not flattened,
        already_bound=True,
        already_flattened=flattened,
        check_qasm_output=False,
        collect_json=_collect_output and target == "json",
    )

    from ..ir.compiler import PORTABLE_BASIS, QASM_BASIS, decompose

    basis, decomp_notes, matrix_notes, needs_decompose = _scan_basis_and_notes(
        circuit, target, PORTABLE_BASIS, QASM_BASIS
    )
    notes = decomp_notes + _parameter_notes(parameter_map) + matrix_notes

    if basis is not None:
        needs_qasm2_synth = target == "openqasm2" and not diagnostics and bool(matrix_notes)
        if needs_qasm2_synth:
            pre_qasm_diags, _ = _qasm_output_diagnostics(
                circuit, target, max_output_statements, max_output_bytes, collect=False
            )
            if pre_qasm_diags:
                diagnostics += pre_qasm_diags
                needs_qasm2_synth = False

        if needs_decompose or needs_qasm2_synth:
            try:
                lowered = (
                    decompose(
                        circuit, basis=basis, max_operations=max_operations, max_depth=max_depth
                    )
                    if needs_decompose
                    else circuit
                )
                if needs_qasm2_synth:
                    from .adapters.openqasm import _synthesize_matrices

                    notes = tuple(d for d in notes if d.code != "MATRIX_SYNTHESIS_REQUIRED")
                    try:
                        synthesized = _synthesize_matrices(
                            lowered, max_operations=max_operations, max_depth=max_depth
                        )
                    except MissingDependencyError:
                        diagnostics += (
                            Diagnostic(
                                "MATRIX_SYNTHESIS_REQUIRED",
                                "OpenQASM 2 phase compatibility requires matrix synthesis.",
                                hint='Install the optional "openqml[qiskit]" integration.',
                            ),
                        )
                    else:
                        lowered = decompose(
                            synthesized,
                            basis=QASM_BASIS,
                            max_operations=max_operations,
                            max_depth=max_depth,
                        )
            except ConversionError as exc:
                if is_qasm and not any(d.code == "QASM_EXPORT_LIMIT" for d in diagnostics):
                    pre_qasm_diags, _ = _qasm_output_diagnostics(
                        circuit, target, max_output_statements, max_output_bytes, collect=False
                    )
                    diagnostics += pre_qasm_diags
                diagnostics += exc.diagnostics
                notes = tuple(d for d in notes if d.code != "EXACT_GATE_DECOMPOSITION")
            else:
                circuit = lowered
                # Source diagnostics retain their original operation locations.
                # Lowering may expose a phase or a larger emitted statement count.
                if (
                    target == "openqasm2"
                    and (circuit.global_phase.parameters or circuit.global_phase.constant)
                    and not any(d.code == "GLOBAL_PHASE_UNSUPPORTED" for d in diagnostics)
                ):
                    diagnostics += (
                        Diagnostic(
                            "GLOBAL_PHASE_UNSUPPORTED",
                            "Lowering introduces a phase OpenQASM 2 cannot preserve.",
                            "global_phase",
                            hint="Use OpenQASM 3 or a framework export.",
                        ),
                    )
                if is_qasm and not any(d.code == "QASM_EXPORT_LIMIT" for d in diagnostics):
                    want_collect = (
                        _collect_output
                        and not any(d.severity == "error" for d in diagnostics)
                        and not any(d.code == "MATRIX_SYNTHESIS_REQUIRED" for d in notes)
                    )
                    qasm_diags, qasm_text = _qasm_output_diagnostics(
                        circuit,
                        target,
                        max_output_statements,
                        max_output_bytes,
                        collect=want_collect,
                    )
                    diagnostics += qasm_diags
                    if want_collect and qasm_text is not None:
                        collected_output = qasm_text
        elif is_qasm:
            want_collect = (
                _collect_output
                and not any(d.severity == "error" for d in diagnostics)
                and not matrix_notes
            )
            qasm_diags, qasm_text = _qasm_output_diagnostics(
                circuit,
                target,
                max_output_statements,
                max_output_bytes,
                collect=want_collect,
            )
            diagnostics += qasm_diags
            if want_collect and qasm_text is not None:
                collected_output = qasm_text

    plan = ConversionPlan(
        original_circuit,
        "python" if python_source else source,
        target,
        frontend_notes + diagnostics + notes,
        parameter_map,
        optimization,
        circuit,
        max_operations,
        max_depth,
        max_output_statements,
        max_output_bytes,
    )
    object.__setattr__(plan, "_from_plan", True)
    if is_qasm and plan.preparation_complete:
        object.__setattr__(plan, "_qasm_ready", True)
    if collected_output is not None and plan.compatible:
        object.__setattr__(plan, "_cached_output", collected_output)
    return plan


def plan_conversion(
    value,
    *,
    source: str | None = None,
    target: str,
    bindings=None,
    source_options=None,
    optimize=False,
    optimization_options=None,
    max_operations=None,
    max_depth=None,
    max_output_statements=None,
    max_output_bytes=None,
    portable=False,
) -> ConversionPlan:
    """Import and prepare a conversion; report all known target incompatibilities."""
    return _plan_conversion(
        value,
        source=source,
        target=target,
        bindings=bindings,
        source_options=source_options,
        optimize=optimize,
        optimization_options=optimization_options,
        max_operations=max_operations,
        max_depth=max_depth,
        max_output_statements=max_output_statements,
        max_output_bytes=max_output_bytes,
        portable=portable,
        _collect_output=False,
    )


def convert(
    value,
    *,
    source: str | None = None,
    target: str,
    bindings=None,
    source_options=None,
    optimize=False,
    optimization_options=None,
    max_operations=None,
    max_depth=None,
    max_output_statements=None,
    max_output_bytes=None,
    portable=False,
) -> ConversionResult:
    """Import -> prepare -> export, rejecting unsupported semantics explicitly."""
    return _plan_conversion(
        value,
        source=source,
        target=target,
        bindings=bindings,
        source_options=source_options,
        optimize=optimize,
        optimization_options=optimization_options,
        max_operations=max_operations,
        max_depth=max_depth,
        max_output_statements=max_output_statements,
        max_output_bytes=max_output_bytes,
        portable=portable,
        _collect_output=True,
    ).export()


@dataclass(frozen=True)
class InteropCapability:
    """Explicit expressiveness and losslessness contract for a target quantum framework."""

    target: str
    static_unitary: str
    parametric_expressions: str
    mid_circuit_measurement: str
    single_bit_if: str
    nested_if_else: str
    while_loop_break_continue: str
    classical_bit_assignment: str
    arbitrary_classical_arithmetic: str
    is_lossless_universal_compiler: bool = False
    limitations: tuple[str, ...] = ()


_INTEROP_CAPABILITIES: dict[str, InteropCapability] = {
    "openqasm3": InteropCapability(
        target="openqasm3",
        static_unitary="lossless",
        parametric_expressions="lossless",
        mid_circuit_measurement="lossless",
        single_bit_if="lossless",
        nested_if_else="lossless",
        while_loop_break_continue="lossless",
        classical_bit_assignment="supported_boolean_subset",
        arbitrary_classical_arithmetic="unsupported",
        is_lossless_universal_compiler=False,
        limitations=(
            (
                "Arbitrary host-language classical arithmetic, external function calls, "
                "and pulse-level timing are outside lossless IR scope."
            ),
            (
                "Classical bit assignments are restricted to constant/boolean bit "
                "operations (0/1, ~, ^, &, |)."
            ),
        ),
    ),
    "openqasm2": InteropCapability(
        target="openqasm2",
        static_unitary="lossless",
        parametric_expressions="unsupported",
        mid_circuit_measurement="lossless",
        single_bit_if="limited_register_eq",
        nested_if_else="unsupported",
        while_loop_break_continue="unsupported",
        classical_bit_assignment="unsupported",
        arbitrary_classical_arithmetic="unsupported",
        is_lossless_universal_compiler=False,
        limitations=(
            (
                "OpenQASM 2 requires bound numeric parameters and does not support else "
                "branches, while loops, break/continue, or classical bit assignment."
            ),
        ),
    ),
    "qiskit": InteropCapability(
        target="qiskit",
        static_unitary="lossless",
        parametric_expressions="supported_linear_and_standard",
        mid_circuit_measurement="lossless",
        single_bit_if="lossless",
        nested_if_else="lossless",
        while_loop_break_continue="supported_structured_subset",
        classical_bit_assignment="limited_constant_set",
        arbitrary_classical_arithmetic="unsupported",
        is_lossless_universal_compiler=False,
        limitations=(
            (
                "General Python host control flow and arbitrary classical register "
                "expressions cannot be round-tripped losslessly."
            ),
            (
                "Static deferred-measurement lowering cannot preserve arbitrary classical "
                "bit mutations."
            ),
        ),
    ),
    "cirq": InteropCapability(
        target="cirq",
        static_unitary="lossless",
        parametric_expressions="supported_sympy_subset",
        mid_circuit_measurement="lossless",
        single_bit_if="lossless",
        nested_if_else="unsupported",
        while_loop_break_continue="unsupported",
        classical_bit_assignment="unsupported",
        arbitrary_classical_arithmetic="unsupported",
        is_lossless_universal_compiler=False,
        limitations=(
            (
                "Cirq classical controls support single-key/condition gating but not "
                "native runtime while loops, break/continue, or arbitrary classical bit "
                "mutation."
            ),
        ),
    ),
    "pennylane": InteropCapability(
        target="pennylane",
        static_unitary="lossless",
        parametric_expressions="bound_only",
        mid_circuit_measurement="unsupported",
        single_bit_if="unsupported",
        nested_if_else="unsupported",
        while_loop_break_continue="unsupported",
        classical_bit_assignment="unsupported",
        arbitrary_classical_arithmetic="unsupported",
        is_lossless_universal_compiler=False,
        limitations=(
            (
                "PennyLane tapes do not natively support OpenQASM 3 runtime while loops "
                "with break/continue or in-place classical register mutation."
            ),
            (
                "Unbounded dynamic programs raise ConversionError instead of being "
                "silently approximated."
            ),
        ),
    ),
    "json": InteropCapability(
        target="json",
        static_unitary="lossless",
        parametric_expressions="lossless",
        mid_circuit_measurement="lossless",
        single_bit_if="lossless",
        nested_if_else="lossless",
        while_loop_break_continue="lossless",
        classical_bit_assignment="supported_boolean_subset",
        arbitrary_classical_arithmetic="unsupported",
        is_lossless_universal_compiler=False,
        limitations=(
            (
                "JSON IR preserves OpenQML's structured IR v6 constructs losslessly, but "
                "is not a universal compiler for arbitrary host-language programs."
            ),
        ),
    ),
}


def interop_capabilities(
    target: str | None = None,
) -> InteropCapability | dict[str, InteropCapability]:
    """Return explicit per-framework interoperability capabilities and expressiveness limits.

    OpenQML's cross-framework interop is a verified circuit and structured-control
    converter, not a lossless universal compiler for arbitrary dynamic quantum programs.
    """
    if target is None:
        return dict(_INTEROP_CAPABILITIES)
    norm = _format(target)
    if norm not in _INTEROP_CAPABILITIES:
        raise conversion_error(
            "UNKNOWN_CAPABILITY_TARGET",
            f"No built-in capability specification registered for target {norm!r}.",
        )
    return _INTEROP_CAPABILITIES[norm]
