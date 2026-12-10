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
from ..ir.compiler import _check_circuit_limits, _operation_location
from ..ir.core import CHANNEL_GATES, UNITARY_GATES, Circuit, _require_circuit, integer
from ._qasm import _QASM_KEYWORDS
from .frontends import BUILTIN_FORMATS, get_adapter, import_native, list_formats

FORMATS = BUILTIN_FORMATS
_ALIASES = {"qasm2": "openqasm2", "qasm3": "openqasm3", "openqml": "ir"}
_QASM_RESERVED = set(_QASM_KEYWORDS) | {"q", "c"}
# stdgates.inc shares the global namespace with input declarations. Include the
# QASM 3.0 names and documented QASM-2 compatibility aliases used by SDK parsers.
_QASM_RESERVED.update(
    "p x y z h s sdg t tdg sx rx ry rz cx cy cz cp crx cry crz ch swap ccx cswap "
    "cu CX phase cphase id u1 u2 u3 U".split()
)


def _format(value):
    _require_instance(value, str, "format")
    value = _ALIASES.get(value, value)
    if value not in list_formats():
        shown = repr(value[:80]) + ("..." if len(value) > 80 else "")
        raise conversion_error(
            "UNKNOWN_FORMAT",
            f"Unsupported format {shown}. Supported formats: {', '.join(list_formats())}.",
        )
    return value


def _qasm_output_diagnostics(circuit, target, max_output_statements, max_output_bytes):
    if target.startswith("openqasm"):
        from .adapters.openqasm import _emit_qasm

        try:
            _emit_qasm(
                circuit,
                int(target[-1]),
                max_output_statements=max_output_statements,
                max_output_bytes=max_output_bytes,
                collect=False,
            )
        except ConversionError as exc:
            return exc.diagnostics
    return ()


def diagnose(
    circuit: Circuit,
    target: str,
    *,
    max_operations=100_000,
    max_depth=64,
    max_output_statements=100_000,
    max_output_bytes=2_000_000,
) -> tuple[Diagnostic, ...]:
    """Check representability without importing any optional framework."""
    _require_circuit(circuit)
    target = _format(target)
    integer(max_output_statements, "max_output_statements", 1)
    integer(max_output_bytes, "max_output_bytes", 1)
    try:
        _check_circuit_limits(circuit, max_operations=max_operations, max_depth=max_depth)
        if circuit.has_runtime_control:
            from ..ir._control import validate_loop_scope

            validate_loop_scope(circuit)

    except ConversionError as exc:
        return exc.diagnostics
    from .adapters._common import bound_for_export

    circuit = bound_for_export(circuit, None)
    if target in {"openqasm2", "pennylane"}:
        from ..ir._control import flatten_static_control

        circuit = flatten_static_control(circuit)
    if target not in BUILTIN_FORMATS:
        adapter = get_adapter(target)
        diagnostics = () if adapter.diagnose is None else tuple(adapter.diagnose(circuit))
        if any(not isinstance(item, Diagnostic) for item in diagnostics):
            raise ValidationError("Adapter diagnostics must contain Diagnostic objects.")
        return diagnostics
    diagnostics = []
    if target == "json":
        from ..ir._serialization import bounded_circuit_json

        try:
            bounded_circuit_json(circuit, max_output_bytes, collect=False)
        except ValidationError as exc:
            diagnostics.append(
                Diagnostic(
                    "EXPRESSION_LIMIT" if "expression" in str(exc).lower() else "JSON_EXPORT_LIMIT",
                    str(exc),
                )
            )
    if target == "openqasm2":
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
    if target == "openqasm3":
        for name in circuit.parameters:
            if name in _QASM_RESERVED or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
                diagnostics.append(
                    Diagnostic(
                        "RESERVED_IDENTIFIER",
                        f"Parameter {name!r} conflicts with an OpenQASM identifier.",
                        "parameters",
                        hint="Rename the parameter before exporting.",
                    )
                )
    if target == "pennylane":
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
    written = []
    repeat_forms = {}
    if target == "cirq" and circuit.has_runtime_control:
        from .adapters._cirq_loops import repeat_forms as cirq_repeats

        repeat_forms = cirq_repeats(circuit)
    for path, op in circuit.walk_operations():
        location = _operation_location(path)
        if op.name == "index_error" and target not in {"ir", "json"}:
            diagnostics.append(
                Diagnostic(
                    "RUNTIME_INDEX_CHECK_UNSUPPORTED",
                    f"{target} cannot carry the runtime invalid-index error.",
                    location,
                )
            )
        if op.name == "classical_set" and target not in {"qiskit", "openqasm3", "ir", "json"}:
            diagnostics.append(
                Diagnostic(
                    "CLASSICAL_STORE_UNSUPPORTED",
                    f"{target} cannot preserve runtime classical assignments.",
                    location,
                )
            )
        if op.name in CHANNEL_GATES:
            if target.startswith("openqasm"):
                diagnostics.append(
                    Diagnostic(
                        "CHANNEL_UNSUPPORTED",
                        "OpenQASM cannot preserve this quantum channel.",
                        location,
                    )
                )
            elif target in {"qiskit", "pennylane", "cirq"} and any(p.parameters for p in op.params):
                diagnostics.append(
                    Diagnostic(
                        "UNBOUND_CHANNEL",
                        "Bind channel probabilities before native export.",
                        location,
                    )
                )
        if (
            op.name in {"while_loop", "break_loop", "continue_loop"}
            and target
            in {
                "cirq",
                "openqasm2",
                "pennylane",
            }
            and path[0] not in repeat_forms
        ):
            diagnostics.append(
                Diagnostic(
                    "CONTROL_FLOW_UNSUPPORTED", f"{target} cannot encode runtime loops.", location
                )
            )
        if op.name == "if_else" and (
            target in {"openqasm2", "pennylane"}
            or (target == "cirq" and any(b.has_measurements for b in op.blocks))
        ):
            diagnostics.append(
                Diagnostic(
                    "CONTROL_FLOW_UNSUPPORTED",
                    f"{target} cannot preserve this atomic if/else block"
                    + (" containing measurements." if target == "cirq" else "."),
                    location,
                )
            )
        if (
            target == "openqasm3"
            and op.name in {"if_else", "while_loop"}
            and op.condition is not None
            and len(op.condition.bits) > 64
        ):
            diagnostics.append(
                Diagnostic(
                    "QASM_EXPORT_LIMIT",
                    "A conditional OpenQASM guard is limited to 64 bits.",
                    location,
                    hint="Split the classical condition into smaller nested conditions.",
                )
            )
        if target in {"cirq", "pennylane"} and op.name == "barrier":
            diagnostics.append(
                Diagnostic(
                    "BARRIER_UNSUPPORTED",
                    f"{target} cannot preserve this scheduling barrier.",
                    location,
                )
            )
        if target == "pennylane" and op.name == "measure":
            diagnostics.append(
                Diagnostic(
                    "MEASUREMENT_UNSUPPORTED",
                    "A classical bit write cannot be represented by an operation-only tape.",
                    location,
                )
            )
        if target == "cirq" and op.name == "measure":
            target_bit = op.clbits[0]
            if target_bit in written:
                diagnostics.append(
                    Diagnostic(
                        "REPEATED_MEASUREMENT_KEY",
                        "Repeated bit writes would change Cirq measurement record semantics.",
                        location,
                    )
                )
            written.append(target_bit)
    if target == "cirq" and circuit.num_clbits != (max(written) + 1 if written else 0):
        diagnostics.append(
            Diagnostic(
                "CLASSICAL_REGISTER_UNSUPPORTED",
                "Cirq cannot preserve unused trailing classical register bits.",
            )
        )
    return tuple(diagnostics) + _qasm_output_diagnostics(
        circuit, target, max_output_statements, max_output_bytes
    )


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
    max_operations: int = 100_000
    max_depth: int = 64
    max_output_statements: int = 100_000
    max_output_bytes: int = 2_000_000
    portable: bool = False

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
        extras = (
            {self.target_format} if self.target_format in {"qiskit", "cirq", "pennylane"} else set()
        )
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
            "resources": asdict(circuit_stats(self.circuit)),
            "prepared_resources": (
                asdict(circuit_stats(self.prepared_circuit or self.circuit))
                if self.preparation_complete
                else None
            ),
            "limits": {
                "max_operations": self.max_operations,
                "max_depth": self.max_depth,
                "max_output_statements": self.max_output_statements,
                "max_output_bytes": self.max_output_bytes,
            },
            "diagnostics": [asdict(d) for d in self.diagnostics],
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
        max_branches=256,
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
            source_options=source_options,
        )

    def bind(self, bindings, *, partial=False):
        """Bind source parameter names while reusing compatible target preparation.

        A target requiring concrete angles is prepared after binding. Compatible
        symbolic targets reuse their lowered topology and parameter aliases.
        Every bound artifact receives a fresh representability check.
        """
        _require_mapping(bindings)
        if type(partial) is not bool:
            raise ValidationError("partial must be a boolean.")
        bound = self.circuit.bind(bindings, partial=partial)
        if self.portable or not self.compatible:
            plan = plan_conversion(
                bound,
                target=self.target_format,
                max_operations=self.max_operations,
                max_depth=self.max_depth,
                max_output_statements=self.max_output_statements,
                max_output_bytes=self.max_output_bytes,
                portable=self.portable,
            )
            return replace(plan, source_format=self.source_format, optimization=self.optimization)
        prepared = self.prepared_circuit if self.prepared_circuit is not None else self.circuit
        aliases = {self.parameter_map.get(k, k): v for k, v in bindings.items()}
        prepared = prepared.bind(
            {k: v for k, v in aliases.items() if k in prepared.parameters}, partial=partial
        )
        diagnostics = diagnose(
            prepared,
            self.target_format,
            max_operations=self.max_operations,
            max_depth=self.max_depth,
            max_output_statements=self.max_output_statements,
            max_output_bytes=self.max_output_bytes,
        )
        remaining = set(bound.parameters)
        parameter_map = {
            name: alias for name, alias in self.parameter_map.items() if name in remaining
        }
        notes = tuple(
            d for d in self.diagnostics if d.severity == "info" and d.code != "PARAMETER_RENAMED"
        )
        return replace(
            self,
            circuit=bound,
            prepared_circuit=prepared,
            parameter_map=parameter_map,
            diagnostics=diagnostics + notes + _parameter_notes(parameter_map),
        )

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
            yield self.bind(bindings).export()

    def export_many(self, binding_sets, *, max_bindings=1024):
        """Collect a bounded sweep; use iter_exports to keep one artifact in memory."""
        return tuple(self.iter_exports(binding_sets, max_bindings=max_bindings))

    def export(self):
        """Export exactly this plan, refusing every reported incompatibility."""
        self.raise_for_errors()
        circuit = self.prepared_circuit if self.prepared_circuit is not None else self.circuit
        if self.portable:
            from .portable import PortableProgram

            value = PortableProgram(circuit, self.target_format)
        elif self.target_format == "ir":
            value = circuit
        elif self.target_format == "json":
            value = circuit.to_json(max_bytes=self.max_output_bytes)
        elif self.target_format.startswith("openqasm"):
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
    if plan.target_format.startswith("openqasm"):
        options.setdefault("max_source_bytes", plan.max_output_bytes)
    elif plan.target_format == "json" and "max_bytes" not in options:
        options.setdefault("max_source_bytes", plan.max_output_bytes)
    return options


def plan_conversion(
    value,
    *,
    source: str | None = None,
    target: str,
    bindings=None,
    source_options=None,
    optimize=False,
    optimization_options=None,
    max_operations=100_000,
    max_depth=64,
    max_output_statements=100_000,
    max_output_bytes=2_000_000,
    portable=False,
) -> ConversionPlan:
    """Import and prepare a conversion; report all known target incompatibilities."""
    from .portable import _TARGETS, PortableProgram
    from .program import QuantumProgram, detect_framework

    max_operations = integer(max_operations, "max_operations", 1)
    max_depth = integer(max_depth, "max_depth")
    max_output_statements = integer(max_output_statements, "max_output_statements", 1)
    max_output_bytes = integer(max_output_bytes, "max_output_bytes", 1)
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
    if set(optimization_options) - {
        "max_operations",
        "max_depth",
        "max_passes",
        "pauli_fusion",
        "max_pauli_work",
        "phase_folding",
        "max_phase_work",
    }:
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
    if portable and target not in _TARGETS:
        raise ValidationError("Portable export requires a native target.")
    source_options = {} if source_options is None else dict(source_options)
    if source in BUILTIN_FORMATS:
        context = set(source_options) & {
            "noise_model",
            "backend",
            "calibrations",
            "execution_context",
            "hardware_options",
        }
        if context:
            raise ConversionError(
                tuple(
                    Diagnostic(
                        "EXTERNAL_EXECUTION_CONTEXT_UNSUPPORTED",
                        "Circuit conversion does not preserve external noise, calibration or "
                        "backend context. Represent supported channels/control explicitly in IR.",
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
    if source in BUILTIN_FORMATS and source != "ir":
        for name, bound, minimum in (
            ("max_operations", max_operations, 1),
            ("max_depth", max_depth, 0),
        ):
            source_options[name] = min(
                integer(source_options.get(name, bound), name, minimum), bound
            )
    frontend_notes = ()
    program = None
    if source == "ir":
        if not isinstance(value, Circuit):
            raise conversion_error("SOURCE_TYPE", "Expected an OpenQML Circuit.")
        circuit = value
    elif source == "json":
        allowed = {
            "max_source_bytes",
            "max_operations",
            "max_depth",
            "max_matrix_qubits",
            "max_matrix_entries",
            "max_register_bits",
        }
        if set(source_options) - allowed:
            raise conversion_error("IR_FRONTEND", "Unknown JSON IR import option.")
        options = dict(source_options)
        if "max_source_bytes" in options:
            options["max_bytes"] = options.pop("max_source_bytes")
        circuit = Circuit.from_json(value, **options)
    elif source.startswith("openqasm"):
        from .adapters.openqasm import from_openqasm

        parser = source_options.pop("parser", "auto")
        if not isinstance(parser, str) or parser not in {"auto", "builtin", "qiskit"}:
            raise conversion_error("QASM_FRONTEND", "parser must be auto, builtin or qiskit.")
        allowed = {
            "max_source_bytes",
            "max_operations",
            "max_register_bits",
            "max_depth",
            "include_paths",
            "max_matrix_qubits",
            "max_include_depth",
        }
        if set(source_options) - allowed:
            raise conversion_error(
                "QASM_FRONTEND",
                f"Unknown frontend options: {sorted(set(source_options) - allowed)}",
            )
        native_only = bool(source_options.get("include_paths"))
        if parser == "builtin" and native_only:
            raise conversion_error(
                "QASM_FRONTEND", "Custom includes require the qiskit or auto frontend."
            )
        if "max_depth" in source_options:
            integer(source_options["max_depth"], "max_depth")
        if "max_matrix_qubits" in source_options:
            integer(source_options["max_matrix_qubits"], "max_matrix_qubits", 1)
        if "max_include_depth" in source_options:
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
                    k: v
                    for k, v in source_options.items()
                    if k not in {"include_paths", "max_matrix_qubits", "max_include_depth"}
                }
                circuit = from_openqasm(value, expected_version=int(source[-1]), **builtin_options)
            except ConversionError as original:
                retryable = {
                    "UNSUPPORTED_STATEMENT",
                    "SYNTAX",
                    "ANGLE_EXPRESSION",
                    "QASM2_U_PHASE_CONVENTION",
                    "REGISTER_REFERENCE",
                }
                if parser == "builtin" or any(
                    d.code not in retryable for d in original.diagnostics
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
    from .adapters._common import bound_for_export

    circuit = bound_for_export(circuit, bindings)
    optimization = None
    if optimize:
        from ..autodiff.optimization import optimize as optimize_circuit

        optimization = optimize_circuit(circuit, **optimization_options)
        circuit = optimization.circuit
        frontend_notes += optimization.diagnostics
    original_circuit = circuit
    if portable:
        diagnostics = diagnose(
            circuit,
            "json",
            max_operations=max_operations,
            max_depth=max_depth,
            max_output_bytes=max_output_bytes,
        )
        try:
            PortableProgram(circuit, target).to_json(max_bytes=max_output_bytes)
        except ValidationError as exc:
            diagnostics += (Diagnostic("PORTABLE_OUTPUT_LIMIT", str(exc)),)
        return ConversionPlan(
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
    if target in {"openqasm2", "pennylane"}:
        from ..ir._control import flatten_static_control

        circuit = flatten_static_control(circuit)
    parameter_map = {}
    if target == "openqasm3":
        from ..ir.compiler import rename_parameters

        used = set(circuit.parameters) | _QASM_RESERVED
        for index, name in enumerate(circuit.parameters):
            if name in _QASM_RESERVED or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
                alias = f"parameter_{index}"
                while alias in used:
                    alias += "_"
                used.add(alias)
                parameter_map[name] = alias
        if parameter_map:
            circuit = rename_parameters(circuit, parameter_map)
    diagnostics = diagnose(
        circuit,
        target,
        max_operations=max_operations,
        max_depth=max_depth,
        max_output_statements=max_output_statements,
        max_output_bytes=max_output_bytes,
    )
    from ..ir.compiler import PORTABLE_BASIS, QASM_BASIS, _qasm_basis, decompose

    basis = (
        PORTABLE_BASIS
        if target == "cirq"
        else _qasm_basis(circuit)
        if target.startswith("openqasm")
        else None
    )
    notes = (
        ()
        if basis is None
        else tuple(
            Diagnostic(
                "EXACT_GATE_DECOMPOSITION",
                f"{op.name} is lowered to the target basis with full phase.",
                _operation_location(path),
                severity="info",
            )
            for path, op in circuit.walk_operations()
            if op.name not in basis and op.name in UNITARY_GATES
        )
    )
    notes += _parameter_notes(parameter_map)
    if target.startswith("openqasm"):
        notes += tuple(
            Diagnostic(
                "MATRIX_SYNTHESIS_REQUIRED",
                "Matrix synthesis uses Qiskit at export; final gate count and phase are deferred.",
                _operation_location(path),
                severity="info",
                hint='Install matrix synthesis with: python -m pip install "openqml[qiskit]".',
            )
            for path, op in circuit.walk_operations()
            if op.name == "unitary" and op.name in basis
        )
    if basis is not None:
        try:
            lowered = decompose(
                circuit, basis=basis, max_operations=max_operations, max_depth=max_depth
            )
            if (
                target == "openqasm2"
                and not diagnostics
                and any(d.code == "MATRIX_SYNTHESIS_REQUIRED" for d in notes)
            ):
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
            if not any(d.code == "QASM_EXPORT_LIMIT" for d in diagnostics):
                diagnostics += _qasm_output_diagnostics(
                    circuit, target, max_output_statements, max_output_bytes
                )
    return ConversionPlan(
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


def convert(
    value,
    *,
    source: str | None = None,
    target: str,
    bindings=None,
    source_options=None,
    optimize=False,
    optimization_options=None,
    max_operations=100_000,
    max_depth=64,
    max_output_statements=100_000,
    max_output_bytes=2_000_000,
    portable=False,
) -> ConversionResult:
    """Import -> prepare -> export, rejecting unsupported semantics explicitly."""
    return plan_conversion(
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
        parametric_expressions="lossless",
        mid_circuit_measurement="supported_mcm_subset",
        single_bit_if="supported_qml_cond",
        nested_if_else="limited_static_unroll",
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
