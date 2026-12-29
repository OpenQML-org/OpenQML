"""Native quantum programs and callable factories."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from ..errors import (
    ConversionError,
    MissingDependencyError,
    ValidationError,
    _require_mapping,
    conversion_error,
)
from ..ir._serialization import load_json, resolve_operation_limit, resolve_serialization_limit
from ..ir.core import Circuit
from ..ir.parameters import real


def detect_framework(value):
    if isinstance(value, Circuit):
        return "ir"
    if isinstance(value, str):
        stripped = value.lstrip()
        if stripped.startswith(("OPENQASM", "//", "/*")):
            from ._qasm import clean_source, validate_header

            return f"openqasm{validate_header(clean_source(value))}"
        if stripped.startswith("{"):
            try:
                parsed = load_json(
                    stripped, resolve_serialization_limit(), label="Circuit detection"
                )
            except ValidationError:
                parsed = None
            if isinstance(parsed, dict) and parsed.get("schema") in {
                "openqml.ir",
                "openqml.universal_ir",
                "openqml.portable_program",
            }:
                return "json"
    modules = tuple(base.__module__ for base in type(value).__mro__)
    if any(module.startswith("qiskit") for module in modules):
        return "qiskit"
    if any(module.startswith("cirq") for module in modules):
        return "cirq"
    if any(module.startswith("pennylane") for module in modules):
        return "pennylane"
    from .frontends import detect_custom

    custom = detect_custom(value)
    if custom is not None:
        return custom
    raise conversion_error("SOURCE_FRAMEWORK", "Specify the framework for this native object.")


@dataclass(frozen=True)
class QuantumProgram:
    native: Any
    framework: str
    import_options: tuple = field(default=(), repr=False)

    @classmethod
    def capture(cls, value, *, framework=None):
        return cls(value, framework or detect_framework(value))

    @classmethod
    def from_callable(cls, factory: Callable, *args, framework=None, **kwargs):
        """Run an explicitly supplied factory and capture its returned circuit only.

        This does not translate Python source or capture imports, helper behavior,
        noise models or backend configuration. Source strings are never eval'ed.
        """
        if not callable(factory):
            raise TypeError("factory must be a callable, not source text")
        return cls.capture(factory(*args, **kwargs), framework=framework)

    @classmethod
    def from_qasm(
        cls,
        source: str,
        *,
        version=None,
        include_paths=(),
        max_source_bytes=None,
        max_operations=None,
        max_register_bits=None,
        max_depth=None,
        max_matrix_qubits=None,
        max_include_depth=None,
    ):
        from ..ir.core import integer
        from ._qasm import check_literal_registers, clean_source, expand_includes, validate_header
        from .adapters._common import dependency

        max_operations = resolve_operation_limit(max_operations)
        max_source_bytes = (
            resolve_serialization_limit()
            if max_source_bytes is None
            else integer(max_source_bytes, "max_source_bytes", 1)
        )
        if max_depth is not None:
            max_depth = integer(max_depth, "max_depth")
        if max_matrix_qubits is not None:
            max_matrix_qubits = integer(max_matrix_qubits, "max_matrix_qubits", 1)
        source = clean_source(source, max_source_bytes)
        version = validate_header(source, version)
        source = expand_includes(
            source, include_paths, version, max_source_bytes, max_include_depth
        )
        max_register_bits = check_literal_registers(source, max_register_bits)
        dependency("qiskit", "qasm")
        try:
            if version == 2:
                from qiskit import qasm2

                native = qasm2.loads(source, include_path=())
            elif version == 3:
                from qiskit import qasm3

                native = qasm3.loads(source)
            else:
                raise conversion_error("QASM_VERSION", "Expected QASM 2 or 3.")
        except (MissingDependencyError, ConversionError):
            raise
        except ImportError as exc:
            raise MissingDependencyError(
                'Cannot load the QASM frontend. Run: python -m pip install "openqml[qasm]".'
            ) from exc
        except Exception as exc:
            raise conversion_error("SDK_QASM_PARSE", str(exc)) from exc
        if (
            max_register_bits is not None
            and native.num_qubits + native.num_clbits > max_register_bits
        ):
            raise conversion_error(
                "REGISTER_LIMIT", "SDK register sizes exceed the configured limit."
            )
        remaining = max_operations
        pending = [iter(native.data)]
        while pending:
            item = next(pending[-1], None)
            if item is None:
                pending.pop()
                continue
            remaining -= 1
            if remaining < 0:
                raise conversion_error(
                    "OPERATION_LIMIT", "SDK instruction count exceeds the configured limit."
                )
            pending.extend(iter(block.data) for block in getattr(item.operation, "blocks", ()))
        options = [("max_operations", max_operations), ("max_matrix_qubits", max_matrix_qubits)]
        # Capture itself does not lower nested gates. Preserve an explicit
        # caller constraint, but leave an unspecified depth to the SDK adapter.
        if max_depth is not None:
            options.append(("max_depth", max_depth))
        return cls(native, "qiskit", tuple(options))

    def bind(self, bindings):
        _require_mapping(bindings)
        if self.framework == "qiskit":
            lookup = {p.name: p for p in self.native.parameters}
            unknown = set(bindings) - set(lookup)
            if unknown:
                raise conversion_error("PARAMETER_BINDING", f"Unknown parameters: {unknown}")
            return replace(
                self,
                native=self.native.assign_parameters(
                    {lookup[k]: real(v) for k, v in bindings.items()}
                ),
            )
        if self.framework == "cirq":
            from .adapters._common import dependency

            cirq = dependency("cirq", "cirq")
            unknown = set(bindings) - cirq.parameter_names(self.native)
            if unknown:
                raise conversion_error("PARAMETER_BINDING", f"Unknown parameters: {unknown}")
            return replace(
                self,
                native=cirq.resolve_parameters(
                    self.native, {k: real(v) for k, v in bindings.items()}
                ),
            )
        if self.framework == "ir":
            return replace(self, native=self.native.bind(bindings))
        if self.framework != "pennylane":
            from .frontends import get_adapter

            adapter = get_adapter(self.framework)
            native = (
                adapter.binder(self.native, bindings)
                if adapter.binder
                else adapter.exporter(self.to_ir().bind(bindings))
            )
            return replace(self, native=native)
        raise conversion_error(
            "NATIVE_BINDING",
            "Bind a PennyLane callable when creating its tape or use a native QNode layer.",
        )

    def to_ir(self, bindings=None, **options):
        program = self if bindings is None else self.bind(bindings)
        if program.framework == "ir":
            return program.native
        from .frontends import import_native

        return import_native(
            program.native, program.framework, **(dict(program.import_options) | options)
        )

    def compile(self, target, **options):
        """Retain SDK-supported dynamic structure; see compile_program()."""
        from .program_compilation import compile_program

        return compile_program(self, target=target, **options)

    def convert(
        self,
        target,
        *,
        bindings=None,
        source_options=None,
        optimize=False,
        optimization_options=None,
        max_operations=None,
        max_depth=None,
        max_output_statements=None,
        max_output_bytes=None,
        portable=False,
    ):
        from .conversion import convert

        return convert(
            self,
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
        )

    def certified_readout(self, observables=None, **options):
        """Bound IR expectations or terminal classical-bit probabilities in circuit order."""
        from ..sim.readout import certified_readout

        return certified_readout(self, observables, **options)

    def run(self, *, shots=1024, seed=None, **options):
        """Retain native execution semantics/result objects, including non-IR features."""
        if self.framework == "qiskit":
            from .adapters._common import dependency

            aer = dependency("qiskit_aer", "aer")
            from qiskit import transpile

            if options.pop("device", "CPU") != "CPU":
                raise ValidationError("Native Qiskit execution accepts the CPU device.")
            backend = aer.AerSimulator(device="CPU", **options)
            circuit = self.native
            if not circuit.num_clbits:
                circuit = circuit.copy()
                circuit.measure_all()
            if circuit.num_qubits > backend.num_qubits:
                backend.set_max_qubits(circuit.num_qubits)
            return backend.run(
                transpile(circuit, backend, optimization_level=0), shots=shots, seed_simulator=seed
            ).result()
        if self.framework == "cirq":
            from .adapters._common import dependency

            cirq = dependency("cirq", "cirq")
            return cirq.Simulator(seed=seed, **options).run(self.native, repetitions=shots)
        if self.framework == "pennylane":
            from .adapters._common import dependency

            qml = dependency("pennylane", "pennylane")
            device = options.pop("device", None)
            if device is None:
                device = qml.device("default.qubit", wires=self.native.wires or None, seed=seed)
            tape = self.native.copy(shots=shots)
            return qml.execute((tape,), device, **options)[0]
        from ..sim.dense import execute

        if self.framework != "ir":
            from .frontends import get_adapter

            runner = get_adapter(self.framework).runner
            if runner is not None:
                return runner(self.native, shots=shots, seed=seed, **options)
        return execute(self.to_ir(), shots=shots, seed=seed, **options)


def as_circuit(value, *, framework=None, bindings=None, **options):
    if isinstance(value, QuantumProgram):
        return value.to_ir(bindings, **options)
    return QuantumProgram.capture(value, framework=framework).to_ir(bindings, **options)
