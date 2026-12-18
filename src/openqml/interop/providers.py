"""Adapters for caller-provided execution engines."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from threading import RLock

import numpy as np

from ..compute.kernel import compute_operation, get_compute_kernel
from ..errors import (
    BackendError,
    ConversionError,
    MissingDependencyError,
    ResourceError,
    ValidationError,
    _as_tuple,
    _require_instance,
)
from ..ir.core import Circuit, _require_circuit, integer
from ..ir.observables import _pauli_terms
from ..ir.parameters import real
from ..runtime.backends import BackendCapabilities, ExecutionOptions, check_effects
from ..runtime.recovery import BackendJobError, PendingJob, RecoveryPolicy
from ._parameter_batches import CircuitCache, binding_matrix, parameter_batches


def _submission(circuits, backend, options, *, expectation=False):
    options = ExecutionOptions() if options is None else options
    _require_instance(options, ExecutionOptions, "options")
    circuits = (circuits,) if isinstance(circuits, Circuit) else _as_tuple(circuits, "circuits")
    if not circuits:
        raise ValidationError("At least one circuit is required.")
    for circuit in circuits:
        _require_circuit(circuit)
        if circuit.parameters:
            raise ValidationError("Provider submission requires fully bound circuits.")
        check_effects(circuit, backend, expectation=expectation)
    from ..sim.batch import _limits

    _limits(circuits, backend, options.max_qubits)
    return circuits, options


def _layout(metadata):
    from ..ir.core import integer

    rows, columns = (integer(n, "provider result dimension") for n in metadata["shape"])
    get_compute_kernel().admit(rows * max(1, columns), metadata["max_memory_mb"])
    layouts = tuple(tuple(integer(i, "provider row") for i in row) for row in metadata["layouts"])
    if sorted(i for row in layouts for i in row) != list(range(rows)):
        raise BackendError("Provider receipt has invalid row coverage.")
    return rows, columns, layouts


def _estimator_columns(metadata, columns):
    bounds = np.asarray(metadata["bounds"])
    if (
        bounds.shape != (columns,)
        or bounds.dtype.kind not in "fiu"
        or np.any(~np.isfinite(bounds) | (bounds < 0))
    ):
        raise ValidationError("Invalid observable bounds.")
    active = metadata.get("active_columns")
    if active is None:
        return bounds, tuple(range(columns))
    active = tuple(integer(i, "observable column") for i in active)
    if (
        tuple(sorted(set(active))) != active
        or any(i >= columns for i in active)
        or not set(np.flatnonzero(bounds)).issubset(active)
    ):
        raise ValidationError("Invalid active observable columns.")
    return bounds, active


def _estimator_result(results, metadata):
    rows, columns, layouts = _layout(metadata)
    bounds, active = _estimator_columns(metadata, columns)
    output = np.zeros((rows, columns), dtype=float)
    if isinstance(results, (str, bytes)) or not hasattr(results, "__len__"):
        raise BackendError("Estimator returned an invalid PUB result sequence.")
    try:
        pub_list = list(results)
    except TypeError as exc:
        raise BackendError("Estimator returned an invalid PUB result sequence.") from exc
    if not active:
        if len(pub_list):
            raise BackendError("Unexpected PUB results for zero observables.")
        return output
    if len(pub_list) != len(layouts):
        raise BackendError("Estimator returned an unexpected number of PUB results.")
    policy = get_compute_kernel().policy
    bounded = metadata.get("bounded_expectations", True)
    limits = policy.validation_atol + (1 + policy.validation_rtol) * bounds[list(active)]
    for indices, pub in zip(layouts, pub_list, strict=True):
        pub_data = getattr(pub, "data", None)
        if pub_data is None or not hasattr(pub_data, "evs"):
            raise BackendError("Estimator PUB result is missing data.evs.")
        data = np.asarray(pub_data.evs)
        if len(indices) == 1 and data.shape == (len(active),):
            data = data[:, None]
        if data.shape != (len(active), len(indices)) or data.dtype.kind not in "fiu":
            raise BackendError("Estimator returned an unexpected PUB broadcast shape or dtype.")
        if not np.isfinite(data).all():
            raise BackendError("Estimator returned non-finite expectations.")
        if bounded:
            precision = metadata.get("precision")
            if precision is None:
                precision = (getattr(pub, "metadata", None) or {}).get("target_precision", 0)
            precision = 0 if precision is None else real(precision)
            if precision < 0:
                raise BackendError("Estimator returned a negative target precision.")
            slack = 8 * precision
            if np.any(np.abs(data) > limits[:, None] + slack):
                raise BackendError("Estimator returned out-of-range expectations.")
        output[np.ix_(indices, active)] = data.T
    return output


def _sampler_result(results, metadata):
    from ..ir.core import integer

    rows, _, layouts = _layout(metadata)
    if isinstance(results, (str, bytes)) or not hasattr(results, "__len__"):
        raise BackendError("Sampler returned an invalid PUB result sequence.")
    try:
        pub_list = list(results)
    except TypeError as exc:
        raise BackendError("Sampler returned an invalid PUB result sequence.") from exc
    if len(pub_list) != len(layouts):
        raise BackendError("Sampler returned an unexpected number of PUB results.")
    output = [None] * rows
    registers = metadata.get("registers", ["c"] * len(layouts))
    for indices, pub, register in zip(layouts, pub_list, registers, strict=True):
        pub_data = getattr(pub, "data", None)
        if pub_data is None or not hasattr(pub_data, register):
            raise BackendError(f"Sampler PUB result is missing classical register {register!r}.")
        counts_data = getattr(pub_data, register)
        shape = getattr(counts_data, "shape", None)
        get_counts = getattr(counts_data, "get_counts", None)
        if shape is None or not callable(get_counts):
            raise BackendError(f"Sampler register {register!r} does not expose shape/get_counts().")
        scalar = len(indices) == 1 and shape == ()
        if not scalar and shape != (len(indices),):
            raise BackendError("Sampler returned an unexpected PUB broadcast shape.")
        for i, row in enumerate(indices):
            counts = get_counts() if scalar else get_counts((i,))
            if not isinstance(counts, Mapping):
                raise BackendError(
                    "Sampler get_counts() must return a mapping of bitstrings to counts."
                )
            width = metadata["widths"][row]
            sample_width = metadata.get("sample_widths", metadata["widths"])[row]
            writes = metadata["known_writes"][row] if "known_writes" in metadata else ()
            if any(
                not isinstance(key, str) or len(key) != sample_width or set(key) - {"0", "1"}
                for key in counts
            ):
                raise BackendError("Sampler returned invalid classical bit strings.")
            projected = {}
            for key, n in counts.items():
                bits = list(key[::-1][:width])
                for bit, value in writes:
                    bits[bit] = str(value)
                label = "".join(bits)
                projected[label] = projected.get(label, 0) + integer(n, "provider count")
            if sum(projected.values()) != metadata["shots"]:
                raise BackendError("Sampler counts do not sum to the submitted shots.")
            output[row] = projected
    return output


def recover_job(receipt, loader, *, recovery=None):
    """Retrieve a recorded job by ID and decode it without submitting new work."""
    if (
        not isinstance(receipt, dict)
        or receipt.get("schema") != "openqml.provider_job.v1"
        or not isinstance(receipt.get("job_id"), str)
        or not receipt["job_id"]
    ):
        raise ValidationError("Provide a provider job receipt with a job ID.")
    metadata = receipt.get("metadata", {})
    decoders = {"estimator-v2": _estimator_result, "sampler-v2": _sampler_result}
    if (
        not isinstance(receipt.get("backend"), str)
        or not receipt["backend"]
        or not callable(loader)
    ):
        raise ValidationError("Provide a receipt backend and a callable job loader.")
    if (
        not isinstance(metadata, dict)
        or not isinstance(metadata.get("kind"), str)
        or metadata["kind"] not in decoders
    ):
        raise ValidationError("Unknown provider result decoder.")
    try:
        rows, columns, layouts = _layout(metadata)
        if metadata["kind"] == "estimator-v2":
            if type(metadata.get("bounded_expectations", True)) is not bool:
                raise ValueError("Invalid estimator bounds contract.")
            if metadata.get("precision") is not None and real(metadata["precision"]) < 0:
                raise ValueError("Invalid estimator precision.")
            _estimator_columns(metadata, columns)
        else:
            from ..ir.core import integer

            integer(metadata["shots"], "receipt shots", 1)
            registers = metadata.get("registers", ["c"] * len(layouts))
            if len(registers) != len(layouts) or any(
                not isinstance(name, str) or not name.isidentifier() for name in registers
            ):
                raise ValueError("Invalid sampler register names.")
            widths = metadata["widths"]
            sample_widths = metadata.get("sample_widths", widths)
            writes = metadata.get("known_writes", [()] * rows)
            if len(widths) != rows or len(sample_widths) != rows or len(writes) != rows:
                raise ValueError("Invalid classical widths.")
            for width, sample_width, row in zip(widths, sample_widths, writes, strict=True):
                integer(width, "receipt classical width")
                if integer(sample_width, "receipt sample width") not in (width, width + 1):
                    raise ValueError("Invalid sampler width.")
                bits = set()
                for bit, value in row:
                    bit = integer(bit, "receipt classical bit")
                    if bit >= width or bit in bits or integer(value, "receipt bit value") > 1:
                        raise ValueError("Invalid sampler classical write.")
                    bits.add(bit)
    except (KeyError, TypeError, ValueError, OverflowError, BackendError, ValidationError) as exc:
        raise ValidationError("Invalid provider job receipt metadata.") from exc
    pending = PendingJob(
        None,
        decoders[metadata["kind"]],
        backend=receipt["backend"],
        metadata=metadata,
        policy=recovery,
        job_id=receipt["job_id"],
        loader=loader,
    )
    return pending.result()


def _submit_job(submit, decoder, metadata, backend, recovery):
    from ..runtime.recovery import _recovery_policy

    recovery = _recovery_policy(recovery)
    returned = False
    try:
        job = submit()
        returned = True
        return PendingJob(job, decoder, backend=backend, metadata=metadata, policy=recovery)
    except Exception as exc:
        # A job with unknown status may already have incurred a charge.
        raise BackendJobError(
            f"Provider {backend!r} submission failed; "
            f"reconcile provider status before resubmitting: {exc}",
            stage="submission",
            submitted=True
            if returned
            else False
            if getattr(exc, "submitted", None) is False
            else None,
            retryable=(
                not returned
                and getattr(exc, "submitted", None) is False
                and bool(getattr(exc, "retryable", False))
            ),
        ) from exc


@dataclass(frozen=True)
class QiskitEstimatorBackend:
    """Adapt a supplied BaseEstimatorV2 with observable layout mapping for ISA circuits.

    pass_manager, when supplied, must expose run(circuit). Each public V2 result
    contains one expectation per requested observable. Provider job management,
    precision, credentials and hardware access remain with the supplied object.
    Set mitigated=True when it returns error-mitigated statistical estimates:
    these may lie outside spectral bounds and are never silently clipped.
    """

    estimator: object
    name: str = "qiskit-estimator-v2"
    precision: float | None = None
    pass_manager: object = None
    cache_size: int = 16
    recovery: RecoveryPolicy | None = None
    _cache: object = field(init=False, repr=False, compare=False)
    _readouts: object = field(init=False, repr=False, compare=False)
    _transpiler_lock: object = field(init=False, repr=False, compare=False)
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            native_expectations=True, sparse_observables=True
        )
    )
    mitigated: bool = False

    def __post_init__(self):
        if type(self.mitigated) is not bool:
            raise ValidationError("mitigated must be a boolean.")
        precision = 0 if self.precision is None else real(self.precision)
        if precision < 0:
            raise ValidationError("Estimator precision must be nonnegative.")
        if self.mitigated or self.precision is None or precision > 0:
            object.__setattr__(
                self,
                "capabilities",
                replace(
                    self.capabilities,
                    exact_expectations=False,
                    bounded_expectations=False,
                ),
            )
        else:
            object.__setattr__(
                self,
                "capabilities",
                replace(
                    self.capabilities,
                    exact_expectations=True,
                    bounded_expectations=True,
                ),
            )
        object.__setattr__(self, "_cache", CircuitCache(self.cache_size))
        object.__setattr__(self, "_readouts", CircuitCache(self.cache_size))
        object.__setattr__(self, "_transpiler_lock", RLock())
        if self.recovery is not None and not isinstance(self.recovery, RecoveryPolicy):
            raise ValidationError("recovery must be RecoveryPolicy.")
        if not callable(getattr(self.estimator, "run", None)):
            raise ValidationError("Provide an initialized Qiskit V2 estimator.")

    def clear_cache(self):
        """Invalidate ISA circuits after changing a caller-owned pass manager/target."""
        self._cache.clear()
        self._readouts.clear()

    def with_shots(self, shots):
        """Request equivalent statistical precision, not a provider billing cap.

        V2 estimators accept precision; providers may allocate additional shots
        for randomization/mitigation. Quote callbacks must include that overhead.
        """
        from ..runtime._validation import validate_shots

        shots = validate_shots(shots)
        precision = shots**-0.5
        if self.precision is not None and self.precision <= precision:
            return self
        configured = replace(self, precision=precision)
        object.__setattr__(configured, "_cache", self._cache)
        object.__setattr__(configured, "_readouts", self._readouts)
        object.__setattr__(configured, "_transpiler_lock", self._transpiler_lock)
        return configured

    def expectations_batch(self, circuits, observables, *, options):
        return self.submit_expectations(circuits, observables, options=options).result()

    @compute_operation
    def submit_expectations(self, circuits, observables, *, options=None):
        """Submit bound circuit rows once and return a recoverable provider handle."""
        from ..sim.batch import _observables

        circuits, options = _submission(circuits, self, options, expectation=True)
        observables = _observables(observables, circuits, allow_sparse=True)
        get_compute_kernel().admit(len(circuits) * len(observables), options.max_memory_mb)
        bounds = [sum(abs(term.coefficient) for term in _pauli_terms(obs)) for obs in observables]
        if not np.isfinite(bounds).all():
            raise ValidationError("Observable bounds must be finite.")
        active = tuple(i for i, bound in enumerate(bounds) if bound)
        metadata = {
            "kind": "estimator-v2",
            "shape": (len(circuits), len(observables)),
            "max_memory_mb": options.max_memory_mb,
            "bounded_expectations": not self.mitigated,
            "precision": self.precision,
            "bounds": bounds,
        }
        if len(active) != len(observables):
            metadata["active_columns"] = active
        if not active:
            from concurrent.futures import Future

            job = Future()
            job.set_result(())
            metadata["layouts"] = (tuple(range(len(circuits))),)
            return PendingJob(
                job, _estimator_result, backend=self.name, metadata=metadata, policy=self.recovery
            )

        submitted = tuple(observables[i] for i in active)
        try:
            pubs, layouts = self._prepare_pubs(circuits, submitted, options)
        except (ValidationError, ResourceError, ConversionError, MissingDependencyError):
            raise
        except Exception as exc:
            raise BackendJobError(
                f"Estimator circuit preparation failed: {exc}", stage="preparation", submitted=False
            ) from exc
        metadata["layouts"] = layouts
        return _submit_job(
            lambda: self.estimator.run(pubs, precision=self.precision),
            _estimator_result,
            metadata,
            self.name,
            self.recovery,
        )

    def _prepare_pubs(self, circuits, submitted, options):
        from .adapters.qiskit import _pauli_operator, to_qiskit

        pubs, layouts = [], []
        for rows, prototype, bindings in parameter_batches(circuits, options.max_memory_mb):

            def compile_circuit(prototype=prototype):
                native = to_qiskit(prototype)
                if self.pass_manager is None:
                    return native
                with self._transpiler_lock:
                    return self.pass_manager.run(native)

            native = self._cache.get(prototype, compile_circuit)

            def compile_readouts(native=native, prototype=prototype):
                operators = [
                    _pauli_operator(observable, prototype.num_qubits) for observable in submitted
                ]
                if self.pass_manager is not None:
                    if native.layout is None:
                        if native.num_qubits != prototype.num_qubits:
                            raise BackendError(
                                "Transpilation changed width without providing a layout."
                            )
                    else:
                        operators = [operator.apply_layout(native.layout) for operator in operators]
                # Retain native with its ID key, including across concurrent cache clears.
                return native, tuple(operators)

            _, mapped = self._readouts.get((id(native), submitted), compile_readouts)
            if not native.num_parameters:
                pubs.extend((native, list(mapped), None) for _ in rows)
                layouts.extend((row,) for row in rows)
                continue
            values = binding_matrix(bindings, (p.name for p in native.parameters), rows=len(rows))
            # Observable (M,1) and parameter (B,) shapes broadcast to (M,B).
            pubs.append((native, [[operator] for operator in mapped], values))
            layouts.append(rows)
        return pubs, layouts


@dataclass(frozen=True)
class QiskitSamplerBackend:
    """Adapt a supplied BaseSamplerV2 and preserve the IR classical register bit order."""

    sampler: object
    name: str = "qiskit-sampler-v2"
    pass_manager: object = None
    cache_size: int = 16
    recovery: RecoveryPolicy | None = None
    _cache: object = field(init=False, repr=False, compare=False)
    _transpiler_lock: object = field(init=False, repr=False, compare=False)
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            native_sampling=True, mid_circuit_measurements=True, classical_writes=True
        )
    )

    def __post_init__(self):
        object.__setattr__(self, "_cache", CircuitCache(self.cache_size))
        object.__setattr__(self, "_transpiler_lock", RLock())
        if self.recovery is not None and not isinstance(self.recovery, RecoveryPolicy):
            raise ValidationError("recovery must be RecoveryPolicy.")
        if not callable(getattr(self.sampler, "run", None)):
            raise ValidationError("Provide an initialized Qiskit V2 sampler.")

    def clear_cache(self):
        """Invalidate ISA circuits after changing a caller-owned pass manager/target."""
        self._cache.clear()

    def sample_batch(self, circuits, shots, *, options):
        return self.submit_samples(circuits, shots, options=options).result()

    @compute_operation
    def submit_samples(self, circuits, shots, *, options=None):
        """Submit one V2 sampler job; retain its receipt before waiting for results."""
        from ..runtime._validation import validate_shots
        from .adapters.qiskit import to_qiskit

        circuits, options = _submission(circuits, self, options)
        shots = validate_shots(shots)
        measured, widths, known_writes = [], [], []
        for circuit in circuits:
            writes = {}
            if not circuit.has_classical_outputs:
                circuit = replace(circuit, num_clbits=0).measure_all()
            widths.append(circuit.num_clbits)
            if not any(op.blocks for op in circuit.operations):
                for op in circuit.operations:
                    if op.name == "classical_set":
                        writes[op.clbits[0]] = int(op.params[0].constant)
                    elif op.name == "measure":
                        writes.pop(op.clbits[0], None)
                operations = tuple(op for op in circuit.operations if op.name != "classical_set")
                if len(operations) != len(circuit.operations):
                    circuit = replace(circuit, operations=operations)
            if not circuit.has_measurements:
                bit = circuit.num_clbits
                circuit = replace(circuit, num_clbits=bit + 1).measure(0, bit)
            measured.append(circuit)
            known_writes.append(tuple(writes.items()))
        jobs, layouts, registers = [], [], []
        try:
            for rows, prototype, bindings in parameter_batches(measured, options.max_memory_mb):

                def compile_circuit(prototype=prototype):
                    native = to_qiskit(prototype)
                    if self.pass_manager is None:
                        return native
                    with self._transpiler_lock:
                        return self.pass_manager.run(native)

                native = self._cache.get(prototype, compile_circuit)
                cregs = getattr(native, "cregs", None)
                clbits = getattr(native, "clbits", None)
                if (
                    cregs is None
                    or clbits is None
                    or len(cregs) != 1
                    or list(cregs[0]) != list(clbits)
                ):
                    raise ValidationError(
                        "Sampler requires one register in canonical classical order."
                    )
                register = cregs[0].name
                if not native.num_parameters:
                    jobs.extend((native, None) for _ in rows)
                    layouts.extend((row,) for row in rows)
                    registers.extend(register for _ in rows)
                    continue
                values = binding_matrix(
                    bindings, (p.name for p in native.parameters), rows=len(rows)
                )
                jobs.append((native, values))
                layouts.append(rows)
                registers.append(register)
        except (ValidationError, ResourceError, ConversionError, MissingDependencyError):
            raise
        except Exception as exc:
            raise BackendJobError(
                f"Sampler circuit preparation failed: {exc}", stage="preparation", submitted=False
            ) from exc
        metadata = {
            "kind": "sampler-v2",
            "shape": (len(circuits), 1),
            "layouts": layouts,
            "registers": registers,
            "max_memory_mb": options.max_memory_mb,
            "shots": shots,
            "widths": widths,
            "sample_widths": [c.num_clbits for c in measured],
            "known_writes": known_writes,
        }
        return _submit_job(
            lambda: self.sampler.run(jobs, shots=shots),
            _sampler_result,
            metadata,
            self.name,
            self.recovery,
        )


@dataclass(frozen=True)
class CirqDensityBackend:
    """Exact mixed-state readouts and sampling with an optional native Cirq noise model."""

    noise: object = None
    name: str = "cirq-density"
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            native_expectations=True,
            sparse_observables=True,
            native_sampling=True,
            mid_circuit_measurements=True,
            density_matrix=True,
            channels=True,
            reset=True,
            classical_control=True,
        )
    )

    def prepare_gradient_circuit(self, circuit):
        # Noise acts on the exported Cirq basis. Differentiate those physical
        # rotation occurrences, retaining noise between decomposed operations.
        from ..ir.compiler import decompose

        return decompose(circuit).with_global_phase(0)

    def _engine(self, circuits, options):
        import math

        from .adapters._common import dependency

        # Density output scales as 4**n. Guard it before constructing the engine.
        limit = options.max_qubits
        memory_limit = math.floor((math.log2(options.max_memory_mb) + 20 - 6) / 2)
        if any(
            c.num_qubits > memory_limit or (limit is not None and c.num_qubits > limit)
            for c in circuits
        ):
            raise ResourceError(
                "Cirq density simulation exceeds the requested working-memory/qubit budget."
            )
        cirq = dependency("cirq", "cirq")
        # Cirq 1.7's factored-density strategy fails on controlled zero-wire
        # global phases. Select its full-state strategy only for those programs.
        conditional_phase = any(
            b.global_phase.parameters or b.global_phase.constant
            for c in circuits
            for _, op in c.walk_operations()
            for b in op.blocks
        )
        return cirq.DensityMatrixSimulator(
            dtype=np.complex128,
            noise=self.noise,
            seed=options.seed,
            split_untangled_states=not conditional_phase,
        )

    def run_density(self, circuit, *, options):
        if circuit.parameters:
            raise ValidationError("Cirq density execution requires fully bound circuits.")
        if circuit.has_measurements:
            raise ValidationError(
                "Cirq simulate() selects a measurement trajectory; use numpy for exact branches."
            )
        from ..ir.compiler import decompose
        from .adapters.cirq import to_cirq

        engine = self._engine([circuit], options)
        import cirq

        return engine.simulate(
            to_cirq(decompose(circuit).with_global_phase(0)),
            qubit_order=cirq.LineQubit.range(circuit.num_qubits),
        ).final_density_matrix

    def expectations_batch(self, circuits, observables, *, options):
        from ..sim.batch import _observables

        observables = _observables(observables, circuits, allow_sparse=True)
        if not circuits:
            return np.empty((0, len(observables)))
        if any(c.parameters for c in circuits):
            raise ValidationError("Cirq expectations require fully bound circuits.")
        if any(c.has_measurements for c in circuits):
            from ..sim.dense import _TensorOps
            from ..sim.density import _expectations_from_density, density_matrix

            rows = []
            for c in circuits:
                rho = density_matrix(
                    c,
                    backend=self,
                    max_qubits=options.max_qubits,
                    max_memory_mb=options.max_memory_mb,
                    max_branches=options.max_branches,
                )
                rows.append(
                    _expectations_from_density(rho, observables, c.num_qubits, _TensorOps())
                )
            return np.asarray(rows)
        from ..ir.compiler import decompose
        from ..sim.dense import _TensorOps
        from ..sim.density import _expectations_from_density
        from .adapters.cirq import to_cirq

        engine = self._engine(circuits, options)
        import cirq

        rows = []
        for circuit in circuits:
            rho = engine.simulate(
                to_cirq(decompose(circuit).with_global_phase(0)),
                qubit_order=cirq.LineQubit.range(circuit.num_qubits),
            ).final_density_matrix
            rows.append(
                _expectations_from_density(rho, observables, circuit.num_qubits, _TensorOps())
            )
        return np.asarray(rows)

    def sample_batch(self, circuits, shots, *, options):
        from ..ir.compiler import decompose
        from ..runtime._validation import validate_shots
        from .adapters._cirq_control import remap_storage_block
        from .adapters.cirq import to_cirq

        shots = validate_shots(shots)
        if not circuits:
            return []
        if any(c.parameters for c in circuits):
            raise ValidationError("Cirq sampling requires fully bound circuits.")
        engine = self._engine(circuits, options)
        # Cirq records measurement events separately, whereas IR clbits are
        # storage. Rename each event before native execution, then apply writes in order.
        rows = []
        for circuit in circuits:
            operations, events = [], []
            if any(b.has_measurements for _, op in circuit.walk_operations() for b in op.blocks):
                from ..errors import conversion_error

                raise conversion_error(
                    "CONTROL_FLOW_UNSUPPORTED",
                    "Cirq cannot preserve an atomic feedback body containing measurement.",
                )
            if any(op.name == "classical_set" for _, op in circuit.walk_operations()):
                from ..errors import conversion_error

                raise conversion_error(
                    "CLASSICAL_STORE_UNSUPPORTED",
                    "Cirq does not support classical bit store operations.",
                )
            latest = {}

            for op in circuit.operations:
                if op.name == "measure":
                    key = f"c{len(events)}"
                    operations.append(replace(op, clbits=(len(events),)))
                    latest[op.clbits[0]] = len(events)
                    events.append((key, op.clbits[0]))
                elif op.name == "if_else":
                    # All writes are top-level. A condition reads the latest
                    # event for each storage bit, never the final event mapping.
                    block = replace(circuit, operations=(op,))
                    operations.extend(remap_storage_block(block, latest, len(events)).operations)
                elif op.name != "barrier":
                    operations.append(op)
            if not events:
                from ..ir.core import Operation

                for q in range(circuit.num_qubits):
                    operations.append(Operation("measure", (q,), clbits=(q,)))
                    events.append((f"c{q}", q))
            portable = replace(circuit, operations=tuple(operations), num_clbits=len(events))
            native = to_cirq(decompose(portable).with_global_phase(0))
            result = engine.run(native, repetitions=shots)
            width = circuit.num_clbits if circuit.has_measurements else circuit.num_qubits
            bits = np.zeros((shots, width), dtype=np.uint8)
            for key, bit in events:
                bits[:, bit] = result.measurements[key][:, 0]
            counts = {}
            for row in bits:
                key = "".join(str(int(bit)) for bit in row)
                counts[key] = counts.get(key, 0) + 1
            rows.append(counts)
        return rows


@dataclass(frozen=True)
class OpenQASM3QPUBackend:
    """Universal OpenQASM 3 QPU backend adapter with optional transpilation and M3 mitigation.

    Wraps any caller-supplied OpenQASM 3 submission function ``submit_fn(qasm3_programs, shots)``
    returning a sequence of measurement count mappings (one per circuit), so cloud or on-premise
    QPUs (Amazon Braket, IonQ, Rigetti, Quantinuum, or custom hardware) plug directly into
    ``QPUBackend``, ``PriorityBackend``, ``CostAwareBackend``, and ``UnifiedExecutor``.
    """

    submit_fn: object
    name: str = "openqasm3-qpu"
    max_qubits: int | None = None
    target: object = None
    optimization_level: int = 1
    readout_mitigator: object = None
    shots: int = 1024
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            device_type="QPU",
            native_sampling=True,
            native_expectations=True,
            exact_expectations=False,
            bounded_expectations=False,
            sparse_observables=True,
        )
    )

    def __post_init__(self):
        if not callable(self.submit_fn):
            raise ValidationError("OpenQASM3QPUBackend requires a callable submit_fn.")
        if not isinstance(self.name, str) or not self.name:
            raise ValidationError("OpenQASM3QPUBackend name must be a non-empty string.")
        if isinstance(self.shots, bool) or not isinstance(self.shots, int) or self.shots <= 0:
            raise ValidationError("OpenQASM3QPUBackend shots must be a positive integer.")
        if self.max_qubits is not None:
            if (
                isinstance(self.max_qubits, bool)
                or not isinstance(self.max_qubits, int)
                or self.max_qubits <= 0
            ):
                raise ValidationError("max_qubits must be a positive integer or None.")
            object.__setattr__(
                self,
                "capabilities",
                replace(self.capabilities, max_qubits=self.max_qubits),
            )

    def is_available(self) -> bool:
        return callable(self.submit_fn)

    def with_shots(self, shots: int) -> "OpenQASM3QPUBackend":
        from ..runtime._validation import validate_shots

        return replace(self, shots=validate_shots(shots))

    def _compile_qasm3(self, circuit):
        from .conversion import convert

        work = circuit
        if self.target is not None:
            from .transpile import transpile

            work = transpile(work, self.target, optimization_level=self.optimization_level).circuit
        return convert(work, source="ir", target="openqasm3").value

    def sample_batch(self, circuits, shots, *, options=None):
        from ..runtime._validation import validate_shots

        n_shots = validate_shots(shots)
        if not circuits:
            return []
        if any(c.parameters for c in circuits):
            raise ValidationError("QPU sampling requires fully bound circuits.")
        if self.max_qubits is not None:
            for c in circuits:
                if c.num_qubits > self.max_qubits:
                    raise ValidationError(
                        f"Circuit requires {c.num_qubits} qubits, exceeding "
                        f"backend max_qubits={self.max_qubits}."
                    )
        prepared = []
        for c in circuits:
            work = c
            if self.target is not None and not any(op.name == "measure" for op in work.operations):
                if work.num_clbits < work.num_qubits:
                    from ..ir.core import Circuit as _IRCircuit

                    work = _IRCircuit(
                        work.num_qubits,
                        operations=work.operations,
                        num_clbits=work.num_qubits,
                        global_phase=work.global_phase,
                    )
                for q in range(work.num_qubits):
                    work = work.measure(q, q)
            prepared.append(work)
        qasm_batch = [self._compile_qasm3(c) for c in prepared]
        raw_results = list(self.submit_fn(qasm_batch, n_shots))
        if len(raw_results) != len(circuits):
            raise BackendJobError(
                f"QPU submit_fn returned {len(raw_results)} results for {len(circuits)} circuits.",
                stage="result",
            )
        if self.readout_mitigator is None:
            return [dict(r) for r in raw_results]
        mitigated_rows = []
        for counts in raw_results:
            probs = self.readout_mitigator.apply(dict(counts))
            clipped = {k: max(0.0, float(v)) for k, v in probs.items()}
            total = sum(clipped.values())
            if total <= 0.0:
                mitigated_rows.append(dict(counts))
            else:
                exact = [(k, v / total * n_shots) for k, v in clipped.items() if v > 0.0]
                floored = {k: int(val) for k, val in exact}
                rem = n_shots - sum(floored.values())
                if rem > 0:
                    order = sorted(
                        exact,
                        key=lambda kv: (kv[1] - int(kv[1]), kv[1]),
                        reverse=True,
                    )
                    for k, _ in order[:rem]:
                        floored[k] += 1
                mitigated_rows.append({k: v for k, v in floored.items() if v > 0})
        return mitigated_rows

    def expectations_batch(self, circuits, observables, *, options=None):
        from ..ir.observables import _pauli_terms
        from ..sim.batch import _observables

        if self.max_qubits is not None:
            for c in circuits:
                if c.num_qubits > self.max_qubits:
                    raise ValidationError(
                        f"Circuit requires {c.num_qubits} qubits, exceeding "
                        f"backend max_qubits={self.max_qubits}."
                    )
        observables = _observables(observables, circuits, allow_sparse=True)
        if not circuits:
            return np.empty((0, len(observables)), dtype=float)
        if any(c.parameters for c in circuits):
            raise ValidationError("QPU expectations require fully bound circuits.")
        if any(c.has_measurements for c in circuits):
            raise ValidationError(
                "QPU expectations require circuits without explicit measurements."
            )

        basis_circuits = []
        term_map = []
        for c_idx, circuit in enumerate(circuits):
            basis_index: dict[tuple[tuple[int, str], ...], int] = {}
            for o_idx, obs in enumerate(observables):
                for term in _pauli_terms(obs):
                    coeff = float(term.coefficient)
                    if coeff == 0.0:
                        continue
                    active = tuple(
                        (q, p) for q, p in enumerate(term.paulis) if p in ("X", "Y", "Z")
                    )
                    if not active:
                        term_map.append((c_idx, o_idx, -1, coeff, ()))
                        continue
                    if active not in basis_index:
                        rot = circuit
                        for q, p in active:
                            if p == "X":
                                rot = rot.h(q)
                            elif p == "Y":
                                rot = rot.sdg(q).h(q)
                        # Append terminal measurements in logical order BEFORE transpilation so
                        # topology routing remaps physical qubits while preserving clbit index q.
                        if rot.num_clbits < rot.num_qubits:
                            from ..ir.core import Circuit as _IRCircuit

                            rot = _IRCircuit(
                                rot.num_qubits,
                                operations=rot.operations,
                                num_clbits=rot.num_qubits,
                                global_phase=rot.global_phase,
                            )
                        for q in range(rot.num_qubits):
                            rot = rot.measure(q, q)
                        basis_index[active] = len(basis_circuits)
                        basis_circuits.append(rot)
                    term_map.append(
                        (c_idx, o_idx, basis_index[active], coeff, tuple(q for q, _ in active))
                    )

        counts_list = (
            self.sample_batch(basis_circuits, self.shots, options=options) if basis_circuits else []
        )
        out = np.zeros((len(circuits), len(observables)), dtype=float)
        for c_idx, o_idx, b_idx, coeff, qubits in term_map:
            if b_idx < 0:
                out[c_idx, o_idx] += coeff
                continue
            counts = counts_list[b_idx]
            tot = float(sum(counts.values()))
            if tot <= 0.0:
                continue
            exp_val = 0.0
            for bitstr, cnt in counts.items():
                parity = 1.0
                for q in qubits:
                    if q < len(bitstr) and bitstr[q] == "1":
                        parity = -parity
                exp_val += parity * (cnt / tot)
            out[c_idx, o_idx] += coeff * exp_val
        return out
