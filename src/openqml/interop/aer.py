"""Qiskit Aer engines: batch jobs and native MPS readouts without dense state output."""

from collections import OrderedDict
from dataclasses import dataclass, field, fields, replace
from threading import RLock

import numpy as np

from ..errors import BackendError, ResourceError, ValidationError, _require_choice
from ..runtime.backends import BackendCapabilities


def _noisy_readouts(observables, width, noise_model, max_memory_mb):
    from ..compute.kernel import get_compute_kernel
    from ..ir.observables import SparseHamiltonian, SparsePauliString, _pauli_sites, _pauli_terms

    default, per_wire = (0.0, 1.0), {}
    for error in noise_model.to_dict().get("errors", ()):
        if error.get("type") != "roerror":
            continue
        probabilities = np.asarray(error["probabilities"])
        if probabilities.shape != (2, 2):
            raise ValidationError("Correlated Aer readout noise requires sampled measurements.")
        up, down = probabilities[0, 1], probabilities[1, 0]
        bias, contrast = float(down - up), float(1 - up - down)
        qubits = error.get("gate_qubits")
        if qubits:
            per_wire.update((q[0], (bias, contrast)) for q in qubits)
        else:
            default = bias, contrast
    if not per_wire and default == (0, 1):
        return observables

    budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
    result, used = [], 0
    for observable in observables:
        terms = []
        for term in _pauli_terms(observable):
            words = [((), term.coefficient)] if term.coefficient else []
            sites = _pauli_sites(term)
            for site in sites:
                bias, contrast = per_wire.get(site[0], default)
                if used + (128 + 32 * len(sites)) * len(words) * 2 > budget:
                    raise ResourceError("Aer readout-noise expansion exceeds max_memory_mb.")
                words = [
                    (support + extra, value * factor)
                    for support, value in words
                    for extra, factor in (((), bias), ((site,), contrast))
                    if factor
                ]
            used += sum(128 + 32 * len(support) for support, _ in words)
            if used > budget:
                raise ResourceError("Aer readout-noise expansion exceeds max_memory_mb.")
            terms.extend(SparsePauliString(width, support, value) for support, value in words)
        result.append(SparseHamiltonian(tuple(terms) or (SparsePauliString(width, (), 0),)))
    return tuple(result)


@dataclass(frozen=True)
class AerBackend:
    name: str = "aer"
    method: str = "statevector"
    max_parallel_threads: int = 1
    noise_model: object = None
    device: str = "CPU"
    parameter_batching: bool = True
    compile_cache_size: int = 8
    mps_truncation_threshold: float = 0.0
    mps_max_bond_dimension: int | None = None
    precision: str = "double"
    runtime_parameter_binding: bool = False
    _compiled: object = field(default_factory=OrderedDict, repr=False, compare=False)
    _compile_lock: object = field(default_factory=RLock, repr=False, compare=False)
    _cache_stats: dict = field(
        default_factory=lambda: {"hits": 0, "misses": 0}, repr=False, compare=False
    )
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            native_expectations=True,
            sparse_observables=True,
            native_sampling=True,
            mid_circuit_measurements=True,
            channels=True,
            reset=True,
            classical_control=True,
            runtime_loops=True,
        )
    )

    def __post_init__(self):
        from ..ir.core import integer
        from ..ir.parameters import real

        _require_choice(self.device, ("CPU",), "Aer device")
        _require_choice(self.precision, ("single", "double"), "Aer precision")
        _require_choice(
            self.method,
            (
                "automatic",
                "statevector",
                "density_matrix",
                "matrix_product_state",
                "stabilizer",
                "extended_stabilizer",
            ),
            "Aer method",
        )
        integer(self.max_parallel_threads, "max_parallel_threads")
        for name in ("parameter_batching", "runtime_parameter_binding"):
            if type(getattr(self, name)) is not bool:
                raise ValidationError(f"{name} must be a boolean.")
        object.__setattr__(
            self,
            "capabilities",
            replace(
                self.capabilities,
                device_type=self.device,
                deterministic_expectations=self.method != "extended_stabilizer",
                exact_expectations=self.method in {"statevector", "density_matrix", "stabilizer"},
            ),
        )
        integer(self.compile_cache_size, "compile_cache_size", 1)
        if real(self.mps_truncation_threshold) < 0:
            raise ValidationError("mps_truncation_threshold must be nonnegative.")
        if self.mps_max_bond_dimension is not None:
            integer(self.mps_max_bond_dimension, "mps_max_bond_dimension", 1)
        if self.method == "stabilizer":
            from ..ir._clifford import CLIFFORD_GATES

            object.__setattr__(
                self,
                "capabilities",
                replace(
                    self.capabilities,
                    gates=CLIFFORD_GATES,
                    channels=False,
                    deterministic_expectations=True,
                ),
            )
        if self.method == "extended_stabilizer":
            object.__setattr__(
                self,
                "capabilities",
                replace(
                    self.capabilities,
                    channels=False,
                    classical_control=False,
                    runtime_loops=False,
                    gates=frozenset(
                        {
                            "id",
                            "x",
                            "y",
                            "z",
                            "h",
                            "s",
                            "sdg",
                            "t",
                            "tdg",
                            "sx",
                            "sxdg",
                            "p",
                            "rx",
                            "ry",
                            "rz",
                            "cx",
                            "cz",
                            "swap",
                            "ccx",
                        }
                    ),
                ),
            )
        if self.method == "density_matrix":
            object.__setattr__(
                self, "capabilities", replace(self.capabilities, density_matrix=True)
            )
        if self.noise_model is not None and self.method != "density_matrix":
            raise ValidationError("Use method='density_matrix' for exact noisy Aer readouts.")

    def clear_cache(self):
        """Clear compiled topology/readout plans, e.g. after mutating a native noise model."""
        with self._compile_lock:
            self._compiled.clear()
            self._cache_stats.update(hits=0, misses=0)

    def __getstate__(self):
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if not item.name.startswith("_")
        }

    def __setstate__(self, state):
        self.__init__(**state)

    def execution_info(self):
        """Describe configured implementation sources without importing/probing Aer."""
        return {
            "engine": "qiskit-aer",
            "algorithm_owner": "Qiskit Aer",
            "kernel_provider": "qiskit-aer",
            "device": self.device,
            "method": self.method,
            "precision": self.precision,
            "execution_verified": False,
        }

    def is_available(self):
        """Query the installed native engine without submitting simulation work."""
        from ..errors import MissingDependencyError
        from .adapters._common import dependency

        try:
            engine = dependency("qiskit_aer", "aer").AerSimulator()
            return (
                self.device in engine.available_devices()
                and self.method in engine.available_methods()
            )
        except (MissingDependencyError, ImportError, OSError):
            return False

    def admit(self, task, circuits, observables, *, options):
        from ..runtime.backends import check_effects
        from ..sim.dense import _resource_check
        from ..sim.density import _resource_check as density_check

        if not self.is_available():
            raise ResourceError(
                f"Native Aer {self.device} execution is unavailable; install its matching runtime."
            )
        for circuit in circuits:
            for limit in (options.max_qubits, self.capabilities.max_qubits):
                if limit is not None and circuit.num_qubits > limit:
                    raise ResourceError("Circuit exceeds the requested qubit limit.")
            check_effects(circuit, self, expectation=task == "expectations")
            if task == "expectations" and circuit.has_effects and self.method != "density_matrix":
                raise ValidationError("Exact effectful Aer readouts require density_matrix.")
            if self.method == "density_matrix":
                density_check(circuit, options.max_qubits, options.max_memory_mb)
            elif (
                self.method == "statevector"
                or task == "statevector"
                or (self.method == "extended_stabilizer" and task == "expectations")
            ):
                _resource_check(circuit, options.max_qubits, options.max_memory_mb)

    def cache_info(self):
        with self._compile_lock:
            return {
                **self._cache_stats,
                "size": len(self._compiled),
                "maxsize": self.compile_cache_size,
            }

    @staticmethod
    def _signature(circuit):
        return (
            circuit.num_qubits,
            circuit.num_clbits,
            tuple(
                (op.name, op.qubits, op.clbits, op.matrix, len(op.params))
                for op in circuit.operations
            ),
        )

    def _parameter_batch(self, circuits, observables, options):
        batch = self._parameter_jobs(circuits, observables, options, "expectations", 1)
        if batch is None:
            return None
        result, repetitions = batch
        values = self._read_values(result, repetitions, len(observables))
        return np.repeat(values, len(circuits), axis=0) if repetitions == 1 else values

    def _parameter_jobs(self, circuits, observables, options, task, shots):
        from ..ir.core import UNITARY_GATES

        if self.method == "extended_stabilizer":
            return None
        # This cache deliberately excludes dynamic effects; do not equate circuits
        # whose conditional operation, channel, or classical writes may differ.
        allowed = UNITARY_GATES | {"barrier"}
        if task == "sampling":
            allowed |= {"measure"}
        for circuit in circuits:
            seen_measure = False
            for op in circuit.operations:
                if op.name not in allowed or op.condition is not None or op.blocks:
                    return None
                if op.name == "measure":
                    seen_measure = True
                elif seen_measure and op.name != "barrier":
                    return None
        signature = self._signature(circuits[0])
        if any(self._signature(c) != signature for c in circuits[1:]):
            return None
        engine = self._engine(options)
        if circuits[0].num_qubits > engine.num_qubits:
            engine.set_max_qubits(circuits[0].num_qubits)
        # Global phase is restored separately for statevectors. Readouts and
        # samples do not depend on it. Cache only a symbolic gate-angle topology.
        key = (
            self.method,
            self.device,
            self.precision,
            task,
            signature,
            tuple(observables),
        )
        with self._compile_lock:
            if key in self._compiled:
                compiled = self._compiled.pop(key)
                self._compiled[key] = compiled
                self._cache_stats["hits"] += 1
            else:
                from qiskit import transpile

                from ..ir.core import Circuit
                from ..ir.parameters import Parameter, expression
                from .adapters.qiskit import to_qiskit

                operations = tuple(
                    replace(
                        op,
                        params=tuple(
                            expression(Parameter(f"a_{i}_{j}")) for j in range(len(op.params))
                        ),
                    )
                    for i, op in enumerate(circuits[0].operations)
                )
                prototype = Circuit(
                    circuits[0].num_qubits, operations, num_clbits=circuits[0].num_clbits
                )
                if task == "sampling" and not prototype.has_classical_outputs:
                    prototype = prototype.measure_all()
                native = to_qiskit(prototype)
                if task == "statevector":
                    native.save_statevector()
                elif task == "expectations":
                    self._add_readouts(native, observables)
                from qiskit.transpiler.exceptions import TranspilerError

                try:
                    compiled = transpile(native, engine, optimization_level=0, num_processes=1)
                except TranspilerError as exc:
                    raise ValidationError(
                        f"Aer {self.method} could not lower the circuit: {exc}"
                    ) from exc
                self._compiled[key] = compiled
                while len(self._compiled) > self.compile_cache_size:
                    self._compiled.popitem(last=False)
                self._cache_stats["misses"] += 1
        if compiled.parameters:
            bindings = {}
            for parameter in compiled.parameters:
                _, i, j = parameter.name.split("_")
                bindings[parameter] = [
                    c.operations[int(i)].params[int(j)].constant for c in circuits
                ]
            if any(op.name in {"cp", "crx", "cry", "crz"} for op in circuits[0].operations):
                # Aer 0.18/Qiskit 2.6 can omit ControlledGate base parameters in
                # parameter_binds. Bind the cached native circuit instead; never
                # lower away gates that a native noise model may act on.
                jobs = [
                    compiled.assign_parameters({p: values[i] for p, values in bindings.items()})
                    for i in range(len(circuits))
                ]
                result = engine.run(jobs, shots=shots, seed_simulator=options.seed).result()
            else:
                result = engine.run(
                    compiled, parameter_binds=[bindings], shots=shots, seed_simulator=options.seed
                ).result()
            repetitions = len(circuits)
        elif task == "sampling":
            # Equal parameters do not imply equal stochastic samples.
            result = engine.run(
                [compiled] * len(circuits), shots=shots, seed_simulator=options.seed
            ).result()
            repetitions = len(circuits)
        else:
            result = engine.run(compiled, shots=shots, seed_simulator=options.seed).result()
            repetitions = 1
        if not result.success:
            raise BackendError(f"Aer parameter batch failed: {result.status}")
        return result, repetitions

    @staticmethod
    def _add_readouts(native, observables):
        from .adapters.qiskit import _pauli_operator

        for i, observable in enumerate(observables):
            operator = _pauli_operator(observable, native.num_qubits)
            native.save_expectation_value(operator, list(range(native.num_qubits)), label=f"e{i}")

    @staticmethod
    def _read_values(result, batch_size, num_observables):
        return np.asarray(
            [
                [float(np.real(result.data(i)[f"e{j}"])) for j in range(num_observables)]
                for i in range(batch_size)
            ]
        )

    def _engine(self, options):
        from .adapters._common import dependency

        aer = dependency("qiskit_aer", "aer")
        if self.device not in aer.AerSimulator().available_devices():
            raise ResourceError(
                f"Installed Aer cannot execute on {self.device}; no CPU fallback was selected."
            )
        settings = dict(
            precision=self.precision,
            fusion_enable=True,
            runtime_parameter_bind_enable=self.runtime_parameter_binding,
        )
        if self.method == "matrix_product_state":
            settings["matrix_product_state_truncation_threshold"] = self.mps_truncation_threshold
            settings["matrix_product_state_max_bond_dimension"] = self.mps_max_bond_dimension
        return aer.AerSimulator(
            method=self.method,
            noise_model=self.noise_model,
            device=self.device,
            max_parallel_threads=self.max_parallel_threads,
            max_memory_mb=max(1, int(np.ceil(options.max_memory_mb))),
            **settings,
        )

    def _run(self, circuits, options, shots=1):
        from .adapters._common import dependency

        engine = self._engine(options)
        transpile = dependency("qiskit", "qiskit").transpile
        from qiskit.transpiler.exceptions import TranspilerError

        width = max(c.num_qubits for c in circuits)
        if width > engine.num_qubits:
            engine.set_max_qubits(width)
        try:
            circuits = transpile(circuits, engine, optimization_level=0, num_processes=1)
        except TranspilerError as exc:
            raise ValidationError(f"Aer {self.method} could not lower the circuit: {exc}") from exc
        result = engine.run(circuits, shots=shots, seed_simulator=options.seed).result()
        if not result.success:
            raise BackendError(f"Aer failed: {result.status}")
        return result

    def run(self, circuit, *, options):
        return self.run_batch([circuit], options=options)[0]

    def run_batch(self, circuits, *, options):
        if not circuits:
            return []
        if any(c.parameters for c in circuits):
            raise ValidationError("Aer statevector execution requires fully bound circuits.")
        if self.method == "stabilizer":
            raise BackendError(
                "Stabilizer execution provides native readouts and samples, not dense state output."
            )
        if (
            self.noise_model is not None
            or self.method == "density_matrix"
            or any(c.has_effects for c in circuits)
        ):
            raise BackendError(
                "Mixed-state engines provide expectations/samples, not a pure statevector."
            )
        self.admit("statevector", circuits, (), options=options)

        cached = (
            self._parameter_jobs(circuits, (), options, "statevector", 1)
            if self.parameter_batching
            else None
        )
        if cached is None:
            jobs = []
            for circuit in circuits:
                native = self._native(circuit)
                native.save_statevector()
                jobs.append(native)
            result = self._run(jobs, options)
            repetitions = len(circuits)
        else:
            result, repetitions = cached
        states = []
        for i, circuit in enumerate(circuits):
            state = np.asarray(result.data(0 if repetitions == 1 else i)["statevector"])
            if cached is not None:
                phase = float(circuit.global_phase.evaluate({}))
                state = state * np.exp(1j * phase)
            states.append(
                state.reshape((2,) * circuit.num_qubits)
                .transpose(tuple(reversed(range(circuit.num_qubits))))
                .reshape(-1)
            )
        return states

    def _native(self, circuit):
        from .adapters.qiskit import to_qiskit

        if self.method != "extended_stabilizer":
            return to_qiskit(circuit)
        from ..ir.compiler import decompose
        from ..ir.core import Operation

        circuit = decompose(circuit, basis=self.capabilities.gates)
        operations, phase = [], circuit.global_phase
        for op in circuit.operations:
            if op.name not in {"rx", "ry", "rz"}:
                operations.append(op)
                continue
            before, after = {
                "rx": (("h",), ("h",)),
                "ry": (("sdg", "h"), ("h", "s")),
                "rz": ((), ()),
            }[op.name]
            operations.extend(Operation(gate, op.qubits) for gate in before)
            operations.append(Operation("p", op.qubits, op.params))
            operations.extend(Operation(gate, op.qubits) for gate in after)
            phase -= op.params[0] / 2
        return to_qiskit(replace(circuit, operations=tuple(operations), global_phase=phase))

    def run_density(self, circuit, *, options):
        from .adapters.qiskit import to_qiskit

        if self.method != "density_matrix":
            raise ValidationError("Use the aer-density method for exact density output.")
        if circuit.parameters:
            raise ValidationError("Aer density execution requires a fully bound circuit.")
        if circuit.has_measurements:
            raise ValidationError(
                "Aer samples measurement branches; use numpy for exact ensembles."
            )
        self.admit("density", (circuit,), (), options=options)
        native = to_qiskit(circuit)
        native.save_density_matrix(pershot=False)
        result = self._run([native], options, shots=1)
        rho = np.asarray(result.data(0)["density_matrix"])
        n = circuit.num_qubits
        axes = tuple(reversed(range(n))) + tuple(reversed(range(n, 2 * n)))
        return rho.reshape((2,) * (2 * n)).transpose(axes).reshape(rho.shape)

    def expectations_batch(self, circuits, observables, *, options):
        from ..sim.batch import _observables

        observables = _observables(observables, circuits, allow_sparse=True)
        if not circuits:
            return np.empty((0, len(observables)))
        if any(c.parameters for c in circuits):
            raise ValidationError("Aer expectations require fully bound circuits.")
        if self.noise_model is not None:
            observables = _noisy_readouts(
                observables, circuits[0].num_qubits, self.noise_model, options.max_memory_mb
            )
        self.admit("expectations", circuits, observables, options=options)
        if self.method == "extended_stabilizer":
            from ..sim.dense import _expectations_from_state, _TensorOps

            states = self.run_batch(circuits, options=options)
            return np.asarray(
                [
                    _expectations_from_state(s, observables, c.num_qubits, _TensorOps())
                    for s, c in zip(states, circuits, strict=True)
                ]
            )
        if any(c.has_effects for c in circuits):
            if self.method != "density_matrix":
                raise ValidationError(
                    "Use aer-density for exact effectful readouts, or ShotBackend for sampling."
                )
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
        if self.parameter_batching:
            values = self._parameter_batch(circuits, observables, options)
            if values is not None:
                return values

        from .adapters.qiskit import to_qiskit

        jobs = []
        for circuit in circuits:
            native = to_qiskit(circuit)
            self._add_readouts(native, observables)
            jobs.append(native)
        result = self._run(jobs, options)
        return self._read_values(result, len(circuits), len(observables))

    def sample_batch(self, circuits, shots, *, options):
        from ..runtime._validation import validate_shots

        shots = validate_shots(shots)
        if not circuits:
            return []
        if any(c.parameters for c in circuits):
            raise ValidationError("Aer sampling requires fully bound circuits.")
        self.admit("sampling", circuits, (), options=options)

        cached = (
            self._parameter_jobs(circuits, (), options, "sampling", shots)
            if self.parameter_batching
            else None
        )
        widths = [c.num_clbits if c.has_classical_outputs else c.num_qubits for c in circuits]
        if cached is None:
            jobs = []
            for circuit in circuits:
                if not circuit.has_classical_outputs:
                    circuit = circuit.measure_all()
                native = self._native(circuit)
                if not circuit.has_measurements:
                    from qiskit.circuit import ClassicalRegister

                    # Aer omits its counts field for stores alone. A terminal
                    # read on a fresh bit makes it materialize classical memory.
                    probe = ClassicalRegister(1, "openqml_readout")
                    native.add_register(probe)
                    native.measure(native.qubits[0], probe[0])
                jobs.append(native)
            result = self._run(jobs, options, shots=shots)
        else:
            result, _ = cached
        counts = []
        for i, width in enumerate(widths):
            row = {}
            for key, value in result.get_counts(i).items():
                label = key.replace(" ", "")[::-1][:width]
                row[label] = row.get(label, 0) + int(value)
            counts.append(row)
        return counts
