"""Optional CPU Clifford readouts and sampling with Stim."""

from dataclasses import dataclass
from importlib.util import find_spec

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..interop.adapters._common import dependency
from ..ir.compiler import _check_circuit_limits
from ..ir.core import UNITARY_GATES
from ..ir.observables import _pauli_sites, _pauli_terms
from ..runtime._validation import validate_shots
from ..runtime.backends import BackendCapabilities

_GATES = {
    "id": "I",
    "h": "H",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "s": "S",
    "sdg": "S_DAG",
    "sx": "SQRT_X",
    "sxdg": "SQRT_X_DAG",
    "cx": "CX",
    "cy": "CY",
    "cz": "CZ",
    "swap": "SWAP",
    "measure": "M",
    "reset": "R",
    "bit_flip": "X_ERROR",
    "phase_flip": "Z_ERROR",
    "depolarizing": "DEPOLARIZE1",
}
_NOISE = {"bit_flip", "phase_flip", "depolarizing"}


@dataclass(frozen=True)
class StimBackend:
    name: str = "stim"
    capabilities = BackendCapabilities(
        gates=frozenset(_GATES) & UNITARY_GATES,
        native_expectations=True,
        native_sampling=True,
        sparse_observables=True,
        deterministic_expectations=True,
        exact_expectations=True,
        channels=True,
        reset=True,
        mid_circuit_measurements=True,
        classical_writes=True,
    )

    def is_available(self):
        return find_spec("stim") is not None

    def _circuit(self, sdk, circuit, options, *, sampling):
        _check_circuit_limits(circuit)
        if circuit.parameters or (circuit.has_effects and not sampling):
            raise ValidationError("Stim expectations require a bound unitary Clifford circuit.")
        if options.max_qubits is not None and circuit.num_qubits > options.max_qubits:
            raise ResourceError("Circuit exceeds the requested Stim qubit limit.")
        native = sdk.Circuit()
        writes, measured = {}, 0
        for op in circuit.operations:
            if op.name == "barrier":
                continue
            if op.name == "classical_set":
                writes[op.clbits[0]] = str(int(op.params[0].constant))
                continue
            name = _GATES.get(op.name)
            if name is None:
                raise ValidationError(f"Stim cannot execute gate {op.name!r}.")
            if op.name in _NOISE:
                from .dense import _TensorOps
                from .density import _probability

                p = float(_probability(op.params[0].evaluate({}), _TensorOps()))
                native.append(name, op.qubits, p)
            else:
                native.append(name, op.qubits)
            if op.name == "measure":
                writes[op.clbits[0]] = measured
                measured += 1
        if sampling and not circuit.has_classical_outputs:
            native.append("M", range(circuit.num_qubits))
            return native, dict(enumerate(range(circuit.num_qubits)))
        return native, writes

    def expectations_batch(self, circuits, observables, *, options):
        from .batch import _observables

        sdk = dependency("stim", "stim")
        observables = _observables(observables, circuits, allow_sparse=True)
        result = np.empty((len(circuits), len(observables)))
        for row, circuit in enumerate(circuits):
            width = circuit.num_qubits
            get_compute_kernel().admit(width * width + width * 8, options.max_memory_mb)
            native, _ = self._circuit(sdk, circuit, options, sampling=False)
            simulator = sdk.TableauSimulator()
            simulator.set_num_qubits(width)
            simulator.do(native)

            for column, observable in enumerate(observables):
                total = 0.0
                for term in _pauli_terms(observable):
                    word = sdk.PauliString(width)
                    for q, pauli in _pauli_sites(term):
                        word[q] = pauli
                    total += term.coefficient * simulator.peek_observable_expectation(word)
                result[row, column] = total
        return result

    def sample_batch(self, circuits, shots, *, options):
        shots = validate_shots(shots)
        sdk = dependency("stim", "stim")
        children = np.random.SeedSequence(options.seed).spawn(len(circuits))
        output = []
        for circuit, child in zip(circuits, children, strict=True):
            native, writes = self._circuit(sdk, circuit, options, sampling=True)
            width = circuit.num_clbits if circuit.has_classical_outputs else circuit.num_qubits
            get_compute_kernel().admit(
                circuit.num_qubits**2 + shots * (native.num_measurements + 3 * width + 64),
                options.max_memory_mb,
                itemsize=1,
            )
            sampler = native.compile_sampler(seed=int(child.generate_state(1, dtype=np.uint64)[0]))
            records = sampler.sample(shots)
            values = np.zeros((shots, width), dtype=bool)
            for bit, source in writes.items():
                values[:, bit] = (source == "1") if isinstance(source, str) else records[:, source]
            packed = np.packbits(values, axis=-1)
            unique, counts = np.unique(packed, axis=0, return_counts=True)
            output.append(
                {
                    "".join("1" if bit else "0" for bit in np.unpackbits(row)[:width]): int(count)
                    for row, count in zip(unique, counts, strict=True)
                }
            )
        return output
