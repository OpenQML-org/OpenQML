"""Context-local admission of JAX's GPU without importing or requiring Torch."""

from collections import OrderedDict
from threading import RLock

import jax
import jax.numpy as jnp
import numpy as np

from ...compute.kernel import memory_budget
from ...errors import ValidationError
from ...runtime.backends import BackendCapabilities


class JAXNativeBackend:
    name = "jax-gpu"
    capabilities = BackendCapabilities(
        native_expectations=True,
        exact_expectations=True,
        deterministic_expectations=True,
        density_matrix=False,
        channels=True,
        reset=True,
        classical_control=True,
        mid_circuit_measurements=True,
        measurement_expectations=True,
        device_type="GPU",
    )

    def __init__(self):
        self._admitted = OrderedDict()
        self._lock = RLock()

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self._admitted = OrderedDict()
        self._lock = RLock()

    def is_available(self):
        return jax.default_backend() == "gpu"

    def admit(self, task, circuits, observables, *, options):
        if task != "expectations":
            raise ValidationError("The JAX native candidate admits expectation workloads.")
        from ...sim.batch import _observables

        observables = _observables(observables, circuits)
        if any(circuit.parameters for circuit in circuits):
            raise ValidationError("JAX backend execution requires fully bound circuits.")
        for circuit in circuits:
            self._layer(circuit, observables, options)

    def _layer(self, circuit, observables, options):
        from .jax import QuantumLayer

        key = (
            circuit,
            tuple(observables),
            options.max_qubits,
            memory_budget(options.max_memory_mb),
            options.max_branches,
        )
        with self._lock:
            if key not in self._admitted:
                self._admitted[key] = QuantumLayer(
                    circuit,
                    (),
                    (),
                    observables,
                    backend="jax",
                    max_qubits=options.max_qubits,
                    max_memory_mb=options.max_memory_mb,
                    max_branches=options.max_branches,
                )
            self._admitted.move_to_end(key)
            while len(self._admitted) > 16:
                self._admitted.popitem(last=False)
            return self._admitted[key]

    def expectations_batch(self, circuits, observables, *, options):
        from ...sim.batch import _observables

        observables = _observables(observables, circuits)
        if any(circuit.parameters for circuit in circuits):
            raise ValidationError("JAX backend execution requires fully bound circuits.")
        if not circuits:
            return np.empty((0, len(observables)))
        empty = jnp.empty((0,))
        return np.stack(
            [np.asarray(self._layer(c, observables, options)(empty, empty)) for c in circuits]
        )
