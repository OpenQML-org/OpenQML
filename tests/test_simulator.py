import math

import numpy as np
import pytest

from openqml import (
    Circuit,
    Hamiltonian,
    Parameter,
    PauliString,
    ResourceError,
    ValidationError,
    execute,
    expectation,
    get_backend,
    sample,
    statevector,
)
from tests._comparison import arrays_close, arrays_equal


@pytest.mark.parametrize("name", ["numpy", "cpu"])
def test_local_backend_objects_honor_batch_shapes(name):
    backend = get_backend(name)
    circuit = Circuit(1).x(0)
    states = statevector(circuit, batch_shape=(2, 3), backend=backend)
    if states.shape != (2, 3, 2):
        pytest.fail("Unexpected result.")
    noisy = circuit.bit_flip(1, 0)
    values = expectation(noisy, PauliString("Z"), batch_shape=(2, 3), backend=backend)
    if not arrays_equal(values, np.ones((2, 3))):
        pytest.fail("Numerical results differ.")


def test_bell_entanglement_and_observables():
    circuit = Circuit(2).h(0).cx(0, 1)
    if not arrays_close(statevector(circuit), [1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)]):
        pytest.fail("Numerical results differ.")
    for paulis, expected in [("ZI", 0), ("ZZ", 1), ("XX", 1), ("YY", -1)]:
        if expectation(circuit, PauliString(paulis)) != pytest.approx(expected):
            pytest.fail("Unexpected result.")
    observable = Hamiltonian((PauliString("XX", 0.4), PauliString("YY", 0.2)))
    if expectation(circuit, observable) != pytest.approx(0.2):
        pytest.fail("Unexpected result.")


def test_wire_order_reversed_controls_and_ccx():
    if not arrays_close(statevector(Circuit(3).x(0)), np.eye(8)[4]):
        pytest.fail("Numerical results differ.")
    if not arrays_close(statevector(Circuit(3).x(2).cx(2, 0)), np.eye(8)[5]):
        pytest.fail("Numerical results differ.")
    if not arrays_close(statevector(Circuit(3).x(2).x(0).ccx(2, 0, 1)), np.eye(8)[7]):
        pytest.fail("Numerical results differ.")


def test_single_density_execution_rejects_parameter_batches():
    from openqml.sim.density import execute_density

    circuit = Circuit(1).ry(Parameter("angle"), 0).phase_damping(0.2, 0)
    with pytest.raises(ValidationError, match="finite real scalar"):
        execute_density(circuit, {"angle": [0.1, 0.2]})
    result = execute_density(circuit, {"angle": 0.2})
    if not arrays_close(np.trace(result.density_matrix), 1):
        pytest.fail("Numerical results differ.")


def test_measurement_mapping_seed_and_overwrite():
    circuit = Circuit(3).x(0).measure(0, 2).measure(1, 0)
    result = execute(circuit, shots=27, seed=3)
    if result.counts != {"001": 27}:
        pytest.fail("Unexpected result.")
    if result.statevector is not None:
        pytest.fail("Unexpected result.")
    if sample(Circuit(2).x(0).measure(0, 0).measure(1, 0), 19) != {"0": 19}:
        pytest.fail("Unexpected result.")
    bell = Circuit(2).h(0).cx(0, 1).measure_all()
    counts = sample(bell, 1000, seed=19)
    if not (set(counts) == {"00", "11"} and sum(counts.values()) == 1000):
        pytest.fail("Unexpected result.")
    if counts != sample(bell, 1000, seed=19):
        pytest.fail("Unexpected result.")


def test_execution_rejects_unsupported_measurement_and_bad_limits():
    with pytest.raises(ValidationError):
        statevector(Circuit(1).measure_all())
    if sample(Circuit(1).measure(0).x(0), 10) != {"0": 10}:
        pytest.fail("Unexpected result.")
    for shots in (0, -1, 1.5, True):
        with pytest.raises(ValidationError):
            execute(Circuit(1), shots=shots)
    with pytest.raises(ResourceError):
        statevector(Circuit(100_000))
    with pytest.raises(ResourceError):
        statevector(Circuit(8), max_memory_mb=0.001)
    with pytest.raises(ValidationError):
        expectation(Circuit(2), PauliString("Z"))


@pytest.mark.parametrize("gate", ["rx", "ry", "rz", "p", "rxx", "ryy", "rzz"])
def test_rotation_inverse(gate):
    q = (0, 2) if len(gate) == 3 else (1,)
    circuit = Circuit(3).h(0).ry(0.71, 1).cx(1, 2)
    roundtrip = circuit.gate(gate, *q, params=(0.72,)).gate(gate, *q, params=(-0.72,))
    if not arrays_close(statevector(roundtrip), statevector(circuit), atol=1e-14):
        pytest.fail("Numerical results differ.")


def test_symbolic_global_phase_multiplies_the_full_state():
    circuit = Circuit(3).h(0).ry(0.71, 1).cx(1, 2)
    phase = circuit.with_global_phase(Parameter("phase"))
    if not arrays_close(
        statevector(phase, {"phase": math.pi / 3}), statevector(circuit) * np.exp(1j * math.pi / 3)
    ):
        pytest.fail("Numerical results differ.")
