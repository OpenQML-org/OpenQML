from dataclasses import dataclass, field

import numpy as np
import pytest

from openqml import (
    BackendCapabilities,
    BackendError,
    Circuit,
    ConversionError,
    Parameter,
    PauliString,
    ResourceError,
    ValidationError,
    execute,
    expectation,
    list_backends,
    parameter_shift,
    register_backend,
    statevector,
    unregister_backend,
)
from tests._comparison import arrays_close


@dataclass
class RecordingBackend:
    name: str = "recording"
    capabilities: BackendCapabilities = BackendCapabilities(gates=frozenset({"p", "ry", "cx"}))
    calls: list = field(default_factory=list)

    def run(self, circuit, *, options):
        self.calls.append((circuit, options))
        return statevector(
            circuit, max_qubits=options.max_qubits, max_memory_mb=options.max_memory_mb
        )


def test_custom_backend_gets_bound_lowered_unitary_circuit():
    backend = RecordingBackend()
    circuit = Circuit(3).h(2).crx(Parameter("theta"), 2, 0).barrier().measure(0, 1)
    result = execute(circuit, {"theta": 0.51}, backend=backend, shots=300, seed=19)
    lowered, options = backend.calls[0]
    if not (not lowered.parameters and not lowered.has_measurements):
        pytest.fail("Unexpected result.")
    if not ({op.name for op in lowered.operations} <= {"p", "ry", "cx"}):
        pytest.fail("Unexpected result.")
    if options.seed != 19:
        pytest.fail("Unexpected result.")
    if not (result.backend == "recording" and result.statevector is None):
        pytest.fail("Unexpected result.")
    reference = execute(circuit, {"theta": 0.51}, shots=300, seed=19)
    if sum(result.counts.values()) != 300:
        pytest.fail("Unexpected result.")
    if not (set(result.counts) <= {"00", "01"}):
        pytest.fail("Unexpected result.")
    repeated = execute(circuit, {"theta": 0.51}, backend=backend, shots=300, seed=19)
    if repeated.counts != result.counts:
        pytest.fail("Unexpected result.")
    if not arrays_close(result.probabilities, reference.probabilities, atol=1e-12):
        pytest.fail("Numerical results differ.")


def test_registration_is_explicit_reversible_and_protects_builtins():
    backend = RecordingBackend()
    register_backend(backend)
    try:
        if not ("recording" in list_backends() and not backend.calls):
            pytest.fail("Unexpected result.")
        execute(Circuit(1).h(0), backend="recording")
        if len(backend.calls) != 1:
            pytest.fail("Unexpected result.")
        with pytest.raises(ValidationError, match="already registered"):
            register_backend(backend)
        with pytest.raises(ValidationError, match="cannot be replaced"):
            register_backend(RecordingBackend(name="numpy"), replace=True)
    finally:
        if unregister_backend("recording") is not backend:
            pytest.fail("Unexpected result.")
    if "recording" in list_backends():
        pytest.fail("Unexpected result.")
    with pytest.raises(ValidationError, match="Unknown backend"):
        execute(Circuit(1), backend="recording")


@pytest.mark.parametrize(
    "bad_state",
    [
        np.ones(3),
        np.ones((2, 2)),
        np.array([np.nan, 0]),
        np.array([2, 0]),
        np.array([np.sqrt(1.000005), 0]),
        np.array([1e308, 0]),
    ],
)
def test_invalid_backend_results_are_rejected(bad_state):
    class Broken:
        name, capabilities = "broken", BackendCapabilities()

        def run(self, circuit, *, options):
            return bad_state

    with pytest.raises(BackendError):
        execute(Circuit(1), backend=Broken())


def test_backend_capability_and_execution_errors():
    small = RecordingBackend(capabilities=BackendCapabilities(max_qubits=1))
    with pytest.raises(ResourceError, match="supports at most"):
        execute(Circuit(2), backend=small)
    narrow = RecordingBackend(capabilities=BackendCapabilities(gates=frozenset({"p"})))
    with pytest.raises(ConversionError, match="DECOMPOSITION_UNAVAILABLE"):
        execute(Circuit(2).cx(0, 1), backend=narrow)
    with pytest.raises(ValidationError):
        register_backend(object())

    class Failed:
        name, capabilities = "failed", BackendCapabilities()

        def run(self, circuit, *, options):
            raise RuntimeError("sample failure")

    with pytest.raises(BackendError, match="sample failure"):
        execute(Circuit(1), backend=Failed())


def test_external_expectation_and_shift_gradient_share_backend_contract():
    backend = RecordingBackend()
    circuit = Circuit(2).h(0).crx(Parameter("theta"), 0, 1)
    observable, theta = PauliString("XI"), 0.73
    value = expectation(circuit, observable, {"theta": theta}, backend=backend)
    gradient = parameter_shift(circuit, observable, {"theta": theta}, backend=backend)
    if value != pytest.approx(np.cos(theta / 2), abs=1e-12):
        pytest.fail("Unexpected result.")
    if gradient["theta"] != pytest.approx(-np.sin(theta / 2) / 2, abs=1e-12):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("framework", ["qiskit", "pennylane", "cirq"])
def test_builtin_execution_ignores_scheduling_barriers(framework):
    pytest.importorskip(framework)
    circuit = Circuit(2).h(0).barrier().cx(0, 1)
    if not arrays_close(
        execute(circuit, backend=framework).statevector, statevector(circuit), atol=1e-12
    ):
        pytest.fail("Numerical results differ.")


def test_expectations_batch_honors_runtime_context_scoped_backend() -> None:
    import numpy as np

    from openqml.ir import Circuit, PauliString
    from openqml.runtime import runtime_context
    from openqml.runtime.backends import BackendCapabilities
    from openqml.sim.batch import expectations_batch

    class _DummyCPUBackend:
        name = "dummy_cpu"
        capabilities = BackendCapabilities(
            device_type="CPU",
            native_expectations=True,
            max_qubits=16,
        )

        def __init__(self) -> None:
            self.calls = 0

        def expectations_batch(self, circuits, observables, options=None):
            self.calls += 1
            return np.full((len(circuits), len(observables)), 0.42, dtype=np.float64)

    c = Circuit(2).h(0).cx(0, 1)
    obs = [PauliString("ZZ")]
    db = _DummyCPUBackend()
    with runtime_context(backend=db):
        out_auto = expectations_batch(c, obs, [{}], backend="auto")
        out_explicit = expectations_batch(c, obs, [{}], backend=db)
    assert db.calls == 2
    assert np.allclose(out_auto, [[0.42]])
    assert np.allclose(out_explicit, [[0.42]])


def test_fusion_program_preserves_device_blocks_under_torch_compile() -> None:
    from unittest.mock import patch

    from openqml.ir import Operation
    from openqml.sim import _fusion

    ops = (
        Operation("z", (0,)),
        Operation("s", (1,)),
        Operation("t", (2,)),
        Operation("rz", (3,), (0.5,)),
    )
    with patch.object(_fusion, "_torch_compiling", return_value=True):
        prog_a = _fusion.fusion_program(ops, 4, phase_blocks=False, device_blocks=True)
        prog_b = _fusion.fusion_program(ops, 4, phase_blocks=True, device_blocks=True)
    for prog in (prog_a, prog_b):
        assert len(prog.groups) == 1
        assert type(prog.groups[0]).__name__ == "DiagonalGroup"
        assert len(prog.groups[0].terms) == 4
