import numpy as np
import pytest

from openqml import (
    Circuit,
    Hamiltonian,
    HPCBatchSimulator,
    Parameter,
    PauliPropagationPlan,
    PauliString,
    QuantumProgram,
    density_matrix,
    execute_batch,
    expectation,
    expectations_batch,
    parameter_shift_jacobian,
    sample,
    statevector,
)
from openqml.sim import MPSBackend
from tests._comparison import arrays_close


def test_batched_numeric_execution_and_nonlinear_jacobian():
    c = Circuit(2).h(0).ry(Parameter("x").sin() * Parameter("w"), 1).crx(Parameter("x") ** 2, 0, 1)
    rows = [{"x": x, "w": 0.37} for x in [0.1, 0.2, 0.3, 0.4]]
    obs = (PauliString("XZ"), PauliString("ZZ"))
    batch = expectations_batch(c, obs, rows)
    results = execute_batch(c, rows)
    if len(results) != 4:
        pytest.fail("Unexpected result.")
    for i, row in enumerate(rows):
        for j, ob in enumerate(obs):
            if batch[i, j] != pytest.approx(expectation(c, ob, row), abs=1e-12):
                pytest.fail("Unexpected result.")
    jac = parameter_shift_jacobian(c, obs, rows)
    for i, row in enumerate(rows):
        for k, name in enumerate(c.parameters):
            plus, minus = dict(row), dict(row)
            plus[name] += 1e-6
            minus[name] -= 1e-6
            for j, ob in enumerate(obs):
                finite = (expectation(c, ob, plus) - expectation(c, ob, minus)) / 2e-6
                if jac[i, j, k] != pytest.approx(finite, abs=1e-8):
                    pytest.fail("Unexpected result.")


def test_native_engines_preserve_nonlocal_batched_readouts_and_gradients():
    theta = Parameter("theta")
    circuit = Circuit(3).ry(theta, 0).cx(0, 2).h(1).s(1)
    angles = np.array([0.2, -0.7])
    rows = [{"theta": float(angle)} for angle in angles]
    coupling = PauliString("XIX")
    observables = (coupling, Hamiltonian((PauliString("ZIZ", 2.0), PauliString("IYI", -0.5))))
    expected = np.stack((np.sin(angles), np.full_like(angles, 1.5)), axis=-1)
    hpc, mps = HPCBatchSimulator(), MPSBackend(max_bond_dimension=4)

    np.testing.assert_allclose(expectations_batch(circuit, observables, rows), expected, atol=1e-12)
    np.testing.assert_allclose(
        hpc.run_batch(circuit, rows, observables=observables), expected, atol=1e-12
    )
    vjp = hpc.vjp_batch(circuit, rows, observables, np.ones_like(expected))
    np.testing.assert_allclose(vjp[:, 0], np.cos(angles), atol=1e-12)
    plans = [PauliPropagationPlan(circuit, obs, tau=0.0, w_max=None) for obs in observables]
    for row, reference in zip(rows, expected, strict=True):
        bound = circuit.bind(row)
        pure = statevector(bound)
        np.testing.assert_allclose(density_matrix(bound), np.outer(pure, pure.conj()), atol=1e-12)
        np.testing.assert_allclose(mps.readout(bound, observables).values, reference, atol=1e-12)
        np.testing.assert_allclose(
            [plan.run(row).expectation for plan in plans], reference, atol=1e-12
        )


def test_mps_64_qubit_expectation_and_native_sampling_without_dense_outputs():
    pytest.importorskip("qiskit_aer")
    c = Circuit(64).h(0)
    for q in range(1, 64):
        c = c.cx(q - 1, q)
    if not (
        expectation(c, PauliString("Z" + "I" * 62 + "Z"), backend="aer-mps")
        == pytest.approx(1, abs=1e-10)
    ):
        pytest.fail("Unexpected result.")
    result = execute_batch(c, [{}], backend="aer-mps", shots=128, seed=17)[0]
    if not (result.probabilities is None and result.statevector is None):
        pytest.fail("Unexpected result.")
    if not (set(result.counts) <= {"0" * 64, "1" * 64} and sum(result.counts.values()) == 128):
        pytest.fail("Unexpected result.")


def test_native_mid_circuit_measurement_and_structured_program_execution():
    pytest.importorskip("qiskit_aer")
    c = Circuit(2).h(0).measure(0, 0).cx(0, 1).measure(1, 1)
    if not (set(sample(c, shots=128, backend="aer", seed=11)) <= {"00", "11"}):
        pytest.fail("Unexpected result.")
    from qiskit import QuantumCircuit

    q = QuantumCircuit(2, 2)
    q.h(0)
    q.measure(0, 0)
    with q.if_test((q.clbits[0], 1)):
        q.x(1)
    q.measure(1, 1)
    result = QuantumProgram.capture(q).run(shots=128, seed=3)
    if not (set(result.get_counts()) <= {"00", "11"}):
        pytest.fail("Unexpected result.")
    ir = QuantumProgram.capture(q).to_ir()
    if not (any(op.name == "if_else" for op in ir.operations)):
        pytest.fail("Unexpected result.")
    if not (set(sample(ir, 128, seed=3)) <= {"00", "11"}):
        pytest.fail("Unexpected result.")


def test_aer_expectation_batches_match_numpy_and_jacobians():
    pytest.importorskip("qiskit_aer")
    c = Circuit(2).h(0).ry(Parameter("x").sin(), 1).cp(Parameter("x") ** 2, 0, 1)
    rows = [{"x": 0.23}, {"x": -0.41}]
    obs = (PauliString("XZ"), PauliString("YY"))
    if not arrays_close(
        expectations_batch(c, obs, rows, backend="aer"),
        expectations_batch(c, obs, rows),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        parameter_shift_jacobian(c, obs, rows, backend="aer"),
        parameter_shift_jacobian(c, obs, rows),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")


def test_expectation_and_sampling_only_plugins_without_dense_state_contract():
    from openqml import BackendCapabilities, execute, register_backend, unregister_backend

    class Analytic:
        name = "analytic_readout"
        capabilities = BackendCapabilities(gates=frozenset({"ry"}), native_expectations=True)

        def expectations_batch(self, circuits, observables, *, options):
            return np.asarray([[np.cos(c.operations[0].params[0].constant)] for c in circuits])

    class Sampler:
        name = "direct_sampler"
        capabilities = BackendCapabilities(native_sampling=True, max_qubits=1)

        def sample_batch(self, circuits, shots, *, options):
            return [{"0": shots} for _ in circuits]

    register_backend(Analytic())
    register_backend(Sampler())
    try:
        c = Circuit(1).ry(Parameter("x"), 0)
        if not (
            expectation(c, PauliString("Z"), {"x": 0.37}, backend="analytic_readout")
            == pytest.approx(np.cos(0.37))
        ):
            pytest.fail("Unexpected result.")
        j = parameter_shift_jacobian(
            c, (PauliString("Z"),), ({"x": 0.37},), backend="analytic_readout"
        )
        if j[0, 0, 0] != pytest.approx(-np.sin(0.37), abs=1e-12):
            pytest.fail("Unexpected result.")
        if execute(Circuit(1), shots=5, backend="direct_sampler").counts != {"0": 5}:
            pytest.fail("Unexpected result.")
        from openqml import ResourceError

        with pytest.raises(ResourceError):
            execute(Circuit(2), shots=5, backend="direct_sampler")
    finally:
        unregister_backend("analytic_readout")
        unregister_backend("direct_sampler")
