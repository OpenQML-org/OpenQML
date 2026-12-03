from types import SimpleNamespace

import numpy as np
import pytest

from openqml import (
    Circuit,
    CirqDensityBackend,
    ExecutionOptions,
    Hamiltonian,
    Parameter,
    PauliString,
    QiskitEstimatorBackend,
    QiskitSamplerBackend,
    ResourceError,
    SparseHamiltonian,
    SparsePauliString,
    estimate,
    expectation,
    expectations_batch,
    parameter_shift_jacobian,
    sample,
)
from tests._comparison import arrays_close, arrays_equal, tensors_close


def test_aer_v2_keeps_each_parameter_free_batch_row():
    pytest.importorskip("qiskit_aer")
    from qiskit_aer.primitives import EstimatorV2, SamplerV2

    circuits = [Circuit(1).x(0)] * 3
    options = ExecutionOptions()
    sampler = QiskitSamplerBackend(SamplerV2())
    if sampler.sample_batch(circuits, 20, options=options) != [{"1": 20}] * 3:
        pytest.fail("Every parameter-free sampler row must execute.")
    estimator = QiskitEstimatorBackend(EstimatorV2())
    values = estimator.expectations_batch(
        circuits, (PauliString("Z"), PauliString("X")), options=options
    )
    if not arrays_close(values, [[-1, 0]] * 3):
        pytest.fail("Every parameter-free estimator row must preserve its observables.")


def test_estimator_omits_zero_columns_and_preserves_result_order():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorEstimator

    calls = []
    estimator = StatevectorEstimator()

    def submit(pubs, **options):
        calls.append(len(pubs[0][1]))
        return estimator.run(pubs, **options)

    backend = QiskitEstimatorBackend(SimpleNamespace(run=submit))
    circuits = (Circuit(2), Circuit(2).x(1))
    zero = Hamiltonian((PauliString("IZ", 0.0),))
    sparse = SparseHamiltonian(
        (SparsePauliString(2, {1: "Z"}, 0.5), SparsePauliString(2, {}, 0.25))
    )
    options = ExecutionOptions()
    if not arrays_equal(backend.expectations_batch(circuits, (zero,), options=options), [[0], [0]]):
        pytest.fail("Numerical results differ.")
    if calls:
        pytest.fail("Unexpected result.")
    result = backend.expectations_batch(circuits, (zero, sparse, zero), options=options)
    if not arrays_close(result, [[0, 0.75, 0], [0, -0.25, 0]]):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        expectations_batch(circuits, (zero, sparse, zero), backend=backend), result
    ):
        pytest.fail("Numerical results differ.")
    if expectation(circuits[1], sparse, backend=backend) != pytest.approx(-0.25):
        pytest.fail("Unexpected result.")
    if calls != [1, 1, 1]:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("value", [1.02, np.nan, np.inf, 1j])
def test_mitigated_estimator_contract_only_relaxes_spectral_bounds(value):
    pytest.importorskip("qiskit")
    from openqml import BackendError, expectations

    class Estimator:
        def run(self, pubs, **options):
            result = [SimpleNamespace(data=SimpleNamespace(evs=np.array([[value]])))]
            return SimpleNamespace(result=lambda: result, job_id=lambda: "mitigated-test")

    circuit, observables = Circuit(1), (PauliString("Z"),)
    with pytest.raises(BackendError):
        expectations_batch(circuit, observables, backend=QiskitEstimatorBackend(Estimator()))
    statistical = QiskitEstimatorBackend(Estimator()).with_shots(100)
    if value == 1.02:
        if not arrays_close(
            expectations_batch(circuit, observables, backend=statistical), [[value]]
        ):
            pytest.fail("Statistical estimators can fluctuate past the spectral boundary.")
    else:
        with pytest.raises(BackendError):
            expectations_batch(circuit, observables, backend=statistical)
    backend = QiskitEstimatorBackend(Estimator(), mitigated=True)
    if value == 1.02:
        if not arrays_close(expectations_batch(circuit, observables, backend=backend), [[value]]):
            pytest.fail("Numerical results differ.")
        if not arrays_close(expectations(circuit, observables, backend=backend), [value]):
            pytest.fail("Numerical results differ.")
        if backend.with_shots(100).capabilities.bounded_expectations:
            pytest.fail("Unexpected result.")
    else:
        with pytest.raises(BackendError):
            expectations_batch(circuit, observables, backend=backend)


def test_mitigated_receipt_recovery_preserves_estimate_contract_without_resubmission():
    pytest.importorskip("qiskit")
    from openqml import BackendJobError, RecoveryPolicy, recover_job

    class Job:
        ready = False

        def job_id(self):
            return "retained-mitigated-job"

        def result(self):
            if not self.ready:
                raise TimeoutError("pending")
            return [SimpleNamespace(data=SimpleNamespace(evs=np.array([[1.03]])))]

    job = Job()
    submissions = []

    def submit(pubs, **options):
        submissions.append(pubs)
        return job

    backend = QiskitEstimatorBackend(
        SimpleNamespace(run=submit), mitigated=True, recovery=RecoveryPolicy(max_attempts=1)
    )
    with pytest.raises(BackendJobError) as failure:
        expectations_batch(Circuit(1), (PauliString("Z"),), backend=backend)
    receipt = failure.value.pending.to_dict()
    job.ready = True
    if not arrays_close(recover_job(receipt, lambda identifier: job), [[1.03]]):
        pytest.fail("Numerical results differ.")
    if len(submissions) != 1:
        pytest.fail("Unexpected result.")


def test_statevector_estimator_default_precision_preserves_noisy_values():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorEstimator

    estimator = QiskitEstimatorBackend(StatevectorEstimator(default_precision=0.1, seed=0))
    result = expectations_batch(Circuit(1), PauliString("Z"), backend=estimator)
    if not 1 < result[0, 0] < 1.8:
        pytest.fail("The provider's statistical estimate must reach the caller.")


def test_unusable_submitted_job_is_not_reported_as_unsubmitted():
    from openqml import BackendJobError, RecoveryPolicy, ValidationError
    from openqml.interop.providers import _submit_job
    from openqml.runtime.recovery import recovery_context

    submissions = []

    def submit():
        submissions.append(1)

    def run():
        return _submit_job(submit, None, {}, "test-provider", None)

    with pytest.raises(ValidationError), recovery_context(object()):
        run()
    if submissions:
        pytest.fail("Invalid recovery options must fail before provider submission.")
    with recovery_context(RecoveryPolicy()), pytest.raises(BackendJobError) as error:
        run()
    if error.value.submitted is not True or len(submissions) != 1:
        pytest.fail("An unusable provider response does not establish that the job was free.")


def test_statistical_shot_quotes_and_transient_job_lookup_preserve_receipts():
    pytest.importorskip("qiskit")
    from openqml import RecoveryPolicy, recover_job

    job = SimpleNamespace(
        job_id=lambda: "statistical-id",
        result=lambda: [SimpleNamespace(data=SimpleNamespace(evs=np.array([[0.97]])))],
    )
    backend = QiskitEstimatorBackend(SimpleNamespace(run=lambda *a, **k: job)).with_shots(100)
    pending = backend.submit_expectations(Circuit(1), (PauliString("Z"),))
    if not arrays_equal(pending.result(), [[0.97]]):
        pytest.fail("Numerical results differ.")
    calls = []

    def load(identifier):
        calls.append(identifier)
        if len(calls) == 1:
            raise ConnectionError("transient lookup failure")
        return job

    policy = RecoveryPolicy(max_attempts=2, initial_delay=0)
    if not arrays_equal(recover_job(pending.to_dict(), load, recovery=policy), [[0.97]]):
        pytest.fail("Numerical results differ.")
    if calls != ["statistical-id", "statistical-id"]:
        pytest.fail("Unexpected result.")


def test_aer_rejects_unbound_batches_and_handles_extended_sampling():
    pytest.importorskip("qiskit_aer")
    from openqml import AerBackend, ValidationError

    options = ExecutionOptions(max_qubits=1, seed=3)
    with pytest.raises(ValidationError, match="fully bound"):
        AerBackend().expectations_batch(
            [Circuit(1).ry(Parameter("a"), 0)], (PauliString("Z"),), options=options
        )
    native = AerBackend(method="extended_stabilizer", max_parallel_threads=1)
    if native.sample_batch([Circuit(1).x(0).rz(0.23, 0)], 9, options=options) != [{"1": 9}]:
        pytest.fail("Unexpected result.")
    with pytest.raises(ResourceError, match="qubit limit"):
        native.sample_batch([Circuit(2)], 9, options=options)
    with pytest.raises(ValidationError, match="shots"):
        native.sample_batch([Circuit(1)], -1, options=options)


def test_qiskit_v2_estimator_multiple_observables_layout_and_shift():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorEstimator
    from qiskit.transpiler import CouplingMap
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    circuit = Circuit(2).ry(Parameter("x").sin(), 0).rx(-0.37, 1).cx(0, 1)
    rows = [{"x": 0.41}, {"x": -0.63}]
    obs = (PauliString("YZ"), Hamiltonian((PauliString("ZI", 0.7), PauliString("YY", -0.3))))
    manager = generate_preset_pass_manager(
        optimization_level=0,
        coupling_map=CouplingMap.from_line(3),
        initial_layout=[2, 0],
        basis_gates=["rz", "sx", "x", "cx"],
    )
    backend = QiskitEstimatorBackend(
        StatevectorEstimator(seed=13), precision=0, pass_manager=manager
    )
    if not arrays_close(
        expectations_batch(circuit, obs, rows, backend=backend),
        expectations_batch(circuit, obs, rows),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        parameter_shift_jacobian(circuit, obs, rows, backend=backend),
        parameter_shift_jacobian(circuit, obs, rows),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")


def test_qiskit_v2_sampler_bit_order_idle_bits_and_measurement_estimator():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorSampler

    backend = QiskitSamplerBackend(StatevectorSampler(seed=19))
    circuit = Circuit(2).x(0).measure(0, 2).measure(1, 0)
    if sample(circuit, 17, backend=backend) != {"001": 17}:
        pytest.fail("Unexpected result.")
    bell = Circuit(2).h(0).cx(0, 1)
    result = estimate(
        bell,
        (PauliString("XX"), PauliString("YY"), PauliString("ZZ")),
        backend=backend,
        shots=301,
        seed=17,
    )
    if not arrays_close(result.values, [[1, -1, 1]], atol=1e-12):
        pytest.fail("Numerical results differ.")
    if not arrays_close(result.standard_errors, 0, atol=1e-12):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("name", ["qiskit.primitives", "qiskit_aer.primitives"])
def test_qiskit_sampler_keeps_classical_writes(name):
    module = pytest.importorskip(name)
    sampler = getattr(module, "StatevectorSampler" if name == "qiskit.primitives" else "SamplerV2")
    backend = QiskitSamplerBackend(sampler())
    stored = Circuit(1, num_clbits=3).classical_set(2, 1)
    if sample(stored, 5, backend=backend) != {"001": 5}:
        pytest.fail("Unexpected result.")
    measured = stored.x(0).measure(0, 1).classical_set(1, 0).measure(0, 2)
    if sample(measured, 5, backend=backend) != {"001": 5}:
        pytest.fail("Unexpected result.")


def test_cirq_density_noise_and_exact_gradients_match_channel_formula():
    cirq = pytest.importorskip("cirq")
    gamma = 0.17
    backend = CirqDensityBackend(noise=cirq.amplitude_damp(gamma))
    circuit = Circuit(1).ry(Parameter("theta"), 0)
    obs = (PauliString("X"), PauliString("Y"), PauliString("Z"))
    angle = 0.63
    value = expectations_batch(circuit, obs, [{"theta": angle}], backend=backend)[0]
    shifted_phase = expectations_batch(
        circuit.with_global_phase(1.3), obs, [{"theta": angle}], backend=backend
    )[0]
    if not arrays_close(value, shifted_phase, atol=1e-12):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        value,
        [np.sqrt(1 - gamma) * np.sin(angle), 0, (1 - gamma) * np.cos(angle) + gamma],
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")
    jac = parameter_shift_jacobian(circuit, obs, [{"theta": angle}], backend=backend)[0, :, 0]
    if not arrays_close(
        jac, [np.sqrt(1 - gamma) * np.cos(angle), 0, -(1 - gamma) * np.sin(angle)], atol=1e-12
    ):
        pytest.fail("Numerical results differ.")
    # Imaginary Pauli Y tests rho/P index and conjugation conventions.
    ry = expectation(Circuit(1).rx(angle, 0), PauliString("Y"), backend=backend)
    if ry != pytest.approx(-np.sqrt(1 - gamma) * np.sin(angle), abs=1e-12):
        pytest.fail("Unexpected result.")
    with pytest.raises(ResourceError, match="budget"):
        expectation(Circuit(20), PauliString("Z" * 20), backend=backend, max_memory_mb=1)


def test_cirq_native_sampling_applies_mid_circuit_classical_writes():
    pytest.importorskip("cirq")
    circuit = Circuit(2).x(0).measure(0, 1).x(0).measure(0, 1).x(1).measure(1, 0)
    if sample(circuit, 17, backend="cirq-density", seed=3) != {"10": 17}:
        pytest.fail("Unexpected result.")
    bell = Circuit(2).h(0).measure(0, 0).cx(0, 1).measure(1, 1)
    if not (set(sample(bell, 128, backend="cirq-density", seed=13)) <= {"00", "11"}):
        pytest.fail("Unexpected result.")


def test_cirq_noisy_sampling_does_not_insert_idle_gates_per_operation():
    cirq = pytest.importorskip("cirq")
    backend = CirqDensityBackend(noise=cirq.amplitude_damp(0.3))
    circuit = Circuit(2).x(0).x(1).rx(0.17, 0)
    from openqml.adapters.cirq import to_cirq

    native = to_cirq(circuit)
    native.append(cirq.measure(cirq.LineQubit(0), key="c0"), strategy=cirq.InsertStrategy.NEW)
    native.append(cirq.measure(cirq.LineQubit(1), key="c1"), strategy=cirq.InsertStrategy.NEW)
    result = cirq.DensityMatrixSimulator(dtype=np.complex128, noise=backend.noise, seed=19).run(
        native, repetitions=301
    )
    counts = {}
    for a, b in zip(result.measurements["c0"][:, 0], result.measurements["c1"][:, 0], strict=True):
        key = f"{a}{b}"
        counts[key] = counts.get(key, 0) + 1
    if sample(circuit, 301, backend=backend, seed=19) != counts:
        pytest.fail("Unexpected result.")


def test_noisy_aer_density_quantum_layer_gradcheck():
    torch = pytest.importorskip("torch")
    pytest.importorskip("qiskit_aer")
    from qiskit_aer.noise import NoiseModel, amplitude_damping_error

    from openqml import AerBackend
    from openqml.interfaces.torch import QuantumLayer

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(amplitude_damping_error(0.17), ["ry"])
    backend = AerBackend(name="noisy-aer", method="density_matrix", noise_model=noise)
    circuit = Circuit(1).ry(Parameter("x") * Parameter("w"), 0)
    layer = QuantumLayer(circuit, ("x",), ("w",), backend=backend, dtype=torch.float64)
    x = torch.tensor([[0.41], [-0.63]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.73], dtype=torch.float64, requires_grad=True)

    def f(x, w):
        return torch.func.functional_call(layer, {"weights": w}, (x,))

    if not (torch.autograd.gradcheck(f, (x, w), atol=1e-6)):
        pytest.fail("Unexpected result.")
    if not tensors_close(f(x, w), 0.83 * torch.cos(x * w) + 0.17, atol=1e-12, rtol=1e-12):
        pytest.fail("Numerical results differ.")


def test_aer_compilation_cache_reuses_topology_bounds_and_evicts():
    pytest.importorskip("qiskit_aer")
    from openqml import AerBackend

    engine = AerBackend(compile_cache_size=2)
    circuit = Circuit(2).ry(Parameter("x"), 1).cx(1, 0)
    obs = (PauliString("ZZ"),)
    rows = [{"x": x} for x in [0.17, 0.41, -0.63]]
    if not arrays_close(
        expectations_batch(circuit, obs, rows, backend=engine),
        expectations_batch(circuit, obs, rows),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")
    info = engine.cache_info()
    if info != {"hits": 0, "misses": 1, "size": 1, "maxsize": 2}:
        pytest.fail("Unexpected result.")
    other_rows = [{"x": x} for x in [0.13, -0.77]]
    if not arrays_close(
        expectations_batch(circuit, obs, other_rows, backend=engine),
        expectations_batch(circuit, obs, other_rows),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")
    if engine.cache_info()["hits"] != 1:
        pytest.fail("Unexpected result.")
    for word in ["XX", "YY", "IZ"]:
        expectations_batch(circuit, (PauliString(word),), rows, backend=engine)
    if engine.cache_info()["size"] != 2:
        pytest.fail("Unexpected result.")
    engine.clear_cache()
    if not (
        engine.cache_info()["size"]
        == engine.cache_info()["hits"]
        == engine.cache_info()["misses"]
        == 0
    ):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("gate", ["cp", "crx", "cry", "crz", "u"])
def test_aer_cached_parameter_families_match_bound_reference(gate):
    pytest.importorskip("qiskit_aer")
    from openqml import AerBackend

    circuit = Circuit(2).h(0).ry(0.43, 1)
    if gate == "u":
        circuit = circuit.u(Parameter("a"), Parameter("b"), Parameter("a").sin(), 1)
    else:
        circuit = getattr(circuit, gate)(Parameter("a").sin() * Parameter("b"), 0, 1)
    rows = [{"a": 0.41, "b": -0.67}, {"a": -0.73, "b": 0.31}]
    obs = (PauliString("XI"), PauliString("YZ"), PauliString("ZZ"))
    cached = AerBackend()
    bound = AerBackend(parameter_batching=False)
    if not arrays_close(
        expectations_batch(circuit, obs, rows, backend=cached),
        expectations_batch(circuit, obs, rows, backend=bound),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        parameter_shift_jacobian(circuit, obs, rows, backend=cached),
        parameter_shift_jacobian(circuit, obs, rows),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")


def test_noisy_native_controlled_gate_and_cirq_lowered_noise_gradients():
    pytest.importorskip("qiskit_aer")
    cirq = pytest.importorskip("cirq")
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    from openqml import AerBackend

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.19, 2), ["cp"])
    circuit = Circuit(2).h(0).ry(0.43, 1).cp(Parameter("theta"), 0, 1)
    obs = (PauliString("XI"), PauliString("YY"), PauliString("YZ"))
    engines = (
        AerBackend(method="density_matrix", noise_model=noise),
        CirqDensityBackend(noise=cirq.depolarize(0.13)),
    )
    for engine in engines:
        angle = 0.63
        gradient = parameter_shift_jacobian(circuit, obs, [{"theta": angle}], backend=engine)
        plus = expectations_batch(circuit, obs, [{"theta": angle + 1e-6}], backend=engine)
        minus = expectations_batch(circuit, obs, [{"theta": angle - 1e-6}], backend=engine)
        if not arrays_close(gradient[:, :, 0], (plus - minus) / 2e-6, atol=1e-8):
            pytest.fail("Numerical results differ.")
