"""Dispatch contracts and provider parameter broadcasting, without cloud jobs."""

from dataclasses import replace

import numpy as np
import pytest

import openqml as oq
from openqml import backends
from tests._comparison import arrays_close


class Device:
    def __init__(
        self, name="configured-qpu", *, kind="QPU", available=True, fail=False, width=None
    ):
        self.name, self.available, self.fail, self.calls = name, available, fail, []
        self.capabilities = oq.BackendCapabilities(
            device_type=kind,
            native_expectations=True,
            native_sampling=True,
            max_qubits=width,
            deterministic_expectations=kind != "QPU",
            exact_expectations=kind != "QPU",
        )

    def is_available(self):
        return self.available

    def expectations_batch(self, circuits, observables, *, options):
        self.calls.append((len(circuits), "expectations"))
        if self.fail:
            raise oq.BackendError("Accepted job failed; do not resubmit.")
        return oq.expectations_batch(circuits, observables, backend="numpy", **options.__dict__)

    def sample_batch(self, circuits, shots, *, options):
        self.calls.append((len(circuits), "sampling"))
        return [
            r.counts
            for r in oq.execute_batch(circuits, shots=shots, backend="numpy", **options.__dict__)
        ]


@pytest.fixture
def hardware():
    device = Device()
    oq.register_qpu_backend(
        device,
        profile=oq.ExecutionProfile(
            circuit_seconds=0.001,
            relative_uncertainty=0,
            source="synthetic_unit_test",
            queue_seconds=0,
            cost_per_second=0,
            noise_bias=0,
        ),
    )
    try:
        yield device
    finally:
        oq.unregister_backend(device.name)


def test_default_runtime_prefers_qpu_and_keeps_explicit_cpu_pin(hardware, monkeypatch):
    gpu = Device("gpu", kind="GPU")
    monkeypatch.setitem(backends._REGISTRY, "gpu", gpu)
    circuit, observable = oq.Circuit(1).ry(0.4, 0), oq.PauliString("Z")
    if oq.expectation(circuit, observable) != pytest.approx(np.cos(0.4)):
        pytest.fail("Unexpected result.")
    if not (hardware.calls == [(1, "expectations")] and gpu.calls == []):
        pytest.fail("Unexpected result.")
    if oq.sample(oq.Circuit(1).x(0), 11) != {"1": 11}:
        pytest.fail("Unexpected result.")
    if hardware.calls[-1] != (1, "sampling"):
        pytest.fail("Unexpected result.")
    if oq.expectation(circuit, observable, backend="numpy") != pytest.approx(np.cos(0.4)):
        pytest.fail("Unexpected result.")
    if len(hardware.calls) != 2:
        pytest.fail("Unexpected result.")
    route = oq.get_backend("auto").plan([circuit], observables=(observable,))
    if not (route.device == "QPU" and route.to_dict()["backend"] == hardware.name):
        pytest.fail("Unexpected result.")


def test_unavailable_and_incompatible_qpu_falls_to_gpu_then_cpu(hardware, monkeypatch):
    gpu = Device("gpu", kind="GPU")
    monkeypatch.setitem(backends._REGISTRY, "gpu", gpu)
    hardware.available = False
    # The wrapper's caller-owned availability callback is explicit.
    oq.unregister_backend(hardware.name)
    oq.register_qpu_backend(hardware, available=hardware.is_available)
    circuit, obs = oq.Circuit(2).ry(0.6, 0), (oq.PauliString("ZI"),)
    route = oq.get_backend("auto").plan([circuit], observables=obs)
    if not (route.device == "GPU" and route.candidates[0].eligible is False):
        pytest.fail("Unexpected result.")
    if not arrays_close(oq.expectations(circuit, obs), [np.cos(0.6)]):
        pytest.fail("Numerical results differ.")
    if not (gpu.calls == [(1, "expectations")] and hardware.calls == []):
        pytest.fail("Unexpected result.")
    gpu.available = False
    route = oq.get_backend("auto").plan([circuit], observables=obs)
    if route.device != "CPU":
        pytest.fail("Unexpected result.")
    if not arrays_close(oq.expectations(circuit, obs), [np.cos(0.6)]):
        pytest.fail("Numerical results differ.")
    hardware.available = True
    hardware.capabilities = replace(hardware.capabilities, max_qubits=1)
    if oq.get_backend("auto").plan([circuit], observables=obs).device != "CPU":
        pytest.fail("Unexpected result.")
    # Explicit software caps are rejected before any provider submission.
    with pytest.raises(oq.ResourceError):
        oq.expectations(circuit, obs, max_qubits=1)
    if hardware.calls != []:
        pytest.fail("Unexpected result.")


def test_provider_failure_never_retries_on_gpu_or_cpu(hardware, monkeypatch):
    gpu = Device("gpu", kind="GPU")
    monkeypatch.setitem(backends._REGISTRY, "gpu", gpu)
    hardware.fail = True
    with pytest.raises(oq.BackendError, match="do not resubmit"):
        oq.expectation(oq.Circuit(1), oq.PauliString("Z"))
    if not (hardware.calls == [(1, "expectations")] and gpu.calls == []):
        pytest.fail("Unexpected result.")


def test_qpu_is_never_selected_for_unsupported_state_or_exactness(hardware, monkeypatch):
    gpu = Device("gpu", kind="GPU", available=False)
    monkeypatch.setitem(backends._REGISTRY, "gpu", gpu)
    circuit = oq.Circuit(1).h(0)
    plan = oq.PriorityBackend(require_exact=True).plan(
        [circuit], observables=(oq.PauliString("X"),)
    )
    if not (plan.device == "CPU" and "Exact" in plan.candidates[0].reason):
        pytest.fail("Unexpected result.")
    if not arrays_close(oq.statevector(circuit), [2**-0.5, 2**-0.5]):
        pytest.fail("Numerical results differ.")
    if hardware.calls != []:
        pytest.fail("Unexpected result.")


def test_auto_preserves_numpy_broadcasted_bindings_and_density(hardware, monkeypatch):
    monkeypatch.setitem(backends._REGISTRY, "gpu", Device("gpu", kind="GPU", available=False))
    x = np.array([[0.1], [0.2]])
    y = np.array([[0.3, 0.4, 0.5]])
    circuit = oq.Circuit(1).ry(oq.Parameter("x") + oq.Parameter("y"), 0)
    values = oq.expectations(circuit, (oq.PauliString("Z"),), {"x": x, "y": y})
    if not arrays_close(values[..., 0], np.cos(x + y)):
        pytest.fail("Numerical results differ.")
    if hardware.calls != [(6, "expectations")]:
        pytest.fail("Unexpected result.")
    reference = oq.statevector(circuit, {"x": x, "y": y}, backend="numpy")
    if not arrays_close(oq.statevector(circuit, {"x": x, "y": y}), reference):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        oq.density_matrix(circuit, {"x": x, "y": y}),
        np.einsum("...i,...j->...ij", reference, reference.conj()),
    ):
        pytest.fail("Numerical results differ.")


def test_shift_engine_pins_qpu_for_primal_and_all_shift_points(hardware, monkeypatch):
    monkeypatch.setitem(backends._REGISTRY, "gpu", Device("gpu", kind="GPU", available=False))
    circuit = oq.Circuit(1).ry(oq.Parameter("x"), 0)
    plan = oq.ShiftPlan(circuit, (oq.PauliString("Z"),))
    if not (plan.backend.name == hardware.name and plan.coalesce is False):
        pytest.fail("Unexpected result.")
    values = plan.jacobian([{"x": 0.2}, {"x": 0.2}], chunk_size=16)
    if not arrays_close(values[:, 0, 0], -np.sin(0.2), atol=1e-14):
        pytest.fail("Numerical results differ.")
    if sum(n for n, task in hardware.calls) != 4:
        pytest.fail("Unexpected result.")


def test_general_torch_layer_defaults_to_configured_qpu_and_preserves_explicit_native_pin(hardware):
    torch = pytest.importorskip("torch")
    layer = oq.torch.QuantumLayer.hardware_efficient(2, 1, device="cpu")
    if layer.execution_backend.name != hardware.name:
        pytest.fail("Unexpected result.")
    x = torch.randn(3, 2, requires_grad=True)
    layer(x).sum().backward()
    if not (x.grad is not None and layer.weights.grad is not None and len(hardware.calls) >= 2):
        pytest.fail("Unexpected result.")
    count = len(hardware.calls)
    native = oq.torch.QuantumLayer.hardware_efficient(2, 1, device="cpu", backend="torch")
    if native.execution_backend != "torch":
        pytest.fail("Unexpected result.")
    native(x).sum().backward()
    compiled = oq.torch.QuantumLayer.hardware_efficient(
        2, 1, device="cpu", execution_method="pauli"
    )
    compiled(x).sum().backward()
    if len(hardware.calls) != count:
        pytest.fail("Unexpected result.")


def test_general_jax_and_flax_layers_default_to_configured_qpu(hardware):
    jax, jnp = pytest.importorskip("jax"), pytest.importorskip("jax.numpy")
    layer = oq.jax.QuantumLayer.hardware_efficient(2, 1)
    if layer.execution_backend.name != hardware.name:
        pytest.fail("Unexpected result.")
    weights = layer.init(jax.random.key(6))
    x = jnp.ones((3, 2)) * 0.2
    value, gradient = jax.jit(jax.value_and_grad(lambda w: layer(w, x).sum()))(weights)
    if not (np.isfinite(value) and np.isfinite(gradient).all() and len(hardware.calls) >= 2):
        pytest.fail("Unexpected result.")
    count = len(hardware.calls)
    native = oq.jax.QuantumLayer.hardware_efficient(2, 1, backend="jax")
    jax.jit(lambda w: native(w, x))(weights)
    if len(hardware.calls) != count:
        pytest.fail("Unexpected result.")
    pytest.importorskip("flax")
    module = oq.flax.QuantumLayer.hardware_efficient(2, 1)
    variables = module.init(jax.random.key(8), x)
    result = jax.jit(module.apply)(variables, x)
    if not arrays_close(result, module.apply(variables, x), atol=1e-6):
        pytest.fail("Numerical results differ.")
    if not (len(hardware.calls) > count):
        pytest.fail("Unexpected result.")


def test_cpu_topology_cache_is_shared_across_parameter_shift_rows(monkeypatch):
    import openqml.adaptive as adaptive
    from openqml.adaptive import AdaptiveBackend
    from openqml.compute import kernel

    calls, original = [], adaptive.plan_execution

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(adaptive, "plan_execution", counted)
    cpu = AdaptiveBackend(name="cpu")
    circuit = oq.Circuit(2).ry(oq.Parameter("x"), 0).rzz(oq.Parameter("y"), 0, 1)
    obs = (oq.PauliString("XI"), oq.PauliString("ZI"))
    rows = [{"x": x, "y": x * 0.3} for x in np.linspace(-1, 1, 31)]
    for available in (2**31, 2**30, 3 * 2**30):
        monkeypatch.setattr(kernel, "_available_memory", lambda available=available: available)
        result = oq.expectations_batch(circuit, obs, rows, backend=cpu)
        if not arrays_close(
            result, oq.expectations_batch(circuit, obs, rows, backend="numpy"), atol=2e-14
        ):
            pytest.fail("Numerical results differ.")
    if len(calls) != 1:
        pytest.fail("Resource fluctuations must not invalidate an admissible topology.")
    with pytest.raises(oq.ResourceError):
        oq.expectations_batch(circuit, obs, rows[:2], backend=cpu, max_memory_mb=0.0001)
    if len(calls) != 2:
        pytest.fail("An inadmissible cached topology must be replanned.")


def test_estimator_parameter_pubs_transpiles_once_and_caches_no_results():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorEstimator

    class Estimator:
        def __init__(self):
            self.engine, self.calls = StatevectorEstimator(), []

        def run(self, pubs, **kwargs):
            self.calls.append(pubs)
            return self.engine.run(pubs, **kwargs)

    class Manager:
        calls = 0

        def run(self, circuit):
            self.calls += 1
            return circuit

    engine, manager = Estimator(), Manager()
    provider = oq.QiskitEstimatorBackend(engine, precision=0, pass_manager=manager, cache_size=2)
    x = oq.Parameter("x")
    circuit = oq.Circuit(2).ry(x, 0).rzz(x * 0.3, 0, 1)
    rows = [{"x": 0.2}, {"x": -0.4}, {"x": 0.2}]
    obs = (oq.PauliString("XI"), oq.PauliString("ZI"))
    for _ in range(2):
        if not arrays_close(
            oq.expectations_batch(circuit, obs, rows, backend=provider),
            oq.expectations_batch(circuit, obs, rows, backend="numpy"),
            atol=1e-14,
        ):
            pytest.fail("Numerical results differ.")
    if not (manager.calls == 1 and len(engine.calls) == 2):
        pytest.fail("Unexpected result.")
    if not (all(len(pubs) == 1 and pubs[0][2].shape == (3, 2) for pubs in engine.calls)):
        pytest.fail("Unexpected result.")
    provider.clear_cache()
    oq.expectations_batch(circuit, obs, rows, backend=provider)
    if manager.calls != 2:
        pytest.fail("Unexpected result.")
    constant = oq.expectations_batch(
        [oq.Circuit(1).x(0)] * 3, (oq.PauliString("Z"),), backend=provider
    )
    if not arrays_close(constant, -1):
        pytest.fail("Numerical results differ.")


def test_sampler_vectorized_rows_keep_bit_order_and_separate_counts():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorSampler

    class Sampler:
        def __init__(self):
            self.engine, self.pubs = StatevectorSampler(seed=42), None

        def run(self, pubs, **kwargs):
            self.pubs = pubs
            return self.engine.run(pubs, **kwargs)

    engine = Sampler()
    provider = oq.QiskitSamplerBackend(engine)
    circuit = oq.Circuit(2).ry(oq.Parameter("x"), 0).measure(0, 2).measure(1, 0)
    rows = [{"x": 0.0}, {"x": np.pi}, {"x": 0.0}]
    results = oq.execute_batch(circuit, rows, backend=provider, shots=19)
    if [r.counts for r in results] != [{"000": 19}, {"001": 19}, {"000": 19}]:
        pytest.fail("Unexpected result.")
    if not (len(engine.pubs) == 1 and engine.pubs[0][1].shape == (3, 1)):
        pytest.fail("Unexpected result.")
    results = oq.execute_batch([oq.Circuit(1).x(0)] * 3, backend=provider, shots=7)
    if [r.counts for r in results] != [{"1": 7}] * 3:
        pytest.fail("Unexpected result.")


def test_actual_cuda_native_readouts_and_sampling_when_hardware_is_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware is unavailable")
    circuit = oq.Circuit(3).ry(oq.Parameter("x"), 0).rzz(0.2, 0, 1).cx(1, 2)
    rows = [{"x": float(x)} for x in np.linspace(-1, 1, 17)]
    obs = (oq.PauliString("XII"), oq.PauliString("ZII"))
    if not arrays_close(
        oq.expectations_batch(circuit, obs, rows, backend="gpu"),
        oq.expectations_batch(circuit, obs, rows, backend="numpy"),
        atol=1e-13,
    ):
        pytest.fail("Numerical results differ.")
    if oq.sample(oq.Circuit(2).x(0), 23, backend="gpu") != {"10": 23}:
        pytest.fail("Unexpected result.")
    measured = oq.Circuit(1).ry(oq.Parameter("x"), 0)
    counts = oq.execute_batch(
        measured, [{"x": 0.0}, {"x": np.pi}, {"x": 0.0}], backend="gpu", shots=23
    )
    if [r.counts for r in counts] != [{"0": 23}, {"1": 23}, {"0": 23}]:
        pytest.fail("Unexpected result.")
    states = [oq.Circuit(1).ry(x, 0).with_global_phase(x * 0.4) for x in (0.2, 0.3, 0.4)]
    actual = oq.execute_batch(states, backend="gpu")
    for result, circuit in zip(actual, states, strict=True):
        if not arrays_close(
            result.statevector, oq.statevector(circuit, backend="numpy"), atol=1e-14
        ):
            pytest.fail("Numerical results differ.")


def test_accelerator_batch_template_preserves_full_complex_phase_on_native_tensors():
    torch = pytest.importorskip("torch")
    from openqml.batch import _vectorized_states

    circuits = [
        oq.Circuit(2).ry(x, 0).rx(-x * 0.7, 1).cx(0, 1).with_global_phase(0.3 * x)
        for x in (0.1, 0.5, -0.8)
    ]
    values = _vectorized_states(
        circuits, oq.ExecutionOptions(), backend="torch", like=torch.empty((), dtype=torch.float64)
    )
    reference = np.stack([oq.statevector(c, backend="numpy") for c in circuits])
    if not (values.device.type == "cpu" and values.shape == (3, 4)):
        pytest.fail("Unexpected result.")
    if not arrays_close(values.numpy(), reference, atol=1e-14):
        pytest.fail("Numerical results differ.")


def test_runtime_error_classification_has_no_fixed_chain_depth():
    from openqml.runtime.recovery import RecoveryPolicy
    from openqml.runtime.scheduler import _is_gpu_degradation_error

    transient = TimeoutError("provider wait")
    oom = MemoryError("device memory")
    for _ in range(1200):
        nested = RuntimeError("wrapped provider failure")
        nested.__cause__ = transient
        transient = nested
        nested = RuntimeError("wrapped device failure")
        nested.__cause__ = oom
        oom = nested
    assert RecoveryPolicy().transient(transient)
    assert _is_gpu_degradation_error(oom)

    cycle = RuntimeError("cycle")
    cycle.__cause__ = cycle
    assert not RecoveryPolicy().transient(cycle)
    assert not _is_gpu_degradation_error(cycle)


def test_runtime_error_classification_shared_and_nested_batch_failures():
    from types import SimpleNamespace

    from openqml.runtime.scheduler import _is_gpu_degradation_error

    repeated = MemoryError("device memory")
    batch = RuntimeError("batch failed")
    batch.pending = SimpleNamespace(failures={0: repeated, 1: repeated})
    assert _is_gpu_degradation_error(batch)
    batch.pending.failures[2] = ValueError("invalid circuit")
    assert not _is_gpu_degradation_error(batch)
    batch.pending.failures.pop(2)
    batch.pending.failures[2] = batch
    assert not _is_gpu_degradation_error(batch)
    batch.pending.failures.pop(2)
    for _ in range(1200):
        nested = RuntimeError("batch failed")
        nested.pending = SimpleNamespace(failures={0: batch})
        batch = nested
    assert _is_gpu_degradation_error(batch)
