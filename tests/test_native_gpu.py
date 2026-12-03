"""Native-engine configuration, routing and execution contracts."""

import pytest

import openqml as oq
from tests._comparison import arrays_close


def test_engine_provenance_is_configuration_without_runtime_or_hardware_probes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Execution provenance must not probe an engine or device.")

    monkeypatch.setattr(oq.AerBackend, "is_available", forbidden)
    monkeypatch.setattr(oq.CUDABackend, "is_available", forbidden)
    if oq.AerBackend().execution_info()["device"] != "CPU":
        pytest.fail("Unexpected result.")
    native = oq.CUDABackend(compile_mode="default").execution_info()
    if not (native["algorithm_owner"] == "OpenQML" and native["local_gate_kernel"] == "openqml"):
        pytest.fail("Unexpected result.")
    if not (native["compiler"] == "torchinductor" and not native["execution_verified"]):
        pytest.fail("Unexpected result.")
    if oq.CUDABackend().execution_info()["compiler"] is not None:
        pytest.fail("Unexpected result.")


def test_native_cpu_readouts_and_parameter_binding_remain_numerically_correct():
    pytest.importorskip("qiskit_aer")
    x = oq.Parameter("x")
    circuit = oq.Circuit(2).ry(x, 0).cx(0, 1).rz(x / 3, 1)
    rows = [{"x": 0.2}, {"x": -0.7}]
    obs = [oq.PauliString("ZI"), oq.PauliString("XX")]
    engine = oq.AerBackend(runtime_parameter_binding=True)
    if not arrays_close(
        oq.expectations_batch(circuit, obs, rows, backend=engine),
        oq.expectations_batch(circuit, obs, rows, backend="numpy"),
        atol=2e-12,
    ):
        pytest.fail("Numerical results differ.")


def test_native_gpu_builtin_is_lazy_and_classified_for_gpu_scheduling(monkeypatch):
    from openqml.runtime import backends

    monkeypatch.setattr(backends, "_REGISTRY", dict(backends._REGISTRY))
    backend = oq.get_backend("gpu")
    if not (isinstance(backend, oq.CUDABackend)):
        pytest.fail("Unexpected result.")
    if backend.capabilities.device_type != "GPU":
        pytest.fail("Unexpected result.")


def test_gpu_batch_rejects_width_before_allocating_device_tensors(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(oq.CUDABackend, "_options", lambda self, options: options)
    monkeypatch.setattr(oq.CUDABackend, "_like", lambda self: pytest.fail("GPU allocation"))
    with pytest.raises(oq.ResourceError, match="working budget"):
        oq.CUDABackend().run_batch((oq.Circuit(1000),), options=oq.ExecutionOptions())


def test_cuda_state_batch_groups_nonconsecutive_rows_and_keeps_phase(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(oq.CUDABackend, "_options", lambda self, options: options)
    monkeypatch.setattr(oq.CUDABackend, "_like", lambda self: torch.empty((), dtype=torch.float64))
    circuit = oq.Circuit(3).ry(oq.Parameter("a"), 2).cx(2, 0)
    rows = [
        circuit.bind({"a": 0.2}).with_global_phase(0.37),
        oq.Circuit(2).x(0),
        circuit.bind({"a": -1.2}).with_global_phase(-0.6),
    ]
    states = oq.CUDABackend().run_batch(rows, options=oq.ExecutionOptions())
    for actual, source in zip(states, rows, strict=True):
        if not arrays_close(actual, oq.statevector(source, backend="numpy")):
            pytest.fail("Mixed topologies must keep row order and global phase.")


@pytest.mark.parametrize("precision, tolerance", [("float32", 2e-5), ("float64", 1e-12)])
def test_cuquantum_physical_cuda_batches_on_active_stream(precision, tolerance):
    import os

    torch = pytest.importorskip("torch")
    engine = oq.CuQuantumBackend(precision=precision)
    if not engine.is_available():
        if os.environ.get("OPENQML_REQUIRE_CUQUANTUM") == "1":
            pytest.fail("A CUDA device and the NVIDIA cuStateVec SDK are required.")
        pytest.skip("CUDA or cuStateVec unavailable.")
    if not isinstance(oq.get_backend("cuquantum"), oq.CuQuantumBackend):
        pytest.fail("The cuQuantum route must be registered.")
    a = oq.Parameter("a")
    circuit = oq.Circuit(4).ry(a, 3).cx(3, 0).h(2).rzz(a, 0, 2).with_global_phase(a / 3)
    rows = [circuit.bind({"a": theta}) for theta in (0.2, -0.9, 1.1)]
    observables = (oq.PauliString("ZIII"), oq.PauliString("YXIX"))
    expected = oq.expectations_batch(rows, observables, backend="numpy")
    with torch.cuda.stream(torch.cuda.Stream()):
        states = engine.run_batch(rows, options=oq.ExecutionOptions())
        values = oq.expectations_batch(rows, observables, backend=engine)
        counts = oq.sample(oq.Circuit(3).x(2).cx(2, 0), 19, backend=engine)
    for actual, source in zip(states, rows, strict=True):
        if not arrays_close(actual, oq.statevector(source, backend="numpy"), atol=tolerance):
            pytest.fail("cuStateVec changed wire order, phase, or row selection.")
    if not arrays_close(values, expected, atol=tolerance) or counts != {"101": 19}:
        pytest.fail("Invalid cuQuantum readout or sample distribution.")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gpu_sampler_projects_terminal_records_and_runs_effects(device, monkeypatch):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    if device == "cpu":
        monkeypatch.setattr(oq.CUDABackend, "_options", lambda self, options: options)
        monkeypatch.setattr(
            oq.CUDABackend, "_like", lambda self: torch.empty((), dtype=torch.float64)
        )
    terminal = (
        oq.Circuit(3, num_clbits=4)
        .h(0)
        .x(1)
        .measure(1, 3)
        .measure(0, 0)
        .classical_set(0, 1)
        .classical_set(2, 0)
    )
    feedback = (
        oq.Circuit(3, num_clbits=4)
        .x(0)
        .bit_flip(1, 0)
        .measure(0, 1)
        .if_else(oq.ClassicalCondition((1,), 0), oq.Circuit(3).x(2))
        .measure(2, 2)
    )
    results = oq.execute_batch(
        [terminal, feedback, terminal], backend=oq.CUDABackend(), shots=37, seed=13
    )
    if [r.counts for r in results] != [{"1001": 37}, {"0010": 37}, {"1001": 37}]:
        pytest.fail("Unexpected result.")
