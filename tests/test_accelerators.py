"""Accelerator staging and provider lifecycle contracts; hardware is never emulated."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace

import numpy as np
import pytest

import openqml as oq


def test_parameter_preparation_shares_one_buffer_and_preserves_nested_feedback(monkeypatch):
    from openqml.interop._parameter_batches import binding_matrix, parameter_batches

    def circuit(angle):
        return (
            oq.Circuit(2)
            .ry(angle, 0)
            .measure(0, 0)
            .if_else(
                oq.ClassicalCondition((0,), 1),
                oq.Circuit(2).ry(angle + 0.2, 1),
                oq.Circuit(2).rx(-angle, 0).rz(angle / 3, 1),
            )
            .with_global_phase(angle)
        )

    circuits = [circuit(0.2), circuit(-0.4)]
    obs = (oq.PauliString("IZ"),)
    reference = oq.expectations_batch(circuits, obs, backend="numpy")

    def no_repeated_rewrite(*args, **kwargs):
        pytest.fail("Preparing a parameter batch must traverse each block only once.")

    with monkeypatch.context() as scoped:
        scoped.setattr(oq.Circuit, "replace_operation", no_repeated_rewrite)
        rows, prototype, bindings = next(parameter_batches(circuits))
    matrix = binding_matrix(bindings)
    assert rows == (0, 1) and matrix.shape == (2, 4) and matrix.flags.c_contiguous
    assert all(np.shares_memory(matrix, column) for column in bindings.values())
    assert binding_matrix(bindings, tuple(bindings)) is matrix
    names = tuple(reversed(tuple(bindings)))
    np.testing.assert_array_equal(binding_matrix(bindings, names), matrix[:, ::-1])
    prepared = [
        prototype.bind({name: column[i] for name, column in bindings.items()}) for i in rows
    ]
    np.testing.assert_allclose(
        oq.expectations_batch(prepared, obs, backend="numpy"), reference, atol=2e-12
    )


def test_native_parameter_staging_uses_one_packed_conversion(monkeypatch):
    torch = pytest.importorskip("torch")
    from openqml.interop._parameter_batches import parameter_batches
    from openqml.sim._cuda import _native_parameters

    circuits = [oq.Circuit(1).ry(x, 0).rz(2 * x, 0) for x in (0.1, 0.2, 0.3)]
    _, _, bindings = next(parameter_batches(circuits))
    calls, original = [], torch.Tensor.to

    def convert(tensor, *args, **kwargs):
        calls.append(tuple(tensor.shape))
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", convert)
    parameters = _native_parameters(bindings, 1, 3, torch.empty((), dtype=torch.float32))
    assert calls == [(2, 2)]
    columns = tuple(parameters.values())
    assert len({column.untyped_storage().data_ptr() for column in columns}) == 1
    np.testing.assert_allclose(columns[0].numpy(), [0.2, 0.3], atol=1e-7)
    assert _native_parameters({}, 0, 2, torch.empty(())) == {}
    assert calls == [(2, 2)]


@pytest.mark.parametrize(
    "options", [{"precision": []}, {"precision": "half"}, {"device": 0}, {"device": "cpu"}]
)
def test_cuda_options_are_validated_without_initializing_a_device(options):
    with pytest.raises(oq.ValidationError):
        oq.CUDABackend(**options)


def test_async_estimator_retains_receipts_and_reuses_layout_readouts(monkeypatch):
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorEstimator
    from qiskit.quantum_info import SparsePauliOp

    class Job:
        def __init__(self, native, identifier):
            self.native, self.identifier = native, identifier
            self.ready = False
            self.polls = 0
            self._poll_lock = Lock()

        def job_id(self):
            return self.identifier

        def result(self, timeout=None):
            with self._poll_lock:
                self.polls += 1
                if not self.ready:
                    raise TimeoutError("still queued")
            return self.native.result()

    jobs, native, readouts = [], StatevectorEstimator(seed=17), []
    original = SparsePauliOp.from_list

    def operator(*args, **kwargs):
        readouts.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(SparsePauliOp, "from_list", operator)

    def submit(pubs, **options):
        job = Job(native.run(pubs, **options), f"retained-{len(jobs)}")
        jobs.append(job)
        return job

    backend = oq.QiskitEstimatorBackend(
        SimpleNamespace(run=submit), recovery=oq.RecoveryPolicy(max_attempts=1)
    )
    first = backend.submit_expectations(oq.Circuit(1).ry(0.2, 0), (oq.PauliString("Z"),))
    second = backend.submit_expectations(oq.Circuit(1).ry(0.7, 0), (oq.PauliString("Z"),))
    assert len(jobs) == 2 and [job.polls for job in jobs] == [0, 0]
    assert len(readouts) == 1
    receipt = first.to_dict()
    assert receipt["job_id"] == jobs[0].job_id()
    with pytest.raises(oq.BackendJobError) as failure:
        first.result()
    assert failure.value.job_id == receipt["job_id"]
    jobs[0].ready = jobs[1].ready = True

    def restore(identifier):
        assert identifier == jobs[0].job_id()
        return jobs[0]

    restored = oq.recover_job(receipt, restore)
    np.testing.assert_allclose(restored, [[np.cos(0.2)]], atol=2e-12)
    assert [job.polls for job in jobs] == [2, 0]
    callers = Barrier(3, timeout=10)

    def poll():
        callers.wait()
        return second.result()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(poll) for _ in range(3)]
        results = [future.result() for future in futures]
    assert all(result is results[0] for result in results)
    np.testing.assert_allclose(results[0], [[np.cos(0.7)]], atol=2e-12)
    assert jobs[1].polls == 1 and len(jobs) == 2
    assert backend.with_shots(100)._readouts is backend._readouts
    backend.clear_cache()
    backend.submit_expectations(oq.Circuit(1).ry(0.4, 0), (oq.PauliString("Z"),))
    assert len(readouts) == 2


def test_async_sampler_waits_only_on_result_and_never_replays_unknown_submission():
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorSampler

    calls, polls, native = [], [], StatevectorSampler(seed=17)

    def submit(pubs, **options):
        calls.append(pubs)
        job = native.run(pubs, **options)

        def result():
            polls.append(1)
            return job.result()

        return SimpleNamespace(job_id=lambda: "sampler-retained", result=result)

    pending = oq.QiskitSamplerBackend(SimpleNamespace(run=submit)).submit_samples(
        oq.Circuit(2).x(1), 23
    )
    assert len(calls) == 1 and not polls
    assert pending.to_dict()["job_id"] == "sampler-retained"
    assert pending.result() == [{"01": 23}] and len(polls) == 1
    attempts = []

    def unknown(pubs, **options):
        attempts.append(1)
        raise ConnectionError("submission acknowledgement lost")

    backend = oq.QiskitSamplerBackend(SimpleNamespace(run=unknown))
    with pytest.raises(oq.BackendJobError) as failure:
        backend.submit_samples(oq.Circuit(1), 19)
    assert attempts == [1] and failure.value.stage == "submission"
    assert failure.value.pending is None


def test_provider_submission_rejects_invalid_inputs_before_sdk_execution():
    calls = []
    backend = oq.QiskitEstimatorBackend(SimpleNamespace(run=lambda *a, **k: calls.append(a)))
    obs = (oq.PauliString("Z"),)
    for circuits in (None, [], [object()], oq.Circuit(1).ry(oq.Parameter("x"), 0)):
        with pytest.raises(oq.ValidationError):
            backend.submit_expectations(circuits, obs)
    with pytest.raises(oq.ValidationError):
        backend.submit_expectations(oq.Circuit(1), obs, options={})
    with pytest.raises(oq.ResourceError):
        backend.submit_expectations(
            oq.Circuit(1), obs, options=oq.ExecutionOptions(max_memory_mb=1e-12)
        )
    receipt = {"schema": "openqml.provider_job.v1", "job_id": "id", "backend": "b"}
    for metadata in ({"kind": []}, {"kind": "other"}):
        with pytest.raises(oq.ValidationError):
            oq.recover_job(dict(receipt, metadata=metadata), lambda _: None)
    assert not calls


def test_async_submission_pins_policy_before_caller_primitive_reconfigures(monkeypatch):
    pytest.importorskip("qiskit")
    from importlib import import_module

    kernel_module = import_module("openqml.compute.kernel")
    original = oq.get_compute_kernel()
    monkeypatch.setattr(kernel_module, "_KERNEL", original)

    def submit(*args, **kwargs):
        oq.configure_compute(policy=oq.ComputePolicy(validation_atol=0.1))
        return SimpleNamespace(job_id=lambda: "policy-pinned", result=lambda: [])

    pending = oq.QiskitEstimatorBackend(SimpleNamespace(run=submit)).submit_expectations(
        oq.Circuit(1), (oq.PauliString("Z"),)
    )
    assert oq.get_compute_kernel() is not original
    assert pending.kernel is original


def test_eager_cuda_readouts_stage_multiple_topologies_before_copying(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(oq.CUDABackend, "_options", lambda self, options: options)
    monkeypatch.setattr(oq.CUDABackend, "_like", lambda self: torch.empty((), dtype=torch.float32))
    snapshots = []
    cpu = torch.Tensor.cpu

    def snapshot(value, *args, **kwargs):
        snapshots.append(tuple(value.shape))
        return cpu(value, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", snapshot)
    circuits = [oq.Circuit(1).ry(0.2, 0), oq.Circuit(1).x(0), oq.Circuit(1).ry(0.7, 0)]
    result = oq.CUDABackend(precision="float32").expectations_batch(
        circuits, (oq.PauliString("Z"),), options=oq.ExecutionOptions()
    )
    np.testing.assert_allclose(result[:, 0], [np.cos(0.2), -1, np.cos(0.7)], atol=1e-6)
    assert snapshots == [(3, 1)]


def test_cuda_dense_admission_uses_backend_precision(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(oq.CUDABackend, "_options", lambda self, options: options)
    monkeypatch.setattr(
        oq.CUDABackend, "_like", lambda self: torch.empty((), dtype=getattr(torch, self.precision))
    )
    circuit = oq.Circuit(17).x(0)
    single = oq.CUDABackend(precision="float32")
    np.testing.assert_array_equal(
        oq.statevector(circuit, backend=single, max_memory_mb=4),
        oq.execute_batch([circuit], backend=single, max_memory_mb=4)[0].statevector,
    )
    with pytest.raises(oq.ResourceError):
        oq.execute(circuit, backend=oq.CUDABackend(precision="float64"), max_memory_mb=4)


def _physical_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        if os.environ.get("OPENQML_REQUIRE_CUDA") == "1":
            pytest.fail("Hardware acceptance requires a physical CUDA GPU.")
        pytest.skip("A physical CUDA GPU is required")
    return torch


def _report(torch, name, **checks):
    directory = os.environ.get("OPENQML_HARDWARE_REPORT_DIR")
    if directory:
        from openqml.qml._archive import atomic_write

        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        payload = dict(
            device=properties.name,
            device_uuid=str(getattr(properties, "uuid", "unavailable")),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            **checks,
        )
        contents = json.dumps(payload).encode("utf-8")
        atomic_write(Path(directory) / f"{name}.json", lambda stream: stream.write(contents))


def test_hardware_report_replaces_complete_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENQML_HARDWARE_REPORT_DIR", str(tmp_path))
    torch = SimpleNamespace(
        __version__="torch-version",
        version=SimpleNamespace(cuda="cuda-version"),
        cuda=SimpleNamespace(
            current_device=lambda: 0,
            get_device_properties=lambda _: SimpleNamespace(name="example", uuid="device-id"),
        ),
    )
    previous = {"previous": True}
    target = tmp_path / "example.json"
    target.write_text(json.dumps(previous), encoding="utf-8")
    expected = dict(
        device="example",
        device_uuid="device-id",
        torch="torch-version",
        cuda="cuda-version",
        readouts=True,
    )
    replacements, replace = [], os.replace

    def observe(source, destination):
        source = Path(source)
        assert destination == target and source.parent == target.parent and source != target
        assert json.loads(source.read_text(encoding="utf-8")) == expected
        assert json.loads(target.read_text(encoding="utf-8")) == previous
        replace(source, destination)
        replacements.append(destination)

    monkeypatch.setattr(os, "replace", observe)
    _report(torch, "example", readouts=True)
    assert replacements == [target]
    assert json.loads(target.read_text(encoding="utf-8")) == expected
    assert list(tmp_path.iterdir()) == [target]


@pytest.fixture
def cuda_readout_case():
    x = oq.Parameter("x")
    circuit = oq.Circuit(4).h(0).ry(x, 3).cx(3, 1).rz(x / 2, 1)
    return circuit, (oq.PauliString("IIIZ"), oq.PauliString("ZIII"))


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("compile_mode", [None, "default", "reduce-overhead"])
def test_physical_cuda_readout_modes(precision, compile_mode, cuda_readout_case, monkeypatch):
    torch = _physical_cuda()
    engine = oq.CUDABackend(
        precision=precision,
        device=f"cuda:{torch.cuda.current_device()}",
        compile_mode=compile_mode,
    )
    circuit, observables = cuda_readout_case
    modes, compile_native = [], torch.compile

    def observe(*args, **kwargs):
        modes.append(kwargs.get("mode"))
        return compile_native(*args, **kwargs)

    monkeypatch.setattr(torch, "compile", observe)
    tolerance = 3e-5 if precision == "float32" else 2e-12
    for offset in (0.0, 0.2, -0.3, 0.5):
        rows = [{"x": float(v)} for v in np.linspace(-1, 1, 35) + offset]
        np.testing.assert_allclose(
            oq.expectations_batch(circuit, observables, rows, backend=engine),
            oq.expectations_batch(circuit, observables, rows, backend="numpy"),
            atol=tolerance,
        )
    assert set(modes) == (set() if compile_mode is None else {compile_mode})
    _report(
        torch,
        f"cuda-{precision}-{compile_mode or 'eager'}",
        precision=precision,
        compile_mode=compile_mode,
        readouts=True,
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_physical_cuda_sampling_states_and_resident_gradients(precision, cuda_readout_case):
    torch = _physical_cuda()
    device = f"cuda:{torch.cuda.current_device()}"
    engine = oq.CUDABackend(precision=precision, device=device)
    circuit, observables = cuda_readout_case
    tolerance = 3e-5 if precision == "float32" else 2e-12
    results = oq.execute_batch([oq.Circuit(2).x(1)] * 3, backend=engine, shots=31)
    assert [result.counts for result in results] == [{"01": 31}] * 3
    states = [oq.Circuit(1).ry(0.2, 0), oq.Circuit(2).h(1)]
    for result, state in zip(oq.execute_batch(states, backend=engine), states, strict=True):
        np.testing.assert_allclose(
            result.statevector, oq.statevector(state, backend="numpy"), atol=tolerance
        )
    angles = torch.tensor(
        [0.2, -0.4], device=device, dtype=getattr(torch, precision), requires_grad=True
    )
    values = oq.expectations(circuit, (observables[0],), {"x": angles}, backend="torch")
    gradient = torch.autograd.grad(values.sum(), angles)[0]
    assert values.device == gradient.device == angles.device
    torch.testing.assert_close(gradient, -angles.sin(), atol=tolerance, rtol=tolerance)
    _report(
        torch,
        f"cuda-{precision}-resident-gradients",
        precision=precision,
        sampling=True,
        gradients=True,
    )


def test_physical_cuda_factor_allocation_and_implicit_gradient():
    torch = _physical_cuda()
    from openqml import finance

    returns = np.random.default_rng(17).normal(size=(4, 32)) * 0.005
    mean = np.random.default_rng(18).normal(size=32) * 0.0001
    plan = finance.AllocationPlan(ridge=0.1, turnover=0, tolerance=1e-5)

    def evaluate(device, dtype):
        samples = torch.tensor(returns, device=device, dtype=dtype)
        mu = torch.tensor(mean, device=device, dtype=dtype, requires_grad=True)
        weights = plan.solve(mu, finance.factor_risk(samples)).weights
        gradient = torch.autograd.grad(weights.square().sum(), mu)[0]
        return weights.detach(), gradient

    actual, gradient = evaluate("cuda", torch.float32)
    expected, expected_gradient = evaluate("cpu", torch.float64)
    assert actual.device.type == gradient.device.type == "cuda"
    np.testing.assert_allclose(actual.cpu(), expected, atol=3e-5)
    np.testing.assert_allclose(gradient.cpu(), expected_gradient, atol=3e-4)
    _report(torch, "cuda-allocation", factor_allocation=True, implicit_gradient=True)


def test_physical_cuda_openqml_kernels_and_reversible_training(monkeypatch):
    torch = _physical_cuda()
    from openqml.compute._contraction_program import ContractionKernel
    from openqml.sim import _triton_kernels
    from openqml.sim.dense import _TensorOps

    launches = {"gate": 0, "contraction": 0}

    def observe(function, name):
        def run(*args, **kwargs):
            launches[name] += 1
            return function(*args, **kwargs)

        return run

    for name in launches:
        key = "launch_" + name
        monkeypatch.setattr(_triton_kernels, key, observe(getattr(_triton_kernels, key), name))
    x = oq.Parameter("x")
    circuit = oq.Circuit(7).h(0).rx(x, 6).cx(6, 1).ccx(1, 0, 3).ry(x / 2, 3)
    expected = oq.statevector(circuit, {"x": 0.741}, backend="numpy")
    result = oq.execute(circuit, {"x": 0.741}, backend="gpu")
    np.testing.assert_allclose(result.statevector, expected, atol=1e-12)
    obs = oq.PauliString("IIIZIII")
    generator = torch.Generator(device="cuda").manual_seed(17)
    for dtype in (torch.float32, torch.float64):
        tolerance = 1e-4 if dtype == torch.float32 else 1e-10
        tolerances = dict(atol=tolerance, rtol=tolerance)

        def training(device, dtype=dtype):
            value = torch.tensor([0.32, -0.48], dtype=dtype, device=device, requires_grad=True)
            out = oq.expectation(
                circuit, obs, {"x": value}, backend="torch", checkpoint_interval="adjoint"
            )
            return out.detach(), torch.autograd.grad(out.sum(), value)[0]

        gpu, cpu = training("cuda"), training("cpu")
        for a, b in zip(gpu, cpu, strict=True):
            torch.testing.assert_close(a.cpu(), b, **tolerances)
        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        a, b = (
            torch.randn(
                (2,) * 5,
                dtype=complex_dtype,
                device="cuda",
                generator=generator,
                requires_grad=True,
            )
            for _ in range(2)
        )
        a = a.conj()
        plan = ContractionKernel.compile("akbcd", "efgkh", "k")
        fused = plan.apply(a, b, _TensorOps("torch", a.real))
        left, right = (tensor.detach().cpu().requires_grad_() for tensor in (a, b))
        ref = torch.einsum("akbcd,efgkh->abcdefgh", left, right)
        torch.testing.assert_close(fused.detach().cpu(), ref, **tolerances)
        torch.testing.assert_close(
            tuple(grad.cpu() for grad in torch.autograd.grad(fused.real.sum(), (a, b))),
            torch.autograd.grad(ref.real.sum(), (left, right)),
            **tolerances,
        )
    assert all(launches.values())
    _report(torch, "openqml-native-kernels", launches=launches, reversible_gradient=True)
