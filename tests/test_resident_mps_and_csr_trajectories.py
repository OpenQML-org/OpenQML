"""Numerical, compilation and physical-device regressions for resident kernels."""

import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

import openqml as oq
from openqml.runtime import ExecutionOptions
from openqml.sim import MPSBackend, PauliLindbladPlan


def _lindblad():
    return PauliLindbladPlan(oq.Hamiltonian((oq.PauliString("X", 0.3),)), {(0, "X"): 0.5})


def _ghz_batch(width):
    circuits = []
    for angle in (0.37, 0.61, 1.14):
        circuit = oq.Circuit(width).ry(angle, 0)
        for wire in range(width - 1):
            circuit = circuit.cx(wire, wire + 1)
        circuits.append(circuit)
    obs = (
        oq.SparsePauliString(width, {width - 1: "Z"}),
        oq.SparsePauliString(width, {0: "Z", width - 1: "Z"}),
    )
    return tuple(circuits), obs


def _cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Requires a physical CUDA GPU.")
    return torch


def test_batched_mps_resident_algebra_on_cpu():
    torch = pytest.importorskip("torch")
    from openqml.sim._mps_cuda import resident_readout

    circuits, obs = _ghz_batch(72)
    opts = ExecutionOptions(max_memory_mb=32)
    backend = MPSBackend(max_bond_dimension=4)
    result = resident_readout(backend, circuits, obs, opts, torch, torch.device("cpu"))
    np.testing.assert_allclose(
        [r.values for r in result],
        backend.expectations_batch(circuits, obs, options=opts),
        atol=2e-12,
    )
    truncated = MPSBackend(max_bond_dimension=1, max_discarded_weight=0.51)
    bell = oq.Circuit(72).h(0).cx(0, 71)
    (report,) = resident_readout(
        truncated, (bell,), obs, opts, torch, torch.device("cpu"), truncate=True
    )
    assert report.max_bond_dimension == 1
    np.testing.assert_allclose(report.discarded_weight, 0.5, atol=1e-13)
    assert abs(report.values[0]) <= report.absolute_error_bounds[0]


def test_randomized_mps_split_uses_thin_svd_and_preserves_readout_error_bound(monkeypatch):
    torch = pytest.importorskip("torch")
    from openqml.sim._mps_cuda import resident_readout

    rng = np.random.default_rng(712)
    initial = oq.mps_encode_amplitudes(
        rng.normal(size=256) + 1j * rng.normal(size=256), max_bond_dimension=4
    )
    circuits = tuple(oq.Circuit(8).cx(3, 4).ry(angle, 4).cx(4, 3) for angle in (0.18, 0.72))
    obs = (oq.PauliString("IIZXIIII"), oq.PauliString("IIIZIZII"))
    opts = ExecutionOptions(max_memory_mb=64)
    expected = [
        MPSBackend(max_bond_dimension=16)
        .readout(c, obs, options=opts, initial_state=initial)
        .values
        for c in circuits
    ]
    seen = []
    svd = torch.linalg.svd

    def capture(matrix, *args, **kwargs):
        seen.append(tuple(matrix.shape))
        return svd(matrix, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", capture)
    reports = resident_readout(
        MPSBackend(max_bond_dimension=4, cuda_truncation="randomized"),
        circuits,
        obs,
        opts,
        torch,
        torch.device("cpu"),
        initial=initial,
        truncate=True,
    )
    assert seen and all(shape[-2] == 5 and shape[-1] == 8 for shape in seen)
    for report, exact in zip(reports, expected, strict=True):
        assert np.all(
            np.abs(np.asarray(report.values) - exact)
            <= np.asarray(report.absolute_error_bounds) + 1e-12
        )
        assert report.max_bond_dimension <= 4


def test_physical_cuda_randomized_schmidt_residual():
    torch = _cuda()
    from openqml.sim._mps_cuda import _range_split

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(418)
    theta = torch.randn((8, 128, 112), generator=rng, device=device, dtype=torch.complex128)
    sketches = {}
    for _ in range(2):
        left, right, lost = _range_split(torch, theta, 32, 44, sketches)
    projected = left @ right
    vector_norm = torch.linalg.vector_norm
    norm = vector_norm(theta, dim=(-2, -1))
    torch.testing.assert_close(
        vector_norm(projected, dim=(-2, -1)), torch.ones(8, device=device, dtype=norm.dtype)
    )
    overlap = ((projected.conj() * theta).sum(dim=(-2, -1)) / norm).abs()
    assert torch.all(1 - overlap.square() <= lost + 1e-12)
    if directory := os.environ.get("OPENQML_HARDWARE_REPORT_DIR"):

        def timing(operation):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(5):
                operation()
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) / 5

        timings = {
            "shape": list(theta.shape),
            "bond_rank": 32,
            "full_svd_ms": timing(lambda: torch.linalg.svd(theta, full_matrices=False)),
            "range_split_ms": timing(lambda: _range_split(torch, theta, 32, 44, sketches)),
            "max_discarded_weight": float(lost.max()),
        }
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "randomized-schmidt.json").write_text(json.dumps(timings, indent=2))


@pytest.mark.parametrize("sm", (80, 89, 90, 100, 120))
def test_csr_trajectories_offline_cuda_compile(sm):
    pytest.importorskip("triton")
    pytest.importorskip("torch")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    from openqml.sim._lindblad_triton import _sample_csr

    types = (
        "*i64",
        "*i64",
        "*i8",
        "*fp64",
        "*fp64",
        "*fp64",
        "*fp64",
        "*i64",
        "*fp64",
        "*i64",
        "i32",
        "i32",
        "i32",
    )
    signature = dict(zip(_sample_csr.arg_names[: len(types)], types, strict=True))
    kernel = compile(
        ASTSource(_sample_csr, signature, {"BLOCK": 128, "CUDA": True}),
        target=GPUTarget("cuda", sm, 32),
    )
    assert kernel.asm["cubin"]


@pytest.mark.parametrize("sm", (80, 89, 90, 100, 120))
@pytest.mark.parametrize("dtype", ("fp32", "fp64"))
def test_batched_mps_offline_cuda_compile(sm, dtype):
    pytest.importorskip("triton")
    pytest.importorskip("torch")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    from openqml.sim import _triton_kernels as kernels

    kernels._ensure_triton()
    for fn, pointers in (
        (kernels._mps_apply_1q_site_kernel, 3),
        (kernels._mps_contract_2q_gate_kernel, 4),
    ):
        types = ["*" + dtype] * pointers + ["i32"] * (len(fn.arg_names) - pointers - 1)
        signature = dict(zip(fn.arg_names[:-1], types, strict=True))
        compiled = compile(
            ASTSource(fn, signature, {"BLOCK": 64}), target=GPUTarget("cuda", sm, 32)
        )
        assert compiled.asm["cubin"]


@pytest.mark.parametrize("dtype", ("complex64", "complex128"))
def test_batched_mps_interleaved_device_contractions(dtype):
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
        device = torch.device("cuda")
    elif os.environ.get("TRITON_INTERPRET") == "1":
        device = torch.device("cpu")
    else:
        pytest.skip("Requires CUDA or the Triton interpreter.")
    from openqml.sim._device_ops import apply_device_mps_1q_site, contract_device_mps_2q_gate

    dtype = getattr(torch, dtype)
    rng = torch.Generator(device=device).manual_seed(184)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device=device, dtype=dtype)

    # Real strided and broadcast inputs: each row may have a different gate.
    for batch, mid in ((1, 1), (3, 3), (17, 8)):
        left = rand(1, 3, 2, mid).expand(batch, -1, -1, -1)
        right = rand(batch, mid, 5, 2).transpose(-1, -2)
        one = rand(batch, 2, 2).transpose(-1, -2)
        two = rand(batch, 4, 4).transpose(-1, -2)
        actual = apply_device_mps_1q_site(left, one)
        torch.testing.assert_close(actual, one[:, None] @ left)
        actual = contract_device_mps_2q_gate(left, right, two)
        theta = left.reshape(batch, 6, mid) @ right.reshape(batch, mid, 10)
        expected = (two[:, None] @ theta.reshape(batch, 3, 4, 5)).reshape(batch, 6, 10)
        torch.testing.assert_close(actual, expected)
        shared = contract_device_mps_2q_gate(left[0], right[0], two[0])
        torch.testing.assert_close(shared, expected[0])


def test_resident_mps_packs_parameter_gate_uploads(monkeypatch):
    torch = pytest.importorskip("torch")
    from openqml.sim._mps_cuda import resident_readout

    circuits = []
    for row in range(5):
        c = oq.Circuit(8)
        for gate in range(41):
            c = c.ry((row + gate + 1) / 50, gate % 8).rz(gate / 17, gate % 8)
        circuits.append(c.cx(0, 1))
    observables = (oq.PauliString("ZIIIIIII"), oq.PauliString("XXIIIIII"))
    backend = MPSBackend(max_bond_dimension=4)
    options = ExecutionOptions(max_memory_mb=8)
    expected = backend.expectations_batch(circuits, observables, options=options)
    uploads = []
    original = torch.from_numpy

    def track(array):
        uploads.append(array.size)
        return original(array)

    monkeypatch.setattr(torch, "from_numpy", track)
    reports = resident_readout(backend, circuits, observables, options, torch, torch.device("cpu"))
    np.testing.assert_allclose([report.values for report in reports], expected, atol=2e-12)
    assert uploads == [5 * 82 * 4]


@pytest.mark.parametrize("native", (False, True))
def test_csr_trajectories_interpreter_matches_analytic_dynamics(native, monkeypatch):
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires Triton's interpreter at process startup.")
    from openqml.sim import _lindblad_triton, _rust

    # Test the real Triton kernel and the normal planner on the interpreter;
    # the production CUDA device validation remains unchanged.
    monkeypatch.setattr(_lindblad_triton, "cuda_device", lambda device: torch.device("cpu"))
    plan = _lindblad()
    if native:
        if _rust.lindblad_kernel() is None:
            pytest.skip("The optional Rust library is unavailable.")

        def unexpected_row(*args):
            pytest.fail("Triton must reuse the Rust orbit rather than rebuild Python rows.")

        monkeypatch.setattr(plan, "_row", unexpected_row)
    else:
        monkeypatch.setattr(_rust, "lindblad_kernel", lambda: None)
    observable = oq.PauliString("Y")
    kwargs = dict(samples=4099, seed=613, backend="triton")
    result = plan.estimate(observable, 0.7, max_jumps=10_000, **kwargs)
    assert result.backend == "triton" and result.jumps > 0
    np.testing.assert_allclose(
        result.value, -math.exp(-0.7) * math.sin(0.42), atol=5 * result.standard_error
    )
    cached = plan._rust_orbit_cache
    if native:
        assert cached is not None
    else:
        assert cached is None
    with pytest.raises(oq.ResourceError, match="max_jumps"):
        plan.estimate(observable, 0.7, max_jumps=1, **kwargs)
    assert plan._rust_orbit_cache is cached


def test_physical_cuda_resident_mps_and_triton_matches_reference():
    _cuda()
    pytest.importorskip("triton")
    circuits, obs = _ghz_batch(72)
    opts = ExecutionOptions(max_memory_mb=128)
    gpu = MPSBackend(device="cuda", max_bond_dimension=4)
    ref = MPSBackend(max_bond_dimension=4)
    np.testing.assert_allclose(
        gpu.expectations_batch(circuits, obs, options=opts),
        ref.expectations_batch(circuits, obs, options=opts),
        atol=2e-11,
    )
    bell = oq.Circuit(72).h(0).cx(0, 71)
    truncated = MPSBackend(device="cuda", max_bond_dimension=1, max_discarded_weight=0.51)
    np.testing.assert_allclose(truncated.readout(bell, obs, options=opts).discarded_weight, 0.5)
    plan = _lindblad()
    report = plan.estimate(oq.PauliString("Y"), 0.7, samples=500_000, seed=133, backend="triton")
    assert report.backend == "triton" and report.jumps > 0
    np.testing.assert_allclose(
        report.value, -math.exp(-0.7) * math.sin(0.42), atol=5 * report.standard_error
    )


def test_physical_cuda_profile_warm_kernels_and_host_sync():
    torch = _cuda()
    triton = pytest.importorskip("triton")
    report_dir = os.environ.get("OPENQML_HARDWARE_REPORT_DIR")
    if not report_dir:
        pytest.skip("Set the hardware report directory to collect profiling artifacts.")
    from openqml.sim._triton_kernels import launch_fused_batched_pauli_expectations

    def pauli(count):
        return launch_fused_batched_pauli_expectations(state, [1] * count, [3] * count, [1] * count)

    def mps():
        return engine.expectations_batch(circuits, obs, options=opts)

    def mps_truncated():
        return truncated.expectations_batch(circuits, obs, options=opts)

    def pauli_device_metadata():
        return launch_fused_batched_pauli_expectations(state, *device_masks)

    def lindblad():
        return plan.estimate(oq.PauliString("Y"), 0.7, samples=500_000, seed=17, backend="triton")

    state = torch.ones((8, 4096), dtype=torch.complex128, device="cuda") / 64
    device_masks = [
        torch.full((3,), value, device="cuda", dtype=torch.int64) for value in (1, 3, 1)
    ]
    engine = MPSBackend(device="cuda", max_bond_dimension=4)
    truncated = MPSBackend(device="cuda", max_bond_dimension=1, max_discarded_weight=0.75)
    circuits, obs = _ghz_batch(72)
    opts = ExecutionOptions(max_memory_mb=128)
    plan = _lindblad()
    workloads = {
        "pauli_readout": lambda: pauli(3),
        "pauli_device_metadata": pauli_device_metadata,
        "mps_batch": mps,
        "mps_truncation": mps_truncated,
        "lindblad_csr": lindblad,
    }
    timings = {}
    for name, workload in workloads.items():
        durations = []
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            workload()
            torch.cuda.synchronize()
            durations.append(1000 * (time.perf_counter() - start))
        timings[name] = {
            "first_call_ms": durations[0],
            "steady_median_ms": statistics.median(durations[1:]),
        }

    misses = []
    runtime = triton.knobs.runtime
    previous = runtime.jit_cache_hook

    def count_miss(*args, **kwargs):
        misses.append(str(kwargs.get("key", "kernel")))
        if previous is not None:
            return previous(*args, **kwargs)
        return None

    runtime.jit_cache_hook = count_miss
    try:
        for count in (2, 5, 7):
            pauli(count)
    finally:
        runtime.jit_cache_hook = previous
    assert not misses, f"Changing Pauli observable count recompiled {len(misses)} kernels."

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        for name, workload in workloads.items():
            with torch.profiler.record_function(name):
                workload()

    def within(event, name):
        parent = event.cpu_parent
        while parent:
            if parent.name == name:
                return True
            parent = parent.cpu_parent
        return False

    sync = {}
    for name in workloads:
        events = [event for event in profile.events() if within(event, name)]
        sync[name] = {
            "host_waits": sum("Synchronize" in event.name for event in events),
            "scalar_reads": sum("_local_scalar_dense" in event.name for event in events),
        }
    assert sync["pauli_readout"]["scalar_reads"] == 0
    assert sync["pauli_device_metadata"]["scalar_reads"] == 0
    directory = Path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(directory / "resident-kernels-trace.json"))
    data = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "workloads": timings,
        "synchronization": sync,
        "warm_compile_misses": len(misses),
    }
    (directory / "resident-kernels-profile.json").write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )


@pytest.mark.parametrize("target", ["cpu", "cuda"])
def test_resident_multisite_batched_exact_and_truncated(target):
    torch = pytest.importorskip("torch")
    if target == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires a physical CUDA GPU.")
    from openqml.sim._mps_cuda import resident_readout

    rng = np.random.default_rng(212)
    matrices = [
        np.linalg.qr(rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)))[0]
        for _ in range(3)
    ]
    circuits = tuple(
        oq.Circuit(6).ry(angle, 4).h(2).cx(2, 5).unitary(mat, 5, 0, 3, 1).ccx(1, 4, 2)
        for angle, mat in zip((0.2, 0.4, 0.7), matrices, strict=True)
    )
    obs = tuple(oq.PauliString(word) for word in ("XYZIXY", "IIZIII", "ZZZZZZ"))
    opts = ExecutionOptions(max_memory_mb=32)
    reference = oq.expectations_batch(circuits, obs, backend="numpy")
    exact = resident_readout(MPSBackend(), circuits, obs, opts, torch, torch.device(target))
    np.testing.assert_allclose([r.values for r in exact], reference, atol=2e-12)
    truncated = resident_readout(
        MPSBackend(max_bond_dimension=1, max_discarded_weight=0.2),
        circuits,
        obs,
        opts,
        torch,
        torch.device(target),
        truncate=True,
    )
    assert all(r.max_bond_dimension == 1 for r in truncated)
    assert all(r.discarded_weight > 0 for r in truncated)
    assert np.all(
        np.abs(reference - [r.values for r in truncated])
        <= np.array([r.absolute_error_bounds for r in truncated]) + 1e-12
    )
