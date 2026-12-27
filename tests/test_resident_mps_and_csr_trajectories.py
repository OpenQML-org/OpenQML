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


def test_csr_trajectories_offline_cuda_compile():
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
        target=GPUTarget("cuda", 80, 32),
    )
    assert kernel.asm["cubin"]


def test_csr_trajectories_interpreter_matches_analytic_dynamics():
    pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires Triton's interpreter at process startup.")
    from openqml.sim._lindblad_triton import sample_orbit

    orbit, growth = _lindblad()._orbit((1, 1), 8, pack_limit=8)
    moments = orbit.moments(lambda x, z: float(x == 0))
    kwargs = dict(
        time=0.7,
        log_bound=growth * 0.7,
        samples=4099,
        seed=613,
        workspace=4096,
        device=torch.device("cpu"),
    )
    value, error, jumps = sample_orbit(orbit, moments, max_jumps=10_000, **kwargs)
    assert jumps > 0
    np.testing.assert_allclose(value, -math.exp(-0.7) * math.sin(0.42), atol=5 * error)
    with pytest.raises(oq.ResourceError, match="max_jumps"):
        sample_orbit(orbit, moments, max_jumps=1, **kwargs)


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
