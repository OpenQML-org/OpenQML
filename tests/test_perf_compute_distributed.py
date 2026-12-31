"""Correctness and performance tests for openqml.compute._distributed."""

import math
import os
import statistics
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

import openqml as q
from openqml.compute._contraction import TensorNetworkPlan
from openqml.compute._distributed import (
    DistributedTensorPlan,
    Interconnect,
    _build_step_meta,
    _contiguous_stride,
    _layouts,
    _local_elements,
    _plan_graph,
    _redistribution,
)


def _make_circuit(n_qubits: int, layers: int = 3):
    x, w = q.Parameter("x"), q.Parameter("w")
    builder = q.CircuitBuilder(n_qubits)
    for i in range(n_qubits):
        builder.ry(x + w * (i + 1), i).rz(w, i)
    for _ in range(layers):
        for i in range(n_qubits - 1):
            builder.rxx(w, i, i + 1)
    return builder.build()


def _hw(latency: float = 0.0) -> Interconnect:
    return Interconnect(1e10, 1e11, 1e13, latency)


def _ref_local_elements(labels, layout):
    return 1 << (len(labels) - sum(x in labels for x in layout if x is not None))


def _ref_redistribution(labels, old, new, hardware):
    size = 16 * max(_ref_local_elements(labels, old), _ref_local_elements(labels, new))
    changes = sum(a != b and a in labels for a, b in zip(old, new, strict=True))
    return (
        changes * (hardware.collective_latency + size / hardware.network_bandwidth),
        changes * size,
    )


def _ref_plan_graph(graph, bits, hardware, budget, beam_width, max_layouts, charge):
    desc, _, labels, steps, _, _, _, _ = graph
    empty = (None,) * bits
    sizes = {i: row for i, row in enumerate(labels)}
    states = [(0.0, dict.fromkeys(range(len(desc)), empty), (), 0, 0)]
    for k, (a, b, la, lb, shared, out) in enumerate(steps):
        next_states = {}
        for elapsed, live, schedule, peak, traffic in states:
            for layout in _layouts(la, lb, shared, live[a], live[b], bits, max_layouts):
                charge()
                new_a = tuple(x if x in la else None for x in layout)
                new_b = tuple(x if x in lb else None for x in layout)
                new_out = tuple(x if x in out else None for x in layout)
                comm_a, bytes_a = _ref_redistribution(la, live[a], new_a, hardware)
                comm_b, bytes_b = _ref_redistribution(lb, live[b], new_b, hardware)
                old_size = sum(
                    _ref_local_elements(sizes[i], placement) for i, placement in live.items()
                )
                ea, eb = _ref_local_elements(la, new_a), _ref_local_elements(lb, new_b)
                eo = _ref_local_elements(out, new_out)
                workspace = 16 * (
                    old_size
                    + 2 * sum(1 << len(row) for row in graph[1])
                    + 4
                    * (
                        _ref_local_elements(la, live[a])
                        + _ref_local_elements(lb, live[b])
                        + ea
                        + eb
                        + eo
                    )
                )
                if workspace > budget:
                    continue
                reduced = sum(x in shared for x in layout if x is not None)
                partial_bytes = reduced * 16 * eo
                comm = comm_a + comm_b + reduced * hardware.collective_latency
                comm += partial_bytes / hardware.network_bandwidth
                work = (1 << (len(out) + len(shared))) / (1 << sum(x is not None for x in layout))
                gemm = max(
                    work / hardware.compute_flops,
                    16 * (ea + eb + eo) / hardware.memory_bandwidth,
                )
                updated = {i: v for i, v in live.items() if i not in (a, b)}
                updated[len(desc) + k] = new_out
                key = tuple(updated.items())
                candidate = (
                    elapsed + comm + gemm,
                    updated,
                    schedule + (layout,),
                    max(peak, workspace),
                    traffic + bytes_a + bytes_b + partial_bytes,
                )
                if key not in next_states or candidate[0] < next_states[key][0]:
                    next_states[key] = candidate
        if not next_states:
            raise q.ResourceError("No distributed layout fits the per-rank memory budget.")
        states = sorted(next_states.values(), key=lambda s: s[0])[:beam_width]
        replicated = next(
            (
                s
                for s in next_states.values()
                if all(all(x is None for x in layout) for layout in s[1].values())
            ),
            None,
        )
        if replicated is not None and all(s is not replicated for s in states):
            states.append(replicated)
        sizes[len(desc) + k] = out
        sizes.pop(a)
        sizes.pop(b)
    best = min(states, key=lambda s: s[0])
    return best[2], best[3], best[4], best[0]


def test_lazy_imports_clean_subprocess():
    code = (
        "import sys, openqml, openqml.compute, openqml.compute._distributed; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    env = dict(os.environ)
    src_path = str(Path(__file__).resolve().parent.parent / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_contiguous_stride_matches_reference():
    shapes = [
        (),
        (7,),
        (3, 5),
        (2, 4, 6),
        (2, 3, 4, 5),
        (1, 2, 1, 2, 2, 2),
        (2, 2, 2, 2, 2, 2, 2),
    ]
    for shape in shapes:
        expected = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
        assert _contiguous_stride(shape) == expected


def test_local_elements_and_redistribution_exactness():
    hw = _hw(1e-6)
    cases = [
        ((0, 1), (None, None), (0, 1)),
        ((0, 1), (0, None), (None, None)),
        ((0, 1, 2, 3), (0, 1, None), (1, 0, 2)),
        ((0, 1, 2, 3, 4, 5), (0, 2, 4, None), (0, 2, 4, 5)),
        ((0, 1, 2, 3, 4, 5), (0, 2, 4, None), (1, 3, None, 5)),
    ]
    for labels, old, new in cases:
        assert _local_elements(labels, old) == _ref_local_elements(labels, old)
        assert _local_elements(frozenset(labels), new) == _ref_local_elements(labels, new)
        t_got, b_got = _redistribution(labels, old, new, hw)
        t_ref, b_ref = _ref_redistribution(labels, old, new, hw)
        assert abs(t_got - t_ref) < 1e-15
        assert b_got == b_ref

    with pytest.raises(ValueError):
        _redistribution((0, 1), (0,), (0, 1), hw)


def test_layouts_accepts_sequences_and_caches_consistently():
    a = _layouts([0, 1, 2], [2, 3, 4], [2], [0, None], [None, 3], 2, 10)
    b = _layouts((0, 1, 2), (2, 3, 4), (2,), (0, None), (None, 3), 2, 10)
    assert a == b
    assert len(a) <= 10
    assert len(set(a)) == len(a)
    assert (None, None) in a
    assert (0, None) in a
    assert (None, 3) in a
    assert (0, 3) in a


@pytest.mark.parametrize(
    "n_qubits,pauli,world_size,latency,beam_width,max_layouts",
    [
        (5, "XYZXZ", 2, 0.0, 4, 12),
        (5, "XYZXZ", 4, 0.0, 4, 12),
        (5, "XYZXZ", 4, 1e-9, 4, 12),
        (5, "XYZXZ", 4, 10.0, 1, 12),
        (5, "XYZXZ", 4, 10.0, 2, 12),
        (7, "XYZXZYX", 8, 0.0, 4, 12),
        (7, "XYZXZYX", 8, 1e-8, 4, 12),
    ],
)
def test_plan_graph_matches_reference_exactly(
    n_qubits, pauli, world_size, latency, beam_width, max_layouts
):
    c = _make_circuit(n_qubits, layers=3)
    obs = (q.PauliString(pauli),)
    hw = _hw(latency)
    plan = DistributedTensorPlan(
        c, obs, world_size, hw, beam_width=beam_width, max_layouts=max_layouts
    )
    bits = world_size.bit_length() - 1
    budget = 256 * 2**20 - plan._plan._metadata_bytes

    ref_work = 0
    opt_work = 0

    def charge_ref():
        nonlocal ref_work
        ref_work += 1

    def charge_opt():
        nonlocal opt_work
        opt_work += 1

    for idx, graph in enumerate(plan._plan._graphs):
        ref_sched, ref_peak, ref_comm, ref_sec = _ref_plan_graph(
            graph, bits, hw, budget, beam_width, max_layouts, charge_ref
        )
        opt_sched, opt_peak, opt_comm, opt_sec = _plan_graph(
            graph, bits, hw, budget, beam_width, max_layouts, charge_opt
        )
        assert opt_sched == ref_sched
        assert plan._schedules[idx] == ref_sched
        assert opt_peak == ref_peak
        assert opt_comm == ref_comm
        assert abs(opt_sec - ref_sec) < 1e-13

    assert opt_work == ref_work
    assert plan.layout_work == ref_work


def test_step_meta_consistency():
    meta = _build_step_meta((None, None), (0, 1), (1, 2), (1,))
    assert meta[0] is True  # is_replicated
    assert meta[12:15] == (2, 2, 2)  # dim_a, dim_k, dim_b

    meta_sharded = _build_step_meta((0, 1), (0, 1), (1, 2), (1,))
    assert meta_sharded[0] is False
    assert meta_sharded[15:18] == (1, 1, 2)  # local_a, local_k, local_b


def test_plan_validation_guards():
    c = _make_circuit(4, layers=2)
    obs = (q.PauliString("XYZX"),)
    with pytest.raises(q.ValidationError, match="power-of-two"):
        DistributedTensorPlan(c, obs, 3, _hw(), strategy="tensor")
    with pytest.raises(q.ValidationError, match="Interconnect"):
        DistributedTensorPlan(c, obs, 2, object())
    with pytest.raises(q.ValidationError, match="boolean"):
        DistributedTensorPlan(c, obs, 2, _hw(), rematerialize=1)
    with pytest.raises(q.ValidationError, match="positive"):
        Interconnect(0.0, 1e11, 1e13, 0.0)
    with pytest.raises(q.ValidationError, match="nonnegative"):
        Interconnect(1e10, 1e11, 1e13, -1.0)
    with pytest.raises(q.ResourceError, match="max_layout_work"):
        DistributedTensorPlan(c, obs, 4, _hw(), max_layout_work=1)
    with pytest.raises(q.ResourceError, match="memory"):
        DistributedTensorPlan(c, obs, 4, _hw(), max_memory_mb=0.001)


def _gloo_eval_worker(rank, directory, size):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / "init").as_uri(),
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh_shape = (2,) * (size.bit_length() - 1)
        mesh = init_device_mesh("cpu", mesh_shape)
        c = _make_circuit(5, layers=3)
        obs = (
            q.PauliString("XYZXZ"),
            q.Hamiltonian((q.PauliString("ZZZZZ", 0.35), q.PauliString("XIIII", -0.25))),
        )
        like = torch.empty((), dtype=torch.float64)
        ref_plan = TensorNetworkPlan(c, obs)

        # Test sharded (latency=0), partially sharded (latency=1e-9), and replicated (latency=10)
        for latency, batch_x in (
            (0.0, [0.2, -0.3, 0.4]),
            (1e-9, [[0.2], [-0.3]]),
            (10.0, [0.15, -0.25]),
        ):
            plan = DistributedTensorPlan(c, obs, size, _hw(latency), rematerialize=True)
            bindings = {
                "w": torch.tensor(0.41, dtype=torch.float64, requires_grad=True),
                "x": torch.tensor(batch_x, dtype=torch.float64, requires_grad=True),
            }
            expected = ref_plan.evaluate(bindings, backend="torch", like=like)
            actual = plan.evaluate(bindings, mesh=mesh, like=like)
            max_err = float((actual - expected).abs().max().detach())
            assert max_err < 1e-13, f"Forward mismatch ({latency}): {max_err}"

            # Second call reuses _step_cache
            actual2 = plan.evaluate(bindings, mesh=mesh, like=like)
            assert float((actual2 - expected).abs().max().detach()) < 1e-13

            grad_got = torch.autograd.grad(actual.square().sum(), tuple(bindings.values()))
            grad_ref = torch.autograd.grad(expected.square().sum(), tuple(bindings.values()))
            for g, r in zip(grad_got, grad_ref, strict=True):
                assert float((g - r).abs().max().detach()) < 1e-11
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Gloo distributed integration")
@pytest.mark.parametrize("size", (2, 4))
def test_gloo_exact_forward_and_gradients_all_schedule_regimes(tmp_path, size):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch.distributed.tensor")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    torch.multiprocessing.spawn(
        _gloo_eval_worker, args=(str(tmp_path), size), nprocs=size, join=True
    )


def test_perf_plan_graph_and_layout_cache_speed():
    c8 = _make_circuit(8, layers=4)
    obs8 = (q.PauliString("XYZXZYXZ"),)
    hw = _hw(0.0)
    plan = DistributedTensorPlan(c8, obs8, 8, hw, beam_width=6, max_layouts=16)
    g8 = plan._plan._graphs[0]
    budget = 256 * 2**20 - plan._plan._metadata_bytes

    # Warmup
    _plan_graph(g8, 3, hw, budget, 6, 16, None, _work_state=[0, 100_000])

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _plan_graph(g8, 3, hw, budget, 6, 16, None, _work_state=[0, 100_000])
        times.append(time.perf_counter() - t0)
    median_ms = statistics.median(times) * 1000.0
    assert median_ms < 150.0, f"_plan_graph regression: {median_ms:.2f} ms"

    # Cached _layouts throughput
    args = (
        (0, 1, 2, 3, 4, 5),
        (3, 4, 5, 6, 7, 8),
        (3, 4, 5),
        (0, 1, None, None),
        (None, None, 6, 7),
        4,
        16,
    )
    _layouts(*args)
    t0 = time.perf_counter()
    for _ in range(2000):
        _layouts(*args)
    per_call_us = (time.perf_counter() - t0) * 1e6 / 2000.0
    assert per_call_us < 20.0, f"_layouts cache regression: {per_call_us:.2f} us/call"


def test_layout_candidates_share_compute_policy():
    from openqml.compute import ComputePolicy, compute_context

    args = ((0, 1, 2), (2, 3, 4), (2,), (0, None), (None, 3), 2, 10)
    with compute_context(policy=ComputePolicy(cache_bytes=16384)) as kernel:
        first = _layouts(*args)
        assert _layouts(*args) is first
        assert kernel.cache_info()["entries"] == 1
        with compute_context(policy=ComputePolicy(cache_bytes=0)) as disabled:
            second = _layouts(*args)
            assert second == first and second is not first
            assert disabled.cache_info()["entries"] == 0
        assert _layouts(*args) is first
