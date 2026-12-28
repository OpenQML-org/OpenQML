"""Correctness, caching, lazy-import, and performance tests for HPCBatchSimulator."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from openqml.autodiff.adjoint import adjoint_vjp
from openqml.errors import ResourceError, ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.ir.parameters import Parameter
from openqml.sim.dense import expectations, statevector
from openqml.sim.hpc_batch import (
    HPCBatchConfig,
    HPCBatchSimulator,
    HPCBenchmarkReport,
    HPCProfileReport,
)


def _make_vqe_circuit(n: int, layers: int = 2, prefix_layers: int = 1) -> Circuit:
    c = Circuit(n)
    for _ in range(prefix_layers):
        for q in range(n):
            c = c.h(q)
        for q in range(0, n - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n - 1, 2):
            c = c.cz(q, q + 1)
    for layer in range(layers):
        for q in range(n):
            c = c.ry(Parameter(f"ry_{layer}_{q}"), q)
            c = c.rz(Parameter(f"rz_{layer}_{q}"), q)
        for q in range(n - 1):
            c = c.cx(q, q + 1)
    return c


def _make_bindings_list(
    circuit: Circuit, batch_size: int, seed: int = 42
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    names = sorted(circuit.parameters)
    return [
        {name: float(rng.uniform(-math.pi, math.pi)) for name in names} for _ in range(batch_size)
    ]


def _make_mixed_observables(n: int) -> list:
    obs = [
        PauliString("I" * n),
        PauliString("Z" + "I" * (n - 1)),
        PauliString("I" * (n - 1) + "Z"),
        PauliString("ZZ" + "I" * (n - 2)),
        PauliString("X" + "I" * (n - 1)),
        PauliString("I" + "Y" + "I" * (n - 2)),
        PauliString("XX" + "I" * (n - 2)),
        PauliString("YY" + "I" * (n - 2)),
        PauliString("XY" + "I" * (n - 2)),
        PauliString("YX" + "I" * (n - 2)),
        PauliString("X" + "I" * (n - 2) + "Y"),
        PauliString("Y" + "I" * (n - 2) + "X"),
    ]
    if n >= 3:
        obs.append(PauliString("XYZ" + "I" * (n - 3)))
        obs.append(PauliString("ZYX" + "I" * (n - 3)))
    if n >= 4:
        obs.append(PauliString("XZYX" + "I" * (n - 4)))
        obs.append(SparsePauliString(n, ((0, "X"), (2, "Y"), (3, "Z")), 0.75))
    h_terms = [
        PauliString("Z" + "I" * (n - 1), 0.5),
        PauliString("XX" + "I" * (n - 2), -0.35),
        PauliString("YY" + "I" * (n - 2), 0.25),
        PauliString("XY" + "I" * (n - 2), 0.15),
    ]
    if n >= 3:
        h_terms.append(PauliString("XYZ" + "I" * (n - 3), -0.4))
    obs.append(Hamiltonian(h_terms))
    obs.append(
        SparseHamiltonian(
            (
                SparsePauliString(n, ((0, "Z"),), 0.6),
                SparsePauliString(n, ((0, "X"), (1, "X")), -0.2),
            )
        )
    )
    return obs


class TestHPCBatchCorrectness:
    @pytest.mark.parametrize("max_fused_qubits", [2, 3, 4])
    @pytest.mark.parametrize("reuse_buffers", [True, False])
    @pytest.mark.parametrize("chunk_size", [None, 5])
    def test_statevector_parity_with_dense_reference(
        self, max_fused_qubits: int, reuse_buffers: bool, chunk_size: int | None
    ) -> None:
        c = _make_vqe_circuit(5, layers=2, prefix_layers=2)
        c = c.with_global_phase(Parameter("gp") * 0.5 + 0.3)
        bindings = _make_bindings_list(c, 12, seed=101)

        sim = HPCBatchSimulator(
            HPCBatchConfig(
                max_fused_qubits=max_fused_qubits,
                reuse_buffers=reuse_buffers,
                chunk_size=chunk_size,
            )
        )
        got = sim.run_batch(c, bindings)
        ref = np.stack([np.asarray(statevector(c, b)) for b in bindings], axis=0)
        assert got.shape == (12, 32)
        assert np.max(np.abs(got - ref)) < 1e-10

    def test_dict_column_bindings_parity(self) -> None:
        c = _make_vqe_circuit(6, layers=2, prefix_layers=1)
        b_list = _make_bindings_list(c, 16, seed=7)
        b_dict = {k: np.array([row[k] for row in b_list], dtype=np.float64) for k in c.parameters}

        sim = HPCBatchSimulator()
        sv_list = sim.run_batch(c, b_list)
        sv_dict = sim.run_batch(c, b_dict)
        assert np.max(np.abs(sv_list - sv_dict)) < 1e-12

    def test_multi_observable_expectations_parity(self) -> None:
        n = 6
        c = _make_vqe_circuit(n, layers=2, prefix_layers=2)
        bindings = _make_bindings_list(c, 16, seed=19)
        observables = _make_mixed_observables(n)

        sim = HPCBatchSimulator()
        got = sim.run_batch(c, bindings, observables=observables)
        assert got.shape == (16, len(observables))

        ref = np.stack(
            [np.asarray(expectations(c, observables, b), dtype=np.float64) for b in bindings],
            axis=0,
        )

        max_err = float(np.max(np.abs(got - ref)))
        assert max_err < 1e-10

        single_got = sim.run_batch(c, bindings, observables="XYZIII")
        assert single_got.shape == (16,)
        idx_xyz = next(
            j
            for j, ob in enumerate(observables)
            if isinstance(ob, PauliString) and ob.paulis == "XYZIII"
        )
        assert np.max(np.abs(single_got - ref[:, idx_xyz])) < 1e-10

    def test_diagonal_fusion_parity(self) -> None:
        n = 5
        c = Circuit(n)
        for q in range(n):
            c = c.h(q)
        for q in range(n):
            c = c.rz(Parameter(f"a_{q}"), q)
        for q in range(n - 1):
            c = c.rzz(Parameter(f"b_{q}"), q, q + 1)
            c = c.cz(q, q + 1)
        for q in range(n):
            c = c.ry(Parameter(f"c_{q}"), q)

        bindings = _make_bindings_list(c, 10, seed=55)
        sim_diag = HPCBatchSimulator(HPCBatchConfig(enable_diagonal_fusion=True))
        sim_nodiag = HPCBatchSimulator(HPCBatchConfig(enable_diagonal_fusion=False))
        sv1 = sim_diag.run_batch(c, bindings)
        sv2 = sim_nodiag.run_batch(c, bindings)
        ref = np.stack([np.asarray(statevector(c, b)) for b in bindings], axis=0)
        assert np.max(np.abs(sv1 - ref)) < 1e-10
        assert np.max(np.abs(sv2 - ref)) < 1e-10
        assert np.max(np.abs(sv1 - sv2)) < 1e-10

    def test_probabilities_batch_parity_and_chunking(self) -> None:
        c = _make_vqe_circuit(6, layers=2, prefix_layers=1)
        bindings = _make_bindings_list(c, 11, seed=23)

        sim_full = HPCBatchSimulator()
        sim_chunked = HPCBatchSimulator(HPCBatchConfig(chunk_size=4))
        sv = sim_full.run_batch(c, bindings)
        ref_probs = sv.real * sv.real + sv.imag * sv.imag

        p_full = sim_full.probabilities_batch(c, bindings)
        p_chunked = sim_chunked.probabilities_batch(c, bindings)

        assert p_full.shape == (11, 64)
        assert np.max(np.abs(p_full - ref_probs)) < 1e-12
        assert np.max(np.abs(p_chunked - ref_probs)) < 1e-12
        assert np.allclose(p_full.sum(axis=-1), 1.0, atol=1e-12)

    def test_sample_batch_determinism_and_distribution(self) -> None:
        c = Circuit(3).h(0).cx(0, 1).ry(Parameter("theta"), 2)
        bindings = [{"theta": 0.0}, {"theta": math.pi / 2}, {"theta": math.pi}]

        sim = HPCBatchSimulator()
        s1 = sim.sample_batch(c, bindings, shots=4000, seed=12345)
        s2 = sim.sample_batch(c, bindings, shots=4000, seed=12345)
        assert s1.shape == (3, 4000)
        assert s1.dtype == np.int64
        assert np.array_equal(s1, s2)

        counts = sim.sample_batch(c, bindings, shots=4000, seed=12345, return_counts=True)
        assert len(counts) == 3
        probs = sim.probabilities_batch(c, bindings)
        for b, cnt_map in enumerate(counts):
            assert sum(cnt_map.values()) == 4000
            emp = np.zeros(8, dtype=np.float64)
            for bits, cnt in cnt_map.items():
                assert len(bits) == 3
                emp[int(bits, 2)] = cnt / 4000.0
            assert np.max(np.abs(emp - probs[b])) < 0.03

        with pytest.raises(ValidationError):
            sim.sample_batch(c, bindings, shots=0)

    def test_vjp_batch_parity_with_adjoint_vjp(self) -> None:
        n = 5
        c = _make_vqe_circuit(n, layers=2, prefix_layers=2)
        c = c.rzz(Parameter("zz0"), 0, 2).cz(1, 3)
        bindings = _make_bindings_list(c, 8, seed=88)
        obs = [
            PauliString("Z" + "I" * (n - 1)),
            PauliString("XX" + "I" * (n - 2)),
            Hamiltonian([PauliString("I" + "Z" + "I" * (n - 2), 0.7)]),
        ]
        rng = np.random.default_rng(99)
        cotangents = rng.normal(size=(8, 3))
        cotangents[2, :] = 0.0

        sim = HPCBatchSimulator(HPCBatchConfig(chunk_size=3))
        got = sim.vjp_batch(c, bindings, obs, cotangents)

        names = sorted(c.parameters)
        ref = np.asarray(
            adjoint_vjp(c, obs, bindings, cotangents, parameters=names), dtype=np.float64
        )

        assert np.max(np.abs(got - ref)) < 1e-10


class TestHPCBatchCachingAndValidation:
    @pytest.mark.parametrize("scalar", [1, np.float32(0.25), np.array(0.5, dtype=np.float32)])
    def test_scalar_binding_broadcast_is_dtype_independent(self, scalar):
        c = Circuit(2).ry(Parameter("a"), 0).rx(Parameter("b"), 1)
        sim = HPCBatchSimulator()
        values = np.array([0.2, 0.4, 0.7])
        actual = sim.run_batch(c, {"a": scalar, "b": values})
        expected = statevector(c, {"a": float(scalar), "b": values}, backend="numpy")
        np.testing.assert_allclose(actual, expected, atol=1e-13)

    def test_prefix_cache_distinguishes_register_widths(self):
        first = Circuit(1).h(0)
        wide = Circuit(3, first.operations)
        assert first.operations is wide.operations
        sim = HPCBatchSimulator()
        for circuit in (first, wide, first, wide):
            expected = statevector(circuit, backend="numpy")
            result = sim.run_batch(circuit, None)
            assert result.shape == (1, 1 << circuit.num_qubits)
            np.testing.assert_allclose(result[0], expected, atol=1e-13)

    @pytest.mark.parametrize("width", [1, 5, 6, 1000])
    @pytest.mark.parametrize("use_cpu", [False, True])
    def test_general_fusion_widths_and_parameterized_blocks(self, width, use_cpu):
        theta = Parameter("theta")
        c = Circuit(6).h(0)
        for i in range(5):
            c = c.cx(i, i + 1)
        c = c.ry(theta, 5).rzz(0.2, 5, 0).rx(theta / 3, 1)
        values = {"theta": np.array([0.17, 0.41, 0.73])}
        sim = HPCBatchSimulator(HPCBatchConfig(max_fused_qubits=width, use_cpu_kernels=use_cpu))
        expected = statevector(c, values, backend="numpy", fusion=False)
        np.testing.assert_allclose(sim.run_batch(c, values), expected, atol=1e-13)
        obs = PauliString("ZIIIIZ")
        ref = adjoint_vjp(c, (obs,), values, np.ones((3, 1)))
        np.testing.assert_allclose(
            sim.vjp_batch(c, values, (obs,), np.ones((3, 1))), ref, atol=1e-12
        )

    def test_adaptive_batch_chunks_and_output_memory_admission(self, monkeypatch):
        c = Circuit(5).ry(Parameter("a"), 0).cx(0, 4)
        sim = HPCBatchSimulator(HPCBatchConfig(max_memory_mb=0.015, max_fused_qubits=10))
        rows = np.linspace(0.1, 0.5, 12)
        obs = PauliString("IIIIZ")
        chunks = []
        run = sim._run_chunk

        def record(circuit, blocks, columns, size):
            chunks.append(size)
            return run(circuit, blocks, columns, size)

        monkeypatch.setattr(sim, "_run_chunk", record)
        actual = sim.run_batch(c, {"a": rows}, observables=obs)
        np.testing.assert_allclose(actual, np.cos(rows), atol=1e-13)
        assert sum(chunks) == len(rows) and max(chunks) < len(rows)
        with pytest.raises(ResourceError, match="memory budget"):
            sim.run_batch(c, {"a": np.zeros(64)})
        with pytest.raises(ResourceError, match="memory budget"):
            sim.probabilities_batch(c, {"a": np.zeros(64)})
        with pytest.raises(ResourceError, match="samples"):
            sim.sample_batch(c, {"a": 0.1}, shots=5000)

    def test_shared_prefix_and_observable_plan_caches(self) -> None:
        c = _make_vqe_circuit(6, layers=2, prefix_layers=2)
        bindings = _make_bindings_list(c, 8, seed=11)
        obs = _make_mixed_observables(6)

        sim = HPCBatchSimulator()
        assert len(sim._prefix_cache) == 0
        assert len(sim._obs_plan_cache) == 0

        out1 = sim.run_batch(c, bindings, observables=obs)
        assert len(sim._prefix_cache) == 1
        assert len(sim._obs_plan_cache) == 1

        out2 = sim.run_batch(c, bindings, observables=obs)
        assert np.array_equal(out1, out2)
        assert len(sim._prefix_cache) == 1
        assert len(sim._obs_plan_cache) == 1

    def test_fully_fixed_circuit_batch(self) -> None:
        c = Circuit(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3)
        sim = HPCBatchSimulator()
        sv = sim.run_batch(c, [{} for _ in range(16)])
        ref = np.asarray(statevector(c))
        assert sv.shape == (16, 16)
        for row in sv:
            assert np.max(np.abs(row - ref)) < 1e-12

    def test_empty_batch_and_validation_errors(self) -> None:
        c = Circuit(3).ry(Parameter("a"), 0).rz(Parameter("b"), 1)
        sim = HPCBatchSimulator()

        assert sim.run_batch(c, []).shape == (0, 8)
        assert sim.run_batch(c, [], observables="ZII").shape == (0,)
        assert sim.run_batch(c, [], observables=["ZII", "IZI"]).shape == (0, 2)
        assert sim.probabilities_batch(c, []).shape == (0, 8)
        assert sim.sample_batch(c, [], shots=16).shape == (0, 16)
        assert sim.sample_batch(c, [], shots=16, return_counts=True) == []
        assert sim.vjp_batch(c, [], ["ZII"], np.empty((0, 1))).shape == (0, 2)

        for bad in (
            [{"a": True, "b": 0.1}],
            [{"a": 1 + 2j, "b": 0.1}],
            [{"a": np.complex128(1 + 2j), "b": 0.1}],
            [{"a": float("nan"), "b": 0.1}],
            [{"a": float("inf"), "b": 0.1}],
            [{"a": 0.1}],
            [{"a": 0.1, "b": 0.2, "c": 0.3}],
        ):
            with pytest.raises(ValidationError):
                sim.run_batch(c, bad)

    def test_benchmark_and_profile_reports(self) -> None:
        c = _make_vqe_circuit(6, layers=2, prefix_layers=1)
        sim = HPCBatchSimulator()
        prof = sim.fuse_and_profile(c, batch_size=8)
        assert isinstance(prof, HPCProfileReport)
        assert prof.fused_blocks > 0
        assert prof.working_set_bytes > 0

        rep = sim.benchmark(c, batch_size=8)
        assert isinstance(rep, HPCBenchmarkReport)
        assert rep.elapsed_ms > 0.0
        assert rep.throughput_circuits_per_sec > 0.0
        assert rep.batch_size == 8
        assert rep.num_qubits == 6


def test_strict_lazy_imports_subprocess() -> None:
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_src
    code = (
        "import sys, openqml, openqml.sim, openqml.sim.hpc_batch; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_batched_sweep_faster_than_per_point_loop() -> None:
    c = _make_vqe_circuit(8, layers=2, prefix_layers=2)
    bindings = _make_bindings_list(c, 32, seed=2026)
    obs = _make_mixed_observables(8)

    sim = HPCBatchSimulator()
    batched_out = sim.run_batch(c, bindings, observables=obs)

    t0 = time.perf_counter()
    for _ in range(3):
        sim.run_batch(c, bindings, observables=obs)
    t_batch = (time.perf_counter() - t0) / 3.0

    t0 = time.perf_counter()
    ref_out = np.stack(
        [np.asarray(expectations(c, obs, b), dtype=np.float64) for b in bindings],
        axis=0,
    )
    t_loop = time.perf_counter() - t0

    assert np.max(np.abs(batched_out - ref_out)) < 1e-10
    assert t_batch < t_loop
