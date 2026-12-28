"""Regression coverage for shared dynamic circuits, numeric ZX lowering and ZNE plans."""

import math

import numpy as np
import pytest

import openqml as q
from openqml.errors import ResourceError, ValidationError
from openqml.interop.jit_compiler import JITCompileConfig, QuantumJITCompiler
from openqml.ir.compiler import decompose
from openqml.ir.zx_opt import ZXGraph
from openqml.sim import error_mitigation as em
from openqml.sim.batch import execute_batch, expectations_batch
from openqml.sim.dense import execute, statevector


def _runtime_template():
    return (
        q.Circuit(2)
        .ry(q.Parameter("theta"), 0)
        .measure(0, 0)
        .while_loop(q.ClassicalCondition((0,), 1), q.Circuit(2).x(1).classical_set(0, 0))
        .measure(0, 0)
        .measure(1, 1)
    )


def test_dynamic_numpy_batch_uses_shared_evolution(monkeypatch):
    from openqml.sim import _runtime_control

    circuit = _runtime_template()
    original = _runtime_control.run_control
    shapes = []

    def run(*args, **kwargs):
        shapes.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(_runtime_control, "run_control", run)
    angles = np.array([0.0, 0.3, 1.2, math.pi])
    rows = [{"theta": angle} for angle in angles]
    values = expectations_batch(circuit, ["ZI", "IZ", "ZZ"], rows, backend="numpy")
    np.testing.assert_allclose(
        values,
        np.stack([np.cos(angles), np.cos(angles), np.ones_like(angles)], axis=-1),
        atol=1e-12,
    )
    assert (4,) in shapes


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_dynamic_tensor_batch_preserves_rows_and_seed(backend):
    xp = pytest.importorskip(backend)
    if backend == "jax":
        import jax.numpy as jnp

        like = jnp.asarray(0.0)
    else:
        like = xp.tensor(0.0, dtype=xp.float64)
    circuit = _runtime_template()
    rows = [{"theta": v} for v in (0.0, 0.6, math.pi)]
    options = dict(backend=backend, shots=300, classical_bits=(1, 0), like=like)
    batch = execute_batch(circuit, rows, seed=11, **options)
    for i, (result, row) in enumerate(zip(batch, rows, strict=True)):
        scalar = execute(circuit, row, seed=11 + i, **options)
        np.testing.assert_allclose(result.density_matrix, scalar.density_matrix, atol=1e-6)
        assert result.counts == scalar.counts
        assert result.classical_bits == (1, 0)
    assert batch[0].counts == {"00": 300}
    assert batch[-1].counts == {"11": 300}
    assert execute_batch(circuit, [], **options) == []


def test_dynamic_batch_memory_split_preserves_seed(monkeypatch):
    torch = pytest.importorskip("torch")
    from openqml.sim import density

    original = density._simulate

    def limited(*args, **kwargs):
        if kwargs.get("batch_shape", (1,))[0] > 1:
            raise ResourceError("test budget")
        return original(*args, **kwargs)

    circuit = _runtime_template()
    rows = [{"theta": 0.2}, {"theta": 1.4}]
    options = dict(backend="torch", shots=100, seed=7, like=torch.tensor(0.0))
    first = execute_batch(circuit, rows, **options)
    monkeypatch.setattr(density, "_simulate", limited)
    split = execute_batch(circuit, rows, **options)
    assert [r.counts for r in split] == [r.counts for r in first]


@pytest.mark.parametrize("width", [1, 5, 6])
def test_jit_variable_width_fusion(width):
    theta = q.Parameter("theta")
    c = q.Circuit(6).h(0)
    for i in range(5):
        c = c.cx(i, i + 1).ry(theta + i / 5, i + 1)
    plan = QuantumJITCompiler(JITCompileConfig(max_fused_qubits=width)).compile(c)
    np.testing.assert_allclose(
        plan.run({"theta": 0.4}), statevector(c, {"theta": 0.4}, backend="numpy"), atol=1e-12
    )
    assert max(len(b.qubits) for b in plan.blocks) <= max(width, 2)


def test_zx_graph_lowers_builtin_and_one_qubit_matrix():
    c = (
        q.Circuit(3)
        .ry(0.3, 0)
        .swap(1, 2)
        .crx(0.42, 0, 2)
        .unitary(np.array([[0, -1j], [1j, 0]]), 1)
        .barrier(0, 1)
        .ccx(0, 1, 2)
    )
    basis = {"h", "rz", "p", "x", "rx", "cz", "cx", "z", "s", "sdg", "t", "tdg"}
    lowered = decompose(c, basis=basis)
    g, ref = ZXGraph.from_circuit(c), ZXGraph.from_circuit(lowered)
    assert g.num_vertices == ref.num_vertices
    for bit in range(8):
        prep = q.Circuit(3)
        for wire in range(3):
            if bit >> (2 - wire) & 1:
                prep = prep.x(wire)
        a = statevector(prep.compose(c), backend="numpy")
        b = statevector(prep.compose(g.extract_circuit()), backend="numpy")
        assert abs(np.vdot(a, b)) == pytest.approx(1.0, abs=1e-10)
    with pytest.raises(ValidationError, match="numeric"):
        ZXGraph.from_circuit(q.Circuit(1).ry(q.Parameter("theta"), 0))
    with pytest.raises(ValidationError, match="unitary"):
        ZXGraph.from_circuit(_runtime_template())


class _Executor:
    def __init__(self):
        self.calls = []

    def run_expectation(self, circuits, observable, *, shots):
        self.calls.append(len(circuits))
        vals = np.array([q.expectation(c, observable, backend="numpy") for c in circuits])
        return vals, np.full(len(vals), 0.01)


@pytest.mark.parametrize("extrapolator", ["linear", "richardson", "exponential"])
def test_zne_symbolic_batch_matches_scalar_and_reuses_fold(extrapolator, monkeypatch):
    p = q.Parameter("theta")
    circuit = q.Circuit(2).ry(p, 0).cx(0, 1).rz(p / 2, 1)
    rows = [{"theta": v} for v in (0.1, 0.7, 2.4)]
    observable = q.PauliString("ZI")
    executor = _Executor()
    calls = []
    original = em._fold_from_parsed

    def build(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(em, "_fold_from_parsed", build)
    opts = dict(
        scale_factors=(2.0, 3.0, 5.0),
        extrapolator=extrapolator,
        folding="local_random",
        seed=12,
        shots=100,
    )
    result = em.mitigate_zne_batch(circuit, observable, executor, rows, batch_size=2, **opts)
    assert len(calls) == 3
    assert executor.calls == [8, 4]
    for row, batched in zip(rows, result, strict=True):
        scalar = em.mitigate_zne(circuit.bind(row), observable, _Executor(), **opts)
        assert batched.value == pytest.approx(scalar.value, abs=1e-11)
        assert batched.std_error == pytest.approx(scalar.std_error, abs=1e-11)
        assert batched.unmitigated_value == pytest.approx(scalar.unmitigated_value, abs=1e-11)
    with pytest.raises(ValidationError):
        em.mitigate_zne_batch(circuit, observable, executor, [{}])
    assert em.mitigate_zne_batch(circuit, observable, executor, []) == ()


def test_aer_reuses_state_and_sample_templates_with_correct_phase_and_writes():
    pytest.importorskip("qiskit_aer")
    phase = q.Parameter("phase")
    theta = q.Parameter("theta")
    c = q.Circuit(2, global_phase=phase).ry(theta, 1).cx(1, 0).crz(theta / 2, 0, 1)
    rows = [{"phase": 0.2, "theta": 0.0}, {"phase": -0.7, "theta": math.pi}]
    engine = q.AerBackend()
    for _ in range(2):
        results = execute_batch(c, rows, backend=engine)
        for result, row in zip(results, rows, strict=True):
            np.testing.assert_allclose(
                result.statevector, statevector(c, row, backend="numpy"), atol=1e-12
            )
    assert engine.cache_info()["misses"] == 1
    assert engine.cache_info()["hits"] == 1
    measured = c.measure(0, 1).measure(1, 0)
    for _ in range(2):
        results = execute_batch(measured, rows, backend=engine, shots=100, seed=3)
        assert [r.counts for r in results] == [{"00": 100}, {"11": 100}]
    assert engine.cache_info()["misses"] == 2
    assert engine.cache_info()["hits"] == 2
    # Independent classical write destinations must not collide in the cache.
    a = execute_batch(q.Circuit(2).x(0).measure(0, 0), backend=engine, shots=10)
    b = execute_batch(q.Circuit(2).x(0).measure(0, 1), backend=engine, shots=10)
    assert a[0].counts == {"1": 10}
    assert b[0].counts == {"01": 10}


def test_aer_parameterless_sampling_does_not_duplicate_counts():
    pytest.importorskip("qiskit_aer")
    engine = q.AerBackend()
    c = q.Circuit(3).h(0).h(1).h(2)
    result = execute_batch(c, [{}, {}, {}], backend=engine, shots=512, seed=4)
    assert all(sum(row.counts.values()) == 512 for row in result)
    assert len({tuple(sorted(row.counts.items())) for row in result}) > 1


def test_torch_effectful_batch_no_runtime_loop():
    torch = pytest.importorskip("torch")
    theta = q.Parameter("theta")
    circuit = q.Circuit(1).ry(theta, 0).amplitude_damping(0.2, 0)
    rows = [{"theta": 0.1}, {"theta": 1.4}]
    out = execute_batch(circuit, rows, backend="torch", like=torch.tensor(0.0, dtype=torch.float64))
    from openqml.sim.density import density_matrix

    for row, result in zip(rows, out, strict=True):
        np.testing.assert_allclose(
            result.density_matrix, density_matrix(circuit, row, backend="numpy"), atol=1e-12
        )


def test_zx_graph_lowers_custom_two_qubit_unitary_on_reversed_wires():
    rng = np.random.default_rng(35)
    matrix, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    c = q.Circuit(3).unitary(matrix, 2, 0)
    extracted = ZXGraph.from_circuit(c).extract_circuit()
    for bit in range(8):
        prep = q.Circuit(3)
        for wire in range(3):
            if bit >> (2 - wire) & 1:
                prep = prep.x(wire)
        a = statevector(prep.compose(c), backend="numpy")
        b = statevector(prep.compose(extracted), backend="numpy")
        assert abs(np.vdot(a, b)) == pytest.approx(1.0, abs=1e-10)
    with pytest.raises(ResourceError, match="max_operations"):
        ZXGraph.from_circuit(c, max_operations=1)
