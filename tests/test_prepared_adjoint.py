"""Prepared batches keep numerical semantics, memory limits and model ownership."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import openqml as oq
from openqml import (
    AdjointPlan,
    Circuit,
    Expression,
    Hamiltonian,
    LayerCheckpoint,
    LayerSpec,
    Parameter,
    PauliString,
    ValidationError,
    adjoint_jvp,
    adjoint_vjp,
    expectations,
    parameter_shift_jacobian,
)
from tests._comparison import arrays_close, arrays_equal, tensors_close


def workload():
    x, w, phase = (Parameter(name) for name in ("feature", "weight", "phase"))
    circuit = (
        Circuit(2)
        .h(0)
        .ry(0.3, 1)
        .u(x * w, w.sin(), x + w, 1)
        .crx(x.sin() + w**2, 1, 0)
        .cp(w, 0, 1)
        .ryy(x, 1, 0)
        .with_global_phase(phase + x * w)
    )
    obs = (PauliString("XY", 0.4), Hamiltonian((PauliString("YZ", -0.2), PauliString("II", 0.7))))
    rows = [
        {"feature": float(x), "weight": float(w), "phase": 0.3}
        for x, w in zip(np.linspace(-0.4, 0.3, 7), np.linspace(0.1, 0.6, 7), strict=True)
    ]
    cotangents = np.array(
        [[0.3, -0.2], [0.0, 0.0], [0.2, 0.1], [-0.3, 0.2], [0.1, -0.4], [0.4, 0.2], [-0.2, 0.5]]
    )
    tangents = np.arange(21, dtype=float).reshape(7, 3) / 17
    return circuit, obs, rows, cotangents, tangents


@pytest.mark.parametrize("chunk", [1, 2, 4, 128, None])
@pytest.mark.parametrize("columns", [False, True])
def test_prepared_batch_forms_and_partial_chunks_match_shift_derivatives(chunk, columns):
    circuit, obs, rows, cotangents, tangents = workload()
    names = ("weight", "phase", "feature")
    plan = AdjointPlan(circuit, list(obs), names)
    jac = parameter_shift_jacobian(circuit, obs, rows, parameters=names)
    bindings = (
        {name: np.array([row[name] for row in rows]) for name in circuit.parameters}
        if columns
        else rows
    )
    if not arrays_close(
        plan.vjp(bindings, cotangents, batch_chunk_size=chunk),
        np.einsum("bmp,bm->bp", jac, cotangents),
        atol=3e-12,
    ):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        plan.jvp(bindings, tangents, batch_chunk_size=chunk),
        np.einsum("bmp,bp->bm", jac, tangents),
        atol=3e-12,
    ):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        plan.expectations(bindings, batch_chunk_size=chunk),
        np.stack([expectations(circuit, obs, row) for row in rows]),
        atol=3e-12,
    ):
        pytest.fail("Numerical results differ.")
    if not (plan.observables == obs and plan.parameters == names):
        pytest.fail("Unexpected result.")


def test_reuse_and_column_selection_never_repeat_symbolic_differentiation(monkeypatch):
    circuit, obs, rows, cotangents, _ = workload()
    plan = AdjointPlan(circuit, obs)
    expected = parameter_shift_jacobian(circuit, obs, rows, parameters=("weight", "feature"))
    monkeypatch.setattr(
        Expression, "derivative", lambda *args: pytest.fail("Repeated symbolic differentiation")
    )
    for scale in (1.0, -0.3):
        if not arrays_close(
            plan.vjp(rows, cotangents * scale, parameters=("weight", "feature")),
            np.einsum("bmp,bm->bp", expected, cotangents * scale),
            atol=3e-12,
        ):
            pytest.fail("Numerical results differ.")
        directions = np.full((7, 2), scale)
        if not arrays_close(
            plan.jvp(rows, directions, parameters=("weight", "feature")),
            np.einsum("bmp,bp->bm", expected, directions),
            atol=3e-12,
        ):
            pytest.fail("Numerical results differ.")
    with pytest.raises(ValidationError):
        plan.vjp(rows, cotangents, parameters=("missing",))
    with pytest.raises(FrozenInstanceError):
        plan.parameters = ("feature",)


@pytest.mark.parametrize("kind", ["vjp", "jvp", "expectations"])
def test_working_budget_shrinks_chunks_without_changing_results(monkeypatch, kind):
    import openqml.adjoint as engine

    circuit = Circuit(2).ry(Parameter("w"), 0).cx(0, 1)
    obs = (PauliString("ZZ"), PauliString("XX"))
    rows = [{"w": float(x)} for x in np.linspace(0.1, 0.7, 9)]
    product = np.ones((9, 2 if kind == "vjp" else 1))
    normal = AdjointPlan(circuit, obs)
    small = AdjointPlan(circuit, obs, max_memory_mb=0.006)
    reference = (
        getattr(normal, kind)(rows, product)
        if kind != "expectations"
        else normal.expectations(rows)
    )
    apply, sizes = engine._apply_matrix, []

    def tracked(state, *args):
        sizes.append(state.shape[0])
        return apply(state, *args)

    monkeypatch.setattr(engine, "_apply_matrix", tracked)
    result = (
        getattr(small, kind)(rows, product, batch_chunk_size=50)
        if kind != "expectations"
        else small.expectations(rows, batch_chunk_size=50)
    )
    if not (sizes and max(sizes) <= 2 and 1 in sizes):
        pytest.fail("Unexpected result.")
    if not arrays_close(result, reference, atol=2e-12):
        pytest.fail("Numerical results differ.")


def test_training_reuses_each_bounded_forward_state_and_skips_zero_gradients(monkeypatch):
    import openqml.autodiff.adjoint as engine
    from openqml.qml.unified_hybrid import UnifiedHybridLayer

    layer = UnifiedHybridLayer.from_dims(3, depth=1, seed=4, max_memory_mb=0.007)
    x = np.linspace(-0.6, 0.7, 15).reshape(5, 3)
    w = layer.init_weights
    y = layer.forward(x, w)
    cot = y.copy()
    cot[1:4] = 0
    expected = layer.vjp(x, w, cot)
    forward, sizes = engine._forward, []

    def track(circuit, bindings, count, **kwargs):
        sizes.append(count)
        return forward(circuit, bindings, count, **kwargs)

    def gradient(rows, values):
        np.testing.assert_allclose(values, y[rows], atol=1e-13)
        return cot[rows]

    monkeypatch.setattr(engine, "_forward", track)
    actual = layer._training_vjp(x, w, gradient)
    assert sizes == [2, 2, 1]
    for got, wanted in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, wanted, rtol=1e-12, atol=1e-13)


def test_jvp_gate_work_is_independent_of_the_number_of_readouts(monkeypatch):
    import openqml.adjoint as engine

    circuit = (
        Circuit(2)
        .ry(Parameter("a"), 0)
        .crx(Parameter("b"), 0, 1)
        .rz(Parameter("a") * Parameter("b"), 1)
    )
    rows = [{"a": 0.3, "b": 0.2}] * 5
    directions = np.full((5, 2), 0.4)
    apply, calls = engine._apply_matrix, []

    def tracked(*args):
        calls.append(1)
        return apply(*args)

    monkeypatch.setattr(engine, "_apply_matrix", tracked)
    obs = [PauliString(a + b) for a in "IXYZ" for b in "IXYZ"]
    one = AdjointPlan(circuit, obs[:1]).jvp(rows, directions)
    first = len(calls)
    calls.clear()
    many = AdjointPlan(circuit, obs).jvp(rows, directions)
    if not (len(calls) == first and first <= 3 * len(circuit.operations)):
        pytest.fail("Unexpected result.")
    if not arrays_close(many[:, :1], one, atol=1e-12):
        pytest.fail("Numerical results differ.")


def test_canceled_directions_skip_quantum_states_and_inactive_singular_columns_are_safe(
    monkeypatch,
):
    import openqml.adjoint as engine

    a, b = Parameter("a"), Parameter("b")
    plan = AdjointPlan(Circuit(1).ry(a - b, 0).rx((a - b).sin(), 0), [PauliString("Z")])
    with monkeypatch.context() as local:
        local.setattr(
            engine, "_tangent_forward", lambda *args: pytest.fail("Evolved a canceled direction")
        )
        if not arrays_equal(plan.jvp([{"a": 0.2, "b": 0.3}], [[1, 1]]), [[0]]):
            pytest.fail("Numerical results differ.")
    plan = AdjointPlan(Circuit(1).ry(a.sqrt() + b, 0), [PauliString("Z")])
    with np.errstate(divide="raise", invalid="raise"):
        actual = plan.jvp([{"a": 0.0, "b": 0.2}, {"a": 1.0, "b": 0.3}], [[0, 1], [1, 0.4]])
    if not arrays_close(actual, [[-np.sin(0.2)], [-0.9 * np.sin(1.3)]], atol=1e-12):
        pytest.fail("Numerical results differ.")


def test_scalar_columns_empty_batches_and_parameter_free_circuits():
    plan = AdjointPlan(Circuit(1).ry(Parameter("w"), 0), [PauliString("Z")])
    result = plan.expectations({"w": 0.3}, batch_size=7, batch_chunk_size=3)
    if not arrays_close(result, np.full((7, 1), np.cos(0.3))):
        pytest.fail("Numerical results differ.")
    if plan.expectations({"w": []}).shape != (0, 1):
        pytest.fail("Unexpected result.")
    if plan.vjp({"w": []}, np.empty((0, 1))).shape != (0, 1):
        pytest.fail("Unexpected result.")
    if plan.jvp({"w": []}, np.empty((0, 1))).shape != (0, 1):
        pytest.fail("Unexpected result.")
    constant = AdjointPlan(Circuit(1).h(0).with_global_phase(0.2), [PauliString("X")])
    if not arrays_close(constant.expectations({}, batch_size=5), np.ones((5, 1))):
        pytest.fail("Numerical results differ.")
    if constant.vjp({}, np.ones((5, 1)), batch_size=5).shape != (5, 0):
        pytest.fail("Unexpected result.")
    if not arrays_equal(constant.jvp({}, np.empty((5, 0)), batch_size=5), np.zeros((5, 1))):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize(
    "columns",
    [{"w": True}, {"w": [1j]}, {"w": [np.inf]}, {"w": [[0.3]]}, {"w": "0.3"}, {"unknown": 0.3}],
)
def test_invalid_binding_columns_fail_before_state_allocation(monkeypatch, columns):
    import openqml.adjoint as engine

    monkeypatch.setattr(engine, "_forward", lambda *args: pytest.fail("Allocated invalid inputs"))
    with pytest.raises(ValidationError):
        AdjointPlan(Circuit(1).ry(Parameter("w"), 0), [PauliString("Z")]).expectations(columns)


def test_mismatched_and_late_invalid_columns_precede_all_state_work(monkeypatch):
    import openqml.adjoint as engine

    a, b = Parameter("a"), Parameter("b")
    plan = AdjointPlan(Circuit(1).ry(a.sqrt() + b, 0), [PauliString("Z")])
    monkeypatch.setattr(
        engine,
        "_forward",
        lambda *args: pytest.fail("Allocated before validating the complete batch"),
    )
    with pytest.raises(ValidationError):
        plan.expectations({"a": [0.1, 0.2], "b": [0.3, 0.4, 0.5]})
    with np.errstate(invalid="ignore"), pytest.raises(ValidationError):
        plan.expectations({"a": [0.1, 0.2, -0.1], "b": 0.3}, batch_chunk_size=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_chunk_size": True},
        {"batch_chunk_size": 0},
        {"batch_size": -1},
        {"batch_size": True},
        {"batch_size": 2},
    ],
)
def test_invalid_batch_options_do_not_silently_change_row_counts(kwargs):
    with pytest.raises(ValidationError):
        AdjointPlan(Circuit(1).ry(Parameter("w"), 0), [PauliString("Z")]).expectations(
            [{"w": 0.3}], **kwargs
        )


def test_plan_never_caches_inputs_between_calls_and_standalone_chunks_agree():
    plan = AdjointPlan(Circuit(1).ry(Parameter("w") ** 2, 0), [PauliString("Z")])
    values = np.array([0.2, 0.4])
    original = plan.expectations({"w": values})
    values[:] = [0.6, 0.8]
    updated = plan.expectations({"w": values})
    if not arrays_close(original[:, 0], np.cos(np.array([0.2, 0.4]) ** 2)):
        pytest.fail("Numerical results differ.")
    if not arrays_close(updated[:, 0], np.cos(values**2)):
        pytest.fail("Numerical results differ.")
    rows = [{"w": float(value)} for value in values]
    if not arrays_close(
        adjoint_vjp(plan.circuit, plan.observables, rows, [[1], [1]], batch_chunk_size=1),
        plan.vjp(rows, [[1], [1]]),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        adjoint_jvp(plan.circuit, plan.observables, rows, [[1], [1]], batch_chunk_size=1),
        plan.jvp(rows, [[1], [1]]),
        atol=1e-12,
    ):
        pytest.fail("Numerical results differ.")


def test_torch_reuses_plan_and_column_bindings_for_forward_backward_and_selection(monkeypatch):
    torch = pytest.importorskip("torch")
    import openqml.interfaces._spec as bridges
    from openqml.interfaces.torch import QuantumLayer

    x, w = Parameter("x"), Parameter("w")
    spec = LayerSpec(Circuit(1).ry(x.sin() + x * w + w**2, 0), ("x",), ("w",))
    layer = QuantumLayer.from_checkpoint(
        LayerCheckpoint(spec, [0.3], "float64"), backend="numpy", gradient_method="adjoint"
    )
    plan = layer.adjoint_plan
    monkeypatch.setattr(
        Expression, "derivative", lambda *args: pytest.fail("Recompiled gradient expressions")
    )
    monkeypatch.setattr(
        bridges, "numeric_rows", lambda *args: pytest.fail("Constructed scalar binding rows")
    )
    monkeypatch.setattr(
        Circuit, "bind", lambda *args, **kwargs: pytest.fail("Constructed bound IR copies")
    )
    for input_grad in (False, True):
        inputs = torch.tensor([[0.2], [-0.4]], dtype=torch.float64, requires_grad=input_grad)
        actual = layer(inputs)
        expected = torch.cos(torch.sin(inputs) + inputs * layer.weights + layer.weights**2)
        selected = (inputs, layer.weights) if input_grad else (layer.weights,)
        got = torch.autograd.grad(actual.sum(), selected)
        wanted = torch.autograd.grad(expected.sum(), selected)
        if not tensors_close(actual, expected, atol=1e-12, rtol=1e-12):
            pytest.fail("Numerical results differ.")
        for a, b in zip(got, wanted, strict=True):
            if not tensors_close(a, b, atol=1e-12, rtol=1e-12):
                pytest.fail("Numerical results differ.")
        if layer.adjoint_plan is not plan:
            pytest.fail("Unexpected result.")
    if layer.checkpoint().spec != spec:
        pytest.fail("Unexpected result.")


def test_jax_compiled_calls_use_new_bindings_with_one_prepared_plan(monkeypatch):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from openqml.interfaces.jax import QuantumLayer

    with oq.jax.enable_x64():
        x, w = Parameter("x"), Parameter("w")
        layer = QuantumLayer(
            Circuit(1).ry(x * w + w**2, 0),
            ("x",),
            ("w",),
            backend="numpy",
            gradient_method="adjoint",
        )
        plan = layer.adjoint_plan
        monkeypatch.setattr(
            Expression, "derivative", lambda *args: pytest.fail("Recompiled JAX bridge plan")
        )
        function = jax.jit(
            jax.value_and_grad(lambda weights, inputs: layer(weights, inputs).sum(), argnums=(0, 1))
        )
        for weight in (0.2, -0.4):
            weights, inputs = jnp.array([weight]), jnp.array([[0.3], [0.6]])
            value, (dw, dx) = function(weights, inputs)
            angle = inputs * weights + weights**2
            if not arrays_close(value, np.cos(angle).sum(), atol=1e-12):
                pytest.fail("Numerical results differ.")
            if not arrays_close(
                dw, (-np.sin(angle) * (inputs + 2 * weights)).sum(axis=0), atol=1e-12
            ):
                pytest.fail("Numerical results differ.")
            if not arrays_close(dx, -np.sin(angle) * weights, atol=1e-12):
                pytest.fail("Numerical results differ.")
            if layer.adjoint_plan is not plan:
                pytest.fail("Unexpected result.")


def test_sparse_adjoint_cones_preserve_shared_parameters_and_zero_factor_derivatives():
    width = 10**24 + 7
    a, b, g = Parameter("a"), Parameter("b"), Parameter("g")
    wires = (width - 1, 3, width // 2, 5)

    def build(n, q):
        return (
            Circuit(n)
            .ry(a, q[0])
            .cx(q[0], q[1])
            .ry(a * b, q[1])
            .rx(b, q[2])
            .ry(g, q[3])
            .with_global_phase(g)
        )

    circuit = build(width, wires)
    compact = build(4, range(4))
    labels = [("XXZI", 0.7), ("IIYI", -0.3), ("ZIII", 0.4)]
    terms = tuple(
        oq.SparsePauliString(width, dict(zip(wires, word, strict=True)), coeff)
        for word, coeff in labels
    )
    dense = tuple(PauliString(word, coeff) for word, coeff in labels)
    obs = (
        oq.SparseHamiltonian(terms),
        terms[0],
        oq.SparsePauliString(width, {17: "Z"}),
        oq.SparsePauliString(width, {17: "Y"}),
    )
    reference = (Hamiltonian(dense), dense[0], PauliString("IIII"), PauliString("IIII", 0))
    plan = AdjointPlan(circuit, obs, max_memory_mb=0.02)
    rows = [{"a": angle, "b": 0.3, "g": -0.2} for angle in (0.0, -0.5, 0.7)]
    names = ("g", "b", "a")
    expected = np.stack([expectations(compact, reference, row) for row in rows])
    jac = parameter_shift_jacobian(compact, reference, rows, parameters=names)
    cot = np.arange(12).reshape(3, 4) / 12
    tangent = np.arange(9).reshape(3, 3) / 9
    opts = dict(parameters=names, batch_chunk_size=2)
    assert plan.circuit is circuit and plan.observables == obs
    assert abs(jac[0, 1, 2]) > 0.5
    np.testing.assert_allclose(plan.expectations(rows), expected, atol=1e-12)
    np.testing.assert_allclose(plan.jacobian(rows, **opts), jac, atol=1e-12)
    np.testing.assert_allclose(
        plan.jvp(rows, tangent, **opts), np.einsum("bmp,bp->bm", jac, tangent), atol=1e-12
    )
    np.testing.assert_allclose(
        plan.vjp(rows, cot, **opts), np.einsum("bmp,bm->bp", jac, cot), atol=1e-12
    )
    assert plan.jacobian([], parameters=("a",)).shape == (0, 4, 1)
    actual = np.zeros((len(rows), len(names)))
    for batch, grad in plan._training_batches(
        rows, lambda batch, out: cot[batch], batch_size=len(rows)
    ):
        actual[batch] = grad
    np.testing.assert_allclose(actual, plan.vjp(rows, cot), atol=1e-12)


def test_sparse_adjoint_removes_later_gates_but_validates_source_and_local_budgets():
    a, b = Parameter("a"), Parameter("b")
    circuit = Circuit(96).ry(a, 0)
    for wire in range(95):
        circuit = circuit.cx(wire, wire + 1)
    circuit = circuit.rx(b.sqrt(), 95)
    early = PauliString("Z" + "I" * 95)
    plan = AdjointPlan(circuit, (early,), max_memory_mb=0.01)
    bindings = {"a": 0.3, "b": 0.4}
    np.testing.assert_allclose(plan.jacobian(bindings), [[[-np.sin(0.3), 0]]], atol=1e-12)
    with np.errstate(invalid="ignore"), pytest.raises(ValidationError):
        plan.expectations({"a": 0.3, "b": -0.4})
    with pytest.raises(oq.ResourceError):
        AdjointPlan(circuit, (early,), max_qubits=3)
    with pytest.raises(oq.ResourceError):
        AdjointPlan(circuit, (oq.SparsePauliString(96, {95: "Z"}),), max_memory_mb=0.01)


def test_sparse_adjoint_fails_before_tracing_repeated_oversized_cones(monkeypatch):
    from openqml.autodiff import _local_adjoint as local

    width = 10**24 + 7
    circuit = Circuit(width, tuple(oq.Operation("cx", (i, i + 1)) for i in range(600)))
    obs = tuple(oq.SparsePauliString(width, {i: "Z"}) for i in range(600, 0, -1))
    trace = local._backward_cone
    calls = []

    def counted(*args):
        calls.append(0)
        for index in trace(*args):
            calls[-1] += 1
            yield index

    monkeypatch.setattr(local, "_backward_cone", counted)
    monkeypatch.setattr(local, "_materialize", lambda *args: pytest.fail("Oversized subsystem"))
    with pytest.raises(oq.ResourceError):
        AdjointPlan(circuit, obs, max_memory_mb=0.05)
    assert len(calls) == 1 and calls[0] < 20
    with pytest.raises(oq.ResourceError):
        AdjointPlan(circuit, obs, max_memory_mb=0.001)
    assert len(calls) == 1


def test_sparse_adjoint_budget_applies_to_each_factor_and_checks_source_parameters():
    width = 10**24 + 7
    n = 48
    x, y = Parameter("x"), Parameter("y")
    circuit = Circuit(width, tuple(oq.Operation("ry", (i,), (x,)) for i in range(n)))
    circuit = circuit.rx(y.sqrt(), width - 1)
    obs = (oq.SparsePauliString(width, dict.fromkeys(range(n), "Z")),)
    plan = AdjointPlan(circuit, obs, parameters=("y", "x"), max_memory_mb=0.01)
    angle = 0.2
    row = {"x": angle, "y": 0.4}
    slope = -n * np.sin(angle) * np.cos(angle) ** (n - 1)
    np.testing.assert_allclose(plan.jacobian(row), [[[0.0, slope]]], atol=1e-12)
    np.testing.assert_allclose(plan.vjp(row, [[1]], parameters=("x",)), [[slope]], atol=1e-12)
    with np.errstate(invalid="ignore"), pytest.raises(ValidationError):
        plan.vjp({"x": angle, "y": -1}, [[0]], parameters=("x",))
    with pytest.raises(ValidationError):
        plan.jvp(row, [[1, 1]], parameters=("x", "x"))
