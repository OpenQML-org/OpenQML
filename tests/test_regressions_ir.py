"""Regression tests for IR, parameters, ZX optimization, self-healing ansatz, and inverse design."""

from __future__ import annotations

import numpy as np
import pytest

import openqml as oq
from openqml.autodiff.geometry import QuantumMetricPlan
from openqml.errors import ValidationError
from openqml.ir.core import ClassicalCondition, Operation
from openqml.ir.qinverse_design import _pauli_action_tables
from openqml.ir.self_healing_ansatz import SelfHealingAnsatzCompiler, _empirical_qfim_spectrum
from openqml.ir.zx_opt import ZXGraph


def _circuit_unitary(circuit: oq.Circuit) -> np.ndarray:
    n = circuit.num_qubits
    dim = 1 << n
    cols = []
    for k in range(dim):
        prep = oq.Circuit(n)
        for q in range(n):
            if (k >> (n - 1 - q)) & 1:
                prep = prep.x(q)
        cols.append(oq.statevector(prep.compose(circuit)))
    return np.column_stack(cols)


def _assert_unitary_equivalent(c1: oq.Circuit, c2: oq.Circuit, atol: float = 1e-9) -> None:
    u1 = _circuit_unitary(c1)
    u2 = _circuit_unitary(c2)
    overlap = np.vdot(u1, u2)
    dim = u1.shape[0]
    assert abs(abs(overlap) - dim) <= atol * dim
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(u1 * phase, u2, atol=atol)


def test_circuit_has_effects_under_torch_compile_fullgraph():
    torch = pytest.importorskip("torch")

    a = oq.Parameter("a")
    circuit = oq.Circuit(4).h(0).rzz(a.sin(), 0, 1).cp(a / 2, 2, 3).t(3)
    assert getattr(circuit, "_has_effects", None) is None

    def run(x):
        return oq.statevector(circuit, {"a": x}, backend="torch", fusion=True)

    x = torch.tensor([0.25, -0.35], dtype=torch.float64, requires_grad=True)
    compiled = torch.compile(run, backend="eager", fullgraph=True)
    got = compiled(x)
    ref = oq.statevector(circuit, {"a": x}, backend="torch", fusion=False)
    torch.testing.assert_close(got, ref)
    grad_got = torch.autograd.grad(got[..., 0].real.sum(), x)[0]
    grad_ref = torch.autograd.grad(ref[..., 0].real.sum(), x)[0]
    torch.testing.assert_close(grad_got, grad_ref)


def test_circuit_depth_and_asap_layers_track_block_clbit_dependencies():
    # Outer condition uses clbit 0; inner block writes clbit 1 via measure.
    # A subsequent measure on qubit 1 into clbit 1 must serialize after the if_else.
    inner_true = oq.Circuit(2, num_clbits=2).measure(0, 1)
    inner_false = oq.Circuit(2, num_clbits=2)
    cond0 = ClassicalCondition((0,), 1)
    if_op = Operation("if_else", (), condition=cond0, blocks=(inner_true, inner_false))

    c = oq.Circuit(2, num_clbits=2).measure(0, 0).append(if_op).measure(1, 1)
    layers = c.asap_layers
    assert c.depth == 3
    assert len(layers) == 3
    assert layers[0][0].name == "measure" and layers[0][0].clbits == (0,)
    assert layers[1][0].name == "if_else"
    assert layers[2][0].name == "measure" and layers[2][0].clbits == (1,)

    # Nested block condition reading clbit 1 must also serialize after a prior write to clbit 1.
    nested_cond = ClassicalCondition((1,), 1)
    nested_if = Operation(
        "if_else",
        (),
        condition=nested_cond,
        blocks=(oq.Circuit(2, num_clbits=2).x(0), oq.Circuit(2, num_clbits=2)),
    )
    outer_if = Operation(
        "if_else",
        (),
        condition=ClassicalCondition((0,), 0),
        blocks=(oq.Circuit(2, num_clbits=2).append(nested_if), oq.Circuit(2, num_clbits=2)),
    )
    c_nested = oq.Circuit(2, num_clbits=2).measure(1, 1).append(outer_if)
    nested_layers = c_nested.asap_layers
    assert c_nested.depth == 2
    assert len(nested_layers) == 2
    assert nested_layers[0][0].name == "measure"
    assert nested_layers[1][0].name == "if_else"


def test_self_healing_ansatz_nonlinear_parameter_expressions():
    a = oq.Parameter("a")
    b = oq.Parameter("b")
    c = oq.Parameter("c")
    circuit = (
        oq.Circuit(3)
        .ry(a * b, 0)
        .rz(b.sin() + a * c, 1)
        .rxx(a * c, 0, 1)
        .u(a * b, b.cos(), c * c, 2)
        .cx(1, 2)
    )
    obs = oq.Hamiltonian([oq.PauliString("ZII"), oq.PauliString("IZZ")])
    bindings = {"a": 0.4, "b": -0.7, "c": 0.3}

    # Exact QFIM path matches 4 * QuantumMetricPlan.matrix()
    got_eigs = _empirical_qfim_spectrum(circuit, bindings, max_exact_params=8, seed=7)
    ref_eigs = np.linalg.eigvalsh(4.0 * QuantumMetricPlan(circuit).matrix(bindings))
    np.testing.assert_allclose(got_eigs, ref_eigs, atol=1e-10)

    # Sketched QFIM path (n_params > max_exact_params) also succeeds without IndexError
    sketched_eigs = _empirical_qfim_spectrum(circuit, bindings, max_exact_params=2, seed=7)
    assert sketched_eigs.shape == (2,)
    assert np.all(np.isfinite(sketched_eigs))

    # Full diagnose() and heal() flow with nonlinear parameter expressions
    healer = SelfHealingAnsatzCompiler()
    diag = healer.diagnose(circuit, obs, bindings, seed=7)
    assert np.isfinite(diag.qfim_effective_rank)
    assert np.isfinite(diag.local_grad_variance)
    res = healer.heal(circuit, obs, bindings, strategy="lightcone_prune", seed=7)
    assert res.healed_circuit.num_qubits == circuit.num_qubits


def test_zx_clifford_simplify_preserves_graph_like_and_extracts_unitary():
    c = oq.Circuit(2).cx(0, 1).cx(0, 1).h(0).cx(0, 1).cx(1, 0).tdg(0).cx(1, 0).cx(1, 0).cz(0, 1)
    g = ZXGraph.from_circuit(c)
    g.clifford_simplify()

    interior = g.alive_mask & ~g.boundary_mask
    for v in range(len(g.spider_type)):
        if interior & (1 << v):
            assert (g.adj[v] & interior) == 0

    extracted = g.extract_circuit()
    _assert_unitary_equivalent(c, extracted)


def test_zx_graph_zero_qubits_extract_raises_validation_error():
    g = ZXGraph(0)
    with pytest.raises(ValidationError, match="0-qubit"):
        g.extract_circuit()


def test_expression_evaluate_batch_rejects_duplicate_names():
    x = oq.Parameter("x")
    y = oq.Parameter("y")
    expr = x + 2.0 * y
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValidationError, match="Duplicate parameter names"):
        expr.evaluate_batch(arr, names=("x", "x"))

    empty = np.empty((0, 2), dtype=np.float64)
    with pytest.raises(ValidationError, match="Duplicate parameter names"):
        expr.evaluate_batch(empty, names=("x", "x"))


def test_expression_derivative_does_not_cache_missing_parameters():
    x = oq.Parameter("x")
    expr = x * x + 3.0 * x
    for i in range(50):
        d = expr.derivative(f"missing_{i}")
        assert not d.parameters
        assert d.evaluate({}) == 0.0

    cache = getattr(expr, "_deriv_cache", None)
    assert cache is None or len(cache) == 0

    dx = expr.derivative("x")
    assert dx.evaluate({"x": 2.0}) == pytest.approx(7.0)
    assert set(expr._deriv_cache.keys()) == {"x"}


def test_pauli_action_tables_arrays_are_read_only():
    from openqml.compute import ComputePolicy, compute_context

    with compute_context(policy=ComputePolicy(cache_bytes=16384)):
        for word in ("ZZ", "II", "XY", "XZ", "YZX"):
            tables = _pauli_action_tables(word)
            assert _pauli_action_tables(word) is tables
            for item in tables:
                if isinstance(item, np.ndarray):
                    assert item.flags.writeable is False
                    with pytest.raises(ValueError):
                        item.flat[0] = 0
