"""Memory-shaped Pauli execution across native and Python kernels."""

import math

import pytest

from openqml import Circuit, Parameter
from openqml.errors import ResourceError
from openqml.ir.observables import SparsePauliString
from openqml.sim import _rust
from openqml.sim.pauli_prop import _CK, PauliPropagationPlan
from openqml.sim.router import EngineKind, RouterConfig, UnifiedSimRouter


@pytest.mark.parametrize("backend", ["python", "c99", "rust"])
def test_arbitrary_logical_coordinates(backend):
    if backend == "c99" and (_CK is None or not hasattr(_CK, "pauli_prop_run_u64")):
        pytest.skip("C99 extension unavailable")
    if backend == "rust" and _rust.propagation_kernel() is None:
        pytest.skip("Rust extension unavailable")
    width = 10**24
    circuit = Circuit(width).ry(Parameter("theta"), width - 1).cx(width - 1, 123).rz(0.2, 123)
    obs = SparsePauliString(width, {123: "Z"})
    plan = PauliPropagationPlan(circuit, obs, backend=backend, max_memory_mb=1)
    result = plan.run({"theta": 0.6})
    assert plan.active_wires == (123, width - 1)
    assert result.n_qubits == width
    assert result.expectation == pytest.approx(math.cos(0.6))
    assert result.eps_trunc_op == 0


def test_exact_default_has_no_fixed_pauli_weight():
    circuit = Circuit(12).x(0)
    obs = SparsePauliString(12, {i: "Z" for i in range(12)})
    exact = PauliPropagationPlan(circuit, obs, backend="python").run()
    truncated = PauliPropagationPlan(circuit, obs, backend="python", w_max=8).run()
    assert exact.expectation == -1
    assert exact.eps_trunc_op == 0
    assert abs(exact.expectation - truncated.expectation) <= truncated.eps_trunc_op


def test_default_retains_more_than_previous_fixed_term_cap():
    if _CK is None or not hasattr(_CK, "pauli_prop_run_u64"):
        pytest.skip("C99 extension unavailable")
    circuit = Circuit(11)
    for q in range(11):
        circuit = circuit.rx(0.41, q).ry(0.37, q)
    obs = SparsePauliString(11, {q: "Z" for q in range(11)})
    res = PauliPropagationPlan(circuit, obs, backend="c99", max_memory_mb=768).run()
    exact = (math.cos(0.41) * math.cos(0.37)) ** 11
    assert res.expectation == pytest.approx(exact)
    assert res.final_terms == 3**11
    assert res.eps_trunc_op == 0
    with pytest.raises(ResourceError, match="max_memory_mb"):
        PauliPropagationPlan(circuit, obs, backend="c99", max_memory_mb=0.1).run()
    truncated = PauliPropagationPlan(
        circuit, obs, backend="c99", max_memory_mb=0.1, max_terms=5
    ).run()
    assert truncated.final_terms <= 5
    assert abs(truncated.expectation - exact) <= truncated.eps_trunc_op


def test_router_estimates_active_structure_and_preserves_exact_default():
    width = 10**12
    circuit = Circuit(width).ry(0.6, width - 1).cx(width - 1, 12)
    obs = SparsePauliString(width, {12: "Z"})
    router = UnifiedSimRouter(
        RouterConfig(max_memory_mb=1, force_engine=EngineKind.HEISENBERG_PAULI_PROP)
    )
    result = router.run(circuit, obs)
    assert result.value == pytest.approx(math.cos(0.6))
    assert result.certified_error_bound == 0
    assert result.diagnostics["pauli_active_width"] == 2


def test_hybrid_layer_propagation_options_and_budget():
    from openqml.qml.interfaces._spec import prepare_execution

    circuit = Circuit(10).x(0)
    obs = SparsePauliString(10, {q: "Z" for q in range(10)})
    plan = prepare_execution(
        circuit,
        (obs,),
        method="pauli-prop",
        options={"max_weight": 3, "coeff_threshold": 0},
        planning_options=None,
        backend="torch",
        limits={"max_qubits": None, "max_memory_mb": 1},
        checkpoint_interval=None,
    )
    with pytest.warns(RuntimeWarning, match="operator error bound"):
        assert plan.expectations()[0] == 0
    assert plan.last_max_truncation_error >= 1
    for method in ("mps", "router", "pauli-prop"):
        plan = prepare_execution(
            circuit,
            (obs,),
            method=method,
            options=None,
            planning_options=None,
            backend="torch",
            limits={"max_qubits": None, "max_memory_mb": 1e-6},
            checkpoint_interval=None,
        )
        with pytest.raises(ResourceError):
            plan.expectations()
