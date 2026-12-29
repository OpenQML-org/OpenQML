from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

import openqml as oq
from openqml.finance import CVaREstimationPlan, build_payoff_circuit
from openqml.finance.cvar import _search
from openqml.sim import _rust
from openqml.sim.router import EngineKind, MemoryBudgetExceededError, RouterConfig, inspect_circuit


def test_iqp_fuses_parity_ladders_and_routes_wide_sparse_readout():
    wires = (600, 17, 12_034, 25)
    circuit = oq.CircuitBuilder(20_000)
    for wire in wires:
        circuit.h(wire)
    for angle in (0.125, 0.375, 0.5):
        for wire in wires[:-1]:
            circuit.cx(wire, wires[-1])
        circuit.rz(angle, wires[-1])
        for wire in reversed(wires[:-1]):
            circuit.cx(wire, wires[-1])
    for wire in wires:
        circuit.h(wire)
    obs = oq.SparsePauliString(20_000, {25: "Z", 19_000: "Z"})
    report = oq.auto_simulate(circuit.build(), obs)
    assert report.engine_used is EngineKind.IQP_FWHT
    assert report.diagnostics["iqp_active_qubits"] == 4
    assert report.diagnostics["iqp_phase_terms"] == 1
    assert report.diagnostics["iqp_phase_rank"] == 1
    assert report.value == pytest.approx(np.cos(1.0))
    assert report.certified_error_bound == 0


def test_iqp_linear_frame_partial_hadamards_and_budget(monkeypatch):
    c = (
        oq.Circuit(5, global_phase=0.37)
        .h(3)
        .h(2)
        .cp(0.71, 3, 2)
        .h(0)
        .cx(0, 3)
        .rzz(-0.23, 0, 2)
        .crz(0.54, 3, 2)
        .h(3)
        .h(4)
        .p(0.61, 2)
    )
    words = ("XYIXX", "ZIYXX", "IIXXI", "IIYYX", "IIZXI", "IIIII", "IIZIZ")
    obs = tuple(oq.PauliString(word, coefficient=0.3 - i / 7) for i, word in enumerate(words))
    queries = (oq.Hamiltonian(obs), *obs)
    expected = oq.expectations(c, queries, backend="numpy")
    config = RouterConfig(force_engine=EngineKind.IQP_FWHT)
    assert inspect_circuit(c)[1].iqp_active_qubits == 3
    actual = oq.auto_simulate(c, queries, config=config)
    np.testing.assert_allclose(actual.value, expected, atol=2e-14)

    monkeypatch.setattr(_rust, "iqp_phase_kernel", lambda: None)
    fallback = oq.auto_simulate(c, queries, config=config)
    assert fallback.diagnostics["iqp_phase_workers"] == 0
    np.testing.assert_allclose(fallback.value, expected, atol=2e-14)

    with pytest.raises(MemoryBudgetExceededError):
        oq.auto_simulate(
            c, obs[0], config=RouterConfig(force_engine=EngineKind.IQP_FWHT, max_memory_mb=1e-4)
        )
    with pytest.raises(oq.ValidationError, match="feasible"):
        oq.auto_simulate(c.rx(0.2, 0), obs[0], config=config)


def test_iqp_rank_one_parity_spans_multiple_machine_words():
    width = 96
    builder = oq.CircuitBuilder(width)
    for wire in range(width):
        builder.h(wire)
    for wire in range(width - 1):
        builder.cx(wire, width - 1)
    builder.rz(0.71, width - 1)
    for wire in reversed(range(width - 1)):
        builder.cx(wire, width - 1)
    for wire in range(width):
        builder.h(wire)
    circuit = builder.build()
    report = oq.auto_simulate(
        circuit,
        oq.SparsePauliString(width, {width - 1: "Z"}),
        config=RouterConfig(max_memory_mb=1),
    )
    assert report.engine_used is EngineKind.IQP_FWHT
    assert report.diagnostics["iqp_phase_rank"] == 1
    assert report.diagnostics["iqp_active_qubits"] == width
    assert report.value == pytest.approx(np.cos(0.71), abs=1e-14)
    assert report.certified_error_bound == 0


def test_iqp_rank_reduction_with_nontrivial_linear_frame(monkeypatch):
    circuit = oq.Circuit(4)
    for wire in range(4):
        circuit = circuit.h(wire)
    circuit = circuit.rzz(0.7, 0, 1).rzz(0.4, 2, 3).cx(0, 2).cx(1, 3).rzz(0.2, 2, 3).cx(0, 3)
    for wire in range(3):
        circuit = circuit.h(wire)
    queries = tuple(oq.PauliString("".join(word)) for word in product("IXYZ", repeat=4))
    expected = oq.expectations(circuit, queries, backend="numpy")
    config = RouterConfig(force_engine=EngineKind.IQP_FWHT)
    report = oq.auto_simulate(circuit, queries, config=config)
    assert report.diagnostics["iqp_phase_rank"] == 2
    assert report.diagnostics["iqp_active_qubits"] == 4
    np.testing.assert_allclose(report.value, expected, atol=2e-14)
    monkeypatch.setattr(_rust, "iqp_phase_kernel", lambda: None)
    fallback = oq.auto_simulate(circuit, queries, config=config)
    assert fallback.diagnostics["iqp_phase_workers"] == 0
    np.testing.assert_allclose(fallback.value, expected, atol=2e-14)


def test_iqp_native_phase_vector():
    if _rust.iqp_phase_kernel() is None:
        pytest.skip("Optional Rust kernel is unavailable")
    angles = np.linspace(-9, 10, 2**18)[::2]
    vector, workers = _rust.iqp_phases(angles)
    assert workers >= 1
    np.testing.assert_allclose(vector, np.exp(-1j * angles), rtol=0, atol=3e-15)


@pytest.mark.parametrize("tail", [0.02, 0.20, 0.4, 1.0])
def test_cvar_certificate_with_asymmetric_amplitude_intervals(tail):
    losses = np.array([1.0, 0.65, 0.65, 0.4, 0.1])
    probabilities = np.array([0.05, 0.10, 0.15, 0.45, 0.25])
    tail_weights = np.minimum(
        probabilities, np.maximum(0, tail - np.r_[0, np.cumsum(probabilities)[:-1]])
    )
    exact = float(tail_weights @ losses) / tail
    plan = CVaREstimationPlan(tail, tolerance=0.02, max_queries=100)
    calls = []

    def evaluate(t, precision, confidence, budget):
        probability = float(probabilities @ np.maximum(losses - t, 0.0))
        calls.append(1 - confidence)
        lo, hi = (precision, 0) if len(calls) % 2 else (0, precision)
        assert budget > 0
        return SimpleNamespace(
            interval=(max(0, probability - lo), probability + hi), oracle_queries=1
        )

    result = _search(plan, evaluate)
    assert result.interval[0] - 1e-14 <= exact <= result.interval[1] + 1e-14
    assert result.converged
    assert result.oracle_evaluations == result.oracle_queries == len(calls)
    assert sum(calls) <= 1 - result.confidence


def test_cvar_runs_coherent_payoff_circuits_and_enforces_total_query_budget():
    losses = np.array([0.1, 0.4, 0.65, 1.0])
    probabilities = [0.25, 0.45, 0.25, 0.05]

    def payoff(threshold):
        circuit = build_payoff_circuit(probabilities, np.maximum(losses - threshold, 0))
        return oq.AmplitudeOracle(circuit, circuit.num_qubits - 1)

    amplitude = oq.AdaptiveAmplitudeEstimationPlan(max_power=16)
    plan = CVaREstimationPlan(0.20, tolerance=0.1, max_queries=40_000, amplitude_plan=amplitude)
    result = plan.run(payoff, backend="numpy", seed=104)
    assert result.interval[0] <= 0.7375 <= result.interval[1]
    assert result.converged and result.error_bound <= 0.1
    assert 0 < result.oracle_queries <= plan.max_queries

    tiny = CVaREstimationPlan(0.20, tolerance=0.05, max_queries=2)
    partial = tiny.run(payoff, backend="numpy", seed=104)
    assert partial.oracle_queries == tiny.max_queries
    assert partial.interval[0] <= 0.7375 <= partial.interval[1]
    assert not partial.converged
