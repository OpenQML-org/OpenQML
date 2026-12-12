"""Regression tests for v0.76.2 IR, compiler, transpiler, router, and noise-spec fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop.gate_synthesis import circuit_to_unitary, process_fidelity
from openqml.interop.transpile import BackendTarget, transpile
from openqml.ir._clifford import sample_clifford_circuit
from openqml.ir._control import coalesce_complementary_if_else
from openqml.ir.core import Circuit, ClassicalCondition, Operation
from openqml.ir.observables import PauliString
from openqml.sim.dense import sample, statevector
from openqml.sim.router import (
    EngineKind,
    MemoryBudgetExceededError,
    RouterConfig,
    auto_simulate,
)
from openqml.sim.trajectories import (
    ChannelKind,
    ChannelSpec,
    NoiseModel,
    QuantumTrajectoryPlan,
)


def _dense_unitary(circuit: Circuit) -> np.ndarray:
    """Reference 2^n x 2^n unitary via dense statevector evolution of basis states."""
    n = circuit.num_qubits
    cols = []
    for idx in range(1 << n):
        prep = Circuit(n)
        for q in range(n):
            if (idx >> (n - 1 - q)) & 1:
                prep = prep.x(q)
        cols.append(np.asarray(statevector(prep.compose(circuit)), dtype=np.complex128))
    return np.column_stack(cols)


# 1. coalesce_complementary_if_else


class TestCoalesceComplementaryIfElse:
    def test_refuses_coalesce_when_case3_writes_condition_bit(self):
        c = (
            Circuit(2, num_clbits=1)
            .x(0)
            .measure(0, 0)
            .if_else(ClassicalCondition((0,), 1), Circuit(2, num_clbits=1).classical_set(0, 0).x(1))
            .if_else(ClassicalCondition((0,), 0), Circuit(2, num_clbits=1).x(0))
            .measure(0, 0)
        )
        coalesced = Circuit(2, coalesce_complementary_if_else(c.operations, 2, 1), num_clbits=1)
        assert sample(c, shots=32, seed=0) == {"0": 32}
        assert sample(coalesced, shots=32, seed=0) == {"0": 32}
        assert sum(1 for op in coalesced.operations if op.name == "if_else") == 2

    def test_refuses_coalesce_when_case2_writes_condition_bit(self):
        c = (
            Circuit(2, num_clbits=1)
            .x(0)
            .measure(0, 0)
            .if_else(ClassicalCondition((0,), 1), Circuit(2, num_clbits=1).classical_set(0, 0).x(1))
            .if_else(ClassicalCondition((0,), 1), Circuit(2, num_clbits=1).x(0))
            .measure(0, 0)
        )
        coalesced = Circuit(2, coalesce_complementary_if_else(c.operations, 2, 1), num_clbits=1)
        assert sample(c, shots=32, seed=0) == {"1": 32}
        assert sample(coalesced, shots=32, seed=0) == {"1": 32}
        assert sum(1 for op in coalesced.operations if op.name == "if_else") == 2

    def test_refuses_coalesce_when_case1_nested_measure_writes_condition_bit(self):
        inner = Circuit(2, num_clbits=2).if_else(
            ClassicalCondition((1,), 0),
            Circuit(2, num_clbits=2).x(0).measure(0, 0),
        )
        cond = ClassicalCondition((0,), 1)
        op1 = Operation("if_else", (), condition=cond, blocks=(inner, Circuit(2, num_clbits=2)))
        op2 = Operation(
            "if_else",
            (),
            condition=cond,
            blocks=(Circuit(2, num_clbits=2), Circuit(2, num_clbits=2).x(1)),
        )
        merged = coalesce_complementary_if_else((op1, op2), 2, 2)
        assert len(merged) == 2

    def test_refuses_coalesce_when_prev_block_has_loop_jump(self):
        cond = ClassicalCondition((0,), 1)
        body_break = Circuit(1, num_clbits=1).x(0).break_loop()
        body_cont = Circuit(1, num_clbits=1).x(0).continue_loop()
        body_next = Circuit(1, num_clbits=1).z(0)
        for jump_body in (body_break, body_cont):
            op1 = Operation(
                "if_else", (), condition=cond, blocks=(jump_body, Circuit(1, num_clbits=1))
            )
            op2 = Operation(
                "if_else", (), condition=cond, blocks=(body_next, Circuit(1, num_clbits=1))
            )
            merged = coalesce_complementary_if_else((op1, op2), 1, 1)
            assert len(merged) == 2

    def test_case2_preserves_global_phase(self):
        cond = ClassicalCondition((0,), 1)
        b1 = Circuit(1, num_clbits=1, global_phase=0.3).x(0)
        b2 = Circuit(1, num_clbits=1, global_phase=0.7).z(0)
        op1 = Operation("if_else", (), condition=cond, blocks=(b1, Circuit(1, num_clbits=1)))
        op2 = Operation("if_else", (), condition=cond, blocks=(b2, Circuit(1, num_clbits=1)))
        merged = coalesce_complementary_if_else((op1, op2), 1, 1)
        assert len(merged) == 1
        assert math.isclose(
            float(merged[0].blocks[0].global_phase.evaluate({})), 1.0, abs_tol=1e-12
        )


# 2. UnifiedSimRouter force_engine + noise_model / feasibility


class TestRouterForceEngine:
    def test_force_noiseless_engine_with_noise_model_raises(self):
        nm = NoiseModel(
            default_1q=(ChannelSpec(ChannelKind.DEPOLARIZING_1Q, 0.2),),
            default_2q=(ChannelSpec(ChannelKind.DEPOLARIZING_2Q, 0.2),),
        )
        c = Circuit(2).h(0).cx(0, 1)
        obs = PauliString("ZZ")
        for eng in (
            EngineKind.FUSED_STATEVECTOR_C,
            EngineKind.CLIFFORD_TABLEAU,
            EngineKind.MPS_TENSOR_TRAIN,
            EngineKind.HEISENBERG_PAULI_PROP,
            EngineKind.EXTENDED_STABILIZER,
        ):
            with pytest.raises(ValidationError, match="noise_model"):
                auto_simulate(c, obs, noise_model=nm, config=RouterConfig(force_engine=eng))

    def test_force_quantum_trajectory_with_noise_model_succeeds(self):
        nm = NoiseModel(default_1q=(ChannelSpec(ChannelKind.DEPOLARIZING_1Q, 0.5),))
        c = Circuit(1).x(0)
        obs = PauliString("Z")
        rep = auto_simulate(
            c,
            obs,
            noise_model=nm,
            config=RouterConfig(force_engine=EngineKind.QUANTUM_TRAJECTORY, trajectory_samples=64),
        )
        assert rep.engine_used is EngineKind.QUANTUM_TRAJECTORY
        assert abs(rep.value) < 0.9

    def test_force_infeasible_engine_raises_validation_error(self):
        c_non_cliff = Circuit(2).rx(0.37, 0).cx(0, 1)
        obs = PauliString("ZZ")
        with pytest.raises(ValidationError, match="not feasible"):
            auto_simulate(
                c_non_cliff,
                obs,
                config=RouterConfig(force_engine=EngineKind.CLIFFORD_TABLEAU),
            )
        with pytest.raises(ValidationError, match="not feasible"):
            auto_simulate(
                c_non_cliff,
                obs,
                config=RouterConfig(force_engine=EngineKind.QUANTUM_TRAJECTORY),
            )

    def test_force_engine_memory_budget_still_raises_memory_error(self):
        c = Circuit(16).h(0).cx(0, 1)
        obs = PauliString("Z" + "I" * 15)
        with pytest.raises(MemoryBudgetExceededError):
            auto_simulate(
                c,
                obs,
                config=RouterConfig(
                    force_engine=EngineKind.FUSED_STATEVECTOR_C, max_memory_mb=0.01
                ),
            )


# 3. ChannelSpec coercion & dispatch guard


class TestChannelSpecValidation:
    def test_string_kind_coerced_to_enum_and_matches_noise_behavior(self):
        spec_str = ChannelSpec("depolarizing_1q", 0.5)
        spec_enum = ChannelSpec(ChannelKind.DEPOLARIZING_1Q, 0.5)
        assert spec_str.kind is ChannelKind.DEPOLARIZING_1Q
        c = Circuit(1).x(0)
        obs = PauliString("Z")
        cfg = RouterConfig(trajectory_samples=128, trajectory_seed=7)
        r_enum = auto_simulate(c, obs, noise_model=NoiseModel(default_1q=(spec_enum,)), config=cfg)
        r_str = auto_simulate(c, obs, noise_model=NoiseModel(default_1q=(spec_str,)), config=cfg)
        assert math.isclose(r_str.value, r_enum.value, abs_tol=1e-12)
        assert r_str.diagnostics["max_std_error"] > 0.0

    def test_invalid_string_kind_raises_validation_error(self):
        with pytest.raises(ValidationError, match="Unsupported channel kind"):
            ChannelSpec("depolarizing", 0.5)

    def test_trajectory_dispatch_rejects_mismatched_channel_kind(self):
        sim = QuantumTrajectoryPlan(Circuit(1).x(0), NoiseModel())
        states = np.array([[1.0 + 0.0j, 0.0 + 0.0j]], dtype=np.complex128)
        u = np.array([0.25], dtype=np.float64)
        amp_spec = ChannelSpec(ChannelKind.AMPLITUDE_DAMPING, 0.3)
        dep_spec = ChannelSpec(ChannelKind.DEPOLARIZING_1Q, 0.3)
        with pytest.raises(ValidationError, match="Unsupported unitary-mixture channel kind"):
            sim._apply_unitary_mixture(states, (0,), amp_spec, u)
        with pytest.raises(ValidationError, match="Unsupported non-unitary channel kind"):
            sim._apply_non_unitary_kraus(states, (0,), dep_spec, u)


# 4. transpile basis_gates compliance & unitary equivalence


class TestTranspileBasisCompliance:
    @pytest.mark.parametrize(
        "name,basis",
        [
            ("sx_rz_cz", frozenset({"sx", "rz", "cz"})),
            ("ry_rz_cz", frozenset({"ry", "rz", "cz"})),
            ("rz_sx_x_rzz", frozenset({"rz", "sx", "x", "rzz"})),
            ("rz_sx_rxx", frozenset({"rz", "sx", "rxx"})),
            ("sx_rz_cx", frozenset({"sx", "rz", "cx"})),
        ],
    )
    def test_transpile_emits_only_basis_gates_and_preserves_unitary(self, name, basis):
        c = Circuit(2).x(0).ry(0.7, 1).cx(0, 1).h(0).rz(-0.4, 1)
        tgt = BackendTarget(name, 2, ((0, 1),), basis)
        res = transpile(c, tgt, optimization_level=2, seed=0)
        emitted = {op.name for op in res.circuit.operations}
        assert emitted <= basis
        u_orig = circuit_to_unitary(c)
        u_trans = circuit_to_unitary(res.circuit)
        fid, _ = process_fidelity(u_orig, u_trans)
        assert math.isclose(fid, 1.0, abs_tol=1e-10)

    def test_transpile_rejects_unlowerable_gate_outside_basis(self):
        c = Circuit(2).h(0).cx(0, 1)
        tgt = BackendTarget("rz_only", 2, ((0, 1),), frozenset({"rz"}))
        with pytest.raises(ValidationError, match="outside target basis_gates"):
            transpile(c, tgt, optimization_level=0, seed=0)


# 5. circuit_to_unitary support for all standard OpenQML IR gates & custom unitary


class TestCircuitToUnitaryCompleteness:
    @pytest.mark.parametrize(
        "circ",
        [
            Circuit(1).unitary(np.array([[0, 1], [1, 0]], dtype=complex), 0),
            Circuit(2).unitary(
                np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex),
                0,
                1,
            ),
            Circuit(2).cy(0, 1),
            Circuit(2).ch(1, 0),
            Circuit(2).iswap(0, 1),
            Circuit(2).rxx(0.45, 0, 1),
            Circuit(2).ryy(-0.8, 1, 0),
            Circuit(2).rzz(0.5, 0, 1),
            Circuit(2).crx(0.6, 0, 1),
            Circuit(2).cry(-0.3, 1, 0),
            Circuit(2).crz(1.1, 0, 1),
            Circuit(3).ccx(0, 1, 2),
            Circuit(3).ccx(2, 0, 1),
            Circuit(3).cswap(0, 1, 2),
            Circuit(3).cswap(2, 1, 0),
        ],
    )
    def test_exact_unitary_matches_dense_statevector(self, circ):
        u = circuit_to_unitary(circ)
        ref = _dense_unitary(circ)
        assert np.allclose(u, ref, atol=1e-12)


# 6. sample_clifford_circuit expanded Clifford gates & terminal measure


class TestSampleCliffordCircuit:
    def test_supports_id_barrier_sx_sxdg_cy_iswap_and_terminal_measure(self):
        c = (
            Circuit(2, num_clbits=2)
            .id(0)
            .sx(0)
            .sxdg(1)
            .barrier(0, 1)
            .cy(0, 1)
            .iswap(0, 1)
            .measure_all()
        )
        samples = sample_clifford_circuit(c, shots=4000, seed=123)
        assert samples.shape == (4000, 2)

        # Compare empirical distribution against exact dense statevector probabilities
        c_unitary = Circuit(2).id(0).sx(0).sxdg(1).cy(0, 1).iswap(0, 1)
        probs_ref = np.abs(np.asarray(statevector(c_unitary), dtype=np.complex128)) ** 2
        emp_counts = np.zeros(4, dtype=np.float64)
        for row in samples:
            emp_counts[int(row[0]) * 2 + int(row[1])] += 1.0
        emp_probs = emp_counts / len(samples)
        assert np.allclose(emp_probs, probs_ref, atol=0.03)

    def test_rejects_mid_circuit_measurement(self):
        c = Circuit(2, num_clbits=1).h(0).measure(0, 0).cx(0, 1)
        with pytest.raises(ValueError, match="Mid-circuit measurement"):
            sample_clifford_circuit(c, shots=10, seed=0)


def test_router_rejects_huge_non_clifford_angle_from_tableau():
    from openqml.ir import PauliString
    from openqml.sim.router import (
        EngineKind,
        UnifiedSimRouter,
        _clifford_angle_turns_named,
    )

    ang = float(2**53)
    circ = Circuit(1).ry(ang, 0)
    is_cl, _ = _clifford_angle_turns_named("ry", circ.operations[0].params)
    assert not is_cl
    rep = UnifiedSimRouter().run(circ, PauliString("Z"))
    assert rep.engine_used != EngineKind.CLIFFORD_TABLEAU
    assert abs(float(rep.value) - float(np.cos(ang))) < 1e-9


def test_router_returns_lowest_error_engine_when_target_unmet(monkeypatch):
    from openqml.ir import PauliString
    from openqml.sim.router import (
        EngineKind,
        RouterConfig,
        SimulationReport,
        UnifiedSimRouter,
    )

    router = UnifiedSimRouter(RouterConfig(eps_target=1e-6))
    monkeypatch.setattr(
        router,
        "select_engine",
        lambda profile, estimates: (EngineKind.MPS_TENSOR_TRAIN, EngineKind.HEISENBERG_PAULI_PROP),
    )

    def fake_exec(engine, *args, **kwargs):
        if engine == EngineKind.MPS_TENSOR_TRAIN:
            return SimulationReport(
                value=0.5,
                engine_used=engine,
                certified_error_bound=1e-3,
                gate_fusion_ratio=1.0,
                wall_time_ms=0.1,
            )
        return SimulationReport(
            value=9.9,
            engine_used=engine,
            certified_error_bound=20.0,
            gate_fusion_ratio=1.0,
            wall_time_ms=0.1,
        )

    monkeypatch.setattr(router, "_execute_engine", fake_exec)
    rep = router.run(Circuit(1).h(0), PauliString("Z"))
    assert rep.engine_used == EngineKind.MPS_TENSOR_TRAIN
    assert rep.certified_error_bound == 1e-3
    assert rep.value == 0.5
