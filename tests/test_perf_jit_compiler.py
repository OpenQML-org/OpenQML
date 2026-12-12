"""Correctness, gate-reduction, and linear-time performance tests for QuantumJITCompiler."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ValidationError
from openqml.interop.jit_compiler import (
    JITCompileConfig,
    QuantumJITCompiler,
    _cancel_wire_adjacent_ops,
    _commute_and_merge_rotations,
)


def _state_diff_up_to_global_phase(a: np.ndarray, b: np.ndarray) -> float:
    """Return ||a - e^{i phi} b||_2 minimized over global phase phi."""
    overlap = np.vdot(b, a)
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(a - b))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(a - phase * b))


def _make_random_clifford_t(n_qubits: int, n_gates: int, seed: int) -> oq.Circuit:
    rng = np.random.default_rng(seed)
    c = oq.Circuit(n_qubits, global_phase=0.23)
    gates_1q = ("h", "s", "sdg", "t", "tdg", "x", "y", "z", "sx", "sxdg")
    for _ in range(n_gates):
        if rng.random() < 0.7:
            g = gates_1q[int(rng.integers(len(gates_1q)))]
            q = int(rng.integers(n_qubits))
            c = getattr(c, g)(q)
        else:
            q0 = int(rng.integers(n_qubits - 1))
            r = rng.random()
            if r < 0.6:
                c = c.cx(q0, q0 + 1)
            elif r < 0.85:
                c = c.cz(q0, q0 + 1)
            else:
                c = c.swap(q0, q0 + 1)
    return c


def _make_qaoa_ising(n_qubits: int, n_layers: int, seed: int) -> oq.Circuit:
    rng = np.random.default_rng(seed)
    c = oq.Circuit(n_qubits)
    for q in range(n_qubits):
        c = c.h(q)
    for _ in range(n_layers):
        for q in range(n_qubits):
            c = c.rz(float(rng.uniform(-1.5, 1.5)), q)
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1).rz(float(rng.uniform(-1.5, 1.5)), q + 1).cx(q, q + 1)
        for q in range(n_qubits):
            c = c.rx(float(rng.uniform(-1.5, 1.5)), q)
    return c


def _make_hea(n_qubits: int, n_layers: int, seed: int) -> oq.Circuit:
    rng = np.random.default_rng(seed)
    c = oq.Circuit(n_qubits)
    for _ in range(n_layers):
        for q in range(n_qubits):
            c = c.ry(float(rng.uniform(0.1, 2.0 * math.pi - 0.1)), q)
            c = c.rz(float(rng.uniform(0.1, 2.0 * math.pi - 0.1)), q)
        for q in range(0, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
    return c


def _make_redundant_commuting(n_qubits: int, n_layers: int) -> oq.Circuit:
    c = oq.Circuit(n_qubits)
    for _ in range(n_layers):
        for q in range(n_qubits):
            c = c.rz(0.3, q).h(q).h(q).rz(0.4, q).rx(1e-14, q)
        for q in range(n_qubits - 1):
            c = c.rz(0.2, q).cx(q, q + 1).rz(0.5, q).cz(q, q + 1).rz(-0.5, q).cx(q, q + 1)
    return c


def _make_parametric_hea(n_qubits: int, n_layers: int) -> oq.Circuit:
    c = oq.Circuit(n_qubits)
    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            p1 = oq.Parameter(f"t_{idx}")
            p2 = oq.Parameter(f"t_{idx + 1}")
            idx += 2
            c = c.ry(p1, q).rz(p2, q)
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1)
    return c


# 1. Exact unitary / statevector equivalence across circuit families & opt levels


@pytest.mark.parametrize("opt_level", [0, 1, 2, 3])
@pytest.mark.parametrize("max_fused_qubits", [2, 3, 4])
def test_equivalence_clifford_t_qaoa_hea(opt_level: int, max_fused_qubits: int) -> None:
    circuits = [
        _make_random_clifford_t(6, 120, seed=11),
        _make_qaoa_ising(6, 4, seed=22),
        _make_hea(6, 4, seed=33),
        _make_redundant_commuting(5, 3),
    ]
    jit = QuantumJITCompiler(
        JITCompileConfig(
            opt_level=opt_level,
            max_fused_qubits=max_fused_qubits,
            enable_cache=False,
            verify_equivalence=True,
        )
    )
    for c in circuits:
        ref = np.asarray(oq.statevector(c), dtype=np.complex128)
        plan = jit.compile(c)
        got = plan.run()
        got_opt = np.asarray(oq.statevector(plan.optimized_circuit), dtype=np.complex128)
        assert plan.report.fidelity_verified is True
        assert _state_diff_up_to_global_phase(ref, got) < 1e-11
        assert float(np.linalg.norm(ref - got)) < 1e-11
        assert float(np.linalg.norm(ref - got_opt)) < 1e-11


@pytest.mark.parametrize("opt_level", [1, 2, 3])
def test_equivalence_rich_gate_set_and_custom_unitary(opt_level: int) -> None:
    rng = np.random.default_rng(77)
    raw1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u1, _ = np.linalg.qr(raw1)
    raw2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u2, _ = np.linalg.qr(raw2)

    c = (
        oq.Circuit(4, global_phase=0.42)
        .h(0)
        .p(0.3, 0)
        .rz(0.4, 0)
        .cx(0, 1)
        .p(0.25, 0)
        .rz(-0.4, 0)
        .rx(0.6, 1)
        .cx(0, 1)
        .rx(0.5, 1)
        .cz(1, 2)
        .s(1)
        .t(2)
        .cz(1, 2)
        .sdg(1)
        .tdg(2)
        .rzz(0.35, 2, 3)
        .rxx(0.2, 0, 2)
        .ryy(0.15, 1, 3)
        .cp(0.7, 0, 3)
        .crx(0.4, 0, 1)
        .cry(0.3, 1, 2)
        .crz(0.5, 2, 3)
        .u(0.5, 0.2, 0.9, 0)
        .unitary(u1, 2)
        .unitary(u2, 1, 3)
        .ccx(0, 1, 2)
        .cswap(0, 2, 3)
        .barrier(0, 1, 2, 3)
        .rz(0.8, 0)
    )
    ref = np.asarray(oq.statevector(c), dtype=np.complex128)
    jit = QuantumJITCompiler(JITCompileConfig(opt_level=opt_level, enable_cache=False))
    plan = jit.compile(c)
    got = plan.run()
    assert float(np.linalg.norm(ref - got)) < 1e-11
    assert _state_diff_up_to_global_phase(ref, got) < 1e-11


@pytest.mark.parametrize("opt_level", [1, 2, 3])
def test_equivalence_parametric_and_symbolic_preservation(opt_level: int) -> None:
    a, b, g = oq.Parameter("a"), oq.Parameter("b"), oq.Parameter("g")
    c = (
        oq.Circuit(4)
        .h(0)
        .rz(a, 0)
        .cx(0, 1)
        .rz(b, 0)
        .rx(g, 1)
        .cz(0, 2)
        .rz(0.4, 0)
        .p(a, 2)
        .cz(0, 2)
        .p(b, 2)
        .cx(0, 1)
        .rx(-g, 1)
        .ry(a, 3)
        .ry(b, 3)
    )
    jit = QuantumJITCompiler(JITCompileConfig(opt_level=opt_level, enable_cache=False))
    plan = jit.compile(c)

    # Symbolic parameters must not be folded away prematurely; missing binding must still fail
    with pytest.raises(ValidationError, match="Missing parameter binding"):
        plan.run({"a": 0.3, "b": 0.5})

    for bindings in (
        {"a": 0.31, "b": -0.77, "g": 1.15},
        {"a": -1.42, "b": 2.03, "g": -0.64},
        {"a": 0.0, "b": 0.0, "g": 0.0},
    ):
        ref = np.asarray(oq.statevector(c.bind(bindings)), dtype=np.complex128)
        got = plan.run(bindings)
        assert float(np.linalg.norm(ref - got)) < 1e-11
        assert _state_diff_up_to_global_phase(ref, got) < 1e-11


# 2. Algebraic simplification, diagonal commutation, and barrier semantics


def test_peephole_self_inverse_rotation_merge_and_zero_drop() -> None:
    c = (
        oq.Circuit(4)
        .h(0)
        .h(1)
        .h(0)
        .h(1)
        .x(2)
        .y(3)
        .x(2)
        .y(3)
        .z(0)
        .z(0)
        .cx(0, 1)
        .cz(2, 3)
        .cx(0, 1)
        .cz(3, 2)
        .swap(0, 2)
        .swap(2, 0)
        .rz(0.3, 0)
        .rx(1e-13, 1)
        .rz(0.7, 0)
        .p(2.0 * math.pi + 1e-14, 2)
        .ry(4.0 * math.pi, 3)
    )
    jit = QuantumJITCompiler(JITCompileConfig(opt_level=1, enable_cache=False))
    plan = jit.compile(c)
    assert len(plan.optimized_circuit.operations) == 1
    assert plan.optimized_circuit.operations[0].name == "rz"
    assert float(plan.optimized_circuit.operations[0].params[0].evaluate({})) == pytest.approx(
        1.0, abs=1e-12
    )
    ref = np.asarray(oq.statevector(c), dtype=np.complex128)
    assert float(np.linalg.norm(ref - plan.run())) < 1e-12


def test_diagonal_commutation_through_cx_and_cz_cascades_cancellations() -> None:
    # RZ/Z/S/T commute through CX control and both wires of CZ, enabling merging & CX-CX cancel
    c = (
        oq.Circuit(3)
        .rz(0.3, 0)
        .cx(0, 1)
        .rz(0.5, 0)
        .cx(0, 1)
        .s(0)
        .cz(0, 2)
        .sdg(0)
        .t(2)
        .cz(0, 2)
        .tdg(2)
    )
    jit = QuantumJITCompiler(JITCompileConfig(opt_level=2, enable_cache=False))
    plan = jit.compile(c)
    # Entire circuit collapses to a single RZ(0.8) on qubit 0
    assert len(plan.optimized_circuit.operations) == 1
    assert plan.optimized_circuit.operations[0].name == "rz"
    assert plan.optimized_circuit.operations[0].qubits == (0,)
    assert float(plan.optimized_circuit.operations[0].params[0].evaluate({})) == pytest.approx(
        0.8, abs=1e-12
    )
    ref = np.asarray(oq.statevector(c), dtype=np.complex128)
    assert float(np.linalg.norm(ref - plan.run())) < 1e-12


def test_barrier_blocks_peephole_and_commutation() -> None:
    c = oq.Circuit(2).rz(0.4, 0).barrier(0, 1).rz(0.6, 0).h(1).barrier(1).h(1)
    for opt in (1, 2, 3):
        plan = QuantumJITCompiler(JITCompileConfig(opt_level=opt, enable_cache=False)).compile(c)
        names = [op.name for op in plan.optimized_circuit.operations]
        assert names == ["rz", "barrier", "rz", "h", "barrier", "h"]


def test_emit_code_all_targets_and_cache_fingerprint() -> None:
    c1 = _make_hea(4, 2, seed=5)
    c2 = _make_hea(4, 2, seed=5)
    for target in ("fused_ir", "c99", "qir", "openqasm3", "ssa"):
        jit = QuantumJITCompiler(JITCompileConfig(opt_level=2, target=target, enable_cache=True))
        p1 = jit.compile(c1)
        p2 = jit.compile(c2)
        assert p1.report.cache_hit is False
        assert p2.report.cache_hit is True
        code = p1.emit_code()
        assert isinstance(code, str) and len(code) > 20


# 3. Linear-time O(G) scaling & large-circuit (20q-32q, 1,000-3,000 gates) performance


def test_linear_time_scaling_of_peephole_and_commutation() -> None:
    c_small = _make_redundant_commuting(24, 6)  # ~1,548 gates
    c_large = _make_redundant_commuting(24, 12)  # ~3,096 gates (2x)
    ops_s = list(c_small.operations)
    ops_l = list(c_large.operations)

    # Warm up
    _cancel_wire_adjacent_ops(ops_s, 24)
    _commute_and_merge_rotations(ops_s, 24)

    t0 = time.perf_counter()
    for _ in range(5):
        o_s, _ = _cancel_wire_adjacent_ops(ops_s, 24)
        o_s, _ = _commute_and_merge_rotations(o_s, 24)
    dt_small = (time.perf_counter() - t0) / 5.0

    t0 = time.perf_counter()
    for _ in range(5):
        o_l, _ = _cancel_wire_adjacent_ops(ops_l, 24)
        o_l, _ = _commute_and_merge_rotations(o_l, 24)
    dt_large = (time.perf_counter() - t0) / 5.0

    # Gate count reduced substantially (>60%)
    assert len(o_l) < 0.45 * len(ops_l)
    # 2x input size must scale near-linearly (well below quadratic 4x; allow generous 3.2x for jitter)
    ratio = dt_large / max(dt_small, 1e-9)
    assert ratio < 3.2, f"Expected linear O(G) scaling, got 2x ratio={ratio:.2f}"


def test_large_circuit_compilation_speed_and_gate_reduction() -> None:
    c_hea_32q = _make_hea(32, 20, seed=0)  # 1,900 gates
    c_comm_24q = _make_redundant_commuting(24, 12)  # 3,096 gates
    c_param_24q = _make_parametric_hea(24, 15)  # 1,065 gates

    jit2 = QuantumJITCompiler(
        JITCompileConfig(opt_level=2, enable_cache=False, verify_equivalence=False)
    )
    jit3 = QuantumJITCompiler(
        JITCompileConfig(opt_level=3, enable_cache=False, verify_equivalence=False)
    )

    t0 = time.perf_counter()
    p_hea2 = jit2.compile(c_hea_32q)
    dt_hea2_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p_hea3 = jit3.compile(c_hea_32q)
    dt_hea3_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p_comm2 = jit2.compile(c_comm_24q)
    dt_comm2_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p_param3 = jit3.compile(c_param_24q)
    dt_param3_ms = (time.perf_counter() - t0) * 1000.0

    # Significant gate reduction on redundant/commuting 24q circuit (3,096 -> <= 1,200)
    assert len(p_comm2.optimized_circuit.operations) <= 1200
    assert p_hea2.report.fused_blocks < p_hea2.report.original_gate_count
    assert p_hea3.report.fused_blocks < p_hea3.report.original_gate_count
    assert p_param3.report.fused_blocks < p_param3.report.original_gate_count

    # Fast wall-clock latency bounds (baseline was 84ms opt2 / 222ms opt3 on HEA 32q)
    assert dt_hea2_ms < 250.0
    assert dt_hea3_ms < 300.0
    assert dt_comm2_ms < 200.0
    assert dt_param3_ms < 150.0

    # Structural-fingerprint cache hit on rebuilt 32q circuit
    c_hea_32q_copy = _make_hea(32, 20, seed=0)
    jit_cached = QuantumJITCompiler(
        JITCompileConfig(opt_level=2, enable_cache=True, verify_equivalence=False)
    )
    miss_plan = jit_cached.compile(c_hea_32q)
    hit_plan = jit_cached.compile(c_hea_32q_copy)
    assert miss_plan.report.cache_hit is False
    assert hit_plan.report.cache_hit is True
    assert hit_plan.report.compile_time_ms < miss_plan.report.compile_time_ms
