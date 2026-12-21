"""Round-11 Track 3 regression tests for QPU scheduling, QASM 3.1, verification, and qLDPC fixes."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop.conversion import plan_conversion
from openqml.interop.qasm31 import (
    CrossFrameworkPipeline,
    GateModifier,
    GateModifierLowerer,
    PipelineConfig,
    _emit_ctrl_1q_unitary,
)
from openqml.interop.qldpc import BivariateBicycleCode, BPOSDDecoder, _parse_monomial_term
from openqml.interop.scheduling import dynamical_decoupling, schedule_circuit
from openqml.interop.transpile import BackendTarget
from openqml.ir.core import Circuit, ClassicalCondition, Operation
from openqml.ir.parameters import Parameter
from openqml.sim.dense import statevector
from openqml.sim.density import execute_density

# ---------------------------------------------------------------------------
# Defect 1: schedule_circuit & dynamical_decoupling preserve classical-bit deps
# ---------------------------------------------------------------------------


def test_r11_scheduling_preserves_clbit_overwrite_order_in_asap_alap_and_dd() -> None:
    """measure(q0, c0) followed by measure(q1, c0) must never swap in ALAP or DD."""
    # q0 is |1>, q1 is |0>; q0 has an extra gate after measurement so without clbit
    # tracking ALAP schedules measure(q0, c0) earlier or later than measure(q1, c0).
    # Specifically, put a long tail on q0 AFTER measure(q0, c0), or a long prefix on q0:
    # q0: X -> measure(q0, c0) -> X -> X -> X
    # q1: measure(q1, c0)
    # Without clbit tracking, ALAP pushes measure(q1, c0) to the very end (after measure(q0, c0))
    # OR if q1 has a long tail after measure(q1, c0):
    # q0: X -> measure(q0, c0)
    # q1: measure(q1, c0) -> H -> H -> H -> H
    # Here without clbit tracking ALAP pushes measure(q0, c0) AFTER measure(q1, c0), flipping c0!
    c = Circuit(2, num_clbits=1)
    c = c.x(0).measure(0, 0).measure(1, 0).h(1).h(1).h(1).h(1)

    orig_counts = execute_density(c, shots=64, seed=0).counts
    # Last measurement into c0 is q1 (which is |0>), so c0 must be '0' 100% of the time.
    assert orig_counts == {"0": 64}

    asap_starts, _ = schedule_circuit(c, strategy="asap")
    alap_starts, _ = schedule_circuit(c, strategy="alap")
    # op 1 is measure(0, 0), op 2 is measure(1, 0)
    assert asap_starts[1] + 1000 <= asap_starts[2]
    assert alap_starts[1] + 1000 <= alap_starts[2]

    dd_alap, _ = dynamical_decoupling(c, sequence="cpmg", scheduling="alap")
    dd_asap, _ = dynamical_decoupling(c, sequence="cpmg", scheduling="asap")
    assert execute_density(dd_alap, shots=64, seed=0).counts == {"0": 64}
    assert execute_density(dd_asap, shots=64, seed=0).counts == {"0": 64}


def test_r11_scheduling_preserves_classical_condition_dependency_in_alap() -> None:
    """Classical-bit read via op.condition must stay ordered after the measure writing it."""
    # q0: X -> measure(q0, c0)
    # q1: if (c0 == 1) X(q1) -> H -> H -> H -> H
    # q1 has a long tail after the conditional X, so without clbit tracking ALAP would
    # pull the conditional X earlier than measure(q0, c0).
    c = Circuit(2, num_clbits=1)
    c = c.x(0).measure(0, 0)
    c = c.if_else(ClassicalCondition((0,), 1), Circuit(2, num_clbits=1).x(1))
    c = c.h(1).h(1).h(1).h(1)

    asap_starts, _ = schedule_circuit(c, strategy="asap")
    alap_starts, _ = schedule_circuit(c, strategy="alap")
    # op 1 is measure(0, 0) (duration 1000), op 2 is conditional X(q1)
    assert asap_starts[1] + 1000 <= asap_starts[2]
    assert alap_starts[1] + 1000 <= alap_starts[2]

    dd_c, _ = dynamical_decoupling(c, sequence="cpmg", scheduling="alap")
    # Verify measure(0, 0) still precedes the conditional x(1) in emitted operations
    meas_idx = next(i for i, op in enumerate(dd_c.operations) if op.name == "measure")
    cond_idx = next(i for i, op in enumerate(dd_c.operations) if op.condition is not None)
    assert meas_idx < cond_idx


# ---------------------------------------------------------------------------
# Defect 2: CrossFrameworkPipeline.run decomposes DD pulses to target.basis_gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dd_seq", ["cpmg", "xy4", "udd"])
def test_r11_pipeline_decomposes_dd_pulses_into_rz_sx_cz_basis(dd_seq: str) -> None:
    """Inserted DD pulses must be decomposed into target.basis_gates without cancelling DD."""
    # Build a circuit with a long idle window on q0 so DD definitely inserts pulses.
    c = Circuit(3).h(0).cx(0, 1)
    for k in range(4):
        c = c.cx(1, 2).rx(0.3 + 0.1 * k, 1).ry(0.5 + 0.1 * k, 2)
    c = c.cx(0, 1)

    target = BackendTarget.line(
        3, basis_gates={"rz", "sx", "x", "cz"}
    )  # basis: {"cz", "rz", "sx", "x"}
    pipe = CrossFrameworkPipeline(
        PipelineConfig(zx_optimize=False, target=target, dd_sequence=dd_seq, strict_certify=True)
    )
    res = pipe.run(c, targets=("openqasm3",))

    assert res.dd_pulses_inserted > 0
    illegal = {op.name for op in res.compiled_circuit.operations} - target.basis_gates
    assert illegal == set(), f"Found non-basis gates after DD: {illegal}"
    assert res.certificate.status in {"equivalent", "equivalent_up_to_global_phase"}

    # Compare against no-DD compiled circuit to verify DD pulses were NOT cancelled out
    pipe_no_dd = CrossFrameworkPipeline(
        PipelineConfig(zx_optimize=False, target=target, dd_sequence="none", strict_certify=True)
    )
    res_no_dd = pipe_no_dd.run(c, targets=("openqasm3",))
    assert len(res.compiled_circuit.operations) > len(res_no_dd.compiled_circuit.operations)


def test_r11_pipeline_decomposes_dd_pulses_into_sx_rz_cx_basis_without_x() -> None:
    """When target basis has {rz, sx, cx} (no x/rx/ry), DD pulses decompose via sx+sx and rz."""
    c = Circuit(3).h(0).cx(0, 1)
    for k in range(4):
        c = c.cx(1, 2).rx(0.3 + 0.1 * k, 1).ry(0.5 + 0.1 * k, 2)
    c = c.cx(0, 1)

    target = BackendTarget(
        name="sx_only",
        num_qubits=3,
        coupling_edges=((0, 1), (1, 2)),
        basis_gates=frozenset({"cx", "rz", "sx"}),
    )
    pipe = CrossFrameworkPipeline(
        PipelineConfig(zx_optimize=False, target=target, dd_sequence="xy4", strict_certify=True)
    )
    res = pipe.run(c, targets=("openqasm3",))

    assert res.dd_pulses_inserted > 0
    illegal = {op.name for op in res.compiled_circuit.operations} - target.basis_gates
    assert illegal == set()
    assert res.certificate.status in {"equivalent", "equivalent_up_to_global_phase"}


# ---------------------------------------------------------------------------
# Defect 3: ConversionPlan.verify(bindings=...) preserves optimization via plan.bind
# ---------------------------------------------------------------------------


def test_r11_conversion_plan_verify_preserves_optimization_on_bind() -> None:
    """plan.verify(bindings=...) must delegate to plan.bind(values) and keep prepared_circuit."""
    theta = Parameter("theta")
    # Redundant H-H cancels under optimize=True
    c = Circuit(1).h(0).h(0).rz(theta, 0)
    plan = plan_conversion(c, target="openqasm3", optimize=True)
    assert plan.optimization is not None
    assert plan.prepared_circuit is not None
    assert len(plan.prepared_circuit.operations) < len(c.operations)

    # Spy on ConversionPlan.bind to confirm verify delegates to plan.bind(values)
    # and exports the optimized prepared_circuit (with 1 gate, not 3).
    exported_op_counts: list[int] = []
    orig_bind = type(plan).bind

    def _spy_bind(self, bindings, *, partial=False):
        bound_plan = orig_bind(self, bindings, partial=partial)
        assert bound_plan.optimization is not None
        assert bound_plan.prepared_circuit is not None
        exported_op_counts.append(len(bound_plan.prepared_circuit.operations))
        return bound_plan

    type(plan).bind = _spy_bind
    try:
        check = plan.verify(bindings={"theta": 0.42})
    finally:
        type(plan).bind = orig_bind

    assert check.matched is True
    assert exported_op_counts == [1]


# ---------------------------------------------------------------------------
# Defect 4: dynamical_decoupling enforces min_window >= total_pulse_dur
# ---------------------------------------------------------------------------


def test_r11_dynamical_decoupling_enforces_min_window_at_least_total_pulse_dur() -> None:
    """Keep short idle windows within the existing schedule."""
    # q0: h (160) -> [idle 480 dt] -> h (160)   (total 800 dt)
    # q1: h (160) -> x (160) -> x (160) -> x (160) -> h (160)  (total 800 dt)
    # Wait: use a 2Q gate to anchor both ends so q0 has a true interior idle gap of 480 dt:
    # cx(0, 1) [0, 640], then on q1: x, x, x [640, 1120] (480 dt), then cx(0, 1) [1120, 1760].
    c = Circuit(2).cx(0, 1).x(1).x(1).x(1).cx(0, 1)
    _, pre_makespan = schedule_circuit(c, strategy="alap")
    assert pre_makespan == 1760

    # XY4 needs 4 * 160 = 640 dt > 480 dt gap. Passing min_idle_dt=100 must NOT insert XY4.
    dd_xy4, rep_xy4 = dynamical_decoupling(c, sequence="xy4", min_idle_dt=100)
    assert rep_xy4.inserted_sequences == 0
    assert rep_xy4.inserted_pulses == 0
    _, post_xy4_makespan = schedule_circuit(dd_xy4, strategy="alap")
    assert post_xy4_makespan == pre_makespan == rep_xy4.makespan_dt

    # CPMG needs 2 * 160 = 320 dt <= 480 dt gap. Passing min_idle_dt=100 inserts CPMG and fits!
    dd_cpmg, rep_cpmg = dynamical_decoupling(c, sequence="cpmg", min_idle_dt=100)
    assert rep_cpmg.inserted_sequences == 1
    assert rep_cpmg.inserted_pulses == 2
    _, post_cpmg_makespan = schedule_circuit(dd_cpmg, strategy="alap")
    assert post_cpmg_makespan == pre_makespan == rep_cpmg.makespan_dt


# ---------------------------------------------------------------------------
# Defect 5: GateModifierLowerer.lower_operation validation & _emit_ctrl_1q_unitary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op",
    [
        Operation("barrier", (1,)),
        Operation("measure", (1,), clbits=(0,)),
        Operation("reset", (1,)),
        Operation("depolarizing", (1,), (0.1,)),
        Operation("bit_flip", (1,), (0.05,)),
        Operation(
            "if_else",
            (),
            condition=ClassicalCondition((0,), 1),
            blocks=(Circuit(2, num_clbits=1).x(1), Circuit(2, num_clbits=1)),
        ),
    ],
)
def test_r11_lower_operation_rejects_non_unitary_and_directive_ops(op: Operation) -> None:
    """lower_operation must reject non-unitary/directive ops with ValidationError."""
    lowerer = GateModifierLowerer()
    with pytest.raises(ValidationError):
        lowerer.lower_operation(op, [GateModifier("ctrl")], control_wires=[0])


def test_r11_emit_ctrl_1q_unitary_short_circuits_identity_up_to_global_phase() -> None:
    """_emit_ctrl_1q_unitary emits zero CX gates for I, -I, and e^{i phi} I."""
    # Exact identity -> no operations at all
    ops_id = _emit_ctrl_1q_unitary(0, 1, np.eye(2, dtype=np.complex128))
    assert ops_id == []

    # Global phase e^{i * 0.7} * I -> single P(0.7) on control wire, zero CX gates
    phi = 0.7
    u_phase = np.exp(1.0j * phi) * np.eye(2, dtype=np.complex128)
    ops_phase = _emit_ctrl_1q_unitary(0, 1, u_phase)
    assert not any(op.name == "cx" for op in ops_phase)
    assert len(ops_phase) == 1
    assert ops_phase[0].name == "p"
    assert ops_phase[0].qubits == (0,)

    # Verify exact 2-qubit unitary equivalence on all computational basis states
    c = Circuit(2, operations=tuple(ops_phase))
    expected_diag = np.array([1.0, 1.0, np.exp(1.0j * phi), np.exp(1.0j * phi)])
    for idx in range(4):
        prep = Circuit(2)
        if idx & 2:
            prep = prep.x(0)
        if idx & 1:
            prep = prep.x(1)
        sv = np.asarray(statevector(prep.compose(c)), dtype=np.complex128)
        expected = np.zeros(4, dtype=np.complex128)
        expected[idx] = expected_diag[idx]
        assert np.allclose(sv, expected, atol=1e-12)

    # -I -> single P(pi) on control wire, zero CX gates
    ops_neg = _emit_ctrl_1q_unitary(0, 1, -np.eye(2, dtype=np.complex128))
    assert not any(op.name == "cx" for op in ops_neg)
    assert len(ops_neg) == 1
    assert ops_neg[0].name == "p"


# ---------------------------------------------------------------------------
# Defect 6: BPOSDDecoder._run_bp with H == 0 and channel_probs > 0.5
# ---------------------------------------------------------------------------


def test_r11_bposd_zero_edges_uses_prior_llr_hard_decision() -> None:
    """When H == 0 (no edges), BP must return (prior_llr < 0) instead of all-zeros."""
    h_zero = np.zeros((2, 4), dtype=np.uint8)
    dec = BPOSDDecoder(h_zero)

    # Bits 1 and 3 have channel_probs > 0.5 -> negative prior LLR -> MAP bit = 1
    probs = np.array([0.1, 0.8, 0.2, 0.9], dtype=np.float64)
    res = dec.decode(np.array([0, 0], dtype=np.uint8), channel_probs=probs)

    assert res.converged_bp is True
    assert res.used_osd is False
    assert res.syndrome_satisfied is True
    assert np.array_equal(res.correction, np.array([0, 1, 0, 1], dtype=np.uint8))
    assert res.weight == 2
    assert np.array_equal(res.correction, (res.llr_posterior < 0.0).astype(np.uint8))


# ---------------------------------------------------------------------------
# Defect 7: BivariateBicycleCode monomial string parser (commutative & negative)
# ---------------------------------------------------------------------------


def test_r11_bb_code_monomial_parser_supports_commutative_and_negative_exponents() -> None:
    """Parser must support y*x, negative exponents x^-1, repeated factors, and reject malformed."""
    assert _parse_monomial_term("1", "a") == (0, 0)
    assert _parse_monomial_term("y*x", "a") == (1, 1)
    assert _parse_monomial_term("y^2 * x^3", "a") == (3, 2)
    assert _parse_monomial_term("x^-1", "a") == (-1, 0)
    assert _parse_monomial_term("y^-2 * x^-3", "a") == (-3, -2)
    assert _parse_monomial_term("x^2 * x^-1 * y * y^2", "a") == (1, 3)

    # Verify equivalence between string and tuple forms on BivariateBicycleCode
    bb_str = BivariateBicycleCode(
        ell=6,
        m=6,
        a_terms=("x^-3", "y*x^-1", "y^2"),
        b_terms=("y^-3", "x", "x^2*y^-1"),
    )
    bb_tup = BivariateBicycleCode(
        ell=6,
        m=6,
        a_terms=((-3, 0), (-1, 1), (0, 2)),
        b_terms=((0, -3), (1, 0), (2, -1)),
    )
    assert np.array_equal(bb_str.hx, bb_tup.hx)
    assert np.array_equal(bb_str.hz, bb_tup.hz)

    # Malformed strings still raise ValidationError
    for bad in ("", "   ", "z", "x^", "x^-", "x^1.5", "2*x", "x+y", "xy", "*x", "x*", "x**y"):
        with pytest.raises(ValidationError):
            _parse_monomial_term(bad, "a_terms")
