"""Regression tests for Round-5 CPU simulator internal fixes (v0.76.2)."""

from __future__ import annotations

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import CircuitBuilder, ClassicalCondition
from openqml.sim import _fusion
from openqml.sim.density import density_matrix
from openqml.sim.planning import plan_density
from openqml.sim.qinfo_bottleneck import (
    QuantumInformationBottleneck,
    analyze_entanglement_spectrum,
    compress_state_adaptive,
)


def _effectful_circuits():
    c_reset = CircuitBuilder(2).h(0).cx(0, 1).reset(0).build()
    c_measure = CircuitBuilder(2, num_clbits=1).h(0).cx(0, 1).measure(0, 0).build()
    c_if_else = (
        CircuitBuilder(2, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .if_else(
            ClassicalCondition((0,), 1),
            CircuitBuilder(2, num_clbits=1).x(1).build(),
            CircuitBuilder(2, num_clbits=1).build(),
        )
        .build()
    )
    c_if_else_channel = (
        CircuitBuilder(2, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .if_else(
            ClassicalCondition((0,), 1),
            CircuitBuilder(2, num_clbits=1).depolarizing(0.2, 1).build(),
            CircuitBuilder(2, num_clbits=1).build(),
        )
        .build()
    )
    c_while = (
        CircuitBuilder(2, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .while_loop(
            ClassicalCondition((0,), 1),
            CircuitBuilder(2, num_clbits=1).x(0).measure(0, 0).build(),
        )
        .build()
    )
    return [
        ("reset", c_reset),
        ("measure", c_measure),
        ("if_else", c_if_else),
        ("if_else_channel", c_if_else_channel),
        ("while_loop", c_while),
    ]


@pytest.mark.parametrize(
    "name,circ", _effectful_circuits(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_qinfo_bottleneck_routes_effectful_and_dynamic_circuits_to_density_matrix(name, circ):
    qib = QuantumInformationBottleneck()
    c_pure = CircuitBuilder(2).h(0).cx(0, 1).build()

    dm_circ = density_matrix(circ)
    dm_pure = density_matrix(c_pure)

    chi_circ = qib.holevo_information([circ, c_pure])
    chi_ref = qib.holevo_information([dm_circ, dm_pure])
    assert chi_circ == pytest.approx(chi_ref, abs=1e-10)

    rchi_circ = qib.reduced_holevo_information([circ, c_pure])
    rchi_ref = qib.reduced_holevo_information([dm_circ, dm_pure])
    assert rchi_circ == pytest.approx(rchi_ref, abs=1e-10)

    frontier_circ = qib.rate_distortion_frontier([circ, c_pure])
    frontier_ref = qib.rate_distortion_frontier([dm_circ, dm_pure])
    assert len(frontier_circ) == len(frontier_ref)
    for pt_c, pt_r in zip(frontier_circ, frontier_ref, strict=True):
        assert pt_c.holevo_chi == pytest.approx(pt_r.holevo_chi, abs=1e-10)
        assert pt_c.mean_fidelity == pytest.approx(pt_r.mean_fidelity, abs=1e-10)


@pytest.mark.parametrize(
    "name,circ", _effectful_circuits(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_qinfo_pure_state_helpers_reject_effectful_and_dynamic_circuits(name, circ):
    with pytest.raises(ValidationError, match="unitary circuit"):
        analyze_entanglement_spectrum(circ)
    with pytest.raises(ValidationError, match="unitary circuit"):
        compress_state_adaptive(circ, max_rank=2)


@pytest.mark.parametrize("bad_max", [1.0, 2.0, 3.0, 4.0, True, False, 0, 5, -1, "2"])
def test_fuse_circuit_gates_rejects_non_int_and_invalid_max_fused_qubits(bad_max):
    circ = CircuitBuilder(3).h(0).cx(0, 1).cx(1, 2).build()
    with pytest.raises(ValueError, match="max_fused_qubits must be 1, 2, 3, or 4"):
        _fusion.fuse_circuit_gates(circ.operations, 3, max_fused_qubits=bad_max)
    with pytest.raises(ValueError, match="max_fused_qubits must be 1, 2, 3, or 4"):
        _fusion.fuse_circuit_gates(circ.operations, 3, max_qubits=bad_max)


@pytest.mark.parametrize("valid_max", [1, 2, 3, 4])
def test_fuse_circuit_gates_accepts_valid_int_max_fused_qubits(valid_max):
    circ = CircuitBuilder(3).h(0).cx(0, 1).rz(0.4, 1).cx(1, 2).build()
    blocks = _fusion.fuse_circuit_gates(circ.operations, 3, max_fused_qubits=valid_max)
    assert isinstance(blocks, tuple)
    assert len(blocks) >= 1


@pytest.mark.parametrize("bad_batch", [0, -1, -5, True, False, 1.0, 2.5, "1"])
def test_density_plan_estimated_memory_mb_rejects_invalid_batch_size(bad_batch):
    circ = CircuitBuilder(2, num_clbits=1).h(0).measure(0, 0).build()
    plan = plan_density(circ, retain_classical=True)
    with pytest.raises(ValidationError, match="batch_size"):
        plan.estimated_memory_mb(bad_batch)


def test_density_plan_estimated_memory_mb_scales_linearly_with_positive_batch_size():
    circ = CircuitBuilder(2, num_clbits=1).h(0).measure(0, 0).build()
    plan = plan_density(circ, retain_classical=True)
    mb1 = plan.estimated_memory_mb(1)
    mb4 = plan.estimated_memory_mb(4)
    assert mb1 > 0.0
    assert mb4 == pytest.approx(4.0 * mb1, rel=1e-12)
    assert plan.estimated_memory_mb(np.int64(4)) == pytest.approx(mb4, rel=1e-12)
