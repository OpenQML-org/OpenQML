"""Regression tests for Round-3 OpenQML v0.76.2 interop fixes."""

from __future__ import annotations

import numpy as np
import pytest

from openqml import Circuit, Operation, PauliString
from openqml.errors import ValidationError
from openqml.interop.circuit_cutting import CircuitCutter, SubcircuitSpec
from openqml.interop.unified_executor import UnifiedExecutionSession
from openqml.interop.universal_ir import universal_convert
from openqml.sim import dense


def _make_kraus_circuit() -> Circuit:
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.8)]], dtype=np.complex128)
    k1 = np.array([[0.0, np.sqrt(0.2)], [0.0, 0.0]], dtype=np.complex128)
    return Circuit(1, (Operation("h", (0,)), Operation("kraus", (0,), kraus=(k0, k1))))


# ---------------------------------------------------------------------------
# Defect 1: universal_ir CHANNEL_GATES support across legal target bases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "circ",
    [
        Circuit(1).h(0).depolarizing(0.1, 0),
        Circuit(1).h(0).amplitude_damping(0.2, 0),
        Circuit(1).h(0).phase_damping(0.15, 0),
        Circuit(1).h(0).bit_flip(0.05, 0),
        Circuit(1).h(0).phase_flip(0.05, 0),
        _make_kraus_circuit(),
    ],
    ids=[
        "depolarizing",
        "amplitude_damping",
        "phase_damping",
        "bit_flip",
        "phase_flip",
        "kraus",
    ],
)
@pytest.mark.parametrize("target", ["openqml", "json_ir", "qiskit", "cirq", "pennylane"])
def test_universal_convert_accepts_channel_gates(circ: Circuit, target: str) -> None:
    res = universal_convert(circ, target)
    assert res.target_dialect == target
    assert res.diagnostics.preserved_semantics is True
    assert len(res.ir_circuit.operations) == len(circ.operations)


@pytest.mark.parametrize("target", ["openqml", "json_ir"])
def test_universal_convert_channel_roundtrip_verified(target: str) -> None:
    circ = Circuit(1).h(0).amplitude_damping(0.25, 0)
    res = universal_convert(circ, target, verify_roundtrip=True)
    assert res.roundtrip_verified is True
    assert res.roundtrip_passed is True
    assert res.roundtrip_fidelity is not None
    assert res.roundtrip_fidelity >= 1.0 - 1e-10


@pytest.mark.parametrize("target", ["openqasm2", "openqasm3", "qir"])
def test_universal_convert_still_rejects_channels_for_unsupported_dialects(target: str) -> None:
    for circ in (Circuit(1).h(0).depolarizing(0.1, 0), _make_kraus_circuit()):
        with pytest.raises(ValidationError):
            universal_convert(circ, target)


def test_cross_validate_backends_handles_noisy_circuits() -> None:
    sess = UnifiedExecutionSession()
    for circ in (
        Circuit(1).h(0).depolarizing(0.1, 0),
        Circuit(1).h(0).amplitude_damping(0.2, 0),
    ):
        report = sess.cross_validate_backends(
            circ, dialects=("openqml", "json_ir"), shots=256, seed=42
        )
        assert report.passed is True
        assert report.max_tvd == pytest.approx(0.0)
        assert any("non-unitary" in note for note in report.notes)


# ---------------------------------------------------------------------------
# Defect 2: UnifiedExecutionSession.execute(mode="statevector") guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "circ",
    [
        Circuit(1).h(0).depolarizing(0.1, 0),
        Circuit(1).h(0).amplitude_damping(0.2, 0),
        _make_kraus_circuit(),
        Circuit(1).h(0).reset(0),
        Circuit(1, num_clbits=1).h(0).measure(0, 0),
    ],
    ids=["depolarizing", "amplitude_damping", "kraus", "reset", "measure"],
)
def test_unified_executor_statevector_rejects_non_unitary_clearly(circ: Circuit) -> None:
    sess = UnifiedExecutionSession()
    with pytest.raises(ValidationError) as exc_info:
        sess.execute(circ, mode="statevector")
    msg = str(exc_info.value)
    assert "mode='statevector'" in msg
    assert "pure unitary" in msg
    assert "mode='sampler'" in msg
    assert "mode='estimator'" in msg


def test_unified_executor_sampler_and_estimator_work_on_noisy_circuits() -> None:
    sess = UnifiedExecutionSession()
    circ = Circuit(1).h(0).amplitude_damping(0.2, 0)

    sampler_res = sess.execute(circ, mode="sampler", shots=256, seed=7)
    assert sampler_res.counts is not None
    assert sum(sampler_res.counts.values()) == 256

    est_res = sess.execute(circ, mode="estimator", observable=PauliString("Z"))
    assert est_res.expectation is not None
    assert est_res.expectation == pytest.approx(float(dense.expectation(circ, PauliString("Z"))))


def test_unified_executor_statevector_still_works_on_unitary_circuit() -> None:
    sess = UnifiedExecutionSession()
    circ = Circuit(2).h(0).cx(0, 1)
    res = sess.execute(circ, mode="statevector")
    assert res.statevector is not None
    assert res.statevector.shape == (4,)
    assert np.sum(np.abs(res.statevector) ** 2) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Defect 3: SubcircuitSpec.local_to_global preserves cyclic wire-cut mapping
# ---------------------------------------------------------------------------


def test_circuit_cutting_cyclic_wire_cut_local_to_global_is_lossless() -> None:
    circ = Circuit(3).h(0).cx(0, 1).cx(1, 2).rx(0.4, 1).cx(1, 2).cx(0, 1).rz(0.3, 0)
    cutter = CircuitCutter()
    plan = cutter.cut_wires(circ, partitions=[(0, 1, 3, 5, 6), (2, 4)])

    s0, s1 = plan.subcircuits
    # Backwards-compatible qubit_map preserved
    assert s0.qubit_map == {0: 0, 1: 3}
    # Lossless local_to_global covers every local qubit in subcircuit 0
    assert set(s0.local_to_global.keys()) == set(range(s0.num_qubits))
    assert s0.local_to_global == {0: 0, 1: 1, 2: 1, 3: 1}
    # Subcircuit 1 also has complete local_to_global
    assert set(s1.local_to_global.keys()) == set(range(s1.num_qubits))
    for g_q, l_q in s1.qubit_map.items():
        assert s1.local_to_global[l_q] == g_q

    # End-to-end reconstruction remains exact
    obs = PauliString("ZZZ")
    res = cutter.execute_and_reconstruct(plan, obs)
    exact = float(dense.expectation(circ, obs))
    assert res.expectation == pytest.approx(exact, abs=1e-10)


def test_circuit_cutting_gate_cut_populates_local_to_global() -> None:
    circ = Circuit(3).h(0).cx(0, 1).cx(1, 2).ry(0.5, 2)
    plan = CircuitCutter().cut_gates(circ, partitions=[(0, 1), (2,)])
    for spec in plan.subcircuits:
        assert set(spec.local_to_global.keys()) == set(range(spec.num_qubits))
        assert spec.local_to_global == {l_q: g_q for g_q, l_q in spec.qubit_map.items()}


def test_subcircuit_spec_local_to_global_defaults_empty() -> None:
    spec = SubcircuitSpec(subcircuit_id=0, circuit=Circuit(1))
    assert spec.local_to_global == {}
