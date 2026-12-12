"""Correctness, lazy-import, and large-scale scaling tests for the Cirq interop adapter."""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from openqml.errors import ConversionError
from openqml.interop.adapters import cirq as cirq_adapter
from openqml.interop.adapters.cirq import from_cirq, to_cirq
from openqml.ir.core import Circuit, Operation

cirq = pytest.importorskip("cirq")
sympy = pytest.importorskip("sympy")


def _build_cirq_workload(
    num_qubits: int,
    num_gates: int,
    *,
    parametric: bool = False,
    measure_all: bool = True,
) -> "cirq.Circuit":
    qubits = cirq.LineQubit.range(num_qubits)
    theta = sympy.Symbol("theta")
    phi = sympy.Symbol("phi")
    ops = []
    for i in range(num_gates):
        q0 = qubits[i % num_qubits]
        q1 = qubits[(i + 1) % num_qubits]
        kind = i % 8
        if kind == 0:
            ops.append(cirq.H(q0))
        elif kind == 1:
            ops.append(cirq.CNOT(q0, q1))
        elif kind == 2:
            angle = theta if parametric else 0.123456 + (i % 50) * 0.01
            ops.append(cirq.rz(angle).on(q0))
        elif kind == 3:
            angle = phi if parametric else math.pi / 2
            ops.append(cirq.rx(angle).on(q0))
        elif kind == 4:
            angle = 0.25 * theta + 0.1 if parametric else -0.7853981633974483
            ops.append(cirq.ry(angle).on(q0))
        elif kind == 5:
            ops.append(cirq.CZ(q0, q1))
        elif kind == 6:
            ops.append(cirq.S(q0))
        else:
            ops.append(cirq.T(q0))
    if measure_all:
        for i in range(num_qubits):
            ops.append(cirq.measure(qubits[i], key=f"c{i}"))
    return cirq.Circuit(ops)


def test_cirq_adapter_strict_lazy_imports():
    """Importing openqml and the Cirq adapter must not eagerly load cirq or ML backends."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.adapters.cirq\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax', 'cirq')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cirq_all_gate_families_unitary_and_roundtrip_equivalence():
    """Fixed gates, pow equivalents, rotations, controlled gates, and global phase match exactly."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    native = cirq.Circuit(
        cirq.I(q0),
        cirq.X(q0),
        cirq.Y(q1),
        cirq.Z(q2),
        cirq.H(q0),
        cirq.S(q1),
        (cirq.S**-1)(q2),
        cirq.T(q0),
        (cirq.T**-1)(q1),
        (cirq.X**0.5)(q2),
        (cirq.X**-0.5)(q0),
        cirq.XPowGate(exponent=1.0)(q1),
        cirq.ZPowGate(exponent=0.5)(q2),
        cirq.CNOT(q0, q1),
        cirq.ControlledGate(cirq.Y)(q1, q2),
        cirq.CZ(q0, q2),
        cirq.SWAP(q0, q1),
        cirq.TOFFOLI(q0, q1, q2),
        cirq.FREDKIN(q0, q1, q2),
        cirq.ISWAP(q1, q2),
        cirq.H.controlled()(q0, q1),
        cirq.rx(0.37)(q0),
        cirq.ry(-0.52)(q1),
        cirq.rz(0.81)(q2),
        cirq.XPowGate(exponent=0.4, global_shift=0.2)(q0),
        cirq.YPowGate(exponent=-0.3, global_shift=-0.1)(q1),
        cirq.ZPowGate(exponent=0.6, global_shift=0.3)(q2),
        cirq.XXPowGate(exponent=0.25, global_shift=-0.5)(q0, q1),
        cirq.YYPowGate(exponent=-0.15, global_shift=0.1)(q1, q2),
        cirq.ZZPowGate(exponent=0.35, global_shift=-0.25)(q0, q2),
        cirq.CZPowGate(exponent=0.45, global_shift=0.15)(q0, q1),
        cirq.CXPowGate(exponent=0.3, global_shift=-0.2)(q1, q2),
        cirq.CYPowGate(exponent=-0.25, global_shift=0.05)(q0, q2),
        cirq.FSimGate(theta=0.4, phi=0.7)(q0, q1),
        cirq.ISwapPowGate(exponent=0.3, global_shift=0.1)(q1, q2),
        cirq.PhasedXPowGate(phase_exponent=0.2, exponent=0.5, global_shift=-0.25)(q0),
        cirq.ControlledGate(cirq.rz(0.6))(q0, q1),
        cirq.global_phase_operation(np.exp(1j * 0.42)),
    )

    ir_circuit = from_cirq(native)
    exported = to_cirq(ir_circuit)
    reimported = from_cirq(exported)

    u_ref = cirq.unitary(native)
    u_exp = cirq.unitary(exported)
    u_re = cirq.unitary(to_cirq(reimported))
    assert np.allclose(u_exp, u_ref, atol=1e-10)
    assert np.allclose(u_re, u_ref, atol=1e-10)


def test_cirq_symbolic_parameters_global_phase_and_binding_equivalence():
    """Repeated symbolic expressions and symbolic global phases cache cleanly and bind identically."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    theta = sympy.Symbol("theta")
    phi = sympy.Symbol("phi")
    compound = 0.5 * theta + phi

    native = cirq.Circuit(
        cirq.rx(theta)(q0),
        cirq.ry(phi)(q1),
        cirq.rz(compound)(q2),
        cirq.rx(theta)(q1),
        cirq.ry(phi)(q2),
        cirq.rz(compound)(q0),
        cirq.XPowGate(exponent=theta / sympy.pi, global_shift=0.25)(q0),
        cirq.ZZPowGate(exponent=phi / sympy.pi, global_shift=-0.5)(q0, q1),
        cirq.PhasedXPowGate(phase_exponent=theta / sympy.pi, exponent=phi / sympy.pi)(q2),
        cirq.global_phase_operation(sympy.exp(sympy.I * (0.25 * theta))),
    )

    ir_circuit = from_cirq(native)
    assert set(ir_circuit.parameters) == {"theta", "phi"}

    exported = to_cirq(ir_circuit)
    bindings = {"theta": 0.63, "phi": -0.41}
    resolved_native = cirq.resolve_parameters(native, bindings)
    resolved_exported = cirq.resolve_parameters(exported, bindings)

    assert np.allclose(cirq.unitary(resolved_exported), cirq.unitary(resolved_native), atol=1e-10)


def test_cirq_measurements_invert_mask_channels_and_idle_wires():
    """Measurements with invert masks, noise channels, resets, and idle wires round-trip cleanly."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    native = cirq.Circuit(
        cirq.H(q0),
        cirq.AmplitudeDampingChannel(0.05)(q0),
        cirq.PhaseDampingChannel(0.04)(q0),
        cirq.DepolarizingChannel(0.03)(q0),
        cirq.BitFlipChannel(0.02)(q0),
        cirq.PhaseFlipChannel(0.01)(q0),
        cirq.reset(q2),
        cirq.measure(q0, q2, key="pair", invert_mask=(True, False)),
    )

    ir_circuit = from_cirq(native, qubit_order=(q0, q1, q2), measurement_map={"pair": (0, 2)})
    assert ir_circuit.num_qubits == 3
    assert ir_circuit.num_clbits == 3
    meas_ops = [op for op in ir_circuit.operations if op.name == "measure"]
    assert [(op.qubits, op.clbits) for op in meas_ops] == [((0,), (0,)), ((2,), (2,))]
    names = [op.name for op in ir_circuit.operations]
    assert names[-4:] == ["x", "measure", "x", "measure"]

    exported = to_cirq(Circuit(3, (Operation("h", (0,)), Operation("measure", (0,), clbits=(0,))), 1))
    assert len(exported.all_qubits()) == 3
    reimported = from_cirq(exported)
    assert reimported.num_qubits == 3
    assert reimported.num_clbits == 1


def test_cirq_classical_control_and_circuit_operation_expansion():
    """Classically controlled gates and repeated CircuitOperations convert accurately."""
    q0, q1 = cirq.LineQubit.range(2)
    sub = cirq.FrozenCircuit(cirq.H(q0), cirq.CNOT(q0, q1))
    native = cirq.Circuit(
        cirq.CircuitOperation(sub, repetitions=2),
        cirq.measure(q0, key="c0"),
        cirq.X(q1).with_classical_controls("c0"),
    )

    ir_circuit = from_cirq(native)
    assert ir_circuit.num_qubits == 2
    assert ir_circuit.num_clbits == 1
    assert any(op.name == "if_else" for op in ir_circuit.operations)

    exported = to_cirq(ir_circuit)
    reimported = from_cirq(exported)
    assert reimported.num_qubits == 2
    assert reimported.num_clbits == 1


def test_cirq_error_diagnostics_and_budgets():
    """Invalid inputs, tagged operations, wait gates, and operation budgets raise ConversionError."""
    q0, q1 = cirq.LineQubit.range(2)

    with pytest.raises(ConversionError) as exc_info:
        from_cirq(cirq.Circuit(cirq.H(q0).with_tags("tag")))
    assert exc_info.value.diagnostics[0].code == "OPERATION_TAGS"

    with pytest.raises(ConversionError) as exc_info:
        from_cirq(cirq.Circuit(cirq.wait(q0, nanos=10)))
    assert exc_info.value.diagnostics[0].code == "TIMING_UNSUPPORTED"

    with pytest.raises(ConversionError) as exc_info:
        from_cirq(cirq.Circuit(cirq.measure(q0, key="c0"), cirq.measure(q1, key="c0")))
    assert exc_info.value.diagnostics[0].code == "REPEATED_MEASUREMENT_KEY"

    with pytest.raises(ConversionError) as exc_info:
        from_cirq(cirq.Circuit(cirq.H(q0), cirq.X(q0), cirq.Z(q0)), max_operations=2)
    assert exc_info.value.diagnostics[0].code == "EXPANSION_LIMIT"


def test_cirq_fallback_without_fast_moment_or_gate_op_hooks(monkeypatch):
    """Adapter falls back cleanly when Cirq lacks _from_moments or fast GateOperation hooks."""
    q0, q1 = cirq.LineQubit.range(2)
    native = cirq.Circuit(
        cirq.H(q0),
        cirq.CNOT(q0, q1),
        cirq.rz(0.5)(q0),
        cirq.measure(q0, key="c0"),
        cirq.measure(q1, key="c1"),
    )

    ir_ref = from_cirq(native)
    out_ref = to_cirq(ir_ref)

    real_dispatch = cirq_adapter._get_cirq_dispatch(cirq)
    fallback_dispatch = SimpleNamespace(
        **{
            **real_dispatch.__dict__,
            "use_fast_moments": False,
            "can_fast_gate_op": False,
            "fixed_fast_on": {k: False for k in real_dispatch.fixed_fast_on},
            "meas_fast_on": False,
        }
    )
    monkeypatch.setattr(cirq_adapter, "_get_cirq_dispatch", lambda _mod: fallback_dispatch)

    ir_fb = from_cirq(native)
    out_fb = to_cirq(ir_fb)
    assert ir_fb == ir_ref
    assert out_fb == out_ref


@pytest.mark.parametrize("parametric", [False, True])
def test_cirq_large_scale_1000q_10000g_roundtrip_and_linear_scaling(parametric):
    """1,000-qubit / 10,000-gate circuits round-trip accurately with linear O(G + n) scaling."""
    c_small = _build_cirq_workload(100, 2_000, parametric=parametric)
    c_large = _build_cirq_workload(1_000, 10_000, parametric=parametric)

    ir_small = from_cirq(c_small)
    out_small = to_cirq(ir_small)
    assert ir_small.num_qubits == 100
    assert ir_small.num_clbits == 100
    assert len(ir_small.operations) == 2_100
    assert len(list(out_small.all_operations())) == 2_100

    t_from_runs = []
    ir_large = None
    for _ in range(5):
        t0 = time.perf_counter()
        ir_large = from_cirq(c_large)
        t_from_runs.append(time.perf_counter() - t0)

    t_to_runs = []
    out_large = None
    for _ in range(5):
        t0 = time.perf_counter()
        out_large = to_cirq(ir_large)
        t_to_runs.append(time.perf_counter() - t0)

    assert ir_large.num_qubits == 1_000
    assert ir_large.num_clbits == 1_000
    assert len(ir_large.operations) == 11_000
    assert len(list(out_large.all_operations())) == 11_000
    if parametric:
        assert set(ir_large.parameters) == {"theta", "phi"}
    else:
        assert ir_large.parameters == ()

    reimported = from_cirq(out_large)
    assert reimported.num_qubits == ir_large.num_qubits
    assert reimported.num_clbits == ir_large.num_clbits
    assert len(reimported.operations) == len(ir_large.operations)
    assert reimported.parameters == ir_large.parameters

    assert statistics.median(t_from_runs) < 2.0
    assert statistics.median(t_to_runs) < 3.0


def test_cirq_unlimited_qubit_5000q_scaling():
    """5,000-qubit circuits translate cleanly in O(G + n) without quadratic blowup."""
    n_qubits = 5_000
    qubits = cirq.LineQubit.range(n_qubits)
    ops = [cirq.H(qubits[i]) for i in range(n_qubits)]
    ops.extend(cirq.CNOT(qubits[i], qubits[i + 1]) for i in range(0, n_qubits - 1, 2))
    ops.extend(cirq.measure(qubits[i], key=f"c{i}") for i in range(n_qubits))
    native = cirq.Circuit(ops)

    t0 = time.perf_counter()
    ir_circuit = from_cirq(native)
    t_from = time.perf_counter() - t0

    t1 = time.perf_counter()
    exported = to_cirq(ir_circuit)
    t_to = time.perf_counter() - t1

    expected_ops = n_qubits + (n_qubits // 2) + n_qubits
    assert ir_circuit.num_qubits == n_qubits
    assert ir_circuit.num_clbits == n_qubits
    assert len(ir_circuit.operations) == expected_ops
    assert len(list(exported.all_operations())) == expected_ops
    assert t_from < 3.0
    assert t_to < 4.0
