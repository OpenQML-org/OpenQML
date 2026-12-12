"""Correctness, lazy-import, and performance tests for the OpenQASM 2/3 adapter."""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
import time

import pytest

from openqml.errors import ConversionError
from openqml.interop.adapters.openqasm import _angle, _emit_qasm, _format_angle, from_openqasm, to_openqasm
from openqml.ir.core import Circuit
from openqml.ir.parameters import Parameter, expression


def _build_large_qasm(num_qubits: int, num_gates: int, *, version: int = 3, parameterized: bool = False) -> str:
    lines = [
        f"OPENQASM {version}.0;",
        'include "stdgates.inc";' if version == 3 else 'include "qelib1.inc";',
    ]
    if version == 3 and parameterized:
        lines.append("input float[64] theta;")
        lines.append("input float[64] phi;")
    lines.append(f"qubit[{num_qubits}] q;" if version == 3 else f"qreg q[{num_qubits}];")
    lines.append(f"bit[{num_qubits}] c;" if version == 3 else f"creg c[{num_qubits}];")
    for i in range(num_gates):
        q0 = i % num_qubits
        q1 = (i + 1) % num_qubits
        kind = i % 8
        if kind == 0:
            lines.append(f"h q[{q0}];")
        elif kind == 1:
            lines.append(f"cx q[{q0}], q[{q1}];")
        elif kind == 2:
            if parameterized and version == 3:
                lines.append(f"rz(theta) q[{q0}];")
            else:
                lines.append(f"rz({0.123456 + (i % 100) * 0.01:.6f}) q[{q0}];")
        elif kind == 3:
            lines.append(f"rx(pi/2) q[{q0}];")
        elif kind == 4:
            if parameterized and version == 3:
                lines.append(f"ry((0.5 * phi) + 0.1) q[{q0}];")
            else:
                lines.append(f"ry(-0.7853981633974483) q[{q0}];")
        elif kind == 5:
            lines.append(f"x q[{q0}];")
        elif kind == 6:
            lines.append(f"s q[{q0}];")
        else:
            lines.append(f"t q[{q0}];")
    for q in range(num_qubits):
        if version == 3:
            lines.append(f"c[{q}] = measure q[{q}];")
        else:
            lines.append(f"measure q[{q}] -> c[{q}];")
    return "\n".join(lines) + "\n"


def test_openqasm_adapter_lazy_imports():
    """Importing openqml and the OpenQASM adapter must not eagerly load ML backends."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.adapters.openqasm\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_angle_fast_paths_and_constants():
    """Numeric literals, pi/tau/euler multiples, symbols, and compound expressions match exactly."""
    symbols = {"theta", "phi"}
    assert _angle("0", symbols, "test") == expression(0.0)
    assert _angle("-0.7853981633974483", symbols, "test") == expression(-0.7853981633974483)
    assert _angle("pi/2", symbols, "test") == expression(math.pi / 2)
    assert _angle("-pi/4", symbols, "test") == expression(-math.pi / 4)
    assert _angle("3*pi/4", symbols, "test") == expression((3.0 * math.pi) / 4.0)
    assert _angle("-2*tau/3", symbols, "test") == expression((-2.0 * math.tau) / 3.0)
    assert _angle("euler/2", symbols, "test") == expression(math.e / 2.0)
    assert _angle("theta", symbols, "test") == expression(Parameter("theta"))
    compound = _angle("sin(theta) + (0.5 * phi) - 0.1", symbols, "test")
    expected = expression(Parameter("theta")).sin() + (0.5 * expression(Parameter("phi"))) - 0.1
    assert compound == expected


def test_format_angle_fast_paths():
    """Angle serialization preserves exact formatting for constants, linear, and nonlinear forms."""
    assert _format_angle(expression(0.0)) == "0.0"
    assert _format_angle(expression(-0.5)) == "(-0.5)"
    theta = expression(Parameter("theta"))
    assert _format_angle(theta) == "(1.0*theta)"
    assert _format_angle(0.25 + 0.5 * theta) == "(0.25 + (0.5*theta))"
    assert _format_angle(theta.sin()) == "sin((1.0*theta))"


@pytest.mark.parametrize("version", [2, 3])
def test_qasm_roundtrip_standard_gates_comments_and_broadcasts(version):
    """Standard gates, comments, broadcasts, barriers, resets, and measurements round-trip."""
    if version == 2:
        source = """OPENQASM 2.0;
include "qelib1.inc";
// Leading comment
/* Multi-line
   comment */
qreg q[4];
creg c[4];
h q[0];
x q[1];
y q[2];
z q[3];
s q[0];
sdg q[1];
t q[2];
tdg q[3];
rx(pi/2) q[0];
ry(-pi/4) q[1];
rz(0.123456) q[2];
u1(2*pi) q[3];
cx q[0], q[1];
cz q[1], q[2];
cy q[2], q[3];
ccx q[0], q[1], q[2];
h q;
barrier q[0], q[1];
reset q[3];
measure q -> c;
"""
    else:
        source = """OPENQASM 3.0;
include "stdgates.inc";
// Leading comment
/* Multi-line
   comment */
input float[64] theta;
input float[64] phi;
qubit[4] q;
bit[4] c;
gphase(pi/8);
h q[0];
rx(theta) q[0];
ry((0.5 * phi) + 0.1) q[1];
rz(sin(theta) + cos(phi)) q[2];
u(0.1, -0.2, 0.3) q[0];
U(theta, phi, pi/4) q[1];
cx q[0], q[1];
cp(theta + phi) q[1], q[2];
barrier;
reset q[3];
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
c[3] = measure q[3];
"""
    circuit = from_openqasm(source, expected_version=version)
    emitted = to_openqasm(circuit, version=version)
    reparsed = from_openqasm(emitted, expected_version=version)
    if version == 2:
        assert reparsed == circuit
    else:
        assert reparsed.num_qubits == circuit.num_qubits
        assert reparsed.num_clbits == circuit.num_clbits
        assert reparsed.parameters == circuit.parameters
        assert reparsed.global_phase == circuit.global_phase
        assert to_openqasm(reparsed, version=version) == emitted


def test_qasm3_control_flow_and_typed_storage_roundtrip():
    """OpenQASM 3.0 while loops, if/else, switch/case, and typed registers round-trip cleanly."""
    source = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
uint[2] i = 0;
bool flag = false;
while (i < 2) {
    x q[i];
    i += 1;
}
c = measure q;
if (c[0] == true && c[1] == false) {
    h q[0];
    flag = true;
} else {
    z q[1];
}
switch (c) {
    case 0 {
        x q[0];
    }
    case 1, 2 {
        y q[1];
    }
    default {
        h q[1];
    }
}
"""
    circuit = from_openqasm(source, expected_version=3)
    emitted = to_openqasm(circuit, version=3)
    reparsed = from_openqasm(emitted, expected_version=3)
    assert reparsed == circuit


def test_to_openqasm_decomposes_non_qasm_basis_gates():
    """Circuits containing gates outside QASM_BASIS (swap, sx, rzz) decompose before emission."""
    circuit = Circuit(2).sx(0).swap(0, 1).rzz(0.4, 0, 1)
    qasm3 = to_openqasm(circuit, version=3)
    reparsed = from_openqasm(qasm3, expected_version=3)
    assert reparsed.num_qubits == 2
    assert len(reparsed.operations) > 0


@pytest.mark.parametrize(
    ("source", "expected_code"),
    [
        ("OPENQASM 3.0; qubit[1] q; rx(01) q[0];", "ANGLE_EXPRESSION"),
        ("OPENQASM 3.0; qubit[1] q; rx(1e999) q[0];", "ANGLE_EXPRESSION"),
        ("OPENQASM 3.0; qubit[1] q; rx(1/0) q[0];", "ANGLE_EXPRESSION"),
        ("OPENQASM 3.0; qubit[1] q; rx(pi/0) q[0];", "ANGLE_EXPRESSION"),
        ("OPENQASM 3.0; qubit[1] q; h q[5];", "REGISTER_BOUNDS"),
        ("OPENQASM 3.0; qubit[1] q; cx q[0], q[0];", "INVALID_OPERATION"),
        ("OPENQASM 2.0; qreg q[1]; u3(0.1, 0.2, 0.3) q[0];", "QASM2_U_PHASE_CONVENTION"),
        ("OPENQASM 3.0; qubit[1] q; /* unterminated", "SYNTAX"),
        ('OPENQASM 3.0; include "unterminated; qubit[1] q;', "SYNTAX"),
        ("OPENQASM 3.0; qubit[1] q; h q[0]", "SYNTAX"),
        ("OPENQASM 3.0; qubit[1] q; h q[0]];", "SYNTAX"),
        ("OPENQASM 3.0; input float[64] unused; qubit[1] q; h q[0];", "UNUSED_INPUT_DECLARATION"),
    ],
)
def test_openqasm_error_diagnostics(source, expected_code):
    """Malformed, out-of-bounds, and invalid QASM inputs preserve exact diagnostic codes."""
    with pytest.raises(ConversionError) as exc_info:
        from_openqasm(source)
    assert exc_info.value.diagnostics[0].code == expected_code


@pytest.mark.parametrize(
    ("num_qubits", "num_gates", "version", "parameterized"),
    [
        (20, 2_000, 2, False),
        (20, 2_000, 3, False),
        (50, 10_000, 3, False),
        (50, 10_000, 3, True),
    ],
)
def test_large_circuit_roundtrip_and_performance(num_qubits, num_gates, version, parameterized):
    """Large 20q-50q circuits (2k-10k gates) round-trip identically within tight time budgets."""
    source = _build_large_qasm(num_qubits, num_gates, version=version, parameterized=parameterized)

    parse_times = []
    circuit = None
    for _ in range(3):
        t0 = time.perf_counter()
        circuit = from_openqasm(source, expected_version=version)
        parse_times.append(time.perf_counter() - t0)

    assert circuit is not None
    assert circuit.num_qubits == num_qubits
    assert circuit.num_clbits == num_qubits
    assert len(circuit.operations) == num_gates + num_qubits

    emit_times = []
    emitted = ""
    for _ in range(3):
        t0 = time.perf_counter()
        emitted = to_openqasm(circuit, version=version)
        emit_times.append(time.perf_counter() - t0)

    raw_emit = _emit_qasm(
        circuit, version, max_output_statements=100_000, max_output_bytes=2_000_000
    )
    assert emitted == raw_emit
    assert from_openqasm(emitted, expected_version=version) == circuit

    median_parse_s = statistics.median(parse_times)
    median_emit_s = statistics.median(emit_times)
    assert median_parse_s < 1.0, f"Parse too slow: {median_parse_s:.3f}s"
    assert median_emit_s < 1.0, f"Emit too slow: {median_emit_s:.3f}s"
