"""Correctness, equivalence, and large-scale performance tests for program compilation."""

import math
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.interop import program_compilation as pc
from openqml.interop.program_compilation import ProgramConversion, compile_program


def _build_qiskit_benchmark_circuit(num_qubits: int, num_gates: int):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(num_qubits)
    for i in range(num_gates):
        q0 = i % num_qubits
        q1 = (i + 1) % num_qubits
        m = i % 5
        if m == 0:
            qc.h(q0)
        elif m == 1:
            qc.rx(0.1 * ((i % 10) + 1), q0)
        elif m == 2:
            qc.ry(0.2 * ((i % 10) + 1), q0)
        elif m == 3:
            qc.rz(0.3 * ((i % 10) + 1), q0)
        else:
            qc.cx(q0, q1)
    return qc


def _build_ir_benchmark_circuit(num_qubits: int, num_gates: int):
    builder = oq.CircuitBuilder(num_qubits)
    for i in range(num_gates):
        q0 = i % num_qubits
        q1 = (i + 1) % num_qubits
        m = i % 4
        if m == 0:
            builder.h(q0)
        elif m == 1:
            builder.rx(0.1 * ((i % 7) + 1), q0)
        elif m == 2:
            builder.rz(0.2 * ((i % 7) + 1), q0)
        else:
            builder.cx(q0, q1)
    return builder.build()


def test_strict_lazy_imports_subprocess():
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.interop; "
        "import openqml.interop.program_compilation; "
        "forbidden = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax', 'qiskit', 'openqasm3') "
        "if m in sys.modules]; "
        "assert not forbidden, f'Eagerly imported: {forbidden}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_fast_flat_export_unitary_equivalence_all_standard_gates():
    qiskit = pytest.importorskip("qiskit")
    from qiskit import qasm3
    from qiskit.circuit.library import GlobalPhaseGate, U1Gate, U2Gate, U3Gate
    from qiskit.quantum_info import Operator

    qc = qiskit.QuantumCircuit(3)
    qc.global_phase = 0.41
    qc.h(0)
    qc.x(1)
    qc.y(2)
    qc.z(0)
    qc.s(1)
    qc.sdg(2)
    qc.t(0)
    qc.tdg(1)
    qc.sx(2)
    qc.sxdg(0)
    qc.rx(0.37, 0)
    qc.ry(-0.82, 1)
    qc.rz(1.13, 2)
    qc.rz(0.0, 1)
    qc.p(0.61, 0)
    qc.append(U1Gate(0.29), [1])
    qc.append(U2Gate(0.17, -0.43), [2])
    qc.append(U3Gate(0.55, 0.21, -0.73), [0])
    qc.u(0.31, -0.62, 0.93, 1)
    qc.cx(0, 1)
    qc.cz(1, 2)
    qc.swap(0, 2)
    qc.rzz(0.47, 0, 1)
    qc.append(GlobalPhaseGate(0.19), [])

    exported = compile_program(qc, target="openqasm3")
    assert isinstance(exported, ProgramConversion)
    assert exported.route == "native_openqasm3"
    assert "scoped_global_phase" in exported.features
    assert exported.static_work > len(qc.data)

    # Verify both Qiskit's qasm3.loads and OpenQML's fast roundtrip match exact Operator.
    loaded_sdk = qasm3.loads(exported.value)
    roundtrip = compile_program(exported.value, source="openqasm3", target="qiskit")
    assert roundtrip.route == "native_qiskit"

    ref_op = Operator(qc).data
    assert np.allclose(Operator(loaded_sdk).data, ref_op, atol=1e-12)
    assert np.allclose(Operator(roundtrip.value).data, ref_op, atol=1e-12)


def test_fast_flat_export_symbolic_parameters_and_bindings():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit import Parameter
    from qiskit.quantum_info import Operator

    theta = Parameter("theta")
    phi = Parameter("phi")
    qc = qiskit.QuantumCircuit(2)
    qc.global_phase = theta
    qc.rx(theta, 0)
    qc.ry(phi, 1)
    qc.rz(theta, 0)
    qc.p(phi, 1)
    qc.rzz(theta, 0, 1)

    res_qasm = compile_program(qc, target="openqasm3")
    assert res_qasm.route == "native_openqasm3"
    assert "input float[64] phi;" in res_qasm.value
    assert "input float[64] theta;" in res_qasm.value

    roundtrip = compile_program(res_qasm.value, source="openqasm3", target="qiskit").value
    for t_val, p_val in ((-0.4, 0.7), (0.0, 0.0), (1.2, -0.9)):
        bound_ref = qc.assign_parameters({theta: t_val, phi: p_val})
        bound_rt = roundtrip.assign_parameters(
            {p: (t_val if p.name == "theta" else p_val) for p in roundtrip.parameters}
        )
        assert np.allclose(Operator(bound_ref).data, Operator(bound_rt).data, atol=1e-12)

    # Direct bindings through compile_program.
    bound_res = compile_program(qc, target="openqasm3", bindings={"theta": 0.5, "phi": -0.3})
    bound_rt = compile_program(bound_res.value, source="openqasm3", target="qiskit").value
    expected = qc.assign_parameters({theta: 0.5, phi: -0.3})
    assert np.allclose(Operator(bound_rt).data, Operator(expected).data, atol=1e-12)


def test_fast_flat_export_measurements_reset_and_barrier():
    qiskit = pytest.importorskip("qiskit")

    qc = qiskit.QuantumCircuit(3, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier(0, 1, 2)
    qc.reset(2)
    qc.measure(0, 0)
    qc.measure(1, 1)

    exported = compile_program(qc, target="openqasm3")
    assert "barrier q[0], q[1], q[2];" in exported.value
    assert "reset q[2];" in exported.value
    assert "c[0] = measure q[0];" in exported.value
    assert "c[1] = measure q[1];" in exported.value

    roundtrip = compile_program(exported.value, source="openqasm3", target="qiskit").value
    assert roundtrip.num_qubits == 3
    assert roundtrip.num_clbits == 2
    assert len(roundtrip.data) == len(qc.data)


def test_cache_isolation_and_mutable_source_safety():
    qiskit = pytest.importorskip("qiskit")

    qc = qiskit.QuantumCircuit(2)
    qc.h(0)
    res1 = compile_program(qc, target="openqasm3")
    # Mutating source Qiskit circuit must reflect in subsequent compile calls.
    qc.cx(0, 1)
    res2 = compile_program(qc, target="openqasm3")
    assert res1.value != res2.value
    assert "cx q[0], q[1];" in res2.value
    assert "cx q[0], q[1];" not in res1.value

    # Mutating a cached Qiskit output must not corrupt future cache hits.
    rt1 = compile_program(res2.value, source="openqasm3", target="qiskit").value
    n_orig = len(rt1.data)
    rt1.x(0)
    rt2 = compile_program(res2.value, source="openqasm3", target="qiskit").value
    assert len(rt2.data) == n_orig


def test_error_diagnostics_and_limits_preserved():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit import Gate

    qc = qiskit.QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)

    with pytest.raises(oq.ConversionError, match="PROGRAM_STRATEGY"):
        compile_program(qc, target="openqasm3", strategy="unknown")

    with pytest.raises(oq.ConversionError, match="PROGRAM_WORK_LIMIT"):
        compile_program(qc, target="openqasm3", max_operations=2)

    with pytest.raises(oq.ConversionError, match="PROGRAM_OUTPUT_LIMIT"):
        compile_program(qc, target="openqasm3", max_output_bytes=16)

    with pytest.raises(oq.ConversionError, match="PROGRAM_OUTPUT_LIMIT"):
        compile_program(qc, target="qiskit", max_output_bytes=16)

    qc_opaque = qiskit.QuantumCircuit(1)
    qc_opaque.append(Gate("opaque_custom", 1, []), [0])
    with pytest.raises(oq.ConversionError, match="OPAQUE_INSTRUCTION"):
        compile_program(qc_opaque, target="openqasm3")


def test_large_scale_1000q_roundtrip_and_scaling():
    pytest.importorskip("qiskit")

    qc_1000 = _build_qiskit_benchmark_circuit(1000, 5000)

    t0 = time.perf_counter()
    res_qasm = compile_program(
        qc_1000,
        target="openqasm3",
        max_operations=200_000,
        max_output_bytes=20_000_000,
    )
    t_export = time.perf_counter() - t0
    assert res_qasm.route == "native_openqasm3"
    assert res_qasm.static_work == 17000
    assert "qubit[1000] q;" in res_qasm.value
    assert t_export < 2.0

    t0 = time.perf_counter()
    res_qk = compile_program(
        qc_1000,
        target="qiskit",
        max_operations=200_000,
        max_output_bytes=20_000_000,
    )
    t_qk = time.perf_counter() - t0
    assert res_qk.route == "native_qiskit"
    assert res_qk.static_work == 17000
    assert res_qk.value.num_qubits == 1000
    assert len(res_qk.value.data) == 5000
    assert t_qk < 2.0

    # Roundtrip OpenQASM 3 -> Qiskit on 1,000q / 5,000g circuit.
    pc._COMPILATION_CACHE.clear()
    t0 = time.perf_counter()
    rt = compile_program(
        res_qasm.value,
        source="openqasm3",
        target="qiskit",
        max_operations=200_000,
        max_source_bytes=20_000_000,
        max_output_bytes=20_000_000,
    )
    t_import_cold = time.perf_counter() - t0
    assert rt.route == "native_qiskit"
    assert rt.value.num_qubits == 1000
    assert len(rt.value.data) == 5000
    assert math.isfinite(float(rt.value.global_phase))
    assert t_import_cold < 2.0


def test_large_scale_10000q_linear_scaling():
    pytest.importorskip("qiskit")

    qc_10k = _build_qiskit_benchmark_circuit(10_000, 20_000)

    times = []
    res = None
    for _ in range(3):
        t0 = time.perf_counter()
        res = compile_program(
            qc_10k,
            target="openqasm3",
            max_operations=200_000,
            max_output_bytes=20_000_000,
        )
        times.append(time.perf_counter() - t0)
    assert res.route == "native_openqasm3"
    assert res.static_work == 68000
    assert "qubit[10000] q;" in res.value
    assert statistics.median(times) < 2.0


def test_ir_compilation_caching_1000q():
    ir_circuit = _build_ir_benchmark_circuit(1000, 20_000)
    pc._IR_COMPILATION_CACHE.clear()

    t0 = time.perf_counter()
    cold = compile_program(
        ir_circuit,
        target="openqasm3",
        max_operations=200_000,
        max_output_bytes=20_000_000,
    )
    t_cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    warm = compile_program(
        ir_circuit,
        target="openqasm3",
        max_operations=200_000,
        max_output_bytes=20_000_000,
    )
    t_warm = time.perf_counter() - t0

    assert cold.route == "circuit_ir"
    assert warm.value == cold.value
    assert warm.static_work == 20_000
    assert t_warm < t_cold
    assert t_warm < 0.01
