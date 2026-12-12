"""Regression tests for Round-7 QPU circuit cutting, JIT, Clifford+T, qLDPC, and adapters fixes."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import cirq
import numpy as np
import pytest

import openqml as oq
from openqml.errors import ConversionError, ValidationError
from openqml.interop.adapters.cirq import from_cirq, to_cirq
from openqml.interop.circuit_cutting import CircuitCutter
from openqml.interop.clifford_t import CliffordTCompiler
from openqml.interop.jit_compiler import QuantumJITCompiler
from openqml.interop.qasm_roundtrip import (
    canonicalize_circuit,
    transpile_to_basis,
    verify_cross_framework_roundtrip,
)
from openqml.interop.qldpc import BPOSDDecoder

# 1. Explicit single-wire cut between consecutive multi-qubit gates


def test_explicit_single_wire_cut_does_not_silently_sever_unrequested_wires() -> None:
    c = oq.Circuit(2).cx(0, 1).cx(0, 1)
    cutter = CircuitCutter()

    with pytest.raises(ValidationError, match="do not disconnect"):
        cutter.cut_wires(c, cut_wires=[(0, 1)])

    with pytest.raises(ValidationError, match="do not disconnect"):
        cutter.cut_wires(c, cut_wires=[0])

    # Cutting both shared wires explicitly succeeds and reconstructs accurately
    plan = cutter.cut_wires(c, cut_wires=[(0, 1), (1, 1)])
    assert len(plan.cut_wires) == 2
    res = cutter.execute_and_reconstruct(plan, "ZZ")
    assert res.expectation == pytest.approx(oq.expectation(c, "ZZ"), abs=1e-10)


def test_explicit_single_wire_cut_succeeds_when_it_disconnects_graph() -> None:
    c = oq.Circuit(3).h(0).cx(0, 1).cx(1, 2)
    cutter = CircuitCutter()
    plan = cutter.cut_wires(c, cut_wires=[(1, 2)])
    assert len(plan.cut_wires) == 1
    for obs in ("ZZZ", "XXX", "ZII", "IIZ"):
        res = cutter.execute_and_reconstruct(plan, obs)
        assert res.expectation == pytest.approx(oq.expectation(c, obs), abs=1e-10)


# 2. Automatic wire-cut bisection on circuits containing barriers


def test_auto_wire_cut_handles_full_width_barrier_and_reconstructs() -> None:
    c = oq.Circuit(4).h(0).cx(0, 1).cx(1, 2).barrier(0, 1, 2, 3).cx(2, 3)
    cutter = CircuitCutter()
    plan = cutter.cut_wires(c)
    assert plan.max_subcircuit_qubits < c.num_qubits
    assert len(plan.subcircuits) == 2

    for obs in ("ZZZZ", "XXXX", "ZIII", "IIIZ", "ZZII", "IIZZ"):
        rec = cutter.execute_and_reconstruct(plan, obs).expectation
        ref = oq.expectation(c, obs)
        assert rec == pytest.approx(ref, abs=1e-10)


def test_auto_wire_cut_rejects_circuit_with_only_one_non_barrier_op() -> None:
    c = oq.Circuit(2).h(0).barrier(0, 1)
    with pytest.raises(ValidationError, match="at least 2 operations"):
        CircuitCutter().cut_wires(c)


# 3. transpile_to_basis global phase preservation across Heron and u3 bases


@pytest.mark.parametrize("basis", [("rz", "sx", "x", "cx"), ("u3", "cx")])
def test_transpile_to_basis_preserves_exact_global_phase_numeric(
    basis: tuple[str, ...],
) -> None:
    rng = np.random.default_rng(12345)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    u1, _ = np.linalg.qr(a)
    b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u2, _ = np.linalg.qr(b)

    c = (
        oq.Circuit(2, global_phase=0.37)
        .h(0)
        .s(0)
        .sdg(1)
        .t(0)
        .tdg(1)
        .z(0)
        .y(1)
        .sx(0)
        .sxdg(1)
        .rx(0.7, 0)
        .ry(1.1, 1)
        .rz(0.9, 0)
        .p(0.6, 1)
        .u(0.5, 0.3, 1.2, 0)
        .unitary(u1, 1)
        .cx(0, 1)
        .unitary(u2, 0, 1)
    )
    transpiled = transpile_to_basis(c, basis=basis)
    err = float(np.linalg.norm(oq.statevector(c) - oq.statevector(transpiled)))
    assert err < 1e-10


@pytest.mark.parametrize("basis", [("rz", "sx", "x", "cx"), ("u3", "cx")])
def test_transpile_to_basis_preserves_exact_global_phase_symbolic(
    basis: tuple[str, ...],
) -> None:
    th, ph, la = oq.Parameter("th"), oq.Parameter("ph"), oq.Parameter("la")
    c = oq.Circuit(1, global_phase=0.25).p(th, 0).rz(ph, 0).rx(th, 0).ry(ph, 0).u(th, ph, la, 0)
    transpiled = transpile_to_basis(c, basis=basis)
    bindings = {"th": 0.41, "ph": 0.93, "la": 1.27}
    err = float(
        np.linalg.norm(oq.statevector(c.bind(bindings)) - oq.statevector(transpiled.bind(bindings)))
    )
    assert err < 1e-10


def test_transpile_to_basis_hst_preserves_exact_clifford_global_phase() -> None:
    c = (
        oq.Circuit(1, global_phase=0.5)
        .y(0)
        .rz(math.pi / 2.0, 0)
        .rx(math.pi / 2.0, 0)
        .ry(math.pi / 2.0, 0)
    )
    transpiled = transpile_to_basis(c, basis=("h", "s", "t", "cx"))
    err = float(np.linalg.norm(oq.statevector(c) - oq.statevector(transpiled)))
    assert err < 1e-10


# 4. verify_cross_framework_roundtrip on Clifford+T basis


def test_verify_cross_framework_roundtrip_clifford_t_default_succeeds() -> None:
    c = oq.Circuit(2).rx(0.7, 0).ry(1.23, 1).cx(0, 1)
    rep = verify_cross_framework_roundtrip(c, basis=("h", "s", "t", "cx"))
    assert rep.is_equivalent is True
    assert rep.process_fidelity > 0.999
    assert all(f > 0.999 for f in rep.dialect_fidelities.values())


def test_verify_cross_framework_roundtrip_respects_explicit_threshold_override() -> None:
    c = oq.Circuit(2).rx(0.7, 0).cx(0, 1)
    rep = verify_cross_framework_roundtrip(
        c,
        basis=("h", "s", "t", "cx"),
        fidelity_threshold=1.0,
    )
    assert rep.is_equivalent is False


@pytest.mark.parametrize(
    "runner,target,code",
    [
        (
            canonicalize_circuit,
            "openqml.interop.conversion.convert",
            "CANONICAL_QASM3_EXPORT_ERROR",
        ),
        (
            verify_cross_framework_roundtrip,
            "openqml.interop.universal_ir.UniversalConverter.from_ir",
            "ROUNDTRIP_CONVERSION_ERROR",
        ),
    ],
)
def test_roundtrip_wraps_backend_failure_as_conversion_diagnostic(
    monkeypatch, runner, target, code
):
    failure = RuntimeError("Backend failed during conversion")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(target, fail)
    with pytest.raises(ConversionError, match=str(failure)) as captured:
        runner(oq.Circuit(1).h(0))
    assert captured.value.diagnostics[0].code == code
    assert captured.value.__cause__ is failure


# 5. to_cirq symbolic global_phase


def test_to_cirq_symbolic_global_phase_valid_and_unitary_equivalent() -> None:
    theta = oq.Parameter("theta")
    c = oq.Circuit(2, global_phase=2.0 * theta + 0.3).h(0).cx(0, 1)
    qc = to_cirq(c)

    # str(qc) must not raise TypeError
    rendered = str(qc)
    assert isinstance(rendered, str) and len(rendered) > 0

    resolved = cirq.resolve_parameters(qc, {"theta": 0.65})
    sv_cirq = cirq.final_state_vector(resolved, dtype=np.complex128)
    sv_oq = oq.statevector(c.bind({"theta": 0.65}))
    assert float(np.linalg.norm(sv_cirq - sv_oq)) < 1e-12

    # Roundtrip back to OpenQML preserves exact symbolic statevector
    rt = from_cirq(qc)
    sv_rt = oq.statevector(rt.bind({"theta": 0.65}))
    assert float(np.linalg.norm(sv_rt - sv_oq)) < 1e-12


def test_to_cirq_numeric_global_phase_preserved() -> None:
    c = oq.Circuit(1, global_phase=0.85).h(0)
    qc = to_cirq(c)
    assert isinstance(str(qc), str) and len(str(qc)) > 0
    sv_cirq = cirq.final_state_vector(qc, dtype=np.complex128)
    sv_oq = oq.statevector(c)
    assert float(np.linalg.norm(sv_cirq - sv_oq)) < 1e-12


# 6. QuantumJITCompiler rejects control flow in code, allows keywords in comments/strings


def test_jit_compiler_allows_control_flow_keywords_in_comments_and_strings() -> None:
    qasm = """OPENQASM 3.0;
include "stdgates.inc";
// if else while for switch break continue should be ignored in line comments
/* block comment containing:
   if (c[0] == 1) { while (true) { for int i in [0:2] { break; continue; } } }
   switch (x) {}
*/
qubit[2] q;
h q[0];
cx q[0], q[1];
"""
    jit = QuantumJITCompiler()
    plan = jit.compile(qasm)
    sv = plan.run()
    ref = oq.statevector(oq.Circuit(2).h(0).cx(0, 1))
    assert float(np.linalg.norm(sv - ref)) < 1e-12


@pytest.mark.parametrize(
    "stmt",
    [
        "if (c[0] == 1) { x q[0]; }",
        "while (c[0] == 0) { x q[0]; }",
        "for int i in [0:1] { h q[0]; }",
        "switch (c) { default: { h q[0]; } }",
    ],
)
def test_jit_compiler_still_rejects_real_dynamic_control_flow(stmt: str) -> None:
    qasm = f"""OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
bit[1] c;
{stmt}
"""
    with pytest.raises(ConversionError):
        QuantumJITCompiler().compile(qasm)


# 7. BPOSDDecoder zero-syndrome handling with channel_probs > 0.5


def test_bposd_decoder_zero_syndrome_with_high_error_prob_runs_decoder() -> None:
    # Steane [[7,1,3]] parity-check matrix (all-ones [1]*7 is a valid codeword with zero syndrome)
    h_steane = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    decoder = BPOSDDecoder(h_steane)
    res_high = decoder.decode(np.zeros(3, dtype=int), channel_probs=np.full(7, 0.99))
    assert res_high.syndrome_satisfied is True
    assert np.array_equal(res_high.correction, np.ones(7, dtype=np.uint8))

    # Low error probability still uses the 0-iteration zero-syndrome fast path
    res_low = decoder.decode(np.zeros(3, dtype=int), channel_probs=np.full(7, 0.05))
    assert res_low.syndrome_satisfied is True
    assert res_low.iterations == 0
    assert np.array_equal(res_low.correction, np.zeros(7, dtype=np.uint8))


# 8. CliffordTCompiler global_phase preservation and thread-safe error bound


def test_clifford_t_compiler_preserves_global_phase_and_is_thread_safe() -> None:
    c = oq.Circuit(2, global_phase=1.2345).h(0).t(0).cx(0, 1)
    compiler = CliffordTCompiler()
    rep = compiler.compile(c)

    assert not hasattr(compiler, "_error_bound")
    assert float(rep.compiled_circuit.global_phase.evaluate({})) == pytest.approx(1.2345, abs=1e-12)
    assert float(np.linalg.norm(oq.statevector(c) - oq.statevector(rep.compiled_circuit))) < 1e-12

    # Concurrent 7-qubit compilations exercise the >6-qubit error_acc branch without shared state
    # races
    c_exact_7q = oq.Circuit(7, global_phase=0.5).h(0).cx(0, 1).cx(1, 2)
    c_approx_7q = oq.Circuit(7, global_phase=0.5).rx(0.7, 0).ry(1.1, 3).rz(0.9, 6).cx(0, 1)
    ref_exact_err = compiler.compile(c_exact_7q).approximation_error
    ref_approx_err = compiler.compile(c_approx_7q).approximation_error
    assert ref_exact_err == 0.0
    assert ref_approx_err > 0.0

    def _run(circ: oq.Circuit) -> float:
        return compiler.compile(circ).approximation_error

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run, c_exact_7q if i % 2 == 0 else c_approx_7q) for i in range(12)]
        results = [f.result() for f in futs]

    for i, err in enumerate(results):
        expected = ref_exact_err if i % 2 == 0 else ref_approx_err
        assert err == pytest.approx(expected, abs=1e-15)
    assert not hasattr(compiler, "_error_bound")
