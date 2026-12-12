"""Correctness, scaling, and performance tests for OpenQML IR semantic analysis."""

import hashlib
import statistics
import subprocess
import sys
import time

import pytest

from openqml.errors import ResourceError
from openqml.interop.semantics import (
    _compact_pair_fast,
    _count_operations,
    _fingerprint,
    prove_equivalence,
    semantic_coverage,
)
from openqml.ir._structure import compact_pair as reference_compact_pair
from openqml.ir.core import Circuit, ClassicalCondition, Operation
from openqml.ir.parameters import Expression, Parameter


def _build_structural_circuit(n_qubits: int, n_gates: int) -> Circuit:
    angle = Expression((), 0.125)
    ops = []
    for i in range(n_gates):
        q = i % n_qubits
        rem = i % 3
        if rem == 0:
            ops.append(Operation("h", (q,)))
        elif rem == 1:
            ops.append(Operation("rz", (q,), (angle,)))
        else:
            ops.append(Operation("cx", (q, (q + 1) % n_qubits)))
    return Circuit(n_qubits, tuple(ops))


def _build_phase_pair(n_qubits: int, n_gates: int) -> tuple[Circuit, Circuit]:
    theta = Expression((("theta", 1.0),), 0.0)
    quarter = Expression((), 0.25)
    ops1, ops2 = [], []
    for i in range(n_gates // 2):
        q0 = (2 * i) % n_qubits
        q1 = (q0 + 1) % n_qubits
        ops1.append(Operation("rz", (q0,), (theta,)))
        ops1.append(Operation("rzz", (q0, q1), (quarter,)))
        ops2.append(Operation("rzz", (q0, q1), (quarter,)))
        ops2.append(Operation("rz", (q0,), (theta,)))
    return Circuit(n_qubits, tuple(ops1)), Circuit(n_qubits, tuple(ops2))


def _build_word_pair(n_qubits: int, n_gates: int) -> tuple[Circuit, Circuit]:
    theta = Expression((("theta", 1.0),), 0.0)
    ops1, ops2 = [], []
    for i in range(n_gates // 4):
        q0 = (2 * i) % n_qubits
        q1 = (q0 + 1) % n_qubits
        ops1.append(Operation("h", (q0,)))
        ops1.append(Operation("cx", (q0, q1)))
        ops1.append(Operation("rx", (q0,), (theta,)))
        ops1.append(Operation("h", (q1,)))
        ops2.append(Operation("h", (q0,)))
        ops2.append(Operation("cx", (q0, q1)))
        ops2.append(Operation("h", (q1,)))
        ops2.append(Operation("h", (q0,)))
        ops2.append(Operation("rz", (q0,), (theta,)))
        ops2.append(Operation("h", (q0,)))
    return Circuit(n_qubits, tuple(ops1)), Circuit(n_qubits, tuple(ops2))


def _build_instrument_pair(n_qubits: int, n_gates: int) -> tuple[Circuit, Circuit]:
    half = Expression((), 0.5)
    ops1, ops2 = [], []
    n_blocks = 10
    per_block = max(2, (n_gates // n_blocks) // 2)
    for b in range(n_blocks):
        for i in range(per_block):
            q0 = (2 * (b * per_block + i)) % n_qubits
            q1 = (q0 + 1) % n_qubits
            ops1.append(Operation("h", (q0,)))
            ops1.append(Operation("rz", (q1,), (half,)))
            ops2.append(Operation("rz", (q1,), (half,)))
            ops2.append(Operation("h", (q0,)))
        m_q = b % n_qubits
        ops1.append(Operation("measure", (m_q,), clbits=(m_q,)))
        ops2.append(Operation("measure", (m_q,), clbits=(m_q,)))
    return (
        Circuit(n_qubits, tuple(ops1), n_qubits),
        Circuit(n_qubits, tuple(ops2), n_qubits),
    )


def _build_control_pair(n_qubits: int, n_gates: int) -> tuple[Circuit, Circuit]:
    body_ops = []
    for i in range(n_gates // 2):
        q = i % n_qubits
        body_ops.append(Operation("x", (q,)))
        body_ops.append(Operation("measure", (q,), clbits=(q,)))
    body1 = Circuit(n_qubits, tuple(body_ops), n_qubits)
    body2 = Circuit(n_qubits, (Operation("id", (0,)), *body_ops), n_qubits)
    cond = ClassicalCondition((0,), 1)
    c1 = Circuit(n_qubits, (Operation("while_loop", (), condition=cond, blocks=(body1,)),), n_qubits)
    c2 = Circuit(n_qubits, (Operation("while_loop", (), condition=cond, blocks=(body2,)),), n_qubits)
    return c1, c2


def test_strict_lazy_imports_subprocess():
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.semantics\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_fingerprint_matches_to_json_sha256_across_ir_features():
    theta = Parameter("theta")
    body = Circuit(2, num_clbits=2).h(0).measure(0, 0).rx(theta, 1)
    circuits = [
        Circuit(4).h(0).cx(0, 1).rz(theta * 0.5, 2).with_global_phase(0.25),
        Circuit(1).unitary(((0, 1), (1, 0)), 0),
        Circuit(1).amplitude_damping(0.2, 0),
        Circuit(2, num_clbits=2)
        .h(0)
        .measure(0, 0)
        .if_else(ClassicalCondition((0,), 1), Circuit(2).x(1), Circuit(2).z(1)),
        Circuit(2, num_clbits=2).classical_set(0, 1).while_loop(ClassicalCondition((0,), 1), body),
        _build_structural_circuit(200, 1000),
    ]
    for circuit in circuits:
        expected = hashlib.sha256(circuit.to_json(indent=None).encode()).hexdigest()
        assert _fingerprint(circuit) == expected


def test_fingerprint_fallback_on_oversized_circuit():
    ops = tuple(Operation("h", (i % 5000,)) for i in range(20_000))
    c1 = Circuit(5000, ops)
    c2 = Circuit(5000, ops)
    fp1 = _fingerprint(c1)
    fp2 = _fingerprint(c2)
    assert len(fp1) == 64
    assert fp1 == fp2
    c3 = Circuit(5000, ops[:-1] + (Operation("x", (0,)),))
    assert _fingerprint(c3) != fp1


def test_compact_pair_fast_matches_reference():
    theta = Parameter("theta")
    cases = [
        _build_phase_pair(100, 200),
        (
            Circuit(5000).rzz(theta * 0.5, 17, 4983).barrier().x(17),
            Circuit(5000).cx(17, 4983).rz(theta * 0.5, 4983).cx(17, 4983).x(17),
        ),
        (
            Circuit(6, num_clbits=6)
            .h(5)
            .measure(5, 4)
            .if_else(ClassicalCondition((4,), 1), Circuit(6).x(2), Circuit(6).z(2)),
            Circuit(6, num_clbits=6)
            .h(5)
            .measure(5, 4)
            .if_else(ClassicalCondition((4,), 1), Circuit(6).x(2), Circuit(6).z(2)),
        ),
    ]
    for src, tgt in cases:
        ref_work = [0]
        fast_work = [0]
        ref_s, ref_t = reference_compact_pair(src, tgt, lambda w: ref_work.__setitem__(0, ref_work[0] + w))
        fast_s, fast_t = _compact_pair_fast(src, tgt, lambda w: fast_work.__setitem__(0, fast_work[0] + w))
        assert fast_s == ref_s
        assert fast_t == ref_t
        assert fast_work[0] == ref_work[0]


def test_count_operations_matches_walk_operations():
    body = Circuit(3, num_clbits=2).h(0).cx(0, 1).measure(0, 0)
    nested = (
        Circuit(3, num_clbits=2)
        .x(0)
        .if_else(ClassicalCondition((0,), 1), body, Circuit(3, num_clbits=2).z(2))
        .while_loop(ClassicalCondition((0,), 1), body)
    )
    for circuit in (_build_structural_circuit(50, 300), nested):
        expected = sum(1 for _ in circuit.walk_operations())
        assert _count_operations(circuit) == expected


def test_unlimited_qubit_phase_polynomial_equivalence():
    theta = Parameter("theta")
    src = Circuit(10_000).rzz(theta * 0.5, 5, 9995).cp(0.25, 5, 9995).y(5).swap(5, 9995)
    tgt = (
        Circuit(10_000)
        .cx(5, 9995)
        .rz(theta * 0.5, 9995)
        .cx(5, 9995)
        .cp(0.25, 5, 9995)
        .y(5)
        .swap(5, 9995)
    )
    proof = prove_equivalence(src, tgt)
    assert proof.proven
    assert proof.method == "phase_polynomial"
    assert proof.semantics == "unitary"
    assert proof.parameters == ("theta",)
    assert proof.check(src, tgt)
    assert not proof.check(src, tgt.z(5))


def test_algebraic_word_rewrites_and_cancellation_1000q():
    src, tgt = _build_word_pair(1000, 4000)
    proof = prove_equivalence(src, tgt)
    assert proof.proven
    assert proof.method == "algebraic_word"
    assert proof.checked_operations == len(src.operations) + len(tgt.operations)


def test_compositional_instrument_reset_kraus_and_large_scale():
    inst1 = Circuit(2, num_clbits=2).h(0).rz(0.5, 1).reset(0).measure(0, 0)
    inst2 = Circuit(
        2,
        (
            Operation("rz", (1,), (Expression((), 0.5),)),
            Operation("h", (0,)),
            Operation("kraus", (0,), kraus=(((1, 0), (0, 0)), ((0, 1), (0, 0)))),
            Operation("measure", (0,), clbits=(0,)),
        ),
        num_clbits=2,
    )
    proof_small = prove_equivalence(inst1, inst2)
    assert proof_small.proven
    assert proof_small.method == "compositional_instrument"
    assert proof_small.semantics == "quantum_instrument"

    src, tgt = _build_instrument_pair(1000, 5000)
    proof_large = prove_equivalence(src, tgt)
    assert proof_large.proven
    assert proof_large.method == "compositional_instrument"


def test_control_bisimulation_large_scale():
    src, tgt = _build_control_pair(1000, 5000)
    proof = prove_equivalence(src, tgt)
    assert proof.proven
    assert proof.method == "control_bisimulation"

    bad = Circuit(
        1000,
        (
            Operation(
                "while_loop",
                (),
                condition=ClassicalCondition((0,), 1),
                blocks=(tgt.operations[0].blocks[0].z(0),),
            ),
        ),
        1000,
    )
    proof_bad = prove_equivalence(src, bad)
    assert not proof_bad.proven
    codes = {d.code for d in proof_bad.diagnostics}
    assert "SEMANTIC_RUNTIME_LOOP" in codes


def test_clifford_projective_and_resource_diagnostics():
    left = Circuit(2).h(0).cx(0, 1).h(0).h(1)
    right = Circuit(2).h(1).cx(1, 0)
    proj = prove_equivalence(left, right, phase_sensitive=False)
    assert proj.proven
    assert proj.method == "clifford_conjugation"
    assert proj.semantics == "projective_unitary"

    mismatch = prove_equivalence(Circuit(2).h(0), Circuit(3).h(0))
    assert not mismatch.proven
    assert any(d.code == "SEMANTIC_REGISTER_MISMATCH" for d in mismatch.diagnostics)

    with pytest.raises(ResourceError, match="max_qubits"):
        prove_equivalence(Circuit(5000), Circuit(5000), max_qubits=100)

    cov = semantic_coverage()
    assert cov["native_execution_checked"] is False
    assert len(cov["rows"]) == 8


@pytest.mark.parametrize(
    ("label", "builder", "n_qubits", "n_gates", "expected_method", "max_median_ms"),
    [
        ("structural_5000q", lambda n, g: (_build_structural_circuit(n, g),) * 2, 5000, 20_000, "structural_identity", 500.0),
        ("phase_poly_2000q", _build_phase_pair, 2000, 10_000, "phase_polynomial", 1000.0),
        ("algebraic_word_2000q", _build_word_pair, 2000, 8000, "algebraic_word", 1000.0),
        ("instrument_2000q", _build_instrument_pair, 2000, 10_000, "compositional_instrument", 1500.0),
        ("control_bisim_2000q", _build_control_pair, 2000, 10_000, "control_bisimulation", 1500.0),
    ],
)
def test_semantic_analysis_linear_scaling_benchmarks(
    label, builder, n_qubits, n_gates, expected_method, max_median_ms
):
    src, tgt = builder(n_qubits, n_gates)
    times = []
    proof = None
    for _ in range(5):
        t0 = time.perf_counter()
        proof = prove_equivalence(src, tgt)
        times.append((time.perf_counter() - t0) * 1000.0)
    median_ms = statistics.median(times)
    assert proof is not None and proof.proven
    assert proof.method == expected_method
    assert median_ms < max_median_ms, f"{label} median {median_ms:.2f} ms exceeded {max_median_ms} ms"
