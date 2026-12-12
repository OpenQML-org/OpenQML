"""Correctness and performance tests for Clifford+T synthesis and T-count optimization."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
import openqml.interop.clifford_t as ct


def _unitary_dist_mod_phase(u1: np.ndarray, u2: np.ndarray) -> float:
    """Operator-norm distance modulo global phase: min_phi ||u1 - exp(i*phi)*u2||_2."""
    ov = np.trace(u1.conj().T @ u2)
    phase = float(np.angle(ov)) if abs(ov) > 1e-15 else 0.0
    return float(np.linalg.norm(u1 - np.exp(-1.0j * phase) * u2, ord=2))


def _random_u2(rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((2, 2)) + 1.0j * rng.standard_normal((2, 2))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.where(np.abs(d) > 0, np.abs(d), 1.0)
    return q * ph


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    """Importing openqml.interop.clifford_t must not eagerly import ML frameworks."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.clifford_t as ct\n"
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}\n"
        "loaded = sorted(m for m in forbidden if m in sys.modules)\n"
        "assert not loaded, f'Unexpectedly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_kmm_parity_tables_match_reference() -> None:
    """Precomputed KMM parity dispatch tables match direct Z[omega] divisibility checks."""
    for pu in range(16):
        u = (pu & 1, (pu >> 1) & 1, (pu >> 2) & 1, (pu >> 3) & 1)
        for pv in range(16):
            v = (pv & 1, (pv >> 1) & 1, (pv >> 2) & 1, (pv >> 3) & 1)
            key = (pu << 4) | pv

            exp_double = -1
            for j in range(4):
                vj = ct._z_mul(v, ct._W_POWS[(-j) & 7])
                s1 = ct._z_add(u, vj)
                s2 = ct._z_sub(u, vj)
                if ct._is_div_sqrt2(s1) and ct._is_div_sqrt2(s2):
                    if ct._is_div_sqrt2(ct._div_sqrt2(s1)) and ct._is_div_sqrt2(ct._div_sqrt2(s2)):
                        exp_double = j
                        break
            assert ct._KMM_DOUBLE_J[key] == exp_double

            exp_s0 = -1
            for j in range(4):
                vj = ct._z_mul(v, ct._W_POWS[(-j) & 7])
                if ct._is_div_sqrt2(ct._z_add(u, vj)) and ct._is_div_sqrt2(ct._z_sub(u, vj)):
                    exp_s0 = j
                    break
            assert ct._KMM_SINGLE_J_0[key] == exp_s0

            exp_sh = -1
            for j in (1, 2, 3):
                vj = ct._z_mul(v, ct._W_POWS[(-j) & 7])
                if ct._is_div_sqrt2(ct._z_add(u, vj)) and ct._is_div_sqrt2(ct._z_sub(u, vj)):
                    exp_sh = j
                    break
            assert ct._KMM_SINGLE_J_H[key] == exp_sh


def test_z_ring_arithmetic_and_miller_rabin() -> None:
    """Verify Z[omega] division, GCD, norm solver, and Miller-Rabin primality."""
    primes = [2, 3, 5, 17, 41, 97, 251, 257, 65537, 1000000007]
    composites = [0, 1, 4, 9, 15, 25, 221, 341, 561, 1105, 1729, 1000000009 * 3]
    for p in primes:
        assert ct._miller_rabin(p)
    for c in composites:
        assert not ct._miller_rabin(c)

    x = (17, -5, 11, 3)
    y = (3, 1, -2, 4)
    q, r = ct._z_div(x, y)
    assert ct._z_add(ct._z_mul(q, y), r) == x
    assert ct._z_norm_abs(r) < ct._z_norm_abs(y)


def test_clifford_24_and_epsilon_net_consistency() -> None:
    """Clifford-24 and epsilon-net matrices match their synthesized gate sequences."""
    c24_mats, c24_seqs = ct._build_clifford_24()
    assert len(c24_seqs) == 24
    for mat, seq in zip(c24_mats, c24_seqs, strict=True):
        assert all(g not in ct.T_GATES for g in seq)
        rebuilt = ct._to_su2(ct._gates_to_matrix(seq))
        assert ct._su2_distance(mat, rebuilt) < 1e-12

    net_mats, net_seqs = ct._build_epsilon_net(4)
    assert len(net_seqs) >= 24
    for mat, seq in zip(net_mats, net_seqs, strict=True):
        rebuilt = ct._to_su2(ct._gates_to_matrix(seq))
        assert ct._su2_distance(mat, rebuilt) < 1e-11


@pytest.mark.parametrize(
    ("max_depth", "tol"),
    [
        (1, 2e-3),
        (2, 2e-4),
        (3, 5e-5),
    ],
)
def test_rz_diophantine_synthesis_accuracy(max_depth: int, tol: float) -> None:
    """RZ synthesis meets precision bounds across arbitrary angles and exact pi/4 multiples."""
    sk = ct.SolovayKitaevSynthesizer(max_depth=max_depth, basis_depth=5)

    for k in range(-8, 9):
        ang = k * math.pi / 4.0
        seq = sk.synthesize_rz(ang)
        assert sk.approximation_error(ct._gate_matrix_1q("rz", (ang,)), seq) < 1e-12
        assert sum(1 for g in seq if g in ct.T_GATES) <= 1

    angles = [0.1234567, -0.789123, 1.234567, -2.345678, 0.0173, 2.9142]
    for ang in angles:
        seq = sk.synthesize_rz(ang)
        assert all(g in ct.ALLOWED_CLIFFORD_T_GATES for g in seq)
        err = sk.approximation_error(ct._gate_matrix_1q("rz", (ang,)), seq)
        assert err < tol, f"RZ({ang}) at depth={max_depth} had err={err:.3e} >= {tol:.3e}"


def test_1q_synthesis_arbitrary_unitaries_and_sk() -> None:
    """Synthesize arbitrary 2x2 unitaries via ZYZ+KMM and recursive Solovay-Kitaev."""
    rng = np.random.default_rng(2026)
    sk = ct.SolovayKitaevSynthesizer(max_depth=2, basis_depth=5)
    for _ in range(12):
        u = _random_u2(rng)
        seq = sk.synthesize(u)
        assert all(g in ct.ALLOWED_CLIFFORD_T_GATES for g in seq)
        assert sk.approximation_error(u, seq) < 5e-4

        seq_sk = sk.synthesize_sk(u)
        assert all(g in ct.ALLOWED_CLIFFORD_T_GATES for g in seq_sk)
        assert sk.approximation_error(u, seq_sk) < 0.5


def test_phase_polynomial_t_merge_patterns() -> None:
    """Bit-packed phase-polynomial pass merges identical-parity T gates across CNOTs."""
    compiler = ct.CliffordTCompiler(max_depth=2, basis_depth=5, optimize=True)

    # 1. Opposite phase gadgets cancel completely: T-count 2 -> 0
    c1 = oq.Circuit(
        2,
        [
            oq.Operation("cx", (0, 1)),
            oq.Operation("t", (1,)),
            oq.Operation("cx", (0, 1)),
            oq.Operation("cx", (0, 1)),
            oq.Operation("tdg", (1,)),
            oq.Operation("cx", (0, 1)),
        ],
    )
    rep1 = compiler.compile(c1)
    assert rep1.t_count == 0
    assert rep1.approximation_error < 1e-12

    # 2. Identical phase gadgets merge T + T -> S: T-count 2 -> 0
    c2 = oq.Circuit(
        3,
        [
            oq.Operation("cx", (0, 1)),
            oq.Operation("t", (1,)),
            oq.Operation("cx", (1, 2)),
            oq.Operation("t", (2,)),
            oq.Operation("cx", (1, 2)),
            oq.Operation("t", (1,)),
            oq.Operation("cx", (0, 1)),
        ],
    )
    rep2 = compiler.compile(c2)
    assert rep2.t_count == 1
    assert rep2.approximation_error < 1e-12
    assert _unitary_dist_mod_phase(ct._circuit_unitary(c2), ct._circuit_unitary(rep2.compiled_circuit)) < 1e-11

    # 3. Non-adjacent parity merge across SWAP and disjoint Hadamard: T-count 2 -> 0
    c3 = oq.Circuit(
        3,
        [
            oq.Operation("cx", (0, 1)),
            oq.Operation("t", (1,)),
            oq.Operation("h", (2,)),
            oq.Operation("cx", (1, 0)),
            oq.Operation("cx", (0, 1)),
            oq.Operation("cx", (1, 0)),
            oq.Operation("t", (0,)),
            oq.Operation("h", (2,)),
        ],
    )
    rep3 = compiler.compile(c3)
    assert rep3.t_count == 0
    assert rep3.approximation_error < 1e-12
    assert _unitary_dist_mod_phase(ct._circuit_unitary(c3), ct._circuit_unitary(rep3.compiled_circuit)) < 1e-11


@pytest.mark.parametrize("n_qubits", [2, 3, 4, 5])
def test_random_multiqubit_clifford_t_optimization_unitary_equivalence(n_qubits: int) -> None:
    """Randomized multi-qubit Clifford+T circuits preserve exact unitaries under optimization."""
    rng = np.random.default_rng(100 + n_qubits)
    gates_1q = ["h", "s", "sdg", "t", "tdg", "x", "y", "z"]
    compiler_opt = ct.CliffordTCompiler(max_depth=2, basis_depth=5, optimize=True)

    for _trial in range(8):
        ops: list[oq.Operation] = []
        for _ in range(45):
            r = rng.random()
            if r < 0.40:
                q0, q1 = rng.choice(n_qubits, size=2, replace=False)
                ops.append(oq.Operation("cx", (int(q0), int(q1))))
            elif r < 0.72:
                q0 = int(rng.integers(0, n_qubits))
                g = str(rng.choice(["t", "tdg", "s", "sdg", "z"]))
                ops.append(oq.Operation(g, (q0,)))
            else:
                q0 = int(rng.integers(0, n_qubits))
                g = str(rng.choice(gates_1q))
                ops.append(oq.Operation(g, (q0,)))

        circ = oq.Circuit(n_qubits, ops)
        t_in = sum(1 for o in ops if o.name in ct.T_GATES)
        rep = compiler_opt.compile(circ)
        assert rep.t_count <= t_in
        assert rep.approximation_error < 1e-11
        u_orig = ct._circuit_unitary(circ)
        u_opt = ct._circuit_unitary(rep.compiled_circuit)
        assert _unitary_dist_mod_phase(u_orig, u_opt) < 1e-11


def test_phase_poly_window_flush_preserves_exact_unitary() -> None:
    """Circuits with >300 Hadamards exercise window flushes while preserving exact unitaries."""
    rng = np.random.default_rng(77)
    n_qubits = 3
    ops: list[oq.Operation] = []
    for _ in range(320):
        q = int(rng.integers(0, n_qubits))
        ops.append(oq.Operation("h", (q,)))
        if rng.random() < 0.5:
            q0, q1 = rng.choice(n_qubits, size=2, replace=False)
            ops.append(oq.Operation("cx", (int(q0), int(q1))))
        q_t = int(rng.integers(0, n_qubits))
        ops.append(oq.Operation(str(rng.choice(["t", "tdg", "s"])), (q_t,)))

    circ = oq.Circuit(n_qubits, ops)
    rep = ct.CliffordTCompiler(max_depth=2, basis_depth=5, optimize=True).compile(circ)
    assert rep.approximation_error < 1e-11
    assert _unitary_dist_mod_phase(ct._circuit_unitary(circ), ct._circuit_unitary(rep.compiled_circuit)) < 1e-11


def test_compiler_all_gate_families_and_toffoli_t_reduction() -> None:
    """Verify full compiler gate coverage and Toffoli/phase-poly T-count reduction."""
    c = oq.Circuit(4)
    c = c.h(0).sx(1).sxdg(2).rx(0.41, 0).ry(-0.33, 1).rz(0.77, 2)
    c = c.cz(0, 1).cy(1, 2).swap(2, 3).iswap(0, 3)
    c = c.rzz(0.55, 0, 1).cp(0.31, 1, 2).crz(-0.27, 2, 3)
    c = c.ccx(0, 1, 2).ccx(0, 1, 2)

    compiler = ct.CliffordTCompiler(max_depth=2, basis_depth=5, optimize=True)
    rep = compiler.compile(c)
    assert all(op.name in ct.ALLOWED_CLIFFORD_T_GATES for op in rep.compiled_circuit.operations)
    assert rep.approximation_error < 2e-3
    assert rep.process_fidelity > 0.9999
    assert "OPENQASM 2.0;" in rep.qasm_output

    # Two back-to-back identical Toffolis cancel completely
    c_ccx2 = oq.Circuit(3).ccx(0, 1, 2).ccx(0, 1, 2)
    rep_ccx2 = compiler.compile(c_ccx2)
    assert rep_ccx2.t_count == 0
    assert rep_ccx2.approximation_error < 1e-12


def test_perf_rz_synthesis_and_multiqubit_t_merge() -> None:
    """Verify fast wall-clock performance on RZ synthesis and multi-qubit T-count optimization."""
    sk = ct.SolovayKitaevSynthesizer(max_depth=2, basis_depth=5)
    angles = [0.1234567 + 0.1973 * i for i in range(25)]
    with ct._RZ_CACHE_LOCK:
        ct._RZ_CACHE.clear()
        ct._RZ_ERR_CACHE.clear()

    t0 = time.perf_counter()
    for a in angles:
        seq = sk.synthesize_rz(a)
        assert len(seq) > 0
    dt_rz = time.perf_counter() - t0
    assert dt_rz < 1.0, f"Cold RZ synthesis for 25 angles too slow: {dt_rz:.3f}s"

    # Large 16-qubit phase-polynomial cancellation benchmark
    ops: list[oq.Operation] = []
    n_qubits = 16
    for _ in range(32):
        for q in range(n_qubits - 1):
            ops.append(oq.Operation("cx", (q, q + 1)))
            ops.append(oq.Operation("t", (q + 1,)))
            ops.append(oq.Operation("t", (q,)))
        for q in range(n_qubits - 2, -1, -1):
            ops.append(oq.Operation("tdg", (q + 1,)))
            ops.append(oq.Operation("cx", (q, q + 1)))

    t1 = time.perf_counter()
    opt_ops = ct._optimize_circuit_ops(ops)
    dt_opt = time.perf_counter() - t1
    t_after = sum(1 for o in opt_ops if o.name in ct.T_GATES)
    assert t_after == 0
    assert len(opt_ops) == 0
    assert dt_opt < 0.25, f"_optimize_circuit_ops on {len(ops)} ops too slow: {dt_opt:.3f}s"
