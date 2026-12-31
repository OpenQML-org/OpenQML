"""Correctness, accuracy, and performance tests for quantum gate synthesis."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop import gate_synthesis as gs
from openqml.ir.core import Circuit


def _haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phases = np.where(
        np.abs(diag) > 0.0, diag / np.where(np.abs(diag) > 0.0, np.abs(diag), 1.0), 1.0
    )
    return q * phases[None, :]


def _unitary_error_up_to_phase(target: np.ndarray, recon: np.ndarray) -> float:
    overlap = np.vdot(target, recon)
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(target - recon, ord="fro"))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(target - recon * phase.conjugate(), ord="fro"))


def _cx_count(circuit: Circuit) -> int:
    return sum(1 for op in circuit.operations if op.name == "cx")


# 1. Lazy import discipline


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.interop, openqml.interop.gate_synthesis; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Unexpectedly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# 2. 1Q ZYZ Euler decomposition


def test_euler_zyz_exact_reconstruction_and_edge_cases() -> None:
    rng = np.random.default_rng(101)
    edge_cases = [
        np.eye(2, dtype=np.complex128),
        np.exp(0.73j) * np.eye(2, dtype=np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0),
        np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128),
        np.array([[0.0, np.exp(0.4j)], [np.exp(-0.9j), 0.0]], dtype=np.complex128),
    ]
    random_cases = [_haar_unitary(2, rng) for _ in range(200)]

    max_exact_err = 0.0
    for u in edge_cases + random_cases:
        circ = gs.euler_zyz_decompose(u)
        recon = gs.circuit_to_unitary(circ)
        err_exact = float(np.linalg.norm(u - recon, ord="fro"))
        max_exact_err = max(max_exact_err, err_exact)
        assert err_exact < 1e-12
        assert len(circ.operations) <= 3

    assert max_exact_err < 1e-12


def test_euler_zyz_validation_errors() -> None:
    with pytest.raises(ValidationError):
        gs.euler_zyz_decompose(np.eye(4))
    with pytest.raises(ValidationError):
        gs.euler_zyz_decompose(np.array([[1.0, 1.0], [0.0, 1.0]]))
    with pytest.raises(ValidationError):
        gs.euler_zyz_decompose(np.eye(2), qubit=-1)
    with pytest.raises(ValidationError):
        gs.euler_zyz_decompose(np.eye(2), atol=0.0)


# 3. 2Q KAK Cartan decomposition


def test_kak_decompose_100_random_su4_and_special_gates() -> None:
    rng = np.random.default_rng(202)

    u1a, u1b = _haar_unitary(2, rng), _haar_unitary(2, rng)
    u1c, u1d = _haar_unitary(2, rng), _haar_unitary(2, rng)
    cx_mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    cz_mat = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
    swap_mat = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
    )
    iswap_mat = np.array(
        [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
    )
    sqrt_swap = np.array(
        [
            [1, 0, 0, 0],
            [0, 0.5 + 0.5j, 0.5 - 0.5j, 0],
            [0, 0.5 - 0.5j, 0.5 + 0.5j, 0],
            [0, 0, 0, 1],
        ],
        dtype=np.complex128,
    )
    rzz = np.diag([np.exp(-0.37j), np.exp(0.37j), np.exp(0.37j), np.exp(-0.37j)])
    dressed_cx = np.kron(u1a, u1b) @ cx_mat @ np.kron(u1c, u1d)

    special_cases: list[tuple[str, np.ndarray, int]] = [
        ("identity", np.eye(4, dtype=np.complex128), 0),
        ("product", np.kron(u1a, u1b), 0),
        ("cx", cx_mat, 1),
        ("cz", cz_mat, 1),
        ("dressed_cx", dressed_cx, 1),
        ("rzz", rzz, 2),
        ("swap", swap_mat, 3),
        ("iswap", iswap_mat, 3),
        ("sqrt_swap", sqrt_swap, 3),
        ("diagonal", np.diag(np.exp(1j * rng.uniform(-math.pi, math.pi, 4))), 3),
    ]

    for label, mat, max_cx in special_cases:
        circ = gs.kak_decompose(mat)
        recon = gs.circuit_to_unitary(circ)
        err = _unitary_error_up_to_phase(mat, recon)
        assert err < 1e-11, f"KAK failed on {label}: err={err:.2e}"
        assert _cx_count(circ) <= max_cx, f"KAK on {label} used {_cx_count(circ)} CX > {max_cx}"

    max_err = 0.0
    for _ in range(100):
        u = _haar_unitary(4, rng)
        circ = gs.kak_decompose(u)
        assert _cx_count(circ) <= 3
        recon = gs.circuit_to_unitary(circ)
        err = _unitary_error_up_to_phase(u, recon)
        max_err = max(max_err, err)
        assert err < 1e-10
    assert max_err < 1e-10


def test_kak_custom_qubits_and_validation() -> None:
    rng = np.random.default_rng(203)
    u = _haar_unitary(4, rng)
    circ = gs.kak_decompose(u, qubits=(2, 0))
    assert circ.num_qubits == 3
    recon = gs.circuit_to_unitary(circ)
    # Extract action on (q2, q0) with q1 = |0>
    idx = [0, 4, 1, 5]  # (q0, q1, q2) MSB-first: q2 is bit 0, q0 is bit 2
    sub = recon[np.ix_(idx, idx)]
    assert _unitary_error_up_to_phase(u, sub) < 1e-10

    with pytest.raises(ValidationError):
        gs.kak_decompose(np.eye(2))
    with pytest.raises(ValidationError):
        gs.kak_decompose(np.eye(4), qubits=(0, 0))
    with pytest.raises(ValidationError):
        gs.kak_decompose(np.eye(4), qubits=(0, 1, 2))


# 4. Multi-qubit QSD / CSD & FWHT multiplexed rotations


@pytest.mark.parametrize("axis", ["ry", "rz"])
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_fwht_multiplexed_rotation_exact_and_minimal_cx(axis: str, k: int) -> None:
    rng = np.random.default_rng(300 + k)
    angles = rng.uniform(-math.pi, math.pi, size=1 << k)
    ops: list = []
    controls = tuple(range(k))
    target = k
    gs._emit_multiplexed_rot(axis, angles, controls, target, ops)
    circ = Circuit(k + 1, operations=tuple(ops))
    assert _cx_count(circ) == (1 << k)

    recon = gs.circuit_to_unitary(circ)
    expected = np.zeros((1 << (k + 1), 1 << (k + 1)), dtype=np.complex128)
    for idx, ang in enumerate(angles):
        blk = gs._gate_matrix_1q(axis, (float(ang),))
        expected[2 * idx : 2 * idx + 2, 2 * idx : 2 * idx + 2] = blk

    err = float(np.linalg.norm(expected - recon, ord="fro"))
    assert err < 1e-12


@pytest.mark.parametrize(
    ("n_qubits", "n_samples", "max_cx"),
    [
        (1, 20, 0),
        (2, 25, 3),
        (3, 15, 24),
        (4, 4, 120),
        (5, 2, 528),
    ],
)
def test_qsd_decompose_random_unitaries(n_qubits: int, n_samples: int, max_cx: int) -> None:
    rng = np.random.default_rng(400 + n_qubits)
    dim = 1 << n_qubits
    max_err = 0.0
    for _ in range(n_samples):
        u = _haar_unitary(dim, rng)
        circ = gs.qsd_decompose(u)
        assert _cx_count(circ) <= max_cx
        recon = gs.circuit_to_unitary(circ)
        err = _unitary_error_up_to_phase(u, recon)
        max_err = max(max_err, err)
        assert err < 1e-10
    assert max_err < 1e-10


def test_qsd_decompose_singular_and_structured_unitaries() -> None:
    # Identity, permutation (Toffoli), block-diagonal, and 3-qubit QFT exercise singular CSD paths.
    ident_3 = np.eye(8, dtype=np.complex128)
    toffoli = np.eye(8, dtype=np.complex128)
    toffoli[6, 6] = 0.0
    toffoli[7, 7] = 0.0
    toffoli[6, 7] = 1.0
    toffoli[7, 6] = 1.0

    omega = np.exp(2j * math.pi / 8.0)
    idx = np.arange(8)
    qft3 = (omega ** np.outer(idx, idx)) / math.sqrt(8.0)

    rng = np.random.default_rng(405)
    block_diag = np.zeros((8, 8), dtype=np.complex128)
    block_diag[:4, :4] = _haar_unitary(4, rng)
    block_diag[4:, 4:] = _haar_unitary(4, rng)

    for mat in (ident_3, toffoli, qft3, block_diag):
        circ = gs.qsd_decompose(mat)
        recon = gs.circuit_to_unitary(circ)
        assert _unitary_error_up_to_phase(mat, recon) < 1e-10


# 5. Fast Clifford+T / Solovay-Kitaev & memoized Rz synthesis


def test_quaternion_group_commutator_exact() -> None:
    rng = np.random.default_rng(501)
    for _ in range(100):
        vec = rng.standard_normal(4)
        vec /= np.linalg.norm(vec)
        dq = (float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]))
        vq, wq = gs._gc_factor_quat(dq)
        comm = gs._quat_mul(
            gs._quat_mul(vq, wq),
            gs._quat_mul(gs._quat_conj(vq), gs._quat_conj(wq)),
        )
        assert gs._quat_frob_dist(dq, comm) < 1e-12


def test_solovay_kitaev_convergence_and_epsilon_guarantee() -> None:
    rng = np.random.default_rng(502)
    allowed_gates = {"h", "s", "sdg", "t", "tdg", "z"}
    targets = [_haar_unitary(2, rng) for _ in range(10)]

    # Verify depth monotonicity (median error strictly improves from depth 0 -> 1 -> 2 -> 3)
    med_errs = []
    for d in (0, 1, 2, 3):
        errs = []
        for u in targets:
            circ = gs.solovay_kitaev_decompose(u, depth=d, basis_depth=10)
            assert all(op.name in allowed_gates for op in circ.operations)
            recon = gs.circuit_to_unitary(circ)
            errs.append(_unitary_error_up_to_phase(u, recon))
        med_errs.append(float(np.median(errs)))
    assert med_errs[1] < med_errs[0]
    assert med_errs[2] < med_errs[1]
    assert med_errs[3] < med_errs[2]

    # Verify epsilon target is met
    eps = 2e-2
    for u in targets[:6]:
        circ = gs.solovay_kitaev_decompose(u, epsilon=eps, basis_depth=10)
        assert all(op.name in allowed_gates for op in circ.operations)
        err = _unitary_error_up_to_phase(u, gs.circuit_to_unitary(circ))
        assert err <= eps + 1e-12


def test_synthesize_rz_clifford_t_exact_and_memoized() -> None:
    # Exact Clifford+T multiples of pi/4
    for k in range(8):
        angle = k * (math.pi / 4.0)
        circ = gs.synthesize_rz_clifford_t(angle, epsilon=1e-2)
        target = gs._gate_matrix_1q("rz", (angle,))
        assert _unitary_error_up_to_phase(target, gs.circuit_to_unitary(circ)) < 1e-12

    # Approximate arbitrary angles within epsilon and LRU cache reuse
    angles = [0.19, 0.73, 1.41, 2.57]
    for ang in angles:
        c1 = gs.synthesize_rz_clifford_t(ang, epsilon=2e-2)
        c2 = gs.synthesize_rz_clifford_t(ang, epsilon=2e-2)
        assert c1 is c2  # LRU cache hit returns identical immutable Circuit
        target = gs._gate_matrix_1q("rz", (ang,))
        assert _unitary_error_up_to_phase(target, gs.circuit_to_unitary(c1)) <= 2e-2 + 1e-12


# 6. Companion synthesis APIs & process_fidelity


def test_companion_apis_mcx_mcu_pauli_report() -> None:
    # process_fidelity O(d^2) vdot check
    rng = np.random.default_rng(601)
    u = _haar_unitary(8, rng)
    fid, ph = gs.process_fidelity(u, np.exp(0.42j) * u)
    assert fid > 1.0 - 1e-14
    assert abs(ph - 0.42) < 1e-12

    # SynthesisReport
    c = gs.qsd_decompose(u)
    rep = gs.SynthesisReport.from_circuit(c, target_unitary=u, method="qsd")
    assert rep.process_fidelity is not None and rep.process_fidelity > 1.0 - 1e-12
    assert rep.cx_count <= 24

    # decompose_mcx & decompose_mcu
    c_mcx = gs.decompose_mcx(3)
    u_mcx = gs.circuit_to_unitary(c_mcx)
    expected_mcx = np.eye(16, dtype=np.complex128)
    expected_mcx[14:16, 14:16] = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    assert _unitary_error_up_to_phase(expected_mcx, u_mcx) < 1e-11

    u1 = _haar_unitary(2, rng)
    c_mcu = gs.decompose_mcu(u1, 2)
    u_mcu = gs.circuit_to_unitary(c_mcu)
    expected_mcu = np.eye(8, dtype=np.complex128)
    expected_mcu[6:8, 6:8] = u1
    assert _unitary_error_up_to_phase(expected_mcu, u_mcu) < 1e-11

    # Pauli exponential
    c_pauli = gs.synthesize_pauli_exponential("XYZ", 0.65)
    u_pauli = gs.circuit_to_unitary(c_pauli)
    p_mat = np.kron(np.kron(gs._PAULI_X, gs._PAULI_Y), gs._PAULI_Z)
    expected_pauli = math.cos(0.325) * np.eye(8) - 1j * math.sin(0.325) * p_mat
    assert _unitary_error_up_to_phase(expected_pauli, u_pauli) < 1e-12


# 7. Performance guardrails


def test_clifford_t_refinement_reports_unmet_accuracy_and_admits_basis():
    from openqml.compute import ComputePolicy, compute_context
    from openqml.errors import ConvergenceError, ResourceError

    with pytest.raises(ConvergenceError, match="did not attain"):
        gs.synthesize_rz_clifford_t(0.19, epsilon=1e-7, basis_depth=1, max_depth=0)
    with pytest.raises(ConvergenceError):
        gs.solovay_kitaev_decompose(
            gs._gate_matrix_1q("rz", (0.19,)), depth=0, epsilon=1e-7, basis_depth=1
        )
    # An angle near a Clifford+T grid point is not exact at tighter tolerance.
    with pytest.raises(ConvergenceError):
        gs.synthesize_rz_clifford_t(math.pi / 4 + 5e-13, epsilon=1e-14, max_depth=0)
    with compute_context(policy=ComputePolicy(max_memory_mb=0.001)):
        with pytest.raises(ResourceError, match="basis search"):
            gs.solovay_kitaev_decompose(np.eye(2), depth=0, basis_depth=10)
    with pytest.raises(ResourceError, match="refinement"):
        gs.solovay_kitaev_decompose(np.eye(2), depth=10**10, basis_depth=1)


def test_clifford_t_large_angle_precision_and_shared_cache():
    from openqml.compute import ComputePolicy, compute_context

    angle = 1e16
    with compute_context(policy=ComputePolicy(cache_bytes=8 * 2**20)) as kernel:
        first = gs.synthesize_rz_clifford_t(angle, epsilon=0.02)
        assert gs.synthesize_rz_clifford_t(angle, epsilon=0.02) is first
        target = gs._gate_matrix_1q("rz", (angle,))
        assert _unitary_error_up_to_phase(target, gs.circuit_to_unitary(first)) <= 0.02
        table, _ = gs._build_sk_basic_net(10)
        assert not table.flags.writeable
        assert gs._build_sk_basic_net(10)[0] is table
        assert kernel.cache_info()["bytes"] <= 8 * 2**20
        with compute_context(policy=ComputePolicy(cache_bytes=0)) as disabled:
            a = gs.synthesize_rz_clifford_t(angle, epsilon=0.02)
            b = gs.synthesize_rz_clifford_t(angle, epsilon=0.02)
            assert a is not b and a is not first
            assert a.operations == b.operations == first.operations
            assert disabled.cache_info()["entries"] == 0
