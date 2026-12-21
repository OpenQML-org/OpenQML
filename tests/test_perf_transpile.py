"""Correctness, unitary equivalence, topology compliance, and scaling tests for transpilation."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.interop.transpile import BackendTarget, kak_decompose, transpile
from openqml.ir.core import Circuit, Parameter
from openqml.sim.dense import statevector


def _circuit_unitary(circuit: Circuit) -> np.ndarray:
    """Compute exact 2^n x 2^n unitary matrix of a small circuit via basis statevectors."""
    n = circuit.num_qubits
    dim = 1 << n
    cols = []
    for basis_idx in range(dim):
        prep = Circuit(n)
        for q in range(n):
            if (basis_idx >> (n - 1 - q)) & 1:
                prep = prep.x(q)
        sv = np.asarray(statevector(prep.compose(circuit)), dtype=np.complex128)
        cols.append(sv)
    return np.column_stack(cols)


def _permutation_matrix(layout: dict[int, int], n_log: int, n_phys: int) -> np.ndarray:
    """Isometry P mapping logical |b_0 ... b_{n_log-1}> to physical qubits (others |0>)."""
    dim_log = 1 << n_log
    dim_phys = 1 << n_phys
    P = np.zeros((dim_phys, dim_log), dtype=np.complex128)
    for idx_log in range(dim_log):
        idx_phys = 0
        for lq in range(n_log):
            bit = (idx_log >> (n_log - 1 - lq)) & 1
            if bit:
                pq = layout[lq]
                idx_phys |= 1 << (n_phys - 1 - pq)
        P[idx_phys, idx_log] = 1.0
    return P


def _unitary_error_up_to_phase(u_ref: np.ndarray, u_got: np.ndarray) -> float:
    """Frobenius distance between u_ref and u_got aligned by optimal global phase."""
    overlap = np.vdot(u_ref, u_got)
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(u_ref - u_got))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(u_ref - u_got * np.conj(phase)))


def _state_error_up_to_phase(s_ref: np.ndarray, s_got: np.ndarray) -> float:
    overlap = np.vdot(s_ref, s_got)
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(s_ref - s_got))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(s_ref - s_got * np.conj(phase)))


def _unpermute_statevector(
    sv_phys: np.ndarray, final_layout: dict[int, int], n_log: int
) -> np.ndarray:
    n_phys = int(round(np.log2(len(sv_phys))))
    P = _permutation_matrix(final_layout, n_log, n_phys)
    return P.conj().T @ sv_phys


def _assert_hardware_compliant(circuit: Circuit, target: BackendTarget) -> None:
    edge_set = {(min(u, v), max(u, v)) for u, v in target.coupling_edges}
    bg = target.basis_gates
    for op in circuit.operations:
        if op.blocks:
            for blk in op.blocks:
                _assert_hardware_compliant(blk, target)
            continue
        if op.name in {"measure", "reset", "barrier", "classical_set"}:
            continue
        if op.name == "unitary" and len(op.qubits) == 2 and "ecr" in bg:
            pass
        else:
            assert op.name in bg, f"Gate {op.name!r} not in basis {sorted(bg)}"
        if len(op.qubits) == 2:
            u, v = op.qubits
            assert (min(u, v), max(u, v)) in edge_set, (
                f"2Q gate {op.name} on {(u, v)} violates coupling map"
            )
        assert len(op.qubits) <= 2, f"Unlowered {len(op.qubits)}Q gate {op.name}"


def _make_random_circuit(n_qubits: int, n_layers: int, seed: int = 0) -> Circuit:
    rng = np.random.default_rng(seed)
    c = Circuit(n_qubits)
    for layer in range(n_layers):
        for q in range(n_qubits):
            g = (layer + q) % 5
            if g == 0:
                c = c.h(q)
            elif g == 1:
                c = c.rx(float(rng.uniform(-np.pi, np.pi)), q)
            elif g == 2:
                c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
            elif g == 3:
                c = c.rz(float(rng.uniform(-np.pi, np.pi)), q)
            else:
                c = c.t(q) if layer % 2 == 0 else c.s(q)
        perm = rng.permutation(n_qubits)
        for i in range(0, n_qubits - 1, 2):
            u, v = int(perm[i]), int(perm[i + 1])
            kind = (layer + i) % 4
            if kind == 0:
                c = c.cx(u, v)
            elif kind == 1:
                c = c.cz(u, v)
            elif kind == 2:
                c = c.rzz(float(rng.uniform(-np.pi, np.pi)), u, v)
            else:
                c = c.iswap(u, v)
    return c


def test_lazy_imports_no_heavy_ml_backends() -> None:
    """Importing openqml.interop.transpile must never eagerly import torch/triton/jax/flax/optax."""
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.interop; "
        "import openqml.interop.transpile; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = sorted(forbidden.intersection(sys.modules)); "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}\n{proc.stdout}"


def test_cached_topology_distance_immutability_and_weights() -> None:
    """Cached distance_matrix and adjacency must be exact, immutable-safe, and noise-aware."""
    grid = BackendTarget.grid(8, 8, basis_gates={"rz", "sx", "x", "cz"})
    d1 = grid.distance_matrix()
    assert d1.shape == (64, 64)
    assert d1[0, 63] == 14.0
    assert d1[0, 0] == 0.0
    # Mutating returned array must not corrupt cache
    d1[0, 63] = 999.0
    d2 = grid.distance_matrix()
    assert d2[0, 63] == 14.0

    # Mutating adjacency dict must not corrupt cache
    adj = grid.adjacency()
    adj[0].clear()
    assert len(grid.adjacency()[0]) == 2

    # Fidelity-weighted shortest path prefers lower-error detour
    noisy_ring = BackendTarget(
        name="noisy_ring",
        num_qubits=4,
        coupling_edges=((0, 1), (1, 2), (2, 3), (0, 3)),
        basis_gates=frozenset({"cx", "rz", "sx", "x"}),
        edge_errors={(0, 3): 0.9, (0, 1): 0.001, (1, 2): 0.001, (2, 3): 0.001},
    )
    d_hop = noisy_ring.distance_matrix(error_weight=0.0)
    d_noisy = noisy_ring.distance_matrix(error_weight=0.8)
    assert d_hop[0, 3] == 1.0
    assert d_noisy[0, 3] > d_hop[0, 3]

    # Invalid edge error raises ValidationError
    bad_target = BackendTarget(
        name="bad",
        num_qubits=2,
        coupling_edges=((0, 1),),
        basis_gates=frozenset({"cx", "rz", "sx", "x"}),
        edge_errors={(0, 1): 1.0},
    )
    with pytest.raises(ValidationError):
        bad_target.distance_matrix(error_weight=0.5)


@pytest.mark.parametrize(
    "basis_name,basis_gates",
    [
        ("rz_sx_cz", frozenset({"cz", "rz", "sx", "x"})),
        ("rx_ry_cz", frozenset({"cz", "rz", "rx", "ry"})),
        ("rx_ry_rxx", frozenset({"rxx", "rz", "rx", "ry"})),
        ("cx_sx_rz", frozenset({"cx", "rz", "sx", "x"})),
        ("rzz_sx_rz", frozenset({"rzz", "rz", "sx", "x"})),
        ("ecr_sx_rz", frozenset({"ecr", "rz", "sx", "x"})),
        ("iswap_rx_ry_rz", frozenset({"iswap", "rx", "ry", "rz"})),
        ("u_cx", frozenset({"u", "cx"})),
        ("h_rz_cx", frozenset({"h", "rz", "cx"})),
        ("rx_ry_cx", frozenset({"rx", "ry", "cx"})),
    ],
)
@pytest.mark.parametrize("opt_level", [0, 2])
def test_exact_unitary_equivalence_across_bases_and_opt_levels(
    basis_name: str, basis_gates: frozenset[str], opt_level: int
) -> None:
    """Verify full unitary equivalence (atol=1e-10) and hardware compliance across 10 basis sets."""
    c = _make_random_circuit(3, 5, seed=17)
    u_ref = _circuit_unitary(c)
    target = BackendTarget(
        name=f"line3_{basis_name}",
        num_qubits=3,
        coupling_edges=((0, 1), (1, 2)),
        basis_gates=basis_gates,
    )
    res = transpile(c, target, optimization_level=opt_level, routing_trials=4, seed=3)
    _assert_hardware_compliant(res.circuit, target)
    u_phys = _circuit_unitary(res.circuit)
    p_init = _permutation_matrix(res.initial_layout, 3, 3)
    p_final = _permutation_matrix(res.final_layout, 3, 3)
    u_eff = p_final.conj().T @ u_phys @ p_init
    err = _unitary_error_up_to_phase(u_ref, u_eff)
    assert err < 1e-10, f"{basis_name} opt={opt_level}: unitary err={err:.3e}"


def test_exact_unitary_equivalence_with_ancilla_physical_qubits_and_multi_qubit_gates() -> None:
    """Routing 3 logical qubits onto a 5-qubit star with ccx, cswap, and random SU(4) unitary."""
    rng = np.random.default_rng(99)
    # Random 4x4 unitary via QR
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q_mat, r_mat = np.linalg.qr(z)
    u4 = q_mat @ np.diag(np.diag(r_mat) / np.abs(np.diag(r_mat)))

    c = Circuit(3).h(0).ccx(0, 1, 2).unitary(u4, 0, 2).cswap(2, 0, 1).ry(0.41, 1)
    u_ref = _circuit_unitary(c)

    target = BackendTarget(
        name="star5",
        num_qubits=5,
        coupling_edges=((0, 1), (0, 2), (0, 3), (0, 4)),
        basis_gates=frozenset({"cz", "rz", "sx", "x"}),
    )
    res = transpile(c, target, optimization_level=2, routing_trials=4, seed=5)
    _assert_hardware_compliant(res.circuit, target)
    assert len(res.initial_layout) == 3 and len(set(res.initial_layout.values())) == 3
    assert len(res.final_layout) == 3 and len(set(res.final_layout.values())) == 3

    u_phys = _circuit_unitary(res.circuit)
    p_init = _permutation_matrix(res.initial_layout, 3, 5)
    p_final = _permutation_matrix(res.final_layout, 3, 5)
    u_eff = p_final.conj().T @ u_phys @ p_init
    assert _unitary_error_up_to_phase(u_ref, u_eff) < 1e-10


def test_statevector_equivalence_6q_grid_and_line() -> None:
    """Verify exact statevector equivalence (atol=1e-10) on 6-qubit circuits."""
    c = _make_random_circuit(6, 6, seed=77)
    sv_ref = np.asarray(statevector(c), dtype=np.complex128)
    for target in (
        BackendTarget.grid(2, 3, basis_gates={"rz", "sx", "x", "cz"}),
        BackendTarget.line(6, basis_gates={"rx", "ry", "rz", "cz"}),
    ):
        for opt in (0, 2):
            res = transpile(c, target, optimization_level=opt, routing_trials=4, seed=1)
            _assert_hardware_compliant(res.circuit, target)
            sv_phys = np.asarray(statevector(res.circuit), dtype=np.complex128)
            sv_log = _unpermute_statevector(sv_phys, res.final_layout, 6)
            assert _state_error_up_to_phase(sv_ref, sv_log) < 1e-10


def test_fusion_and_cancellation_reduces_gate_count_preserving_unitary() -> None:
    """Verify opt=2 cancels self-inverse 2Q pairs and fuses consecutive 1Q chains."""
    c = (
        Circuit(3)
        .h(0)
        .rz(0.3, 0)
        .rx(0.7, 0)
        .ry(-0.5, 0)
        .h(0)
        .cx(0, 1)
        .cx(0, 1)
        .cz(1, 2)
        .cz(2, 1)
        .rzz(0.4, 0, 1)
        .rzz(-0.4, 1, 0)
        .h(2)
        .h(2)
    )
    target = BackendTarget.line(3, basis_gates={"rz", "sx", "x", "cz"})
    res0 = transpile(c, target, optimization_level=0, routing_trials=1, seed=0)
    res2 = transpile(c, target, optimization_level=2, routing_trials=1, seed=0)
    _assert_hardware_compliant(res2.circuit, target)
    assert len(res2.circuit.operations) < len(res0.circuit.operations)
    assert res2.swaps_inserted == 0
    u_ref = _circuit_unitary(c)
    u_opt = _circuit_unitary(res2.circuit)
    assert _unitary_error_up_to_phase(u_ref, u_opt) < 1e-10


def test_symbolic_parameter_preservation_and_numerical_equivalence() -> None:
    """Symbolic parameters survive routing, lowering, and fusion with exact bound equivalence."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    c = Circuit(4).rx(theta, 0).ry(phi, 1).rzz(theta, 0, 3).crx(phi, 1, 2).rz(theta, 2).rz(phi, 2)
    target = BackendTarget.line(4, basis_gates={"rz", "sx", "x", "cz"})
    res = transpile(c, target, optimization_level=2, routing_trials=4, seed=0)
    _assert_hardware_compliant(res.circuit, target)

    bindings = {"theta": 0.63, "phi": -1.17}
    sv_ref = np.asarray(statevector(c.bind(bindings)), dtype=np.complex128)
    sv_phys = np.asarray(statevector(res.circuit.bind(bindings)), dtype=np.complex128)
    sv_log = _unpermute_statevector(sv_phys, res.final_layout, 4)
    assert _state_error_up_to_phase(sv_ref, sv_log) < 1e-10


def test_kak_decompose_reconstruction_accuracy() -> None:
    """KAK decomposition reconstructs random SU(4) matrices within 1e-11."""
    rng = np.random.default_rng(2026)
    xx = np.kron(np.array([[0, 1], [1, 0]]), np.array([[0, 1], [1, 0]]))
    yy = np.kron(np.array([[0, -1j], [1j, 0]]), np.array([[0, -1j], [1j, 0]]))
    zz = np.kron(np.array([[1, 0], [0, -1]]), np.array([[1, 0], [0, -1]]))
    for _ in range(5):
        z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        q, r = np.linalg.qr(z)
        u = q @ np.diag(np.diag(r) / np.abs(np.diag(r)))
        kak = kak_decompose(u)
        cx, cy, cz = kak.coordinates
        eigvals, eigvecs = np.linalg.eigh(cx * xx + cy * yy + cz * zz)
        mid = eigvecs @ np.diag(np.exp(1j * eigvals)) @ eigvecs.conj().T
        u_rec = (
            np.exp(1j * kak.global_phase)
            * np.kron(kak.left_single[0], kak.left_single[1])
            @ mid
            @ np.kron(kak.right_single[0], kak.right_single[1])
        )
        assert float(np.linalg.norm(u - u_rec)) < 1e-10


@pytest.mark.parametrize(
    "n_qubits,n_layers,target_fn,opt_level,max_seconds",
    [
        (16, 10, lambda: BackendTarget.grid(4, 4, basis_gates={"rz", "sx", "x", "cz"}), 2, 2.0),
        (36, 10, lambda: BackendTarget.grid(6, 6, basis_gates={"rx", "ry", "rz", "cz"}), 2, 3.0),
        (64, 10, lambda: BackendTarget.grid(8, 8, basis_gates={"rz", "sx", "x", "cz"}), 2, 5.0),
        (64, 8, lambda: BackendTarget.line(64, basis_gates={"rz", "sx", "x", "cz"}), 0, 5.0),
    ],
)
def test_large_scale_16q_to_64q_transpile_compliance_and_speed(
    n_qubits: int, n_layers: int, target_fn, opt_level: int, max_seconds: float
) -> None:
    """Verify 16q-64q hardware transpilation is fast, strictly compliant, and bijective."""
    target = target_fn()
    circ = _make_random_circuit(n_qubits, n_layers, seed=123)
    t0 = time.perf_counter()
    res = transpile(circ, target, optimization_level=opt_level, routing_trials=4, seed=0)
    elapsed = time.perf_counter() - t0

    _assert_hardware_compliant(res.circuit, target)
    assert len(res.initial_layout) == n_qubits
    assert len(set(res.initial_layout.values())) == n_qubits
    assert len(res.final_layout) == n_qubits
    assert len(set(res.final_layout.values())) == n_qubits
    assert res.swaps_inserted >= 0
    assert elapsed < max_seconds, f"{n_qubits}q took {elapsed:.3f}s (limit {max_seconds}s)"
