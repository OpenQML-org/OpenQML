"""Correctness, numerical equivalence, and performance tests for error_mitigation."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.sim.dense import expectation as exact_expectation
from openqml.sim.density import density_matrix
from openqml.sim.error_mitigation import (
    M3ReadoutMitigator,
    NoisyDensityExecutor,
    SparsePauliLindbladModel,
    fold_circuit_unitary,
    mitigate_cdr,
    mitigate_pec,
    mitigate_readout_m3,
    mitigate_zne,
    pauli_twirl_circuit,
)


def _make_variational_circuit(n_qubits: int, layers: int = 2) -> Circuit:
    c = Circuit(n_qubits)
    for layer in range(layers):
        for q in range(n_qubits):
            c = c.ry(0.27 + 0.13 * q + 0.07 * layer, q)
            c = c.rz(0.19 * (q + 1) - 0.05 * layer, q)
        for q in range(0, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
    return c


def _dense_kron_assignment(cal_matrices: np.ndarray) -> np.ndarray:
    mat = cal_matrices[0]
    for q in range(1, cal_matrices.shape[0]):
        mat = np.kron(mat, cal_matrices[q])
    return mat


def _ref_exponential_zne(lam: np.ndarray, vals: np.ndarray, ses: np.ndarray) -> tuple[float, float, float]:
    """Scalar reference implementation of profile exponential ZNE."""
    w = 1.0 / np.maximum(ses * ses, 1e-12)
    w_sum = float(np.sum(w))
    mean_const = float(np.sum(w * vals) / w_sum)
    if np.ptp(vals) < 1e-12:
        w0_const = w / w_sum
        se0 = float(math.sqrt(float(np.sum((w0_const**2) * (ses**2))))) if np.any(ses > 0) else 0.0
        return mean_const, se0, 1.0

    X_lin = np.column_stack([np.ones_like(lam), lam])
    XtW_lin = X_lin.T * w
    proj_lin = np.linalg.solve(XtW_lin @ X_lin, XtW_lin)
    beta_lin = proj_lin @ vals
    val_lin = float(beta_lin[0])
    sse_lin = float(np.sum(w * (vals - X_lin @ beta_lin) ** 2))
    w0_lin = proj_lin[0]
    sse_const = float(np.sum(w * (vals - mean_const) ** 2))
    distinct = len(np.unique(np.round(lam, 12)))

    if distinct < 3:
        best_val, best_w0 = val_lin, w0_lin
    elif np.any(ses > 0) and sse_const <= len(lam):
        if sse_const - sse_lin < 1.0:
            best_val, best_w0 = mean_const, w / w_sum
        else:
            best_val, best_w0 = val_lin, w0_lin
    else:
        lam_min = float(np.min(lam))
        alpha_max = min(2.5, math.log(12.0) / max(lam_min, 1e-6))
        alphas = np.geomspace(1e-3, max(alpha_max, 2e-3), 120)
        best_sse = sse_lin
        best_val = val_lin
        best_w0 = w0_lin
        for alpha in alphas:
            basis = np.exp(-alpha * lam)
            X = np.column_stack([np.ones_like(lam), basis])
            XtW = X.T * w
            xtwx = XtW @ X
            if np.linalg.cond(xtwx) > 1e10:
                continue
            try:
                proj = np.linalg.solve(xtwx, XtW)
            except np.linalg.LinAlgError:
                continue
            w0 = proj[0] + proj[1]
            l1_amp = float(np.sum(np.abs(w0)))
            if l1_amp > 20.0:
                continue
            ab = proj @ vals
            resid = vals - (X @ ab)
            sse = float(np.sum(w * resid * resid))
            if sse_const > 0.0 and sse > 0.5 * sse_const and l1_amp > 4.0:
                continue
            if sse < best_sse:
                best_sse = sse
                best_val = float(ab[0] + ab[1])
                best_w0 = w0
    se0 = float(math.sqrt(float(np.sum((best_w0**2) * (ses**2))))) if np.any(ses > 0) else 0.0
    overhead = float(np.sum(np.abs(best_w0)) ** 2)
    return best_val, se0, overhead


def test_strict_lazy_imports_error_mitigation() -> None:
    code = """
import sys
import openqml
import openqml.sim
import openqml.sim.error_mitigation
forbidden = ("torch", "triton", "jax", "flax", "optax")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Eagerly imported forbidden modules: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


def test_noisy_density_executor_pauli_trace_exact_equivalence() -> None:
    c5 = _make_variational_circuit(5, layers=2)
    c5_alt = _make_variational_circuit(5, layers=1)
    observables = [
        PauliString("ZIZIZ", 1.25),
        PauliString("XYZYX", -0.8),
        PauliString("IIYYY", 0.6),
        Hamiltonian(
            [
                PauliString("ZZIII", 0.5),
                PauliString("IZZII", -0.35),
                PauliString("IIXXZ", 0.4),
                PauliString("IYIXY", -0.25),
                PauliString("IIIIZ", 0.7),
            ]
        ),
    ]
    executor = NoisyDensityExecutor(single_qubit_error=0.004, two_qubit_error=0.015, seed=13)
    batch = [c5, c5_alt, c5, c5_alt]

    for obs in observables:
        means, ses = executor.run_expectation(batch, obs, shots=None)
        assert np.all(ses == 0.0)
        obs_mat = executor._obs_matrix(obs, 5)
        for idx, circ in enumerate(batch):
            rho = np.asarray(density_matrix(executor._inject_noise(circ)), dtype=np.complex128)
            expected = float(np.real(np.trace(rho @ obs_mat)))
            assert abs(means[idx] - expected) < 1e-12


def test_noisy_density_executor_shots_reproducibility_with_dedup() -> None:
    c4 = _make_variational_circuit(4, layers=2)
    obs = Hamiltonian([PauliString("ZZII", 0.6), PauliString("IIXX", -0.4)])
    e1 = NoisyDensityExecutor(single_qubit_error=0.003, two_qubit_error=0.01, seed=99)
    e2 = NoisyDensityExecutor(single_qubit_error=0.003, two_qubit_error=0.01, seed=99)
    m1, s1 = e1.run_expectation([c4, c4, c4], obs, shots=2048)
    m2, s2 = e2.run_expectation([c4, c4, c4], obs, shots=2048)
    np.testing.assert_allclose(m1, m2, atol=1e-12)
    np.testing.assert_allclose(s1, s2, atol=1e-12)
    # Independent shot draws for duplicate circuits
    assert not np.allclose(m1[0], m1[1])


@pytest.mark.parametrize("strategy", ["global", "local_left", "local_random"])
@pytest.mark.parametrize("scale_factor", [1.0, 2.0, 3.0, 4.5])
def test_fold_circuit_unitary_preserves_noiseless_expectation(
    strategy: str, scale_factor: float
) -> None:
    c = (
        Circuit(3)
        .h(0)
        .rx(0.41, 1)
        .ry(-0.73, 2)
        .s(0)
        .t(1)
        .sx(2)
        .cx(0, 1)
        .cz(1, 2)
        .rz(0.55, 2)
        .sdg(0)
        .tdg(1)
        .sxdg(2)
        .swap(0, 2)
        .ccx(0, 1, 2)
    )
    obs = Hamiltonian([PauliString("ZZI", 0.5), PauliString("IXY", -0.35), PauliString("ZIZ", 0.2)])
    ref_val = float(exact_expectation(c, obs))
    folded, eff_scale = fold_circuit_unitary(c, scale_factor, strategy=strategy, seed=17)
    folded_val = float(exact_expectation(folded, obs))
    assert eff_scale >= 1.0
    assert abs(folded_val - ref_val) < 1e-12


def test_mitigate_zne_vectorized_extrapolators_match_reference() -> None:
    c = _make_variational_circuit(4, layers=2)
    obs = Hamiltonian([PauliString("ZZII", 0.5), PauliString("IIZZ", 0.5)])
    scales = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)

    class _DecayExec:
        def run_expectation(self, circuits, observable, *, shots=None):
            m = len(circuits)
            lams = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0][:m], dtype=np.float64)
            vals = 0.78 * np.exp(-0.22 * lams) + 0.08
            ses = np.linspace(0.004, 0.009, m)
            return vals, ses

    res_exp = mitigate_zne(
        c, obs, _DecayExec(), scale_factors=scales, extrapolator="exponential", seed=5
    )
    lam_eff = np.asarray(res_exp.diagnostics["effective_scales"], dtype=np.float64)
    vals_eff = np.asarray(res_exp.diagnostics["raw_values"], dtype=np.float64)
    ses_eff = np.linspace(0.004, 0.009, len(lam_eff))
    ref_val, ref_se, ref_ovh = _ref_exponential_zne(lam_eff, vals_eff, ses_eff)
    assert abs(res_exp.diagnostics["unclamped_value"] - ref_val) < 1e-12
    assert abs(res_exp.std_error - ref_se) < 1e-12
    assert abs(res_exp.sampling_overhead - ref_ovh) < 1e-12

    # Richardson exact polynomial recovery on quadratic decay
    class _PolyExec:
        def run_expectation(self, circuits, observable, *, shots=None):
            lams = np.array([1.0, 2.0, 3.0], dtype=np.float64)
            return 0.65 - 0.12 * lams + 0.02 * lams**2, np.full(3, 0.002)

    res_ric = mitigate_zne(c, obs, _PolyExec(), scale_factors=(1.0, 2.0, 3.0), extrapolator="richardson")
    assert abs(res_ric.value - 0.65) < 1e-12

    # Linear exact recovery on affine decay
    class _LinExec:
        def run_expectation(self, circuits, observable, *, shots=None):
            lams = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
            return 0.72 - 0.08 * lams, np.full(4, 0.003)

    res_lin = mitigate_zne(c, obs, _LinExec(), scale_factors=(1.0, 2.0, 3.0, 4.0), extrapolator="linear")
    assert abs(res_lin.value - 0.72) < 1e-12


def test_mitigate_pec_vectorized_matches_scalar_reference_exact() -> None:
    c = _make_variational_circuit(3, layers=2)
    obs = PauliString("ZZZ")
    model = SparsePauliLindbladModel(single_qubit_rates=(0.003, 0.002, 0.004), two_qubit_rate=0.005)
    executor = NoisyDensityExecutor(single_qubit_error=0.006, two_qubit_error=0.01, seed=11)

    res = mitigate_pec(c, obs, executor, model, num_samples=64, max_overhead=1e5, seed=123)

    # Scalar reference with identical seed and RNG order
    rng = np.random.default_rng(123)
    pauli_mul = {
        ("i", "i"): "i", ("i", "x"): "x", ("i", "y"): "y", ("i", "z"): "z",
        ("x", "i"): "x", ("x", "x"): "i", ("x", "y"): "z", ("x", "z"): "y",
        ("y", "i"): "y", ("y", "x"): "z", ("y", "y"): "i", ("y", "z"): "x",
        ("z", "i"): "z", ("z", "x"): "y", ("z", "y"): "x", ("z", "z"): "i",
    }
    op_channels = [model.layer_rates(op) for op in c.operations]
    gamma = math.exp(2.0 * sum(r for ch in op_channels for (_, _, r) in ch))
    ref_circuits = []
    ref_signs = np.empty(64, dtype=np.float64)
    for s_idx in range(64):
        sc = Circuit(c.num_qubits, num_clbits=c.num_clbits, global_phase=c.global_phase)
        sign = 1.0
        virt = set()
        for op, ch in zip(c.operations, op_channels, strict=False):
            sc = sc.append(op)
            net: dict[int, str] = {}
            for q, axis, rate in ch:
                if rng.random() < 0.5 * (1.0 - math.exp(-2.0 * rate)):
                    net[q] = pauli_mul[(net.get(q, "i"), axis)]
                    sign = -sign
            for q, axis in net.items():
                if axis != "i":
                    virt.add(len(sc.operations))
                    sc = sc.gate(axis, q)
        if virt:
            object.__setattr__(sc, "_pec_virtual_op_indices", frozenset(virt))
        ref_circuits.append(sc)
        ref_signs[s_idx] = sign

    ref_exec = NoisyDensityExecutor(single_qubit_error=0.006, two_qubit_error=0.01, seed=11)
    ref_unmit, _ = ref_exec.run_expectation([c], obs)
    ref_vals, _ = ref_exec.run_expectation(ref_circuits, obs)
    ref_weighted = gamma * ref_signs * ref_vals
    ref_est = float(np.mean(ref_weighted))
    ref_se = float(np.std(ref_weighted, ddof=1) / math.sqrt(64))

    assert abs(res.value - ref_est) < 1e-12
    assert abs(res.std_error - ref_se) < 1e-12
    assert abs(res.unmitigated_value - float(ref_unmit[0])) < 1e-12


def test_mitigate_cdr_exact_reproducibility_and_accuracy() -> None:
    c = _make_variational_circuit(4, layers=2)
    obs = Hamiltonian([PauliString("ZZII", 0.5), PauliString("IIZZ", 0.5)])
    e1 = NoisyDensityExecutor(single_qubit_error=0.005, two_qubit_error=0.02, seed=21)
    e2 = NoisyDensityExecutor(single_qubit_error=0.005, two_qubit_error=0.02, seed=21)
    r1 = mitigate_cdr(c, obs, e1, num_training_circuits=12, max_non_clifford=2, seed=21)
    r2 = mitigate_cdr(c, obs, e2, num_training_circuits=12, max_non_clifford=2, seed=21)
    assert abs(r1.value - r2.value) < 1e-12
    assert abs(r1.std_error - r2.std_error) < 1e-12
    exact = float(exact_expectation(c, obs))
    assert abs(r1.value - exact) < abs(r1.unmitigated_value - exact)


@pytest.mark.parametrize("n_qubits", [4, 6, 8])
def test_m3_readout_mitigation_exact_equivalence_vs_dense(n_qubits: int) -> None:
    rng = np.random.default_rng(100 + n_qubits)
    # Build per-qubit asymmetric readout confusion matrices
    cal = np.empty((n_qubits, 2, 2), dtype=np.float64)
    for q in range(n_qubits):
        p01 = rng.uniform(0.01, 0.06)
        p10 = rng.uniform(0.01, 0.08)
        cal[q] = [[1.0 - p10, p01], [p10, 1.0 - p01]]

    # Generate true distribution and apply exact dense readout noise
    dim = 1 << n_qubits
    p_true = rng.dirichlet(np.ones(dim))
    full_a = _dense_kron_assignment(cal)
    p_noisy = full_a @ p_true

    # 1. Full subspace: direct and iterative M3 must recover p_true to atol=1e-10
    bitmasks = np.arange(dim, dtype=np.uint64)
    mit = M3ReadoutMitigator(cal)
    _, p_direct = mit.apply((bitmasks, p_noisy), method="direct", return_bitmasks=True)
    _, p_iter = mit.apply((bitmasks, p_noisy), method="iterative", tol=1e-12, return_bitmasks=True)
    np.testing.assert_allclose(p_direct, p_true, atol=1e-10)
    np.testing.assert_allclose(p_iter, p_true, atol=1e-10)

    # 2. Dict interface parity
    fmt = f"0{n_qubits}b"
    counts_dict = {format(i, fmt): float(p_noisy[i]) for i in range(dim)}
    out_dict = mitigate_readout_m3(counts_dict, cal, method="direct")
    for i in range(dim):
        assert abs(out_dict[format(i, fmt)] - p_true[i]) < 1e-10

    # 3. Exact tensor-product expectation on diagonal Hamiltonian
    z0 = "Z" + "I" * (n_qubits - 1)
    zz = "ZZ" + "I" * (n_qubits - 2)
    zlast = "I" * (n_qubits - 1) + "Z"
    ham = Hamiltonian([PauliString(z0, 0.7), PauliString(zz, -0.45), PauliString(zlast, 0.3)])
    exp_m3 = mit.expectation((bitmasks, p_noisy), ham)

    # Dense exact expectation on p_true
    exp_ref = 0.0
    for term in ham.terms:
        signs = np.ones(dim, dtype=np.float64)
        for q, ch in enumerate(term.paulis):
            if ch == "Z":
                bit = (bitmasks >> np.uint64(n_qubits - 1 - q)) & np.uint64(1)
                signs *= np.where(bit == 1, -1.0, 1.0)
        exp_ref += float(np.real(term.coefficient)) * float(np.dot(p_true, signs))
    assert abs(exp_m3 - exp_ref) < 1e-12


def test_m3_readout_high_qubit_sparse_subspace_and_simplex_projection() -> None:
    n_qubits = 32
    rng = np.random.default_rng(77)
    cal = np.empty((n_qubits, 2, 2), dtype=np.float64)
    for q in range(n_qubits):
        cal[q] = [[0.97, 0.02], [0.03, 0.98]]

    # 128 observed bitstrings out of 2^32 (~4.3 billion) states
    bitmasks = rng.integers(0, 1 << n_qubits, size=128, dtype=np.uint64)
    bitmasks = np.unique(bitmasks)
    counts = rng.integers(1, 500, size=bitmasks.size).astype(np.float64)

    mit = M3ReadoutMitigator(cal)
    t0 = time.perf_counter()
    _, p_direct = mit.apply((bitmasks, counts), method="direct", return_bitmasks=True)
    _, p_iter = mit.apply((bitmasks, counts), method="iterative", tol=1e-11, return_bitmasks=True)
    _, p_proj = mit.apply(
        (bitmasks, counts), method="direct", project_simplex=True, return_bitmasks=True
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    np.testing.assert_allclose(p_direct, p_iter, atol=1e-9)
    assert np.all(p_proj >= -1e-15)
    assert abs(float(np.sum(p_proj)) - 1.0) < 1e-12
    assert elapsed_ms < 2000.0

    # Validation checks
    with pytest.raises(ValidationError):
        mit.expectation((bitmasks, counts), PauliString("X" + "I" * (n_qubits - 1)))
    bad_cal = np.array([[[0.5, 0.5], [0.5, 0.5]]])
    with pytest.raises(ValidationError):
        M3ReadoutMitigator(bad_cal)


def test_pauli_twirl_circuit_exact_clifford_conjugation_and_preservation() -> None:
    # Verify all 64 (gate, P0, P1) conjugation entries via exact 4x4 matrices
    paulis = {
        0: np.eye(2, dtype=np.complex128),
        1: np.array([[0, 1], [1, 0]], dtype=np.complex128),
        2: np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        3: np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    gates = {
        "cx": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128),
        "cz": np.diag([1, 1, 1, -1]).astype(np.complex128),
        "cy": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]], dtype=np.complex128),
        "swap": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128),
    }
    from openqml.sim.error_mitigation import _TWIRL_TABLES

    for gname, gmat in gates.items():
        tbl = _TWIRL_TABLES[gname]
        for p0 in range(4):
            for p1 in range(4):
                q0, q1 = int(tbl[p0, p1, 0]), int(tbl[p0, p1, 1])
                pre = np.kron(paulis[p0], paulis[p1])
                post = np.kron(paulis[q0], paulis[q1])
                prod = post @ gmat @ pre
                # Must equal gmat up to global phase (+1, -1, +i, -i)
                overlap = np.vdot(gmat, prod) / 4.0
                assert abs(abs(overlap) - 1.0) < 1e-12
                np.testing.assert_allclose(prod, overlap * gmat, atol=1e-12)

    # End-to-end circuit preservation across cx, cz, cy, swap
    c = (
        Circuit(4)
        .ry(0.5, 0)
        .rx(0.7, 1)
        .rz(-0.3, 2)
        .h(3)
        .cx(0, 1)
        .cz(1, 2)
        .cy(2, 3)
        .swap(0, 3)
        .ry(0.4, 2)
    )
    obs = Hamiltonian([PauliString("ZZII", 0.5), PauliString("IXYZ", -0.35), PauliString("IIZZ", 0.4)])
    ref_val = float(exact_expectation(c, obs))
    twirled = pauli_twirl_circuit(c, num_samples=16, seed=42)
    assert len(twirled) == 16
    for tc in twirled:
        assert abs(float(exact_expectation(tc, obs)) - ref_val) < 1e-12


def test_perf_mitigation_hot_paths_budget() -> None:
    c_deep = _make_variational_circuit(6, layers=10)
    obs6 = Hamiltonian([PauliString("ZZIIII", 0.5), PauliString("IIZZII", 0.4), PauliString("IIIIZZ", 0.6)])

    class _MockExec:
        def run_expectation(self, circuits, observable, *, shots=None):
            m = len(circuits)
            vals = np.array([0.85 * np.exp(-0.18 * (1.0 + i * 0.5)) + 0.05 for i in range(m)])
            return vals, np.full(m, 0.005)

    t0 = time.perf_counter()
    mitigate_zne(
        c_deep,
        obs6,
        _MockExec(),
        scale_factors=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0),
        extrapolator="exponential",
    )
    zne_ms = (time.perf_counter() - t0) * 1000.0
    assert zne_ms < 500.0

    model = SparsePauliLindbladModel(single_qubit_rates=(0.0005, 0.0005, 0.0005), two_qubit_rate=0.001)
    t0 = time.perf_counter()
    mitigate_pec(
        _make_variational_circuit(6, layers=2),
        PauliString("ZZZZZZ"),
        _MockExec(),
        model,
        num_samples=256,
        max_overhead=1e4,
        seed=7,
    )
    pec_ms = (time.perf_counter() - t0) * 1000.0
    assert pec_ms < 500.0

    t0 = time.perf_counter()
    twirled = pauli_twirl_circuit(c_deep, num_samples=64, seed=7)
    twirl_ms = (time.perf_counter() - t0) * 1000.0
    assert len(twirled) == 64
    assert twirl_ms < 500.0
