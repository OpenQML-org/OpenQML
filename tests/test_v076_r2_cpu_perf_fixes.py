"""
Regression tests for Round-2 CPU C99 memory safety, validation, dla._pauli_mul, and density fast
paths.
"""

from __future__ import annotations

import numpy as np
import pytest

from openqml import Circuit, Hamiltonian, PauliString, SparsePauliString
from openqml.ir.dla import _SINGLE_MUL, _XZ_TO_PAULI, _pauli_mul

ck = pytest.importorskip("openqml.sim._cpu_kernels")
from openqml.sim import density as density_sim  # noqa: E402
from openqml.sim.dense import _TensorOps  # noqa: E402

# ---------------------------------------------------------------------------
# 1. C99 overlap() guards across all 6 kernels (+ density_pauli_expectation_batch)
# ---------------------------------------------------------------------------


def test_mps_pauli_expectation_batch_overlap_rejected():
    site0 = np.array([[[1.0 + 0j], [0.0 + 0j]]], dtype=np.complex128)
    raw = np.zeros(16, dtype=np.float64)
    starts = raw[:4].view(np.int32)[:8]
    starts[:] = 0
    stops = np.ones(8, dtype=np.int32)
    codes = np.full((8, 1), 3, dtype=np.int32)
    out = raw[:8]

    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.mps_pauli_expectation_batch([site0], codes, starts, stops, out)

    # out overlapping codes
    raw2 = np.zeros(16, dtype=np.float64)
    codes2 = raw2[:4].view(np.int32)[:8].reshape(8, 1)
    codes2[:] = 3
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.mps_pauli_expectation_batch([site0], codes2, np.zeros(8, np.int32), stops, raw2[:8])

    # out overlapping a site buffer
    raw3 = np.zeros(4, dtype=np.complex128)
    site_alias = raw3[:2].reshape(1, 2, 1)
    site_alias[0, 0, 0] = 1.0
    out_alias = raw3.view(np.float64)[:1]
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.mps_pauli_expectation_batch(
            [site_alias],
            np.array([[3]], np.int32),
            np.array([0], np.int32),
            np.array([1], np.int32),
            out_alias,
        )


def test_shadow_pauli_expectation_batch_overlap_rejected():
    bases = np.full((4, 2), 2, dtype=np.int8)
    outcomes = np.zeros((4, 2), dtype=np.int8)
    p_off = np.array([0, 1], dtype=np.int32)
    p_q = np.array([0], dtype=np.int32)
    p_ax = np.array([2], dtype=np.int8)

    # out_val == out_err
    ov = np.zeros(1, dtype=np.float64)
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.shadow_pauli_expectation_batch(bases, outcomes, p_off, p_q, p_ax, 1, ov, ov)

    # out_val overlaps p_q
    raw = np.zeros(16, dtype=np.float64)
    pq_al = raw[:4].view(np.int32)[:4]
    pq_al[:] = 0
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.shadow_pauli_expectation_batch(
            bases,
            outcomes,
            np.array([0, 1, 2, 3, 4], np.int32),
            pq_al,
            np.full(4, 2, np.int8),
            1,
            raw[:4],
            np.zeros(4, np.float64),
        )

    # out_err overlaps outcomes
    raw2 = np.zeros(4, dtype=np.float64)
    out_al = raw2.view(np.int8)[:8].reshape(4, 2)
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.shadow_pauli_expectation_batch(
            bases, out_al, p_off, p_q, p_ax, 1, np.zeros(1, np.float64), raw2[:1]
        )


def test_nqs_rbm_local_energy_batch_overlap_rejected():
    raw = np.zeros(16, dtype=np.complex128)
    f_idx = raw[:2].view(np.int32)[:2]
    f_idx[:] = 0
    spins = np.ones((4, 2), dtype=np.float64)
    a = np.zeros(2, dtype=np.complex128)
    w = np.ones((2, 1), dtype=np.complex128)
    th = np.ones((4, 1), dtype=np.complex128)
    l2c = np.ones((4, 1), dtype=np.complex128)
    coeffs = np.array([1.0 + 0j, 1.0 + 0j], dtype=np.complex128)
    z_off = np.array([0, 0, 0], dtype=np.int32)
    z_idx = np.array([], dtype=np.int32)
    y_off = np.array([0, 0, 0], dtype=np.int32)
    y_idx = np.array([], dtype=np.int32)
    f_off = np.array([0, 1, 2], dtype=np.int32)

    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.nqs_rbm_local_energy_batch(
            spins, a, w, th, l2c, coeffs, z_off, z_idx, y_off, y_idx, f_off, f_idx, raw[:4]
        )

    # out overlaps theta
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.nqs_rbm_local_energy_batch(
            spins,
            a,
            w,
            th,
            l2c,
            coeffs,
            z_off,
            z_idx,
            y_off,
            y_idx,
            f_off,
            np.array([0, 1], np.int32),
            th[:, 0],
        )


def test_adjoint_vjp_tape_overlap_rejected():
    s = np.tile(
        np.array([0.6 + 0.1j, 0.3 - 0.2j, -0.4 + 0.5j, 0.2 + 0.6j], dtype=np.complex128), (2, 1)
    )
    c = np.tile(
        np.array([0.1 - 0.4j, 0.5 + 0.2j, 0.3 + 0.1j, -0.2 + 0.5j], dtype=np.complex128), (2, 1)
    )
    types = np.array([1, 1, 1, 1], dtype=np.int32)
    arities = np.array([1, 1, 1, 1], dtype=np.int32)
    qubits = np.array([[0, 0], [0, 0], [0, 0], [0, 0]], dtype=np.int32)
    mats = np.array([1, 0, 0, 1], dtype=np.complex128)
    offsets = np.zeros(4, dtype=np.int64)
    grads = np.zeros((2, 4), dtype=np.float64)

    # state == costate
    s_same = s.copy()
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.adjoint_vjp_tape(s_same, s_same, types, arities, qubits, mats, offsets, grads)

    # grads overlaps offsets
    raw = np.zeros(16, dtype=np.float64)
    offsets_al = raw[4:8].view(np.int64)
    offsets_al[:] = 0
    grads_al = raw[:8].reshape(2, 4)
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.adjoint_vjp_tape(s.copy(), c.copy(), types, arities, qubits, mats, offsets_al, grads_al)

    # grads overlaps state
    s_buf = s.copy()
    grads_s = s_buf.view(np.float64).ravel()[:8].reshape(2, 4)
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.adjoint_vjp_tape(s_buf, c.copy(), types, arities, qubits, mats, offsets, grads_s)


def test_clifford_propagate_tape_overlap_rejected():
    g = np.array([9], dtype=np.int32)
    q0 = np.array([0], dtype=np.int32)
    q1 = np.array([1], dtype=np.int32)

    # x == z
    xz = np.array([[1], [0]], dtype=np.uint64)
    s = np.array([0], dtype=np.uint64)
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.clifford_propagate_tape(xz, xz, s, g, q0, q1, False)

    # x overlaps s
    raw = np.zeros(4, dtype=np.uint64)
    x = raw[:2].reshape(2, 1)
    z = np.zeros((2, 1), dtype=np.uint64)
    s_al = raw[1:2]
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.clifford_propagate_tape(x, z, s_al, g, q0, q1, False)

    # z overlaps g
    raw2 = np.zeros(4, dtype=np.uint64)
    z2 = raw2[:2].reshape(2, 1)
    g_al = raw2.view(np.int32)[:1]
    g_al[0] = 4
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.clifford_propagate_tape(
            np.zeros((2, 1), np.uint64), z2, np.zeros(1, np.uint64), g_al, q0, q1, False
        )


def test_clifford_measure_tableau_z_overlap_rejected():
    g = np.array([0], dtype=np.int32)
    q0 = np.array([0], dtype=np.int32)
    q1 = np.array([0], dtype=np.int32)
    mq = np.array([0], dtype=np.int32)
    rb = np.array([0], dtype=np.uint8)

    # out == rb
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.clifford_measure_tableau_z(2, g, q0, q1, mq, rb, rb)

    # out overlaps g
    out_al = g.view(np.uint8)[:1]
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.clifford_measure_tableau_z(2, g, q0, q1, mq, rb, out_al)


def test_density_pauli_expectation_batch_overlap_rejected():
    raw = np.zeros(16, dtype=np.complex128)
    rho = raw[:4].reshape(2, 2)
    rho[0, 0] = 1.0
    out_al = raw.view(np.float64)[:1]
    with pytest.raises(ValueError, match="[Oo]verlap"):
        ck.density_pauli_expectation_batch(
            rho,
            np.array([0], np.uint64),
            np.array([1], np.uint64),
            np.array([0], np.uint32),
            out_al,
        )


# ---------------------------------------------------------------------------
# 2. C99 validation & overflow guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_code", [-1, -5, 9, 99])
def test_clifford_measure_tableau_z_rejects_invalid_gate_codes(bad_code):
    g = np.array([bad_code], dtype=np.int32)
    q0 = np.array([0], dtype=np.int32)
    q1 = np.array([0], dtype=np.int32)
    mq = np.array([0], dtype=np.int32)
    rb = np.array([0], dtype=np.uint8)
    out = np.zeros(1, dtype=np.uint8)
    with pytest.raises(ValueError, match="gate code"):
        ck.clifford_measure_tableau_z(2, g, q0, q1, mq, rb, out)


@pytest.mark.parametrize("bad_buf", ["spins", "a", "w", "theta", "l2c", "coeffs"])
@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_nqs_rbm_local_energy_batch_rejects_nonfinite(bad_buf, bad_val):
    args = {
        "spins": np.array([[1.0, -1.0]], dtype=np.float64),
        "a": np.array([0.1 + 0.0j, 0.2 + 0.0j], dtype=np.complex128),
        "w": np.ones((2, 1), dtype=np.complex128),
        "theta": np.ones((1, 1), dtype=np.complex128),
        "l2c": np.ones((1, 1), dtype=np.complex128),
        "coeffs": np.array([1.0 + 0j], dtype=np.complex128),
    }
    args[bad_buf].flat[0] = bad_val
    out_e = np.zeros(1, dtype=np.complex128)
    with pytest.raises(ValueError, match="finite"):
        ck.nqs_rbm_local_energy_batch(
            args["spins"],
            args["a"],
            args["w"],
            args["theta"],
            args["l2c"],
            args["coeffs"],
            np.array([0, 0], np.int32),
            np.array([], np.int32),
            np.array([0, 0], np.int32),
            np.array([], np.int32),
            np.array([0, 1], np.int32),
            np.array([1], np.int32),
            out_e,
        )


def test_shadow_pauli_expectation_batch_weight_overflow_guard():
    for w_bad in (647, 700):
        bases = np.full((4, w_bad), 2, dtype=np.int8)
        outcomes = np.zeros((4, w_bad), dtype=np.int8)
        ov = np.zeros(1, dtype=np.float64)
        oe = np.zeros(1, dtype=np.float64)
        with pytest.raises(ValueError, match="finite precision"):
            ck.shadow_pauli_expectation_batch(
                bases,
                outcomes,
                np.array([0, w_bad], np.int32),
                np.arange(w_bad, dtype=np.int32),
                np.full(w_bad, 2, np.int8),
                1,
                ov,
                oe,
            )

    # Boundary w = 646 and large w = 400 (where 3^(2w) would overflow if unscaled) remain finite!
    for w_ok in (400, 646):
        bases = np.full((4, w_ok), 2, dtype=np.int8)
        outcomes = np.zeros((4, w_ok), dtype=np.int8)
        outcomes[0, 0] = 1  # non-zero variance
        ov = np.zeros(1, dtype=np.float64)
        oe = np.zeros(1, dtype=np.float64)
        ck.shadow_pauli_expectation_batch(
            bases,
            outcomes,
            np.array([0, w_ok], np.int32),
            np.arange(w_ok, dtype=np.int32),
            np.full(w_ok, 2, np.int8),
            1,
            ov,
            oe,
        )
        assert np.isfinite(ov[0]) and np.isfinite(oe[0]) and oe[0] > 0.0


# ---------------------------------------------------------------------------
# 3. O(1) bit-parallel _pauli_mul exactness across 1q, 2q, 3q, and 50q
# ---------------------------------------------------------------------------


def _ref_pauli_mul(key_a: tuple[int, int], key_b: tuple[int, int], num_qubits: int):
    xa, za = key_a
    xb, zb = key_b
    phase = 1.0 + 0.0j
    for i in range(num_qubits):
        pa = _XZ_TO_PAULI[((xa >> i) & 1, (za >> i) & 1)]
        pb = _XZ_TO_PAULI[((xb >> i) & 1, (zb >> i) & 1)]
        p, _ = _SINGLE_MUL[(pa, pb)]
        phase *= p
    return phase, (xa ^ xb, za ^ zb)


@pytest.mark.parametrize("n_qubits", [1, 2, 3])
def test_pauli_mul_exhaustive_small_n(n_qubits):
    n_ops = 1 << n_qubits
    keys = [(x, z) for x in range(n_ops) for z in range(n_ops)]
    for ka in keys:
        for kb in keys:
            assert _pauli_mul(ka, kb, n_qubits) == _ref_pauli_mul(ka, kb, n_qubits)


def test_pauli_mul_random_50q():
    rng = np.random.default_rng(42)
    for _ in range(5000):
        ka = (int(rng.integers(0, 1 << 50)), int(rng.integers(0, 1 << 50)))
        kb = (int(rng.integers(0, 1 << 50)), int(rng.integers(0, 1 << 50)))
        assert _pauli_mul(ka, kb, 50) == _ref_pauli_mul(ka, kb, 50)


# ---------------------------------------------------------------------------
# 4. density.py C99 bit_flip/phase_flip fast paths & batched Pauli expectations
# ---------------------------------------------------------------------------


def _random_density(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return np.ascontiguousarray(rho / np.trace(rho), dtype=np.complex128)


def _apply_kraus_ref(
    rho: np.ndarray, kraus: tuple[np.ndarray, ...], qubit: int, n: int
) -> np.ndarray:
    out = np.zeros_like(rho)
    for k in kraus:
        full = np.array([[1.0 + 0j]])
        for q in range(n):
            full = np.kron(full, k if q == qubit else np.eye(2, dtype=np.complex128))
        out += full @ rho @ full.conj().T
    return out


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("p", [0.0, 0.1, 0.37, 0.5, 0.73, 1.0])
def test_c99_bit_flip_and_phase_flip_exact_vs_kraus(n, p):
    rho0 = _random_density(n, seed=100 * n + int(p * 100))
    x_mat = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    z_mat = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    eye2 = np.eye(2, dtype=np.complex128)
    k_bf = (np.sqrt(1.0 - p) * eye2, np.sqrt(p) * x_mat)
    k_pf = (np.sqrt(1.0 - p) * eye2, np.sqrt(p) * z_mat)

    for q in range(n):
        bit_shift = n - 1 - q
        rho_bf = rho0.copy()
        ck.apply_bit_flip_density_1q(rho_bf, bit_shift, p, False)
        np.testing.assert_allclose(rho_bf, _apply_kraus_ref(rho0, k_bf, q, n), atol=1e-13)

        rho_pf = rho0.copy()
        ck.apply_phase_flip_density_1q(rho_pf, bit_shift, p, False)
        np.testing.assert_allclose(rho_pf, _apply_kraus_ref(rho0, k_pf, q, n), atol=1e-13)


def test_c99_bit_flip_and_phase_flip_validation():
    rho = _random_density(2, seed=7)
    for fn in (ck.apply_bit_flip_density_1q, ck.apply_phase_flip_density_1q):
        for bad_p in (-0.1, 1.1, np.nan, np.inf):
            with pytest.raises(ValueError):
                fn(rho.copy(), 0, bad_p)
        for bad_shift in (-1, 2, 62):
            with pytest.raises(ValueError):
                fn(rho.copy(), bad_shift, 0.1)
        bad_rho = rho.copy()
        bad_rho[0, 1] = np.nan
        with pytest.raises(ValueError):
            fn(bad_rho, 0, 0.1, False)


@pytest.mark.parametrize("p", [0.0, 0.25, 0.5, 0.85, 1.0])
def test_density_matrix_bit_flip_and_phase_flip_end_to_end(p):
    c_bf = Circuit(3).h(0).cx(0, 1).ry(0.7, 2).bit_flip(p, 0).bit_flip(p, 2)
    c_pf = Circuit(3).h(0).cx(0, 1).ry(0.7, 2).phase_flip(p, 1).phase_flip(p, 2)

    # Compare C99 fast path vs pure-Python Kraus reference
    rho_bf_fast = density_sim.density_matrix(c_bf, backend="numpy")
    rho_pf_fast = density_sim.density_matrix(c_pf, backend="numpy")

    orig_ck = density_sim._cpu_kernels
    try:
        density_sim._cpu_kernels = None
        rho_bf_ref = density_sim.density_matrix(c_bf, backend="numpy")
        rho_pf_ref = density_sim.density_matrix(c_pf, backend="numpy")
    finally:
        density_sim._cpu_kernels = orig_ck

    np.testing.assert_allclose(rho_bf_fast, rho_bf_ref, atol=1e-13)
    np.testing.assert_allclose(rho_pf_fast, rho_pf_ref, atol=1e-13)


def test_expectations_from_density_batched_c99_matches_reference():
    c = Circuit(4).h(0).cx(0, 1).ry(0.6, 2).rz(-0.4, 3).cx(2, 3).depolarizing(0.05, 1)
    rho = density_sim.density_matrix(c, backend="numpy")
    ops = _TensorOps("numpy")

    observables = [
        PauliString("IIII", 1.0),
        PauliString("ZIII", 1.0),
        PauliString("XYZI", 1.0),
        PauliString("YYXX", 0.5),
        SparsePauliString(4, ((0, "X"), (3, "Y")), -1.25),
        Hamiltonian(
            (PauliString("ZIZI", 0.7), PauliString("XXII", -0.3), PauliString("YYYY", 0.0))
        ),
    ]

    fast_vals = density_sim._expectations_from_density(rho, observables, 4, ops)

    orig_ck = density_sim._cpu_kernels
    try:
        density_sim._cpu_kernels = None
        ref_vals = density_sim._expectations_from_density(rho, observables, 4, ops)
    finally:
        density_sim._cpu_kernels = orig_ck

    np.testing.assert_allclose(fast_vals, ref_vals, atol=1e-13)
