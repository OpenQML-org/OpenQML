"""v0.76.2 CPU, C99 native kernel safety, and performance regression tests."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import openqml as qml
from openqml.errors import ResourceError, ValidationError
from openqml.ir.parameters import Expression, Parameter, _checked
from openqml.runtime.backends import ExecutionOptions
from openqml.sim import _cpu_kernels as ck
from openqml.sim import adaptive, batch, dense

# ---------------------------------------------------------------------------
# 1. csr_chebyshev_expm_batch OOB & overlap guards
# ---------------------------------------------------------------------------


def test_csr_chebyshev_oob_and_overlap_guards():
    data = np.array([1.0], dtype=np.float64)
    x = np.ones((2, 2), dtype=np.complex128)
    coeffs = np.array([1.0, 0.5], dtype=np.complex128)
    out = np.zeros((2, 2), dtype=np.complex128)

    # Column index >= n
    with pytest.raises(ValueError, match="column index"):
        ck.csr_chebyshev_expm_batch(
            np.array([0, 1, 1], dtype=np.int32),
            np.array([2], dtype=np.int32),
            data,
            x,
            coeffs,
            out,
        )

    # Column index < 0
    with pytest.raises(ValueError, match="column index"):
        ck.csr_chebyshev_expm_batch(
            np.array([0, 1, 1], dtype=np.int32),
            np.array([-1], dtype=np.int32),
            data,
            x,
            coeffs,
            out,
        )

    # indptr[0] < 0
    with pytest.raises(ValueError, match="indptr"):
        ck.csr_chebyshev_expm_batch(
            np.array([-1, 1, 1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            data,
            x,
            coeffs,
            out,
        )

    # Non-decreasing indptr violation
    with pytest.raises(ValueError, match="indptr"):
        ck.csr_chebyshev_expm_batch(
            np.array([0, 1, 0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            data,
            x,
            coeffs,
            out,
        )

    # indptr[n] > nnz
    with pytest.raises(ValueError, match="indptr"):
        ck.csr_chebyshev_expm_batch(
            np.array([0, 1, 5], dtype=np.int32),
            np.array([0], dtype=np.int32),
            data,
            x,
            coeffs,
            out,
        )

    # Overlap out with coeffs
    buf = np.ones((2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match="overlapping"):
        ck.csr_chebyshev_expm_batch(
            np.array([0, 1, 1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            data,
            x,
            buf[0],
            buf,
        )

    # Overlap out with data (view as float64)
    buf2 = np.ones((2, 2), dtype=np.complex128)
    data_alias = buf2.view(np.float64).ravel()[:1]
    with pytest.raises(ValueError, match="overlapping"):
        ck.csr_chebyshev_expm_batch(
            np.array([0, 1, 1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            data_alias,
            x,
            coeffs,
            buf2,
        )

    # Valid call matches exact T_0(A)X + c1*T_1(A)X + c2*(2*A*T_1(A)X - T_0(A)X)
    A = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    indptr = np.array([0, 1, 2], dtype=np.int32)
    indices = np.array([1, 0], dtype=np.int32)
    vals = np.array([0.5, 0.5], dtype=np.float64)
    x_in = np.array([[1.0 + 0.5j, -0.3j], [0.2, 0.7 - 0.1j]], dtype=np.complex128)
    c_in = np.array([1.0, -1j, -0.5], dtype=np.complex128)
    out_ok = np.zeros_like(x_in)
    ck.csr_chebyshev_expm_batch(indptr, indices, vals, x_in, c_in, out_ok)
    t0 = x_in
    t1 = A @ t0
    t2 = 2.0 * (A @ t1) - t0
    expected = c_in[0] * t0 + c_in[1] * t1 + c_in[2] * t2
    np.testing.assert_allclose(out_ok, expected, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Systemic buffer type-confusion guards across all 10 C99 kernels
# ---------------------------------------------------------------------------


def test_c99_buffer_type_confusion_guards():
    # 2.1 mps_pauli_expectation_batch
    sites = [np.ones((1, 2, 1), dtype=np.complex128), np.ones((1, 2, 1), dtype=np.complex128)]
    with pytest.raises(ValueError):
        ck.mps_pauli_expectation_batch(
            sites,
            np.array([[1.0, 2.0]], dtype=np.float32),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.zeros(1, dtype=np.float64),
        )
    with pytest.raises(ValueError):
        ck.mps_pauli_expectation_batch(
            sites,
            np.array([[1, 2]], dtype=np.uint32),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.zeros(1, dtype=np.float64),
        )

    # 2.2 clifford_propagate_tape
    with pytest.raises(ValueError):
        ck.clifford_propagate_tape(
            np.zeros((2, 1), dtype=np.float64),
            np.zeros((2, 1), dtype=np.uint64),
            np.zeros(1, dtype=np.uint64),
            np.array([1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
        )
    with pytest.raises(ValueError):
        ck.clifford_propagate_tape(
            np.zeros((2, 1), dtype=np.uint64),
            np.zeros((2, 1), dtype=np.uint64),
            np.zeros(1, dtype=np.uint64),
            np.array([1.0], dtype=np.float32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
        )

    # 2.3 execute_gate_tape
    st = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    mats = np.eye(2, dtype=np.complex128).ravel()
    with pytest.raises(ValueError):
        ck.execute_gate_tape(
            st,
            np.array([1.0], dtype=np.float32),
            np.zeros((1, 4), dtype=np.int32),
            mats,
            np.zeros(1, dtype=np.int64),
        )
    with pytest.raises(ValueError):
        ck.execute_gate_tape(
            st,
            np.array([1], dtype=np.int32),
            np.zeros((1, 4), dtype=np.int32),
            mats,
            np.zeros(1, dtype=np.float64),
        )

    # 2.4 adjoint_vjp_tape
    st2 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.complex128)
    co2 = st2.copy()
    grads = np.zeros((1, 1), dtype=np.float64)
    with pytest.raises(ValueError):
        ck.adjoint_vjp_tape(
            st2,
            co2,
            np.array([1.0], dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.zeros((1, 2), dtype=np.int32),
            mats,
            np.zeros(1, dtype=np.int64),
            grads,
        )
    with pytest.raises(ValueError):
        ck.adjoint_vjp_tape(
            st2,
            co2,
            np.array([1], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.zeros((1, 2), dtype=np.int32),
            mats,
            np.zeros(1, dtype=np.float64),
            grads,
        )

    # 2.5 apply_phase_table
    with pytest.raises(ValueError):
        ck.apply_phase_table(
            np.ones(4, dtype=np.complex128),
            np.array([0.0], dtype=np.float32),
            np.array([1.0, -1.0], dtype=np.complex128),
        )
    with pytest.raises(ValueError):
        ck.apply_phase_table(
            np.ones(4, dtype=np.complex128),
            np.array([0], dtype=np.uint32),
            np.array([1.0, -1.0], dtype=np.complex128),
        )

    # 2.6 nqs_rbm_local_energy_batch
    with pytest.raises(ValueError):
        ck.nqs_rbm_local_energy_batch(
            np.ones((1, 2), dtype=np.float64),
            np.zeros(2, dtype=np.complex128),
            np.zeros((2, 2), dtype=np.complex128),
            np.zeros((1, 2), dtype=np.complex128),
            np.zeros((1, 2), dtype=np.complex128),
            np.ones(1, dtype=np.complex128),
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0], dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.array([0, 0], dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(1, dtype=np.complex128),
        )

    # 2.7 shadow_pauli_expectation_batch (int8 expected; reject uint8 / bool / float32)
    with pytest.raises(ValueError):
        ck.shadow_pauli_expectation_batch(
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.int8),
            np.array([0, 1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([2], dtype=np.int8),
            1,
            np.zeros(1, dtype=np.float64),
            np.zeros(1, dtype=np.float64),
        )
    with pytest.raises(ValueError):
        ck.shadow_pauli_expectation_batch(
            np.zeros((2, 2), dtype=np.int8),
            np.zeros((2, 2), dtype=np.bool_),
            np.array([0, 1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([2], dtype=np.int8),
            1,
            np.zeros(1, dtype=np.float64),
            np.zeros(1, dtype=np.float64),
        )

    # 2.8 clifford_measure_tableau_z (uint8 expected for rb/out; reject int8/bool/float32)
    with pytest.raises(ValueError):
        ck.clifford_measure_tableau_z(
            2,
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int8),
            np.zeros(1, dtype=np.uint8),
        )
    with pytest.raises(ValueError):
        ck.clifford_measure_tableau_z(
            2,
            np.array([0.0], dtype=np.float32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.uint8),
            np.zeros(1, dtype=np.uint8),
        )

    # 2.9 simulated_bifurcation_ising_batch (int8 expected for spins; reject uint8/bool)
    J = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    h = np.array([0.1, -0.1], dtype=np.float64)
    with pytest.raises(ValueError):
        ck.simulated_bifurcation_ising_batch(
            J,
            h,
            np.zeros((2, 2), dtype=np.float64),
            np.zeros((2, 2), dtype=np.float64),
            0.1,
            1.0,
            1.0,
            5,
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros(2, dtype=np.float64),
        )

    # 2.10 csr_chebyshev_expm_batch (int32 expected; reject float32/uint32)
    with pytest.raises(ValueError):
        ck.csr_chebyshev_expm_batch(
            np.array([0.0, 1.0, 1.0], dtype=np.float32),
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            np.ones((2, 2), dtype=np.complex128),
            np.array([1.0, 1.0], dtype=np.complex128),
            np.zeros((2, 2), dtype=np.complex128),
        )


# ---------------------------------------------------------------------------
# 3. simulated_bifurcation_ising_batch NaN/Inf & x/y overlap guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dt,a0,c0",
    [
        (float("nan"), 1.0, 1.0),
        (float("inf"), 1.0, 1.0),
        (-0.1, 1.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.1, float("nan"), 1.0),
        (0.1, float("inf"), 1.0),
        (0.1, 1.0, float("nan")),
        (0.1, 1.0, float("-inf")),
    ],
)
def test_simulated_bifurcation_nonfinite_params_rejected(dt, a0, c0):
    J = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    h = np.array([0.1, -0.1], dtype=np.float64)
    x = np.zeros((2, 2), dtype=np.float64)
    y = np.zeros((2, 2), dtype=np.float64)
    sp = np.zeros((2, 2), dtype=np.int8)
    en = np.zeros(2, dtype=np.float64)
    with pytest.raises(ValueError):
        ck.simulated_bifurcation_ising_batch(J, h, x, y, dt, a0, c0, 5, sp, en)


def test_simulated_bifurcation_xy_overlap_rejected():
    J = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    h = np.array([0.1, -0.1], dtype=np.float64)
    xy = np.zeros((2, 2), dtype=np.float64)
    sp = np.zeros((2, 2), dtype=np.int8)
    en = np.zeros(2, dtype=np.float64)
    with pytest.raises(ValueError, match="overlapping"):
        ck.simulated_bifurcation_ising_batch(J, h, xy, xy, 0.1, 1.0, 1.0, 5, sp, en)


# ---------------------------------------------------------------------------
# 4. qaoa_ising_layer_batch & qaoa_ising_adjoint_grad bit-shift correctness
# ---------------------------------------------------------------------------


def test_qaoa_ising_bitshift_matches_finite_differences():
    rng = np.random.default_rng(7)
    n = 6
    dim = 1 << n
    cost = rng.standard_normal(dim).astype(np.float64)
    psi0 = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
    gammas = np.array([0.31, -0.47, 0.62], dtype=np.float64)
    betas = np.array([0.23, 0.51, -0.39], dtype=np.float64)

    psi = psi0.copy()
    e_fwd = ck.qaoa_ising_layer_batch(psi, cost, gammas, betas)
    grad_g = np.empty_like(gammas)
    grad_b = np.empty_like(betas)
    e_adj = ck.qaoa_ising_adjoint_grad(psi0, cost, gammas, betas, grad_g, grad_b)

    assert e_adj == pytest.approx(e_fwd, abs=1e-13)
    assert np.sum(np.abs(psi) ** 2) == pytest.approx(1.0, abs=1e-13)

    eps = 1e-6
    for i in range(len(gammas)):
        gp, gm = gammas.copy(), gammas.copy()
        gp[i] += eps
        gm[i] -= eps
        ep = ck.qaoa_ising_layer_batch(psi0.copy(), cost, gp, betas)
        em = ck.qaoa_ising_layer_batch(psi0.copy(), cost, gm, betas)
        assert grad_g[i] == pytest.approx((ep - em) / (2 * eps), abs=1e-7)

        bp, bm = betas.copy(), betas.copy()
        bp[i] += eps
        bm[i] -= eps
        ep = ck.qaoa_ising_layer_batch(psi0.copy(), cost, gammas, bp)
        em = ck.qaoa_ising_layer_batch(psi0.copy(), cost, gammas, bm)
        assert grad_b[i] == pytest.approx((ep - em) / (2 * eps), abs=1e-7)


# ---------------------------------------------------------------------------
# 5. Default backend="auto" batched expectations fast path
# ---------------------------------------------------------------------------


def _make_hea(n_qubits: int, n_layers: int):
    c = qml.Circuit(n_qubits)
    params = []
    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            p1 = Parameter(f"t{idx}")
            p2 = Parameter(f"t{idx + 1}")
            idx += 2
            params.extend([p1.name, p2.name])
            c = c.ry(p1, q).rz(p2, q)
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1)
    return c, params


def test_auto_backend_batched_expectations_match_numpy():
    rng = np.random.default_rng(123)
    nq = 6
    c, pnames = _make_hea(nq, 3)
    B = 16
    binds_dict = {k: rng.uniform(-np.pi, np.pi, size=B) for k in pnames}
    binds_list = [{k: float(binds_dict[k][i]) for k in pnames} for i in range(B)]
    obs = [
        qml.Hamiltonian(
            tuple(qml.PauliString("I" * i + "Z" + "I" * (nq - 1 - i), 1.0 / nq) for i in range(nq))
        ),
        qml.PauliString("ZZ" + "I" * (nq - 2)),
    ]

    ref = dense.expectations(c, obs, binds_dict, backend="numpy")
    auto_dense = dense.expectations(c, obs, binds_dict, backend="auto")
    auto_batch = batch.expectations_batch(c, obs, binds_list, backend="auto")
    bound_circuits = [c.bind(b) for b in binds_list]
    auto_adapt = adaptive.AdaptiveBackend().expectations_batch(
        bound_circuits, obs, options=ExecutionOptions(None, 256, None, 256)
    )

    np.testing.assert_allclose(auto_dense, ref, atol=1e-12)
    np.testing.assert_allclose(auto_batch, ref, atol=1e-12)
    np.testing.assert_allclose(auto_adapt, ref, atol=1e-12)

    # Single-shot auto matches numpy
    ref_single = dense.expectations(c, obs, binds_list[0], backend="numpy")
    auto_single = dense.expectations(c, obs, binds_list[0], backend="auto")
    np.testing.assert_allclose(auto_single, ref_single, atol=1e-12)

    # max_qubits guard still enforced
    with pytest.raises(ResourceError):
        dense.expectations(c, obs, binds_dict, backend="auto", max_qubits=4)
    with pytest.raises(ResourceError):
        batch.expectations_batch(c, obs, binds_list, backend="auto", max_qubits=4)


# ---------------------------------------------------------------------------
# 6. ir/parameters.py scalar evaluation fast path
# ---------------------------------------------------------------------------


def test_parameters_scalar_fast_path_and_validation():
    x = Parameter("x")
    y = Parameter("y")
    expr_bare = Expression(((x.name, 1.0),))
    expr_scaled = 2.5 * x
    expr_affine = 2.0 * x - 3.0 * y + 0.5
    expr_const = Expression((), 1.25)

    # Plain Python floats / ints & NumPy scalars
    assert expr_const.evaluate({}) == 1.25
    assert expr_bare.evaluate({"x": 0.75}) == 0.75
    assert expr_bare.evaluate({"x": 3}) == 3
    assert expr_bare.evaluate({"x": np.float64(0.75)}) == pytest.approx(0.75)
    assert expr_bare.evaluate({"x": np.float32(0.5)}) == pytest.approx(0.5)
    assert expr_bare.evaluate({"x": np.int64(4)}) == 4
    assert expr_scaled.evaluate({"x": 0.4}) == pytest.approx(1.0)
    assert expr_affine.evaluate({"x": 1.5, "y": 0.5}) == pytest.approx(2.0)

    # Fraction (numbers.Real) still works
    assert expr_bare.evaluate({"x": Fraction(3, 4)}) == Fraction(3, 4)

    # NumPy arrays (0D and 1D, int and float)
    arr_f = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    arr_i = np.array([1, 2, 3], dtype=np.int32)
    np.testing.assert_allclose(expr_bare.evaluate({"x": arr_f}), arr_f)
    np.testing.assert_array_equal(expr_bare.evaluate({"x": arr_i}), arr_i)
    assert float(expr_bare.evaluate({"x": np.array(0.5)})) == 0.5

    # Rejected types & non-finite values
    for bad in (
        True,
        False,
        np.bool_(True),
        1 + 2j,
        np.complex128(1 + 2j),
        "1.0",
        np.array([True, False]),
        np.array([1 + 0j]),
    ):
        with pytest.raises(ValidationError, match="real numeric"):
            _checked(bad)

    for nonfinite in (
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float64("nan"),
        np.float32("inf"),
        np.array(float("nan")),
        np.array([1.0, float("inf")]),
    ):
        with pytest.raises(ValidationError, match="undefined over finite real"):
            _checked(nonfinite)

    with pytest.raises(ValidationError, match="exceeds finite real precision"):
        _checked(10**400)
