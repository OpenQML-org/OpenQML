"""Correctness and performance tests for QSP phase synthesis, block-encoding, and QSVT."""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

import numpy as np
from numpy.polynomial import chebyshev as cheb
import pytest

from openqml.errors import ValidationError
from openqml.ir.qsvt import (
    BlockEncoding,
    QSPPhaseFinder,
    QSVTTransform,
    _chebval_lobatto,
    _eval_qsp_poly,
    _eval_symmetric_qsp_and_jacobian,
    _expand_symmetric_phases,
)


def _reference_eval_qsp_poly(phases: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Reference 2x2 batched matrix-product QSP evaluator."""
    x_arr = np.asarray(x, dtype=np.float64)
    flat = np.clip(x_arr.ravel(), -1.0, 1.0)
    n = flat.size
    s = np.sqrt(np.maximum(0.0, (1.0 - flat) * (1.0 + flat)))

    W = np.empty((n, 2, 2), dtype=np.complex128)
    W[:, 0, 0] = flat
    W[:, 1, 1] = flat
    W[:, 0, 1] = 1j * s
    W[:, 1, 0] = 1j * s

    ep0 = np.exp(1j * phases[0])
    M = np.zeros((n, 2, 2), dtype=np.complex128)
    M[:, 0, 0] = ep0
    M[:, 1, 1] = np.conj(ep0)

    for phi in phases[1:]:
        M = M @ W
        ep = np.exp(1j * phi)
        M[:, :, 0] *= ep
        M[:, :, 1] *= np.conj(ep)

    return M[:, 0, 0].reshape(x_arr.shape)


def _reference_symmetric_qsp_and_jacobian(
    reduced: np.ndarray, x: np.ndarray, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reference 2x2 forward-backward prefix/suffix Jacobian evaluator."""
    phases = _expand_symmetric_phases(reduced, degree)
    n = x.size
    d = degree

    s = np.sqrt(np.maximum(0.0, (1.0 - x) * (1.0 + x)))
    W = np.empty((n, 2, 2), dtype=np.complex128)
    W[:, 0, 0] = x
    W[:, 1, 1] = x
    W[:, 0, 1] = 1j * s
    W[:, 1, 0] = 1j * s

    L = np.zeros((d + 1, n, 2, 2), dtype=np.complex128)
    ep0 = np.exp(1j * phases[0])
    L[0, :, 0, 0] = ep0
    L[0, :, 1, 1] = np.conj(ep0)
    for k in range(1, d + 1):
        tmp = L[k - 1] @ W
        ep = np.exp(1j * phases[k])
        tmp[:, :, 0] *= ep
        tmp[:, :, 1] *= np.conj(ep)
        L[k] = tmp

    R = np.zeros((d + 1, n, 2, 2), dtype=np.complex128)
    R[d, :, 0, 0] = 1.0
    R[d, :, 1, 1] = 1.0
    for k in range(d - 1, -1, -1):
        ep = np.exp(1j * phases[k + 1])
        scaled = R[k + 1].copy()
        scaled[:, 0, :] *= ep
        scaled[:, 1, :] *= np.conj(ep)
        R[k] = W @ scaled

    P = L[d, :, 0, 0]
    dP_dphi = 1j * (L[:, :, 0, 0] * R[:, :, 0, 0] - L[:, :, 0, 1] * R[:, :, 1, 0])

    m = reduced.size
    J = np.empty((n, m), dtype=np.float64)
    for k in range(m):
        if d % 2 == 0 and k == m - 1:
            J[:, k] = np.real(dP_dphi[k])
        else:
            J[:, k] = np.real(dP_dphi[k] + dP_dphi[d - k])

    return np.real(P), J


def _median_ms(fn, repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    """Importing openqml.ir.qsvt must never eagerly load torch, triton, jax, flax, or optax."""
    code = (
        "import sys; "
        "import openqml, openqml.ir, openqml.ir.qsvt; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = sorted(forbidden.intersection(sys.modules)); "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 15, 16, 31, 50, 51])
@pytest.mark.parametrize("symmetric", [True, False])
def test_eval_qsp_poly_matches_reference(degree: int, symmetric: bool) -> None:
    """Cayley-Klein QSP evaluation matches 2x2 matrix product to machine precision."""
    rng = np.random.default_rng(100 + degree + (1000 if symmetric else 0))
    if symmetric:
        m = (degree // 2) + 1
        reduced = rng.uniform(-1.0, 1.0, size=m)
        phases = _expand_symmetric_phases(reduced, degree)
    else:
        phases = rng.uniform(-np.pi, np.pi, size=degree + 1)

    x = np.linspace(-1.0, 1.0, 257)
    got = _eval_qsp_poly(phases, x)
    ref = _reference_eval_qsp_poly(phases, x)
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)

    # Verify multidimensional shape preservation and scalar inputs
    x_2d = x[:12].reshape(3, 4)
    got_2d = _eval_qsp_poly(phases, x_2d)
    assert got_2d.shape == (3, 4)
    np.testing.assert_allclose(got_2d, _reference_eval_qsp_poly(phases, x_2d), atol=1e-12)


def test_eval_qsp_poly_domain_and_empty_handling() -> None:
    phases = np.array([0.2, -0.3, 0.2], dtype=np.float64)
    empty = _eval_qsp_poly(phases, np.array([], dtype=np.float64))
    assert empty.shape == (0,)
    assert empty.dtype == np.complex128

    with pytest.raises(ValidationError):
        _eval_qsp_poly(phases, np.array([0.0, 1.05]))
    with pytest.raises(ValidationError):
        _eval_qsp_poly(phases, np.array([np.nan]))
    with pytest.raises(ValidationError):
        _eval_qsp_poly(phases, np.array([np.inf]))


@pytest.mark.parametrize("degree", [1, 2, 3, 15, 16, 31, 50, 51])
def test_symmetric_qsp_jacobian_matches_reference_and_finite_diff(degree: int) -> None:
    """Analytical Cayley-Klein Jacobian matches 2x2 reference and central finite differences."""
    rng = np.random.default_rng(200 + degree)
    m = (degree // 2) + 1
    reduced = rng.uniform(-0.7, 0.7, size=m)
    j = np.arange(1, m + 1, dtype=np.float64)
    x = np.cos((2.0 * j - 1.0) * np.pi / (4.0 * m))

    val, J = _eval_symmetric_qsp_and_jacobian(reduced, x, degree)
    val_ref, J_ref = _reference_symmetric_qsp_and_jacobian(reduced, x, degree)

    np.testing.assert_allclose(val, val_ref, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(J, J_ref, atol=1e-12, rtol=1e-12)

    # Independent central finite-difference verification on lower/medium degrees
    if degree <= 31:
        eps = 1e-7
        J_fd = np.empty_like(J)
        for k in range(m):
            delta = np.zeros(m, dtype=np.float64)
            delta[k] = eps
            p_plus = np.real(_eval_qsp_poly(_expand_symmetric_phases(reduced + delta, degree), x))
            p_minus = np.real(_eval_qsp_poly(_expand_symmetric_phases(reduced - delta, degree), x))
            J_fd[:, k] = (p_plus - p_minus) / (2.0 * eps)
        np.testing.assert_allclose(J, J_fd, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("degree", [0, 1, 2, 15, 31, 51, 64])
def test_chebval_lobatto_matches_chebval(degree: int) -> None:
    """FFT Chebyshev-Lobatto evaluator matches numpy.polynomial.chebyshev.chebval."""
    rng = np.random.default_rng(300 + degree)
    coeffs = rng.normal(scale=0.1, size=degree + 1)
    n_grid = max(2048, 16 * (degree + 1))
    nodes = np.cos(np.pi * np.arange(n_grid + 1, dtype=np.float64) / n_grid)
    got = _chebval_lobatto(coeffs, n_grid)
    ref = cheb.chebval(nodes, coeffs)
    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "builder,kwargs,parity",
    [
        (QSPPhaseFinder.sign_filter_chebyshev, {"degree": 15, "beta": 6.0, "scale": 0.85}, 1),
        (QSPPhaseFinder.sign_filter_chebyshev, {"degree": 31, "beta": 6.0, "scale": 0.85}, 1),
        (QSPPhaseFinder.sign_filter_chebyshev, {"degree": 51, "beta": 6.0, "scale": 0.85}, 1),
        (QSPPhaseFinder.jacobi_anger_cos, {"tau": 4.0, "degree": 16, "scale": 0.8}, 0),
        (QSPPhaseFinder.jacobi_anger_cos, {"tau": 12.0, "degree": 50, "scale": 0.8}, 0),
        (QSPPhaseFinder.jacobi_anger_sin, {"tau": 6.0, "degree": 25, "scale": 0.8}, 1),
        (
            QSPPhaseFinder.threshold_filter_chebyshev,
            {"degree": 20, "threshold": 0.5, "sharpness": 10.0, "scale": 0.85},
            0,
        ),
        (QSPPhaseFinder.monomial_chebyshev, {"degree": 16, "scale": 0.85}, 0),
    ],
)
def test_qsp_phase_synthesis_gauss_newton_high_degree(builder, kwargs, parity: int) -> None:
    """Gauss-Newton phase finder converges to target precision across degrees 15-51."""
    coeffs = builder(**kwargs)
    finder = QSPPhaseFinder(tol=1e-10, max_iter=200, method="gauss_newton")
    res = finder.find_phases(coeffs)

    assert res.converged
    assert res.parity == parity
    assert res.max_error <= 1e-10
    np.testing.assert_allclose(res.phases, res.phases[::-1], atol=1e-15)

    # Independent check against full 2x2 matrix-product reference
    grid = np.linspace(-1.0, 1.0, 257)
    ref_vals = np.real(_reference_eval_qsp_poly(res.phases, grid))
    target_vals = cheb.chebval(grid, res.chebyshev_coeffs)
    assert float(np.max(np.abs(ref_vals - target_vals))) <= 1e-10


def test_qsp_phase_synthesis_lbfgs_and_degree_zero() -> None:
    """L-BFGS solver and degree-0 closed-form path converge cleanly."""
    finder_lbfgs = QSPPhaseFinder(tol=1e-10, max_iter=200, method="lbfgs")
    coeffs = QSPPhaseFinder.sign_filter_chebyshev(15, beta=6.0, scale=0.85)
    res = finder_lbfgs.find_phases(coeffs)
    assert res.converged
    assert res.max_error <= 1e-10

    res0 = finder_lbfgs.find_phases(np.array([0.42], dtype=np.float64))
    assert res0.degree == 0
    assert res0.iterations == 0
    assert res0.max_error <= 1e-14


@pytest.mark.parametrize("shape", [(4, 4), (6, 4), (4, 6), (8, 8)])
@pytest.mark.parametrize("degree", [0, 1, 2, 5, 16, 25])
@pytest.mark.parametrize("real_part", [False, True])
def test_qsvt_svd_matches_dense_sequence_exact(
    shape: tuple[int, int], degree: int, real_part: bool
) -> None:
    """SVD-block-diagonalized QSVT matches explicit dense sequence for all shapes and parities."""
    m, n = shape
    rng = np.random.default_rng(500 + 13 * m + 7 * n + degree)
    A = rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))
    if shape == (8, 8):
        W0, s0, Vh0 = np.linalg.svd(A, full_matrices=True)
        s0 = s0 / s0[0]
        s0[0] = 1.0
        s0[-1] = 0.0
        A = (W0 * s0) @ Vh0
        be = BlockEncoding.from_matrix(A, alpha=1.0)
    else:
        be = BlockEncoding.from_matrix(A)

    # Non-symmetric arbitrary phases test full generality of SVD block-diagonalization
    phases = rng.uniform(-np.pi, np.pi, size=degree + 1)
    qsvt = QSVTTransform(be, phases, real_part=real_part)
    report = qsvt.apply()
    tm_fast = qsvt.transformed_matrix()

    # Construct an uncached BlockEncoding to exercise the dense fallback path
    be_uncached = BlockEncoding(
        matrix=be.matrix,
        alpha=be.alpha,
        unitary=be.unitary,
        unitarity_error=be.unitarity_error,
        spectral_norm=be.spectral_norm,
        ancilla_qubits=be.ancilla_qubits,
    )
    report_ref = QSVTTransform(be_uncached, phases, real_part=real_part).apply()

    np.testing.assert_allclose(report.full_unitary, report_ref.full_unitary, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        report.transformed_matrix, report_ref.transformed_matrix, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(tm_fast, report_ref.transformed_matrix, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        report.input_singular_values, report_ref.input_singular_values, atol=1e-12
    )
    np.testing.assert_allclose(
        report.output_singular_values, report_ref.output_singular_values, atol=1e-12
    )
    assert report.unitarity_error < 1e-11


def test_qsvt_end_to_end_singular_value_transformation() -> None:
    """QSVTTransform.from_polynomial accurately transforms singular values of a complex matrix."""
    rng = np.random.default_rng(777)
    A = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    coeffs = QSPPhaseFinder.sign_filter_chebyshev(15, beta=6.0, scale=0.85)
    qsvt = QSVTTransform.from_polynomial(A, coeffs, real_part=True)
    report = qsvt.apply()

    W, s, Vh = np.linalg.svd(qsvt.block_encoding.normalized_matrix, full_matrices=True)
    expected_sv = cheb.chebval(s, coeffs)
    expected_mat = (W * expected_sv) @ Vh
    np.testing.assert_allclose(report.transformed_matrix, expected_mat, atol=1e-9)
    assert report.unitarity_error < 1e-11


def test_perf_cayley_klein_and_qsvt_speedups() -> None:
    """Verify real wall-clock speedups of vectorized Cayley-Klein QSP and SVD-based QSVT."""
    rng = np.random.default_rng(999)

    # 1. QSP polynomial evaluation speedup (d=31, N=2048)
    d = 31
    m = (d // 2) + 1
    reduced = rng.uniform(-0.5, 0.5, size=m)
    phases = _expand_symmetric_phases(reduced, d)
    x_dense = np.linspace(-1.0, 1.0, 2048)
    t_eval_ref = _median_ms(lambda: _reference_eval_qsp_poly(phases, x_dense), repeats=5)
    t_eval_opt = _median_ms(lambda: _eval_qsp_poly(phases, x_dense), repeats=5)
    assert t_eval_ref / t_eval_opt > 3.0, (
        f"Expected >3x speedup on QSP evaluation; got {t_eval_ref:.3f}ms vs {t_eval_opt:.3f}ms"
    )

    # 2. Analytical Jacobian speedup (d=51)
    d_jac = 51
    m_jac = (d_jac // 2) + 1
    red_jac = rng.uniform(-0.5, 0.5, size=m_jac)
    x_nodes = np.cos((2.0 * np.arange(1, m_jac + 1) - 1.0) * np.pi / (4.0 * m_jac))
    t_jac_ref = _median_ms(
        lambda: _reference_symmetric_qsp_and_jacobian(red_jac, x_nodes, d_jac), repeats=5
    )
    t_jac_opt = _median_ms(
        lambda: _eval_symmetric_qsp_and_jacobian(red_jac, x_nodes, d_jac), repeats=5
    )
    assert t_jac_ref / t_jac_opt > 1.5, (
        f"Expected >1.5x speedup on Jacobian; got {t_jac_ref:.3f}ms vs {t_jac_opt:.3f}ms"
    )

    # 3. QSVT apply & transformed_matrix speedup (n=32, d=31)
    A = rng.normal(size=(32, 32)) + 1j * rng.normal(size=(32, 32))
    be = BlockEncoding.from_matrix(A)
    be_uncached = BlockEncoding(
        matrix=be.matrix,
        alpha=be.alpha,
        unitary=be.unitary,
        unitarity_error=be.unitarity_error,
        spectral_norm=be.spectral_norm,
        ancilla_qubits=be.ancilla_qubits,
    )
    qsvt_opt = QSVTTransform(be, phases, real_part=True)
    qsvt_ref = QSVTTransform(be_uncached, phases, real_part=True)

    t_apply_ref = _median_ms(qsvt_ref.apply, repeats=3)
    t_apply_opt = _median_ms(qsvt_opt.apply, repeats=5)
    t_tm_opt = _median_ms(qsvt_opt.transformed_matrix, repeats=5)
    assert t_apply_ref / t_apply_opt > 5.0, (
        f"Expected >5x speedup on QSVT apply; got {t_apply_ref:.3f}ms vs {t_apply_opt:.3f}ms"
    )
    assert t_apply_ref / t_tm_opt > 10.0, (
        f"Expected >10x speedup on QSVT transformed_matrix; "
        f"got {t_apply_ref:.3f}ms vs {t_tm_opt:.3f}ms"
    )
