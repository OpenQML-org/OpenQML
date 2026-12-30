"""Regression tests for finance validation, edge-case limits, and type stubs."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import openqml.finance as finance
from openqml.errors import ValidationError
from openqml.finance import _exports
from openqml.finance.quantum_greeks import (
    AmericanBarrierPDESolver,
    QuantumCIRBondPricer,
    QuantumVasicekBondPricer,
)
from openqml.finance.quantum_risk import (
    QuantumFactorCVaRAllocator,
    QuantumPortfolioCVaRDecomposer,
)


def test_cvar_decomposer_num_qubits_upper_bound() -> None:
    decomp = QuantumPortfolioCVaRDecomposer(
        num_qubits=12, epsilon=0.008, alpha=0.95, confidence_alpha=0.05, shots_per_round=128
    )
    assert decomp.num_qubits == 12

    for bad_nq in (-1, 0, 1):
        with pytest.raises(ValidationError):
            QuantumPortfolioCVaRDecomposer(
                num_qubits=bad_nq,
                epsilon=0.008,
                alpha=0.95,
                confidence_alpha=0.05,
                shots_per_round=128,
            )
    for high_nq in (13, 16, 20):
        hi_decomp = QuantumPortfolioCVaRDecomposer(
            num_qubits=high_nq,
            epsilon=0.008,
            alpha=0.95,
            confidence_alpha=0.05,
            shots_per_round=128,
        )
        assert hi_decomp.num_qubits == high_nq


def test_factor_cvar_allocator_num_qubits_upper_bound() -> None:
    alloc = QuantumFactorCVaRAllocator(
        num_qubits=12, alpha=0.95, return_weight=0.5, max_weight=0.5, epsilon=0.02
    )
    assert alloc.num_qubits == 12

    with pytest.raises(ValidationError):
        QuantumFactorCVaRAllocator(
            num_qubits=0, alpha=0.95, return_weight=0.5, max_weight=0.5, epsilon=0.02
        )
    for high_nq in (13, 16, 20):
        hi_alloc = QuantumFactorCVaRAllocator(
            num_qubits=high_nq, alpha=0.95, return_weight=0.5, max_weight=0.5, epsilon=0.02
        )
        assert hi_alloc.num_qubits == high_nq


def test_cir_ab_deterministic_sigma_zero_and_kappa_zero_limits() -> None:
    r0 = 0.04
    kappa = 0.6
    theta = 0.05
    tau = 3.5

    a_det, b_det = QuantumCIRBondPricer._cir_ab(kappa, theta, 0.0, tau)
    expected_b = (1.0 - math.exp(-kappa * tau)) / kappa
    expected_a = math.exp(theta * (expected_b - tau))
    assert math.isclose(b_det, expected_b, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(a_det, expected_a, rel_tol=1e-12, abs_tol=1e-12)

    p_cir = QuantumCIRBondPricer.zero_coupon_bond_price(r0, kappa, theta, 0.0, tau)
    p_vas = QuantumVasicekBondPricer.zero_coupon_bond_price(r0, kappa, theta, 0.0, tau)
    assert math.isclose(p_cir, p_vas, rel_tol=1e-12, abs_tol=1e-12)

    a_k0, b_k0 = QuantumCIRBondPricer._cir_ab(0.0, theta, 0.0, tau)
    assert a_k0 == 1.0
    assert math.isclose(b_k0, tau, rel_tol=1e-12, abs_tol=1e-12)
    p_k0 = QuantumCIRBondPricer.zero_coupon_bond_price(r0, 0.0, theta, 0.0, tau)
    assert math.isclose(p_k0, math.exp(-r0 * tau), rel_tol=1e-12, abs_tol=1e-12)

    a_k0_s, b_k0_s = QuantumCIRBondPricer._cir_ab(0.0, theta, 0.1, tau)
    gamma = math.sqrt(2.0) * 0.1
    assert math.isclose(a_k0_s, 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(b_k0_s, (2.0 / gamma) * math.tanh(0.5 * gamma * tau), rel_tol=1e-12)

    assert QuantumCIRBondPricer._cir_ab(kappa, theta, 0.0, 0.0) == (1.0, 0.0)
    assert QuantumCIRBondPricer.zero_coupon_bond_price(r0, kappa, theta, 0.0, 0.0) == 1.0


def test_cir_ab_continuity_as_sigma_approaches_zero() -> None:
    kappa, theta, tau = 0.5, 0.04, 2.0
    a0, b0 = QuantumCIRBondPricer._cir_ab(kappa, theta, 0.0, tau)

    for sig, tol in ((1e-4, 1e-6), (1e-6, 1e-10), (1e-10, 1e-12)):
        a_s, b_s = QuantumCIRBondPricer._cir_ab(kappa, theta, sig, tau)
        assert math.isclose(a_s, a0, rel_tol=tol, abs_tol=tol)
        assert math.isclose(b_s, b0, rel_tol=tol, abs_tol=tol)


def test_cir_ab_rejects_negative_or_non_finite_parameters() -> None:
    invalid_cases = (
        (-0.1, 0.05, 0.1, 1.0),
        (0.5, -0.01, 0.1, 1.0),
        (0.5, 0.05, -0.1, 1.0),
        (0.5, 0.05, 0.1, -1.0),
        (float("nan"), 0.05, 0.1, 1.0),
        (0.5, float("inf"), 0.1, 1.0),
        (0.5, 0.05, float("nan"), 1.0),
        (0.5, 0.05, 0.1, float("inf")),
    )
    for params in invalid_cases:
        with pytest.raises(ValidationError):
            QuantumCIRBondPricer._cir_ab(*params)

    with pytest.raises(ValidationError):
        QuantumCIRBondPricer.zero_coupon_bond_price(float("nan"), 0.5, 0.05, 0.1, 1.0)


def test_american_barrier_pde_solver_validates_zero_and_invalid_inputs() -> None:
    solver = AmericanBarrierPDESolver(n_space=60, n_time=60)

    # _bsm_euro
    for args in (
        (100.0, 100.0, 0.05, 0.0, 0.0, 1.0, "call"),
        (100.0, 100.0, 0.05, 0.0, 0.2, 0.0, "put"),
        (0.0, 100.0, 0.05, 0.0, 0.2, 1.0, "call"),
        (100.0, -5.0, 0.05, 0.0, 0.2, 1.0, "call"),
        (100.0, 100.0, float("nan"), 0.0, 0.2, 1.0, "call"),
        (100.0, 100.0, 0.05, float("inf"), 0.2, 1.0, "call"),
    ):
        with pytest.raises(ValidationError):
            AmericanBarrierPDESolver._bsm_euro(*args)

    # reiner_rubinstein_down_out_call (including spot <= barrier with invalid sigma/T)
    for args in (
        (100.0, 100.0, 80.0, 0.05, 0.0, 0.0, 1.0),
        (100.0, 100.0, 80.0, 0.05, 0.0, 0.2, 0.0),
        (70.0, 100.0, 80.0, 0.05, 0.0, 0.0, 1.0),
        (100.0, 100.0, 0.0, 0.05, 0.0, 0.2, 1.0),
        (-10.0, 100.0, 80.0, 0.05, 0.0, 0.2, 1.0),
        (100.0, 0.0, 80.0, 0.05, 0.0, 0.2, 1.0),
    ):
        with pytest.raises(ValidationError):
            AmericanBarrierPDESolver.reiner_rubinstein_down_out_call(*args)

    # price_american
    for kwargs in (
        {"spot": 100.0, "strike": 100.0, "rate": 0.05, "sigma": 0.0, "maturity": 1.0},
        {"spot": 100.0, "strike": 100.0, "rate": 0.05, "sigma": 0.2, "maturity": 0.0},
        {"spot": 0.0, "strike": 100.0, "rate": 0.05, "sigma": 0.2, "maturity": 1.0},
        {"spot": 100.0, "strike": 0.0, "rate": 0.05, "sigma": 0.2, "maturity": 1.0},
        {"spot": 100.0, "strike": 100.0, "rate": float("nan"), "sigma": 0.2, "maturity": 1.0},
        {
            "spot": 100.0,
            "strike": 100.0,
            "rate": 0.05,
            "sigma": 0.2,
            "maturity": 1.0,
            "dividend": float("inf"),
        },
    ):
        with pytest.raises(ValidationError):
            solver.price_american(**kwargs)

    # price_down_and_out_call
    for kwargs in (
        {
            "spot": 100.0,
            "strike": 100.0,
            "barrier": 80.0,
            "rate": 0.05,
            "sigma": 0.0,
            "maturity": 1.0,
        },
        {
            "spot": 100.0,
            "strike": 100.0,
            "barrier": 80.0,
            "rate": 0.05,
            "sigma": 0.2,
            "maturity": 0.0,
        },
        {
            "spot": 70.0,
            "strike": 100.0,
            "barrier": 80.0,
            "rate": 0.05,
            "sigma": 0.0,
            "maturity": 1.0,
        },
        {
            "spot": 100.0,
            "strike": 100.0,
            "barrier": 0.0,
            "rate": 0.05,
            "sigma": 0.2,
            "maturity": 1.0,
        },
        {
            "spot": 100.0,
            "strike": -1.0,
            "barrier": 80.0,
            "rate": 0.05,
            "sigma": 0.2,
            "maturity": 1.0,
        },
    ):
        with pytest.raises(ValidationError):
            solver.price_down_and_out_call(**kwargs)

    # Sanity check that valid inputs still work cleanly
    res = solver.price_american(100.0, 100.0, 0.05, 0.2, 1.0, option_type="put")
    assert res.price >= res.european_price > 0.0
    do_res = solver.price_down_and_out_call(100.0, 100.0, 80.0, 0.05, 0.2, 1.0)
    assert 0.0 < do_res.price <= do_res.european_price


def test_finance_init_pyi_stub_matches_all_exports() -> None:
    stub_path = Path(finance.__file__).with_name("__init__.pyi")
    tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    stub_symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                stub_symbols.add(alias.asname or alias.name)

    expected_all = set(finance.__all__)
    expected_modules = set(_exports.MODULES)

    missing = sorted(expected_all - stub_symbols)
    extra = sorted((stub_symbols - expected_all) - expected_modules)
    assert missing == [], f"Symbols missing from finance/__init__.pyi: {missing}"
    assert extra == [], f"Unexpected symbols in finance/__init__.pyi: {extra}"

    for sym in (
        "QuantumAsianPricer",
        "QuantumAsianResult",
        "QuantumCIRBondPricer",
        "QuantumCIRBondResult",
        "QuantumDupireLocalVolPricer",
        "QuantumLocalVolResult",
        "QuantumPortfolioCVaRDecomposer",
        "QuantumPortfolioCVaRResult",
        "QuantumSwaptionPricer",
        "QuantumSwaptionResult",
    ):
        assert hasattr(finance, sym), f"{sym} not resolvable from openqml.finance"


def test_clopper_pearson_extreme_tails_do_not_round_to_zero_or_one():
    from scipy.special import betainc

    from openqml.finance.rough_vol_iqae import clopper_pearson_interval

    alpha = 1e-30
    lower, upper = clopper_pearson_interval(30, 100, alpha)
    if not (0 < lower < upper < 1):
        pytest.fail("The interval lost a representable tail.")
    if not math.isclose(betainc(30, 71, lower), alpha / 2, rel_tol=1e-9, abs_tol=0):
        pytest.fail("Inaccurate lower binomial tail.")
    if not math.isclose(betainc(70, 31, 1 - upper), alpha / 2, rel_tol=1e-9, abs_tol=0):
        pytest.fail("Inaccurate upper binomial tail.")


def test_portfolio_accepts_user_defined_exposure_matrix_and_heterogeneous_bounds():
    from scipy.optimize import LinearConstraint

    from openqml.finance.dropin import QuantPortfolioOptimizer

    opt = QuantPortfolioOptimizer(
        risk_aversion=1.0, max_weight=1, min_weight=0, turnover_penalty=0.01
    )
    result = opt.optimize(
        cov=np.eye(4) * 0.1,
        expected_returns=[0.16, 0.02, 0.06, -0.09],
        prev_weights=[0.4, 0.2, 0.3, 0.1],
        asset_bounds=([-0.3, 0, 0, -0.4], [0.9, 0.65, 0.8, 0.4]),
        linear_constraints=[
            LinearConstraint([[1, 1, 0, 0], [1, 1, 1, 1]], [0.45, 1], [0.45, 1]),
            LinearConstraint([[0, 0, 1, -1]], [0.6], [np.inf]),
        ],
    )
    w = result.weights
    if not (np.isclose(w.sum(), 1) and np.isclose(w[0] + w[1], 0.45) and w[2] - w[3] >= 0.6 - 1e-7):
        pytest.fail("User exposure constraints were not preserved.")
    if not w[3] < 0 or result.is_quantum_path:
        pytest.fail("Custom bounded allocation or provenance is incorrect.")


@pytest.mark.parametrize("search_budget", [100, 1])
def test_mixed_portfolio_respects_cardinality_and_group_exposures(search_budget):
    from scipy.optimize import LinearConstraint

    from openqml.finance.dropin import QuantPortfolioOptimizer

    opt = QuantPortfolioOptimizer(
        risk_aversion=1,
        max_weight=1,
        min_weight=0,
        turnover_penalty=0,
        cardinality=2,
        max_exact_states=search_budget,
    )
    constraints = LinearConstraint([[1, 1, 0, 0], [0, 0, 1, 1]], [0.4, 0.6], [0.4, 0.6])
    result = opt.optimize(
        cov=np.eye(4) * 0.1,
        expected_returns=[0.12, 0.15, 0.02, 0.07],
        asset_bounds=([0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.9, 0.9]),
        linear_constraints=constraints,
    )
    if not np.allclose(result.weights, [0, 0.4, 0, 0.6], atol=1e-7):
        pytest.fail("Mixed allocation failed to find the feasible optimal support.")
    with pytest.raises(ValidationError, match="No portfolio"):
        opt.optimize(cov=np.eye(4), asset_bounds=(0.1, 0.3), linear_constraints=constraints)


@pytest.mark.parametrize("option_type", ["european_call", "european_put"])
def test_merton_analytical_beyond_poisson_zero_term_underflow(option_type):
    from openqml.finance import quantum_greeks as qg
    from openqml.finance.rough_vol_iqae import black_scholes_price

    # A Poisson mean of 1000 makes exp(-mean) underflow. Zero-sized jumps
    # leave the law exactly Black-Scholes independently of the jump count.
    actual = qg.QuantumJumpDiffusionPricer.merton_analytical(
        spot=100,
        strike=105,
        maturity=1.2,
        rate=0.03,
        sigma=0.2,
        jump_intensity=1000,
        jump_mean=0,
        jump_std=0,
        option_type=option_type,
    )
    expected = black_scholes_price(100, 105, 1.2, 0.03, 0.2, option_type)
    assert actual == pytest.approx(expected, abs=1e-8)


def test_jump_mixture_adapts_support_without_uniform_fallback(monkeypatch):
    from scipy.special import ndtr

    from openqml import ResourceError
    from openqml.compute import kernel
    from openqml.finance import quantum_greeks as qg

    edges = np.linspace(-1, 1, 65)
    expected = np.diff(ndtr(edges / 0.2))
    expected /= expected.sum()
    # Require chunked evaluation rather than materializing the whole mixture.
    monkeypatch.setattr(
        kernel, "resolve_memory_budget_bytes", lambda *args: 64 * len(edges) * 4 + 512
    )
    actual = qg._jump_mixture_bins(edges, 0, 0.04, 1000, 0, 0, None, 1e-12)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14)
    with pytest.raises(ResourceError, match="max_jumps"):
        qg._jump_mixture_bins(edges, 0, 0.04, 1000, 0, 0, 30, 1e-12)


@pytest.mark.parametrize("exposure", [0.0, (0.3, 0.7), 1.4, None, -0.4])
def test_portfolio_net_exposure_is_independent_of_gross_holdings(exposure):
    from openqml.finance.dropin import QuantPortfolioOptimizer

    optimizer = QuantPortfolioOptimizer(
        risk_aversion=1, min_weight=0, max_weight=1, turnover_penalty=0
    )
    result = optimizer.optimize(
        cov=np.eye(4),
        expected_returns=[0.5, 0.3, -0.2, -0.4],
        asset_bounds=(-1, 1),
        net_exposure=exposure,
    )
    net = result.weights.sum()
    if isinstance(exposure, tuple):
        assert exposure[0] - 1e-7 <= net <= exposure[1] + 1e-7
    elif exposure is not None:
        assert net == pytest.approx(exposure, abs=1e-7)
    else:
        assert net != pytest.approx(1.0)
    gross = np.abs(result.weights)
    assert result.effective_n == pytest.approx(gross.sum() ** 2 / (gross @ gross))


def test_pde_discretization_uses_stencil_minimum_and_validates_relaxation():
    for space, time in [(3, 1), (17, 23)]:
        solver = AmericanBarrierPDESolver(n_space=space, n_time=time)
        for result in (
            solver.price_american(100, 100, 0.04, 0.2, 1.0),
            solver.price_down_and_out_call(100, 100, 80, 0.04, 0.2, 1.0),
        ):
            assert np.isfinite([result.price, result.delta, result.gamma, result.theta]).all()
    for kwargs in (
        dict(n_space=2),
        dict(n_space=3.5),
        dict(n_time=0),
        dict(n_time=True),
        dict(omega=0.0),
        dict(omega=2.0),
        dict(omega=float("nan")),
    ):
        with pytest.raises(ValidationError):
            AmericanBarrierPDESolver(**kwargs)
