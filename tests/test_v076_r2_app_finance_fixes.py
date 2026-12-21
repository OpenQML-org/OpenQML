"""Regression tests for Round-2 Deep QML & Quantitative Finance edge fixes (v0.76.2)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.pricing import SABRParams, SABRSmileCalibrator
from openqml.finance.quantum_greeks import QuantumSABRPricer, QuantumVasicekBondPricer
from openqml.finance.quantum_portfolio import (
    HierarchicalRiskParityAllocator,
    QuantumOptimalExecutionPlanner,
)
from openqml.finance.quantum_risk import QuantumRegimeKellyAllocator
from openqml.qml.equivariant import KoopmanVonNeumannLayer, LorentzHyperbolicLayer
from openqml.qml.kernels import BuresWassersteinOTLayer
from openqml.qml.sequence import UnitarySpectralSSMLayer

# ---------------------------------------------------------------------------
# BUG-01: SABR implied_vol input validation (pricing & quantum_greeks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": 1.0,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": -1.0,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": 1.5,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": float("nan"),
            "beta": 0.5,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": float("inf"),
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": -10.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 0.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 0.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.0,
            "beta": 0.5,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": -0.1,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 1.1,
            "rho": -0.3,
            "nu": 0.4,
        },
        {
            "forward": 100.0,
            "strike": 105.0,
            "maturity": 1.0,
            "alpha": 0.2,
            "beta": 0.5,
            "rho": -0.3,
            "nu": -0.1,
        },
    ],
)
def test_bug01_sabr_implied_vol_rejects_invalid_inputs(kwargs: dict[str, float]) -> None:
    params = SABRParams(
        alpha=kwargs["alpha"],
        beta=kwargs["beta"],
        rho=kwargs["rho"],
        nu=kwargs["nu"],
    )
    with pytest.raises(ValidationError):
        SABRSmileCalibrator.implied_vol(
            kwargs["forward"], kwargs["strike"], kwargs["maturity"], params
        )
    with pytest.raises(ValidationError):
        QuantumSABRPricer.sabr_implied_vol(**kwargs)


def test_bug01_sabr_implied_vol_valid_boundaries() -> None:
    # beta in {0.0, 1.0} and nu == 0.0 are valid
    for beta in (0.0, 0.5, 1.0):
        v1 = SABRSmileCalibrator.implied_vol(
            100.0, 105.0, 1.0, SABRParams(alpha=0.2, beta=beta, rho=-0.3, nu=0.0)
        )
        v2 = QuantumSABRPricer.sabr_implied_vol(
            forward=100.0, strike=105.0, maturity=1.0, alpha=0.2, beta=beta, rho=-0.3, nu=0.0
        )
        assert math.isfinite(v1) and v1 > 0.0
        assert math.isclose(v1, v2, rel_tol=1e-10)


# ---------------------------------------------------------------------------
# BUG-02: Vasicek zero_coupon_bond_price kappa -> 0 limit & validation
# ---------------------------------------------------------------------------


def test_bug02_vasicek_zcb_kappa_zero_limit_and_continuity() -> None:
    r0, theta, sigma, tau = 0.05, 0.05, 0.02, 5.0
    p_zero = QuantumVasicekBondPricer.zero_coupon_bond_price(r0, 0.0, theta, sigma, tau)
    expected = math.exp((sigma * sigma * (tau**3)) / 6.0 - r0 * tau)
    assert math.isclose(p_zero, expected, rel_tol=1e-14)

    # Continuity with tiny positive kappa
    p_tiny = QuantumVasicekBondPricer.zero_coupon_bond_price(r0, 1e-12, theta, sigma, tau)
    assert math.isclose(p_tiny, expected, rel_tol=1e-12)

    p_small = QuantumVasicekBondPricer.zero_coupon_bond_price(r0, 1e-4, theta, sigma, tau)
    assert math.isclose(p_small, expected, rel_tol=1e-3)

    # Zero maturity returns 1.0
    assert QuantumVasicekBondPricer.zero_coupon_bond_price(r0, 0.0, theta, sigma, 0.0) == 1.0


@pytest.mark.parametrize(
    "args",
    [
        (float("nan"), 0.1, 0.05, 0.02, 5.0),
        (0.05, float("inf"), 0.05, 0.02, 5.0),
        (0.05, 0.1, float("nan"), 0.02, 5.0),
        (0.05, 0.1, 0.05, float("nan"), 5.0),
        (0.05, 0.1, 0.05, 0.02, float("inf")),
        (0.05, -0.1, 0.05, 0.02, 5.0),
        (0.05, 0.1, 0.05, -0.02, 5.0),
        (0.05, 0.1, 0.05, 0.02, -1.0),
    ],
)
def test_bug02_vasicek_zcb_rejects_invalid_inputs(args: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError):
        QuantumVasicekBondPricer.zero_coupon_bond_price(*args)


# ---------------------------------------------------------------------------
# BUG-03: HRP 1-asset edge case & covariance validation
# ---------------------------------------------------------------------------


def test_bug03_hrp_single_asset() -> None:
    hrp = HierarchicalRiskParityAllocator()
    res = hrp.allocate_hrp(np.array([[0.04]]))
    np.testing.assert_allclose(res["weights"], np.array([1.0]))
    assert res["seriation_order"] == [0]
    assert math.isclose(res["portfolio_vol"], 0.2, rel_tol=1e-12)


@pytest.mark.parametrize(
    "bad_cov",
    [
        np.array([[-0.04, 0.0], [0.0, 0.04]]),  # negative diagonal
        np.array([[0.04, 0.10], [0.10, 0.04]]),  # indefinite (min eig < 0)
        np.array([[0.04, 0.02], [0.0, 0.04]]),  # asymmetric
        np.array([[0.04, float("nan")], [float("nan"), 0.04]]),  # non-finite
        np.array([0.04, 0.04]),  # 1D
        np.array([[0.04, 0.0, 0.0], [0.0, 0.04, 0.0]]),  # non-square
        np.empty((0, 0)),  # empty
    ],
)
def test_bug03_hrp_rejects_invalid_covariance(bad_cov: np.ndarray) -> None:
    hrp = HierarchicalRiskParityAllocator()
    with pytest.raises(ValidationError):
        hrp.allocate_hrp(bad_cov)


# ---------------------------------------------------------------------------
# BUG-04: ERC singular PSD covariance & validation
# ---------------------------------------------------------------------------


def test_bug04_erc_singular_psd_converges_cleanly() -> None:
    hrp = HierarchicalRiskParityAllocator()
    cov_singular = np.array([[0.04, -0.04], [-0.04, 0.04]])
    res = hrp.allocate_erc(cov_singular)
    np.testing.assert_allclose(res["weights"], np.array([0.5, 0.5]), atol=1e-6)
    assert np.all(np.isfinite(res["weights"]))

    # Zero PSD matrix also handled cleanly
    res_zero = hrp.allocate_erc(np.zeros((2, 2)))
    np.testing.assert_allclose(res_zero["weights"], np.array([0.5, 0.5]), atol=1e-6)


def test_bug04_erc_rejects_invalid_cov_and_budgets() -> None:
    hrp = HierarchicalRiskParityAllocator()
    valid_cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    with pytest.raises(ValidationError):
        hrp.allocate_erc(np.array([[-0.04, 0.0], [0.0, 0.04]]))
    with pytest.raises(ValidationError):
        hrp.allocate_erc(valid_cov, risk_budgets=[0.0, 1.0])
    with pytest.raises(ValidationError):
        hrp.allocate_erc(valid_cov, risk_budgets=[-0.5, 1.5])
    with pytest.raises(ValidationError):
        hrp.allocate_erc(valid_cov, risk_budgets=[float("nan"), 1.0])
    with pytest.raises(ValidationError):
        hrp.allocate_erc(valid_cov, risk_budgets=[0.5, 0.3, 0.2])


# ---------------------------------------------------------------------------
# BUG-05: QuantumRegimeKellyAllocator rejects non-finite returns
# ---------------------------------------------------------------------------


def test_bug05_regime_kelly_rejects_non_finite_returns() -> None:
    alloc = QuantumRegimeKellyAllocator(
        num_regimes=2,
        max_em_iters=10,
        max_opt_iters=30,
        kelly_fraction=0.5,
        cvar_alpha=0.95,
        cvar_penalty=1.5,
    )
    nan_rets = np.array([[0.01, float("nan")]] + [[0.01, 0.02]] * 15)
    inf_rets = np.array([[0.01, float("inf")]] + [[0.01, 0.02]] * 15)
    with pytest.raises(ValidationError):
        alloc.allocate(nan_rets)
    with pytest.raises(ValidationError):
        alloc.allocate(inf_rets)


# ---------------------------------------------------------------------------
# BUG-06: QuantumOptimalExecutionPlanner infeasible max_slice_fraction
# ---------------------------------------------------------------------------


def test_bug06_optimal_execution_rejects_infeasible_schedule() -> None:
    with pytest.raises(ValidationError):
        QuantumOptimalExecutionPlanner(
            total_shares=1000,
            num_slices=2,
            max_slice_fraction=0.3,
            horizon=1.0,
            volatility=0.02,
            permanent_impact=2.5e-07,
            temporary_impact=2.5e-06,
            bid_ask_spread=0.01,
            risk_aversion=1e-06,
            lot_size=100.0,
        )
    # Exact boundary num_slices * max_slice_fraction == 1.0 is feasible
    planner = QuantumOptimalExecutionPlanner(
        total_shares=1000,
        num_slices=2,
        max_slice_fraction=0.5,
        horizon=1.0,
        volatility=0.02,
        permanent_impact=2.5e-07,
        temporary_impact=2.5e-06,
        bid_ask_spread=0.01,
        risk_aversion=1e-06,
        lot_size=100.0,
    )
    res = planner.solve()
    np.testing.assert_allclose(np.sum(res.trade_schedule), 1000.0, rtol=1e-6)
    assert np.all(res.trade_schedule <= 500.0 + 1e-6)


# ---------------------------------------------------------------------------
# BUG-07: SABRSmileCalibrator.calibrate_smile validates strikes & market_vols
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strikes,vols",
    [
        ([90.0, 100.0, 110.0], [0.22, float("nan"), 0.21]),
        ([90.0, 100.0, 110.0], [0.22, float("inf"), 0.21]),
        ([90.0, 100.0, 110.0], [0.22, -0.1, 0.21]),
        ([90.0, 100.0, 110.0], [0.22, 0.0, 0.21]),
        ([90.0, float("nan"), 110.0], [0.22, 0.20, 0.21]),
        ([-90.0, 100.0, 110.0], [0.22, 0.20, 0.21]),
        ([0.0, 100.0, 110.0], [0.22, 0.20, 0.21]),
    ],
)
def test_bug07_sabr_calibrate_smile_rejects_invalid_quotes(
    strikes: list[float], vols: list[float]
) -> None:
    cal = SABRSmileCalibrator()
    with pytest.raises(ValidationError):
        cal.calibrate_smile(100.0, 1.0, strikes, vols, beta=0.5, rate=0.0)


# ---------------------------------------------------------------------------
# BUG-08: BuresWassersteinOTLayer.sinkhorn_ot input validation
# ---------------------------------------------------------------------------


def test_bug08_sinkhorn_ot_validates_inputs() -> None:
    a = np.array([0.5, 0.5])
    b = np.array([0.5, 0.5])
    C = np.array([[0.0, 1.0], [1.0, 0.0]])

    for bad_reg in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            BuresWassersteinOTLayer.sinkhorn_ot(a, b, C, reg=bad_reg)

    with pytest.raises(ValidationError):
        BuresWassersteinOTLayer.sinkhorn_ot(np.array([-0.5, 1.5]), b, C)
    with pytest.raises(ValidationError):
        BuresWassersteinOTLayer.sinkhorn_ot(np.array([0.0, 0.0]), b, C)
    with pytest.raises(ValidationError):
        BuresWassersteinOTLayer.sinkhorn_ot(a, np.array([float("nan"), 0.5]), C)
    with pytest.raises(ValidationError):
        BuresWassersteinOTLayer.sinkhorn_ot(a, b, np.array([[0.0, float("nan")], [1.0, 0.0]]))
    with pytest.raises(ValidationError):
        BuresWassersteinOTLayer.sinkhorn_ot(a, np.array([0.5, 0.3, 0.2]), C)

    cost, plan = BuresWassersteinOTLayer.sinkhorn_ot(a, b, C, reg=0.05)
    assert math.isfinite(cost) and cost >= 0.0 and cost < 1e-4
    assert plan.shape == (2, 2) and np.all(np.isfinite(plan))


# ---------------------------------------------------------------------------
# BUG-09: BuresWassersteinOTLayer._spd_sqrt_and_invsqrt zero-eigenvalue guard
# ---------------------------------------------------------------------------


def test_bug09_bures_wasserstein_rank_deficient_no_warnings_or_nans() -> None:
    bw = BuresWassersteinOTLayer()
    rho = np.array([[1.0, 0.0], [0.0, 0.0]])
    sigma = np.array([[0.0, 0.0], [0.0, 1.0]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = bw.monge_map_and_distance(rho, sigma)
        bary = bw.barycenter([rho, sigma])
        sqrt_m, inv_sqrt_m = BuresWassersteinOTLayer._spd_sqrt_and_invsqrt(rho, eps=0.0)
        sqrt_only, inv_none = BuresWassersteinOTLayer._spd_sqrt_and_invsqrt(
            rho, eps=0.0, compute_inv=False
        )

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert math.isclose(res["bures_wasserstein_distance"], math.sqrt(2.0), rel_tol=1e-4)
    assert np.all(np.isfinite(res["monge_map"]))
    assert np.all(np.isfinite(bary))
    assert np.all(np.isfinite(sqrt_m))
    assert inv_sqrt_m is not None and np.all(np.isfinite(inv_sqrt_m))
    assert np.all(np.isfinite(sqrt_only)) and inv_none is None


# ---------------------------------------------------------------------------
# BUG-10: KoopmanVonNeumannLayer.fit & lift reject non-finite inputs
# ---------------------------------------------------------------------------


def test_bug10_kvn_rejects_non_finite_inputs() -> None:
    kvn = KoopmanVonNeumannLayer(input_dim=2, hilbert_dim=4)
    with pytest.raises(ValidationError):
        kvn.lift(np.array([[float("nan"), 0.2]]))
    with pytest.raises(ValidationError):
        kvn.lift(np.array([[float("inf"), 0.2]]))
    with pytest.raises(ValidationError):
        kvn.fit(
            np.array([[float("nan"), 0.2], [0.1, 0.2]]),
            np.array([[0.2, 0.3], [0.3, 0.4]]),
        )
    with pytest.raises(ValidationError):
        kvn.fit(
            np.array([[0.1, 0.2], [0.3, 0.4]]),
            np.array([[0.2, float("inf")], [0.3, 0.4]]),
        )


# ---------------------------------------------------------------------------
# BUG-11: LorentzHyperbolicLayer.lorentz_centroid validates weights & sq_norm
# ---------------------------------------------------------------------------


def test_bug11_lorentz_centroid_validation_and_manifold_invariant() -> None:
    lh = LorentzHyperbolicLayer(curvature=1.0)
    pts = np.array([[1.0, 0.0, 0.0], [math.sqrt(2.0), 1.0, 0.0]])

    for bad_w in (
        np.array([0.0, 0.0]),
        np.array([-0.5, 1.5]),
        np.array([float("nan"), 1.0]),
        np.array([float("inf"), 1.0]),
    ):
        with pytest.raises(ValidationError):
            lh.lorentz_centroid(pts, bad_w)

    # Off-manifold spacelike points with sq_norm <= 0
    spacelike_pts = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    with pytest.raises(ValidationError):
        lh.lorentz_centroid(spacelike_pts, np.array([0.5, 0.5]))

    # Valid centroid lies strictly on the hyperboloid <c, c>_L == -1/K
    c = lh.lorentz_centroid(pts, np.array([0.5, 0.5]))
    assert math.isclose(float(lh.minkowski_dot(c, c)), -1.0, rel_tol=1e-12)

    # 2D weights via hyperbolic_attention remain valid
    out = lh.hyperbolic_attention(pts, pts, pts)
    assert out.shape == pts.shape
    for row in out:
        assert math.isclose(float(lh.minkowski_dot(row, row)), -1.0, rel_tol=1e-10)


# ---------------------------------------------------------------------------
# BUG-12: UnitarySpectralSSMLayer rejects non-finite inputs
# ---------------------------------------------------------------------------


def test_bug12_unitary_ssm_rejects_non_finite_inputs() -> None:
    ssm = UnitarySpectralSSMLayer(state_dim=4, input_dim=2, output_dim=2)
    nan_in = np.full((1, 2, 2), float("nan"))
    inf_in = np.full((2, 2), float("inf"))

    with pytest.raises(ValidationError):
        ssm.forward_recurrent(nan_in)
    with pytest.raises(ValidationError):
        ssm.forward_parallel(nan_in)
    with pytest.raises(ValidationError):
        ssm.forward_recurrent(inf_in)
    with pytest.raises(ValidationError):
        ssm.forward_parallel(inf_in)


def test_bures_barycenter_rejects_invalid_weights():
    bw = BuresWassersteinOTLayer()
    r1 = np.array([[0.8, 0.1], [0.1, 0.2]], dtype=complex)
    r2 = np.array([[0.3, -0.1j], [0.1j, 0.7]], dtype=complex)
    for bad_w in ([0.0, 0.0], [-1.0, 2.0], [0.5, 0.3, 0.2], [float("nan"), 1.0]):
        with pytest.raises(ValidationError):
            bw.barycenter([r1, r2], weights=bad_w)
