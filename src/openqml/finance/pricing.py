"""Exact bounded-payoff encoding for coherent pricing and risk expectations."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..compute.kernel import memory_budget
from ..errors import ResourceError, ValidationError, _as_tuple, dependency_error
from ..ir.core import Circuit, CircuitBuilder, integer
from ..ir.parameters import real
from ..sim.amplitude import AmplitudeEstimationPlan, AmplitudeOracle
from ._array import Ops, admission
from ._results import PayoffEstimate
from .quantum import _fixed


@dataclass(frozen=True)
class PayoffOraclePlan:
    """Encode a fixed signed payoff table under a coherent scenario preparation.

    A known-mean control variate can reduce the residual encoding range. The
    affine arcsin encoding is exact; table compilation still costs O(S log S).
    A learned physical measure is not automatically a risk-neutral measure.
    """

    preparation: Circuit
    payoffs: object
    bounds: tuple | None = None
    discount: float = 1
    control_values: object = None
    control_expectation: float | None = None
    control_coefficient: float = 1
    max_operations: int = 100_000
    max_memory_mb: float = 256
    _oracle: object = field(default=None, init=False, repr=False, compare=False)
    offset: float = field(init=False)
    scale: float = field(init=False)

    def __post_init__(self):
        if (
            not isinstance(self.preparation, Circuit)
            or self.preparation.has_effects
            or self.preparation.parameters
            or self.preparation.num_clbits
        ):
            raise ValidationError("Payoff preparation must be an explicitly bound unitary Circuit.")
        values = _fixed(self.payoffs)
        if (
            values.ndim != 1
            or not len(values)
            or len(values) & (len(values) - 1)
            or len(values).bit_length() - 1 != self.preparation.num_qubits
        ):
            raise ValidationError("Payoff entries must match every q0-MSB scenario basis state.")
        memory, discount = memory_budget(self.max_memory_mb), real(self.discount)
        limit = integer(self.max_operations, "max_operations", 1)
        admission(12 * len(values), memory, work=8 * len(values) * len(values).bit_length())
        if discount <= 0:
            raise ValidationError("Discount must be positive.")
        coefficient, known, residual = real(self.control_coefficient), 0.0, values
        if (self.control_values is None) != (self.control_expectation is None):
            raise ValidationError("Supply both control values and their known expectation.")
        if self.control_values is not None:
            control = _fixed(self.control_values, values.shape)
            expectation = real(self.control_expectation)
            residual = values - coefficient * control
            known = coefficient * expectation
            object.__setattr__(self, "control_values", control)
            object.__setattr__(self, "control_expectation", expectation)
        if not np.all(np.isfinite(residual)) or not np.isfinite(known):
            raise ValidationError("Control-adjusted payoffs must remain finite.")
        bounds = (
            (float(residual.min()), float(residual.max()))
            if self.bounds is None
            else tuple(real(v) for v in _as_tuple(self.bounds, "bounds"))
        )
        if len(bounds) != 2 or bounds[0] > residual.min() or bounds[1] < residual.max():
            raise ValidationError("Payoff bounds must enclose every control-adjusted payoff.")
        lower, upper = bounds
        scale = upper - lower
        if not np.isfinite(scale) or not np.isfinite(lower + known):
            raise ValidationError("Payoff encoding range must remain finite.")
        if np.all(residual == residual[0]):
            lower, scale = float(residual[0]), 0.0
        extrema = (float(values.min()), float(values.max()), lower + known, lower + known + scale)
        if not all(np.isfinite(discount * value) for value in extrema):
            raise ValidationError("Discounted payoffs exceed finite precision.")
        object.__setattr__(self, "bounds", bounds)
        object.__setattr__(self, "payoffs", values)
        object.__setattr__(self, "discount", discount)
        object.__setattr__(self, "control_coefficient", coefficient)
        object.__setattr__(self, "max_operations", limit)
        object.__setattr__(self, "max_memory_mb", memory)
        object.__setattr__(self, "offset", lower + known)
        object.__setattr__(self, "scale", scale)

    @property
    def oracle(self):
        if self.scale == 0:
            return None
        if self._oracle is not None:
            return self._oracle
        # FWHT coefficients followed in cyclic Gray-code order synthesize a
        # multiplexed RY using one extra payoff qubit, without dense matrices.
        source, good = self.preparation, self.preparation.num_qubits
        values = self.payoffs
        residual = (
            values
            if self.control_values is None
            else values - self.control_coefficient * self.control_values
        )
        admission(
            32 * len(values), self.max_memory_mb, work=8 * len(values) * len(values).bit_length()
        )
        if 2 * len(values) + len(source.operations) > self.max_operations:
            raise ResourceError("Payoff table exceeds the circuit operation budget.")
        marked = np.clip((residual - self.bounds[0]) / self.scale, 0, 1)
        angles = 2 * np.arcsin(np.sqrt(marked))
        coefficients = angles.copy()
        stride = 1
        while stride < len(values):
            blocks = coefficients.reshape((-1, 2, stride))
            a, b = blocks[:, 0].copy(), blocks[:, 1].copy()
            blocks[:, 0], blocks[:, 1] = a + b, a - b
            stride *= 2
        coefficients /= len(values)
        builder = CircuitBuilder(good + 1, global_phase=source.global_phase).extend(
            source.operations
        )
        for i in range(len(values)):
            gray, next_index = i ^ (i >> 1), (i + 1) % len(values)
            next_gray = next_index ^ (next_index >> 1)
            builder.ry(float(coefficients[gray]), good)
            builder.cx(good - (gray ^ next_gray).bit_length(), good)
        result = AmplitudeOracle(builder.build(), good, self.max_operations, self.max_memory_mb)
        object.__setattr__(self, "_oracle", result)
        return result

    def classical_value(self, probabilities):
        """Use exact finite-scenario summation when probabilities are available."""
        ops = Ops(probabilities)
        p = ops.probabilities(probabilities, len(self.payoffs))
        value = self.discount * ops.sum(p * ops.array(self.payoffs))
        return ops.check(
            value, ops.xp.isfinite(value), "Discounted payoffs exceed finite precision."
        )

    def estimate(self, plan=None, *, backend="auto", **options):
        from ..sim.adaptive_amplitude import AdaptiveAmplitudeEstimationPlan

        if plan is None:
            plan = AmplitudeEstimationPlan.geometric()
        if not isinstance(plan, (AmplitudeEstimationPlan, AdaptiveAmplitudeEstimationPlan)):
            raise ValidationError("Supply a fixed or adaptive amplitude estimation plan.")
        if self.oracle is None:
            value = self.discount * self.offset
            return PayoffEstimate(value, ((value, value),), plan.confidence, None)
        result = plan.run(self.oracle, backend=backend, **options)
        intervals = tuple(
            (
                self.discount * (self.offset + self.scale * a),
                self.discount * (self.offset + self.scale * b),
            )
            for a, b in result.intervals
        )
        return PayoffEstimate(
            self.discount * (self.offset + self.scale * result.probability),
            intervals,
            result.confidence,
            result,
        )


@dataclass(frozen=True)
class SABRParams:
    """SABR stochastic volatility smile parameters (alpha, beta, rho, nu)."""

    alpha: float
    beta: float
    rho: float
    nu: float


@dataclass(frozen=True)
class SABRCalibrationResult:
    """Calibrated SABR smile parameters, fit diagnostics, and no-arbitrage density audit."""

    params: SABRParams
    rmse_vol: float
    max_abs_vol_err: float
    fitted_vols: np.ndarray
    strikes: np.ndarray
    density: np.ndarray
    density_integral: float
    arbitrage_free: bool


class SABRSmileCalibrator:
    """Hagan-Oblój SABR volatility smile calibrator & Breeden-Litzenberger risk-neutral density
    extractor.

    Calibrates ``(alpha, rho, nu)`` for fixed ``beta in [0, 1]`` against market implied
    volatility quotes, certifies butterfly no-arbitrage convexity via the Breeden-Litzenberger
    second strike derivative ``f_Q(K) = exp(rT) d^2C/dK^2 >= 0``, and produces normalized
    risk-neutral amplitudes directly usable for IQAE exotic payoff state preparation.
    """

    @staticmethod
    def implied_vol(
        forward: float,
        strike: float,
        maturity: float,
        params: SABRParams,
    ) -> float:
        """Compute Hagan et al. (2002) / Oblój (2008) SABR Black implied volatility."""
        f = float(forward)
        k = float(strike)
        t = float(maturity)
        a, b, r, v = float(params.alpha), float(params.beta), float(params.rho), float(params.nu)
        if not all(math.isfinite(x) for x in (f, k, t, a, b, r, v)):
            raise ValidationError("All SABR inputs must be finite real numbers.")
        if f <= 0.0 or k <= 0.0 or t <= 0.0 or a <= 0.0:
            raise ValidationError("forward, strike, maturity, and alpha must be strictly positive.")
        if not (0.0 <= b <= 1.0):
            raise ValidationError("SABR beta must satisfy 0.0 <= beta <= 1.0.")
        if v < 0.0:
            raise ValidationError("SABR nu must be non-negative.")
        if not (-1.0 < r < 1.0):
            raise ValidationError("SABR rho must satisfy -1.0 < rho < 1.0.")
        one_m_b = 1.0 - b
        fk = f * k
        fk_pow = fk ** (0.5 * one_m_b)

        def _positive_hagan_corr(x: float) -> float:
            if x >= -0.5:
                return 1.0 + x
            return max(0.5 * math.exp(max(2.0 * (x + 0.5), -700.0)), 1e-12)

        if abs(f - k) < 1e-12 * f:
            # Exact ATM limit
            f_pow = f**one_m_b
            term1 = ((one_m_b**2) / 24.0) * (a * a) / (f_pow * f_pow)
            term2 = 0.25 * r * b * v * a / f_pow
            term3 = ((2.0 - 3.0 * r * r) / 24.0) * (v * v)
            return float((a / f_pow) * _positive_hagan_corr((term1 + term2 + term3) * t))

        log_fk = math.log(f / k)
        z = (v / a) * fk_pow * log_fk
        if abs(z) < 1e-8:
            z_over_xz = 1.0 - 0.5 * r * z + ((2.0 - 3.0 * r * r) / 12.0) * z * z
        else:
            sqrt_disc = math.hypot(z - r, math.sqrt(max(1.0 - r * r, 0.0)))
            if z < 0.0:
                xz = math.log((1.0 + r) / (sqrt_disc - z + r))
            else:
                xz = math.log((sqrt_disc + z - r) / (1.0 - r))
            z_over_xz = z / xz

        denom = fk_pow * (
            1.0 + ((one_m_b**2) / 24.0) * (log_fk**2) + ((one_m_b**4) / 1920.0) * (log_fk**4)
        )
        corr_term = (
            ((one_m_b**2) / 24.0) * (a * a) / (fk_pow * fk_pow)
            + 0.25 * r * b * v * a / fk_pow
            + ((2.0 - 3.0 * r * r) / 24.0) * (v * v)
        ) * t
        corr = _positive_hagan_corr(corr_term)
        return float((a / denom) * z_over_xz * corr)

    @staticmethod
    def _black_call(
        forward: float, strike: float, maturity: float, vol: float, rate: float
    ) -> float:
        from .rough_vol_iqae import _norm_cdf

        disc = math.exp(-rate * maturity)
        if vol <= 1e-12 or maturity <= 1e-12:
            return disc * max(forward - strike, 0.0)
        sqrt_t = math.sqrt(maturity)
        d1 = (math.log(forward / strike) + 0.5 * vol * vol * maturity) / (vol * sqrt_t)
        d2 = d1 - vol * sqrt_t
        return float(disc * (forward * _norm_cdf(d1) - strike * _norm_cdf(d2)))

    def calibrate_smile(
        self,
        forward: float,
        maturity: float,
        strikes: Sequence[float] | np.ndarray,
        market_vols: Sequence[float] | np.ndarray,
        *,
        beta: float = 0.5,
        rate: float = 0.0,
        density_grid_points: int = 81,
    ) -> SABRCalibrationResult:
        """
        Calibrate SABR (alpha, rho, nu) to market implied vols and extract Breeden-Litzenberger
        density.
        """
        try:
            from scipy.optimize import least_squares
        except ImportError as exc:
            raise dependency_error("scipy", "finance") from exc

        if (
            not math.isfinite(forward)
            or forward <= 0.0
            or not math.isfinite(maturity)
            or maturity <= 0.0
        ):
            raise ValidationError("forward and maturity must be finite and strictly positive.")
        if not math.isfinite(beta) or not (0.0 <= beta <= 1.0):
            raise ValidationError("beta must be finite and satisfy 0.0 <= beta <= 1.0.")
        if not math.isfinite(rate):
            raise ValidationError("rate must be finite.")
        k_arr = np.asarray(strikes, dtype=np.float64).reshape(-1)
        v_mkt = np.asarray(market_vols, dtype=np.float64).reshape(-1)
        if k_arr.shape[0] < 3 or k_arr.shape != v_mkt.shape:
            raise ValidationError("Need at least 3 matching (strike, market_vol) quotes.")
        if not np.all(np.isfinite(k_arr)) or np.any(k_arr <= 0.0):
            raise ValidationError("strikes must be finite and strictly positive.")
        if not np.all(np.isfinite(v_mkt)) or np.any(v_mkt <= 0.0):
            raise ValidationError("market_vols must be finite and strictly positive.")
        if (
            isinstance(density_grid_points, (bool, np.bool_))
            or not isinstance(density_grid_points, (int, np.integer))
            or int(density_grid_points) < 3
        ):
            raise ValidationError("density_grid_points must be an integer >= 3.")

        sort_idx = np.argsort(k_arr)
        atm_vol = float(np.interp(forward, k_arr[sort_idx], v_mkt[sort_idx]))
        alpha0 = max(1e-4, atm_vol * (forward ** (1.0 - beta)))
        x0 = np.array([alpha0, -0.25, 0.40], dtype=np.float64)

        def _resid(x: np.ndarray) -> np.ndarray:
            p = SABRParams(alpha=float(x[0]), beta=float(beta), rho=float(x[1]), nu=float(x[2]))
            return np.array(
                [
                    self.implied_vol(forward, float(k), maturity, p) - float(vm)
                    for k, vm in zip(k_arr, v_mkt, strict=False)
                ],
                dtype=np.float64,
            )

        res = least_squares(
            _resid,
            x0,
            bounds=([1e-5, -0.995, 1e-4], [10.0 * alpha0 + 5.0, 0.995, 5.0]),
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        opt_p = SABRParams(
            alpha=float(res.x[0]), beta=float(beta), rho=float(res.x[1]), nu=float(res.x[2])
        )
        fitted = np.array(
            [self.implied_vol(forward, float(k), maturity, opt_p) for k in k_arr], dtype=np.float64
        )
        err = fitted - v_mkt

        # Breeden-Litzenberger risk-neutral density f_Q(K) = exp(rT) * d^2 C / dK^2
        sig_atm = self.implied_vol(forward, forward, maturity, opt_p)
        k_lo = max(1e-3 * forward, forward * math.exp(-4.5 * sig_atm * math.sqrt(maturity)))
        k_hi = forward * math.exp(4.5 * sig_atm * math.sqrt(maturity))
        grid = np.geomspace(k_lo, k_hi, int(density_grid_points), dtype=np.float64)
        density = np.zeros_like(grid)
        exp_rt = math.exp(rate * maturity)
        for idx, k_val in enumerate(grid):
            kf = float(k_val)
            eps_k = min(1e-3 * kf, 0.25 * kf)
            kp = kf + eps_k
            km = kf - eps_k
            cp = self._black_call(
                forward, kp, maturity, self.implied_vol(forward, kp, maturity, opt_p), rate
            )
            c0 = self._black_call(
                forward,
                kf,
                maturity,
                self.implied_vol(forward, kf, maturity, opt_p),
                rate,
            )
            cm = self._black_call(
                forward, km, maturity, self.implied_vol(forward, km, maturity, opt_p), rate
            )
            density[idx] = exp_rt * (cp - 2.0 * c0 + cm) / (eps_k * eps_k)

        nonnegative = np.maximum(density, 0.0)
        trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        integral = float(trapezoid(nonnegative, grid))
        arb_free = bool(np.min(density) >= -1e-6)
        return SABRCalibrationResult(
            params=opt_p,
            rmse_vol=float(np.sqrt(np.mean(err * err))),
            max_abs_vol_err=float(np.max(np.abs(err))),
            fitted_vols=fitted,
            strikes=grid,
            density=nonnegative,
            density_integral=integral,
            arbitrage_free=arb_free,
        )


@dataclass(frozen=True)
class SSVIParams:
    """Gatheral-Jacquier (2014) power-law SSVI surface parameters."""

    rho: float
    eta: float
    gamma: float
    maturities: tuple[float, ...]
    atm_total_variances: tuple[float, ...]


@dataclass(frozen=True)
class SSVICalibrationResult:
    """Arbitrage-free SSVI implied volatility & Dupire local volatility calibration report."""

    params: SSVIParams
    rmse_vol: float
    max_abs_vol_err: float
    calendar_arbitrage_free: bool
    butterfly_arbitrage_free: bool
    min_durrleman_g: float
    min_local_var: float
    gj_static_bound_value: float
    gj_static_bound_satisfied: bool
    dupire_mc_max_rel_price_err: float


class SVILocalVolatilityEngine:
    """Arbitrage-free Gatheral-Jacquier (2014) SSVI surface & closed-form Dupire Local Volatility
    engine.

    Total implied variance:
        w(k, T) = (theta_T / 2) * (1 + rho * phi(theta_T) * k + sqrt((phi(theta_T) * k + rho)^2 + 1
        - rho^2))
    with power-law mixing phi(theta) = eta * theta^(-gamma), gamma in (0, 0.5].
    Analytically computes partial_k w, partial_kk w, partial_T w, Durrleman butterfly density g(k,
    T),
    and closed-form Dupire local variance sigma_loc^2(K, T) = (partial_T w) / g(k, T).
    """

    @staticmethod
    def _phi(theta: np.ndarray | float, eta: float, gamma: float) -> np.ndarray:
        th = np.maximum(np.asarray(theta, dtype=np.float64), 1e-12)
        return float(eta) * np.power(th, -float(gamma))

    def total_variance_and_derivs(
        self,
        log_moneyness: np.ndarray | float,
        theta: np.ndarray | float,
        dtheta_dt: np.ndarray | float,
        rho: float,
        eta: float,
        gamma: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact closed-form (w, dw/dk, d2w/dk2, dw/dT) for power-law SSVI."""
        for fname, val in (("rho", rho), ("eta", eta), ("gamma", gamma)):
            if (
                isinstance(val, (bool, np.bool_))
                or not isinstance(val, (int, float, np.number))
                or not math.isfinite(float(val))
            ):
                raise ValidationError(f"SSVI {fname} must be a finite real number.")
        rho_f = float(rho)
        eta_f = float(eta)
        gamma_f = float(gamma)
        if not (-1.0 < rho_f < 1.0):
            raise ValidationError(f"SSVI rho must satisfy |rho| < 1; got {rho!r}.")
        if eta_f < 0.0:
            raise ValidationError(f"SSVI eta must be non-negative; got {eta!r}.")
        if not (0.0 < gamma_f <= 0.5):
            raise ValidationError(f"SSVI gamma must satisfy 0 < gamma <= 0.5; got {gamma!r}.")

        raw_k = np.asarray(log_moneyness)
        raw_th = np.asarray(theta)
        raw_dth = np.asarray(dtheta_dt)
        for fname, raw_arr in (
            ("log_moneyness", raw_k),
            ("theta", raw_th),
            ("dtheta_dt", raw_dth),
        ):
            if raw_arr.dtype == np.bool_ or raw_arr.dtype.kind not in "fiu":
                raise ValidationError(f"SSVI {fname} must contain real numeric values.")
        k = np.asarray(raw_k, dtype=np.float64)
        th = np.asarray(raw_th, dtype=np.float64)
        dth = np.asarray(raw_dth, dtype=np.float64)
        if not (np.all(np.isfinite(k)) and np.all(np.isfinite(th)) and np.all(np.isfinite(dth))):
            raise ValidationError("SSVI log_moneyness, theta, and dtheta_dt must be finite.")
        if np.any(th <= 0.0):
            raise ValidationError("SSVI theta must be strictly positive.")

        phi = self._phi(th, eta_f, gamma_f)
        dphi_dth = -gamma_f * phi / th
        z = phi * k + rho_f
        rad = np.sqrt(z * z + max(1.0 - rho_f * rho_f, 1e-12))

        w = 0.5 * th * (1.0 + rho_f * phi * k + rad)
        dw_dk = 0.5 * th * phi * (rho_f + z / rad)
        d2w_dk2 = 0.5 * th * (phi * phi) * (1.0 - rho_f * rho_f) / np.power(rad, 3)

        # Exact chain rule dw/dT = (dw/dtheta) * (dtheta/dT)
        dw_dth = 0.5 * (1.0 + rho_f * phi * k + rad) + 0.5 * th * dphi_dth * k * (rho_f + z / rad)
        dw_dt = dw_dth * dth
        return w, dw_dk, d2w_dk2, dw_dt

    def durrleman_g_and_local_var(
        self,
        log_moneyness: np.ndarray | float,
        theta: np.ndarray | float,
        dtheta_dt: np.ndarray | float,
        rho: float,
        eta: float,
        gamma: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute Durrleman butterfly density g(k, T) and Dupire local variance sigma_loc^2(k, T).
        """
        w, wp, wpp, wt = self.total_variance_and_derivs(
            log_moneyness, theta, dtheta_dt, rho, eta, gamma
        )
        k = np.asarray(log_moneyness, dtype=np.float64)
        w_safe = np.maximum(w, 1e-12)
        term1 = 1.0 - (k * wp) / (2.0 * w_safe)
        g = term1 * term1 - 0.25 * (wp * wp) * (1.0 / w_safe + 0.25) + 0.5 * wpp
        g_safe = np.where(np.abs(g) < 1e-12, np.where(g < 0.0, -1e-12, 1e-12), g)
        local_var = wt / g_safe
        return g, local_var

    @staticmethod
    def _interp_theta(
        t: np.ndarray | float,
        maturities: np.ndarray,
        thetas: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Monotone piecewise-linear (anchored at t=0, theta=0) ATM total variance and dtheta/dT."""
        t_arr = np.asarray(t, dtype=np.float64)
        knots_t = np.concatenate([[0.0], maturities])
        knots_th = np.concatenate([[0.0], thetas])
        slopes = np.diff(knots_th) / np.maximum(np.diff(knots_t), 1e-12)
        th_val = np.interp(t_arr, knots_t, knots_th)
        idx = np.clip(np.searchsorted(knots_t, t_arr, side="right") - 1, 0, len(slopes) - 1)
        dth_val = slopes[idx]
        return th_val, dth_val

    def calibrate_and_verify(
        self,
        forward: float,
        maturities: Sequence[float],
        strikes_by_maturity: Sequence[Sequence[float]],
        market_vols_by_maturity: Sequence[Sequence[float]],
        *,
        rate: float = 0.0,
        mc_paths: int = 8000,
        mc_steps: int = 40,
        seed: int = 42,
    ) -> SSVICalibrationResult:
        """
        Calibrate arbitrage-free SSVI surface and verify Dupire local-vol Monte Carlo repricing.
        """
        try:
            from scipy.optimize import least_squares
        except ImportError as exc:
            raise dependency_error("scipy", "finance") from exc

        if (
            isinstance(forward, (bool, np.bool_))
            or not isinstance(forward, (int, float, np.number))
            or not math.isfinite(float(forward))
            or float(forward) <= 0.0
        ):
            raise ValidationError("forward must be finite and strictly positive.")
        if (
            isinstance(rate, (bool, np.bool_))
            or not isinstance(rate, (int, float, np.number))
            or not math.isfinite(float(rate))
        ):
            raise ValidationError("rate must be a finite real number.")
        if (
            isinstance(mc_paths, (bool, np.bool_))
            or not isinstance(mc_paths, (int, np.integer))
            or int(mc_paths) < 2
        ):
            raise ValidationError("mc_paths must be an integer >= 2.")
        if (
            isinstance(mc_steps, (bool, np.bool_))
            or not isinstance(mc_steps, (int, np.integer))
            or int(mc_steps) < 1
        ):
            raise ValidationError("mc_steps must be an integer >= 1.")

        mats = np.asarray(maturities, dtype=np.float64)
        if (
            mats.ndim != 1
            or mats.shape[0] < 2
            or not np.all(np.isfinite(mats))
            or np.any(np.diff(mats) <= 0.0)
            or mats[0] <= 0.0
        ):
            raise ValidationError("Need at least 2 strictly increasing finite positive maturities.")
        n_mat = int(mats.shape[0])

        strikes_seq = list(strikes_by_maturity)
        vols_seq = list(market_vols_by_maturity)
        if len(strikes_seq) != n_mat or len(vols_seq) != n_mat:
            raise ValidationError(
                "strikes_by_maturity and market_vols_by_maturity must match maturities."
            )

        k_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        for i in range(n_mat):
            ks_arr = np.asarray(strikes_seq[i], dtype=np.float64).reshape(-1)
            vs_arr = np.asarray(vols_seq[i], dtype=np.float64).reshape(-1)
            if ks_arr.shape[0] < 1 or ks_arr.shape != vs_arr.shape:
                raise ValidationError(
                    f"Maturity {i}: strikes and market_vols must be non-empty with matching shape."
                )
            if not np.all(np.isfinite(ks_arr)) or np.any(ks_arr <= 0.0):
                raise ValidationError(
                    f"Maturity {i}: strikes must be finite and strictly positive."
                )
            if not np.all(np.isfinite(vs_arr)) or np.any(vs_arr <= 0.0):
                raise ValidationError(
                    f"Maturity {i}: market_vols must be finite and strictly positive."
                )
            k_list.append(np.log(ks_arr / float(forward)))
            v_list.append(vs_arr)

        # Initial ATM total variance increments (strictly positive for calendar no-arbitrage)
        init_thetas_vals: list[float] = []
        for i in range(n_mat):
            ord_i = np.argsort(k_list[i])
            atm_v = float(np.interp(0.0, k_list[i][ord_i], v_list[i][ord_i]))
            init_thetas_vals.append(atm_v * atm_v * float(mats[i]))
        init_thetas = np.array(init_thetas_vals, dtype=np.float64)
        init_thetas = np.maximum.accumulate(np.maximum(init_thetas, 1e-5))
        init_dth = np.diff(np.concatenate([[0.0], init_thetas]))
        init_dth = np.maximum(init_dth, 1e-5)

        dth_ub = np.maximum(5.0, 10.0 * init_dth)
        x0 = np.concatenate([[-0.45, 0.8, 0.35], init_dth])
        lb = np.concatenate([[-0.95, 1e-3, 0.05], np.full(n_mat, 1e-6)])
        ub = np.concatenate([[0.95, 1.95, 0.50], dth_ub])

        def _resid(x: np.ndarray) -> np.ndarray:
            rho_v, eta_v, gamma_v = float(x[0]), float(x[1]), float(x[2])
            thetas = np.cumsum(x[3:])
            resids: list[np.ndarray] = []
            for i in range(n_mat):
                w, _, _, _ = self.total_variance_and_derivs(
                    k_list[i],
                    float(thetas[i]),
                    float(x[3 + i]) / float(mats[i] - (mats[i - 1] if i > 0 else 0.0)),
                    rho_v,
                    eta_v,
                    gamma_v,
                )
                model_vol = np.sqrt(np.maximum(w, 1e-12) / float(mats[i]))
                resids.append(model_vol - v_list[i])
            # Soft penalty enforcing Gatheral-Jacquier static butterfly bound eta*(1 + |rho|) <= 2
            gj_excess = max(0.0, eta_v * (1.0 + abs(rho_v)) - 1.98)
            resids.append(np.array([25.0 * gj_excess], dtype=np.float64))
            return np.concatenate(resids)

        opt = least_squares(_resid, x0, bounds=(lb, ub), ftol=1e-12, xtol=1e-12, gtol=1e-12)
        rho_opt, eta_opt, gamma_opt = float(opt.x[0]), float(opt.x[1]), float(opt.x[2])
        thetas_opt = np.cumsum(opt.x[3:])

        # Evaluate fit error and surface-wide no-arbitrage diagnostics
        vol_errs: list[np.ndarray] = []
        min_g = float("inf")
        min_lvar = float("inf")
        min_wt = float("inf")
        k_audit = np.linspace(-0.8, 0.8, 65, dtype=np.float64)
        for i in range(n_mat):
            dt_i = float(mats[i] - (mats[i - 1] if i > 0 else 0.0))
            dth_i = float(opt.x[3 + i]) / dt_i
            w_m, _, _, _ = self.total_variance_and_derivs(
                k_list[i], float(thetas_opt[i]), dth_i, rho_opt, eta_opt, gamma_opt
            )
            vol_errs.append(np.sqrt(np.maximum(w_m, 1e-12) / float(mats[i])) - v_list[i])
            _, _, _, wt_grid = self.total_variance_and_derivs(
                k_audit, float(thetas_opt[i]), dth_i, rho_opt, eta_opt, gamma_opt
            )
            g_grid, lvar_grid = self.durrleman_g_and_local_var(
                k_audit, float(thetas_opt[i]), dth_i, rho_opt, eta_opt, gamma_opt
            )
            min_wt = min(min_wt, float(np.min(wt_grid)))
            min_g = min(min_g, float(np.min(g_grid)))
            min_lvar = min(min_lvar, float(np.min(lvar_grid)))

        all_err = np.concatenate(vol_errs)
        gj_val = float(eta_opt * (1.0 + abs(rho_opt)))

        # Dupire Local-Vol antithetic Euler-Maruyama cross-pricing verification at longest maturity
        # T_last
        t_last = float(mats[-1])
        dt_mc = t_last / float(mc_steps)
        sqrt_dt = math.sqrt(dt_mc)
        rng = np.random.default_rng(int(seed))
        half_p = max(500, int(mc_paths) // 2)
        z_half = rng.standard_normal((mc_steps, half_p))
        z_full = np.concatenate([z_half, -z_half], axis=1)
        log_s = np.zeros(2 * half_p, dtype=np.float64)  # log(S_t / F_0) in forward measure
        for step in range(mc_steps):
            t_mid = max(1e-4, (step + 0.5) * dt_mc)
            th_t, dth_t = self._interp_theta(t_mid, mats, thetas_opt)
            _, lv = self.durrleman_g_and_local_var(
                np.clip(log_s, -1.5, 1.5), th_t, dth_t, rho_opt, eta_opt, gamma_opt
            )
            lv = np.clip(lv, 1e-6, 4.0)
            log_s += -0.5 * lv * dt_mc + np.sqrt(lv) * sqrt_dt * z_full[step]
        s_term = float(forward) * np.exp(log_s)
        disc = math.exp(-float(rate) * t_last)

        # Compare Dupire MC European call prices against analytical Black-76 SSVI prices near ATM
        test_strikes = float(forward) * np.array([0.90, 0.95, 1.00, 1.05, 1.10], dtype=np.float64)
        max_rel_err = 0.0
        for k_s in test_strikes:
            mc_call = disc * float(np.mean(np.maximum(s_term - k_s, 0.0)))
            k_log = math.log(k_s / float(forward))
            w_k, _, _, _ = self.total_variance_and_derivs(
                k_log,
                float(thetas_opt[-1]),
                float(opt.x[-1]) / float(mats[-1] - mats[-2]),
                rho_opt,
                eta_opt,
                gamma_opt,
            )
            iv_k = math.sqrt(max(float(w_k), 1e-12) / t_last)
            bs_call = SABRSmileCalibrator._black_call(
                float(forward), float(k_s), t_last, iv_k, float(rate)
            )
            rel = abs(mc_call - bs_call) / max(bs_call, 1e-6)
            max_rel_err = max(max_rel_err, rel)

        return SSVICalibrationResult(
            params=SSVIParams(
                rho=rho_opt,
                eta=eta_opt,
                gamma=gamma_opt,
                maturities=tuple(float(m) for m in mats),
                atm_total_variances=tuple(float(th) for th in thetas_opt),
            ),
            rmse_vol=float(np.sqrt(np.mean(all_err * all_err))),
            max_abs_vol_err=float(np.max(np.abs(all_err))),
            calendar_arbitrage_free=bool(min_wt >= -1e-10),
            butterfly_arbitrage_free=bool(min_g >= -1e-10),
            min_durrleman_g=min_g,
            min_local_var=min_lvar,
            gj_static_bound_value=gj_val,
            gj_static_bound_satisfied=bool(gj_val <= 2.0 + 1e-9),
            dupire_mc_max_rel_price_err=max_rel_err,
        )
