"""Coherent discrete-time quantum walk for European option smile modeling.

The walk is evolved deterministically on the selected array backend. Terminal
prices are martingale-normalized; this is a single-maturity model, not a
calibrated stochastic process across maturities or evidence of quantum speedup.
"""

import math
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError
from ..ir.core import integer
from ._array import Ops, admission, financial_precision


@dataclass(frozen=True)
class QuantumWalkFit:
    theta: float
    omega: float
    phi: float
    scale: float
    rmse: float
    success: bool
    evaluations: int


class QuantumWalkPricer:
    """Parameterized coin and Bloch initial state; NumPy, Torch and JAX."""

    def __init__(self, steps=128, *, max_memory_mb=256, max_work=100_000_000):
        self.steps = integer(steps, "steps", 1)
        self.max_memory_mb = max_memory_mb
        self.max_work = integer(max_work, "max_work", 1)

    def _distribution(self, ops, theta, eta, omega, phi):
        n = self.steps
        # Include conservative tape storage for native automatic differentiation.
        tape = n if ops.name != "numpy" else 1
        admission(
            24 * (2 * n + 1) * tape,
            self.max_memory_mb,
            work=32 * n * (2 * n + 1),
            max_work=self.max_work,
        )
        theta, eta, omega, phi = (ops.real(x) for x in (theta, eta, omega, phi))
        if any(v.ndim != 0 for v in (theta, eta, omega, phi)):
            raise ValidationError("Quantum walk angles must be scalar.")
        xp = ops.xp
        c, s = xp.cos(theta), xp.sin(theta)
        a, b = c * xp.cos(eta), c * xp.sin(eta)
        x = ops.array(np.arange(-n, n + 1))
        initial = ops.array(np.arange(-n, n + 1) == 0)
        zero = initial * 0
        ur = initial * xp.cos(omega / 2)
        ui = zero
        dr = initial * xp.sin(omega / 2) * xp.cos(phi)
        di = initial * xp.sin(omega / 2) * xp.sin(phi)

        def advance(state):
            ur, ui, dr, di = state
            u_r = a * ur - b * ui + s * dr
            u_i = b * ur + a * ui + s * di
            d_r = s * ur - a * dr - b * di
            d_i = s * ui - a * di + b * dr
            return (
                ops.cat((zero[:1], u_r[:-1])),
                ops.cat((zero[:1], u_i[:-1])),
                ops.cat((d_r[1:], zero[:1])),
                ops.cat((d_i[1:], zero[:1])),
            )

        state = (ur, ui, dr, di)
        if ops.name == "jax":
            from jax import lax

            state = lax.fori_loop(0, n, lambda _, current: advance(current), state)
        else:
            for _ in range(n):
                state = advance(state)
        # Parity of the walk is fixed by the step count.
        p = sum(v[::2] ** 2 for v in state)
        return x[::2], ops.probabilities(p, n + 1)

    @financial_precision
    def distribution(self, theta, *, eta=0.0, omega=math.pi / 2, phi=math.pi / 2):
        """Return reachable positions and Born probabilities without sampling."""
        return self._distribution(Ops(theta, eta, omega, phi), theta, eta, omega, phi)

    @financial_precision
    def prices(
        self,
        strikes,
        *,
        spot,
        maturity,
        rate,
        scale,
        theta,
        eta=0.0,
        omega=math.pi / 2,
        phi=math.pi / 2,
        dividend=0.0,
        option="call",
    ):
        """Discounted European prices on one maturity, with differentiable parameters.

        scale controls the ballistic walk's log-price dispersion; it is not
        necessarily an annualized standard deviation. The log-price shift
        enforces E[S_T] = spot * exp((rate-dividend)*maturity).
        """
        if option not in {"call", "put"}:
            raise ValidationError("option must be 'call' or 'put'.")
        ops = Ops(strikes, spot, maturity, rate, scale, theta, eta, omega, phi, dividend)
        k = ops.real(strikes)
        spot, t, r, scale, q = (ops.real(v) for v in (spot, maturity, rate, scale, dividend))
        if any(v.ndim != 0 for v in (spot, t, r, scale, q)) or k.ndim > 1:
            raise ValidationError("Use scalar market parameters and scalar/vector strikes.")
        if math.prod(k.shape) == 0:
            raise ValidationError("Strikes must not be empty.")
        spot = ops.check(spot, spot > 0, "Spot must be positive.")
        k = ops.check(k, k > 0, "Strikes must be positive.")
        t = ops.check(t, t >= 0, "Maturity must be nonnegative.")
        scale = ops.check(scale, scale >= 0, "Scale must be nonnegative.")
        x, p = self._distribution(ops, theta, eta, omega, phi)
        xp = ops.xp
        # Avoid an infinite derivative of sqrt at expiry. Scale multiplies a
        # smooth positive-time term and all expiry payoffs are intrinsic.
        positive_t = xp.where(t > 0, t, ops.array(1.0))
        spread = scale * xp.sqrt(positive_t) * (x / self.steps)
        spread = xp.where(t > 0, spread, ops.array(0.0))
        spread = ops.check(spread, xp.isfinite(spread), "Walk dispersion exceeds precision.")
        # Shift by the support maximum before exponentiation. Reject extreme
        # scales whose positive mass is numerically lost rather than clipping.
        shift = ops.stop(ops.max(spread))
        centered = xp.exp(spread - shift)
        mean = ops.sum(p * centered)
        mean = ops.check(mean, mean > 0, "Martingale normalization underflowed.")
        forward = spot * xp.exp((r - q) * t)
        terminal = forward * (centered / mean)
        terminal = ops.check(terminal, xp.isfinite(terminal), "Terminal prices exceed precision.")
        count = math.prod(k.shape) or 1
        admission(
            6 * count * (self.steps + 1),
            self.max_memory_mb,
            work=count * (self.steps + 1),
            max_work=self.max_work,
        )
        payoff = terminal - k[..., None] if option == "call" else k[..., None] - terminal
        value = xp.exp(-r * t) * ops.sum(p * ops.maximum(payoff, 0))
        intrinsic = ops.maximum(spot - k if option == "call" else k - spot, 0)
        value = xp.where((t == 0) & xp.isfinite(value), intrinsic, value)
        return ops.check(value, xp.isfinite(value), "Option price exceeds precision.")

    def calibrate(
        self,
        strikes,
        market_prices,
        *,
        spot,
        maturity,
        rate,
        dividend=0.0,
        option="call",
        max_evaluations=200,
    ):
        """Bounded least-squares calibration (eta fixed at zero to remove redundancy).

        This fits one price smile only. Use independent maturities or held-out
        strikes to decide whether the additional model complexity is useful.
        """
        from scipy.optimize import least_squares

        k = np.asarray(strikes, dtype=float)
        market = np.asarray(market_prices, dtype=float)
        if (
            k.ndim != 1
            or len(k) < 4
            or k.shape != market.shape
            or not np.all(np.isfinite(market))
            or np.any(market < 0)
            or len(np.unique(k)) < 4
        ):
            raise ValidationError("Calibration needs at least four distinct strikes and prices.")
        evaluations = integer(max_evaluations, "max_evaluations", 1)

        def residual(params):
            theta, omega, phi, scale = params
            return (
                self.prices(
                    k,
                    spot=spot,
                    maturity=maturity,
                    rate=rate,
                    dividend=dividend,
                    theta=theta,
                    omega=omega,
                    phi=phi,
                    scale=scale,
                    option=option,
                )
                - market
            )

        result = least_squares(
            residual,
            [math.pi / 4, math.pi / 2, math.pi / 2, 0.25],
            bounds=([0, 0, -math.pi, 0], [math.pi / 2, math.pi, math.pi, 5]),
            max_nfev=evaluations,
        )
        return QuantumWalkFit(
            *map(float, result.x),
            float(np.sqrt(np.mean(result.fun**2))),
            bool(result.success),
            int(result.nfev),
        )
