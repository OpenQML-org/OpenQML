"""Coherent discrete-time quantum walk for option smile and payoff modeling.

The walk is evolved deterministically on the selected array backend (NumPy,
PyTorch, or JAX). Supports parameterized or custom/time-dependent 2x2 unitary
coins, arbitrary initial wavepackets, custom terminal-price mappings, arbitrary
differentiable payoffs, and multi-start bounded calibration.
"""

import math
from collections.abc import Callable, Sequence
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
    eta: float = 0.0


def _parse_coin_matrix(ops, matrix):
    """Extract real/imag entries ((u00r, u00i), (u01r, u01i), (u10r, u10i), (u11r, u11i))."""
    arr = np.asarray(matrix, dtype=complex)
    if arr.shape != (2, 2) or not np.all(np.isfinite(arr)):
        raise ValidationError("Custom coin must be a finite 2x2 unitary matrix.")
    if not np.allclose(arr.conj().T @ arr, np.eye(2), atol=1e-6):
        raise ValidationError("Custom coin matrix must be unitary.")
    return tuple(
        (ops.array(float(arr[i, j].real)), ops.array(float(arr[i, j].imag)))
        for i in (0, 1)
        for j in (0, 1)
    )


class QuantumWalkPricer:
    """Parameterized or custom-coin 1D quantum walk; NumPy, Torch and JAX."""

    def __init__(self, steps=128, *, max_memory_mb=None, max_work=None):
        self.steps = integer(steps, "steps", 1)
        self.max_memory_mb = max_memory_mb
        self.max_work = None if max_work is None else integer(max_work, "max_work", 1)

    @staticmethod
    def _packet_width(initial_state):
        if initial_state is None:
            return 1
        components = (
            initial_state
            if isinstance(initial_state, tuple) and len(initial_state) == 4
            else (initial_state,)
        )
        shapes = [tuple(v.shape) if hasattr(v, "shape") else np.shape(v) for v in components]
        if len(shapes[0]) != 1 or shapes[0][0] < 1 or any(shape != shapes[0] for shape in shapes):
            raise ValidationError(
                "Initial wavepacket must have nonempty, equally sized one-dimensional components."
            )
        return int(shapes[0][0])

    def _initial_wavepacket(self, ops, omega, phi, initial_state):
        xp = ops.xp
        if initial_state is None:
            initial = ops.array([1.0])
            zero = initial * 0
            return (
                initial * xp.cos(omega / 2),
                zero,
                initial * xp.sin(omega / 2) * xp.cos(phi),
                initial * xp.sin(omega / 2) * xp.sin(phi),
            ), True
        if isinstance(initial_state, tuple) and len(initial_state) == 4:
            comps = tuple(ops.real(v) for v in initial_state)
            norm2 = ops.sum(sum(c * c for c in comps))
            norm2 = ops.check(norm2, norm2 > 0, "Initial wavepacket must have positive norm.")
            inv_norm = 1.0 / xp.sqrt(norm2)
            return tuple(c * inv_norm for c in comps), False
        pos_amp = ops.real(initial_state)
        norm2 = ops.sum(pos_amp * pos_amp)
        norm2 = ops.check(norm2, norm2 > 0, "Initial wavepacket must have positive norm.")
        pos_amp = pos_amp / xp.sqrt(norm2)
        zero = pos_amp * 0
        ur = pos_amp * xp.cos(omega / 2)
        ui = zero
        dr = pos_amp * xp.sin(omega / 2) * xp.cos(phi)
        di = pos_amp * xp.sin(omega / 2) * xp.sin(phi)
        return (ur, ui, dr, di), False

    def _distribution(self, ops, theta, eta, omega, phi, *, initial_state=None, coin=None):
        n = self.steps
        width = self._packet_width(initial_state)
        support = width + 2 * n
        # Memory includes the entire reachable light cone, not a fixed box
        # around zero which would discard amplitude from extended wavepackets.
        tape = n if ops.name != "numpy" else 1
        admission(
            24 * support * tape,
            self.max_memory_mb,
            work=32 * n * support,
            max_work=self.max_work,
        )
        theta, eta, omega, phi = (ops.real(x) for x in (theta, eta, omega, phi))
        if any(v.ndim != 0 for v in (theta, eta, omega, phi)):
            raise ValidationError("Quantum walk angles must be scalar.")
        xp = ops.xp
        left = -(width // 2) - n
        x = ops.array(np.arange(left, left + support))
        state, fixed_parity = self._initial_wavepacket(ops, omega, phi, initial_state)
        padding = ops.array(np.zeros(n, dtype=float))
        state = tuple(ops.cat((padding, component, padding)) for component in state)
        zero_pad = ops.array([0.0])

        def shift(u_r, u_i, d_r, d_i):
            return (
                ops.cat((zero_pad, u_r[:-1])),
                ops.cat((zero_pad, u_i[:-1])),
                ops.cat((d_r[1:], zero_pad)),
                ops.cat((d_i[1:], zero_pad)),
            )

        if coin is None:
            c, s = xp.cos(theta), xp.sin(theta)
            a, b = c * xp.cos(eta), c * xp.sin(eta)

            def advance(current):
                ur, ui, dr, di = current
                u_r = a * ur - b * ui + s * dr
                u_i = b * ur + a * ui + s * di
                d_r = s * ur - a * dr - b * di
                d_i = s * ui - a * di + b * dr
                return shift(u_r, u_i, d_r, d_i)

            if ops.name == "jax":
                from jax import lax

                state = lax.fori_loop(0, n, lambda _, current: advance(current), state)
            else:
                for _ in range(n):
                    state = advance(state)
        elif callable(coin):
            for step in range(n):
                (u00r, u00i), (u01r, u01i), (u10r, u10i), (u11r, u11i) = _parse_coin_matrix(
                    ops, coin(step)
                )
                ur, ui, dr, di = state
                u_r = u00r * ur - u00i * ui + u01r * dr - u01i * di
                u_i = u00i * ur + u00r * ui + u01i * dr + u01r * di
                d_r = u10r * ur - u10i * ui + u11r * dr - u11i * di
                d_i = u10i * ur + u10r * ui + u11i * dr + u11r * di
                state = shift(u_r, u_i, d_r, d_i)
        else:
            (u00r, u00i), (u01r, u01i), (u10r, u10i), (u11r, u11i) = _parse_coin_matrix(ops, coin)

            def advance_custom(current):
                ur, ui, dr, di = current
                u_r = u00r * ur - u00i * ui + u01r * dr - u01i * di
                u_i = u00i * ur + u00r * ui + u01i * dr + u01r * di
                d_r = u10r * ur - u10i * ui + u11r * dr - u11i * di
                d_i = u10i * ur + u10r * ui + u11i * dr + u11r * di
                return shift(u_r, u_i, d_r, d_i)

            if ops.name == "jax":
                from jax import lax

                state = lax.fori_loop(0, n, lambda _, current: advance_custom(current), state)
            else:
                for _ in range(n):
                    state = advance_custom(state)

        if fixed_parity:
            # Parity of the walk is fixed when starting strictly at x = 0.
            p = sum(v[::2] ** 2 for v in state)
            return x[::2], ops.probabilities(p, n + 1)
        p = sum(v**2 for v in state)
        return x, ops.probabilities(p, support)

    @financial_precision
    def distribution(
        self,
        theta,
        *,
        eta=0.0,
        omega=math.pi / 2,
        phi=math.pi / 2,
        initial_state=None,
        coin=None,
    ):
        """Return Born probabilities on the complete reachable position support.

        A custom initial wavepacket can have any positive length, centered
        using positions starting at `-(width // 2)`. Its support expands by
        one site on either end per step; the point source retains parity.
        """
        extra = initial_state if isinstance(initial_state, tuple) else (initial_state,)
        ops = Ops(theta, eta, omega, phi, *extra)
        return self._distribution(
            ops, theta, eta, omega, phi, initial_state=initial_state, coin=coin
        )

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
        initial_state=None,
        coin=None,
        payoff: Callable | None = None,
        terminal_map: Callable | None = None,
    ):
        """Discounted European or custom-payoff prices on one maturity, differentiable.

        scale controls the ballistic walk's log-price dispersion; it is not
        necessarily an annualized standard deviation. The log-price shift
        enforces E[S_T] = spot * exp((rate-dividend)*maturity).
        Provide payoff(terminal, strikes) for arbitrary European payoffs (e.g.
        digital, straddle, power options) or terminal_map(x, steps, maturity, scale)
        for custom log-return mappings.
        """
        if payoff is None and option not in {"call", "put"}:
            raise ValidationError("option must be 'call' or 'put' unless a custom payoff is given.")
        if payoff is not None and not callable(payoff):
            raise ValidationError("payoff must be a callable accepting (terminal, strikes).")
        if terminal_map is not None and not callable(terminal_map):
            raise ValidationError(
                "terminal_map must be a callable accepting (x, steps, maturity, scale)."
            )
        extra = initial_state if isinstance(initial_state, tuple) else (initial_state,)
        ops = Ops(strikes, spot, maturity, rate, scale, theta, eta, omega, phi, dividend, *extra)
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
        x, p = self._distribution(
            ops, theta, eta, omega, phi, initial_state=initial_state, coin=coin
        )
        xp = ops.xp
        # Avoid an infinite derivative of sqrt at expiry. Scale multiplies a
        # smooth positive-time term and all expiry payoffs are intrinsic.
        positive_t = xp.where(t > 0, t, ops.array(1.0))
        if terminal_map is None:
            spread = scale * xp.sqrt(positive_t) * (x / self.steps)
        else:
            spread = ops.real(terminal_map(x, self.steps, positive_t, scale))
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
        support_size = int(x.shape[0])
        count = math.prod(k.shape) or 1
        admission(
            6 * count * support_size,
            self.max_memory_mb,
            work=count * support_size,
            max_work=self.max_work,
        )
        if payoff is None:
            raw_payoff = terminal - k[..., None] if option == "call" else k[..., None] - terminal
            payoff_vals = ops.maximum(raw_payoff, 0)
            intrinsic = ops.maximum(spot - k if option == "call" else k - spot, 0)
        else:
            payoff_vals = ops.real(payoff(terminal, k[..., None]))
            intrinsic = ops.real(payoff(spot, k))
        value = xp.exp(-r * t) * ops.sum(p * payoff_vals)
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
        fit_eta: bool = False,
        initial_guess: Sequence[float] | None = None,
        bounds: tuple[Sequence[float], Sequence[float]] | None = None,
        n_starts: int = 1,
        seed: int | None = None,
        initial_state=None,
        payoff: Callable | None = None,
        terminal_map: Callable | None = None,
    ):
        """Bounded least-squares calibration with optional eta fitting and multi-start.

        This fits one price smile only. Use independent maturities or held-out
        strikes to decide whether the additional model complexity is useful.
        """
        from scipy.optimize import least_squares

        k = np.asarray(strikes, dtype=float)
        market = np.asarray(market_prices, dtype=float)
        n_params = 5 if fit_eta else 4
        if (
            k.ndim != 1
            or len(k) < n_params
            or k.shape != market.shape
            or not np.all(np.isfinite(market))
            or np.any(market < 0)
            or len(np.unique(k)) < n_params
        ):
            raise ValidationError(
                f"Calibration needs at least {n_params} distinct strikes and nonnegative prices."
            )
        evaluations = integer(max_evaluations, "max_evaluations", 1)
        starts = integer(n_starts, "n_starts", 1)

        if bounds is None:
            if fit_eta:
                lower = [0.0, 0.0, -math.pi, 0.0, -math.pi]
                upper = [math.pi / 2, math.pi, math.pi, 5.0, math.pi]
            else:
                lower = [0.0, 0.0, -math.pi, 0.0]
                upper = [math.pi / 2, math.pi, math.pi, 5.0]
        else:
            lower = [float(v) for v in bounds[0]]
            upper = [float(v) for v in bounds[1]]
            if len(lower) != n_params or len(upper) != n_params:
                raise ValidationError(f"bounds must provide {n_params} lower and upper values.")
            if any(
                not (math.isfinite(lo) and math.isfinite(hi) and lo < hi)
                for lo, hi in zip(lower, upper, strict=True)
            ):
                raise ValidationError("Each bound must satisfy finite lower < upper.")

        if initial_guess is None:
            x0 = [math.pi / 4, math.pi / 2, math.pi / 2, 0.25] + ([0.0] if fit_eta else [])
        else:
            x0 = [float(v) for v in initial_guess]
            if len(x0) != n_params:
                raise ValidationError(f"initial_guess must have length {n_params}.")
        x0 = [min(max(v, lo), hi) for v, lo, hi in zip(x0, lower, upper, strict=True)]

        def residual(params):
            if fit_eta:
                theta, omega, phi, scale, eta_val = params
            else:
                theta, omega, phi, scale = params
                eta_val = 0.0
            return (
                self.prices(
                    k,
                    spot=spot,
                    maturity=maturity,
                    rate=rate,
                    dividend=dividend,
                    theta=theta,
                    eta=eta_val,
                    omega=omega,
                    phi=phi,
                    scale=scale,
                    option=option,
                    initial_state=initial_state,
                    payoff=payoff,
                    terminal_map=terminal_map,
                )
                - market
            )

        candidates = [x0]
        if starts > 1:
            rng = np.random.default_rng(seed)
            for _ in range(starts - 1):
                candidates.append(
                    [float(rng.uniform(lo, hi)) for lo, hi in zip(lower, upper, strict=True)]
                )

        best_res = None
        best_rmse = float("inf")
        total_nfev = 0
        per_start_evals = max(1, evaluations // starts)
        for idx, start_pt in enumerate(candidates):
            budget = evaluations - total_nfev if idx == len(candidates) - 1 else per_start_evals
            if budget < 1:
                break
            res = least_squares(residual, start_pt, bounds=(lower, upper), max_nfev=budget)
            total_nfev += int(res.nfev)
            rmse = float(np.sqrt(np.mean(res.fun**2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_res = res

        assert best_res is not None
        if fit_eta:
            theta, omega, phi, scale, eta_val = map(float, best_res.x)
        else:
            theta, omega, phi, scale = map(float, best_res.x)
            eta_val = 0.0
        return QuantumWalkFit(
            theta,
            omega,
            phi,
            scale,
            best_rmse,
            bool(best_res.success),
            total_nfev,
            eta_val,
        )
