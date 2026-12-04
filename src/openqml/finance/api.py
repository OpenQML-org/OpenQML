"""Small financial entry points; policies and native results stay explicit."""

import math

from ..compute.kernel import compute_operation
from ..errors import ResourceError, ValidationError, _as_tuple
from ..ir.parameters import real
from ._array import Ops
from ._results import PayoffEstimate


def _amplitude_tolerance(error, scale, discount):
    e, ee = math.frexp(error)
    s, se = math.frexp(scale)
    d, de = math.frexp(discount)
    exponent = ee - se - de
    return 1.0 if exponent >= 1 else min(1.0, math.ldexp(e / s / d, exponent))


def _price_value(discount, anchor, slope, probability):
    value = discount * (anchor + slope * probability)
    if not math.isfinite(value):
        raise ResourceError("Discounted payoff exceeds finite precision.")
    return value


def _point_price(value):
    return PayoffEstimate(value, ((value, value),), 1.0, None)


def _exact_coherent(payoff, oracle, offset, scale, discount, backend, memory, bit):
    """Use exact simulation only after backend capability/resource admission."""
    from dataclasses import replace

    import numpy as np

    from ..runtime.backends import ExecutionOptions, get_backend
    from ..runtime.scheduler import PriorityBackend, resolve_backend
    from ..sim._mps import MPSBackend
    from ..sim.dense import expectation, statevector
    from ..sim.density import density_matrix

    source = payoff.preparation if payoff is not None else oracle.preparation
    options = ExecutionOptions(max_memory_mb=memory)
    if isinstance(backend, str) and backend in {"torch", "jax"}:
        device = backend
    else:
        device = get_backend(backend)
        if isinstance(device, PriorityBackend):
            device = replace(device, require_exact=True)
        if device.capabilities.density_matrix and (
            getattr(device, "noise_model", None) is not None
            or getattr(device, "method", None) == "density_matrix"
            or not callable(getattr(device, "run", None))
        ):
            try:
                probabilities = np.diagonal(
                    density_matrix(source, backend=device, max_memory_mb=memory)
                ).real.clip(min=0)
            except ResourceError:
                return None
            value = (
                float(payoff.classical_value(probabilities))
                if payoff is not None
                else _price_value(
                    discount,
                    offset,
                    scale,
                    probabilities.reshape((1 << oracle.good_qubit, 2, -1))[:, bit].sum(),
                )
            )
            if not math.isfinite(value):
                raise ResourceError("Discounted payoff exceeds finite precision.")
            return _point_price(value)
        if payoff is not None and isinstance(device, MPSBackend):
            oracle, payoff = payoff.oracle, None
            source = oracle.preparation
        if payoff is None and source.num_qubits <= memory * 2**20:
            from ..ir.observables import _basis_projector
            from ..sim._stabilizer import StabilizerBackend, supported
            from ..sim.adaptive import AdaptiveBackend

            observable = _basis_projector(source.num_qubits, oracle.good_qubit, bit)
            try:
                chosen = resolve_backend(
                    device, "expectations", [source], (observable,), options=options
                )
                if (
                    chosen.capabilities.native_expectations
                    and chosen.capabilities.exact_expectations
                ):
                    p = float(expectation(source, observable, backend=chosen, max_memory_mb=memory))
                    # Pauli subtraction near zero can erase a representable
                    # event. MPS projects directly and Clifford masses are discrete.
                    small = p < np.sqrt(np.finfo(float).eps)
                    direct = isinstance(chosen, (MPSBackend, StabilizerBackend))
                    if small and isinstance(chosen, AdaptiveBackend):
                        if not supported(source):
                            from ..sim.readout import plan_readout

                            cone = plan_readout(source, (observable,))
                            p = (
                                MPSBackend(layout="auto")
                                .readout(cone.circuit, cone.observables, options=options)
                                .values[0]
                            )
                        direct = True
                    if direct or not small:
                        return _point_price(_price_value(discount, offset, scale, p))
            except ResourceError:
                pass
        try:
            device = resolve_backend(device, "statevector", [source], options=options)
        except ResourceError:
            return None
        if (
            not callable(getattr(device, "run", None))
            or not device.capabilities.deterministic_expectations
        ):
            return None
    try:
        state = statevector(source, backend=device, max_memory_mb=memory)
    except ResourceError:
        return None
    state = state.detach().cpu().numpy() if hasattr(state, "detach") else np.asarray(state)
    p = abs(state) ** 2
    if payoff is None:
        return _point_price(
            _price_value(
                discount, offset, scale, p.reshape((1 << oracle.good_qubit, 2, -1))[:, bit].sum()
            )
        )
    value = float(payoff.classical_value(p))
    if not math.isfinite(value):
        raise ResourceError("Discounted payoff exceeds finite precision.")
    return _point_price(value)


@compute_operation
def allocate(
    returns=None,
    *,
    risk=None,
    mean=None,
    probabilities=None,
    previous=None,
    caps=1,
    fees=0,
    budget=1,
    shrinkage=0.1,
    variance_floor=1e-8,
    risk_aversion=None,
    turnover=None,
    ridge=None,
    tolerance=None,
    max_memory_mb=None,
    warm_start=None,
    plan=None,
):
    """Allocate directly from [...,samples,assets] arithmetic return observations.

    Arrays and gradients remain native. Supply a FactorRisk instead of returns
    for an existing risk model. Policy options belong either here or in plan.
    """
    from .allocation import AllocationPlan
    from .risk import factor_risk

    policy = {
        k: v
        for k, v in dict(
            risk_aversion=risk_aversion,
            turnover=turnover,
            ridge=ridge,
            tolerance=tolerance,
            max_memory_mb=max_memory_mb,
        ).items()
        if v is not None
    }
    if plan is not None and (policy or not isinstance(plan, AllocationPlan)):
        raise ValidationError("Supply an AllocationPlan or inline policy options.")
    plan = AllocationPlan(**policy) if plan is None else plan
    if (returns is None) == (risk is None):
        raise ValidationError("Supply return observations or a FactorRisk.")
    if risk is None:
        risk = factor_risk(
            returns,
            probabilities,
            shrinkage=shrinkage,
            variance_floor=variance_floor,
            max_memory_mb=plan.max_memory_mb,
        )
    elif probabilities is not None:
        raise ValidationError("FactorRisk already owns its probability masses.")
    return plan.solve(
        risk.mean if mean is None else mean,
        risk,
        previous=previous,
        caps=caps,
        fees=fees,
        budget=budget,
        warm_start=warm_start,
    )


@compute_operation
def price(
    payoffs=None,
    *,
    probabilities=None,
    preparation=None,
    oracle=None,
    bounds=None,
    discount=1,
    method="auto",
    error=0.01,
    confidence=0.95,
    max_queries=100_000,
    max_power=32,
    visibility=1,
    backend="auto",
    seed=None,
    plan=None,
    strict=True,
    control_values=None,
    control_expectation=None,
    control_coefficient=1,
    max_memory_mb=128,
):
    """Discounted bounded expectation, with exact summation preferred when possible.

    Quantum mode requires an actual coherent preparation or AmplitudeOracle.
    Bounds describe the payoff encoded in the marked amplitude. The caller
    supplies the pricing measure; a forecast distribution is not risk-neutral.
    """
    discount, error, confidence = real(discount), real(error), real(confidence)
    if discount <= 0 or error <= 0 or not 0 < confidence < 1 or type(strict) is not bool:
        raise ValidationError("Use positive discount/error and confidence in (0,1).")
    if method not in {"auto", "classical", "quantum"}:
        raise ValidationError("Pricing method must be auto, classical or quantum.")
    if bounds is not None:
        bounds = tuple(real(v) for v in _as_tuple(bounds, "bounds"))
        if len(bounds) != 2 or bounds[0] > bounds[1]:
            raise ValidationError("Provide two ordered payoff bounds.")
    if (control_values is None) != (control_expectation is None):
        raise ValidationError("Supply both control values and their known expectation.")
    if control_values is not None:
        control_expectation, control_coefficient = (
            real(control_expectation),
            real(control_coefficient),
        )
    if plan is not None or probabilities is None or method == "quantum":
        from ..sim.adaptive_amplitude import AdaptiveAmplitudeEstimationPlan
        from ..sim.amplitude import AmplitudeEstimationPlan, AmplitudeOracle

        if plan is not None and not isinstance(
            plan, (AmplitudeEstimationPlan, AdaptiveAmplitudeEstimationPlan)
        ):
            raise ValidationError("Supply a fixed or adaptive amplitude plan.")
    if probabilities is not None and method != "quantum":
        if payoffs is None:
            raise ValidationError("Classical pricing needs payoffs and scenario probabilities.")
        ops = Ops(probabilities, payoffs)
        values = ops.real(payoffs)
        if values.ndim < 1 or not values.shape[-1]:
            raise ValidationError("Payoffs need a nonempty scenario axis.")
        if control_values is not None and ops.real(control_values).shape != values.shape:
            raise ValidationError("Control values must match the payoff table.")
        p = ops.probabilities(probabilities, values.shape[-1])
        return _point_price(ops.real(discount * ops.sum(p * values)))
    if plan is not None:
        if strict and plan.confidence < confidence:
            raise ValidationError(
                "The estimation plan's confidence is below the requested confidence."
            )

    if oracle is not None:
        if (
            not isinstance(oracle, AmplitudeOracle)
            or preparation is not None
            or payoffs is not None
        ):
            raise ValidationError("Use an AmplitudeOracle, or a preparation and payoff table.")
        if (
            bounds is None
            or len(bounds) != 2
            or control_values is not None
            or control_expectation is not None
        ):
            raise ValidationError("A direct oracle needs two payoff bounds and no table controls.")
        lower, upper = (real(v) for v in bounds)
        if upper < lower:
            raise ValidationError("Payoff bounds must be ordered.")
        scale, offset = upper - lower, lower
        if not math.isfinite(scale):
            raise ValidationError("Payoff encoding range must remain finite.")
        payoff = None
    else:
        if preparation is None or payoffs is None:
            raise ValidationError("Quantum pricing needs coherent preparation and bounded payoffs.")
        from .pricing import PayoffOraclePlan

        payoff = PayoffOraclePlan(
            preparation,
            payoffs,
            bounds=bounds,
            discount=discount,
            control_values=control_values,
            control_expectation=control_expectation,
            control_coefficient=control_coefficient,
            max_memory_mb=max_memory_mb,
        )
        scale, offset = payoff.scale, payoff.offset
    if scale == 0:
        return _point_price(_price_value(discount, offset, 0.0, 0.0))
    # Anchor at the smaller absolute payoff so a rare loss at bit zero
    # has the same direct evaluation as a rare gain at bit one.
    bit, anchor, slope = (
        (0, upper, -scale) if payoff is None and abs(lower) > abs(upper) else (1, offset, scale)
    )
    if method == "auto":
        from ..sim._mps import MPSBackend

        if isinstance(backend, MPSBackend) and backend.max_discarded_weight is not None:
            from ..compute.kernel import get_compute_kernel
            from ..ir.observables import _basis_projector
            from ..runtime.backends import ExecutionOptions
            from ..sim.readout import certified_readout

            marked = oracle if payoff is None else payoff.oracle
            good, width = marked.good_qubit, marked.preparation.num_qubits
            budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
            if width > min(backend.max_work, budget // 8):
                raise ResourceError("Marked readout exceeds the configured work or memory budget.")
            observable = _basis_projector(width, good, bit)
            tolerance = _amplitude_tolerance(error, scale, discount)
            result = certified_readout(
                marked.preparation,
                (observable,),
                absolute_error=tolerance,
                backend=backend,
                options=ExecutionOptions(max_memory_mb=max_memory_mb),
                strict=False,
            )
            p = min(1.0, max(0.0, result.values[0]))
            distance = result.absolute_error_bounds[0]
            lo, hi = max(0.0, p - distance), min(1.0, p + distance)
            if strict and min(distance, max(p, 1.0 - p)) > tolerance:
                raise ResourceError("MPS pricing error exceeds the requested tolerance.")
            return PayoffEstimate(
                _price_value(discount, anchor, slope, p),
                (tuple(sorted(_price_value(discount, anchor, slope, v) for v in (lo, hi))),),
                1.0,
                None,
            )
    if method != "quantum":
        exact = _exact_coherent(
            payoff, oracle, anchor, slope, discount, backend, max_memory_mb, bit
        )
        if exact is not None:
            return exact
        if method == "classical":
            raise ResourceError("An exact classical pricing method did not fit the backend/budget.")
    if plan is None:
        tolerance = _amplitude_tolerance(error, scale, discount)
        if tolerance == 0:
            raise ResourceError("Pricing tolerance is smaller than representable amplitude error.")
        plan = AdaptiveAmplitudeEstimationPlan(
            tolerance=tolerance,
            confidence=confidence,
            max_power=max_power,
            max_queries=max_queries,
            visibility=visibility,
            max_memory_mb=max_memory_mb,
        )
    if payoff is not None:
        estimate = payoff.estimate(plan, backend=backend, seed=seed)
    else:
        result = plan.run(oracle, backend=backend, seed=seed)
        intervals = tuple(
            (_price_value(discount, offset, scale, a), _price_value(discount, offset, scale, b))
            for a, b in result.intervals
        )
        estimate = PayoffEstimate(
            _price_value(discount, offset, scale, result.probability),
            intervals,
            result.confidence,
            result,
        )
    lo, hi = estimate.interval
    if not math.isfinite(estimate.value) or any(
        not math.isfinite(endpoint) for interval in estimate.intervals for endpoint in interval
    ):
        raise ResourceError("Discounted payoff exceeds finite precision.")
    achieved = max(abs(estimate.value - lo), abs(hi - estimate.value))
    if strict and (achieved > error or estimate.confidence < confidence):
        raise ResourceError(
            f"Pricing budget did not reach error={error}; achieved bound={achieved}. "
            "Increase the budget, improve calibrated contrast, or inspect with strict=False."
        )
    return estimate
