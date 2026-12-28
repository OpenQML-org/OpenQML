"""Coherent upper-tail risk estimates using confidence-bounded ternary search."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..errors import BackendError, ValidationError
from ..ir.core import integer
from ..ir.parameters import real
from ..sim.adaptive_amplitude import AdaptiveAmplitudeEstimationPlan
from ..sim.amplitude import AmplitudeOracle


@dataclass(frozen=True)
class CVaREstimate:
    """Confidence interval for the mean loss in the specified upper tail."""

    cvar: float
    interval: tuple[float, float]
    confidence: float
    tail_probability: float
    tolerance: float
    oracle_queries: int
    oracle_evaluations: int

    @property
    def error_bound(self) -> float:
        lower, upper = self.interval
        return max(self.cvar - lower, upper - self.cvar)

    @property
    def converged(self) -> bool:
        return self.error_bound <= self.tolerance


def _search(plan, evaluate):
    # Minimize g(t) = tail*t + E[(L - t)+]. Its slopes lie in [tail-1, tail].
    # Work in these scaled units so deep tails do not amplify intermediate values.
    tail = plan.tail_probability
    left, right = 0.0, 1.0
    lower, upper = 0.0, tail  # The objective at t=1 is known exactly.
    retained, discarded = 0.0, tail
    queries = evaluations = 0
    for _ in range(plan.max_rounds):
        remaining = plan.max_queries - queries
        if remaining < 2 or (upper - lower) / tail <= 2 * plan.tolerance:
            break
        a, b = left + (right - left) / 3, right - (right - left) / 3
        if not left < a < b < right:
            break
        precision = max(tail * plan.tolerance / 4, (upper - lower) / 16)
        probes = []
        for threshold, budget in ((a, remaining // 2), (b, None)):
            available = plan.max_queries - queries if budget is None else budget
            result = evaluate(threshold, precision, plan._probe_confidence, available)
            queries += result.oracle_queries
            evaluations += 1
            lo, hi = result.interval
            limit = 1 - threshold
            if lo > math.nextafter(limit, math.inf):
                raise BackendError("The payoff confidence interval contradicts the loss bounds.")
            probes.append((tail * threshold + min(lo, limit), tail * threshold + min(hi, limit)))

        (lo_a, hi_a), (lo_b, hi_b) = probes
        upper = min(upper, hi_a, hi_b)
        # Convexity bounds any improvement in either exterior third by a
        # secant slope across the inner third. Keep the better certificate for
        # the discarded side even if the two confidence intervals overlap.
        left_bound = lo_a - max(0.0, hi_b - lo_a) * ((a - left) / (b - a))
        right_bound = lo_b - max(0.0, hi_a - lo_b) * ((right - b) / (b - a))
        cut_bound = max(left_bound, right_bound)
        discarded = min(discarded, max(retained, cut_bound))
        if left_bound > right_bound:
            left = a
        else:
            right = b

        retained = max(retained, tail * left)
        for t, lo in ((a, lo_a), (b, lo_b)):
            retained = max(retained, lo - max(tail * (t - left), (1 - tail) * (right - t)))
        lower = max(lower, min(retained, discarded))
        if lower > math.nextafter(upper, math.inf):
            raise BackendError("Payoff confidence intervals contradict a single loss distribution.")

    lo = min(lower, upper) / tail
    hi = upper / tail
    return CVaREstimate(
        lo + (hi - lo) / 2,
        (lo, hi),
        plan.confidence,
        tail,
        plan.tolerance,
        queries,
        evaluations,
    )


@dataclass(frozen=True)
class CVaREstimationPlan:
    """Estimate the mean of the worst ``tail_probability`` fraction of losses in [0, 1].

    An oracle factory supplies the coherent shortfall payoff for each threshold.
    Confidence is simultaneous over the adaptive search under the supplied
    amplitude plan's calibrated measurement model. Query counts include forward
    and inverse uses of each payoff preparation.
    """

    tail_probability: float
    tolerance: float = 0.05
    confidence: float = 0.95
    max_queries: int = 100_000
    max_rounds: int = 24
    amplitude_plan: AdaptiveAmplitudeEstimationPlan = field(
        default_factory=AdaptiveAmplitudeEstimationPlan
    )
    _probe_confidence: float = field(init=False, repr=False)

    def __post_init__(self):
        tail, tolerance, confidence = map(
            real, (self.tail_probability, self.tolerance, self.confidence)
        )
        queries = integer(self.max_queries, "max_queries", 2)
        rounds = integer(self.max_rounds, "max_rounds", 1)
        if not (0 < tail <= 1 and 0 < tolerance <= 1 and 0 < confidence < 1):
            raise ValidationError("Tail and tolerance must lie in (0, 1], confidence in (0, 1).")
        if rounds >= 1 / math.ulp(1.0):
            raise ValidationError("CVaR per-probe confidence exceeds floating-point resolution.")
        failure = (1 - confidence) / (2 * rounds)
        probe_confidence = 1 - failure
        if 1 - probe_confidence > failure:
            probe_confidence = math.nextafter(probe_confidence, 1.0)
        if probe_confidence == 1:
            raise ValidationError("CVaR per-probe confidence exceeds floating-point resolution.")
        if tail * tolerance / 4 == 0:
            raise ValidationError("CVaR probe tolerance is below floating-point resolution.")
        if not isinstance(self.amplitude_plan, AdaptiveAmplitudeEstimationPlan):
            raise ValidationError("Specify an AdaptiveAmplitudeEstimationPlan.")
        object.__setattr__(self, "tail_probability", tail)
        object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "max_queries", queries)
        object.__setattr__(self, "max_rounds", rounds)
        object.__setattr__(self, "_probe_confidence", probe_confidence)

    def run(
        self,
        payoff_oracle: Callable[[float], AmplitudeOracle],
        *,
        backend="auto",
        seed=None,
        **options,
    ):
        """Sample circuits whose marked probabilities equal E[max(loss - threshold, 0)].

        The loss distribution must be the same for all thresholds. A budget-
        limited result retains its interval and reports whether it converged.
        """
        if not callable(payoff_oracle):
            raise ValidationError("Supply a threshold-to-AmplitudeOracle callable.")
        source = self.amplitude_plan
        stream = None if seed is None else np.random.SeedSequence(integer(seed, "seed"))

        def evaluate(threshold, precision, confidence, remaining):
            oracle = payoff_oracle(threshold)
            if not isinstance(oracle, AmplitudeOracle):
                raise ValidationError("The payoff factory must return an AmplitudeOracle.")
            point = replace(
                source,
                tolerance=precision,
                confidence=confidence,
                max_queries=min(source.max_queries, remaining),
            )
            point_seed = None if stream is None else int(stream.spawn(1)[0].generate_state(1)[0])
            return point.run(oracle, backend=backend, seed=point_seed, **options)

        return _search(self, evaluate)
