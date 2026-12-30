"""Anytime coverage, actual Grover sampling and financially scaled precision."""

import itertools
import math
from fractions import Fraction

import pytest

import openqml as oq
from openqml.adaptive_amplitude import _confidence_sequence


@pytest.mark.parametrize("successes,shots", [(0, 8), (1, 8), (4, 8), (8, 8), (13, 29)])
def test_beta_mixture_boundaries_match_independent_exact_marginal(successes, shots):
    s, f = successes, shots - successes
    marginal = Fraction(
        math.factorial(2 * s) * math.factorial(2 * f),
        4**shots * math.factorial(s) * math.factorial(f) * math.factorial(shots),
    )
    threshold = math.log(20)
    lo, hi = _confidence_sequence(s, shots, threshold)
    for q in (lo, hi):
        if 0 < q < 1:
            log_e = math.log(float(marginal)) - s * math.log(q) - f * math.log1p(-q)
            if log_e != pytest.approx(threshold, abs=2e-10):
                pytest.fail("Unexpected result.")
    if not (lo <= s / shots <= hi):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("probability", [0.05, 0.25, 0.5, 0.9])
def test_time_uniform_coverage_by_complete_path_enumeration(probability):
    covered = 0.0
    for path in itertools.product((0, 1), repeat=9):
        successes, valid = 0, True
        for n, bit in enumerate(path, 1):
            successes += bit
            lo, hi = _confidence_sequence(successes, n, math.log(20))
            valid &= lo - 1e-14 <= probability <= hi + 1e-14
        if valid:
            covered += probability**successes * (1 - probability) ** (9 - successes)
    if not (covered >= 0.95 - 1e-12):
        pytest.fail("Unexpected result.")


def test_adaptive_depth_and_stopping_keep_joint_coverage():
    plan = oq.AdaptiveAmplitudeEstimationPlan(max_power=1, confidence=0.9)
    theta = 0.41
    probability = math.sin(theta) ** 2
    covered, total = 0.0, 0.0
    for path in itertools.product((0, 1), repeat=8):
        records = {0: {"0": 0, "1": 0}, 1: {"0": 0, "1": 0}}
        ones, mass, valid = 0, 1.0, True
        for bit in path:
            depth = ones % 2
            rate = math.sin((2 * depth + 1) * theta) ** 2
            mass *= rate if bit else 1 - rate
            records[depth][str(bit)] += 1
            ones += bit
            try:
                result = plan.fit_counts(records)
                valid &= any(a - 1e-14 <= probability <= b + 1e-14 for a, b in result.intervals)
            except oq.BackendError:
                valid = False
        total += mass
        if valid:
            covered += mass
    if total != pytest.approx(1):
        pytest.fail("Unexpected result.")
    if not (covered >= plan.confidence - 1e-12):
        pytest.fail("Unexpected result.")


def _oracle(p=0.23, **options):
    return oq.AmplitudeOracle(oq.Circuit(1).ry(2 * math.asin(math.sqrt(p)), 0), 0, **options)


def test_adaptive_execution_reaches_precision_with_actual_amplification():
    plan = oq.AdaptiveAmplitudeEstimationPlan(tolerance=0.025, confidence=0.99, max_queries=30_000)
    result = plan.run(_oracle(), backend="numpy", seed=41)
    if not (result.converged and result.error_bound <= plan.tolerance):
        pytest.fail("Unexpected result.")
    if not (any(a <= 0.23 <= b for a, b in result.intervals)):
        pytest.fail("Unexpected result.")
    if not (any(m > 0 for m in result.powers)):
        pytest.fail("Unexpected result.")
    if not (result.oracle_queries <= plan.max_queries):
        pytest.fail("Unexpected result.")
    if not (
        result.oracle_queries
        == sum(n * (2 * m + 1) for n, m in zip(result.shots, result.powers, strict=True))
    ):
        pytest.fail("Unexpected result.")
    if result.total_cost != result.oracle_queries:
        pytest.fail("Unexpected result.")


def test_cost_and_contrast_profiles_avoid_unproductive_deep_circuits():
    base = oq.AdaptiveAmplitudeEstimationPlan(tolerance=0.1)
    costs = (1,) + (1e9,) * (len(base.powers) - 1)
    expensive = oq.AdaptiveAmplitudeEstimationPlan(tolerance=0.1, costs=costs)
    noisy = oq.AdaptiveAmplitudeEstimationPlan(
        tolerance=0.1, visibility=(1,) + (0,) * (len(base.powers) - 1)
    )
    for plan in (expensive, noisy):
        result = plan.run(_oracle(), backend="numpy", seed=4)
        if not (result.converged and result.powers == (0,)):
            pytest.fail("Unexpected result.")
    with pytest.raises(oq.ResourceError):
        oq.AdaptiveAmplitudeEstimationPlan(visibility=0).run(_oracle(), backend="numpy")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tolerance=0),
        dict(confidence=1),
        dict(max_queries=0),
        dict(costs=0),
        dict(visibility=-0.1),
    ],
)
def test_adaptive_domain_errors(kwargs):
    with pytest.raises(oq.ValidationError):
        oq.AdaptiveAmplitudeEstimationPlan(**kwargs)


def test_compiled_depth_costs_and_direct_sampling_admission():
    from openqml.errors import ResourceError, ValidationError

    plan = oq.AdaptiveAmplitudeEstimationPlan.from_compiled_depths(
        12, 31, max_coherent_depth=110, max_power=10, max_rounds=100
    )
    if plan.powers[-1] != 3 or plan.costs != tuple(12 + 31 * m for m in plan.powers):
        pytest.fail("Depth cap or weighted costs were not applied.")
    direct = oq.AdaptiveAmplitudeEstimationPlan.from_compiled_depths(
        12, 31, max_coherent_depth=42, max_power=100
    )
    if direct.powers != (0,):
        pytest.fail("A depth-limited job must use direct sampling.")
    result = direct.fit_counts({0: {"0": 600, "1": 400}})
    if result.depth_weighted_cost(12, 31) != 12_000:
        pytest.fail("Shot-weighted depth is incorrect.")
    with pytest.raises(ResourceError, match="preparation"):
        oq.AdaptiveAmplitudeEstimationPlan.from_compiled_depths(12, 31, max_coherent_depth=11)
    with pytest.raises(ValidationError, match="explicit costs"):
        oq.AdaptiveAmplitudeEstimationPlan.from_compiled_depths(12, 31, costs=1)
