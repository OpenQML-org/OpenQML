"""Correctness, equivalence, and performance tests for openqml.sim.shadow_plan."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.sim.shadow_plan import DerandomizedShadowEstimate, ShadowEstimatorPlan

_PAULI_CODE = {"I": 0, "X": 1, "Y": 2, "Z": 3}


def _make_observables(
    n_obs: int, num_qubits: int, weight: int = 3, seed: int = 42
) -> list[str]:
    rng = np.random.default_rng(seed)
    chars = ("X", "Y", "Z")
    obs: list[str] = []
    w = min(weight, num_qubits)
    for _ in range(n_obs):
        pauli = ["I"] * num_qubits
        positions = rng.choice(num_qubits, size=w, replace=False)
        for pos in positions:
            pauli[int(pos)] = chars[int(rng.integers(0, 3))]
        obs.append("".join(pauli))
    return obs


def _reference_derandomized_schedule(
    observables: list[str], n_measurements: int, epsilon: float
) -> np.ndarray:
    """Straightforward textbook HKP (2021) log-space greedy schedule reference."""
    L = len(observables)
    n = len(observables[0])
    obs_codes = np.array([[_PAULI_CODE[ch] for ch in o] for o in observables], dtype=np.uint8)
    obs_weights = np.sum(obs_codes != 0, axis=1).astype(np.int64)

    nu = 0.5 * epsilon * epsilon
    eta = -math.expm1(-nu)
    sched = np.zeros((n_measurements, n), dtype=np.uint8)
    hits_done = np.zeros(L, dtype=np.float64)

    def _log_one_minus_eta_p(p: np.ndarray) -> np.ndarray:
        is_one = np.abs(p - 1.0) <= 1e-15
        safe_p = np.where(is_one, 0.0, p)
        return np.where(is_one, -nu, np.log1p(-eta * safe_p))

    log_unassigned_step = _log_one_minus_eta_p(3.0 ** (-obs_weights.astype(np.float64)))

    for m in range(n_measurements):
        rem_rows = n_measurements - m - 1
        compatible = np.ones(L, dtype=bool)
        unassigned_supp = obs_weights.copy()
        for q in range(n):
            obs_q = obs_codes[:, q]
            best_w = 1
            best_pot = float("inf")
            for w in (1, 2, 3):
                comp_w = compatible & ((obs_q == 0) | (obs_q == w))
                unass_w = unassigned_supp - (obs_q != 0).astype(np.int64)
                p_cur = np.where(
                    comp_w, 3.0 ** (-np.maximum(unass_w, 0).astype(np.float64)), 0.0
                )
                rem_term = rem_rows * log_unassigned_step if rem_rows > 0 else 0.0
                log_terms = -nu * hits_done + _log_one_minus_eta_p(p_cur) + rem_term
                shift = float(np.max(log_terms))
                if math.isinf(shift) and shift < 0.0:
                    pot = float("-inf")
                else:
                    pot = shift + math.log(float(np.sum(np.exp(log_terms - shift))))
                if pot < best_pot:
                    best_pot = pot
                    best_w = w
            sched[m, q] = best_w
            compatible &= (obs_q == 0) | (obs_q == best_w)
            unassigned_supp -= (obs_q != 0).astype(np.int64)
        hits_done += compatible.astype(np.float64)
    return sched


def _reference_hit_matrix(observables: list[str], sched: np.ndarray) -> np.ndarray:
    obs_codes = np.array([[_PAULI_CODE[ch] for ch in o] for o in observables], dtype=np.uint8)
    match = (obs_codes[None, :, :] == 0) | (sched[:, None, :] == obs_codes[None, :, :])
    return np.all(match, axis=2)


def _reference_estimate(
    observables: list[str],
    sched: np.ndarray,
    bitstrings: np.ndarray,
    *,
    mode: str,
    delta: float,
    n_mom_blocks: int | None,
    bound: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    L = len(observables)
    M = sched.shape[0]
    obs_codes = np.array([[_PAULI_CODE[ch] for ch in o] for o in observables], dtype=np.uint8)
    obs_weights = np.sum(obs_codes != 0, axis=1).astype(np.int64)
    hits_mat = _reference_hit_matrix(observables, sched)
    hits = np.sum(hits_mat, axis=0).astype(np.int64)

    signs = 1.0 - 2.0 * np.asarray(bitstrings, dtype=np.float64)
    parities = np.ones((M, L), dtype=np.float64)
    for i in range(L):
        cols = np.flatnonzero(obs_codes[i] != 0)
        if cols.size > 0:
            parities[:, i] = np.prod(signs[:, cols], axis=1)

    values = np.empty(L, dtype=np.float64)
    radii = np.empty(L, dtype=np.float64)

    if mode == "randomized_mom" or bound == "mom":
        K = (
            int(n_mom_blocks)
            if n_mom_blocks is not None
            else min(M, max(1, int(math.ceil(2.0 * math.log(2.0 * L / delta)))))
        )
        if mode == "derandomized":
            for i in range(L):
                h_i = int(hits[i])
                if h_i == 0:
                    values[i] = float("nan")
                    radii[i] = float("inf")
                    continue
                ys = parities[hits_mat[:, i], i]
                k_i = min(K, max(1, h_i // 2))
                if k_i == 1:
                    values[i] = float(np.clip(np.mean(ys), -1.0, 1.0))
                    radii[i] = math.sqrt(2.0 * math.log(2.0 * L / delta) / h_i)
                else:
                    b_i = h_i // k_i
                    bms = [float(np.mean(blk)) for blk in np.array_split(ys, k_i)]
                    values[i] = float(np.clip(np.median(bms), -1.0, 1.0))
                    radii[i] = math.sqrt(
                        (2.0 / b_i) * (math.log(8.0) + 2.0 * math.log(L / delta) / k_i)
                    )
        else:
            B = M // K
            used = K * B
            scale = (3.0 ** obs_weights.astype(np.float64))[None, :]
            snaps = np.where(hits_mat[:used], scale * parities[:used], 0.0)
            block_means = np.mean(snaps.reshape(K, B, L), axis=1)
            values = np.clip(np.median(block_means, axis=0), -1.0, 1.0)
            if K == 1:
                delta_factor = L / delta
            else:
                log_factor = (2.0 / K) * math.log(L / delta)
                delta_factor = 4.0 * math.exp(log_factor) if log_factor < 700.0 else float("inf")
            radii = np.sqrt((3.0 ** obs_weights.astype(np.float64)) * delta_factor / max(B, 1))
    else:
        log_h = math.log(2.0 * L / delta)
        log_b = math.log(4.0 * L / delta)
        for i in range(L):
            h_i = int(hits[i])
            if h_i == 0:
                values[i] = float("nan")
                radii[i] = float("inf")
                continue
            ys = parities[hits_mat[:, i], i]
            values[i] = float(np.clip(np.mean(ys), -1.0, 1.0))
            r_hoeff = math.sqrt(2.0 * log_h / h_i)
            if h_i >= 2:
                s2 = max(float(np.var(ys, ddof=1)), 0.0)
                r_bern = math.sqrt(2.0 * s2 * log_b / h_i) + (14.0 * log_b) / (3.0 * (h_i - 1))
            else:
                r_bern = float("inf")
            if bound == "hoeffding":
                radii[i] = r_hoeff
            elif bound == "empirical_bernstein":
                radii[i] = r_bern
            else:
                log_h2 = math.log(4.0 * L / delta)
                log_b2 = math.log(8.0 * L / delta)
                rh = math.sqrt(2.0 * log_h2 / h_i)
                rb = (
                    math.sqrt(2.0 * max(float(np.var(ys, ddof=1)), 0.0) * log_b2 / h_i)
                    + (14.0 * log_b2) / (3.0 * (h_i - 1))
                    if h_i >= 2
                    else float("inf")
                )
                radii[i] = min(rh, rb)
    return values, radii, hits


def test_strict_lazy_imports_in_fresh_subprocess() -> None:
    """Importing openqml, openqml.sim, or shadow_plan must not eagerly import heavy ML backends."""
    forbidden = ("torch", "triton", "jax", "flax", "optax")
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.sim; "
        "import openqml.sim.shadow_plan; "
        f"loaded = [m for m in {forbidden!r} if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}\n{proc.stdout}"


@pytest.mark.parametrize(
    ("observables", "n_measurements", "epsilon"),
    [
        (["XXII", "YYII", "ZZII", "IXIX", "IZIZ", "IIII", "XYZI"], 24, 0.1),
        (_make_observables(80, 8, weight=3, seed=101), 30, 0.15),
        (_make_observables(40, 6, weight=5, seed=102), 20, 0.25),
        (["ZZII", "XXII", "YYII", "IIII", "ZIXI"], 12, 10.0),
        (["ZZ", "XX", "II"], 10, 100.0),
        (["Z"], 1, 0.2),
    ],
)
def test_derandomized_schedule_exact_equivalence(
    observables: list[str], n_measurements: int, epsilon: float
) -> None:
    plan = ShadowEstimatorPlan(
        observables, n_measurements=n_measurements, mode="derandomized", epsilon=epsilon
    )
    ref_sched = _reference_derandomized_schedule(observables, n_measurements, epsilon)
    ref_hits = _reference_hit_matrix(observables, ref_sched)

    assert np.array_equal(plan.schedule, ref_sched)
    assert np.array_equal(plan.build_schedule(), ref_sched)
    assert np.array_equal(plan.hit_counts, np.sum(ref_hits, axis=0))
    assert np.array_equal(plan._compute_hit_matrix(ref_sched), ref_hits)


@pytest.mark.parametrize("bound", ["hoeffding", "empirical_bernstein", "auto", "mom"])
def test_derandomized_estimation_exact_equivalence(bound: str) -> None:
    obs = _make_observables(100, 10, weight=3, seed=202) + ["I" * 10]
    plan = ShadowEstimatorPlan(obs, n_measurements=45, mode="derandomized", epsilon=0.12, delta=0.03)
    rng = np.random.default_rng(303)
    bits = rng.integers(0, 2, size=(45, 10), dtype=np.int8)
    coeffs = rng.normal(size=len(obs))

    est = plan.estimate_from_outcomes(bits, coeffs=coeffs, bound=bound)  # type: ignore[arg-type]
    ref_vals, ref_rads, ref_hits = _reference_estimate(
        obs,
        plan.schedule,
        bits,
        mode="derandomized",
        delta=0.03,
        n_mom_blocks=None,
        bound=bound,
    )

    assert isinstance(est, DerandomizedShadowEstimate)
    assert est.bound_type == ("mom" if bound == "mom" else bound)
    assert np.array_equal(est.hit_counts, ref_hits)
    np.testing.assert_allclose(est.values, ref_vals, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        est.confidence_radii, ref_rads, rtol=1e-12, atol=1e-12, equal_nan=True
    )
    # Identity observable must always have expectation +1.0
    assert est.values[-1] == pytest.approx(1.0)
    assert est.hamiltonian_value is not None
    assert est.hamiltonian_radius is not None


@pytest.mark.parametrize("n_mom_blocks", [None, 1, 5, 7])
def test_randomized_mom_estimation_exact_equivalence(n_mom_blocks: int | None) -> None:
    obs = _make_observables(120, 8, weight=3, seed=404) + ["I" * 8]
    plan = ShadowEstimatorPlan(
        obs,
        n_measurements=150,
        mode="randomized_mom",
        delta=0.04,
        n_mom_blocks=n_mom_blocks,
        seed=17,
    )
    rng = np.random.default_rng(505)
    bits = rng.integers(0, 2, size=(150, 8), dtype=np.int8)
    coeffs = rng.normal(size=len(obs))

    est = plan.estimate_from_outcomes(bits, coeffs=coeffs, bound="auto")
    ref_vals, ref_rads, ref_hits = _reference_estimate(
        obs,
        plan.schedule,
        bits,
        mode="randomized_mom",
        delta=0.04,
        n_mom_blocks=n_mom_blocks,
        bound="mom",
    )

    assert est.bound_type == "mom"
    assert np.array_equal(est.hit_counts, ref_hits)
    np.testing.assert_allclose(est.values, ref_vals, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        est.confidence_radii, ref_rads, rtol=1e-12, atol=1e-12, equal_nan=True
    )


def test_unhit_single_hit_and_zero_coeff_edge_cases() -> None:
    # With M=2 measurements across 6 Pauli strings, some hit 0 or 1 times
    obs = ["XXX", "YYY", "ZZZ", "XYZ", "ZYX", "III"]
    plan = ShadowEstimatorPlan(obs, n_measurements=2, mode="derandomized", epsilon=0.1, delta=0.05)
    bits = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.float64)
    # Zero out coefficients on unhit observables so Hamiltonian remains finite
    coeffs = np.where(plan.hit_counts > 0, 0.5, 0.0)

    for bound in ("hoeffding", "empirical_bernstein", "auto", "mom"):
        est = plan.estimate_from_outcomes(bits, coeffs=coeffs, bound=bound)  # type: ignore[arg-type]
        ref_vals, ref_rads, ref_hits = _reference_estimate(
            obs,
            plan.schedule,
            bits,
            mode="derandomized",
            delta=0.05,
            n_mom_blocks=None,
            bound=bound,
        )
        assert np.array_equal(est.hit_counts, ref_hits)
        np.testing.assert_allclose(est.values, ref_vals, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(
            est.confidence_radii, ref_rads, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        assert est.hamiltonian_value is not None and math.isfinite(est.hamiltonian_value)


def test_parameter_shift_gradient_and_immutability() -> None:
    obs = ["ZZ", "XX", "ZI", "IZ"]
    plan = ShadowEstimatorPlan(obs, n_measurements=24, mode="derandomized", epsilon=0.5)
    assert np.all(plan.hit_counts > 0)

    # Mutating returned schedule or hit_counts must not alter internal plan state
    sched_copy = plan.schedule
    sched_copy[:] = 0
    assert np.all(plan.schedule >= 1)
    hits_copy = plan.hit_counts
    hits_copy[:] = -1
    assert np.all(plan.hit_counts > 0)

    def sample_fn(theta: np.ndarray, sched: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(int(abs(np.sum(theta)) * 1000) + 1)
        return rng.integers(0, 2, size=sched.shape, dtype=np.int8)

    theta = np.array([0.3, -0.7], dtype=np.float64)
    coeffs = [1.0, -0.5, 0.25, 0.25]
    grads, radii = plan.parameter_shift_gradient(theta, sample_fn, coeffs, bound="auto")
    assert grads.shape == (2,)
    assert radii.shape == (2,)
    assert np.all(np.isfinite(grads))
    assert np.all(np.isfinite(radii)) and np.all(radii > 0.0)


def test_validation_errors_preserved() -> None:
    with pytest.raises(ValidationError):
        ShadowEstimatorPlan(["Zé"], n_measurements=4)
    with pytest.raises(ValidationError):
        ShadowEstimatorPlan(["ZQ"], n_measurements=4)
    with pytest.raises(ValidationError):
        ShadowEstimatorPlan(["ZZ", "Z"], n_measurements=4)

    plan = ShadowEstimatorPlan(["ZZ", "XX"], n_measurements=6)
    with pytest.raises(ValidationError):
        plan.estimate_from_outcomes(np.full((6, 2), 2, dtype=np.int8))
    with pytest.raises(ValidationError):
        plan.estimate_from_outcomes(np.full((6, 2), -1, dtype=np.int8))
    with pytest.raises(ValidationError):
        plan.estimate_from_outcomes(np.full((6, 2), 0.5, dtype=np.float64))
    with pytest.raises(ValidationError):
        plan.estimate_from_outcomes(np.ones((6, 2), dtype=bool))


def test_large_scale_performance_bounds() -> None:
    """Verify vectorized derandomized planning and shadow reconstruction scale smoothly."""
    obs_derand = _make_observables(1000, 16, weight=4, seed=707)
    t0 = time.perf_counter()
    plan_derand = ShadowEstimatorPlan(
        obs_derand, n_measurements=100, mode="derandomized", epsilon=0.1
    )
    t_plan = time.perf_counter() - t0
    assert plan_derand.schedule.shape == (100, 16)
    assert t_plan < 1.0, f"Derandomized planning too slow: {t_plan:.3f}s"

    rng = np.random.default_rng(808)
    bits_d = rng.integers(0, 2, size=(100, 16), dtype=np.int8)
    t0 = time.perf_counter()
    est_d = plan_derand.estimate_from_outcomes(bits_d, bound="auto")
    t_est_d = time.perf_counter() - t0
    assert est_d.values.shape == (1000,)
    assert t_est_d < 0.2, f"Derandomized estimation too slow: {t_est_d:.3f}s"

    obs_rand = _make_observables(2000, 16, weight=3, seed=909)
    t0 = time.perf_counter()
    plan_rand = ShadowEstimatorPlan(obs_rand, n_measurements=2000, mode="randomized_mom", seed=7)
    t_rplan = time.perf_counter() - t0
    assert t_rplan < 1.0, f"Randomized MoM planning too slow: {t_rplan:.3f}s"

    bits_r = rng.integers(0, 2, size=(2000, 16), dtype=np.int8)
    t0 = time.perf_counter()
    est_r = plan_rand.estimate_from_outcomes(bits_r, bound="mom")
    t_rest = time.perf_counter() - t0
    assert est_r.values.shape == (2000,)
    assert t_rest < 0.5, f"Randomized MoM estimation too slow: {t_rest:.3f}s"


def test_multiword_bitpacked_parity_above_64_qubits() -> None:
    """Verify bit-packed parity equivalence when num_qubits > 64 spans multiple uint64 words."""
    obs = _make_observables(50, 80, weight=4, seed=8080) + ["I" * 80]
    plan = ShadowEstimatorPlan(obs, n_measurements=24, mode="derandomized", epsilon=0.15, delta=0.05)
    rng = np.random.default_rng(9090)
    bits = rng.integers(0, 2, size=(24, 80), dtype=np.int8)

    for bound in ("hoeffding", "empirical_bernstein", "auto", "mom"):
        est = plan.estimate_from_outcomes(bits, bound=bound)  # type: ignore[arg-type]
        ref_vals, ref_rads, ref_hits = _reference_estimate(
            obs,
            plan.schedule,
            bits,
            mode="derandomized",
            delta=0.05,
            n_mom_blocks=None,
            bound=bound,
        )
        assert np.array_equal(est.hit_counts, ref_hits)
        np.testing.assert_allclose(est.values, ref_vals, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(
            est.confidence_radii, ref_rads, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        assert est.values[-1] == pytest.approx(1.0)
