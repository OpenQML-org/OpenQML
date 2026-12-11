"""
Regression tests for v0.76.2 Round-2 QPU validation, classical shadows, and measurement plan fixes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import BackendError, ValidationError
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.runtime._validation import project_counts
from openqml.runtime.backends import BackendCapabilities
from openqml.runtime.scheduler import QPUBackend
from openqml.sim.measurement import measurement_plan
from openqml.sim.shadow_plan import ShadowEstimatorPlan
from openqml.sim.shadows import shadow_pauli_expectation_fast

# ---------------------------------------------------------------------------
# 1. QPUBackend synchronous result validation & circuit breaker failure
# ---------------------------------------------------------------------------


class _SyntheticProvider:
    def __init__(
        self,
        *,
        name: str = "synth_qpu",
        bounded_expectations: bool = True,
        exp_result=None,
        state_result=None,
        batch_result=None,
        density_result=None,
    ) -> None:
        self.name = name
        self.capabilities = BackendCapabilities(
            device_type="QPU",
            native_expectations=True,
            native_sampling=False,
            bounded_expectations=bounded_expectations,
        )
        self._exp_result = exp_result
        self._state_result = state_result
        self._batch_result = batch_result
        self._density_result = density_result

    def is_available(self) -> bool:
        return True

    def expectations_batch(self, circuits, observables, **kwargs):
        return self._exp_result

    def run(self, circuit, **kwargs):
        return self._state_result

    def run_batch(self, circuits, **kwargs):
        return self._batch_result

    def run_density(self, circuit, **kwargs):
        return self._density_result


def test_qpu_backend_validates_expectations_and_records_breaker_failure() -> None:
    c = Circuit(2, operations=(Operation("h", (0,)), Operation("cx", (0, 1))))
    obs = (PauliString("ZZ"),)

    # NaN expectation must raise BackendError and increment breaker failures (not reset)
    qpu_nan = QPUBackend(_SyntheticProvider(name="nan_qpu", exp_result=np.array([[float("nan")]])))
    qpu_nan._breaker.failure()
    qpu_nan._breaker.failure()
    with pytest.raises(BackendError):
        qpu_nan.expectations_batch((c,), obs)
    assert qpu_nan._breaker.failures == 3

    # Out-of-spectral-bound expectation must fail when bounded_expectations=True
    qpu_oob = QPUBackend(
        _SyntheticProvider(name="oob_qpu", bounded_expectations=True, exp_result=np.array([[5.0]]))
    )
    with pytest.raises(BackendError, match="spectral bound"):
        qpu_oob.expectations_batch((c,), obs)
    assert qpu_oob._breaker.failures == 1

    # When bounded_expectations=False, unbounded finite expectations succeed and reset breaker
    qpu_unbounded = QPUBackend(
        _SyntheticProvider(
            name="unbounded_qpu", bounded_expectations=False, exp_result=np.array([[5.0]])
        )
    )
    qpu_unbounded._breaker.failure()
    out = qpu_unbounded.expectations_batch((c,), obs)
    assert out[0, 0] == pytest.approx(5.0)
    assert qpu_unbounded._breaker.failures == 0


def test_qpu_backend_validates_run_run_batch_and_run_density() -> None:
    c = Circuit(1).h(0)
    valid_state = np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=np.complex128)
    valid_rho = np.outer(valid_state, valid_state.conj())

    # Unnormalized state in run()
    qpu_bad_run = QPUBackend(
        _SyntheticProvider(name="bad_run", state_result=np.array([2.0, 0.0], dtype=np.complex128))
    )
    with pytest.raises(BackendError):
        qpu_bad_run.run(c)
    assert qpu_bad_run._breaker.failures == 1

    # Valid run() resets breaker
    qpu_good_run = QPUBackend(_SyntheticProvider(name="good_run", state_result=valid_state))
    qpu_good_run._breaker.failure()
    assert np.allclose(qpu_good_run.run(c), valid_state)
    assert qpu_good_run._breaker.failures == 0

    # Invalid run_batch() length
    qpu_bad_batch = QPUBackend(_SyntheticProvider(name="bad_batch", batch_result=[valid_state]))
    with pytest.raises(BackendError):
        qpu_bad_batch.run_batch((c, c))
    assert qpu_bad_batch._breaker.failures == 1

    # Non-PSD density in run_density()
    bad_rho = np.array([[1.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    qpu_bad_rho = QPUBackend(_SyntheticProvider(name="bad_rho", density_result=bad_rho))
    with pytest.raises(BackendError):
        qpu_bad_rho.run_density(c)
    assert qpu_bad_rho._breaker.failures == 1

    # Valid run_density() succeeds
    qpu_good_rho = QPUBackend(_SyntheticProvider(name="good_rho", density_result=valid_rho))
    assert np.allclose(qpu_good_rho.run_density(c), valid_rho)
    assert qpu_good_rho._breaker.failures == 0


# ---------------------------------------------------------------------------
# 2. ShadowEstimatorPlan(mode="derandomized", bound="mom")
# ---------------------------------------------------------------------------


def test_derandomized_mom_uses_all_samples_avoids_b1_quantization_and_valid_radius() -> None:
    plan = ShadowEstimatorPlan(
        ["ZZ", "XX"], n_measurements=20, mode="derandomized", delta=0.05, n_mom_blocks=10
    )
    zz_hits = np.flatnonzero(plan._hits[:, 0])
    assert zz_hits.size == 10

    # Alternating +1/-1 outcomes: with b_i >= 2 (k_i = min(10, 10//2) = 5, b_i = 2),
    # every block has mean 0.0 -> median is 0.0 (instead of collapsing to +/-1 with b_i == 1).
    bits = np.zeros((20, 2), dtype=np.int8)
    for idx in zz_hits[1::2]:
        bits[idx, 1] = 1
    est_mom = plan.estimate_from_outcomes(bits, bound="mom")
    est_hoeff = plan.estimate_from_outcomes(bits, bound="hoeffding")

    assert est_mom.values[0] == pytest.approx(0.0)
    assert est_hoeff.values[0] == pytest.approx(0.0)
    assert est_mom.confidence_radii[0] > est_hoeff.confidence_radii[0]
    assert math.isfinite(est_mom.confidence_radii[0])

    # Non-divisible h_i % k_i != 0 must include trailing samples via np.array_split
    plan_odd = ShadowEstimatorPlan(
        ["Z"], n_measurements=7, mode="derandomized", delta=0.05, n_mom_blocks=3
    )
    bits_a = np.zeros((7, 1), dtype=np.int8)
    bits_a[:3, 0] = (
        1  # [-1, -1, -1, +1, +1, +1, +1] -> splits: [-1,-1,-1], [+1,+1], [+1,+1] -> med=+1
    )
    bits_b = bits_a.copy()
    bits_b[6, 0] = 1  # flip the seventh sample so the median becomes zero
    assert plan_odd.estimate_from_outcomes(bits_a, bound="mom").values[0] == pytest.approx(1.0)
    assert plan_odd.estimate_from_outcomes(bits_b, bound="mom").values[0] == pytest.approx(0.0)

    # h_i == 1 falls back to empirical mean and Hoeffding radius
    plan_one = ShadowEstimatorPlan(
        ["Z"], n_measurements=1, mode="derandomized", delta=0.05, n_mom_blocks=1
    )
    est_one = plan_one.estimate_from_outcomes(np.array([[0]], dtype=np.int8), bound="mom")
    assert est_one.values[0] == pytest.approx(1.0)
    assert est_one.confidence_radii[0] == pytest.approx(math.sqrt(2.0 * math.log(2.0 / 0.05)))


# ---------------------------------------------------------------------------
# 3. shadow_pauli_expectation_fast input domain, dtype, shape, width checks
# ---------------------------------------------------------------------------


def test_shadow_pauli_expectation_fast_validation() -> None:
    # S == 0 or N == 0
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.zeros((0, 2), dtype=np.int8), np.zeros((0, 2), dtype=np.int8), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.zeros((4, 0), dtype=np.int8), np.zeros((4, 0), dtype=np.int8), []
        )

    # Boolean / non-integer arrays rejected
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.zeros((4, 2), dtype=bool), np.zeros((4, 2), dtype=np.int8), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.zeros((4, 2), dtype=np.int8), np.zeros((4, 2), dtype=bool), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.zeros((4, 2), dtype=np.float64), np.zeros((4, 2), dtype=np.int8), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.zeros((4, 2), dtype=np.int8), np.zeros((4, 2), dtype=np.float64), ["ZZ"]
        )

    # Out-of-domain values rejected BEFORE int8 casting (including int8 wrap-around 256)
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.full((4, 2), 5, dtype=np.int8), np.zeros((4, 2), dtype=np.int8), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.full((4, 2), -1, dtype=np.int8), np.zeros((4, 2), dtype=np.int8), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.full((4, 2), 256, dtype=np.int32), np.zeros((4, 2), dtype=np.int8), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.full((4, 2), 2, dtype=np.int8), np.full((4, 2), 2, dtype=np.int8), ["ZZ"]
        )
    with pytest.raises(ValidationError):
        shadow_pauli_expectation_fast(
            np.full((4, 2), 2, dtype=np.int8), np.full((4, 2), 256, dtype=np.int32), ["ZZ"]
        )

    # Observable width mismatch
    valid_b = np.full((4, 2), 2, dtype=np.int8)
    valid_o = np.zeros((4, 2), dtype=np.int8)
    with pytest.raises(ValidationError, match="width"):
        shadow_pauli_expectation_fast(valid_b, valid_o, ["Z"])
    with pytest.raises(ValidationError, match="width"):
        shadow_pauli_expectation_fast(valid_b, valid_o, [PauliString("ZZZ")])

    # Valid call works cleanly
    vals, errs = shadow_pauli_expectation_fast(
        valid_b, valid_o, ["ZZ", PauliString("ZI"), {0: "Z"}]
    )
    assert vals.shape == (3,)
    assert errs.shape == (3,)
    assert np.all(np.isfinite(vals))


# ---------------------------------------------------------------------------
# 4. ShadowEstimatorPlan coeffs & theta validation
# ---------------------------------------------------------------------------


def test_shadow_plan_coeffs_validation_in_estimate_and_gradient() -> None:
    plan = ShadowEstimatorPlan(["ZZ", "XX"], n_measurements=10, mode="derandomized")
    bits = np.zeros((10, 2), dtype=np.int8)

    for bad_coeffs in (
        [True, False],
        [1.0, True],
        np.array([True, False], dtype=bool),
        [1.0 + 2.0j, 0.5],
        np.array([1.0 + 0.0j, 0.5 + 0.0j]),
        ["not_a_number", "1.0"],
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [1.0],
    ):
        with pytest.raises(ValidationError):
            plan.estimate_from_outcomes(bits, coeffs=bad_coeffs)

    calls = 0

    def counting_sampler(theta, schedule):
        nonlocal calls
        calls += 1
        return bits

    # parameter_shift_gradient must reject invalid coeffs BEFORE calling sample_fn
    for bad_coeffs in ([True, False], ["bad", "1.0"], [1.0 + 1.0j, 0.0], [1.0]):
        with pytest.raises(ValidationError):
            plan.parameter_shift_gradient(np.array([0.2]), counting_sampler, bad_coeffs)
    assert calls == 0

    # Also rejects invalid coeffs even when theta is empty
    with pytest.raises(ValidationError):
        plan.parameter_shift_gradient(np.array([]), counting_sampler, [True, False])
    assert calls == 0


# ---------------------------------------------------------------------------
# 5. measurement_plan accepts SparsePauliString and SparseHamiltonian
# ---------------------------------------------------------------------------


def test_measurement_plan_accepts_sparse_observables_and_checks_widths() -> None:
    sp_zz = SparsePauliString(2, ((0, "Z"), (1, "Z")), 1.5)
    sp_id = SparsePauliString(2, (), 0.25)
    sh = SparseHamiltonian((sp_zz, sp_id))

    dense_zz = PauliString("ZZ", 1.5)
    dense_h = Hamiltonian((PauliString("ZZ", 1.5), PauliString("II", 0.25)))

    plan_sparse = measurement_plan((sp_zz, sh))
    plan_dense = measurement_plan((dense_zz, dense_h))
    assert plan_sparse == plan_dense

    # Single sparse observable
    assert measurement_plan(sp_zz) == measurement_plan(dense_zz)
    assert measurement_plan(sh) == measurement_plan(dense_h)

    # Mixed dense + sparse with matching width
    plan_mixed = measurement_plan((dense_zz, sh))
    assert plan_mixed == plan_dense

    # Mismatched widths rejected
    sp_3q = SparsePauliString(3, ((0, "Z"), (2, "Z")), 1.0)
    with pytest.raises(ValidationError, match="width"):
        measurement_plan((sp_zz, sp_3q))
    with pytest.raises(ValidationError, match="width"):
        measurement_plan((dense_zz, SparseHamiltonian((sp_3q,))))


# ---------------------------------------------------------------------------
# 6. project_counts validates bitstring keys and raises BackendError
# ---------------------------------------------------------------------------


def test_project_counts_validates_bitstrings_and_raises_backend_error() -> None:
    assert project_counts({"010": 5, "110": 3}, (1, 2)) == {"10": 8}
    assert project_counts({"010": 5}, iter((0, 2))) == {"00": 5}
    assert project_counts({"01": 5}, ()) == {"": 5}
    assert project_counts({"01": 5}, None) == {"01": 5}

    with pytest.raises(BackendError):
        project_counts({"01": 10}, (0, 5))
    with pytest.raises(BackendError):
        project_counts({"": 10}, (0,))
    with pytest.raises(BackendError):
        project_counts({123: 10}, (0,))
