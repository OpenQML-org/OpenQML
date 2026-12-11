"""
Regression tests for v0.76.2 Round-6 error mitigation, classical shadows, and ShotBackend fixes.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.sim.batch import expectations_batch
from openqml.sim.dense import expectation
from openqml.sim.error_mitigation import (
    NoisyDensityExecutor,
    SparsePauliLindbladModel,
    mitigate_cdr,
    mitigate_pec,
    mitigate_zne,
)
from openqml.sim.measurement import ShotBackend
from openqml.sim.shadow_plan import ShadowEstimatorPlan
from openqml.sim.shadows import shadow_estimate

# ---------------------------------------------------------------------------
# 1. Derandomized shadow scheduling numerical stability (large epsilon / rem_rows == 0)
# ---------------------------------------------------------------------------


def test_derandomized_shadow_plan_large_epsilon_no_nan_and_full_hits() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plan = ShadowEstimatorPlan(["ZZ"], n_measurements=20, epsilon=9.0)

    assert np.unique(plan.schedule).tolist() == [3]
    assert plan.hit_counts.tolist() == [20]

    bits = np.zeros((20, 2), dtype=np.int8)
    est = plan.estimate_from_outcomes(bits)
    assert np.all(np.isfinite(est.values))
    assert est.values.tolist() == pytest.approx([1.0])

    # Extreme epsilon (nu overflows exp(-nu) -> 0) and rem_rows == 0 (n_measurements == 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plan_extreme = ShadowEstimatorPlan(["ZZ", "XX", "II"], n_measurements=10, epsilon=100.0)
        plan_single = ShadowEstimatorPlan(["Z"], n_measurements=1, epsilon=9.0)

    assert np.all(plan_extreme.hit_counts > 0)
    assert plan_single.schedule.tolist() == [[3]]
    assert plan_single.hit_counts.tolist() == [1]


# ---------------------------------------------------------------------------
# 2. shadow_estimate & ShadowEstimate.reestimate with SparsePauliString / SparseHamiltonian
# ---------------------------------------------------------------------------


def test_shadow_estimate_and_reestimate_support_sparse_observables() -> None:
    c = Circuit(2).h(0).cx(0, 1)

    sp_zz = SparsePauliString(2, ((0, "Z"), (1, "Z")), 1.0)
    sp_xx = SparsePauliString(2, ((0, "X"), (1, "X")), 0.5)
    sp_id = SparsePauliString(2, (), 0.25)
    sh = SparseHamiltonian((sp_zz, sp_xx, sp_id))

    dense_zz = PauliString("ZZ", 1.0)
    dense_xx = PauliString("XX", 0.5)
    dense_h = Hamiltonian((dense_zz, dense_xx, PauliString("II", 0.25)))

    est_sparse = shadow_estimate(c, [sp_zz, sh], shots=256, pilot_shots=64, seed=17)
    est_dense = shadow_estimate(c, [dense_zz, dense_h], shots=256, pilot_shots=64, seed=17)

    assert np.allclose(est_sparse.values, est_dense.values, atol=1e-12)
    assert np.allclose(est_sparse.covariance, est_dense.covariance, atol=1e-12)

    # Single sparse observable
    est_single_sp = shadow_estimate(c, sp_zz, shots=128, pilot_shots=32, seed=19)
    est_single_d = shadow_estimate(c, dense_zz, shots=128, pilot_shots=32, seed=19)
    assert np.allclose(est_single_sp.values, est_single_d.values, atol=1e-12)

    # Reestimate with sparse and mixed observables
    re_sparse = est_sparse.reestimate([sp_xx, sh, dense_zz])
    re_dense = est_dense.reestimate([dense_xx, dense_h, dense_zz])
    assert np.allclose(re_sparse.values, re_dense.values, atol=1e-12)
    assert np.allclose(re_sparse.covariance, re_dense.covariance, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. mitigate_pec + NoisyDensityExecutor zero-bias virtual recovery Paulis
# ---------------------------------------------------------------------------


def test_mitigate_pec_noisy_density_executor_exact_zero_bias_over_all_8_branches() -> None:
    c1 = Circuit(1).ry(0.8, 0)
    obs = PauliString("Z")
    exact = float(expectation(c1, obs))

    p1 = 0.08
    # Exact Sparse Pauli-Lindblad rate matching depolarizing(p1): exp(-4 * lam) = 1 - 4*p1/3
    lam = -0.25 * math.log(1.0 - 4.0 * p1 / 3.0)
    model = SparsePauliLindbladModel(single_qubit_rates=(lam, lam, lam), two_qubit_rate=0.0)
    executor = NoisyDensityExecutor(single_qubit_error=p1, two_qubit_error=0.0, seed=0)

    # Enumerate all 8 recovery branches (b_x, b_y, b_z) in {0, 1}^3 exactly as mitigate_pec builds
    # them
    pauli_mul = {
        ("i", "i"): "i",
        ("i", "x"): "x",
        ("i", "y"): "y",
        ("i", "z"): "z",
        ("x", "i"): "x",
        ("x", "x"): "i",
        ("x", "y"): "z",
        ("x", "z"): "y",
        ("y", "i"): "y",
        ("y", "x"): "z",
        ("y", "y"): "i",
        ("y", "z"): "x",
        ("z", "i"): "z",
        ("z", "x"): "y",
        ("z", "y"): "x",
        ("z", "z"): "i",
    }
    p_ins = 0.5 * (1.0 - math.exp(-2.0 * lam))
    gamma = math.exp(6.0 * lam)

    branch_circuits: list[Circuit] = []
    branch_weights: list[float] = []
    for bits in itertools.product((0, 1), repeat=3):
        c = Circuit(1).ry(0.8, 0)
        net = "i"
        prob = 1.0
        sign = 1.0
        for axis, bit in zip(("x", "y", "z"), bits, strict=True):
            if bit:
                net = pauli_mul[(net, axis)]
                prob *= p_ins
                sign = -sign
            else:
                prob *= 1.0 - p_ins
        if net != "i":
            virtual_idx = len(c.operations)
            c = c.gate(net, 0)
            object.__setattr__(c, "_pec_virtual_op_indices", frozenset({virtual_idx}))
        branch_circuits.append(c)
        branch_weights.append(gamma * sign * prob)

    vals, _ = executor.run_expectation(branch_circuits, obs)
    pec_exact = float(np.dot(branch_weights, vals))
    assert abs(pec_exact - exact) < 1e-12

    # End-to-end mitigate_pec with NoisyDensityExecutor converges close to exact (far closer than
    # unmitigated)
    res = mitigate_pec(c1, obs, executor, model, num_samples=1024, seed=42)
    assert abs(res.value - exact) < abs(res.unmitigated_value - exact) * 0.35

    # Compatibility with custom user executor that only uses public Circuit API
    seen_circuits: list[Circuit] = []

    class _CustomExecutor:
        def run_expectation(self, circuits, observable, *, shots=None):
            seen_circuits.extend(circuits)
            vals_out = np.array([float(expectation(circ, observable)) for circ in circuits])
            return vals_out, np.zeros_like(vals_out)

    custom_res = mitigate_pec(c1, obs, _CustomExecutor(), model, num_samples=32, seed=7)
    assert math.isfinite(custom_res.value)
    assert len(seen_circuits) == 33  # 1 unmitigated + 32 sampled


# ---------------------------------------------------------------------------
# 4. mitigate_cdr non-Clifford detection (u/t/tdg/crx/cry/crz/cp) & keep_count cap
# ---------------------------------------------------------------------------


def test_mitigate_cdr_detects_extended_non_clifford_gates_and_never_clones_target() -> None:
    circuits_to_test = [
        Circuit(1).ry(0.7, 0),  # 1 non-Clifford <= max_non_clifford=2
        Circuit(1).u(0.6, 0.3, 0.4, 0),  # 3-param u gate
        Circuit(1).h(0).t(0).h(0),  # t gate
        Circuit(1).h(0).tdg(0).h(0),  # tdg gate
        Circuit(2).h(0).crx(0.7, 0, 1),  # crx
        Circuit(2).h(0).cry(0.7, 0, 1),  # cry
        Circuit(2).h(0).crz(0.7, 0, 1),  # crz
        Circuit(2).h(0).cp(0.7, 0, 1),  # cp
    ]

    for circ in circuits_to_test:
        obs = PauliString("Z" * circ.num_qubits)
        base_exec = NoisyDensityExecutor(single_qubit_error=0.02, two_qubit_error=0.04, seed=11)
        captured_batches: list[list[Circuit]] = []

        class _SpyExecutor:
            def run_expectation(
                self,
                circuits,
                observable,
                *,
                shots=None,
                captured_batches=captured_batches,
                base_exec=base_exec,
            ):
                captured_batches.append(list(circuits))
                return base_exec.run_expectation(circuits, observable, shots=shots)

        res = mitigate_cdr(
            circ,
            obs,
            _SpyExecutor(),
            num_training_circuits=12,
            max_non_clifford=2,
            seed=123,
        )
        assert math.isfinite(res.value)
        assert len(captured_batches) == 2
        train_batch = captured_batches[0]
        assert len(train_batch) == 12
        # No training circuit may be an exact clone of the target circuit
        for tc in train_batch:
            assert tc != circ

        # Check t/tdg replacement uses only Clifford {s, sdg, z, id}
        if any(op.name in {"t", "tdg"} for op in circ.operations):
            for tc in train_batch:
                assert all(op.name not in {"t", "tdg"} for op in tc.operations)
                assert any(op.name in {"s", "sdg", "z", "id"} for op in tc.operations)

        # Check u/crx/cry/crz/cp angles are snapped to multiples of pi/2
        if any(op.name in {"u", "crx", "cry", "crz", "cp"} for op in circ.operations):
            for tc in train_batch:
                for op in tc.operations:
                    if op.name in {"u", "crx", "cry", "crz", "cp"}:
                        for p in op.params:
                            ang = float(p.evaluate({}))
                            assert abs(ang / (0.5 * math.pi) - round(ang / (0.5 * math.pi))) < 1e-12


# ---------------------------------------------------------------------------
# 5. ShadowEstimatorPlan randomized_mom confidence radii depend on delta
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_mom_blocks", [1, 4, 10])
def test_randomized_mom_radii_strictly_increase_for_smaller_delta(n_mom_blocks: int) -> None:
    bits = np.zeros((100, 2), dtype=np.int8)
    plan_tight = ShadowEstimatorPlan(
        ["ZZ", "XX"],
        n_measurements=100,
        mode="randomized_mom",
        delta=0.5,
        n_mom_blocks=n_mom_blocks,
        seed=5,
    )
    plan_mid = ShadowEstimatorPlan(
        ["ZZ", "XX"],
        n_measurements=100,
        mode="randomized_mom",
        delta=0.05,
        n_mom_blocks=n_mom_blocks,
        seed=5,
    )
    plan_strict = ShadowEstimatorPlan(
        ["ZZ", "XX"],
        n_measurements=100,
        mode="randomized_mom",
        delta=1e-9,
        n_mom_blocks=n_mom_blocks,
        seed=5,
    )

    r_tight = plan_tight.estimate_from_outcomes(bits).confidence_radii
    r_mid = plan_mid.estimate_from_outcomes(bits).confidence_radii
    r_strict = plan_strict.estimate_from_outcomes(bits).confidence_radii

    assert np.all(np.isfinite(r_strict))
    assert np.all(r_strict > r_mid)
    assert np.all(r_mid > r_tight)


# ---------------------------------------------------------------------------
# 6. mitigate_zne handles valid 0-unitary-gate circuits cleanly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extrapolator", ["richardson", "exponential", "linear"])
def test_mitigate_zne_zero_unitary_gate_circuits(extrapolator: str) -> None:
    c_empty = Circuit(2)
    c_barrier = Circuit(2).barrier(0, 1)
    c_channel = Circuit(1).depolarizing(0.05, 0)

    for circ, obs in (
        (c_empty, PauliString("ZZ")),
        (c_barrier, PauliString("ZI")),
        (c_channel, PauliString("Z")),
    ):
        base_exec = NoisyDensityExecutor(single_qubit_error=0.02, two_qubit_error=0.04, seed=3)
        calls: list[int] = []

        class _CountingExec:
            def run_expectation(
                self, circuits, observable, *, shots=None, calls=calls, base_exec=base_exec
            ):
                calls.append(len(circuits))
                return base_exec.run_expectation(circuits, observable, shots=shots)

        res = mitigate_zne(circ, obs, _CountingExec(), extrapolator=extrapolator)
        assert calls == [1]
        assert res.value == pytest.approx(res.unmitigated_value)
        assert res.sampling_overhead == pytest.approx(1.0)
        assert res.diagnostics["effective_scales"] == (1.0,)

    # Reset-only circuit must still be rejected
    with pytest.raises(ValidationError, match="reset"):
        mitigate_zne(
            Circuit(1).reset(0),
            PauliString("Z"),
            NoisyDensityExecutor(seed=3),
            extrapolator=extrapolator,
        )


# ---------------------------------------------------------------------------
# 7. ShotBackend.capabilities.sparse_observables == True
# ---------------------------------------------------------------------------


def test_shot_backend_capabilities_supports_sparse_observables() -> None:
    backend = ShotBackend("numpy", shots=2048, seed=13)
    assert backend.capabilities.sparse_observables is True

    c = Circuit(2).h(0).cx(0, 1)
    sp_zz = SparsePauliString(2, ((0, "Z"), (1, "Z")), 1.0)
    sh = SparseHamiltonian((sp_zz, SparsePauliString(2, (), 0.5)))

    dense_zz = PauliString("ZZ", 1.0)
    dense_h = Hamiltonian((dense_zz, PauliString("II", 0.5)))

    vals_sparse = expectations_batch([c], [sp_zz, sh], backend=backend)
    vals_dense = expectations_batch(
        [c], [dense_zz, dense_h], backend=ShotBackend("numpy", shots=2048, seed=13)
    )

    assert vals_sparse.shape == (1, 2)
    assert np.allclose(vals_sparse, vals_dense, atol=1e-12)
    assert vals_sparse[0, 0] == pytest.approx(1.0, abs=1e-9)
    assert vals_sparse[0, 1] == pytest.approx(1.5, abs=1e-9)
