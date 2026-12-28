"""CPU regressions for error mitigation, classical shadows, and shot sampling."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from openqml.errors import NumericalError, ValidationError
from openqml.ir.core import Circuit, ClassicalCondition, Operation
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.runtime.backends import BackendCapabilities, ExecutionOptions

try:
    from openqml.sim import _cpu_kernels
except ImportError:
    _cpu_kernels = None
from openqml.sim.dense import statevector
from openqml.sim.density import density_matrix
from openqml.sim.error_mitigation import (
    NoisyDensityExecutor,
    SparsePauliLindbladModel,
    fold_circuit_unitary,
    mitigate_cdr,
    mitigate_pec,
    mitigate_zne,
)
from openqml.sim.measurement import ShotBackend
from openqml.sim.shadow_plan import ShadowEstimatorPlan
from openqml.sim.shadows import shadow_pauli_expectation_fast

# ---------------------------------------------------------------------------
# 1. Mid-circuit and non-diagonal terminal measure validation in ZNE / CDR
# ---------------------------------------------------------------------------


def test_fold_zne_cdr_reject_mid_circuit_measure_and_non_diagonal_terminal_measure() -> None:
    executor = NoisyDensityExecutor(single_qubit_error=0.01, two_qubit_error=0.02, seed=7)

    # Mid-circuit measure followed by H: must be rejected everywhere
    c_mid = Circuit(1, num_clbits=1).h(0).measure(0, 0).h(0)
    with pytest.raises(ValidationError, match="mid-circuit 'measure'"):
        fold_circuit_unitary(c_mid, 3.0)
    with pytest.raises(ValidationError, match="mid-circuit 'measure'"):
        mitigate_zne(c_mid, PauliString("Z"), executor, seed=7)
    with pytest.raises(ValidationError, match="mid-circuit 'measure'"):
        mitigate_cdr(c_mid, PauliString("Z"), executor, num_training_circuits=6, seed=7)

    # Terminal measure with non-diagonal observable: must be rejected in ZNE & CDR
    c_term = Circuit(1, num_clbits=1).ry(0.6, 0).measure(0, 0)
    for bad_obs in (
        PauliString("X"),
        PauliString("Y"),
        Hamiltonian((PauliString("Z", 0.5), PauliString("X", 0.5))),
    ):
        with pytest.raises(ValidationError, match="non-diagonal"):
            mitigate_zne(c_term, bad_obs, executor, seed=7)
        with pytest.raises(ValidationError, match="non-diagonal"):
            mitigate_cdr(c_term, bad_obs, executor, num_training_circuits=6, seed=7)

    # Terminal measure (and trailing barrier) with purely diagonal I/Z observable: allowed
    c_term_barrier = (
        Circuit(2, num_clbits=2).ry(0.5, 0).cx(0, 1).measure(0, 0).barrier(0, 1).measure(1, 1)
    )
    folded, eff = fold_circuit_unitary(c_term_barrier, 3.0)
    assert eff >= 1.0
    assert all(op.name != "measure" for op in folded.operations)

    diag_obs = Hamiltonian((PauliString("ZZ", 0.7), PauliString("ZI", 0.3)))
    zne_res = mitigate_zne(c_term_barrier, diag_obs, executor, seed=7)
    cdr_res = mitigate_cdr(c_term_barrier, diag_obs, executor, num_training_circuits=6, seed=7)
    assert math.isfinite(zne_res.value)
    assert math.isfinite(cdr_res.value)


# ---------------------------------------------------------------------------
# 2. CDR controlled rotation pi-snapping & ccx/cswap/ch/unitary handling
# ---------------------------------------------------------------------------


def test_mitigate_cdr_snaps_controlled_rotations_to_pi_and_replaces_non_clifford_gates() -> None:
    base_exec = NoisyDensityExecutor(single_qubit_error=0.01, two_qubit_error=0.02, seed=11)

    class RecordingExecutor:
        def __init__(self):
            self.calls = []

        def run_expectation(self, circuits, observable, *, shots=None):
            self.calls.append(list(circuits))
            return base_exec.run_expectation(circuits, observable, shots=shots)

    # Controlled rotations must snap to k * pi (genuinely Clifford) when max_non_clifford=0
    for gate_name in ("crx", "cry", "crz", "cp"):
        c = Circuit(2).h(0)
        c = getattr(c, gate_name)(0.5 * math.pi, 0, 1)  # odd multiple of pi/2 (non-Clifford!)
        executor = RecordingExecutor()
        res = mitigate_cdr(
            c,
            PauliString("ZZ"),
            executor,
            num_training_circuits=10,
            max_non_clifford=0,
            seed=21,
        )
        assert math.isfinite(res.value)
        train_batch = executor.calls[0]
        assert len(train_batch) == 10
        for tc in train_batch:
            assert tc != c
            for op in tc.operations:
                if op.name == gate_name:
                    for p in op.params:
                        ang = float(p.evaluate({}))
                        assert abs(ang / math.pi - round(ang / math.pi)) < 1e-12

    # Non-Clifford ch, ccx, cswap, and 1Q/2Q/3Q unitary must be replaced (never cloned)
    u1 = np.array([[1.0, 0.0], [0.0, np.exp(1j * 0.37)]], dtype=np.complex128)
    u2 = np.diag([1.0, 1.0, 1.0, np.exp(1j * 0.41)])
    u3 = np.diag([1.0] * 7 + [np.exp(1j * 0.29)])
    non_clifford_circuits = [
        ("ch", Circuit(2).h(0).ch(0, 1)),
        ("ccx", Circuit(3).h(0).h(1).ccx(0, 1, 2)),
        ("cswap", Circuit(3).h(0).x(1).cswap(0, 1, 2)),
        ("unitary", Circuit(1).h(0).unitary(u1, 0).h(0)),
        ("unitary", Circuit(2).h(0).unitary(u2, 0, 1)),
        ("unitary", Circuit(3).h(0).unitary(u3, 0, 1, 2)),
    ]
    for gate_name, circ in non_clifford_circuits:
        obs = PauliString("Z" * circ.num_qubits)
        executor = RecordingExecutor()
        res = mitigate_cdr(
            circ,
            obs,
            executor,
            num_training_circuits=8,
            max_non_clifford=0,
            seed=33,
        )
        assert math.isfinite(res.value)
        train_batch = executor.calls[0]
        assert len(train_batch) == 8
        for tc in train_batch:
            assert tc != circ
            assert all(op.name != gate_name for op in tc.operations)


# ---------------------------------------------------------------------------
# 3. PEC num_samples==1 SE, control-flow/reset rejection, 3Q noise handling
# ---------------------------------------------------------------------------


def test_mitigate_pec_single_sample_se_control_flow_rejection_and_3q_noise() -> None:
    c = Circuit(1).ry(0.5, 0)
    obs = PauliString("Z")
    model = SparsePauliLindbladModel(single_qubit_rates=(0.01, 0.01, 0.01), two_qubit_rate=0.02)

    class _FixedSeExec:
        def run_expectation(self, circuits, observable, *, shots=None):
            n = len(circuits)
            return np.full(n, 0.8, dtype=np.float64), np.full(n, 0.05, dtype=np.float64)

    res = mitigate_pec(c, obs, _FixedSeExec(), model, num_samples=1, shots=400, seed=5)
    gamma = res.diagnostics["gamma"]
    assert res.std_error == pytest.approx(gamma * 0.05, rel=1e-12)
    assert res.std_error > 0.0

    # Reject reset and control-flow / classical ops in mitigate_pec
    executor = NoisyDensityExecutor(single_qubit_error=0.01, two_qubit_error=0.02, seed=5)
    c_reset = Circuit(1).h(0).reset(0)
    with pytest.raises(ValidationError, match="reset"):
        mitigate_pec(c_reset, obs, executor, model, num_samples=4, seed=5)

    c_ctrl = Circuit(1, num_clbits=1).h(0).classical_set(0, 1)
    with pytest.raises(ValidationError, match="control flow|classical"):
        mitigate_pec(c_ctrl, obs, executor, model, num_samples=4, seed=5)

    c_if = (
        Circuit(1, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .if_else(ClassicalCondition((0,), 1), Circuit(1).x(0))
    )
    with pytest.raises(ValidationError, match="control flow|classical"):
        mitigate_pec(c_if, obs, executor, model, num_samples=4, seed=5)

    # Direct noise injection and sparse Lindblad rates also reject control flow.
    with pytest.raises(ValidationError, match="control flow|classical"):
        executor._inject_noise(c_if)
    if_op = c_if.operations[-1]
    with pytest.raises(ValidationError, match="control flow|classical"):
        model.layer_rates(if_op)

    # 3Q gates receive noise on all 3 participating qubits in both executor and Lindblad model
    c_3q = Circuit(3).ccx(0, 1, 2)
    noisy_3q = executor._inject_noise(c_3q)
    depol_qubits = [op.qubits[0] for op in noisy_3q.operations if op.name == "depolarizing"]
    assert depol_qubits == [0, 1, 2]

    rates_3q = model.layer_rates(Operation("ccx", (0, 1, 2)))
    assert len(rates_3q) == 9  # 3 qubits * 3 Pauli axes
    assert {q for q, _, _ in rates_3q} == {0, 1, 2}


# ---------------------------------------------------------------------------
# 4. CDR output clamping to [-obs_bound, obs_bound] & unclamped_value diagnostic
# ---------------------------------------------------------------------------


def test_mitigate_cdr_clamps_to_observable_bound_and_records_unclamped_value() -> None:
    c = Circuit(2).ry(0.7, 0).cx(0, 1)
    obs = PauliString("ZZ", 1.0)

    class _OvershootExec:
        def run_expectation(self, circuits, observable, *, shots=None):
            # Training calls have len > 1, target call has len == 1
            if len(circuits) > 1:
                from openqml.sim.dense import expectation as exact_exp

                vals = np.array([0.8 * float(exact_exp(circ, observable)) for circ in circuits])
                return vals, np.zeros_like(vals)
            # Target noisy value that extrapolates above +1.0 (0.95 / 0.8 = 1.1875)
            return np.array([0.95]), np.array([0.0])

    res = mitigate_cdr(c, obs, _OvershootExec(), num_training_circuits=12, ridge_alpha=1e-6, seed=9)
    assert res.diagnostics["unclamped_value"] > 1.0
    assert res.value == pytest.approx(1.0)

    # Negative overshoot with scaled Hamiltonian (obs_bound = 0.7 + 0.3 = 1.0, or 2.5)
    ham = Hamiltonian((PauliString("ZZ", 1.5), PauliString("ZI", -1.0)))
    obs_bound = 2.5

    class _NegOvershootExec:
        def run_expectation(self, circuits, observable, *, shots=None):
            if len(circuits) > 1:
                from openqml.sim.dense import expectation as exact_exp

                vals = np.array([0.8 * float(exact_exp(circ, observable)) for circ in circuits])
                return vals, np.zeros_like(vals)
            return np.array([-2.4]), np.array([0.0])

    res_neg = mitigate_cdr(
        c, ham, _NegOvershootExec(), num_training_circuits=12, ridge_alpha=1e-6, seed=9
    )
    assert res_neg.diagnostics["unclamped_value"] < -obs_bound
    assert res_neg.value == pytest.approx(-obs_bound)


# ---------------------------------------------------------------------------
# 5. Reject bare str/bytes/bytearray/Mapping/Set observables in shadows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_obs",
    ["ZZ", b"ZZ", bytearray(b"ZZ"), {"ZZ": 1.0}, {"ZZ"}],
)
def test_shadows_reject_bare_string_bytes_mapping_or_set_observables(bad_obs) -> None:
    bases = np.full((4, 2), 2, dtype=np.int8)
    outcomes = np.zeros((4, 2), dtype=np.int8)

    with pytest.raises(ValidationError, match="observables"):
        shadow_pauli_expectation_fast(bases, outcomes, bad_obs)

    with pytest.raises(ValidationError, match="observables"):
        ShadowEstimatorPlan(bad_obs, n_measurements=10)


# ---------------------------------------------------------------------------
# 6. shadow_pauli_expectation_fast NumPy fallback stability for 324 <= w <= 646
# ---------------------------------------------------------------------------


def test_shadow_pauli_expectation_fast_numpy_fallback_high_weight_no_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if _cpu_kernels is not None:
        monkeypatch.setattr(_cpu_kernels, "shadow_pauli_expectation_batch", None)

    for w in (324, 400, 646):
        S = 8
        bases = np.full((S, w), 2, dtype=np.int8)  # all Z
        outcomes = np.zeros((S, w), dtype=np.int8)
        outcomes[1::2, 0] = 1  # alternating +1 / -1 parities
        obs = ["Z" * w]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            vals1, errs1 = shadow_pauli_expectation_fast(bases, outcomes, obs, num_groups=1)
            vals3, errs3 = shadow_pauli_expectation_fast(bases, outcomes, obs, num_groups=3)

        scale = 3.0**w
        raw = np.array([1.0, -1.0] * (S // 2), dtype=np.float64)
        expected_err = float(np.std(raw, ddof=1) / np.sqrt(S)) * scale

        assert np.all(np.isfinite(vals1)) and np.all(np.isfinite(errs1))
        assert np.all(np.isfinite(vals3)) and np.all(np.isfinite(errs3))
        assert vals1[0] == pytest.approx(0.0)
        assert errs1[0] == pytest.approx(expected_err, rel=1e-12)
        assert errs3[0] == pytest.approx(expected_err, rel=1e-12)

    # A matched, unscaled weight-647 term with all positive outcomes really overflows.
    b_over = np.full((2, 647), 2, dtype=np.int8)
    o_over = np.zeros((2, 647), dtype=np.int8)
    with pytest.raises(NumericalError, match="finite precision"):
        shadow_pauli_expectation_fast(b_over, o_over, ["Z" * 647])


# ---------------------------------------------------------------------------
# 7. ShadowEstimatorPlan(mode="randomized_mom") rejects hoeffding/empirical_bernstein
# ---------------------------------------------------------------------------


def test_randomized_mom_rejects_unsupported_bound_types() -> None:
    plan = ShadowEstimatorPlan(["ZZ", "XX"], n_measurements=20, mode="randomized_mom", seed=4)
    bits = np.zeros((20, 2), dtype=np.int8)

    with pytest.raises(ValidationError, match="randomized_mom"):
        plan.estimate_from_outcomes(bits, bound="hoeffding")
    with pytest.raises(ValidationError, match="randomized_mom"):
        plan.estimate_from_outcomes(bits, bound="empirical_bernstein")

    est_auto = plan.estimate_from_outcomes(bits, bound="auto")
    est_mom = plan.estimate_from_outcomes(bits, bound="mom")
    assert est_auto.bound_type == "mom"
    assert est_mom.bound_type == "mom"
    assert np.allclose(est_auto.values, est_mom.values)


# ---------------------------------------------------------------------------
# 8. ShotBackend.run & run_density capability checks for sampling-only backends
# ---------------------------------------------------------------------------


def test_shot_backend_run_and_run_density_reject_sampling_only_backends_cleanly() -> None:
    c = Circuit(2).h(0).cx(0, 1)
    opts = ExecutionOptions()

    class _SamplingOnlyBackend:
        name = "custom-sampler"
        capabilities = BackendCapabilities(native_sampling=True, density_matrix=False)

        def sample_batch(self, circuits, shots, *, options):
            return [{"0" * circ.num_qubits: shots} for circ in circuits]

    for wrapped in ("stabilizer", _SamplingOnlyBackend()):
        sb = ShotBackend(wrapped, shots=128, seed=13)
        with pytest.raises(ValidationError, match="sample\\(\\) and expectations\\(\\)"):
            sb.run(c, options=opts)
        with pytest.raises(ValidationError, match="sample\\(\\) and expectations\\(\\)"):
            sb.run_density(c, options=opts)
        with pytest.raises(ValidationError, match="sample\\(\\) and expectations\\(\\)"):
            statevector(c, backend=sb)
        with pytest.raises(ValidationError):
            density_matrix(c, backend=sb)

        # Sampling and expectations continue to work
        counts = sb.sample_batch([c], 32, options=opts)
        assert len(counts) == 1 and sum(counts[0].values()) == 32
        exps = sb.expectations_batch([c], [PauliString("ZZ")], options=opts)
        assert exps.shape == (1, 1) and math.isfinite(float(exps[0, 0]))

    # Statevector/density-capable wrapped backend ("numpy") still delegates cleanly
    sb_np = ShotBackend("numpy", shots=64, seed=13)
    sv = sb_np.run(c, options=opts)
    rho = sb_np.run_density(c, options=opts)
    assert sv.shape == (4,)
    assert rho.shape == (4, 4)


def test_mitigate_pec_max_overhead_bounds_gamma_squared() -> None:
    from openqml.errors import ResourceError

    c = Circuit(2).ry(0.7, 0).rx(0.4, 1).cx(0, 1).rz(0.5, 0).ry(-0.3, 1).cx(0, 1)
    model = SparsePauliLindbladModel(single_qubit_rates=(0.05, 0.05, 0.05), two_qubit_rate=0.05)
    executor = NoisyDensityExecutor(single_qubit_error=0.01, two_qubit_error=0.02)
    # gamma ~ 11.02, sampling_overhead = gamma^2 ~ 121.51
    with pytest.raises(ResourceError, match=r"gamma\^2"):
        mitigate_pec(
            c, PauliString("ZZ"), executor, model, num_samples=8, max_overhead=12.0, seed=0
        )
    res = mitigate_pec(
        c, PauliString("ZZ"), executor, model, num_samples=8, max_overhead=200.0, seed=0
    )
    assert res.sampling_overhead <= 200.0


@pytest.mark.parametrize("native", [False, True])
def test_shadow_wide_observable_scales_only_final_finite_statistic(monkeypatch, native):
    from decimal import Decimal

    if native and _cpu_kernels is None:
        pytest.skip("Native CPU extension unavailable.")
    if not native and _cpu_kernels is not None:
        monkeypatch.setattr(_cpu_kernels, "shadow_pauli_expectation_batch", None)

    # 3**647 is outside float64, but both actual statistics are 3**647 / 4.
    bases = np.full((4, 647), 2, dtype=np.int8)
    bases[1:, 0] = 0
    outcomes = np.zeros_like(bases)
    vals, errs = shadow_pauli_expectation_fast(bases, outcomes, ["Z" * 647])
    expected = float(Decimal(3) ** 647 / 4)
    np.testing.assert_allclose(vals, [expected], rtol=1e-12)
    np.testing.assert_allclose(errs, [expected], rtol=1e-12)

    # A positive-width observable with no matches or zero coefficient has
    # exactly zero statistics, regardless of the size of its unscaled factor.
    wide = np.full((4, 1600), 2, dtype=np.int8)
    zeros = np.zeros_like(wide)
    values, errors = shadow_pauli_expectation_fast(
        wide, zeros, ["X" * 1600, PauliString("Z" * 1600, 0.0)]
    )
    np.testing.assert_array_equal(values, [0.0, 0.0])
    np.testing.assert_array_equal(errors, [0.0, 0.0])
    # The coefficient must be included before deciding representability.
    b = np.full((4, 800), 2, dtype=np.int8)
    val, err = shadow_pauli_expectation_fast(
        b, np.zeros_like(b), [PauliString("Z" * 800, 1e-300)], num_groups=3
    )
    np.testing.assert_allclose(val, [float(Decimal(3) ** 800 * Decimal("1e-300"))], rtol=1e-12)
    np.testing.assert_array_equal(err, [0.0])
