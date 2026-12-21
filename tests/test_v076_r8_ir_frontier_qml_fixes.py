"""Round-8 regression tests for IR (QSVT) & Frontier QML fixes (v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.core import Circuit
from openqml.ir.parameters import Parameter
from openqml.ir.qsvt import QSPPhaseFinder, _eval_qsp_poly
from openqml.qml.channels import QuantumChannelPlan
from openqml.qml.expressibility import quantum_effective_dimension
from openqml.qml.measurement import QuantumPOVMPlan
from openqml.qml.qco_solver import DifferentiableQUBOLayer, _approximation_ratio
from openqml.qml.reservoir import QuantumReservoirComputer


# 1. channels.py: apply(..., validate_state=False) exact linear superoperator evaluation
class TestQuantumChannelApplyUnvalidated:
    def test_matrix_units_and_choi_cptp_exact(self) -> None:
        from openqml.simulator import _evolve_unitary, _TensorOps

        plan = QuantumChannelPlan(memory_qubits=1, environment_qubits=1, depth=1)
        rng = np.random.default_rng(17)
        weights = rng.normal(size=len(plan.spec.weight_parameters))
        controls = rng.normal(size=(plan.environment_qubits,))

        # Compute reference Kraus operators
        n, d, e = 2, 2, 2
        bound = plan.spec.circuit.bind(plan._bindings(weights, controls))
        ops = tuple(op for op in bound.operations if op.name != "reset")
        unitary = _evolve_unitary(np.eye(1 << n, dtype=complex), ops, {}, n, _TensorOps(), None).T
        kraus = [unitary.reshape((d, e, d, e))[:, i, :, 0] for i in range(e)]

        choi = np.zeros((d * d, d * d), dtype=np.complex128)
        for i in range(d):
            for j in range(d):
                e_ij = np.zeros((d, d), dtype=np.complex128)
                e_ij[i, j] = 1.0
                actual = plan.apply(weights, controls, e_ij, validate_state=False)
                expected = sum(k @ e_ij @ k.conj().T for k in kraus)
                assert np.all(np.isfinite(actual))
                np.testing.assert_allclose(actual, expected, atol=1e-13)
                choi += np.kron(e_ij, actual)

        # Choi matrix of a CPTP map must be Hermitian PSD and partial-trace = I
        np.testing.assert_allclose(choi, choi.conj().T, atol=1e-13)
        assert float(np.min(np.linalg.eigvalsh(choi))) >= -1e-13
        pt = np.einsum("iaja->ij", choi.reshape(d, d, d, d))
        np.testing.assert_allclose(pt, np.eye(d), atol=1e-13)

    def test_validate_state_true_still_rejects_traceless_operator(self) -> None:
        plan = QuantumChannelPlan(memory_qubits=1, environment_qubits=1)
        weights = np.zeros(len(plan.spec.weight_parameters))
        controls = np.zeros((1,))
        e01 = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
        with pytest.raises(ValidationError):
            plan.apply(weights, controls, e01, validate_state=True)


# 2. channels.py: scan(..., depolarization=p) applies depolarization in Pauli, POVM, and visible
# modes
class TestQuantumChannelScanDepolarization:
    @pytest.mark.parametrize("method", ["sequential", "parallel"])
    def test_depolarization_attenuates_pauli_expectations(self, method: str) -> None:
        plan = QuantumChannelPlan(memory_qubits=1, environment_qubits=1, depth=1, num_outputs=3)
        rng = np.random.default_rng(42)
        weights = rng.normal(size=len(plan.spec.weight_parameters))
        controls = rng.normal(size=(2, 4, 1))
        p = 0.25

        y_clean, state_clean = plan.scan(weights, controls, depolarization=0.0, method=method)
        y_depol, state_depol = plan.scan(weights, controls, depolarization=p, method=method)

        assert np.max(np.abs(y_clean)) > 1e-3
        np.testing.assert_allclose(y_depol, (1.0 - p) * y_clean, atol=1e-12)
        # Carry state itself is unaffected by readout depolarization
        np.testing.assert_allclose(state_depol, state_clean, atol=1e-12)

    @pytest.mark.parametrize("method", ["sequential", "parallel"])
    def test_depolarization_mixes_povm_and_visible_readouts(self, method: str) -> None:
        plan = QuantumChannelPlan(memory_qubits=1, environment_qubits=1, depth=1)
        rng = np.random.default_rng(7)
        weights = rng.normal(size=len(plan.spec.weight_parameters))
        controls = rng.normal(size=(2, 3, 1))
        p = 0.3

        # Visible-qubit marginal mode
        vis_clean, _ = plan.scan(
            weights, controls, visible_qubits=1, depolarization=0.0, method=method
        )
        vis_depol, _ = plan.scan(
            weights, controls, visible_qubits=1, depolarization=p, method=method
        )
        np.testing.assert_allclose(vis_depol, (1.0 - p) * vis_clean + p / 2.0, atol=1e-12)

        # POVM mode
        povm_plan = QuantumPOVMPlan(memory_qubits=1, outcomes=3, depolarization=0.0)
        povm_params = rng.normal(size=povm_plan.parameter_shape)
        frame = povm_plan.prepare(povm_params)

        povm_clean, rho_final = plan.scan(
            weights, controls, povm=frame, depolarization=0.0, method=method
        )
        povm_depol, _ = plan.scan(weights, controls, povm=frame, depolarization=p, method=method)
        assert not np.allclose(povm_depol, povm_clean)
        rho_mixed = (1.0 - p) * rho_final + p * (np.eye(2, dtype=np.complex128) / 2.0)
        np.testing.assert_allclose(povm_depol[:, -1, :], frame.probabilities(rho_mixed), atol=1e-12)


# 3. qco_solver.py: DifferentiableQUBOLayer(method="perturbed") binary energy bound & non-negative
# regret
class TestDifferentiableQUBOPerturbed:
    def test_expected_energy_and_smooth_regret_nonnegative_on_convex_qubo(self) -> None:
        # Strongly convex Q where fractional x_bar = 0.5 has strictly lower continuous energy
        # than any binary vertex: E(x) = -2*sum(x) + 2*sum(x_i^2) + 2*sum_{i<j} x_i x_j
        Q = np.array(
            [
                [2.0, 1.0, 1.0],
                [1.0, 2.0, 1.0],
                [1.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        )
        c_true = np.array([-2.5, -2.5, -2.5], dtype=np.float64)
        layer = DifferentiableQUBOLayer(
            Q=Q, temperature=1.0, method="perturbed", n_samples=512, seed=42
        )

        rep = layer.forward(c_true)
        assert rep.expected_energy is not None
        assert rep.expected_energy >= rep.best_energy - 1e-12

        disc_reg, smooth_reg, grad = layer.regret(c_true, c_true)
        assert math.isclose(disc_reg, 0.0, abs_tol=1e-12)
        assert smooth_reg >= -1e-12
        assert np.all(np.isfinite(grad))
        assert grad.shape == c_true.shape

        c_pred = np.array([1.0, -3.0, 0.5], dtype=np.float64)
        disc_reg2, smooth_reg2, grad2 = layer.regret(c_pred, c_true)
        assert disc_reg2 >= -1e-12
        assert smooth_reg2 >= -1e-12
        assert np.all(np.isfinite(grad2))

    def test_perturbed_regret_grad_matches_linear_vjp_direction(self) -> None:
        c_true = np.array([-1.0, 1.5, -0.5], dtype=np.float64)
        c_pred = np.array([0.2, -0.3, 0.4], dtype=np.float64)
        layer = DifferentiableQUBOLayer(
            temperature=0.8, method="perturbed", n_samples=2000, seed=123
        )
        _, smooth_reg, grad = layer.regret(c_pred, c_true)
        assert smooth_reg >= 0.0
        # Taking a small step along -grad should not increase smooth regret
        _, smooth_reg_step, _ = layer.regret(c_pred - 0.1 * grad, c_true)
        assert smooth_reg_step < smooth_reg


# 4. qco_solver.py: _approximation_ratio continuity & monotonicity across zero
class TestQUBOApproximationRatioMonotonicity:
    def test_negative_exact_energy_continuous_and_monotone_across_zero(self) -> None:
        exact = -10.0
        energies = [-10.5, -10.0, -7.5, -5.0, -1.0, -0.01, -1e-6, 0.0, 1e-6, 0.01, 1.0, 10.0]
        ratios = [_approximation_ratio(e, exact, "qubo") for e in energies]
        assert all(0.0 <= r <= 1.0 for r in ratios)
        for a, b in zip(ratios, ratios[1:], strict=False):
            assert b <= a + 1e-12
        # No upward jump across zero
        assert _approximation_ratio(0.01, exact, "qubo") <= _approximation_ratio(
            -0.01, exact, "qubo"
        )
        assert math.isclose(_approximation_ratio(0.0, exact, "qubo"), 0.0, abs_tol=1e-12)

    @pytest.mark.parametrize("exact", [0.0, 5.0])
    def test_nonnegative_exact_energy_continuous_and_monotone(self, exact: float) -> None:
        energies = [exact - 1.0, exact, exact + 0.1, exact + 1.0, exact + 10.0, exact + 100.0]
        ratios = [_approximation_ratio(e, exact, "qubo") for e in energies]
        assert math.isclose(ratios[0], 1.0)
        assert math.isclose(ratios[1], 1.0)
        assert all(0.0 <= r <= 1.0 for r in ratios)
        for a, b in zip(ratios, ratios[1:], strict=False):
            assert b <= a + 1e-12


# 5 & 6. reservoir.py: constant-input memory capacity & strict input dimension validation
class TestQuantumReservoirFixes:
    def test_memory_capacity_zero_on_constant_input(self) -> None:
        qrc = QuantumReservoirComputer(
            n_qubits=3,
            input_qubits=1,
            seed=0,
            coupling_strength=1.0,
            transverse_field=0.8,
            dt=0.5,
            leak_rate=0.3,
            ridge_alpha=0.001,
            trotter_steps=4,
            max_bond_dimension=64,
        )
        const_series = np.full(80, 0.75, dtype=np.float64)
        qrc.fit(const_series, washout=10)
        res = qrc.predict_autoregressive(const_series[-10:], horizon=5)
        assert res.effective_memory_capacity == 0.0

    def test_mismatched_input_dimensions_raise_validation_error(self) -> None:
        qrc1 = QuantumReservoirComputer(
            n_qubits=3,
            input_qubits=1,
            seed=0,
            coupling_strength=1.0,
            transverse_field=0.8,
            dt=0.5,
            leak_rate=0.3,
            ridge_alpha=0.001,
            trotter_steps=4,
            max_bond_dimension=64,
        )
        with pytest.raises(ValidationError):
            qrc1.fit(np.ones((30, 3), dtype=np.float64), washout=5)
        with pytest.raises(ValidationError):
            qrc1._encode_angles(np.array([0.1, 0.2]))

        qrc2 = QuantumReservoirComputer(
            n_qubits=3,
            input_qubits=2,
            seed=0,
            coupling_strength=1.0,
            transverse_field=0.8,
            dt=0.5,
            leak_rate=0.3,
            ridge_alpha=0.001,
            trotter_steps=4,
            max_bond_dimension=64,
        )
        with pytest.raises(ValidationError):
            qrc2.fit(np.linspace(0.0, 1.0, 30), washout=5)
        with pytest.raises(ValidationError):
            qrc2.fit(np.ones((30, 3), dtype=np.float64), washout=5)

        # Valid 2D input with input_qubits=2 fits cleanly
        rng = np.random.default_rng(1)
        X = rng.normal(size=(40, 2))
        y_scalar = rng.normal(size=(40,))
        qrc2.fit(X, targets=y_scalar, washout=5)
        # Mismatched seed dimension raises
        with pytest.raises(ValidationError):
            qrc2.predict_autoregressive(np.ones((5, 1), dtype=np.float64), horizon=1)
        # Multi-step closed-loop rollout with target_dim (1) != input_qubits (2) raises
        with pytest.raises(ValidationError):
            qrc2.predict_autoregressive(X[-5:], horizon=3)
        # 1-step ahead prediction with matching seed_series succeeds
        res1 = qrc2.predict_autoregressive(X[-5:], horizon=1)
        assert res1.predictions.shape == (1,)


# 7. qsvt.py: QSPPhaseResult.evaluate domain validation on [-1, 1]
class TestQSPEvaluateDomainValidation:
    def test_evaluate_rejects_out_of_domain_and_nonfinite(self) -> None:
        finder = QSPPhaseFinder(tol=1e-8, max_iter=100)
        res = finder.find_phases([0.0, 0.5, 0.0, 0.2])

        for bad in (2.0, -1.5, 1.001, -1.001, np.array([0.0, 1.5]), float("nan"), float("inf")):
            with pytest.raises(ValidationError):
                res.evaluate(bad)
            with pytest.raises(ValidationError):
                res.evaluate_real(bad)

        with pytest.raises(ValidationError):
            _eval_qsp_poly(res.phases, np.array([0.5, 2.0]))
        with pytest.raises(ValidationError):
            _eval_qsp_poly(res.phases, np.array([np.nan]))

        # Valid domain including endpoints and tiny roundoff around +-1
        pts = np.array([-1.0 - 1e-15, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0 + 1e-15])
        vals = res.evaluate(pts)
        assert np.all(np.isfinite(vals))
        assert np.all(np.abs(vals) <= 1.0 + 1e-12)


# 8. expressibility.py: smooth quantum_effective_dimension across kappa <= 1
class TestQuantumEffectiveDimensionContinuity:
    def test_no_discontinuity_across_small_dataset_sizes(self) -> None:
        circ = Circuit(2).ry(Parameter("a"), 0).ry(Parameter("b"), 1).cx(0, 1).rz(Parameter("c"), 1)
        sizes = (10, 15, 18, 19, 20, 50, 100, 1000)
        rep = quantum_effective_dimension(
            circ, dataset_sizes=sizes, num_samples=8, seed=7, backend="dense"
        )
        eff = rep.effective_dimensions
        assert all(math.isfinite(v) and 0.0 < v <= float(rep.num_params) for v in eff)
        # Smooth transition between n=18 (kappa < 1) and n=19 (kappa > 1)
        idx_18 = sizes.index(18)
        idx_19 = sizes.index(19)
        assert abs(eff[idx_19] - eff[idx_18]) < 0.2 * float(rep.num_params)

        # MPS parity also holds for small dataset sizes
        rep_mps = quantum_effective_dimension(
            circ, dataset_sizes=(10, 18, 19, 100), num_samples=8, seed=7, backend="mps"
        )
        rep_dense_sub = quantum_effective_dimension(
            circ, dataset_sizes=(10, 18, 19, 100), num_samples=8, seed=7, backend="dense"
        )
        np.testing.assert_allclose(
            rep_dense_sub.effective_dimensions, rep_mps.effective_dimensions, atol=1e-6
        )
