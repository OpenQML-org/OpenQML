"""Round-4 regression tests for Unprobed Finance & Frontier QML fixes (v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.finance.copula import QuantumCopulaConfig, QuantumCopulaPlan
from openqml.finance.rough_vol_iqae import (
    IterativeQuantumAmplitudeEstimator,
    RoughBergomiQuantumPricer,
    black_scholes_implied_vol,
    black_scholes_price,
)
from openqml.ir.core import Circuit
from openqml.ir.observables import PauliString
from openqml.ir.parameters import Parameter
from openqml.qml.adapt import AdaptQNNBuilder, AdaptQNNConfig, OperatorPool, PoolOperator
from openqml.qml.ebm import PauliTerm, QuantumBoltzmannMachine
from openqml.qml.expressibility import (
    expressibility_kl,
    haar_fidelity_bin_probs,
    meyer_wallach_entanglement,
    meyer_wallach_entanglement_batch,
    quantum_effective_dimension,
)
from openqml.qml.fourier import (
    accessible_frequencies,
    build_reuploading_circuit,
    quantum_fourier_spectrum,
)
from openqml.qml.qco_solver import QuantumNeuralCOSolver, QUBOInstance, _approximation_ratio
from openqml.qml.qnas import QNASConfig, QuantumCircuitPruner, _wrapped_angle_distance
from openqml.qml.qtda_topology import QuantumHodgeLaplacian, SimplicialComplex
from openqml.qml.reservoir import QuantumReservoirComputer, ReservoirConfig
from openqml.sim.dense import statevector


# 1. qco_solver.py: non-inverted QUBO approximation ratio
class TestQCOSolverApproximationRatio:
    def test_negative_energies_monotone_in_unit_interval(self) -> None:
        assert math.isclose(_approximation_ratio(-10.0, -10.0, "qubo"), 1.0)
        assert math.isclose(_approximation_ratio(-5.0, -10.0, "qubo"), 0.5)
        assert math.isclose(_approximation_ratio(-0.01, -10.0, "qubo"), 0.001)
        # Slight numerical overshoot below exact_energy is clamped to 1.0
        assert math.isclose(_approximation_ratio(-10.0001, -10.0, "qubo"), 1.0)

    def test_solve_qubo_negative_energy_ar_le_one(self) -> None:
        qubo_neg = QUBOInstance(
            Q=np.array([[-5.0, 2.0, 2.0], [2.0, -5.0, 2.0], [2.0, 2.0, -5.0]]),
            linear=np.array([-1.0, -1.0, -1.0]),
        )
        solver = QuantumNeuralCOSolver(
            n_layers=1, seed=0, hidden_dim=32, cvar_alpha=0.25, lr=0.01, grad_clip=5.0
        )
        rep = solver.solve(qubo_neg, n_shots=32, seed=0)
        assert rep.approximation_ratio is not None
        assert 0.0 <= rep.approximation_ratio <= 1.0 + 1e-12
        assert rep.expected_approximation_ratio is not None
        assert 0.0 <= rep.expected_approximation_ratio <= 1.0 + 1e-12


# 2. qnas.py: 4*pi period for controlled Pauli rotations & np.integer in QNASConfig
class TestQNASFixes:
    @pytest.mark.parametrize("gate", ["crx", "cry", "crz"])
    def test_pruner_preserves_controlled_pauli_2pi(self, gate: str) -> None:
        circ = Circuit(2).h(0)
        circ = getattr(circ, gate)(2.0 * math.pi, 0, 1).h(0)
        rep = QuantumCircuitPruner(angle_threshold=1e-2, strategy="magnitude").prune(circ)
        assert rep.pruned_indices == ()
        assert rep.state_fidelity > 1.0 - 1e-10

    @pytest.mark.parametrize("gate", ["crx", "cry", "crz"])
    def test_pruner_prunes_controlled_pauli_4pi(self, gate: str) -> None:
        circ = Circuit(2).h(0)
        circ = getattr(circ, gate)(4.0 * math.pi, 0, 1).h(0)
        rep = QuantumCircuitPruner(angle_threshold=1e-2, strategy="magnitude").prune(circ)
        assert 1 in rep.pruned_indices
        assert rep.state_fidelity > 1.0 - 1e-10

    def test_wrapped_angle_distance_4pi_period(self) -> None:
        assert math.isclose(
            _wrapped_angle_distance(2.0 * math.pi, period=4.0 * math.pi), 2.0 * math.pi
        )
        assert math.isclose(
            _wrapped_angle_distance(4.0 * math.pi, period=4.0 * math.pi), 0.0, abs_tol=1e-12
        )

    def test_config_accepts_np_integer_rejects_bool(self) -> None:
        cfg = QNASConfig(
            n_qubits=np.int64(2),
            n_layers=np.int32(3),
            steps=np.int64(10),
            inner_steps=np.int16(2),
        )
        assert cfg.n_qubits == 2 and isinstance(cfg.n_qubits, int)
        assert cfg.n_layers == 3 and cfg.steps == 10 and cfg.inner_steps == 2

        with pytest.raises(ValidationError):
            QNASConfig(n_qubits=np.bool_(True))
        with pytest.raises(ValidationError):
            QNASConfig(steps=True)


# 3 & 4. rough_vol_iqae.py: negative objective_qubit, BS IV scaling, complex rejection
class TestRoughVolIQAEFixes:
    def test_apply_grover_matrix_free_negative_objective_qubit(self) -> None:
        a_true = 0.25
        circ = IterativeQuantumAmplitudeEstimator.build_amplitude_circuit(a_true)
        psi_a = np.asarray(statevector(circ, fusion=False), dtype=np.complex128)
        q_pos = IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(
            psi_a, psi_a, 1, 0, power=1
        )
        q_neg = IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(
            psi_a, psi_a, 1, -1, power=1
        )
        np.testing.assert_allclose(q_neg, q_pos, atol=1e-12)

    def test_apply_grover_matrix_free_out_of_bounds_objective_qubit(self) -> None:
        psi = np.array([1.0, 0.0], dtype=np.complex128)
        with pytest.raises(ValidationError):
            IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(psi, psi, 1, 1, power=1)
        with pytest.raises(ValidationError):
            IterativeQuantumAmplitudeEstimator.apply_grover_matrix_free(psi, psi, 1, -2, power=1)

    @pytest.mark.parametrize(
        "s,k,t,r,sig",
        [
            (1e-10, 1e-10, 1.0, 0.0, 0.2),
            (100.0, 160.0, 0.1, 0.0, 0.2),
            (100.0, 100.0, 1.0, 0.05, 0.35),
        ],
    )
    def test_black_scholes_implied_vol_relative_bounds_and_tol(
        self, s: float, k: float, t: float, r: float, sig: float
    ) -> None:
        price = black_scholes_price(s, k, t, r, sig, "european_call")
        iv = black_scholes_implied_vol(price, s, k, t, r, "european_call")
        assert abs(iv - sig) / sig < 1e-6

    def test_build_distribution_circuit_and_price_option_reject_complex(self) -> None:
        with pytest.raises(ValidationError):
            IterativeQuantumAmplitudeEstimator.build_distribution_circuit(
                np.array([0.5 + 1j, 0.5 - 1j]), np.array([0.2, 0.8])
            )
        with pytest.raises(ValidationError):
            IterativeQuantumAmplitudeEstimator.build_distribution_circuit(
                np.array([0.5, 0.5]), np.array([0.2 + 0.1j, 0.8])
            )
        pricer = RoughBergomiQuantumPricer(
            num_paths=8,
            num_steps=4,
            seed=0,
            spot=100.0,
            xi0=0.04,
            hurst=0.1,
            eta=1.9,
            rho=-0.7,
            rate=0.0,
            dividend_yield=0.0,
        )
        complex_paths = np.ones((8, 5), dtype=np.complex128) * (100.0 + 1j)
        with pytest.raises(ValidationError):
            pricer.price_option(100.0, 1.0, spot_paths=complex_paths)


# 5. fourier.py: effective frequency scale & accessible_frequencies tol validation
class TestFourierFixes:
    @pytest.mark.parametrize(
        "bad_tol", [0.0, -1e-6, float("nan"), float("inf"), True, False, "1e-6"]
    )
    def test_accessible_frequencies_rejects_invalid_tol(self, bad_tol) -> None:
        with pytest.raises(ValidationError):
            accessible_frequencies(2, tol=bad_tol)

    def test_quantum_fourier_spectrum_default_k_max_with_scaled_frequency(self) -> None:
        circ, inp_p, w_p, f_p = build_reuploading_circuit(1, 1, 1, trainable_frequencies=True)
        binds = {w_p[0]: 0.3, w_p[1]: 0.2, f_p[0]: 3.0}
        rep = quantum_fourier_spectrum(circ, inp_p[0], PauliString("Z"), binds, max_frequency=None)
        assert rep.reconstruction_error < 1e-10
        assert int(np.max(np.abs(rep.frequencies))) >= 3


# 6. ebm.py: PauliTerm.coeff validation, bool/complex rejection, large-n Gibbs sampling & NaN
# metrics
class TestEBMFixes:
    @pytest.mark.parametrize("bad_coeff", [float("nan"), float("inf"), -float("inf"), True, False])
    def test_pauliterm_rejects_invalid_coeff(self, bad_coeff) -> None:
        with pytest.raises(ValidationError):
            PauliTerm("ZZ", bad_coeff)
        with pytest.raises(ValidationError):
            QuantumBoltzmannMachine(
                2,
                observables=[("ZZ", bad_coeff)],
                seed=0,
                n_hidden=0,
                beta=1.0,
                transverse_field=0.5,
                qite_steps=20,
                qite_samples=64,
            )

    def test_fit_and_free_energy_reject_bool_and_complex(self) -> None:
        qbm = QuantumBoltzmannMachine(
            2, seed=0, n_hidden=0, beta=1.0, transverse_field=0.5, qite_steps=20, qite_samples=64
        )
        with pytest.raises(ValidationError):
            qbm.fit(np.array([[True, False], [False, True]]), epochs=1, lr=0.1, l2_reg=0.0001)
        with pytest.raises(ValidationError):
            qbm.fit(np.array([[1.0 + 0j, 0.0], [0.0, 1.0]]), epochs=1, lr=0.1, l2_reg=0.0001)
        with pytest.raises(ValidationError):
            qbm.free_energy(np.array([True, False]))
        with pytest.raises(ValidationError):
            qbm.free_energy(np.array([1.0 + 0j, 0.0]))

    def test_large_n_gibbs_sampling_and_nan_metrics(self) -> None:
        qbm = QuantumBoltzmannMachine(
            11, seed=0, qite_samples=32, transverse_field=0.1, n_hidden=0, beta=1.0, qite_steps=20
        )
        data = np.zeros((16, 11), dtype=int)
        res = qbm.fit(data, epochs=6, lr=0.2, l2_reg=0.0001)
        assert math.isnan(res.kl_divergence)
        assert math.isnan(res.free_energy)
        assert res.exact_gibbs_probs is None
        assert res.generated_samples.shape == (16, 11)
        # Conditioned on all-zero data, samples should be strongly biased toward 0 (well below 0.5)
        assert float(np.mean(res.generated_samples)) < 0.25

        # Direct sample() works for n > 10 and respects strong local bias b
        qbm.b[:] = 3.0
        qbm.J[:] = 0.0
        qbm.gamma[:] = 0.0
        samples = qbm.sample(64)
        assert samples.shape == (64, 11)
        assert float(np.mean(samples)) < 0.05


# 7. adapt.py: AdaptQNNConfig bools, pauli_local k-body + validation, export_circuit pow2 check
class TestAdaptFixes:
    def test_config_rejects_bool_fields(self) -> None:
        with pytest.raises(ValidationError):
            AdaptQNNConfig(grad_tol=True)
        with pytest.raises(ValidationError):
            AdaptQNNConfig(grad_norm_tol=False)
        with pytest.raises(ValidationError):
            AdaptQNNConfig(reopt_lr=True)
        with pytest.raises(ValidationError):
            AdaptQNNConfig(qng_damping=True)
        with pytest.raises(ValidationError):
            AdaptQNNConfig(max_depth=np.bool_(True))

    def test_pauli_local_k_body_and_validation(self) -> None:
        pool3 = OperatorPool.pauli_local(3, max_weight=3)
        weights = sorted({op.weight for op in pool3.operators})
        assert weights == [1, 2, 3]
        assert len(pool3) == 4**3 - 1

        with pytest.raises(ValidationError):
            OperatorPool.pauli_local(True, max_weight=1)
        with pytest.raises(ValidationError):
            OperatorPool.pauli_local(2, max_weight=True)
        with pytest.raises(ValidationError):
            OperatorPool.pauli_local(2, max_weight=3)
        with pytest.raises(ValidationError):
            OperatorPool.pauli_local(2, max_weight=0)

    def test_export_circuit_rejects_non_power_of_two(self) -> None:
        op3 = PoolOperator("H3", np.diag([1.0, 0.0, -1.0]), weight=1, pauli_string=None)
        builder = AdaptQNNBuilder(OperatorPool([op3]))
        with pytest.raises(ValidationError):
            builder.export_circuit()


# 8. copula.py: numpy array bandwidth_multipliers & [0, 1] validation in compute_tail_dependence
class TestCopulaFixes:
    def test_bandwidth_multipliers_accepts_numpy_array(self) -> None:
        cfg = QuantumCopulaConfig(
            n_assets=2,
            qubits_per_asset=2,
            bandwidth_multipliers=np.array([0.5, 1.0]),
            n_layers=2,
            tail_quantile=0.1,
            lr=0.15,
            max_iters=40,
        )
        plan = QuantumCopulaPlan(cfg)
        assert plan.n_qubits == 4

    def test_compute_tail_dependence_rejects_out_of_unit_interval(self) -> None:
        plan = QuantumCopulaPlan(
            QuantumCopulaConfig(
                n_assets=2,
                qubits_per_asset=2,
                n_layers=2,
                bandwidth_multipliers=(0.25, 0.5, 1.0, 2.0),
                tail_quantile=0.1,
                lr=0.15,
                max_iters=40,
            )
        )
        with pytest.raises(ValidationError):
            plan.compute_tail_dependence(np.array([[-0.1, 0.5], [0.2, 0.8]]), q=0.1)
        with pytest.raises(ValidationError):
            plan.compute_tail_dependence(np.array([[0.1, 1.2], [0.2, 0.8]]), q=0.1)


# 9. expressibility.py: strict scalar validation & large-n haar_fidelity_bin_probs
class TestExpressibilityFixes:
    @pytest.mark.parametrize("scale", [1e-310, 1e-200, 1.0, 1e120, 1e308])
    @pytest.mark.parametrize("use_native", [True, False])
    def test_meyer_wallach_scale_invariance(self, scale, use_native, monkeypatch):
        if not use_native:
            monkeypatch.setattr("openqml.qml.expressibility._get_c99_meyer_wallach", lambda: None)
        bell = np.array([scale, 0.0, 0.0, 1j * scale], dtype=np.complex128)
        product = np.array([scale, 0.0, 0.0, 0.0], dtype=np.complex128)
        assert math.isclose(meyer_wallach_entanglement(bell), 1.0, abs_tol=1e-12)
        np.testing.assert_allclose(
            meyer_wallach_entanglement_batch(np.stack((bell, product))), [1.0, 0.0], atol=1e-12
        )

    @pytest.mark.parametrize("n_qubits", [64, 512, 1024, 2048])
    def test_haar_fidelity_bin_probs_large_qubits_no_overflow(self, n_qubits: int) -> None:
        probs = haar_fidelity_bin_probs(n_qubits, num_bins=50)
        assert probs.shape == (50,)
        assert np.all(np.isfinite(probs))
        assert math.isclose(float(np.sum(probs)), 1.0, rel_tol=1e-12)
        assert math.isclose(float(probs[0]), 1.0, rel_tol=1e-12)

    def test_strict_parameter_validation(self) -> None:
        circ = Circuit(1).ry(Parameter("a"), 0)
        with pytest.raises(ValidationError):
            expressibility_kl(circ, num_pairs=4, seed=-1)
        with pytest.raises(ValidationError):
            expressibility_kl(circ, num_pairs=4, seed=True)
        with pytest.raises(ValidationError):
            quantum_effective_dimension(
                circ, fd_eps=0.0, num_samples=2, dataset_sizes=(100, 1000, 10000)
            )
        with pytest.raises(ValidationError):
            quantum_effective_dimension(
                circ, fd_eps=True, num_samples=2, dataset_sizes=(100, 1000, 10000)
            )
        with pytest.raises(ValidationError):
            quantum_effective_dimension(
                circ, rank_tol=-1e-8, num_samples=2, dataset_sizes=(100, 1000, 10000)
            )
        with pytest.raises(ValidationError):
            quantum_effective_dimension(
                circ, rank_tol=False, num_samples=2, dataset_sizes=(100, 1000, 10000)
            )
        with pytest.raises(ValidationError):
            quantum_effective_dimension(
                circ, max_bond_dimension=0, num_samples=2, dataset_sizes=(100, 1000, 10000)
            )
        with pytest.raises(ValidationError):
            quantum_effective_dimension(
                circ, seed=-1, num_samples=2, dataset_sizes=(100, 1000, 10000)
            )
        with pytest.raises(ValidationError):
            quantum_effective_dimension(
                circ, gamma=True, num_samples=2, dataset_sizes=(100, 1000, 10000)
            )


# 10. reservoir.py: non-numeric config fields, ground_truth finiteness, bool rejection
class TestReservoirFixes:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"leak_rate": "0.3"},
            {"ridge_alpha": "1e-3"},
            {"dt": "0.5"},
            {"coupling_strength": "1.0"},
            {"transverse_field": "0.5"},
        ],
    )
    def test_config_non_numeric_raises_validation_error(self, kwargs: dict) -> None:
        with pytest.raises(ValidationError):
            ReservoirConfig(**kwargs)

    def test_fit_and_predict_reject_bool_and_nonfinite_gt(self) -> None:
        qrc = QuantumReservoirComputer(
            n_qubits=2,
            seed=0,
            input_qubits=1,
            coupling_strength=1.0,
            transverse_field=0.8,
            dt=0.5,
            leak_rate=0.3,
            ridge_alpha=0.001,
            trotter_steps=4,
            max_bond_dimension=64,
        )
        with pytest.raises(ValidationError):
            qrc.fit(np.array([True, False, True, False, True, False]), washout=1)

        s = np.sin(np.linspace(0, 4, 30))
        with pytest.raises(ValidationError):
            qrc.fit(s, targets=np.array([True] * 30), washout=2)

        qrc.fit(s, washout=5)
        with pytest.raises(ValidationError):
            qrc.predict_autoregressive(np.array([True, False, True]), horizon=2)
        with pytest.raises(ValidationError):
            qrc.predict_autoregressive(
                s[-5:], horizon=3, ground_truth=np.array([1.0, float("nan"), 2.0])
            )
        with pytest.raises(ValidationError):
            qrc.predict_autoregressive(
                s[-5:], horizon=3, ground_truth=np.array([True, False, True])
            )


# 11. qtda_topology.py: bool array rejection in _prepare_initial_state
class TestQTDATopologyFixes:
    def test_prepare_initial_state_rejects_bool_array(self) -> None:
        sc = SimplicialComplex(4, edges=[(0, 1), (1, 2), (2, 3), (3, 0)])
        hodge = QuantumHodgeLaplacian(sc)
        with pytest.raises(ValidationError):
            hodge.simulate_quantum_evolution(
                0, 1.0, initial_state=np.array([True, False, False, False])
            )
