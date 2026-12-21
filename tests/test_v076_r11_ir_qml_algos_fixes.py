"""Round-11 Track 5 regression tests for IR & QML Algorithms fixes (OpenQML v0.76.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.ir.core import Circuit
from openqml.ir.observables import PauliString
from openqml.ir.parameters import Parameter
from openqml.qml.effective_dimension import born_fisher_matrix
from openqml.qml.expressibility import (
    _evolve_mps_canonical,
    expressibility_kl,
    quantum_effective_dimension,
)
from openqml.qml.fourier import (
    DataReuploadingLayer,
    build_reuploading_circuit,
    quantum_fourier_spectrum,
)
from openqml.qml.init_strategies import (
    _compute_identity_pairing_ratio,
    _extract_exact_mirror_pairs,
    diagnose_barren_plateau,
    identity_block_init,
)
from openqml.qml.qco_solver import QuantumNeuralCOSolver, QUBOInstance, _approximation_ratio
from openqml.qml.reservoir import QuantumReservoirComputer
from openqml.sim.dense import statevector


def _contract_mps(sites: list[np.ndarray]) -> np.ndarray:
    """Contract MPS site tensors (chi_l, 2, chi_r) into a dense 2^n statevector."""
    acc = sites[0]  # (1, 2, chi)
    for site in sites[1:]:
        acc = np.tensordot(acc, site, axes=([-1], [0]))
    return acc.reshape(-1)


def _zero_state_fidelity(circuit: Circuit, theta: np.ndarray) -> float:
    bindings = {name: float(val) for name, val in zip(circuit.parameters, theta, strict=True)}
    sv = np.asarray(statevector(circuit.bind(bindings)), dtype=np.complex128).reshape(-1)
    return float(abs(sv[0]) ** 2)


# ---------------------------------------------------------------------------
# Defect 1: born_fisher_matrix boundary regularity at theta = 0, pi, 1e-7
# ---------------------------------------------------------------------------
class TestBornFisherMatrixBoundaryRegular:
    @pytest.mark.parametrize(
        "weights",
        [
            (0.0, 0.0),
            (math.pi, math.pi),
            (0.0, math.pi),
            (1e-7, 1e-7),
            (1e-7, math.pi - 1e-7),
            (0.7, 1.3),
        ],
    )
    def test_two_qubit_ry_matches_identity_everywhere(self, weights: tuple[float, float]) -> None:
        c = Circuit(2).ry(Parameter("p0"), 0).ry(Parameter("p1"), 1)
        fim = born_fisher_matrix(
            c,
            inputs=np.zeros((1, 0), dtype=np.float64),
            weights=weights,
            input_parameters=(),
            weight_parameters=("p0", "p1"),
        )
        np.testing.assert_allclose(fim, np.eye(2), atol=1e-7)

    def test_entangled_circuit_boundary_psd_and_nonzero(self) -> None:
        c = Circuit(2).ry(Parameter("x0"), 0).ry(Parameter("w0"), 0).cx(0, 1).ry(Parameter("w1"), 1)
        fim = born_fisher_matrix(
            c,
            inputs=np.array([[0.0], [0.5]], dtype=np.float64),
            weights=(0.0, 0.0),
            input_parameters=("x0",),
            weight_parameters=("w0", "w1"),
        )
        np.testing.assert_allclose(fim, fim.T, atol=1e-12)
        eigs = np.linalg.eigvalsh(fim)
        assert np.all(eigs >= -1e-12)
        assert float(np.trace(fim)) > 1.5


# ---------------------------------------------------------------------------
# Defect 2: QuantumReservoirComputer._compute_memory_capacity out-of-sample split
# ---------------------------------------------------------------------------
class TestReservoirMemoryCapacityOutOfSample:
    def test_memoryless_reservoir_has_near_zero_memory_capacity(self) -> None:
        rng = np.random.default_rng(42)
        u = rng.uniform(-1.0, 1.0, size=(250, 2))
        # n_qubits == input_qubits and leak_rate == 1.0 -> strictly memoryless
        qrc = QuantumReservoirComputer(
            n_qubits=2,
            input_qubits=2,
            leak_rate=1.0,
            seed=0,
            coupling_strength=1.0,
            transverse_field=0.8,
            dt=0.5,
            ridge_alpha=0.001,
            trotter_steps=4,
            max_bond_dimension=64,
        )
        qrc.fit(u, washout=20)
        res = qrc.predict_autoregressive(u[-10:], horizon=5)
        assert 0.0 <= res.effective_memory_capacity < 0.35

    def test_stateful_reservoir_retains_positive_memory_capacity(self) -> None:
        rng = np.random.default_rng(7)
        u = rng.uniform(-1.0, 1.0, size=250)
        qrc_mem = QuantumReservoirComputer(
            n_qubits=4,
            input_qubits=1,
            leak_rate=0.35,
            ridge_alpha=1e-3,
            seed=0,
            coupling_strength=1.0,
            transverse_field=0.8,
            dt=0.5,
            trotter_steps=4,
            max_bond_dimension=64,
        )
        qrc_mem.fit(u, washout=20)
        res_mem = qrc_mem.predict_autoregressive(u[-10:], horizon=5)
        assert res_mem.effective_memory_capacity > 0.5

    def test_short_series_guard_returns_finite_nonnegative(self) -> None:
        u = np.linspace(0.0, 1.0, 12)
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
        qrc.fit(u, washout=2)
        res = qrc.predict_autoregressive(u[-4:], horizon=2)
        assert math.isfinite(res.effective_memory_capacity)
        assert res.effective_memory_capacity >= 0.0


# ---------------------------------------------------------------------------
# Defect 3: Non-integer trainable frequencies in quantum_fourier_spectrum
# ---------------------------------------------------------------------------
class TestFourierNonIntegerFrequencies:
    def test_non_integer_trainable_frequencies_exact_reconstruction(self) -> None:
        circ, inp_p, w_p, f_p = build_reuploading_circuit(
            num_qubits=2, num_layers=2, input_dim=1, trainable_frequencies=True
        )
        rng = np.random.default_rng(11)
        binds = {name: float(rng.uniform(-1.0, 1.0)) for name in w_p}
        non_int_freqs = [1.37, 0.63, 2.15, 0.85]
        for fname, fval in zip(f_p, non_int_freqs, strict=True):
            binds[fname] = fval

        rep = quantum_fourier_spectrum(circ, inp_p[0], PauliString("ZI"), binds)
        assert rep.reconstruction_error < 1e-10
        assert rep.frequencies.dtype == np.float64
        assert any(abs(f - round(f)) > 1e-3 for f in rep.frequencies)
        d = rep.to_dict()
        assert any(isinstance(f, float) and abs(f - round(f)) > 1e-3 for f in d["frequencies"])

    def test_data_reuploading_layer_analyze_spectrum_non_integer(self) -> None:
        torch = pytest.importorskip("torch")
        torch.manual_seed(0)
        layer = DataReuploadingLayer(
            num_qubits=2, input_dim=1, num_layers=2, trainable_frequencies=True, seed=0
        )
        with torch.no_grad():
            n_w = len(layer.weight_params)
            layer.quantum.weights[n_w:] = torch.tensor(
                [1.35, 0.72, 1.81, 0.45], dtype=layer.quantum.weights.dtype
            )
        spec = layer.analyze_spectrum(input_index=0, observable_index=0)
        assert spec.reconstruction_error < 1e-10
        assert spec.parseval_energy > 0.0

    def test_integer_frequencies_preserve_int64_types(self) -> None:
        circ, inp_p, w_p, f_p = build_reuploading_circuit(
            num_qubits=1, num_layers=2, input_dim=1, trainable_frequencies=True
        )
        binds = {name: 0.4 for name in w_p}
        binds[f_p[0]] = 1.0
        binds[f_p[1]] = 2.0
        rep = quantum_fourier_spectrum(circ, inp_p[0], PauliString("Z"), binds)
        assert rep.reconstruction_error < 1e-12
        assert np.issubdtype(rep.frequencies.dtype, np.integer)
        assert all(isinstance(f, int) for f in rep.dominant_frequencies)
        assert all(isinstance(f, int) for f in rep.to_dict()["frequencies"])


# ---------------------------------------------------------------------------
# Defect 4: quantum_effective_dimension uses math.log(kappa) for kappa > 1
# ---------------------------------------------------------------------------
class TestQuantumEffectiveDimensionFormula:
    def test_matches_exact_abbas_log_kappa_formula_for_kappa_gt_1(self) -> None:
        # Rank-1 circuit with 2 redundant parameters: RY(a, 0) RY(b, 0)
        # Exact QFI has eigenvalues [0, 2] after normalization (mean_trace=2, d=2),
        # so d_eff(n) = log(1 + 2 * kappa) / log(kappa) (not / log1p(kappa)).
        c = Circuit(1).ry(Parameter("a"), 0).ry(Parameter("b"), 0)
        sizes = (100, 1000, 10000)
        rep = quantum_effective_dimension(c, dataset_sizes=sizes, num_samples=6, seed=0)
        for n_val, d_eff in zip(sizes, rep.effective_dimensions, strict=True):
            kappa = float(n_val) / (2.0 * math.pi * math.log(float(n_val)))
            expected = min(2.0, math.log1p(2.0 * kappa) / math.log(kappa))
            assert math.isclose(d_eff, expected, rel_tol=1e-5, abs_tol=1e-5)

    def test_no_17_percent_underestimation_at_n100(self) -> None:
        # 2-param rank-1 circuit at n=100: kappa ~ 3.456
        # log(1+2*k)/log(k) ~ 1.668 vs log(1+2*k)/log1p(k) ~ 1.384 (~17% lower)
        c = Circuit(1).ry(Parameter("a"), 0).ry(Parameter("b"), 0)
        rep = quantum_effective_dimension(c, dataset_sizes=(100,), num_samples=4, seed=1)
        assert rep.effective_dimensions[0] > 1.60


# ---------------------------------------------------------------------------
# Defect 5: init_strategies mirror pairing, symmetric 2Q gates, block_depth
# ---------------------------------------------------------------------------
class TestInitStrategiesFixes:
    def test_non_mirrored_hea_reports_zero_exact_identity_pairing_ratio(self) -> None:
        c_hea = Circuit(3)
        for layer in range(2):
            for q in range(3):
                c_hea = c_hea.ry(Parameter(f"ry_{layer}_{q}"), q)
                c_hea = c_hea.rz(Parameter(f"rz_{layer}_{q}"), q)
            c_hea = c_hea.cx(0, 1).cx(1, 2)

        assert _compute_identity_pairing_ratio(c_hea) == pytest.approx(0.0)
        diag = diagnose_barren_plateau(
            c_hea,
            PauliString("ZII"),
            n_samples=4,
            init_strategy="identity_block",
            seed=0,
        )
        assert diag.exact_identity_pairing_ratio == pytest.approx(0.0)

    def test_symmetric_2q_gates_match_with_swapped_qubits(self) -> None:
        # Fixed symmetric 2Q gates: cz(0,1) vs cz(1,0) and swap(0,1) vs swap(1,0)
        c_cz = Circuit(2).ry(Parameter("a"), 0).cz(0, 1).cz(1, 0).ry(Parameter("b"), 0)
        assert _compute_identity_pairing_ratio(c_cz) == pytest.approx(1.0)
        theta_cz = identity_block_init(c_cz, noise_std=0.0, seed=5)
        assert abs(theta_cz[0]) > 1e-3
        assert theta_cz[0] == pytest.approx(-theta_cz[1], abs=1e-14)
        assert _zero_state_fidelity(c_cz, theta_cz) == pytest.approx(1.0, abs=1e-12)

        # Parameterized symmetric 2Q gates: rxx, ryy, rzz, cp with swapped qubits
        for gate_name in ("rxx", "ryy", "rzz", "cp"):
            c = Circuit(2)
            c = getattr(c, gate_name)(Parameter("p0"), 0, 1)
            c = getattr(c, gate_name)(Parameter("p1"), 1, 0)
            pairs = _extract_exact_mirror_pairs(c, tuple(c.parameters))
            assert pairs == [(0, 1)], f"Failed for symmetric gate {gate_name}"
            theta = identity_block_init(c, noise_std=0.0, seed=3)
            assert theta[0] == pytest.approx(-theta[1], abs=1e-14)
            assert _zero_state_fidelity(c, theta) == pytest.approx(1.0, abs=1e-12)

        # Asymmetric 2Q gate cx(0, 1) vs cx(1, 0) must NOT match
        c_cx_asym = Circuit(2).ry(Parameter("a"), 0).cx(0, 1).cx(1, 0).ry(Parameter("b"), 0)
        assert _extract_exact_mirror_pairs(c_cx_asym, tuple(c_cx_asym.parameters)) is None
        assert _compute_identity_pairing_ratio(c_cx_asym) == pytest.approx(0.0)

    def test_identity_block_init_honors_block_depth(self) -> None:
        # 4 consecutive RY gates on qubit 0:
        # block_depth=1 chunks into (p0, p1) and (p2, p3);
        # block_depth=2 forms single mirror block (p0, p3) and (p1, p2).
        c4 = (
            Circuit(1)
            .ry(Parameter("p0"), 0)
            .ry(Parameter("p1"), 0)
            .ry(Parameter("p2"), 0)
            .ry(Parameter("p3"), 0)
        )
        th_d1 = identity_block_init(c4, block_depth=1, noise_std=0.0, seed=11)
        th_d2 = identity_block_init(c4, block_depth=2, noise_std=0.0, seed=11)
        assert th_d1[0] == pytest.approx(-th_d1[1], abs=1e-14)
        assert th_d1[2] == pytest.approx(-th_d1[3], abs=1e-14)
        assert th_d2[0] == pytest.approx(-th_d2[3], abs=1e-14)
        assert th_d2[1] == pytest.approx(-th_d2[2], abs=1e-14)
        assert not np.allclose(th_d1, th_d2)
        assert _zero_state_fidelity(c4, th_d1) == pytest.approx(1.0, abs=1e-12)
        assert _zero_state_fidelity(c4, th_d2) == pytest.approx(1.0, abs=1e-12)

        # Single irreducible mirror block of half-depth 3:
        # block_depth=1 falls back to zero; block_depth=3 activates random mirror pairs.
        c_deep = (
            Circuit(2)
            .ry(Parameter("a"), 0)
            .rz(Parameter("b"), 0)
            .cx(0, 1)
            .cx(0, 1)
            .rz(Parameter("c"), 0)
            .ry(Parameter("d"), 0)
        )
        th_small = identity_block_init(c_deep, block_depth=1, noise_std=0.0, seed=9)
        th_full = identity_block_init(c_deep, block_depth=3, noise_std=0.0, seed=9)
        assert np.allclose(th_small, 0.0, atol=1e-15)
        assert abs(th_full[0]) > 1e-3
        assert th_full[0] == pytest.approx(-th_full[3], abs=1e-14)
        assert th_full[1] == pytest.approx(-th_full[2], abs=1e-14)
        assert _zero_state_fidelity(c_deep, th_full) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Defect 6: _evolve_mps_canonical un-permutes wires back to canonical 0..n-1
# ---------------------------------------------------------------------------
class TestEvolveMPSCanonicalWireOrder:
    def test_non_nearest_neighbor_gates_match_dense_statevector(self) -> None:
        c = (
            Circuit(4)
            .ry(0.7, 0)
            .rx(1.1, 1)
            .ry(-0.4, 2)
            .rz(0.5, 3)
            .cx(0, 2)
            .rzz(0.9, 0, 3)
            .cx(3, 1)
            .ry(0.3, 2)
        )
        sv_dense = np.asarray(statevector(c), dtype=np.complex128).reshape(-1)
        sites = _evolve_mps_canonical(c, max_bond_dimension=16)
        sv_mps = _contract_mps(sites)
        np.testing.assert_allclose(sv_mps, sv_dense, atol=1e-12)

    def test_expressibility_kl_mps_matches_dense_with_long_range_gates(self) -> None:
        c = (
            Circuit(4)
            .ry(Parameter("a"), 0)
            .ry(Parameter("b"), 1)
            .ry(Parameter("c"), 2)
            .ry(Parameter("d"), 3)
            .cx(0, 2)
            .cx(1, 3)
            .cx(3, 0)
            .rz(Parameter("e"), 0)
            .rz(Parameter("f"), 2)
        )
        rep_d = expressibility_kl(c, num_pairs=12, num_bins=15, seed=3, backend="dense")
        rep_m = expressibility_kl(
            c, num_pairs=12, num_bins=15, seed=3, backend="mps", max_bond_dimension=16
        )
        assert abs(rep_d.kl_divergence - rep_m.kl_divergence) < 1e-12
        assert abs(rep_d.mean_meyer_wallach - rep_m.mean_meyer_wallach) < 1e-12
        assert abs(rep_d.frame_potential - rep_m.frame_potential) < 1e-12


# ---------------------------------------------------------------------------
# Defect 7: _approximation_ratio clamped to [0, 1] for mixed/negative MaxCut
# ---------------------------------------------------------------------------
class TestQCOSolverMaxCutApproximationRatio:
    def test_mixed_and_negative_weight_maxcut_clamped_to_unit_interval(self) -> None:
        # Mixed-weight MaxCut where exact_energy = -3.0, bad cut has energy = +17.0
        # Previously returned (-17.0) / 3.0 = -5.6667
        r_bad = _approximation_ratio(17.0, -3.0, "maxcut")
        assert 0.0 <= r_bad <= 1.0
        assert math.isclose(r_bad, 0.0, abs_tol=1e-12)

        # Standard positive-weight MaxCut values preserved
        assert math.isclose(_approximation_ratio(-3.0, -4.0, "maxcut"), 0.75)
        assert math.isclose(_approximation_ratio(-4.0, -4.0, "maxcut"), 1.0)
        assert math.isclose(_approximation_ratio(-4.0001, -4.0, "maxcut"), 1.0)

        # All-negative-weight MaxCut (exact_energy = 0.0)
        assert math.isclose(_approximation_ratio(0.0, 0.0, "maxcut"), 1.0)
        assert math.isclose(_approximation_ratio(5.0, 0.0, "maxcut"), 0.0)

        # Positive exact_energy edge case
        r_pos = _approximation_ratio(5.0, 2.0, "maxcut")
        assert 0.0 <= r_pos <= 1.0

    def test_solver_end_to_end_mixed_weight_maxcut_ratio_in_unit_interval(self) -> None:
        # Mixed-weight 3-node graph: one +1 edge, two -5 edges
        adj = np.array(
            [
                [0.0, 1.0, -5.0],
                [1.0, 0.0, -5.0],
                [-5.0, -5.0, 0.0],
            ],
            dtype=np.float64,
        )
        inst = QUBOInstance.from_maxcut(adj)
        solver = QuantumNeuralCOSolver(
            n_layers=1, seed=0, hidden_dim=32, cvar_alpha=0.25, lr=0.01, grad_clip=5.0
        )
        rep = solver.solve(inst, n_shots=32, seed=0)
        assert rep.approximation_ratio is not None
        assert 0.0 <= rep.approximation_ratio <= 1.0
        assert rep.expected_approximation_ratio is not None
        assert 0.0 <= rep.expected_approximation_ratio <= 1.0


def test_reservoir_solve_ridge_zero_alpha_rank_deficient_bounded():
    from openqml.qml.reservoir import _solve_ridge

    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 1))
    X = np.hstack([x, x + 1e-14 * rng.normal(size=(30, 1))])
    Y = 2.0 * x + 0.05 * rng.normal(size=(30, 1))
    W, _, _ = _solve_ridge(X, Y, alpha=0.0)
    assert float(np.linalg.norm(W)) < 10.0


def test_qhd_preserves_pauli_string_observable_coefficients():
    from openqml.ir.observables import Hamiltonian, PauliString
    from openqml.ir.qinverse_design import QuantumHamiltonianDiscovery

    true_h = Hamiltonian((PauliString("X", 0.7), PauliString("Z", -0.4)))
    scaled_obs = (PauliString("X", 2.5), PauliString("Y", -1.5), PauliString("Z", 0.5))
    qhd = QuantumHamiltonianDiscovery(
        num_qubits=1, candidate_basis=("X", "Y", "Z"), observables=scaled_obs
    )
    states = qhd.default_probe_states(num_qubits=1)
    times = np.linspace(0.0, 0.4, 9)
    trajs = qhd.simulate_blackbox_trajectories(true_h, states, times)
    # Also verify exact agreement with equivalent Hermitian matrix observables
    unit_obs = ("X", "Y", "Z")
    d_scaled = qhd.build_design_matrix(states, observables=scaled_obs)
    d_unit = qhd.build_design_matrix(states, observables=unit_obs)
    scales = np.tile(np.array([2.5, -1.5, 0.5]), len(states))[:, None]
    assert np.allclose(d_scaled, d_unit * scales, atol=1e-12)

    res = qhd.discover_from_trajectories(trajs, times, observables=scaled_obs, l1_lambda=0.0)
    assert abs(res.coefficients.get("X", 0.0) - 0.7) < 1e-2
    assert abs(res.coefficients.get("Z", 0.0) - (-0.4)) < 1e-2
    assert abs(res.coefficients.get("Y", 0.0)) < 1e-2
