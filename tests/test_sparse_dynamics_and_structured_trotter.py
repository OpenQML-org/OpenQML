"""Compare sparse dynamics and structured compiler paths with exact references."""

import math

import numpy as np
import pytest

import openqml as oq
from openqml.ir.qinverse_design import InverseCircuitDesigner
from openqml.quantumai import FloquetDTCConfig, FloquetTimeCrystalMemory, floquet_modes
from openqml.quantumai.domain_transfer import bures_wasserstein_sq
from openqml.sim import PauliLindbladPlan, PauliZSamplingPlan, select_bitstring_subspace


def test_bitstring_solver_preserves_wide_complex_matrix_elements():
    width = 70
    xxyy = oq.SparseHamiltonian(
        (
            oq.SparsePauliString(width, ((0, "X"), (69, "Y")), 1.0),
            oq.SparsePauliString(width, ((0, "Y"), (69, "X")), -1.0),
        )
    )
    seed = 1 << 69
    result = select_bitstring_subspace(xxyy, [seed], imaginary_time=1, max_basis_states=2)
    np.testing.assert_array_equal(result.basis, (seed, 1))
    np.testing.assert_allclose([result.energy, result.residual_norm], [-2.0, 0.0], atol=1e-13)
    truncated = select_bitstring_subspace(xxyy, [seed], imaginary_time=1, max_basis_states=1)
    np.testing.assert_allclose([truncated.energy, truncated.residual_norm], [0, 2])


def test_lindblad_parity_matches_damped_rabi_oscillations():
    h = 0.3
    rate = 0.5
    elapsed = 0.7
    model = PauliLindbladPlan(oq.Hamiltonian((oq.PauliString("X", h),)), {(0, "X"): rate})
    report = model.estimate(oq.PauliString("Y"), elapsed, samples=12_000, seed=291)
    exact = -math.exp(-2 * rate * elapsed) * math.sin(2 * h * elapsed)
    if not model.diagonal_dominant or report.weight_bound != 1:
        pytest.fail("The local decay should dominate coherent transitions.")
    if abs(report.value - exact) > 5 * report.standard_error:
        pytest.fail(f"Estimate {report.value} disagrees with exact value {exact}.")


def test_weighted_lindblad_path_and_budget():
    model = PauliLindbladPlan(oq.Hamiltonian((oq.PauliString("X", 0.5),)), {})
    report = model.estimate(oq.PauliString("Z"), 0.5, samples=12_000, seed=872)
    if model.diagonal_dominant or abs(report.value - math.cos(0.5)) > 5 * report.standard_error:
        pytest.fail(f"Incorrect signed trajectory result: {report}")
    with pytest.raises(oq.ResourceError):
        model.estimate(oq.PauliString("Z"), 1, samples=100, max_weight=1.1)


def test_pauli_sampling_normalizes_born_law_and_respects_wire_order():
    circuit = oq.Circuit(4).ry(0.71, 0).cx(0, 3).x(1)
    plan = PauliZSamplingPlan(circuit, qubits=(3, 1, 0, 2))
    raw = plan.draw(15_000, seed=10)
    np.testing.assert_array_equal(raw[:, 0], raw[:, 2])
    np.testing.assert_array_equal(raw[:, 1], 1)
    np.testing.assert_array_equal(raw[:, 3], 0)
    np.testing.assert_allclose(raw[:, 0].mean(), math.sin(0.71 / 2) ** 2, atol=0.015)
    if plan.discarded_context or plan.truncation_tv_bound != 0:
        pytest.fail("Independent full component contexts are exact.")


def test_pauli_sampling_connected_register_spans_words():
    circuit = oq.Circuit(70).h(0)
    for q in range(69):
        circuit = circuit.cx(q, q + 1)
    plan = PauliZSamplingPlan(circuit, context_size=1, max_terms=8)
    raw = plan.draw(256, seed=7)
    if not plan.discarded_context or not np.array_equal(
        raw, np.broadcast_to(raw[:, :1], raw.shape)
    ):
        pytest.fail("The GHZ chain must preserve all bit correlations.")
    if len(np.unique(raw[:, 0])) != 2:
        pytest.fail("GHZ sampling lost one of its two outcomes.")
    with pytest.raises(oq.ResourceError):
        PauliZSamplingPlan(circuit, max_memory_mb=2, max_terms=8)


def test_bures_distance_resolves_near_identical_states_and_exact_identity():
    r = np.diag([0.3, 0.7])
    s = np.diag([0.30000002, 0.69999998])
    distance = bures_wasserstein_sq(r, s)
    expected = np.sum((np.sqrt(r.diagonal()) - np.sqrt(s.diagonal())) ** 2)
    np.testing.assert_allclose(distance, expected, rtol=1e-8, atol=0)
    ket = np.array([1, 1j, 0]) / math.sqrt(2)
    pure = np.outer(ket, ket.conj())
    if bures_wasserstein_sq(pure, pure.copy()) != 0:
        pytest.fail("Identical rank-deficient states must have zero Bures distance.")


def test_degenerate_floquet_modes_and_explicit_local_field():
    q = np.fft.fft(np.eye(4)) / 2
    phases = np.exp(-1j * np.array([0.2, 0.2, 0.3, -0.3]))
    unitary = (q * phases) @ q.conj().T
    energies, modes = floquet_modes(unitary, 1)
    np.testing.assert_allclose(modes.conj().T @ modes, np.eye(4), atol=1e-13)
    np.testing.assert_allclose(unitary @ modes, modes * np.exp(-1j * energies), atol=1e-13)
    model = FloquetTimeCrystalMemory(
        FloquetDTCConfig(1, 1, 1.0, 0, 0, 0, 0, 1, 0, local_fields=((0.41,),))
    )
    np.testing.assert_allclose(model.build_sector_hamiltonian(0), [0.41, -0.41])
    with pytest.raises(oq.ValidationError):
        model.encode_turn(0, np.array([1.0, 2.0]))


def test_structured_trotter_carries_phase_and_bounds_expansion():
    hamiltonian = oq.Hamiltonian(
        (oq.PauliString("IX", 0.5), oq.PauliString("ZZ", 0.3), oq.PauliString("II", 0.2))
    )
    compiler = InverseCircuitDesigner()
    reference = compiler.compile_trotter(hamiltonian, 0.8, trotter_steps=5)
    small = compiler.plan_trotter(hamiltonian, 0.8, trotter_steps=5)
    np.testing.assert_allclose(
        oq.statevector(small.materialize(), backend="numpy"),
        oq.statevector(reference, backend="numpy"),
        atol=1e-14,
    )
    large = compiler.plan_trotter(hamiltonian, 0.8, trotter_steps=1_000_000)
    source = large.to_openqasm3()
    if source.count("for int[64]") != 1 or "[0:999999]" not in source or len(source) > 2000:
        pytest.fail("Deep Trotter evolution must export as one counted body.")
    with pytest.raises(oq.ResourceError):
        large.materialize(max_operations=100)


def test_depolarizing_parameter_matches_across_native_word_boundary():
    from openqml.sim import PauliPropagationPlan

    for width in (64, 65, 128):
        circuit = oq.Circuit(width).z(width - 1).z(width - 1)
        observable = oq.SparsePauliString(width, ((width - 1, "Z"),))
        result = PauliPropagationPlan(
            circuit, observable, tau=0, w_max=None, depolarizing_rate=0.3
        ).run()
        np.testing.assert_allclose(result.expectation, 0.7**2, atol=1e-14)
