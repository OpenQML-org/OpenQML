"""Compare sparse dynamics and structured compiler paths with exact references."""

import math
import pickle

import numpy as np
import pytest

import openqml as oq
from openqml.ir.qinverse_design import InverseCircuitDesigner
from openqml.quantumai import FloquetDTCConfig, FloquetTimeCrystalMemory, floquet_modes
from openqml.quantumai.domain_transfer import bures_wasserstein_sq
from openqml.sim import PauliLindbladPlan, PauliZSamplingPlan, _rust, select_bitstring_subspace


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_bitstring_solver_preserves_wide_complex_matrix_elements(backend):
    if backend == "rust" and _rust.krylov_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    width = 70
    xxyy = oq.SparseHamiltonian(
        (
            oq.SparsePauliString(width, ((0, "X"), (69, "Y")), 1.0),
            oq.SparsePauliString(width, ((0, "Y"), (69, "X")), -1.0),
        )
    )
    seed = 1 << 69
    result = select_bitstring_subspace(
        xxyy, [seed], imaginary_time=1, max_basis_states=2, backend=backend
    )
    np.testing.assert_array_equal(result.basis, (seed, 1))
    np.testing.assert_allclose([result.energy, result.residual_norm], [-2.0, 0.0], atol=1e-13)
    truncated = select_bitstring_subspace(
        xxyy, [seed], imaginary_time=1, max_basis_states=1, backend=backend
    )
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


@pytest.mark.parametrize("rate", [0.0, 0.55])
def test_rust_lindblad_preserves_wide_labels_and_signed_dynamics(rate):
    if _rust.lindblad_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    width, strength, elapsed = 10_000, 0.37, 0.64
    wire = width - 1
    h = oq.SparsePauliString(width, {0: "Z", wire: "X"}, strength)
    observable = oq.SparsePauliString(width, {wire: "Y"}, -0.9)
    plan = PauliLindbladPlan(oq.SparseHamiltonian((h,)), {(wire, "X"): rate})
    options = {"samples": 20_000, "seed": 13}
    rust = plan.estimate(observable, elapsed, backend="rust", **options)
    python = plan.estimate(observable, elapsed, backend="python", **options)
    expected = 0.9 * math.exp(-2 * rate * elapsed) * math.sin(2 * strength * elapsed)
    for result in (rust, python):
        np.testing.assert_allclose(result.value, expected, atol=5 * result.standard_error)
    assert rust.backend == "rust"
    assert rust.weight_bound == python.weight_bound
    assert plan.estimate(observable, elapsed, **options) == rust
    with pytest.raises(oq.ResourceError, match="closed orbit"):
        plan.estimate(observable, elapsed, backend="rust", max_orbit_states=1, **options)
    with pytest.raises(oq.ResourceError, match="max_jumps"):
        plan.estimate(observable, elapsed, backend="rust", max_jumps=1, **options)


def test_rust_lindblad_initial_moments_and_optional_fallback(monkeypatch):
    model = PauliLindbladPlan(oq.Hamiltonian((oq.PauliString("X", 0.5),)), {})
    observable = oq.PauliString("Y")
    calls = []

    def initial(word):
        calls.append(word.sites)
        return float(word.sites == ((0, "Y"),))

    if _rust.lindblad_kernel() is not None:
        rust = model.estimate(
            observable, 0.5, samples=20_000, seed=13, initial_expectation=initial, backend="rust"
        )
        np.testing.assert_allclose(rust.value, math.cos(0.5), atol=5 * rust.standard_error)
        assert len(calls) == len(set(calls)) == 2
        calls.clear()
        auto = model.estimate(observable, 0.5, samples=10, seed=7, initial_expectation=initial)
        assert auto.backend == "rust" and len(calls) == 2
        calls.clear()
        model.estimate(
            observable, 0.5, samples=10, seed=7, initial_expectation=initial, backend="python"
        )
        assert len(calls) == 10

    monkeypatch.setattr(_rust, "lindblad_kernel", lambda: None)
    predicted = model.estimate(observable, 0.5, samples=40, seed=13, backend="python")
    assert model.estimate(observable, 0.5, samples=40, seed=13) == predicted
    with pytest.raises(oq.MissingDependencyError, match="Rust trajectory kernel"):
        model.estimate(observable, 0.5, samples=40, seed=13, backend="rust")


def test_rust_lindblad_builds_one_orbit_and_reduces_shards_in_fixed_order(monkeypatch):
    if _rust.lindblad_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    model = PauliLindbladPlan(oq.Hamiltonian((oq.PauliString("X", 0.4),)), {(0, "X"): 0.7})
    original = _rust.prepare_lindblad
    builds = []

    def counted(*args):
        builds.append(args[-2])
        return original(*args)

    def unexpected_row(*args):
        pytest.fail("The Rust orbit should not construct rows in Python.")

    monkeypatch.setattr(_rust, "prepare_lindblad", counted)
    monkeypatch.setattr(model, "_row", unexpected_row)
    opts = dict(samples=25_000, seed=93, backend="rust")
    observable = oq.PauliString("Y")
    serial = model.estimate(observable, 0.75, workers=1, **opts)
    assert len(builds) == 1
    parallel = model.estimate(observable, 0.75, workers=4, **opts)
    assert len(builds) == 1
    assert parallel.workers == 4 and serial.workers == 1
    assert (parallel.value, parallel.standard_error, parallel.jumps) == (
        serial.value,
        serial.standard_error,
        serial.jumps,
    )
    with pytest.raises(oq.ResourceError, match="max_jumps"):
        model.estimate(observable, 0.75, workers=4, max_jumps=50, **opts)


def test_native_orbit_preserves_multiword_labels_and_rebuilds_after_serialization():
    if _rust.lindblad_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    from openqml.ir.observables import _site_masks

    width = 133
    hamiltonian = oq.SparseHamiltonian(
        (
            oq.SparsePauliString(width, {0: "Y", 132: "X", 128: "Z"}, 0.23),
            oq.SparsePauliString(width, {66: "X", 129: "Y"}, -0.31),
        )
    )
    model = PauliLindbladPlan(hamiltonian, {(66, "Y"): 0.29, (132, "X"): 0.55})
    sites = tuple((wire, "Z" if wire != 129 else "X") for wire in range(65)) + (
        (129, "X"),
        (132, "Z"),
    )
    observable = oq.SparsePauliString(width, sites)
    start = _site_masks(observable.sites)
    reference, growth = model._orbit(start, 16, pack_limit=16)
    native = model._prepare_rust_orbit(start, 16)
    labels = []

    def record(x, z):
        labels.append((x, z))
        return 0.0

    native.moments(record)
    assert tuple(labels) == reference.labels
    np.testing.assert_allclose(native.growth, growth, atol=1e-15)
    for actual, expected in zip(native.csr(), reference.csr(), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-15)
    np.testing.assert_array_equal(native.moments(), reference.moments())
    # The copied buffers remain valid across replacement of the cached orbit.
    csr = native.csr()
    words = native.labels()
    empty = model._prepare_rust_orbit((0, 0), 1)
    assert empty.rows == 1
    np.testing.assert_array_equal(empty.csr()[0], [0, 0])
    assert all(array.size == 0 for array in empty.csr()[1:4])
    del native
    assert tuple(words) == reference.labels
    for actual, expected in zip(csr, reference.csr(), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-15)
    rebuilt = pickle.loads(pickle.dumps(model))
    assert getattr(rebuilt, "_rust_orbit_cache", None) is None
    opts = {"samples": 10_000, "seed": 9, "backend": "rust", "workers": 1}
    assert rebuilt.estimate(observable, 0.63, **opts) == model.estimate(observable, 0.63, **opts)


def test_high_fanout_alias_trajectory_matches_commuting_model():
    if _rust.lindblad_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    width, rate, elapsed = 7, 0.13, 0.24
    masks = [mask for mask in range(1, 1 << width) if mask.bit_count() & 1]
    weights = [0.021 + 0.0003 * mask for mask in masks]
    terms = tuple(
        oq.SparsePauliString(width, {q: "X" for q in range(width) if mask >> q & 1}, weight)
        for mask, weight in zip(masks, weights, strict=True)
    )
    plan = PauliLindbladPlan(oq.SparseHamiltonian(terms), {(q, "X"): rate for q in range(width)})
    observable = oq.SparsePauliString(width, {q: "Z" for q in range(width)})
    energies = [
        math.fsum(
            weight if (mask & basis).bit_count() % 2 == 0 else -weight
            for mask, weight in zip(masks, weights, strict=True)
        )
        for basis in range(1 << width)
    ]
    exact = (
        math.exp(-2 * width * rate * elapsed) * np.cos(2 * elapsed * np.asarray(energies)).mean()
    )
    report = plan.estimate(observable, elapsed, samples=160_000, seed=903, backend="rust")
    np.testing.assert_allclose(report.value, exact, atol=5 * report.standard_error, rtol=0)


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
    if plan.backend == "rust":
        np.testing.assert_array_equal(raw, plan.draw(15_000, seed=10, workers=1))


def test_rust_pauli_sampling_handles_a_register_without_operations():
    if _rust.sample_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    plan = PauliZSamplingPlan(oq.Circuit(128), qubits=[127, 0, 65], backend="rust")
    np.testing.assert_array_equal(plan.draw(5_000, seed=5), np.zeros((5_000, 3), dtype=np.uint8))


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


def test_lindblad_trajectory_orbit_capacity_is_memory_derived():
    from openqml.sim import _rust

    if _rust.lindblad_kernel() is None:
        pytest.skip("The optional native kernel is unavailable.")
    width = 9
    ham = oq.SparseHamiltonian(oq.SparsePauliString(width, {q: "X"}, 0.1) for q in range(width))
    rates = {(q, "X"): 0.1 for q in range(width)}
    plan = oq.sim.PauliLindbladPlan(ham, rates, max_memory_mb=16)
    obs = oq.PauliString("Z" * width)
    output = plan.estimate(obs, 0.05, samples=4096, backend="rust", seed=17)
    expected = (math.exp(-0.01) * math.cos(0.01)) ** width
    assert output.backend == "rust"
    assert abs(output.value - expected) <= 5 * output.standard_error + 1e-12
    with pytest.raises(oq.ResourceError, match="closed orbit"):
        plan.estimate(obs, 0.05, samples=100, backend="rust", max_orbit_states=256)
