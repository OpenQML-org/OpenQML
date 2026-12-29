"""Independent reference checks for symmetry-sector evolution and sparse derivatives."""

import math

import numpy as np
import pytest
from scipy.linalg import expm_frechet

import openqml as oq
from openqml.sim import PauliLindbladPlan, _rust


def _exchange(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray([[1, 0, 0, 0], [0, c, -1j * s, 0], [0, -1j * s, c, 0], [0, 0, 0, 1]])


@pytest.mark.parametrize("symmetry", ("u1", "z2"))
def test_symmetry_mps_keeps_charges_across_routing_and_center_moves(symmetry):
    width, initial = 6, "100101"
    c = (
        oq.Circuit(width)
        .unitary(_exchange(0.52), 4, 0)
        .iswap(0, 3)
        .rz(0.71, 4)
        .unitary(_exchange(0.48), 4, 5)
        .rzz(0.16, 3, 0)
        .swap(0, 4)
        .unitary(_exchange(0.79), 2, 0)
        .unitary(_exchange(-0.91), 4, 1)
    )
    if symmetry == "z2":
        c = c.rxx(0.63, 5, 3).ryy(-0.81, 0, 3).rxx(0.4, 2, 0)
    prep = oq.Circuit(width)
    for q, bit in enumerate(initial):
        if bit == "1":
            prep = prep.x(q)
    observables = [
        oq.PauliString(w) for w in ("ZZIZIZ", "XIYIII", "YXIIYY", "IZIIII", "IIIIII", "XIIIII")
    ]
    report = oq.symmetry_mps_readout(c, observables, initial_basis=initial, symmetry=symmetry)
    expected = oq.expectations(prep.compose(c), observables, backend="numpy")
    np.testing.assert_allclose(report.values, expected, atol=2e-12)
    assert report.total_charge == (3 if symmetry == "u1" else 1)
    assert report.trace_distance_bound == 0
    assert report.stored_elements < report.dense_elements
    assert len(report.bond_sectors) == width - 1
    limited = oq.symmetry_mps_readout(
        c, observables, initial_basis=initial, symmetry=symmetry, max_bond_dimension=2
    )
    assert limited.max_bond_dimension <= 2
    assert np.all(
        np.abs(np.asarray(limited.values) - expected)
        <= np.asarray(limited.absolute_error_bounds) + 2e-12
    )


def test_symmetry_mps_uses_one_rank_budget_across_charge_blocks():
    c = oq.Circuit(2).unitary(_exchange(math.pi / 4), 0, 1)
    expected = [0.0, -1.0]
    report = oq.symmetry_mps_readout(
        c, [oq.PauliString("ZI"), oq.PauliString("ZZ")], initial_basis="10", max_bond_dimension=1
    )
    np.testing.assert_allclose(report.discarded_weight, 0.5, atol=1e-14)
    assert len(report.bond_sectors[0]) == 1 and report.max_bond_dimension == 1
    assert np.all(np.abs(np.asarray(report.values) - expected) <= report.absolute_error_bounds)
    with pytest.raises(oq.ValidationError, match="charge sectors"):
        oq.symmetry_mps_readout(c.h(1), [oq.PauliString("ZI")], initial_basis="10")
    with pytest.raises(oq.ValidationError, match="charge sectors"):
        oq.symmetry_mps_readout(c.rxx(0.4, 0, 1), [oq.PauliString("ZI")], initial_basis="10")
    with pytest.raises(oq.ResourceError, match="max_work"):
        oq.symmetry_mps_readout(c, [oq.PauliString("ZI")], initial_basis="10", max_work=5)


@pytest.mark.parametrize("backend", ("python", "rust"))
def test_sparse_lindblad_jvp_matches_frechet_on_noncommuting_dynamics(backend):
    if backend == "rust" and not all(_rust.lindblad_jvp_api()):
        pytest.skip("The optional Rust library is unavailable.")
    terms = [("XY", 0.28), ("ZX", -0.41), ("YI", 0.13)]
    directions = [("XI", 0.12), ("ZX", -0.18), ("YY", 0.23)]
    rates = {(0, "Z"): 0.19, (1, "Y"): 0.37}
    dr = {(0, "Z"): -0.29, (1, "X"): 0.12}
    t, dt = 0.82, -0.32
    obs = oq.PauliString("ZY", -1.3)
    plan = PauliLindbladPlan(oq.Hamiltonian(oq.PauliString(*item) for item in terms), rates)
    direction = oq.Hamiltonian(oq.PauliString(*item) for item in directions)
    matrices = {
        "I": np.eye(2),
        "X": np.asarray([[0, 1], [1, 0]]),
        "Y": np.asarray([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }

    def pauli(word):
        return np.kron(*(matrices[axis] for axis in word))

    def liouvillian(words, local_rates):
        h = sum(strength * pauli(word) for word, strength in words)
        result = -1j * (np.kron(np.eye(4), h) - np.kron(h.T, np.eye(4)))
        for (wire, axis), rate in local_rates.items():
            p = pauli(axis + "I" if wire == 0 else "I" + axis)
            result += rate * (np.kron(p.conj(), p) - np.eye(16))
        return result

    a = liouvillian(terms, rates)
    tangent = liouvillian(directions, dr)
    evolution, derivative = expm_frechet(t * a, t * tangent + dt * a)
    psi = np.asarray([1, 0.2j, 0.8, -0.5j])
    psi = psi / np.linalg.norm(psi)
    density = np.outer(psi, psi.conj())
    readout = obs.coefficient * pauli(obs.paulis)

    def moment(word):
        letters = dict(word.sites)
        return float(np.trace(density @ pauli(tuple(letters.get(q, "I") for q in range(2)))).real)

    def value(evolved):
        return float(
            np.trace(
                readout @ (evolved @ density.reshape(-1, order="F")).reshape(4, 4, order="F")
            ).real
        )

    actual = plan.value_and_jvp(
        obs,
        t,
        hamiltonian_tangent=direction,
        rate_tangents=dr,
        time_tangent=dt,
        initial_expectation=moment,
        backend=backend,
    )
    np.testing.assert_allclose(
        [actual.value, actual.jvp], [value(evolution), value(derivative)], atol=2e-13
    )
    assert actual.backend == backend


def test_lindblad_tangent_enters_large_register_only_once():
    width, active = 10_000, tuple(i * 137 for i in range(63))
    base = oq.SparseHamiltonian((oq.SparsePauliString(width, {}, 0.0),))
    direction = oq.SparseHamiltonian(oq.SparsePauliString(width, {q: "X"}, 0.3) for q in active)
    label = oq.SparsePauliString(width, {q: "Z" for q in active})
    reference_wire = active[0]

    def moment(word):
        return float(all(axis == ("Y" if q == reference_wire else "Z") for q, axis in word.sites))

    plan = PauliLindbladPlan(base, {})
    output = plan.value_and_jvp(
        label,
        0.64,
        hamiltonian_tangent=direction,
        initial_expectation=moment,
        max_orbit_states=len(active) + 1,
    )
    assert output.primal_states == 1 and output.orbit_states == len(active) + 1
    np.testing.assert_allclose([output.value, output.jvp], [0.0, 0.64 * 0.6], atol=1e-13)
    with pytest.raises(oq.ResourceError, match="budget"):
        plan.value_and_jvp(label, 0.64, hamiltonian_tangent=direction, max_orbit_states=len(active))


def test_lindblad_time_derivative_at_zero_and_admitted_work():
    plan = PauliLindbladPlan(oq.Hamiltonian((oq.PauliString("X", 0.4),)), {(0, "X"): 0.3})
    value = plan.value_and_jvp(oq.PauliString("Y"), 0.0, time_tangent=0.5, max_orbit_states=1)
    np.testing.assert_allclose([value.value, value.jvp], [0.0, -0.4])
    with pytest.raises(oq.ResourceError, match="budget"):
        plan.value_and_jvp(oq.PauliString("Y"), 2.0, max_work=4)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_lindblad_support_is_independent_of_logical_register_indices(backend):
    from openqml.sim import _rust

    if backend == "rust" and not all(_rust.lindblad_jvp_api()):
        pytest.skip("The optional native kernel is unavailable.")
    width = 10**24
    a, b = width - 2, width - 1
    base = oq.SparseHamiltonian((oq.SparsePauliString(width, {a: "X"}, 0.3),))
    tangent = oq.SparseHamiltonian((oq.SparsePauliString(width, {b: "X"}, 0.4),))
    label = oq.SparsePauliString(width, {a: "Z", b: "Y"})
    seen = set()

    def moment(word):
        seen.update(q for q, _ in word.sites)
        return float(all(axis == "Z" for _, axis in word.sites))

    plan = PauliLindbladPlan(base, {}, max_memory_mb=2)
    t = 0.7
    output = plan.value_and_jvp(
        label, t, hamiltonian_tangent=tangent, initial_expectation=moment, backend=backend
    )
    np.testing.assert_allclose(
        [output.value, output.jvp], [0, -0.8 * t * math.cos(0.6 * t)], atol=1e-13
    )
    assert seen == {a, b}
    sampled = plan.estimate(
        oq.SparsePauliString(width, {a: "Z"}),
        0.1,
        samples=4096,
        initial_expectation=moment,
        backend=backend,
        seed=12,
    )
    assert abs(sampled.value - math.cos(0.06)) <= 5 * sampled.standard_error + 1e-12


def test_lindblad_default_sensitivity_orbit_exceeds_4096_states():
    from openqml.sim import _rust

    if not all(_rust.lindblad_jvp_api()):
        pytest.skip("The optional native kernel is unavailable.")
    width = 13
    hamiltonian = oq.SparseHamiltonian(
        oq.SparsePauliString(width, {q: "X"}, 0.1) for q in range(width)
    )
    plan = PauliLindbladPlan(hamiltonian, {}, max_memory_mb=128)
    obs = oq.PauliString("Z" * width)
    result = plan.value_and_jvp(obs, 0.1, backend="rust")
    assert result.orbit_states == 2**width
    np.testing.assert_allclose(result.value, math.cos(0.02) ** width, atol=2e-13)
    with pytest.raises(oq.ResourceError, match="budget"):
        plan.value_and_jvp(obs, 0.1, backend="rust", max_orbit_states=4096)
