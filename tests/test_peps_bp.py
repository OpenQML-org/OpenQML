"""Graph BP cavities, exact cluster readout, and learned local Born measurement."""

import itertools

import numpy as np
import pytest

from openqml import Circuit, PEPSBPEnvironment, PEPSState
from openqml.errors import NumericalError, ResourceError, ValidationError
from openqml.quantumai import QuantumChannelReadout, QuantumStateClassifier


def random_state(edges, dims, seed=2027):
    rng = np.random.default_rng(seed)
    cores = []
    for i, d in enumerate(dims):
        neighbors = sorted(a if b == i else b for a, b in edges if i in (a, b))
        shape = (d,) + (2,) * len(neighbors)
        cores.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    return PEPSState(cores, edges, max_memory_mb=16)


def dense_reduction(state, sites):
    dims = state.phys_dims
    dense = np.asarray(
        [state.amplitude(bits) for bits in itertools.product(*(range(d) for d in dims))]
    ).reshape(dims)
    axes = tuple(sites) + tuple(i for i in range(state.n_sites) if i not in sites)
    dimension = int(np.prod([dims[i] for i in sites]))
    amplitude = dense.transpose(axes).reshape(dimension, -1)
    rho = amplitude @ amplitude.conj().T
    return rho / np.trace(rho)


def test_tree_messages_and_nonadjacent_heterogeneous_rdms():
    state = random_state([(0, 1), (0, 2), (1, 3), (1, 4), (3, 5)], (2, 3, 2, 2, 2, 2))
    env = state.belief_propagation(tolerance=1e-12)
    assert isinstance(env, PEPSBPEnvironment)
    assert env.converged and env.max_residual <= 1e-12
    for sites in ([0], [5, 1], [2, 3, 0]):
        reference = dense_reduction(state, sites)
        np.testing.assert_allclose(state.reduced_density(sites), reference, atol=2e-12)
        np.testing.assert_allclose(env.reduced_density(sites), reference, atol=2e-12)
    ops = {0: np.array([[0, -1j], [1j, 0]]), 1: np.diag([0.1, 0.4, -0.5]), 5: np.diag([1, -1])}
    np.testing.assert_allclose(
        env.expectation_product(ops), state.expectation_product(ops), atol=1e-12
    )


def test_loopy_boundary_and_full_cluster_reference():
    state = random_state([(0, 1), (0, 2), (1, 3), (2, 3)], (2,) * 4, seed=9)
    env = state.belief_propagation(damping=0.2, max_iterations=300)
    assert env.converged
    approximate = env.reduced_density([0, 3])
    assert abs(np.trace(approximate) - 1) < 1e-12
    assert np.min(np.linalg.eigvalsh(approximate)) >= -1e-12
    exact = state.reduced_density([0, 3])
    np.testing.assert_allclose(env.reduced_density([0, 3], region=range(4)), exact, atol=2e-12)
    op = np.diag([1, -1])
    np.testing.assert_allclose(
        env.expectation_product({0: op}, region=range(4)),
        state.expectation_product({0: op}),
        atol=2e-12,
    )
    # The BP fixed point is not an exactness certificate for a loop.
    assert np.linalg.norm(approximate - exact) > 1e-6


def test_convergence_and_explicit_memory_limits():
    state = random_state([(0, 1), (1, 2), (2, 0)], (2,) * 3)
    with pytest.raises(NumericalError, match="did not converge"):
        state.belief_propagation(max_iterations=1, tolerance=1e-13, damping=0.99)
    env = state.belief_propagation(
        max_iterations=1, tolerance=1e-13, damping=0.99, require_convergence=False
    )
    assert not env.converged and env.max_residual > 1e-13
    with pytest.raises(ResourceError):
        state.belief_propagation(max_memory_mb=0.001)
    with pytest.raises(ResourceError):
        env.reduced_density([0], max_memory_mb=0.001)
    with pytest.raises(ValidationError):
        env.reduced_density([0, 0])
    with pytest.raises(ValidationError):
        env.reduced_density([0, 1], region=[0])


def test_wide_local_born_readout_and_bp_reuse():
    state = PEPSState.rectangular(5, 13, [1, 0], max_memory_mb=8).evolve(Circuit(65).h(0).cx(0, 64))
    env = state.belief_propagation()
    np.testing.assert_allclose(env.expectation("Z" + "I" * 63 + "Z"), 1)
    np.testing.assert_allclose(env.expectation("X" + "I" * 63 + "X"), 1)
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    reference = np.outer(bell, bell)
    np.testing.assert_allclose(env.reduced_density([64, 0]), reference, atol=1e-12)
    classifier = QuantumStateClassifier(backend="numpy", max_memory_mb=32).fit(
        np.stack((bell, np.array([1, 0, 0, -1]) / np.sqrt(2))), [0, 1]
    )
    channel = QuantumChannelReadout(classifier, unitaries=[np.eye(4)], kraus=[np.eye(4)])
    probabilities = channel.probabilities(reference)
    np.testing.assert_allclose(channel.measure(env, wires=[64, 0]), probabilities, atol=1e-11)
    # Exact reduction is independent of iterative BP convergence.
    np.testing.assert_allclose(channel.measure(state, wires=[64, 0]), probabilities, atol=1e-11)
    with pytest.raises(ValidationError):
        channel.measure(env, wires=[0])


def test_disconnected_graph_and_qudit_readout():
    state = PEPSState.product([[1, 0], [1, 2, 3j], [0, 1]], [(0, 2)], max_memory_mb=8)
    env = state.belief_propagation()
    np.testing.assert_allclose(
        env.reduced_density([1, 0]), dense_reduction(state, [1, 0]), atol=1e-12
    )
    classifier = QuantumStateClassifier(backend="numpy", max_memory_mb=16).fit(np.eye(3), [0, 1, 2])
    channel = QuantumChannelReadout(classifier, unitaries=[np.eye(3)], kraus=[np.eye(3)])
    np.testing.assert_allclose(
        channel.measure(env, wires=[1]),
        channel.probabilities(state.reduced_density([1])),
        atol=1e-11,
    )


def test_long_tree_message_work_grows_with_edge_count():
    # A GHZ path has correlations across a distance larger than a
    # typical iterative BP limit. Direct message scheduling is exact.
    width = 129
    cores = []
    for i in range(width):
        if i in (0, width - 1):
            cores.append(np.eye(2, dtype=complex))
        else:
            a = np.zeros((2, 2, 2), dtype=complex)
            a[0, 0, 0] = a[1, 1, 1] = 1
            cores.append(a)
    state = PEPSState(cores, [(i, i + 1) for i in range(width - 1)], max_memory_mb=8)
    env = state.belief_propagation(max_iterations=1)
    assert env.converged and env.schedule == "forest"
    assert env.message_updates == 2 * (width - 1)
    rho = env.reduced_density([0, width - 1])
    np.testing.assert_allclose(rho, np.diag([0.5, 0, 0, 0.5]), atol=1e-12)
