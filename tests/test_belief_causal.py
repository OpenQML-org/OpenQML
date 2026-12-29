"""Graph inference and variable-depth isometries preserve their mathematical contracts."""

import numpy as np
import pytest

from openqml.errors import ResourceError, ValidationError
from openqml.quantumai import (
    HolographicHyperbolicMERA,
    evaluate_quantum_do_calculus_and_ico,
    run_loopy_quantum_bp,
)


def test_belief_propagation_optional_exact_work_and_edge_orientation():
    z = np.diag([1.0, -1.0])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    edge = np.kron(x, z)
    nodes = [0.2 * x, -0.1 * z, 0.4 * z]
    kwargs = dict(beta=0.25, damping=0.2)
    exact = run_loopy_quantum_bp(3, [(2, 0)], nodes, [edge], **kwargs)
    transposed = edge.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    reverse = run_loopy_quantum_bp(3, [(0, 2)], nodes, [transposed], **kwargs)
    approximate = run_loopy_quantum_bp(
        3, [(2, 0)], nodes, [edge], exact_diagnostics=False, **kwargs
    )
    np.testing.assert_allclose(exact.exact_free_energy, reverse.exact_free_energy)
    np.testing.assert_allclose(exact.node_beliefs, reverse.node_beliefs, atol=1e-12)
    np.testing.assert_allclose(exact.node_beliefs, approximate.node_beliefs, atol=1e-12)
    assert approximate.exact_free_energy is None
    assert approximate.max_marginal_trace_error is None
    assert approximate.bethe_free_energy == pytest.approx(exact.bethe_free_energy)


def test_belief_propagation_sparse_large_graph_does_not_allocate_dense_state():
    n = 100
    args = (
        n,
        [(i, i + 1) for i in range(n - 1)],
        [np.zeros((2, 2))] * n,
        [np.zeros((4, 4))] * (n - 1),
    )
    kwargs = dict(beta=0.4, damping=0.5, max_memory_mb=2)
    with pytest.raises(ResourceError, match="Exact quantum belief propagation"):
        run_loopy_quantum_bp(*args, **kwargs)
    result = run_loopy_quantum_bp(*args, exact_diagnostics=False, **kwargs)
    assert result.iterations == 1
    assert len(result.node_beliefs) == n
    np.testing.assert_allclose(result.node_beliefs, np.broadcast_to(np.eye(2) / 2, (n, 2, 2)))


@pytest.mark.parametrize(
    "edges,h_nodes,h_edges",
    [
        ([(0, 1)], [np.eye(2)], [np.eye(4)]),
        ([(0, 1)], [np.eye(2)] * 3, []),
        ([(0, 1), (1, 0)], [np.eye(2)] * 3, [np.eye(4)] * 2),
        ([(1, 1)], [np.eye(2)] * 3, [np.eye(4)]),
        ([(0, 3)], [np.eye(2)] * 3, [np.eye(4)]),
        ([(0, 1)], [np.eye(2)] * 3, [np.ones((4, 4)) * 1j]),
    ],
)
def test_belief_propagation_rejects_invalid_graphs(edges, h_nodes, h_edges):
    with pytest.raises(ValidationError):
        run_loopy_quantum_bp(3, edges, h_nodes, h_edges, beta=0.4, damping=0.5)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_mera_depth_and_pure_state_readout(depth):
    mera = HolographicHyperbolicMERA(
        swaps=(0.2,) * (depth - 1), isometries=((0.7, 0.8),) * depth, max_memory_mb=32
    )
    assert mera.v_mera.shape == (1 << (1 << depth), 2)
    np.testing.assert_allclose(mera.v_mera.conj().T @ mera.v_mera, np.eye(2), atol=1e-12)
    result = mera.evaluate_hierarchy(np.array([1.0, 1j]))
    assert result.bulk_recovery_fidelity == pytest.approx(1.0, abs=1e-12)
    assert set(result.mean_qmi_by_geodesic_dist) == set(range(2, 2 * depth + 1, 2))
    # Normalization must remain stable even below the normal float range.
    tiny = mera.evaluate_hierarchy(np.array([1e-320, 1e-320j]))
    assert tiny.bulk_recovery_fidelity == pytest.approx(result.bulk_recovery_fidelity)


def test_mera_rejects_infeasible_workspace_before_allocation():
    with pytest.raises(ResourceError, match="Binary MERA"):
        HolographicHyperbolicMERA(swaps=(0.1,) * 5, isometries=((0.1, 0.2),) * 6, max_memory_mb=8)
    with pytest.raises(ValidationError):
        HolographicHyperbolicMERA(swaps=(), isometries=((0.1, 0.2),) * 2)


def test_causal_model_parameters_not_fixed_and_zero_evidence_is_rejected():
    with pytest.raises(ValidationError, match="visibility"):
        evaluate_quantum_do_calculus_and_ico(confounder_visibility=1.1)
    with pytest.raises(ValidationError, match="conditioning evidence"):
        evaluate_quantum_do_calculus_and_ico(
            confounder_visibility=0.0,
            baseline_angle=0.0,
            treatment_angle=0.0,
            confounder_angle=0.0,
        )
    result = evaluate_quantum_do_calculus_and_ico(
        confounder_visibility=0.0,
        baseline_angle=0.2,
        treatment_angle=0.0,
        confounder_angle=0.0,
    )
    assert result.quantum_ace == pytest.approx(0, abs=1e-12)
