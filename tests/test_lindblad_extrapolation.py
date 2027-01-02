import numpy as np
import pytest
from scipy.linalg import expm

from openqml.errors import ResourceError, ValidationError
from openqml.qml.lindblad import LindbladPlan


def test_extrapolation_weights_and_noncommuting_readout_accuracy():
    counts = (2, 4, 8)
    weights, amplification = LindbladPlan.extrapolation_weights(counts)
    assert amplification >= 1
    np.testing.assert_allclose(sum(weights), 1)
    for power in (2, 4):
        np.testing.assert_allclose(
            sum(w / n**power for w, n in zip(weights, counts, strict=True)), 0, atol=1e-15
        )
    collision, _ = LindbladPlan.extrapolation_weights((2, 3, 5), order=1)
    np.testing.assert_allclose(
        sum(w / n for w, n in zip(collision, (2, 3, 5), strict=True)), 0, atol=1e-15
    )

    plan = LindbladPlan(1, hamiltonians=("X",), damping_qubits=(0,), observables=("Y", "Z"))
    h, r, t = np.array([[0.73]]), np.array([[0.4]]), 2.0
    basis = np.eye(4, dtype=complex).reshape(4, 2, 2)
    matrix = np.column_stack(
        [plan.liouvillian_action(e, h[0], r[0], hermitian=False).ravel() for e in basis]
    )
    rho = (expm(t * matrix) @ basis[0].ravel()).reshape(2, 2)
    exact = np.array(
        [np.trace(rho @ np.array([[0, -1j], [1j, 0]])).real, (rho[0, 0] - rho[1, 1]).real]
    )
    report = plan.extrapolate_readout(h, r, t, substeps=counts)
    assert (
        np.linalg.norm(report.outputs[-1] - exact)
        < np.linalg.norm(report.finest_outputs[-1] - exact) / 10
    )
    assert np.all(np.abs(report.outputs[-1] - exact) <= report.error_bound[-1] + 1e-12)
    assert plan.substeps == 4  # immutable plan, no table rebuild or global mutation
    with pytest.raises(ResourceError, match="max_amplification"):
        plan.extrapolate_readout(h, r, t, substeps=counts, max_amplification=1)
    with pytest.raises(ValidationError, match="distinct"):
        plan.extrapolate_readout(h, r, t, substeps=(4, 4))


def test_commuting_and_native_torch_gradient():
    torch = pytest.importorskip("torch")
    plan = LindbladPlan(1, hamiltonians=("X",), damping_qubits=(0,), observables=("Z",))
    h = torch.tensor([[0.31]], dtype=torch.float64, requires_grad=True)
    r = torch.tensor([[0.2]], dtype=torch.float64)
    result = plan.extrapolate_readout(h, r, 1.0, substeps=(2, 4), backend="torch")
    assert result.outputs.device == h.device
    gradient = torch.autograd.grad(result.outputs.sum(), h)[0]
    assert torch.isfinite(gradient).all()
    simple = LindbladPlan(1, hamiltonians=("X",), observables=("Z",))
    report = simple.extrapolate_readout([[0.31]], np.empty((1, 0)), substeps=(2, 4, 9))
    assert report.weights == (0.0, 0.0, 1.0)
    np.testing.assert_allclose(report.outputs, report.finest_outputs)
