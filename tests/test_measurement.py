import numpy as np
import pytest

from openqml import (
    BackendCapabilities,
    Circuit,
    Hamiltonian,
    NumericalError,
    Parameter,
    PauliString,
    ShotBackend,
    ValidationError,
    estimate,
    estimate_adaptive,
    expectations_batch,
    measurement_plan,
    parameter_shift_jacobian,
    parameter_shift_vjp,
)
from tests._comparison import arrays_close, arrays_equal


def test_native_measurement_groups_match_python_for_words_across_blocks(monkeypatch):
    from openqml.sim import _rust

    if _rust._group_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    rng = np.random.default_rng(33)
    observables = []
    for _ in range(128):
        word = ["I"] * 135
        for q, axis in zip(
            rng.choice(135, 12, replace=False), rng.choice(list("XYZ"), 12), strict=True
        ):
            word[q] = axis
        observables.append(PauliString("".join(word), float(rng.normal())))
    hamiltonian = Hamiltonian(observables)
    plan = measurement_plan(hamiltonian)
    monkeypatch.setattr(_rust, "_group_kernel", lambda: None)
    assert plan == measurement_plan(hamiltonian)


def test_empty_estimate_batches_and_large_shot_quotas():
    observables = (PauliString("X"), PauliString("Z", 3))
    shots = (1 << 63) - 1
    allocation = measurement_plan(observables).allocate(shots)
    if not (sum(allocation) == shots and min(allocation) >= 2):
        pytest.fail("Unexpected result.")
    result = estimate([], observables)
    if not (result.values.shape == (0, 2) and result.covariance.shape == (0, 2, 2)):
        pytest.fail("Unexpected result.")
    adaptive = estimate_adaptive([], observables, shots=100)
    if not (adaptive.values.shape == (0, 2) and adaptive.pilot_shots_per_group == ()):
        pytest.fail("Unexpected result.")


def test_rejects_overflow_combining_pauli_terms_or_group_estimates():
    coefficient = 1e308
    z = PauliString("Z", coefficient)
    with pytest.raises(NumericalError, match="coefficient"):
        measurement_plan(Hamiltonian((z, z)))

    class Sampler:
        name = "constant-sampler"
        capabilities = BackendCapabilities(native_sampling=True)

        def sample_batch(self, circuits, shots, *, options):
            return [{"0": shots} for _ in circuits]

    with pytest.raises(NumericalError, match="Combined measurement"):
        estimate(Circuit(1), Hamiltonian((z, PauliString("X", coefficient))), backend=Sampler())


def test_shared_shots_capture_cross_output_covariance_and_identity():
    circuit = Circuit(2).h(0).cx(0, 1)
    obs = (
        PauliString("ZI"),
        PauliString("IZ"),
        Hamiltonian((PauliString("ZI", 2), PauliString("IZ", -0.5), PauliString("II", 0.7))),
    )
    result = estimate(circuit, obs, shots=501, seed=19)
    if not (len(result.plan.groups) == 1 and result.shots_per_group == (501,)):
        pytest.fail("Unexpected result.")
    if not (result.execution_count == 1 and result.shots_per_circuit == 501):
        pytest.fail("Unexpected result.")
    if not arrays_close(result.values[0, 0], result.values[0, 1], atol=1e-15):
        pytest.fail("Numerical results differ.")
    if result.values[0, 2] != pytest.approx(0.7 + 1.5 * result.values[0, 0]):
        pytest.fail("Unexpected result.")
    if result.covariance[0, 0, 1] != pytest.approx(result.covariance[0, 0, 0]):
        pytest.fail("Unexpected result.")
    if result.covariance[0, 0, 2] != pytest.approx(1.5 * result.covariance[0, 0, 0]):
        pytest.fail("Unexpected result.")
    expected = (1 - result.values[0, 0] ** 2) / 500
    if result.standard_errors[0, 0] ** 2 != pytest.approx(expected):
        pytest.fail("Unexpected result.")
    identity = estimate(circuit, (PauliString("II", 3),), shots=1)
    if not (identity.execution_count == 0 and identity.shots_per_circuit == 0):
        pytest.fail("Unexpected result.")
    if not arrays_equal(identity.values, [[3]]):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(identity.standard_errors, [[0]]):
        pytest.fail("Numerical results differ.")


def test_pauli_bases_budget_and_uncertainty_against_exact():
    circuit = Circuit(1).ry(Parameter("x"), 0).rz(0.43, 0)
    obs = (PauliString("X"), PauliString("Y"), PauliString("Z"))
    rows = [{"x": 0.37}, {"x": -0.71}]
    sampled = estimate(circuit, obs, rows, shots=30001, seed=31)
    if sum(sampled.shots_per_group) != 30001:
        pytest.fail("Unexpected result.")
    if len(sampled.plan.groups) != 3:
        pytest.fail("Unexpected result.")
    exact = expectations_batch(circuit, obs, rows)
    if not (np.all(np.abs(sampled.values - exact) < 5 * sampled.standard_errors + 1e-4)):
        pytest.fail("Unexpected result.")
    repeat = estimate(circuit, obs, rows, shots=30001, seed=31)
    if not arrays_equal(repeat.values, sampled.values):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(repeat.covariance, sampled.covariance):
        pytest.fail("Numerical results differ.")
    with pytest.raises(ValidationError, match="At least 6 shots"):
        estimate(circuit, obs, rows, shots=5)
    plan = measurement_plan((Hamiltonian((PauliString("X"), PauliString("X", -1))),))
    if plan.groups != ():
        pytest.fail("Unexpected result.")


def test_shot_backend_shift_gradients_with_nonlinear_chain_rule():
    circuit = Circuit(1).ry(Parameter("w") * Parameter("x"), 0)
    rows = [{"w": 0.63, "x": 0.41}, {"w": -0.71, "x": 0.37}]
    obs = (PauliString("Z"),)
    backend = ShotBackend(shots=20001, seed=17)
    exact = parameter_shift_jacobian(circuit, obs, rows)
    measured = parameter_shift_jacobian(circuit, obs, rows, backend=backend, chunk_size=4)
    if not arrays_close(exact, measured, atol=0.02):
        pytest.fail("Numerical results differ.")


def test_vjp_matches_jacobian_and_bounds_queued_jobs():
    class Counting:
        name = "counting"
        capabilities = BackendCapabilities(native_expectations=True)

        def __init__(self):
            self.batch_sizes = []

        def expectations_batch(self, circuits, observables, *, options):
            self.batch_sizes.append(len(circuits))
            return expectations_batch(circuits, observables)

    circuit = Circuit(2).h(0).ry(Parameter("x").sin() * Parameter("w"), 1)
    circuit = circuit.crx(Parameter("x") ** 2, 0, 1).rz(Parameter("frozen"), 0)
    rows = [{"x": x, "w": 0.73, "frozen": -0.23} for x in [0.17, 0.41, -0.63]]
    obs = (PauliString("XY"), PauliString("ZZ"), PauliString("YZ"))
    cotangent = np.random.default_rng(7).normal(size=(3, 3))
    jac = parameter_shift_jacobian(circuit, obs, rows)
    backend = Counting()
    vjp = parameter_shift_vjp(circuit, obs, rows, cotangent, backend=backend, chunk_size=5)
    if not arrays_close(vjp, np.einsum("bo,bop->bp", cotangent, jac), atol=1e-12):
        pytest.fail("Numerical results differ.")
    if not (max(backend.batch_sizes) <= 5 and len(backend.batch_sizes) > 1):
        pytest.fail("Unexpected result.")
    selected = ("w", "x")
    restricted = parameter_shift_vjp(circuit, obs, rows, cotangent, parameters=selected)
    if not arrays_close(restricted, vjp[:, [circuit.parameters.index(p) for p in selected]]):
        pytest.fail("Numerical results differ.")
    zero = parameter_shift_vjp(circuit, obs, rows, cotangent, parameters=())
    if zero.shape != (3, 0):
        pytest.fail("Unexpected result.")
    with pytest.raises(ValidationError, match="Cotangents"):
        parameter_shift_vjp(circuit, obs, rows, np.zeros((1, 3)))
    with pytest.raises(ValidationError, match="unique"):
        parameter_shift_vjp(circuit, obs, rows, cotangent, parameters=("w", "w"))


def test_shot_layer_trains_quantum_and_classical_weights_together():
    torch = pytest.importorskip("torch")
    from openqml.interfaces.torch import QuantumLayer

    torch.manual_seed(31)
    layer = QuantumLayer.hardware_efficient(2, 1, backend=ShotBackend(shots=512, seed=7))
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), layer, torch.nn.Linear(2, 1))
    x = torch.rand(8, 2)
    target = x[:, :1] - 0.4 * x[:, 1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    losses = []
    for _ in range(35):
        optimizer.zero_grad()
        loss = (model(x) - target).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    if not (losses[-1] < losses[0] * 0.3):
        pytest.fail("Unexpected result.")
    if not (layer.weights.grad is not None and torch.isfinite(layer.weights.grad).all()):
        pytest.fail("Unexpected result.")
    if not (all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())):
        pytest.fail("Unexpected result.")


def test_covariance_retains_small_fluctuations_next_to_large_pauli_mean():
    import openqml as oq

    fluctuation = oq.PauliString("IZ")
    shifted = oq.Hamiltonian((oq.PauliString("ZI", 1e12), fluctuation))
    circuit = oq.Circuit(2).h(1)
    result = oq.estimate(circuit, (shifted, fluctuation), shots=200, seed=73)
    covariance = result.covariance[0]
    if covariance[0, 0] != pytest.approx(covariance[1, 1], rel=1e-12):
        pytest.fail("Unexpected result.")
    if not (covariance[0, 0] > 0):
        pytest.fail("Unexpected result.")
    huge = oq.estimate_adaptive(
        circuit, (oq.PauliString("ZI", 1e160),), shots=100, pilot_shots=10, seed=7
    )
    if huge.values[0, 0] != pytest.approx(1e160):
        pytest.fail("Unexpected result.")
    if huge.covariance[0, 0, 0] != 0:
        pytest.fail("Unexpected result.")
