"""CPU regressions for density evolution, Pauli propagation, and amplitude estimation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from openqml.errors import ValidationError
from openqml.ir.core import CircuitBuilder, Operation
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.ir.parameters import Parameter
from openqml.sim import amplitude, dense, density, pauli, pauli_prop, sparse_pauli

# ---------------------------------------------------------------------------
# Defect 1: density_matrix(backend="auto") preserves tensor context & autograd
# ---------------------------------------------------------------------------


def test_density_matrix_auto_preserves_torch_float32_like_context():
    th = Parameter("th")
    circuit = CircuitBuilder(1).ry(th, 0).build()
    like = torch.tensor(0.0, dtype=torch.float32)

    rho = density.density_matrix(circuit, {"th": torch.tensor(0.5)}, like=like)
    assert isinstance(rho, torch.Tensor)
    assert rho.dtype == torch.complex64
    assert rho.shape == (2, 2)

    expected = density.density_matrix(circuit, {"th": 0.5}, backend="numpy")
    assert np.allclose(rho.detach().cpu().numpy(), expected, atol=1e-6)


def test_density_matrix_auto_preserves_torch_autograd_with_and_without_like():
    th = Parameter("th")
    circuit = CircuitBuilder(1).ry(th, 0).build()

    t_with_like = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    rho = density.density_matrix(circuit, {"th": t_with_like}, like=t_with_like)
    assert isinstance(rho, torch.Tensor)
    assert rho.dtype == torch.complex128
    assert rho.requires_grad
    rho[0, 0].real.backward()
    # rho[0, 0] = cos^2(th / 2), derivative = -0.5 * sin(th)
    assert t_with_like.grad is not None
    assert float(t_with_like.grad) == pytest.approx(-0.5 * np.sin(0.5), abs=1e-12)

    t_no_like = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    rho2 = density.density_matrix(circuit, {"th": t_no_like})
    assert isinstance(rho2, torch.Tensor)
    assert rho2.dtype == torch.complex128
    assert rho2.requires_grad
    rho2[0, 0].real.backward()
    assert t_no_like.grad is not None
    assert float(t_no_like.grad) == pytest.approx(-0.5 * np.sin(0.5), abs=1e-12)


def test_density_matrix_auto_preserves_jax_when_available():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    th = Parameter("th")
    circuit = CircuitBuilder(1).ry(th, 0).build()
    val = jnp.asarray(0.5, dtype=jnp.float32)

    rho = density.density_matrix(circuit, {"th": val}, like=val)
    assert isinstance(rho, jax.Array)
    assert rho.dtype == jnp.complex64


# ---------------------------------------------------------------------------
# Defect 2: density_matrix validates circuit.global_phase finiteness
# ---------------------------------------------------------------------------


def test_density_matrix_validates_global_phase_domain_numpy_and_torch():
    th = Parameter("th")
    circuit = CircuitBuilder(1, global_phase=th.log()).h(0).build()

    with pytest.raises(ValidationError, match="finite real"):
        dense.statevector(circuit, {"th": -1.0})

    with pytest.raises(ValidationError, match="finite real"):
        density.density_matrix(circuit, {"th": -1.0}, backend="numpy")

    with pytest.raises(ValidationError, match="finite real"):
        density.density_matrix(circuit, {"th": -1.0})

    with pytest.raises(ValidationError, match="finite real"):
        density.density_matrix(
            circuit,
            {"th": torch.tensor(-1.0, dtype=torch.float64)},
            backend="torch",
        )

    # Valid domain succeeds and retains zero gradient for global-phase-only parameter
    t_ok = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    rho = density.density_matrix(circuit, {"th": t_ok}, backend="torch")
    assert rho.requires_grad
    rho[0, 0].real.backward()
    assert t_ok.grad is not None
    assert float(t_ok.grad) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Defect 3: PauliPropagationPlan.run validates bindings and global_phase
# ---------------------------------------------------------------------------


def test_pauli_prop_run_validates_bindings_and_global_phase():
    th = Parameter("th")
    circuit = CircuitBuilder(1, global_phase=th.log()).rx(th, 0).build()
    plan = pauli_prop.PauliPropagationPlan(circuit, "Z", tau=0.0, w_max=None)

    # Singular global_phase domain error
    with pytest.raises(ValidationError):
        plan.run({"th": -1.0})

    # Unknown / typo parameter key
    with pytest.raises(ValidationError):
        plan.run({"th": 0.5, "typo_param": 999.0})

    # Missing required parameter
    with pytest.raises(ValidationError):
        plan.run({})
    with pytest.raises(ValidationError):
        plan.run(None)

    # Non-mapping bindings
    with pytest.raises(ValidationError):
        plan.run("not_a_mapping")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        plan.run([("th", 0.5)])  # type: ignore[arg-type]

    # Non-scalar, bool, complex, or non-finite values
    for bad_val in (
        True,
        False,
        np.bool_(True),
        1.0 + 0.0j,
        float("nan"),
        float("inf"),
        np.array([0.5, 0.6]),
    ):
        with pytest.raises(ValidationError):
            plan.run({"th": bad_val})  # type: ignore[dict-item]

    # Valid scalar and 0-d numpy scalar succeed
    res_float = plan.run({"th": 0.5})
    res_0d = plan.run({"th": np.array(0.5)})
    assert res_float.expectation == pytest.approx(np.cos(0.5), abs=1e-12)
    assert res_0d.expectation == pytest.approx(np.cos(0.5), abs=1e-12)


# ---------------------------------------------------------------------------
# Defect 4: walsh_pauli_z_decompose validates dtype, ndim, finiteness, and tol
# ---------------------------------------------------------------------------


def test_walsh_pauli_z_decompose_input_validation():
    # Non-finite entries
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array([1.0, float("nan"), 0.0, 0.0]))
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array([1.0, float("inf"), 0.0, 0.0]))

    # Complex / bool / non-real dtypes
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array([1.0 + 2.0j, 0.0, 0.0, 0.0]))
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array([True, False, True, False]))

    # Non-1D arrays (2D must not be silently reshaped)
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array(1.0))

    # Non-power-of-2 or empty length
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValidationError):
        sparse_pauli.walsh_pauli_z_decompose(np.array([], dtype=np.float64))

    # Invalid tol
    for bad_tol in (True, False, float("nan"), float("inf"), -1e-6):
        with pytest.raises(ValidationError):
            sparse_pauli.walsh_pauli_z_decompose(np.array([1.0, 2.0, 3.0, 4.0]), tol=bad_tol)

    # Valid call works identically
    ok = sparse_pauli.walsh_pauli_z_decompose(np.array([1.0, 2.0, 3.0, 4.0]), tol=0.0)
    assert ok["num_qubits"] == 2
    assert ok["reconstruction_error"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Defect 5: PauliPlan._prepare_bindings order-independent int/float Torch prototype
# ---------------------------------------------------------------------------


def test_pauli_plan_evaluate_torch_int_and_float_order_independent():
    a, b_p = Parameter("a"), Parameter("b")
    circuit = CircuitBuilder(2).rx(a, 0).ry(b_p, 1).build()
    plan = pauli.PauliPlan(circuit, [PauliString("ZZ")])

    r_float_first = plan.evaluate(
        {"a": torch.tensor(0.5, dtype=torch.float64), "b": torch.tensor(1, dtype=torch.int64)},
        backend="torch",
    )
    r_int_first = plan.evaluate(
        {"b": torch.tensor(1, dtype=torch.int64), "a": torch.tensor(0.5, dtype=torch.float64)},
        backend="torch",
    )
    assert r_float_first.dtype == torch.float64
    assert r_int_first.dtype == torch.float64
    assert torch.allclose(r_float_first, r_int_first, atol=1e-12)

    # All-integer Torch bindings synthesize a float64 prototype on the same device
    r_all_int = plan.evaluate(
        {"a": torch.tensor(1, dtype=torch.int64), "b": torch.tensor(2, dtype=torch.int64)},
        backend="torch",
    )
    expected = plan.evaluate({"a": 1.0, "b": 2.0}, backend="numpy")
    assert r_all_int.dtype == torch.float64
    assert np.allclose(r_all_int.detach().cpu().numpy(), expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Defect 6: SparsePauliPlan.evaluate records peak_terms before mid-loop trim
# ---------------------------------------------------------------------------


def test_sparse_pauli_plan_peak_terms_recorded_before_mid_loop_trim():
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q_mat, r_mat = np.linalg.qr(mat)
    u2 = q_mat @ np.diag(np.diag(r_mat) / np.abs(np.diag(r_mat)))
    circuit = CircuitBuilder(2).unitary(u2, 0, 1).build()

    # ZZ is traceless; include a nonzero identity term instead of relying on roundoff.
    observable = Hamiltonian((PauliString("II"), PauliString("ZZ")))
    res_exact = sparse_pauli.SparsePauliPlan(
        circuit, [observable], max_terms=100, max_error=0.0
    ).evaluate()
    res_trim = sparse_pauli.SparsePauliPlan(
        circuit, [observable], max_terms=2, max_error=100.0
    ).evaluate()

    assert res_exact.peak_terms == (16,)
    assert res_trim.peak_terms == (16,)
    assert res_trim.discarded_terms == (14,)
    assert abs(res_exact.values[0] - res_trim.values[0]) <= res_trim.error_bounds[0] + 1e-14


# ---------------------------------------------------------------------------
# Defect 7: AmplitudeEstimationPlan validates powers as ordered iterable
# ---------------------------------------------------------------------------


def test_amplitude_estimation_plan_rejects_unordered_or_non_iterable_powers():
    for bad_powers in (5, {0, 1, 2}, frozenset({0, 1}), {0: "a", 1: "b"}, "012", b"012"):
        with pytest.raises(ValidationError, match="ordered iterable"):
            amplitude.AmplitudeEstimationPlan(powers=bad_powers, shots=16)

    plan = amplitude.AmplitudeEstimationPlan(powers=[0, 1, 2], shots=16)
    assert plan.powers == (0, 1, 2)


# ---------------------------------------------------------------------------
# Defect 8: channel_kraus validates op.name in CHANNEL_GATES | {"reset"}
# ---------------------------------------------------------------------------


def test_channel_kraus_rejects_non_channel_operations():
    with pytest.raises(ValidationError, match="has no Kraus channel representation"):
        density.channel_kraus(Operation("h", (0,)))

    rx_op = CircuitBuilder(1).rx(0.5, 0).build().operations[0]
    with pytest.raises(ValidationError, match="has no Kraus channel representation"):
        density.channel_kraus(rx_op)

    # Valid channel and reset operations continue to work
    reset_ops = density.channel_kraus(Operation("reset", (0,)))
    assert len(reset_ops) == 2
    bf_op = CircuitBuilder(1).bit_flip(0.2, 0).build().operations[0]
    bf_kraus = density.channel_kraus(bf_op)
    assert len(bf_kraus) == 2
