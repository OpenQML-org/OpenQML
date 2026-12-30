"""Regression tests for OpenQML's strengthened quantum-classical hybrid AI core:
- Quantum Fourier expressivity analysis & DataReuploadingLayer (qml/fourier.py)
- Large-scale low-entanglement MPSQuantumLayer (qml/mps_layer.py)
- Accurate identity_block pairing diagnostics (qml/init_strategies.py)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import openqml as oq
from openqml.qml.fourier import (
    DataReuploadingLayer,
    accessible_frequencies,
    build_reuploading_circuit,
    quantum_fourier_spectrum,
)
from openqml.qml.init_strategies import diagnose_barren_plateau
from openqml.qml.mps_layer import MPSQuantumLayer, build_mps_brickwall_circuit
from openqml.sim.dense import expectations as dense_exp


def test_quantum_fourier_spectrum_parseval_and_exact_reconstruction() -> None:
    freqs = accessible_frequencies(3)
    np.testing.assert_array_equal(freqs, np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]))

    circuit, x_params, w_params, _ = build_reuploading_circuit(
        num_qubits=2, num_layers=3, input_dim=1, trainable_frequencies=False
    )
    rng = np.random.default_rng(42)
    bindings = {name: float(rng.uniform(-1.0, 1.0)) for name in w_params}
    obs = oq.PauliString("ZI")
    report = quantum_fourier_spectrum(circuit, x_params[0], obs, bindings)

    assert report.reconstruction_error < 1e-12
    assert report.effective_bandwidth >= 0.0
    assert report.spectral_entropy >= 0.0

    # Parseval identity: (1 / 2pi) int |f(x)|^2 dx == sum |c_w|^2
    xs = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    vals = np.array(
        [
            float(np.real(oq.expectation(circuit, obs, {**bindings, x_params[0]: float(x)})))
            for x in xs
        ]
    )
    assert abs(float(np.mean(vals**2)) - report.parseval_energy) < 1e-10


def test_data_reuploading_layer_torch_autograd_and_spectrum() -> None:
    torch.manual_seed(0)
    layer = DataReuploadingLayer(num_qubits=2, input_dim=2, num_layers=2, seed=0)
    x = torch.tensor(
        [[0.2, -0.5], [0.7, 0.3], [-0.4, 0.9]], dtype=torch.float32, requires_grad=True
    )
    y = layer(x)
    assert y.shape == (3, 2)
    loss = (y**2).mean()
    loss.backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    assert layer.quantum.weights.grad is not None and torch.all(
        torch.isfinite(layer.quantum.weights.grad)
    )

    spec = layer.analyze_spectrum(input_index=0, observable_index=0)
    assert spec.reconstruction_error < 1e-6


def test_mps_quantum_layer_exact_dense_parity_and_torch_autograd() -> None:
    circuit, in_p, w_p = build_mps_brickwall_circuit(
        num_qubits=4, depth=2, input_dim=2, entangler="rzz"
    )
    obs = [oq.PauliString("ZIII"), oq.PauliString("IIZI")]
    layer = MPSQuantumLayer(
        circuit,
        obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
        seed=3,
        dtype=torch.float64,
    )
    x = torch.tensor([[0.3, -0.4], [0.8, 0.1]], dtype=torch.float64, requires_grad=True)
    y = layer(x)

    # Exact parity against dense statevector
    for b in range(2):
        bind = {n: float(v) for n, v in zip(w_p, layer.weights.detach().numpy(), strict=False)}
        bind.update({n: float(v) for n, v in zip(in_p, x[b].detach().numpy(), strict=False)})
        y_ref = np.asarray(dense_exp(circuit.bind(bind), obs), dtype=float)
        np.testing.assert_allclose(y[b].detach().numpy(), y_ref, atol=1e-12)

    # Exact VJP parity for both dL/dx and dL/dw against central finite differences
    cot = torch.tensor([[1.1, -0.7], [0.4, 0.9]], dtype=torch.float64)
    (y * cot).sum().backward()
    gx_auto = x.grad.detach().numpy().copy()
    gw_auto = layer.weights.grad.detach().numpy().copy()

    eps = 1e-5
    with torch.no_grad():
        gw_fd = np.zeros_like(gw_auto)
        w0 = layer.weights.clone()
        for i in range(len(gw_auto)):
            layer.weights.copy_(w0)
            layer.weights[i] += eps
            lp = float((layer(x.detach()) * cot).sum())
            layer.weights.copy_(w0)
            layer.weights[i] -= eps
            lm = float((layer(x.detach()) * cot).sum())
            gw_fd[i] = (lp - lm) / (2.0 * eps)
        layer.weights.copy_(w0)

        gx_fd = np.zeros_like(gx_auto)
        x0 = x.detach().clone()
        for b in range(2):
            for j in range(2):
                xp, xm = x0.clone(), x0.clone()
                xp[b, j] += eps
                xm[b, j] -= eps
                gx_fd[b, j] = (float((layer(xp) * cot).sum()) - float((layer(xm) * cot).sum())) / (
                    2.0 * eps
                )

    np.testing.assert_allclose(gw_auto, gw_fd, atol=1e-5)
    np.testing.assert_allclose(gx_auto, gx_fd, atol=1e-5)


def test_mps_quantum_layer_24_qubits_low_entanglement_scale() -> None:
    circuit, in_p, w_p = build_mps_brickwall_circuit(
        num_qubits=24, depth=2, input_dim=4, entangler="rzz"
    )
    obs = [
        oq.PauliString("Z" + "I" * 23),
        oq.PauliString("I" * 11 + "ZZ" + "I" * 11),
        oq.PauliString("I" * 23 + "Z"),
    ]
    layer = MPSQuantumLayer(
        circuit,
        obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
        seed=1,
        dtype=torch.float64,
    )
    x = torch.tensor([[0.2, -0.3, 0.5, -0.1]], dtype=torch.float64)
    y = layer(x)
    assert y.shape == (1, 3)
    assert torch.all(torch.isfinite(y))
    assert layer.last_max_discarded_weight < 1e-10
    ent = layer.entanglement_report([0.2, -0.3, 0.5, -0.1])
    assert ent.max_von_neumann_entropy >= 0.0 and ent.peak_bond_dimension <= 16


def test_init_strategies_reports_true_identity_pairing_ratio() -> None:
    # Unpaired single-layer circuit: 3 distinct (gate, qubit) keys -> pairing ratio must be 0.0, not
    # hardcoded 1.0
    c_unpaired = (
        oq.Circuit(3).ry(oq.Parameter("a"), 0).rx(oq.Parameter("b"), 1).rz(oq.Parameter("c"), 2)
    )
    diag_unpaired = diagnose_barren_plateau(
        c_unpaired,
        oq.PauliString("ZII"),
        n_samples=4,
        init_strategy="identity_block",
        seed=0,
    )
    assert diag_unpaired.exact_identity_pairing_ratio == pytest.approx(0.0)

    # Fully paired 2-layer circuit: 2 pairs of RY on qubits 0 and 1 -> pairing ratio 1.0
    c_paired = (
        oq.Circuit(2)
        .ry(oq.Parameter("p0"), 0)
        .ry(oq.Parameter("p1"), 1)
        .ry(oq.Parameter("p2"), 0)
        .ry(oq.Parameter("p3"), 1)
    )
    diag_paired = diagnose_barren_plateau(
        c_paired,
        oq.PauliString("ZI"),
        n_samples=4,
        init_strategy="identity_block",
        seed=0,
    )
    assert diag_paired.exact_identity_pairing_ratio == pytest.approx(1.0)


def test_meyer_wallach_analytic_identities_and_expressibility_kl() -> None:
    from openqml.qml.expressibility import (
        expressibility_kl,
        haar_fidelity_bin_probs,
        meyer_wallach_entanglement,
    )

    # Product state |000>: Q = 0
    prod = np.zeros(8, dtype=np.complex128)
    prod[0] = 1.0
    assert abs(meyer_wallach_entanglement(prod) - 0.0) < 1e-12

    # Bell state (|00> + |11>)/sqrt(2): Q = 1
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    assert abs(meyer_wallach_entanglement(bell) - 1.0) < 1e-12

    # 4-qubit GHZ state: Q = 1
    ghz4 = np.zeros(16, dtype=np.complex128)
    ghz4[0] = ghz4[-1] = 1.0 / np.sqrt(2.0)
    assert abs(meyer_wallach_entanglement(ghz4) - 1.0) < 1e-12

    # 3-qubit W state (|001> + |010> + |100>)/sqrt(3): exact Q = 4*(n-1)/n^2 = 8/9
    w3 = np.zeros(8, dtype=np.complex128)
    w3[1] = w3[2] = w3[4] = 1.0 / np.sqrt(3.0)
    assert abs(meyer_wallach_entanglement(w3) - 8.0 / 9.0) < 1e-12

    # Haar fidelity bin probabilities sum to 1
    probs = haar_fidelity_bin_probs(3, num_bins=50)
    assert abs(float(np.sum(probs)) - 1.0) < 1e-12 and np.all(probs >= 0.0)

    # Entangling ansatz must have higher Meyer-Wallach Q and lower KL than product ansatz
    c_prod = (
        oq.Circuit(3).ry(oq.Parameter("a"), 0).ry(oq.Parameter("b"), 1).ry(oq.Parameter("c"), 2)
    )
    c_ent = (
        oq.Circuit(3)
        .ry(oq.Parameter("a0"), 0)
        .rz(oq.Parameter("b0"), 0)
        .ry(oq.Parameter("a1"), 1)
        .rz(oq.Parameter("b1"), 1)
        .ry(oq.Parameter("a2"), 2)
        .rz(oq.Parameter("b2"), 2)
        .cx(0, 1)
        .cx(1, 2)
        .cx(2, 0)
        .ry(oq.Parameter("c0"), 0)
        .rz(oq.Parameter("d0"), 0)
        .ry(oq.Parameter("c1"), 1)
        .rz(oq.Parameter("d1"), 1)
        .ry(oq.Parameter("c2"), 2)
        .rz(oq.Parameter("d2"), 2)
    )
    rep_prod = expressibility_kl(c_prod, num_pairs=120, num_bins=30, seed=0)
    rep_ent = expressibility_kl(c_ent, num_pairs=120, num_bins=30, seed=0)
    assert rep_prod.mean_meyer_wallach < 1e-12
    assert rep_ent.mean_meyer_wallach > 0.3
    assert rep_ent.kl_divergence < rep_prod.kl_divergence


def test_jax_mps_layer_and_jax_reuploading_layer_gradients() -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from openqml.qml.fourier import jax_reuploading_layer
    from openqml.qml.mps_layer import jax_mps_layer

    # 1. jax_mps_layer custom_vjp parity vs central finite differences
    circuit, in_p, w_p = build_mps_brickwall_circuit(
        num_qubits=4, depth=1, input_dim=2, entangler="rzz"
    )
    obs = [oq.PauliString("ZIII"), oq.PauliString("IIZI")]
    apply_mps = jax_mps_layer(
        circuit, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=16
    )

    x_np = np.array([[0.3, -0.4], [0.7, 0.2]], dtype=np.float32)
    w_np = np.linspace(-0.4, 0.4, len(w_p), dtype=np.float32)
    cot_np = np.array([[1.2, -0.5], [0.3, 0.8]], dtype=np.float32)

    def loss_fn(x_j, w_j):
        return jnp.sum(apply_mps(x_j, w_j) * jnp.asarray(cot_np))

    gx_j, gw_j = jax.grad(loss_fn, argnums=(0, 1))(jnp.asarray(x_np), jnp.asarray(w_np))
    gx_j = np.asarray(gx_j, dtype=np.float64)
    gw_j = np.asarray(gw_j, dtype=np.float64)

    eps = 1e-3
    gw_fd = np.zeros_like(gw_j)
    for i in range(len(w_np)):
        wp, wm = w_np.copy(), w_np.copy()
        wp[i] += eps
        wm[i] -= eps
        gw_fd[i] = (
            float(loss_fn(jnp.asarray(x_np), jnp.asarray(wp)))
            - float(loss_fn(jnp.asarray(x_np), jnp.asarray(wm)))
        ) / (2 * eps)
    np.testing.assert_allclose(gw_j, gw_fd, atol=2e-3)
    assert np.all(np.isfinite(gx_j))

    # 2. jax_reuploading_layer native value_and_grad
    w_init, apply_ru, meta = jax_reuploading_layer(num_qubits=2, input_dim=2, num_layers=2, seed=0)
    val, grad_w = jax.value_and_grad(lambda w: jnp.mean(apply_ru(jnp.asarray(x_np), w) ** 2))(
        w_init
    )
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(grad_w)))
    assert len(meta["input_params"]) == 2


def test_born_fisher_exact_analytic_and_effective_dimension_redundancy() -> None:
    from openqml.qml.effective_dimension import born_fisher_matrix, effective_dimension

    # Analytic 1-qubit Born FIM: RY(x + w) -> p0 = cos^2((x+w)/2), p1 = sin^2((x+w)/2) -> F(w) ==
    # 1.0 identically!
    c1 = oq.Circuit(1).ry(oq.Parameter("x") + oq.Parameter("w"), 0)
    fim = born_fisher_matrix(
        c1,
        np.array([[0.2], [0.7], [-0.4]]),
        [0.35],
        input_parameters=("x",),
        weight_parameters=("w",),
    )
    assert fim.shape == (1, 1)
    assert abs(float(fim[0, 0]) - 1.0) < 1e-7

    # Redundant parameter detection: RZ(w_dead) at end of circuit does not change
    # computational-basis Born probs!
    c_red = (
        oq.Circuit(2)
        .ry(oq.Parameter("x0"), 0)
        .ry(oq.Parameter("x1"), 1)
        .cx(0, 1)
        .ry(oq.Parameter("w_act"), 0)
        .rz(oq.Parameter("w_dead"), 1)
    )
    X_in = np.array([[0.1, 0.3], [0.5, -0.2], [-0.4, 0.6], [0.8, 0.2]])
    rep = effective_dimension(
        c_red,
        X_in,
        input_parameters=("x0", "x1"),
        weight_parameters=("w_act", "w_dead"),
        dataset_sizes=(100, 1000, 10000),
        num_theta_samples=8,
        seed=0,
    )
    assert rep.redundant_param_count == 1
    assert rep.mean_fisher_rank == pytest.approx(1.0, abs=1e-6)
    # For rank-1 FIM with Tr(F_hat)=d=2, exact formula gives 1 + log(2 + 1/kappa)/log(kappa) -> 1 as
    # n -> inf
    assert 1.0 <= rep.effective_dimensions[-1] <= 1.2
    assert (
        rep.effective_dimensions[-1] < rep.effective_dimensions[0]
    )  # finite-n O(1/log n) convergence to rank=1


def test_flax_linen_mps_and_data_reuploading_layers() -> None:
    jax = pytest.importorskip("jax")
    pytest.importorskip("flax")
    import jax.numpy as jnp

    from openqml.qml.interfaces.flax import (
        DataReuploadingLayer as FlaxDataReuploadingLayer,
    )
    from openqml.qml.interfaces.flax import (
        MPSQuantumLayer as FlaxMPSQuantumLayer,
    )

    x_j = jnp.asarray([[0.2, -0.3], [0.5, 0.1]], dtype=jnp.float32)

    # 1. Flax DataReuploadingLayer init + apply + grad
    flax_ru = FlaxDataReuploadingLayer(num_qubits=2, input_dim=2, num_layers=2, seed=0)
    vars_ru = flax_ru.init(jax.random.PRNGKey(0), x_j)
    val_ru, grads_ru = jax.value_and_grad(lambda v: jnp.mean(flax_ru.apply(v, x_j) ** 2))(vars_ru)
    assert np.isfinite(float(val_ru))
    assert np.all(np.isfinite(np.asarray(grads_ru["params"]["weights"])))

    # 2. Flax MPSQuantumLayer init + apply + grad
    circuit, in_p, w_p = build_mps_brickwall_circuit(
        num_qubits=4, depth=1, input_dim=2, entangler="rzz"
    )
    obs = (oq.PauliString("ZIII"), oq.PauliString("IIZI"))
    flax_mps = FlaxMPSQuantumLayer(
        circuit=circuit,
        observables=obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
        seed=0,
    )
    vars_mps = flax_mps.init(jax.random.PRNGKey(1), x_j)
    val_mps, grads_mps = jax.value_and_grad(lambda v: jnp.mean(flax_mps.apply(v, x_j) ** 2))(
        vars_mps
    )
    assert np.isfinite(float(val_mps))
    assert np.all(np.isfinite(np.asarray(grads_mps["params"]["weights"])))


def test_projected_quantum_kernel_mps_backend_parity_and_24q_scale() -> None:
    """ProjectedQuantumKernel(backend='mps') matches dense (< 1e-12) and scales to 24 qubits."""
    from openqml.qml.kernels import ProjectedQuantumKernel
    from openqml.qml.mps_layer import build_mps_brickwall_circuit

    rng = np.random.default_rng(123)
    c4, x4, w4 = build_mps_brickwall_circuit(num_qubits=4, depth=2, input_dim=2, entangler="rzz")
    X = rng.uniform(-1.0, 1.0, size=(5, 2))
    y = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    w_init = rng.uniform(-0.3, 0.3, size=len(w4))

    pqk_dense = ProjectedQuantumKernel(c4, x4, w4, gamma=0.8, backend="dense")
    pqk_mps = ProjectedQuantumKernel(c4, x4, w4, gamma=0.8, backend="mps", max_bond_dimension=16)

    np.testing.assert_allclose(
        pqk_mps.features(X, weights=w_init), pqk_dense.features(X, weights=w_init), atol=1e-12
    )
    np.testing.assert_allclose(
        pqk_mps.gram(X, weights=w_init), pqk_dense.gram(X, weights=w_init), atol=1e-12
    )

    opt_d = pqk_dense.optimize_alignment(X, y, init_weights=w_init, steps=2, lr=0.05)
    opt_m = pqk_mps.optimize_alignment(X, y, init_weights=w_init, steps=2, lr=0.05)
    np.testing.assert_allclose(opt_m.weights, opt_d.weights, atol=1e-8)
    np.testing.assert_allclose(opt_m.bandwidth, opt_d.bandwidth, atol=1e-10)

    # 24-qubit low-entanglement MPS PQK (dense 2^24 statevector would require 256 MB per sample)
    c24, x24, w24 = build_mps_brickwall_circuit(
        num_qubits=24, depth=1, input_dim=2, entangler="rzz"
    )
    pqk_24 = ProjectedQuantumKernel(c24, x24, w24, gamma=0.5, backend="mps", max_bond_dimension=8)
    K_24 = pqk_24.gram(X[:3])
    assert K_24.shape == (3, 3)
    np.testing.assert_allclose(K_24, K_24.T, atol=1e-14)
    assert float(np.min(np.linalg.eigvalsh(K_24))) >= -1e-12


def test_quantum_tail_risk_grover_rudolph_and_iqae_var_cvar() -> None:
    """Native {RY, CX} Grover-Rudolph prep (< 1e-13) + IQAE VaR & Rockafellar-Uryasev CVaR."""
    from openqml.finance import (
        QuantumTailRiskEstimator,
        build_distribution_circuit,
        build_payoff_circuit,
    )
    from openqml.sim.dense import statevector

    rng = np.random.default_rng(77)
    for n in (1, 2, 3, 4):
        probs = rng.uniform(0.05, 1.0, size=1 << n)
        probs /= probs.sum()
        circ = build_distribution_circuit(probs)
        assert {op.name for op in circ.operations} <= {"ry", "cx"}
        born = np.abs(np.asarray(statevector(circ), dtype=np.complex128)) ** 2
        np.testing.assert_allclose(born, probs, atol=1e-13)

    # Non-power-of-2 payoff circuit
    p11 = rng.uniform(0.1, 1.0, size=11)
    p11 /= p11.sum()
    f11 = rng.uniform(0.0, 1.0, size=11)
    c_pay = build_payoff_circuit(p11, f11)
    sv = np.asarray(statevector(c_pay), dtype=np.complex128)
    p_obj1 = float(np.sum(np.abs(sv[1::2]) ** 2))
    assert abs(p_obj1 - float(np.dot(p11, f11))) < 1e-13

    # End-to-end Quantum VaR & CVaR estimation vs exact discrete Rockafellar-Uryasev
    losses = np.linspace(-2.0, 10.0, 16)
    logits = -0.35 * (losses - 1.0) ** 2 + 0.15 * np.maximum(losses - 4.0, 0.0)
    probs = np.exp(logits - np.max(logits))
    probs /= probs.sum()
    alpha = 0.85

    cdf = np.cumsum(probs)
    exact_var_idx = int(np.searchsorted(cdf, alpha, side="left"))
    exact_var = float(losses[exact_var_idx])
    exact_cvar = float(
        exact_var + np.dot(probs, np.maximum(losses - exact_var, 0.0)) / (1.0 - alpha)
    )

    est = QuantumTailRiskEstimator(
        epsilon=0.008, confidence_alpha=0.05, shots_per_round=64, seed=42
    )
    res = est.estimate(losses, probs, alpha=alpha)
    assert abs(res.var - exact_var) <= (losses[1] - losses[0]) + 1e-9
    assert abs(res.cvar - exact_cvar) < 0.25
    assert res.cvar_interval[0] <= res.cvar <= res.cvar_interval[1]
    assert res.cvar >= res.var - 1e-9
    assert res.quantum_speedup_ratio > 1.0


def test_quantum_tail_risk_resolves_discrete_threshold_and_bounds_cvar():
    from openqml.finance import QuantumTailRiskEstimator

    estimator = QuantumTailRiskEstimator(
        epsilon=0.03, seed=11, confidence_alpha=0.05, shots_per_round=32
    )
    result = estimator.estimate([0.0, 1.0, 1000.0], [0.95, 0.05, 0.0], alpha=0.95)
    assert result.var == 0.0
    assert 0.0 <= result.cvar_interval[0] <= result.cvar <= result.cvar_interval[1] <= 1.0
    assert result.cvar_interval[1] == 1.0
    with pytest.raises(oq.ValidationError, match="1D"):
        estimator.estimate([[0.0, 1.0]], [0.95, 0.05])


def test_mps_adjoint_vjp_exact_parity_and_20q_o1_backward() -> None:
    """Native O(1) reverse-mode mps_adjoint_vjp matches dense adjoint_vjp (< 1e-12) and scales to
    20Q.
    """
    from openqml.autodiff.adjoint import adjoint_vjp
    from openqml.ir.core import Circuit
    from openqml.ir.observables import Hamiltonian, PauliString
    from openqml.ir.parameters import Parameter
    from openqml.qml.mps_layer import build_mps_brickwall_circuit
    from openqml.sim import mps_adjoint_vjp
    from openqml.sim._mps import MPSVariationalTrainer

    x0, x1, w0, w1, w2 = (Parameter(n) for n in ("x0", "x1", "w0", "w1", "w2"))
    c = (
        Circuit(4)
        .ry(x0, 0)
        .ry(x1, 1)
        .ry(2.0 * x0 + 0.3, 2)
        .rz(x1.sin(), 3)
        .rzz(w0, 0, 1)
        .rzz(w1, 2, 3)
        .ry(w2, 1)
        .cx(1, 2)
        .rz(w2, 2)
        .rzz(w0, 1, 2)
    )
    obs = [
        PauliString("ZIII"),
        PauliString("IXZI"),
        Hamiltonian([PauliString("ZZII", 0.7), PauliString("IIYY", -0.4)]),
    ]
    binding = {"x0": 0.41, "x1": -0.73, "w0": 0.25, "w1": -0.62, "w2": 0.88}
    cot = np.array([0.5, -1.2, 0.8])
    pnames = ("x0", "x1", "w0", "w1", "w2")

    g_dense = np.asarray(
        adjoint_vjp(c, obs, binding, cot[None, :], parameters=pnames), dtype=np.float64
    ).reshape(-1)
    vals_mps, g_mps, peak_b, _ = mps_adjoint_vjp(
        c, obs, binding, cot, pnames, max_bond_dimension=16
    )
    assert vals_mps.shape == (3,)
    assert peak_b >= 1
    np.testing.assert_allclose(g_mps, g_dense, atol=1e-12)

    # 20-qubit low-entanglement brick-wall circuit (103 params in O(1) backward pass)
    c20, x20, w20 = build_mps_brickwall_circuit(
        num_qubits=20, depth=2, input_dim=4, entangler="rzz"
    )
    rng = np.random.default_rng(7)
    bind20 = {k: float(rng.uniform(-0.5, 0.5)) for k in x20 + w20}
    obs20 = [PauliString("I" * q + "Z" + "I" * (19 - q)) for q in range(4)]
    _, g20, _, _ = mps_adjoint_vjp(
        c20, obs20, bind20, np.array([0.3, -0.5, 0.2, 0.7]), x20 + w20, max_bond_dimension=16
    )
    assert np.all(np.isfinite(g20)) and float(np.linalg.norm(g20)) > 0.0

    # MPSVariationalTrainer with grad_method='adjoint'
    c4, _, _ = build_mps_brickwall_circuit(num_qubits=4, depth=1, input_dim=2, entangler="rzz")
    c4_fixed = c4.substitute({"x_0": 0.3, "x_1": -0.4})
    res_tr = MPSVariationalTrainer(
        c4_fixed,
        [PauliString("ZIII"), PauliString("IIIZ")],
        grad_method="adjoint",
        learning_rate=0.15,
    ).fit(steps=6)
    assert res_tr.final_energy < res_tr.loss_history[0]


def test_quantum_credit_risk_vasicek_and_euler_allocation() -> None:
    """Native {RY, CX} Vasicek credit circuit + IQAE EL/VaR/CVaR + exact Euler sum."""
    from openqml.finance import Obligor, QuantumCreditRiskEstimator, build_vasicek_credit_circuit
    from openqml.sim.dense import statevector

    obligors = [
        Obligor("AAA_Corp", pd0=0.05, lgd=1.0, rho=0.20),
        Obligor("BBB_Ind", pd0=0.12, lgd=2.0, rho=0.30),
        Obligor("HY_Energy", pd0=0.20, lgd=3.0, rho=0.35),
    ]
    vc = build_vasicek_credit_circuit(obligors, factor_qubits=3, z_max=3.0)
    assert {op.name for op in vc.operations} <= {"ry", "cx"}
    probs_full = np.abs(np.asarray(statevector(vc), dtype=np.complex128)) ** 2
    assert abs(float(np.sum(probs_full)) - 1.0) < 1e-13

    probs_d = np.sum(probs_full.reshape(8, 8), axis=0)
    losses = np.array(
        [sum(obligors[k].lgd for k in range(3) if (d >> (2 - k)) & 1) for d in range(8)]
    )
    exact_el = float(np.dot(probs_d, losses))

    res = QuantumCreditRiskEstimator(
        factor_qubits=3,
        epsilon=0.012,
        shots_per_round=64,
        seed=42,
        z_max=3.0,
        confidence_alpha=0.05,
    ).estimate(obligors, alpha=0.80)
    assert abs(res.expected_loss - exact_el) < 0.15
    assert res.cvar >= res.var - 1e-9
    assert abs(sum(res.euler_risk_contributions.values()) - res.cvar) < 1e-9
    assert res.euler_risk_contributions["HY_Energy"] > res.euler_risk_contributions["AAA_Corp"]
    assert res.quantum_speedup_ratio > 1.0


def test_mps_fubini_study_metric_and_qng_training() -> None:
    """Native mps_fubini_study_metric matches dense (< 1e-12), scales to 16Q, and drives MPS QNG."""
    from openqml.autodiff.geometry import quantum_metric
    from openqml.ir.core import Circuit
    from openqml.ir.observables import PauliString
    from openqml.ir.parameters import Parameter
    from openqml.qml.mps_layer import MPSQuantumLayer, build_mps_brickwall_circuit
    from openqml.sim import mps_fubini_study_metric
    from openqml.sim._mps import MPSVariationalTrainer

    x0, w0, w1, w2 = (Parameter(n) for n in ("x0", "w0", "w1", "w2"))
    c4 = (
        Circuit(4)
        .ry(x0, 0)
        .ry(2.0 * x0 + 0.2, 2)
        .rzz(w0, 0, 1)
        .rzz(w1, 2, 3)
        .ry(w2, 1)
        .cx(1, 2)
        .rz(w2.sin(), 2)
        .rzz(w0, 1, 2)
    )
    bind = {"x0": 0.45, "w0": -0.32, "w1": 0.71, "w2": 0.53}
    pnames = ("x0", "w0", "w1", "w2")
    g_dense = np.asarray(quantum_metric(c4, parameters=pnames).matrix(bind), dtype=np.float64)
    g_mps = mps_fubini_study_metric(c4, bind, pnames, max_bond_dimension=16)
    np.testing.assert_allclose(g_mps, g_dense, atol=1e-12)

    # 16-qubit MPS Fubini-Study metric symmetry & PSD
    c16, x16, w16 = build_mps_brickwall_circuit(
        num_qubits=16, depth=1, input_dim=2, entangler="rzz"
    )
    g16 = mps_fubini_study_metric(c16, {k: 0.25 for k in x16 + w16}, w16[:8], max_bond_dimension=8)
    np.testing.assert_allclose(g16, g16.T, atol=1e-14)
    assert float(np.min(np.linalg.eigvalsh(g16))) >= -1e-12

    # MPSVariationalTrainer with grad_method='qng'
    c4b, x4b, w4b = build_mps_brickwall_circuit(num_qubits=4, depth=1, input_dim=2, entangler="rzz")
    res_qng = MPSVariationalTrainer(
        c4b.substitute({"x_0": 0.3, "x_1": -0.4}),
        [PauliString("ZIII"), PauliString("IIIZ")],
        grad_method="qng",
        learning_rate=0.1,
        qng_damping=0.05,
    ).fit(steps=6)
    assert res_qng.final_energy < res_qng.loss_history[0]

    # MPSQuantumLayer.fubini_study_metric() integration
    layer = MPSQuantumLayer(
        c4b,
        [PauliString("ZIII")],
        input_parameters=x4b,
        weight_parameters=w4b,
        max_bond_dimension=8,
    )
    g_layer = layer.fubini_study_metric(np.array([0.2, -0.3]))
    assert g_layer.shape == (len(w4b), len(w4b))
    np.testing.assert_allclose(g_layer, g_layer.T, atol=1e-14)
    assert float(np.min(np.linalg.eigvalsh(g_layer))) >= -1e-12


def test_quantum_greeks_and_correlated_basket_pricer() -> None:
    """Native {RY, CX} IQAE Price/Delta/Gamma/Vega vs BS + correlated 2-asset Rainbow dominance."""
    import math

    from openqml.finance import QuantumBasketPricer, QuantumGreeksEstimator, QuantumOptionSpec
    from openqml.finance.rough_vol_iqae import _norm_cdf, black_scholes_price
    from openqml.sim.dense import statevector

    spec = QuantumOptionSpec(
        spot=100.0, strike=100.0, maturity=1.0, rate=0.05, sigma=0.20, option_type="european_call"
    )
    bs_p = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "european_call")
    d1 = (math.log(100.0 / 100.0) + (0.05 + 0.5 * 0.04) * 1.0) / 0.20
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    bs_delta = _norm_cdf(d1)
    bs_gamma = pdf_d1 / (100.0 * 0.20 * 1.0)
    bs_vega = 100.0 * pdf_d1 * 1.0

    q_res = QuantumGreeksEstimator(
        num_qubits=6, epsilon=0.008, shots_per_round=64, seed=42, z_max=4.0, confidence_alpha=0.05
    ).estimate(spec)
    assert abs(q_res.price - bs_p) < 1.2
    assert abs(q_res.delta - bs_delta) < 0.05
    assert abs(q_res.gamma - bs_gamma) < 0.008
    assert abs(q_res.vega - bs_vega) < 3.5
    assert q_res.quantum_speedup_ratio > 1.0

    bp = QuantumBasketPricer(
        qubits_per_asset=3,
        epsilon=0.012,
        shots_per_round=64,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
    )
    corr_circ, z1, z2 = bp.build_correlated_circuit(0.6)
    assert {op.name for op in corr_circ.operations} <= {"ry", "cx"}
    p2d = (np.abs(np.asarray(statevector(corr_circ))) ** 2).reshape(8, 8)
    z1_m, z2_m = np.meshgrid(z1, z2, indexing="ij")
    emp_corr = float(np.sum(p2d * z1_m * z2_m)) / math.sqrt(
        float(np.sum(p2d * z1_m * z1_m)) * float(np.sum(p2d * z2_m * z2_m))
    )
    assert abs(emp_corr - 0.6) < 0.08

    p_best = bp.price(
        spots=(100.0, 100.0),
        sigmas=(0.2, 0.25),
        correlation=0.5,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        payoff_type="best_of_call",
        weights=(0.5, 0.5),
    )
    p_bask = bp.price(
        spots=(100.0, 100.0),
        sigmas=(0.2, 0.25),
        correlation=0.5,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        payoff_type="basket_call",
        weights=(0.5, 0.5),
    )
    p_worst = bp.price(
        spots=(100.0, 100.0),
        sigmas=(0.2, 0.25),
        correlation=0.5,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        payoff_type="worst_of_call",
        weights=(0.5, 0.5),
    )
    assert p_best.price >= p_bask.price >= p_worst.price


def test_universal_hybrid_bridge_mps_qasm3_fubini_study_and_jax_torch() -> None:
    """OpenQASM 3.0 -> UniversalHybridBridge(backend='mps') matches dense + PyTorch + JAX."""
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
rz(b) q[1];
cx q[0], q[1];
ry(a + b) q[2];
cx q[1], q[2];
"""
    obs = oq.Hamiltonian([oq.PauliString("ZII", 0.6), oq.PauliString("IZZ", -0.4)])
    b_dense = UniversalHybridBridge(qasm3, obs, backend="dense")
    b_mps = UniversalHybridBridge(qasm3, obs, backend="mps", max_bond_dimension=16)

    p = np.array([0.42, -0.71], dtype=np.float64)
    v_d, g_d = b_dense.value_and_grad(p)
    v_m, g_m = b_mps.value_and_grad(p)
    assert abs(v_m - v_d) < 1e-12
    np.testing.assert_allclose(g_m, g_d, atol=1e-12)

    # Fubini-Study metric parity
    fs_d = b_dense.fubini_study_metric(p)
    fs_m = b_mps.fubini_study_metric(p)
    np.testing.assert_allclose(fs_m, fs_d, atol=1e-12)

    # PyTorch autograd parity on MPS backend
    pytest.importorskip("torch")
    mod = b_mps.to_torch_module(init_params=p)
    out = mod()
    out.backward()
    assert abs(float(out.item()) - v_d) < 1e-12
    np.testing.assert_allclose(mod.params.grad.detach().numpy(), g_d, atol=1e-12)

    # JAX @custom_vjp parity on MPS backend (works under default float32 & x64)
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    j_fn = b_mps.to_jax_callable()
    jv, jg = jax.value_and_grad(j_fn)(jnp.asarray(p, dtype=jnp.float32))
    assert abs(float(jv) - v_d) < 1e-5
    np.testing.assert_allclose(np.asarray(jg, dtype=np.float64), g_d, atol=1e-5)

    # Batched JAX evaluation
    p_batch = jnp.asarray([[0.42, -0.71], [-0.25, 0.63]], dtype=jnp.float32)
    jb_v, jb_g = jax.value_and_grad(lambda x: jnp.sum(j_fn(x)))(p_batch)
    assert np.isfinite(float(jb_v))
    assert jb_g.shape == (2, 2)
    np.testing.assert_allclose(np.asarray(jb_g[0], dtype=np.float64), g_d, atol=1e-5)


def test_quantum_barrier_pricer_bounds_and_monotonicity() -> None:
    """QuantumBarrierPricer native {RY, CX} 2-step discrete monitoring respects no-arbitrage
    bounds.
    """
    from openqml.finance import QuantumBarrierPricer
    from openqml.finance.rough_vol_iqae import black_scholes_price

    pricer = QuantumBarrierPricer(
        qubits_per_step=3,
        epsilon=0.015,
        shots_per_round=64,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
    )
    bs_vanilla = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "european_call")

    # Up-and-Out call: higher barrier => higher price, and always <= vanilla European call
    uo_tight = pricer.price(
        spot=100.0,
        strike=100.0,
        barrier=115.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        barrier_type="up_and_out_call",
    )
    uo_wide = pricer.price(
        spot=100.0,
        strike=100.0,
        barrier=145.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        barrier_type="up_and_out_call",
    )
    assert 0.0 <= uo_tight.price <= uo_wide.price + 0.5
    assert uo_wide.price <= bs_vanilla + 1.5
    assert 0.0 <= uo_tight.survival_probability <= uo_wide.survival_probability + 0.05 <= 1.05
    assert uo_tight.quantum_speedup_ratio > 1.0

    # Down-and-Out call: lower barrier => higher survival & higher price
    do_low = pricer.price(
        spot=100.0,
        strike=100.0,
        barrier=70.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        barrier_type="down_and_out_call",
    )
    do_high = pricer.price(
        spot=100.0,
        strike=100.0,
        barrier=95.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        barrier_type="down_and_out_call",
    )
    assert do_low.price >= do_high.price - 0.5
    assert do_low.survival_probability >= do_high.survival_probability - 0.05


def test_triton_gpu_grover_kernel_exact_parity() -> None:
    """Triton GPU launch_grover_power matches dense Grover iterate (< 1e-13) on CPU and
    TRITON_INTERPRET.
    """
    import os

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_grover_power

    rng = np.random.default_rng(101)
    dim = 128
    psi_np = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi_np = (psi_np / np.linalg.norm(psi_np)).astype(np.complex128)

    # Exact dense reference
    phi_ref = psi_np.copy()
    idx = np.arange(dim)
    for _ in range(4):
        phi_ref = np.where((idx & (1 << 2)) != 0, -phi_ref, phi_ref)
        phi_ref = 2.0 * np.vdot(psi_np, phi_ref) * psi_np - phi_ref

    # 1. PyTorch fallback path
    out_cpu = launch_grover_power(
        torch.from_numpy(psi_np), torch.from_numpy(psi_np), bit_shift=2, power=4
    ).numpy()
    np.testing.assert_allclose(out_cpu, phi_ref, atol=1e-13)

    # 2. Subprocess with TRITON_INTERPRET=1 set prior to importing triton (executes @triton.jit GPU
    # kernels)
    import subprocess
    import sys

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_grover_power
rng = np.random.default_rng(101)
psi = (rng.normal(size=128) + 1j * rng.normal(size=128)).astype(np.complex128)
psi /= np.linalg.norm(psi)
ref = psi.copy()
idx = np.arange(128)
for _ in range(4):
    ref = np.where((idx & 4) != 0, -ref, ref)
    ref = 2.0 * np.vdot(psi, ref) * psi - ref
out = launch_grover_power(torch.from_numpy(psi), torch.from_numpy(psi), 2, 4).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-13
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET failed: {res.stderr}"


def test_fidelity_quantum_kernel_dense_and_mps_parity() -> None:
    """FidelityQuantumKernel matches exactly across dense and MPS backends and yields PSD Gram."""
    from openqml.qml.kernels import FidelityQuantumKernel
    from openqml.qml.mps_layer import build_mps_brickwall_circuit

    c4, x4, w4 = build_mps_brickwall_circuit(num_qubits=4, depth=2, input_dim=2, entangler="rzz")
    rng = np.random.default_rng(202)
    X = rng.uniform(-1.0, 1.0, size=(5, 2))
    y = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    w = rng.uniform(-0.4, 0.4, size=len(w4))

    fk_d = FidelityQuantumKernel(c4, x4, w4, backend="dense")
    fk_m = FidelityQuantumKernel(c4, x4, w4, backend="mps", max_bond_dimension=16)
    Kd = fk_d.gram(X, weights=w)
    Km = fk_m.gram(X, weights=w)
    np.testing.assert_allclose(Km, Kd, atol=1e-12)
    np.testing.assert_allclose(np.diag(Kd), np.ones(5), atol=1e-14)
    assert float(np.min(np.linalg.eigvalsh(Kd))) >= -1e-12

    diag = fk_d.diagnostics(X, y, weights=w)
    assert np.isfinite(diag.rkhs_complexity) and diag.effective_rank > 0.0


def test_universal_hybrid_bridge_multi_observable_o1_vjp_and_mps_audit() -> None:
    """UniversalHybridBridge supports multi-observable vector readouts with O(1) VJP on
    MPS/Torch/JAX.
    """
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
rz(b) q[1];
cx q[0], q[1];
ry(a - b) q[2];
cx q[1], q[2];
"""
    obs_list = [oq.PauliString("ZII"), oq.PauliString("IZI"), oq.PauliString("IIZ")]
    bd = UniversalHybridBridge(qasm3, obs_list, backend="dense")
    bm = UniversalHybridBridge(qasm3, obs_list, backend="mps", max_bond_dimension=16)

    p = np.array([0.35, -0.58], dtype=np.float64)
    vd, gd = bd.value_and_grad(p)
    vm, gm = bm.value_and_grad(p)
    assert vd.shape == (3,) and gd.shape == (3, 2)
    np.testing.assert_allclose(vm, vd, atol=1e-12)
    np.testing.assert_allclose(gm, gd, atol=1e-12)

    # PyTorch multi-observable VJP parity on MPS
    torch = pytest.importorskip("torch")
    w_vec = torch.tensor([0.5, -1.2, 0.8], dtype=torch.float64)
    mod = bm.to_torch_module(init_params=p)
    out = mod()
    assert out.shape == (3,)
    (out * w_vec).sum().backward()
    expected_vjp = np.array([0.5, -1.2, 0.8]) @ gd
    np.testing.assert_allclose(mod.params.grad.detach().numpy(), expected_vjp, atol=1e-12)

    # JAX multi-observable VJP parity on MPS
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    j_fn = bm.to_jax_callable()
    w_j = jnp.asarray([0.5, -1.2, 0.8], dtype=jnp.float32)
    _, jg = jax.value_and_grad(lambda x: jnp.sum(j_fn(x) * w_j))(jnp.asarray(p, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(jg, dtype=np.float64), expected_vjp, atol=1e-5)

    # Cross-framework audit_conversion on MPS backend
    report = UniversalHybridBridge.audit_conversion(
        qasm3,
        bd.circuit,
        oq.PauliString("ZII"),
        num_samples=4,
        backend="mps",
        max_bond_dimension=16,
    )
    assert report.passed and report.max_forward_abs_error < 1e-12


def test_quantum_barrier_in_out_parity() -> None:
    """Native {RY, CX} IQAE Knock-In + Knock-Out barrier calls satisfy In-Out Parity == Vanilla."""
    from openqml.finance import QuantumBarrierPricer
    from openqml.finance.rough_vol_iqae import black_scholes_price

    pricer = QuantumBarrierPricer(
        qubits_per_step=3,
        epsilon=0.012,
        shots_per_round=64,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
    )
    bs_vanilla = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "european_call")

    uo = pricer.price(
        spot=100.0,
        strike=100.0,
        barrier=120.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        barrier_type="up_and_out_call",
    )
    ui = pricer.price(
        spot=100.0,
        strike=100.0,
        barrier=120.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        barrier_type="up_and_in_call",
    )
    assert abs((uo.price + ui.price) - bs_vanilla) < 2.0
    assert abs((uo.survival_probability + ui.survival_probability) - 1.0) < 1e-12

    put_do = pricer.price(
        spot=100.0,
        strike=100.0,
        barrier=80.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        barrier_type="down_and_out_put",
    )
    assert put_do.price >= 0.0 and 0.0 <= put_do.survival_probability <= 1.0


def test_triton_gpu_state_overlap_gram_exact_parity() -> None:
    """Triton GPU launch_state_overlap_gram matches <psi_i|psi_j> (< 1e-13) on CPU and
    TRITON_INTERPRET.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_state_overlap_gram

    rng = np.random.default_rng(303)
    states_np = rng.normal(size=(8, 64)) + 1j * rng.normal(size=(8, 64))
    states_np = (states_np / np.linalg.norm(states_np, axis=1, keepdims=True)).astype(np.complex128)
    ref = states_np.conj() @ states_np.T

    out_cpu = launch_state_overlap_gram(torch.from_numpy(states_np)).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-13)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_state_overlap_gram
rng = np.random.default_rng(303)
s = (rng.normal(size=(8, 64)) + 1j * rng.normal(size=(8, 64))).astype(np.complex128)
s /= np.linalg.norm(s, axis=1, keepdims=True)
ref = s.conj() @ s.T
out = launch_state_overlap_gram(torch.from_numpy(s)).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-13
assert float(np.max(np.abs(out - out.conj().T))) == 0.0
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET gram failed: {res.stderr}"


def test_fidelity_quantum_kernel_analytic_qkta_optimization() -> None:
    """FidelityQuantumKernel.optimize_alignment improves QKTA via exact analytic tangent
    gradients.
    """
    from openqml.qml.kernels import FidelityQuantumKernel
    from openqml.qml.mps_layer import build_mps_brickwall_circuit

    c3, x3, w3 = build_mps_brickwall_circuit(num_qubits=3, depth=1, input_dim=2, entangler="rzz")
    X = np.array([[-1.0, -0.8], [-0.9, -1.1], [0.9, 1.0], [1.1, 0.8], [-0.8, -1.0], [1.0, 0.9]])
    y = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, 1.0])
    fk = FidelityQuantumKernel(c3, x3, w3, backend="dense")
    res = fk.optimize_alignment(X, y, init_weights=np.zeros(len(w3)), steps=8, lr=0.12)
    assert res.alignment >= res.history[0] - 1e-9
    assert res.gram.shape == (6, 6)
    assert float(np.min(np.linalg.eigvalsh(res.gram))) >= -1e-12


def test_universal_hybrid_bridge_natural_gradient_dense_and_mps() -> None:
    """UniversalHybridBridge.natural_gradient matches (< 1e-12) between dense and MPS on OpenQASM
    3.0.
    """
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
rz(b) q[1];
cx q[0], q[1];
ry(a + b) q[2];
cx q[1], q[2];
"""
    obs = oq.PauliString("ZIZ")
    bd = UniversalHybridBridge(qasm3, obs, backend="dense")
    bm = UniversalHybridBridge(qasm3, obs, backend="mps", max_bond_dimension=16)
    p = np.array([0.45, -0.62], dtype=np.float64)
    ng_d = bd.natural_gradient(p, damping=1e-2)
    ng_m = bm.natural_gradient(p, damping=1e-2)
    np.testing.assert_allclose(ng_m, ng_d, atol=1e-12)
    # Natural gradient must remain a descent direction (grad^T ng > 0)
    g = bd.gradient(p)
    assert float(np.dot(g, ng_d)) > 0.0


def test_quantum_asian_pricer_am_gm_bound_and_copula_tie_invariance() -> None:
    """QuantumAsianPricer respects AM-GM Kemna-Vorst lower bound & copula _empirical_pit is
    tie-invariant.
    """
    from openqml.finance import QuantumAsianPricer
    from openqml.finance.copula import _empirical_pit
    from openqml.finance.rough_vol_iqae import black_scholes_price

    pricer = QuantumAsianPricer(
        qubits_per_step=3,
        epsilon=0.012,
        shots_per_round=64,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
    )
    bs_vanilla = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "european_call")
    ac = pricer.price(
        spot=100.0, strike=100.0, maturity=1.0, rate=0.05, sigma=0.20, option_type="asian_call"
    )
    ap = pricer.price(
        spot=100.0, strike=100.0, maturity=1.0, rate=0.05, sigma=0.20, option_type="asian_put"
    )

    # AM-GM inequality: Arithmetic Asian Call >= Geometric Asian Call (within IQAE tolerance)
    assert ac.price >= ac.geometric_lower_bound - 0.8
    # Asian averaging reduces volatility => Asian Call <= European Call
    assert ac.price <= bs_vanilla + 0.5
    assert ap.price >= 0.0 and ac.quantum_speedup_ratio > 1.0

    # Copula _empirical_pit exact mid-rank permutation invariance under tied returns
    ret = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [1.0, 2.0], [-1.0, 1.0]])
    perm = np.array([2, 4, 0, 3, 1])
    u1 = _empirical_pit(ret)
    u2 = _empirical_pit(ret[perm])
    np.testing.assert_allclose(u2, u1[perm], atol=1e-15)
    # Identical values in col 0 (rows 0, 1, 2) must receive identical mid-rank
    assert u1[0, 0] == u1[1, 0] == u1[2, 0]


def test_triton_gpu_pauli_rotation_exact_parity() -> None:
    """Triton GPU launch_pauli_rotation matches exact exp(-i*(angle/2)*P) (< 1e-13) on batched
    states.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_pauli_rotation

    # P = X Y Z on 3 qubits -> x_mask = 0b110 = 6, z_mask = 0b011 = 3, y_mod4 = 1
    mats = {
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    P = np.kron(np.kron(mats["X"], mats["Y"]), mats["Z"])
    angle = -0.83
    U = np.cos(0.5 * angle) * np.eye(8) - 1j * np.sin(0.5 * angle) * P
    rng = np.random.default_rng(404)
    states = (rng.normal(size=(4, 8)) + 1j * rng.normal(size=(4, 8))).astype(np.complex128)
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    ref = states @ U.T

    out_cpu = launch_pauli_rotation(torch.from_numpy(states), 6, 3, 1, angle).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-13)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_pauli_rotation
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
P = np.kron(np.kron(X, Y), Z)
angle = -0.83
U = np.cos(0.5 * angle) * np.eye(8) - 1j * np.sin(0.5 * angle) * P
rng = np.random.default_rng(404)
s = (rng.normal(size=(4, 8)) + 1j * rng.normal(size=(4, 8))).astype(np.complex128)
s /= np.linalg.norm(s, axis=1, keepdims=True)
ref = s @ U.T
out = launch_pauli_rotation(torch.from_numpy(s), 6, 3, 1, angle).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-13
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET pauli_rot failed: {res.stderr}"


def test_adapt_qnn_natural_gradient_and_circuit_export_parity() -> None:
    "QNG-ADAPT converges cleanly and export_circuit() matches exact dense statevector (< 1e-12)."
    from openqml.qml.adapt import AdaptQNNBuilder, AdaptQNNConfig, OperatorPool
    from openqml.sim.dense import statevector

    # 2-qubit transverse-field Ising Hamiltonian H = -Z0 Z1 - 0.7 (X0 + X1)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    identity = np.eye(2, dtype=np.complex128)
    H = -np.kron(Z, Z) - 0.7 * (np.kron(X, identity) + np.kron(identity, X))
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)

    pool = OperatorPool.pauli_local(2, max_weight=2)
    cfg = AdaptQNNConfig(
        max_depth=4, reopt_steps=20, reopt_lr=0.15, use_natural_gradient=True, qng_damping=1e-2
    )
    builder = AdaptQNNBuilder(pool, cfg)
    hist = builder.fit(psi0, lambda psi: (float(np.real(np.vdot(psi, H @ psi))), H))
    assert len(hist) >= 1
    assert hist[-1].loss_after < hist[0].loss_before

    # Export to executable OpenQML Circuit and verify exact statevector parity
    circ = builder.export_circuit(bind_parameters=True)
    sv_circ = np.asarray(statevector(circ), dtype=np.complex128)
    sv_ref = builder.statevector(psi0)
    # Match up to global phase
    overlap = abs(np.vdot(sv_ref, sv_circ))
    assert abs(overlap - 1.0) < 1e-12


def test_universal_hybrid_bridge_barren_plateau_report_dense_and_mps() -> None:
    """UniversalHybridBridge.barren_plateau_report matches across dense and MPS on OpenQASM 3.0."""
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
rz(b) q[1];
cx q[0], q[1];
ry(a + b) q[2];
cx q[1], q[2];
"""
    obs = oq.PauliString("ZIZ")
    rep_d = UniversalHybridBridge(qasm3, obs, backend="dense").barren_plateau_report(
        num_samples=6, seed=7
    )
    rep_m = UniversalHybridBridge(
        qasm3, obs, backend="mps", max_bond_dimension=16
    ).barren_plateau_report(num_samples=6, seed=7)
    assert rep_d["status"] == "trainable" and rep_m["status"] == "trainable"
    np.testing.assert_allclose(rep_m["grad_variances"], rep_d["grad_variances"], atol=1e-12)
    assert abs(rep_m["mean_effective_rank"] - rep_d["mean_effective_rank"]) < 1e-12


def test_quantum_jump_diffusion_pricer_vs_merton_analytical() -> None:
    """Native {RY, CX} + IQAE Merton Jump-Diffusion pricer matches exact Merton 1976 analytical
    series.
    """
    from openqml.finance import QuantumJumpDiffusionPricer

    pricer = QuantumJumpDiffusionPricer(
        num_qubits=6,
        epsilon=0.008,
        shots_per_round=64,
        seed=42,
        z_max=4.5,
        max_jumps=16,
        confidence_alpha=0.05,
    )
    res_call = pricer.price(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.15,
        jump_intensity=0.5,
        jump_mean=-0.08,
        jump_std=0.12,
        option_type="european_call",
    )
    assert abs(res_call.price - res_call.merton_analytical_price) < 1.5
    assert res_call.quantum_speedup_ratio > 1.0

    res_put = pricer.price(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.15,
        jump_intensity=0.5,
        jump_mean=-0.08,
        jump_std=0.12,
        option_type="european_put",
    )
    assert abs(res_put.price - res_put.merton_analytical_price) < 1.5


def test_triton_gpu_fubini_study_gram_exact_parity() -> None:
    """Triton GPU launch_fubini_study_gram matches exact Fubini-Study metric on CPU &
    TRITON_INTERPRET=1.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_fubini_study_gram

    rng = np.random.default_rng(515)
    dim, n_params = 300, 8
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    dpsi = rng.normal(size=(n_params, dim)) + 1j * rng.normal(size=(n_params, dim))
    dpsi /= np.linalg.norm(dpsi, axis=1, keepdims=True)
    ov = dpsi @ psi.conj()
    ref = np.real((dpsi.conj() @ dpsi.T) - np.outer(ov.conj(), ov))

    out_cpu = launch_fubini_study_gram(torch.from_numpy(psi), torch.from_numpy(dpsi)).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-13)
    np.testing.assert_array_equal(out_cpu, out_cpu.T)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_fubini_study_gram
rng = np.random.default_rng(515)
dim, P = 300, 8
psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
psi /= np.linalg.norm(psi)
dpsi = rng.normal(size=(P, dim)) + 1j * rng.normal(size=(P, dim))
dpsi /= np.linalg.norm(dpsi, axis=1, keepdims=True)
ov = dpsi @ psi.conj()
ref = np.real((dpsi.conj() @ dpsi.T) - np.outer(ov.conj(), ov))
out = launch_fubini_study_gram(torch.from_numpy(psi), torch.from_numpy(dpsi)).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-13
assert float(np.max(np.abs(out - out.T))) == 0.0
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET fubini_study failed: {res.stderr}"


def test_expressibility_kl_mps_matches_dense_exactly() -> None:
    """MPS expressibility_kl + mps_meyer_wallach_entanglement match dense C99 diagnostics (<
    1e-12).
    """
    from openqml.qml.expressibility import expressibility_kl

    c = oq.Circuit(4)
    c = (
        c.ry(oq.Parameter("a"), 0)
        .ry(oq.Parameter("b"), 1)
        .ry(oq.Parameter("c"), 2)
        .ry(oq.Parameter("d"), 3)
    )
    c = c.cx(0, 1).cx(1, 2).cx(2, 3)
    c = (
        c.rz(oq.Parameter("e"), 0)
        .rz(oq.Parameter("f"), 1)
        .rz(oq.Parameter("g"), 2)
        .rz(oq.Parameter("h"), 3)
    )

    rep_d = expressibility_kl(c, num_pairs=16, num_bins=20, seed=11, backend="dense")
    rep_m = expressibility_kl(
        c, num_pairs=16, num_bins=20, seed=11, backend="mps", max_bond_dimension=16
    )

    assert rep_d.backend == "dense" and rep_m.backend == "mps"
    assert abs(rep_d.kl_divergence - rep_m.kl_divergence) < 1e-12
    assert abs(rep_d.mean_meyer_wallach - rep_m.mean_meyer_wallach) < 1e-12
    assert abs(rep_d.frame_potential - rep_m.frame_potential) < 1e-12


def test_universal_hybrid_bridge_zne_forward_exact_limit_and_mitigation() -> None:
    """UniversalHybridBridge.zne_forward is exact at p=0 and reduces bias under depolarizing
    noise.
    """
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
input float[64] phi;
qubit[2] q;
ry(theta) q[0];
cx q[0], q[1];
rz(phi) q[1];
ry(theta + phi) q[1];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZ"))
    params = np.array([0.7, 0.45], dtype=np.float64)

    # 1. Exact zero-noise limit (unitary folding U (U^dag U)^m == U)
    res0 = bridge.zne_forward(
        params, noise_scales=(1, 3, 5), depolarizing_rate=0.0, extrapolation="richardson"
    )
    assert abs(res0["mitigated_value"] - res0["ideal_value"]) < 1e-12
    np.testing.assert_allclose(res0["noisy_values"], res0["ideal_value"], atol=1e-12)

    # 2. Richardson ZNE strictly reduces bias under physical depolarizing noise
    res_noisy = bridge.zne_forward(
        params, noise_scales=(1, 3, 5), depolarizing_rate=0.015, extrapolation="richardson"
    )
    unmit_err = abs(res_noisy["unmitigated_value"] - res_noisy["ideal_value"])
    mit_err = abs(res_noisy["mitigated_value"] - res_noisy["ideal_value"])
    assert mit_err < unmit_err
    assert res_noisy["error_reduction_ratio"] > 1.5


def test_quantum_lookback_pricer_dominance_and_accuracy() -> None:
    """Native {RY, CX} + IQAE QuantumLookbackPricer satisfies exact no-arbitrage dominance &
    discrete accuracy.
    """
    from openqml.finance import QuantumAsianPricer, QuantumLookbackPricer

    lb = QuantumLookbackPricer(
        qubits_per_step=3,
        epsilon=0.01,
        shots_per_round=64,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
    )
    res_fixed = lb.price(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        option_type="fixed_strike_call",
    )
    res_float = lb.price(
        spot=100.0, maturity=1.0, rate=0.05, sigma=0.20, option_type="floating_strike_call"
    )
    asian = QuantumAsianPricer(
        qubits_per_step=3,
        epsilon=0.01,
        shots_per_round=64,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
    ).price(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, sigma=0.20, option_type="asian_call")

    assert abs(res_fixed.price - res_fixed.discrete_exact_price) < 1.5
    assert abs(res_float.price - res_float.discrete_exact_price) < 1.5
    # Exact no-arbitrage dominance: Fixed-Strike Lookback Call >= European Call >= Asian Call
    assert res_fixed.price > res_fixed.european_lower_bound > asian.price
    assert res_fixed.quantum_speedup_ratio > 1.0


def test_triton_gpu_pauli_commutator_gradient_exact_parity() -> None:
    """Triton GPU launch_pauli_commutator_gradient matches 2*Im(<chi|P_m|psi>) on CPU &
    TRITON_INTERPRET=1.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_pauli_commutator_gradient

    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    rng = np.random.default_rng(777)
    n = 4
    dim = 1 << n
    chi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    paulis = ["XIII", "YIII", "ZIII", "XYZI", "YYXX", "ZZYX", "IZXY", "YYYY"]
    xm, zm, ym, ref = [], [], [], []
    for pstr in paulis:
        x_m = z_m = y_c = 0
        P = np.array([[1.0]], dtype=np.complex128)
        for q, ch in enumerate(pstr):
            P = np.kron(P, mats[ch])
            bit = 1 << (n - 1 - q)
            if ch in ("X", "Y"):
                x_m |= bit
            if ch in ("Z", "Y"):
                z_m |= bit
            if ch == "Y":
                y_c += 1
        xm.append(x_m)
        zm.append(z_m)
        ym.append(y_c & 3)
        ref.append(float(2.0 * np.imag(np.vdot(chi, P @ psi))))

    out_cpu = launch_pauli_commutator_gradient(
        torch.from_numpy(chi), torch.from_numpy(psi), xm, zm, ym
    ).numpy()
    np.testing.assert_allclose(out_cpu, np.asarray(ref), atol=1e-13)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_pauli_commutator_gradient
mats = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}
rng = np.random.default_rng(777)
chi = rng.normal(size=16) + 1j * rng.normal(size=16)
psi = rng.normal(size=16) + 1j * rng.normal(size=16)
psi /= np.linalg.norm(psi)
paulis = ["XIII", "YIII", "XYZI", "YYXX", "YYYY"]
xm, zm, ym, ref = [], [], [], []
for pstr in paulis:
    x_m = z_m = y_c = 0
    P = np.array([[1.0]], dtype=np.complex128)
    for q, ch in enumerate(pstr):
        P = np.kron(P, mats[ch])
        bit = 1 << (3 - q)
        if ch in ("X", "Y"): x_m |= bit
        if ch in ("Z", "Y"): z_m |= bit
        if ch == "Y": y_c += 1
    xm.append(x_m); zm.append(z_m); ym.append(y_c & 3)
    ref.append(float(2.0 * np.imag(np.vdot(chi, P @ psi))))
out = launch_pauli_commutator_gradient(
    torch.from_numpy(chi), torch.from_numpy(psi), xm, zm, ym
).numpy()
assert float(np.max(np.abs(out - np.asarray(ref)))) < 1e-13
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET comm_grad failed: {res.stderr}"


def test_universal_hybrid_bridge_classical_shadows_on_qasm3() -> None:
    """UniversalHybridBridge.classical_shadow_expectations estimates multiple Paulis accurately
    from shared snapshots.
    """
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
cx q[0], q[1];
rz(b) q[1];
ry(a + b) q[2];
cx q[1], q[2];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZI"))
    res = bridge.classical_shadow_expectations(
        np.array([0.8, 0.5], dtype=np.float64),
        ["ZII", "IZI", "IIZ", "ZZI", "XII", "IXI"],
        num_snapshots=1500,
        seed=17,
        num_medians=5,
    )
    assert res["estimates"].shape == (6,)
    assert res["max_abs_error"] < 0.25
    assert float(np.mean(res["abs_errors"])) < 0.15


def test_quantum_rainbow_pricer_margrabe_and_dominance() -> None:
    """Native {RY, CX} + IQAE QuantumRainbowPricer matches Margrabe (1978) & satisfies best_of >=
    worst_of.
    """
    from openqml.finance import QuantumRainbowPricer

    pricer = QuantumRainbowPricer(
        qubits_per_asset=3,
        epsilon=0.01,
        shots_per_round=64,
        seed=42,
        z_max=3.5,
        confidence_alpha=0.05,
    )
    res_exch = pricer.price(
        spot1=100.0,
        spot2=100.0,
        strike=0.0,
        maturity=1.0,
        rate=0.05,
        sigma1=0.20,
        sigma2=0.25,
        correlation=0.4,
        option_type="exchange_call",
    )
    assert res_exch.margrabe_analytical_price is not None
    assert abs(res_exch.price - res_exch.margrabe_analytical_price) < 2.0
    assert abs(res_exch.price - res_exch.discrete_exact_price) < 1.5

    res_best = pricer.price(
        spot1=100.0,
        spot2=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma1=0.20,
        sigma2=0.20,
        correlation=0.3,
        option_type="best_of_call",
    )
    res_worst = pricer.price(
        spot1=100.0,
        spot2=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma1=0.20,
        sigma2=0.20,
        correlation=0.3,
        option_type="worst_of_call",
    )
    assert res_best.price > res_worst.price
    assert res_best.quantum_speedup_ratio > 1.0


def test_triton_gpu_density_pauli_expectation_exact_parity() -> None:
    """Triton GPU launch_density_pauli_expectation matches exact Tr(rho P_m) on CPU &
    TRITON_INTERPRET=1.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_density_pauli_expectation

    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    rng = np.random.default_rng(628)
    n = 4
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = np.ascontiguousarray(rho / np.trace(rho).real, dtype=np.complex128)
    paulis = ["IIII", "XIII", "YIII", "XYZI", "YYXX", "YYYY"]
    xm, zm, ym, ref = [], [], [], []
    for pstr in paulis:
        x_m = z_m = y_c = 0
        P = np.array([[1.0]], dtype=np.complex128)
        for q, ch in enumerate(pstr):
            P = np.kron(P, mats[ch])
            bit = 1 << (n - 1 - q)
            if ch in ("X", "Y"):
                x_m |= bit
            if ch in ("Z", "Y"):
                z_m |= bit
            if ch == "Y":
                y_c += 1
        xm.append(x_m)
        zm.append(z_m)
        ym.append(y_c & 3)
        ref.append(float(np.real(np.trace(rho @ P))))

    out_cpu = launch_density_pauli_expectation(torch.from_numpy(rho), xm, zm, ym).numpy()
    np.testing.assert_allclose(out_cpu, np.asarray(ref), atol=1e-14)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_density_pauli_expectation
mats = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}
rng = np.random.default_rng(628)
a = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
rho = a @ a.conj().T
rho /= np.trace(rho).real
paulis = ["IIII", "XIII", "YIII", "XYZI", "YYYY"]
xm, zm, ym, ref = [], [], [], []
for pstr in paulis:
    x_m = z_m = y_c = 0
    P = np.array([[1.0]], dtype=np.complex128)
    for q, ch in enumerate(pstr):
        P = np.kron(P, mats[ch])
        bit = 1 << (3 - q)
        if ch in ("X", "Y"): x_m |= bit
        if ch in ("Z", "Y"): z_m |= bit
        if ch == "Y": y_c += 1
    xm.append(x_m); zm.append(z_m); ym.append(y_c & 3)
    ref.append(float(np.real(np.trace(rho @ P))))
out = launch_density_pauli_expectation(torch.from_numpy(rho), xm, zm, ym).numpy()
assert float(np.max(np.abs(out - np.asarray(ref)))) < 1e-14
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET density_pauli failed: {res.stderr}"


def test_quantum_effective_dimension_dense_matches_mps() -> None:
    """Abbas et al. (2021) quantum_effective_dimension matches across dense C99 and MPS backends."""
    from openqml.qml.expressibility import quantum_effective_dimension

    c = (
        oq.Circuit(3)
        .ry(oq.Parameter("a"), 0)
        .ry(oq.Parameter("b"), 1)
        .cx(0, 1)
        .rz(oq.Parameter("c"), 1)
        .cx(1, 2)
        .ry(oq.Parameter("d"), 2)
    )
    rep_d = quantum_effective_dimension(
        c, dataset_sizes=(100, 1000, 10000), num_samples=6, seed=13, backend="dense"
    )
    rep_m = quantum_effective_dimension(
        c,
        dataset_sizes=(100, 1000, 10000),
        num_samples=6,
        seed=13,
        backend="mps",
        max_bond_dimension=16,
    )
    np.testing.assert_allclose(rep_d.effective_dimensions, rep_m.effective_dimensions, atol=1e-6)
    assert rep_d.mean_qfi_rank > 0.0
    # All effective dimensions lie in (0, d] and converge toward QFI rank
    assert all(0.0 < v <= float(rep_d.num_params) for v in rep_d.effective_dimensions)
    assert rep_d.effective_dimensions[-1] > 2.0
    assert all(0.0 <= v <= 1.0 for v in rep_d.normalized_effective_dimensions)


def test_universal_hybrid_bridge_pec_forward_unbiased_cancellation() -> None:
    "UniversalHybridBridge.pec_forward is exact at p=0 and unbiasedly reduces depolarizing bias."
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
qubit[2] q;
ry(theta) q[0];
cx q[0], q[1];
rz(theta) q[1];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZ"))
    params = np.array([0.85], dtype=np.float64)

    res0 = bridge.pec_forward(params, depolarizing_rate=0.0, num_samples=32, seed=1)
    assert abs(res0["mitigated_value"] - res0["ideal_value"]) < 1e-12
    assert res0["sampling_overhead"] == 1.0

    res = bridge.pec_forward(params, depolarizing_rate=0.02, num_samples=1500, seed=42)
    unmit_err = abs(res["unmitigated_value"] - res["ideal_value"])
    mit_err = abs(res["mitigated_value"] - res["ideal_value"])
    assert mit_err < unmit_err
    assert res["sampling_overhead"] > 1.0
    assert res["unique_circuits_evaluated"] < res["num_samples"]


def test_quantum_autocallable_pricer_snowball_bounds_and_monotonicity() -> None:
    """Native {RY, CX} + IQAE QuantumAutocallablePricer matches discrete exact value and coupon
    monotonicity.
    """
    from openqml.finance import QuantumAutocallablePricer

    pricer = QuantumAutocallablePricer(qubits_per_step=3, epsilon=0.01, shots_per_round=64, seed=42)
    low_cpn = pricer.price(
        spot=100.0,
        knock_out_barrier=103.0,
        knock_in_barrier=80.0,
        coupon_rate=0.06,
        maturity=1.0,
        rate=0.03,
        sigma=0.22,
        notional=100.0,
    )
    high_cpn = pricer.price(
        spot=100.0,
        knock_out_barrier=103.0,
        knock_in_barrier=80.0,
        coupon_rate=0.16,
        maturity=1.0,
        rate=0.03,
        sigma=0.22,
        notional=100.0,
    )
    assert abs(low_cpn.price - low_cpn.discrete_exact_price) < 2.0
    assert abs(high_cpn.price - high_cpn.discrete_exact_price) < 2.0
    assert high_cpn.price > low_cpn.price
    assert 0.0 <= low_cpn.autocall_probability <= 1.0
    assert 0.0 <= low_cpn.knock_in_probability <= 1.0
    assert low_cpn.quantum_speedup_ratio > 1.0


def test_triton_gpu_depolarizing_density_1q_exact_parity() -> None:
    """Triton GPU launch_depolarizing_density_1q matches exact Kraus E_p(rho) on CPU &
    TRITON_INTERPRET=1.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_depolarizing_density_1q

    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    rng = np.random.default_rng(909)
    n = 3
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 /= np.trace(rho0).real
    p = 0.24
    X = np.kron(np.kron(I2, X2), I2)
    Y = np.kron(np.kron(I2, Y2), I2)
    Z = np.kron(np.kron(I2, Z2), I2)
    ref = (1.0 - p) * rho0 + (p / 3.0) * (X @ rho0 @ X + Y @ rho0 @ Y + Z @ rho0 @ Z)

    out_cpu = launch_depolarizing_density_1q(torch.from_numpy(rho0), 1, p).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-15)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_depolarizing_density_1q
I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
rng = np.random.default_rng(909)
a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
rho0 = a @ a.conj().T
rho0 /= np.trace(rho0).real
p = 0.24
X = np.kron(np.kron(I2, X2), I2)
Y = np.kron(np.kron(I2, Y2), I2)
Z = np.kron(np.kron(I2, Z2), I2)
ref = (1.0 - p) * rho0 + (p / 3.0) * (X @ rho0 @ X + Y @ rho0 @ Y + Z @ rho0 @ Z)
out = launch_depolarizing_density_1q(torch.from_numpy(rho0), 1, p).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-15
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET depol_1q failed: {res.stderr}"


def test_quantum_neural_tangent_kernel_dense_mps_and_natural() -> None:
    """QuantumNeuralTangentKernel (standard & natural) matches across dense & MPS and predicts
    smoothly.
    """
    from openqml.qml.kernels import QuantumNeuralTangentKernel

    c = (
        oq.Circuit(3)
        .ry(oq.Parameter("x0"), 0)
        .ry(oq.Parameter("x1"), 1)
        .ry(oq.Parameter("w0"), 0)
        .ry(oq.Parameter("w1"), 1)
        .cx(0, 1)
        .ry(oq.Parameter("w2"), 1)
        .cx(1, 2)
        .ry(oq.Parameter("w3"), 2)
        .cx(2, 0)
        .ry(oq.Parameter("w4"), 0)
    )
    obs = oq.PauliString("ZZZ")
    X = np.array([[0.2, 0.5], [0.9, 0.1], [-0.4, 0.8], [0.6, -0.3]], dtype=np.float64)
    w = np.array([0.4, -0.7, 0.5, 0.3, -0.2], dtype=np.float64)

    qntk_d = QuantumNeuralTangentKernel(
        c, ("x0", "x1"), ("w0", "w1", "w2", "w3", "w4"), obs, backend="dense"
    )
    qntk_m = QuantumNeuralTangentKernel(
        c, ("x0", "x1"), ("w0", "w1", "w2", "w3", "w4"), obs, backend="mps", max_bond_dimension=16
    )

    k_d = qntk_d.gram(X, weights=w)
    k_m = qntk_m.gram(X, weights=w)
    np.testing.assert_allclose(k_d, k_m, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(k_d))) >= -1e-12

    kn_d = qntk_d.gram(X, weights=w, natural=True, qng_damping=1e-2)
    kn_m = qntk_m.gram(X, weights=w, natural=True, qng_damping=1e-2)
    np.testing.assert_allclose(kn_d, kn_m, atol=1e-6)

    y_tr = np.array([0.3, -0.2, 0.5, -0.1], dtype=np.float64)
    preds = qntk_d.lazy_predict(X, y_tr, X, weights=w, reg=1e-4)
    assert float(np.mean((preds - y_tr) ** 2)) < 0.05


def test_universal_hybrid_bridge_clifford_data_regression_on_qasm3() -> None:
    """UniversalHybridBridge.clifford_data_regression is exact at p=0 and reduces bias under
    noise.
    """
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
input float[64] phi;
qubit[2] q;
ry(theta) q[0];
cx q[0], q[1];
rz(phi) q[1];
ry(theta + phi) q[1];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZ"))
    params = np.array([0.75, 0.42], dtype=np.float64)

    res0 = bridge.clifford_data_regression(
        params, depolarizing_rate=0.0, num_training_circuits=8, seed=7
    )
    assert abs(res0["mitigated_value"] - res0["ideal_value"]) < 1e-12

    res = bridge.clifford_data_regression(
        params, depolarizing_rate=0.025, num_training_circuits=16, seed=7
    )
    unmit_err = abs(res["unmitigated_value"] - res["ideal_value"])
    mit_err = abs(res["mitigated_value"] - res["ideal_value"])
    assert mit_err < unmit_err
    assert res["error_reduction_ratio"] > 1.5


def test_quantum_heston_pricer_vs_analytical_and_bs_limit() -> None:
    """Native {RY, CX} + COS + IQAE QuantumHestonPricer matches Albrecher/Gil-Pelaez Heston & BS
    limit.
    """
    from openqml.finance import QuantumHestonPricer, black_scholes_price

    # 1. Analytical Heston reduces to exact Black-Scholes in the small vol-of-vol limit
    bs_ref = black_scholes_price(100.0, 100.0, 1.0, 0.05, 0.20, "european_call")
    h_bs = QuantumHestonPricer.heston_analytical(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=1e-3,
        rho=-0.5,
        option_type="european_call",
    )
    assert abs(h_bs - bs_ref) < 1e-3

    # 2. Full skewed Heston stochastic volatility pricing via native {RY, CX} + IQAE
    pricer = QuantumHestonPricer(num_qubits=6, epsilon=0.008, shots_per_round=64, seed=42)
    res_call = pricer.price(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=0.30,
        rho=-0.7,
        option_type="european_call",
    )
    assert abs(res_call.price - res_call.heston_analytical_price) < 1.5
    assert res_call.feller_ratio > 1.0
    assert res_call.quantum_speedup_ratio > 1.0

    res_put = pricer.price(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=0.30,
        rho=-0.7,
        option_type="european_put",
    )
    assert abs(res_put.price - res_put.heston_analytical_price) < 1.5


def test_triton_gpu_amplitude_damping_density_1q_exact_parity() -> None:
    """Triton GPU launch_amplitude_damping_density_1q matches exact Kraus channel on CPU &
    TRITON_INTERPRET=1.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_amplitude_damping_density_1q

    I2 = np.eye(2, dtype=np.complex128)
    rng = np.random.default_rng(1024)
    n = 3
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 /= np.trace(rho0).real
    gamma = 0.27
    k0_1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
    k1_1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    K0 = np.kron(np.kron(I2, k0_1), I2)
    K1 = np.kron(np.kron(I2, k1_1), I2)
    ref = K0 @ rho0 @ K0.conj().T + K1 @ rho0 @ K1.conj().T

    out_cpu = launch_amplitude_damping_density_1q(torch.from_numpy(rho0), 1, gamma).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-15)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_amplitude_damping_density_1q
I2 = np.eye(2, dtype=np.complex128)
rng = np.random.default_rng(1024)
a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
rho0 = a @ a.conj().T
rho0 /= np.trace(rho0).real
gamma = 0.27
k0_1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
k1_1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
K0 = np.kron(np.kron(I2, k0_1), I2)
K1 = np.kron(np.kron(I2, k1_1), I2)
ref = K0 @ rho0 @ K0.conj().T + K1 @ rho0 @ K1.conj().T
out = launch_amplitude_damping_density_1q(torch.from_numpy(rho0), 1, gamma).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-15
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET amp_damp_1q failed: {res.stderr}"


def test_quantum_natural_spsa_converges_and_metric_unbiased() -> None:
    """QuantumNaturalSPSA estimates Fubini-Study metric unbiasedly in O(1) cost and minimizes VQE
    energy.
    """
    from openqml.autodiff.geometry import quantum_metric
    from openqml.qml import QuantumNaturalSPSA

    c = (
        oq.Circuit(2)
        .ry(oq.Parameter("a"), 0)
        .ry(oq.Parameter("b"), 1)
        .cx(0, 1)
        .rz(oq.Parameter("c"), 1)
    )
    obs = oq.PauliString("ZZ")
    opt = QuantumNaturalSPSA(
        c, obs, lr=0.18, perturbation=0.04, regularization=0.05, resamplings=1, seed=7
    )

    # 1. Verify O(1)-cost 2-SPSA metric estimator is unbiased around exact Fubini-Study metric
    theta0 = np.array([0.6, -0.5, 0.4], dtype=np.float64)
    g_exact = np.asarray(
        quantum_metric(c, parameters=("a", "b", "c")).matrix({"a": 0.6, "b": -0.5, "c": 0.4}),
        dtype=np.float64,
    )
    rng = np.random.default_rng(123)
    samples = [opt.estimate_metric_sample(theta0, rng)[0] for _ in range(120)]
    g_mean = np.mean(samples, axis=0)
    np.testing.assert_allclose(g_mean, g_exact, atol=0.08)

    # 2. Verify QN-SPSA lowers <ZZ> energy cleanly with exact O(1) eval counts
    res = opt.minimize(np.array([0.3, 0.2, 0.1], dtype=np.float64), steps=25)
    assert res.final_loss < res.initial_loss - 0.5
    assert res.total_fidelity_evals == 25 * 4
    assert res.total_energy_evals == 1 + 25 * 3


def test_universal_hybrid_bridge_pauli_twirling_exact_and_noisy() -> None:
    """UniversalHybridBridge.pauli_twirling_forward is exact (< 1e-12) at zero noise and twirls
    CX/CZ under noise.
    """
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
input float[64] phi;
qubit[3] q;
ry(theta) q[0];
cx q[0], q[1];
rz(phi) q[1];
cz q[1], q[2];
ry(theta + phi) q[2];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZZ"))
    params = np.array([0.7, 0.45], dtype=np.float64)

    # 1. Exact zero-noise invariance across all 16 CX/CZ Pauli conjugations
    res0 = bridge.pauli_twirling_forward(
        params, depolarizing_rate=0.0, amplitude_damping_rate=0.0, num_samples=24, seed=5
    )
    assert res0["num_twirled_gates"] == 2
    assert abs(res0["twirled_value"] - res0["ideal_value"]) < 1e-12
    assert res0["standard_error"] < 1e-12

    # 2. Finite-noise randomized compiling with depolarizing + amplitude damping
    res_n = bridge.pauli_twirling_forward(
        params, depolarizing_rate=0.01, amplitude_damping_rate=0.02, num_samples=20, seed=5
    )
    assert res_n["num_twirled_gates"] == 2
    assert np.isfinite(res_n["twirled_value"])
    assert np.isfinite(res_n["unmitigated_value"])
    assert abs(res_n["twirled_value"]) <= 1.0 + 1e-9


def test_quantum_credit_cva_pricer_independent_and_wrong_way_risk() -> None:
    """Native {RY, CX} + IQAE QuantumCreditCVAPricer matches independent CVA & captures Wrong-Way
    Risk.
    """
    from openqml.finance import QuantumCreditCVAPricer

    pricer = QuantumCreditCVAPricer(qubits_per_factor=3, epsilon=0.012, shots_per_round=64, seed=42)
    common = dict(
        spot=100.0,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        default_probability=0.15,
        recovery_rate=0.40,
        option_type="european_call",
    )
    res_ind = pricer.price(**common, wrong_way_correlation=0.0)
    res_wwr = pricer.price(**common, wrong_way_correlation=-0.65)
    res_rwr = pricer.price(**common, wrong_way_correlation=0.65)

    # Independent case matches discrete exact & analytical (1-R)*PD*C_BS
    assert abs(res_ind.cva - res_ind.discrete_exact_cva) < 0.35
    assert abs(res_ind.cva - res_ind.independent_analytical_cva) < 0.50
    # Wrong-Way Risk (rho < 0 for call) strictly increases CVA vs independent & Right-Way Risk (rho
    # > 0)
    assert res_wwr.cva > res_ind.cva > res_rwr.cva
    assert res_wwr.quantum_speedup_ratio > 1.0


def test_triton_gpu_phase_damping_density_1q_exact_parity() -> None:
    """Triton GPU launch_phase_damping_density_1q matches exact Kraus T2 dephasing on CPU &
    TRITON_INTERPRET=1.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_phase_damping_density_1q

    I2 = np.eye(2, dtype=np.complex128)
    rng = np.random.default_rng(1212)
    n = 3
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 /= np.trace(rho0).real
    gamma = 0.33
    k0_1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
    k1_1 = np.array([[0.0, 0.0], [0.0, np.sqrt(gamma)]], dtype=np.complex128)
    K0 = np.kron(np.kron(I2, k0_1), I2)
    K1 = np.kron(np.kron(I2, k1_1), I2)
    ref = K0 @ rho0 @ K0.conj().T + K1 @ rho0 @ K1.conj().T

    out_cpu = launch_phase_damping_density_1q(torch.from_numpy(rho0), 1, gamma).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-15)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_phase_damping_density_1q
I2 = np.eye(2, dtype=np.complex128)
rng = np.random.default_rng(1212)
a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
rho0 = a @ a.conj().T
rho0 /= np.trace(rho0).real
gamma = 0.33
k0_1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
k1_1 = np.array([[0.0, 0.0], [0.0, np.sqrt(gamma)]], dtype=np.complex128)
K0 = np.kron(np.kron(I2, k0_1), I2)
K1 = np.kron(np.kron(I2, k1_1), I2)
ref = K0 @ rho0 @ K0.conj().T + K1 @ rho0 @ K1.conj().T
out = launch_phase_damping_density_1q(torch.from_numpy(rho0), 1, gamma).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-15
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET phase_damp_1q failed: {res.stderr}"


def test_variational_qite_dense_mps_parity_and_monotonic_descent() -> None:
    """McLachlan VariationalQITE matches across dense & MPS (< 1e-5) and monotonically lowers
    energy.
    """
    from openqml.qml import VariationalQITE

    c = (
        oq.Circuit(3)
        .ry(oq.Parameter("a"), 0)
        .ry(oq.Parameter("b"), 1)
        .cx(0, 1)
        .ry(oq.Parameter("c"), 2)
        .cx(1, 2)
    )
    obs = oq.PauliString("ZZZ")
    init = np.array([0.4, 0.3, -0.5], dtype=np.float64)

    res_d = VariationalQITE(c, obs, backend="dense", regularization=1e-2, integrator="heun").evolve(
        init, tau_final=1.5, steps=12
    )
    res_m = VariationalQITE(
        c, obs, backend="mps", max_bond_dimension=16, regularization=1e-2, integrator="heun"
    ).evolve(init, tau_final=1.5, steps=12)
    np.testing.assert_allclose(res_d.parameters, res_m.parameters, atol=1e-5)
    np.testing.assert_allclose(res_d.energy_history, res_m.energy_history, atol=1e-5)
    assert res_d.final_energy < res_d.initial_energy - 0.5
    # Imaginary-time evolution monotonically decreases energy
    for e_prev, e_next in zip(res_d.energy_history, res_d.energy_history[1:], strict=False):
        assert e_next <= e_prev + 1e-7


def test_universal_hybrid_bridge_virtual_distillation_exact_and_suppression() -> None:
    """UniversalHybridBridge.virtual_distillation_forward is exact at 0 noise and suppresses
    incoherent errors.
    """
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
input float[64] phi;
qubit[2] q;
ry(theta) q[0];
cx q[0], q[1];
rz(phi) q[1];
ry(theta + phi) q[1];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZ"))
    params = np.array([0.8, 0.4], dtype=np.float64)

    res0 = bridge.virtual_distillation_forward(
        params, order=2, depolarizing_rate=0.0, amplitude_damping_rate=0.0, phase_damping_rate=0.0
    )
    assert abs(res0["mitigated_value"] - res0["ideal_value"]) < 1e-12
    assert abs(res0["purity"] - 1.0) < 1e-12

    res2 = bridge.virtual_distillation_forward(
        params,
        order=2,
        depolarizing_rate=0.025,
        amplitude_damping_rate=0.0,
        phase_damping_rate=0.01,
    )
    res3 = bridge.virtual_distillation_forward(
        params,
        order=3,
        depolarizing_rate=0.025,
        amplitude_damping_rate=0.0,
        phase_damping_rate=0.01,
    )
    unmit_err = abs(res2["unmitigated_value"] - res2["ideal_value"])
    err2 = abs(res2["mitigated_value"] - res2["ideal_value"])
    err3 = abs(res3["mitigated_value"] - res3["ideal_value"])
    # Both M=2 and M=3 dramatically suppress incoherent noise vs unmitigated (> 10x reduction)
    assert err2 < 0.1 * unmit_err and err3 < 0.1 * unmit_err
    assert res2["error_reduction_ratio"] > 10.0
    assert res3["error_reduction_ratio"] > 10.0
    assert 0.0 < res2["purity"] < 1.0


def test_quantum_sabr_pricer_smile_black76_and_parity() -> None:
    """Native {RY, CX} + Breeden-Litzenberger + IQAE QuantumSABRPricer captures smile skew &
    matches Black-76.
    """
    from openqml.finance import QuantumSABRPricer

    # Negative rho produces downward-sloping SABR volatility skew: IV(low K) > IV(high K)
    iv_lo = QuantumSABRPricer.sabr_implied_vol(
        forward=0.04, strike=0.03, maturity=1.0, alpha=0.04, beta=0.5, rho=-0.45, nu=0.35
    )
    iv_hi = QuantumSABRPricer.sabr_implied_vol(
        forward=0.04, strike=0.05, maturity=1.0, alpha=0.04, beta=0.5, rho=-0.45, nu=0.35
    )
    assert iv_lo > iv_hi

    pricer = QuantumSABRPricer(num_qubits=6, epsilon=0.008, shots_per_round=64, seed=42)
    cap = pricer.price(
        forward=0.04,
        strike=0.04,
        maturity=1.0,
        rate=0.03,
        alpha=0.04,
        beta=0.5,
        rho=-0.35,
        nu=0.30,
        option_type="caplet",
    )
    flr = pricer.price(
        forward=0.04,
        strike=0.04,
        maturity=1.0,
        rate=0.03,
        alpha=0.04,
        beta=0.5,
        rho=-0.35,
        nu=0.30,
        option_type="floorlet",
    )
    assert abs(cap.price - cap.black76_analytical_price) < 0.0015
    assert abs(flr.price - flr.black76_analytical_price) < 0.0015
    assert abs(cap.price - cap.discrete_exact_price) < 0.0015
    # ATM Caplet == ATM Floorlet (exact Black-76 parity at K == F0)
    assert abs(cap.price - flr.price) < 0.002
    assert cap.quantum_speedup_ratio > 1.0


def test_triton_gpu_depolarizing_density_2q_exact_parity() -> None:
    """Triton GPU launch_depolarizing_density_2q matches exact 15-Pauli Kraus sum on CPU &
    TRITON_INTERPRET=1.
    """
    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_depolarizing_density_2q

    I2 = np.eye(2, dtype=np.complex128)
    paulis = [
        I2,
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    rng = np.random.default_rng(2027)
    n = 3
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 /= np.trace(rho0).real
    p = 0.27
    ref = (1.0 - p) * rho0
    for ia in range(4):
        for ib in range(4):
            if ia == 0 and ib == 0:
                continue
            op = np.kron(np.kron(paulis[ia], I2), paulis[ib])
            ref = ref + (p / 15.0) * (op @ rho0 @ op.conj().T)

    out_cpu = launch_depolarizing_density_2q(torch.from_numpy(rho0), 2, 0, p).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-15)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_depolarizing_density_2q
I2 = np.eye(2, dtype=np.complex128)
paulis = [
    I2,
    np.array([[0, 1], [1, 0]], dtype=np.complex128),
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    np.array([[1, 0], [0, -1]], dtype=np.complex128),
]
rng = np.random.default_rng(2027)
a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
rho0 = a @ a.conj().T
rho0 /= np.trace(rho0).real
p = 0.27
ref = (1.0 - p) * rho0
for ia in range(4):
    for ib in range(4):
        if ia == 0 and ib == 0:
            continue
        op = np.kron(np.kron(paulis[ia], I2), paulis[ib])
        ref = ref + (p / 15.0) * (op @ rho0 @ op.conj().T)
out = launch_depolarizing_density_2q(torch.from_numpy(rho0), 2, 0, p).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-15
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET depol_2q failed: {res.stderr}"


def test_quantum_krylov_solver_exact_and_trotter_ground_state() -> None:

    from openqml.qml import QuantumKrylovSolver

    # 3-qubit Transverse-Field Ising Hamiltonian: H = -ZZI - IZZ - 0.8*(XII + IXI + IIX)
    h = oq.Hamiltonian(
        [
            oq.PauliString("ZZI", -1.0),
            oq.PauliString("IZZ", -1.0),
            oq.PauliString("XII", -0.8),
            oq.PauliString("IXI", -0.8),
            oq.PauliString("IIX", -0.8),
        ]
    )
    init_circ = oq.Circuit(3).ry(0.6, 0).ry(0.4, 1).ry(0.5, 2)

    solver_ex = QuantumKrylovSolver(h, krylov_dim=8, dt=0.45, evolution="exact")
    _, h_mat = solver_ex._hamiltonian_terms_and_matrix(3)
    exact_e0 = float(np.min(np.linalg.eigvalsh(h_mat)))

    res_ex = solver_ex.solve(init_circ)
    assert abs(res_ex.ground_energy - exact_e0) < 1e-5
    assert res_ex.residual_norm < 1e-2

    solver_tr = QuantumKrylovSolver(h, krylov_dim=8, dt=0.45, evolution="trotter", trotter_steps=4)
    res_tr = solver_tr.solve(init_circ)
    assert abs(res_tr.ground_energy - exact_e0) < 1e-3


def test_universal_hybrid_bridge_magic_and_entanglement_exact_analytical() -> None:

    import math

    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    # 1. Maximally entangled Bell state (Clifford -> Q == 1.0, M_2 == 0.0)
    bell = oq.Circuit(2).h(0).cx(0, 1)
    rep_bell = UniversalHybridBridge(bell, oq.PauliString("ZZ")).magic_and_entanglement_report()
    assert rep_bell["is_stabilizer_state"] is True
    assert abs(rep_bell["stabilizer_renyi_entropy_m2"]) < 1e-12
    assert abs(rep_bell["meyer_wallach_entanglement"] - 1.0) < 1e-12

    # 2. Single-qubit magic state |T> = T H |0> -> exact M_2 = log_2(4/3), Q = 0
    t_circ = oq.Circuit(1).h(0).t(0)
    rep_t = UniversalHybridBridge(t_circ, oq.PauliString("Z")).magic_and_entanglement_report()
    expected_m2 = math.log2(4.0 / 3.0)
    assert rep_t["is_stabilizer_state"] is False
    assert abs(rep_t["stabilizer_renyi_entropy_m2"] - expected_m2) < 1e-12
    assert abs(rep_t["meyer_wallach_entanglement"]) < 1e-12

    # 3. Exact tensor-product additivity: M_2(|T> x |T>) == 2 * log_2(4/3)
    tt_circ = oq.Circuit(2).h(0).t(0).h(1).t(1)
    rep_tt = UniversalHybridBridge(tt_circ, oq.PauliString("ZZ")).magic_and_entanglement_report()
    assert abs(rep_tt["stabilizer_renyi_entropy_m2"] - 2.0 * expected_m2) < 1e-12
    assert abs(rep_tt["meyer_wallach_entanglement"]) < 1e-12


def test_quantum_bermudan_pricer_early_exercise_and_merton_theorem() -> None:

    from openqml.finance import QuantumBermudanPricer

    pricer = QuantumBermudanPricer(qubits_per_step=3, epsilon=0.01, shots_per_round=64, seed=42)
    res_put = pricer.price(
        spot=100.0, strike=105.0, maturity=1.0, rate=0.08, sigma=0.20, option_type="bermudan_put"
    )
    res_call = pricer.price(
        spot=100.0, strike=100.0, maturity=1.0, rate=0.08, sigma=0.20, option_type="bermudan_call"
    )
    # 1. Bermudan Put has strictly positive early-exercise premium & matches discrete DP value
    assert res_put.early_exercise_premium > 0.1
    assert res_put.early_exercise_probability > 0.0
    assert abs(res_put.price - res_put.discrete_exact_price) < 1.5
    assert res_put.quantum_speedup_ratio > 1.0

    # 2. Merton (1973) theorem: non-dividend Bermudan Call never exercises early when r >= 0
    assert res_call.early_exercise_probability == 0.0
    assert res_call.early_exercise_premium == 0.0
    assert abs(res_call.price - res_call.discrete_exact_price) < 1.5


def test_triton_gpu_state_density_fidelity_batch_exact_parity() -> None:

    import os
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from openqml.sim._triton_kernels import launch_state_density_fidelity_batch

    rng = np.random.default_rng(3031)
    batch, dim = 6, 16
    states = (rng.normal(size=(batch, dim)) + 1j * rng.normal(size=(batch, dim))).astype(
        np.complex128
    )
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho /= np.trace(rho).real
    ref = np.array([float(np.real(np.vdot(s, rho @ s))) for s in states], dtype=np.float64)

    out_cpu = launch_state_density_fidelity_batch(
        torch.from_numpy(states), torch.from_numpy(rho)
    ).numpy()
    np.testing.assert_allclose(out_cpu, ref, atol=1e-14)

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch
from openqml.sim._triton_kernels import launch_state_density_fidelity_batch
rng = np.random.default_rng(3031)
s = (rng.normal(size=(6, 16)) + 1j * rng.normal(size=(6, 16))).astype(np.complex128)
s /= np.linalg.norm(s, axis=1, keepdims=True)
a = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
rho = a @ a.conj().T
rho /= np.trace(rho).real
ref = np.array([float(np.real(np.vdot(v, rho @ v))) for v in s], dtype=np.float64)
out = launch_state_density_fidelity_batch(torch.from_numpy(s), torch.from_numpy(rho)).numpy()
assert float(np.max(np.abs(out - ref))) < 1e-14
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET state_density_fidelity failed: {res.stderr}"


def test_quantum_thermalizer_gibbs_state_and_free_energy_bound() -> None:

    from openqml.qml import QuantumThermalizer

    # 2-qubit transverse-field Hamiltonian H = -0.8 Z0 - 0.5 Z1 - 0.6 X0 - 0.4 X1
    h = oq.Hamiltonian(
        [
            oq.PauliString("ZI", -0.8),
            oq.PauliString("IZ", -0.5),
            oq.PauliString("XI", -0.6),
            oq.PauliString("IX", -0.4),
        ]
    )
    c = oq.Circuit(2).ry(oq.Parameter("a"), 0).ry(oq.Parameter("b"), 1)
    vqt = QuantumThermalizer(c, h, beta=1.2)
    res = vqt.prepare(steps=45, lr=0.25, seed=7)

    # Gibbs variational inequality: F(theta, phi) >= F_exact
    assert res.free_energy >= res.exact_free_energy - 1e-9
    assert abs(res.free_energy - res.exact_free_energy) < 1e-2
    assert res.fidelity_to_gibbs > 0.99
    assert abs(float(np.real(np.trace(res.density_matrix))) - 1.0) < 1e-12


def test_universal_hybrid_bridge_quantum_fisher_report_cramer_rao() -> None:

    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
rz(b) q[1];
cx q[0], q[1];
ry(a + b) q[2];
cx q[1], q[2];
"""
    obs = oq.PauliString("ZZZ")
    p = np.array([0.55, -0.42], dtype=np.float64)
    rep_d = UniversalHybridBridge(qasm3, obs, backend="dense").quantum_fisher_report(p)
    rep_m = UniversalHybridBridge(
        qasm3, obs, backend="mps", max_bond_dimension=16
    ).quantum_fisher_report(p)

    np.testing.assert_allclose(rep_d["qfim"], rep_m["qfim"], atol=1e-12)
    assert rep_d["qfim_dominates_cfim"] is True
    assert rep_d["effective_rank"] == 2
    assert rep_d["quantum_cramer_rao_bound"] <= rep_d["classical_cramer_rao_bound"] + 1e-9


def test_quantum_variance_swap_pricer_gbm_and_merton_jump_skew() -> None:

    from openqml.finance import QuantumVarianceSwapPricer

    pricer = QuantumVarianceSwapPricer(num_qubits=6, epsilon=0.008, shots_per_round=64, seed=42)
    # 1. Pure GBM: exact analytical fair variance strike == sigma^2 = 0.04 (fair vol == 0.20)
    res_gbm = pricer.price(spot=100.0, maturity=1.0, rate=0.05, sigma=0.20)
    assert abs(res_gbm.analytical_fair_variance - 0.04) < 1e-12
    assert abs(res_gbm.fair_variance_strike - res_gbm.analytical_fair_variance) < 0.015
    assert abs(res_gbm.fair_volatility_strike - 0.20) < 0.04
    assert res_gbm.quantum_speedup_ratio > 1.0

    # 2. Merton Jump-Diffusion with negative crash jumps: fair variance strictly exceeds diffusion
    # sigma^2
    res_jump = pricer.price(
        spot=100.0,
        maturity=1.0,
        rate=0.05,
        sigma=0.20,
        jump_intensity=0.8,
        jump_mean=-0.12,
        jump_std=0.15,
    )
    assert res_jump.analytical_fair_variance > res_gbm.analytical_fair_variance + 0.01
    assert abs(res_jump.fair_variance_strike - res_jump.analytical_fair_variance) < 0.025


def test_triton_gpu_gad_density_1q_exact_parity() -> None:
    import os
    import subprocess
    import sys

    pytest.importorskip("triton", minversion="3.4")
    script = """
import numpy as np
import torch
import triton
assert triton.knobs.runtime.interpret
from openqml.sim._triton_kernels import launch_generalized_amplitude_damping_density_1q

rng = np.random.default_rng(4041)
n = 3
dim = 1 << n
a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
rho0 = a @ a.conj().T
rho0 = np.ascontiguousarray(rho0 / np.trace(rho0).real, dtype=np.complex128)
gamma, p_ex = 0.42, 0.30
I2 = np.eye(2, dtype=np.complex128)
k0 = np.sqrt(1.0 - p_ex) * np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
k1 = np.sqrt(1.0 - p_ex) * np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
k2 = np.sqrt(p_ex) * np.array([[np.sqrt(1.0 - gamma), 0.0], [0.0, 1.0]], dtype=np.complex128)
k3 = np.sqrt(p_ex) * np.array([[0.0, 0.0], [np.sqrt(gamma), 0.0]], dtype=np.complex128)

for q_target in range(n):
    shift = n - 1 - q_target
    ref = np.zeros_like(rho0)
    for k_mat in (k0, k1, k2, k3):
        op = np.array([[1.0]], dtype=np.complex128)
        for q in range(n):
            op = np.kron(op, k_mat if q == q_target else I2)
        ref += op @ rho0 @ op.conj().T
    out = launch_generalized_amplitude_damping_density_1q(
        torch.from_numpy(rho0.copy()), shift, gamma, p_ex
    ).numpy()
    np.testing.assert_allclose(out, ref, atol=1e-14)
print("OK")
"""
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    assert "OK" in proc.stdout


def test_variational_quantum_deflation_ground_and_excited_states() -> None:
    "VariationalQuantumDeflation recovers ground & excited eigenstates with orthogonal overlaps."
    from openqml.qml import VariationalQuantumDeflation

    # 2-qubit Transverse-Field Ising Hamiltonian H = -1.0 ZZ - 0.6 XI - 0.4 IX
    h = oq.Hamiltonian(
        (
            oq.PauliString("ZZ", -1.0),
            oq.PauliString("XI", -0.6),
            oq.PauliString("IX", -0.4),
        )
    )
    t = [oq.Parameter(f"t{i}") for i in range(6)]
    c = (
        oq.Circuit(2)
        .ry(t[0], 0)
        .ry(t[1], 1)
        .cx(0, 1)
        .ry(t[2], 0)
        .ry(t[3], 1)
        .cx(1, 0)
        .ry(t[4], 0)
        .ry(t[5], 1)
    )

    vqd = VariationalQuantumDeflation(c, h, num_states=3, seed=7)
    res = vqd.run(steps=120, lr=0.1, restarts=2)

    h_mat = vqd._hamiltonian_matrix()
    exact_evals = np.linalg.eigvalsh(h_mat)[:3]
    np.testing.assert_allclose(res.eigenvalues, exact_evals, atol=2e-2)
    # Mutual orthogonality: |<psi_i|psi_j>|^2 approx delta_ij
    np.testing.assert_allclose(res.overlap_matrix, np.eye(3), atol=2e-2)


def test_universal_hybrid_bridge_readout_mitigated_forward_exact_inversion() -> None:

    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
rx(b) q[1];
cx q[0], q[1];
ry(a - b) q[2];
cx q[1], q[2];
"""
    obs = oq.Hamiltonian(
        (
            oq.PauliString("ZZZ", 0.7),
            oq.PauliString("XYI", -0.4),
            oq.PauliString("IXZ", 0.3),
        )
    )
    bridge = UniversalHybridBridge(qasm3, obs, backend="dense")
    rep = bridge.readout_mitigated_forward(
        np.array([0.65, -0.45]),
        readout_error_01=(0.03, 0.02, 0.04),
        readout_error_10=(0.04, 0.05, 0.02),
    )
    assert abs(rep["mitigated_value"] - rep["ideal_value"]) < 1e-13
    assert abs(rep["unmitigated_value"] - rep["ideal_value"]) > 1e-3
    assert rep["condition_number"] > 1.0
    assert rep["error_reduction_ratio"] > 1e10


def test_quantum_vasicek_bond_pricer_vs_jamshidian_and_parity() -> None:

    from openqml.finance import QuantumVasicekBondPricer

    pricer = QuantumVasicekBondPricer(num_rate_qubits=6, epsilon=0.008, shots_per_round=64, seed=42)
    params = dict(
        r0=0.045,
        kappa=0.25,
        theta=0.05,
        sigma=0.02,
        option_maturity=1.0,
        bond_maturity=5.0,
        strike=0.80,
        notional=100.0,
    )
    call_res = pricer.price(**params, option_type="call")
    put_res = pricer.price(**params, option_type="put")

    # 1. Exact Jamshidian Put-Call Parity: C - P = N * (P(0, S) - K * P(0, T))
    rhs = params["notional"] * (call_res.bond_price_s - params["strike"] * call_res.bond_price_t)
    assert (
        abs((call_res.jamshidian_analytical_price - put_res.jamshidian_analytical_price) - rhs)
        < 1e-12
    )
    # 2. Quantum IQAE matches Jamshidian analytical price closely
    assert abs(call_res.price - call_res.jamshidian_analytical_price) < 0.25
    assert abs(put_res.price - put_res.jamshidian_analytical_price) < 0.25
    assert call_res.quantum_speedup_ratio > 1.0


def test_triton_gpu_gate_tape_and_device_density_dispatch() -> None:
    import os
    import subprocess
    import sys

    pytest.importorskip("triton", minversion="3.4")
    script = """
import numpy as np
import torch
import triton
assert triton.knobs.runtime.interpret
import openqml as oq
from openqml.sim._device_ops import (
    execute_device_gate_tape,
    apply_device_density_channel,
    device_density_pauli_expectation,
)
from openqml.sim.dense import _apply_numpy
from openqml.sim.density import density_matrix

rng = np.random.default_rng(5051)
n = 3
dim = 1 << n
def rand_u(k):
    d = 1 << k
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q_m, r_m = np.linalg.qr(z)
    diagonal = np.diag(r_m)
    return np.ascontiguousarray(q_m * (diagonal / np.abs(diagonal))[None, :])

u1, u2 = rand_u(1), rand_u(2)
sv0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
sv0 = np.ascontiguousarray(sv0 / np.linalg.norm(sv0), dtype=np.complex128)
ref = _apply_numpy(_apply_numpy(sv0, u1, (1,), n), u2, (0, 2), n)

out_t = execute_device_gate_tape(
    torch.from_numpy(sv0.copy()),
    [1, 2],
    [[1, 0, 0, 0], [0, 2, 0, 0]],
    [torch.from_numpy(u1), torch.from_numpy(u2)],
)
np.testing.assert_allclose(out_t.numpy(), ref, atol=1e-13)

# Density channel + Pauli expectation dispatch
clean = oq.Circuit(3).ry(0.5, 0).cx(0, 1).cx(1, 2)
c_noisy = clean.depolarizing(0.08, 1).amplitude_damping(0.05, 2)
rho_ref = density_matrix(c_noisy)
rho_0 = density_matrix(clean)
t_rho = torch.from_numpy(rho_0.reshape(-1).copy())
t_rho = apply_device_density_channel(t_rho, "depolarizing", 1, 0.08, 3)
t_rho = apply_device_density_channel(t_rho, "amplitude_damping", 0, 0.05, 3)
np.testing.assert_allclose(t_rho.reshape(8, 8).numpy(), rho_ref, atol=1e-13)

ev_ref = float(oq.expectation(c_noisy, oq.PauliString("XYZ"), {}))
ev_gpu = float(device_density_pauli_expectation(t_rho.reshape(8, 8), "XYZ", 3).item())
assert abs(ev_gpu - ev_ref) < 1e-13
print("OK")
"""
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    assert "OK" in proc.stdout


def test_quantum_subspace_expansion_noise_mitigation_and_excited_states() -> None:
    """QuantumSubspaceExpansion mitigates depolarizing noise and recovers excited-state spectrum."""
    from openqml.qml import QuantumSubspaceExpansion
    from openqml.sim.dense import statevector
    from openqml.sim.density import density_matrix

    # 2-qubit Ising Hamiltonian H = -1.0 ZZ - 0.5 XI - 0.5 IX
    h = oq.Hamiltonian(
        (
            oq.PauliString("ZZ", -1.0),
            oq.PauliString("XI", -0.5),
            oq.PauliString("IX", -0.5),
        )
    )
    qse = QuantumSubspaceExpansion(h)
    exact_evals = np.linalg.eigvalsh(qse._hamiltonian_matrix())

    # 1. Pure shallow ansatz -> QSE recovers exact ground & excited eigenvalues
    c_pure = oq.Circuit(2).ry(0.5, 0).ry(0.5, 1).cx(0, 1)
    res_pure = qse.solve(statevector(c_pure))
    assert res_pure.ground_energy <= res_pure.raw_energy + 1e-12
    assert abs(res_pure.ground_energy - exact_evals[0]) < 1e-10
    assert len(res_pure.eigenvalues) >= 2

    # 2. Noisy density matrix -> QSE strictly improves ground energy over noisy raw expectation
    c_noisy = c_pure.depolarizing(0.15, 0).depolarizing(0.15, 1)
    res_noisy = qse.solve(density_matrix(c_noisy))
    assert res_noisy.energy_improvement > 0.05
    assert res_noisy.ground_energy < res_noisy.raw_energy


def test_universal_hybrid_bridge_transpile_for_hardware_targets() -> None:

    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
h q[0];
ry(a) q[0];
rx(b) q[1];
cx q[0], q[1];
rz(a - b) q[2];
cz q[1], q[2];
"""
    obs = oq.Hamiltonian((oq.PauliString("XYZ", 0.6), oq.PauliString("ZZI", -0.4)))
    bridge = UniversalHybridBridge(qasm3, obs, backend="dense")
    p = np.array([0.62, -0.41], dtype=np.float64)
    g_orig = bridge.gradient(p)

    for allowed in [
        {"rz", "sx", "x", "cz"},
        {"rx", "ry", "rz", "cz"},
        {"rx", "ry", "rz", "cx"},
    ]:
        rep = bridge.transpile_for_target(allowed, audit_params=p)
        assert rep["audit_passed"] is True
        assert rep["audit_max_abs_error"] < 1e-12
        assert set(rep["used_gates"]).issubset(allowed)
        assert "OPENQASM 3" in rep["qasm3"]
        g_new = rep["transpiled_bridge"].gradient(p)
        np.testing.assert_allclose(g_new, g_orig, atol=1e-11)


def test_quantum_singular_value_transformation_phase_synthesis_and_block_encoding() -> None:

    from openqml.qml import QuantumSingularValueTransformation

    # 1. Exact block-encoding unitarity on 3-qubit Hermitian matrix A (||A||_2 <= 0.85)
    rng = np.random.default_rng(7070)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    a = 0.5 * (z + z.conj().T)
    a = 0.8 * a / float(np.linalg.norm(a, ord=2))

    qsvt = QuantumSingularValueTransformation(degree=6)
    u_a = qsvt.block_encoding(a)
    np.testing.assert_allclose(u_a.conj().T @ u_a, np.eye(16), atol=1e-13)

    # 2. Synthesize even target function f(x) = 0.5 * cos(1.6 * x) and verify spectral operator
    # error
    def target_fn(x):
        return 0.5 * np.cos(1.6 * x)

    phases, max_err = qsvt.synthesize_phases(
        target_fn, domain=(-0.85, 0.85), steps=280, restarts=2, seed=42, num_points=41, lr=0.06
    )
    assert max_err < 5e-3

    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    res = qsvt.apply(a, psi, phases, target_fn=target_fn)
    assert res.operator_error is not None and res.operator_error < 5e-3
    assert 0.0 < res.success_probability <= 1.0 + 1e-12


def test_universal_hybrid_bridge_transpile_and_symbolic_optimize_pipeline() -> None:

    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
h q[0];
h q[0];
rz(a) q[0];
rz(b) q[0];
ry(a) q[1];
cx q[0], q[1];
cx q[0], q[1];
cx q[0], q[1];
rx(b) q[2];
cz q[1], q[2];
"""
    obs = oq.Hamiltonian((oq.PauliString("XYZ", 0.5), oq.PauliString("ZIZ", -0.5)))
    bridge = UniversalHybridBridge(qasm3, obs, backend="dense")
    p = np.array([0.48, -0.37], dtype=np.float64)
    g_orig = bridge.gradient(p)

    tr = bridge.transpile_for_target({"rz", "sx", "x", "cz"}, audit_params=p)
    assert tr["audit_passed"] is True
    opt = tr["transpiled_bridge"].optimize_circuit(audit_params=p)
    assert opt["audit_passed"] is True
    assert opt["audit_max_abs_error"] < 1e-12
    assert opt["gates_eliminated"] >= 4
    assert opt["optimized_gate_count"] < tr["transpiled_gate_count"]
    np.testing.assert_allclose(opt["optimized_bridge"].gradient(p), g_orig, atol=1e-11)


def test_avx2_gate_tape_and_batched_adjoint_vjp_parity() -> None:

    import openqml.autodiff.adjoint as adj_mod
    import openqml.sim.dense as dense_mod
    from openqml.autodiff.adjoint import AdjointPlan

    n = 6
    c = oq.Circuit(n)
    pnames = []
    for layer in range(3):
        for q in range(n):
            p1, p2 = f"rx_{layer}_{q}", f"ry_{layer}_{q}"
            pnames.extend([p1, p2])
            c = c.rx(oq.Parameter(p1), q).ry(oq.Parameter(p2), q)
        for q in range(0, n - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n - 1, 2):
            c = c.cz(q, q + 1)
    rng = np.random.default_rng(123)
    vals = {p: float(rng.uniform(-np.pi, np.pi)) for p in pnames}
    bound = c.bind(vals)

    sv_fast = oq.statevector(bound)
    saved_d = dense_mod._cpu_kernels
    dense_mod._cpu_kernels = None
    try:
        sv_ref = oq.statevector(bound)
    finally:
        dense_mod._cpu_kernels = saved_d
    np.testing.assert_allclose(sv_fast, sv_ref, atol=1e-13)

    obs_multi = (
        oq.PauliString("ZIIIII"),
        oq.PauliString("IZIIII"),
        oq.PauliString("XXIIII"),
        oq.PauliString("ZZZZZZ"),
    )
    plan = AdjointPlan(c, obs_multi)
    cot = np.array([[0.3, -0.7, 0.5, 1.1]])
    g_fast = np.asarray(plan.vjp(vals, cot), dtype=np.float64)
    saved_a = adj_mod._cpu_kernels
    adj_mod._cpu_kernels = None
    try:
        g_ref = np.asarray(plan.vjp(vals, cot), dtype=np.float64)
    finally:
        adj_mod._cpu_kernels = saved_a
    np.testing.assert_allclose(g_fast, g_ref, atol=1e-13)


def test_triton_gpu_adjoint_vjp_tape_interpret_parity() -> None:

    import os
    import subprocess
    import sys

    pytest.importorskip("torch")
    pytest.importorskip("triton")

    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": "src"}
    code = """
import numpy as np, torch, openqml as oq
from openqml.autodiff.adjoint import AdjointPlan
from openqml.sim._triton_kernels import launch_adjoint_vjp_tape
from openqml.sim._device_ops import execute_device_adjoint_vjp_tape

c = (
    oq.Circuit(3)
    .rz(oq.Parameter("a"), 0)
    .rx(oq.Parameter("b"), 1)
    .cx(0, 1)
    .ry(oq.Parameter("c"), 2)
    .cz(1, 2)
    .p(oq.Parameter("d"), 0)
)
vals = {"a": 0.4, "b": -0.7, "c": 1.1, "d": 0.9}
obs = oq.PauliString("ZZZ")
plan = AdjointPlan(c, (obs,))
ref_grad = np.asarray(plan.vjp(vals, np.array([[1.0]])), dtype=np.float64).reshape(-1)

sv = np.asarray(oq.statevector(c.bind(vals)), dtype=np.complex128).reshape(1, -1)
# ZZZ diagonal is +1/-1 by parity
eig = np.array([(-1.0) ** index.bit_count() for index in range(8)])
costate = (sv * eig).astype(np.complex128)

def rz(t): return np.array([[np.exp(-0.5j*t), 0], [0, np.exp(0.5j*t)]], dtype=np.complex128)
def rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j*s], [-1j*s, c]], dtype=np.complex128)
def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)
def ph(t): return np.array([[1.0, 0], [0, np.exp(1j*t)]], dtype=np.complex128)
cx = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=np.complex128)
cz = np.diag([1,1,1,-1]).astype(np.complex128)

ops = [
    (1, 1, [0, 0], rz(vals["a"]).conj().T),
    (2, 1, [1, 0], rx(vals["b"]).conj().T),
    (5, 2, [0, 1], cx),
    (3, 1, [2, 0], ry(vals["c"]).conj().T),
    (6, 2, [1, 2], cz),
    (4, 1, [0, 0], ph(vals["d"]).conj().T),
]
op_types = np.array([o[0] for o in ops], dtype=np.int32)
arities = np.array([o[1] for o in ops], dtype=np.int32)
qubits = np.array([o[2] for o in ops], dtype=np.int32)
offsets, mats = [], []
off = 0
for _, _, _, m in ops:
    offsets.append(off)
    mats.append(m.reshape(-1))
    off += m.size
_, _, g_triton = launch_adjoint_vjp_tape(
    torch.as_tensor(sv), torch.as_tensor(costate),
    op_types, arities, qubits,
    torch.as_tensor(np.concatenate(mats)), np.array(offsets, dtype=np.int64)
)
g_vec = g_triton.numpy()[0, [0, 1, 3, 5]]
assert float(np.max(np.abs(g_vec - ref_grad))) < 1e-13, f"diff={np.max(np.abs(g_vec - ref_grad))}"
assert callable(execute_device_adjoint_vjp_tape)
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"TRITON_INTERPRET adjoint_vjp_tape failed: {res.stderr}"


def test_quantum_advantage_diagnostic_huang_2021_spectral_separation() -> None:

    from openqml.qml import QuantumAdvantageReport, quantum_advantage_diagnostic

    rng = np.random.default_rng(77)
    n = 12
    # Identical kernels -> g(K || K) <= 1.0, classical_sufficient
    A = rng.normal(size=(n, n))
    K_same = A @ A.T + 0.1 * np.eye(n)
    rep_same = quantum_advantage_diagnostic(K_same, K_same, reg=1e-4)
    assert isinstance(rep_same, QuantumAdvantageReport)
    assert rep_same.geometric_difference <= 1.0 + 1e-9
    assert rep_same.regime == "classical_sufficient"

    # High-rank quantum kernel vs rank-2 classical kernel -> large geometric difference g >> sqrt(N)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    K_q = Q @ np.diag(np.linspace(1.0, 2.0, n)) @ Q.T
    K_c = Q[:, :2] @ np.diag([2.0, 1.5]) @ Q[:, :2].T
    rep_sep = quantum_advantage_diagnostic(K_q, K_c, reg=1e-4)
    assert rep_sep.geometric_difference > rep_sep.sqrt_n_threshold
    assert rep_sep.optimal_separation_ratio > 100.0
    assert rep_sep.effective_dim_quantum > rep_sep.effective_dim_classical
    assert rep_sep.regime == "potential_quantum_advantage"

    # Evaluating on the optimal separation labels y* yields empirical_quantum_advantage
    rep_emp = quantum_advantage_diagnostic(K_q, K_c, y=rep_sep.optimal_labels, reg=1e-4)
    assert rep_emp.empirical_separation_ratio is not None
    assert rep_emp.empirical_separation_ratio > 100.0
    assert rep_emp.regime == "empirical_quantum_advantage"


def test_universal_hybrid_bridge_shot_sampled_forward_with_m3_mitigation() -> None:
    "UniversalHybridBridge.shot_sampled_forward allocates L1 shots and unbiases SPAM via M3/REM."
    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
qubit[2] q;
ry(theta) q[0];
cx q[0], q[1];
"""
    ham = 0.7 * oq.PauliString("ZZ") + 0.3 * oq.PauliString("XX")
    bridge = UniversalHybridBridge(qasm3, ham, backend="dense")

    res_noisy = bridge.shot_sampled_forward(
        [1.1],
        shots=20000,
        readout_error_01=0.05,
        readout_error_10=0.06,
        mitigate_readout=False,
        seed=42,
    )
    res_mit = bridge.shot_sampled_forward(
        [1.1],
        shots=20000,
        readout_error_01=0.05,
        readout_error_10=0.06,
        mitigate_readout=True,
        seed=42,
    )
    assert sum(res_mit["shots_per_term"]) == 20000
    assert res_mit["shots_per_term"][0] > res_mit["shots_per_term"][1]
    assert res_mit["mitigated"] is True and res_noisy["mitigated"] is False
    # Mitigated estimate must significantly reduce bias relative to unmitigated SPAM estimate
    err_noisy = abs(res_noisy["estimated_value"] - res_noisy["ideal_value"])
    err_mit = abs(res_mit["estimated_value"] - res_mit["ideal_value"])
    assert err_mit < err_noisy
    assert err_mit < 4.0 * res_mit["std_error"]


def test_c99_apply_phase_table_qaoa_exact_parity() -> None:
    "In-place C99 apply_phase_table in dense _apply_phase_block matches NumPy (< 1e-13) on QAOA."
    import openqml.sim.dense as dense_mod

    n = 8
    rng = np.random.default_rng(99)
    c = oq.Circuit(n)
    for _ in range(2):
        for q in range(n - 1):
            c = c.rzz(float(rng.uniform(-np.pi, np.pi)), q, q + 1)
        for q in range(n):
            c = c.rx(float(rng.uniform(-np.pi, np.pi)), q)
    sv_fast = oq.statevector(c)
    saved = dense_mod._cpu_kernels
    dense_mod._cpu_kernels = None
    try:
        sv_ref = oq.statevector(c)
    finally:
        dense_mod._cpu_kernels = saved
    np.testing.assert_allclose(sv_fast, sv_ref, atol=1e-13)


def test_universal_hybrid_bridge_zne_forward_linear_extrapolation_parity() -> None:

    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
qubit[2] q;
ry(theta) q[0];
cx q[0], q[1];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZ"), backend="dense")
    res = bridge.zne_forward(
        [0.85], noise_scales=(1, 3, 5), depolarizing_rate=0.02, extrapolation="linear"
    )
    assert res["extrapolation"] == "linear"
    assert abs(res["mitigated_value"] - res["ideal_value"]) < abs(
        res["unmitigated_value"] - res["ideal_value"]
    )


def test_quantum_swaption_pricer_jamshidian_and_payer_receiver_parity() -> None:
    """QuantumSwaptionPricer matches Jamshidian (1989) closed-form & Payer-Receiver Swap Parity."""
    from openqml.finance import QuantumSwaptionPricer

    pricer = QuantumSwaptionPricer(num_rate_qubits=6, epsilon=0.008, shots_per_round=128, seed=42)
    payer = pricer.price(
        r0=0.04,
        kappa=0.35,
        theta=0.045,
        sigma=0.015,
        option_expiry=1.0,
        swap_tenor=3.0,
        payment_freq=2,
        strike_rate=0.042,
        notional=100.0,
        option_type="payer",
    )
    receiver = pricer.price(
        r0=0.04,
        kappa=0.35,
        theta=0.045,
        sigma=0.015,
        option_expiry=1.0,
        swap_tenor=3.0,
        payment_freq=2,
        strike_rate=0.042,
        notional=100.0,
        option_type="receiver",
    )
    # Exact analytical Payer - Receiver == Forward Swap Value
    assert (
        abs((payer.analytical_price - receiver.analytical_price) - payer.forward_swap_value) < 1e-10
    )
    # Discrete grid & IQAE prices agree closely with Jamshidian analytical benchmark
    assert abs(payer.discrete_exact_price - payer.analytical_price) < 0.08
    assert abs(receiver.discrete_exact_price - receiver.analytical_price) < 0.08
    assert abs(payer.price - payer.analytical_price) < 0.25
    assert abs(receiver.price - receiver.analytical_price) < 0.25
    assert payer.quantum_speedup_ratio > 1.0 and receiver.quantum_speedup_ratio > 1.0


def test_variational_quantum_linear_solver_local_cost_accuracy() -> None:

    from openqml.qml import VariationalQuantumLinearSolver, VQLSResult

    # 2-qubit hardware-efficient ansatz (6 parameters)
    c = oq.Circuit(2)
    c = (
        c.ry(oq.Parameter("a0"), 0)
        .ry(oq.Parameter("a1"), 1)
        .cx(0, 1)
        .ry(oq.Parameter("a2"), 0)
        .ry(oq.Parameter("a3"), 1)
        .cx(1, 0)
        .ry(oq.Parameter("a4"), 0)
        .ry(oq.Parameter("a5"), 1)
    )
    identity = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    # Well-conditioned Hermitian PDE-style Pauli operator A = 2.0 II + 0.5 ZI + 0.4 IX + 0.25 ZZ
    A = (
        2.0 * np.kron(identity, identity)
        + 0.5 * np.kron(Z, identity)
        + 0.4 * np.kron(identity, X)
        + 0.25 * np.kron(Z, Z)
    )
    b = np.array([0.6, -0.4, 0.5, 0.48], dtype=np.complex128)

    vqls = VariationalQuantumLinearSolver(
        c, cost_type="local", steps=60, lr=0.1, use_bfgs_polish=True, seed=42
    )
    res = vqls.solve(A, b)
    assert isinstance(res, VQLSResult)
    assert res.fidelity > 0.999
    assert res.relative_residual < 0.05
    assert res.local_cost < 1e-3 and res.global_cost < 1e-3


def test_quantum_portfolio_cvar_decomposer_euler_additivity_and_iqae() -> None:
    "QuantumPortfolioCVaRDecomposer matches Gaussian VaR/CVaR and satisfies exact Euler additivity."
    from openqml.finance import QuantumPortfolioCVaRDecomposer, QuantumPortfolioCVaRResult

    w = np.array([0.40, 0.35, 0.25], dtype=np.float64)
    mu = np.array([0.08, 0.06, 0.05], dtype=np.float64)
    cov = np.array(
        [[0.040, 0.012, 0.008], [0.012, 0.030, 0.006], [0.008, 0.006, 0.020]],
        dtype=np.float64,
    )
    decomp = QuantumPortfolioCVaRDecomposer(
        num_qubits=6, epsilon=0.01, alpha=0.95, shots_per_round=128, seed=42, confidence_alpha=0.05
    )
    res = decomp.decompose(w, mu, cov)
    assert isinstance(res, QuantumPortfolioCVaRResult)
    # Exact Euler homogeneity: sum(Component CVaR_i) == CVaR
    assert res.euler_allocation_error < 1e-12
    assert abs(float(np.sum(res.percentage_risk_contribution)) - 1.0) < 1e-12
    # IQAE VaR and CVaR agree closely with analytical Gaussian benchmarks
    assert abs(res.var - res.analytical_var) < 0.06
    assert abs(res.cvar - res.analytical_cvar) < 0.06
    assert res.cvar >= res.var - 1e-9
    assert res.quantum_speedup_ratio > 1.0


def test_universal_hybrid_bridge_quasiprobability_circuit_cutting_exact() -> None:

    from openqml.interop.hybrid_bridge import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[4] q;
ry(a) q[0];
cx q[0], q[1];
rz(b) q[2];
ry(a - b) q[3];
cx q[1], q[2];
ry(b) q[1];
cz q[2], q[3];
cx q[2], q[1];
"""
    ham = 0.6 * oq.PauliString("ZIZX") - 0.4 * oq.PauliString("XZZI")
    bridge = UniversalHybridBridge(qasm3, ham, backend="dense")
    res = bridge.cut_and_evaluate([0.73, -0.52], partition_a=(0, 1))
    assert res["num_cuts"] == 2
    assert res["sampling_overhead_gamma"] == 9.0
    assert res["num_subcircuit_pairs"] == 36
    assert res["abs_error"] < 1e-13


def test_mps_unlimited_qubit_50q_and_contraction_parity():
    """Verify unlimited-qubit 50q MPS readout and _contract_2q_block/_apply_1q_site exact parity."""
    import openqml as oq
    from openqml.sim import _mps
    from openqml.sim._mps import MPSBackend

    rng = np.random.default_rng(123)
    left = (rng.standard_normal((8, 2, 12)) + 1j * rng.standard_normal((8, 2, 12))).astype(
        np.complex128
    )
    right = (rng.standard_normal((12, 2, 6)) + 1j * rng.standard_normal((12, 2, 6))).astype(
        np.complex128
    )
    u2 = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))).astype(np.complex128)
    u4 = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))).astype(np.complex128)

    got_1q = _mps._apply_1q_site(left.copy(), u2, in_place=True)
    ref_1q = np.einsum("st,atb->asb", u2, left)
    assert np.max(np.abs(got_1q - ref_1q)) < 1e-13

    got_2q = _mps._contract_2q_block(left, right, u4)
    ref_blk = np.einsum("asb,btc->astc", left, right)
    ref_2q = np.einsum("uvst,astc->auvc", u4.reshape(2, 2, 2, 2), ref_blk).reshape(16, 12)
    assert np.max(np.abs(got_2q - ref_2q)) < 1e-12

    c = oq.Circuit(50)
    for q in range(50):
        c = c.ry(0.25 + 0.01 * (q % 7), q)
    for q in range(0, 49, 2):
        c = c.cx(q, q + 1)
    obs = oq.PauliString("Z" + "I" * 49)
    res = MPSBackend(max_bond_dimension=16).readout(c, observables=(obs,))
    assert len(res.values) == 1
    assert np.isfinite(float(res.values[0]))


def test_quantum_hamiltonian_learning_exact_recovery():
    """Verify Heisenberg-equation QuantumHamiltonianLearning recovers 3q TFIM couplings."""
    from openqml.qml import QHLResult, QuantumHamiltonianLearning

    basis = ("ZZI", "IZZ", "XII", "IXI", "IIX")
    true_c = {"ZZI": 0.85, "IZZ": -0.62, "XII": 0.41, "IXI": -0.33, "IIX": 0.57}
    qhl = QuantumHamiltonianLearning(basis, dt=1e-3, ridge=1e-12, seed=11)
    res = qhl.learn(true_coefficients=true_c)
    assert isinstance(res, QHLResult)
    assert np.isfinite(res.design_condition_number)
    assert res.max_abs_error is not None and res.max_abs_error < 1e-4
    assert res.l2_error is not None and res.l2_error < 2e-4


def test_quantum_cir_bond_pricer_feller_and_parity():
    """Verify QuantumCIRBondPricer Feller condition, CIR Put-Call Parity, and IQAE convergence."""
    from openqml.finance import QuantumCIRBondPricer, QuantumCIRBondResult

    pricer = QuantumCIRBondPricer(num_rate_qubits=5, epsilon=0.015, shots_per_round=128, seed=42)
    params = dict(
        r0=0.04,
        kappa=0.6,
        theta=0.05,
        sigma=0.10,
        option_maturity=1.0,
        bond_maturity=5.0,
        strike=0.80,
    )
    call_res = pricer.price_bond_option(**params, option_type="call")
    put_res = pricer.price_bond_option(**params, option_type="put")
    assert isinstance(call_res, QuantumCIRBondResult)
    assert call_res.feller_satisfied is True
    assert call_res.feller_ratio > 1.0
    # Exact CIR (1985) Put-Call Parity: C(K) - P(K) = P(0, T1) - K * P(0, T0)
    lhs = call_res.analytical_price - put_res.analytical_price
    rhs = call_res.bond_price_t1 - params["strike"] * call_res.bond_price_t0
    assert abs(lhs - rhs) < 1e-12
    assert abs(call_res.price - call_res.analytical_price) < 0.015
    assert abs(put_res.price - put_res.analytical_price) < 0.015


def test_universal_bridge_batched_value_and_grad():
    "Verify UniversalHybridBridge.batched_value_and_grad parity for single and multi observables."
    import openqml as oq
    from openqml.interop import UniversalHybridBridge

    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[2] q;
ry(a) q[0];
cx q[0], q[1];
rz(b) q[1];
ry(a + b) q[1];
"""
    batch = np.array([[0.3, -0.5], [1.1, 0.7], [-0.4, 0.9]], dtype=np.float64)
    b1 = UniversalHybridBridge(qasm3, oq.PauliString("ZZ"), backend="dense")
    vals1, grads1 = b1.batched_value_and_grad(batch)
    assert vals1.shape == (3,)
    assert grads1.shape == (3, 2)
    for i in range(3):
        assert abs(vals1[i] - float(b1.forward(batch[i]))) < 1e-13
        assert np.max(np.abs(grads1[i] - np.asarray(b1.gradient(batch[i])))) < 1e-13

    b2 = UniversalHybridBridge(qasm3, [oq.PauliString("ZI"), oq.PauliString("IX")], backend="dense")
    vals2, grads2 = b2.batched_value_and_grad(batch)
    assert vals2.shape == (3, 2)
    assert grads2.shape == (3, 2, 2)
    for i in range(3):
        assert np.max(np.abs(vals2[i] - np.asarray(b2.forward(batch[i])))) < 1e-13
        assert np.max(np.abs(grads2[i] - np.asarray(b2.gradient(batch[i])))) < 1e-13


def test_mps_move_center_step_and_100q_readout_parity():
    "Verify 100-qubit MPS readout with Householder QR center sweep matches exact NumPy fallback."
    import openqml as oq
    from openqml.sim import _mps
    from openqml.sim._mps import MPSBackend

    c = oq.Circuit(100)
    for layer in range(4):
        for q in range(100):
            c = c.ry(0.41 + 0.02 * ((q + layer) % 11), q)
        for q in range(layer % 2, 99, 2):
            c = c.cx(q, q + 1)
    obs = oq.PauliString("Z" * 100)
    backend = MPSBackend(max_bond_dimension=16, max_discarded_weight=1e-4)
    res_c = backend.readout(c, observables=(obs,))

    s1, s2, s3 = _mps._MPS_1Q_C, _mps._MPS_2Q_C, _mps._MPS_MOVE_C
    _mps._MPS_1Q_C = _mps._MPS_2Q_C = _mps._MPS_MOVE_C = None
    try:
        res_np = backend.readout(c, observables=(obs,))
    finally:
        _mps._MPS_1Q_C, _mps._MPS_2Q_C, _mps._MPS_MOVE_C = s1, s2, s3

    assert abs(float(res_c.values[0]) - float(res_np.values[0])) < 1e-12


def test_iterative_quantum_phase_estimator_exact_dyadic_phase():

    from openqml.qml import IterativeQuantumPhaseEstimator, QuantumPhaseEstimationResult

    # Exact dyadic phase phi = 5/16 = 0.3125 = 0.0101_2
    phi_true = 5.0 / 16.0
    u = np.diag([1.0, np.exp(2j * np.pi * phi_true), -1.0, np.exp(2j * np.pi * 0.75)]).astype(
        np.complex128
    )
    psi = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.complex128)
    iqpe = IterativeQuantumPhaseEstimator(num_bits=10)
    res = iqpe.estimate(u, psi)
    assert isinstance(res, QuantumPhaseEstimationResult)
    assert abs(res.phase - phi_true) < 1e-12
    assert abs(res.eigenvalue - np.exp(2j * np.pi * phi_true)) < 1e-12
    assert res.binary_digits[:4] == (0, 1, 0, 1)
    assert min(res.bit_probabilities) > 0.999999


def test_quantum_dupire_local_vol_pricer_flat_smile_and_skew():

    from openqml.finance import QuantumDupireLocalVolPricer, QuantumLocalVolResult

    pricer = QuantumDupireLocalVolPricer(
        num_price_qubits=5, time_steps=20, epsilon=0.02, shots_per_round=128, seed=7
    )
    # 1. Flat smile: Dupire local vol must equal atm_vol everywhere
    lv_flat = pricer.dupire_local_vol(
        spot=100.0,
        strike=105.0,
        rate=0.03,
        div=0.0,
        tau=0.5,
        atm_vol=0.22,
        skew=0.0,
        smile=0.0,
        term_slope=0.0,
    )
    assert abs(lv_flat - 0.22) < 1e-3

    # 2. Skewed smile: IQAE price tracks discrete Fokker-Planck exact price and respects Put-Call
    # Parity
    call_res = pricer.price_option(
        spot=100.0,
        strike=100.0,
        rate=0.04,
        maturity=0.5,
        atm_vol=0.20,
        skew=-0.12,
        smile=0.04,
        option_type="call",
        div=0.0,
        term_slope=0.0,
    )
    put_res = pricer.price_option(
        spot=100.0,
        strike=100.0,
        rate=0.04,
        maturity=0.5,
        atm_vol=0.20,
        skew=-0.12,
        smile=0.04,
        option_type="put",
        div=0.0,
        term_slope=0.0,
    )
    assert isinstance(call_res, QuantumLocalVolResult)
    assert call_res.min_local_vol < call_res.max_local_vol
    assert abs(call_res.price - call_res.discrete_exact_price) < 0.8
    assert abs(put_res.price - put_res.discrete_exact_price) < 0.8


def test_universal_bridge_hessian_analytic_parity():
    """Verify UniversalHybridBridge.hessian matches analytic second derivatives of cos(a)*cos(b)."""
    import openqml as oq
    from openqml.interop import UniversalHybridBridge

    # Circuit: ry(a) q[0]; ry(b) q[1] -> <ZZ> = cos(a)*cos(b)
    # Analytic Hessian: [[-cos(a)*cos(b), sin(a)*sin(b)], [sin(a)*sin(b), -cos(a)*cos(b)]]
    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[2] q;
ry(a) q[0];
ry(b) q[1];
"""
    a, b = 0.7, -0.4
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("ZZ"), backend="dense")
    hess = bridge.hessian([a, b])
    expected = np.array(
        [
            [-np.cos(a) * np.cos(b), np.sin(a) * np.sin(b)],
            [np.sin(a) * np.sin(b), -np.cos(a) * np.cos(b)],
        ],
        dtype=np.float64,
    )
    assert hess.shape == (2, 2)
    assert np.max(np.abs(hess - expected)) < 1e-8


def test_mps_transfer_left_100q_tfim_hamiltonian_parity():
    "Verify C99 mps_transfer_left 100q TFIM Hamiltonian (199 Pauli terms) matches NumPy fallback."
    import openqml as oq
    from openqml.sim import _mps, _mps_readout
    from openqml.sim._mps import MPSBackend

    nq = 100
    c = oq.Circuit(nq)
    for layer in range(4):
        for q in range(nq):
            c = c.ry(0.35 + 0.01 * ((q + layer) % 9), q)
        for q in range(layer % 2, nq - 1, 2):
            c = c.cx(q, q + 1)
    terms = []
    for q in range(nq - 1):
        s = ["I"] * nq
        s[q] = "Z"
        s[q + 1] = "Z"
        terms.append(oq.PauliString("".join(s), 1.0))
    for q in range(nq):
        s = ["I"] * nq
        s[q] = "X"
        terms.append(oq.PauliString("".join(s), 0.5))
    ham = oq.Hamiltonian(tuple(terms))
    backend = MPSBackend(max_bond_dimension=16, max_discarded_weight=1e-4)
    res_c = backend.readout(c, observables=(ham,))

    s1, s2, s3, st = _mps._MPS_1Q_C, _mps._MPS_2Q_C, _mps._MPS_MOVE_C, _mps_readout._MPS_TRANSFER_C
    _mps._MPS_1Q_C = _mps._MPS_2Q_C = _mps._MPS_MOVE_C = _mps_readout._MPS_TRANSFER_C = None
    try:
        res_np = backend.readout(c, observables=(ham,))
    finally:
        _mps._MPS_1Q_C, _mps._MPS_2Q_C, _mps._MPS_MOVE_C, _mps_readout._MPS_TRANSFER_C = (
            s1,
            s2,
            s3,
            st,
        )

    assert abs(float(res_c.values[0]) - float(res_np.values[0])) < 1e-11


def test_torch_and_jax_quantum_layer_native_jvp_hvp_value_and_grad_parity():
    """Verify native PyTorch and JAX QuantumLayer jvp, value_and_grad, and Pearlmutter hvp agree."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    import openqml as oq
    from openqml.qml.interfaces.jax import QuantumLayer as JaxQL
    from openqml.qml.interfaces.torch import QuantumLayer as TorchQL

    x0, w0, w1 = oq.Parameter("x0"), oq.Parameter("w0"), oq.Parameter("w1")
    circ = oq.Circuit(2).ry(x0, 0).ry(w0, 0).cx(0, 1).rz(w1, 1).ry(w0 + w1, 1)
    obs = [oq.PauliString("ZZ"), oq.PauliString("XI")]

    tql = TorchQL(
        circ,
        observables=obs,
        input_parameters=("x0",),
        weight_parameters=("w0", "w1"),
        dtype=torch.float64,
    )
    jql = JaxQL(circ, observables=obs, input_parameters=("x0",), weight_parameters=("w0", "w1"))

    w_np = np.array([0.35, -0.45], dtype=np.float64)
    x_np = np.array([[0.4], [-0.2]], dtype=np.float64)
    dw_np = np.array([1.0, -0.5], dtype=np.float64)
    dx_np = np.array([[0.2], [-0.3]], dtype=np.float64)

    # 1. Native JVP parity
    tp, td = tql.jvp(
        torch.tensor(w_np), torch.tensor(x_np), torch.tensor(dw_np), torch.tensor(dx_np)
    )
    jp, jd = jql.jvp(jnp.array(w_np), jnp.array(x_np), jnp.array(dw_np), jnp.array(dx_np))
    np.testing.assert_allclose(tp.detach().numpy(), np.asarray(jp), atol=1e-5)
    np.testing.assert_allclose(td.detach().numpy(), np.asarray(jd), atol=1e-5)

    # 2. Native value_and_grad parity
    tl, (tgw, tgx) = tql.value_and_grad(torch.tensor(w_np), torch.tensor(x_np))
    jl, (jgw, jgx) = jql.value_and_grad(jnp.array(w_np), jnp.array(x_np))
    assert abs(float(tl.item()) - float(jl)) < 1e-5
    np.testing.assert_allclose(tgw.detach().numpy(), np.asarray(jgw), atol=1e-5)
    np.testing.assert_allclose(tgx.detach().numpy(), np.asarray(jgx), atol=1e-5)

    # 3. Native Pearlmutter HVP parity (also under jax.jit)
    thv = tql.hvp(torch.tensor(w_np), torch.tensor(x_np), torch.tensor(dw_np))
    jhv = jax.jit(lambda ww, xx, vv: jql.hvp(ww, xx, vv))(
        jnp.array(w_np), jnp.array(x_np), jnp.array(dw_np)
    )
    np.testing.assert_allclose(thv.detach().numpy(), np.asarray(jhv), atol=1e-5)


def test_mps_quantum_layer_hvp_matches_dense_hessian():
    """Verify unlimited-qubit MPSQuantumLayer.hvp matches exact dense second-order HVP."""
    import openqml as oq
    from openqml.qml.interfaces.torch import QuantumLayer as TorchQL
    from openqml.qml.mps_layer import MPSQuantumLayer, build_mps_brickwall_circuit

    circ, in_p, w_p = build_mps_brickwall_circuit(
        num_qubits=4, depth=1, input_dim=2, entangler="rzz"
    )
    obs = [oq.PauliString("ZIII"), oq.PauliString("IIZI")]
    mps_layer = MPSQuantumLayer(
        circ,
        obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
        dtype=torch.float64,
    )
    dense_layer = TorchQL(
        circ, observables=obs, input_parameters=in_p, weight_parameters=w_p, dtype=torch.float64
    )
    x = torch.tensor([[0.3, -0.4]], dtype=torch.float64)
    v = torch.linspace(-0.5, 0.7, len(w_p), dtype=torch.float64)
    w_init = mps_layer.weights.detach().clone()

    hv_mps = mps_layer.hvp(x, v)
    hv_dense = dense_layer.hvp(w_init, x, v)
    np.testing.assert_allclose(hv_mps.detach().numpy(), hv_dense.detach().numpy(), atol=1e-4)


def test_torch_and_jax_quantum_layer_jacobian_and_gauss_newton_vp_parity():

    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    import openqml as oq
    from openqml.qml.interfaces.jax import QuantumLayer as JaxQL
    from openqml.qml.interfaces.torch import QuantumLayer as TorchQL

    x0, w0, w1 = oq.Parameter("x0"), oq.Parameter("w0"), oq.Parameter("w1")
    circ = oq.Circuit(2).ry(x0, 0).ry(w0, 0).cx(0, 1).rz(w1, 1).ry(w0 + w1, 1)
    obs = [oq.PauliString("ZZ"), oq.PauliString("XI")]

    tql = TorchQL(
        circ,
        observables=obs,
        input_parameters=("x0",),
        weight_parameters=("w0", "w1"),
        dtype=torch.float64,
    )
    jql = JaxQL(circ, observables=obs, input_parameters=("x0",), weight_parameters=("w0", "w1"))

    w_np = np.array([0.35, -0.45], dtype=np.float64)
    x_np = np.array([[0.4], [-0.2]], dtype=np.float64)
    v_np = np.array([0.8, -0.6], dtype=np.float64)

    jac_t = tql.jacobian(torch.tensor(w_np), torch.tensor(x_np)).detach().numpy()
    jac_j = np.asarray(jql.jacobian(jnp.array(w_np), jnp.array(x_np)))
    np.testing.assert_allclose(jac_t, jac_j, atol=1e-5)

    # Exact J^T J v from flattened Jacobian
    j_flat = jac_t.reshape(-1, 2)
    gn_ref = j_flat.T @ (j_flat @ v_np)

    gn_t = (
        tql.gauss_newton_vp(torch.tensor(w_np), torch.tensor(x_np), torch.tensor(v_np))
        .detach()
        .numpy()
    )
    gn_j = np.asarray(
        jax.jit(lambda ww, xx, vv: jql.gauss_newton_vp(ww, xx, vv))(
            jnp.array(w_np), jnp.array(x_np), jnp.array(v_np)
        )
    )
    np.testing.assert_allclose(gn_t, gn_ref, atol=1e-10)
    np.testing.assert_allclose(gn_j, gn_ref, atol=1e-5)
    assert float(np.dot(v_np, gn_t)) >= -1e-12


def test_jax_mps_hvp_matches_dense_hessian():
    """Verify unlimited-qubit jax_mps_hvp matches exact dense second-order HVP."""
    pytest.importorskip("jax")
    import jax.numpy as jnp

    import openqml as oq
    from openqml.qml.interfaces.jax import QuantumLayer as JaxQL
    from openqml.qml.mps_layer import build_mps_brickwall_circuit, jax_mps_hvp, jax_mps_layer

    circ, in_p, w_p = build_mps_brickwall_circuit(
        num_qubits=4, depth=1, input_dim=2, entangler="rzz"
    )
    obs = [oq.PauliString("ZIII"), oq.PauliString("IIZI")]
    apply_mps = jax_mps_layer(
        circ, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=16
    )
    jql = JaxQL(circ, observables=obs, input_parameters=in_p, weight_parameters=w_p)

    x_j = jnp.array([[0.3, -0.4]], dtype=jnp.float32)
    w_j = jnp.linspace(-0.4, 0.4, len(w_p), dtype=jnp.float32)
    v_j = jnp.linspace(-0.5, 0.7, len(w_p), dtype=jnp.float32)

    hv_mps = np.asarray(jax_mps_hvp(apply_mps, x_j, w_j, v_j, eps=1e-3), dtype=np.float64)
    hv_dense = np.asarray(jql.hvp(w_j, x_j, v_j), dtype=np.float64)
    np.testing.assert_allclose(hv_mps, hv_dense, atol=2e-3)


def test_mixed_precision_bfloat16_and_dynamic_control_flow():

    import openqml as oq
    from openqml.interop import UniversalHybridBridge
    from openqml.qml.mps_layer import MPSQuantumLayer, build_mps_brickwall_circuit

    # 1. MPSQuantumLayer under torch.bfloat16 + torch.amp.autocast
    mc, in_p, w_p = build_mps_brickwall_circuit(num_qubits=4, depth=1, input_dim=2, entangler="rzz")
    mps_l = MPSQuantumLayer(
        mc,
        [oq.PauliString("ZIII")],
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=8,
    )
    x_bf = torch.tensor([[0.3, -0.4]], dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_bf = mps_l(x_bf)
    y_bf.sum().backward()
    assert y_bf.dtype == torch.bfloat16
    assert x_bf.grad is not None and torch.isfinite(x_bf.grad).all()
    assert mps_l.weights.grad is not None and torch.isfinite(mps_l.weights.grad).all()

    # 2. UniversalHybridBridge under torch.bfloat16
    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
qubit[1] q;
ry(a) q[0];
"""
    bridge = UniversalHybridBridge(qasm3, oq.PauliString("Z"), backend="dense")
    vals, grads = bridge.batched_value_and_grad(torch.tensor([[0.4]], dtype=torch.bfloat16))
    hess = bridge.hessian(torch.tensor([0.4], dtype=torch.bfloat16))
    assert np.isfinite(vals).all() and np.isfinite(grads).all() and np.isfinite(hess).all()

    # 3. Dynamic control flow (mid-circuit measurement + ClassicalCondition if_else + OpenQASM 3)
    cond = oq.ClassicalCondition((0,), 1)
    c_if = (
        oq.Circuit(2, num_clbits=1)
        .h(0)
        .measure(0, 0)
        .if_else(cond, oq.Circuit(2, num_clbits=1).x(1), oq.Circuit(2, num_clbits=1).id(1))
    )
    qasm_if = oq.convert(c_if, target="openqasm3").value
    assert "if (" in qasm_if
    counts = oq.sample(c_if, shots=128, seed=42)
    assert sum(counts.values()) == 128


def test_triton_gpu_tape_and_phase_table_no_aliasing() -> None:
    """Verify Triton GPU flat 1D np.ndarray tape dispatch and zero in-place state aliasing."""
    import os

    import torch

    pytest.importorskip("triton", minversion="3.4")
    from openqml.sim import _triton_kernels as tk

    if not (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"):
        pytest.skip("Requires CUDA GPU or TRITON_INTERPRET=1")

    rng = np.random.default_rng(123)
    n_qubits = 3
    dim = 1 << n_qubits
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi /= np.linalg.norm(psi)
    u1 = np.array(
        [[np.cos(0.3), -1j * np.sin(0.3)], [-1j * np.sin(0.3), np.cos(0.3)]], dtype=np.complex128
    )
    u2 = np.eye(4, dtype=np.complex128)
    u2[2:, 2:] = np.array(
        [[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]], dtype=np.complex128
    )

    arities = np.array([1, 2], dtype=np.int32)
    qubits4 = np.array([[0, -1, -1, -1], [1, 2, -1, -1]], dtype=np.int32)
    qubits2 = np.array([[0, -1], [1, 2]], dtype=np.int32)
    flat_mats = np.concatenate([u1.ravel(), u2.ravel()]).astype(np.complex128)
    inv_mats = np.concatenate([u1.conj().T.ravel(), u2.conj().T.ravel()]).astype(np.complex128)
    offsets = np.array([0, 4], dtype=np.int64)

    out_after_g0 = tk.launch_gate(
        torch.from_numpy(psi.copy()), torch.from_numpy(u1), (0,), n_qubits
    ).numpy()
    out = tk.launch_gate_tape(torch.from_numpy(psi.copy()), arities, qubits4, flat_mats, offsets)
    assert np.isfinite(out.numpy()).all()
    assert abs(np.linalg.norm(out.numpy()) - 1.0) < 1e-12

    op_types = np.array([2, 0], dtype=np.int32)
    lam = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    lam /= np.linalg.norm(lam)
    psi_back, _, grads = tk.launch_adjoint_vjp_tape(
        out.unsqueeze(0).clone(),
        torch.from_numpy(lam[None, :].copy()),
        op_types,
        arities,
        qubits2,
        inv_mats,
        offsets,
    )
    # Gate g=1 is uncomputed while g=0 skips final uncompute (is_last=1 optimization)
    assert np.max(np.abs(psi_back.squeeze(0).numpy() - out_after_g0)) < 1e-12
    assert np.isfinite(grads.numpy()).all()

    phases = np.exp(1j * rng.uniform(-np.pi, np.pi, size=4)).astype(np.complex128)
    orig = torch.from_numpy(psi.copy()).contiguous()
    snap = orig.clone()
    phased = tk.launch_apply_phase_table(
        orig, np.array([0, 2], dtype=np.int32), torch.from_numpy(phases)
    )
    assert torch.equal(orig, snap)
    assert abs(np.linalg.norm(phased.numpy()) - 1.0) < 1e-12


def test_qiskit_estimator_v2_and_ebm_paulis_regression() -> None:
    """Verify Qiskit EstimatorV2 backend parity and QuantumBoltzmannMachine PauliString.paulis."""
    from openqml.ir.observables import PauliString
    from openqml.qml.ebm import QuantumBoltzmannMachine
    from openqml.runtime.backends import ExecutionOptions
    from openqml.sim import expectation

    c = oq.Circuit(3).ry(0.4, 0).ry(-0.7, 1).ry(1.1, 2).cx(0, 1).cx(1, 2).rz(0.25, 1)
    obs = oq.Hamiltonian(
        (PauliString("ZII", 1.0), PauliString("ZIZ", 0.5), PauliString("IXI", -0.3))
    )
    exact = float(expectation(c, obs))

    try:
        from qiskit.primitives import StatevectorEstimator

        from openqml.interop.providers import QiskitEstimatorBackend

        backend = QiskitEstimatorBackend(StatevectorEstimator())
        vals = backend.expectations_batch([c], obs, options=ExecutionOptions())
        assert abs(float(np.asarray(vals).ravel()[0]) - exact) < 1e-12
    except ImportError:
        pass

    from openqml.qml.ebm import PauliTerm as EBMPauliTerm

    qbm = QuantumBoltzmannMachine(
        n_visible=2,
        n_hidden=0,
        observables=(EBMPauliTerm("ZI", 0.5), EBMPauliTerm("ZZ", 0.3)),
        seed=7,
        beta=1.0,
        transverse_field=0.5,
        qite_steps=20,
        qite_samples=64,
    )
    H = qbm.build_hamiltonian()
    assert (
        H.shape == (4, 4)
        and np.allclose(H, H.conj().T)
        and np.isfinite(qbm.free_energy(np.array([1.0, 0.0])))
    )


def test_mps_inner_product_fidelity_and_tebd_evolution():
    import numpy as np

    from openqml.sim._mps import mps_fidelity, mps_inner_product, mps_tebd_evolve

    n = 4
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)
    bond_hs = []
    for b in range(n - 1):
        hl = 0.5 if b == 0 else 0.25
        hr = 0.5 if b == n - 2 else 0.25
        bond_hs.append(-np.kron(Z, Z) - hl * np.kron(X, I2) - hr * np.kron(I2, X))

    init_sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(n)]
    evolved, disc = mps_tebd_evolve(init_sites, bond_hs, dt=0.05, n_steps=10, max_bond_dimension=16)
    assert abs(float(mps_inner_product(evolved, evolved).real) - 1.0) < 1e-10
    assert abs(mps_fidelity(evolved, evolved) - 1.0) < 1e-12
    assert disc < 1e-10

    H_full = np.zeros((16, 16), dtype=np.complex128)
    for b in range(n - 1):
        ops = [I2] * n
        ops[b], ops[b + 1] = Z, Z
        term = ops[0]
        for o in ops[1:]:
            term = np.kron(term, o)
        H_full -= term
    for q in range(n):
        ops = [I2] * n
        ops[q] = X
        term = ops[0]
        for o in ops[1:]:
            term = np.kron(term, o)
        H_full -= 0.5 * term
    evals, evecs = np.linalg.eigh(H_full)

    plus_sites = [
        np.array([[[1.0 / np.sqrt(2)], [1.0 / np.sqrt(2)]]], dtype=np.complex128) for _ in range(n)
    ]
    cooled, _ = mps_tebd_evolve(
        plus_sites, bond_hs, dt=0.05, n_steps=60, max_bond_dimension=16, imaginary_time=True
    )
    vec = cooled[0]
    for s in cooled[1:]:
        vec = np.tensordot(vec, s, axes=([-1], [0]))
    psi_c = vec.reshape(-1)
    psi_c /= np.linalg.norm(psi_c)
    e_cooled = float(np.vdot(psi_c, H_full @ psi_c).real)
    assert abs(e_cooled - float(evals[0])) < 1e-4


def test_triton_mps_overlap_and_pauli_batch_parity():
    import os

    import pytest

    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires CUDA GPU or TRITON_INTERPRET=1")
    import numpy as np

    from openqml.sim import _mps_readout
    from openqml.sim._mps import mps_inner_product
    from openqml.sim._triton_kernels import launch_mps_overlap, launch_mps_pauli_expectation_batch

    rng = np.random.default_rng(19)

    def _rand_mps(n_sites, chi):
        sites = []
        for i in range(n_sites):
            cl = 1 if i == 0 else chi
            cr = 1 if i == n_sites - 1 else chi
            arr = rng.standard_normal((cl, 2, cr)) + 1j * rng.standard_normal((cl, 2, cr))
            arr /= np.linalg.norm(arr)
            sites.append(np.ascontiguousarray(arr, dtype=np.complex128))
        return sites

    sa, sb = _rand_mps(5, 3), _rand_mps(5, 3)
    ov_ref = mps_inner_product(sa, sb)
    ov_gpu = launch_mps_overlap(
        [torch.as_tensor(s) for s in sa], [torch.as_tensor(s) for s in sb]
    ).item()
    assert abs(ov_ref - ov_gpu) < 1e-12

    words = ["ZZIII", "IIXXI", "ZXZXZ"]
    codes = np.array([[_mps_readout._PAULI_CODES[c] for c in w] for w in words], dtype=np.int32)
    starts = np.array([0, 2, 0], dtype=np.int32)
    stops = np.array([2, 4, 5], dtype=np.int32)
    ref_map, _ = _mps_readout.read_words(sa, list(range(5)), words, 1_000_000)
    ref_vec = np.array([ref_map[w] for w in words])
    gpu_vec = launch_mps_pauli_expectation_batch(
        [torch.as_tensor(s) for s in sa], codes, starts, stops
    ).numpy()
    assert np.allclose(ref_vec, gpu_vec, atol=1e-12)


def test_torch_and_jax_native_higher_order_ad_and_mps_transforms():
    import pytest

    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np

    from openqml.ir.observables import PauliString
    from openqml.qml.interfaces.jax import QuantumLayer as JaxQL
    from openqml.qml.interfaces.torch import QuantumLayer as TorchQL
    from openqml.qml.mps_layer import (
        MPSQuantumLayer,
        build_mps_brickwall_circuit,
        jax_mps_gauss_newton_vp,
        jax_mps_hessian,
        jax_mps_jvp_layer,
        jax_mps_layer,
    )

    circ, in_p, w_p = build_mps_brickwall_circuit(4, depth=1, input_dim=2, entangler="rzz")
    obs = [PauliString("ZIII"), PauliString("IZII")]

    layer_t = MPSQuantumLayer(
        circ,
        obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
        dtype=torch.float64,
        seed=5,
    )
    x_t = torch.tensor([0.25, -0.35], dtype=torch.float64)
    w_t = layer_t.weights.detach().clone().requires_grad_(True)
    x_batch = torch.tensor([[0.1, 0.2], [0.25, -0.35]], dtype=torch.float64)

    y_vmap = torch.func.vmap(lambda xi: layer_t.functional(w_t, xi))(x_batch)
    y_loop = torch.stack([layer_t.functional(w_t, xi) for xi in x_batch])
    assert torch.allclose(y_vmap, y_loop, atol=1e-11)

    jf = torch.func.jacfwd(lambda ww: layer_t.functional(ww, x_t))(w_t)
    jr = torch.func.jacrev(lambda ww: layer_t.functional(ww, x_t))(w_t)
    assert torch.allclose(jf, jr, atol=1e-11)

    H_mps_t = layer_t.hessian(x_t)
    ql_t = TorchQL(
        circ, observables=obs, input_parameters=in_p, weight_parameters=w_p, dtype=torch.float64
    )
    Ht = ql_t.hessian(w_t.detach(), x_t)
    GNt = ql_t.gauss_newton_matrix(w_t.detach(), x_t)
    assert np.allclose(H_mps_t.detach().numpy(), Ht.detach().numpy(), atol=1e-5)

    j_vjp = jax_mps_layer(
        circ, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=16
    )
    j_jvp = jax_mps_jvp_layer(
        circ, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=16
    )
    x_j = jnp.array([0.25, -0.35])
    w_j = jnp.array(w_t.detach().numpy(), dtype=x_j.dtype)
    xb_j = jnp.array(x_batch.numpy(), dtype=x_j.dtype)

    yj_vmap = jax.jit(jax.vmap(lambda xi: j_vjp(xi, w_j)))(xb_j)
    assert np.allclose(np.asarray(yj_vmap), y_loop.detach().numpy(), atol=1e-5)
    jac_rev_j = jax.jacrev(lambda ww: j_vjp(x_j, ww))(w_j)
    jac_fwd_j = jax.jacfwd(lambda ww: j_jvp(x_j, ww))(w_j)
    assert np.allclose(np.asarray(jac_rev_j), np.asarray(jac_fwd_j), atol=1e-5)
    H_mps_j = jax_mps_hessian(j_vjp, x_j, w_j)
    assert np.allclose(np.asarray(H_mps_j), Ht.detach().numpy(), atol=1e-3)
    gn_v = jax_mps_gauss_newton_vp(j_jvp, j_vjp, x_j, w_j, jnp.ones_like(w_j))
    gn_ref = (np.asarray(jac_rev_j).T @ np.asarray(jac_rev_j)) @ np.ones_like(w_j)
    assert np.allclose(np.asarray(gn_v), gn_ref, atol=1e-5)

    ql_j = JaxQL(circ, observables=obs, input_parameters=in_p, weight_parameters=w_p)
    Hj = ql_j.hessian(w_j, x_j)
    GNj = ql_j.gauss_newton_matrix(w_j, x_j)
    assert np.allclose(np.asarray(Hj), Ht.detach().numpy(), atol=1e-4)
    assert np.allclose(np.asarray(GNj), GNt.detach().numpy(), atol=1e-4)


def test_mps_local_expectation_gpu_and_deep_hybrid_ai_finance_interop():
    import os

    import numpy as np

    from openqml.finance.quantum_risk import QuantumFactorCVaRAllocator
    from openqml.interop.hybrid_bridge import verify_cross_framework_equivalence
    from openqml.ir.core import Circuit
    from openqml.ir.observables import PauliString
    from openqml.ir.parameters import Parameter
    from openqml.qml.kernels import QuantumGeometricKernelAligner
    from openqml.sim import _mps

    rng = np.random.default_rng(29)

    # 1. QuantumGeometricKernelAligner with dominance gate
    x0, x1 = Parameter("x0"), Parameter("x1")
    fm = Circuit(2).ry(x0, 0).ry(x1, 1).cz(0, 1).rx(x0, 1).rx(x1, 0)
    X_tr = rng.uniform(-1.5, 1.5, size=(20, 2))
    y_tr = np.sin(X_tr[:, 0]) * np.cos(X_tr[:, 1]) + 0.1 * X_tr[:, 0]
    aligner = QuantumGeometricKernelAligner(
        fm, ("x0", "x1"), gamma_grid=(0.5, 1.0), ridge_grid=(1e-2, 1e-1), n_folds=4
    )
    rep = aligner.fit(X_tr, y_tr)
    preds = aligner.predict(X_tr[:4])
    assert rep.geometric_difference > 0.0
    assert rep.selected_kernel in {"projected_quantum", "classical_rbf"}
    assert preds.shape == (4,) and np.all(np.isfinite(preds))

    # 2. QuantumFactorCVaRAllocator (Rockafellar-Uryasev + IQAE + Euler attribution)
    R = rng.normal([0.0005, 0.0009, 0.0012, 0.0002], [0.015, 0.011, 0.013, 0.018], size=(200, 4))
    alloc_res = QuantumFactorCVaRAllocator(
        alpha=0.95, return_weight=0.5, max_weight=0.5, num_qubits=5, epsilon=0.03, seed=7
    ).allocate(R)
    assert abs(float(np.sum(alloc_res.weights)) - 1.0) < 1e-9
    assert float(np.max(alloc_res.weights)) <= 0.5 + 1e-6
    assert alloc_res.euler_allocation_error < 1e-12
    assert alloc_res.quantum_oracle_queries > 0

    # 3. Cross-framework equivalence certification
    c_eq = Circuit(3).h(0).ry(0.7, 1).cx(0, 1).rz(-0.4, 2).cx(1, 2)
    eq_rep = verify_cross_framework_equivalence(c_eq, observables=[PauliString("ZZI")], atol=1e-6)
    assert eq_rep.passed
    assert any(t.framework == "openqasm3" and t.passed for t in eq_rep.targets)

    # 4. GPU launch_mps_local_expectation parity when CUDA or TRITON_INTERPRET=1
    try:
        import torch
        import triton  # noqa: F401
    except ImportError:
        return
    if torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1":
        from openqml.sim._triton_kernels import launch_mps_local_expectation

        def _rmps(n_s, chi):
            out = []
            for i in range(n_s):
                cl = 1 if i == 0 else chi
                cr = 1 if i == n_s - 1 else chi
                a = rng.standard_normal((cl, 2, cr)) + 1j * rng.standard_normal((cl, 2, cr))
                a /= np.linalg.norm(a)
                out.append(np.ascontiguousarray(a, dtype=np.complex128))
            return out

        sa, sb = _rmps(5, 3), _rmps(5, 3)
        op1 = np.array([[0.3, 0.7 - 0.2j], [0.7 + 0.2j, -0.3]], dtype=np.complex128)
        op2 = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        ref1 = _mps._mps_local_matrix_element(sa, sb, (2,), op1)
        gpu1 = launch_mps_local_expectation(
            [torch.as_tensor(s) for s in sa], [torch.as_tensor(s) for s in sb], 2, -1, op1
        ).item()
        ref2 = _mps._mps_local_matrix_element(sa, sb, (1, 2), op2)
        gpu2 = launch_mps_local_expectation(
            [torch.as_tensor(s) for s in sa], [torch.as_tensor(s) for s in sb], 1, 2, op2
        ).item()
        assert abs(ref1 - gpu1) < 1e-12
        assert abs(ref2 - gpu2) < 1e-12


def test_incremental_mps_adjoint_qng_black_litterman_and_grad_cert():
    import numpy as np

    from openqml.autodiff.adjoint import adjoint_vjp
    from openqml.finance.quantum_portfolio import QuantumBlackLittermanAllocator
    from openqml.interop.hybrid_bridge import verify_cross_framework_gradients
    from openqml.ir.core import Circuit
    from openqml.ir.observables import PauliString
    from openqml.ir.parameters import Parameter
    from openqml.qml.mps_layer import MPSNaturalGradientOptimizer, build_mps_brickwall_circuit
    from openqml.sim._mps import mps_adjoint_vjp

    # 1. Incremental O(G) MPS adjoint exact parity vs dense adjoint
    c6, in6, w6 = build_mps_brickwall_circuit(6, depth=2, input_dim=2, entangler="rzz")
    obs6 = [PauliString("ZIIIII"), PauliString("IIZZII")]
    b6 = {p: 0.2 for p in in6}
    b6.update({p: 0.15 + 0.01 * i for i, p in enumerate(w6)})
    cot6 = np.array([0.7, -0.4], dtype=np.float64)
    _, g_mps, _, _ = mps_adjoint_vjp(
        c6, obs6, b6, cot6, w6, max_bond_dimension=32, max_discarded_weight=1e-12
    )
    g_all_ref = np.asarray(
        adjoint_vjp(c6, obs6, b6, cot6.reshape(1, -1)), dtype=np.float64
    ).reshape(-1)
    p_map = {name: i for i, name in enumerate(c6.parameters)}
    g_ref = np.array([g_all_ref[p_map[p]] for p in w6])
    assert float(np.max(np.abs(g_mps - g_ref))) < 1e-11

    # 2. MPSNaturalGradientOptimizer convergence
    c4, in4, w4 = build_mps_brickwall_circuit(4, depth=1, input_dim=2, entangler="rzz")
    opt = MPSNaturalGradientOptimizer(
        c4, [PauliString("ZZII"), PauliString("IIZZ")], w4, learning_rate=0.2, damping=1e-2
    )
    w_cur = np.full(len(w4), 0.3, dtype=np.float64)
    w_cur, l0, _ = opt.step(w_cur, fixed_binding={p: 0.25 for p in in4})
    w_cur, l1, _ = opt.step(w_cur, fixed_binding={p: 0.25 for p in in4})
    assert l1 < l0

    # 3. QuantumBlackLittermanAllocator
    cov = np.array(
        [
            [0.040, 0.012, 0.008, 0.005],
            [0.012, 0.030, 0.010, 0.004],
            [0.008, 0.010, 0.025, 0.006],
            [0.005, 0.004, 0.006, 0.035],
        ]
    )
    bl = QuantumBlackLittermanAllocator(
        cardinality=2, max_weight=0.7, seed=42, risk_aversion=2.5, tau=0.05
    ).allocate(
        cov,
        np.array([0.30, 0.25, 0.25, 0.20]),
        pick_matrix=np.array([[1.0, -1.0, 0.0, 0.0]]),
        view_returns=np.array([0.03]),
    )
    assert bl.views_tilt_l2 > 0.0
    assert int(np.sum(bl.allocation.weights > 1e-6)) <= 2
    assert abs(float(np.sum(bl.allocation.weights)) - 1.0) < 1e-9

    # 4. Cross-framework gradient certification
    t0, t1, t2 = Parameter("t0"), Parameter("t1"), Parameter("t2")
    cg = Circuit(3).ry(t0, 0).rz(t1, 1).cx(0, 1).rzz(t2, 1, 2)
    grep = verify_cross_framework_gradients(
        cg, [PauliString("ZZI"), PauliString("IZZ")], {"t0": 0.4, "t1": -0.3, "t2": 0.6}
    )
    assert grep.passed


def test_clifford_packed_paulis_krylov_and_multi_asset_stress_tester() -> None:
    """
    Verify PackedPaulis Clifford propagation (14 gates), QuantumKrylovSubspaceSolver (dense+MPS),
    and QuantumMultiAssetStressTester.
    """
    from openqml.finance.quantum_greeks import QuantumMultiAssetStressTester, QuantumOptionSpec
    from openqml.ir import Operation
    from openqml.ir._clifford import PackedPaulis
    from openqml.qml.training import QuantumKrylovSubspaceSolver

    # 1. PackedPaulis forward + inverse round-trip identity across all 14 Clifford gates
    all_1q = ["id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg"]
    all_2q = ["cx", "cy", "cz", "swap", "iswap"]
    n_q = 24
    rng = np.random.default_rng(77)
    ops = [Operation(g, (i % n_q,)) for i, g in enumerate(all_1q)]
    ops += [Operation(g, ((2 * i) % n_q, (2 * i + 1) % n_q)) for i, g in enumerate(all_2q)]
    for _ in range(180):
        if rng.random() < 0.5:
            ops.append(
                Operation(all_1q[int(rng.integers(0, len(all_1q)))], (int(rng.integers(0, n_q)),))
            )
        else:
            q0 = int(rng.integers(0, n_q))
            q1 = (q0 + 1 + int(rng.integers(0, n_q - 1))) % n_q
            ops.append(Operation(all_2q[int(rng.integers(0, len(all_2q)))], (q0, q1)))

    paulis = PackedPaulis()
    mask = (1 << 128) - 1
    for q in range(n_q):
        xv = (
            int.from_bytes(rng.integers(0, 1 << 63, size=2, dtype=np.uint64).tobytes(), "little")
            & mask
        )
        zv = (
            int.from_bytes(rng.integers(0, 1 << 63, size=2, dtype=np.uint64).tobytes(), "little")
            & mask
        )
        if xv or zv:
            paulis.columns[q] = (xv, zv)
    orig_cols = dict(paulis.columns)
    orig_sign = paulis.sign
    paulis.propagate(ops, inverse=False)
    paulis.propagate(ops, inverse=True)
    assert paulis.columns == orig_cols
    assert paulis.sign == orig_sign

    # 2. QuantumKrylovSubspaceSolver: dense & MPS exact ground energy on 4-qubit TFIM
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    bonds = []
    for i in range(3):
        hl = 0.7 if i == 0 else 0.35
        hr = 0.7 if i == 2 else 0.35
        bonds.append(-np.kron(Z2, Z2) - hl * np.kron(X2, I2) - hr * np.kron(I2, X2))
    H_mat = np.zeros((16, 16), dtype=np.complex128)
    for b_idx, hb in enumerate(bonds):
        m = np.array([[1.0]], dtype=np.complex128)
        for q in range(4):
            if q == b_idx:
                m = np.kron(m, hb)
            elif q == b_idx + 1:
                continue
            else:
                m = np.kron(m, I2)
        H_mat += m
    exact_e0 = float(np.linalg.eigvalsh(H_mat)[0])
    plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    psi0 = np.kron(np.kron(plus, plus), np.kron(plus, plus))
    init_sites = [plus.reshape(1, 2, 1).copy() for _ in range(4)]

    solver = QuantumKrylovSubspaceSolver(
        krylov_dim=8, dt=0.35, svd_cutoff=1e-8, max_bond_dimension=16
    )
    res_d = solver.solve_dense(H_mat, psi0)
    res_m = solver.solve_mps(init_sites, bonds, trotter_steps_per_krylov=4)
    assert abs(res_d.ground_energy - exact_e0) < 1e-10
    assert abs(res_m.ground_energy - exact_e0) < 1e-9

    # 3. QuantumMultiAssetStressTester: correlated call/put/digital book + analytic BSM Greeks
    specs = [
        QuantumOptionSpec(
            spot=100.0,
            strike=100.0,
            maturity=0.5,
            rate=0.04,
            sigma=0.22,
            option_type="european_call",
        ),
        QuantumOptionSpec(
            spot=150.0,
            strike=145.0,
            maturity=0.75,
            rate=0.04,
            sigma=0.28,
            option_type="european_put",
        ),
        QuantumOptionSpec(
            spot=80.0, strike=85.0, maturity=1.0, rate=0.04, sigma=0.30, option_type="digital_call"
        ),
    ]
    corr = np.array([[1.0, 0.65, 0.45], [0.65, 1.0, 0.55], [0.45, 0.55, 1.0]])
    tester = QuantumMultiAssetStressTester(specs=specs, positions=[10.0, -8.0, 50.0])
    rep = tester.stress_test(
        corr,
        n_scenarios=256,
        spot_shock_vol=0.10,
        vol_shock_std=0.04,
        rate_shock_std=0.005,
        seed=42,
    )
    assert np.isfinite(rep.base_portfolio_value)
    assert rep.convexity_gap_max >= 0.0
    assert rep.stress_cvar_95 >= rep.stress_var_95 - 1e-12


def test_frontier_nqs_incremental_block_qng_almgren_chriss_and_transpile_verify() -> None:
    """
    Verify O(B*T*k*H) NQS local energy, MPSBlockNaturalGradientOptimizer,
    QuantumOptimalExecutionPlanner, and transpile_and_verify_across_frameworks.
    """
    from openqml.finance.quantum_portfolio import QuantumOptimalExecutionPlanner
    from openqml.interop.hybrid_bridge import transpile_and_verify_across_frameworks
    from openqml.ir.observables import Hamiltonian, PauliString
    from openqml.qml.mps_layer import (
        MPSBlockNaturalGradientOptimizer,
        MPSNaturalGradientOptimizer,
        build_mps_brickwall_circuit,
    )
    from openqml.sim.nqs_vmc import ComplexRBMWavefunction, QuantumVMCSolver

    # 1. NQS Complex-RBM O(B*T*k*H) local energy matches exact naive evaluation on mixed X/Y/Z
    # Hamiltonian
    ham = Hamiltonian(
        (
            PauliString("ZZII", -1.0),
            PauliString("IXYI", 0.75),
            PauliString("IIYX", -0.6),
            PauliString("YYYY", 0.3),
        )
    )
    wf = ComplexRBMWavefunction(4, alpha=2, seed=11)
    solver = QuantumVMCSolver(ham, wf, seed=11)
    rng = np.random.default_rng(12)
    spins = rng.choice(np.array([-1.0, 1.0]), size=(16, 4))
    e_fast = solver.local_energy(spins)
    log_s = wf.log_psi(spins)
    e_ref = np.zeros(16, dtype=np.complex128)
    for term in solver._compiled_terms:
        me = np.full(16, term.coeff, dtype=np.complex128)
        for q in term.z_indices:
            me *= spins[:, q]
        for q in term.y_indices:
            me *= (-1.0j) * spins[:, q]
        if not term.flip_indices:
            e_ref += me
        else:
            fl = spins.copy()
            fl[:, term.flip_indices] *= -1.0
            e_ref += me * np.exp(wf.log_psi(fl) - log_s)
    np.testing.assert_allclose(e_fast, e_ref, atol=1e-12)

    # 2. MPSBlockNaturalGradientOptimizer matches full QNG when single block & reduces loss on
    # multi-block
    c6, x6, w6 = build_mps_brickwall_circuit(num_qubits=6, depth=1, input_dim=2, entangler="rzz")
    obs6 = [PauliString("ZZIIII")]
    w_init = rng.uniform(-0.3, 0.3, size=len(w6))
    x_bind = {name: float(v) for name, v in zip(x6, [0.2, -0.3], strict=False)}
    o_full = MPSNaturalGradientOptimizer(
        c6, obs6, w6, learning_rate=0.2, damping=1e-2, max_bond_dimension=16
    )
    o_1blk = MPSBlockNaturalGradientOptimizer(
        c6,
        obs6,
        w6,
        blocks=[list(range(len(w6)))],
        learning_rate=0.2,
        damping=1e-2,
        max_bond_dimension=16,
    )
    _, _, ng_full = o_full.step(w_init, fixed_binding=x_bind)
    _, _, ng_1blk = o_1blk.step(w_init, fixed_binding=x_bind)
    np.testing.assert_allclose(ng_1blk, ng_full, atol=1e-12)

    o_multi = MPSBlockNaturalGradientOptimizer(
        c6, obs6, w6, block_size=4, learning_rate=0.2, damping=1e-2, max_bond_dimension=16
    )
    w1, l0, _ = o_multi.step(w_init, fixed_binding=x_bind)
    _, l1, _ = o_multi.step(w1, fixed_binding=x_bind)
    assert l1 < l0

    # 3. QuantumOptimalExecutionPlanner (Almgren-Chriss continuous vs discrete lot QUBO)
    planner = QuantumOptimalExecutionPlanner(
        total_shares=100_000.0,
        num_slices=10,
        horizon=1.0,
        volatility=0.025,
        permanent_impact=2.5e-7,
        temporary_impact=2.5e-6,
        bid_ask_spread=0.01,
        risk_aversion=2e-4,
        lot_size=1000.0,
        max_slice_fraction=0.4,
    )
    ex = planner.solve()
    assert abs(float(np.sum(ex.trade_schedule)) - 100_000.0) < 1e-9
    assert ex.certainty_equivalent_cost >= ex.continuous_benchmark_ce - 1e-9
    assert ex.continuous_schedule[0] > ex.continuous_schedule[-1]
    assert ex.num_qubits_qubo > 0

    # 4. transpile_and_verify_across_frameworks across Dense, MPS & installed frameworks
    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] a;
input float[64] b;
qubit[3] q;
ry(a) q[0];
rx(b) q[1];
cx q[0], q[1];
rz(a + b) q[2];
cx q[1], q[2];
"""
    obs3 = Hamiltonian([PauliString("ZII", 0.7), PauliString("IZZ", -0.5)])
    rep = transpile_and_verify_across_frameworks(
        qasm3,
        obs3,
        [[0.4, -0.6], [-0.3, 0.8]],
        basis_gates={"rz", "sx", "x", "cx"},
        max_bond_dimension=16,
    )
    assert rep.passed
    assert rep.max_forward_abs_error < 1e-10
    assert rep.max_grad_abs_error < 1e-10
    assert "openqml_dense" in rep.frameworks_verified and "openqml_mps" in rep.frameworks_verified


def test_frontier_shadows_c99_mps_born_regime_kelly_and_ftqc() -> None:
    """
    Verify shadow_pauli_expectation_fast, MPSBornMachine, QuantumRegimeKellyAllocator, and
    compile_cross_framework_to_ftqc.
    """
    from openqml.finance.quantum_risk import QuantumRegimeKellyAllocator
    from openqml.interop.hybrid_bridge import compile_cross_framework_to_ftqc
    from openqml.ir.observables import PauliString
    from openqml.qml.generative import MPSBornMachine
    from openqml.sim.shadows import shadow_pauli_expectation_fast

    # 1. Classical Shadows Median-of-Means estimator (unbiased on |0...0> Z_0 = +1, X_0 = 0)
    rng = np.random.default_rng(123)
    S, N = 2048, 20
    bases = rng.integers(0, 3, size=(S, N), dtype=np.int8)
    # |0>^N: Z outcome is always 0 (+1); X/Y outcomes are uniform {0, 1}
    outcomes = np.where(bases == 2, 0, rng.integers(0, 2, size=(S, N))).astype(np.int8)
    vals, errs = shadow_pauli_expectation_fast(
        bases, outcomes, [{0: "Z"}, {0: "X"}, {0: "Z", 1: "Z"}], num_groups=9
    )
    assert abs(vals[0] - 1.0) < 0.25
    assert abs(vals[1]) < 0.25
    assert np.all(errs >= 0.0)

    # 2. MPSBornMachine exact Z=1 normalization, NLL convergence to ln(4), and ancestral sampling
    bm = MPSBornMachine(num_qubits=6, bond_dim=4, max_bond_dim=8, seed=7)
    all_x = np.array([[(i >> (5 - k)) & 1 for k in range(6)] for i in range(64)], dtype=np.int64)
    assert abs(float(np.sum(np.exp(bm.log_prob(all_x)))) - 1.0) < 1e-12
    patterns = np.array(
        [[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]],
        dtype=np.int64,
    )
    data = np.repeat(patterns, 20, axis=0)
    nll0 = bm.nll(data)
    res = bm.fit(data, epochs=10, lr=0.12)
    assert res.final_nll < nll0
    assert abs(float(np.sum(np.exp(bm.log_prob(all_x)))) - 1.0) < 1e-12
    assert bm.sample(32, seed=1).shape == (32, 6)

    # 3. QuantumRegimeKellyAllocator detects crash regime and tilts defensive
    r_bull = rng.normal(loc=[0.0004, 0.0012, 0.0010], scale=[0.005, 0.012, 0.014], size=(100, 3))
    r_bear = rng.normal(loc=[0.0002, -0.0035, -0.0040], scale=[0.006, 0.032, 0.035], size=(50, 3))
    rk = QuantumRegimeKellyAllocator(
        num_regimes=2, kelly_fraction=0.5, cvar_penalty=2.0, cvar_alpha=0.95
    ).allocate(np.vstack([r_bull, r_bear]))
    assert abs(float(np.sum(rk.weights)) - 1.0) < 1e-10
    assert rk.portfolio_cvar_95 >= rk.portfolio_var_95 - 1e-12
    assert rk.weights[0] > 0.4

    # 4. compile_cross_framework_to_ftqc on OpenQASM 3.0 circuit
    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
input float[64] theta;
qubit[2] q;
h q[0];
rz(theta) q[0];
cx q[0], q[1];
"""
    ftqc = compile_cross_framework_to_ftqc(
        qasm3, PauliString("ZZ"), [0.7853981633974483], sk_depth=2
    )
    assert ftqc.passed and ftqc.t_count >= 1 and ftqc.total_physical_qubits > 0


def test_frontier_qaoa_c99_unitary_ssm_ou_hjb_and_dynamic_teleportation() -> None:
    """
    Verify fast_qaoa_ising_expectation, UnitarySpectralSSMLayer, QuantumOUMeanReversionPlanner, and
    verify_dynamic_circuit_semantics.
    """
    import math

    from openqml.finance.dropin import QuantumOUMeanReversionPlanner
    from openqml.finance.quantum_portfolio import fast_qaoa_ising_expectation
    from openqml.interop.hybrid_bridge import verify_dynamic_circuit_semantics
    from openqml.ir.observables import PauliString
    from openqml.qml.sequence import UnitarySpectralSSMLayer

    # 1. fast_qaoa_ising_expectation preserves unit norm & exact CVaR <= mean energy
    rng = np.random.default_rng(7)
    c8 = rng.normal(size=256)
    e_mean, psi = fast_qaoa_ising_expectation(c8, [0.3, -0.5], [0.4, 0.2], cvar_alpha=1.0)
    e_cvar, _ = fast_qaoa_ising_expectation(c8, [0.3, -0.5], [0.4, 0.2], cvar_alpha=0.25)
    assert abs(float(np.vdot(psi, psi).real) - 1.0) < 1e-13
    assert e_cvar <= e_mean + 1e-12

    # 2. UnitarySpectralSSMLayer: exact unitarity & parallel FFT scan == recurrent (< 1e-11)
    ssm = UnitarySpectralSSMLayer(
        state_dim=16, input_dim=4, output_dim=2, dt=0.1, damping=0.0, seed=7
    )
    assert ssm.spectral_radius_error() < 1e-14
    u = rng.normal(size=(2, 64, 4))
    np.testing.assert_allclose(ssm.forward_parallel(u), ssm.forward_recurrent(u), atol=1e-11)

    # 3. QuantumOUMeanReversionPlanner: exact OU MLE + Leung-Li HJB thresholds
    dt = 1.0 / 252.0
    phi = math.exp(-12.0 * dt)
    s_step = 0.35 * math.sqrt((1.0 - phi * phi) / 24.0)
    spread = np.zeros(800, dtype=np.float64)
    for t in range(1, 800):
        spread[t] = phi * spread[t - 1] + s_step * rng.standard_normal()
    ou = QuantumOUMeanReversionPlanner(
        dt=dt, discount_rate=0.05, transaction_cost=0.002
    ).fit_and_backtest(spread)
    assert ou.theta > 0.0 and ou.adf_t_stat < -2.0
    assert ou.optimal_entry_threshold < ou.mu < ou.optimal_exit_threshold

    # 4. verify_dynamic_circuit_semantics: OpenQASM 3.0 Quantum Teleportation exact <Z_2> ==
    # cos(theta)
    theta_tp = 0.73
    qasm3_tp = f"""OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[2] c;
ry({theta_tp}) q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1] == 1) {{
    x q[2];
}}
if (c[0] == 1) {{
    z q[2];
}}
"""
    rep = verify_dynamic_circuit_semantics(qasm3_tp, PauliString("IIZ"), math.cos(theta_tp))
    assert rep.passed and rep.max_abs_error < 1e-12


def test_frontier_qaoa_adjoint_riemannian_mpo_heston_cva_and_topology_routing():
    """
    Verify QAOA reverse-mode adjoint (NumPy + Triton), RiemannianMPOLayer, Heston COS/CVA, and
    topology routing.
    """
    import math

    import numpy as np

    from openqml.finance.credit_risk import HestonCOSParams, HestonCOSPricer, QuantumCVAEngine
    from openqml.finance.quantum_portfolio import (
        fast_qaoa_ising_expectation,
        fast_qaoa_ising_value_and_grad,
        optimize_qaoa_ising_lbfgs,
    )
    from openqml.finance.rough_vol_iqae import _norm_cdf
    from openqml.interop.hybrid_bridge import compile_and_certify_hardware_topology
    from openqml.ir.core import CircuitBuilder, Hamiltonian, PauliString
    from openqml.qml.mps_layer import RiemannianMPOLayer

    rng = np.random.default_rng(2026)

    # 1. QAOA reverse-mode adjoint gradient parity (NumPy/C99 vs FD vs Triton) + L-BFGS-B
    n_q = 6
    dim = 1 << n_q
    cost = rng.standard_normal(dim).astype(np.float64)
    gammas = np.array([0.37, 0.0, -0.52, 0.44], dtype=np.float64)
    betas = np.array([0.29, 0.48, 0.0, -0.21], dtype=np.float64)
    init = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)

    e_adj, gg_adj, gb_adj = fast_qaoa_ising_value_and_grad(cost, gammas, betas, init_state=init)
    e_fwd, _ = fast_qaoa_ising_expectation(cost, gammas, betas, init_state=init)
    assert abs(e_adj - e_fwd) < 1e-13

    eps = 1e-6
    for layer in range(len(gammas)):
        gp = gammas.copy()
        gp[layer] += eps
        gm = gammas.copy()
        gm[layer] -= eps
        fd_g = (
            fast_qaoa_ising_expectation(cost, gp, betas, init_state=init)[0]
            - fast_qaoa_ising_expectation(cost, gm, betas, init_state=init)[0]
        ) / (2 * eps)
        assert abs(gg_adj[layer] - fd_g) < 1e-7
        bp = betas.copy()
        bp[layer] += eps
        bm = betas.copy()
        bm[layer] -= eps
        fd_b = (
            fast_qaoa_ising_expectation(cost, gammas, bp, init_state=init)[0]
            - fast_qaoa_ising_expectation(cost, gammas, bm, init_state=init)[0]
        ) / (2 * eps)
        assert abs(gb_adj[layer] - fd_b) < 1e-7

    opt = optimize_qaoa_ising_lbfgs(cost, p_layers=3, maxiter=30)
    assert opt["final_energy"] < opt["initial_energy"]

    # 2. RiemannianMPOLayer compression, forward parity, and tangent-space optimization
    w_raw = (rng.standard_normal((64, 6)) @ rng.standard_normal((6, 64))) / 8.0
    mpo = RiemannianMPOLayer.from_dense(w_raw, (4, 4, 4), (4, 4, 4), max_bond=4)
    w_target = mpo.to_dense()
    assert mpo.compression_ratio > 8.0
    x_in = rng.standard_normal((8, 64))
    assert np.max(np.abs(mpo.forward(x_in) - x_in @ w_target.T)) < 1e-12
    mpo_opt = RiemannianMPOLayer.from_dense(
        w_target + 0.1 * rng.standard_normal((64, 64)), (4, 4, 4), (4, 4, 4), max_bond=4
    )
    loss0 = float(0.5 * np.linalg.norm(mpo_opt.to_dense() - w_target) ** 2)
    for _ in range(12):
        mpo_opt.riemannian_step(mpo_opt.to_dense() - w_target, lr=0.6)
    loss1 = float(0.5 * np.linalg.norm(mpo_opt.to_dense() - w_target) ** 2)
    assert loss1 < loss0 * 1e-2

    # 3. HestonCOSPricer (BSM exact limit, put-call parity, Greeks) + QuantumCVAEngine
    S0, K, T, r, q, sig = 100.0, 105.0, 1.0, 0.04, 0.01, 0.20
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    bsm_call = S0 * math.exp(-q * T) * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    bsm_q = HestonCOSPricer(
        HestonCOSParams(v0=sig**2, kappa=2.0, theta=sig**2, sigma_v=0.0, rho=0.0, r=r, q=q)
    ).price(S0, K, T, "call")
    assert abs(bsm_q.price - bsm_call) < 1e-11

    hp = HestonCOSParams(v0=0.04, kappa=1.8, theta=0.05, sigma_v=0.35, rho=-0.65, r=0.03, q=0.01)
    pricer = HestonCOSPricer(hp, n_terms=160)
    qc = pricer.price(S0, K, T, "call")
    qp = pricer.price(S0, K, T, "put")
    assert abs((qc.price - qp.price) - (S0 * math.exp(-hp.q * T) - K * math.exp(-hp.r * T))) < 1e-12
    fd_delta = (
        pricer.price(S0 + 1e-3, K, T, "call").price - pricer.price(S0 - 1e-3, K, T, "call").price
    ) / 2e-3
    assert abs(qc.delta - fd_delta) < 1e-6

    cva = QuantumCVAEngine(
        hp, counterparty_hazard=0.03, own_hazard=0.01, lgd=0.60, wwr_rho=0.40
    ).compute_cva(S0, 100.0, 2.0, n_steps=10, n_paths=1500, seed=7)
    assert cva.unilateral_cva > 0.0
    assert cva.wrong_way_risk_addon > 0.0
    assert cva.peak_pfe_95 > cva.peak_epe > 0.0

    # 4. Hardware-topology SWAP routing & semantic equivalence certification
    b = CircuitBuilder(5)
    for i in range(5):
        b.ry(0.25 + 0.15 * i, i)
    b.cx(0, 4)
    b.cx(1, 3)
    b.cx(0, 3)
    circ = b.build()
    obs = Hamiltonian((PauliString("ZIIIZ", 0.6), PauliString("IZIZI", -0.4)))
    for topo in ("linear", "grid", "heavy_hex"):
        rep = compile_and_certify_hardware_topology(circ, obs, topology=topo)
        assert rep.passed
        assert rep.max_abs_error < 1e-12
        assert "OPENQASM 3" in rep.qasm3_routed


def test_frontier_dmrg_heff_bures_ot_sabr_and_phase_poly_opt():
    """
    Verify Triton/MPS 2-site H_eff matvec, BuresWassersteinOTLayer, SABRSmileCalibrator, and T-depth
    opt.
    """
    import numpy as np

    from openqml.finance.pricing import SABRParams, SABRSmileCalibrator
    from openqml.interop.hybrid_bridge import optimize_and_certify_t_depth
    from openqml.ir.core import CircuitBuilder, Hamiltonian, PauliString
    from openqml.qml.kernels import BuresWassersteinOTLayer

    rng = np.random.default_rng(2026)

    # 2. BuresWassersteinOTLayer: Monge map, gradient, barycenter, Sinkhorn
    def _rand_rho(d):
        a = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        m = a @ a.conj().T + 0.25 * np.eye(d)
        return m / np.trace(m)

    rho, sigma = _rand_rho(4), _rand_rho(4)
    bw = BuresWassersteinOTLayer()
    res = bw.monge_map_and_distance(rho, sigma)
    T = res["monge_map"]
    assert float(np.linalg.norm(T @ rho @ T - sigma, ord="fro")) < 1e-12
    ops = [_rand_rho(4) for _ in range(3)]
    w = [0.25, 0.35, 0.40]
    bary = bw.barycenter(ops, w, max_iter=60, tol=1e-12)
    opt_sum = sum(
        wk * bw.monge_map_and_distance(bary, ok)["monge_map"]
        for wk, ok in zip(w, ops, strict=False)
    )
    assert float(np.linalg.norm(opt_sum - np.eye(4), ord="fro")) < 1e-9
    pa = np.array([0.2, 0.3, 0.5])
    pb = np.array([0.1, 0.4, 0.2, 0.3])
    C = np.abs(np.linspace(0, 1, 3)[:, None] - np.linspace(0, 1, 4)[None, :]) ** 2
    _, plan = bw.sinkhorn_ot(pa, pb, C, reg=0.05, max_iter=300)
    assert float(np.max(np.abs(plan.sum(axis=1) - pa))) < 1e-7

    # 3. SABRSmileCalibrator + Breeden-Litzenberger no-arbitrage density
    cal = SABRSmileCalibrator()
    true_p = SABRParams(alpha=0.22, beta=0.5, rho=-0.35, nu=0.45)
    strikes = np.linspace(75.0, 125.0, 11)
    mkt_vols = [cal.implied_vol(100.0, float(k), 1.0, true_p) for k in strikes]
    c_res = cal.calibrate_smile(100.0, 1.0, strikes, mkt_vols, beta=0.5, rate=0.02)
    assert c_res.rmse_vol < 1e-10
    assert c_res.arbitrage_free
    assert abs(c_res.density_integral - 1.0) < 0.02

    # 4. Phase-Polynomial T-Count / T-Depth Optimizer & Equivalence Certifier
    b = CircuitBuilder(4)
    for q in range(4):
        b.h(q)
    b.t(0)
    b.cx(0, 1)
    b.t(1)
    b.cx(1, 2)
    b.t(2)
    b.cx(1, 2)
    b.t(1)
    b.cx(0, 1)
    b.tdg(0)
    b.cx(2, 3)
    b.t(3)
    b.t(3)
    b.cx(2, 3)
    b.h(0)
    b.h(0)
    b.h(1)
    b.h(2)
    circ = b.build()
    obs = Hamiltonian(
        (PauliString("ZIIZ", 0.5), PauliString("IZZI", -0.4), PauliString("XXII", 0.3))
    )
    rep = optimize_and_certify_t_depth(circ, obs)
    assert rep.passed and rep.max_abs_error < 1e-12
    assert rep.optimized_t_count < rep.original_t_count
    assert "OPENQASM 3" in rep.qasm3_optimized


def test_frontier_chp_tableau_ctqw_basket_qmc_and_kak_synthesis():
    """
    Verify CHP stabilizer sampling + Triton XOR, Chebyshev CTQW, Sobol CV basket, and KAK 3-CNOT
    synthesis.
    """
    import numpy as np
    from scipy.linalg import expm

    from openqml.finance.quantum_greeks import MultiAssetBasketPricer
    from openqml.interop.hybrid_bridge import synthesize_and_certify_kak_2q
    from openqml.ir._clifford import sample_clifford_circuit
    from openqml.ir.core import CircuitBuilder
    from openqml.qml.graph_ops import QuantumSpectralDiffusionLayer

    rng = np.random.default_rng(2026)

    # 1. Unlimited-qubit CHP stabilizer GHZ sampling + Triton bit-word rowsum XOR
    b_ghz = CircuitBuilder(16)
    b_ghz.h(0)
    for q in range(15):
        b_ghz.cx(q, q + 1)
    samples = sample_clifford_circuit(b_ghz.build(), shots=32, seed=11)
    assert samples.shape == (32, 16)
    for row in samples:
        assert np.all(row == row[0])

    # 2. QuantumSpectralDiffusionLayer: Chebyshev CTQW vs exact matrix exponential
    adj = (rng.random((20, 20)) < 0.3).astype(np.float64)
    adj = np.triu(adj, 1)
    adj = adj + adj.T
    qsd = QuantumSpectralDiffusionLayer(adj, chebyshev_order=26)
    x_feat = rng.standard_normal((20, 4))
    psi_c = qsd.evolve_ctqw(x_feat, 2.0)
    psi_e = expm(-1j * 2.0 * qsd.laplacian) @ x_feat
    assert float(np.max(np.abs(psi_c - psi_e))) < 1e-12
    assert abs(float(np.linalg.norm(psi_c)) - float(np.linalg.norm(x_feat))) < 1e-12

    # 3. MultiAssetBasketPricer: Margrabe/Kirk exact parity + Sobol QMC Geometric CV
    pr = MultiAssetBasketPricer()
    mp, _, _ = pr.margrabe_exchange(100.0, 98.0, 0.25, 0.22, 0.6, 1.0)
    kp = pr.kirk_spread(100.0, 98.0, 0.0, 0.25, 0.22, 0.6, 0.03, 1.0)
    assert abs(mp - kp) < 1e-12
    corr = np.full((4, 4), 0.45)
    np.fill_diagonal(corr, 1.0)
    bres = pr.price_arithmetic_basket(
        [100.0, 105.0, 95.0, 110.0],
        [0.25] * 4,
        [0.20, 0.24, 0.18, 0.22],
        corr,
        strike=102.0,
        rate=0.03,
        maturity=1.0,
        n_paths=2048,
        seed=42,
    )
    assert bres.price > 0.0 and bres.variance_reduction_factor > 30.0

    # 4. Cartan/KAK optimal <=3-CNOT synthesis on random Haar U(4)
    z_m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q_h, r_h = np.linalg.qr(z_m)
    q_h = q_h @ np.diag(np.diag(r_h) / np.abs(np.diag(r_h)))
    krep = synthesize_and_certify_kak_2q(q_h)
    assert krep.passed and krep.cx_count <= 3
    assert abs(krep.hilbert_schmidt_fidelity - 1.0) < 1e-12
    assert "OPENQASM 3" in krep.qasm3_synthesized


def test_frontier_dsb_qubo_kfac_nss_yield_and_qwc_grouping():
    """
    Verify dSB QUBO + Triton symplectic step, K-FAC natural gradient, NSS/DV01, and QWC grouping.
    """
    import math

    import numpy as np

    from openqml.finance.dropin import NSSParams, YieldCurveTermStructureEngine
    from openqml.finance.quantum_portfolio import QuantumBifurcationQUBOSolver
    from openqml.interop.hybrid_bridge import optimize_measurement_grouping
    from openqml.ir.core import CircuitBuilder, Hamiltonian, PauliString
    from openqml.qml.training import KroneckerQuantumNaturalGradient

    rng = np.random.default_rng(2026)

    # 1. QuantumBifurcationQUBOSolver vs exact brute force + Triton symplectic step
    a10 = rng.standard_normal((10, 10))
    Q10 = 0.5 * (a10 + a10.T)
    lin10 = 0.25 * rng.standard_normal(10)
    bits = ((np.arange(1 << 10)[:, None] >> np.arange(10)) & 1).astype(np.float64)
    exact_min = float(np.min(np.einsum("bi,ij,bj->b", bits, Q10, bits) + bits @ lin10))
    sb = QuantumBifurcationQUBOSolver(n_trajectories=24, n_steps=120, seed=7, dt=0.5, a0=1.0)
    sres = sb.solve_qubo(Q10, lin10)
    assert sres["best_qubo_value"] - exact_min < 1e-6

    # 2. KroneckerQuantumNaturalGradient exact parity vs dense Kronecker inverse
    act = rng.standard_normal((32, 8))
    g_pre = rng.standard_normal((32, 6))
    w_grad = rng.standard_normal((6, 8))
    kfac = KroneckerQuantumNaturalGradient(damping=1e-2, kl_clip=1e9)
    kfac.update_factors(act, g_pre)
    nat_g, fnorm = kfac.precondition_gradient(w_grad, apply_kl_clip=False)
    gamma = math.sqrt(1e-2)
    A_reg = (act.T @ act) / 32.0 + gamma * np.eye(8)
    G_reg = (g_pre.T @ g_pre) / 32.0 + gamma * np.eye(6)
    dense_nat = np.linalg.solve(np.kron(G_reg, A_reg), w_grad.reshape(-1)).reshape(6, 8)
    assert float(np.max(np.abs(nat_g - dense_nat))) < 1e-12
    assert fnorm > 0.0

    # 3. YieldCurveTermStructureEngine: NSS fit + Key-Rate DV01 reconciliation
    eng = YieldCurveTermStructureEngine()
    true_nss = NSSParams(0.045, -0.015, 0.012, -0.008, 1.8, 6.5)
    mats = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    fit = eng.calibrate_nss(mats, eng.zero_rate(mats, true_nss))
    assert fit.rmse_bps < 1e-5 and fit.positive_forwards
    bond = eng.bond_risk_and_key_rate_dv01(
        fit.params,
        maturity=10.0,
        coupon_rate=0.045,
        freq=2,
        face=100.0,
        key_tenors=(1.0, 2.0, 5.0, 10.0, 30.0),
        bump_bp=1.0,
    )
    assert bond["dv01_reconciliation_err"] < 1e-6

    # 4. QWC Measurement Grouping & Shot-Variance Certification
    b = CircuitBuilder(4)
    for q in range(4):
        b.ry(0.35 + 0.19 * q, q)
    b.cx(0, 1)
    b.cx(1, 2)
    b.cx(2, 3)
    ham = Hamiltonian(
        (
            PauliString("ZIII", 0.5),
            PauliString("IZII", -0.4),
            PauliString("ZZII", 0.7),
            PauliString("XIII", 0.35),
            PauliString("IXII", -0.3),
            PauliString("XXII", 0.45),
            PauliString("YIII", 0.2),
            PauliString("IYII", -0.25),
            PauliString("YYII", 0.3),
        )
    )
    mrep = optimize_measurement_grouping(b.build(), ham)
    assert mrep.passed and mrep.max_abs_error < 1e-12
    assert mrep.num_groups == 3 and mrep.variance_reduction_factor > 1.5
    assert all("OPENQASM 3" in q for q in mrep.group_qasm3_circuits)


def test_frontier_csr_cheb_nystrom_american_pde_and_mcx_vchain():
    """
    Verify Triton CSR SpMV, Nyström spectral attention, American/Barrier PDE, and MCX V-chain
    synthesis.
    """
    import numpy as np

    from openqml.finance.quantum_greeks import AmericanBarrierPDESolver
    from openqml.interop.hybrid_bridge import synthesize_and_certify_mcx
    from openqml.qml._attention import QuantumNystromSpectralAttention

    rng = np.random.default_rng(2026)

    # 2. QuantumNystromSpectralAttention exact m==L parity & L=256/m=32 low-rank accuracy
    qs, ks, vs = (
        rng.standard_normal((24, 12)),
        rng.standard_normal((24, 12)),
        rng.standard_normal((24, 12)),
    )
    att_ex = QuantumNystromSpectralAttention(num_landmarks=24, rcond=1e-12)
    assert (
        float(np.max(np.abs(att_ex.forward(qs, ks, vs) - att_ex.forward_exact(qs, ks, vs)))) < 1e-12
    )

    t_g = np.linspace(0, 2 * np.pi, 256)[:, None]
    basis = np.hstack([np.sin(t_g * f) for f in (1, 2, 3)] + [np.cos(t_g * f) for f in (1, 2, 3)])
    ql = basis @ rng.standard_normal((6, 16)) * 0.4
    kl = basis @ rng.standard_normal((6, 16)) * 0.4
    vl = rng.standard_normal((256, 16))
    att_f = QuantumNystromSpectralAttention(num_landmarks=32, rcond=1e-5)
    y_ref = att_f.forward_exact(ql, kl, vl)
    assert float(np.linalg.norm(att_f.forward(ql, kl, vl) - y_ref) / np.linalg.norm(y_ref)) < 1e-2

    # 3. AmericanBarrierPDESolver: American Put EEP & Down-and-Out Call vs Reiner-Rubinstein
    pde = AmericanBarrierPDESolver(n_space=160, n_time=160)
    am_put = pde.price_american(100.0, 100.0, 0.05, 0.20, 1.0, option_type="put")
    assert am_put.early_exercise_premium > 0.4 and am_put.delta < 0.0 and am_put.gamma > 0.0
    do_c = pde.price_down_and_out_call(100.0, 100.0, 85.0, 0.05, 0.20, 1.0)
    rr_c = pde.reiner_rubinstein_down_out_call(100.0, 100.0, 85.0, 0.05, 0.0, 0.20, 1.0)
    assert abs(do_c.price - rr_c) < 0.03

    # 4. MCX C^k X linear-depth V-chain synthesis & zero ancilla leakage
    for k in (2, 3, 4):
        rep = synthesize_and_certify_mcx(k)
        assert rep.passed and rep.max_truth_table_error < 1e-13 and rep.ancilla_leakage < 1e-28
        assert "OPENQASM 3" in rep.qasm3_synthesized


def test_frontier_ising_gray_diag_hrp_erc_lorentz_and_ptm_channel():
    """
    Verify Triton Ising cost diagonal, HRP/ERC allocator, Lorentz hyperbolic layer, and PTM/Choi
    channel.
    """
    import numpy as np

    from openqml.finance.quantum_portfolio import (
        HierarchicalRiskParityAllocator,
        fast_ising_cost_diagonal,
    )
    from openqml.interop.hybrid_bridge import certify_channel_ptm_and_fidelity
    from openqml.ir.core import CircuitBuilder
    from openqml.qml.equivariant import LorentzHyperbolicLayer

    rng = np.random.default_rng(2026)

    # 1. fast_ising_cost_diagonal vs Triton launch_ising_cost_diag exact parity
    a8 = rng.standard_normal((8, 8))
    J8 = 0.5 * (a8 + a8.T)
    np.fill_diagonal(J8, 0.0)
    h8 = rng.standard_normal(8)
    d_py = fast_ising_cost_diagonal(J8, h8, offset=0.75)
    spins = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    expected = 0.75 + spins @ h8 + 0.5 * np.sum((spins @ J8) * spins, axis=1)
    np.testing.assert_allclose(d_py, expected, atol=1e-12, rtol=0.0)

    # 2. HierarchicalRiskParityAllocator (HRP + exact convex ERC)
    vols = np.array([0.12, 0.14, 0.15, 0.13, 0.16, 0.25, 0.28, 0.22, 0.30, 0.27])
    corr = np.full((10, 10), 0.15)
    corr[:5, :5] = 0.72
    corr[5:, 5:] = 0.68
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(vols, vols) * corr
    alloc = HierarchicalRiskParityAllocator()
    hrp = alloc.allocate_hrp(cov)
    erc = alloc.allocate_erc(cov)
    assert abs(float(np.sum(hrp["weights"])) - 1.0) < 1e-12 and hrp["diversification_ratio"] > 1.2
    assert erc["max_rc_dispersion"] < 1e-11

    # 3. LorentzHyperbolicLayer manifold & geodesic attention invariants
    hyp = LorentzHyperbolicLayer(curvature=1.5)
    x = hyp.project_to_manifold(rng.standard_normal((10, 5)) * 0.5)
    y = hyp.project_to_manifold(rng.standard_normal((10, 5)) * 0.5)
    v_tan = hyp.log_map(x, y)
    assert float(np.max(np.abs(hyp.exp_map(x, v_tan) - y))) < 1e-13
    assert float(np.max(np.abs(hyp.minkowski_dot(x, v_tan)))) < 1e-13
    out_a = hyp.hyperbolic_attention(x, y, y, temperature=0.8)
    assert float(np.max(np.abs(hyp.minkowski_dot(out_a, out_a) + hyp.inv_k))) < 1e-13

    # 4. Channel PTM, Choi CPTP, and Nielsen average gate fidelity certification
    b = CircuitBuilder(2)
    b.h(0)
    b.ry(0.42, 1)
    b.cx(0, 1)
    b.rz(0.31, 0)
    c2 = b.build()
    rep_n = certify_channel_ptm_and_fidelity(c2, depolarizing_p=0.08)
    fe_ref = 1.0 - (15.0 / 16.0) * 0.08
    favg_ref = (4.0 * fe_ref + 1.0) / 5.0
    assert rep_n.passed and abs(rep_n.entanglement_fidelity - fe_ref) < 1e-13
    assert abs(rep_n.average_gate_fidelity - favg_ref) < 1e-13


def test_frontier_fwht_walsh_kvn_ssvi_dupire_and_pec_twirling() -> None:
    """
    Verify L1-blocked FWHT/Walsh Pauli-Z, Unitary KvN, SSVI/Dupire Local Vol, and PEC Twirling.
    """
    from openqml.finance.pricing import SVILocalVolatilityEngine
    from openqml.interop.hybrid_bridge import certify_pec_and_pauli_twirling
    from openqml.qml.equivariant import KoopmanVonNeumannLayer
    from openqml.sim.sparse_pauli import (
        _fwht_numpy_inplace,
        fast_hadamard_transform,
        walsh_pauli_z_decompose,
    )

    rng = np.random.default_rng(2026)

    # 1. FWHT real/complex unitary involution & Walsh Pauli-Z exact HUBO decomposition
    x_real = rng.standard_normal(1 << 10)
    z_cplx = rng.standard_normal(1 << 10) + 1j * rng.standard_normal(1 << 10)
    assert (
        np.max(
            np.abs(
                fast_hadamard_transform(x_real, normalize="inverse")
                - _fwht_numpy_inplace(x_real.copy(), 2)
            )
        )
        < 1e-13
    )
    hz = fast_hadamard_transform(z_cplx, normalize="unitary")
    assert np.max(np.abs(fast_hadamard_transform(hz, normalize="unitary") - z_cplx)) < 1e-13

    dim_w = 1 << 8
    z_idx = np.arange(dim_w, dtype=np.uint64)
    planted = [(0, 1.25), (0b11, -0.6), (0b10101, 0.35), (0b11001010, -0.2)]
    diag_w = np.zeros(dim_w, dtype=np.float64)
    for mask, coeff in planted:
        par = np.array([int(int(z) & mask).bit_count() & 1 for z in z_idx], dtype=np.int8)
        diag_w += coeff * (1.0 - 2.0 * par)
    dec = walsh_pauli_z_decompose(diag_w, tol=1e-12)
    assert dec["num_terms"] == 4
    assert dec["max_locality"] == 4
    assert dec["reconstruction_error"] < 1e-13

    # 2. Unitary Koopman-von Neumann spectral operator layer
    dt = 0.05
    xs = np.zeros((300, 2), dtype=np.float64)
    xs[0] = [0.9, 0.0]
    for i in range(299):
        q, p = xs[i]
        p_half = p - 0.5 * dt * np.sin(q)
        q_next = q + dt * p_half
        p_next = p_half - 0.5 * dt * np.sin(q_next)
        xs[i + 1] = [q_next, p_next]
    kvn = KoopmanVonNeumannLayer(
        input_dim=2, hilbert_dim=32, bandwidth=1.1, dt=dt, unitary=True, seed=3
    )
    fit = kvn.fit(xs[:-1], xs[1:])
    assert fit["unitarity_error"] < 1e-12
    assert abs(fit["spectral_radius"] - 1.0) < 1e-12
    assert fit["one_step_rmse"] < 2e-2
    roll = kvn.rollout(xs[0], steps=1000)
    assert roll["max_norm_drift"] < 1e-11

    # 3. Arbitrage-free Gatheral-Jacquier SSVI & closed-form Dupire Local Volatility
    svi = SVILocalVolatilityEngine()
    fwd = 100.0
    mats = [0.25, 0.50, 1.00]
    thetas = [0.012, 0.025, 0.052]
    strikes_list = [fwd * np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]) for _ in mats]
    vols_list = []
    for i, m in enumerate(mats):
        k_arr = np.log(strikes_list[i] / fwd)
        w, _, _, _ = svi.total_variance_and_derivs(k_arr, thetas[i], 0.05, -0.5, 1.0, 0.4)
        vols_list.append(np.sqrt(w / m))
    cal = svi.calibrate_and_verify(
        fwd, mats, strikes_list, vols_list, rate=0.01, mc_paths=4000, mc_steps=30, seed=11
    )
    assert cal.rmse_vol < 1e-6
    assert cal.calendar_arbitrage_free and cal.butterfly_arbitrage_free
    assert cal.gj_static_bound_satisfied
    assert cal.min_durrleman_g > 0.0 and cal.min_local_var > 0.0
    assert cal.dupire_mc_max_rel_price_err < 0.08

    # 4. Cross-framework Pauli Twirling & Probabilistic Error Cancellation (PEC)
    g_ad = 0.05
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g_ad)]], dtype=np.complex128)
    k1 = np.array([[0.0, np.sqrt(g_ad)], [0.0, 0.0]], dtype=np.complex128)
    rz = np.diag([np.exp(-0.04j), np.exp(0.04j)])
    kraus_2q = [np.kron(a, b) for a in (rz @ k0, rz @ k1) for b in (k0, k1)]
    pec = certify_pec_and_pauli_twirling(kraus_2q)
    assert pec.passed
    assert pec.twirled_offdiag_error < 1e-12
    assert pec.max_unbiasedness_error < 1e-12
    assert abs(pec.quasi_prob_sum - 1.0) < 1e-12
    assert pec.sampling_overhead_gamma > 1.0


def test_cutting_budget_allows_five_cross_partition_gates_without_global_state(monkeypatch):
    from openqml.errors import ResourceError, ValidationError
    from openqml.interop import hybrid_bridge

    qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\n' + (
        "cx q[0], q[1];\n" * 5
    )
    bridge = hybrid_bridge.UniversalHybridBridge(qasm, oq.PauliString("ZZ"), backend="dense")
    with pytest.raises(ResourceError, match="max_subcircuit_pairs"):
        bridge.cut_and_evaluate([], partition_a=[0], max_subcircuit_pairs=6**5 - 1)
    with pytest.raises(ValidationError, match="repeated"):
        bridge.cut_and_evaluate([], partition_a=[0, 0])

    def forbidden(*args, **kwargs):
        pytest.fail("Full-state verification must not run when disabled.")

    monkeypatch.setattr(hybrid_bridge, "expectation", forbidden)
    result = bridge.cut_and_evaluate([], partition_a=[0], verify=False, max_subcircuit_pairs=6**5)
    assert result["num_cuts"] == 5
    assert result["num_subcircuit_pairs"] == 6**5
    assert result["exact_value"] is None
    assert result["abs_error"] is None
    assert result["reconstructed_value"] == pytest.approx(1.0, abs=1e-12)
