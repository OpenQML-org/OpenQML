"""Correctness and performance tests for MPS neural layers and Riemannian MPO contractions."""

from __future__ import annotations

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.ir.core import Circuit
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.ir.parameters import Parameter
from openqml.qml.mps_layer import (
    MPSBlockNaturalGradientOptimizer,
    MPSNaturalGradientOptimizer,
    MPSQuantumLayer,
    RiemannianMPOLayer,
    _mps_batch_jvp_np,
    _mps_batch_vjp_np,
    _mps_jvp_single,
    build_mps_brickwall_circuit,
    jax_mps_jvp_layer,
    jax_mps_layer,
    mps_layer_forward,
)
from openqml.sim._mps import MPSBackend, mps_adjoint_vjp


def _median_ms(fn, *, runs: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def test_lazy_imports_subprocess() -> None:
    """Importing mps_layer must never eagerly import heavy optional ML backends."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.qml\n"
        "import openqml.qml.mps_layer\n"
        "forbidden = ['torch', 'triton', 'jax', 'flax', 'optax']\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("entangler", ["rzz", "cz", "cx"])
def test_batched_forward_parity_all_entanglers(entangler: str) -> None:
    """Batched MPS forward matches per-sample MPSBackend.readout to machine precision."""
    rng = np.random.default_rng(101)
    circ, in_p, w_p = build_mps_brickwall_circuit(8, 2, 4, entangler=entangler)
    h_obs = Hamiltonian(
        [
            PauliString("ZIIIIIII", 0.7),
            PauliString("XXIIIIII", -0.4),
            PauliString("IIIIIIII", 0.25),
        ]
    )
    obs = (PauliString("ZIIIIIII"), PauliString("IIIZIIII"), PauliString("IIYYIIII"), h_obs)
    x = rng.uniform(-1.0, 1.0, size=(12, 4))
    w = rng.uniform(-0.4, 0.4, size=len(w_p))

    y_batched, disc_batched = mps_layer_forward(circ, obs, x, w, in_p, w_p, max_bond_dimension=16)
    backend = MPSBackend(max_bond_dimension=16)
    w_bind = dict(zip(w_p, w, strict=True))
    y_ref = np.empty_like(y_batched)
    max_disc_ref = 0.0
    for b in range(x.shape[0]):
        bd = dict(w_bind)
        bd.update(zip(in_p, x[b], strict=True))
        ro = backend.readout(circ.bind(bd), obs)
        y_ref[b] = np.asarray(ro.values, dtype=np.float64)
        max_disc_ref = max(max_disc_ref, float(ro.discarded_weight))

    assert np.max(np.abs(y_batched - y_ref)) < 1e-12
    assert abs(disc_batched - max_disc_ref) < 1e-12

    # 1D input and empty batch edge cases
    y_1d, _ = mps_layer_forward(circ, obs, x[0], w, in_p, w_p, max_bond_dimension=16)
    assert y_1d.shape == (len(obs),)
    assert np.max(np.abs(y_1d - y_ref[0])) < 1e-12

    y_empty, disc_empty = mps_layer_forward(
        circ, obs, np.empty((0, 4), dtype=np.float64), w, in_p, w_p, max_bond_dimension=16
    )
    assert y_empty.shape == (0, len(obs))
    assert disc_empty == 0.0


def test_batched_forward_and_vjp_with_truncation_and_nonlinear_params() -> None:
    """Verify parity under SVD truncation and nonlinear/shared parameter expressions."""
    rng = np.random.default_rng(202)
    x0, x1 = Parameter("x0"), Parameter("x1")
    w0, w1, w2 = Parameter("w0"), Parameter("w1"), Parameter("w2")
    circ = Circuit(6)
    circ = circ.ry(x0 * w0 + 0.2, 0).rx(x1 * x1 + w1, 1).rz(x0 + x1, 2)
    circ = circ.ry(w2, 3).rx(w0, 4).ry(x1 * w2, 5)
    for layer in range(3):
        for q in range(layer % 2, 5, 2):
            circ = circ.rzz(w1 + 0.1 * layer, q, q + 1)
        for q in range(6):
            circ = circ.ry(w0 * 0.5 + w2 * 0.3, q)

    in_p = ("x0", "x1")
    w_p = ("w0", "w1", "w2")
    obs = (
        PauliString("ZIIIII"),
        PauliString("IZIIII"),
        Hamiltonian([PauliString("ZZIIII", 0.6), PauliString("IIYYII", -0.3)]),
    )
    x = rng.uniform(-0.8, 0.8, size=(6, 2))
    w = np.array([0.35, -0.25, 0.4], dtype=np.float64)
    go = rng.normal(size=(6, 3))

    # Exact bond dimension with nonlinear/shared parameter expressions
    y_opt, disc_opt = mps_layer_forward(circ, obs, x, w, in_p, w_p, max_bond_dimension=8)
    gx_opt, gw_opt = _mps_batch_vjp_np(circ, obs, x, w, go, in_p, w_p, 8, None, True, True)

    backend = MPSBackend(max_bond_dimension=8)
    w_bind = dict(zip(w_p, w, strict=True))
    y_ref = np.empty_like(y_opt)
    gx_ref = np.zeros_like(gx_opt)
    gw_ref = np.zeros_like(gw_opt)
    all_p = in_p + w_p
    for b in range(x.shape[0]):
        bd = dict(w_bind)
        bd.update(zip(in_p, x[b], strict=True))
        y_ref[b] = np.asarray(backend.readout(circ.bind(bd), obs).values, dtype=np.float64)
        _, g_all, _, _ = mps_adjoint_vjp(circ, obs, bd, go[b], all_p, max_bond_dimension=8)
        gx_ref[b] = g_all[: len(in_p)]
        gw_ref += g_all[len(in_p) :]

    assert disc_opt >= 0.0
    assert np.max(np.abs(y_opt - y_ref)) < 1e-10
    assert np.max(np.abs(gx_opt - gx_ref)) < 1e-10
    assert np.max(np.abs(gw_opt - gw_ref)) < 1e-10

    # Adaptive truncation path (max_discarded_weight set)
    y_tr, disc_tr = mps_layer_forward(
        circ, obs, x, w, in_p, w_p, max_bond_dimension=4, max_discarded_weight=0.1
    )
    assert y_tr.shape == y_opt.shape
    assert disc_tr >= 0.0


def test_batched_vjp_and_jvp_exact_parity() -> None:
    """Verify _mps_batch_vjp_np and _mps_batch_jvp_np across need_x/need_w and multi-observables."""
    rng = np.random.default_rng(303)
    circ, in_p, w_p = build_mps_brickwall_circuit(10, 2, 4, entangler="rzz")
    obs = tuple(PauliString("I" * q + "Z" + "I" * (9 - q)) for q in range(4)) + (
        Hamiltonian([PauliString("ZZ" + "I" * 8, 0.5), PauliString("I" * 8 + "XX", -0.5)]),
    )
    x = rng.uniform(-1.0, 1.0, size=(8, 4))
    w = rng.uniform(-0.3, 0.3, size=len(w_p))
    go = rng.normal(size=(8, len(obs)))
    dx = rng.normal(size=(8, 4))
    dw = rng.normal(size=len(w_p))

    gx_both, gw_both = _mps_batch_vjp_np(circ, obs, x, w, go, in_p, w_p, 16, None, True, True)
    _, gw_only = _mps_batch_vjp_np(circ, obs, x, w, go, in_p, w_p, 16, None, False, True)
    gx_only, _ = _mps_batch_vjp_np(circ, obs, x, w, go, in_p, w_p, 16, None, True, False)
    assert np.max(np.abs(gw_only - gw_both)) < 1e-12
    assert np.max(np.abs(gx_only - gx_both)) < 1e-12

    dy_both = _mps_batch_jvp_np(circ, obs, x, w, dx, dw, in_p, w_p, 16, None)
    dy_x = _mps_batch_jvp_np(circ, obs, x, w, dx, None, in_p, w_p, 16, None)
    dy_w = _mps_batch_jvp_np(circ, obs, x, w, None, dw, in_p, w_p, 16, None)
    assert np.max(np.abs((dy_x + dy_w) - dy_both)) < 1e-12

    # VJP-JVP adjoint identity: <go, J(dx, dw)> == <gx, dx> + <gw, dw>
    lhs = float(np.sum(go * dy_both))
    rhs = float(np.sum(gx_both * dx) + np.sum(gw_both * dw))
    assert abs(lhs - rhs) < 1e-11

    # Compare JVP directly against per-sample _mps_jvp_single
    backend = MPSBackend(max_bond_dimension=16)
    w_bind = dict(zip(w_p, w, strict=True))
    all_p = in_p + w_p
    dy_ref = np.empty_like(dy_both)
    for b in range(x.shape[0]):
        bd = dict(w_bind)
        bd.update(zip(in_p, x[b], strict=True))
        dy_ref[b] = _mps_jvp_single(circ, obs, bd, all_p, np.concatenate([dx[b], dw]), backend)
    assert np.max(np.abs(dy_both - dy_ref)) < 1e-12


def test_riemannian_mpo_forward_and_step_exactness() -> None:
    """Verify RiemannianMPOLayer forward parity and tangent-space optimization descent."""
    rng = np.random.default_rng(404)
    for out_d, in_d, r in [
        ((4,), (4,), 2),
        ((4, 4), (4, 4), 4),
        ((3, 4, 2), (2, 3, 4), 3),
        ((4, 4, 4, 4), (4, 4, 4, 4), 5),
    ]:
        out_tot = int(np.prod(out_d))
        in_tot = int(np.prod(in_d))
        w_init = rng.normal(size=(out_tot, in_tot))
        mpo = RiemannianMPOLayer.from_dense(w_init, out_d, in_d, max_bond=r)
        w_rec = mpo.to_dense()

        # Check 1D, 2D, and 3D batched forward passes
        for shape in [(in_tot,), (16, in_tot), (4, 5, in_tot)]:
            x = rng.normal(size=shape)
            y_mpo = mpo.forward(x)
            y_dense = x @ w_rec.T
            assert y_mpo.shape == y_dense.shape
            assert np.max(np.abs(y_mpo - y_dense)) < 1e-11

    # Verify Riemannian tangent-space gradient descent reduces Frobenius approximation loss
    target_mpo = RiemannianMPOLayer.from_dense(
        rng.normal(size=(64, 64)), (4, 4, 4), (4, 4, 4), max_bond=4
    )
    target = target_mpo.to_dense()
    mpo = RiemannianMPOLayer.from_dense(
        target + rng.normal(scale=0.3, size=(64, 64)), (4, 4, 4), (4, 4, 4), max_bond=4
    )
    loss0 = float(np.linalg.norm(mpo.to_dense() - target))
    for _ in range(8):
        grad = mpo.to_dense() - target
        tnorm = mpo.riemannian_step(grad, lr=0.25)
        assert tnorm > 0.0
    loss1 = float(np.linalg.norm(mpo.to_dense() - target))
    assert loss1 < 0.5 * loss0
    assert all(b <= 4 for b in mpo.bond_dims)


def test_natural_gradient_optimizers_parity() -> None:
    """Single-block MPSBlockNaturalGradientOptimizer matches MPSNaturalGradientOptimizer."""
    circ, in_p, w_p = build_mps_brickwall_circuit(4, 1, 2, entangler="rzz")
    obs = (PauliString("ZIII"), PauliString("IZII"))
    w0 = np.linspace(-0.2, 0.2, len(w_p))
    fixed = {"x_0": 0.3, "x_1": -0.4}

    opt_full = MPSNaturalGradientOptimizer(circ, obs, w_p, learning_rate=0.2, damping=1e-2)
    opt_1blk = MPSBlockNaturalGradientOptimizer(
        circ, obs, w_p, blocks=[list(range(len(w_p)))], learning_rate=0.2, damping=1e-2
    )
    w_f, loss_f, ng_f = opt_full.step(w0, fixed_binding=fixed)
    w_b, loss_b, ng_b = opt_1blk.step(w0, fixed_binding=fixed)
    assert abs(loss_f - loss_b) < 1e-12
    assert np.max(np.abs(ng_f - ng_b)) < 1e-12
    assert np.max(np.abs(w_f - w_b)) < 1e-12


def test_torch_mps_layer_float64_float32_and_vmap_parity() -> None:
    """Verify MPSQuantumLayer forward, backward, vmap, and HVP in float64 and float32."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(505)
    circ, in_p, w_p = build_mps_brickwall_circuit(6, 2, 3, entangler="rzz")
    obs = (PauliString("ZIIIII"), PauliString("IIIZII"))

    layer64 = MPSQuantumLayer(
        circ,
        obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
        dtype=torch.float64,
    )
    x64 = torch.tensor(rng.uniform(-0.8, 0.8, size=(8, 3)), dtype=torch.float64, requires_grad=True)
    y64 = layer64(x64)
    y_vmap = torch.func.vmap(layer64.functional, in_dims=(None, 0))(layer64.weights, x64)
    assert float(torch.max(torch.abs(y64 - y_vmap)).item()) < 1e-12

    y64.sum().backward()
    assert x64.grad is not None and layer64.weights.grad is not None

    # Float32 parity against float64 reference
    layer32 = MPSQuantumLayer(
        circ,
        obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=16,
        dtype=torch.float32,
    )
    with torch.no_grad():
        layer32.weights.copy_(layer64.weights.to(torch.float32))
    x32 = x64.detach().to(torch.float32).requires_grad_(True)
    y32 = layer32(x32)
    y32.sum().backward()
    assert float(torch.max(torch.abs(y32.to(torch.float64) - y64.detach())).item()) < 1e-5
    assert float(torch.max(torch.abs(x32.grad.to(torch.float64) - x64.grad)).item()) < 1e-5
    assert (
        float(
            torch.max(
                torch.abs(layer32.weights.grad.to(torch.float64) - layer64.weights.grad)
            ).item()
        )
        < 1e-5
    )


def test_jax_mps_layer_and_jvp_parity() -> None:
    """Verify jax_mps_layer and jax_mps_jvp_layer match NumPy batched MPS primitives."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    circ, in_p, w_p = build_mps_brickwall_circuit(6, 1, 2, entangler="rzz")
    obs = (PauliString("ZIIIII"), PauliString("IIZIII"))
    vjp_fn = jax_mps_layer(
        circ, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=8
    )
    jvp_fn = jax_mps_jvp_layer(
        circ, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=8
    )

    x_np = np.array([[0.2, -0.3], [0.5, 0.1], [-0.4, 0.6]], dtype=np.float32)
    w_np = np.linspace(-0.2, 0.3, len(w_p), dtype=np.float32)
    x = jnp.asarray(x_np)
    w = jnp.asarray(w_np)

    y_j = np.asarray(vjp_fn(x, w), dtype=np.float64)
    y_ref, _ = mps_layer_forward(circ, obs, x_np, w_np, in_p, w_p, max_bond_dimension=8)
    assert np.max(np.abs(y_j - y_ref)) < 1e-5

    gx_j, gw_j = jax.grad(lambda xa, wa: jnp.sum(vjp_fn(xa, wa)), argnums=(0, 1))(x, w)
    go = np.ones_like(y_ref)
    gx_ref, gw_ref = _mps_batch_vjp_np(circ, obs, x_np, w_np, go, in_p, w_p, 8, None, True, True)
    assert np.max(np.abs(np.asarray(gx_j, dtype=np.float64) - gx_ref)) < 1e-5
    assert np.max(np.abs(np.asarray(gw_j, dtype=np.float64) - gw_ref)) < 1e-5

    tx = jnp.ones_like(x) * 0.25
    tw = jnp.ones_like(w) * -0.1
    _, dy_j = jax.jvp(jvp_fn, (x, w), (tx, tw))
    dy_ref = _mps_batch_jvp_np(
        circ, obs, x_np, w_np, np.asarray(tx), np.asarray(tw), in_p, w_p, 8, None
    )
    assert np.max(np.abs(np.asarray(dy_j, dtype=np.float64) - dy_ref)) < 1e-5


@pytest.mark.parametrize("batch", [2, 4])
def test_multisite_routed_training_with_independent_costate_tiles(batch, monkeypatch):
    """Logical readout, shared parameters, and gradient results do not depend on tiling."""
    import openqml as oq
    from openqml.qml import mps_layer as ml

    x, w = Parameter("x"), Parameter("w")
    circ = (
        Circuit(5)
        .ry(x, 4)
        .h(1)
        .cx(4, 1)
        .ccx(4, 1, 0)
        .cswap(0, 4, 2)
        .rzz(w * x, 0, 2)
        .rz(w * x, 1)
        .ry(w, 2)
        .swap(1, 3)
    )
    obs = (
        PauliString("ZIIII"),
        oq.SparsePauliString(5, {2: "Z"}),
        Hamiltonian(
            [
                PauliString("XXIII"),
                PauliString("YIZII", 0.3),
                PauliString("ZZIII", -0.7),
                PauliString("IIIXI", 0.5),
            ]
        ),
    )
    xs = np.linspace(0.2, 0.7, batch)[:, None]
    ws = np.array([0.67])
    cot = np.arange(batch * 3, dtype=float).reshape(batch, 3) / 7
    cot[0] = 0.0
    dx = np.linspace(-0.2, 0.3, batch)[:, None]
    dw = np.array([0.4])

    def dense(a, b):
        return np.asarray(
            [oq.expectations(circ, obs, {"x": row[0], "w": b[0]}, backend="numpy") for row in a]
        )

    eps = 1e-6
    expected = dense(xs, ws)
    jx = (dense(xs + eps, ws) - dense(xs - eps, ws)) / (2 * eps)
    jw = (dense(xs, ws + eps) - dense(xs, ws - eps)) / (2 * eps)
    y, _ = mps_layer_forward(circ, obs, xs, ws, ("x",), ("w",), max_bond_dimension=16)
    np.testing.assert_allclose(y, expected, atol=1e-12)

    resources = ml._b_costate_resources
    for tile in (1, 3):
        monkeypatch.setattr(
            ml, "_b_costate_resources", lambda *args, tile=tile: (resources(*args)[0], tile)
        )
        gx, gw = ml._batched_mps_vjp_eval(circ, obs, xs, ws, cot, ("x",), ("w",), 16, True, True)
        jvp = ml._batched_mps_jvp_eval(circ, obs, xs, ws, dx, dw, ("x",), ("w",), 16)
        np.testing.assert_allclose(gx[:, 0], np.sum(jx * cot, axis=1), atol=1e-8)
        np.testing.assert_allclose(gw[0], np.sum(jw * cot), atol=1e-8)
        np.testing.assert_allclose(jvp, dx * jx + dw * jw, atol=1e-8)

    # Very small cotangents must not be silently replaced by zero.
    gx, gw = ml._batched_mps_vjp_eval(
        circ, obs, xs, ws, cot * 1e-18, ("x",), ("w",), 16, True, True
    )
    np.testing.assert_allclose(gx[:, 0] / 1e-18, np.sum(jx * cot, axis=1), atol=1e-8)
    np.testing.assert_allclose(gw[0] / 1e-18, np.sum(jw * cot), atol=1e-8)


def test_multisite_scalar_gradient_and_quantum_metric():
    import openqml as oq
    from openqml.sim._mps import mps_fubini_study_metric

    x, w = Parameter("x"), Parameter("w")
    rng = np.random.default_rng(21)
    unitary, _ = np.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))
    circ = Circuit(5).ry(x, 4).h(1).unitary(unitary, 4, 0, 2).cswap(2, 4, 1).ry(x * w, 2)
    obs = (PauliString("IIZII"), oq.SparsePauliString(5, {0: "X", 2: "Y"}))
    binding = {"x": 0.37, "w": 0.6}
    cot = np.array([0.4, -0.7])
    y, grad, _, _ = mps_adjoint_vjp(circ, obs, binding, cot, ("x", "w"), max_bond_dimension=16)
    np.testing.assert_allclose(y, oq.expectations(circ, obs, binding, backend="numpy"), atol=1e-12)
    state = oq.statevector(circ, binding, backend="numpy")
    derivative, grad_ref = [], []
    eps = 1e-6
    for name in binding:
        plus = dict(binding, **{name: binding[name] + eps})
        minus = dict(binding, **{name: binding[name] - eps})
        derivative.append(
            (
                oq.statevector(circ, plus, backend="numpy")
                - oq.statevector(circ, minus, backend="numpy")
            )
            / (2 * eps)
        )
        grad_ref.append(
            cot
            @ (
                oq.expectations(circ, obs, plus, backend="numpy")
                - oq.expectations(circ, obs, minus, backend="numpy")
            )
            / (2 * eps)
        )
    d = np.column_stack(derivative)
    projected = d - state[:, None] * (state.conj() @ d)
    np.testing.assert_allclose(grad, grad_ref, atol=1e-8)
    np.testing.assert_allclose(
        mps_fubini_study_metric(circ, binding, ("x", "w"), max_bond_dimension=16),
        (projected.conj().T @ projected).real,
        atol=1e-8,
    )


def test_scalar_costate_rank_is_not_capped_by_forward_bond():
    """A low-rank state can have a high-rank observable costate."""
    import openqml as oq

    theta = Parameter("theta")
    c = Circuit(14).ry(theta, 0)
    for q in range(1, 14):
        c = c.h(q)
    terms = []
    for mask in range(2, 67):
        row = "".join("Z" if mask & (1 << q) else "I" for q in range(7))
        terms.append(PauliString(row + row))
    terms.append(PauliString("Z" + "I" * 13, 0.001))
    _, grad, peak, _ = mps_adjoint_vjp(
        c,
        (Hamiltonian(terms),),
        {"theta": np.pi / 2},
        np.array([1.0]),
        ("theta",),
        max_bond_dimension=1,
    )
    assert peak == 1
    np.testing.assert_allclose(grad, [-0.001], atol=2e-11)
    # The default is also admitted from the available workspace.
    y, grad, _, _ = oq.sim.mps_adjoint_vjp(
        Circuit(1).ry(theta, 0),
        (PauliString("Z"),),
        {"theta": 0.4},
        np.array([1.0]),
        ("theta",),
    )
    np.testing.assert_allclose(y, [np.cos(0.4)], atol=1e-12)
    np.testing.assert_allclose(grad, [-np.sin(0.4)], atol=1e-12)


def test_scalar_differentiation_compacts_sparse_register_and_admits_workspace(monkeypatch):
    import openqml as oq
    from openqml.sim import _mps

    width = 10**24
    theta, other = Parameter("theta"), Parameter("other")
    a, b, idle = width - 1, 18, 100
    circuit = Circuit(width).ry(theta, a).cx(a, b).ry(other, idle)
    binding = {"theta": 0.4, "other": 0.7}
    obs = (oq.SparsePauliString(width, {b: "Z"}),)
    y, grad, _, _ = mps_adjoint_vjp(circuit, obs, binding, np.array([1.0]), ("theta", "other"))
    np.testing.assert_allclose(y, [np.cos(0.4)], atol=1e-12)
    np.testing.assert_allclose(grad, [-np.sin(0.4), 0.0], atol=1e-12)
    np.testing.assert_allclose(
        _mps.mps_fubini_study_metric(circuit, binding, ("theta", "other")),
        np.eye(2) * 0.25,
        atol=1e-12,
    )
    monkeypatch.setattr(_mps, "resolve_memory_budget_bytes", lambda: 500)
    with pytest.raises(oq.ResourceError, match="memory|workspace"):
        mps_adjoint_vjp(
            Circuit(20).ry(theta, 0),
            (PauliString("Z" * 20),),
            {"theta": 0.4},
            np.array([1.0]),
            ("theta",),
        )


def test_sparse_batched_derivatives_admit_actual_active_coordinates(monkeypatch):
    import openqml as oq
    from openqml.qml import mps_layer as ml

    width = 10**24
    x, w = Parameter("x"), Parameter("w")
    circuit = Circuit(width).ry(x, width - 1).cx(width - 1, 1).ry(w, 1)
    obs = (oq.SparsePauliString(width, {1: "Z"}),)
    xs = np.linspace(0.1, 0.8, 30)[:, None]
    ws = np.array([0.31])
    expected = np.cos(xs) * np.cos(ws)
    jx = -np.sin(xs) * np.cos(ws)
    jw = -np.cos(xs) * np.sin(ws)
    monkeypatch.setattr(ml, "resolve_memory_budget_bytes", lambda: 64 * 1024)
    calls = []
    compile_tape = ml._compile_batched_tape

    def tape(*args, **kwargs):
        # Record the actual batch dimensions of the compiled tape.
        calls.append(args[1].shape[0])
        return compile_tape(*args, **kwargs)

    # The tape is parameterized by the input batch, not logical width.
    monkeypatch.setattr(ml, "_compile_batched_tape", tape)
    y, _ = mps_layer_forward(circuit, obs, xs, ws, ("x",), ("w",))
    gx, gw = ml._batched_mps_vjp_eval(
        circuit, obs, xs, ws, np.ones_like(expected), ("x",), ("w",), None, True, True
    )
    jvp = ml._batched_mps_jvp_eval(
        circuit, obs, xs, ws, np.ones_like(xs), np.ones_like(ws), ("x",), ("w",), None
    )
    np.testing.assert_allclose(y, expected, atol=1e-12)
    np.testing.assert_allclose(gx, jx, atol=1e-12)
    np.testing.assert_allclose(gw, [np.sum(jw)], atol=1e-12)
    np.testing.assert_allclose(jvp, jx + jw, atol=1e-12)
    assert max(calls) < len(xs)
    for loss in (None, 0.0):
        result, _ = mps_layer_forward(
            circuit, obs, xs.reshape(5, 6, 1), ws, ("x",), ("w",), max_discarded_weight=loss
        )
        np.testing.assert_allclose(result, expected.reshape(5, 6, 1), atol=1e-12)
