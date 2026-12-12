"""Correctness and performance tests for UniversalHybridBridge."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from unittest import mock

import numpy as np
import pytest

from openqml import Circuit, Hamiltonian, Parameter, PauliString
from openqml.interop import hybrid_bridge as hb
from openqml.interop.hybrid_bridge import UniversalHybridBridge


def _make_ansatz(n_qubits: int = 4, n_layers: int = 2) -> tuple[Circuit, int]:
    circuit = Circuit(n_qubits)
    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            circuit = circuit.ry(Parameter(f"p{idx}"), q)
            idx += 1
        for q in range(n_qubits):
            circuit = circuit.rz(Parameter(f"p{idx}"), q)
            idx += 1
        for q in range(n_qubits - 1):
            circuit = circuit.cx(q, q + 1)
    return circuit, idx


def test_strict_lazy_imports_in_fresh_subprocess() -> None:
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.hybrid_bridge\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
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


def test_torch_gradcheck_single_and_multi_observable_and_composite_expr() -> None:
    torch = pytest.importorskip("torch")

    a, b, c = Parameter("a"), Parameter("b"), Parameter("c")
    circuit = (
        Circuit(3)
        .ry(2.0 * a + b, 0)
        .rz(b - 0.5 * c, 1)
        .rx(a * c, 2)
        .cx(0, 1)
        .cx(1, 2)
        .ry(c, 0)
    )
    obs_single = PauliString("ZIZ")
    obs_multi = [PauliString("ZII"), PauliString("XXI"), Hamiltonian((PauliString("ZZI", 0.7), PauliString("IYY", -0.3)))]

    rng = np.random.default_rng(7)
    x_1d = torch.tensor(rng.uniform(-1.0, 1.0, size=(3,)), dtype=torch.float64, requires_grad=True)
    x_2d = torch.tensor(rng.uniform(-1.0, 1.0, size=(4, 3)), dtype=torch.float64, requires_grad=True)

    for obs in (obs_single, obs_multi):
        bridge = UniversalHybridBridge(circuit, obs)
        mod = bridge.to_torch_module(method="adjoint", dtype=torch.float64)
        assert torch.autograd.gradcheck(mod, (x_1d,), eps=1e-6, atol=1e-6, rtol=1e-5)
        assert torch.autograd.gradcheck(mod, (x_2d,), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_torch_forward_backward_parity_dtypes_and_retain_graph() -> None:
    torch = pytest.importorskip("torch")

    circuit, n_params = _make_ansatz(4, 2)
    obs_list = [PauliString("ZIII"), PauliString("IZII"), PauliString("XXII")]
    rng = np.random.default_rng(11)
    x_np = rng.uniform(-math.pi, math.pi, size=(8, n_params))

    for obs in (obs_list[0], obs_list):
        bridge = UniversalHybridBridge(circuit, obs)
        ref_val, ref_grad = bridge.value_and_grad(x_np)
        if bridge._multi_observable:
            weights = rng.normal(size=ref_val.shape)
            expected_grad = np.einsum("bm,bmp->bp", weights, ref_grad)
        else:
            weights = rng.normal(size=ref_val.shape)
            expected_grad = weights[:, None] * ref_grad

        # float64 exact parity
        mod64 = bridge.to_torch_module(method="adjoint", dtype=torch.float64)
        x64 = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        w64 = torch.tensor(weights, dtype=torch.float64)
        out64 = mod64(x64)
        loss64 = (out64 * w64).sum()
        loss64.backward(retain_graph=True)
        g_first = x64.grad.detach().numpy().copy()
        x64.grad.zero_()
        loss64.backward()
        g_second = x64.grad.detach().numpy().copy()

        np.testing.assert_allclose(out64.detach().numpy(), ref_val, atol=1e-10)
        np.testing.assert_allclose(g_first, expected_grad, atol=1e-10)
        np.testing.assert_allclose(g_second, expected_grad, atol=1e-10)

        # float32 parity
        mod32 = bridge.to_torch_module(method="adjoint", dtype=torch.float32)
        x32 = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        w32 = torch.tensor(weights, dtype=torch.float32)
        out32 = mod32(x32)
        (out32 * w32).sum().backward()
        assert out32.dtype == torch.float32
        assert x32.grad.dtype == torch.float32
        np.testing.assert_allclose(out32.detach().numpy(), ref_val, atol=1e-6)
        np.testing.assert_allclose(x32.grad.detach().numpy(), expected_grad, atol=1e-5)

        # torch.no_grad() inference parity
        with torch.no_grad():
            out_ng = mod64(x64)
            np.testing.assert_allclose(out_ng.numpy(), ref_val, atol=1e-10)


def test_torch_state_caching_eliminates_redundant_forward_simulation() -> None:
    torch = pytest.importorskip("torch")

    circuit, n_params = _make_ansatz(4, 2)
    bridge = UniversalHybridBridge(circuit, [PauliString("ZIII"), PauliString("XXII")])
    mod = bridge.to_torch_module(method="adjoint", dtype=torch.float64)

    rng = np.random.default_rng(19)
    x = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, n_params)), dtype=torch.float64, requires_grad=True)

    with mock.patch.object(hb, "_adjoint_forward", wraps=hb._adjoint_forward) as spy_fwd:
        y = mod(x)
        assert spy_fwd.call_count == 1
        y.sum().backward()
        assert spy_fwd.call_count == 1

    with mock.patch.object(hb, "_adjoint_forward", wraps=hb._adjoint_forward) as spy_fwd:
        vals, grads = bridge.batched_value_and_grad(x.detach())
        assert spy_fwd.call_count == 1
        assert vals.shape == (6, 2)
        assert grads.shape == (6, 2, n_params)


def test_torch_compile_fullgraph_and_zero_param_and_finite_diff() -> None:
    torch = pytest.importorskip("torch")

    # Fullgraph torch.compile parity
    p0, p1 = Parameter("p0"), Parameter("p1")
    c = Circuit(2).ry(p0, 0).rz(p1, 1).cx(0, 1)
    bridge = UniversalHybridBridge(c, PauliString("ZZ"))
    mod = bridge.to_torch_module(init_params=[0.4, -0.3], method="adjoint", dtype=torch.float64)
    compiled = torch.compile(mod, fullgraph=True)
    x = torch.tensor([[0.4, -0.3], [0.8, 0.1]], dtype=torch.float64)
    np.testing.assert_allclose(compiled(x).numpy(), mod(x).detach().numpy(), atol=1e-10)

    # Zero-parameter circuit
    c0 = Circuit(2).h(0).cx(0, 1)
    b0 = UniversalHybridBridge(c0, PauliString("ZZ"))
    mod0 = b0.to_torch_module(method="adjoint", dtype=torch.float64)
    x0 = torch.zeros((3, 0), dtype=torch.float64, requires_grad=True)
    y0 = mod0(x0)
    y0.sum().backward()
    np.testing.assert_allclose(y0.detach().numpy(), np.ones(3), atol=1e-12)
    assert x0.grad.shape == (3, 0)

    # Batched finite_diff parity vs adjoint
    c4, np4 = _make_ansatz(3, 2)
    b_fd = UniversalHybridBridge(c4, [PauliString("ZII"), PauliString("XXI")])
    rng = np.random.default_rng(23)
    batch = rng.uniform(-1.0, 1.0, size=(5, np4))
    g_adj = b_fd.gradient(batch, method="adjoint")
    g_fd = b_fd.gradient(batch, method="finite_diff")
    np.testing.assert_allclose(g_fd, g_adj, atol=1e-6)


def test_batched_value_and_grad_and_hessian_exact_parity() -> None:
    torch = pytest.importorskip("torch")

    a, b, c = Parameter("a"), Parameter("b"), Parameter("c")
    circuit = Circuit(3).ry(a + 0.5 * b, 0).rx(b, 1).rz(c, 2).cx(0, 1).cx(1, 2).ry(a, 2)
    obs_single = PauliString("ZZI")
    obs_multi = [PauliString("ZZI"), PauliString("IXX")]

    rng = np.random.default_rng(31)
    batch_np = rng.uniform(-1.5, 1.5, size=(10, 3))

    for obs in (obs_single, obs_multi):
        bridge = UniversalHybridBridge(circuit, obs)

        # Reference per-sample evaluation
        ref_vals = np.asarray([bridge.forward(row) for row in batch_np], dtype=np.float64)
        ref_grads = np.asarray([bridge.gradient(row) for row in batch_np], dtype=np.float64)

        vals_np, grads_np = bridge.batched_value_and_grad(batch_np)
        vals_t64, grads_t64 = bridge.batched_value_and_grad(torch.tensor(batch_np, dtype=torch.float64))
        vals_t32, grads_t32 = bridge.batched_value_and_grad(torch.tensor(batch_np, dtype=torch.float32))
        vals_vg, grads_vg = bridge.value_and_grad(batch_np)

        np.testing.assert_allclose(vals_np, ref_vals, atol=1e-12)
        np.testing.assert_allclose(grads_np, ref_grads, atol=1e-12)
        np.testing.assert_allclose(vals_t64, ref_vals, atol=1e-12)
        np.testing.assert_allclose(grads_t64, ref_grads, atol=1e-12)
        np.testing.assert_allclose(vals_t32, ref_vals, atol=1e-6)
        np.testing.assert_allclose(grads_t32, ref_grads, atol=1e-6)
        np.testing.assert_allclose(vals_vg, ref_vals, atol=1e-12)
        np.testing.assert_allclose(grads_vg, ref_grads, atol=1e-12)

        # Empty batch edge case
        empty_v, empty_g = bridge.batched_value_and_grad(np.empty((0, 3), dtype=np.float64))
        assert empty_v.shape[0] == 0 and empty_g.shape[0] == 0

        # Hessian exact parity against sequential finite differences of analytic gradients
        theta = batch_np[0]
        eps = 1e-5
        h_batched = bridge.hessian(theta, eps=eps)
        cols = []
        for j in range(3):
            tp = theta.copy()
            tm = theta.copy()
            tp[j] += eps
            tm[j] -= eps
            cols.append((bridge.gradient(tp) - bridge.gradient(tm)) / (2.0 * eps))
        h_ref = np.stack(cols, axis=-1)
        h_ref = 0.5 * (h_ref + np.swapaxes(h_ref, -1, -2))
        np.testing.assert_allclose(h_batched, h_ref, atol=1e-11)


def test_jax_callable_vectorized_vmap_jit_and_bfloat16_parity() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    circuit, n_params = _make_ansatz(4, 2)
    obs_single = PauliString("ZIII")
    obs_multi = [PauliString("ZIII"), PauliString("XXII")]

    rng = np.random.default_rng(43)
    x_np = rng.uniform(-1.0, 1.0, size=(8, n_params))
    x_j32 = jnp.asarray(x_np, dtype=jnp.float32)

    # Single observable: direct batch, jit(grad(sum)), jit(vmap(grad)), bfloat16
    b1 = UniversalHybridBridge(circuit, obs_single)
    jf1 = b1.to_jax_callable(method="adjoint")
    ref_v1, ref_g1 = b1.value_and_grad(x_np)

    v_batch = jax.jit(jf1)(x_j32)
    g_sum = jax.jit(jax.grad(lambda p: jnp.sum(jf1(p))))(x_j32)
    g_vmap = jax.jit(jax.vmap(jax.grad(jf1)))(x_j32)

    np.testing.assert_allclose(np.asarray(v_batch), ref_v1, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_sum), ref_g1, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_vmap), ref_g1, atol=1e-5)

    v_bf16, g_bf16 = jax.jit(jax.value_and_grad(jf1))(jnp.asarray(x_np[0], dtype=jnp.bfloat16))
    assert v_bf16.dtype == jnp.bfloat16 and g_bf16.dtype == jnp.bfloat16

    # Multi-observable: vmap and batched grad
    bm = UniversalHybridBridge(circuit, obs_multi)
    jfm = bm.to_jax_callable(method="adjoint")
    ref_vm, ref_gm = bm.value_and_grad(x_np)
    vm_out = jax.jit(jfm)(x_j32)
    gm_sum = jax.jit(jax.grad(lambda p: jnp.sum(jfm(p))))(x_j32)
    np.testing.assert_allclose(np.asarray(vm_out), ref_vm, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gm_sum), np.sum(ref_gm, axis=1), atol=1e-5)


def test_hybrid_neural_training_convergence_and_benchmark_smoke() -> None:
    torch = pytest.importorskip("torch")

    circuit, n_params = _make_ansatz(5, 2)
    obs = [PauliString("ZIIII"), PauliString("IZIII"), PauliString("XXIII")]
    bridge = UniversalHybridBridge(circuit, obs)

    torch.manual_seed(0)
    enc = torch.nn.Linear(4, n_params, dtype=torch.float64)
    qlayer = bridge.to_torch_module(method="adjoint", dtype=torch.float64)
    head = torch.nn.Linear(3, 1, dtype=torch.float64)

    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=0.05)
    x = torch.randn(12, 4, dtype=torch.float64)
    y = torch.randn(12, 1, dtype=torch.float64)

    losses = []
    t0 = time.perf_counter()
    for _ in range(6):
        opt.zero_grad()
        pred = head(qlayer(enc(x)))
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - t0

    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0]
    assert elapsed < 10.0
