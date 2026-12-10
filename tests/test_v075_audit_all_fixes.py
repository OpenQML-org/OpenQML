"""Comprehensive static & dynamic regression tests covering CPU, simulated GPU, simulated QPU,
quantum-classical hybrid finance boundary, and all bugfixes in v0.75.0."""

from __future__ import annotations

import importlib.util
import logging
import pathlib
import shutil
import subprocess
import sysconfig
import tempfile
import threading
import types
from unittest import mock

import numpy as np
import pytest
import torch

import openqml
from openqml import Circuit, Parameter, PauliString
from openqml.autodiff.qnode import CrossFrameworkQNode
from openqml.compute._distributed import _get_first_order_guard
from openqml.finance import _exports as fin_exports
from openqml.finance.df_dro import DeadzoneProjectionPlan, _get_deadzone_fn
from openqml.finance.dropin import QuantPortfolioOptimizer
from openqml.interop.conversion import convert
from openqml.interop.hybrid_bridge import UniversalHybridBridge
from openqml.sim import _device_ops, dense
from openqml.sim._triton_kernels import (
    launch_fused_batched_2q,
    launch_fused_batched_pauli_expectations,
)
from openqml.sim.dense import expectation

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_setup_probe_handles_mock_compiler_without_compile() -> None:
    spec = importlib.util.spec_from_file_location("openqml_setup_mod", REPO_ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    setup_mod = importlib.util.module_from_spec(spec)
    with mock.patch("setuptools.setup"):
        spec.loader.exec_module(setup_mod)

    dummy_compiler = types.SimpleNamespace(compiler_type="unix")
    assert setup_mod._probe_compile_and_link(dummy_compiler, "int f(void){return 0;}", [], []) is False
    assert setup_mod._probe_compile_and_link(None, "int f(void){return 0;}", [], []) is False


def test_c99_kernels_compile_zero_warnings_wconversion() -> None:
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not installed in environment")
    py_inc = sysconfig.get_path("include")
    np_inc = np.get_include()
    src = REPO_ROOT / "src" / "openqml" / "sim" / "_cpu_kernels.c"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_so = pathlib.Path(tmpdir) / "_cpu_kernels_test.so"
        cmd = [
            gcc,
            "-std=c99",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Wconversion",
            "-Werror",
            "-fPIC",
            "-shared",
            f"-I{py_inc}",
            f"-I{np_inc}",
            str(src),
            "-o",
            str(out_so),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"C99 compile failed:\n{res.stderr}"
        assert out_so.exists()


def test_fused_multiq_cache_thread_safety() -> None:
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for k in range(40):
                c = Circuit(4)
                c = c.ry(0.1 * (tid + 1) + 0.01 * k, 0).cx(0, 1).rz(0.2 * k, 2).cx(2, 3)
                groups = dense._cached_multiq_groups(c.operations, 4, 2)
                assert len(groups) >= 1
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Thread-safety errors in _FUSED_MULTIQ_CACHE: {errors}"


def test_finance_contains_only_genuine_quantum_classical_hybrid_modules() -> None:
    fin_dir = REPO_ROOT / "src" / "openqml" / "finance"
    actual_modules = {p.stem for p in fin_dir.glob("*.py")}
    expected_modules = {
        "__init__",
        "_exports",
        "_array",
        "_results",
        "copula",
        "credit_risk",
        "df_dro",
        "dropin",
        "pricing",
        "quantum",
        "quantum_greeks",
        "quantum_portfolio",
        "quantum_risk",
        "rough_vol_iqae",
    }
    assert actual_modules == expected_modules
    assert set(fin_exports.MODULES) == {
        "copula",
        "credit_risk",
        "df_dro",
        "dropin",
        "pricing",
        "quantum",
        "quantum_greeks",
        "quantum_portfolio",
        "quantum_risk",
        "rough_vol_iqae",
    }
    # Ensure removed pure-classical / bolt-on modules are gone
    for removed in (
        "credit_xva",
        "credit_regime",
        "hrp_bl",
        "stat_arb",
        "vol_surface",
        "stress_test",
        "qthermo_contagion",
        "qdarkpool_routing",
        "qloschmidt_regime",
        "derivatives_hedging",
        "intraday_rl",
        "allocation",
        "entropic",
        "backtest_stats",
    ):
        assert not (fin_dir / f"{removed}.py").exists()

    # Verify retained quantum portfolio optimizer & cost-aware backtest
    rng = np.random.default_rng(7)
    returns = rng.normal(0.0005, 0.012, size=(90, 4))
    opt = QuantPortfolioOptimizer(mode="cardinality", cardinality=2, max_weight=0.6, seed=42)
    alloc = opt.optimize(returns)
    assert alloc.is_quantum_path is True
    bt = opt.backtest(returns, lookback=40, rebalance_every=20, transaction_cost_bps=25.0)
    assert bt.total_transaction_costs >= 0.0


def test_qnode_batched_zne_cdr_and_pauli_prop_torch_and_jax() -> None:
    p0, p1 = Parameter("p0"), Parameter("p1")
    c = Circuit(2).ry(p0, 0).ry(p1, 1).cx(0, 1)
    obs = [PauliString("ZZ")]

    class _MockQPUExecutor:
        def run_expectation(self, circuits, observable, shots=None):
            vals = np.array(
                [float(expectation(circ, observable)) * 0.96 for circ in circuits], dtype=np.float64
            )
            ses = np.zeros_like(vals)
            return vals, ses

    noisy_exec = _MockQPUExecutor()

    for kwargs in [
        {"mitigation": "zne", "executor": noisy_exec, "mitigation_kwargs": {"scale_factors": (1.0, 3.0)}},
        {"mitigation": "cdr", "executor": noisy_exec, "mitigation_kwargs": {"num_training_circuits": 6, "seed": 1}},
        {"backend": "pauli_prop"},
    ]:
        qnode = CrossFrameworkQNode(c, obs, **kwargs)
        th = torch.tensor([[0.2, 0.4], [0.5, -0.3]], dtype=torch.float64, requires_grad=True)
        out = qnode(th)
        assert out.shape == (2, 1)
        assert torch.isfinite(out).all()
        loss = out.sum()
        loss.backward()
        assert th.grad is not None and th.grad.shape == (2, 2)
        assert torch.isfinite(th.grad).all()

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    qnode_pp = CrossFrameworkQNode(c, obs, backend="pauli_prop")
    jfn = qnode_pp.as_jax_fn()
    th_j = jnp.array([[0.2, 0.4], [0.5, -0.3]], dtype=jnp.float32)
    out_j = jfn(th_j)
    assert out_j.shape == (2, 1)
    grad_j = jax.grad(lambda x: jnp.sum(jfn(x)))(th_j)
    assert grad_j.shape == (2, 2)
    assert np.all(np.isfinite(np.asarray(grad_j)))


def test_hybrid_bridge_native_torch_fullgraph_compile_and_lazy_fallback() -> None:
    p0, p1 = Parameter("p0"), Parameter("p1")
    c = Circuit(2).ry(p0, 0).ry(p1, 1).cx(0, 1)
    bridge = UniversalHybridBridge(c, PauliString("ZZ"))

    mod = bridge.to_torch_module(init_params=[0.3, -0.4], method="adjoint")
    x = torch.tensor([[0.3, -0.4], [0.7, 0.2]], dtype=torch.float64, requires_grad=True)

    out = mod(x)
    assert out.shape == (2,)
    out.sum().backward()
    ref_val, ref_grad = bridge.value_and_grad(x.detach().numpy())
    np.testing.assert_allclose(out.detach().numpy(), ref_val, atol=1e-10)
    np.testing.assert_allclose(x.grad.numpy(), ref_grad, atol=1e-10)

    compiled = torch.compile(mod, fullgraph=True)
    out_c = compiled(x.detach())
    np.testing.assert_allclose(out_c.numpy(), ref_val, atol=1e-10)

    mod_fd = bridge.to_torch_module(init_params=[0.3, -0.4], method="finite_diff")
    with mock.patch.object(bridge, "_gradient_columns", wraps=bridge._gradient_columns) as spy_grad:
        with torch.no_grad():
            _ = mod_fd(x.detach())
        assert spy_grad.call_count == 0
        x_req = x.detach().clone().requires_grad_(True)
        y_fd = mod_fd(x_req)
        assert spy_grad.call_count == 0
        y_fd.sum().backward()
        assert spy_grad.call_count == 1


def test_triton_fused_batched_kernels_wired_in_device_ops() -> None:
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(4, 8)) + 1j * rng.normal(size=(4, 8))
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
    state = torch.tensor(raw, dtype=torch.complex128)
    cnot = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=torch.complex128,
    )

    with (
        mock.patch.object(_device_ops, "_use_triton_kernel", return_value=True),
        mock.patch("openqml.sim._triton_kernels.launch_fused_batched_2q", wraps=launch_fused_batched_2q) as spy_2q,
    ):
        out = _device_ops.apply_device_gate(state, cnot, (0, 2), 3, torch)
        assert spy_2q.call_count == 1

    ref = _device_ops.apply_device_gate(state, cnot, (0, 2), 3, torch)
    np.testing.assert_allclose(out.numpy(), ref.numpy(), atol=1e-12)

    words = ("ZII", "XYI", "ZZZ")
    with (
        mock.patch.object(_device_ops, "_use_triton_kernel", return_value=True),
        mock.patch(
            "openqml.sim._triton_kernels.launch_fused_batched_pauli_expectations",
            wraps=launch_fused_batched_pauli_expectations,
        ) as spy_pauli,
    ):
        exps = _device_ops.device_pauli_expectations(state, words)
        assert spy_pauli.call_count == 1

    ref_exps = _device_ops.device_pauli_expectations(state, words)
    np.testing.assert_allclose(exps.numpy(), ref_exps.numpy(), atol=1e-12)


def test_cached_module_level_autograd_functions_and_convert_chaining() -> None:
    # Module-level cached autograd.Function factories return identical class objects
    assert _get_first_order_guard() is _get_first_order_guard()
    assert _get_deadzone_fn() is _get_deadzone_fn()

    dz = DeadzoneProjectionPlan(budget=1.0, tc_penalty=0.05)
    u = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64, requires_grad=True)
    wp = torch.tensor([0.33, 0.33, 0.34], dtype=torch.float64)
    w = dz.torch_apply(u, wp)
    w.sum().backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()

    # Chained convert(convert(circuit, target="qasm3"), target="openqml") works seamlessly
    c = Circuit(2).h(0).cx(0, 1).ry(0.5, 1)
    qasm_res = convert(c, target="qasm3")
    ir_res = convert(qasm_res, target="openqml")
    assert ir_res.value.num_qubits == 2


def test_runtime_fallback_logs_debug_instead_of_silent_pass(caplog: pytest.LogCaptureFixture) -> None:
    from openqml.runtime import backends, scheduler

    caplog.set_level(logging.DEBUG)
    with (
        mock.patch("openqml.runtime.environment.hardware_summary", return_value={"gpu_detected": True}),
        mock.patch.object(backends, "get_backend", side_effect=[RuntimeError("mock gpu init fail"), object()]),
    ):
        backends.auto_select_backend(prefer_gpu=True, fallback="cpu")
    assert any("GPU backend initialization failed" in rec.message for rec in caplog.records)

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: (_ for _ in ()).throw(RuntimeError("mock cuda cache fail")),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    with mock.patch.dict("sys.modules", {"torch": fake_torch}):
        scheduler._release_gpu_memory()
    assert any("Failed to release cached CUDA memory" in rec.message for rec in caplog.records)


def test_bolt_on_qml_modules_removed_and_exports_clean() -> None:
    qml_dir = REPO_ROOT / "src" / "openqml" / "qml"
    for removed in (
        "qtransformer",
        "qmoe",
        "qmoe_transformer",
        "qgnn",
        "qdiffusion",
        "qssm_attention",
        "qmla_reasoning",
        "qneuro_symbolic",
        "qspiking_ode",
        "qssl",
        "qmeta",
        "qfederated",
        "qpinn",
        "qrl",
        "qbayes",
        "qcfm",
        "qcausal_discovery",
        "qcontextuality_game",
        "qholonomic_rep",
        "qinterference_memory",
        "qschrodinger_bridge",
        "conformal_ood",
        "continual",
        "contrastive",
        "xai",
    ):
        assert not (qml_dir / f"{removed}.py").exists()


def test_math_invariants_pauli_y_autodiff_c99_zne_and_finance() -> None:
    from openqml.autodiff.adjoint import adjoint_vjp
    from openqml.autodiff.gradients import parameter_shift_vjp
    from openqml.finance.df_dro import deadzone_projection_vjp, solve_deadzone_projection
    from openqml.finance.quantum_portfolio import optimize_cardinality_portfolio
    from openqml.finance.rough_vol_iqae import IterativeQuantumAmplitudeEstimator
    from openqml.sim.dense import expectations, statevector
    from openqml.sim.error_mitigation import mitigate_zne
    from openqml.sim.pauli_prop import PauliPropagationPlan

    # 1. Pauli-Y multi-backend consistency (exact matrix vs NumPy vs Torch vs Triton vs PauliProp)
    c = Circuit(3).rx(0.73, 0).ry(-0.41, 1).rz(1.12, 2).cx(0, 1).cy(1, 2).rzz(0.4, 0, 2)
    paulis = [PauliString("YII"), PauliString("XYI"), PauliString("YYI"), PauliString("XYZ"), PauliString("YYY")]
    sv = np.asarray(statevector(c, backend="numpy"), dtype=np.complex128)
    exp_np = np.asarray(expectations(c, paulis, backend="numpy"), dtype=np.float64)
    exp_th = expectations(c, paulis, backend="torch", like=torch.zeros(1, dtype=torch.float64)).detach().numpy()
    exp_pp = np.array([PauliPropagationPlan(c, ps).run().expectation for ps in paulis])
    np.testing.assert_allclose(exp_np, exp_th, atol=1e-12)
    np.testing.assert_allclose(exp_np, exp_pp, atol=1e-10)

    xm, zm, ym = [], [], []
    for ps in paulis:
        x = z = y = 0
        for q, ch in enumerate(ps.paulis):
            bit = 1 << (3 - 1 - q)
            if ch == "X":
                x |= bit
            elif ch == "Y":
                x |= bit
                z |= bit
                y += 1
            elif ch == "Z":
                z |= bit
        xm.append(x)
        zm.append(z)
        ym.append(y & 3)
    exp_tr = launch_fused_batched_pauli_expectations(
        torch.tensor(np.stack([sv, sv]), dtype=torch.complex128), xm, zm, ym
    ).numpy()[0]
    np.testing.assert_allclose(exp_tr, exp_np, atol=1e-12)

    # 2. Autodiff exactness on shared expressions + controlled/2Q rotations
    a, b = Parameter("a"), Parameter("b")
    c_ad = (
        Circuit(3)
        .rx(2.0 * a + 0.3, 0)
        .ry(a - 0.5 * b, 1)
        .crx(a, 0, 1)
        .cry(b, 1, 2)
        .rzz(a + b, 0, 1)
    )
    obs = [PauliString("XYZ"), PauliString("ZIZ")]
    cot = np.array([[0.7, -1.3]], dtype=np.float64)
    vals = {"a": 0.42, "b": -0.67}
    g_adj = np.asarray(adjoint_vjp(c_ad, obs, vals, cot, parameters=("a", "b")), dtype=np.float64).reshape(-1)
    g_ps = np.asarray(parameter_shift_vjp(c_ad, obs, vals, cot, parameters=("a", "b")), dtype=np.float64).reshape(-1)
    np.testing.assert_allclose(g_adj, g_ps, atol=1e-8)

    # 3. Smooth interior DeadzoneProjection Clarke VJP vs finite diff
    z = np.array([0.45, 0.25, 0.21, 0.09])
    w_prev = np.array([0.25, 0.25, 0.25, 0.25])
    res = solve_deadzone_projection(z, w_prev, budget=1.0, lower=0.0, upper=0.6, tc_penalty=0.05)
    assert abs(res.weights.sum() - 1.0) < 1e-10
    cot_f = np.array([1.2, -0.5, 0.8, -0.3])
    gz, _ = deadzone_projection_vjp(cot_f, res)
    eps = 1e-6
    for i in range(4):
        zp, zm_v = z.copy(), z.copy()
        zp[i] += eps
        zm_v[i] -= eps
        fd = (
            np.dot(cot_f, solve_deadzone_projection(zp, w_prev, budget=1.0, lower=0.0, upper=0.6, tc_penalty=0.05).weights)
            - np.dot(cot_f, solve_deadzone_projection(zm_v, w_prev, budget=1.0, lower=0.0, upper=0.6, tc_penalty=0.05).weights)
        ) / (2 * eps)
        assert abs(gz[i] - fd) < 1e-5

    # 4. Cardinality portfolio permutation equivariance & IQAE accuracy
    rng = np.random.default_rng(11)
    mu = np.array([0.08, 0.14, 0.05, 0.11])
    A = rng.normal(size=(4, 4)) * 0.05
    cov = A @ A.T + 0.02 * np.eye(4)
    r1 = optimize_cardinality_portfolio(expected_returns=mu, cov=cov, cardinality=2, seed=7)
    perm = np.array([2, 0, 3, 1])
    inv_perm = np.argsort(perm)
    r2 = optimize_cardinality_portfolio(expected_returns=mu[perm], cov=cov[np.ix_(perm, perm)], cardinality=2, seed=7)
    np.testing.assert_allclose(r1.weights, r2.weights[inv_perm], atol=1e-6)

    theta = 0.61
    est = IterativeQuantumAmplitudeEstimator(epsilon=0.02, alpha=0.05, seed=42).estimate(
        Circuit(1).ry(2.0 * theta, 0), objective_qubit=0
    )
    assert abs(est.amplitude - float(np.sin(theta) ** 2)) < 0.03

    # 5. ZNE exact linear noise recovery
    c_z = Circuit(2).h(0).ry(0.7, 1).cx(0, 1)
    exact_v = float(expectation(c_z, PauliString("ZZ")))

    class _LinearNoise:
        def run_expectation(self, circuits, observable, shots=None):
            base = len(c_z.operations)
            vals_arr = np.array(
                [exact_v * (1.0 - 0.05 * (len(fc.operations) / max(base, 1))) for fc in circuits],
                dtype=np.float64,
            )
            return vals_arr, np.zeros_like(vals_arr)

    zne_res = mitigate_zne(c_z, PauliString("ZZ"), _LinearNoise(), scale_factors=(1.0, 3.0), extrapolator="linear")
    assert abs(zne_res.value - exact_v) < 1e-10
