import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, tensors_close


def test_torch_vectorized_nonlinear_batch_input_weight_gradients_and_autocast():
    torch = pytest.importorskip("torch")
    from openqml import Circuit, Parameter
    from openqml.interfaces.torch import QuantumLayer

    c = Circuit(2).h(0).ry(Parameter("x").sin() * Parameter("w"), 1).crx(Parameter("x") ** 2, 0, 1)
    layer = QuantumLayer(c, ("x",), ("w",), dtype=torch.float64)
    inputs = torch.tensor([[0.13], [0.47], [-0.31]], dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([0.63], dtype=torch.float64, requires_grad=True)

    def f(x, w):
        return torch.func.functional_call(layer, {"weights": w}, (x,))

    if not (torch.autograd.gradcheck(f, (inputs, weights), atol=1e-5)):
        pytest.fail("Unexpected result.")
    if not (torch.autograd.gradgradcheck(f, (inputs, weights), atol=1e-5)):
        pytest.fail("Unexpected result.")
    if not tensors_close(layer(inputs), torch.stack([layer(row) for row in inputs])):
        pytest.fail("Numerical results differ.")
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 2), QuantumLayer.hardware_efficient(2, 1), torch.nn.Linear(2, 1)
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(torch.ones(4, 3)).float().square().mean()
    loss.backward()
    if not (all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())):
        pytest.fail("Unexpected result.")


def test_native_pennylane_torch_templates_train_with_classical_parameters():
    torch = pytest.importorskip("torch")
    qml = pytest.importorskip("pennylane")
    from openqml.interfaces.torch import NativePennyLaneLayer

    torch.manual_seed(17)
    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev, interface="torch")
    def node(inputs, weights):
        qml.AngleEmbedding(inputs, wires=[0, 1])
        qml.StronglyEntanglingLayers(weights, wires=[0, 1])
        return [qml.expval(qml.Z(i)) for i in range(2)]

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2),
        NativePennyLaneLayer(node, {"weights": (2, 2, 3)}),
        torch.nn.Linear(2, 1),
    )
    x = torch.rand(12, 2)
    y = x[:, :1] - 0.3 * x[:, 1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    losses = []
    for _ in range(30):
        optimizer.zero_grad()
        loss = (model(x) - y).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    if not (losses[-1] < losses[0] * 0.3):
        pytest.fail("Unexpected result.")
    if not (all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())):
        pytest.fail("Unexpected result.")


def test_torch_imports_native_qiskit_and_external_aer_gradcheck():
    torch = pytest.importorskip("torch")
    qiskit = pytest.importorskip("qiskit")
    pytest.importorskip("qiskit_aer")
    from qiskit.circuit import ParameterVector

    from openqml.interfaces.torch import QuantumLayer

    x = ParameterVector("x", 1)
    w = ParameterVector("w", 1)
    qc = qiskit.QuantumCircuit(2)
    qc.h(0)
    qc.ry(x[0].sin() * w[0], 1)
    qc.cx(0, 1)
    layer = QuantumLayer.from_program(qc, x, w, dtype=torch.float64, backend="aer")
    inputs = torch.tensor([[0.23], [0.41]], dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([0.63], dtype=torch.float64, requires_grad=True)

    def f(x, w):
        return torch.func.functional_call(layer, {"weights": w}, (x,))

    if not (torch.autograd.gradcheck(f, (inputs, weights), atol=1e-5)):
        pytest.fail("Unexpected result.")
    pure = QuantumLayer.from_program(qc, x, w, dtype=torch.float64)
    pure.load_state_dict(layer.state_dict())
    if not tensors_close(pure(inputs), layer(inputs), atol=1e-12, rtol=1e-12):
        pytest.fail("Numerical results differ.")


def test_jax_vectorized_nonlinear_and_aer_jit_vjp():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("qiskit_aer")
    from openqml import Circuit, Parameter
    from openqml.interfaces.jax import QuantumLayer

    c = Circuit(2).h(0).ry(Parameter("x").sin() * Parameter("w"), 1).cp(Parameter("x") ** 2, 0, 1)
    native = QuantumLayer(c, ("x",), ("w",))
    external = QuantumLayer(c, ("x",), ("w",), backend="aer")
    x = jnp.array([[0.23], [-0.47]], dtype=jnp.float32)
    w = jnp.array([0.63], dtype=jnp.float32)

    def loss(layer, w, x):
        return jnp.mean(layer(w, x) ** 2)

    vn, gn = jax.jit(jax.value_and_grad(lambda w, x: loss(native, w, x), argnums=(0, 1)))(w, x)
    ve, ge = jax.jit(jax.value_and_grad(lambda w, x: loss(external, w, x), argnums=(0, 1)))(w, x)
    if not arrays_close(vn, ve, atol=2e-6):
        pytest.fail("Numerical results differ.")
    for a, b in zip(gn, ge, strict=True):
        if not arrays_close(a, b, atol=2e-6):
            pytest.fail("Numerical results differ.")


def test_flax_optax_hybrid_model_one_optimizer():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    nn = pytest.importorskip("flax.linen")
    optax = pytest.importorskip("optax")
    from openqml import hardware_efficient
    from openqml.interfaces.flax import QuantumLayer

    spec = hardware_efficient(2, 1)

    class Hybrid(nn.Module):
        @nn.compact
        def __call__(self, x):
            x = nn.Dense(2)(x)
            x = QuantumLayer(spec.circuit, spec.input_parameters, spec.weight_parameters)(x)
            return nn.Dense(1)(x)

    x = jax.random.uniform(jax.random.key(7), (16, 2))
    target = x[:, :1] - 0.4 * x[:, 1:]
    model = Hybrid()
    params = model.init(jax.random.key(9), x)
    tx = optax.adam(0.04)
    state = tx.init(params)

    @jax.jit
    def step(params, state):
        loss, grads = jax.value_and_grad(lambda p: jnp.mean((model.apply(p, x) - target) ** 2))(
            params
        )
        updates, state = tx.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss, grads

    losses = []
    for _ in range(45):
        params, state, loss, grads = step(params, state)
        losses.append(float(loss))
    if not (losses[-1] < losses[0] * 0.3):
        pytest.fail("Unexpected result.")
    if not (all(np.isfinite(leaf).all() for leaf in jax.tree_util.tree_leaves(grads))):
        pytest.fail("Unexpected result.")
    if not (np.linalg.norm(np.asarray(grads["params"]["QuantumLayer_0"]["weights"])) > 0):
        pytest.fail("Unexpected result.")


def test_native_pennylane_jax_qnode_graph_and_flax_module():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    qml = pytest.importorskip("pennylane")
    pytest.importorskip("flax")
    from openqml.interfaces.flax import NativePennyLaneLayer as LinenQNode
    from openqml.interfaces.jax import NativePennyLaneLayer

    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev, interface="jax")
    def node(inputs, weights):
        qml.AngleEmbedding(inputs, wires=[0, 1])
        qml.StronglyEntanglingLayers(weights, wires=[0, 1])
        return [qml.expval(qml.Z(i)) for i in range(2)]

    with oq.jax.enable_x64():
        x = jnp.array([[0.23, -0.41], [0.37, 0.61]], dtype=jnp.float64)
        layer = NativePennyLaneLayer(node, {"weights": (2, 2, 3)})
        weights = layer.init(jax.random.key(3), dtype=jnp.float64)
        value, gradient = jax.jit(jax.value_and_grad(lambda w: jnp.mean(layer(w, x) ** 2)))(weights)
        if not (np.isfinite(value) and np.linalg.norm(np.asarray(gradient["weights"])) > 0):
            pytest.fail("Unexpected result.")
        module = LinenQNode(node, (2, 2, 3), dtype=jnp.float64)
        params = module.init(jax.random.key(4), x)
        out = module.apply(params, x)
        if not (out.shape == (2, 2) and np.isfinite(out).all()):
            pytest.fail("Unexpected result.")


def test_native_pennylane_noisy_device_and_mixed_readouts_keep_gradients():
    torch = pytest.importorskip("torch")
    qml = pytest.importorskip("pennylane")
    from openqml.interfaces.torch import NativePennyLaneLayer

    device = qml.device("default.mixed", wires=2)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def node(inputs, weights):
        qml.AngleEmbedding(inputs, wires=[0, 1])
        qml.StronglyEntanglingLayers(weights, wires=[0, 1])
        qml.DepolarizingChannel(0.13, wires=0)
        return [qml.expval(qml.Z(0)), qml.probs(wires=[0, 1])]

    layer = NativePennyLaneLayer(node, {"weights": (1, 2, 3)})
    x = torch.tensor([[0.17, -0.43], [0.61, 0.23]], requires_grad=True)
    result = layer(x)
    if result.shape != (2, 5):
        pytest.fail("Unexpected result.")
    result.square().mean().backward()
    if not (x.grad is not None and torch.isfinite(x.grad).all()):
        pytest.fail("Unexpected result.")
    if not (all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())):
        pytest.fail("Unexpected result.")


def test_transformer_quantum_residual_adapter_supports_token_dimensions():
    torch = pytest.importorskip("torch")
    from openqml.interfaces.torch import QuantumAdapter

    encoder = torch.nn.TransformerEncoderLayer(d_model=8, nhead=2, dropout=0, batch_first=True)
    adapter = QuantumAdapter(8, num_qubits=2, depth=1)
    x = torch.randn(2, 3, 8, requires_grad=True)
    result = adapter(encoder(x))
    if result.shape != x.shape:
        pytest.fail("Unexpected result.")
    result.square().mean().backward()
    if adapter.quantum.weights.grad is None:
        pytest.fail("Unexpected result.")
    if not (torch.linalg.vector_norm(adapter.quantum.weights.grad) > 0):
        pytest.fail("Unexpected result.")
    if not (x.grad is not None and torch.isfinite(x.grad).all()):
        pytest.fail("Unexpected result.")


def test_flax_quantum_adapter_supports_token_dimensions_and_gradients():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("flax")
    from openqml.interfaces.flax import QuantumAdapter

    module = QuantumAdapter(num_qubits=2, depth=1)
    x = jax.random.normal(jax.random.key(7), (2, 3, 8))
    params = module.init(jax.random.key(9), x)
    result = module.apply(params, x)
    if result.shape != x.shape:
        pytest.fail("Unexpected result.")
    gradient = jax.jit(jax.grad(lambda p: jnp.mean(module.apply(p, x) ** 2)))(params)
    if not (np.linalg.norm(np.asarray(gradient["params"]["quantum"]["weights"])) > 0):
        pytest.fail("Unexpected result.")


def test_torch_fullgraph_aot_compilation_preserves_forward_and_gradients():
    torch = pytest.importorskip("torch")
    from openqml.interfaces.torch import QuantumLayer

    torch.manual_seed(41)
    layer = QuantumLayer.hardware_efficient(2, 1, dtype=torch.float64)
    x = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    expected = layer(x)
    expected_grads = torch.autograd.grad(expected.square().mean(), (x, layer.weights))
    compiled = torch.compile(layer, backend="aot_eager", fullgraph=True)
    actual = compiled(x)
    actual_grads = torch.autograd.grad(actual.square().mean(), (x, layer.weights))
    if not tensors_close(actual, expected, atol=1e-12, rtol=1e-12):
        pytest.fail("Numerical results differ.")
    for a, b in zip(actual_grads, expected_grads, strict=True):
        if not tensors_close(a, b, atol=1e-12, rtol=1e-12):
            pytest.fail("Numerical results differ.")


def test_quantum_image_convolution_chunking_and_classical_optimizer():
    torch = pytest.importorskip("torch")
    from openqml.interfaces.torch import QuantumConv2d

    torch.manual_seed(43)
    layer = QuantumConv2d(1, 3, num_qubits=2, depth=1, patch_chunk_size=3, dtype=torch.float64)
    x = torch.randn(2, 1, 6, 6, dtype=torch.float64, requires_grad=True)
    actual = layer(x)
    if actual.shape != (2, 3, 3, 3):
        pytest.fail("Unexpected result.")
    actual.square().mean().backward()
    if not (all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())):
        pytest.fail("Unexpected result.")
    if not (torch.linalg.vector_norm(layer.quantum.weights.grad) > 0):
        pytest.fail("Unexpected result.")
    if not (x.grad is not None and torch.isfinite(x.grad).all()):
        pytest.fail("Unexpected result.")
    layer.patch_chunk_size = 100
    if not tensors_close(layer(x), actual, atol=1e-12, rtol=1e-12):
        pytest.fail("Numerical results differ.")


def test_external_vjp_skips_frozen_parameters():
    torch = pytest.importorskip("torch")
    from openqml import BackendCapabilities, Circuit, Parameter, expectations_batch
    from openqml.interfaces.torch import QuantumLayer

    class Engine:
        name = "frozen-parameters"
        capabilities = BackendCapabilities(native_expectations=True)

        def __init__(self):
            self.jobs = 0

        def expectations_batch(self, circuits, observables, *, options):
            self.jobs += len(circuits)
            return expectations_batch(circuits, observables)

    engine = Engine()
    c = Circuit(1).ry(Parameter("x"), 0).rz(Parameter("w"), 0)
    layer = QuantumLayer(c, ("x",), ("w",), backend=engine, dtype=torch.float64)
    x = torch.tensor([[0.41], [-0.63]], dtype=torch.float64)
    layer(x).sum().backward()
    if engine.jobs != 6:
        pytest.fail("Unexpected result.")  # two forwards + two shifts per row for w only
    layer.weights.requires_grad_(False)
    x.requires_grad_(True)
    engine.jobs = 0
    layer(x).sum().backward()
    if engine.jobs != 6:
        pytest.fail("Unexpected result.")
    if not tensors_close(x.grad[:, 0], -torch.sin(x[:, 0]), atol=1e-12, rtol=1e-12):
        pytest.fail("Numerical results differ.")


def test_unified_executor_torch_jax_wide_clbits_and_bridge_jax_vmap():
    import math

    import jax
    import jax.numpy as jnp
    import numpy as np

    from openqml import Circuit, Parameter, PauliString
    from openqml.interop.hybrid_bridge import (
        UniversalHybridBridge,
        compile_and_certify_hardware_topology,
    )
    from openqml.interop.unified_executor import UnifiedExecutionSession

    c = Circuit(1).h(0)
    for bk in ("torch", "jax"):
        sv = UnifiedExecutionSession(backend=bk).run(c, mode="statevector").statevector
        assert np.allclose(np.abs(sv) ** 2, [0.5, 0.5], atol=1e-6)
        smp = UnifiedExecutionSession(backend=bk).run(
            Circuit(1, num_clbits=1).h(0).measure(0, 0), mode="sampler", shots=32, seed=7
        )
        assert sum(smp.counts.values()) == 32

    wide = UnifiedExecutionSession(backend="numpy").run(
        Circuit(2, num_clbits=64).h(0).cx(0, 1).measure(0, 0).measure(1, 63),
        mode="sampler",
        shots=16,
        seed=0,
    )
    assert sum(wide.counts.values()) == 16 and wide.probabilities is None

    c3 = Circuit(3, num_clbits=2, global_phase=0.4).h(0).ccx(0, 1, 2)
    cert = compile_and_certify_hardware_topology(
        c3, PauliString("ZII"), coupling_edges=[(0, 1), (1, 2)]
    )
    assert cert.passed is True
    assert cert.max_abs_error < 1e-6
    assert "bit[2]" in cert.qasm3_routed
    assert "ccx" not in cert.qasm3_routed

    th = Parameter("th")
    jf = UniversalHybridBridge(Circuit(1).ry(th, 0), PauliString("Z")).to_jax_callable()
    grads = jax.jit(jax.grad(lambda x: jnp.sum(jax.vmap(jf)(x))))(
        jnp.array([[0.3], [0.7]], dtype=jnp.float32)
    )
    assert np.allclose(np.asarray(grads), [[-math.sin(0.3)], [-math.sin(0.7)]], atol=1e-4)
    v_bf16, g_bf16 = jax.jit(jax.value_and_grad(lambda p: jf(p)))(
        jnp.array([0.7], dtype=jnp.bfloat16)
    )
    assert v_bf16.dtype == jnp.bfloat16 and g_bf16.dtype == jnp.bfloat16

    n_wide = 22
    cw = Circuit(n_wide)
    for q in range(n_wide):
        cw = cw.ry(Parameter(f"w{q}"), q)
    rep = UniversalHybridBridge(
        cw, PauliString("Z" + "I" * (n_wide - 1)), backend="mps"
    ).quantum_fisher_report(np.full(n_wide, 0.2))
    assert rep["qfim"].shape == (n_wide, n_wide) and rep["cfim"] is None
