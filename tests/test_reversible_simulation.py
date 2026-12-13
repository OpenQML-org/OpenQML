"""Independent execution and accuracy checks on the public simulator entry points."""

import math

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, tensors_close


def _training_circuit():
    x, y = oq.Parameter("x"), oq.Parameter("y")
    circuit = oq.Circuit(5).h(0).ry(x.sin() * y, 4).cx(4, 1)
    return circuit.u(x, y, x + y, 1).rxx(y, 3, 0).crz(x / 3, 0, 4).with_global_phase(x / 5)


def test_native_torch_inverse_sweep_matches_complex_gradients_and_hessian():
    torch = pytest.importorskip("torch")
    circuit = _training_circuit()
    x = torch.tensor([[0.21], [-0.31]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.3, -0.71, 0.5], dtype=x.dtype, requires_grad=True)

    def evaluate(mode, higher):
        state = oq.statevector(circuit, {"x": x, "y": y}, backend="torch", checkpoint_interval=mode)
        score = (state.real[..., ::3] - 0.7 * state.imag[..., 1::3].sum(-1, keepdim=True)).sum()
        grads = torch.autograd.grad(score, (x, y), create_graph=higher)
        if higher:
            grads = torch.autograd.grad(sum(v.sum() for v in grads), (x, y))
        return grads

    for higher in (False, True):
        if not tensors_close(evaluate("adjoint", higher), evaluate(None, higher)):
            pytest.fail("Numerical results differ.")


def test_torch_quantum_layer_retains_constant_full_registers_across_depth():
    torch = pytest.importorskip("torch")
    from openqml.qml.interfaces.torch import QuantumLayer

    def saved_registers(depth):
        width, seen = 7, []
        x, y = oq.Parameter("x"), oq.Parameter("y")
        circuit = oq.Circuit(width)
        for _ in range(depth):
            circuit = circuit.ry(x + y, 0).cx(0, 6).rz(y, 6).barrier()
        layer = QuantumLayer(
            circuit,
            ["x"],
            ["y"],
            [oq.PauliString("Z" + "I" * 6)],
            dtype=torch.float64,
            device="cpu",
            checkpoint_interval="adjoint",
        )

        def pack(value):
            if value.is_complex() and value.shape[-1:] == (1 << width,):
                seen.append(value.numel())
            return value

        inputs = torch.tensor([[0.3], [-0.2]], dtype=torch.float64, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda v: v):
            output = layer(inputs)
        output.sum().backward()
        if not (inputs.grad is not None and layer.weights.grad is not None):
            pytest.fail("Unexpected result.")
        return len(seen)

    if not (0 < saved_registers(2) == saved_registers(24)):
        pytest.fail("Unexpected result.")


def test_jax_reversible_jit_vjp_and_shared_nonlinear_inputs():
    jax = pytest.importorskip("jax")
    circuit = _training_circuit()

    def score(x, y, mode):
        state = oq.statevector(circuit, {"x": x, "y": y}, backend="jax", checkpoint_interval=mode)
        return (state.real[..., ::2] + 0.3 * state.imag[..., 1::2]).sum()

    x, y = jax.numpy.array([[0.3], [-0.4]]), jax.numpy.array([0.1, -0.3, 0.74])
    for a, b in zip(
        jax.jit(jax.grad(lambda a, b: score(a, b, "adjoint"), (0, 1)))(x, y),
        jax.grad(lambda a, b: score(a, b, None), (0, 1))(x, y),
        strict=True,
    ):
        if not arrays_close(a, b, atol=2e-6):
            pytest.fail("Numerical results differ.")


def test_dag_fusion_preserves_barriers_wire_order_and_reduces_state_traversals():
    from openqml.sim._fusion import fusion_program

    circuit = oq.Circuit(6)
    for _ in range(8):
        circuit = circuit.cx(5, 0).cx(4, 1).ry(0.13, 5).rx(0.41, 4)
    circuit = circuit.barrier().cx(0, 3)
    groups = fusion_program(circuit.operations, 6).groups
    if len(groups) != 3:
        pytest.fail("Unexpected result.")
    if groups[-1].qubits != (0, 3):
        pytest.fail("Unexpected result.")
    if not arrays_close(
        oq.statevector(circuit, backend="numpy"),
        oq.statevector(circuit, backend="numpy", fusion=False),
        atol=2e-14,
    ):
        pytest.fail("Numerical results differ.")


def test_routed_mps_preserves_asymmetric_readouts_and_both_operand_orders():
    rng = np.random.default_rng(43)
    matrix = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    c = oq.Circuit(6).h(4).ry(0.4, 0).cx(4, 0).swap(0, 3).unitary(matrix, 5, 1).cy(1, 5).swap(5, 2)
    words = [oq.PauliString(s) for s in ("XIZIYI", "IIIIZI", "IZIIII", "IIZIII", "ZZZZZZ")]
    exact = oq.expectations(c, words, backend="numpy")
    report = oq.sim.MPSBackend().readout(c, words)
    if not (report.routing_swaps > 0 and report.trace_distance_bound == 0):
        pytest.fail("Unexpected result.")
    if not arrays_close(report.values, exact, atol=1e-13):
        pytest.fail("Numerical results differ.")
    if not arrays_close(oq.expectations(c, words, backend="mps"), exact, atol=1e-13):
        pytest.fail("Numerical results differ.")


def test_schmidt_certificate_for_known_truncation_and_readout_norm():
    angle = 0.32
    circuit = oq.Circuit(3).ry(2 * angle, 0).cx(0, 2)
    obs = (
        oq.PauliString("ZII"),
        oq.PauliString("III"),
        oq.Hamiltonian(
            (oq.PauliString("XIX", coefficient=0.75), oq.PauliString("III", coefficient=4))
        ),
    )
    engine = oq.sim.MPSBackend(max_bond_dimension=1, max_discarded_weight=0.0)
    if engine.capabilities.exact_expectations:
        pytest.fail("Unexpected result.")
    report = engine.readout(circuit, obs)
    if report.trace_distance_bound != pytest.approx(math.sin(angle)):
        pytest.fail("Unexpected result.")
    if not arrays_close(report.absolute_error_bounds, np.sin(angle) * np.array([2, 0, 1.5])):
        pytest.fail("Numerical results differ.")
    exact = oq.expectations(circuit, obs, backend="numpy")
    if not (
        np.all(np.abs(report.values - exact) <= np.asarray(report.absolute_error_bounds) + 1e-13)
    ):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ResourceError):
        oq.sim.MPSBackend(max_bond_dimension=1).readout(circuit, obs)


def test_routed_mps_handles_wide_register_under_budget_and_admits_before_svd(monkeypatch):
    from openqml.sim import _mps

    width = 96
    c = oq.Circuit(width).ry(0.73, 0).cx(0, width - 1).swap(1, width - 1)
    obs = [oq.PauliString("I" + "Z" + "I" * (width - 2))]
    report = oq.sim.MPSBackend().readout(c, obs, options=oq.ExecutionOptions(max_memory_mb=1))
    if report.values[0] != pytest.approx(np.cos(0.73)):
        pytest.fail("Unexpected result.")
    if report.routing_swaps != width - 2:
        pytest.fail("Unexpected result.")
    monkeypatch.setattr(_mps, "_two_site", lambda *args: pytest.fail("unadmitted SVD"))
    with pytest.raises(oq.ResourceError):
        oq.sim.MPSBackend(max_work=96).readout(c, obs)
    with pytest.raises(oq.ResourceError):
        oq.sim.MPSBackend().readout(c, obs, options=oq.ExecutionOptions(max_memory_mb=0.001))


def test_sparse_mps_projects_idle_factors_and_tracks_source_wires():
    width = 10**24
    last = width - 1
    circuit = oq.Circuit(width).ry(0.55, 27).cx(27, last).swap(last, 78).h(552)
    z = oq.SparsePauliString(width, {27: "Z", 40: "Z"})
    xx = oq.SparsePauliString(width, {27: "X", 78: "X"})
    dead = oq.SparsePauliString(width, {552: "X", 40: "Y"})
    obs = (z, oq.SparseHamiltonian((xx, dead)), oq.SparsePauliString(width, {40: "Z"}))
    expected = (math.cos(0.55), math.sin(0.55), 1.0)
    engine = oq.sim.MPSBackend(layout="auto")
    result = engine.readout(circuit, obs, absolute_error=0)
    assert result.simulated_wires == (27, 78, last)
    np.testing.assert_allclose(result.values, expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(oq.expectations(circuit, obs, backend="mps"), expected, atol=1e-13)
    with pytest.raises(oq.ResourceError, match="max_qubits"):
        engine.readout(circuit, obs, options=oq.ExecutionOptions(max_qubits=3))
    with pytest.raises(oq.ResourceError):
        engine.readout(circuit, obs, options=oq.ExecutionOptions(max_memory_mb=0.001))


def test_sparse_mps_local_readouts_reuse_environments_in_site_order():
    width, count = 10**12, 96
    wires = [width - 1 - 177 * i for i in range(count)]
    circuit = oq.Circuit(width).ry(0.57, wires[0])
    for a, b in zip(wires[:-1], wires[1:], strict=True):
        circuit = circuit.cx(a, b)
    obs = tuple(oq.SparsePauliString(width, {q: "Z"}) for q in wires)
    result = oq.sim.MPSBackend(max_bond_dimension=2, max_work=4 * count).readout(circuit, obs)
    assert result.readout_transfers == 3 * count - 2
    assert result.routing_swaps == 0
    np.testing.assert_allclose(result.values, math.cos(0.57), atol=1e-13, rtol=0)


def test_sparse_mps_mixed_readouts_match_dense_and_cover_schmidt_loss():
    circuit = oq.Circuit(6).h(4).ry(0.37, 0).cx(4, 1).s(1).swap(4, 3).rxx(-0.6, 0, 3)
    xy = oq.SparsePauliString(6, {1: "Y", 3: "X"})
    one = oq.SparseHamiltonian(
        (oq.SparsePauliString(6, {3: "Z"}, -0.5), oq.SparsePauliString(6, {}, 0.5))
    )
    obs = (xy, one, oq.PauliString("ZIIZII"))
    expected = oq.expectations(circuit, obs, backend="numpy")
    report = oq.sim.MPSBackend(layout="auto").readout(circuit, obs)
    np.testing.assert_allclose(report.values, expected, atol=1e-13, rtol=0)
    engine = oq.sim.MPSBackend(max_bond_dimension=1)
    truncated = engine.readout(circuit, obs, absolute_error=0, strict=False)
    errors = np.abs(np.asarray(truncated.values) - expected)
    assert np.all(errors <= np.asarray(truncated.absolute_error_bounds) + 1e-13)
    with pytest.raises(oq.ResourceError, match="tolerance"):
        engine.readout(circuit, obs, absolute_error=0)


@pytest.mark.parametrize("framework", ["qiskit", "cirq"])
def test_imported_circuit_runs_through_dense_and_routed_readouts(framework):
    native = pytest.importorskip(framework)
    if framework == "qiskit":
        circuit = native.QuantumCircuit(4)
        circuit.ry(0.41, 3)
        circuit.cx(3, 0)
        circuit.swap(0, 1)
        circuit.rz(-0.77, 1)
    else:
        q = native.LineQubit.range(4)
        circuit = native.Circuit(
            native.I(q[2]),
            native.ry(0.41)(q[3]),
            native.CNOT(q[3], q[0]),
            native.SWAP(q[0], q[1]),
            native.rz(-0.77)(q[1]),
        )
    ir = oq.as_circuit(circuit, framework=framework)
    obs = tuple(oq.PauliString("I" * i + "Z" + "I" * (3 - i)) for i in range(4))
    reference = oq.expectations(ir, obs, backend="numpy", fusion=False)
    if not arrays_close(oq.sim.MPSBackend().readout(ir, obs).values, reference, atol=1e-13):
        pytest.fail("Numerical results differ.")
    if not arrays_close(sorted(reference), sorted([1, 1, np.cos(0.41), np.cos(0.41)]), atol=1e-13):
        pytest.fail("Numerical results differ.")


def test_phase_only_parameter_retains_native_second_derivative():
    torch = pytest.importorskip("torch")
    p = oq.Parameter("p")
    circuit = oq.Circuit(3).h(0).with_global_phase(p)
    x = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    state = oq.statevector(circuit, {"p": x}, backend="torch", checkpoint_interval="adjoint")
    (first,) = torch.autograd.grad(state[0].imag, x, create_graph=True)
    (second,) = torch.autograd.grad(first, x)
    if not tensors_close(second, -x.sin() / math.sqrt(2)):
        pytest.fail("Numerical results differ.")


def test_reversible_torch_propagates_a_tangent_on_the_input_state():
    torch = pytest.importorskip("torch")
    from openqml.sim._reversible import evolve_reversible
    from openqml.sim.dense import _TensorOps

    circuit = oq.Circuit(1).ry(oq.Parameter("p"), 0)
    angle = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    state = torch.tensor([1, 0], dtype=torch.complex128)
    tangent = torch.tensor([0, 1], dtype=torch.complex128)
    ops = _TensorOps("torch", angle)
    with torch.autograd.forward_ad.dual_level():
        initial = torch.autograd.forward_ad.make_dual(state, tangent)
        result = evolve_reversible(initial, circuit.operations, {"p": angle}, 1, ops, True, 64)
        derivative = torch.autograd.forward_ad.unpack_dual(result).tangent
    if derivative is None:
        pytest.fail("Unexpected result.")
    if not tensors_close(
        derivative, torch.stack((-angle.div(2).sin(), angle.div(2).cos())).to(state)
    ):
        pytest.fail("Numerical results differ.")


def test_mps_interaction_order_and_bidirectional_readout_sweeps():
    n = 24
    c = oq.Circuit(n)
    for i in range(n // 2):
        c = c.ry(0.1 + i / 80, i).cx(i, n - 1 - i)
    words = tuple(oq.PauliString("I" * i + "Z" + "I" * (n - i - 1)) for i in range(n))
    source = oq.sim.MPSBackend(max_bond_dimension=4, max_discarded_weight=0).readout(c, words)
    auto = oq.sim.MPSBackend(layout="auto", max_bond_dimension=4, max_discarded_weight=0).readout(
        c, words
    )
    if not (auto.routing_swaps == 0 < source.routing_swaps):
        pytest.fail("Unexpected result.")
    if not (auto.readout_transfers == 3 * n - 2 and auto.readout_transfers < n * n):
        pytest.fail("Unexpected result.")
    if not arrays_close(
        auto.values, [np.cos(0.1 + min(i, n - 1 - i) / 80) for i in range(n)], atol=1e-12
    ):
        pytest.fail("Numerical results differ.")
    # A noninvolutive physical order must agree for complex two-site coherences,
    # virtual SWAPs, and the actual loss of each routed Schmidt split.
    c = oq.Circuit(5).h(0).ry(0.25, 3).cx(0, 3).s(3).rxx(0.4, 1, 4).swap(3, 2).cx(0, 2)
    words = tuple(oq.PauliString(s) for s in ("ZIIZI", "XYZZX", "IZIIY", "IYIIY", "YIIII", "IIIIZ"))
    ref = oq.expectations(c, words, backend="numpy")
    for cap in (1, 8):
        r = oq.sim.MPSBackend(layout="auto", max_bond_dimension=cap).readout(
            c, words, absolute_error=0.001, strict=False
        )
        if not (np.all(abs(np.array(r.values) - ref) <= np.array(r.absolute_error_bounds) + 1e-12)):
            pytest.fail("Unexpected result.")


def test_numpy_phase_blocks_preserve_order_and_broadcast_parameters():
    from openqml.sim._fusion import DiagonalGroup, fusion_program

    a, b = oq.Parameter("a"), oq.Parameter("b")
    builder = oq.CircuitBuilder(10)
    for q in range(10):
        builder.h(q)
    for q in range(9, 0, -1):
        builder.crz(a, q, q - 1).cp(b, q - 1, q).rzz(a - b, q, q - 1).p(a, q)
    circuit = builder.barrier(0, 9).rx(b, 2).build()
    params = {"a": np.array([[0.16], [-0.73]]), "b": np.array([0.0, 0.4, 0.81])}
    groups = fusion_program(circuit.operations, 10, phase_blocks=True).groups
    if not (sum(isinstance(group, DiagonalGroup) for group in groups) >= 2):
        pytest.fail("Unexpected result.")
    if not (all(len(group.qubits) <= 8 for group in groups)):
        pytest.fail("Unexpected result.")
    expected = oq.statevector(circuit, params, backend="numpy", fusion=False)
    if not arrays_close(oq.statevector(circuit, params, backend="numpy"), expected, atol=2e-15):
        pytest.fail("Numerical results differ.")
