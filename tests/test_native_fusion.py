"""Native fusion must preserve batching, transforms and bounded execution."""

import numpy as np
import pytest

import openqml as oq
from tests import as_numpy
from tests._comparison import arrays_close, tensors_close


def test_fixed_cpu_tape_reuses_immutable_gate_data_for_state_batches(monkeypatch):
    from openqml.sim import dense

    if not hasattr(dense._cpu_kernels, "execute_gate_tape"):
        pytest.skip("The native CPU gate tape is unavailable.")
    circuit = oq.Circuit(7).h(0).cx(0, 3).ry(0.3, 1).cx(1, 5).cx(3, 5)
    expected = oq.statevector(circuit, backend="numpy", batch_shape=(2, 3), fusion=False)
    packed = []
    pack = dense._pack_cpu_tape

    def observe(gates):
        result = pack(gates)
        packed.append(result)
        return result

    monkeypatch.setattr(dense, "_pack_cpu_tape", observe)
    for _ in range(2):
        actual = oq.statevector(circuit, backend="numpy", batch_shape=(2, 3))
        np.testing.assert_allclose(actual, expected, atol=1e-13)
    assert len(packed) == 1


def test_complex64_statevector_admission_uses_the_allocated_precision():
    torch = pytest.importorskip("torch")
    circuit = oq.Circuit(17).h(0)
    limits = dict(backend="torch", max_memory_mb=4)
    state = oq.statevector(circuit, like=torch.empty((), dtype=torch.float32), **limits)
    if state.dtype != torch.complex64:
        pytest.fail("Unexpected result.")
    if not tensors_close(state[[0, 1 << 16]].abs(), torch.full((2,), 2**-0.5)):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.ResourceError, match="working budget"):
        oq.statevector(circuit, like=torch.empty((), dtype=torch.float64), **limits)


def test_compiled_phase_blocks_keep_parameter_gradients():
    torch = pytest.importorskip("torch")
    from openqml import statevector

    a = oq.Parameter("a")
    circuit = oq.Circuit(6).h(0).h(3).h(5).rzz(a.sin(), 0, 3).cp(a / 2, 5, 2).crz(a, 3, 1).t(5)

    def evaluate(value, *, fusion=True):
        return statevector(circuit, {"a": value}, backend="torch", fusion=fusion)

    value = torch.tensor([0.3, -0.4], dtype=torch.float64, requires_grad=True)
    compiled = torch.compile(evaluate, backend="eager", fullgraph=True)
    result, expected = compiled(value), evaluate(value, fusion=False)
    if not tensors_close(result, expected):
        pytest.fail("Numerical results differ.")
    if not tensors_close(
        torch.autograd.grad(result[..., 0].real.sum(), value)[0],
        torch.autograd.grad(expected[..., 0].real.sum(), value)[0],
    ):
        pytest.fail("Numerical results differ.")


def _circuit(repeats=3):
    x, y = oq.Parameter("x"), oq.Parameter("y")
    circuit = oq.Circuit(6)
    for _ in range(repeats):
        circuit = circuit.h(5).ry(x * y, 0).cx(5, 0).rz(x.sin(), 5).crx(y, 5, 0)
    return circuit.with_global_phase(x / 3)


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_native_fusion_batches_reversed_wires_and_reduces_full_state_updates(backend, monkeypatch):
    xp = pytest.importorskip(backend)
    from openqml.sim import dense

    if backend == "jax":
        xp = xp.numpy
    bindings = {"x": xp.asarray([[0.2], [-0.3]]), "y": xp.asarray([0.1, 0.3, -0.2])}
    rng = np.random.default_rng(12)
    unitary = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    circuit = _circuit(14).barrier().ccx(5, 0, 3).h(3).unitary(unitary, 5, 3)
    expected = oq.statevector(circuit, bindings, backend=backend, fusion=False)
    apply, calls = dense._apply_matrix, []

    def observe(state, matrix, wires, width, ops):
        calls.append(wires)
        return apply(state, matrix, wires, width, ops)

    monkeypatch.setattr(dense, "_apply_matrix", observe)
    result = oq.statevector(circuit, bindings, backend=backend)
    if len(calls) != 4:
        pytest.fail(
            "Unexpected result."
        )  # Two bounded groups, the three-wire gate and final fixed group.
    if not arrays_close(as_numpy(result), as_numpy(expected), atol=3e-6):
        pytest.fail("Numerical results differ.")
    if not arrays_close(np.sum(abs(as_numpy(result)) ** 2, axis=-1), 1, atol=6e-6):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_native_fusion_keeps_first_second_and_directional_derivatives(backend):
    xp = pytest.importorskip(backend)
    circuit = _circuit().barrier().x(2).cx(5, 1).cx(1, 4)
    observable = oq.PauliString("XIXIIZ")

    def objective(value, fusion=True, checkpoint=None):
        state = oq.statevector(
            circuit,
            {"x": value[0], "y": value[1]},
            backend=backend,
            fusion=fusion,
            checkpoint_interval=checkpoint,
        )
        # Include phase-sensitive amplitudes, not only real expectations.
        return state.real.sum() + state.imag.sum() / 5

    if backend == "torch":
        value = xp.tensor([0.2, -0.3], dtype=xp.float64)
        grad, hessian, jvp, vectorize = xp.func.grad, xp.func.hessian, xp.func.jvp, xp.func.vmap
    else:
        value = xp.numpy.array([0.2, -0.3])
        grad, hessian, jvp, vectorize = xp.grad, xp.hessian, xp.jvp, xp.vmap

    def reference(v):
        return objective(v, fusion=False)

    if not arrays_close(
        as_numpy(oq.statevector(circuit, {"x": value[0], "y": value[1]}, backend=backend)),
        oq.statevector(circuit, {"x": 0.2, "y": -0.3}, backend="numpy"),
        atol=3e-6,
    ):
        pytest.fail("Numerical results differ.")
    for transform in (grad, hessian):
        if not arrays_close(
            as_numpy(transform(objective)(value)), as_numpy(transform(reference)(value)), atol=3e-6
        ):
            pytest.fail("Numerical results differ.")
    for checkpoint in (None, 7):

        def candidate(v, checkpoint=checkpoint):
            return objective(v, checkpoint=checkpoint)

        actual = jvp(candidate, (value,), (value * 0 + 1,))
        expected = jvp(reference, (value,), (value * 0 + 1,))
        if not arrays_close(
            [as_numpy(v) for v in actual], [as_numpy(v) for v in expected], atol=3e-6
        ):
            pytest.fail("Numerical results differ.")
    if not arrays_close(
        as_numpy(vectorize(grad(objective))(value[None] * value[:, None])),
        as_numpy(vectorize(grad(reference))(value[None] * value[:, None])),
        atol=3e-6,
    ):
        pytest.fail("Numerical results differ.")
    options = {"compiler": "eager"} if backend == "torch" else {}
    transform = xp.func.jacrev if backend == "torch" else xp.jacrev
    if backend == "torch" and tuple(int(v) for v in xp.__version__.split(".")[:2]) < (2, 4):
        transform = None
    compiled = oq.compile_circuit(
        circuit, [observable], backend=backend, transform=transform, **options
    )
    bindings = {"x": value[0], "y": value[1]}
    actual = compiled(bindings)

    def function(v):
        return oq.expectations(circuit, [observable], v, backend=backend, fusion=False)

    expected = function(bindings) if transform is None else transform(function)(bindings)
    for a, b in zip(
        actual.values() if isinstance(actual, dict) else (actual,),
        expected.values() if isinstance(expected, dict) else (expected,),
        strict=True,
    ):
        if not arrays_close(as_numpy(a), as_numpy(b), atol=3e-6):
            pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_native_fusion_respects_small_workspace_and_repeated_cold_caches(backend, monkeypatch):
    xp = pytest.importorskip(backend)
    from openqml.sim import dense

    circuit = oq.Circuit(3).h(2).x(0).cx(2, 0).with_global_phase(oq.Parameter("x"))
    value = xp.tensor(0.2, dtype=xp.float64) if backend == "torch" else xp.numpy.asarray(0.2)
    bindings = {"x": value}
    expected = oq.statevector(circuit, bindings, backend=backend, fusion=False)
    # Four complex128 states fit; the extra 4x4 products do not.
    budget = 8 * 64 / 2**20
    apply, calls = dense._apply_matrix, []

    def observe(state, matrix, wires, width, ops):
        calls.append(wires)
        return apply(state, matrix, wires, width, ops)

    monkeypatch.setattr(dense, "_apply_matrix", observe)
    for _ in range(2):
        with oq.compute_context(policy=oq.ComputePolicy(max_memory_mb=budget)):
            result = oq.statevector(circuit, bindings, backend=backend, max_memory_mb=budget)
            if not arrays_close(as_numpy(result), as_numpy(expected), atol=2e-7):
                pytest.fail("Numerical results differ.")
    if len(calls) != 6:
        pytest.fail("Unexpected result.")
