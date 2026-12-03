"""Cold-cache native function transforms must not retain transformed constants."""

import numpy as np
import pytest

from openqml import (
    Circuit,
    ExpectationPlan,
    HybridArchitecture,
    Parameter,
    PauliString,
    expectations,
)
from tests._comparison import tensors_close


@pytest.mark.parametrize("engine", ["statevector", "density", "planned"])
def test_repeated_cold_cache_hessians_and_eager_gradients_never_escape_transform(engine):
    torch = pytest.importorskip("torch")
    from openqml.simulator import _torch_cached_pauli_plan

    _torch_cached_pauli_plan.cache_clear()
    c, ob, amplitude = Circuit(1).ry(Parameter("x"), 0), PauliString("X"), 1
    if engine == "density":
        c, amplitude = c.phase_damping(0.2, 0), np.sqrt(0.8)
    elif engine == "planned":
        c, ob = Circuit(2).ry(Parameter("x"), 0).unitary(np.eye(4), 0, 1), PauliString("XI")
    plan = ExpectationPlan(c, (ob,)) if engine == "planned" else None

    def function(value):
        bindings = {"x": value}
        values = (
            plan.evaluate(bindings, backend="torch", like=value)
            if plan is not None
            else expectations(c, (ob,), bindings, backend="torch", like=value)
        )
        return values.sum()

    for angle in (0.3, -0.4, 0.0):
        value = torch.tensor(angle, dtype=torch.float64)
        hessian = torch.func.hessian(function)(value)
        if not tensors_close(hessian, -amplitude * value.sin()):
            pytest.fail("Numerical results differ.")
    if _torch_cached_pauli_plan.cache_info().currsize != 0:
        pytest.fail("Unexpected result.")
    with torch.inference_mode():
        function(torch.tensor(0.2, dtype=torch.float64))
    if _torch_cached_pauli_plan.cache_info().currsize != 1:
        pytest.fail("Unexpected result.")
    value = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    function(value).backward()
    if not tensors_close(value.grad, amplitude * value.cos()):
        pytest.fail("Numerical results differ.")
    if _torch_cached_pauli_plan.cache_info().currsize != 1:
        pytest.fail("Unexpected result.")
    grid = torch.linspace(-0.3, 0.4, 4, dtype=torch.float64)
    if not tensors_close(torch.func.vmap(torch.func.grad(function))(grid), amplitude * grid.cos()):
        pytest.fail("Numerical results differ.")
    for _ in range(2):
        if not tensors_close(torch.func.hessian(function)(value), -amplitude * value.sin()):
            pytest.fail("Numerical results differ.")
        if not tensors_close(function(value), amplitude * value.sin()):
            pytest.fail("Numerical results differ.")
    if _torch_cached_pauli_plan.cache_info().currsize != 1:
        pytest.fail("Unexpected result.")


def test_fake_tensor_dispatch_never_populates_the_eager_pauli_cache():
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    from openqml.sim.dense import _torch_cached_pauli_plan, _torch_pauli_plan

    _torch_cached_pauli_plan.cache_clear()
    with FakeTensorMode():
        shaped = _torch_pauli_plan("YX", torch.device("cpu"), torch.complex128)
        if not isinstance(shaped[0], FakeTensor):
            pytest.fail("Readout constants must belong to the active dispatch mode.")
    eager = _torch_pauli_plan("YX", torch.device("cpu"), torch.complex128)
    if any(isinstance(value, FakeTensor) for value in eager):
        pytest.fail("The eager cache retained a tracing tensor.")


def test_ordinary_device_readout_plans_still_reuse_cached_constants():
    torch = pytest.importorskip("torch")
    from openqml.simulator import _torch_cached_pauli_plan, _torch_pauli_plan

    _torch_cached_pauli_plan.cache_clear()
    first = _torch_pauli_plan("XY", torch.device("cpu"), torch.complex128)
    second = _torch_pauli_plan("XY", torch.device("cpu"), torch.complex128)
    if not (all(a is b for a, b in zip(first, second, strict=True))):
        pytest.fail("Unexpected result.")
    if _torch_cached_pauli_plan.cache_info().hits != 1:
        pytest.fail("Unexpected result.")


def test_network_dtype_move_refreshes_pauli_transfer_constants():
    torch = pytest.importorskip("torch")
    architecture = HybridArchitecture(2, 1, depth=1, native_execution="pauli-transfer")
    network = architecture.build("torch", backend="torch", dtype=torch.float32, device="cpu")
    plan = network._executions[0].layer.execution_plan
    if plan._torch_prepared[:2] != ("cpu", torch.float32):
        pytest.fail("Unexpected result.")
    network.double()
    if plan._torch_prepared[:2] != ("cpu", torch.float64):
        pytest.fail("Unexpected result.")
    inputs = torch.ones((1, 2), dtype=torch.float64)
    network(inputs).sum().backward()
    if network.values["stem_weight"].grad.dtype != torch.float64:
        pytest.fail("Unexpected result.")
