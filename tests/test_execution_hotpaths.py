import pickle
from dataclasses import asdict, fields, replace

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, tensors_close


def compiled_derivative(xp, backend, circuit, observable, run, name, options):
    transform = xp.func.jacrev if backend == "torch" else xp.jacrev
    if backend == "torch" and tuple(int(v) for v in xp.__version__.split(".")[:2]) < (2, 4):
        with pytest.raises(oq.ValidationError, match="PyTorch >= 2.4"):
            oq.compile_circuit(circuit, observable, backend=backend, transform=transform, **options)
        value = xp.tensor(0.2, requires_grad=True)
        return xp.autograd.grad(run({name: value}).sum(), value)[0].reshape(1)
    return oq.compile_circuit(circuit, observable, backend=backend, transform=transform, **options)(
        {name: 0.2}
    )[name]


def test_persistent_append_validates_only_new_operations_and_preserves_forks(monkeypatch):
    import openqml.ir as ir

    validate, calls, count = ir._validate_operation, 0, 8000

    def bounded(operation, width, classical):
        nonlocal calls
        calls += 1
        if not (calls <= count + 3):
            pytest.fail("Appending revalidated an immutable prefix")
        return validate(operation, width, classical)

    monkeypatch.setattr(ir, "_validate_operation", bounded)
    shared = oq.Operation("x", (0,))
    circuit = oq.Circuit(2)
    for _ in range(count):
        circuit = circuit.append(shared)
    fork = circuit.h(1)
    other = circuit.z(0)
    if calls != count + 2:
        pytest.fail("Unexpected result.")
    if not (isinstance(circuit.operations, tuple)):
        pytest.fail("Unexpected result.")
    if len(circuit.operations) != count:
        pytest.fail("Unexpected result.")
    if not (fork.operations[:-1] == other.operations[:-1] == circuit.operations):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError, match="undeclared"):
        fork.x(2)
    if len(fork.operations) != count + 1:
        pytest.fail("Unexpected result.")


def test_persistent_circuit_keeps_dataclass_and_deep_prefix_serialization_contracts():
    circuit = oq.Circuit(2).h(0).cx(0, 1)
    if fields(oq.Circuit)[1].default != ():
        pytest.fail("Unexpected result.")
    if replace(circuit, num_clbits=3).operations != circuit.operations:
        pytest.fail("Unexpected result.")
    if replace(circuit, operations=()).operations != ():
        pytest.fail("Unexpected result.")
    if asdict(circuit)["operations"][0]["name"] != "h":
        pytest.fail("Unexpected result.")
    if hash(circuit) != hash(oq.Circuit.from_json(circuit.to_json())):
        pytest.fail("Unexpected result.")
    operation = oq.Operation("x", (0,))
    for _ in range(40_000):
        circuit = circuit.append(operation)
    restored = pickle.loads(pickle.dumps(circuit))
    if restored != circuit:
        pytest.fail("Unexpected result.")
    if restored.operations[-1] != operation:
        pytest.fail("Unexpected result.")


def test_pre_prefix_pickle_state_keeps_public_fields():
    circuit = oq.Circuit(2).h(0).cx(0, 1)
    restored = object.__new__(oq.Circuit)
    restored.__setstate__(
        {
            name: getattr(circuit, name)
            for name in ("num_qubits", "operations", "num_clbits", "global_phase")
        }
    )
    if restored != circuit:
        pytest.fail("Unexpected result.")
    if restored.x(1).operations[:-1] != circuit.operations:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("wires", [(0,), (3,), (0, 3), (3, 0), (1, 2)])
def test_numpy_local_views_never_gather_input(wires, monkeypatch):
    import openqml.simulator as sim

    rng = np.random.default_rng(4)
    state = rng.normal(size=(2, 3, 16)) + 1j * rng.normal(size=(2, 3, 16))
    size = 1 << len(wires)
    matrix = rng.normal(size=(2, 1, size, size)) + 1j * rng.normal(size=(2, 1, size, size))
    order = tuple(wires) + tuple(q for q in range(4) if q not in wires)
    axes = (0, 1) + tuple(2 + q for q in order)
    inverse = (0, 1) + tuple(2 + order.index(q) for q in range(4))
    expected = matrix @ state.reshape((2, 3) + (2,) * 4).transpose(axes).reshape(2, 3, size, -1)
    expected = expected.reshape((2, 3) + (2,) * 4).transpose(inverse).reshape(state.shape)

    def reject(*args, **kwargs):
        pytest.fail("A one/two-wire gate gathered an indexed input buffer")

    monkeypatch.setattr(np, "take", reject)
    actual = sim._apply_numpy(state, matrix, wires, 4)
    if not arrays_close(actual, expected, atol=2e-14):
        pytest.fail("Numerical results differ.")
    if np.shares_memory(actual, state):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("wires", [(9,), (0,), (0, 9), (9, 0), (8, 9)])
@pytest.mark.parametrize("batched", [False, True])
def test_native_cpu_local_gates_match_numpy_with_ordered_wires(wires, batched, monkeypatch):
    import openqml.simulator as sim

    kernel = pytest.importorskip("openqml.sim._cpu_kernels")
    rng = np.random.default_rng(18)
    state = rng.normal(size=(2, 1024)) + 1j * rng.normal(size=(2, 1024))
    dimension = 1 << len(wires)
    dense = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    sparse = np.roll(np.eye(dimension, dtype=complex), 1, axis=1)
    if batched:
        dense = np.stack((dense, dense.conj().T))
        sparse = np.stack((sparse, sparse.T))
    with monkeypatch.context() as context:
        context.setattr(sim, "_cpu_kernels", None)
        expected = [sim._apply_numpy(state, matrix, wires, 10) for matrix in (dense, sparse)]
    calls = []
    original = kernel.apply

    def record(*args):
        calls.append(args[3:5])
        return original(*args)

    monkeypatch.setattr(kernel, "apply", record)
    for matrix, reference in zip((dense, sparse), expected, strict=True):
        result = sim._apply_numpy(state, matrix, wires, 10)
        if not arrays_close(result, reference, atol=1e-13):
            pytest.fail("Numerical results differ.")
    if len(calls) != 2:
        pytest.fail("Unexpected result.")


def test_default_fusion_reduces_state_passes_and_keeps_parameter_batches(monkeypatch):
    import openqml.simulator as sim

    angle = oq.Parameter("theta")
    builder = oq.CircuitBuilder(4)
    for _ in range(20):
        builder.h(3).ry(angle, 0).cx(3, 0)
    circuit = builder.build().with_global_phase(angle / 7)
    bindings = {"theta": np.array([0.2, -0.1])}
    expected = oq.statevector(circuit, bindings, backend="numpy", fusion=False)
    original, calls = sim._apply_matrix, []

    def applied(state, matrix, wires, width, ops):
        calls.append(wires)
        return original(state, matrix, wires, width, ops)

    monkeypatch.setattr(sim, "_apply_matrix", applied)
    actual = oq.statevector(circuit, bindings, backend="numpy")
    if len(calls) != 1:
        pytest.fail("Unexpected result.")
    if not arrays_close(actual, expected, atol=2e-14):
        pytest.fail("Numerical results differ.")


def test_fusion_cache_counts_shared_expression_nodes_once(monkeypatch):
    from openqml.compute import kernel
    from openqml.ir.parameters import Expression

    levels, value = 60, oq.Parameter("theta")
    for _ in range(levels):
        value = value * value
    circuit = oq.Circuit(1).ry(value, 0)
    original, counted = kernel.sys.getsizeof, []

    def bounded(current):
        if isinstance(current, Expression):
            counted.append(id(current))
            if not (len(counted) <= levels + 2):
                pytest.fail("Cache accounting expanded a shared expression tree")
        return original(current)

    with monkeypatch.context() as patch, oq.compute_context(kernel=oq.ComputeKernel()):
        patch.setattr(kernel.sys, "getsizeof", bounded)
        actual = oq.statevector(circuit, {"theta": 0.1}, backend="numpy")
    if len(counted) != len(set(counted)):
        pytest.fail("Unexpected result.")
    if not arrays_close(actual, [1, 0], atol=1e-14):
        pytest.fail("Numerical results differ.")


def test_fusion_small_budget_falls_back_without_rejecting_original_execution():
    circuit = oq.Circuit(1).h(0).x(0).h(0)
    budget = 128 / 2**20
    with oq.compute_context(policy=oq.ComputePolicy(max_memory_mb=budget)):
        actual = oq.statevector(circuit, backend="numpy", max_memory_mb=budget)
    if not arrays_close(actual, [1, 0], atol=1e-14):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_whole_graph_circuit_compilation_checks_results_and_derivatives(backend):
    xp = pytest.importorskip(backend)
    circuit = oq.Circuit(2).ry(oq.Parameter("theta"), 0).cx(0, 1)
    options = {"compiler": "eager"} if backend == "torch" else {}
    run = oq.compile_circuit(circuit, [oq.PauliString("ZI")], backend=backend, **options)
    value = run({"theta": 0.2})
    result = value.detach().numpy() if backend == "torch" else np.asarray(value)
    if not arrays_close(result, [np.cos(0.2)], atol=2e-7):
        pytest.fail("Numerical results differ.")
    gradient = compiled_derivative(
        xp, backend, circuit, [oq.PauliString("ZI")], run, "theta", options
    )
    gradient = gradient.detach().numpy() if backend == "torch" else np.asarray(gradient)
    if not arrays_close(gradient, [-np.sin(0.2)], atol=2e-7):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.NumericalError):
        run({"theta": float("nan")})
    with pytest.raises(oq.ValidationError):
        run({"missing": 0.2})


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize(
    "channel,expected,derivative",
    [
        ("amplitude_damping", np.sqrt(0.8), -0.5 / np.sqrt(0.8)),
        ("phase_damping", np.sqrt(0.8), -0.5 / np.sqrt(0.8)),
        ("depolarizing", 1 - 0.8 / 3, -4 / 3),
        ("bit_flip", 1, 0),
        ("phase_flip", 0.6, -2),
    ],
)
def test_compiled_physical_channel_retains_domain_checks_and_native_gradients(
    backend, channel, expected, derivative
):
    xp = pytest.importorskip(backend)
    circuit = getattr(oq.Circuit(1).h(0), channel)(oq.Parameter("gamma"), 0)
    options = {"compiler": "eager"} if backend == "torch" else {}
    run = oq.compile_circuit(circuit, [oq.PauliString("X")], backend=backend, **options)
    value = run({"gamma": 0.2})
    value = value.detach().numpy() if backend == "torch" else np.asarray(value)
    if not arrays_close(value, [expected], atol=2e-7):
        pytest.fail("Numerical results differ.")
    gradient = compiled_derivative(
        xp, backend, circuit, [oq.PauliString("X")], run, "gamma", options
    )
    gradient = gradient.detach().numpy() if backend == "torch" else np.asarray(gradient)
    if not arrays_close(gradient, [derivative], atol=2e-7):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.ValidationError):
        run({"gamma": 1.2})


def test_compiled_batch_admission_precedes_input_conversion():
    torch = pytest.importorskip("torch")
    circuit = oq.Circuit(2).ry(oq.Parameter("theta"), 0)
    run = oq.compile_circuit(
        circuit,
        [oq.PauliString("ZI")],
        backend="torch",
        compiler="eager",
        max_memory_mb=256 / 2**20,
    )
    with pytest.raises(oq.ResourceError):
        run({"theta": torch.ones(2)})
    noisy = oq.Circuit(1).amplitude_damping(oq.Parameter("gamma"), 0)
    run = oq.compile_circuit(
        noisy, [oq.PauliString("Z")], backend="torch", compiler="eager", max_memory_mb=256 / 2**20
    )
    with pytest.raises(oq.ResourceError):
        run({"gamma": torch.ones(2) * 0.2})


def test_independent_checked_programs_do_not_share_recompilation_budget():
    torch = pytest.importorskip("torch")
    programs = [
        oq.compile_compute(
            lambda value, offset=index: value.square() + offset,
            backend="torch",
            compiler="eager",
            fullgraph=True,
        )
        for index in range(12)
    ]
    for index, program in enumerate(programs):
        if not tensors_close(program(torch.tensor(2.0)), torch.tensor(4.0 + index)):
            pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_compiled_classical_feedback_and_noise_match_density_execution(backend):
    pytest.importorskip(backend)
    theta = oq.Parameter("theta")
    true = oq.Circuit(2).rx(theta / 2, 1).reset(0)
    false = oq.Circuit(2).ry(theta, 1)
    circuit = (
        oq.Circuit(2)
        .ry(theta, 0)
        .measure(0, 0)
        .if_else(oq.ClassicalCondition((0,)), true, false)
        .phase_flip(0.1, 1)
    )
    observable = [oq.PauliString("IX"), oq.PauliString("IZ")]
    options = {"compiler": "eager"} if backend == "torch" else {}
    run = oq.compile_circuit(circuit, observable, backend=backend, **options)
    values = {"theta": np.array([0.2, 0.7])}
    actual = run(values)
    actual = actual.detach().numpy() if backend == "torch" else np.asarray(actual)
    if not arrays_close(
        actual, oq.expectations(circuit, observable, values, backend="numpy"), atol=2e-7
    ):
        pytest.fail("Numerical results differ.")
