"""Construction, exception, memory and runtime resource contracts."""

import pickle

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, arrays_equal


@pytest.mark.parametrize(
    "kind",
    [
        "ValidationError",
        "ResourceError",
        "MissingDependencyError",
        "BackendError",
        "ConversionError",
    ],
)
def test_public_errors_have_one_unambiguous_root_and_pickle_roundtrip(kind):
    cls = getattr(oq, kind)
    if cls.__bases__ != (oq.OpenQMLError,):
        pytest.fail("Unexpected result.")
    error = (
        cls([oq.Diagnostic("TEST", "Structured diagnostic", "operation[2]")])
        if kind == "ConversionError"
        else cls("test")
    )
    if isinstance(error, (ValueError, MemoryError, ImportError, RuntimeError)):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.OpenQMLError):
        raise error
    restored = pickle.loads(pickle.dumps(error))
    if not (type(restored) is cls and str(restored) == str(error)):
        pytest.fail("Unexpected result.")
    if kind == "ConversionError":
        if restored.diagnostics != error.diagnostics:
            pytest.fail("Unexpected result.")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_native_numeric_failures_keep_conversion_diagnostics(value):
    from openqml.adapters._common import numeric

    with pytest.raises(oq.ConversionError) as caught:
        numeric(value, "operations[3].params[0]")
    diagnostic = caught.value.diagnostics[0]
    if diagnostic.code != "NONREAL_PARAMETER":
        pytest.fail("Unexpected result.")
    if diagnostic.location != "operations[3].params[0]":
        pytest.fail("Unexpected result.")


def test_builder_is_linear_and_freezes_independent_snapshots(monkeypatch):
    import openqml.ir as ir

    original, checked = ir._validate_operation, []

    def counted(*args):
        checked.append(None)
        return original(*args)

    monkeypatch.setattr(ir, "_validate_operation", counted)
    builder = oq.CircuitBuilder(3)
    for index in range(2000):
        if builder.ry(0.1, index % 3) is not builder:
            pytest.fail("Unexpected result.")
    circuit = builder.build()
    if len(checked) != 4000:
        pytest.fail("Unexpected result.")
    if len(circuit.operations) != 2000:
        pytest.fail("Unexpected result.")
    builder.x(0)
    if not (len(circuit.operations) == 2000 and len(builder.build().operations) == 2001):
        pytest.fail("Unexpected result.")
    if not (isinstance(circuit.operations, tuple)):
        pytest.fail("Unexpected result.")
    with pytest.raises(AttributeError):
        circuit.num_qubits = 8


def test_builder_and_immutable_circuit_preserve_effects_phase_and_matrix_payloads(monkeypatch):
    x = oq.Parameter("x")
    unitary = oq.Operation("unitary", (1,), matrix=np.diag([1, 1j]))
    branch = oq.Circuit(2).ry(x, 1).with_global_phase(x / 3)
    builder = oq.CircuitBuilder(2).h(0).append(unitary).ry(x, 1).measure(0, 3)
    builder.if_else(oq.ClassicalCondition((3,), 1), branch).with_global_phase(x / 7)
    built = builder.build()
    expected = (
        oq.Circuit(2)
        .h(0)
        .append(unitary)
        .ry(x, 1)
        .measure(0, 3)
        .if_else(oq.ClassicalCondition((3,), 1), branch)
        .with_global_phase(x / 7)
    )
    if not (built == expected and built.operations[1] is unitary):
        pytest.fail("Unexpected result.")
    clone = oq.CircuitBuilder.from_circuit(built)
    if clone.build() != built:
        pytest.fail("Unexpected result.")
    clone.reset(0).bit_flip(0.2, 1)
    if not arrays_close(
        oq.density_matrix(built, {"x": 0.4}), oq.density_matrix(expected, {"x": 0.4}), atol=1e-12
    ):
        pytest.fail("Numerical results differ.")

    def rejected(_):
        pytest.fail("Revalidated an unchanged immutable matrix")

    monkeypatch.setattr(oq.Operation, "__post_init__", rejected)
    if oq.CircuitBuilder.from_circuit(built).build().operations[1] is not unitary:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("invalid", [None, ["bad"], [oq.Operation("x", (3,))]])
def test_builder_bulk_edits_fail_before_mutating(invalid):
    builder = oq.CircuitBuilder(2).h(0)
    before = builder.build()
    with pytest.raises(oq.ValidationError):
        builder.extend(invalid)
    if builder.build() != before:
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError):
        builder.if_else(oq.ClassicalCondition((7,), 1), oq.Circuit(3))
    if not (builder.build() == before and builder.num_clbits == 0):
        pytest.fail("Unexpected result.")


def test_bulk_extend_and_measure_all_match_immutable_semantics():
    operations = [oq.Operation("x", (0,)), oq.Operation("h", (1,))]
    source = oq.Circuit(2).rz(0.2, 1)
    expanded = source.extend(iter(operations)).measure_all()
    built = oq.CircuitBuilder.from_circuit(source).extend(iter(operations)).measure_all().build()
    if not (built == expanded and len(source.operations) == 1):
        pytest.fail("Unexpected result.")
    if not (built.num_clbits == 2 and built.operations[-1].clbits == (1,)):
        pytest.fail("Unexpected result.")
    if oq.Circuit.from_json(built.to_json()) != built:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("factory", [oq.data_reuploading, oq.hardware_efficient])
def test_template_construction_uses_linear_builder(factory, monkeypatch):
    def reject(*args):
        pytest.fail("Template used repeated immutable append")

    monkeypatch.setattr(oq.Circuit, "append", reject)
    spec = factory(4, depth=20)
    if not (isinstance(spec.circuit, oq.Circuit)):
        pytest.fail("Unexpected result.")
    if spec.input_parameters != tuple(f"x_{i}" for i in range(4)):
        pytest.fail("Unexpected result.")
    if not (len(spec.weight_parameters) >= 160):
        pytest.fail("Unexpected result.")
    if not (
        np.isfinite(
            oq.expectations(
                spec.circuit, spec.observables, {name: 0.1 for name in spec.circuit.parameters}
            )
        ).all()
    ):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "qubits,batch", [((11,), (16,)), ((12, 4), (8,)), ((15, 2, 7), ()), ((9, 3), (2, 32))]
)
def test_large_numpy_contraction_matches_independent_transpose_reference(qubits, batch):
    from openqml.simulator import _apply_matrix, _TensorOps

    width = max(qubits) + 1
    rng = np.random.default_rng(91)
    state = rng.normal(size=batch + (2**width,)) + 1j * rng.normal(size=batch + (2**width,))
    dim = 2 ** len(qubits)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    original = state.copy()
    rank = len(batch)
    order = qubits + tuple(q for q in range(width) if q not in qubits)
    axes = tuple(range(rank)) + tuple(rank + q for q in order)
    inverse = tuple(range(rank)) + tuple(rank + order.index(q) for q in range(width))
    reference = (
        (
            matrix
            @ state.reshape(batch + (2,) * width)
            .transpose(axes)
            .reshape(batch + (dim, 2 ** (width - len(qubits))))
        )
        .reshape(batch + (2,) * width)
        .transpose(inverse)
        .reshape(state.shape)
    )
    result = _apply_matrix(state, matrix, qubits, width, _TensorOps())
    if not arrays_close(result, reference, atol=2e-12, rtol=2e-12):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(state, original):
        pytest.fail("Numerical results differ.")
    if np.shares_memory(state, result):
        pytest.fail("Unexpected result.")


def test_large_numpy_contraction_uses_bounded_tiles_and_preserves_batched_matrices(
    monkeypatch,
):
    import openqml.simulator as sim

    rng = np.random.default_rng(1)
    state = rng.normal(size=(2, 3, 2**14)).astype(complex)
    matrix = rng.normal(size=(2, 1, 8, 8)).astype(complex)
    original, calls = np.matmul, []

    def checked(matrix, block, **kwargs):
        calls.append(block.nbytes)
        if "out" not in kwargs:
            pytest.fail("Unexpected result.")
        return original(matrix, block, **kwargs)

    monkeypatch.setattr(np, "matmul", checked)
    result = sim._apply_matrix(state, matrix, (13, 3, 7), 14, sim._TensorOps())
    if not (len(calls) > 1 and max(calls) <= 1 << 20):
        pytest.fail("Unexpected result.")
    for i in range(2):
        for j in range(3):
            expected = sim._apply_numpy(state[i, j], matrix[i, 0], (13, 3, 7), 14)
            if not arrays_close(result[i, j], expected, atol=1e-12):
                pytest.fail("Numerical results differ.")


@pytest.mark.parametrize(
    "budget,batch,cap,expected",
    [(256, 1, None, 22), (1024, 1, None, 24), (1024, 8, None, 21), (1024, 1, 19, 19)],
)
def test_opt_in_statevector_policy_uses_memory_budget_without_relaxing_it(
    budget, batch, cap, expected
):
    with oq.compute_context(policy=oq.ComputePolicy()):
        options = oq.ExecutionOptions.for_statevector(
            budget, batch_size=batch, max_qubits=cap, seed=7
        )
        defaults = oq.ExecutionOptions()
    if not (
        options.max_qubits == expected and options.max_memory_mb == budget and options.seed == 7
    ):
        pytest.fail("Unexpected result.")
    if not (4 * 16 * batch * 2**expected <= budget * 2**20):
        pytest.fail("Unexpected result.")
    if not (defaults.max_qubits is None and defaults.max_memory_mb == 256):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_memory_mb": 0},
        {"max_memory_mb": float("inf")},
        {"max_memory_mb": 1, "batch_size": 0},
        {"max_memory_mb": 1, "max_qubits": True},
    ],
)
def test_invalid_statevector_policies_fail(kwargs):
    with pytest.raises(oq.ValidationError):
        oq.ExecutionOptions.for_statevector(**kwargs)


def test_statevector_policy_rejects_insufficient_budget():
    with pytest.raises(oq.ResourceError):
        oq.ExecutionOptions.for_statevector(1 / 2**20)


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_warm_bridge_prepares_once_and_submits_one_deterministic_row_per_forward(framework):
    lib = pytest.importorskip(framework)

    class Backend:
        name = "audit-warm-bridge"
        capabilities = oq.BackendCapabilities(
            native_expectations=True, deterministic_expectations=True
        )

        def __init__(self):
            self.preparations, self.sizes = 0, []

        def prepare_gradient_circuit(self, circuit):
            self.preparations += 1
            return circuit

        def expectations_batch(self, circuits, observables, *, options):
            self.sizes.append(len(circuits))
            return np.asarray([[np.cos(c.operations[0].params[0].constant)] for c in circuits])

    backend = Backend()
    circuit = oq.Circuit(1).ry(oq.Parameter("x") * oq.Parameter("w"), 0)
    if framework == "torch":
        layer = oq.torch.QuantumLayer(circuit, ["x"], ["w"], backend=backend, dtype=lib.float64)
        weights = lib.tensor([0.4], dtype=lib.float64)
        for value in (0.1, 0.3, 0.5):
            inputs = lib.full((16, 1), value, dtype=lib.float64)
            actual = layer.functional(weights, inputs).detach().numpy()
            if not arrays_close(actual, np.cos(value * 0.4), atol=1e-14):
                pytest.fail("Numerical results differ.")
    else:
        import jax.numpy as jnp

        layer = oq.jax.QuantumLayer(circuit, ["x"], ["w"], backend=backend)
        call = lib.jit(layer)
        for value in (0.1, 0.3, 0.5):
            actual = np.asarray(call(jnp.array([0.4]), jnp.full((16, 1), value)))
            if not arrays_close(actual, np.cos(value * 0.4), atol=1e-6):
                pytest.fail("Numerical results differ.")
    if not (backend.preparations == 1 and backend.sizes == [1, 1, 1]):
        pytest.fail("Unexpected result.")
