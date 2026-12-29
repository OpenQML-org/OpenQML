"""Representation selection, independent small references and admission limits."""

import math
import random

import numpy as np
import pytest

import openqml as oq
from openqml._mps import MPSBackend
from tests._comparison import arrays_close, arrays_equal, tensors_close


def test_auto_dense_execution_can_plan_in_a_core_only_install(monkeypatch):
    from openqml.interop.adapters import _common

    def unavailable(*args, **kwargs):
        raise oq.MissingDependencyError("torch")

    monkeypatch.setattr(_common, "dependency", unavailable)
    circuit = oq.Circuit(1).ry(0.25, 0)
    plan = oq.plan_execution(circuit, [oq.PauliString("Z")], method="statevector", device="auto")
    if plan.selected_method != "statevector":
        pytest.fail("Unexpected result.")
    if not arrays_close(plan.evaluate(), [np.cos(0.25)]):
        pytest.fail("Numerical results differ.")


def nonclifford_chain(width, depth=4, seed=7):
    rng = random.Random(seed)
    builder = oq.CircuitBuilder(width)
    for layer in range(depth):
        for wire in range(width):
            builder.ry(rng.uniform(-1, 1), wire).rz(rng.uniform(-1, 1), wire)
        for wire in range(layer % 2, width - 1, 2):
            builder.cx(wire, wire + 1)
    return builder.build()


@pytest.mark.parametrize("seed", range(5))
def test_random_dense_mps_and_pauli_readouts_agree(seed):
    circuit = nonclifford_chain(6, 2, seed)
    observables = (oq.PauliString("XYZXYZ"), oq.PauliString("Z" * 6))
    reference = oq.expectations(circuit, observables)
    for method in ("mps", "statevector", "density", "pauli"):
        plan = oq.plan_execution(circuit, observables, method=method, max_memory_mb=64)
        if not (plan.supported and plan.selected_method == method):
            pytest.fail("Unexpected result.")
        if not arrays_close(plan.evaluate(), reference, atol=1e-12):
            pytest.fail("Numerical results differ.")


def test_small_clifford_auto_queries_avoid_fixed_sdk_startup(monkeypatch):
    monkeypatch.setattr(
        oq.AerBackend, "_engine", lambda *a, **k: pytest.fail("Unnecessary SDK startup")
    )
    plan = oq.plan_execution(
        oq.Circuit(2).h(0).cx(0, 1), (oq.PauliString("XX"), oq.PauliString("ZZ")), max_memory_mb=16
    )
    if plan.selected_method != "pauli":
        pytest.fail("Unexpected result.")
    if not arrays_close(plan.evaluate(), (1, 1), atol=1e-12):
        pytest.fail("Numerical results differ.")


def test_nonclifford_wide_chain_uses_mps_after_expansion_rejection(monkeypatch):
    import openqml.simulator as simulator

    monkeypatch.setattr(
        simulator, "_initial_state", lambda *a, **k: pytest.fail("Dense allocation")
    )
    circuit = nonclifford_chain(96)
    observables = (oq.PauliString("Z" * 96), oq.PauliString("X" * 96))
    plan = oq.plan_execution(circuit, observables, max_memory_mb=64, max_pauli_terms=4)
    if plan.selected_method != "mps":
        pytest.fail("Unexpected result.")
    if not (any(not c.eligible and c.method == "pauli" for c in plan.candidates)):
        pytest.fail("Unexpected result.")
    if not (plan.mps_profile["max_bond"] <= 256):
        pytest.fail("Unexpected result.")
    if not (isinstance(plan._runner, MPSBackend)):
        pytest.fail("Unexpected result.")
    if plan.mps_profile["truncation"] != "none_full_bond_retained":
        pytest.fail("Unexpected result.")
    if plan.mps_profile["svd_work"] != 0:
        pytest.fail("Unexpected result.")
    values = plan.evaluate()
    if not (np.isfinite(values).all() and (np.abs(values) <= 1 + 1e-12).all()):
        pytest.fail("Unexpected result.")
    pytest.importorskip("qiskit_aer")
    reference = oq.expectations(circuit, observables, backend="aer-mps")
    if not arrays_close(values, reference, atol=1e-12):
        pytest.fail("Numerical results differ.")


def test_portable_stabilizer_counts_and_phases_on_high_wires(monkeypatch):
    from openqml._math import _count_bytes
    from openqml.sim import _extended_stabilizer, _stabilizer

    for module in (_stabilizer, _extended_stabilizer):
        monkeypatch.setattr(module, "_popcount_uint", _count_bytes)
    circuit = oq.Circuit(64).h(56).cx(56, 63)
    zero, pair = "0" * 64, "0" * 56 + "10000001"
    counts = oq.sample(circuit, 128, seed=17)
    assert set(counts) == {zero, pair}
    assert sum(counts.values()) == 128
    plan = _extended_stabilizer.ExtendedStabilizerPlan.compile(circuit.t(63).h(56))
    np.testing.assert_allclose(
        plan.amplitudes([zero, pair]), [0.5, -0.5 * np.exp(0.25j * np.pi)], atol=1e-13
    )


def test_stabilizer_matches_exact_pauli_reference_on_nonlocal_clifford_circuit(monkeypatch):
    import openqml.simulator as simulator

    monkeypatch.setattr(
        simulator, "_initial_state", lambda *a, **k: pytest.fail("Dense allocation")
    )
    rng = random.Random(31)
    builder = oq.CircuitBuilder(128)
    for _ in range(600):
        a, b = rng.sample(range(128), 2)
        builder.h(a).s(b).cx(a, b)
    circuit = builder.build()
    observables = tuple(
        oq.PauliString("".join(rng.choice("IXYZ") for _ in range(128))) for _ in range(7)
    )
    plan = oq.plan_execution(circuit, observables, max_memory_mb=16)
    if plan.selected_method != "stabilizer":
        pytest.fail("Unexpected result.")
    if not arrays_close(plan.evaluate(), oq.PauliPlan(circuit, observables).evaluate(), atol=1e-12):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        oq.expectations(circuit, observables, backend="stabilizer"), plan.evaluate()
    ):
        pytest.fail("Numerical results differ.")


def test_adaptive_backend_routes_existing_numeric_and_gradient_apis():
    theta = oq.Parameter("theta")
    circuit = oq.Circuit(2).ry(theta, 0).cx(0, 1)
    observable = oq.PauliString("ZI")
    if not (
        oq.expectation(circuit, observable, {"theta": 0.3}, backend="auto")
        == pytest.approx(np.cos(0.3))
    ):
        pytest.fail("Unexpected result.")
    jacobian = oq.parameter_shift_jacobian(circuit, (observable,), [{"theta": 0.3}], backend="auto")
    if not arrays_close(jacobian, [[[-np.sin(0.3)]]], atol=1e-12):
        pytest.fail("Numerical results differ.")
    if oq.get_backend("auto").capabilities.deterministic_expectations:
        pytest.fail("Unexpected result.")
    if not (oq.get_backend("cpu").capabilities.deterministic_expectations):
        pytest.fail("Unexpected result.")


def test_mps_admission_rejects_excessive_bonds_without_execution(monkeypatch):
    def fail(*a, **k):
        pytest.fail("An inadmissible circuit reached a simulator")

    monkeypatch.setattr(MPSBackend, "expectations_batch", fail)
    for circuit in (nonclifford_chain(80, 50), oq.Circuit(80).ry(0.3, 0).ccx(0, 2, 79)):
        plan = oq.plan_execution(
            circuit,
            (oq.PauliString("Z" * 80),),
            method="mps",
            max_memory_mb=16,
            max_bond_dimension=1,
        )
        if plan.supported:
            pytest.fail("Unexpected result.")
        with pytest.raises(oq.ResourceError, match="MPS|mps"):
            plan.evaluate()


def test_schmidt_bounds_cover_small_dense_ranks_at_every_cut():
    circuit = nonclifford_chain(8)
    plan = oq.plan_execution(circuit, (oq.PauliString("Z" * 8),), method="mps", max_memory_mb=16)
    state = oq.statevector(circuit)
    ranks = [np.linalg.matrix_rank(state.reshape(1 << cut, -1), tol=1e-12) for cut in range(1, 8)]
    if not (max(ranks) <= plan.mps_profile["max_bond"]):
        pytest.fail("Unexpected result.")


def test_memory_derived_dense_capacity_has_no_fixed_twenty_wire_ceiling(monkeypatch):
    import openqml.simulator as simulator

    class ReachedAllocation(Exception):
        pass

    def allocation(*a, **k):
        raise ReachedAllocation

    monkeypatch.setattr(simulator, "_initial_state", allocation)
    with pytest.raises(ReachedAllocation):
        oq.statevector(oq.Circuit(24), max_memory_mb=1024)
    with pytest.raises(oq.ResourceError):
        oq.statevector(oq.Circuit(24), max_memory_mb=math.nextafter(1024, 0))
    if not (oq.estimate_resources(oq.Circuit(22), max_memory_mb=256).within_statevector_policy):
        pytest.fail("Unexpected result.")
    if oq.estimate_resources(oq.Circuit(23), max_memory_mb=256).within_statevector_policy:
        pytest.fail("Unexpected result.")


def test_density_memory_boundary_uses_exact_integer_arithmetic():
    from openqml.density import _resource_check

    _resource_check(oq.Circuit(11), None, 256)
    with pytest.raises(oq.ResourceError):
        _resource_check(oq.Circuit(11), None, math.nextafter(256, 0))


def test_automatic_budget_observes_container_available_memory(monkeypatch):
    import openqml.adaptive as adaptive

    monkeypatch.setattr(adaptive, "_available_memory", lambda: 12 * 2**30)
    plan = oq.plan_execution(oq.Circuit(30), (oq.PauliString("Z" * 30),))
    if plan.max_memory_mb != 3072:
        pytest.fail("Unexpected result.")
    monkeypatch.setattr(adaptive, "_available_memory", lambda: 100 * 2**30)
    if oq.plan_execution(oq.Circuit(1), (oq.PauliString("Z"),)).max_memory_mb != 25 * 1024:
        pytest.fail("Unexpected result.")


def test_unavailable_gpu_is_visible_and_never_silently_required(monkeypatch):
    import openqml.adaptive as adaptive

    monkeypatch.setattr(adaptive, "_gpu_status", lambda: (False, 0))
    c, obs = oq.Circuit(3).ry(0.31, 0), (oq.PauliString("ZII"),)
    required = oq.plan_execution(c, obs, method="statevector", device="GPU", max_memory_mb=16)
    if required.supported:
        pytest.fail("Unexpected result.")
    if oq.plan_execution(c, obs, device="GPU", max_memory_mb=16).supported:
        pytest.fail("Unexpected result.")
    automatic = oq.plan_execution(c, obs, method="statevector", device="auto", max_memory_mb=16)
    if automatic.selected_method != "statevector":
        pytest.fail("Unexpected result.")
    if automatic.candidates[-1].eligible:
        pytest.fail("Unexpected result.")


def test_cuda_dense_adaptive_execution_matches_cpu_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A CUDA device is required for GPU execution validation")
    c = nonclifford_chain(5, 3)
    obs = (oq.PauliString("XYZXY"),)
    plan = oq.plan_execution(c, obs, method="statevector", device="GPU", max_memory_mb=16)
    if plan.selected_method != "statevector-gpu":
        pytest.fail("Unexpected result.")
    if not arrays_close(plan.evaluate(), oq.expectations(c, obs), atol=1e-12):
        pytest.fail("Numerical results differ.")
    c = oq.Circuit(2).ry(oq.Parameter("theta"), 0).cx(0, 1)
    plan = oq.plan_execution(
        c, (oq.PauliString("ZI"),), method="statevector", device="GPU", max_memory_mb=16
    )
    value = torch.tensor(0.31, device="cuda", dtype=torch.float64, requires_grad=True)
    result = plan.evaluate({"theta": value}, backend="torch", like=value)[0]
    first = torch.autograd.grad(result, value, create_graph=True)[0]
    second = torch.autograd.grad(first, value)[0]
    if second.item() != pytest.approx(-np.cos(0.31), abs=1e-12):
        pytest.fail("Unexpected result.")


def test_noise_and_feedback_are_budgeted_as_density_not_assumed_clifford():
    c = (
        oq.Circuit(2)
        .h(0)
        .measure(0, 0)
        .if_else(oq.ClassicalCondition((0,), 1), oq.Circuit(2).x(1))
        .amplitude_damping(0.13, 1)
    )
    obs = (oq.PauliString("ZI"), oq.PauliString("IZ"))
    plan = oq.plan_execution(c, obs, max_memory_mb=16)
    if plan.selected_method != "density":
        pytest.fail("Unexpected result.")
    if not arrays_close(plan.evaluate(), oq.expectations(c, obs), atol=1e-12):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.ValidationError):
        oq.plan_execution(c, obs, max_memory_mb=0)
    for method in ("statevector", "tensor-network"):
        rejected = oq.plan_execution(c, obs, method=method, max_memory_mb=16)
        if rejected.supported:
            pytest.fail("Unexpected result.")
        if not (rejected.candidates[0].reason.endswith("requires a unitary circuit.")):
            pytest.fail("Unexpected result.")
    rejected = oq.plan_execution(c, obs, device="GPU", max_memory_mb=16)
    if rejected.supported:
        pytest.fail("Unexpected result.")


def test_rejected_explicit_width_limit_is_inspectable(monkeypatch):
    monkeypatch.setattr(
        "openqml.adaptive._available_memory",
        lambda: pytest.fail("Memory must not be probed for an already rejected width"),
    )
    plan = oq.plan_execution(oq.Circuit(50), (oq.PauliString("Z" * 50),), max_qubits=40)
    if not (not plan.supported and "max_qubits" in plan.to_dict()["candidates"][0]["reason"]):
        pytest.fail("Unexpected result.")
    if plan.memory_policy != "not_queried_after_explicit_width_rejection":
        pytest.fail("Unexpected result.")


def test_exact_mps_uses_no_svd_for_reversed_wires_and_opaque_two_site_gates(monkeypatch):
    rng = np.random.default_rng(3)
    matrix = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    circuit = oq.Circuit(4).ry(0.31, 1).rx(-0.17, 2).cy(2, 1).crx(0.41, 3, 2).unitary(matrix, 1, 0)
    obs = (oq.PauliString("XYZI"), oq.PauliString("ZZXY"), oq.PauliString("IXYI"))
    monkeypatch.setattr(oq.ComputeKernel, "svd", lambda *a, **kw: pytest.fail("Exact MPS used SVD"))
    if not arrays_close(
        oq.expectations(circuit, obs, backend="mps"), oq.expectations(circuit, obs), atol=1e-12
    ):
        pytest.fail("Numerical results differ.")


def test_mps_hybrid_gradients_match_native_torch_and_share_one_optimizer():
    torch = pytest.importorskip("torch")
    spec = oq.data_reuploading(3, depth=1)
    native = oq.torch.QuantumLayer.from_spec(spec, dtype=torch.float64)
    numeric = oq.torch.QuantumLayer.from_spec(spec, dtype=torch.float64, backend="mps")
    with torch.no_grad():
        numeric.weights.copy_(native.weights)
    x = torch.tensor([[0.2, -0.1, 0.3], [-0.3, 0.4, 0.2]], dtype=torch.float64, requires_grad=True)
    expected = native(x).square().sum()
    expected_grads = torch.autograd.grad(expected, (x, native.weights))
    actual = numeric(x).square().sum()
    actual_grads = torch.autograd.grad(actual, (x, numeric.weights))
    for left, right in zip(actual_grads, expected_grads, strict=True):
        if not tensors_close(left, right, atol=1e-10, rtol=1e-10):
            pytest.fail("Numerical results differ.")
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 3, dtype=torch.float64),
        numeric,
        torch.nn.Linear(3, 1, dtype=torch.float64),
    )
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    model(x.detach()).square().mean().backward()
    if not (all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())):
        pytest.fail("Unexpected result.")
    optimizer.step()
    if not (all(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("framework", ("torch", "jax"))
def test_adaptive_pauli_native_autodiff_retains_second_derivatives(framework):
    pytest.importorskip(framework)
    angle = oq.Parameter("theta")
    circuit = oq.Circuit(2).ry(angle, 0).cx(0, 1)
    plan = oq.plan_execution(circuit, (oq.PauliString("ZI"),), max_memory_mb=16)
    if plan.selected_method != "pauli":
        pytest.fail("Unexpected result.")
    if framework == "torch":
        value = oq.torch.tensor(0.31, requires_grad=True, dtype=oq.torch.float64)
        result = plan.evaluate({"theta": value}, backend="torch", like=value)[0]
        first = oq.torch.autograd.grad(result, value, create_graph=True)[0]
        second = oq.torch.autograd.grad(first, value)[0]
        if second.item() != pytest.approx(-np.cos(0.31), abs=1e-12):
            pytest.fail("Unexpected result.")
    else:
        with oq.jax.enable_x64():
            value = oq.jax.numpy.asarray(0.31)
            second = oq.jax.jit(
                oq.jax.hessian(lambda x: plan.evaluate({"theta": x}, backend="jax", like=x)[0])
            )(value)
            if float(second) != pytest.approx(-np.cos(0.31), abs=1e-12):
                pytest.fail("Unexpected result.")


def test_wide_mps_hybrid_layer_uses_numeric_gradients_without_dense_allocation(monkeypatch):
    import openqml.simulator as simulator

    pytest.importorskip("torch")
    monkeypatch.setattr(
        simulator, "_initial_state", lambda *a, **k: pytest.fail("Dense allocation")
    )
    builder = oq.CircuitBuilder(64).ry(oq.Parameter("x") * oq.Parameter("w"), 0)
    for wire in range(63):
        builder.cx(wire, wire + 1)
    layer = oq.torch.QuantumLayer(
        builder.build(),
        ("x",),
        ("w",),
        (oq.PauliString("Z" + "I" * 63),),
        backend="mps",
        dtype=oq.torch.float64,
    )
    with oq.torch.no_grad():
        layer.weights.fill_(0.7)
    value = oq.torch.tensor([[0.31]], dtype=oq.torch.float64)
    output = layer(value)[0, 0]
    output.backward()
    if output.item() != pytest.approx(np.cos(0.31 * 0.7), abs=1e-12):
        pytest.fail("Unexpected result.")
    if layer.weights.grad[0].item() != pytest.approx(-0.31 * np.sin(0.31 * 0.7), abs=1e-12):
        pytest.fail("Unexpected result.")


def test_layer_default_width_is_optional_and_compiled_growth_remains_bounded(monkeypatch):
    import openqml.simulator as simulator

    pytest.importorskip("torch")
    monkeypatch.setattr(
        simulator, "_initial_state", lambda *a, **k: pytest.fail("Dense allocation")
    )
    angle = oq.Parameter("x") * oq.Parameter("w")
    layer = oq.torch.QuantumLayer(
        oq.Circuit(64).ry(angle, 0),
        ("x",),
        ("w",),
        (oq.PauliString("Z" + "I" * 63),),
        execution_method="pauli",
        dtype=oq.torch.float64,
    )
    value = oq.torch.tensor([[0.31]], dtype=oq.torch.float64)
    if layer.limits["max_qubits"] is not None:
        pytest.fail("Unexpected result.")
    if not tensors_close(layer(value)[0, 0], oq.torch.cos(value[0, 0] * layer.weights[0])):
        pytest.fail("Numerical results differ.")


def test_native_clifford_counts_preserve_joint_support_and_classical_projection():
    builder = oq.CircuitBuilder(52)
    for q in range(18):
        builder.h(q).cx(q, q + 20)
    circuit = builder.x(51).build()
    counts = oq.sample(circuit, 173, seed=17, max_memory_mb=4)
    if not (sum(counts.values()) == 173 and len(counts) > 1):
        pytest.fail("Unexpected result.")
    if not (all(key[:18] == key[20:38] and key[-1] == "1" for key in counts)):
        pytest.fail("Unexpected result.")
    if oq.sample(circuit, 173, seed=17, max_memory_mb=4) != counts:
        pytest.fail("Unexpected result.")
    measured = circuit.measure(51, 8).measure(0, 8).measure(20, 2).measure(51, 7)
    options = dict(shots=1000, seed=5, classical_bits=(7, 2, 3, 8), max_memory_mb=4)
    for backend in ("auto", "numpy", "stabilizer"):
        result = oq.execute(measured, backend=backend, **options)
        if not (result.backend == "stabilizer" and result.probabilities is None):
            pytest.fail("Unexpected result.")
        if not (set(result.counts) == {"1000", "1101"} and sum(result.counts.values()) == 1000):
            pytest.fail("Unexpected result.")
        if oq.execute_batch([measured], backend=backend, **options)[0].counts != result.counts:
            pytest.fail("Unexpected result.")
    if oq.sample(measured, 10, classical_bits=()) != {"": 10}:
        pytest.fail("Unexpected result.")
    if oq.sample(oq.Circuit(1).x(0), 3, max_memory_mb=0.001) != {"1": 3}:
        pytest.fail("Unexpected result.")
    if oq.execute(oq.Circuit(3).h(1), shots=7, backend="numpy").statevector.shape != (8,):
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ResourceError):
        oq.sample(circuit, 4, max_qubits=10)
    with pytest.raises(oq.ValidationError):
        oq.sample(oq.Circuit(1).t(0), backend="stabilizer")


def test_clifford_projected_idle_register_and_pauli_word_inputs():
    width = 10**8
    measured = oq.Circuit(width).x(width - 1).measure(width - 1, width - 2)
    if oq.sample(measured, 8, classical_bits=(0, width - 2), max_memory_mb=0.1) != {"01": 8}:
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ResourceError):
        oq.sample(measured, 8, max_memory_mb=0.1)
    bell = oq.Circuit(2).h(0).cx(0, 1)
    for backend in ("numpy", "auto", "stabilizer"):
        if oq.expectation(bell, "ZZ", backend=backend) != pytest.approx(1):
            pytest.fail("Unexpected result.")
        if not arrays_close(oq.expectations(bell, "YY", backend=backend), [-1]):
            pytest.fail("Numerical results differ.")
        if not arrays_close(oq.expectations_batch(bell, ["ZZ", "YY"], backend=backend), [[1, -1]]):
            pytest.fail("Numerical results differ.")
    plan = oq.plan_execution(bell.with_global_phase(oq.Parameter("a")), "YY", method="stabilizer")
    if not arrays_equal(plan.evaluate({"a": [0.1, 0.2]}, batch_shape=(2, 2)), -np.ones((2, 2, 1))):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.ValidationError):
        oq.expectation(bell, "XYZ")


@pytest.mark.parametrize("arity", [3, 4, 5])
def test_mps_generic_local_gate_reversed_nonadjacent_wires(arity):
    rng = np.random.default_rng(431 + arity)
    dimension = 1 << arity
    matrix, _ = np.linalg.qr(
        rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    )
    wires = (6, 0, 4, 2, 1)[:arity]
    circuit = (
        nonclifford_chain(7, depth=2).unitary(matrix, *wires).ccx(0, 5, 3).cswap(3, 4, 2).ry(0.4, 6)
    )
    observables = tuple(oq.PauliString(word) for word in ("XYZIXYZ", "ZZZZZZZ", "IIIIZII"))
    reference = oq.expectations(circuit, observables, backend="numpy")
    options = oq.ExecutionOptions(max_memory_mb=32)
    for layout in ("source", "auto"):
        report = MPSBackend(layout=layout).readout(circuit, observables, options=options)
        np.testing.assert_allclose(report.values, reference, atol=2e-12)
        assert report.trace_distance_bound == 0
    plan = oq.plan_execution(circuit, observables, method="mps", max_memory_mb=32)
    assert plan.supported
    np.testing.assert_allclose(plan.evaluate(), reference, atol=2e-12)


def test_mps_wide_sparse_cone_and_sampling():
    width = 100_000
    circuit = oq.Circuit(width).x(99999).x(391).ccx(99999, 391, 55)
    observable = oq.SparsePauliString(width, {55: "Z"})
    report = MPSBackend().readout(
        circuit, [observable], options=oq.ExecutionOptions(max_memory_mb=2)
    )
    assert report.simulated_wires == (55, 391, 99999)
    np.testing.assert_allclose(report.values, [-1])
    plan = oq.plan_execution(circuit, [observable], method="mps", max_memory_mb=2)
    np.testing.assert_allclose(plan.evaluate(), [-1])
    small = oq.Circuit(5).x(4).x(1).ccx(4, 1, 0)
    expected = oq.sample(small, shots=12, backend="numpy", seed=12)
    assert oq.sample(small, shots=12, backend="mps", seed=12) == expected


def test_mps_generic_gate_truncation_and_entanglement_report():
    # A custom five-wire unitary maps |0> to a GHZ state without a gate decomposition.
    matrix = np.eye(32, dtype=complex)
    matrix[0, 0] = matrix[31, 0] = matrix[0, 31] = 1 / np.sqrt(2)
    matrix[31, 31] = -1 / np.sqrt(2)
    circuit = oq.Circuit(5).unitary(matrix, 4, 1, 0, 3, 2)
    obs = (oq.PauliString("X" * 5), oq.PauliString("ZIIII"))
    opts = oq.ExecutionOptions(max_memory_mb=4)
    exact = MPSBackend().readout(circuit, obs, options=opts)
    np.testing.assert_allclose(exact.values, [1, 0], atol=1e-12)
    entanglement = oq.mps_entanglement_report(circuit, options=opts)
    np.testing.assert_allclose(
        [cut.von_neumann_entropy for cut in entanglement.cuts], 1, atol=1e-12
    )
    limited = MPSBackend(max_bond_dimension=1, max_discarded_weight=0.1)
    truncated = limited.readout(circuit, obs, options=opts, strict=False, absolute_error=0.1)
    assert truncated.discarded_weight > 0
    assert truncated.max_bond_dimension == 1
    assert np.all(
        np.abs(np.array(exact.values) - truncated.values)
        <= np.array(truncated.absolute_error_bounds) + 1e-12
    )
    with pytest.raises(oq.ResourceError, match="tolerance"):
        limited.readout(circuit, obs, options=opts, absolute_error=0.1)
    with pytest.raises(oq.ResourceError):
        MPSBackend().readout(circuit, obs, options=oq.ExecutionOptions(max_memory_mb=0.005))


def test_adaptive_mps_rank_admission_follows_workspace_not_fixed_default():
    circuit = nonclifford_chain(18, depth=24)
    observable = oq.PauliString("Z" * 18)
    plan = oq.plan_execution(circuit, [observable], method="mps", max_memory_mb=256)
    assert plan.supported and plan.mps_profile["max_bond"] == 512
    constrained = oq.plan_execution(
        circuit, [observable], method="mps", max_memory_mb=256, max_bond_dimension=256
    )
    assert not constrained.supported
    insufficient = oq.plan_execution(circuit, [observable], method="mps", max_memory_mb=16)
    assert not insufficient.supported
