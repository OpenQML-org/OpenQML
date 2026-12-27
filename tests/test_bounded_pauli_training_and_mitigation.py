"""Exercise sparse training and noise paths through their public entry points."""

import math

import numpy as np
import pytest

import openqml as oq


def test_rewound_vjp_matches_dense_with_shared_angles_and_multiple_outputs():
    a, b = oq.Parameter("a"), oq.Parameter("b")
    circuit = (
        oq.Circuit(3)
        .h(1)
        .ry(a, 2)
        .rxx(2 * a - b, 2, 1)
        .iswap(2, 0)
        .u(b, a * a, a + b, 2)
        .cx(0, 2)
        .rz(b, 0)
    )
    obs = (
        oq.PauliString("YIZ"),
        oq.Hamiltonian((oq.PauliString("IXZ", 0.8), oq.PauliString("XYX", -0.3))),
    )
    theta = np.array([[0.42, 0.17], [-0.6, 0.0], [0.0, 0.0]])
    cotangent = np.array([[1.1, 2.2], [-0.5, 1.1], [0.3, -0.4]])
    plan = oq.CrossFrameworkQNode(circuit, obs, backend="pauli_prop", diff_method="pauli_rewind")
    dense = oq.CrossFrameworkQNode(circuit, obs, diff_method="adjoint")
    np.testing.assert_allclose(plan(theta), dense(theta), atol=1e-13)
    np.testing.assert_allclose(plan.vjp(theta, cotangent), dense.vjp(theta, cotangent), atol=1e-13)


def test_rewound_gradient_on_10000_wires_without_saved_observable_maps():
    width = 10_000
    names = tuple(f"p{i}" for i in range(96))
    circuit = oq.Circuit(width)
    for name in names:
        circuit = circuit.ry(oq.Parameter(name), width - 1)
    circuit = circuit.cx(width - 1, 0)
    observable = oq.SparsePauliString(width, ((0, "Z"),))
    bindings = dict.fromkeys(names, 0.0025)
    plan = oq.PauliRewindPlan(circuit, [observable], names, max_terms=2, max_memory_mb=2)
    value, gradient = plan.value_and_vjp(bindings, [1.0])
    angle = len(names) * 0.0025
    np.testing.assert_allclose(value, math.cos(angle), atol=1e-13)
    np.testing.assert_allclose(gradient, -math.sin(angle), atol=1e-13)
    too_small = oq.PauliRewindPlan(circuit, [observable], max_terms=1)
    with pytest.raises(oq.ResourceError, match="support"):
        too_small.vjp(bindings, [1.0])


def test_rust_rewind_matches_python_when_support_spans_multiple_machine_words():
    from openqml.sim._rust import rewind_kernel

    if rewind_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    width = 160
    a = oq.Parameter("a")
    circuit = (
        oq.Circuit(width)
        .cx(129, 0)
        .rxx(a, 129, 0)
        .ry(a * a, 65)
        .h(128)
        .rzz(a, 128, 32)
        .iswap(32, 159)
        .rz(a, 159)
    )
    dense_support = {wire: "Z" for wire in range(width) if wire != 65}
    dense_support[65] = "Y"
    observables = (
        oq.SparsePauliString(width, dense_support),
        oq.SparsePauliString(width, {0: "X", 65: "X", 129: "X"}, -0.7),
    )
    rust = oq.PauliRewindPlan(circuit, observables, backend="rust")
    python = oq.PauliRewindPlan(circuit, observables, backend="python")
    for angle in [0.0, -0.41, 0.79]:
        values = {"a": angle}
        np.testing.assert_allclose(rust.evaluate(values), python.evaluate(values), atol=5e-13)
        rs, rv = rust.value_and_vjp(values, [0.3, -1.2])
        ps, pv = python.value_and_vjp(values, [0.3, -1.2])
        np.testing.assert_allclose([rs], [ps], atol=5e-13)
        np.testing.assert_allclose(rv, pv, atol=5e-13)


def test_batched_native_rewind_follows_qnode_for_nonlinear_shared_angles():
    from openqml.sim._rust import rewind_kernel

    if rewind_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    a, b = oq.Parameter("a"), oq.Parameter("b")
    circuit = oq.Circuit(4).h(0).ry(a * a - b, 3).rzz(a + b, 3, 1).cx(3, 0).rx(b, 1)
    obs = (oq.PauliString("YIIX"), oq.PauliString("IZIZ"), oq.PauliString("IIII", 0.7))
    theta = np.linspace(-1.1, 1.1, 32).reshape(4, 4, 2)
    cot = np.zeros((4, 4, 3))
    cot[::2, :, 0] = 1.0
    cot[:, ::2, 1] = -0.7
    cot[:, :, 2] = 0.4
    rust = oq.CrossFrameworkQNode(circuit, obs, backend="pauli_prop", diff_method="pauli_rewind")
    python = oq.CrossFrameworkQNode(
        circuit,
        obs,
        backend="pauli_prop",
        diff_method="pauli_rewind",
        backend_kwargs={"backend": "python"},
    )
    np.testing.assert_allclose(rust(theta), python(theta), atol=2e-13)
    np.testing.assert_allclose(rust.vjp(theta, cot), python.vjp(theta, cot), atol=2e-13)
    assert rust(theta[:0]).shape == (0, 4, 3)
    assert rust.vjp(theta[:0], cot[:0]).shape == (0, 4, 2)


def test_batched_native_rewind_retries_large_support_in_shared_memory_budget():
    from openqml.sim._rust import rewind_kernel

    if rewind_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    a = oq.Parameter("a")
    n = 7
    circuit = oq.Circuit(n)
    for q in range(n):
        circuit = circuit.ry(a, q)
    plan = oq.PauliRewindPlan(
        circuit, (oq.PauliString("Z" * n),), backend="rust", max_memory_mb=0.09, workers=4
    )
    theta = np.linspace(-1.1, 0.9, 8)
    np.testing.assert_allclose(
        plan.expectations({"a": theta})[:, 0], np.cos(theta) ** n, atol=1e-12
    )
    np.testing.assert_allclose(
        plan.vjp_batch({"a": theta}, np.ones((8, 1)))[:, 0],
        -n * np.cos(theta) ** (n - 1) * np.sin(theta),
        atol=1e-12,
    )


def test_rewind_ffi_owns_contiguous_typed_buffers_and_rejects_wrong_lengths():
    from openqml.sim._rust import rewind_kernel, rewind_sweep

    if rewind_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    a = oq.Parameter("a")
    circuit = oq.Circuit(2).ry(a, 0).cx(0, 1).rx(a, 1)
    plan = oq.PauliRewindPlan(circuit, [oq.PauliString("ZZ")], backend="rust")
    program = plan._rust_program
    gates = len(program.gates)
    angles = np.linspace(-0.7, 0.9, 6 * gates).reshape(6, gates)
    cotangent = np.ones((6, 1))
    storage = np.empty((12, 2 * gates), dtype=">f8")
    strided = storage[::2, ::2]
    strided[:] = angles
    backing = np.empty(cotangent.nbytes + 1, dtype=np.uint8)
    unaligned = np.ndarray(cotangent.shape, dtype=np.float64, buffer=backing, offset=1)
    unaligned[:] = cotangent
    options = dict(capacity=100, slots=100, scratch_slots=3, work=500, workers=1)
    expected = rewind_sweep(program, angles, cotangent, **options)
    actual = rewind_sweep(
        program._replace(words=program.words.astype(">u8")), strided, unaligned, **options
    )
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(oq.ValidationError, match="buffers"):
        rewind_sweep(
            program._replace(coefficients=program.coefficients[:-1]), angles, cotangent, **options
        )
    with pytest.raises(oq.ValidationError, match="cotangents"):
        rewind_sweep(program, angles, cotangent[:-1], **options)


def _zero_angle_layer():
    circuit = oq.Circuit(130).ry(oq.Parameter("a"), 128).cx(128, 0)
    observable = oq.SparsePauliString(130, ((128, "X"), (0, "X")))
    return oq.CrossFrameworkQNode(
        circuit, observable, backend="pauli_prop", diff_method="pauli_rewind"
    )


def test_rewound_gradient_retains_zero_coefficient_paths_in_torch():
    torch = pytest.importorskip("torch")
    node = _zero_angle_layer()
    theta = torch.tensor([[0.0], [0.7]], dtype=torch.float64, requires_grad=True)
    total = node(theta).sum()
    total.backward()
    np.testing.assert_allclose(theta.grad.detach().numpy()[:, 0], [1.0, math.cos(0.7)], atol=1e-14)


def test_rewound_gradient_through_jitted_jax_value_and_grad():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    node = _zero_angle_layer().as_jax_fn()
    value, grad = jax.jit(jax.value_and_grad(lambda a: node(a).sum()))(jnp.array(0.0))
    np.testing.assert_allclose([value, grad], [0.0, 1.0], atol=1e-7)


def test_lindblad_reachable_orbit_can_have_unit_weights_below_global_threshold():
    hamiltonian = oq.Hamiltonian((oq.PauliString("XX", 0.8),))
    model = oq.sim.PauliLindbladPlan(hamiltonian, {(0, "X"): 0.8})
    observable = oq.PauliString("ZI")
    elapsed = 0.5
    with pytest.raises(oq.ResourceError, match="max_weight"):
        model.estimate(observable, elapsed, samples=100, max_weight=1, max_orbit_states=1)
    result = model.estimate(observable, elapsed, samples=16_000, max_weight=1, seed=814)
    expected = math.exp(-1.6 * elapsed) * math.cos(1.6 * elapsed)
    if model.diagonal_dominant or result.weight_bound != 1.0:
        pytest.fail("Only the reachable orbit satisfies the unit-weight criterion.")
    np.testing.assert_allclose(result.value, expected, atol=5 * result.standard_error)


def test_shaded_pec_reduces_overhead_with_calibrated_correlated_channels():
    circuit = oq.Circuit(2).ry(0.4, 0).h(1).cx(0, 1).z(1)
    observable = oq.PauliString("ZI")
    model = oq.SparsePauliLindbladModel(
        operation_rates={
            0: [oq.SparsePauliString(2, {0: "X"}, 0.12)],
            1: [oq.SparsePauliString(2, {1: "Z"}, 0.25)],
            2: [
                oq.SparsePauliString(2, {0: "X", 1: "X"}, 0.19),
                oq.SparsePauliString(2, {0: "Z", 1: "Z"}, 0.20),
            ],
            3: [oq.SparsePauliString(2, {1: "Y"}, 0.3)],
        }
    )

    class Executor:
        def run_expectation(self, circuits, observable, *, shots=None):
            ideal_noisy = math.cos(0.4) * math.exp(-2 * (0.12 + 0.19))
            meas = []
            for circuit in circuits:
                virtual = getattr(circuit, "_pec_virtual_op_indices", ())
                flips = sum(
                    circuit.operations[i].qubits == (0,)
                    and circuit.operations[i].name in {"x", "y"}
                    for i in virtual
                )
                meas.append(ideal_noisy * (-1) ** flips)
            return np.asarray(meas), np.zeros(len(circuits))

    with pytest.raises(oq.ResourceError, match="overhead"):
        oq.mitigate_pec(circuit, observable, Executor(), model, max_overhead=4)
    result = oq.mitigate_pec(
        circuit,
        observable,
        Executor(),
        model,
        bias_tolerance=0.03,
        max_overhead=4,
        num_samples=12_000,
        seed=82,
    )
    if result.diagnostics["omitted_channels"] != 3 or result.diagnostics["partial_channels"] != 1:
        pytest.fail("Expected three insensitive generators and one partially canceled generator.")
    if result.diagnostics["bias_bound"] > 0.03 + 1e-14:
        pytest.fail("The reported residual bias must fit the requested budget.")
    target = math.cos(0.4)
    np.testing.assert_allclose(
        result.value, target, atol=result.diagnostics["bias_bound"] + 5 * result.std_error
    )


def test_shaded_lightcone_includes_nonclifford_suffix_and_truncation_error():
    from openqml.sim._shaded_lightcone import correction_rates

    angle = 0.23
    circuit = oq.Circuit(1).x(0).ry(angle, 0)
    op_channels = [(0, ((0, "Z"),), 0.07)]
    bounds = []
    for max_terms, max_work in ((4, 20), (1, 20), (1, 0)):
        rates, bias_bound = correction_rates(
            circuit, oq.PauliString("Z"), op_channels, 1.0, max_terms, max_work
        )
        np.testing.assert_allclose(rates, [0.0])
        bounds.append(bias_bound)
    exact = -math.expm1(-0.14) * math.sin(angle)
    np.testing.assert_allclose(bounds[:2], [exact, exact], atol=1e-15)
    if bounds[-1] < exact:
        pytest.fail("Exhausting the arithmetic budget must use a conservative bound.")


@pytest.mark.parametrize("max_work", [0, 64, 20_000])
def test_rust_shaded_lightcone_matches_python_when_work_is_bounded(max_work):
    from openqml.sim import _rust
    from openqml.sim._shaded_lightcone import _bounds

    if _rust.shaded_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    circuit = oq.Circuit(130)
    channels = []
    for _ in range(8):
        channels.extend(
            (
                (len(circuit.operations), ((0, "Z"),), 0.04),
                (len(circuit.operations) + 1, ((129, "X"),), 0.1),
                (len(circuit.operations) + 2, ((64, "Z"),), 0.08),
            )
        )
        circuit = circuit.u(0.37, -0.03, 0.19, 0).rxx(0.51, 0, 129).h(64)
    observable = oq.SparsePauliString(130, {0: "Y", 129: "Z"})
    native = _bounds(circuit, observable, channels, 10, max_work)
    reference = _bounds(circuit, observable, channels, 10, max_work, native=False)
    np.testing.assert_allclose(native, reference, atol=1e-12)
    np.testing.assert_array_equal(native[2::3], np.zeros(8))


def test_grouped_sampling_measures_only_support_after_existing_classical_bits(monkeypatch):
    from openqml.sim import batch

    execute_batch = batch.execute_batch
    measured = []

    def capture(circuits, **kwargs):
        measured.append((circuits[0].num_clbits, kwargs["classical_bits"]))
        return execute_batch(circuits, **kwargs)

    monkeypatch.setattr(batch, "execute_batch", capture)
    circuit = oq.Circuit(96, num_clbits=1).x(95).measure(95, 0)
    obs = oq.SparsePauliString(96, {95: "Z", 2: "Z"})
    result = oq.estimate(circuit, obs, shots=24, backend="stabilizer", seed=73)
    np.testing.assert_allclose(result.values, [[-1.0]])
    if measured != [(3, (1, 2))]:
        pytest.fail(f"Expected two final readout bits, got {measured!r}.")


def test_readout_correction_uses_calibration_order_for_compact_counts():
    width = 130
    assignment = np.repeat(np.eye(2)[None], width, axis=0)
    assignment[129] = [[0.90, 0.05], [0.10, 0.95]]
    assignment[3] = [[0.96, 0.12], [0.04, 0.88]]
    counts = {"01": 420, "10": 370, "11": 210}
    obs = oq.SparsePauliString(width, {3: "Z", 129: "Z"})
    actual = oq.ReadoutMitigation(assignment).estimate(counts, obs, measured_qubits=[129, 3])
    expected = oq.ReadoutMitigation(assignment[[129, 3]]).estimate(counts, oq.PauliString("ZZ"))
    np.testing.assert_allclose(actual.values, expected.values, atol=1e-15)
    np.testing.assert_allclose(actual.standard_errors, expected.standard_errors, atol=1e-15)
    with pytest.raises(oq.ValidationError, match="unmeasured"):
        oq.ReadoutMitigation(assignment).estimate(counts, obs, measured_qubits=[129, 4])


def test_m3_uses_matrix_free_tiles_when_dense_correction_exceeds_budget():
    from openqml.sim.error_mitigation import M3ReadoutMitigator

    counts = {format(i, "04b"): i + 1 for i in range(16)}
    mitigator = M3ReadoutMitigator(np.repeat(np.eye(2)[None], 4, axis=0))
    with pytest.raises(oq.ResourceError, match="assignment matrix"):
        mitigator.apply(counts, method="direct", max_memory_mb=0.008)
    probabilities = mitigator.apply(counts, max_memory_mb=0.008)
    np.testing.assert_allclose(
        [probabilities[key] for key in counts], np.arange(1, 17) / sum(counts.values())
    )


def test_grouped_zne_reports_biases_that_cancel_in_an_aggregate():
    circuit = oq.Circuit(2).h(0).cx(0, 1).ry(0.3, 1)
    components = {
        "diagonal": oq.PauliString("ZZ"),
        "transverse": oq.PauliString("XX"),
        "magnetization": oq.PauliString("IZ"),
    }
    biases = {"ZZ": 0.08, "XX": -0.08, "IZ": 0.21}
    strategies = {"diagonal": "global", "transverse": "local_left", "magnetization": "local_left"}
    expected = {
        ob.paulis: oq.fold_circuit_unitary(circuit, 3, strategy=strategies[name])[0]
        for name, ob in components.items()
    }

    class Executor:
        def run_expectation(self, circuits, observable, *, shots=None):
            if circuits[1] != expected[observable.paulis]:
                pytest.fail("The selected folding strategy did not reach the executor.")
            return np.array(
                [biases[observable.paulis] + 0.01 * len(c.operations) for c in circuits]
            ), np.zeros(len(circuits))

    result = oq.mitigate_zne_grouped(
        circuit,
        components,
        Executor(),
        folding=strategies,
        scale_factors=(1, 3),
        reference_values=dict.fromkeys(components, 0.0),
        aggregate_weights={"diagonal": 1, "transverse": 1},
    )
    np.testing.assert_allclose(
        [
            result.value,
            result.diagnostics["aggregate_signed_bias"],
            result.diagnostics["sum_abs_weighted_component_bias"],
        ],
        [0, 0, 0.16],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        result.diagnostics["components"]["magnetization"]["signed_bias"], 0.21, atol=1e-14
    )


def test_measurement_normalization_respects_batch_and_noise_floor():
    data = np.array([[3.0, 4.0], [0.01, -0.02], [0.0, 0.0]])
    np.testing.assert_allclose(
        oq.normalize_measurements(data, min_norm=0.1), [[0.6, 0.8], [0.1, -0.2], [0, 0]]
    )
    np.testing.assert_allclose(
        oq.normalize_measurements(data, norm="linf", min_norm=0.1),
        [[0.75, 1.0], [0.1, -0.2], [0, 0]],
    )


def test_measurement_normalization_torch_has_finite_zero_input_gradient():
    torch = pytest.importorskip("torch")
    x = torch.zeros(3, dtype=torch.float16, requires_grad=True)
    oq.normalize_measurements(x, min_norm=0.01).sum().backward()
    np.testing.assert_allclose(x.grad.detach().numpy(), [100.0] * 3)


def test_measurement_normalization_jax_supports_jitted_differentiation():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    fn = jax.jit(jax.value_and_grad(lambda x: oq.normalize_measurements(x).sum()))
    value, grad = fn(jnp.array([3.0, 4.0]))
    np.testing.assert_allclose(value, 1.4, atol=1e-6)
    np.testing.assert_allclose(grad, [0.032, -0.024], atol=1e-6)
