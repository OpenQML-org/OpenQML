"""Observable bounds must enclose independent dense results and fail closed on ties."""

import math

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close


def _pair(weight):
    return oq.Circuit(2).ry(2 * math.asin(math.sqrt(weight)), 0).cx(0, 1)


def test_one_sided_schmidt_weight_and_cross_cut_coherence():
    weight = 0.01
    c = _pair(weight)
    words = tuple(oq.PauliString(s) for s in ("ZI", "XX", "II"))
    engine = oq.sim.MPSBackend(max_bond_dimension=1)
    r = engine.readout(c, words, absolute_error=(0.021, 0.201, 0))
    if not arrays_close(r.absolute_error_bounds, [2 * weight, 2 * math.sqrt(weight), 0]):
        pytest.fail("Numerical results differ.")
    if r.max_bond_dimension != 1:
        pytest.fail("Unexpected result.")
    # A two-sided observable can sense coherence to first order in sqrt(weight).
    if not arrays_close(
        oq.expectations(c, words, backend="numpy"), [0.98, 2 * math.sqrt(0.0099), 1]
    ):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.ResourceError, match="tolerance"):
        engine.readout(c, words, absolute_error=0.021)
    # The tolerance itself selects different ranks under one physical cap.
    if not (
        oq.sim.MPSBackend(max_bond_dimension=2)
        .readout(c, words[:1], absolute_error=0.021)
        .max_bond_dimension
        == 1
    ):
        pytest.fail("Unexpected result.")
    if not (
        oq.sim.MPSBackend(max_bond_dimension=2)
        .readout(c, words[1:2], absolute_error=0.021)
        .max_bond_dimension
        == 2
    ):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("seed", range(7))
def test_routed_split_bounds_cover_distinct_observables_after_later_entanglers(seed):
    rng = np.random.default_rng(seed)
    c = oq.Circuit(6)
    for i in range(12):
        a, b = rng.choice(6, 2, replace=False).tolist()
        c = c.ry(rng.uniform(-0.6, 0.6), a).rx(rng.uniform(-0.6, 0.6), b).cx(a, b)
        if i % 3 == 0:
            c = c.swap(b, (b + 1) % 6)
    words = ("ZIIZII", "XXIIYZ", "IIIIIZ")
    obs = [oq.PauliString(w) for w in words]
    obs += [
        oq.Hamiltonian(
            tuple(oq.PauliString(s, k) for s, k in zip(words, (-1.1, 0.5, -0.1), strict=True))
        )
    ]
    r = oq.sim.certified_readout(
        c,
        obs,
        backend=oq.sim.MPSBackend(max_bond_dimension=2),
        absolute_error=(0.1, 0.2, 0.05, 0.2),
        strict=False,
    )
    expected = oq.expectations(c, obs, backend="numpy", fusion=False)
    if not (np.all(abs(expected - r.values) <= np.asarray(r.absolute_error_bounds) + 3e-13)):
        pytest.fail("Unexpected result.")


def test_clifford_and_commuting_suffix_keep_control_z_on_one_side():
    c = _pair(0.01).cx(0, 1).rzz(0.81, 0, 1).h(0)
    word = oq.PauliString("XI")
    r = oq.sim.certified_readout(
        c, [word], backend=oq.sim.MPSBackend(max_bond_dimension=1), absolute_error=0.021
    )
    if r.absolute_error_bounds != pytest.approx((0.02,)):
        pytest.fail("Unexpected result.")
    if abs(r.values[0] - oq.expectations(c, [word], backend="numpy")[0]) != pytest.approx(0.02):
        pytest.fail("Unexpected result.")


def test_affine_classification_cancels_shared_observables_and_abstains_on_overlap():
    c = _pair(0.01)
    spec = oq.LayerSpec(c, (), (), (oq.PauliString("XX"), oq.PauliString("ZI")))
    engine = oq.sim.MPSBackend(max_bond_dimension=1)
    # Both logits contain the same large uncertain XX signal.
    r = spec.certify_class(
        {}, head=[[100, 0], [100, 1]], bias=[0, -0.95], backend=engine, absolute_error=0.03
    )
    if not (r.label == r.candidate == 1):
        pytest.fail("Unexpected result.")
    if r.margin_intervals[0][0] != pytest.approx(0.03):
        pytest.fail("Unexpected result.")
    r = spec.certify_class(
        {}, head=[[0, 0], [1, 0]], bias=[0, -0.1], backend=engine, absolute_error=0.01
    )
    if not (r.label is None and r.margin_intervals[1][0] < 0 < r.margin_intervals[1][1]):
        pytest.fail("Unexpected result.")
    if spec.certify_class({}, head=[[1, 1], [1, 1]], backend=engine).label is not None:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("interface", ["torch", "jax"])
def test_trained_layer_certificate_uses_framework_weights(interface):
    xp = pytest.importorskip(interface)
    x, y = oq.Parameter("x"), oq.Parameter("y")
    spec = oq.LayerSpec(
        oq.Circuit(2).ry(x + y, 0).cx(0, 1),
        ("x",),
        ("y",),
        (oq.PauliString("ZI"), oq.PauliString("XX")),
    )
    if interface == "torch":
        layer = oq.torch.QuantumLayer.from_spec(spec, device="cpu", dtype=xp.float64)
        with xp.no_grad():
            layer.weights.fill_(0.04)
        inputs, kwargs = xp.tensor([0.1], dtype=xp.float64), {}
    else:
        layer = oq.jax.QuantumLayer.from_spec(spec)
        inputs, kwargs = xp.numpy.array([0.1]), {"weights": xp.numpy.array([0.04])}
    r = layer.certify_class(inputs, **kwargs)
    if r.label != 0:
        pytest.fail("Unexpected result.")
    g = layer.certified_vjp(inputs, [1, 0], absolute_error=1e-12, **kwargs)
    if not (g.parameters == ("y",) and g.values[0] == pytest.approx(-math.sin(0.14))):
        pytest.fail("Unexpected result.")


def test_terminal_bits_and_postmeasurement_observables_across_writes():
    c = oq.Circuit(3, num_clbits=4).h(0).x(1).measure(0, 3).measure(1, 1).measure(2, 3)
    p = oq.QuantumProgram.capture(c)
    if not arrays_close(
        p.certified_readout(classical_bits=[3, 1, 0, 1], absolute_error=0).values, [0, 1, 0, 1]
    ):
        pytest.fail("Numerical results differ.")
    words = (oq.PauliString("XII"), oq.PauliString("IZI"))
    if not arrays_close(p.certified_readout(words, absolute_error=0).values, [0, -1], atol=1e-14):
        pytest.fail("Numerical results differ.")
    with pytest.raises(oq.ValidationError):
        oq.sim.certified_readout(c.x(1), words, absolute_error=0)
    stored = c.classical_set(1, 0).classical_set(3, 1)
    report = oq.sim.certified_readout(stored, absolute_error=0)
    if not arrays_close(report.values, [0, 0, 0, 1]):
        pytest.fail("Numerical results differ.")
    if any(report.absolute_error_bounds):
        pytest.fail("Unexpected result.")
    if oq.sim.certified_readout(stored, words[:1], absolute_error=0).values != (0,):
        pytest.fail("Unexpected result.")


def test_qiskit_and_qasm_classical_outputs_share_ir_semantics():
    sdk = pytest.importorskip("qiskit")
    c = sdk.QuantumCircuit(3, 4)
    c.x(0)
    c.h(2)
    c.measure(2, 3)
    c.measure(0, 1)
    c.measure(1, 3)
    program = oq.QuantumProgram.capture(c)
    if not arrays_close(program.certified_readout(absolute_error=0).values, [0, 1, 0, 0]):
        pytest.fail("Numerical results differ.")
    from qiskit import qasm2

    p = oq.QuantumProgram.from_qasm(qasm2.dumps(c), version=2)
    if not (
        p.certified_readout(absolute_error=0).values
        == program.certified_readout(absolute_error=0).values
    ):
        pytest.fail("Unexpected result.")


def test_cirq_named_multiwire_key_respects_explicit_qubit_and_bit_order():
    cirq = pytest.importorskip("cirq")
    a, b = cirq.NamedQubit("a"), cirq.NamedQubit("b")
    circuit = cirq.Circuit(cirq.X(b), cirq.measure(b, a, key="pair"))
    result = oq.sim.certified_readout(
        circuit,
        source_options={"qubit_order": [b, a], "measurement_map": {"pair": (3, 1)}},
        absolute_error=0,
    )
    sampled = cirq.Simulator().run(circuit, repetitions=1).measurements["pair"][0]
    if not arrays_close(result.values, [0, sampled[1], 0, sampled[0]]):
        pytest.fail("Numerical results differ.")


def test_pennylane_analytic_pauli_returns_include_measurement_only_named_wires():
    qml = pytest.importorskip("pennylane")
    tape = qml.tape.QuantumScript(
        [qml.RY(0.23, "signal")],
        [
            qml.expval(qml.Z("idle") @ qml.X("signal")),
            qml.expval(0.3 * qml.Z("signal") - 0.7 * qml.Identity("idle")),
        ],
    )
    got = oq.QuantumProgram.capture(tape).certified_readout(
        source_options={"wire_order": ["idle", "signal"]}, absolute_error=0
    )
    expected = qml.execute((tape,), qml.device("default.qubit", wires=["idle", "signal"]))[0]
    if not arrays_close(got.values, expected, atol=1e-13):
        pytest.fail("Numerical results differ.")
    if got.simulated_wires != (0, 1):
        pytest.fail("Unexpected result.")
    for unsupported in (
        qml.tape.QuantumScript(tape.operations, [qml.probs(wires="signal")]),
        qml.tape.QuantumScript(tape.operations, tape.measurements, shots=10),
    ):
        with pytest.raises(oq.ConversionError):
            oq.sim.certified_readout(unsupported, absolute_error=0)


def test_plan_admission_precedes_tensor_allocation_and_unbounded_bit_iterators(monkeypatch):
    from openqml.sim import _mps

    monkeypatch.setattr(_mps, "_two_site", lambda *args: pytest.fail("admission must precede SVD"))
    c = _pair(0.04)
    with pytest.raises(oq.ResourceError):
        oq.sim.certified_readout(
            c, [oq.PauliString("ZZ")], backend=oq.sim.MPSBackend(max_work=2), absolute_error=0.1
        )

    def infinite():
        while True:
            yield 0

    with pytest.raises(oq.ResourceError):
        oq.sim.certified_readout(
            oq.Circuit(1, num_clbits=1).measure(0, 0),
            classical_bits=infinite(),
            backend=oq.sim.MPSBackend(max_work=32),
            absolute_error=0.01,
        )


def test_certified_shift_vjp_covers_nonlinear_reuse_and_controlled_four_point_shifts():
    x, y, phase = oq.Parameter("x"), oq.Parameter("y"), oq.Parameter("phase")
    c = (
        oq.Circuit(5)
        .h(1)
        .ry(x * y, 0)
        .cx(0, 3)
        .crx(x.sin(), 1, 4)
        .ry(y + x, 4)
        .crz(y * y, 3, 1)
        .with_global_phase(phase)
    )
    obs = (oq.PauliString("ZIIII"), oq.PauliString("IIIIZ"))
    b = {"x": 0.25, "y": -0.41, "phase": 0.3}
    names = ("y", "phase", "x")
    plan = oq.plan_readout(c, obs)
    for cap in (1, 8):
        engine = oq.sim.MPSBackend(max_bond_dimension=cap)
        r = plan.certified_vjp(
            b, [0.9, -0.35], parameters=names, absolute_error=0.04, backend=engine, strict=False
        )

        def cost(row):
            return np.dot(oq.expectations(c, obs, row, backend="numpy", fusion=False), [0.9, -0.35])

        eps = 1e-5
        exact = np.array(
            [(cost(b | {n: b[n] + eps}) - cost(b | {n: b[n] - eps})) / (2 * eps) for n in names]
        )
        if not (
            np.all(
                np.abs(np.asarray(r.values) - exact) <= np.asarray(r.absolute_error_bounds) + 2e-9
            )
        ):
            pytest.fail("Unexpected result.")
        if not (
            r.parameters == names
            and r.values[1] == r.absolute_error_bounds[1] == 0
            and r.evaluations > 4
        ):
            pytest.fail("Unexpected result.")
        if cap == 8:
            if not (max(r.absolute_error_bounds) <= 0.04):
                pytest.fail("Unexpected result.")


def test_cancelling_loss_needs_no_shift_calls_or_shared_quantum_state(monkeypatch):
    x = oq.Parameter("x")
    c = oq.Circuit(4).ry(x, 0).cx(0, 3)
    word = oq.PauliString("ZIII")
    spec = oq.LayerSpec(c, (), ("x",), (word, word))
    monkeypatch.setattr(
        oq.sim.MPSBackend, "readout", lambda *a, **k: pytest.fail("zero gradient submitted")
    )
    result = spec.certified_vjp({"x": 0.23}, [1, -1], absolute_error=0)
    if not (result.evaluations == 0 and result.intervals == ((0.0, 0.0),)):
        pytest.fail("Unexpected result.")


def test_prepared_plan_rebinds_values_and_rejects_invalid_eliminated_parameter():
    x, y = oq.Parameter("x"), oq.Parameter("y")
    c = oq.Circuit(4).ry(x, 0).rx(y, 3)
    plan = oq.plan_readout(c, [oq.PauliString("ZIII")])
    for theta in (0.2, 0.6):
        if not (
            plan.evaluate({"x": theta, "y": 0.8}, absolute_error=0).values[0]
            == pytest.approx(np.cos(theta))
        ):
            pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError):
        plan.evaluate({"x": 0.3, "y": float("nan")}, absolute_error=0.1)


def test_sparse_checkpoint_keeps_source_wires_and_gradient_order():
    n = 10**30 + 7
    q = n - 1
    c = oq.Circuit(n).ry(oq.Parameter("x"), q).cx(q, 17).rz(oq.Parameter("w"), 101)
    s = oq.SparsePauliString
    obs = (
        oq.SparseHamiltonian((s(n, {17: "Z"}), s(n, {}, 0.25), s(n, {200: "Y"}, 0))),
        s(n, {q: "X", 17: "X"}),
    )
    spec = oq.LayerSpec(c, (), ("w", "x"), obs)
    saved = oq.LayerCheckpoint(spec, (0.22, 0.34))
    payload = saved.to_json()
    if oq.LayerCheckpoint.from_json(payload, max_register_bits=n) != saved:
        pytest.fail("Checkpoint changed sparse sites or parameter order.")
    with pytest.raises(oq.ValidationError, match="max_register_bits"):
        oq.LayerCheckpoint.from_json(payload, max_register_bits=n - 1)
    plan = oq.plan_readout(c, obs)
    result = plan.evaluate(saved.bindings, absolute_error=1e-12)
    if (
        plan.qubits != (17, q)
        or result.simulated_wires != (17, q)
        or plan.removed_parameters != ("w",)
    ):
        pytest.fail("Sparse readout lost source wire or parameter provenance.")
    if not arrays_close(result.values, (math.cos(0.34) + 0.25, math.sin(0.34)), atol=1e-12):
        pytest.fail("Incorrect sparse expectations.")
    if saved.certify_class([], absolute_error=1e-12).label != 0:
        pytest.fail("Incorrect certified class.")
    grad = saved.certified_vjp([], [2, 3], absolute_error=1e-12)
    if not arrays_close(grad.values, (0, 3 * math.cos(0.34) - 2 * math.sin(0.34)), atol=1e-12):
        pytest.fail("Incorrect sparse gradient.")
    with pytest.raises(oq.ResourceError, match="max_qubits"):
        plan.evaluate(
            saved.bindings, absolute_error=1e-12, options=oq.ExecutionOptions(max_qubits=2)
        )


def test_sparse_terminal_readout_dephases_and_bounds_classical_output():
    n = 10**30
    q = n - 1
    c = oq.Circuit(n).h(q).cx(q, 3).measure(q, q)
    obs = [oq.SparsePauliString(n, {q: axis, 3: axis}) for axis in "XZ"]
    r = oq.sim.certified_readout(c, obs, absolute_error=1e-12)
    if not arrays_close(r.values, (0.0, 1.0), atol=1e-12):
        pytest.fail("Terminal measurements must dephase X and preserve Z.")
    r = oq.sim.certified_readout(c, classical_bits=[q, 0, q], absolute_error=1e-12)
    if not arrays_close(r.values, (0.5, 0.0, 0.5), atol=1e-12):
        pytest.fail("Classical bit order or initial state changed.")
    for bits in (None, range(n)):
        with pytest.raises(oq.ResourceError):
            oq.sim.certified_readout(c, classical_bits=bits, absolute_error=1e-12)
    with pytest.raises(oq.ResourceError, match="SparsePauliString"):
        oq.LayerSpec(oq.Circuit(n), (), ())


def test_many_sparse_error_bounds_fit_without_a_split_by_output_table():
    n = 10**24
    wires = [n - 1 - 7 * i for i in range(128)]
    circuit = oq.Circuit(n).ry(0.57, wires[0])
    for a, b in zip(wires[:-1], wires[1:], strict=True):
        circuit = circuit.cx(a, b)
    obs = tuple(oq.SparsePauliString(n, {q: "Z"}) for q in wires)
    options = oq.ExecutionOptions(max_memory_mb=1)
    engine = oq.sim.MPSBackend(max_bond_dimension=2, max_work=4096)
    r = engine.readout(circuit, obs, absolute_error=1e-12, options=options)
    np.testing.assert_allclose(r.values, math.cos(0.57), atol=1e-12, rtol=0)
    if max(r.absolute_error_bounds) > 1e-12 or r.readout_transfers != 3 * len(wires) - 2:
        pytest.fail("Expected a single sweep with certified local expectations.")
    limited = oq.sim.MPSBackend(max_bond_dimension=1, max_work=4096)
    with pytest.raises(oq.ResourceError, match="tolerance"):
        limited.readout(circuit, obs, absolute_error=1e-12, options=options)
    r = limited.readout(circuit, obs, absolute_error=0, strict=False, options=options)
    if np.any(
        np.abs(np.asarray(r.values) - math.cos(0.57)) > np.asarray(r.absolute_error_bounds) + 1e-12
    ):
        pytest.fail("State-distance bounds must cover truncation on every output.")


@pytest.mark.parametrize("max_work", [64, 128])
def test_nonzero_schmidt_tail_cannot_pass_zero_tolerance_after_squaring(max_work):
    c = oq.Circuit(2).ry(2e-200, 0).cx(0, 1)
    words = [oq.SparsePauliString(2, {0: "X", 1: "X"}, 1e200)] * 16
    engine = oq.sim.MPSBackend(max_bond_dimension=2, max_work=max_work)
    exact = engine.readout(c, words, absolute_error=0)
    np.testing.assert_allclose(exact.values, 2.0, atol=1e-14, rtol=0)
    limited = oq.sim.MPSBackend(max_bond_dimension=1, max_work=max_work, max_discarded_weight=0)
    with pytest.raises(oq.ResourceError, match="tolerance"):
        limited.readout(c, words, absolute_error=0)
    with pytest.raises(oq.ResourceError, match="max_discarded_weight"):
        oq.expectations(c, words, backend=limited)
    result = limited.readout(c, words, absolute_error=0, strict=False)
    assert result.discarded_weight > 0
    assert np.all(np.abs(np.asarray(result.values) - 2) <= result.absolute_error_bounds)


def test_qb_svd_counts_both_unresolved_and_truncated_small_singular_values():
    from openqml.sim._mps import _hmt_qb_svd

    block = np.diag([1.0] + [1e-10] * 47)
    result = _hmt_qb_svd(block, max_bond=1, tolerance=0)
    assert result is not None
    assert result[3] == pytest.approx(47e-20, rel=1e-12, abs=0)
