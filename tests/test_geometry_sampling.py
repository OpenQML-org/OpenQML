"""Geometry and adaptive shot-allocation numerical contracts."""

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close, arrays_equal


def finite_metric(circuit, bindings, names):
    state = oq.statevector(circuit.bind(bindings))
    derivatives = []
    for name in names:
        plus, minus = dict(bindings), dict(bindings)
        plus[name] += 1e-6
        minus[name] -= 1e-6
        derivatives.append(
            (oq.statevector(circuit.bind(plus)) - oq.statevector(circuit.bind(minus))) / 2e-6
        )
    jacobian = np.asarray(derivatives).T
    projected = jacobian - state[:, None] * (state.conj() @ jacobian)[None, :]
    return np.real(jacobian.conj().T @ projected)


@pytest.mark.parametrize("global_phase", [False, True])
def test_metric_products_match_independent_finite_state_derivatives(global_phase):
    x, y, z = (oq.Parameter(n) for n in ("x", "y", "z"))
    circuit = oq.Circuit(2).ry(x.sin() + y * x, 0).cx(0, 1).u(z, x / 2, y, 1).crx(x * z, 1, 0)
    if global_phase:
        circuit = circuit.with_global_phase(7 * x + y.sin())
    names, bindings = ("z", "x", "y"), {"x": 0.21, "y": -0.33, "z": 0.47}
    plan = oq.quantum_metric(circuit, parameters=names)
    expected = finite_metric(circuit, bindings, names)
    if not arrays_close(plan.matrix(bindings), expected, atol=1e-9):
        pytest.fail("Numerical results differ.")
    if not arrays_close(
        plan.matvec(bindings, [0.3, -0.4, 0.9]), expected @ [0.3, -0.4, 0.9], atol=1e-9
    ):
        pytest.fail("Numerical results differ.")
    if not (np.linalg.eigvalsh(plan.matrix(bindings)).min() > -1e-12):
        pytest.fail("Unexpected result.")


def test_damped_matrix_free_solve_matches_explicit_linear_system(monkeypatch):
    x, y = oq.Parameter("x"), oq.Parameter("y")
    circuit = oq.Circuit(1).ry(x, 0).rz(y, 0)
    plan = oq.quantum_metric(circuit)
    bindings, gradient = {"x": 0.7, "y": 0.3}, np.array([0.2, -0.4])
    expected = np.linalg.solve(plan.matrix(bindings) + 0.03 * np.eye(2), gradient)
    monkeypatch.setattr(
        oq.QuantumMetricPlan, "matrix", lambda *a, **k: pytest.fail("Dense metric constructed")
    )
    result = plan.natural_gradient(bindings, gradient, damping=0.03)
    if not (result.converged and result.residual_norm < 1e-10):
        pytest.fail("Unexpected result.")
    if not arrays_close(result.direction, expected, atol=1e-10):
        pytest.fail("Numerical results differ.")


def test_metric_gauge_null_directions_and_layer_weight_ownership():
    x, y, phase = oq.Parameter("x"), oq.Parameter("y"), oq.Parameter("phase")
    circuit = oq.Circuit(1).ry(x, 0).rz(y, 0).with_global_phase(phase)
    plan = oq.quantum_metric(circuit)
    bindings = {"x": 0.0, "y": 0.2, "phase": 0.8}
    metric = plan.matrix(bindings)
    phase_index = plan.parameters.index("phase")
    if not (np.max(np.abs(metric[phase_index])) < 1e-15):
        pytest.fail("Unexpected result.")
    spec = oq.LayerSpec(circuit, ("x",), ("y", "phase"))
    if spec.metric_plan().parameters != ("y", "phase"):
        pytest.fail("Unexpected result.")
    if oq.quantum_metric(oq.Circuit(1)).matrix({}).shape != (0, 0):
        pytest.fail("Unexpected result.")


def test_metric_invalid_domains_and_resource_limits():
    x = oq.Parameter("x")
    with pytest.raises(oq.ValidationError):
        oq.quantum_metric("not a circuit")
    with pytest.raises(oq.ValidationError):
        oq.quantum_metric(oq.Circuit(1).reset(0))
    with pytest.raises(oq.ResourceError):
        dense = oq.CircuitBuilder(30).ry(x, 0)
        for q in range(29):
            dense.cx(q, q + 1)
        oq.quantum_metric(dense.build(), max_memory_mb=1)
    plan = oq.quantum_metric(oq.Circuit(1).ry(x, 0))
    with pytest.raises(oq.ValidationError):
        plan.matvec({"x": [0.1, 0.2]}, [1.0])
    with pytest.raises(oq.ValidationError):
        plan.natural_gradient({"x": 0.1}, [1], damping=0)
    with pytest.raises(oq.ValidationError):
        plan.matvec({"x": 0.1}, [1, 2])


def test_adaptive_shot_budget_seed_consistency_and_variance_allocation():
    observables = [oq.PauliString("Z"), oq.PauliString("X")]
    a = oq.estimate_adaptive([oq.Circuit(1)], observables, shots=2000, pilot_shots=32, seed=17)
    b = oq.estimate_adaptive([oq.Circuit(1)], observables, shots=2000, pilot_shots=32, seed=17)
    if a.shots_per_circuit != 2000:
        pytest.fail("Unexpected result.")
    if not arrays_equal(a.values, b.values):
        pytest.fail("Numerical results differ.")
    if a.production.shots_per_group != b.production.shots_per_group:
        pytest.fail("Unexpected result.")
    groups = {
        g.basis: n
        for g, n in zip(a.production.plan.groups, a.production.shots_per_group, strict=True)
    }
    if not (groups["X"] > 5 * groups["Z"]):
        pytest.fail("Unexpected result.")
    if not (a.values[0, 0] == 1 and abs(a.values[0, 1]) < 5 * a.standard_errors[0, 1]):
        pytest.fail("Unexpected result.")
    if a.execution_count != 4:
        pytest.fail("Unexpected result.")


def test_adaptive_production_does_not_reuse_pilot_samples(monkeypatch):
    import openqml.measurement as measurement

    original, called = measurement._estimate_plan, []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        called.append((kwargs, result))
        return result

    monkeypatch.setattr(measurement, "_estimate_plan", capture)
    result = oq.estimate_adaptive(
        [oq.Circuit(1).h(0)], [oq.PauliString("Z")], shots=100, pilot_shots=10, seed=2
    )
    if not (len(called) == 2 and called[0][0]["seed"] != called[1][0]["seed"]):
        pytest.fail("Unexpected result.")
    if called[0][1].shots_per_circuit != 10:
        pytest.fail("Unexpected result.")
    if not (result.production is called[1][1] and result.production.shots_per_circuit == 90):
        pytest.fail("Unexpected result.")


def test_adaptive_identity_and_budget_validation():
    result = oq.estimate_adaptive([oq.Circuit(1)], [oq.PauliString("I", 2)], shots=100)
    if not (result.shots_per_circuit == 0 and result.values[0, 0] == 2):
        pytest.fail("Unexpected result.")
    for kwargs in ({"shots": 10, "pilot_shots": 10}, {"variance_floor": 0}, {"shots": 2**65}):
        with pytest.raises(oq.ValidationError):
            oq.estimate_adaptive([oq.Circuit(1)], [oq.PauliString("Z")], **kwargs)


def random_local(seed, width=5):
    rng = np.random.default_rng(seed)
    builder = oq.CircuitBuilder(width)
    for _ in range(3):
        for q in range(width):
            builder.ry(float(rng.normal()), q).rz(float(rng.normal()), q)
        for q in rng.permutation(width - 1):
            builder.cx(int(q), int(q) + 1)
    return builder.build()


def test_optimal_two_site_shadow_duals_are_unbiased_for_every_pauli_operator():
    from openqml.shadows import _dual, _frame, _pauli_basis

    reference = np.diag([0.7, 0.1, 0.1, 0.1]).astype(complex)
    dual, residual = _dual(reference)
    frame = _frame(2)
    if not arrays_close(frame.T @ dual, np.eye(16), atol=1e-14):
        pytest.fail("Numerical results differ.")
    if not (residual < 1e-12):
        pytest.fail("Unexpected result.")
    # The reference is deliberately different from the measured entangled state.
    state = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
    rho = np.outer(state, state.conj())
    expected = np.einsum("pij,ji->p", _pauli_basis(2), rho).real
    probabilities = frame @ expected
    if not arrays_close(probabilities @ dual, expected, atol=1e-14):
        pytest.fail("Numerical results differ.")


def test_correlated_shadow_dual_reduces_exact_single_shot_variance_for_bell_case():
    from openqml.shadows import _dual, _frame, _pauli_basis

    state = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
    rho = np.outer(state, state.conj())
    frame = _frame(2)
    probabilities = frame @ np.einsum("pij,ji->p", _pauli_basis(2), rho).real
    canonical, _ = _dual(np.eye(4) / 4)
    optimized, _ = _dual(0.95 * rho + 0.05 * np.eye(4) / 4)
    index = 5  # XX in the I/X/Y/Z tensor basis
    old = probabilities @ np.square(canonical[:, index]) - 1
    new = probabilities @ np.square(optimized[:, index]) - 1
    if not (0 <= new < old / 10):
        pytest.fail("Unexpected result.")


def test_shadow_acquisition_seed_shot_accounting_and_posthoc_reuse(monkeypatch):
    import openqml.shadows as shadows

    circuit = oq.Circuit(2).h(0).cx(0, 1)
    a = oq.shadow_estimate(circuit, [oq.PauliString("XX")], shots=1200, pilot_shots=200, seed=7)
    b = oq.shadow_estimate(circuit, [oq.PauliString("XX")], shots=1200, pilot_shots=200, seed=7)
    if not (a.shots == 1200 and a.pilot_shots == 200 and a.blocks == ((0, 1),)):
        pytest.fail("Unexpected result.")
    if not arrays_equal(a.values, b.values):
        pytest.fail("Numerical results differ.")
    if not (abs(a.values[0] - 1) < 5 * a.standard_errors[0]):
        pytest.fail("Unexpected result.")
    monkeypatch.setattr(shadows, "_collect", lambda *a, **k: pytest.fail("Measurements repeated"))
    reread = a.reestimate([oq.PauliString("ZZ"), oq.PauliString("II", 2)])
    if not (abs(reread.values[0] - 1) < 5 * reread.standard_errors[0]):
        pytest.fail("Unexpected result.")
    if not (reread.values[1] == 2 and reread.standard_errors[1] == 0):
        pytest.fail("Unexpected result.")
    if a._production[0].flags.writeable:
        pytest.fail("Unexpected result.")


def test_shadow_canonical_and_adaptive_mixed_state_readouts():
    source = oq.Circuit(1).h(0).phase_damping(0.25, 0)
    a = oq.shadow_estimate(
        source, [oq.PauliString("X"), oq.PauliString("Z")], shots=2000, pilot_shots=0, seed=31
    )
    truth = oq.expectations(source, [oq.PauliString("X"), oq.PauliString("Z")])
    if not (np.all(np.abs(a.values - truth) < 5 * a.standard_errors)):
        pytest.fail("Unexpected result.")
    if a.blocks != ((0,),):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "options",
    [
        {"block_size": 3},
        {"regularization": 0},
        {"pilot_shots": 1},
        {"shots": 100, "pilot_shots": 100},
        {"max_settings": 1},
        {"max_work": 10},
        {"max_memory_mb": 0.001},
        {"max_qubits": 1},
    ],
)
def test_shadow_admission_and_invalid_options(options):
    with pytest.raises((oq.ResourceError, oq.ValidationError)):
        oq.shadow_estimate(oq.Circuit(2), [oq.PauliString("XX")], seed=3, **options)


def test_verified_optimizer_checks_symbolic_and_feedback_optimizations():
    theta = oq.Parameter("theta")
    source = (
        oq.Circuit(2)
        .ry(theta, 0)
        .ry(-theta, 0)
        .measure(1, 0)
        .if_else(oq.ClassicalCondition((0,), 1), oq.Circuit(2).x(0).x(0))
    )
    result = oq.optimize_verified(source)
    if not (result.proof.proven):
        pytest.fail("Unexpected result.")
    if not (result.proof.check(source, result.circuit)):
        pytest.fail("Unexpected result.")


def test_low_rank_preconditioner_certifies_full_metric_and_admits_probe_storage():
    p = [oq.Parameter(f"v{i}") for i in range(18)]
    rng = np.random.default_rng(391)
    basis = np.linalg.qr(rng.normal(size=(len(p), 5)))[0]
    eigenvalues = np.geomspace(8000, 0.1, 5)
    circuit = oq.Circuit(5)
    for i, scale in enumerate(2 * np.sqrt(eigenvalues)):
        circuit = circuit.ry(scale * sum(basis[j, i] * p[j] for j in range(len(p))), i)
    plan = oq.quantum_metric(circuit, parameters=tuple(v.name for v in p))
    bind = {v.name: 0.03 for v in p}
    g = rng.normal(size=len(p))
    options = dict(damping=0.005, tolerance=1e-8)
    basic = plan.natural_gradient(bind, g, **options)
    result = plan.natural_gradient(bind, g, preconditioner_rank=5, **options)
    model = (basis * eigenvalues) @ basis.T + 0.005 * np.eye(len(p))
    if not (np.linalg.norm(model @ result.direction - g) < 5e-8):
        pytest.fail("Unexpected result.")
    if not (result.converged and result.iterations < basic.iterations):
        pytest.fail("Unexpected result.")
    if result.metric_products != result.iterations + 6:
        pytest.fail("Unexpected result.")
    with pytest.raises(oq.ValidationError):
        plan.natural_gradient(bind, g, preconditioner_rank=len(p) + 1)
    direct = oq.quantum_metric(oq.Circuit(1).ry(p[0], 0), max_memory_mb=0.02)
    with oq.compute_context(policy=oq.ComputePolicy(max_memory_mb=0.0001)):
        with pytest.raises(oq.ResourceError):
            direct.natural_gradient({p[0].name: 0.2}, [1.0], preconditioner_rank=1)


def test_sparse_sampling_preserves_joint_basis_permutations_and_last_writes():
    n = 10**30
    wires = (n - 2, 0, 123, n - 1, 30, 9)

    def circuit(width, sites):
        a, b, c, d, e, f = sites
        return (
            oq.Circuit(width)
            .ry(0.85, a)
            .rx(0.4, b)
            .cx(a, b)
            .t(b)
            .h(b)
            .ry(1.7, c)
            .cy(c, d)
            .iswap(b, e)
            .ccx(e, d, f)
            .cswap(f, a, c)
            .rzz(0.31, a, c)
            .y(d)
        )

    dense = np.abs(oq.statevector(circuit(6, range(6)), backend="numpy")) ** 2
    selected = (3, 2, 5, 0)
    reference = {}
    for index, p in enumerate(dense):
        key = "".join(f"{index:06b}"[i] for i in selected)
        reference[key] = reference.get(key, 0) + p

    wide = circuit(n, wires)
    outputs = tuple(wires[i] for i in selected)
    options = dict(shots=100_000, seed=91, max_memory_mb=0.1)
    counts = oq.sample(wide, qubits=iter(outputs), **options)
    assert sum(counts.values()) == options["shots"]
    for key, p in reference.items():
        assert counts.get(key, 0) / options["shots"] == pytest.approx(p, abs=0.008)
    recorded = wide.measure(wires[1], 2).classical_set(4, 1)
    for bit, q in zip((2, n - 1, 0, 7), outputs, strict=True):
        recorded = recorded.measure(q, bit)
    recorded = recorded.measure(outputs[0], 5)
    bits = (2, n - 1, 0, 7, 4, 5, 6)
    projected = oq.execute(recorded, classical_bits=bits, backend="numpy", **options)
    assert projected.counts == {k + "1" + k[0] + "0": v for k, v in counts.items()}
    assert projected.probabilities is None and projected.statevector is None
    assert (
        oq.execute_batch([recorded], classical_bits=bits, **options)[0].counts == projected.counts
    )


def test_sparse_sampling_limits_coherent_work_to_live_components(monkeypatch):
    import openqml.sim.dense as dense

    width = 10**12
    builder = oq.CircuitBuilder(width).ry(0.6, width - 1)
    for q in range(128):
        builder.cx(width - 1, q)
    for q in range(128, 180):
        builder.ry(0.9, q).rxx(0.3, q, q + 1)
    kwargs = dict(qubits=(0, 127, width - 1, 999), shots=10_000, seed=7, max_memory_mb=1)
    original = dense.statevector

    def local(c, **options):
        assert c.num_qubits == 1
        return original(c, **options)

    monkeypatch.setattr(dense, "statevector", local)
    counts = oq.sample(builder.build(), **kwargs)
    assert set(counts) == {"0000", "1110"}
    assert counts["1110"] / kwargs["shots"] == pytest.approx(np.sin(0.3) ** 2, abs=0.01)
    parts = oq.CircuitBuilder(64)
    for q in range(32):
        parts.ry(0.9, q).cx(q, q + 32)
    full = oq.sample(parts.build(), 91, seed=29, max_memory_mb=1)
    assert sum(full.values()) == 91 and all(k[:32] == k[32:] for k in full)


def test_projected_sampling_tracks_swapped_wires_and_untouched_controls():
    width = 10**30
    source = oq.Circuit(width).ry(0.75, 0)
    builder = oq.CircuitBuilder.from_circuit(source)
    for i in range(1, 100):
        builder.rxx(0.24, i, i + 1)
    c = builder.h(100).build()
    options = dict(shots=1024, seed=88, max_memory_mb=1)
    expected = oq.sample(source, qubits=(0,), **options)
    assert set(expected) == {"0", "1"}
    for swapped in (c.swap(0, 100), c.iswap(0, 100)):
        assert oq.sample(swapped, qubits=(100,), **options) == expected
    for controlled in (c.cry(0.4, 0, 100), c.cswap(0, 1, 100)):
        assert oq.sample(controlled, qubits=(0,), **options) == expected


def test_projected_sampling_keeps_iswap_phase_before_interference():
    c = oq.Circuit(10**30).t(0).h(0).iswap(0, 1).sdg(1).h(1).x(1).cx(1, 2)
    assert oq.sample(c, qubits=(1, 2), shots=1024, seed=88) == {"11": 1024}


def test_qubit_projection_rejects_ambiguous_layouts_and_respects_limits():
    c = oq.Circuit(10**12).rx(0.8, 7)
    for invalid in ((), [7, 7], [-1], [True], {7}, [10**12], "7", 7):
        with pytest.raises(oq.ValidationError):
            oq.sample(c, qubits=invalid)
    with pytest.raises(oq.ValidationError):
        oq.sample(c.measure(7), qubits=(7,))
    with pytest.raises(oq.ValidationError):
        oq.sample(c, qubits=(7,), classical_bits=())
    with pytest.raises(oq.ResourceError):
        oq.sample(c, qubits=(7,), max_qubits=16)
    with pytest.raises(oq.ResourceError):
        oq.sample(c, max_memory_mb=1)
    with pytest.raises(oq.ValidationError):
        oq.sample(c, qubits=(7,), backend="stabilizer")
