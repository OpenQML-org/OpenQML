"""Independent analytic/reference checks for IR v4 quantum and classical effects."""

from dataclasses import replace

import numpy as np
import pytest

from openqml import (
    BackendCapabilities,
    BackendError,
    Circuit,
    ClassicalCondition,
    Parameter,
    PauliString,
    ResourceError,
    ValidationError,
    circuit_stats,
    decompose,
    density_matrix,
    execute,
    execute_batch,
    expectation,
    expectations_batch,
    parameter_shift,
    sample,
    simplify,
    statevector,
)
from openqml.ir import GATES, UNITARY_GATES
from tests._comparison import arrays_close


@pytest.mark.parametrize("gate", sorted(UNITARY_GATES - {"unitary"}))
def test_density_unitary_rules_match_pure_state_outer_product(gate):
    arity, nparams = GATES[gate]
    c = (
        Circuit(3)
        .h(0)
        .ry(0.71, 2)
        .cx(2, 1)
        .gate(
            gate,
            *(2, 0, 1)[:arity],
            params=(0.31, -0.52, 0.19)[:nparams],
        )
        .with_global_phase(0.29)
    )
    vector = statevector(c)
    if not arrays_close(density_matrix(c), np.outer(vector, vector.conj()), atol=2e-14):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize(
    "name,expected",
    [
        ("amplitude_damping", [[0.65, np.sqrt(0.7) / 2], [np.sqrt(0.7) / 2, 0.35]]),
        ("phase_damping", [[0.5, np.sqrt(0.7) / 2], [np.sqrt(0.7) / 2, 0.5]]),
        ("depolarizing", [[0.5, 0.3], [0.3, 0.5]]),
        ("bit_flip", [[0.5, 0.5], [0.5, 0.5]]),
        ("phase_flip", [[0.5, 0.2], [0.2, 0.5]]),
    ],
)
def test_named_channels_have_explicit_probability_conventions(name, expected):
    c = getattr(Circuit(1).h(0), name)(0.3, 0)
    if not arrays_close(density_matrix(c), expected, atol=2e-14):
        pytest.fail("Numerical results differ.")
    if execute(c).statevector is not None:
        pytest.fail("Unexpected result.")
    if sum(sample(c, 53, seed=4).values()) != 53:
        pytest.fail("Unexpected result.")
    with pytest.raises(ValidationError):
        statevector(c)


def test_arbitrary_complex_kraus_on_reversed_nonadjacent_wires():
    rng = np.random.default_rng(51)
    isometry, _ = np.linalg.qr(rng.normal(size=(12, 4)) + 1j * rng.normal(size=(12, 4)))
    kraus = isometry.reshape(3, 4, 4)
    preparation = Circuit(3).h(0).ry(0.7, 1).cx(0, 2).p(0.4, 2)
    vector = statevector(preparation)
    # Expand local operators by direct basis-index arithmetic, independently of
    # the simulator's tensor contraction and row/column axis conventions.
    expected = np.zeros((8, 8), complex)
    for local in kraus:
        full = np.zeros((8, 8), complex)
        for source in range(8):
            bits = [int(b) for b in format(source, "03b")]
            local_source = 2 * bits[2] + bits[0]
            for target in range(4):
                output = [target % 2, bits[1], target // 2]
                full[int("".join(map(str, output)), 2), source] = local[target, local_source]
        state = full @ vector
        expected += np.outer(state, state.conj())
    c = preparation.channel(kraus, 2, 0)
    if not arrays_close(density_matrix(c), expected, atol=2e-14):
        pytest.fail("Numerical results differ.")
    if Circuit.from_json(c.to_json()) != c:
        pytest.fail("Unexpected result.")
    if not (np.linalg.eigvalsh(expected).min() >= -1e-14):
        pytest.fail("Unexpected result.")


def test_reset_discards_entanglement_and_keeps_other_wire_mixed():
    c = Circuit(2).h(0).cx(0, 1).reset(0)
    if not arrays_close(density_matrix(c), np.diag([0.5, 0.5, 0, 0]), atol=1e-14):
        pytest.fail("Numerical results differ.")
    if expectation(c, PauliString("ZI")) != pytest.approx(1):
        pytest.fail("Unexpected result.")
    if expectation(c, PauliString("IZ")) != pytest.approx(0):
        pytest.fail("Unexpected result.")


def feedback():
    # Selecting true once is essential: its measurement overwrites c0 to zero
    # before X1, which must still execute.
    return (
        Circuit(2)
        .h(0)
        .measure(0, 0)
        .if_else(
            ClassicalCondition((0,), 1),
            Circuit(2).x(0).measure(0, 0).x(1),
        )
        .measure(1, 1)
    )


def test_atomic_feedback_preserves_records_and_unconditional_ensemble():
    c = feedback()
    if not arrays_close(density_matrix(c), np.diag([0.5, 0.5, 0, 0]), atol=1e-14):
        pytest.fail("Numerical results differ.")
    result = execute(c, shots=5000, seed=6)
    if set(result.counts) != {"00", "01"}:
        pytest.fail("Unexpected result.")
    if result.counts["01"] / 5000 != pytest.approx(0.5, abs=0.025):
        pytest.fail("Unexpected result.")
    if not arrays_close(result.density_matrix, density_matrix(c)):
        pytest.fail("Numerical results differ.")
    if Circuit.from_json(c.to_json()) != c:
        pytest.fail("Unexpected result.")


def test_nested_multibit_conditions_compose_and_preserve_symbolic_blocks():
    w = Parameter("w")
    inner = (
        Circuit(2)
        .if_else(
            ClassicalCondition((1,), 0),
            Circuit(2).ry(w, 0),
            Circuit(2).x(1),
        )
        .with_global_phase(w / 3)
    )
    c = Circuit(2).x(0).measure(0, 0).if_else(ClassicalCondition((1, 0), 2), inner)
    if c.parameters != ("w",):
        pytest.fail("Unexpected result.")
    remapped = Circuit(3).compose(c, qubits=(2, 0), clbits=(3, 1))
    if remapped.operations[-1].condition != ClassicalCondition((1, 3), 2):
        pytest.fail("Unexpected result.")
    if remapped.parameters != ("w",):
        pytest.fail("Unexpected result.")
    remapped = remapped.bind({"w": 0.6})
    expected = Circuit(3).x(2).ry(0.6, 2)
    if not arrays_close(density_matrix(remapped), density_matrix(expected), atol=1e-14):
        pytest.fail("Numerical results differ.")
    lowered = decompose(c, basis={"p", "ry", "cx"})
    if not arrays_close(density_matrix(lowered, {"w": 0.6}), density_matrix(c, {"w": 0.6})):
        pytest.fail("Numerical results differ.")
    if not arrays_close(density_matrix(simplify(c), {"w": 0.6}), density_matrix(c, {"w": 0.6})):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize(
    "name",
    [
        "amplitude_damping",
        "phase_damping",
        "depolarizing",
        "bit_flip",
        "phase_flip",
    ],
)
def test_channel_derivatives_with_shared_nonlinear_parameters_and_feedback(name):
    x = Parameter("x")
    p = 0.1 + x.sin() ** 2 / 3
    branch = getattr(Circuit(2).ry(x * x, 1), name)(p, 1)
    c = getattr(Circuit(2).ry(x, 0).measure(0, 0), name)(p, 0).if_else(
        ClassicalCondition((0,), 1),
        branch,
        Circuit(2).rx(x / 2, 1),
    )
    for paulis in ("XI", "IY", "ZZ"):
        ob = PauliString(paulis)
        actual = parameter_shift(c, ob, {"x": 0.43})["x"]
        finite = (expectation(c, ob, {"x": 0.430001}) - expectation(c, ob, {"x": 0.429999})) / 2e-6
        if actual != pytest.approx(finite, abs=3e-9):
            pytest.fail("Unexpected result.")


def test_probability_endpoints_and_invalid_kraus_conditions():
    p = Parameter("p")
    for value in (-0.01, 1.01, np.nan, True):
        with pytest.raises(ValidationError):
            Circuit(1).amplitude_damping(value, 0)
    for kraus in ([], [np.eye(2) * 2], [np.ones((3, 3))], [np.eye(2) * np.nan]):
        with pytest.raises(ValidationError):
            Circuit(1).channel(kraus, 0)
    for bits, value in (((), 0), ((0, 0), 1), ((0,), 2), ((-1,), 0)):
        with pytest.raises(ValidationError):
            ClassicalCondition(bits, value)
    c = Circuit(1).h(0).amplitude_damping(p, 0)
    with pytest.raises(ValidationError, match="below 1"):
        parameter_shift(c, PauliString("X"), {"p": 1})
    # Linear Pauli mixtures have finite, exact probability derivatives at both ends.
    for value in (0.0, 1.0):
        derivative = parameter_shift(Circuit(1).bit_flip(p, 0), PauliString("Z"), {"p": value})
        if derivative["p"] != pytest.approx(-2):
            pytest.fail("Unexpected result.")


def test_density_and_classical_branch_budgets_precede_allocation(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("allocation happened before resource validation")

    monkeypatch.setattr(np, "zeros", forbidden)
    with pytest.raises(ResourceError, match="Density"):
        density_matrix(Circuit(10).reset(0), max_memory_mb=1)
    c = Circuit(3).h(0).h(1).measure(0, 0).measure(1, 1)
    c = c.if_else(ClassicalCondition((0, 1), 3), Circuit(3).x(2))
    with pytest.raises(ResourceError, match="branch"):
        density_matrix(c, max_branches=2)
    with pytest.raises(ResourceError):
        density_matrix(Circuit(100_000).reset(0))


def test_mixed_numeric_batch_vectorizes_and_chunks_without_psd_eigensolves(monkeypatch):
    import openqml.density as module

    original, calls = module._simulate, []

    def counted(*args, **kwargs):
        calls.append(kwargs.get("batch_shape"))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "_simulate", counted)
    x = Parameter("x")
    c = (
        Circuit(3)
        .ry(x, 0)
        .amplitude_damping(0.2, 0)
        .measure(0, 0)
        .if_else(
            ClassicalCondition((0,), 1),
            Circuit(3).ry(x * x, 2),
        )
    )
    rows = [{"x": value} for value in np.linspace(-0.7, 0.8, 25)]
    obs = [PauliString("IIZ"), PauliString("ZIZ")]
    expected = np.array([[expectation(c, ob, row) for ob in obs] for row in rows])
    calls.clear()
    actual = expectations_batch(c, obs, rows, max_memory_mb=0.05)
    if not arrays_close(actual, expected, atol=2e-14):
        pytest.fail("Numerical results differ.")
    if not (len(calls) < len(rows)):
        pytest.fail("Unexpected result.")
    if sum(shape[0] for shape in calls) != len(rows):
        pytest.fail("Unexpected result.")
    if not (max(shape[0] for shape in calls) < len(rows)):
        pytest.fail("Unexpected result.")


def test_density_only_backend_and_invalid_provider_states():
    class Device:
        name = "mixed-test"
        capabilities = BackendCapabilities(density_matrix=True, channels=True, reset=True)

        def __init__(self):
            self.calls = 0

        def run_density(self, circuit, *, options):
            self.calls += 1
            return density_matrix(circuit)

    device = Device()
    c = Circuit(1).h(0)
    obs = [PauliString("X"), PauliString("Y"), PauliString("Z")]
    if not arrays_close(expectations_batch([c, c], obs, backend=device), [[1, 0, 0]] * 2):
        pytest.fail("Numerical results differ.")
    if device.calls != 2:
        pytest.fail("Unexpected result.")
    if execute(c, backend=device).density_matrix is None:
        pytest.fail("Unexpected result.")
    if len(execute_batch([c, c], backend=device)) != 2:
        pytest.fail("Unexpected result.")
    if sum(sample(c, 31, backend=device).values()) != 31:
        pytest.fail("Unexpected result.")
    if sample(Circuit(1).x(0).bit_flip(0.0, 0).measure(0, 2), 31, backend=device) != {"001": 31}:
        pytest.fail("Unexpected result.")
    with pytest.raises(ValidationError, match="mixed states"):
        statevector(c, backend=device)
    for rho in (np.diag([1.2, -0.2]), [[1, 1], [0, 0]], np.eye(2), [[np.nan, 0], [0, 1]]):
        device.run_density = lambda *args, rho=rho, **kwargs: rho
        with pytest.raises(BackendError):
            density_matrix(c, backend=device)


def test_ir_version3_read_and_effect_payload_guards():
    c = Circuit(1).ry(Parameter("x").sin(), 0).unitary(np.eye(2), 0)
    payload = c.to_dict()
    payload["version"] = 3
    for op in payload["operations"]:
        for field in ("kraus", "condition", "blocks"):
            op.pop(field)
    if Circuit.from_dict(payload) != c:
        pytest.fail("Unexpected result.")
    payload = Circuit(1).reset(0).to_dict()
    payload["version"] = 3
    for field in ("kraus", "condition", "blocks"):
        payload["operations"][0].pop(field)
    with pytest.raises(ValidationError, match="schema does not support quantum effects"):
        Circuit.from_dict(payload)
    payload = feedback().to_dict()
    payload["operations"][2]["condition"]["bits"] = {}
    with pytest.raises(ValidationError):
        Circuit.from_dict(payload)
    with pytest.raises(ValidationError):
        replace(feedback(), num_clbits=0)


def test_statistics_include_branch_bodies_and_sparse_classical_dependencies():
    stats = circuit_stats(feedback().amplitude_damping(0.2, 1).reset(0))
    if (stats.channels, stats.resets, stats.conditionals, stats.measurements) != (1, 1, 1, 3):
        pytest.fail("Unexpected result.")
    if not (stats.depth >= 6):
        pytest.fail("Unexpected result.")
    c = Circuit(1_000_000_000).if_else(
        ClassicalCondition((999_999_999,), 0),
        Circuit(1_000_000_000).x(999_999_999),
    )
    if circuit_stats(c).depth != 2:
        pytest.fail("Unexpected result.")


def test_density_provider_options_are_forwarded_and_tensor_context_is_not_ignored():
    class Device:
        name = "density-options"
        capabilities = BackendCapabilities(density_matrix=True)

        def run_density(self, circuit, *, options):
            if options.max_branches != 7:
                pytest.fail("Unexpected result.")
            return density_matrix(circuit)

    device = Device()
    density_matrix(Circuit(1), backend=device, max_branches=7)
    for options in ({"like": np.ones(1)}, {"batch_shape": (3,)}, {"max_branches": 0}):
        with pytest.raises(ValidationError):
            density_matrix(Circuit(1), backend=device, **options)


def test_builtin_numpy_instance_retains_native_density_batch_options():
    from openqml import get_backend

    rho = density_matrix(Circuit(1), backend=get_backend("numpy"), batch_shape=(3,))
    if rho.shape != (3, 2, 2):
        pytest.fail("Unexpected result.")


def test_mps_tebd_imaginary_time_and_canonical_truncation():
    import numpy as np

    from openqml import Circuit, Parameter, PauliString
    from openqml.autodiff.adjoint import adjoint_vjp
    from openqml.autodiff.geometry import quantum_metric
    from openqml.sim._mps import mps_adjoint_vjp, mps_fubini_study_metric, mps_tebd_evolve

    plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    sites = [plus.reshape(1, 2, 1).copy() for _ in range(4)]
    zz = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.complex128)
    evolved, _ = mps_tebd_evolve(
        sites,
        {0: -2.0 * zz, 1: -2.0 * zz, 2: -2.0 * zz},
        dt=1.0,
        n_steps=100,
        max_bond_dimension=16,
        max_discarded_weight=None,
        imaginary_time=True,
    )
    sv = evolved[0]
    for s in evolved[1:]:
        sv = np.tensordot(sv, s, axes=([-1], [0]))
    sv = sv.reshape(-1)
    assert abs(float(np.linalg.norm(sv)) - 1.0) < 1e-10
    assert float(abs(sv[0]) ** 2 + abs(sv[-1]) ** 2) > 1.0 - 1e-8

    n = 6
    params = [Parameter(f"t{i}") for i in range(n)]
    c = Circuit(n)
    for _ in range(2):
        for q in range(n):
            c = c.ry(params[q], q)
        for q in range(0, n - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n - 1, 2):
            c = c.cx(q, q + 1)
    bind = {p.name: 0.3 + 0.1 * i for i, p in enumerate(params)}
    obs = [PauliString("Z" + "I" * (n - 1))]
    _, grads_mps, _, _ = mps_adjoint_vjp(
        c,
        obs,
        bind,
        np.array([1.0]),
        param_names=[p.name for p in params],
        max_bond_dimension=4,
        max_discarded_weight=1e-4,
    )
    exact_grads = adjoint_vjp(
        c, obs, bind, np.array([[1.0]]), parameters=[p.name for p in params]
    ).reshape(-1)
    assert np.allclose(grads_mps, exact_grads, atol=5e-2)

    qfi_mps = mps_fubini_study_metric(
        c,
        bind,
        param_names=[p.name for p in params],
        max_bond_dimension=4,
        max_discarded_weight=1e-4,
    )
    qfi_exact = np.asarray(
        quantum_metric(c, parameters=[p.name for p in params]).matrix(bind), dtype=np.float64
    )
    assert np.allclose(qfi_mps, qfi_exact, atol=5e-2)


def test_batched_density_1q_channels_parity():
    import numpy as np

    from openqml.ir import Operation
    from openqml.sim.dense import _TensorOps
    from openqml.sim.density import _apply_channel

    rng = np.random.default_rng(11)
    n = 3
    dim = 1 << n
    rhos = []
    for _ in range(6):
        psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        psi /= np.linalg.norm(psi)
        rhos.append(np.outer(psi, psi.conj()).reshape(-1))
    batch_2d = np.stack(rhos[:4], axis=0)
    batch_3d = np.stack(rhos, axis=0).reshape(2, 3, dim * dim)
    ops = _TensorOps("numpy", ())

    for ch in ("depolarizing", "amplitude_damping", "phase_damping", "bit_flip", "phase_flip"):
        op = Operation(ch, (1,), (0.15,))
        out_2d = _apply_channel(batch_2d, op, {}, n, ops)
        ref_2d = np.stack([_apply_channel(batch_2d[i], op, {}, n, ops) for i in range(4)], axis=0)
        assert np.allclose(out_2d, ref_2d, atol=1e-13)

        out_3d = _apply_channel(batch_3d, op, {}, n, ops)
        ref_3d = np.stack([_apply_channel(r, op, {}, n, ops) for r in rhos], axis=0).reshape(
            2, 3, dim * dim
        )
        assert np.allclose(out_3d, ref_3d, atol=1e-13)


def test_density_2q_depolarizing_1q_gad_and_fidelity_batch():
    import math

    from openqml.ir.core import Operation
    from openqml.sim.density import state_fidelity_batch

    p_d = 0.24
    p1 = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.array([[1, 0], [0, -1]]),
    ]
    k_dep2 = [math.sqrt(1 - p_d) * np.eye(4, dtype=np.complex128)] + [
        math.sqrt(p_d / 15.0) * np.kron(p1[a], p1[b]).astype(np.complex128)
        for a in range(4)
        for b in range(4)
        if not (a == 0 and b == 0)
    ]
    c_dep = Circuit(
        2,
        (
            Operation("h", (0,)),
            Operation("cx", (0, 1)),
            Operation("kraus", (0, 1), kraus=tuple(k_dep2)),
        ),
    )
    psi_bell = np.array([1.0 / math.sqrt(2.0), 0.0, 0.0, 1.0 / math.sqrt(2.0)], dtype=np.complex128)
    rho_bell = np.outer(psi_bell, psi_bell.conj())
    np.testing.assert_allclose(
        density_matrix(c_dep), sum(k @ rho_bell @ k.conj().T for k in k_dep2), atol=1e-13
    )

    gam, p_ex = 0.3, 0.25
    k_gad = (
        math.sqrt(1 - p_ex) * np.array([[1, 0], [0, math.sqrt(1 - gam)]], dtype=np.complex128),
        math.sqrt(1 - p_ex) * np.array([[0, math.sqrt(gam)], [0, 0]], dtype=np.complex128),
        math.sqrt(p_ex) * np.array([[math.sqrt(1 - gam), 0], [0, 1]], dtype=np.complex128),
        math.sqrt(p_ex) * np.array([[0, 0], [math.sqrt(gam), 0]], dtype=np.complex128),
    )
    c_gad = Circuit(
        2, (Operation("h", (0,)), Operation("cx", (0, 1)), Operation("kraus", (0,), kraus=k_gad))
    )
    k_full = [np.kron(k, np.eye(2)) for k in k_gad]
    np.testing.assert_allclose(
        density_matrix(c_gad), sum(k @ rho_bell @ k.conj().T for k in k_full), atol=1e-13
    )
    fids = state_fidelity_batch(np.array([psi_bell, [1, 0, 0, 0]], dtype=np.complex128), rho_bell)
    np.testing.assert_allclose(fids, [1.0, 0.5], atol=1e-13)


def test_density_4kraus_asymmetric_pauli_not_misclassified_as_gad():
    import math

    from openqml.ir.core import Operation

    p0 = (0.85 + math.sqrt(0.70)) / 2.0
    pz = (0.85 - math.sqrt(0.70)) / 2.0
    px, py = 0.12, 0.03
    k_pauli = (
        math.sqrt(p0) * np.eye(2, dtype=np.complex128),
        math.sqrt(px) * np.array([[0, 1], [1, 0]], dtype=np.complex128),
        math.sqrt(py) * np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        math.sqrt(pz) * np.array([[1, 0], [0, -1]], dtype=np.complex128),
    )
    c = Circuit(1, (Operation("h", (0,)), Operation("kraus", (0,), kraus=k_pauli)))
    rho_plus = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    expected = sum(k @ rho_plus @ k.conj().T for k in k_pauli)
    np.testing.assert_allclose(density_matrix(c), expected, atol=1e-13)


def test_density_matrix_cpu_backend_preserves_torch_autodiff() -> None:
    torch = pytest.importorskip("torch")
    from openqml.ir import Circuit, Operation, Parameter
    from openqml.sim.density import density_matrix

    a = Parameter("a")
    c = Circuit(1, (Operation("ry", (0,), (a,)),))
    theta = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    rho = density_matrix(c, {"a": theta}, backend="cpu")
    assert isinstance(rho, torch.Tensor)
    assert rho.requires_grad
    loss = rho[0, 0].real
    loss.backward()
    assert theta.grad is not None
    assert float(theta.grad) == pytest.approx(-0.5 * float(torch.sin(theta.detach())), abs=1e-10)


def test_pauli_plan_jax_promotes_mixed_precision_bindings() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from openqml.ir import Circuit, Operation, Parameter, PauliString
    from openqml.sim.pauli import PauliPlan

    jax.config.update("jax_enable_x64", True)
    a, b = Parameter("a"), Parameter("b")
    c = Circuit(2, (Operation("rx", (0,), (a,)), Operation("rz", (1,), (b,))))
    plan = PauliPlan(c, [PauliString("ZZ")])
    r1 = plan.evaluate(
        {"a": jnp.array(0.5, dtype=jnp.float32), "b": jnp.array(0.3, dtype=jnp.float64)},
        backend="jax",
    )
    r2 = plan.evaluate(
        {"b": jnp.array(0.3, dtype=jnp.float64), "a": jnp.array(0.5, dtype=jnp.float32)},
        backend="jax",
    )
    assert r1.dtype == jnp.float64
    assert r2.dtype == jnp.float64
    assert float(abs(r1[0] - r2[0])) == 0.0
