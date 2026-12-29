"""Numerical and budget contracts for abstract routing, correlated noise and pricing."""

import math

import numpy as np
import pytest

from openqml import Circuit, PauliString, ResourceError, ValidationError
from openqml.finance import QuantumWalkPricer
from openqml.interop import verify_approximate
from openqml.interop.gate_synthesis import circuit_to_unitary
from openqml.ir.observables import SparsePauliString
from openqml.sim import (
    PauliFluctuator,
    PauliPropagationPlan,
    QuasistaticPauliModel,
    RouterConfig,
    UnifiedSimRouter,
)


def test_abstract_graph_selects_weighted_minimum_and_bounds_expansion():
    router = UnifiedSimRouter(RouterConfig(max_memory_mb=1))
    report = router.preflight_abstract(
        128, {"swap": 10**12, "rzz": 2}, target_costs={"cx": 1, "cz": 10, "rz": 1, "h": 1}
    )
    if dict(report.gate_counts) != {"cx": 3 * 10**12 + 4, "rz": 2}:
        pytest.fail("Incorrect abstract decomposition.")
    if report.within_operation_budget or report.statevector_fits or report.density_fits:
        pytest.fail("Abstract admission allowed an over-budget workload.")
    alternate = router.preflight_abstract(2, {"cx": 5}, target_costs={"cx": 10, "cz": 1, "h": 1})
    if alternate.weighted_cost != 15 or dict(alternate.gate_counts) != {"h": 10, "cz": 5}:
        pytest.fail("Graph search did not select the cheaper decomposition.")
    with pytest.raises(ValidationError):
        router.preflight_abstract(2, {"swap": 1}, target_costs={"rz": 1})


@pytest.mark.parametrize("width", [1, 65, 128])
def test_native_or_python_generator_overlap(width):
    q = width - 1
    circuit = Circuit(width).rz(0.3, q)
    plan = PauliPropagationPlan(circuit, SparsePauliString(width, ((q, "X"),)), tau=0, w_max=None)
    coefficient, error, _ = plan.generator_overlap()
    np.testing.assert_allclose(coefficient, math.cos(0.3), atol=1e-12)
    if error != 0:
        pytest.fail("Unexpected truncation.")
    np.testing.assert_allclose(plan.run().expectation, 0, atol=1e-12)


@pytest.mark.parametrize("max_terms", [1, 4096])
def test_pauli_bounds_contain_exact_process_infidelity(max_terms):
    a = Circuit(2).h(0).cx(0, 1).ry(0.6, 0).rz(0.1, 1)
    b = Circuit(2).ry(0.9, 0).cx(1, 0).rx(0.3, 1)
    u, v = circuit_to_unitary(a), circuit_to_unitary(b)
    exact = 1 - abs(np.trace(v.conj().T @ u) / 4) ** 2
    report = verify_approximate(a, b, tolerance=0.99, max_terms=max_terms)
    if not report.lower_infidelity <= exact <= report.upper_infidelity:
        pytest.fail(f"Process infidelity {exact} is outside {report}.")


def test_large_pauli_verification_accept_reject_and_inconclusive():
    a = Circuit(128).h(0).cx(0, 127).rz(0.2, 127)
    b = Circuit(128).h(0).cx(0, 127).rz(0.201, 127)
    accepted = verify_approximate(a, b, tolerance=1e-5)
    rejected = verify_approximate(a, b, tolerance=1e-9)
    limited = verify_approximate(a, b, tolerance=1e-5, max_work=1)
    if (accepted.status, rejected.status, limited.status) != (
        "accepted",
        "rejected",
        "inconclusive",
    ):
        pytest.fail("Incorrect verification status.")
    with pytest.raises(ValidationError):
        verify_approximate(a.measure(0), b)


def test_quasistatic_latent_state_is_not_resampled_between_gates():
    probability, rate = 0.3, 0.2
    model = QuasistaticPauliModel([PauliFluctuator((0,), (("X", rate),), probability)])
    c = Circuit(1).z(0).z(0).z(0)
    rho = model.density(c)
    mean = float((rho[0, 0] - rho[1, 1]).real)
    expected = 1 - probability + probability * math.exp(-6 * rate)
    independent = (1 - probability + probability * math.exp(-2 * rate)) ** 3
    np.testing.assert_allclose(mean, expected, atol=1e-12)
    if abs(mean - independent) < 1e-3:
        pytest.fail("Fluctuator was incorrectly averaged per gate.")


def test_edge_fluctuation_density_preserves_trace_and_positivity():
    model = QuasistaticPauliModel([PauliFluctuator((0, 1), (("YX", 0.2), ("ZZ", 0.1)), 0.2)])
    rho = model.density(Circuit(2).h(0).cx(0, 1))
    np.testing.assert_allclose(np.trace(rho), 1, atol=1e-12)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)
    if np.linalg.eigvalsh(rho).min() < -1e-12:
        pytest.fail("Noise evolution is not positive.")


def test_pec_history_corrections_and_variance_guard():
    source = PauliFluctuator((0,), (("X", 0.22),), 0.2)
    model = QuasistaticPauliModel([source], max_configurations=1024)
    c = Circuit(1).z(0).z(0)
    result = model.mitigate_expectation(c, PauliString("Z"), samples=1024, seed=42)
    np.testing.assert_allclose(result.sampling_overhead, 1 / (1 - 2 * 0.2) ** 2)
    if abs(result.value - 1) > 5 * result.std_error or result.unmitigated_value >= 1:
        pytest.fail(f"Incorrect PEC estimate: {result}")
    with pytest.raises(ResourceError):
        model.sample_pec(c, max_overhead=1.01)
    singular = QuasistaticPauliModel([PauliFluctuator((0,), (("X", 0.2),), 0.5)])
    with pytest.raises(ResourceError):
        singular.sample_pec(c)


def test_walk_matches_complex_unitary_and_binomial_parity():
    n = 7
    theta, eta, omega, phi = 0.51, 0.2, 0.7, 1.3
    plan = QuantumWalkPricer(n)
    x, p = plan.distribution(theta, eta=eta, omega=omega, phi=phi)
    coin = np.array(
        [
            [np.exp(1j * eta) * np.cos(theta), np.sin(theta)],
            [np.sin(theta), -np.exp(-1j * eta) * np.cos(theta)],
        ]
    )
    psi = np.zeros((2, 2 * n + 1), complex)
    psi[:, n] = [np.cos(omega / 2), np.exp(1j * phi) * np.sin(omega / 2)]
    for _ in range(n):
        psi = coin @ psi
        psi = np.stack((np.roll(psi[0], 1), np.roll(psi[1], -1)))
    np.testing.assert_array_equal(x, np.arange(-n, n + 1, 2))
    np.testing.assert_allclose(p, np.sum(abs(psi[:, ::2]) ** 2, axis=0), atol=1e-13)
    np.testing.assert_allclose(p.sum(), 1, atol=1e-13)


def test_quantum_walk_prices_martingale_payoff_shape_and_expiry():
    plan = QuantumWalkPricer(64)
    k = np.arange(60, 145, 5)
    args = dict(spot=100, maturity=1.5, rate=0.04, dividend=0.01, scale=0.35, theta=0.6)
    call = plan.prices(k, **args)
    put = plan.prices(k, option="put", **args)
    np.testing.assert_allclose(call - put, 100 * np.exp(-0.015) - k * np.exp(-0.06), atol=1e-11)
    if np.any(np.diff(call) > 1e-12) or np.any(np.diff(call, n=2) < -1e-12):
        pytest.fail("Calls must be nonincreasing and convex in strike.")
    np.testing.assert_allclose(plan.prices(k, **{**args, "maturity": 0}), np.maximum(100 - k, 0))
    with pytest.raises(ResourceError):
        QuantumWalkPricer(1_000_000, max_work=100_000_000).distribution(0.2)


def test_quantum_walk_calibration_fits_generated_smile():
    plan = QuantumWalkPricer(32)
    strikes = np.linspace(75, 130, 12)
    market = dict(spot=100, maturity=1.1, rate=0.03)
    observed = plan.prices(strikes, **market, theta=math.pi / 4, scale=0.3)
    fit = plan.calibrate(strikes, observed, **market)
    if fit.rmse > 1e-4:
        pytest.fail(f"Calibration failed: {fit}")


def test_quantum_walk_jax_autodiff():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pricer = QuantumWalkPricer(16)

    def loss(theta):
        return pricer.prices(
            jnp.array([90.0, 110.0]), spot=100, maturity=1.0, rate=0.03, scale=0.3, theta=theta
        ).sum()

    theta = jnp.array(0.67)
    derivative = jax.jit(jax.grad(loss))(theta)
    eps = 1e-3
    finite = (loss(theta + eps) - loss(theta - eps)) / (2 * eps)
    np.testing.assert_allclose(derivative, finite, rtol=0.02, atol=0.02)


def test_quantum_walk_torch_autodiff():
    torch = pytest.importorskip("torch")
    pricer = QuantumWalkPricer(16)
    theta = torch.tensor(0.67, dtype=torch.float64, requires_grad=True)
    kwargs = dict(spot=100, maturity=1.0, rate=0.03, scale=0.3)
    strikes = torch.tensor([90.0, 110.0], dtype=torch.float64)
    price = pricer.prices(strikes, theta=theta, **kwargs).sum()
    price.backward()
    eps = 1e-5
    finite = (
        pricer.prices(strikes, theta=theta.detach() + eps, **kwargs).sum()
        - pricer.prices(strikes, theta=theta.detach() - eps, **kwargs).sum()
    ) / (2 * eps)
    np.testing.assert_allclose(theta.grad.detach().numpy(), finite.numpy(), rtol=1e-5, atol=1e-5)


def test_batched_clifford_generator_verification():
    from openqml.interop import CircuitEquivalenceChecker

    a = Circuit(128).cx(0, 127).cz(0, 127).cx(0, 127)
    b = Circuit(128).z(0).cz(0, 127)
    result = CircuitEquivalenceChecker.check_approximate_equivalence(a, b, tolerance=0)
    if result.status != "accepted" or result.upper_infidelity != 0:
        pytest.fail(f"Incorrect packed Clifford verification: {result}")
    result = verify_approximate(Circuit(128).x(127), Circuit(128), tolerance=0.01)
    if result.status != "rejected" or result.lower_infidelity != 1:
        pytest.fail("Clifford sign-flip detection failed.")


def test_abstract_ibm_basis_and_custom_rules():
    router = UnifiedSimRouter(RouterConfig(max_memory_mb=256))
    ibm_basis = {"rz": 1, "sx": 1, "x": 1, "cx": 10}
    report = router.preflight_abstract(
        4, {"h": 2, "iswap": 1, "cswap": 1, "cp": 1}, target_costs=ibm_basis
    )
    if set(report.gate_counts) - set(ibm_basis):
        pytest.fail(f"Decomposed outside IBM basis: {report.gate_counts}")
    custom = router.preflight_abstract(
        4,
        {"my_block": 3},
        target_costs={"my_native": 2},
        rules={"my_block": (("my_native", "my_native"),)},
        merge_default_rules=False,
        memory_copies=1,
    )
    if custom.weighted_cost != 12 or dict(custom.gate_counts) != {"my_native": 6}:
        pytest.fail(f"Custom rules failed: {custom}")


def test_pauli_verify_wire_map_bindings_and_custom_generators():
    from openqml.ir.parameters import Parameter

    theta = Parameter("theta")
    orig = Circuit(4).h(0).cx(0, 1).rz(theta, 1)
    # Physical routing: logical 0->2, 1->0, 2->1, 3->3
    routed = Circuit(4).h(2).cx(2, 0).rz(theta, 0)
    ok = verify_approximate(
        orig, routed, tolerance=1e-9, bindings={"theta": 0.4}, wire_map={0: 2, 1: 0, 2: 1, 3: 3}
    )
    if ok.status != "accepted" or ok.upper_infidelity > 1e-9:
        pytest.fail(f"Routed + bound verification failed: {ok}")

    perturbed = Circuit(4).h(2).cx(2, 0).rz(0.45, 0)
    rej = verify_approximate(
        orig,
        perturbed,
        tolerance=1e-6,
        bindings={"theta": 0.4},
        wire_map=[2, 0, 1, 3],
        generators=[(1, "X")],
    )
    if rej.status != "rejected" or rej.checked_generators != 1:
        pytest.fail(f"Targeted generator rejection failed: {rej}")


def test_native_verification_batches_preserve_generator_order_and_work(monkeypatch):
    from openqml.sim import _rust

    if _rust.propagation_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    a, b = Circuit(512), Circuit(512)
    for q in range(24):
        wire = 11 * q
        a = a.ry(0.41, wire)
        b = b.ry(0.31, wire).ry(0.1, wire)
    # A change in the last generator must retain its index after batched work.
    b = b.rz(0.16, 11 * 23)
    options = {"tolerance": 1e-5, "max_terms": 32}
    native = verify_approximate(a, b, **options)
    capped = verify_approximate(a, b, max_work=100, **options)
    monkeypatch.setattr(_rust, "propagation_kernel", lambda: None)
    reference = verify_approximate(a, b, **options)
    assert native.status == reference.status == "rejected"
    assert native.checked_generators == reference.checked_generators == 47
    assert capped.status == "inconclusive"
    np.testing.assert_allclose(native.lower_infidelity, reference.lower_infidelity, atol=1e-13)


def test_quasistatic_k_local_triggers_explicit_virtual_and_custom_evaluator():
    # 3-qubit correlated ZZZ fluctuator with custom trigger predicate
    src3 = PauliFluctuator(
        (0, 1, 2),
        (("ZZZ", 0.2),),
        0.25,
        trigger=lambda op: op.name == "cx",
    )
    model = QuasistaticPauliModel([src3])
    c = Circuit(3).h(0).cx(0, 1).cx(1, 2)
    rho = model.density(c)
    np.testing.assert_allclose(np.trace(rho), 1.0, atol=1e-12)
    if np.linalg.eigvalsh(rho).min() < -1e-12:
        pytest.fail("3-qubit fluctuator density is not positive.")

    # any_wire crosstalk trigger + explicit virtual_indices surviving circuit copy
    xtalk = PauliFluctuator((0, 1), (("XZ", 0.1),), 0.2, trigger="any_wire")
    m2 = QuasistaticPauliModel([xtalk])
    base = Circuit(2).z(0)
    corrected, weight, virtual = m2.sample_pec(base, seed=3, return_virtual_indices=True)
    rebuilt = Circuit(corrected.num_qubits, operations=corrected.operations)
    rho_implicit = m2.density(corrected)
    rho_explicit = m2.density(rebuilt, virtual_indices=virtual)
    np.testing.assert_allclose(rho_implicit, rho_explicit, atol=1e-12)

    # Pluggable evaluator decoupled from dense density readout
    source = PauliFluctuator((0,), (("X", 0.2),), 0.2)
    m_eval = QuasistaticPauliModel([source])
    c1 = Circuit(1).z(0).z(0)
    calls = 0

    def custom_eval(circ):
        nonlocal calls
        calls += 1
        r = m_eval.density(circ)
        return float((r[0, 0] - r[1, 1]).real)

    res = m_eval.mitigate_expectation(c1, samples=512, seed=11, evaluator=custom_eval)
    if calls != 513 or abs(res.value - 1.0) > 5 * res.std_error:
        pytest.fail(f"Custom evaluator PEC failed: {res}, calls={calls}")


def test_quantum_walk_custom_coin_wavepacket_payoff_and_multistart():
    pricer = QuantumWalkPricer(16)
    # Custom Gaussian initial wavepacket (full 2n+1 support)
    grid = np.arange(-16, 17, dtype=float)
    gauss = np.exp(-0.25 * grid**2)
    x_full, p_full = pricer.distribution(0.6, initial_state=gauss)
    if len(x_full) != 65:
        pytest.fail(f"Expected expanded support length 65, got {len(x_full)}")
    np.testing.assert_allclose(p_full.sum(), 1.0, atol=1e-12)

    # Time-dependent 2x2 unitary coin
    def td_coin(step):
        ang = 0.4 + 0.02 * step
        return np.array([[math.cos(ang), math.sin(ang)], [math.sin(ang), -math.cos(ang)]])

    _, p_td = pricer.distribution(0.4, coin=td_coin)
    np.testing.assert_allclose(p_td.sum(), 1.0, atol=1e-12)

    # Custom straddle payoff equals call + put
    strikes = np.array([90.0, 100.0, 110.0])
    args = dict(spot=100, maturity=1.0, rate=0.03, scale=0.3, theta=0.7)
    call = pricer.prices(strikes, option="call", **args)
    put = pricer.prices(strikes, option="put", **args)
    straddle = pricer.prices(strikes, payoff=lambda s, k: np.abs(s - k), **args)
    np.testing.assert_allclose(straddle, call + put, atol=1e-11)

    # Multi-start calibration with fit_eta=True and custom bounds
    k_cal = np.linspace(80, 125, 10)
    obs = pricer.prices(k_cal, spot=100, maturity=1.0, rate=0.03, scale=0.35, theta=0.65, eta=0.3)
    fit = pricer.calibrate(
        k_cal,
        obs,
        spot=100,
        maturity=1.0,
        rate=0.03,
        fit_eta=True,
        n_starts=3,
        seed=7,
        max_evaluations=300,
    )
    if fit.rmse > 1e-3:
        pytest.fail(f"Multi-start fit_eta calibration failed: {fit}")
