"""Independent financial optimization, accounting and native-training contracts."""

import itertools

import numpy as np
import pytest

import openqml as q
from openqml import finance as f
from tests._comparison import arrays_close, arrays_equal


@pytest.mark.parametrize("shape", [(), (2, 0)])
def test_quantile_loss_requires_a_nonempty_asset_axis(shape):
    with pytest.raises(q.ValidationError, match="assets"):
        f.quantile_loss(np.zeros(shape + (2,)), np.zeros(shape), (0.25, 0.75))


def test_fixed_cardinality_exact_matches_exhaustive_cost_and_tie_order():
    rng = np.random.default_rng(93)
    n = 8
    raw = rng.integers(-3, 4, (n, n))
    for matrix in (raw + raw.T, np.zeros_like(raw)):
        for k in range(n + 1):
            problem = f.CardinalityProblem(matrix, np.zeros(n), k, offset=0.17)
            vectors = (
                np.isin(np.arange(n), picked).astype(int)
                for picked in itertools.combinations(range(n), k)
            )
            expected = min(vectors, key=lambda x: float(x @ matrix @ x))
            result = problem.exact()
            if not arrays_equal(result.selection, expected):
                pytest.fail("Numerical results differ.")
            if result.cost != pytest.approx(float(expected @ matrix @ expected) + 0.17):
                pytest.fail("Unexpected result.")
    # A mandatory omission can dominate the complement scores in float64.
    wide_scale = f.CardinalityProblem(np.zeros((5, 5)), [0, 4, 2, 1, 1e17], 3)
    if not arrays_equal(wide_scale.exact().selection, [1, 0, 1, 1, 0]):
        pytest.fail("Numerical results differ.")


def test_portfolio_decision_checks_exact_local_and_external_incumbents(monkeypatch):
    matrix = np.zeros((4, 4))
    matrix[2, 3] = matrix[3, 2] = -2
    plan = f.CardinalityProblem(matrix, [-0.5, -0.5, 0, 0], 2).qaoa()
    weights = plan.initial_parameters()
    from openqml.sim import dense

    def forbidden(*args, **kwargs):
        pytest.fail("exact route submitted a circuit")

    monkeypatch.setattr(dense, "sample", forbidden)
    optimum = plan.solve(weights)
    if (optimum.source, optimum.cost, optimum.feasible_shots) != ("classical_exact", -4, 0):
        pytest.fail("Unexpected result.")
    for counts, incumbent, margin, source, cost in (
        ({"0011": 3, "0000": 2}, None, 0, "sampled", -4),
        ({"0011": 3, "0000": 2}, None, 3, "classical_local", -1),
        ({"1100": 5}, [0, 0, 1, 1], 0, "classical_local", -4),
        ({"0000": 5}, None, 0, "classical_local", -1),
    ):
        monkeypatch.setattr(
            dense, "sample", lambda *args, sample_counts=counts, **kwargs: sample_counts
        )
        decision = plan.solve(
            weights, shots=5, max_exact_states=0, classical_selection=incumbent, min_gain=margin
        )
        if not (decision.source == source and decision.cost == cost <= decision.classical_cost):
            pytest.fail("Unexpected result.")
        if decision.invalid_shots != counts.get("0000", 0):
            pytest.fail("Unexpected result.")
        if decision.feasible_shots + decision.invalid_shots != 5:
            pytest.fail("Unexpected result.")


def test_weighted_covariance_fractional_cvar_and_zero_mass_reference():
    samples = np.array([[-0.1, 0.2], [0.03, -0.04], [0.07, 0.01], [-0.02, -0.01]])
    p = np.array([0, 0.1, 0.2, 0.7])
    risk = f.factor_risk(samples, p, shrinkage=0.2, variance_floor=1e-6)
    mean = p @ samples
    delta = samples - mean
    covariance = (
        0.8 * delta.T @ np.diag(p) @ delta + 0.2 * np.diag(p @ (delta**2)) + np.eye(2) * 1e-6
    )
    if not arrays_close(risk.mean, mean, atol=1e-15):
        pytest.fail("Numerical results differ.")
    if not arrays_close(f.dense_covariance(risk), covariance, atol=1e-15):
        pytest.fail("Numerical results differ.")
    w = np.array([0.3, 0.7])
    if not arrays_close(f.covariance_matvec(risk, w), covariance @ w, atol=1e-15):
        pytest.fail("Numerical results differ.")
    if not arrays_close(f.portfolio_variance(w, risk), w @ covariance @ w, atol=1e-15):
        pytest.fail("Numerical results differ.")
    losses = np.array([10.0, 4.0, 2.0, -1.0])
    if f.expected_shortfall(losses, probabilities=p, confidence=0.75) != pytest.approx(2.8):
        pytest.fail("Unexpected result.")
    if f.expected_shortfall(losses, probabilities=p, confidence=0) != pytest.approx(p @ losses):
        pytest.fail("Unexpected result.")
    empirical = f.expected_shortfall(-samples @ w, probabilities=p, confidence=0.8)
    if not (
        f.wasserstein_cvar(w, samples, probabilities=p, confidence=0.8, radius=0.01)
        == pytest.approx(empirical + 0.05 * np.linalg.norm(w))
    ):
        pytest.fail("Unexpected result.")


def test_zero_mass_outlier_does_not_erase_shrunk_variance():
    atoms = np.array([[-0.125], [0.125], [1e200]])
    risk = f.factor_risk(atoms, [0.5, 0.5, 0], shrinkage=0.5, variance_floor=0)
    if risk.diagonal[0] != 0.5 * 0.125**2:
        pytest.fail("An inactive scenario changed the estimated variance.")


@pytest.mark.parametrize("n", [1, 2, 7, 20])
def test_sorted_cost_prox_matches_independent_convex_solver(n):
    scipy = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(41 + n)
    for _ in range(3):
        v, previous = rng.normal(size=n), rng.dirichlet(np.ones(n))
        caps = np.full(n, min(1.0, 2 / n))
        fees = rng.uniform(0, 0.1, n)
        w = f.cost_aware_projection(v, previous=previous, caps=caps, penalty=fees)

        def objective(x, v=v, fees=fees, previous=previous):
            return 0.5 * np.sum((x - v) ** 2) + fees @ abs(x - previous)

        reference = scipy.minimize(
            objective,
            np.ones(n) / n,
            bounds=[(0, c) for c in caps],
            constraints=[dict(type="eq", fun=lambda x: x.sum() - 1)],
            method="SLSQP",
            options=dict(ftol=1e-12, maxiter=1000),
        )
        if not (abs(w.sum() - 1) < 2e-11):
            pytest.fail("Unexpected result.")
        if not (np.all(w >= 0) and np.all(w <= caps)):
            pytest.fail("Unexpected result.")
        if not (objective(w) <= reference.fun + 2e-8):
            pytest.fail("Unexpected result.")
    # A fully saturated face creates a flat multiplier interval.
    if not arrays_close(
        f.cost_aware_projection(np.arange(n, dtype=float), caps=1 / n), np.ones(n) / n
    ):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(f.cost_aware_projection(np.ones(n), budget=0), np.zeros(n)):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("fees", [0, 0.0003, 0.1])
def test_factor_allocation_matches_independent_objective_and_kkt(fees):
    scipy = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(71)
    risk = f.factor_risk(rng.normal(size=(18, 6)) * 0.04)
    mean, previous = rng.normal(size=6) * 0.003, rng.dirichlet(np.ones(6))
    plan = f.AllocationPlan()
    result = plan.solve(mean, risk, previous=previous, caps=0.5, fees=fees)
    covariance = f.dense_covariance(risk)

    def objective(w):
        return (
            0.5 * w @ covariance @ w
            - mean @ w
            + 0.5 * plan.ridge * (w @ w)
            + 0.5 * plan.turnover * np.sum((w - previous) ** 2)
            + fees * sum(abs(w - previous))
        )

    reference = scipy.minimize(
        objective,
        np.ones(6) / 6,
        bounds=[(0, 0.5)] * 6,
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)],
        method="SLSQP",
        options=dict(ftol=1e-13, maxiter=2000),
    )
    if not (result.converged and result.residual < plan.tolerance):
        pytest.fail("Unexpected result.")
    if not (float(result.objective) <= reference.fun + 5e-8):
        pytest.fail("Unexpected result.")
    if float(result.objective) != pytest.approx(objective(result.weights), abs=1e-13):
        pytest.fail("Unexpected result.")
    if fees == 0.1:
        if not arrays_close(result.weights, previous, atol=1e-10):
            pytest.fail("Numerical results differ.")


def test_matrix_free_factor_path_scales_without_asset_kkt(monkeypatch):
    rng = np.random.default_rng(8)
    risk = f.factor_risk(rng.normal(size=(6, 512)) * 0.01)
    real_eigen = np.linalg.eigvalsh
    real_solve = np.linalg.solve

    def eigen(matrix, *args, **kwargs):
        if not (matrix.shape[-1] <= 6):
            pytest.fail("Unexpected result.")
        return real_eigen(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "eigvalsh", eigen)

    def factor_solve(matrix, *args, **kwargs):
        if not (matrix.shape[-1] <= 6):
            pytest.fail("Dense asset solve used")
        return real_solve(matrix, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "solve", factor_solve)
    plan = f.AllocationPlan(turnover=0.2)
    output = plan.solve(rng.normal(size=512) * 0.0001, risk, previous=np.ones(512) / 512, caps=0.01)
    if not (output.converged and abs(sum(output.weights) - 1) < 1e-9):
        pytest.fail("Unexpected result.")
    if plan.resource_profile(512, 6)["solver"] != "factor_Woodbury_refinement":
        pytest.fail("Unexpected result.")


def test_implicit_allocation_derivatives_and_higher_derivatives(native_x64):
    torch, jax, jnp = native_x64
    rng = np.random.default_rng(31)
    samples = rng.normal(size=(15, 5)) * 0.05
    risk = f.factor_risk(samples)
    mean, previous = rng.normal(size=5) * 0.001, np.ones(5) / 5
    plan = f.AllocationPlan()
    mean_t = torch.tensor(mean, requires_grad=True)
    tw = plan.solve(mean_t, risk, previous=previous, caps=0.5, fees=0.0001).weights
    grad = torch.autograd.grad(tw.square().sum(), mean_t, create_graph=True)[0]
    hessian_direction = torch.autograd.grad(grad.sum(), mean_t)[0]

    def function(mu):
        return jnp.sum(plan.solve(mu, risk, previous=previous, caps=0.5, fees=0.0001).weights ** 2)

    jgrad = jax.jit(jax.grad(function))(jnp.asarray(mean))
    jh = jax.jit(jax.grad(lambda mu: jnp.sum(jax.grad(function)(mu))))(jnp.asarray(mean))
    if not arrays_close(grad.detach(), jgrad, atol=2e-8):
        pytest.fail("Numerical results differ.")
    if not arrays_close(hessian_direction, jh, atol=2e-7):
        pytest.fail("Numerical results differ.")
    step = 1e-7
    finite = np.array(
        [
            (
                function(jnp.asarray(mean + np.eye(5)[i] * step))
                - function(jnp.asarray(mean - np.eye(5)[i] * step))
            )
            / (2 * step)
            for i in range(5)
        ]
    )
    if not arrays_close(finite, jgrad, atol=1e-5):
        pytest.fail("Numerical results differ.")
    direction = rng.normal(size=5)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(torch.tensor(mean), torch.tensor(direction))
        dual_weights = plan.solve(dual, risk, previous=previous, caps=0.5, fees=0.0001).weights
        tangent = torch.autograd.forward_ad.unpack_dual(dual_weights).tangent
    _, expected_tangent = jax.jvp(
        lambda mu: plan.solve(mu, risk, previous=previous, caps=0.5, fees=0.0001).weights,
        (jnp.asarray(mean),),
        (jnp.asarray(direction),),
    )
    if not arrays_close(tangent, expected_tangent, atol=2e-8):
        pytest.fail("Numerical results differ.")
    rr = f.factor_risk(np.broadcast_to(samples, (2, 15, 5)).copy())
    batched = jax.jit(lambda mu: plan.solve(mu, rr, previous=previous, caps=0.5, fees=0.0001))(
        jnp.asarray(np.broadcast_to(mean, (2, 5)))
    )
    if not arrays_close(batched.weights, np.broadcast_to(tw.detach(), (2, 5)), atol=2e-10):
        pytest.fail("Numerical results differ.")


def test_zero_probability_factor_gradients_are_finite_and_correct(native_x64):
    torch, jax, jnp = native_x64
    atoms = np.random.default_rng(4).normal(size=(4, 3)) * 0.01
    probabilities = np.array([0.0, 0.2, 0.3, 0.5])
    plan = f.AllocationPlan(turnover=0.5)

    def tf(p):
        risk = f.factor_risk(torch.tensor(atoms), p)
        return plan.solve(risk.mean, risk, previous=np.ones(3) / 3).weights.square().sum()

    tp = torch.tensor(probabilities, requires_grad=True)
    tg = torch.autograd.grad(tf(tp), tp)[0]

    def jf(p):
        risk = f.factor_risk(jnp.asarray(atoms), p)
        return jnp.sum(plan.solve(risk.mean, risk, previous=np.ones(3) / 3).weights ** 2)

    jg = jax.grad(jf)(jnp.asarray(probabilities))
    if not (np.isfinite(jg).all()):
        pytest.fail("Unexpected result.")
    if not arrays_close(tg, jg, atol=1e-10):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("lag", [1, 3])
def test_self_financing_accounting_independent_reference_and_streaming(lag):
    brentq = pytest.importorskip("scipy.optimize").brentq

    rng = np.random.default_rng(82)
    returns = rng.normal(size=(9, 3)) * 0.03
    decisions = rng.dirichlet(np.ones(4), size=9)[:, :3]
    initial = np.array([0.2, 0.3, 0.1])
    book = f.SelfFinancingPlan(fees=(0.001, 0.002, 0.003), impact=0.02, execution_lag=lag)
    actual = book.rollout(returns, decisions, initial_weights=initial)
    positions, cash, wealth, costs = initial.copy(), 0.4, [], []
    for t in range(len(returns)):
        capital = sum(positions) + cash
        if t >= lag:
            target = decisions[t - lag]

            def equation(value, target=target, positions=positions, capital=capital):
                trade = value * target - positions
                return (
                    value
                    + np.sum(np.asarray(book.fees) * abs(trade) + 0.02 * trade**2 / capital)
                    - capital
                )

            value = brentq(equation, 0, capital, xtol=1e-14)
            trade = value * target - positions
            cost = np.sum(np.asarray(book.fees) * abs(trade) + 0.02 * trade**2 / capital)
            if not arrays_close(capital, value + cost, atol=2e-13):
                pytest.fail("Numerical results differ.")
            positions, cash = value * target, value * (1 - sum(target))
        else:
            cost = 0
        positions *= 1 + returns[t]
        wealth.append(sum(positions) + cash)
        costs.append(cost)
    if not arrays_close(actual.wealth, wealth, atol=3e-13):
        pytest.fail("Numerical results differ.")
    if not arrays_close(actual.costs, costs, atol=3e-13):
        pytest.fail("Numerical results differ.")
    left = book.rollout(returns[:4], decisions[:4], initial_weights=initial)
    right = book.rollout(returns[4:], decisions[4:], state=left.state)
    if not arrays_equal(actual.wealth, np.r_[left.wealth, right.wealth]):
        pytest.fail("Numerical results differ.")
    changed = decisions.copy()
    changed[-1] = [0.1, 0.1, 0.1]
    if not arrays_equal(
        book.rollout(returns, changed, initial_weights=initial).wealth, actual.wealth
    ):
        pytest.fail("Numerical results differ.")


def test_self_financing_native_gradients_and_masked_chunk_boundaries(native_x64):
    torch, jax, jnp = native_x64
    rng = np.random.default_rng(18)
    r = rng.normal(size=(2, 6, 3)) * 0.02
    w = rng.dirichlet(np.ones(4), size=(2, 6))[:, :, :3]
    mask = np.ones((2, 6), bool)
    mask[0, 2] = False
    book = f.SelfFinancingPlan(impact=0.03, execution_lag=2)
    tw = torch.tensor(w, requires_grad=True)
    result = book.rollout(torch.tensor(r), tw, mask=mask)
    gradient = torch.autograd.grad(result.wealth.sum(), tw)[0]

    def function(weights):
        return jnp.sum(book.rollout(jnp.asarray(r), weights, mask=mask).wealth)

    if not arrays_close(gradient, jax.jit(jax.grad(function))(jnp.asarray(w)), atol=2e-11):
        pytest.fail("Numerical results differ.")
    left = book.rollout(torch.tensor(r[:, :3]), tw[:, :3], mask=mask[:, :3])
    right = book.rollout(torch.tensor(r[:, 3:]), tw[:, 3:], state=left.state, mask=mask[:, 3:])
    full = torch.cat((left.wealth, right.wealth), dim=-1)
    if not arrays_close(full.detach(), result.wealth.detach(), atol=1e-14):
        pytest.fail("Numerical results differ.")
    chunk_gradient = torch.autograd.grad(full.sum(), tw)[0]
    if not arrays_close(chunk_gradient, gradient, atol=2e-13):
        pytest.fail("Numerical results differ.")


def test_bankruptcy_is_absorbing_and_trading_masks_do_not_advance_lag():
    book = f.SelfFinancingPlan(fees=0)
    r = np.array([[0.0], [-1.0], [2.0], [3.0]])
    result = book.rollout(r, np.ones_like(r))
    if not arrays_equal(result.wealth, [1, 0, 0, 0]):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(result.returns, [0, -1, 0, 0]):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(result.turnover, [0, 1, 0, 0]):
        pytest.fail("Numerical results differ.")
    r = np.array([[np.nan], [0.1], [0.2]])
    w = np.array([[np.nan], [1.0], [1.0]])
    result = book.rollout(r, w, mask=np.array([False, True, True]))
    if not arrays_close(result.wealth, [1, 1, 1.2], atol=1e-14):
        pytest.fail("Numerical results differ.")


def test_purging_uses_label_endpoints_and_never_future_training():
    times = np.arange(24)
    ends = times + 3
    folds = list(f.PurgedWalkForward(8, 4, gap=1, expanding=False).split(times, ends))
    if len(folds) != 3:
        pytest.fail("Unexpected result.")
    for fold in folds:
        if not (len(fold.train) == 6 and len(fold.purged) == 2):
            pytest.fail("Unexpected result.")
        if not (np.all(ends[fold.train] < times[fold.test[0]])):
            pytest.fail("Unexpected result.")
        if not (fold.train[-1] < fold.test[0] and not set(fold.train) & set(fold.test)):
            pytest.fail("Unexpected result.")
    date = np.datetime64("2020-01-01") + times.astype("timedelta64[D]")
    if len(list(f.PurgedWalkForward(8, 4).split(date, date + np.timedelta64(3, "D")))) != 4:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("cd", ["none", "local", "full"])
def test_quantum_cardinality_and_financial_hamiltonian_against_full_basis(cd):
    rng = np.random.default_rng(90)
    factor = rng.normal(size=(4, 4)) * 0.02
    covariance = factor.T @ factor
    mean, previous = rng.normal(size=4) * 0.01, rng.dirichlet(np.ones(4))
    selection = f.PortfolioSelection(
        mean, covariance, 2, previous=previous, fees=0.002, turnover=0.01, ridge=0.001
    )
    problem = selection.problem
    plan = problem.qaoa(depth=2, counterdiabatic=cd)
    theta = rng.normal(size=len(plan.to_spec().weight_parameters))
    state = q.statevector(plan.bound(theta))
    if not (
        sum(abs(amplitude) ** 2 for i, amplitude in enumerate(state) if i.bit_count() != 2) < 1e-24
    ):
        pytest.fail("Unexpected result.")
    expected = 0
    for integer in range(16):
        bits = np.array([int(q) for q in format(integer, "04b")])
        w = bits / 2
        economic = 0.5 * w @ covariance @ w - mean @ w + 0.5 * 0.001 * (w @ w)
        economic += 0.5 * 0.01 * np.sum((w - previous) ** 2) + 0.002 * sum(abs(w - previous))
        if problem.cost(bits, require_feasible=False) != pytest.approx(economic, abs=1e-14):
            pytest.fail("Unexpected result.")
        diagonal_energy = sum(
            ob.coefficient * (-1) ** sum(bits[j] for j, axis in enumerate(ob.paulis) if axis == "Z")
            for ob in plan.to_spec().observables[0].terms
        )
        if diagonal_energy != pytest.approx(economic, abs=1e-14):
            pytest.fail("Unexpected result.")
        expected += abs(state[integer]) ** 2 * economic
    if plan.expectation(theta) != pytest.approx(expected, abs=2e-14):
        pytest.fail("Unexpected result.")
    sampled = plan.sample(theta, shots=256, backend="numpy", seed=3)
    if not (sampled.invalid_shots == 0 and sampled.feasible_shots == 256):
        pytest.fail("Unexpected result.")


def test_conditional_quantum_blocks_keep_global_cross_cost_and_cardinality():
    rng = np.random.default_rng(23)
    m = rng.normal(size=(7, 7))
    m = (m + m.T) / 2
    problem = f.CardinalityProblem(m, rng.normal(size=7), 3, 0.1)
    fixed = np.array([1, 0, 1, 0, 0, 1, 0])
    indices = (0, 1, 3, 6)
    child = problem.condition(indices, fixed)
    for chosen in itertools.combinations(range(4), child.cardinality):
        bits = np.zeros(4, int)
        bits[list(chosen)] = 1
        global_bits = problem.merge(indices, bits, fixed)
        if child.cost(bits) != pytest.approx(problem.cost(global_bits), abs=3e-14):
            pytest.fail("Unexpected result.")
    optimum = problem.exact()
    greedy = problem.refine(fixed)
    if not (optimum.cost <= greedy.cost + 1e-14 <= problem.cost(fixed) + 1e-14):
        pytest.fail("Unexpected result.")
    all_free = problem.condition(range(7), fixed)
    if all_free.offset != problem.offset:
        pytest.fail("Unexpected result.")
    sampled = problem.qaoa().decode_counts({"1110000": 4, "1111000": 3})
    if not (sampled.feasible_shots == 4 and sampled.invalid_shots == 3):
        pytest.fail("Unexpected result.")


def test_quantum_portfolio_native_autodiff_and_existing_layer_transform(native_x64):
    torch, jax, jnp = native_x64
    rng = np.random.default_rng(5)
    a = rng.normal(size=(4, 4)) * 0.02
    plan = f.PortfolioSelection(rng.normal(size=4) * 0.01, a.T @ a, 2).problem.qaoa(
        depth=2, counterdiabatic="full"
    )
    theta = plan.initial_parameters() + rng.normal(size=len(plan.initial_parameters())) * 0.2
    tw = torch.tensor(theta, requires_grad=True)
    value = plan.expectation(tw)
    grad = torch.autograd.grad(value, tw)[0]
    jgrad = jax.jit(jax.grad(lambda w: plan.expectation(w)))(jnp.asarray(theta))
    if not arrays_close(grad, jgrad, atol=2e-11):
        pytest.fail("Numerical results differ.")
    layer = q.torch.QuantumLayer.from_spec(plan.to_spec(), backend="torch", dtype=torch.float64)
    if not arrays_close(
        layer.functional(tw, torch.empty(0, dtype=torch.float64)).detach(),
        [float(value.detach())],
        atol=2e-13,
    ):
        pytest.fail("Numerical results differ.")
    initial = float(value.detach())
    optimizer = torch.optim.Adam([tw], lr=0.08)
    achieved = initial
    for _ in range(10):
        optimizer.zero_grad()
        loss = plan.expectation(tw)
        achieved = min(achieved, float(loss.detach()))
        loss.backward()
        optimizer.step()
    if not (achieved < initial - 1e-7):
        pytest.fail("Unexpected result.")


def test_full_counterdiabatic_generator_matches_independent_dense_commutator():
    from openqml.simulator import _evolve_unitary, _TensorOps

    rng = np.random.default_rng(45)
    matrix = rng.normal(size=(4, 4))
    matrix = (matrix + matrix.T) * 0.01
    problem = f.CardinalityProblem(matrix, rng.normal(size=4) * 0.01, 2)
    plan = problem.qaoa(depth=1, counterdiabatic="full", initial_mixing=0)
    if not (any(k is not None for _, _, k, _ in plan._cd_pairs)):
        pytest.fail("Unexpected result.")
    identity = np.eye(2)
    paulis = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]])}

    def word(sites):
        value = np.array([[1]], complex)
        for j in range(4):
            value = np.kron(value, paulis[sites[j]] if j in sites else identity)
        return value

    mixer = sum(
        (word({i: "X", j: "X"}) + word({i: "Y", j: "Y"})) * 0.5
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))
    )
    energies = [
        problem.cost(np.array(list(map(int, format(i, "04b")))), require_feasible=False)
        for i in range(16)
    ]
    cost = np.diag(energies) / plan.energy_scale
    expected = 1j * (mixer @ cost - cost @ mixer)
    zero = np.zeros(len(plan.to_spec().weight_parameters))
    index = plan.to_spec().weight_parameters.index("cd_0")

    def unitary(weights):
        c = plan.bound(weights)
        return _evolve_unitary(np.eye(16, dtype=complex), c.operations, {}, 4, _TensorOps(), None).T

    epsilon = 1e-6
    direction = np.eye(len(zero))[index] * epsilon
    derivative = (unitary(zero + direction) - unitary(zero - direction)) / (2 * epsilon)
    if not arrays_close(derivative @ unitary(zero).conj().T, -1j * expected, atol=2e-9):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_forecast_decision_loss_differentiates_funded_realized_returns(backend):
    native = pytest.importorskip(backend)
    xp = native if backend == "torch" else native.numpy
    plan = f.MarketForecastPlan(2, 2, quantiles=(0.25, 0.5, 0.75), return_scale=1)
    allocation = f.AllocationPlan(ridge=0.1, max_iterations=32, cg_iterations=12)
    trading = f.SelfFinancingPlan(fees=0.005, impact=0.06)
    values = xp.asarray([[0.03, 0.12, -0.3, 0.02, -0.25, 0.1]])
    targets = xp.asarray([[0.09, -0.03]])
    risk = f.FactorRisk(
        xp.zeros(2),
        xp.asarray([[0.01, 0.008], [-0.02, 0.01], [0.009, -0.004]]),
        xp.asarray([0.3, 0.3, 0.4]),
        xp.asarray([0.3, 0.25]),
    )

    def loss(raw):
        return plan.allocation_loss(
            raw,
            targets,
            risk,
            allocation=allocation,
            trading=trading,
            previous=(0.2, 0.2),
            budget=0.8,
            calibration_weight=0.2,
            decision_weight=1,
        ).sum()

    direction = xp.asarray([[0.3, 0.02, 0, -0.4, 0, -0.03]])
    if backend == "torch":
        values.requires_grad_()
        run = native.compile(loss, backend="eager", fullgraph=True)
        result = run(values)
        (gradient,) = native.autograd.grad(result, values)
        gradient = gradient.detach().numpy()
        values = values.detach()
    else:
        result, gradient = native.jit(native.value_and_grad(loss))(values)
    perturbed = (
        float(loss(values + direction * 0.002)) - float(loss(values - direction * 0.002))
    ) / 0.004
    if not (abs(perturbed) > 0.02):
        pytest.fail("Unexpected result.")
    if not arrays_close(np.sum(gradient * np.asarray(direction)), perturbed, rtol=2e-3):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("model", ["recurrent", "state-attention", "tensor"])
def test_market_forecasts_use_shared_quantum_tensor_program_and_native_gradients(model, native_x64):
    torch, jax, jnp = native_x64
    plan = f.MarketForecastPlan(
        3, 2, depth=1, hidden_features=4, model=model, projection_policy="tensor-train"
    )
    architecture = plan.architecture()
    p = architecture.initial_parameters(8)
    for n in p:
        if "gain_" in n:
            p[n][...] = 0.2
    x = np.random.default_rng(3).normal(size=(2, 3, 3))
    target = np.ones((2, 3, 2)) * 0.002
    tm = architecture.build("torch", backend="torch", dtype=torch.float64, device="cpu")
    with torch.no_grad():
        for n, v in tm.values.items():
            v.copy_(torch.tensor(p[n]))
    output = plan.decode(tm(torch.tensor(x)))
    if not (torch.all(output.quantiles[..., 1:] >= output.quantiles[..., :-1])):
        pytest.fail("Unexpected result.")
    loss = plan.loss(tm(torch.tensor(x)), torch.tensor(target)).sum()
    loss.backward()
    jp = jax.tree_util.tree_map(jnp.asarray, p)
    jm = architecture.build("jax", backend="jax")
    jy = plan.decode(jm(jp, jnp.asarray(x)))
    jg = jax.jit(
        jax.grad(
            lambda weights: jnp.sum(plan.loss(jm(weights, jnp.asarray(x)), jnp.asarray(target)))
        )
    )(jp)
    if not arrays_close(output.quantiles.detach(), jy.quantiles, atol=1e-11):
        pytest.fail("Numerical results differ.")
    for n, v in tm.values.items():
        if v.grad is None:
            pytest.fail("Unexpected result.")
        if not arrays_close(v.grad, jg[n], atol=1e-10):
            pytest.fail("Numerical results differ.")
    if not (any(projection is not None for projection in architecture.projections.values())):
        pytest.fail("Unexpected result.")


def test_born_joint_scenarios_factor_decisions_and_training_connect_end_to_end(
    native_x64, tmp_path
):
    torch, jax, jnp = native_x64
    atoms = np.array(
        [[-0.03, 0.01, 0.02], [0.04, -0.02, 0.03], [0.01, 0.03, -0.04], [-0.01, -0.01, -0.02]]
    )
    scenarios = f.ScenarioPlan(atoms)
    architecture = scenarios.architecture(2, depth=1, hidden_features=4)
    model = architecture.build("torch", backend="torch", dtype=torch.float64, device="cpu")
    # Keep this short optimization check independent of test ordering and the
    # framework's random initializer; a large Adam step can leave a good basin.
    with torch.no_grad():
        for name, value in architecture.initial_parameters(17, dtype="float64").items():
            model.values[name].copy_(torch.as_tensor(value, dtype=torch.float64))
    allocation = f.AllocationPlan(turnover=0.5)
    x = torch.ones((4, 3, 2), dtype=torch.float64) * 0.1
    target = torch.tensor(np.broadcast_to(atoms[1], (4, 3, 3)).copy())

    def loss(network, batch):
        probabilities = network(batch[0])
        risk = scenarios.risk(probabilities)
        weights = allocation.solve(risk.mean, risk, previous=np.ones(3) / 3, caps=0.7).weights
        return (
            scenarios.energy_score(probabilities, batch[1]) - 0.02 * (weights * batch[1]).sum(-1)
        ).mean()

    first = float(loss(model, (x, target)).detach())
    trainer = model.trainer(lr=0.003, microbatch_size=2)
    for _ in range(6):
        metrics = trainer.step((x, target), loss)
        if metrics["skipped"]:
            pytest.fail("Unexpected result.")
    if not (float(loss(model, (x, target)).detach()) < first):
        pytest.fail("Unexpected result.")
    path = tmp_path / "financial.pt"
    trainer.save(path)
    restored = architecture.build("torch", backend="torch", dtype=torch.float64, device="cpu")
    other = restored.trainer(lr=0.003, microbatch_size=2)
    other.load(path)
    trainer.step((x, target), loss)
    other.step((x, target), loss)
    for name in model.values:
        if not (torch.equal(model.values[name], restored.values[name])):
            pytest.fail("Unexpected result.")

    def jf(p):
        risk = scenarios.risk(p)
        weights = allocation.solve(risk.mean, risk, previous=np.ones(3) / 3).weights
        return scenarios.energy_score(p, jnp.asarray(atoms[1])) - 0.02 * jnp.sum(
            weights * jnp.asarray(atoms[1])
        )

    prob = np.array([0.1, 0.3, 0.4, 0.2])
    tp = torch.tensor(prob, requires_grad=True)
    risk = scenarios.risk(tp)
    weights = allocation.solve(risk.mean, risk, previous=np.ones(3) / 3).weights
    value = (
        scenarios.energy_score(tp, torch.tensor(atoms[1]))
        - 0.02 * (weights * torch.tensor(atoms[1])).sum()
    )
    if not arrays_close(
        torch.autograd.grad(value, tp)[0], jax.jit(jax.grad(jf))(jnp.asarray(prob)), atol=1e-10
    ):
        pytest.fail("Numerical results differ.")


def test_path_scenarios_and_proper_score_reference():
    rng = np.random.default_rng(10)
    paths = rng.normal(size=(4, 3, 2)) * 0.01
    plan = f.ScenarioPlan(paths)
    p = np.array([0.1, 0.2, 0.3, 0.4])
    target = paths[2]
    distance = np.linalg.norm(
        paths.reshape((4, -1))[:, None] - paths.reshape((4, -1))[None, :], axis=-1
    )
    reference = (
        p @ np.linalg.norm((paths - target).reshape((4, -1)), axis=-1) - 0.5 * p @ distance @ p
    )
    if plan.energy_score(p, target) != pytest.approx(reference, abs=1e-14):
        pytest.fail("Unexpected result.")
    if not arrays_close(plan.returns(), np.prod(1 + paths, axis=1) - 1):
        pytest.fail("Numerical results differ.")
    if not arrays_equal(plan.returns(step=1), paths[:, 1]):
        pytest.fail("Numerical results differ.")
    if not (
        plan.expected_payoff(p, np.array([1, 2, 3, 4]), discount=0.98)
        == pytest.approx(0.98 * p @ np.array([1, 2, 3, 4]))
    ):
        pytest.fail("Unexpected result.")


def test_close_atoms_rare_masses_and_single_asset_score_budget():
    for dims in (1, 2):
        points = np.broadcast_to((0.5 + np.arange(4) * 1e-9)[:, None], (4, dims))
        p = np.array([0.1, 0.2, 0.4, 0.3])
        distance = np.linalg.norm(points[:, None] - points, axis=-1)
        expected = p @ distance[:, 1] - 0.5 * p @ distance @ p
        if not arrays_close(f.ScenarioPlan(points).energy_score(p, points[1]), expected, atol=0):
            pytest.fail("Numerical results differ.")
    plan = f.ScenarioPlan([[1], [0]])
    if not arrays_close(plan.energy_score([1e-20, 1.0], [0]), 1e-40, atol=0):
        pytest.fail("Numerical results differ.")
    n = 4096
    plan = f.ScenarioPlan((np.arange(n) / n)[:, None], max_memory_mb=2)
    if plan.energy_score(np.ones(n), [0.5]) != pytest.approx((1 + 2 / n**2) / 12, abs=1e-14):
        pytest.fail("Unexpected result.")
    paths = np.array([[[1e-18], [2e-18]], [[-1.0], [1e300]]])
    if not arrays_close(f.ScenarioPlan(paths).returns()[:, 0], [3e-18, -1.0], atol=0):
        pytest.fail("Numerical results differ.")


def test_scalar_energy_score_batched_gradients_at_duplicate_atoms(native_x64):
    torch, jax, jnp = native_x64
    atoms = np.array([3.0, 1.0, 1.0, 2.0])
    plan = f.ScenarioPlan(atoms[:, None])
    p = np.array([[0.05, 0.3, 0, 0.65], [0.55, 0.15, 0.3, 0]])
    y = np.array([[1.0], [2.41]])
    distances = abs(atoms[:, None] - atoms)
    expected = abs(y - atoms) - p @ distances
    expected -= (expected * p).sum(axis=-1, keepdims=True)
    target_gradient = (p * np.sign(y - atoms)).sum(axis=-1, keepdims=True)
    tp, ty = (torch.tensor(v, requires_grad=True) for v in (p, y))
    tg = torch.autograd.grad(plan.energy_score(tp, ty).sum(), (tp, ty))
    jg = jax.jit(jax.grad(lambda a, b: plan.energy_score(a, b).sum(), argnums=(0, 1)))(
        jnp.asarray(p), jnp.asarray(y)
    )
    for grad, target in (tg, jg):
        if not arrays_close(grad, expected, atol=2e-14):
            pytest.fail("Numerical results differ.")
        if not arrays_close(target, target_gradient, atol=2e-14):
            pytest.fail("Numerical results differ.")


def test_financial_domain_failures_and_budget_admission():
    with pytest.raises(q.ValidationError):
        f.cost_aware_projection(np.ones(3), caps=0.2)
    with pytest.raises(q.ResourceError):
        f.AllocationPlan(max_memory_mb=0.001).resource_profile(1000, 20)
    with pytest.raises(q.ResourceError):
        f.AllocationPlan(max_work=1).resource_profile(20, 4)
    with pytest.raises(q.ValidationError):
        f.SelfFinancingPlan(fees=0.5, impact=0.3)
    with pytest.raises(q.ValidationError):
        f.SelfFinancingPlan().rollout(np.zeros((2, 2)), np.ones((2, 2)))
    with pytest.raises(q.ValidationError):
        f.PurgedWalkForward(4, 2).split(np.ones(8), np.ones(8)).__next__()
    with pytest.raises(q.ValidationError):
        f.ScenarioPlan(np.zeros((3, 2)))
    problem = f.CardinalityProblem(np.eye(8), np.zeros(8), 4)
    with pytest.raises(q.ResourceError):
        problem.exact(max_states=1)
    with pytest.raises(q.ResourceError):
        problem.qaoa(max_operations=2)
    with pytest.raises(q.ValidationError):
        problem.qaoa().decode_counts({"00000000": 1})


def test_masked_financial_targets_and_traced_domain_failures(native_x64):
    torch, jax, jnp = native_x64
    plan = f.MarketForecastPlan(2, 2)
    raw = torch.zeros((1, 2 * 5), dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[0.01, float("nan")]], dtype=torch.float64)
    loss = plan.loss(raw, target, mask=torch.tensor([[True, False]])).sum()
    loss.backward()
    if not (torch.isfinite(raw.grad).all()):
        pytest.fail("Unexpected result.")
    risk = f.factor_risk(np.eye(3) * 0.01)
    invalid = jax.jit(lambda mu: f.AllocationPlan().solve(mu, risk, caps=0.2).weights)(jnp.zeros(3))
    if not (np.isnan(invalid).all()):
        pytest.fail("Unexpected result.")


def test_cuda_financial_solver_value_and_gradient_match_cpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A physical CUDA GPU is required")
    risk = f.factor_risk(np.random.default_rng(4).normal(size=(12, 5)) * 0.01)
    mean = np.random.default_rng(5).normal(size=5) * 0.0001
    plan = f.AllocationPlan(turnover=0.1)
    outputs = []
    for device in ("cpu", "cuda"):
        mu = torch.tensor(mean, dtype=torch.float64, device=device, requires_grad=True)
        w = plan.solve(mu, risk, previous=np.ones(5) / 5, caps=0.5).weights
        gradient = torch.autograd.grad(w.square().sum(), mu)[0]
        if w.device.type != device:
            pytest.fail("Unexpected result.")
        outputs.append((w.detach().cpu().numpy(), gradient.cpu().numpy()))
    if not arrays_close(outputs[0][0], outputs[1][0], atol=1e-11):
        pytest.fail("Numerical results differ.")
    if not arrays_close(outputs[0][1], outputs[1][1], atol=1e-10):
        pytest.fail("Numerical results differ.")
