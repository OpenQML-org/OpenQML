"""Regression and high-qubit scaling tests for v0.76.12+ fixes."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ResourceError
from openqml.finance.quantum import CardinalityProblem, CardinalityQAOAPlan
from openqml.finance.quantum_risk import QuantumPortfolioCVaRDecomposer, QuantumTailRiskEstimator
from openqml.finance.rough_vol_iqae import IterativeQuantumAmplitudeEstimator
from openqml.ir.observables import SparseHamiltonian, SparsePauliString
from openqml.qml.dropin import QuantumLinear
from openqml.qml.reservoir import QuantumReservoirComputer
from openqml.sim import _cpu_kernels, _rust
from openqml.sim.pauli_prop import PauliPropagationPlan
from openqml.sim.router import EngineKind, RouterConfig, UnifiedSimRouter


def test_deep_shared_expression_dag_avoids_exponential_repr() -> None:
    """Depth-120 shared DAG must construct and canonicalize in O(depth) time."""
    t0 = time.perf_counter()
    a = oq.Parameter("a")
    b = oq.Parameter("b")
    val = a
    for _ in range(120):
        val = val * val
    assert (a + b) == (b + a)
    assert (a * b) == (b * a)
    assert (val + b) == (b + val)
    assert (time.perf_counter() - t0) < 0.5


@pytest.mark.parametrize("n_qubits", [65, 128, 256, 1024])
def test_pauli_prop_c99_mw_matches_python_fallback(n_qubits: int) -> None:
    """Wide unified C99 propagation must match the Python reference within 1e-12."""
    assert hasattr(_cpu_kernels, "pauli_prop_run")
    c = oq.Circuit(n_qubits)
    # Retain 65 active coordinates after compaction, then straddle the word boundary.
    for q in range(65):
        c = c.x(q).x(q)
    # Straddle the 63|64 word boundary and high qubits
    c = c.h(62).rx(0.37, 63).ry(0.51, 64).cx(63, 64).rzz(0.29, 62, 64)
    c = c.rxx(0.19, 63, 64).ryy(0.23, 62, n_qubits - 1).cz(0, n_qubits - 1)
    c = c.u(0.4, 0.2, 0.1, 64).swap(63, 64)

    obs = SparseHamiltonian(
        (
            SparsePauliString(n_qubits, ((63, "Z"), (64, "Z")), coefficient=0.7),
            SparsePauliString(n_qubits, ((64, "X"),), coefficient=0.3),
        )
    )
    plan_c99 = PauliPropagationPlan(c, obs, tau=1e-5, w_max=6, max_terms=10_000, backend="c99")
    assert plan_c99._c99_ready is True
    assert plan_c99._c99_run is _cpu_kernels.pauli_prop_run
    assert plan_c99._init_x_words.shape[1] > 1
    res_c99 = plan_c99.run()

    plan_py = PauliPropagationPlan(c, obs, tau=1e-5, w_max=6, max_terms=10_000, backend="python")
    res_py = plan_py.run()

    assert math.isclose(res_c99.expectation, res_py.expectation, abs_tol=1e-12)
    assert math.isclose(res_c99.eps_trunc_hs, res_py.eps_trunc_hs, abs_tol=1e-12)
    assert math.isclose(res_c99.eps_trunc_op, res_py.eps_trunc_op, abs_tol=1e-12)
    assert res_c99.final_terms == res_py.final_terms


def test_rust_pauli_propagation_applies_noise_and_certifies_truncation_across_words():
    if _rust.propagation_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    circuit = oq.Circuit(138)
    for q in range(67):
        circuit = circuit.x(q)
    theta = oq.Parameter("theta")
    circuit = circuit.ry(theta, 137).cx(137, 65).u(0.7, 0.4, -0.3, 65).iswap(65, 66)
    observable = SparseHamiltonian(
        (
            SparsePauliString(138, {0: "Z", 66: "Z", 137: "Z"}, 0.83),
            SparsePauliString(138, {137: "X", 65: "Y"}, -0.31),
        )
    )
    bindings = {"theta": 0.71}
    noise = 0.13
    exact = PauliPropagationPlan(
        circuit, observable, backend="python", tau=0, w_max=None, depolarizing_rate=noise
    ).run(bindings)
    native = PauliPropagationPlan(
        circuit, observable, backend="rust", tau=0, w_max=None, depolarizing_rate=noise
    ).run(bindings)
    np.testing.assert_allclose(native.expectation, exact.expectation, atol=1e-13)
    truncated = PauliPropagationPlan(
        circuit, observable, backend="rust", tau=0.04, w_max=3, max_terms=2, depolarizing_rate=noise
    ).run(bindings)
    assert truncated.final_terms <= 2
    assert truncated.truncated_terms > 0
    assert abs(truncated.expectation - exact.expectation) <= truncated.eps_trunc_op + 1e-14
    with pytest.raises(ResourceError, match="max_memory_mb"):
        PauliPropagationPlan(circuit, observable, backend="rust", max_memory_mb=0.001)


def test_pauli_prop_and_router_10000_qubits_sparse_observable() -> None:
    """10,000-qubit circuit with SparsePauliString routes directly without dense expansion."""
    n = 10_000
    c = oq.Circuit(n).ry(0.6, 0).cx(0, 9999).rz(0.3, 9999)
    obs = SparsePauliString(n, ((9999, "Z"),))
    plan = PauliPropagationPlan(c, obs)
    assert plan.active_wires == (0, 9999)
    assert plan._c99_ready is True
    assert plan._c99_run is _cpu_kernels.pauli_prop_run
    assert plan._init_x_words.shape[1] == 1
    res = plan.run()
    expected = math.cos(0.6)
    assert math.isclose(res.expectation, expected, abs_tol=1e-12)

    router = UnifiedSimRouter(RouterConfig(pp_max_2q_depth=12))
    rep = router.run(c, obs)
    assert rep.engine_used in (
        EngineKind.HEISENBERG_PAULI_PROP,
        EngineKind.MPS_TENSOR_TRAIN,
        EngineKind.FUSED_STATEVECTOR_C,
        EngineKind.EXTENDED_STABILIZER,
    )
    assert math.isclose(float(np.real(rep.value)), expected, abs_tol=1e-10)


def test_finance_high_qubit_iqae_and_risk_no_artificial_cap() -> None:
    """IQAE, TailRiskEstimator, and CVaRDecomposer work above 12-16 qubits without dense OOM."""
    # 64-qubit state_prep circuit for IQAE via MPS and Pauli propagation
    n = 64
    theta = 0.7
    prep = oq.Circuit(n).ry(theta, n - 1).cx(0, 1)
    iqae = IterativeQuantumAmplitudeEstimator(epsilon=0.05, alpha=0.05, shots_per_round=64, seed=7)
    res_mps = iqae.estimate(prep, backend="mps")
    res_pp = iqae.estimate(prep, backend="pauli_prop")
    true_p = math.sin(theta / 2.0) ** 2
    assert abs(res_mps.amplitude - true_p) < 0.06
    assert abs(res_pp.amplitude - true_p) < 0.06

    with pytest.raises(ResourceError):
        iqae.build_grover_circuit(prep, 1)

    # > 4096 bins (13-qubit distribution) in QuantumTailRiskEstimator
    losses = np.linspace(-2.0, 5.0, 5000)
    probs = np.exp(-0.5 * losses**2)
    est = QuantumTailRiskEstimator(epsilon=0.02, shots_per_round=64, seed=11, confidence_alpha=0.05)
    tr = est.estimate(losses, probs, alpha=0.95)
    assert math.isfinite(tr.var) and math.isfinite(tr.cvar)

    # 20-qubit QuantumPortfolioCVaRDecomposer without 2^20 dense bin allocation
    decomp = QuantumPortfolioCVaRDecomposer(
        num_qubits=20, epsilon=0.02, shots_per_round=64, seed=11, alpha=0.95, confidence_alpha=0.05
    )
    cov = np.array([[0.04, 0.01], [0.01, 0.09]], dtype=np.float64)
    cvar_res = decomp.decompose(np.array([0.6, 0.4]), np.array([0.05, 0.08]), cov)
    assert math.isfinite(cvar_res.cvar)
    assert cvar_res.cvar >= cvar_res.var - 1e-6


def test_finance_qaoa_20_assets_scalable_expectation() -> None:
    """20-asset CardinalityQAOAPlan runs on MPS/Pauli without dense 2^20 statevector."""
    n = 20
    rng = np.random.default_rng(42)
    returns = rng.uniform(0.02, 0.12, size=n)
    cov = np.eye(n) * 0.05
    prob = CardinalityProblem(matrix=cov, linear=-returns, cardinality=4)
    plan = CardinalityQAOAPlan(prob, depth=1)
    w = np.full(len(plan.spec.weight_parameters), 0.2, dtype=np.float64)
    val_mps = float(plan.expectation(w, backend="mps"))
    assert math.isfinite(val_mps)


def test_qml_dropin_and_reservoir_above_16_qubits() -> None:
    """Drop-in QuantumLinear (>16 hidden_dim) and QuantumReservoirComputer (24q) run on MPS."""
    layer = QuantumLinear(in_features=20, out_features=12, hidden_dim=20, n_layers=1, seed=3)
    x = np.linspace(-0.5, 0.5, 20, dtype=np.float64)
    y = layer(x)
    assert y.shape == (12,)
    assert np.all(np.isfinite(y))

    qrc = QuantumReservoirComputer(
        n_qubits=24,
        input_qubits=1,
        include_pair_corrs=False,
        trotter_steps=1,
        seed=5,
        coupling_strength=1.0,
        transverse_field=0.8,
        dt=0.5,
        leak_rate=0.3,
        ridge_alpha=0.001,
        max_bond_dimension=64,
    )
    assert qrc._scalable_mode is True
    series = np.sin(np.linspace(0.0, 2.0, 6, dtype=np.float64))
    qrc.fit(series, washout=1)
    forecast = qrc.predict_autoregressive(series[:3], horizon=2)
    assert forecast.predictions.shape[0] == 2
    assert np.all(np.isfinite(forecast.predictions))


def test_torch_quantum_layer_64_qubits_pauli_prop() -> None:
    """torch.QuantumLayer supports 64-qubit circuits via execution_method='pauli-prop'."""
    torch = pytest.importorskip("torch")
    x_p = oq.Parameter("x")
    w_p = oq.Parameter("w")
    c = oq.Circuit(64).ry(x_p, 0).rz(w_p, 0).cx(0, 63)
    obs = SparsePauliString(64, ((63, "Z"),))
    layer = oq.torch.QuantumLayer(
        c,
        input_parameters=("x",),
        weight_parameters=("w",),
        observables=(obs,),
        execution_method="pauli-prop",
    )
    out = layer(torch.tensor([0.5], dtype=torch.float64))
    assert out.shape == (1,)
    assert math.isclose(float(out.item()), math.cos(0.5), abs_tol=1e-6)


def test_no_hard_qubit_caps_governed_by_memory_budget() -> None:
    """All simulators and domain modules default to unbounded qubits governed by memory budget."""
    from openqml.compute.kernel import ComputePolicy, check_qubit_memory_budget, compute_context
    from openqml.finance.credit_risk import QuantumCreditRiskEstimator
    from openqml.finance.quantum_greeks import QuantumGreeksEstimator
    from openqml.ir.observables import Hamiltonian, PauliString
    from openqml.qml.equivariant import twirl_observable
    from openqml.sim.distributed_state import DistributedStateConfig
    from openqml.sim.hpc_batch import HPCBatchConfig
    from openqml.sim.multi_node import NodeTopologyConfig
    from openqml.sim.subspace_sim import SubspaceSimConfig

    # Default configs carry no arbitrary hardcoded qubit ceilings
    assert RouterConfig().sv_max_qubits is None
    assert HPCBatchConfig().max_qubits is None
    assert DistributedStateConfig().max_qubits is None
    assert NodeTopologyConfig().max_qubits is None
    assert SubspaceSimConfig().max_qubits is None

    # Previously hard-capped at <= 10 qubits; now works above 10q within memory budget
    greeks = QuantumGreeksEstimator(
        num_qubits=12, z_max=4.0, epsilon=0.008, confidence_alpha=0.05, shots_per_round=64
    )
    assert greeks.num_qubits == 12
    assert (
        QuantumCreditRiskEstimator(
            factor_qubits=7, z_max=3.0, epsilon=0.01, confidence_alpha=0.05, shots_per_round=32
        ).factor_qubits
        == 7
    )

    # Previously hard-capped at <= 8 qubits for S_n twirling; now works at 10q via unique orbit
    h10 = Hamiltonian((PauliString("Z" + "I" * 9, 1.0),))
    twirled = twirl_observable(h10, symmetry="sn")
    assert len(twirled.terms) == 10

    # Tight memory budget cleanly raises ResourceError instead of OOM
    with compute_context(policy=ComputePolicy(max_memory_mb=0.5)):
        with pytest.raises(ResourceError):
            check_qubit_memory_budget(16, exponent_scale=1, itemsize=16, copies=4)
        with pytest.raises(ResourceError):
            QuantumGreeksEstimator(
                num_qubits=16, z_max=4.0, epsilon=0.008, confidence_alpha=0.05, shots_per_round=64
            )


def test_m3_readout_mitigator_70_qubits_dict_and_tuple():
    """M3ReadoutMitigator operates cleanly at n = 70 (> 64) for both dict and tuple inputs."""
    from openqml.ir.observables import PauliString
    from openqml.sim.error_mitigation import M3ReadoutMitigator

    n = 70
    cal = np.tile(np.array([[0.95, 0.05], [0.05, 0.95]], dtype=np.float64), (n, 1, 1))
    mit = M3ReadoutMitigator(cal)

    s0 = "0" * n
    s1 = "1" + "0" * (n - 2) + "1"
    counts_dict = {s0: 600, s1: 400}
    res_dict = mit.apply(counts_dict)
    assert set(res_dict.keys()) == {s0, s1}
    assert all(np.isfinite(v) for v in res_dict.values())

    counts_tuple = (
        np.array([0, (1 << (n - 1)) | 1], dtype=object),
        np.array([600, 400]),
    )
    bm_out, p_out = mit.apply(counts_tuple, return_bitmasks=True)
    assert bm_out.shape == (2,)
    assert np.allclose(p_out, [res_dict[s0], res_dict[s1]], atol=1e-12)

    z_obs = PauliString("Z" + "I" * (n - 2) + "Z", 1.0)
    exp_val = mit.expectation(counts_dict, z_obs)
    assert np.isfinite(exp_val)
    assert abs(exp_val - 1.0) < 0.25


def test_measurement_diagonal_expectations_70_qubits_integer_masks():
    """diagonal_expectations_from_counts supports n = 70 integer outcomes and integer Z-masks."""
    from openqml.sim.measurement import diagonal_expectations_from_counts

    n = 70
    # outcome 0 = all-0, outcome (1 << 69) | 1 = qubit 0 and qubit 69 are '1'
    out_int = (1 << (n - 1)) | 1
    counts_tuple = (np.array([0, out_int], dtype=object), np.array([50, 50]))
    counts_dict = {"0" * n: 50, "1" + "0" * (n - 2) + "1": 50}

    paulis_str = ["I" * n, "Z" + "I" * (n - 1), "Z" + "I" * (n - 2) + "Z", "I" * (n - 1) + "Z"]
    masks_int = [0, 1 << (n - 1), (1 << (n - 1)) | 1, 1]

    e_tt = diagonal_expectations_from_counts(counts_tuple, masks_int, num_qubits=n)
    e_ts = diagonal_expectations_from_counts(counts_tuple, paulis_str, num_qubits=n)
    e_dt = diagonal_expectations_from_counts(counts_dict, masks_int, num_qubits=n)
    e_ds = diagonal_expectations_from_counts(counts_dict, paulis_str, num_qubits=n)

    expected = np.array([1.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(e_tt, expected, atol=1e-12)
    np.testing.assert_allclose(e_ts, expected, atol=1e-12)
    np.testing.assert_allclose(e_dt, expected, atol=1e-12)
    np.testing.assert_allclose(e_ds, expected, atol=1e-12)


def test_sparse_pauli_sum_70_qubits_algebra_and_qwc():
    """SparsePauliSum supports compose, commutator, anticommutator, and QWC grouping at n = 70."""
    from openqml.sim.sparse_pauli import SparsePauliSum, group_pauli_terms

    n = 70
    x69 = "I" * 69 + "X"
    z69 = "I" * 69 + "Z"
    y69 = "I" * 69 + "Y"
    z0 = "Z" + "I" * 69

    a = SparsePauliSum.from_pauli_strings([x69, z0], [1.0, 0.5])
    b = SparsePauliSum.from_pauli_strings([z69], [1.0])

    prod = a @ b
    assert prod.num_qubits == n
    prod_map = dict(zip(prod.to_pauli_strings(), prod.coeffs.tolist(), strict=True))
    # X69 * Z69 = -i Y69, Z0 * Z69 = Z0 Z69
    assert prod_map[y69] == pytest.approx(-1j)
    assert prod_map["Z" + "I" * 68 + "Z"] == pytest.approx(0.5)

    comm = a.commutator(b)
    assert comm.to_pauli_strings() == (y69,)
    assert comm.coeffs[0] == pytest.approx(-2j)

    acomm = a.anticommutator(b)
    assert acomm.to_pauli_strings() == ("Z" + "I" * 68 + "Z",)
    assert acomm.coeffs[0] == pytest.approx(1.0)

    sps_grp = SparsePauliSum.from_pauli_strings([z0, z69, x69], [1.0, 0.8, 0.5])
    groups = group_pauli_terms(sps_grp, mode="qwc", strategy="sorted_insertion")
    assert len(groups) == 2
    assert sorted(i for g in groups for i in g) == [0, 1, 2]


def test_extended_stabilizer_sample_70_qubits():
    """The public plan constructor must compile a wide entangled circuit before sampling."""
    from openqml.ir import Circuit
    from openqml.sim._extended_stabilizer import ExtendedStabilizerPlan

    n = 70
    c = Circuit(n).h(0).t(0).cx(0, 69)
    plan = ExtendedStabilizerPlan(c, (), 1)
    counts = plan.sample(shots=32, seed=42)
    assert sum(counts.values()) == 32
    assert all(len(bs) == n for bs in counts)
    # Only |0...0> and |10...01> have nonzero support for H(0)-T(0)-CX(0, 69)
    valid = {"0" * n, "1" + "0" * (n - 2) + "1"}
    assert set(counts.keys()) == valid


def test_subspace_simulator_70_qubits_u1_sector():
    """SymmetrySubspaceSimulator runs U(1) fixed-particle simulation at n = 70 (> 64)."""
    from openqml.ir import Circuit
    from openqml.ir.observables import SparsePauliString
    from openqml.sim.subspace_sim import SubspaceSimConfig, SymmetrySubspaceSimulator

    n = 70
    c = Circuit(n).rz(0.4, 0).swap(0, 69).rz(-0.2, 69)

    obs_z0 = SparsePauliString(n, ((0, "Z"),), 1.0)
    obs_z69 = SparsePauliString(n, ((69, "Z"),), 1.0)
    sim = SymmetrySubspaceSimulator(SubspaceSimConfig(max_qubits=None))
    rep = sim.simulate(c, initial_occupation=(0,), observables=(obs_z0, obs_z69))

    assert rep.num_qubits == n
    assert rep.particle_number == 1
    assert rep.subspace_dim == n
    # Particle swapped from qubit 0 to qubit 69: <Z_0> = +1, <Z_69> = -1
    assert rep.expectations[0] == pytest.approx(1.0, abs=1e-12)
    assert rep.expectations[1] == pytest.approx(-1.0, abs=1e-12)

    # Also test k=2 with 4-body off-diagonal observable (exercises multi-word combinadic_rank)
    c2 = Circuit(n).iswap(0, 1).iswap(68, 69)
    obs_xxxx = SparsePauliString(n, ((0, "X"), (1, "X"), (68, "X"), (69, "X")), 1.0)
    rep2 = sim.simulate(c2, initial_occupation=(0, 68), observables=(obs_z0, obs_xxxx))
    assert rep2.subspace_dim == n * (n - 1) // 2
    assert np.all(np.isfinite(rep2.expectations))


def test_qco_differentiable_qubo_table_budget_guards_n25():
    """DifferentiableQUBOLayer._get_table raises ResourceError (not OOM) at n=25."""
    from openqml.errors import ResourceError
    from openqml.qml.qco_solver import DifferentiableQUBOLayer

    layer = DifferentiableQUBOLayer()
    # 25 qubits needs 16 * 25 * 2^25 ~= 13.4 GB, exceeding default host RAM budget cleanly.
    with pytest.raises(ResourceError):
        layer._get_table(25)


def test_rydberg_hamiltonian_budget_guards_n25():
    """build_rydberg_hamiltonian accounts for O(n * 2^n) CSR non-zeros at n=25."""
    from openqml.errors import ResourceError
    from openqml.quantumai.dvcv_rydberg import build_rydberg_hamiltonian

    coords = np.column_stack([np.arange(25, dtype=np.float64) * 5.0, np.zeros(25)])
    detunings = np.ones(25, dtype=np.float64)
    with pytest.raises(ResourceError):
        build_rydberg_hamiltonian(coords, omega=1.0, detunings=detunings)


def test_iqpe_100_bits_no_overflow_and_exact_dyadic_phase():
    """IterativeQuantumPhaseEstimator(num_bits=100) must stay unitary with zero overflow/NaN."""
    import warnings

    from openqml.qml.training import IterativeQuantumPhaseEstimator

    phase_true = 0.375  # 3/8 = 0.011_2
    u = np.diag([1.0, np.exp(2.0j * np.pi * phase_true)])
    psi = np.array([0.0, 1.0], dtype=np.complex128)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = IterativeQuantumPhaseEstimator(num_bits=100).estimate(u, psi)
    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert np.isfinite(res.phase)
    assert abs(res.phase - phase_true) < 1e-12
    assert res.binary_digits[:5] == (0, 1, 1, 0, 0)
    assert all(0.0 <= pr <= 1.0 and np.isfinite(pr) for pr in res.bit_probabilities)


def test_scalable_readout_pauli_prop_warns_on_truncation():
    """_ScalableReadoutPlan(method='pauli-prop') must surface truncation diagnostics and warn."""
    import openqml as oq
    from openqml.qml.interfaces._spec import _ScalableReadoutPlan

    n = 16
    c = oq.Circuit(n).h(0)
    for i in range(n - 1):
        c = c.cx(i, i + 1)
    obs = oq.PauliString("Z" + "I" * (n - 2) + "Z")
    plan = _ScalableReadoutPlan(c, (obs,), method="pauli-prop")
    with pytest.warns(RuntimeWarning, match="PauliPropagationPlan truncated"):
        vals = plan.expectations(max_weight=1)
    assert plan.last_max_truncation_error > 0.5
    assert vals.shape == (1,)


def test_cvar_decomposer_no_silent_12_qubit_clamp():
    """QuantumPortfolioCVaRDecomposer honors num_qubits up to RAM budget without 12q clamp."""
    from openqml.errors import ResourceError
    from openqml.finance.quantum_risk import QuantumPortfolioCVaRDecomposer

    mu = np.array([0.08, 0.12])
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w = np.array([0.5, 0.5])

    dec14 = QuantumPortfolioCVaRDecomposer(
        num_qubits=14, shots_per_round=32, seed=7, epsilon=0.008, alpha=0.95, confidence_alpha=0.05
    )
    res14 = dec14.decompose(w, mu, cov)
    assert res14.num_qubits == 15  # 14 grid qubits + 1 ancilla

    dec50 = QuantumPortfolioCVaRDecomposer(
        num_qubits=50, shots_per_round=32, seed=7, epsilon=0.008, alpha=0.95, confidence_alpha=0.05
    )
    with pytest.raises(ResourceError):
        dec50.decompose(w, mu, cov)


def test_equivariant_sn_uses_dynamic_host_budget():
    """twirl_observable(symmetry='sn') uses dynamic host RAM budget."""
    from openqml import PauliString
    from openqml.compute.kernel import resolve_memory_budget_bytes
    from openqml.qml.equivariant import twirl_observable

    assert resolve_memory_budget_bytes() > 0
    obs = PauliString("Z" + "I" * 24)
    tw = twirl_observable(obs, "sn")
    assert len(tw.terms) == 25


def test_quantumai_tail_modules_guard_exponential_allocations():
    """Tail quantumai modules with 4^n or 16^n matrices raise ResourceError cleanly."""
    from openqml.errors import ResourceError
    from openqml.quantumai.higher_order_qlogic import quantum_abductive_synthesis
    from openqml.quantumai.iit_world_model_verifiable import (
        quantum_global_workspace_ignition,
        quantum_iit_phi,
    )
    from openqml.quantumai.magic_reservoir import FeedbackQRCAndTDQELM
    from openqml.quantumai.scar_dtc_equivariant import permutation_matrix, su2_swap_generator
    from openqml.quantumai.zero_shot_barycenter_qirm import build_su2_commutant_basis

    with pytest.raises(ResourceError):
        quantum_iit_phi(np.eye(2, dtype=np.complex128), n_qubits=20)
    with pytest.raises(ResourceError):
        quantum_global_workspace_ignition(
            np.eye(2, dtype=np.complex128),
            np.eye(2, dtype=np.complex128),
            n_modules=20,
            zz_coupling=0.6,
        )
    with pytest.raises(ResourceError):
        FeedbackQRCAndTDQELM(
            num_qubits=20,
            j_coupling=1.0,
            hx=1.05,
            hz=0.5,
            dt=0.8,
            a_in=0.5,
            a_fb=1.1,
            backend="dense",
            max_memory_mb=64,
        )
    with pytest.raises(ResourceError):
        su2_swap_generator(20, 0, 1)
    with pytest.raises(ResourceError):
        permutation_matrix(tuple(range(20)))
    with pytest.raises(ResourceError):
        quantum_abductive_synthesis(
            [],
            np.eye(2, dtype=np.complex128),
            n_qubits=12,
            beta_lik=10.0,
            lambda_s=0.35,
            lambda_p=0.45,
            lr=0.15,
            steps=350,
            delta=1e-08,
            restarts=2,
        )
    with pytest.raises(ResourceError):
        build_su2_commutant_basis(12)


def test_equivariant_sn_n25_midweight_orbit_guarded_fast():
    """S_n twirling of 5.2M-term n=25 orbit raises ResourceError fast instead of stalling."""
    from openqml import PauliString
    from openqml.errors import ResourceError
    from openqml.qml.equivariant import twirl_observable

    with pytest.raises(ResourceError):
        twirl_observable(PauliString("X" * 12 + "Z" * 13), "sn")
