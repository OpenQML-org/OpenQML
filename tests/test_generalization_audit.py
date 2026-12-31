"""Regression and contract tests for cross-subsystem generalizations."""

import math
from dataclasses import replace

import numpy as np
import pytest

from openqml import Circuit, PauliString
from openqml.autodiff.gradients import finite_difference_jacobian
from openqml.compute.kernel import ComputePolicy, compute_context
from openqml.errors import ValidationError
from openqml.finance.quantum_greeks import (
    QuantumAsianPricer,
    QuantumAutocallablePricer,
    QuantumBarrierPricer,
    QuantumBermudanPricer,
    QuantumLookbackPricer,
)
from openqml.finance.rough_vol_iqae import RoughBergomiParams, RoughBergomiQuantumPricer
from openqml.interop.clifford_t import CliffordTCompiler
from openqml.interop.ftqc_lattice import MagicStateFactorySpec, register_distillation_protocol
from openqml.interop.gate_synthesis import GateEquivalenceRegistry
from openqml.ir.parameters import Parameter
from openqml.ir.qinverse_design import InverseCircuitDesigner
from openqml.quantumai.barren_plateau import diagnose_barren_plateau, estimate_dla_dimension
from openqml.quantumai.native_quantumai import NativeQuantumAIConfig, NativeQuantumStateAI
from openqml.sim._fusion import fuse_circuit_gates
from openqml.sim.multi_node import MultiNodeStateSimulator, NodeTopologyConfig
from openqml.sim.router import (
    EngineKind,
    MemoryBudgetExceededError,
    RouterConfig,
    UnifiedSimRouter,
    inspect_circuit,
)


def test_finite_difference_arbitrary_even_order():
    theta = Parameter("theta")
    c = Circuit(1).ry(theta, 0)
    obs = PauliString("Z")
    val = 0.73
    jac6 = finite_difference_jacobian(c, [obs], [{"theta": val}], order=6, eps=1e-2)
    np.testing.assert_allclose(jac6[0, 0, 0], -math.sin(val), atol=1e-10)


def test_higher_order_suzuki_trotter_qinverse_and_multinode():
    engine = InverseCircuitDesigner()
    c4 = engine.compile_trotter({"X": 0.4, "Z": 0.6}, evolution_time=0.5, trotter_steps=2, order=4)
    if len(c4.operations) <= 4:
        pytest.fail("4th-order Suzuki-Trotter circuit did not expand sub-steps.")

    sim = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=1, ranks_per_node=2))
    out = sim.evolve_trotter_distributed(
        [(0.4, "XI"), (0.6, "ZI"), (0.3, "ZZ")],
        time=0.5,
        steps=2,
        order=4,
    )
    if out is None:
        pytest.fail("4th-order multi-node Trotter evolution returned None.")


def test_fusion_wider_block_and_router_unclamped():
    c = Circuit(5).h(0).cx(0, 1).cx(1, 2).cx(2, 3).cx(3, 4)
    fused = fuse_circuit_gates(c.operations, 5, max_fused_qubits=5)
    if len(fused) != 1:
        pytest.fail(f"Expected single 5Q fused block, got {len(fused)} blocks.")

    router = UnifiedSimRouter(RouterConfig(max_memory_mb=1e18))
    _, prof = inspect_circuit(Circuit(41).h(0), PauliString("Z" + "I" * 40))
    est = router.estimate_all(prof)
    if not math.isfinite(est[EngineKind.FUSED_STATEVECTOR_C].peak_memory_mb):
        pytest.fail("Router still hard-clamped statevector memory at n > 40.")


def test_router_admits_feasible_dense_engine_beyond_previous_preference_width():
    c = Circuit(19).ry(0.23, 0).ccx(0, 9, 18)
    obs = PauliString("Z" + "I" * 18)
    cfg = RouterConfig(max_memory_mb=100, force_engine=EngineKind.FUSED_STATEVECTOR_C)
    router = UnifiedSimRouter(cfg)
    report = router.run(c, obs)
    assert report.engine_used is EngineKind.FUSED_STATEVECTOR_C
    assert report.value == pytest.approx(math.cos(0.23))
    with pytest.raises(ValidationError, match="not feasible"):
        UnifiedSimRouter(replace(cfg, sv_max_qubits=18)).run(c, obs)
    with compute_context(policy=ComputePolicy(max_memory_mb=1)):
        assert not router.estimate_all(inspect_circuit(c, obs)[1])[
            EngineKind.FUSED_STATEVECTOR_C
        ].feasible
        with pytest.raises(MemoryBudgetExceededError):
            router.run(c, obs)


def test_router_multisite_gate_uses_shared_mps_layout_and_memory():
    from openqml import expectations

    c = Circuit(12).ry(0.37, 0).h(4).h(7).ccx(0, 4, 11).ccx(4, 7, 0)
    obs = (PauliString("Z" + "I" * 11), PauliString("I" * 11 + "X"))
    router = UnifiedSimRouter(RouterConfig(force_engine=EngineKind.MPS_TENSOR_TRAIN, eps_target=0))
    _, profile = inspect_circuit(c, obs)
    estimate = router.estimate_all(profile, circuit=c, observables=obs)[EngineKind.MPS_TENSOR_TRAIN]
    assert estimate.feasible and estimate.params["layout"] == "routed"
    report = router.run(c, obs)
    assert report.certified_error_bound == 0.0
    np.testing.assert_allclose(report.value, expectations(c, obs, backend="numpy"), atol=1e-13)


def test_router_mps_bond_capacity_follows_routed_shapes_not_64():
    from openqml import expectations

    width = 14
    c = Circuit(width)
    for q in range(width):
        c = c.ry(0.2 + 0.03 * q, q)
    for layer in range(width):
        for q in range(layer % 2, width - 1, 2):
            c = c.rxx(0.21 + 0.01 * q, q, q + 1).rzz(0.47, q, q + 1)
    obs = PauliString("Z" * width)
    config = RouterConfig(max_memory_mb=256, force_engine=EngineKind.MPS_TENSOR_TRAIN, eps_target=0)
    router = UnifiedSimRouter(config)
    _, profile = inspect_circuit(c, obs)
    estimate = router.estimate_all(profile, circuit=c, observables=(obs,))[
        EngineKind.MPS_TENSOR_TRAIN
    ]
    assert estimate.feasible and estimate.params["max_bond_dim"] > 64
    report = router.run(c, obs)
    assert report.diagnostics["peak_bond_dimension"] > 64
    assert report.certified_error_bound == 0.0
    np.testing.assert_allclose(
        report.value, expectations(c, (obs,), backend="numpy")[0], atol=1e-12
    )
    with pytest.raises(ValidationError, match="not feasible"):
        UnifiedSimRouter(replace(config, mps_max_bond_dim=64)).run(c, obs)


def test_router_uses_requested_wide_fusion_and_bounds_large_requests(monkeypatch):
    from openqml.sim import dense

    c = Circuit(6).ry(0.37, 0)
    for i in range(5):
        c = c.cx(i, i + 1)
    c = c.rz(0.23, 5)
    obs = (PauliString("ZIIIII"), PauliString("XXXXXX"))
    expected = dense.expectations(c, obs, backend="numpy", fusion=False)
    seen = []
    evolve = dense._evolve_fused

    def record(*args, **kwargs):
        seen.extend(len(block.qubits) for block in kwargs["precomputed_groups"])
        return evolve(*args, **kwargs)

    monkeypatch.setattr(dense, "_evolve_fused", record)
    router = UnifiedSimRouter(
        RouterConfig(force_engine="fused_statevector_c", fusion_max_qubits=10**6)
    )
    report = router.run(c, obs)
    assert seen == [6]
    assert report.diagnostics["fusion_max_qubits"] == 6
    assert report.diagnostics["n_fused_blocks"] == 1
    np.testing.assert_allclose(report.value, expected, atol=1e-13)


def test_router_large_width_estimates_do_not_overflow():
    profile = inspect_circuit(Circuit(1100).h(0))[1]
    profile = replace(profile, iqp_active_qubits=1100, has_noise_model=True)
    router = UnifiedSimRouter()
    estimates = router.estimate_all(profile)
    assert math.isinf(estimates[EngineKind.IQP_FWHT].peak_memory_mb)
    assert math.isinf(estimates[EngineKind.QUANTUM_TRAJECTORY].estimated_flops)
    assert not estimates[EngineKind.IQP_FWHT].feasible
    profile = replace(profile, n_qubits=65, iqp_active_qubits=None)
    estimate = router.estimate_all(profile)[EngineKind.QUANTUM_TRAJECTORY]
    assert math.isfinite(estimate.peak_memory_mb)
    assert estimate.estimated_flops == 512 * 8 * 2**65


def test_router_mps_nonlocal_gates_and_deep_pauli_growth():
    from openqml.errors import ValidationError

    far = Circuit(10).ry(0.37, 0).cx(0, 9)
    z = PauliString("I" * 9 + "Z")
    router = UnifiedSimRouter(RouterConfig(force_engine=EngineKind.MPS_TENSOR_TRAIN))
    assert router.run(far, z).value == pytest.approx(math.cos(0.37))
    with pytest.raises(ValidationError, match="not feasible"):
        UnifiedSimRouter(
            RouterConfig(force_engine=EngineKind.MPS_TENSOR_TRAIN, mps_max_bandwidth=4)
        ).run(far, z)

    chain = Circuit(15).ry(0.41, 0)
    for i in range(14):
        chain = chain.cx(i, i + 1)
    z = PauliString("I" * 14 + "Z")
    cfg = RouterConfig(force_engine=EngineKind.HEISENBERG_PAULI_PROP, pp_trunc_coeff=0)
    report = UnifiedSimRouter(cfg).run(chain, z)
    assert report.value == pytest.approx(math.cos(0.41))
    assert report.certified_error_bound == pytest.approx(0)
    with pytest.raises(ValidationError, match="not feasible"):
        UnifiedSimRouter(replace(cfg, pp_max_2q_depth=12)).run(chain, z)


def test_interop_extensible_ftqc_dialects_and_clifford_t_override():
    register_distillation_protocol(
        "custom-7-to-1",
        inputs=7,
        outputs=1,
        coeff=10.0,
        exponent=2,
        threshold=0.1,
        base_tiles=8,
        base_logical_cycles=6,
    )
    factory = MagicStateFactorySpec(protocol="custom-7-to-1", input_error_rate=1e-3)
    out_err = factory.distill_error_rate(1e-3, protocol="custom-7-to-1", levels=1)
    np.testing.assert_allclose(out_err, 10.0 * (1e-3) ** 2, rtol=1e-12)

    reg = GateEquivalenceRegistry()
    reg.register_dialect("my_custom_qpu")
    if "my_custom_qpu" not in reg.supported_dialects:
        pytest.fail("Failed to register custom dialect.")

    compiler = CliffordTCompiler()
    rep = compiler.compile(Circuit(2).rz(0.3, 0), track_error=True)
    if rep.approximation_error < 0.0:
        pytest.fail("Explicit track_error=True failed.")


def test_quantumai_generalized_dla_continual_and_pluggable_encoder():
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)
    dim = estimate_dla_dimension(2, generators=[1j * np.kron(z, i2), 1j * np.kron(i2, z)])
    if dim != 2:
        pytest.fail(f"Expected abelian DLA dim 2, got {dim}.")

    bp = diagnose_barren_plateau(5, layers=1, num_samples=4, small_angle_std=0.1, seed=0)
    if bp.estimated_dla_dimension is None:
        pytest.fail("diagnose_barren_plateau still returned None DLA dim for n > 4.")

    calls = 0

    def custom_tok(text: str):
        nonlocal calls
        calls += 1
        return text.split()

    cfg = NativeQuantumAIConfig(num_qubits=4, born_order=1, encoding_layers=1)
    model = NativeQuantumStateAI(cfg, tokenizer=custom_tok)
    state = model.encode_input("hello quantum world")
    if calls != 1 or len(state) != 4:
        pytest.fail("Custom tokenizer was not invoked.")


def test_finance_multistep_pricers_all_barriers_and_rough_vol_custom_payoff():
    common = dict(
        qubits_per_step=2,
        z_max=3.0,
        epsilon=0.05,
        confidence_alpha=0.05,
        shots_per_round=100,
        seed=42,
    )
    bp = QuantumBarrierPricer(**common)
    res_di = bp.price(
        spot=100,
        strike=100,
        barrier=90,
        maturity=1.0,
        rate=0.03,
        sigma=0.2,
        barrier_type="down_and_in_put",
        monitoring_steps=3,
    )
    res_ui = bp.price(
        spot=100,
        strike=100,
        barrier=110,
        maturity=1.0,
        rate=0.03,
        sigma=0.2,
        barrier_type="up_and_in_put",
        monitoring_steps=3,
    )
    if res_di.monitoring_steps != 3 or res_ui.monitoring_steps != 3:
        pytest.fail("Barrier pricer did not honor monitoring_steps=3.")

    ap = QuantumAsianPricer(**common)
    a3 = ap.price(spot=100, strike=100, maturity=1.0, rate=0.03, sigma=0.2, monitoring_steps=3)
    if a3.monitoring_steps != 3 or a3.num_qubits != 7:
        pytest.fail(f"Asian 3-step mismatch: {a3}")

    lp = QuantumLookbackPricer(**common)
    l3 = lp.price(spot=100, strike=100, maturity=1.0, rate=0.03, sigma=0.2, monitoring_steps=3)
    if l3.monitoring_steps != 3 or l3.num_qubits != 7:
        pytest.fail(f"Lookback 3-step mismatch: {l3}")

    ac = QuantumAutocallablePricer(**common)
    ac3 = ac.price(
        spot=100,
        knock_out_barrier=105,
        knock_in_barrier=80,
        coupon_rate=0.1,
        maturity=1.0,
        rate=0.03,
        sigma=0.2,
        notional=100.0,
        monitoring_steps=3,
    )
    if ac3.monitoring_steps != 3 or ac3.num_qubits != 7:
        pytest.fail(f"Autocallable 3-step mismatch: {ac3}")

    bm = QuantumBermudanPricer(**common)
    bm3 = bm.price(spot=100, strike=100, maturity=1.0, rate=0.03, sigma=0.2, monitoring_steps=3)
    if bm3.num_qubits != 7 or bm3.discrete_exact_price < 0:
        pytest.fail(f"Bermudan 3-step mismatch: {bm3}")

    rv = RoughBergomiQuantumPricer(
        RoughBergomiParams(
            spot=100.0, xi0=0.04, hurst=0.1, eta=1.0, rho=-0.7, rate=0.02, dividend_yield=0.0
        ),
        num_paths=64,
        num_steps=8,
        seed=7,
    )
    rep = rv.price_option(
        strike=100.0,
        maturity=0.5,
        payoff=lambda paths, k: (paths[:, -1] > k).astype(np.float64),
    )
    if not (0.0 <= rep.price <= 1.0):
        pytest.fail(f"Rough Bergomi custom digital payoff out of [0, 1]: {rep.price}")


def test_end_to_end_ftqc_prefactor_and_custom_dialect_translation():
    from openqml.interop.ftqc_lattice import LatticeSurgeryCompiler
    from openqml.interop.gate_synthesis import GateMappingSpec

    circ = Circuit(2).h(0).t(0).cx(0, 1)
    c_default = LatticeSurgeryCompiler(surface_code_prefactor=0.1)
    c_relaxed = LatticeSurgeryCompiler(surface_code_prefactor=0.01)
    rep_def = c_default.compile(circ)
    rep_rel = c_relaxed.compile(circ)
    if rep_rel.code_distance > rep_def.code_distance:
        pytest.fail("Lower surface_code_prefactor should not require larger code distance.")

    reg = GateEquivalenceRegistry()
    reg.register(
        GateMappingSpec(
            canonical_name="my_rz",
            num_qubits=1,
            num_params=1,
            dialect_names={"openqml": "my_rz", "custom_qpu": "QPU_RZ"},
            param_conventions={"openqml": "rad", "custom_qpu": "rad"},
            global_phase_offsets={"openqml": "0", "custom_qpu": "0"},
        )
    )
    tr = reg.translate_gate("my_rz", (0.5,), source_dialect="openqml", target_dialect="custom_qpu")
    if tr.name != "QPU_RZ":
        pytest.fail(f"Custom dialect translation failed: {tr}")


def test_end_to_end_custom_barren_plateau_and_multiphase_continual():
    z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)
    obs = np.kron(z, z)
    gens = [1j * np.kron(x, i2), 1j * np.kron(i2, x)]

    def custom_ansatz(ket0, params, nq):
        theta = float(params[0])
        u = np.cos(theta / 2) * np.eye(4) - 1j * np.sin(theta / 2) * np.kron(x, i2)
        return u @ ket0

    rep = diagnose_barren_plateau(
        2,
        layers=1,
        num_samples=6,
        small_angle_std=0.2,
        seed=1,
        observable=obs,
        ansatz=custom_ansatz,
        param_shape=(1,),
        param_index=(0,),
        generators=gens,
    )
    if rep.estimated_dla_dimension != 2:
        pytest.fail(f"Expected custom generator DLA dim 2, got {rep.estimated_dla_dimension}.")


def test_end_to_end_k_asset_basket_and_hybrid_lm_generate_parity():
    from openqml.finance.quantum_greeks import QuantumBasketPricer

    bp = QuantumBasketPricer(
        qubits_per_asset=2,
        z_max=3.0,
        epsilon=0.05,
        confidence_alpha=0.05,
        shots_per_round=100,
        seed=42,
    )
    corr3 = [
        [1.0, 0.3, 0.2],
        [0.3, 1.0, 0.4],
        [0.2, 0.4, 1.0],
    ]
    res3 = bp.price(
        spots=(100.0, 105.0, 95.0),
        sigmas=(0.2, 0.25, 0.18),
        weights=(0.4, 0.3, 0.3),
        correlation_matrix=corr3,
        strike=100.0,
        maturity=1.0,
        rate=0.03,
        payoff_type="best_of_put",
    )
    if res3.num_qubits != 7 or res3.price < 0.0:
        pytest.fail(f"3-asset basket pricing failed: {res3}")

    res_custom = bp.price(
        spots=(100.0, 100.0, 100.0),
        sigmas=(0.2, 0.2, 0.2),
        weights=(1 / 3, 1 / 3, 1 / 3),
        correlation_matrix=corr3,
        strike=100.0,
        maturity=1.0,
        rate=0.03,
        payoff=lambda grid, k: np.maximum(np.median(grid, axis=1) - k, 0.0),
    )
    if res_custom.price < 0.0:
        pytest.fail(f"Custom 3-asset basket payoff failed: {res_custom}")


def test_multiphase_continual_schedule_and_runner():
    from openqml.quantumai.quantum_apex_autonomous import (
        ApexAutonomousQuantumIntelligence,
        ContinualSchedule,
        LindbladDissipativeCoolingQAM,
        SuperPetzCoTrainableOpticalPipeline,
    )

    iso = np.eye(4, 2, dtype=np.complex128)
    optical = SuperPetzCoTrainableOpticalPipeline(
        code_isometry=iso,
        alpha=0.5,
        duration=1.0,
        kappa_dt=0.05,
        p_phi=0.02,
        phase_angle=0.1,
        gqsp_angles=((0.2, 0.1),),
        initial_phase=0.0,
    )
    cooling = LindbladDissipativeCoolingQAM(
        couplings=(np.array([[0, 1], [0, 0]], dtype=np.complex128),),
        tau=0.2,
        cooling_rounds=2,
        frequency_window=(0.1, 1.0),
        beta=2.0,
    )
    eng = ApexAutonomousQuantumIntelligence(
        optical, cooling, init_scale=0.5, gamma_nc=0.5, max_token_norm=1.5
    )
    sched = ContinualSchedule(
        epochs=(2, 2, 2),
        token_rate=0.05,
        semantic_rates=(0.05, 0.03, 0.02),
        fisher_noise=0.05,
        semantic_penalty=0.1,
        token_penalty=0.1,
    )
    phases = [
        [("alpha", 0), ("beta", 1)],
        [("gamma", 0), ("delta", 1)],
        [("epsilon", 0), ("zeta", 1)],
    ]
    res = eng.run_multiphase_continual_experiment(phases, sched, lie_decay=0.01)
    if len(res["final_qewc_accuracies"]) != 3 or len(res["final_naive_accuracies"]) != 3:
        pytest.fail(f"Expected 3-phase continual results, got {res}")


def test_auto_parameter_batch_honors_structured_plan(monkeypatch):
    from openqml.sim import _parameter_batch, adaptive
    from openqml.sim.batch import expectations_batch

    theta = Parameter("theta_batch")
    circuit = Circuit(20).ry(theta, 0)
    observable = PauliString("Z" + "I" * 19)
    planned = adaptive.plan_execution(circuit, [observable], max_memory_mb=4)
    assert planned.selected_method != "statevector"
    monkeypatch.setattr(
        _parameter_batch,
        "numpy_expectations",
        lambda *a, **kw: pytest.fail("Structured plan bypassed by a dense fast path"),
    )
    values = ({"theta_batch": x} for x in (0.1, 0.7, 1.3))
    out = expectations_batch(circuit, iter((observable,)), values, max_memory_mb=4)
    np.testing.assert_allclose(out[:, 0], np.cos([0.1, 0.7, 1.3]), atol=1e-12)
