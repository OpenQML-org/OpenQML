"""Correctness, scaling, and performance tests for SelfHealingAnsatzCompiler."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.autodiff.adjoint import AdjointPlan
from openqml.autodiff.geometry import QuantumMetricPlan
from openqml.errors import ValidationError
from openqml.ir.self_healing_ansatz import (
    HealingReport,
    SelfHealingAnsatzCompiler,
    TrainabilityDiagnosis,
    _compile_product_observable,
    _empirical_qfim_spectrum,
    _eval_product_core_batch,
    _eval_product_core_single,
    _prune_lightcone_circuit,
)
from openqml.sim.dense import expectation as dense_expectation


def _build_hea(n_qubits: int, depth: int, seed: int = 123) -> tuple[oq.Circuit, dict[str, float]]:
    cb = oq.CircuitBuilder(n_qubits)
    params: dict[str, float] = {}
    rng = np.random.default_rng(seed)
    for d in range(depth):
        for q in range(n_qubits):
            p1 = f"ry_{d}_{q}"
            p2 = f"rz_{d}_{q}"
            cb.ry(oq.Parameter(p1), q)
            cb.rz(oq.Parameter(p2), q)
            params[p1] = float(rng.uniform(-math.pi, math.pi))
            params[p2] = float(rng.uniform(-math.pi, math.pi))
        for q in range(n_qubits - 1):
            cb.cx(q, q + 1)
    return cb.build(), params


def test_lazy_imports_clean_subprocess() -> None:
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.ir\n"
        "import openqml.ir.self_healing_ansatz\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_qfim_spectrum_exact_and_sketched_equivalence() -> None:
    # Circuit covering rx, ry, rz, p, h, s, t, cx, cz, rxx, u, crx, and shared parameters.
    cb = oq.CircuitBuilder(5)
    t = [oq.Parameter(f"p{i}") for i in range(14)]
    cb.h(0).s(1).t(2).x(3).z(4)
    cb.rx(t[0], 0).ry(t[1], 1).rz(t[2], 2).p(t[3], 3).ry(t[4], 4)
    cb.cx(0, 1).cz(1, 2).rxx(t[5], 2, 3).cx(3, 4)
    cb.u(t[6], t[7], t[8], 0).crx(t[9], 1, 2)
    # Parameter reuse and nonlinear angle expression.
    cb.ry(2.0 * t[0] + 0.3, 3).rz(-t[1], 4)
    cb.rxx(t[10], 0, 2).ry(t[11], 1).rx(t[12], 3).rz(t[13], 4)
    circuit = cb.build()

    rng = np.random.default_rng(7)
    bindings = {name: float(rng.uniform(-1.5, 1.5)) for name in circuit.parameters}
    qm = QuantumMetricPlan(circuit)

    # Exact path (n_params <= max_exact_params)
    ref_mat = 4.0 * qm.matrix(bindings)
    ref_mat = 0.5 * (ref_mat + ref_mat.T)
    ref_exact_eigs = np.linalg.eigvalsh(ref_mat)
    opt_exact_eigs = _empirical_qfim_spectrum(
        circuit, bindings, max_exact_params=32, seed=42
    )
    np.testing.assert_allclose(opt_exact_eigs, ref_exact_eigs, atol=1e-11, rtol=1e-11)

    # Sketched path (n_params > max_exact_params)
    sketch_dim = 6
    sketch_rng = np.random.default_rng(42 + 104729)
    q_basis, _ = np.linalg.qr(
        sketch_rng.standard_normal((len(circuit.parameters), sketch_dim)), mode="reduced"
    )
    projected = np.column_stack([4.0 * qm.matvec(bindings, q_basis[:, c]) for c in range(sketch_dim)])
    small_ref = 0.5 * (q_basis.T @ projected + (q_basis.T @ projected).T)
    ref_sketch_eigs = np.linalg.eigvalsh(small_ref) * (len(circuit.parameters) / sketch_dim)

    opt_sketch_eigs = _empirical_qfim_spectrum(
        circuit, bindings, max_exact_params=sketch_dim, seed=42
    )
    np.testing.assert_allclose(opt_sketch_eigs, ref_sketch_eigs, atol=1e-11, rtol=1e-11)


def test_analytical_product_core_matches_dense_expectation() -> None:
    num_qubits = 5
    active_qubits = (0, 2, 4)
    obs = oq.Hamiltonian(
        (
            oq.PauliString("XIZIY", 0.8),
            oq.PauliString("YIXIZ", -0.6),
            oq.PauliString("ZIIIZ", 1.1),
            oq.PauliString("IIIII", 0.35),
            oq.PauliString("IIZII", 0.4),  # Z on inactive qubit -> +1
            oq.PauliString("IXIII", 0.9),  # X on inactive qubit -> 0
        )
    )

    cb = oq.CircuitBuilder(num_qubits)
    for q in active_qubits:
        cb.ry(oq.Parameter(f"heal_core_ry_{q}"), q)
        cb.rz(oq.Parameter(f"heal_core_rz_{q}"), q)
    core_circuit = cb.build()
    names = core_circuit.parameters
    name_to_idx = {n: i for i, n in enumerate(names)}
    ry_idx = np.array([name_to_idx[f"heal_core_ry_{q}"] for q in active_qubits], dtype=np.intp)
    rz_idx = np.array([name_to_idx[f"heal_core_rz_{q}"] for q in active_qubits], dtype=np.intp)
    const_term, compiled_terms = _compile_product_observable(active_qubits, obs)

    rng = np.random.default_rng(19)
    vecs = rng.uniform(-math.pi, math.pi, size=(12, len(names)))
    batch_vals = _eval_product_core_batch(vecs, ry_idx, rz_idx, const_term, compiled_terms)
    for i in range(vecs.shape[0]):
        single_val = _eval_product_core_single(
            vecs[i], ry_idx, rz_idx, const_term, compiled_terms
        )
        b = {n: float(vecs[i, j]) for j, n in enumerate(names)}
        ref_val = float(np.real(dense_expectation(core_circuit, obs, b)))
        assert abs(single_val - ref_val) < 1e-13
        assert abs(float(batch_vals[i]) - ref_val) < 1e-13


def test_diagnose_compact_lightcone_matches_full_adjoint() -> None:
    # 6 qubits with local 2-qubit observable and parameter reuse across lightcone boundary.
    cb = oq.CircuitBuilder(6)
    shared = oq.Parameter("shared")
    for q in range(6):
        cb.ry(oq.Parameter(f"a_{q}"), q)
    cb.cx(0, 1).cx(2, 3).cx(4, 5)
    cb.rz(shared, 0).rz(shared, 5)
    cb.barrier()
    cb.id(1)
    cb.ry(oq.Parameter("b_0"), 0).ry(oq.Parameter("b_4"), 4)
    circuit = cb.build()

    obs = oq.Hamiltonian((oq.PauliString("ZZIIII", 0.7), oq.PauliString("XIIIIII"[:6], -0.4)))
    rng = np.random.default_rng(101)
    bindings = {n: float(rng.uniform(-1.0, 1.0)) for n in circuit.parameters}

    compiler = SelfHealingAnsatzCompiler()
    diag = compiler.diagnose(circuit, obs, bindings, n_probes=8, seed=42)
    assert isinstance(diag, TrainabilityDiagnosis)
    assert diag.prunable_gates > 0
    assert diag.lightcone_gates < diag.num_operations

    # Recompute probe gradients on full unpruned circuit via AdjointPlan.
    param_names = circuit.parameters
    rng_p = np.random.default_rng(42)
    base_vec = np.array([bindings[n] for n in param_names], dtype=np.float64)
    deltas = rng_p.normal(0.0, compiler.probe_radius, size=(7, len(param_names)))
    probe_matrix = np.vstack([base_vec[None, :], base_vec[None, :] + deltas])
    probe_bindings = {n: probe_matrix[:, i] for i, n in enumerate(param_names)}
    ref_grads = np.asarray(
        AdjointPlan(circuit, (obs,)).vjp(probe_bindings, np.ones((8, 1), dtype=np.float64)),
        dtype=np.float64,
    )
    ref_var = float(np.mean(np.var(ref_grads, axis=0, ddof=1)))
    ref_norm = float(np.mean(np.linalg.norm(ref_grads, axis=1)))
    ref_sq = float(np.mean(ref_grads**2))

    assert abs(diag.local_grad_variance - ref_var) < 1e-12
    assert abs(diag.mean_grad_norm - ref_norm) < 1e-12
    assert abs(diag.mean_sq_grad - ref_sq) < 1e-12
    diag_dict = diag.to_dict()
    assert diag_dict["num_qubits"] == 6
    assert diag_dict["prunable_gates"] == diag.prunable_gates


def test_heal_strategies_and_edge_cases() -> None:
    c6, p6 = _build_hea(6, 3, seed=55)
    obs6 = oq.PauliString("ZZIIII", 1.0)
    compiler = SelfHealingAnsatzCompiler()

    for strat in ("lightcone_prune", "identity_block", "auto"):
        report = compiler.heal(c6, obs6, p6, strategy=strat, seed=42)
        assert isinstance(report, HealingReport)
        assert report.requested_strategy == strat
        assert report.semantics_preserved is True
        ref_before = float(np.real(dense_expectation(c6, obs6, p6)))
        ref_after = float(np.real(dense_expectation(report.healed_circuit, obs6, report.healed_params)))
        assert abs(report.expectation_before - ref_before) < 1e-12
        assert abs(report.expectation_after - ref_after) < 1e-12
        assert abs(report.expectation_error - abs(ref_after - ref_before)) < 1e-12
        rep_dict = report.to_dict()
        assert rep_dict["strategy_applied"] == report.strategy_applied

    # Zero-parameter circuit with prunable gates.
    c_zero = oq.Circuit(4).h(0).cx(0, 1).h(2).cx(2, 3)
    obs_zero = oq.PauliString("ZZII", 1.0)
    rep_zero = compiler.heal(c_zero, obs_zero, None, strategy="auto", seed=42)
    assert rep_zero.strategy_applied == "lightcone_prune"
    assert rep_zero.gates_pruned == 2
    assert rep_zero.semantics_preserved is True

    # Pure identity observable (empty support).
    c_id, p_id = _build_hea(3, 1, seed=9)
    obs_id = oq.PauliString("III", 2.5)
    rep_id = compiler.heal(c_id, obs_id, p_id, strategy="identity_block", seed=42)
    assert abs(rep_id.expectation_before - 2.5) < 1e-12
    assert abs(rep_id.expectation_after - 2.5) < 1e-12
    assert rep_id.semantics_preserved is True


def test_validation_errors() -> None:
    with pytest.raises(ValidationError):
        SelfHealingAnsatzCompiler(risk_threshold=1.0)
    with pytest.raises(ValidationError):
        SelfHealingAnsatzCompiler(probe_radius=0.0)
    with pytest.raises(ValidationError):
        SelfHealingAnsatzCompiler(qfim_tol=-1.0)

    compiler = SelfHealingAnsatzCompiler()
    c_meas = oq.Circuit(2, num_clbits=1).h(0).measure(0, 0)
    with pytest.raises(ValidationError):
        compiler.diagnose(c_meas, oq.PauliString("ZI", 1.0), {})

    c2 = oq.Circuit(2).ry(oq.Parameter("a"), 0)
    with pytest.raises(ValidationError):
        compiler.diagnose(c2, oq.PauliString("ZII", 1.0), {"a": 0.1})
    with pytest.raises(ValidationError):
        compiler.diagnose(c2, oq.PauliString("ZI", 1.0), None)
    with pytest.raises(ValidationError):
        compiler.heal(c2, oq.PauliString("ZI", 1.0), {"a": 0.1}, strategy="invalid")


def test_unlimited_qubit_structural_surgery_1200_qubits() -> None:
    n_qubits = 1200
    cb = oq.CircuitBuilder(n_qubits)
    for d in range(4):
        for q in range(n_qubits):
            cb.ry(oq.Parameter(f"ry_{d}_{q}"), q)
        for q in range(0, n_qubits - 1, 2):
            cb.cx(q, q + 1)
    circuit = cb.build()
    obs = oq.SparseHamiltonian(
        (
            oq.SparsePauliString(n_qubits, ((0, "Z"), (1, "Z")), 1.0),
            oq.SparsePauliString(n_qubits, ((0, "X"),), 0.5),
        )
    )

    compiler = SelfHealingAnsatzCompiler()
    t0 = time.perf_counter()
    mask = compiler.backward_lightcone_mask(circuit, obs)
    pruned, pruned_count = _prune_lightcone_circuit(circuit, obs, mask=mask)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    assert sum(mask) == 12
    assert len(pruned.operations) == 12
    assert pruned_count == len(circuit.operations) - 12
    assert elapsed_ms < 200.0

    # Analytical product-state core calibration also scales to 1,200 qubits with zero 2^n state.
    t1 = time.perf_counter()
    core_params, residual = compiler._calibrate_core_params(
        None, (0, 1), obs, 0.75, np.random.default_rng(42)
    )
    calib_ms = (time.perf_counter() - t1) * 1e3
    assert len(core_params) == 4
    assert residual < 1e-12
    assert calib_ms < 50.0


def test_performance_diagnose_and_heal_workloads() -> None:
    compiler = SelfHealingAnsatzCompiler()
    c8, p8 = _build_hea(8, 4, seed=123)
    obs8 = oq.PauliString("ZZ" + "I" * 6, 1.0)

    t0 = time.perf_counter()
    diag8 = compiler.diagnose(c8, obs8, p8, n_probes=8, seed=42)
    diag8_ms = (time.perf_counter() - t0) * 1e3
    assert diag8.num_parameters == 64
    assert diag8.prunable_gates == 42
    assert diag8_ms < 500.0

    t0_p, t1_p, t2_p = oq.Parameter("t0"), oq.Parameter("t1"), oq.Parameter("t2")
    c_ghz = oq.Circuit(3).h(0).cx(0, 1).cx(1, 2).ry(t0_p, 0).ry(t1_p, 1).ry(t2_p, 2)
    h_ghz = oq.Hamiltonian(
        (oq.PauliString("XXX", 1.0), oq.PauliString("ZZI", 1.0), oq.PauliString("IZZ", 1.0))
    )
    t1 = time.perf_counter()
    rep_ghz = compiler.heal(
        c_ghz, h_ghz, {"t0": 0.0, "t1": 0.0, "t2": 0.0}, strategy="identity_block", seed=42
    )
    ghz_ms = (time.perf_counter() - t1) * 1e3
    assert rep_ghz.semantics_preserved is True
    assert rep_ghz.expectation_error < 1e-8
    assert ghz_ms < 1000.0
