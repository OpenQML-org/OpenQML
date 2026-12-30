"""Correctness, equivalence, scaling, and performance tests for QNAS and circuit pruning."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.autodiff import adjoint_vjp
from openqml.ir import Circuit, Parameter
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.qml import qnas as qnas_mod
from openqml.qml.qnas import (
    DifferentiableQuantumNAS,
    QNASConfig,
    QuantumCircuitPruner,
    _circuit_structural_metrics,
    _CompiledObservable,
)
from openqml.sim import expectation, expectations_batch, statevector


def _reference_eval_candidates(
    nas: DifferentiableQuantumNAS,
    X: np.ndarray | None,
    y: np.ndarray | None,
    obs,
    probs_1q: np.ndarray,
    probs_ent: np.ndarray,
    *,
    encode_features: bool,
    need_theta_grad: bool,
) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
    """Unbatched reference candidate evaluator using expectations_batch and adjoint_vjp."""
    base_1q = np.argmax(probs_1q, axis=-1)
    base_ent = np.argmax(probs_ent, axis=-1)
    slots = []
    for layer in range(nas.config.n_layers):
        for q in range(nas.config.n_qubits):
            cands = []
            for k in range(len(nas.config.single_qubit_ops)):
                c1 = base_1q.copy()
                c1[layer, q] = k
                circ = nas._build_circuit(c1, base_ent, encode_features=encode_features)
                cands.append((k, circ, float(probs_1q[layer, q, k])))
            slots.append(("1q", (layer, q), cands))
        cands_e = []
        for k in range(len(nas.config.entangler_ops)):
            ce = base_ent.copy()
            ce[layer] = k
            circ = nas._build_circuit(base_1q, ce, encode_features=encode_features)
            cands_e.append((k, circ, float(probs_ent[layer, k])))
        slots.append(("ent", (layer,), cands_e))

    num_slots = len(slots)
    n_samples = 1 if X is None else X.shape[0]
    slot_exps = []
    y_hat = np.zeros(n_samples, dtype=float)
    for _, _, cands in slots:
        slot_pred = np.zeros(n_samples, dtype=float)
        recs = []
        for k, circ, prob in cands:
            batch = nas._make_bindings_batch(X, circ)
            exps = np.asarray(expectations_batch(circ, [obs], batch), dtype=float).reshape(-1)
            slot_pred += prob * exps
            recs.append((k, circ, prob, exps))
        y_hat += slot_pred / float(num_slots)
        slot_exps.append(recs)

    if y is None:
        loss = float(y_hat[0])
        dL_dy = np.ones(1, dtype=float)
    else:
        diff = y_hat - y
        loss = float(np.mean(diff**2))
        dL_dy = (2.0 / float(n_samples)) * diff

    if nas.config.l2_reg > 0.0:
        theta_vec = np.array(list(nas.theta.values()), dtype=float)
        loss += 0.5 * float(nas.config.l2_reg) * float(np.dot(theta_vec, theta_vec))

    grad_theta = {k: 0.0 for k in nas.theta}
    grad_p_1q = np.zeros_like(probs_1q)
    grad_p_ent = np.zeros_like(probs_ent)
    for (kind, idx, _), recs in zip(slots, slot_exps, strict=False):
        for k, circ, prob, exps in recs:
            g_p = float(np.dot(dL_dy, exps)) / float(num_slots)
            if kind == "1q":
                grad_p_1q[idx[0], idx[1], k] = g_p
            else:
                grad_p_ent[idx[0], k] = g_p
            if need_theta_grad and prob > 0.0:
                trainable = [p for p in circ.parameters if p in nas.theta]
                if trainable:
                    batch = nas._make_bindings_batch(X, circ)
                    cotangents = [
                        [float(dL_dy[i] * prob / float(num_slots))] for i in range(n_samples)
                    ]
                    vjp = np.asarray(
                        adjoint_vjp(circ, [obs], batch, cotangents, parameters=trainable),
                        dtype=float,
                    )
                    if vjp.ndim == 1:
                        vjp = vjp.reshape(n_samples, len(trainable))
                    summed = np.sum(vjp, axis=0)
                    for j, pname in enumerate(trainable):
                        grad_theta[pname] += float(summed[j])

    if need_theta_grad and nas.config.l2_reg > 0.0:
        for pname, val in nas.theta.items():
            grad_theta[pname] += float(nas.config.l2_reg) * float(val)
    return loss, grad_theta, grad_p_1q, grad_p_ent


def test_qnas_lazy_imports_subprocess() -> None:
    """Importing openqml, openqml.qml, and openqml.qml.qnas must not load heavy ML frameworks."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.qml\n"
        "import openqml.qml.qnas\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'\n"
    )
    env = dict(os.environ)
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.parametrize(
    "obs",
    [
        PauliString("ZZZ"),
        PauliString("XYZ", 0.75),
        Hamiltonian((PauliString("ZIZ", 0.5), PauliString("XYI", -0.8), PauliString("YYY", 0.3))),
        SparsePauliString(3, ((0, "Y"), (2, "X")), -0.6),
        SparseHamiltonian(
            (
                SparsePauliString(3, ((0, "Z"), (1, "Z")), 0.9),
                SparsePauliString(3, ((1, "Y"), (2, "Y")), 0.4),
            )
        ),
    ],
)
def test_compiled_observable_exact_equivalence(obs) -> None:
    circ = (
        Circuit(3)
        .rx(0.4, 0)
        .ry(0.7, 1)
        .rz(1.1, 2)
        .cx(0, 1)
        .cx(1, 2)
        .rzz(0.6, 0, 1)
        .cz(1, 2)
        .ry(-0.5, 0)
    )
    sv = np.asarray(statevector(circ), dtype=np.complex128)
    compiled = _CompiledObservable(obs, 3)
    got = float(compiled.expectation(sv))
    ref = float(expectation(circ, obs))
    assert np.isclose(got, ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("n_qubits", [1, 2, 3])
def test_eval_candidates_exact_equivalence_vqe_and_supervised(n_qubits: int) -> None:
    obs = PauliString("Y" * n_qubits) if n_qubits < 3 else Hamiltonian(
        (PauliString("ZZI", 0.6), PauliString("IXY", -0.4))
    )
    cfg = QNASConfig(n_qubits=n_qubits, n_layers=2, steps=5, l2_reg=0.02, seed=19)
    nas = DifferentiableQuantumNAS(cfg, observable=obs)
    rng = np.random.default_rng(99)
    nas.alpha_1q = rng.normal(scale=0.5, size=nas.alpha_1q.shape)
    nas.alpha_ent = rng.normal(scale=0.5, size=nas.alpha_ent.shape)
    probs = nas.current_probs(tau=0.7)
    p1q, pent = probs["single_qubit"], probs["entangler"]

    # VQE mode
    loss, g_th, g_p1, g_pe = nas._eval_candidates(
        None, None, obs, p1q, pent, encode_features=False, need_theta_grad=True
    )
    r_loss, r_gth, r_gp1, r_gpe = _reference_eval_candidates(
        nas, None, None, obs, p1q, pent, encode_features=False, need_theta_grad=True
    )
    assert np.isclose(loss, r_loss, atol=1e-12)
    assert np.allclose(g_p1, r_gp1, atol=1e-12)
    assert np.allclose(g_pe, r_gpe, atol=1e-12)
    for k in nas.theta:
        assert np.isclose(g_th[k], r_gth[k], atol=1e-11), f"mismatch on {k}: {g_th[k]} vs {r_gth[k]}"

    # Supervised mode with n_feats > n_qubits to cover mean pooling feature encoding
    X = rng.uniform(-np.pi, np.pi, size=(5, n_qubits + 2))
    y = rng.uniform(-1.0, 1.0, size=(5,))
    loss_s, g_th_s, g_p1_s, g_pe_s = nas._eval_candidates(
        X, y, obs, p1q, pent, encode_features=True, need_theta_grad=True
    )
    r_loss_s, r_gth_s, r_gp1_s, r_gpe_s = _reference_eval_candidates(
        nas, X, y, obs, p1q, pent, encode_features=True, need_theta_grad=True
    )
    assert np.isclose(loss_s, r_loss_s, atol=1e-12)
    assert np.allclose(g_p1_s, r_gp1_s, atol=1e-12)
    assert np.allclose(g_pe_s, r_gpe_s, atol=1e-12)
    for k in nas.theta:
        assert np.isclose(g_th_s[k], r_gth_s[k], atol=1e-11)


def test_deduplication_and_plan_caching() -> None:
    # 2 qubits: cx_ring and cx_linear are isomorphic; base architecture is shared across slots
    cfg2 = QNASConfig(n_qubits=2, n_layers=2, steps=4, seed=3)
    nas2 = DifferentiableQuantumNAS(cfg2)
    base_1q = np.zeros((2, 2), dtype=int)
    base_ent = np.zeros((2,), dtype=int)  # cx_ring
    plan1 = nas2._get_candidate_plan(base_1q, base_ent)
    plan2 = nas2._get_candidate_plan(base_1q, base_ent)
    assert plan1 is plan2
    # Total slot-candidate pairs = 2 * (2*4 + 4) = 24
    # Unique: 1 base + 4*(4-1) 1q mutations + 2*(4-2) non-isomorphic ent mutations = 1 + 12 + 4 = 17
    assert plan1.unique_c1.shape[0] == 17

    # 1 qubit: all entanglers are empty (isomorphic to base)
    cfg1 = QNASConfig(n_qubits=1, n_layers=2, steps=4, seed=3)
    nas1 = DifferentiableQuantumNAS(cfg1)
    plan_1q = nas1._get_candidate_plan(np.zeros((2, 1), dtype=int), np.zeros((2,), dtype=int))
    # Unique: 1 base + 2*(4-1) 1q mutations = 7
    assert plan_1q.unique_c1.shape[0] == 7


def test_fallback_path_matches_dense_path(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = QNASConfig(n_qubits=2, n_layers=2, steps=3, inner_steps=1, seed=13)
    obs = PauliString("XY")
    nas_dense = DifferentiableQuantumNAS(cfg, observable=obs)
    rep_dense = nas_dense.search()

    monkeypatch.setattr(DifferentiableQuantumNAS, "_dense_workspace_fits", lambda *args, **kwargs: False)
    nas_fallback = DifferentiableQuantumNAS(cfg, observable=obs)
    rep_fallback = nas_fallback.search()

    assert np.allclose(rep_dense.train_losses, rep_fallback.train_losses, atol=1e-11)
    assert np.allclose(rep_dense.val_losses, rep_fallback.val_losses, atol=1e-11)
    assert rep_dense.selected_ops == rep_fallback.selected_ops
    for k in rep_dense.theta:
        assert np.isclose(rep_dense.theta[k], rep_fallback.theta[k], atol=1e-11)


def test_large_scale_1000_qubit_export_and_structural_metrics() -> None:
    """Single-shot circuit export and O(G) structural metrics scale cleanly to 1,000+ qubits."""
    cfg = QNASConfig(n_qubits=1000, n_layers=4, steps=1, seed=42)
    nas = DifferentiableQuantumNAS(cfg)

    t0 = time.perf_counter()
    circ = nas.export_circuit(encode_features=True)
    elapsed = time.perf_counter() - t0

    gate_count, two_q_count, depth = _circuit_structural_metrics(circ)
    # 1000 feature ry + 4 * (1000 rx + 1000 cx_ring) = 9000 gates, 4000 2q gates
    assert gate_count == 9000
    assert two_q_count == 4000
    assert depth > 0
    assert elapsed < 1.0

    # Verify bind_params=True with encode_features=True leaves only __x_* unbound
    circ_bound = nas.export_circuit(encode_features=True, bind_params=True)
    assert len(circ_bound.operations) == 9000
    assert all(p.startswith("__x_") for p in circ_bound.parameters)
    assert len(circ_bound.parameters) == 1000


def test_pruner_magnitude_skips_adjoint_and_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0, t1, t2, t3 = Parameter("t0"), Parameter("t1"), Parameter("t2"), Parameter("t3")
    circ = Circuit(3).ry(t0, 0).rx(t1, 1).cx(0, 1).rz(t2, 2).cz(1, 2).ry(t3, 2)
    params = {"t0": 1.1, "t1": 0.002, "t2": 2 * np.pi - 0.001, "t3": 0.7}
    obs = Hamiltonian((PauliString("ZZI", 0.5), PauliString("IXY", -0.7)))

    def _fail_adjoint(*args, **kwargs):
        raise AssertionError("adjoint_vjp should not be called for strategy='magnitude'")

    monkeypatch.setattr(qnas_mod, "adjoint_vjp", _fail_adjoint)
    pruner = QuantumCircuitPruner(angle_threshold=1e-2, strategy="magnitude")
    rep = pruner.prune(circ, params, obs)

    assert rep.pruned_indices == (1, 3)
    assert rep.kept_indices == (0, 2, 4, 5)
    sv_orig = np.asarray(statevector(circ, params), dtype=np.complex128)
    sv_pruned = np.asarray(statevector(rep.pruned_circuit, rep.rebound_params), dtype=np.complex128)
    ref_fid = float(min(1.0, max(0.0, np.abs(np.vdot(sv_orig, sv_pruned)) ** 2)))
    ref_drift = abs(
        float(expectation(circ, obs, params))
        - float(expectation(rep.pruned_circuit, obs, rep.rebound_params))
    )
    assert np.isclose(rep.state_fidelity, ref_fid, atol=1e-12)
    assert np.isclose(rep.expectation_drift, ref_drift, atol=1e-12)

    # No-op prune (nothing pruned) returns exact fidelity=1.0, drift=0.0
    pruner_strict = QuantumCircuitPruner(angle_threshold=1e-6, strategy="magnitude")
    rep_noop = pruner_strict.prune(circ, params, obs)
    assert rep_noop.pruned_indices == ()
    assert rep_noop.state_fidelity == 1.0
    assert rep_noop.expectation_drift == 0.0


def test_qnas_search_performance_regression_guard() -> None:
    cfg = QNASConfig(n_qubits=3, n_layers=2, steps=15, inner_steps=2, seed=7)
    t0 = time.perf_counter()
    rep = DifferentiableQuantumNAS(cfg, observable=PauliString("ZZZ")).search()
    elapsed = time.perf_counter() - t0
    assert rep.val_losses[-1] < rep.val_losses[0]
    assert elapsed < 1.0
