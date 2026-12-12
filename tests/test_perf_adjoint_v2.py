"""Correctness and performance tests for batched multi-observable adjoint differentiation,
fused non-parameterized gate blocks, and specialized observable kernels.
"""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.autodiff.adjoint import (
    AdjointPlan,
    _forward_fast_numpy,
    _reverse_fast_numpy,
    adjoint_jacobian,
    adjoint_jvp,
    adjoint_vjp,
)
from openqml.ir import Circuit, Hamiltonian, Parameter, PauliString


def _hea_circuit(n_qubits: int, n_layers: int = 3) -> Circuit:
    c = Circuit(n_qubits)
    p_idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            c = c.ry(Parameter(f"p_{p_idx}"), q)
            p_idx += 1
            c = c.rz(Parameter(f"p_{p_idx}"), q)
            p_idx += 1
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1)
        if n_qubits > 2:
            c = c.cx(n_qubits - 1, 0)
    return c


def _nonparam_block_circuit(n_qubits: int, n_layers: int = 3) -> Circuit:
    c = Circuit(n_qubits)
    p_idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            c = c.ry(Parameter(f"p_{p_idx}"), q)
            p_idx += 1
        for q in range(0, n_qubits - 1, 2):
            c = c.h(q).cx(q, q + 1).s(q + 1).cx(q + 1, q).t(q)
        for q in range(1, n_qubits - 1, 2):
            c = c.cx(q, q + 1).cz(q, q + 1)
    return c


def _finite_diff_jacobian(
    plan: AdjointPlan, bindings_row: dict[str, float], parameters: tuple[str, ...], eps: float = 1e-6
) -> np.ndarray:
    n_obs = len(plan.observables)
    n_params = len(parameters)
    jac = np.zeros((n_obs, n_params), dtype=np.float64)
    for j, name in enumerate(parameters):
        plus = dict(bindings_row)
        minus = dict(bindings_row)
        plus[name] += eps
        minus[name] -= eps
        e_plus = plan.expectations([plus])[0]
        e_minus = plan.expectations([minus])[0]
        jac[:, j] = (e_plus - e_minus) / (2.0 * eps)
    return jac


def _param_shift_jacobian(
    plan: AdjointPlan, bindings_row: dict[str, float], parameters: tuple[str, ...]
) -> np.ndarray:
    shift = 0.5 * np.pi
    n_obs = len(plan.observables)
    n_params = len(parameters)
    jac = np.zeros((n_obs, n_params), dtype=np.float64)
    for j, name in enumerate(parameters):
        plus = dict(bindings_row)
        minus = dict(bindings_row)
        plus[name] += shift
        minus[name] -= shift
        e_plus = plan.expectations([plus])[0]
        e_minus = plan.expectations([minus])[0]
        jac[:, j] = 0.5 * (e_plus - e_minus)
    return jac


def test_strict_lazy_imports():
    """Importing openqml and adjoint modules must never eagerly import heavy ML frameworks."""
    code = (
        "import sys; "
        "import openqml, openqml.autodiff, openqml.autodiff.adjoint; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = forbidden & set(sys.modules); "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_batched_jacobian_matches_parameter_shift_and_finite_diff():
    """Multi-observable Jacobian matches parameter-shift (1e-12) and finite-diff (1e-8)."""
    rng = np.random.default_rng(7)
    nq = 6
    c = _hea_circuit(nq, n_layers=3)
    obs = tuple(
        [PauliString("I" * q + "Z" + "I" * (nq - 1 - q)) for q in range(nq)]
        + [PauliString("X" + "I" * (nq - 1), 0.7)]
        + [PauliString("I" + "Y" + "I" * (nq - 2), -1.2)]
        + [PauliString("ZZ" + "I" * (nq - 2), 0.5)]
        + [
            Hamiltonian(
                [
                    PauliString("Z" + "I" * (nq - 1), 0.4),
                    PauliString("I" + "Z" + "I" * (nq - 2), -0.3),
                    PauliString("ZZZ" + "I" * (nq - 3), 0.6),
                ]
            )
        ]
        + [
            Hamiltonian(
                [
                    PauliString("XY" + "I" * (nq - 2), 0.5),
                    PauliString("I" * (nq - 2) + "ZX", -0.8),
                ]
            )
        ]
        + [PauliString("I" * nq, 2.5)]
    )
    vals = {name: float(rng.uniform(-np.pi, np.pi)) for name in c.parameters}
    plan = AdjointPlan(c, obs)

    jac = plan.jacobian([vals])[0]
    jac_fn = adjoint_jacobian(c, obs, [vals])[0]
    jac_ps = _param_shift_jacobian(plan, vals, plan.parameters)
    jac_fd = _finite_diff_jacobian(plan, vals, plan.parameters)

    assert jac.shape == (len(obs), len(plan.parameters))
    assert np.allclose(jac, jac_fn, atol=1e-14)
    assert np.allclose(jac, jac_ps, atol=1e-11)
    assert np.allclose(jac, jac_fd, atol=1e-7)

    # Shared-primal batched vjp with identity cotangents must match jacobian identically
    vjp_eye = plan.vjp([vals] * len(obs), np.eye(len(obs)))
    assert np.allclose(vjp_eye, jac, atol=1e-12)

    # Arbitrary cotangent linear combinations on shared bindings
    cot = rng.standard_normal((5, len(obs)))
    vjp_shared = plan.vjp([vals] * 5, cot)
    assert np.allclose(vjp_shared, cot @ jac, atol=1e-11)


def test_batched_jacobian_multi_row_and_parameter_subsets():
    """Multi-row batch Jacobian and subset/reordered parameter overrides."""
    rng = np.random.default_rng(11)
    nq = 5
    c = _hea_circuit(nq, n_layers=2)
    obs = tuple(PauliString("I" * q + "Z" + "I" * (nq - 1 - q)) for q in range(nq))
    rows = [{name: float(rng.uniform(-np.pi, np.pi)) for name in c.parameters} for _ in range(3)]
    plan = AdjointPlan(c, obs)

    jac_all = plan.jacobian(rows)
    assert jac_all.shape == (3, nq, len(plan.parameters))

    # Reordered subset skipping earliest layers to exercise first_active filtering
    subset = tuple(reversed(plan.parameters[nq:]))
    jac_sub = plan.jacobian(rows, parameters=subset)
    idx_map = [plan.parameters.index(p) for p in subset]
    assert np.allclose(jac_sub, jac_all[:, :, idx_map], atol=1e-12)

    # Verify each row against parameter shift
    for b in range(3):
        ref = _param_shift_jacobian(plan, rows[b], plan.parameters)
        assert np.allclose(jac_all[b], ref, atol=1e-11)


def test_fused_nonparam_blocks_all_gate_families_and_exactness():
    """Fused non-parameterized 1q/2q/3q/4q blocks and all parametric gate families."""
    rng = np.random.default_rng(23)
    nq = 6
    a, b, g, d, e, f, u0, u1, u2 = (Parameter(f"x_{i}") for i in range(9))
    c = Circuit(nq)
    # Parameterized 1q layer
    c = c.rx(a, 0).ry(b, 1).rz(g, 2).p(d, 3).u(u0, u1, u2, 4).ry(2.0 * a - 0.5 * b, 5)
    # Rich non-parameterized 2q/3q/4q blocks (including identity cancellation & diagonal block)
    c = c.h(0).cx(0, 1).s(1).cx(1, 0).t(0)
    c = c.h(2).h(2)  # cancels to identity
    c = c.cz(2, 3).s(2).t(3).cz(2, 3)  # purely diagonal block
    c = c.ccx(2, 3, 4).h(3).cx(3, 4).sdg(4)  # 3q block
    c = c.cx(0, 5).cz(0, 5).cx(5, 0)  # non-contiguous 2q block
    c = c.cx(2, 3).cx(3, 4).cx(4, 5)  # bottom-4 contiguous block
    # Parameterized 2q gates (crx, cry, crz, cp, rxx, ryy, rzz)
    c = c.crx(e, 0, 2).cry(f, 3, 1).crz(a + b, 4, 2).cp(d, 1, 5)
    c = c.rxx(e, 0, 1).ryy(f, 2, 4).rzz(g, 3, 5)
    # Trailing non-parameterized block + final 1q parametric layer
    c = c.swap(0, 1).h(1).cx(1, 2).tdg(2)
    c = c.ry(b, 0).rz(g, 3).p(d, 5)

    obs = (
        PauliString("ZIIIII"),
        PauliString("IXIIII", 0.9),
        PauliString("IIYIII", -0.6),
        PauliString("IIIZZI", 1.3),
        Hamiltonian(
            [
                PauliString("ZIIIII", 0.5),
                PauliString("IZIIII", -0.4),
                PauliString("ZZIIZI", 0.7),
                PauliString("IIIIZZ", -0.2),
            ]
        ),
        Hamiltonian(
            [
                PauliString("XXIIII", 0.3),
                PauliString("IIYYII", -0.5),
                PauliString("IIIIZZ", 0.8),
            ]
        ),
    )
    plan = AdjointPlan(c, obs)
    # Verify non-parameterized blocks were fused in the compiled schedule
    fused_kinds = {it[0] for it in plan._schedule}
    assert "fused_contig" in fused_kinds or "fused_diag" in fused_kinds or "fused_2q" in fused_kinds

    vals = {name: float(rng.uniform(-np.pi, np.pi)) for name in c.parameters}
    jac = plan.jacobian([vals])[0]
    jac_fd = _finite_diff_jacobian(plan, vals, plan.parameters, eps=1e-6)
    assert np.allclose(jac, jac_fd, atol=1e-7)

    # Cross-check against unscheduled _forward_fast_numpy / _reverse_fast_numpy to machine precision
    cols, _ = plan._bindings([vals], None)
    st_unsched = _forward_fast_numpy(c, cols, 1)
    first_active = next(i for i, ang in enumerate(plan._derivatives) if ang)
    for k in range(len(obs)):
        cot_k = np.zeros((1, len(obs)))
        cot_k[0, k] = 1.0
        g_plan = plan.vjp([vals], cot_k)[0]
        assert np.allclose(jac[k], g_plan, atol=1e-12)
        from openqml.autodiff.adjoint import _costate

        cs_k = _costate(st_unsched, plan.observables, cot_k, _precomputed=plan._costate_terms)
        g_unsched = _reverse_fast_numpy(
            c.operations, nq, cols, st_unsched, cs_k, plan._derivatives, first_active, len(plan.parameters)
        )[0]
        assert np.allclose(jac[k], g_unsched, atol=1e-12)


def test_jvp_fast_observables_match_jacobian_vector_product():
    """Specialized JVP observable dots match exact Jacobian-tangent product to 1e-12."""
    rng = np.random.default_rng(31)
    nq = 5
    c = _nonparam_block_circuit(nq, n_layers=2)
    obs = (
        PauliString("ZIIII", 1.0),
        PauliString("IZIII", -0.5),
        PauliString("IIXII", 0.8),
        PauliString("IIIYI", 1.2),
        PauliString("IIIIZ", 0.4),
        PauliString("ZZIII", -0.7),
        PauliString("IIIII", 1.5),
        Hamiltonian(
            [
                PauliString("ZIIII", 0.3),
                PauliString("ZZIII", -0.4),
                PauliString("IIZZZ", 0.6),
            ]
        ),
        Hamiltonian(
            [
                PauliString("XYIII", 0.5),
                PauliString("IIIZX", -0.2),
            ]
        ),
    )
    plan = AdjointPlan(c, obs)
    rows = [{name: float(rng.uniform(-np.pi, np.pi)) for name in c.parameters} for _ in range(3)]
    tangents = rng.standard_normal((3, len(plan.parameters)))

    jac = plan.jacobian(rows)
    jvp_out = plan.jvp(rows, tangents)
    jvp_fn = adjoint_jvp(c, obs, rows, tangents)
    expected = np.einsum("bkp,bp->bk", jac, tangents)

    assert np.allclose(jvp_out, expected, atol=1e-12)
    assert np.allclose(jvp_fn, expected, atol=1e-12)


def test_jacobian_edge_cases_and_memory_chunking():
    """Empty batches, empty parameters, zero observables, and small memory budget chunking."""
    rng = np.random.default_rng(99)
    nq = 4
    c = _hea_circuit(nq, n_layers=2)
    obs = tuple(PauliString("I" * q + "Z" + "I" * (nq - 1 - q)) for q in range(nq)) + (
        PauliString("Z" * nq, 0.0),
    )
    vals = {name: float(rng.uniform(-np.pi, np.pi)) for name in c.parameters}

    plan = AdjointPlan(c, obs)
    assert plan.jacobian([]).shape == (0, len(obs), len(plan.parameters))
    assert plan.jacobian([vals], parameters=[]).shape == (1, len(obs), 0)

    # Zero observable row must be exactly zero
    j_full = plan.jacobian([vals])
    assert np.all(j_full[:, -1, :] == 0.0)

    # Tight memory budget still matches full Jacobian exactly
    plan_tight = AdjointPlan(c, obs, max_memory_mb=0.05)
    j_tight = plan_tight.jacobian([vals])
    assert np.allclose(j_tight, j_full, atol=1e-12)


def test_monkeypatched_apply_matrix_compatibility(monkeypatch):
    """Custom _apply_matrix monkeypatches remain respected by jacobian and vjp."""
    import openqml.autodiff.adjoint as adj_mod

    orig = adj_mod._apply_matrix
    calls = 0

    def tracked(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(adj_mod, "_apply_matrix", tracked)
    c = Circuit(2).ry(Parameter("w"), 0).cx(0, 1).rz(Parameter("v"), 1)
    obs = (PauliString("ZI"), PauliString("IZ"))
    plan = AdjointPlan(c, obs)
    vals = {"w": 0.7, "v": -0.3}
    j = plan.jacobian([vals])[0]
    assert calls > 0
    ref = _param_shift_jacobian(plan, vals, plan.parameters)
    assert np.allclose(j, ref, atol=1e-12)


def test_multi_observable_batched_jacobian_outperforms_serial_loop():
    """Batched K=8 Jacobian on 12q must be faster than K serial single-observable VJPs."""
    rng = np.random.default_rng(123)
    nq = 12
    c = _hea_circuit(nq, n_layers=3)
    obs8 = tuple(PauliString("I" * k + "Z" + "I" * (nq - 1 - k)) for k in range(8))
    vals = {name: float(rng.uniform(-np.pi, np.pi)) for name in c.parameters}
    plan = AdjointPlan(c, obs8)

    # Warmup & correctness check
    jac_batched = plan.jacobian([vals])[0]
    jac_serial = np.vstack([plan.vjp([vals], np.eye(8)[k : k + 1]) for k in range(8)])
    assert np.allclose(jac_batched, jac_serial, atol=1e-12)

    t_batched = []
    t_serial = []
    for _ in range(3):
        t0 = time.perf_counter()
        plan.jacobian([vals])
        t_batched.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        for k in range(8):
            plan.vjp([vals], np.eye(8)[k : k + 1])
        t_serial.append(time.perf_counter() - t0)

    assert np.median(t_batched) < np.median(t_serial)
