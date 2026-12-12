"""Correctness, equivalence, lazy-import, and performance tests for openqml.qml.sequence."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml._math import sigmoid as _sigmoid
from openqml._math import softplus as _softplus
from openqml.qml.sequence import (
    HamiltonianSSMParams,
    HamiltonianSSMPlan,
    QuantumLinearAttentionPlan,
    UnitarySpectralSSMLayer,
    build_torch_hamiltonian_ssm,
)


def _reference_phi1(z: np.ndarray) -> np.ndarray:
    small = np.abs(z) < 1e-4
    z_safe = np.where(small, 1.0 + 0.0j, z)
    exact = np.expm1(z_safe) / z_safe
    taylor = 1.0 + 0.5 * z + (z * z) / 6.0 + (z * z * z) / 24.0
    return np.where(small, taylor, exact)


def _reference_zoh_diag_forward(
    x: np.ndarray,
    params: HamiltonianSSMParams,
    damping_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    unbatched = arr.ndim == 2
    if unbatched:
        arr = arr[None, :, :]
    bsz, seq_len, d_model = arr.shape
    d_state = params.w_delta.shape[1]

    delta = _softplus(arr @ params.w_delta + params.b_delta)
    omega = arr @ params.w_omega + params.b_omega
    gamma = _softplus(arr @ params.w_gamma + params.b_gamma) + damping_floor
    u_in = (arr @ params.w_b).astype(np.complex128)

    z = delta * (-1.0j * omega - gamma)
    a_bar = np.exp(z)
    b_bar = delta * _reference_phi1(z) * u_in

    h = np.zeros((bsz, d_state), dtype=np.complex128)
    out = np.empty((bsz, seq_len, d_model), dtype=np.float64)
    for t in range(seq_len):
        h = a_bar[:, t, :] * h + b_bar[:, t, :]
        out[:, t, :] = np.real(h @ params.w_c) + arr[:, t, :] * params.d_skip
    if unbatched:
        return out[0], h[0]
    return out, h


def _reference_cayley_forward(
    x: np.ndarray,
    params: HamiltonianSSMParams,
    damping_floor: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    arr = np.asarray(x, dtype=np.float64)
    unbatched = arr.ndim == 2
    if unbatched:
        arr = arr[None, :, :]
    bsz, seq_len, d_model = arr.shape
    d_state = params.w_delta.shape[1]

    delta = _softplus(arr @ params.w_delta + params.b_delta)
    omega = arr @ params.w_omega + params.b_omega
    gamma = _softplus(arr @ params.w_gamma + params.b_gamma) + damping_floor
    u_in = (arr @ params.w_b).astype(np.complex128)

    eye = np.eye(d_state, dtype=np.complex128)
    h_base = (
        np.zeros((d_state, d_state), dtype=np.complex128)
        if params.h_coupling is None
        else 0.5 * (params.h_coupling + params.h_coupling.conj().T)
    )
    h = np.zeros((bsz, d_state), dtype=np.complex128)
    out = np.empty((bsz, seq_len, d_model), dtype=np.float64)
    max_sr = 0.0
    for t in range(seq_len):
        for b in range(bsz):
            dt = float(np.mean(delta[b, t, :]))
            gen = 1.0j * (h_base + np.diag(omega[b, t])) + np.diag(gamma[b, t])
            lhs = eye + 0.5 * dt * gen
            rhs = eye - 0.5 * dt * gen
            h[b] = np.linalg.solve(lhs, rhs @ h[b] + dt * u_in[b, t])
            sr = float(np.max(np.abs(np.linalg.eigvals(np.linalg.solve(lhs, rhs)))))
            if sr > max_sr:
                max_sr = sr
        out[:, t, :] = np.real(h @ params.w_c) + arr[:, t, :] * params.d_skip
    if unbatched:
        return out[0], h[0], max_sr
    return out, h, max_sr


def _reference_qla_forward(
    plan: QuantumLinearAttentionPlan,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    decay_logits: np.ndarray | None = None,
) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    unbatched = q.ndim == 2
    if unbatched:
        q, k, v = q[None, :, :], k[None, :, :], v[None, :, :]
    bsz, seq_len, _ = q.shape
    phi_q = plan._positive_features(q)
    phi_k = plan._positive_features(k)
    d_feat = phi_q.shape[-1]
    d_val = v.shape[-1]
    if decay_logits is None:
        decay = np.ones((bsz, seq_len), dtype=np.float64)
    else:
        d_arr = np.asarray(decay_logits, dtype=np.float64)
        if unbatched and d_arr.ndim == 1:
            d_arr = d_arr[None, :]
        decay = _sigmoid(d_arr)

    s_mat = np.zeros((bsz, d_feat, d_val), dtype=np.float64)
    z_vec = np.zeros((bsz, d_feat), dtype=np.float64)
    out = np.empty((bsz, seq_len, d_val), dtype=np.float64)
    for t in range(seq_len):
        g = decay[:, t]
        s_mat = g[:, None, None] * s_mat + np.einsum("bd,bv->bdv", phi_k[:, t, :], v[:, t, :])
        z_vec = g[:, None] * z_vec + phi_k[:, t, :]
        num = np.einsum("bd,bdv->bv", phi_q[:, t, :], s_mat)
        den = np.einsum("bd,bd->b", phi_q[:, t, :], z_vec) + plan.eps
        out[:, t, :] = num / den[:, None]
    return out[0] if unbatched else out


def _reference_torch_ssm_forward(model, x):
    import torch
    import torch.nn.functional as F

    unbatched = x.ndim == 2
    if unbatched:
        x = x.unsqueeze(0)
    bsz, seq_len, _ = x.shape
    if seq_len == 0:
        y = x.new_empty((bsz, 0, model.d_model))
        return y[0] if unbatched else y

    delta = F.softplus(model.proj_delta(x))
    omega = model.proj_omega(x)
    gamma = F.softplus(model.proj_gamma(x)) + model.damping_floor
    u_in = model.proj_b(x)

    decay = torch.exp(-delta * gamma)
    angle = -delta * omega
    a_re = decay * torch.cos(angle)
    a_im = decay * torch.sin(angle)

    z_re = -delta * gamma
    z_im = -delta * omega
    z_norm_sq = z_re * z_re + z_im * z_im
    small = z_norm_sq < 1e-8
    safe_sq = torch.where(small, torch.ones_like(z_norm_sq), z_norm_sq)
    expm1_re = a_re - 1.0
    expm1_im = a_im
    phi_re = torch.where(small, 1.0 + 0.5 * z_re, (expm1_re * z_re + expm1_im * z_im) / safe_sq)
    phi_im = torch.where(small, 0.5 * z_im, (expm1_im * z_re - expm1_re * z_im) / safe_sq)
    b_re = delta * phi_re * u_in
    b_im = delta * phi_im * u_in

    h_re = torch.zeros(bsz, model.d_state, dtype=x.dtype, device=x.device)
    h_im = torch.zeros(bsz, model.d_state, dtype=x.dtype, device=x.device)
    outs = []
    for t in range(seq_len):
        nh_re = a_re[:, t] * h_re - a_im[:, t] * h_im + b_re[:, t]
        nh_im = a_re[:, t] * h_im + a_im[:, t] * h_re + b_im[:, t]
        h_re, h_im = nh_re, nh_im
        outs.append(model.proj_c(h_re) + x[:, t] * model.d_skip)
    y = torch.stack(outs, dim=1)
    return y[0] if unbatched else y


def test_sequence_imports_are_strictly_lazy() -> None:
    code = (
        "import sys; "
        "import openqml, openqml.qml, openqml.qml.sequence; "
        "forbidden = ['torch', 'triton', 'jax', 'flax', 'optax']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly loaded: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("seq_len", [0, 1, 7, 16, 17, 33, 129, 300])
@pytest.mark.parametrize("batched", [True, False])
def test_hamiltonian_ssm_zoh_diag_exact_parity(seq_len: int, batched: bool) -> None:
    rng = np.random.default_rng(100 + seq_len)
    plan = HamiltonianSSMPlan(d_model=8, d_state=12, discretization="zoh_diag", damping_floor=1e-4)
    params = plan.init_params(seed=7)
    x = rng.normal(size=(3, seq_len, 8) if batched else (seq_len, 8))

    y_opt, h_opt = plan.forward(x, params, return_state=True)
    y_ref, h_ref = _reference_zoh_diag_forward(x, params, plan.damping_floor)

    assert y_opt.shape == y_ref.shape
    assert h_opt.shape == h_ref.shape
    if seq_len > 0:
        assert np.max(np.abs(y_opt - y_ref)) < 1e-12
        assert np.max(np.abs(h_opt - h_ref)) < 1e-12
        sr = plan.spectral_radius_bound(x, params)
        assert 0.0 < sr < 1.0


def test_hamiltonian_ssm_zoh_small_z_taylor_branch_and_complex_wc() -> None:
    rng = np.random.default_rng(2026)
    plan = HamiltonianSSMPlan(d_model=4, d_state=6, discretization="zoh_diag", damping_floor=1e-6)
    base = plan.init_params(seed=3)
    # Force very small delta and omega so |z| < 1e-4 triggers the Taylor branch
    params = HamiltonianSSMParams(
        w_delta=base.w_delta * 1e-6,
        b_delta=np.full(6, -15.0, dtype=np.float64),
        w_omega=base.w_omega * 1e-6,
        b_omega=np.zeros(6, dtype=np.float64),
        w_gamma=base.w_gamma * 1e-6,
        b_gamma=np.full(6, -12.0, dtype=np.float64),
        w_b=base.w_b,
        w_c=base.w_c + 0.1j * rng.normal(size=base.w_c.shape),
        d_skip=base.d_skip,
    )
    x = rng.normal(size=(2, 45, 4))
    y_opt, h_opt = plan.forward(x, params, return_state=True)
    y_ref, h_ref = _reference_zoh_diag_forward(x, params, plan.damping_floor)
    assert np.max(np.abs(y_opt - y_ref)) < 1e-12
    assert np.max(np.abs(h_opt - h_ref)) < 1e-12


@pytest.mark.parametrize("with_coupling", [True, False])
@pytest.mark.parametrize("seq_len", [1, 19, 80])
def test_hamiltonian_ssm_cayley_exact_parity_and_spectral_radius(
    with_coupling: bool, seq_len: int
) -> None:
    rng = np.random.default_rng(300 + seq_len)
    plan = HamiltonianSSMPlan(d_model=6, d_state=5, discretization="cayley", damping_floor=1e-3)
    params = plan.init_params(seed=11)
    if not with_coupling:
        params = HamiltonianSSMParams(
            w_delta=params.w_delta,
            b_delta=params.b_delta,
            w_omega=params.w_omega,
            b_omega=params.b_omega,
            w_gamma=params.w_gamma,
            b_gamma=params.b_gamma,
            w_b=params.w_b,
            w_c=params.w_c,
            d_skip=params.d_skip,
            h_coupling=None,
        )
    x = rng.normal(size=(2, seq_len, 6))
    y_opt, h_opt = plan.forward(x, params, return_state=True)
    sr_opt = plan.spectral_radius_bound(x, params)
    y_ref, h_ref, sr_ref = _reference_cayley_forward(x, params, plan.damping_floor)

    assert np.max(np.abs(y_opt - y_ref)) < 1e-12
    assert np.max(np.abs(h_opt - h_ref)) < 1e-12
    assert abs(sr_opt - sr_ref) < 1e-12
    assert 0.0 < sr_opt < 1.0


@pytest.mark.parametrize("feature_map", ["bloch_exp", "born"])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("seq_len", [0, 1, 15, 64, 65, 195])
def test_quantum_linear_attention_exact_parity(
    feature_map: str, gated: bool, seq_len: int
) -> None:
    rng = np.random.default_rng(400 + seq_len)
    plan = QuantumLinearAttentionPlan(feature_map=feature_map, beta=1.3, eps=1e-6)
    q = rng.normal(size=(2, seq_len, 8))
    k = rng.normal(size=(2, seq_len, 8))
    v = rng.normal(size=(2, seq_len, 10))
    dl = rng.normal(size=(2, seq_len)) if gated else None

    out_opt = plan.forward(q, k, v, decay_logits=dl)
    out_ref = _reference_qla_forward(plan, q, k, v, decay_logits=dl)
    assert out_opt.shape == out_ref.shape
    if seq_len > 0:
        assert np.max(np.abs(out_opt - out_ref)) < 1e-12


def test_quantum_linear_attention_extreme_decay_stability() -> None:
    rng = np.random.default_rng(505)
    plan = QuantumLinearAttentionPlan(feature_map="bloch_exp")
    q = rng.normal(size=(150, 6))
    k = rng.normal(size=(150, 6))
    v = rng.normal(size=(150, 8))
    # Extreme negative logits force decay ~ exp(-40) to verify log-space stability
    dl = np.full(150, -40.0, dtype=np.float64)
    dl[::17] = 5.0

    out_opt = plan.forward(q, k, v, decay_logits=dl)
    out_ref = _reference_qla_forward(plan, q, k, v, decay_logits=dl)
    assert np.all(np.isfinite(out_opt))
    assert np.max(np.abs(out_opt - out_ref)) < 1e-12


@pytest.mark.parametrize(
    "state_dim,input_dim,output_dim",
    [
        (32, 8, 8),   # frequency-domain rfft projection path
        (8, 16, 12),  # time-domain projection fallback path
    ],
)
@pytest.mark.parametrize("damping", [0.0, 0.03])
@pytest.mark.parametrize("seq_len", [0, 1, 13, 64, 257])
def test_unitary_spectral_ssm_parallel_vs_recurrent_exact_parity(
    state_dim: int,
    input_dim: int,
    output_dim: int,
    damping: float,
    seq_len: int,
) -> None:
    rng = np.random.default_rng(600 + seq_len)
    layer = UnitarySpectralSSMLayer(
        state_dim=state_dim,
        input_dim=input_dim,
        output_dim=output_dim,
        dt=0.1,
        damping=damping,
        seed=5,
    )
    assert layer.spectral_radius_error() < 1e-14
    u = rng.normal(size=(2, seq_len, input_dim))
    y_par = layer.forward_parallel(u)
    y_rec = layer.forward_recurrent(u)
    assert y_par.shape == y_rec.shape == (2, seq_len, output_dim)
    if seq_len > 0:
        assert np.max(np.abs(y_par - y_rec)) < 1e-12


def test_unitary_spectral_ssm_cache_invalidation_on_mutation() -> None:
    rng = np.random.default_rng(707)
    layer = UnitarySpectralSSMLayer(state_dim=16, input_dim=4, output_dim=4, dt=0.1, damping=0.0)
    u = rng.normal(size=(2, 64, 4))
    y1 = layer.forward_parallel(u)
    assert np.max(np.abs(y1 - layer.forward_recurrent(u))) < 1e-12

    # Mutate dt and damping; caches must invalidate cleanly
    layer.dt = 0.25
    layer.damping = 0.05
    y2_par = layer.forward_parallel(u)
    y2_rec = layer.forward_recurrent(u)
    assert np.max(np.abs(y2_par - y2_rec)) < 1e-12
    assert np.max(np.abs(y2_par - y1)) > 1e-3


@pytest.mark.parametrize("dtype_name,tol", [("float64", 1e-12), ("float32", 1e-5)])
@pytest.mark.parametrize("seq_len", [1, 17, 32, 33, 129])
def test_torch_hamiltonian_ssm_forward_and_backward_parity(
    dtype_name: str, tol: float, seq_len: int
) -> None:
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(42 + seq_len)

    model_opt = build_torch_hamiltonian_ssm(8, 12, damping_floor=1e-4).to(dtype=dtype)
    model_ref = build_torch_hamiltonian_ssm(8, 12, damping_floor=1e-4).to(dtype=dtype)
    model_ref.load_state_dict(model_opt.state_dict())

    x_base = torch.randn(2, seq_len, 8, dtype=dtype)
    x_opt = x_base.clone().requires_grad_(True)
    x_ref = x_base.clone().requires_grad_(True)

    y_opt = model_opt(x_opt)
    y_ref = _reference_torch_ssm_forward(model_ref, x_ref)
    assert float(torch.max(torch.abs(y_opt - y_ref)).item()) < tol

    weights = torch.randn_like(y_opt)
    (y_opt * weights).mean().backward()
    (y_ref * weights).mean().backward()

    assert float(torch.max(torch.abs(x_opt.grad - x_ref.grad)).item()) < tol
    for (name, p_opt), (_, p_ref) in zip(
        model_opt.named_parameters(), model_ref.named_parameters(), strict=True
    ):
        err = float(torch.max(torch.abs(p_opt.grad - p_ref.grad)).item())
        assert err < tol, f"Gradient mismatch on {name}: {err} >= {tol}"


def test_torch_hamiltonian_ssm_unbatched_and_bfloat16() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = build_torch_hamiltonian_ssm(8, 16).double()
    x = torch.randn(75, 8, dtype=torch.float64)
    y_opt = model(x)
    y_ref = _reference_torch_ssm_forward(model, x)
    assert y_opt.shape == (75, 8)
    assert float(torch.max(torch.abs(y_opt - y_ref)).item()) < 1e-12

    model_bf16 = build_torch_hamiltonian_ssm(8, 16).to(dtype=torch.bfloat16)
    x_bf16 = torch.randn(2, 64, 8, dtype=torch.bfloat16, requires_grad=True)
    y_bf16 = model_bf16(x_bf16)
    assert y_bf16.dtype == torch.bfloat16
    assert torch.isfinite(y_bf16).all()
    y_bf16.sum().backward()
    assert torch.isfinite(x_bf16.grad).all()


def test_long_sequence_performance_smoke() -> None:
    rng = np.random.default_rng(999)

    layer = UnitarySpectralSSMLayer(state_dim=64, input_dim=16, output_dim=16, dt=0.1, damping=0.01)
    u = rng.normal(size=(4, 1024, 16))
    # Warmup
    layer.forward_parallel(u)
    t0 = time.perf_counter()
    y_par = layer.forward_parallel(u)
    dt_par = time.perf_counter() - t0
    assert y_par.shape == (4, 1024, 16)
    assert dt_par < 0.5

    qla = QuantumLinearAttentionPlan(feature_map="bloch_exp")
    q = rng.normal(size=(4, 1024, 16))
    k = rng.normal(size=(4, 1024, 16))
    v = rng.normal(size=(4, 1024, 32))
    dl = rng.normal(size=(4, 1024))
    qla.forward(q, k, v, decay_logits=dl)
    t0 = time.perf_counter()
    out_qla = qla.forward(q, k, v, decay_logits=dl)
    dt_qla = time.perf_counter() - t0
    assert out_qla.shape == (4, 1024, 32)
    assert dt_qla < 0.5
