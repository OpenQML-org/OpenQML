"""Tests for OpenQML JAX, Flax, and Optax ecosystem primitives and Linen adapters."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import openqml.qml.ecosystem_jax as ej
from openqml.errors import ValidationError

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
flax = pytest.importorskip("flax")
optax = pytest.importorskip("optax")


def test_ecosystem_jax_imports_are_strictly_lazy() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.qml\n"
        "import openqml.qml.ecosystem_jax\n"
        "for mod in ('jax', 'flax', 'optax', 'torch'):\n"
        "    assert mod not in sys.modules, f'{mod} was eagerly imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr

    # Lazy Flax class lookup caches the constructed Module subclass
    cls1 = ej.FlaxMPOLinear
    cls2 = ej.FlaxMPOLinear
    assert cls1 is cls2
    assert issubclass(cls1, flax.linen.Module)
    assert issubclass(ej.FlaxMPOLoRALinear, flax.linen.Module)
    assert issubclass(ej.FlaxButterflyOFTLinear, flax.linen.Module)

    with pytest.raises(AttributeError):
        _ = ej.NonExistentSymbol


@pytest.mark.parametrize(("in_f", "out_f"), [(64, 64), (77, 53)])
def test_mpo_functional_jit_vmap_and_value_and_grad(in_f: int, out_f: int) -> None:
    rng = np.random.default_rng(0)
    weight = jnp.asarray(rng.standard_normal((out_f, in_f)).astype(np.float32))
    cores, in_dims, out_dims = ej.init_mpo_cores_from_dense(weight, bond_dim=4)
    bias = jnp.asarray(rng.standard_normal((out_f,)).astype(np.float32))
    x = jnp.asarray(rng.standard_normal((3, 5, in_f)).astype(np.float32))

    # Direct vs dense weight parity
    y_ref = ej.jax_mpo_forward(
        x, cores, bias, in_dims=in_dims, out_dims=out_dims, in_features=in_f, out_features=out_f
    )
    dense_w = ej.jax_mpo_dense_weight(cores, in_features=in_f, out_features=out_f)
    assert dense_w.shape == (out_f, in_f)
    assert np.allclose(np.asarray(y_ref), np.asarray(x @ dense_w.T + bias), atol=1e-4)

    # jax.jit
    jit_fwd = jax.jit(
        lambda x_, c_, b_: ej.jax_mpo_forward(
            x_, c_, b_, in_dims=in_dims, out_dims=out_dims, in_features=in_f, out_features=out_f
        )
    )
    y_jit = jit_fwd(x, cores, bias)
    assert np.allclose(np.asarray(y_jit), np.asarray(y_ref), atol=1e-5)

    # jax.vmap over batch axis
    vmap_fwd = jax.vmap(
        lambda xi: ej.jax_mpo_forward(
            xi,
            cores,
            bias,
            in_dims=in_dims,
            out_dims=out_dims,
            in_features=in_f,
            out_features=out_f,
        )
    )
    y_vmap = vmap_fwd(x)
    assert y_vmap.shape == (3, 5, out_f)
    assert np.allclose(np.asarray(y_vmap), np.asarray(y_ref), atol=1e-5)

    # jax.value_and_grad w.r.t. cores
    def loss_fn(c_):
        y = ej.jax_mpo_forward(
            x, c_, bias, in_dims=in_dims, out_dims=out_dims, in_features=in_f, out_features=out_f
        )
        return jnp.mean(y**2)

    val, grads = jax.value_and_grad(loss_fn)(cores)
    assert jnp.isfinite(val)
    assert len(grads) == len(cores)
    assert all(jnp.isfinite(g).all() and float(jnp.max(jnp.abs(g))) > 0.0 for g in grads)


@pytest.mark.parametrize("dim", [64, 50])
def test_butterfly_functional_jit_vmap_and_value_and_grad(dim: int) -> None:
    rng = np.random.default_rng(1)
    block_size = 16
    n_blocks = dim // block_size
    depth = int(round(math.log2(block_size)))
    angles = jnp.asarray(
        (0.3 * rng.standard_normal((depth, n_blocks, block_size // 2))).astype(np.float32)
    )
    x = jnp.asarray(rng.standard_normal((4, 6, dim)).astype(np.float32))

    y_ref = ej.jax_butterfly_orthogonal_apply(x, angles, block_size=block_size)

    # jax.jit
    y_jit = jax.jit(
        lambda x_, a_: ej.jax_butterfly_orthogonal_apply(x_, a_, block_size=block_size)
    )(x, angles)
    assert np.allclose(np.asarray(y_jit), np.asarray(y_ref), atol=1e-6)

    # jax.vmap
    y_vmap = jax.vmap(
        lambda xi: ej.jax_butterfly_orthogonal_apply(xi, angles, block_size=block_size)
    )(x)
    assert y_vmap.shape == x.shape
    assert np.allclose(np.asarray(y_vmap), np.asarray(y_ref), atol=1e-6)

    # Transpose recovers exact input: R^T (R x) == x
    x_rec = ej.jax_butterfly_orthogonal_apply(y_ref, angles, block_size=block_size, transpose=True)
    assert np.allclose(np.asarray(x_rec), np.asarray(x), atol=1e-5)

    # jax.value_and_grad w.r.t. angles
    target = jnp.asarray(rng.standard_normal(x.shape).astype(np.float32))

    def loss_fn(a_):
        y = ej.jax_butterfly_orthogonal_apply(x, a_, block_size=block_size)
        return jnp.mean((y - target) ** 2)

    val, grad_a = jax.value_and_grad(loss_fn)(angles)
    assert jnp.isfinite(val)
    assert grad_a.shape == angles.shape
    assert jnp.isfinite(grad_a).all()
    assert float(jnp.max(jnp.abs(grad_a))) > 0.0


def test_exact_numerical_parity_with_pytorch_ecosystem() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem import ButterflyOFTLinear, MPOLinear

    torch.manual_seed(17)

    # 1. MPOLinear parity on both standard and prime dimensions
    for in_f, out_f, bond_dim in [(64, 64, 4), (77, 53, 4)]:
        lin = nn.Linear(in_f, out_f, bias=True, dtype=torch.float32)
        mpo_pt = MPOLinear.from_linear(lin, bond_dim=bond_dim)
        x_pt = torch.randn(2, 4, in_f, dtype=torch.float32)
        y_pt = mpo_pt(x_pt).detach().numpy()
        w_pt = mpo_pt.dense_weight().detach().numpy()

        jax_cores = tuple(jnp.asarray(c.detach().numpy()) for c in mpo_pt.cores)
        jax_bias = jnp.asarray(mpo_pt.bias.detach().numpy())
        x_jax = jnp.asarray(x_pt.numpy())

        y_jax = np.asarray(
            ej.jax_mpo_forward(
                x_jax,
                jax_cores,
                jax_bias,
                in_dims=mpo_pt.in_dims,
                out_dims=mpo_pt.out_dims,
                in_features=in_f,
                out_features=out_f,
            )
        )
        w_jax = np.asarray(ej.jax_mpo_dense_weight(jax_cores, in_features=in_f, out_features=out_f))
        assert np.max(np.abs(y_jax - y_pt)) < 1e-5
        assert np.max(np.abs(w_jax - w_pt)) < 1e-5

    # 2. ButterflyOFTLinear parity on divisible and non-divisible output dimensions
    for out_f in (64, 50):
        base = nn.Linear(48, out_f, bias=True, dtype=torch.float32)
        oft_pt = ButterflyOFTLinear(base, block_size=16)
        with torch.no_grad():
            for ang in oft_pt.stage_angles:
                ang.copy_(0.35 * torch.randn_like(ang))

        x_pt = torch.randn(3, 5, 48, dtype=torch.float32)
        y_pt = oft_pt(x_pt).detach().numpy()
        r_pt = oft_pt.orthogonal_matrix().detach().numpy()

        stage_angles_jax = tuple(jnp.asarray(a.detach().numpy()) for a in oft_pt.stage_angles)
        stacked_angles_jax = jnp.stack(
            [
                jnp.asarray(a.detach().numpy()).reshape(oft_pt.num_blocks, -1)
                for a in oft_pt.stage_angles
            ],
            axis=0,
        )

        w_np = base.weight.detach().numpy()
        b_np = base.bias.detach().numpy()
        lin_out = jnp.asarray(x_pt.numpy()) @ jnp.asarray(w_np).T

        y_jax_stages = (
            np.asarray(ej.jax_butterfly_orthogonal_apply(lin_out, stage_angles_jax, block_size=16))
            + b_np
        )
        y_jax_stacked = (
            np.asarray(
                ej.jax_butterfly_orthogonal_apply(lin_out, stacked_angles_jax, block_size=16)
            )
            + b_np
        )
        r_jax = np.asarray(
            ej.jax_butterfly_orthogonal_matrix(stacked_angles_jax, out_f, block_size=16)
        )

        assert np.max(np.abs(y_jax_stages - y_pt)) < 1e-5
        assert np.max(np.abs(y_jax_stacked - y_pt)) < 1e-5
        assert np.max(np.abs(r_jax - r_pt)) < 1e-5


def test_tt_svd_exact_recovery_and_low_rank_compression() -> None:
    rng = np.random.default_rng(7)
    w_small = jnp.asarray(rng.standard_normal((64, 64)).astype(np.float32))

    # Full-rank bond_dim=64 on 2 modes gives exact recovery
    cores_exact, _, _ = ej.init_mpo_cores_from_dense(w_small, bond_dim=64, n_modes=2)
    w_rec = ej.jax_mpo_dense_weight(cores_exact, in_features=64, out_features=64)
    rel_err = float(jnp.linalg.norm(w_small - w_rec) / jnp.linalg.norm(w_small))
    assert rel_err < 1e-5

    # Exact low-TT-rank (sum of 3 Kronecker products) 256x256 matrix compresses > 10x losslessly
    w_kron = np.zeros((256, 256), dtype=np.float32)
    for _ in range(3):
        term = rng.standard_normal((4, 4)).astype(np.float32)
        for _ in range(3):
            term = np.kron(term, rng.standard_normal((4, 4)).astype(np.float32))
        w_kron += term
    w_kron_jnp = jnp.asarray(w_kron)
    cores_comp, in_d, out_d = ej.init_mpo_cores_from_dense(w_kron_jnp, bond_dim=4, n_modes=4)
    mpo_params = sum(int(c.size) for c in cores_comp)
    dense_params = 256 * 256
    assert dense_params / mpo_params > 10.0

    w_comp = ej.jax_mpo_dense_weight(cores_comp, in_features=256, out_features=256)
    rel_err_kron = float(jnp.linalg.norm(w_kron_jnp - w_comp) / jnp.linalg.norm(w_kron_jnp))
    assert rel_err_kron < 1e-4

    # Forward matches dense weight
    x = jnp.asarray(rng.standard_normal((2, 4, 256)).astype(np.float32))
    y_mpo = ej.jax_mpo_forward(x, cores_comp, in_dims=in_d, out_dims=out_d)
    assert np.allclose(np.asarray(y_mpo), np.asarray(x @ w_comp.T), atol=1e-3)

    # Higher bond_dim strictly reduces approximation error on a general dense matrix
    w_dense = jnp.asarray(rng.standard_normal((64, 64)).astype(np.float32))
    c_r2, _, _ = ej.init_mpo_cores_from_dense(w_dense, bond_dim=2, n_modes=3)
    c_r8, _, _ = ej.init_mpo_cores_from_dense(w_dense, bond_dim=8, n_modes=3)
    err_r2 = float(jnp.linalg.norm(w_dense - ej.jax_mpo_dense_weight(c_r2)))
    err_r8 = float(jnp.linalg.norm(w_dense - ej.jax_mpo_dense_weight(c_r8)))
    assert err_r8 < err_r2


@pytest.mark.parametrize("out_f", [64, 50])
def test_butterfly_orthogonality_spectral_hyperspherical_and_merge_unmerge(out_f: int) -> None:
    rng = np.random.default_rng(21)
    in_f = 48
    block_size = 16
    n_blocks = out_f // block_size
    depth = int(round(math.log2(block_size)))

    base_w = jnp.asarray(rng.standard_normal((out_f, in_f)).astype(np.float32))
    angles = jnp.asarray(
        (0.4 * rng.standard_normal((depth, n_blocks, block_size // 2))).astype(np.float32)
    )
    x = jnp.asarray(rng.standard_normal((3, 5, in_f)).astype(np.float32))

    # R^T R = I and det(R) = +1
    R = ej.jax_butterfly_orthogonal_matrix(angles, out_f, block_size=block_size)
    eye = jnp.eye(out_f, dtype=R.dtype)
    assert np.allclose(np.asarray(R.T @ R), np.asarray(eye), atol=1e-5)
    assert float(jnp.linalg.det(R)) == pytest.approx(1.0, abs=1e-5)

    # Singular value preservation of R @ W
    merged_w = ej.merge_butterfly_oft_weight(base_w, angles, block_size=block_size)
    sv_orig = jnp.linalg.svd(base_w, compute_uv=False)
    sv_merged = jnp.linalg.svd(merged_w, compute_uv=False)
    assert np.allclose(np.asarray(sv_merged), np.asarray(sv_orig), atol=1e-4)

    # Hyperspherical energy preservation: ||R(W x)||_2 == ||W x||_2
    lin_out = x @ base_w.T
    rot_out = ej.jax_butterfly_orthogonal_apply(lin_out, angles, block_size=block_size)
    assert np.allclose(
        np.asarray(jnp.linalg.norm(rot_out, axis=-1)),
        np.asarray(jnp.linalg.norm(lin_out, axis=-1)),
        atol=1e-5,
    )
    # Merged forward parity
    assert np.allclose(np.asarray(x @ merged_w.T), np.asarray(rot_out), atol=1e-4)

    # Exact unmerge round-trip
    restored_w = ej.unmerge_butterfly_oft_weight(merged_w, angles, block_size=block_size)
    assert np.allclose(np.asarray(restored_w), np.asarray(base_w), atol=1e-5)

    # MPO-LoRA merge / unmerge round-trip
    cores, _, _ = ej.init_mpo_cores_from_dense(
        jnp.asarray(0.05 * rng.standard_normal((out_f, in_f)).astype(np.float32)),
        bond_dim=4,
    )
    m_lora = ej.merge_mpo_lora_weight(base_w, cores, scaling=2.0)
    u_lora = ej.unmerge_mpo_lora_weight(m_lora, cores, scaling=2.0)
    assert np.allclose(np.asarray(u_lora), np.asarray(base_w), atol=1e-5)


@pytest.mark.parametrize(("in_f", "out_f"), [(64, 64), (77, 53)])
def test_flax_mpo_linear_and_adapters_zero_init_and_optax_training(in_f: int, out_f: int) -> None:
    FlaxMPOLinear = ej.FlaxMPOLinear
    FlaxMPOLoRALinear = ej.FlaxMPOLoRALinear
    FlaxButterflyOFTLinear = ej.FlaxButterflyOFTLinear

    key = jax.random.PRNGKey(42)
    k_x, k_t, k_mpo, k_lora, k_oft = jax.random.split(key, 5)
    x = jax.random.normal(k_x, (2, 4, in_f))
    target = jax.random.normal(k_t, (2, 4, out_f))

    # 1. FlaxMPOLinear training loop with optax.adamw
    mpo_mod = FlaxMPOLinear(out_features=out_f, bond_dim=4, use_bias=True)
    mpo_vars = mpo_mod.init(k_mpo, x)
    assert mpo_mod.apply(mpo_vars, x).shape == (2, 4, out_f)

    opt_mpo = optax.adamw(learning_rate=2e-2)
    opt_state = opt_mpo.init(mpo_vars)

    @jax.jit
    def mpo_step(params, state):
        def loss_fn(p):
            return jnp.mean((mpo_mod.apply(p, x) - target) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_state = opt_mpo.update(grads, state, params)
        return optax.apply_updates(params, updates), new_state, loss, grads

    init_loss = float(jnp.mean((mpo_mod.apply(mpo_vars, x) - target) ** 2))
    params = mpo_vars
    for _ in range(15):
        params, opt_state, _, grads = mpo_step(params, opt_state)
    final_loss = float(jnp.mean((mpo_mod.apply(params, x) - target) ** 2))
    assert final_loss < init_loss
    assert all(jnp.isfinite(g).all() for g in jax.tree_util.tree_leaves(grads))

    # 2. FlaxMPOLoRALinear zero-init parity + frozen base + optax.adamw fine-tuning
    lora_mod = FlaxMPOLoRALinear(
        out_features=out_f, bond_dim=4, alpha=8.0, use_bias=True, freeze_base=True
    )
    lora_vars = lora_mod.init(k_lora, x)
    base_kernel_orig = lora_vars["params"]["kernel"].copy()
    base_bias_orig = lora_vars["params"]["bias"].copy()
    ref_base_out = x @ base_kernel_orig + base_bias_orig
    assert np.allclose(
        np.asarray(lora_mod.apply(lora_vars, x)), np.asarray(ref_base_out), atol=1e-5
    )

    # Mask weight decay on frozen base params so stop_gradient keeps base bit-for-bit fixed
    wd_mask = {"params": {k: (k not in ("kernel", "bias")) for k in lora_vars["params"]}}
    opt_lora = optax.adamw(learning_rate=2e-2, weight_decay=1e-2, mask=wd_mask)
    lora_state = opt_lora.init(lora_vars)

    @jax.jit
    def lora_step(params, state):
        def loss_fn(p):
            return jnp.mean((lora_mod.apply(p, x) - target) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_state = opt_lora.update(grads, state, params)
        return optax.apply_updates(params, updates), new_state, loss, grads

    lora_init_loss = float(jnp.mean((lora_mod.apply(lora_vars, x) - target) ** 2))
    p_lora = lora_vars
    for step_idx in range(15):
        p_lora, lora_state, _, g_lora = lora_step(p_lora, lora_state)
        if step_idx == 0:
            # Base gradients are strictly zero via stop_gradient
            assert bool(jnp.all(g_lora["params"]["kernel"] == 0.0))
            assert bool(jnp.all(g_lora["params"]["bias"] == 0.0))
            # Final zero-initialized MPO core receives finite non-zero gradient
            core_keys = sorted(k for k in g_lora["params"] if k.startswith("mpo_core_"))
            last_grad = g_lora["params"][core_keys[-1]]
            assert jnp.isfinite(last_grad).all()
            assert float(jnp.max(jnp.abs(last_grad))) > 0.0

    lora_final_loss = float(jnp.mean((lora_mod.apply(p_lora, x) - target) ** 2))
    assert lora_final_loss < lora_init_loss
    assert np.array_equal(np.asarray(p_lora["params"]["kernel"]), np.asarray(base_kernel_orig))
    assert np.array_equal(np.asarray(p_lora["params"]["bias"]), np.asarray(base_bias_orig))

    # 3. FlaxButterflyOFTLinear zero-init parity + frozen base + optax.adamw fine-tuning
    oft_mod = FlaxButterflyOFTLinear(
        out_features=out_f, block_size=16, use_bias=True, freeze_base=True
    )
    oft_vars = oft_mod.init(k_oft, x)
    oft_kernel_orig = oft_vars["params"]["kernel"].copy()
    oft_bias_orig = oft_vars["params"]["bias"].copy()
    oft_ref_out = x @ oft_kernel_orig + oft_bias_orig
    assert np.allclose(np.asarray(oft_mod.apply(oft_vars, x)), np.asarray(oft_ref_out), atol=1e-5)

    oft_wd_mask = {"params": {k: (k not in ("kernel", "bias")) for k in oft_vars["params"]}}
    opt_oft = optax.adamw(learning_rate=5e-2, weight_decay=1e-2, mask=oft_wd_mask)
    oft_state = opt_oft.init(oft_vars)

    @jax.jit
    def oft_step(params, state):
        def loss_fn(p):
            return jnp.mean((oft_mod.apply(p, x) - target) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_state = opt_oft.update(grads, state, params)
        return optax.apply_updates(params, updates), new_state, loss, grads

    oft_init_loss = float(jnp.mean((oft_mod.apply(oft_vars, x) - target) ** 2))
    p_oft = oft_vars
    for step_idx in range(15):
        p_oft, oft_state, _, g_oft = oft_step(p_oft, oft_state)
        if step_idx == 0:
            assert bool(jnp.all(g_oft["params"]["kernel"] == 0.0))
            assert bool(jnp.all(g_oft["params"]["bias"] == 0.0))
            assert jnp.isfinite(g_oft["params"]["angles"]).all()
            assert float(jnp.max(jnp.abs(g_oft["params"]["angles"]))) > 0.0

    oft_final_loss = float(jnp.mean((oft_mod.apply(p_oft, x) - target) ** 2))
    assert oft_final_loss < oft_init_loss
    assert np.array_equal(np.asarray(p_oft["params"]["kernel"]), np.asarray(oft_kernel_orig))
    assert np.array_equal(np.asarray(p_oft["params"]["bias"]), np.asarray(oft_bias_orig))


def test_flax_bfloat16_compute_and_unfrozen_base_and_validation() -> None:
    key = jax.random.PRNGKey(99)
    x_bf16 = jax.random.normal(key, (2, 3, 64), dtype=jnp.bfloat16)

    for mod in (
        ej.FlaxMPOLinear(out_features=64, bond_dim=4, dtype=jnp.bfloat16),
        ej.FlaxMPOLoRALinear(out_features=64, bond_dim=4, alpha=8.0, dtype=jnp.bfloat16),
        ej.FlaxButterflyOFTLinear(out_features=64, block_size=16, dtype=jnp.bfloat16),
    ):
        variables = mod.init(key, x_bf16)
        y = mod.apply(variables, x_bf16)
        assert y.shape == (2, 3, 64)
        assert y.dtype == jnp.bfloat16
        assert jnp.isfinite(y).all()
        assert all(p.dtype == jnp.float32 for p in jax.tree_util.tree_leaves(variables))

        grads = jax.grad(
            lambda p, mod=mod: jnp.mean(mod.apply(p, x_bf16).astype(jnp.float32) ** 2)
        )(variables)
        assert all(jnp.isfinite(g).all() for g in jax.tree_util.tree_leaves(grads))

    # freeze_base=False allows gradients to flow into base kernel
    unfrozen = ej.FlaxMPOLoRALinear(out_features=32, bond_dim=4, freeze_base=False)
    x_f32 = jax.random.normal(key, (2, 32))
    v_unf = unfrozen.init(key, x_f32)
    g_unf = jax.grad(lambda p: jnp.mean(unfrozen.apply(p, x_f32) ** 2))(v_unf)
    assert float(jnp.max(jnp.abs(g_unf["params"]["kernel"]))) > 0.0

    # Validation checks
    with pytest.raises(ValidationError):
        ej.FlaxButterflyOFTLinear(out_features=32, block_size=12).init(key, x_f32)
    with pytest.raises(ValidationError):
        ej.FlaxMPOLoRALinear(out_features=32, alpha=-1.0).init(key, x_f32)
    with pytest.raises(ValidationError):
        ej.init_mpo_cores_from_dense(jnp.ones((4,)), bond_dim=2)


def test_jax_adversarial_validation_edge_cases():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("flax")
    from openqml.errors import ValidationError
    from openqml.qml.ecosystem_jax import (
        FlaxButterflyOFTLinear,
        FlaxMPOLinear,
        FlaxMPOLoRALinear,
        init_mpo_cores_from_dense,
        jax_butterfly_orthogonal_apply,
        jax_mpo_forward,
    )

    cores, in_dims, out_dims = init_mpo_cores_from_dense(jnp.eye(8), bond_dim=2)
    with pytest.raises(ValidationError, match="1D"):
        jax_mpo_forward(jnp.ones((2, 8)), cores, bias=jnp.array(1.0))
    with pytest.raises(ValidationError, match="bias length"):
        jax_mpo_forward(jnp.ones((2, 8)), cores, bias=jnp.ones((5,)), in_features=8, out_features=8)
    with pytest.raises(ValidationError, match="1D"):
        jax_mpo_forward(
            jnp.ones((2, 8)), cores, bias=jnp.ones((2, 8)), in_features=8, out_features=8
        )

    with pytest.raises(ValidationError, match="power of 2"):
        jax_butterfly_orthogonal_apply(jnp.ones((2, 8)), jnp.zeros((0, 2, 1)), block_size=3)
    with pytest.raises(ValidationError, match="block_size"):
        jax_butterfly_orthogonal_apply(jnp.ones((2, 8)), [], block_size=0)
    with pytest.raises(ValidationError, match="Stacked angles"):
        jax_butterfly_orthogonal_apply(jnp.ones((2, 8)), jnp.zeros((0,)))

    key = jax.random.PRNGKey(0)
    for mod in (
        FlaxMPOLinear(out_features=4),
        FlaxMPOLoRALinear(out_features=4),
        FlaxButterflyOFTLinear(out_features=4),
    ):
        with pytest.raises(ValidationError, match="rank >= 1"):
            mod.init(key, jnp.array(1.0))
        with pytest.raises(ValidationError, match="positive last dimension"):
            mod.init(key, jnp.ones((2, 0)))
