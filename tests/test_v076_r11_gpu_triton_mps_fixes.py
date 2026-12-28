"""Round-11 Track 2 regression tests for GPU Triton, MPS, MPSQuantumLayer, and Gate Fusion fixes."""

from __future__ import annotations

import io
import os
import pickle
import warnings

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ValidationError
from openqml.qml.mps_layer import (
    MPSQuantumLayer,
    build_mps_brickwall_circuit,
    jax_mps_jvp_layer,
    jax_mps_layer,
    mps_layer_forward,
)
from openqml.sim._fusion import fuse_circuit_gates, fusion_program
from openqml.sim._mps import MPSBackend, mps_adjoint_vjp, mps_fubini_study_metric


def _require_triton_or_skip():
    import torch

    pytest.importorskip("triton", minversion="3.4")
    if not (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"):
        pytest.skip("Requires CUDA GPU or TRITON_INTERPRET=1")


# ---------------------------------------------------------------------------
# Defect 1: _mps_transfer_right_step_kernel / launch_mps_transfer_right
# ---------------------------------------------------------------------------


def test_triton_mps_transfer_right_matches_left_and_exact_for_all_paulis() -> None:
    """Check the right MPS transfer contraction against exact expectations for odd-Y Paulis."""
    import torch

    _require_triton_or_skip()
    from openqml.sim._triton_kernels import launch_mps_transfer_left, launch_mps_transfer_right

    rng = np.random.default_rng(2026)
    # Build a normalized 3-site complex MPS with nontrivial imaginary components
    a0 = rng.normal(size=(1, 2, 3)) + 1j * rng.normal(size=(1, 2, 3))
    a1 = rng.normal(size=(3, 2, 4)) + 1j * rng.normal(size=(3, 2, 4))
    a2 = rng.normal(size=(4, 2, 1)) + 1j * rng.normal(size=(4, 2, 1))
    # Dense statevector |psi> = sum_{s0,s1,s2} A0[0,s0,:] @ A1[:,s1,:] @ A2[:,s2,0]
    psi = np.einsum("asb,btc,cud->stu", a0, a1, a2).reshape(8)
    norm = np.linalg.norm(psi)
    a0 = a0 / norm
    psi = psi / norm

    pauli_mats = {
        0: np.eye(2, dtype=np.complex128),
        1: np.array([[0, 1], [1, 0]], dtype=np.complex128),
        2: np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        3: np.array([[1, 0], [0, -1]], dtype=np.complex128),
        4: np.array([[1, 0], [0, 0]], dtype=np.complex128),
        5: np.array([[0, 0], [0, 1]], dtype=np.complex128),
    }

    sites_t = [torch.as_tensor(a, dtype=torch.complex128) for a in (a0, a1, a2)]
    test_words = [
        (0, 0, 0),  # III
        (2, 0, 0),  # YII (odd Y)
        (0, 2, 0),  # IYI (odd Y)
        (0, 0, 2),  # IIY (odd Y)
        (1, 2, 3),  # XYZ (odd Y)
        (2, 2, 2),  # YYY (odd Y)
        (2, 2, 0),  # YYI (even Y)
        (3, 2, 1),  # ZYX (odd Y)
        (4, 2, 5),  # |0><0| Y |1><1|
    ]

    for word in test_words:
        op_dense = np.kron(np.kron(pauli_mats[word[0]], pauli_mats[word[1]]), pauli_mats[word[2]])
        exact = complex(np.vdot(psi, op_dense @ psi))

        env_l = torch.ones((1, 1), dtype=torch.complex128)
        for site, code in zip(sites_t, word, strict=True):
            env_l = launch_mps_transfer_left(env_l, site, code)
        val_left = complex(env_l.item())

        env_r = torch.ones((1, 1), dtype=torch.complex128)
        for site, code in zip(reversed(sites_t), reversed(word), strict=True):
            env_r = launch_mps_transfer_right(env_r, site, code)
        val_right = complex(env_r.item())

        assert abs(val_left - exact) < 1e-10, f"Left mismatch for {word}: {val_left} vs {exact}"
        assert abs(val_right - exact) < 1e-10, f"Right mismatch for {word}: {val_right} vs {exact}"
        assert abs(val_right - val_left) < 1e-10


# ---------------------------------------------------------------------------
# Defect 2: _torch_out_dtype respects torch.amp.autocast
# ---------------------------------------------------------------------------


def test_mps_quantum_layer_torch_autocast_bfloat16_and_fp32_master_grads() -> None:
    """Check autocast readouts and float32 master-weight gradients."""
    torch = pytest.importorskip("torch")

    mc, in_p, w_p = build_mps_brickwall_circuit(num_qubits=4, depth=1, input_dim=2, entangler="rzz")
    layer = MPSQuantumLayer(
        mc,
        [oq.PauliString("ZIII"), oq.PauliString("IZII")],
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=8,
        dtype=torch.float32,
    )

    x_bf = torch.tensor([[0.3, -0.4], [0.1, 0.5]], dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_bf = layer(x_bf)

    assert y_bf.dtype == torch.bfloat16
    assert y_bf.shape == (2, 2)
    y_bf.sum().backward()
    assert x_bf.grad is not None and x_bf.grad.dtype == torch.bfloat16
    assert torch.isfinite(x_bf.grad).all()
    assert layer.weights.grad is not None and layer.weights.grad.dtype == torch.float32
    assert torch.isfinite(layer.weights.grad).all()

    # Outside autocast, bfloat16 input + float32 weights still promotes to float32
    x_no_amp = torch.tensor([[0.3, -0.4]], dtype=torch.bfloat16)
    y_no_amp = layer(x_no_amp)
    assert y_no_amp.dtype == torch.float32


# ---------------------------------------------------------------------------
# Defect 3: mps_adjoint_vjp & mps_fubini_study_metric canonicalization on truncation
# ---------------------------------------------------------------------------


def test_mps_adjoint_vjp_and_fubini_study_canonicalize_on_truncation_without_tolerance() -> None:
    """Canonicalize before truncating a bond when no discarded-weight limit is set."""
    mc, in_p, w_p = build_mps_brickwall_circuit(num_qubits=4, depth=2, input_dim=4, entangler="rzz")
    all_params = list(in_p) + list(w_p)
    rng = np.random.default_rng(7)
    binding = {p: float(rng.uniform(-1.0, 1.0)) for p in all_params}
    obs = (oq.PauliString("IIII"), oq.PauliString("ZIII"), oq.PauliString("IZZI"))
    cot = np.array([0.0, 1.0, -0.5], dtype=np.float64)

    # Both cases truncate solely by max_bond_dimension=2.
    vals_none, grads_none, peak_none, td_none = mps_adjoint_vjp(
        mc, obs, binding, cot, w_p, max_bond_dimension=2, max_discarded_weight=None
    )
    vals_zero, grads_zero, peak_zero, td_zero = mps_adjoint_vjp(
        mc, obs, binding, cot, w_p, max_bond_dimension=2, max_discarded_weight=0.0
    )

    assert peak_none <= 2
    assert td_none > 0.0
    # Identity expectation must be exactly 1.0 (global norm preserved)
    assert vals_none[0] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(vals_none, vals_zero, atol=1e-10)
    np.testing.assert_allclose(grads_none, grads_zero, atol=1e-10)
    assert td_none == pytest.approx(td_zero, abs=1e-10)

    # Same check for mps_fubini_study_metric
    g_none = mps_fubini_study_metric(
        mc, binding, w_p, max_bond_dimension=2, max_discarded_weight=None
    )
    g_zero = mps_fubini_study_metric(
        mc, binding, w_p, max_bond_dimension=2, max_discarded_weight=0.0
    )
    np.testing.assert_allclose(g_none, g_zero, atol=1e-10)
    np.testing.assert_allclose(g_none, g_none.T, atol=1e-12)
    assert np.isfinite(g_none).all()
    eigvals = np.linalg.eigvalsh(g_none)
    assert float(eigvals.min()) >= -1e-9


# ---------------------------------------------------------------------------
# Defect 4: launch_csr_complex_spmv supports complex CSR data without warning
# ---------------------------------------------------------------------------


def test_triton_csr_complex_spmv_handles_complex_and_real_data_without_warning() -> None:
    """Preserve imaginary parts of complex CSR data without warnings."""
    import torch

    _require_triton_or_skip()
    from openqml.sim._triton_kernels import launch_csr_complex_spmv

    # 3x3 complex Hermitian-like sparse matrix
    dense_c = np.array(
        [
            [1.5 + 0.25j, 0.0, -0.5 + 1.2j],
            [0.0, 2.0 - 0.75j, 0.3 + 0.4j],
            [-0.5 - 1.2j, 0.3 - 0.4j, -1.0 + 0.0j],
        ],
        dtype=np.complex128,
    )
    indptr = np.array([0, 2, 4, 7], dtype=np.int32)
    indices = np.array([0, 2, 1, 2, 0, 1, 2], dtype=np.int32)
    data_c = np.array(
        [
            dense_c[0, 0],
            dense_c[0, 2],
            dense_c[1, 1],
            dense_c[1, 2],
            dense_c[2, 0],
            dense_c[2, 1],
            dense_c[2, 2],
        ],
        dtype=np.complex128,
    )
    x_np = np.array([0.4 - 0.9j, -1.1 + 0.2j, 0.7 + 0.8j], dtype=np.complex128)
    expected_c = dense_c @ x_np

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_c = launch_csr_complex_spmv(
            indptr, indices, data_c, torch.as_tensor(x_np, dtype=torch.complex128)
        )
    np.testing.assert_allclose(out_c.cpu().numpy(), expected_c, atol=1e-11)

    # Also verify real CSR data continues to work cleanly
    data_r = data_c.real.copy()
    expected_r = dense_c.real @ x_np
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_r = launch_csr_complex_spmv(
            indptr, indices, data_r, torch.as_tensor(x_np, dtype=torch.complex128)
        )
    np.testing.assert_allclose(out_r.cpu().numpy(), expected_r, atol=1e-11)


# ---------------------------------------------------------------------------
# Defect 5: MPSReadout.discarded_weight & MPSQuantumLayer.last_max_discarded_weight
# ---------------------------------------------------------------------------


def test_mps_readout_and_layer_report_nonzero_discarded_weight() -> None:
    """Report the nonzero discarded weight through each MPS entry point."""
    torch = pytest.importorskip("torch")

    mc, in_p, w_p = build_mps_brickwall_circuit(num_qubits=4, depth=2, input_dim=4, entangler="rzz")
    x_val = np.array([0.7, -0.6, 0.9, -0.8], dtype=np.float64)
    w_val = np.linspace(0.3, 1.1, len(w_p), dtype=np.float64)
    binding = {
        **dict(zip(in_p, x_val, strict=True)),
        **dict(zip(w_p, w_val, strict=True)),
    }
    obs = [oq.PauliString("ZIII")]

    # Truncating backend (chi=2 on a 4-qubit depth-2 brickwall circuit)
    backend_trunc = MPSBackend(max_bond_dimension=2, max_discarded_weight=0.5)
    readout_trunc = backend_trunc.readout(mc.bind(binding), obs)
    assert hasattr(readout_trunc, "discarded_weight")
    assert readout_trunc.discarded_weight > 0.0

    _, max_disc_fwd = mps_layer_forward(
        mc, obs, x_val, w_val, in_p, w_p, max_bond_dimension=2, max_discarded_weight=0.5
    )
    assert max_disc_fwd == pytest.approx(readout_trunc.discarded_weight, rel=1e-12)

    layer = MPSQuantumLayer(
        mc,
        obs,
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=2,
        max_discarded_weight=0.5,
    )
    with torch.no_grad():
        layer.weights.copy_(torch.tensor(w_val, dtype=torch.float32))
    _ = layer(torch.tensor(x_val, dtype=torch.float32))
    assert layer.last_max_discarded_weight > 0.0

    # Non-truncating backend (chi=8) reports 0.0 discarded_weight
    backend_exact = MPSBackend(max_bond_dimension=8, max_discarded_weight=None)
    readout_exact = backend_exact.readout(mc.bind(binding), obs)
    assert readout_exact.discarded_weight == 0.0


# ---------------------------------------------------------------------------
# Defect 6: MPSQuantumLayer pickle & torch.save / torch.load round-trip
# ---------------------------------------------------------------------------


def test_mps_quantum_layer_pickle_and_torch_save_roundtrip() -> None:
    """MPSQuantumLayer must support pickle.dumps/loads and torch.save/torch.load cleanly."""
    torch = pytest.importorskip("torch")

    mc, in_p, w_p = build_mps_brickwall_circuit(num_qubits=4, depth=1, input_dim=2, entangler="rzz")
    layer = MPSQuantumLayer(
        mc,
        [oq.PauliString("ZIII"), oq.PauliString("IIIZ")],
        input_parameters=in_p,
        weight_parameters=w_p,
        max_bond_dimension=8,
        seed=42,
    )
    with torch.no_grad():
        layer.weights.add_(0.123)
    x = torch.tensor([[0.25, -0.75]], dtype=torch.float32)
    y_orig = layer(x).detach()

    # 1. Standard pickle round-trip
    restored_pkl = pickle.loads(pickle.dumps(layer))
    assert type(restored_pkl) is type(layer)
    torch.testing.assert_close(restored_pkl.weights, layer.weights)
    torch.testing.assert_close(restored_pkl(x).detach(), y_orig)

    # 2. torch.save / torch.load round-trip
    buf = io.BytesIO()
    torch.save(layer, buf)
    buf.seek(0)
    restored_torch = torch.load(buf, weights_only=False)
    assert type(restored_torch) is type(layer)
    torch.testing.assert_close(restored_torch.weights, layer.weights)
    y_loaded = restored_torch(x)
    torch.testing.assert_close(y_loaded.detach(), y_orig)
    y_loaded.sum().backward()
    assert (
        restored_torch.weights.grad is not None
        and torch.isfinite(restored_torch.weights.grad).all()
    )


# ---------------------------------------------------------------------------
# Defect 7: jax_mps_layer & jax_mps_jvp_layer preserve bfloat16 / float16
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_jax_mps_layer_and_jvp_preserve_low_precision_dtypes(dtype_name: str) -> None:
    """Preserve bfloat16 and float16 in the JAX primal and JVP readouts."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    dt = getattr(jnp, dtype_name)
    mc, in_p, w_p = build_mps_brickwall_circuit(num_qubits=3, depth=1, input_dim=2, entangler="rzz")
    obs = [oq.PauliString("ZII"), oq.PauliString("IZI")]

    vjp_fn = jax_mps_layer(
        mc, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=4
    )
    jvp_fn = jax_mps_jvp_layer(
        mc, obs, input_parameters=in_p, weight_parameters=w_p, max_bond_dimension=4
    )

    x = jnp.array([0.3, -0.4], dtype=dt)
    w = jnp.linspace(0.1, 0.5, len(w_p), dtype=dt)

    y_vjp = vjp_fn(x, w)
    assert y_vjp.dtype == dt
    gx, gw = jax.grad(lambda xa, wa: vjp_fn(xa, wa).sum(), argnums=(0, 1))(x, w)
    assert gx.dtype == dt and gw.dtype == dt
    assert bool(jnp.all(jnp.isfinite(gx))) and bool(jnp.all(jnp.isfinite(gw)))

    y_jvp, dy_jvp = jax.jvp(jvp_fn, (x, w), (jnp.ones_like(x), jnp.ones_like(w)))
    assert y_jvp.dtype == dt
    assert dy_jvp.dtype == dt
    assert bool(jnp.all(jnp.isfinite(dy_jvp)))

    # Integer inputs still promote cleanly to float32
    x_int = jnp.array([1, 2], dtype=jnp.int32)
    w_int = jnp.ones((len(w_p),), dtype=jnp.int32)
    assert vjp_fn(x_int, w_int).dtype == jnp.float32
    assert jvp_fn(x_int, w_int).dtype == jnp.float32


# ---------------------------------------------------------------------------
# Defect 8: fuse_circuit_gates & fusion_program reject non-unitary ops cleanly
# ---------------------------------------------------------------------------


def test_fusion_rejects_non_unitary_measure_and_reset_cleanly() -> None:
    """Reject measurement and reset consistently in both fusion entry points."""
    c_meas = oq.Circuit(2, num_clbits=1).h(0).cx(0, 1).measure(0, 0)
    c_reset = oq.Circuit(2).h(0).reset(0).cx(0, 1)

    for circ in (c_meas, c_reset):
        with pytest.raises(ValidationError):
            fuse_circuit_gates(circ.operations, circ.num_qubits)
        with pytest.raises(ValidationError):
            fusion_program(circ.operations, circ.num_qubits)
        with pytest.raises(ValidationError):
            fusion_program(circ.operations, circ.num_qubits, phase_blocks=True)

    # Barriers alongside unitary gates remain valid
    c_bar = oq.Circuit(2).h(0).barrier(0, 1).cx(0, 1)
    blocks = fuse_circuit_gates(c_bar.operations, c_bar.num_qubits)
    prog = fusion_program(c_bar.operations, c_bar.num_qubits)
    assert len(blocks) == 2
    assert len(prog.groups) == 2


def test_triton_fp64_ptx_preserves_scalar_precision() -> None:
    """Verify fp64/complex128 Triton kernels emit no fp32 scalar parameters or conversions."""
    import os

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("Offline PTX compilation requires the JIT frontend")
    pytest.importorskip("triton", minversion="3.4")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    import openqml.sim._triton_kernels as tk

    target = GPUTarget("cuda", 80, 32)
    specs = [
        (
            tk._grover_reflect_kernel,
            {"psi_a_ptr": "*fp64", "state_ptr": "*fp64", "two_ptr": "*fp64", "dim": "i64"},
            {"BLOCK": 256},
        ),
        (
            tk._apply_pauli_rotation_kernel,
            {
                "state_ptr": "*fp64",
                "out_ptr": "*fp64",
                "coeffs_ptr": "*fp64",
                "dim": "i64",
                "num_tiles": "i64",
                "x_mask": "i64",
                "z_mask": "i64",
            },
            {"BLOCK": 256},
        ),
        (
            tk._apply_depolarizing_density_1q_kernel,
            {
                "rho_ptr": "*fp64",
                "out_ptr": "*fp64",
                "coeffs_ptr": "*fp64",
                "dim": "i64",
                "half_dim": "i64",
                "bit_shift": "i32",
            },
            {"BLOCK": 128},
        ),
        (
            tk._apply_amplitude_damping_density_1q_kernel,
            {
                "rho_ptr": "*fp64",
                "out_ptr": "*fp64",
                "coeffs_ptr": "*fp64",
                "dim": "i64",
                "half_dim": "i64",
                "bit_shift": "i32",
            },
            {"BLOCK": 128},
        ),
        (
            tk._mps_apply_1q_site_kernel,
            {
                "site_ptr": "*fp64",
                "matrix_ptr": "*fp64",
                "output_ptr": "*fp64",
                **dict.fromkeys(
                    ("batch", "chi_l", "chi_r", "sb", "sl", "sp", "sr", "mb", "mr", "mc"), "i32"
                ),
            },
            {"BLOCK": 64},
        ),
        (
            tk._qaoa_cost_phase_kernel,
            {
                "psi_r_ptr": "*fp64",
                "psi_i_ptr": "*fp64",
                "cost_ptr": "*fp64",
                "gamma_ptr": "*fp64",
                "dim": "i64",
            },
            {"BLOCK": 256},
        ),
        (
            tk._sb_symplectic_wall_kernel,
            {
                "x_ptr": "*fp64",
                "y_ptr": "*fp64",
                "field_ptr": "*fp64",
                "params_ptr": "*fp64",
                "total_elems": "i64",
            },
            {"BLOCK": 256},
        ),
    ]
    for fn, scalars, constants in specs:
        sig = {arg: scalars.get(arg, "constexpr") for arg in fn.arg_names}
        compiled = compile(ASTSource(fn, sig, constants), target=target, options={"num_warps": 4})
        ptx = compiled.asm["ptx"]
        assert ".target sm_80" in ptx and compiled.asm["cubin"]
        assert ".param .f32" not in ptx
        assert "cvt.f64.f32" not in ptx


def test_triton_linearized_kernels_and_bounds_guards() -> None:
    """Verify linearized 1D-grid Triton kernels and boundary validation guards."""
    import os

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires TRITON_INTERPRET=1")
    pytest.importorskip("triton", minversion="3.4")
    torch = pytest.importorskip("torch")

    import openqml.sim._triton_kernels as tk
    from openqml.sim._triton_phase import launch_diagonal

    torch.manual_seed(17)
    # 1. Power-of-two and mask bounds guards
    with pytest.raises(ValueError, match="power of two"):
        tk.launch_pauli_inner_product(
            torch.randn(6, dtype=torch.complex128),
            torch.randn(6, dtype=torch.complex128),
            [0],
            [0],
            [0],
        )
    with pytest.raises(ValueError, match="power of two"):
        tk.launch_fused_batched_pauli_expectations(
            torch.randn(2, 6, dtype=torch.complex128), [0], [0], [0]
        )
    with pytest.raises(ValueError, match="equal length"):
        tk.launch_fused_batched_pauli_expectations(
            torch.randn(2, 4, dtype=torch.complex128), [0, 1], [0], [0, 0]
        )
    with pytest.raises(ValueError, match="x_masks"):
        tk.launch_fused_batched_pauli_expectations(
            torch.randn(2, 4, dtype=torch.complex128), [4], [0], [0]
        )
    with pytest.raises(ValueError, match="angle index"):
        launch_diagonal(
            torch.randn(2, 4, dtype=torch.complex128),
            torch.randn(2, 1, dtype=torch.float64),
            [(1, 0, 0, 5, 1.0, 0.0)],
        )

    # 2. Adjoint VJP tape with lazy-conjugated 1Q matrix
    psi = torch.randn(1, 4, dtype=torch.complex128)
    psi = psi / psi.norm(dim=-1, keepdim=True)
    costate = torch.randn(1, 4, dtype=torch.complex128)
    u = torch.tensor([[0.0, 1.0j], [-1.0j, 0.0]], dtype=torch.complex128).conj()
    s_out, c_out, grads = tk.launch_adjoint_vjp_tape(psi, costate, [1], [1], [[0]], [u])
    assert (
        torch.isfinite(s_out).all() and torch.isfinite(c_out).all() and torch.isfinite(grads).all()
    )

    # 3. Zero-dim fidelity batch returns zeros, not uninitialized memory
    zero_fid = tk.launch_state_density_fidelity_batch(
        torch.empty((3, 0), dtype=torch.complex128),
        torch.empty((0, 0), dtype=torch.complex128),
    )
    assert torch.equal(zero_fid, torch.zeros(3, dtype=torch.float64))

    # 4. FWHT rejects 2D batched inputs
    with pytest.raises(ValueError, match="1D tensor"):
        tk.launch_fwht_real(torch.ones((2, 4), dtype=torch.float64))
    with pytest.raises(ValueError, match="1D tensor"):
        tk.launch_fwht_complex(torch.ones((2, 4), dtype=torch.complex128))

    # 5. Classical shadow rejects S == 0
    with pytest.raises(ValueError, match="S >= 1"):
        tk.launch_shadow_pauli_expectation(
            torch.empty((0, 2), dtype=torch.int8),
            torch.empty((0, 2), dtype=torch.int8),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int8),
        )

    # 6. NQS RBM local energy clamps extreme log_ratio without NaN
    from types import SimpleNamespace

    e_loc = tk.launch_nqs_rbm_local_energy(
        torch.tensor([[-1.0, 1.0]], dtype=torch.float64),
        torch.tensor([1000.0, 0.0], dtype=torch.complex128),
        torch.zeros((2,), dtype=torch.complex128),
        torch.zeros((2, 2), dtype=torch.complex128),
        [SimpleNamespace(coeff=1.0, z_indices=(), y_indices=(), flip_indices=(0,))],
    )
    assert torch.isfinite(e_loc).all()

    # 7. Grover, Pauli rotation, density channels, QAOA, SB, Ising parity
    pa = torch.randn(8, dtype=torch.complex128)
    pa = pa / pa.norm()
    st = torch.randn(8, dtype=torch.complex128)
    st = st / st.norm()
    g_out = tk.launch_grover_power(pa, st, 0, 2)
    assert torch.allclose(g_out.norm(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12)

    rot_out = tk.launch_pauli_rotation(st.unsqueeze(0), 0b101, 0b011, 1, 0.37)
    assert torch.allclose(rot_out.norm(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12)

    rho = torch.outer(st, st.conj())
    for fn, args in (
        (tk.launch_depolarizing_density_1q, (rho, 0, 0.15)),
        (tk.launch_amplitude_damping_density_1q, (rho, 0, 0.2)),
        (tk.launch_phase_damping_density_1q, (rho, 1, 0.25)),
        (tk.launch_depolarizing_density_2q, (rho, 0, 2, 0.1)),
        (tk.launch_generalized_amplitude_damping_density_1q, (rho, 0, 0.2, 0.3)),
    ):
        r_out = fn(*args)
        assert torch.allclose(
            torch.trace(r_out).real, torch.tensor(1.0, dtype=torch.float64), atol=1e-12
        )

    cost = tk.launch_ising_cost_diag(
        torch.tensor([[0.0, 0.5], [0.5, 0.0]], dtype=torch.float64),
        torch.tensor([0.1, -0.2], dtype=torch.float64),
        offset=0.25,
    )
    q_state, q_energy = tk.launch_qaoa_ising_layer(
        torch.full((4,), 0.5, dtype=torch.complex128), cost, [0.4], [0.3]
    )
    assert torch.allclose(q_state.norm(), torch.tensor(1.0, dtype=torch.float64), atol=1e-12)
    assert torch.isfinite(q_energy)


def test_triton_gram_adjoint_phase_1d_grid_and_int64_ptx() -> None:
    """Verify 1D grid linearization and 64-bit shift PTX for gram/adjoint/phase kernels."""
    import os

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("Offline PTX compilation requires the JIT frontend")
    triton = pytest.importorskip("triton", minversion="3.4")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    import openqml.sim._triton_kernels as tk

    target = GPUTarget("cuda", 80, 32)
    specs = [
        (
            tk._state_overlap_gram_kernel,
            {"states_ptr": "*fp64", "out_ptr": "*fp64", "batch": "i64", "dim": "i64"},
            {"BLOCK": 256},
        ),
        (
            tk._fubini_study_gram_kernel,
            {
                "dpsi_ptr": "*fp64",
                "ov_re_ptr": "*fp64",
                "ov_im_ptr": "*fp64",
                "out_ptr": "*fp64",
                "n_params": "i64",
                "dim": "i64",
            },
            {"BLOCK": 256},
        ),
        (
            tk._adjoint_1q_vjp_kernel,
            {
                "sr_ptr": "*fp64",
                "si_ptr": "*fp64",
                "cr_ptr": "*fp64",
                "ci_ptr": "*fp64",
                "mat_ptr": "*fp64",
                "partial_ptr": "*fp64",
                "half_dim": "i64",
                "bit_shift": "i32",
                "op_type": "i32",
                "is_last": "i32",
                "grid_n": "i64",
            },
            {"BLOCK": 256},
        ),
        (
            tk._apply_phase_table_kernel,
            {
                "sr_ptr": "*fp64",
                "si_ptr": "*fp64",
                "pr_ptr": "*fp64",
                "pi_ptr": "*fp64",
                "shifts_ptr": "*i64",
                "dim": "i64",
                "k_qubits": "i32",
            },
            {"BLOCK": 256},
        ),
    ]
    for fn, sig, consts in specs:
        ptx = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=consts), target=target).asm[
            "ptx"
        ]
        assert "%ctaid.y" not in ptx
        if fn is tk._apply_phase_table_kernel:
            assert "shl.b32" not in ptx
            assert "shr.u64" in ptx
        if fn is tk._adjoint_1q_vjp_kernel:
            assert "shl.b64" in ptx and "shr.u64" in ptx


def test_triton_gram_kernels_interpret_accuracy() -> None:
    """Verify linearized 1D-grid overlap and Fubini-Study Gram kernels numerically."""
    import os

    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("Requires TRITON_INTERPRET=1")
    pytest.importorskip("triton", minversion="3.4")
    torch = pytest.importorskip("torch")

    import openqml.sim._triton_kernels as tk

    torch.manual_seed(42)
    states = torch.randn(4, 16, dtype=torch.complex128)
    states = states / states.norm(dim=-1, keepdim=True)
    gram = tk.launch_state_overlap_gram(states)
    expected_gram = states.conj() @ states.T
    expected_gram = 0.5 * (expected_gram + expected_gram.conj().T)
    expected_gram.diagonal().imag.zero_()
    assert torch.allclose(gram, expected_gram, atol=1e-12)

    psi = states[0]
    dpsi = torch.randn(3, 16, dtype=torch.complex128)
    fs = tk.launch_fubini_study_gram(psi, dpsi)
    ov = dpsi @ psi.conj()
    expected_fs = (dpsi.conj() @ dpsi.T).real - (
        ov.real[:, None] * ov.real[None, :] + ov.imag[:, None] * ov.imag[None, :]
    )
    expected_fs = 0.5 * (expected_fs + expected_fs.T)
    assert torch.allclose(fs, expected_fs, atol=1e-12)


def test_multi_node_global_peer_mapping() -> None:
    """Verify non-default process_group P2P helper maps subgroup-local rank to global rank."""
    from types import SimpleNamespace

    from openqml.sim.multi_node import _global_peer

    calls = []

    class _FakeDist:
        @staticmethod
        def get_global_rank(group, local_rank):
            calls.append((group, local_rank))
            return group.ranks[local_rank]

    subgroup = SimpleNamespace(ranks=[2, 3])
    assert _global_peer(_FakeDist, None, 1) == 1
    assert _global_peer(_FakeDist, subgroup, 0) == 2
    assert _global_peer(_FakeDist, subgroup, 1) == 3
    assert calls == [(subgroup, 0), (subgroup, 1)]
