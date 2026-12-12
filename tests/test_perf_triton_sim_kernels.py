"""Correctness, lazy-import, PTX, and performance tests for Triton statevector kernels."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _apply_matrix_ref(state, mat, wires, width):
    """Reference dense statevector gate application via tensor contraction."""
    import torch

    batch = state.shape[:-1]
    k = len(wires)
    other = [q for q in range(width) if q not in wires]
    t = state.reshape(batch + (2,) * width)
    nb = len(batch)
    perm = list(range(nb)) + [nb + q for q in wires] + [nb + q for q in other]
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    tp = t.permute(perm).reshape(batch + (1 << k, -1))
    out = torch.matmul(mat, tp)
    out = out.reshape(batch + (2,) * k + (2,) * len(other)).permute(inv)
    return out.reshape(batch + (1 << width,))


def _pauli_matrix_ref(x_mask: int, z_mask: int, y_mod4: int, width: int, dtype):
    """Build dense 2^n x 2^n matrix for Pauli operator with (x_mask, z_mask, y_mod4)."""
    import torch

    dim = 1 << width
    mat = torch.zeros((dim, dim), dtype=dtype)
    phase = (1.0, -1.0j, -1.0, 1.0j)[y_mod4 & 3]
    for j in range(dim):
        k = j ^ x_mask
        sgn = -1.0 if ((j & z_mask).bit_count() & 1) else 1.0
        mat[j, k] = sgn * phase
    return mat


def _is_triton_interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def test_strict_lazy_imports_subprocess() -> None:
    """Importing openqml, openqml.sim, and _triton_kernels never eagerly loads heavy runtimes."""
    env = os.environ.copy()
    env["PYTHONPATH"] = _REPO_SRC
    forbidden = ("torch", "triton", "jax", "flax", "optax")
    for mod in ("openqml", "openqml.sim", "openqml.sim._triton_kernels"):
        code = (
            f"import sys; import {mod}; "
            f"loaded = [m for m in {forbidden!r} if m in sys.modules]; "
            "assert not loaded, f'Eagerly imported: {loaded}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mod}: {proc.stderr}"


@pytest.mark.parametrize(
    ("dtype_name", "atol"),
    [("complex64", 1e-5), ("complex128", 1e-12)],
)
def test_launch_fused_batched_2q_parity(dtype_name: str, atol: float) -> None:
    """Verify launch_fused_batched_2q matches dense reference for ordered and reversed wires."""
    torch = pytest.importorskip("torch")
    import openqml.sim._triton_kernels as tk

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(11)
    width = 5
    state = torch.randn(3, 1 << width, dtype=dtype)
    mat = torch.randn(4, 4, dtype=dtype)

    for wires in ((0, 1), (1, 4), (4, 1), (3, 0)):
        got = tk.launch_fused_batched_2q(state, mat, wires, width)
        ref = _apply_matrix_ref(state, mat, wires, width)
        assert float((got - ref).abs().max().item()) < atol


@pytest.mark.parametrize(
    ("dtype_name", "atol"),
    [("complex64", 1e-5), ("complex128", 1e-12)],
)
def test_launch_fused_batched_pauli_expectations_parity(dtype_name: str, atol: float) -> None:
    """Verify batched Pauli expectations across diagonal, off-diagonal, and Y-phase words."""
    torch = pytest.importorskip("torch")
    import openqml.sim._triton_kernels as tk

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(12)
    width = 4
    dim = 1 << width
    state = torch.randn(4, dim, dtype=dtype)
    state = state / state.norm(dim=-1, keepdim=True)

    x_masks = [0, 0, 0, 1, 3, 5, 1, 5, 12]
    z_masks = [0, 5, 15, 0, 2, 7, 10, 12, 12]
    y_mod4 = [0, 0, 0, 0, 1, 2, 3, 1, 2]

    got = tk.launch_fused_batched_pauli_expectations(state, x_masks, z_masks, y_mod4)
    refs = []
    for xm, zm, ym in zip(x_masks, z_masks, y_mod4, strict=True):
        op = _pauli_matrix_ref(xm, zm, ym, width, dtype)
        val = torch.einsum("bi,ij,bj->b", state.conj(), op, state).real
        refs.append(val)
    ref = torch.stack(refs, dim=-1)
    assert float((got - ref).abs().max().item()) < atol


@pytest.mark.parametrize(
    ("dtype_name", "atol"),
    [("complex64", 1e-5), ("complex128", 1e-12)],
)
def test_density_channels_and_pauli_expectation_parity(dtype_name: str, atol: float) -> None:
    """Verify 1Q/2Q density channels and density Pauli expectations match Kraus definitions."""
    torch = pytest.importorskip("torch")
    import openqml.sim._triton_kernels as tk

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(13)
    width = 4
    dim = 1 << width
    psi = torch.randn(dim, dtype=dtype)
    psi = psi / psi.norm()
    rho = torch.outer(psi, psi.conj())

    def apply_kraus_1q(r, kraus_list, bit_shift):
        q = width - 1 - bit_shift
        out = torch.zeros_like(r)
        for k in kraus_list:
            k_full = torch.eye(1, dtype=dtype)
            for idx in range(width):
                k_full = torch.kron(k_full, k if idx == q else torch.eye(2, dtype=dtype))
            out = out + k_full @ r @ k_full.conj().T
        return out

    # 1Q Depolarizing
    p = 0.18
    eye2 = torch.eye(2, dtype=dtype)
    px = torch.tensor([[0, 1], [1, 0]], dtype=dtype)
    py = torch.tensor([[0, -1j], [1j, 0]], dtype=dtype)
    pz = torch.tensor([[1, 0], [0, -1]], dtype=dtype)
    k_dep = [
        math.sqrt(1.0 - p) * eye2,
        math.sqrt(p / 3.0) * px,
        math.sqrt(p / 3.0) * py,
        math.sqrt(p / 3.0) * pz,
    ]
    got_dep = tk.launch_depolarizing_density_1q(rho, 1, p)
    ref_dep = apply_kraus_1q(rho, k_dep, 1)
    assert float((got_dep - ref_dep).abs().max().item()) < atol

    # 1Q Amplitude damping
    gamma = 0.25
    k_ad = [
        torch.tensor([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=dtype),
        torch.tensor([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=dtype),
    ]
    got_ad = tk.launch_amplitude_damping_density_1q(rho, 2, gamma)
    ref_ad = apply_kraus_1q(rho, k_ad, 2)
    assert float((got_ad - ref_ad).abs().max().item()) < atol

    # 1Q Phase damping
    k_pd = [
        torch.tensor([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=dtype),
        torch.tensor([[0.0, 0.0], [0.0, math.sqrt(gamma)]], dtype=dtype),
    ]
    got_pd = tk.launch_phase_damping_density_1q(rho, 0, gamma)
    ref_pd = apply_kraus_1q(rho, k_pd, 0)
    assert float((got_pd - ref_pd).abs().max().item()) < atol

    # 1Q Generalized amplitude damping
    p_ex = 0.35
    k_gad = [
        math.sqrt(1.0 - p_ex)
        * torch.tensor([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=dtype),
        math.sqrt(1.0 - p_ex) * torch.tensor([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=dtype),
        math.sqrt(p_ex) * torch.tensor([[math.sqrt(1.0 - gamma), 0.0], [0.0, 1.0]], dtype=dtype),
        math.sqrt(p_ex) * torch.tensor([[0.0, 0.0], [math.sqrt(gamma), 0.0]], dtype=dtype),
    ]
    got_gad = tk.launch_generalized_amplitude_damping_density_1q(rho, 3, gamma, p_ex)
    ref_gad = apply_kraus_1q(rho, k_gad, 3)
    assert float((got_gad - ref_gad).abs().max().item()) < atol

    # 2Q Depolarizing
    got_dep2 = tk.launch_depolarizing_density_2q(rho, 0, 2, 0.12)
    assert float((torch.trace(got_dep2).real - 1.0).abs().item()) < atol
    assert float((got_dep2 - got_dep2.conj().T).abs().max().item()) < atol

    # Density Pauli expectation
    x_masks = [0, 0, 1, 5, 5, 10]
    z_masks = [3, 12, 0, 2, 7, 10]
    y_mod4 = [0, 0, 0, 1, 2, 3]
    got_exp = tk.launch_density_pauli_expectation(rho, x_masks, z_masks, y_mod4)
    ref_exp = torch.tensor(
        [
            torch.trace(rho @ _pauli_matrix_ref(xm, zm, ym, width, dtype)).real
            for xm, zm, ym in zip(x_masks, z_masks, y_mod4, strict=True)
        ],
        dtype=rho.real.dtype,
    )
    assert float((got_exp - ref_exp).abs().max().item()) < atol


@pytest.mark.parametrize(
    ("dtype_name", "atol"),
    [("complex64", 1e-5), ("complex128", 1e-12)],
)
def test_grover_and_commutator_gradient_parity(dtype_name: str, atol: float) -> None:
    """Verify Grover power iteration and ADAPT commutator gradient parity."""
    torch = pytest.importorskip("torch")
    import openqml.sim._triton_kernels as tk

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(14)
    width = 4
    dim = 1 << width
    pa = torch.randn(dim, dtype=dtype)
    pa = pa / pa.norm()
    st = torch.randn(dim, dtype=dtype)
    st = st / st.norm()

    got_g = tk.launch_grover_power(pa, st, 2, 5)
    ref_g = st.clone()
    mask = 1 << 2
    for _ in range(5):
        for idx in range(dim):
            if idx & mask:
                ref_g[idx] = -ref_g[idx]
        ref_g = 2.0 * torch.vdot(pa, ref_g) * pa - ref_g
    assert float((got_g - ref_g).abs().max().item()) < atol

    chi = torch.randn(dim, dtype=dtype)
    x_masks = [0, 1, 3, 5, 1, 5]
    z_masks = [5, 0, 2, 7, 12, 10]
    y_mod4 = [0, 0, 1, 2, 3, 1]
    got_c = tk.launch_pauli_commutator_gradient(chi, st, x_masks, z_masks, y_mod4)
    ref_c = torch.tensor(
        [
            2.0 * torch.vdot(chi, _pauli_matrix_ref(xm, zm, ym, width, dtype) @ st).imag
            for xm, zm, ym in zip(x_masks, z_masks, y_mod4, strict=True)
        ],
        dtype=chi.real.dtype,
    )
    assert float((got_c - ref_c).abs().max().item()) < atol


@pytest.mark.parametrize(
    ("dtype_name", "atol"),
    [("complex64", 1e-5), ("complex128", 1e-12)],
)
def test_triton_interpret_gate_tape_fusion_and_kernels_parity(dtype_name: str, atol: float) -> None:
    """Verify 1Q fast path, 2Q/3Q fusion in launch_gate_tape, QAOA radix-4 mixer, and FWHT."""
    if not _is_triton_interpret():
        pytest.skip("Requires TRITON_INTERPRET=1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    import openqml.sim._triton_kernels as tk

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(15)
    width = 5
    dim = 1 << width
    state = torch.randn(3, dim, dtype=dtype)

    # 1. Single-qubit fast kernel path
    u1 = torch.randn(2, 2, dtype=dtype)
    for q in (0, 2, 4):
        got = tk.launch_gate(state, u1, (q,), width)
        ref = _apply_matrix_ref(state, u1, (q,), width)
        assert float((got - ref).abs().max().item()) < atol

    # 2. Gate tape fusion (1Q + 1Q + reversed 2Q + 1Q + 3Q)
    u2a = torch.randn(4, 4, dtype=dtype)
    u2b = torch.randn(4, 4, dtype=dtype)
    u3 = torch.randn(8, 8, dtype=dtype)
    u1b = torch.randn(2, 2, dtype=dtype)
    arities = [1, 1, 2, 1, 1, 2, 3, 1, 1]
    qubits = [(0,), (1,), (1, 0), (0,), (2,), (2, 4), (0, 2, 4), (3,), (3,)]
    mats = [u1, u1b, u2a, u1, u1b, u2b, u3, u1, u1b]

    fused_ops = tk._fuse_gate_tape_ops(list(zip(qubits, mats, strict=True)), state.device, dtype)
    assert len(fused_ops) < len(arities)

    got_tape = tk.launch_gate_tape(state, arities, qubits, mats)
    ref_tape = state.clone()
    for q, m in zip(qubits, mats, strict=True):
        ref_tape = _apply_matrix_ref(ref_tape, m, q, width)
    assert float((got_tape - ref_tape).abs().max().item()) < atol

    # 3. 3Q kernel parity (forward + adjoint)
    got_3q = tk.launch_gate_3q(state, u3, (4, 1, 0), width, adjoint=True)
    ref_3q = _apply_matrix_ref(state, u3.conj().T, (4, 1, 0), width)
    assert float((got_3q - ref_3q).abs().max().item()) < atol

    # 4. Phase table batched parity
    phases = torch.exp(1j * torch.randn(4, dtype=torch.float64)).to(dtype)
    got_pt = tk.launch_apply_phase_table(state, (1, 3), phases)
    ref_pt = state.clone()
    for idx in range(dim):
        b0 = (idx >> (width - 1 - 1)) & 1
        b1 = (idx >> (width - 1 - 3)) & 1
        ref_pt[:, idx] = ref_pt[:, idx] * phases[(b0 << 1) | b1]
    assert float((got_pt - ref_pt).abs().max().item()) < atol


def test_triton_interpret_qaoa_radix4_and_fwht_parity() -> None:
    """Verify radix-4 fused QAOA X-mixer and radix-4 fused FWHT for even and odd qubit counts."""
    if not _is_triton_interpret():
        pytest.skip("Requires TRITON_INTERPRET=1")
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    import openqml.sim._triton_kernels as tk

    torch.manual_seed(16)
    for n_qubits in (4, 5):
        dim = 1 << n_qubits
        psi = torch.randn(dim, dtype=torch.complex128)
        psi = psi / psi.norm()
        cost = torch.randn(dim, dtype=torch.float64)
        gammas = [0.37, -0.52]
        betas = [0.41, 0.29]

        got_state, got_energy = tk.launch_qaoa_ising_layer(psi, cost, gammas, betas)

        ref_state = psi.clone()
        for g, b in zip(gammas, betas, strict=True):
            ref_state = ref_state * torch.exp(-1j * g * cost)
            cb, sb = math.cos(b), math.sin(b)
            rx = torch.tensor([[cb, -1j * sb], [-1j * sb, cb]], dtype=torch.complex128)
            for q in range(n_qubits):
                ref_state = _apply_matrix_ref(ref_state, rx, (q,), n_qubits)
        ref_energy = torch.sum((ref_state.abs() ** 2) * cost)
        assert float((got_state - ref_state).abs().max().item()) < 1e-12
        assert float((got_energy - ref_energy).abs().item()) < 1e-12

        # Complex FWHT (normalize=1 -> H^{\otimes n})
        got_fwht = tk.launch_fwht_complex(psi, normalize=1)
        h1 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.complex128) / math.sqrt(2.0)
        ref_fwht = psi.clone()
        for q in range(n_qubits):
            ref_fwht = _apply_matrix_ref(ref_fwht, h1, (q,), n_qubits)
        assert float((got_fwht - ref_fwht).abs().max().item()) < 1e-12

        # Real FWHT (normalize=0 and 2)
        vec = torch.randn(dim, dtype=torch.float64)
        got_r0 = tk.launch_fwht_real(vec, normalize=0)
        got_r2 = tk.launch_fwht_real(got_r0, normalize=2)
        assert float((got_r2 - vec).abs().max().item()) < 1e-12


def test_new_kernels_offline_sm80_ptx_compilation() -> None:
    """Verify new and optimized Triton kernels compile cleanly to sm_80 PTX without fp32 downcast."""
    if _is_triton_interpret():
        pytest.skip("Offline PTX compilation requires JIT frontend")
    triton = pytest.importorskip("triton", minversion="3.4")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    import openqml.sim._triton_kernels as tk

    target = GPUTarget("cuda", 80, 32)
    specs = [
        (
            tk._apply_gate_1q_fast_kernel,
            {
                "state_ptr": "*fp64",
                "mat_ptr": "*fp64",
                "out_ptr": "*fp64",
                "groups": "i64",
                "num_tiles": "i64",
                "row_stride": "i64",
                "bit_mask": "i64",
                "low_mask": "i64",
            },
            {"BLOCK": 128},
        ),
        (
            tk._fused_batched_2q_kernel,
            {
                "state_ptr": "*fp64",
                "mat_ptr": "*fp64",
                "out_ptr": "*fp64",
                "row_stride": "i64",
                "num_groups": "i64",
                "num_tiles": "i64",
                "low_mask": "i64",
                "mid_mask": "i64",
                "bit_hi": "i64",
                "bit_lo": "i64",
            },
            {"BLOCK": 128},
        ),
        (
            tk._qaoa_x_mixer_2q_kernel,
            {
                "psi_r_ptr": "*fp64",
                "psi_i_ptr": "*fp64",
                "trig_ptr": "*fp64",
                "stride": "i64",
                "num_quads": "i64",
            },
            {"BLOCK": 128},
        ),
        (
            tk._fwht_stage2_kernel,
            {
                "x_ptr": "*fp64",
                "half_len": "i64",
                "n_quads": "i64",
            },
            {"BLOCK": 128},
        ),
    ]
    for fn, sig, consts in specs:
        compiled = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=consts), target=target)
        ptx = compiled.asm["ptx"]
        assert ".target sm_80" in ptx and compiled.asm["cubin"]
        assert "cvt.f64.f32" not in ptx
