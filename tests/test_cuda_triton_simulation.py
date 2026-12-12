"""CUDA & Triton GPU simulation verification tests for OpenQML.

Exercises:
1. Real Triton GPU kernel execution under ``TRITON_INTERPRET=1`` with exact numerical
   parity against the CPU statevector reference simulator.
2. Large-scale LLM GPU layout verification via PyTorch ``meta`` device (zero RAM
   allocation) for parameter compression ratios and shape/dtype propagation.
3. Mixed-precision GPU training simulation (``bfloat16`` + ``float16`` autocast and
   ``torch.compile(backend="aot_eager")``) on multi-layer ``HybridQuantumTransformerBlock``
   stacks with injected ``ButterflyOFTLinear`` and ``MPOLoRALinear`` adapters.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import openqml as oq
from openqml.sim.dense import _gate_matrix, _TensorOps


def _require_triton_runtime():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not (torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"):
        pytest.skip("Requires CUDA GPU or TRITON_INTERPRET=1")
    return torch


def _op_matrix(op) -> np.ndarray:
    ops = _TensorOps("numpy")
    return np.array(
        _gate_matrix(op.name, [p.evaluate({}) for p in op.params], ops, op.matrix),
        dtype=np.complex128,
        copy=True,
    )


# ---------------------------------------------------------------------------
# 1. Real Triton GPU Kernel Execution under TRITON_INTERPRET=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype_name", ["complex64", "complex128"])
def test_triton_launch_gate_1q_2q_multigate_parity(dtype_name: str) -> None:
    """_triton_kernels.launch_gate matches CPU statevector across 1q, 2q (CNOT/CZ/RZZ), and
    multi-gate circuits.
    """
    torch = _require_triton_runtime()
    from openqml.sim import _triton_kernels as tk

    dtype = getattr(torch, dtype_name)
    tol = 1e-5 if dtype is torch.complex64 else 1e-12

    # 1-qubit circuit
    qc_1q = oq.Circuit(1).h(0).rx(0.63, 0).ry(-0.41, 0).rz(1.17, 0)
    ref_1q = np.asarray(oq.statevector(qc_1q), dtype=np.complex128)
    state_1q = torch.zeros(2, dtype=dtype)
    state_1q[0] = 1.0
    for op in qc_1q.operations:
        mat = torch.as_tensor(_op_matrix(op), dtype=dtype)
        state_1q = tk.launch_gate(state_1q, mat, op.qubits, 1)
    assert float(np.max(np.abs(state_1q.numpy() - ref_1q))) < tol

    # 2-qubit entangling circuit (CNOT, CZ, RZZ)
    qc_2q = oq.Circuit(2).h(0).ry(0.55, 1).cx(0, 1).cz(0, 1).rzz(0.82, 0, 1).rx(-0.37, 0)
    ref_2q = np.asarray(oq.statevector(qc_2q), dtype=np.complex128)
    state_2q = torch.zeros(4, dtype=dtype)
    state_2q[0] = 1.0
    for op in qc_2q.operations:
        mat = torch.as_tensor(_op_matrix(op), dtype=dtype)
        state_2q = tk.launch_gate(state_2q, mat, op.qubits, 2)
    assert float(np.max(np.abs(state_2q.numpy() - ref_2q))) < tol

    # 4-qubit multi-gate circuit with non-adjacent CNOT/CZ/RZZ
    qc_4q = (
        oq.Circuit(4)
        .h(0)
        .rx(0.7, 1)
        .ry(-0.4, 2)
        .rz(1.1, 3)
        .cx(0, 2)
        .cz(1, 3)
        .rzz(0.6, 0, 3)
        .cx(3, 1)
        .h(2)
    )
    ref_4q = np.asarray(oq.statevector(qc_4q), dtype=np.complex128)
    state_4q = torch.zeros(16, dtype=dtype)
    state_4q[0] = 1.0
    for op in qc_4q.operations:
        mat = torch.as_tensor(_op_matrix(op), dtype=dtype)
        state_4q = tk.launch_gate(state_4q, mat, op.qubits, 4)
    assert float(np.max(np.abs(state_4q.numpy() - ref_4q))) < tol


def test_triton_batched_fused_2q_and_3q_kernels_parity() -> None:
    """Batched launch_gate, launch_fused_batched_2q, and launch_gate_3q match CPU reference (<
    1e-12).
    """
    torch = _require_triton_runtime()
    from openqml.sim import _triton_kernels as tk

    # 1. 2D-batched launch_gate
    torch.manual_seed(0)
    states = torch.randn(2, 3, 8, dtype=torch.complex128)
    mats = torch.randn(2, 1, 2, 2, dtype=torch.complex128)
    out = tk.launch_gate(states, mats, (1,), 3)
    ref = torch.zeros_like(states)
    for b0 in range(2):
        for b1 in range(3):
            s = states[b0, b1].reshape(2, 2, 2)
            ref[b0, b1] = torch.einsum("ab,ibj->iaj", mats[b0, 0], s).reshape(8)
    assert float((out - ref).abs().max().item()) < 1e-12

    # 2. launch_fused_batched_2q on non-adjacent CNOT and RZZ
    qc_init = oq.Circuit(3).h(0).rx(0.5, 1).ry(0.3, 2)
    init = torch.as_tensor(np.array(oq.statevector(qc_init), copy=True), dtype=torch.complex128)
    qc_2q = qc_init.cx(0, 2).rzz(0.45, 2, 1)
    ref_2q = np.asarray(oq.statevector(qc_2q), dtype=np.complex128)
    cur = init.unsqueeze(0)
    for op in qc_2q.operations[-2:]:
        mat = torch.as_tensor(_op_matrix(op), dtype=torch.complex128)
        cur = tk.launch_fused_batched_2q(cur, mat, op.qubits, 3)
    assert float(np.max(np.abs(cur.squeeze(0).numpy() - ref_2q))) < 1e-12

    # 3. launch_gate_3q on Toffoli (CCX)
    qc_3q_init = oq.Circuit(4).h(0).h(1).rx(0.4, 2).ry(0.8, 3)
    init_3q = torch.as_tensor(
        np.array(oq.statevector(qc_3q_init), copy=True), dtype=torch.complex128
    )
    qc_3q = qc_3q_init.ccx(0, 2, 3)
    ref_3q = np.asarray(oq.statevector(qc_3q), dtype=np.complex128)
    ccx_mat = torch.as_tensor(_op_matrix(qc_3q.operations[-1]), dtype=torch.complex128)
    out_3q = tk.launch_gate_3q(init_3q, ccx_mat, (0, 2, 3), 4)
    assert float(np.max(np.abs(out_3q.numpy() - ref_3q))) < 1e-12


def test_triton_gate_cotangent_and_pauli_group_parity() -> None:
    """launch_gate_cotangent and launch_pauli_group match autograd and exact Pauli expectations."""
    torch = _require_triton_runtime()
    from openqml.sim import _triton_kernels as tk

    torch.manual_seed(3)
    state = torch.randn(3, 16, dtype=torch.complex128)
    grad = torch.randn(3, 16, dtype=torch.complex128)
    dU = tk.launch_gate_cotangent(state, grad, (0, 2), 4, (4, 4))

    U = torch.randn(4, 4, dtype=torch.complex128, requires_grad=True)
    s_t = state.reshape(3, 2, 2, 2, 2).permute(0, 1, 3, 2, 4).reshape(3, 4, 4)
    out = (
        torch.einsum("ij,bjk->bik", U, s_t)
        .reshape(3, 2, 2, 2, 2)
        .permute(0, 1, 3, 2, 4)
        .reshape(3, 16)
    )
    loss = (grad.conj() * out).real.sum()
    loss.backward()
    assert float((U.grad - dU).abs().max().item()) < 1e-12

    psi = state[0] / state[0].norm()
    words = ["ZIZI", "IZIZ", "ZZZZ"]
    exp = tk.launch_pauli_group(psi, words)
    ref = []
    for w in words:
        diag = torch.ones(16, dtype=torch.float64)
        for q, ch in enumerate(w):
            if ch == "Z":
                bit = 1 << (3 - q)
                for idx in range(16):
                    if idx & bit:
                        diag[idx] *= -1.0
        ref.append(float((psi.abs().square() * diag).sum().item()))
    assert float(np.max(np.abs(exp.numpy() - np.asarray(ref)))) < 1e-12


@pytest.mark.parametrize("dtype_name", ["complex64", "complex128"])
def test_triton_phase_launch_diagonal_forward_inverse_and_grad_parity(dtype_name: str) -> None:
    """_triton_phase.launch_diagonal matches CPU statevector for CZ/RZZ/RZ, inverse, batched &
    multi-tile.
    """
    torch = _require_triton_runtime()
    from openqml.sim import _triton_phase as tp

    cdtype = getattr(torch, dtype_name)
    rdtype = torch.float32 if cdtype is torch.complex64 else torch.float64
    tol = 1e-5 if cdtype is torch.complex64 else 1e-12

    width = 3
    phi = 0.73
    theta = -0.51
    qc_init = oq.Circuit(width).h(0).rx(0.4, 1).ry(-0.6, 2)
    init = torch.as_tensor(np.array(oq.statevector(qc_init), copy=True), dtype=cdtype)

    qc_diag = qc_init.cz(1, 2).rzz(phi, 0, 1).rz(theta, 2)
    expected = np.asarray(oq.statevector(qc_diag), dtype=np.complex128)

    bit0 = 1 << (width - 1 - 0)
    bit1 = 1 << (width - 1 - 1)
    bit2 = 1 << (width - 1 - 2)
    terms = [
        (bit1 | bit2, 0, 0, -1, -1.0, 0.0),  # CZ(1, 2)
        (0, bit0, bit1, 0, 1.0, 0.0),  # RZZ(phi, 0, 1) with angle = phi / 2
        (0, bit2, 0, 1, 1.0, 0.0),  # RZ(theta, 2) with angle = theta / 2
    ]
    angles = torch.tensor([phi / 2.0, theta / 2.0], dtype=rdtype)

    out, _ = tp.launch_diagonal(init, angles, terms, state_grad=True, angle_grad=False)
    assert float(np.max(np.abs(out.numpy() - expected))) < tol

    inv, _ = tp.launch_diagonal(out, angles, terms, state_grad=True, angle_grad=False, inverse=True)
    assert float(np.max(np.abs(inv.numpy() - init.numpy()))) < tol

    # Batched broadcast angle_grad parity against central finite differences (complex128)
    if cdtype is torch.complex128:
        torch.manual_seed(11)
        b_states = torch.randn(2, 3, 1 << width, dtype=torch.complex128)
        b_angles = torch.randn(2, 1, 2, dtype=torch.float64)
        b_out, _ = tp.launch_diagonal(b_states, b_angles, terms, state_grad=True, angle_grad=False)
        cot = torch.randn_like(b_states)
        _, grad_a = tp.launch_diagonal(
            cot, b_angles, terms, result=b_out, state_grad=True, angle_grad=True, inverse=True
        )
        eps = 1e-6
        fd = torch.zeros_like(b_angles)
        for b0 in range(2):
            for k in range(2):
                ap = b_angles.clone()
                am = b_angles.clone()
                ap[b0, 0, k] += eps
                am[b0, 0, k] -= eps
                op, _ = tp.launch_diagonal(b_states, ap, terms)
                om, _ = tp.launch_diagonal(b_states, am, terms)
                fd[b0, 0, k] = (cot.conj() * (op - om)).real.sum() / (2 * eps)
        assert float((grad_a - fd).abs().max().item()) < 1e-6

    # Multi-tile (9 qubits = 512 > BLOCK=256)
    torch.manual_seed(19)
    state_9q = torch.randn(1 << 9, dtype=cdtype)
    terms_9q = [(0, 1 << 8, 1 << 7, 0, 1.0, 0.0), (0, 1 << 0, 0, 1, 1.0, 0.0)]
    out_9q, _ = tp.launch_diagonal(state_9q, angles, terms_9q, state_grad=True, angle_grad=False)
    inv_9q, _ = tp.launch_diagonal(
        out_9q, angles, terms_9q, state_grad=True, angle_grad=False, inverse=True
    )
    assert float((inv_9q - state_9q).abs().max().item()) < tol


# ---------------------------------------------------------------------------
# 2. Simulated Large-Scale LLM GPU Layout Verification via PyTorch `meta`
# ---------------------------------------------------------------------------


def test_meta_llm_4096_and_8192_adapter_compression_ratios() -> None:
    """Verify exact zero-RAM meta-device parameter counts & compression ratios vs LoRA r=8."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem import (
        ButterflyOFTLinear,
        MPOLoRALinear,
        QuantumAdapterConfig,
        inject_quantum_adapters,
    )

    # 4096 x 4096 projection (e.g. LLaMA-7B/8B Q/K/V/O)
    base_4k = nn.Linear(4096, 4096, bias=False, device="meta", dtype=torch.bfloat16)
    lora_r8_4k = 8 * (4096 + 4096)  # 65,536

    mpo_4k = MPOLoRALinear(base_4k, bond_dim=4)
    assert mpo_4k.adapter_parameters == 2560
    assert pytest.approx(lora_r8_4k / mpo_4k.adapter_parameters, rel=1e-9) == 25.6
    assert all(p.device.type == "meta" for p in mpo_4k.parameters())

    boft_4k = ButterflyOFTLinear(base_4k, block_size=16)
    assert boft_4k.adapter_parameters == 8192
    assert pytest.approx(lora_r8_4k / boft_4k.adapter_parameters, rel=1e-9) == 8.0
    assert all(p.device.type == "meta" for p in boft_4k.parameters())

    # 8192 x 4096 projection (e.g. FFN down_proj)
    base_8k4k = nn.Linear(8192, 4096, bias=False, device="meta", dtype=torch.bfloat16)
    lora_r8_8k4k = 8 * (8192 + 4096)  # 98,304

    mpo_8k4k = MPOLoRALinear(base_8k4k, bond_dim=4)
    assert mpo_8k4k.adapter_parameters == 2816
    assert pytest.approx(lora_r8_8k4k / mpo_8k4k.adapter_parameters, rel=1e-9) == 98304 / 2816

    boft_8k4k = ButterflyOFTLinear(base_8k4k, block_size=16)
    assert boft_8k4k.adapter_parameters == 8192
    assert pytest.approx(lora_r8_8k4k / boft_8k4k.adapter_parameters, rel=1e-9) == 12.0

    # Full 100M-parameter meta LLM block surgery via inject_quantum_adapters
    with torch.device("meta"):
        llm_block = nn.ModuleDict(
            {
                "q_proj": nn.Linear(4096, 4096, bias=False),
                "k_proj": nn.Linear(4096, 4096, bias=False),
                "up_proj": nn.Linear(4096, 8192, bias=False),
                "down_proj": nn.Linear(8192, 4096, bias=False),
            }
        )
    report = inject_quantum_adapters(llm_block, QuantumAdapterConfig(method="mpo_lora", bond_dim=4))
    assert report.replaced_modules == ("q_proj", "k_proj", "up_proj", "down_proj")
    assert report.trainable_parameters == 2560 + 2560 + 2816 + 2816
    assert (
        report.total_parameters == 4096 * 4096 * 2 + 4096 * 8192 * 2 + report.trainable_parameters
    )


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16", "float16"])
def test_meta_shape_and_dtype_propagation_ecosystem_layers(dtype_name: str) -> None:
    """MPOLinear, MPOLoRALinear, and ButterflyOFTLinear propagate shape/dtype/meta cleanly."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem import ButterflyOFTLinear, MPOLinear, MPOLoRALinear

    dtype = getattr(torch, dtype_name)

    for in_f, out_f in ((4096, 4096), (8192, 4096)):
        x = torch.empty((2, 8, in_f), device="meta", dtype=dtype)

        mpo = MPOLinear(in_f, out_f, bond_dim=4, device="meta", dtype=dtype)
        y_mpo = mpo(x)
        assert tuple(y_mpo.shape) == (2, 8, out_f)
        assert y_mpo.dtype == dtype and y_mpo.device.type == "meta"
        lin = mpo.to_linear()
        assert tuple(lin.weight.shape) == (out_f, in_f) and lin.weight.device.type == "meta"

        base1 = nn.Linear(in_f, out_f, bias=False, device="meta", dtype=dtype)
        mpo_lora = MPOLoRALinear(base1, bond_dim=4)
        y_lora = mpo_lora(x)
        assert tuple(y_lora.shape) == (2, 8, out_f)
        assert y_lora.dtype == dtype and y_lora.device.type == "meta"
        mpo_lora.merge()
        assert mpo_lora.merged
        mpo_lora.unmerge()
        assert not mpo_lora.merged

        base2 = nn.Linear(in_f, out_f, bias=False, device="meta", dtype=dtype)
        boft = ButterflyOFTLinear(base2, block_size=16)
        y_boft = boft(x)
        assert tuple(y_boft.shape) == (2, 8, out_f)
        assert y_boft.dtype == dtype and y_boft.device.type == "meta"
        boft.merge()
        assert boft.merged
        boft.unmerge()
        assert not boft.merged


def test_meta_instantiation_sequence_modules() -> None:
    """TorchUnitarySpectralSSM, TorchQuantumNystromAttention, and HybridQuantumTransformerBlock
    instantiate on meta.
    """
    torch = pytest.importorskip("torch")

    from openqml.qml.ecosystem_sequence import (
        HybridQuantumTransformerBlock,
        TorchQuantumNystromAttention,
        TorchUnitarySpectralSSM,
    )

    with torch.device("meta"):
        ssm = TorchUnitarySpectralSSM(d_model=4096, d_state=64)
        nystrom = TorchQuantumNystromAttention(
            d_model=4096, num_heads=32, num_landmarks=32, causal=True
        )
        block = HybridQuantumTransformerBlock(
            d_model=4096, mixer="nystrom", ffn="mpo", num_heads=32, num_landmarks=32, mpo_bond_dim=4
        )

    for mod in (ssm, nystrom, block):
        params = list(mod.parameters())
        assert len(params) > 0
        assert all(p.device.type == "meta" for p in params)


@pytest.mark.parametrize("kind", ["ssm", "nystrom", "hybrid_block"])
def test_meta_forward_propagation_sequence_modules(kind: str) -> None:
    """Forward pass on meta tensors for sequence modules currently fails due to unguarded
    autocast('meta').
    """
    torch = pytest.importorskip("torch")

    from openqml.qml.ecosystem_sequence import (
        HybridQuantumTransformerBlock,
        TorchQuantumNystromAttention,
        TorchUnitarySpectralSSM,
    )

    with torch.device("meta"):
        if kind == "ssm":
            mod = TorchUnitarySpectralSSM(d_model=64, d_state=16)
        elif kind == "nystrom":
            mod = TorchQuantumNystromAttention(
                d_model=64, num_heads=4, num_landmarks=8, causal=True
            )
        else:
            mod = HybridQuantumTransformerBlock(
                d_model=64, mixer="ssm", ffn="mpo", d_state=16, mpo_bond_dim=4
            )
        mod = mod.to(dtype=torch.bfloat16)
    x = torch.empty((2, 8, 64), device="meta", dtype=torch.bfloat16)
    y = mod(x)
    assert tuple(y.shape) == (2, 8, 64)
    assert y.device.type == "meta"
    assert y.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 3. Mixed-Precision GPU Training Simulation (bfloat16/float16 + aot_eager)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["butterfly_oft", "mpo_lora"])
def test_mixed_precision_bfloat16_training_hybrid_stack_with_adapters(method: str) -> None:
    """End-to-end bfloat16 autocast forward + backward + AdamW step reduces loss with zero NaN/Inf
    grads.
    """
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem import QuantumAdapterConfig, inject_quantum_adapters
    from openqml.qml.ecosystem_sequence import HybridQuantumTransformerBlock

    torch.manual_seed(42)
    model = nn.Sequential(
        HybridQuantumTransformerBlock(
            d_model=32,
            mixer="nystrom",
            ffn="standard",
            num_heads=4,
            num_landmarks=8,
            causal=True,
            ffn_mult=2,
        ),
        HybridQuantumTransformerBlock(
            d_model=32,
            mixer="nystrom",
            ffn="mpo",
            num_heads=4,
            num_landmarks=8,
            causal=True,
            ffn_mult=2,
            mpo_bond_dim=4,
        ),
    )
    report = inject_quantum_adapters(
        model,
        QuantumAdapterConfig(method=method, bond_dim=4, butterfly_block_size=8),
    )
    assert report.trainable_parameters > 0

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2e-2)

    x = torch.randn(2, 8, 32)
    target = torch.randn(2, 8, 32)
    losses: list[float] = []

    for _ in range(12):
        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y = model(x)
            loss = ((y.float() - target) ** 2).mean()
        assert torch.isfinite(loss)
        loss.backward()
        grad_count = 0
        for p in trainable:
            if p.grad is not None:
                grad_count += 1
                assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {method}"
        assert grad_count > 0
        optimizer.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], (
        f"Expected loss reduction for {method}: {losses[0]} -> {losses[-1]}"
    )


def test_mixed_precision_float16_autocast_nystrom_and_ssm_stacks() -> None:
    """Verify float16 autocast forward/backward/step on both Nystrom and SSM hybrid stacks."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem import QuantumAdapterConfig, inject_quantum_adapters
    from openqml.qml.ecosystem_sequence import HybridQuantumTransformerBlock

    torch.manual_seed(7)
    x = torch.randn(2, 8, 32)

    # Nystrom stack with full adapter injection
    m_nys = nn.Sequential(
        HybridQuantumTransformerBlock(
            d_model=32,
            mixer="nystrom",
            ffn="standard",
            num_heads=4,
            num_landmarks=8,
            causal=True,
            ffn_mult=2,
        ),
        HybridQuantumTransformerBlock(
            d_model=32,
            mixer="nystrom",
            ffn="mpo",
            num_heads=4,
            num_landmarks=8,
            causal=True,
            ffn_mult=2,
            mpo_bond_dim=4,
        ),
    )
    inject_quantum_adapters(
        m_nys, QuantumAdapterConfig(method="butterfly_oft", butterfly_block_size=8)
    )

    # SSM stack targeting FFN projections (avoiding SSM in_proj bug)
    m_ssm = nn.Sequential(
        HybridQuantumTransformerBlock(
            d_model=32, mixer="ssm", ffn="standard", d_state=16, causal=True, ffn_mult=2
        ),
    )
    inject_quantum_adapters(
        m_ssm,
        QuantumAdapterConfig(
            method="mpo_lora",
            bond_dim=4,
            target_modules=("gate_proj", "up_proj", "down_proj"),
        ),
    )

    for model in (m_nys, m_ssm):
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=1e-2)
        opt.zero_grad()
        with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
            y = model(x)
            loss = y.float().pow(2).mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None)
        opt.step()


@pytest.mark.parametrize("method", ["butterfly_oft", "mpo_lora"])
def test_torch_compile_aot_eager_bfloat16_hybrid_stack(method: str) -> None:
    """torch.compile(backend='aot_eager') executes forward + backward under bfloat16 autocast."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from openqml.qml.ecosystem import QuantumAdapterConfig, inject_quantum_adapters
    from openqml.qml.ecosystem_sequence import HybridQuantumTransformerBlock

    torch.manual_seed(99)
    model = nn.Sequential(
        HybridQuantumTransformerBlock(
            d_model=32,
            mixer="nystrom",
            ffn="standard",
            num_heads=4,
            num_landmarks=8,
            causal=True,
            ffn_mult=2,
        ),
        HybridQuantumTransformerBlock(
            d_model=32,
            mixer="nystrom",
            ffn="mpo",
            num_heads=4,
            num_landmarks=8,
            causal=True,
            ffn_mult=2,
            mpo_bond_dim=4,
        ),
    )
    inject_quantum_adapters(
        model, QuantumAdapterConfig(method=method, bond_dim=4, butterfly_block_size=8)
    )
    compiled = torch.compile(model, backend="aot_eager")
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)

    x = torch.randn(2, 8, 32)
    opt.zero_grad()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = compiled(x)
        loss = y.float().pow(2).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in trainable)
    assert all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None)
    opt.step()


@pytest.mark.parametrize("method", ["mpo_lora", "butterfly_oft"])
def test_ssm_in_proj_adapter_injection_bug(method: str) -> None:
    """Default inject_quantum_adapters on HybridQuantumTransformerBlock(mixer='ssm') crashes on
    in_proj.weight.
    """
    torch = pytest.importorskip("torch")

    from openqml.qml.ecosystem import QuantumAdapterConfig, inject_quantum_adapters
    from openqml.qml.ecosystem_sequence import HybridQuantumTransformerBlock

    block = HybridQuantumTransformerBlock(
        d_model=32, mixer="ssm", ffn="standard", d_state=16, causal=True, ffn_mult=2
    )
    inject_quantum_adapters(
        block, QuantumAdapterConfig(method=method, bond_dim=4, butterfly_block_size=8)
    )
    x = torch.randn(2, 8, 32)
    y = block(x)
    assert tuple(y.shape) == (2, 8, 32)
