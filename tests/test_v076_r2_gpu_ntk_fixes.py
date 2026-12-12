"""Regression tests for OpenQML v0.76.2 Round-2 GPU Triton & Autodiff NTK fixes."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from openqml.autodiff.ntk import LazyRichTracker, _centered_cka


def _triton_interpret_enabled() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def _run_in_triton_interpreter(code: str) -> None:
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"TRITON_INTERPRET subprocess failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


# ---------------------------------------------------------------------------
# Fix 1: launch_clifford_rowsum_xor zero-extent grid guard
# ---------------------------------------------------------------------------


def test_launch_clifford_rowsum_xor_zero_extent_returns_early(monkeypatch):
    """n_rows == 0 or n_words == 0 must return immediately without launching the kernel."""
    tk = pytest.importorskip("openqml.sim._triton_kernels")

    def _forbid_triton(*_args, **_kwargs):
        raise AssertionError("Zero-extent inputs should not initialize Triton")

    monkeypatch.setattr(tk, "_TRITON_READY", False)
    monkeypatch.setattr(tk, "_ensure_triton", _forbid_triton)

    # Zero rows
    xt0 = torch.empty((0, 4), dtype=torch.int64)
    zt0 = torch.empty((0, 4), dtype=torch.int64)
    mr0 = torch.empty((0,), dtype=torch.int8)
    ox0, oz0 = tk.launch_clifford_rowsum_xor(xt0, zt0, mr0, 0)
    assert ox0.shape == (0, 4) and oz0.shape == (0, 4)
    assert ox0.dtype == torch.int64 and oz0.dtype == torch.int64

    # Zero words
    xt1 = torch.empty((3, 0), dtype=torch.int64)
    zt1 = torch.empty((3, 0), dtype=torch.int64)
    mr1 = torch.ones((3,), dtype=torch.int8)
    ox1, oz1 = tk.launch_clifford_rowsum_xor(xt1, zt1, mr1, 0)
    assert ox1.shape == (3, 0) and oz1.shape == (3, 0)
    assert ox1.dtype == torch.int64 and oz1.dtype == torch.int64


def test_launch_clifford_rowsum_xor_triton_interpret():
    """Non-empty Clifford rowsum XOR executes accurately under TRITON_INTERPRET=1."""
    pytest.importorskip("triton", minversion="3.4")
    code = """
import torch
import openqml.sim._triton_kernels as tk

xt = torch.tensor([[0b1010, 0b0101], [0b1100, 0b0011], [0b0110, 0b1001]], dtype=torch.int64)
zt = torch.tensor([[0b0001, 0b0010], [0b0100, 0b1000], [0b1111, 0b0000]], dtype=torch.int64)
mr = torch.tensor([0, 1, 1], dtype=torch.int8)
ox, oz = tk.launch_clifford_rowsum_xor(xt, zt, mr, 0)
assert torch.equal(ox[0], xt[0])
assert torch.equal(oz[0], zt[0])
assert torch.equal(ox[1], xt[1] ^ xt[0])
assert torch.equal(oz[1], zt[1] ^ zt[0])
assert torch.equal(ox[2], xt[2] ^ xt[0])
assert torch.equal(oz[2], zt[2] ^ zt[0])
"""
    if _triton_interpret_enabled():
        exec(compile(code, "<clifford_rowsum_xor>", "exec"), {})
    else:
        _run_in_triton_interpreter(code)


# ---------------------------------------------------------------------------
# Fix 2: launch_fused_batched_2q & launch_fused_batched_pauli_expectations
#        TRITON_INTERPRET=1 dispatch & nullcontext guard
# ---------------------------------------------------------------------------


def test_launch_fused_batched_2q_triton_interpret_dispatch_and_parity():
    """
    Under TRITON_INTERPRET=1, launch_fused_batched_2q dispatches the Triton kernel and matches
    fallback.
    """
    pytest.importorskip("triton", minversion="3.4")
    code = """
import torch
import openqml.sim._triton_kernels as tk

assert tk.triton.knobs.runtime.interpret, "Expected TRITON_INTERPRET=1"

# Verify the Triton kernel is actually invoked (not skipped to PyTorch fallback)
orig_kernel = tk._fused_batched_2q_kernel
calls = []

class _SpyKernel:
    def __getitem__(self, grid):
        calls.append(grid)
        return orig_kernel[grid]

tk._fused_batched_2q_kernel = _SpyKernel()
try:
    torch.manual_seed(42)
    for dtype in (torch.complex64, torch.complex128):
        state = torch.randn(2, 3, 16, dtype=dtype)
        state = state / state.norm(dim=-1, keepdim=True)
        # Non-trivial 2-qubit unitary (random QR)
        raw = torch.randn(4, 4, dtype=dtype)
        q, _ = torch.linalg.qr(raw)

        for wires in [(0, 1), (1, 0), (0, 3), (3, 0), (1, 2), (2, 1)]:
            calls.clear()
            out_triton = tk.launch_fused_batched_2q(state, q, wires, 4)
            assert len(calls) == 1, f"Triton kernel was not dispatched for wires={wires}"

            tk.triton.knobs.runtime.interpret = False
            try:
                out_ref = tk.launch_fused_batched_2q(state, q, wires, 4)
            finally:
                tk.triton.knobs.runtime.interpret = True

            atol = 1e-5 if dtype == torch.complex64 else 1e-12
            assert out_triton.shape == state.shape
            assert torch.allclose(out_triton, out_ref, atol=atol), (
                f"Parity mismatch for dtype={dtype}, wires={wires}"
            )
finally:
    tk._fused_batched_2q_kernel = orig_kernel
"""
    if _triton_interpret_enabled():
        exec(compile(code, "<fused_batched_2q>", "exec"), {})
    else:
        _run_in_triton_interpreter(code)


def test_launch_fused_batched_pauli_expectations_triton_interpret_dispatch_and_parity():
    """
    Under TRITON_INTERPRET=1, launch_fused_batched_pauli_expectations dispatches Triton and matches
    fallback.
    """
    pytest.importorskip("triton", minversion="3.4")
    code = """
import torch
import openqml.sim._triton_kernels as tk

assert tk.triton.knobs.runtime.interpret, "Expected TRITON_INTERPRET=1"

orig_kernel = tk._fused_batched_pauli_exp_kernel
calls = []

class _SpyKernel:
    def __getitem__(self, grid):
        calls.append(grid)
        return orig_kernel[grid]

tk._fused_batched_pauli_exp_kernel = _SpyKernel()
try:
    torch.manual_seed(7)
    x_masks = [0b0000, 0b0101, 0b1010, 0b1111, 0b0011]
    z_masks = [0b0011, 0b0101, 0b1100, 0b1001, 0b0110]
    y_mod4 = [0, 2, 1, 3, 1]

    for dtype in (torch.complex64, torch.complex128):
        state = torch.randn(2, 3, 16, dtype=dtype)
        state = state / state.norm(dim=-1, keepdim=True)

        calls.clear()
        out_triton = tk.launch_fused_batched_pauli_expectations(state, x_masks, z_masks, y_mod4)
        assert len(calls) == 1, "Triton Pauli expectation kernel was not dispatched"

        tk.triton.knobs.runtime.interpret = False
        try:
            out_ref = tk.launch_fused_batched_pauli_expectations(state, x_masks, z_masks, y_mod4)
        finally:
            tk.triton.knobs.runtime.interpret = True

        atol = 1e-5 if dtype == torch.complex64 else 1e-12
        assert out_triton.shape == (2, 3, len(x_masks))
        assert torch.allclose(out_triton, out_ref, atol=atol), (
            f"Pauli expectation parity mismatch for dtype={dtype}"
        )
finally:
    tk._fused_batched_pauli_exp_kernel = orig_kernel
"""
    if _triton_interpret_enabled():
        exec(compile(code, "<fused_batched_pauli_exp>", "exec"), {})
    else:
        _run_in_triton_interpreter(code)


# ---------------------------------------------------------------------------
# Fix 3: _centered_cka scale invariance on small-norm NTK matrices
# ---------------------------------------------------------------------------


def test_centered_cka_scale_invariance_across_orders_of_magnitude():
    """_centered_cka(s * A, t * B) must be invariant to positive scaling s, t."""
    A = np.array(
        [
            [1.0, 0.2, -0.3],
            [0.2, 0.8, 0.1],
            [-0.3, 0.1, 0.5],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            [0.9, -0.1, 0.4],
            [-0.1, 0.6, 0.2],
            [0.4, 0.2, 1.1],
        ],
        dtype=np.float64,
    )

    ref_ab = _centered_cka(A, B)
    for scale in (1e-12, 1e-8, 1e-7, 1e-6, 1e-4, 1.0, 1e6, 1e12):
        assert _centered_cka(scale * A, scale * A) == pytest.approx(1.0, abs=1e-12)
        assert _centered_cka(scale * A, -scale * A) == pytest.approx(-1.0, abs=1e-12)
        assert _centered_cka(scale * A, (scale * 3.7) * B) == pytest.approx(ref_ab, abs=1e-12)


def test_centered_cka_degenerate_and_lazy_rich_tracker_small_norm():
    """
    Constant/zero/empty matrices return 0.0; LazyRichTracker stays lazy on identical small-norm NTK.
    """
    zeros = np.zeros((3, 3), dtype=np.float64)
    const = np.full((3, 3), 5.0, dtype=np.float64)
    empty = np.empty((0, 0), dtype=np.float64)
    A = np.array(
        [
            [1.0, 0.2, -0.3],
            [0.2, 0.8, 0.1],
            [-0.3, 0.1, 0.5],
        ],
        dtype=np.float64,
    )

    assert _centered_cka(zeros, A) == 0.0
    assert _centered_cka(A, zeros) == 0.0
    assert _centered_cka(const, A) == 0.0
    assert _centered_cka(empty, empty) == 0.0

    tracker = LazyRichTracker()
    K0 = 1e-7 * A
    snap0 = tracker.record(0, K0)
    snap1 = tracker.record(1, K0.copy())
    assert snap0.cka_to_init == pytest.approx(1.0, abs=1e-12)
    assert snap1.cka_to_init == pytest.approx(1.0, abs=1e-12)
    assert snap1.regime == "lazy"
