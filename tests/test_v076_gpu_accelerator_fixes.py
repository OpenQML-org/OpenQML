"""Regression tests for OpenQML v0.76.2 GPU, Triton, CUDA, Torch & JAX backend fixes."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import openqml as oq
from openqml.compute import _torch as compute_torch
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import PauliString
from openqml.runtime import backends as runtime_backends
from openqml.runtime.scheduler import CostAwareBackend


def _repo_src_root() -> Path:
    return Path(inspect.getfile(oq)).resolve().parent


def _triton_in_process_ready() -> bool:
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
# Fix 1: openqml::_graph_indices CUDA/MPS dispatch registration & stream guard
# ---------------------------------------------------------------------------


def test_graph_indices_dispatch_keys_registered():
    for key in ("CPU", "CUDA", "MPS", "Meta"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key("openqml::_graph_indices", key), (
            f"openqml::_graph_indices missing dispatch registration for {key}"
        )


def test_graph_indices_cpu_meta_and_stream_capture_guard(monkeypatch):
    edge = torch.tensor([[0, 1], [1, 2], [99, 99]], dtype=torch.int64)
    enabled = torch.tensor([True, True, False], dtype=torch.bool)
    out = torch.ops.openqml._graph_indices(edge, enabled, 3)
    assert torch.equal(out, torch.tensor([[0, 1], [1, 2], [0, 0]], dtype=torch.int64))

    bad_edge = torch.tensor([[0, 5]], dtype=torch.int64)
    bad_enabled = torch.tensor([True], dtype=torch.bool)
    with pytest.raises(RuntimeError, match="out-of-range node index"):
        torch.ops.openqml._graph_indices(bad_edge, bad_enabled, 3)

    # Meta tensor dispatch works cleanly.
    meta_out = torch.ops.openqml._graph_indices(
        torch.empty((2, 2), dtype=torch.int64, device="meta"),
        torch.empty((2,), dtype=torch.bool, device="meta"),
        4,
    )
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (2, 2)
    assert meta_out.dtype == torch.int64

    # During CUDA stream capture, the host-syncing validation check must be skipped.
    monkeypatch.setattr(compute_torch, "_torch_stream_capturing", lambda mod, dev: True)
    captured_out = torch.ops.openqml._graph_indices(bad_edge, bad_enabled, 3)
    assert torch.equal(captured_out, bad_edge)


# ---------------------------------------------------------------------------
# Fix 2: auto_select_backend(prefer_gpu=True) checks gpu.is_available()
# ---------------------------------------------------------------------------


def test_auto_select_backend_falls_back_when_gpu_unavailable(monkeypatch):
    class _UnavailableGPU:
        name = "gpu"

        def is_available(self):
            return False

    class _AvailableGPU:
        name = "gpu"

        def is_available(self):
            return True

    orig_get_backend = runtime_backends.get_backend

    def _fake_get_backend_unavailable(name):
        if name == "gpu":
            return _UnavailableGPU()
        return orig_get_backend(name)

    def _fake_get_backend_available(name):
        if name == "gpu":
            return _AvailableGPU()
        return orig_get_backend(name)

    monkeypatch.setattr(
        "openqml.runtime.environment.hardware_summary",
        lambda: {"gpu_detected": True},
    )

    monkeypatch.setattr(runtime_backends, "get_backend", _fake_get_backend_unavailable)
    selected = runtime_backends.auto_select_backend(prefer_gpu=True, fallback="numpy")
    assert selected.name == "numpy"

    # The runtime may work in containers without nvidia-smi.
    monkeypatch.setattr(
        "openqml.runtime.environment.hardware_summary",
        lambda: {"gpu_detected": False},
    )
    monkeypatch.setattr(runtime_backends, "get_backend", _fake_get_backend_available)
    selected_gpu = runtime_backends.auto_select_backend(prefer_gpu=True, fallback="numpy")
    assert selected_gpu.name == "gpu"


# ---------------------------------------------------------------------------
# Fix 3: JAXNativeBackend passes _validate_backend / get_backend / register_backend
# ---------------------------------------------------------------------------


def test_jax_native_backend_validates_and_plans():
    pytest.importorskip("jax")
    from openqml.qml.interfaces._jax_backend import JAXNativeBackend

    backend = JAXNativeBackend()
    assert backend.capabilities.density_matrix is False
    assert runtime_backends._validate_backend(backend) is backend
    assert runtime_backends.get_backend(backend) is backend

    runtime_backends.register_backend(backend, replace=True)
    try:
        assert runtime_backends.get_backend("jax-gpu") is backend
    finally:
        runtime_backends.unregister_backend("jax-gpu")

    c = Circuit(2, operations=(Operation("h", (0,)), Operation("cx", (0, 1))))
    with patch("jax.default_backend", return_value="gpu"):
        plan = CostAwareBackend().plan(
            c,
            observables=[PauliString("ZZ")],
            allowed_devices=("GPU",),
            native_candidates=(backend,),
        )
    assert plan.backend == "jax-gpu"


# ---------------------------------------------------------------------------
# Fix 4: Zero Triton kernel launches missing torch.cuda.device() context guard
# ---------------------------------------------------------------------------


def test_all_triton_kernel_launches_have_cuda_device_guard():
    src_root = _repo_src_root()
    for rel in ("sim/_triton_kernels.py", "sim/_triton_phase.py"):
        path = src_root / rel
        tree = ast.parse(path.read_text(encoding="utf-8"))
        jit_names = {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and any("triton.jit" in ast.unparse(dec) for dec in node.decorator_list)
        }
        unguarded = []

        def _walk(node, in_guard=False, fn_name=None, *, jit_names=jit_names, unguarded=unguarded):
            if isinstance(node, ast.FunctionDef):
                fn_name = node.name
            if isinstance(node, ast.With):
                guard_here = any(
                    "torch.cuda.device" in ast.unparse(item.context_expr) for item in node.items
                )
                for stmt in node.body:
                    _walk(stmt, in_guard or guard_here, fn_name)
                return
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                if isinstance(node.func.value, ast.Name) and node.func.value.id in jit_names:
                    if not in_guard:
                        unguarded.append((fn_name, node.lineno, node.func.value.id))
            for child in ast.iter_child_nodes(node):
                _walk(child, in_guard, fn_name)

        _walk(tree)
        assert not unguarded, f"Unguarded Triton kernel launches in {rel}: {unguarded}"


# ---------------------------------------------------------------------------
# Fix 5: _triton_phase.launch_diagonal broadcasts angles safely (no OOB)
# ---------------------------------------------------------------------------


def _verify_launch_diagonal(cdtype: torch.dtype, rdtype: torch.dtype, atol: float) -> None:
    from openqml.sim._triton_phase import launch_diagonal

    torch.manual_seed(42)
    batch, dim = 4, 16
    psi = torch.randn(batch, dim, dtype=cdtype)
    angles_1d = torch.randn(2, dtype=rdtype, requires_grad=True)
    terms = [
        (0, 1 << 3, 0, 0, 0.0, 0.0),
        (0, 1 << 2, 1 << 1, 1, 0.0, 0.0),
    ]

    out, _ = launch_diagonal(psi, angles_1d.detach(), terms)
    assert out.shape == psi.shape
    assert out.dtype == cdtype

    grad_out = torch.randn_like(out)
    dx, dang = launch_diagonal(
        grad_out,
        angles_1d.detach(),
        terms,
        result=out,
        state_grad=True,
        angle_grad=True,
        inverse=True,
    )
    assert dx.shape == psi.shape
    assert dang.shape == angles_1d.shape

    idx = torch.arange(dim)
    p0 = torch.exp(1j * angles_1d[0] * torch.where((idx & 8) == 0, -1.0, 1.0))
    neg1 = ((idx & 4) == 0) == ((idx & 2) == 0)
    p1 = torch.exp(1j * angles_1d[1] * torch.where(neg1, -1.0, 1.0))
    ref_out = (psi * (p0 * p1)[None, :]).to(cdtype)
    loss = torch.real(torch.sum(grad_out.conj() * ref_out))
    ref_dang = torch.autograd.grad(loss, angles_1d)[0]

    assert torch.allclose(out, ref_out, atol=atol)
    assert torch.allclose(dang, ref_dang, atol=atol)

    # Leading singleton dim (1, 2) also broadcasts cleanly and reduces back to (1, 2).
    angles_singleton = angles_1d.detach().unsqueeze(0)
    out_s, _ = launch_diagonal(psi, angles_singleton, terms)
    _, dang_s = launch_diagonal(
        grad_out,
        angles_singleton,
        terms,
        result=out_s,
        state_grad=True,
        angle_grad=True,
        inverse=True,
    )
    assert torch.allclose(out_s, ref_out, atol=atol)
    assert dang_s.shape == (1, 2)
    assert torch.allclose(dang_s.squeeze(0), ref_dang, atol=atol)


@pytest.mark.parametrize(
    ("cdtype_name", "rdtype_name", "atol"),
    [
        ("complex64", "float32", 1e-5),
        ("complex128", "float64", 1e-12),
    ],
)
def test_launch_diagonal_broadcasts_1d_angles_for_batched_data(cdtype_name, rdtype_name, atol):
    pytest.importorskip("triton")
    if _triton_in_process_ready():
        _verify_launch_diagonal(getattr(torch, cdtype_name), getattr(torch, rdtype_name), atol)
    else:
        _run_in_triton_interpreter(
            "import sys, torch; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
            "from test_v076_gpu_accelerator_fixes import _verify_launch_diagonal; "
            f"_verify_launch_diagonal(torch.{cdtype_name}, torch.{rdtype_name}, {atol!r})"
        )


def test_launch_diagonal_rejects_incompatible_angles_shape():
    pytest.importorskip("triton")
    from openqml.sim._triton_phase import launch_diagonal

    psi = torch.randn(3, 8, dtype=torch.complex128)
    bad_angles = torch.randn(2, 2, dtype=torch.float64)
    terms = [(0, 1 << 2, 0, 0, 0.0, 0.0)]
    with pytest.raises(ValueError, match="cannot broadcast"):
        launch_diagonal(psi, bad_angles, terms)


# ---------------------------------------------------------------------------
# Fix 6: launch_adjoint_vjp_tape avoids GPU->CPU sync and matches autograd
# ---------------------------------------------------------------------------


def test_launch_adjoint_vjp_tape_has_no_cpu_sync():
    src_root = _repo_src_root()
    tree = ast.parse((src_root / "sim/_triton_kernels.py").read_text(encoding="utf-8"))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "launch_adjoint_vjp_tape"
    )
    calls = [
        node.func.attr
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    assert "cpu" not in calls, "launch_adjoint_vjp_tape must not perform .cpu() host sync"


def _verify_adjoint_vjp_tape(rows: int, cdtype: torch.dtype, atol: float) -> None:
    from openqml.sim._triton_kernels import launch_adjoint_vjp_tape

    n = 3
    dim = 1 << n
    torch.manual_seed(7 + rows)
    psi0 = torch.randn(rows, dim, dtype=torch.complex128)
    costate_init = torch.randn(rows, dim, dtype=torch.complex128)
    angles = torch.tensor([0.3, -0.7, 0.5, 1.1], dtype=torch.float64, requires_grad=True)

    def rz(t):
        z = torch.zeros_like(t, dtype=torch.complex128)
        return torch.stack(
            [torch.stack([torch.exp(-0.5j * t), z]), torch.stack([z, torch.exp(0.5j * t)])]
        )

    def rx(t):
        c_ = torch.cos(0.5 * t).to(torch.complex128)
        s_ = -1j * torch.sin(0.5 * t)
        return torch.stack([torch.stack([c_, s_]), torch.stack([s_, c_])])

    def ry(t):
        c_ = torch.cos(0.5 * t).to(torch.complex128)
        s_ = torch.sin(0.5 * t).to(torch.complex128)
        return torch.stack([torch.stack([c_, -s_]), torch.stack([s_, c_])])

    def phase(t):
        z = torch.zeros_like(t, dtype=torch.complex128)
        o = torch.ones_like(t, dtype=torch.complex128)
        return torch.stack([torch.stack([o, z]), torch.stack([z, torch.exp(1j * t)])])

    cx = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.complex128
    )

    def apply_ref(s, u, qs):
        p = s.reshape((rows,) + (2,) * n)
        other = [q for q in range(n) if q not in qs]
        perm = [0] + [1 + q for q in qs] + [1 + q for q in other]
        inv = [0] * len(perm)
        for i, x in enumerate(perm):
            inv[x] = i
        pp = p.permute(perm).reshape(rows, 1 << len(qs), -1)
        oo = torch.matmul(u, pp).reshape((rows,) + (2,) * len(qs) + (2,) * len(other)).permute(inv)
        return oo.reshape(rows, dim)

    s = apply_ref(psi0, rz(angles[0]), (0,))
    s = apply_ref(s, rx(angles[1]), (1,))
    s = apply_ref(s, cx, (0, 2))
    s = apply_ref(s, ry(angles[2]), (2,))
    s = apply_ref(s, phase(angles[3]), (1,))

    ref_grads = torch.zeros(rows, 5, dtype=torch.float64)
    for r in range(rows):
        loss_r = 2.0 * torch.real(torch.sum(costate_init[r].conj() * s[r]))
        g_r = torch.autograd.grad(loss_r, angles, retain_graph=True)[0]
        ref_grads[r, 0] = g_r[0]
        ref_grads[r, 1] = g_r[1]
        ref_grads[r, 3] = g_r[2]
        ref_grads[r, 4] = g_r[3]

    op_types = [1, 2, 5, 3, 4]
    arities = [1, 1, 2, 1, 1]
    qubits = [(0,), (1,), (0, 2), (2,), (1,)]
    inv_mats = [
        rz(angles[0].detach()).conj().T,
        rx(angles[1].detach()).conj().T,
        cx.conj().T,
        ry(angles[2].detach()).conj().T,
        phase(angles[3].detach()).conj().T,
    ]

    s_out, c_out, grads = launch_adjoint_vjp_tape(
        s.detach().to(cdtype),
        costate_init.to(cdtype),
        op_types,
        arities,
        qubits,
        inv_mats,
    )
    assert s_out.dtype == cdtype
    assert c_out.dtype == cdtype
    assert grads.shape == (rows, 5)
    assert torch.allclose(grads, ref_grads, atol=atol)


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize(
    ("cdtype_name", "atol"),
    [
        ("complex64", 1e-5),
        ("complex128", 1e-10),
    ],
)
def test_launch_adjoint_vjp_tape_numerical_exactness(rows, cdtype_name, atol):
    pytest.importorskip("triton")
    if _triton_in_process_ready():
        _verify_adjoint_vjp_tape(rows, getattr(torch, cdtype_name), atol)
    else:
        _run_in_triton_interpreter(
            "import sys, torch; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
            "from test_v076_gpu_accelerator_fixes import _verify_adjoint_vjp_tape; "
            f"_verify_adjoint_vjp_tape({rows!r}, torch.{cdtype_name}, {atol!r})"
        )


# ---------------------------------------------------------------------------
# Fix 7: launch_mps_overlap preserves input dtype (complex64 & complex128)
# ---------------------------------------------------------------------------


def _verify_mps_overlap(cdtype: torch.dtype, atol: float) -> None:
    from openqml.sim._triton_kernels import launch_mps_overlap

    torch.manual_seed(11)
    sites_a = [
        torch.randn(1, 2, 3, dtype=cdtype),
        torch.randn(3, 2, 4, dtype=cdtype),
        torch.randn(4, 2, 1, dtype=cdtype),
    ]
    sites_b = [
        torch.randn(1, 2, 2, dtype=cdtype),
        torch.randn(2, 2, 3, dtype=cdtype),
        torch.randn(3, 2, 1, dtype=cdtype),
    ]

    overlap = launch_mps_overlap(sites_a, sites_b)
    assert overlap.dtype == cdtype

    dense_a = torch.einsum("asb,btc,cud->stu", *[s.to(torch.complex128) for s in sites_a]).reshape(
        -1
    )
    dense_b = torch.einsum("asb,btc,cud->stu", *[s.to(torch.complex128) for s in sites_b]).reshape(
        -1
    )
    ref = torch.sum(dense_a.conj() * dense_b).to(cdtype)
    assert torch.allclose(overlap, ref, atol=atol)


@pytest.mark.parametrize(
    ("cdtype_name", "atol"),
    [
        ("complex64", 1e-5),
        ("complex128", 1e-12),
    ],
)
def test_launch_mps_overlap_preserves_dtype(cdtype_name, atol):
    pytest.importorskip("triton")
    if _triton_in_process_ready():
        _verify_mps_overlap(getattr(torch, cdtype_name), atol)
    else:
        _run_in_triton_interpreter(
            "import sys, torch; "
            f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
            "from test_v076_gpu_accelerator_fixes import _verify_mps_overlap; "
            f"_verify_mps_overlap(torch.{cdtype_name}, {atol!r})"
        )


def test_lazy_hardware_report_distinguishes_hints_from_runtime(monkeypatch):
    import sys
    from types import SimpleNamespace

    from openqml.cli import _gpu_detection_label
    from openqml.runtime import environment

    monkeypatch.setattr(environment, "_c_simd_available", lambda: True)
    monkeypatch.setattr(environment, "_package_installed", lambda name: name == "torch")
    monkeypatch.setattr(environment, "_detect_gpu_hint", lambda: (True, "hint", "cuda"))
    report = environment.hardware_summary()
    assert report["resolved_default_engine"] == "gpu candidate (unverified)"
    assert _gpu_detection_label(report) == "unverified candidate"

    monkeypatch.setattr(environment, "_detect_gpu_hint", lambda: (True, "verified", "cuda"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(version=SimpleNamespace(hip="6.0")))
    report = environment.hardware_summary()
    assert report["resolved_default_engine"] == "gpu (PyTorch ROCm)"
    assert _gpu_detection_label(report) == "yes"
