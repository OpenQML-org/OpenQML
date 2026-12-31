"""Numerical and code-generation checks for the actual OpenQML kernel sources."""

import os

import pytest

from tests._closedloop_inputs import closedloop_studies
from tests._comparison import tensors_close
from tests._study_inputs import closedloop, closedloop_readout


def _runtime():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.4")
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch, "cpu"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Device execution requires SM80 or a configured interpreter.")
    return torch, "cuda"


def test_qaoa_device_adjoint_matches_cpu_energy_and_gradients():
    torch, device = _runtime()
    import numpy as np

    from openqml.finance.quantum_portfolio import fast_qaoa_ising_value_and_grad
    from openqml.sim._triton_kernels import launch_qaoa_ising_adjoint_grad

    rng = np.random.default_rng(2026)
    cost = rng.standard_normal(64)
    gammas = [0.37, 0.0, -0.52, 0.44]
    betas = [0.29, 0.48, 0.0, -0.21]
    state = np.full(64, 0.125, dtype=np.complex128)
    expected = fast_qaoa_ising_value_and_grad(cost, gammas, betas, init_state=state)
    actual = launch_qaoa_ising_adjoint_grad(
        torch.as_tensor(state, device=device), cost, gammas, betas
    )
    for value, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(value.cpu().numpy(), reference, rtol=0.0, atol=1e-12)


def test_device_mps_effective_hamiltonian_matches_cpu():
    torch, device = _runtime()
    import numpy as np

    from openqml.sim._triton_kernels import launch_mps_mpo_heff_matvec
    from openqml.sim.tensor_train import _apply_two_site_heff

    rng = np.random.default_rng(2026)

    def complex_random(shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    left = complex_random((6, 3, 6))
    first = complex_random((3, 2, 2, 4))
    second = complex_random((4, 2, 2, 3))
    right = complex_random((6, 3, 6))
    theta = complex_random((6, 2, 2, 6))
    expected = _apply_two_site_heff(left, first, second, right, theta)
    actual = launch_mps_mpo_heff_matvec(
        left, first, second, right, torch.as_tensor(theta, device=device)
    )
    np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=0.0, atol=1e-11)


def test_device_clifford_rowsum_updates_only_selected_rows():
    torch, device = _runtime()
    from openqml.sim._triton_kernels import launch_clifford_rowsum_xor

    xt = torch.arange(24, dtype=torch.int64, device=device).reshape(8, 3) << 35
    zt = xt.flip(0)
    selected = torch.tensor([1, 0, 1, 0, 0, 1, 0, 1], dtype=torch.bool, device=device)
    got_x, got_z = launch_clifford_rowsum_xor(xt, zt, selected, pivot_row=2)
    assert torch.equal(got_x, torch.where(selected[:, None], xt ^ xt[2], xt))
    assert torch.equal(got_z, torch.where(selected[:, None], zt ^ zt[2], zt))


def test_device_symplectic_step_respects_inelastic_walls():
    torch, device = _runtime()
    from openqml.sim._triton_kernels import launch_sb_symplectic_step

    x = torch.tensor([[0.9, -0.8, 0.1]], dtype=torch.float64, device=device)
    y = torch.tensor([[1.6, -1.6, 0.2]], dtype=x.dtype, device=device)
    coupling = torch.zeros((3, 3), dtype=x.dtype, device=device)
    field = torch.tensor([0.2, -0.3, 0.4], dtype=x.dtype, device=device)
    unconstrained_y = y + 0.5 * (-0.75 * x + 0.2 * field)
    unconstrained_x = x + 0.5 * unconstrained_y
    got_x, got_y = launch_sb_symplectic_step(coupling, field, x, y, 0.5, 1.0, 0.25, 0.2)
    torch.testing.assert_close(got_x, unconstrained_x.clamp(-1.0, 1.0))
    torch.testing.assert_close(
        got_y, torch.where(unconstrained_x.abs() > 1.0, 0.0, unconstrained_y)
    )


def test_device_csr_multiply_includes_empty_rows():
    torch, device = _runtime()
    from openqml.sim._triton_kernels import launch_csr_complex_spmv

    columns = torch.arange(39, device=device)
    values = columns.to(torch.float64) / 8
    vector = (columns + 1j * columns.flip(0)).to(torch.complex128)
    actual = launch_csr_complex_spmv(
        [0, 39, 39, 40],
        torch.cat((columns, columns[2:3])),
        torch.cat((values, values.new_tensor([-1.5]))),
        vector,
    )
    expected = torch.stack(((values * vector).sum(), vector.new_zeros(()), -1.5 * vector[2]))
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-13)


def test_device_ising_diagonal_matches_cpu():
    torch, device = _runtime()
    import numpy as np

    from openqml.finance.quantum_portfolio import fast_ising_cost_diagonal
    from openqml.sim._triton_kernels import launch_ising_cost_diag

    rng = np.random.default_rng(2026)
    pair = rng.standard_normal((8, 8))
    pair = 0.5 * (pair + pair.T)
    np.fill_diagonal(pair, 0.0)
    field = rng.standard_normal(8)
    expected = fast_ising_cost_diagonal(pair, field, offset=0.75)
    got = launch_ising_cost_diag(torch.as_tensor(pair, device=device), field, 0.75)
    np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=0.0, atol=1e-12)


def test_device_nqs_log_cosh_ratio_preserves_double_precision():
    torch, device = _runtime()
    import numpy as np

    from openqml.sim._triton_kernels import _nqs_rbm_log_ratio_kernel

    rng = np.random.default_rng(4)
    batch, width = 3, 139
    theta = 0.15 * (rng.normal(size=(batch, width)) + 1j * rng.normal(size=(batch, width)))
    delta = 0.03 * (rng.normal(size=theta.shape) + 1j * rng.normal(size=theta.shape))
    old = np.log(2.0 * np.cosh(theta))
    arrays = (theta.real, theta.imag, old.real, old.imag, delta.real, delta.imag)
    tensors = [torch.as_tensor(np.ascontiguousarray(a), device=device) for a in arrays]
    real = torch.empty(batch, device=device, dtype=torch.float64)
    imag = torch.empty_like(real)
    _nqs_rbm_log_ratio_kernel[(batch,)](*tensors, real, imag, width, BLOCK_H=128, num_warps=4)
    actual = torch.complex(real, imag).cpu().numpy()
    expected = (np.log(2.0 * np.cosh(theta + delta)) - old).sum(axis=1)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
@pytest.mark.parametrize("wires", [(2,), (4, 0), (2, 0, 3)])
def test_gate_kernel_matches_portable_complex_vjp(wires, precision):
    torch, device = _runtime()
    from openqml.sim._device_ops import _differentiable_gate
    from openqml.sim.dense import _apply_matrix_portable, _TensorOps

    dtype = getattr(torch, precision)
    dimension = 1 << len(wires)
    state = torch.randn(2, 3, 256, dtype=dtype, device=device)[..., ::2].requires_grad_()
    ops = _TensorOps("torch", state.real)
    for shape in ((), (2, 1), (1, 3), (2, 3)):
        gate = torch.randn(
            *shape, dimension, dimension, dtype=dtype, device=device
        ).mH.requires_grad_()
        expected = _apply_matrix_portable(state, gate, wires, 7, ops)
        actual = _differentiable_gate().apply(state, gate, wires, 7)
        cotangent = torch.randn_like(actual)
        if not tensors_close(actual, expected):
            pytest.fail("Numerical results differ.")
        for a, b in zip(
            torch.autograd.grad(actual, (state, gate), cotangent),
            torch.autograd.grad(expected, (state, gate), cotangent),
            strict=True,
        ):
            if not tensors_close(
                a,
                b,
                atol=2e-5 if dtype == torch.complex64 else 1e-12,
                rtol=2e-5 if dtype == torch.complex64 else 1e-12,
            ):
                pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("shared", ["", "j", "jk", "jkl"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_strided_contraction_kernel_and_gradient(shared, precision):
    torch, device = _runtime()
    from openqml.compute._contraction_program import ContractionKernel
    from openqml.sim._device_ops import _differentiable_contraction
    from openqml.sim.dense import _TensorOps

    dtype = getattr(torch, precision)
    left_axes, right_axes = "ac" + shared[::-1] + "bf", "d" + shared + "ze"
    plan = ContractionKernel.compile(left_axes, right_axes, shared)
    left = (
        torch.randn(2, 1, *(2,) * len(left_axes), dtype=dtype, device=device)
        .transpose(-1, -2)
        .conj()
    )
    right = torch.randn(1, 3, *(2,) * len(right_axes), dtype=dtype, device=device).transpose(-1, -3)
    left.requires_grad_()
    right.requires_grad_()
    ops = _TensorOps("torch", left.real)
    actual = _differentiable_contraction().apply(left, right, plan, ops)
    expected = torch.einsum(f"...{left_axes},...{right_axes}->...acbfdze", left, right)
    if not tensors_close(actual, expected):
        pytest.fail("Numerical results differ.")
    gradient = torch.randn_like(actual)
    for a, b in zip(
        torch.autograd.grad(actual, (left, right), gradient),
        torch.autograd.grad(expected, (left, right), gradient),
        strict=True,
    ):
        tol = 5e-5 if dtype == torch.complex64 else 1e-12
        if not tensors_close(a, b, atol=tol, rtol=tol):
            pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
@pytest.mark.parametrize("matrix_batch", [(), (1, 3), (2, 1), (2, 3)])
def test_gate_cotangent_reduces_strided_amplitudes_and_shared_batches(precision, matrix_batch):
    torch, device = _runtime()
    from openqml.sim._triton_kernels import launch_gate_cotangent
    from openqml.sim.dense import _apply_matrix_portable, _TensorOps

    dtype = getattr(torch, precision)
    wires = (7, 1)
    state = torch.randn(3, 2, 1024, dtype=dtype, device=device).transpose(0, 1)[..., ::2].conj()
    grad = torch.randn(2, 3, 1024, dtype=dtype, device=device)[..., 1::2].conj()
    gate = torch.randn(*matrix_batch, 4, 4, dtype=dtype, device=device, requires_grad=True)
    result = _apply_matrix_portable(state, gate, wires, 9, _TensorOps("torch", state.real))
    (expected,) = torch.autograd.grad(result, gate, grad)
    got = launch_gate_cotangent(state, grad, wires, 9, gate.shape)
    if not tensors_close(
        got, expected, atol=5e-5 if precision == "complex64" else 1e-11, rtol=1e-5
    ):
        pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_paired_pauli_readout_and_pullback_match_independent_local_matrices(precision):
    torch, device = _runtime()
    from openqml.sim._device_ops import _differentiable_pauli
    from openqml.sim.dense import _FIXED, _apply_matrix_portable, _pauli_expectation, _TensorOps

    dtype = getattr(torch, precision)
    width = 13
    raw = torch.randn(3, 2, 2 << width, dtype=dtype, device=device) / (1 << width) ** 0.5
    state = raw.transpose(0, 1)[..., 1::2].conj().requires_grad_()
    weight = state.real.new_tensor([0.5, -0.75, 0.0]).expand(2, 3)
    ops = _TensorOps("torch", state.real)
    words = (
        "IX" + "I" * 10 + "Z",
        "Z" + "I" * 11 + "Y",
        "I" * 5 + "Y" + "I" * 6 + "Y",
        "X" + "I" * 9 + "YYY",
        "X" + "I" * 8 + "YYYY",
    )
    for word in words:
        transformed = state
        for wire, pauli in enumerate(word):
            if pauli != "I":
                matrix = torch.as_tensor(_FIXED[pauli.lower()], device=device, dtype=dtype)
                transformed = _apply_matrix_portable(transformed, matrix, (wire,), width, ops)
        expected = (state.conj() * transformed).sum(-1).real
        actual = (
            _pauli_expectation(state, word, width, ops)
            if device == "cuda"
            else _differentiable_pauli().apply(state, word)
        )
        if type(actual.grad_fn).__name__ != "PauliExpectationBackward":
            pytest.fail("Unexpected result.")
        if not tensors_close(actual, expected):
            pytest.fail("Numerical results differ.")
        (grad,) = torch.autograd.grad(actual, state, weight, retain_graph=True)
        (reference,) = torch.autograd.grad(expected, state, weight)
        if not tensors_close(grad, reference):
            pytest.fail("Numerical results differ.")
        if word == words[1]:
            (first,) = torch.autograd.grad(actual, state, weight, create_graph=True)
            if not tensors_close(first, reference):
                pytest.fail("Numerical results differ.")
            (second,) = torch.autograd.grad(first, state, state.detach())
            if not tensors_close(second, reference):
                pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_grouped_pauli_readouts_reuse_pairs_and_preserve_gradients(precision):
    torch, device = _runtime()
    import openqml as oq
    from openqml.sim._readouts import _grouped_pauli_readouts, _pauli_flip_groups
    from openqml.sim.dense import _expectations_from_state, _native_pauli_plan, _TensorOps

    width = 13 if device == "cuda" else 9
    words = tuple(
        p + "I" * (width - len(p)) for p in ("XXX", "XYX", "XYY", "YYY", "IIIZ", "ZIZ", "I")
    )
    groups = _pauli_flip_groups(words)
    if groups != (words[:4], words[4:]):
        pytest.fail("Unexpected result.")
    state = (
        torch.randn(3, 2, 2 << width, device=device, dtype=getattr(torch, precision))
        .div(2 ** (width / 2))
        .transpose(0, 1)[..., 1::2]
        .conj()
        .requires_grad_()
    )
    ops = _TensorOps("torch", state.real)
    expected = []
    for word in words:
        index, phase = _native_pauli_plan(word, torch, state.dtype, state.device)
        expected.append((state.conj() * state.index_select(-1, index) * phase).sum(-1).real)
    expected = torch.stack(expected, dim=-1)
    if device == "cuda":
        actual = _expectations_from_state(
            state, tuple(oq.PauliString(word) for word in words), width, ops
        )
    else:
        values = _grouped_pauli_readouts(state, words)
        actual = torch.stack([values[word] for word in words], dim=-1)
    if not tensors_close(actual, expected):
        pytest.fail("Numerical results differ.")
    weight = torch.randn(3, 2, 2 * len(words), device=device, dtype=state.real.dtype)
    weight = weight.transpose(0, 1)[..., ::2].requires_grad_()
    grad = torch.autograd.grad(actual, state, weight, retain_graph=True)[0]
    wanted = torch.autograd.grad(expected, state, weight, create_graph=True)[0]
    if not tensors_close(grad, wanted):
        pytest.fail("Numerical results differ.")
    first = torch.autograd.grad(actual, state, weight, create_graph=True)[0]
    probe = torch.randn_like(state)
    for left, right in zip(
        torch.autograd.grad(first, (state, weight), probe),
        torch.autograd.grad(wanted, (state, weight), probe),
        strict=True,
    ):
        if not tensors_close(left, right):
            pytest.fail("Numerical results differ.")


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_wide_diagonal_run_preserves_native_gradients(precision):
    torch, device = _runtime()
    import openqml as oq
    from openqml.sim._device_ops import apply_device_diagonal
    from openqml.sim._fusion import fusion_program
    from openqml.sim.dense import _apply_matrix_portable, _gate_matrix, _TensorOps

    dtype = getattr(torch, precision)
    width = 14 if device == "cuda" else 10
    a, b = oq.Parameter("a"), oq.Parameter("b")
    circuit = (
        oq.Circuit(width).rzz(a, 9, 1).t(3).cp(b, 0, 5).crz(a * 2, 6, 4).rz(b / 3, 2).s(7).cz(8, 3)
    )
    (group,) = fusion_program(circuit.operations, width, device_blocks=True).groups
    if len(group.qubits) != 10:
        pytest.fail("Unexpected result.")
    state = (
        torch.randn(3, 2, 1 << (width + 1), device=device, dtype=dtype)
        .transpose(0, 1)[..., 1::2]
        .conj()
        .requires_grad_()
    )
    ops = _TensorOps("torch", state.real)
    x = torch.randn((2, 1), device=device, dtype=state.real.dtype, requires_grad=True)
    y = torch.randn((1, 3), device=device, dtype=state.real.dtype, requires_grad=True)
    bindings = {"a": x, "b": y}
    expected = state
    for op in group.operations:
        matrix = _gate_matrix(op.name, [p.evaluate(bindings) for p in op.params], ops)
        expected = _apply_matrix_portable(expected, matrix, op.qubits, width, ops)
    actual = apply_device_diagonal(state, group, bindings, ops)
    if not tensors_close(actual, expected):
        pytest.fail("Numerical results differ.")
    probe = torch.randn_like(actual) / actual.shape[-1] ** 0.5
    for create_graph in (False, True):
        got = torch.autograd.grad(
            actual, (state, x, y), probe, create_graph=create_graph, retain_graph=True
        )
        ref = torch.autograd.grad(
            expected, (state, x, y), probe, create_graph=create_graph, retain_graph=True
        )
        for left, right in zip(got, ref, strict=True):
            if not tensors_close(
                left, right, atol=3e-5 if dtype == torch.complex64 else 1e-11, rtol=2e-5
            ):
                pytest.fail("Numerical results differ.")
        if create_graph:
            if not tensors_close(
                torch.autograd.grad(got[1].sum(), y)[0],
                torch.autograd.grad(ref[1].sum(), y)[0],
                atol=3e-5 if dtype == torch.complex64 else 1e-11,
                rtol=2e-5,
            ):
                pytest.fail("Numerical results differ.")


def test_quantumai_small_complex_matmul_handles_strided_rectangular_batches():
    torch, device = _runtime()
    from openqml.sim._triton_kernels import launch_small_complex_matmul

    left = torch.randn(4, 11, 12, device=device, dtype=torch.complex128).mH
    right = torch.randn(1, 11, 8, device=device, dtype=torch.complex128).conj()
    torch.testing.assert_close(
        launch_small_complex_matmul(left, right), left @ right, atol=1e-12, rtol=0
    )


def test_quantumai_closed_loop_on_physical_cuda():
    torch, device = _runtime()
    if device != "cuda":
        pytest.skip("The full HQ-QID study requires a physical CUDA device.")
    from dataclasses import astuple

    import numpy as np

    from openqml.quantumai import QuantumOmegaClosedLoop

    engine = QuantumOmegaClosedLoop(backend="cuda")
    assert engine.backend == "cuda"
    assert engine.petz_kl._kernels.eye(2).device.index == torch.cuda.current_device()
    expected = QuantumOmegaClosedLoop(backend="numpy").run_full_closedloop_benchmark(
        closedloop(), seed=21, readout=closedloop_readout(), **closedloop_studies()
    )
    actual = engine.run_full_closedloop_benchmark(
        closedloop(), seed=21, readout=closedloop_readout(), **closedloop_studies()
    )
    np.testing.assert_allclose(astuple(actual), astuple(expected), atol=2e-6, rtol=0.0)
    assert actual.bosonic_cptp_err < 1e-12
    assert actual.bosonic_stiefel_err < 1e-12


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_offline_cuda_codegen(precision):
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.4")
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("Offline compilation requires the JIT frontend")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    from openqml.sim._triton_kernels import (
        _apply_gate,
        _contract,
        _csr_complex_spmv_kernel,
        _gate_cotangent,
        _mps_heff_stage4_kernel,
        _mps_transfer_right_step_kernel,
        _pauli_pair,
        _small_complex_matmul,
        _state_overlap_gram_kernel,
    )
    from openqml.sim._triton_phase import _diagonal_run

    def compile_kernel(fn, constants, scalars, num_warps=2):
        signature = {name: scalars.get(name, "constexpr") for name in fn.arg_names}
        compiled = compile(
            ASTSource(fn, signature, constants),
            target=GPUTarget("cuda", 80, 32),
            options={"num_warps": num_warps},
        )
        if not (".target sm_80" in compiled.asm["ptx"] and compiled.asm["cubin"]):
            pytest.fail("Unexpected result.")

    if precision == "fp64":
        compile_kernel(
            _small_complex_matmul,
            {
                "M": 12,
                "K": 11,
                "N": 8,
                "LS": (132, 1, 12),
                "RS": (0, 8, 1),
                "LEFT_CONJ": True,
                "RIGHT_CONJ": False,
                "BLOCK": 64,
            },
            {"left": "*fp64", "right": "*fp64", "out": "*fp64", "count": "i32"},
        )
        compile_kernel(
            _state_overlap_gram_kernel,
            {"BLOCK": 256},
            {"states_ptr": "*fp64", "out_ptr": "*fp64", "batch": "i32", "dim": "i32"},
            num_warps=4,
        )
        compile_kernel(
            _csr_complex_spmv_kernel,
            {"BLOCK": 32},
            {
                **dict.fromkeys(("indptr_ptr", "indices_ptr"), "*i32"),
                **dict.fromkeys(
                    ("dr_ptr", "di_ptr", "xr_ptr", "xi_ptr", "yr_ptr", "yi_ptr"), "*fp64"
                ),
                "n_rows": "i32",
            },
            num_warps=1,
        )
        compile_kernel(
            _mps_heff_stage4_kernel,
            {"BLOCK_IE": 32},
            {
                **dict.fromkeys(("t3_r_ptr", "t3_i_ptr", "r_r_ptr", "r_i_ptr"), "*fp64"),
                **dict.fromkeys(("out_r_ptr", "out_i_ptr"), "*fp64"),
                **dict.fromkeys(("afh_total", "chi_r", "wr_chir"), "i32"),
            },
            num_warps=4,
        )
        compile_kernel(
            _mps_transfer_right_step_kernel,
            {"BLOCK_A": 64},
            {
                **dict.fromkeys(
                    ("er_ptr", "ei_ptr", "sr_ptr", "si_ptr", "or_ptr", "oi_ptr"), "*fp64"
                ),
                **dict.fromkeys(("chi_l", "chi_r", "s_idx", "t_idx", "accumulate"), "i32"),
                "coeff_re": "fp32",
                "coeff_im": "fp32",
            },
            num_warps=4,
        )

    for backward in (False, True):
        compile_kernel(
            _diagonal_run,
            dict(
                SIZE=16384,
                SHAPE=(3, 2),
                STRIDES=(32768, 16384),
                LAST=2,
                CONJ=True,
                TERMS=tuple(
                    value
                    for term in (
                        (0, 1024, 2, 0, 1.0, 0.0),
                        (513, 0, 0, 1, 1.0, 0.0),
                        (128, 0, 0, -1, 0.7071067811865476, 0.7071067811865475),
                    )
                    for value in term
                ),
                ANGLES=2,
                WRITE_STATE=True,
                WRITE_ANGLES=backward,
                INVERSE=backward,
                BLOCK=128,
            ),
            dict.fromkeys(("data", "phases", "result", "output", "partial"), f"*{precision}"),
        )

    for flip, signs, phases in ((0, (0, 5, 17), (0, 0, 0)), (4097, (4099, 8192), (1, 0))):
        for backward in (False, True):
            compile_kernel(
                _pauli_pair,
                dict(
                    PAIRS=4096,
                    FLIP=flip,
                    SIGNS=signs,
                    PIVOT=4096 if flip else 0,
                    PHASES=phases,
                    SHAPE=(3, 2),
                    XS=(32768, 16384),
                    WS=(1, 0),
                    LAST=2,
                    WEIGHT_LAST=2,
                    CONJ=True,
                    BACKWARD=backward,
                    BLOCK=256,
                ),
                {name: "*" + precision for name in ("state", "weight", "output")},
            )
    pointers = {name: "*" + precision for name in ("state", "gate", "output")}
    compile_kernel(
        _gate_cotangent,
        dict(
            GROUPS=128,
            COUNT=384,
            PARTS=3,
            DIM=4,
            MASKS=(2, 128),
            WIRE_BITS=(128, 2),
            SHAPE=(3, 2),
            BROADCAST=(True, False),
            XS=(2048, 1024),
            GS=(1024, 3072),
            X_LAST=2,
            G_LAST=1,
            X_CONJ=True,
            G_CONJ=False,
            BLOCK=128,
        ),
        {name: "*" + precision for name in ("state", "grad", "partial")},
    )
    for masks, offsets in [((8,), (0, 8)), ((2, 16), (0, 16, 2, 18)), ((1, 2, 4), tuple(range(8)))]:
        compile_kernel(
            _apply_gate,
            dict(
                GROUPS=128,
                MASKS=masks,
                OFFSETS=offsets,
                BLOCK=64,
                BATCH_SHAPE=(3, 2),
                MATRIX_STRIDES=(0, len(offsets) ** 2),
                STATE_STRIDES=(1024, 3072),
                STATE_LAST=2,
                GATE_ROW=1,
                GATE_COL=len(offsets),
                STATE_CONJ=True,
                GATE_CONJ=True,
            ),
            pointers,
        )
    compile_kernel(
        _contract,
        dict(
            BATCH=(3, 2),
            LS=(0, 32),
            RS=(16, 0),
            FREE_L=(4, 2, 1),
            FREE_R=(8, 4),
            SUM_L=(0, 8, 16, 24),
            SUM_R=(0, 2, 1, 3),
            CONJ_L=True,
            CONJ_R=False,
            BLOCK=128,
        ),
        {**{n: "*" + precision for n in ("left", "right", "output")}, "count": "i32"},
    )


@pytest.mark.parametrize("d", [3, 17])
def test_quantum_channel_indexed_forward_pullback_and_measurement(d):
    _, device = _runtime()
    import numpy as np

    from openqml.quantumai._channel_backend import PathObjective
    from openqml.quantumai._state_channel import polar_channel
    from openqml.quantumai._transfer_triton import TransferBatch, born, evolve

    rng = np.random.default_rng(23)
    raw = rng.normal(size=(2, 3, d, d)) + 1j * rng.normal(size=(2, 3, d, d))
    w = polar_channel(raw)[0].reshape(-1, d, d) * np.sqrt(2 * d)
    paths = [np.array([1, 3, 1, 1]), np.array([1, 3, 0, 3]), np.array([4, 5])]
    g = np.zeros_like(w)
    ref = np.zeros_like(w)
    objective = TransferBatch(paths, device)
    actual = objective.evaluate(w, g)
    expected = PathObjective(paths, None, 2**20, d, len(w)).evaluate(w, ref)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)
    np.testing.assert_allclose(g, ref, atol=1e-10)
    mem = evolve(w, paths[0], device=device)
    expected = np.linalg.multi_dot([np.eye(d)[0], *w[paths[0]]])
    np.testing.assert_allclose(mem, expected, atol=1e-12)
    np.testing.assert_allclose(
        born(w[:3], mem, device=device), np.sum(abs(mem @ w[:3]) ** 2, axis=1), atol=1e-12
    )


def test_offline_quantum_channel_kernels():
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.4")
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("Requires JIT frontend")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    from openqml.quantumai._transfer_triton import _accumulate, _product

    for fn, constants in [
        (_product, {"REVERSE": False, "BLOCK": 16}),
        (_product, {"REVERSE": True, "BLOCK": 256}),
        (_accumulate, {"BLOCK": 128}),
    ]:
        sig = {
            name: (
                "constexpr"
                if name in constants
                else "i32"
                if name == "D"
                else "*i64"
                if name == "Index"
                else "*fp64"
            )
            for name in fn.arg_names
        }
        comp = compile(ASTSource(fn, sig, constants), target=GPUTarget("cuda", 80, 32))
        assert comp.asm["cubin"]


def test_channel_training_uses_transfer_kernels_end_to_end(monkeypatch):
    torch, device = _runtime()
    import numpy as np

    from openqml.quantumai import channel_learner, state_transducer

    if device == "cpu":
        # Exercise the real Triton kernels in interpreter jobs without a CUDA driver.
        def resolve(backend):
            return torch.device("cpu") if backend == "cuda" else None

        monkeypatch.setattr(channel_learner, "resolve_device", resolve)
        monkeypatch.setattr(state_transducer, "resolve_device", resolve)

        def forbidden(*args, **kwargs):
            pytest.fail("Host interpreter execution must not query CUDA memory.")

        monkeypatch.setattr(torch.cuda, "mem_get_info", forbidden)

    def fit(backend):
        inputs = np.random.default_rng(9).normal(size=(4, 2))
        outputs = [str(i % 2) for i in range(len(inputs))]
        model = channel_learner.QuantumChannelLearner(
            3, task="classification", backend=backend, seed=25
        )
        report = model.fit(inputs, outputs, iterations=2, batch_size=3)
        transducer = state_transducer.QuantumStateTransducer(
            state_transducer.QuantumTransducerConfig(3, trace_preserving=True, seed=7)
        )
        fit_report = transducer.fit(outputs, outputs[::-1], iterations=2, backend=backend)
        assert report.backend == fit_report.backend == backend
        return (
            report.loss_history,
            *model.weight_states,
            list(model.predict_proba(inputs[-1]).values()),
            fit_report.loss_history,
            transducer.amplitudes,
        )

    for actual, expected in zip(fit("cuda"), fit("cpu"), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("case", ["broadcast", "alias", "negative", "per_row"])
def test_device_diagonal_phase_broadcast_and_alias(case):
    torch, device = _runtime()
    from openqml.sim._triton_kernels import launch_diagonal_phases_

    state = torch.arange(1024, dtype=torch.float64, device=device).reshape(2, 512)
    state = torch.complex((state + 1) / 1024, (state + 3) / 1024)
    if case == "alias":
        # A singleton phase pair aliases the first amplitude in the writable
        # state, and is read by multiple blocks and rows.
        phase = (state[:1, :1].real, state[:1, :1].imag)
    elif case == "negative":
        phase = (torch.ones((1,), dtype=state.real.dtype, device=device), state[:1, :1].conj().imag)
        phase = (phase[0].reshape(1, 1), phase[1])
    elif case == "per_row":
        phase = torch.tensor([[0.0 + 1.0j], [-0.5 + 0.5j]], dtype=state.dtype, device=device)
    else:
        phase = torch.tensor([0.5 + 0.5j], dtype=state.dtype, device=device)
    coefficients = torch.complex(*phase) if isinstance(phase, tuple) else phase
    expected = state.clone() * coefficients.clone()
    actual = launch_diagonal_phases_(state, phase)
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)


def test_device_kraus_arbitrary_operator_count_and_alias():
    torch, device = _runtime()
    from openqml.sim._triton_kernels import launch_density_kraus_1q_

    rng = torch.Generator(device=device).manual_seed(51)
    rho = torch.randn((2, 4, 4), generator=rng, dtype=torch.complex128, device=device)
    # The operator buffer aliases the density being updated; snapshot semantics
    # must be independent of thread/block order. More than four Kraus operators
    # is a valid (possibly redundant) channel representation.
    ops = rho.reshape(-1, 2, 2)[:7]
    before, operators = rho.clone(), ops.clone()
    expected = (
        torch.einsum(
            "kab,...bc,kdc->...ad",
            operators,
            before.reshape(2, 2, 2, 2, 2).movedim((1, 3), (-2, -1)),
            operators.conj(),
        )
        .movedim((-2, -1), (1, 3))
        .reshape_as(rho)
    )
    actual = launch_density_kraus_1q_(rho, ops, 0, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "pointers,columns,data,error",
    [
        ([0, 1], [2**32], [1.0], "out of bounds"),
        ([0, 2**32 + 1], [0], [1.0], "row pointers"),
        ([0, 2, 1], [0], [1.0], "row pointers"),
        ([1, 1], [0], [1.0], "row pointers"),
        ([0, 1], [0.5], [1.0], "integers"),
        ([0, 1], [[0]], [1.0], "one-dimensional"),
        ([0, 1], [0], [], "matching indices/data"),
    ],
)
def test_csr_rejects_invalid_memory_access_before_launch(pointers, columns, data, error):
    torch = pytest.importorskip("torch")
    from openqml.sim._triton_kernels import launch_csr_complex_spmv

    with pytest.raises(ValueError, match=error):
        launch_csr_complex_spmv(pointers, columns, data, torch.ones(2))


def test_device_pauli_masks_reject_truncation():
    torch = pytest.importorskip("torch")
    from openqml.sim._triton_kernels import launch_fused_batched_pauli_expectations

    state = torch.ones(4, dtype=torch.complex128) / 2
    with pytest.raises(ValueError, match="integers"):
        launch_fused_batched_pauli_expectations(state, [0.5], [0], [0])
    with pytest.raises(ValueError, match="z_masks"):
        launch_fused_batched_pauli_expectations(state, [0], [4], [0])


def test_offline_wide_hybrid_offsets_and_dynamic_kraus_cuda_compile():
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.4")
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("Offline compilation requires the JIT frontend.")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile

    from openqml.qml._triton_hybrid import _get_triton_kernels
    from openqml.sim._triton_kernels import _density_kraus_1q_kernel

    kernels = _get_triton_kernels()
    cases = (
        (kernels["nf4_dequant"], {"BLOCK_SIZE_Q": 33, "EVEN_Q_BLOCK": False, "BLOCK_BYTES": 64}),
        (
            kernels["rmsnorm_fwd"],
            {"HAS_RESIDUAL": True, "STORE_RESIDUAL": True, "SINGLE_BLOCK": False, "BLOCK_D": 32},
        ),
        (
            kernels["ssm_fwd"],
            {"HAS_U_IM": True, "HAS_H0_RE": True, "HAS_H0_IM": True, "BLOCK_D": 32},
        ),
        (_density_kraus_1q_kernel, {"BLOCK": 32}),
    )
    for kernel, constants in cases:
        signature = {
            name: (
                "*u8"
                if name == "packed_ptr"
                else "*fp32"
                if name.endswith("_ptr")
                else "fp32"
                if name == "eps"
                else "i32"
            )
            for name in kernel.arg_names
            if name not in constants
        }
        compiled = compile(
            ASTSource(kernel, signature, constants),
            target=GPUTarget("cuda", 80, 32),
            options={"num_warps": 4},
        )
        assert compiled.asm["cubin"]
        ttir = compiled.asm["ttir"]
        assert "i64" in ttir and "arith.muli" in ttir


def test_device_sparse_shadow_metadata_and_mps_bonds():
    torch, device = _runtime()
    from openqml.sim._triton_kernels import (
        launch_mps_overlap,
        launch_mps_pauli_expectation_batch,
        launch_mps_transfer_left,
        launch_shadow_pauli_expectation,
    )

    bases = torch.zeros((3, 2), dtype=torch.int8, device=device)
    outcomes = torch.zeros_like(bases)
    torch.testing.assert_close(
        launch_shadow_pauli_expectation(bases, outcomes, [0, 0, 1], [0], [0]),
        torch.tensor([1.0, 3.0], dtype=torch.float64, device=device),
    )
    with pytest.raises((ValueError, RuntimeError), match="out of bounds"):
        # Use host tensors for invalid metadata so CUDA async assertions cannot
        # poison the process if running on a physical accelerator.
        launch_shadow_pauli_expectation(bases.cpu(), outcomes.cpu(), [0, 1], [2**32], [0])
    site = torch.ones((1, 2, 1), dtype=torch.complex128, device=device)
    with pytest.raises(ValueError, match="bond"):
        launch_mps_transfer_left(torch.ones((2, 2), dtype=site.dtype, device=device), site, 0)
    with pytest.raises(ValueError, match="bond"):
        launch_mps_overlap([site.expand(2, 2, 1)], [site])
    with pytest.raises(ValueError, match="out of range"):
        launch_mps_pauli_expectation_batch([site], [[0]], [0], [2**32 + 1])


def test_transfer_launch_on_noncurrent_nvidia_device():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.4")
    if (
        os.environ.get("TRITON_INTERPRET") == "1"
        or torch.version.cuda is None
        or not torch.cuda.is_available()
        or torch.cuda.device_count() < 2
    ):
        pytest.skip("Requires two physical NVIDIA GPUs.")
    from openqml.quantumai._transfer_triton import accumulate, product

    current = torch.cuda.current_device()
    other = next(
        (
            torch.device("cuda", i)
            for i in range(torch.cuda.device_count())
            if i != current and torch.cuda.get_device_capability(i)[0] >= 8
        ),
        None,
    )
    if other is None:
        pytest.skip("Requires a noncurrent GPU with Triton support.")
    w = torch.arange(18, device=other, dtype=torch.float64).reshape(2, 3, 3)
    w = torch.complex(w, w / 3)
    x = torch.ones((2, 3), device=other, dtype=torch.complex128)
    indices = torch.tensor([1, 0], device=other)
    result = product(w, x, indices)
    torch.testing.assert_close(result, torch.einsum("bi,bij->bj", x, w[indices]))
    gradient = torch.zeros_like(w)
    accumulate(gradient, x, result, indices)
    expected = torch.zeros_like(w)
    expected.index_add_(0, indices, x.conj().unsqueeze(-1) * result.unsqueeze(-2))
    torch.testing.assert_close(gradient, expected)
    assert torch.cuda.current_device() == current
