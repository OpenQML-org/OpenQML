"""W6-A1: C99 kernel (_cpu_kernels.c) & Python-C native boundary safety tests."""

from __future__ import annotations

import importlib.util
import os
import platform
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from openqml.ir import Circuit
from openqml.sim import dense as dense_mod
from openqml.sim import hpc_batch as hpc_mod
from openqml.sim.hpc_batch import HPCBatchConfig, HPCBatchSimulator

ROOT = Path(__file__).resolve().parents[1]
C_SRC = ROOT / "src" / "openqml" / "sim" / "_cpu_kernels.c"


def _compile_cpu_kernels(build_dir: Path, *, extra_flags: tuple[str, ...] = ()):
    if os.name == "nt":
        pytest.skip("This direct compiler check uses POSIX compiler flags.")
    compiler = shlex.split(os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc")
    if not compiler or shutil.which(compiler[0]) is None:
        compiler = [shutil.which("cc") or shutil.which("gcc")]
        if compiler[0] is None:
            pytest.skip("A C compiler is required.")
    include_dir = sysconfig.get_path("include")
    stable_abi = sys.version_info >= (3, 11) and not sysconfig.get_config_var("Py_GIL_DISABLED")
    suffix = ".abi3.so" if stable_abi else sysconfig.get_config_var("EXT_SUFFIX")
    so_path = build_dir / f"_cpu_kernels_w6_test{suffix}"
    abi_flags = ["-DPy_LIMITED_API=0x030B0000"] if stable_abi else []
    cmd = [
        *compiler,
        "-std=c99",
        "-O2",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        *abi_flags,
        *extra_flags,
        f"-I{include_dir}",
        str(C_SRC),
        "-lm",
        "-o",
        str(so_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"C99 compile failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}"
            f"\nSTDERR:\n{proc.stderr}"
        )
    spec = importlib.util.spec_from_file_location("_cpu_kernels", str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def c_kernels():
    def source_extensions():
        return {p: p.stat().st_mtime_ns for p in (ROOT / "src" / "openqml").rglob("*.so")}

    before = source_extensions()
    with tempfile.TemporaryDirectory(prefix="openqml_w6_c99_") as tmp:
        build_dir = Path(tmp)
        flags: list[str] = []
        if platform.system() == "Linux" and platform.machine().lower() in {"x86_64", "amd64"}:
            flags.append("-fopenmp")
        try:
            mod = _compile_cpu_kernels(build_dir, extra_flags=tuple(flags))
        except RuntimeError:
            mod = _compile_cpu_kernels(build_dir)
        assert source_extensions() == before, "Test build changed native files under src/openqml"
        yield mod


def test_c99_strict_compile_exports_required_kernels(c_kernels):
    expected = {
        "apply",
        "apply_two_qubit_batch",
        "apply_three_qubit_batch",
        "apply_four_qubit_batch",
        "apply_rz",
        "apply_rzz",
        "apply_cz",
        "apply_diagonal_block",
        "apply_diagonal_phase_batch",
        "pauli_expectation_batch",
        "pauli_inner_product_batch",
        "expectation_pauli_z_batch",
        "probabilities_batch",
        "apply_grover_power",
    }
    assert expected.issubset(set(dir(c_kernels)))


def test_dtype_and_contiguity_guards(c_kernels):
    s_f32 = np.zeros(8, dtype=np.complex64)
    m_c128 = np.eye(2, dtype=np.complex128)
    out_c128 = np.zeros(8, dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.apply(s_f32, m_c128, out_c128, 1, 0)

    s_c128 = np.zeros(8, dtype=np.complex128)
    m_c64 = np.eye(2, dtype=np.complex64)
    with pytest.raises(ValueError):
        c_kernels.apply(s_c128, m_c64, out_c128, 1, 0)

    # Non-contiguous strided slice
    s_strided = np.zeros(16, dtype=np.complex128)[::2]
    with pytest.raises((BufferError, ValueError)):
        c_kernels.apply(s_strided, m_c128, out_c128, 1, 0)

    # Fortran-contiguous 2D state
    s_f_order = np.asfortranarray(np.zeros((2, 8), dtype=np.complex128))
    out_2d = np.zeros((2, 8), dtype=np.complex128)
    with pytest.raises((BufferError, ValueError)):
        c_kernels.apply(s_f_order, m_c128, out_2d, 1, 0)

    # Read-only output buffer
    ro_out = np.zeros(8, dtype=np.complex128)
    ro_out.flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        c_kernels.apply(s_c128, m_c128, ro_out, 1, 0)
    with pytest.raises((BufferError, ValueError)):
        c_kernels.apply_cz(ro_out, 1, 2)

    # Wrong integer dtype for Pauli masks (int64 instead of uint64)
    bad_masks = np.array([1], dtype=np.int64)
    with pytest.raises(ValueError):
        c_kernels.expectation_pauli_z_batch(s_c128, bad_masks)


def test_shape_ndim_wire_and_overlap_guards(c_kernels):
    # 0-D scalar state rejected
    s0d = np.array(1.0 + 0j, dtype=np.complex128)
    m2 = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.apply(s0d, m2, np.array(0j, dtype=np.complex128), 1, 0)

    # Non-power-of-two width rejected
    s6 = np.zeros(6, dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.probabilities_batch(s6)

    # Overlap rejected for apply, allowed only for exact same buf in 3Q
    s8 = np.zeros(8, dtype=np.complex128)
    s8[0] = 1.0
    with pytest.raises(ValueError):
        c_kernels.apply(s8, m2, s8, 1, 0)

    u8 = np.eye(8, dtype=np.complex128)
    c_kernels.apply_three_qubit_batch(s8, u8, s8, 1, 2, 4, False)
    assert np.allclose(s8, np.eye(1, 8, dtype=np.complex128)[0])

    # Partial overlap rejected for 3Q
    big = np.zeros(16, dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.apply_three_qubit_batch(big[:8], u8, big[4:12], 1, 2, 4, False)

    # Wire mask / qubit bounds
    with pytest.raises(ValueError):
        c_kernels.apply_rz(s8, 8, 0.5)
    with pytest.raises(ValueError):
        c_kernels.apply_rz(s8, 3, 0.5)  # not power of 2
    with pytest.raises(ValueError):
        c_kernels.apply_rzz(s8, 2, 2, 0.5)  # duplicate mask
    with pytest.raises(ValueError):
        c_kernels.apply_two_qubit_batch(s8, np.eye(4, dtype=np.complex128), 0, 3)
    with pytest.raises(ValueError):
        c_kernels.apply_four_qubit_batch(s8, np.eye(16, dtype=np.complex128), 0, 1, 2, 3)

    # expectation_pauli_z_batch output shape & mask bounds
    with pytest.raises(ValueError):
        c_kernels.expectation_pauli_z_batch(s8, np.array([8], dtype=np.uint64))
    with pytest.raises(ValueError):
        c_kernels.expectation_pauli_z_batch(
            s8, np.array([1], dtype=np.uint64), np.array(0.0, dtype=np.float64)
        )


def test_nonfinite_and_exception_propagation(c_kernels):
    s = np.array([np.nan + 0j, 0j, 0j, 0j], dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.probabilities_batch(s, False)
    with pytest.raises(ValueError):
        c_kernels.apply_cz(s.copy(), 1, 2, False)

    s_ok = np.array([1.0 + 0j, 0j, 0j, 0j], dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.apply_rz(s_ok.copy(), 1, float("nan"), False)
    with pytest.raises(ValueError):
        c_kernels.apply_rz(s_ok.copy(), 1, np.array([np.inf], dtype=np.float64), False)
    with pytest.raises(OverflowError):
        c_kernels.apply_rz(s_ok.copy(), 1, 10**400, False)


def test_empty_batch_zero_qubit_and_unaligned_buffers(c_kernels):
    # Empty batch (rows=0)
    s0 = np.empty((0, 4), dtype=np.complex128)
    p0 = c_kernels.probabilities_batch(s0)
    assert p0.shape == (0, 4) and p0.dtype == np.float64
    z0 = c_kernels.expectation_pauli_z_batch(s0, np.array([1, 2], dtype=np.uint64))
    assert z0.shape == (0, 2) and z0.dtype == np.float64

    # 0-qubit (width=1)
    s1 = np.array([0.6 + 0.8j], dtype=np.complex128)
    assert np.allclose(c_kernels.probabilities_batch(s1), [1.0])
    assert np.allclose(
        c_kernels.expectation_pauli_z_batch(s1, np.array([0], dtype=np.uint64)), [1.0]
    )

    # Unaligned 4-byte-shifted buffer
    raw = np.zeros(16 * 8 + 8, dtype=np.uint8)
    unaligned = raw[4 : 4 + 16 * 8].view(np.complex128)
    unaligned[:] = 1.0 / np.sqrt(8.0)
    assert np.allclose(c_kernels.probabilities_batch(unaligned).sum(), 1.0)


def test_openmp_wide_state_and_python_c_boundary_parity(c_kernels):
    # Width = 65536 triggers OpenMP + AVX2 paths
    n = 16
    dim = 1 << n
    rng = np.random.default_rng(20261208)
    raw = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    raw /= np.linalg.norm(raw)
    s = np.ascontiguousarray(raw, dtype=np.complex128)

    c_kernels.apply_rz(s, 1 << 3, 0.37, False)
    c_kernels.apply_rzz(s, 1 << 1, 1 << 7, -0.21, False)
    c_kernels.apply_cz(s, 1 << 2, 1 << 9, False)
    probs = c_kernels.probabilities_batch(s, False)
    assert np.isclose(probs.sum(), 1.0, atol=1e-12)

    masks = np.array([0, 1, 1 << 5, (1 << 3) | (1 << 11)], dtype=np.uint64)
    z_exp = c_kernels.expectation_pauli_z_batch(s, masks, None, False)
    assert z_exp.shape == (4,)
    assert np.isclose(z_exp[0], 1.0, atol=1e-12)

    # Verify dense.py & HPCBatchSimulator parity with compiled C kernels vs pure NumPy
    circ = Circuit(4)
    circ.h(0).ry(0.4, 1).cx(0, 1).rzz(0.3, 1, 2).cz(2, 3).rz(-0.5, 3)
    with (
        patch.object(dense_mod, "_cpu_kernels", c_kernels),
        patch.object(hpc_mod, "_cpu_kernels", c_kernels),
    ):
        sim_c = HPCBatchSimulator(HPCBatchConfig(use_cpu_kernels=True, max_fused_qubits=3))
        sim_np = HPCBatchSimulator(HPCBatchConfig(use_cpu_kernels=False, max_fused_qubits=3))
        out_c = sim_c.run_batch(circ, [{}], observables=["ZIII", "XXYY"])
        out_np = sim_np.run_batch(circ, [{}], observables=["ZIII", "XXYY"])
        assert np.allclose(out_c, out_np, atol=1e-12)


def test_apply_grover_power_c99_exact_and_guards(c_kernels):
    rng = np.random.default_rng(7)
    n = 5
    dim = 1 << n
    psi_a = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi_a = np.ascontiguousarray(psi_a / np.linalg.norm(psi_a), dtype=np.complex128)
    phi_c = psi_a.copy()
    phi_ref = psi_a.copy()
    bit_shift = 0
    power = 7

    c_kernels.apply_grover_power(psi_a, phi_c, bit_shift, power)

    indices = np.arange(dim, dtype=np.int64)
    good_mask = ((indices >> bit_shift) & 1) == 1
    for _ in range(power):
        phi_ref[good_mask] = -phi_ref[good_mask]
        ov = np.vdot(psi_a, phi_ref)
        phi_ref = 2.0 * ov * psi_a - phi_ref
    np.testing.assert_allclose(phi_c, phi_ref, atol=1e-13)

    # Aliasing guard
    with pytest.raises(ValueError):
        c_kernels.apply_grover_power(psi_a, psi_a, 0, 1)
    # Negative power guard
    with pytest.raises(ValueError):
        c_kernels.apply_grover_power(psi_a, phi_c, 0, -1)
    # Non-finite guard
    bad = phi_c.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.apply_grover_power(psi_a, bad, 0, 1)


def test_state_overlap_gram_c99_exact_and_guards(c_kernels):
    """C99 state_overlap_gram matches <psi_i|psi_j> (< 1e-13), preserves Hermitian symmetry, and
    enforces guards.
    """
    rng = np.random.default_rng(19)
    for batch, dim in ((6, 64), (16, 1024)):
        states = rng.normal(size=(batch, dim)) + 1j * rng.normal(size=(batch, dim))
        states = np.ascontiguousarray(
            states / np.linalg.norm(states, axis=1, keepdims=True), dtype=np.complex128
        )
        out = np.empty((batch, batch), dtype=np.complex128)
        c_kernels.state_overlap_gram(states, out, False)
        ref = states.conj() @ states.T
        np.testing.assert_allclose(out, ref, atol=1e-13)
        np.testing.assert_array_equal(out, out.conj().T)

    # Guard checks: wrong shape, aliasing, non-finite
    bad_out = np.empty((4, 5), dtype=np.complex128)
    s4 = np.ones((4, 8), dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.state_overlap_gram(s4, bad_out, False)
    s_sq = np.ones((4, 4), dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.state_overlap_gram(s_sq, s_sq, False)
    s_nan = s4.copy()
    s_nan[1, 2] = np.nan
    with pytest.raises(ValueError):
        c_kernels.state_overlap_gram(s_nan, np.empty((4, 4), dtype=np.complex128), False)


def test_fubini_study_gram_c99_exact_and_guards(c_kernels):
    "C99 fubini_study_gram matches Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>) (< 1e-13)."
    rng = np.random.default_rng(31)
    for n_params, dim in ((6, 64), (16, 1024)):
        psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        psi = np.ascontiguousarray(psi / np.linalg.norm(psi), dtype=np.complex128)
        dpsi = np.ascontiguousarray(
            rng.normal(size=(n_params, dim)) + 1j * rng.normal(size=(n_params, dim)),
            dtype=np.complex128,
        )
        out = np.empty((n_params, n_params), dtype=np.float64)
        c_kernels.fubini_study_gram(psi, dpsi, out, False)

        ov = dpsi @ psi.conj()  # <psi|dpsi>^* = <dpsi|psi>
        ref = np.real((dpsi.conj() @ dpsi.T) - np.outer(ov.conj(), ov))
        np.testing.assert_allclose(out, ref, atol=1e-13)
        np.testing.assert_array_equal(out, out.T)
        assert float(np.min(np.linalg.eigvalsh(out))) >= -1e-11

    # Guards: wrong dtype/shape/non-finite
    psi4 = np.ones(8, dtype=np.complex128) / np.sqrt(8.0)
    dpsi4 = np.ones((4, 8), dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.fubini_study_gram(psi4, dpsi4, np.empty((4, 5), dtype=np.float64), False)
    dpsi_nan = dpsi4.copy()
    dpsi_nan[0, 1] = np.nan
    with pytest.raises(ValueError):
        c_kernels.fubini_study_gram(psi4, dpsi_nan, np.empty((4, 4), dtype=np.float64), False)


def test_apply_pauli_rotation_c99_exact_and_guards(c_kernels):
    """C99 apply_pauli_rotation matches exact exp(-i*(angle/2)*P) (< 1e-13) for diagonal & general
    k-body Paulis.
    """
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    rng = np.random.default_rng(73)
    for pauli_str, angle in (("ZIZ", 0.73), ("XYZ", -1.12), ("YYX", 0.45), ("XXYY", 0.91)):
        n = len(pauli_str)
        dim = 1 << n
        x_mask = z_mask = y_cnt = 0
        P = np.array([[1.0]], dtype=np.complex128)
        for q, ch in enumerate(pauli_str):
            P = np.kron(P, mats[ch])
            bit = 1 << (n - 1 - q)
            if ch in ("X", "Y"):
                x_mask |= bit
            if ch in ("Z", "Y"):
                z_mask |= bit
            if ch == "Y":
                y_cnt += 1
        psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        psi = np.ascontiguousarray(psi / np.linalg.norm(psi), dtype=np.complex128)
        ref = (np.cos(0.5 * angle) * np.eye(dim) - 1j * np.sin(0.5 * angle) * P) @ psi
        out = psi.copy()
        c_kernels.apply_pauli_rotation(out, x_mask, z_mask, y_cnt & 3, angle, False)
        np.testing.assert_allclose(out, ref, atol=1e-13)

    # OpenMP wide state (dim=4096) unitarity preservation
    wide = rng.normal(size=4096) + 1j * rng.normal(size=4096)
    wide = np.ascontiguousarray(wide / np.linalg.norm(wide), dtype=np.complex128)
    c_kernels.apply_pauli_rotation(wide, 0b1010101, 0b110011, 2, 0.85, False)
    assert abs(float(np.linalg.norm(wide)) - 1.0) < 1e-13

    # Guard checks
    bad = np.ones(8, dtype=np.complex128)
    with pytest.raises(ValueError):
        c_kernels.apply_pauli_rotation(bad, 8, 0, 0, 0.5, False)
    with pytest.raises(ValueError):
        c_kernels.apply_pauli_rotation(bad, 1, 0, 0, float("nan"), False)


def test_meyer_wallach_purity_batch_c99_exact_and_guards(c_kernels):
    """C99 meyer_wallach_purity_batch matches exact Q(|psi>) (< 1e-14), handles OpenMP batching,
    and enforces guards.
    """
    rng = np.random.default_rng(101)
    n, batch = 6, 128
    dim = 1 << n
    states = rng.normal(size=(batch, dim)) + 1j * rng.normal(size=(batch, dim))
    states = np.ascontiguousarray(
        states / np.linalg.norm(states, axis=1, keepdims=True), dtype=np.complex128
    )
    # Product state at 0, GHZ state at 1
    states[0] = 0.0
    states[0, 0] = 1.0
    states[1] = 0.0
    states[1, 0] = 1.0 / np.sqrt(2.0)
    states[1, -1] = 1.0 / np.sqrt(2.0)

    out_q = np.empty(batch, dtype=np.float64)
    c_kernels.meyer_wallach_purity_batch(states, out_q, False)

    ref_q = np.empty(batch, dtype=np.float64)
    for b in range(batch):
        t = states[b].reshape((2,) * n)
        psum = 0.0
        for k in range(n):
            m = np.moveaxis(t, k, 0).reshape(2, -1)
            rho = m @ m.conj().T
            psum += float(np.real(np.sum(rho * rho.T)))
        ref_q[b] = np.clip(2.0 * (1.0 - psum / n), 0.0, 1.0)

    assert abs(out_q[0]) < 1e-15
    assert abs(out_q[1] - 1.0) < 1e-15
    np.testing.assert_allclose(out_q, ref_q, atol=1e-14)

    # 1D single-state call
    out_1 = np.empty(1, dtype=np.float64)
    c_kernels.meyer_wallach_purity_batch(states[1], out_1, True)
    assert abs(out_1[0] - 1.0) < 1e-15

    # Guard checks: non-power-of-two, wrong out length, non-finite
    with pytest.raises(ValueError):
        c_kernels.meyer_wallach_purity_batch(
            np.ones((2, 6), dtype=np.complex128), np.empty(2, dtype=np.float64), False
        )
    with pytest.raises(ValueError):
        c_kernels.meyer_wallach_purity_batch(states[:2], np.empty(3, dtype=np.float64), False)
    bad = states[:2].copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.meyer_wallach_purity_batch(bad, np.empty(2, dtype=np.float64), False)


def test_pauli_commutator_gradient_batch_c99_exact_and_guards(c_kernels):
    """C99 pauli_commutator_gradient_batch matches 2*Im(<chi|P_m|psi>) (< 1e-13) and enforces
    guards.
    """
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    rng = np.random.default_rng(202)
    n = 4
    dim = 1 << n
    chi = np.ascontiguousarray(
        rng.normal(size=dim) + 1j * rng.normal(size=dim), dtype=np.complex128
    )
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi = np.ascontiguousarray(psi / np.linalg.norm(psi), dtype=np.complex128)
    paulis = ["XIII", "YIII", "ZIII", "XYZI", "YYXX", "ZZYX", "IZXY", "YYYY", "XXXX", "ZZZZ"]
    xm, zm, ym, ref = [], [], [], []
    for pstr in paulis:
        x_m = z_m = y_c = 0
        P = np.array([[1.0]], dtype=np.complex128)
        for q, ch in enumerate(pstr):
            P = np.kron(P, mats[ch])
            bit = 1 << (n - 1 - q)
            if ch in ("X", "Y"):
                x_m |= bit
            if ch in ("Z", "Y"):
                z_m |= bit
            if ch == "Y":
                y_c += 1
        xm.append(x_m)
        zm.append(z_m)
        ym.append(y_c & 3)
        ref.append(float(2.0 * np.imag(np.vdot(chi, P @ psi))))

    out = np.empty(len(paulis), dtype=np.float64)
    c_kernels.pauli_commutator_gradient_batch(
        chi,
        psi,
        np.asarray(xm, dtype=np.uint64),
        np.asarray(zm, dtype=np.uint64),
        np.asarray(ym, dtype=np.uint32),
        out,
        False,
    )
    np.testing.assert_allclose(out, np.asarray(ref), atol=1e-13)

    # Guard checks: mask out of range, non-finite buffer
    with pytest.raises(ValueError):
        c_kernels.pauli_commutator_gradient_batch(
            chi,
            psi,
            np.asarray([dim], dtype=np.uint64),
            np.asarray([0], dtype=np.uint64),
            np.asarray([0], dtype=np.uint32),
            np.empty(1, dtype=np.float64),
            False,
        )
    bad = psi.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.pauli_commutator_gradient_batch(
            chi,
            bad,
            np.asarray([1], dtype=np.uint64),
            np.asarray([0], dtype=np.uint64),
            np.asarray([0], dtype=np.uint32),
            np.empty(1, dtype=np.float64),
            False,
        )


def test_density_pauli_expectation_batch_c99_exact_and_guards(c_kernels):
    """C99 density_pauli_expectation_batch matches exact Tr(rho P_m) (< 1e-14) in O(M*2^n) and
    enforces guards.
    """
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    rng = np.random.default_rng(314)
    n = 4
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = np.ascontiguousarray(rho / np.trace(rho).real, dtype=np.complex128)
    paulis = ["IIII", "XIII", "YIII", "ZIII", "XYZI", "YYXX", "ZZYX", "IZXY", "YYYY", "XXXX"]
    xm, zm, ym, ref = [], [], [], []
    for pstr in paulis:
        x_m = z_m = y_c = 0
        P = np.array([[1.0]], dtype=np.complex128)
        for q, ch in enumerate(pstr):
            P = np.kron(P, mats[ch])
            bit = 1 << (n - 1 - q)
            if ch in ("X", "Y"):
                x_m |= bit
            if ch in ("Z", "Y"):
                z_m |= bit
            if ch == "Y":
                y_c += 1
        xm.append(x_m)
        zm.append(z_m)
        ym.append(y_c & 3)
        ref.append(float(np.real(np.trace(rho @ P))))

    out = np.empty(len(paulis), dtype=np.float64)
    c_kernels.density_pauli_expectation_batch(
        rho,
        np.asarray(xm, dtype=np.uint64),
        np.asarray(zm, dtype=np.uint64),
        np.asarray(ym, dtype=np.uint32),
        out,
        False,
    )
    np.testing.assert_allclose(out, np.asarray(ref), atol=1e-14)
    assert abs(out[0] - 1.0) < 1e-14

    # Guards: non-square, out-of-range mask, non-finite rho
    with pytest.raises(ValueError):
        c_kernels.density_pauli_expectation_batch(
            np.ones((4, 8), dtype=np.complex128),
            np.asarray([0], dtype=np.uint64),
            np.asarray([0], dtype=np.uint64),
            np.asarray([0], dtype=np.uint32),
            np.empty(1, dtype=np.float64),
            False,
        )
    bad = rho.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.density_pauli_expectation_batch(
            bad,
            np.asarray([0], dtype=np.uint64),
            np.asarray([0], dtype=np.uint64),
            np.asarray([0], dtype=np.uint32),
            np.empty(1, dtype=np.float64),
            False,
        )


def test_apply_depolarizing_density_1q_c99_exact_and_guards(c_kernels):
    """C99 apply_depolarizing_density_1q matches exact Kraus E_p(rho) (< 1e-15), preserves
    trace/Hermiticity, and enforces guards.
    """
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    rng = np.random.default_rng(888)
    n = 4
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 = np.ascontiguousarray(rho0 / np.trace(rho0).real, dtype=np.complex128)
    p = 0.21
    for q in range(n):
        bit_shift = n - 1 - q

        def embed(op, q=q):
            m = np.array([[1.0]], dtype=np.complex128)
            for j in range(n):
                m = np.kron(m, op if j == q else I2)
            return m

        X, Y, Z = embed(X2), embed(Y2), embed(Z2)
        ref = (1.0 - p) * rho0 + (p / 3.0) * (X @ rho0 @ X + Y @ rho0 @ Y + Z @ rho0 @ Z)
        out = rho0.copy()
        c_kernels.apply_depolarizing_density_1q(out, bit_shift, p, False)
        np.testing.assert_allclose(out, ref, atol=1e-15)
        assert abs(float(np.trace(out).real) - 1.0) < 1e-14
        np.testing.assert_allclose(out, out.conj().T, atol=1e-15)

    # Guard checks: p out of range, bit_shift out of range, non-finite
    with pytest.raises(ValueError):
        c_kernels.apply_depolarizing_density_1q(rho0.copy(), 0, 1.5, False)
    with pytest.raises(ValueError):
        c_kernels.apply_depolarizing_density_1q(rho0.copy(), 4, 0.1, False)
    bad = rho0.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.apply_depolarizing_density_1q(bad, 0, 0.1, False)


def test_apply_amplitude_damping_density_1q_c99_exact_and_guards(c_kernels):
    """C99 apply_amplitude_damping_density_1q matches exact Kraus K0 rho K0^dag + K1 rho K1^dag (<
    1e-15).
    """
    I2 = np.eye(2, dtype=np.complex128)
    rng = np.random.default_rng(1010)
    n = 4
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 = np.ascontiguousarray(rho0 / np.trace(rho0).real, dtype=np.complex128)
    gamma = 0.31
    k0_1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
    k1_1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    for q in range(n):
        bit_shift = n - 1 - q

        def embed(op, q=q):
            m = np.array([[1.0]], dtype=np.complex128)
            for j in range(n):
                m = np.kron(m, op if j == q else I2)
            return m

        K0, K1 = embed(k0_1), embed(k1_1)
        ref = K0 @ rho0 @ K0.conj().T + K1 @ rho0 @ K1.conj().T
        out = rho0.copy()
        c_kernels.apply_amplitude_damping_density_1q(out, bit_shift, gamma, False)
        np.testing.assert_allclose(out, ref, atol=1e-15)
        assert abs(float(np.trace(out).real) - 1.0) < 1e-14
        np.testing.assert_allclose(out, out.conj().T, atol=1e-15)

    with pytest.raises(ValueError):
        c_kernels.apply_amplitude_damping_density_1q(rho0.copy(), 0, -0.1, False)
    with pytest.raises(ValueError):
        c_kernels.apply_amplitude_damping_density_1q(rho0.copy(), 0, 1.2, False)
    with pytest.raises(ValueError):
        c_kernels.apply_amplitude_damping_density_1q(rho0.copy(), 4, 0.2, False)
    bad = rho0.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.apply_amplitude_damping_density_1q(bad, 0, 0.2, False)


def test_apply_phase_damping_density_1q_c99_exact_and_guards(c_kernels):
    """C99 apply_phase_damping_density_1q matches exact Kraus K0 rho K0^dag + K1 rho K1^dag (<
    1e-15).
    """
    I2 = np.eye(2, dtype=np.complex128)
    rng = np.random.default_rng(1111)
    n = 4
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 = np.ascontiguousarray(rho0 / np.trace(rho0).real, dtype=np.complex128)
    gamma = 0.37
    k0_1 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128)
    k1_1 = np.array([[0.0, 0.0], [0.0, np.sqrt(gamma)]], dtype=np.complex128)
    for q in range(n):
        bit_shift = n - 1 - q

        def embed(op, q=q):
            m = np.array([[1.0]], dtype=np.complex128)
            for j in range(n):
                m = np.kron(m, op if j == q else I2)
            return m

        K0, K1 = embed(k0_1), embed(k1_1)
        ref = K0 @ rho0 @ K0.conj().T + K1 @ rho0 @ K1.conj().T
        out = rho0.copy()
        c_kernels.apply_phase_damping_density_1q(out, bit_shift, gamma, False)
        np.testing.assert_allclose(out, ref, atol=1e-15)
        assert abs(float(np.trace(out).real) - 1.0) < 1e-14
        np.testing.assert_allclose(out, out.conj().T, atol=1e-15)

    with pytest.raises(ValueError):
        c_kernels.apply_phase_damping_density_1q(rho0.copy(), 0, -0.05, False)
    with pytest.raises(ValueError):
        c_kernels.apply_phase_damping_density_1q(rho0.copy(), 0, 1.1, False)
    with pytest.raises(ValueError):
        c_kernels.apply_phase_damping_density_1q(rho0.copy(), 4, 0.2, False)
    bad = rho0.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.apply_phase_damping_density_1q(bad, 0, 0.2, False)


def test_apply_depolarizing_density_2q_c99_exact_and_guards(c_kernels):
    """C99 apply_depolarizing_density_2q matches exact 15-Pauli Kraus sum (< 1e-15) across qubit
    pairs.
    """
    I2 = np.eye(2, dtype=np.complex128)
    paulis = [
        I2,
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    rng = np.random.default_rng(2026)
    n = 3
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 = np.ascontiguousarray(rho0 / np.trace(rho0).real, dtype=np.complex128)
    p = 0.24

    for qa, qb in [(0, 1), (1, 2), (0, 2)]:
        sa, sb = n - 1 - qa, n - 1 - qb
        ref = (1.0 - p) * rho0
        for ia in range(4):
            for ib in range(4):
                if ia == 0 and ib == 0:
                    continue
                op = np.array([[1.0]], dtype=np.complex128)
                for q in range(n):
                    op = np.kron(op, paulis[ia] if q == qa else (paulis[ib] if q == qb else I2))
                ref = ref + (p / 15.0) * (op @ rho0 @ op.conj().T)
        out = rho0.copy()
        c_kernels.apply_depolarizing_density_2q(out, sa, sb, p, False)
        np.testing.assert_allclose(out, ref, atol=1e-15)
        assert abs(float(np.trace(out).real) - 1.0) < 1e-14
        np.testing.assert_allclose(out, out.conj().T, atol=1e-15)

    with pytest.raises(ValueError):
        c_kernels.apply_depolarizing_density_2q(rho0.copy(), 1, 1, 0.1, False)
    with pytest.raises(ValueError):
        c_kernels.apply_depolarizing_density_2q(rho0.copy(), 0, 1, 1.5, False)
    with pytest.raises(ValueError):
        c_kernels.apply_depolarizing_density_2q(rho0.copy(), 0, 3, 0.1, False)
    bad = rho0.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.apply_depolarizing_density_2q(bad, 0, 1, 0.1, False)


def test_state_density_fidelity_batch_c99_exact_and_guards(c_kernels):
    """C99 state_density_fidelity_batch matches exact Re(<psi_b|rho|psi_b>) (< 1e-14) and enforces
    guards.
    """
    rng = np.random.default_rng(3030)
    batch, dim = 10, 16
    states = (rng.normal(size=(batch, dim)) + 1j * rng.normal(size=(batch, dim))).astype(
        np.complex128
    )
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = np.ascontiguousarray(rho / np.trace(rho).real, dtype=np.complex128)

    ref = np.array([float(np.real(np.vdot(s, rho @ s))) for s in states], dtype=np.float64)
    out = np.empty(batch, dtype=np.float64)
    c_kernels.state_density_fidelity_batch(states, rho, out, False)
    np.testing.assert_allclose(out, ref, atol=1e-14)
    assert np.all((out >= -1e-12) & (out <= 1.0 + 1e-12))

    # Guard checks: mismatched dim, non-finite
    with pytest.raises(ValueError):
        c_kernels.state_density_fidelity_batch(states, np.eye(8, dtype=np.complex128), out, False)
    bad = rho.copy()
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        c_kernels.state_density_fidelity_batch(states, bad, out, False)


def test_apply_generalized_amplitude_damping_density_1q_c99_exact_and_guards(c_kernels):
    """C99 apply_generalized_amplitude_damping_density_1q matches exact 4-Kraus GAD (< 1e-15) and
    guards.
    """
    rng = np.random.default_rng(4040)
    n = 3
    dim = 1 << n
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho0 = a @ a.conj().T
    rho0 = np.ascontiguousarray(rho0 / np.trace(rho0).real, dtype=np.complex128)
    gamma, p_ex = 0.35, 0.25
    I2 = np.eye(2, dtype=np.complex128)

    # Exact 4-Kraus Nielsen & Chuang Eq. (8.116)
    # p_ex = P(|1> thermal equilibrium), 1 - p_ex = P(|0> thermal equilibrium)
    k0 = np.sqrt(1.0 - p_ex) * np.array(
        [[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=np.complex128
    )
    k1 = np.sqrt(1.0 - p_ex) * np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    k2 = np.sqrt(p_ex) * np.array([[np.sqrt(1.0 - gamma), 0.0], [0.0, 1.0]], dtype=np.complex128)
    k3 = np.sqrt(p_ex) * np.array([[0.0, 0.0], [np.sqrt(gamma), 0.0]], dtype=np.complex128)
    kraus = [k0, k1, k2, k3]

    for q_target in range(n):
        shift = n - 1 - q_target
        ref = np.zeros_like(rho0)
        for k_mat in kraus:
            op = np.array([[1.0]], dtype=np.complex128)
            for q in range(n):
                op = np.kron(op, k_mat if q == q_target else I2)
            ref += op @ rho0 @ op.conj().T
        out = rho0.copy()
        c_kernels.apply_generalized_amplitude_damping_density_1q(out, shift, gamma, p_ex, False)
        np.testing.assert_allclose(out, ref, atol=1e-15)
        assert abs(float(np.trace(out).real) - 1.0) < 1e-14
        np.testing.assert_allclose(out, out.conj().T, atol=1e-15)

    # Guard checks: gamma/p_ex out of [0, 1], bit_shift out of range, non-finite
    with pytest.raises(ValueError):
        c_kernels.apply_generalized_amplitude_damping_density_1q(rho0.copy(), 0, -0.1, 0.2, False)
    with pytest.raises(ValueError):
        c_kernels.apply_generalized_amplitude_damping_density_1q(rho0.copy(), 0, 0.2, 1.2, False)
    with pytest.raises(ValueError):
        c_kernels.apply_generalized_amplitude_damping_density_1q(rho0.copy(), 3, 0.2, 0.2, False)
    bad = rho0.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.apply_generalized_amplitude_damping_density_1q(bad, 0, 0.2, 0.2, False)


def test_execute_gate_tape_c99_exact_and_density_integration(c_kernels):
    """C99 execute_gate_tape matches exact dense evolution (< 1e-14), enforces guards, and
    integrates with dense/density.
    """
    import openqml as oq
    import openqml.sim.dense as dense_mod
    import openqml.sim.density as density_mod

    rng = np.random.default_rng(5050)
    n = 5
    dim = 1 << n

    # Generate random 1Q, 2Q, 3Q, 4Q unitaries via QR
    def rand_u(k):
        d = 1 << k
        z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        q_mat, r_mat = np.linalg.qr(z)
        ph = np.diag(r_mat) / np.abs(np.diag(r_mat))
        return np.ascontiguousarray(q_mat * ph[None, :], dtype=np.complex128)

    gates = [
        (1, (2,), rand_u(1)),
        (2, (0, 3), rand_u(2)),
        (3, (4, 1, 2), rand_u(3)),
        (4, (1, 0, 3, 4), rand_u(4)),
    ]
    sv0 = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    sv0 = np.ascontiguousarray(sv0 / np.linalg.norm(sv0), dtype=np.complex128)

    # Reference via _apply_numpy
    ref = sv0.copy()
    for _, qs, u in gates:
        ref = dense_mod._apply_numpy(ref, u, qs, n)

    arities = np.array([g[0] for g in gates], dtype=np.int32)
    qubits = np.zeros((len(gates), 4), dtype=np.int32)
    offsets = np.empty(len(gates), dtype=np.int64)
    flat_list = []
    off = 0
    for i, (ar, qs, u) in enumerate(gates):
        for k in range(ar):
            qubits[i, k] = qs[k]
        offsets[i] = off
        off += u.size
        flat_list.append(u.reshape(-1))
    flat_mats = np.ascontiguousarray(np.concatenate(flat_list), dtype=np.complex128)

    out = sv0.copy()
    c_kernels.execute_gate_tape(out, arities, qubits, flat_mats, offsets, False)
    np.testing.assert_allclose(out, ref, atol=1e-14)

    # Deep integration check: dense.statevector + density.density_matrix + expectation
    c_pure = (
        oq.Circuit(6).ry(0.4, 0).cx(0, 1).rz(0.7, 2).cx(1, 2).ry(-0.5, 3).cx(2, 3).cx(3, 4).cx(4, 5)
    )
    c_noisy = (
        oq.Circuit(4)
        .ry(0.6, 0)
        .cx(0, 1)
        .ry(-0.3, 2)
        .cx(1, 2)
        .cx(2, 3)
        .depolarizing(0.05, 1)
        .amplitude_damping(0.04, 2)
        .phase_damping(0.03, 3)
    )
    obs = oq.Hamiltonian((oq.PauliString("XYZI", 0.6), oq.PauliString("IZZX", -0.4)))

    saved_d, saved_rho = dense_mod._cpu_kernels, density_mod._cpu_kernels
    try:
        dense_mod._cpu_kernels = None
        density_mod._cpu_kernels = None
        sv_np = dense_mod.statevector(c_pure)
        rho_np = density_mod.density_matrix(c_noisy)
        ev_np = float(oq.expectation(c_noisy, obs, {}))

        dense_mod._cpu_kernels = c_kernels
        density_mod._cpu_kernels = c_kernels
        sv_c = dense_mod.statevector(c_pure)
        rho_c = density_mod.density_matrix(c_noisy)
        ev_c = float(oq.expectation(c_noisy, obs, {}))
    finally:
        dense_mod._cpu_kernels = saved_d
        density_mod._cpu_kernels = saved_rho

    np.testing.assert_allclose(sv_c, sv_np, atol=1e-14)
    np.testing.assert_allclose(rho_c, rho_np, atol=1e-14)
    assert abs(ev_c - ev_np) < 1e-14

    # Guard checks
    with pytest.raises(ValueError):
        c_kernels.execute_gate_tape(
            sv0.copy(), np.array([5], dtype=np.int32), qubits[:1], flat_mats, offsets[:1], False
        )
    bad_q = qubits[:2].copy()
    bad_q[1, 0] = bad_q[1, 1]
    with pytest.raises(ValueError):
        c_kernels.execute_gate_tape(sv0.copy(), arities[:2], bad_q, flat_mats, offsets[:2], False)
    bad_sv = sv0.copy()
    bad_sv[0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.execute_gate_tape(bad_sv, arities, qubits, flat_mats, offsets, False)


def test_adjoint_vjp_tape_c99_exact_and_integrated_vjp(c_kernels):
    """C99 adjoint_vjp_tape matches exact AdjointPlan.vjp (< 1e-14) including CX/CZ fast paths &
    guards.
    """
    import openqml as oq
    import openqml.autodiff.adjoint as adj_mod
    import openqml.sim.dense as dense_mod

    rng = np.random.default_rng(6060)
    n = 5
    c = oq.Circuit(n)
    params = {}
    pidx = 0
    for _ in range(3):
        for q in range(n):
            p0, p1, p2 = (
                oq.Parameter(f"t{pidx}"),
                oq.Parameter(f"t{pidx + 1}"),
                oq.Parameter(f"t{pidx + 2}"),
            )
            params[f"t{pidx}"] = float(rng.uniform(-np.pi, np.pi))
            params[f"t{pidx + 1}"] = float(rng.uniform(-np.pi, np.pi))
            params[f"t{pidx + 2}"] = float(rng.uniform(-np.pi, np.pi))
            pidx += 3
            c = c.rx(p0, q).ry(p1, q).rz(p2, q)
        for q in range(n - 1):
            c = c.cx(q, q + 1) if q % 2 == 0 else c.cz(q, q + 1)
    obs = oq.Hamiltonian((oq.PauliString("XYZZI", 0.7), oq.PauliString("IZYXZ", -0.5)))
    plan = adj_mod.AdjointPlan(c, (obs,))
    cot = np.array([[1.0]], dtype=np.float64)

    saved_d, saved_a = dense_mod._cpu_kernels, adj_mod._cpu_kernels
    try:
        dense_mod._cpu_kernels = None
        adj_mod._cpu_kernels = None
        g_np = np.asarray(plan.vjp(params, cot), dtype=np.float64)

        dense_mod._cpu_kernels = c_kernels
        adj_mod._cpu_kernels = c_kernels
        g_c = np.asarray(plan.vjp(params, cot), dtype=np.float64)
    finally:
        dense_mod._cpu_kernels = saved_d
        adj_mod._cpu_kernels = saved_a

    np.testing.assert_allclose(g_c, g_np, atol=1e-14)

    # Guard checks: invalid op_type, non-finite state
    st = np.zeros((1, 4), dtype=np.complex128)
    st[0, 0] = 1.0
    cs = st.copy()
    mats = np.eye(2, dtype=np.complex128).reshape(-1)
    with pytest.raises(ValueError):
        c_kernels.adjoint_vjp_tape(
            st,
            cs,
            np.array([9], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.zeros((1, 2), dtype=np.int32),
            mats,
            np.array([0], dtype=np.int64),
            np.zeros((1, 1), dtype=np.float64),
            False,
        )
    bad = st.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        c_kernels.adjoint_vjp_tape(
            bad,
            cs,
            np.array([1], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.zeros((1, 2), dtype=np.int32),
            mats,
            np.array([0], dtype=np.int64),
            np.zeros((1, 1), dtype=np.float64),
            False,
        )
