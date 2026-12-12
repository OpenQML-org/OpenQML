from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

_cpu_kernels = pytest.importorskip("openqml.sim._cpu_kernels")

_VALID_ISAS = {"avx512", "avx2", "neon", "scalar"}


def _run_probe(env_overrides: dict[str, str], code: str) -> dict:
    env = os.environ.copy()
    env.pop("OPENQML_NO_SIMD", None)
    env.pop("OPENQML_NO_AVX512", None)
    env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip())


def test_simd_capabilities_schema_and_consistency():
    caps = _cpu_kernels.simd_capabilities()
    assert set(caps.keys()) >= {"avx512", "avx2", "openmp", "active_isa"}
    assert isinstance(caps["avx512"], bool)
    assert isinstance(caps["avx2"], bool)
    assert isinstance(caps["openmp"], bool)
    assert caps["active_isa"] in _VALID_ISAS

    kcaps = _cpu_kernels.kernel_capabilities()
    assert kcaps["active_isa"] == caps["active_isa"]
    assert kcaps["avx512"] == caps["avx512"]
    assert kcaps["avx2"] == caps["avx2"]
    assert kcaps["openmp"] == caps["openmp"]


def test_env_var_isa_fallback_isolation():
    probe = (
        "import json, openqml.sim._cpu_kernels as k; "
        "print(json.dumps(k.simd_capabilities()))"
    )
    default_caps = _run_probe({}, probe)
    no_avx512_caps = _run_probe({"OPENQML_NO_AVX512": "1"}, probe)
    no_simd_caps = _run_probe({"OPENQML_NO_SIMD": "1"}, probe)

    assert no_avx512_caps["avx512"] is False
    assert no_avx512_caps["active_isa"] != "avx512"
    if default_caps["avx2"]:
        assert no_avx512_caps["avx2"] is True
        assert no_avx512_caps["active_isa"] == "avx2"

    assert no_simd_caps["avx512"] is False
    assert no_simd_caps["avx2"] is False
    assert no_simd_caps["active_isa"] in {"scalar", "neon"}


def test_avx512_avx2_scalar_parity_kernels_and_fused_circuit():
    probe = r"""
import json
import numpy as np
import openqml as oq
import openqml.sim._cpu_kernels as k

rng = np.random.default_rng(20261211)

def rand_unitary(dim):
    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    ph = d / np.where(np.abs(d) > 0, np.abs(d), 1.0)
    return np.ascontiguousarray(q * ph, dtype=np.complex128)

n = 16
dim = 1 << n
psi0 = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
psi0 = np.ascontiguousarray(psi0 / np.linalg.norm(psi0), dtype=np.complex128)

# 1. 1-qubit gates across LSB (stride=1), stride=2, and wide strides (>=4)
u1_a = rand_unitary(2)
u1_b = rand_unitary(2)
u1_c = rand_unitary(2)
s_1q = psi0.reshape(1, dim).copy()
tmp = np.empty_like(s_1q)
k.apply(s_1q, u1_a, tmp, 1, 0)
k.apply(tmp, u1_b, s_1q, 2, 0)
k.apply(s_1q, u1_c, tmp, 64, 0)
state_1q = tmp[0]

# 2. 2-qubit gates across lo_stride >= 4, lo_stride == 2, lo_stride == 1
u2_a = rand_unitary(4)
u2_b = rand_unitary(4)
u2_c = rand_unitary(4)
s_2q = psi0.reshape(1, dim).copy()
k.apply_two_qubit_batch(s_2q, u2_a, 3, 10)
k.apply_two_qubit_batch(s_2q, u2_b, 5, 14)
k.apply_two_qubit_batch(s_2q, u2_c, 12, 15)
state_2q = s_2q[0]

# 3. Diagonal phase, RZ (LSB + strided), CZ, probabilities, Pauli-Z expectations
s_diag = psi0.reshape(1, dim).copy()
angles = rng.uniform(-np.pi, np.pi, size=dim)
k.apply_diagonal_phase_batch(s_diag, np.cos(angles), np.sin(angles))
k.apply_rz(s_diag, 1, 0.37)
k.apply_rz(s_diag, 32, -0.61)
k.apply_cz(s_diag, 8, 512)

probs = np.asarray(k.probabilities_batch(s_diag), dtype=np.float64)

masks = np.array([0, 1, 2, 3, 5, 7, 13, 255, (1 << 15) | 3, (1 << 12) | (1 << 4) | 1], dtype=np.uint64)
z_exp = np.empty((1, len(masks)), dtype=np.float64)
k.expectation_pauli_z_batch(s_diag, masks, z_exp)

# 4. Multi-qubit fused gate tape (16 qubits)
circuit = oq.Circuit(n)
for layer in range(3):
    for q in range(n):
        circuit.ry(float(rng.uniform(-np.pi, np.pi)), q)
        circuit.rz(float(rng.uniform(-np.pi, np.pi)), q)
    offset = layer % 2
    for q in range(offset, n - 1, 2):
        circuit.cx(q, q + 1)
    for q in range(0, n - 2, 3):
        circuit.cz(q, q + 2)

fused_state = np.asarray(oq.statevector(circuit), dtype=np.complex128).reshape(-1)

# 5. Adjoint VJP tape parity
s_adj = psi0.reshape(1, dim).copy()
c_adj = (rng.standard_normal(dim) + 1j * rng.standard_normal(dim)).reshape(1, dim)
c_adj = np.ascontiguousarray(c_adj / np.linalg.norm(c_adj), dtype=np.complex128)
types = np.array([1, 2, 3, 4], dtype=np.int32)
arities = np.array([1, 1, 1, 1], dtype=np.int32)
qubits = np.array([[0, -1], [3, -1], [10, -1], [13, -1]], dtype=np.int32)
mats = np.concatenate([rand_unitary(2).ravel() for _ in range(4)])
offsets = np.array([0, 4, 8, 12], dtype=np.int64)
grads = np.zeros((1, 4), dtype=np.float64)
k.adjoint_vjp_tape(s_adj, c_adj, types, arities, qubits, mats, offsets, grads)

# Compact high-precision projections for cross-process comparison
idx = np.linspace(0, dim - 1, 64, dtype=np.int64)
weights = np.cos(np.arange(dim, dtype=np.float64) * 0.013) + 1j * np.sin(np.arange(dim, dtype=np.float64) * 0.017)

def summarize_vec(v):
    dot = complex(np.vdot(weights, v))
    return {
        "dot": [dot.real, dot.imag],
        "norm": float(np.linalg.norm(v)),
        "sample_re": v[idx].real.tolist(),
        "sample_im": v[idx].imag.tolist(),
    }

out = {
    "caps": k.simd_capabilities(),
    "s1q": summarize_vec(state_1q),
    "s2q": summarize_vec(state_2q),
    "sdiag": summarize_vec(s_diag[0]),
    "probs_sum": float(np.sum(probs)),
    "probs_sample": probs[0, idx].tolist(),
    "z_exp": z_exp[0].tolist(),
    "fused": summarize_vec(fused_state),
    "adj_grads": grads[0].tolist(),
    "adj_state": summarize_vec(s_adj[0]),
}
print(json.dumps(out))
"""
    res_default = _run_probe({}, probe)
    res_avx2 = _run_probe({"OPENQML_NO_AVX512": "1"}, probe)
    res_scalar = _run_probe({"OPENQML_NO_SIMD": "1"}, probe)

    for label, other in [("default_vs_scalar", res_default), ("avx2_vs_scalar", res_avx2)]:
        for key in ("s1q", "s2q", "sdiag", "fused", "adj_state"):
            np.testing.assert_allclose(
                other[key]["dot"], res_scalar[key]["dot"], atol=1e-12, rtol=1e-12,
                err_msg=f"{label} {key} dot mismatch",
            )
            np.testing.assert_allclose(
                other[key]["norm"], res_scalar[key]["norm"], atol=1e-12, rtol=1e-12,
                err_msg=f"{label} {key} norm mismatch",
            )
            np.testing.assert_allclose(
                other[key]["sample_re"], res_scalar[key]["sample_re"], atol=1e-12, rtol=1e-12,
                err_msg=f"{label} {key} sample_re mismatch",
            )
            np.testing.assert_allclose(
                other[key]["sample_im"], res_scalar[key]["sample_im"], atol=1e-12, rtol=1e-12,
                err_msg=f"{label} {key} sample_im mismatch",
            )
        np.testing.assert_allclose(other["probs_sum"], res_scalar["probs_sum"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(other["probs_sample"], res_scalar["probs_sample"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(other["z_exp"], res_scalar["z_exp"], atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(other["adj_grads"], res_scalar["adj_grads"], atol=1e-12, rtol=1e-12)
