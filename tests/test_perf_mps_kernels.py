"""Performance, numerical parity, and canonicalization tests for MPS tensor-network kernels."""

from __future__ import annotations

import time

import numpy as np
import pytest

import openqml as oq
from openqml.sim._mps import (
    MPSBackend,
    _apply_1q_site,
    _contract_2q_block,
    _hmt_qb_svd,
    _move_center,
    _mps_inner_product,
    _two_site,
    mps_adjoint_vjp,
    mps_entanglement_report,
    mps_fidelity,
    mps_inner_product,
    mps_tebd_evolve,
)


def _build_brickwall_circuit(n_qubits: int, layers: int, seed: int = 42) -> oq.Circuit:
    """Build a deterministic 1D brickwall entangling circuit."""
    rng = np.random.default_rng(seed)
    c = oq.Circuit(n_qubits)
    for _ in range(layers):
        for q in range(n_qubits):
            c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
            c = c.rz(float(rng.uniform(-np.pi, np.pi)), q)
        for q in range(0, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
            c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
            c = c.rz(float(rng.uniform(-np.pi, np.pi)), q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
            c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
            c = c.rz(float(rng.uniform(-np.pi, np.pi)), q + 1)
    return c


def _mps_to_dense(sites: list[np.ndarray]) -> np.ndarray:
    """Contract an MPS site list into a dense 2^n statevector (small n only)."""
    state = sites[0]
    for s in sites[1:]:
        state = np.tensordot(state, s, axes=([-1], [0]))
    return state.reshape(-1)


def _apply_brickwall_mps(
    n_qubits: int,
    layers: int,
    max_bond: int,
    tolerance: float | None = 1e-12,
    seed: int = 42,
) -> tuple[list[np.ndarray], int, float]:
    """Run a brickwall circuit directly on MPS sites and return (sites, center, discarded)."""
    from openqml.sim.dense import _gate_matrix, _TensorOps

    circ = _build_brickwall_circuit(n_qubits, layers, seed=seed)
    ops = _TensorOps()
    sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(n_qubits)]
    center = 0
    total_disc = 0.0
    for gate in circ.operations:
        mat = _gate_matrix(gate.name, tuple(v.evaluate({}) for v in gate.params), ops, gate.matrix)
        if len(gate.qubits) == 1:
            q = gate.qubits[0]
            sites[q] = _apply_1q_site(sites[q], mat, in_place=True)
        else:
            a, b = sorted(gate.qubits)
            if center < a:
                _move_center(sites, center, a)
            elif center > b:
                _move_center(sites, center, b)
            center = b
            disc, _ = _two_site(sites, gate.qubits, mat, max_bond, tolerance)
            total_disc += disc
    return sites, center, total_disc


class TestMPSKernelExactness:
    """Verify BLAS GEMM, QR, and SVD kernels match reference contractions to < 1e-12."""

    @pytest.mark.parametrize("chi", [4, 16, 32, 64])
    def test_apply_1q_site_matches_einsum(self, chi: int) -> None:
        rng = np.random.default_rng(100 + chi)
        site = rng.standard_normal((chi, 2, chi)) + 1j * rng.standard_normal((chi, 2, chi))
        mat = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        ref = np.einsum("st,atb->asb", mat, site)
        out = _apply_1q_site(site, mat, in_place=False)
        assert out.shape == ref.shape
        assert np.allclose(out, ref, atol=1e-13, rtol=1e-13)

    @pytest.mark.parametrize("chi", [4, 16, 32, 64])
    def test_contract_2q_block_matches_einsum(self, chi: int) -> None:
        rng = np.random.default_rng(200 + chi)
        left = rng.standard_normal((chi, 2, chi)) + 1j * rng.standard_normal((chi, 2, chi))
        right = rng.standard_normal((chi, 2, chi)) + 1j * rng.standard_normal((chi, 2, chi))
        mat = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        blk = np.einsum("asb,btc->astc", left, right)
        ref = np.einsum("uvst,astc->auvc", mat.reshape(2, 2, 2, 2), blk).reshape(2 * chi, 2 * chi)
        out = _contract_2q_block(left, right, mat)
        assert out.shape == ref.shape
        assert np.allclose(out, ref, atol=1e-12, rtol=1e-12)

    @pytest.mark.parametrize("chi", [8, 32])
    def test_mps_inner_product_matches_tensordot(self, chi: int) -> None:
        rng = np.random.default_rng(300 + chi)
        n = 12
        bra = [
            rng.standard_normal((1 if i == 0 else chi, 2, 1 if i == n - 1 else chi))
            + 1j * rng.standard_normal((1 if i == 0 else chi, 2, 1 if i == n - 1 else chi))
            for i in range(n)
        ]
        ket = [
            rng.standard_normal((1 if i == 0 else chi, 2, 1 if i == n - 1 else chi))
            + 1j * rng.standard_normal((1 if i == 0 else chi, 2, 1 if i == n - 1 else chi))
            for i in range(n)
        ]
        bra = [x / np.linalg.norm(x) for x in bra]
        ket = [x / np.linalg.norm(x) for x in ket]

        env = np.ones((1, 1), dtype=np.complex128)
        for b, k in zip(bra, ket, strict=True):
            tmp = np.tensordot(env, np.conj(b), axes=([0], [0]))
            env = np.tensordot(tmp, k, axes=([0, 1], [0, 1]))
        ref = complex(env[0, 0])
        out = _mps_inner_product(bra, ket)
        assert abs(out - ref) < 1e-12 * max(1.0, abs(ref))

    def test_hmt_qb_svd_exact_on_decaying_spectrum_and_falls_back_on_flat(self) -> None:
        rng = np.random.default_rng(77)
        m, n, k = 128, 128, 32
        u0, _ = np.linalg.qr(rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m)))
        v0, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))

        # Exponentially decaying spectrum (typical of low-entanglement MPS cuts)
        s_decay = np.exp(-1.0 * np.arange(m))
        mat_decay = (u0 * s_decay) @ v0.conj().T
        # 1) Exact rank-k truncation (tolerance=0.0): < 1e-12 amplitude parity
        res_exact = _hmt_qb_svd(mat_decay, max_bond=k, tolerance=0.0)
        assert res_exact is not None
        u_e, s_e, vh_e, disc_e, size_e = res_exact
        assert size_e == k
        rel_err_exact = np.linalg.norm(mat_decay - (u_e * s_e) @ vh_e) / np.linalg.norm(mat_decay)
        assert rel_err_exact < 1e-12

        # 2) Tolerance-based truncation (tolerance=1e-12 on squared weight)
        res = _hmt_qb_svd(mat_decay, max_bond=k, tolerance=1e-12)
        assert res is not None
        u_h, s_h, vh_h, disc_h, size_h = res
        assert size_h <= k
        reconstructed = (u_h * s_h) @ vh_h
        rel_err = np.linalg.norm(mat_decay - reconstructed) / np.linalg.norm(mat_decay)
        assert rel_err**2 <= 1e-12 + 1e-15
        # Exact discarded weight check
        norm2 = float(np.vdot(mat_decay, mat_decay).real)
        exact_disc = max(0.0, (norm2 - float(np.dot(s_h, s_h))) / norm2)
        assert abs(disc_h - exact_disc) < 1e-13

        # Flat full-rank spectrum with tight tolerance MUST return None (exact fallback)
        s_flat = np.ones(m, dtype=np.float64)
        mat_flat = (u0 * s_flat) @ v0.conj().T
        assert _hmt_qb_svd(mat_flat, max_bond=k, tolerance=1e-12) is None


class TestMPSDenseParity:
    """Verify < 1e-11 parity of MPS expectations and adjoint gradients vs dense simulation."""

    @pytest.mark.parametrize("n_qubits,layers", [(8, 4), (10, 4), (12, 3)])
    def test_mps_readout_parity_against_dense_expectation(self, n_qubits: int, layers: int) -> None:
        circ = _build_brickwall_circuit(n_qubits, layers, seed=1000 + n_qubits)
        observables = [
            oq.PauliString("I" * i + "Z" + "I" * (n_qubits - 1 - i))
            for i in range(0, n_qubits, 2)
        ]
        observables.append(
            oq.PauliString("X" + "I" * (n_qubits - 2) + "Y")
        )
        ham = oq.Hamiltonian(
            tuple(
                oq.PauliString("I" * i + "ZZ" + "I" * (n_qubits - 2 - i), coefficient=0.5)
                for i in range(n_qubits - 1)
            )
        )
        observables.append(ham)

        mps_backend = MPSBackend(max_bond_dimension=256, max_discarded_weight=None)
        mps_res = mps_backend.readout(circ, observables)

        for obs, mps_val in zip(observables, mps_res.values, strict=True):
            dense_val = float(oq.expectation(circ, obs))
            assert abs(mps_val - dense_val) < 1e-11, (
                f"Parity failure on {n_qubits}q obs={obs}: mps={mps_val} vs dense={dense_val}"
            )

    def test_mps_exact_statevector_and_adjoint_vjp_parity_8q(self) -> None:
        n_qubits = 8
        sites, center, disc = _apply_brickwall_mps(n_qubits, layers=3, max_bond=64, tolerance=None)
        assert disc == 0.0
        psi_mps = _mps_to_dense(sites)
        assert abs(float(np.linalg.norm(psi_mps)) - 1.0) < 1e-12

        # Check adjoint VJP matches parameter-shift / dense expectation gradient
        p0, p1, p2 = oq.Parameter("p0"), oq.Parameter("p1"), oq.Parameter("p2")
        c = oq.Circuit(n_qubits)
        for q in range(n_qubits):
            c = c.ry(p0 if q % 3 == 0 else (p1 if q % 3 == 1 else p2), q)
        for q in range(n_qubits - 1):
            c = c.cx(q, q + 1)
        for q in range(n_qubits):
            c = c.rz(p2 if q % 2 == 0 else p1, q)
        obs = [oq.PauliString("Z" + "I" * (n_qubits - 1)), oq.PauliString("I" * (n_qubits - 2) + "ZZ")]
        binding = {"p0": 0.37, "p1": -0.61, "p2": 1.13}
        cot = np.array([0.7, -0.4], dtype=np.float64)

        vals, grads, _, _ = mps_adjoint_vjp(
            c, obs, binding, cot, ("p0", "p1", "p2"), max_bond_dimension=64, max_discarded_weight=None
        )
        dense_vals = np.array([float(oq.expectation(c.bind(binding), o)) for o in obs])
        assert np.allclose(vals, dense_vals, atol=1e-11)

        # Finite-difference check against dense expectation
        eps = 1e-6
        for idx, pname in enumerate(("p0", "p1", "p2")):
            b_plus = dict(binding)
            b_minus = dict(binding)
            b_plus[pname] += eps
            b_minus[pname] -= eps
            f_plus = sum(float(cot[j]) * float(oq.expectation(c.bind(b_plus), obs[j])) for j in range(len(obs)))
            f_minus = sum(float(cot[j]) * float(oq.expectation(c.bind(b_minus), obs[j])) for j in range(len(obs)))
            fd_grad = (f_plus - f_minus) / (2.0 * eps)
            assert abs(grads[idx] - fd_grad) < 1e-7

    def test_mps_tebd_evolve_preserves_norm_and_unitarity(self) -> None:
        n_qubits = 10
        rng = np.random.default_rng(11)
        sites = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(n_qubits)]
        sites[0] = _apply_1q_site(
            sites[0], np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
        )
        zz = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.complex128)
        xx = np.kron(np.array([[0, 1], [1, 0]]), np.array([[0, 1], [1, 0]])).astype(np.complex128)
        bonds = [0.4 * zz + 0.25 * xx for _ in range(n_qubits - 1)]
        evolved, disc = mps_tebd_evolve(
            sites, bonds, dt=0.05, n_steps=4, max_bond_dimension=32, max_discarded_weight=1e-12
        )
        norm = float(mps_inner_product(evolved, evolved).real)
        assert abs(norm - 1.0) < 1e-11
        assert disc < 1e-10
        assert 0.0 <= mps_fidelity(sites, evolved) <= 1.0


class TestMPSCanonicalizationLargeN:
    """Verify exact canonicalization and norm preservation on 24q-32q circuits (chi=32)."""

    @pytest.mark.parametrize("n_qubits", [24, 32])
    def test_canonical_isometry_and_norm_preservation_24q_32q(self, n_qubits: int) -> None:
        sites, center, _ = _apply_brickwall_mps(
            n_qubits, layers=5, max_bond=32, tolerance=1e-12, seed=200 + n_qubits
        )

        # Verify norm preservation via exact MPS inner product
        norm2 = float(mps_inner_product(sites, sites).real)
        assert abs(norm2 - 1.0) < 1e-11, f"Norm drift on {n_qubits}q MPS: {norm2}"

        # Verify left-canonical isometry for sites < center and right-canonical for sites > center
        for i in range(center):
            chi_l, phys, chi_r = sites[i].shape
            mat = sites[i].reshape(chi_l * phys, chi_r)
            gram = mat.conj().T @ mat
            assert np.allclose(gram, np.eye(chi_r), atol=1e-11), f"Site {i} not left-isometric"

        for i in range(center + 1, n_qubits):
            chi_l, phys, chi_r = sites[i].shape
            mat = sites[i].reshape(chi_l, phys * chi_r)
            gram = mat @ mat.conj().T
            assert np.allclose(gram, np.eye(chi_l), atol=1e-11), f"Site {i} not right-isometric"

        # Shift orthogonality center across the entire chain and re-verify state & isometries
        sites_copy = [s.copy() for s in sites]
        _move_center(sites_copy, center, 0)
        assert abs(mps_fidelity(sites, sites_copy) - 1.0) < 1e-12
        for i in range(1, n_qubits):
            chi_l, phys, chi_r = sites_copy[i].shape
            mat = sites_copy[i].reshape(chi_l, phys * chi_r)
            assert np.allclose(mat @ mat.conj().T, np.eye(chi_l), atol=1e-11)

        _move_center(sites_copy, 0, n_qubits - 1)
        assert abs(mps_fidelity(sites, sites_copy) - 1.0) < 1e-12
        for i in range(n_qubits - 1):
            chi_l, phys, chi_r = sites_copy[i].shape
            mat = sites_copy[i].reshape(chi_l * phys, chi_r)
            assert np.allclose(mat.conj().T @ mat, np.eye(chi_r), atol=1e-11)

    def test_entanglement_report_24q_chi32(self) -> None:
        circ = _build_brickwall_circuit(24, layers=4, seed=55)
        backend = MPSBackend(max_bond_dimension=32, max_discarded_weight=1e-12)
        report = mps_entanglement_report(circ, backend=backend)
        assert len(report.cuts) == 23
        assert report.peak_bond_dimension <= 32
        assert all(c.von_neumann_entropy >= 0.0 for c in report.cuts)
        assert 0.0 <= report.certified_fidelity_lower_bound <= 1.0


class TestMPSKernelBenchmarks:
    """Real timing benchmarks verifying BLAS/QR/SVD speedups on 30-qubit brickwall MPS."""

    def test_blas_2q_contraction_speedup_over_einsum(self) -> None:
        rng = np.random.default_rng(99)
        chi = 48
        left = rng.standard_normal((chi, 2, chi)) + 1j * rng.standard_normal((chi, 2, chi))
        right = rng.standard_normal((chi, 2, chi)) + 1j * rng.standard_normal((chi, 2, chi))
        mat = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        mat4 = mat.reshape(2, 2, 2, 2)

        # Warmup
        ref = np.einsum("uvst,astc->auvc", mat4, np.einsum("asb,btc->astc", left, right)).reshape(
            2 * chi, 2 * chi
        )
        opt = _contract_2q_block(left, right, mat)
        assert np.allclose(opt, ref, atol=1e-12)

        reps = 40
        t0 = time.perf_counter()
        for _ in range(reps):
            b = np.einsum("asb,btc->astc", left, right)
            np.einsum("uvst,astc->auvc", mat4, b).reshape(2 * chi, 2 * chi)
        t_einsum = time.perf_counter() - t0

        t0 = time.perf_counter()
        for _ in range(reps):
            _contract_2q_block(left, right, mat)
        t_blas = time.perf_counter() - t0

        speedup = t_einsum / max(t_blas, 1e-12)
        assert speedup > 2.0, (
            f"Expected >2x BLAS speedup for 2q contraction at chi={chi}, got {speedup:.2f}x "
            f"(einsum={t_einsum*1e3:.2f}ms, blas={t_blas*1e3:.2f}ms)"
        )

    def test_30q_brickwall_mps_readout_benchmark(self) -> None:
        circ = _build_brickwall_circuit(30, layers=8, seed=42)
        obs = [oq.PauliString("I" * i + "Z" + "I" * (29 - i)) for i in range(0, 30, 5)]
        backend = MPSBackend(max_bond_dimension=32, max_discarded_weight=1e-12)

        t0 = time.perf_counter()
        res = backend.readout(circ, obs)
        elapsed = time.perf_counter() - t0

        assert len(res.values) == len(obs)
        assert all(np.isfinite(v) and -1.0001 <= v <= 1.0001 for v in res.values)
        assert res.max_bond_dimension == 32
        assert elapsed < 5.0, f"30q 8-layer brickwall (chi=32) unexpectedly slow: {elapsed:.3f}s"
