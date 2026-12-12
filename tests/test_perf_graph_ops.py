"""Correctness and performance tests for openqml.qml.graph_ops."""

from __future__ import annotations

import math
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest
import scipy.sparse as sp

from openqml.errors import ValidationError
from openqml.qml.graph_ops import (
    QuantumGraphOperator,
    QuantumSpectralDiffusionLayer,
    build_graph_state_circuit,
    build_ising_hamiltonian,
    build_maxcut_hamiltonian,
    build_qaoa_graph_circuit,
    build_torch_quantum_graph_conv,
    edge_color_layers,
)


def _make_sparse_graph(n: int, avg_deg: int = 6, seed: int = 42):
    """Return deduplicated undirected edges (E, 2), positive weights (E,), and CSR adjacency."""
    rng = np.random.default_rng(seed)
    m = (n * avg_deg) // 2
    u = rng.integers(0, n, size=m)
    v = rng.integers(0, n, size=m)
    mask = u != v
    u, v = u[mask], v[mask]
    a = np.minimum(u, v)
    b = np.maximum(u, v)
    pairs = np.unique(np.stack([a, b], axis=1), axis=0)
    w = rng.uniform(0.2, 1.0, size=pairs.shape[0])
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.concatenate([w, w])
    adj_csr = sp.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
    return pairs, w, adj_csr


def _reference_message_pass(op: QuantumGraphOperator, x, times, weights, bias=None, res_w=None):
    X = np.asarray(x, dtype=np.float64)
    unbatched = X.ndim == 2
    if unbatched:
        X = X[None, :, :]
    t_vec = np.asarray(times, dtype=np.float64).reshape(-1)
    W = np.asarray(weights, dtype=np.float64)
    P = op.transition_kernel(t_vec)
    out = np.zeros((X.shape[0], op.num_nodes, W.shape[2]), dtype=np.float64)
    for s in range(t_vec.shape[0]):
        out += np.einsum("ij,bjf,fo->bio", P[s], X, W[s])
    if res_w is not None:
        out += np.einsum("bjf,fo->bjo", X, res_w)
    if bias is not None:
        out += np.asarray(bias, dtype=np.float64).reshape(1, 1, -1)
    return out[0] if unbatched else out


def _reference_message_pass_vjp(op: QuantumGraphOperator, grad_out, x, times, weights):
    X = np.asarray(x, dtype=np.float64)
    G = np.asarray(grad_out, dtype=np.float64)
    unbatched = X.ndim == 2
    if unbatched:
        X = X[None, :, :]
        G = G[None, :, :]
    t_vec = np.asarray(times, dtype=np.float64).reshape(-1)
    W = np.asarray(weights, dtype=np.float64)
    P, dP = op.transition_kernel(t_vec, return_jacobian=True)
    grad_x = np.zeros_like(X)
    grad_t = np.zeros_like(t_vec)
    grad_w = np.zeros_like(W)
    for s in range(t_vec.shape[0]):
        PX = np.einsum("ij,bjf->bif", P[s], X)
        grad_w[s] = np.einsum("bif,bio->fo", PX, G)
        GW = np.einsum("bio,fo->bif", G, W[s])
        grad_x += np.einsum("ij,bif->bjf", P[s], GW)
        dPX = np.einsum("ij,bjf->bif", dP[s], X)
        grad_t[s] = float(np.sum(dPX * GW))
    return {
        "x": grad_x[0] if unbatched else grad_x,
        "times": grad_t,
        "weights": grad_w,
    }


def _reference_dense_chebyshev_ctqw(adj_dense: np.ndarray, features: np.ndarray, t: float, k_min: int):
    from scipy.special import jv

    a = np.maximum(0.5 * (adj_dense + adj_dense.T), 0.0)
    n = a.shape[0]
    deg = np.sum(a, axis=1)
    isolated = deg <= 1e-12
    inv_sqrt = np.where(isolated, 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    norm_adj = (inv_sqrt[:, None] * a) * inv_sqrt[None, :]
    lap = np.diag((~isolated).astype(np.float64)) - norm_adj
    l_tilde = lap - np.eye(n, dtype=np.float64)

    x = np.asarray(features, dtype=np.complex128)
    single = x.ndim == 1
    if single:
        x = x[:, None]
    k_max = (
        k_min
        if t == 0.0
        else max(k_min, int(math.ceil(abs(t) + 6.0 * (abs(t) ** (1.0 / 3.0)) + 12)))
    )
    ks = np.arange(k_max + 1)
    coeffs = np.exp(-1j * t) * np.where(ks == 0, 1.0, 2.0) * ((-1j) ** ks) * jv(ks, t)
    t_prev = x
    acc = coeffs[0] * t_prev
    if k_max >= 1:
        t_cur = l_tilde @ x
        acc = acc + coeffs[1] * t_cur
        for k in range(2, k_max + 1):
            t_next = 2.0 * (l_tilde @ t_cur) - t_prev
            acc = acc + coeffs[k] * t_next
            t_prev, t_cur = t_cur, t_next
    return acc[:, 0] if single else acc


class TestLazyImports:
    def test_no_eager_ml_framework_imports(self) -> None:
        code = (
            "import sys\n"
            "import openqml\n"
            "import openqml.qml\n"
            "import openqml.qml.graph_ops\n"
            "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}\n"
            "loaded = forbidden.intersection(sys.modules)\n"
            "assert not loaded, f'Unexpected eager imports: {sorted(loaded)}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


class TestQuantumGraphOperatorEquivalence:
    @pytest.mark.parametrize("f_in,f_out", [(12, 8), (8, 12), (10, 10)])
    @pytest.mark.parametrize("batched", [True, False])
    def test_message_pass_and_vjp_exact_parity(self, f_in: int, f_out: int, batched: bool) -> None:
        _, _, adj_csr = _make_sparse_graph(40, avg_deg=6, seed=17)
        adj_dense = adj_csr.toarray()
        op = QuantumGraphOperator(adj_dense)
        op_sparse = QuantumGraphOperator(adj_csr)
        assert np.max(np.abs(op.spectrum.eigenvalues - op_sparse.spectrum.eigenvalues)) < 1e-13

        rng = np.random.default_rng(100 + f_in * 7 + f_out)
        times = np.array([0.25, 1.1, 2.7, 5.0])
        shape_x = (5, 40, f_in) if batched else (40, f_in)
        shape_g = (5, 40, f_out) if batched else (40, f_out)
        x = rng.standard_normal(shape_x)
        w = rng.standard_normal((len(times), f_in, f_out))
        g = rng.standard_normal(shape_g)
        res_w = rng.standard_normal((f_in, f_out))
        bias = rng.standard_normal(f_out)

        out = op.message_pass(x, times, w, bias=bias, residual_weight=res_w)
        ref = _reference_message_pass(op, x, times, w, bias=bias, res_w=res_w)
        assert float(np.max(np.abs(out - ref))) < 1e-13

        vjp = op.message_pass_vjp(g, x, times, w)
        vjp_ref = _reference_message_pass_vjp(op, g, x, times, w)
        assert float(np.max(np.abs(vjp["x"] - vjp_ref["x"]))) < 1e-13
        assert float(np.max(np.abs(vjp["times"] - vjp_ref["times"]))) < 1e-13
        assert float(np.max(np.abs(vjp["weights"] - vjp_ref["weights"]))) < 1e-13

    def test_propagator_and_transition_kernel_properties(self) -> None:
        _, _, adj_csr = _make_sparse_graph(32, avg_deg=5, seed=23)
        op = QuantumGraphOperator(adj_csr.toarray())
        times = np.array([0.0, 0.7, 3.5, 15.0])
        U = op.propagator(times)
        assert U.shape == (4, 32, 32)
        for s in range(len(times)):
            gram = U[s].conj().T @ U[s]
            assert float(np.max(np.abs(gram - np.eye(32)))) < 1e-13

        P, dP = op.transition_kernel(times, return_jacobian=True)
        assert float(np.max(np.abs(P - (U.real**2 + U.imag**2)))) < 1e-14
        # Doubly stochastic: row and column sums equal 1
        assert float(np.max(np.abs(P.sum(axis=2) - 1.0))) < 1e-13
        assert float(np.max(np.abs(P.sum(axis=1) - 1.0))) < 1e-13
        # Finite-difference check on dP/dt
        eps = 1e-6
        P_p = op.transition_kernel(times + eps)
        P_m = op.transition_kernel(times - eps)
        assert float(np.max(np.abs(dP - (P_p - P_m) / (2.0 * eps)))) < 1e-8

        # Empty times edge case
        assert op.propagator([]).shape == (0, 32, 32)
        empty_p, empty_dp = op.transition_kernel([], return_jacobian=True)
        assert empty_p.shape == (0, 32, 32) and empty_dp.shape == (0, 32, 32)

    @pytest.mark.parametrize("f_in,f_out", [(10, 6), (6, 10)])
    def test_torch_quantum_graph_conv_matches_numpy_fwd_and_bwd(self, f_in: int, f_out: int) -> None:
        torch = pytest.importorskip("torch")
        _, _, adj_csr = _make_sparse_graph(24, avg_deg=5, seed=31)
        op = QuantumGraphOperator(adj_csr.toarray())
        init_times = (0.3, 1.2, 2.6)
        layer = build_torch_quantum_graph_conv(op, f_in, f_out, init_times=init_times)

        rng = np.random.default_rng(77 + f_in)
        x_np = rng.standard_normal((4, 24, f_in))
        g_np = rng.standard_normal((4, 24, f_out))
        w_np = layer.weights.detach().numpy().copy()
        b_np = layer.bias.detach().numpy().copy()

        x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        y_t = layer(x_t)
        y_np = op.message_pass(x_np, np.array(init_times), w_np, bias=b_np)
        assert float(np.max(np.abs(y_t.detach().numpy() - y_np))) < 1e-13

        (y_t * torch.tensor(g_np, dtype=torch.float64)).sum().backward()
        vjp = op.message_pass_vjp(g_np, x_np, np.array(init_times), w_np)
        assert float(np.max(np.abs(x_t.grad.numpy() - vjp["x"]))) < 1e-13
        assert float(np.max(np.abs(layer.times.grad.numpy() - vjp["times"]))) < 1e-13
        assert float(np.max(np.abs(layer.weights.grad.numpy() - vjp["weights"]))) < 1e-13


class TestQuantumSpectralDiffusionLayer:
    @pytest.mark.parametrize("n", [20, 80, 1000])
    def test_sparse_vs_dense_and_from_edges_exact_equivalence(self, n: int) -> None:
        edges, weights, adj_csr = _make_sparse_graph(n, avg_deg=6, seed=40 + n)
        rng = np.random.default_rng(90 + n)
        x_real = rng.standard_normal((n, 6))
        x_cplx = rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4))

        layer_csr = QuantumSpectralDiffusionLayer(adj_csr, chebyshev_order=24)
        layer_edges = QuantumSpectralDiffusionLayer.from_edges(n, edges, weights, chebyshev_order=24)

        psi_csr = layer_csr.evolve_ctqw(x_real, 2.3)
        psi_edges = layer_edges.evolve_ctqw(x_real, 2.3)
        assert float(np.max(np.abs(psi_csr - psi_edges))) < 1e-13

        # Unitary norm invariance at all scales including N=1000
        assert abs(float(np.linalg.norm(psi_csr)) - float(np.linalg.norm(x_real))) < 1e-12

        # Complex features match between CSR and from_edges
        psi_c1 = layer_csr.evolve_ctqw(x_cplx, -1.7)
        psi_c2 = layer_edges.evolve_ctqw(x_cplx, -1.7)
        assert float(np.max(np.abs(psi_c1 - psi_c2))) < 1e-13
        assert abs(float(np.linalg.norm(psi_c1)) - float(np.linalg.norm(x_cplx))) < 1e-12

        # Dense reference comparison on N <= 80 and exact sparse-vs-dense on N=1000
        if n <= 80:
            adj_dense = adj_csr.toarray()
            ref_real = _reference_dense_chebyshev_ctqw(adj_dense, x_real, 2.3, 24)
            ref_cplx = _reference_dense_chebyshev_ctqw(adj_dense, x_cplx, -1.7, 24)
            assert float(np.max(np.abs(psi_csr - ref_real))) < 1e-13
            assert float(np.max(np.abs(psi_c1 - ref_cplx))) < 1e-13
            assert float(np.max(np.abs(layer_csr.laplacian - QuantumSpectralDiffusionLayer(adj_dense).laplacian))) < 1e-14
        else:
            layer_dense = QuantumSpectralDiffusionLayer(adj_csr.toarray(), chebyshev_order=24)
            psi_dense = layer_dense.evolve_ctqw(x_real, 2.3)
            assert float(np.max(np.abs(psi_csr - psi_dense))) < 1e-13

    def test_multiscale_shared_basis_matches_individual_evolve(self) -> None:
        _, _, adj_csr = _make_sparse_graph(120, avg_deg=6, seed=55)
        layer = QuantumSpectralDiffusionLayer(adj_csr, chebyshev_order=24)
        rng = np.random.default_rng(56)
        times = (0.0, 0.5, 1.8, 4.2)

        for x in (
            rng.standard_normal(120),
            rng.standard_normal((120, 5)),
            rng.standard_normal((120, 3)) + 1j * rng.standard_normal((120, 3)),
        ):
            ms = layer.multiscale_interference_features(x, times)
            blocks = []
            for t in times:
                psi = layer.evolve_ctqw(x, t)
                if psi.ndim == 1:
                    psi = psi[:, None]
                blocks.append(psi.real)
                blocks.append(psi.imag)
            ref = np.concatenate(blocks, axis=-1)
            assert ms.shape == ref.shape
            assert float(np.max(np.abs(ms - ref))) < 1e-13

    def test_isolated_nodes_and_self_loops_sparse_from_edges(self) -> None:
        edges = np.array([[0, 1], [1, 2], [0, 0]], dtype=np.int64)
        weights = np.array([1.0, 2.0, 0.5], dtype=np.float64)
        # Node 3 and 4 are isolated
        adj_dense = np.zeros((5, 5), dtype=np.float64)
        adj_dense[0, 1] = adj_dense[1, 0] = 1.0
        adj_dense[1, 2] = adj_dense[2, 1] = 2.0
        adj_dense[0, 0] = 0.5

        layer_edges = QuantumSpectralDiffusionLayer.from_edges(5, edges, weights, chebyshev_order=24)
        layer_dense = QuantumSpectralDiffusionLayer(adj_dense, chebyshev_order=24)
        assert float(np.max(np.abs(layer_edges.laplacian - layer_dense.laplacian))) < 1e-14
        assert float(np.max(np.abs(layer_edges.l_tilde - layer_dense.l_tilde))) < 1e-14

        x = np.eye(5, dtype=np.float64)
        assert float(np.max(np.abs(layer_edges.evolve_ctqw(x, 1.9) - layer_dense.evolve_ctqw(x, 1.9)))) < 1e-13

    def test_sparse_validation_errors(self) -> None:
        bad_neg = sp.csr_matrix(np.array([[0.0, -1.0], [-1.0, 0.0]]))
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(bad_neg)
        bad_bool = sp.csr_matrix(np.array([[False, True], [True, False]]))
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(bad_bool)
        bad_rect = sp.csr_matrix(np.ones((2, 3)))
        with pytest.raises(ValidationError):
            QuantumSpectralDiffusionLayer(bad_rect)


class TestGraphCircuitsAndSparseHamiltonians:
    def test_edge_color_layers_valid_matching_and_vizing_depth(self) -> None:
        edges, _, _ = _make_sparse_graph(2000, avg_deg=6, seed=81)
        layers = edge_color_layers(2000, edges)
        seen = []
        for layer in layers:
            layer_edges = edges[layer]
            verts = layer_edges.ravel()
            # No vertex appears twice in the same color layer
            assert verts.size == np.unique(verts).size
            seen.append(layer)
        all_idx = np.sort(np.concatenate(seen))
        assert np.array_equal(all_idx, np.arange(edges.shape[0]))
        deg = np.bincount(edges.ravel(), minlength=2000)
        max_deg = int(deg.max())
        assert len(layers) <= max_deg + 1

    def test_graph_state_circuit_exact_statevector_and_stabilizers(self) -> None:
        from openqml.sim.dense import statevector

        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 4]], dtype=np.int64)
        c_col = build_graph_state_circuit(5, edges, color_edges=True)
        c_raw = build_graph_state_circuit(5, edges, color_edges=False)
        assert c_col.num_qubits == 5
        assert len(c_col.operations) == 5 + len(edges)

        sv_col = statevector(c_col)
        sv_raw = statevector(c_raw)
        assert float(np.max(np.abs(sv_col - sv_raw))) < 1e-14

        # Verify graph-state amplitudes: 2^{-n/2} * (-1)^{sum_{(u,v) in E} x_u x_v}
        expected = np.empty(1 << 5, dtype=np.complex128)
        scale = 1.0 / math.sqrt(1 << 5)
        for state in range(1 << 5):
            parity = 0
            for u, v in edges:
                bu = (state >> (4 - int(u))) & 1
                bv = (state >> (4 - int(v))) & 1
                parity ^= bu & bv
            expected[state] = -scale if parity else scale
        assert float(np.max(np.abs(sv_col - expected))) < 1e-14

    def test_qaoa_graph_circuit_colored_vs_uncolored_exact_parity(self) -> None:
        from openqml.sim.dense import statevector

        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [0, 2]], dtype=np.int64)
        weights = np.array([0.7, 1.3, 0.5, 1.1, 0.9, 1.4], dtype=np.float64)
        gammas = [0.35, 0.72]
        betas = [0.41, 0.28]

        c_col = build_qaoa_graph_circuit(5, edges, gammas, betas, weights=weights, color_edges=True)
        c_raw = build_qaoa_graph_circuit(5, edges, gammas, betas, weights=weights, color_edges=False)
        assert len(c_col.operations) == 5 + 2 * (len(edges) + 5)

        sv_col = statevector(c_col)
        sv_raw = statevector(c_raw)
        assert float(np.max(np.abs(sv_col - sv_raw))) < 1e-13

    def test_maxcut_and_ising_hamiltonians_exact_diagonal_energies(self) -> None:
        edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2]], dtype=np.int64)
        weights = np.array([1.2, 0.8, 1.5, 0.6, 2.0], dtype=np.float64)
        fields = np.array([0.4, -0.3, 0.0, 0.9], dtype=np.float64)

        h_mc = build_maxcut_hamiltonian(4, edges, weights=weights)
        h_is = build_ising_hamiltonian(4, edges, weights=weights, fields=fields)
        assert h_mc.num_qubits == 4
        assert h_is.num_qubits == 4
        assert len(h_mc.terms) == 1 + len(edges)
        assert len(h_is.terms) == len(edges) + 3  # field[2] == 0 skipped

        # Verify exact energy across all 2^4 bitstrings
        for state in range(1 << 4):
            bits = [(state >> (3 - q)) & 1 for q in range(4)]
            spins = [1.0 - 2.0 * b for b in bits]

            mc_ref = sum(w for (u, v), w in zip(edges, weights) if bits[u] != bits[v])
            mc_eval = sum(
                term.coefficient * math.prod(spins[q] for q, _ in term.sites)
                for term in h_mc.terms
            )
            assert abs(mc_eval - mc_ref) < 1e-13

            is_ref = sum(w * spins[u] * spins[v] for (u, v), w in zip(edges, weights)) + sum(
                f * spins[q] for q, f in enumerate(fields)
            )
            is_eval = sum(
                term.coefficient * math.prod(spins[q] for q, _ in term.sites)
                for term in h_is.terms
            )
            assert abs(is_eval - is_ref) < 1e-13

    def test_unlimited_qubit_2000_node_scaling(self) -> None:
        n = 2000
        edges, weights, _ = _make_sparse_graph(n, avg_deg=6, seed=99)
        fields = np.ones(n, dtype=np.float64) * 0.1

        c_gs = build_graph_state_circuit(n, edges, color_edges=True)
        assert c_gs.num_qubits == n
        assert len(c_gs.operations) == n + len(edges)

        c_qaoa = build_qaoa_graph_circuit(n, edges, [0.4], [0.2], weights=weights)
        assert c_qaoa.num_qubits == n
        assert len(c_qaoa.operations) == 2 * n + len(edges)

        h_mc = build_maxcut_hamiltonian(n, edges, weights=weights)
        assert h_mc.num_qubits == n
        assert len(h_mc.terms) == 1 + len(edges)

        h_is = build_ising_hamiltonian(n, edges, weights=weights, fields=fields)
        assert h_is.num_qubits == n
        assert len(h_is.terms) == len(edges) + n


class TestGraphOpsPerformance:
    @staticmethod
    def _median_ms(fn, repeats: int = 5) -> float:
        fn()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return statistics.median(times) * 1000.0

    def test_sparse_chebyshev_ctqw_beats_dense_reference(self) -> None:
        n = 500
        _, _, adj_csr = _make_sparse_graph(n, avg_deg=6, seed=201)
        adj_dense = adj_csr.toarray()
        rng = np.random.default_rng(202)
        x = rng.standard_normal((n, 8))

        qsdl = QuantumSpectralDiffusionLayer(adj_csr, chebyshev_order=24)
        t_opt = self._median_ms(lambda: qsdl.evolve_ctqw(x, 2.0), repeats=5)
        t_ref = self._median_ms(lambda: _reference_dense_chebyshev_ctqw(adj_dense, x, 2.0, 24), repeats=3)
        assert t_opt < t_ref / 5.0, f"Expected >=5x speedup at N={n}, got opt={t_opt:.2f}ms vs ref={t_ref:.2f}ms"

    def test_message_pass_blas_beats_einsum_reference(self) -> None:
        n = 100
        _, _, adj_csr = _make_sparse_graph(n, avg_deg=6, seed=203)
        op = QuantumGraphOperator(adj_csr.toarray())
        _ = op.spectrum
        rng = np.random.default_rng(204)
        times = np.array([0.25, 1.0, 2.5, 4.0])
        x = rng.standard_normal((8, n, 16))
        w = rng.standard_normal((4, 16, 16))

        t_opt = self._median_ms(lambda: op.message_pass(x, times, w), repeats=5)
        t_ref = self._median_ms(lambda: _reference_message_pass(op, x, times, w), repeats=3)
        assert t_opt < t_ref / 3.0, f"Expected >=3x speedup on message_pass, got opt={t_opt:.2f}ms vs ref={t_ref:.2f}ms"

    def test_2000_node_sparse_diffusion_under_budget(self) -> None:
        n = 2000
        edges, weights, _ = _make_sparse_graph(n, avg_deg=6, seed=205)
        rng = np.random.default_rng(206)
        x = rng.standard_normal((n, 8))

        qsdl = QuantumSpectralDiffusionLayer.from_edges(n, edges, weights, chebyshev_order=24)
        t_ev = self._median_ms(lambda: qsdl.evolve_ctqw(x, 2.0), repeats=5)
        t_ms = self._median_ms(
            lambda: qsdl.multiscale_interference_features(x, (0.5, 1.5, 3.0, 5.0)), repeats=5
        )
        assert t_ev < 250.0, f"2000-node evolve_ctqw too slow: {t_ev:.2f} ms"
        assert t_ms < 500.0, f"2000-node multiscale_interference_features too slow: {t_ms:.2f} ms"
