"""Correctness and performance tests for qLDPC codes and BP+OSD decoding."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from openqml.errors import ResourceError, ValidationError
from openqml.interop.qldpc import (
    BivariateBicycleCode,
    BPOSDDecoder,
    BPOSDResult,
    CSSCode,
    _gf2_invert,
    _gf2_matmul,
    _gf2_nullspace,
    _gf2_quotient_basis,
    _gf2_rank,
    _gf2_rref,
    compile_qldpc_syndrome_circuit,
)


@pytest.mark.parametrize("method", ["min_sum", "sum_product"])
def test_native_bp_matches_python_on_irregular_checks_and_keeps_batch_order(method):
    from openqml.sim import _rust

    if _rust.tanner_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    matrix = np.asarray(
        [
            [0, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 0, 1, 0, 0],
            [1, 0, 1, 1, 0, 1, 0],
            [0, 1, 0, 1, 0, 0, 1],
        ],
        dtype=np.uint8,
    )
    rng = np.random.default_rng(114)
    errors = (rng.random((1600, matrix.shape[1])) < 0.23).astype(np.uint8)
    syndromes = (errors @ matrix.T) & 1
    syndromes[::101, 0] = 1
    probabilities = np.asarray([0.01, 0.05, 0.13, 0.65, 0.21, 0.31, 0.11])
    options = dict(bp_method=method, max_iter=5, osd_order=1)
    reference = BPOSDDecoder(matrix, backend="python", **options)
    native = BPOSDDecoder(matrix, backend="rust", **options)
    prior = reference._compute_channel_llrs(None, probabilities)
    old = reference._run_bp_batch(syndromes, prior)
    new = native._run_bp_batch(syndromes, prior)
    serial = BPOSDDecoder(matrix, backend="rust", workers=1, **options)._run_bp_batch(
        syndromes, prior
    )
    for independent, parallel in zip(serial, new, strict=True):
        np.testing.assert_array_equal(independent, parallel)
    for a, b in zip(old[:3], new[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(old[3], new[3], atol=1e-12)
    # Row zero is an impossible detector event and must remain a failed OSD result.
    bad, good = native.decode_batch(syndromes[:2], channel_probs=probabilities)
    assert bad.used_osd and not bad.syndrome_satisfied
    assert good.syndrome_satisfied
    np.testing.assert_array_equal((matrix @ good.correction) & 1, syndromes[1])
    assert "_numpy_layout" not in native.__dict__
    probabilities[0] = np.nextafter(0.0, 1.0)
    assert np.all(
        np.isfinite(native.decode(syndromes[1], channel_probs=probabilities).llr_posterior)
    )


def _ref_gf2_rref(matrix: np.ndarray, max_col: int | None = None) -> tuple[np.ndarray, list[int]]:
    """Naive byte-matrix GF(2) RREF reference."""
    mat = np.array(matrix, dtype=np.uint8, copy=True) & 1
    rows, cols = mat.shape
    limit = cols if max_col is None else min(cols, max_col)
    pivots: list[int] = []
    row = 0
    for col in range(limit):
        if row >= rows:
            break
        nz = np.nonzero(mat[row:, col])[0]
        if nz.size == 0:
            continue
        p = row + int(nz[0])
        if p != row:
            mat[[row, p]] = mat[[p, row]]
        mask = mat[:, col] == 1
        mask[row] = False
        if np.any(mask):
            mat[mask] ^= mat[row]
        pivots.append(col)
        row += 1
    return mat, pivots


def _ref_gf2_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Naive int64 GF(2) matrix multiplication reference."""
    return ((a.astype(np.int64) @ b.astype(np.int64)) & 1).astype(np.uint8)


def _ref_bp_decode(
    h_matrix: np.ndarray,
    syndrome: np.ndarray,
    prior_llr: np.ndarray,
    *,
    max_iter: int,
    bp_method: str,
    ms_scaling_factor: float,
) -> tuple[np.ndarray, bool, int, np.ndarray]:
    """Reference per-check loop BP implementation for equivalence verification."""
    m, n = h_matrix.shape
    ec, ev = np.nonzero(h_matrix)
    num_edges = ec.size
    if num_edges == 0:
        hard = (prior_llr < 0.0).astype(np.uint8)
        return hard, bool(not np.any(syndrome)), 0, prior_llr.copy()

    groups = [np.nonzero(ec == c)[0] for c in range(m)]
    syn_signs = np.where(syndrome == 0, 1.0, -1.0)
    q_v2c = prior_llr[ev].copy()
    r_c2v = np.zeros(num_edges, dtype=np.float64)
    posterior = prior_llr.copy()
    hard = np.zeros(n, dtype=np.uint8)

    for iteration in range(1, max_iter + 1):
        if bp_method == "min_sum":
            for c, edges in enumerate(groups):
                deg = edges.size
                if deg == 0:
                    continue
                msgs = q_v2c[edges]
                abs_msgs = np.abs(msgs)
                signs = np.where(msgs >= 0.0, 1.0, -1.0)
                total_sign = syn_signs[c] * float(np.prod(signs))
                if deg == 1:
                    r_c2v[edges[0]] = syn_signs[c] * ms_scaling_factor * 50.0
                    continue
                first_idx = int(np.argmin(abs_msgs))
                min1 = abs_msgs[first_idx]
                tmp = abs_msgs.copy()
                tmp[first_idx] = np.inf
                min2 = float(np.min(tmp))
                mags = np.full(deg, min1, dtype=np.float64)
                mags[first_idx] = min2
                r_c2v[edges] = ms_scaling_factor * (total_sign * signs) * mags
        else:
            tanh_vals = np.tanh(np.clip(0.5 * q_v2c, -18.0, 18.0))
            for c, edges in enumerate(groups):
                deg = edges.size
                if deg == 0:
                    continue
                vals = tanh_vals[edges]
                if deg == 1:
                    r_c2v[edges[0]] = syn_signs[c] * 36.0
                    continue
                prefix = np.ones(deg, dtype=np.float64)
                suffix = np.ones(deg, dtype=np.float64)
                for i in range(1, deg):
                    prefix[i] = prefix[i - 1] * vals[i - 1]
                for i in range(deg - 2, -1, -1):
                    suffix[i] = suffix[i + 1] * vals[i + 1]
                prod_excl = np.clip(syn_signs[c] * prefix * suffix, -1.0 + 1e-12, 1.0 - 1e-12)
                r_c2v[edges] = 2.0 * np.arctanh(prod_excl)

        posterior = prior_llr.copy()
        np.add.at(posterior, ev, r_c2v)
        hard = (posterior < 0.0).astype(np.uint8)
        if np.array_equal(_ref_gf2_matmul(h_matrix, hard), syndrome):
            return hard, True, iteration, posterior
        q_v2c = np.clip(posterior[ev] - r_c2v, -50.0, 50.0)

    return hard, False, max_iter, posterior


def _steane_code() -> CSSCode:
    h = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    return CSSCode(h, h, distance=3, name="Steane[[7,1,3]]")


def _hypergraph_product(h1: np.ndarray, h2: np.ndarray) -> CSSCode:
    """Construct a Hypergraph Product CSS code from two classical parity-check matrices."""
    r1, n1 = h1.shape
    r2, n2 = h2.shape
    i_n1 = np.eye(n1, dtype=np.uint8)
    i_n2 = np.eye(n2, dtype=np.uint8)
    i_r1 = np.eye(r1, dtype=np.uint8)
    i_r2 = np.eye(r2, dtype=np.uint8)
    hx = np.hstack([np.kron(h1, i_n2), np.kron(i_r1, h2.T)]).astype(np.uint8)
    hz = np.hstack([np.kron(i_n1, h2), np.kron(h1.T, i_r2)]).astype(np.uint8)
    return CSSCode(hx, hz)


def test_lazy_imports_clean_subprocess() -> None:
    """Importing openqml.interop.qldpc must not eagerly import heavy ML frameworks."""
    code = (
        "import sys; "
        "import openqml, openqml.interop, openqml.interop.qldpc; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = sorted(forbidden.intersection(sys.modules)); "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (5, 7),
        (16, 64),
        (32, 65),
        (72, 144),
        (256, 256),
        (260, 410),
    ],
)
def test_gf2_rref_rank_nullspace_equivalence(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(100 + shape[0] * 7 + shape[1])
    mat = rng.integers(0, 2, size=shape, dtype=np.uint8)

    rref_got, piv_got = _gf2_rref(mat)
    rref_ref, piv_ref = _ref_gf2_rref(mat)
    assert piv_got == piv_ref
    assert np.array_equal(rref_got, rref_ref)
    assert _gf2_rank(mat) == len(piv_ref)

    ns = _gf2_nullspace(mat)
    assert ns.shape == (shape[1] - len(piv_ref), shape[1])
    if ns.shape[0] > 0:
        assert not np.any(_ref_gf2_matmul(mat, ns.T))
        assert _gf2_rank(ns) == ns.shape[0]


def test_gf2_invert_and_matmul_equivalence() -> None:
    rng = np.random.default_rng(2026)
    for n in (1, 7, 32, 64, 65, 130):
        while True:
            m = rng.integers(0, 2, size=(n, n), dtype=np.uint8)
            if _gf2_rank(m) == n:
                break
        m_inv = _gf2_invert(m)
        eye = np.eye(n, dtype=np.uint8)
        assert np.array_equal(_gf2_matmul(m, m_inv), eye)
        assert np.array_equal(_gf2_matmul(m_inv, m), eye)
        assert np.array_equal(_gf2_matmul(m, m_inv), _ref_gf2_matmul(m, m_inv))

        vec = rng.integers(0, 2, size=n, dtype=np.uint8)
        assert np.array_equal(_gf2_matmul(m, vec), _ref_gf2_matmul(m, vec))

    # Singular matrix raises ValidationError
    singular = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(ValidationError):
        _gf2_invert(singular)


def test_gf2_quotient_basis_properties() -> None:
    gross = BivariateBicycleCode(
        12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0)), distance=12
    )
    ker_hz = _gf2_nullspace(gross.hz)
    qb = _gf2_quotient_basis(ker_hz, gross.hx)
    assert qb.shape == (12, 144)
    assert not np.any(_gf2_matmul(gross.hz, qb.T))
    stacked = np.vstack([gross.hx, qb])
    assert _gf2_rank(stacked) == gross.rank_x + 12


def test_css_and_bb_code_parameters_and_logicals() -> None:
    steane = _steane_code()
    assert (steane.n, steane.k, steane.d) == (7, 1, 3)

    bb72 = BivariateBicycleCode(
        6, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0)), distance=6
    )
    assert (bb72.n, bb72.k, bb72.d) == (72, 12, 6)

    gross = BivariateBicycleCode(
        12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0)), distance=12
    )
    assert (gross.n, gross.k, gross.d) == (144, 12, 12)

    bb288 = BivariateBicycleCode(12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)])
    assert (bb288.n, bb288.k) == (288, 12)

    # Hypergraph product of [7, 4, 3] Hamming code with itself -> [[58, 16]]
    h_ham = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    hgp = _hypergraph_product(h_ham, h_ham)
    assert (hgp.n, hgp.k) == (58, 16)

    for code in (steane, bb72, gross, hgp):
        lx, lz = code.logical_operators()
        assert lx.shape == (code.k, code.n)
        assert lz.shape == (code.k, code.n)
        assert not np.any(_gf2_matmul(code.hz, lx.T))
        assert not np.any(_gf2_matmul(code.hx, lz.T))
        assert np.array_equal(_gf2_matmul(lx, lz.T), np.eye(code.k, dtype=np.uint8))


def test_syndrome_single_and_batch_equivalence() -> None:
    rng = np.random.default_rng(77)
    gross = BivariateBicycleCode(
        12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0)), distance=12
    )
    ex = rng.integers(0, 2, size=(64, gross.n), dtype=np.uint8)
    ez = rng.integers(0, 2, size=(64, gross.n), dtype=np.uint8)

    sx_batch, sz_batch = gross.syndrome_batch(ex, ez)
    assert np.array_equal(sx_batch, gross.syndrome_x_batch(ez))
    assert np.array_equal(sz_batch, gross.syndrome_z_batch(ex))
    assert np.array_equal(sx_batch, _ref_gf2_matmul(ez, gross.hx.T))
    assert np.array_equal(sz_batch, _ref_gf2_matmul(ex, gross.hz.T))

    for i in range(10):
        sx_i, sz_i = gross.syndrome(ex[i], ez[i])
        assert np.array_equal(sx_i, sx_batch[i])
        assert np.array_equal(sz_i, sz_batch[i])

    # Empty batch
    empty_x, empty_z = gross.syndrome_batch(
        np.zeros((0, gross.n), dtype=np.uint8), np.zeros((0, gross.n), dtype=np.uint8)
    )
    assert empty_x.shape == (0, gross.m_x)
    assert empty_z.shape == (0, gross.m_z)


@pytest.mark.parametrize("bp_method", ["min_sum", "sum_product"])
@pytest.mark.parametrize("osd_method,osd_order", [("osd_0", 0), ("osd_cs", 1), ("osd_cs", 10)])
def test_bposd_regular_equivalence_and_batch_match(
    bp_method: str,
    osd_method: str,
    osd_order: int,
) -> None:
    gross = BivariateBicycleCode(
        12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0)), distance=12
    )
    dec = BPOSDDecoder(
        gross.hx,
        max_iter=40,
        osd_order=osd_order,
        bp_method=bp_method,
        error_rate=0.05,
        osd_method=osd_method,
    )
    rng = np.random.default_rng(314)
    errs = (rng.random((24, gross.n)) < 0.05).astype(np.uint8)
    errs[0] = 0  # include zero-syndrome fast path
    syns = gross.syndrome_x_batch(errs)

    single_results = [dec.decode(syns[i]) for i in range(syns.shape[0])]
    batch_results = dec.decode_batch(syns)
    assert len(batch_results) == len(single_results)

    prior_llr = dec._compute_channel_llrs(None, None)
    for idx, (r_single, r_batch) in enumerate(zip(single_results, batch_results, strict=True)):
        assert isinstance(r_single, BPOSDResult)
        assert r_single.syndrome_satisfied
        assert np.array_equal(_ref_gf2_matmul(gross.hx, r_single.correction), syns[idx])

        # Exact match between decode() and decode_batch()
        assert np.array_equal(r_single.correction, r_batch.correction)
        assert r_single.converged_bp == r_batch.converged_bp
        assert r_single.used_osd == r_batch.used_osd
        assert r_single.syndrome_satisfied == r_batch.syndrome_satisfied
        assert r_single.iterations == r_batch.iterations
        assert r_single.osd_order == r_batch.osd_order
        assert r_single.weight == r_batch.weight
        assert np.allclose(r_single.llr_posterior, r_batch.llr_posterior, atol=1e-11, rtol=1e-11)

        # Verify BP phase against naive reference on a subset of shots
        if idx < 6 and np.any(syns[idx]):
            ref_hard, ref_conv, ref_it, ref_post = _ref_bp_decode(
                gross.hx,
                syns[idx],
                prior_llr,
                max_iter=40,
                bp_method=bp_method,
                ms_scaling_factor=0.625,
            )
            assert r_single.converged_bp == ref_conv
            assert r_single.iterations == ref_it
            assert np.allclose(r_single.llr_posterior, ref_post, atol=1e-11, rtol=1e-11)
            if ref_conv:
                assert np.array_equal(r_single.correction, ref_hard)


@pytest.mark.parametrize("bp_method", ["min_sum", "sum_product"])
def test_bposd_irregular_matrix_with_deg0_and_deg1_equivalence(bp_method: str) -> None:
    """Irregular parity-check matrix with degree 0, 1, 2, 3, and 4 rows matches reference."""
    h_irreg = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0],  # degree 0
            [1, 0, 0, 0, 0, 0, 0, 0],  # degree 1
            [0, 1, 1, 0, 0, 0, 0, 0],  # degree 2
            [0, 0, 1, 1, 1, 0, 0, 0],  # degree 3
            [1, 0, 0, 1, 0, 1, 1, 0],  # degree 4
            [0, 1, 0, 0, 1, 0, 1, 1],  # degree 4
        ],
        dtype=np.uint8,
    )
    dec = BPOSDDecoder(
        h_irreg,
        max_iter=30,
        osd_order=4,
        bp_method=bp_method,
        error_rate=0.08,
        osd_method="osd_cs",
    )
    rng = np.random.default_rng(999)
    errs = (rng.random((12, h_irreg.shape[1])) < 0.15).astype(np.uint8)
    syns = _ref_gf2_matmul(errs, h_irreg.T)
    prior_llr = dec._compute_channel_llrs(None, None)

    batch_res = dec.decode_batch(syns)
    for i in range(syns.shape[0]):
        res = dec.decode(syns[i])
        assert res.syndrome_satisfied
        assert np.array_equal(_ref_gf2_matmul(h_irreg, res.correction), syns[i])
        assert np.array_equal(res.correction, batch_res[i].correction)
        assert res.converged_bp == batch_res[i].converged_bp
        assert res.iterations == batch_res[i].iterations

        if np.any(syns[i]):
            ref_hard, ref_conv, ref_it, ref_post = _ref_bp_decode(
                h_irreg,
                syns[i],
                prior_llr,
                max_iter=30,
                bp_method=bp_method,
                ms_scaling_factor=0.625,
            )
            assert res.converged_bp == ref_conv
            assert res.iterations == ref_it
            assert np.allclose(res.llr_posterior, ref_post, atol=1e-11, rtol=1e-11)
            if ref_conv:
                assert np.array_equal(res.correction, ref_hard)


def test_syndrome_circuit_compilation() -> None:
    bb72 = BivariateBicycleCode(
        6, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0)), distance=6
    )
    circ = compile_qldpc_syndrome_circuit(
        bb72, rounds=2, include_measurements=True, reset_ancillas=True
    )
    assert circ.num_qubits == bb72.n + bb72.m_x + bb72.m_z
    assert circ.num_clbits == 2 * (bb72.m_x + bb72.m_z)
    op_names = [op.name for op in circ.operations]
    assert op_names.count("reset") == bb72.m_x + bb72.m_z
    assert op_names.count("measure") == 2 * (bb72.m_x + bb72.m_z)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_degenerate_fault_group_changes_logical_decision(backend):
    from openqml.sim import _rust

    if backend == "rust" and _rust.tanner_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    # Two equivalent faults together have parity probability .32. Individually
    # each is less likely than the third fault, which flips a different logical bit.
    h = np.array([[1, 1, 1]], dtype=np.uint8)
    logical = np.array([[0, 0, 1]], dtype=np.uint8)
    probs = [0.2, 0.2, 0.3]
    original = BPOSDDecoder(h, backend=backend, max_iter=10)
    reduced = BPOSDDecoder(h, logical_observables=logical, backend=backend, max_iter=10)
    assert original.decode([1], channel_probs=probs).correction[2] == 1
    r = reduced.decode([1], channel_probs=probs)
    assert r.syndrome_satisfied
    assert r.correction[2] == 0
    assert r.weight == 1
    np.testing.assert_array_equal((h @ r.correction) & 1, [1])
    assert r.llr_posterior.shape == (3,)
    # Equal detectors alone must not merge logical-distinct faults.
    distinct = BPOSDDecoder(h, logical_observables=[[0, 1, 0], [1, 0, 0]], backend=backend)
    assert distinct._reduced_decoder is None
    with pytest.raises(ValidationError):
        BPOSDDecoder(h, logical_observables=[[0, 1]], backend=backend)


@pytest.mark.parametrize("method", ["min_sum", "sum_product"])
def test_degenerate_fault_batch_keeps_original_coordinates(method):
    h = np.array([[1, 1, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0], [0] * 6], dtype=np.uint8)
    logical = np.array([[0, 0, 1, 1, 1, 0]], dtype=np.uint8)
    decoder = BPOSDDecoder(
        h, logical_observables=logical, backend="python", bp_method=method, max_iter=3, osd_order=2
    )
    probs = np.array([0.1, 0.8, 0.3, 0.7, 0.15, 0.9])
    syndromes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    results = decoder.decode_batch(syndromes, channel_probs=probs)
    assert decoder.num_bits == h.shape[1]
    assert decoder._reduced_decoder.num_bits == 4
    assert decoder.decode_batch(np.empty((0, 3), dtype=np.uint8)) == []
    for i, (syn, result) in enumerate(zip(syndromes, results, strict=True)):
        single = decoder.decode(syn, channel_probs=probs)
        assert result.correction.shape == (6,)
        assert result.weight == int(result.correction.sum())
        assert result.syndrome_satisfied == (i < 3)
        np.testing.assert_array_equal(result.correction, single.correction)
        np.testing.assert_allclose(result.llr_posterior, single.llr_posterior, atol=1e-12)
        if result.syndrome_satisfied:
            np.testing.assert_array_equal((h @ result.correction) & 1, syn)


def test_fault_parity_prior_and_lift_match_exhaustive_independent_distribution():
    from itertools import product

    from openqml.interop.qldpc import _FaultParity

    p = np.array([0.12, 0.73, 0.44, 0.02])
    prior = np.log1p(-p) - np.log(p)
    parity = _FaultParity.from_prior(np.arange(p.size), prior)
    faults = np.array(list(product([0, 1], repeat=p.size)), dtype=np.uint8)
    weights = np.prod(np.where(faults, p, 1.0 - p), axis=1)
    classes = faults.sum(axis=1) % 2
    np.testing.assert_allclose(np.exp(parity.log_parity), np.bincount(classes.astype(int), weights))
    q = np.array([0.27, 0.73])
    adjusted = weights * q[classes] / np.exp(parity.log_parity[classes])
    correction, posterior = parity.lift(1, np.log(q[0] / q[1]))
    marginal = adjusted @ faults
    np.testing.assert_allclose(posterior, np.log1p(-marginal) - np.log(marginal), atol=1e-12)
    valid = faults[classes == 1]
    assert np.any(
        np.all(valid[weights[classes == 1] == max(weights[classes == 1])] == correction, axis=1)
    )
    tiny = _FaultParity.from_prior(np.arange(2), np.array([744.0, 743.0]))
    assert np.all(np.isfinite(tiny.log_parity))
    assert np.all(np.isfinite(tiny.lift(1, -700.0)[1]))


def test_osd_zero_order_respects_negative_free_bit_priors():
    decoder = BPOSDDecoder([[1, 1, 0]], backend="python")
    prior = np.array([1.0, -4.0, -2.0])
    # Force the first column to be a pivot, with bit 1 and 2 left free.
    correction, satisfied = decoder._run_osd(np.array([0], dtype=np.uint8), prior, np.arange(3))
    assert satisfied
    np.testing.assert_array_equal(correction, [1, 1, 1])
    # Naive OSD-0 fixes free bits at zero, which has higher prior energy.
    assert correction @ prior < 0.0


def test_osd_pair_candidates_stream_without_quadratic_index_arrays(monkeypatch):
    from openqml.compute import kernel

    # With both weak free columns flipped, two costly pivot faults disappear.
    h = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.uint8)
    decoder = BPOSDDecoder(h, backend="python", osd_method="osd_cs", osd_order=2)
    prior = np.array([10.0, 11.0, 1.0, 2.0])
    monkeypatch.setattr(kernel, "resolve_memory_budget_bytes", lambda: 80)

    def fail(*args, **kwargs):
        pytest.fail("OSD allocated quadratic pair indices")

    monkeypatch.setattr(np, "triu_indices", fail)
    correction, satisfied = decoder._run_osd(np.ones(2, dtype=np.uint8), prior, np.arange(4))
    if not satisfied:
        pytest.fail("Syndrome was not satisfied")
    np.testing.assert_array_equal(correction, [0, 0, 1, 1])


@pytest.mark.parametrize("method", ["min_sum", "sum_product"])
def test_ragged_tanner_layout_and_memory_tiled_batch(method, monkeypatch):
    from openqml.interop import qldpc

    rng = np.random.default_rng(55)
    matrix = np.zeros((24, 97), dtype=np.uint8)
    for row in range(1, 23):
        matrix[row, rng.choice(97, 1 + row % 5, replace=False)] = 1
    matrix[-1] = 1
    decoder = BPOSDDecoder(matrix, backend="python", bp_method=method, max_iter=7)
    layout = decoder._numpy_layout
    # Storage depends on actual incidences, not nodes * maximum degree.
    assert sum(idx.size for _, idx in layout.checks) == matrix.sum()
    assert sum(idx.size for _, idx in layout.variables) == matrix.sum()
    assert len({idx.shape[1] for _, idx in layout.checks}) > 2
    syndromes = (rng.integers(0, 2, size=(11, 97), dtype=np.uint8) @ matrix.T) & 1
    prior = decoder._compute_channel_llrs(None, rng.uniform(0.01, 0.3, 97))
    original = decoder._run_bp_batch(syndromes, prior)
    edges = int(matrix.sum())
    output_bytes = 11 * (9 * 97 + np.dtype(np.intp).itemsize + 1)
    layout_bytes = 64 * (edges + 24 + 97)
    per_shot = 128 * edges + 64 * (24 + 97)
    # Exactly two admitted rows of work at a time.
    monkeypatch.setattr(
        qldpc, "resolve_memory_budget_bytes", lambda: output_bytes + layout_bytes + 2 * per_shot
    )
    tiled = decoder._run_bp_batch(syndromes, prior)
    for expected, actual in zip(original, tiled, strict=True):
        np.testing.assert_array_equal(actual, expected)
    monkeypatch.setattr(qldpc, "resolve_memory_budget_bytes", lambda: output_bytes)
    with pytest.raises(qldpc.ResourceError, match="workspace"):
        decoder._run_bp_batch(syndromes, prior)


def test_native_tanner_worker_count_is_admitted_from_message_storage(monkeypatch):
    from openqml.compute import kernel as compute
    from openqml.sim import _rust

    native = _rust.tanner_kernel()
    if native is None:
        pytest.skip("The optional Rust library is unavailable.")
    matrix = np.ones((2, 5), dtype=np.uint8)
    decoder = BPOSDDecoder(matrix, backend="rust", bp_method="sum_product")
    shots = 8
    syndrome = np.zeros((shots, 2), dtype=np.uint8)
    prior = np.ones(5)
    output_bytes = shots * (9 * prior.size + np.dtype(np.intp).itemsize + 1)
    worker_bytes = 16 * (decoder._num_edges + 5)
    monkeypatch.setattr(
        compute, "resolve_memory_budget_bytes", lambda: output_bytes + 2 * worker_bytes
    )
    seen = []

    def record(inputs, outputs):
        seen.append(inputs._obj.workers)
        return native(inputs, outputs)

    hard, converged, _, _ = _rust.tanner_decode(
        record,
        decoder._check_ptr,
        decoder._edge_vars,
        syndrome,
        prior,
        iterations=3,
        workers=0,
        scale=0.625,
        sum_product=True,
    )
    assert seen == [2]
    assert np.all(converged) and not np.any(hard)


def test_css_irregular_high_degree_syndromes_use_actual_incidence_and_tiling(monkeypatch):
    from openqml.interop import qldpc

    matrix = np.zeros((75, 128), dtype=np.uint8)
    matrix[0, :97] = 1
    for row in range(2, 75):
        matrix[row, (row, (row * 3) % 128)] = 1
    code = CSSCode(matrix, np.zeros((1, matrix.shape[1]), dtype=np.uint8))
    batch = np.random.default_rng(46).integers(0, 2, (17, matrix.shape[1]), dtype=np.uint8)
    expected = (batch @ matrix.T) & 1
    sparse, groups = qldpc._build_sparse_check_index(matrix)
    assert sparse
    assert sum(cols.size for _, cols in groups) == np.count_nonzero(matrix)
    assert max(cols.shape[1] for _, cols in groups) == 97
    monkeypatch.setattr(qldpc, "resolve_memory_budget_bytes", lambda: expected.size + 200)
    np.testing.assert_array_equal(code.syndrome_x_batch(batch), expected)
    np.testing.assert_array_equal(code.syndrome_x(batch[0]), expected[0])


@pytest.mark.parametrize("method", ["min_sum", "sum_product"])
def test_relay_memory_bias_and_batch_selection(method):
    # A one-check two-fault problem with known first-round messages. The
    # second leg receives its bias from the preceding marginal, not its edges.
    h = np.array([[1, 1]], dtype=np.uint8)
    syndrome = np.array([[1]], dtype=np.uint8)
    prior = np.array([1.5, 2.0])
    gamma = np.array([[0.0, 0.0], [-0.5, 0.25]])
    d = BPOSDDecoder(
        h,
        backend="python",
        bp_method=method,
        ms_scaling_factor=1,
        relay_memory=gamma,
        relay_iterations=[1, 1],
        relay_solutions=2,
    )
    a, _, _, post = d._run_bp_batch(syndrome, prior)
    first = prior - prior[::-1]
    second = prior + gamma[1] * (first - prior) - prior[::-1]
    # Both legs give the same correction, so retain the first (equal cost).
    np.testing.assert_array_equal(a[0], first < 0)
    np.testing.assert_allclose(post[0], first, atol=1e-12)
    _, _, _, actual = d._run_bp_leg(
        syndrome, prior, memory=gamma[1], initial=first[None, :], limit=1
    )
    np.testing.assert_allclose(actual[0], second, atol=1e-12)


def test_relay_resolves_short_cycle_and_validates_schedule(monkeypatch):
    from openqml.interop import qldpc

    h = np.array(
        [
            [0, 0, 1, 0, 0, 1, 1],
            [0, 1, 1, 0, 1, 1, 1],
            [0, 1, 0, 0, 1, 0, 0],
            [0, 1, 1, 0, 0, 1, 0],
        ],
        dtype=np.uint8,
    )
    syndrome = [1, 1, 0, 1]
    probabilities = [0.239, 0.046, 0.246, 0.029, 0.039, 0.266, 0.228]
    memory = [
        [0] * 7,
        [-0.694, -0.001, 0.344, 0.647, 0.684, 0.721, -0.658],
        [0.461, 0.730, 0.153, 0.293, -0.078, 0.533, -0.553],
    ]
    base = BPOSDDecoder(h, backend="python", max_iter=2).decode(
        syndrome, channel_probs=probabilities
    )
    assert not base.converged_bp
    result = BPOSDDecoder(
        h, backend="python", relay_memory=memory, relay_iterations=(2, 4, 4)
    ).decode(syndrome, channel_probs=probabilities)
    assert result.converged_bp and not result.used_osd
    np.testing.assert_array_equal((h @ result.correction) & 1, syndrome)

    for kwargs in (
        dict(relay_memory=[]),
        dict(relay_memory=[float("nan")]),
        dict(relay_memory=np.zeros((2, 8))),
        dict(relay_memory=[0], relay_iterations=[1, 2]),
        dict(relay_memory=[0], relay_solutions=2),
        dict(relay_iterations=[1]),
    ):
        with pytest.raises(ValidationError, match="relay"):
            BPOSDDecoder(h, backend="python", **kwargs)

    decoder = BPOSDDecoder(h, backend="python", relay_memory=memory)
    prior = decoder._compute_channel_llrs(None, probabilities)
    monkeypatch.setattr(qldpc, "resolve_memory_budget_bytes", lambda: 100)
    with pytest.raises(qldpc.ResourceError, match="Relay BP workspace"):
        decoder._run_bp_batch(np.array([syndrome], dtype=np.uint8), prior)


@pytest.mark.parametrize("method", ["min_sum", "sum_product"])
def test_native_relay_matches_python(method):
    from openqml.sim import _rust

    if _rust.tanner_relay_kernel() is None:
        pytest.skip("The Rust relay kernel is unavailable.")
    rng = np.random.default_rng(917)
    h = (rng.random((8, 19)) < 0.25).astype(np.uint8)
    h[0] = 0
    h[1] = 0
    h[1, 3] = 1
    syndromes = (rng.integers(0, 2, (200, 19), dtype=np.uint8) @ h.T) & 1
    syndromes[::11, 0] = 1
    probabilities = rng.uniform(0.01, 0.8, 19)
    memory = rng.uniform(-0.7, 0.8, (5, 19))
    memory[0] = 0
    options = dict(
        bp_method=method, relay_memory=memory, relay_iterations=[3, 3, 5, 2, 7], relay_solutions=3
    )
    py = BPOSDDecoder(h, backend="python", **options)
    prior = py._compute_channel_llrs(None, probabilities)
    reference = py._run_bp_batch(syndromes, prior)
    for workers in (1, None):
        native = BPOSDDecoder(h, backend="rust", workers=workers, **options)
        actual = native._run_bp_batch(syndromes, prior)
        for a, b in zip(reference[:3], actual[:3], strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(actual[3], reference[3], atol=2e-11)
        assert "_numpy_layout" not in native.__dict__


def test_lsd_local_growth_merges_clusters_and_honors_reliability():
    from openqml.interop.qldpc import _lsd_zero

    # Two unsatisfied checks share one low-cost fault, while an independent
    # third check needs its own fault. An empty check is unreachable.
    h = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=np.uint8)
    decoder = BPOSDDecoder(h, backend="python", osd_method="lsd_0")
    syn = np.array([1, 1, 1, 0], dtype=np.uint8)
    prior = np.ones(4)
    post = np.array([-2.0, 1.0, 2.0, 0.0])
    result, valid = decoder._run_lsd(syn, prior, post)
    np.testing.assert_array_equal(result, [1, 0, 0, 1])
    if not valid:
        pytest.fail("Reachable syndrome was not solved.")
    result, valid = decoder._run_lsd(syn ^ [0, 0, 0, 1], prior, post)
    if valid:
        pytest.fail("Unreachable syndrome was reported as solved.")
    with pytest.raises(ResourceError, match="workspace"):
        _lsd_zero(decoder._check_ptr, decoder._edge_vars, syn, np.arange(4), 1)
    with pytest.raises(ValidationError, match="osd_order"):
        BPOSDDecoder(h, backend="python", osd_method="lsd_0", osd_order=1)


def test_lsd_random_reachable_syndromes_and_native_parity():
    from openqml.sim import _rust

    rng = np.random.default_rng(528)
    for m, n in [(9, 17), (37, 65), (51, 129)]:
        h = (rng.random((m, n)) < 3 / m).astype(np.uint8)
        python = BPOSDDecoder(h, backend="python", osd_method="lsd_0", max_iter=1)
        native = (
            BPOSDDecoder(h, backend="rust", osd_method="lsd_0", max_iter=1)
            if _rust.tanner_lsd_kernel() is not None
            else None
        )
        syndromes = (rng.integers(0, 2, size=(10, n), dtype=np.uint8) @ h.T) & 1
        prior = rng.normal(0.5, 1.0, n)
        probs = 1 / (1 + np.exp(prior))
        batch = python.decode_batch(syndromes, channel_probs=probs)
        seen_lsd = False
        for syndrome, result in zip(syndromes, batch, strict=True):
            direct = python.decode(syndrome, channel_probs=probs)
            np.testing.assert_array_equal(result.correction, direct.correction)
            np.testing.assert_array_equal(h @ result.correction & 1, syndrome)
            if not result.syndrome_satisfied or result.used_osd:
                pytest.fail("LSD fallback reporting is inconsistent.")
            seen_lsd |= result.used_lsd
            post = rng.normal(size=n)
            expected, satisfied = python._run_lsd(syndrome, prior, post)
            if not satisfied:
                pytest.fail("Reachable syndrome not solved by localized elimination.")
            if native is not None:
                actual, valid = native._run_lsd(syndrome, prior, post)
                if not valid:
                    pytest.fail("Native LSD failed on a reachable syndrome.")
                np.testing.assert_array_equal(actual, expected)
        if not seen_lsd:
            pytest.fail("Test did not exercise the post-BP path.")
