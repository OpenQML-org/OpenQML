"""Syndrome-preserving, higher-order local decoding and native ABI parity."""

import os

import numpy as np
import pytest

from openqml.errors import BackendError, ResourceError, ValidationError
from openqml.interop.qldpc import BPOSDDecoder, _lsd_zero
from openqml.sim import _rust

H = np.array(
    [
        [1, 1, 1, 0, 1, 1, 1],
        [0, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 1, 1, 0, 0],
        [1, 0, 1, 1, 1, 0, 1],
    ],
    dtype=np.uint8,
)
SYNDROME = np.array([1, 0, 1, 0], dtype=np.uint8)
ORDER = np.array([5, 1, 3, 6, 4, 0, 2], dtype=np.intp)
COSTS = np.array([15, 10, 2, 18, 9, 6, 19], dtype=float)


def csr(h):
    return np.r_[0, np.cumsum(h.sum(axis=1), dtype=np.intp)], np.nonzero(h)[1]


def refine(h, syndrome, order, costs, k, *, limit=None, backend="python"):
    offsets, variables = csr(h)
    if backend == "rust":
        kernel = _rust.tanner_lsd_refine_kernel() if k else _rust.tanner_lsd_kernel()
        return _rust.tanner_lsd(
            kernel,
            offsets,
            variables,
            syndrome,
            order,
            10**7,
            costs=costs,
            refine_order=k,
            max_trials=limit,
        )
    return _lsd_zero(
        offsets,
        variables,
        syndrome,
        order,
        10**7,
        costs=costs,
        refine_order=k,
        max_trials=limit,
    )


@pytest.fixture(params=["python", "rust"])
def backend(request):
    if request.param == "rust" and _rust.tanner_lsd_refine_kernel() is None:
        if os.environ.get("OPENQML_REQUIRE_RUST") == "1":
            pytest.fail("Fresh Rust library is required for LSD refinement tests.")
        pytest.skip("Fresh LSD refinement Rust symbol is unavailable locally.")
    return request.param


def test_orders_strictly_improve_cost(backend):
    outcomes = [refine(H, SYNDROME, ORDER, COSTS, k, backend=backend) for k in range(4)]
    assert [x @ COSTS for x in outcomes[:3]] == [37, 31, 17]
    assert outcomes[3] @ COSTS <= 17
    for correction in outcomes:
        np.testing.assert_array_equal(H @ correction % 2, SYNDROME)
    with pytest.raises(ResourceError, match="trial budget"):
        refine(H, SYNDROME, ORDER, COSTS, 2, limit=1, backend=backend)


def test_two_clusters_share_trial_budget(backend):
    h = np.zeros((8, 14), dtype=np.uint8)
    h[:4, :7] = H
    h[4:, 7:] = H
    s, order, costs = np.tile(SYNDROME, 2), np.r_[ORDER, ORDER + 7], np.tile(COSTS, 2)
    result = refine(h, s, order, costs, 2, backend=backend)
    assert result @ costs == 34
    np.testing.assert_array_equal(h @ result % 2, s)
    # Each component has three independent null generators, hence six
    # trials at order two. Seven trials cover one component, not both.
    with pytest.raises(ResourceError, match="trial budget"):
        refine(h, s, order, costs, 2, limit=7, backend=backend)


def test_random_syndromes_preserved_and_cost_monotone(backend):
    rng = np.random.default_rng(128)
    for _ in range(60):
        h = rng.integers(0, 2, (6, 11), dtype=np.uint8)
        syndrome = h @ rng.integers(0, 2, 11, dtype=np.uint8) % 2
        costs = rng.uniform(0, 8, size=11)
        order = rng.permutation(11)
        corrections = [refine(h, syndrome, order, costs, k, backend=backend) for k in (0, 1, 2)]
        for c in corrections:
            np.testing.assert_array_equal(h @ c % 2, syndrome)
        assert corrections[2] @ costs <= corrections[1] @ costs + 1e-12
        assert corrections[1] @ costs <= corrections[0] @ costs + 1e-12
        if backend == "rust":
            np.testing.assert_array_equal(corrections[2], refine(h, syndrome, order, costs, 2))


def test_public_decoder_negative_priors_and_batch(backend):
    h = np.array(
        [
            [0, 1, 1, 0, 1, 0, 1, 0, 0],
            [0, 0, 0, 1, 0, 1, 1, 0, 0],
            [1, 0, 1, 0, 1, 1, 0, 0, 0],
            [0, 1, 1, 1, 1, 0, 1, 1, 0],
            [1, 0, 0, 0, 1, 1, 1, 0, 0],
        ],
        dtype=np.uint8,
    )
    s = np.array([0, 1, 1, 0, 0], dtype=np.uint8)
    p = np.array([0.39761, 0.25304, 0.66947, 0.63931, 0.25765, 0.31486, 0.46787, 0.10389, 0.45095])
    prior = np.log1p(-p) - np.log(p)
    values = []
    for k in range(3):
        decoder = BPOSDDecoder(h, max_iter=1, osd_method="lsd_cs", osd_order=k, backend=backend)
        result = decoder.decode(s, channel_probs=p)
        assert result.used_lsd and not result.used_osd and not result.converged_bp
        assert result.osd_order == k and result.syndrome_satisfied
        np.testing.assert_array_equal(h @ result.correction % 2, s)
        batch = decoder.decode_batch(np.stack([s, s]), channel_probs=p)
        for b in batch:
            np.testing.assert_array_equal(b.correction, result.correction)
            assert b.used_lsd and b.osd_order == k
        values.append(result.correction @ prior)
    assert values[2] < values[1] < values[0]


def test_refinement_argument_validation():
    with pytest.raises(ValidationError, match="requires osd_order=0"):
        BPOSDDecoder(H, osd_method="lsd_0", osd_order=2)
    with pytest.raises(ValidationError, match="requires osd_method"):
        BPOSDDecoder(H, lsd_max_trials=3)
    with pytest.raises(ValidationError):
        BPOSDDecoder(H, osd_method="lsd_cs", lsd_max_trials=0)
    if _rust.tanner_lsd_refine_kernel() is None and _rust.tanner_kernel() is not None:
        with pytest.raises(BackendError, match="Rust LSD"):
            BPOSDDecoder(H, backend="rust", osd_method="lsd_cs", osd_order=2)


def test_native_batch_reuses_graph_and_preserves_per_row_order():
    if _rust.tanner_lsd_batch_kernel() is None:
        if os.environ.get("OPENQML_REQUIRE_RUST") == "1":
            pytest.fail("Fresh Rust batch LSD symbol is required.")
        pytest.skip("Fresh Rust batch LSD symbol unavailable.")
    rng = np.random.default_rng(112)
    offsets, variables = csr(H)
    errors = rng.integers(0, 2, (17, H.shape[1]), dtype=np.uint8)
    residuals = errors @ H.T % 2
    orders = np.stack([rng.permutation(H.shape[1]) for _ in errors])
    for k in (0, 1, 2):
        expected = np.stack(
            [
                refine(H, syndrome, order, COSTS, k, backend="rust")
                for syndrome, order in zip(residuals, orders, strict=True)
            ]
        )
        for workers in (1, 2, 4):
            actual = _rust.tanner_lsd_batch(
                offsets,
                variables,
                residuals,
                orders,
                10**7,
                workers=workers,
                costs=COSTS,
                refine_order=k,
            )
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual @ H.T % 2, residuals)
    invalid = orders.copy()
    invalid[3, 0] = invalid[3, 1]
    with pytest.raises(ValidationError):
        _rust.tanner_lsd_batch(offsets, variables, residuals, invalid, 10**7, workers=4)
    with pytest.raises(ResourceError, match="workspace"):
        _rust.tanner_lsd_batch(offsets, variables, residuals, orders, 10, workers=4)
    with pytest.raises(ResourceError, match="trial budget"):
        _rust.tanner_lsd_batch(
            offsets,
            variables,
            np.tile(SYNDROME, (4, 1)),
            np.tile(ORDER, (4, 1)),
            10**7,
            workers=4,
            costs=COSTS,
            refine_order=2,
            max_trials=1,
        )
