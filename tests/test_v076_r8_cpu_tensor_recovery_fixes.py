"""Regression tests for Round-8 CPU Tensor Network, HPC Batch, and Runtime Recovery fixes."""

from __future__ import annotations

import numpy as np
import pytest

import openqml.sim.dense as dense
from openqml import Circuit, Hamiltonian, Parameter, PauliString
from openqml.autodiff.adjoint import adjoint_vjp
from openqml.errors import ValidationError
from openqml.runtime.recovery import BackendJobError, PendingBatch
from openqml.sim.hpc_batch import HPCBatchSimulator
from openqml.sim.tensor_net import TensorNetworkSimulator
from openqml.sim.tensor_ops import cp_als_decompose, mode_n_product, ncon_contract
from openqml.sim.tensor_train import (
    TensorTrainOperator,
    TensorTrainState,
    tt_expectation,
    tt_from_dense,
)

# ---------------------------------------------------------------------------
# 1. Multi-scale MPO compression in TensorTrainOperator.from_pauli_sum
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("large_scale", [1e15, 1e16])
def test_mpo_from_pauli_sum_preserves_small_terms_under_extreme_scale_ratio(
    large_scale: float,
) -> None:
    """Multi-scale Pauli sums must not annihilate smaller-scale terms during MPO compression."""
    c = Circuit(3).h(0).h(1)
    ham = Hamiltonian((PauliString("ZZI", large_scale), PauliString("XXI", 1.0)))
    ref = float(dense.expectations(c, [ham])[0])
    assert np.isclose(ref, 1.0, atol=1e-12)

    psi = tt_from_dense(dense.statevector(c))
    mpo = TensorTrainOperator.from_pauli_sum(3, ham)
    got = tt_expectation(psi, mpo)
    assert abs(got.imag) < 1e-12
    assert abs(got.real - 1.0) < 1e-12
    assert abs(got.real - ref) < 1e-12


def test_mpo_from_pauli_sum_multi_scale_with_intra_bucket_compression() -> None:
    """Terms within a scale bucket compress while terms in separate buckets remain exact."""
    c = Circuit(3).h(0).h(1)
    terms = [(1e15, "ZZI"), (1e15, "ZXI"), (1.0, "XXI")]
    mpo = TensorTrainOperator.from_pauli_sum(3, terms)
    psi = tt_from_dense(dense.statevector(c))
    # <++0| ZZI |++0> = 0, <++0| ZXI |++0> = 0, <++0| XXI |++0> = 1.0
    got = tt_expectation(psi, mpo)
    assert abs(got.real - 1.0) < 1e-12
    assert abs(got.imag) < 1e-12
    # Bucket 1 (ZZI + ZXI = Z \otimes (Z+X) \otimes I) compresses to bond dim 1;
    # Bucket 2 (XXI) has bond dim 1; direct sum has bond dims (2, 2).
    assert mpo.bond_dims == (2, 2)


def test_mpo_from_pauli_sum_normal_ising_still_compresses_bond_dims() -> None:
    """Normal single-scale Hamiltonians retain minimal compressed MPO bond dimensions."""
    n = 6
    terms = [(1.0, "I" * i + "ZZ" + "I" * (n - 2 - i)) for i in range(n - 1)] + [
        (0.5, "I" * i + "X" + "I" * (n - 1 - i)) for i in range(n)
    ]
    mpo = TensorTrainOperator.from_pauli_sum(n, terms)
    assert mpo.max_bond_dim <= 3

    c = Circuit(n).h(0).ry(0.4, 1).cx(0, 1).cx(1, 2).rx(0.7, 3).cx(2, 3).cx(3, 4).cx(4, 5)
    ham = Hamiltonian([PauliString(p, coeff) for coeff, p in terms])
    ref = float(dense.expectations(c, [ham])[0])
    psi = tt_from_dense(dense.statevector(c))
    got = tt_expectation(psi, mpo)
    assert abs(got.real - ref) < 1e-12


# ---------------------------------------------------------------------------
# 2. Finiteness & positive-dimension validation in tensor_train.py
# ---------------------------------------------------------------------------


def test_tensor_train_state_rejects_non_finite_and_zero_dim_cores() -> None:
    for bad_val in (np.nan, np.inf, -np.inf):
        core = np.array([[[1.0], [bad_val]]], dtype=np.complex128)
        with pytest.raises(ValidationError, match="finite"):
            TensorTrainState([core])

    # Zero physical dimension
    with pytest.raises(ValidationError):
        TensorTrainState([np.zeros((1, 0, 1), dtype=np.complex128)])

    # Zero internal bond dimension
    with pytest.raises(ValidationError):
        TensorTrainState(
            [
                np.zeros((1, 2, 0), dtype=np.complex128),
                np.zeros((0, 2, 1), dtype=np.complex128),
            ]
        )


def test_tensor_train_operator_rejects_non_finite_and_zero_dim_cores() -> None:
    for bad_val in (np.nan, np.inf, -np.inf):
        core = np.zeros((1, 2, 2, 1), dtype=np.complex128)
        core[0, 0, 0, 0] = bad_val
        with pytest.raises(ValidationError, match="finite"):
            TensorTrainOperator([core])

    # Zero physical dimension
    with pytest.raises(ValidationError):
        TensorTrainOperator([np.zeros((1, 0, 0, 1), dtype=np.complex128)])

    # Zero internal bond dimension
    with pytest.raises(ValidationError):
        TensorTrainOperator(
            [
                np.zeros((1, 2, 2, 0), dtype=np.complex128),
                np.zeros((0, 2, 2, 1), dtype=np.complex128),
            ]
        )


@pytest.mark.parametrize(
    "bad_coeff",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        complex(1.0, float("inf")),
        complex(float("nan"), 0.0),
    ],
)
def test_from_pauli_sum_rejects_non_finite_coefficients(bad_coeff: float | complex) -> None:
    with pytest.raises(ValidationError, match="finite"):
        TensorTrainOperator.from_pauli_sum(2, [(bad_coeff, "ZI")])


def test_from_pauli_sum_rejects_overflow_on_duplicate_merge() -> None:
    with pytest.raises(ValidationError, match="finite"):
        TensorTrainOperator.from_pauli_sum(2, [(1e308, "ZI"), (1e308, "ZI")])


def test_tt_from_dense_rejects_non_finite_single_and_multi_qubit() -> None:
    for vec in (
        np.array([1.0, np.nan], dtype=np.complex128),
        np.array([np.inf, 0.0], dtype=np.complex128),
        np.array([0.0, -np.inf], dtype=np.float64),
        np.array([1.0, 0.0, np.nan, 0.0], dtype=np.complex128),
    ):
        with pytest.raises(ValidationError, match="finite"):
            tt_from_dense(vec)


# ---------------------------------------------------------------------------
# 3. cp_als_decompose with seed=None when unfolding width < rank
# ---------------------------------------------------------------------------


def test_cp_als_decompose_seed_none_when_unfolding_width_less_than_rank() -> None:
    arr = np.random.default_rng(0).normal(size=(5, 2))
    weights, factors, rel_err = cp_als_decompose(arr, rank=4)
    assert weights.shape == (4,)
    assert len(factors) == 2
    assert factors[0].shape == (5, 4)
    assert factors[1].shape == (2, 4)
    assert np.isfinite(rel_err)
    assert rel_err < 1e-6

    # Also verify 3D and complex tensors with unfolding width < rank
    arr3 = np.random.default_rng(1).normal(size=(6, 2, 2))
    w3, f3, err3 = cp_als_decompose(arr3, rank=5)
    assert w3.shape == (5,)
    assert [f.shape for f in f3] == [(6, 5), (2, 5), (2, 5)]
    assert np.isfinite(err3)

    rng = np.random.default_rng(2)
    arr_c = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
    wc, fc, errc = cp_als_decompose(arr_c, rank=4)
    assert wc.shape == (4,)
    assert [f.shape for f in fc] == [(5, 4), (2, 4)]
    assert np.isfinite(errc)


# ---------------------------------------------------------------------------
# 4. Zero-sized tensor contractions and mode-n products
# ---------------------------------------------------------------------------


def test_ncon_contract_handles_zero_sized_tensors() -> None:
    out = ncon_contract(
        [np.zeros((2, 3, 0)), np.zeros((3, 0, 4))],
        [[-1, 1, 2], [1, 2, -2]],
    )
    assert out.shape == (2, 4)
    assert np.array_equal(out, np.zeros((2, 4)))

    # Zero-sized free axis
    out2 = ncon_contract(
        [np.zeros((0, 3, 2)), np.zeros((3, 2, 4))],
        [[-1, 1, 2], [1, 2, -2]],
    )
    assert out2.shape == (0, 4)

    # Zero-sized contracted axis with empty right free shape
    out3 = ncon_contract(
        [np.zeros((2, 3, 0)), np.zeros((3, 0))],
        [[-1, 1, 2], [1, 2]],
    )
    assert out3.shape == (2,)
    assert np.array_equal(out3, np.zeros((2,)))


def test_mode_n_product_handles_zero_sized_tensors() -> None:
    # Mode 0 (first axis)
    out0 = mode_n_product(np.zeros((0, 3, 4)), np.zeros((2, 0)), mode=0)
    assert out0.shape == (2, 3, 4)
    assert np.array_equal(out0, np.zeros((2, 3, 4)))

    # Last axis
    out_last = mode_n_product(np.zeros((3, 4, 0)), np.zeros((2, 0)), mode=2)
    assert out_last.shape == (3, 4, 2)
    assert np.array_equal(out_last, np.zeros((3, 4, 2)))

    # Middle axis
    out_mid = mode_n_product(np.zeros((3, 0, 4)), np.zeros((2, 0)), mode=1)
    assert out_mid.shape == (3, 2, 4)
    assert np.array_equal(out_mid, np.zeros((3, 2, 4)))

    # 1D tensor
    out_1d = mode_n_product(np.zeros((0,)), np.zeros((2, 0)), mode=0)
    assert out_1d.shape == (2,)
    assert np.array_equal(out_1d, np.zeros((2,)))


# ---------------------------------------------------------------------------
# 5. Domain-violation validation in HPCBatchSimulator.vjp_batch
# ---------------------------------------------------------------------------


def test_hpc_batch_vjp_validates_domain_before_empty_derivatives_and_zero_cotangents() -> None:
    x = Parameter("x")
    sim = HPCBatchSimulator()

    # Singular gate expression with empty parameters list (not any(derivatives))
    c_div = Circuit(1).rx(1.0 / x, 0)
    with pytest.raises(ValidationError, match="undefined|finite"):
        sim.vjp_batch(c_div, [{"x": 0.0}], "Z", [[1.0]], parameters=[])
    with pytest.raises(ValidationError, match="undefined|finite"):
        adjoint_vjp(c_div, [PauliString("Z")], {"x": 0.0}, [[1.0]], parameters=[])

    # Singular gate expression on a zero-cotangent row
    with pytest.raises(ValidationError, match="undefined|finite"):
        sim.vjp_batch(c_div, [{"x": 1.0}, {"x": 0.0}], "Z", [[1.0], [0.0]], parameters=["x"])
    with pytest.raises(ValidationError, match="undefined|finite"):
        sim.vjp_batch(c_div, [{"x": 0.0}], "Z", [[0.0]], parameters=["x"])

    # Log domain error on zero-cotangent row
    c_log = Circuit(1).ry(x.log(), 0)
    with pytest.raises(ValidationError, match="undefined|finite"):
        sim.vjp_batch(c_log, [{"x": -1.0}], "Z", [[0.0]], parameters=["x"])

    # Singular global_phase even when derivatives are empty or cotangents are zero
    c_gp = Circuit(1, global_phase=1.0 / x).h(0)
    with pytest.raises(ValidationError, match="undefined|finite"):
        sim.vjp_batch(c_gp, [{"x": 0.0}], "Z", [[1.0]], parameters=["x"])
    with pytest.raises(ValidationError, match="undefined|finite"):
        sim.vjp_batch(c_gp, [{"x": 0.0}], "Z", [[0.0]], parameters=[])

    # Valid batch with mixed zero/non-zero cotangents still matches adjoint_vjp
    c_ok = Circuit(2).ry(x, 0).cx(0, 1).rz(2.0 * x, 1)
    bindings = [{"x": 0.3}, {"x": 0.7}]
    cots = [[1.0], [0.0]]
    got = sim.vjp_batch(c_ok, bindings, "ZZ", cots, parameters=["x"])
    ref0 = adjoint_vjp(c_ok, [PauliString("ZZ")], bindings[0], [cots[0]], parameters=["x"])[0]
    assert np.allclose(got[0], ref0, atol=1e-12)
    assert np.allclose(got[1], [0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# 6. Domain-violation validation in TensorNetworkSimulator.expectation
# ---------------------------------------------------------------------------


def test_tensor_net_expectation_validates_all_params_and_global_phase_before_lightcone() -> None:
    x = Parameter("x")
    tn = TensorNetworkSimulator()

    # Singular gate outside the causal lightcone of "ZI"
    c_outside = Circuit(2).ry(0.5, 0).rx(1.0 / x, 1)
    with pytest.raises(ValidationError):
        dense.expectations(c_outside, [PauliString("ZI")], {"x": 0.0})
    with pytest.raises(ValidationError):
        tn.expectation(c_outside, "ZI", {"x": 0.0})

    # Singular gate with identity observable (early return before lightcone)
    with pytest.raises(ValidationError):
        tn.expectation(c_outside, "II", {"x": 0.0})

    # Singular global_phase
    c_gp = Circuit(2, global_phase=1.0 / x).ry(0.5, 0)
    with pytest.raises(ValidationError):
        dense.expectations(c_gp, [PauliString("ZI")], {"x": 0.0})
    with pytest.raises(ValidationError):
        tn.expectation(c_gp, "ZI", {"x": 0.0})

    # Non-finite log in global_phase
    c_gp_log = Circuit(2, global_phase=x.log()).h(0)
    with pytest.raises(ValidationError):
        tn.expectation(c_gp_log, "ZI", {"x": -1.0})

    # Valid evaluation matches dense.expectations
    got = tn.expectation(c_outside, "ZI", {"x": 2.0})
    ref = float(dense.expectations(c_outside, [PauliString("ZI")], {"x": 2.0})[0])
    assert np.isclose(got, ref, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. PendingBatch.assemble invariant on unexecuted chunks
# ---------------------------------------------------------------------------


def test_pending_batch_assemble_rejects_unexecuted_chunks() -> None:
    combine_called = False

    def combine(vals):
        nonlocal combine_called
        combine_called = True
        return sum(vals)

    # Zero chunks executed
    batch_none = PendingBatch([lambda: 10, lambda: 20], combine)
    with pytest.raises(BackendJobError, match=r"\[0, 1\]") as exc_info:
        batch_none.assemble()
    assert not combine_called
    assert exc_info.value.stage == "batch"
    assert exc_info.value.pending is batch_none
    assert exc_info.value.submitted is False

    # Partially executed (chunk 0 completed, chunk 1 never run)
    batch_partial = PendingBatch([lambda: 10, lambda: 20, lambda: 30], combine)
    batch_partial.take(0, batch_partial.calls[0])
    with pytest.raises(BackendJobError, match=r"\[1, 2\]") as exc_info2:
        batch_partial.assemble()
    assert not combine_called
    assert exc_info2.value.stage == "batch"
    assert exc_info2.value.pending is batch_partial
    assert exc_info2.value.submitted is True

    # result() also enforces the invariant via assemble()
    with pytest.raises(BackendJobError, match=r"\[1, 2\]"):
        batch_partial.result()
    assert not combine_called

    # Completing remaining chunks allows assemble() to succeed
    batch_partial.take(1, batch_partial.calls[1])
    batch_partial.take(2, batch_partial.calls[2])
    assert batch_partial.assemble() == 60
    assert combine_called

    # Empty batch still assembles cleanly
    empty_batch = PendingBatch([], list)
    assert empty_batch.assemble() == []


def test_hpc_batch_and_multi_node_reject_numpy_complex_scalars():
    from openqml.errors import ValidationError
    from openqml.ir import Circuit, Parameter
    from openqml.sim.hpc_batch import HPCBatchSimulator
    from openqml.sim.multi_node import MultiNodeStateSimulator, NodeTopologyConfig

    c = Circuit(1).rx(Parameter("a"), 0)
    with pytest.raises(ValidationError):
        HPCBatchSimulator().run_batch(c, [{"a": np.complex128(0.5 + 0.2j)}])

    sim = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=1, ranks_per_node=2))
    with pytest.raises(ValidationError):
        sim.evolve_trotter_distributed(
            [(np.complex128(1.0 + 2.0j), "ZZ")], time=0.5, steps=1, initial_circuit=Circuit(2).h(0)
        )


def test_interval_pauli_mpo_exact_nonadjacent_terms_and_memory_admission():
    from openqml.errors import ResourceError
    from openqml.ir.observables import SparsePauliString

    n = 8
    terms = [(0.25, {})] + [(0.75, {q: "X"}) for q in range(n)]
    terms += [(-0.5, {q: "Y", q + 2: "Z"}) for q in range(n - 2)]
    mpo = TensorTrainOperator.from_pauli_sum(n, terms, max_memory_mb=1)
    assert mpo.max_bond_dim <= 4
    mat = np.zeros((1 << n, 1 << n), dtype=complex)
    for coeff, supports in terms:
        term = np.ones((1, 1))
        paulis = {
            "I": np.eye(2),
            "X": np.array([[0, 1], [1, 0]]),
            "Y": np.array([[0, -1j], [1j, 0]]),
            "Z": np.diag([1, -1]),
        }
        for q in range(n):
            term = np.kron(term, paulis[supports.get(q, "I")])
        mat += coeff * term
    np.testing.assert_allclose(mpo.to_dense(), mat, atol=1e-13)
    with pytest.raises(ResourceError):
        TensorTrainOperator.from_pauli_sum(
            100_000, [SparsePauliString(100_000, ((0, "Z"),))], max_memory_mb=1
        )


def test_centered_mpo_moment_is_stable_with_large_identity_offset():
    # The state is nearly an eigenstate of an operator with a large
    # invariant shift. Subtraction of the raw second moments loses it.
    state = tt_from_dense(np.array([1, 1, 0, 0]) / np.sqrt(2))
    op = TensorTrainOperator.from_pauli_sum(2, [(1e8, "II"), (1, "IZ")])
    mean, variance = state.operator_moments(op)
    assert mean == pytest.approx(1e8)
    assert variance == pytest.approx(1, rel=1e-7)
