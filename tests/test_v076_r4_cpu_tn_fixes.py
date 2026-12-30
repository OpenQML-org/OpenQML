"""Regression tests for Round-4 CPU Multi-Node, MPS, and Tensor-Train fixes."""

from __future__ import annotations

import numpy as np
import pytest

import openqml.sim.dense as dense
from openqml import (
    Circuit,
    Hamiltonian,
    Parameter,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.errors import ValidationError
from openqml.sim._mps import (
    _hermitian_expm_4x4,
    _two_site,
    mps_adjoint_vjp,
    mps_fubini_study_metric,
    mps_tebd_evolve,
)
from openqml.sim.multi_node import MultiNodeStateSimulator, NodeTopologyConfig
from openqml.sim.tensor_train import (
    TensorTrainOperator,
    TensorTrainState,
    tt_dmrg_ground_state,
)

# ---------------------------------------------------------------------------
# 1. MultiNodeStateSimulator.run_distributed_rank / run_distributed gate check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "circuit",
    [
        Circuit(2).h(0).cx(0, 1).ry(0.32, 1),
        Circuit(3).h(0).cx(0, 1).cx(1, 2),
        Circuit(4).h(0).h(1).ccx(0, 1, 2).ry(0.7, 3),
    ],
)
def test_multinode_distributed_gate_wider_than_local_shard(circuit):
    """Rank-spanning gates execute even with one amplitude per rank."""
    pytest.importorskip("torch")
    mn = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=2, ranks_per_node=2))
    shards, _ = mn.run_distributed(circuit, backend="gloo")
    np.testing.assert_allclose(
        np.asarray(shards).reshape(-1), dense.statevector(circuit), atol=1e-12
    )


def test_multinode_distributed_valid_circuit_matches_dense() -> None:
    """Valid distributed execution still agrees with dense.statevector."""
    c4 = Circuit(4).h(0).cx(0, 1).ry(0.7, 2).cx(1, 2).cx(2, 3)
    sv_ref = dense.statevector(c4)
    mn = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=1, ranks_per_node=2))
    shards, _ = mn.run_distributed(c4, backend="gloo")
    sv_dist = np.asarray(shards).reshape(-1)
    assert np.allclose(sv_dist, sv_ref, atol=1e-12)


@pytest.mark.parametrize(
    "topology",
    [
        NodeTopologyConfig(n_nodes=2, ranks_per_node=2),
        NodeTopologyConfig(rank_nodes=(0, 1, 0, 0)),
    ],
)
def test_multinode_distributed_small_shards(topology):
    """The rank permutation must also work when local_qubits < rank_bits."""
    pytest.importorskip("torch")
    c = Circuit(3).h(0).rx(0.23, 1).ry(-0.7, 2).rz(0.4, 0).h(1)
    mn = MultiNodeStateSimulator(topology)
    shards, report = mn.run_distributed(c, backend="gloo")
    np.testing.assert_allclose(np.asarray(shards).reshape(-1), dense.statevector(c), atol=1e-12)
    assert report.memory_per_rank_bytes == 2 * np.dtype("complex128").itemsize
    assert report.exchange_stats.inter_node_bytes > 0
    assert report.node_rank_counts == topology.node_rank_counts
    readout, readout_report = mn.run_distributed(Circuit(2), observables="XI", backend="gloo")
    assert readout == pytest.approx(0.0)
    nodes = topology.rank_nodes or (0, 0, 1, 1)
    same = sum(nodes[r] == nodes[r ^ 2] for r in range(4))
    # One shard exchange plus modeled scalar reduce/broadcast.
    assert readout_report.exchange_stats.intra_node_bytes == 16 * (same + 4 - topology.n_nodes)
    assert readout_report.exchange_stats.inter_node_bytes == 16 * (4 - same + topology.n_nodes - 1)


# ---------------------------------------------------------------------------
# 2. MultiNodeStateSimulator.expectation_distributed_rank observables & width
# ---------------------------------------------------------------------------


def test_multinode_distributed_expectation_all_observable_types() -> None:
    """Support Hamiltonian, SparseHamiltonian, SparsePauliString, PauliString, str, sequences."""
    c4 = Circuit(4).h(0).ry(0.5, 1).cx(0, 1).cx(1, 2).rx(0.9, 3).cx(2, 3)
    mn = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=1, ranks_per_node=2))

    ps = PauliString("ZIXY", coefficient=0.75)
    sps = SparsePauliString(4, {0: "X", 2: "Z"}, coefficient=-0.4)
    ham = Hamiltonian(
        [0.5 * PauliString("ZIII"), -0.3 * PauliString("IIXX"), 0.2 * PauliString("YYYY")]
    )
    sham = SparseHamiltonian(
        [
            SparsePauliString(4, {0: "Z", 3: "Z"}, coefficient=0.6),
            SparsePauliString(4, {1: "Y", 2: "X"}, coefficient=-0.25),
        ]
    )
    word = "IZZI"

    # Single observables return scalar float matching MultiNodeStateSimulator.expectation
    for obs in (word, ps, sps, ham, sham):
        ref = mn.expectation(c4, obs)
        got, _ = mn.run_distributed(c4, observables=obs, backend="gloo")
        assert isinstance(got, float)
        assert np.isclose(got, ref, atol=1e-12)

    # Sequence of mixed observable types returns 1D numpy array
    mixed = [word, ps, sps, ham, sham]
    refs = mn.expectations(c4, mixed)
    got_seq, _ = mn.run_distributed(c4, observables=mixed, backend="gloo")
    assert isinstance(got_seq, np.ndarray)
    assert got_seq.shape == (len(mixed),)
    assert np.allclose(got_seq, refs, atol=1e-12)

    # Empty sequence returns empty float64 array
    got_empty, _ = mn.run_distributed(c4, observables=[], backend="gloo")
    assert isinstance(got_empty, np.ndarray)
    assert got_empty.shape == (0,)


@pytest.mark.parametrize(
    "bad_obs",
    [
        PauliString("Z"),
        PauliString("ZZZZZ"),
        "ZZ",
        "ZZZZZZ",
        SparsePauliString(3, {0: "Z"}),
        Hamiltonian([0.5 * PauliString("ZI")]),
        SparseHamiltonian([SparsePauliString(5, {0: "X", 4: "Z"})]),
        [PauliString("ZZZZ"), PauliString("Z")],
        12345,
    ],
)
def test_multinode_distributed_expectation_rejects_wrong_width_or_type(bad_obs) -> None:
    """Wrong-width observables and invalid observable types must raise ValidationError."""
    c4 = Circuit(4).x(0).ry(0.5, 1).cx(1, 2).x(3)
    mn = MultiNodeStateSimulator(NodeTopologyConfig(n_nodes=1, ranks_per_node=2))
    with pytest.raises(ValidationError):
        mn.run_distributed(c4, observables=bad_obs, backend="gloo")


# ---------------------------------------------------------------------------
# 3. _mps.py _two_site max_bond enforcement & entry parameter validation
# ---------------------------------------------------------------------------


def _entangling_6q_circuit() -> tuple[Circuit, Parameter]:
    theta = Parameter("theta")
    c6 = Circuit(6)
    for q in range(6):
        c6 = c6.h(q)
    for q in range(5):
        c6 = c6.cz(q, q + 1)
    c6 = c6.ry(theta, 0)
    for q in range(5):
        c6 = c6.cx(q, q + 1)
    for q in range(0, 5, 2):
        c6 = c6.cz(q, q + 1)
    for q in range(1, 5):
        c6 = c6.cx(0, q)
    return c6, theta


def test_mps_two_site_enforces_max_bond_when_tolerance_is_none() -> None:
    """_two_site must cap bond dimension at max_bond even when tolerance=None."""
    rng = np.random.default_rng(7)
    left = rng.normal(size=(4, 2, 4)) + 1j * rng.normal(size=(4, 2, 4))
    right = rng.normal(size=(4, 2, 4)) + 1j * rng.normal(size=(4, 2, 4))
    sites = [left, right]
    eye4 = np.eye(4, dtype=np.complex128)
    discarded, size = _two_site(sites, (0, 1), eye4, max_bond=3, tolerance=None)
    assert size <= 3
    assert sites[0].shape == (4, 2, size)
    assert sites[1].shape == (size, 2, 4)
    assert 0.0 <= discarded <= 1.0


def test_mps_adjoint_vjp_caps_bond_with_none_tolerance_and_validates_params() -> None:
    c6, _ = _entangling_6q_circuit()
    obs = PauliString("ZZZZZZ")

    _, _, peak, _ = mps_adjoint_vjp(
        c6, [obs], {"theta": 0.4}, [1.0], ["theta"], max_bond_dimension=2, max_discarded_weight=None
    )
    assert peak <= 2

    for bad_bond in (0, -5, True, False, 2.5):
        with pytest.raises(ValidationError):
            mps_adjoint_vjp(
                c6, [obs], {"theta": 0.4}, [1.0], ["theta"], max_bond_dimension=bad_bond
            )

    for bad_tol in (-0.5, 1.0, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            mps_adjoint_vjp(
                c6,
                [obs],
                {"theta": 0.4},
                [1.0],
                ["theta"],
                max_bond_dimension=8,
                max_discarded_weight=bad_tol,
            )


def test_mps_fubini_study_metric_validates_params() -> None:
    c6, _ = _entangling_6q_circuit()
    for bad_bond in (0, -5, True, False, 3.2):
        with pytest.raises(ValidationError):
            mps_fubini_study_metric(c6, {"theta": 0.4}, ["theta"], max_bond_dimension=bad_bond)
        # Also validated when param_names is empty
        with pytest.raises(ValidationError):
            mps_fubini_study_metric(c6, {"theta": 0.4}, [], max_bond_dimension=bad_bond)

    for bad_tol in (-0.5, 1.0, 1.5, float("nan"), float("inf"), False):
        with pytest.raises(ValidationError):
            mps_fubini_study_metric(
                c6,
                {"theta": 0.4},
                ["theta"],
                max_bond_dimension=8,
                max_discarded_weight=bad_tol,
            )


def test_mps_tebd_evolve_caps_bond_and_validates_params() -> None:
    sites0 = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(6)]
    h_xx = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.complex128)
    hs = [h_xx for _ in range(5)]

    tebd_sites, _ = mps_tebd_evolve(
        sites0, hs, dt=0.2, n_steps=4, max_bond_dimension=2, max_discarded_weight=None
    )
    assert max(s.shape[0] for s in tebd_sites) <= 2
    assert max(s.shape[2] for s in tebd_sites) <= 2

    for bad_bond in (0, -2, True, False, 4.5):
        with pytest.raises(ValidationError):
            mps_tebd_evolve(sites0, hs, dt=0.1, n_steps=1, max_bond_dimension=bad_bond)

    for bad_tol in (-1e-3, 1.0, 1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            mps_tebd_evolve(
                sites0, hs, dt=0.1, n_steps=1, max_bond_dimension=4, max_discarded_weight=bad_tol
            )

    for bad_steps in (0, -1, True, False, 1.5):
        with pytest.raises(ValidationError):
            mps_tebd_evolve(sites0, hs, dt=0.1, n_steps=bad_steps, max_bond_dimension=4)


# ---------------------------------------------------------------------------
# 4. _mps.py _hermitian_expm_4x4 finite & Hermitian validation
# ---------------------------------------------------------------------------


def test_hermitian_expm_4x4_rejects_non_hermitian_and_non_finite() -> None:
    non_herm = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    with pytest.raises(ValidationError, match="Hermitian"):
        _hermitian_expm_4x4(non_herm, -1j * 0.5)

    sites0 = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(2)]
    with pytest.raises(ValidationError, match="Hermitian"):
        mps_tebd_evolve(sites0, [non_herm], dt=0.5, n_steps=1, max_bond_dimension=4)

    nan_mat = np.eye(4, dtype=np.complex128)
    nan_mat[0, 0] = np.nan
    with pytest.raises(ValidationError, match="finite"):
        _hermitian_expm_4x4(nan_mat, -1j * 0.5)

    inf_mat = np.eye(4, dtype=np.complex128)
    inf_mat[1, 1] = np.inf
    with pytest.raises(ValidationError, match="finite"):
        _hermitian_expm_4x4(inf_mat, -1j * 0.5)

    # Valid Hermitian matrix produces unitary exp(-i t H)
    h_valid = np.array(
        [
            [1.0, 0.0, 0.0, 0.2j],
            [0.0, -1.0, 0.5, 0.0],
            [0.0, 0.5, -1.0, 0.0],
            [-0.2j, 0.0, 0.0, 1.0],
        ],
        dtype=np.complex128,
    )
    u = _hermitian_expm_4x4(h_valid, -1j * 0.3)
    assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# 5. tensor_train.py validation in TensorTrainState, from_pauli_sum, DMRG
# ---------------------------------------------------------------------------


def test_tensor_train_state_validates_truncation_error() -> None:
    cores = [np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(2)]

    st = TensorTrainState(cores, truncation_error=0.0)
    assert st.truncation_error == 0.0
    st2 = TensorTrainState(cores, truncation_error=1e-6)
    assert st2.truncation_error == 1e-6

    for bad_err in (float("nan"), float("inf"), float("-inf"), -1e-9, True, False):
        with pytest.raises(ValidationError):
            TensorTrainState(cores, truncation_error=bad_err)


def test_tensor_train_from_pauli_sum_validates_n_qubits() -> None:
    for bad_n in (True, False, 2.7, 0, -2, "2"):
        with pytest.raises(ValidationError):
            TensorTrainOperator.from_pauli_sum(bad_n, [(1.0, "Z")])

    mpo = TensorTrainOperator.from_pauli_sum(np.int64(2), [(1.0, "ZZ")])
    assert mpo.n_sites == 2


def test_tt_dmrg_ground_state_validates_params_and_initial_state() -> None:
    mpo4 = TensorTrainOperator.from_pauli_sum(4, [(1.0, "ZZII"), (1.0, "IZZI"), (1.0, "IIZZ")])
    tt3 = TensorTrainState([np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(3)])
    tt_d3 = TensorTrainState(
        [np.array([[[1.0], [0.0], [0.0]]], dtype=np.complex128) for _ in range(4)]
    )
    tt_ok = TensorTrainState([np.array([[[1.0], [0.0]]], dtype=np.complex128) for _ in range(4)])

    # Mismatched initial_state
    with pytest.raises(ValidationError, match="n_sites"):
        tt_dmrg_ground_state(mpo4, initial_state=tt3)
    with pytest.raises(ValidationError, match="phys_dims"):
        tt_dmrg_ground_state(mpo4, initial_state=tt_d3)
    with pytest.raises(ValidationError, match="TensorTrainState"):
        tt_dmrg_ground_state(mpo4, initial_state="not_a_state")  # type: ignore[arg-type]

    # Invalid max_bond / sweeps
    for bad_int in (0, -2, True, False, 2.5):
        with pytest.raises(ValidationError):
            tt_dmrg_ground_state(mpo4, max_bond=bad_int)
        with pytest.raises(ValidationError):
            tt_dmrg_ground_state(mpo4, sweeps=bad_int)

    # Invalid cutoff / tol
    for bad_real in (-1.0, float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValidationError):
            tt_dmrg_ground_state(mpo4, cutoff=bad_real)
        with pytest.raises(ValidationError):
            tt_dmrg_ground_state(mpo4, tol=bad_real)

    # Valid run with initial_state converges to exact ground state energy -3.0
    res = tt_dmrg_ground_state(
        mpo4, max_bond=8, sweeps=4, cutoff=1e-12, tol=1e-8, initial_state=tt_ok
    )
    assert np.isclose(res.energy, -3.0, atol=1e-8)
