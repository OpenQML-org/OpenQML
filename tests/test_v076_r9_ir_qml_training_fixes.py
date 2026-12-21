"""Regression tests for Round-9 IR Inverse Design, Self-Healing Ansatz, QML Training,
Architecture, Unified Hybrid & QTDA fixes (OpenQML v0.76.2).
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ValidationError
from openqml.ir.qinverse_design import InverseCircuitDesigner
from openqml.ir.self_healing_ansatz import SelfHealingAnsatzCompiler
from openqml.qml.architecture import HybridArchitecture
from openqml.qml.qtda_topology import QuantumHodgeLaplacian, SimplicialComplex
from openqml.qml.training import (
    QuantumKrylovSubspaceSolver,
    QuantumSingularValueTransformation,
    QuantumSubspaceExpansion,
    VariationalQuantumDeflation,
    VariationalQuantumLinearSolver,
)
from openqml.qml.unified_hybrid import UnifiedHybridLayer


# ---------------------------------------------------------------------------
# Defect 1: QSVT.apply() Hermitian-part consistency
# ---------------------------------------------------------------------------
def test_qsvt_apply_hermitian_part_consistency() -> None:
    rng = np.random.default_rng(901)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    a = 0.5 * (z + z.conj().T)
    a = 0.8 * a / float(np.linalg.norm(a, ord=2))

    def target_fn(x: float) -> float:
        return float(0.5 * np.cos(1.6 * x))

    qsvt = QuantumSingularValueTransformation(degree=6)
    phases, max_err = qsvt.synthesize_phases(
        target_fn, domain=(-0.85, 0.85), steps=250, restarts=2, seed=42, num_points=41, lr=0.06
    )
    assert max_err < 5e-3

    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi /= np.linalg.norm(psi)

    evals, evecs = np.linalg.eigh(a)
    f_a = (evecs * np.array([target_fn(float(ev)) for ev in evals])[None, :]) @ evecs.conj().T

    # Default hermitian_part=True: block_operator, transformed_state, success_probability,
    # and operator_error are all mutually consistent with Re(P(A)).
    res = qsvt.apply(a, psi, phases, target_fn=target_fn)
    np.testing.assert_allclose(res.block_operator, res.block_operator.conj().T, atol=1e-13)
    np.testing.assert_allclose(res.transformed_state, res.block_operator @ psi, atol=1e-13)
    expected_prob = float(np.real(np.vdot(res.transformed_state, res.transformed_state)))
    assert abs(res.success_probability - expected_prob) < 1e-13
    assert res.operator_error is not None
    assert abs(res.operator_error - float(np.linalg.norm(res.block_operator - f_a, ord=2))) < 1e-13
    state_err = float(np.linalg.norm(res.transformed_state - f_a @ psi))
    assert state_err <= res.operator_error + 1e-12
    assert state_err < 5e-3

    # Opt-out hermitian_part=False: raw P(A) is also internally consistent.
    res_raw = qsvt.apply(a, psi, phases, target_fn=target_fn, hermitian_part=False)
    np.testing.assert_allclose(res_raw.transformed_state, res_raw.block_operator @ psi, atol=1e-13)
    expected_raw_prob = float(
        np.real(np.vdot(res_raw.transformed_state, res_raw.transformed_state))
    )
    assert abs(res_raw.success_probability - expected_raw_prob) < 1e-13
    assert res_raw.operator_error is not None
    assert (
        abs(res_raw.operator_error - float(np.linalg.norm(res_raw.block_operator - f_a, ord=2)))
        < 1e-13
    )


# ---------------------------------------------------------------------------
# Defect 2: HybridArchitecture.evaluate() masked readout_pooling="first"
# ---------------------------------------------------------------------------
def test_hybrid_architecture_non_terminal_masked_first_pooling() -> None:
    arch = HybridArchitecture(
        input_features=3,
        output_features=2,
        hidden_features=4,
        depth=1,
        readout_pooling="first",
    )
    assert not arch.has_terminal
    params = arch.initial_parameters(seed=7)

    x_a = np.array(
        [
            [[10.0, 20.0, 30.0], [1.0, -2.0, 0.5], [0.2, 0.3, 0.4]],
            [[5.0, 6.0, 7.0], [8.0, 9.0, 10.0], [11.0, 12.0, 13.0]],
        ],
        dtype=np.float64,
    )
    x_b = x_a.copy()
    x_b[0, 0] = np.array([-99.0, 42.0, 17.0])  # Masked-out leading token

    mask = np.array([[False, True, True], [False, False, False]], dtype=bool)
    out_a = arch.evaluate(params, {"x": x_a, "mask": mask})
    out_b = arch.evaluate(params, {"x": x_b, "mask": mask})

    # Sample 0 must ignore masked token 0 and select token 1.
    np.testing.assert_allclose(out_a[0], out_b[0], atol=1e-12)
    single_tok = arch.evaluate(params, {"x": x_a[:1, 1:2, :], "mask": np.array([[True]])})
    np.testing.assert_allclose(out_a[0], single_tok[0], atol=1e-12)

    # Sample 1 is all-masked: pooled representation falls back to 0.0 -> output == readout_bias.
    np.testing.assert_allclose(out_a[1], params["readout_bias"], atol=1e-12)

    # Also verify node_mask key works identically.
    out_node = arch.evaluate(params, {"nodes": x_a, "node_mask": mask})
    np.testing.assert_allclose(out_node, out_a, atol=1e-12)


# ---------------------------------------------------------------------------
# Defect 3: VariationalQuantumDeflation._hamiltonian_matrix() qubit width check
# ---------------------------------------------------------------------------
def test_vqd_hamiltonian_matrix_rejects_mismatched_pauli_width() -> None:
    qc = oq.Circuit(2).ry(oq.Parameter("theta_0"), 0).ry(oq.Parameter("theta_1"), 1).cx(0, 1)

    for bad_obs in [
        oq.PauliString("Z", 1.0),
        oq.PauliString("ZZZ", 1.0),
        oq.Hamiltonian((oq.PauliString("ZZZ", 0.5), oq.PauliString("XYZ", -0.5))),
        oq.SparsePauliString(1, ((0, "Z"),), 1.0),
        oq.SparsePauliString(3, ((0, "Z"), (2, "X")), 1.0),
        oq.SparseHamiltonian((oq.SparsePauliString(3, ((0, "Z"), (1, "Z")), 0.5),)),
    ]:
        vqd = VariationalQuantumDeflation(qc, bad_obs, num_states=2)
        with pytest.raises(ValidationError):
            vqd._hamiltonian_matrix()

    h_dense = oq.Hamiltonian((oq.PauliString("ZZ", 0.5), oq.PauliString("XI", -0.3)))
    h_sparse = oq.SparseHamiltonian(
        (
            oq.SparsePauliString(2, ((0, "Z"), (1, "Z")), 0.5),
            oq.SparsePauliString(2, ((0, "X"),), -0.3),
        )
    )
    m_dense = VariationalQuantumDeflation(qc, h_dense, num_states=2)._hamiltonian_matrix()
    m_sparse = VariationalQuantumDeflation(qc, h_sparse, num_states=2)._hamiltonian_matrix()
    assert m_dense.shape == (4, 4)
    np.testing.assert_allclose(m_dense, m_sparse, atol=1e-13)


# ---------------------------------------------------------------------------
# Defect 4: UnifiedHybridLayer pickle round-trip preserves _has_explicit_init_weights
# ---------------------------------------------------------------------------
def test_unified_hybrid_layer_pickle_preserves_explicit_init_weights_flag() -> None:
    qc = (
        oq.Circuit(2)
        .ry(oq.Parameter("x0"), 0)
        .ry(oq.Parameter("x1"), 1)
        .ry(oq.Parameter("w0"), 0)
        .ry(oq.Parameter("w1"), 1)
        .cx(0, 1)
    )
    obs = (oq.PauliString("ZI", 1.0), oq.PauliString("IZ", 1.0))

    explicit_w = np.array([0.75, -1.25], dtype=np.float64)
    layer_explicit = UnifiedHybridLayer(
        qc, ("x0", "x1"), ("w0", "w1"), obs, init_weights=explicit_w
    )
    assert layer_explicit._has_explicit_init_weights is True
    restored_explicit = pickle.loads(pickle.dumps(layer_explicit))
    assert restored_explicit._has_explicit_init_weights is True
    np.testing.assert_allclose(restored_explicit.init_weights, explicit_w, atol=1e-14)

    layer_auto = UnifiedHybridLayer(qc, ("x0", "x1"), ("w0", "w1"), obs, seed=123)
    assert layer_auto._has_explicit_init_weights is False
    restored_auto = pickle.loads(pickle.dumps(layer_auto))
    assert restored_auto._has_explicit_init_weights is False

    # Verify FlaxQuantumLayer honors preserved init_weights after unpickling if flax is installed
    try:
        import jax
        import jax.numpy as jnp

        from openqml.qml.unified_hybrid import FlaxQuantumLayer
    except Exception:
        return

    flax_mod = FlaxQuantumLayer(restored_explicit)
    variables = flax_mod.init(jax.random.PRNGKey(0), jnp.array([[0.1, 0.2]], dtype=jnp.float32))
    np.testing.assert_allclose(
        np.asarray(variables["params"]["weights"]),
        explicit_w.astype(np.float32),
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# Defect 5: QuantumHodgeLaplacian.betti_number(2) and chi on 4-cliques
# ---------------------------------------------------------------------------
def test_qtda_solid_vs_hollow_tetrahedron_betti2_and_euler() -> None:
    pts = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    ) / np.sqrt(2.0)  # edge length = 2.0

    sc_solid = SimplicialComplex.from_point_cloud(pts, radius=2.0 + 1e-9)
    assert sc_solid.num_vertices == 4
    assert sc_solid.num_edges == 6
    assert sc_solid.num_triangles == 4
    assert sc_solid.num_tetrahedra == 1
    assert sc_solid.f_vector == (4, 6, 4, 1)
    assert sc_solid.simplex_count(3) == 1
    assert sc_solid.euler_characteristic == 1
    assert sc_solid.verify_chain_complex()
    assert sc_solid.boundary_3.shape == (4, 1)
    assert np.linalg.norm(sc_solid.boundary_2 @ sc_solid.boundary_3) < 1e-12

    hodge_solid = QuantumHodgeLaplacian(sc_solid)
    assert hodge_solid.is_symmetric_psd(2)
    assert hodge_solid.betti_number(0) == 1
    assert hodge_solid.betti_number(1) == 0
    assert hodge_solid.betti_number(2) == 0

    # Explicitly constructed hollow tetrahedron (4 triangles, 0 tetrahedra -> S^2)
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    triangles = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    sc_hollow = SimplicialComplex(4, edges=edges, triangles=triangles)
    assert sc_hollow.num_tetrahedra == 0
    assert sc_hollow.f_vector == (4, 6, 4)
    assert sc_hollow.euler_characteristic == 2
    assert sc_hollow.verify_chain_complex()

    hodge_hollow = QuantumHodgeLaplacian(sc_hollow)
    assert hodge_hollow.betti_number(0) == 1
    assert hodge_hollow.betti_number(1) == 0
    assert hodge_hollow.betti_number(2) == 1

    # Missing triangle violates simplicial closure for tetrahedron
    with pytest.raises(ValidationError):
        SimplicialComplex(4, edges=edges, triangles=triangles[:3], tetrahedra=[(0, 1, 2, 3)])


# ---------------------------------------------------------------------------
# Defect 6: Sketched QFIM qfim_rank_ratio normalization
# ---------------------------------------------------------------------------
def test_self_healing_ansatz_sketched_qfim_rank_ratio_not_underestimated() -> None:
    # 6 qubits x 2 independent single-qubit rotations = 12 parameters with full-rank QFIM
    qc = oq.Circuit(6)
    bindings: dict[str, float] = {}
    for q in range(6):
        qc = qc.ry(oq.Parameter(f"ry_{q}"), q).rz(oq.Parameter(f"rz_{q}"), q)
        bindings[f"ry_{q}"] = 0.7 + 0.05 * q
        bindings[f"rz_{q}"] = 0.4 + 0.03 * q
    obs = oq.PauliString("ZIIIII", 1.0)

    compiler_sketched = SelfHealingAnsatzCompiler(qfim_max_exact_params=4)
    compiler_exact = SelfHealingAnsatzCompiler(qfim_max_exact_params=32)

    diag_sketched = compiler_sketched.diagnose(qc, obs, bindings, seed=42)
    diag_exact = compiler_exact.diagnose(qc, obs, bindings, seed=42)

    # Previously, sketched rank_ratio was capped at 4 / 12 = 0.3333.
    # Normalized by sketch dimension len(eigs) == 4, full-rank QFIM gives rank_ratio ~ 1.0.
    assert diag_exact.qfim_rank_ratio > 0.9
    assert diag_sketched.qfim_rank_ratio > 0.75
    assert diag_sketched.barren_plateau_risk <= diag_exact.barren_plateau_risk + 0.15


# ---------------------------------------------------------------------------
# Defect 7: InverseCircuitDesigner.design() verifies against unfiltered Hamiltonian
# ---------------------------------------------------------------------------
def test_inverse_circuit_designer_verifies_against_unfiltered_hamiltonian() -> None:
    h_full = oq.Hamiltonian((oq.PauliString("ZI", 1.0), oq.PauliString("XX", 0.08)))
    designer = InverseCircuitDesigner(coeff_tol=0.1)
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)

    report = designer.design(h_full, evolution_time=1.0, initial_state=psi0, trotter_steps=4)
    exact_full = designer.exact_evolve(h_full, 1.0, psi0)
    sim_state = designer.simulate_circuit_state(report.circuit, psi0)
    expected_fidelity = float(abs(np.vdot(exact_full, sim_state)) ** 2)

    assert abs(report.fidelity - expected_fidelity) < 1e-12
    assert report.fidelity < 0.999


# ---------------------------------------------------------------------------
# Defect 8: Domain validation in QSE.solve, VQLS.__init__, QuantumKrylovSubspaceSolver.__init__
# ---------------------------------------------------------------------------
def test_qse_solve_rejects_indefinite_and_nonfinite_density_matrices() -> None:
    qse = QuantumSubspaceExpansion(oq.PauliString("Z", 1.0), num_qubits=1)

    indefinite_rho = np.array([[1.5, 0.0], [0.0, -0.5]], dtype=np.complex128)
    with pytest.raises(ValidationError):
        qse.solve(indefinite_rho)

    nan_rho = np.array([[0.5, np.nan], [0.0, 0.5]], dtype=np.complex128)
    with pytest.raises(ValidationError):
        qse.solve(nan_rho)

    valid_rho = np.array([[0.7, 0.0], [0.0, 0.3]], dtype=np.complex128)
    res = qse.solve(valid_rho)
    assert np.isfinite(res.ground_energy)


def test_vqls_init_domain_validation() -> None:
    qc = oq.Circuit(1).ry(oq.Parameter("theta"), 0)

    for bad_steps in (0, -3, True, 2.5):
        with pytest.raises(ValidationError):
            VariationalQuantumLinearSolver(qc, steps=bad_steps, lr=0.08)

    for bad_lr in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            VariationalQuantumLinearSolver(qc, lr=bad_lr, steps=80)

    solver = VariationalQuantumLinearSolver(qc, steps=10, lr=0.05)
    assert solver.steps == 10
    assert solver.lr == 0.05


def test_quantum_krylov_subspace_solver_init_domain_validation() -> None:
    for bad_bond in (0, -4, True, 3.5):
        with pytest.raises(ValidationError):
            QuantumKrylovSubspaceSolver(max_bond_dimension=bad_bond)

    for bad_dt in (0.0, -0.25, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            QuantumKrylovSubspaceSolver(dt=bad_dt)

    for bad_cut in (0.0, -1e-8, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            QuantumKrylovSubspaceSolver(svd_cutoff=bad_cut)

    solver = QuantumKrylovSubspaceSolver(
        krylov_dim=4, dt=0.2, svd_cutoff=1e-8, max_bond_dimension=8
    )
    assert solver.max_bond_dimension == 8
    assert solver.dt == 0.2
    assert solver.svd_cutoff == 1e-8
