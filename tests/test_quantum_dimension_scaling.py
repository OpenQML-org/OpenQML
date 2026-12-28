"""Dimension-independent quantum encoders, learners and retrieval."""

import numpy as np
import pytest

from openqml.errors import ResourceError, ValidationError
from openqml.quantumai import (
    FullQuantumAI,
    FullQuantumAIConfig,
    FullSLDQFIMContinualLearner,
    MagnusLieTextEncoder,
    MagnusSettings,
    NonCommutativeQuantumTextEncoder,
    QuantumEntangledDAM,
    QuotientQNGRiemannianLearner,
    RiemannianSemanticHamiltonianLearner,
)
from openqml.quantumai.full_quantumai import _diagonal_gibbs
from openqml.sim._mps import mps_inner_product
from tests._study_inputs import fisher_schedule


def test_full_model_register_units_and_vectors_are_budgeted():
    model = FullQuantumAI(
        FullQuantumAIConfig(num_qubits=4, max_memory_mb=64, p_body=4, gibbs_beta=14)
    )
    assert model.config.max_bond_dim is None
    assert model.config.max_encoded_units is None
    prompt = " ".join(f"word{i}" for i in range(55))
    assert len(model._select_units(prompt)) > 48
    assert len(model.to_circuit(prompt).operations) > len(model.to_circuit("word0").operations)
    sites, _, _, _ = model.encode_to_mps(prompt)
    np.testing.assert_allclose(mps_inner_product(sites, sites), 1, atol=1e-10)
    # A length not divisible by the number of layers used to break or average
    # multiple groups of angles. All coordinates now reach local rotations.
    features = np.linspace(-1, 1, 35)
    ry, rz, _ = model._vector_angles(features, layers=1)
    assert ry.shape == rz.shape == (5, 4)
    first, *_ = model.encode_vector_to_mps(features, layers=1)
    features[-1] += 2
    second, *_ = model.encode_vector_to_mps(features, layers=1)
    assert abs(mps_inner_product(first, second)) < 0.999999
    with pytest.raises(ResourceError):
        FullQuantumAI(
            FullQuantumAIConfig(num_qubits=100_000, max_memory_mb=1, p_body=4, gibbs_beta=14)
        )
    limited = FullQuantumAI(
        FullQuantumAIConfig(num_qubits=4, max_encoded_units=2, p_body=4, gibbs_beta=14)
    )
    with pytest.raises(ValueError, match="max_encoded_units"):
        limited.to_circuit(prompt)


def test_full_model_retrieves_all_memory_states():
    model = FullQuantumAI(
        FullQuantumAIConfig(num_qubits=3, max_memory_mb=64, p_body=4, gibbs_beta=14)
    )
    assert model.ingest([f"fact{i}" for i in range(67)]) == 67
    assert model._knowledge_gram.shape == (67, 67)
    response = model.ask("fact66", top_k=3, multi_hop=False)
    assert response.born_probabilities.shape == (67,)
    np.testing.assert_allclose(response.born_probabilities.sum(), 1)
    # An independent vector memory no longer uses a fixed-size identity matrix
    # or drops candidates after the first 64.
    model.ingest_vectors(np.linspace(-1, 1, 70)[:, None], np.arange(70), task="regression")
    result = model.predict_vector(np.array([0.8]))
    assert len(result["born_weights"]) == 70
    np.testing.assert_allclose(result["born_weights"].sum(), 1)


def test_diagonal_gibbs_matches_dense_orthonormal_memory():
    rng = np.random.default_rng(5)
    psi = rng.normal(size=80) + 1j * rng.normal(size=80)
    for order in (2, 4, 6):
        expected = QuantumEntangledDAM(
            np.eye(len(psi)), p_body=order, beta=14.0
        ).quantum_gibbs_retrieve(psi)
        np.testing.assert_allclose(_diagonal_gibbs(psi, 14.0, order), expected.retrieved_state)


@pytest.mark.parametrize("dim", [3, 8])
@pytest.mark.parametrize(
    ("encoder_cls", "learner_cls", "train_method"),
    [
        (MagnusLieTextEncoder, QuotientQNGRiemannianLearner, "train_riemannian_cg_quotient_qng"),
        (
            NonCommutativeQuantumTextEncoder,
            RiemannianSemanticHamiltonianLearner,
            "train_joint_lie_manifold",
        ),
    ],
)
def test_lie_text_and_training_in_arbitrary_dimension(dim, encoder_cls, learner_cls, train_method):
    encoder = encoder_cls(
        dim=dim, max_memory_mb=64, init_scale=0.95, gamma_nc=0.85, max_token_norm=1.8
    )
    learner = learner_cls(n_classes=3, dim=dim, max_memory_mb=64)
    assert encoder.generators.shape == (dim**2 - 1, dim, dim)
    np.testing.assert_allclose(
        encoder.generators.reshape(dim**2 - 1, -1).conj()
        @ encoder.generators.reshape(dim**2 - 1, -1).T,
        np.eye(dim**2 - 1),
        atol=1e-12,
    )
    corpus = [("quantum state", 0), ("stock market", 1), ("geometry", 2)]
    initial, final = getattr(learner, train_method)(
        encoder, corpus, epochs=2, lr_token=0.58, lr_sem=0.48, lie_decay=0.9
    )
    assert np.isfinite(initial) and np.isfinite(final)
    np.testing.assert_allclose(sum(learner.povms), np.eye(dim), atol=1e-12)
    np.testing.assert_allclose(learner.u_sem.conj().T @ learner.u_sem, np.eye(dim), atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(encoder.encode_state("new text")), 1)
    if isinstance(learner, QuotientQNGRiemannianLearner):
        metric = learner.compute_mixed_sld_qfim(encoder, corpus, depol_p=0.08)
        assert metric.shape == (dim**2 - 1, dim**2 - 1)
        assert np.linalg.eigvalsh(metric)[0] > -1e-9


def test_variable_dimension_full_sld_qfim_and_budget():
    model = FullSLDQFIMContinualLearner(d=8, max_memory_mb=64)
    psi = np.eye(8, dtype=np.complex128)[0]
    rho = np.outer(psi, psi.conj())
    metric = model.full_sld_qfim(np.zeros(63), [(rho, 0)])
    assert metric.shape == (63, 63)
    np.testing.assert_allclose(metric, metric.T, atol=1e-12)
    assert np.linalg.eigvalsh(metric)[0] > -1e-9
    with pytest.raises(ResourceError):
        NonCommutativeQuantumTextEncoder(
            dim=1024, max_memory_mb=64, init_scale=0.95, gamma_nc=0.85, max_token_norm=1.8
        )


def test_general_mps_defaults_to_memory_not_fixed_rank_or_width():
    import openqml as oq

    engine = oq.sim.MPSBackend()
    assert engine.max_bond_dimension is None
    assert engine.max_operations is None
    assert engine.max_work is None
    width = 1_100_000
    circuit = oq.Circuit(width).h(0).cx(0, width - 1)
    observable = oq.SparsePauliString(width, ((0, "Z"), (width - 1, "Z")))
    result = engine.readout(circuit, (observable,), options=oq.ExecutionOptions(max_memory_mb=8))
    np.testing.assert_allclose(result.values, [1.0], atol=1e-12)


def test_register_admission_uses_active_memory_budget():
    from openqml import Circuit, QuantumProgram
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.errors import ConversionError, ValidationError
    from openqml.interop.adapters.openqasm import from_openqasm
    from openqml.interop.dynamic_lowering import DynamicProgramIR

    width = 1_100_000
    circuit = Circuit(width).x(width - 1)
    source = f"OPENQASM 3.0; qubit[{width}] q; x q[{width - 1}];"
    with compute_context(policy=ComputePolicy(max_memory_mb=1024)):
        assert Circuit.from_json(circuit.to_json()) == circuit
        assert from_openqasm(source) == circuit
        assert DynamicProgramIR.from_openqasm3(source).num_qubits == width
    with compute_context(policy=ComputePolicy(max_memory_mb=1)):
        # Sparse native representations never allocate a slot per declared wire.
        assert Circuit.from_json(circuit.to_json()) == circuit
        assert from_openqasm(source) == circuit
        # SDK and dynamic parser paths may materialize register objects.
        with pytest.raises(ConversionError, match="REGISTER_LIMIT"):
            QuantumProgram.from_qasm(source)
        with pytest.raises(ValidationError, match="max_register_bits"):
            DynamicProgramIR.from_openqasm3(source)


def test_multiscale_encoder_dimension_and_unseen_subword_state():
    from openqml.quantumai import MultiscaleMagnusSU4Encoder

    encoder = MultiscaleMagnusSU4Encoder(
        d=8,
        n_word_buckets=17,
        n_subword_buckets=11,
        settings=MagnusSettings(0.06, 0.15, 3, 2.8),
        magnus_gamma=0.65,
        seed=9,
        max_memory_mb=64,
    )
    assert encoder.n_gen == 63
    encoder.seen_subs = {-1}
    u = encoder.encode_unitary("unseen")
    assert u.shape == (8, 8)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(8), atol=1e-12)
    assert not np.allclose(u, np.eye(8))
    assert np.isfinite(encoder.polysemy_and_bch_witness("alpha beta")["magnus_spectral_budget"])


def test_center_entropy_uses_only_entangled_component():
    from openqml.quantumai.native_quantumai import _mps_center_entropy_bits

    ket = np.array([1, 0], dtype=np.complex128).reshape(1, 2, 1)
    left = np.eye(2, dtype=np.complex128).reshape(1, 2, 2) / np.sqrt(2)
    right = np.eye(2, dtype=np.complex128).reshape(2, 2, 1)
    sites = [ket.copy() for _ in range(40)]
    sites[19:21] = [left, right]
    np.testing.assert_allclose(_mps_center_entropy_bits(sites), 1)
    sites[19:21] = [ket, ket.copy()]
    sites[3:5] = [left, right]
    np.testing.assert_allclose(_mps_center_entropy_bits(sites), 0)


def test_normalized_retrieval_keeps_relative_subnormal_overlaps():
    from openqml.quantumai.full_quantumai import _normalized_overlaps

    zero = np.array([1, 0], complex).reshape(1, 2, 1)
    one = zero[:, ::-1, :].copy()
    plus = (zero + one) / np.sqrt(2)
    n = 3000
    query = [zero] * n
    a, b = [plus] * n, [plus] * (n - 2) + [zero, zero]
    actual = _normalized_overlaps([a, b], query, 2)
    np.testing.assert_allclose(actual, np.array([1, 2]) / np.sqrt(5), atol=1e-11)
    with pytest.raises(ValueError, match="overlap"):
        _normalized_overlaps([[one] * n], query, 1)


@pytest.mark.parametrize("fraction", [None, 0.35, 1.0])
def test_document_memory_requires_data_and_supports_unicode(fraction):
    model = FullQuantumAI(
        FullQuantumAIConfig(num_qubits=5, observable_fraction=fraction, p_body=4, gibbs_beta=14)
    )
    docs = [chr(0x1F340 + i) for i in range(4)]
    with pytest.raises(ValueError, match="ingest"):
        model.ask(docs[0])
    assert model.ingest(docs) == len(docs)
    assert model._select_units(docs[0]) != model._select_units(docs[1])
    response = model.ask(docs[1], multi_hop=True)
    assert response.answer in docs
    assert response.answer == response.supporting_facts[0]
    np.testing.assert_allclose(response.born_probabilities.sum(), 1)


@pytest.mark.parametrize("dim", [2, 3, 5])
def test_independent_logical_and_optical_widths(dim):
    import openqml.quantumai as qai
    from tests._study_inputs import context_probe, optical_inputs

    rng = np.random.default_rng(50 + dim)
    a = rng.normal(size=(dim + 3, dim)) + 1j * rng.normal(size=(dim + 3, dim))
    code = np.linalg.qr(a)[0]
    options = optical_inputs(code, dim)
    rho = np.eye(dim) / dim
    blind = qai.UnbrokenBlindPetzOpticalChannel(**options)
    model = qai.PureQuantumIntelligence(blind, init_scale=0.95, gamma_nc=0.85, max_token_norm=1.8)
    assert model.encoder.dim == model.hamiltonian_learner.n_classes == dim
    trained = qai.SuperPetzCoTrainableOpticalPipeline(**options)
    cooling = qai.LindbladDissipativeCoolingQAM(
        couplings=[np.ones((dim, dim)) - np.eye(dim)],
        tau=1,
        cooling_rounds=1,
        frequency_window=(-1, 0),
        beta=3,
    )
    upgraded = qai.ApexAutonomousQuantumIntelligence(
        trained, cooling, init_scale=0.95, gamma_nc=0.85, max_token_norm=1.8
    )
    assert upgraded.encoder.dim == upgraded.learner.n_classes == dim
    for channel in (blind, trained):
        out, *_, probs = channel.propagate_and_measure(rho)
        assert out.shape == (2 * (dim + 3),) * 2
        assert len(probs) == dim + 1
        np.testing.assert_allclose(sum(probs), 1, atol=1e-8, rtol=0)
        np.testing.assert_allclose(np.trace(out), 1, atol=1e-8, rtol=0)
        assert channel.total_isometry_err < 1e-8
    _, err = cooling.cool_noisy_state(rho, np.diag(np.eye(dim)[0]))
    assert err < 1e-11
    evaluate = qai.OrthomodularSasakiLogicEngine.verify_contextual_logic_and_multihop
    probe = context_probe(dim)
    assert evaluate(probe)[-1] == pytest.approx(1)
    wrong = qai.ContextualProbe(
        probe.projectors, probe.state, [(u, np.roll(t, 1)) for u, t in probe.path]
    )
    assert evaluate(wrong)[-1] == pytest.approx(0)


def test_optical_code_rejects_invalid_inputs_before_recovery():
    import openqml.quantumai as qai
    from tests._study_inputs import optical_inputs

    kwargs = optical_inputs(np.eye(3), 1)
    with pytest.raises(ResourceError):
        qai.SuperPetzCoTrainableOpticalPipeline(**kwargs, max_memory_mb=0.001)
    for field, bad in (
        ("code_isometry", np.ones((4, 3))),
        ("gqsp_angles", []),
        ("kappa_dt", -1.0),
        ("phase_angle", np.nan),
    ):
        with pytest.raises(ValueError):
            qai.UnbrokenBlindPetzOpticalChannel(**{**kwargs, field: bad})


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_memory_readout_matches_dense_channel_and_preserves_padding(count):
    from openqml.quantumai import ClosedLoopQAMDenoisedPipeline, QAMReadout, TextStudyData

    engine = ClosedLoopQAMDenoisedPipeline()
    width = 1 + (count - 1).bit_length()
    d = 1 << width
    ops, success = engine.build_unconditional_multibasin_qam_kraus(count)
    assert engine.to_circuit(count).num_qubits == width
    np.testing.assert_allclose(sum(k.conj().T @ k for k in ops), np.eye(d))
    np.testing.assert_allclose(ops[0][2 * count :], np.eye(d)[2 * count :])
    readout = QAMReadout(0.32, 0.17, 0, 2, 3, 0.55, 0.55)
    split = [(str(i), i) for i in range(count)]
    data = TextStudyData(split, split, [("a b", "b a")])
    results = engine.run(data, seed=19, readout=readout)
    psi = np.zeros(d, dtype=complex)
    psi[:2] = [np.sqrt(1 - readout.p_flip), 1j * np.sqrt(readout.p_flip)]
    rho = (1 - readout.p_depolarize) * np.outer(psi, psi.conj()) + readout.p_depolarize * np.eye(
        d
    ) / d
    after = sum(k @ rho @ k.conj().T for k in ops)
    assert results["qam_raw_fid"] == pytest.approx(np.trace(success[0] @ rho).real)
    assert results["qam_denoised_fid"] == pytest.approx(np.trace(success[0] @ after).real)
    assert results["subword_oov_acc"] == 1
    x, y = (
        engine.encode_subword_state(t, max(2, count), readout=readout) for t in data.order_pairs[0]
    )
    assert results["subword_order_dist"] == pytest.approx(np.linalg.norm(x - y), abs=1e-10)
    with pytest.raises(ResourceError):
        engine.to_circuit(1 << 20, max_memory_mb=1)


def test_memory_rejects_invalid_noise():
    from openqml.quantumai import QAMReadout

    with pytest.raises(ValidationError, match="probabilities"):
        QAMReadout(1.1, 0, 0, 1, 3, 0.55, 0.55)


@pytest.mark.parametrize("dim", [2, 3, 5])
def test_code_signal_and_output_dimensions_are_independent(dim):
    from openqml.quantumai import QuantumSingularityAutonomous

    rng = np.random.default_rng(136)
    ambient = dim + 1
    labels = dim + 2
    code, _ = np.linalg.qr(rng.normal(size=(ambient, dim)))
    angles = rng.normal(0, 0.1, (dim, 3))
    args = dict(
        code_isometry=code,
        noise_operators=[np.eye(ambient)],
        gqsp_angles=angles,
        n_classes=labels,
        recovery_steps=55,
        recovery_rate=3.2,
        outer_iters=65,
        inner_R=6,
        inner_V=6,
        eta_R=3.5,
        eta_V=3.5,
        quadrature_nodes=12,
        n_word_buckets=13,
        n_subword_buckets=17,
        settings=MagnusSettings(0.06, 0.15, 3, 2.8),
        magnus_gamma=0.5,
        basin_dim=1,
        gamma=0.3,
        seed=4,
    )
    model = QuantumSingularityAutonomous(**args, max_memory_mb=12)
    assert model.gqsp.degree == dim - 1
    assert model.qec_optimizer.recovery_rank == 2
    assert max(model.verify_analytic_gradients("test input")) < 1e-7
    sample = [(str(k), k) for k in range(labels)]
    training = dict(
        moment_decay=(0.85, 0.99),
        epochs=1,
        lr_enc=0.12,
        lr_gqsp=0.04,
        lr_povm=0.14,
        lie_decay=0.008,
    )
    model.train_product_manifold_riemannian_adam(sample, **training)
    np.testing.assert_equal(model.gqsp.angles.shape, angles.shape)
    assert np.linalg.norm(angles - model.gqsp.angles) > 1e-8
    rho, probs = model.forward_single_state(sample[-1][0])
    assert rho.shape == (dim, dim) and probs.shape == (labels,)
    assert np.trace(rho) == pytest.approx(1.0)
    assert probs.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="labels"):
        model.train_product_manifold_riemannian_adam([("x", labels)], **training)
    with pytest.raises(ValidationError, match="recovery_rank"):
        QuantumSingularityAutonomous(**args, recovery_rank=1)
    with pytest.raises(ResourceError):
        QuantumSingularityAutonomous(**args, max_memory_mb=0.001)


def test_user_continual_tasks_and_angle_validation():
    from openqml.quantumai import ExactAnalyticGQSPBlock

    for bad in ([], [(1, 2)], [(0, 0, np.nan)], [(0, 0, 1j)]):
        with pytest.raises(ValueError):
            ExactAnalyticGQSPBlock(bad)
    learner = FullSLDQFIMContinualLearner(d=3, seed=2)
    basis = np.eye(3)
    states = [np.outer(v, v) for v in basis]
    tasks = [[(states[i], 0), (states[(i + 1) % 3], 1)] for i in range(2)]
    metrics = learner.run_continual_benchmark(tasks, schedule=fisher_schedule(), task_steps=[1, 2])
    assert all(np.isfinite(list(m.values())).all() for m in metrics.values())
    with pytest.raises(ValueError, match="step count"):
        learner.run_continual_benchmark(tasks, schedule=fisher_schedule(), task_steps=[1])
    tasks[0][0] = (np.eye(3), 0)
    with pytest.raises(ValueError, match="normalized"):
        learner.run_continual_benchmark(tasks, schedule=fisher_schedule(), task_steps=[1, 1])


def test_recovery_adjoint_matches_explicit_nonunital_channel():
    from openqml.quantumai import QuantumSingularityAutonomous

    rng = np.random.default_rng(49)
    noise = [np.diag([1, 0.8, 1]), np.diag([0.6, 0], 1)]
    model = QuantumSingularityAutonomous(
        code_isometry=np.eye(3),
        noise_operators=noise,
        gqsp_angles=rng.normal(0, 0.15, (4, 3)),
        n_classes=3,
        recovery_steps=55,
        recovery_rate=3.2,
        outer_iters=65,
        inner_R=6,
        inner_V=6,
        eta_R=3.5,
        eta_V=3.5,
        quadrature_nodes=12,
        n_word_buckets=9,
        n_subword_buckets=7,
        settings=MagnusSettings(0.06, 0.15, 3, 2.8),
        magnus_gamma=0.4,
        basin_dim=1,
        gamma=0.1,
        seed=56,
    )
    channel = model._logical_channel()
    psi = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    ks = [r @ e @ model.V0_opt for r in model.R_biconvex for e in noise]
    out = sum(k @ rho @ k.conj().T for k in ks)
    np.testing.assert_allclose(channel @ rho.ravel(), out.ravel(), atol=1e-12)
    for e in model._povm_effects():
        predicted = (channel.conj().T @ e.ravel()).reshape(e.shape)
        np.testing.assert_allclose(np.trace(predicted @ rho), np.trace(e @ out), atol=1e-12)
    assert max(model.verify_analytic_gradients("one two")) < 1e-7


@pytest.mark.parametrize("n", [4, 8, 12])
def test_floquet_pair_schedule_and_sparse_pauli_actions(n):
    from openqml.quantumai import FloquetHoneycombDynamicalQECEngine

    pairs = [[(j + v, (j + v + 1) % n) for j in range(0, n, 2)] for v in range(2)]
    pairs.append([(j, j + n // 2) for j in range(n // 2)])
    engine = FloquetHoneycombDynamicalQECEngine(pairs, x_site=n - 1, z_site=n // 2, max_memory_mb=8)
    result = engine.evaluate(np.linspace(-1, 1, n + 1))
    assert result.isg_rank == 1 + n // 2 and result.logical_qubits_k == n // 2 - 1
    assert result.syndrome_integrity_score == 1
    assert len(result.born_probabilities) == 2**result.logical_qubits_k
    assert sum(result.born_probabilities) == pytest.approx(1)
    state = result.protected_state
    if n == 4:
        for group in engine.checks:
            for word in group:
                np.testing.assert_allclose(
                    engine._apply(state, word), engine.pauli_op(word) @ state
                )
    if n == 12:
        with pytest.raises(ResourceError):
            engine.pauli_op(engine.plaquettes[0])
    with pytest.raises(ValueError):
        engine.evaluate([])
    pairs[2][0] = pairs[2][1]
    with pytest.raises(ValueError, match="exactly once"):
        FloquetHoneycombDynamicalQECEngine(pairs, x_site=0, z_site=1)


def test_supplied_stabilizer_generators_and_isometry_shape():
    from openqml.quantumai import HolographicIsometryCode, build_stabilizer_isometry

    y = np.array([[0, -1j], [1j, 0]])
    v = build_stabilizer_isometry(["-YII", "IXX"])
    np.testing.assert_allclose(np.kron(y, np.eye(4)) @ v, -v)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(2))
    code = HolographicIsometryCode(v, local_dim=2)
    assert (code.n_bdy, code.n_bulk) == (3, 1)
    for invalid in (["XYZ", "-XYZ"], ["XII", "ZII"], ["ZZ", "X"], ["-III"], ["x0"]):
        with pytest.raises(ValueError):
            build_stabilizer_isometry(invalid)
    with pytest.raises(ResourceError):
        build_stabilizer_isometry(["X" * 200], max_memory_mb=1)
    with pytest.raises(ValueError, match="powers"):
        HolographicIsometryCode(np.eye(5)[:, :2], local_dim=2)


@pytest.mark.parametrize("dim", [2, 3])
def test_tree_erasure_channel_and_trace_adjoint(dim):
    from openqml.quantumai import HolographicIsometryCode
    from openqml.quantumai.holographic_bulk_cognition import partial_trace

    code = HolographicIsometryCode.from_tree(local_dim=dim, branching=2, depth=2, seed=24)
    v = code.isometry
    np.testing.assert_allclose(v.conj().T @ v, np.eye(dim), atol=1e-13)
    rho = np.diag(np.arange(1, dim + 1))
    rho = rho / rho.trace()
    full = code.encode_state(rho)
    for region in ([], [0], [1, 3], [0, 1, 2, 3]):
        reduced = code.boundary_erasure_channel(rho, region)
        np.testing.assert_allclose(reduced, partial_trace(full, [dim] * 4, region), atol=1e-13)
        op = np.diag(np.arange(len(reduced)))
        back = code.adjoint_erasure_channel(op, region)
        assert np.trace(op @ reduced) == pytest.approx(np.trace(back @ rho))
    with pytest.raises(ResourceError):
        HolographicIsometryCode.from_tree(
            local_dim=dim, branching=2, depth=1000, seed=3, max_memory_mb=1
        )


def test_supplied_spectrum_and_polynomial_have_independent_lengths():
    from openqml.quantumai import QuantumSingularValueHolonomyEngine

    eigenvalues = np.array([-0.8, -0.3, 0.2, 0.6, 0.9])
    params = dict(spectrum=eigenvalues, evolution_time=0.5)
    signal = QuantumSingularValueHolonomyEngine(**params, coefficients=[0.3, 0.2])
    h = signal.build_semantic_hermitian([1, 2, 3])
    np.testing.assert_allclose(np.linalg.eigvalsh(h), eigenvalues, atol=1e-12)
    report = signal.evaluate([1, 2, 3])
    assert report.effective_unitary.shape == (5, 5)
    assert len(report.born_probabilities) == 3
    assert report.gqsp_spectral_filter_err < 1e-10
    with pytest.raises(ValueError):
        signal.evaluate([])
    with pytest.raises(ValueError):
        QuantumSingularValueHolonomyEngine(**params, coefficients=[1, 1])


def test_redundant_signed_commuting_stabilizers_preserve_code_space():
    from openqml.quantumai import build_stabilizer_isometry

    reference = build_stabilizer_isometry(["XX", "ZZ"])
    # XX * ZZ = -YY. Repeated and identity checks do not reduce the code dimension.
    redundant = build_stabilizer_isometry(["II", "XX", "ZZ", "-YY", "XX", "ZZ"])
    np.testing.assert_allclose(redundant @ redundant.conj().T, reference @ reference.conj().T)
    with pytest.raises(ValueError, match="Inconsistent"):
        build_stabilizer_isometry(["XX", "ZZ", "YY"])
    np.testing.assert_array_equal(build_stabilizer_isometry(["II"] * 5), np.eye(4))
