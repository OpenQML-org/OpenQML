"""Dimension-independent quantum encoders, learners and retrieval."""

import numpy as np
import pytest

from openqml.errors import ResourceError
from openqml.quantum_ai import (
    FullQuantumAI,
    FullQuantumAIConfig,
    FullSLDQFIMContinualLearner,
    MagnusLieTextEncoder,
    NonCommutativeQuantumTextEncoder,
    QuantumEntangledDAM,
    QuotientQNGRiemannianLearner,
    RiemannianSemanticHamiltonianLearner,
)
from openqml.quantum_ai.full_quantum_ai import _diagonal_gibbs
from openqml.sim._mps import mps_inner_product


def test_full_model_register_units_and_vectors_are_budgeted():
    model = FullQuantumAI(FullQuantumAIConfig(num_qubits=4, max_memory_mb=64))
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
        FullQuantumAI(FullQuantumAIConfig(num_qubits=100_000, max_memory_mb=1))
    limited = FullQuantumAI(FullQuantumAIConfig(num_qubits=4, max_encoded_units=2))
    with pytest.raises(ValueError, match="max_encoded_units"):
        limited.to_circuit(prompt)


def test_full_model_retrieves_all_memory_states():
    model = FullQuantumAI(FullQuantumAIConfig(num_qubits=3, max_memory_mb=64))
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
        expected = QuantumEntangledDAM(np.eye(len(psi)), p_body=order).quantum_gibbs_retrieve(psi)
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
    encoder = encoder_cls(dim=dim, max_memory_mb=64)
    learner = learner_cls(n_classes=3, dim=dim, max_memory_mb=64)
    assert encoder.generators.shape == (dim**2 - 1, dim, dim)
    np.testing.assert_allclose(
        encoder.generators.reshape(dim**2 - 1, -1).conj()
        @ encoder.generators.reshape(dim**2 - 1, -1).T,
        np.eye(dim**2 - 1),
        atol=1e-12,
    )
    corpus = [("quantum state", 0), ("stock market", 1), ("geometry", 2)]
    initial, final = getattr(learner, train_method)(encoder, corpus, epochs=2)
    assert np.isfinite(initial) and np.isfinite(final)
    np.testing.assert_allclose(sum(learner.povms), np.eye(dim), atol=1e-12)
    np.testing.assert_allclose(learner.u_sem.conj().T @ learner.u_sem, np.eye(dim), atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(encoder.encode_state("new text")), 1)
    if isinstance(learner, QuotientQNGRiemannianLearner):
        metric = learner.compute_mixed_sld_qfim(encoder, corpus)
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
        NonCommutativeQuantumTextEncoder(dim=1024, max_memory_mb=64)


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
    from openqml.quantum_ai import MultiscaleMagnusSU4Encoder

    encoder = MultiscaleMagnusSU4Encoder(d=8, max_memory_mb=64)
    assert encoder.n_gen == 63
    encoder.seen_subs = {-1}
    u = encoder.encode_unitary("unseen")
    assert u.shape == (8, 8)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(8), atol=1e-12)
    assert not np.allclose(u, np.eye(8))
    assert np.isfinite(encoder.polysemy_and_bch_witness("alpha beta")["magnus_spectral_budget"])


def test_center_entropy_uses_only_entangled_component():
    from openqml.quantum_ai.native_quantum_ai import _mps_center_entropy_bits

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
    from openqml.quantum_ai.full_quantum_ai import _normalized_overlaps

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
    model = FullQuantumAI(FullQuantumAIConfig(num_qubits=5, observable_fraction=fraction))
    docs = [chr(0x1F340 + i) for i in range(4)]
    with pytest.raises(ValueError, match="ingest"):
        model.ask(docs[0])
    assert model.ingest(docs) == len(docs)
    assert model._select_units(docs[0]) != model._select_units(docs[1])
    response = model.ask(docs[1], multi_hop=True)
    assert response.answer in docs
    assert response.answer == response.supporting_facts[0]
    np.testing.assert_allclose(response.born_probabilities.sum(), 1)
