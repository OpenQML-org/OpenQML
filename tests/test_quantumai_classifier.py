"""State and circuit inputs for the HQ-QID prototype classifier."""

import numpy as np
import pytest

import openqml as oq


def test_encoder_and_state_classification_use_the_public_namespace():
    assert oq.QuantumStateClassifier is oq.quantumai.QuantumStateClassifier
    assert oq.QuantumOmegaClosedLoop is oq.quantumai.QuantumOmegaClosedLoop
    vocab = oq.CharacterQuantumVocabulary().fit_texts(["量子"])
    for mode in ("qrac", "unitary"):
        config = oq.QuantumEncodingConfig(2, mode, "none", encoding_layers=2)
        encoder = oq.CharacterQuantumEncoder(vocab, config)
        states = encoder.encode_text("量子量子")
        labels = ["first", "second", "first", "second"]
        model = oq.QuantumStateClassifier().fit(states, labels)
        assert model.score(states, labels) == 1.0
        circuits = [encoder.to_circuit(s.token_id) for s in states]
        vectors = np.stack([oq.statevector(c) for c in circuits])
        np.testing.assert_array_equal(model.predict(vectors), labels)
        np.testing.assert_allclose(model.transform(vectors), model.transform(states), atol=1e-7)


def test_pure_state_bures_distances_use_complex_fidelities():
    psi = np.array([[1, 1j], [1, -1j]], dtype=complex) / np.sqrt(2)
    model = oq.QuantumStateClassifier().fit(psi, [7, -4])
    np.testing.assert_array_equal(model.classes_, [-4, 7])
    np.testing.assert_array_equal(model.predict(1j * psi), [7, -4])
    d = model.transform(np.eye(2))
    np.testing.assert_allclose(d, 2 - np.sqrt(2), atol=1e-12)
    np.testing.assert_allclose(model.transform(psi), model.transform(1j * psi), atol=1e-12)
    np.testing.assert_allclose(
        model.transform([np.eye(2) / 2])[0, 0], model.transform([np.eye(2) / 2])[0, 1], atol=1e-10
    )


@pytest.mark.parametrize("noisy", [False, True])
def test_subsystem_readout_matches_ordered_partial_trace(noisy):
    c = oq.Circuit(3).ry(oq.Parameter("x"), 2).s(2).h(0).cx(2, 1).rx(0.3, 0)
    if noisy:
        c = c.amplitude_damping(0.25, 2)
    features = np.array([[0.1], [0.2], [2.8], [3.0]])
    labels = [0, 0, 1, 1]
    rho = oq.density_matrix(c, {"x": features[:, 0]}, backend="numpy")
    targets = np.einsum("nabcdbf->ncafd", rho.reshape((4,) + (2,) * 6)).reshape(4, 4, 4)
    model = oq.QuantumOmegaClosedLoop().ssl_active.classifier(c, wires=(2, 0))
    np.testing.assert_allclose(model._encode(features), targets, atol=1e-13)
    reference = oq.QuantumStateClassifier().fit(targets, labels)
    np.testing.assert_allclose(
        model.fit(features, labels).transform(features), reference.transform(targets), atol=1e-7
    )


def test_local_classifier_on_large_sparse_register_honors_policy():
    width = 10**30
    c = oq.Circuit(width).ry(oq.Parameter("angle"), width - 1).cx(width - 1, 3)
    x = np.array([[0.0], [0.1], [3.0], [3.1]])
    y = [4, 4, 9, 9]
    model = oq.QuantumStateClassifier(c, wires=(3,), max_memory_mb=1)
    model.fit(x, y)
    np.testing.assert_array_equal(model.predict([[0.3], [2.9]]), [4, 9])
    with pytest.raises(oq.ResourceError):
        oq.QuantumStateClassifier(c).fit(x, y)
    with oq.compute_context(policy=oq.ComputePolicy(max_memory_mb=1e-5)):
        with pytest.raises(oq.ResourceError):
            model.predict(x)


def test_state_classifier_rejects_invalid_batches_and_labels():
    model = oq.QuantumStateClassifier()
    with pytest.raises(oq.ValidationError, match="fit"):
        model.predict(np.eye(2))
    for invalid in ([], [1, 0], [[1, 1]], [[np.nan, 0]], [np.diag([-1, 2])]):
        with pytest.raises(oq.ValidationError):
            model.fit(invalid, [0])
    model.fit(np.eye(2), ["a", "b"])
    with pytest.raises(oq.ValidationError, match="dimension"):
        model.predict(np.eye(3))
    with pytest.raises(oq.ValidationError, match="label"):
        model.score(np.eye(2), ["a"])
    with pytest.raises(oq.ValidationError):
        oq.QuantumStateClassifier(oq.Circuit(3), wires=(1, 1))
    with pytest.raises(oq.ValidationError):
        oq.QuantumStateClassifier(oq.Circuit(1).rx(oq.Parameter("x"), 0)).fit([[0, 1]], [1])
    with pytest.raises(ValueError) as caught:
        oq.quantumai.optimal_dqi_jacobi_weights(3, 4)
    assert isinstance(caught.value, oq.ValidationError)
    assert caught.value.code == "INVALID_DQI_DEGREE"


def test_circuit_classifier_with_parameterized_openqasm():
    source = 'OPENQASM 3.0; include "stdgates.inc"; input float[64] theta; qubit q; ry(theta) q;'
    classifier = oq.QuantumStateClassifier(source, backend="numpy")
    labels = ["north", "south"]
    classifier.fit([[0], [np.pi]], labels)
    assert classifier.score([[0.2], [np.pi - 0.2]], labels) == 1.0
