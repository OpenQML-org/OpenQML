import pytest

import openqml as oq


def test_openfermion_sparse_roundtrip_preserves_terms_and_width():
    sdk = pytest.importorskip("openfermion")
    operator = sdk.QubitOperator("X0 X2", 0.75) - sdk.QubitOperator("Z1", 0.5)
    observable = oq.from_openfermion(operator, num_qubits=8)
    if observable.num_qubits != 8 or oq.to_openfermion(observable) != operator:
        pytest.fail("OpenFermion Pauli operators must keep their sparse sites.")
    with pytest.raises(oq.ValidationError, match="real Pauli"):
        oq.from_openfermion(sdk.QubitOperator("X0", 1j))


def test_stim_preserves_pauli_sign_and_classical_storage():
    pytest.importorskip("stim")
    circuit = oq.Circuit(3).h(0).cx(0, 2)
    if oq.expectation(circuit, "XIX", backend="stim") != 1:
        pytest.fail("Stim changed the Bell correlation.")
    measured = circuit.x(1).measure(1, 2).measure(0, 0).measure(2, 1).classical_set(2, 0)
    counts = oq.sample(measured, 64, backend="stim")
    if not set(counts) <= {"000", "110"} or sum(counts.values()) != 64:
        pytest.fail("Stim records must follow the IR classical write order.")
