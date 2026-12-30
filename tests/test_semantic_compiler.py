"""Algebraic certificates must remain distinct from binding-specific checks."""

import json
import random
from dataclasses import replace

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close


def random_circuit(seed, width=3, gates=18):
    rng = random.Random(seed)
    builder = oq.CircuitBuilder(width)
    theta = oq.Parameter("theta")
    for _ in range(gates):
        name = rng.choice(("h", "x", "ry", "rz", "rx", "cx", "cz", "swap", "cp"))
        a, b = rng.sample(range(width), 2)
        if name in {"ry", "rz", "rx"}:
            getattr(builder, name)(theta * rng.choice((-0.5, 0.5, 1.0)), a)
        elif name == "cp":
            builder.cp(theta / 2, a, b)
        elif name in {"cx", "cz", "swap"}:
            getattr(builder, name)(a, b)
        else:
            getattr(builder, name)(a)
    return builder.build()


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("target", ("qiskit", "cirq", "pennylane", "openqasm2", "openqasm3"))
def test_random_circuit_roundtrips_against_independent_native_runtimes(seed, target):
    pytest.importorskip("qiskit" if target.startswith("openqasm") else target)
    if target == "openqasm3":
        pytest.importorskip("qiskit_qasm3_import")
    source = random_circuit(seed)
    bindings = {"theta": 0.319}
    plan = oq.plan_conversion(source, target=target)
    if target in {"pennylane", "openqasm2"}:
        plan = oq.plan_conversion(source, target=target, bindings=bindings)
        bindings = None
    check = plan.verify(bindings, mode="native", max_qubits=3)
    if not (check.matched and check.checked_inputs == 8):
        pytest.fail("Unexpected result.")
    if not (check.max_absolute_error < 1e-12):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize("target", ("ir", "json", "qiskit", "cirq", "openqasm3"))
def test_certified_symbolic_export_includes_all_bindings_and_phase(target):
    if target in {"qiskit", "cirq"}:
        pytest.importorskip(target)
    angle = oq.Parameter("theta")
    source = oq.Circuit(3).h(2).rz(angle, 0).cp(angle / 2, 0, 1).swap(1, 2)
    certified = oq.compile_verified(source, target=target)
    if not (certified.proof.proven and certified.proof.semantics == "unitary"):
        pytest.fail("Unexpected result.")
    if certified.proof.parameters != ("theta",):
        pytest.fail("Unexpected result.")
    data = json.loads(certified.proof.to_json())
    if data["parameter_domain"] != "all_real_bindings_where_expressions_are_defined":
        pytest.fail("Unexpected result.")
    if data["target_execution_checked"] is not False:
        pytest.fail("Unexpected result.")
    if data["numeric_constants"] != "exact_stored_binary_rationals":
        pytest.fail("Unexpected result.")


def test_bad_symbolic_adapter_can_pass_one_binding_but_never_get_a_certificate():
    source = oq.Circuit(1).ry(oq.Parameter("theta"), 0)
    adapter = oq.FrameworkAdapter(
        "wrong-sign-proof-fixture",
        lambda value: value,
        lambda circuit: oq.Circuit(1).ry(-oq.Parameter("theta"), 0),
    )
    oq.register_adapter(adapter)
    try:
        # The exported circuit is deliberately wrong away from theta=0.
        plan = oq.plan_conversion(source, target=adapter.name)
        if oq.prove_equivalence(source, plan.export().value).proven:
            pytest.fail("Unexpected result.")
        with pytest.raises(oq.ConversionError, match="SEMANTIC_PROOF_INCONCLUSIVE"):
            plan.certify()
        a, b = source.bind({"theta": 0}), plan.export().value.bind({"theta": 0})
        if not arrays_close(oq.statevector(a), oq.statevector(b)):
            pytest.fail("Numerical results differ.")
    finally:
        oq.unregister_adapter(adapter.name)


def test_deep_readout_and_qaoa_exports_use_bounded_exact_proofs():
    deep = oq.DeepQuantumPlan(3).spec.circuit
    result = oq.compile_verified(deep, target="openqasm3", max_work=100_000)
    if not (result.proof.proven and result.proof.method == "compositional_instrument"):
        pytest.fail("Unexpected result.")
    matrix = np.eye(6) + np.full((6, 6), 0.312)
    problem = oq.finance.CardinalityProblem(matrix, np.linspace(-0.5, 0.2, 6), 2)
    circuit = oq.finance.CardinalityQAOAPlan(problem).spec.circuit
    if not (oq.compile_verified(circuit, target="openqasm3", max_work=100_000).proof.proven):
        pytest.fail("Unexpected result.")
    pytest.importorskip("cirq")
    if not (oq.compile_verified(circuit, target="cirq", max_work=100_000).proof.proven):
        pytest.fail("Unexpected result.")


def test_runtime_equivalence_matches_recurrent_measurement_paths():
    phase = oq.Parameter("angle")
    prefix = oq.Circuit(2, num_clbits=2).classical_set(0, 1)
    body = oq.Circuit(2, num_clbits=2).h(0).measure(0, 0).rx(phase, 1).reset(0)
    source = prefix.while_loop(oq.ClassicalCondition((0, 1), 1), body)
    target = prefix.barrier().while_loop(oq.ClassicalCondition((1, 0), 2), body.barrier().id(1))
    proof = oq.prove_equivalence(source, target, max_work=1000)
    if not (proof.proven and proof.method == "control_bisimulation"):
        pytest.fail("Unexpected result.")
    if not (proof.check(source, target)):
        pytest.fail("Unexpected result.")
    if oq.prove_equivalence(source, target.z(1)).proven:
        pytest.fail("Unexpected result.")
    infinite = oq.Circuit(2, num_clbits=2).while_loop(None, oq.Circuit(2).id(0))
    if oq.prove_equivalence(source, infinite).proven:
        pytest.fail("Unexpected result.")


def test_large_phase_polynomial_proves_nonlocal_symbolic_rewrite_without_state(monkeypatch):
    import openqml.simulator as simulator

    monkeypatch.setattr(
        simulator, "_initial_state", lambda *a, **k: pytest.fail("Dense state allocated")
    )
    theta = oq.Parameter("theta")
    left, right = oq.CircuitBuilder(1024), oq.CircuitBuilder(1024)
    for q in range(128):
        left.rzz(theta * 0.5, q, 1023 - q)
        right.cx(q, 1023 - q).rz(theta * 0.5, 1023 - q).cx(q, 1023 - q)
    source, target = left.build(), right.build()
    proof = oq.prove_equivalence(source, target)
    if not (proof.proven and proof.method == "phase_polynomial"):
        pytest.fail("Unexpected result.")
    if not (proof.check(source, target)):
        pytest.fail("Unexpected result.")
    if proof.check(source, target.x(0)):
        pytest.fail("Unexpected result.")
    if not (proof.work < 20_000):
        pytest.fail("Unexpected result.")


def test_phase_and_wire_mutations_are_not_proved_and_pi_is_not_rounded():
    theta = oq.Parameter("theta")
    source = oq.Circuit(2).rz(theta, 0).cx(0, 1)
    if oq.prove_equivalence(source, oq.Circuit(2).rz(theta, 1).cx(1, 0)).proven:
        pytest.fail("Unexpected result.")
    if oq.prove_equivalence(source, source.with_global_phase(0.1)).proven:
        pytest.fail("Unexpected result.")
    if not (
        oq.prove_equivalence(source, source.with_global_phase(0.1), phase_sensitive=False).proven
    ):
        pytest.fail("Unexpected result.")
    # A binary approximation of pi/2 is not promoted to the named exact S gate.
    if oq.prove_equivalence(oq.Circuit(1).s(0), oq.Circuit(1).p(np.pi / 2, 0)).proven:
        pytest.fail("Unexpected result.")


def test_clifford_projective_proof_does_not_hide_phase_in_strict_mode():
    left = oq.Circuit(2).h(0).cx(0, 1).h(0).h(1)
    right = oq.Circuit(2).h(1).cx(1, 0)
    proof = oq.prove_equivalence(left, right, phase_sensitive=False)
    if not (proof.proven and proof.method == "clifford_conjugation"):
        pytest.fail("Unexpected result.")
    if proof.to_dict()["global_phase"] != "ignored":
        pytest.fail("Unexpected result.")
    if oq.prove_equivalence(left, right.with_global_phase(0.125)).proven:
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "name",
    (
        "rx",
        "ry",
        "rxx",
        "ryy",
        "rzz",
        "u",
        "crx",
        "cry",
        "crz",
        "cp",
        "sx",
        "sxdg",
        "iswap",
        "cy",
        "cz",
        "swap",
    ),
)
def test_exact_word_rewrites_agree_with_complete_independent_operator_columns(name):
    from openqml.semantics import _word

    theta = oq.Parameter("theta")
    params = (
        (theta, theta / 2, -theta)
        if name == "u"
        else (theta,)
        if name in {"rx", "ry", "rxx", "ryy", "rzz", "crx", "cry", "crz", "cp"}
        else ()
    )
    arity = 1 if name in {"rx", "ry", "u", "sx", "sxdg"} else 2
    source = oq.Circuit(arity, (oq.Operation(name, tuple(range(arity)), params),))
    form, _ = _word(source, 10_000, 100_000)
    operations = []
    for gate, wires, angle, matrix in form[0]:
        if gate in {"p", "rz"}:
            value = sum(
                float(coefficient) * (0.41 if atom == ("parameter", "theta") else 1)
                for atom, coefficient in angle
            )
            operations.append(oq.Operation(gate, wires, (value,)))
        else:
            operations.append(oq.Operation(gate, wires, matrix=matrix))
    phase = sum(
        float(coefficient)
        * (0.41 if atom == ("parameter", "theta") else np.pi if atom == ("pi",) else 1)
        for atom, coefficient in form[1]
    )
    normalized = oq.Circuit(arity, tuple(operations)).with_global_phase(phase)
    bound = source.bind({"theta": 0.41}) if source.parameters else source
    for index in range(1 << arity):
        prefix = oq.Circuit(arity)
        for q in range(arity):
            if index & (1 << (arity - q - 1)):
                prefix = prefix.x(q)
        if not arrays_close(
            oq.statevector(prefix.compose(bound)),
            oq.statevector(prefix.compose(normalized)),
            atol=1e-12,
        ):
            pytest.fail("Numerical results differ.")


def test_proof_bounds_precede_serialization_and_opaque_identities_remain_inconclusive(monkeypatch):
    circuit = oq.Circuit(9000)
    monkeypatch.setattr(
        oq.Circuit, "to_json", lambda *a, **k: pytest.fail("Unbounded serialization")
    )
    with pytest.raises(oq.ResourceError, match="max_qubits"):
        oq.prove_equivalence(circuit, circuit, max_qubits=100)


def test_effectful_identity_is_scoped_to_instrument_and_different_channel_is_unproved():
    source = oq.Circuit(1).h(0).amplitude_damping(0.2, 0).measure_all()
    proof = oq.prove_equivalence(source, replace(source))
    if not (proof.proven and proof.semantics == "quantum_instrument"):
        pytest.fail("Unexpected result.")
    if oq.prove_equivalence(
        source, oq.Circuit(1).h(0).amplitude_damping(0.3, 0).measure_all()
    ).proven:
        pytest.fail("Unexpected result.")


def test_coverage_is_a_diagnostic_matrix_without_sdk_execution():
    matrix = oq.semantic_coverage()
    if matrix["native_execution_checked"] is not False:
        pytest.fail("Unexpected result.")
    rows = {row["feature"]: row["targets"] for row in matrix["rows"]}
    if not (rows["clifford_unitary"]["qiskit"]["supported"]):
        pytest.fail("Unexpected result.")
    if rows["symbolic_rotations"]["openqasm2"]["supported"]:
        pytest.fail("Unexpected result.")
    if rows["explicit_noise_channel"]["openqasm3"]["supported"]:
        pytest.fail("Unexpected result.")
    if "CHANNEL_UNSUPPORTED" not in rows["explicit_noise_channel"]["openqasm3"]["diagnostics"]:
        pytest.fail("Unexpected result.")


def test_symbolic_coefficient_growth_is_bounded_before_certificate_serialization():
    angle = oq.Parameter("theta").sin()
    for _ in range(5):
        angle = angle * 1e308
    with pytest.raises(oq.ResourceError, match="coefficient complexity"):
        oq.prove_equivalence(oq.Circuit(1).rz(angle, 0), oq.Circuit(1), max_coefficient_bits=4096)


@pytest.mark.parametrize("seed", range(8))
def test_random_phase_circuit_and_inverse_have_exact_identity_certificate(seed):
    rng = random.Random(seed)
    builder = oq.CircuitBuilder(8)
    theta = oq.Parameter("theta")
    for _ in range(64):
        a, b = rng.sample(range(8), 2)
        name = rng.choice(("x", "y", "s", "t", "cx", "cp", "rz", "swap"))
        if name in {"cp", "rz"}:
            getattr(builder, name)(theta * 0.5, a, b) if name == "cp" else builder.rz(
                theta * 0.5, a
            )
        elif name in {"cx", "swap"}:
            getattr(builder, name)(a, b)
        else:
            getattr(builder, name)(a)
    circuit = builder.build()
    proof = oq.prove_equivalence(circuit.compose(oq.inverse(circuit)), oq.Circuit(8))
    if not (proof.proven and proof.method == "phase_polynomial"):
        pytest.fail("Unexpected result.")


@pytest.mark.parametrize(
    "name", ("h", "x", "y", "z", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap")
)
def test_exact_integer_clifford_rules_agree_with_independent_native_operators(name):
    from openqml.ir._clifford import PackedPaulis

    operator = pytest.importorskip("qiskit.quantum_info").Operator
    width = 2 if name in {"cx", "cy", "cz", "swap", "iswap"} else 1
    wires = tuple(range(width))
    circuit = oq.Circuit(width, (oq.Operation(name, wires),))
    unitary = np.asarray(operator(oq.convert(circuit, target="qiskit").value).data)

    def pauli(x, z, phase):
        matrix = np.zeros((1 << width, 1 << width), dtype=complex)
        for column in range(1 << width):
            matrix[column ^ x, column] = 1j**phase * (-1) ** ((column & z).bit_count())
        return matrix

    words = [(x, z) for x in range(1 << width) for z in range(1 << width)]
    for inverse in (False, True):
        packed = PackedPaulis()
        for q in wires:
            packed.columns[q] = (
                sum(((x >> q) & 1) << i for i, (x, _) in enumerate(words)),
                sum(((z >> q) & 1) << i for i, (_, z) in enumerate(words)),
            )
        packed.apply(name, wires, inverse=inverse)
        matrix = unitary.conj().T if inverse else unitary
        for (x, z), result in zip(words, packed.rows(wires, len(words)), strict=True):
            before = pauli(x, z, (x & z).bit_count())
            if not arrays_close(pauli(*result), matrix @ before @ matrix.conj().T, atol=1e-12):
                pytest.fail("Numerical results differ.")
