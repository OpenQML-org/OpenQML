"""Serialized circuit budgets apply before IR object or matrix construction."""

import json

import numpy as np
import pytest

import openqml as oq
from openqml import (
    Circuit,
    ClassicalCondition,
    ConversionError,
    Parameter,
    ValidationError,
    plan_conversion,
)
from tests._comparison import arrays_close


def test_json_register_limit_is_an_optional_import_budget():
    body = oq.Circuit(2, num_clbits=4).x(1).break_loop()
    circuit = oq.Circuit(2).while_loop(None, body)
    if oq.Circuit.from_json(circuit.to_json(), max_register_bits=6) != circuit:
        pytest.fail("Unexpected result.")
    with pytest.raises(ValidationError, match="max_register_bits"):
        oq.convert(
            circuit.to_json(), source="json", target="ir", source_options={"max_register_bits": 5}
        )


def no_construction(monkeypatch):
    import openqml.ir as ir

    def fail(*args, **kwargs):
        pytest.fail("IR construction started before preflight finished")

    monkeypatch.setattr(ir, "Operation", fail)


@pytest.mark.parametrize("encoded", [False, True])
def test_nested_operation_and_depth_limits_precede_construction(monkeypatch, encoded):
    circuit = Circuit(1).x(0).if_else(ClassicalCondition((0,), 0), Circuit(1).ry(0.3, 0))
    value = circuit.to_json() if encoded else circuit.to_dict()
    load = Circuit.from_json if encoded else Circuit.from_dict
    no_construction(monkeypatch)
    for options, location in (
        ({"max_operations": 2}, "operations[1].blocks[0].operations[0]"),
        ({"max_depth": 0}, "operations[1].blocks["),
    ):
        with pytest.raises(ValidationError) as exc:
            load(value, **options)
        if location not in str(exc.value):
            pytest.fail("Unexpected result.")


def test_shared_matrix_entry_and_width_budgets_precede_decoding(monkeypatch):
    identity = np.eye(2)
    circuit = Circuit(1).unitary(identity, 0).channel([identity / np.sqrt(2)] * 2, 0)
    payload = circuit.to_dict()
    no_construction(monkeypatch)
    for options, label in (
        ({"max_matrix_entries": 11}, "max_matrix_entries"),
        ({"max_matrix_qubits": 0}, "max_matrix_qubits"),
    ):
        with pytest.raises(ValidationError, match=label):
            Circuit.from_dict(payload, **options)
    payload["operations"][0]["qubits"] = list(range(100_000))
    with pytest.raises(ValidationError, match="max_matrix_entries"):
        Circuit.from_dict(payload, max_matrix_qubits=100_000)


def test_matrix_and_kraus_boundaries_preserve_density_semantics():
    from openqml import density_matrix

    identity = np.eye(2)
    original = Circuit(1).ry(0.4, 0).unitary(identity, 0).channel([identity / np.sqrt(2)] * 2, 0)
    restored = Circuit.from_json(original.to_json(), max_matrix_qubits=1, max_matrix_entries=12)
    if restored != original:
        pytest.fail("Unexpected result.")
    if not arrays_close(density_matrix(restored), density_matrix(original)):
        pytest.fail("Numerical results differ.")
    if not (
        Circuit.from_dict(Circuit(1).to_dict(), max_operations=0, max_matrix_entries=0)
        == Circuit(1)
    ):
        pytest.fail("Unexpected result.")


def test_expression_depth_node_and_cycle_budgets_precede_construction(monkeypatch):
    payload = Circuit(1).ry(Parameter("theta"), 0).to_dict()
    expression = payload["operations"][0]["params"][0]
    deep = expression
    for _ in range(65):
        deep = {"op": "sin", "args": [deep]}
    from openqml.ir import parameters

    monkeypatch.setattr(parameters, "_expression_node_budget", lambda: 64)
    no_construction(monkeypatch)
    for graph in (deep, {"constant": 0, "terms": {f"p_{i}": 1 for i in range(4096)}}):
        payload["operations"][0]["params"] = [graph]
        with pytest.raises(ValidationError, match="expression.*budget"):
            Circuit.from_dict(payload)
    cycle = {"op": "sin", "args": []}
    cycle["args"].append(cycle)
    payload["operations"][0]["params"] = [cycle]
    with pytest.raises(ValidationError, match="expression.*cycle"):
        Circuit.from_dict(payload)


def test_control_cycle_is_bounded_without_recursion_errors(monkeypatch):
    payload = Circuit(1).if_else(ClassicalCondition((0,), 0), Circuit(1).x(0)).to_dict()
    payload["operations"][0]["blocks"][0] = payload
    no_construction(monkeypatch)
    with pytest.raises(ValidationError, match="cycle"):
        Circuit.from_dict(payload, max_depth=3)


def test_json_byte_budget_counts_utf8_and_rejects_invalid_text():
    payload = Circuit(1).ry(Parameter("\u03b8"), 0).to_dict()
    raw = json.dumps(payload, ensure_ascii=False)
    with pytest.raises(ValidationError, match="max_bytes"):
        Circuit.from_json(raw, max_bytes=len(raw))
    if Circuit.from_json(raw, max_bytes=len(raw.encode())).parameters != ("\u03b8",):
        pytest.fail("Unexpected result.")
    for value in (
        b"{}",
        None,
        raw + "\ud800",
        "[",
        '{"num_qubits":' + "9" * 5000 + "}",
        raw.replace('"num_qubits": 1', '"num_qubits": 1, "num_qubits": 1'),
    ):
        with pytest.raises(ValidationError):
            Circuit.from_json(value)


def test_conversion_propagates_source_and_global_limits_before_construction(monkeypatch):
    raw = Circuit(1).h(0).ry(0.4, 0).to_json()
    no_construction(monkeypatch)
    with pytest.raises(ValidationError, match="max_operations"):
        plan_conversion(
            raw,
            source="json",
            target="openqasm3",
            max_operations=1,
            source_options={"max_operations": 10},
        )
    with pytest.raises(ValidationError, match="max_bytes"):
        plan_conversion(raw, source="json", target="ir", source_options={"max_source_bytes": 1})
    with pytest.raises(ConversionError, match="IR_FRONTEND"):
        plan_conversion(raw, source="json", target="ir", source_options={"unexpected": 1})


@pytest.mark.parametrize(
    "label", ["max_operations", "max_depth", "max_matrix_qubits", "max_matrix_entries", "max_bytes"]
)
@pytest.mark.parametrize("value", [True, -1, 1.5])
def test_ir_budget_options_require_nonnegative_integers(label, value):
    with pytest.raises(ValidationError):
        Circuit.from_json(Circuit(1).to_json(), **{label: value})


def test_ir_import_options_flow_through_layer_capture():
    from openqml import LayerSpec

    raw = Circuit(1).ry(Parameter("feature"), 0).to_json()
    spec = LayerSpec.from_program(
        raw, ["feature"], framework="json", max_source_bytes=len(raw.encode())
    )
    if spec.input_parameters != ("feature",):
        pytest.fail("Unexpected result.")
    with pytest.raises(ValidationError, match="max_bytes"):
        LayerSpec.from_program(raw, ["feature"], framework="json", max_source_bytes=1)


def test_portable_layer_and_checkpoint_readers_share_matrix_budgets():
    from openqml import LayerCheckpoint, LayerSpec

    spec = LayerSpec(Circuit(1).unitary(np.eye(2), 0), (), ())
    checkpoint = LayerCheckpoint(spec, ())
    for model in (spec, checkpoint):
        if type(model).from_json(model.to_json(), max_matrix_entries=4) != model:
            pytest.fail("Unexpected result.")
        with pytest.raises(ValidationError, match="max_matrix_entries"):
            type(model).from_json(model.to_json(), max_matrix_entries=3)
        with pytest.raises(ValidationError, match="max_matrix_qubits"):
            type(model).from_dict(model.to_dict(), max_matrix_qubits=0)


def test_ir_budgets_accept_numpy_integer_configuration():
    circuit = Circuit(1).unitary(np.eye(2), 0)
    if not (
        Circuit.from_json(
            circuit.to_json(),
            max_operations=np.int64(1),
            max_depth=np.int64(0),
            max_matrix_qubits=np.int64(1),
            max_matrix_entries=np.int64(4),
            max_bytes=np.int64(1000),
        )
        == circuit
    ):
        pytest.fail("Unexpected result.")


def test_json_integer_digit_budget_precedes_decimal_conversion():
    with pytest.raises(ValidationError, match="integer literal.*digit budget"):
        Circuit.from_json('{"num_qubits":' + "9" * 5000 + "}")


def test_dense_width_tracks_memory_and_keeps_explicit_limits(monkeypatch):
    import openqml.compute.kernel as kernel
    from openqml.interop.adapters._common import check_matrix_width
    from openqml.ir._serialization import matrix_qubit_budget

    budget = 128 * 4**12
    monkeypatch.setattr(kernel, "resolve_memory_budget_bytes", lambda: budget)
    assert matrix_qubit_budget() == 12
    check_matrix_width(12, None, "op")
    with pytest.raises(oq.ConversionError):
        check_matrix_width(12, 11, "op")
    budget -= 1
    with pytest.raises(oq.ConversionError):
        check_matrix_width(12, 14, "op")
    budget = 128 * 8
    sparse = Circuit(1024).h(1013)
    assert Circuit.from_dict(sparse.to_dict()) == sparse
    matrix = Circuit(1).unitary(np.eye(2), 0).unitary(np.eye(2), 0)
    assert Circuit.from_dict(matrix.to_dict()) == matrix
    budget -= 1
    with pytest.raises(ValidationError, match="max_matrix_entries"):
        Circuit.from_dict(matrix.to_dict(), max_matrix_entries=10**7)


def test_deep_control_graph_roundtrip_bind_compose_hash_and_compile():
    from openqml.ir._control import control_program
    from openqml.ir.compiler import circuit_stats, decompose, fuse_1q_gates, simplify

    leaf = Circuit(1).ry(Parameter("angle"), 0).h(0).h(0)
    circuit = leaf
    for _ in range(1200):
        circuit = Circuit(1).if_else(ClassicalCondition((0,), 0), circuit)
    restored = Circuit.from_json(circuit.to_json(indent=None))
    if restored != circuit or hash(restored) != hash(circuit):
        pytest.fail("Deep control graph changed during JSON interchange")
    if restored.bind({"angle": 0.3}).parameters:
        pytest.fail("Deep block binding lost a parameter")
    mapped = Circuit(2).compose(restored, qubits=(1,), clbits=(2,))
    if mapped.active_wires != (1,) or mapped.num_clbits != 3:
        pytest.fail("Deep block remapping failed")
    if circuit_stats(restored).conditionals != 1200:
        pytest.fail("Deep control statistics are wrong")
    reduced = simplify(restored)
    if circuit_stats(reduced).gates != 1:
        pytest.fail("Deep simplification failed")
    fused = fuse_1q_gates(restored)
    if not fused.parameters:
        pytest.fail("Deep gate fusion lost parameters")
    lowered = decompose(restored, basis={"ry", "rz", "cx"})
    if "h" in {op.name for _, op in lowered.walk_operations()}:
        pytest.fail("Deep decomposition left an unsupported gate")
    entry, code = control_program(restored, 10_000)
    if entry < 0 or len(code) < 1200:
        pytest.fail("Deep control compilation failed")
    with pytest.raises(ValidationError, match="max_depth"):
        Circuit.from_dict(restored.to_dict(), max_depth=100)


def test_deep_json_fallback_preserves_format_and_rejects_invalid_input():
    from openqml.ir._serialization import _iter_deep_json, load_json

    value = {"a": [1, {}, {"b": [True, None, "量子"]}], "c": []}
    for indent in (None, 0, 2, "\t", 80):
        expected = json.dumps(value, indent=indent, allow_nan=False)
        if "".join(_iter_deep_json(value, indent, 100_000)) != expected:
            pytest.fail("Iterative JSON output differs from the standard encoder")
    prefix, suffix = "[" * 1600, "]" * 1600
    for invalid in ('{"a": 1, "a": 2}', "[1,]", "1 2", "NaN"):
        with pytest.raises(ValidationError):
            load_json(prefix + invalid + suffix, 100_000)
    result = load_json(prefix + "5" + suffix, 100_000)
    for _ in range(1600):
        result = result[0]
    if result != 5:
        pytest.fail("Deep JSON fallback returned wrong data")


def test_deep_expression_json_roundtrip():
    value = Parameter("x").sin()
    for _ in range(1600):
        value = value.sin()
    circuit = Circuit(1).rx(value, 0)
    if Circuit.from_json(circuit.to_json(indent=None)) != circuit:
        pytest.fail("Deep expression JSON roundtrip changed semantics")


def test_circuit_json_auto_capacity_supports_large_documents():
    from openqml import CircuitBuilder

    b = CircuitBuilder(1)
    for _ in range(18_000):
        b.x(0)
    circuit = b.build()
    raw = circuit.to_json(indent=None)
    if len(raw.encode()) <= 2_000_000:
        pytest.fail("Exercise a document larger than the previous fixed cap.")
    loaded = Circuit.from_json(raw)
    if len(loaded.operations) != 18_000:
        pytest.fail("Large document did not preserve its circuit.")
    with pytest.raises(ValidationError, match="max_bytes"):
        circuit.to_json(indent=None, max_bytes=2_000_000)
