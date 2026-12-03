"""Exhaustive finite-width arithmetic and dynamic selector semantics."""

import numpy as np
import pytest

import openqml as oq
from tests._comparison import arrays_close


def _sdk():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit.classical import expr, types

    if not all(hasattr(expr, name) for name in ("add", "sub", "mul", "index")):
        pytest.skip("The installed Qiskit predates typed arithmetic/index expressions.")
    return qiskit, expr, types


@pytest.mark.parametrize("kind", ["add", "sub", "mul", "left", "right", "index", "nested"])
def test_register_arithmetic_is_modular_and_branch_selection_precedes_writes(kind):
    qiskit, expr, types = _sdk()
    for a in range(4):
        for b in range(4):
            ar, br = qiskit.ClassicalRegister(2, "a"), qiskit.ClassicalRegister(2, "b")
            source = qiskit.QuantumCircuit(qiskit.QuantumRegister(5), ar, br)
            for i in range(4):
                if ((a | (b << 2)) >> i) & 1:
                    source.x(i)
                source.measure(i, i)
            amount = expr.cast(br[0], types.Uint(1))
            if kind == "add":
                predicate = expr.less(expr.add(ar, br), 2)
                expected = (a + b) % 4 < 2
            elif kind == "sub":
                predicate = expr.equal(expr.sub(ar, br), 3)
                expected = (a - b) % 4 == 3
            elif kind == "mul":
                predicate = expr.equal(expr.mul(ar, br), 2)
                expected = (a * b) % 4 == 2
            elif kind == "left":
                predicate = expr.equal(expr.shift_left(ar, amount), 2)
                expected = (a << (b & 1)) % 4 == 2
            elif kind == "right":
                predicate = expr.equal(expr.shift_right(ar, amount), 1)
                expected = a >> (b & 1) == 1
            elif kind == "index":
                predicate = expr.index(ar, amount)
                expected = bool((a >> (b & 1)) & 1)
            else:
                predicate = (
                    expr.logic_xor(expr.equal(ar, br), expr.equal(ar, 0))
                    if hasattr(expr, "logic_xor")
                    else expr.bit_xor(expr.equal(ar, br), expr.equal(ar, 0))
                )
                predicate = expr.logic_and(
                    predicate, expr.not_equal(expr.mul(expr.add(ar, 1), br), 0)
                )
                expected = ((a == b) != (a == 0)) and ((a + 1) * b) % 4 != 0
            with source.if_test(predicate) as otherwise:
                source.x(4)
                source.measure(4, 0)
                source.measure(4, 2)
            with otherwise:
                source.z(4)
                source.measure(4, 0)
                source.measure(4, 2)
            original = source.copy()
            ir = oq.convert(source, target="ir").value
            if source != original:
                pytest.fail("Unexpected result.")
            want = -1 if expected else 1
            obs = oq.PauliString("IIIIZ")
            if oq.expectation(ir, obs) != pytest.approx(want, abs=2e-12):
                pytest.fail((kind, a, b))
            qasm = oq.convert(ir, target="openqasm3").value
            back = oq.convert(qasm, source="openqasm3", target="ir").value
            if oq.expectation(back, obs) != pytest.approx(want, abs=2e-12):
                pytest.fail("Unexpected result.")


def test_provable_index_and_shift_ranges_and_expanded_work_have_bounded_diagnostics():
    qiskit, expr, types = _sdk()
    source = qiskit.QuantumCircuit(1, 2)
    indexed = source.copy()
    with indexed.if_test(expr.index(indexed.cregs[0], 2)):
        indexed.x(0)
    with pytest.raises(oq.ConversionError, match="RANGE"):
        oq.convert(indexed, target="ir")
    for shift in (expr.shift_left, expr.shift_right):
        shifted = source.copy()
        shifted.x(0)
        shifted.measure(0, 0)
        with shifted.if_test(expr.equal(shift(shifted.cregs[0], 2), 0)):
            shifted.x(0)
        circuit = oq.convert(shifted, target="ir").value
        if not arrays_close(oq.density_matrix(circuit).diagonal(), [1, 0]):
            pytest.fail("A shift by the register width must produce zero.")
    dynamic = qiskit.QuantumCircuit(
        qiskit.QuantumRegister(1),
        qiskit.ClassicalRegister(2, "a"),
        qiskit.ClassicalRegister(2, "b"),
    )
    with dynamic.if_test(expr.index(dynamic.cregs[0], dynamic.cregs[1])):
        dynamic.x(0)
    compiled = oq.convert(dynamic, target="ir").value
    if np.argmax(oq.density_matrix(compiled).diagonal().real) != 0:
        pytest.fail("Unexpected result.")
    large = qiskit.QuantumCircuit(1)
    zero = expr.Value(0, types.Uint(200))
    with large.if_test(expr.equal(expr.mul(zero, zero), zero)):
        large.x(0)
    with pytest.raises(oq.ConversionError, match="LIMIT"):
        oq.convert(large, target="ir", max_operations=1000)


def test_constant_unsigned_overflow_folds_phase_and_cirq_preserves_arithmetic_guards():
    qiskit, expr, types = _sdk()
    source = qiskit.QuantumCircuit(1, global_phase=0.2)
    one, three = expr.Value(1, types.Uint(2)), expr.Value(3, types.Uint(2))
    with source.if_test(expr.equal(expr.add(three, one), expr.Value(0, types.Uint(2)))):
        source.x(0)
    ir = oq.convert(source, target="ir").value
    if not arrays_close(oq.statevector(ir), [0, np.exp(0.2j)], atol=2e-14):
        pytest.fail("Numerical results differ.")
    pytest.importorskip("cirq")
    source = qiskit.QuantumCircuit(3, 2)
    source.h(0)
    source.h(1)
    source.measure(0, 0)
    source.measure(1, 1)
    with source.if_test(expr.equal(expr.add(source.cregs[0], 1), 0)):
        source.x(2)
    ir = oq.convert(source, target="ir").value
    converted = oq.convert(ir, target="cirq").value
    back = oq.convert(converted, source="cirq", target="ir").value
    if oq.expectation(back, oq.PauliString("IIZ")) != pytest.approx(0.5):
        pytest.fail("Unexpected result.")


def test_lowered_arithmetic_runs_as_native_aer_equality_feedforward():
    qiskit, expr, _ = _sdk()
    pytest.importorskip("qiskit_aer")
    a, out = qiskit.ClassicalRegister(2, "a"), qiskit.ClassicalRegister(1, "out")
    source = qiskit.QuantumCircuit(qiskit.QuantumRegister(3), a, out)
    source.h(0)
    source.h(1)
    source.measure(0, a[0])
    source.measure(1, a[1])
    with source.if_test(expr.equal(expr.add(a, 1), 0)):
        source.x(2)
    source.measure(2, out[0])
    ir = oq.convert(source, target="ir").value
    expected = {"000", "100", "010", "111"}
    if set(oq.sample(ir, shots=128, seed=17)) != expected:
        pytest.fail("Unexpected result.")
    if set(oq.sample(ir, shots=128, seed=17, backend="aer")) != expected:
        pytest.fail("Unexpected result.")


def test_indexed_store_reads_address_and_rhs_before_mutation():
    qiskit, expr, _ = _sdk()
    for initial in range(16):
        data = qiskit.ClassicalRegister(4, "data")
        native = qiskit.QuantumCircuit(qiskit.QuantumRegister(1), data)
        native.store(data, initial)
        dest = expr.index(data, expr.bit_and(data, 3))
        native.store(dest, expr.logic_not(dest))
        expected = initial ^ (1 << (initial & 3))
        circuit = oq.convert(native, target="ir").value
        if not (
            oq.sample(circuit, shots=3, classical_bits=tuple(range(4)))
            == {format(expected, "04b")[::-1]: 3}
        ):
            pytest.fail("Unexpected result.")


def test_guarded_dynamic_read_invalidated_by_write():
    qiskit, expr, _ = _sdk()
    addr, data = qiskit.ClassicalRegister(2, "addr"), qiskit.ClassicalRegister(3, "data")
    native = qiskit.QuantumCircuit(qiskit.QuantumRegister(3), addr, data)
    native.x(0)
    native.measure(0, addr[1])
    native.measure(0, data[2])
    with native.if_test(expr.less(addr, 3)):
        with native.if_test(expr.index(data, addr)):
            native.x(2)
    if np.argmax(oq.density_matrix(oq.convert(native, target="ir").value).diagonal().real) != 5:
        pytest.fail("Unexpected result.")
    with native.if_test(expr.less(addr, 3)):
        native.measure(0, addr[0])
        with native.if_test(expr.index(data, addr)):
            native.x(1)
    checked = oq.convert(native, target="ir").value
    with pytest.raises(oq.ValidationError, match="CLASSICAL_INDEX_RANGE"):
        oq.sample(checked, shots=3)
