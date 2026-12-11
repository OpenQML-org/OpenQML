"""
Regression tests for Round-5 IR Core, Control, Clifford, Observables, Parameters & Runtime
Validation fixes.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from openqml.errors import BackendError, ValidationError
from openqml.ir._clifford import sample_clifford_circuit
from openqml.ir._control import coalesce_complementary_if_else
from openqml.ir.core import Circuit, ClassicalCondition, Operation
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.ir.parameters import Expression, Parameter, expression
from openqml.runtime._validation import project_counts, validate_density, validate_state

# ---------------------------------------------------------------------------
# 1. coalesce_complementary_if_else preserves global_phase in all 3 branches
# ---------------------------------------------------------------------------


def test_coalesce_if_else_preserves_global_phase_all_cases():
    cond1 = ClassicalCondition((0,), 1)
    cond0 = ClassicalCondition((0,), 0)

    # Case 1: same condition, prev has then-only, op has else-only
    op1 = Operation(
        "if_else",
        (),
        condition=cond1,
        blocks=(Circuit(1, global_phase=0.25).x(0), Circuit(1, global_phase=math.pi)),
    )
    op2 = Operation(
        "if_else",
        (),
        condition=cond1,
        blocks=(Circuit(1, global_phase=math.pi / 2), Circuit(1, global_phase=0.5).z(0)),
    )
    m1 = coalesce_complementary_if_else((op1, op2), 1, 1)
    assert len(m1) == 1
    assert math.isclose(
        m1[0].blocks[0].global_phase.evaluate({}), 0.25 + math.pi / 2, abs_tol=1e-12
    )
    assert math.isclose(m1[0].blocks[1].global_phase.evaluate({}), 0.5 + math.pi, abs_tol=1e-12)

    # Case 2: same condition, both have then-only -> merge then_blocks and else phases
    op3 = Operation(
        "if_else",
        (),
        condition=cond1,
        blocks=(Circuit(1, global_phase=0.1).x(0), Circuit(1, global_phase=0.3)),
    )
    op4 = Operation(
        "if_else",
        (),
        condition=cond1,
        blocks=(Circuit(1, global_phase=0.2).z(0), Circuit(1, global_phase=0.7)),
    )
    m2 = coalesce_complementary_if_else((op3, op4), 1, 1)
    assert len(m2) == 1
    assert math.isclose(m2[0].blocks[0].global_phase.evaluate({}), 0.3, abs_tol=1e-12)
    assert math.isclose(m2[0].blocks[1].global_phase.evaluate({}), 1.0, abs_tol=1e-12)

    # Case 3: complementary single-bit conditions, both have then-only
    op5 = Operation(
        "if_else",
        (),
        condition=cond1,
        blocks=(Circuit(1, global_phase=0.15).x(0), Circuit(1, global_phase=0.4)),
    )
    op6 = Operation(
        "if_else",
        (),
        condition=cond0,
        blocks=(Circuit(1, global_phase=0.25).z(0), Circuit(1, global_phase=0.6)),
    )
    m3 = coalesce_complementary_if_else((op5, op6), 1, 1)
    assert len(m3) == 1
    assert math.isclose(m3[0].blocks[0].global_phase.evaluate({}), 0.15 + 0.6, abs_tol=1e-12)
    assert math.isclose(m3[0].blocks[1].global_phase.evaluate({}), 0.25 + 0.4, abs_tol=1e-12)


def test_coalesce_if_else_preserves_symbolic_global_phase():
    theta, phi = Parameter("theta"), Parameter("phi")
    cond1 = ClassicalCondition((0,), 1)
    cond0 = ClassicalCondition((0,), 0)
    op1 = Operation(
        "if_else", (), condition=cond1, blocks=(Circuit(1).x(0), Circuit(1, global_phase=theta))
    )
    op2 = Operation(
        "if_else", (), condition=cond0, blocks=(Circuit(1).z(0), Circuit(1, global_phase=phi))
    )
    merged = coalesce_complementary_if_else((op1, op2), 1, 1)
    assert len(merged) == 1
    bindings = {"theta": 1.25, "phi": -0.75}
    assert math.isclose(merged[0].blocks[0].global_phase.evaluate(bindings), -0.75, abs_tol=1e-12)
    assert math.isclose(merged[0].blocks[1].global_phase.evaluate(bindings), 1.25, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. sample_clifford_circuit validates shots and measure_qubits before dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_shots", [0, -5, True, False, 1.5, "4", None])
def test_sample_clifford_circuit_rejects_invalid_shots(bad_shots):
    c = Circuit(2).h(0).cx(0, 1)
    with pytest.raises(ValueError, match="shots"):
        sample_clifford_circuit(c, shots=bad_shots, seed=1)


@pytest.mark.parametrize("bad_mq", [[-1], [2], [0, 99], [[0, 1]]])
def test_sample_clifford_circuit_rejects_invalid_measure_qubits_c_and_py(monkeypatch, bad_mq):
    c = Circuit(2).x(1)
    # Default dispatch (C99 if available)
    with pytest.raises(ValueError, match="measure_qubits"):
        sample_clifford_circuit(c, shots=4, measure_qubits=bad_mq, seed=1)

    # Pure-Python fallback
    import openqml.sim._cpu_kernels as _ck

    monkeypatch.delattr(_ck, "clifford_measure_tableau_z", raising=False)
    with pytest.raises(ValueError, match="measure_qubits"):
        sample_clifford_circuit(c, shots=4, measure_qubits=bad_mq, seed=1)


def test_sample_clifford_circuit_accepts_valid_inputs(monkeypatch):
    c = Circuit(2).x(1)
    import openqml.sim._cpu_kernels as _ck

    monkeypatch.delattr(_ck, "clifford_measure_tableau_z", raising=False)
    samples = sample_clifford_circuit(c, shots=np.int64(4), measure_qubits=[1, 0], seed=1)
    assert samples.shape == (4, 2)
    assert np.all(samples[:, 0] == 1)
    assert np.all(samples[:, 1] == 0)


# ---------------------------------------------------------------------------
# 3. validate_state & validate_density reject string/bytes/object/bool arrays
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_state",
    [
        ["1.0", "0.0"],
        [b"1.0", b"0.0"],
        np.array([1.0, 0.0], dtype=object),
        [True, False],
    ],
)
def test_validate_state_rejects_nonnumeric_dtypes(bad_state):
    c1 = Circuit(1)
    with pytest.raises(BackendError):
        validate_state(bad_state, c1)


@pytest.mark.parametrize(
    "bad_density",
    [
        [["0.5", "0.0"], ["0.0", "0.5"]],
        [[b"0.5", b"0.0"], [b"0.0", b"0.5"]],
        np.array([[0.5, 0.0], [0.0, 0.5]], dtype=object),
        [[True, False], [False, False]],
    ],
)
def test_validate_density_rejects_nonnumeric_dtypes(bad_density):
    c1 = Circuit(1)
    with pytest.raises(BackendError):
        validate_density(bad_density, c1)


def test_validate_state_and_density_accept_numeric_arrays():
    c1 = Circuit(1)
    s = validate_state([1, 0], c1)
    assert s.dtype == np.complex128
    d = validate_density([[0.5, 0.0], [0.0, 0.5]], c1)
    assert d.dtype == np.complex128


# ---------------------------------------------------------------------------
# 4. observables.py: Hamiltonian/SparseHamiltonian validation & __mul__ protocol
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [Hamiltonian, SparseHamiltonian])
def test_hamiltonian_non_iterable_terms_raises_validation_error(cls):
    with pytest.raises(ValidationError):
        cls(123)


def test_pauli_and_hamiltonian_mul_returns_not_implemented_for_non_real():
    class CustomObj:
        def __rmul__(self, other):
            return ("rmul_ok", type(other).__name__)

        def __mul__(self, other):
            return ("mul_ok", type(other).__name__)

    p = PauliString("X", 2.0)
    h = Hamiltonian((p,))

    assert p * CustomObj() == ("rmul_ok", "PauliString")
    assert h * CustomObj() == ("rmul_ok", "Hamiltonian")
    assert CustomObj() * p == ("mul_ok", "PauliString")
    assert CustomObj() * h == ("mul_ok", "Hamiltonian")

    for bad in (True, False, "2.0", 1j):
        with pytest.raises(TypeError):
            _ = p * bad
        with pytest.raises(TypeError):
            _ = bad * p
        with pytest.raises(TypeError):
            _ = h * bad
        with pytest.raises(TypeError):
            _ = bad * h

    # Real non-finite scalars still raise ValidationError
    with pytest.raises(ValidationError):
        _ = p * float("nan")
    with pytest.raises(ValidationError):
        _ = h * float("inf")

    # Valid real scalars work
    assert (p * 0.5).coefficient == 1.0
    assert (np.float64(1.5) * p).coefficient == 3.0
    assert (h * -2).terms[0].coefficient == -4.0
    assert SparseHamiltonian((SparsePauliString(1, ((0, "X"),)),)).num_qubits == 1


# ---------------------------------------------------------------------------
# 5. Expression.__post_init__ validates parameter-free constant domains
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op,args",
    [
        ("div", (expression(1), expression(0))),
        ("log", (expression(-1),)),
        ("log", (expression(0),)),
        ("sqrt", (expression(-1),)),
        ("pow", (expression(-1), expression(0.5))),
    ],
)
def test_raw_expression_rejects_invalid_constant_domain_on_evaluation(op, args):
    raw = Expression(op=op, args=args)
    with np.errstate(all="ignore"), pytest.raises(ValidationError):
        raw.evaluate({})


def test_direct_expression_valid_constant_and_symbolic_roundtrip():
    valid_const = Expression(op="div", args=(expression(3), expression(2)))
    assert math.isclose(valid_const.evaluate({}), 1.5, abs_tol=1e-12)
    rt = Expression.from_dict(valid_const.to_dict())
    assert math.isclose(rt.evaluate({}), 1.5, abs_tol=1e-12)

    x = Parameter("x")
    symbolic = Expression(op="div", args=(expression(1), expression(x)))
    assert math.isclose(symbolic.evaluate({"x": 4.0}), 0.25, abs_tol=1e-12)
    assert Expression.from_dict(symbolic.to_dict()) == symbolic


# ---------------------------------------------------------------------------
# 6. Circuit.operation_at & replace_operation validate path bounds & shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        (),
        (0, 0),
        (5,),
        (-1,),
        (True,),
        (0, 2, 0),
        (0, 0, 5),
        "0",
        {0},
        123,
    ],
)
def test_operation_at_and_replace_operation_validate_path(bad_path):
    cond = ClassicalCondition((0,), 1)
    c = Circuit(1, num_clbits=1).if_else(cond, Circuit(1).x(0), Circuit(1).z(0))
    replacement = Operation("y", (0,))

    with pytest.raises(ValidationError):
        c.operation_at(bad_path)
    with pytest.raises(ValidationError):
        c.replace_operation(bad_path, replacement)


def test_operation_at_and_replace_operation_valid_paths():
    cond = ClassicalCondition((0,), 1)
    c = Circuit(1, num_clbits=1).if_else(cond, Circuit(1).x(0), Circuit(1).z(0))

    assert c.operation_at((0,)).name == "if_else"
    assert c.operation_at((0, 0, 0)).name == "x"
    assert c.operation_at((0, 1, 0)).name == "z"

    c2 = c.replace_operation((0, 1, 0), Operation("y", (0,)))
    assert c2.operation_at((0, 1, 0)).name == "y"
    assert c.operation_at((0, 1, 0)).name == "z"


# ---------------------------------------------------------------------------
# 7. project_counts rejects negative or non-integer classical bit indices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_bits", [(-1,), (0, -2), (True,), (0.5,), ("0",)])
def test_project_counts_rejects_invalid_bit_indices(bad_bits):
    with pytest.raises(ValidationError):
        project_counts({"01": 7, "10": 3}, bad_bits)


def test_project_counts_valid_bits():
    assert project_counts({"01": 7, "10": 3}, (1, 0)) == {"10": 7, "01": 3}
    assert project_counts({"01": 7, "10": 3}, None) == {"01": 7, "10": 3}
