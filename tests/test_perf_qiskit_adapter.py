"""Correctness and large-scale scaling tests for the Qiskit interop adapter."""

import math
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ConversionError
from openqml.interop.adapters.qiskit import (
    _logical_layout,
    _pauli_operator,
    from_qiskit,
    to_qiskit,
)
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.ir.parameters import Parameter as IRParameter


def _build_large_qiskit_circuit(num_qubits: int, num_gates: int, *, symbolic: bool = False):
    from qiskit.circuit import Parameter, QuantumCircuit

    qc = QuantumCircuit(num_qubits, num_qubits)
    params = [Parameter(f"theta_{i}") for i in range(16)] if symbolic else None
    for i in range(num_gates):
        q0 = i % num_qubits
        q1 = (i + 1) % num_qubits
        kind = i % 6
        if kind == 0:
            qc.h(q0)
        elif kind == 1:
            qc.rx(params[i % 16] if symbolic else 0.123, q0)
        elif kind == 2:
            qc.cx(q0, q1)
        elif kind == 3:
            qc.rz(params[(i + 3) % 16] * 0.5 + 0.1 if symbolic else 0.456, q0)
        elif kind == 4:
            qc.cz(q0, q1)
        else:
            qc.ry(0.789, q0)
    return qc


def test_qiskit_adapter_strict_lazy_imports():
    script = (
        "import sys\n"
        "import openqml\n"
        "import openqml.interop\n"
        "import openqml.interop.adapters.qiskit\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax', 'qiskit', 'sympy')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


def test_all_standard_gates_and_aliases_exact_roundtrip():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit.library import CU1Gate, U1Gate, U2Gate, U3Gate
    from qiskit.quantum_info import Operator

    qc = qiskit.QuantumCircuit(3)
    qc.global_phase = 0.37
    qc.id(0)
    qc.x(0)
    qc.y(1)
    qc.z(2)
    qc.h(0)
    qc.s(1)
    qc.sdg(2)
    qc.t(0)
    qc.tdg(1)
    qc.sx(2)
    qc.sxdg(0)
    qc.rx(0.11, 0)
    qc.ry(0.22, 1)
    qc.rz(0.33, 2)
    qc.p(0.44, 0)
    qc.u(0.15, 0.25, 0.35, 1)
    qc.append(U1Gate(0.55), [2])
    qc.append(U2Gate(0.65, 0.75), [0])
    qc.append(U3Gate(0.12, 0.23, 0.34), [1])
    qc.cx(0, 1)
    qc.cy(1, 2)
    qc.cz(2, 0)
    qc.swap(0, 2)
    qc.ch(1, 0)
    qc.iswap(0, 1)
    qc.rxx(0.41, 0, 1)
    qc.ryy(0.42, 1, 2)
    qc.rzz(0.43, 2, 0)
    qc.cp(0.45, 0, 2)
    qc.append(CU1Gate(0.46), [1, 2])
    qc.crx(0.47, 0, 1)
    qc.cry(0.48, 1, 2)
    qc.crz(0.49, 2, 0)
    qc.ccx(0, 1, 2)
    qc.cswap(2, 0, 1)

    ir = from_qiskit(qc)
    rebuilt = to_qiskit(ir)
    ir2 = from_qiskit(rebuilt)

    assert ir == ir2
    assert np.allclose(Operator(qc).data, Operator(rebuilt).data, atol=1e-12)


def test_measurements_reset_barrier_roundtrip():
    qiskit = pytest.importorskip("qiskit")

    qc = qiskit.QuantumCircuit(4, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier(0, 1, 3)
    qc.measure(0, 0)
    qc.measure(1, 2)
    qc.reset(2)
    qc.measure(2, 1)

    ir = from_qiskit(qc)
    rebuilt = to_qiskit(ir)
    ir2 = from_qiskit(rebuilt)

    assert ir == ir2
    assert [op.name for op in ir.operations] == [
        "h",
        "cx",
        "barrier",
        "measure",
        "measure",
        "reset",
        "measure",
    ]
    assert ir.operations[2].qubits == (0, 1, 3)
    assert ir.operations[3].clbits == (0,)
    assert ir.operations[4].clbits == (2,)
    assert ir.operations[6].clbits == (1,)


def test_symbolic_parameters_paramvector_and_expressions_roundtrip():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit import Parameter, ParameterVector
    from qiskit.quantum_info import Operator

    a = Parameter("alpha")
    b = Parameter("beta")
    vec = ParameterVector("v", 3)

    qc = qiskit.QuantumCircuit(3)
    qc.global_phase = 0.25 * a + 0.1
    qc.rx(a, 0)
    qc.ry(vec[0], 1)
    qc.rz(vec[1] * 0.5 + 0.2, 2)
    qc.rxx(a + 2.0 * b, 0, 1)
    qc.ryy(a.sin() + vec[2], 1, 2)
    qc.u(a, b * 0.3, vec[0] + 0.4, 0)
    qc.rx(a, 2)
    qc.rz(vec[1] * 0.5 + 0.2, 1)

    ir = from_qiskit(qc)
    rebuilt = to_qiskit(ir)

    assert set(ir.parameters) == {"alpha", "beta", "v[0]", "v[1]", "v[2]"}
    assert len(rebuilt.parameters) == 5

    vals = {"alpha": 0.31, "beta": -0.47, "v[0]": 0.19, "v[1]": 0.83, "v[2]": -0.22}
    qiskit_bind = {p: vals[p.name] for p in qc.parameters}
    rebuilt_bind = {p: vals[p.name] for p in rebuilt.parameters}

    assert np.allclose(
        Operator(qc.assign_parameters(qiskit_bind)).data,
        Operator(rebuilt.assign_parameters(rebuilt_bind)).data,
        atol=1e-12,
    )


def test_custom_gate_impostor_and_limits_preserved():
    qiskit = pytest.importorskip("qiskit")
    from qiskit.circuit import Gate

    impostor = Gate("x", 1, [])
    defn = qiskit.QuantumCircuit(1)
    defn.y(0)
    impostor.definition = defn

    qc = qiskit.QuantumCircuit(1)
    qc.append(impostor, [0])
    ir = from_qiskit(qc)
    assert [op.name for op in ir.operations] == ["y"]

    qc_big = _build_large_qiskit_circuit(10, 50)
    with pytest.raises(ConversionError, match="EXPANSION_LIMIT"):
        from_qiskit(qc_big, max_operations=20)

    with pytest.raises(ConversionError, match="CLASSICAL_STORAGE"):
        from_qiskit(qc_big, classical_inputs={"c": 1})

    c_err = Circuit(2, (Operation("index_error", ()),))
    with pytest.raises(ConversionError, match="RUNTIME_INDEX_CHECK_UNSUPPORTED"):
        to_qiskit(c_err)


def test_logical_layout_single_shot_swaps_exact_and_fast():
    class _StubLayout:
        def __init__(self, initial, final):
            self._initial = initial
            self._final = final

        def initial_index_layout(self, filter_ancillas=True):
            return list(self._initial)

        def final_index_layout(self, filter_ancillas=True):
            return list(self._final)

    # Small exact permutation check: initial=[2, 0, 1], final=[1, 2, 0]
    c_small = Circuit(
        3,
        (
            Operation("h", (2,)),
            Operation("cx", (2, 0)),
            Operation("rz", (1,), (0.5,)),
        ),
    )
    layout_small = _StubLayout([2, 0, 1], [1, 2, 0])
    mapped = _logical_layout(c_small, layout_small, max_operations=100, max_depth=16)
    assert mapped.operations[:3] == (
        Operation("h", (0,)),
        Operation("cx", (0, 1)),
        Operation("rz", (2,), (0.5,)),
    )
    swap_ops = [op for op in mapped.operations[3:] if op.name == "swap"]
    assert len(swap_ops) == 2

    # Large 500-qubit full-reversal permutation scaling check
    n = 500
    ops = tuple(Operation("h", (i % n,)) for i in range(2000))
    c_large = Circuit(n, ops)
    layout_large = _StubLayout(list(range(n)), list(reversed(range(n))))
    t0 = time.perf_counter()
    mapped_large = _logical_layout(c_large, layout_large, max_operations=10_000, max_depth=16)
    elapsed = time.perf_counter() - t0
    assert len(mapped_large.operations) == 2000 + n // 2
    assert elapsed < 1.0, f"_logical_layout took {elapsed:.3f}s on 500q"


def test_pauli_operator_dense_and_sparse_equivalence_and_scale():
    quantum_info = pytest.importorskip("qiskit.quantum_info")
    SparsePauliOp = quantum_info.SparsePauliOp

    # Dense Hamiltonian equivalence
    dense = Hamiltonian(
        (
            PauliString("IXYZ", 0.5),
            PauliString("ZZII", -1.25),
            PauliString("YYYY", 0.75),
            PauliString("IIII", 2.0),
        )
    )
    ref_dense = SparsePauliOp.from_list([(t.paulis[::-1], t.coefficient) for t in dense.terms])
    got_dense = _pauli_operator(dense, 4)
    assert got_dense == ref_dense
    assert np.allclose(got_dense.to_matrix(), ref_dense.to_matrix(), atol=1e-12)

    # SparseHamiltonian equivalence
    sparse = SparseHamiltonian(
        (
            SparsePauliString(6, ((0, "Z"), (3, "X")), 0.5),
            SparsePauliString(6, ((5, "Y"), (1, "Y")), -1.5),
            SparsePauliString(6, (), 2.25),
            SparsePauliString(6, ((2, "X"), (4, "Z")), 0.8),
        )
    )
    ref_sparse = SparsePauliOp.from_sparse_list(
        [
            ("ZX", [0, 3], 0.5),
            ("YY", [1, 5], -1.5),
            ("", [], 2.25),
            ("XZ", [2, 4], 0.8),
        ],
        num_qubits=6,
    )
    got_sparse = _pauli_operator(sparse, 6)
    assert got_sparse == ref_sparse
    assert np.allclose(got_sparse.to_matrix(), ref_sparse.to_matrix(), atol=1e-12)

    # Large-scale 2000-qubit, 5000-term sparse Hamiltonian
    n_qubits, n_terms = 2000, 5000
    terms = tuple(
        SparsePauliString(n_qubits, ((i % n_qubits, "Z"), ((i + 1) % n_qubits, "X")), 0.25)
        for i in range(n_terms)
    )
    sh = SparseHamiltonian(terms)
    t0 = time.perf_counter()
    op = _pauli_operator(sh, n_qubits)
    elapsed = time.perf_counter() - t0
    assert op.num_qubits == n_qubits
    assert len(op) == n_terms
    assert op.paulis.z[0, 0] and op.paulis.x[0, 1]
    assert not op.paulis.x[0, 0] and not op.paulis.z[0, 1]
    assert math.isclose(float(op.coeffs[0].real), 0.25)
    assert elapsed < 1.0, f"_pauli_operator took {elapsed:.3f}s on 2000q/5000 terms"


def test_unlimited_qubit_linear_scaling_from_and_to_qiskit():
    pytest.importorskip("qiskit")

    # 500q / 5,000g vs 2,000q / 20,000g linear scaling check
    qc_small = _build_large_qiskit_circuit(500, 5000, symbolic=False)
    qc_large = _build_large_qiskit_circuit(2000, 20000, symbolic=False)

    # Warmup
    ir_small = from_qiskit(qc_small)
    ir_large = from_qiskit(qc_large)
    _ = to_qiskit(ir_small)
    qc_roundtrip = to_qiskit(ir_large)

    t_from_small = min(_time_call(from_qiskit, qc_small) for _ in range(3))
    t_from_large = min(_time_call(from_qiskit, qc_large) for _ in range(3))
    assert ir_large.num_qubits == 2000
    assert len(ir_large.operations) == 20000

    t_to_small = min(_time_call(to_qiskit, ir_small) for _ in range(3))
    t_to_large = min(_time_call(to_qiskit, ir_large) for _ in range(3))
    assert qc_roundtrip.num_qubits == 2000
    assert len(qc_roundtrip.data) == 20000

    # Strict O(G + n) bound: 4x larger circuit must not exhibit 16x quadratic blowup
    assert t_from_large < 1.0, f"from_qiskit 2000q/20000g took {t_from_large:.3f}s"
    assert t_to_large < 1.0, f"to_qiskit 2000q/20000g took {t_to_large:.3f}s"
    assert t_from_large / max(t_from_small, 1e-6) < 10.0
    assert t_to_large / max(t_to_small, 1e-6) < 10.0

    # 1,000q / 10,000g symbolic circuit roundtrip
    qc_sym = _build_large_qiskit_circuit(1000, 10000, symbolic=True)
    t0 = time.perf_counter()
    ir_sym = from_qiskit(qc_sym)
    qc_sym_out = to_qiskit(ir_sym)
    elapsed_sym = time.perf_counter() - t0
    assert ir_sym.num_qubits == 1000
    assert len(ir_sym.operations) == 10000
    assert len(ir_sym.parameters) == 16
    assert len(qc_sym_out.parameters) == 16
    assert elapsed_sym < 1.0, f"1000q/10000g symbolic roundtrip took {elapsed_sym:.3f}s"

    # 5,000-qubit wide circuit sanity check
    qc_5k = _build_large_qiskit_circuit(5000, 10000, symbolic=False)
    t0 = time.perf_counter()
    ir_5k = from_qiskit(qc_5k)
    qc_5k_out = to_qiskit(ir_5k)
    elapsed_5k = time.perf_counter() - t0
    assert ir_5k.num_qubits == 5000
    assert len(ir_5k.operations) == 10000
    assert qc_5k_out.num_qubits == 5000
    assert len(qc_5k_out.data) == 10000
    assert elapsed_5k < 1.0, f"5000q/10000g roundtrip took {elapsed_5k:.3f}s"


def _time_call(fn, *args, **kwargs):
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    return time.perf_counter() - t0
