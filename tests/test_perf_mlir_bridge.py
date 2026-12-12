"""Correctness, equivalence, lazy-import, and unlimited-qubit scaling tests for mlir_bridge."""

from __future__ import annotations

import copy
import math
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ConversionError, ValidationError
from openqml.interop.adapters.openqasm import from_openqasm
from openqml.interop.mlir_bridge import (
    HybridSSAGraph,
    SSANode,
    lower_to_ssa,
    ssa_dead_code_eliminate,
    ssa_to_openqasm3,
)
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.ir.parameters import Expression, Parameter


def _state_diff_up_to_global_phase(a: np.ndarray, b: np.ndarray) -> float:
    overlap = np.vdot(b, a)
    if abs(overlap) < 1e-15:
        return float(np.linalg.norm(a - b))
    phase = overlap / abs(overlap)
    return float(np.linalg.norm(a - phase * b))


def _make_scalable_circuit(n_qubits: int, n_gates: int, *, parametric: bool = False) -> Circuit:
    ops: list[Operation] = []
    if parametric:
        params = [Parameter(f"theta_{i}") for i in range(32)]
        exprs = [params[(i + 7) % 32] * 0.5 + 0.1 for i in range(32)]
        e_025 = Expression(constant=0.25)
        for i in range(n_gates):
            q0 = i % n_qubits
            q1 = (i + 1) % n_qubits
            m = i % 5
            if m == 0:
                ops.append(Operation("h", (q0,)))
            elif m == 1:
                ops.append(Operation("ry", (q0,), (params[i % 32],)))
            elif m == 2:
                ops.append(Operation("rz", (q0,), (exprs[i % 32],)))
            elif m == 3:
                ops.append(Operation("cx", (q0, q1)))
            else:
                ops.append(Operation("rzz", (q0, q1), (e_025,)))
    else:
        e_03 = Expression(constant=0.3)
        e_05 = Expression(constant=0.5)
        e_025 = Expression(constant=0.25)
        for i in range(n_gates):
            q0 = i % n_qubits
            q1 = (i + 1) % n_qubits
            m = i % 5
            if m == 0:
                ops.append(Operation("h", (q0,)))
            elif m == 1:
                ops.append(Operation("ry", (q0,), (e_03,)))
            elif m == 2:
                ops.append(Operation("rz", (q0,), (e_05,)))
            elif m == 3:
                ops.append(Operation("cx", (q0, q1)))
            else:
                ops.append(Operation("rzz", (q0, q1), (e_025,)))
    return Circuit(n_qubits, tuple(ops))


# 1. Exact semantic equivalence & round-trip fidelity


def test_ssa_evaluate_matches_dense_statevector_and_expectations() -> None:
    a = Parameter("alpha")
    b = Parameter("beta")
    c = (
        Circuit(3, global_phase=0.35 + 0.2 * a)
        .h(0)
        .rx(a, 0)
        .ry(b * 0.5 + 0.1, 1)
        .rz(0.4, 2)
        .s(0)
        .sdg(1)
        .t(2)
        .tdg(0)
        .sx(1)
        .sxdg(2)
        .p(0.25, 0)
        .u(0.3, 0.4, 0.5, 1)
        .cx(0, 1)
        .cy(1, 2)
        .cz(0, 2)
        .ch(1, 0)
        .cp(0.2, 0, 1)
        .crx(0.15, 1, 2)
        .cry(0.25, 2, 0)
        .crz(0.35, 0, 2)
        .swap(0, 1)
        .rzz(0.3, 1, 2)
        .rxx(0.2, 0, 1)
        .ryy(0.1, 0, 2)
        .iswap(1, 2)
        .ccx(0, 1, 2)
        .cswap(2, 0, 1)
        .barrier(0, 1, 2)
    )
    bindings = {"alpha": 0.7, "beta": -1.1}

    g_sv = lower_to_ssa(c, name="sv_kernel")
    sv_ssa = g_sv.evaluate(bindings)
    sv_ref = oq.statevector(c, bindings)
    assert np.allclose(sv_ssa, sv_ref, atol=1e-12)

    obs_z = PauliString("ZII")
    obs_h = Hamiltonian((PauliString("ZZI", 0.5), PauliString("IXZ", -0.3)))
    g_exp = lower_to_ssa(c, observables=[obs_z, obs_h, "IIZ"])
    exp_ssa = g_exp.evaluate(bindings)
    exp_ref = (
        oq.expectation(c, obs_z, bindings),
        oq.expectation(c, obs_h, bindings),
        oq.expectation(c, PauliString("IIZ"), bindings),
    )
    assert np.allclose(exp_ssa, exp_ref, atol=1e-12)


def test_openqasm3_roundtrip_statevector_and_large_circuit() -> None:
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q_mat, r_mat = np.linalg.qr(z)
    u1 = q_mat * (np.diag(r_mat) / np.abs(np.diag(r_mat)))

    c = (
        Circuit(3, global_phase=0.45)
        .h(0)
        .ry(0.6, 1)
        .rz(-0.3, 2)
        .u(0.2, 0.3, 0.4, 0)
        .sxdg(1)
        .cx(0, 1)
        .rzz(0.4, 1, 2)
        .rxx(0.25, 0, 2)
        .ryy(0.15, 0, 1)
        .iswap(1, 2)
        .unitary(u1, 0)
        .ccx(0, 1, 2)
    )
    g = lower_to_ssa(c)
    qasm3 = ssa_to_openqasm3(g)
    c_rt = from_openqasm(qasm3)
    assert c_rt.num_qubits == c.num_qubits
    assert _state_diff_up_to_global_phase(oq.statevector(c), oq.statevector(c_rt)) < 1e-11

    c_large = _make_scalable_circuit(200, 2000, parametric=False)
    qasm3_large = ssa_to_openqasm3(lower_to_ssa(c_large))
    c_large_rt = from_openqasm(qasm3_large)
    assert c_large_rt.num_qubits == 200
    assert len(c_large_rt.operations) == 2800


def test_mlir_text_format_and_determinism() -> None:
    theta = Parameter("theta")
    c = Circuit(2).h(0).ry(theta, 0).cx(0, 1)
    g = lower_to_ssa(c, name="demo")
    txt1 = g.to_mlir_text()
    txt2 = g.to_mlir_text()
    assert txt1 == txt2
    assert txt1.startswith("module @demo {\n  func.func @demo(%theta: float64) -> (complex128) {\n")
    assert '"openqml.q_init"()' in txt1
    assert '"openqml.q_gate"(%q0)' in txt1
    assert '"openqml.q_gate"(%q1, %theta)' in txt1
    assert "param_exprs" not in txt1
    assert "func.return %sv : complex128" in txt1


def test_ssa_name_collision_avoidance_with_q_and_sv_params() -> None:
    p_q0 = Parameter("q0")
    p_q1 = Parameter("q1")
    p_sv = Parameter("sv")
    p_q = Parameter("q")
    c = Circuit(2).rx(p_q0, 0).ry(p_q1, 1).rz(p_sv, 0).p(p_q, 1).cx(0, 1)
    g = lower_to_ssa(c)
    g.validate()
    bindings = {"q0": 0.2, "q1": 0.4, "sv": 0.6, "q": 0.8}
    assert np.allclose(g.evaluate(bindings), oq.statevector(c, bindings), atol=1e-12)

    qasm3 = ssa_to_openqasm3(g)
    assert "qubit[2] q_reg;" in qasm3
    assert "input float[64] q0;" in qasm3
    assert "input float[64] q1;" in qasm3
    assert "input float[64] sv;" in qasm3
    assert "input float[64] q;" in qasm3


def test_sparse_observables_on_1000_qubits() -> None:
    c = _make_scalable_circuit(1000, 100, parametric=False)
    sp = SparsePauliString(1000, ((0, "Z"), (999, "X")), coefficient=0.75)
    sh = SparseHamiltonian(
        (
            SparsePauliString(1000, ((0, "Z"), (1, "Z")), coefficient=0.5),
            SparsePauliString(1000, ((998, "Y"), (999, "Y")), coefficient=-0.25),
        )
    )
    g = lower_to_ssa(c, observables=[sp, sh])
    g.validate()
    assert g.outputs == ("exp_0", "exp_1")
    mlir = g.to_mlir_text()
    assert "func.return %exp_0, %exp_1 : float64, float64" in mlir


# 2. Dead-code elimination, hybrid graphs, and deepcopy isolation


def test_dce_eliminates_dead_branches_and_preserves_hybrid_semantics() -> None:
    theta = Parameter("theta")
    graph = HybridSSAGraph(name="hybrid_dce", inputs=("x", "theta"))
    graph.add_node(SSANode("const", (), ("dead_c",), {"value": 3.0}, "float64"))
    graph.add_node(SSANode("scale", ("dead_c",), ("dead_s",), {"factor": 2.0}, "float64"))
    graph.add_node(SSANode("tanh", ("x",), ("h1",), {}, "float64"))
    graph.add_node(SSANode("scale", ("h1",), ("angle",), {"factor": 0.5}, "float64"))
    graph.add_node(SSANode("q_init", (), ("q0",), {"num_qubits": 1}, "qstate"))
    graph.add_node(
        SSANode(
            "q_gate",
            ("q0",),
            ("q1",),
            {
                "gate": "ry",
                "qubits": (0,),
                "num_qubits": 1,
                "param_exprs": (Parameter("angle") + theta,),
                "params": ("angle + theta",),
            },
            "qstate",
        )
    )
    graph.add_node(
        SSANode(
            "q_expectation",
            ("q1",),
            ("out",),
            {"observable": PauliString("Z"), "num_qubits": 1},
            "float64",
        )
    )
    graph.set_outputs(("out",))

    pruned = ssa_dead_code_eliminate(graph)
    pruned_ops = [n.outputs[0] for n in pruned.nodes]
    assert "dead_c" not in pruned_ops
    assert "dead_s" not in pruned_ops
    assert "h1" in pruned_ops
    assert "angle" in pruned_ops
    assert "q1" in pruned_ops

    bindings = {"x": 0.7, "theta": 0.3}
    assert math.isclose(graph.evaluate(bindings), pruned.evaluate(bindings), abs_tol=1e-12)

    pruned2 = ssa_dead_code_eliminate(pruned)
    assert pruned2.to_mlir_text() == pruned.to_mlir_text()


def test_deepcopy_isolation() -> None:
    w_arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    g = HybridSSAGraph(name="copy_test", inputs=("x",), metadata={"tag": "orig"})
    g.add_node(SSANode("const", (), ("w",), {"value": w_arr}, "float64"))
    g.add_node(SSANode("matmul", ("x", "w"), ("y",), {}, "float64"))
    g.set_outputs(("y",))

    g_copy = copy.deepcopy(g)
    assert g_copy is not g
    assert g_copy.to_mlir_text() == g.to_mlir_text()

    g_copy.nodes[0].attrs["value"][0, 0] = 99.0
    g_copy.metadata["tag"] = "mutated"
    g_copy.nodes.pop()

    assert g.nodes[0].attrs["value"][0, 0] == 1.0
    assert g.metadata["tag"] == "orig"
    assert len(g.nodes) == 2


# 3. Validation & error precedence


def test_validation_and_error_precedence() -> None:
    c_meas = Circuit(1).h(0).measure(0, 0)
    with pytest.raises(ValidationError):
        lower_to_ssa(c_meas)

    g = HybridSSAGraph(inputs=("a",))
    g.add_node(SSANode("q_init", (), ("q0",), {"num_qubits": 1}, "qstate"))
    g.nodes.append(
        SSANode(
            "q_gate",
            ("a",),
            ("q1",),
            {"gate": "h", "qubits": (0,), "num_qubits": 1, "param_exprs": (), "params": ()},
            "qstate",
        )
    )
    g.outputs = ("missing_out",)
    with pytest.raises(ValidationError):
        ssa_to_openqasm3(g)

    g.outputs = ("q1",)
    with pytest.raises(ConversionError):
        ssa_to_openqasm3(g)


# 4. Unlimited-qubit O(G + n) scaling & benchmarks


@pytest.mark.parametrize(
    ("n_qubits", "n_gates", "parametric"),
    [
        (1000, 20000, False),
        (1000, 20000, True),
        (10000, 20000, True),
    ],
)
def test_unlimited_qubit_scaling_1000q_to_10000q(
    n_qubits: int, n_gates: int, parametric: bool
) -> None:
    c = _make_scalable_circuit(n_qubits, n_gates, parametric=parametric)

    t0 = time.perf_counter()
    g = lower_to_ssa(c)
    t_lower = time.perf_counter() - t0

    t0 = time.perf_counter()
    mlir = g.to_mlir_text()
    t_mlir = time.perf_counter() - t0

    t0 = time.perf_counter()
    g_dce = ssa_dead_code_eliminate(g)
    t_dce = time.perf_counter() - t0

    t0 = time.perf_counter()
    qasm3 = ssa_to_openqasm3(g)
    t_qasm = time.perf_counter() - t0

    assert len(g.nodes) == n_gates + 2
    assert len(g_dce.nodes) == n_gates + 2
    assert f"qubit[{n_qubits}] q;" in qasm3
    assert f"num_qubits = {n_qubits}" in mlir
    assert t_lower < 1.0
    assert t_mlir < 1.0
    assert t_dce < 1.0
    assert t_qasm < 1.0


def test_linear_scaling_no_quadratic_blowup() -> None:
    def _median_pipeline_ms(n_qubits: int, n_gates: int) -> float:
        c = _make_scalable_circuit(n_qubits, n_gates, parametric=True)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            g = lower_to_ssa(c)
            _ = g.to_mlir_text()
            _ = ssa_dead_code_eliminate(g)
            _ = ssa_to_openqasm3(g)
            times.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(times)

    t_small = _median_pipeline_ms(250, 4000)
    t_large = _median_pipeline_ms(1000, 16000)
    ratio = t_large / max(t_small, 1e-6)
    assert ratio < 8.0, f"Expected linear O(G + n) scaling, got 4x-size ratio={ratio:.2f}x"


# 5. Strict lazy imports


def test_strict_lazy_imports_subprocess() -> None:
    env = os.environ.copy()
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = src_path + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    code = (
        "import sys; "
        "import openqml, openqml.interop, openqml.interop.mlir_bridge; "
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"
