"""Correctness, lazy-import, caching, and performance tests for TensorNetworkSimulator."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from openqml import (
    Circuit,
    Hamiltonian,
    Parameter,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
)
from openqml.errors import ValidationError
from openqml.sim import dense
from openqml.sim.tensor_net import (
    ContractionPlan,
    TensorNetworkReport,
    TensorNetworkSimulator,
    _compile_network_plan_cached,
)


def _brickwork_circuit(num_qubits: int, depth: int, seed: int = 42) -> Circuit:
    rng = np.random.default_rng(seed)
    c = Circuit(num_qubits)
    for d in range(depth):
        for q in range(num_qubits):
            c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
            c = c.rz(float(rng.uniform(-np.pi, np.pi)), q)
            c = c.rx(float(rng.uniform(-np.pi, np.pi)), q)
        start = d % 2
        for q in range(start, num_qubits - 1, 2):
            c = c.cx(q, q + 1)
    for q in range(num_qubits):
        c = c.ry(float(rng.uniform(-np.pi, np.pi)), q)
        c = c.rz(float(rng.uniform(-np.pi, np.pi)), q)
    return c


def test_strict_lazy_imports_tensor_net() -> None:
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.sim\n"
        "import openqml.sim.tensor_net\n"
        "forbidden = {'torch', 'triton', 'jax', 'flax', 'optax'}\n"
        "loaded = sorted(m for m in forbidden if m in sys.modules)\n"
        "assert not loaded, f'Eagerly imported forbidden modules: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_amplitude_exact_equivalence_brickwork_and_edge_cases() -> None:
    c = _brickwork_circuit(7, 4, seed=11)
    c = Circuit(7, operations=c.operations, global_phase=0.37)
    sv = dense.statevector(c)
    sim = TensorNetworkSimulator()

    for idx in (0, 1, 13, 42, 99, 127):
        bs = f"{idx:07b}"
        amp_str = sim.amplitude(c, bs)
        amp_int = sim.amplitude(c, idx)
        amp_seq = sim.amplitude(c, [int(ch) for ch in bs])
        assert abs(amp_str - sv[idx]) < 1e-12
        assert abs(amp_int - sv[idx]) < 1e-12
        assert abs(amp_seq - sv[idx]) < 1e-12

    assert isinstance(sim.last_report, TensorNetworkReport)
    assert isinstance(sim.last_report.plan, ContractionPlan)
    # 7q d=4 brickwork has 12 two-qubit CX gates; 1q fusion + absorption collapses all 1q gates.
    assert sim.last_report.num_tensors <= 12


def test_amplitude_diagonal_identity_and_2q_fusion() -> None:
    theta = Parameter("theta")
    phi = Parameter("phi")
    c = (
        Circuit(4, global_phase=-0.25)
        .id(0)
        .rx(0.0, 1)
        .ry(0.0, 2)
        .rz(0.0, 3)
        .h(0)
        .z(0)
        .s(0)
        .sdg(0)
        .t(0)
        .tdg(0)
        .rz(theta, 0)
        .p(phi, 0)
        .ry(0.7, 1)
        .cx(0, 1)
        .rz(0.4, 1)
        .p(0.2, 0)
        .cx(1, 0)
        .rzz(0.3, 0, 1)
        .rxx(0.5, 2, 3)
        .ryy(-0.6, 2, 3)
        .ccx(0, 1, 2)
        .cswap(2, 1, 3)
        .rx(2.0 * np.pi, 3)  # preserves -1 global phase
        .barrier()
    )
    bindings = {"theta": 0.9, "phi": -1.1}
    sv = dense.statevector(c, bindings)
    sim = TensorNetworkSimulator()
    for idx in range(16):
        got = sim.amplitude(c, idx, bindings)
        assert abs(got - sv[idx]) < 1e-12


def test_amplitude_single_qubit_only_and_disconnected_blocks() -> None:
    # Pure 1-qubit circuit (no multi-qubit gates -> 0 tensors contracted).
    c1 = Circuit(4).h(0).rz(0.3, 0).ry(0.8, 1).p(0.5, 2).x(3).t(3)
    sv1 = dense.statevector(c1)
    sim = TensorNetworkSimulator()
    for idx in (0, 5, 10, 15):
        assert abs(sim.amplitude(c1, idx) - sv1[idx]) < 1e-12
    assert sim.last_report is not None
    assert sim.last_report.num_tensors == 0

    # Two disconnected 3-qubit blocks.
    c2 = (
        Circuit(6)
        .ry(0.4, 0)
        .cx(0, 1)
        .rz(0.6, 1)
        .cx(1, 2)
        .ry(-0.5, 3)
        .cz(3, 4)
        .rx(0.9, 4)
        .cx(4, 5)
    )
    sv2 = dense.statevector(c2)
    for idx in (0, 7, 21, 42, 63):
        assert abs(sim.amplitude(c2, idx) - sv2[idx]) < 1e-12


def test_expectation_commuting_lightcone_and_observables() -> None:
    c = _brickwork_circuit(8, 3, seed=19)
    # Append commuting and non-commuting gates at the end to test terminal commutation pruning.
    c = (
        c.rz(0.7, 0)
        .p(-0.4, 0)
        .cz(0, 1)
        .rzz(0.5, 0, 1)
        .rx(0.9, 2)
        .rxx(0.3, 2, 3)
        .ry(-0.6, 4)
        .ryy(0.2, 4, 5)
        .cx(6, 7)
    )
    sim = TensorNetworkSimulator()

    obs_list = [
        PauliString("ZIIIIIII"),
        PauliString("ZZIIIIII"),
        PauliString("IIX" + "I" * 5),
        PauliString("IIXXIIII"),
        PauliString("IIIIYIII"),
        PauliString("IIIIYYII"),
        PauliString("IIIIIIZI"),
        PauliString("IIIIIIIX"),
        PauliString("IIIIIIZX"),
        PauliString("XYZIXYZI"),
        PauliString("IIIIIIII", coefficient=2.5),
        SparsePauliString(8, {0: "Z", 3: "X", 7: "Y"}, coefficient=-0.75),
    ]
    ref_vals = dense.expectations(c, obs_list)
    got_vals = sim.expectations(c, obs_list)
    assert np.allclose(got_vals, ref_vals, atol=1e-12)

    ham = Hamiltonian([PauliString("I" * i + "Z" + "I" * (7 - i), coefficient=0.25 * (i + 1)) for i in range(8)])
    sh = SparseHamiltonian(
        [
            SparsePauliString(8, {0: "Z", 1: "Z"}, coefficient=0.6),
            SparsePauliString(8, {2: "X", 5: "Y"}, coefficient=-0.4),
            SparsePauliString(8, {}, coefficient=1.2),
        ],
    )
    assert abs(sim.expectation(c, ham) - float(dense.expectations(c, [ham])[0])) < 1e-12
    assert abs(sim.expectation(c, sh) - float(dense.expectations(c, [sh])[0])) < 1e-12


def test_expectation_fully_commuting_zero_gate_fast_path() -> None:
    c = Circuit(4).rz(0.5, 0).p(0.2, 1).cz(0, 1).rzz(0.9, 1, 2).cx(2, 3)
    sim = TensorNetworkSimulator()
    # Z on qubit 0 commutes with rz, cz -> <0|Z|0> = 1.0
    assert abs(sim.expectation(c, "ZIII") - 1.0) < 1e-12
    assert sim.last_report is not None and sim.last_report.num_gates == 0
    # X on qubit 3 commutes with cx(2, 3) -> <0|X|0> = 0.0
    assert abs(sim.expectation(c, "IIIX") - 0.0) < 1e-12
    assert sim.last_report is not None and sim.last_report.num_gates == 0


def test_overlap_and_fidelity_exact_equivalence() -> None:
    ca = _brickwork_circuit(6, 3, seed=101)
    cb = _brickwork_circuit(6, 3, seed=202)
    ca_gp = Circuit(6, operations=ca.operations, global_phase=0.4)
    cb_gp = Circuit(6, operations=cb.operations, global_phase=-0.9)

    sv_a = dense.statevector(ca_gp)
    sv_b = dense.statevector(cb_gp)
    sim = TensorNetworkSimulator()

    # Identical circuit with suffix cancellation
    ov_same = sim.overlap(ca_gp, ca_gp)
    assert abs(ov_same - 1.0) < 1e-12
    assert sim.last_report is not None and sim.last_report.num_tensors == 0
    assert abs(sim.fidelity(ca_gp, ca_gp) - 1.0) < 1e-12

    # Distinct circuits with global phase difference
    ov_diff = sim.overlap(ca_gp, cb_gp)
    ref_ov = complex(np.vdot(sv_a, sv_b))
    assert abs(ov_diff - ref_ov) < 1e-12
    assert abs(sim.fidelity(ca_gp, cb_gp) - abs(ref_ov) ** 2) < 1e-12

    # Partially shared trailing suffix
    tail = Circuit(6).cx(0, 1).ry(0.5, 2).cz(2, 3)
    c_a2 = Circuit(6, operations=ca.operations + tail.operations)
    c_b2 = Circuit(6, operations=cb.operations + tail.operations)
    ref_ov2 = complex(np.vdot(dense.statevector(c_a2), dense.statevector(c_b2)))
    assert abs(sim.overlap(c_a2, c_b2) - ref_ov2) < 1e-12


@pytest.mark.parametrize("method", ["greedy", "branch_and_bound"])
def test_optimizers_slicing_and_dtype_compatibility(method: str) -> None:
    c = _brickwork_circuit(6, 3, seed=55)
    sv = dense.statevector(c)
    sim = TensorNetworkSimulator(optimizer=method)
    assert abs(sim.amplitude(c, "010101") - sv[int("010101", 2)]) < 1e-12
    assert abs(sim.expectation(c, "IIZIII") - float(dense.expectations(c, [PauliString("IIZIII")])[0])) < 1e-12

    # Memory-budgeted slicing
    sim_sliced = TensorNetworkSimulator(optimizer="greedy", max_memory_bytes=256)
    got_sliced = sim_sliced.amplitude(c, "010101")
    assert abs(got_sliced - sv[int("010101", 2)]) < 1e-12
    assert sim_sliced.last_cost_report is not None

    # complex64 support
    sim_c64 = TensorNetworkSimulator(dtype="complex64")
    assert abs(sim_c64.amplitude(c, "010101") - sv[int("010101", 2)]) < 1e-5

    # max_intermediate_dim guard
    sim_tight = TensorNetworkSimulator(max_intermediate_dim=2)
    with pytest.raises(ValidationError):
        sim_tight.amplitude(c, "000000")

    # cost_report reflects absorbed network
    rep = sim.cost_report(c)
    assert rep.flops >= 0
    assert rep.peak_memory_bytes > 0


def test_contraction_path_cache_hits_across_parameter_sweeps() -> None:
    theta = Parameter("theta")
    phi = Parameter("phi")
    c = Circuit(8)
    for d in range(3):
        for q in range(8):
            c = c.ry(theta + 0.1 * q, q).rz(phi - 0.05 * d, q)
        for q in range(d % 2, 7, 2):
            c = c.cx(q, q + 1)

    _compile_network_plan_cached.cache_clear()
    sim = TensorNetworkSimulator()
    val1 = sim.amplitude(c, "0" * 8, {"theta": 0.3, "phi": 0.7})
    info1 = _compile_network_plan_cached.cache_info()
    assert info1.misses == 1

    val2 = sim.amplitude(c, "0" * 8, {"theta": 1.1, "phi": -0.4})
    info2 = _compile_network_plan_cached.cache_info()
    assert info2.hits == info1.hits + 1
    assert info2.misses == 1

    assert abs(val1 - dense.statevector(c, {"theta": 0.3, "phi": 0.7})[0]) < 1e-12
    assert abs(val2 - dense.statevector(c, {"theta": 1.1, "phi": -0.4})[0]) < 1e-12


def test_multiqubit_brickwork_performance_and_consistency() -> None:
    c20 = _brickwork_circuit(20, 4, seed=77)
    sim = TensorNetworkSimulator()

    amp = sim.amplitude(c20, "0" * 20)
    assert np.isfinite(amp.real) and np.isfinite(amp.imag)
    assert sim.last_report is not None
    assert sim.last_report.num_tensors <= 38

    exp_z0 = sim.expectation(c20, PauliString("Z" + "I" * 19))
    assert -1.0 - 1e-12 <= exp_z0 <= 1.0 + 1e-12
    assert sim.last_report.lightcone_qubits < 20
    assert sim.last_report.num_tensors <= 12
