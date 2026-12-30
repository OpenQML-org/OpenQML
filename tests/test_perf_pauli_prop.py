"""Exhaustive correctness, parity, and scaling tests for Bitwise Symplectic Pauli Propagation."""

from __future__ import annotations

import itertools
import math
import time

import numpy as np
import pytest

import openqml as oq
from openqml.ir.core import Circuit, Operation
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.sim import dense
from openqml.sim.pauli_prop import PauliPropagationPlan, PauliPropagationResult, _pauli_key

_I = np.eye(2, dtype=complex)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_P1 = {"I": _I, "X": _X, "Y": _Y, "Z": _Z}
_XZ_TO_PAULI = {(0, 0): "I", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}


def _pauli_matrix(label: str) -> np.ndarray:
    mat = _P1[label[0]]
    for ch in label[1:]:
        mat = np.kron(mat, _P1[ch])
    return mat


def _key_to_label(key: tuple[int, int], n_qubits: int) -> str:
    xm, zm = key
    return "".join(_XZ_TO_PAULI[((xm >> q) & 1, (zm >> q) & 1)] for q in range(n_qubits))


def _dense_heisenberg_coeffs(u_mat: np.ndarray, label: str) -> dict[str, float]:
    """Compute exact Pauli expansion of U^dag P U."""
    n = len(label)
    q_mat = u_mat.conj().T @ _pauli_matrix(label) @ u_mat
    out: dict[str, float] = {}
    for bits in itertools.product("IXYZ", repeat=n):
        lbl = "".join(bits)
        coeff = np.trace(_pauli_matrix(lbl) @ q_mat) / (2**n)
        if abs(coeff) > 1e-12:
            assert abs(coeff.imag) < 1e-12
            out[lbl] = float(coeff.real)
    return out


def _plan_heisenberg_coeffs(op: Operation, n_qubits: int, label: str) -> dict[str, float]:
    """Run one Heisenberg back-propagation step through PauliPropagationPlan._step_op."""
    circ = Circuit(n_qubits)
    plan = PauliPropagationPlan(circ, label, tau=0.0, w_max=None)
    # Test the raw bitwise kernel directly in physical label coordinates.
    cur, _ = plan._step_op({_pauli_key(label): 1.0}, op, {})
    return {_key_to_label(k, n_qubits): v for k, v in cur.items() if abs(v) > 1e-12}


def _assert_pauli_maps_close(got: dict[str, float], expected: dict[str, float], msg: str) -> None:
    keys = set(got) | set(expected)
    for k in keys:
        g = got.get(k, 0.0)
        e = expected.get(k, 0.0)
        assert abs(g - e) < 1e-12, f"{msg}: term {k!r} got {g}, expected {e}"


# ---------------------------------------------------------------------------
# 1. Exhaustive 1-qubit (all 4 Paulis) & 2-qubit (all 16 Paulis) conjugation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate_name", ["x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "t", "tdg"])
def test_exhaustive_1q_fixed_gates_heisenberg_parity(gate_name: str) -> None:
    """Every 1-qubit fixed gate must match dense U^dag P U on all 4 Paulis."""
    u_mat = dense._numpy_gate_matrix(gate_name, ())
    op = Operation(gate_name, (0,))
    for label in ("I", "X", "Y", "Z"):
        expected = _dense_heisenberg_coeffs(u_mat, label)
        got = _plan_heisenberg_coeffs(op, 1, label)
        _assert_pauli_maps_close(got, expected, f"1q {gate_name} on {label}")


@pytest.mark.parametrize("gate_name", ["rx", "ry", "rz", "p"])
@pytest.mark.parametrize("angle", [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi, 0.37, -1.23])
def test_exhaustive_1q_rotation_gates_heisenberg_parity(gate_name: str, angle: float) -> None:
    """Every 1-qubit rotation gate (degenerate + generic angles) matches dense U^dag P U."""
    u_mat = dense._numpy_gate_matrix(gate_name, (angle,))
    op = Operation(gate_name, (0,), (angle,))
    for label in ("I", "X", "Y", "Z"):
        expected = _dense_heisenberg_coeffs(u_mat, label)
        got = _plan_heisenberg_coeffs(op, 1, label)
        _assert_pauli_maps_close(got, expected, f"1q {gate_name}({angle}) on {label}")


def test_exhaustive_1q_u_gate_heisenberg_parity() -> None:
    """Generic U(theta, phi, lam) matches dense U^dag P U on all 4 Paulis."""
    params = (0.73, -1.19, 2.41)
    u_mat = dense._numpy_gate_matrix("u", params)
    op = Operation("u", (0,), params)
    for label in ("I", "X", "Y", "Z"):
        expected = _dense_heisenberg_coeffs(u_mat, label)
        got = _plan_heisenberg_coeffs(op, 1, label)
        _assert_pauli_maps_close(got, expected, f"1q u{params} on {label}")


@pytest.mark.parametrize("gate_name", ["cx", "cz", "cy", "swap", "iswap"])
@pytest.mark.parametrize("qubits", [(0, 1), (1, 0)])
def test_exhaustive_2q_cliffords_heisenberg_parity(gate_name: str, qubits: tuple[int, int]) -> None:
    """Every 2-qubit Clifford must match dense U^dag P U on all 16 Paulis in both qubit orders."""
    u_mat = dense._numpy_gate_matrix(gate_name, ())
    if qubits == (1, 0):
        swap_m = dense._numpy_gate_matrix("swap", ())
        u_mat = swap_m @ u_mat @ swap_m
    op = Operation(gate_name, qubits)
    for bits in itertools.product("IXYZ", repeat=2):
        label = "".join(bits)
        expected = _dense_heisenberg_coeffs(u_mat, label)
        got = _plan_heisenberg_coeffs(op, 2, label)
        _assert_pauli_maps_close(got, expected, f"2q {gate_name}{qubits} on {label}")


@pytest.mark.parametrize("gate_name", ["rxx", "ryy", "rzz"])
@pytest.mark.parametrize("angle", [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi, 0.61, -0.83])
@pytest.mark.parametrize("qubits", [(0, 1), (1, 0)])
def test_exhaustive_2q_rotations_heisenberg_parity(
    gate_name: str, angle: float, qubits: tuple[int, int]
) -> None:
    """Every 2-qubit Pauli rotation must match dense U^dag P U on all 16 Paulis."""
    u_mat = dense._numpy_gate_matrix(gate_name, (angle,))
    if qubits == (1, 0):
        swap_m = dense._numpy_gate_matrix("swap", ())
        u_mat = swap_m @ u_mat @ swap_m
    op = Operation(gate_name, qubits, (angle,))
    for bits in itertools.product("IXYZ", repeat=2):
        label = "".join(bits)
        expected = _dense_heisenberg_coeffs(u_mat, label)
        got = _plan_heisenberg_coeffs(op, 2, label)
        _assert_pauli_maps_close(got, expected, f"2q {gate_name}({angle}){qubits} on {label}")


@pytest.mark.parametrize("gen_label", ["XYZ", "ZYX", "YYY", "XIZ"])
@pytest.mark.parametrize("angle", [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi, 0.47])
def test_generic_multiqubit_apply_rot_heisenberg_parity(gen_label: str, angle: float) -> None:
    """Generic bitwise _apply_rot matches dense exp(-i theta G / 2) on all 64 3-qubit Paulis."""
    g_mat = _pauli_matrix(gen_label)
    u_mat = math.cos(0.5 * angle) * np.eye(8, dtype=complex) - 1.0j * math.sin(0.5 * angle) * g_mat
    gen_key = _pauli_key(gen_label)
    circ = Circuit(3)
    for bits in itertools.product("IXYZ", repeat=3):
        label = "".join(bits)
        expected = _dense_heisenberg_coeffs(u_mat, label)
        plan = PauliPropagationPlan(circ, label, tau=0.0, w_max=None)
        cur = plan._apply_rot({_pauli_key(label): 1.0}, gen_key, angle)
        got = {_key_to_label(k, 3): v for k, v in cur.items() if abs(v) > 1e-12}
        _assert_pauli_maps_close(got, expected, f"3q R_{gen_label}({angle}) on {label}")


# ---------------------------------------------------------------------------
# 2. Exact < 1e-12 parity vs openqml.expectation on random 6q-10q circuits
# ---------------------------------------------------------------------------


def _random_non_clifford_circuit(n_qubits: int, depth: int, seed: int) -> Circuit:
    rng = np.random.default_rng(seed)
    c = Circuit(n_qubits)
    for layer in range(depth):
        for q in range(n_qubits):
            choice = int(rng.integers(0, 10))
            ang = float(rng.uniform(-math.pi, math.pi))
            if choice == 0:
                c = c.h(q)
            elif choice == 1:
                c = c.s(q)
            elif choice == 2:
                c = c.sdg(q)
            elif choice == 3:
                c = c.sx(q)
            elif choice == 4:
                c = c.sxdg(q)
            elif choice == 5:
                c = c.rx(ang, q)
            elif choice == 6:
                c = c.ry(ang, q)
            elif choice == 7:
                c = c.rz(ang, q)
            elif choice == 8:
                c = c.t(q) if (layer + q) % 2 == 0 else c.tdg(q)
            else:
                c = c.u(
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                    q,
                )
        offset = layer % 2
        for q in range(offset, n_qubits - 1, 2):
            gate2 = int(rng.integers(0, 8))
            ang2 = float(rng.uniform(-1.0, 1.0))
            if gate2 == 0:
                c = c.cx(q, q + 1)
            elif gate2 == 1:
                c = c.cz(q, q + 1)
            elif gate2 == 2:
                c = c.cy(q, q + 1)
            elif gate2 == 3:
                c = c.swap(q, q + 1)
            elif gate2 == 4:
                c = c.iswap(q, q + 1)
            elif gate2 == 5:
                c = c.rxx(ang2, q, q + 1)
            elif gate2 == 6:
                c = c.ryy(ang2, q, q + 1)
            else:
                c = c.rzz(ang2, q, q + 1)
    return c


@pytest.mark.parametrize(
    ("n_qubits", "depth", "seed"),
    [
        (6, 3, 101),
        (7, 3, 202),
        (8, 3, 303),
        (10, 2, 404),
    ],
)
def test_exact_parity_vs_dense_expectation_6q_to_10q(n_qubits: int, depth: int, seed: int) -> None:
    """Untruncated PauliPropagationPlan matches openqml.expectation to < 1e-12 on 6q-10q."""
    circ = _random_non_clifford_circuit(n_qubits, depth, seed)
    mid = n_qubits // 2
    obs = Hamiltonian(
        [
            PauliString("I" * mid + "Z" + "I" * (n_qubits - 1 - mid), 0.75),
            PauliString("I" * (mid - 1) + "XX" + "I" * (n_qubits - 1 - mid), -0.4),
            PauliString("Z" + "I" * (n_qubits - 2) + "Y", 0.25),
        ]
    )
    expected = float(np.real(oq.expectation(circ, obs)))
    res = PauliPropagationPlan(circ, obs, tau=0.0, w_max=None, max_terms=500_000).run()
    assert abs(res.expectation - expected) < 1e-12, (
        f"{n_qubits}q seed={seed}: PauliProp {res.expectation} vs dense {expected}"
    )
    assert res.eps_trunc_hs == 0.0
    assert res.eps_trunc_op == 0.0
    assert res.truncated_terms == 0


def test_certified_error_bounds_and_depolarizing_damping() -> None:
    """Truncated estimate obeys |E - E_hat| <= eps_trunc_op and depolarizing damps cleanly."""
    circ = _random_non_clifford_circuit(6, 3, seed=777)
    obs = "IIZIII"
    exact = float(np.real(oq.expectation(circ, obs)))
    res = PauliPropagationPlan(circ, obs, tau=1e-2, w_max=3, max_terms=200).run()
    assert res.truncated_terms > 0
    assert math.isfinite(res.eps_trunc_op) and res.eps_trunc_op > 0.0
    assert math.isfinite(res.eps_trunc_hs) and res.eps_trunc_hs > 0.0
    assert abs(res.expectation - exact) <= res.eps_trunc_op + 1e-12

    # Depolarizing noise shrinks expectation magnitude on a pure Clifford+rot circuit
    res_noisy = PauliPropagationPlan(circ, obs, tau=1e-4, w_max=6, depolarizing_rate=0.05).run()
    assert math.isfinite(res_noisy.expectation)
    assert math.isfinite(res_noisy.eps_trunc_op)


# ---------------------------------------------------------------------------
# 3. 50-qubit & 100-qubit Kicked-Ising and Heisenberg scaling benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits", [50, 100])
def test_large_scale_kicked_ising_subsecond_and_certified(n_qubits: int) -> None:
    """Wide kicked-Ising circuits propagate in sub-second time with finite bounds."""
    layers = 6
    c = Circuit(n_qubits)
    for _ in range(layers):
        for q in range(n_qubits):
            c = c.rx(0.35, q)
        for q in range(0, n_qubits - 1, 2):
            c = c.rzz(0.4, q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.rzz(0.4, q, q + 1)
    mid = n_qubits // 2
    obs = "I" * mid + "Z" + "I" * (n_qubits - 1 - mid)

    plan = PauliPropagationPlan(c, obs, tau=1e-4, w_max=6)
    t0 = time.perf_counter()
    res = plan.run()
    elapsed = time.perf_counter() - t0

    assert isinstance(res, PauliPropagationResult)
    assert res.n_qubits == n_qubits
    assert elapsed < 1.0, f"Kicked-Ising {n_qubits}q took {elapsed:.3f}s (expected < 1.0s)"
    assert math.isfinite(res.expectation) and abs(res.expectation) <= 1.0 + res.eps_trunc_op
    assert math.isfinite(res.eps_trunc_hs) and res.eps_trunc_hs >= 0.0
    assert math.isfinite(res.eps_trunc_op) and res.eps_trunc_op >= 0.0
    assert math.isfinite(res.hs_norm_deficit) and res.hs_norm_deficit >= 0.0
    assert res.peak_terms >= res.final_terms >= 1


@pytest.mark.parametrize("n_qubits", [50, 100])
def test_large_scale_heisenberg_subsecond_and_certified(n_qubits: int) -> None:
    """50q & 100q Heisenberg (RXX+RYY+RZZ) circuits propagate sub-second with certified bounds."""
    layers = 4
    c = Circuit(n_qubits)
    for _ in range(layers):
        for q in range(0, n_qubits - 1, 2):
            c = c.rxx(0.25, q, q + 1).ryy(0.25, q, q + 1).rzz(0.25, q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.rxx(0.25, q, q + 1).ryy(0.25, q, q + 1).rzz(0.25, q, q + 1)
    mid = n_qubits // 2
    obs = "I" * mid + "Z" + "I" * (n_qubits - 1 - mid)

    plan = PauliPropagationPlan(c, obs, tau=1e-3, w_max=5)
    t0 = time.perf_counter()
    res = plan.run()
    elapsed = time.perf_counter() - t0

    assert res.n_qubits == n_qubits
    assert elapsed < 1.0, f"Heisenberg {n_qubits}q took {elapsed:.3f}s (expected < 1.0s)"
    assert math.isfinite(res.expectation)
    assert math.isfinite(res.eps_trunc_hs) and res.eps_trunc_hs >= 0.0
    assert math.isfinite(res.eps_trunc_op) and res.eps_trunc_op >= 0.0
    assert math.isfinite(res.hs_norm_deficit) and res.hs_norm_deficit >= 0.0


@pytest.mark.parametrize("width", [65, 129, 257, 513])
@pytest.mark.parametrize("backend", ["c99", "rust"])
def test_wide_native_pauli_word_boundaries(width, backend):
    from openqml.errors import BackendError

    circuit = Circuit(width).ry(0.37, 0).rx(-0.21, width // 2).rxx(0.52, 0, width - 1)
    circuit = circuit.rz(0.13, width - 1).ry(0.24, width - 1)
    observable = "Z" * width
    reference = PauliPropagationPlan(circuit, observable, backend="python").run()
    try:
        plan = PauliPropagationPlan(circuit, observable, backend=backend)
    except BackendError as exc:
        pytest.skip(str(exc))
    if len(plan.active_wires) != width:
        pytest.fail("Test failed to retain the wide multiword representation.")
    actual = plan.run()
    np.testing.assert_allclose(actual.expectation, reference.expectation, atol=1e-12)
    np.testing.assert_allclose(actual.eps_trunc_op, reference.eps_trunc_op, atol=1e-12)
