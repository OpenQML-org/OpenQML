"""Correctness, multi-word, sampling, and performance tests for extended stabilizer simulation."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.errors import ResourceError, ValidationError
from openqml.ir.core import Circuit
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.sim._extended_stabilizer import (
    ExtendedStabilizerPlan,
    _CHFormState,
    _heisenberg_clifford_step,
    _heisenberg_clifford_vec64,
)
from openqml.sim.dense import statevector


def _build_random_clifford_t(
    n: int,
    depth: int,
    t_count: int,
    seed: int = 0,
    *,
    include_all_gates: bool = False,
) -> Circuit:
    rng = np.random.default_rng(seed)
    one_q = ["h", "s", "sdg", "x", "y", "z"]
    two_q = ["cx", "cz"]
    if include_all_gates:
        one_q = one_q + ["sx", "sxdg"]
        two_q = two_q + ["cy", "swap", "iswap"]
    gp = float(rng.uniform(-math.pi, math.pi)) if include_all_gates else 0.0
    c = Circuit(n, global_phase=gp)
    slots = max(1, depth * n)
    t_slots = set(rng.choice(slots, size=min(t_count, slots), replace=False))
    idx = 0
    for d in range(depth):
        for q in range(n):
            g1 = str(rng.choice(one_q))
            c = getattr(c, g1)(q)
            if idx in t_slots:
                if include_all_gates:
                    nc = str(rng.choice(["t", "tdg", "rx", "ry", "rz", "p"]))
                    if nc in {"t", "tdg"}:
                        c = getattr(c, nc)(q)
                    else:
                        c = getattr(c, nc)(float(rng.uniform(0.15, 1.35)), q)
                else:
                    c = c.t(q)
            idx += 1
        offset = d % 2
        for q in range(offset, n - 1, 2):
            g2 = str(rng.choice(two_q))
            c = getattr(c, g2)(q, q + 1)
    return c


def _sv_pauli_exp(sv: np.ndarray, paulis: str) -> float:
    n = len(paulis)
    psi = sv.reshape((2,) * n)
    out = psi.copy()
    for q, ch in enumerate(paulis):
        if ch == "I":
            continue
        out = np.moveaxis(out, q, 0)
        if ch == "X":
            out = out[::-1].copy()
        elif ch == "Z":
            out = out.copy()
            out[1] = -out[1]
        elif ch == "Y":
            tmp = out.copy()
            out = np.empty_like(tmp)
            out[0] = -1j * tmp[1]
            out[1] = 1j * tmp[0]
        out = np.moveaxis(out, 0, q)
    return float(np.real(np.vdot(psi.ravel(), out.ravel())))


# ---------------------------------------------------------------------------
# 1. Strict lazy import verification
# ---------------------------------------------------------------------------


def test_lazy_imports_no_heavy_ml_frameworks() -> None:
    """Extended-stabilizer imports must not eagerly load optional ML frameworks."""
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.sim; "
        "import openqml.sim._extended_stabilizer; "
        "forbidden = ['torch', 'triton', 'jax', 'flax', 'optax']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}\n{proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Vectorized Clifford conjugation & CH-form exactness
# ---------------------------------------------------------------------------


def test_heisenberg_vec64_matches_scalar_all_cliffords() -> None:
    """Vectorized uint64 Clifford conjugation must match scalar reference on all 15 gates."""
    rng = np.random.default_rng(2026)
    n = 12
    B = 128
    x_arr = rng.integers(0, 1 << n, size=B, dtype=np.uint64)
    z_arr = rng.integers(0, 1 << n, size=B, dtype=np.uint64)
    c_arr = rng.uniform(-2.0, 2.0, size=B).astype(np.float64)

    gates = [
        ("id", (0,)),
        ("i", (3,)),
        ("x", (1,)),
        ("y", (2,)),
        ("z", (4,)),
        ("h", (5,)),
        ("s", (6,)),
        ("sdg", (7,)),
        ("sx", (8,)),
        ("sxdg", (9,)),
        ("cx", (1, 10)),
        ("cy", (2, 11)),
        ("cz", (3, 9)),
        ("swap", (0, 8)),
        ("iswap", (4, 7)),
        ("iswap_dg", (5, 6)),
    ]

    for name, qs in gates:
        xv = x_arr.copy()
        zv = z_arr.copy()
        cv = c_arr.copy()
        _heisenberg_clifford_vec64(name, qs, xv, zv, cv.view(np.uint64))
        for i in range(B):
            rx, rz, rsgn = _heisenberg_clifford_step(name, qs, int(x_arr[i]), int(z_arr[i]), 1)
            assert int(xv[i]) == rx
            assert int(zv[i]) == rz
            assert abs(float(cv[i]) - (float(c_arr[i]) * rsgn)) < 1e-14


def test_ch_form_batch_and_support_exact() -> None:
    """CH-form batched/sparse amplitudes and support sampling match dense results."""
    n = 6
    c = _build_random_clifford_t(n, depth=6, t_count=0, seed=11, include_all_gates=True)
    sv = statevector(c)
    gp = float(c.global_phase.evaluate({}))
    st = _CHFormState(n)
    for op in c.operations:
        st.apply_clifford(op.name.lower(), tuple(op.qubits))

    # Map big-endian index to wire-0=LSB bitstring integer
    y_all = np.array(
        [sum(((idx >> (n - 1 - q)) & 1) << q for q in range(n)) for idx in range(1 << n)],
        dtype=np.uint64,
    )
    phase = complex(math.cos(gp), math.sin(gp))
    batch_amps = phase * st.amplitudes_batch(y_all)
    max_err = float(np.max(np.abs(batch_amps - sv)))
    assert max_err < 1e-12

    # Check sparse batch matches dense batch
    alive_idx, alive_amps = st.amplitudes_batch_sparse(y_all)
    rebuilt = np.zeros(1 << n, dtype=np.complex128)
    rebuilt[alive_idx] = phase * alive_amps
    assert float(np.max(np.abs(rebuilt - sv))) < 1e-12

    # Check sample_support_u64 draws strictly from the exact support of |phi_0>
    rng = np.random.default_rng(7)
    samples = st.sample_support_u64(256, rng)
    s_amps = st.amplitudes_batch(samples)
    expected_mag = 2.0 ** (-0.5 * st.v.bit_count())
    assert np.allclose(np.abs(s_amps), expected_mag, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Exact numerical equivalence vs dense statevector (atol=1e-10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "t_count", "seed"),
    [
        (4, 0, 101),
        (5, 4, 102),
        (6, 6, 103),
        (8, 8, 104),
    ],
)
def test_exact_equivalence_amplitudes_probabilities_expectations(
    n: int, t_count: int, seed: int
) -> None:
    """Amplitudes, probabilities, and Pauli/Hamiltonian expectations match dense to atol=1e-10."""
    c = _build_random_clifford_t(n, depth=5, t_count=t_count, seed=seed, include_all_gates=True)
    # Also include 2-qubit non-Clifford rotations
    if n >= 4 and t_count <= 6:
        c = c.rzz(0.37, 0, 1).rxx(-0.41, 1, 2).ryy(0.29, 2, 3)

    sv = statevector(c)
    plan = ExtendedStabilizerPlan.compile(c, max_non_clifford=12)

    # Check CH-form path explicitly on a sample of bitstrings (or all for n <= 6)
    indices = (
        list(range(1 << n))
        if n <= 6
        else list(np.random.default_rng(seed).choice(1 << n, size=64, replace=False))
    )
    bitstrings = [format(int(i), f"0{n}b") for i in indices]

    ch_amps = np.array(
        [plan._amplitude_via_commuted_paulis(b) for b in bitstrings], dtype=np.complex128
    )
    dense_amps = sv[indices]
    assert float(np.max(np.abs(ch_amps - dense_amps))) < 1e-10

    pub_amps = plan.amplitudes(bitstrings)
    assert float(np.max(np.abs(pub_amps - dense_amps))) < 1e-10

    pub_probs = plan.probabilities(bitstrings)
    dense_probs = np.abs(dense_amps) ** 2
    assert float(np.max(np.abs(pub_probs - dense_probs))) < 1e-10

    # Check PauliString & Hamiltonian expectations
    rng = np.random.default_rng(seed + 500)
    paulis = []
    for _ in range(6):
        s = "".join(rng.choice(["I", "X", "Y", "Z"], size=n))
        paulis.append(PauliString(s, float(rng.uniform(-1.5, 1.5))))
    ham = Hamiltonian(tuple(paulis))

    vals, meta = plan.expectations_with_meta((*paulis, ham))
    assert meta["non_clifford_count"] == plan.non_clifford_count
    assert meta["peak_branches"] >= 1

    ref_vals = [float(p.coefficient) * _sv_pauli_exp(sv, p.paulis) for p in paulis]
    ref_vals.append(float(sum(ref_vals)))
    for got, ref in zip(vals, ref_vals, strict=True):
        assert abs(got - ref) < 1e-10


def test_boundary_continuity_n12_n13_and_n16_n17() -> None:
    """Amplitudes and phases are continuous across dense/CH-form boundaries."""
    for n_small, n_large in [(12, 13), (16, 17)]:
        c_small = Circuit(n_small, global_phase=0.33).h(0).t(0).cx(0, 1).ry(0.7, 1).cz(1, 2).sx(2)
        c_large = Circuit(n_large, global_phase=0.33).h(0).t(0).cx(0, 1).ry(0.7, 1).cz(1, 2).sx(2)
        p_small = ExtendedStabilizerPlan.compile(c_small, max_non_clifford=8)
        p_large = ExtendedStabilizerPlan.compile(c_large, max_non_clifford=8)
        for pref in ("000", "001", "010", "011", "100", "101", "110", "111"):
            a_s = p_small.amplitude(pref + "0" * (n_small - 3))
            a_l = p_large.amplitude(pref + "0" * (n_large - 3))
            assert abs(a_s - a_l) < 1e-11


# ---------------------------------------------------------------------------
# 4. Multi-word (> 64 qubits) exactness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [70, 130])
def test_multiword_above_64_qubits_expectations_and_amplitudes(n: int) -> None:
    """Verify exact expectations and CH-form amplitudes on >64-qubit multi-word circuits."""
    # Place non-trivial Clifford+T blocks spanning word boundaries (qubits 0, 1, 63, 64, n-2, n-1)
    q_active = [0, 1, 63, 64, n - 2, n - 1]
    c = Circuit(n)
    c = c.h(0).t(0).cx(0, 63).h(63).t(63).cx(63, 64).rz(0.45, 64).cx(64, n - 1).ry(0.6, n - 1)
    c = c.h(1).t(1).cz(1, n - 2).rzz(0.3, 0, n - 1)

    # Build equivalent 6-qubit dense circuit on the 6 active wires
    idx_map = {q: i for i, q in enumerate(q_active)}
    c6 = Circuit(6)
    c6 = (
        c6.h(idx_map[0])
        .t(idx_map[0])
        .cx(idx_map[0], idx_map[63])
        .h(idx_map[63])
        .t(idx_map[63])
        .cx(idx_map[63], idx_map[64])
        .rz(0.45, idx_map[64])
        .cx(idx_map[64], idx_map[n - 1])
        .ry(0.6, idx_map[n - 1])
        .h(idx_map[1])
        .t(idx_map[1])
        .cz(idx_map[1], idx_map[n - 2])
        .rzz(0.3, idx_map[0], idx_map[n - 1])
    )
    sv6 = statevector(c6)
    plan = ExtendedStabilizerPlan.compile(c, max_non_clifford=10)

    # Expectations spanning word boundaries
    for active_p in ("XZZXYZ", "ZZZZZZ", "YIXZXY", "IXZYIX"):
        full = ["I"] * n
        for q, ch in zip(q_active, active_p, strict=True):
            full[q] = ch
        got = plan.expectations((PauliString("".join(full), 1.0),))[0]
        ref = _sv_pauli_exp(sv6, active_p)
        assert abs(got - ref) < 1e-10

    # Amplitudes spanning word boundaries
    for bits6 in ("000000", "101010", "011101", "111111"):
        full_b = ["0"] * n
        for q, ch in zip(q_active, bits6, strict=True):
            full_b[q] = ch
        got_a = plan.amplitude("".join(full_b))
        ref_a = complex(sv6[int(bits6, 2)])
        assert abs(got_a - ref_a) < 1e-10


# ---------------------------------------------------------------------------
# 5. Sampling & edge cases
# ---------------------------------------------------------------------------


def test_independent_sampling_support() -> None:
    """Verify Born-rule sampling across both compact and wide state spaces."""
    # 1. Small circuit (n = 4): exact sampling matches dense probabilities
    c4 = Circuit(4).h(0).t(0).cx(0, 1).ry(0.8, 2).cx(2, 3)
    p4 = ExtendedStabilizerPlan.compile(c4, max_non_clifford=8)
    counts4 = p4.sample(shots=2048, seed=42)
    assert sum(counts4.values()) == 2048
    sv4 = statevector(c4)
    for b, cnt in counts4.items():
        ref_p = abs(sv4[int(b, 2)]) ** 2
        assert abs(cnt / 2048.0 - ref_p) < 0.04

    # 2. 20-qubit GHZ+T state: only '0'*20 and '1'*20 have nonzero amplitude
    n = 20
    c20 = Circuit(n).h(0).t(0)
    for q in range(n - 1):
        c20 = c20.cx(q, q + 1)
    p20 = ExtendedStabilizerPlan.compile(c20, max_non_clifford=8)
    counts20 = p20.sample(shots=256, seed=7)
    assert sum(counts20.values()) == 256
    assert set(counts20.keys()).issubset({"0" * n, "1" * n})


def test_edge_cases_and_validation() -> None:
    """Test empty inputs, pure Clifford circuits, resource limits, and validation errors."""
    c_pure = Circuit(4).h(0).cx(0, 1).s(1)
    p_pure = ExtendedStabilizerPlan.compile(c_pure, max_non_clifford=0)
    assert p_pure.non_clifford_count == 0
    assert p_pure.amplitudes([]).size == 0
    assert p_pure.probabilities([]).size == 0
    assert p_pure.expectations((PauliString("IIII", 2.5),)) == (2.5,)

    with pytest.raises(ResourceError):
        ExtendedStabilizerPlan.compile(Circuit(2).t(0).t(1), max_non_clifford=1)
    with pytest.raises(ValidationError):
        p_pure.amplitude(True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        p_pure.amplitude("010")
    with pytest.raises(ValidationError):
        p_pure.sample(shots=0)
    with pytest.raises(ValidationError):
        p_pure.sample(shots=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. Performance benchmarks
# ---------------------------------------------------------------------------


def test_perf_high_branching_expectations_and_batched_amplitudes() -> None:
    """Verify Heisenberg expectation and CH-form amplitude performance."""
    # High-branching Heisenberg expectation: n=20, t=12 -> 4096 active Pauli branches
    rng = np.random.default_rng(7)
    n, t_count = 20, 12
    c_exp = Circuit(n)
    for d in range(6):
        for q in range(n):
            c_exp = getattr(c_exp, str(rng.choice(["h", "s", "sdg", "sx", "x", "y", "z"])))(q)
        for q in range(d % 2, n - 1, 2):
            c_exp = getattr(c_exp, str(rng.choice(["cx", "cz"])))(q, q + 1)
    for q in range(t_count):
        c_exp = c_exp.t(q)
    obs = (PauliString("X" * t_count + "I" * (n - t_count), 1.0),)
    p_exp = ExtendedStabilizerPlan.compile(c_exp, obs, max_non_clifford=12)

    t0 = time.perf_counter()
    vals, meta = p_exp.expectations_with_meta()
    dt_exp = time.perf_counter() - t0
    assert meta["peak_branches"] == 4096
    assert math.isfinite(vals[0]) and -1.0 - 1e-12 <= vals[0] <= 1.0 + 1e-12
    assert dt_exp < 1.0, f"4096-branch Heisenberg expectation too slow: {dt_exp:.3f}s"

    # Batched CH-form amplitudes: n=20, t=10, 64 bitstrings
    c_amp = _build_random_clifford_t(20, depth=8, t_count=10, seed=19)
    p_amp = ExtendedStabilizerPlan.compile(c_amp, (), max_non_clifford=12)
    bits20 = ["".join(rng.choice(["0", "1"], size=20)) for _ in range(64)]

    t1 = time.perf_counter()
    amps = p_amp.amplitudes(bits20)
    dt_amp = time.perf_counter() - t1
    assert amps.shape == (64,)
    assert np.all(np.isfinite(amps.real)) and np.all(np.isfinite(amps.imag))
    assert dt_amp < 1.0, f"64-bitstring n=20 t=10 batched amplitudes too slow: {dt_amp:.3f}s"


@pytest.mark.parametrize("n", [1, 13, 65])
def test_independent_sampling_interference_matches_density(n):
    angle = 0.7
    circuit = Circuit(n).h(0).ry(angle, 0).rz(0.4, 0)
    plan = ExtendedStabilizerPlan.compile(circuit)
    counts = plan.sample(shots=4096, seed=4)
    one = "1" + "0" * (n - 1)
    zero = "0" * n
    expected = statevector(Circuit(1).h(0).ry(angle, 0).rz(0.4, 0))
    assert set(counts) == {zero, one}
    assert sum(counts.values()) == 4096
    assert abs(counts[one] / 4096 - abs(expected[1]) ** 2) < 0.035
    np.testing.assert_allclose(plan.amplitudes([zero, one]), expected, atol=1e-12)


def test_wide_sampling_does_not_admit_impossible_outcomes_at_tiny_probabilities():
    circuit = Circuit(110)
    for wire in range(105):
        circuit = circuit.h(wire)
    plan = ExtendedStabilizerPlan.compile(circuit)
    counts = plan.sample(shots=256, seed=7)
    assert sum(counts.values()) == len(counts) == 256
    assert all(word.endswith("00000") for word in counts)


@pytest.mark.parametrize("angle", [math.pi / 2, math.pi, 3 * math.pi / 2, -math.pi / 2])
def test_clifford_ry_lowering_preserves_phase(angle):
    circuit = Circuit(1).ry(angle, 0)
    plan = ExtendedStabilizerPlan.compile(circuit, max_non_clifford=0)
    np.testing.assert_allclose(
        [plan._amplitude_via_commuted_paulis("0"), plan._amplitude_via_commuted_paulis("1")],
        statevector(circuit),
        atol=2e-15,
    )


def test_stabilizer_limits_follow_budget_and_explicit_policy():
    from openqml.compute.kernel import ComputePolicy, compute_context
    from openqml.sim.router import EngineKind, RouterConfig, UnifiedSimRouter

    circuit = Circuit(1)
    for _ in range(14):
        circuit = circuit.ry(0.2, 0)
    plan = ExtendedStabilizerPlan.compile(circuit)
    assert plan.non_clifford_count == 14
    assert plan.expectations((PauliString("Z"),))[0] == pytest.approx(math.cos(2.8))
    router = UnifiedSimRouter(RouterConfig(force_engine=EngineKind.EXTENDED_STABILIZER))
    assert router.run(circuit, PauliString("Z")).value == pytest.approx(math.cos(2.8))
    with pytest.raises(ResourceError):
        ExtendedStabilizerPlan.compile(circuit, max_non_clifford=12)
    with compute_context(policy=ComputePolicy(max_memory_mb=0.001)):
        with pytest.raises(ResourceError, match="workspace"):
            plan.expectations((PauliString("Z"),))
    with pytest.raises(ValidationError, match="max_proposals"):
        plan.sample(4, max_proposals=3)
    # Seeded finite work budget: two interfering branches need rejection.
    with pytest.raises(ResourceError, match="proposal budget"):
        ExtendedStabilizerPlan.compile(Circuit(1).h(0).ry(0.7, 0)).sample(
            128, seed=4, max_proposals=128
        )
    with pytest.warns(DeprecationWarning, match="burn_in"):
        assert sum(plan.sample(4, seed=3, burn_in=0, thin=1).values()) == 4


def test_tiny_rotation_is_not_snapped_or_pruned():
    from openqml.sim.router import UnifiedSimRouter

    angle = 1e-16
    circuit = Circuit(1).ry(angle, 0)
    plan = ExtendedStabilizerPlan.compile(circuit)
    assert plan.non_clifford_count == 1
    assert plan.expectations([PauliString("X")])[0] == pytest.approx(angle, abs=1e-30)
    assert UnifiedSimRouter().run(circuit, PauliString("X")).value == pytest.approx(
        angle, abs=1e-30
    )


def test_branch_capacity_depends_on_active_wires_not_declared_width():
    from openqml.sim.router import EngineKind, RouterConfig, UnifiedSimRouter

    circuit = Circuit(96)
    for _ in range(40):
        circuit = circuit.ry(0.13, 95)
    obs = PauliString("I" * 95 + "Z")
    plan = ExtendedStabilizerPlan.compile(circuit, max_memory_mb=1)
    assert plan.non_clifford_count == 40
    assert plan.expectations([obs])[0] == pytest.approx(math.cos(40 * 0.13))
    router = UnifiedSimRouter(
        RouterConfig(force_engine=EngineKind.EXTENDED_STABILIZER, max_memory_mb=1)
    )
    assert router.run(circuit, obs).value == pytest.approx(math.cos(40 * 0.13))
