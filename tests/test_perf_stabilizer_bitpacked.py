"""Parity, high-qubit correctness, and performance tests for 64-bit bit-packed stabilizer simulation."""

from __future__ import annotations

import time

import numpy as np
import pytest

import openqml as oq
from openqml.runtime.backends import ExecutionOptions
from openqml.sim import _stabilizer
from openqml.sim._stabilizer import (
    BitPackedPauliTableau,
    BitPackedStabilizerTableau,
    _rowsum_phase_delta,
    readouts,
    sample_counts,
)


def _build_random_clifford(
    num_qubits: int,
    depth: int,
    seed: int = 0,
    *,
    include_extended_cliffords: bool = False,
):
    rng = np.random.default_rng(seed)
    one_q = ["h", "s", "sdg", "x", "y", "z"]
    two_q = ["cx", "cz", "swap"]
    if include_extended_cliffords:
        one_q = one_q + ["sx", "sxdg"]
        two_q = two_q + ["cy", "iswap"]
    builder = oq.CircuitBuilder(num_qubits)
    for layer in range(depth):
        for q in range(num_qubits):
            getattr(builder, one_q[int(rng.integers(len(one_q)))])(q)
        offset = layer % 2
        for q in range(offset, num_qubits - 1, 2):
            getattr(builder, two_q[int(rng.integers(len(two_q)))])(q, q + 1)
    return builder.build()


def test_native_affine_support_and_sampling_preserve_exact_seeded_counts(monkeypatch):
    from openqml.sim import _rust

    if _rust.affine_reduction_kernel() is None or _rust.affine_draw_kernel() is None:
        pytest.skip("The optional Rust library is unavailable.")
    circuit = _build_random_clifford(131, 12, seed=81, include_extended_cliffords=True)
    wires = tuple(range(130, -1, -1))
    masks, offsets, rank = _stabilizer._affine_support_packed(circuit, wires)
    assert rank > 64
    native = _stabilizer._draw_packed(masks, offsets, rank, 4403, 211, 64 << 20)
    monkeypatch.setattr(_rust, "affine_reduction_kernel", lambda: None)
    monkeypatch.setattr(_rust, "affine_draw_kernel", lambda: None)
    fallback = _stabilizer._affine_support_packed(circuit, wires)
    np.testing.assert_array_equal(fallback[0], masks)
    np.testing.assert_array_equal(fallback[1], offsets)
    assert fallback[2] == rank
    assert native == _stabilizer._draw_packed(*fallback, 4403, 211, 64 << 20)


def _build_ghz(num_qubits: int):
    builder = oq.CircuitBuilder(num_qubits)
    builder.h(0)
    for q in range(num_qubits - 1):
        builder.cx(q, q + 1)
    return builder.build()


def _build_cluster_1d(num_qubits: int):
    builder = oq.CircuitBuilder(num_qubits)
    for q in range(num_qubits):
        builder.h(q)
    for q in range(0, num_qubits - 1, 2):
        builder.cz(q, q + 1)
    for q in range(1, num_qubits - 1, 2):
        builder.cz(q, q + 1)
    return builder.build()


# ---------------------------------------------------------------------------
# 1. Exact bitwise phase-accumulator (rowsum) verification
# ---------------------------------------------------------------------------


def test_rowsum_phase_delta_matches_aaronson_gottesman_all_pairs():
    """Verify exact bitwise phase formula against Aaronson-Gottesman g(x1,z1,x2,z2) on all 16 pairs."""

    def g_ref(x1, z1, x2, z2):
        if x1 == 0 and z1 == 0:
            return 0
        if x1 == 1 and z1 == 1:
            return z2 - x2
        if x1 == 1 and z1 == 0:
            return z2 * (2 * x2 - 1)
        return x2 * (1 - 2 * z2)

    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    got = int(
                        _rowsum_phase_delta(
                            np.array([x1], dtype=np.uint64),
                            np.array([z1], dtype=np.uint64),
                            np.array([x2], dtype=np.uint64),
                            np.array([z2], dtype=np.uint64),
                        )
                    )
                    assert got == (g_ref(x1, z1, x2, z2) % 4)


def test_rowsum_phase_delta_multiword_non_multiple_of_64():
    """Verify multi-word (130-qubit, 3 uint64 words) bitwise phase accumulation."""
    rng = np.random.default_rng(2026)
    n = 130
    x1_b = rng.integers(0, 2, size=n, dtype=np.uint8)
    z1_b = rng.integers(0, 2, size=n, dtype=np.uint8)
    x2_b = rng.integers(0, 2, size=n, dtype=np.uint8)
    z2_b = rng.integers(0, 2, size=n, dtype=np.uint8)

    def _pack1d(bits):
        raw = np.packbits(bits, bitorder="little")
        n_u64 = (n + 63) // 64
        raw = np.pad(raw, (0, n_u64 * 8 - raw.size))
        return raw.view(np.uint64)

    ref_sum = 0
    for a, b, c, d in zip(x1_b, z1_b, x2_b, z2_b, strict=True):
        if a == 1 and b == 1:
            ref_sum += int(d) - int(c)
        elif a == 1 and b == 0:
            ref_sum += int(d) * (2 * int(c) - 1)
        elif a == 0 and b == 1:
            ref_sum += int(c) * (1 - 2 * int(d))

    got = int(_rowsum_phase_delta(_pack1d(x1_b), _pack1d(z1_b), _pack1d(x2_b), _pack1d(z2_b)))
    assert got == (ref_sum % 4)


# ---------------------------------------------------------------------------
# 2. Exact parity against dense statevector simulation (6q - 10q)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_qubits", [6, 8, 10])
@pytest.mark.parametrize("seed", [11, 29])
def test_exact_parity_against_dense_statevector_expectations(num_qubits, seed):
    """All Clifford gates + Z/X/Y Pauli strings + Hamiltonians match dense statevector exactly."""
    circuit = _build_random_clifford(
        num_qubits, depth=8, seed=seed, include_extended_cliffords=True
    )
    rng = np.random.default_rng(seed + 100)
    paulis = []
    # Single-qubit X, Y, Z on every wire plus random multi-qubit Pauli strings.
    for q in range(num_qubits):
        for p in ("X", "Y", "Z"):
            paulis.append(oq.PauliString("I" * q + p + "I" * (num_qubits - 1 - q)))
    for _ in range(16):
        word = "".join(rng.choice(["I", "X", "Y", "Z"], size=num_qubits))
        paulis.append(oq.PauliString(word, coefficient=float(rng.choice([-1.5, 0.5, 1.0, 2.25]))))

    ham = oq.Hamiltonian(tuple(paulis[:8]))
    all_obs = tuple(paulis) + (ham,)

    stab_vals = readouts(circuit, all_obs)
    dense_vals = oq.expectations(circuit, all_obs, backend="numpy")
    np.testing.assert_allclose(stab_vals, dense_vals, atol=1e-12)

    # Also verify BitPackedStabilizerTableau agrees on every Pauli observable.
    tab = BitPackedStabilizerTableau(num_qubits).apply_circuit(circuit)
    for obs, expected in zip(paulis, dense_vals[:-1], strict=True):
        assert tab.expectation_pauli(obs) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("num_qubits", [6, 8])
def test_exact_parity_measurement_distribution_vs_dense(num_qubits):
    """Verify bit-packed sample_counts and BitPackedStabilizerTableau Z-measurement distributions."""
    circuit = _build_random_clifford(num_qubits, depth=6, seed=77, include_extended_cliffords=True)
    state = oq.statevector(circuit, backend="numpy")
    exact_probs = np.abs(state) ** 2
    support = {format(i, f"0{num_qubits}b") for i, p in enumerate(exact_probs) if p > 1e-12}
    expected_p = 1.0 / len(support)

    shots = 8192
    opts = ExecutionOptions(seed=42, max_memory_mb=512)
    counts = sample_counts(circuit, shots, opts, None)
    assert sum(counts.values()) == shots
    # Every sampled bitstring must lie in the exact stabilizer support.
    assert set(counts.keys()).issubset(support)
    # Deterministic repeatability with the same seed.
    assert sample_counts(circuit, shots, opts, None) == counts
    # Empirical distribution matches uniform distribution over exact support.
    for bitstring in support:
        emp = counts.get(bitstring, 0) / shots
        assert abs(emp - expected_p) < max(
            0.03, 5.0 * np.sqrt(expected_p * (1.0 - expected_p) / shots)
        )

    # Also verify BitPackedStabilizerTableau.measure_z samples strictly within exact support.
    base_tab = BitPackedStabilizerTableau(num_qubits).apply_circuit(circuit)
    rng = np.random.default_rng(99)
    for _ in range(64):
        t_copy = base_tab.copy()
        bits = "".join(str(t_copy.measure_z(q, rng=rng)) for q in range(num_qubits))
        assert bits in support


# ---------------------------------------------------------------------------
# 3. High-qubit & non-64-multiple correctness (63, 65, 128, 129, 256, 512)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_qubits", [63, 65, 128, 129, 256, 512])
def test_high_qubit_ghz_expectations_and_sampling(num_qubits):
    """GHZ states on 63..512 qubits (including non-64 multiples): exact stabilizers and samples."""
    ghz = _build_ghz(num_qubits)
    obs = [
        oq.PauliString("X" * num_qubits),
        oq.PauliString("Z" + "I" * (num_qubits - 2) + "Z"),
        oq.PauliString("Z" + "I" * (num_qubits - 1)),
        oq.PauliString("Y" + "X" * (num_qubits - 2) + "Y"),
    ]
    vals = readouts(ghz, obs)
    # <X...X> = +1, <Z_0 Z_{n-1}> = +1, <Z_0> = 0, <Y X...X Y> = -1.
    np.testing.assert_allclose(vals, [1.0, 1.0, 0.0, -1.0], atol=1e-12)

    tab = BitPackedStabilizerTableau(num_qubits).apply_circuit(ghz)
    assert tab.expectation_pauli(obs[0]) == pytest.approx(1.0)
    assert tab.expectation_pauli(obs[1]) == pytest.approx(1.0)
    assert tab.expectation_pauli(obs[2]) == pytest.approx(0.0)
    assert tab.expectation_pauli(obs[3]) == pytest.approx(-1.0)

    opts = ExecutionOptions(seed=17, max_memory_mb=1024)
    counts = sample_counts(ghz, 512, opts, None)
    assert sum(counts.values()) == 512
    assert set(counts.keys()) == {"0" * num_qubits, "1" * num_qubits}


@pytest.mark.parametrize("num_qubits", [65, 128, 256, 512])
def test_high_qubit_cluster_state_stabilizers(num_qubits):
    """1D cluster state K_i = Z_{i-1} X_i Z_{i+1} has +1 expectation on every wire."""
    cluster = _build_cluster_1d(num_qubits)
    test_sites = [0, 1, 63, 64, num_qubits // 2, num_qubits - 2, num_qubits - 1]
    obs = []
    for i in test_sites:
        chars = ["I"] * num_qubits
        chars[i] = "X"
        if i > 0:
            chars[i - 1] = "Z"
        if i + 1 < num_qubits:
            chars[i + 1] = "Z"
        obs.append(oq.PauliString("".join(chars)))
    # Also include a non-stabilizer Z_0 (must be 0.0).
    obs.append(oq.PauliString("Z" + "I" * (num_qubits - 1)))

    vals = readouts(cluster, obs)
    expected = [1.0] * len(test_sites) + [0.0]
    np.testing.assert_allclose(vals, expected, atol=1e-12)

    tab = BitPackedStabilizerTableau(num_qubits).apply_circuit(cluster)
    for o, exp in zip(obs, expected, strict=True):
        assert tab.expectation_pauli(o) == pytest.approx(exp, abs=1e-12)


@pytest.mark.parametrize("num_qubits", [63, 65, 129, 256, 512])
def test_high_qubit_random_clifford_tableau_vs_heisenberg_parity(num_qubits):
    """Heisenberg readouts() and Schrodinger BitPackedStabilizerTableau agree on random Cliffords."""
    circuit = _build_random_clifford(num_qubits, depth=12, seed=num_qubits)
    obs = [
        oq.PauliString("I" * q + "Z" + "I" * (num_qubits - 1 - q))
        for q in (0, 1, 62, 63, num_qubits - 1)
        if q < num_qubits
    ]
    heis = readouts(circuit, obs)
    tab = BitPackedStabilizerTableau(num_qubits).apply_circuit(circuit)
    schrod = tuple(tab.expectation_pauli(o) for o in obs)
    np.testing.assert_allclose(heis, schrod, atol=1e-12)

    # Verify Z-basis sampling runs cleanly and respects shot counts.
    opts = ExecutionOptions(seed=314, max_memory_mb=2048)
    counts = sample_counts(circuit, 128, opts, None)
    assert sum(counts.values()) == 128
    assert all(len(k) == num_qubits for k in counts)


# ---------------------------------------------------------------------------
# 4. Wall-clock performance benchmark (128q and 512q Clifford circuits)
# ---------------------------------------------------------------------------


def _run_int8_chp_baseline(circuit, seed=7):
    """Reference byte-per-entry int8 CHP stabilizer tableau (gates + Z-measurement)."""
    n = circuit.num_qubits
    x_tab = np.zeros((2 * n, n), dtype=np.int8)
    z_tab = np.zeros((2 * n, n), dtype=np.int8)
    r_tab = np.zeros(2 * n, dtype=np.int8)
    for i in range(n):
        x_tab[i, i] = 1
        z_tab[n + i, i] = 1

    def rowsum(xh, zh, rh, xi, zi, ri):
        g = np.zeros(n, dtype=np.int32)
        m11 = (xi == 1) & (zi == 1)
        m10 = (xi == 1) & (zi == 0)
        m01 = (xi == 0) & (zi == 1)
        g[m11] = zh[m11] - xh[m11]
        g[m10] = zh[m10] * (2 * xh[m10] - 1)
        g[m01] = xh[m01] * (1 - 2 * zh[m01])
        total = int(2 * rh + 2 * ri + int(np.sum(g)))
        return xh ^ xi, zh ^ zi, (1 if (total % 4) == 2 else 0)

    for op in circuit.operations:
        nm = op.name
        if nm == "h":
            a = op.qubits[0]
            r_tab ^= x_tab[:, a] & z_tab[:, a]
            tmp = x_tab[:, a].copy()
            x_tab[:, a] = z_tab[:, a]
            z_tab[:, a] = tmp
        elif nm == "s":
            a = op.qubits[0]
            r_tab ^= x_tab[:, a] & z_tab[:, a]
            z_tab[:, a] ^= x_tab[:, a]
        elif nm == "sdg":
            a = op.qubits[0]
            r_tab ^= x_tab[:, a] & (z_tab[:, a] ^ 1)
            z_tab[:, a] ^= x_tab[:, a]
        elif nm == "x":
            r_tab ^= z_tab[:, op.qubits[0]]
        elif nm == "y":
            a = op.qubits[0]
            r_tab ^= x_tab[:, a] ^ z_tab[:, a]
        elif nm == "z":
            r_tab ^= x_tab[:, op.qubits[0]]
        elif nm == "cx":
            a, b = op.qubits
            r_tab ^= x_tab[:, a] & z_tab[:, b] & (x_tab[:, b] ^ z_tab[:, a] ^ 1)
            x_tab[:, b] ^= x_tab[:, a]
            z_tab[:, a] ^= z_tab[:, b]
        elif nm == "cz":
            a, b = op.qubits
            r_tab ^= x_tab[:, a] & x_tab[:, b] & (z_tab[:, a] ^ z_tab[:, b])
            z_tab[:, a] ^= x_tab[:, b]
            z_tab[:, b] ^= x_tab[:, a]
        elif nm == "swap":
            a, b = op.qubits
            tx = x_tab[:, a].copy()
            x_tab[:, a] = x_tab[:, b]
            x_tab[:, b] = tx
            tz = z_tab[:, a].copy()
            z_tab[:, a] = z_tab[:, b]
            z_tab[:, b] = tz

    rng = np.random.default_rng(seed)
    out = np.zeros(n, dtype=np.uint8)
    for q in range(n):
        p = -1
        for row in range(n, 2 * n):
            if x_tab[row, q]:
                p = row
                break
        if p >= 0:
            for row in range(2 * n):
                if row != p and x_tab[row, q]:
                    x_tab[row], z_tab[row], r_tab[row] = rowsum(
                        x_tab[row], z_tab[row], int(r_tab[row]), x_tab[p], z_tab[p], int(r_tab[p])
                    )
            x_tab[p - n] = x_tab[p]
            z_tab[p - n] = z_tab[p]
            r_tab[p - n] = r_tab[p]
            x_tab[p] = 0
            z_tab[p] = 0
            z_tab[p, q] = 1
            bit = int(rng.integers(0, 2))
            r_tab[p] = bit
            out[q] = bit
        else:
            acc_x = np.zeros(n, dtype=np.int8)
            acc_z = np.zeros(n, dtype=np.int8)
            acc_r = 0
            for row in range(n):
                if x_tab[row, q]:
                    acc_x, acc_z, acc_r = rowsum(
                        acc_x, acc_z, acc_r, x_tab[row + n], z_tab[row + n], int(r_tab[row + n])
                    )
            out[q] = acc_r
    return out


def test_perf_benchmark_128q_and_512q_bitpacked_vs_int8_tableau():
    """Verify bit-packed uint64 tableau achieves strong wall-clock speedup over int8 CHP baseline."""
    # 128q depth-25: exact parity + speedup vs int8 CHP
    c128 = _build_random_clifford(128, depth=25, seed=42)
    _ = c128.operations

    t0 = time.perf_counter()
    ref_bits = _run_int8_chp_baseline(c128, seed=7)
    t_int8_128 = time.perf_counter() - t0

    t0 = time.perf_counter()
    tab128 = BitPackedStabilizerTableau(128).apply_circuit(c128)
    rng128 = np.random.default_rng(7)
    bit_bits = np.array([tab128.measure_z(q, rng=rng128) for q in range(128)], dtype=np.uint8)
    t_u64_128 = time.perf_counter() - t0

    # With identical RNG stream and pivot selection order, outcomes match bit-for-bit!
    np.testing.assert_array_equal(bit_bits, ref_bits)
    assert t_u64_128 < t_int8_128, (
        f"Expected uint64 tableau ({t_u64_128 * 1e3:.2f}ms) to beat int8 CHP ({t_int8_128 * 1e3:.2f}ms)"
    )

    # 512q depth-30: fast readouts, multi-shot sampling, and full tableau + measurement
    c512 = _build_random_clifford(512, depth=30, seed=42)
    _ = c512.operations
    obs512 = [oq.PauliString("I" * q + "Z" + "I" * (511 - q)) for q in range(512)]

    t0 = time.perf_counter()
    vals512 = readouts(c512, obs512)
    t_readout_512 = time.perf_counter() - t0
    assert len(vals512) == 512

    opts = ExecutionOptions(seed=123, max_memory_mb=2048)
    t0 = time.perf_counter()
    counts512 = sample_counts(c512, 4096, opts, None)
    t_sample_512 = time.perf_counter() - t0
    assert sum(counts512.values()) == 4096

    t0 = time.perf_counter()
    tab512 = BitPackedStabilizerTableau(512).apply_circuit(c512)
    rng512 = np.random.default_rng(7)
    bits512 = [tab512.measure_z(q, rng=rng512) for q in range(512)]
    t_tab_512 = time.perf_counter() - t0
    assert len(bits512) == 512
    # Generous CI guard: 512q simulation + 4096 shots completes well under 5 seconds.
    assert t_readout_512 < 5.0
    assert t_sample_512 < 5.0
    assert t_tab_512 < 5.0
