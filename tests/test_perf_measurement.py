"""Correctness, equivalence, and performance tests for openqml.sim.measurement."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml import Circuit, Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString, estimate
from openqml.compute.kernel import get_compute_kernel
from openqml.errors import BackendError, NumericalError, ValidationError
from openqml.ir.observables import _dense_word, _pauli_terms
from openqml.sim.measurement import (
    MeasurementGroup,
    MeasurementPlan,
    _statistics,
    diagonal_expectations_from_counts,
    format_bitstring_counts,
    marginal_counts,
    marginal_probabilities,
    measurement_plan,
    pauli_z_expectation_from_counts,
    reverse_bit_order,
    sample_counts_from_probabilities,
    sample_counts_from_statevector,
    sample_outcomes,
)


def _reference_measurement_plan(observables):
    """Straightforward character-by-character QWC grouping reference."""
    if isinstance(observables, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        observables = (observables,)
    else:
        observables = tuple(observables)
    words, width = {}, None
    for index, observable in enumerate(observables):
        for term in _pauli_terms(observable):
            word = _dense_word(term)
            width = len(word)
            coefficients = words.setdefault(word, np.zeros(len(observables)))
            coefficients[index] = float(coefficients[index]) + term.coefficient
    constants = words.pop("I" * width, np.zeros(len(observables)))
    words = {w: c for w, c in words.items() if np.any(c)}
    scale = max((abs(c).max() for c in words.values()), default=1)
    groups = []
    for word in sorted(words, key=lambda w: (-np.abs(words[w] / scale).sum(), w)):
        for group in groups:
            if all(a == "I" or b == "I" or a == b for a, b in zip(group[0], word, strict=True)):
                group[0] = "".join(
                    b if a == "I" else a for a, b in zip(group[0], word, strict=True)
                )
                group[1].append(word)
                break
        else:
            groups.append([word, [word]])
    return MeasurementPlan(
        width,
        len(observables),
        tuple(constants),
        tuple(
            MeasurementGroup(
                basis,
                tuple(paulis),
                tuple(tuple(row) for row in np.stack([words[p] for p in paulis], axis=1)),
            )
            for basis, paulis in groups
        ),
    )


def _reference_statistics(counts, group, width, shots):
    """Per-bitstring Python Welford reference for _statistics."""
    coefficients = np.asarray(group.coefficients)
    _, exponent = np.frexp(np.max(np.abs(coefficients), axis=1))
    coefficients = np.ldexp(coefficients, -exponent[:, None])
    mean = np.zeros(coefficients.shape[0])
    m2 = np.zeros((coefficients.shape[0], coefficients.shape[0]))
    total, origin = 0, None
    kernel = get_compute_kernel()
    for bits, count in counts.items():
        if count == 0:
            continue
        count = int(count)
        signs = np.asarray(
            [
                (-1) ** sum(int(b) for b, p in zip(bits, word, strict=True) if p != "I")
                for word in group.paulis
            ]
        )
        if origin is None:
            origin, total = signs, count
            continue
        delta = kernel.matmul(coefficients, signs - origin) - mean
        combined = total + count
        weight = count / combined
        m2 += (total / shots * weight) * np.outer(delta, delta)
        mean += weight * delta
        total = combined
    with np.errstate(over="ignore"):
        mean = np.ldexp(mean + kernel.matmul(coefficients, origin), exponent)
        covariance = np.ldexp(m2 / (shots - 1), exponent[:, None] + exponent[None, :])
    return mean, covariance


def _reference_marginal_probs(probs: np.ndarray, qubits: list[int], n: int) -> np.ndarray:
    """Explicit 2^n state-loop reference for marginal probabilities."""
    k = len(qubits)
    out = np.zeros(1 << k, dtype=np.float64)
    for idx in range(1 << n):
        m_idx = 0
        for q in qubits:
            bit = (idx >> (n - 1 - q)) & 1
            m_idx = (m_idx << 1) | bit
        out[m_idx] += probs[idx]
    return out


def _reference_reverse_bits(arr: np.ndarray, n: int) -> np.ndarray:
    """Explicit 2^n bit-reversal loop reference."""
    out = np.empty_like(arr)
    for idx in range(1 << n):
        rev = 0
        x = idx
        for _ in range(n):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        out[rev] = arr[idx]
    return out


def _reference_marginal_counts(counts: dict[str, int], qubits: list[int]) -> dict[str, int]:
    """Per-bitstring Python slicing reference for marginal counts."""
    out: dict[str, int] = {}
    for bits, c in counts.items():
        if c == 0:
            continue
        key = "".join(bits[q] for q in qubits)
        out[key] = out.get(key, 0) + c
    return out


def _reference_diagonal_expectations(counts: dict[str, int], paulis: list[str]) -> np.ndarray:
    """Per-bitstring character-loop reference for diagonal Pauli-Z expectations."""
    total = sum(counts.values())
    res = np.zeros(len(paulis), dtype=np.float64)
    for bits, c in counts.items():
        if c == 0:
            continue
        w = c / total
        for i, word in enumerate(paulis):
            parity = sum(int(b) for b, p in zip(bits, word, strict=True) if p != "I") & 1
            res[i] += w * (-1.0 if parity else 1.0)
    return res


def _random_pauli_hamiltonian(nq: int, n_terms: int, seed: int) -> Hamiltonian:
    rng = np.random.default_rng(seed)
    chars = ("X", "Y", "Z")
    terms = []
    seen = set()
    while len(terms) < n_terms:
        p = ["I"] * nq
        w = int(rng.integers(1, min(5, nq) + 1))
        for pos in rng.choice(nq, size=w, replace=False):
            p[int(pos)] = chars[int(rng.integers(0, 3))]
        s = "".join(p)
        if s not in seen:
            seen.add(s)
            terms.append(PauliString(s, float(rng.normal())))
    return Hamiltonian(tuple(terms))


def _random_z_paulis(nq: int, n_paulis: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    paulis = []
    seen = set()
    while len(paulis) < n_paulis:
        p = ["I"] * nq
        w = int(rng.integers(1, min(6, nq) + 1))
        for pos in rng.choice(nq, size=w, replace=False):
            p[int(pos)] = "Z"
        s = "".join(p)
        if s not in seen:
            seen.add(s)
            paulis.append(s)
    return paulis


def _median_ms(fn, runs: int = 5) -> tuple[float, object]:
    times = []
    res = None
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), res


def test_lazy_imports_clean_subprocess():
    """Importing openqml.sim.measurement must not eagerly load heavy ML frameworks."""
    code = (
        "import sys; "
        "import openqml; "
        "import openqml.sim; "
        "import openqml.sim.measurement; "
        "heavy = ('torch', 'triton', 'jax', 'flax', 'optax'); "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("nq,n_terms,n_obs", [(6, 40, 1), (12, 80, 3), (72, 30, 1)])
def test_measurement_plan_matches_reference(nq: int, n_terms: int, n_obs: int):
    obs = tuple(_random_pauli_hamiltonian(nq, n_terms, seed=100 + nq + i) for i in range(n_obs))
    arg = obs[0] if n_obs == 1 else obs
    got = measurement_plan(arg)
    ref = _reference_measurement_plan(arg)
    assert got.num_qubits == ref.num_qubits
    assert got.num_observables == ref.num_observables
    np.testing.assert_allclose(got.constants, ref.constants, atol=1e-15)
    assert len(got.groups) == len(ref.groups)
    for g_got, g_ref in zip(got.groups, ref.groups, strict=True):
        assert g_got.basis == g_ref.basis
        assert g_got.paulis == g_ref.paulis
        np.testing.assert_allclose(g_got.coefficients, g_ref.coefficients, atol=1e-15)


@pytest.mark.parametrize("nq", [6, 12, 18, 40, 72])
def test_statistics_exact_equivalence_across_widths(nq: int):
    rng = np.random.default_rng(200 + nq)
    paulis = _random_z_paulis(nq, 24, seed=300 + nq)
    obs = tuple(
        Hamiltonian(tuple(PauliString(p, float(rng.normal())) for p in paulis))
        for _ in range(3)
    )
    plan = measurement_plan(obs)
    group = plan.groups[0]

    n_unique = 128 if nq >= 10 else 32
    shots = 2048
    bitstrings = []
    seen = set()
    while len(bitstrings) < n_unique:
        bits = "".join("1" if b else "0" for b in rng.integers(0, 2, size=nq))
        if bits not in seen:
            seen.add(bits)
            bitstrings.append(bits)
    raw_c = rng.multinomial(shots - n_unique, np.full(n_unique, 1.0 / n_unique)) + 1
    counts = {b: int(c) for b, c in zip(bitstrings, raw_c, strict=True)}
    # Include a valid zero-count entry to exercise zero skipping
    zero_bits = "0" * nq
    if zero_bits not in counts:
        counts[zero_bits] = 0

    mean_got, cov_got = _statistics(counts, group, nq, shots)
    mean_ref, cov_ref = _reference_statistics(counts, group, nq, shots)
    np.testing.assert_allclose(mean_got, mean_ref, atol=1e-14, rtol=1e-13)
    np.testing.assert_allclose(cov_got, cov_ref, atol=1e-14, rtol=1e-13)


def test_statistics_chunked_merge_and_single_outcome():
    rng = np.random.default_rng(77)
    nq = 14
    paulis = _random_z_paulis(nq, 20, seed=78)
    obs = tuple(
        Hamiltonian(tuple(PauliString(p, float(rng.normal())) for p in paulis))
        for _ in range(2)
    )
    group = measurement_plan(obs).groups[0]

    # Exercise multi-chunk Chan merge (> 512 unique bitstrings)
    n_unique = 1100
    shots = 4096
    outcomes = rng.choice(1 << nq, size=n_unique, replace=False)
    raw_c = rng.multinomial(shots - n_unique, np.full(n_unique, 1.0 / n_unique)) + 1
    counts = {f"{int(k):0{nq}b}": int(c) for k, c in zip(outcomes, raw_c, strict=True)}
    mean_got, cov_got = _statistics(counts, group, nq, shots)
    mean_ref, cov_ref = _reference_statistics(counts, group, nq, shots)
    np.testing.assert_allclose(mean_got, mean_ref, atol=1e-14, rtol=1e-13)
    np.testing.assert_allclose(cov_got, cov_ref, atol=1e-14, rtol=1e-13)

    # Single outcome (zero variance)
    single = {"0" * nq: shots}
    m1, c1 = _statistics(single, group, nq, shots)
    m1_ref, c1_ref = _reference_statistics(single, group, nq, shots)
    np.testing.assert_allclose(m1, m1_ref, atol=1e-14)
    np.testing.assert_allclose(c1, c1_ref, atol=1e-14)


def test_statistics_validation_errors():
    group = measurement_plan(PauliString("ZZ")).groups[0]
    for bad_counts in [
        {123: 10},
        {"0": 10},
        {"02": 10},
        {"0é": 10},
        {"00": 10, "02": 0},
        {"00": True},
        {"00": -1},
    ]:
        with pytest.raises(BackendError, match="invalid canonical"):
            _statistics(bad_counts, group, 2, 10)
    with pytest.raises(BackendError, match="shot allocation"):
        _statistics({"00": 9}, group, 2, 10)


@pytest.mark.parametrize("nq,shots", [(10, 20000), (14, 16384), (18, 8192)])
def test_sampling_determinism_and_distribution(nq: int, shots: int):
    rng = np.random.default_rng(500 + nq)
    raw = rng.exponential(scale=1.0, size=1 << nq)
    probs = raw / raw.sum()

    c1 = sample_counts_from_probabilities(probs, shots, seed=1234)
    c2 = sample_counts_from_probabilities(probs, shots, seed=1234)
    assert c1 == c2
    assert sum(c1.values()) == shots
    assert all(len(k) == nq and v > 0 for k, v in c1.items())

    # Check empirical marginal on qubit 0 matches exact marginal within 5 sigma
    exact_m0 = marginal_probabilities(probs, [0], num_qubits=nq)
    emp_m0 = marginal_counts(c1, [0], num_qubits=nq)
    p0_emp = emp_m0.get("0", 0) / shots
    se = np.sqrt(exact_m0[0] * (1.0 - exact_m0[0]) / shots)
    assert abs(p0_emp - exact_m0[0]) < 5.0 * se + 1e-4


def test_sample_counts_from_statevector_and_edge_cases():
    # 10-qubit GHZ state: only |0...0> and |1...1> have amplitude 1/sqrt(2)
    nq = 10
    state = np.zeros(1 << nq, dtype=np.complex128)
    state[0] = 1.0 / np.sqrt(2.0)
    state[-1] = 1j / np.sqrt(2.0)
    counts = sample_counts_from_statevector(state, 4000, seed=99)
    assert set(counts.keys()) == {"0" * nq, "1" * nq}
    assert sum(counts.values()) == 4000
    assert abs(counts["0" * nq] / 4000.0 - 0.5) < 0.05

    empty_out, empty_cnt = sample_outcomes(np.array([0.5, 0.5]), 0, seed=1)
    assert empty_out.size == 0 and empty_cnt.size == 0
    assert format_bitstring_counts(empty_out, empty_cnt, 1) == {}

    with pytest.raises(ValidationError):
        sample_outcomes(np.array([-0.5, 1.5]), 10)
    with pytest.raises(ValidationError):
        sample_counts_from_probabilities(np.array([0.3, 0.3, 0.4]), 10)


@pytest.mark.parametrize(
    "nq,qubits",
    [(6, [0, 3, 5]), (6, [5, 1, 2]), (10, [9, 0, 4, 2]), (10, list(range(10))), (8, [])],
)
def test_marginal_probabilities_and_bit_reversal_exact(nq: int, qubits: list[int]):
    rng = np.random.default_rng(700 + nq + len(qubits))
    raw = rng.random(1 << nq)
    probs = raw / raw.sum()

    got = marginal_probabilities(probs, qubits, num_qubits=nq)
    ref = _reference_marginal_probs(probs, qubits, nq)
    np.testing.assert_allclose(got, ref, atol=1e-14)

    rev_got = reverse_bit_order(probs, num_qubits=nq)
    rev_ref = _reference_reverse_bits(probs, nq)
    np.testing.assert_allclose(rev_got, rev_ref, atol=1e-15)
    np.testing.assert_allclose(reverse_bit_order(rev_got, num_qubits=nq), probs, atol=1e-15)

    # Complex statevector bit-reversal involution
    psi = rng.normal(size=1 << nq) + 1j * rng.normal(size=1 << nq)
    np.testing.assert_allclose(
        reverse_bit_order(reverse_bit_order(psi, num_qubits=nq), num_qubits=nq), psi, atol=1e-15
    )


@pytest.mark.parametrize("nq,qubits", [(10, [7, 2, 0]), (16, [15, 8, 3, 1]), (70, list(range(65)))])
def test_marginal_counts_exact(nq: int, qubits: list[int]):
    rng = np.random.default_rng(800 + nq)
    counts = {}
    for _ in range(200):
        bits = "".join("1" if b else "0" for b in rng.integers(0, 2, size=nq))
        counts[bits] = counts.get(bits, 0) + int(rng.integers(1, 20))
    got = marginal_counts(counts, qubits, num_qubits=nq)
    ref = _reference_marginal_counts(counts, qubits)
    assert got == ref


@pytest.mark.parametrize("nq", [8, 14, 18, 72])
def test_diagonal_expectations_from_counts_exact(nq: int):
    rng = np.random.default_rng(900 + nq)
    paulis = _random_z_paulis(nq, 30, seed=950 + nq)
    counts = {}
    for _ in range(256):
        bits = "".join("1" if b else "0" for b in rng.integers(0, 2, size=nq))
        counts[bits] = counts.get(bits, 0) + int(rng.integers(1, 25))

    got = diagonal_expectations_from_counts(counts, paulis)
    ref = _reference_diagonal_expectations(counts, paulis)
    np.testing.assert_allclose(got, ref, atol=1e-14)
    assert pauli_z_expectation_from_counts(counts, paulis[0]) == pytest.approx(ref[0], abs=1e-14)

    # Also test integer outcome arrays + integer Z-masks when width <= 64
    if nq <= 64:
        outcomes_int = np.array([int(b, 2) for b in counts], dtype=np.uint64)
        cnts_int = np.array(list(counts.values()), dtype=np.int64)
        z_masks = [
            sum(1 << (nq - 1 - q) for q, ch in enumerate(p) if ch != "I") for p in paulis
        ]
        got_int = diagonal_expectations_from_counts((outcomes_int, cnts_int), z_masks, num_qubits=nq)
        np.testing.assert_allclose(got_int, ref, atol=1e-14)
        got_str_on_int = diagonal_expectations_from_counts(
            (outcomes_int, cnts_int), paulis, num_qubits=nq
        )
        np.testing.assert_allclose(got_str_on_int, ref, atol=1e-14)


def test_end_to_end_estimate_sparse_and_dense():
    circuit = Circuit(4).h(0).cx(0, 1).ry(0.6, 2).cx(2, 3)
    dense_h = Hamiltonian((PauliString("ZZII", 1.2), PauliString("IIZZ", -0.8), PauliString("XXII", 0.5)))
    sparse_h = SparseHamiltonian(
        (
            SparsePauliString(4, {0: "Z", 1: "Z"}, 1.2),
            SparsePauliString(4, {2: "Z", 3: "Z"}, -0.8),
            SparsePauliString(4, {0: "X", 1: "X"}, 0.5),
        )
    )
    r_dense = estimate(circuit, dense_h, shots=4000, seed=42)
    r_sparse = estimate(circuit, sparse_h, shots=4000, seed=42)
    np.testing.assert_allclose(r_dense.values, r_sparse.values, atol=1e-15)
    np.testing.assert_allclose(r_dense.covariance, r_sparse.covariance, atol=1e-15)


def test_perf_benchmarks_10q_to_18q():
    """Verify real wall-clock speedups (median of 5 runs) across 10q-18q workloads."""
    rng = np.random.default_rng(2026)

    # 1. _statistics: 14q, 100 paulis, 4 obs, 2048 unique bitstrings
    nq_s, n_paulis, n_unique, shots = 14, 100, 2048, 16384
    paulis = _random_z_paulis(nq_s, n_paulis, seed=11)
    obs = tuple(
        Hamiltonian(tuple(PauliString(p, float(rng.normal())) for p in paulis))
        for _ in range(4)
    )
    group = measurement_plan(obs).groups[0]
    out_idx = rng.choice(1 << nq_s, size=n_unique, replace=False)
    raw_c = rng.multinomial(shots - n_unique, np.full(n_unique, 1.0 / n_unique)) + 1
    counts = {f"{int(k):0{nq_s}b}": int(c) for k, c in zip(out_idx, raw_c, strict=True)}

    t_ref_stat, (m_ref, c_ref) = _median_ms(
        lambda: _reference_statistics(counts, group, nq_s, shots), runs=3
    )
    t_opt_stat, (m_opt, c_opt) = _median_ms(
        lambda: _statistics(counts, group, nq_s, shots), runs=5
    )
    np.testing.assert_allclose(m_opt, m_ref, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(c_opt, c_ref, atol=1e-13, rtol=1e-12)
    assert t_ref_stat / t_opt_stat > 20.0

    # 2. diagonal_expectations_from_counts: 18q, 64 paulis, 4096 unique outcomes
    nq_d = 18
    paulis_d = _random_z_paulis(nq_d, 64, seed=22)
    out_d = rng.choice(1 << nq_d, size=4096, replace=False)
    cnt_d = rng.integers(1, 10, size=4096)
    counts_d = {f"{int(k):0{nq_d}b}": int(c) for k, c in zip(out_d, cnt_d, strict=True)}

    t_ref_diag, ref_diag = _median_ms(
        lambda: _reference_diagonal_expectations(counts_d, paulis_d), runs=3
    )
    t_opt_diag, opt_diag = _median_ms(
        lambda: diagonal_expectations_from_counts(counts_d, paulis_d), runs=5
    )
    np.testing.assert_allclose(opt_diag, ref_diag, atol=1e-14)
    assert t_ref_diag / t_opt_diag > 20.0

    # 3. marginal_probabilities: 14q -> 4-qubit subset
    probs_14 = rng.exponential(size=1 << 14)
    probs_14 /= probs_14.sum()
    subset = [12, 3, 7, 0]
    t_ref_marg, ref_marg = _median_ms(
        lambda: _reference_marginal_probs(probs_14, subset, 14), runs=3
    )
    t_opt_marg, opt_marg = _median_ms(
        lambda: marginal_probabilities(probs_14, subset, num_qubits=14), runs=5
    )
    np.testing.assert_allclose(opt_marg, ref_marg, atol=1e-14)
    assert t_ref_marg / t_opt_marg > 10.0

    # 4. measurement_plan: 14q, 500 terms
    ham_14 = _random_pauli_hamiltonian(14, 500, seed=33)
    t_ref_plan, _ = _median_ms(lambda: _reference_measurement_plan(ham_14), runs=5)
    t_opt_plan, _ = _median_ms(lambda: measurement_plan(ham_14), runs=5)
    assert t_ref_plan / t_opt_plan > 2.0
