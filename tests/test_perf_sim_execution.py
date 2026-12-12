"""Correctness and performance tests for openqml.sim.execution."""

import statistics
import subprocess
import sys
import time

import numpy as np
import pytest

import openqml as oq
from openqml.errors import ValidationError
from openqml.sim.dense import _expectation_from_state, _TensorOps, expectations
from openqml.sim.execution import (
    CircuitAnalysis,
    ExpectationPlan,
    _components,
    _components_fast,
    _indexed_backward_cone,
    analyze_circuit,
    evaluate_pauli_expectations,
    sample_statevector,
    state_probabilities,
)
from openqml.sim.readout import _causal_cone


def _make_vqe_circuit(num_qubits: int, num_layers: int, *, ring: bool = True):
    c = oq.Circuit(num_qubits)
    idx = 0
    for _ in range(num_layers):
        for q in range(num_qubits):
            c = c.ry(oq.Parameter(f"t{idx}"), q)
            idx += 1
            c = c.rz(oq.Parameter(f"t{idx}"), q)
            idx += 1
        for q in range(num_qubits - 1):
            c = c.cx(q, q + 1)
        if ring and num_qubits > 2:
            c = c.cx(num_qubits - 1, 0)
    return c, idx


def _make_vqe_hamiltonian(num_qubits: int, num_terms: int, *, seed: int = 42):
    rng = np.random.default_rng(seed)
    paulis = ("I", "X", "Y", "Z")
    terms = []
    seen = set()
    for q in range(num_qubits):
        s = "I" * q + "Z" + "I" * (num_qubits - 1 - q)
        terms.append(oq.PauliString(s, float(rng.uniform(-1.0, 1.0))))
        seen.add(s)
    for q in range(num_qubits - 1):
        s = "I" * q + "ZZ" + "I" * (num_qubits - 2 - q)
        terms.append(oq.PauliString(s, float(rng.uniform(-1.0, 1.0))))
        seen.add(s)
    while len(terms) < num_terms:
        k = int(rng.integers(2, min(5, num_qubits + 1)))
        qs = rng.choice(num_qubits, size=k, replace=False)
        chars = ["I"] * num_qubits
        for q in qs:
            chars[q] = paulis[int(rng.integers(1, 4))]
        s = "".join(chars)
        if s not in seen:
            seen.add(s)
            terms.append(oq.PauliString(s, float(rng.uniform(-1.0, 1.0))))
    return [oq.Hamiltonian(tuple(terms))], tuple(terms)


def _median_ms(fn, *, repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def test_strict_lazy_imports_subprocess():
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.sim\n"
        "import openqml.sim.execution\n"
        "forbidden = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]\n"
        "assert not forbidden, f'Eagerly imported: {forbidden}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_analyze_circuit_single_pass_metadata():
    clifford_c = oq.Circuit(3).h(0).s(1).cx(0, 1).barrier(0, 1, 2).cz(1, 2)
    info = analyze_circuit(clifford_c)
    assert isinstance(info, CircuitAnalysis)
    assert info.num_qubits == 3
    assert info.num_operations == 5
    assert info.num_barriers == 1
    assert info.num_two_qubit_gates == 2
    assert info.is_clifford is True
    assert info.has_entanglement is True
    assert info.has_noise is False
    assert info.has_measurement is False
    assert info.is_parameterized is False
    assert info.first_opaque_multiq is None
    assert info.active_wire_count == 3
    assert info.wire_positions == ((0, 2), (1, 2, 4), (4,))

    noisy_c = (
        oq.Circuit(3)
        .ry(oq.Parameter("theta"), 0)
        .unitary(np.eye(4), 0, 1)
        .depolarizing(0.05, 1)
        .measure(2, 0)
    )
    noisy_info = analyze_circuit(noisy_c)
    assert noisy_info.is_clifford is False
    assert noisy_info.is_parameterized is True
    assert noisy_info.has_noise is True
    assert noisy_info.has_measurement is True
    assert noisy_info.has_entanglement is True
    assert noisy_info.first_opaque_multiq == 1


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_indexed_backward_cone_and_components_match_reference(seed):
    rng = np.random.default_rng(seed)
    n = 10
    c = oq.Circuit(n)
    for step in range(45):
        kind = int(rng.integers(0, 4))
        if kind == 0:
            q = int(rng.integers(0, n))
            c = c.ry(float(rng.uniform(-1, 1)), q)
        elif kind == 1:
            q0, q1 = rng.choice(n, size=2, replace=False)
            c = c.cx(int(q0), int(q1))
        elif kind == 2:
            c = c.barrier(*range(n))
        else:
            q = int(rng.integers(0, n))
            c = c.h(q)

    analysis = analyze_circuit(c)
    for _ in range(15):
        k = int(rng.integers(1, 5))
        live = tuple(int(q) for q in rng.choice(n, size=k, replace=False))
        support_mask = 0
        for q in live:
            support_mask |= 1 << q

        ref_indices, _ = _causal_cone(c, live)
        got_indices = _indexed_backward_cone(analysis, support_mask)
        assert got_indices == ref_indices

        ref_parent, ref_components = _components(c, ref_indices)
        got_mask, got_components = _components_fast(analysis.op_qubits, got_indices, n)
        assert got_components == ref_components
        for q in range(n):
            assert bool(got_mask & (1 << q)) == (q in ref_parent)


def test_vqe_shared_state_union_equivalence_scalar_and_batched():
    c, n_params = _make_vqe_circuit(10, 3, ring=True)
    h, _ = _make_vqe_hamiltonian(10, 120, seed=19)
    plan = ExpectationPlan(c, h)

    scalar_bindings = {f"t{i}": float(0.13 * (i % 9) - 0.4) for i in range(n_params)}
    actual = plan.evaluate(scalar_bindings)
    expected = expectations(c, h, scalar_bindings)
    assert np.allclose(actual, expected, atol=1e-13, rtol=1e-13)

    batch_bindings = {
        f"t{i}": np.linspace(-0.5, 0.7, 6).reshape(2, 3) + 0.02 * (i % 7)
        for i in range(n_params)
    }
    actual_b = plan.evaluate(batch_bindings)
    expected_b = expectations(c, h, batch_bindings)
    assert actual_b.shape == expected_b.shape == (2, 3, 1)
    assert np.allclose(actual_b, expected_b, atol=1e-13, rtol=1e-13)


def test_product_components_and_mixed_engines_exact_equivalence():
    c = oq.Circuit(8)
    params = {}
    for blk in range(2):
        base = blk * 4
        for layer in range(2):
            for q in range(4):
                name = f"p_{blk}_{layer}_{q}"
                c = c.ry(oq.Parameter(name), base + q)
                params[name] = float(0.2 + 0.07 * (blk * 8 + layer * 4 + q))
            for q in range(3):
                c = c.cx(base + q, base + q + 1)
    # Cross-block observables force nonlinear products of independent components
    obs = [
        oq.PauliString("ZIIIZIII"),
        oq.PauliString("XXIIYYII"),
        oq.Hamiltonian(
            (
                oq.PauliString("ZZIIZZII", 0.75),
                oq.PauliString("XYIIYXII", -0.4),
                oq.PauliString("IIIIIIII", 1.25),
            )
        ),
    ]
    plan = ExpectationPlan(c, obs, max_terms=4)
    got = plan.evaluate(params)
    ref = expectations(c, obs, params)
    assert np.allclose(got, ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("num_qubits", [4, 8, 14])
def test_evaluate_pauli_expectations_matches_reference_dense(num_qubits):
    rng = np.random.default_rng(100 + num_qubits)
    dim = 1 << num_qubits
    psi = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    psi /= np.linalg.norm(psi)

    # Include identity, diagonal Z-strings, and shared-flip X/Y/Z strings (even & odd Y counts)
    pauli_strs = [
        "I" * num_qubits,
        "Z" + "I" * (num_qubits - 1),
        "Z" * num_qubits,
        "X" + "I" * (num_qubits - 1),
        "Y" + "I" * (num_qubits - 1),
        "XX" + "I" * (num_qubits - 2),
        "XY" + "I" * (num_qubits - 2),
        "YX" + "I" * (num_qubits - 2),
        "YY" + "I" * (num_qubits - 2),
        "XXZ" + "I" * (num_qubits - 3),
        "YYZ" + "I" * (num_qubits - 3),
        "XYZ" + "I" * (num_qubits - 3),
    ]
    obs = [oq.PauliString(s, float(rng.uniform(-1.5, 1.5))) for s in pauli_strs]
    ham = oq.Hamiltonian(tuple(obs))
    all_obs = [*obs, ham]

    ops_np = _TensorOps("numpy")
    ref = np.array([_expectation_from_state(psi, ob, num_qubits, ops_np) for ob in all_obs])
    got = evaluate_pauli_expectations(psi, all_obs, num_qubits)
    assert got.shape == ref.shape
    assert np.allclose(got, ref, atol=1e-13, rtol=1e-13)


def test_evaluate_pauli_expectations_batched_and_empty():
    rng = np.random.default_rng(55)
    states = rng.standard_normal((2, 3, 16)) + 1j * rng.standard_normal((2, 3, 16))
    states /= np.linalg.norm(states, axis=-1, keepdims=True)
    obs = [oq.PauliString("ZZII"), oq.PauliString("XXYY"), oq.PauliString("IXYZ")]
    ops_np = _TensorOps("numpy")
    ref = np.stack([_expectation_from_state(states, ob, 4, ops_np) for ob in obs], axis=-1)
    got = evaluate_pauli_expectations(states, obs, 4)
    assert got.shape == (2, 3, 3)
    assert np.allclose(got, ref, atol=1e-13, rtol=1e-13)

    empty = np.empty((0, 16), dtype=np.complex128)
    got_empty = evaluate_pauli_expectations(empty, obs, 4)
    assert got_empty.shape == (0, 3)


def test_state_probabilities_and_sample_statevector():
    rng = np.random.default_rng(77)
    psi = rng.standard_normal(16) + 1j * rng.standard_normal(16)
    psi /= np.linalg.norm(psi)

    probs = state_probabilities(psi)
    expected_probs = np.abs(psi) ** 2
    assert np.allclose(probs, expected_probs, atol=1e-15, rtol=1e-15)

    unnorm_probs = state_probabilities(psi * 2.5, normalize=True)
    assert np.allclose(unnorm_probs, expected_probs, atol=1e-15, rtol=1e-15)

    # Seeded determinism for both multinomial (high shots) and inverse-CDF (low shots) paths
    c1 = sample_statevector(psi, 50_000, seed=1234)
    c2 = sample_statevector(psi, 50_000, seed=1234)
    assert c1 == c2
    assert sum(c1.values()) == 50_000

    # Empirical frequencies agree with Born probabilities within 5 sigma
    for idx, p in enumerate(expected_probs):
        key = format(idx, "04b")
        emp = c1.get(key, 0) / 50_000.0
        sigma = np.sqrt(max(p * (1.0 - p), 1e-9) / 50_000.0)
        assert abs(emp - p) <= 5.0 * sigma + 1e-4

    # Low-shot inverse-CDF path and raw integer sample output
    low1 = sample_statevector(psi, 2, seed=99)
    low2 = sample_statevector(psi, 2, seed=99)
    assert low1 == low2
    assert sum(low1.values()) == 2

    raw1 = sample_statevector(psi, 128, seed=7, return_counts=False)
    raw2 = sample_statevector(psi, 128, seed=7, return_counts=False)
    assert np.array_equal(raw1, raw2)
    assert raw1.shape == (128,)

    with pytest.raises(ValidationError):
        sample_statevector(np.zeros(3, dtype=np.complex128), 10)
    with pytest.raises(ValidationError):
        sample_statevector(np.zeros(4, dtype=np.complex128), 10)


def test_perf_benchmarks_multi_observable_and_sampling():
    # Multi-observable 10-qubit VQE evaluation
    c10, n10 = _make_vqe_circuit(10, 3, ring=True)
    h10, terms10 = _make_vqe_hamiltonian(10, 150, seed=42)
    b10 = {f"t{i}": float(0.1 * (i % 7) + 0.05) for i in range(n10)}
    plan10 = ExpectationPlan(c10, h10)
    ref10 = expectations(c10, h10, b10)
    got10 = plan10.evaluate(b10)
    assert np.allclose(got10, ref10, atol=1e-13, rtol=1e-13)
    eval_ms = _median_ms(lambda: plan10.evaluate(b10), repeats=5, warmup=1)
    assert eval_ms < 50.0

    # Shared-state 12-qubit 200-Pauli readout speedup vs per-observable loop
    rng = np.random.default_rng(123)
    psi12 = rng.standard_normal(1 << 12) + 1j * rng.standard_normal(1 << 12)
    psi12 /= np.linalg.norm(psi12)
    _, terms12 = _make_vqe_hamiltonian(12, 200, seed=42)
    ops_np = _TensorOps("numpy")
    baseline_readout_ms = _median_ms(
        lambda: np.array([_expectation_from_state(psi12, p, 12, ops_np) for p in terms12]),
        repeats=3,
        warmup=1,
    )
    fast_readout_ms = _median_ms(
        lambda: evaluate_pauli_expectations(psi12, terms12, 12),
        repeats=5,
        warmup=1,
    )
    assert fast_readout_ms < baseline_readout_ms

    # Vectorized 100k shot sampling speedup vs naive abs**2 + rng.choice
    def naive_sample():
        p = np.abs(psi12) ** 2
        p = p / np.sum(p)
        r = np.random.default_rng(0)
        idx = r.choice(len(p), size=100_000, p=p)
        u, cnt = np.unique(idx, return_counts=True)
        return {format(int(k), "012b"): int(v) for k, v in zip(u, cnt)}

    baseline_sample_ms = _median_ms(naive_sample, repeats=3, warmup=1)
    fast_sample_ms = _median_ms(
        lambda: sample_statevector(psi12, 100_000, seed=0),
        repeats=5,
        warmup=1,
    )
    assert fast_sample_ms < baseline_sample_ms
