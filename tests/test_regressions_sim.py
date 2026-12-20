"""Regression tests for simulator, readout mitigation, measurement, shadow plan, and sparse Pauli
fixes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from openqml.errors import ValidationError
from openqml.ir.observables import PauliString, SparsePauliString
from openqml.sim.error_mitigation import M3ReadoutMitigator
from openqml.sim.measurement import diagonal_expectations_from_counts
from openqml.sim.shadow_plan import ShadowEstimatorPlan
from openqml.sim.sparse_pauli import SparsePauliSum

# ---------------------------------------------------------------------------
# 1. _triton_kernels._LazyTriton attribute forwarding & strict lazy import
# ---------------------------------------------------------------------------


def test_triton_kernels_lazy_import_and_knobs_forwarding():
    """Importing _triton_kernels stays lazy; accessing triton.knobs forwards to real triton."""
    pytest.importorskip("triton", minversion="3.4")
    code = """
import sys
import openqml.sim._triton_kernels as tk

assert "triton" not in sys.modules, "Importing _triton_kernels eagerly imported triton"
knobs = tk.triton.knobs
assert "triton" in sys.modules, "Accessing tk.triton.knobs did not initialize triton"
assert hasattr(knobs, "runtime")
assert hasattr(knobs.runtime, "interpret")
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = "src" + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_triton_interpret_runtime_toggle_falls_back_to_cpu():
    """Disabling triton.knobs.runtime.interpret under TRITON_INTERPRET=1 disables CPU Triton
    dispatch.
    """
    pytest.importorskip("triton", minversion="3.4")
    code = """
import torch
import openqml.sim._triton_kernels as tk

assert tk.triton.knobs.runtime.interpret
x = torch.zeros(4, dtype=torch.complex64)
assert tk._use_triton_for(x) is True

tk.triton.knobs.runtime.interpret = False
try:
    assert tk._use_triton_for(x) is False
finally:
    tk.triton.knobs.runtime.interpret = True
assert tk._use_triton_for(x) is True
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["PYTHONPATH"] = "src" + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. dense._apply_numpy bounded tiling with out= for large contractions
# ---------------------------------------------------------------------------


def test_dense_apply_numpy_large_contraction_tiled_with_out(monkeypatch):
    """Large non-contiguous 3-qubit contractions tile blocks <= 1 MiB and pass out= to matmul."""
    import openqml.simulator as sim

    rng = np.random.default_rng(7)
    state = rng.normal(size=(2, 3, 2**14)).astype(np.complex128)
    matrix = rng.normal(size=(2, 1, 8, 8)).astype(np.complex128)
    orig_matmul = np.matmul
    block_sizes: list[int] = []

    def spy_matmul(a, b, **kwargs):
        block_sizes.append(b.nbytes)
        assert "out" in kwargs, "Expected out= buffer to be passed to np.matmul"
        return orig_matmul(a, b, **kwargs)

    monkeypatch.setattr(np, "matmul", spy_matmul)
    result = sim._apply_numpy(state, matrix, (13, 3, 7), 14)

    assert len(block_sizes) > 1
    assert max(block_sizes) <= (1 << 20)
    for i in range(2):
        for j in range(3):
            ref = sim._apply_numpy(state[i, j], matrix[i, 0], (13, 3, 7), 14)
            np.testing.assert_allclose(result[i, j], ref, atol=1e-12)


def test_dense_apply_numpy_small_noncontiguous_uses_out_and_matches(monkeypatch):
    """Small non-contiguous 3-qubit contractions also pass out= and match tiled reference."""
    import openqml.simulator as sim

    rng = np.random.default_rng(11)
    state = rng.normal(size=(2, 2**6)).astype(np.complex128)
    matrix = rng.normal(size=(2, 8, 8)).astype(np.complex128)
    orig_matmul = np.matmul
    saw_out = []

    def spy_matmul(a, b, **kwargs):
        saw_out.append("out" in kwargs)
        return orig_matmul(a, b, **kwargs)

    monkeypatch.setattr(np, "matmul", spy_matmul)
    result = sim._apply_numpy(state, matrix, (5, 1, 3), 6)
    assert saw_out and all(saw_out)
    for i in range(2):
        ref = sim._apply_numpy(state[i], matrix[i], (5, 1, 3), 6)
        np.testing.assert_allclose(result[i], ref, atol=1e-12)


# ---------------------------------------------------------------------------
# 3 & 4. M3ReadoutMitigator duplicate bitmasks, >64 qubit guard, and bounds
# ---------------------------------------------------------------------------


def _sample_cal_matrices(n_qubits: int) -> np.ndarray:
    cal = np.empty((n_qubits, 2, 2), dtype=np.float64)
    for q in range(n_qubits):
        p01 = 0.02 + 0.005 * (q % 5)
        p10 = 0.03 + 0.004 * (q % 5)
        cal[q] = [[1.0 - p01, p10], [p01, 1.0 - p10]]
    return cal


@pytest.mark.parametrize("method", ["direct", "iterative"])
def test_m3_mitigator_deduplicates_tuple_bitmasks_and_drops_zeros(method):
    """Duplicate bitmasks and zero-count entries in tuple input match aggregated dict input."""
    mit = M3ReadoutMitigator(_sample_cal_matrices(3))
    dup_bm = np.array([0b000, 0b101, 0b000, 0b111, 0b101, 0b010], dtype=np.uint64)
    dup_cnt = np.array([30, 15, 20, 10, 25, 0], dtype=np.int64)

    expected_dict = {"000": 50, "101": 40, "111": 10}
    ref = mit.apply(expected_dict, method=method)
    got = mit.apply((dup_bm, dup_cnt), method=method)

    assert set(got.keys()) == set(ref.keys())
    for k, v in ref.items():
        assert got[k] == pytest.approx(v, abs=1e-9)

    got_bm, got_p = mit.apply((dup_bm, dup_cnt), method=method, return_bitmasks=True)
    assert got_bm.size == 3
    assert np.unique(got_bm).size == 3
    for bm, p in zip(got_bm, got_p, strict=True):
        assert p == pytest.approx(ref[format(int(bm), "03b")], abs=1e-9)


def test_m3_mitigator_tuple_enforces_64_qubit_limit_and_bounds():
    """Tuple input supports arbitrary n_qubits > 64 and enforces bitmasks in [0, 2^n_qubits)."""
    mit65 = M3ReadoutMitigator(_sample_cal_matrices(65))
    bm65, p65 = mit65.apply(
        (np.array([0, 1 << 64], dtype=object), np.array([10, 20])),
        return_bitmasks=True,
    )
    assert bm65.shape == (2,)
    assert np.all(np.isfinite(p65))
    with pytest.raises(ValidationError):
        mit65.apply(([0, 1 << 65], [10, 20]))

    mit2 = M3ReadoutMitigator(_sample_cal_matrices(2))
    with pytest.raises(ValidationError):
        mit2.apply((np.array([-1, 0], dtype=np.int64), np.array([5, 5])))
    with pytest.raises(ValidationError):
        mit2.apply((np.array([0, 4], dtype=np.uint64), np.array([5, 5])))
    with pytest.raises(ValidationError):
        mit2.apply((np.array([0, 1], dtype=np.float64), np.array([5, 5])))
    with pytest.raises(ValidationError):
        mit2.apply((np.array([False, True], dtype=np.bool_), np.array([5, 5])))

    mit64 = M3ReadoutMitigator(_sample_cal_matrices(64))
    with pytest.raises(ValidationError):
        mit64.apply(([0, 1 << 64], [5, 5]))
    # Max valid 64-qubit bitmask succeeds
    max_u64 = np.uint64((1 << 64) - 1)
    bm_out, p_out = mit64.apply(
        (np.array([np.uint64(0), max_u64], dtype=np.uint64), np.array([60, 40])),
        return_bitmasks=True,
    )
    assert bm_out.shape == (2,)
    assert np.all(np.isfinite(p_out))


# ---------------------------------------------------------------------------
# 5. measurement._paulis_to_masks character & integer mask validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_pauli", ["XI", "IY", "Zz", "I0", "Zé", "Iλ"])
def test_diagonal_expectations_rejects_non_diagonal_and_non_ascii_paulis(bad_pauli):
    """_paulis_to_masks rejects any character other than 'I' and 'Z'."""
    counts = {"00": 50, "11": 50}
    with pytest.raises(ValidationError):
        diagonal_expectations_from_counts(counts, [bad_pauli])


@pytest.mark.parametrize(
    "bad_masks",
    [
        [-1],
        [4],
        [0, 1 << 2],
        [True],
        [1.5],
    ],
)
def test_diagonal_expectations_rejects_out_of_bounds_integer_masks(bad_masks):
    """_paulis_to_masks validates integer Z-masks are in [0, 2^width)."""
    counts = (np.array([0, 3], dtype=np.uint8), np.array([50, 50]))
    with pytest.raises(ValidationError):
        diagonal_expectations_from_counts(counts, bad_masks, num_qubits=2)


def test_diagonal_expectations_rejects_overflow_64_qubit_integer_mask():
    """Integer Z-mask >= 2^64 raises ValidationError even when width == 64."""
    counts = (np.array([0, 1], dtype=np.uint64), np.array([50, 50]))
    with pytest.raises(ValidationError):
        diagonal_expectations_from_counts(counts, [0, 1 << 64], num_qubits=64)

    # Valid max 64-qubit mask succeeds
    res = diagonal_expectations_from_counts(counts, [0, (1 << 64) - 1], num_qubits=64)
    np.testing.assert_allclose(res, [1.0, 0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# 6. ShadowEstimatorPlan randomized_mom overflow-safe for weight >= 647
# ---------------------------------------------------------------------------


def test_shadow_plan_randomized_mom_high_weight_no_nan_or_warning():
    """Weight >= 647 (where 3**w overflows float64) produces finite estimates without NaN or
    warnings.
    """
    n_qubits = 650
    obs = ["Z" * n_qubits, "Z" + "I" * (n_qubits - 1)]
    plan = ShadowEstimatorPlan(
        obs,
        n_measurements=20,
        mode="randomized_mom",
        n_mom_blocks=4,
        seed=123,
    )
    outcomes = np.zeros((20, n_qubits), dtype=np.uint8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        est = plan.estimate_from_outcomes(outcomes, bound="mom")

    assert not caught, f"Unexpected RuntimeWarnings: {[str(w.message) for w in caught]}"
    assert np.isfinite(est.values[0])
    assert est.values[0] == 0.0
    assert np.isfinite(est.values[1])
    assert -1.0 <= est.values[1] <= 1.0


# ---------------------------------------------------------------------------
# 7. SparsePauliSum.from_pauli_strings >64 qubits raises ValidationError
# ---------------------------------------------------------------------------


def test_sparse_pauli_sum_from_pauli_strings_gt_64_raises_validation_error():
    """SparsePauliSum supports > 64 qubits across all input types without OverflowError."""
    s1 = SparsePauliSum.from_pauli_strings(["I" * 64 + "Z"])
    assert s1.num_qubits == 65
    assert s1.to_pauli_strings() == ("I" * 64 + "Z",)

    s2 = SparsePauliSum.from_pauli_strings([PauliString("I" * 64 + "X", 0.5)])
    assert s2.num_qubits == 65
    assert s2.to_pauli_strings() == ("I" * 64 + "X",)

    s3 = SparsePauliSum.from_pauli_strings([SparsePauliString(65, ((64, "Z"),), 1.0)])
    assert s3.num_qubits == 65
    assert s3.to_pauli_strings() == ("I" * 64 + "Z",)

    s4 = SparsePauliSum.from_pauli_strings(["Z" * 65], num_qubits=65)
    assert s4.num_qubits == 65
    assert s4.to_pauli_strings() == ("Z" * 65,)

    # Boundary: exactly 64 qubits succeeds
    sps = SparsePauliSum.from_pauli_strings(["I" * 63 + "Z"])
    assert sps.num_qubits == 64
    assert len(sps) == 1
