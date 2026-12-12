"""Correctness and performance tests for ADAPT-QNN operator pool screening and optimization."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.ir.observables import PauliString
from openqml.qml.adapt import (
    AdaptQNNBuilder,
    AdaptQNNConfig,
    OperatorPool,
    PoolOperator,
    _apply_pool_exp,
    _expm_hermitian,
    _pauli_to_matrix,
)
from openqml.sim.dense import statevector


def _build_tfim_hamiltonian(n_qubits: int, j: float = 1.0, h: float = 0.7) -> np.ndarray:
    identity = np.eye(2, dtype=np.complex128)
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    pauli_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    dim = 1 << n_qubits
    ham = np.zeros((dim, dim), dtype=np.complex128)
    for q in range(n_qubits - 1):
        term = np.array([[1.0]], dtype=np.complex128)
        for k in range(n_qubits):
            term = np.kron(term, pauli_z if k in (q, q + 1) else identity)
        ham -= j * term
    for q in range(n_qubits):
        term = np.array([[1.0]], dtype=np.complex128)
        for k in range(n_qubits):
            term = np.kron(term, pauli_x if k == q else identity)
        ham -= h * term
    return ham


def _random_hermitian(dim: int, rng: np.random.Generator) -> np.ndarray:
    mat = rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim))
    return 0.5 * (mat + mat.conj().T)


def _random_state(dim: int, rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
    return vec / np.linalg.norm(vec)


def _naive_screen_grads(
    operators: tuple[PoolOperator, ...], psi: np.ndarray, h_eff: np.ndarray
) -> np.ndarray:
    chi = h_eff @ psi
    grads = np.empty(len(operators), dtype=np.float64)
    for idx, op in enumerate(operators):
        val = float(2.0 * np.imag(np.vdot(chi, op.matrix @ psi)))
        grads[idx] = 0.0 if abs(val) < 1e-14 else val
    return grads


def test_adapt_strict_lazy_imports() -> None:
    """Importing openqml, openqml.qml, and openqml.qml.adapt must not eagerly import heavy ML stacks."""
    code = (
        "import sys\n"
        "import openqml\n"
        "import openqml.qml\n"
        "import openqml.qml.adapt\n"
        "forbidden = ('torch', 'triton', 'jax', 'flax', 'optax')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Unexpectedly imported: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pauli_local_lazy_matrix_materialization() -> None:
    """pauli_local avoids eager dense matrix allocation until op.matrix is explicitly accessed."""
    pool = OperatorPool.pauli_local(6, max_weight=2)
    assert len(pool) == 153
    for op in pool.operators:
        assert object.__getattribute__(op, "matrix") is None

    psi = np.zeros(64, dtype=np.complex128)
    psi[0] = 1.0
    ham = _build_tfim_hamiltonian(6)
    builder = AdaptQNNBuilder(
        pool,
        AdaptQNNConfig(max_depth=2, reopt_steps=5, track_dla_telemetry=False),
    )
    builder.screen_pool(psi, ham)
    builder.fit(psi, lambda s: (float(np.real(np.vdot(s, ham @ s))), ham))

    # Matrices remain unmaterialized after screening and fitting
    for op in pool.operators:
        assert object.__getattribute__(op, "matrix") is None

    # Explicit access materializes the exact dense Pauli matrix
    sample = pool.operators[0]
    mat = sample.matrix
    assert mat.shape == (64, 64)
    assert np.allclose(mat, _pauli_to_matrix(sample.name), atol=1e-14)


def test_screen_pool_exact_equivalence_pauli_matrix_and_mixed() -> None:
    """Commutator gradient screening matches reference < 1e-12 across Pauli, dense, and mixed pools."""
    rng = np.random.default_rng(1234)
    n_qubits = 4
    dim = 1 << n_qubits
    psi = _random_state(dim, rng)
    ham = _random_hermitian(dim, rng)

    # 1. Full 3-local Pauli pool (174 operators)
    pool_pauli = OperatorPool.pauli_local(n_qubits, max_weight=3)
    builder_pauli = AdaptQNNBuilder(pool_pauli)
    chosen, grads = builder_pauli.screen_pool(psi, ham)
    ref_grads = _naive_screen_grads(pool_pauli.operators, psi, ham)
    assert np.max(np.abs(grads - ref_grads)) < 1e-12
    assert chosen.name == pool_pauli.operators[int(np.argmax(np.abs(ref_grads)))].name

    # Exclusion filtering
    chosen_excl, grads_excl = builder_pauli.screen_pool(psi, ham, exclude_names=(chosen.name,))
    assert np.max(np.abs(grads_excl - ref_grads)) < 1e-12
    assert chosen_excl.name != chosen.name

    # 2. Signed PauliStrings (positive and negative coefficients)
    signed_ops = [
        PoolOperator("-XYZ", -_pauli_to_matrix("XYZI"), 3, PauliString("XYZI", -2.0)),
        PoolOperator("+ZXY", _pauli_to_matrix("ZXYI"), 3, PauliString("ZXYI", 3.5)),
        PoolOperator("-YYXX", -_pauli_to_matrix("YYXX"), 4, PauliString("YYXX", -0.5)),
        PoolOperator("+IIII_Z", _pauli_to_matrix("IIIZ"), 1, PauliString("IIIZ", 1.0)),
    ]
    pool_signed = OperatorPool(signed_ops)
    _, grads_signed = AdaptQNNBuilder(pool_signed).screen_pool(psi, ham)
    ref_signed = _naive_screen_grads(pool_signed.operators, psi, ham)
    assert np.max(np.abs(grads_signed - ref_signed)) < 1e-12

    # 3. Non-Pauli arbitrary Hermitian matrix pool
    dense_ops = [PoolOperator(f"H{i}", _random_hermitian(dim, rng), weight=2) for i in range(12)]
    pool_dense = OperatorPool(dense_ops)
    _, grads_dense = AdaptQNNBuilder(pool_dense).screen_pool(psi, ham)
    ref_dense = _naive_screen_grads(pool_dense.operators, psi, ham)
    assert np.max(np.abs(grads_dense - ref_dense)) < 1e-12

    # 4. Mixed Pauli + non-Pauli pool
    pool_mixed = OperatorPool(list(signed_ops[:2]) + dense_ops[:4])
    _, grads_mixed = AdaptQNNBuilder(pool_mixed).screen_pool(psi, ham)
    ref_mixed = _naive_screen_grads(pool_mixed.operators, psi, ham)
    assert np.max(np.abs(grads_mixed - ref_mixed)) < 1e-12


def test_apply_pool_exp_exact_equivalence() -> None:
    """Matrix-free Pauli rotations and cached eigendecomp match dense _expm_hermitian (< 1e-13)."""
    rng = np.random.default_rng(77)
    n_qubits = 4
    dim = 1 << n_qubits
    psi = _random_state(dim, rng)

    pauli_ops = [
        PoolOperator("XIZI", _pauli_to_matrix("XIZI"), 2, PauliString("XIZI", 1.0)),
        PoolOperator("-YXYI", -_pauli_to_matrix("YXYI"), 3, PauliString("YXYI", -1.5)),
        PoolOperator("ZZZZ", _pauli_to_matrix("ZZZZ"), 4, PauliString("ZZZZ", 1.0)),
    ]
    dense_op = PoolOperator("H_custom", _random_hermitian(dim, rng), weight=2, pauli_string=None)
    pool = OperatorPool(pauli_ops + [dense_op])

    for op in pool.operators:
        for angle in (0.0, 0.37, -1.23, np.pi / 4.0):
            got = _apply_pool_exp(op, angle, psi)
            expected = _expm_hermitian(op.matrix, angle) @ psi
            assert np.max(np.abs(got - expected)) < 1e-13
            assert np.isclose(np.linalg.norm(got), 1.0, atol=1e-13)


@pytest.mark.parametrize("use_natural_gradient", [False, True])
def test_fit_pauli_vs_dense_matrix_exact_equivalence(use_natural_gradient: bool) -> None:
    """Full ADAPT-QNN fit (standard and QNG) matches dense matrix-only execution to < 1e-12."""
    n_qubits = 4
    ham = _build_tfim_hamiltonian(n_qubits, j=1.0, h=0.75)
    psi0 = np.zeros(1 << n_qubits, dtype=np.complex128)
    psi0[0] = 1.0

    pool_pauli = OperatorPool.pauli_local(n_qubits, max_weight=2)
    pool_dense = OperatorPool(
        [
            PoolOperator(op.name, _pauli_to_matrix(op.name), op.weight, pauli_string=None)
            for op in pool_pauli.operators
        ]
    )

    cfg = AdaptQNNConfig(
        max_depth=4,
        grad_tol=1e-6,
        grad_norm_tol=1e-6,
        reopt_steps=18,
        reopt_lr=0.18,
        use_natural_gradient=use_natural_gradient,
        qng_damping=1e-2,
        track_dla_telemetry=False,
    )
    b_pauli = AdaptQNNBuilder(pool_pauli, cfg)
    b_dense = AdaptQNNBuilder(pool_dense, cfg)

    def loss_fn(state: np.ndarray) -> tuple[float, np.ndarray]:
        return float(np.real(np.vdot(state, ham @ state))), ham

    hist_pauli = b_pauli.fit(psi0, loss_fn)
    hist_dense = b_dense.fit(psi0, loss_fn)

    assert len(hist_pauli) == len(hist_dense) == 4
    for tp, td in zip(hist_pauli, hist_dense, strict=True):
        assert tp.selected_operator == td.selected_operator
        assert np.isclose(tp.max_grad, td.max_grad, atol=1e-12)
        assert np.isclose(tp.pool_grad_norm, td.pool_grad_norm, atol=1e-12)
        assert np.isclose(tp.loss_before, td.loss_before, atol=1e-12)
        assert np.isclose(tp.loss_after, td.loss_after, atol=1e-12)

    assert np.allclose(b_pauli.parameters, b_dense.parameters, atol=1e-12)

    sv_pauli = b_pauli.statevector(psi0)
    sv_dense = b_dense.statevector(psi0)
    assert np.allclose(sv_pauli, sv_dense, atol=1e-12)
    assert np.isclose(np.linalg.norm(sv_pauli), 1.0, atol=1e-13)

    # Verify exported OpenQML circuit parity
    circ = b_pauli.export_circuit(bind_parameters=True)
    sv_circ = np.asarray(statevector(circ), dtype=np.complex128)
    assert np.allclose(sv_circ, sv_pauli, atol=1e-12)


def test_reopt_zero_steps_and_max_depth_zero() -> None:
    """Edge cases reopt_steps=0 and max_depth=0 behave cleanly."""
    ham = _build_tfim_hamiltonian(2)
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    pool = OperatorPool.pauli_local(2, max_weight=2)

    b0 = AdaptQNNBuilder(pool, AdaptQNNConfig(max_depth=0, track_dla_telemetry=False))
    assert b0.fit(psi0, lambda s: (float(np.real(np.vdot(s, ham @ s))), ham)) == []

    b_no_reopt = AdaptQNNBuilder(
        pool,
        AdaptQNNConfig(max_depth=2, reopt_steps=0, track_dla_telemetry=False),
    )
    hist = b_no_reopt.fit(psi0, lambda s: (float(np.real(np.vdot(s, ham @ s))), ham))
    assert len(hist) == 2
    assert np.allclose(b_no_reopt.parameters, 0.0)


def test_benchmark_multi_qubit_pool_screening_and_fit() -> None:
    """Multi-qubit ADAPT-QNN pool construction, screening, and fit run fast and converge."""
    n_qubits = 7
    ham = _build_tfim_hamiltonian(n_qubits, j=1.0, h=0.7)
    psi0 = np.zeros(1 << n_qubits, dtype=np.complex128)
    psi0[0] = 1.0

    t0 = time.perf_counter()
    pool = OperatorPool.pauli_local(n_qubits, max_weight=2)
    t_pool = time.perf_counter() - t0

    builder = AdaptQNNBuilder(
        pool,
        AdaptQNNConfig(max_depth=4, reopt_steps=15, track_dla_telemetry=False),
    )

    t0 = time.perf_counter()
    chosen, grads = builder.screen_pool(psi0, ham)
    t_screen = time.perf_counter() - t0

    t0 = time.perf_counter()
    hist = builder.fit(psi0, lambda s: (float(np.real(np.vdot(s, ham @ s))), ham))
    t_fit = time.perf_counter() - t0

    assert len(pool) == 210
    assert grads.shape == (210,)
    assert chosen.name in {op.name for op in pool.operators}
    assert len(hist) == 4
    assert hist[-1].loss_after < hist[0].loss_before - 0.5
    assert t_pool < 0.5
    assert t_screen < 0.5
    assert t_fit < 2.0
