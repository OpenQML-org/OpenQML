"""Correctness, statistical equivalence, and performance tests for MCWF trajectories."""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from openqml.ir.core import Circuit
from openqml.ir.observables import Hamiltonian, PauliString
from openqml.sim.dense import _gate_matrix, _TensorOps
from openqml.sim.trajectories import (
    ChannelKind,
    ChannelSpec,
    NoiseModel,
    QuantumTrajectoryPlan,
    TrajectoryConfig,
    _CompiledObservables,
    _expect_batch,
)

# ---------------------------------------------------------------------------
# Independent exact density-matrix reference simulator (small n <= 5)
# ---------------------------------------------------------------------------

_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_PAULI_MAP = {"I": _I2, "X": _X2, "Y": _Y2, "Z": _Z2}


def _embed_operator(mat: np.ndarray, wires: tuple[int, ...], n_qubits: int) -> np.ndarray:
    """Embed a k-qubit operator acting on `wires` into the full 2^n x 2^n Hilbert space."""
    dim = 1 << n_qubits
    k = len(wires)
    other = [q for q in range(n_qubits) if q not in wires]
    perm = list(wires) + other
    inv_perm = [0] * n_qubits
    for idx, q in enumerate(perm):
        inv_perm[q] = idx
    eye_rest = np.eye(1 << (n_qubits - k), dtype=np.complex128)
    full = np.kron(mat, eye_rest).reshape((2,) * (2 * n_qubits))
    axes = inv_perm + [n_qubits + p for p in inv_perm]
    return full.transpose(axes).reshape(dim, dim)


def _channel_kraus_ops(ch: ChannelSpec) -> tuple[np.ndarray, ...]:
    p = float(ch.p)
    if ch.kind is ChannelKind.BIT_FLIP:
        return (math.sqrt(1.0 - p) * _I2, math.sqrt(p) * _X2)
    if ch.kind is ChannelKind.PHASE_FLIP:
        return (math.sqrt(1.0 - p) * _I2, math.sqrt(p) * _Z2)
    if ch.kind is ChannelKind.BIT_PHASE_FLIP:
        return (math.sqrt(1.0 - p) * _I2, math.sqrt(p) * _Y2)
    if ch.kind is ChannelKind.DEPOLARIZING_1Q:
        return (
            math.sqrt(1.0 - p) * _I2,
            math.sqrt(p / 3.0) * _X2,
            math.sqrt(p / 3.0) * _Y2,
            math.sqrt(p / 3.0) * _Z2,
        )
    if ch.kind is ChannelKind.DEPOLARIZING_2Q:
        ops = [math.sqrt(1.0 - p) * np.eye(4, dtype=np.complex128)]
        for a in ("I", "X", "Y", "Z"):
            for b in ("I", "X", "Y", "Z"):
                if (a, b) == ("I", "I"):
                    continue
                ops.append(math.sqrt(p / 15.0) * np.kron(_PAULI_MAP[a], _PAULI_MAP[b]))
        return tuple(ops)
    if ch.kind is ChannelKind.AMPLITUDE_DAMPING:
        return (
            np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - p)]], dtype=np.complex128),
            np.array([[0.0, math.sqrt(p)], [0.0, 0.0]], dtype=np.complex128),
        )
    if ch.kind is ChannelKind.PHASE_DAMPING:
        return (
            np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - p)]], dtype=np.complex128),
            np.array([[0.0, 0.0], [0.0, math.sqrt(p)]], dtype=np.complex128),
        )
    if ch.kind is ChannelKind.CUSTOM_KRAUS:
        assert ch.kraus_ops is not None
        return ch.kraus_ops
    raise AssertionError(f"Unhandled channel kind: {ch.kind}")


def _observable_matrix(obs: PauliString | Hamiltonian) -> np.ndarray:
    if isinstance(obs, PauliString):
        mat = np.array([[1.0]], dtype=np.complex128)
        for ch in obs.paulis:
            mat = np.kron(mat, _PAULI_MAP[ch])
        return float(obs.coefficient) * mat
    dim = 1 << len(obs.terms[0].paulis)
    acc = np.zeros((dim, dim), dtype=np.complex128)
    for t in obs.terms:
        acc += _observable_matrix(t)
    return acc


def _exact_density_expectations(
    circuit: Circuit,
    noise_model: NoiseModel,
    observables: list[PauliString | Hamiltonian],
) -> np.ndarray:
    n = circuit.num_qubits
    dim = 1 << n
    rho = np.zeros((dim, dim), dtype=np.complex128)
    rho[0, 0] = 1.0 + 0.0j
    helper = _TensorOps()
    for op in circuit.operations:
        if op.name.lower() == "barrier":
            continue
        wires = tuple(op.qubits)
        mat = np.ascontiguousarray(
            _gate_matrix(op.name, [p.evaluate({}) for p in op.params], helper, op.matrix),
            dtype=np.complex128,
        )
        u_full = _embed_operator(mat, wires, n)
        rho = u_full @ rho @ u_full.conj().T
        for ch in noise_model.channels_for(op.name, len(wires)):
            for target_wires in QuantumTrajectoryPlan._resolve_channel_targets(ch, wires):
                kraus = _channel_kraus_ops(ch)
                new_rho = np.zeros_like(rho)
                for k_mat in kraus:
                    k_full = _embed_operator(k_mat, target_wires, n)
                    new_rho += k_full @ rho @ k_full.conj().T
                rho = new_rho
    return np.array(
        [float(np.real(np.trace(rho @ _observable_matrix(obs)))) for obs in observables],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# 1. Lazy import verification
# ---------------------------------------------------------------------------


def test_trajectories_lazy_imports() -> None:
    """Importing openqml, openqml.sim, and trajectories must not import heavy ML backends."""
    code = (
        "import sys, openqml, openqml.sim, openqml.sim.trajectories; "
        "bad = [m for m in ('torch', 'triton', 'jax', 'flax', 'optax') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed: {proc.stderr or proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Exact statistical equivalence against density-matrix evolution
# ---------------------------------------------------------------------------


def _build_rich_3q_circuit() -> Circuit:
    c = Circuit(3)
    c = c.h(0).ry(0.7, 1).rx(-0.5, 2)
    c = c.cx(0, 1).rz(0.4, 1).cz(2, 0)
    c = c.swap(0, 2).cx(2, 1)
    c = c.ry(-0.3, 0).rz(0.6, 2)
    return c


@pytest.mark.parametrize(
    "noise_model",
    [
        NoiseModel(
            default_1q=(ChannelSpec(ChannelKind.DEPOLARIZING_1Q, p=0.06),),
            default_2q=(ChannelSpec(ChannelKind.DEPOLARIZING_2Q, p=0.10),),
        ),
        NoiseModel(
            default_1q=ChannelSpec.thermal_relaxation(t=1.2, t1=12.0, t2=9.0),
            default_2q=(ChannelSpec(ChannelKind.DEPOLARIZING_2Q, p=0.08),),
        ),
        NoiseModel(
            default_1q=(
                ChannelSpec(ChannelKind.AMPLITUDE_DAMPING, p=0.08),
                ChannelSpec(ChannelKind.PHASE_DAMPING, p=0.10, use_unitary_dephasing=False),
            ),
            default_2q=(ChannelSpec(ChannelKind.BIT_PHASE_FLIP, p=0.05),),
        ),
        NoiseModel(
            default_1q=(
                ChannelSpec(ChannelKind.BIT_FLIP, p=0.05),
                ChannelSpec(ChannelKind.PHASE_FLIP, p=0.06),
            ),
            default_2q=(ChannelSpec(ChannelKind.PHASE_DAMPING, p=0.07),),
        ),
    ],
    ids=["depolarizing", "thermal_relaxation", "nonunitary_ad_pd", "pauli_flips"],
)
def test_ensemble_matches_exact_density_matrix(noise_model: NoiseModel) -> None:
    circ = _build_rich_3q_circuit()
    obs: list[PauliString | Hamiltonian] = [
        PauliString("ZII"),
        PauliString("IZI"),
        PauliString("IIZ"),
        PauliString("XIX"),
        PauliString("YZY"),
        Hamiltonian(
            (
                PauliString("ZZI", -0.8),
                PauliString("IZZ", -0.6),
                PauliString("XII", 0.5),
                PauliString("IYI", 0.4),
                PauliString("III", 0.25),
            )
        ),
    ]
    exact = _exact_density_expectations(circ, noise_model, obs)
    plan = QuantumTrajectoryPlan(
        circ,
        noise_model,
        TrajectoryConfig(n_trajectories=2048, seed=123, antithetic=True),
    )
    res = plan.run(obs)
    diff = np.abs(res.expectations - exact)
    tol = np.maximum(4.5 * res.std_error, 0.03)
    assert np.all(diff <= tol), f"MCWF mismatch: diff={diff}, tol={tol}, exact={exact}, est={res.expectations}"


def test_custom_kraus_1q_non_diagonal_and_2q_matches_density_matrix() -> None:
    """Verify non-diagonal 1Q generalized amplitude damping and 2Q custom Kraus channels."""
    # Generalized amplitude damping (4 Kraus ops, rotated with H so M_k = K_k^dag K_k is non-diagonal)
    gamma, p_th = 0.15, 0.3
    h_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    gad_raw = (
        math.sqrt(p_th) * np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=np.complex128),
        math.sqrt(p_th) * np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128),
        math.sqrt(1.0 - p_th) * np.array([[math.sqrt(1.0 - gamma), 0.0], [0.0, 1.0]], dtype=np.complex128),
        math.sqrt(1.0 - p_th) * np.array([[0.0, 0.0], [math.sqrt(gamma), 0.0]], dtype=np.complex128),
    )
    gad_rotated = tuple(h_mat @ k @ h_mat for k in gad_raw)
    ch_1q = ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=gad_rotated)

    # Non-diagonal 2Q Kraus channel (correlated XX/YY/ZZ + identity)
    p2 = 0.12
    k2_0 = math.sqrt(1.0 - p2) * np.eye(4, dtype=np.complex128)
    k2_1 = math.sqrt(p2 / 3.0) * np.kron(_X2, _X2)
    k2_2 = math.sqrt(p2 / 3.0) * np.kron(_Y2, _Y2)
    k2_3 = math.sqrt(p2 / 3.0) * np.kron(_Z2, _Z2)
    ch_2q = ChannelSpec(ChannelKind.CUSTOM_KRAUS, kraus_ops=(k2_0, k2_1, k2_2, k2_3))

    circ = Circuit(3).ry(0.8, 0).rx(0.4, 1).h(2).cx(0, 1).cx(2, 0).rz(0.5, 1)
    nm = NoiseModel(default_1q=(ch_1q,), default_2q=(ch_2q,))
    obs: list[PauliString | Hamiltonian] = [
        PauliString("ZII"),
        PauliString("XYZ"),
        Hamiltonian((PauliString("ZZI", 1.0), PauliString("IXX", -0.5))),
    ]
    exact = _exact_density_expectations(circ, nm, obs)
    plan = QuantumTrajectoryPlan(
        circ, nm, TrajectoryConfig(n_trajectories=2048, seed=77, antithetic=True)
    )
    res = plan.run(obs)
    diff = np.abs(res.expectations - exact)
    tol = np.maximum(4.5 * res.std_error, 0.03)
    assert np.all(diff <= tol), f"Custom Kraus mismatch: diff={diff}, tol={tol}"


def test_3q_gate_and_3q_custom_kraus_fallback() -> None:
    """Verify 3-qubit gates (CCX) and 3-qubit CUSTOM_KRAUS fallback match exact density matrix."""
    p = 0.10
    i8 = np.eye(8, dtype=np.complex128)
    xxx = np.kron(np.kron(_X2, _X2), _X2)
    ch_3q = ChannelSpec(
        ChannelKind.CUSTOM_KRAUS,
        kraus_ops=(math.sqrt(1.0 - p) * i8, math.sqrt(p) * xxx),
    )
    circ = Circuit(3).h(0).x(1).ccx(0, 1, 2).ry(0.5, 2)
    nm = NoiseModel(gate_overrides={"ccx": (ch_3q,)})
    obs = [PauliString("ZII"), PauliString("IIZ"), PauliString("ZZZ")]
    exact = _exact_density_expectations(circ, nm, obs)
    plan = QuantumTrajectoryPlan(
        circ, nm, TrajectoryConfig(n_trajectories=1024, seed=19, antithetic=True)
    )
    res = plan.run(obs)
    diff = np.abs(res.expectations - exact)
    tol = np.maximum(4.5 * res.std_error, 0.03)
    assert np.all(diff <= tol)


# ---------------------------------------------------------------------------
# 3. Deterministic edge cases, RNG reproducibility, and memory-budget modes
# ---------------------------------------------------------------------------


def test_deterministic_edge_cases() -> None:
    # Noiseless circuit matches exact statevector to machine precision
    circ = Circuit(4).h(0).cx(0, 1).ry(0.9, 2).cz(1, 3).cx(3, 0)
    obs = [
        PauliString("ZIII"),
        PauliString("XXII"),
        Hamiltonian((PauliString("ZZZZ", 1.0), PauliString("IIXY", -0.5))),
    ]
    exact = _exact_density_expectations(circ, NoiseModel(), obs)
    res = QuantumTrajectoryPlan(
        circ, NoiseModel(), TrajectoryConfig(n_trajectories=16, seed=0)
    ).run(obs)
    assert np.allclose(res.expectations, exact, atol=1e-12)
    assert np.allclose(res.std_error, 0.0, atol=1e-12)

    # p=1.0 deterministic channels
    res_bf = QuantumTrajectoryPlan(
        Circuit(1).rz(0.3, 0),
        NoiseModel(default_1q=(ChannelSpec(ChannelKind.BIT_FLIP, p=1.0),)),
        TrajectoryConfig(n_trajectories=8, seed=1),
    ).run([PauliString("Z")])
    assert np.isclose(res_bf.expectations[0], -1.0, atol=1e-12)

    res_pf = QuantumTrajectoryPlan(
        Circuit(1).h(0),
        NoiseModel(default_1q=(ChannelSpec(ChannelKind.PHASE_FLIP, p=1.0),)),
        TrajectoryConfig(n_trajectories=8, seed=1),
    ).run([PauliString("X")])
    assert np.isclose(res_pf.expectations[0], -1.0, atol=1e-12)

    res_ad = QuantumTrajectoryPlan(
        Circuit(1).x(0),
        NoiseModel(default_1q=(ChannelSpec(ChannelKind.AMPLITUDE_DAMPING, p=1.0),)),
        TrajectoryConfig(n_trajectories=8, seed=1),
    ).run([PauliString("Z")])
    assert np.isclose(res_ad.expectations[0], 1.0, atol=1e-12)


def test_seed_reproducibility_and_batch_size_invariance() -> None:
    """Identical seeds produce identical outputs regardless of max_batch_size."""
    circ = Circuit(5).h(0).ry(0.4, 1).cx(0, 1).cx(1, 2).rz(0.5, 3).cx(2, 4)
    nm = NoiseModel(
        default_1q=ChannelSpec.thermal_relaxation(t=1.0, t1=15.0, t2=12.0),
        default_2q=(ChannelSpec(ChannelKind.DEPOLARIZING_2Q, p=0.05),),
    )
    obs = [
        PauliString("ZIIII"),
        Hamiltonian((PauliString("ZZIII", -1.0), PauliString("IIXII", 0.5))),
    ]

    r_b64 = QuantumTrajectoryPlan(
        circ, nm, TrajectoryConfig(n_trajectories=64, seed=99, max_batch_size=64, antithetic=True)
    ).run(obs)
    r_b8 = QuantumTrajectoryPlan(
        circ, nm, TrajectoryConfig(n_trajectories=64, seed=99, max_batch_size=8, antithetic=True)
    ).run(obs)
    r_b1 = QuantumTrajectoryPlan(
        circ, nm, TrajectoryConfig(n_trajectories=64, seed=99, max_batch_size=1, antithetic=True)
    ).run(obs)
    assert np.allclose(r_b64.expectations, r_b8.expectations, atol=1e-12)
    assert np.allclose(r_b64.expectations, r_b1.expectations, atol=1e-12)
    assert np.allclose(r_b64.std_error, r_b8.std_error, atol=1e-12)
    assert np.allclose(r_b64.std_error, r_b1.std_error, atol=1e-12)
    assert r_b64.n_effective_samples == 32

    # Non-antithetic mode
    r_no_anti_1 = QuantumTrajectoryPlan(
        circ, nm, TrajectoryConfig(n_trajectories=32, seed=99, max_batch_size=16, antithetic=False)
    ).run(obs)
    r_no_anti_2 = QuantumTrajectoryPlan(
        circ, nm, TrajectoryConfig(n_trajectories=32, seed=99, max_batch_size=5, antithetic=False)
    ).run(obs)
    assert np.allclose(r_no_anti_1.expectations, r_no_anti_2.expectations, atol=1e-12)
    assert r_no_anti_1.n_effective_samples == 32


# ---------------------------------------------------------------------------
# 4. Compiled observable evaluator parity (dense <= 14q & tiled >= 15q)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_qubits", [4, 15])
def test_compiled_observables_parity_dense_and_tiled(n_qubits: int) -> None:
    rng = np.random.default_rng(2026 + n_qubits)
    b = 4
    dim = 1 << n_qubits
    states_bn = rng.standard_normal((b, dim)) + 1j * rng.standard_normal((b, dim))
    states_bn /= np.linalg.norm(states_bn, axis=1, keepdims=True)
    states_nb = np.ascontiguousarray(states_bn.T)
    prob_buf = np.empty((dim, b), dtype=np.float64)

    pad = "I" * (n_qubits - 4)
    obs_tuple = (
        PauliString("I" * n_qubits, 0.7),
        PauliString("ZIII" + pad, 1.2),
        PauliString("ZZII" + pad, -0.5),
        PauliString("IXII" + pad, 0.9),
        PauliString("IIYI" + pad, -0.4),
        PauliString("XYZI" + pad, 0.8),
        Hamiltonian(
            (
                PauliString("I" * n_qubits, 0.3),
                PauliString("ZIII" + pad, 0.5),
                PauliString("ZZII" + pad, -0.8),
                PauliString("XXII" + pad, 0.4),
                PauliString("YYII" + pad, 0.2),
                PauliString("XYZ" + "I" * (n_qubits - 3), -0.6),
                PauliString("IIIZ" + pad, 0.0),
            )
        ),
        Hamiltonian((PauliString("ZIII" + pad, 0.0),)),
    )

    compiled = _CompiledObservables(obs_tuple, n_qubits)
    fast = compiled.evaluate_nb(states_nb, prob_buf)
    ref = np.column_stack([_expect_batch(states_bn, o) for o in obs_tuple])
    assert fast.shape == ref.shape
    assert np.allclose(fast, ref, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Performance sanity benchmark
# ---------------------------------------------------------------------------


def test_batched_trajectories_performance_budget() -> None:
    """10-qubit depth-3 noisy ansatz with 128 trajectories completes quickly."""
    n_qubits, depth = 10, 3
    c = Circuit(n_qubits)
    for d in range(depth):
        for q in range(n_qubits):
            c = c.ry(0.3 + 0.1 * d + 0.05 * q, q)
            c = c.rz(0.2 + 0.07 * d, q)
        for q in range(0, n_qubits - 1, 2):
            c = c.cx(q, q + 1)
        for q in range(1, n_qubits - 1, 2):
            c = c.cx(q, q + 1)

    nm = NoiseModel(
        default_1q=ChannelSpec.thermal_relaxation(t=1.0, t1=20.0, t2=15.0),
        default_2q=(ChannelSpec(ChannelKind.DEPOLARIZING_2Q, p=0.04),),
    )
    terms = []
    for q in range(n_qubits):
        s = ["I"] * n_qubits
        s[q] = "Z"
        terms.append(PauliString("".join(s), 0.5))
        s = ["I"] * n_qubits
        s[q] = "X"
        terms.append(PauliString("".join(s), -0.3))
    for q in range(n_qubits - 1):
        s = ["I"] * n_qubits
        s[q] = "Z"
        s[q + 1] = "Z"
        terms.append(PauliString("".join(s), -0.8))
    ham = Hamiltonian(tuple(terms))

    plan = QuantumTrajectoryPlan(c, nm, TrajectoryConfig(n_trajectories=128, seed=42))
    t0 = time.perf_counter()
    res = plan.run([ham, PauliString("Z" + "I" * (n_qubits - 1))])
    elapsed = time.perf_counter() - t0
    assert np.all(np.isfinite(res.expectations))
    assert np.all(np.isfinite(res.empirical_bernstein_ci))
    assert elapsed < 5.0, f"10q noisy trajectory workload took {elapsed:.2f}s"
