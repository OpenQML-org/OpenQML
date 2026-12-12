"""Quantum Trajectory (Monte-Carlo Wavefunction / MCWF) noisy simulator.

Scales noisy simulation of quantum circuits to 16-22 qubits in O(B * 2^n) memory
(vs O(4^n) density matrices), using batched transposed statevectors (2^n, B),
precompiled gate/Kraus schedules, reduced-density-matrix jump probability
evaluation, antithetic pairing variance reduction, Welford online statistics,
and Hoeffding & Maurer-Pontil Empirical-Bernstein confidence bounds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .._math import as_ir_circuit
from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit
from ..ir.observables import Hamiltonian, PauliString
from .dense import (
    _apply_numpy,
    _gate_matrix,
    _masks,
    _numpy_parity,
    _numpy_pauli_expectation,
    _TensorOps,
)


class ChannelKind(str, Enum):
    DEPOLARIZING_1Q = "depolarizing_1q"
    DEPOLARIZING_2Q = "depolarizing_2q"
    AMPLITUDE_DAMPING = "amplitude_damping"
    PHASE_DAMPING = "phase_damping"
    BIT_FLIP = "bit_flip"
    PHASE_FLIP = "phase_flip"
    BIT_PHASE_FLIP = "bit_phase_flip"
    CUSTOM_KRAUS = "custom_kraus"


_PAULI_MATS: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}
_PAULIS_2Q: tuple[tuple[str, str], ...] = tuple(
    (a, b) for a in ("I", "X", "Y", "Z") for b in ("I", "X", "Y", "Z") if (a, b) != ("I", "I")
)
_PAULI_CODE: dict[str, int] = {"I": 0, "X": 1, "Y": 2, "Z": 3}
_DEPOL2Q_PA = np.array([_PAULI_CODE[a] for a, _ in _PAULIS_2Q], dtype=np.int8)
_DEPOL2Q_PB = np.array([_PAULI_CODE[b] for _, b in _PAULIS_2Q], dtype=np.int8)

_CX_LT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
)
_CX_GT = np.array(
    [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.complex128
)
_CZ_MAT = np.diag([1.0, 1.0, 1.0, -1.0]).astype(np.complex128)
_SWAP_MAT = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
)

_OBS_DENSE_QUBIT_LIMIT = 14
_OBS_TILE_SIZE = 16384


@dataclass(frozen=True)
class ChannelSpec:
    """Validated CPTP channel specification attached after 1Q or 2Q gates."""

    kind: ChannelKind
    p: float = 0.0
    kraus_ops: tuple[np.ndarray, ...] | None = None
    use_unitary_dephasing: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ChannelKind):
            try:
                coerced = ChannelKind(self.kind)
            except (ValueError, TypeError) as exc:
                raise ValidationError(f"Unsupported channel kind: {self.kind!r}") from exc
            object.__setattr__(self, "kind", coerced)
        if self.kind is ChannelKind.CUSTOM_KRAUS:
            if not self.kraus_ops:
                raise ValidationError("CUSTOM_KRAUS requires non-empty kraus_ops.")
            try:
                converted = tuple(
                    np.ascontiguousarray(k, dtype=np.complex128) for k in self.kraus_ops
                )
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "All CUSTOM_KRAUS matrices must be valid complex numeric 2D arrays."
                ) from exc
            k0 = converted[0]
            if (
                k0.ndim != 2
                or k0.shape[0] != k0.shape[1]
                or k0.shape[0] < 2
                or (k0.shape[0] & (k0.shape[0] - 1)) != 0
            ):
                raise ValidationError(
                    "CUSTOM_KRAUS matrices must be 2D square with power-of-two dimension >= 2."
                )
            dim = k0.shape[0]
            for ka in converted:
                if ka.shape != (dim, dim) or not np.all(np.isfinite(ka)):
                    raise ValidationError(
                        "All CUSTOM_KRAUS matrices must be finite with identical square shape."
                    )
            acc = sum(ka.conj().T @ ka for ka in converted)
            if not np.allclose(acc, np.eye(dim, dtype=np.complex128), atol=1e-10):
                raise ValidationError("Kraus operators violate completeness sum(K_k^dag K_k) = I.")
            object.__setattr__(self, "kraus_ops", converted)
        elif (
            isinstance(self.p, bool)
            or not isinstance(self.p, (int, float, np.integer, np.floating))
            or not math.isfinite(float(self.p))
            or not (0.0 <= float(self.p) <= 1.0)
        ):
            raise ValidationError(f"Channel parameter p={self.p!r} must be finite in [0, 1].")

    @property
    def is_unitary_mixture(self) -> bool:
        if self.kind is ChannelKind.PHASE_DAMPING:
            return self.use_unitary_dephasing
        return self.kind in {
            ChannelKind.DEPOLARIZING_1Q,
            ChannelKind.DEPOLARIZING_2Q,
            ChannelKind.BIT_FLIP,
            ChannelKind.PHASE_FLIP,
            ChannelKind.BIT_PHASE_FLIP,
        }

    @classmethod
    def thermal_relaxation(cls, t: float, t1: float, t2: float) -> tuple[ChannelSpec, ChannelSpec]:
        """Decompose T1/T2 thermal relaxation into (amplitude_damping, phase_damping)."""
        for name, val in (("t", t), ("t1", t1), ("t2", t2)):
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise ValidationError(
                    f"thermal_relaxation parameter {name}={val!r} must be a real number."
                )
        tf, t1f, t2f = float(t), float(t1), float(t2)
        if (
            not (math.isfinite(tf) and math.isfinite(t1f) and math.isfinite(t2f))
            or tf < 0.0
            or t1f <= 0.0
            or t2f <= 0.0
        ):
            raise ValidationError("Require finite t >= 0, t1 > 0, t2 > 0.")
        if t2f > 2.0 * t1f + 1e-12:
            raise ValidationError(
                f"Unphysical thermal relaxation: T2 ({t2f}) > 2 * T1 ({2.0 * t1f})."
            )
        gamma = min(1.0, max(0.0, -math.expm1(-tf / t1f)))
        rate_phi = max(0.0, 2.0 / t2f - 1.0 / t1f)
        lam_phi = min(1.0, max(0.0, -math.expm1(-tf * rate_phi)))
        return (
            cls(ChannelKind.AMPLITUDE_DAMPING, p=gamma),
            cls(ChannelKind.PHASE_DAMPING, p=lam_phi),
        )


@dataclass(frozen=True)
class NoiseModel:
    """Gate-triggered noise model applied after 1Q/2Q gates."""

    default_1q: tuple[ChannelSpec, ...] = ()
    default_2q: tuple[ChannelSpec, ...] = ()
    gate_overrides: Mapping[str, tuple[ChannelSpec, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        def _validate_channels(channels: object, label: str) -> tuple[ChannelSpec, ...]:
            if isinstance(channels, (str, bytes, Mapping)):
                raise ValidationError(f"{label} must be a sequence of ChannelSpec instances.")
            try:
                ch_tuple = tuple(channels)  # type: ignore[arg-type]
            except TypeError as exc:
                raise ValidationError(
                    f"{label} must be a sequence of ChannelSpec instances."
                ) from exc
            for ch in ch_tuple:
                if not isinstance(ch, ChannelSpec):
                    raise ValidationError(
                        f"All entries in {label} must be ChannelSpec instances; "
                        f"got {type(ch).__name__}."
                    )
            return ch_tuple

        object.__setattr__(self, "default_1q", _validate_channels(self.default_1q, "default_1q"))
        object.__setattr__(self, "default_2q", _validate_channels(self.default_2q, "default_2q"))
        if not isinstance(self.gate_overrides, Mapping):
            raise ValidationError(
                "gate_overrides must be a mapping from gate name to ChannelSpec tuple."
            )
        normalized: dict[str, tuple[ChannelSpec, ...]] = {}
        for k, v in self.gate_overrides.items():
            if not isinstance(k, str) or not k.strip():
                raise ValidationError(f"gate_overrides key must be a non-empty string; got {k!r}.")
            low = k.lower()
            if low in normalized:
                raise ValidationError(
                    f"Duplicate case-insensitive gate_overrides key: {k!r} collides with {low!r}."
                )
            normalized[low] = _validate_channels(v, f"gate_overrides[{k!r}]")
        object.__setattr__(self, "gate_overrides", normalized)

    @property
    def is_empty(self) -> bool:
        return not (self.default_1q or self.default_2q or any(self.gate_overrides.values()))

    def channels_for(self, gate_name: str, arity: int) -> tuple[ChannelSpec, ...]:
        key = gate_name.lower()
        if key in self.gate_overrides:
            return self.gate_overrides[key]
        if arity == 1:
            return self.default_1q
        if arity == 2:
            return self.default_2q
        return ()


@dataclass(frozen=True)
class TrajectoryConfig:
    n_trajectories: int = 512
    seed: int | None = 42
    antithetic: bool = True
    delta: float = 0.05
    max_memory_mb: float = 512.0
    max_batch_size: int = 64
    renorm_interval: int = 16
    norm_eps: float = 1e-15

    def __post_init__(self) -> None:
        if (
            not isinstance(self.n_trajectories, (int, np.integer))
            or isinstance(self.n_trajectories, bool)
            or self.n_trajectories < 1
        ):
            raise ValidationError("n_trajectories must be an integer >= 1.")
        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, (int, np.integer))
            or int(self.seed) < 0
        ):
            raise ValidationError("seed must be None or a non-negative integer.")
        if not isinstance(self.antithetic, bool):
            raise ValidationError("antithetic must be a bool.")
        if self.antithetic and (self.n_trajectories < 4 or self.n_trajectories % 2 != 0):
            raise ValidationError("n_trajectories must be even and >= 4 when antithetic=True.")
        if (
            isinstance(self.renorm_interval, bool)
            or not isinstance(self.renorm_interval, (int, np.integer))
            or int(self.renorm_interval) < 1
        ):
            raise ValidationError("renorm_interval must be an integer >= 1.")
        if (
            isinstance(self.delta, bool)
            or not isinstance(self.delta, (int, float, np.integer, np.floating))
            or not math.isfinite(float(self.delta))
            or not (0.0 < float(self.delta) < 1.0)
        ):
            raise ValidationError("delta must lie in (0, 1).")
        if (
            isinstance(self.max_memory_mb, bool)
            or not isinstance(self.max_memory_mb, (int, float, np.integer, np.floating))
            or not math.isfinite(float(self.max_memory_mb))
            or float(self.max_memory_mb) <= 0.0
        ):
            raise ValidationError("max_memory_mb must be finite and strictly positive.")
        if (
            not isinstance(self.max_batch_size, (int, np.integer))
            or isinstance(self.max_batch_size, bool)
            or self.max_batch_size < 1
        ):
            raise ValidationError("max_batch_size must be an integer >= 1.")
        if (
            isinstance(self.norm_eps, bool)
            or not isinstance(self.norm_eps, (int, float, np.integer, np.floating))
            or not math.isfinite(float(self.norm_eps))
            or float(self.norm_eps) <= 0.0
        ):
            raise ValidationError("norm_eps must be finite and strictly positive.")


@dataclass(frozen=True)
class TrajectoryResult:
    expectations: np.ndarray
    std_error: np.ndarray
    hoeffding_ci: np.ndarray
    empirical_bernstein_ci: np.ndarray
    n_trajectories: int
    n_effective_samples: int
    delta: float
    seed: int | None


def _obs_spectral_range(obs: PauliString | Hamiltonian) -> float:
    if isinstance(obs, PauliString):
        return 2.0 * abs(float(obs.coefficient))
    if isinstance(obs, Hamiltonian):
        return 2.0 * sum(abs(float(t.coefficient)) for t in obs.terms)
    raise ValidationError(f"Unsupported observable type {type(obs).__name__}.")


def _expect_batch(states: np.ndarray, obs: PauliString | Hamiltonian) -> np.ndarray:
    """Compute exact <psi_b|O|psi_b> for every trajectory row b (row-major (B, 2^n))."""
    if isinstance(obs, PauliString):
        if obs.paulis.count("I") == len(obs.paulis):
            return np.full(states.shape[0], float(obs.coefficient), dtype=np.float64)
        return float(obs.coefficient) * _numpy_pauli_expectation(states, obs.paulis)
    if isinstance(obs, Hamiltonian):
        acc = np.zeros(states.shape[0], dtype=np.float64)
        for t in obs.terms:
            if t.coefficient == 0:
                continue
            if t.paulis.count("I") == len(t.paulis):
                acc += float(t.coefficient)
            else:
                acc += float(t.coefficient) * _numpy_pauli_expectation(states, t.paulis)
        return acc
    raise ValidationError(f"Unsupported observable type {type(obs).__name__}.")


# ---------------------------------------------------------------------------
# Compiled gate, channel, and observable kernels on (2^n, B) state layout
# ---------------------------------------------------------------------------


def _permute_2q_matrix(mat: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(mat.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4))


def _is_purely_real(mat: np.ndarray) -> bool:
    return not np.any(mat.imag)


@dataclass(frozen=True)
class _CompiledGate:
    op_kind: str
    wires: tuple[int, ...]
    mat: np.ndarray
    mat_real: np.ndarray | None = None
    d0: complex = 1.0 + 0.0j
    d1: complex = 1.0 + 0.0j
    diag4: tuple[complex, complex, complex, complex] | None = None
    sep_rows: tuple[tuple[tuple[int, complex], ...], ...] | None = None


@dataclass(frozen=True)
class _CompiledKrausOp1Q:
    kind: str  # "diag", "upper", "lower", "real", "complex"
    mat: np.ndarray
    mat_real: np.ndarray | None = None
    d0: complex = 0.0 + 0.0j
    d1: complex = 0.0 + 0.0j


@dataclass(frozen=True)
class _CompiledChannel:
    kind: str
    wires: tuple[int, ...]
    is_non_unitary: bool
    p: float = 0.0
    sqrt_1mp: float = 1.0
    pauli_code: int = 0
    k_stack: np.ndarray | None = None
    k_ops_1q: tuple[_CompiledKrausOp1Q, ...] | None = None
    k_real_2q: tuple[np.ndarray | None, ...] | None = None
    m_mat: np.ndarray | None = None
    m_is_diag: bool = False
    orig_spec: ChannelSpec | None = None


def _compile_gate(wires: tuple[int, ...], mat: np.ndarray) -> _CompiledGate:
    n_w = len(wires)
    if n_w == 1:
        m00, m01, m10, m11 = mat[0, 0], mat[0, 1], mat[1, 0], mat[1, 1]
        if abs(m01) == 0.0 and abs(m10) == 0.0:
            if m00 == 1.0 and m11 == 1.0:
                return _CompiledGate("1q_id", wires, mat)
            return _CompiledGate("1q_diag", wires, mat, d0=complex(m00), d1=complex(m11))
        if abs(m00) == 0.0 and abs(m11) == 0.0:
            if m01 == 1.0 and m10 == 1.0:
                return _CompiledGate("1q_x", wires, mat)
            return _CompiledGate("1q_anti", wires, mat, d0=complex(m01), d1=complex(m10))
        if _is_purely_real(mat):
            return _CompiledGate(
                "1q_gen_real",
                wires,
                mat,
                mat_real=np.ascontiguousarray(mat.real, dtype=np.float64),
            )
        return _CompiledGate("1q_gen", wires, mat)

    if n_w == 2:
        q0, q1 = wires
        if q0 > q1:
            mat = _permute_2q_matrix(mat)
            wires = (q1, q0)
            q0, q1 = wires
        if np.array_equal(mat, _CX_LT):
            return _CompiledGate("2q_cx_lt", wires, mat)
        if np.array_equal(mat, _CX_GT):
            return _CompiledGate("2q_cx_gt", wires, mat)
        if np.array_equal(mat, _CZ_MAT):
            return _CompiledGate("2q_cz", wires, mat)
        if np.array_equal(mat, _SWAP_MAT):
            return _CompiledGate("2q_swap", wires, mat)
        off_diag = mat - np.diag(np.diag(mat))
        if not np.any(off_diag):
            d = tuple(complex(mat[i, i]) for i in range(4))
            return _CompiledGate("2q_diag", wires, mat, diag4=d)  # type: ignore[arg-type]
        if q1 == q0 + 1:
            if _is_purely_real(mat):
                return _CompiledGate(
                    "2q_adj_real",
                    wires,
                    mat,
                    mat_real=np.ascontiguousarray(mat.real, dtype=np.float64),
                )
            return _CompiledGate("2q_adj", wires, mat)
        sep_rows = tuple(
            tuple((c, complex(mat[r, c])) for c in range(4) if mat[r, c] != 0.0)
            for r in range(4)
        )
        return _CompiledGate("2q_sep", wires, mat, sep_rows=sep_rows)

    return _CompiledGate("nq_gen", wires, mat)


def _compile_kraus_op_1q(k_mat: np.ndarray) -> _CompiledKrausOp1Q:
    m00, m01, m10, m11 = k_mat[0, 0], k_mat[0, 1], k_mat[1, 0], k_mat[1, 1]
    if abs(m01) == 0.0 and abs(m10) == 0.0:
        return _CompiledKrausOp1Q("diag", k_mat, d0=complex(m00), d1=complex(m11))
    if abs(m00) == 0.0 and abs(m10) == 0.0 and abs(m11) == 0.0:
        return _CompiledKrausOp1Q("upper", k_mat, d0=complex(m01))
    if abs(m00) == 0.0 and abs(m01) == 0.0 and abs(m11) == 0.0:
        return _CompiledKrausOp1Q("lower", k_mat, d1=complex(m10))
    if _is_purely_real(k_mat):
        return _CompiledKrausOp1Q(
            "real", k_mat, mat_real=np.ascontiguousarray(k_mat.real, dtype=np.float64)
        )
    return _CompiledKrausOp1Q("complex", k_mat)


def _compile_channel(ch: ChannelSpec, wires: tuple[int, ...]) -> _CompiledChannel:
    if ch.is_unitary_mixture:
        p = float(ch.p)
        if p == 0.0:
            return _CompiledChannel("noop", wires, False)
        if ch.kind is ChannelKind.PHASE_DAMPING:
            p = 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - p)))
            return _CompiledChannel("pauli_1q", wires, False, p=p, pauli_code=3)
        if ch.kind is ChannelKind.BIT_FLIP:
            return _CompiledChannel("pauli_1q", wires, False, p=p, pauli_code=1)
        if ch.kind is ChannelKind.PHASE_FLIP:
            return _CompiledChannel("pauli_1q", wires, False, p=p, pauli_code=3)
        if ch.kind is ChannelKind.BIT_PHASE_FLIP:
            return _CompiledChannel("pauli_1q", wires, False, p=p, pauli_code=2)
        if ch.kind is ChannelKind.DEPOLARIZING_1Q:
            return _CompiledChannel("depol_1q", wires, False, p=p)
        if ch.kind is ChannelKind.DEPOLARIZING_2Q:
            return _CompiledChannel("depol_2q", wires, False, p=p)
        raise ValidationError(f"Unsupported unitary-mixture channel kind: {ch.kind!r}")

    if ch.kind is ChannelKind.AMPLITUDE_DAMPING:
        gamma = float(ch.p)
        if gamma == 0.0:
            return _CompiledChannel("noop", wires, True)
        return _CompiledChannel(
            "amp_damp",
            wires,
            True,
            p=gamma,
            sqrt_1mp=math.sqrt(max(0.0, 1.0 - gamma)),
        )

    if ch.kind is ChannelKind.PHASE_DAMPING:
        p = float(ch.p)
        if p == 0.0:
            return _CompiledChannel("noop", wires, True)
        return _CompiledChannel(
            "phase_damp_nu",
            wires,
            True,
            p=p,
            sqrt_1mp=math.sqrt(max(0.0, 1.0 - p)),
        )

    if ch.kind is ChannelKind.CUSTOM_KRAUS:
        assert ch.kraus_ops is not None
        dim = int(ch.kraus_ops[0].shape[0])
        if dim == 2:
            k_stack = np.ascontiguousarray(np.stack(ch.kraus_ops, axis=0), dtype=np.complex128)
            k_ops_1q = tuple(_compile_kraus_op_1q(k) for k in ch.kraus_ops)
            m_stack = np.einsum("rji,rjk->rik", k_stack.conj(), k_stack)
            m_is_diag = bool(np.all(np.abs(m_stack[:, 0, 1]) <= 1e-15))
            if m_is_diag:
                m_mat = np.ascontiguousarray(
                    np.column_stack([m_stack[:, 0, 0].real, m_stack[:, 1, 1].real]),
                    dtype=np.float64,
                )
            else:
                m_mat = np.ascontiguousarray(
                    np.column_stack(
                        [
                            m_stack[:, 0, 0].real,
                            m_stack[:, 1, 1].real,
                            2.0 * m_stack[:, 1, 0].real,
                            -2.0 * m_stack[:, 1, 0].imag,
                        ]
                    ),
                    dtype=np.float64,
                )
            return _CompiledChannel(
                "kraus_1q",
                wires,
                True,
                k_stack=k_stack,
                k_ops_1q=k_ops_1q,
                m_mat=m_mat,
                m_is_diag=m_is_diag,
                orig_spec=ch,
            )
        if dim == 4:
            q0, q1 = wires
            if q0 > q1:
                k_ops = tuple(_permute_2q_matrix(k) for k in ch.kraus_ops)
                wires = (q1, q0)
            else:
                k_ops = ch.kraus_ops
            k_stack = np.ascontiguousarray(np.stack(k_ops, axis=0), dtype=np.complex128)
            k_real_2q = tuple(
                np.ascontiguousarray(k.real, dtype=np.float64) if _is_purely_real(k) else None
                for k in k_ops
            )
            m_stack = np.einsum("rji,rjk->rik", k_stack.conj(), k_stack)
            off_mask = ~np.eye(4, dtype=bool)
            m_is_diag = bool(np.all(np.abs(m_stack[:, off_mask]) <= 1e-15))
            if m_is_diag:
                m_mat = np.ascontiguousarray(
                    np.column_stack([m_stack[:, i, i].real for i in range(4)]),
                    dtype=np.float64,
                )
            else:
                cols = [m_stack[:, i, i].real for i in range(4)]
                for i in range(4):
                    for j in range(i + 1, 4):
                        cols.append(2.0 * m_stack[:, j, i].real)
                        cols.append(-2.0 * m_stack[:, j, i].imag)
                m_mat = np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)
            return _CompiledChannel(
                "kraus_2q",
                wires,
                True,
                k_stack=k_stack,
                k_real_2q=k_real_2q,
                m_mat=m_mat,
                m_is_diag=m_is_diag,
                orig_spec=ch,
            )
        return _CompiledChannel("kraus_nq", wires, True, orig_spec=ch)

    raise ValidationError(f"Unsupported non-unitary channel kind: {ch.kind!r}")


def _apply_gate_nb(
    states: np.ndarray,
    scratch: np.ndarray,
    gate: _CompiledGate,
    n_qubits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a compiled gate to states of shape (2^n, B), returning (states, scratch)."""
    kind = gate.op_kind
    if kind == "1q_id":
        return states, scratch

    b = states.shape[1]
    if kind == "1q_diag":
        q = gate.wires[0]
        v = states.reshape(1 << q, 2, (1 << (n_qubits - 1 - q)) * b)
        if gate.d0 != 1.0:
            v[:, 0, :] *= gate.d0
        if gate.d1 == -1.0:
            np.negative(v[:, 1, :], out=v[:, 1, :])
        elif gate.d1 != 1.0:
            v[:, 1, :] *= gate.d1
        return states, scratch

    if kind == "1q_x":
        q = gate.wires[0]
        left = 1 << q
        right_b = (1 << (n_qubits - 1 - q)) * b
        v = states.reshape(left, 2, right_b)
        o = scratch.reshape(left, 2, right_b)
        np.copyto(o[:, 0, :], v[:, 1, :])
        np.copyto(o[:, 1, :], v[:, 0, :])
        return scratch, states

    if kind == "1q_anti":
        q = gate.wires[0]
        left = 1 << q
        right_b = (1 << (n_qubits - 1 - q)) * b
        v = states.reshape(left, 2, right_b)
        o = scratch.reshape(left, 2, right_b)
        np.multiply(v[:, 1, :], gate.d0, out=o[:, 0, :])
        np.multiply(v[:, 0, :], gate.d1, out=o[:, 1, :])
        return scratch, states

    if kind == "1q_gen_real":
        q = gate.wires[0]
        left = 1 << q
        right_2b = (1 << (n_qubits - 1 - q)) * (2 * b)
        np.matmul(
            gate.mat_real,
            states.view(np.float64).reshape(left, 2, right_2b),
            out=scratch.view(np.float64).reshape(left, 2, right_2b),
        )
        return scratch, states

    if kind == "1q_gen":
        q = gate.wires[0]
        left = 1 << q
        right_b = (1 << (n_qubits - 1 - q)) * b
        np.matmul(
            gate.mat,
            states.reshape(left, 2, right_b),
            out=scratch.reshape(left, 2, right_b),
        )
        return scratch, states

    if kind == "2q_cx_lt":
        q0, q1 = gate.wires
        if q1 == q0 + 1:
            v = states.reshape(1 << q0, 4, (1 << (n_qubits - 2 - q0)) * b)
            tmp = v[:, 2, :].copy()
            v[:, 2, :] = v[:, 3, :]
            v[:, 3, :] = tmp
        else:
            v = states.reshape(
                1 << q0, 2, 1 << (q1 - q0 - 1), 2, (1 << (n_qubits - 1 - q1)) * b
            )
            tmp = v[:, 1, :, 0, :].copy()
            v[:, 1, :, 0, :] = v[:, 1, :, 1, :]
            v[:, 1, :, 1, :] = tmp
        return states, scratch

    if kind == "2q_cx_gt":
        q0, q1 = gate.wires
        if q1 == q0 + 1:
            v = states.reshape(1 << q0, 4, (1 << (n_qubits - 2 - q0)) * b)
            tmp = v[:, 1, :].copy()
            v[:, 1, :] = v[:, 3, :]
            v[:, 3, :] = tmp
        else:
            v = states.reshape(
                1 << q0, 2, 1 << (q1 - q0 - 1), 2, (1 << (n_qubits - 1 - q1)) * b
            )
            tmp = v[:, 0, :, 1, :].copy()
            v[:, 0, :, 1, :] = v[:, 1, :, 1, :]
            v[:, 1, :, 1, :] = tmp
        return states, scratch

    if kind == "2q_cz":
        q0, q1 = gate.wires
        if q1 == q0 + 1:
            v = states.reshape(1 << q0, 4, (1 << (n_qubits - 2 - q0)) * b)
            np.negative(v[:, 3, :], out=v[:, 3, :])
        else:
            v = states.reshape(
                1 << q0, 2, 1 << (q1 - q0 - 1), 2, (1 << (n_qubits - 1 - q1)) * b
            )
            np.negative(v[:, 1, :, 1, :], out=v[:, 1, :, 1, :])
        return states, scratch

    if kind == "2q_swap":
        q0, q1 = gate.wires
        if q1 == q0 + 1:
            v = states.reshape(1 << q0, 4, (1 << (n_qubits - 2 - q0)) * b)
            tmp = v[:, 1, :].copy()
            v[:, 1, :] = v[:, 2, :]
            v[:, 2, :] = tmp
        else:
            v = states.reshape(
                1 << q0, 2, 1 << (q1 - q0 - 1), 2, (1 << (n_qubits - 1 - q1)) * b
            )
            tmp = v[:, 0, :, 1, :].copy()
            v[:, 0, :, 1, :] = v[:, 1, :, 0, :]
            v[:, 1, :, 0, :] = tmp
        return states, scratch

    if kind == "2q_diag":
        q0, q1 = gate.wires
        assert gate.diag4 is not None
        if q1 == q0 + 1:
            v = states.reshape(1 << q0, 4, (1 << (n_qubits - 2 - q0)) * b)
            for idx_d, val in enumerate(gate.diag4):
                if val == -1.0:
                    np.negative(v[:, idx_d, :], out=v[:, idx_d, :])
                elif val != 1.0:
                    v[:, idx_d, :] *= val
        else:
            v = states.reshape(
                1 << q0, 2, 1 << (q1 - q0 - 1), 2, (1 << (n_qubits - 1 - q1)) * b
            )
            for idx_d, val in enumerate(gate.diag4):
                if val == 1.0:
                    continue
                b0, b1 = (idx_d >> 1) & 1, idx_d & 1
                if val == -1.0:
                    np.negative(v[:, b0, :, b1, :], out=v[:, b0, :, b1, :])
                else:
                    v[:, b0, :, b1, :] *= val
        return states, scratch

    if kind == "2q_adj_real":
        q0 = gate.wires[0]
        left = 1 << q0
        right_2b = (1 << (n_qubits - 2 - q0)) * (2 * b)
        np.matmul(
            gate.mat_real,
            states.view(np.float64).reshape(left, 4, right_2b),
            out=scratch.view(np.float64).reshape(left, 4, right_2b),
        )
        return scratch, states

    if kind == "2q_adj":
        q0 = gate.wires[0]
        left = 1 << q0
        right_b = (1 << (n_qubits - 2 - q0)) * b
        np.matmul(
            gate.mat,
            states.reshape(left, 4, right_b),
            out=scratch.reshape(left, 4, right_b),
        )
        return scratch, states

    if kind == "2q_sep":
        q0, q1 = gate.wires
        shape = (1 << q0, 2, 1 << (q1 - q0 - 1), 2, (1 << (n_qubits - 1 - q1)) * b)
        v = states.reshape(shape)
        o = scratch.reshape(shape)
        src = (
            v[:, 0, :, 0, :],
            v[:, 0, :, 1, :],
            v[:, 1, :, 0, :],
            v[:, 1, :, 1, :],
        )
        dst = (
            o[:, 0, :, 0, :],
            o[:, 0, :, 1, :],
            o[:, 1, :, 0, :],
            o[:, 1, :, 1, :],
        )
        assert gate.sep_rows is not None
        for r_idx, entries in enumerate(gate.sep_rows):
            dest = dst[r_idx]
            if not entries:
                dest.fill(0.0)
                continue
            first = True
            for c_idx, coeff in entries:
                if first:
                    if coeff == 1.0:
                        np.copyto(dest, src[c_idx])
                    elif coeff == -1.0:
                        np.negative(src[c_idx], out=dest)
                    else:
                        np.multiply(src[c_idx], coeff, out=dest)
                    first = False
                else:
                    if coeff == 1.0:
                        dest += src[c_idx]
                    elif coeff == -1.0:
                        dest -= src[c_idx]
                    else:
                        dest += coeff * src[c_idx]
        return scratch, states

    # 3Q+ general fallback
    st_bn = np.ascontiguousarray(states.T)
    res_bn = _apply_numpy(st_bn, gate.mat, gate.wires, n_qubits)
    np.copyto(scratch, res_bn.T)
    return scratch, states


def _apply_pauli_1q_subset_nb(
    states: np.ndarray, idx: np.ndarray, wire: int, pauli_code: int, n_qubits: int
) -> None:
    """Apply Pauli X(1), Y(2), or Z(3) in-place to trajectory columns idx on (2^n, B)."""
    b = states.shape[1]
    left = 1 << wire
    right = 1 << (n_qubits - 1 - wire)
    v = states.reshape(left, 2, right, b)
    if pauli_code == 3:  # Z
        if idx.size * 4 >= b:
            signs = np.ones(b, dtype=np.float64)
            signs[idx] = -1.0
            v[:, 1, :, :] *= signs
        else:
            v[:, 1, :, idx] *= -1.0
    elif pauli_code == 1:  # X
        s0 = v[:, 0, :, idx]
        v[:, 0, :, idx] = v[:, 1, :, idx]
        v[:, 1, :, idx] = s0
    elif pauli_code == 2:  # Y: [[0, -1j], [1j, 0]]
        s0 = v[:, 0, :, idx]
        s1 = v[:, 1, :, idx]
        v[:, 0, :, idx] = -1.0j * s1
        v[:, 1, :, idx] = 1.0j * s0


def _apply_2q_mat_nb(
    sub: np.ndarray,
    mat: np.ndarray,
    mat_real: np.ndarray | None,
    q0: int,
    q1: int,
    n_qubits: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a 4x4 matrix in ascending (q0, q1) order to (2^n, m) states."""
    m = sub.shape[1]
    if q1 == q0 + 1:
        left = 1 << q0
        if mat_real is not None:
            right_2m = (1 << (n_qubits - 2 - q0)) * (2 * m)
            if out is not None:
                np.matmul(
                    mat_real,
                    sub.view(np.float64).reshape(left, 4, right_2m),
                    out=out.view(np.float64).reshape(left, 4, right_2m),
                )
                return out
            res = np.empty_like(sub)
            np.matmul(
                mat_real,
                sub.view(np.float64).reshape(left, 4, right_2m),
                out=res.view(np.float64).reshape(left, 4, right_2m),
            )
            return res
        right_m = (1 << (n_qubits - 2 - q0)) * m
        if out is not None:
            np.matmul(mat, sub.reshape(left, 4, right_m), out=out.reshape(left, 4, right_m))
            return out
        return np.matmul(mat, sub.reshape(left, 4, right_m)).reshape(sub.shape)
    shape = (1 << q0, 2, 1 << (q1 - q0 - 1), 2, (1 << (n_qubits - 1 - q1)) * m)
    v = sub.reshape(shape)
    res = out if out is not None else np.empty_like(sub)
    o = res.reshape(shape)
    src = (v[:, 0, :, 0, :], v[:, 0, :, 1, :], v[:, 1, :, 0, :], v[:, 1, :, 1, :])
    dst = (o[:, 0, :, 0, :], o[:, 0, :, 1, :], o[:, 1, :, 0, :], o[:, 1, :, 1, :])
    for r in range(4):
        dest = dst[r]
        first = True
        for c in range(4):
            coeff = mat[r, c]
            if coeff == 0.0:
                continue
            if first:
                np.multiply(src[c], coeff, out=dest)
                first = False
            else:
                dest += coeff * src[c]
        if first:
            dest.fill(0.0)
    return res


def _apply_kraus_1q_subset_into_nb(
    src_states: np.ndarray,
    dst_states: np.ndarray,
    idx: np.ndarray,
    kop: _CompiledKrausOp1Q,
    inv_norm: np.ndarray,
    left: int,
    right: int,
) -> None:
    """Apply 1Q Kraus operator kop to columns idx of src_states and store into dst_states."""
    b = src_states.shape[1]
    if kop.kind == "diag":
        sv = src_states.reshape(left, 2, right, b)
        dv = dst_states.reshape(left, 2, right, b)
        sc = inv_norm[:, None, None]
        if kop.d0 == 0.0:
            dv[:, 0, :, idx] = 0.0
        else:
            dv[:, 0, :, idx] = sv[:, 0, :, idx] * (kop.d0 * sc)
        if kop.d1 == 0.0:
            dv[:, 1, :, idx] = 0.0
        else:
            dv[:, 1, :, idx] = sv[:, 1, :, idx] * (kop.d1 * sc)
        return
    if kop.kind == "upper":
        sv = src_states.reshape(left, 2, right, b)
        dv = dst_states.reshape(left, 2, right, b)
        dv[:, 0, :, idx] = sv[:, 1, :, idx] * (kop.d0 * inv_norm)[:, None, None]
        dv[:, 1, :, idx] = 0.0
        return
    if kop.kind == "lower":
        sv = src_states.reshape(left, 2, right, b)
        dv = dst_states.reshape(left, 2, right, b)
        dv[:, 1, :, idx] = sv[:, 0, :, idx] * (kop.d1 * inv_norm)[:, None, None]
        dv[:, 0, :, idx] = 0.0
        return
    sub = np.ascontiguousarray(src_states[:, idx])
    m = idx.size
    if kop.kind == "real":
        evolved = np.empty_like(sub)
        np.matmul(
            kop.mat_real,
            sub.view(np.float64).reshape(left, 2, right * 2 * m),
            out=evolved.view(np.float64).reshape(left, 2, right * 2 * m),
        )
    else:
        evolved = np.matmul(kop.mat, sub.reshape(left, 2, right * m)).reshape(
            src_states.shape[0], m
        )
    evolved *= inv_norm
    dst_states[:, idx] = evolved


def _apply_channel_nb(
    states: np.ndarray,
    scratch: np.ndarray,
    prob_buf: np.ndarray,
    ch: _CompiledChannel,
    u: np.ndarray,
    n_qubits: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a compiled noise channel to (2^n, B) states."""
    kind = ch.kind
    if kind == "noop":
        return states, scratch

    b = states.shape[1]

    if kind == "pauli_1q":
        idx = np.flatnonzero(u < ch.p)
        if idx.size:
            _apply_pauli_1q_subset_nb(states, idx, ch.wires[0], ch.pauli_code, n_qubits)
        return states, scratch

    if kind == "depol_1q":
        p = ch.p
        w = ch.wires[0]
        p_third = p / 3.0
        p_two_thirds = (2.0 * p) / 3.0
        idx_x = np.flatnonzero(u < p_third)
        if idx_x.size:
            _apply_pauli_1q_subset_nb(states, idx_x, w, 1, n_qubits)
        idx_y = np.flatnonzero((u >= p_third) & (u < p_two_thirds))
        if idx_y.size:
            _apply_pauli_1q_subset_nb(states, idx_y, w, 2, n_qubits)
        idx_z = np.flatnonzero((u >= p_two_thirds) & (u < p))
        if idx_z.size:
            _apply_pauli_1q_subset_nb(states, idx_z, w, 3, n_qubits)
        return states, scratch

    if kind == "depol_2q":
        p = ch.p
        active = np.flatnonzero(u < p)
        if not active.size:
            return states, scratch
        choice = np.minimum((u[active] / p * 15.0).astype(np.int64), 14)
        pa = _DEPOL2Q_PA[choice]
        pb = _DEPOL2Q_PB[choice]
        w0, w1 = ch.wires
        for code in (1, 2, 3):
            idx0 = active[pa == code]
            if idx0.size:
                _apply_pauli_1q_subset_nb(states, idx0, w0, code, n_qubits)
        for code in (1, 2, 3):
            idx1 = active[pb == code]
            if idx1.size:
                _apply_pauli_1q_subset_nb(states, idx1, w1, code, n_qubits)
        return states, scratch

    if kind == "amp_damp":
        q = ch.wires[0]
        gamma = ch.p
        left = 1 << q
        right = 1 << (n_qubits - 1 - q)
        np.multiply(states.real, states.real, out=prob_buf)
        prob_buf += states.imag * states.imag
        p01 = prob_buf.reshape(left, 2, right, b).sum(axis=0).sum(axis=1)
        p0_raw, p1_raw = p01[0], p01[1]
        p1_prob = np.clip(gamma * p1_raw / np.maximum(p0_raw + p1_raw, eps), 0.0, 1.0)
        no_jump_norm_sq = p0_raw + (1.0 - gamma) * p1_raw
        jump = (u < p1_prob) | ((no_jump_norm_sq <= eps) & (p1_raw > 0.0))
        view = states.reshape(left, 2, right, b)
        if np.any(jump):
            inv_sq = np.where(jump, 1.0, 1.0 / np.sqrt(np.maximum(no_jump_norm_sq, eps)))
            s1_scale = np.where(jump, 1.0, inv_sq * ch.sqrt_1mp)
            view[:, 0, :, :] *= inv_sq
            view[:, 1, :, :] *= s1_scale
            idx = np.flatnonzero(jump)
            j_scale = (1.0 / np.sqrt(np.maximum(p1_raw[idx], eps)))[:, None, None]
            view[:, 0, :, idx] = view[:, 1, :, idx] * j_scale
            view[:, 1, :, idx] = 0.0
        else:
            inv_sq = 1.0 / np.sqrt(np.maximum(no_jump_norm_sq, eps))
            view[:, 0, :, :] *= inv_sq
            view[:, 1, :, :] *= inv_sq * ch.sqrt_1mp
        return states, scratch

    if kind == "phase_damp_nu":
        q = ch.wires[0]
        p = ch.p
        left = 1 << q
        right = 1 << (n_qubits - 1 - q)
        np.multiply(states.real, states.real, out=prob_buf)
        prob_buf += states.imag * states.imag
        p01 = prob_buf.reshape(left, 2, right, b).sum(axis=0).sum(axis=1)
        p0_raw, p1_raw = p01[0], p01[1]
        p_k0_raw = p0_raw + (1.0 - p) * p1_raw
        p_k1_raw = p * p1_raw
        tot = np.maximum(p0_raw + p1_raw, eps)
        p_k0 = p_k0_raw / tot
        jump = (u >= p_k0) & (p_k1_raw > 0.0)
        view = states.reshape(left, 2, right, b)
        if np.any(jump):
            inv_sq = np.where(jump, 1.0, 1.0 / np.sqrt(np.maximum(p_k0_raw, eps)))
            s1_scale = np.where(jump, 1.0, inv_sq * ch.sqrt_1mp)
            view[:, 0, :, :] *= inv_sq
            view[:, 1, :, :] *= s1_scale
            idx = np.flatnonzero(jump)
            j_scale = (1.0 / np.sqrt(np.maximum(p1_raw[idx], eps)))[:, None, None]
            view[:, 0, :, idx] = 0.0
            view[:, 1, :, idx] *= j_scale
        else:
            inv_sq = 1.0 / np.sqrt(np.maximum(p_k0_raw, eps))
            view[:, 0, :, :] *= inv_sq
            view[:, 1, :, :] *= inv_sq * ch.sqrt_1mp
        return states, scratch

    if kind == "kraus_1q":
        assert ch.k_ops_1q is not None and ch.m_mat is not None
        q = ch.wires[0]
        left = 1 << q
        right = 1 << (n_qubits - 1 - q)
        r = len(ch.k_ops_1q)
        if ch.m_is_diag:
            np.multiply(states.real, states.real, out=prob_buf)
            prob_buf += states.imag * states.imag
            p01 = prob_buf.reshape(left, 2, right, b).sum(axis=0).sum(axis=1)
            raw_probs = np.maximum(p01.T @ ch.m_mat.T, 0.0)
        else:
            v = states.reshape(left, 2, right, b)
            s0 = v[:, 0, :, :]
            s1 = v[:, 1, :, :]
            rho00 = (s0.real * s0.real + s0.imag * s0.imag).sum(axis=(0, 1))
            rho11 = (s1.real * s1.real + s1.imag * s1.imag).sum(axis=(0, 1))
            rho01_re = (s0.real * s1.real + s0.imag * s1.imag).sum(axis=(0, 1))
            rho01_im = (s0.imag * s1.real - s0.real * s1.imag).sum(axis=(0, 1))
            rho_vec = np.column_stack((rho00, rho11, rho01_re, rho01_im))
            raw_probs = np.maximum(rho_vec @ ch.m_mat.T, 0.0)

        probs = raw_probs / np.maximum(raw_probs.sum(axis=1, keepdims=True), eps)
        has_pos = probs > 0.0
        last_nz = np.where(
            np.any(has_pos, axis=1),
            r - 1 - np.argmax(has_pos[:, ::-1], axis=1),
            0,
        )
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        chosen = np.minimum((u[:, None] >= cdf).sum(axis=1), last_nz)

        counts = np.bincount(chosen, minlength=r)
        dom_k = int(np.argmax(counts))
        dom_op = ch.k_ops_1q[dom_k]
        all_dom = int(counts[dom_k]) == b

        if dom_op.kind == "diag":
            view = states.reshape(left, 2, right, b)
            if all_dom:
                inv_sq = 1.0 / np.sqrt(np.maximum(raw_probs[:, dom_k], eps))
                if dom_op.d0 == 0.0:
                    view[:, 0, :, :] = 0.0
                else:
                    view[:, 0, :, :] *= dom_op.d0 * inv_sq
                if dom_op.d1 == 0.0:
                    view[:, 1, :, :] = 0.0
                else:
                    view[:, 1, :, :] *= dom_op.d1 * inv_sq
                return states, scratch
            is_other = chosen != dom_k
            inv_sq_dom = np.where(
                is_other, 1.0, 1.0 / np.sqrt(np.maximum(raw_probs[:, dom_k], eps))
            )
            s0_sc = np.where(is_other, 1.0, dom_op.d0 * inv_sq_dom)
            s1_sc = np.where(is_other, 1.0, dom_op.d1 * inv_sq_dom)
            view[:, 0, :, :] *= s0_sc
            view[:, 1, :, :] *= s1_sc
            for k_idx in range(r):
                if k_idx == dom_k or counts[k_idx] == 0:
                    continue
                idx = np.flatnonzero(chosen == k_idx)
                inv_n = 1.0 / np.sqrt(np.maximum(raw_probs[idx, k_idx], eps))
                _apply_kraus_1q_subset_into_nb(
                    states, states, idx, ch.k_ops_1q[k_idx], inv_n, left, right
                )
            return states, scratch

        # Apply dominant branch into scratch across the entire batch, then patch minority branches
        if dom_op.kind == "real":
            np.matmul(
                dom_op.mat_real,
                states.view(np.float64).reshape(left, 2, right * 2 * b),
                out=scratch.view(np.float64).reshape(left, 2, right * 2 * b),
            )
        else:
            np.matmul(
                dom_op.mat,
                states.reshape(left, 2, right * b),
                out=scratch.reshape(left, 2, right * b),
            )
        if all_dom:
            scratch *= 1.0 / np.sqrt(np.maximum(raw_probs[:, dom_k], eps))
            return scratch, states
        inv_dom = np.where(
            chosen == dom_k, 1.0 / np.sqrt(np.maximum(raw_probs[:, dom_k], eps)), 1.0
        )
        scratch *= inv_dom
        for k_idx in range(r):
            if k_idx == dom_k or counts[k_idx] == 0:
                continue
            idx = np.flatnonzero(chosen == k_idx)
            inv_n = 1.0 / np.sqrt(np.maximum(raw_probs[idx, k_idx], eps))
            _apply_kraus_1q_subset_into_nb(
                states, scratch, idx, ch.k_ops_1q[k_idx], inv_n, left, right
            )
        return scratch, states

    if kind == "kraus_2q":
        assert ch.k_stack is not None and ch.k_real_2q is not None and ch.m_mat is not None
        q0, q1 = ch.wires
        r = ch.k_stack.shape[0]
        if q1 == q0 + 1:
            left = 1 << q0
            right = 1 << (n_qubits - 2 - q0)
            if ch.m_is_diag:
                np.multiply(states.real, states.real, out=prob_buf)
                prob_buf += states.imag * states.imag
                p03 = prob_buf.reshape(left, 4, right, b).sum(axis=0).sum(axis=1)
                raw_probs = np.maximum(p03.T @ ch.m_mat.T, 0.0)
            else:
                v = states.reshape(left, 4, right, b)
                slices = [v[:, i, :, :] for i in range(4)]
                cols = [
                    (sl.real * sl.real + sl.imag * sl.imag).sum(axis=(0, 1)) for sl in slices
                ]
                for i in range(4):
                    si = slices[i]
                    for j in range(i + 1, 4):
                        sj = slices[j]
                        cols.append((si.real * sj.real + si.imag * sj.imag).sum(axis=(0, 1)))
                        cols.append((si.imag * sj.real - si.real * sj.imag).sum(axis=(0, 1)))
                raw_probs = np.maximum(np.column_stack(cols) @ ch.m_mat.T, 0.0)
        else:
            shape = (1 << q0, 2, 1 << (q1 - q0 - 1), 2, 1 << (n_qubits - 1 - q1), b)
            if ch.m_is_diag:
                np.multiply(states.real, states.real, out=prob_buf)
                prob_buf += states.imag * states.imag
                pv = prob_buf.reshape(shape).sum(axis=(0, 2, 4)).reshape(4, b)
                raw_probs = np.maximum(pv.T @ ch.m_mat.T, 0.0)
            else:
                v = states.reshape(shape)
                slices = [
                    v[:, 0, :, 0, :, :],
                    v[:, 0, :, 1, :, :],
                    v[:, 1, :, 0, :, :],
                    v[:, 1, :, 1, :, :],
                ]
                cols = [
                    (sl.real * sl.real + sl.imag * sl.imag).sum(axis=(0, 1, 2)) for sl in slices
                ]
                for i in range(4):
                    si = slices[i]
                    for j in range(i + 1, 4):
                        sj = slices[j]
                        cols.append(
                            (si.real * sj.real + si.imag * sj.imag).sum(axis=(0, 1, 2))
                        )
                        cols.append(
                            (si.imag * sj.real - si.real * sj.imag).sum(axis=(0, 1, 2))
                        )
                raw_probs = np.maximum(np.column_stack(cols) @ ch.m_mat.T, 0.0)

        probs = raw_probs / np.maximum(raw_probs.sum(axis=1, keepdims=True), eps)
        has_pos = probs > 0.0
        last_nz = np.where(
            np.any(has_pos, axis=1),
            r - 1 - np.argmax(has_pos[:, ::-1], axis=1),
            0,
        )
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        chosen = np.minimum((u[:, None] >= cdf).sum(axis=1), last_nz)

        counts = np.bincount(chosen, minlength=r)
        dom_k = int(np.argmax(counts))
        _apply_2q_mat_nb(
            states, ch.k_stack[dom_k], ch.k_real_2q[dom_k], q0, q1, n_qubits, out=scratch
        )
        if int(counts[dom_k]) == b:
            scratch *= 1.0 / np.sqrt(np.maximum(raw_probs[:, dom_k], eps))
            return scratch, states
        inv_dom = np.where(
            chosen == dom_k, 1.0 / np.sqrt(np.maximum(raw_probs[:, dom_k], eps)), 1.0
        )
        scratch *= inv_dom
        for k_idx in range(r):
            if k_idx == dom_k or counts[k_idx] == 0:
                continue
            idx = np.flatnonzero(chosen == k_idx)
            sub = np.ascontiguousarray(states[:, idx])
            evolved = _apply_2q_mat_nb(
                sub, ch.k_stack[k_idx], ch.k_real_2q[k_idx], q0, q1, n_qubits
            )
            evolved *= 1.0 / np.sqrt(np.maximum(raw_probs[idx, k_idx], eps))
            scratch[:, idx] = evolved
        return scratch, states

    # 3Q+ general Kraus fallback
    assert ch.orig_spec is not None and ch.orig_spec.kraus_ops is not None
    ops = ch.orig_spec.kraus_ops
    st_bn = np.ascontiguousarray(states.T)
    r = len(ops)
    raw_probs = np.empty((b, r), dtype=np.float64)
    for k_idx, k_mat in enumerate(ops):
        cand = _apply_numpy(st_bn, k_mat, ch.wires, n_qubits)
        raw_probs[:, k_idx] = np.sum(cand.real * cand.real + cand.imag * cand.imag, axis=1)
    raw_probs = np.maximum(raw_probs, 0.0)
    probs = raw_probs / np.maximum(raw_probs.sum(axis=1, keepdims=True), eps)
    has_pos = probs > 0.0
    last_nz = np.where(
        np.any(has_pos, axis=1),
        r - 1 - np.argmax(has_pos[:, ::-1], axis=1),
        0,
    )
    cdf = np.cumsum(probs, axis=1)
    cdf[:, -1] = 1.0
    chosen = np.minimum((u[:, None] >= cdf).sum(axis=1), last_nz)
    for k_idx, k_mat in enumerate(ops):
        idx = np.flatnonzero(chosen == k_idx)
        if idx.size:
            sub = np.ascontiguousarray(st_bn[idx])
            evolved = _apply_numpy(sub, k_mat, ch.wires, n_qubits)
            inv_norm = 1.0 / np.sqrt(np.maximum(raw_probs[idx, k_idx], eps))[:, None]
            st_bn[idx] = evolved * inv_norm
    np.copyto(states, st_bn.T)
    return states, scratch


def _renormalize_nb(states: np.ndarray, prob_buf: np.ndarray, eps: float) -> None:
    np.multiply(states.real, states.real, out=prob_buf)
    prob_buf += states.imag * states.imag
    norms = np.sqrt(prob_buf.sum(axis=0))
    if np.any(norms < eps):
        raise FloatingPointError("Trajectory statevector norm collapsed below norm_eps.")
    states /= norms


class _CompiledObservables:
    """Precompiled batched expectation evaluator for (2^n, B) statevectors."""

    def __init__(
        self, observables: tuple[PauliString | Hamiltonian, ...], n_qubits: int
    ) -> None:
        self.n_obs = len(observables)
        self.n_qubits = n_qubits
        self.const_terms = np.zeros(self.n_obs, dtype=np.float64)

        diag_terms_by_obs: list[list[tuple[int, float]]] = [[] for _ in range(self.n_obs)]
        offdiag_map: dict[str, list[tuple[int, float]]] = {}

        for obs_idx, obs in enumerate(observables):
            terms = (obs,) if isinstance(obs, PauliString) else obs.terms
            for t in terms:
                c = float(t.coefficient)
                if c == 0.0:
                    continue
                p_str = t.paulis
                flip, sign = _masks(p_str[::-1])
                if flip == 0:
                    if sign == 0:
                        self.const_terms[obs_idx] += c
                    else:
                        diag_terms_by_obs[obs_idx].append((sign, c))
                else:
                    offdiag_map.setdefault(p_str, []).append((obs_idx, c))

        self.has_diag = any(diag_terms_by_obs)
        self.w_diag_dense: np.ndarray | None = None
        self.diag_single_z: list[tuple[int, list[tuple[int, float]]]] = []
        self.diag_multi_z: list[tuple[int, list[tuple[int, float]]]] = []

        if self.has_diag:
            if n_qubits <= _OBS_DENSE_QUBIT_LIMIT:
                dim = 1 << n_qubits
                index = np.arange(dim, dtype=np.int64)
                w_diag = np.zeros((self.n_obs, dim), dtype=np.float64)
                parity_cache: dict[int, np.ndarray] = {}
                for obs_idx, d_terms in enumerate(diag_terms_by_obs):
                    for sign, c in d_terms:
                        vec = parity_cache.get(sign)
                        if vec is None:
                            vec = np.where(_numpy_parity(index, sign), -1.0, 1.0)
                            parity_cache[sign] = vec
                        w_diag[obs_idx] += c * vec
                self.w_diag_dense = np.ascontiguousarray(w_diag, dtype=np.float64)
            else:
                sign_map: dict[int, list[tuple[int, float]]] = {}
                for obs_idx, d_terms in enumerate(diag_terms_by_obs):
                    for sign, c in d_terms:
                        sign_map.setdefault(sign, []).append((obs_idx, c))
                for sign, entries in sign_map.items():
                    if sign.bit_count() == 1:
                        wire = n_qubits - sign.bit_length()
                        self.diag_single_z.append((wire, entries))
                    else:
                        self.diag_multi_z.append((sign, entries))

        self.single_x: list[tuple[int, list[tuple[int, float]]]] = []
        self.single_y: list[tuple[int, list[tuple[int, float]]]] = []
        flip_groups: dict[int, list[tuple[int, int, list[tuple[int, float]]]]] = {}

        for p_str, entries in offdiag_map.items():
            flip, sign = _masks(p_str[::-1])
            y_cnt = p_str.count("Y")
            if flip.bit_count() == 1 and y_cnt == 0 and sign == 0:
                wire = n_qubits - flip.bit_length()
                self.single_x.append((wire, entries))
            elif flip.bit_count() == 1 and y_cnt == 1 and sign == flip:
                wire = n_qubits - flip.bit_length()
                self.single_y.append((wire, entries))
            else:
                flip_groups.setdefault(flip, []).append((sign, y_cnt, entries))

        self.dense_flip_groups: list[
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                np.ndarray | None,
                list[tuple[int, float, int]],
                list[tuple[int, float, int]],
            ]
        ] = []
        self.tiled_flip_groups: list[
            tuple[int, list[tuple[int, int, list[tuple[int, float]]]]]
        ] = []

        if n_qubits <= _OBS_DENSE_QUBIT_LIMIT:
            half_dim = 1 << (n_qubits - 1)
            base_idx = np.arange(half_dim, dtype=np.int64)
            for flip, items in flip_groups.items():
                pivot = 1 << (flip.bit_length() - 1)
                idx = ((base_idx & -pivot) << 1) | (base_idx & (pivot - 1))
                idx_flip = idx ^ flip
                re_rows: list[np.ndarray] = []
                re_meta: list[tuple[int, float, int]] = []
                im_rows: list[np.ndarray] = []
                im_meta: list[tuple[int, float, int]] = []
                for sign, y_cnt, entries in items:
                    scale = 2.0 * (-1.0 if (y_cnt & 2) else 1.0)
                    if y_cnt & 1:
                        scale = -scale
                    w = np.where(_numpy_parity(idx, sign), -scale, scale)
                    if y_cnt & 1:
                        row_id = len(im_rows)
                        im_rows.append(w)
                        for obs_idx, c in entries:
                            im_meta.append((obs_idx, c, row_id))
                    else:
                        row_id = len(re_rows)
                        re_rows.append(w)
                        for obs_idx, c in entries:
                            re_meta.append((obs_idx, c, row_id))
                w_re = np.ascontiguousarray(np.vstack(re_rows)) if re_rows else None
                w_im = np.ascontiguousarray(np.vstack(im_rows)) if im_rows else None
                self.dense_flip_groups.append((idx, idx_flip, w_re, w_im, re_meta, im_meta))
        else:
            for flip, items in flip_groups.items():
                self.tiled_flip_groups.append((flip, items))

    def evaluate_nb(self, states: np.ndarray, prob_buf: np.ndarray) -> np.ndarray:
        """Return (B, n_obs) float64 array of expectation values for (2^n, B) states."""
        b = states.shape[1]
        out = np.broadcast_to(self.const_terms[:, None], (self.n_obs, b)).copy()

        if self.has_diag:
            np.multiply(states.real, states.real, out=prob_buf)
            prob_buf += states.imag * states.imag
            if self.w_diag_dense is not None:
                out += self.w_diag_dense @ prob_buf
            else:
                for wire, entries in self.diag_single_z:
                    left = 1 << wire
                    right = 1 << (self.n_qubits - 1 - wire)
                    p01 = prob_buf.reshape(left, 2, right, b).sum(axis=0).sum(axis=1)
                    val = p01[0] - p01[1]
                    for obs_idx, c in entries:
                        out[obs_idx] += c * val
                if self.diag_multi_z:
                    dim = states.shape[0]
                    for start in range(0, dim, _OBS_TILE_SIZE):
                        end = min(dim, start + _OBS_TILE_SIZE)
                        idx = np.arange(start, end, dtype=np.int64)
                        p_tile = prob_buf[start:end]
                        for sign, entries in self.diag_multi_z:
                            w = np.where(_numpy_parity(idx, sign), -1.0, 1.0)
                            val = w @ p_tile
                            for obs_idx, c in entries:
                                out[obs_idx] += c * val

        for wire, entries in self.single_x:
            left = 1 << wire
            right = 1 << (self.n_qubits - 1 - wire)
            v = states.reshape(left, 2, right, b)
            s0, s1 = v[:, 0, :, :], v[:, 1, :, :]
            val = 2.0 * (s0.real * s1.real + s0.imag * s1.imag).sum(axis=(0, 1))
            for obs_idx, c in entries:
                out[obs_idx] += c * val

        for wire, entries in self.single_y:
            left = 1 << wire
            right = 1 << (self.n_qubits - 1 - wire)
            v = states.reshape(left, 2, right, b)
            s0, s1 = v[:, 0, :, :], v[:, 1, :, :]
            val = 2.0 * (s0.real * s1.imag - s0.imag * s1.real).sum(axis=(0, 1))
            for obs_idx, c in entries:
                out[obs_idx] += c * val

        for idx, idx_flip, w_re, w_im, re_meta, im_meta in self.dense_flip_groups:
            prod = np.conj(states[idx_flip]) * states[idx]
            if w_re is not None:
                vals_re = w_re @ prod.real
                for obs_idx, c, row_id in re_meta:
                    out[obs_idx] += c * vals_re[row_id]
            if w_im is not None:
                vals_im = w_im @ prod.imag
                for obs_idx, c, row_id in im_meta:
                    out[obs_idx] += c * vals_im[row_id]

        if self.tiled_flip_groups:
            half_dim = states.shape[0] >> 1
            for flip, items in self.tiled_flip_groups:
                pivot = 1 << (flip.bit_length() - 1)
                for start in range(0, half_dim, _OBS_TILE_SIZE):
                    end = min(half_dim, start + _OBS_TILE_SIZE)
                    base = np.arange(start, end, dtype=np.int64)
                    idx = ((base & -pivot) << 1) | (base & (pivot - 1))
                    prod = np.conj(states[idx ^ flip]) * states[idx]
                    for sign, y_cnt, entries in items:
                        scale = 2.0 * (-1.0 if (y_cnt & 2) else 1.0)
                        if y_cnt & 1:
                            w = np.where(_numpy_parity(idx, sign), scale, -scale)
                            val = w @ prod.imag
                        else:
                            w = np.where(_numpy_parity(idx, sign), -scale, scale)
                            val = w @ prod.real
                        for obs_idx, c in entries:
                            out[obs_idx] += c * val

        return out.T


class QuantumTrajectoryPlan:
    """Batched MCWF noisy simulator scaling to 16-22 qubits in O(B * 2^n) memory."""

    def __init__(
        self,
        circuit: Circuit,
        noise_model: NoiseModel | None,
        config: TrajectoryConfig | None = None,
    ) -> None:
        circ = as_ir_circuit(circuit)
        if circ.has_runtime_control or circ.has_effects:
            raise ValidationError(
                "QuantumTrajectoryPlan supports unitary circuits without runtime control/effects."
            )
        if circ.parameters:
            raise ValidationError("QuantumTrajectoryPlan requires bound numeric parameters.")
        if noise_model is None:
            noise_model = NoiseModel()
        elif not isinstance(noise_model, NoiseModel):
            raise ValidationError("noise_model must be a NoiseModel instance or None.")
        self.circuit = circ
        self.n_qubits = circ.num_qubits
        self.noise_model = noise_model
        self.config = config or TrajectoryConfig()

        state_bytes = 16 * (1 << self.n_qubits)
        budget_bytes = int(self.config.max_memory_mb * 1024 * 1024)
        if state_bytes > budget_bytes:
            raise ResourceError(
                f"{self.n_qubits}-qubit complex128 state ({state_bytes / (1024**2):.1f} MiB) "
                f"exceeds max_memory_mb={self.config.max_memory_mb:.1f}."
            )
        max_states = budget_bytes // state_bytes
        self.batch_size = max(1, min(self.config.max_batch_size, max_states))
        if self.config.antithetic and self.batch_size >= 2:
            self.batch_size -= self.batch_size % 2
        self._schedule_cache: (
            tuple[
                int,
                int,
                list[tuple[_CompiledGate, tuple[_CompiledChannel, ...]]],
                int,
            ]
            | None
        ) = None

    def _get_compiled_schedule(
        self,
    ) -> tuple[list[tuple[_CompiledGate, tuple[_CompiledChannel, ...]]], int]:
        circ_id = id(self.circuit)
        nm_id = id(self.noise_model)
        if (
            self._schedule_cache is not None
            and self._schedule_cache[0] == circ_id
            and self._schedule_cache[1] == nm_id
        ):
            return self._schedule_cache[2], self._schedule_cache[3]

        ops_helper = _TensorOps()
        schedule: list[tuple[_CompiledGate, tuple[_CompiledChannel, ...]]] = []
        n_noise_steps = 0
        for op in self.circuit.operations:
            if op.name.lower() == "barrier":
                continue
            wires = tuple(op.qubits)
            mat = np.ascontiguousarray(
                _gate_matrix(
                    op.name, [p.evaluate({}) for p in op.params], ops_helper, op.matrix
                ),
                dtype=np.complex128,
            )
            c_gate = _compile_gate(wires, mat)
            compiled_channels: list[_CompiledChannel] = []
            for ch in self.noise_model.channels_for(op.name, len(wires)):
                for target_wires in self._resolve_channel_targets(ch, wires):
                    compiled_channels.append(_compile_channel(ch, target_wires))
                    n_noise_steps += 1
            schedule.append((c_gate, tuple(compiled_channels)))

        self._schedule_cache = (circ_id, nm_id, schedule, n_noise_steps)
        return schedule, n_noise_steps

    def run(self, observables: Sequence[PauliString | Hamiltonian]) -> TrajectoryResult:
        if isinstance(observables, (str, bytes, Mapping, PauliString, Hamiltonian)):
            raise ValidationError(
                "observables must be a non-empty sequence of PauliString or Hamiltonian instances."
            )
        try:
            obs_tuple = tuple(observables)
        except TypeError as exc:
            raise ValidationError(
                "observables must be a non-empty sequence of PauliString or Hamiltonian instances."
            ) from exc
        if not obs_tuple:
            raise ValidationError("At least one observable is required.")
        for obs in obs_tuple:
            if isinstance(obs, PauliString):
                if len(obs.paulis) != self.n_qubits:
                    raise ValidationError(
                        f"PauliString length {len(obs.paulis)} != circuit n_qubits={self.n_qubits}."
                    )
            elif isinstance(obs, Hamiltonian):
                for t in obs.terms:
                    if len(t.paulis) != self.n_qubits:
                        raise ValidationError(
                            f"Hamiltonian term length {len(t.paulis)} != circuit "
                            f"n_qubits={self.n_qubits}."
                        )
            else:
                raise ValidationError(f"Unsupported observable type {type(obs).__name__}.")
        cfg = self.config
        n_obs = len(obs_tuple)
        ranges = np.array([_obs_spectral_range(o) for o in obs_tuple], dtype=np.float64)

        n_groups = cfg.n_trajectories // 2 if cfg.antithetic else cfg.n_trajectories
        seeds = np.random.SeedSequence(cfg.seed).spawn(n_groups)

        schedule, n_noise_steps = self._get_compiled_schedule()
        compiled_obs = _CompiledObservables(obs_tuple, self.n_qubits)

        mean = np.zeros(n_obs, dtype=np.float64)
        m2 = np.zeros(n_obs, dtype=np.float64)
        count = 0

        groups_per_batch = max(1, self.batch_size // 2) if cfg.antithetic else self.batch_size
        dim = 1 << self.n_qubits

        max_g = min(n_groups, groups_per_batch)
        if cfg.antithetic and self.batch_size == 1 and max_g == 1:
            max_b = 1
        else:
            max_b = 2 * max_g if cfg.antithetic else max_g
        states_buf = np.empty((dim, max_b), dtype=np.complex128)
        scratch_buf = np.empty((dim, max_b), dtype=np.complex128)
        prob_buf = np.empty((dim, max_b), dtype=np.float64)

        for start in range(0, n_groups, groups_per_batch):
            batch_seeds = seeds[start : start + groups_per_batch]
            vals = self._run_compiled_batch(
                batch_seeds,
                schedule,
                n_noise_steps,
                compiled_obs,
                states_buf,
                scratch_buf,
                prob_buf,
            )
            m_b = vals.shape[0]
            if count == 0:
                count = m_b
                mean = vals.mean(axis=0)
                diff_b = vals - mean
                m2 = np.sum(diff_b * diff_b, axis=0)
            else:
                mean_b = vals.mean(axis=0)
                diff_b = vals - mean_b
                m2_b = np.sum(diff_b * diff_b, axis=0)
                delta = mean_b - mean
                new_count = count + m_b
                mean = mean + delta * (m_b / new_count)
                m2 = m2 + m2_b + (delta * delta) * (count * m_b / new_count)
                count = new_count

        var = m2 / max(1, count - 1)
        std_err = np.sqrt(var / count)
        hoeff = ranges * math.sqrt(math.log(2.0 / cfg.delta) / (2.0 * count))
        if count >= 2:
            log_term = math.log(4.0 / cfg.delta)
            emp_bern = np.sqrt(2.0 * var * log_term / count) + (7.0 * ranges * log_term) / (
                3.0 * (count - 1)
            )
        else:
            emp_bern = np.full(n_obs, np.inf)

        return TrajectoryResult(
            expectations=mean,
            std_error=std_err,
            hoeffding_ci=hoeff,
            empirical_bernstein_ci=emp_bern,
            n_trajectories=cfg.n_trajectories,
            n_effective_samples=count,
            delta=cfg.delta,
            seed=cfg.seed,
        )

    @staticmethod
    def _resolve_channel_targets(ch: ChannelSpec, wires: tuple[int, ...]) -> list[tuple[int, ...]]:
        if ch.kind is ChannelKind.DEPOLARIZING_2Q:
            if len(wires) != 2:
                raise ValidationError("DEPOLARIZING_2Q channel requires a 2-qubit gate.")
            return [wires]
        if ch.kind is ChannelKind.CUSTOM_KRAUS:
            dim = int(ch.kraus_ops[0].shape[0])
            if dim == 2 and len(wires) > 1:
                return [(w,) for w in wires]
            if dim != (1 << len(wires)):
                raise ValidationError(
                    f"CUSTOM_KRAUS dimension {dim} is incompatible with {len(wires)}-qubit gate."
                )
            return [wires]
        return [(w,) for w in wires] if len(wires) > 1 else [wires]

    def _evolve_compiled_nb(
        self,
        states: np.ndarray,
        scratch: np.ndarray,
        prob_buf: np.ndarray,
        schedule: list[tuple[_CompiledGate, tuple[_CompiledChannel, ...]]],
        u_all: np.ndarray | None,
        compiled_obs: _CompiledObservables,
    ) -> np.ndarray:
        states.fill(0.0)
        states[0, :] = 1.0 + 0.0j
        n_qubits = self.n_qubits
        renorm_interval = self.config.renorm_interval
        eps = self.config.norm_eps
        non_unitary_jumps = 0
        noise_step = 0

        for gate, channels in schedule:
            states, scratch = _apply_gate_nb(states, scratch, gate, n_qubits)
            for ch in channels:
                u = u_all[noise_step]  # type: ignore[index]
                noise_step += 1
                states, scratch = _apply_channel_nb(
                    states, scratch, prob_buf, ch, u, n_qubits, eps
                )
                if ch.is_non_unitary and ch.kind != "noop":
                    non_unitary_jumps += 1
                    if non_unitary_jumps % renorm_interval == 0:
                        _renormalize_nb(states, prob_buf, eps)

        _renormalize_nb(states, prob_buf, eps)
        return compiled_obs.evaluate_nb(states, prob_buf)

    def _run_compiled_batch(
        self,
        group_seeds: Sequence[np.random.SeedSequence],
        schedule: list[tuple[_CompiledGate, tuple[_CompiledChannel, ...]]],
        n_noise_steps: int,
        compiled_obs: _CompiledObservables,
        states_buf: np.ndarray,
        scratch_buf: np.ndarray,
        prob_buf: np.ndarray,
    ) -> np.ndarray:
        antithetic = self.config.antithetic
        g = len(group_seeds)

        if antithetic and self.batch_size == 1 and g == 1:
            states = states_buf[:, :1]
            scratch = scratch_buf[:, :1]
            pbuf = prob_buf[:, :1]
            if n_noise_steps > 0:
                u0 = np.random.default_rng(group_seeds[0]).random(n_noise_steps)[:, None]
                u1 = np.nextafter(1.0, 0.0) - u0
            else:
                u0 = u1 = None
            s0 = self._evolve_compiled_nb(states, scratch, pbuf, schedule, u0, compiled_obs)[0]
            s1 = self._evolve_compiled_nb(states, scratch, pbuf, schedule, u1, compiled_obs)[0]
            return (0.5 * (s0 + s1))[None, :]

        b = 2 * g if antithetic else g
        if b == states_buf.shape[1]:
            states = states_buf
            scratch = scratch_buf
            pbuf = prob_buf
        else:
            states = np.empty((states_buf.shape[0], b), dtype=np.complex128)
            scratch = np.empty((states_buf.shape[0], b), dtype=np.complex128)
            pbuf = np.empty((states_buf.shape[0], b), dtype=np.float64)

        if n_noise_steps > 0:
            u_groups = np.empty((g, n_noise_steps), dtype=np.float64)
            for i, s in enumerate(group_seeds):
                u_groups[i] = np.random.default_rng(s).random(n_noise_steps)
            if antithetic:
                u_all = np.empty((n_noise_steps, b), dtype=np.float64)
                u_all[:, 0::2] = u_groups.T
                u_all[:, 1::2] = np.nextafter(1.0, 0.0) - u_groups.T
            else:
                u_all = np.ascontiguousarray(u_groups.T)
        else:
            u_all = None

        raw = self._evolve_compiled_nb(states, scratch, pbuf, schedule, u_all, compiled_obs)
        if antithetic:
            return 0.5 * (raw[0::2] + raw[1::2])
        return raw

    def _run_single_antithetic_half(
        self,
        rng: np.random.Generator,
        compiled_gates: list[tuple[str, tuple[int, ...], np.ndarray]],
        observables: tuple[PauliString | Hamiltonian, ...],
        *,
        complement: bool,
    ) -> np.ndarray:
        states = np.zeros((1, 1 << self.n_qubits), dtype=np.complex128)
        states[0, 0] = 1.0 + 0.0j
        jumps = 0
        for name, wires, mat in compiled_gates:
            states = _apply_numpy(states, mat, wires, self.n_qubits)
            for ch in self.noise_model.channels_for(name, len(wires)):
                for target_wires in self._resolve_channel_targets(ch, wires):
                    u_val = rng.random()
                    u = np.array(
                        [np.nextafter(1.0, 0.0) - u_val if complement else u_val], dtype=np.float64
                    )
                    if ch.is_unitary_mixture:
                        self._apply_unitary_mixture(states, target_wires, ch, u)
                    else:
                        self._apply_non_unitary_kraus(states, target_wires, ch, u)
                        jumps += 1
                        if jumps % self.config.renorm_interval == 0:
                            self._renormalize_batch(states)
        self._renormalize_batch(states)
        return np.array(
            [float(_expect_batch(states, obs)[0]) for obs in observables], dtype=np.float64
        )

    def _run_batch(
        self,
        group_seeds: Sequence[np.random.SeedSequence],
        compiled_gates: list[tuple[str, tuple[int, ...], np.ndarray]],
        observables: tuple[PauliString | Hamiltonian, ...],
    ) -> np.ndarray:
        schedule: list[tuple[_CompiledGate, tuple[_CompiledChannel, ...]]] = []
        n_noise_steps = 0
        for name, wires, mat in compiled_gates:
            c_gate = _compile_gate(wires, mat)
            compiled_channels: list[_CompiledChannel] = []
            for ch in self.noise_model.channels_for(name, len(wires)):
                for target_wires in self._resolve_channel_targets(ch, wires):
                    compiled_channels.append(_compile_channel(ch, target_wires))
                    n_noise_steps += 1
            schedule.append((c_gate, tuple(compiled_channels)))
        compiled_obs = _CompiledObservables(observables, self.n_qubits)
        g = len(group_seeds)
        b = (
            1
            if (self.config.antithetic and self.batch_size == 1 and g == 1)
            else (2 * g if self.config.antithetic else g)
        )
        dim = 1 << self.n_qubits
        return self._run_compiled_batch(
            group_seeds,
            schedule,
            n_noise_steps,
            compiled_obs,
            np.empty((dim, b), dtype=np.complex128),
            np.empty((dim, b), dtype=np.complex128),
            np.empty((dim, b), dtype=np.float64),
        )

    @staticmethod
    def _draw_uniforms(rngs: list[np.random.Generator], antithetic: bool) -> np.ndarray:
        u = np.fromiter((r.random() for r in rngs), dtype=np.float64, count=len(rngs))
        if not antithetic:
            return u
        out = np.empty(2 * len(rngs), dtype=np.float64)
        out[0::2] = u
        out[1::2] = np.nextafter(1.0, 0.0) - u
        return out

    def _apply_indexed_1q(
        self, states: np.ndarray, idx: np.ndarray, wire: int, mat: np.ndarray
    ) -> None:
        sub = np.ascontiguousarray(states[idx])
        states[idx] = _apply_numpy(sub, mat, (wire,), self.n_qubits)

    def _apply_unitary_mixture(
        self, states: np.ndarray, wires: tuple[int, ...], ch: ChannelSpec, u: np.ndarray
    ) -> None:
        p = ch.p
        if p == 0.0:
            return
        if ch.kind is ChannelKind.PHASE_DAMPING:
            p = 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - p)))
            kind = ChannelKind.PHASE_FLIP
        else:
            kind = ch.kind

        if kind in (ChannelKind.BIT_FLIP, ChannelKind.PHASE_FLIP, ChannelKind.BIT_PHASE_FLIP):
            pauli = {
                ChannelKind.BIT_FLIP: "X",
                ChannelKind.PHASE_FLIP: "Z",
                ChannelKind.BIT_PHASE_FLIP: "Y",
            }[kind]
            idx = np.flatnonzero(u < p)
            if idx.size:
                self._apply_indexed_1q(states, idx, wires[0], _PAULI_MATS[pauli])
        elif kind is ChannelKind.DEPOLARIZING_1Q:
            for k, pauli in enumerate(("X", "Y", "Z")):
                lo, hi = (k * p) / 3.0, ((k + 1) * p) / 3.0
                idx = np.flatnonzero((u >= lo) & (u < hi))
                if idx.size:
                    self._apply_indexed_1q(states, idx, wires[0], _PAULI_MATS[pauli])
        elif kind is ChannelKind.DEPOLARIZING_2Q:
            mask = u < p
            if not np.any(mask):
                return
            choice = np.minimum((u[mask] / p * 15.0).astype(np.int64), 14)
            active = np.flatnonzero(mask)
            pa = _DEPOL2Q_PA[choice]
            pb = _DEPOL2Q_PB[choice]
            code_to_p = (None, "X", "Y", "Z")
            for code in (1, 2, 3):
                idx0 = active[pa == code]
                if idx0.size:
                    self._apply_indexed_1q(states, idx0, wires[0], _PAULI_MATS[code_to_p[code]])
            for code in (1, 2, 3):
                idx1 = active[pb == code]
                if idx1.size:
                    self._apply_indexed_1q(states, idx1, wires[1], _PAULI_MATS[code_to_p[code]])
        else:
            raise ValidationError(f"Unsupported unitary-mixture channel kind: {ch.kind!r}")

    def _apply_non_unitary_kraus(
        self, states: np.ndarray, wires: tuple[int, ...], ch: ChannelSpec, u: np.ndarray
    ) -> None:
        eps = self.config.norm_eps
        if ch.kind is ChannelKind.AMPLITUDE_DAMPING:
            q = wires[0]
            gamma = ch.p
            if gamma == 0.0:
                return
            view = states.reshape(states.shape[0], 1 << q, 2, 1 << (self.n_qubits - 1 - q))
            p0_raw = np.sum(
                view[:, :, 0, :].real * view[:, :, 0, :].real
                + view[:, :, 0, :].imag * view[:, :, 0, :].imag,
                axis=(1, 2),
            )
            p1_raw = np.sum(
                view[:, :, 1, :].real * view[:, :, 1, :].real
                + view[:, :, 1, :].imag * view[:, :, 1, :].imag,
                axis=(1, 2),
            )
            p1_prob = np.clip(gamma * p1_raw / np.maximum(p0_raw + p1_raw, eps), 0.0, 1.0)
            no_jump_norm_sq = p0_raw + (1.0 - gamma) * p1_raw
            jump = (u < p1_prob) | ((no_jump_norm_sq <= eps) & (p1_raw > 0.0))
            no_jump = ~jump
            if np.any(jump):
                idx = np.flatnonzero(jump)
                scale = (1.0 / np.sqrt(np.maximum(p1_raw[idx], eps)))[:, None, None]
                view[idx, :, 0, :] = view[idx, :, 1, :] * scale
                view[idx, :, 1, :] = 0.0
            if np.any(no_jump):
                idx = np.flatnonzero(no_jump)
                inv_sq_p0 = (1.0 / np.sqrt(np.maximum(no_jump_norm_sq[idx], eps)))[:, None, None]
                view[idx, :, 0, :] *= inv_sq_p0
                view[idx, :, 1, :] *= inv_sq_p0 * math.sqrt(max(0.0, 1.0 - gamma))
            return

        if ch.kind is ChannelKind.CUSTOM_KRAUS:
            ops = ch.kraus_ops
        elif ch.kind is ChannelKind.PHASE_DAMPING:
            ops = (
                np.diag([1.0, math.sqrt(max(0.0, 1.0 - ch.p))]).astype(np.complex128),
                np.diag([0.0, math.sqrt(ch.p)]).astype(np.complex128),
            )
        else:
            raise ValidationError(f"Unsupported non-unitary channel kind: {ch.kind!r}")
        assert ops is not None
        b = states.shape[0]
        r = len(ops)
        probs = np.empty((b, r), dtype=np.float64)
        for k_idx, k_mat in enumerate(ops):
            cand = _apply_numpy(
                states, np.ascontiguousarray(k_mat, dtype=np.complex128), wires, self.n_qubits
            )
            probs[:, k_idx] = np.sum(cand.real * cand.real + cand.imag * cand.imag, axis=1)
        probs = np.maximum(probs, 0.0)
        probs /= np.maximum(probs.sum(axis=1, keepdims=True), eps)
        has_pos = probs > 0.0
        last_nz = np.where(
            np.any(has_pos, axis=1),
            r - 1 - np.argmax(has_pos[:, ::-1], axis=1),
            0,
        )
        cdf = np.cumsum(probs, axis=1)
        cdf[:, -1] = 1.0
        chosen = np.minimum((u[:, None] >= cdf).sum(axis=1), last_nz)
        for k_idx, k_mat in enumerate(ops):
            idx = np.flatnonzero(chosen == k_idx)
            if idx.size:
                sub = np.ascontiguousarray(states[idx])
                evolved = _apply_numpy(
                    sub, np.ascontiguousarray(k_mat, dtype=np.complex128), wires, self.n_qubits
                )
                inv_norm = 1.0 / np.sqrt(np.maximum(probs[idx, k_idx], eps))[:, None]
                states[idx] = evolved * inv_norm

    def _renormalize_batch(self, states: np.ndarray) -> None:
        norms = np.linalg.norm(states, axis=1, keepdims=True)
        if np.any(norms < self.config.norm_eps):
            raise FloatingPointError("Trajectory statevector norm collapsed below norm_eps.")
        states /= norms


__all__ = [
    "ChannelKind",
    "ChannelSpec",
    "NoiseModel",
    "QuantumTrajectoryPlan",
    "TrajectoryConfig",
    "TrajectoryResult",
]
