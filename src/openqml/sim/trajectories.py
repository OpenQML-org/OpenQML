"""Quantum Trajectory (Monte-Carlo Wavefunction / MCWF) noisy simulator.

Scales noisy simulation of quantum circuits to 16-22 qubits in O(B * 2^n) memory
(vs O(4^n) density matrices), reusing OpenQML's native C/NumPy statevector kernels,
antithetic pairing variance reduction, Welford online statistics, and rigorous
Hoeffding & Maurer-Pontil Empirical-Bernstein confidence bounds.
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
from .dense import _apply_numpy, _gate_matrix, _numpy_pauli_expectation, _TensorOps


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
    """Compute exact <psi_b|O|psi_b> for every trajectory row b."""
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

        # Pre-compute gate matrices once across all batches
        ops_helper = _TensorOps()
        compiled_gates = [
            (
                op.name,
                tuple(op.qubits),
                np.ascontiguousarray(
                    _gate_matrix(
                        op.name, [p.evaluate({}) for p in op.params], ops_helper, op.matrix
                    ),
                    dtype=np.complex128,
                ),
            )
            for op in self.circuit.operations
            if op.name.lower() != "barrier"
        ]

        mean = np.zeros(n_obs, dtype=np.float64)
        m2 = np.zeros(n_obs, dtype=np.float64)
        count = 0

        groups_per_batch = max(1, self.batch_size // 2) if cfg.antithetic else self.batch_size
        for start in range(0, n_groups, groups_per_batch):
            batch_seeds = seeds[start : start + groups_per_batch]
            vals = self._run_batch(batch_seeds, compiled_gates, obs_tuple)
            for row in vals:
                count += 1
                diff = row - mean
                mean += diff / count
                m2 += diff * (row - mean)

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
        antithetic = self.config.antithetic
        g = len(group_seeds)
        if antithetic and self.batch_size == 1 and g == 1:
            # Strict 1-statevector memory budget: run pair sequentially
            rng = np.random.default_rng(group_seeds[0])
            s0 = self._run_single_antithetic_half(
                rng, compiled_gates, observables, complement=False
            )
            rng_c = np.random.default_rng(group_seeds[0])
            s1 = self._run_single_antithetic_half(
                rng_c, compiled_gates, observables, complement=True
            )
            return (0.5 * (s0 + s1))[None, :]
        b = 2 * g if antithetic else g
        rngs = [np.random.default_rng(s) for s in group_seeds]

        states = np.zeros((b, 1 << self.n_qubits), dtype=np.complex128)
        states[:, 0] = 1.0 + 0.0j
        non_unitary_jumps = 0

        for name, wires, mat in compiled_gates:
            states = _apply_numpy(states, mat, wires, self.n_qubits)
            for ch in self.noise_model.channels_for(name, len(wires)):
                for target_wires in self._resolve_channel_targets(ch, wires):
                    u = self._draw_uniforms(rngs, antithetic)
                    if ch.is_unitary_mixture:
                        self._apply_unitary_mixture(states, target_wires, ch, u)
                    else:
                        self._apply_non_unitary_kraus(states, target_wires, ch, u)
                        non_unitary_jumps += 1
                        if non_unitary_jumps % self.config.renorm_interval == 0:
                            self._renormalize_batch(states)

        self._renormalize_batch(states)
        raw = np.column_stack([_expect_batch(states, obs) for obs in observables])
        if antithetic:
            return 0.5 * (raw[0::2] + raw[1::2])
        return raw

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
            for c in np.unique(choice):
                idx = active[choice == c]
                pa, pb = _PAULIS_2Q[int(c)]
                if pa != "I":
                    self._apply_indexed_1q(states, idx, wires[0], _PAULI_MATS[pa])
                if pb != "I":
                    self._apply_indexed_1q(states, idx, wires[1], _PAULI_MATS[pb])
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
            # Compute P_1(q) = sum_{bit q = 1} |psi_i|^2 directly via reshaped view
            view = states.reshape(states.shape[0], 1 << q, 2, 1 << (self.n_qubits - 1 - q))
            p0_raw = np.sum(view[:, :, 0, :].real ** 2 + view[:, :, 0, :].imag ** 2, axis=(1, 2))
            p1_raw = np.sum(view[:, :, 1, :].real ** 2 + view[:, :, 1, :].imag ** 2, axis=(1, 2))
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

        # General Kraus fallback (CUSTOM_KRAUS or explicit non-unitary PHASE_DAMPING)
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
        # Compute p_k = ||K_k |psi>||^2 for each trajectory
        b = states.shape[0]
        r = len(ops)
        probs = np.empty((b, r), dtype=np.float64)
        for k_idx, k_mat in enumerate(ops):
            cand = _apply_numpy(
                states, np.ascontiguousarray(k_mat, dtype=np.complex128), wires, self.n_qubits
            )
            probs[:, k_idx] = np.sum(cand.real**2 + cand.imag**2, axis=1)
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
