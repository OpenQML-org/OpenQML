"""Fault-tolerant quantum compilation: Magic State Distillation & Lattice Surgery.

Pure-NumPy implementation of:
- Magic state distillation factories:
  * 15-to-1 Bravyi-Kitaev protocol (exact cubic suppression p_out = 35 * p_in^3)
  * 20-to-4 Bravyi-Haah / Litinski triorthogonal protocol (p_out = 22 * p_in^2)
  * Multi-level cascaded distillation error recursion, footprint, and cycle modeling
- Pauli-Based Computation (PBC) / Lattice Surgery compiler on OpenQML native IR:
  * Exact GF(2) symplectic Clifford Pauli-frame tracking
  * Ross-Selinger / Solovay-Kitaev T-count estimation (3 * log2(1 / eps_synth))
  * Automatic minimum odd surface code distance search (d >= 3) under physical
    error rate p_phys, surface code threshold p_th, and target logical error rate
  * Full spacetime resource accounting (data + routing + magic-state factories,
    code cycles, spacetime volume, and estimated hardware wall-clock runtime)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit, Operation

__all__ = [
    "MagicStateFactorySpec",
    "LatticeSurgeryInstruction",
    "FTQCResourceReport",
    "LatticeSurgeryCompiler",
]

# Protocol & gate classification constants

_DISTILLATION_PROTOCOLS: dict[str, dict[str, float | int]] = {
    "15-to-1": {
        "inputs": 15,
        "outputs": 1,
        "coeff": 35.0,
        "exponent": 3,
        "threshold": 0.141,  # Bravyi-Kitaev (2005) 15-to-1 threshold
        "base_tiles": 11,  # Litinski (2019) compact 15-to-1 factory tiles
        "base_logical_cycles": 11,  # 11d surface code cycles per round
    },
    "20-to-4": {
        "inputs": 20,
        "outputs": 4,
        "coeff": 22.0,
        "exponent": 2,
        "threshold": 0.045,  # Bravyi-Haah / Litinski 20-to-4 threshold
        "base_tiles": 14,  # Litinski (2019) 20-to-4 factory tiles
        "base_logical_cycles": 11,  # 11d surface code cycles per 4 T states
    },
}

_CLIFFORD_GATES: frozenset[str] = frozenset(
    {"id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap"}
)
_EXPLICIT_T_GATES: frozenset[str] = frozenset({"t", "tdg"})
_SINGLE_QUBIT_ROTATIONS: frozenset[str] = frozenset({"rx", "ry", "rz", "p"})
_TWO_QUBIT_PAULI_ROTATIONS: frozenset[str] = frozenset({"rxx", "ryy", "rzz"})
_CONTROLLED_ROTATIONS: frozenset[str] = frozenset({"crx", "cry", "crz", "cp"})
_MULTI_T_FIXED_GATES: dict[str, int] = {
    "ccx": 7,  # Standard Clifford+T Toffoli decomposition
    "cswap": 7,  # Standard Clifford+T Fredkin decomposition
    "ch": 2,  # Controlled-Hadamard Clifford+T decomposition
}
_UNSUPPORTED_OPS: frozenset[str] = (
    frozenset(CHANNEL_GATES)
    | frozenset(LOOP_OPERATIONS)
    | frozenset({"if_else", "classical_set", "index_error", "unitary"})
)

_ANGLE_TOL = 1e-10
_SURFACE_CODE_PREFACTOR = 0.1  # Fowler et al. (2012) / Litinski (2019)


# Validation helpers


def _validate_int(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValidationError(f"{name} must be an integer; got {type(value).__name__}.")
    ival = int(value)
    if ival < minimum:
        raise ValidationError(f"{name} must be >= {minimum}; got {ival}.")
    return ival


def _validate_odd_distance(value: object, name: str = "code_distance") -> int:
    d = _validate_int(value, name, minimum=3)
    if d % 2 == 0:
        raise ValidationError(f"{name} must be an odd integer >= 3; got {d}.")
    return d


def _validate_probability(
    value: object,
    name: str,
    *,
    strict_lower: float = 0.0,
    strict_upper: float = 1.0,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValidationError(f"{name} must be a real number; got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValidationError(f"{name} must be finite; got {fval}.")
    if fval <= strict_lower or fval >= strict_upper:
        raise ValidationError(
            f"{name} must satisfy {strict_lower} < {name} < {strict_upper}; got {fval}."
        )
    return fval


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValidationError(f"{name} must be a real number; got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValidationError(f"{name} must be a finite positive float; got {fval}.")
    return fval


def _surface_code_logical_error_per_cycle(
    code_distance: int,
    physical_error_rate: float,
    threshold_error_rate: float,
) -> float:
    """Logical error probability per logical tile per surface code cycle."""
    ratio = physical_error_rate / threshold_error_rate
    exponent = (code_distance + 1) // 2
    return min(1.0, _SURFACE_CODE_PREFACTOR * (ratio**exponent))


def _compound_failure_probability(single_error: float, trials: int) -> float:
    """Numerically stable 1 - (1 - p)^N for small p and large N."""
    if trials <= 0 or single_error <= 0.0:
        return 0.0
    if single_error >= 1.0:
        return 1.0
    return float(-math.expm1(trials * math.log1p(-single_error)))


def _ross_selinger_t_count(synthesis_error_rate: float) -> int:
    """Estimate T-count for an arbitrary single-qubit rotation via Ross-Selinger 3*log2(1/eps)."""
    eps = _validate_probability(synthesis_error_rate, "synthesis_error_rate")
    return max(1, int(math.ceil(3.0 * math.log2(1.0 / eps))))


def _try_extract_constant_angle(op: Operation, param_index: int = 0) -> float | None:
    """Return constant float angle if the operation parameter has no free symbols."""
    if param_index >= len(op.params):
        return None
    expr = op.params[param_index]
    if expr.parameters:
        return None
    val = float(expr.evaluate({}))
    if not math.isfinite(val):
        raise ValidationError(f"Operation {op.name!r} has non-finite angle {val!r}.")
    return val


def _classify_angle(angle: float) -> str:
    """Classify a constant rotation angle as 'identity', 'pauli', 'clifford', 't_gate', or
    'continuous'.
    """
    two_pi = 2.0 * math.pi
    norm = angle % two_pi
    if min(norm, two_pi - norm) <= _ANGLE_TOL:
        return "identity"
    # Multiples of pi/2: even quarter-turns (pi) are Pauli, odd (pi/2, 3pi/2) are quarter-turn
    # Clifford
    quarter_turns = round(norm / (math.pi / 2.0))
    if abs(norm - quarter_turns * (math.pi / 2.0)) <= _ANGLE_TOL:
        return "pauli" if (quarter_turns % 2 == 0) else "clifford"
    # Odd multiples of pi/4 -> Clifford + single T/Tdg
    eighth_turns = round(norm / (math.pi / 4.0))
    if abs(norm - eighth_turns * (math.pi / 4.0)) <= _ANGLE_TOL:
        return "t_gate"
    return "continuous"


# Magic State Distillation Factory Specification


@dataclass(frozen=True)
class MagicStateFactorySpec:
    """Specification and analytical resource model for a magic state distillation factory.

    Supports:
    - ``"15-to-1"``: Bravyi-Kitaev [[15, 1, 3]] protocol with exact cubic
      error suppression ``p_out = 35 * p_in**3`` (and cascaded multi-level recursion).
    - ``"20-to-4"``: Bravyi-Haah / Litinski triorthogonal protocol with
      quadratic error suppression ``p_out = 22 * p_in**2``.
    """

    protocol: str = "15-to-1"
    input_error_rate: float = 1e-3
    code_distance: int = 15
    levels: int = 1
    num_factories: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.protocol, str) or self.protocol not in _DISTILLATION_PROTOCOLS:
            raise ValidationError(
                f"protocol must be one of {tuple(_DISTILLATION_PROTOCOLS)}; got {self.protocol!r}."
            )
        threshold = float(_DISTILLATION_PROTOCOLS[self.protocol]["threshold"])
        p_in = _validate_probability(
            self.input_error_rate,
            "input_error_rate",
            strict_lower=0.0,
            strict_upper=threshold,
        )
        d = _validate_odd_distance(self.code_distance, "code_distance")
        levels = _validate_int(self.levels, "levels", minimum=1)
        num_factories = _validate_int(self.num_factories, "num_factories", minimum=1)
        object.__setattr__(self, "input_error_rate", p_in)
        object.__setattr__(self, "code_distance", d)
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "num_factories", num_factories)

    @staticmethod
    def distill_error_rate(
        input_error_rate: float,
        *,
        protocol: str = "15-to-1",
        levels: int = 1,
    ) -> float:
        """Compute exact cascaded output T-state error rate after ``levels`` rounds.

        For ``"15-to-1"``: ``p_{k} = 35 * p_{k-1}^3``.
        For ``"20-to-4"``: ``p_{k} = 22 * p_{k-1}^2``.
        """
        if not isinstance(protocol, str) or protocol not in _DISTILLATION_PROTOCOLS:
            raise ValidationError(
                f"protocol must be one of {tuple(_DISTILLATION_PROTOCOLS)}; got {protocol!r}."
            )
        spec = _DISTILLATION_PROTOCOLS[protocol]
        threshold = float(spec["threshold"])
        p = _validate_probability(
            input_error_rate,
            "input_error_rate",
            strict_lower=0.0,
            strict_upper=threshold,
        )
        n_levels = _validate_int(levels, "levels", minimum=1)
        coeff = float(spec["coeff"])
        exponent = int(spec["exponent"])
        for _ in range(n_levels):
            p = coeff * (p**exponent)
        return float(p)

    @property
    def threshold(self) -> float:
        """Distillation error threshold below which error suppression holds."""
        return float(_DISTILLATION_PROTOCOLS[self.protocol]["threshold"])

    @property
    def inputs_per_round(self) -> int:
        return int(_DISTILLATION_PROTOCOLS[self.protocol]["inputs"])

    @property
    def outputs_per_round(self) -> int:
        return int(_DISTILLATION_PROTOCOLS[self.protocol]["outputs"])

    @property
    def level_error_rates(self) -> tuple[float, ...]:
        """Tuple (p_0, p_1, ..., p_L) of magic-state error rates across cascade levels."""
        spec = _DISTILLATION_PROTOCOLS[self.protocol]
        coeff = float(spec["coeff"])
        exponent = int(spec["exponent"])
        rates = [self.input_error_rate]
        p = self.input_error_rate
        for _ in range(self.levels):
            p = coeff * (p**exponent)
            rates.append(float(p))
        return tuple(rates)

    @property
    def output_error_rate(self) -> float:
        """Final distilled T-state error rate after all cascade levels."""
        return self.level_error_rates[-1]

    @property
    def output_fidelity(self) -> float:
        """Final distilled T-state fidelity (1 - output_error_rate)."""
        return float(1.0 - self.output_error_rate)

    @property
    def level_distances(self) -> tuple[int, ...]:
        """Odd surface code distances used at each distillation level (ending at code_distance)."""
        if self.levels == 1:
            return (self.code_distance,)
        distances: list[int] = []
        for idx in range(1, self.levels + 1):
            if idx == self.levels:
                d_l = self.code_distance
            else:
                scaled = int(round(self.code_distance * (0.4 + 0.6 * idx / self.levels)))
                d_l = max(3, min(self.code_distance, scaled | 1))
            distances.append(d_l)
        return tuple(distances)

    @property
    def physical_qubits_per_factory(self) -> int:
        """Physical qubit footprint of a single (possibly multi-level) distillation factory."""
        spec = _DISTILLATION_PROTOCOLS[self.protocol]
        base_tiles = int(spec["base_tiles"])
        fanin = max(1, int(math.ceil(self.inputs_per_round / self.outputs_per_round)))
        d_levels = self.level_distances
        total_qubits = 0
        for idx, d_l in enumerate(d_levels):
            # Lower levels run parallel sub-factories to feed the upper level without stalling
            sub_units = fanin ** (self.levels - 1 - idx)
            # Each rotated surface code patch of distance d uses 2 * d^2 physical qubits
            total_qubits += sub_units * base_tiles * (2 * d_l * d_l)
        return int(total_qubits)

    @property
    def physical_qubits(self) -> int:
        """Total physical qubits across all ``num_factories`` parallel factories."""
        return int(self.num_factories * self.physical_qubits_per_factory)

    @property
    def distillation_cycles(self) -> int:
        """Surface code cycles required for one complete distillation round."""
        base_logical = int(_DISTILLATION_PROTOCOLS[self.protocol]["base_logical_cycles"])
        return int(sum(base_logical * d_l for d_l in self.level_distances))

    @property
    def cycles_per_t_state(self) -> float:
        """Effective surface code cycles per distilled T state across all factories."""
        return float(self.distillation_cycles) / float(self.num_factories * self.outputs_per_round)

    def to_dict(self) -> dict[str, object]:
        return {
            "protocol": self.protocol,
            "input_error_rate": self.input_error_rate,
            "threshold": self.threshold,
            "code_distance": self.code_distance,
            "levels": self.levels,
            "num_factories": self.num_factories,
            "level_distances": list(self.level_distances),
            "level_error_rates": list(self.level_error_rates),
            "output_error_rate": self.output_error_rate,
            "output_fidelity": self.output_fidelity,
            "outputs_per_round": self.outputs_per_round,
            "physical_qubits_per_factory": self.physical_qubits_per_factory,
            "physical_qubits": self.physical_qubits,
            "distillation_cycles": self.distillation_cycles,
            "cycles_per_t_state": self.cycles_per_t_state,
        }


# Lattice Surgery Instruction & Resource Report


@dataclass(frozen=True)
class LatticeSurgeryInstruction:
    """Single Pauli-Based Computation (PBC) / Lattice Surgery instruction."""

    opcode: str
    pauli_string: str
    target_qubits: tuple[int, ...]
    t_count: int
    logical_cycles: int
    routing_tiles: int
    source_gate: str
    angle: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "opcode": self.opcode,
            "pauli_string": self.pauli_string,
            "target_qubits": list(self.target_qubits),
            "t_count": self.t_count,
            "logical_cycles": self.logical_cycles,
            "routing_tiles": self.routing_tiles,
            "source_gate": self.source_gate,
            "angle": self.angle,
        }


@dataclass(frozen=True)
class FTQCResourceReport:
    """Complete fault-tolerant Lattice Surgery compilation and resource report."""

    num_logical_qubits: int
    clifford_count: int
    t_count: int
    synthesized_t_count: int
    total_t_count: int
    continuous_rotation_count: int
    code_distance: int
    physical_error_rate: float
    threshold_error_rate: float
    target_logical_error_rate: float
    estimated_logical_error_rate: float
    synthesis_error_rate: float
    data_tiles: int
    routing_tiles: int
    data_physical_qubits: int
    routing_physical_qubits: int
    factory_physical_qubits: int
    total_physical_qubits: int
    total_code_cycles: int
    spacetime_volume: int
    estimated_runtime_seconds: float
    code_cycle_time_s: float
    magic_state_factory: MagicStateFactorySpec | None
    instructions: tuple[LatticeSurgeryInstruction, ...]
    gate_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "num_logical_qubits": self.num_logical_qubits,
            "clifford_count": self.clifford_count,
            "t_count": self.t_count,
            "synthesized_t_count": self.synthesized_t_count,
            "total_t_count": self.total_t_count,
            "continuous_rotation_count": self.continuous_rotation_count,
            "code_distance": self.code_distance,
            "physical_error_rate": self.physical_error_rate,
            "threshold_error_rate": self.threshold_error_rate,
            "target_logical_error_rate": self.target_logical_error_rate,
            "estimated_logical_error_rate": self.estimated_logical_error_rate,
            "synthesis_error_rate": self.synthesis_error_rate,
            "data_tiles": self.data_tiles,
            "routing_tiles": self.routing_tiles,
            "data_physical_qubits": self.data_physical_qubits,
            "routing_physical_qubits": self.routing_physical_qubits,
            "factory_physical_qubits": self.factory_physical_qubits,
            "total_physical_qubits": self.total_physical_qubits,
            "total_code_cycles": self.total_code_cycles,
            "spacetime_volume": self.spacetime_volume,
            "estimated_runtime_seconds": self.estimated_runtime_seconds,
            "code_cycle_time_s": self.code_cycle_time_s,
            "magic_state_factory": (
                self.magic_state_factory.to_dict() if self.magic_state_factory is not None else None
            ),
            "num_instructions": len(self.instructions),
            "gate_counts": dict(self.gate_counts),
        }


# Pure-NumPy GF(2) Symplectic Clifford Pauli-Frame Tracker


class _CliffordPauliFrame:
    """Tracks the accumulated Clifford frame C via signed conjugation P -> C^dagger P C.

    Row i (0 <= i < n) stores the conjugated image of X_i;
    Row n + i stores the conjugated image of Z_i.
    Columns 0..n-1 are X bits, columns n..2n-1 are Z bits (over GF(2)),
    and ``self.signs[row]`` (0 for +1, 1 for -1) tracks the Aaronson-Gottesman
    sign bit under the convention P(x, z, r) = (-1)^r prod_j i^{x_j z_j} X_j^{x_j} Z_j^{z_j}.
    """

    def __init__(self, num_qubits: int) -> None:
        self.n = num_qubits
        self.tableau = np.eye(2 * num_qubits, dtype=np.uint8)
        self.signs = np.zeros(2 * num_qubits, dtype=np.uint8)

    @staticmethod
    def _pauli_mul_i_exp(vec_a: np.ndarray, vec_b: np.ndarray, n: int) -> int:
        """Return e in {0, 1, 2, 3} such that P(vec_a) P(vec_b) = i^e P(vec_a ^ vec_b)."""
        xa = vec_a[:n].astype(np.int64)
        za = vec_a[n:].astype(np.int64)
        xb = vec_b[:n].astype(np.int64)
        zb = vec_b[n:].astype(np.int64)
        xc = xa ^ xb
        zc = za ^ zb
        exp = int(np.sum(xa * za + xb * zb + 2 * za * xb - xc * zc))
        return exp & 3

    def _mul_rows(
        self,
        vec_a: np.ndarray,
        sign_a: int,
        vec_b: np.ndarray,
        sign_b: int,
        extra_i_power: int = 0,
    ) -> tuple[np.ndarray, int]:
        """Compute i^{extra_i_power} * (-1)^{sign_a} P(vec_a) * (-1)^{sign_b} P(vec_b)."""
        e = self._pauli_mul_i_exp(vec_a, vec_b, self.n)
        total_i = (extra_i_power + e + 2 * (int(sign_a) & 1) + 2 * (int(sign_b) & 1)) & 3
        return (vec_a ^ vec_b), (total_i >> 1) & 1

    def apply_x(self, q: int) -> None:
        self.signs[self.n + q] ^= 1

    def apply_y(self, q: int) -> None:
        self.signs[q] ^= 1
        self.signs[self.n + q] ^= 1

    def apply_z(self, q: int) -> None:
        self.signs[q] ^= 1

    def apply_h(self, q: int) -> None:
        n = self.n
        self.tableau[[q, n + q]] = self.tableau[[n + q, q]]
        self.signs[q], self.signs[n + q] = self.signs[n + q], self.signs[q]

    def apply_s(self, q: int) -> None:
        n = self.n
        # S^dag X S = -Y = -i X Z (extra_i_power = 3)
        vec, sign = self._mul_rows(
            self.tableau[q],
            int(self.signs[q]),
            self.tableau[n + q],
            int(self.signs[n + q]),
            extra_i_power=3,
        )
        self.tableau[q] = vec
        self.signs[q] = sign

    def apply_sdg(self, q: int) -> None:
        n = self.n
        # S X S^dag = +Y = +i X Z (extra_i_power = 1)
        vec, sign = self._mul_rows(
            self.tableau[q],
            int(self.signs[q]),
            self.tableau[n + q],
            int(self.signs[n + q]),
            extra_i_power=1,
        )
        self.tableau[q] = vec
        self.signs[q] = sign

    def apply_sx(self, q: int) -> None:
        self.apply_h(q)
        self.apply_s(q)
        self.apply_h(q)

    def apply_sxdg(self, q: int) -> None:
        self.apply_h(q)
        self.apply_sdg(q)
        self.apply_h(q)

    def apply_cx(self, control: int, target: int) -> None:
        n = self.n
        vec_x, sign_x = self._mul_rows(
            self.tableau[control],
            int(self.signs[control]),
            self.tableau[target],
            int(self.signs[target]),
        )
        vec_z, sign_z = self._mul_rows(
            self.tableau[n + control],
            int(self.signs[n + control]),
            self.tableau[n + target],
            int(self.signs[n + target]),
        )
        self.tableau[control] = vec_x
        self.signs[control] = sign_x
        self.tableau[n + target] = vec_z
        self.signs[n + target] = sign_z

    def apply_cz(self, a: int, b: int) -> None:
        n = self.n
        vec_a, sign_a = self._mul_rows(
            self.tableau[a],
            int(self.signs[a]),
            self.tableau[n + b],
            int(self.signs[n + b]),
        )
        vec_b, sign_b = self._mul_rows(
            self.tableau[n + a],
            int(self.signs[n + a]),
            self.tableau[b],
            int(self.signs[b]),
        )
        self.tableau[a] = vec_a
        self.signs[a] = sign_a
        self.tableau[b] = vec_b
        self.signs[b] = sign_b

    def apply_cy(self, control: int, target: int) -> None:
        self.apply_sdg(target)
        self.apply_cx(control, target)
        self.apply_s(target)

    def apply_swap(self, a: int, b: int) -> None:
        n = self.n
        self.tableau[[a, b]] = self.tableau[[b, a]]
        self.signs[a], self.signs[b] = self.signs[b], self.signs[a]
        self.tableau[[n + a, n + b]] = self.tableau[[n + b, n + a]]
        self.signs[n + a], self.signs[n + b] = self.signs[n + b], self.signs[n + a]

    def apply_iswap(self, a: int, b: int) -> None:
        self.apply_s(a)
        self.apply_s(b)
        self.apply_cz(a, b)
        self.apply_swap(a, b)

    def is_qubit_disentangled(self, q: int) -> bool:
        """Return True iff qubit q's X/Z images act only on q and no other qubit acts on q."""
        n = self.n
        for j in range(n):
            if j == q:
                continue
            if (
                self.tableau[q, j]
                or self.tableau[q, n + j]
                or self.tableau[n + q, j]
                or self.tableau[n + q, n + j]
            ):
                return False
            if (
                self.tableau[j, q]
                or self.tableau[j, n + q]
                or self.tableau[n + j, q]
                or self.tableau[n + j, n + q]
            ):
                return False
        return True

    def reset_qubit(self, q: int) -> None:
        """Reset a disentangled qubit's Pauli frame back to (+X_q, +Z_q)."""
        if not self.is_qubit_disentangled(q):
            raise ValidationError(
                f"Cannot compile reset on qubit {q}: qubit is entangled with another qubit "
                "in the Clifford Pauli frame (non-Clifford / measurement-conditioned reset)."
            )
        n = self.n
        self.tableau[q, :] = 0
        self.tableau[q, q] = 1
        self.signs[q] = 0
        self.tableau[n + q, :] = 0
        self.tableau[n + q, n + q] = 1
        self.signs[n + q] = 0

    def apply_clifford_gate(self, name: str, qubits: tuple[int, ...]) -> None:
        if name == "id":
            return
        if name == "x":
            self.apply_x(qubits[0])
        elif name == "y":
            self.apply_y(qubits[0])
        elif name == "z":
            self.apply_z(qubits[0])
        elif name == "h":
            self.apply_h(qubits[0])
        elif name == "s":
            self.apply_s(qubits[0])
        elif name == "sdg":
            self.apply_sdg(qubits[0])
        elif name == "sx":
            self.apply_sx(qubits[0])
        elif name == "sxdg":
            self.apply_sxdg(qubits[0])
        elif name == "cx":
            self.apply_cx(qubits[0], qubits[1])
        elif name == "cz":
            self.apply_cz(qubits[0], qubits[1])
        elif name == "cy":
            self.apply_cy(qubits[0], qubits[1])
        elif name == "swap":
            self.apply_swap(qubits[0], qubits[1])
        elif name == "iswap":
            self.apply_iswap(qubits[0], qubits[1])

    def conjugate_pauli(
        self, pauli_ops: tuple[tuple[int, str], ...]
    ) -> tuple[int, str, tuple[int, ...]]:
        """Conjugate a tensor product of single-qubit Paulis by the accumulated Clifford frame.

        Returns ``(sign, pauli_string, active_qubit_indices)`` where ``sign`` is ``+1`` or ``-1``
        satisfying ``C^dagger P C = sign * P'``.
        """
        n = self.n
        vec = np.zeros(2 * n, dtype=np.uint8)
        i_power = 0
        for q, axis in pauli_ops:
            if axis == "X":
                f_vec = self.tableau[q]
                f_sign = int(self.signs[q])
            elif axis == "Z":
                f_vec = self.tableau[n + q]
                f_sign = int(self.signs[n + q])
            elif axis == "Y":
                f_vec, f_sign = self._mul_rows(
                    self.tableau[q],
                    int(self.signs[q]),
                    self.tableau[n + q],
                    int(self.signs[n + q]),
                    extra_i_power=1,
                )
            else:
                continue
            e = self._pauli_mul_i_exp(vec, f_vec, n)
            i_power = (i_power + e + 2 * (f_sign & 1)) & 3
            vec = vec ^ f_vec
        sign = -1 if (i_power & 3) == 2 else 1
        x_bits = vec[:n]
        z_bits = vec[n:]
        chars: list[str] = []
        active: list[int] = []
        for idx in range(n):
            xb = int(x_bits[idx])
            zb = int(z_bits[idx])
            if xb == 0 and zb == 0:
                chars.append("I")
            elif xb == 1 and zb == 0:
                chars.append("X")
                active.append(idx)
            elif xb == 0 and zb == 1:
                chars.append("Z")
                active.append(idx)
            else:
                chars.append("Y")
                active.append(idx)
        return sign, "".join(chars), tuple(active)


# Lattice Surgery / PBC Compiler


class LatticeSurgeryCompiler:
    """Compile OpenQML circuits to Pauli-Based Computation / Lattice Surgery resources.

    Parameters
    ----------
    physical_error_rate : float, default=1e-3
        Physical two-qubit gate / measurement error rate ``p_phys``.
    threshold_error_rate : float, default=0.01
        Surface code error threshold ``p_th`` (typically ~1%).
    target_logical_error_rate : float, default=1e-6
        Upper bound ``eps_target`` on the total algorithm logical failure rate.
    synthesis_error_rate : float | None, default=None
        Per-rotation Clifford+T synthesis error ``eps_synth``. If ``None``,
        automatically budgeted from ``target_logical_error_rate`` and the number
        of continuous rotations in the circuit.
    distillation_protocol : str, default="15-to-1"
        Magic state distillation protocol (``"15-to-1"`` or ``"20-to-4"``).
    num_factories : int | None, default=None
        Fixed number of parallel magic state factories. If ``None``, defaults to
        1 factory (or scales automatically when ``auto_scale_factories=True``).
    auto_scale_factories : bool, default=False
        If True and ``num_factories`` is None, scales the number of parallel
        magic state factories to match logical consumption throughput.
    code_cycle_time_s : float, default=1e-6
        Duration of a single surface code stabilizer measurement cycle in seconds.
    max_code_distance : int, default=101
        Maximum odd surface code distance searched before raising ``ValidationError``.
    """

    def __init__(
        self,
        *,
        physical_error_rate: float = 1e-3,
        threshold_error_rate: float = 0.01,
        target_logical_error_rate: float = 1e-6,
        synthesis_error_rate: float | None = None,
        distillation_protocol: str = "15-to-1",
        num_factories: int | None = None,
        auto_scale_factories: bool = False,
        code_cycle_time_s: float = 1e-6,
        max_code_distance: int = 101,
    ) -> None:
        p_th = _validate_probability(threshold_error_rate, "threshold_error_rate")
        p_phys = _validate_probability(
            physical_error_rate,
            "physical_error_rate",
            strict_lower=0.0,
            strict_upper=p_th,
        )
        eps_target = _validate_probability(target_logical_error_rate, "target_logical_error_rate")
        eps_synth = (
            _validate_probability(synthesis_error_rate, "synthesis_error_rate")
            if synthesis_error_rate is not None
            else None
        )
        if (
            not isinstance(distillation_protocol, str)
            or distillation_protocol not in _DISTILLATION_PROTOCOLS
        ):
            raise ValidationError(
                f"distillation_protocol must be one of {tuple(_DISTILLATION_PROTOCOLS)}; "
                f"got {distillation_protocol!r}."
            )
        factory_threshold = float(_DISTILLATION_PROTOCOLS[distillation_protocol]["threshold"])
        if p_phys >= factory_threshold:
            raise ValidationError(
                f"physical_error_rate ({p_phys}) must be strictly below the "
                f"{distillation_protocol} distillation threshold ({factory_threshold})."
            )
        if num_factories is not None:
            num_factories = _validate_int(num_factories, "num_factories", minimum=1)
        if not isinstance(auto_scale_factories, bool):
            raise ValidationError("auto_scale_factories must be a bool.")
        cycle_time = _validate_positive_float(code_cycle_time_s, "code_cycle_time_s")
        max_d = _validate_odd_distance(max_code_distance, "max_code_distance")

        self.physical_error_rate = p_phys
        self.threshold_error_rate = p_th
        self.target_logical_error_rate = eps_target
        self.synthesis_error_rate = eps_synth
        self.distillation_protocol = distillation_protocol
        self.num_factories = num_factories
        self.auto_scale_factories = auto_scale_factories
        self.code_cycle_time_s = cycle_time
        self.max_code_distance = max_d

    def _count_continuous_rotations(self, circuit: Circuit) -> int:
        count = 0
        for op in circuit.operations:
            name = op.name
            if name in _SINGLE_QUBIT_ROTATIONS or name in _TWO_QUBIT_PAULI_ROTATIONS:
                angle = _try_extract_constant_angle(op, 0)
                if angle is None or _classify_angle(angle) == "continuous":
                    count += 1
            elif name in _CONTROLLED_ROTATIONS:
                angle = _try_extract_constant_angle(op, 0)
                if angle is None or _classify_angle(angle) in ("t_gate", "continuous"):
                    count += 3 if name == "cp" else 2
            elif name == "u":
                for idx in range(3):
                    angle = _try_extract_constant_angle(op, idx)
                    if angle is None or _classify_angle(angle) == "continuous":
                        count += 1
        return count

    def _lower_to_pbc(
        self,
        circuit: Circuit,
        eps_synth: float,
    ) -> tuple[
        tuple[LatticeSurgeryInstruction, ...],
        int,
        int,
        int,
        int,
        dict[str, int],
    ]:
        """Lower an OpenQML Circuit into Pauli-Based Computation lattice surgery instructions."""
        n = circuit.num_qubits
        frame = _CliffordPauliFrame(n)
        instructions: list[LatticeSurgeryInstruction] = []
        gate_counts: dict[str, int] = {}
        clifford_count = 0
        explicit_t_count = 0
        synthesized_t_count = 0
        continuous_rotation_count = 0
        t_per_rotation = _ross_selinger_t_count(eps_synth)

        def _routing_for_support(active: tuple[int, ...]) -> int:
            return max(1, len(active))

        def _emit_pauli_rotation(
            pauli_ops: tuple[tuple[int, str], ...],
            *,
            t_needed: int,
            source_gate: str,
            angle: float | None,
            opcode: str,
        ) -> None:
            sign, p_str, active = frame.conjugate_pauli(pauli_ops)
            signed_angle = None if angle is None else (-angle if sign == -1 else angle)
            # In Litinski PBC, a T injection requires 1 merge-and-split + auto-correction
            # (1 logical cycle per T state; +1 if Y-basis twist is present on any active qubit)
            has_y = "Y" in p_str
            cycles_per_step = 2 if has_y else 1
            logical_cycles = max(1, t_needed * cycles_per_step)
            instructions.append(
                LatticeSurgeryInstruction(
                    opcode=opcode,
                    pauli_string=p_str,
                    target_qubits=active,
                    t_count=t_needed,
                    logical_cycles=logical_cycles,
                    routing_tiles=_routing_for_support(active),
                    source_gate=source_gate,
                    angle=signed_angle,
                )
            )

        for op in circuit.operations:
            name = op.name
            if name in _UNSUPPORTED_OPS:
                raise ValidationError(
                    f"Operation {name!r} is not supported by LatticeSurgeryCompiler."
                )
            gate_counts[name] = gate_counts.get(name, 0) + 1

            if name == "barrier":
                continue

            if name in _CLIFFORD_GATES:
                clifford_count += 1
                frame.apply_clifford_gate(name, op.qubits)
                continue

            if name in _EXPLICIT_T_GATES:
                explicit_t_count += 1
                angle = math.pi / 4.0 if name == "t" else -math.pi / 4.0
                _emit_pauli_rotation(
                    ((op.qubits[0], "Z"),),
                    t_needed=1,
                    source_gate=name,
                    angle=angle,
                    opcode="MAGIC_STATE_INJECTION",
                )
                continue

            if name in _SINGLE_QUBIT_ROTATIONS:
                axis = {"rx": "X", "ry": "Y", "rz": "Z", "p": "Z"}[name]
                angle = _try_extract_constant_angle(op, 0)
                if angle is not None:
                    kind = _classify_angle(angle)
                    if kind == "identity":
                        continue
                    if kind == "pauli":
                        clifford_count += 1
                        frame.apply_clifford_gate(axis.lower(), (op.qubits[0],))
                        continue
                    if kind == "clifford":
                        clifford_count += 1
                        pos_quarter = math.remainder(angle, 2.0 * math.pi) > 0.0
                        if axis == "Z":
                            if pos_quarter:
                                frame.apply_s(op.qubits[0])
                            else:
                                frame.apply_sdg(op.qubits[0])
                        elif axis == "X":
                            if pos_quarter:
                                frame.apply_sx(op.qubits[0])
                            else:
                                frame.apply_sxdg(op.qubits[0])
                        else:
                            if pos_quarter:
                                # RY(+pi/2) = H Z
                                frame.apply_z(op.qubits[0])
                                frame.apply_h(op.qubits[0])
                            else:
                                # RY(-pi/2) = Z H
                                frame.apply_h(op.qubits[0])
                                frame.apply_z(op.qubits[0])
                        continue
                    if kind == "t_gate":
                        explicit_t_count += 1
                        _emit_pauli_rotation(
                            ((op.qubits[0], axis),),
                            t_needed=1,
                            source_gate=name,
                            angle=angle,
                            opcode="MAGIC_STATE_INJECTION",
                        )
                        continue
                continuous_rotation_count += 1
                synthesized_t_count += t_per_rotation
                _emit_pauli_rotation(
                    ((op.qubits[0], axis),),
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=angle,
                    opcode="SYNTHESIZED_ROTATION",
                )
                continue

            if name in _TWO_QUBIT_PAULI_ROTATIONS:
                axis = {"rxx": "X", "ryy": "Y", "rzz": "Z"}[name]
                angle = _try_extract_constant_angle(op, 0)
                if angle is not None:
                    kind = _classify_angle(angle)
                    if kind == "identity":
                        continue
                    if kind == "pauli":
                        clifford_count += 1
                        frame.apply_clifford_gate(axis.lower(), (op.qubits[0],))
                        frame.apply_clifford_gate(axis.lower(), (op.qubits[1],))
                        continue
                    if kind == "clifford":
                        clifford_count += 1
                        qa, qb = op.qubits[0], op.qubits[1]
                        pos_quarter = math.remainder(angle, 2.0 * math.pi) > 0.0
                        apply_phase = frame.apply_s if pos_quarter else frame.apply_sdg
                        if axis == "Z":
                            apply_phase(qa)
                            apply_phase(qb)
                            frame.apply_cz(qa, qb)
                        elif axis == "X":
                            frame.apply_h(qa)
                            frame.apply_h(qb)
                            apply_phase(qa)
                            apply_phase(qb)
                            frame.apply_cz(qa, qb)
                            frame.apply_h(qa)
                            frame.apply_h(qb)
                        else:
                            frame.apply_sdg(qa)
                            frame.apply_sdg(qb)
                            frame.apply_h(qa)
                            frame.apply_h(qb)
                            apply_phase(qa)
                            apply_phase(qb)
                            frame.apply_cz(qa, qb)
                            frame.apply_h(qa)
                            frame.apply_h(qb)
                            frame.apply_s(qa)
                            frame.apply_s(qb)
                        continue
                    if kind == "t_gate":
                        explicit_t_count += 1
                        _emit_pauli_rotation(
                            ((op.qubits[0], axis), (op.qubits[1], axis)),
                            t_needed=1,
                            source_gate=name,
                            angle=angle,
                            opcode="MAGIC_STATE_INJECTION",
                        )
                        continue
                continuous_rotation_count += 1
                synthesized_t_count += t_per_rotation
                _emit_pauli_rotation(
                    ((op.qubits[0], axis), (op.qubits[1], axis)),
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=angle,
                    opcode="SYNTHESIZED_ROTATION",
                )
                continue

            if name in _CONTROLLED_ROTATIONS:
                axis = {"crx": "X", "cry": "Y", "crz": "Z", "cp": "Z"}[name]
                angle = _try_extract_constant_angle(op, 0)
                kind = _classify_angle(angle) if angle is not None else "continuous"
                if kind == "identity":
                    # crx, cry, crz have 4*pi periodicity: angle == 2*pi (mod 4*pi) is Z_ctrl x I
                    if name != "cp" and angle is not None:
                        norm4 = angle % (4.0 * math.pi)
                        if abs(norm4 - 2.0 * math.pi) <= _ANGLE_TOL:
                            clifford_count += 1
                            frame.apply_z(op.qubits[0])
                    continue
                if kind == "pauli":
                    # Controlled-Pauli rotation at angle=pi (mod 2*pi) is purely Clifford
                    if name == "cp":
                        clifford_count += 1
                        frame.apply_cz(op.qubits[0], op.qubits[1])
                    else:
                        assert angle is not None
                        norm4 = angle % (4.0 * math.pi)
                        clifford_count += 2
                        # R_P(pi) = -i P => C-R_P(pi) = (Sdg x I) C_P;
                        # R_P(3*pi) = +i P => C-R_P(3*pi) = (S x I) C_P.
                        if abs(norm4 - math.pi) <= _ANGLE_TOL:
                            frame.apply_sdg(op.qubits[0])
                        else:
                            frame.apply_s(op.qubits[0])
                        if name == "crz":
                            frame.apply_cz(op.qubits[0], op.qubits[1])
                        elif name == "crx":
                            frame.apply_cx(op.qubits[0], op.qubits[1])
                        else:
                            frame.apply_cy(op.qubits[0], op.qubits[1])
                    continue
                clifford_count += 2  # Two CNOTs in standard controlled-rotation decomposition
                if kind == "clifford":
                    # angle = +-pi/2 => half-angles +-pi/4 are exact T/Tdg injections.
                    # cp(theta) = RZ_c(theta/2) RZ_t(theta/2) CX RZ_t(-theta/2) CX uses 3 T gates.
                    if name == "cp":
                        explicit_t_count += 3
                        _emit_pauli_rotation(
                            ((op.qubits[0], "Z"),),
                            t_needed=1,
                            source_gate=name,
                            angle=angle / 2.0,
                            opcode="MAGIC_STATE_INJECTION",
                        )
                    else:
                        explicit_t_count += 2
                    _emit_pauli_rotation(
                        ((op.qubits[1], axis),),
                        t_needed=1,
                        source_gate=name,
                        angle=angle / 2.0,
                        opcode="MAGIC_STATE_INJECTION",
                    )
                    if axis == "X":
                        frame.apply_cz(op.qubits[0], op.qubits[1])
                    else:
                        frame.apply_cx(op.qubits[0], op.qubits[1])
                    _emit_pauli_rotation(
                        ((op.qubits[1], axis),),
                        t_needed=1,
                        source_gate=name,
                        angle=-angle / 2.0,
                        opcode="MAGIC_STATE_INJECTION",
                    )
                    if axis == "X":
                        frame.apply_cz(op.qubits[0], op.qubits[1])
                    else:
                        frame.apply_cx(op.qubits[0], op.qubits[1])
                    continue
                if name == "cp":
                    continuous_rotation_count += 3
                    synthesized_t_count += 3 * t_per_rotation
                    _emit_pauli_rotation(
                        ((op.qubits[0], "Z"),),
                        t_needed=t_per_rotation,
                        source_gate=name,
                        angle=None if angle is None else angle / 2.0,
                        opcode="SYNTHESIZED_ROTATION",
                    )
                else:
                    continuous_rotation_count += 2
                    synthesized_t_count += 2 * t_per_rotation
                _emit_pauli_rotation(
                    ((op.qubits[1], axis),),
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=None if angle is None else angle / 2.0,
                    opcode="SYNTHESIZED_ROTATION",
                )
                if axis == "X":
                    frame.apply_cz(op.qubits[0], op.qubits[1])
                else:
                    frame.apply_cx(op.qubits[0], op.qubits[1])
                _emit_pauli_rotation(
                    ((op.qubits[1], axis),),
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=None if angle is None else -angle / 2.0,
                    opcode="SYNTHESIZED_ROTATION",
                )
                if axis == "X":
                    frame.apply_cz(op.qubits[0], op.qubits[1])
                else:
                    frame.apply_cx(op.qubits[0], op.qubits[1])
                continue

            if name == "u":
                # ZYZ Euler decomposition: u(theta, phi, lam) -> RZ(lam), RY(theta), RZ(phi)
                for idx, axis in ((2, "Z"), (0, "Y"), (1, "Z")):
                    angle = _try_extract_constant_angle(op, idx)
                    if angle is not None:
                        kind = _classify_angle(angle)
                        if kind == "identity":
                            continue
                        if kind == "pauli":
                            clifford_count += 1
                            frame.apply_clifford_gate(axis.lower(), (op.qubits[0],))
                            continue
                        if kind == "clifford":
                            clifford_count += 1
                            pos_quarter = math.remainder(angle, 2.0 * math.pi) > 0.0
                            if axis == "Z":
                                if pos_quarter:
                                    frame.apply_s(op.qubits[0])
                                else:
                                    frame.apply_sdg(op.qubits[0])
                            else:
                                if pos_quarter:
                                    frame.apply_z(op.qubits[0])
                                    frame.apply_h(op.qubits[0])
                                else:
                                    frame.apply_h(op.qubits[0])
                                    frame.apply_z(op.qubits[0])
                            continue
                        if kind == "t_gate":
                            explicit_t_count += 1
                            _emit_pauli_rotation(
                                ((op.qubits[0], axis),),
                                t_needed=1,
                                source_gate=name,
                                angle=angle,
                                opcode="MAGIC_STATE_INJECTION",
                            )
                            continue
                    continuous_rotation_count += 1
                    synthesized_t_count += t_per_rotation
                    _emit_pauli_rotation(
                        ((op.qubits[0], axis),),
                        t_needed=t_per_rotation,
                        source_gate=name,
                        angle=angle,
                        opcode="SYNTHESIZED_ROTATION",
                    )
                continue

            if name in _MULTI_T_FIXED_GATES:
                t_needed = _MULTI_T_FIXED_GATES[name]
                explicit_t_count += t_needed
                clifford_count += 6 if name in {"ccx", "cswap"} else 2
                pauli_ops = tuple((q, "Z") for q in op.qubits)
                _emit_pauli_rotation(
                    pauli_ops,
                    t_needed=t_needed,
                    source_gate=name,
                    angle=None,
                    opcode="MAGIC_STATE_INJECTION",
                )
                continue

            if name == "measure":
                _, p_str, active = frame.conjugate_pauli(((op.qubits[0], "Z"),))
                instructions.append(
                    LatticeSurgeryInstruction(
                        opcode="PAULI_MEASUREMENT",
                        pauli_string=p_str,
                        target_qubits=active,
                        t_count=0,
                        logical_cycles=1,
                        routing_tiles=_routing_for_support(active),
                        source_gate=name,
                        angle=None,
                    )
                )
                continue

            if name == "reset":
                q = op.qubits[0]
                if not frame.is_qubit_disentangled(q):
                    raise ValidationError(
                        f"Cannot compile reset on qubit {q}: qubit is entangled with another "
                        "qubit in the Clifford Pauli frame "
                        "(non-Clifford / measurement-conditioned reset)."
                    )
                _, p_str, active = frame.conjugate_pauli(((q, "Z"),))
                instructions.append(
                    LatticeSurgeryInstruction(
                        opcode="LOGICAL_RESET",
                        pauli_string=p_str,
                        target_qubits=active,
                        t_count=0,
                        logical_cycles=1,
                        routing_tiles=1,
                        source_gate=name,
                        angle=None,
                    )
                )
                frame.reset_qubit(q)
                continue

            raise ValidationError(f"Operation {name!r} is not supported by LatticeSurgeryCompiler.")

        # If the circuit had no explicit final measurements, append terminal PBC readout
        # for active logical qubits so the spacetime volume accounts for readout.
        if not any(inst.opcode == "PAULI_MEASUREMENT" for inst in instructions):
            for q in range(n):
                _, p_str, active = frame.conjugate_pauli(((q, "Z"),))
                instructions.append(
                    LatticeSurgeryInstruction(
                        opcode="PAULI_MEASUREMENT",
                        pauli_string=p_str,
                        target_qubits=active,
                        t_count=0,
                        logical_cycles=1,
                        routing_tiles=_routing_for_support(active),
                        source_gate="terminal_measure",
                        angle=None,
                    )
                )

        return (
            tuple(instructions),
            clifford_count,
            explicit_t_count,
            synthesized_t_count,
            continuous_rotation_count,
            gate_counts,
        )

    def _select_distillation_levels(self, total_t_count: int, magic_budget: float) -> int:
        """Find minimum cascade levels L >= 1 so total magic state error <= magic_budget."""
        if total_t_count <= 0:
            return 0
        for levels in range(1, 8):
            p_out = MagicStateFactorySpec.distill_error_rate(
                self.physical_error_rate,
                protocol=self.distillation_protocol,
                levels=levels,
            )
            p_magic_total = _compound_failure_probability(p_out, total_t_count)
            if p_magic_total <= magic_budget:
                return levels
        raise ValidationError(
            f"Unable to reach magic state error budget {magic_budget:.3e} for "
            f"{total_t_count} T states within 7 distillation levels."
        )

    def compile(self, circuit: Circuit) -> FTQCResourceReport:
        """Compile an OpenQML ``Circuit`` into a Lattice Surgery ``FTQCResourceReport``."""
        if not isinstance(circuit, Circuit):
            raise ValidationError(
                f"circuit must be an OpenQML Circuit; got {type(circuit).__name__}."
            )
        if circuit.num_qubits < 1:
            raise ValidationError("circuit must have at least 1 logical qubit.")

        # 1. Determine synthesis error budget
        est_rotations = self._count_continuous_rotations(circuit)
        if self.synthesis_error_rate is not None:
            eps_synth = self.synthesis_error_rate
        else:
            # Allocate 1/3 of target logical error budget to rotation synthesis
            eps_synth = min(0.1, self.target_logical_error_rate / (3.0 * max(1, est_rotations)))

        # 2. Lower circuit to Pauli-Based Computation / Lattice Surgery instructions
        (
            instructions,
            clifford_count,
            explicit_t_count,
            synthesized_t_count,
            continuous_rotation_count,
            gate_counts,
        ) = self._lower_to_pbc(circuit, eps_synth)

        total_t_count = explicit_t_count + synthesized_t_count
        num_logical_qubits = circuit.num_qubits

        p_synth = (
            _compound_failure_probability(eps_synth, continuous_rotation_count)
            if continuous_rotation_count > 0
            else 0.0
        )
        if continuous_rotation_count > 0 and p_synth >= self.target_logical_error_rate:
            raise ValidationError(
                f"Compounded rotation synthesis error ({p_synth:.3e} across "
                f"{continuous_rotation_count} continuous rotations at eps_synth={eps_synth:.3e}) "
                f"meets or exceeds target_logical_error_rate={self.target_logical_error_rate:.3e}."
            )

        # 3. Data & routing patch layout (Litinski compact data block)
        data_tiles = num_logical_qubits
        max_inst_routing = max((inst.routing_tiles for inst in instructions), default=1)
        routing_tiles = max((num_logical_qubits + 1) // 2 + 1, max_inst_routing)
        total_logical_cycles = max(1, sum(inst.logical_cycles for inst in instructions))

        # 4. Determine magic state distillation cascade depth (if T gates are needed)
        remaining_budget = (self.target_logical_error_rate - p_synth) / max(1e-300, 1.0 - p_synth)
        magic_budget = remaining_budget / 2.0
        distill_levels = self._select_distillation_levels(total_t_count, magic_budget)

        # 5. Search minimum odd surface code distance d >= 3 satisfying total logical failure <=
        # eps_target
        chosen_distance: int | None = None
        chosen_factory: MagicStateFactorySpec | None = None
        chosen_total_cycles = 0
        chosen_logical_error = 1.0

        for d in range(3, self.max_code_distance + 1, 2):
            circuit_code_cycles = total_logical_cycles * d
            if total_t_count > 0:
                if self.num_factories is not None:
                    n_factories = self.num_factories
                elif self.auto_scale_factories:
                    # Size factories so distillation throughput keeps up with circuit execution
                    probe = MagicStateFactorySpec(
                        protocol=self.distillation_protocol,
                        input_error_rate=self.physical_error_rate,
                        code_distance=d,
                        levels=distill_levels,
                        num_factories=1,
                    )
                    rounds_single = int(math.ceil(total_t_count / probe.outputs_per_round))
                    raw_distill_cycles = rounds_single * probe.distillation_cycles
                    n_factories = max(
                        1, int(math.ceil(raw_distill_cycles / max(1, circuit_code_cycles)))
                    )
                else:
                    n_factories = 1

                factory = MagicStateFactorySpec(
                    protocol=self.distillation_protocol,
                    input_error_rate=self.physical_error_rate,
                    code_distance=d,
                    levels=distill_levels,
                    num_factories=n_factories,
                )
                rounds_needed = int(
                    math.ceil(total_t_count / (factory.num_factories * factory.outputs_per_round))
                )
                distill_code_cycles = rounds_needed * factory.distillation_cycles
                total_code_cycles = max(circuit_code_cycles, distill_code_cycles)
                p_magic = _compound_failure_probability(factory.output_error_rate, total_t_count)
            else:
                factory = None
                total_code_cycles = circuit_code_cycles
                p_magic = 0.0

            p_l = _surface_code_logical_error_per_cycle(
                d, self.physical_error_rate, self.threshold_error_rate
            )
            active_tile_cycles = (data_tiles + routing_tiles) * total_code_cycles
            p_mem = _compound_failure_probability(p_l, active_tile_cycles)
            p_total = (
                p_mem
                + p_magic
                + p_synth
                - p_mem * p_magic
                - p_mem * p_synth
                - p_magic * p_synth
                + p_mem * p_magic * p_synth
            )

            if p_total <= self.target_logical_error_rate:
                chosen_distance = d
                chosen_factory = factory
                chosen_total_cycles = total_code_cycles
                chosen_logical_error = float(p_total)
                break

        if chosen_distance is None:
            raise ValidationError(
                f"No odd surface code distance <= {self.max_code_distance} satisfies "
                f"target_logical_error_rate={self.target_logical_error_rate:.3e} "
                f"at physical_error_rate={self.physical_error_rate:.3e}."
            )

        # 6. Exact physical qubit & spacetime volume accounting
        qubits_per_patch = 2 * chosen_distance * chosen_distance
        data_physical_qubits = data_tiles * qubits_per_patch
        routing_physical_qubits = routing_tiles * qubits_per_patch
        factory_physical_qubits = (
            chosen_factory.physical_qubits if chosen_factory is not None else 0
        )
        total_physical_qubits = (
            data_physical_qubits + routing_physical_qubits + factory_physical_qubits
        )
        spacetime_volume = int(total_physical_qubits * chosen_total_cycles)
        estimated_runtime_seconds = float(chosen_total_cycles * self.code_cycle_time_s)

        return FTQCResourceReport(
            num_logical_qubits=num_logical_qubits,
            clifford_count=clifford_count,
            t_count=explicit_t_count,
            synthesized_t_count=synthesized_t_count,
            total_t_count=total_t_count,
            continuous_rotation_count=continuous_rotation_count,
            code_distance=chosen_distance,
            physical_error_rate=self.physical_error_rate,
            threshold_error_rate=self.threshold_error_rate,
            target_logical_error_rate=self.target_logical_error_rate,
            estimated_logical_error_rate=chosen_logical_error,
            synthesis_error_rate=eps_synth,
            data_tiles=data_tiles,
            routing_tiles=routing_tiles,
            data_physical_qubits=data_physical_qubits,
            routing_physical_qubits=routing_physical_qubits,
            factory_physical_qubits=factory_physical_qubits,
            total_physical_qubits=total_physical_qubits,
            total_code_cycles=chosen_total_cycles,
            spacetime_volume=spacetime_volume,
            estimated_runtime_seconds=estimated_runtime_seconds,
            code_cycle_time_s=self.code_cycle_time_s,
            magic_state_factory=chosen_factory,
            instructions=instructions,
            gate_counts=gate_counts,
        )
