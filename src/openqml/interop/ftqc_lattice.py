"""Fault-tolerant quantum compilation: Magic State Distillation & Lattice Surgery.

Pure-NumPy implementation of:
- Magic state distillation factories:
  * 15-to-1 Bravyi-Kitaev protocol (exact cubic suppression p_out = 35 * p_in^3)
  * 20-to-4 Bravyi-Haah / Litinski triorthogonal protocol (p_out = 22 * p_in^2)
  * Multi-level cascaded distillation error recursion, footprint, and cycle modeling
- Pauli-Based Computation (PBC) / Lattice Surgery compiler on OpenQML native IR:
  * Bit-packed GF(2) symplectic Clifford Pauli-frame tracking
  * Ross-Selinger / Solovay-Kitaev T-count estimation (3 * log2(1 / eps_synth))
  * Vectorized minimum odd surface code distance search (d >= 3) under physical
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
    "register_distillation_protocol",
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
_ALL_ROTATION_GATES: frozenset[str] = (
    _SINGLE_QUBIT_ROTATIONS | _TWO_QUBIT_PAULI_ROTATIONS | _CONTROLLED_ROTATIONS | frozenset({"u"})
)
_SINGLE_ROT_AXIS: dict[str, str] = {"rx": "X", "ry": "Y", "rz": "Z", "p": "Z"}
_TWO_QUBIT_ROT_AXIS: dict[str, str] = {"rxx": "X", "ryy": "Y", "rzz": "Z"}
_CTRL_ROT_AXIS: dict[str, str] = {"crx": "X", "cry": "Y", "crz": "Z", "cp": "Z"}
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
_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi
_HALF_PI = math.pi / 2.0
_QUARTER_PI = math.pi / 4.0
_INV_HALF_PI = 2.0 / math.pi
_INV_QUARTER_PI = 4.0 / math.pi
_SURFACE_CODE_PREFACTOR = 0.1  # Fowler et al. (2012) / Litinski (2019)
_SENTINEL = object()

# Precomputed lookup tables for fast bitmask-to-Pauli decoding
_PAULI_CHARS = ("I", "X", "Z", "Y")
_NIBBLE_PAULI: tuple[str, ...] = tuple(
    "".join(_PAULI_CHARS[((xn >> b) & 1) | (((zn >> b) & 1) << 1)] for b in range(4))
    for xn in range(16)
    for zn in range(16)
)
_SHIFTED_ACTIVE_OFFSETS: list[tuple[tuple[int, ...], ...]] = []


def _get_shifted_active_offsets(nbytes: int) -> list[tuple[tuple[int, ...], ...]]:
    cache = _SHIFTED_ACTIVE_OFFSETS
    while len(cache) < nbytes:
        base = len(cache) * 8
        cache.append(
            tuple(tuple(base + b for b in range(8) if (byte >> b) & 1) for byte in range(256))
        )
    return cache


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


def register_distillation_protocol(
    name: str,
    *,
    inputs: int,
    outputs: int,
    coeff: float,
    exponent: int,
    threshold: float,
    base_tiles: int,
    base_logical_cycles: int,
) -> None:
    """Register a custom magic-state distillation factory protocol at runtime."""
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("Protocol name must be a non-empty string.")
    _DISTILLATION_PROTOCOLS[name] = {
        "inputs": _validate_int(inputs, "inputs", minimum=1),
        "outputs": _validate_int(outputs, "outputs", minimum=1),
        "coeff": _validate_positive_float(coeff, "coeff"),
        "exponent": _validate_int(exponent, "exponent", minimum=1),
        "threshold": _validate_probability(
            threshold, "threshold", strict_lower=0.0, strict_upper=1.0
        ),
        "base_tiles": _validate_int(base_tiles, "base_tiles", minimum=1),
        "base_logical_cycles": _validate_int(base_logical_cycles, "base_logical_cycles", minimum=1),
    }


def _surface_code_logical_error_per_cycle(
    code_distance: int,
    physical_error_rate: float,
    threshold_error_rate: float,
    *,
    prefactor: float = _SURFACE_CODE_PREFACTOR,
) -> float:
    """Logical error probability per logical tile per surface code cycle."""
    ratio = physical_error_rate / threshold_error_rate
    exponent = (code_distance + 1) // 2
    return min(1.0, float(prefactor) * (ratio**exponent))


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
    params = op.params
    if param_index >= len(params):
        return None
    expr = params[param_index]
    if getattr(expr, "op", _SENTINEL) is None and not getattr(expr, "terms", True):
        val = float(expr.constant)
    else:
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
    norm = angle % _TWO_PI
    if norm <= _ANGLE_TOL or (_TWO_PI - norm) <= _ANGLE_TOL:
        return "identity"
    # Multiples of pi/2: even quarter-turns (pi) are Pauli, odd (pi/2, 3pi/2) are quarter-turn
    # Clifford
    quarter_turns = round(norm * _INV_HALF_PI)
    if abs(norm - quarter_turns * _HALF_PI) <= _ANGLE_TOL:
        return "pauli" if (quarter_turns & 1) == 0 else "clifford"
    # Odd multiples of pi/4 -> Clifford + single T/Tdg
    eighth_turns = round(norm * _INV_QUARTER_PI)
    if abs(norm - eighth_turns * _QUARTER_PI) <= _ANGLE_TOL:
        return "t_gate"
    return "continuous"


def _decode_pauli_masks(x_mask: int, z_mask: int, n: int) -> tuple[str, tuple[int, ...]]:
    """Decode bit-packed (x_mask, z_mask) into (pauli_string, active_qubit_indices)."""
    m = x_mask | z_mask
    if m == 0:
        return "I" * n, ()
    # Sparse fast path: iterate only over set bits when support <= n // 4
    if (m.bit_count() << 2) <= n:
        chars = ["I"] * n
        active: list[int] = []
        append_active = active.append
        while m:
            lsb = m & -m
            idx = lsb.bit_length() - 1
            append_active(idx)
            if x_mask & lsb:
                chars[idx] = "Y" if (z_mask & lsb) else "X"
            else:
                chars[idx] = "Z"
            m ^= lsb
        return "".join(chars), tuple(active)
    # Dense path: chunk into bytes via C-level int.to_bytes and shifted nibble/byte LUTs
    nbytes = (n + 7) >> 3
    xb = x_mask.to_bytes(nbytes, "little")
    zb = z_mask.to_bytes(nbytes, "little")
    mb = m.to_bytes(nbytes, "little")
    nib = _NIBBLE_PAULI
    stables = _get_shifted_active_offsets(nbytes)
    parts: list[str] = []
    append_part = parts.append
    active = []
    extend_active = active.extend
    for xi, zi, mi, st in zip(xb, zb, mb, stables, strict=False):
        append_part(nib[((xi & 0xF) << 4) | (zi & 0xF)])
        append_part(nib[(xi & 0xF0) | (zi >> 4)])
        if mi:
            extend_active(st[mi])
    return "".join(parts)[:n], tuple(active)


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
        spec = _DISTILLATION_PROTOCOLS[self.protocol]
        coeff = float(spec["coeff"])
        exponent = int(spec["exponent"])
        p = self.input_error_rate
        for _ in range(self.levels):
            p = coeff * (p**exponent)
        return float(p)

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
        d = self.code_distance
        levels = self.levels
        for idx in range(1, levels + 1):
            if idx == levels:
                d_l = d
            else:
                scaled = int(round(d * (0.4 + 0.6 * idx / levels)))
                d_l = max(3, min(d, scaled | 1))
            distances.append(d_l)
        return tuple(distances)

    @property
    def physical_qubits_per_factory(self) -> int:
        """Physical qubit footprint of a single (possibly multi-level) distillation factory."""
        spec = _DISTILLATION_PROTOCOLS[self.protocol]
        base_tiles = int(spec["base_tiles"])
        fanin = max(1, int(math.ceil(int(spec["inputs"]) / int(spec["outputs"]))))
        d_levels = self.level_distances
        total_qubits = 0
        levels_m1 = self.levels - 1
        for idx, d_l in enumerate(d_levels):
            # Lower levels run parallel sub-factories to feed the upper level without stalling
            sub_units = fanin ** (levels_m1 - idx)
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
        return int(base_logical * sum(self.level_distances))

    @property
    def cycles_per_t_state(self) -> float:
        """Effective surface code cycles per distilled T state across all factories."""
        return float(self.distillation_cycles) / float(self.num_factories * self.outputs_per_round)

    def to_dict(self) -> dict[str, object]:
        d_levels = self.level_distances
        rates = self.level_error_rates
        out_err = rates[-1]
        out_per_round = self.outputs_per_round
        spec = _DISTILLATION_PROTOCOLS[self.protocol]
        base_logical = int(spec["base_logical_cycles"])
        distill_cyc = int(base_logical * sum(d_levels))
        phys_per_factory = self.physical_qubits_per_factory
        return {
            "protocol": self.protocol,
            "input_error_rate": self.input_error_rate,
            "threshold": float(spec["threshold"]),
            "code_distance": self.code_distance,
            "levels": self.levels,
            "num_factories": self.num_factories,
            "level_distances": list(d_levels),
            "level_error_rates": list(rates),
            "output_error_rate": out_err,
            "output_fidelity": float(1.0 - out_err),
            "outputs_per_round": out_per_round,
            "physical_qubits_per_factory": phys_per_factory,
            "physical_qubits": int(self.num_factories * phys_per_factory),
            "distillation_cycles": distill_cyc,
            "cycles_per_t_state": float(distill_cyc) / float(self.num_factories * out_per_round),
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


# Bit-Packed GF(2) Symplectic Clifford Pauli-Frame Tracker


class _CliffordPauliFrame:
    """Tracks the accumulated Clifford frame C via signed conjugation P -> C^dagger P C.

    Row i (0 <= i < n) stores the conjugated image of X_i;
    Row n + i stores the conjugated image of Z_i.
    Each row is represented by arbitrary-precision Python integer bitmasks
    ``(_x[row], _z[row])`` and an Aaronson-Gottesman sign bit ``_s[row]``
    (0 for +1, 1 for -1) under the convention
    P(x, z, r) = (-1)^r prod_j i^{x_j z_j} X_j^{x_j} Z_j^{z_j}.
    """

    __slots__ = ("n", "_x", "_z", "_s")

    def __init__(self, num_qubits: int) -> None:
        self.n = num_qubits
        bits = [1 << i for i in range(num_qubits)]
        zeros = [0] * num_qubits
        self._x: list[int] = bits + zeros
        self._z: list[int] = zeros + bits
        self._s: list[int] = [0] * (2 * num_qubits)

    @property
    def tableau(self) -> np.ndarray:
        """Materialize the (2n, 2n) GF(2) symplectic tableau as a uint8 array."""
        n = self.n
        out = np.zeros((2 * n, 2 * n), dtype=np.uint8)
        for row in range(2 * n):
            xm = self._x[row]
            while xm:
                lsb = xm & -xm
                out[row, lsb.bit_length() - 1] = 1
                xm ^= lsb
            zm = self._z[row]
            while zm:
                lsb = zm & -zm
                out[row, n + lsb.bit_length() - 1] = 1
                zm ^= lsb
        return out

    @property
    def signs(self) -> np.ndarray:
        """Materialize the (2n,) sign bit vector as a uint8 array."""
        return np.asarray(self._s, dtype=np.uint8)

    @staticmethod
    def pauli_commutes(xa: int, za: int, xb: int, zb: int) -> bool:
        """Return True iff bit-packed Paulis (xa, za) and (xb, zb) commute."""
        return (((xa & zb) ^ (za & xb)).bit_count() & 1) == 0

    @staticmethod
    def _pauli_mul_i_exp_masks(xa: int, za: int, xb: int, zb: int) -> int:
        """Return e in {0, 1, 2, 3} such that P(xa, za) P(xb, zb) = i^e P(xa^xb, za^zb)."""
        xc = xa ^ xb
        zc = za ^ zb
        return (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        ) & 3

    def apply_x(self, q: int) -> None:
        self._s[self.n + q] ^= 1

    def apply_y(self, q: int) -> None:
        s = self._s
        s[q] ^= 1
        s[self.n + q] ^= 1

    def apply_z(self, q: int) -> None:
        self._s[q] ^= 1

    def apply_h(self, q: int) -> None:
        nq = self.n + q
        x = self._x
        z = self._z
        s = self._s
        x[q], x[nq] = x[nq], x[q]
        z[q], z[nq] = z[nq], z[q]
        s[q], s[nq] = s[nq], s[q]

    def apply_s(self, q: int) -> None:
        nq = self.n + q
        x = self._x
        z = self._z
        s = self._s
        xa = x[q]
        za = z[q]
        xb = x[nq]
        zb = z[nq]
        xc = xa ^ xb
        zc = za ^ zb
        # S^dag X S = -Y = -i X Z (extra_i_power = 3)
        e = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        total_i = (3 + e + ((s[q] ^ s[nq]) << 1)) & 3
        x[q] = xc
        z[q] = zc
        s[q] = (total_i >> 1) & 1

    def apply_sdg(self, q: int) -> None:
        nq = self.n + q
        x = self._x
        z = self._z
        s = self._s
        xa = x[q]
        za = z[q]
        xb = x[nq]
        zb = z[nq]
        xc = xa ^ xb
        zc = za ^ zb
        # S X S^dag = +Y = +i X Z (extra_i_power = 1)
        e = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        total_i = (1 + e + ((s[q] ^ s[nq]) << 1)) & 3
        x[q] = xc
        z[q] = zc
        s[q] = (total_i >> 1) & 1

    def apply_sx(self, q: int) -> None:
        nq = self.n + q
        x = self._x
        z = self._z
        s = self._s
        xa = x[nq]
        za = z[nq]
        xb = x[q]
        zb = z[q]
        xc = xa ^ xb
        zc = za ^ zb
        # H S H: Z -> -i Z X = +Y (extra_i_power = 3)
        e = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        total_i = (3 + e + ((s[nq] ^ s[q]) << 1)) & 3
        x[nq] = xc
        z[nq] = zc
        s[nq] = (total_i >> 1) & 1

    def apply_sxdg(self, q: int) -> None:
        nq = self.n + q
        x = self._x
        z = self._z
        s = self._s
        xa = x[nq]
        za = z[nq]
        xb = x[q]
        zb = z[q]
        xc = xa ^ xb
        zc = za ^ zb
        # H Sdg H: Z -> +i Z X = -Y (extra_i_power = 1)
        e = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        total_i = (1 + e + ((s[nq] ^ s[q]) << 1)) & 3
        x[nq] = xc
        z[nq] = zc
        s[nq] = (total_i >> 1) & 1

    def apply_cx(self, control: int, target: int) -> None:
        n = self.n
        x = self._x
        z = self._z
        s = self._s
        # X_c -> X_c X_t
        xa = x[control]
        za = z[control]
        xb = x[target]
        zb = z[target]
        xc = xa ^ xb
        zc = za ^ zb
        e_x = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        x[control] = xc
        z[control] = zc
        s[control] = ((e_x + ((s[control] ^ s[target]) << 1)) >> 1) & 1
        # Z_t -> Z_c Z_t
        nc = n + control
        nt = n + target
        xa = x[nc]
        za = z[nc]
        xb = x[nt]
        zb = z[nt]
        xc = xa ^ xb
        zc = za ^ zb
        e_z = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        x[nt] = xc
        z[nt] = zc
        s[nt] = ((e_z + ((s[nc] ^ s[nt]) << 1)) >> 1) & 1

    def apply_cz(self, a: int, b: int) -> None:
        n = self.n
        x = self._x
        z = self._z
        s = self._s
        na = n + a
        nb = n + b
        # X_a -> X_a Z_b
        xa = x[a]
        za = z[a]
        xb = x[nb]
        zb = z[nb]
        xc = xa ^ xb
        zc = za ^ zb
        e_a = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        x[a] = xc
        z[a] = zc
        s[a] = ((e_a + ((s[a] ^ s[nb]) << 1)) >> 1) & 1
        # X_b -> Z_a X_b
        xa = x[na]
        za = z[na]
        xb = x[b]
        zb = z[b]
        xc = xa ^ xb
        zc = za ^ zb
        e_b = (
            (xa & za).bit_count()
            + (xb & zb).bit_count()
            + ((za & xb).bit_count() << 1)
            - (xc & zc).bit_count()
        )
        x[b] = xc
        z[b] = zc
        s[b] = ((e_b + ((s[na] ^ s[b]) << 1)) >> 1) & 1

    def apply_cy(self, control: int, target: int) -> None:
        self.apply_sdg(target)
        self.apply_cx(control, target)
        self.apply_s(target)

    def apply_swap(self, a: int, b: int) -> None:
        n = self.n
        x = self._x
        z = self._z
        s = self._s
        x[a], x[b] = x[b], x[a]
        z[a], z[b] = z[b], z[a]
        s[a], s[b] = s[b], s[a]
        na = n + a
        nb = n + b
        x[na], x[nb] = x[nb], x[na]
        z[na], z[nb] = z[nb], z[na]
        s[na], s[nb] = s[nb], s[na]

    def apply_iswap(self, a: int, b: int) -> None:
        self.apply_s(a)
        self.apply_s(b)
        self.apply_cz(a, b)
        self.apply_swap(a, b)

    def is_qubit_disentangled(self, q: int) -> bool:
        """Return True iff qubit q's X/Z images act only on q and no other qubit acts on q."""
        nq = self.n + q
        other_mask = ~(1 << q)
        return ((self._x[q] | self._z[q] | self._x[nq] | self._z[nq]) & other_mask) == 0

    def reset_qubit(self, q: int) -> None:
        """Reset a disentangled qubit's Pauli frame back to (+X_q, +Z_q)."""
        if not self.is_qubit_disentangled(q):
            raise ValidationError(
                f"Cannot compile reset on qubit {q}: qubit is entangled with another qubit "
                "in the Clifford Pauli frame (non-Clifford / measurement-conditioned reset)."
            )
        bit_q = 1 << q
        nq = self.n + q
        self._x[q] = bit_q
        self._z[q] = 0
        self._s[q] = 0
        self._x[nq] = 0
        self._z[nq] = bit_q
        self._s[nq] = 0

    def apply_clifford_gate(self, name: str, qubits: tuple[int, ...]) -> None:
        if name == "cx":
            self.apply_cx(qubits[0], qubits[1])
        elif name == "h":
            self.apply_h(qubits[0])
        elif name == "s":
            self.apply_s(qubits[0])
        elif name == "sdg":
            self.apply_sdg(qubits[0])
        elif name == "cz":
            self.apply_cz(qubits[0], qubits[1])
        elif name == "x":
            self.apply_x(qubits[0])
        elif name == "y":
            self.apply_y(qubits[0])
        elif name == "z":
            self.apply_z(qubits[0])
        elif name == "sx":
            self.apply_sx(qubits[0])
        elif name == "sxdg":
            self.apply_sxdg(qubits[0])
        elif name == "swap":
            self.apply_swap(qubits[0], qubits[1])
        elif name == "cy":
            self.apply_cy(qubits[0], qubits[1])
        elif name == "iswap":
            self.apply_iswap(qubits[0], qubits[1])
        elif name == "id":
            return

    def conjugate_single_pauli(self, q: int, axis: str) -> tuple[int, str, tuple[int, ...], bool]:
        """Fast conjugation for a single-qubit Pauli on qubit q.

        Returns ``(sign, pauli_string, active_qubit_indices, has_y)``.
        """
        n = self.n
        if axis == "Z":
            idx = n + q
            xm = self._x[idx]
            zm = self._z[idx]
            sign = -1 if self._s[idx] else 1
        elif axis == "X":
            xm = self._x[q]
            zm = self._z[q]
            sign = -1 if self._s[q] else 1
        elif axis == "Y":
            nq = n + q
            xa = self._x[q]
            za = self._z[q]
            xb = self._x[nq]
            zb = self._z[nq]
            xm = xa ^ xb
            zm = za ^ zb
            e = (
                (xa & za).bit_count()
                + (xb & zb).bit_count()
                + ((za & xb).bit_count() << 1)
                - (xm & zm).bit_count()
            )
            total_i = (1 + e + ((self._s[q] ^ self._s[nq]) << 1)) & 3
            sign = -1 if (total_i >> 1) & 1 else 1
        else:
            return 1, "I" * n, (), False
        p_str, active = _decode_pauli_masks(xm, zm, n)
        return sign, p_str, active, bool(xm & zm)

    def conjugate_pauli_with_has_y(
        self, pauli_ops: tuple[tuple[int, str], ...]
    ) -> tuple[int, str, tuple[int, ...], bool]:
        """Conjugate a tensor product of single-qubit Paulis and also report Y presence."""
        if len(pauli_ops) == 1:
            q0, axis0 = pauli_ops[0]
            return self.conjugate_single_pauli(q0, axis0)
        n = self.n
        x = self._x
        z = self._z
        s = self._s
        acc_x = 0
        acc_z = 0
        i_power = 0
        for q, axis in pauli_ops:
            if axis == "X":
                fx = x[q]
                fz = z[q]
                fs = s[q]
            elif axis == "Z":
                nq = n + q
                fx = x[nq]
                fz = z[nq]
                fs = s[nq]
            elif axis == "Y":
                nq = n + q
                xa = x[q]
                za = z[q]
                xb = x[nq]
                zb = z[nq]
                fx = xa ^ xb
                fz = za ^ zb
                ey = (
                    (xa & za).bit_count()
                    + (xb & zb).bit_count()
                    + ((za & xb).bit_count() << 1)
                    - (fx & fz).bit_count()
                )
                fs = ((1 + ey + ((s[q] ^ s[nq]) << 1)) >> 1) & 1
            else:
                continue
            nx = acc_x ^ fx
            nz = acc_z ^ fz
            e = (
                (acc_x & acc_z).bit_count()
                + (fx & fz).bit_count()
                + ((acc_z & fx).bit_count() << 1)
                - (nx & nz).bit_count()
            )
            i_power = (i_power + e + (fs << 1)) & 3
            acc_x = nx
            acc_z = nz
        sign = -1 if i_power == 2 else 1
        p_str, active = _decode_pauli_masks(acc_x, acc_z, n)
        return sign, p_str, active, bool(acc_x & acc_z)

    def conjugate_pauli(
        self, pauli_ops: tuple[tuple[int, str], ...]
    ) -> tuple[int, str, tuple[int, ...]]:
        """Conjugate a tensor product of single-qubit Paulis by the accumulated Clifford frame.

        Returns ``(sign, pauli_string, active_qubit_indices)`` where ``sign`` is ``+1`` or ``-1``
        satisfying ``C^dagger P C = sign * P'``.
        """
        sign, p_str, active, _ = self.conjugate_pauli_with_has_y(pauli_ops)
        return sign, p_str, active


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
        surface_code_prefactor: float = _SURFACE_CODE_PREFACTOR,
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
        self.surface_code_prefactor = _validate_positive_float(
            surface_code_prefactor, "surface_code_prefactor"
        )

    def _count_continuous_rotations(self, circuit: Circuit) -> int:
        count = 0
        all_rot = _ALL_ROTATION_GATES
        single_or_two = _SINGLE_QUBIT_ROTATIONS | _TWO_QUBIT_PAULI_ROTATIONS
        ctrl_rot = _CONTROLLED_ROTATIONS
        for op in circuit.operations:
            name = op.name
            if name not in all_rot:
                continue
            if name in single_or_two:
                angle = _try_extract_constant_angle(op, 0)
                if angle is None or _classify_angle(angle) == "continuous":
                    count += 1
            elif name in ctrl_rot:
                angle = _try_extract_constant_angle(op, 0)
                if angle is None or _classify_angle(angle) in ("t_gate", "continuous"):
                    count += 3 if name == "cp" else 2
            else:  # name == "u"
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
        int,
        int,
    ]:
        """Lower an OpenQML Circuit into Pauli-Based Computation lattice surgery instructions."""
        n = circuit.num_qubits
        frame = _CliffordPauliFrame(n)
        instructions: list[LatticeSurgeryInstruction] = []
        append_inst = instructions.append
        gate_counts: dict[str, int] = {}
        clifford_count = 0
        explicit_t_count = 0
        synthesized_t_count = 0
        continuous_rotation_count = 0
        t_per_rotation = _ross_selinger_t_count(eps_synth)
        has_measurement = False
        max_inst_routing = 1
        total_logical_cycles = 0

        conj_single = frame.conjugate_single_pauli
        conj_multi = frame.conjugate_pauli_with_has_y
        apply_clifford = frame.apply_clifford_gate
        apply_x = frame.apply_x
        apply_y = frame.apply_y
        apply_z = frame.apply_z
        apply_h = frame.apply_h
        apply_s = frame.apply_s
        apply_sdg = frame.apply_sdg
        apply_sx = frame.apply_sx
        apply_sxdg = frame.apply_sxdg
        apply_cx = frame.apply_cx
        apply_cz = frame.apply_cz
        apply_cy = frame.apply_cy
        apply_swap = frame.apply_swap
        apply_iswap = frame.apply_iswap
        inst_cls = LatticeSurgeryInstruction

        clifford_1q = {
            "h": apply_h,
            "s": apply_s,
            "sdg": apply_sdg,
            "x": apply_x,
            "y": apply_y,
            "z": apply_z,
            "sx": apply_sx,
            "sxdg": apply_sxdg,
        }
        clifford_2q = {
            "cx": apply_cx,
            "cz": apply_cz,
            "cy": apply_cy,
            "swap": apply_swap,
            "iswap": apply_iswap,
        }
        explicit_t_gates = _EXPLICIT_T_GATES
        single_rot_axis = _SINGLE_ROT_AXIS
        two_rot_axis = _TWO_QUBIT_ROT_AXIS
        ctrl_rot_axis = _CTRL_ROT_AXIS
        multi_t_fixed = _MULTI_T_FIXED_GATES
        unsupported_ops = _UNSUPPORTED_OPS

        def _emit_single_pauli_rotation(
            q: int,
            axis: str,
            *,
            t_needed: int,
            source_gate: str,
            angle: float | None,
            opcode: str,
        ) -> None:
            nonlocal max_inst_routing, total_logical_cycles
            sign, p_str, active, has_y = conj_single(q, axis)
            signed_angle = None if angle is None else (-angle if sign == -1 else angle)
            logical_cycles = max(1, t_needed << 1 if has_y else t_needed)
            r_tiles = len(active)
            if r_tiles < 1:
                r_tiles = 1
            if r_tiles > max_inst_routing:
                max_inst_routing = r_tiles
            total_logical_cycles += logical_cycles
            append_inst(
                inst_cls(
                    opcode=opcode,
                    pauli_string=p_str,
                    target_qubits=active,
                    t_count=t_needed,
                    logical_cycles=logical_cycles,
                    routing_tiles=r_tiles,
                    source_gate=source_gate,
                    angle=signed_angle,
                )
            )

        def _emit_pauli_rotation(
            pauli_ops: tuple[tuple[int, str], ...],
            *,
            t_needed: int,
            source_gate: str,
            angle: float | None,
            opcode: str,
        ) -> None:
            nonlocal max_inst_routing, total_logical_cycles
            sign, p_str, active, has_y = conj_multi(pauli_ops)
            signed_angle = None if angle is None else (-angle if sign == -1 else angle)
            logical_cycles = max(1, t_needed << 1 if has_y else t_needed)
            r_tiles = len(active)
            if r_tiles < 1:
                r_tiles = 1
            if r_tiles > max_inst_routing:
                max_inst_routing = r_tiles
            total_logical_cycles += logical_cycles
            append_inst(
                inst_cls(
                    opcode=opcode,
                    pauli_string=p_str,
                    target_qubits=active,
                    t_count=t_needed,
                    logical_cycles=logical_cycles,
                    routing_tiles=r_tiles,
                    source_gate=source_gate,
                    angle=signed_angle,
                )
            )

        for op in circuit.operations:
            name = op.name
            if name in unsupported_ops:
                raise ValidationError(
                    f"Operation {name!r} is not supported by LatticeSurgeryCompiler."
                )
            gate_counts[name] = gate_counts.get(name, 0) + 1

            fn1 = clifford_1q.get(name)
            if fn1 is not None:
                clifford_count += 1
                fn1(op.qubits[0])
                continue
            fn2 = clifford_2q.get(name)
            if fn2 is not None:
                clifford_count += 1
                qs = op.qubits
                fn2(qs[0], qs[1])
                continue
            if name == "id":
                clifford_count += 1
                continue

            if name in explicit_t_gates:
                explicit_t_count += 1
                _emit_single_pauli_rotation(
                    op.qubits[0],
                    "Z",
                    t_needed=1,
                    source_gate=name,
                    angle=_QUARTER_PI if name == "t" else -_QUARTER_PI,
                    opcode="MAGIC_STATE_INJECTION",
                )
                continue

            if name == "barrier":
                continue

            axis = single_rot_axis.get(name)
            if axis is not None:
                q0 = op.qubits[0]
                angle = _try_extract_constant_angle(op, 0)
                if angle is not None:
                    kind = _classify_angle(angle)
                    if kind == "identity":
                        continue
                    if kind == "pauli":
                        clifford_count += 1
                        apply_clifford(axis.lower(), (q0,))
                        continue
                    if kind == "clifford":
                        clifford_count += 1
                        pos_quarter = math.remainder(angle, _TWO_PI) > 0.0
                        if axis == "Z":
                            if pos_quarter:
                                apply_s(q0)
                            else:
                                apply_sdg(q0)
                        elif axis == "X":
                            if pos_quarter:
                                apply_sx(q0)
                            else:
                                apply_sxdg(q0)
                        else:
                            if pos_quarter:
                                # RY(+pi/2) = H Z
                                apply_z(q0)
                                apply_h(q0)
                            else:
                                # RY(-pi/2) = Z H
                                apply_h(q0)
                                apply_z(q0)
                        continue
                    if kind == "t_gate":
                        explicit_t_count += 1
                        _emit_single_pauli_rotation(
                            q0,
                            axis,
                            t_needed=1,
                            source_gate=name,
                            angle=angle,
                            opcode="MAGIC_STATE_INJECTION",
                        )
                        continue
                continuous_rotation_count += 1
                synthesized_t_count += t_per_rotation
                _emit_single_pauli_rotation(
                    q0,
                    axis,
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=angle,
                    opcode="SYNTHESIZED_ROTATION",
                )
                continue

            axis = two_rot_axis.get(name)
            if axis is not None:
                qa, qb = op.qubits[0], op.qubits[1]
                angle = _try_extract_constant_angle(op, 0)
                if angle is not None:
                    kind = _classify_angle(angle)
                    if kind == "identity":
                        continue
                    if kind == "pauli":
                        clifford_count += 1
                        low = axis.lower()
                        apply_clifford(low, (qa,))
                        apply_clifford(low, (qb,))
                        continue
                    if kind == "clifford":
                        clifford_count += 1
                        pos_quarter = math.remainder(angle, _TWO_PI) > 0.0
                        apply_phase = apply_s if pos_quarter else apply_sdg
                        if axis == "Z":
                            apply_phase(qa)
                            apply_phase(qb)
                            apply_cz(qa, qb)
                        elif axis == "X":
                            apply_h(qa)
                            apply_h(qb)
                            apply_phase(qa)
                            apply_phase(qb)
                            apply_cz(qa, qb)
                            apply_h(qa)
                            apply_h(qb)
                        else:
                            apply_sdg(qa)
                            apply_sdg(qb)
                            apply_h(qa)
                            apply_h(qb)
                            apply_phase(qa)
                            apply_phase(qb)
                            apply_cz(qa, qb)
                            apply_h(qa)
                            apply_h(qb)
                            apply_s(qa)
                            apply_s(qb)
                        continue
                    if kind == "t_gate":
                        explicit_t_count += 1
                        _emit_pauli_rotation(
                            ((qa, axis), (qb, axis)),
                            t_needed=1,
                            source_gate=name,
                            angle=angle,
                            opcode="MAGIC_STATE_INJECTION",
                        )
                        continue
                continuous_rotation_count += 1
                synthesized_t_count += t_per_rotation
                _emit_pauli_rotation(
                    ((qa, axis), (qb, axis)),
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=angle,
                    opcode="SYNTHESIZED_ROTATION",
                )
                continue

            axis = ctrl_rot_axis.get(name)
            if axis is not None:
                qc, qt = op.qubits[0], op.qubits[1]
                angle = _try_extract_constant_angle(op, 0)
                kind = _classify_angle(angle) if angle is not None else "continuous"
                if kind == "identity":
                    # crx, cry, crz have 4*pi periodicity: angle == 2*pi (mod 4*pi) is Z_ctrl x I
                    if name != "cp" and angle is not None:
                        norm4 = angle % _FOUR_PI
                        if abs(norm4 - _TWO_PI) <= _ANGLE_TOL:
                            clifford_count += 1
                            apply_z(qc)
                    continue
                if kind == "pauli":
                    # Controlled-Pauli rotation at angle=pi (mod 2*pi) is purely Clifford
                    if name == "cp":
                        clifford_count += 1
                        apply_cz(qc, qt)
                    else:
                        assert angle is not None
                        norm4 = angle % _FOUR_PI
                        clifford_count += 2
                        # R_P(pi) = -i P => C-R_P(pi) = (Sdg x I) C_P;
                        # R_P(3*pi) = +i P => C-R_P(3*pi) = (S x I) C_P.
                        if abs(norm4 - math.pi) <= _ANGLE_TOL:
                            apply_sdg(qc)
                        else:
                            apply_s(qc)
                        if name == "crz":
                            apply_cz(qc, qt)
                        elif name == "crx":
                            apply_cx(qc, qt)
                        else:
                            apply_cy(qc, qt)
                    continue
                clifford_count += 2  # Two CNOTs in standard controlled-rotation decomposition
                if kind == "clifford":
                    assert angle is not None
                    half_angle = angle * 0.5
                    # angle = +-pi/2 => half-angles +-pi/4 are exact T/Tdg injections.
                    # cp(theta) = RZ_c(theta/2) RZ_t(theta/2) CX RZ_t(-theta/2) CX uses 3 T gates.
                    if name == "cp":
                        explicit_t_count += 3
                        _emit_single_pauli_rotation(
                            qc,
                            "Z",
                            t_needed=1,
                            source_gate=name,
                            angle=half_angle,
                            opcode="MAGIC_STATE_INJECTION",
                        )
                    else:
                        explicit_t_count += 2
                    _emit_single_pauli_rotation(
                        qt,
                        axis,
                        t_needed=1,
                        source_gate=name,
                        angle=half_angle,
                        opcode="MAGIC_STATE_INJECTION",
                    )
                    if axis == "X":
                        apply_cz(qc, qt)
                    else:
                        apply_cx(qc, qt)
                    _emit_single_pauli_rotation(
                        qt,
                        axis,
                        t_needed=1,
                        source_gate=name,
                        angle=-half_angle,
                        opcode="MAGIC_STATE_INJECTION",
                    )
                    if axis == "X":
                        apply_cz(qc, qt)
                    else:
                        apply_cx(qc, qt)
                    continue
                half_angle_opt = None if angle is None else angle * 0.5
                neg_half_opt = None if angle is None else -angle * 0.5
                if name == "cp":
                    continuous_rotation_count += 3
                    synthesized_t_count += 3 * t_per_rotation
                    _emit_single_pauli_rotation(
                        qc,
                        "Z",
                        t_needed=t_per_rotation,
                        source_gate=name,
                        angle=half_angle_opt,
                        opcode="SYNTHESIZED_ROTATION",
                    )
                else:
                    continuous_rotation_count += 2
                    synthesized_t_count += 2 * t_per_rotation
                _emit_single_pauli_rotation(
                    qt,
                    axis,
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=half_angle_opt,
                    opcode="SYNTHESIZED_ROTATION",
                )
                if axis == "X":
                    apply_cz(qc, qt)
                else:
                    apply_cx(qc, qt)
                _emit_single_pauli_rotation(
                    qt,
                    axis,
                    t_needed=t_per_rotation,
                    source_gate=name,
                    angle=neg_half_opt,
                    opcode="SYNTHESIZED_ROTATION",
                )
                if axis == "X":
                    apply_cz(qc, qt)
                else:
                    apply_cx(qc, qt)
                continue

            if name == "u":
                q0 = op.qubits[0]
                # ZYZ Euler decomposition: u(theta, phi, lam) -> RZ(lam), RY(theta), RZ(phi)
                for idx, u_axis in ((2, "Z"), (0, "Y"), (1, "Z")):
                    angle = _try_extract_constant_angle(op, idx)
                    if angle is not None:
                        kind = _classify_angle(angle)
                        if kind == "identity":
                            continue
                        if kind == "pauli":
                            clifford_count += 1
                            apply_clifford(u_axis.lower(), (q0,))
                            continue
                        if kind == "clifford":
                            clifford_count += 1
                            pos_quarter = math.remainder(angle, _TWO_PI) > 0.0
                            if u_axis == "Z":
                                if pos_quarter:
                                    apply_s(q0)
                                else:
                                    apply_sdg(q0)
                            else:
                                if pos_quarter:
                                    apply_z(q0)
                                    apply_h(q0)
                                else:
                                    apply_h(q0)
                                    apply_z(q0)
                            continue
                        if kind == "t_gate":
                            explicit_t_count += 1
                            _emit_single_pauli_rotation(
                                q0,
                                u_axis,
                                t_needed=1,
                                source_gate=name,
                                angle=angle,
                                opcode="MAGIC_STATE_INJECTION",
                            )
                            continue
                    continuous_rotation_count += 1
                    synthesized_t_count += t_per_rotation
                    _emit_single_pauli_rotation(
                        q0,
                        u_axis,
                        t_needed=t_per_rotation,
                        source_gate=name,
                        angle=angle,
                        opcode="SYNTHESIZED_ROTATION",
                    )
                continue

            t_needed = multi_t_fixed.get(name)
            if t_needed is not None:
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
                has_measurement = True
                _, p_str, active, _ = conj_single(op.qubits[0], "Z")
                r_tiles = len(active)
                if r_tiles < 1:
                    r_tiles = 1
                if r_tiles > max_inst_routing:
                    max_inst_routing = r_tiles
                total_logical_cycles += 1
                append_inst(
                    inst_cls(
                        opcode="PAULI_MEASUREMENT",
                        pauli_string=p_str,
                        target_qubits=active,
                        t_count=0,
                        logical_cycles=1,
                        routing_tiles=r_tiles,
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
                _, p_str, active, _ = conj_single(q, "Z")
                total_logical_cycles += 1
                append_inst(
                    inst_cls(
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
        if not has_measurement:
            for q in range(n):
                _, p_str, active, _ = conj_single(q, "Z")
                r_tiles = len(active)
                if r_tiles < 1:
                    r_tiles = 1
                if r_tiles > max_inst_routing:
                    max_inst_routing = r_tiles
                total_logical_cycles += 1
                append_inst(
                    inst_cls(
                        opcode="PAULI_MEASUREMENT",
                        pauli_string=p_str,
                        target_qubits=active,
                        t_count=0,
                        logical_cycles=1,
                        routing_tiles=r_tiles,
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
            max_inst_routing,
            max(1, total_logical_cycles),
        )

    def _select_distillation_levels(self, total_t_count: int, magic_budget: float) -> int:
        """Find minimum cascade levels L >= 1 so total magic state error <= magic_budget."""
        if total_t_count <= 0:
            return 0
        spec = _DISTILLATION_PROTOCOLS[self.distillation_protocol]
        coeff = float(spec["coeff"])
        exponent = int(spec["exponent"])
        p = self.physical_error_rate
        for levels in range(1, 8):
            p = coeff * (p**exponent)
            p_magic_total = _compound_failure_probability(p, total_t_count)
            if p_magic_total <= magic_budget:
                return levels
        raise ValidationError(
            f"Unable to reach magic state error budget {magic_budget:.3e} for "
            f"{total_t_count} T states within 7 distillation levels."
        )

    def _eval_distance_scalar(
        self,
        d: int,
        *,
        total_logical_cycles: int,
        total_t_count: int,
        distill_levels: int,
        outputs_per_round: int,
        base_logical: int,
        p_magic: float,
        p_synth: float,
        total_tiles: int,
    ) -> tuple[float, int, int]:
        """Exact scalar evaluation of (p_total, total_code_cycles, n_factories) at distance d."""
        circuit_code_cycles = total_logical_cycles * d
        if total_t_count > 0:
            if distill_levels == 1:
                distill_cycles = base_logical * d
            else:
                d_sum = d
                for idx in range(1, distill_levels):
                    scaled = int(round(d * (0.4 + 0.6 * idx / distill_levels)))
                    d_sum += max(3, min(d, scaled | 1))
                distill_cycles = base_logical * d_sum
            if self.num_factories is not None:
                n_factories = self.num_factories
            elif self.auto_scale_factories:
                rounds_single = int(math.ceil(total_t_count / outputs_per_round))
                raw_distill_cycles = rounds_single * distill_cycles
                n_factories = max(
                    1, int(math.ceil(raw_distill_cycles / max(1, circuit_code_cycles)))
                )
            else:
                n_factories = 1
            rounds_needed = int(math.ceil(total_t_count / (n_factories * outputs_per_round)))
            distill_code_cycles = rounds_needed * distill_cycles
            total_code_cycles = max(circuit_code_cycles, distill_code_cycles)
        else:
            n_factories = 0
            total_code_cycles = circuit_code_cycles

        p_l = _surface_code_logical_error_per_cycle(
            d,
            self.physical_error_rate,
            self.threshold_error_rate,
            prefactor=self.surface_code_prefactor,
        )
        p_mem = _compound_failure_probability(p_l, total_tiles * total_code_cycles)
        p_total = (
            p_mem
            + p_magic
            + p_synth
            - p_mem * p_magic
            - p_mem * p_synth
            - p_magic * p_synth
            + p_mem * p_magic * p_synth
        )
        return float(p_total), total_code_cycles, n_factories

    def compile(self, circuit: Circuit) -> FTQCResourceReport:
        """Compile an OpenQML ``Circuit`` into a Lattice Surgery ``FTQCResourceReport``."""
        if not isinstance(circuit, Circuit):
            raise ValidationError(
                f"circuit must be an OpenQML Circuit; got {type(circuit).__name__}."
            )
        if circuit.num_qubits < 1:
            raise ValidationError("circuit must have at least 1 logical qubit.")

        # 1. Determine synthesis error budget
        if self.synthesis_error_rate is not None:
            eps_synth = self.synthesis_error_rate
        else:
            est_rotations = self._count_continuous_rotations(circuit)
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
            max_inst_routing,
            total_logical_cycles,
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
        routing_tiles = max((num_logical_qubits + 1) // 2 + 1, max_inst_routing)
        total_tiles = data_tiles + routing_tiles

        # 4. Determine magic state distillation cascade depth (if T gates are needed)
        remaining_budget = (self.target_logical_error_rate - p_synth) / max(1e-300, 1.0 - p_synth)
        magic_budget = remaining_budget / 2.0
        distill_levels = self._select_distillation_levels(total_t_count, magic_budget)

        # 5. Vectorized search for minimum odd surface code distance d >= 3 satisfying
        # total logical failure <= eps_target
        spec = _DISTILLATION_PROTOCOLS[self.distillation_protocol]
        outputs_per_round = int(spec["outputs"])
        base_logical = int(spec["base_logical_cycles"])

        if total_t_count > 0:
            p_out = MagicStateFactorySpec.distill_error_rate(
                self.physical_error_rate,
                protocol=self.distillation_protocol,
                levels=distill_levels,
            )
            p_magic = _compound_failure_probability(p_out, total_t_count)
        else:
            p_magic = 0.0

        d_arr = np.arange(3, self.max_code_distance + 1, 2, dtype=np.int64)
        circuit_cycles_f = float(total_logical_cycles) * d_arr.astype(np.float64)

        if total_t_count > 0:
            if distill_levels == 1:
                distill_cycles_f = float(base_logical) * d_arr.astype(np.float64)
            else:
                d_sum = d_arr.copy()
                for idx in range(1, distill_levels):
                    scaled = np.rint(d_arr * (0.4 + 0.6 * idx / distill_levels)).astype(np.int64)
                    d_sum += np.clip(scaled | 1, 3, d_arr)
                distill_cycles_f = float(base_logical) * d_sum.astype(np.float64)

            if self.num_factories is not None:
                n_factories_f = float(self.num_factories)
            elif self.auto_scale_factories:
                rounds_single = float(math.ceil(total_t_count / outputs_per_round))
                raw_distill_f = rounds_single * distill_cycles_f
                n_factories_f = np.maximum(
                    1.0, np.ceil(raw_distill_f / np.maximum(1.0, circuit_cycles_f))
                )
            else:
                n_factories_f = 1.0

            rounds_needed_f = np.ceil(float(total_t_count) / (n_factories_f * outputs_per_round))
            total_cycles_f = np.maximum(circuit_cycles_f, rounds_needed_f * distill_cycles_f)
        else:
            total_cycles_f = circuit_cycles_f

        ratio = self.physical_error_rate / self.threshold_error_rate
        p_l_arr = np.minimum(1.0, _SURFACE_CODE_PREFACTOR * np.power(ratio, (d_arr + 1) >> 1))
        active_tile_cycles_f = float(total_tiles) * total_cycles_f
        with np.errstate(divide="ignore", invalid="ignore"):
            p_mem_arr = np.where(
                p_l_arr >= 1.0,
                1.0,
                np.where(p_l_arr <= 0.0, 0.0, -np.expm1(active_tile_cycles_f * np.log1p(-p_l_arr))),
            )
        p_total_arr = (
            p_mem_arr
            + p_magic
            + p_synth
            - p_mem_arr * p_magic
            - p_mem_arr * p_synth
            - p_magic * p_synth
            + p_mem_arr * p_magic * p_synth
        )

        hits = np.flatnonzero(p_total_arr <= self.target_logical_error_rate)
        start_idx = max(0, int(hits[0]) - 1) if hits.size > 0 else max(0, d_arr.size - 1)

        chosen_distance: int | None = None
        chosen_factory: MagicStateFactorySpec | None = None
        chosen_total_cycles = 0
        chosen_logical_error = 1.0

        for idx in range(start_idx, d_arr.size):
            d = int(d_arr[idx])
            p_total, total_code_cycles, n_factories = self._eval_distance_scalar(
                d,
                total_logical_cycles=total_logical_cycles,
                total_t_count=total_t_count,
                distill_levels=distill_levels,
                outputs_per_round=outputs_per_round,
                base_logical=base_logical,
                p_magic=p_magic,
                p_synth=p_synth,
                total_tiles=total_tiles,
            )
            if p_total <= self.target_logical_error_rate:
                chosen_distance = d
                chosen_total_cycles = total_code_cycles
                chosen_logical_error = p_total
                if total_t_count > 0:
                    chosen_factory = MagicStateFactorySpec(
                        protocol=self.distillation_protocol,
                        input_error_rate=self.physical_error_rate,
                        code_distance=d,
                        levels=distill_levels,
                        num_factories=n_factories,
                    )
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
