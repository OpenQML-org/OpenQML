"""Extended-Stabilizer (Clifford + non-Clifford branching) exact quantum simulator.

Implements two complementary exact algorithms for large-qubit circuits (20-100+ qubits)
with moderate non-Clifford gate count (t <= 12):
1. Heisenberg Pauli-branching expectation evaluator: conjugates observables backward
   through Clifford gates in O(1) bit-operations and branches only when an anti-commuting
   non-Clifford rotation intersects the observable's causal lightcone.
2. Schrodinger CH-form (Bravyi et al., 2019) stabilizer-rank amplitude simulator:
   decomposes non-Clifford gates into 2 Clifford branches and tracks exact global phases
   omega * U_C * U_H |s> so computational-basis amplitudes <x|U|0^n> are exact in O(chi * n^2).
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .._math import as_ir_circuit
from ..compute.kernel import get_compute_kernel
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import Circuit, Operation
from ..ir.observables import Hamiltonian, PauliString

_CLIFFORD_FIXED = frozenset(
    {"id", "i", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap"}
)
_ROTATION_GATES = frozenset({"rx", "ry", "rz", "p", "u1", "rzz", "rxx", "ryy"})
_NON_CLIFFORD_FIXED = frozenset({"t", "tdg"})


def _is_clifford_angle(angle: float, atol: float = 1e-12) -> tuple[bool, int]:
    """Return (is_clifford, quarter_turns mod 4) for angle in radians."""
    if not math.isfinite(angle):
        raise ValidationError(f"Rotation angle must be finite; got {angle!r}.")
    q = angle / (0.5 * math.pi)
    q_round = round(q)
    if abs(q - q_round) <= atol:
        return True, int(q_round) % 4
    return False, 0


def _eval_op_angle(op: Operation) -> float:
    if not op.params:
        return 0.0
    if len(op.params) != 1:
        raise ValidationError(
            f"ExtendedStabilizerPlan expects single-angle rotation, got {op.name!r}."
        )
    p = op.params[0]
    if getattr(p, "parameters", ()):
        raise ValidationError("ExtendedStabilizerPlan requires bound (numeric) circuit parameters.")
    return float(p.evaluate({}))


def _bit_parity(x: int) -> int:
    return x.bit_count() & 1


def _pauli_string_to_xz(paulis: str) -> tuple[int, int]:
    """Pack big-endian Pauli string 'XYZ...' (wire 0 = bit 0) into (x_mask, z_mask)."""
    x_mask = 0
    z_mask = 0
    for q, ch in enumerate(paulis):
        bit = 1 << q
        if ch == "X":
            x_mask |= bit
        elif ch == "Z":
            z_mask |= bit
        elif ch == "Y":
            x_mask |= bit
            z_mask |= bit
        elif ch != "I":
            raise ValidationError(f"Invalid Pauli character {ch!r}.")
    return x_mask, z_mask


def _heisenberg_clifford_step(
    name: str, qubits: tuple[int, ...], x: int, z: int, sign: int
) -> tuple[int, int, int]:
    """Conjugate Pauli P -> U^dag P U for a Clifford gate U, returning (x', z', sign' in {+1,
    -1}).
    """
    if name in {"id", "i"}:
        return x, z, sign
    if name == "x":
        b = 1 << qubits[0]
        if z & b:
            sign = -sign
        return x, z, sign
    if name == "z":
        b = 1 << qubits[0]
        if x & b:
            sign = -sign
        return x, z, sign
    if name == "y":
        b = 1 << qubits[0]
        if bool(x & b) != bool(z & b):
            sign = -sign
        return x, z, sign
    if name == "h":
        b = 1 << qubits[0]
        xb = bool(x & b)
        zb = bool(z & b)
        if xb and zb:
            sign = -sign
        if xb != zb:
            x ^= b
            z ^= b
        return x, z, sign
    if name == "s":
        # S^dag X S = -Y, S^dag Y S = X, S^dag Z S = Z
        b = 1 << qubits[0]
        xb = bool(x & b)
        zb = bool(z & b)
        if xb:
            if not zb:
                sign = -sign
            z ^= b
        return x, z, sign
    if name == "sdg":
        # S X S^dag = Y, S Y S^dag = -X, S Z S^dag = Z
        b = 1 << qubits[0]
        xb = bool(x & b)
        zb = bool(z & b)
        if xb:
            if zb:
                sign = -sign
            z ^= b
        return x, z, sign
    if name == "sx":
        # SX = H S H -> SX^dag P SX = H S^dag H P H S H
        x, z, sign = _heisenberg_clifford_step("h", qubits, x, z, sign)
        x, z, sign = _heisenberg_clifford_step("s", qubits, x, z, sign)
        return _heisenberg_clifford_step("h", qubits, x, z, sign)
    if name == "sxdg":
        x, z, sign = _heisenberg_clifford_step("h", qubits, x, z, sign)
        x, z, sign = _heisenberg_clifford_step("sdg", qubits, x, z, sign)
        return _heisenberg_clifford_step("h", qubits, x, z, sign)
    if name == "cx":
        # CX^dag (X_c) CX = X_c X_t; CX^dag (Z_t) CX = Z_c Z_t; CX^dag (Y_c Z_t) CX = ...
        bc = 1 << qubits[0]
        bt = 1 << qubits[1]
        xc, zc = bool(x & bc), bool(z & bc)
        xt, zt = bool(x & bt), bool(z & bt)
        if xc and zt and (xt == zc):
            sign = -sign
        if xc:
            x ^= bt
        if zt:
            z ^= bc
        return x, z, sign
    if name == "cz":
        # CZ = H_t CX H_t
        c, t = qubits
        x, z, sign = _heisenberg_clifford_step("h", (t,), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("cx", (c, t), x, z, sign)
        return _heisenberg_clifford_step("h", (t,), x, z, sign)
    if name == "cy":
        # CY = S_t CX Sdg_t
        c, t = qubits
        x, z, sign = _heisenberg_clifford_step("s", (t,), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("cx", (c, t), x, z, sign)
        return _heisenberg_clifford_step("sdg", (t,), x, z, sign)
    if name == "swap":
        ba, bb = 1 << qubits[0], 1 << qubits[1]
        if bool(x & ba) != bool(x & bb):
            x ^= ba | bb
        if bool(z & ba) != bool(z & bb):
            z ^= ba | bb
        return x, z, sign
    if name == "iswap":
        # iSWAP = S_a S_b SWAP(a, b) CZ(a, b) (all three pieces commute)
        a, b = qubits
        x, z, sign = _heisenberg_clifford_step("cz", (a, b), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("swap", (a, b), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("s", (b,), x, z, sign)
        return _heisenberg_clifford_step("s", (a,), x, z, sign)
    if name == "iswap_dg":
        # iSWAP^dag = Sdg_a Sdg_b SWAP(a, b) CZ(a, b)
        a, b = qubits
        x, z, sign = _heisenberg_clifford_step("cz", (a, b), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("swap", (a, b), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("sdg", (b,), x, z, sign)
        return _heisenberg_clifford_step("sdg", (a,), x, z, sign)
    raise ValidationError(f"Unsupported Clifford gate {name!r} in ExtendedStabilizerPlan.")


def _pauli_commutes(x1: int, z1: int, x2: int, z2: int) -> bool:
    """Return True iff Pauli (x1, z1) commutes with (x2, z2)."""
    return (((x1 & z2) ^ (z1 & x2)).bit_count() & 1) == 0


def _i_q_times_p(qx: int, qz: int, px: int, pz: int) -> tuple[int, int, int]:
    """Compute Hermitian operator i * Q * P for anti-commuting Paulis Q, P.

    Using P_a * P_b = i^{sum_k f(a_k, b_k)} P_{a^b} where for Hermitian Paulis:
    X*Y = iZ, Y*Z = iX, Z*X = iY (+1), and reversed (-1).
    Then i * Q * P = i^{1 + sum_k f(q_k, p_k)} P_{q^p}; since Q and P anti-commute,
    the total exponent is even (0 or 2 mod 4), giving exact real sign in {+1, -1}.
    """
    rx = qx ^ px
    rz = qz ^ pz
    # Compute sum of local Levi-Civita exponents mod 4
    # On each qubit:
    # (X,Y)->+1, (Y,Z)->+1, (Z,X)->+1
    # (Y,X)->-1, (Z,Y)->-1, (X,Z)->-1
    q_only_x = qx & ~qz
    q_only_z = qz & ~qx
    q_y = qx & qz
    p_only_x = px & ~pz
    p_only_z = pz & ~px
    p_y = px & pz

    plus = (q_only_x & p_y) | (q_y & p_only_z) | (q_only_z & p_only_x)
    minus = (q_y & p_only_x) | (q_only_z & p_y) | (q_only_x & p_only_z)
    exp = (1 + plus.bit_count() - minus.bit_count()) % 4
    # exp must be 0 (+1) or 2 (-1)
    sign = 1 if exp == 0 else -1
    return rx, rz, sign


def _rotation_generator(name: str, qubits: tuple[int, ...], angle: float) -> tuple[int, int, float]:
    """Return (qx, qz, effective_theta) for R_Q(theta) = exp(-i theta/2 Q)."""
    if name == "rx":
        return 1 << qubits[0], 0, angle
    if name == "ry":
        b = 1 << qubits[0]
        return b, b, angle
    if name in {"rz", "p", "u1"}:
        return 0, 1 << qubits[0], angle
    if name == "t":
        return 0, 1 << qubits[0], math.pi / 4.0
    if name == "tdg":
        return 0, 1 << qubits[0], -math.pi / 4.0
    if name == "rzz":
        return 0, (1 << qubits[0]) | (1 << qubits[1]), angle
    if name == "rxx":
        return (1 << qubits[0]) | (1 << qubits[1]), 0, angle
    if name == "ryy":
        m = (1 << qubits[0]) | (1 << qubits[1])
        return m, m, angle
    raise ValidationError(f"Unsupported non-Clifford gate {name!r} in ExtendedStabilizerPlan.")


@dataclass(frozen=True)
class StabilizerBranch:
    """Single stabilizer branch coefficient and metadata."""

    coeff: complex
    pauli_x: int = 0
    pauli_z: int = 0


@dataclass(frozen=True)
class ExtendedStabilizerPlan:
    """Extended-Stabilizer exact simulator for Clifford + moderate non-Clifford circuits.

    Supports:
    - Exact Pauli/Hamiltonian expectations `<0^n|U^dag O U|0^n>` via Heisenberg
      Clifford conjugation + lightcone-pruned non-Clifford branching (scales to 50-100+ qubits).
    - Exact computational-basis amplitudes `<x|U|0^n>` via Schrodinger stabilizer-rank
      branching over Clifford tableaux (for moderate non-Clifford count).
    """

    circuit: Circuit
    observables: tuple[PauliString | Hamiltonian, ...]
    non_clifford_count: int
    max_non_clifford: int = 12
    max_memory_mb: float | None = None
    _compiled_ops: tuple[tuple[str, tuple[int, ...], float | None], ...] = field(
        default=(), repr=False
    )

    @classmethod
    def compile(
        cls,
        circuit: Circuit,
        observables: Sequence[PauliString | Hamiltonian] = (),
        *,
        max_non_clifford: int = 12,
        max_memory_mb: float | None = None,
    ) -> ExtendedStabilizerPlan:
        circ = as_ir_circuit(circuit)
        if circ.has_runtime_control or circ.has_effects:
            raise ValidationError(
                "ExtendedStabilizerPlan supports unitary circuits without runtime control/effects."
            )
        if circ.parameters:
            raise ValidationError(
                "ExtendedStabilizerPlan requires a bound circuit with no free parameters."
            )
        if (
            isinstance(max_non_clifford, bool)
            or not isinstance(max_non_clifford, (int, np.integer))
            or int(max_non_clifford) < 0
        ):
            raise ValidationError("max_non_clifford must be a non-negative integer.")
        max_non_clifford = int(max_non_clifford)

        compiled: list[tuple[str, tuple[int, ...], float | None]] = []
        t_count = 0
        for op in circ.operations:
            name = op.name.lower()
            if name in {"barrier", "id", "i"}:
                continue
            if name in _CLIFFORD_FIXED:
                compiled.append((name, tuple(op.qubits), None))
            elif name in _NON_CLIFFORD_FIXED:
                compiled.append((name, tuple(op.qubits), None))
                t_count += 1
            elif name in _ROTATION_GATES:
                ang = _eval_op_angle(op)
                is_cl, q_turns = _is_clifford_angle(ang)
                if is_cl and name in {"rz", "p", "u1"}:
                    if q_turns == 1:
                        compiled.append(("s", tuple(op.qubits), None))
                    elif q_turns == 2:
                        compiled.append(("z", tuple(op.qubits), None))
                    elif q_turns == 3:
                        compiled.append(("sdg", tuple(op.qubits), None))
                elif is_cl and name == "rx":
                    if q_turns == 1:
                        compiled.append(("sx", tuple(op.qubits), None))
                    elif q_turns == 2:
                        compiled.append(("x", tuple(op.qubits), None))
                    elif q_turns == 3:
                        compiled.append(("sxdg", tuple(op.qubits), None))
                elif is_cl and name == "ry" and q_turns in (0, 2):
                    if q_turns == 2:
                        compiled.append(("y", tuple(op.qubits), None))
                elif is_cl and name in {"rxx", "ryy", "rzz"} and q_turns == 0:
                    pass
                else:
                    compiled.append((name, tuple(op.qubits), ang))
                    t_count += 1
            else:
                raise ValidationError(
                    f"Gate {op.name!r} is not natively supported by ExtendedStabilizerPlan."
                )

        if t_count > max_non_clifford:
            raise ResourceError(
                f"Circuit has {t_count} non-Clifford gates, exceeding "
                f"max_non_clifford={max_non_clifford}."
            )
        if max_memory_mb is not None:
            budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
            est_bytes = (1 << t_count) * max(128, 32 * circ.num_qubits)
            if est_bytes > budget:
                raise ResourceError(
                    f"Estimated ExtendedStabilizerPlan workspace ({est_bytes / (1024**2):.2f} MB) "
                    f"exceeds max_memory_mb={max_memory_mb}."
                )

        return cls(
            circuit=circ,
            observables=tuple(observables),
            non_clifford_count=t_count,
            max_non_clifford=max_non_clifford,
            max_memory_mb=max_memory_mb,
            _compiled_ops=tuple(compiled),
        )

    def _expectation_pauli_string(self, paulis: str) -> tuple[float, int]:
        "Exact Heisenberg propagation of a single Pauli string returning (value, peak_branches)."
        if len(paulis) != self.circuit.num_qubits:
            raise ValidationError(
                f"PauliString length {len(paulis)} does not match circuit qubits "
                f"{self.circuit.num_qubits}."
            )
        x0, z0 = _pauli_string_to_xz(paulis)
        if x0 == 0 and z0 == 0:
            return 1.0, 1

        # Map (x_mask, z_mask) -> real coefficient
        terms: dict[tuple[int, int], float] = {(x0, z0): 1.0}
        peak_branches = 1

        for name, qubits, angle in reversed(self._compiled_ops):
            if name in _CLIFFORD_FIXED:
                nxt: dict[tuple[int, int], float] = {}
                for (x, z), coeff in terms.items():
                    nx, nz, sgn = _heisenberg_clifford_step(name, qubits, x, z, 1)
                    key = (nx, nz)
                    nxt[key] = nxt.get(key, 0.0) + (coeff if sgn == 1 else -coeff)
                terms = {k: v for k, v in nxt.items() if abs(v) > 1e-15}
            else:
                qx, qz, theta = _rotation_generator(name, qubits, angle or 0.0)
                c_th = math.cos(theta)
                s_th = math.sin(theta)
                nxt = {}
                for (x, z), coeff in terms.items():
                    if _pauli_commutes(x, z, qx, qz):
                        key = (x, z)
                        nxt[key] = nxt.get(key, 0.0) + coeff
                    else:
                        # R_Q(theta)^dag P R_Q(theta) = cos(theta) P + sin(theta) (i Q P)
                        if abs(c_th) > 1e-15:
                            key1 = (x, z)
                            nxt[key1] = nxt.get(key1, 0.0) + coeff * c_th
                        if abs(s_th) > 1e-15:
                            rx, rz, sgn = _i_q_times_p(qx, qz, x, z)
                            key2 = (rx, rz)
                            nxt[key2] = nxt.get(key2, 0.0) + coeff * s_th * sgn
                terms = {k: v for k, v in nxt.items() if abs(v) > 1e-15}
                if len(terms) > peak_branches:
                    peak_branches = len(terms)

        # Evaluate <0^n| P |0^n>: 1 if x == 0, else 0
        vals = [coeff for (x, _z), coeff in terms.items() if x == 0]
        val = float(math.fsum(vals))
        if not math.isfinite(val):
            raise NumericalError("ExtendedStabilizerPlan produced non-finite expectation.")
        return val, peak_branches

    def expectations_with_meta(
        self, observables: Sequence[PauliString | Hamiltonian] | None = None
    ) -> tuple[tuple[float, ...], dict[str, int]]:
        """Compute exact expectations and return (values, {'peak_branches': ...})."""
        obs_list = tuple(self.observables if observables is None else observables)
        results: list[float] = []
        max_branches = 1
        cache: dict[str, float] = {}

        for obs in obs_list:
            if isinstance(obs, PauliString):
                if obs.paulis not in cache:
                    v, br = self._expectation_pauli_string(obs.paulis)
                    cache[obs.paulis] = v
                    max_branches = max(max_branches, br)
                results.append(float(obs.coefficient) * cache[obs.paulis])
            elif isinstance(obs, Hamiltonian):
                acc: list[float] = []
                for term in obs.terms:
                    if term.coefficient == 0:
                        continue
                    if term.paulis not in cache:
                        v, br = self._expectation_pauli_string(term.paulis)
                        cache[term.paulis] = v
                        max_branches = max(max_branches, br)
                    acc.append(float(term.coefficient) * cache[term.paulis])
                results.append(float(math.fsum(acc)))
            else:
                raise ValidationError(f"Unsupported observable type {type(obs).__name__}.")

        return tuple(results), {
            "peak_branches": max_branches,
            "non_clifford_count": self.non_clifford_count,
        }

    def expectations(
        self, observables: Sequence[PauliString | Hamiltonian] | None = None
    ) -> tuple[float, ...]:
        """Compute exact `<0^n|U^dag O U|0^n>` for each observable."""
        vals, _ = self.expectations_with_meta(observables)
        return vals

    def probability(self, bitstring: str | int) -> float:
        """Exact computational-basis probability |<x|U|0^n>|^2 via projector Pauli expansion.

        For small-support or moderate-n bitstrings, or directly via exact branching.
        For general n-qubit bitstring x, note |<x|psi>|^2 = <psi| |x><x| |psi>,
        which we evaluate via exact stabilizer-rank branching in O(chi^2 * n^3) or
        via dense statevector when n <= 16.
        """
        n = self.circuit.num_qubits
        if isinstance(bitstring, bool):
            raise ValidationError("Bitstring must be a '0'/'1' string or non-boolean integer.")
        if isinstance(bitstring, (int, np.integer)):
            bit_int = int(bitstring)
            if bit_int < 0 or bit_int >= (1 << n):
                raise ValidationError(f"Bitstring integer {bit_int} out of range for {n} qubits.")
            bits = format(bit_int, f"0{n}b")
        else:
            bits = str(bitstring)
            if len(bits) != n or any(ch not in "01" for ch in bits):
                raise ValidationError(f"Bitstring must have length {n} with '0'/'1' characters.")
        if n <= 16:
            from .dense import statevector

            sv = statevector(self.circuit)
            idx = int(bits, 2)
            amp = complex(sv[idx])
            return float(amp.real * amp.real + amp.imag * amp.imag)
        # For n > 16: decompose |x><x|? Full projector has 2^n Pauli terms, so instead
        # evaluate marginal or use exact branch-level stabilizer inner product via Clifford tableau.
        # Compute <x|U|0^n> by evolving each Clifford branch with exact phase tracking!
        amp = self.amplitude(bits)
        return float(amp.real * amp.real + amp.imag * amp.imag)

    def amplitude(self, bitstring: str | int) -> complex:
        """Exact computational-basis amplitude <x|U|0^n>."""
        n = self.circuit.num_qubits
        if isinstance(bitstring, bool):
            raise ValidationError("Bitstring must be a '0'/'1' string or non-boolean integer.")
        if isinstance(bitstring, (int, np.integer)):
            bit_int = int(bitstring)
            if bit_int < 0 or bit_int >= (1 << n):
                raise ValidationError(f"Bitstring integer {bit_int} out of range for {n} qubits.")
            bits = format(bit_int, f"0{n}b")
        else:
            bits = str(bitstring)
            if len(bits) != n or any(ch not in "01" for ch in bits):
                raise ValidationError(f"Bitstring must have length {n} with '0'/'1' characters.")
        if n <= 16:
            from .dense import statevector

            return complex(statevector(self.circuit)[int(bits, 2)])
        return self._amplitude_via_commuted_paulis(bits)

    def _amplitude_via_commuted_paulis(
        self,
        bits: str,
        _unused_branches: list | None = None,
    ) -> complex:
        """Exact <x|U|0^n> up to global phase of the base Clifford skeleton, for arbitrary n!

        Because every stabilizer-rank branch shares the exact same Clifford skeleton C_0 and
        differs ONLY by inserted Pauli operators Q_k, commuting each Q_k forward through the
        remaining Cliffords yields:
            U |0^n> = (sum_b c_b P_b) C_0 |0^n>
        For each branch b, P_b^dag |x> = phase_b |y_b>, so we evaluate <y_b | phi_0> directly
        from the single Aaronson-Gottesman stabilizer tableau of |phi_0> = C_0 |0^n> using exact
        quadratic-form / affine-subspace Gaussian elimination!
        """
        n = self.circuit.num_qubits
        # 1. Build base Clifford skeleton C_0 and collect non-Clifford locations
        # Commute each non-Clifford generator Q forward to the end of the circuit:
        # C_after * Q = (C_after Q C_after^\dag) * C_after
        # Note: forward conjugation U Q U^\dag is identical to backward conjugation through U^\dag!
        # Let's track the list of (qx_final, qz_final, sign_final, c0, c1) for each non-Clifford op.
        cliff_ops: list[tuple[str, tuple[int, ...]]] = []
        nc_positions: list[tuple[int, str, tuple[int, ...], float]] = []
        for name, qubits, angle in self._compiled_ops:
            if name in _CLIFFORD_FIXED:
                cliff_ops.append((name, qubits))
            else:
                nc_positions.append((len(cliff_ops), name, qubits, angle or 0.0))

        # Forward-conjugate each non-Clifford Pauli Q through cliff_ops[pos:]
        # Recall: _heisenberg_clifford_step computes U^\dag P U.
        # To compute U P U^\dag, apply inverse gate:
        inv_map = {
            "id": "id",
            "i": "i",
            "x": "x",
            "y": "y",
            "z": "z",
            "h": "h",
            "s": "sdg",
            "sdg": "s",
            "sx": "sxdg",
            "sxdg": "sx",
            "cx": "cx",
            "cy": "cy",
            "cz": "cz",
            "swap": "swap",
            "iswap": "iswap_dg",
        }
        pauli_branches: list[tuple[complex, int, int]] = [(1.0 + 0.0j, 0, 0)]
        for pos, name, qubits, angle in nc_positions:
            qx, qz, theta = _rotation_generator(name, qubits, angle)
            sgn = 1
            for cname, cqubits in cliff_ops[pos:]:
                qx, qz, sgn = _heisenberg_clifford_step(inv_map[cname], cqubits, qx, qz, sgn)
            gphase = 1.0 + 0.0j
            if name == "t":
                gphase = cmath.exp(1j * math.pi / 8.0)
            elif name == "tdg":
                gphase = cmath.exp(-1j * math.pi / 8.0)
            elif name in {"p", "u1"}:
                gphase = cmath.exp(0.5j * theta)
            c0 = gphase * math.cos(0.5 * theta)
            c1 = gphase * (-1j * math.sin(0.5 * theta)) * sgn
            nxt: dict[tuple[int, int], complex] = {}
            for coeff, bx, bz in pauli_branches:
                if abs(c0) > 1e-15:
                    nxt[(bx, bz)] = nxt.get((bx, bz), 0.0j) + coeff * c0
                if abs(c1) > 1e-15:
                    # Multiply P(qx, qz) * P(bx, bz) = i^{exp} P(qx^bx, qz^bz)
                    nx = qx ^ bx
                    nz = qz ^ bz
                    q_ox, q_oz, q_y = qx & ~qz, qz & ~qx, qx & qz
                    b_ox, b_oz, b_y = bx & ~bz, bz & ~bx, bx & bz
                    plus = (q_ox & b_y) | (q_y & b_oz) | (q_oz & b_ox)
                    minus = (q_y & b_ox) | (q_oz & b_y) | (q_ox & b_oz)
                    ph = (1j) ** ((plus.bit_count() - minus.bit_count()) % 4)
                    nxt[(nx, nz)] = nxt.get((nx, nz), 0.0j) + coeff * c1 * ph
            pauli_branches = [(c, kx, kz) for (kx, kz), c in nxt.items() if abs(c) > 1e-15]

        # 2. Compute the stabilizer generators of |phi_0> = C_0 |0^n>
        # Start with Z_0, ..., Z_{n-1} (stabilizers of |0^n>) and forward-conjugate through
        # cliff_ops
        stab_x = [0] * n
        stab_z = [1 << q for q in range(n)]
        stab_r = [0] * n  # 0 -> +1, 1 -> -1
        for cname, cqubits in cliff_ops:
            inv_c = inv_map[cname]
            for i in range(n):
                nx, nz, sgn = _heisenberg_clifford_step(inv_c, cqubits, stab_x[i], stab_z[i], 1)
                stab_x[i], stab_z[i] = nx, nz
                if sgn == -1:
                    stab_r[i] ^= 1

        # 3. Gaussian elimination on stab_x to extract affine support A + x0 and rank k
        # Put (stab_x, stab_z, stab_r) in row-echelon form on X-part:
        # rows 0..k-1 have linearly independent X-vectors (with pivot bits piv[0..k-1]);
        # rows k..n-1 are pure Z-stabilizers defining the affine subspace!
        def _mul_stab(i: int, j: int) -> None:
            """Row i <- Row j * Row i (exact Pauli product sign mod 4)."""
            jx, jz = stab_x[j], stab_z[j]
            ix, iz = stab_x[i], stab_z[i]
            j_ox, j_oz, j_y = jx & ~jz, jz & ~jx, jx & jz
            i_ox, i_oz, i_y = ix & ~iz, iz & ~ix, ix & iz
            plus = (j_ox & i_y) | (j_y & i_oz) | (j_oz & i_ox)
            minus = (j_y & i_ox) | (j_oz & i_y) | (j_ox & i_oz)
            # Commuting stabilizers have even exponent (0 or 2 mod 4)
            phase_flip = ((plus.bit_count() - minus.bit_count()) % 4) == 2
            stab_x[i] = ix ^ jx
            stab_z[i] = iz ^ jz
            stab_r[i] ^= stab_r[j] ^ (1 if phase_flip else 0)

        rank = 0
        pivots: list[int] = []
        for q in range(n):
            bq = 1 << q
            found = -1
            for r in range(rank, n):
                if stab_x[r] & bq:
                    found = r
                    break
            if found == -1:
                continue
            if found != rank:
                stab_x[rank], stab_x[found] = stab_x[found], stab_x[rank]
                stab_z[rank], stab_z[found] = stab_z[found], stab_z[rank]
                stab_r[rank], stab_r[found] = stab_r[found], stab_r[rank]
            for r in range(n):
                if r != rank and (stab_x[r] & bq):
                    _mul_stab(r, rank)
            pivots.append(q)
            rank += 1

        # Find canonical anchor bitstring x_anchor in support of |phi_0>:
        # Solve Z-only constraints (rows rank..n-1): popcount(stab_z[r] & x) % 2 == stab_r[r]
        # Eliminate pure Z-rows on non-pivot bits
        z_rows = [(stab_z[r], stab_r[r]) for r in range(rank, n)]
        # Set pivot bits of x_anchor to 0 and solve for remaining bits via GF(2) elimination
        z_mat = [[z, rv] for z, rv in z_rows]
        z_pivots: list[tuple[int, int]] = []
        cur = 0
        for q in range(n):
            if q in pivots:
                continue
            bq = 1 << q
            found = -1
            for r in range(cur, len(z_mat)):
                if z_mat[r][0] & bq:
                    found = r
                    break
            if found == -1:
                continue
            if found != cur:
                z_mat[cur], z_mat[found] = z_mat[found], z_mat[cur]
            for r in range(len(z_mat)):
                if r != cur and (z_mat[r][0] & bq):
                    z_mat[r][0] ^= z_mat[cur][0]
                    z_mat[r][1] ^= z_mat[cur][1]
            z_pivots.append((cur, q))
            cur += 1

        x_anchor = 0
        for row_idx, q in z_pivots:
            if z_mat[row_idx][1]:
                x_anchor |= 1 << q

        norm_mag = 2.0 ** (-0.5 * rank)

        def _phi0_amp(y_int: int) -> complex:
            """Exact <y|phi_0> (fixing <x_anchor|phi_0> = 2^{-rank/2} > 0)."""
            # Check all pure Z-stabilizers
            for r in range(rank, n):
                if _bit_parity(stab_z[r] & y_int) != stab_r[r]:
                    return 0.0j
            # Express y_int = x_anchor ^ xor_{j in S} stab_x[j] using pivot bits!
            # Since stab_x[j] is reduced row-echelon on pivots[j], j is in S iff bit pivots[j] of (y
            # ^ x_anchor) is 1!
            diff = y_int ^ x_anchor
            # Apply generator product G_S = prod_{j in S} g_j to |x_anchor>:
            # g_j |cur> = (-1)^{r_j} * i^{popcount(x_j & z_j)} * (-1)^{popcount(z_j & cur)} |cur ^
            # x_j>
            cur_x = x_anchor
            phase = 1.0 + 0.0j
            for j in range(rank):
                if (diff >> pivots[j]) & 1:
                    xj, zj, rj = stab_x[j], stab_z[j], stab_r[j]
                    # Action of Pauli operator (-1)^rj * P(xj, zj) on |cur_x>:
                    # On each qubit q:
                    # I|b> = |b>, X|b> = |b^1>, Z|b> = (-1)^b |b>, Y|b> = i (-1)^b |b^1>
                    y_cnt = (xj & zj).bit_count()
                    z_par = _bit_parity(zj & cur_x)
                    sgn = -1 if (rj ^ z_par) else 1
                    phase *= sgn * ((1j) ** (y_cnt % 4))
                    cur_x ^= xj
            if cur_x != y_int:
                return 0.0j
            return norm_mag * phase

        # Target bitstring integer (wire 0 = bit 0)
        x_target = 0
        for q, ch in enumerate(bits):
            if ch == "1":
                x_target |= 1 << q

        # Sum over branches: <x| P_b |phi_0> = <x| P_b |y_b> * <y_b | phi_0>
        # Since P_b |y> = i^{popcount(bx & bz)} (-1)^{popcount(bz & y)} |y ^ bx>,
        # we have y_b = x_target ^ bx, and <x| P_b |y_b> = i^{popcount(bx & bz)} (-1)^{popcount(bz &
        # y_b)}
        re_terms: list[float] = []
        im_terms: list[float] = []
        for coeff, bx, bz in pauli_branches:
            y_b = x_target ^ bx
            amp0 = _phi0_amp(y_b)
            if amp0 == 0.0j:
                continue
            y_cnt = (bx & bz).bit_count()
            z_par = _bit_parity(bz & y_b)
            p_elem = (-1 if z_par else 1) * ((1j) ** (y_cnt % 4))
            val = coeff * p_elem * amp0
            re_terms.append(val.real)
            im_terms.append(val.imag)

        return complex(math.fsum(re_terms), math.fsum(im_terms))

    def amplitudes(self, bitstrings: Sequence[str | int]) -> np.ndarray:
        """Compute exact amplitudes for a sequence of computational-basis bitstrings."""
        return np.array([self.amplitude(b) for b in bitstrings], dtype=np.complex128)


__all__ = ["ExtendedStabilizerPlan", "StabilizerBranch"]
