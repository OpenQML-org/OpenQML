"""Extended-Stabilizer (Clifford + non-Clifford branching) exact quantum simulator.

Implements two complementary exact algorithms for large-qubit circuits (20-100+ qubits)
with moderate non-Clifford gate count (t <= 12):
1. Heisenberg Pauli-branching expectation evaluator: conjugates observables backward
   through Clifford gates in vectorized 64-bit word-packed bit-operations and branches
   only when an anti-commuting non-Clifford rotation intersects the observable's causal
   lightcone.
2. Schrodinger CH-form (Bravyi et al., 2019) stabilizer-rank amplitude simulator:
   commutes non-Clifford Pauli branches through the shared Clifford skeleton, evolves
   the base stabilizer state in bit-packed CH-form with exact global phases
   omega * U_C * U_H |s>, and evaluates computational-basis amplitudes <x|U|0^n> in
   vectorized batches using byte-chunked lookup tables.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._math import _popcount_uint, as_ir_circuit
from ..compute.kernel import get_compute_kernel
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import Circuit, Operation
from ..ir.observables import Hamiltonian, PauliString

_CLIFFORD_FIXED = frozenset(
    {"id", "i", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap"}
)
_ROTATION_GATES = frozenset({"rx", "ry", "rz", "p", "u1", "rzz", "rxx", "ryy"})
_NON_CLIFFORD_FIXED = frozenset({"t", "tdg"})

_U64_0 = np.uint64(0)
_U64_1 = np.uint64(1)
_U64_63 = np.uint64(63)
_U8_1 = np.uint8(1)
_U8_2 = np.uint8(2)
_U8_3 = np.uint8(3)

_INV_CLIFFORD_MAP = {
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

_POW_I = np.array([1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j], dtype=np.complex128)
_POW_NEG_I = np.array([1.0 + 0.0j, -1.0j, -1.0 + 0.0j, 1.0j], dtype=np.complex128)


def _is_clifford_angle(angle: float, atol: float = 1e-12) -> tuple[bool, int]:
    """Return (is_clifford, quarter_turns mod 8) for angle in radians."""
    if not math.isfinite(angle):
        raise ValidationError(f"Rotation angle must be finite; got {angle!r}.")
    q = angle / (0.5 * math.pi)
    q_round = round(q)
    if abs(q - q_round) <= atol:
        return True, int(q_round) % 8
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
    """Conjugate Pauli P -> U^dag P U for a Clifford gate U, returning (x', z', sign'
    in {+1, -1}).
    """
    if name in {"id", "i"}:
        return x, z, sign
    if name == "x":
        if (z >> qubits[0]) & 1:
            sign = -sign
        return x, z, sign
    if name == "z":
        if (x >> qubits[0]) & 1:
            sign = -sign
        return x, z, sign
    if name == "y":
        q = qubits[0]
        if ((x ^ z) >> q) & 1:
            sign = -sign
        return x, z, sign
    if name == "h":
        q = qubits[0]
        b = 1 << q
        xb = (x >> q) & 1
        zb = (z >> q) & 1
        if xb & zb:
            sign = -sign
        if xb ^ zb:
            x ^= b
            z ^= b
        return x, z, sign
    if name == "s":
        q = qubits[0]
        if (x >> q) & 1:
            if not ((z >> q) & 1):
                sign = -sign
            z ^= 1 << q
        return x, z, sign
    if name == "sdg":
        q = qubits[0]
        if (x >> q) & 1:
            if (z >> q) & 1:
                sign = -sign
            z ^= 1 << q
        return x, z, sign
    if name == "sx":
        q = qubits[0]
        if (z >> q) & 1:
            if (x >> q) & 1:
                sign = -sign
            x ^= 1 << q
        return x, z, sign
    if name == "sxdg":
        q = qubits[0]
        if (z >> q) & 1:
            if not ((x >> q) & 1):
                sign = -sign
            x ^= 1 << q
        return x, z, sign
    if name == "cx":
        c, t = qubits
        xc = (x >> c) & 1
        zc = (z >> c) & 1
        xt = (x >> t) & 1
        zt = (z >> t) & 1
        if xc and zt and (xt == zc):
            sign = -sign
        if xc:
            x ^= 1 << t
        if zt:
            z ^= 1 << c
        return x, z, sign
    if name == "cz":
        c, t = qubits
        xc = (x >> c) & 1
        zc = (z >> c) & 1
        xt = (x >> t) & 1
        zt = (z >> t) & 1
        if xc and xt and (zc ^ zt):
            sign = -sign
        if xt:
            z ^= 1 << c
        if xc:
            z ^= 1 << t
        return x, z, sign
    if name == "cy":
        c, t = qubits
        xc = (x >> c) & 1
        zc = (z >> c) & 1
        xt = (x >> t) & 1
        zt = (z >> t) & 1
        if xc and (zt ^ xt) and (xt ^ zc):
            sign = -sign
        if xt ^ zt:
            z ^= 1 << c
        if xc:
            bt = 1 << t
            x ^= bt
            z ^= bt
        return x, z, sign
    if name == "swap":
        a, b = qubits
        ba, bb = 1 << a, 1 << b
        if ((x >> a) ^ (x >> b)) & 1:
            x ^= ba | bb
        if ((z >> a) ^ (z >> b)) & 1:
            z ^= ba | bb
        return x, z, sign
    if name == "iswap":
        a, b = qubits
        x, z, sign = _heisenberg_clifford_step("cz", (a, b), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("swap", (a, b), x, z, sign)
        x, z, sign = _heisenberg_clifford_step("s", (b,), x, z, sign)
        return _heisenberg_clifford_step("s", (a,), x, z, sign)
    if name == "iswap_dg":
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
    """Compute Hermitian operator i * Q * P for anti-commuting Paulis Q, P."""
    rx = qx ^ px
    rz = qz ^ pz
    q_only_x = qx & ~qz
    q_only_z = qz & ~qx
    q_y = qx & qz
    p_only_x = px & ~pz
    p_only_z = pz & ~px
    p_y = px & pz

    plus = (q_only_x & p_y) | (q_y & p_only_z) | (q_only_z & p_only_x)
    minus = (q_y & p_only_x) | (q_only_z & p_y) | (q_only_x & p_only_z)
    exp = (1 + plus.bit_count() - minus.bit_count()) % 4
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


def _heisenberg_clifford_vec64(
    name: str,
    qubits: tuple[int, ...],
    x: np.ndarray,
    z: np.ndarray,
    coeff_u64: np.ndarray,
) -> None:
    """In-place vectorized Clifford conjugation U^dag P U on uint64 arrays (n <= 64)."""
    if name in {"id", "i"}:
        return
    if name == "x":
        q = np.uint64(qubits[0])
        coeff_u64 ^= ((z >> q) & _U64_1) << _U64_63
        return
    if name == "z":
        q = np.uint64(qubits[0])
        coeff_u64 ^= ((x >> q) & _U64_1) << _U64_63
        return
    if name == "y":
        q = np.uint64(qubits[0])
        coeff_u64 ^= (((x ^ z) >> q) & _U64_1) << _U64_63
        return
    if name == "h":
        q = np.uint64(qubits[0])
        xb = (x >> q) & _U64_1
        zb = (z >> q) & _U64_1
        coeff_u64 ^= (xb & zb) << _U64_63
        diff = (xb ^ zb) << q
        x ^= diff
        z ^= diff
        return
    if name == "s":
        q = np.uint64(qubits[0])
        xb = (x >> q) & _U64_1
        zb = (z >> q) & _U64_1
        coeff_u64 ^= (xb & (zb ^ _U64_1)) << _U64_63
        z ^= xb << q
        return
    if name == "sdg":
        q = np.uint64(qubits[0])
        xb = (x >> q) & _U64_1
        zb = (z >> q) & _U64_1
        coeff_u64 ^= (xb & zb) << _U64_63
        z ^= xb << q
        return
    if name == "sx":
        q = np.uint64(qubits[0])
        xb = (x >> q) & _U64_1
        zb = (z >> q) & _U64_1
        coeff_u64 ^= (zb & xb) << _U64_63
        x ^= zb << q
        return
    if name == "sxdg":
        q = np.uint64(qubits[0])
        xb = (x >> q) & _U64_1
        zb = (z >> q) & _U64_1
        coeff_u64 ^= (zb & (xb ^ _U64_1)) << _U64_63
        x ^= zb << q
        return
    if name == "cx":
        c = np.uint64(qubits[0])
        t = np.uint64(qubits[1])
        xc = (x >> c) & _U64_1
        zc = (z >> c) & _U64_1
        xt = (x >> t) & _U64_1
        zt = (z >> t) & _U64_1
        coeff_u64 ^= (xc & zt & ((xt ^ zc) ^ _U64_1)) << _U64_63
        x ^= xc << t
        z ^= zt << c
        return
    if name == "cz":
        c = np.uint64(qubits[0])
        t = np.uint64(qubits[1])
        xc = (x >> c) & _U64_1
        zc = (z >> c) & _U64_1
        xt = (x >> t) & _U64_1
        zt = (z >> t) & _U64_1
        coeff_u64 ^= (xc & xt & (zc ^ zt)) << _U64_63
        z ^= (xt << c) ^ (xc << t)
        return
    if name == "cy":
        c = np.uint64(qubits[0])
        t = np.uint64(qubits[1])
        xc = (x >> c) & _U64_1
        zc = (z >> c) & _U64_1
        xt = (x >> t) & _U64_1
        zt = (z >> t) & _U64_1
        coeff_u64 ^= (xc & (zt ^ xt) & (xt ^ zc)) << _U64_63
        z ^= ((xt ^ zt) << c) ^ (xc << t)
        x ^= xc << t
        return
    if name == "swap":
        a = np.uint64(qubits[0])
        b = np.uint64(qubits[1])
        dx = ((x >> a) ^ (x >> b)) & _U64_1
        dz = ((z >> a) ^ (z >> b)) & _U64_1
        x ^= (dx << a) ^ (dx << b)
        z ^= (dz << a) ^ (dz << b)
        return
    if name == "iswap":
        a, b = qubits
        _heisenberg_clifford_vec64("cz", (a, b), x, z, coeff_u64)
        _heisenberg_clifford_vec64("swap", (a, b), x, z, coeff_u64)
        _heisenberg_clifford_vec64("s", (b,), x, z, coeff_u64)
        _heisenberg_clifford_vec64("s", (a,), x, z, coeff_u64)
        return
    if name == "iswap_dg":
        a, b = qubits
        _heisenberg_clifford_vec64("cz", (a, b), x, z, coeff_u64)
        _heisenberg_clifford_vec64("swap", (a, b), x, z, coeff_u64)
        _heisenberg_clifford_vec64("sdg", (b,), x, z, coeff_u64)
        _heisenberg_clifford_vec64("sdg", (a,), x, z, coeff_u64)
        return
    raise ValidationError(f"Unsupported Clifford gate {name!r} in ExtendedStabilizerPlan.")


def _heisenberg_clifford_vec_mw(
    name: str,
    qubits: tuple[int, ...],
    x: np.ndarray,
    z: np.ndarray,
    coeff_u64: np.ndarray,
) -> None:
    """In-place vectorized Clifford conjugation on multi-word (B, W) uint64 arrays."""
    if name in {"id", "i"}:
        return
    if len(qubits) == 1:
        q = qubits[0]
        w = q >> 6
        b = np.uint64(q & 63)
        xw = x[:, w]
        zw = z[:, w]
        if name == "x":
            coeff_u64 ^= ((zw >> b) & _U64_1) << _U64_63
        elif name == "z":
            coeff_u64 ^= ((xw >> b) & _U64_1) << _U64_63
        elif name == "y":
            coeff_u64 ^= (((xw ^ zw) >> b) & _U64_1) << _U64_63
        elif name == "h":
            xb = (xw >> b) & _U64_1
            zb = (zw >> b) & _U64_1
            coeff_u64 ^= (xb & zb) << _U64_63
            diff = (xb ^ zb) << b
            xw ^= diff
            zw ^= diff
        elif name == "s":
            xb = (xw >> b) & _U64_1
            zb = (zw >> b) & _U64_1
            coeff_u64 ^= (xb & (zb ^ _U64_1)) << _U64_63
            zw ^= xb << b
        elif name == "sdg":
            xb = (xw >> b) & _U64_1
            zb = (zw >> b) & _U64_1
            coeff_u64 ^= (xb & zb) << _U64_63
            zw ^= xb << b
        elif name == "sx":
            xb = (xw >> b) & _U64_1
            zb = (zw >> b) & _U64_1
            coeff_u64 ^= (zb & xb) << _U64_63
            xw ^= zb << b
        elif name == "sxdg":
            xb = (xw >> b) & _U64_1
            zb = (zw >> b) & _U64_1
            coeff_u64 ^= (zb & (xb ^ _U64_1)) << _U64_63
            xw ^= zb << b
        else:
            raise ValidationError(f"Unsupported Clifford gate {name!r} in ExtendedStabilizerPlan.")
        return

    a, b_q = qubits
    wa, ba = a >> 6, np.uint64(a & 63)
    wb, bb = b_q >> 6, np.uint64(b_q & 63)
    xa = (x[:, wa] >> ba) & _U64_1
    za = (z[:, wa] >> ba) & _U64_1
    xb = (x[:, wb] >> bb) & _U64_1
    zb = (z[:, wb] >> bb) & _U64_1
    if name == "cx":
        coeff_u64 ^= (xa & zb & ((xb ^ za) ^ _U64_1)) << _U64_63
        x[:, wb] ^= xa << bb
        z[:, wa] ^= zb << ba
    elif name == "cz":
        coeff_u64 ^= (xa & xb & (za ^ zb)) << _U64_63
        z[:, wa] ^= xb << ba
        z[:, wb] ^= xa << bb
    elif name == "cy":
        coeff_u64 ^= (xa & (zb ^ xb) & (xb ^ za)) << _U64_63
        z[:, wa] ^= (xb ^ zb) << ba
        x[:, wb] ^= xa << bb
        z[:, wb] ^= xa << bb
    elif name == "swap":
        dx = xa ^ xb
        dz = za ^ zb
        x[:, wa] ^= dx << ba
        x[:, wb] ^= dx << bb
        z[:, wa] ^= dz << ba
        z[:, wb] ^= dz << bb
    elif name == "iswap":
        _heisenberg_clifford_vec_mw("cz", (a, b_q), x, z, coeff_u64)
        _heisenberg_clifford_vec_mw("swap", (a, b_q), x, z, coeff_u64)
        _heisenberg_clifford_vec_mw("s", (b_q,), x, z, coeff_u64)
        _heisenberg_clifford_vec_mw("s", (a,), x, z, coeff_u64)
    elif name == "iswap_dg":
        _heisenberg_clifford_vec_mw("cz", (a, b_q), x, z, coeff_u64)
        _heisenberg_clifford_vec_mw("swap", (a, b_q), x, z, coeff_u64)
        _heisenberg_clifford_vec_mw("sdg", (b_q,), x, z, coeff_u64)
        _heisenberg_clifford_vec_mw("sdg", (a,), x, z, coeff_u64)
    else:
        raise ValidationError(f"Unsupported Clifford gate {name!r} in ExtendedStabilizerPlan.")


def _merge_pauli_terms_u64(
    x: np.ndarray, z: np.ndarray, coeff: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate (x, z) uint64 pairs by summing coefficients and pruning zeros."""
    n_terms = x.size
    if n_terms <= 1:
        if n_terms == 1 and abs(coeff[0]) <= 1e-15:
            return x[:0], z[:0], coeff[:0]
        return x, z, coeff
    order = np.lexsort((z, x))
    xs = x[order]
    zs = z[order]
    cs = coeff[order]
    diff = np.empty(n_terms, dtype=np.bool_)
    diff[0] = True
    diff[1:] = (xs[1:] != xs[:-1]) | (zs[1:] != zs[:-1])
    starts = np.flatnonzero(diff)
    if starts.size == n_terms:
        keep = np.abs(cs) > 1e-15
        if np.all(keep):
            return xs, zs, np.ascontiguousarray(cs)
        return xs[keep], zs[keep], np.ascontiguousarray(cs[keep])
    c_sum = np.add.reduceat(cs, starts)
    keep = np.abs(c_sum) > 1e-15
    starts_k = starts[keep]
    return xs[starts_k], zs[starts_k], np.ascontiguousarray(c_sum[keep])


def _merge_pauli_terms_mw(
    x: np.ndarray, z: np.ndarray, coeff: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate multi-word (x, z) of shape (B, W) by summing coefficients."""
    n_terms = x.shape[0]
    if n_terms <= 1:
        if n_terms == 1 and abs(coeff[0]) <= 1e-15:
            return x[:0], z[:0], coeff[:0]
        return x, z, coeff
    keys = np.ascontiguousarray(np.concatenate((x, z), axis=1))
    key_view = keys.view(np.dtype((np.void, keys.shape[1] * 8))).ravel()
    order = np.argsort(key_view, kind="mergesort")
    kv_s = key_view[order]
    cs = coeff[order]
    diff = np.empty(n_terms, dtype=np.bool_)
    diff[0] = True
    diff[1:] = kv_s[1:] != kv_s[:-1]
    starts = np.flatnonzero(diff)
    if starts.size == n_terms:
        keep = np.abs(cs) > 1e-15
        idx = order[keep]
        return (
            np.ascontiguousarray(x[idx]),
            np.ascontiguousarray(z[idx]),
            np.ascontiguousarray(cs[keep]),
        )
    c_sum = np.add.reduceat(cs, starts)
    keep = np.abs(c_sum) > 1e-15
    idx = order[starts[keep]]
    return (
        np.ascontiguousarray(x[idx]),
        np.ascontiguousarray(z[idx]),
        np.ascontiguousarray(c_sum[keep]),
    )


def _build_xor_byte_table(rows_u64: np.ndarray, n_bytes: int) -> np.ndarray:
    """Build (n_bytes, 256) uint64 XOR lookup table for linear GF(2) map y -> y @ rows_u64."""
    n = rows_u64.shape[0]
    table = np.zeros((n_bytes, 256), dtype=np.uint64)
    for c in range(n_bytes):
        base = c * 8
        limit = min(8, n - base)
        for j in range(limit):
            val = rows_u64[base + j]
            step = 1 << j
            table[c, step : step << 1] = table[c, :step] ^ val
    return table


def _build_mod4_byte_table(gamma_u8: np.ndarray, n_bytes: int) -> np.ndarray:
    """Build (n_bytes, 256) uint8 mod-4 sum lookup table for y -> sum_p y_p * gamma[p] (mod 4)."""
    n = gamma_u8.shape[0]
    table = np.zeros((n_bytes, 256), dtype=np.uint8)
    for c in range(n_bytes):
        base = c * 8
        limit = min(8, n - base)
        for j in range(limit):
            val = gamma_u8[base + j]
            step = 1 << j
            table[c, step : step << 1] = (table[c, :step] + val) & _U8_3
    return table


class _CHFormState:
    """Exact CH-form (Bravyi et al., 2019) stabilizer state omega * U_C * U_H |s>.

    Uses contiguous 64-bit word-packed NumPy arrays when n <= 64 (with O(n) fused
    right-CNOT updates in Hadamard and byte-chunked lookup tables for batched
    amplitudes) and arbitrary-precision integer rows when n > 64.
    """

    __slots__ = (
        "n",
        "_fast64",
        "F",
        "G",
        "M",
        "gamma",
        "v",
        "s",
        "omega",
        "_amp_tables",
        "_gt_int_cache",
    )

    def __init__(self, n: int) -> None:
        self.n = int(n)
        self._fast64 = self.n <= 64
        if self._fast64:
            shifts = np.arange(self.n, dtype=np.uint64)
            eye = _U64_1 << shifts
            self.F: Any = eye.copy()
            self.G: Any = eye.copy()
            self.M: Any = np.zeros(self.n, dtype=np.uint64)
            self.gamma: Any = np.zeros(self.n, dtype=np.uint8)
        else:
            self.F = [1 << i for i in range(self.n)]
            self.G = [1 << i for i in range(self.n)]
            self.M = [0] * self.n
            self.gamma = [0] * self.n
        self.v: int = 0
        self.s: int = 0
        self.omega: complex = 1.0 + 0.0j
        self._amp_tables: tuple[Any, ...] | None = None

    def left_s(self, q: int) -> None:
        self._amp_tables = None
        self._gt_int_cache = None
        self.M[q] ^= self.G[q]
        if self._fast64:
            self.gamma[q] = (self.gamma[q] + _U8_3) & _U8_3
        else:
            self.gamma[q] = (self.gamma[q] - 1) & 3

    def left_sdg(self, q: int) -> None:
        self._amp_tables = None
        self._gt_int_cache = None
        self.M[q] ^= self.G[q]
        if self._fast64:
            self.gamma[q] = (self.gamma[q] + _U8_1) & _U8_3
        else:
            self.gamma[q] = (self.gamma[q] + 1) & 3

    def left_z(self, q: int) -> None:
        self._amp_tables = None
        self._gt_int_cache = None
        if self._fast64:
            self.gamma[q] ^= _U8_2
        else:
            self.gamma[q] ^= 2

    def left_cz(self, q: int, r: int) -> None:
        self._amp_tables = None
        self._gt_int_cache = None
        self.M[q] ^= self.G[r]
        self.M[r] ^= self.G[q]

    def left_cx(self, q: int, r: int) -> None:
        self._amp_tables = None
        self._gt_int_cache = None
        if self._fast64:
            par = int(self.M[q] & self.F[r]).bit_count() & 1
            self.gamma[q] = (int(self.gamma[q]) + int(self.gamma[r]) + (par << 1)) & 3
        else:
            self.gamma[q] = (
                self.gamma[q] + self.gamma[r] + 2 * ((self.M[q] & self.F[r]).bit_count() & 1)
            ) & 3
        self.G[r] ^= self.G[q]
        self.F[q] ^= self.F[r]
        self.M[q] ^= self.M[r]

    def left_swap(self, a: int, b: int) -> None:
        if a == b:
            return
        self._amp_tables = None
        self._gt_int_cache = None
        self.F[a], self.F[b] = self.F[b], self.F[a]
        self.G[a], self.G[b] = self.G[b], self.G[a]
        self.M[a], self.M[b] = self.M[b], self.M[a]
        self.gamma[a], self.gamma[b] = self.gamma[b], self.gamma[a]

    def left_x(self, q: int) -> None:
        """Exact O(1) left-multiplication by X_q without modifying U_C or U_H."""
        self._amp_tables = None
        self._gt_int_cache = None
        v = self.v
        s = self.s
        fq = int(self.F[q])
        mq = int(self.M[q])
        xp = (fq & ~v) | (mq & v)
        zp = (mq & ~v) | (fq & v)
        b_sgn = -1.0 if (((fq & mq & v).bit_count() + (zp & s).bit_count()) & 1) else 1.0
        beta = (1.0, 1.0j, -1.0, -1.0j)[int(self.gamma[q])] * b_sgn
        self.omega *= beta
        self.s = s ^ xp

    def left_y(self, q: int) -> None:
        """Exact O(1) left-multiplication by Y_q = i X_q Z_q."""
        self.left_z(q)
        self.left_x(q)
        self.omega *= 1.0j

    def _right_s(self, a: int) -> None:
        if self._fast64:
            qa = np.uint64(a)
            fa = (self.F >> qa) & _U64_1
            self.M ^= fa << qa
            self.gamma[:] = (self.gamma + _U8_3 * fa.astype(np.uint8)) & _U8_3
            return
        ba = 1 << a
        F, M, gamma = self.F, self.M, self.gamma
        for p in range(self.n):
            if F[p] & ba:
                M[p] ^= ba
                gamma[p] = (gamma[p] - 1) & 3

    def _right_cz(self, a: int, b: int) -> None:
        if self._fast64:
            qa = np.uint64(a)
            qb = np.uint64(b)
            fa = (self.F >> qa) & _U64_1
            fb = (self.F >> qb) & _U64_1
            self.M ^= (fa << qb) ^ (fb << qa)
            self.gamma ^= (fa & fb).astype(np.uint8) << _U8_1
            return
        ba = 1 << a
        bb = 1 << b
        F, M, gamma = self.F, self.M, self.gamma
        for p in range(self.n):
            fp = F[p]
            fa_b = bool(fp & ba)
            fb_b = bool(fp & bb)
            if fa_b:
                M[p] ^= bb
            if fb_b:
                M[p] ^= ba
            if fa_b and fb_b:
                gamma[p] ^= 2

    def _right_cx_fanout(self, ctrl: int, target_mask: int) -> None:
        """Apply commuting fan-out of right-CNOTs CX(ctrl, j) for all j in target_mask."""
        if self._fast64:
            qc = np.uint64(ctrl)
            tmask = np.uint64(target_mask)
            f_mask = _U64_0 - ((self.F >> qc) & _U64_1)
            self.F ^= f_mask & tmask
            self.G ^= np.left_shift(_popcount_uint(self.G & tmask) & _U8_1, qc, dtype=np.uint64)
            self.M ^= np.left_shift(_popcount_uint(self.M & tmask) & _U8_1, qc, dtype=np.uint64)
            return
        bc = 1 << ctrl
        F, G, M = self.F, self.G, self.M
        for p in range(self.n):
            if F[p] & bc:
                F[p] ^= target_mask
            if (G[p] & target_mask).bit_count() & 1:
                G[p] ^= bc
            if (M[p] & target_mask).bit_count() & 1:
                M[p] ^= bc

    def _right_cx_fanin(self, ctrl_mask: int, target: int) -> None:
        """Apply commuting fan-in of right-CNOTs CX(j, target) for all j in ctrl_mask."""
        if self._fast64:
            qt = np.uint64(target)
            cmask = np.uint64(ctrl_mask)
            g_mask = _U64_0 - ((self.G >> qt) & _U64_1)
            m_mask = _U64_0 - ((self.M >> qt) & _U64_1)
            self.G ^= g_mask & cmask
            self.M ^= m_mask & cmask
            self.F ^= np.left_shift(_popcount_uint(self.F & cmask) & _U8_1, qt, dtype=np.uint64)
            return
        bt = 1 << target
        F, G, M = self.F, self.G, self.M
        for p in range(self.n):
            if G[p] & bt:
                G[p] ^= ctrl_mask
            if M[p] & bt:
                M[p] ^= ctrl_mask
            if (F[p] & ctrl_mask).bit_count() & 1:
                F[p] ^= bt

    def _right_cx(self, a: int, b: int) -> None:
        self._right_cx_fanout(a, 1 << b)

    def left_h(self, q: int) -> None:
        self._amp_tables = None
        self._gt_int_cache = None
        v = self.v
        s = self.s
        gq = int(self.G[q])
        fq = int(self.F[q])
        mq = int(self.M[q])

        t = s ^ (gq & v)
        alpha = -1.0 if ((gq & ~v & s).bit_count() & 1) else 1.0

        xp = (fq & ~v) | (mq & v)
        zp = (mq & ~v) | (fq & v)
        u = s ^ xp
        b_sgn = -1.0 if (((fq & mq & v).bit_count() + (zp & s).bit_count()) & 1) else 1.0
        beta = (1.0, 1.0j, -1.0, -1.0j)[int(self.gamma[q])] * b_sgn

        if t == u:
            self.omega *= (alpha + beta) * (0.5**0.5)
            self.s = t
            return

        self.omega *= alpha
        delta = beta / alpha
        d = t ^ u
        d0 = d & ~v
        d1 = d & v

        q0 = -1
        if d0:
            lsb0 = d0 & -d0
            q0 = lsb0.bit_length() - 1
            rem0 = d0 ^ lsb0
            if rem0:
                self._right_cx_fanout(q0, rem0)
                if (t >> q0) & 1:
                    t ^= rem0
                if (u >> q0) & 1:
                    u ^= rem0

        q1 = -1
        if d1:
            lsb1 = d1 & -d1
            q1 = lsb1.bit_length() - 1
            rem1 = d1 ^ lsb1
            if rem1:
                self._right_cx_fanin(rem1, q1)
                if (t >> q1) & 1:
                    t ^= rem1
                if (u >> q1) & 1:
                    u ^= rem1

        if d0 and d1:
            self._right_cz(q1, q0)
            if (t >> q0) & 1:
                t ^= 1 << q1
            if (u >> q0) & 1:
                u ^= 1 << q1
            r = q0
        else:
            r = q0 if d0 else q1

        if (t >> r) & 1:
            t, u = u, t
            self.omega *= delta
            delta = delta.conjugate()

        if delta.real > 0.5:
            d_idx = 0
        elif delta.real < -0.5:
            d_idx = 2
        elif delta.imag > 0.5:
            d_idx = 1
        else:
            d_idx = 3

        br = 1 << r
        if not (v & br):
            self.v = v | br
            if d_idx == 0:
                self.s = t
            elif d_idx == 2:
                self.s = u
            elif d_idx == 1:
                self._right_s(r)
                self.s = t
            else:
                self._right_s(r)
                self.s = u
        else:
            if d_idx == 0:
                self.v = v ^ br
                self.s = t
            elif d_idx == 2:
                self.v = v ^ br
                self.s = u
            elif d_idx == 1:
                self._right_s(r)
                self.s = u
                self.omega *= cmath.exp(0.25j * math.pi)
            else:
                self._right_s(r)
                self.s = t
                self.omega *= cmath.exp(-0.25j * math.pi)

    def apply_clifford(self, name: str, qubits: tuple[int, ...]) -> None:
        if name in {"id", "i"}:
            return
        if name == "s":
            self.left_s(qubits[0])
        elif name == "z":
            self.left_z(qubits[0])
        elif name == "sdg":
            self.left_sdg(qubits[0])
        elif name == "h":
            self.left_h(qubits[0])
        elif name == "x":
            self.left_x(qubits[0])
        elif name == "y":
            self.left_y(qubits[0])
        elif name == "sx":
            q = qubits[0]
            self.left_h(q)
            self.left_s(q)
            self.left_h(q)
        elif name == "sxdg":
            q = qubits[0]
            self.left_h(q)
            self.left_sdg(q)
            self.left_h(q)
        elif name == "cx":
            self.left_cx(qubits[0], qubits[1])
        elif name == "cz":
            self.left_cz(qubits[0], qubits[1])
        elif name == "cy":
            c, t = qubits
            self.left_sdg(t)
            self.left_cx(c, t)
            self.left_s(t)
        elif name == "swap":
            self.left_swap(qubits[0], qubits[1])
        elif name == "iswap":
            a, b = qubits
            self.left_swap(a, b)
            self.left_cz(a, b)
            self.left_s(a)
            self.left_s(b)
        else:
            raise ValidationError(f"Unsupported Clifford gate {name!r} in CH-form.")

    def _get_amp_tables(self) -> tuple[Any, ...]:
        """Build and cache byte-chunked lookup tables for O(n/8) batched amplitudes (n <= 64)."""
        if self._amp_tables is not None:
            return self._amp_tables
        n = self.n
        n_bytes = max(1, (n + 7) // 8)
        full_mask = (1 << n) - 1
        nv_mask = np.uint64(full_mask & ~self.v)
        s_nv = np.uint64(self.s & ~self.v)
        sv_mask = np.uint64(self.s & self.v)

        F = self.F
        M = self.M
        gamma = self.gamma

        F_nv = F & nv_mask
        T_nv = _build_xor_byte_table(F_nv, n_bytes)
        T_gamma = _build_mod4_byte_table(gamma, n_bytes)

        shifts = np.arange(n, dtype=np.uint64)
        Q_row = np.zeros(n, dtype=np.uint64)
        for p in range(n - 1):
            mp = M[p]
            if mp:
                par = _popcount_uint(mp & F[p + 1 :]) & _U64_1
                if np.any(par):
                    Q_row[p] = np.bitwise_or.reduce(par << shifts[p + 1 :])
        T_Q = _build_xor_byte_table(Q_row, n_bytes)

        h_bits = _popcount_uint(F & sv_mask) & _U64_1
        h_vec = np.bitwise_or.reduce(h_bits << shifts) if n > 0 else _U64_0

        scale = self.omega * (2.0 ** (-0.5 * self.v.bit_count()))
        phase_lut = scale * _POW_NEG_I

        self._amp_tables = (n_bytes, s_nv, h_vec, T_nv, T_gamma, T_Q, phase_lut)
        return self._amp_tables

    def amplitudes_batch_sparse(self, y_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (alive_indices, alive_amplitudes) for nonzero <y | omega U_C U_H |
        s> (n <= 64).
        """
        if not self._fast64:
            raise ValidationError("amplitudes_batch_sparse requires n <= 64.")
        B = y_arr.shape[0]
        if B == 0:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.complex128)
        if self.n == 0:
            return np.arange(B, dtype=np.intp), np.full(B, self.omega, dtype=np.complex128)

        n_bytes, s_nv, h_vec, T_nv, T_gamma, T_Q, phase_lut = self._get_amp_tables()
        y_c = np.ascontiguousarray(y_arr, dtype=np.uint64)
        yb = y_c.view(np.uint8).reshape(B, 8)

        acc_nv = T_nv[0, yb[:, 0]].copy()
        for c in range(1, n_bytes):
            acc_nv ^= T_nv[c, yb[:, c]]

        alive_idx = np.flatnonzero(acc_nv == s_nv)
        if alive_idx.size == 0:
            return alive_idx, np.empty(0, dtype=np.complex128)

        y_a = y_c[alive_idx]
        yb_a = yb[alive_idx]

        lin_g = T_gamma[0, yb_a[:, 0]].copy()
        acc_q = T_Q[0, yb_a[:, 0]].copy()
        for c in range(1, n_bytes):
            lin_g = (lin_g + T_gamma[c, yb_a[:, c]]) & _U8_3
            acc_q ^= T_Q[c, yb_a[:, c]]

        quad_h_par = (_popcount_uint(y_a & (acc_q ^ h_vec)) & _U64_1).astype(np.uint8)
        total_exp = (lin_g + (quad_h_par << _U8_1)) & _U8_3
        return alive_idx, phase_lut[total_exp]

    def amplitudes_batch(self, y_arr: np.ndarray) -> np.ndarray:
        """Evaluate exact <y | omega U_C U_H | s> for a 1D uint64 array of bitstrings (n <= 64)."""
        if not self._fast64:
            raise ValidationError("amplitudes_batch requires n <= 64.")
        B = y_arr.shape[0]
        out = np.zeros(B, dtype=np.complex128)
        alive_idx, alive_amps = self.amplitudes_batch_sparse(y_arr)
        if alive_idx.size:
            out[alive_idx] = alive_amps
        return out

    def sample_support_u64(self, count: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `count` uniform bitstrings from the exact computational-basis support of |phi_0>."""
        if not self._fast64:
            raise ValidationError("sample_support_u64 requires n <= 64.")
        n = self.n
        if n == 0:
            return np.zeros(count, dtype=np.uint64)
        v_u64 = np.uint64(self.v)
        s_nv = np.uint64(self.s & ~self.v)
        if self.v == 0:
            u = np.full(count, s_nv, dtype=np.uint64)
        else:
            rand_u64 = rng.integers(0, 1 << 64, size=count, dtype=np.uint64)
            u = s_nv | (rand_u64 & v_u64)

        shifts = np.arange(n, dtype=np.uint64)
        G_T = np.zeros(n, dtype=np.uint64)
        for k in range(n):
            col_bits = (self.G >> np.uint64(k)) & _U64_1
            if np.any(col_bits):
                G_T[k] = np.bitwise_or.reduce(col_bits << shifts)

        n_bytes = max(1, (n + 7) // 8)
        T_GT = _build_xor_byte_table(G_T, n_bytes)
        ub = np.ascontiguousarray(u, dtype=np.uint64).view(np.uint8).reshape(count, 8)
        y = T_GT[0, ub[:, 0]].copy()
        for c in range(1, n_bytes):
            y ^= T_GT[c, ub[:, c]]
        return y

    def sample_support_ints(self, count: int, rng: np.random.Generator) -> list[int]:
        """Draw `count` uniform bitstrings from |phi_0> support as arbitrary-width Python ints."""
        n = self.n
        if n == 0:
            return [0] * count
        if self._fast64:
            return [int(v) for v in self.sample_support_u64(count, rng).tolist()]
        gt_cache = getattr(self, "_gt_int_cache", None)
        if gt_cache is None:
            G_T = [0] * n
            for p in range(n):
                gp = int(self.G[p])
                bit_p = 1 << p
                while gp:
                    lsb = gp & -gp
                    G_T[lsb.bit_length() - 1] |= bit_p
                    gp ^= lsb
            self._gt_int_cache = G_T
        else:
            G_T = gt_cache
        v_int = int(self.v)
        s_nv = int(self.s) & ~v_int
        n_words = (n + 63) // 64
        out: list[int] = []
        if v_int == 0:
            y0 = 0
            rem = s_nv
            while rem:
                lsb = rem & -rem
                y0 ^= G_T[lsb.bit_length() - 1]
                rem ^= lsb
            return [y0] * count
        words = rng.integers(0, 1 << 64, size=(count, n_words), dtype=np.uint64)
        for i in range(count):
            r = 0
            for w in range(n_words):
                r |= int(words[i, w]) << (64 * w)
            u = s_nv | (r & v_int)
            y = 0
            rem = u
            while rem:
                lsb = rem & -rem
                y ^= G_T[lsb.bit_length() - 1]
                rem ^= lsb
            out.append(y)
        return out

    def amplitude(self, x_int: int) -> complex:
        """Exact <x | omega U_C U_H | s> with full global phase."""
        if self._fast64 and self._amp_tables is not None:
            return complex(self.amplitudes_batch(np.array([x_int], dtype=np.uint64))[0])
        acc_x = 0
        acc_z = 0
        acc_exp = 0
        F, M, gamma = self.F, self.M, self.gamma
        rem = int(x_int)
        while rem:
            lsb = rem & -rem
            p = lsb.bit_length() - 1
            fp = int(F[p])
            acc_exp = (acc_exp + int(gamma[p]) + 2 * ((acc_z & fp).bit_count() & 1)) & 3
            acc_x ^= fp
            acc_z ^= int(M[p])
            rem ^= lsb
        if (acc_x ^ self.s) & ~self.v:
            return 0.0j
        h_phase = -1.0 if ((acc_x & self.s & self.v).bit_count() & 1) else 1.0
        inv_i = (1.0, -1.0j, -1.0, 1.0j)[acc_exp]
        return self.omega * inv_i * h_phase * (2.0 ** (-0.5 * self.v.bit_count()))


def _bitstring_to_wire_int(bits: str) -> int:
    """Convert big-endian bitstring 'b0 b1 ...' (wire 0 = bits[0]) to wire-0=LSB integer."""
    val = 0
    for q, ch in enumerate(bits):
        if ch == "1":
            val |= 1 << q
    return val


def _wire_int_to_bitstring(x_wire: int, n: int) -> str:
    """Convert wire-0=LSB integer back to big-endian bitstring of length n."""
    return "".join("1" if ((x_wire >> q) & 1) else "0" for q in range(n))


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
      branching over bit-packed CH-form tableaux (for moderate non-Clifford count).
    - Vectorized batch amplitude/probability queries and Metropolis-Hastings sampling.
    """

    circuit: Circuit
    observables: tuple[PauliString | Hamiltonian, ...]
    non_clifford_count: int
    max_non_clifford: int = 12
    max_memory_mb: float | None = None
    _compiled_ops: tuple[tuple[str, tuple[int, ...], float | None], ...] = field(
        default=(), repr=False
    )
    _global_phase: complex = field(default=1.0 + 0.0j, repr=False)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False, hash=False)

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

        gp_val = float(circ.global_phase.evaluate({}))
        scalar_phase: complex = cmath.exp(1j * gp_val) if gp_val != 0.0 else (1.0 + 0.0j)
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
                is_cl, q_mod8 = _is_clifford_angle(ang)
                q_turns = q_mod8 % 4
                half_sign = -1.0 if q_mod8 >= 4 else 1.0
                if is_cl and name in {"p", "u1"}:
                    if q_turns == 1:
                        compiled.append(("s", tuple(op.qubits), None))
                    elif q_turns == 2:
                        compiled.append(("z", tuple(op.qubits), None))
                    elif q_turns == 3:
                        compiled.append(("sdg", tuple(op.qubits), None))
                elif is_cl and name == "rz":
                    scalar_phase *= half_sign
                    if q_turns == 1:
                        compiled.append(("s", tuple(op.qubits), None))
                        scalar_phase *= cmath.exp(-0.25j * math.pi)
                    elif q_turns == 2:
                        compiled.append(("z", tuple(op.qubits), None))
                        scalar_phase *= -1.0j
                    elif q_turns == 3:
                        compiled.append(("sdg", tuple(op.qubits), None))
                        scalar_phase *= cmath.exp(-0.75j * math.pi)
                elif is_cl and name == "rx":
                    scalar_phase *= half_sign
                    if q_turns == 1:
                        compiled.append(("sx", tuple(op.qubits), None))
                        scalar_phase *= cmath.exp(-0.25j * math.pi)
                    elif q_turns == 2:
                        compiled.append(("x", tuple(op.qubits), None))
                        scalar_phase *= -1.0j
                    elif q_turns == 3:
                        compiled.append(("sxdg", tuple(op.qubits), None))
                        scalar_phase *= cmath.exp(-0.75j * math.pi)
                elif is_cl and name == "ry" and q_turns in (0, 2):
                    scalar_phase *= half_sign
                    if q_turns == 2:
                        compiled.append(("y", tuple(op.qubits), None))
                        scalar_phase *= -1.0j
                elif is_cl and name in {"rxx", "ryy", "rzz"} and q_turns == 0:
                    scalar_phase *= half_sign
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
            _global_phase=scalar_phase,
        )

    def _expectation_pauli_string(self, paulis: str) -> tuple[float, int]:
        """Exact Heisenberg propagation of a single Pauli string returning (value,
        peak_branches).
        """
        n = self.circuit.num_qubits
        if len(paulis) != n:
            raise ValidationError(
                f"PauliString length {len(paulis)} does not match circuit qubits {n}."
            )
        x0, z0 = _pauli_string_to_xz(paulis)
        if x0 == 0 and z0 == 0:
            return 1.0, 1

        sx, sz, sc = x0, z0, 1.0
        ops = self._compiled_ops
        idx = len(ops) - 1
        peak_branches = 1

        while idx >= 0:
            name, qubits, angle = ops[idx]
            idx -= 1
            if name in _CLIFFORD_FIXED:
                sx, sz, sgn = _heisenberg_clifford_step(name, qubits, sx, sz, 1)
                if sgn == -1:
                    sc = -sc
            else:
                qx, qz, theta = _rotation_generator(name, qubits, angle or 0.0)
                if _pauli_commutes(sx, sz, qx, qz):
                    continue
                c_th = math.cos(theta)
                s_th = math.sin(theta)
                c1 = sc * c_th
                rx, rz, sgn = _i_q_times_p(qx, qz, sx, sz)
                c2 = sc * s_th * sgn
                keep1 = abs(c1) > 1e-15
                keep2 = abs(c2) > 1e-15
                if keep1 and not keep2:
                    sc = c1
                    continue
                if keep2 and not keep1:
                    sx, sz, sc = rx, rz, c2
                    continue
                if not keep1 and not keep2:
                    return 0.0, peak_branches
                peak_branches = 2
                if n <= 64:
                    return self._expectation_vec64(
                        np.array([sx, rx], dtype=np.uint64),
                        np.array([sz, rz], dtype=np.uint64),
                        np.array([c1, c2], dtype=np.float64),
                        ops,
                        idx,
                        peak_branches,
                    )
                return self._expectation_vec_mw(n, sx, sz, c1, rx, rz, c2, ops, idx, peak_branches)

        val = sc if sx == 0 else 0.0
        if not math.isfinite(val):
            raise NumericalError("ExtendedStabilizerPlan produced non-finite expectation.")
        return float(val), peak_branches

    @staticmethod
    def _expectation_vec64(
        x: np.ndarray,
        z: np.ndarray,
        coeff: np.ndarray,
        ops: tuple[tuple[str, tuple[int, ...], float | None], ...],
        start_idx: int,
        peak_branches: int,
    ) -> tuple[float, int]:
        coeff_u64 = coeff.view(np.uint64)
        for idx in range(start_idx, -1, -1):
            name, qubits, angle = ops[idx]
            if name in _CLIFFORD_FIXED:
                _heisenberg_clifford_vec64(name, qubits, x, z, coeff_u64)
                continue

            qx_i, qz_i, theta = _rotation_generator(name, qubits, angle or 0.0)
            qx = np.uint64(qx_i)
            qz = np.uint64(qz_i)

            if qx == _U64_0 and len(qubits) == 1:
                q_shift = np.uint64(qubits[0])
                anti = ((x >> q_shift) & _U64_1) != _U64_0
            elif qz == _U64_0 and len(qubits) == 1:
                q_shift = np.uint64(qubits[0])
                anti = ((z >> q_shift) & _U64_1) != _U64_0
            elif len(qubits) == 1:
                q_shift = np.uint64(qubits[0])
                anti = (((x ^ z) >> q_shift) & _U64_1) != _U64_0
            else:
                anti = (_popcount_uint((x & qz) ^ (z & qx)) & _U64_1) != _U64_0

            if not np.any(anti):
                continue

            c_th = math.cos(theta)
            s_th = math.sin(theta)
            xa = x[anti]
            za = z[anti]
            ca = coeff[anti]

            rx = xa ^ qx
            rz = za ^ qz
            if len(qubits) == 1:
                q_shift = np.uint64(qubits[0])
                if qx == _U64_0:
                    neg_mask = ((za >> q_shift) & _U64_1) ^ _U64_1
                elif qz == _U64_0:
                    neg_mask = (xa >> q_shift) & _U64_1
                else:
                    neg_mask = ((xa >> q_shift) & _U64_1) ^ _U64_1
                c_new = np.ascontiguousarray(ca * s_th, dtype=np.float64)
                c_new.view(np.uint64)[:] ^= neg_mask << _U64_63
            else:
                q_ox = qx & ~qz
                q_oz = qz & ~qx
                q_y = qx & qz
                p_ox = xa & ~za
                p_oz = za & ~xa
                p_y = xa & za
                plus = (q_ox & p_y) | (q_y & p_oz) | (q_oz & p_ox)
                minus = (q_y & p_ox) | (q_oz & p_y) | (q_ox & p_oz)
                exp = (
                    1
                    + _popcount_uint(plus).astype(np.int16)
                    - _popcount_uint(minus).astype(np.int16)
                ) & 3
                sgn = np.where(exp == 0, 1.0, -1.0)
                c_new = ca * (s_th * sgn)

            if abs(c_th) <= 1e-15:
                comm = ~anti
                x_all = np.concatenate((x[comm], rx))
                z_all = np.concatenate((z[comm], rz))
                c_all = np.concatenate((coeff[comm], c_new))
            elif abs(s_th) <= 1e-15:
                coeff[anti] = ca * c_th
                continue
            else:
                coeff[anti] = ca * c_th
                x_all = np.concatenate((x, rx))
                z_all = np.concatenate((z, rz))
                c_all = np.concatenate((coeff, c_new))

            x, z, coeff = _merge_pauli_terms_u64(x_all, z_all, c_all)
            if x.size == 0:
                return 0.0, peak_branches
            coeff_u64 = coeff.view(np.uint64)
            if x.size > peak_branches:
                peak_branches = int(x.size)

        val = float(math.fsum(coeff[x == _U64_0].tolist()))
        if not math.isfinite(val):
            raise NumericalError("ExtendedStabilizerPlan produced non-finite expectation.")
        return val, peak_branches

    @staticmethod
    def _expectation_vec_mw(
        n: int,
        sx: int,
        sz: int,
        c1: float,
        rx: int,
        rz: int,
        c2: float,
        ops: tuple[tuple[str, tuple[int, ...], float | None], ...],
        start_idx: int,
        peak_branches: int,
    ) -> tuple[float, int]:
        n_words = (n + 63) // 64
        mask64 = (1 << 64) - 1
        x = np.zeros((2, n_words), dtype=np.uint64)
        z = np.zeros((2, n_words), dtype=np.uint64)
        for w in range(n_words):
            sh = w * 64
            x[0, w] = (sx >> sh) & mask64
            z[0, w] = (sz >> sh) & mask64
            x[1, w] = (rx >> sh) & mask64
            z[1, w] = (rz >> sh) & mask64
        coeff = np.array([c1, c2], dtype=np.float64)
        coeff_u64 = coeff.view(np.uint64)

        for idx in range(start_idx, -1, -1):
            name, qubits, angle = ops[idx]
            if name in _CLIFFORD_FIXED:
                _heisenberg_clifford_vec_mw(name, qubits, x, z, coeff_u64)
                continue

            qx_i, qz_i, theta = _rotation_generator(name, qubits, angle or 0.0)
            qx_w = np.array([(qx_i >> (w * 64)) & mask64 for w in range(n_words)], dtype=np.uint64)
            qz_w = np.array([(qz_i >> (w * 64)) & mask64 for w in range(n_words)], dtype=np.uint64)

            anti = (
                _popcount_uint((x & qz_w) ^ (z & qx_w)).sum(axis=1, dtype=np.uint64) & _U64_1
            ) != _U64_0
            if not np.any(anti):
                continue

            c_th = math.cos(theta)
            s_th = math.sin(theta)
            xa = x[anti]
            za = z[anti]
            ca = coeff[anti]

            rx_a = xa ^ qx_w
            rz_a = za ^ qz_w
            q_ox = qx_w & ~qz_w
            q_oz = qz_w & ~qx_w
            q_y = qx_w & qz_w
            p_ox = xa & ~za
            p_oz = za & ~xa
            p_y = xa & za
            plus = (q_ox & p_y) | (q_y & p_oz) | (q_oz & p_ox)
            minus = (q_y & p_ox) | (q_oz & p_y) | (q_ox & p_oz)
            exp = (
                1
                + _popcount_uint(plus).sum(axis=1, dtype=np.int32)
                - _popcount_uint(minus).sum(axis=1, dtype=np.int32)
            ) & 3
            sgn = np.where(exp == 0, 1.0, -1.0)
            c_new = ca * (s_th * sgn)

            if abs(c_th) <= 1e-15:
                comm = ~anti
                x_all = np.concatenate((x[comm], rx_a), axis=0)
                z_all = np.concatenate((z[comm], rz_a), axis=0)
                c_all = np.concatenate((coeff[comm], c_new))
            elif abs(s_th) <= 1e-15:
                coeff[anti] = ca * c_th
                continue
            else:
                coeff[anti] = ca * c_th
                x_all = np.concatenate((x, rx_a), axis=0)
                z_all = np.concatenate((z, rz_a), axis=0)
                c_all = np.concatenate((coeff, c_new))

            x, z, coeff = _merge_pauli_terms_mw(x_all, z_all, c_all)
            if x.shape[0] == 0:
                return 0.0, peak_branches
            coeff_u64 = coeff.view(np.uint64)
            if x.shape[0] > peak_branches:
                peak_branches = int(x.shape[0])

        zero_x = ~np.any(x, axis=1)
        val = float(math.fsum(coeff[zero_x].tolist()))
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

    def _validate_bitstring(self, bitstring: str | int) -> str:
        n = self.circuit.num_qubits
        if isinstance(bitstring, bool):
            raise ValidationError("Bitstring must be a '0'/'1' string or non-boolean integer.")
        if isinstance(bitstring, (int, np.integer)):
            bit_int = int(bitstring)
            if bit_int < 0 or bit_int >= (1 << n):
                raise ValidationError(f"Bitstring integer {bit_int} out of range for {n} qubits.")
            return format(bit_int, f"0{n}b")
        bits = str(bitstring)
        if len(bits) != n or any(ch not in "01" for ch in bits):
            raise ValidationError(f"Bitstring must have length {n} with '0'/'1' characters.")
        return bits

    def _get_cached_dense_sv(self) -> np.ndarray:
        sv = self._cache.get("dense_sv")
        if sv is None:
            from .dense import statevector

            sv = statevector(self.circuit)
            self._cache["dense_sv"] = sv
        return sv

    def _prepare_ch_decomposition(self) -> dict[str, Any]:
        """Build and cache the commuted Pauli-branch expansion and evolved CH-form base state."""
        decomp = self._cache.get("ch_decomp")
        if decomp is not None:
            return decomp

        n = self.circuit.num_qubits
        cliff_ops: list[tuple[str, tuple[int, ...]]] = []
        nc_positions: list[tuple[int, str, tuple[int, ...], float]] = []
        for name, qubits, angle in self._compiled_ops:
            if name in _CLIFFORD_FIXED:
                cliff_ops.append((name, qubits))
            else:
                nc_positions.append((len(cliff_ops), name, qubits, angle or 0.0))

        ch_state = _CHFormState(n)
        for cname, cqubits in cliff_ops:
            ch_state.apply_clifford(cname, cqubits)

        conjugated: list[tuple[int, int, complex, complex]] = []
        for pos, name, qubits, angle in nc_positions:
            qx, qz, theta = _rotation_generator(name, qubits, angle)
            sgn = 1
            for cname, cqubits in cliff_ops[pos:]:
                qx, qz, sgn = _heisenberg_clifford_step(
                    _INV_CLIFFORD_MAP[cname], cqubits, qx, qz, sgn
                )
            gphase = 1.0 + 0.0j
            if name == "t":
                gphase = cmath.exp(1j * math.pi / 8.0)
            elif name == "tdg":
                gphase = cmath.exp(-1j * math.pi / 8.0)
            elif name in {"p", "u1"}:
                gphase = cmath.exp(0.5j * theta)
            c0 = gphase * math.cos(0.5 * theta)
            c1 = gphase * (-1j * math.sin(0.5 * theta)) * sgn
            conjugated.append((qx, qz, c0, c1))

        if n <= 64:
            bx = np.array([0], dtype=np.uint64)
            bz = np.array([0], dtype=np.uint64)
            coeffs = np.array([1.0 + 0.0j], dtype=np.complex128)
            for qx_i, qz_i, c0, c1 in conjugated:
                qx = np.uint64(qx_i)
                qz = np.uint64(qz_i)
                has0 = abs(c0) > 1e-15
                has1 = abs(c1) > 1e-15
                if not has0 and not has1:
                    bx = bx[:0]
                    bz = bz[:0]
                    coeffs = coeffs[:0]
                    break
                if has1:
                    nx = bx ^ qx
                    nz = bz ^ qz
                    q_ox = qx & ~qz
                    q_oz = qz & ~qx
                    q_y = qx & qz
                    b_ox = bx & ~bz
                    b_oz = bz & ~bx
                    b_y = bx & bz
                    plus = (q_ox & b_y) | (q_y & b_oz) | (q_oz & b_ox)
                    minus = (q_y & b_ox) | (q_oz & b_y) | (q_ox & b_oz)
                    exp = (
                        _popcount_uint(plus).astype(np.int16)
                        - _popcount_uint(minus).astype(np.int16)
                    ) & 3
                    c_new = coeffs * (c1 * _POW_I[exp])
                    if has0:
                        bx_all = np.concatenate((bx, nx))
                        bz_all = np.concatenate((bz, nz))
                        c_all = np.concatenate((coeffs * c0, c_new))
                        bx, bz, coeffs = _merge_pauli_terms_u64(bx_all, bz_all, c_all)
                    else:
                        bx, bz, coeffs = _merge_pauli_terms_u64(nx, nz, c_new)
                else:
                    coeffs = coeffs * c0

            if bx.size > 0:
                y_cnt = _popcount_uint(bx & bz) & _U8_3
                z_self = np.where((y_cnt & _U8_1) != 0, -1.0, 1.0)
                eff_coeffs = np.ascontiguousarray(
                    self._global_phase * coeffs * _POW_I[y_cnt] * z_self,
                    dtype=np.complex128,
                )
            else:
                eff_coeffs = np.empty(0, dtype=np.complex128)

            ch_state._get_amp_tables()
            decomp = {
                "fast64": True,
                "ch_state": ch_state,
                "bx": bx,
                "bz": bz,
                "eff_coeffs": eff_coeffs,
            }
        else:
            pauli_branches: list[tuple[complex, int, int]] = [(1.0 + 0.0j, 0, 0)]
            for qx, qz, c0, c1 in conjugated:
                nxt: dict[tuple[int, int], complex] = {}
                for coeff, bx_i, bz_i in pauli_branches:
                    if abs(c0) > 1e-15:
                        nxt[(bx_i, bz_i)] = nxt.get((bx_i, bz_i), 0.0j) + coeff * c0
                    if abs(c1) > 1e-15:
                        nx = qx ^ bx_i
                        nz = qz ^ bz_i
                        q_ox, q_oz, q_y = qx & ~qz, qz & ~qx, qx & qz
                        b_ox, b_oz, b_y = bx_i & ~bz_i, bz_i & ~bx_i, bx_i & bz_i
                        plus = (q_ox & b_y) | (q_y & b_oz) | (q_oz & b_ox)
                        minus = (q_y & b_ox) | (q_oz & b_y) | (q_ox & b_oz)
                        ph = (1.0, 1.0j, -1.0, -1.0j)[(plus.bit_count() - minus.bit_count()) & 3]
                        nxt[(nx, nz)] = nxt.get((nx, nz), 0.0j) + coeff * c1 * ph
                pauli_branches = [(c, kx, kz) for (kx, kz), c in nxt.items() if abs(c) > 1e-15]
            decomp = {
                "fast64": False,
                "ch_state": ch_state,
                "branches": pauli_branches,
            }

        self._cache["ch_decomp"] = decomp
        return decomp

    def _amplitudes_u64_targets(self, x_targets: np.ndarray) -> np.ndarray:
        """Vectorized batch evaluation of <x | U | 0^n> for uint64 wire-0=LSB
        bitstrings (n <= 64).
        """
        decomp = self._prepare_ch_decomposition()
        ch_state: _CHFormState = decomp["ch_state"]
        bx: np.ndarray = decomp["bx"]
        bz: np.ndarray = decomp["bz"]
        eff_coeffs: np.ndarray = decomp["eff_coeffs"]

        k_total = x_targets.shape[0]
        chi = bx.shape[0]
        if k_total == 0:
            return np.empty(0, dtype=np.complex128)
        if chi == 0:
            return np.zeros(k_total, dtype=np.complex128)

        chunk_k = max(1, min(k_total, 65536 // max(1, chi)))
        out = np.empty(k_total, dtype=np.complex128)

        for start in range(0, k_total, chunk_k):
            end = min(k_total, start + chunk_k)
            xc = x_targets[start:end]
            ck = end - start
            y_flat = (xc[:, None] ^ bx[None, :]).ravel()
            alive_idx, alive_amps = ch_state.amplitudes_batch_sparse(y_flat)
            if alive_idx.size == 0:
                out[start:end] = 0.0j
                continue
            rows = alive_idx // chi
            cols = alive_idx - rows * chi
            z_par = _popcount_uint(bz[cols] & xc[rows]) & _U64_1
            vals = eff_coeffs[cols] * alive_amps
            vals = np.where(z_par != _U64_0, -vals, vals)
            acc_re = np.bincount(rows, weights=vals.real, minlength=ck)
            acc_im = np.bincount(rows, weights=vals.imag, minlength=ck)
            out[start:end] = acc_re + 1j * acc_im

        return out

    def probability(self, bitstring: str | int) -> float:
        """Exact computational-basis probability |<x|U|0^n>|^2."""
        amp = self.amplitude(bitstring)
        return float(amp.real * amp.real + amp.imag * amp.imag)

    def probabilities(self, bitstrings: Sequence[str | int]) -> np.ndarray:
        """Exact computational-basis probabilities |<x|U|0^n>|^2 for a sequence of bitstrings."""
        amps = self.amplitudes(bitstrings)
        return (amps.real * amps.real + amps.imag * amps.imag).astype(np.float64)

    def amplitude(self, bitstring: str | int) -> complex:
        """Exact computational-basis amplitude <x|U|0^n>."""
        bits = self._validate_bitstring(bitstring)
        n = self.circuit.num_qubits
        if n <= 12:
            sv = self._get_cached_dense_sv()
            return complex(sv[int(bits, 2)])
        return self._amplitude_via_commuted_paulis(bits)

    def _amplitude_via_commuted_paulis(
        self,
        bits: str,
        _unused_branches: list | None = None,
    ) -> complex:
        """Exact <x|U|0^n> via commuted Pauli branches on the cached CH-form base state."""
        decomp = self._prepare_ch_decomposition()
        x_target = _bitstring_to_wire_int(bits)
        if decomp["fast64"]:
            res = self._amplitudes_u64_targets(np.array([x_target], dtype=np.uint64))
            return complex(res[0])

        ch_state: _CHFormState = decomp["ch_state"]
        pauli_branches: list[tuple[complex, int, int]] = decomp["branches"]
        re_terms: list[float] = []
        im_terms: list[float] = []
        for coeff, bx, bz in pauli_branches:
            y_b = x_target ^ bx
            amp0 = ch_state.amplitude(y_b)
            if amp0 == 0.0j:
                continue
            y_cnt = (bx & bz).bit_count()
            z_par = _bit_parity(bz & y_b)
            p_elem = (-1 if z_par else 1) * (1.0, 1.0j, -1.0, -1.0j)[y_cnt & 3]
            val = coeff * p_elem * amp0
            re_terms.append(val.real)
            im_terms.append(val.imag)

        return self._global_phase * complex(math.fsum(re_terms), math.fsum(im_terms))

    def amplitudes(self, bitstrings: Sequence[str | int]) -> np.ndarray:
        """Compute exact amplitudes for a sequence of computational-basis bitstrings."""
        n = self.circuit.num_qubits
        if len(bitstrings) == 0:
            return np.empty(0, dtype=np.complex128)
        validated = [self._validate_bitstring(b) for b in bitstrings]
        if n <= 12:
            sv = self._get_cached_dense_sv()
            indices = np.fromiter(
                (int(b, 2) for b in validated), dtype=np.intp, count=len(validated)
            )
            return np.asarray(sv[indices], dtype=np.complex128)
        if n <= 64:
            x_targets = np.fromiter(
                (_bitstring_to_wire_int(b) for b in validated),
                dtype=np.uint64,
                count=len(validated),
            )
            return self._amplitudes_u64_targets(x_targets)
        return np.array(
            [self._amplitude_via_commuted_paulis(b) for b in validated], dtype=np.complex128
        )

    def sample(
        self,
        shots: int = 1024,
        *,
        seed: int | None = None,
        burn_in: int = 64,
        thin: int = 4,
    ) -> dict[str, int]:
        """Sample computational-basis bitstrings from |<x|U|0^n>|^2.

        Uses exact multinomial sampling for n <= 12 and vectorized multi-chain
        Metropolis-Hastings over the CH-form stabilizer support for n > 12.
        """
        if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or int(shots) <= 0:
            raise ValidationError("shots must be a positive integer.")
        shots = int(shots)
        n = self.circuit.num_qubits
        rng = np.random.default_rng(seed)

        if n == 0:
            return {"": shots}

        if n <= 12:
            sv = self._get_cached_dense_sv()
            probs = (sv.real * sv.real + sv.imag * sv.imag).astype(np.float64)
            probs /= probs.sum()
            draws = rng.choice(1 << n, size=shots, p=probs)
            uniq, cnts = np.unique(draws, return_counts=True)
            return {format(int(u), f"0{n}b"): int(c) for u, c in zip(uniq, cnts, strict=True)}

        if n > 64:
            from collections import Counter

            decomp = self._prepare_ch_decomposition()
            ch_state: _CHFormState = decomp["ch_state"]
            pauli_branches: list[tuple[complex, int, int]] = decomp["branches"]
            bx_list = [bx for _, bx, _ in pauli_branches]
            chi = len(bx_list)

            def _eval_prob_int(x_target: int) -> float:
                re_terms: list[float] = []
                im_terms: list[float] = []
                for coeff, bx_i, bz_i in pauli_branches:
                    y_b = x_target ^ bx_i
                    amp0 = ch_state.amplitude(y_b)
                    if amp0 == 0.0j:
                        continue
                    y_cnt = (bx_i & bz_i).bit_count()
                    z_par = _bit_parity(bz_i & y_b)
                    p_elem = (-1 if z_par else 1) * (1.0, 1.0j, -1.0, -1.0j)[y_cnt & 3]
                    val = coeff * p_elem * amp0
                    re_terms.append(val.real)
                    im_terms.append(val.imag)
                amp = self._global_phase * complex(math.fsum(re_terms), math.fsum(im_terms))
                return float(amp.real * amp.real + amp.imag * amp.imag)

            num_chains = min(shots, 64)
            state_x = ch_state.sample_support_ints(num_chains, rng)
            if chi > 1:
                picks = rng.integers(0, chi, size=num_chains).tolist()
                state_x = [sx ^ bx_list[pk] for sx, pk in zip(state_x, picks, strict=True)]
            cur_prob = [_eval_prob_int(sx) for sx in state_x]

            for _ in range(8):
                dead_idx = [i for i, pr in enumerate(cur_prob) if pr <= 1e-30]
                if not dead_idx:
                    break
                cands = ch_state.sample_support_ints(len(dead_idx), rng)
                if chi > 1:
                    picks = rng.integers(0, chi, size=len(dead_idx)).tolist()
                    cands = [cx ^ bx_list[pk] for cx, pk in zip(cands, picks, strict=True)]
                for idx_c, cx in zip(dead_idx, cands, strict=True):
                    state_x[idx_c] = cx
                    cur_prob[idx_c] = _eval_prob_int(cx)

            steps_per_chain = (shots + num_chains - 1) // num_chains
            thin_eff = max(1, thin)
            total_steps = burn_in + steps_per_chain * thin_eff
            collected_ints: list[int] = []

            for step in range(total_steps):
                if chi > 1 and (step & 1):
                    picks = rng.integers(0, chi, size=num_chains).tolist()
                    props = [sx ^ bx_list[pk] for sx, pk in zip(state_x, picks, strict=True)]
                else:
                    flips = rng.integers(0, n, size=num_chains).tolist()
                    props = [sx ^ (1 << fl) for sx, fl in zip(state_x, flips, strict=True)]
                us = rng.random(num_chains).tolist()
                for c_idx in range(num_chains):
                    p_pr = _eval_prob_int(props[c_idx])
                    c_pr = cur_prob[c_idx]
                    if c_pr <= 1e-30 or p_pr >= c_pr or us[c_idx] * c_pr < p_pr:
                        state_x[c_idx] = props[c_idx]
                        cur_prob[c_idx] = p_pr
                if step >= burn_in and ((step - burn_in) % thin_eff == 0):
                    collected_ints.extend(state_x)

            counts_ctr = Counter(collected_ints[:shots])
            return {_wire_int_to_bitstring(u, n): int(c) for u, c in counts_ctr.items()}

        decomp = self._prepare_ch_decomposition()
        ch_state: _CHFormState = decomp["ch_state"]
        bx: np.ndarray = decomp["bx"]
        chi = bx.shape[0]

        num_chains = min(shots, 64)
        state_x = ch_state.sample_support_u64(num_chains, rng)
        if chi > 1:
            state_x ^= bx[rng.integers(0, chi, size=num_chains)]
        cur_amps = self._amplitudes_u64_targets(state_x)
        cur_prob = cur_amps.real * cur_amps.real + cur_amps.imag * cur_amps.imag

        for _ in range(8):
            dead = cur_prob <= 1e-30
            if not np.any(dead):
                break
            n_dead = int(np.count_nonzero(dead))
            cand = ch_state.sample_support_u64(n_dead, rng)
            if chi > 1:
                cand ^= bx[rng.integers(0, chi, size=n_dead)]
            c_amps = self._amplitudes_u64_targets(cand)
            c_prob = c_amps.real * c_amps.real + c_amps.imag * c_amps.imag
            state_x[dead] = cand
            cur_prob[dead] = c_prob

        steps_per_chain = (shots + num_chains - 1) // num_chains
        total_steps = burn_in + steps_per_chain * max(1, thin)
        collected: list[np.ndarray] = []

        for step in range(total_steps):
            if chi > 1 and (step & 1):
                prop = state_x ^ bx[rng.integers(0, chi, size=num_chains)]
            else:
                bit_pos = rng.integers(0, n, size=num_chains, dtype=np.uint64)
                prop = state_x ^ (_U64_1 << bit_pos)

            p_amps = self._amplitudes_u64_targets(prop)
            p_prob = p_amps.real * p_amps.real + p_amps.imag * p_amps.imag

            u = rng.random(num_chains)
            accept = (cur_prob <= 1e-30) | (p_prob >= cur_prob) | (u * cur_prob < p_prob)
            state_x = np.where(accept, prop, state_x)
            cur_prob = np.where(accept, p_prob, cur_prob)

            if step >= burn_in and ((step - burn_in) % max(1, thin) == 0):
                collected.append(state_x.copy())

        all_samples = np.concatenate(collected)[:shots]
        uniq, cnts = np.unique(all_samples, return_counts=True)
        return {_wire_int_to_bitstring(int(u), n): int(c) for u, c in zip(uniq, cnts, strict=True)}


__all__ = ["ExtendedStabilizerPlan", "StabilizerBranch"]
