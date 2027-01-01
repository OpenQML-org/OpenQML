"""Bitwise Symplectic Pauli-Propagation Heisenberg-picture expectation simulator.

Implements Sparse Pauli Dynamics / XOR-encoded binary symplectic algebra
(Rudolph et al., PRX Quantum 2026; Begušić & Chan, PRX Quantum 6, 020302, 2025;
Broers, Sun & Yunoki, 2025) over arbitrary-precision integer bitmask pairs
``(x_mask, z_mask)`` scaling seamlessly to 100-1000+ qubits.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from ..compute.kernel import get_compute_kernel
from ..errors import BackendError, ResourceError, ValidationError
from ..ir.core import Circuit, Operation, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from ..ir.parameters import Expression, real
from . import _rust
from ._pauli_native import PackedPauliCircuit

try:
    from . import _cpu_kernels as _CK
except Exception:
    _CK = None

_C99_OPCODES: dict[str, int] = {
    "x": 0,
    "y": 1,
    "z": 2,
    "h": 3,
    "s": 4,
    "sdg": 5,
    "sx": 6,
    "sxdg": 7,
    "rx": 8,
    "ry": 9,
    "rz": 10,
    "p": 10,
    "t": 10,
    "tdg": 10,
    "cx": 11,
    "cz": 12,
    "cy": 13,
    "swap": 14,
    "iswap": 15,
    "rxx": 16,
    "ryy": 17,
    "rzz": 18,
    "u": 19,
}

_PAULI_TO_XZ: dict[str, tuple[int, int]] = {
    "I": (0, 0),
    "X": (1, 0),
    "Y": (1, 1),
    "Z": (0, 1),
}

# Verified 16-entry Heisenberg conjugation delta tables (dx0, dz0, dx1, dz1, sign)
# indexed by (x0 << 3) | (z0 << 2) | (x1 << 1) | z1 for 2-qubit Cliffords.
_CY_DELTA_TABLE: tuple[tuple[int, int, int, int, float], ...] = (
    (0, 0, 0, 0, 1.0),
    (0, 1, 0, 0, 1.0),
    (0, 1, 0, 0, 1.0),
    (0, 0, 0, 0, 1.0),
    (0, 0, 0, 0, 1.0),
    (0, 1, 0, 0, 1.0),
    (0, 1, 0, 0, 1.0),
    (0, 0, 0, 0, 1.0),
    (0, 0, 1, 1, 1.0),
    (0, 1, 1, 1, 1.0),
    (0, 1, 1, 1, -1.0),
    (0, 0, 1, 1, 1.0),
    (0, 0, 1, 1, 1.0),
    (0, 1, 1, 1, -1.0),
    (0, 1, 1, 1, 1.0),
    (0, 0, 1, 1, 1.0),
)

_ISWAP_DELTA_TABLE: tuple[tuple[int, int, int, int, float], ...] = (
    (0, 0, 0, 0, 1.0),
    (0, 1, 0, 1, 1.0),
    (1, 1, 1, 1, -1.0),
    (1, 0, 1, 0, 1.0),
    (0, 1, 0, 1, 1.0),
    (0, 0, 0, 0, 1.0),
    (1, 0, 1, 0, -1.0),
    (1, 1, 1, 1, 1.0),
    (1, 1, 1, 1, -1.0),
    (1, 0, 1, 0, -1.0),
    (0, 0, 0, 0, 1.0),
    (0, 1, 0, 1, 1.0),
    (1, 0, 1, 0, 1.0),
    (1, 1, 1, 1, 1.0),
    (0, 1, 0, 1, 1.0),
    (0, 0, 0, 0, 1.0),
)

_SUPPORTED_GATES: frozenset[str] = frozenset(
    {
        "id",
        "barrier",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "t",
        "tdg",
        "sx",
        "sxdg",
        "rx",
        "ry",
        "rz",
        "p",
        "u",
        "cx",
        "cz",
        "cy",
        "swap",
        "iswap",
        "rxx",
        "ryy",
        "rzz",
    }
)


def _pauli_key(label: str) -> tuple[int, int]:
    """Pack an n-qubit Pauli string into symplectic (x_mask, z_mask) integers."""
    x_mask = 0
    z_mask = 0
    for idx, ch in enumerate(label):
        x, z = _PAULI_TO_XZ[ch]
        if x:
            x_mask |= 1 << idx
        if z:
            z_mask |= 1 << idx
    return x_mask, z_mask


def _build_2q_lut(
    table: tuple[tuple[int, int, int, int, float], ...],
    ba: int,
    bb: int,
) -> tuple[tuple[int, int, float], ...]:
    """Precompute qubit-positioned (dx_mask, dz_mask, sign) lookup table for 2q Cliffords."""
    return tuple(
        (
            (ba if dx0 else 0) | (bb if dx1 else 0),
            (ba if dz0 else 0) | (bb if dz1 else 0),
            sgn,
        )
        for dx0, dz0, dx1, dz1, sgn in table
    )


def _eval_angle(p: float | Expression, bindings: Mapping[str, float]) -> float:
    if isinstance(p, Expression):
        return real(p.evaluate(bindings))
    return real(p)


# ---------------------------------------------------------------------------
# In-place O(1)-per-term bitwise symplectic Clifford kernels (zero branching)
# ---------------------------------------------------------------------------


def _cliff_x_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    for k, v in cur.items():
        if k[1] & b:
            cur[k] = -v


def _cliff_z_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    for k, v in cur.items():
        if k[0] & b:
            cur[k] = -v


def _cliff_y_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    for k, v in cur.items():
        if (k[0] ^ k[1]) & b:
            cur[k] = -v


def _cliff_h_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        if (xm ^ zm) & b:
            append((k, (xm ^ b, zm ^ b), v))
        elif xm & b:
            cur[k] = -v
    if moved:
        for old_k, _, _ in moved:
            del cur[old_k]
        for _, new_k, v in moved:
            cur[new_k] = v


def _cliff_s_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        if xm & b:
            append((k, (xm, zm ^ b), v if (zm & b) else -v))
    if moved:
        for old_k, _, _ in moved:
            del cur[old_k]
        for _, new_k, nv in moved:
            cur[new_k] = nv


def _cliff_sdg_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        if xm & b:
            append((k, (xm, zm ^ b), -v if (zm & b) else v))
    if moved:
        for old_k, _, _ in moved:
            del cur[old_k]
        for _, new_k, nv in moved:
            cur[new_k] = nv


def _cliff_sx_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        if zm & b:
            append((k, (xm ^ b, zm), -v if (xm & b) else v))
    if moved:
        for old_k, _, _ in moved:
            del cur[old_k]
        for _, new_k, nv in moved:
            cur[new_k] = nv


def _cliff_sxdg_inplace(cur: dict[tuple[int, int], float], b: int) -> None:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        if zm & b:
            append((k, (xm ^ b, zm), v if (xm & b) else -v))
    if moved:
        for old_k, _, _ in moved:
            del cur[old_k]
        for _, new_k, nv in moved:
            cur[new_k] = nv


def _cliff_sy_inplace(cur: dict[tuple[int, int], float], b: int, positive: bool) -> None:
    """Heisenberg R_Y(+-pi/2) conjugation: X <-> Z with sign."""
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    if positive:
        for k, v in cur.items():
            xm, zm = k
            if (xm ^ zm) & b:
                append((k, (xm ^ b, zm ^ b), v if (xm & b) else -v))
    else:
        for k, v in cur.items():
            xm, zm = k
            if (xm ^ zm) & b:
                append((k, (xm ^ b, zm ^ b), -v if (xm & b) else v))
    if moved:
        for old_k, _, _ in moved:
            del cur[old_k]
        for _, new_k, nv in moved:
            cur[new_k] = nv


def _cliff_swap_inplace(cur: dict[tuple[int, int], float], b_ab: int) -> None:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        dx = xm & b_ab
        dz = zm & b_ab
        fx = dx != 0 and dx != b_ab
        fz = dz != 0 and dz != b_ab
        if fx or fz:
            append((k, (xm ^ b_ab if fx else xm, zm ^ b_ab if fz else zm), v))
    if moved:
        for old_k, _, _ in moved:
            del cur[old_k]
        for _, new_k, v in moved:
            cur[new_k] = v


def _cliff_cx_inplace(cur: dict[tuple[int, int], float], bc: int, bt: int) -> list[tuple[int, int]]:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        xc = xm & bc
        zt = zm & bt
        if xc or zt:
            n_xm = xm ^ bt if xc else xm
            n_zm = zm ^ bc if zt else zm
            if xc and zt and (bool(xm & bt) == bool(zm & bc)):
                v = -v
            append((k, (n_xm, n_zm), v))
    if not moved:
        return []
    for old_k, _, _ in moved:
        del cur[old_k]
    touched: list[tuple[int, int]] = []
    t_append = touched.append
    for _, new_k, nv in moved:
        cur[new_k] = nv
        t_append(new_k)
    return touched


def _cliff_cz_inplace(
    cur: dict[tuple[int, int], float], ba: int, bb: int, b_ab: int
) -> list[tuple[int, int]]:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        if xm & b_ab:
            xa = xm & ba
            xb = xm & bb
            n_zm = zm
            if xa:
                n_zm ^= bb
            if xb:
                n_zm ^= ba
            if xa and xb and (bool(zm & ba) != bool(zm & bb)):
                v = -v
            append((k, (xm, n_zm), v))
    if not moved:
        return []
    for old_k, _, _ in moved:
        del cur[old_k]
    touched: list[tuple[int, int]] = []
    t_append = touched.append
    for _, new_k, nv in moved:
        cur[new_k] = nv
        t_append(new_k)
    return touched


def _cliff_2q_lut_inplace(
    cur: dict[tuple[int, int], float],
    ba: int,
    bb: int,
    b_ab: int,
    lut: tuple[tuple[int, int, float], ...],
) -> list[tuple[int, int]]:
    moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    append = moved.append
    for k, v in cur.items():
        xm, zm = k
        if (xm | zm) & b_ab:
            idx = (
                (8 if (xm & ba) else 0)
                | (4 if (zm & ba) else 0)
                | (2 if (xm & bb) else 0)
                | (1 if (zm & bb) else 0)
            )
            dx, dz, sgn = lut[idx]
            if dx or dz:
                append((k, (xm ^ dx, zm ^ dz), v * sgn))
            elif sgn < 0.0:
                cur[k] = -v
    if not moved:
        return []
    for old_k, _, _ in moved:
        del cur[old_k]
    touched: list[tuple[int, int]] = []
    t_append = touched.append
    for _, new_k, nv in moved:
        cur[new_k] = nv
        t_append(new_k)
    return touched


# ---------------------------------------------------------------------------
# In-place O(1)-per-term bitwise symplectic Pauli rotation kernels
# ---------------------------------------------------------------------------


def _rot_rx_inplace(
    cur: dict[tuple[int, int], float], b: int, theta: float
) -> Iterable[tuple[int, int]]:
    c_ang = math.cos(theta)
    s_ang = math.sin(theta)
    if abs(s_ang) <= 1e-15:
        if c_ang < 0.0:
            _cliff_x_inplace(cur, b)
        return ()
    if abs(c_ang) <= 1e-15:
        if s_ang > 0.0:
            _cliff_sx_inplace(cur, b)
        else:
            _cliff_sxdg_inplace(cur, b)
        return ()
    delta: dict[tuple[int, int], float] = {}
    d_get = delta.get
    for k, coeff in cur.items():
        xm, zm = k
        if zm & b:
            delta[k] = d_get(k, 0.0) + coeff * c_ang
            kp = (xm ^ b, zm)
            delta[kp] = d_get(kp, 0.0) + (-coeff * s_ang if (xm & b) else coeff * s_ang)
    if delta:
        cur.update(delta)
    return delta


def _rot_ry_inplace(
    cur: dict[tuple[int, int], float], b: int, theta: float
) -> Iterable[tuple[int, int]]:
    c_ang = math.cos(theta)
    s_ang = math.sin(theta)
    if abs(s_ang) <= 1e-15:
        if c_ang < 0.0:
            _cliff_y_inplace(cur, b)
        return ()
    if abs(c_ang) <= 1e-15:
        _cliff_sy_inplace(cur, b, s_ang > 0.0)
        return ()
    delta: dict[tuple[int, int], float] = {}
    d_get = delta.get
    for k, coeff in cur.items():
        xm, zm = k
        if (xm ^ zm) & b:
            delta[k] = d_get(k, 0.0) + coeff * c_ang
            kp = (xm ^ b, zm ^ b)
            delta[kp] = d_get(kp, 0.0) + (coeff * s_ang if (xm & b) else -coeff * s_ang)
    if delta:
        cur.update(delta)
    return delta


def _rot_rz_inplace(
    cur: dict[tuple[int, int], float], b: int, theta: float
) -> Iterable[tuple[int, int]]:
    c_ang = math.cos(theta)
    s_ang = math.sin(theta)
    if abs(s_ang) <= 1e-15:
        if c_ang < 0.0:
            _cliff_z_inplace(cur, b)
        return ()
    if abs(c_ang) <= 1e-15:
        if s_ang > 0.0:
            _cliff_s_inplace(cur, b)
        else:
            _cliff_sdg_inplace(cur, b)
        return ()
    delta: dict[tuple[int, int], float] = {}
    d_get = delta.get
    for k, coeff in cur.items():
        xm, zm = k
        if xm & b:
            delta[k] = d_get(k, 0.0) + coeff * c_ang
            kp = (xm, zm ^ b)
            delta[kp] = d_get(kp, 0.0) + (coeff * s_ang if (zm & b) else -coeff * s_ang)
    if delta:
        cur.update(delta)
    return delta


def _rot_rxx_inplace(
    cur: dict[tuple[int, int], float], gx: int, theta: float
) -> Iterable[tuple[int, int]]:
    c_ang = math.cos(theta)
    s_ang = math.sin(theta)
    if abs(s_ang) <= 1e-15:
        if c_ang < 0.0:
            for k, coeff in cur.items():
                m = k[1] & gx
                if m and m != gx:
                    cur[k] = -coeff
        return ()
    if abs(c_ang) <= 1e-15:
        sgn_s = 1.0 if s_ang > 0.0 else -1.0
        moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        append = moved.append
        for k, coeff in cur.items():
            xm, zm = k
            m = zm & gx
            if m and m != gx:
                append((k, (xm ^ gx, zm), (-coeff if (xm & m) else coeff) * sgn_s))
        if not moved:
            return ()
        for old_k, _, _ in moved:
            del cur[old_k]
        touched: list[tuple[int, int]] = []
        t_append = touched.append
        for _, new_k, nv in moved:
            cur[new_k] = nv
            t_append(new_k)
        return touched
    delta: dict[tuple[int, int], float] = {}
    d_get = delta.get
    for k, coeff in cur.items():
        xm, zm = k
        m = zm & gx
        if m and m != gx:
            delta[k] = d_get(k, 0.0) + coeff * c_ang
            kp = (xm ^ gx, zm)
            delta[kp] = d_get(kp, 0.0) + (-coeff * s_ang if (xm & m) else coeff * s_ang)
    if delta:
        cur.update(delta)
    return delta


def _rot_ryy_inplace(
    cur: dict[tuple[int, int], float], gm: int, theta: float
) -> Iterable[tuple[int, int]]:
    c_ang = math.cos(theta)
    s_ang = math.sin(theta)
    if abs(s_ang) <= 1e-15:
        if c_ang < 0.0:
            for k, coeff in cur.items():
                m = (k[0] ^ k[1]) & gm
                if m and m != gm:
                    cur[k] = -coeff
        return ()
    if abs(c_ang) <= 1e-15:
        sgn_s = 1.0 if s_ang > 0.0 else -1.0
        moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        append = moved.append
        for k, coeff in cur.items():
            xm, zm = k
            m = (xm ^ zm) & gm
            if m and m != gm:
                append((k, (xm ^ gm, zm ^ gm), (coeff if (xm & m) else -coeff) * sgn_s))
        if not moved:
            return ()
        for old_k, _, _ in moved:
            del cur[old_k]
        touched: list[tuple[int, int]] = []
        t_append = touched.append
        for _, new_k, nv in moved:
            cur[new_k] = nv
            t_append(new_k)
        return touched
    delta: dict[tuple[int, int], float] = {}
    d_get = delta.get
    for k, coeff in cur.items():
        xm, zm = k
        m = (xm ^ zm) & gm
        if m and m != gm:
            delta[k] = d_get(k, 0.0) + coeff * c_ang
            kp = (xm ^ gm, zm ^ gm)
            delta[kp] = d_get(kp, 0.0) + (coeff * s_ang if (xm & m) else -coeff * s_ang)
    if delta:
        cur.update(delta)
    return delta


def _rot_rzz_inplace(
    cur: dict[tuple[int, int], float], gz: int, theta: float
) -> Iterable[tuple[int, int]]:
    c_ang = math.cos(theta)
    s_ang = math.sin(theta)
    if abs(s_ang) <= 1e-15:
        if c_ang < 0.0:
            for k, coeff in cur.items():
                m = k[0] & gz
                if m and m != gz:
                    cur[k] = -coeff
        return ()
    if abs(c_ang) <= 1e-15:
        sgn_s = 1.0 if s_ang > 0.0 else -1.0
        moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        append = moved.append
        for k, coeff in cur.items():
            xm, zm = k
            m = xm & gz
            if m and m != gz:
                append((k, (xm, zm ^ gz), (coeff if (zm & m) else -coeff) * sgn_s))
        if not moved:
            return ()
        for old_k, _, _ in moved:
            del cur[old_k]
        touched: list[tuple[int, int]] = []
        t_append = touched.append
        for _, new_k, nv in moved:
            cur[new_k] = nv
            t_append(new_k)
        return touched
    delta: dict[tuple[int, int], float] = {}
    d_get = delta.get
    for k, coeff in cur.items():
        xm, zm = k
        m = xm & gz
        if m and m != gz:
            delta[k] = d_get(k, 0.0) + coeff * c_ang
            kp = (xm, zm ^ gz)
            delta[kp] = d_get(kp, 0.0) + (coeff * s_ang if (zm & m) else -coeff * s_ang)
    if delta:
        cur.update(delta)
    return delta


def _rot_generic_inplace(
    cur: dict[tuple[int, int], float],
    gen_key: tuple[int, int],
    theta: float,
) -> Iterable[tuple[int, int]]:
    """Arbitrary-weight Pauli rotation R_G(theta) via pure bitwise XOR + popcount phase."""
    gx, gz = gen_key
    c_ang = math.cos(theta)
    s_ang = math.sin(theta)
    if abs(s_ang) <= 1e-15:
        if c_ang < 0.0:
            for k, coeff in cur.items():
                if (((gx & k[1]) ^ (gz & k[0])).bit_count() & 1) == 1:
                    cur[k] = -coeff
        return ()

    g_y = (gx & gz).bit_count()
    if abs(c_ang) <= 1e-15:
        sgn_s = 1.0 if s_ang > 0.0 else -1.0
        moved: list[tuple[tuple[int, int], tuple[int, int], float]] = []
        append = moved.append
        for k, coeff in cur.items():
            px, pz = k
            if (((gx & pz) ^ (gz & px)).bit_count() & 1) == 1:
                nx = gx ^ px
                nz = gz ^ pz
                exp = (
                    g_y + (px & pz).bit_count() + 2 * (gz & px).bit_count() - (nx & nz).bit_count()
                ) & 3
                # Since {G, P} = 0, G*P = (+i if exp==1 else -i) * (G^P),
                # so i * G * P = (-1 if exp==1 else +1) * (G^P).
                sign = sgn_s if (exp & 2) else -sgn_s
                append((k, (nx, nz), coeff * sign))
        if not moved:
            return ()
        for old_k, _, _ in moved:
            del cur[old_k]
        touched: list[tuple[int, int]] = []
        t_append = touched.append
        for _, new_k, nv in moved:
            cur[new_k] = nv
            t_append(new_k)
        return touched

    delta: dict[tuple[int, int], float] = {}
    d_get = delta.get
    for k, coeff in cur.items():
        px, pz = k
        if (((gx & pz) ^ (gz & px)).bit_count() & 1) == 1:
            delta[k] = d_get(k, 0.0) + coeff * c_ang
            nx = gx ^ px
            nz = gz ^ pz
            exp = (
                g_y + (px & pz).bit_count() + 2 * (gz & px).bit_count() - (nx & nz).bit_count()
            ) & 3
            sign_s = s_ang if (exp & 2) else -s_ang
            kp = (nx, nz)
            delta[kp] = d_get(kp, 0.0) + coeff * sign_s
    if delta:
        cur.update(delta)
    return delta


@dataclass(frozen=True)
class PauliPropagationResult:
    """Heisenberg Pauli-propagation expectation estimate with certified truncation error bounds."""

    expectation: float
    eps_trunc_hs: float  # Certified normalized HS bound: sum_l ||Delta_l||_{HS,norm}
    eps_trunc_op: float  # Certified deterministic |E - E_hat| bound: sum_l ||Delta_l||_{Pauli,1}
    hs_norm_deficit: float  # sqrt(sum_l ||Delta_l||_{HS,norm}^2) diagnostic
    peak_terms: int
    final_terms: int
    truncated_terms: int
    n_qubits: int


def _bounded_pauli_terms(width, initial_terms, rotation_count, capacity):
    """Conservative support bound without constructing a register-sized power."""
    if initial_terms == 0 or capacity < 1:
        return 0
    bound = capacity
    if 2 * width < capacity.bit_length():
        bound = min(bound, 1 << (2 * width))
    if rotation_count < bound.bit_length():
        bound = min(bound, initial_terms << rotation_count)
    return bound


def _pauli_workspace(width, operations, initial_terms, budget):
    """Account for compiled gates, live maps, branching buffers and sorting."""
    blocks = max(1, (width + 63) // 64)
    metadata = 512 * (operations + width + 1) + (256 + 32 * blocks) * initial_terms
    # U can expand into multiple rotations before truncation. Reserve
    # space for intermediate maps, native hash tables and reallocation.
    per_term = 2048 + 512 * blocks
    capacity = max(0, (budget - metadata) // per_term)
    return metadata, per_term, capacity


def _pauli_rotations(operations):
    return sum(
        3 if op.name == "u" else 1
        for op in operations
        if op.name
        in {
            "rx",
            "ry",
            "rz",
            "p",
            "t",
            "tdg",
            "rxx",
            "ryy",
            "rzz",
            "u",
        }
    )


def _compact_propagation_layout(circuit, observable, budget):
    """Build logical coordinates only for actual operations and Pauli support."""
    from ..ir._structure import remap_circuit

    if circuit.has_effects or circuit.has_runtime_control:
        raise ValidationError("PauliPropagationPlan requires a unitary circuit.")
    if 512 * (len(circuit.operations) + 1) > budget:
        raise ResourceError("Pauli propagation operation metadata exceeds max_memory_mb.")
    if isinstance(observable, str):
        observable = PauliString(observable)
    if not isinstance(observable, (PauliString, Hamiltonian, SparsePauliString, SparseHamiltonian)):
        raise ValidationError("PauliPropagationPlan requires a Pauli observable.")
    terms = _pauli_terms(observable)
    operations = tuple(op for op in circuit.operations if op.name not in {"id", "barrier"})
    wires = {q for op in operations for q in op.qubits}
    # Charge sparse coordinates before constructing arbitrary-precision masks.
    support = []
    descriptors = 512 * (len(operations) + 1)
    for term in terms:
        width = term.num_qubits if isinstance(term, SparsePauliString) else len(term.paulis)
        if width != circuit.num_qubits:
            raise ValidationError("Observable width does not match circuit qubits.")
        sites = _pauli_sites(term)
        descriptors += 256 + sum(128 + (q.bit_length() + 7) // 8 for q, _ in sites)
        if descriptors > budget:
            raise ResourceError("Pauli observable metadata exceeds max_memory_mb.")
        support.append((sites, term.coefficient))
        if term.coefficient:
            wires.update(q for q, _ in sites)
    active_wires = tuple(sorted(wires))
    positions = {q: i for i, q in enumerate(active_wires)}
    if _pauli_workspace(len(positions), len(operations), len(terms), budget)[2] < 1:
        raise ResourceError("Pauli propagation setup exceeds max_memory_mb.")
    initial = {}
    for sites, coefficient in support:
        if not coefficient:
            continue
        x = z = 0
        for q, axis in sites:
            bit = 1 << positions[q]
            if axis in {"X", "Y"}:
                x |= bit
            if axis in {"Z", "Y"}:
                z |= bit
        initial[x, z] = initial.get((x, z), 0.0) + coefficient
    if any(not math.isfinite(value) for value in initial.values()):
        raise ValidationError("Combined Pauli coefficients must remain finite.")
    initial = {key: value for key, value in initial.items() if value}
    compact = (
        circuit
        if len(positions) == circuit.num_qubits and len(operations) == len(circuit.operations)
        else remap_circuit(circuit, positions, {}, operations=operations)
    )
    return compact, active_wires, initial


class PauliPropagationPlan:
    """Sparse Heisenberg-picture Pauli propagation with CPU kernel selection.

    Back-propagates O = sum_P c_P P through Clifford gates (exact O(1) bitwise symplectic
    updates, zero branching) and non-Clifford Pauli rotations R_G(theta) (branching only when
    {G, P}=0), applying coefficient cutoff `tau`, Pauli-weight cap `w_max`, and optional local
    depolarizing damping `(1 - p)^{w(P)}`. Returns exact <0|O_tilde|0> alongside strict
    certified Hilbert-Schmidt (`eps_trunc_hs`) and operator-norm (`eps_trunc_op`) bounds.
    Every backend works in compact active-wire coordinates. The default retains
    every term that fits the compute memory policy; explicit approximation
    controls enable truncation with reported error bounds.
    """

    def __init__(
        self,
        circuit: Circuit,
        observable: PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian | str,
        *,
        tau: float = 0.0,
        w_max: int | None = None,
        max_terms: int | None = None,
        depolarizing_rate: float = 0.0,
        backend: str = "auto",
        max_memory_mb: float | None = None,
    ) -> None:
        if not isinstance(circuit, Circuit):
            raise ValidationError("circuit must be an OpenQML Circuit.")
        if (
            isinstance(tau, bool)
            or not isinstance(tau, (int, float, np.number))
            or not math.isfinite(float(tau))
            or float(tau) < 0.0
            or isinstance(depolarizing_rate, bool)
            or not isinstance(depolarizing_rate, (int, float, np.number))
            or not math.isfinite(float(depolarizing_rate))
            or not (0.0 <= float(depolarizing_rate) <= 1.0)
        ):
            raise ValidationError("Invalid tau, max_terms, or depolarizing_rate.")
        if w_max is not None and (
            isinstance(w_max, bool) or not isinstance(w_max, (int, np.integer)) or int(w_max) < 0
        ):
            raise ValidationError("w_max must be an integer >= 0 or None.")
        if backend not in ("auto", "c99", "rust", "python"):
            raise ValidationError("backend must be 'auto', 'c99', 'rust', or 'python'.")
        requested = None if max_terms is None else integer(max_terms, "max_terms", 1)
        self.circuit = circuit
        self.num_qubits = circuit.num_qubits
        self.tau = float(tau)
        self.w_max = None if w_max is None else int(w_max)
        self.depolarizing_rate = float(depolarizing_rate)
        budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
        circuit, self.active_wires, self._init_map = _compact_propagation_layout(
            circuit, observable, budget
        )
        self._active_width = circuit.num_qubits
        if self.w_max is not None and self.w_max >= self._active_width:
            self.w_max = None
        metadata, _, capacity = _pauli_workspace(
            self._active_width, len(circuit.operations), len(self._init_map), budget
        )
        if capacity < max(1, len(self._init_map)):
            raise ResourceError("Pauli propagation initial workspace exceeds max_memory_mb.")
        available = min(capacity, int(np.iinfo(np.intp).max) // 8)
        limit = available if requested is None else min(requested, available)
        self.max_terms = max(
            1,
            _bounded_pauli_terms(
                self._active_width, len(self._init_map), _pauli_rotations(circuit.operations), limit
            ),
        )
        self._require_exact = (
            self.tau == 0.0 and self.w_max is None and (requested is None or requested > available)
        )
        self._c99_run = None
        self._c99_legacy = False
        n_words = max(1, (self._active_width + 63) // 64)
        if backend in ("auto", "c99") and _CK is not None:
            self._c99_run = getattr(_CK, "pauli_prop_run", None)
            # Wheels built before the unified entry used a one-dimensional
            # mask for a single word and int32 gate indices.
            if self._c99_run is None and 0 < self._active_width <= np.iinfo(np.int32).max:
                legacy_entry = "pauli_prop_run_u64" if n_words == 1 else "pauli_prop_run_mw"
                self._c99_run = getattr(_CK, legacy_entry, None)
                self._c99_legacy = self._c99_run is not None
        self._c99_ready = self._c99_run is not None
        self._rust_program = None
        if backend == "rust" or (backend == "auto" and not self._c99_ready):
            if _rust.propagation_kernel() is not None:
                observed = {q for x, z in self._init_map for q in _rust._set_bits(x | z)}
                program = PackedPauliCircuit.compile(
                    circuit,
                    observed,
                    fewer_than_blocks=None,
                )
                if program is None and backend == "rust":
                    raise ValidationError(
                        "The circuit contains a gate unsupported by Rust Pauli propagation."
                    )
                if program is not None:
                    size = (16 * program.blocks + 8) * len(self._init_map)
                    size += program.gates.nbytes + program.steps.nbytes + 24 * program.gates.size
                    slots = program.scratch_slots(budget - metadata - size)
                    if not slots:
                        if backend == "rust" or not self._c99_ready:
                            raise ResourceError("Pauli propagation setup exceeds max_memory_mb.")
                    else:
                        self._rust_program = program
                        self._rust_words = program.words(self._init_map)
                        self._rust_coefficients = np.fromiter(
                            self._init_map.values(), dtype=np.float64
                        )
                        self._rust_offsets = np.asarray([0, len(self._init_map)], dtype=np.uintp)
                        self._rust_slots = slots
                        self._c99_ready = False
            elif backend == "rust":
                raise BackendError("The Rust Pauli propagation kernel is unavailable.")
        if self._c99_ready:
            n_init = len(self._init_map)
            if n_words == 1:
                x_words = np.fromiter(
                    (k[0] for k in self._init_map), dtype=np.uint64, count=n_init
                ).reshape(n_init, n_words)
                z_words = np.fromiter(
                    (k[1] for k in self._init_map), dtype=np.uint64, count=n_init
                ).reshape(n_init, n_words)
            else:
                n_bytes = n_words * 8
                x_words = np.empty((n_init, n_words), dtype=np.uint64)
                z_words = np.empty((n_init, n_words), dtype=np.uint64)
                for row_i, (xm, zm) in enumerate(self._init_map):
                    x_words[row_i] = np.frombuffer(xm.to_bytes(n_bytes, "little"), dtype="<u8")
                    z_words[row_i] = np.frombuffer(zm.to_bytes(n_bytes, "little"), dtype="<u8")
            self._init_x_words = x_words.ravel() if self._c99_legacy and n_words == 1 else x_words
            self._init_z_words = z_words.ravel() if self._c99_legacy and n_words == 1 else z_words
            self._init_c_f64 = np.fromiter(self._init_map.values(), dtype=np.float64, count=n_init)
            op_codes: list[int] = []
            q0s: list[int] = []
            q1s: list[int] = []
            param_specs: list[tuple[str, tuple]] = []
            for op in reversed(circuit.operations):
                name = op.name
                if name in {"id", "barrier"}:
                    continue
                code = _C99_OPCODES.get(name, -1)
                if code < 0:
                    self._c99_ready = False
                    break
                op_codes.append(code)
                q0s.append(op.qubits[0])
                q1s.append(op.qubits[1] if len(op.qubits) > 1 else -1)
                param_specs.append((name, op.params))
            if self._c99_ready:
                self._c99_op_codes = np.asarray(op_codes, dtype=np.int32)
                index_dtype = np.int32 if self._c99_legacy else np.intp
                self._c99_q0s = np.asarray(q0s, dtype=index_dtype)
                self._c99_q1s = np.asarray(q1s, dtype=index_dtype)
                self._c99_param_specs = tuple(param_specs)
        if backend == "c99" and not self._c99_ready:
            raise BackendError("The C99 Pauli propagation kernel cannot run this circuit.")
        # Native plans do not need an additional arbitrary-precision Python
        # gate tape, particularly for very wide masks.
        self._compiled_ops = (
            self._compile_ops(circuit.operations)
            if self._rust_program is None and not self._c99_ready
            else ()
        )

    @property
    def backend(self) -> str:
        """CPU backend selected for this plan."""
        if self._rust_program is not None:
            return "rust"
        return "c99" if self._c99_ready else "python"

    def _compile_ops(self, operations: tuple[Operation, ...]) -> tuple[tuple, ...]:
        """Pre-compile reversed circuit operations with pre-shifted bitmasks and 2q LUTs."""
        compiled: list[tuple] = []
        for op in reversed(operations):
            name = op.name
            if name in {"id", "barrier"}:
                continue
            if name not in _SUPPORTED_GATES:
                compiled.append(("unsupported", name, 0, None, ()))
                continue
            qs = op.qubits
            if len(qs) == 1:
                b = 1 << qs[0]
                compiled.append((name, b, b, None, op.params))
            else:
                ba = 1 << qs[0]
                bb = 1 << qs[1]
                b_ab = ba | bb
                if name == "cy":
                    extra: object = (ba, bb, _build_2q_lut(_CY_DELTA_TABLE, ba, bb))
                elif name == "iswap":
                    extra = (ba, bb, _build_2q_lut(_ISWAP_DELTA_TABLE, ba, bb))
                else:
                    extra = (ba, bb)
                compiled.append((name, b_ab, b_ab, extra, op.params))
        return tuple(compiled)

    def _truncate(
        self, cur: dict[tuple[int, int], float]
    ) -> tuple[dict[tuple[int, int], float], float, float, int]:
        """Apply (tau, w_max, max_terms) truncation and return (kept, l2_drop, l1_drop,
        n_dropped).
        """
        kept: dict[tuple[int, int], float] = {}
        dropped_abs: list[float] = []
        drop_l1 = 0.0
        tau = self.tau
        w_max = self.w_max
        d_append = dropped_abs.append
        if w_max is None:
            for k, v in cur.items():
                if v == 0.0:
                    continue
                av = abs(v)
                if av < tau:
                    d_append(av)
                    drop_l1 += av
                else:
                    kept[k] = v
        else:
            for k, v in cur.items():
                if v == 0.0:
                    continue
                av = abs(v)
                if av < tau or (k[0] | k[1]).bit_count() > w_max:
                    d_append(av)
                    drop_l1 += av
                else:
                    kept[k] = v

        if len(kept) > self.max_terms:
            # Drop smallest-|c_P| tail into certified error budget
            items = sorted(kept.items(), key=lambda kv: abs(kv[1]), reverse=True)
            for _, v in items[self.max_terms :]:
                av = abs(v)
                d_append(av)
                drop_l1 += av
            kept = dict(items[: self.max_terms])
        n_dropped = len(dropped_abs)
        drop_l2 = math.hypot(*dropped_abs) if n_dropped > 0 else 0.0
        return kept, drop_l2, drop_l1, n_dropped

    def _truncate_touched_inplace(
        self,
        cur: dict[tuple[int, int], float],
        touched: Iterable[tuple[int, int]],
    ) -> tuple[dict[tuple[int, int], float], float, float, int]:
        """Incrementally truncate only keys modified by the last step, plus max_terms cap."""
        dropped_abs: list[float] = []
        drop_l1 = 0.0
        tau = self.tau
        w_max = self.w_max
        d_append = dropped_abs.append
        c_get = cur.get

        if w_max is None:
            for k in touched:
                v = c_get(k)
                if v is None:
                    continue
                if v == 0.0:
                    del cur[k]
                    continue
                av = abs(v)
                if av < tau:
                    del cur[k]
                    d_append(av)
                    drop_l1 += av
        else:
            for k in touched:
                v = c_get(k)
                if v is None:
                    continue
                if v == 0.0:
                    del cur[k]
                    continue
                av = abs(v)
                if av < tau or (k[0] | k[1]).bit_count() > w_max:
                    del cur[k]
                    d_append(av)
                    drop_l1 += av

        if len(cur) > self.max_terms:
            items = sorted(cur.items(), key=lambda kv: abs(kv[1]), reverse=True)
            for _, v in items[self.max_terms :]:
                av = abs(v)
                d_append(av)
                drop_l1 += av
            cur = dict(items[: self.max_terms])

        n_dropped = len(dropped_abs)
        drop_l2 = math.hypot(*dropped_abs) if n_dropped > 0 else 0.0
        return cur, drop_l2, drop_l1, n_dropped

    def _apply_rot(
        self,
        cur: dict[tuple[int, int], float],
        gen_key: tuple[int, int],
        theta: float,
    ) -> dict[tuple[int, int], float]:
        """Apply arbitrary Pauli rotation R_G(theta) in Heisenberg picture."""
        _rot_generic_inplace(cur, gen_key, theta)
        return cur

    def _step_op(
        self,
        cur: dict[tuple[int, int], float],
        op: Operation,
        bindings: Mapping[str, float],
    ) -> tuple[dict[tuple[int, int], float], bool]:
        """Back-propagate through one gate; returns (updated_map, did_branch)."""
        name = op.name
        if name in {"id", "barrier"}:
            return cur, False
        if name == "rx":
            _rot_rx_inplace(cur, 1 << op.qubits[0], _eval_angle(op.params[0], bindings))
            return cur, True
        if name == "ry":
            _rot_ry_inplace(cur, 1 << op.qubits[0], _eval_angle(op.params[0], bindings))
            return cur, True
        if name in {"rz", "p"}:
            _rot_rz_inplace(cur, 1 << op.qubits[0], _eval_angle(op.params[0], bindings))
            return cur, True
        if name == "x":
            _cliff_x_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "y":
            _cliff_y_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "z":
            _cliff_z_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "s":
            _cliff_s_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "sdg":
            _cliff_sdg_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "t":
            _rot_rz_inplace(cur, 1 << op.qubits[0], 0.25 * math.pi)
            return cur, True
        if name == "tdg":
            _rot_rz_inplace(cur, 1 << op.qubits[0], -0.25 * math.pi)
            return cur, True
        if name == "sx":
            _cliff_sx_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "sxdg":
            _cliff_sxdg_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "h":
            _cliff_h_inplace(cur, 1 << op.qubits[0])
            return cur, False
        if name == "cx":
            c, t = op.qubits
            _cliff_cx_inplace(cur, 1 << c, 1 << t)
            return cur, False
        if name == "cz":
            a, b = op.qubits
            ba, bb = 1 << a, 1 << b
            _cliff_cz_inplace(cur, ba, bb, ba | bb)
            return cur, False
        if name == "cy":
            c, t = op.qubits
            bc, bt = 1 << c, 1 << t
            _cliff_2q_lut_inplace(cur, bc, bt, bc | bt, _build_2q_lut(_CY_DELTA_TABLE, bc, bt))
            return cur, False
        if name == "iswap":
            a, b = op.qubits
            ba, bb = 1 << a, 1 << b
            _cliff_2q_lut_inplace(cur, ba, bb, ba | bb, _build_2q_lut(_ISWAP_DELTA_TABLE, ba, bb))
            return cur, False
        if name == "swap":
            a, b = op.qubits
            _cliff_swap_inplace(cur, (1 << a) | (1 << b))
            return cur, False
        if name == "u":
            b = 1 << op.qubits[0]
            theta = _eval_angle(op.params[0], bindings)
            phi = _eval_angle(op.params[1], bindings)
            lam = _eval_angle(op.params[2], bindings)
            _rot_rz_inplace(cur, b, phi)
            _rot_ry_inplace(cur, b, theta)
            _rot_rz_inplace(cur, b, lam)
            return cur, True
        if name == "rxx":
            q0, q1 = op.qubits
            _rot_rxx_inplace(cur, (1 << q0) | (1 << q1), _eval_angle(op.params[0], bindings))
            return cur, True
        if name == "ryy":
            q0, q1 = op.qubits
            _rot_ryy_inplace(cur, (1 << q0) | (1 << q1), _eval_angle(op.params[0], bindings))
            return cur, True
        if name == "rzz":
            q0, q1 = op.qubits
            _rot_rzz_inplace(cur, (1 << q0) | (1 << q1), _eval_angle(op.params[0], bindings))
            return cur, True
        raise ValidationError(f"PauliPropagationPlan does not support gate {name!r}.")

    def run(self, bindings: Mapping[str, float] | None = None) -> PauliPropagationResult:
        """Back-propagate the observable and evaluate <0...0| U^dag O U |0...0> with error
        certificates.
        """
        return self._checked_result(self._run(bindings))

    def _checked_result(self, result):
        if self._require_exact and result.eps_trunc_op > 0.0:
            raise ResourceError("Exact Pauli propagation support exceeds max_memory_mb.")
        return result

    def generator_overlap(self, bindings: Mapping[str, float] | None = None):
        """Return the propagated single-Pauli self-overlap, HS truncation bound and peak terms.

        Unlike the zero-state expectation, this is the coefficient of the input
        Pauli in the evolved Hermitian operator. The input must have coefficient 1.0.
        """
        if len(self._init_map) != 1 or next(iter(self._init_map.values())) != 1.0:
            raise ValidationError("Generator overlap requires one unit-coefficient Pauli.")
        if self.depolarizing_rate != 0 or self.circuit.has_effects:
            raise ValidationError("Generator overlap requires noiseless unitary evolution.")
        result = self._checked_result(self._run(bindings, read_coefficient=True))
        return result.expectation, result.eps_trunc_hs, result.peak_terms

    def _run(self, bindings=None, *, read_coefficient=False):
        if bindings is None:
            raw_bindings: Mapping[str, float] = {}
        elif not isinstance(bindings, Mapping):
            raise ValidationError(
                f"bindings must be a mapping or None; got {type(bindings).__name__}."
            )
        else:
            raw_bindings = bindings
        if set(raw_bindings) != set(self.circuit.parameters):
            raise ValidationError(
                f"Expected exactly these parameter bindings: {self.circuit.parameters}."
            )
        bind: dict[str, float] = {}
        for name, value in raw_bindings.items():
            if isinstance(value, (bool, np.bool_, complex, str, bytes)):
                raise ValidationError(
                    f"Binding for {name!r} must be a finite real scalar; got {value!r}."
                )
            if isinstance(value, np.ndarray):
                if value.ndim != 0 or value.dtype.kind not in "iuf":
                    raise ValidationError(
                        f"Binding for {name!r} must be a finite real scalar; "
                        f"got shape {value.shape} and dtype {value.dtype}."
                    )
                bind[name] = real(value.item())
            else:
                bind[name] = real(value)
        real(self.circuit.global_phase.evaluate(bind))

        if self._rust_program is not None:
            estimate = _rust.propagate_pauli(
                self._rust_words,
                self._rust_coefficients,
                self._rust_offsets,
                self._rust_program,
                self._rust_program.angles(bind),
                tau=self.tau,
                weight=self.w_max,
                limit=self.max_terms,
                slots=self._rust_slots,
                noise=self.depolarizing_rate,
                overlap=read_coefficient,
            )[0]
            return PauliPropagationResult(*estimate.tolist(), n_qubits=self.num_qubits)

        if self._c99_ready:
            n_ops = len(self._c99_param_specs)
            angles = np.zeros((n_ops, 3), dtype=np.float64)
            pi_4 = 0.25 * math.pi
            for idx, (op_name, op_params) in enumerate(self._c99_param_specs):
                if op_name == "t":
                    angles[idx, 0] = pi_4
                elif op_name == "tdg":
                    angles[idx, 0] = -pi_4
                elif op_name == "u":
                    angles[idx, 0] = _eval_angle(op_params[0], bind)
                    angles[idx, 1] = _eval_angle(op_params[1], bind)
                    angles[idx, 2] = _eval_angle(op_params[2], bind)
                elif op_params:
                    angles[idx, 0] = _eval_angle(op_params[0], bind)
            exp_val, eps_hs, eps_op, hs_def, peak, final_terms, total_dropped = self._c99_run(
                self._init_x_words,
                self._init_z_words,
                self._init_c_f64,
                self._c99_op_codes,
                self._c99_q0s,
                self._c99_q1s,
                angles,
                self._active_width,
                self.tau,
                -1 if self.w_max is None else self.w_max,
                self.max_terms,
                self.depolarizing_rate,
                *([True] if read_coefficient else []),
            )
            return PauliPropagationResult(
                expectation=float(exp_val),
                eps_trunc_hs=float(eps_hs),
                eps_trunc_op=float(eps_op),
                hs_norm_deficit=float(hs_def),
                peak_terms=int(peak),
                final_terms=int(final_terms),
                truncated_terms=int(total_dropped),
                n_qubits=self.num_qubits,
            )

        cur, init_l2, init_l1, init_nd = self._truncate(dict(self._init_map))
        peak = max(len(self._init_map), len(cur))
        eps_hs = init_l2 if init_nd > 0 else 0.0
        eps_op = init_l1 if init_nd > 0 else 0.0
        hs_def = init_l2 if init_nd > 0 else 0.0
        total_dropped = init_nd

        depol = self.depolarizing_rate
        damp = 1.0 - depol
        damp2 = damp * damp
        w_max = self.w_max
        pi_4 = 0.25 * math.pi

        # Backward lightcone bitmask: superset of (xm | zm) over all terms in `cur`.
        active_mask = 0
        for xm, zm in cur:
            active_mask |= xm | zm

        for name, bit_or_mask, _, _, _ in self._compiled_ops:
            if name == "unsupported":
                raise ValidationError(
                    f"PauliPropagationPlan does not support gate {bit_or_mask!r}."
                )

        for name, bit_or_mask, qmask, extra, params in self._compiled_ops:
            if not cur:
                break
            # O(1) lightcone skip: every term in `cur` is I on all qubits of this gate.
            if (active_mask & qmask) == 0:
                continue

            # Expand lightcone superset for 2-qubit gates.
            active_mask |= qmask

            # Heisenberg adjoint of post-gate noise (E o U)^dag(O) = U^dag E^dag(O) U:
            # apply E^dag diagonally on touched qubits BEFORE conjugating by U^dag.
            damped = False
            if depol > 0.0:
                damped = True
                if extra is None:
                    # 1-qubit gate: hit is 0 or 1
                    for k, v in cur.items():
                        if (k[0] | k[1]) & qmask:
                            cur[k] = v * damp
                else:
                    # 2-qubit gate: hit is 0, 1, or 2
                    for k, v in cur.items():
                        hit = (k[0] | k[1]) & qmask
                        if hit:
                            cur[k] = v * (damp2 if hit == qmask else damp)

            touched: Iterable[tuple[int, int]] = ()
            may_truncate = False

            if name == "rx":
                touched = _rot_rx_inplace(cur, bit_or_mask, _eval_angle(params[0], bind))
                may_truncate = bool(touched)
            elif name == "ry":
                touched = _rot_ry_inplace(cur, bit_or_mask, _eval_angle(params[0], bind))
                may_truncate = bool(touched)
            elif name == "rz" or name == "p":
                touched = _rot_rz_inplace(cur, bit_or_mask, _eval_angle(params[0], bind))
                may_truncate = bool(touched)
            elif name == "h":
                _cliff_h_inplace(cur, bit_or_mask)
            elif name == "cx":
                ba, bb = extra
                touched = _cliff_cx_inplace(cur, ba, bb)
                may_truncate = w_max is not None and bool(touched)
            elif name == "cz":
                ba, bb = extra
                touched = _cliff_cz_inplace(cur, ba, bb, qmask)
                may_truncate = w_max is not None and bool(touched)
            elif name == "rzz":
                touched = _rot_rzz_inplace(cur, qmask, _eval_angle(params[0], bind))
                may_truncate = bool(touched)
            elif name == "rxx":
                touched = _rot_rxx_inplace(cur, qmask, _eval_angle(params[0], bind))
                may_truncate = bool(touched)
            elif name == "ryy":
                touched = _rot_ryy_inplace(cur, qmask, _eval_angle(params[0], bind))
                may_truncate = bool(touched)
            elif name == "s":
                _cliff_s_inplace(cur, bit_or_mask)
            elif name == "sdg":
                _cliff_sdg_inplace(cur, bit_or_mask)
            elif name == "x":
                _cliff_x_inplace(cur, bit_or_mask)
            elif name == "y":
                _cliff_y_inplace(cur, bit_or_mask)
            elif name == "z":
                _cliff_z_inplace(cur, bit_or_mask)
            elif name == "sx":
                _cliff_sx_inplace(cur, bit_or_mask)
            elif name == "sxdg":
                _cliff_sxdg_inplace(cur, bit_or_mask)
            elif name == "t":
                touched = _rot_rz_inplace(cur, bit_or_mask, pi_4)
                may_truncate = bool(touched)
            elif name == "tdg":
                touched = _rot_rz_inplace(cur, bit_or_mask, -pi_4)
                may_truncate = bool(touched)
            elif name == "swap":
                _cliff_swap_inplace(cur, qmask)
            elif name == "cy" or name == "iswap":
                ba, bb, lut = extra
                touched = _cliff_2q_lut_inplace(cur, ba, bb, qmask, lut)
                may_truncate = w_max is not None and bool(touched)
            elif name == "u":
                theta = _eval_angle(params[0], bind)
                phi = _eval_angle(params[1], bind)
                lam = _eval_angle(params[2], bind)
                t1 = _rot_rz_inplace(cur, bit_or_mask, phi)
                t2 = _rot_ry_inplace(cur, bit_or_mask, theta)
                t3 = _rot_rz_inplace(cur, bit_or_mask, lam)
                if t1 or t2 or t3:
                    t_set: set[tuple[int, int]] = set()
                    if t1:
                        t_set.update(t1)
                    if t2:
                        t_set.update(t2)
                    if t3:
                        t_set.update(t3)
                    touched = t_set
                    may_truncate = True

            cur_len = len(cur)
            if cur_len > peak:
                peak = cur_len

            if damped:
                # Any term supported on qmask was damped; S = {P : P|_qmask != I} is U-invariant.
                damped_keys = [k for k in cur if (k[0] | k[1]) & qmask]
                if damped_keys or cur_len > self.max_terms:
                    cur, step_l2, l1, nd = self._truncate_touched_inplace(cur, damped_keys)
                    if nd > 0:
                        eps_hs += step_l2
                        eps_op += l1
                        hs_def = math.hypot(hs_def, step_l2)
                        total_dropped += nd
            elif may_truncate:
                cur, step_l2, l1, nd = self._truncate_touched_inplace(cur, touched)
                if nd > 0:
                    eps_hs += step_l2
                    eps_op += l1
                    hs_def = math.hypot(hs_def, step_l2)
                    total_dropped += nd

        # Exact O(1)-per-term readout on |0...0>: only pure-Z/I terms (x_mask == 0) survive (+1)
        exp_val = (
            float(cur.get(next(iter(self._init_map)), 0.0))
            if read_coefficient
            else float(sum(v for (xm, _), v in cur.items() if xm == 0))
        )
        return PauliPropagationResult(
            expectation=exp_val,
            eps_trunc_hs=float(eps_hs),
            eps_trunc_op=float(eps_op),
            hs_norm_deficit=float(hs_def),
            peak_terms=peak,
            final_terms=len(cur),
            truncated_terms=total_dropped,
            n_qubits=self.num_qubits,
        )


__all__ = [
    "PauliPropagationPlan",
    "PauliPropagationResult",
]
