"""Fault-tolerant Clifford+T discrete compiler and Solovay-Kitaev synthesizer."""

from __future__ import annotations

import math
import random
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit, Operation

ALLOWED_CLIFFORD_T_GATES: frozenset[str] = frozenset(
    {"h", "s", "sdg", "t", "tdg", "x", "y", "z", "cx"}
)
CLIFFORD_1Q_GATES: frozenset[str] = frozenset({"h", "s", "sdg", "x", "y", "z"})
CLIFFORD_OUTPUT_GATES: frozenset[str] = frozenset({"h", "s", "sdg", "x", "y", "z", "cx"})
T_GATES: frozenset[str] = frozenset({"t", "tdg"})
_SELF_INV_1Q: frozenset[str] = frozenset({"h", "x", "y", "z"})
_NON_UNITARY_OPS: frozenset[str] = (
    frozenset(CHANNEL_GATES)
    | frozenset(LOOP_OPERATIONS)
    | frozenset({"measure", "reset", "if_else", "classical_set", "index_error"})
)

_PHASE_TOL = 1e-11
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_E_I_PI4 = complex(_INV_SQRT2, _INV_SQRT2)
_E_MI_PI4 = complex(_INV_SQRT2, -_INV_SQRT2)
_PI_OVER_4 = math.pi / 4.0

# Standard 2x2 gate matrices
_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_H2 = np.array([[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]], dtype=np.complex128)
_S2 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
_SDG2 = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
_T2 = np.array([[1.0, 0.0], [0.0, _E_I_PI4]], dtype=np.complex128)
_TDG2 = np.array([[1.0, 0.0], [0.0, _E_MI_PI4]], dtype=np.complex128)
_SX2 = 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)
_SXDG2 = 0.5 * np.array([[1.0 - 1.0j, 1.0 + 1.0j], [1.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128)

_STATIC_1Q_MATS: dict[str, np.ndarray] = {
    "id": _I2,
    "x": _X2,
    "y": _Y2,
    "z": _Z2,
    "h": _H2,
    "s": _S2,
    "sdg": _SDG2,
    "t": _T2,
    "tdg": _TDG2,
    "sx": _SX2,
    "sxdg": _SXDG2,
}

# SU(2) versions (det == 1) for Solovay-Kitaev basis net
_SU2_GENS: dict[str, np.ndarray] = {
    "h": -1.0j * _H2,
    "t": np.diag([np.exp(-1.0j * math.pi / 8.0), np.exp(1.0j * math.pi / 8.0)]).astype(
        np.complex128
    ),
    "tdg": np.diag([np.exp(1.0j * math.pi / 8.0), np.exp(-1.0j * math.pi / 8.0)]).astype(
        np.complex128
    ),
    "s": np.diag([np.exp(-1.0j * math.pi / 4.0), np.exp(1.0j * math.pi / 4.0)]).astype(
        np.complex128
    ),
    "sdg": np.diag([np.exp(1.0j * math.pi / 4.0), np.exp(-1.0j * math.pi / 4.0)]).astype(
        np.complex128
    ),
}
_SU2_GEN_NAMES: tuple[str, ...] = tuple(_SU2_GENS.keys())
_SU2_GEN_STACK: np.ndarray = np.stack([_SU2_GENS[k] for k in _SU2_GEN_NAMES], axis=0)
_SU2_GEN_STACK.flags.writeable = False

_INV_GATE_MAP: dict[str, str] = {
    "h": "h",
    "x": "x",
    "y": "y",
    "z": "z",
    "s": "sdg",
    "sdg": "s",
    "t": "tdg",
    "tdg": "t",
}

_Z_POWER_TO_OP: dict[int, tuple[str, ...]] = {
    0: (),
    1: ("t",),
    2: ("s",),
    3: ("s", "t"),
    4: ("z",),
    5: ("z", "t"),
    6: ("sdg",),
    7: ("tdg",),
}

_OP_TO_Z_POWER: dict[str, int] = {
    "t": 1,
    "s": 2,
    "z": 4,
    "sdg": 6,
    "tdg": 7,
}

# Module-level cache for precomputed epsilon-nets keyed by basis_depth
_EPSILON_NET_CACHE: dict[int, tuple[np.ndarray, tuple[tuple[str, ...], ...]]] = {}
_CLIFFORD_24_CACHE: tuple[np.ndarray, tuple[tuple[str, ...], ...]] | None = None
_CLIFFORD_24_QUATS: np.ndarray | None = None
_EPSILON_NET_LOCK = threading.Lock()
_RZ_CACHE: dict[tuple[int, int], tuple[str, ...]] = {}
_RZ_ERR_CACHE: dict[tuple[int, int], float] = {}
_RZ_CACHE_LOCK = threading.Lock()
_RZ_CACHE_MAX = 4096

# Precomputed small primes and primorial for fast Miller-Rabin pre-filtering
_SMALL_PRIMES: tuple[int, ...] = (
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
    101,
    103,
    107,
    109,
    113,
    127,
    131,
    137,
    139,
    149,
    151,
    157,
    163,
    167,
    173,
    179,
    181,
    191,
    193,
    197,
    199,
    211,
    223,
    227,
    229,
    233,
    239,
    241,
    251,
)
_SMALL_PRIMES_SET: frozenset[int] = frozenset(_SMALL_PRIMES)
_SMALL_PRIMES_PROD: int = math.prod(_SMALL_PRIMES[1:])
_SQRT_NEG1_BASES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)

# Precomputed KMM parity dispatch tables for (pu << 4) | pv in 0..255.
# Bitmask 0x8421 marks the 4 parity states divisible by sqrt(2): {0, 5, 10, 15}.
_DIV_SQRT2_MASK = 0x8421


def _build_kmm_parity_tables() -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    double_j = [-1] * 256
    single_j_0 = [-1] * 256
    single_j_h = [-1] * 256
    for pu in range(16):
        for pv in range(16):
            idx = (pu << 4) | pv
            # Cyclic bit rotations of 4-bit parity of v under multiplication by w^(-j)
            rot = (
                pv,
                ((pv >> 1) | ((pv & 1) << 3)) & 15,
                ((pv >> 2) | ((pv & 3) << 2)) & 15,
                ((pv >> 3) | ((pv & 7) << 1)) & 15,
            )
            for j in range(4):
                if pu == rot[j]:
                    double_j[idx] = j
                    break
            for j in range(4):
                if (_DIV_SQRT2_MASK >> (pu ^ rot[j])) & 1:
                    single_j_0[idx] = j
                    break
            for j in (1, 2, 3):
                if (_DIV_SQRT2_MASK >> (pu ^ rot[j])) & 1:
                    single_j_h[idx] = j
                    break
    return tuple(double_j), tuple(single_j_0), tuple(single_j_h)


_KMM_DOUBLE_J, _KMM_SINGLE_J_0, _KMM_SINGLE_J_H = _build_kmm_parity_tables()


@dataclass(frozen=True)
class CliffordTReport:
    """Result of fault-tolerant Clifford+T discrete compilation."""

    compiled_circuit: Circuit
    t_count: int
    t_depth: int
    clifford_count: int
    approximation_error: float
    process_fidelity: float
    qasm_output: str
    gate_counts: dict[str, int] = field(default_factory=dict)


# Pure-NumPy SU(2) & exact Z[omega] helpers


def _to_su2(u2: np.ndarray) -> np.ndarray:
    """Normalize a 2x2 unitary matrix to SU(2) (det = +1)."""
    u00 = complex(u2[0, 0])
    u01 = complex(u2[0, 1])
    u10 = complex(u2[1, 0])
    u11 = complex(u2[1, 1])
    det = u00 * u11 - u01 * u10
    if abs(det) < 1e-12:
        raise ValidationError("Matrix is singular and cannot be normalized to SU(2).")
    inv_sqrt_det = 1.0 / (det**0.5)
    return np.array(
        [[u00 * inv_sqrt_det, u01 * inv_sqrt_det], [u10 * inv_sqrt_det, u11 * inv_sqrt_det]],
        dtype=np.complex128,
    )


def _su2_distance_scalars(
    a00: complex,
    a01: complex,
    a10: complex,
    a11: complex,
    b00: complex,
    b01: complex,
    b10: complex,
    b11: complex,
) -> float:
    """Operator-norm distance modulo global phase between two SU(2) matrices."""
    ov = (
        a00.conjugate() * b00
        + a10.conjugate() * b10
        + a01.conjugate() * b01
        + a11.conjugate() * b11
    )
    tr = abs(ov)
    if tr > 1.999999:
        ph = (ov / tr).conjugate()
        d00 = a00 - ph * b00
        d01 = a01 - ph * b01
        d10 = a10 - ph * b10
        d11 = a11 - ph * b11
        s = (
            d00.real * d00.real
            + d00.imag * d00.imag
            + d01.real * d01.real
            + d01.imag * d01.imag
            + d10.real * d10.real
            + d10.imag * d10.imag
            + d11.real * d11.real
            + d11.imag * d11.imag
        )
        det = d00 * d11 - d01 * d10
        det_sq = det.real * det.real + det.imag * det.imag
        disc = s * s - 4.0 * det_sq
        if disc < 0.0:
            disc = 0.0
        return math.sqrt(0.5 * (s + math.sqrt(disc)))
    return math.sqrt(max(0.0, 2.0 - min(2.0, tr)))


def _su2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Operator-norm distance modulo global phase: min_phi ||a - exp(i*phi)*b||_2."""
    return _su2_distance_scalars(
        complex(a[0, 0]),
        complex(a[0, 1]),
        complex(a[1, 0]),
        complex(a[1, 1]),
        complex(b[0, 0]),
        complex(b[0, 1]),
        complex(b[1, 0]),
        complex(b[1, 1]),
    )


def _gate_matrix_1q(name: str, params: tuple[float, ...] = ()) -> np.ndarray:
    static = _STATIC_1Q_MATS.get(name)
    if static is not None:
        return static
    if name == "rx":
        t = params[0] * 0.5
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
    if name == "ry":
        t = params[0] * 0.5
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rz":
        t = params[0] * 0.5
        c, s = math.cos(t), math.sin(t)
        return np.array(
            [[complex(c, -s), 0.0j], [0.0j, complex(c, s)]],
            dtype=np.complex128,
        )
    if name == "p":
        ang = params[0]
        return np.array(
            [[1.0 + 0.0j, 0.0j], [0.0j, complex(math.cos(ang), math.sin(ang))]],
            dtype=np.complex128,
        )
    if name == "u":
        theta, phi, lam = params
        c, s = math.cos(theta * 0.5), math.sin(theta * 0.5)
        e_lam = complex(math.cos(lam), math.sin(lam))
        e_phi = complex(math.cos(phi), math.sin(phi))
        return np.array(
            [[c, -e_lam * s], [e_phi * s, (e_phi * e_lam) * c]],
            dtype=np.complex128,
        )
    raise ValidationError(f"Unsupported 1Q gate '{name}' in Clifford+T compiler.")


def _gates_to_scalars(gates: Sequence[str]) -> tuple[complex, complex, complex, complex]:
    """Multiply a circuit-order 1Q Clifford+T gate sequence into 4 complex entries."""
    m00: complex = 1.0 + 0.0j
    m01: complex = 0.0j
    m10: complex = 0.0j
    m11: complex = 1.0 + 0.0j
    inv_s2 = _INV_SQRT2
    e_t = _E_I_PI4
    e_tdg = _E_MI_PI4

    for g in gates:
        if g == "h":
            n00 = (m00 + m10) * inv_s2
            n01 = (m01 + m11) * inv_s2
            m10 = (m00 - m10) * inv_s2
            m11 = (m01 - m11) * inv_s2
            m00 = n00
            m01 = n01
        elif g == "t":
            m10 *= e_t
            m11 *= e_t
        elif g == "tdg":
            m10 *= e_tdg
            m11 *= e_tdg
        elif g == "s":
            m10 = complex(-m10.imag, m10.real)
            m11 = complex(-m11.imag, m11.real)
        elif g == "sdg":
            m10 = complex(m10.imag, -m10.real)
            m11 = complex(m11.imag, -m11.real)
        elif g == "z":
            m10 = -m10
            m11 = -m11
        elif g == "x":
            m00, m10 = m10, m00
            m01, m11 = m11, m01
        elif g == "y":
            n00 = complex(m10.imag, -m10.real)
            n01 = complex(m11.imag, -m11.real)
            m10 = complex(-m00.imag, m00.real)
            m11 = complex(-m01.imag, m01.real)
            m00 = n00
            m01 = n01
        elif g == "id":
            continue
        else:
            gm = _gate_matrix_1q(g)
            g00 = complex(gm[0, 0])
            g01 = complex(gm[0, 1])
            g10 = complex(gm[1, 0])
            g11 = complex(gm[1, 1])
            n00 = g00 * m00 + g01 * m10
            n01 = g00 * m01 + g01 * m11
            m10 = g10 * m00 + g11 * m10
            m11 = g10 * m01 + g11 * m11
            m00 = n00
            m01 = n01
    return m00, m01, m10, m11


def _gates_to_matrix(gates: Sequence[str]) -> np.ndarray:
    """Multiply a circuit-order gate sequence into a 2x2 unitary matrix."""
    m00, m01, m10, m11 = _gates_to_scalars(gates)
    return np.array([[m00, m01], [m10, m11]], dtype=np.complex128)


def _rz_approx_error_fast(angle: float, gates: Sequence[str]) -> float:
    """Fast operator-norm error between RZ(angle) and a synthesized 1Q gate sequence."""
    half = angle * 0.5
    c, s = math.cos(half), math.sin(half)
    t00 = complex(c, -s)
    t11 = complex(c, s)
    m00, m01, m10, m11 = _gates_to_scalars(gates)
    det = m00 * m11 - m01 * m10
    inv_sqrt_det = 1.0 / (det**0.5)
    return _su2_distance_scalars(
        t00,
        0.0j,
        0.0j,
        t11,
        m00 * inv_sqrt_det,
        m01 * inv_sqrt_det,
        m10 * inv_sqrt_det,
        m11 * inv_sqrt_det,
    )


def _unitary_approx_error_fast(u2: np.ndarray, gates: Sequence[str]) -> float:
    """Fast operator-norm error for a known-unitary 2x2 matrix and gate sequence."""
    u00 = complex(u2[0, 0])
    u01 = complex(u2[0, 1])
    u10 = complex(u2[1, 0])
    u11 = complex(u2[1, 1])
    det_u = u00 * u11 - u01 * u10
    inv_u = 1.0 / (det_u**0.5)
    m00, m01, m10, m11 = _gates_to_scalars(gates)
    det_m = m00 * m11 - m01 * m10
    inv_m = 1.0 / (det_m**0.5)
    return _su2_distance_scalars(
        u00 * inv_u,
        u01 * inv_u,
        u10 * inv_u,
        u11 * inv_u,
        m00 * inv_m,
        m01 * inv_m,
        m10 * inv_m,
        m11 * inv_m,
    )


def _zyz_angles(u2: np.ndarray) -> tuple[float, float, float, float]:
    """Decompose 2x2 unitary u2 = exp(i*gp) * RZ(alpha) * RY(beta) * RZ(gamma)."""
    u00_raw = complex(u2[0, 0])
    u01_raw = complex(u2[0, 1])
    u10_raw = complex(u2[1, 0])
    u11_raw = complex(u2[1, 1])
    det = u00_raw * u11_raw - u01_raw * u10_raw
    gp = 0.5 * math.atan2(det.imag, det.real)
    phase = complex(math.cos(-gp), math.sin(-gp))
    u00 = u00_raw * phase
    u10 = u10_raw * phase
    u11 = u11_raw * phase
    mag00 = min(1.0, abs(u00))
    mag10 = min(1.0, abs(u10))
    beta = 2.0 * math.atan2(mag10, mag00)
    if mag00 < _PHASE_TOL:
        alpha = 2.0 * math.atan2(u10.imag, u10.real)
        gamma = 0.0
    elif mag10 < _PHASE_TOL:
        alpha = 2.0 * math.atan2(u11.imag, u11.real)
        gamma = 0.0
    else:
        phi_plus = math.atan2(u11.imag, u11.real)
        phi_minus = math.atan2(u10.imag, u10.real)
        alpha = phi_plus + phi_minus
        gamma = phi_plus - phi_minus
    return alpha, beta, gamma, gp


def _su2_to_axis_angle(u: np.ndarray) -> tuple[np.ndarray, float]:
    u00 = complex(u[0, 0])
    u01 = complex(u[0, 1])
    u10 = complex(u[1, 0])
    u11 = complex(u[1, 1])
    tr_re = u00.real + u11.real
    if tr_re < 0.0:
        u00, u01, u10, u11 = -u00, -u01, -u10, -u11
        tr_re = -tr_re
    c = max(-1.0, min(1.0, 0.5 * tr_re))
    theta = 2.0 * math.acos(c)
    if theta < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    inv_2s = 0.5 / math.sin(theta * 0.5)
    nx = -(u01.imag + u10.imag) * inv_2s
    ny = -(u01.real - u10.real) * inv_2s
    nz = -(u00.imag - u11.imag) * inv_2s
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    inv_n = 1.0 / norm
    return np.array([nx * inv_n, ny * inv_n, nz * inv_n], dtype=np.float64), theta


def _su2_from_axis_angle(n: np.ndarray, theta: float) -> np.ndarray:
    c = math.cos(theta * 0.5)
    s = math.sin(theta * 0.5)
    nx = float(n[0])
    ny = float(n[1])
    nz = float(n[2])
    return np.array(
        [
            [complex(c, -s * nz), complex(-s * ny, -s * nx)],
            [complex(s * ny, -s * nx), complex(c, s * nz)],
        ],
        dtype=np.complex128,
    )


def _gc_decompose(delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dawson-Nielsen group commutator decomposition: delta = V W V^H W^H."""
    n_target, theta = _su2_to_axis_angle(delta)
    if theta < 1e-12:
        return _I2.copy(), _I2.copy()
    sin_half_phi = math.sqrt(min(1.0, math.sin(theta * 0.25)))
    phi = 2.0 * math.asin(min(1.0, sin_half_phi))
    cp = math.cos(phi * 0.5)
    sp = math.sin(phi * 0.5)
    v0 = np.array([[cp, complex(0.0, -sp)], [complex(0.0, -sp), cp]], dtype=np.complex128)
    w0 = np.array([[cp, -sp], [sp, cp]], dtype=np.complex128)
    comm0 = v0 @ w0 @ v0.conj().T @ w0.conj().T
    n_comm, _ = _su2_to_axis_angle(comm0)
    cx = n_comm[1] * n_target[2] - n_comm[2] * n_target[1]
    cy = n_comm[2] * n_target[0] - n_comm[0] * n_target[2]
    cz = n_comm[0] * n_target[1] - n_comm[1] * n_target[0]
    dot = float(n_comm[0] * n_target[0] + n_comm[1] * n_target[1] + n_comm[2] * n_target[2])
    cross_norm = math.sqrt(cx * cx + cy * cy + cz * cz)
    if cross_norm < 1e-12:
        if dot > 0.0:
            return v0, w0
        perp = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(n_comm[0]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        perp = perp - float(np.dot(perp, n_comm)) * n_comm
        perp /= float(np.linalg.norm(perp))
        s_mat = _su2_from_axis_angle(perp, math.pi)
    else:
        inv_c = 1.0 / cross_norm
        axis = np.array([cx * inv_c, cy * inv_c, cz * inv_c], dtype=np.float64)
        ang = math.acos(max(-1.0, min(1.0, dot)))
        s_mat = _su2_from_axis_angle(axis, ang)
    s_dag = s_mat.conj().T
    return s_mat @ v0 @ s_dag, s_mat @ w0 @ s_dag


def _su2_mat_key(m: np.ndarray) -> tuple[float, ...]:
    v = m.ravel()
    for x in v:
        if abs(x) > 1e-9:
            if x.real < -1e-9 or (abs(x.real) <= 1e-9 and x.imag < -1e-9):
                m = -m
            break
    return tuple(np.round(m.real.ravel(), 7)) + tuple(np.round(m.imag.ravel(), 7))


def _su2_batch_keys(mats: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Canonical integer keys (modulo +-1) for a batch of SU(2) matrices (N, 2, 2)."""
    # Every SU(2) matrix is uniquely determined by (u00.real, u00.imag, u01.real, u01.imag).
    q = np.empty((mats.shape[0], 4), dtype=np.float64)
    q[:, 0] = mats[:, 0, 0].real
    q[:, 1] = mats[:, 0, 0].imag
    q[:, 2] = mats[:, 0, 1].real
    q[:, 3] = mats[:, 0, 1].imag
    # Canonicalize sign using the first component with |val| > 1e-9
    sig = np.abs(q) > 1e-9
    first_idx = np.argmax(sig, axis=1)
    first_val = q[np.arange(q.shape[0]), first_idx]
    flip = first_val < 0.0
    q[flip] = -q[flip]
    qi = np.rint(q * 1e7).astype(np.int64)
    return list(map(tuple, qi.tolist()))


def _mats_to_quats(mats: np.ndarray) -> np.ndarray:
    """Convert (N, 2, 2) SU(2) array to contiguous (N, 4) float64 quaternion array."""
    quats = np.empty((mats.shape[0], 4), dtype=np.float64)
    quats[:, 0] = mats[:, 0, 0].real
    quats[:, 1] = mats[:, 0, 0].imag
    quats[:, 2] = mats[:, 0, 1].real
    quats[:, 3] = mats[:, 0, 1].imag
    quats.flags.writeable = False
    return quats


def _build_clifford_24() -> tuple[np.ndarray, tuple[tuple[str, ...], ...]]:
    """Precompute all 24 exact single-qubit Clifford group elements in SU(2) with T_count == 0."""
    global _CLIFFORD_24_CACHE, _CLIFFORD_24_QUATS
    if _CLIFFORD_24_CACHE is not None:
        return _CLIFFORD_24_CACHE
    with _EPSILON_NET_LOCK:
        if _CLIFFORD_24_CACHE is not None:
            return _CLIFFORD_24_CACHE
        cliff_names = ("h", "s", "sdg")
        cliff_stack = np.stack([_SU2_GENS[k] for k in cliff_names], axis=0)
        frontier_mats = _I2[np.newaxis, :, :].copy()
        frontier_seqs: list[tuple[str, ...]] = [()]
        seen: set[tuple[int, int, int, int]] = set(_su2_batch_keys(frontier_mats))
        all_mats_list: list[np.ndarray] = [frontier_mats]
        all_seqs: list[tuple[str, ...]] = list(frontier_seqs)

        while frontier_seqs:
            # Batch multiply: (F, 3, 2, 2)
            cand = np.einsum("gij,fjk->fgik", cliff_stack, frontier_mats).reshape(-1, 2, 2)
            keys = _su2_batch_keys(cand)
            keep_idx: list[int] = []
            nxt_seqs: list[tuple[str, ...]] = []
            n_gens = 3
            for idx_c, k in enumerate(keys):
                if k not in seen:
                    seen.add(k)
                    keep_idx.append(idx_c)
                    f_i, g_i = divmod(idx_c, n_gens)
                    nxt_seqs.append(frontier_seqs[f_i] + (cliff_names[g_i],))
            if not keep_idx:
                break
            frontier_mats = cand[keep_idx]
            frontier_seqs = nxt_seqs
            all_mats_list.append(frontier_mats)
            all_seqs.extend(nxt_seqs)

        mats = np.concatenate(all_mats_list, axis=0)
        mats.flags.writeable = False
        seqs = tuple(all_seqs)
        _CLIFFORD_24_QUATS = _mats_to_quats(mats)
        _CLIFFORD_24_CACHE = (mats, seqs)
        return mats, seqs


def _build_epsilon_net(basis_depth: int) -> tuple[np.ndarray, tuple[tuple[str, ...], ...]]:
    """Precompute and cache SU(2) epsilon-net generated by {H, T, Tdg, S, Sdg}."""
    c24_mats, c24_seqs = _build_clifford_24()
    with _EPSILON_NET_LOCK:
        cached = _EPSILON_NET_CACHE.get(basis_depth)
        if cached is not None:
            return cached

        gen_names = _SU2_GEN_NAMES
        gen_stack = _SU2_GEN_STACK
        n_gens = len(gen_names)

        frontier_mats = _I2[np.newaxis, :, :].copy()
        frontier_seqs: list[tuple[str, ...]] = [()]
        seen: set[tuple[int, int, int, int]] = set(_su2_batch_keys(frontier_mats))
        all_mats_list: list[np.ndarray] = [frontier_mats]
        all_seqs: list[tuple[str, ...]] = list(frontier_seqs)

        for _ in range(basis_depth):
            cand = np.einsum("gij,fjk->fgik", gen_stack, frontier_mats).reshape(-1, 2, 2)
            keys = _su2_batch_keys(cand)
            keep_idx: list[int] = []
            nxt_seqs: list[tuple[str, ...]] = []
            for idx_c, k in enumerate(keys):
                if k not in seen:
                    seen.add(k)
                    keep_idx.append(idx_c)
                    f_i, g_i = divmod(idx_c, n_gens)
                    nxt_seqs.append(frontier_seqs[f_i] + (gen_names[g_i],))
            if not keep_idx:
                break
            frontier_mats = cand[keep_idx]
            frontier_seqs = nxt_seqs
            all_mats_list.append(frontier_mats)
            all_seqs.extend(nxt_seqs)

        # Ensure all 24 exact single-qubit Clifford gates are always present with T_count == 0
        c24_keys = _su2_batch_keys(c24_mats)
        extra_idx: list[int] = []
        for i, k in enumerate(c24_keys):
            if k not in seen:
                seen.add(k)
                extra_idx.append(i)
                all_seqs.append(c24_seqs[i])
        if extra_idx:
            all_mats_list.append(c24_mats[extra_idx])

        mats = np.concatenate(all_mats_list, axis=0)
        mats.flags.writeable = False
        seqs = tuple(all_seqs)
        _EPSILON_NET_CACHE[basis_depth] = (mats, seqs)
        return mats, seqs


# Exact Z[omega] Diophantine + KMM 1D Rz(theta) synthesis


def _miller_rabin(n: int) -> bool:
    if n < 2:
        return False
    if n <= 251:
        return n in _SMALL_PRIMES_SET
    if (n & 1) == 0 or math.gcd(n, _SMALL_PRIMES_PROD) != 1:
        return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in (2, 3, 5, 7, 11, 13, 17):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _z_add(x: tuple[int, int, int, int], y: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3])


def _z_sub(x: tuple[int, int, int, int], y: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (x[0] - y[0], x[1] - y[1], x[2] - y[2], x[3] - y[3])


def _z_mul(x: tuple[int, int, int, int], y: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    a0, a1, a2, a3 = x
    b0, b1, b2, b3 = y
    return (
        a0 * b0 - a1 * b3 - a2 * b2 - a3 * b1,
        a0 * b1 + a1 * b0 - a2 * b3 - a3 * b2,
        a0 * b2 + a1 * b1 + a2 * b0 - a3 * b3,
        a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0,
    )


def _z_conj(x: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (x[0], -x[3], -x[2], -x[1])


def _z_norm_rel(x: tuple[int, int, int, int]) -> tuple[int, int]:
    a, b, c, d = x
    return (a * a + b * b + c * c + d * d, a * b + b * c + c * d - d * a)


def _z_norm_abs(x: tuple[int, int, int, int]) -> int:
    a, b, c, d = x
    a_val = a * a + b * b + c * c + d * d
    b_val = a * b + b * c + c * d - d * a
    return a_val * a_val - 2 * b_val * b_val


def _round_div(num: int, den: int) -> int:
    if den < 0:
        num, den = -num, -den
    if num >= 0:
        return (num + (den >> 1)) // den
    return -((-num + (den >> 1)) // den)


def _z_div(
    x: tuple[int, int, int, int], y: tuple[int, int, int, int]
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    x0, x1, x2, x3 = x
    y0, y1, y2, y3 = y
    a_val = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
    b_val = y0 * y1 + y1 * y2 + y2 * y3 - y3 * y0
    ny = a_val * a_val - 2 * b_val * b_val
    # x * y_bar where y_bar = (y0, -y3, -y2, -y1)
    t0 = x0 * y0 + x1 * y1 + x2 * y2 + x3 * y3
    t1 = -x0 * y3 + x1 * y0 + x2 * y1 + x3 * y2
    t2 = -x0 * y2 - x1 * y3 + x2 * y0 + x3 * y1
    t3 = -x0 * y1 - x1 * y2 - x2 * y3 + x3 * y0
    # (x * y_bar) * (a_val, -b_val, 0, b_val)
    n0 = t0 * a_val - t1 * b_val + t3 * b_val
    n1 = -t0 * b_val + t1 * a_val - t2 * b_val
    n2 = -t1 * b_val + t2 * a_val - t3 * b_val
    n3 = t0 * b_val - t2 * b_val + t3 * a_val
    half = ny >> 1
    q0 = (n0 + half) // ny if n0 >= 0 else -((-n0 + half) // ny)
    q1 = (n1 + half) // ny if n1 >= 0 else -((-n1 + half) // ny)
    q2 = (n2 + half) // ny if n2 >= 0 else -((-n2 + half) // ny)
    q3 = (n3 + half) // ny if n3 >= 0 else -((-n3 + half) // ny)
    r0 = x0 - (q0 * y0 - q1 * y3 - q2 * y2 - q3 * y1)
    r1 = x1 - (q0 * y1 + q1 * y0 - q2 * y3 - q3 * y2)
    r2 = x2 - (q0 * y2 + q1 * y1 + q2 * y0 - q3 * y3)
    r3 = x3 - (q0 * y3 + q1 * y2 + q2 * y1 + q3 * y0)
    return (q0, q1, q2, q3), (r0, r1, r2, r3)


def _z_gcd(x: tuple[int, int, int, int], y: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    for _ in range(300):
        if y == (0, 0, 0, 0):
            return x
        _, r = _z_div(x, y)
        x, y = y, r
    raise RuntimeError("Euclidean GCD in Z[omega] did not converge.")


def _sqrt_neg1_mod_p(p: int) -> int:
    exp = (p - 1) >> 2
    p_minus_1 = p - 1
    for g in _SQRT_NEG1_BASES:
        if g < p_minus_1:
            x = pow(g, exp, p)
            if (x * x) % p == p_minus_1:
                return x
    rng = random.Random(42)
    for _ in range(256):
        g = rng.randrange(2, p_minus_1)
        x = pow(g, exp, p)
        if (x * x) % p == p_minus_1:
            return x
    raise RuntimeError("Failed to find sqrt(-1) mod p.")


def _solve_norm(a_val: int, b_val: int) -> tuple[int, int, int, int]:
    p = a_val * a_val - 2 * b_val * b_val
    x = _sqrt_neg1_mod_p(p)
    r_z = (a_val, b_val, 0, -b_val)
    v0, v1, v2, v3 = _z_gcd(r_z, (x, 0, 1, 0))
    sqrt2 = math.sqrt(2.0)
    target_val = a_val + b_val * sqrt2
    for _ in range(128):
        va = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
        vb = v0 * v1 + v1 * v2 + v2 * v3 - v3 * v0
        if va == a_val and vb == b_val:
            return (v0, v1, v2, v3)
        if va + vb * sqrt2 < target_val:
            # v *= lam = (1, 1, 0, -1)
            v0, v1, v2, v3 = (
                v0 + v1 - v3,
                v0 + v1 + v2,
                v1 + v2 + v3,
                -v0 + v2 + v3,
            )
        else:
            # v *= lam_inv = (-1, 1, 0, -1)
            v0, v1, v2, v3 = (
                -v0 + v1 - v3,
                v0 - v1 + v2,
                v1 - v2 + v3,
                -v0 + v2 - v3,
            )
    raise RuntimeError("Failed to scale norm solution in Z[omega].")


def _is_div_sqrt2(z: tuple[int, int, int, int]) -> bool:
    return ((z[0] ^ z[2]) | (z[1] ^ z[3])) & 1 == 0


def _div_sqrt2(z: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    a, b, c, d = z
    return ((b - d) >> 1, (a + c) >> 1, (b + d) >> 1, (c - a) >> 1)


_W_POWS: tuple[tuple[int, int, int, int], ...] = (
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1),
    (-1, 0, 0, 0),
    (0, -1, 0, 0),
    (0, 0, -1, 0),
    (0, 0, 0, -1),
)
_W_POW_INDEX: dict[tuple[int, int, int, int], int] = {w: i for i, w in enumerate(_W_POWS)}


def _kmm_exact_decompose(
    u: tuple[int, int, int, int], v: tuple[int, int, int, int], k: int
) -> tuple[str, ...]:
    """Decompose 1/sqrt(2)^k [[u, -v*], [v, u*]] into circuit-order Clifford+T gates."""
    u0, u1, u2, u3 = u
    v0, v1, v2, v3 = v
    ops_ltr: list[tuple[str, int]] = []
    append_op = ops_ltr.append
    double_tbl = _KMM_DOUBLE_J
    single_tbl_0 = _KMM_SINGLE_J_0
    single_tbl_h = _KMM_SINGLE_J_H
    div_mask = _DIV_SQRT2_MASK
    m = 0
    last_was_h = False

    for _ in range(1200):
        if k == 0:
            break
        pu = (u0 & 1) | ((u1 & 1) << 1) | ((u2 & 1) << 2) | ((u3 & 1) << 3)
        pv = (v0 & 1) | ((v1 & 1) << 1) | ((v2 & 1) << 2) | ((v3 & 1) << 3)
        if ((div_mask >> pu) & 1) and ((div_mask >> pv) & 1):
            if pu == 0 and pv == 0 and k >= 2:
                u0 >>= 1
                u1 >>= 1
                u2 >>= 1
                u3 >>= 1
                v0 >>= 1
                v1 >>= 1
                v2 >>= 1
                v3 >>= 1
                k -= 2
            else:
                u0, u1, u2, u3 = (u1 - u3) >> 1, (u0 + u2) >> 1, (u1 + u3) >> 1, (u2 - u0) >> 1
                v0, v1, v2, v3 = (v1 - v3) >> 1, (v0 + v2) >> 1, (v1 + v3) >> 1, (v2 - v0) >> 1
                k -= 1
            last_was_h = False
            continue

        key = (pu << 4) | pv
        j = double_tbl[key]
        if j >= 0:
            if j == 0:
                vj0, vj1, vj2, vj3 = v0, v1, v2, v3
            elif j == 1:
                vj0, vj1, vj2, vj3 = v1, v2, v3, -v0
            elif j == 2:
                vj0, vj1, vj2, vj3 = v2, v3, -v0, -v1
            else:
                vj0, vj1, vj2, vj3 = v3, -v0, -v1, -v2
            nu0 = (u0 + vj0) >> 1
            nu1 = (u1 + vj1) >> 1
            nu2 = (u2 + vj2) >> 1
            nu3 = (u3 + vj3) >> 1
            v0 = (u0 - vj0) >> 1
            v1 = (u1 - vj1) >> 1
            v2 = (u2 - vj2) >> 1
            v3 = (u3 - vj3) >> 1
            u0, u1, u2, u3 = nu0, nu1, nu2, nu3
            k -= 1
            last_was_h = True
        else:
            j = single_tbl_h[key] if last_was_h else single_tbl_0[key]
            if j < 0:
                raise RuntimeError(f"KMM decomposition stalled at k={k}.")
            if j == 0:
                vj0, vj1, vj2, vj3 = v0, v1, v2, v3
            elif j == 1:
                vj0, vj1, vj2, vj3 = v1, v2, v3, -v0
            elif j == 2:
                vj0, vj1, vj2, vj3 = v2, v3, -v0, -v1
            else:
                vj0, vj1, vj2, vj3 = v3, -v0, -v1, -v2
            s10, s11, s12, s13 = u0 + vj0, u1 + vj1, u2 + vj2, u3 + vj3
            s20, s21, s22, s23 = u0 - vj0, u1 - vj1, u2 - vj2, u3 - vj3
            u0 = (s11 - s13) >> 1
            u1 = (s10 + s12) >> 1
            u2 = (s11 + s13) >> 1
            u3 = (s12 - s10) >> 1
            v0 = (s21 - s23) >> 1
            v1 = (s20 + s22) >> 1
            v2 = (s21 + s23) >> 1
            v3 = (s22 - s20) >> 1
            last_was_h = True

        append_op(("t", j))
        append_op(("h", 1))
        m = (m + 4 - j) & 7

    if v0 == 0 and v1 == 0 and v2 == 0 and v3 == 0:
        a = _W_POW_INDEX.get((u0, u1, u2, u3))
        if a is None:
            raise RuntimeError("KMM remainder is not a valid Pauli/phase unit.")
        append_op(("t", (m - 2 * a) & 7))
    elif u0 == 0 and u1 == 0 and u2 == 0 and u3 == 0:
        b = _W_POW_INDEX.get((v0, v1, v2, v3))
        if b is None:
            raise RuntimeError("KMM remainder is not a valid Pauli/phase unit.")
        append_op(("x", 1))
        append_op(("t", (m + 4 - 2 * b) & 7))
    else:
        raise RuntimeError("KMM remainder is not a valid Pauli/phase unit.")

    # Convert left-to-right matrix product into right-to-left circuit order
    circuit_gates: list[str] = []
    z_to_op = _Z_POWER_TO_OP
    for name, power in reversed(ops_ltr):
        if name == "h":
            circuit_gates.append("h")
        elif name == "x":
            circuit_gates.append("x")
        else:
            p = power & 7
            if p:
                circuit_gates.extend(z_to_op[p])
    return tuple(circuit_gates)


def _spiral_range(limit: int) -> list[int]:
    out = [0]
    for i in range(1, limit + 1):
        out.append(i)
        out.append(-i)
    return out


_SPIRAL_250 = _spiral_range(250)
_SPIRAL_250_PRECOMP: tuple[tuple[int, int, float], ...] = tuple(
    (x, x * x, x * _INV_SQRT2) for x in _SPIRAL_250
)


def _synth_rz_diophantine(theta: float, k: int) -> tuple[str, ...]:
    """Synthesize RZ(theta) to ~2^(-k/4) precision using Z[omega] Diophantine + KMM."""
    r_radius = float(1 << (k >> 1))
    r_sq_limit = 1 << k
    half_neg = -0.5 * theta
    tx = r_radius * math.cos(half_neg)
    ty = r_radius * math.sin(half_neg)
    spiral_data = _SPIRAL_250_PRECOMP

    for b, b_sq, b_s2 in spiral_data:
        rem_b = r_sq_limit - b_sq
        for d, d_sq, d_s2 in spiral_data:
            x0 = b_s2 - d_s2
            y0 = b_s2 + d_s2
            a_base = round(tx - x0)
            c_base = round(ty - y0)
            uy = c_base + y0
            uy_sq = uy * uy
            if uy_sq > r_sq_limit:
                continue
            rem_bcd = rem_b - d_sq - c_base * c_base
            parity_bcd = b + c_base + d
            b_minus_d = b - d
            bc_plus_cd = b * c_base + c_base * d
            for da in (0, -1, 1):
                aa = a_base + da
                # Odd a_val is necessary and sufficient for (a_val^2 - 2*b_val^2) == 1 (mod 8)
                if ((aa + parity_bcd) & 1) == 0:
                    continue
                ux = aa + x0
                if ux * ux + uy_sq <= r_sq_limit:
                    a_val = rem_bcd - aa * aa
                    if a_val <= 0:
                        continue
                    b_val = -(aa * b_minus_d + bc_plus_cd)
                    norm = a_val * a_val - 2 * b_val * b_val
                    if norm > 1 and (norm & 7) == 1 and _miller_rabin(norm):
                        v = _solve_norm(a_val, b_val)
                        return _kmm_exact_decompose((aa, b, c_base, d), v, k)
    raise RuntimeError("Diophantine RZ search exhausted.")


# Gate-sequence optimization pass


def _optimize_1q_sequence(gates: Sequence[str]) -> tuple[str, ...]:
    """Cancel adjacent inverses and fuse Z-powers on a single-qubit Clifford+T stream."""
    stack: list[str] = []
    push = stack.append
    pop = stack.pop
    z_get = _OP_TO_Z_POWER.get
    z_to_op = _Z_POWER_TO_OP
    self_inv = _SELF_INV_1Q
    for g in gates:
        if g == "h":
            if stack and stack[-1] == "h":
                pop()
            else:
                push("h")
            continue
        if g == "id":
            continue
        p_g = z_get(g)
        if p_g is not None:
            while stack:
                p_top = z_get(stack[-1])
                if p_top is None:
                    break
                pop()
                power = (p_top + p_g) & 7
                if power == 0:
                    g = ""
                    break
                fused = z_to_op[power]
                if len(fused) == 1:
                    g = fused[0]
                    p_g = power
                    continue
                push(fused[0])
                g = fused[1]
                break
            if g:
                push(g)
        elif stack and stack[-1] == g and g in self_inv:
            pop()
        else:
            push(g)
    return tuple(stack)


# Public Synthesizer & Compiler


class SolovayKitaevSynthesizer:
    """Single-qubit discrete Clifford+T synthesizer using an epsilon-net, SK, and 1D Rz KMM."""

    def __init__(self, max_depth: int = 2, basis_depth: int = 5) -> None:
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0:
            raise ValidationError(f"max_depth must be a non-negative int; got {max_depth!r}.")
        if isinstance(basis_depth, bool) or not isinstance(basis_depth, int) or basis_depth < 1:
            raise ValidationError(f"basis_depth must be an int >= 1; got {basis_depth!r}.")
        self.max_depth = max_depth
        self.basis_depth = basis_depth
        self._net_mats, self._net_seqs = _build_epsilon_net(basis_depth)
        self._net_quats = _mats_to_quats(self._net_mats)

    @property
    def basis_size(self) -> int:
        return len(self._net_seqs)

    def _sk_recurse(self, u_su2: np.ndarray, depth: int) -> tuple[np.ndarray, tuple[str, ...]]:
        """Recursive Dawson-Nielsen Solovay-Kitaev approximation on SU(2)."""
        if depth <= 0:
            u00 = complex(u_su2[0, 0])
            u01 = complex(u_su2[0, 1])
            q = np.array((u00.real, u00.imag, u01.real, u01.imag), dtype=np.float64)
            idx = int(np.argmax(np.abs(self._net_quats @ q)))
            return self._net_mats[idx], self._net_seqs[idx]

        u_prev, seq_prev = self._sk_recurse(u_su2, depth - 1)
        delta = u_su2 @ u_prev.conj().T
        v, w = _gc_decompose(delta)
        v_app, seq_v = self._sk_recurse(v, depth - 1)
        w_app, seq_w = self._sk_recurse(w, depth - 1)
        seq_vdg = tuple(_INV_GATE_MAP[g] for g in reversed(seq_v))
        seq_wdg = tuple(_INV_GATE_MAP[g] for g in reversed(seq_w))
        u_new = v_app @ w_app @ v_app.conj().T @ w_app.conj().T @ u_prev
        seq_new = _optimize_1q_sequence(seq_prev + seq_wdg + seq_vdg + seq_w + seq_v)
        return u_new, seq_new

    def _synthesize_rz_with_error(self, theta: float) -> tuple[tuple[str, ...], float]:
        """Internal RZ synthesis returning both the gate tuple and cached operator-norm error."""
        if isinstance(theta, bool) or not isinstance(theta, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Rotation angle must be a finite real number; got {theta!r}.")
        theta = float(theta)
        if not math.isfinite(theta):
            raise ValidationError(f"Rotation angle must be finite; got {theta!r}.")
        angle = math.atan2(math.sin(theta), math.cos(theta))
        k_pi4 = round(angle / _PI_OVER_4)
        if abs(angle - k_pi4 * _PI_OVER_4) < _PHASE_TOL:
            return _Z_POWER_TO_OP[k_pi4 & 7], 0.0

        if self.max_depth == 0:
            rz_su2 = _to_su2(_gate_matrix_1q("rz", (angle,)))
            _, seq = self._sk_recurse(rz_su2, 0)
            return seq, _rz_approx_error_fast(angle, seq)

        k_bits = 40 if self.max_depth == 1 else (58 if self.max_depth == 2 else 64)
        cache_key = (round(angle * 1e12), k_bits)
        with _RZ_CACHE_LOCK:
            cached_seq = _RZ_CACHE.get(cache_key)
            if cached_seq is not None:
                cached_err = _RZ_ERR_CACHE.get(cache_key)
                if cached_err is not None:
                    return cached_seq, cached_err
                err = _rz_approx_error_fast(angle, cached_seq)
                _RZ_ERR_CACHE[cache_key] = err
                return cached_seq, err

        try:
            raw = _synth_rz_diophantine(angle, k=k_bits)
            seq = _optimize_1q_sequence(raw)
        except RuntimeError:
            rz_su2 = _to_su2(_gate_matrix_1q("rz", (angle,)))
            _, seq = self._sk_recurse(rz_su2, self.max_depth)
        err = _rz_approx_error_fast(angle, seq)
        with _RZ_CACHE_LOCK:
            if len(_RZ_CACHE) >= _RZ_CACHE_MAX:
                _RZ_CACHE.clear()
                _RZ_ERR_CACHE.clear()
            _RZ_CACHE[cache_key] = seq
            _RZ_ERR_CACHE[cache_key] = err
        return seq, err

    def synthesize_rz(self, theta: float) -> tuple[str, ...]:
        """Synthesize RZ(theta) into {h, s, sdg, t, tdg, x, y, z}."""
        if isinstance(theta, bool) or not isinstance(theta, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Rotation angle must be a finite real number; got {theta!r}.")
        theta = float(theta)
        if not math.isfinite(theta):
            raise ValidationError(f"Rotation angle must be finite; got {theta!r}.")
        # Wrap to [-pi, pi]
        angle = math.atan2(math.sin(theta), math.cos(theta))
        # Exact Clifford+T check (multiples of pi/4)
        k_pi4 = round(angle / _PI_OVER_4)
        if abs(angle - k_pi4 * _PI_OVER_4) < _PHASE_TOL:
            return _Z_POWER_TO_OP[k_pi4 & 7]

        if self.max_depth == 0:
            rz_su2 = _to_su2(_gate_matrix_1q("rz", (angle,)))
            _, seq = self._sk_recurse(rz_su2, 0)
            return seq

        # Precision bit-depth k mapped from max_depth:
        # max_depth=1 -> k=40 (~1e-3), max_depth=2 -> k=58 (<1e-4), max_depth>=3 -> k=64 (<2e-5)
        k_bits = 40 if self.max_depth == 1 else (58 if self.max_depth == 2 else 64)
        cache_key = (round(angle * 1e12), k_bits)
        with _RZ_CACHE_LOCK:
            cached_seq = _RZ_CACHE.get(cache_key)
            if cached_seq is not None:
                return cached_seq

        try:
            raw = _synth_rz_diophantine(angle, k=k_bits)
            seq = _optimize_1q_sequence(raw)
        except RuntimeError:
            rz_su2 = _to_su2(_gate_matrix_1q("rz", (angle,)))
            _, seq = self._sk_recurse(rz_su2, self.max_depth)
        with _RZ_CACHE_LOCK:
            if len(_RZ_CACHE) >= _RZ_CACHE_MAX:
                _RZ_CACHE.clear()
                _RZ_ERR_CACHE.clear()
            _RZ_CACHE[cache_key] = seq
        return seq

    def synthesize_ry(self, theta: float) -> tuple[str, ...]:
        """Synthesize RY(theta) = S * H * RZ(theta) * H * Sdg."""
        if isinstance(theta, bool) or not isinstance(theta, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Rotation angle must be a finite real number; got {theta!r}.")
        theta = float(theta)
        if not math.isfinite(theta):
            raise ValidationError(f"Rotation angle must be finite; got {theta!r}.")
        angle = math.atan2(math.sin(theta), math.cos(theta))
        if abs(angle) < _PHASE_TOL:
            return ()
        if abs(angle - math.pi) < _PHASE_TOL or abs(angle + math.pi) < _PHASE_TOL:
            return ("y",)
        if abs(angle - math.pi / 2.0) < _PHASE_TOL:
            return ("sdg", "h", "s", "h", "s")
        if abs(angle + math.pi / 2.0) < _PHASE_TOL:
            return ("sdg", "h", "sdg", "h", "s")
        return _optimize_1q_sequence(("sdg", "h") + self.synthesize_rz(angle) + ("h", "s"))

    def synthesize_rx(self, theta: float) -> tuple[str, ...]:
        """Synthesize RX(theta) = H * RZ(theta) * H."""
        if isinstance(theta, bool) or not isinstance(theta, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Rotation angle must be a finite real number; got {theta!r}.")
        theta = float(theta)
        if not math.isfinite(theta):
            raise ValidationError(f"Rotation angle must be finite; got {theta!r}.")
        angle = math.atan2(math.sin(theta), math.cos(theta))
        if abs(angle) < _PHASE_TOL:
            return ()
        if abs(angle - math.pi) < _PHASE_TOL or abs(angle + math.pi) < _PHASE_TOL:
            return ("x",)
        return _optimize_1q_sequence(("h",) + self.synthesize_rz(angle) + ("h",))

    def synthesize(self, unitary: Any) -> tuple[str, ...]:
        """Synthesize an arbitrary 2x2 unitary matrix into Clifford+T gates (circuit order)."""
        arr = np.asarray(unitary, dtype=np.complex128)
        if arr.shape != (2, 2):
            raise ValidationError(f"Expected a 2x2 unitary matrix; got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValidationError("Unitary matrix contains non-finite entries.")
        err_u = float(np.linalg.norm(arr @ arr.conj().T - _I2, ord="fro"))
        if err_u > 1e-6:
            raise ValidationError(f"Input matrix is not unitary (||UU^H - I||_F = {err_u:.2e}).")

        if self.max_depth == 0:
            _, seq = self._sk_recurse(_to_su2(arr), 0)
            return _optimize_1q_sequence(seq)

        alpha, beta, gamma, _ = _zyz_angles(arr)
        seq = self.synthesize_rz(gamma) + self.synthesize_ry(beta) + self.synthesize_rz(alpha)
        return _optimize_1q_sequence(seq)

    def synthesize_sk(self, unitary: Any) -> tuple[str, ...]:
        """Pure recursive Solovay-Kitaev group-commutator synthesis on SU(2)."""
        arr = np.asarray(unitary, dtype=np.complex128)
        if arr.shape != (2, 2):
            raise ValidationError(f"Expected a 2x2 unitary matrix; got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValidationError("Unitary matrix contains non-finite entries.")
        err_u = float(np.linalg.norm(arr @ arr.conj().T - _I2, ord="fro"))
        if err_u > 1e-6:
            raise ValidationError(f"Input matrix is not unitary (||UU^H - I||_F = {err_u:.2e}).")
        u_su2 = _to_su2(arr)
        c24_mats, c24_seqs = _build_clifford_24()
        u00 = complex(u_su2[0, 0])
        u01 = complex(u_su2[0, 1])
        q = np.array((u00.real, u00.imag, u01.real, u01.imag), dtype=np.float64)
        c24_quats = (
            _CLIFFORD_24_QUATS if _CLIFFORD_24_QUATS is not None else _mats_to_quats(c24_mats)
        )
        best_c = int(np.argmax(np.abs(c24_quats @ q)))
        if _su2_distance(u_su2, c24_mats[best_c]) < 1e-12:
            return _optimize_1q_sequence(c24_seqs[best_c])
        _, seq = self._sk_recurse(u_su2, self.max_depth)
        return _optimize_1q_sequence(seq)

    @staticmethod
    def approximation_error(unitary: np.ndarray, gates: Sequence[str]) -> float:
        """Compute operator-norm distance modulo global phase between target and synthesized."""
        arr = np.asarray(unitary, dtype=np.complex128)
        if arr.shape != (2, 2):
            raise ValidationError(f"Expected a 2x2 unitary matrix; got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValidationError("Unitary matrix contains non-finite entries.")
        err_u = float(np.linalg.norm(arr @ arr.conj().T - _I2, ord="fro"))
        if err_u > 1e-6:
            raise ValidationError(f"Input matrix is not unitary (||UU^H - I||_F = {err_u:.2e}).")
        return _unitary_approx_error_fast(arr, gates)


# Clifford+T Circuit Compiler & Optimization Pass


def _local_cancel_tuples(
    raw: list[tuple[str, int, int]], num_qubits: int
) -> tuple[list[tuple[str, int, int]], bool]:
    """Single-pass O(G) cascading inverse-cancellation and Z-power fusion using per-qubit stacks.

    Each tuple is ``(name, q0, q1)`` where ``q1 == -1`` for single-qubit gates.
    """
    nodes: list[tuple[str, int, int] | None] = []
    append_node = nodes.append
    n_nodes = 0
    q_stacks: list[list[int]] = [[] for _ in range(num_qubits)]
    z_get = _OP_TO_Z_POWER.get
    z_to_op = _Z_POWER_TO_OP
    self_inv = _SELF_INV_1Q
    changed = False

    for item in raw:
        name, q0, q1 = item
        if q1 < 0:
            stack = q_stacks[q0]
            if name == "h":
                if stack:
                    prev_idx = stack[-1]
                    prev = nodes[prev_idx]
                    if prev is None:
                        while stack and nodes[stack[-1]] is None:
                            stack.pop()
                        prev = nodes[stack[-1]] if stack else None
                    if prev is not None and prev[0] == "h":
                        nodes[stack[-1]] = None
                        stack.pop()
                        changed = True
                        continue
                append_node(item)
                stack.append(n_nodes)
                n_nodes += 1
                continue
            if name == "id":
                changed = True
                continue
            p_cur = z_get(name)
            if p_cur is not None:
                cur_name = name
                while stack:
                    prev_idx = stack[-1]
                    prev = nodes[prev_idx]
                    if prev is None:
                        stack.pop()
                        continue
                    if prev[2] >= 0:
                        break
                    p_name = prev[0]
                    p_prev = z_get(p_name)
                    if p_prev is None:
                        break
                    power = (p_prev + p_cur) & 7
                    fused = z_to_op[power]
                    if len(fused) == 2 and fused[0] == p_name and fused[1] == cur_name:
                        break
                    nodes[prev_idx] = None
                    stack.pop()
                    changed = True
                    if power == 0:
                        cur_name = ""
                        break
                    if len(fused) == 1:
                        cur_name = fused[0]
                        p_cur = power
                        continue
                    append_node((fused[0], q0, -1))
                    stack.append(n_nodes)
                    n_nodes += 1
                    cur_name = fused[1]
                    break
                if cur_name:
                    append_node(item if cur_name == name else (cur_name, q0, -1))
                    stack.append(n_nodes)
                    n_nodes += 1
                continue
            # Other 1Q gates (x, y)
            if stack:
                while stack and nodes[stack[-1]] is None:
                    stack.pop()
                if stack:
                    prev_idx = stack[-1]
                    prev = nodes[prev_idx]
                    if prev is not None and prev[2] < 0 and prev[0] == name and name in self_inv:
                        nodes[prev_idx] = None
                        stack.pop()
                        changed = True
                        continue
            append_node(item)
            stack.append(n_nodes)
            n_nodes += 1
        elif name == "cx":
            s0 = q_stacks[q0]
            while s0 and nodes[s0[-1]] is None:
                s0.pop()
            s1 = q_stacks[q1]
            while s1 and nodes[s1[-1]] is None:
                s1.pop()
            if s0 and s1 and s0[-1] == s1[-1]:
                prev_idx = s0[-1]
                prev = nodes[prev_idx]
                if prev is not None and prev[0] == "cx" and prev[1] == q0 and prev[2] == q1:
                    nodes[prev_idx] = None
                    s0.pop()
                    s1.pop()
                    changed = True
                    continue
            append_node(item)
            s0.append(n_nodes)
            s1.append(n_nodes)
            n_nodes += 1
        else:
            append_node(item)
            q_stacks[q0].append(n_nodes)
            q_stacks[q1].append(n_nodes)
            n_nodes += 1

    if not changed:
        return raw, False
    return [n for n in nodes if n is not None], True


def _phase_poly_merge_tuples(
    ops: list[tuple[str, int, int]], num_qubits: int
) -> tuple[list[tuple[str, int, int]], bool]:
    """O(G) bit-packed phase-polynomial T-merge across CNOT-dihedral subcircuits.

    Tracks per-qubit linear parity vectors as Python int bitmasks and hashes each
    Z-phase gate by its parity mask so identical parities merge in O(1).
    """
    if len(ops) < 2 or num_qubits <= 0:
        return ops, False

    op_to_z = _OP_TO_Z_POWER
    z_to_op = _Z_POWER_TO_OP
    parity = [1 << q for q in range(num_qubits)]
    next_var = num_qubits
    var_limit = max(256, num_qubits * 4)

    mask_anchor: dict[int, int] = {}
    mask_power: dict[int, int] = {}
    mask_merged: set[int] = set()
    final_power: dict[int, int] = {}
    absorbed: set[int] = set()

    for i, (name, q0, q1) in enumerate(ops):
        if q1 < 0:
            p = op_to_z.get(name)
            if p is not None:
                m = parity[q0]
                anchor = mask_anchor.get(m)
                if anchor is not None:
                    mask_power[m] = (mask_power[m] + p) & 7
                    mask_merged.add(m)
                    absorbed.add(i)
                else:
                    mask_anchor[m] = i
                    mask_power[m] = p
            else:
                # Non-diagonal 1Q gate (h, x, y) introduces a fresh basis variable on q0
                if next_var >= var_limit:
                    for m in mask_merged:
                        final_power[mask_anchor[m]] = mask_power[m]
                    mask_anchor.clear()
                    mask_power.clear()
                    mask_merged.clear()
                    parity = [1 << q for q in range(num_qubits)]
                    next_var = num_qubits
                else:
                    parity[q0] = 1 << next_var
                    next_var += 1
        elif name == "cx":
            parity[q1] ^= parity[q0]
        else:
            if next_var + 2 >= var_limit:
                for m in mask_merged:
                    final_power[mask_anchor[m]] = mask_power[m]
                mask_anchor.clear()
                mask_power.clear()
                mask_merged.clear()
                parity = [1 << q for q in range(num_qubits)]
                next_var = num_qubits
            else:
                parity[q0] = 1 << next_var
                parity[q1] = 1 << (next_var + 1)
                next_var += 2

    if not absorbed:
        return ops, False

    for m in mask_merged:
        final_power[mask_anchor[m]] = mask_power[m]

    out: list[tuple[str, int, int]] = []
    append_out = out.append
    for i, op in enumerate(ops):
        if i in absorbed:
            continue
        fp = final_power.get(i)
        if fp is not None:
            if fp != 0:
                q0 = op[1]
                for g in z_to_op[fp]:
                    append_out((g, q0, -1))
        else:
            append_out(op)
    return out, True


def _optimize_gate_tuples(
    raw: list[tuple[str, int, int]], num_qubits: int
) -> list[tuple[str, int, int]]:
    """Run O(G) local cancellation and bit-packed phase-polynomial T-merge."""
    if not raw or num_qubits <= 0:
        return raw
    cur, _ = _local_cancel_tuples(raw, num_qubits)
    for _ in range(4):
        cur, merged = _phase_poly_merge_tuples(cur, num_qubits)
        if not merged:
            break
        cur, cancelled = _local_cancel_tuples(cur, num_qubits)
        if not cancelled:
            break
    return cur


def _materialize_ops(tuples: Sequence[tuple[str, int, int]]) -> list[Operation]:
    """Convert lightweight gate tuples to immutable Operation objects via a local flyweight."""
    op_1q: dict[tuple[str, int], Operation] = {}
    op_2q: dict[tuple[str, int, int], Operation] = {}
    out: list[Operation] = []
    append_out = out.append
    for name, q0, q1 in tuples:
        if q1 < 0:
            key1 = (name, q0)
            op = op_1q.get(key1)
            if op is None:
                op = Operation(name=name, qubits=(q0,))
                op_1q[key1] = op
            append_out(op)
        else:
            key2 = (name, q0, q1)
            op = op_2q.get(key2)
            if op is None:
                op = Operation(name=name, qubits=(q0, q1))
                op_2q[key2] = op
            append_out(op)
    return out


def _optimize_circuit_ops(ops: list[Operation]) -> list[Operation]:
    """Run O(G) inverse-cancellation, Z-power fusion, and phase-polynomial T-merge."""
    if not ops:
        return []
    max_q = -1
    can_fast = True
    tuples: list[tuple[str, int, int]] = []
    for op in ops:
        qs = op.qubits
        nq = len(qs)
        if nq == 1:
            q0 = qs[0]
            if q0 > max_q:
                max_q = q0
            tuples.append((op.name, q0, -1))
        elif nq == 2 and op.name == "cx":
            q0, q1 = qs
            if q0 > max_q:
                max_q = q0
            if q1 > max_q:
                max_q = q1
            tuples.append(("cx", q0, q1))
        else:
            can_fast = False
            break
    if can_fast:
        opt = _optimize_gate_tuples(tuples, max_q + 1)
        return _materialize_ops(opt)

    # Fallback for circuits containing non-standard >2Q operations
    current = list(ops)
    changed = True
    while changed:
        changed = False
        new_ops: list[Operation] = []
        last_on_qubit: dict[int, int] = {}

        def _invalidate(qubits: tuple[int, ...], last_on_qubit=last_on_qubit) -> None:
            for q in qubits:
                last_on_qubit.pop(q, None)

        for op in current:
            if op.name == "id":
                changed = True
                continue
            if len(op.qubits) == 1:
                q = op.qubits[0]
                prev_idx = last_on_qubit.get(q)
                if prev_idx is not None and new_ops[prev_idx] is not None:
                    prev_op = new_ops[prev_idx]
                    if len(prev_op.qubits) == 1:
                        p_name, c_name = prev_op.name, op.name
                        if p_name in _OP_TO_Z_POWER and c_name in _OP_TO_Z_POWER:
                            power = (_OP_TO_Z_POWER[p_name] + _OP_TO_Z_POWER[c_name]) & 7
                            fused = _Z_POWER_TO_OP[power]
                            if fused == (p_name, c_name):
                                idx = len(new_ops)
                                new_ops.append(op)
                                last_on_qubit[q] = idx
                                continue
                            new_ops[prev_idx] = None  # type: ignore[assignment]
                            changed = True
                            if power == 0:
                                last_on_qubit.pop(q, None)
                                continue
                            for fg in fused:
                                idx = len(new_ops)
                                new_ops.append(Operation(name=fg, qubits=(q,)))
                                last_on_qubit[q] = idx
                            continue
                        if p_name == c_name and p_name in _SELF_INV_1Q:
                            new_ops[prev_idx] = None  # type: ignore[assignment]
                            last_on_qubit.pop(q, None)
                            changed = True
                            continue
                idx = len(new_ops)
                new_ops.append(op)
                last_on_qubit[q] = idx
            elif len(op.qubits) == 2 and op.name == "cx":
                q0, q1 = op.qubits
                p0 = last_on_qubit.get(q0)
                p1 = last_on_qubit.get(q1)
                if (
                    p0 is not None
                    and p0 == p1
                    and new_ops[p0] is not None
                    and new_ops[p0].name == "cx"
                    and new_ops[p0].qubits == (q0, q1)
                ):
                    new_ops[p0] = None  # type: ignore[assignment]
                    last_on_qubit.pop(q0, None)
                    last_on_qubit.pop(q1, None)
                    changed = True
                    continue
                idx = len(new_ops)
                new_ops.append(op)
                last_on_qubit[q0] = idx
                last_on_qubit[q1] = idx
            else:
                new_ops.append(op)
                _invalidate(op.qubits)

        current = [o for o in new_ops if o is not None]
    return current


def _compute_metrics(
    num_qubits: int, ops: Sequence[Operation]
) -> tuple[int, int, int, dict[str, int]]:
    t_count = 0
    clifford_count = 0
    qubit_t_depth = [0] * num_qubits
    gate_counts: dict[str, int] = {
        "h": 0,
        "s": 0,
        "sdg": 0,
        "t": 0,
        "tdg": 0,
        "x": 0,
        "y": 0,
        "z": 0,
        "cx": 0,
    }
    t_gates = T_GATES
    c_gates = CLIFFORD_OUTPUT_GATES

    for op in ops:
        name = op.name
        if name in gate_counts:
            gate_counts[name] += 1
        else:
            gate_counts[name] = 1
        if name in t_gates:
            t_count += 1
            qubit_t_depth[op.qubits[0]] += 1
        elif name in c_gates:
            clifford_count += 1
            qs = op.qubits
            if len(qs) == 2:
                q0, q1 = qs
                d0 = qubit_t_depth[q0]
                d1 = qubit_t_depth[q1]
                if d1 > d0:
                    qubit_t_depth[q0] = d1
                elif d0 > d1:
                    qubit_t_depth[q1] = d0
            elif len(qs) > 2:
                d = max(qubit_t_depth[q] for q in qs)
                for q in qs:
                    qubit_t_depth[q] = d

    gate_counts = {k: v for k, v in gate_counts.items() if v}
    t_depth = max(qubit_t_depth, default=0)
    return t_count, t_depth, clifford_count, gate_counts


def _circuit_to_qasm2(circuit: Circuit) -> str:
    n = circuit.num_qubits
    q_arg = [f"q[{q}]" for q in range(n)]
    q1_end = [f"q[{q}];" for q in range(n)]
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n}];",
    ]
    append_line = lines.append
    for op in circuit.operations:
        qs = op.qubits
        nq = len(qs)
        if nq == 1:
            append_line(f"{op.name} {q1_end[qs[0]]}")
        elif nq == 2:
            append_line(f"{op.name} {q_arg[qs[0]]},{q_arg[qs[1]]};")
        else:
            qargs = ",".join(q_arg[q] for q in qs)
            append_line(f"{op.name} {qargs};")
    return "\n".join(lines)


def _circuit_unitary(circuit: Circuit) -> np.ndarray:
    """Compute full 2^n x 2^n unitary matrix for small circuits (MSB-first)."""
    from .tensor_equiv import _circuit_unitary_tensor

    return _circuit_unitary_tensor(circuit)


class CliffordTCompiler:
    """Fault-tolerant discrete compiler targeting {h, s, sdg, t, tdg, x, y, z, cx}."""

    def __init__(self, max_depth: int = 2, basis_depth: int = 5, *, optimize: bool = True) -> None:
        self.synthesizer = SolovayKitaevSynthesizer(max_depth=max_depth, basis_depth=basis_depth)
        self.optimize = bool(optimize)

    def _emit_gates(self, gates: Sequence[str], qubit: int, out: list[Operation]) -> None:
        for g in gates:
            out.append(Operation(name=g, qubits=(qubit,)))

    def _emit_tuples(
        self, gates: Sequence[str], qubit: int, out: list[tuple[str, int, int]]
    ) -> None:
        append_out = out.append
        for g in gates:
            append_out((g, qubit, -1))

    def _record_synth_error(
        self, target_u2: np.ndarray, gates: Sequence[str], error_acc: list[float]
    ) -> None:
        err = _unitary_approx_error_fast(target_u2, gates)
        if err > 1e-12:
            error_acc[0] += err

    def _emit_rz_tuple(
        self,
        angle: float,
        qubit: int,
        out: list[tuple[str, int, int]],
        error_acc: list[float],
        track_error: bool,
    ) -> None:
        if track_error:
            gates, err = self.synthesizer._synthesize_rz_with_error(angle)
            if err > 1e-12:
                error_acc[0] += err
        else:
            gates = self.synthesizer.synthesize_rz(angle)
        self._emit_tuples(gates, qubit, out)

    def _emit_ry_tuple(
        self,
        angle: float,
        qubit: int,
        out: list[tuple[str, int, int]],
        error_acc: list[float],
        track_error: bool,
    ) -> None:
        if isinstance(angle, bool) or not isinstance(angle, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Rotation angle must be a finite real number; got {angle!r}.")
        angle = float(angle)
        if not math.isfinite(angle):
            raise ValidationError(f"Rotation angle must be finite; got {angle!r}.")
        wrapped = math.atan2(math.sin(angle), math.cos(angle))
        if abs(wrapped) < _PHASE_TOL:
            return
        if abs(wrapped - math.pi) < _PHASE_TOL or abs(wrapped + math.pi) < _PHASE_TOL:
            out.append(("y", qubit, -1))
            return
        if abs(wrapped - math.pi * 0.5) < _PHASE_TOL:
            self._emit_tuples(("sdg", "h", "s", "h", "s"), qubit, out)
            return
        if abs(wrapped + math.pi * 0.5) < _PHASE_TOL:
            self._emit_tuples(("sdg", "h", "sdg", "h", "s"), qubit, out)
            return
        if track_error:
            rz_gates, err = self.synthesizer._synthesize_rz_with_error(wrapped)
            # RY = S H RZ H Sdg is Clifford-conjugated RZ; operator-norm error is identical
            if err > 1e-12:
                error_acc[0] += err
        else:
            rz_gates = self.synthesizer.synthesize_rz(wrapped)
        gates = _optimize_1q_sequence(("sdg", "h") + rz_gates + ("h", "s"))
        self._emit_tuples(gates, qubit, out)

    def _emit_rx_tuple(
        self,
        angle: float,
        qubit: int,
        out: list[tuple[str, int, int]],
        error_acc: list[float],
        track_error: bool,
    ) -> None:
        if isinstance(angle, bool) or not isinstance(angle, (int, float, np.integer, np.floating)):
            raise ValidationError(f"Rotation angle must be a finite real number; got {angle!r}.")
        angle = float(angle)
        if not math.isfinite(angle):
            raise ValidationError(f"Rotation angle must be finite; got {angle!r}.")
        wrapped = math.atan2(math.sin(angle), math.cos(angle))
        if abs(wrapped) < _PHASE_TOL:
            return
        if abs(wrapped - math.pi) < _PHASE_TOL or abs(wrapped + math.pi) < _PHASE_TOL:
            out.append(("x", qubit, -1))
            return
        if track_error:
            rz_gates, err = self.synthesizer._synthesize_rz_with_error(wrapped)
            # RX = H RZ H is Clifford-conjugated RZ; operator-norm error is identical
            if err > 1e-12:
                error_acc[0] += err
        else:
            rz_gates = self.synthesizer.synthesize_rz(wrapped)
        gates = _optimize_1q_sequence(("h",) + rz_gates + ("h",))
        self._emit_tuples(gates, qubit, out)

    def _compile_1q_op_tuple(
        self,
        op: Operation,
        out: list[tuple[str, int, int]],
        error_acc: list[float],
        track_error: bool,
    ) -> None:
        q = op.qubits[0]
        name = op.name
        if name == "id":
            return
        if name in ALLOWED_CLIFFORD_T_GATES:
            out.append((name, q, -1))
            return
        if name == "sx":
            self._emit_tuples(("h", "s", "h"), q, out)
            return
        if name == "sxdg":
            self._emit_tuples(("h", "sdg", "h"), q, out)
            return
        params = tuple(float(p.evaluate({})) for p in op.params)
        if name == "rz" or name == "p":
            self._emit_rz_tuple(params[0], q, out, error_acc, track_error)
            return
        if name == "ry":
            self._emit_ry_tuple(params[0], q, out, error_acc, track_error)
            return
        if name == "rx":
            self._emit_rx_tuple(params[0], q, out, error_acc, track_error)
            return
        if name == "u":
            theta, phi, lam = params
            gates = _optimize_1q_sequence(
                self.synthesizer.synthesize_rz(lam)
                + self.synthesizer.synthesize_ry(theta)
                + self.synthesizer.synthesize_rz(phi)
            )
            if track_error:
                self._record_synth_error(_gate_matrix_1q("u", params), gates, error_acc)
            self._emit_tuples(gates, q, out)
            return
        if name == "unitary" and op.matrix is not None:
            mat = np.asarray(op.matrix, dtype=np.complex128)
            gates = self.synthesizer.synthesize(mat)
            if track_error:
                self._record_synth_error(mat, gates, error_acc)
            self._emit_tuples(gates, q, out)
            return
        raise ValidationError(f"Unsupported 1Q operation {name!r} in CliffordTCompiler.")

    def _expand_op_tuple(
        self,
        op: Operation,
        out: list[tuple[str, int, int]],
        error_acc: list[float],
        track_error: bool,
    ) -> None:
        name = op.name
        if name == "barrier":
            return
        if name in _NON_UNITARY_OPS:
            raise ValidationError(
                f"CliffordTCompiler does not support non-unitary operation {name!r}."
            )
        qs = op.qubits
        nq = len(qs)
        if nq == 1:
            self._compile_1q_op_tuple(op, out, error_acc, track_error)
            return

        if nq == 2:
            a, b = qs
            if name == "cx":
                out.append(("cx", a, b))
            elif name == "cz":
                out.append(("h", b, -1))
                out.append(("cx", a, b))
                out.append(("h", b, -1))
            elif name == "cy":
                out.append(("sdg", b, -1))
                out.append(("cx", a, b))
                out.append(("s", b, -1))
            elif name == "swap":
                out.append(("cx", a, b))
                out.append(("cx", b, a))
                out.append(("cx", a, b))
            elif name == "iswap":
                out.append(("s", a, -1))
                out.append(("s", b, -1))
                out.append(("h", a, -1))
                out.append(("cx", a, b))
                out.append(("cx", b, a))
                out.append(("h", b, -1))
            elif name == "ch":
                self._emit_ry_tuple(_PI_OVER_4, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                self._emit_ry_tuple(-_PI_OVER_4, b, out, error_acc, track_error)
            elif name == "rzz":
                ang = float(op.params[0].evaluate({}))
                out.append(("cx", a, b))
                self._emit_rz_tuple(ang, b, out, error_acc, track_error)
                out.append(("cx", a, b))
            elif name == "rxx":
                ang = float(op.params[0].evaluate({}))
                out.append(("h", a, -1))
                out.append(("h", b, -1))
                out.append(("cx", a, b))
                self._emit_rz_tuple(ang, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                out.append(("h", a, -1))
                out.append(("h", b, -1))
            elif name == "ryy":
                ang = float(op.params[0].evaluate({}))
                out.append(("sdg", a, -1))
                out.append(("h", a, -1))
                out.append(("sdg", b, -1))
                out.append(("h", b, -1))
                out.append(("cx", a, b))
                self._emit_rz_tuple(ang, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                out.append(("h", a, -1))
                out.append(("s", a, -1))
                out.append(("h", b, -1))
                out.append(("s", b, -1))
            elif name == "cp":
                half = float(op.params[0].evaluate({})) * 0.5
                self._emit_rz_tuple(half, a, out, error_acc, track_error)
                self._emit_rz_tuple(half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                self._emit_rz_tuple(-half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
            elif name == "crz":
                half = float(op.params[0].evaluate({})) * 0.5
                self._emit_rz_tuple(half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                self._emit_rz_tuple(-half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
            elif name == "cry":
                half = float(op.params[0].evaluate({})) * 0.5
                self._emit_ry_tuple(half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                self._emit_ry_tuple(-half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
            elif name == "crx":
                half = float(op.params[0].evaluate({})) * 0.5
                out.append(("h", b, -1))
                self._emit_rz_tuple(half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                self._emit_rz_tuple(-half, b, out, error_acc, track_error)
                out.append(("cx", a, b))
                out.append(("h", b, -1))
            elif name == "unitary" and op.matrix is not None:
                from .gate_synthesis import qsd_decompose

                sub = qsd_decompose(np.asarray(op.matrix, dtype=np.complex128))
                for sub_op in sub.operations:
                    remapped = Operation(
                        name=sub_op.name,
                        qubits=tuple(qs[idx] for idx in sub_op.qubits),
                        params=sub_op.params,
                        matrix=sub_op.matrix,
                    )
                    self._expand_op_tuple(remapped, out, error_acc, track_error)
            else:
                raise ValidationError(f"Unsupported 2Q operation {name!r} in CliffordTCompiler.")
            return

        if nq == 3 and name == "ccx":
            c0, c1, t = qs
            out.extend(
                (
                    ("h", t, -1),
                    ("cx", c1, t),
                    ("tdg", t, -1),
                    ("cx", c0, t),
                    ("t", t, -1),
                    ("cx", c1, t),
                    ("tdg", t, -1),
                    ("cx", c0, t),
                    ("t", c1, -1),
                    ("t", t, -1),
                    ("cx", c0, c1),
                    ("h", t, -1),
                    ("t", c0, -1),
                    ("tdg", c1, -1),
                    ("cx", c0, c1),
                )
            )
            return

        if nq == 3 and name == "cswap":
            c, a, b = qs
            out.append(("cx", b, a))
            out.extend(
                (
                    ("h", b, -1),
                    ("cx", a, b),
                    ("tdg", b, -1),
                    ("cx", c, b),
                    ("t", b, -1),
                    ("cx", a, b),
                    ("tdg", b, -1),
                    ("cx", c, b),
                    ("t", a, -1),
                    ("t", b, -1),
                    ("cx", c, a),
                    ("h", b, -1),
                    ("t", c, -1),
                    ("tdg", a, -1),
                    ("cx", c, a),
                )
            )
            out.append(("cx", b, a))
            return

        if nq >= 3 and name == "unitary" and op.matrix is not None:
            from .gate_synthesis import qsd_decompose

            sub = qsd_decompose(np.asarray(op.matrix, dtype=np.complex128), qubits=qs)
            for sub_op in sub.operations:
                self._expand_op_tuple(sub_op, out, error_acc, track_error)
            return

        raise ValidationError(f"Unsupported {nq}Q operation {name!r} in CliffordTCompiler.")

    def compile(self, circuit: Circuit, *, track_error: bool | None = None) -> CliffordTReport:
        """Compile an OpenQML Circuit into discrete fault-tolerant Clifford+T gates."""
        if not isinstance(circuit, Circuit):
            raise ValidationError(f"Expected Circuit instance; got {type(circuit).__name__}.")
        if circuit.parameters:
            raise ValidationError(
                f"Circuit contains unbound parameters: {sorted(circuit.parameters)}."
            )

        use_error_bound = (circuit.num_qubits > 6) if track_error is None else bool(track_error)
        error_acc = [0.0]
        raw_tuples: list[tuple[str, int, int]] = []
        for op in circuit.operations:
            self._expand_op_tuple(op, raw_tuples, error_acc, use_error_bound)

        final_tuples = (
            _optimize_gate_tuples(raw_tuples, circuit.num_qubits) if self.optimize else raw_tuples
        )
        final_ops = _materialize_ops(final_tuples)
        compiled = Circuit(
            circuit.num_qubits,
            final_ops,
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )

        t_count, t_depth, clifford_count, gate_counts = _compute_metrics(
            circuit.num_qubits, compiled.operations
        )

        if not use_error_bound:
            u_orig = _circuit_unitary(circuit)
            u_comp = _circuit_unitary(compiled)
            dim = 1 << circuit.num_qubits
            overlap = np.trace(u_orig.conj().T @ u_comp)
            fidelity = float(min(1.0, max(0.0, (abs(overlap) / dim) ** 2)))
            phase = float(np.angle(overlap)) if abs(overlap) > 1e-15 else 0.0
            approx_err = float(np.linalg.norm(u_orig - np.exp(-1.0j * phase) * u_comp, ord=2))
            if approx_err < 1e-12:
                approx_err = 0.0
            if fidelity > 1.0 - 1e-12:
                fidelity = 1.0
        else:
            # Rigorous triangle-inequality upper bound from exact per-gate SU(2) synthesis errors
            approx_err = float(min(2.0, error_acc[0]))
            if approx_err < 1e-12:
                approx_err = 0.0
            fidelity = float(max(0.0, 1.0 - 0.5 * approx_err * approx_err))
            if fidelity > 1.0 - 1e-12:
                fidelity = 1.0

        return CliffordTReport(
            compiled_circuit=compiled,
            t_count=t_count,
            t_depth=t_depth,
            clifford_count=clifford_count,
            approximation_error=approx_err,
            process_fidelity=fidelity,
            qasm_output=_circuit_to_qasm2(compiled),
            gate_counts=gate_counts,
        )
