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
_NON_UNITARY_OPS: frozenset[str] = (
    frozenset(CHANNEL_GATES)
    | frozenset(LOOP_OPERATIONS)
    | frozenset({"measure", "reset", "if_else", "classical_set", "index_error"})
)

_PHASE_TOL = 1e-11
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Standard 2x2 gate matrices
_I2 = np.eye(2, dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_H2 = np.array([[_INV_SQRT2, _INV_SQRT2], [_INV_SQRT2, -_INV_SQRT2]], dtype=np.complex128)
_S2 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
_SDG2 = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
_T2 = np.array([[1.0, 0.0], [0.0, np.exp(1.0j * math.pi / 4.0)]], dtype=np.complex128)
_TDG2 = np.array([[1.0, 0.0], [0.0, np.exp(-1.0j * math.pi / 4.0)]], dtype=np.complex128)
_SX2 = 0.5 * np.array([[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]], dtype=np.complex128)
_SXDG2 = 0.5 * np.array([[1.0 - 1.0j, 1.0 + 1.0j], [1.0 + 1.0j, 1.0 - 1.0j]], dtype=np.complex128)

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
_EPSILON_NET_LOCK = threading.Lock()
_RZ_CACHE: dict[tuple[int, int], tuple[str, ...]] = {}
_RZ_CACHE_LOCK = threading.Lock()
_RZ_CACHE_MAX = 4096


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
    det = np.linalg.det(u2)
    if abs(det) < 1e-12:
        raise ValidationError("Matrix is singular and cannot be normalized to SU(2).")
    return np.asarray(u2 / np.sqrt(det), dtype=np.complex128)


def _su2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Operator-norm distance modulo global phase: min_phi ||a - exp(i*phi)*b||_2."""
    ov = complex(np.trace(a.conj().T @ b))
    tr = abs(ov)
    if tr > 1.999999:
        phase = ov / tr
        return float(np.linalg.norm(a - phase.conjugate() * b, ord=2))
    return math.sqrt(max(0.0, 2.0 - min(2.0, tr)))


def _gate_matrix_1q(name: str, params: tuple[float, ...] = ()) -> np.ndarray:
    if name == "id":
        return _I2
    if name == "x":
        return _X2
    if name == "y":
        return _Y2
    if name == "z":
        return _Z2
    if name == "h":
        return _H2
    if name == "s":
        return _S2
    if name == "sdg":
        return _SDG2
    if name == "t":
        return _T2
    if name == "tdg":
        return _TDG2
    if name == "sx":
        return _SX2
    if name == "sxdg":
        return _SXDG2
    if name == "rx":
        t = params[0] / 2.0
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
    if name == "ry":
        t = params[0] / 2.0
        c, s = math.cos(t), math.sin(t)
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rz":
        t = params[0] / 2.0
        return np.array([[np.exp(-1.0j * t), 0.0], [0.0, np.exp(1.0j * t)]], dtype=np.complex128)
    if name == "p":
        return np.array([[1.0, 0.0], [0.0, np.exp(1.0j * params[0])]], dtype=np.complex128)
    if name == "u":
        theta, phi, lam = params
        c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
        return np.array(
            [
                [c, -np.exp(1.0j * lam) * s],
                [np.exp(1.0j * phi) * s, np.exp(1.0j * (phi + lam)) * c],
            ],
            dtype=np.complex128,
        )
    raise ValidationError(f"Unsupported 1Q gate '{name}' in Clifford+T compiler.")


def _gates_to_matrix(gates: Sequence[str]) -> np.ndarray:
    """Multiply a circuit-order gate sequence into a 2x2 unitary matrix."""
    mat = _I2.copy()
    for g in gates:
        mat = _gate_matrix_1q(g) @ mat
    return mat


def _zyz_angles(u2: np.ndarray) -> tuple[float, float, float, float]:
    """Decompose 2x2 unitary u2 = exp(i*gp) * RZ(alpha) * RY(beta) * RZ(gamma)."""
    det = np.linalg.det(u2)
    gp = 0.5 * float(np.angle(det))
    su2 = u2 * np.exp(-1.0j * gp)
    u00 = su2[0, 0]
    u10 = su2[1, 0]
    mag00 = min(1.0, float(abs(u00)))
    mag10 = min(1.0, float(abs(u10)))
    beta = 2.0 * math.atan2(mag10, mag00)
    if mag00 < _PHASE_TOL:
        alpha = 2.0 * float(np.angle(u10))
        gamma = 0.0
    elif mag10 < _PHASE_TOL:
        alpha = 2.0 * float(np.angle(su2[1, 1]))
        gamma = 0.0
    else:
        phi_plus = float(np.angle(su2[1, 1]))
        phi_minus = float(np.angle(u10))
        alpha = phi_plus + phi_minus
        gamma = phi_plus - phi_minus
    return alpha, beta, gamma, gp


def _su2_to_axis_angle(u: np.ndarray) -> tuple[np.ndarray, float]:
    if u[0, 0].real + u[1, 1].real < 0.0:
        u = -u
    c = float(np.clip(0.5 * (u[0, 0].real + u[1, 1].real), -1.0, 1.0))
    theta = 2.0 * math.acos(c)
    if theta < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    s = math.sin(theta / 2.0)
    nx = -(u[0, 1].imag + u[1, 0].imag) / (2.0 * s)
    ny = -(u[0, 1].real - u[1, 0].real) / (2.0 * s)
    nz = -(u[0, 0].imag - u[1, 1].imag) / (2.0 * s)
    n = np.array([nx, ny, nz], dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0
    return n / norm, theta


def _su2_from_axis_angle(n: np.ndarray, theta: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return c * _I2 - 1.0j * s * (n[0] * _X2 + n[1] * _Y2 + n[2] * _Z2)


def _gc_decompose(delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dawson-Nielsen group commutator decomposition: delta = V W V^H W^H."""
    n_target, theta = _su2_to_axis_angle(delta)
    if theta < 1e-12:
        return _I2.copy(), _I2.copy()
    sin_half_phi = math.sqrt(min(1.0, math.sin(theta / 4.0)))
    phi = 2.0 * math.asin(min(1.0, sin_half_phi))
    v0 = _su2_from_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float64), phi)
    w0 = _su2_from_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float64), phi)
    comm0 = v0 @ w0 @ v0.conj().T @ w0.conj().T
    n_comm, _ = _su2_to_axis_angle(comm0)
    cross = np.cross(n_comm, n_target)
    dot = float(np.dot(n_comm, n_target))
    cross_norm = float(np.linalg.norm(cross))
    if cross_norm < 1e-12:
        if dot > 0.0:
            s_mat = _I2.copy()
        else:
            perp = (
                np.array([1.0, 0.0, 0.0], dtype=np.float64)
                if abs(n_comm[0]) < 0.9
                else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            )
            perp = perp - float(np.dot(perp, n_comm)) * n_comm
            perp /= float(np.linalg.norm(perp))
            s_mat = _su2_from_axis_angle(perp, math.pi)
    else:
        axis = cross / cross_norm
        ang = math.acos(float(np.clip(dot, -1.0, 1.0)))
        s_mat = _su2_from_axis_angle(axis, ang)
    return s_mat @ v0 @ s_mat.conj().T, s_mat @ w0 @ s_mat.conj().T


def _su2_mat_key(m: np.ndarray) -> tuple[float, ...]:
    v = m.ravel()
    for x in v:
        if abs(x) > 1e-9:
            if x.real < -1e-9 or (abs(x.real) <= 1e-9 and x.imag < -1e-9):
                m = -m
            break
    return tuple(np.round(m.real.ravel(), 7)) + tuple(np.round(m.imag.ravel(), 7))


def _build_clifford_24() -> tuple[np.ndarray, tuple[tuple[str, ...], ...]]:
    """Precompute all 24 exact single-qubit Clifford group elements in SU(2) with T_count == 0."""
    global _CLIFFORD_24_CACHE
    if _CLIFFORD_24_CACHE is not None:
        return _CLIFFORD_24_CACHE
    with _EPSILON_NET_LOCK:
        if _CLIFFORD_24_CACHE is not None:
            return _CLIFFORD_24_CACHE
        cliff_gens = (("h", _SU2_GENS["h"]), ("s", _SU2_GENS["s"]), ("sdg", _SU2_GENS["sdg"]))
        seen: set[tuple[float, ...]] = {_su2_mat_key(_I2)}
        frontier: list[tuple[np.ndarray, tuple[str, ...]]] = [(_I2.copy(), ())]
        all_items: list[tuple[np.ndarray, tuple[str, ...]]] = list(frontier)
        while frontier:
            nxt: list[tuple[np.ndarray, tuple[str, ...]]] = []
            for mat, seq in frontier:
                for gname, gm in cliff_gens:
                    nm = gm @ mat
                    k = _su2_mat_key(nm)
                    if k not in seen:
                        seen.add(k)
                        nxt.append((nm, seq + (gname,)))
            frontier = nxt
            all_items.extend(nxt)
        mats = np.array([m for m, _ in all_items], dtype=np.complex128)
        mats.flags.writeable = False
        seqs = tuple(s for _, s in all_items)
        _CLIFFORD_24_CACHE = (mats, seqs)
        return mats, seqs


def _build_epsilon_net(basis_depth: int) -> tuple[np.ndarray, tuple[tuple[str, ...], ...]]:
    """Precompute and cache SU(2) epsilon-net generated by {H, T, Tdg, S, Sdg}."""
    c24_mats, c24_seqs = _build_clifford_24()
    with _EPSILON_NET_LOCK:
        cached = _EPSILON_NET_CACHE.get(basis_depth)
        if cached is not None:
            return cached

        seen: set[tuple[float, ...]] = set()
        frontier: list[tuple[np.ndarray, tuple[str, ...]]] = [(_I2.copy(), ())]
        seen.add(_su2_mat_key(_I2))
        all_items: list[tuple[np.ndarray, tuple[str, ...]]] = list(frontier)

        for _ in range(basis_depth):
            nxt: list[tuple[np.ndarray, tuple[str, ...]]] = []
            for mat, seq in frontier:
                for gname, gm in _SU2_GENS.items():
                    nm = gm @ mat
                    k = _su2_mat_key(nm)
                    if k not in seen:
                        seen.add(k)
                        nxt.append((nm, seq + (gname,)))
            frontier = nxt
            all_items.extend(nxt)
            if not frontier:
                break

        # Ensure all 24 exact single-qubit Clifford gates are always present with T_count == 0
        for cm, cs in zip(c24_mats, c24_seqs, strict=True):
            k = _su2_mat_key(cm)
            if k not in seen:
                seen.add(k)
                all_items.append((cm, cs))

        mats = np.array([m for m, _ in all_items], dtype=np.complex128)
        mats.flags.writeable = False
        seqs = tuple(s for _, s in all_items)
        _EPSILON_NET_CACHE[basis_depth] = (mats, seqs)
        return mats, seqs


# Exact Z[omega] Diophantine + KMM 1D Rz(theta) synthesis


def _miller_rabin(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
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
    a_val, b_val = _z_norm_rel(x)
    return a_val * a_val - 2 * b_val * b_val


def _round_div(num: int, den: int) -> int:
    if den < 0:
        num, den = -num, -den
    if num >= 0:
        return (num + den // 2) // den
    return -((-num + den // 2) // den)


def _z_div(
    x: tuple[int, int, int, int], y: tuple[int, int, int, int]
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    ny = _z_norm_abs(y)
    y_bar = _z_conj(y)
    a_val, b_val = _z_norm_rel(y)
    yyb_bullet = (a_val, -b_val, 0, b_val)
    num = _z_mul(_z_mul(x, y_bar), yyb_bullet)
    q = tuple(_round_div(c, ny) for c in num)
    return (q[0], q[1], q[2], q[3]), _z_sub(x, _z_mul((q[0], q[1], q[2], q[3]), y))


def _z_gcd(x: tuple[int, int, int, int], y: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    for _ in range(300):
        if y == (0, 0, 0, 0):
            return x
        _, r = _z_div(x, y)
        x, y = y, r
    raise RuntimeError("Euclidean GCD in Z[omega] did not converge.")


def _sqrt_neg1_mod_p(p: int) -> int:
    rng = random.Random(42)
    for _ in range(256):
        g = rng.randrange(2, p - 1)
        x = pow(g, (p - 1) // 4, p)
        if (x * x) % p == p - 1:
            return x
    raise RuntimeError("Failed to find sqrt(-1) mod p.")


def _solve_norm(a_val: int, b_val: int) -> tuple[int, int, int, int]:
    p = a_val * a_val - 2 * b_val * b_val
    x = _sqrt_neg1_mod_p(p)
    r_z = (a_val, b_val, 0, -b_val)
    v = _z_gcd(r_z, (x, 0, 1, 0))
    lam = (1, 1, 0, -1)
    lam_inv = (-1, 1, 0, -1)
    sqrt2 = math.sqrt(2.0)
    target_val = a_val + b_val * sqrt2
    for _ in range(128):
        va, vb = _z_norm_rel(v)
        if (va, vb) == (a_val, b_val):
            return v
        if va + vb * sqrt2 < target_val:
            v = _z_mul(v, lam)
        else:
            v = _z_mul(v, lam_inv)
    raise RuntimeError("Failed to scale norm solution in Z[omega].")


def _is_div_sqrt2(z: tuple[int, int, int, int]) -> bool:
    return ((z[0] + z[2]) & 1) == 0 and ((z[1] + z[3]) & 1) == 0


def _div_sqrt2(z: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    a, b, c, d = z
    return ((b - d) // 2, (a + c) // 2, (b + d) // 2, (c - a) // 2)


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


def _kmm_exact_decompose(
    u: tuple[int, int, int, int], v: tuple[int, int, int, int], k: int
) -> tuple[str, ...]:
    """Decompose 1/sqrt(2)^k [[u, -v*], [v, u*]] into circuit-order Clifford+T gates."""
    ops_ltr: list[tuple[str, int]] = []
    m = 0
    last_was_h = False
    for _ in range(1200):
        if k == 0:
            break
        if _is_div_sqrt2(u) and _is_div_sqrt2(v):
            u = _div_sqrt2(u)
            v = _div_sqrt2(v)
            k -= 1
            last_was_h = False
            continue
        found_j: int | None = None
        for j in range(4):
            vj = _z_mul(v, _W_POWS[(-j) & 7])
            s1 = _z_add(u, vj)
            s2 = _z_sub(u, vj)
            if _is_div_sqrt2(s1) and _is_div_sqrt2(s2):
                s1d = _div_sqrt2(s1)
                s2d = _div_sqrt2(s2)
                if _is_div_sqrt2(s1d) and _is_div_sqrt2(s2d):
                    found_j = j
                    u = _div_sqrt2(s1d)
                    v = _div_sqrt2(s2d)
                    k -= 1
                    last_was_h = True
                    break
        if found_j is None:
            j_cands = (1, 2, 3) if last_was_h else (0, 1, 2, 3)
            for j in j_cands:
                vj = _z_mul(v, _W_POWS[(-j) & 7])
                s1 = _z_add(u, vj)
                s2 = _z_sub(u, vj)
                if _is_div_sqrt2(s1) and _is_div_sqrt2(s2):
                    found_j = j
                    u = _div_sqrt2(s1)
                    v = _div_sqrt2(s2)
                    last_was_h = True
                    break
        if found_j is None:
            raise RuntimeError(f"KMM decomposition stalled at k={k}.")
        ops_ltr.append(("t", found_j))
        ops_ltr.append(("h", 1))
        m = (m + 4 - found_j) & 7

    if v == (0, 0, 0, 0):
        a = _W_POWS.index(u)
        ops_ltr.append(("t", (m - 2 * a) & 7))
    elif u == (0, 0, 0, 0):
        b = _W_POWS.index(v)
        ops_ltr.append(("x", 1))
        ops_ltr.append(("t", (m + 4 - 2 * b) & 7))
    else:
        raise RuntimeError("KMM remainder is not a valid Pauli/phase unit.")

    # Convert left-to-right matrix product into right-to-left circuit order
    circuit_gates: list[str] = []
    for name, power in reversed(ops_ltr):
        if name == "h":
            circuit_gates.append("h")
        elif name == "x":
            circuit_gates.append("x")
        elif name == "t":
            p = power & 7
            if p != 0:
                circuit_gates.extend(_Z_POWER_TO_OP[p])
    return tuple(circuit_gates)


def _spiral_range(limit: int) -> list[int]:
    out = [0]
    for i in range(1, limit + 1):
        out.append(i)
        out.append(-i)
    return out


_SPIRAL_250 = _spiral_range(250)


def _synth_rz_diophantine(theta: float, k: int) -> tuple[str, ...]:
    """Synthesize RZ(theta) to ~2^(-k/4) precision using Z[omega] Diophantine + KMM."""
    r_radius = float(1 << (k // 2))
    r_sq_limit = 1 << k
    s2 = math.sqrt(0.5)
    sqrt2 = math.sqrt(2.0)
    tx = r_radius * math.cos(-theta / 2.0)
    ty = r_radius * math.sin(-theta / 2.0)

    for b in _SPIRAL_250:
        for d in _SPIRAL_250:
            x0 = (b - d) * s2
            y0 = (b + d) * s2
            a_base = round(tx - x0)
            c_base = round(ty - y0)
            for da in (0, -1, 1):
                aa = a_base + da
                ux = aa + x0
                uy = c_base + y0
                if ux * ux + uy * uy <= r_sq_limit:
                    a_val = r_sq_limit - (aa * aa + b * b + c_base * c_base + d * d)
                    b_val = -(aa * b + b * c_base + c_base * d - d * aa)
                    if a_val + b_val * sqrt2 > 0.0 and a_val - b_val * sqrt2 > 0.0:
                        norm = a_val * a_val - 2 * b_val * b_val
                        if norm > 1 and (norm & 7) == 1 and _miller_rabin(norm):
                            v = _solve_norm(a_val, b_val)
                            return _kmm_exact_decompose((aa, b, c_base, d), v, k)
    raise RuntimeError("Diophantine RZ search exhausted.")


# Gate-sequence optimization pass


def _optimize_1q_sequence(gates: Sequence[str]) -> tuple[str, ...]:
    """Cancel adjacent inverses and fuse Z-powers on a single-qubit Clifford+T stream."""
    stack: list[str] = []
    for g in gates:
        if g == "id":
            continue
        if not stack:
            stack.append(g)
            continue
        top = stack[-1]
        if top in _OP_TO_Z_POWER and g in _OP_TO_Z_POWER:
            stack.pop()
            power = (_OP_TO_Z_POWER[top] + _OP_TO_Z_POWER[g]) & 7
            if power:
                stack.extend(_Z_POWER_TO_OP[power])
        elif top == g and g in {"h", "x", "y", "z"}:
            stack.pop()
        else:
            stack.append(g)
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

    @property
    def basis_size(self) -> int:
        return len(self._net_seqs)

    def _sk_recurse(self, u_su2: np.ndarray, depth: int) -> tuple[np.ndarray, tuple[str, ...]]:
        """Recursive Dawson-Nielsen Solovay-Kitaev approximation on SU(2)."""
        if depth <= 0:
            trs = np.abs(np.einsum("nij,ij->n", self._net_mats.conj(), u_su2))
            idx = int(np.argmax(trs))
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
        k_pi4 = round(angle / (math.pi / 4.0))
        if abs(angle - k_pi4 * (math.pi / 4.0)) < _PHASE_TOL:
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
        trs = np.abs(np.einsum("nij,ij->n", c24_mats.conj(), u_su2))
        best_c = int(np.argmax(trs))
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
        target_su2 = _to_su2(arr)
        approx_su2 = _to_su2(_gates_to_matrix(gates))
        return _su2_distance(target_su2, approx_su2)


# Clifford+T Circuit Compiler & Optimization Pass


def _optimize_circuit_ops(ops: list[Operation]) -> list[Operation]:
    """Run iterative inverse-cancellation and Z-power fusion pass across the circuit."""
    current = list(ops)
    changed = True
    while changed:
        changed = False
        new_ops: list[Operation] = []
        # Track last unblocked 1Q op index in new_ops per qubit, or last 2Q op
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
                        if p_name == c_name and p_name in {"h", "x", "y", "z"}:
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
    gate_counts: dict[str, int] = {}

    for op in ops:
        name = op.name
        gate_counts[name] = gate_counts.get(name, 0) + 1
        if name in T_GATES:
            t_count += 1
            q = op.qubits[0]
            qubit_t_depth[q] += 1
        elif name in CLIFFORD_OUTPUT_GATES:
            clifford_count += 1
            if len(op.qubits) > 1:
                d = max(qubit_t_depth[q] for q in op.qubits)
                for q in op.qubits:
                    qubit_t_depth[q] = d

    t_depth = max(qubit_t_depth, default=0)
    return t_count, t_depth, clifford_count, gate_counts


def _circuit_to_qasm2(circuit: Circuit) -> str:
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{circuit.num_qubits}];",
    ]
    for op in circuit.operations:
        qargs = ",".join(f"q[{q}]" for q in op.qubits)
        lines.append(f"{op.name} {qargs};")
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

    def _record_synth_error(
        self, target_u2: np.ndarray, gates: Sequence[str], error_acc: list[float]
    ) -> None:
        err = self.synthesizer.approximation_error(target_u2, gates)
        if err > 1e-12:
            error_acc[0] += err

    def _emit_rz(
        self, angle: float, qubit: int, out: list[Operation], error_acc: list[float]
    ) -> None:
        gates = self.synthesizer.synthesize_rz(angle)
        self._record_synth_error(_gate_matrix_1q("rz", (angle,)), gates, error_acc)
        self._emit_gates(gates, qubit, out)

    def _emit_ry(
        self, angle: float, qubit: int, out: list[Operation], error_acc: list[float]
    ) -> None:
        gates = self.synthesizer.synthesize_ry(angle)
        self._record_synth_error(_gate_matrix_1q("ry", (angle,)), gates, error_acc)
        self._emit_gates(gates, qubit, out)

    def _emit_rx(
        self, angle: float, qubit: int, out: list[Operation], error_acc: list[float]
    ) -> None:
        gates = self.synthesizer.synthesize_rx(angle)
        self._record_synth_error(_gate_matrix_1q("rx", (angle,)), gates, error_acc)
        self._emit_gates(gates, qubit, out)

    def _compile_1q_op(self, op: Operation, out: list[Operation], error_acc: list[float]) -> None:
        q = op.qubits[0]
        name = op.name
        params = tuple(float(p.evaluate({})) for p in op.params)

        if name == "id":
            return
        if name in ALLOWED_CLIFFORD_T_GATES:
            out.append(Operation(name=name, qubits=(q,)))
            return
        if name == "sx":
            self._emit_gates(("h", "s", "h"), q, out)
            return
        if name == "sxdg":
            self._emit_gates(("h", "sdg", "h"), q, out)
            return
        if name in {"rz", "p"}:
            self._emit_rz(params[0], q, out, error_acc)
            return
        if name == "ry":
            self._emit_ry(params[0], q, out, error_acc)
            return
        if name == "rx":
            self._emit_rx(params[0], q, out, error_acc)
            return
        if name == "u":
            theta, phi, lam = params
            gates = _optimize_1q_sequence(
                self.synthesizer.synthesize_rz(lam)
                + self.synthesizer.synthesize_ry(theta)
                + self.synthesizer.synthesize_rz(phi)
            )
            self._record_synth_error(_gate_matrix_1q("u", params), gates, error_acc)
            self._emit_gates(gates, q, out)
            return
        if name == "unitary" and op.matrix is not None:
            mat = np.asarray(op.matrix, dtype=np.complex128)
            gates = self.synthesizer.synthesize(mat)
            self._record_synth_error(mat, gates, error_acc)
            self._emit_gates(gates, q, out)
            return
        raise ValidationError(f"Unsupported 1Q operation {name!r} in CliffordTCompiler.")

    def _expand_op(self, op: Operation, out: list[Operation], error_acc: list[float]) -> None:
        name = op.name
        if name == "barrier":
            return
        if name in _NON_UNITARY_OPS:
            raise ValidationError(
                f"CliffordTCompiler does not support non-unitary operation {name!r}."
            )
        if len(op.qubits) == 1:
            self._compile_1q_op(op, out, error_acc)
            return

        params = tuple(float(p.evaluate({})) for p in op.params)
        if len(op.qubits) == 2:
            a, b = op.qubits
            if name == "cx":
                out.append(Operation(name="cx", qubits=(a, b)))
            elif name == "cz":
                out.append(Operation(name="h", qubits=(b,)))
                out.append(Operation(name="cx", qubits=(a, b)))
                out.append(Operation(name="h", qubits=(b,)))
            elif name == "cy":
                out.append(Operation(name="sdg", qubits=(b,)))
                out.append(Operation(name="cx", qubits=(a, b)))
                out.append(Operation(name="s", qubits=(b,)))
            elif name == "swap":
                out.append(Operation(name="cx", qubits=(a, b)))
                out.append(Operation(name="cx", qubits=(b, a)))
                out.append(Operation(name="cx", qubits=(a, b)))
            elif name == "iswap":
                out.append(Operation(name="s", qubits=(a,)))
                out.append(Operation(name="s", qubits=(b,)))
                out.append(Operation(name="h", qubits=(a,)))
                out.append(Operation(name="cx", qubits=(a, b)))
                out.append(Operation(name="cx", qubits=(b, a)))
                out.append(Operation(name="h", qubits=(b,)))
            elif name == "ch":
                self._emit_ry(math.pi / 4.0, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_ry(-math.pi / 4.0, b, out, error_acc)
            elif name == "rzz":
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_rz(params[0], b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
            elif name == "rxx":
                out.append(Operation(name="h", qubits=(a,)))
                out.append(Operation(name="h", qubits=(b,)))
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_rz(params[0], b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                out.append(Operation(name="h", qubits=(a,)))
                out.append(Operation(name="h", qubits=(b,)))
            elif name == "ryy":
                out.append(Operation(name="sdg", qubits=(a,)))
                out.append(Operation(name="h", qubits=(a,)))
                out.append(Operation(name="sdg", qubits=(b,)))
                out.append(Operation(name="h", qubits=(b,)))
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_rz(params[0], b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                out.append(Operation(name="h", qubits=(a,)))
                out.append(Operation(name="s", qubits=(a,)))
                out.append(Operation(name="h", qubits=(b,)))
                out.append(Operation(name="s", qubits=(b,)))
            elif name == "cp":
                half = params[0] / 2.0
                self._emit_rz(half, a, out, error_acc)
                self._emit_rz(half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_rz(-half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
            elif name == "crz":
                half = params[0] / 2.0
                self._emit_rz(half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_rz(-half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
            elif name == "cry":
                half = params[0] / 2.0
                self._emit_ry(half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_ry(-half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
            elif name == "crx":
                half = params[0] / 2.0
                out.append(Operation(name="h", qubits=(b,)))
                self._emit_rz(half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                self._emit_rz(-half, b, out, error_acc)
                out.append(Operation(name="cx", qubits=(a, b)))
                out.append(Operation(name="h", qubits=(b,)))
            elif name == "unitary" and op.matrix is not None:
                from .gate_synthesis import qsd_decompose

                sub = qsd_decompose(np.asarray(op.matrix, dtype=np.complex128))
                for sub_op in sub.operations:
                    remapped = Operation(
                        name=sub_op.name,
                        qubits=tuple(op.qubits[idx] for idx in sub_op.qubits),
                        params=sub_op.params,
                        matrix=sub_op.matrix,
                    )
                    self._expand_op(remapped, out, error_acc)
            else:
                raise ValidationError(f"Unsupported 2Q operation {name!r} in CliffordTCompiler.")
            return

        if len(op.qubits) == 3 and name == "ccx":
            c0, c1, t = op.qubits
            seq = (
                ("h", (t,)),
                ("cx", (c1, t)),
                ("tdg", (t,)),
                ("cx", (c0, t)),
                ("t", (t,)),
                ("cx", (c1, t)),
                ("tdg", (t,)),
                ("cx", (c0, t)),
                ("t", (c1,)),
                ("t", (t,)),
                ("cx", (c0, c1)),
                ("h", (t,)),
                ("t", (c0,)),
                ("tdg", (c1,)),
                ("cx", (c0, c1)),
            )
            for g, qs in seq:
                out.append(Operation(name=g, qubits=qs))
            return

        if len(op.qubits) == 3 and name == "cswap":
            c, a, b = op.qubits
            out.append(Operation(name="cx", qubits=(b, a)))
            self._expand_op(Operation(name="ccx", qubits=(c, a, b)), out, error_acc)
            out.append(Operation(name="cx", qubits=(b, a)))
            return

        if len(op.qubits) >= 3 and name == "unitary" and op.matrix is not None:
            from .gate_synthesis import qsd_decompose

            sub = qsd_decompose(np.asarray(op.matrix, dtype=np.complex128), qubits=op.qubits)
            for sub_op in sub.operations:
                self._expand_op(sub_op, out, error_acc)
            return

        raise ValidationError(
            f"Unsupported {len(op.qubits)}Q operation {name!r} in CliffordTCompiler."
        )

    def compile(self, circuit: Circuit) -> CliffordTReport:
        """Compile an OpenQML Circuit into discrete fault-tolerant Clifford+T gates."""
        if not isinstance(circuit, Circuit):
            raise ValidationError(f"Expected Circuit instance; got {type(circuit).__name__}.")
        if circuit.parameters:
            raise ValidationError(
                f"Circuit contains unbound parameters: {sorted(circuit.parameters)}."
            )

        error_acc = [0.0]
        raw_ops: list[Operation] = []
        for op in circuit.operations:
            self._expand_op(op, raw_ops, error_acc)

        final_ops = _optimize_circuit_ops(raw_ops) if self.optimize else raw_ops
        compiled = Circuit(
            circuit.num_qubits,
            final_ops,
            num_clbits=circuit.num_clbits,
            global_phase=circuit.global_phase,
        )

        t_count, t_depth, clifford_count, gate_counts = _compute_metrics(
            circuit.num_qubits, compiled.operations
        )

        if circuit.num_qubits <= 6:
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
