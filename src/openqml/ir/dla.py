"""Dynamical Lie Algebra (DLA) diagnostics, barren-plateau bounds, and g-sim."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import real

_PAULI_TO_XZ = {
    "I": (0, 0),
    "X": (1, 0),
    "Y": (1, 1),
    "Z": (0, 1),
}
_XZ_TO_PAULI = {(0, 0): "I", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}

# Product table P_a * P_b = phase * P_c where phase in {1, -1, 1j, -1j}
_SINGLE_MUL = {
    ("I", "I"): (1.0, "I"),
    ("I", "X"): (1.0, "X"),
    ("I", "Y"): (1.0, "Y"),
    ("I", "Z"): (1.0, "Z"),
    ("X", "I"): (1.0, "X"),
    ("X", "X"): (1.0, "I"),
    ("X", "Y"): (1.0j, "Z"),
    ("X", "Z"): (-1.0j, "Y"),
    ("Y", "I"): (1.0, "Y"),
    ("Y", "X"): (-1.0j, "Z"),
    ("Y", "Y"): (1.0, "I"),
    ("Y", "Z"): (1.0j, "X"),
    ("Z", "I"): (1.0, "Z"),
    ("Z", "X"): (1.0j, "Y"),
    ("Z", "Y"): (-1.0j, "X"),
    ("Z", "Z"): (1.0, "I"),
}

_MAX_DENSE_BASIS_ENTRIES = 16_000_000


def _pauli_key(label: str) -> tuple[int, int]:
    """Pack a Pauli string into symplectic (x_mask, z_mask) integers."""
    x_mask = 0
    z_mask = 0
    bit = 1
    for ch in label:
        if ch == "X":
            x_mask |= bit
        elif ch == "Z":
            z_mask |= bit
        elif ch == "Y":
            x_mask |= bit
            z_mask |= bit
        elif ch != "I":
            raise KeyError(ch)
        bit <<= 1
    return x_mask, z_mask


def _key_to_label(key: tuple[int, int], num_qubits: int) -> str:
    x_mask, z_mask = key
    chars = ["I"] * num_qubits
    for i in range(num_qubits):
        x = (x_mask >> i) & 1
        z = (z_mask >> i) & 1
        if x:
            chars[i] = "Y" if z else "X"
        elif z:
            chars[i] = "Z"
    return "".join(chars)


def _pauli_mul(
    key_a: tuple[int, int], key_b: tuple[int, int], num_qubits: int
) -> tuple[complex, tuple[int, int]]:
    """Return (phase, key_c) such that P_a P_b = phase * P_c."""
    del num_qubits
    xa, za = key_a
    xb, zb = key_b
    xc, zc = xa ^ xb, za ^ zb
    exp = (
        (xa & za).bit_count()
        + (xb & zb).bit_count()
        + 2 * (za & xb).bit_count()
        - (xc & zc).bit_count()
    ) & 3
    return (1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j)[exp], (xc, zc)


def _pauli_commutes(key_a: tuple[int, int], key_b: tuple[int, int]) -> bool:
    xa, za = key_a
    xb, zb = key_b
    symp = (xa & zb) ^ (za & xb)
    return (symp.bit_count() & 1) == 0


def _symp_parity_u64(arr: np.ndarray, num_qubits: int) -> np.ndarray:
    """Vectorized popcount(arr) & 1 for uint64 arrays over num_qubits <= 64."""
    p = arr
    if num_qubits > 32:
        p = p ^ (p >> np.uint64(32))
    if num_qubits > 16:
        p = p ^ (p >> np.uint64(16))
    if num_qubits > 8:
        p = p ^ (p >> np.uint64(8))
    if num_qubits > 4:
        p = p ^ (p >> np.uint64(4))
    if num_qubits > 2:
        p = p ^ (p >> np.uint64(2))
    if num_qubits > 1:
        p = p ^ (p >> np.uint64(1))
    return (p & np.uint64(1)).astype(np.bool_)


def _popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Overflow-free SWAR vectorized popcount for uint64 arrays."""
    x = arr - ((arr >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    x = x + (x >> np.uint64(8))
    x = x + (x >> np.uint64(16))
    x = x + (x >> np.uint64(32))
    return (x & np.uint64(0x7F)).astype(np.int64)


def _bit_reverse(val: int, num_bits: int) -> int:
    """Reverse the lowest num_bits bits of val (qubit 0 <-> MSB)."""
    out = 0
    for _ in range(num_bits):
        out = (out << 1) | (val & 1)
        val >>= 1
    return out


def _fwht_inplace(vec: np.ndarray) -> np.ndarray:
    """Unnormalized Fast Walsh-Hadamard Transform along a 1D power-of-two array."""
    n = vec.shape[0]
    if n <= 1:
        return vec
    out = vec.copy()
    h = 1
    while h < n:
        view = out.reshape(-1, 2, h)
        a = view[:, 0, :].copy()
        b = view[:, 1, :]
        view[:, 0, :] = a + b
        view[:, 1, :] = a - b
        h <<= 1
    return out


def _real_commutator(
    op_a: dict[tuple[int, int], float],
    op_b: dict[tuple[int, int], float],
    num_qubits: int,
    tol: float,
) -> dict[tuple[int, int], float]:
    """Compute -i [H_a, H_b] in real Pauli coordinates.

    For Hermitian H_a, H_b represented as real combinations of Pauli strings,
    [i H_a, i H_b] = i * (-i [H_a, H_b]), so the real Pauli coordinates of
    the Lie bracket are given by -i [H_a, H_b].
    """
    del num_qubits
    out: dict[tuple[int, int], float] = {}
    out_get = out.get
    for (xa, za), ca in op_a.items():
        if abs(ca) <= tol:
            continue
        ya = (xa & za).bit_count()
        ca2 = 2.0 * ca
        for (xb, zb), cb in op_b.items():
            if abs(cb) <= tol:
                continue
            if (((xa & zb) ^ (za & xb)).bit_count() & 1) == 0:
                continue
            xc = xa ^ xb
            zc = za ^ zb
            # Anticommuting Paulis always have phase in {+i, -i} (exp in {1, 3}).
            # -i [P_a, P_b] = -2j * phase * P_c = (+2 if exp == 1 else -2) * P_c.
            exp = (
                ya + (xb & zb).bit_count() + 2 * (za & xb).bit_count() - (xc & zc).bit_count()
            ) & 3
            coeff = ca2 * cb if exp == 1 else -ca2 * cb
            if abs(coeff) > tol:
                kc = (xc, zc)
                out[kc] = out_get(kc, 0.0) + coeff
    if not out:
        return out
    return {k: v for k, v in out.items() if abs(v) > tol}


def _sparse_dot(a: dict[tuple[int, int], float], b: dict[tuple[int, int], float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    total = 0.0
    b_get = b.get
    for k, v in a.items():
        bv = b_get(k)
        if bv is not None:
            total += v * bv
    return total


def _sparse_norm(a: dict[tuple[int, int], float]) -> float:
    return float(np.sqrt(sum(v * v for v in a.values())))


def _mgs_project(
    vec: dict[tuple[int, int], float],
    basis: Sequence[dict[tuple[int, int], float]],
    tol: float,
) -> dict[tuple[int, int], float] | None:
    """Two-pass Modified Gram-Schmidt in sparse real Pauli coordinates."""
    if not vec:
        return None
    work = dict(vec)
    init_norm = _sparse_norm(work)
    if init_norm <= tol:
        return None
    prune = tol * 1e-3
    for _ in range(2):
        for b in basis:
            proj = _sparse_dot(work, b)
            if abs(proj) > 0.0:
                for k, bv in b.items():
                    nv = work.get(k, 0.0) - proj * bv
                    if abs(nv) <= prune:
                        work.pop(k, None)
                    else:
                        work[k] = nv
    norm = _sparse_norm(work)
    if norm <= tol * max(1.0, init_norm):
        return None
    inv = 1.0 / norm
    return {k: v * inv for k, v in work.items() if abs(v * inv) > prune}


def _to_sparse_pauli(
    item: PauliString | Hamiltonian | str, num_qubits: int, tol: float
) -> dict[tuple[int, int], float]:
    if isinstance(item, str):
        item = PauliString(item)
    if isinstance(item, PauliString):
        if len(item.paulis) != num_qubits:
            raise ValidationError(
                f"Expected PauliString of length {num_qubits}, got {len(item.paulis)}."
            )
        if abs(np.imag(item.coefficient)) > tol:
            raise ValidationError("DLA generators must be Hermitian (real Pauli coefficients).")
        key = _pauli_key(item.paulis)
        if key == (0, 0):
            return {}
        val = float(np.real(item.coefficient))
        return {key: val} if abs(val) > tol else {}
    if isinstance(item, Hamiltonian):
        out: dict[tuple[int, int], float] = {}
        for term in item.terms:
            if len(term.paulis) != num_qubits:
                raise ValidationError(
                    f"Expected Hamiltonian term of length {num_qubits}, got {len(term.paulis)}."
                )
            if abs(np.imag(term.coefficient)) > tol:
                raise ValidationError("DLA generators must be Hermitian.")
            key = _pauli_key(term.paulis)
            if key == (0, 0):
                continue
            out[key] = out.get(key, 0.0) + float(np.real(term.coefficient))
        return {k: v for k, v in out.items() if abs(v) > tol}
    raise ValidationError(f"Unsupported generator type: {type(item).__name__}.")


def _decompose_hermitian_to_paulis(
    mat: np.ndarray, prefix: str, out: list[tuple[str, float]], tol: float
) -> None:
    """Recursively expand a 2^k x 2^k Hermitian matrix into (pauli_label, real_coeff) pairs."""
    dim = mat.shape[0]
    if dim == 1:
        coeff = float(np.real(mat[0, 0]))
        if abs(coeff) > tol:
            out.append((prefix, coeff))
        return
    half = dim // 2
    a = mat[:half, :half]
    b = mat[:half, half:]
    c = mat[half:, :half]
    d = mat[half:, half:]
    blocks = (
        ("I", 0.5 * (a + d)),
        ("Z", 0.5 * (a - d)),
        ("X", 0.5 * (b + c)),
        ("Y", 0.5j * (b - c)),
    )
    for label, blk in blocks:
        if float(np.max(np.abs(blk))) > tol:
            _decompose_hermitian_to_paulis(blk, prefix + label, out, tol)


def _unitary_pauli_terms(
    matrix: object, qubits: Sequence[int], num_qubits: int, tol: float = 1e-12
) -> list[tuple[str, float]]:
    """Compute the traceless Hermitian generator H = 1j * logm(U) in the Pauli basis."""
    if matrix is None:
        raise ValidationError("Unitary operation is missing its matrix.")
    k = len(qubits)
    d_u = 1 << k
    u = np.asarray(matrix, dtype=np.complex128)
    if u.shape != (d_u, d_u) or not np.all(np.isfinite(u)):
        raise ValidationError(f"Unitary matrix must be finite with shape ({d_u}, {d_u}).")
    if not np.allclose(u @ u.conj().T, np.eye(d_u, dtype=np.complex128), atol=1e-6):
        raise ValidationError("Unitary gate matrix must satisfy U U^dag = I.")
    evals, evecs = np.linalg.eig(u)
    phi = np.angle(evals)
    phi = np.where(np.isclose(phi, -np.pi, atol=1e-12), np.pi, phi)
    # U = V diag(exp(i phi)) V^{-1} -> H = 1j * logm(U) = -V diag(phi) V^{-1}
    h_mat = np.linalg.solve(evecs.T, (-phi[:, None]) * evecs.T).T
    h_mat = 0.5 * (h_mat + h_mat.conj().T)
    h_mat = h_mat - (np.trace(h_mat) / d_u) * np.eye(d_u, dtype=np.complex128)
    local_terms: list[tuple[str, float]] = []
    _decompose_hermitian_to_paulis(h_mat, "", local_terms, tol)
    all_id = "I" * k
    full_terms: list[tuple[str, float]] = []
    for local_label, coeff in local_terms:
        if local_label == all_id:
            continue
        chars = ["I"] * num_qubits
        for q_idx, ch in zip(qubits, local_label, strict=True):
            chars[q_idx] = ch
        full_terms.append(("".join(chars), coeff))
    return full_terms


def extract_circuit_generators(circuit: Circuit) -> list[Hamiltonian]:
    """Extract Hermitian Pauli generators from parameterized/unitary gates in a Circuit."""
    if not isinstance(circuit, Circuit):
        raise ValidationError("Expected an OpenQML Circuit.")
    n = circuit.num_qubits
    generators: list[Hamiltonian] = []
    seen: set[tuple[tuple[str, float], ...]] = set()

    def _add(terms: list[tuple[str, float]]) -> None:
        key = tuple(sorted((p, round(c, 12)) for p, c in terms))
        if key not in seen:
            seen.add(key)
            generators.append(Hamiltonian(tuple(PauliString(p, c) for p, c in terms)))

    def _single(axis: str, q: int) -> str:
        chars = ["I"] * n
        chars[q] = axis
        return "".join(chars)

    def _two(a: str, qa: int, b: str, qb: int) -> str:
        chars = ["I"] * n
        chars[qa] = a
        chars[qb] = b
        return "".join(chars)

    def _three(a: str, qa: int, b: str, qb: int, c: str, qc: int) -> str:
        chars = ["I"] * n
        chars[qa] = a
        chars[qb] = b
        chars[qc] = c
        return "".join(chars)

    for op in circuit.operations:
        name = op.name
        if name in {"rx", "x", "sx", "sxdg"}:
            _add([(_single("X", op.qubits[0]), 1.0)])
        elif name in {"ry", "y"}:
            _add([(_single("Y", op.qubits[0]), 1.0)])
        elif name in {"rz", "z", "p", "s", "sdg", "t", "tdg"}:
            _add([(_single("Z", op.qubits[0]), 1.0)])
        elif name == "h":
            _add(
                [
                    (_single("X", op.qubits[0]), 1.0 / np.sqrt(2.0)),
                    (_single("Z", op.qubits[0]), 1.0 / np.sqrt(2.0)),
                ]
            )
        elif name == "rxx":
            _add([(_two("X", op.qubits[0], "X", op.qubits[1]), 1.0)])
        elif name == "ryy":
            _add([(_two("Y", op.qubits[0], "Y", op.qubits[1]), 1.0)])
        elif name == "rzz":
            _add([(_two("Z", op.qubits[0], "Z", op.qubits[1]), 1.0)])
        elif name == "cx":
            c, t = op.qubits
            _add([(_single("Z", c), -0.5), (_single("X", t), -0.5), (_two("Z", c, "X", t), 0.5)])
        elif name == "cy":
            c, t = op.qubits
            _add([(_single("Z", c), -0.5), (_single("Y", t), -0.5), (_two("Z", c, "Y", t), 0.5)])
        elif name == "cz":
            c, t = op.qubits
            _add([(_single("Z", c), -0.5), (_single("Z", t), -0.5), (_two("Z", c, "Z", t), 0.5)])
        elif name == "swap":
            a, b = op.qubits
            _add(
                [
                    (_two("X", a, "X", b), 0.5),
                    (_two("Y", a, "Y", b), 0.5),
                    (_two("Z", a, "Z", b), 0.5),
                ]
            )
        elif name == "iswap":
            a, b = op.qubits
            _add([(_two("X", a, "X", b), 0.5), (_two("Y", a, "Y", b), 0.5)])
        elif name == "crx":
            c, t = op.qubits
            _add([(_single("X", t), 0.5), (_two("Z", c, "X", t), -0.5)])
        elif name == "cry":
            c, t = op.qubits
            _add([(_single("Y", t), 0.5), (_two("Z", c, "Y", t), -0.5)])
        elif name == "crz":
            c, t = op.qubits
            _add([(_single("Z", t), 0.5), (_two("Z", c, "Z", t), -0.5)])
        elif name == "cp":
            c, t = op.qubits
            _add([(_single("Z", c), -0.25), (_single("Z", t), -0.25), (_two("Z", c, "Z", t), 0.25)])
        elif name == "ch":
            c, t = op.qubits
            inv_s = 0.5 / np.sqrt(2.0)
            _add(
                [
                    (_single("Z", c), -0.5),
                    (_single("X", t), -inv_s),
                    (_single("Z", t), -inv_s),
                    (_two("Z", c, "X", t), inv_s),
                    (_two("Z", c, "Z", t), inv_s),
                ]
            )
        elif name == "ccx":
            a, b, t = op.qubits
            _add(
                [
                    (_single("Z", a), -0.125),
                    (_single("Z", b), -0.125),
                    (_single("X", t), -0.125),
                    (_two("Z", a, "Z", b), 0.125),
                    (_two("Z", a, "X", t), 0.125),
                    (_two("Z", b, "X", t), 0.125),
                    (_three("Z", a, "Z", b, "X", t), -0.125),
                ]
            )
        elif name == "cswap":
            c, a, b = op.qubits
            _add(
                [
                    (_single("Z", c), -0.125),
                    (_two("X", a, "X", b), -0.125),
                    (_two("Y", a, "Y", b), -0.125),
                    (_two("Z", a, "Z", b), -0.125),
                    (_three("Z", c, "X", a, "X", b), 0.125),
                    (_three("Z", c, "Y", a, "Y", b), 0.125),
                    (_three("Z", c, "Z", a, "Z", b), 0.125),
                ]
            )
        elif name == "u":
            q = op.qubits[0]
            _add([(_single("Z", q), 1.0)])
            _add([(_single("Y", q), 1.0)])
        elif name == "unitary":
            terms = _unitary_pauli_terms(op.matrix, op.qubits, n)
            if terms:
                _add(terms)
        elif name in {"barrier", "id", "global_phase"}:
            continue
        else:
            raise ValidationError(
                f"Unsupported operation {name!r} for Dynamical Lie Algebra generator extraction."
            )
    return generators


def _build_basis_cache(
    sparse_basis: Sequence[dict[tuple[int, int], float]], num_qubits: int
) -> dict[str, Any]:
    """Build compact vectorized lookup structures for a DLA basis."""
    dim = len(sparse_basis)
    is_monomial = dim > 0 and all(len(b) == 1 for b in sparse_basis)
    pauli_to_col: dict[tuple[int, int], int] = {}
    col_to_pauli: list[tuple[int, int]] = []

    if is_monomial:
        mono_map: dict[tuple[int, int], tuple[int, float]] = {}
        bx_list: list[int] = []
        bz_list: list[int] = []
        signs = np.empty(dim, dtype=np.float64)
        for idx, b in enumerate(sparse_basis):
            (k, v) = next(iter(b.items()))
            pauli_to_col[k] = idx
            col_to_pauli.append(k)
            mono_map[k] = (idx, float(v))
            bx_list.append(k[0])
            bz_list.append(k[1])
            signs[idx] = float(v)
        z_diag = np.array(
            [signs[i] if bx_list[i] == 0 else 0.0 for i in range(dim)], dtype=np.float64
        )
        cache: dict[str, Any] = {
            "is_monomial": True,
            "pauli_to_col": pauli_to_col,
            "col_to_pauli": col_to_pauli,
            "mono_map": mono_map,
            "mono_signs": signs,
            "z_diag": z_diag,
            "Q": None,
        }
        if num_qubits <= 64:
            cache["bx_u64"] = np.array(bx_list, dtype=np.uint64)
            cache["bz_u64"] = np.array(bz_list, dtype=np.uint64)
        return cache

    for b in sparse_basis:
        for k in b:
            if k not in pauli_to_col:
                pauli_to_col[k] = len(col_to_pauli)
                col_to_pauli.append(k)
    num_cols = len(col_to_pauli)
    q_mat: np.ndarray | None = None
    if dim > 0 and num_cols > 0 and dim * num_cols <= _MAX_DENSE_BASIS_ENTRIES:
        q_mat = np.zeros((dim, num_cols), dtype=np.float64)
        for idx, b in enumerate(sparse_basis):
            for k, v in b.items():
                q_mat[idx, pauli_to_col[k]] = v
    z_diag = np.array(
        [sum(c for (xm, _), c in b.items() if xm == 0) for b in sparse_basis],
        dtype=np.float64,
    )
    return {
        "is_monomial": False,
        "pauli_to_col": pauli_to_col,
        "col_to_pauli": col_to_pauli,
        "z_diag": z_diag,
        "Q": q_mat,
    }


def _pauli_expectations_from_state(
    col_to_pauli: Sequence[tuple[int, int]],
    num_qubits: int,
    psi: np.ndarray | None = None,
    rho: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Tr(P_c rho) for all unique Pauli strings P_c in O(unique * 2^n) or FWHT."""
    num_cols = len(col_to_pauli)
    out = np.empty(num_cols, dtype=np.float64)
    if num_cols == 0:
        return out
    d = 1 << num_qubits
    idx = np.arange(d, dtype=np.intp)
    idx_u64 = idx.astype(np.uint64)

    # Group unique Pauli strings by x_mask so each x_mask slice is read once.
    by_x: dict[int, list[tuple[int, int, int]]] = {}
    for c, (xm, zm) in enumerate(col_to_pauli):
        by_x.setdefault(xm, []).append((c, zm, (xm & zm).bit_count() & 3))

    for xm, entries in by_x.items():
        x_rev = _bit_reverse(xm, num_qubits)
        if psi is not None:
            if x_rev == 0:
                w = (psi.real * psi.real + psi.imag * psi.imag).astype(np.complex128)
            else:
                w = psi[idx ^ x_rev].conj() * psi
        else:
            assert rho is not None
            if x_rev == 0:
                w = np.diagonal(rho)
            else:
                w = rho[idx, idx ^ x_rev]

        if len(entries) >= num_qubits and d <= (1 << 20):
            # FWHT computes all 2^n z-mask inner products in O(n * 2^n).
            fwht = _fwht_inplace(w)
            for c, zm, y_mod in entries:
                z_rev = _bit_reverse(zm, num_qubits)
                val = fwht[z_rev]
                if y_mod == 0:
                    out[c] = float(val.real)
                elif y_mod == 1:
                    out[c] = float(-val.imag)
                elif y_mod == 2:
                    out[c] = float(-val.real)
                else:
                    out[c] = float(val.imag)
        else:
            for c, zm, y_mod in entries:
                if zm == 0:
                    val = np.sum(w)
                else:
                    z_rev = np.uint64(_bit_reverse(zm, num_qubits))
                    parity = _symp_parity_u64(idx_u64 & z_rev, num_qubits)
                    signs = np.where(parity, -1.0, 1.0)
                    val = np.dot(w, signs)
                if y_mod == 0:
                    out[c] = float(val.real)
                elif y_mod == 1:
                    out[c] = float(-val.imag)
                elif y_mod == 2:
                    out[c] = float(-val.real)
                else:
                    out[c] = float(val.imag)
    return out


@dataclass(frozen=True)
class DLAReport:
    """Dynamical Lie Algebra closure, g-purity, and barren-plateau variance bounds."""

    num_qubits: int
    dim: int
    basis: tuple[Hamiltonian, ...]
    _sparse_basis: tuple[dict[tuple[int, int], float], ...]
    max_possible_dim: int
    is_full_su: bool
    is_polynomial_regime: bool
    killing_form_rank: int | None = None
    _cache: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _get_cache(self) -> dict[str, Any]:
        if not self._cache:
            self._cache.update(_build_basis_cache(self._sparse_basis, self.num_qubits))
        return self._cache

    def _raw_project_sparse(self, sparse_obs: dict[tuple[int, int], float]) -> np.ndarray:
        """Return raw Pauli inner products <B_m, O>_Pauli for m = 0 .. dim-1."""
        if self.dim == 0 or not sparse_obs:
            return np.zeros(self.dim, dtype=np.float64)
        cache = self._get_cache()
        if cache["is_monomial"]:
            mono_map = cache["mono_map"]
            coords = np.zeros(self.dim, dtype=np.float64)
            for k, v in sparse_obs.items():
                hit = mono_map.get(k)
                if hit is not None:
                    idx, sign = hit
                    coords[idx] = sign * v
            return coords
        q_mat = cache["Q"]
        if q_mat is not None:
            pauli_to_col = cache["pauli_to_col"]
            cols: list[int] = []
            vals: list[float] = []
            for k, v in sparse_obs.items():
                c = pauli_to_col.get(k)
                if c is not None:
                    cols.append(c)
                    vals.append(v)
            if not cols:
                return np.zeros(self.dim, dtype=np.float64)
            return q_mat[:, cols] @ np.asarray(vals, dtype=np.float64)
        return np.array([_sparse_dot(b, sparse_obs) for b in self._sparse_basis], dtype=np.float64)

    def project_observable(self, observable: PauliString | Hamiltonian | str) -> np.ndarray:
        """Return coordinates of an observable projected onto the orthonormal DLA basis.

        The Pauli basis {P_k} satisfies Tr(P_j P_k) = 2^n delta_{jk}, so the
        Hilbert-Schmidt orthonormal basis is E_m = B_m / 2^{n/2}. The returned
        vector c_m = Tr(E_m O) = 2^{n/2} <B_m, O>_Pauli satisfies
        ||c||_2^2 = P_g(O) = Tr(Pi_g(O)^2).
        """
        sparse_obs = _to_sparse_pauli(observable, self.num_qubits, tol=1e-12)
        scale = float(2.0 ** (self.num_qubits / 2.0))
        return scale * self._raw_project_sparse(sparse_obs)

    def g_purity(self, observable: PauliString | Hamiltonian | str) -> float:
        """Compute the g-purity P_g(O) = Tr[Pi_g(O)^2] of an observable."""
        coords = self.project_observable(observable)
        return float(np.dot(coords, coords))

    def state_g_purity(self, state: np.ndarray | None = None) -> float:
        """Compute g-purity P_g(rho) for a pure statevector or density matrix.

        Defaults to |0...0><0...0|.
        """
        d = 1 << self.num_qubits
        if state is None:
            if self.dim == 0:
                return 0.0
            z_diag = self._get_cache()["z_diag"]
            return float(np.dot(z_diag, z_diag) / d)
        raw_state = np.asarray(state)
        if raw_state.dtype == np.bool_ or not np.issubdtype(raw_state.dtype, np.number):
            raise ValidationError(
                f"State must contain numeric values; got dtype {raw_state.dtype}."
            )
        arr = np.asarray(raw_state, dtype=np.complex128)
        if not np.all(np.isfinite(arr)):
            raise ValidationError("State must contain only finite values.")
        psi: np.ndarray | None = None
        rho: np.ndarray | None = None
        if arr.ndim == 1:
            if arr.shape[0] != d:
                raise ValidationError(f"Expected statevector of length {d}, got {arr.shape[0]}.")
            norm = float(np.linalg.norm(arr))
            if not np.isfinite(norm) or norm == 0.0 or abs(norm - 1.0) > 1e-6:
                raise ValidationError(
                    f"Statevector must have unit norm (||psi|| = 1); got norm {norm}."
                )
            psi = arr
        elif arr.ndim == 2 and arr.shape == (d, d):
            if not np.allclose(arr, arr.conj().T, atol=1e-6):
                raise ValidationError("Density matrix must be Hermitian.")
            tr = np.trace(arr)
            if abs(tr - 1.0) > 1e-6:
                raise ValidationError(
                    f"Density matrix must have unit trace (Tr(rho) = 1); got {tr}."
                )
            min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (arr + arr.conj().T))))
            if min_eig < -1e-7:
                raise ValidationError(
                    f"Density matrix must be positive semidefinite; min eigenvalue is {min_eig}."
                )
            rho = arr
        else:
            raise ValidationError(f"Expected state of shape ({d},) or ({d}, {d}).")

        if self.dim == 0:
            return 0.0

        cache = self._get_cache()
        pauli_exps = _pauli_expectations_from_state(
            cache["col_to_pauli"], self.num_qubits, psi=psi, rho=rho
        )
        if cache["is_monomial"]:
            basis_exps = cache["mono_signs"] * pauli_exps
        elif cache["Q"] is not None:
            basis_exps = cache["Q"] @ pauli_exps
        else:
            pauli_to_col = cache["pauli_to_col"]
            basis_exps = np.array(
                [
                    sum(c * pauli_exps[pauli_to_col[k]] for k, c in b.items())
                    for b in self._sparse_basis
                ],
                dtype=np.float64,
            )
        return float(np.dot(basis_exps, basis_exps) / d)

    def variance_bound(
        self,
        observable: PauliString | Hamiltonian | str,
        state: np.ndarray | None = None,
    ) -> float:
        """Ragone-Fontana-Larocca (2024/2025) DLA barren-plateau loss variance bound.

        For a simple ideal g forming a 2-design:
            Var_theta[L(theta)] = P_g(rho) * P_g(O) / dim(g).
        """
        p_rho = self.state_g_purity(state)
        p_obs = self.g_purity(observable)
        if self.dim == 0:
            return 0.0
        return float(p_rho * p_obs / self.dim)

    def adjoint_matrix(self, generator: PauliString | Hamiltonian | str) -> np.ndarray:
        """Compute the real skew-symmetric adjoint matrix ad_{iH} on R^{dim(g)}."""
        gen = _to_sparse_pauli(generator, self.num_qubits, tol=1e-12)
        m = self.dim
        ad = np.zeros((m, m), dtype=np.float64)
        if m == 0 or not gen:
            return ad

        cache = self._get_cache()
        if cache["is_monomial"] and len(gen) == 1 and self.num_qubits <= 64:
            (gx_i, gz_i), gc = next(iter(gen.items()))
            gx = np.uint64(gx_i)
            gz = np.uint64(gz_i)
            bx = cache["bx_u64"]
            bz = cache["bz_u64"]
            anti = _symp_parity_u64((gx & bz) ^ (gz & bx), self.num_qubits)
            js = np.nonzero(anti)[0]
            if js.size == 0:
                return ad
            bx_j = bx[js]
            bz_j = bz[js]
            cx = gx ^ bx_j
            cz = gz ^ bz_j
            yg = int((gx_i & gz_i).bit_count())
            exp = (
                yg
                + _popcount_u64(bx_j & bz_j)
                + 2 * _popcount_u64(gz & bx_j)
                - _popcount_u64(cx & cz)
            ) & 3
            vals = np.where(exp == 1, 2.0 * gc, -2.0 * gc)
            mono_map = cache["mono_map"]
            signs = cache["mono_signs"]
            for idx_k, j_val in enumerate(js.tolist()):
                hit = mono_map.get((int(cx[idx_k]), int(cz[idx_k])))
                if hit is not None:
                    i_val, i_sign = hit
                    ad[i_val, j_val] = vals[idx_k] * signs[j_val] * i_sign
            return ad

        q_mat = cache["Q"]
        if q_mat is not None:
            pauli_to_col = cache["pauli_to_col"]
            for j, bj in enumerate(self._sparse_basis):
                comm = _real_commutator(gen, bj, self.num_qubits, tol=1e-12)
                if not comm:
                    continue
                cols: list[int] = []
                vals: list[float] = []
                for k, v in comm.items():
                    col = pauli_to_col.get(k)
                    if col is not None:
                        cols.append(col)
                        vals.append(v)
                if cols:
                    ad[:, j] = q_mat[:, cols] @ np.asarray(vals, dtype=np.float64)
            return ad

        if cache["is_monomial"]:
            mono_map = cache["mono_map"]
            for j, bj in enumerate(self._sparse_basis):
                comm = _real_commutator(gen, bj, self.num_qubits, tol=1e-12)
                if not comm:
                    continue
                for k, v in comm.items():
                    hit = mono_map.get(k)
                    if hit is not None:
                        i_val, i_sign = hit
                        ad[i_val, j] = i_sign * v
            return ad

        for j, bj in enumerate(self._sparse_basis):
            comm = _real_commutator(gen, bj, self.num_qubits, tol=1e-12)
            if not comm:
                continue
            for i, bi in enumerate(self._sparse_basis):
                ad[i, j] = _sparse_dot(bi, comm)
        return ad


def _pauli_matrix(key: tuple[int, int], num_qubits: int) -> np.ndarray:
    mats = {
        "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    label = _key_to_label(key, num_qubits)
    out = mats[label[0]]
    for ch in label[1:]:
        out = np.kron(out, mats[ch])
    return out


def _closure_pauli_monomial(
    seed_keys: list[tuple[int, int]],
    num_qubits: int,
    max_dim: int,
) -> list[dict[tuple[int, int], float]]:
    """Exact O(1)-lookup BFS Lie closure for single-Pauli generators."""
    basis_keys: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for k in seed_keys:
        if k not in seen:
            if len(basis_keys) >= max_dim:
                raise ResourceError(f"DLA dimension exceeded max_dim={max_dim}.")
            seen.add(k)
            basis_keys.append(k)

    if not basis_keys:
        return []

    if num_qubits <= 64:
        sx = np.array([k[0] for k in basis_keys], dtype=np.uint64)
        sz = np.array([k[1] for k in basis_keys], dtype=np.uint64)
        fx = sx.copy()
        fz = sz.copy()
        use_u64_pack = num_qubits <= 32
        if use_u64_pack:
            shift = np.uint64(num_qubits)
            mask = (1 << num_qubits) - 1
            seen_packed: set[int] = {(k[0] << num_qubits) | k[1] for k in basis_keys}
        while fx.size > 0:
            symp = (fx[:, None] & sz[None, :]) ^ (fz[:, None] & sx[None, :])
            anti = _symp_parity_u64(symp, num_qubits)
            fi, si = np.nonzero(anti)
            if fi.size == 0:
                break
            nx = fx[fi] ^ sx[si]
            nz = fz[fi] ^ sz[si]
            next_x: list[int] = []
            next_z: list[int] = []
            if use_u64_pack:
                packed = np.unique((nx << shift) | nz)
                for pk in packed.tolist():
                    if pk not in seen_packed:
                        if len(basis_keys) >= max_dim:
                            raise ResourceError(
                                f"DLA dimension exceeded max_dim={max_dim} during Lie closure."
                            )
                        seen_packed.add(pk)
                        kx = pk >> num_qubits
                        kz = pk & mask
                        basis_keys.append((kx, kz))
                        next_x.append(kx)
                        next_z.append(kz)
            else:
                for kx, kz in zip(nx.tolist(), nz.tolist(), strict=False):
                    key = (kx, kz)
                    if key not in seen:
                        if len(basis_keys) >= max_dim:
                            raise ResourceError(
                                f"DLA dimension exceeded max_dim={max_dim} during Lie closure."
                            )
                        seen.add(key)
                        basis_keys.append(key)
                        next_x.append(kx)
                        next_z.append(kz)
            if not next_x:
                break
            fx = np.array(next_x, dtype=np.uint64)
            fz = np.array(next_z, dtype=np.uint64)
    else:
        unique_seeds = list(basis_keys)
        frontier_start = 0
        while frontier_start < len(basis_keys):
            frontier_end = len(basis_keys)
            for idx in range(frontier_start, frontier_end):
                xb, zb = basis_keys[idx]
                for xa, za in unique_seeds:
                    if (((xa & zb) ^ (za & xb)).bit_count() & 1) == 0:
                        continue
                    kc = (xa ^ xb, za ^ zb)
                    if kc not in seen:
                        if len(basis_keys) >= max_dim:
                            raise ResourceError(
                                f"DLA dimension exceeded max_dim={max_dim} during Lie closure."
                            )
                        seen.add(kc)
                        basis_keys.append(kc)
            frontier_start = frontier_end

    return [{k: 1.0} for k in basis_keys]


def _pack_op_u64(
    op: dict[tuple[int, int], float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack a sparse Pauli dict into (x_u64, z_u64, y_pop_i64, c2_f64) arrays."""
    keys = list(op.keys())
    vals = list(op.values())
    x = np.array([k[0] for k in keys], dtype=np.uint64)
    z = np.array([k[1] for k in keys], dtype=np.uint64)
    y = _popcount_u64(x & z)
    c2 = 2.0 * np.array(vals, dtype=np.float64)
    return x, z, y, c2


def _commutator_u64(
    a_packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    b_packed: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    num_qubits: int,
    tol: float,
) -> dict[tuple[int, int], float]:
    """Vectorized uint64 commutator -i[H_a, H_b] for num_qubits <= 64."""
    xa, za, ya, ca2 = a_packed
    xb, zb, yb, cb2 = b_packed
    symp = (xa[:, None] & zb[None, :]) ^ (za[:, None] & xb[None, :])
    anti = _symp_parity_u64(symp, num_qubits)
    ai, bi = np.nonzero(anti)
    if ai.size == 0:
        return {}
    xa_i = xa[ai]
    za_i = za[ai]
    xb_i = xb[bi]
    zb_i = zb[bi]
    cx = xa_i ^ xb_i
    cz = za_i ^ zb_i
    exp = (ya[ai] + yb[bi] + 2 * _popcount_u64(za_i & xb_i) - _popcount_u64(cx & cz)) & 3
    # ca2 already has factor 2.0; cb2 has factor 2.0 -> divide by 2.0
    prod = (0.5 * ca2[ai]) * cb2[bi]
    vals = np.where(exp == 1, prod, -prod)
    if num_qubits <= 32:
        shift = np.uint64(num_qubits)
        mask = (1 << num_qubits) - 1
        packed = (cx << shift) | cz
        uniq, inv = np.unique(packed, return_inverse=True)
        sums = np.bincount(inv, weights=vals, minlength=uniq.size)
        nz = np.nonzero(np.abs(sums) > tol)[0]
        if nz.size == 0:
            return {}
        out: dict[tuple[int, int], float] = {}
        for idx in nz.tolist():
            pk = int(uniq[idx])
            out[(pk >> num_qubits, pk & mask)] = float(sums[idx])
        return out
    out_gen: dict[tuple[int, int], float] = {}
    for kx, kz, v in zip(cx.tolist(), cz.tolist(), vals.tolist(), strict=False):
        k = (kx, kz)
        out_gen[k] = out_gen.get(k, 0.0) + v
    return {k: v for k, v in out_gen.items() if abs(v) > tol}


def _closure_general(
    raw_sparse: list[dict[tuple[int, int], float]],
    num_qubits: int,
    max_dim: int,
    tol: float,
) -> tuple[list[dict[tuple[int, int], float]], dict[str, Any] | None]:
    """Hybrid inverted-index sparse MGS + BLAS dgemv CGS2 Lie closure."""
    prune = tol * 1e-3
    basis: list[dict[tuple[int, int], float]] = []
    seed_ops: list[dict[tuple[int, int], float]] = []
    use_u64 = num_qubits <= 64
    seed_packed: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    basis_packed: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = []

    key_to_rows: dict[tuple[int, int], list[int]] = {}
    ktr_get = key_to_rows.get
    pauli_to_col: dict[tuple[int, int], int] = {}
    col_to_pauli: list[tuple[int, int]] = []
    row_cap = min(max_dim, 64)
    col_cap = 64
    q_mat = np.zeros((row_cap, col_cap), dtype=np.float64)
    dim = 0
    num_cols = 0
    dense_active = True

    def _ensure_cols(keys: Iterable[tuple[int, int]]) -> None:
        nonlocal col_cap, q_mat, num_cols, dense_active
        for k in keys:
            if k not in pauli_to_col:
                pauli_to_col[k] = num_cols
                col_to_pauli.append(k)
                num_cols += 1
        if dense_active and num_cols > col_cap:
            new_cap = col_cap
            while new_cap < num_cols:
                new_cap <<= 1
            if row_cap * new_cap > _MAX_DENSE_BASIS_ENTRIES:
                dense_active = False
                return
            grown = np.zeros((row_cap, new_cap), dtype=np.float64)
            grown[:dim, :col_cap] = q_mat[:dim, :col_cap]
            q_mat = grown
            col_cap = new_cap

    def _ensure_row_cap(needed: int) -> None:
        nonlocal row_cap, q_mat, dense_active
        if not dense_active or needed <= row_cap:
            return
        new_cap = row_cap
        while new_cap < needed:
            new_cap = min(max_dim, new_cap << 1)
        if new_cap * col_cap > _MAX_DENSE_BASIS_ENTRIES:
            dense_active = False
            return
        grown = np.zeros((new_cap, col_cap), dtype=np.float64)
        grown[:dim, :num_cols] = q_mat[:dim, :num_cols]
        q_mat = grown
        row_cap = new_cap

    def _project_vec(vec: dict[tuple[int, int], float]) -> dict[tuple[int, int], float] | None:
        if not vec:
            return None
        init_norm_sq = 0.0
        for v in vec.values():
            init_norm_sq += v * v
        init_norm = float(np.sqrt(init_norm_sq))
        if init_norm <= tol:
            return None

        # Collect overlapping basis rows via inverted index.
        if len(vec) == 1:
            only_k = next(iter(vec))
            rows = ktr_get(only_k)
            if not rows:
                inv = 1.0 / init_norm
                return {only_k: vec[only_k] * inv}
            active_count = len(rows)
            active_rows: Sequence[int] = rows
        else:
            active_set: set[int] = set()
            for k in vec:
                r = ktr_get(k)
                if r is not None:
                    active_set.update(r)
            active_count = len(active_set)
            if active_count == 0:
                inv = 1.0 / init_norm
                return {k: v * inv for k, v in vec.items() if abs(v * inv) > prune}
            active_rows = sorted(active_set)

        # For larger overlap counts, use BLAS dgemv two-pass CGS2 (single-threaded, ~20us).
        if dense_active and active_count > 4 and dim > 0:
            _ensure_cols(vec.keys())
            if dense_active:
                v_arr = np.zeros(num_cols, dtype=np.float64)
                for k, val in vec.items():
                    v_arr[pauli_to_col[k]] = val
                q_view = q_mat[:dim, :num_cols]
                for _ in range(2):
                    proj = q_view @ v_arr
                    v_arr -= proj @ q_view
                norm = float(np.linalg.norm(v_arr))
                if norm <= tol * max(1.0, init_norm):
                    return None
                v_arr *= 1.0 / norm
                nz = np.nonzero(np.abs(v_arr) > prune)[0]
                return {col_to_pauli[int(c)]: float(v_arr[c]) for c in nz.tolist()}

        work = dict(vec)
        for pass_idx in range(2):
            if not work:
                return None
            if pass_idx == 1:
                if len(work) == 1:
                    r1 = ktr_get(next(iter(work)))
                    if not r1:
                        break
                    active_rows = r1
                else:
                    aset2: set[int] = set()
                    for k in work:
                        r = ktr_get(k)
                        if r is not None:
                            aset2.update(r)
                    if not aset2:
                        break
                    active_rows = sorted(aset2)
            for idx in active_rows:
                b = basis[idx]
                proj = _sparse_dot(work, b)
                if proj != 0.0:
                    work_get = work.get
                    for bk, bv in b.items():
                        nv = work_get(bk, 0.0) - proj * bv
                        if abs(nv) <= prune:
                            work.pop(bk, None)
                        else:
                            work[bk] = nv

        if not work:
            return None
        norm_sq = 0.0
        for v in work.values():
            norm_sq += v * v
        norm = float(np.sqrt(norm_sq))
        if norm <= tol * max(1.0, init_norm):
            return None
        inv = 1.0 / norm
        return {k: v * inv for k, v in work.items() if abs(v * inv) > prune}

    def _add(vec: dict[tuple[int, int], float], is_seed: bool) -> None:
        nonlocal dim
        orth = _project_vec(vec)
        if orth is None:
            return
        if dim >= max_dim:
            msg = (
                f"DLA dimension exceeded max_dim={max_dim}."
                if is_seed
                else f"DLA dimension exceeded max_dim={max_dim} during Lie closure."
            )
            raise ResourceError(msg)
        row_idx = dim
        basis.append(orth)
        _ensure_cols(orth.keys())
        _ensure_row_cap(dim + 1)
        if dense_active:
            q_mat[row_idx, :num_cols] = 0.0
            for k, v in orth.items():
                q_mat[row_idx, pauli_to_col[k]] = v
        for k in orth:
            rows = ktr_get(k)
            if rows is None:
                key_to_rows[k] = [row_idx]
            else:
                rows.append(row_idx)
        packed = _pack_op_u64(orth) if (use_u64 and len(orth) >= 4) else None
        basis_packed.append(packed)
        if is_seed:
            seed_ops.append(orth)
            if use_u64:
                seed_packed.append(_pack_op_u64(orth))
        dim += 1

    for sp in raw_sparse:
        _add(sp, is_seed=True)

    frontier_start = 0
    while frontier_start < dim:
        frontier_end = dim
        for idx in range(frontier_start, frontier_end):
            b_cur = basis[idx]
            bp = basis_packed[idx]
            b_len = len(b_cur)
            for s_idx, gen in enumerate(seed_ops):
                if use_u64 and bp is not None and len(gen) * b_len >= 48:
                    comm = _commutator_u64(seed_packed[s_idx], bp, num_qubits, tol)
                else:
                    comm = _real_commutator(gen, b_cur, num_qubits, tol)
                if comm:
                    _add(comm, is_seed=False)
        frontier_start = frontier_end

    cache: dict[str, Any] | None = None
    if dense_active and dim > 0:
        q_final = np.ascontiguousarray(q_mat[:dim, :num_cols])
        z_diag = np.array(
            [sum(c for (xm, _), c in b.items() if xm == 0) for b in basis],
            dtype=np.float64,
        )
        cache = {
            "is_monomial": False,
            "pauli_to_col": pauli_to_col,
            "col_to_pauli": col_to_pauli,
            "z_diag": z_diag,
            "Q": q_final,
        }
    return basis, cache


def _compute_killing_rank_fast(
    basis: Sequence[dict[tuple[int, int], float]],
    cache: dict[str, Any],
    num_qubits: int,
    tol: float,
) -> int:
    """Compute the rank of the Killing form K_{ab} = Tr(ad_a ad_b) via BLAS."""
    dim = len(basis)
    ad = np.zeros((dim, dim, dim), dtype=np.float64)

    if cache["is_monomial"] and num_qubits <= 64:
        bx = cache["bx_u64"]
        bz = cache["bz_u64"]
        mono_map = cache["mono_map"]
        signs = cache["mono_signs"]
        symp = (bx[:, None] & bz[None, :]) ^ (bz[:, None] & bx[None, :])
        anti = _symp_parity_u64(symp, num_qubits)
        # Upper triangle m < j only (antisymmetry fills j, m)
        m_idx, j_idx = np.nonzero(np.triu(anti, k=1))
        if m_idx.size > 0:
            xm, zm = bx[m_idx], bz[m_idx]
            xj, zj = bx[j_idx], bz[j_idx]
            xc, zc = xm ^ xj, zm ^ zj
            exp = (
                _popcount_u64(xm & zm)
                + _popcount_u64(xj & zj)
                + 2 * _popcount_u64(zm & xj)
                - _popcount_u64(xc & zc)
            ) & 3
            vals = np.where(exp == 1, 2.0, -2.0) * signs[m_idx] * signs[j_idx]
            for k_idx in range(m_idx.size):
                m_val = int(m_idx[k_idx])
                j_val = int(j_idx[k_idx])
                hit = mono_map.get((int(xc[k_idx]), int(zc[k_idx])))
                if hit is not None:
                    i_val, i_sign = hit
                    v = float(vals[k_idx]) * i_sign
                    ad[m_val, i_val, j_val] = v
                    ad[j_val, i_val, m_val] = -v
    elif cache["Q"] is not None:
        q_mat = cache["Q"]
        pauli_to_col = cache["pauli_to_col"]
        num_cols = q_mat.shape[1]
        pair_m: list[int] = []
        pair_j: list[int] = []
        comms: list[dict[tuple[int, int], float]] = []
        for m in range(dim):
            bm = basis[m]
            for j in range(m + 1, dim):
                comm = _real_commutator(bm, basis[j], num_qubits, tol)
                if comm:
                    pair_m.append(m)
                    pair_j.append(j)
                    comms.append(comm)
        if comms:
            c_mat = np.zeros((num_cols, len(comms)), dtype=np.float64)
            for p_idx, comm in enumerate(comms):
                for k, v in comm.items():
                    col = pauli_to_col.get(k)
                    if col is not None:
                        c_mat[col, p_idx] = v
            proj = q_mat @ c_mat
            for p_idx, (m_val, j_val) in enumerate(zip(pair_m, pair_j, strict=True)):
                col_vec = proj[:, p_idx]
                ad[m_val, :, j_val] = col_vec
                ad[j_val, :, m_val] = -col_vec
    else:
        for m in range(dim):
            bm = basis[m]
            for j in range(m + 1, dim):
                comm = _real_commutator(bm, basis[j], num_qubits, tol)
                if not comm:
                    continue
                for i in range(dim):
                    v = _sparse_dot(basis[i], comm)
                    ad[m, i, j] = v
                    ad[j, i, m] = -v

    ad_flat = ad.reshape(dim, dim * dim)
    ad_t_flat = np.swapaxes(ad, 1, 2).reshape(dim, dim * dim)
    killing = ad_flat @ ad_t_flat.T
    svals = np.linalg.svd(killing, compute_uv=False)
    return int(np.sum(svals > tol * max(1.0, float(svals[0]))))


def compute_dla(
    source: Circuit | Sequence[PauliString | Hamiltonian | str],
    *,
    num_qubits: int | None = None,
    max_dim: int = 4096,
    tol: float = 1e-10,
    compute_killing_rank: bool = False,
) -> DLAReport:
    """Compute the exact Dynamical Lie Algebra closure g = <iG>_Lie.

    Uses symplectic F_2 Pauli commutators and two-pass orthogonalization in
    float64. Raises ResourceError if dim(g) exceeds max_dim.
    """
    max_dim = integer(max_dim, "max_dim", 1)
    tol = real(tol)
    if tol <= 0.0:
        raise ValidationError("tol must be strictly positive.")
    if isinstance(source, Circuit):
        n = source.num_qubits
        raw_gens: Iterable[PauliString | Hamiltonian | str] = extract_circuit_generators(source)
    elif isinstance(source, (str, bytes, bytearray)):
        raise ValidationError(
            "source must be a Circuit or a sequence of generators, not a string/bytes."
        )
    else:
        gen_list = list(source)
        if not gen_list:
            if num_qubits is None:
                raise ValidationError("num_qubits is required when generator list is empty.")
            n = integer(num_qubits, "num_qubits", 1)
            raw_gens = []
        else:
            if num_qubits is None:
                first = gen_list[0]
                if isinstance(first, str):
                    n = len(first)
                elif isinstance(first, PauliString):
                    n = len(first.paulis)
                elif isinstance(first, Hamiltonian) and first.terms:
                    n = len(first.terms[0].paulis)
                else:
                    raise ValidationError("Could not infer num_qubits from generators.")
            else:
                n = integer(num_qubits, "num_qubits", 1)
            raw_gens = gen_list

    if n < 1:
        raise ValidationError("num_qubits must be at least 1.")

    raw_sparse: list[dict[tuple[int, int], float]] = []
    all_monomial = True
    for g in raw_gens:
        sp = _to_sparse_pauli(g, n, tol)
        if not sp:
            continue
        if len(sp) != 1:
            all_monomial = False
        raw_sparse.append(sp)

    cache: dict[str, Any] | None = None
    if not raw_sparse:
        basis: list[dict[tuple[int, int], float]] = []
    elif all_monomial:
        seed_keys = [next(iter(sp.keys())) for sp in raw_sparse]
        basis = _closure_pauli_monomial(seed_keys, n, max_dim)
    else:
        basis, cache = _closure_general(raw_sparse, n, max_dim, tol)

    ham_basis = tuple(
        Hamiltonian(tuple(PauliString(_key_to_label(k, n), float(v)) for k, v in sorted(b.items())))
        for b in basis
    )
    max_possible = (1 << (2 * n)) - 1
    dim = len(basis)
    is_full_su = dim == max_possible
    # Heuristic threshold: polynomial vs exponential scaling
    is_poly = dim <= max(16, 4 * n * n * n)

    if cache is None:
        cache = _build_basis_cache(basis, n)

    killing_rank: int | None = None
    if compute_killing_rank and dim > 0:
        if dim > 256:
            raise ResourceError("compute_killing_rank is capped at dim <= 256 for memory safety.")
        killing_rank = _compute_killing_rank_fast(basis, cache, n, tol)

    report = DLAReport(
        num_qubits=n,
        dim=dim,
        basis=ham_basis,
        _sparse_basis=tuple(basis),
        max_possible_dim=max_possible,
        is_full_su=is_full_su,
        is_polynomial_regime=is_poly,
        killing_form_rank=killing_rank,
    )
    report._cache.update(cache)
    return report


class GSimPlan:
    """Classical Lie-algebraic (g-sim) simulator for polynomial-DLA circuits.

    Evolves an expectation vector e_j = Tr(rho_0 B_j) under gates exp(-i theta_k H_k)
    via the orthogonal adjoint action exp(2 * theta_k * ad_{i H_k}) in O(dim(g)^2).
    """

    def __init__(
        self,
        generators: Sequence[PauliString | Hamiltonian | str],
        *,
        num_qubits: int | None = None,
        max_dim: int = 1024,
        tol: float = 1e-10,
    ) -> None:
        self.generators = tuple(generators)
        self.report = compute_dla(self.generators, num_qubits=num_qubits, max_dim=max_dim, tol=tol)
        self._ad_matrices = tuple(self.report.adjoint_matrix(g) for g in self.generators)
        cache = self.report._get_cache()
        # Initial expectation vector for |0...0>: e_m = Tr(|0><0| B_m)
        self._init_vec = cache["z_diag"].copy()
        self._eig_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._pauli_steps: dict[int, tuple[str, Any]] = {}

        is_monomial = cache["is_monomial"]
        for gidx, g in enumerate(self.generators):
            sp = _to_sparse_pauli(g, self.report.num_qubits, tol=1e-12)
            if len(sp) == 1:
                coeff = float(next(iter(sp.values())))
                ad_mat = self._ad_matrices[gidx]
                if is_monomial:
                    i_idx, j_idx = np.nonzero(np.triu(ad_mat, k=1))
                    omega = ad_mat[i_idx, j_idx]
                    self._pauli_steps[gidx] = ("givens", (i_idx, j_idx, omega))
                else:
                    self._pauli_steps[gidx] = ("rodrigues", (2.0 * coeff, ad_mat))

    def _expm_skew(self, mat: np.ndarray) -> np.ndarray:
        """Exact matrix exponential of a real skew-symmetric matrix via Hermitian eigh."""
        # A = -i * (i A), where H = i A is Hermitian with real eigenvalues w.
        # exp(A) = U diag(exp(-i w)) U^H, purely real.
        evals, evecs = np.linalg.eigh(1.0j * mat)
        phases = np.exp(-1.0j * evals)
        out = (evecs * phases) @ evecs.conj().T
        return np.real(out)

    def _apply_step(self, gidx: int, angle: float, vec: np.ndarray) -> np.ndarray:
        """Apply exp(-angle * ad_{i H_{gidx}}) to vec."""
        if angle == 0.0 or vec.size == 0:
            return vec
        fast = self._pauli_steps.get(gidx)
        if fast is not None:
            kind, data = fast
            if kind == "givens":
                i_idx, j_idx, omega = data
                if i_idx.size == 0:
                    return vec
                ang = angle * omega
                c = np.cos(ang)
                s = np.sin(ang)
                vi = vec[i_idx]
                vj = vec[j_idx]
                out = vec.copy()
                out[i_idx] = c * vi - s * vj
                out[j_idx] = s * vi + c * vj
                return out
            # Rodrigues formula for single-Pauli generator H = c P: A^3 = -(2c)^2 A.
            omega_s, ad_mat = data
            av = ad_mat @ vec
            a2v = ad_mat @ av
            theta_w = angle * omega_s
            return (
                vec
                - (np.sin(theta_w) / omega_s) * av
                + ((1.0 - np.cos(theta_w)) / (omega_s * omega_s)) * a2v
            )

        cached = self._eig_cache.get(gidx)
        if cached is None:
            evals, evecs = np.linalg.eigh(1.0j * self._ad_matrices[gidx])
            evecs_c = np.ascontiguousarray(evecs)
            evecs_h = np.ascontiguousarray(evecs.conj().T)
            cached = (evals, evecs_c, evecs_h)
            self._eig_cache[gidx] = cached
        evals, evecs_c, evecs_h = cached
        # 1j * (-angle * A) = U diag(-angle * evals) U^H -> phases = exp(+1j * angle * evals)
        phases = np.exp((1.0j * angle) * evals)
        return np.real(evecs_c @ (phases * (evecs_h @ vec)))

    def expectation(
        self,
        angles: Sequence[float],
        observable: PauliString | Hamiltonian | str,
        *,
        gate_indices: Sequence[int] | None = None,
    ) -> float:
        """Evaluate <0| U^dag(angles) O U(angles) |0> in O(len(angles) * dim(g)^2).

        Uses U = prod_k exp(-i * angle_k * H_{idx_k}) applied in order k=0, 1, ...
        Note: for standard rotation gates R_P(theta) = exp(-i (theta/2) P), pass
        angle = theta / 2.
        """
        raw_angles = np.asarray(angles)
        if raw_angles.ndim != 1 or raw_angles.dtype.kind not in "iuf":
            raise ValidationError("angles must be a 1D sequence of finite real numbers.")
        theta = raw_angles.astype(np.float64, copy=False)
        if not np.all(np.isfinite(theta)):
            raise ValidationError("angles must contain only finite real numbers.")
        if gate_indices is None:
            indices = list(range(len(theta)))
        else:
            indices = [integer(idx, "gate index", 0) for idx in gate_indices]
        if len(indices) != len(theta):
            raise ValidationError("angles and gate_indices must have the same length.")
        if any(idx >= len(self._ad_matrices) for idx in indices):
            raise ValidationError("gate_indices contains an out-of-range generator index.")
        # Extract identity offset c_I (invariant under unitary evolution)
        id_coeff = 0.0
        if isinstance(observable, str) and set(observable) == {"I"}:
            id_coeff = 1.0
        elif isinstance(observable, PauliString) and set(observable.paulis) == {"I"}:
            id_coeff = float(np.real(observable.coefficient))
        elif isinstance(observable, Hamiltonian):
            id_coeff = float(
                sum(np.real(t.coefficient) for t in observable.terms if set(t.paulis) == {"I"})
            )
        sparse_obs = _to_sparse_pauli(observable, self.report.num_qubits, tol=1e-12)
        obs_vec = self.report._raw_project_sparse(sparse_obs)
        # Check whether observable lies in the DLA span
        proj_norm_sq = float(np.dot(obs_vec, obs_vec))
        full_norm_sq = float(sum(v * v for v in sparse_obs.values()))
        if abs(full_norm_sq - proj_norm_sq) > 1e-8 * max(1.0, full_norm_sq):
            raise ValidationError(
                "Observable has nonzero component outside the DLA span; g-sim requires O in i*g."
            )
        vec = obs_vec.copy()
        for t, gidx in zip(reversed(theta.tolist()), reversed(indices), strict=False):
            vec = self._apply_step(gidx, float(t), vec)
        return float(id_coeff + np.dot(self._init_vec, vec))


__all__ = [
    "DLAReport",
    "GSimPlan",
    "compute_dla",
    "extract_circuit_generators",
]
