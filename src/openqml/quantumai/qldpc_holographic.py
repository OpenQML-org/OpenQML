"""Bivariate bicycle codes, stabilizer isometries and holographic erasure recovery."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import svdvals

from ..ir.core import integer
from ._state_workspace import budget_bytes, require_bytes


@dataclass(frozen=True, slots=True)
class BBCodeSpec:
    """Bivariate Bicycle (BB) qLDPC CSS code matrices and parameters."""

    h_x: sparse.csr_matrix
    h_z: sparse.csr_matrix
    n_physical: int
    k_logical: int
    check_weight: int
    css_commuting: bool


@dataclass(frozen=True, slots=True)
class RelayBPDecodeResult:
    """Result of Relay-BP + OSD-0 syndrome decoding on a qLDPC code."""

    estimated_error: np.ndarray
    bp_converged: bool
    syndrome_matched: bool
    error_weight: int


@dataclass(frozen=True, slots=True)
class HolographicFLMResult:
    """Entropies across a selected cut of two contracted code tensors."""

    is_perfect_tensor: bool
    rt_product_entropy_bits: float
    flm_bell_entropy_bits: float
    bulk_entropy_contribution: float


def _shift_matrix(size: int) -> sparse.csr_matrix:
    rows = np.arange(size)
    cols = (rows + 1) % size
    return sparse.csr_matrix((np.ones(size, dtype=np.uint8), (rows, cols)), shape=(size, size))


def _poly_matrix(width: int, m: int, terms: Sequence[tuple[int, int]]) -> sparse.csr_matrix:
    sl = _shift_matrix(width)
    sm = _shift_matrix(m)
    x = sparse.kron(sl, sparse.eye(m, dtype=np.uint8, format="csr"), format="csr")
    y = sparse.kron(sparse.eye(width, dtype=np.uint8, format="csr"), sm, format="csr")
    acc = sparse.csr_matrix((width * m, width * m), dtype=np.uint8)
    eye_lm = sparse.eye(width * m, dtype=np.uint8, format="csr")
    for a, b in terms:
        xa = (x ** (a % width)) if (a % width) else eye_lm
        yb = (y ** (b % m)) if (b % m) else eye_lm
        acc = acc + (xa @ yb)
    acc.data %= 2
    acc.eliminate_zeros()
    return acc


def gf2_rank(M: np.ndarray) -> int:
    """Compute exact rank of binary matrix M over GF(2)."""
    A = (np.asarray(M, dtype=np.uint8) & 1).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = np.flatnonzero(A[r:, c])
        if piv.size == 0:
            continue
        p = int(piv[0]) + r
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[:, c] == 1
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def build_bivariate_bicycle_code(
    l: int,  # noqa: E741
    m: int,
    a_terms: Sequence[tuple[int, int]],
    b_terms: Sequence[tuple[int, int]],
) -> BBCodeSpec:
    """Construct a bivariate bicycle CSS code from two caller-supplied polynomials."""
    if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in (l, m)):
        raise ValueError("Both polynomial periods must be positive integers.")
    if not len(a_terms) or not len(b_terms):
        raise ValueError("Both polynomials must have terms.")
    A = _poly_matrix(l, m, a_terms)
    B = _poly_matrix(l, m, b_terms)
    h_x = sparse.hstack([A, B], format="csr")
    h_z = sparse.hstack([B.T.tocsr(), A.T.tocsr()], format="csr")
    comm = (h_x @ h_z.T).toarray() % 2
    css_ok = not bool(np.any(comm))
    k_log = 2 * (h_x.shape[0] - gf2_rank(h_x.toarray()))
    chk_w = int(np.max(np.asarray(h_x.sum(axis=1))))
    return BBCodeSpec(
        h_x=h_x,
        h_z=h_z,
        n_physical=2 * l * m,
        k_logical=int(k_log),
        check_weight=chk_w,
        css_commuting=css_ok,
    )


def _gf2_osd0_solve(H: np.ndarray, syndrome: np.ndarray, posterior_llr: np.ndarray) -> np.ndarray:
    m, n = H.shape
    order = np.argsort(np.abs(posterior_llr))
    H_ord = H[:, order].astype(np.uint8) & 1
    s = syndrome.astype(np.uint8) & 1
    aug = np.hstack([H_ord, s[:, None]])

    piv_cols: list[int] = []
    r = 0
    for c in range(n):
        piv = np.flatnonzero(aug[r:, c])
        if piv.size == 0:
            continue
        p = int(piv[0]) + r
        if p != r:
            aug[[r, p]] = aug[[p, r]]
        mask = aug[:, c] == 1
        mask[r] = False
        aug[mask] ^= aug[r]
        piv_cols.append(c)
        r += 1
        if r == m:
            break

    e_ord = np.zeros(n, dtype=np.uint8)
    for row_idx, col_idx in enumerate(piv_cols):
        e_ord[col_idx] = aug[row_idx, -1]
    e = np.zeros(n, dtype=np.uint8)
    e[order] = e_ord
    return e


def relay_bp_osd0_decode(
    h_csr: sparse.csr_matrix,
    syndrome: np.ndarray,
    *,
    p_err: float,
    max_iter: int = 40,
    alpha: float,
    gamma_range: tuple[float, float],
    seed: int | None = None,
) -> RelayBPDecodeResult:
    """Min-Sum Belief Propagation with Relay-BP disordered memory strengths + OSD-0."""
    if not np.isfinite(p_err) or not (0.0 < p_err < 1.0):
        raise ValueError("p_err must be strictly in (0, 1).")
    rng = np.random.default_rng(seed)
    H = h_csr.toarray().astype(np.uint8) & 1
    syn = np.asarray(syndrome, dtype=np.uint8) & 1
    m, n = H.shape
    s_sign = 1.0 - 2.0 * syn
    ch_llr = np.full(n, np.log((1.0 - p_err) / p_err), dtype=np.float64)
    gamma = rng.uniform(gamma_range[0], gamma_range[1], size=n)

    c_to_v = np.zeros((m, n), dtype=np.float64)
    v_to_c = np.where(H == 1, ch_llr[None, :], 0.0)
    post = ch_llr.copy()

    check_nbrs = [np.flatnonzero(H[c]) for c in range(m)]
    var_nbrs = [np.flatnonzero(H[:, j]) for j in range(n)]

    for _ in range(max_iter):
        for c, nbrs in enumerate(check_nbrs):
            vals = v_to_c[c, nbrs]
            signs = np.where(vals >= 0.0, 1.0, -1.0)
            abs_v = np.abs(vals)
            prod_sign = s_sign[c] * float(np.prod(signs))
            idx_min = int(np.argmin(abs_v))
            min1 = float(abs_v[idx_min])
            min2 = float(np.partition(abs_v, 1)[1]) if nbrs.size > 1 else min1
            mags = np.full_like(abs_v, min1)
            mags[idx_min] = min2
            c_to_v[c, nbrs] = alpha * (prod_sign * signs) * mags

        raw_post = ch_llr + c_to_v.sum(axis=0)
        post = (1.0 - gamma) * post + gamma * raw_post
        e_hat = (post < 0.0).astype(np.uint8)
        if np.array_equal((H @ e_hat) % 2, syn):
            return RelayBPDecodeResult(
                estimated_error=e_hat,
                bp_converged=True,
                syndrome_matched=True,
                error_weight=int(np.sum(e_hat)),
            )
        for j, nbrs in enumerate(var_nbrs):
            v_to_c[nbrs, j] = post[j] - c_to_v[nbrs, j]

    e_osd = _gf2_osd0_solve(H, syn, post)
    matched = bool(np.array_equal((H @ e_osd) % 2, syn))
    return RelayBPDecodeResult(
        estimated_error=e_osd,
        bp_converged=False,
        syndrome_matched=matched,
        error_weight=int(np.sum(e_osd)),
    )


def build_stabilizer_isometry(
    generators: Sequence[str], *, max_memory_mb: float | None = None
) -> np.ndarray:
    """Return orthonormal columns spanning the common +1 space of signed Pauli words.

    Each orbit of basis states under the X masks contributes at most one
    vector. Propagating the phases avoids constructing square Pauli matrices.
    Redundant commuting checks are reduced with their phases; inconsistent
    constraints (including a generated -I) are rejected.
    """
    if (
        isinstance(generators, str)
        or not len(generators)
        or any(not isinstance(w, str) for w in generators)
    ):
        raise ValueError("Supply commuting Pauli words.")
    words = [w[1:] if w.startswith(("-", "+")) else w for w in generators]
    width = len(words[0])
    if not width or any(len(w) != width or set(w) - set("IXYZ") for w in words):
        raise ValueError("Use equal-width IXYZ words.")
    budget = budget_bytes(max_memory_mb)
    # Incrementally reduce the signed symplectic rows over GF(2). Python integer
    # masks have no fixed word width, and the independent basis has at most
    # width rows even if the supplied check list is much larger.
    basis = {}
    for signed, word in zip(generators, words, strict=True):
        flip = sign = 0
        for ch in word:
            flip = (flip << 1) | int(ch in "XY")
            sign = (sign << 1) | int(ch in "YZ")
        phase = (word.count("Y") + 2 * signed.startswith("-")) % 4
        for other_x, other_z, _ in basis.values():
            if ((flip & other_z).bit_count() + (sign & other_x).bit_count()) & 1:
                raise ValueError("Stabilizer generators must commute.")
        while flip or sign:
            pivot = (flip | (sign << width)).bit_length() - 1
            if pivot not in basis:
                require_bytes(
                    (len(basis) + 1) * (256 + 2 * ((width + 7) // 8)), budget, "Stabilizer checks"
                )
                basis[pivot] = (flip, sign, phase)
                break
            other_x, other_z, other_phase = basis[pivot]
            phase = (phase + other_phase + 2 * (sign & other_x).bit_count()) % 4
            flip ^= other_x
            sign ^= other_z
        else:
            if phase:
                raise ValueError(
                    "Inconsistent stabilizer checks generate a nontrivial identity phase."
                )
    rank = len(basis)
    scale = 2 * width - rank
    if scale >= budget.bit_length():
        from ..errors import ResourceError

        raise ResourceError("The stabilizer code matrix exceeds the memory budget.")
    size = 1 << width
    logical = 1 << (width - rank)
    require_bytes(size * (256 + 16 * logical), budget, "Stabilizer isometry")
    masks = [(flip, sign, 1j**phase) for flip, sign, phase in basis.values()]
    result = np.zeros((size, logical), dtype=np.complex128)
    seen = bytearray(size)
    col = 0
    for start in range(size):
        if seen[start]:
            continue
        phases = {start: 1.0 + 0j}
        queue = [start]
        seen[start] = 1
        valid = True
        while queue:
            i = queue.pop()
            for flip, sign, phase in masks:
                j = i ^ flip
                value = phases[i] * phase
                if (sign & i).bit_count() % 2:
                    value = -value
                if not seen[j]:
                    seen[j] = 1
                    phases[j] = value
                    queue.append(j)
                elif phases[j] != value:
                    valid = False
        if valid:
            norm = np.sqrt(len(phases))
            for j, value in phases.items():
                result[j, col] = value / norm
            col += 1
            if col == logical:
                break
    if col != logical:
        raise ValueError("The generators do not span the requested code.")
    return result


def _code_tensor(T):
    raw = np.asarray(T)
    if raw.ndim < 3 or min(raw.shape) < 2 or len(set(raw.shape)) != 1 or not np.isfinite(raw).all():
        raise ValueError("Use a finite tensor with at least three equal-sized legs.")
    return raw


def verify_perfect_tensor(
    T: np.ndarray, tol: float = 1e-11, *, max_memory_mb: float | None = None
) -> bool:
    """Check maximal mixing of every smaller subsystem of an isometric code tensor."""
    T = _code_tensor(T)
    d = T.shape[0]
    require_bytes(16 * 8 * T.size, budget_bytes(max_memory_mb), "Tensor partitions")
    axes = tuple(range(T.ndim))
    for k in range(1, T.ndim // 2 + 1):
        for side in itertools.combinations(axes, k):
            others = tuple(i for i in axes if i not in side)
            M = np.asarray(np.transpose(T, others + side), dtype=np.complex128).reshape(-1, d**k)
            if not np.allclose(M.conj().T @ M, d ** (1 - k) * np.eye(d**k), atol=tol, rtol=0):
                return False
    return True


def contract_code_patch(T: np.ndarray, *, max_memory_mb: float | None = None) -> np.ndarray:
    """Join the last physical leg to the first physical leg of a second copy."""
    T = _code_tensor(T)
    d = T.shape[0]
    require_bytes(16 * 4 * (T.size // d) ** 2, budget_bytes(max_memory_mb), "Code patch")
    T = np.asarray(T, dtype=np.complex128)
    patch = np.tensordot(T, T, axes=(-1, 1))
    patch *= np.sqrt(d)
    return np.moveaxis(patch, T.ndim - 1, 1)


def boundary_entropy_bits(psi_boundary: np.ndarray, region_a: Sequence[int]) -> float:
    """Compute the entropy of a boundary region by Schmidt decomposition."""
    state = np.asarray(psi_boundary, dtype=np.complex128)
    reg = [integer(i, "boundary index") for i in region_a]
    if len(set(reg)) != len(reg) or any(i >= state.ndim for i in reg):
        raise ValueError("Invalid boundary region.")
    other = [i for i in range(state.ndim) if i not in reg]
    rows = 1
    for i in reg:
        rows *= state.shape[i]
    singular = svdvals(np.transpose(state, reg + other).reshape(rows, -1))
    total = float(singular @ singular)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The boundary state must have finite nonzero norm.")
    probs = singular[singular > 0] ** 2 / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def verify_holographic_entropies(
    T: np.ndarray, region_a: Sequence[int], *, max_memory_mb: float | None = None
) -> HolographicFLMResult:
    """Compare a basis product and a maximally entangled pair on the supplied tensor."""
    is_perf = verify_perfect_tensor(T, max_memory_mb=max_memory_mb)
    patch = contract_code_patch(T, max_memory_mb=max_memory_mb)
    s_rt = boundary_entropy_bits(patch[0, 0], region_a)
    bell = np.trace(patch, axis1=0, axis2=1) / np.sqrt(patch.shape[0])
    s_flm = boundary_entropy_bits(bell, region_a)
    return HolographicFLMResult(is_perf, s_rt, s_flm, s_flm - s_rt)


def holographic_erasure_decode(
    h_symp: np.ndarray,
    logical_vec: np.ndarray,
    erased_qubits: Sequence[int],
) -> tuple[bool, np.ndarray | None]:
    """Exact GF(2) entanglement-wedge erasure recovery for stabilizer holographic codes."""
    H = np.asarray(h_symp, dtype=np.uint8) & 1
    lvec = np.asarray(logical_vec, dtype=np.uint8) & 1
    n = H.shape[1] // 2
    e_cols = list(erased_qubits) + [q + n for q in erased_qubits]

    A = H[:, e_cols].T.copy()
    b = lvec[e_cols].copy()
    m_eq, r = A.shape
    aug = np.hstack([A, b[:, None]])

    piv_cols: list[tuple[int, int]] = []
    row = 0
    for col in range(r):
        piv = np.flatnonzero(aug[row:, col])
        if piv.size == 0:
            continue
        p = int(piv[0]) + row
        if p != row:
            aug[[row, p]] = aug[[p, row]]
        mask = aug[:, col] == 1
        mask[row] = False
        aug[mask] ^= aug[row]
        piv_cols.append((row, col))
        row += 1
        if row == m_eq:
            break

    if np.any(aug[row:, -1] == 1):
        return False, None

    lam = np.zeros(r, dtype=np.uint8)
    for rw, cl in piv_cols:
        lam[cl] = aug[rw, -1]
    cleaned = (lvec ^ ((lam @ H) % 2)).astype(np.uint8)
    return True, cleaned


__all__ = [
    "BBCodeSpec",
    "HolographicFLMResult",
    "RelayBPDecodeResult",
    "boundary_entropy_bits",
    "build_bivariate_bicycle_code",
    "build_stabilizer_isometry",
    "contract_code_patch",
    "gf2_rank",
    "holographic_erasure_decode",
    "relay_bp_osd0_decode",
    "verify_holographic_entropies",
    "verify_perfect_tensor",
]
