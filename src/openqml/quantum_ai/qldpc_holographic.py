"""qLDPC Bivariate Bicycle Codes & Holographic AdS/CFT HaPPY Bulk-Boundary Memory.

Implements 2025-2026 high-rate fault-tolerant & holographic quantum memory architectures:
1. Bivariate Bicycle (BB) qLDPC CSS Codes from explicit polynomials
   with Relay-BP disordered-memory message passing + OSD-0 fallback decoder
   (Yoder et al., Jun 2025, arXiv:2506.03094; Muller et al., Aug 2025, arXiv:2506.01779;
    Hillmann et al., Nat. Commun. 2025, arXiv:2406.18655).
2. Holographic AdS/CFT [[5,1,3]] Perfect-Tensor (HaPPY) Bulk-to-Boundary Semantic Memory,
   discrete Ryu-Takayanagi / Faulkner-Lewkowycz-Maldacena (FLM) entropy verification, and
   exact GF(2) entanglement-wedge erasure recovery
   (Biswas, Preskill, Monroe, Linke, Cao & Noel, Jul 2026, arXiv:2607.12047;
    Steinberg et al., Apr 2025, arXiv:2504.10386).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import svdvals

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_PAULI = {"I": _I2, "X": _X, "Z": _Z}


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
    """Result of HaPPY [[5,1,3]] bulk-to-boundary RT/FLM entropy & perfection check."""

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
    p_err: float = 0.01,
    max_iter: int = 40,
    alpha: float = 0.75,
    gamma_range: tuple[float, float] = (-0.25, 0.95),
    seed: int = 0,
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


def _kron_pauli(word: str) -> np.ndarray:
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for ch in word:
        out = np.kron(out, _PAULI[ch])
    return out


def build_happy_513_tensor() -> np.ndarray:
    """Construct the rank-6 [[5,1,3]] HaPPY perfect tensor T[alpha, i1..i5]."""
    gens = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")
    P = np.eye(32, dtype=np.complex128)
    for g in gens:
        P = P @ (0.5 * (np.eye(32) + _kron_pauli(g)))
    ket0 = P[:, 0]
    ket0 = ket0 / np.linalg.norm(ket0)
    ket1 = _kron_pauli("XXXXX") @ ket0
    return np.stack([ket0, ket1], axis=0).reshape((2, 2, 2, 2, 2, 2))


def verify_perfect_tensor(T: np.ndarray, tol: float = 1e-11) -> bool:
    """Verify (T^{Abar <- A})^dag T^{Abar <- A} = 2^{1-|A|} I for all |A| <= 3."""
    axes = list(range(6))
    for k in (1, 2, 3):
        for A in itertools.combinations(axes, k):
            Abar = [a for a in axes if a not in A]
            M = np.transpose(T, Abar + list(A)).reshape(2 ** (6 - k), 2**k)
            gram = M.conj().T @ M
            if not np.allclose(gram, (2.0 ** (1 - k)) * np.eye(2**k), atol=tol):
                return False
    return True


def contract_two_pentagon_patch(T: np.ndarray) -> np.ndarray:
    """Contract two [[5,1,3]] perfect tensors along 1 shared leg: 2 bulk -> 8 boundary qubits."""
    return np.sqrt(2.0) * np.einsum("aijklm,bmnpqr->abijklnpqr", T, T)


def boundary_entropy_bits(psi_boundary: np.ndarray, region_a: Sequence[int]) -> float:
    """Compute von Neumann entropy S(rho_A) in bits via boundary SVD."""
    n_bnd = psi_boundary.ndim
    reg = list(region_a)
    abar = [i for i in range(n_bnd) if i not in reg]
    M = np.transpose(psi_boundary, reg + abar).reshape(2 ** len(reg), 2 ** len(abar))
    s = svdvals(M)
    p = s[s > 1e-15] ** 2
    return float(-np.sum(p * np.log2(p)))


def verify_happy_rt_flm() -> HolographicFLMResult:
    """Verify HaPPY perfection and discrete Ryu-Takayanagi / FLM formula on 2-pentagon patch."""
    T = build_happy_513_tensor()
    is_perf = verify_perfect_tensor(T)
    patch = contract_two_pentagon_patch(T)
    s_rt = boundary_entropy_bits(patch[0, 0], [0, 1, 2, 3])
    psi_bell = (patch[0, 0] + patch[1, 1]) / np.sqrt(2.0)
    s_flm = boundary_entropy_bits(psi_bell, [0, 1, 2, 3])
    return HolographicFLMResult(
        is_perfect_tensor=is_perf,
        rt_product_entropy_bits=s_rt,
        flm_bell_entropy_bits=s_flm,
        bulk_entropy_contribution=s_flm - s_rt,
    )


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
    "build_happy_513_tensor",
    "contract_two_pentagon_patch",
    "gf2_rank",
    "holographic_erasure_decode",
    "relay_bp_osd0_decode",
    "verify_happy_rt_flm",
    "verify_perfect_tensor",
]
