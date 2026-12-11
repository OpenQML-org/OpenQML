"""Dynamical Lie Algebra (DLA) diagnostics, barren-plateau bounds, and g-sim."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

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


def _pauli_key(label: str) -> tuple[int, int]:
    """Pack a Pauli string into symplectic (x_mask, z_mask) integers."""
    x_mask = 0
    z_mask = 0
    for idx, ch in enumerate(label):
        x, z = _PAULI_TO_XZ[ch]
        if x:
            x_mask |= 1 << idx
        if z:
            z_mask |= 1 << idx
    return x_mask, z_mask


def _key_to_label(key: tuple[int, int], num_qubits: int) -> str:
    x_mask, z_mask = key
    return "".join(_XZ_TO_PAULI[((x_mask >> i) & 1, (z_mask >> i) & 1)] for i in range(num_qubits))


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
    out: dict[tuple[int, int], float] = {}
    for ka, ca in op_a.items():
        if abs(ca) <= tol:
            continue
        for kb, cb in op_b.items():
            if abs(cb) <= tol or _pauli_commutes(ka, kb):
                continue
            phase, kc = _pauli_mul(ka, kb, num_qubits)
            # [P_a, P_b] = 2 * phase * P_c since they anticommute;
            # -i [P_a, P_b] = (-2j * phase) * P_c which is purely real.
            coeff = float(np.real(-2.0j * phase) * ca * cb)
            if abs(coeff) > tol:
                out[kc] = out.get(kc, 0.0) + coeff
    return {k: v for k, v in out.items() if abs(v) > tol}


def _sparse_dot(a: dict[tuple[int, int], float], b: dict[tuple[int, int], float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b[k] for k, v in a.items() if k in b))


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
    for _ in range(2):
        for b in basis:
            proj = _sparse_dot(work, b)
            if abs(proj) > 0.0:
                for k, bv in b.items():
                    nv = work.get(k, 0.0) - proj * bv
                    if abs(nv) <= tol * 1e-3:
                        work.pop(k, None)
                    else:
                        work[k] = nv
    norm = _sparse_norm(work)
    if norm <= tol * max(1.0, init_norm):
        return None
    inv = 1.0 / norm
    return {k: v * inv for k, v in work.items() if abs(v * inv) > tol * 1e-3}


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

    def project_observable(self, observable: PauliString | Hamiltonian | str) -> np.ndarray:
        """Return coordinates of an observable projected onto the orthonormal DLA basis.

        The Pauli basis {P_k} satisfies Tr(P_j P_k) = 2^n delta_{jk}, so the
        Hilbert-Schmidt orthonormal basis is E_m = B_m / 2^{n/2}. The returned
        vector c_m = Tr(E_m O) = 2^{n/2} <B_m, O>_Pauli satisfies
        ||c||_2^2 = P_g(O) = Tr(Pi_g(O)^2).
        """
        sparse_obs = _to_sparse_pauli(observable, self.num_qubits, tol=1e-12)
        scale = float(2.0 ** (self.num_qubits / 2.0))
        return np.array(
            [scale * _sparse_dot(b, sparse_obs) for b in self._sparse_basis], dtype=np.float64
        )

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
            # For |0...0><0...0|, Tr(P |0><0|) = 1 iff P is pure Z/I (x_mask == 0).
            total = 0.0
            inv_d = 1.0 / d
            for b in self._sparse_basis:
                val = sum(c for (xm, _), c in b.items() if xm == 0)
                total += (val * val) * inv_d
            return float(total)
        raw_state = np.asarray(state)
        if raw_state.dtype == np.bool_ or not np.issubdtype(raw_state.dtype, np.number):
            raise ValidationError(
                f"State must contain numeric values; got dtype {raw_state.dtype}."
            )
        arr = np.asarray(raw_state, dtype=np.complex128)
        if not np.all(np.isfinite(arr)):
            raise ValidationError("State must contain only finite values.")
        if arr.ndim == 1:
            if arr.shape[0] != d:
                raise ValidationError(f"Expected statevector of length {d}, got {arr.shape[0]}.")
            norm = float(np.linalg.norm(arr))
            if not np.isfinite(norm) or norm == 0.0 or abs(norm - 1.0) > 1e-6:
                raise ValidationError(
                    f"Statevector must have unit norm (||psi|| = 1); got norm {norm}."
                )
            rho = np.outer(arr, arr.conj())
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
        # Compute Tr(B_m rho) for each basis element
        inv_d = 1.0 / d
        total = 0.0
        for b in self._sparse_basis:
            exp_val = 0.0
            for key, coeff in b.items():
                mat = _pauli_matrix(key, self.num_qubits)
                exp_val += coeff * float(np.real(np.einsum("ij,ji->", mat, rho)))
            total += (exp_val * exp_val) * inv_d
        return float(total)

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


def compute_dla(
    source: Circuit | Sequence[PauliString | Hamiltonian | str],
    *,
    num_qubits: int | None = None,
    max_dim: int = 4096,
    tol: float = 1e-10,
    compute_killing_rank: bool = False,
) -> DLAReport:
    """Compute the exact Dynamical Lie Algebra closure g = <iG>_Lie.

    Uses symplectic F_2 Pauli commutators and two-pass Modified Gram-Schmidt
    orthogonalization in float64. Raises ResourceError if dim(g) exceeds max_dim.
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

    seed_ops: list[dict[tuple[int, int], float]] = []
    basis: list[dict[tuple[int, int], float]] = []

    for g in raw_gens:
        sp = _to_sparse_pauli(g, n, tol)
        if not sp:
            continue
        orth = _mgs_project(sp, basis, tol)
        if orth is not None:
            if len(basis) >= max_dim:
                raise ResourceError(f"DLA dimension exceeded max_dim={max_dim}.")
            basis.append(orth)
            seed_ops.append(orth)

    # Breadth-first Lie closure: commute every newly discovered basis vector
    # with the original generating set (sufficient by Jacobi identity).
    frontier_start = 0
    while frontier_start < len(basis):
        frontier_end = len(basis)
        for idx in range(frontier_start, frontier_end):
            b_cur = basis[idx]
            for gen in seed_ops:
                comm = _real_commutator(gen, b_cur, n, tol)
                if not comm:
                    continue
                orth = _mgs_project(comm, basis, tol)
                if orth is not None:
                    if len(basis) >= max_dim:
                        raise ResourceError(
                            f"DLA dimension exceeded max_dim={max_dim} during Lie closure."
                        )
                    basis.append(orth)
        frontier_start = frontier_end

    ham_basis = tuple(
        Hamiltonian(tuple(PauliString(_key_to_label(k, n), float(v)) for k, v in sorted(b.items())))
        for b in basis
    )
    max_possible = (1 << (2 * n)) - 1
    dim = len(basis)
    is_full_su = dim == max_possible
    # Heuristic threshold: polynomial vs exponential scaling
    is_poly = dim <= max(16, 4 * n * n * n)

    killing_rank: int | None = None
    if compute_killing_rank and dim > 0:
        if dim > 256:
            raise ResourceError("compute_killing_rank is capped at dim <= 256 for memory safety.")
        ads = [
            np.array(
                [
                    [_sparse_dot(bi, _real_commutator(bm, bj, n, tol)) for bj in basis]
                    for bi in basis
                ],
                dtype=np.float64,
            )
            for bm in basis
        ]
        killing = np.zeros((dim, dim), dtype=np.float64)
        for i in range(dim):
            for j in range(i, dim):
                val = float(np.trace(ads[i] @ ads[j]))
                killing[i, j] = val
                killing[j, i] = val
        svals = np.linalg.svd(killing, compute_uv=False)
        killing_rank = int(np.sum(svals > tol * max(1.0, float(svals[0]))))

    return DLAReport(
        num_qubits=n,
        dim=dim,
        basis=ham_basis,
        _sparse_basis=tuple(basis),
        max_possible_dim=max_possible,
        is_full_su=is_full_su,
        is_polynomial_regime=is_poly,
        killing_form_rank=killing_rank,
    )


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
        # Initial expectation vector for |0...0>: e_m = Tr(|0><0| B_m)
        self._init_vec = np.array(
            [sum(c for (xm, _), c in b.items() if xm == 0) for b in self.report._sparse_basis],
            dtype=np.float64,
        )

    def _expm_skew(self, mat: np.ndarray) -> np.ndarray:
        """Exact matrix exponential of a real skew-symmetric matrix via Hermitian eigh."""
        # A = -i * (i A), where H = i A is Hermitian with real eigenvalues w.
        # exp(A) = U diag(exp(-i w)) U^H, purely real.
        evals, evecs = np.linalg.eigh(1.0j * mat)
        phases = np.exp(-1.0j * evals)
        out = (evecs * phases) @ evecs.conj().T
        return np.real(out)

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
        # Evolve observable backward in Heisenberg picture:
        # U^dag O U = exp(+i theta H) O exp(-i theta H) = exp(ad_{i theta H})(O)
        # In our real basis where ad_{i H}(B) = -i [H, B]:
        # d/dt (e^{itH} B e^{-itH}) = i [H, B] = -ad_{iH}(B).
        # Wait: let's match exact sign:
        # e^{i t H} B e^{-i t H} = B + i t [H, B] + ... = B - t (-i [H, B]) + ... = exp(-t *
        # ad_{iH})(B)
        # For U = U_L ... U_1, U^dag O U = U_1^dag ... U_L^dag O U_L ... U_1.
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
        obs_vec = np.array(
            [_sparse_dot(b, sparse_obs) for b in self.report._sparse_basis],
            dtype=np.float64,
        )
        # Check whether observable lies in the DLA span
        proj_norm_sq = float(np.dot(obs_vec, obs_vec))
        full_norm_sq = float(sum(v * v for v in sparse_obs.values()))
        if abs(full_norm_sq - proj_norm_sq) > 1e-8 * max(1.0, full_norm_sq):
            raise ValidationError(
                "Observable has nonzero component outside the DLA span; g-sim requires O in i*g."
            )
        vec = obs_vec.copy()
        for t, gidx in zip(reversed(theta), reversed(indices), strict=False):
            # Apply U_k^dag (.) U_k = exp(-t * ad_{i H_k})
            step = self._expm_skew(-float(t) * self._ad_matrices[gidx])
            vec = step @ vec
        return float(id_coeff + np.dot(self._init_vec, vec))


__all__ = [
    "DLAReport",
    "GSimPlan",
    "compute_dla",
    "extract_circuit_generators",
]
