"""Symmetry-equivariant quantum neural network ansatzes and Reynolds twirling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from .._random import resolve_seed
from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Parameter

SymmetryKind = Literal["su2", "z2_flip", "z2_parity", "sn"]
TopologyKind = Literal["ring", "line", "all_to_all"]


def _edges_for_topology(num_qubits: int, topology: TopologyKind) -> list[tuple[int, int]]:
    if num_qubits < 2:
        return []
    if topology == "line":
        return [(i, i + 1) for i in range(num_qubits - 1)]
    if topology == "ring":
        edges = [(i, i + 1) for i in range(num_qubits - 1)]
        if num_qubits > 2:
            edges.append((num_qubits - 1, 0))
        return edges
    if topology == "all_to_all":
        return [(i, j) for i in range(num_qubits) for j in range(i + 1, num_qubits)]
    raise ValidationError(
        f"Unsupported topology {topology!r}. Expected 'ring', 'line', or 'all_to_all'."
    )


def equivariant_ansatz(
    num_qubits: int,
    symmetry: SymmetryKind = "su2",
    *,
    depth: int = 2,
    topology: TopologyKind = "ring",
    prefix: str = "theta",
) -> Circuit:
    """Build a symmetry-equivariant parameterized quantum circuit.

    Supported symmetries (Nguyen et al., PRX Quantum 2024; Schatzki et al., 2024):
    - ``"su2"``: Global SU(2) spin-rotation symmetry via Heisenberg exchange
      exp(-i theta/2 (XX + YY + ZZ)) = RXX(theta) RYY(theta) RZZ(theta) on each edge.
    - ``"z2_flip"``: Global bit-flip symmetry X^{\\otimes n} using {RX, RZZ}.
    - ``"z2_parity"``: Global parity symmetry Z^{\\otimes n} using {RZ, RXX+RYY}.
    - ``"sn"``: Full qubit-permutation symmetry S_n with tied layer parameters
      (dim(g) = O(n^3), polynomial-dimensional dynamical Lie algebra mitigating exponential
      gradient concentration under matching observables).
    """
    if (
        isinstance(num_qubits, (bool, np.bool_))
        or not isinstance(num_qubits, (int, np.integer))
        or int(num_qubits) < 1
    ):
        raise ValidationError("num_qubits must be an integer >= 1.")
    if (
        isinstance(depth, (bool, np.bool_))
        or not isinstance(depth, (int, np.integer))
        or int(depth) < 1
    ):
        raise ValidationError("depth must be an integer >= 1.")
    num_qubits = int(num_qubits)
    depth = int(depth)

    circuit = Circuit(num_qubits)
    edges = _edges_for_topology(num_qubits, topology)
    p_idx = 0

    def _param() -> Parameter:
        nonlocal p_idx
        p = Parameter(f"{prefix}_{p_idx}")
        p_idx += 1
        return p

    if symmetry == "su2":
        if num_qubits < 2:
            raise ValidationError("SU(2)-equivariant ansatz requires at least 2 qubits.")
        for _ in range(depth):
            for i, j in edges:
                theta = _param()
                # XX, YY, ZZ mutually commute on the same pair (i, j)
                circuit = circuit.rxx(theta, i, j).ryy(theta, i, j).rzz(theta, i, j)
        return circuit

    if symmetry == "z2_flip":
        for _ in range(depth):
            for q in range(num_qubits):
                circuit = circuit.rx(_param(), q)
            for i, j in edges:
                circuit = circuit.rzz(_param(), i, j)
        return circuit

    if symmetry == "z2_parity":
        for _ in range(depth):
            for q in range(num_qubits):
                circuit = circuit.rz(_param(), q)
            for i, j in edges:
                theta = _param()
                # XX + YY commutes with Z_i Z_j and preserves Hamming weight parity
                circuit = circuit.rxx(theta, i, j).ryy(theta, i, j)
        return circuit

    if symmetry == "sn":
        # Permutation-equivariant S_n ansatz: all single-qubit gates share one
        # parameter per axis, and all pairs share one parameter per layer.
        all_edges = _edges_for_topology(num_qubits, "all_to_all")
        for _ in range(depth):
            tx = _param()
            for q in range(num_qubits):
                circuit = circuit.rx(tx, q)
            tz = _param()
            for q in range(num_qubits):
                circuit = circuit.rz(tz, q)
            if all_edges:
                tzz = _param()
                for i, j in all_edges:
                    circuit = circuit.rzz(tzz, i, j)
        return circuit

    raise ValidationError(
        f"Unsupported symmetry {symmetry!r}. Expected 'su2', 'z2_flip', 'z2_parity', or 'sn'."
    )


def _permute_pauli(paulis: str, perm: Sequence[int]) -> str:
    return "".join(paulis[i] for i in perm)


def twirl_observable(
    observable: PauliString | Hamiltonian,
    symmetry: Literal["z2_flip", "z2_parity", "sn"],
) -> Hamiltonian:
    """Project an observable onto the symmetry-invariant subspace via Reynolds twirling.

    T_S(O) = (1/|S|) sum_{s in S} R(s) O R^dag(s).
    """
    if not isinstance(observable, (PauliString, Hamiltonian)):
        raise ValidationError(
            f"observable must be a PauliString or Hamiltonian; got {type(observable).__name__}."
        )
    terms = (observable,) if isinstance(observable, PauliString) else observable.terms
    if not terms:
        return Hamiltonian(())
    n = len(terms[0].paulis)
    accum: dict[str, complex] = {}

    if symmetry == "z2_flip":
        # Conjugating by X^{\\otimes n} flips sign of Y and Z on every qubit.
        for term in terms:
            yz_count = sum(1 for ch in term.paulis if ch in {"Y", "Z"})
            if yz_count % 2 == 0:
                accum[term.paulis] = accum.get(term.paulis, 0.0) + term.coefficient
    elif symmetry == "z2_parity":
        # Conjugating by Z^{\\otimes n} flips sign of X and Y on every qubit.
        for term in terms:
            xy_count = sum(1 for ch in term.paulis if ch in {"X", "Y"})
            if xy_count % 2 == 0:
                accum[term.paulis] = accum.get(term.paulis, 0.0) + term.coefficient
    elif symmetry == "sn":
        # Average over the unique multiset permutation orbit of each Pauli word (no n <= 8 cap).
        import math
        from collections import Counter

        from ..compute.kernel import resolve_memory_budget_bytes

        budget_bytes = resolve_memory_budget_bytes()
        max_orbit_terms = max(1, budget_bytes // max(1024, 768 + 16 * max(1, n)))

        def _unique_multiset_perms(counts: dict[str, int], length: int):
            buf = [""] * length
            letters = sorted(counts.keys())

            def _bt(pos: int):
                if pos == length:
                    yield "".join(buf)
                    return
                for ch in letters:
                    if counts[ch] > 0:
                        counts[ch] -= 1
                        buf[pos] = ch
                        yield from _bt(pos + 1)
                        counts[ch] += 1

            yield from _bt(0)

        for term in terms:
            cnt = Counter(term.paulis)
            orbit_size = math.factorial(n)
            for c in cnt.values():
                orbit_size //= math.factorial(c)
            if orbit_size > max_orbit_terms:
                from ..errors import ResourceError

                raise ResourceError(
                    f"S_n twirling orbit size ({orbit_size}) for {n} qubits exceeds memory budget."
                )
            weight = term.coefficient / float(orbit_size)
            for p_str in _unique_multiset_perms(dict(cnt), n):
                accum[p_str] = accum.get(p_str, 0.0) + weight
    else:
        raise ValidationError(
            f"Unsupported symmetry {symmetry!r}. Expected 'z2_flip', 'z2_parity', or 'sn'."
        )

    out_terms = tuple(
        PauliString(p, float(np.real(c)) if abs(np.imag(c)) < 1e-12 else c)
        for p, c in sorted(accum.items())
        if abs(c) > 1e-12
    )
    if not out_terms:
        return Hamiltonian((PauliString("I" * n, 0.0),))
    return Hamiltonian(out_terms)


__all__ = [
    "KoopmanVonNeumannLayer",
    "LorentzHyperbolicLayer",
    "SymmetryKind",
    "TopologyKind",
    "equivariant_ansatz",
    "twirl_observable",
]


class LorentzHyperbolicLayer:
    """Lorentz (Hyperboloid) Model Hyperbolic Manifold & Geodesic Attention Layer.

    Operates on the upper sheet of the two-sheeted hyperboloid of constant negative
    curvature ``-K < 0``:

    ``H^d_K = { x in R^{d+1} : <x, x>_L = -x_0^2 + sum_{i=1}^d x_i^2 = -1/K, x_0 > 0 }``

    Implements exact Minkowski inner product, geodesic distance, exponential and
    logarithmic maps (``exp_map`` / ``log_map``), Lorentz Fréchet centroid, and
    hyperbolic geodesic self-attention strictly preserving the manifold constraint.
    """

    def __init__(self, curvature: float = 1.0) -> None:
        if (
            isinstance(curvature, (bool, np.bool_))
            or not isinstance(curvature, (int, float, np.integer, np.floating))
            or not math.isfinite(float(curvature))
            or float(curvature) <= 0.0
        ):
            raise ValidationError(
                "curvature K must be finite and strictly positive "
                "(negative sectional curvature -K)."
            )
        self.k = float(curvature)
        self.inv_k = 1.0 / self.k
        self.sqrt_k = math.sqrt(self.k)

    @staticmethod
    def minkowski_dot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Minkowski bilinear form <u, v>_L = -u_0 v_0 + sum_{i>=1} u_i v_i."""
        return -u[..., 0] * v[..., 0] + np.sum(u[..., 1:] * v[..., 1:], axis=-1)

    def project_to_manifold(self, spatial: np.ndarray) -> np.ndarray:
        """Lift Euclidean spatial coordinates z in R^d onto H^d_K via x_0 = sqrt(1/K + ||z||^2)."""
        z = np.asarray(spatial, dtype=np.float64)
        x0 = np.sqrt(self.inv_k + np.sum(z * z, axis=-1, keepdims=True))
        return np.concatenate([x0, z], axis=-1)

    def lorentz_distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact geodesic distance d_L(x, y) = (1/sqrt(K)) * arccosh(-K * <x, y>_L)."""
        inner = -self.k * self.minkowski_dot(x, y)
        return np.arccosh(np.maximum(inner, 1.0)) / self.sqrt_k

    def exp_map(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Exact Lorentz exponential map exp_x^K(v) from tangent space T_x H^d_K to H^d_K."""
        v_norm = np.sqrt(np.maximum(self.minkowski_dot(v, v), 0.0))
        theta = np.minimum(self.sqrt_k * v_norm[..., None], 40.0)
        safe_v_norm = np.where(v_norm[..., None] > 1e-12, v_norm[..., None], 1.0)
        sinh_ratio = np.where(
            v_norm[..., None] > 1e-12,
            np.sinh(theta) / (self.sqrt_k * safe_v_norm),
            1.0,
        )
        return np.cosh(theta) * x + sinh_ratio * v

    def log_map(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact Lorentz logarithmic map log_x^K(y) in T_x H^d_K."""
        xy = self.minkowski_dot(x, y)[..., None]
        alpha = np.maximum(-self.k * xy, 1.0)
        dist = np.arccosh(alpha) / self.sqrt_k
        proj = y + self.k * xy * x
        proj_norm = np.sqrt(np.maximum(self.minkowski_dot(proj, proj), 0.0))[..., None]
        safe_norm = np.where(proj_norm > 1e-12, proj_norm, 1.0)
        return np.where(proj_norm > 1e-12, (dist / safe_norm) * proj, np.zeros_like(proj))

    def lorentz_centroid(self, points: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Exact Lorentz Fréchet centroid mu = (sum_j w_j x_j) / (sqrt(K) * ||sum_j w_j x_j||_L)."""
        pts = np.asarray(points, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        if not np.all(np.isfinite(pts)):
            raise ValidationError("points must contain only finite values.")
        if w.ndim == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValidationError("weights must be finite and non-negative.")
        if np.any(np.sum(w, axis=-1) <= 0.0):
            raise ValidationError("weights must have strictly positive sum.")
        weighted = w @ pts
        sq_norm = -self.minkowski_dot(weighted, weighted)[..., None]
        if not np.all(np.isfinite(sq_norm)) or np.any(sq_norm <= 0.0):
            raise ValidationError(
                "Weighted sum has non-positive Lorentz squared norm; centroid is undefined."
            )
        return weighted / (self.sqrt_k * np.sqrt(sq_norm))

    def hyperbolic_attention(
        self,
        queries: np.ndarray,
        keys: np.ndarray,
        values: np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> np.ndarray:
        """Hyperbolic geodesic self-attention with exact Lorentz-centroid aggregation on H^d_K."""
        q = np.asarray(queries, dtype=np.float64)
        k = np.asarray(keys, dtype=np.float64)
        v = np.asarray(values, dtype=np.float64)
        # Pairwise squared Lorentz distance matrix D_{ij}^2 (supports 2D (L, D) and batched (..., L,
        # D))
        time_dot = q[..., 0:1] @ np.swapaxes(k[..., 0:1], -1, -2)
        space_dot = q[..., 1:] @ np.swapaxes(k[..., 1:], -1, -2)
        inner = -self.k * (-time_dot + space_dot)
        dist = np.arccosh(np.maximum(inner, 1.0)) / self.sqrt_k
        logits = -(dist * dist) / max(float(temperature), 1e-8)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        attn = np.exp(logits)
        attn = attn / np.sum(attn, axis=-1, keepdims=True)
        return self.lorentz_centroid(v, attn)


class KoopmanVonNeumannLayer:
    r"""Exact Unitary Koopman-von Neumann (KvN) spectral dynamical operator layer.

    Lifts nonlinear classical trajectories $x_t \in \mathbb{R}^d$ into a complex Hilbert space
    via normalized Random Fourier / spectral lifting $|\psi(x)\rangle = \Phi(x) / \|\Phi(x)\|_2$,
    then learns the exact unitary propagator $U \in U(D)$ via Stiefel-Procrustes SVD:
    $\min_{U^\dagger U = I} \|U \Psi_X - \Psi_Y\|_F^2 \implies U = V_L V_R^\dagger$.
    Guarantees $|\lambda_j(U)| = 1$ (zero norm/energy drift over arbitrary rollout horizons),
    extracts the Hermitian KvN generator $H = (i/\Delta t)\log(U)$, and supports a contractive
    dissipative mode ($\sigma_j \le 1$) for damped non-conservative systems.
    """

    def __init__(
        self,
        input_dim: int,
        hilbert_dim: int = 32,
        *,
        bandwidth: float = 1.0,
        dt: float = 1.0,
        unitary: bool = True,
        ridge: float = 1e-6,
        seed: int | None = None,
    ) -> None:
        seed = resolve_seed(seed)
        if input_dim < 1 or hilbert_dim < 2:
            raise ValueError("input_dim >= 1 and hilbert_dim >= 2 required.")
        if not (np.isfinite(bandwidth) and bandwidth > 0.0 and np.isfinite(dt) and dt > 0.0):
            raise ValueError("bandwidth and dt must be finite and positive.")
        if not (np.isfinite(ridge) and ridge >= 0.0):
            raise ValueError("ridge must be finite and non-negative.")
        self.input_dim = int(input_dim)
        self.hilbert_dim = int(hilbert_dim)
        self.bandwidth = float(bandwidth)
        self.dt = float(dt)
        self.unitary = bool(unitary)
        self.ridge = float(ridge)
        rng = np.random.default_rng(int(seed))
        self.omega = rng.normal(0.0, self.bandwidth, size=(self.input_dim, self.hilbert_dim))
        self.phase = rng.uniform(0.0, 2.0 * np.pi, size=(self.hilbert_dim,))
        self.propagator_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.eigenvectors_: np.ndarray | None = None
        self.generator_: np.ndarray | None = None
        self.readout_: np.ndarray | None = None

    def lift(self, x: np.ndarray) -> np.ndarray:
        """Map states (..., d) to unit-norm complex KvN wavefunctions (..., D)."""
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValidationError("x must contain only finite values.")
        proj = arr @ self.omega + self.phase
        psi = np.exp(1j * proj) / np.sqrt(float(self.hilbert_dim))
        norms = np.linalg.norm(psi, axis=-1, keepdims=True)
        return psi / np.maximum(norms, 1e-15)

    def fit(self, x_curr: np.ndarray, x_next: np.ndarray) -> dict[str, Any]:
        """Fit exact Stiefel-Procrustes unitary (or contractive) Koopman propagator and readout."""
        xc = np.asarray(x_curr, dtype=np.float64)
        xn = np.asarray(x_next, dtype=np.float64)
        if xc.ndim != 2 or xn.shape != xc.shape or xc.shape[1] != self.input_dim:
            raise ValueError("x_curr and x_next must have shape (N, input_dim).")
        if xc.shape[0] < 1:
            raise ValidationError("x_curr and x_next must be non-empty (N >= 1).")
        if not np.all(np.isfinite(xc)) or not np.all(np.isfinite(xn)):
            raise ValidationError("x_curr and x_next must contain only finite values.")

        psi_x = self.lift(xc).T  # (D, N)
        psi_y = self.lift(xn).T  # (D, N)

        if self.unitary:
            # Exact Stiefel-Procrustes solution to min_{U^H U = I} ||U Psi_X - Psi_Y||_F^2
            cross = psi_y @ psi_x.conj().T
            u_svd, _, vh_svd = np.linalg.svd(cross, full_matrices=False)
            u_op = u_svd @ vh_svd
        else:
            # Ridge EDMD with spectral contraction (singular values clamped to <= 1)
            gram = psi_x @ psi_x.conj().T + self.ridge * np.eye(
                self.hilbert_dim, dtype=np.complex128
            )
            try:
                gram_inv = np.linalg.inv(gram)
            except np.linalg.LinAlgError:
                gram_inv = np.linalg.pinv(gram)
            raw = (psi_y @ psi_x.conj().T) @ gram_inv
            u_svd, s_vals, vh_svd = np.linalg.svd(raw, full_matrices=False)
            u_op = (u_svd * np.minimum(s_vals, 1.0)) @ vh_svd

        self.propagator_ = u_op
        if self.unitary:
            from scipy.linalg import schur

            try:
                t_mat, q_mat = schur(u_op, output="complex")
                eigvals = np.diag(t_mat)
                eigvecs = q_mat
                phases = np.angle(eigvals)
                h_gen = (eigvecs * (-phases / self.dt)) @ eigvecs.conj().T
            except np.linalg.LinAlgError:
                eigvals, eigvecs = np.linalg.eig(u_op)
                phases = np.angle(eigvals)
                h_gen = np.linalg.solve(eigvecs.T, (eigvecs * (-phases / self.dt)).T).T
            self.eigenvalues_ = eigvals
            self.eigenvectors_ = eigvecs
            self.generator_ = 0.5 * (h_gen + h_gen.conj().T)
        else:
            eigvals, eigvecs = np.linalg.eig(u_op)
            self.eigenvalues_ = eigvals
            self.eigenvectors_ = eigvecs
            self.generator_ = None

        # Ridge-calibrated real linear readout from [Re(psi), Im(psi)] -> x
        psi_all = np.vstack([psi_x.T, psi_y.T])
        x_all = np.vstack([xc, xn])
        feat = np.hstack([psi_all.real, psi_all.imag])
        reg = self.ridge * np.eye(feat.shape[1], dtype=np.float64)
        self.readout_ = np.linalg.solve(feat.T @ feat + reg, feat.T @ x_all)

        unitarity_err = float(np.max(np.abs(u_op.conj().T @ u_op - np.eye(self.hilbert_dim))))
        spectral_radius = float(np.max(np.abs(eigvals)))
        one_step_pred = self.decode(psi_x.T @ u_op.T)
        one_step_rmse = float(np.sqrt(np.mean((one_step_pred - xn) ** 2)))
        return {
            "unitarity_error": unitarity_err,
            "spectral_radius": spectral_radius,
            "min_eig_modulus": float(np.min(np.abs(eigvals))),
            "one_step_rmse": one_step_rmse,
        }

    def decode(self, psi: np.ndarray) -> np.ndarray:
        """Decode KvN wavefunctions (..., D) back to classical observable space (..., d)."""
        if self.readout_ is None:
            raise RuntimeError("Call fit() before decode().")
        p = np.asarray(psi, dtype=np.complex128)
        feat = np.concatenate([p.real, p.imag], axis=-1)
        return feat @ self.readout_

    def rollout(self, x0: np.ndarray, steps: int) -> dict[str, Any]:
        """Spectral multi-step rollout |psi_{t+k}> = U^k |psi_0> with norm-conservation audit."""
        if self.propagator_ is None or self.eigenvalues_ is None or self.eigenvectors_ is None:
            raise RuntimeError("Call fit() before rollout().")
        n_steps = int(steps)
        if n_steps < 1:
            raise ValueError("steps must be >= 1.")
        psi = self.lift(np.asarray(x0, dtype=np.float64).reshape(1, -1))[0]
        u_op = self.propagator_
        traj_psi = np.empty((n_steps + 1, self.hilbert_dim), dtype=np.complex128)
        traj_psi[0] = psi
        for k in range(1, n_steps + 1):
            psi = u_op @ psi
            traj_psi[k] = psi
        norms = np.linalg.norm(traj_psi, axis=-1)
        traj_x = self.decode(traj_psi)
        return {
            "trajectory": traj_x,
            "wavefunctions": traj_psi,
            "max_norm_drift": float(np.max(np.abs(norms - 1.0))),
            "final_norm": float(norms[-1]),
        }
