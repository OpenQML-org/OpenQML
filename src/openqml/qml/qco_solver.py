"""Quantum-Neural Combinatorial Optimization & Differentiable Decision Learning.

Implements:
- `QUBOInstance`: Quadratic Unconstrained Binary Optimization problem container
  with MaxCut constructors, exact O(2^n) recursive cost-diagonal builder,
  Ising/Hamiltonian conversion (`openqml.ir.Hamiltonian`), and graph/instance
  statistical feature extraction.
- `QCOReport`: Structured result and telemetry container for QCO solving,
  amortized meta-training, and differentiable decision layers.
- `QuantumNeuralCOSolver`: Amortized Meta-QAOA solver combining instance feature
  encoding, a classical 2-layer MLP hypernetwork predicting QAOA angles
  `(gamma, beta)`, matrix-free phase-separator and bitwise RX mixer simulation,
  CVaR expectation loss, and exact analytical 1-forward + 1-backward adjoint
  parameter gradients.
- `DifferentiableQUBOLayer`: Predict-Then-Optimize differentiable decision layer
  computing the temperature-regularized Gibbs/Boltzmann expected solution
  `E[x(c)]` (or perturbed-optimizer relaxation) and its exact analytical
  Jacobian / vector-Jacobian product `vjp(c, cotangent)` for decision-focused
  end-to-end regret minimization.

Pure NumPy + OpenQML native IR/Autodiff (`openqml.ir`, `openqml.autodiff.adjoint_vjp`).
No top-level torch/jax/scipy/qiskit imports.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..autodiff.adjoint import AdjointPlan
from ..errors import ValidationError
from ..ir import Circuit, Hamiltonian, Parameter, PauliString

_VALID_RELAXATIONS = ("boltzmann", "perturbed")
_DIAG_CACHE_MAXSIZE = 128
_QUBO_DIAG_CACHE: OrderedDict[tuple[int, bytes, bytes, float], np.ndarray] = OrderedDict()


def _is_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _fwht(vec: np.ndarray) -> np.ndarray:
    """In-place-style Fast Walsh-Hadamard Transform of length 2^n."""
    arr = np.asarray(vec, dtype=np.float64).copy()
    n = arr.shape[0]
    h = 1
    while h < n:
        arr = arr.reshape(-1, 2 * h)
        a = arr[:, :h].copy()
        b = arr[:, h:]
        arr[:, :h] = a + b
        arr[:, h:] = a - b
        arr = arr.reshape(n)
        h <<= 1
    return arr


def _bitstrings_table(n: int) -> np.ndarray:
    """Return (2^n, n) binary array in big-endian qubit order (q0 MSB)."""
    dim = 1 << n
    out = np.empty((dim, n), dtype=np.float64)
    idx = np.arange(dim, dtype=np.int64)
    for col in range(n):
        out[:, col] = (idx >> (n - 1 - col)) & 1
    return out


def _build_linear_diagonal(linear: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Build exact linear cost diagonal c^T x + offset in O(2^n) vectorized steps."""
    n = linear.shape[0]
    out = np.empty(1 << n, dtype=np.float64)
    out[0] = offset
    for k in range(n):
        s = 1 << k
        c_q = float(linear[n - 1 - k])
        if c_q == 0.0:
            out[s : s << 1] = out[:s]
        else:
            out[s : s << 1] = out[:s] + c_q
    return out


def _build_qubo_diagonal(Q: np.ndarray, linear: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """Build exact QUBO cost diagonal x^T Q x + linear^T x + offset in O(2^n).

    Uses recursive doubling over qubits from LSB (q = n - 1) to MSB (q = 0)
    in big-endian computational-basis order:
        E[s + low] = E[low] + (Q[q, q] + linear[q]) + sum_{j > q} 2 Q[q, j] x_j
    Total arithmetic work is strictly O(2^n) with contiguous NumPy slice ops.
    """
    n = Q.shape[0]
    size = 1 << n
    energies = np.empty(size, dtype=np.float64)
    energies[0] = offset
    diag_plus_lin = np.diag(Q) + linear
    if n == 1:
        energies[1] = offset + diag_plus_lin[0]
        return energies

    two_Q = 2.0 * Q
    delta = np.empty(1 << (n - 1), dtype=np.float64)
    energies[1] = offset + diag_plus_lin[n - 1]
    for k in range(1, n):
        q = n - 1 - k
        s = 1 << k
        delta[0] = diag_plus_lin[q]
        for m in range(k):
            step = 1 << m
            w = float(two_Q[q, n - 1 - m])
            if w == 0.0:
                delta[step : step << 1] = delta[:step]
            else:
                delta[step : step << 1] = delta[:step] + w
        energies[s : s << 1] = energies[:s] + delta[:s]
    return energies


def _build_ising_diagonal(
    h: np.ndarray,
    J_edges: Sequence[tuple[int, int, float]],
    const: float = 0.0,
) -> np.ndarray:
    """Build exact Ising diagonal const + sum_i h_i z_i + sum_(i,j) J_ij z_i z_j in O(2^n)."""
    n = int(h.shape[0])
    Q = np.zeros((n, n), dtype=np.float64)
    lin = -2.0 * np.asarray(h, dtype=np.float64)
    offset = float(const) + float(np.sum(h))
    for i, j, j_val in J_edges:
        jv = float(j_val)
        Q[i, j] += 2.0 * jv
        Q[j, i] += 2.0 * jv
        lin[i] -= 2.0 * jv
        lin[j] -= 2.0 * jv
        offset += jv
    return _build_qubo_diagonal(Q, lin, offset)


def _array_bytes(arr: np.ndarray) -> bytes:
    if arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr.tobytes()
    return np.ascontiguousarray(arr, dtype=np.float64).tobytes()


def _cached_qubo_diagonal(Q: np.ndarray, linear: np.ndarray, offset: float) -> np.ndarray:
    """Return read-only cached O(2^n) QUBO diagonal keyed by matrix/vector bytes."""
    key = (int(Q.shape[0]), _array_bytes(Q), _array_bytes(linear), float(offset))
    cached = _QUBO_DIAG_CACHE.get(key)
    if cached is not None:
        _QUBO_DIAG_CACHE.move_to_end(key)
        return cached
    diag = _build_qubo_diagonal(Q, linear, offset)
    diag.flags.writeable = False
    _QUBO_DIAG_CACHE[key] = diag
    if len(_QUBO_DIAG_CACHE) > _DIAG_CACHE_MAXSIZE:
        _QUBO_DIAG_CACHE.popitem(last=False)
    return diag


def _apply_rx_mixer_inplace(state: np.ndarray, n: int, beta: float) -> None:
    """Apply prod_{q=0}^{n-1} exp(-i * beta * X_q) in-place via 2x2 butterflies."""
    c = float(np.cos(beta))
    s = -1j * float(np.sin(beta))
    if s == 0.0:
        if c < 0.0 and (n & 1):
            state *= -1.0
        return
    buf = np.empty(1 << (n - 1), dtype=np.complex128)
    for q in range(n):
        hi = 1 << q
        lo = 1 << (n - 1 - q)
        sv = state.reshape(hi, 2, lo)
        tmp = buf.reshape(hi, lo)
        np.copyto(tmp, sv[:, 0, :])
        s1 = sv[:, 1, :]
        sv[:, 0, :] = c * tmp + s * s1
        sv[:, 1, :] = s * tmp + c * s1


def _adjoint_rx_mixer_and_grad_inplace(
    psi: np.ndarray,
    lam: np.ndarray,
    n: int,
    beta: float,
) -> float:
    """Compute 2 * Im(<lam | sum_q X_q | psi>) and apply U_B(-beta) to psi and lam."""
    c = float(np.cos(beta))
    s_inv = 1j * float(np.sin(beta))
    has_rot = s_inv != 0.0
    buf_p = np.empty(1 << (n - 1), dtype=np.complex128) if has_rot else None
    buf_l = np.empty(1 << (n - 1), dtype=np.complex128) if has_rot else None
    grad_b = 0.0
    for q in range(n):
        hi = 1 << q
        lo = 1 << (n - 1 - q)
        pv = psi.reshape(hi, 2, lo)
        lv = lam.reshape(hi, 2, lo)
        p0, p1 = pv[:, 0, :], pv[:, 1, :]
        l0, l1 = lv[:, 0, :], lv[:, 1, :]
        grad_b += float(
            np.sum(l0.real * p1.imag - l0.imag * p1.real + l1.real * p0.imag - l1.imag * p0.real)
        )
        if has_rot:
            assert buf_p is not None and buf_l is not None
            tp = buf_p.reshape(hi, lo)
            tl = buf_l.reshape(hi, lo)
            np.copyto(tp, p0)
            np.copyto(tl, l0)
            pv[:, 0, :] = c * tp + s_inv * p1
            pv[:, 1, :] = s_inv * tp + c * p1
            lv[:, 0, :] = c * tl + s_inv * l1
            lv[:, 1, :] = s_inv * tl + c * l1
    if not has_rot and c < 0.0 and (n & 1):
        psi *= -1.0
        lam *= -1.0
    return 2.0 * grad_b


def _qaoa_statevector(
    n: int,
    phase_diag: np.ndarray,
    gammas: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    """Matrix-free QAOA statevector evolution in O(p * n * 2^n)."""
    size = 1 << n
    state = np.full(size, 1.0 / np.sqrt(size), dtype=np.complex128)
    for layer in range(len(gammas)):
        g = float(gammas[layer])
        if g != 0.0:
            state *= np.exp((-1j * g) * phase_diag)
        b = float(betas[layer])
        if b != 0.0:
            _apply_rx_mixer_inplace(state, n, b)
    return state


def _cvar_value_and_weights_sorted(
    probs: np.ndarray,
    energies: np.ndarray,
    order: np.ndarray,
    e_sorted: np.ndarray,
    alpha: float,
) -> tuple[float, np.ndarray]:
    """Compute exact CVaR_alpha value and diagonal weights using pre-sorted energies."""
    if alpha >= 1.0 - 1e-12:
        return float(np.dot(probs, energies)), energies
    p_sorted = probs[order]
    cum_p = np.cumsum(p_sorted)
    k_idx = int(np.searchsorted(cum_p, alpha, side="left"))
    k_idx = min(k_idx, len(e_sorted) - 1)
    e_k = float(e_sorted[k_idx])
    if k_idx > 0:
        cvar_val = e_k + float(np.sum(p_sorted[:k_idx] * (e_sorted[:k_idx] - e_k))) / alpha
    else:
        cvar_val = e_k

    diag_weights = np.full_like(energies, e_k)
    if k_idx > 0:
        diag_weights[order[:k_idx]] = e_k + (e_sorted[:k_idx] - e_k) / alpha
    return cvar_val, diag_weights


def _qaoa_expectation_and_grad(
    n: int,
    phase_diag: np.ndarray,
    gammas: np.ndarray,
    betas: np.ndarray,
    energies: np.ndarray,
    order: np.ndarray,
    e_sorted: np.ndarray,
    cvar_alpha: float,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-forward + 1-backward analytical adjoint pass for QAOA (gamma, beta)."""
    p = len(gammas)
    size = 1 << n
    psi = np.full(size, 1.0 / np.sqrt(size), dtype=np.complex128)
    phases: list[np.ndarray | None] = [None] * p

    for layer in range(p):
        g = float(gammas[layer])
        if g != 0.0:
            ph = np.exp((-1j * g) * phase_diag)
            psi *= ph
            phases[layer] = ph
        b = float(betas[layer])
        if b != 0.0:
            _apply_rx_mixer_inplace(psi, n, b)

    probs = psi.real * psi.real + psi.imag * psi.imag
    expected_energy = float(np.dot(probs, energies))
    cvar_val, diag_weights = _cvar_value_and_weights_sorted(
        probs, energies, order, e_sorted, cvar_alpha
    )

    lam = diag_weights * psi
    grad_gamma = np.zeros(p, dtype=np.float64)
    grad_beta = np.zeros(p, dtype=np.float64)

    for layer in range(p - 1, -1, -1):
        b = float(betas[layer])
        grad_beta[layer] = _adjoint_rx_mixer_and_grad_inplace(psi, lam, n, b)
        im_prod = lam.real * psi.imag - lam.imag * psi.real
        grad_gamma[layer] = 2.0 * float(np.dot(phase_diag, im_prod))
        if layer > 0:
            ph = phases[layer]
            if ph is not None:
                ph_conj = ph.conj()
                psi *= ph_conj
                lam *= ph_conj

    return cvar_val, expected_energy, grad_gamma, grad_beta, probs


def _bitwise_mean(weights: np.ndarray, n: int) -> np.ndarray:
    """Compute sum_x weights[x] * x in O(n * 2^n) without allocating a (2^n, n) table."""
    out = np.empty(n, dtype=np.float64)
    for q in range(n):
        out[q] = weights.reshape(1 << q, 2, 1 << (n - 1 - q))[:, 1, :].sum()
    return out


def _bitwise_mean_and_cov(probs: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact mean E[x] and covariance Cov(x) over {0,1}^n in O(n * 2^n)."""
    x_bar = _bitwise_mean(probs, n)
    cov = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        cov[i, i] = x_bar[i] * (1.0 - x_bar[i])
        rem = n - 1 - i
        if rem > 0:
            pi_1d = probs.reshape(1 << i, 2, 1 << rem)[:, 1, :].sum(axis=0)
            for j in range(i + 1, n):
                k = j - i - 1
                e_ij = pi_1d.reshape(1 << k, 2, 1 << (rem - 1 - k))[:, 1, :].sum()
                val = e_ij - x_bar[i] * x_bar[j]
                cov[i, j] = val
                cov[j, i] = val
    return x_bar, cov


@dataclass
class QUBOInstance:
    """Quadratic Unconstrained Binary Optimization instance: min_{x in {0,1}^n} x^T Q x + linear^T
    x + offset.
    """

    Q: np.ndarray
    linear: np.ndarray | None = None
    offset: float = 0.0
    name: str = ""
    problem_type: str = "qubo"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        raw_Q = np.asarray(self.Q)
        if raw_Q.dtype == bool or np.issubdtype(raw_Q.dtype, np.bool_):
            raise ValidationError("Q must contain real numbers, not booleans.")
        Q_arr = np.asarray(raw_Q, dtype=np.float64)
        if Q_arr.ndim != 2 or Q_arr.shape[0] != Q_arr.shape[1] or Q_arr.shape[0] < 1:
            raise ValidationError("Q must be a non-empty square 2D array.")
        if not np.all(np.isfinite(Q_arr)):
            raise ValidationError("Q must contain only finite values.")
        n = Q_arr.shape[0]
        self.Q = 0.5 * (Q_arr + Q_arr.T)

        if self.linear is None:
            self.linear = np.zeros(n, dtype=np.float64)
        else:
            raw_lin = np.asarray(self.linear)
            if raw_lin.dtype == bool or np.issubdtype(raw_lin.dtype, np.bool_):
                raise ValidationError("linear must contain real numbers, not booleans.")
            lin = np.asarray(raw_lin, dtype=np.float64)
            if lin.ndim != 1 or lin.shape[0] != n:
                raise ValidationError(f"linear must be a 1D array of length {n}.")
            if not np.all(np.isfinite(lin)):
                raise ValidationError("linear must contain only finite values.")
            self.linear = lin.copy()

        if (
            isinstance(self.offset, (bool, np.bool_))
            or not isinstance(self.offset, (int, float, np.integer, np.floating))
            or not np.isfinite(self.offset)
        ):
            raise ValidationError("offset must be a finite real number.")
        self.offset = float(self.offset)

    @property
    def num_vars(self) -> int:
        return int(self.Q.shape[0])

    @property
    def n_qubits(self) -> int:
        return int(self.Q.shape[0])

    @classmethod
    def from_maxcut(
        cls,
        weights: np.ndarray,
        *,
        name: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> QUBOInstance:
        """Construct a MaxCut QUBO (minimizing -Cut(x)) from a symmetric weight matrix."""
        raw_W = np.asarray(weights)
        if raw_W.dtype == bool or np.issubdtype(raw_W.dtype, np.bool_):
            raise ValidationError("weights must contain real numbers, not booleans.")
        W = np.asarray(raw_W, dtype=np.float64)
        if W.ndim != 2 or W.shape[0] != W.shape[1] or W.shape[0] < 2:
            raise ValidationError("weights must be a square 2D array with at least 2 nodes.")
        if not np.all(np.isfinite(W)):
            raise ValidationError("weights must contain only finite values.")
        W_sym = 0.5 * (W + W.T)
        np.fill_diagonal(W_sym, 0.0)
        degrees = np.sum(W_sym, axis=1)
        Q = W_sym.copy()
        np.fill_diagonal(Q, -degrees)
        return cls(
            Q=Q,
            linear=np.zeros(W_sym.shape[0], dtype=np.float64),
            offset=0.0,
            name=name,
            problem_type="maxcut",
            metadata=dict(metadata) if metadata else {},
        )

    @classmethod
    def from_edges(
        cls,
        n_nodes: int,
        edges: Sequence[tuple[int, int] | tuple[int, int, float]],
        *,
        name: str = "",
    ) -> QUBOInstance:
        """Construct a MaxCut QUBO from a sequence of (u, v) or (u, v, weight) edges."""
        if not _is_int(n_nodes) or n_nodes < 2:
            raise ValidationError("n_nodes must be an integer >= 2.")
        W = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for edge in edges:
            if len(edge) == 2:
                u, v = edge
                w = 1.0
            elif len(edge) == 3:
                u, v, w = edge
            else:
                raise ValidationError("Each edge must be (u, v) or (u, v, weight).")
            if not (_is_int(u) and _is_int(v)) or not (0 <= u < n_nodes and 0 <= v < n_nodes):
                raise ValidationError(f"Edge endpoints ({u}, {v}) out of range [0, {n_nodes}).")
            if u == v:
                continue
            if isinstance(w, (bool, np.bool_)) or not isinstance(
                w, (int, float, np.integer, np.floating)
            ):
                raise ValidationError("Edge weight must be a finite real number.")
            w_f = float(w)
            if not np.isfinite(w_f):
                raise ValidationError("Edge weight must be finite.")
            W[u, v] += w_f
            W[v, u] += w_f
        return cls.from_maxcut(W, name=name)

    def evaluate(self, x: np.ndarray) -> np.ndarray | float:
        """Evaluate x^T Q x + linear^T x + offset for a single vector or batch of binary vectors."""
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValidationError("x must contain only finite values.")
        n = self.num_vars
        if arr.ndim == 1:
            if arr.shape[0] != n:
                raise ValidationError(f"Expected bitstring of length {n}; got {arr.shape[0]}.")
            return float(arr @ self.Q @ arr + self.linear @ arr + self.offset)
        if arr.ndim == 2:
            if arr.shape[0] < 1 or arr.shape[1] != n:
                raise ValidationError(f"Expected shape (B>=1, {n}); got {arr.shape}.")
            quad = np.einsum("bi,ij,bj->b", arr, self.Q, arr)
            lin = arr @ self.linear
            return quad + lin + self.offset
        raise ValidationError("x must be a 1D or 2D array.")

    def to_ising(self) -> tuple[np.ndarray, list[tuple[int, int, float]], float]:
        """Convert QUBO to Ising parameters (h, J_edges, const) for z_i = 1 - 2 x_i."""
        q_diag = np.diag(self.Q)
        diag = q_diag + self.linear
        off_diag_sum = np.sum(self.Q, axis=1) - q_diag
        iu, ju = np.nonzero(np.triu(self.Q, k=1))
        if iu.size > 0:
            q_vals = self.Q[iu, ju]
            J_edges = [
                (int(i), int(j), 0.5 * float(v))
                for i, j, v in zip(iu.tolist(), ju.tolist(), q_vals.tolist(), strict=False)
            ]
            const_pair = 0.5 * float(np.sum(q_vals))
        else:
            J_edges = []
            const_pair = 0.0
        h = -0.5 * diag - 0.5 * off_diag_sum
        const = self.offset + 0.5 * float(np.sum(diag)) + const_pair
        return h, J_edges, const

    def _energy_scale_from_ising(
        self, h: np.ndarray, J_edges: Sequence[tuple[int, int, float]]
    ) -> float:
        terms = [float(np.sum(h**2))]
        if J_edges:
            terms.append(float(sum(j_val**2 for _, _, j_val in J_edges)))
        scale = float(np.sqrt(sum(terms) / max(1, self.num_vars)))
        return scale if scale > 1e-12 else 1.0

    def energy_scale(self) -> float:
        """Return a positive normalization scale for the Ising couplings/fields."""
        h, J_edges, _ = self.to_ising()
        return self._energy_scale_from_ising(h, J_edges)

    def to_hamiltonian(self, scale: float = 1.0) -> Hamiltonian:
        """Convert QUBO to an OpenQML `Hamiltonian` over I/Z PauliStrings."""
        if (
            isinstance(scale, (bool, np.bool_))
            or not isinstance(scale, (int, float, np.integer, np.floating))
            or not np.isfinite(scale)
            or scale <= 0.0
        ):
            raise ValidationError("scale must be finite and > 0.")
        n = self.num_vars
        h, J_edges, const = self.to_ising()
        terms: list[PauliString] = []
        if const != 0.0:
            terms.append(PauliString("I" * n, const / scale))
        for i in range(n):
            if abs(h[i]) > 1e-15:
                chars = ["I"] * n
                chars[i] = "Z"
                terms.append(PauliString("".join(chars), float(h[i]) / scale))
        for i, j, j_val in J_edges:
            if abs(j_val) > 1e-15:
                chars = ["I"] * n
                chars[i] = "Z"
                chars[j] = "Z"
                terms.append(PauliString("".join(chars), float(j_val) / scale))
        if not terms:
            terms.append(PauliString("I" * n, 0.0))
        return Hamiltonian(tuple(terms))

    def _all_energies_cached(self) -> np.ndarray:
        """Return read-only cached O(2^n) energy diagonal in big-endian order."""
        from ..compute.kernel import check_qubit_memory_budget

        n = self.num_vars
        check_qubit_memory_budget(
            n,
            exponent_scale=1,
            itemsize=8,
            copies=2,
            label="QUBO exact energy enumeration",
        )
        assert self.linear is not None
        return _cached_qubo_diagonal(self.Q, self.linear, self.offset)

    def all_energies(self) -> np.ndarray:
        """Vectorized O(2^n) evaluation of all 2^n bitstrings in big-endian order."""
        return self._all_energies_cached().copy()

    def exact_solve(self) -> tuple[np.ndarray, float]:
        """Return (best_bitstring, best_energy) via exact vectorized enumeration."""
        energies = self._all_energies_cached()
        best_idx = int(np.argmin(energies))
        n = self.num_vars
        bits = np.array([(best_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.int64)
        return bits, float(energies[best_idx])

    def extract_features(self) -> np.ndarray:
        """Extract a scale-aware 12-dimensional statistical feature vector."""
        n = self.num_vars
        h, J_edges, _ = self.to_ising()
        scale = self._energy_scale_from_ising(h, J_edges)
        h_norm = h / scale
        j_vals = np.array([val / scale for _, _, val in J_edges], dtype=np.float64)
        n_possible = max(1, n * (n - 1) // 2)
        density = len(J_edges) / n_possible

        if j_vals.size > 0:
            j_mean = float(np.mean(j_vals))
            j_std = float(np.std(j_vals))
            j_max = float(np.max(np.abs(j_vals)))
            pos_frac = float(np.mean(j_vals > 0.0))
        else:
            j_mean = j_std = j_max = pos_frac = 0.0

        h_mean = float(np.mean(h_norm))
        h_std = float(np.std(h_norm))
        h_max = float(np.max(np.abs(h_norm)))

        # Degree statistics on coupling magnitudes
        adj = np.zeros((n, n), dtype=np.float64)
        for i, j, val in J_edges:
            w = abs(val) / scale
            adj[i, j] = w
            adj[j, i] = w
        deg = np.sum(adj, axis=1)
        deg_mean = float(np.mean(deg))
        deg_std = float(np.std(deg))

        return np.array(
            [
                np.log1p(n) / 4.0,
                density,
                j_mean,
                j_std,
                j_max,
                pos_frac,
                h_mean,
                h_std,
                h_max,
                deg_mean,
                deg_std,
                np.log1p(scale),
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class QCOReport:
    """Unified report for QuantumNeuralCOSolver and DifferentiableQUBOLayer."""

    best_bitstring: np.ndarray | None = None
    best_energy: float = 0.0
    exact_energy: float | None = None
    exact_bitstring: np.ndarray | None = None
    approximation_ratio: float | None = None
    expected_approximation_ratio: float | None = None
    cvar_loss: float | None = None
    expected_energy: float | None = None
    expected_solution: np.ndarray | None = None
    jacobian: np.ndarray | None = None
    predicted_params: dict[str, np.ndarray] | None = None
    loss_history: list[float] = field(default_factory=list)
    regret_history: list[float] = field(default_factory=list)
    probabilities: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _approximation_ratio(energy: float, exact_energy: float, problem_type: str) -> float:
    """Compute approximation ratio in [0, 1] (for MaxCut or shifted QUBO)."""
    if energy <= exact_energy + 1e-12:
        return 1.0
    if problem_type == "maxcut":
        if exact_energy < -1e-12:
            return float(max(0.0, min(1.0, (-energy) / (-exact_energy))))
        if abs(exact_energy) <= 1e-12:
            return 1.0 if abs(energy) <= 1e-12 else 0.0
        return float(1.0 / (1.0 + max(0.0, energy - exact_energy) / max(abs(exact_energy), 1.0)))
    if exact_energy < -1e-12:
        return float(max(0.0, min(1.0, energy / exact_energy)))
    return float(1.0 / (1.0 + max(0.0, energy - exact_energy) / max(abs(exact_energy), 1.0)))


class QuantumNeuralCOSolver:
    """Amortized Meta-QAOA solver with classical hypernetwork + CVaR + analytical adjoint.

    Given a `QUBOInstance`, extracts structural features and predicts QAOA
    angles `(gamma, beta)` via a 2-layer MLP hypernetwork, evolves the QAOA
    statevector matrix-free with diagonal phase separators and bitwise RX
    mixers, and trains the hypernetwork jointly across a family of instances
    using CVaR expectation loss and exact 1-forward + 1-backward analytical
    adjoint gradients.
    """

    def __init__(
        self,
        n_layers: int = 2,
        *,
        hidden_dim: int = 32,
        cvar_alpha: float = 0.25,
        lr: float = 0.01,
        grad_clip: float | None = 5.0,
        seed: int | None = None,
    ) -> None:
        if not _is_int(n_layers) or n_layers < 1:
            raise ValidationError("n_layers must be an integer >= 1.")
        if not _is_int(hidden_dim) or hidden_dim < 1:
            raise ValidationError("hidden_dim must be an integer >= 1.")
        if (
            isinstance(cvar_alpha, (bool, np.bool_))
            or not isinstance(cvar_alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(cvar_alpha)
            or not (0.0 < cvar_alpha <= 1.0)
        ):
            raise ValidationError("cvar_alpha must be in (0, 1].")
        if (
            isinstance(lr, (bool, np.bool_))
            or not isinstance(lr, (int, float, np.integer, np.floating))
            or not np.isfinite(lr)
            or lr <= 0.0
        ):
            raise ValidationError("lr must be finite and > 0.")
        if grad_clip is not None and (
            isinstance(grad_clip, (bool, np.bool_))
            or not isinstance(grad_clip, (int, float, np.integer, np.floating))
            or not np.isfinite(grad_clip)
            or grad_clip <= 0.0
        ):
            raise ValidationError("grad_clip must be None or finite and > 0.")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or int(seed) < 0
        ):
            raise ValidationError(f"seed must be None or a non-negative integer; got {seed!r}.")

        self.n_layers = int(n_layers)
        self.hidden_dim = int(hidden_dim)
        self.cvar_alpha = float(cvar_alpha)
        self.lr = float(lr)
        self.grad_clip = grad_clip
        self.seed = seed

        self._rng = np.random.default_rng(seed)
        self.feature_dim = 12
        out_dim = 2 * self.n_layers

        # Classical hypernetwork weights: MLP(12 -> hidden_dim -> 2 * n_layers)
        self.W1 = self._rng.normal(0.0, 0.15, size=(self.hidden_dim, self.feature_dim))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W2 = self._rng.normal(0.0, 0.05, size=(out_dim, self.hidden_dim))

        # Initialize bias b2 to a smooth linear QAOA annealing ramp (avoids barren plateaus)
        p = self.n_layers
        gamma_init = np.array([0.3 + 0.5 * (layer + 1) / p for layer in range(p)], dtype=np.float64)
        beta_init = np.array(
            [-0.6 * (1.0 - layer / max(1, p)) - 0.15 for layer in range(p)], dtype=np.float64
        )
        self.b2 = np.concatenate([gamma_init, beta_init])

        # Adam state
        self._adam_step = 0
        self._adam_m = [np.zeros_like(w) for w in self._params_list()]
        self._adam_v = [np.zeros_like(w) for w in self._params_list()]

        # Cache compiled QAOA circuits, AdjointPlans, and precomputed instance data
        self._circuit_cache: dict[
            tuple[int, bytes, bytes, float],
            tuple[Circuit, tuple[str, ...], Hamiltonian, float],
        ] = {}
        self._plan_cache: dict[tuple[int, bytes, bytes, float], AdjointPlan] = {}
        self._instance_data_cache: dict[
            tuple[int, bytes, bytes, float],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, np.ndarray],
        ] = {}

    def _params_list(self) -> list[np.ndarray]:
        return [self.W1, self.b1, self.W2, self.b2]

    def _predict_with_cache(self, feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = self.W1 @ feat + self.b1
        h = np.tanh(z1)
        theta = self.W2 @ h + self.b2
        return theta, h, feat

    def predict_angles(self, instance: QUBOInstance) -> tuple[np.ndarray, np.ndarray]:
        """Predict QAOA angles (gamma, beta) for a QUBOInstance."""
        if not isinstance(instance, QUBOInstance):
            raise ValidationError("instance must be a QUBOInstance.")
        feat = instance.extract_features()
        theta, _, _ = self._predict_with_cache(feat)
        return theta[: self.n_layers].copy(), theta[self.n_layers :].copy()

    @staticmethod
    def _instance_cache_key(instance: QUBOInstance) -> tuple[int, bytes, bytes, float]:
        assert instance.linear is not None
        return (
            instance.num_vars,
            _array_bytes(instance.Q),
            _array_bytes(instance.linear),
            float(instance.offset),
        )

    def _get_instance_data(
        self, instance: QUBOInstance
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, np.ndarray]:
        """Return cached (energies, phase_diag, order, e_sorted, exact_idx, exact_energy, feat)."""
        key = self._instance_cache_key(instance)
        cached = self._instance_data_cache.get(key)
        if cached is not None:
            return cached

        energies = instance._all_energies_cached()
        h, J_edges, const = instance.to_ising()
        scale = instance._energy_scale_from_ising(h, J_edges)
        phase_diag = (energies - const) / scale
        phase_diag.flags.writeable = False

        order = np.argsort(energies, kind="mergesort")
        e_sorted = energies[order]
        exact_idx = int(order[0])
        exact_energy = float(e_sorted[0])
        feat = instance.extract_features()

        entry = (energies, phase_diag, order, e_sorted, exact_idx, exact_energy, feat)
        if len(self._instance_data_cache) >= 128:
            self._instance_data_cache.pop(next(iter(self._instance_data_cache)))
        self._instance_data_cache[key] = entry
        return entry

    def _build_qaoa_circuit(
        self, instance: QUBOInstance
    ) -> tuple[Circuit, tuple[str, ...], Hamiltonian, float]:
        key = self._instance_cache_key(instance)
        if key in self._circuit_cache:
            return self._circuit_cache[key]

        n = instance.num_vars
        h, J_edges, _ = instance.to_ising()
        scale = instance._energy_scale_from_ising(h, J_edges)

        gammas = [Parameter(f"gamma_{layer}") for layer in range(self.n_layers)]
        betas = [Parameter(f"beta_{layer}") for layer in range(self.n_layers)]
        param_names = tuple(p.name for p in gammas + betas)

        circuit = Circuit(n)
        for q in range(n):
            circuit = circuit.h(q)

        for layer in range(self.n_layers):
            g_l = gammas[layer]
            b_l = betas[layer]
            for i in range(n):
                coeff = float(h[i]) / scale
                if abs(coeff) > 1e-15:
                    circuit = circuit.rz(2.0 * coeff * g_l, i)
            for i, j, j_val in J_edges:
                coeff = float(j_val) / scale
                if abs(coeff) > 1e-15:
                    circuit = circuit.rzz(2.0 * coeff * g_l, i, j)
            for i in range(n):
                circuit = circuit.rx(2.0 * b_l, i)

        used_params = set(circuit.parameters)
        active_names = tuple(name for name in param_names if name in used_params)
        hamiltonian = instance.to_hamiltonian(scale=1.0)
        entry = (circuit, active_names, hamiltonian, scale)
        if len(self._circuit_cache) >= 128:
            self._circuit_cache.pop(next(iter(self._circuit_cache)))
        self._circuit_cache[key] = entry
        return entry

    def _cvar_value_and_hamiltonian(
        self, probs: np.ndarray, energies: np.ndarray, alpha: float
    ) -> tuple[float, Hamiltonian]:
        """Compute exact CVaR_alpha value and its Pauli-Z Hamiltonian via FWHT."""
        n = int(round(np.log2(energies.shape[0])))
        if alpha >= 1.0 - 1e-12:
            cvar_val = float(np.dot(probs, energies))
            diag_weights = energies
        else:
            order = np.argsort(energies, kind="mergesort")
            e_sorted = energies[order]
            cvar_val, diag_weights = _cvar_value_and_weights_sorted(
                probs, energies, order, e_sorted, alpha
            )

        coeffs = _fwht(diag_weights) / float(1 << n)
        terms: list[PauliString] = []
        for mask in range(1 << n):
            c = float(coeffs[mask])
            if abs(c) > 1e-13:
                word = "".join("Z" if (mask >> (n - 1 - q)) & 1 else "I" for q in range(n))
                terms.append(PauliString(word, c))
        if not terms:
            terms.append(PauliString("I" * n, 0.0))
        return cvar_val, Hamiltonian(tuple(terms))

    def _instance_loss_and_grad(
        self, instance: QUBOInstance, cvar_alpha: float
    ) -> tuple[float, float, list[np.ndarray]]:
        """Evaluate CVaR loss, expected energy, and hypernetwork parameter gradients."""
        energies, phase_diag, order, e_sorted, _, _, feat = self._get_instance_data(instance)
        theta, h_act, _ = self._predict_with_cache(feat)
        gamma = theta[: self.n_layers]
        beta = theta[self.n_layers :]

        cvar_val, expected_energy, grad_gamma, grad_beta, _ = _qaoa_expectation_and_grad(
            instance.num_vars,
            phase_diag,
            gamma,
            beta,
            energies,
            order,
            e_sorted,
            cvar_alpha,
        )
        grad_theta = np.concatenate([grad_gamma, grad_beta])

        # Backprop through 2-layer tanh MLP hypernetwork
        d_W2 = np.outer(grad_theta, h_act)
        d_b2 = grad_theta.copy()
        d_h = self.W2.T @ grad_theta
        d_z1 = d_h * (1.0 - h_act**2)
        d_W1 = np.outer(d_z1, feat)
        d_b1 = d_z1.copy()

        return cvar_val, expected_energy, [d_W1, d_b1, d_W2, d_b2]

    def _adam_update(self, grads: list[np.ndarray]) -> None:
        if self.grad_clip is not None:
            total_norm = float(np.sqrt(sum(float(np.sum(g**2)) for g in grads)))
            if total_norm > self.grad_clip:
                scale = self.grad_clip / (total_norm + 1e-12)
                grads = [g * scale for g in grads]

        self._adam_step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        params = self._params_list()
        for idx, (param, grad) in enumerate(zip(params, grads, strict=False)):
            self._adam_m[idx] = beta1 * self._adam_m[idx] + (1.0 - beta1) * grad
            self._adam_v[idx] = beta2 * self._adam_v[idx] + (1.0 - beta2) * (grad**2)
            m_hat = self._adam_m[idx] / (1.0 - beta1**self._adam_step)
            v_hat = self._adam_v[idx] / (1.0 - beta2**self._adam_step)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit_amortized(
        self,
        instances: Sequence[QUBOInstance],
        *,
        epochs: int = 40,
        batch_size: int | None = None,
        cvar_alpha: float | None = None,
    ) -> QCOReport:
        """Jointly train the classical hypernetwork across a family of QUBOInstances."""
        if not instances:
            raise ValidationError("instances must be a non-empty sequence of QUBOInstance.")
        for inst in instances:
            if not isinstance(inst, QUBOInstance):
                raise ValidationError("All elements of instances must be QUBOInstance.")
        if not _is_int(epochs) or epochs < 1:
            raise ValidationError("epochs must be an integer >= 1.")
        if batch_size is not None and (not _is_int(batch_size) or batch_size < 1):
            raise ValidationError("batch_size must be None or an integer >= 1.")

        if cvar_alpha is not None and (
            isinstance(cvar_alpha, (bool, np.bool_))
            or not isinstance(cvar_alpha, (int, float, np.integer, np.floating))
        ):
            raise ValidationError("cvar_alpha must be a real number in (0, 1].")
        alpha = self.cvar_alpha if cvar_alpha is None else float(cvar_alpha)
        if not np.isfinite(alpha) or not (0.0 < alpha <= 1.0):
            raise ValidationError("cvar_alpha must be in (0, 1].")

        n_inst = len(instances)
        bs = n_inst if batch_size is None else min(int(batch_size), n_inst)
        loss_history: list[float] = []

        for _ in range(epochs):
            perm = self._rng.permutation(n_inst)
            epoch_losses: list[float] = []
            for start in range(0, n_inst, bs):
                batch_idx = perm[start : start + bs]
                acc_grads = [np.zeros_like(p) for p in self._params_list()]
                for idx in batch_idx:
                    cvar_val, _, grads = self._instance_loss_and_grad(instances[int(idx)], alpha)
                    epoch_losses.append(cvar_val)
                    for g_idx in range(len(acc_grads)):
                        acc_grads[g_idx] += grads[g_idx]
                inv_b = 1.0 / len(batch_idx)
                self._adam_update([g * inv_b for g in acc_grads])
            loss_history.append(float(np.mean(epoch_losses)))

        return QCOReport(
            cvar_loss=loss_history[-1],
            loss_history=loss_history,
            metadata={"epochs": epochs, "num_instances": n_inst, "cvar_alpha": alpha},
        )

    def solve(
        self,
        instance: QUBOInstance,
        *,
        n_shots: int = 256,
        seed: int | None = None,
    ) -> QCOReport:
        """Predict QAOA angles for `instance`, sample solutions, and compute approximation ratio."""
        if not isinstance(instance, QUBOInstance):
            raise ValidationError("instance must be a QUBOInstance.")
        if not _is_int(n_shots) or n_shots < 1:
            raise ValidationError("n_shots must be an integer >= 1.")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or int(seed) < 0
        ):
            raise ValidationError(f"seed must be None or a non-negative integer; got {seed!r}.")

        energies, phase_diag, order, e_sorted, exact_idx, exact_energy, feat = (
            self._get_instance_data(instance)
        )
        theta, _, _ = self._predict_with_cache(feat)
        gamma = theta[: self.n_layers].copy()
        beta = theta[self.n_layers :].copy()

        n = instance.num_vars
        sv = _qaoa_statevector(n, phase_diag, gamma, beta)
        probs = sv.real * sv.real + sv.imag * sv.imag
        probs = probs / np.sum(probs)

        expected_energy = float(np.dot(probs, energies))

        # Sample n_shots bitstrings from the QAOA output distribution
        rng = np.random.default_rng(self.seed if seed is None else seed)
        sampled_indices = rng.choice(len(probs), size=int(n_shots), p=probs)
        sampled_energies = energies[sampled_indices]
        best_pos = int(np.argmin(sampled_energies))
        best_idx = int(sampled_indices[best_pos])
        best_energy = float(sampled_energies[best_pos])

        best_bitstring = np.array([(best_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.int64)
        exact_bits = np.array([(exact_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.int64)

        ar_best = _approximation_ratio(best_energy, exact_energy, instance.problem_type)
        ar_expected = _approximation_ratio(expected_energy, exact_energy, instance.problem_type)

        cvar_val, _ = _cvar_value_and_weights_sorted(
            probs, energies, order, e_sorted, self.cvar_alpha
        )

        return QCOReport(
            best_bitstring=best_bitstring,
            best_energy=best_energy,
            exact_energy=exact_energy,
            exact_bitstring=exact_bits,
            approximation_ratio=ar_best,
            expected_approximation_ratio=ar_expected,
            cvar_loss=cvar_val,
            expected_energy=expected_energy,
            predicted_params={"gamma": gamma, "beta": beta},
            probabilities=probs,
            metadata={"n_shots": int(n_shots), "n_layers": self.n_layers},
        )


class DifferentiableQUBOLayer:
    """Predict-Then-Optimize differentiable QUBO decision layer.

    Given a continuous predicted cost vector `c` and optional quadratic coupling
    matrix `Q`, computes the smoothed expected binary decision `E[x(c)]` under
    the temperature-regularized Boltzmann/Gibbs distribution (or perturbed
    optimizers) and its exact analytical Jacobian / VJP `vjp(c, cotangent)` for
    end-to-end regret minimization.
    """

    def __init__(
        self,
        Q: np.ndarray | None = None,
        *,
        temperature: float = 0.5,
        method: str = "boltzmann",
        n_samples: int = 256,
        seed: int | None = None,
        max_cache_size: int = 64,
    ) -> None:
        if (
            isinstance(temperature, (bool, np.bool_))
            or not isinstance(temperature, (int, float, np.integer, np.floating))
            or not np.isfinite(temperature)
            or temperature <= 0.0
        ):
            raise ValidationError("temperature must be finite and > 0.")
        if method not in _VALID_RELAXATIONS:
            raise ValidationError(f"method must be one of {_VALID_RELAXATIONS}; got {method!r}.")
        if not _is_int(n_samples) or n_samples < 1:
            raise ValidationError("n_samples must be an integer >= 1.")
        if seed is not None and (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or int(seed) < 0
        ):
            raise ValidationError(f"seed must be None or a non-negative integer; got {seed!r}.")

        self.temperature = float(temperature)
        self.method = method
        if not _is_int(max_cache_size) or int(max_cache_size) < 1:
            raise ValidationError("max_cache_size must be an integer >= 1.")
        self.n_samples = int(n_samples)
        self.seed = seed
        self.max_cache_size = int(max_cache_size)

        if Q is not None:
            raw_Q = np.asarray(Q.detach().cpu().numpy() if hasattr(Q, "detach") else Q)
            if raw_Q.dtype == bool or np.issubdtype(raw_Q.dtype, np.bool_):
                raise ValidationError("Q must contain real numbers, not booleans.")
            Q_arr = np.asarray(raw_Q, dtype=np.float64)
            if Q_arr.ndim != 2 or Q_arr.shape[0] != Q_arr.shape[1] or Q_arr.shape[0] < 1:
                raise ValidationError("Q must be a non-empty square 2D array.")
            if not np.all(np.isfinite(Q_arr)):
                raise ValidationError("Q must contain only finite values.")
            self.Q: np.ndarray | None = 0.5 * (Q_arr + Q_arr.T)
        else:
            self.Q = None

        self._table_cache: dict[int, np.ndarray] = {}
        self._quad_cache: OrderedDict[tuple[int, bytes], np.ndarray] = OrderedDict()

    def _get_table(self, n: int) -> np.ndarray:
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            n,
            exponent_scale=1,
            itemsize=8 * max(1, n),
            copies=2,
            label="Exact Boltzmann relaxation",
        )
        if n not in self._table_cache:
            self._table_cache[n] = _bitstrings_table(n)
        return self._table_cache[n]

    def _get_quad_diag(self, n: int, Q_mat: np.ndarray) -> np.ndarray:
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            n, exponent_scale=1, itemsize=8, copies=2, label="Exact Boltzmann relaxation"
        )
        key = (n, _array_bytes(Q_mat))
        cached = self._quad_cache.get(key)
        if cached is not None:
            self._quad_cache.move_to_end(key)
            return cached
        quad = _build_qubo_diagonal(Q_mat, np.zeros(n, dtype=np.float64), 0.0)
        quad.flags.writeable = False
        self._quad_cache[key] = quad
        while len(self._quad_cache) > self.max_cache_size:
            self._quad_cache.popitem(last=False)
        return quad

    def _resolve_Q(self, n: int, Q: np.ndarray | None) -> np.ndarray:
        if Q is not None:
            raw_Q = np.asarray(Q.detach().cpu().numpy() if hasattr(Q, "detach") else Q)
            if raw_Q.dtype == bool or np.issubdtype(raw_Q.dtype, np.bool_):
                raise ValidationError("Q must contain real numbers, not booleans.")
            Q_arr = np.asarray(raw_Q, dtype=np.float64)
            if Q_arr.shape != (n, n):
                raise ValidationError(f"Q must have shape ({n}, {n}); got {Q_arr.shape}.")
            if not np.all(np.isfinite(Q_arr)):
                raise ValidationError("Q must contain only finite values.")
            return 0.5 * (Q_arr + Q_arr.T)
        if self.Q is not None:
            if self.Q.shape != (n, n):
                raise ValidationError(
                    f"Configured Q has shape {self.Q.shape}, expected ({n}, {n})."
                )
            return self.Q
        return np.zeros((n, n), dtype=np.float64)

    def _boltzmann_stats(
        self, c: np.ndarray, Q_mat: np.ndarray, offset: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact Gibbs probabilities, expected x, covariance Jacobian, and energies."""
        n = c.shape[0]
        quad = self._get_quad_diag(n, Q_mat)
        energies = quad + _build_linear_diagonal(c, offset)

        shifted_e = energies - np.min(energies)
        with np.errstate(over="ignore", divide="ignore"):
            logits = -shifted_e / self.temperature
        weights = np.exp(np.clip(logits, -745.0, 0.0))
        probs = weights / np.sum(weights)

        x_bar, cov = _bitwise_mean_and_cov(probs, n)
        eff_temp = max(self.temperature, 1e-300)
        jacobian = np.where(cov == 0.0, 0.0, -cov / eff_temp)
        return probs, x_bar, jacobian, energies

    def _perturbed_stats(
        self, c: np.ndarray, Q_mat: np.ndarray, offset: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Perturbed-optimizer relaxation via Gumbel/Gaussian noise + exact enumeration."""
        n = c.shape[0]
        X = self._get_table(n)
        quad = self._get_quad_diag(n, Q_mat)
        base_energies = quad + _build_linear_diagonal(c, offset)

        rng = np.random.default_rng(self.seed)
        eps = rng.normal(0.0, 1.0, size=(self.n_samples, n))
        perturbed_c = c[None, :] + self.temperature * eps
        # (n_samples, 2^n)
        pert_energies = perturbed_c @ X.T + quad[None, :] + offset
        best_idx = np.argmin(pert_energies, axis=1)
        X_opt = X[best_idx]  # (n_samples, n)

        x_bar = np.mean(X_opt, axis=0)
        # Stein's lemma estimator: d E[x*(c + tau * eps)] / dc = E[x* eps^T] / tau
        numer = X_opt.T @ eps
        denom = max(self.n_samples * self.temperature, 1e-300)
        jacobian = np.where(numer == 0.0, 0.0, numer / denom)
        return x_bar, jacobian, base_energies, best_idx, eps

    def forward(
        self,
        c: np.ndarray,
        Q: np.ndarray | None = None,
        offset: float = 0.0,
    ) -> QCOReport:
        """Compute smoothed expected solution E[x(c)] and return a `QCOReport`."""
        raw_c = np.asarray(c.detach().cpu().numpy() if hasattr(c, "detach") else c)
        if raw_c.dtype == bool or np.issubdtype(raw_c.dtype, np.bool_):
            raise ValidationError("c must contain real numbers, not booleans.")
        c_arr = np.asarray(raw_c, dtype=np.float64)
        if c_arr.ndim != 1 or c_arr.shape[0] < 1:
            raise ValidationError("c must be a non-empty 1D cost vector.")
        if not np.all(np.isfinite(c_arr)):
            raise ValidationError("c must contain only finite values.")
        if (
            isinstance(offset, (bool, np.bool_))
            or not isinstance(offset, (int, float, np.integer, np.floating))
            or not np.isfinite(offset)
        ):
            raise ValidationError("offset must be finite.")

        n = c_arr.shape[0]
        Q_mat = self._resolve_Q(n, Q)

        if self.method == "boltzmann":
            probs, x_bar, jac, energies = self._boltzmann_stats(c_arr, Q_mat, float(offset))
            best_idx = int(np.argmin(energies))
            best_bits = np.array([(best_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.int64)
            best_energy = float(energies[best_idx])
            expected_energy = float(np.dot(probs, energies))
        else:
            x_bar, jac, energies, sample_idx, _ = self._perturbed_stats(c_arr, Q_mat, float(offset))
            probs = None
            best_idx = int(np.argmin(energies))
            best_bits = np.array([(best_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.int64)
            best_energy = float(energies[best_idx])
            expected_energy = float(np.mean(energies[sample_idx]))

        return QCOReport(
            best_bitstring=best_bits,
            best_energy=best_energy,
            expected_energy=expected_energy,
            expected_solution=x_bar,
            jacobian=jac,
            probabilities=probs,
            metadata={"temperature": self.temperature, "method": self.method},
        )

    def __call__(
        self,
        c: np.ndarray,
        Q: np.ndarray | None = None,
        offset: float = 0.0,
    ) -> QCOReport:
        return self.forward(c, Q=Q, offset=offset)

    def jacobian(
        self,
        c: np.ndarray,
        Q: np.ndarray | None = None,
        offset: float = 0.0,
    ) -> np.ndarray:
        """Return the (n, n) Jacobian d E[x(c)] / d c."""
        report = self.forward(c, Q=Q, offset=offset)
        assert report.jacobian is not None
        return report.jacobian

    def vjp(
        self,
        c: np.ndarray,
        cotangent: np.ndarray,
        Q: np.ndarray | None = None,
        offset: float = 0.0,
    ) -> np.ndarray:
        """Compute Vector-Jacobian Product J(c)^T @ cotangent for single or batched inputs."""
        raw_c = np.asarray(c.detach().cpu().numpy() if hasattr(c, "detach") else c)
        raw_v = np.asarray(
            cotangent.detach().cpu().numpy() if hasattr(cotangent, "detach") else cotangent
        )
        if (
            raw_c.dtype == bool
            or np.issubdtype(raw_c.dtype, np.bool_)
            or raw_v.dtype == bool
            or np.issubdtype(raw_v.dtype, np.bool_)
        ):
            raise ValidationError("c and cotangent must contain real numbers, not booleans.")
        c_arr = np.asarray(raw_c, dtype=np.float64)
        v_arr = np.asarray(raw_v, dtype=np.float64)
        if c_arr.shape != v_arr.shape:
            raise ValidationError(
                f"cotangent shape {v_arr.shape} must match c shape {c_arr.shape}."
            )
        if not np.all(np.isfinite(c_arr)) or not np.all(np.isfinite(v_arr)):
            raise ValidationError("c and cotangent must contain only finite values.")

        if c_arr.ndim == 1:
            jac = self.jacobian(c_arr, Q=Q, offset=offset)
            return jac.T @ v_arr
        if c_arr.ndim == 2:
            if c_arr.shape[0] < 1 or c_arr.shape[1] < 1:
                raise ValidationError("c must be a non-empty 2D array.")
            grads = np.empty_like(c_arr)
            for idx in range(c_arr.shape[0]):
                jac = self.jacobian(c_arr[idx], Q=Q, offset=offset)
                grads[idx] = jac.T @ v_arr[idx]
            return grads
        raise ValidationError("c and cotangent must be 1D or 2D arrays.")

    def regret(
        self,
        c_pred: np.ndarray,
        c_true: np.ndarray,
        Q: np.ndarray | None = None,
        offset: float = 0.0,
    ) -> tuple[float, float, np.ndarray]:
        """Compute discrete decision regret, smooth surrogate regret, and grad w.r.t. c_pred.

        Returns:
            (discrete_regret, smooth_regret, grad_c_pred)
        """
        raw_cp = np.asarray(c_pred)
        raw_ct = np.asarray(c_true)
        if (
            raw_cp.dtype == bool
            or np.issubdtype(raw_cp.dtype, np.bool_)
            or raw_ct.dtype == bool
            or np.issubdtype(raw_ct.dtype, np.bool_)
        ):
            raise ValidationError("c_pred and c_true must contain real numbers, not booleans.")
        c_p = np.asarray(raw_cp, dtype=np.float64)
        c_t = np.asarray(raw_ct, dtype=np.float64)
        if c_p.ndim != 1 or c_p.shape != c_t.shape:
            raise ValidationError("c_pred and c_true must be 1D arrays of the same length.")
        if not np.all(np.isfinite(c_p)) or not np.all(np.isfinite(c_t)):
            raise ValidationError("c_pred and c_true must contain only finite values.")
        if (
            isinstance(offset, (bool, np.bool_))
            or not isinstance(offset, (int, float, np.integer, np.floating))
            or not np.isfinite(offset)
        ):
            raise ValidationError("offset must be finite.")

        n = c_p.shape[0]
        Q_mat = self._resolve_Q(n, Q)
        off_f = float(offset)

        quad = self._get_quad_diag(n, Q_mat)
        e_true_all = quad + _build_linear_diagonal(c_t, off_f)
        e_opt = float(np.min(e_true_all))

        if self.method == "boltzmann":
            e_pred_all = quad + _build_linear_diagonal(c_p, off_f)
            best_idx = int(np.argmin(e_pred_all))
            e_disc_under_true = float(e_true_all[best_idx])
            discrete_regret = e_disc_under_true - e_opt

            shifted_e = e_pred_all - float(e_pred_all[best_idx])
            with np.errstate(over="ignore", divide="ignore"):
                logits = -shifted_e / self.temperature
            weights = np.exp(np.clip(logits, -745.0, 0.0))
            probs = weights / np.sum(weights)

            x_bar = _bitwise_mean(probs, n)
            e_expected_true = float(np.dot(probs, e_true_all))
            smooth_regret = e_expected_true - e_opt
            w_centered = probs * (e_true_all - e_expected_true)
            numer = -(_bitwise_mean(w_centered, n) - x_bar * float(np.sum(w_centered)))
            eff_temp = max(self.temperature, 1e-300)
            grad_c_pred = np.where(numer == 0.0, 0.0, numer / eff_temp)
        else:
            _, _, base_energies, sample_idx, eps = self._perturbed_stats(c_p, Q_mat, off_f)
            best_idx = int(np.argmin(base_energies))
            e_disc_under_true = float(e_true_all[best_idx])
            discrete_regret = e_disc_under_true - e_opt

            e_true_samples = e_true_all[sample_idx]
            e_expected_true = float(np.mean(e_true_samples))
            smooth_regret = e_expected_true - e_opt
            centered_e = e_true_samples - e_expected_true
            numer = centered_e @ eps
            denom = max(self.n_samples * self.temperature, 1e-300)
            grad_c_pred = np.where(numer == 0.0, 0.0, numer / denom)

        return discrete_regret, smooth_regret, grad_c_pred


__all__ = [
    "QUBOInstance",
    "QCOReport",
    "QuantumNeuralCOSolver",
    "DifferentiableQUBOLayer",
]
