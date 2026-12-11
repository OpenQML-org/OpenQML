"""Quantum-Neural Combinatorial Optimization & Differentiable Decision Learning.

Implements:
- `QUBOInstance`: Quadratic Unconstrained Binary Optimization problem container
  with MaxCut constructors, exact vectorized brute-force solver, Ising/Hamiltonian
  conversion (`openqml.ir.Hamiltonian`), and graph/instance statistical feature
  extraction.
- `QCOReport`: Structured result and telemetry container for QCO solving,
  amortized meta-training, and differentiable decision layers.
- `QuantumNeuralCOSolver`: Amortized Meta-QAOA solver combining instance feature
  encoding, a classical 2-layer MLP hypernetwork predicting QAOA angles
  `(gamma, beta)`, OpenQML native IR circuits (`rzz`, `rz`, `rx`), CVaR
  expectation loss, and exact end-to-end parameter gradients via
  `openqml.autodiff.adjoint_vjp`.
- `DifferentiableQUBOLayer`: Predict-Then-Optimize differentiable decision layer
  computing the temperature-regularized Gibbs/Boltzmann expected solution
  `E[x(c)]` (or perturbed-optimizer relaxation) and its exact analytical
  Jacobian / vector-Jacobian product `vjp(c, cotangent)` for decision-focused
  end-to-end regret minimization.

Pure NumPy + OpenQML native IR/Autodiff (`openqml.ir`, `openqml.autodiff.adjoint_vjp`).
No top-level torch/jax/scipy/qiskit imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..autodiff.adjoint import AdjointPlan, adjoint_vjp
from ..errors import ValidationError
from ..ir import Circuit, Hamiltonian, Parameter, PauliString
from ..sim import statevector

_VALID_RELAXATIONS = ("boltzmann", "perturbed")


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
    idx = np.arange(1 << n, dtype=np.int64)[:, None]
    shifts = np.arange(n - 1, -1, -1, dtype=np.int64)[None, :]
    return ((idx >> shifts) & 1).astype(np.float64)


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
        n = self.num_vars
        diag = np.diag(self.Q) + self.linear
        J_edges: list[tuple[int, int, float]] = []
        off_diag_sum = np.zeros(n, dtype=np.float64)
        const_pair = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                q_ij = float(self.Q[i, j])
                if q_ij != 0.0:
                    J_edges.append((i, j, 0.5 * q_ij))
                    off_diag_sum[i] += q_ij
                    off_diag_sum[j] += q_ij
                    const_pair += 0.5 * q_ij
        h = -0.5 * diag - 0.5 * off_diag_sum
        const = self.offset + 0.5 * float(np.sum(diag)) + const_pair
        return h, J_edges, const

    def energy_scale(self) -> float:
        """Return a positive normalization scale for the Ising couplings/fields."""
        h, J_edges, _ = self.to_ising()
        terms = [float(np.sum(h**2))]
        if J_edges:
            terms.append(float(sum(j_val**2 for _, _, j_val in J_edges)))
        scale = float(np.sqrt(sum(terms) / max(1, self.num_vars)))
        return scale if scale > 1e-12 else 1.0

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

    def all_energies(self) -> np.ndarray:
        """Vectorized evaluation of all 2^n bitstrings in big-endian order."""
        n = self.num_vars
        if n > 18:
            raise ValidationError("Exact enumeration is restricted to num_vars <= 18.")
        X = _bitstrings_table(n)
        return np.asarray(self.evaluate(X), dtype=np.float64)

    def exact_solve(self) -> tuple[np.ndarray, float]:
        """Return (best_bitstring, best_energy) via exact vectorized enumeration."""
        energies = self.all_energies()
        best_idx = int(np.argmin(energies))
        n = self.num_vars
        bits = np.array([(best_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.int64)
        return bits, float(energies[best_idx])

    def extract_features(self) -> np.ndarray:
        """Extract a scale-aware 12-dimensional statistical feature vector."""
        n = self.num_vars
        h, J_edges, _ = self.to_ising()
        scale = self.energy_scale()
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
    """Amortized Meta-QAOA solver with classical hypernetwork + CVaR + adjoint_vjp.

    Given a `QUBOInstance`, extracts structural features and predicts QAOA
    angles `(gamma, beta)` via a 2-layer MLP hypernetwork, builds a parameterized
    OpenQML QAOA circuit (`rzz`, `rz`, `rx`), and trains the hypernetwork
    jointly across a family of instances using CVaR expectation loss and exact
    analytical gradients from `openqml.autodiff.adjoint_vjp`.
    """

    def __init__(
        self,
        n_layers: int = 2,
        *,
        hidden_dim: int = 32,
        cvar_alpha: float = 0.25,
        lr: float = 0.01,
        grad_clip: float | None = 5.0,
        seed: int | None = 42,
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

        # Cache compiled QAOA circuits and AdjointPlans by immutable instance content
        self._circuit_cache: dict[
            tuple[int, bytes, bytes, float],
            tuple[Circuit, tuple[str, ...], Hamiltonian, float],
        ] = {}
        self._plan_cache: dict[tuple[int, bytes, bytes, float], AdjointPlan] = {}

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
        return (
            instance.num_vars,
            np.ascontiguousarray(instance.Q, dtype=np.float64).tobytes(),
            np.ascontiguousarray(instance.linear, dtype=np.float64).tobytes(),
            float(instance.offset),
        )

    def _build_qaoa_circuit(
        self, instance: QUBOInstance
    ) -> tuple[Circuit, tuple[str, ...], Hamiltonian, float]:
        key = self._instance_cache_key(instance)
        if key in self._circuit_cache:
            return self._circuit_cache[key]

        n = instance.num_vars
        scale = instance.energy_scale()
        h, J_edges, _ = instance.to_ising()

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
            p_sorted = probs[order]
            e_sorted = energies[order]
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
        circuit, active_names, hamiltonian, _ = self._build_qaoa_circuit(instance)
        feat = instance.extract_features()
        theta, h_act, _ = self._predict_with_cache(feat)
        full_names = [f"gamma_{layer}" for layer in range(self.n_layers)] + [
            f"beta_{layer}" for layer in range(self.n_layers)
        ]
        theta_map = {name: float(val) for name, val in zip(full_names, theta, strict=False)}
        bindings = {name: theta_map[name] for name in active_names}

        sv = statevector(circuit, bindings)
        probs = np.abs(sv) ** 2
        energies = instance.all_energies()
        expected_energy = float(np.dot(probs, energies))

        if cvar_alpha >= 1.0 - 1e-12:
            cvar_val = expected_energy
            key = self._instance_cache_key(instance)
            plan = self._plan_cache.get(key)
            if plan is None:
                plan = AdjointPlan(circuit, (hamiltonian,), active_names)
                self._plan_cache[key] = plan
            grad_active = plan.vjp(bindings, np.ones((1, 1), dtype=np.float64))[0]
        else:
            cvar_val, h_cvar = self._cvar_value_and_hamiltonian(probs, energies, cvar_alpha)
            grad_active = adjoint_vjp(
                circuit,
                (h_cvar,),
                bindings,
                np.ones((1, 1), dtype=np.float64),
                parameters=active_names,
            )[0]

        grad_theta = np.zeros(2 * self.n_layers, dtype=np.float64)
        name_to_idx = {name: idx for idx, name in enumerate(full_names)}
        for idx_a, name in enumerate(active_names):
            grad_theta[name_to_idx[name]] = float(grad_active[idx_a])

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

        circuit, active_names, _, _ = self._build_qaoa_circuit(instance)
        gamma, beta = self.predict_angles(instance)
        theta = np.concatenate([gamma, beta])
        full_names = [f"gamma_{layer}" for layer in range(self.n_layers)] + [
            f"beta_{layer}" for layer in range(self.n_layers)
        ]
        theta_map = {name: float(val) for name, val in zip(full_names, theta, strict=False)}
        bindings = {name: theta_map[name] for name in active_names}

        sv = statevector(circuit, bindings)
        probs = np.abs(sv) ** 2
        probs = probs / np.sum(probs)

        energies = instance.all_energies()
        expected_energy = float(np.dot(probs, energies))

        # Sample n_shots bitstrings from the QAOA output distribution
        rng = np.random.default_rng(self.seed if seed is None else seed)
        sampled_indices = rng.choice(len(probs), size=int(n_shots), p=probs)
        sampled_energies = energies[sampled_indices]
        best_pos = int(np.argmin(sampled_energies))
        best_idx = int(sampled_indices[best_pos])
        best_energy = float(sampled_energies[best_pos])

        n = instance.num_vars
        best_bitstring = np.array([(best_idx >> (n - 1 - q)) & 1 for q in range(n)], dtype=np.int64)
        exact_bits, exact_energy = instance.exact_solve()

        ar_best = _approximation_ratio(best_energy, exact_energy, instance.problem_type)
        ar_expected = _approximation_ratio(expected_energy, exact_energy, instance.problem_type)

        cvar_val, _ = self._cvar_value_and_hamiltonian(probs, energies, self.cvar_alpha)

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
        seed: int | None = 42,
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
        self.n_samples = int(n_samples)
        self.seed = seed

        if Q is not None:
            raw_Q = np.asarray(Q)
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

    def _get_table(self, n: int) -> np.ndarray:
        if n > 16:
            raise ValidationError("Exact Boltzmann relaxation requires n <= 16.")
        if n not in self._table_cache:
            self._table_cache[n] = _bitstrings_table(n)
        return self._table_cache[n]

    def _resolve_Q(self, n: int, Q: np.ndarray | None) -> np.ndarray:
        if Q is not None:
            raw_Q = np.asarray(Q)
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
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact Gibbs probabilities, expected x, covariance Jacobian, and energies."""
        n = c.shape[0]
        X = self._get_table(n)
        quad = np.einsum("bi,ij,bj->b", X, Q_mat, X)
        energies = X @ c + quad + offset

        shifted_e = energies - np.min(energies)
        with np.errstate(over="ignore", divide="ignore"):
            logits = -shifted_e / self.temperature
        weights = np.exp(np.clip(logits, -745.0, 0.0))
        probs = weights / np.sum(weights)

        x_bar = probs @ X  # (n,)
        centered = X - x_bar[None, :]
        cov = (centered * probs[:, None]).T @ centered  # (n, n)
        eff_temp = max(self.temperature, 1e-300)
        jacobian = np.where(cov == 0.0, 0.0, -cov / eff_temp)
        return probs, x_bar, jacobian, energies, X

    def _perturbed_stats(
        self, c: np.ndarray, Q_mat: np.ndarray, offset: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Perturbed-optimizer relaxation via Gumbel/Gaussian noise + exact enumeration."""
        n = c.shape[0]
        X = self._get_table(n)
        quad = np.einsum("bi,ij,bj->b", X, Q_mat, X)
        base_energies = X @ c + quad + offset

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
        raw_c = np.asarray(c)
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
            probs, x_bar, jac, energies, X = self._boltzmann_stats(c_arr, Q_mat, float(offset))
            best_idx = int(np.argmin(energies))
            best_bits = X[best_idx].astype(np.int64)
            best_energy = float(energies[best_idx])
            expected_energy = float(np.dot(probs, energies))
        else:
            x_bar, jac, energies, sample_idx, _ = self._perturbed_stats(c_arr, Q_mat, float(offset))
            probs = None
            best_idx = int(np.argmin(energies))
            X = self._get_table(n)
            best_bits = X[best_idx].astype(np.int64)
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
        raw_c = np.asarray(c)
        raw_v = np.asarray(cotangent)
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

        n = c_p.shape[0]
        Q_mat = self._resolve_Q(n, Q)

        rep_pred = self.forward(c_p, Q=Q_mat, offset=offset)
        rep_true = self.forward(c_t, Q=Q_mat, offset=offset)
        assert rep_pred.best_bitstring is not None
        assert rep_pred.expected_solution is not None
        assert rep_pred.jacobian is not None

        x_pred_disc = rep_pred.best_bitstring.astype(np.float64)
        x_bar = rep_pred.expected_solution
        e_opt = rep_true.best_energy

        e_disc_under_true = float(x_pred_disc @ c_t + x_pred_disc @ Q_mat @ x_pred_disc + offset)
        discrete_regret = e_disc_under_true - e_opt

        if self.method == "boltzmann" and rep_pred.probabilities is not None:
            X = self._get_table(n)
            e_true_all = X @ c_t + np.einsum("bi,ij,bj->b", X, Q_mat, X) + offset
            probs = rep_pred.probabilities
            e_expected_true = float(np.dot(probs, e_true_all))
            smooth_regret = e_expected_true - e_opt
            centered_x = X - x_bar[None, :]
            centered_e = e_true_all - e_expected_true
            numer = -((centered_x * (probs * centered_e)[:, None]).sum(axis=0))
            eff_temp = max(self.temperature, 1e-300)
            grad_c_pred = np.where(numer == 0.0, 0.0, numer / eff_temp)
        else:
            _, _, _, sample_idx, eps = self._perturbed_stats(c_p, Q_mat, float(offset))
            X = self._get_table(n)
            e_true_all = X @ c_t + np.einsum("bi,ij,bj->b", X, Q_mat, X) + offset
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
