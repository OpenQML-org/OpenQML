"""Quantum Reservoir Computing (QRC) & Quantum Extreme Learning Machine (QELM).

Implements:
- `QuantumReservoirComputer`: Disordered transverse-field Ising quantum reservoir
  with exact CPTP partial-trace input reset + leaky density-matrix evolution (n <= 10)
  and Trotterized OpenQML `Circuit` projective-reset mode (n > 10), closed-form
  Tikhonov/Ridge regression readout, effective memory capacity, and autoregressive
  multi-step forecasting (`predict_autoregressive`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from threading import RLock

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..errors import ValidationError
from ..ir.core import Circuit
from ..ir.observables import PauliString
from ..sim.dense import _evolve_unitary, _expectations_from_state, _TensorOps


@dataclass(frozen=True)
class ReservoirConfig:
    """Configuration for QuantumReservoirComputer."""

    n_qubits: int = 4
    input_qubits: int = 1
    coupling_strength: float = 1.0
    transverse_field: float = 0.8
    dt: float = 0.5
    leak_rate: float = 0.3
    ridge_alpha: float = 1e-3
    include_pair_corrs: bool = True
    trotter_steps: int = 4
    seed: int | None = None
    backend: str = "auto"
    max_bond_dimension: int = 64

    def __post_init__(self) -> None:
        if (
            isinstance(self.n_qubits, (bool, np.bool_))
            or not isinstance(self.n_qubits, (int, np.integer))
            or int(self.n_qubits) < 2
        ):
            raise ValidationError(f"n_qubits must be an integer >= 2, got {self.n_qubits!r}.")
        if (
            isinstance(self.input_qubits, (bool, np.bool_))
            or not isinstance(self.input_qubits, (int, np.integer))
            or not (1 <= int(self.input_qubits) <= int(self.n_qubits))
        ):
            raise ValidationError(
                f"input_qubits must be an integer in [1, {self.n_qubits}], got "
                f"{self.input_qubits!r}."
            )
        if (
            isinstance(self.leak_rate, (bool, np.bool_))
            or not isinstance(self.leak_rate, (int, float, np.integer, np.floating))
            or not np.isfinite(self.leak_rate)
            or not (0.0 < self.leak_rate <= 1.0)
        ):
            raise ValidationError(f"leak_rate must be in (0, 1], got {self.leak_rate!r}.")
        if (
            isinstance(self.ridge_alpha, (bool, np.bool_))
            or not isinstance(self.ridge_alpha, (int, float, np.integer, np.floating))
            or not np.isfinite(self.ridge_alpha)
            or self.ridge_alpha < 0.0
        ):
            raise ValidationError(f"ridge_alpha must be finite and >= 0, got {self.ridge_alpha!r}.")
        if (
            isinstance(self.dt, (bool, np.bool_))
            or not isinstance(self.dt, (int, float, np.integer, np.floating))
            or not np.isfinite(self.dt)
            or self.dt <= 0.0
        ):
            raise ValidationError(f"dt must be finite and > 0, got {self.dt!r}.")
        if (
            isinstance(self.coupling_strength, (bool, np.bool_))
            or not isinstance(self.coupling_strength, (int, float, np.integer, np.floating))
            or not np.isfinite(self.coupling_strength)
        ):
            raise ValidationError(
                f"coupling_strength must be finite, got {self.coupling_strength!r}."
            )
        if (
            isinstance(self.transverse_field, (bool, np.bool_))
            or not isinstance(self.transverse_field, (int, float, np.integer, np.floating))
            or not np.isfinite(self.transverse_field)
        ):
            raise ValidationError(
                f"transverse_field must be finite, got {self.transverse_field!r}."
            )
        if (
            isinstance(self.trotter_steps, (bool, np.bool_))
            or not isinstance(self.trotter_steps, (int, np.integer))
            or int(self.trotter_steps) < 1
        ):
            raise ValidationError(
                f"trotter_steps must be an integer >= 1, got {self.trotter_steps!r}."
            )
        if self.seed is not None and (
            isinstance(self.seed, (bool, np.bool_))
            or not isinstance(self.seed, (int, np.integer))
            or int(self.seed) < 0
        ):
            raise ValidationError(
                f"seed must be None or a non-negative integer, got {self.seed!r}."
            )


@dataclass(frozen=True)
class ReservoirForecastResult:
    """Output container for fitted metrics and autoregressive forecasts."""

    predictions: NDArray[np.float64]
    mse: float
    nrmse: float
    r2_score: float
    feature_rank: int
    effective_memory_capacity: float


def _pauli_op_on_qubit(
    pauli: NDArray[np.complex128], qubit: int, n_qubits: int
) -> NDArray[np.complex128]:
    eye = np.eye(2, dtype=np.complex128)
    op = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for q in range(n_qubits):
        op = np.kron(op, pauli if q == qubit else eye)
    return op


def _ry_matrix(theta: float) -> NDArray[np.complex128]:
    c, s = np.cos(0.5 * theta), np.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _solve_ridge(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    alpha: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Solve centered Tikhonov regression; returns (W, intercept, singular_values)."""
    x_mean = X.mean(axis=0)
    y_mean = Y.mean(axis=0)
    Xc = X - x_mean
    Yc = Y - y_mean

    _, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
    n_samples, n_features = Xc.shape

    if alpha > 0.0 and n_samples >= n_features:
        gram = Xc.T @ Xc
        gram[np.diag_indices_from(gram)] += alpha
        try:
            L = np.linalg.cholesky(gram)
            Z = np.linalg.solve(L, Xc.T @ Yc)
            W = np.linalg.solve(L.T, Z)
            return W, y_mean - x_mean @ W, svals
        except np.linalg.LinAlgError:
            pass

    U, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
    if alpha == 0.0:
        tol = max(Xc.shape) * np.finfo(np.float64).eps * (float(svals[0]) if svals.size else 1.0)
        inv_filt = np.where(svals > tol, 1.0 / np.where(svals > tol, svals, 1.0), 0.0)
    else:
        denom = svals**2 + alpha
        inv_filt = np.where(denom > 0.0, svals / np.maximum(denom, 1e-30), 0.0)
    W = (Vt.T * inv_filt) @ (U.T @ Yc)
    return W, y_mean - x_mean @ W, svals


def _regression_metrics(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
) -> tuple[float, float, float]:
    err = y_true - y_pred
    mse = float(np.mean(err**2))
    std_y = float(np.std(y_true))
    nrmse = float(np.sqrt(mse) / max(std_y, 1e-12))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-15:
        r2 = 1.0 if ss_res <= 1e-15 else 0.0
    else:
        r2 = float(1.0 - ss_res / ss_tot)
    return mse, nrmse, r2


class QuantumReservoirComputer:
    """Quantum Reservoir Computing (QRC) & Quantum Extreme Learning Machine (QELM)."""

    _EXACT_QUBIT_LIMIT = 10
    _DENSE_SV_LIMIT = 16

    def __init__(
        self,
        n_qubits: int = 4,
        *,
        input_qubits: int = 1,
        coupling_strength: float = 1.0,
        transverse_field: float = 0.8,
        dt: float = 0.5,
        leak_rate: float = 0.3,
        ridge_alpha: float = 1e-3,
        include_pair_corrs: bool = True,
        trotter_steps: int = 4,
        seed: int | None = None,
        backend: str = "auto",
        max_bond_dimension: int = 64,
    ) -> None:
        self.config = ReservoirConfig(
            n_qubits=n_qubits,
            input_qubits=input_qubits,
            coupling_strength=coupling_strength,
            transverse_field=transverse_field,
            dt=dt,
            leak_rate=leak_rate,
            ridge_alpha=ridge_alpha,
            include_pair_corrs=include_pair_corrs,
            trotter_steps=trotter_steps,
            seed=seed,
            backend=backend,
            max_bond_dimension=max_bond_dimension,
        )
        self._lock = RLock()
        self._rng = np.random.default_rng(seed)
        if backend not in {"auto", "dense", "mps", "pauli_prop"}:
            raise ValidationError(
                f"backend must be 'auto', 'dense', 'mps', or 'pauli_prop'; got {backend!r}."
            )
        self._scalable_mode = backend in {"mps", "pauli_prop"} or (
            backend == "auto" and n_qubits > self._DENSE_SV_LIMIT
        )
        self._exact_mode = (not self._scalable_mode) and (n_qubits <= self._EXACT_QUBIT_LIMIT)

        self._couplings = coupling_strength * self._rng.uniform(0.5, 1.5, size=max(n_qubits - 1, 0))
        self._transverse = transverse_field * self._rng.uniform(0.5, 1.5, size=n_qubits)
        self._longitudinal = transverse_field * self._rng.uniform(-0.25, 0.25, size=n_qubits)
        self._couplings.setflags(write=False)
        self._transverse.setflags(write=False)
        self._longitudinal.setflags(write=False)

        self._pair_indices: Sequence[tuple[int, int]] = (
            [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
            if include_pair_corrs
            else []
        )

        if self._exact_mode:
            self._init_exact_operators()
        else:
            self._init_circuit_observables()

        self._W_out: NDArray[np.float64] | None = None
        self._intercept: NDArray[np.float64] | None = None
        self._feature_rank: int = 0
        self._memory_capacity: float = 0.0
        self._target_dim: int = 1
        self._is_1d_target: bool = True
        self.reset()

    def _init_exact_operators(self) -> None:
        n = self.config.n_qubits
        dim = 1 << n
        X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

        Z_ops = [_pauli_op_on_qubit(Z, i, n) for i in range(n)]
        X_ops = [_pauli_op_on_qubit(X, i, n) for i in range(n)]
        ZZ_ops = [Z_ops[i] @ Z_ops[j] for i, j in self._pair_indices]

        H = np.zeros((dim, dim), dtype=np.complex128)
        for i in range(n - 1):
            H += self._couplings[i] * (Z_ops[i] @ Z_ops[i + 1])
        for i in range(n):
            H += self._transverse[i] * X_ops[i] + self._longitudinal[i] * Z_ops[i]

        evals, evecs = np.linalg.eigh(H)
        phases = np.exp(-1j * evals * self.config.dt)
        self._U_res = (evecs * phases) @ evecs.conj().T
        self._U_res_dag = self._U_res.conj().T
        self._U_res.setflags(write=False)
        self._U_res_dag.setflags(write=False)
        self._obs_mats = tuple(Z_ops + X_ops + ZZ_ops)
        for op in self._obs_mats:
            op.setflags(write=False)

    def _init_circuit_observables(self) -> None:
        n = self.config.n_qubits
        self._paulis: list[PauliString] = []
        for i in range(n):
            self._paulis.append(PauliString("I" * i + "Z" + "I" * (n - 1 - i)))
        for i in range(n):
            self._paulis.append(PauliString("I" * i + "X" + "I" * (n - 1 - i)))
        for i, j in self._pair_indices:
            chars = ["I"] * n
            chars[i] = "Z"
            chars[j] = "Z"
            self._paulis.append(PauliString("".join(chars)))
        self._paulis_tuple = tuple(self._paulis)
        self._dense_ops = _TensorOps("numpy")

    def reset(self) -> None:
        """Reset reservoir state to |0...0>."""
        n = self.config.n_qubits
        with self._lock:
            if self._scalable_mode:
                self._psi = np.empty(0, dtype=np.complex128)
                self._phi_prev = np.zeros(len(self._paulis), dtype=np.float64)
            elif self._exact_mode:
                dim = 1 << n
                self._rho = np.zeros((dim, dim), dtype=np.complex128)
                self._rho[0, 0] = 1.0 + 0.0j
            else:
                dim = 1 << n
                self._psi = np.zeros(dim, dtype=np.complex128)
                self._psi[0] = 1.0 + 0.0j
                self._phi_prev = np.zeros(len(self._paulis), dtype=np.float64)

    def _encode_angles(self, u_t: NDArray[np.float64]) -> NDArray[np.float64]:
        n_in = self.config.input_qubits
        flat = np.asarray(u_t, dtype=np.float64).ravel()
        if flat.size == 0:
            raise ValidationError("Empty input vector at time step.")
        if flat.size != n_in:
            raise ValidationError(
                f"Input feature dimension {flat.size} does not match input_qubits={n_in}."
            )
        return np.pi * np.tanh(flat)

    def _make_initial_state(self) -> dict[str, object]:
        n = self.config.n_qubits
        if self._scalable_mode:
            phi_prev = np.zeros(len(self._paulis), dtype=np.float64)
            rng = np.random.default_rng(self.config.seed)
            return {"psi": np.empty(0, dtype=np.complex128), "phi_prev": phi_prev, "rng": rng}
        dim = 1 << n
        if self._exact_mode:
            rho = np.zeros((dim, dim), dtype=np.complex128)
            rho[0, 0] = 1.0 + 0.0j
            return {"rho": rho}
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0 + 0.0j
        phi_prev = np.zeros(len(self._paulis), dtype=np.float64)
        rng = np.random.default_rng(self.config.seed)
        return {"psi": psi, "phi_prev": phi_prev, "rng": rng}

    def _step_exact_with_state(
        self, rho: NDArray[np.complex128], u_t: NDArray[np.float64]
    ) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
        n_in = self.config.input_qubits
        n_mem = self.config.n_qubits - n_in
        dim_in = 1 << n_in
        dim_mem = 1 << n_mem

        if n_mem > 0:
            rho_mem = np.einsum("ijik->jk", rho.reshape(dim_in, dim_mem, dim_in, dim_mem))
        else:
            rho_mem = np.array([[1.0 + 0.0j]], dtype=np.complex128)

        angles = self._encode_angles(u_t)
        psi_in = np.array([1.0 + 0.0j], dtype=np.complex128)
        ket0 = np.array([1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
        for theta in angles:
            psi_in = np.kron(psi_in, _ry_matrix(float(theta)) @ ket0)
        rho_in = np.outer(psi_in, psi_in.conj())

        rho_tilde = np.kron(rho_in, rho_mem) if n_mem > 0 else rho_in
        rho_evolved = self._U_res @ rho_tilde @ self._U_res_dag

        alpha = self.config.leak_rate
        rho_next = (1.0 - alpha) * rho + alpha * rho_evolved
        rho_next = 0.5 * (rho_next + rho_next.conj().T)
        tr = float(np.real(np.trace(rho_next)))
        if tr <= 0.0 or not np.isfinite(tr):
            raise FloatingPointError(f"Invalid density matrix trace: {tr}")
        rho_out = rho_next / tr

        feats = np.array(
            [np.real(np.einsum("ij,ji->", rho_out, op)) for op in self._obs_mats],
            dtype=np.float64,
        )
        return rho_out, feats

    def _build_trotter_circuit(self, angles: NDArray[np.float64]) -> Circuit:
        n = self.config.n_qubits
        qc = Circuit(n)
        for q, theta in enumerate(angles):
            qc = qc.ry(float(theta), q)

        step_dt = self.config.dt / self.config.trotter_steps
        for _ in range(self.config.trotter_steps):
            for i in range(1, n - 1, 2):
                qc = qc.rzz(2.0 * float(self._couplings[i]) * (0.5 * step_dt), i, i + 1)
            for i in range(0, n - 1, 2):
                qc = qc.rzz(2.0 * float(self._couplings[i]) * (0.5 * step_dt), i, i + 1)
            for i in range(n):
                qc = qc.rx(2.0 * float(self._transverse[i]) * step_dt, i)
                qc = qc.rz(2.0 * float(self._longitudinal[i]) * step_dt, i)
            for i in range(0, n - 1, 2):
                qc = qc.rzz(2.0 * float(self._couplings[i]) * (0.5 * step_dt), i, i + 1)
            for i in range(1, n - 1, 2):
                qc = qc.rzz(2.0 * float(self._couplings[i]) * (0.5 * step_dt), i, i + 1)
        return qc

    def _step_circuit_with_state(
        self,
        psi: NDArray[np.complex128],
        phi_prev: NDArray[np.float64],
        rng: np.random.Generator,
        u_t: NDArray[np.float64],
    ) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]:
        if self._scalable_mode:
            qc = self._build_trotter_circuit(self._encode_angles(u_t))
            if self.config.backend == "pauli_prop":
                from ..sim.pauli_prop import PauliPropagationPlan

                raw_feats = np.array(
                    [
                        float(PauliPropagationPlan(qc, obs).run().expectation)
                        for obs in self._paulis_tuple
                    ],
                    dtype=np.float64,
                )
            else:
                from ..sim._mps import MPSBackend

                mps = MPSBackend(max_bond_dimension=int(self.config.max_bond_dimension))
                raw_feats = np.asarray(
                    np.real(mps.readout(qc, self._paulis_tuple).values), dtype=np.float64
                )
            alpha = self.config.leak_rate
            phi_next = (1.0 - alpha) * phi_prev + alpha * raw_feats
            return psi, phi_next, phi_next.copy()

        n_in = self.config.input_qubits
        n_mem = self.config.n_qubits - n_in
        dim_in = 1 << n_in
        dim_mem = 1 << n_mem

        if n_mem > 0:
            psi_mat = psi.reshape(dim_in, dim_mem)
            probs = np.sum(np.abs(psi_mat) ** 2, axis=1)
            probs = probs / max(float(np.sum(probs)), 1e-15)
            outcome = int(rng.choice(dim_in, p=probs))
            psi_mem = psi_mat[outcome]
            psi_mem = psi_mem / max(float(np.linalg.norm(psi_mem)), 1e-15)
            psi_reset = np.zeros(dim_in * dim_mem, dtype=np.complex128)
            psi_reset[:dim_mem] = psi_mem
        else:
            psi_reset = np.zeros(dim_in, dtype=np.complex128)
            psi_reset[0] = 1.0 + 0.0j

        qc = self._build_trotter_circuit(self._encode_angles(u_t))
        psi_out = _evolve_unitary(
            psi_reset,
            qc.operations,
            {},
            self.config.n_qubits,
            self._dense_ops,
            None,
            fusion=True,
        )
        psi_next = psi_out / max(float(np.linalg.norm(psi_out)), 1e-15)

        raw_feats = np.asarray(
            np.real(
                _expectations_from_state(
                    psi_next, self._paulis_tuple, self.config.n_qubits, self._dense_ops
                )
            ),
            dtype=np.float64,
        )
        alpha = self.config.leak_rate
        phi_next = (1.0 - alpha) * phi_prev + alpha * raw_feats
        return psi_next, phi_next, phi_next.copy()

    def _step_local(
        self, state: dict[str, object], u_t: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if self._exact_mode:
            rho_next, feats = self._step_exact_with_state(state["rho"], u_t)  # type: ignore[arg-type]
            state["rho"] = rho_next
            return feats
        psi_next, phi_next, feats = self._step_circuit_with_state(
            state["psi"],
            state["phi_prev"],
            state["rng"],
            u_t,  # type: ignore[arg-type]
        )
        state["psi"] = psi_next
        state["phi_prev"] = phi_next
        return feats

    def _compute_memory_capacity(
        self,
        Phi: NDArray[np.float64],
        u_eff: NDArray[np.float64],
    ) -> float:
        u_scalar = u_eff[:, 0] if u_eff.ndim == 2 else u_eff
        if float(np.var(u_scalar)) <= 1e-15:
            return 0.0
        t_eff = Phi.shape[0]
        k_max = min(20, t_eff // 3)
        if k_max < 1:
            return 0.0

        mc = 0.0
        for k in range(1, k_max + 1):
            Phi_k = Phi[k:]
            u_lag = u_scalar[:-k][:, None]
            n_k = Phi_k.shape[0]
            n_train = int(0.7 * n_k)
            if n_train < 2 or (n_k - n_train) < 2:
                continue
            Phi_tr, Phi_te = Phi_k[:n_train], Phi_k[n_train:]
            u_tr, u_te = u_lag[:n_train], u_lag[n_train:]
            if float(np.var(u_tr)) <= 1e-15 or float(np.var(u_te)) <= 1e-15:
                continue
            W_k, b_k, _ = _solve_ridge(Phi_tr, u_tr, self.config.ridge_alpha)
            pred_te = Phi_te @ W_k + b_k
            if float(np.var(pred_te)) <= 1e-15:
                continue
            _, _, r2_k = _regression_metrics(u_te, pred_te)
            mc += float(np.clip(r2_k, 0.0, 1.0))
        return float(mc)

    def fit(
        self,
        series_or_X: ArrayLike,
        targets: ArrayLike | None = None,
        *,
        washout: int = 10,
    ) -> QuantumReservoirComputer:
        """Drive the quantum reservoir and solve closed-form Tikhonov readout."""
        raw_x = np.asarray(series_or_X)
        if raw_x.dtype == np.bool_ or np.iscomplexobj(raw_x):
            raise ValidationError("series_or_X must be a real numeric array, not bool or complex.")
        arr = np.asarray(raw_x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValidationError("Input series_or_X contains NaN or Inf.")

        if targets is None:
            if arr.ndim == 1:
                if arr.shape[0] < 2:
                    raise ValidationError("Series must have length >= 2 for autoregression.")
                X, Y = arr[:-1, None], arr[1:, None]
                is_1d_target = True
            elif arr.ndim == 2:
                if arr.shape[0] < 2:
                    raise ValidationError("Series must have length >= 2 for autoregression.")
                X, Y = arr[:-1], arr[1:]
                is_1d_target = False
            else:
                raise ValidationError(f"Expected 1D or 2D input, got shape {arr.shape}.")
        else:
            raw_y = np.asarray(targets)
            if raw_y.dtype == np.bool_ or np.iscomplexobj(raw_y):
                raise ValidationError("targets must be a real numeric array, not bool or complex.")
            Y_arr = np.asarray(raw_y, dtype=np.float64)
            if not np.all(np.isfinite(Y_arr)):
                raise ValidationError("targets contains NaN or Inf.")
            if arr.ndim == 1:
                X = arr[:, None]
            elif arr.ndim == 2:
                X = arr
            else:
                raise ValidationError(f"Expected 1D or 2D input, got shape {arr.shape}.")
            if Y_arr.ndim == 1:
                Y = Y_arr[:, None]
                is_1d_target = True
            elif Y_arr.ndim == 2:
                Y = Y_arr
                is_1d_target = False
            else:
                raise ValidationError(f"Expected 1D or 2D targets, got shape {Y_arr.shape}.")
            if X.shape[0] != Y.shape[0]:
                raise ValidationError(
                    f"Sample mismatch: X has {X.shape[0]}, targets has {Y.shape[0]}."
                )

        if X.shape[1] != self.config.input_qubits:
            raise ValidationError(
                f"Input feature dimension {X.shape[1]} does not match "
                f"input_qubits={self.config.input_qubits}."
            )
        if (
            isinstance(washout, (bool, np.bool_))
            or not isinstance(washout, (int, np.integer))
            or int(washout) < 0
            or int(washout) >= X.shape[0]
        ):
            raise ValidationError(f"washout={washout!r} invalid for {X.shape[0]} samples.")
        washout = int(washout)

        local_state = self._make_initial_state()
        Phi_all = np.vstack([self._step_local(local_state, X[t]) for t in range(X.shape[0])])
        Phi = Phi_all[washout:]
        Y_eff = Y[washout:]
        X_eff = X[washout:]

        W, intercept, svals = _solve_ridge(Phi, Y_eff, self.config.ridge_alpha)
        W = np.ascontiguousarray(W, dtype=np.float64)
        intercept = np.ascontiguousarray(intercept, dtype=np.float64)
        W.setflags(write=False)
        intercept.setflags(write=False)
        target_dim = Y_eff.shape[1]

        tol = max(Phi.shape) * np.finfo(np.float64).eps * (svals[0] if svals.size else 1.0)
        feature_rank = int(np.sum(svals > tol))
        memory_capacity = self._compute_memory_capacity(Phi, X_eff)
        with self._lock:
            if self._exact_mode:
                self._rho = local_state["rho"]  # type: ignore[assignment]
            else:
                self._psi = local_state["psi"]  # type: ignore[assignment]
                self._phi_prev = local_state["phi_prev"]  # type: ignore[assignment]
            self._W_out = W
            self._intercept = intercept
            self._target_dim = target_dim
            self._is_1d_target = is_1d_target
            self._feature_rank = feature_rank
            self._memory_capacity = memory_capacity
        return self

    def predict_autoregressive(
        self,
        seed_series: ArrayLike,
        horizon: int = 20,
        *,
        ground_truth: ArrayLike | None = None,
    ) -> ReservoirForecastResult:
        """Warm up on seed_series and roll out closed-loop autoregressive predictions."""
        with self._lock:
            W_out = self._W_out
            intercept = self._intercept
            target_dim = self._target_dim
            is_1d_target = self._is_1d_target
            feature_rank = self._feature_rank
            memory_capacity = self._memory_capacity
        if W_out is None or intercept is None:
            raise ValidationError("QuantumReservoirComputer must be fitted before prediction.")
        if (
            isinstance(horizon, (bool, np.bool_))
            or not isinstance(horizon, (int, np.integer))
            or int(horizon) < 1
        ):
            raise ValidationError(f"horizon must be an integer >= 1, got {horizon!r}.")
        horizon = int(horizon)

        raw_seed = np.asarray(seed_series)
        if raw_seed.dtype == np.bool_ or np.iscomplexobj(raw_seed):
            raise ValidationError("seed_series must be a real numeric array, not bool or complex.")
        seed_arr = np.asarray(raw_seed, dtype=np.float64)
        if not np.all(np.isfinite(seed_arr)):
            raise ValidationError("seed_series contains NaN or Inf.")
        if seed_arr.ndim == 1:
            X_seed = seed_arr[:, None]
        elif seed_arr.ndim == 2:
            X_seed = seed_arr
        else:
            raise ValidationError(f"Expected 1D or 2D seed_series, got shape {seed_arr.shape}.")
        if X_seed.shape[0] < 1:
            raise ValidationError("seed_series must contain at least 1 step.")
        if X_seed.shape[1] != self.config.input_qubits:
            raise ValidationError(
                f"seed_series feature dimension {X_seed.shape[1]} does not match "
                f"input_qubits={self.config.input_qubits}."
            )
        if horizon > 1 and target_dim != self.config.input_qubits:
            raise ValidationError(
                f"Autoregressive rollout requires target_dim={target_dim} to match "
                f"input_qubits={self.config.input_qubits}."
            )

        local_state = self._make_initial_state()
        phi_last = self._step_local(local_state, X_seed[0])
        for t in range(1, X_seed.shape[0]):
            phi_last = self._step_local(local_state, X_seed[t])
        next_u = phi_last @ W_out + intercept

        preds = np.empty((horizon, target_dim), dtype=np.float64)
        for h in range(horizon):
            preds[h] = next_u
            if h + 1 < horizon:
                phi_h = self._step_local(local_state, next_u)
                next_u = phi_h @ W_out + intercept

        out_preds = preds[:, 0].copy() if is_1d_target else preds

        if ground_truth is not None:
            raw_gt = np.asarray(ground_truth)
            if raw_gt.dtype == np.bool_ or np.iscomplexobj(raw_gt):
                raise ValidationError(
                    "ground_truth must be a real numeric array, not bool or complex."
                )
            gt = np.asarray(raw_gt, dtype=np.float64)
            if gt.shape != out_preds.shape:
                raise ValidationError(
                    f"ground_truth shape {gt.shape} != predictions shape {out_preds.shape}."
                )
            if not np.all(np.isfinite(gt)):
                raise ValidationError("ground_truth contains NaN or Inf.")
            mse, nrmse, r2 = _regression_metrics(gt, out_preds)
        else:
            mse, nrmse, r2 = float("nan"), float("nan"), float("nan")

        return ReservoirForecastResult(
            predictions=out_preds,
            mse=mse,
            nrmse=nrmse,
            r2_score=r2,
            feature_rank=feature_rank,
            effective_memory_capacity=memory_capacity,
        )


__all__ = [
    "QuantumReservoirComputer",
    "ReservoirConfig",
    "ReservoirForecastResult",
]
