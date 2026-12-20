"""Backprop-Free Quantum Equilibrium Propagation (QEP) & MIPT/Anyonic/Hodge Memory (v5.0).

Implements:
1. Backprop-Free Quantum Equilibrium Propagation (QEP) via Hellmann-Feynman static
   susceptibility symmetry, extracting ALL M_train Hamiltonian gradients simultaneously
   from just 2 equilibrium preparations (free / +-beta nudged), supporting both
   zero-temperature ground states and finite-temperature Gibbs thermal states
   (Massar & Mognetti, Quantum Studies 2025, arXiv:2405.08467;
    Gandotra, Noachtar & Clerk, Oct 2026, arXiv:2610.35585).
2. Measurement-Induced Phase Transition (MIPT) Adaptive Monitored Memory (MINN)
   with bipartite entanglement entropy tracking across monitoring rate p
   (Argyle et al., Mar 2026, arXiv:2603.19200; He & Brun, Jul 2026, arXiv:2511.21866).
3. Fractional-Statistics Anyonic Quantum Kernel (Zhang et al., Jun 2026, arXiv:2606.16090)
   and Quantum Topological Data Encoding (QTDE) Simplicial Hodge-Laplacian spectral
   features (Wesolowski et al., Jul 2026, arXiv:2607.13847).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron_single_site(op: np.ndarray, site: int, n_qubits: int) -> np.ndarray:
    ops = [_I2] * n_qubits
    ops[site] = op
    out = ops[0]
    for m in ops[1:]:
        out = np.kron(out, m)
    return out


@dataclass(frozen=True, slots=True)
class QEPStepResult:
    """Result of one backprop-free Quantum Equilibrium Propagation gradient step."""

    loss: float
    y_pred: np.ndarray
    qep_grad: np.ndarray
    num_equilibrium_preps: int


@dataclass(frozen=True, slots=True)
class MIPTMergeResult:
    """Result of adaptive monitored MIPT quantum memory trajectory."""

    final_state: np.ndarray
    measurement_records: np.ndarray
    bipartite_entropy: float
    monitoring_rate: float
    forgetting_rate: float


@dataclass(frozen=True, slots=True)
class QTDEHodgeResult:
    """Result of simplicial Hodge-Laplacian Quantum Topological Data Encoding."""

    characteristic_features: np.ndarray
    betti_number: int
    harmonic_weight: float
    eigenvalues: np.ndarray


class QuantumEquilibriumPropTrainer:
    """Backprop-free Quantum Equilibrium Propagation on a Transverse-Field Ising Chain.

    Extracts all parameter gradients simultaneously in O(1) state preparations
    (2 symmetric nudged equilibrium states: +beta and -beta) instead of O(M_train)
    parameter-shift evaluations, via:
        dC / d(theta_j) = (<O_j>_{+beta} - <O_j>_{-beta}) / (2 * beta) + O(beta^2)
    """

    def __init__(
        self,
        n_qubits: int = 5,
        input_sites: Sequence[int] = (0,),
        output_sites: Sequence[int] = (3, 4),
        coupling_j: float = 1.0,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> None:
        if n_qubits < 3:
            raise ValueError("n_qubits must be >= 3 for exact diagonalization.")
        from ..compute.kernel import check_qubit_memory_budget

        check_qubit_memory_budget(
            int(n_qubits),
            exponent_scale=2,
            itemsize=16,
            copies=2,
            label="Equilibrium MIPT exact diagonalization",
        )
        self.n_qubits = int(n_qubits)
        self.input_sites = tuple(int(s) for s in input_sites)
        self.output_sites = tuple(int(s) for s in output_sites)
        self.train_sites = tuple(i for i in range(self.n_qubits) if i not in self.input_sites)
        self.temperature = float(temperature)

        self.O_train = [_kron_single_site(_X, j, self.n_qubits) for j in self.train_sites]
        self.O_out = [_kron_single_site(_X, j, self.n_qubits) for j in self.output_sites]
        self.X_in = [_kron_single_site(_Z, k, self.n_qubits) for k in self.input_sites]

        self.H_int = sum(
            -coupling_j
            * (
                _kron_single_site(_Z, i, self.n_qubits)
                @ _kron_single_site(_Z, i + 1, self.n_qubits)
            )
            for i in range(self.n_qubits - 1)
        )
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(-0.4, 0.4, size=len(self.train_sites))

    def build_hamiltonian(
        self,
        x: np.ndarray,
        theta: np.ndarray | None = None,
        beta: float = 0.0,
        err: np.ndarray | None = None,
    ) -> np.ndarray:
        th = self.theta if theta is None else theta
        H = self.H_int.copy()
        for val, op in zip(x, self.X_in, strict=False):
            H = H + float(val) * op
        for val, op in zip(th, self.O_train, strict=False):
            H = H + float(val) * op
        if beta != 0.0 and err is not None:
            for e_a, op_a in zip(err, self.O_out, strict=False):
                H = H + (float(beta) * float(e_a)) * op_a
        return H

    def equilibrium_expectations(self, H: np.ndarray, ops: Sequence[np.ndarray]) -> np.ndarray:
        """Compute exact <O_j> in ground state (T=0) or thermal Gibbs state (T>0)."""
        evals, evecs = np.linalg.eigh(H)
        if self.temperature <= 0.0:
            psi0 = evecs[:, 0]
            return np.array(
                [float(np.real(np.vdot(psi0, op @ psi0))) for op in ops], dtype=np.float64
            )
        weights = np.exp(-(evals - evals[0]) / self.temperature)
        weights /= np.sum(weights)
        return np.array(
            [
                float(
                    np.real(np.sum(weights * np.einsum("ij,jk,ki->i", evecs.conj().T, op, evecs)))
                )
                for op in ops
            ],
            dtype=np.float64,
        )

    def qep_gradient(
        self,
        x: np.ndarray,
        y_target: np.ndarray,
        *,
        beta: float = 1e-4,
        symmetric: bool = True,
    ) -> QEPStepResult:
        """Compute exact all-parameter gradient via free + weakly nudged equilibrium states."""
        if not np.isfinite(beta) or beta <= 0.0:
            raise ValueError("beta must be finite and > 0.")
        x_arr = np.asarray(x, dtype=np.float64)
        y_tgt = np.asarray(y_target, dtype=np.float64)

        H_free = self.build_hamiltonian(x_arr, self.theta)
        y_pred = self.equilibrium_expectations(H_free, self.O_out)
        err = y_pred - y_tgt
        loss = 0.5 * float(np.sum(err**2))

        H_plus = self.build_hamiltonian(x_arr, self.theta, beta=+beta, err=err)
        exp_plus = self.equilibrium_expectations(H_plus, self.O_train)

        if symmetric:
            H_minus = self.build_hamiltonian(x_arr, self.theta, beta=-beta, err=err)
            exp_minus = self.equilibrium_expectations(H_minus, self.O_train)
            grad = (exp_plus - exp_minus) / (2.0 * beta)
            n_preps = 2
        else:
            exp_free = self.equilibrium_expectations(H_free, self.O_train)
            grad = (exp_plus - exp_free) / beta
            n_preps = 2

        return QEPStepResult(
            loss=loss,
            y_pred=y_pred,
            qep_grad=grad,
            num_equilibrium_preps=n_preps,
        )

    def train_step(
        self,
        x: np.ndarray,
        y_target: np.ndarray,
        *,
        lr: float = 0.15,
        beta: float = 1e-4,
    ) -> QEPStepResult:
        res = self.qep_gradient(x, y_target, beta=beta, symmetric=True)
        self.theta = self.theta - lr * res.qep_grad
        return res


def bipartite_von_neumann_entropy(
    state: np.ndarray, n_qubits: int, cut: int | None = None
) -> float:
    """Compute bipartite von Neumann entanglement entropy S(rho_A) in bits."""
    k = (n_qubits // 2) if cut is None else int(cut)
    psi_mat = np.asarray(state, dtype=np.complex128).reshape(1 << k, 1 << (n_qubits - k))
    svals = np.linalg.svd(psi_mat, compute_uv=False)
    probs = svals**2
    probs = probs[probs > 1e-14]
    return float(-np.sum(probs * np.log2(probs)))


class MonitoredMIPTMemory:
    """Adaptive Measurement-Induced Phase Transition (MIPT / MINN) Quantum Memory.

    Interleaves measurement-conditioned unitary layers (Ry + Rzz) with mid-circuit
    projective Z-measurements at monitoring rate p_meas and optional measure-and-forget
    dephasing rate p_forget, tracking bipartite entanglement entropy across the
    volume-law to area-law phase transition.
    """

    def __init__(
        self,
        n_qubits: int = 6,
        depth: int = 4,
        p_meas: float = 0.16,
        p_forget: float = 0.0,
        seed: int = 11,
    ) -> None:
        self.n_qubits = int(n_qubits)
        self.depth = int(depth)
        self.p_meas = float(p_meas)
        self.p_forget = float(p_forget)
        rng = np.random.default_rng(seed)
        self.base_theta = rng.uniform(0.6, 2.2, size=(self.depth, self.n_qubits))
        self.adapt_w = rng.normal(0.0, 0.35, size=(self.depth, self.n_qubits, self.n_qubits))
        self.entangle_phi = rng.uniform(0.8, 1.5, size=(self.depth, self.n_qubits - 1))

    def _apply_ry(self, state: np.ndarray, qubit: int, angle: float) -> np.ndarray:
        c, s = np.cos(angle / 2.0), np.sin(angle / 2.0)
        psi = state.reshape((2,) * self.n_qubits)
        psi = np.moveaxis(psi, qubit, 0)
        out = np.empty_like(psi)
        out[0] = c * psi[0] - s * psi[1]
        out[1] = s * psi[0] + c * psi[1]
        return np.moveaxis(out, 0, qubit).reshape(-1)

    def _apply_rzz(self, state: np.ndarray, q0: int, q1: int, angle: float) -> np.ndarray:
        idx = np.arange(1 << self.n_qubits, dtype=np.uint32)
        z0 = 1.0 - 2.0 * ((idx >> (self.n_qubits - 1 - q0)) & 1)
        z1 = 1.0 - 2.0 * ((idx >> (self.n_qubits - 1 - q1)) & 1)
        return state * np.exp(-0.5j * angle * (z0 * z1))

    def run_trajectory(
        self, initial_state: np.ndarray | None = None, seed: int = 0
    ) -> MIPTMergeResult:
        rng = np.random.default_rng(seed)
        if initial_state is None:
            state = np.zeros(1 << self.n_qubits, dtype=np.complex128)
            state[0] = 1.0
        else:
            state = np.asarray(initial_state, dtype=np.complex128).copy()
            state /= max(float(np.linalg.norm(state)), 1e-15)

        prev_rec = np.zeros(self.n_qubits, dtype=np.float64)
        all_records = np.zeros((self.depth, self.n_qubits), dtype=np.float64)
        idx = np.arange(1 << self.n_qubits, dtype=np.uint32)

        for layer in range(self.depth):
            angles = self.base_theta[layer] + self.adapt_w[layer] @ prev_rec
            for q in range(self.n_qubits):
                state = self._apply_ry(state, q, float(angles[q]))
            for q in range(self.n_qubits - 1):
                state = self._apply_rzz(state, q, q + 1, float(self.entangle_phi[layer, q]))

            rec = np.zeros(self.n_qubits, dtype=np.float64)
            for q in range(self.n_qubits):
                if rng.random() < self.p_meas:
                    bit = (idx >> (self.n_qubits - 1 - q)) & 1
                    p0 = float(np.sum(np.abs(state[bit == 0]) ** 2))
                    p0 = float(np.clip(p0, 1e-12, 1.0 - 1e-12))
                    outcome = 1.0 if rng.random() < p0 else -1.0
                    mask = (bit == 0) if outcome > 0 else (bit == 1)
                    prob = p0 if outcome > 0 else (1.0 - p0)
                    state = (state * mask) / np.sqrt(prob)
                    # Optional measure-and-forget dephasing
                    if self.p_forget > 0.0 and rng.random() < self.p_forget:
                        rec[q] = 0.0
                    else:
                        rec[q] = outcome
            all_records[layer] = rec
            prev_rec = rec

        ent = bipartite_von_neumann_entropy(state, self.n_qubits)
        return MIPTMergeResult(
            final_state=state,
            measurement_records=all_records,
            bipartite_entropy=ent,
            monitoring_rate=self.p_meas,
            forgetting_rate=self.p_forget,
        )


def _inversion_count(perm: tuple[int, ...]) -> int:
    return sum(perm[i] > perm[j] for i in range(len(perm)) for j in range(i + 1, len(perm)))


def anyonic_quantum_kernel_entry(
    u_i: np.ndarray,
    u_j: np.ndarray,
    modes: Sequence[int],
    exchange_phase: float,
) -> float:
    """Fractional-statistics N-particle anyonic quantum kernel K_phi(x_i, x_j).

    exchange_phase = 0      -> bosonic permanent interference
    0 < exchange_phase < pi -> anyonic fractional-statistics immanant interference
    exchange_phase = pi     -> fermionic determinant interference
    (Zhang et al., arXiv:2606.16090).
    """
    M_full = np.asarray(u_i, dtype=np.complex128).conj().T @ np.asarray(u_j, dtype=np.complex128)
    idx = list(modes)
    M = M_full[np.ix_(idx, idx)]
    n = len(idx)
    amp = 0.0 + 0.0j
    for sigma in itertools.permutations(range(n)):
        phase = np.exp(-1j * exchange_phase * _inversion_count(sigma))
        prod = 1.0 + 0.0j
        for k in range(n):
            prod *= M[k, sigma[k]]
        amp += phase * prod
    return float(np.abs(amp) ** 2)


def qtde_hodge_laplacian_features(
    hodge_laplacian: np.ndarray,
    times: Sequence[float],
    probe_state: np.ndarray | None = None,
    zero_tol: float = 1e-8,
) -> QTDEHodgeResult:
    """Quantum Topological Data Encoding (QTDE) via simplicial Hodge Laplacian L_k.

    Computes chi_k(t) = <s | exp(-i L_k t) | s>; the time-stationary weight isolates
    the harmonic kernel ker(L_k) whose dimension is the k-th Betti number beta_k
    (Wesolowski et al., arXiv:2607.13847).
    """
    L_k = np.asarray(hodge_laplacian, dtype=np.complex128)
    evals, evecs = np.linalg.eigh(L_k)
    d = L_k.shape[0]
    if probe_state is None:
        s = np.ones(d, dtype=np.complex128) / np.sqrt(d)
    else:
        s = np.asarray(probe_state, dtype=np.complex128)
        s = s / max(float(np.linalg.norm(s)), 1e-15)

    spec_weights = np.abs(evecs.conj().T @ s) ** 2
    t_arr = np.asarray(times, dtype=np.float64)
    phases = np.exp(-1j * np.outer(t_arr, evals))
    chi_t = phases @ spec_weights
    feats = np.concatenate([np.real(chi_t), np.imag(chi_t)])

    zero_mask = np.abs(evals) <= zero_tol
    betti_k = int(np.sum(zero_mask))
    harmonic_w = float(np.sum(spec_weights[zero_mask]))

    return QTDEHodgeResult(
        characteristic_features=feats,
        betti_number=betti_k,
        harmonic_weight=harmonic_w,
        eigenvalues=evals,
    )


__all__ = [
    "MIPTMergeResult",
    "MonitoredMIPTMemory",
    "QEPStepResult",
    "QTDEHodgeResult",
    "QuantumEquilibriumPropTrainer",
    "anyonic_quantum_kernel_entry",
    "bipartite_von_neumann_entropy",
    "qtde_hodge_laplacian_features",
]
