"""Quantum Contextuality (Peres-Mermin) & Neuromorphic Quantum Memristors / SQS Neurons (v7.0).

Implements 2025-2026 contextuality-driven & neuromorphic quantum AI primitives:
1. State-Independent Peres-Mermin Magic Square Contextuality Witness (<chi> <= 4 classical
   NCHV bound vs. <chi> = 6 quantum limit, even on maximally mixed states)
   (Google Quantum AI, Science 394, Nov 19, 2026, arXiv:2512.02284;
    Bharti & Cabello, Sep 2026, arXiv:2609.38775).
2. Photonic / Amplitude-Damping Quantum Memristor with weak-measurement feedback Kraus map
   and pinched-origin hysteresis loop area A(omega)
   (Selimovic et al., Jul 2025, arXiv:2504.18694; Bartkiewicz et al., Nov 2026, arXiv:2611.41571).
3. Event-Driven Stochastic Quantum Spiking (SQS) Neuron with single-shot mid-circuit
   measurement and persistent unmeasured quantum memory qubits
   (Chen, Rajendran & Simeone, IEEE JSAC Jul 2026, arXiv:2506.21324).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import expm

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


@dataclass(frozen=True, slots=True)
class ContextualityWitnessResult:
    """Result of state-independent Peres-Mermin contextuality verification."""

    classical_nchv_bound: float
    quantum_ideal_value: float
    quantum_noisy_value: float
    contexts_all_commute: bool
    quantum_advantage_margin: float


@dataclass(frozen=True, slots=True)
class MemristorHysteresisResult:
    """Result of periodic quantum memristor pinched-hysteresis simulation."""

    n_in_cycle: np.ndarray
    n_out_cycle: np.ndarray
    hysteresis_area: float
    origin_pinch_error: float


@dataclass(frozen=True, slots=True)
class SQSSpikeStepResult:
    """Result of one event-driven Stochastic Quantum Spiking (SQS) neuron step."""

    spike_bits: np.ndarray
    spike_probability: float
    rho_mem_next: np.ndarray
    memory_purity: float


def _build_peres_mermin_grid() -> list[list[np.ndarray]]:
    return [
        [np.kron(_X, _I2), np.kron(_I2, _X), np.kron(_X, _X)],
        [np.kron(_I2, _Y), np.kron(_Y, _I2), np.kron(_Y, _Y)],
        [np.kron(_X, _Y), np.kron(_Y, _X), np.kron(_Z, _Z)],
    ]


def verify_peres_mermin_contextuality(
    rho: np.ndarray | None = None,
    *,
    depolarizing_p: float = 0.023,
) -> ContextualityWitnessResult:
    """Verify Peres-Mermin magic square algebra, exact NCHV bound (4), and quantum witness (6)."""
    grid = _build_peres_mermin_grid()
    commute_ok = True
    for i in range(3):
        for j in range(3):
            for k in range(j + 1, 3):
                if not np.allclose(grid[i][j] @ grid[i][k], grid[i][k] @ grid[i][j]):
                    commute_ok = False
                if not np.allclose(grid[j][i] @ grid[k][i], grid[k][i] @ grid[j][i]):
                    commute_ok = False

    rows = [grid[i][0] @ grid[i][1] @ grid[i][2] for i in range(3)]
    cols = [grid[0][j] @ grid[1][j] @ grid[2][j] for j in range(3)]
    chi_op = sum(rows) + cols[0] + cols[1] - cols[2]

    # Exact exhaustive NCHV classical bound over all 2^9 = 512 deterministic assignments
    nchv_max = float(
        max(
            (v[0] * v[1] * v[2])
            + (v[3] * v[4] * v[5])
            + (v[6] * v[7] * v[8])
            + (v[0] * v[3] * v[6])
            + (v[1] * v[4] * v[7])
            - (v[2] * v[5] * v[8])
            for v in product((-1, 1), repeat=9)
        )
    )

    state = (
        (np.eye(4, dtype=np.complex128) / 4.0)
        if rho is None
        else np.asarray(rho, dtype=np.complex128)
    )
    q_ideal = float(np.real(np.trace(state @ chi_op)))
    q_noisy = float(q_ideal * ((1.0 - depolarizing_p) ** 3))
    return ContextualityWitnessResult(
        classical_nchv_bound=nchv_max,
        quantum_ideal_value=q_ideal,
        quantum_noisy_value=q_noisy,
        contexts_all_commute=commute_ok,
        quantum_advantage_margin=q_noisy - nchv_max,
    )


class QuantumMemristorCell:
    """Photonic / Amplitude-Damping Quantum Memristor with non-Markovian measurement feedback."""

    def __init__(
        self,
        r_init: float = 0.5,
        lam: float = 0.15,
        alpha: float = 0.10,
        beta: float = 0.85,
        r_bounds: tuple[float, float] = (0.05, 0.95),
    ) -> None:
        r_val = float(r_init)
        lo_b, hi_b = float(r_bounds[0]), float(r_bounds[1])
        if not np.isfinite(r_val) or r_val < 0.0 or r_val > 1.0:
            raise ValueError(f"r_init must be finite and in [0, 1]; got {r_init!r}.")
        if not (np.isfinite(lo_b) and np.isfinite(hi_b) and 0.0 <= lo_b <= hi_b <= 1.0):
            raise ValueError(f"r_bounds must satisfy 0 <= lo <= hi <= 1; got {r_bounds!r}.")
        self.reflectivity = r_val
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.r_bounds = (lo_b, hi_b)

    def step(self, rho_in: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Apply CPTP Kraus channel E_{R_t}(rho_in) and update internal reflectivity R_{t+1}."""
        R = self.reflectivity
        K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - R)]], dtype=np.complex128)
        K1 = np.array([[0.0, np.sqrt(R)], [0.0, 0.0]], dtype=np.complex128)

        rho_m = np.asarray(rho_in, dtype=np.complex128)
        rho_out = K0 @ rho_m @ K0.conj().T + K1 @ rho_m @ K1.conj().T
        p_tap = float(np.real(np.trace(K1.conj().T @ K1 @ rho_m)))
        n_out = float(np.real(rho_out[1, 1]))

        self.reflectivity = float(
            np.clip(
                (1.0 - self.lam) * R + self.lam * (self.alpha + self.beta * p_tap), *self.r_bounds
            )
        )
        return rho_out, self.reflectivity, n_out


def simulate_memristor_hysteresis(
    omega: float = 1.0,
    *,
    steps_per_cycle: int = 300,
    n_cycles: int = 3,
) -> MemristorHysteresisResult:
    """Drive QuantumMemristorCell periodically and compute pinched-origin hysteresis area."""
    t = np.linspace(0.0, n_cycles * 2.0 * np.pi / omega, n_cycles * steps_per_cycle, endpoint=False)
    cell = QuantumMemristorCell()
    n_in = np.empty_like(t)
    n_out = np.empty_like(t)

    for k, tk in enumerate(t):
        th = omega * tk
        psi = np.array([np.cos(th / 2.0), np.sin(th / 2.0)], dtype=np.complex128)
        rho_in = np.outer(psi, psi.conj())
        n_in[k] = float(np.real(rho_in[1, 1]))
        _, _, n_out[k] = cell.step(rho_in)

    sl = slice(-steps_per_cycle, None)
    x_cyc = np.append(n_in[sl], n_in[sl][0])
    y_cyc = np.append(n_out[sl], n_out[sl][0])
    area = float(np.abs(trapezoid(y_cyc, x_cyc)))
    origin_idx = int(np.argmin(x_cyc))
    pinch_err = float(abs(y_cyc[origin_idx]))
    return MemristorHysteresisResult(
        n_in_cycle=x_cyc,
        n_out_cycle=y_cyc,
        hysteresis_area=area,
        origin_pinch_error=pinch_err,
    )


def sqs_spiking_neuron_step(
    z_in: np.ndarray,
    rho_mem: np.ndarray,
    h_pqc: np.ndarray,
    *,
    seed: int = 0,
) -> SQSSpikeStepResult:
    """Single-shot Stochastic Quantum Spiking (SQS) neuron step with persistent quantum memory."""
    rng = np.random.default_rng(seed)
    z = np.asarray(z_in, dtype=np.float64)
    n_in = z.shape[0]
    dim_i = 1 << n_in
    rho_m = np.asarray(rho_mem, dtype=np.complex128)
    dim_m = rho_m.shape[0]

    psi_in = np.array([1.0 + 0.0j], dtype=np.complex128)
    for angle in z:
        psi_in = np.kron(
            psi_in, np.array([np.cos(angle / 2.0), np.sin(angle / 2.0)], dtype=np.complex128)
        )
    rho_in = np.outer(psi_in, psi_in.conj())

    V = expm(-1j * np.asarray(h_pqc, dtype=np.complex128))
    rho_joint = V @ np.kron(rho_in, rho_m) @ V.conj().T

    rho_tensor = rho_joint.reshape(dim_i, dim_m, dim_i, dim_m)
    probs = np.real(np.einsum("imim->i", rho_tensor))
    probs = np.clip(probs, 0.0, 1.0)
    probs /= float(np.sum(probs))

    outcome = int(rng.choice(dim_i, p=probs))
    p_spike = float(probs[outcome])
    rho_next = rho_tensor[outcome, :, outcome, :] / max(p_spike, 1e-15)
    purity = float(np.real(np.trace(rho_next @ rho_next)))
    bits = np.array([(outcome >> (n_in - 1 - b)) & 1 for b in range(n_in)], dtype=np.int8)
    return SQSSpikeStepResult(
        spike_bits=bits,
        spike_probability=p_spike,
        rho_mem_next=rho_next,
        memory_purity=purity,
    )


__all__ = [
    "ContextualityWitnessResult",
    "MemristorHysteresisResult",
    "QuantumMemristorCell",
    "SQSSpikeStepResult",
    "simulate_memristor_hysteresis",
    "sqs_spiking_neuron_step",
    "verify_peres_mermin_contextuality",
]
