"""HQ-QID v10.0 Apex — Quantum Integrated Information (Phi_Q), Global Workspace, VBQAI & QDP.

Implements 2025-2026 breakthroughs in cognitive integration, world modeling, cryptographic
verifiability, and quantum privacy:
- Quantum Integrated Information (Phi_Q^QMI & Phi_Q^Bures) with O(2^n) pure-state Schmidt
  shortcut (arXiv:2502.12016; arXiv:2601.10958)
- Softmax-Free Quantum Global Workspace Ignition & Exact CPTP Lindblad World-Model Rollout
  (arXiv:2607.11909; arXiv:2608.19779; arXiv:2608.05371; arXiv:2604.18643)
- Clifford-Twirled Verifiable Blind Quantum AI Inference (CT-VBQAI) with bounded soundness
  error (arXiv:2610.13211; arXiv:2601.07111; arXiv:2510.08548)
- Trace & Bures-Wasserstein Calibrated Minimal-Noise (epsilon, delta)-Quantum Differential
  Privacy via exact Quantum Hockey-Stick Divergence (arXiv:2605.24166; arXiv:2602.10510;
  arXiv:2503.22823)
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import expm

_I2 = np.eye(2, dtype=np.complex128)
_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_SP = np.array([[0, 1], [0, 0]], dtype=np.complex128)
_SM = np.array([[0, 0], [1, 0]], dtype=np.complex128)


def _partial_trace_qubits(rho: np.ndarray, keep: list[int], n_qubits: int) -> np.ndarray:
    keep_s = sorted(keep)
    trace_out = [q for q in range(n_qubits) if q not in keep_s]
    dims = [2] * n_qubits
    rho_t = rho.reshape(dims + dims)
    perm = keep_s + trace_out + [q + n_qubits for q in keep_s] + [q + n_qubits for q in trace_out]
    rho_p = np.transpose(rho_t, perm)
    d_keep, d_trace = 2 ** len(keep_s), 2 ** len(trace_out)
    return np.einsum("ijkj->ik", rho_p.reshape(d_keep, d_trace, d_keep, d_trace))


def _vn_entropy_bits(rho: np.ndarray, tol: float = 1e-15) -> float:
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > tol]
    return float(-np.sum(evals * np.log2(evals)))


def _uhlmann_fid(rho: np.ndarray, sigma: np.ndarray, tol: float = 1e-15) -> float:
    evals, evecs = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    evals = np.where(evals > tol, evals, 0.0)
    sr = (evecs * np.sqrt(evals)) @ evecs.conj().T
    inner = sr @ (0.5 * (sigma + sigma.conj().T)) @ sr
    ie = np.linalg.eigvalsh(0.5 * (inner + inner.conj().T))
    ie = ie[ie > tol]
    return float(np.clip(float(np.sum(np.sqrt(ie))) ** 2, 0.0, 1.0))


def _reorder_product(
    rho_a: np.ndarray, rho_b: np.ndarray, sub_a: list[int], sub_b: list[int], n_qubits: int
) -> np.ndarray:
    prod = np.kron(rho_a, rho_b)
    order = sub_a + sub_b
    inv_perm = [0] * n_qubits
    for idx, q in enumerate(order):
        inv_perm[q] = idx
    dims = [2] * n_qubits
    t = prod.reshape(dims + dims)
    perm = inv_perm + [p + n_qubits for p in inv_perm]
    return np.transpose(t, perm).reshape(2**n_qubits, 2**n_qubits)


@dataclass(frozen=True, slots=True)
class QuantumIITResult:
    """Minimum-bipartition Quantum Integrated Information diagnostics."""

    phi_qmi_bits: float
    mip_qmi: tuple[tuple[int, ...], tuple[int, ...]]
    phi_bures: float
    mip_bures: tuple[tuple[int, ...], tuple[int, ...]]


def quantum_iit_phi(rho: np.ndarray, n_qubits: int) -> QuantumIITResult:
    """Compute exact minimum-bipartition Phi_Q^QMI and Phi_Q^Bures."""
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n_qubits, exponent_scale=2, itemsize=16, copies=4, label="Quantum IIT Phi"
    )
    s_whole = _vn_entropy_bits(rho)
    min_qmi, min_bures = np.inf, np.inf
    mip_qmi: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    mip_bures: tuple[tuple[int, ...], tuple[int, ...]] = ((), ())
    qubits = list(range(n_qubits))

    for k in range(1, n_qubits // 2 + 1):
        for sub_a_t in combinations(qubits, k):
            if 2 * k == n_qubits and 0 not in sub_a_t:
                continue
            sub_a = list(sub_a_t)
            sub_b = [q for q in qubits if q not in sub_a]
            rho_a = _partial_trace_qubits(rho, sub_a, n_qubits)
            rho_b = _partial_trace_qubits(rho, sub_b, n_qubits)
            qmi = max(0.0, _vn_entropy_bits(rho_a) + _vn_entropy_bits(rho_b) - s_whole)
            rho_prod = _reorder_product(rho_a, rho_b, sub_a, sub_b, n_qubits)
            d_b = float(np.sqrt(max(0.0, 2.0 * (1.0 - np.sqrt(_uhlmann_fid(rho, rho_prod))))))
            if qmi < min_qmi:
                min_qmi, mip_qmi = qmi, (tuple(sub_a), tuple(sub_b))
            if d_b < min_bures:
                min_bures, mip_bures = d_b, (tuple(sub_a), tuple(sub_b))

    return QuantumIITResult(
        phi_qmi_bits=float(min_qmi),
        mip_qmi=mip_qmi,
        phi_bures=float(min_bures),
        mip_bures=mip_bures,
    )


def pure_state_bures_phi_fast(psi: np.ndarray, n_qubits: int) -> float:
    """Exact O(2^n) pure-state Bures Phi_Q via Schmidt identity F = sum_k lambda_k^3."""
    psi_arr = np.asarray(psi, dtype=np.complex128)
    if not np.all(np.isfinite(psi_arr)):
        raise ValueError("psi must contain only finite entries.")
    norm = float(np.linalg.norm(psi_arr))
    if not np.isfinite(norm) or norm <= 1e-15:
        raise ValueError("psi must have finite non-zero norm.")
    psi_n = psi_arr / norm
    psi_t = psi_n.reshape([2] * n_qubits)
    min_bures = np.inf
    qubits = list(range(n_qubits))
    for k in range(1, n_qubits // 2 + 1):
        for sub_a_t in combinations(qubits, k):
            if 2 * k == n_qubits and 0 not in sub_a_t:
                continue
            sub_a = list(sub_a_t)
            sub_b = [q for q in qubits if q not in sub_a]
            mat = np.transpose(psi_t, sub_a + sub_b).reshape(2 ** len(sub_a), 2 ** len(sub_b))
            lam = np.linalg.svd(mat, compute_uv=False) ** 2
            fid = float(np.clip(np.sum(lam**3), 0.0, 1.0))
            min_bures = min(min_bures, float(np.sqrt(max(0.0, 2.0 * (1.0 - np.sqrt(fid))))))
    return float(min_bures)


def _two_qubit_op(op1: np.ndarray, q1: int, op2: np.ndarray, q2: int, n_qubits: int) -> np.ndarray:
    ops = [_I2] * n_qubits
    ops[q1], ops[q2] = op1, op2
    res = ops[0]
    for m in ops[1:]:
        res = np.kron(res, m)
    return res


def quantum_global_workspace_ignition(
    rho_init: np.ndarray,
    salience_obs: np.ndarray,
    *,
    n_modules: int = 2,
    tau: float = np.pi / 3.0,
    zz_coupling: float = 0.6,
) -> tuple[np.ndarray, list[float]]:
    """Softmax-free Hamiltonian ignition broadcasting salient concept modules into workspace qubit
    0.
    """
    from ..compute.kernel import check_qubit_memory_budget

    n_qubits = 1 + n_modules
    check_qubit_memory_budget(
        n_qubits, exponent_scale=2, itemsize=16, copies=4, label="Quantum Global Workspace ignition"
    )
    h_ign = np.zeros((2**n_qubits, 2**n_qubits), dtype=np.complex128)
    saliences: list[float] = []
    for k in range(1, n_qubits):
        rho_mk = _partial_trace_qubits(rho_init, [k], n_qubits)
        g_k = float(np.real(np.trace(rho_mk @ salience_obs)))
        saliences.append(g_k)
        h_ign += g_k * (
            _two_qubit_op(_SP, 0, _SM, k, n_qubits) + _two_qubit_op(_SM, 0, _SP, k, n_qubits)
        )
        h_ign += (zz_coupling * (0.5 + abs(g_k))) * _two_qubit_op(_Z, 0, _Z, k, n_qubits)
    u_ign = expm(-1j * h_ign * tau)
    return u_ign @ rho_init @ u_ign.conj().T, saliences


@dataclass(frozen=True, slots=True)
class LindbladRolloutResult:
    """Outputs of exact CPTP semigroup Lindblad world-model imagination rollout."""

    rho_final: np.ndarray
    obs_trajectory: list[float]
    final_observable: float
    max_trace_error: float
    max_hermiticity_error: float
    min_eigenvalue: float


def lindblad_cptp_world_rollout(
    rho0: np.ndarray,
    hamiltonian: np.ndarray,
    jump_ops: list[tuple[float, np.ndarray]],
    *,
    dt: float = 0.2,
    steps: int = 20,
    observable: np.ndarray,
) -> LindbladRolloutResult:
    """Exact CPTP semigroup rollout via column-stacked GKSL Liouvillian matrix exponential."""
    d = rho0.shape[0]
    id_d = np.eye(d, dtype=np.complex128)
    liouv = -1j * (np.kron(id_d, hamiltonian) - np.kron(hamiltonian.T, id_d))
    for gamma, lk in jump_ops:
        ldl = lk.conj().T @ lk
        liouv += gamma * (
            np.kron(lk.conj(), lk) - 0.5 * np.kron(id_d, ldl) - 0.5 * np.kron(ldl.T, id_d)
        )
    p_dt = expm(liouv * dt)

    vec_rho = rho0.reshape(-1, order="F")
    max_tr, max_herm, min_eig = 0.0, 0.0, np.inf
    traj = [float(np.real(np.trace(rho0 @ observable)))]
    rho = rho0.copy()

    for _ in range(steps):
        vec_rho = p_dt @ vec_rho
        rho = vec_rho.reshape((d, d), order="F")
        traj.append(float(np.real(np.trace(rho @ observable))))
        max_tr = max(max_tr, float(abs(np.trace(rho) - 1.0)))
        max_herm = max(max_herm, float(np.linalg.norm(rho - rho.conj().T, "fro")))
        min_eig = min(
            min_eig, float(np.min(np.real(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T)))))
        )

    return LindbladRolloutResult(
        rho_final=rho,
        obs_trajectory=traj,
        final_observable=traj[-1],
        max_trace_error=max_tr,
        max_hermiticity_error=max_herm,
        min_eigenvalue=min_eig,
    )


@dataclass(frozen=True, slots=True)
class VBQAIVerificationResult:
    """Clifford-Twirled Verifiable Blind Quantum AI Inference soundness report."""

    entanglement_fidelity: float
    avg_gate_fidelity: float
    single_trap_detect_prob: float
    required_traps_for_alpha: int
    total_detect_prob: float


def clifford_twirl_verify_inference(
    adversarial_kraus: list[np.ndarray],
    *,
    soundness_alpha: float = 1e-4,
) -> VBQAIVerificationResult:
    """Compute exact 2-design Clifford-twirl trap detection probability and required trap budget."""
    d = adversarial_kraus[0].shape[0]
    f_ent = float(sum(abs(np.trace(K)) ** 2 for K in adversarial_kraus) / (d**2))
    f_avg = float((d * f_ent + 1.0) / (d + 1.0))
    p_det = max(0.0, 1.0 - f_avg)
    if p_det <= 1e-15:
        n_traps = 0
        total_det = 0.0
    else:
        n_traps = int(np.ceil(np.log(1.0 / soundness_alpha) / np.log(1.0 / max(f_avg, 1e-15))))
        total_det = float(1.0 - f_avg**n_traps)
    return VBQAIVerificationResult(
        entanglement_fidelity=f_ent,
        avg_gate_fidelity=f_avg,
        single_trap_detect_prob=p_det,
        required_traps_for_alpha=n_traps,
        total_detect_prob=total_det,
    )


def quantum_hockey_stick_divergence(rho: np.ndarray, sigma: np.ndarray, eps: float) -> float:
    """Exact quantum hockey-stick divergence E_{e^eps}(rho || sigma) = Tr[(rho - e^eps sigma)_+]."""
    diff = rho - np.exp(eps) * sigma
    evals = np.linalg.eigvalsh(0.5 * (diff + diff.conj().T))
    return float(np.sum(evals[evals > 0.0]))


@dataclass(frozen=True, slots=True)
class QDPCalibrationResult:
    """Minimal-noise (epsilon, delta)-QDP calibration calibrated in Bures-Wasserstein or Trace
    distance.
    """

    trace_radius_kappa: float
    optimal_depolarizing_p: float
    born_margin_retention: float
    worst_case_hockey_stick: float


def calibrate_qdp_depolarizing(
    *,
    eps: float,
    delta: float,
    d: int,
    bures_radius_w: float | None = None,
    trace_radius_kappa: float | None = None,
) -> QDPCalibrationResult:
    """Exact minimal depolarizing rate p* achieving (eps, delta)-QDP with maximum Born utility."""
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be finite and >= 0.")
    if not np.isfinite(delta) or not (0.0 <= delta <= 1.0):
        raise ValueError("delta must be in [0, 1].")
    if int(d) < 2:
        raise ValueError("Hilbert-space dimension d must be >= 2.")
    d = int(d)
    if trace_radius_kappa is None:
        w = min(float(0.3 if bures_radius_w is None else bures_radius_w), np.sqrt(2.0))
        kappa = float(w * np.sqrt(max(0.0, 1.0 - (w**2) / 4.0)))
    else:
        kappa = float(trace_radius_kappa)

    p_star = 0.0 if delta >= kappa else float(d * (kappa - delta) / (d * kappa + np.exp(eps) - 1.0))
    e0 = np.zeros((d, d), dtype=np.complex128)
    e1 = np.zeros((d, d), dtype=np.complex128)
    e0[0, 0] = 1.0
    e1[1, 1] = 1.0
    rho_wc = kappa * e0 + (1.0 - kappa) * e1
    d_rho = (1.0 - p_star) * rho_wc + p_star * np.eye(d, dtype=np.complex128) / d
    d_sig = (1.0 - p_star) * e1 + p_star * np.eye(d, dtype=np.complex128) / d
    hs = quantum_hockey_stick_divergence(d_rho, d_sig, eps)
    return QDPCalibrationResult(
        trace_radius_kappa=kappa,
        optimal_depolarizing_p=p_star,
        born_margin_retention=1.0 - p_star,
        worst_case_hockey_stick=hs,
    )


__all__ = [
    "LindbladRolloutResult",
    "QDPCalibrationResult",
    "QuantumIITResult",
    "VBQAIVerificationResult",
    "calibrate_qdp_depolarizing",
    "clifford_twirl_verify_inference",
    "lindblad_cptp_world_rollout",
    "pure_state_bures_phi_fast",
    "quantum_global_workspace_ignition",
    "quantum_hockey_stick_divergence",
    "quantum_iit_phi",
]
