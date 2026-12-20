"""Hybrid DV-CV Qubit-Bosonic Oscillator Encoding & Analog Rydberg Blockade Solver (v5.0).

Implements two 2025-2026 hardware-native physical quantum AI paradigms:
1. Hybrid Discrete-Continuous Variable (DV-CV) Qubit-Bosonic Oscillator encoding
   using universal Conditional Displacement CD(alpha), SNAP, Resonant Jaynes-Cummings,
   Self-Kerr non-Gaussianity, and finite-energy GKP grid states
   (Kemper et al., arXiv:2511.13882; Prabhu et al., arXiv:2604.13177;
    Nobakht & Kassal, arXiv:2604.19163; Rudolph et al., arXiv:2609.40226).
2. Analog Neutral-Atom Rydberg Blockade direct non-autoregressive constraint solver
   and OTOC-calibrated Rydberg Quantum Reservoir Computer (QRC)
   (Byun et al., arXiv:2610.39670; Liu et al., arXiv:2602.00610;
    Garrigues et al., arXiv:2611.08821; Jeong & Kim, arXiv:2602.17991).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, diags
from scipy.sparse import eye as speye
from scipy.sparse import kron as spkron
from scipy.sparse.linalg import eigsh, expm_multiply


@dataclass(frozen=True, slots=True)
class DVCVEncodingResult:
    """Result of hybrid qubit-bosonic oscillator character/semantic encoding."""

    state: np.ndarray
    n_fock: int
    mean_photon_number: float
    qubit_z_expectation: float
    fock_probabilities: np.ndarray
    wigner_origin: float


@dataclass(frozen=True, slots=True)
class RydbergBlockadeResult:
    """Result of analog neutral-atom Rydberg blockade constraint solving."""

    best_bitstring: str
    best_probability: float
    ground_energy: float
    blockade_radius_um: float
    blockade_violations: int
    independent_set_size: int
    site_excitations: np.ndarray


class HybridDVCVSemanticEncoder:
    """Universal Hybrid DV-CV Qubit-Bosonic Oscillator Encoder in truncated Fock space.

    Combines a discrete qubit register (dim 2) with a continuous-variable bosonic
    oscillator truncated to ``n_fock`` Fock levels (total Hilbert space dim = 2 * n_fock).
    Supports Conditional Displacement CD(alpha), SNAP, resonant Jaynes-Cummings,
    non-Gaussian Self-Kerr gates, and finite-energy GKP |0_GKP> preparation.
    """

    def __init__(self, n_fock: int = 24) -> None:
        if n_fock < 4:
            raise ValueError("n_fock must be >= 4.")
        self.n_fock = int(n_fock)
        a = np.diag(np.sqrt(np.arange(1, self.n_fock, dtype=np.complex128)), k=1)
        adag = a.conj().T
        self.a = a
        self.adag = adag
        self.n_hat = adag @ a
        self.q_hat = (a + adag) / np.sqrt(2.0)
        self.p_hat = -1j * (a - adag) / np.sqrt(2.0)

        self.I_q = np.eye(2, dtype=np.complex128)
        self.I_b = np.eye(self.n_fock, dtype=np.complex128)
        self.sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        self.sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
        self.sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        self.sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
        self.sm = self.sp.conj().T
        # Bosonic parity operator (-1)^n for Wigner function at origin: W(0) = (2/pi) <(-1)^n>
        self.parity_b = np.diag((-1.0) ** np.arange(self.n_fock, dtype=np.float64)).astype(
            np.complex128
        )

    def qubit_rotation(self, theta: float, phi: float) -> np.ndarray:
        """Single-qubit rotation R_phi(theta) tensor I_boson."""
        gen = np.cos(phi) * self.sx + np.sin(phi) * self.sy
        return np.kron(expm(-0.5j * theta * gen), self.I_b)

    def conditional_displacement(self, alpha: complex) -> np.ndarray:
        """Universal hybrid gate CD(alpha) = exp[sigma_z (alpha a^dag - alpha* a)]."""
        gen = np.kron(self.sz, alpha * self.adag - np.conj(alpha) * self.a)
        return expm(gen)

    def snap_gate(self, phases: np.ndarray) -> np.ndarray:
        """Selective Number-dependent Arbitrary Phase gate I_q x diag(exp(i phi_n))."""
        ph = np.asarray(phases, dtype=np.float64)
        if ph.shape[0] != self.n_fock:
            raise ValueError(f"Expected {self.n_fock} SNAP phases, got {ph.shape[0]}.")
        return np.kron(self.I_q, np.diag(np.exp(1j * ph)))

    def jaynes_cummings_gate(self, g: float, t: float) -> np.ndarray:
        """Resonant Jaynes-Cummings gate exp(-i g t (a^dag sigma_- + a sigma_+))."""
        H_jc = g * (np.kron(self.sm, self.adag) + np.kron(self.sp, self.a))
        return expm(-1j * t * H_jc)

    def self_kerr_gate(self, chi_t: float) -> np.ndarray:
        """Non-Gaussian Self-Kerr gate exp(-i (chi_t / 2) n(n-1))."""
        n_vals = np.arange(self.n_fock, dtype=np.float64)
        diag = np.exp(-0.5j * chi_t * n_vals * (n_vals - 1.0))
        return np.kron(self.I_q, np.diag(diag))

    def prepare_gkp_zero(self, delta: float = 0.42, s_max: int = 3) -> np.ndarray:
        """Prepare finite-energy approximate bosonic |0_GKP> grid state."""
        vac = np.zeros(self.n_fock, dtype=np.complex128)
        vac[0] = 1.0
        r = -np.log(max(delta, 0.2))
        r = float(np.clip(r, 0.0, 1.1))
        S_r = expm(0.5 * r * (self.a @ self.a - self.adag @ self.adag))
        sq_vac = S_r @ vac

        psi = np.zeros(self.n_fock, dtype=np.complex128)
        for s in range(-s_max, s_max + 1):
            alpha_s = np.sqrt(np.pi / 2.0) * (2 * s)
            D_s = expm(alpha_s * self.adag - np.conj(alpha_s) * self.a)
            weight = np.exp(-0.5 * (delta**2) * (2 * s * np.sqrt(np.pi)) ** 2)
            psi += weight * (D_s @ sq_vac)
        norm = float(np.linalg.norm(psi))
        return psi / max(norm, 1e-15)

    def encode_text_phase_space(
        self,
        text: str,
        *,
        kerr_strength: float = 0.35,
        jc_coupling: float = 0.25,
        use_gkp_base: bool = False,
    ) -> DVCVEncodingResult:
        """Encode arbitrary Unicode characters into a single entangled qubit-oscillator state.

        Each character maps to a phase-space displacement alpha_k = r_k exp(i phi_k)
        coupled via CD(alpha_k) and non-Gaussian Kerr/SNAP interference, creating a
        Wigner-negative cat/grid semantic state in infinite-dimensional phase space.
        """
        if not text:
            raise ValueError("text must be non-empty.")

        q0 = np.array([1.0, 0.0], dtype=np.complex128)
        if use_gkp_base:
            b0 = self.prepare_gkp_zero()
        else:
            b0 = np.zeros(self.n_fock, dtype=np.complex128)
            b0[0] = 1.0
        psi = np.kron(q0, b0)

        # Put qubit into superposition |+> to generate Schrödinger cat interference via CD
        psi = self.qubit_rotation(np.pi / 2.0, np.pi / 2.0) @ psi

        scale = 0.45 / max(np.sqrt(len(text)), 1.0)
        for pos, ch in enumerate(text):
            cp = ord(ch)
            angle = 2.0 * np.pi * ((cp * 2654435761) % 65536) / 65536.0
            radius = scale * (0.6 + 0.4 * ((cp % 37) / 36.0))
            alpha = radius * np.exp(1j * (angle + 0.17 * pos))
            psi = self.conditional_displacement(alpha) @ psi
            if kerr_strength != 0.0:
                psi = self.self_kerr_gate(kerr_strength / len(text)) @ psi
            if jc_coupling != 0.0:
                psi = self.jaynes_cummings_gate(jc_coupling, 1.0 / len(text)) @ psi

        # Final qubit interference readout rotation
        psi = self.qubit_rotation(np.pi / 2.0, 0.0) @ psi
        psi = psi / max(float(np.linalg.norm(psi)), 1e-15)

        psi_2d = psi.reshape(2, self.n_fock)
        fock_probs = np.sum(np.abs(psi_2d) ** 2, axis=0)
        n_vals = np.arange(self.n_fock, dtype=np.float64)
        mean_n = float(np.sum(fock_probs * n_vals))
        p_q0 = float(np.sum(np.abs(psi_2d[0]) ** 2))
        p_q1 = float(np.sum(np.abs(psi_2d[1]) ** 2))
        z_exp = p_q0 - p_q1

        # Bosonic Wigner function at phase-space origin: W(0,0) = (2/pi) Tr(rho_b (-1)^n)
        rho_b = psi_2d.T @ psi_2d.conj()
        wigner_0 = float((2.0 / np.pi) * np.real(np.trace(rho_b @ self.parity_b)))

        return DVCVEncodingResult(
            state=psi,
            n_fock=self.n_fock,
            mean_photon_number=mean_n,
            qubit_z_expectation=z_exp,
            fock_probabilities=fock_probs,
            wigner_origin=wigner_0,
        )


def build_rydberg_hamiltonian(
    coords_um: np.ndarray,
    omega: float,
    detunings: np.ndarray,
    c6: float = 862690.0 * 2.0 * np.pi,
) -> csr_matrix:
    """Construct sparse many-body neutral-atom Rydberg Hamiltonian (big-endian {|g>=0, |r>=1}).

    H = (Omega / 2) sum_i sigma_x^(i) - sum_i Delta_i n_i + sum_{i<j} (C6 / ||r_i - r_j||^6) n_i n_j
    Default C6 matches Rb-87 on QuEra Aquila (rad/us * um^6).
    """
    coords = np.asarray(coords_um, dtype=np.float64)
    det = np.asarray(detunings, dtype=np.float64)
    from ..compute.kernel import check_qubit_memory_budget

    n_atoms = coords.shape[0]
    check_qubit_memory_budget(
        n_atoms,
        exponent_scale=1,
        itemsize=20 * (n_atoms + 1),
        copies=3,
        label="Rydberg exact solver",
    )
    if det.shape[0] != n_atoms:
        raise ValueError("detunings length must match number of atoms.")

    dim = 1 << n_atoms
    states = np.arange(dim, dtype=np.uint32)
    bits = ((states[:, None] >> np.arange(n_atoms - 1, -1, -1, dtype=np.uint32)) & 1).astype(
        np.float64
    )

    diag = -(bits @ det)
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if dist <= 1e-9:
                raise ValueError(f"Duplicate atom coordinates at ({i}, {j}).")
            diag += (c6 / (dist**6)) * bits[:, i] * bits[:, j]

    H = diags(diag, format="csr").astype(np.complex128)
    sx = csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    if abs(omega) > 0.0:
        for i in range(n_atoms):
            term = spkron(
                spkron(speye(1 << i, format="csr"), sx, format="csr"),
                speye(1 << (n_atoms - 1 - i), format="csr"),
                format="csr",
            )
            H = H + (0.5 * omega) * term
    return H


class RydbergBlockadeDirectSolver:
    """Analog Neutral-Atom Rydberg Blockade MIS Solver & OTOC-Calibrated QRC."""

    def __init__(
        self,
        coords_um: np.ndarray,
        *,
        c6: float = 862690.0 * 2.0 * np.pi,
    ) -> None:
        self.coords_um = np.asarray(coords_um, dtype=np.float64)
        self.n_atoms = self.coords_um.shape[0]
        self.c6 = float(c6)

    def blockade_radius(self, omega: float) -> float:
        """Compute Rydberg blockade radius R_b = (C6 / Omega)^(1/6) in micrometers."""
        return float((self.c6 / max(abs(omega), 1e-12)) ** (1.0 / 6.0))

    def solve_mis_direct(
        self,
        omega: float = 2.0 * np.pi * 1.0,
        detuning: float = 2.0 * np.pi * 2.5,
        site_weights: Sequence[float] | None = None,
    ) -> RydbergBlockadeResult:
        """Solve Maximum (Weighted) Independent Set directly via Rydberg ground state.

        All edges with ||r_i - r_j|| < R_b are simultaneously enforced as hard
        non-autoregressive mutual-exclusion constraints by the van der Waals V_ij = C6 / r^6.
        """
        if site_weights is None:
            dets = np.full(self.n_atoms, detuning, dtype=np.float64)
        else:
            dets = detuning * np.asarray(site_weights, dtype=np.float64)

        H = build_rydberg_hamiltonian(self.coords_um, omega, dets, c6=self.c6)
        dim = 1 << self.n_atoms
        if dim <= 64:
            evals, evecs = np.linalg.eigh(H.toarray())
            e0 = float(evals[0])
            psi0 = evecs[:, 0]
        else:
            evals, evecs = eigsh(H, k=1, which="SA")
            e0 = float(np.real(evals[0]))
            psi0 = evecs[:, 0]

        probs = np.abs(psi0) ** 2
        best_idx = int(np.argmax(probs))
        best_bits = format(best_idx, f"0{self.n_atoms}b")

        r_b = self.blockade_radius(omega)
        violations = 0
        for i in range(self.n_atoms):
            for j in range(i + 1, self.n_atoms):
                if float(np.linalg.norm(self.coords_um[i] - self.coords_um[j])) < r_b:
                    if best_bits[i] == "1" and best_bits[j] == "1":
                        violations += 1

        states = np.arange(dim, dtype=np.uint32)
        bits = (
            (states[:, None] >> np.arange(self.n_atoms - 1, -1, -1, dtype=np.uint32)) & 1
        ).astype(np.float64)
        site_exc = probs @ bits

        return RydbergBlockadeResult(
            best_bitstring=best_bits,
            best_probability=float(probs[best_idx]),
            ground_energy=e0,
            blockade_radius_um=r_b,
            blockade_violations=violations,
            independent_set_size=best_bits.count("1"),
            site_excitations=site_exc,
        )

    def extract_qrc_features(
        self,
        x_input: np.ndarray,
        *,
        omega: float = 2.0 * np.pi * 2.5,
        delta_bias: float = 2.0 * np.pi * 1.0,
        eta: float = 2.0 * np.pi * 1.5,
        tau: float | None = None,
    ) -> np.ndarray:
        """Analog Rydberg QRC feature extractor with OTOC-optimal scrambling tau = 10 / Omega."""
        x = np.asarray(x_input, dtype=np.float64)
        if x.shape[0] != self.n_atoms:
            raise ValueError(f"Expected {self.n_atoms} input features, got {x.shape[0]}.")
        t_evol = (10.0 / omega) if tau is None else float(tau)
        dets = delta_bias + eta * x
        H = build_rydberg_hamiltonian(self.coords_um, omega, dets, c6=self.c6)

        psi0 = np.zeros(1 << self.n_atoms, dtype=np.complex128)
        psi0[0] = 1.0
        psi_t = expm_multiply(-1j * t_evol * H, psi0)
        probs = np.abs(psi_t) ** 2

        states = np.arange(1 << self.n_atoms, dtype=np.uint32)
        bits = (
            (states[:, None] >> np.arange(self.n_atoms - 1, -1, -1, dtype=np.uint32)) & 1
        ).astype(np.float64)

        single_site = probs @ bits
        pair_corr = [
            float(probs @ (bits[:, i] * bits[:, j]))
            for i in range(self.n_atoms)
            for j in range(i + 1, self.n_atoms)
        ]
        return np.concatenate([single_site, np.asarray(pair_corr, dtype=np.float64)])


__all__ = [
    "DVCVEncodingResult",
    "HybridDVCVSemanticEncoder",
    "RydbergBlockadeDirectSolver",
    "RydbergBlockadeResult",
    "build_rydberg_hamiltonian",
]
