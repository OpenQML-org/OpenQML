"""HQ-QID v12.0 Pillar 5: Entanglement Swapping & CHSH Non-Local Knowledge Web.

Pure-quantum-physics-native associative knowledge linking where concepts A and C
that have NEVER directly interacted become maximally entangled via Bell State
Measurement (BSM) on an intermediary pair (B_1, B_2) and local Pauli frame
corrections, certified by Wootters concurrence C = 1.0 and Tsirelson-bound CHSH
Bell violation S = 2*sqrt(2) ~ 2.828427 > 2.0.

Includes exact N-hop Werner-state quantum repeater closure (p_eff = p^N) and
BBPSSW entanglement distillation to restore CHSH non-locality over noisy hops.

Theoretical anchors (2025-2026):
- Certifying untrusted entanglement swapping: https://arxiv.org/abs/2611.26436
- Multi-hop repeater scheduling: https://arxiv.org/abs/2610.07991
- Swapping capacity of quantum networks: https://arxiv.org/abs/2608.11429
- CHSH-usable entanglement graphs: https://arxiv.org/abs/2605.27434
- Fiber BSM entanglement swapping: https://arxiv.org/abs/2602.15653
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _bell_states() -> list[np.ndarray]:
    """Return [|Phi+>, |Phi->, |Psi+>, |Psi->] in computational basis {|00>,|01>,|10>,|11>}."""
    inv_s2 = 1.0 / np.sqrt(2.0)
    return [
        np.array([inv_s2, 0.0, 0.0, inv_s2], dtype=np.complex128),  # (m1=0, m2=0) Phi+
        np.array([inv_s2, 0.0, 0.0, -inv_s2], dtype=np.complex128),  # (m1=1, m2=0) Phi-
        np.array([0.0, inv_s2, inv_s2, 0.0], dtype=np.complex128),  # (m1=0, m2=1) Psi+
        np.array([0.0, inv_s2, -inv_s2, 0.0], dtype=np.complex128),  # (m1=1, m2=1) Psi-
    ]


def wootters_concurrence(rho: np.ndarray) -> float:
    """Exact Wootters concurrence C(rho) for a 2-qubit density matrix."""
    yy = np.kron(_Y, _Y)
    rho_tilde = yy @ np.conj(rho) @ yy
    r_mat = rho @ rho_tilde
    evals = np.linalg.eigvals(r_mat)
    sqrt_e = np.sort(np.sqrt(np.maximum(np.real(evals), 0.0)))[::-1]
    return float(max(0.0, sqrt_e[0] - sqrt_e[1] - sqrt_e[2] - sqrt_e[3]))


def chsh_bell_value(rho: np.ndarray) -> float:
    """Compute CHSH Bell value S = <A0 B0> + <A0 B1> + <A1 B0> - <A1 B1> for |Phi+> settings."""
    a0 = _Z
    a1 = _X
    b0 = (_Z + _X) / np.sqrt(2.0)
    b1 = (_Z - _X) / np.sqrt(2.0)
    op = np.kron(a0, b0) + np.kron(a0, b1) + np.kron(a1, b0) - np.kron(a1, b1)
    return float(np.real(np.trace(rho @ op)))


@dataclass
class SwappingWebReport:
    """Exact verification metrics for entanglement swapping and multi-hop CHSH web."""

    min_bsm_branch_fidelity: float
    swapped_concurrence: float
    swapped_chsh_s: float
    chsh_violates_local_realism: bool
    n_hops: int
    per_hop_werner_p: float
    effective_werner_p: float
    analytic_closure_error: float
    multihop_concurrence: float
    multihop_chsh_s: float
    distilled_fidelity_before: float
    distilled_fidelity_after: float
    nonlocal_born_probs: np.ndarray


class EntanglementSwappingWeb:
    """Pure-quantum non-local associative web via BSM swapping and Werner repeater closure."""

    def execute_4qubit_bsm_swap(self) -> tuple[float, float, float, np.ndarray]:
        """Swap |Phi+>_{AB1} (x) |Phi+>_{B2C} via BSM on (B1, B2) + local Pauli frame on C.

        Verifies that ALL 4 BSM outcomes deterministically yield |Phi+>_{AC} with
        fidelity 1.0, Wootters concurrence 1.0, and CHSH S = 2*sqrt(2).
        """
        bells = _bell_states()
        phi_plus = bells[0]
        # 4-qubit state |Phi+>_{A, B1} (x) |Phi+>_{B2, C} reshaped to (2, 2, 2, 2)
        psi_4 = np.kron(phi_plus, phi_plus).reshape(2, 2, 2, 2)

        # Pauli frame corrections on C indexed by BSM outcome (0: I, 1: Z, 2: X, 3: ZX)
        corrections = [_I2, _Z, _X, _Z @ _X]
        fids: list[float] = []
        rho_ac = np.zeros((4, 4), dtype=np.complex128)

        for idx, bell_ket in enumerate(bells):
            bell_mat = bell_ket.reshape(2, 2)
            # Project (B1, B2) onto <bell_idx|
            ac_unnorm = np.einsum("ij,aijc->ac", np.conj(bell_mat), psi_4).reshape(4)
            prob = float(np.real(np.vdot(ac_unnorm, ac_unnorm)))
            psi_ac = ac_unnorm / np.sqrt(max(prob, 1e-15))
            # Apply local Pauli frame correction I_A (x) corr_C
            psi_ac = np.kron(_I2, corrections[idx]) @ psi_ac
            fid = float(np.abs(np.vdot(phi_plus, psi_ac)) ** 2)
            fids.append(fid)
            rho_ac += prob * np.outer(psi_ac, np.conj(psi_ac))

        conc = wootters_concurrence(rho_ac)
        chsh_s = chsh_bell_value(rho_ac)
        born_probs = np.real(np.diag(rho_ac))
        born_probs = born_probs / max(float(np.sum(born_probs)), 1e-15)
        return float(min(fids)), conc, chsh_s, born_probs

    @staticmethod
    def werner_state(p: float) -> np.ndarray:
        """2-qubit Werner state rho_W(p) = p |Phi+><Phi+| + (1 - p) I/4."""
        phi_plus = _bell_states()[0]
        return float(p) * np.outer(phi_plus, np.conj(phi_plus)) + ((1.0 - float(p)) / 4.0) * np.eye(
            4, dtype=np.complex128
        )

    def swap_two_density_matrices(self, rho1: np.ndarray, rho2: np.ndarray) -> np.ndarray:
        """Exact density-matrix BSM entanglement swapping on two arbitrary 2-qubit states."""
        bells = _bell_states()
        corrections = [_I2, _Z, _X, _Z @ _X]
        # Tensor product rho_{A B1 B2 C} of shape (2,2,2,2, 2,2,2,2)
        rho_4 = np.kron(rho1, rho2).reshape(2, 2, 2, 2, 2, 2, 2, 2)
        rho_out = np.zeros((4, 4), dtype=np.complex128)

        for idx, bell_ket in enumerate(bells):
            b_mat = bell_ket.reshape(2, 2)
            # Project B1, B2 (axes 1,2 and 5,6) onto |bell><bell|
            sub = np.einsum("ij,aijcefgd,fg->aced", np.conj(b_mat), rho_4, b_mat).reshape(4, 4)
            u_corr = np.kron(_I2, corrections[idx])
            rho_out += u_corr @ sub @ u_corr.conj().T

        return 0.5 * (rho_out + rho_out.conj().T)

    @staticmethod
    def bbpssw_distill_fidelity(fidelity: float) -> float:
        """Exact BBPSSW purification map F' = (F^2 + ((1-F)/3)^2) / (F^2 + 2F(1-F)/3 +
        5((1-F)/3)^2).
        """
        f = float(fidelity)
        num = f * f + ((1.0 - f) / 3.0) ** 2
        den = f * f + (2.0 * f * (1.0 - f)) / 3.0 + 5.0 * ((1.0 - f) / 3.0) ** 2
        return float(num / max(den, 1e-15))

    def run_swapping_web(self, n_hops: int = 3, per_hop_p: float = 0.92) -> SwappingWebReport:
        """Execute 4-qubit ideal swap, N-hop Werner repeater closure, and BBPSSW distillation."""
        min_fid, conc, chsh_s, born_probs = self.execute_4qubit_bsm_swap()

        # Exact N-hop density-matrix swapping
        if n_hops <= 0:
            rho_chain = self.werner_state(1.0)
        else:
            rho_hop = self.werner_state(per_hop_p)
            rho_chain = rho_hop.copy()
            for _ in range(n_hops - 1):
                rho_chain = self.swap_two_density_matrices(rho_chain, rho_hop)

        p_eff_analytic = float(per_hop_p**n_hops)
        rho_analytic = self.werner_state(p_eff_analytic)
        closure_err = float(np.linalg.norm(rho_chain - rho_analytic, ord="fro"))

        mh_conc = wootters_concurrence(rho_chain)
        mh_chsh = chsh_bell_value(rho_chain)

        # Demonstrate BBPSSW distillation on the N-hop link
        f_before = float(0.25 * (1.0 + 3.0 * p_eff_analytic))
        f_after = self.bbpssw_distill_fidelity(f_before)

        return SwappingWebReport(
            min_bsm_branch_fidelity=min_fid,
            swapped_concurrence=conc,
            swapped_chsh_s=chsh_s,
            chsh_violates_local_realism=bool(chsh_s > 2.0),
            n_hops=int(n_hops),
            per_hop_werner_p=float(per_hop_p),
            effective_werner_p=p_eff_analytic,
            analytic_closure_error=closure_err,
            multihop_concurrence=mh_conc,
            multihop_chsh_s=mh_chsh,
            distilled_fidelity_before=f_before,
            distilled_fidelity_after=f_after,
            nonlocal_born_probs=born_probs,
        )
