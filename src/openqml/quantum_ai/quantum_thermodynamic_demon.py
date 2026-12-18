"""HQ-QID v11.0 Genesis — Quantum Thermodynamic Maxwell-Demon Router & Catalytic Cooling.

Implements an Ergotropy-Driven Autonomous Quantum Maxwell-Demon Router:
- Exact passive-state construction and total/incoherent/coherent ergotropy extraction.
- Autonomous CPTP branch routing (zero Softmax) with Kraus completeness sum K_m^dag K_m == I.
- Universal block-controlled catalytic cooling into a cold Gibbs ancilla satisfying exact
  catalyst invariance (Tr_{SA}[U (rho_S x omega_C x tau_A) U^dag] == omega_C) and exact
  Reeb-Wolf catalytic Landauer equality: beta * Delta Q_A - Delta S_S == I(S':C':A') + D(rho'_A ||
  tau_A).
- Exact Two-Point Measurement (TPM) Jarzynski equality and Crooks fluctuation theorem verification.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np


def _herm(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + a.conj().T)


def gibbs_state(hamiltonian: np.ndarray, beta: float) -> tuple[np.ndarray, float]:
    """Return (tau_beta, Z_beta) using log-sum-exp shift for numerical stability."""
    evals, evecs = np.linalg.eigh(_herm(hamiltonian))
    e_min = float(np.min(evals))
    boltz = np.exp(-float(beta) * (evals - e_min))
    z_shifted = float(np.sum(boltz))
    probs = boltz / z_shifted
    z_exact = float(z_shifted * np.exp(-float(beta) * e_min))
    tau = _herm((evecs * probs) @ evecs.conj().T)
    return tau, z_exact


def von_neumann_entropy_nats(rho: np.ndarray, eps: float = 1e-15) -> float:
    """Exact von Neumann entropy S(rho) = -Tr(rho ln rho) in nats."""
    evals = np.linalg.eigvalsh(_herm(rho))
    pos = evals[evals > eps]
    return float(-np.sum(pos * np.log(pos)))


def quantum_relative_entropy_nats(rho: np.ndarray, sigma: np.ndarray, eps: float = 1e-15) -> float:
    """Exact quantum relative entropy D(rho || sigma) = Tr[rho (ln rho - ln sigma)] in nats."""
    rho_h = _herm(rho)
    er, ur = np.linalg.eigh(rho_h)
    es, us = np.linalg.eigh(_herm(sigma))
    pos_r = er > eps
    if not np.any(pos_r):
        return 0.0
    r_pos = er[pos_r]
    overlap_sq = np.abs(ur[:, pos_r].conj().T @ us) ** 2
    null_s = es <= eps
    if np.any(null_s) and float(np.dot(r_pos, np.sum(overlap_sq[:, null_s], axis=1))) > max(
        eps, 1e-12
    ):
        return float("inf")
    pos_s = ~null_s
    s_term = float(np.sum(r_pos * np.log(r_pos)))
    cross = float(np.dot(r_pos, overlap_sq[:, pos_s] @ np.log(es[pos_s])))
    return float(max(0.0, s_term - cross))


def _partial_trace_td(rho: np.ndarray, dims: Sequence[int], keep: Sequence[int]) -> np.ndarray:
    dims_list = [int(d) for d in dims]
    n = len(dims_list)
    keep_list = sorted(int(k) for k in keep)
    trace_out = [i for i in range(n) if i not in keep_list]
    t = rho.reshape(*(dims_list + dims_list))
    for off, ax in enumerate(reversed(trace_out)):
        cur_n = n - off
        t = np.trace(t, axis1=ax, axis2=ax + cur_n)
    d_keep = int(np.prod([dims_list[k] for k in keep_list])) if keep_list else 1
    return _herm(t.reshape(d_keep, d_keep))


def trace_distance_td(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Return 0.5 * ||rho - sigma||_1."""
    evals = np.linalg.eigvalsh(_herm(rho - sigma))
    return 0.5 * float(np.sum(np.abs(evals)))


@dataclass(frozen=True, slots=True)
class ErgotropyResult:
    """Exact passive-state and total/incoherent/coherent ergotropy report."""

    ergotropy: float
    incoherent_ergotropy: float
    coherent_ergotropy: float
    initial_energy: float
    passive_energy: float
    ergotropic_fraction: float
    rho_passive: np.ndarray
    u_extract: np.ndarray


@dataclass(frozen=True, slots=True)
class LandauerAuditReport:
    """Exact catalytic Reeb-Wolf Landauer equality and catalyst invariance audit."""

    beta: float
    heat_dumped_ancilla: float
    entropy_drop_system: float
    landauer_lhs: float
    total_correlation: float
    ancilla_relative_entropy: float
    landauer_rhs: float
    equality_residual: float
    catalyst_drift_trace_dist: float
    bound_satisfied: bool


@dataclass(frozen=True, slots=True)
class FluctuationTheoremReport:
    """Exact Two-Point Measurement Jarzynski & Crooks fluctuation theorem verification."""

    beta: float
    delta_f: float
    mean_work: float
    jarzynski_lhs: float
    jarzynski_rhs: float
    jarzynski_residual: float
    crooks_max_log_residual: float


@dataclass(frozen=True, slots=True)
class DemonRoutingResult:
    """Complete output of the Ergotropy-Driven Autonomous Quantum Maxwell-Demon Router."""

    branch_probs: np.ndarray
    branch_states: tuple[np.ndarray, ...]
    joint_sr_state: np.ndarray
    ergotropy: ErgotropyResult
    landauer_audit: LandauerAuditReport
    fluctuation_report: FluctuationTheoremReport
    extracted_work: float


class QuantumErgotropyEngine:
    """Exact passive-state construction and ergotropy extraction."""

    def __init__(self, hamiltonian: np.ndarray) -> None:
        self.hamiltonian = _herm(np.asarray(hamiltonian, dtype=np.complex128))
        evals, evecs = np.linalg.eigh(self.hamiltonian)
        order = np.argsort(evals)
        self._e_asc = evals[order]
        self._v_h = evecs[:, order]

    def compute_passive_state(self, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (rho_passive, U_ext) with U_ext @ rho @ U_ext^dag == rho_passive."""
        r_vals, v_r = np.linalg.eigh(_herm(rho))
        desc = np.argsort(r_vals)[::-1]
        r_desc = np.maximum(r_vals[desc], 0.0)
        r_desc = r_desc / max(float(np.sum(r_desc)), 1e-15)
        v_rho = v_r[:, desc]
        u_ext = self._v_h @ v_rho.conj().T
        rho_pass = _herm((self._v_h * r_desc) @ self._v_h.conj().T)
        return rho_pass, u_ext

    def evaluate(self, rho: np.ndarray) -> ErgotropyResult:
        rho_h = _herm(rho)
        rho_pass, u_ext = self.compute_passive_state(rho_h)
        e_init = float(np.real(np.trace(rho_h @ self.hamiltonian)))
        e_pass = float(np.real(np.trace(rho_pass @ self.hamiltonian)))
        erg = max(0.0, e_init - e_pass)
        # Incoherent ergotropy from energy-basis dephased state
        diag_p = np.real(np.diag(self._v_h.conj().T @ rho_h @ self._v_h))
        diag_p = np.maximum(diag_p, 0.0)
        diag_p = diag_p / max(float(np.sum(diag_p)), 1e-15)
        e_deph_pass = float(np.sum(np.sort(diag_p)[::-1] * self._e_asc))
        erg_inc = max(0.0, e_init - e_deph_pass)
        erg_coh = max(0.0, erg - erg_inc)
        e_span = max(float(self._e_asc[-1] - self._e_asc[0]), 1e-12)
        return ErgotropyResult(
            ergotropy=erg,
            incoherent_ergotropy=erg_inc,
            coherent_ergotropy=erg_coh,
            initial_energy=e_init,
            passive_energy=e_pass,
            ergotropic_fraction=float(np.clip(erg / e_span, 0.0, 1.0)),
            rho_passive=rho_pass,
            u_extract=u_ext,
        )


class CatalyticAncillaCooler:
    """Universal block-controlled catalytic cooling into a cold Gibbs ancilla."""

    def __init__(
        self,
        h_system: np.ndarray,
        h_ancilla: np.ndarray,
        beta_ancilla: float,
        dim_catalyst: int = 2,
    ) -> None:
        self.h_s = _herm(np.asarray(h_system, dtype=np.complex128))
        self.h_a = _herm(np.asarray(h_ancilla, dtype=np.complex128))
        self.d_s = self.h_s.shape[0]
        self.d_a = self.h_a.shape[0]
        self.d_c = int(dim_catalyst)
        self.beta = float(beta_ancilla)
        self.tau_a, _ = gibbs_state(self.h_a, self.beta)

    def build_catalytic_unitary(self, couplings: Sequence[float] | None = None) -> np.ndarray:
        """Construct block-controlled U_cat on H_S x H_C x H_A preserving omega_C identically."""
        if couplings is None:
            couplings = [0.5 * np.pi * (k + 1) / float(self.d_c) for k in range(self.d_c)]
        d_min = min(self.d_s, self.d_a)
        # Swap-generator Hamiltonian H_ex on H_S x H_A
        h_ex = np.zeros((self.d_s * self.d_a, self.d_s * self.d_a), dtype=np.complex128)
        for i in range(d_min):
            for j in range(i + 1, d_min):
                a = i * self.d_a + j
                b = j * self.d_a + i
                h_ex[a, b] = 1.0
                h_ex[b, a] = 1.0
        evals_ex, evecs_ex = np.linalg.eigh(h_ex)

        # Build U_cat in ordering (S, C, A)
        dim_tot = self.d_s * self.d_c * self.d_a
        u_cat = np.zeros((dim_tot, dim_tot), dtype=np.complex128)
        for k in range(self.d_c):
            gamma = float(couplings[k % len(couplings)])
            v_sa = (evecs_ex * np.exp(-1j * gamma * evals_ex)) @ evecs_ex.conj().T
            for s1 in range(self.d_s):
                for a1 in range(self.d_a):
                    row = (s1 * self.d_c + k) * self.d_a + a1
                    for s2 in range(self.d_s):
                        for a2 in range(self.d_a):
                            col = (s2 * self.d_c + k) * self.d_a + a2
                            u_cat[row, col] = v_sa[s1 * self.d_a + a1, s2 * self.d_a + a2]
        return u_cat

    def cool_and_audit(
        self,
        rho_system: np.ndarray,
        omega_catalyst: np.ndarray | None = None,
        u_cat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, LandauerAuditReport]:
        """Cool rho_system catalytically and audit the exact Reeb-Wolf Landauer equality."""
        rho_s = _herm(rho_system)
        if omega_catalyst is None:
            weights = np.linspace(1.0, 2.0, self.d_c)
            weights = weights / float(np.sum(weights))
            omega_c = np.diag(weights).astype(np.complex128)
        else:
            omega_c = _herm(omega_catalyst)
        u = self.build_catalytic_unitary() if u_cat is None else u_cat

        rho_in = np.kron(np.kron(rho_s, omega_c), self.tau_a)
        rho_out = _herm(u @ rho_in @ u.conj().T)
        dims = (self.d_s, self.d_c, self.d_a)
        rho_s_out = _partial_trace_td(rho_out, dims, keep=(0,))
        rho_c_out = _partial_trace_td(rho_out, dims, keep=(1,))
        rho_a_out = _partial_trace_td(rho_out, dims, keep=(2,))

        delta_q_a = float(np.real(np.trace(self.h_a @ (rho_a_out - self.tau_a))))
        s_s_in = von_neumann_entropy_nats(rho_s)
        s_s_out = von_neumann_entropy_nats(rho_s_out)
        delta_s_s = s_s_in - s_s_out
        lhs = self.beta * delta_q_a - delta_s_s

        s_c_out = von_neumann_entropy_nats(rho_c_out)
        s_a_out = von_neumann_entropy_nats(rho_a_out)
        s_tot_out = von_neumann_entropy_nats(rho_out)
        i_tot = max(0.0, s_s_out + s_c_out + s_a_out - s_tot_out)
        d_rel_a = quantum_relative_entropy_nats(rho_a_out, self.tau_a)
        rhs = i_tot + d_rel_a
        res = abs(lhs - rhs)
        drift = trace_distance_td(rho_c_out, omega_c)

        report = LandauerAuditReport(
            beta=self.beta,
            heat_dumped_ancilla=delta_q_a,
            entropy_drop_system=delta_s_s,
            landauer_lhs=lhs,
            total_correlation=i_tot,
            ancilla_relative_entropy=d_rel_a,
            landauer_rhs=rhs,
            equality_residual=res,
            catalyst_drift_trace_dist=drift,
            bound_satisfied=bool(lhs >= -1e-11),
        )
        return rho_s_out, rho_a_out, report


def verify_jarzynski_crooks_tpm(
    h_initial: np.ndarray,
    h_final: np.ndarray,
    unitary: np.ndarray,
    beta: float,
    prob_cutoff: float = 1e-14,
) -> FluctuationTheoremReport:
    """Verify exact Two-Point Measurement Jarzynski equality and Crooks fluctuation theorem."""
    ei, vi = np.linalg.eigh(_herm(h_initial))
    ef, vf = np.linalg.eigh(_herm(h_final))
    ei_min = float(np.min(ei))
    ef_min = float(np.min(ef))
    log_zi = float(-float(beta) * ei_min + np.log(np.sum(np.exp(-float(beta) * (ei - ei_min)))))
    log_zf = float(-float(beta) * ef_min + np.log(np.sum(np.exp(-float(beta) * (ef - ef_min)))))
    delta_f = float(-(log_zf - log_zi) / float(beta))

    # Forward & backward transition probabilities
    trans = np.abs(vf.conj().T @ unitary @ vi) ** 2  # trans[m, n] = |<m_f | U | n_i>|^2
    pi_n = np.exp(-float(beta) * (ei - np.min(ei)))
    pi_n = pi_n / float(np.sum(pi_n))
    pf_m = np.exp(-float(beta) * (ef - np.min(ef)))
    pf_m = pf_m / float(np.sum(pf_m))

    p_fwd = trans * pi_n[None, :]  # (m, n)
    p_bwd = trans * pf_m[:, None]  # (m, n)
    work = ef[:, None] - ei[None, :]

    mean_w = float(np.sum(p_fwd * work))
    jarz_lhs = float(np.sum(p_fwd * np.exp(-float(beta) * work)))
    jarz_rhs = float(np.exp(-float(beta) * delta_f))
    jarz_res = abs(jarz_lhs - jarz_rhs)

    mask = (p_fwd > prob_cutoff) & (p_bwd > prob_cutoff)
    if np.any(mask):
        log_ratio = np.log(p_fwd[mask] / p_bwd[mask])
        expected = float(beta) * (work[mask] - delta_f)
        crooks_res = float(np.max(np.abs(log_ratio - expected)))
    else:
        crooks_res = 0.0

    return FluctuationTheoremReport(
        beta=float(beta),
        delta_f=delta_f,
        mean_work=mean_w,
        jarzynski_lhs=jarz_lhs,
        jarzynski_rhs=jarz_rhs,
        jarzynski_residual=jarz_res,
        crooks_max_log_residual=crooks_res,
    )


class QuantumThermodynamicDemonRouter:
    """Ergotropy-Driven Autonomous Quantum Maxwell-Demon Router (zero Softmax)."""

    def __init__(
        self,
        h_system: np.ndarray,
        h_ancilla: np.ndarray,
        beta_ancilla: float,
        num_branches: int = 2,
        beta_gate: float = 4.0,
        ergotropy_threshold: float | None = None,
        dim_catalyst: int = 2,
        routing_mode: Literal["autonomous_linear", "adaptive_ergotropic"] = "adaptive_ergotropic",
    ) -> None:
        self.h_s = _herm(np.asarray(h_system, dtype=np.complex128))
        self.h_a = _herm(np.asarray(h_ancilla, dtype=np.complex128))
        self.d_s = self.h_s.shape[0]
        if int(num_branches) != 2:
            raise ValueError(
                "QuantumThermodynamicDemonRouter implements a 2-branch spectral partition; "
                f"got num_branches={num_branches}."
            )
        self.num_branches = 2
        self.beta_gate = float(beta_gate)
        self.routing_mode = routing_mode
        self.erg_engine = QuantumErgotropyEngine(self.h_s)
        self.cooler = CatalyticAncillaCooler(
            self.h_s, self.h_a, beta_ancilla, dim_catalyst=dim_catalyst
        )
        evals, evecs = np.linalg.eigh(self.h_s)
        self._e_s = evals
        self._v_s = evecs
        self.threshold = (
            float(np.median(evals)) if ergotropy_threshold is None else float(ergotropy_threshold)
        )

    def kraus_operators(self, rho_system: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
        """Return branch Kraus operators {K_m} satisfying sum_m K_m^dag K_m == I exactly."""
        # Fermi-Dirac spectral partition over energy levels (zero Softmax)
        z = np.clip(self.beta_gate * (self._e_s - self.threshold), -40.0, 40.0)
        w_deep = 1.0 / (1.0 + np.exp(-z))
        w_cool = 1.0 - w_deep
        m_cool = _herm((self._v_s * np.sqrt(w_cool)) @ self._v_s.conj().T)
        m_deep = _herm((self._v_s * np.sqrt(w_deep)) @ self._v_s.conj().T)
        if self.routing_mode == "adaptive_ergotropic" and rho_system is not None:
            _, u_ext = self.erg_engine.compute_passive_state(rho_system)
        else:
            u_ext = np.eye(self.d_s, dtype=np.complex128)
        k0 = m_cool
        k1 = u_ext @ m_deep
        return (k0, k1)

    def route(self, rho_system: np.ndarray) -> DemonRoutingResult:
        """Execute CPTP ergotropy routing, passive extraction, catalytic cooling & audits."""
        rho_s = _herm(rho_system)
        erg_res = self.erg_engine.evaluate(rho_s)
        k0, k1 = self.kraus_operators(rho_s)
        r0 = _herm(k0 @ rho_s @ k0.conj().T)
        r1 = _herm(k1 @ rho_s @ k1.conj().T)
        p0 = max(0.0, float(np.real(np.trace(r0))))
        p1 = max(0.0, float(np.real(np.trace(r1))))
        p_sum = max(p0 + p1, 1e-15)
        probs = np.array([p0 / p_sum, p1 / p_sum], dtype=np.float64)

        s0_raw = r0 / p0 if p0 > 1e-14 else np.eye(self.d_s, dtype=np.complex128) / float(self.d_s)
        s1_out = r1 / p1 if p1 > 1e-14 else erg_res.rho_passive
        s0_cooled, _, landauer = self.cooler.cool_and_audit(s0_raw)

        joint_sr = np.zeros((2 * self.d_s, 2 * self.d_s), dtype=np.complex128)
        joint_sr[: self.d_s, : self.d_s] = probs[0] * s0_cooled
        joint_sr[self.d_s :, self.d_s :] = probs[1] * s1_out

        fluct = verify_jarzynski_crooks_tpm(self.h_s, self.h_s, erg_res.u_extract, self.cooler.beta)
        return DemonRoutingResult(
            branch_probs=probs,
            branch_states=(s0_cooled, s1_out),
            joint_sr_state=_herm(joint_sr),
            ergotropy=erg_res,
            landauer_audit=landauer,
            fluctuation_report=fluct,
            extracted_work=(
                float(probs[1] * erg_res.ergotropy)
                if self.routing_mode == "adaptive_ergotropic"
                else 0.0
            ),
        )


__all__ = [
    "ErgotropyResult",
    "LandauerAuditReport",
    "FluctuationTheoremReport",
    "DemonRoutingResult",
    "gibbs_state",
    "von_neumann_entropy_nats",
    "quantum_relative_entropy_nats",
    "trace_distance_td",
    "QuantumErgotropyEngine",
    "CatalyticAncillaCooler",
    "verify_jarzynski_crooks_tpm",
    "QuantumThermodynamicDemonRouter",
]
