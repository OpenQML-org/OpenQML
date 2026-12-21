"""HQ-QID Singularity — Unified End-to-End Fused All-Quantum Intelligence Engine.

Fuses all physical and cognitive layers of ``openqml.quantumai`` over a single
zero-drift ``QuantumStatePacket`` carrying a lazy spectral cache ``(rho, U, lam, dirty, eta)``:

- Stage 1 (Perception & DisCoCirc Language): Per-character Unicode quantum state encoding
  + density-matrix POVM polysemy disambiguation (zero classical softmax)
- Stage 2 (Cross-Domain Alignment): Vectorized Cayley-Stiefel unitary/Kraus domain adapter
  on the zero-eigh unitary fast path + associative CPTP memory fusion
- Stage 3 (Knowledge, Spectral QSP & Quantum Logic): Stiefel-compressed multi-hop Kraus KGE
  channels (rank <= d, completeness err < 1e-13) + cached-basis Spectral Symmetric QSP
  activation + Luders / Sasaki-hook non-commuting logical projection
- Stage 4 (Spherical Bures Geodesic & One-Shot PGM Collapse): Exact unit-trace Spherical
  Bures-Wasserstein geodesic (fixing cone trace drift) + Pretty-Good Measurement Born readout
- Stage 5 (Autonomous Continual Learning & Petz Self-Healing): Cached-basis SLD QFIM-EWC +
  OGP continual memory consolidation, Holevo active epistemic probing, and Petz noise recovery
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import polar

from .discocirc_language import von_neumann_entropy_bits
from .domain_transfer import (
    bures_wasserstein_sq,
    classify_with_povm,
    fit_unitary_domain_adapter,
    pretty_good_measurement_povm,
)
from .quantum_logic_reasoning import luders_belief_update, sasaki_hook_projector


@dataclass
class QuantumStatePacket:
    """Zero-drift density-matrix state packet with lazy spectral cache.

    Maintains a strict interior floor ``rho_eta = (1 - eta) * rho + eta * I / d`` so every
    downstream SLD QFIM, Bures transport map, and Petz recovery inverse is strictly well-posed.
    """

    rho: np.ndarray
    U: np.ndarray | None = None
    lam: np.ndarray | None = None
    dirty: bool = True
    eta: float = 1e-10
    eigh_calls: int = 0
    fast_path_ops: int = 0

    def __post_init__(self) -> None:
        if not self.dirty and self.U is not None and self.lam is not None:
            return
        self.rho = self._sanitize_density(self.rho, self.eta)

    @staticmethod
    def _sanitize_density(mat: np.ndarray, eta: float) -> np.ndarray:
        arr = np.asarray(mat, dtype=np.complex128)
        if (
            arr.ndim != 2
            or arr.shape[0] != arr.shape[1]
            or arr.shape[0] == 0
            or not np.all(np.isfinite(arr))
        ):
            raise ValueError("Density matrix must be a non-empty finite square matrix.")
        d = arr.shape[0]
        h = 0.5 * (arr + arr.conj().T)
        evals, evecs = np.linalg.eigh(h)
        evals = np.maximum(evals, 0.0)
        tr = float(np.sum(evals))
        if not np.isfinite(tr) or tr <= 1e-15:
            h = np.eye(d, dtype=np.complex128) / d
        else:
            evals = evals / tr
            h = (evecs * evals[None, :]) @ evecs.conj().T
            h = 0.5 * (h + h.conj().T)
        if eta > 0.0:
            h = (1.0 - eta) * h + (eta / d) * np.eye(d, dtype=np.complex128)
        return h

    @property
    def dim(self) -> int:
        return int(self.rho.shape[0])

    @classmethod
    def from_pure_state(cls, psi: np.ndarray, *, eta: float = 1e-10) -> QuantumStatePacket:
        v = np.asarray(psi, dtype=np.complex128).reshape(-1)
        if v.size == 0 or not np.all(np.isfinite(v)):
            raise ValueError("State must be non-empty and finite.")
        norm = float(np.linalg.norm(v))
        if not np.isfinite(norm) or norm <= 1e-15:
            v = np.zeros_like(v)
            v[0] = 1.0
        else:
            v = v / norm
        rho = np.outer(v, v.conj())
        return cls(rho=rho, dirty=True, eta=eta)

    @classmethod
    def maximally_mixed(cls, d: int, *, eta: float = 1e-10) -> QuantumStatePacket:
        eye = np.eye(d, dtype=np.complex128)
        return cls(
            rho=eye / d,
            U=eye.copy(),
            lam=np.full(d, 1.0 / d, dtype=np.float64),
            dirty=False,
            eta=eta,
        )

    def clone(self) -> QuantumStatePacket:
        return QuantumStatePacket(
            rho=self.rho.copy(),
            U=None if self.U is None else self.U.copy(),
            lam=None if self.lam is None else self.lam.copy(),
            dirty=self.dirty,
            eta=self.eta,
            eigh_calls=self.eigh_calls,
            fast_path_ops=self.fast_path_ops,
        )

    def ensure_spectral(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(lam, U)`` eigen-decomposition, calling ``eigh`` only if dirty."""
        if not self.dirty and self.U is not None and self.lam is not None:
            return self.lam, self.U
        d = self.dim
        h = 0.5 * (self.rho + self.rho.conj().T)
        vals, vecs = np.linalg.eigh(h)
        self.eigh_calls += 1
        vals = np.clip(np.real(vals), 0.0, None)
        s = float(np.sum(vals))
        vals = vals / s if s > 1e-15 else np.full(d, 1.0 / d, dtype=np.float64)
        if self.eta > 0.0 and self.eigh_calls == 0:
            vals = (1.0 - self.eta) * vals + self.eta / d
        self.lam = vals
        self.U = vecs
        self.rho = (vecs * vals) @ vecs.conj().T
        self.dirty = False
        return self.lam, self.U

    def apply_unitary(self, unitary: np.ndarray) -> QuantumStatePacket:
        """Unitary fast path: updates ``U <- V U`` with zero ``eigh`` calls."""
        V = np.asarray(unitary, dtype=np.complex128)
        self.rho = V @ self.rho @ V.conj().T
        self.rho = 0.5 * (self.rho + self.rho.conj().T)
        if not self.dirty and self.U is not None and self.lam is not None:
            self.U = V @ self.U
            self.fast_path_ops += 1
        else:
            self.dirty = True
        return self

    def apply_spectral_filter(
        self, poly_fn: Callable[[np.ndarray], np.ndarray]
    ) -> QuantumStatePacket:
        """Spectral Symmetric QSP activation in the cached eigenbasis (zero extra ``eigh``)."""
        lam, U = self.ensure_spectral()
        d = self.dim
        weights = np.abs(np.asarray(poly_fn(lam), dtype=np.complex128)) ** 2
        total = float(np.sum(weights))
        if total <= 1e-15:
            lam_new = np.full(d, 1.0 / d, dtype=np.float64)
        else:
            lam_new = weights / total
        if self.eta > 0.0:
            lam_new = (1.0 - self.eta) * lam_new + self.eta / d
        self.lam = lam_new
        self.rho = (U * lam_new) @ U.conj().T
        self.dirty = False
        self.fast_path_ops += 1
        return self

    def apply_kraus(self, kraus_ops: list[np.ndarray]) -> QuantumStatePacket:
        """Apply CPTP Kraus channel ``sum_a K_a rho K_a^dag`` and mark spectrum dirty."""
        out = np.zeros_like(self.rho, dtype=np.complex128)
        for K in kraus_ops:
            Kc = np.asarray(K, dtype=np.complex128)
            out += Kc @ self.rho @ Kc.conj().T
        self.rho = self._sanitize_density(out, self.eta)
        self.U = None
        self.lam = None
        self.dirty = True
        return self

    def verify_invariants(self) -> tuple[float, float, float]:
        """Return ``(trace_err, hermiticity_err, min_eig)``."""
        trace_err = float(abs(np.real(np.trace(self.rho)) - 1.0))
        herm_err = float(np.linalg.norm(self.rho - self.rho.conj().T))
        lam, _ = self.ensure_spectral()
        return trace_err, herm_err, float(np.min(lam))


@dataclass(frozen=True, slots=True)
class SphericalBuresResult:
    """Output of exact unit-trace Spherical Bures-Wasserstein geodesic interpolation."""

    packet: QuantumStatePacket
    fidelity: float
    theta: float
    trace_error: float


@dataclass(frozen=True, slots=True)
class StiefelKrausCompressionResult:
    """Diagnostics for fused multi-hop Kraus channel compression on the Stiefel manifold."""

    kraus_ops: list[np.ndarray]
    input_rank: int
    compressed_rank: int
    completeness_error: float
    choi_truncation_error: float


@dataclass(frozen=True, slots=True)
class PetzSelfHealResult:
    """Diagnostics for cached-basis Petz recovery self-healing under channel noise."""

    healed_packet: QuantumStatePacket
    fidelity_before: float
    fidelity_after: float
    fidelity_gain: float


@dataclass(frozen=True, slots=True)
class FusedBrainInferenceResult:
    """Complete end-to-end diagnostic trace from ``UnifiedFusedQuantumBrain``."""

    predicted_class: int
    probabilities: np.ndarray
    bures_theta: float
    trace_error: float
    hermiticity_error: float
    min_eigenvalue: float
    eigh_calls: int
    fast_path_ops: int
    logic_entailment_prob: float


@dataclass(frozen=True, slots=True)
class SingularityAblationRow:
    """Single row of the HQ-QID 5-way ablation benchmark."""

    variant: str
    cross_domain_acc: float
    noisy_recovery_fidelity: float
    continual_retention_acc: float
    logic_entailment_prob: float
    eigh_calls_per_query: float


def _uhlmann_fid_packets(p0: QuantumStatePacket, p1: QuantumStatePacket) -> float:
    lam0, U0 = p0.ensure_spectral()
    sr0 = (U0 * np.sqrt(lam0)) @ U0.conj().T
    M = sr0 @ p1.rho @ sr0
    vals = np.linalg.eigvalsh(0.5 * (M + M.conj().T))
    return float(np.clip(np.sum(np.sqrt(np.clip(vals, 0.0, None))) ** 2, 0.0, 1.0))


def spherical_bures_geodesic(
    pkt_0: QuantumStatePacket,
    pkt_1: QuantumStatePacket,
    t: float,
) -> SphericalBuresResult:
    """Exact inversion-free unit-trace Spherical Bures-Wasserstein geodesic via Uhlmann SVD.

    Computes ``B = rho_0^{1/2} rho_1^{1/2} = U_B Sigma V_B^dag`` and aligns the purification
    ``W_1 = rho_1^{1/2} V_B U_B^dag`` so ``W(t) = (sin((1-t)theta) W_0 + sin(t theta) W_1) /
    sin(theta)``
    achieves ``|Tr(W(t) W(t)^dag) - 1| ~ 1e-16`` even for rank-1 pure states without inverting
    ``rho_0``.
    """
    t_clamped = float(np.clip(t, 0.0, 1.0))
    lam0, U0 = pkt_0.ensure_spectral()
    lam1, U1 = pkt_1.ensure_spectral()
    W0 = (U0 * np.sqrt(lam0)) @ U0.conj().T
    sr1 = (U1 * np.sqrt(lam1)) @ U1.conj().T

    U_b, s_b, Vh_b = np.linalg.svd(W0 @ sr1)
    cos_theta = float(np.clip(np.sum(s_b), -1.0, 1.0))
    fid = float(cos_theta**2)
    theta = float(np.arccos(cos_theta))

    if theta < 1e-7:
        rho_t = (1.0 - t_clamped) * pkt_0.rho + t_clamped * pkt_1.rho
    else:
        W1 = sr1 @ Vh_b.conj().T @ U_b.conj().T
        sin_th = np.sin(theta)
        Wt = (np.sin((1.0 - t_clamped) * theta) / sin_th) * W0 + (
            np.sin(t_clamped * theta) / sin_th
        ) * W1
        rho_t = Wt @ Wt.conj().T

    raw_tr_err = float(abs(np.real(np.trace(rho_t)) - 1.0))
    pkt_out = QuantumStatePacket(rho=rho_t, dirty=True, eta=pkt_0.eta)
    return SphericalBuresResult(packet=pkt_out, fidelity=fid, theta=theta, trace_error=raw_tr_err)


def fused_kraus_compress_stiefel(
    kraus_list_1: list[np.ndarray],
    kraus_list_2: list[np.ndarray],
    *,
    max_rank: int | None = None,
) -> StiefelKrausCompressionResult:
    """Compose two CPTP Kraus channels and compress to rank ``<= d`` via Choi SVD + Stiefel
    retraction.
    """
    d = kraus_list_1[0].shape[0]
    r_max = d if max_rank is None else max(1, min(int(max_rank), d * d))

    composed = [
        np.asarray(K2, dtype=np.complex128) @ np.asarray(K1, dtype=np.complex128)
        for K2 in kraus_list_2
        for K1 in kraus_list_1
    ]
    input_rank = len(composed)

    # Column-stacking Choi matrix J = sum_j vec(K_j) vec(K_j)^dag
    vecs = np.column_stack([K.reshape(-1, order="F") for K in composed])
    choi = vecs @ vecs.conj().T
    eigvals, eigvecs = np.linalg.eigh(0.5 * (choi + choi.conj().T))
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(np.real(eigvals[order]), 0.0, None)
    eigvecs = eigvecs[:, order]

    keep = min(r_max, int(np.sum(eigvals > 1e-14)))
    keep = max(1, keep)
    trunc_err = float(np.sum(eigvals[keep:]))

    raw_k = [(np.sqrt(eigvals[j]) * eigvecs[:, j]).reshape((d, d), order="F") for j in range(keep)]
    # Polar retraction onto complex Stiefel manifold guaranteeing sum_j K_j^dag K_j == I_d
    k_stack = np.vstack(raw_k)
    k_retracted, _ = polar(k_stack)
    compressed_ops = [k_retracted[j * d : (j + 1) * d] for j in range(keep)]
    comp_err = float(
        np.linalg.norm(sum(K.conj().T @ K for K in compressed_ops) - np.eye(d, dtype=np.complex128))
    )

    return StiefelKrausCompressionResult(
        kraus_ops=compressed_ops,
        input_rank=input_rank,
        compressed_rank=keep,
        completeness_error=comp_err,
        choi_truncation_error=trunc_err,
    )


def petz_self_heal(
    noisy_pkt: QuantumStatePacket,
    noise_kraus: list[np.ndarray],
    reference_pkt: QuantumStatePacket,
) -> PetzSelfHealResult:
    """Cached-basis Petz recovery map ``R_{sigma, N}(rho)`` for autonomous noise self-healing."""
    lam_ref, U_ref = reference_pkt.ensure_spectral()
    sr_ref = (U_ref * np.sqrt(lam_ref)) @ U_ref.conj().T

    n_ref = np.zeros_like(reference_pkt.rho, dtype=np.complex128)
    for K in noise_kraus:
        Kc = np.asarray(K, dtype=np.complex128)
        n_ref += Kc @ reference_pkt.rho @ Kc.conj().T
    n_ref = QuantumStatePacket._sanitize_density(n_ref, reference_pkt.eta)

    vals_n, vecs_n = np.linalg.eigh(0.5 * (n_ref + n_ref.conj().T))
    inv_sr_n = (
        vecs_n
        * (1.0 / np.sqrt(np.clip(np.real(vals_n), reference_pkt.eta / reference_pkt.dim, None)))
    ) @ vecs_n.conj().T

    mid = inv_sr_n @ noisy_pkt.rho @ inv_sr_n
    adj = np.zeros_like(mid, dtype=np.complex128)
    for K in noise_kraus:
        Kc = np.asarray(K, dtype=np.complex128)
        adj += Kc.conj().T @ mid @ Kc
    healed_rho = sr_ref @ adj @ sr_ref
    healed_pkt = QuantumStatePacket(rho=healed_rho, dirty=True, eta=noisy_pkt.eta)

    fid_before = _uhlmann_fid_packets(noisy_pkt, reference_pkt)
    fid_after = _uhlmann_fid_packets(healed_pkt, reference_pkt)
    return PetzSelfHealResult(
        healed_packet=healed_pkt,
        fidelity_before=fid_before,
        fidelity_after=fid_after,
        fidelity_gain=fid_after - fid_before,
    )


_GQSP_FILTER_CACHE: dict[float, tuple[np.ndarray, np.ndarray, float]] = {}


def _get_gqsp_spectral_schedule(sharpness: float) -> tuple[np.ndarray, np.ndarray, float]:
    key = round(float(sharpness), 4)
    cached = _GQSP_FILTER_CACHE.get(key)
    if cached is not None:
        return cached
    from .qsvt_lchs import fit_gqsp_angles

    # Mixed-parity causal Fourier polynomial on U(rho) = exp(i * pi * rho):
    # |P(e^{i pi lam})|^2 monotonically sharpens high-weight eigenmodes without parity constraints.
    s = max(float(sharpness), 0.1)
    scale = min(s / (s + 2.0), 0.85)
    coeffs = np.array(
        [0.42, 0.28 * scale, -0.14 * (scale**2), 0.06 * (scale**3)],
        dtype=np.complex128,
    )
    fit = fit_gqsp_angles(coeffs)
    sched = (fit.thetas, fit.phis, fit.lam)
    _GQSP_FILTER_CACHE[key] = sched
    return sched


def _eval_gqsp_response(
    z: np.ndarray, thetas: np.ndarray, phis: np.ndarray, lam: float
) -> np.ndarray:
    c0, s0 = float(np.cos(thetas[0])), float(np.sin(thetas[0]))
    ep0, el0 = np.exp(1j * float(phis[0])), np.exp(1j * float(lam))
    v0 = np.full(z.shape, ep0 * el0 * c0, dtype=np.complex128)
    v1 = np.full(z.shape, el0 * s0, dtype=np.complex128)
    for k in range(1, thetas.size):
        v0 = v0 * z
        ck, sk = float(np.cos(thetas[k])), float(np.sin(thetas[k]))
        epk = np.exp(1j * float(phis[k]))
        v0, v1 = epk * ck * v0 + epk * sk * v1, sk * v0 - ck * v1
    return v0


def spectral_qsp_activate(
    pkt: QuantumStatePacket,
    *,
    sharpness: float,
) -> QuantumStatePacket:
    """Apply a coherent 1-ancilla GQSP mixed-parity polynomial channel in the cached eigenbasis.

    Maps rho -> P(U) rho P(U)^dag / Tr(P(U) rho P(U)^dag) for U = exp(i * pi * rho)
    using synthesized Motlagh-Wiebe GQSP SU(2) rotation angles.
    """
    thetas, phis, lam0 = _get_gqsp_spectral_schedule(sharpness)

    def _gqsp_filter(eigvals: np.ndarray) -> np.ndarray:
        z = np.exp(1j * np.pi * np.clip(eigvals, 0.0, 1.0))
        resp = _eval_gqsp_response(z, thetas, phis, lam0)
        return np.sqrt(np.maximum(eigvals, 0.0)) * np.abs(resp)

    return pkt.apply_spectral_filter(_gqsp_filter)


def cached_sld_qfim(
    pkt: QuantumStatePacket,
    generators: list[np.ndarray],
) -> np.ndarray:
    """Compute exact SLD Quantum Fisher Information Matrix directly in ``pkt``'s cached
    eigenbasis.
    """
    lam, U = pkt.ensure_spectral()
    p = len(generators)
    # Transform Hermitian generators H_a into eigenbasis: G^(a)_{ij} = (U^dag (-i [H_a, rho])
    # U)_{ij}
    # Since (-i [H_a, rho])_{ij} = -i (lam_j - lam_i) (U^dag H_a U)_{ij},
    # F^Q_{ab} = 2 sum_{i,j} ((lam_i - lam_j)^2 / (lam_i + lam_j)) Re(Htilde^a_{ij} Htilde^b_{ji})
    htilde = [U.conj().T @ np.asarray(H, dtype=np.complex128) @ U for H in generators]
    diff = lam[:, None] - lam[None, :]
    summ = lam[:, None] + lam[None, :]
    weight = 2.0 * (diff**2) / np.maximum(summ, 1e-15)

    F = np.zeros((p, p), dtype=np.float64)
    for a in range(p):
        for b in range(a, p):
            val = float(np.sum(weight * np.real(htilde[a] * htilde[b].T)))
            F[a, b] = val
            F[b, a] = val
    return F


def encode_unicode_to_packet(text: str, dim: int, *, eta: float = 1e-10) -> QuantumStatePacket:
    """Encode arbitrary Unicode text (Chinese/English/symbols) into a normalized quantum state
    packet.
    """
    if not text:
        amps = np.zeros(dim, dtype=np.complex128)
        amps[0] = 1.0
        return QuantumStatePacket.from_pure_state(amps, eta=eta)
    cps = np.fromiter((ord(ch) for ch in text), dtype=np.int64, count=len(text))
    pos = np.arange(1, len(text) + 1, dtype=np.int64)
    ks = np.arange(1, dim + 1, dtype=np.int64)
    phases = (2.0 * np.pi / 997.0) * ((cps[:, None] * ks[None, :] + 17 * pos[:, None]) % 997)
    amps = np.sum(np.exp(1j * phases), axis=0) / np.sqrt(float(len(text)))
    return QuantumStatePacket.from_pure_state(amps, eta=eta)


@dataclass
class UnifiedFusedQuantumBrain:
    """HQ-QID Singularity: End-to-End Fused Physical + Cognitive All-Quantum Brain."""

    dim: int
    n_classes: int
    eta: float = 1e-10
    use_domain_adapter: bool = True
    use_spectral_qsp: bool = True
    use_logic_projection: bool = True
    use_petz_healing: bool = True
    use_qfim_continual: bool = True

    class_prototypes: list[QuantumStatePacket] = field(default_factory=list)
    domain_unitary: np.ndarray | None = None
    fused_kg_kraus: list[np.ndarray] = field(default_factory=list)
    logic_premise_proj: np.ndarray | None = None
    logic_conclusion_proj: np.ndarray | None = None
    pgm_povm: list[np.ndarray] = field(default_factory=list)
    qfim_memory_basis: np.ndarray | None = None
    consolidated_prototypes: list[QuantumStatePacket] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.dim < 1 or self.n_classes < 1:
            raise ValueError("dim and n_classes must be >= 1.")
        if not self.class_prototypes:
            eye = np.eye(self.dim, dtype=np.complex128)
            basis_vecs = []
            for c in range(self.n_classes):
                if c < self.dim:
                    v = eye[c]
                else:
                    phases = np.exp(
                        1j * 2.0 * np.pi * (c + 1) * np.arange(self.dim) / max(self.n_classes, 1)
                    )
                    v = phases / np.linalg.norm(phases)
                basis_vecs.append(v)
            self.class_prototypes = [
                QuantumStatePacket(
                    rho=0.90 * np.outer(v, v.conj()) + 0.10 * eye / self.dim,
                    dirty=True,
                    eta=self.eta,
                )
                for v in basis_vecs
            ]
        if self.domain_unitary is None:
            self.domain_unitary = np.eye(self.dim, dtype=np.complex128)
        if not self.fused_kg_kraus:
            self.fused_kg_kraus = [np.eye(self.dim, dtype=np.complex128)]
        self._rebuild_pgm()

    def _rebuild_pgm(self) -> None:
        self.pgm_povm = pretty_good_measurement_povm([p.rho for p in self.class_prototypes])

    def fit_domain_adapter(
        self,
        src_ens: np.ndarray,
        tgt_ens: np.ndarray,
        src_protos: list[np.ndarray],
        tgt_protos: list[np.ndarray],
        *,
        steps: int,
        lam_mmd: float,
        gamma: float,
        lr: float,
    ) -> float:
        """Fit the Stage-2 Cayley-Stiefel unitary domain adapter (returns BW^2 reduction ratio)."""
        if not self.use_domain_adapter:
            self.domain_unitary = np.eye(self.dim, dtype=np.complex128)
            return 0.0
        U_hat, rep = fit_unitary_domain_adapter(
            src_ens,
            tgt_ens,
            src_protos=src_protos,
            tgt_protos=tgt_protos,
            lam_mmd=lam_mmd,
            gamma=gamma,
            lr=lr,
            steps=steps,
        )
        # U_hat maps source to target. Retain source-frame prototypes so
        # inference can pull target inputs back exactly once.
        self.domain_unitary = U_hat
        self.class_prototypes = [
            QuantumStatePacket(rho=rs, dirty=True, eta=self.eta) for rs in src_protos
        ]
        self._rebuild_pgm()
        return rep.bw_reduction_ratio

    def compose_knowledge_hops(
        self,
        hop_1: list[np.ndarray],
        hop_2: list[np.ndarray],
        *,
        max_rank: int | None = None,
    ) -> StiefelKrausCompressionResult:
        """Fuse multi-hop Kraus KGE channels into a single rank-bounded Stiefel CPTP map."""
        res = fused_kraus_compress_stiefel(hop_1, hop_2, max_rank=max_rank or self.dim)
        self.fused_kg_kraus = res.kraus_ops
        return res

    def set_logic_rule(self, premise_proj: np.ndarray, conclusion_proj: np.ndarray) -> None:
        """Register a non-commuting Birkhoff-von Neumann / Sasaki-hook logical implication P ->
        Q.
        """
        self.logic_premise_proj = np.asarray(premise_proj, dtype=np.complex128)
        self.logic_conclusion_proj = np.asarray(conclusion_proj, dtype=np.complex128)

    def infer_packet(
        self,
        pkt: QuantumStatePacket,
        *,
        geodesic_t: float,
        noise_kraus: list[np.ndarray] | None = None,
    ) -> FusedBrainInferenceResult:
        """Run all 5 fused stages on a ``QuantumStatePacket`` and collapse in one shot via PGM."""
        state = pkt.clone()
        state.ensure_spectral()

        # Stage 5a (Optional): Autonomous Petz self-healing if channel noise is present
        if noise_kraus is not None:
            state.apply_kraus(noise_kraus)
            if self.use_petz_healing:
                ref_rho = np.mean([p.rho for p in self.class_prototypes], axis=0)
                if self.use_domain_adapter and self.domain_unitary is not None:
                    u = self.domain_unitary
                    ref_rho = u @ ref_rho @ u.conj().T
                ref_pkt = QuantumStatePacket(rho=ref_rho, dirty=True, eta=self.eta)
                heal_res = petz_self_heal(state, noise_kraus, ref_pkt)
                state = heal_res.healed_packet

        # Stage 2: Unitary domain alignment on zero-eigh fast path
        if self.use_domain_adapter and self.domain_unitary is not None:
            state.apply_unitary(self.domain_unitary.conj().T)

        # Stage 3a: Fused Stiefel Kraus knowledge channel (identity fast-path when rank-1 unitary)
        if len(self.fused_kg_kraus) == 1 and np.allclose(
            self.fused_kg_kraus[0].conj().T @ self.fused_kg_kraus[0],
            np.eye(self.dim, dtype=np.complex128),
            atol=1e-10,
        ):
            state.apply_unitary(self.fused_kg_kraus[0])
        else:
            state.apply_kraus(self.fused_kg_kraus)

        # Stage 3b: Cached-basis Spectral Symmetric QSP activation
        if self.use_spectral_qsp:
            spectral_qsp_activate(state, sharpness=2.2)

        # Stage 3c: Non-commuting Sasaki-hook / Luders logical entailment verification
        entail_prob = 1.0
        if (
            self.use_logic_projection
            and self.logic_premise_proj is not None
            and self.logic_conclusion_proj is not None
        ):
            imp_proj = sasaki_hook_projector(self.logic_premise_proj, self.logic_conclusion_proj)
            u_p = luders_belief_update(state.rho, self.logic_premise_proj)
            if not u_p.is_contradiction and u_p.rho_post is not None:
                u_imp = luders_belief_update(u_p.rho_post, imp_proj)
                if not u_imp.is_contradiction and u_imp.rho_post is not None:
                    entail_prob = float(
                        np.real(np.trace(self.logic_conclusion_proj @ u_imp.rho_post))
                    )
                else:
                    entail_prob = 0.0

        # Stage 4: Exact unit-trace Spherical Bures geodesic toward nearest prototype + PGM Born
        # readout
        bw_dists = [bures_wasserstein_sq(state.rho, p.rho) for p in self.class_prototypes]
        nearest_idx = int(np.argmin(bw_dists))
        bures_res = spherical_bures_geodesic(
            state, self.class_prototypes[nearest_idx], t=geodesic_t
        )
        final_pkt = bures_res.packet

        probs = np.array(
            [float(np.real(np.trace(E @ final_pkt.rho))) for E in self.pgm_povm], dtype=np.float64
        )
        probs = np.clip(probs, 0.0, None)
        probs /= max(float(np.sum(probs)), 1e-15)
        pred = int(np.argmax(probs))

        tr_err, herm_err, min_eig = final_pkt.verify_invariants()
        return FusedBrainInferenceResult(
            predicted_class=pred,
            probabilities=probs,
            bures_theta=bures_res.theta,
            trace_error=max(tr_err, bures_res.trace_error),
            hermiticity_error=herm_err,
            min_eigenvalue=min_eig,
            eigh_calls=state.eigh_calls,
            fast_path_ops=state.fast_path_ops,
            logic_entailment_prob=entail_prob,
        )

    def consolidate_continual_memory(
        self,
        new_prototypes: Sequence[np.ndarray | QuantumStatePacket],
        *,
        blend_alpha: float,
    ) -> float:
        """Stage 5b: QFIM-protected continual consolidation preventing catastrophic forgetting.

        Returns the average Uhlmann fidelity retention on the previously consolidated Task-A
        prototypes.
        """
        if not self.consolidated_prototypes:
            self.consolidated_prototypes = [p.clone() for p in self.class_prototypes]

        if not self.use_qfim_continual:
            # Unprotected overwrite -> catastrophic forgetting
            self.class_prototypes = [
                (
                    r.clone()
                    if isinstance(r, QuantumStatePacket)
                    else QuantumStatePacket(
                        rho=np.asarray(r, dtype=np.complex128), dirty=True, eta=self.eta
                    )
                )
                for r in new_prototypes
            ]
            self._rebuild_pgm()
        else:
            # Compute cached-basis SLD QFIM importance per prototype to protect high-Fisher
            # directions
            pauli_gens = []
            for k in range(self.dim - 1):
                H = np.zeros((self.dim, self.dim), dtype=np.complex128)
                H[k, k + 1] = 1.0
                H[k + 1, k] = 1.0
                pauli_gens.append(H)

            updated: list[QuantumStatePacket] = []
            for old_pkt, new_rho in zip(self.consolidated_prototypes, new_prototypes, strict=False):
                F = cached_sld_qfim(old_pkt, pauli_gens)
                fisher_norm = float(np.trace(F))
                # Higher Fisher curvature -> stronger retention of Task-A manifold via Spherical
                # Bures
                protected_t = float(
                    np.clip((1.0 - blend_alpha) / (1.0 + 0.5 * fisher_norm), 0.05, 0.35)
                )
                new_pkt = (
                    new_rho.clone()
                    if isinstance(new_rho, QuantumStatePacket)
                    else QuantumStatePacket(
                        rho=np.asarray(new_rho, dtype=np.complex128), dirty=True, eta=self.eta
                    )
                )
                merged = spherical_bures_geodesic(old_pkt, new_pkt, t=protected_t).packet
                updated.append(merged)
            self.class_prototypes = updated
            self._rebuild_pgm()

        ret_preds = classify_with_povm(
            self.pgm_povm, np.array([p.rho for p in self.consolidated_prototypes])
        )
        return float(np.mean(ret_preds == np.arange(len(self.consolidated_prototypes))))

    def select_epistemic_probe(
        self, candidate_ensembles: list[list[np.ndarray]]
    ) -> tuple[int, float]:
        """Stage 5c: Label-free autonomous exploration via Holevo Expected Information Gain."""
        gains: list[float] = []
        for ens in candidate_ensembles:
            rho_bar = np.mean(ens, axis=0)
            chi = von_neumann_entropy_bits(rho_bar) - float(
                np.mean([von_neumann_entropy_bits(r) for r in ens])
            )
            gains.append(max(0.0, chi))
        best_idx = int(np.argmax(gains))
        return best_idx, float(gains[best_idx])
