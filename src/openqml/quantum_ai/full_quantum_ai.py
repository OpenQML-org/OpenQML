"""Scalable End-to-End Full-Quantum AI Engine (Zero Transformer, Zero Autoregressive).

Encodes arbitrary natural-language user input directly into multi-qubit Matrix Product
States (MPS) via non-commuting entangling quantum circuits (scaling to 16-32+ qubits
in polynomial O(n * chi^3) time), reasons in Hilbert space via:
  1. Non-commutative brickwall Ry/Rz/Rzz MPS Quantum State Encoding (BCH order sensitivity)
  2. Exact 1Q & 2Q Entangled Transverse Pauli Readout (<Y>, <Z>, <YY>, <ZZ>, <YZ>, <ZY>)
  3. Coherent Generalized Quantum Singular Value Transformation (GQSVT; arXiv:2508.21390v2)
  4. p-Body Quantum Gibbs Dense Associative Memory (zero classical softmax)
  5. Quantum Sheaf Grover Amplitude Amplification & One-Shot Born-Rule POVM Collapse

Supports continual knowledge ingestion (`ingest`), multi-hop quantum chaining (`ask`),
quantum-geometric parameter adaptation (`fit`), and exact OpenQML `Circuit` export (`to_circuit`).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ..ir.core import Circuit, Operation, integer
from ..sim._mps import (
    _apply_1q_site,
    _move_center,
    _shift_center_to_pair,
    _two_site,
    mps_inner_product,
)
from ._state_workspace import budget_bytes, require_bytes, state_bytes, state_factorization
from .associative_flow import QuantumEntangledDAM
from .qsvt_lchs import GQSPFitResult, fit_gqsp_angles, gqsvt_apply_operator

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")

_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_OBS_2Q = (
    np.kron(_PAULI_Y, _PAULI_Y),
    np.kron(_PAULI_Z, _PAULI_Z),
    np.kron(_PAULI_Y, _PAULI_Z),
    np.kron(_PAULI_Z, _PAULI_Y),
)


def _extract_semantic_units(text: str) -> list[str]:
    """Extract multilingual ordered semantic units (tokens, morphological stems, bigrams)."""
    raw = _TOKEN_RE.findall(text.lower())
    if not raw:
        return ["<empty>"]
    units: list[str] = []
    for i, tok in enumerate(raw):
        units.append(tok)
        if tok.isascii() and tok.isalpha() and len(tok) >= 6:
            units.append(f"~{tok[:5]}")
        if i + 1 < len(raw):
            units.append(f"{tok}:{raw[i + 1]}")
    return units


@lru_cache(maxsize=16384)
def _unit_phases(
    unit: str, num_qubits: int
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[tuple[int, float], ...]]:
    """Cached sparse non-barren-plateau quantum phase generator for a semantic unit.

    Returns compact active-wire records:
      (active_wires, ry_values, rz_values, active_rzz_bonds)
    so MPS and Circuit builders touch only O(1) active wires per unit regardless of n.
    """
    digest = hashlib.blake2b(unit.encode("utf-8"), digest_size=32).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    k_active = min(3, num_qubits)
    wires = tuple(int(w) for w in rng.choice(num_qubits, size=k_active, replace=False))
    ry_vals = tuple(float(v) for v in rng.uniform(-0.95, 0.95, size=k_active))
    rz_vals = tuple(float(v) for v in rng.uniform(-0.95, 0.95, size=k_active))
    bond_acc: dict[int, float] = {}
    if num_qubits >= 2:
        for w in wires:
            bond = w if w < num_qubits - 1 else num_qubits - 2
            bond_acc[bond] = bond_acc.get(bond, 0.0) + float(rng.uniform(-0.6, 0.6))
    bonds = tuple(sorted((b, ang) for b, ang in bond_acc.items() if abs(ang) > 1e-12))
    return wires, ry_vals, rz_vals, bonds


def _ry_mat(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz_mat(theta: float) -> np.ndarray:
    e_neg = complex(math.cos(0.5 * theta), -math.sin(0.5 * theta))
    e_pos = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    return np.array([[e_neg, 0.0], [0.0, e_pos]], dtype=np.complex128)


def _rzz_mat(theta: float) -> np.ndarray:
    e_neg = complex(math.cos(0.5 * theta), -math.sin(0.5 * theta))
    e_pos = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    return np.diag(np.array([e_neg, e_pos, e_pos, e_neg], dtype=np.complex128))


def _diagonal_gibbs(state: np.ndarray, beta: float, p_body: int) -> np.ndarray:
    state = state / np.linalg.norm(state)
    couplings = np.ones(state.size) if p_body == 2 else np.abs(state) ** (p_body - 2)
    out = state * np.exp(0.5 * beta * (couplings - np.max(couplings)))
    return out / np.linalg.norm(out)


@dataclass(frozen=True, slots=True)
class FullQuantumAIConfig:
    """Configuration for the scalable Full-Quantum AI engine."""

    num_qubits: int = 16
    max_bond_dim: int | None = None
    svd_tolerance: float = 1e-10
    max_encoded_units: int | None = None
    gibbs_beta: float = 14.0
    p_body: int = 4
    gqsvt_coeffs: tuple[complex, ...] = (0.36, 0.30, 0.16, -0.07, 0.03)
    max_memory_mb: float | None = None
    factorization_device: str = "cpu"

    def __post_init__(self) -> None:
        integer(self.num_qubits, "num_qubits", 2)
        if self.max_bond_dim is not None:
            integer(self.max_bond_dim, "max_bond_dim", 1)
        if self.max_encoded_units is not None:
            integer(self.max_encoded_units, "max_encoded_units", 1)
        integer(self.p_body, "p_body", 2)
        if not math.isfinite(self.svd_tolerance) or not 0 <= self.svd_tolerance < 1:
            raise ValueError("svd_tolerance must be finite and in [0, 1).")
        if not math.isfinite(self.gibbs_beta) or self.gibbs_beta < 0:
            raise ValueError("gibbs_beta must be finite and nonnegative.")
        if self.factorization_device not in ("cpu", "cuda"):
            raise ValueError("factorization_device must be 'cpu' or 'cuda'.")
        if self.max_memory_mb is not None and (
            not math.isfinite(self.max_memory_mb) or self.max_memory_mb <= 0
        ):
            raise ValueError("max_memory_mb must be finite and positive.")


@dataclass(frozen=True, slots=True)
class FullQuantumAnswer:
    """Result of one-shot full-quantum inference from user prompt to grounded answer."""

    answer: str
    supporting_facts: tuple[str, ...]
    born_probabilities: np.ndarray
    matched_indices: tuple[int, ...]
    entanglement_entropy_bits: float
    max_bond_dim: int
    hilbert_dim: int
    gqsvt_success_prob: float
    grover_consistent_prob: float
    grover_iterations: int
    multi_hop_used: bool
    query_circuit: Circuit


@dataclass
class _QuantumKnowledgeEntry:
    text: str
    topic: str
    mps_sites: list[np.ndarray]
    pauli_observables: np.ndarray  # (6*n - 4,) normalized 1q & 2q transverse Pauli expectations
    entanglement_bits: float


class FullQuantumAI:
    """Scalable, non-Transformer, non-autoregressive Full-Quantum AI engine.

    Operates natively on multi-qubit Matrix Product States (16-32+ qubits) powered by
    OpenQML's tensor-network simulator, GQSVT coherent singular-value filtering, p-body
    quantum Gibbs associative memory, and Grover consistent-subspace amplification.
    """

    def __init__(self, config: FullQuantumAIConfig | None = None) -> None:
        self.config = config or FullQuantumAIConfig()
        n = self.config.num_qubits
        self._budget = budget_bytes(self.config.max_memory_mb)
        require_bytes(448 * n, self._budget, "Full quantum register")
        self.phase_weights = np.ones((3, n), dtype=np.float64)
        self._gqsp_fit: GQSPFitResult = fit_gqsp_angles(
            np.asarray(self.config.gqsvt_coeffs, dtype=np.complex128)
        )
        self._knowledge: list[_QuantumKnowledgeEntry] = []
        self._pauli_matrix: np.ndarray | None = (
            None  # (K, 6*n - 4) contiguous unit rows for BLAS GEMV
        )
        self._knowledge_gram: np.ndarray | None = None

    @property
    def num_knowledge_entries(self) -> int:
        return len(self._knowledge)

    def _resident_bytes(self) -> int:
        size = self.phase_weights.nbytes + getattr(self, "_pending_vector_bytes", 0)
        for entry in self._knowledge:
            size += state_bytes(entry.mps_sites) + entry.pauli_observables.nbytes
            size += 4 * (len(entry.text) + len(entry.topic)) + 256
        for sites in getattr(self, "_vector_sites", ()):
            size += state_bytes(sites)
        for name in (
            "_pauli_matrix",
            "_knowledge_gram",
            "_vector_inputs",
            "_vector_targets",
            "_vector_obs_matrix",
        ):
            array = getattr(self, name, None)
            if array is not None:
                size += array.nbytes
        return size

    def _select_units(self, text: str) -> list[str]:
        require_bytes(
            self._resident_bytes() + 256 * max(1, len(text)),
            self._budget,
            "Text encoding workspace",
        )
        units = _extract_semantic_units(text)
        limit = self.config.max_encoded_units
        if limit is not None and len(units) > limit:
            raise ValueError("Text exceeds the explicitly configured max_encoded_units.")
        return units

    def _admit_pair(self, sites, bond, allocated, resident):
        rows, cols = 2 * sites[bond].shape[0], 2 * sites[bond + 1].shape[2]
        rank = min(rows, cols)
        limit = self.config.max_bond_dim
        if limit is not None:
            rank = min(rank, limit)
        require_bytes(
            resident + 3 * allocated + 16 * (24 * rows * cols + (rows + cols) * rank),
            self._budget,
            "Full quantum MPS split",
        )
        return rank

    def _admit_gram(self, count: int, *, extra: int = 0) -> None:
        # GQSVT, eigensystems, and associative retrieval may retain several
        # complex square matrices. Refuse rather than silently omit entries.
        require_bytes(
            self._resident_bytes() + extra + 512 * count * count + 128 * count,
            self._budget,
            "Full knowledge subspace",
        )

    def to_circuit(self, text: str) -> Circuit:
        """Compile arbitrary user text into a non-commuting multi-qubit OpenQML Circuit."""
        n = self.config.num_qubits
        units = self._select_units(text)
        require_bytes(
            self._resident_bytes() + 512 * (n + 12 * len(units)),
            self._budget,
            "Encoding circuit",
        )
        ops: list[Operation] = [Operation("h", (q,)) for q in range(n)]

        w_ry = self.phase_weights[0]
        w_rz = self.phase_weights[1]
        w_rzz = self.phase_weights[2]
        scale_norm = 1.0 / math.sqrt(float(max(len(units), 1)))

        for step, unit in enumerate(units):
            wires, ry_vals, rz_vals, bonds = _unit_phases(unit, n)
            for q, ry_v, rz_v in zip(wires, ry_vals, rz_vals, strict=True):
                ry_ang = ry_v * float(w_ry[q]) * scale_norm
                rz_ang = rz_v * float(w_rz[q]) * scale_norm
                if abs(ry_ang) > 1e-12:
                    ops.append(Operation("ry", (q,), (ry_ang,)))
                if abs(rz_ang) > 1e-12:
                    ops.append(Operation("rz", (q,), (rz_ang,)))
            parity = step & 1
            for bond, rzz_v in bonds:
                if (bond & 1) == parity:
                    rzz_ang = rzz_v * float(w_rzz[bond]) * scale_norm
                    if abs(rzz_ang) > 1e-12:
                        ops.append(Operation("rzz", (bond, bond + 1), (rzz_ang,)))
        return Circuit(n, operations=tuple(ops))

    @state_factorization
    def encode_to_mps(self, text: str) -> tuple[list[np.ndarray], np.ndarray, float, int]:
        """Encode arbitrary text into a normalized n-qubit MPS state via OpenQML's MPS engine.

        Returns (mps_sites, pauli_observables, max_cut_entanglement_bits, max_bond_dim),
        where `pauli_observables` contains exact 1-qubit (<Y_q>, <Z_q>) and 2-qubit entangled
        (<Y_q Y_{q+1}>, <Z_q Z_{q+1}>, <Y_q Z_{q+1}>, <Z_q Y_{q+1}>) Pauli expectations.
        """
        n = self.config.num_qubits
        units = self._select_units(text)
        resident = self._resident_bytes()
        require_bytes(resident + 448 * n, self._budget, "Full text MPS")
        h_val = 1.0 / math.sqrt(2.0)
        sites: list[np.ndarray] = [
            np.array([[[h_val], [h_val]]], dtype=np.complex128).reshape(1, 2, 1) for _ in range(n)
        ]
        allocated = state_bytes(sites)
        center = 0
        w_ry = self.phase_weights[0]
        w_rz = self.phase_weights[1]
        w_rzz = self.phase_weights[2]
        scale_norm = 1.0 / math.sqrt(float(max(len(units), 1)))

        for step, unit in enumerate(units):
            wires, ry_vals, rz_vals, bonds = _unit_phases(unit, n)
            for q, ry_v, rz_v in zip(wires, ry_vals, rz_vals, strict=True):
                ry_ang = ry_v * float(w_ry[q]) * scale_norm
                rz_ang = rz_v * float(w_rz[q]) * scale_norm
                if abs(ry_ang) > 1e-12 or abs(rz_ang) > 1e-12:
                    u1 = _rz_mat(rz_ang) @ _ry_mat(ry_ang)
                    sites[q] = _apply_1q_site(sites[q], u1, in_place=True)

            parity = step & 1
            for bond, rzz_v in bonds:
                if (bond & 1) != parity:
                    continue
                rzz_ang = rzz_v * float(w_rzz[bond]) * scale_norm
                if abs(rzz_ang) <= 1e-12:
                    continue
                self._admit_pair(sites, bond, allocated, resident)
                _shift_center_to_pair(sites, center, bond, bond + 1)
                rank = self._admit_pair(sites, bond, allocated, resident)
                before = sites[bond].nbytes + sites[bond + 1].nbytes
                _two_site(
                    sites,
                    (bond, bond + 1),
                    _rzz_mat(rzz_ang),
                    rank,
                    self.config.svd_tolerance,
                )
                allocated += sites[bond].nbytes + sites[bond + 1].nbytes - before
                center = bond + 1

        if center != 0:
            _move_center(sites, center, 0)
            center = 0
        c_norm = float(np.linalg.norm(sites[0]))
        if c_norm > 1e-15:
            sites[0] = sites[0] / c_norm

        return self._readout_mps_observables(sites, center)

    def _readout_mps_observables(
        self, sites: list[np.ndarray], center: int
    ) -> tuple[list[np.ndarray], np.ndarray, float, int]:
        n = self.config.num_qubits
        max_bond = max(max(site.shape[0], site.shape[2]) for site in sites)
        require_bytes(
            self._resident_bytes() + 3 * state_bytes(sites) + 256 * max_bond**2 + 64 * n,
            self._budget,
            "Full quantum local readout",
        )
        obs_1q = np.empty(2 * n, dtype=np.float64)
        obs_2q = np.empty(4 * (n - 1), dtype=np.float64)
        ent_bits = 0.0
        for q in range(n):
            if center != q:
                _move_center(sites, center, q)
                center = q
            site_q = sites[q]
            # 1-qubit reduced density matrix via BLAS: rho_q[s, t] = sum_{a,b} s[a,s,b] s[a,t,b]*
            sq_mat = site_q.transpose(1, 0, 2).reshape(2, -1)
            rho_q = sq_mat @ sq_mat.conj().T
            obs_1q[2 * q] = float(-2.0 * np.imag(rho_q[0, 1]))
            obs_1q[2 * q + 1] = float(np.real(rho_q[0, 0] - rho_q[1, 1]))

            if q < n - 1:
                cl, _, cm = site_q.shape
                _, _, cr = sites[q + 1].shape
                theta = (site_q.reshape(cl * 2, cm) @ sites[q + 1].reshape(cm, 2 * cr)).reshape(
                    cl, 4, cr
                )
                t_mat = theta.transpose(1, 0, 2).reshape(4, cl * cr)
                rho_2q = t_mat @ t_mat.conj().T
                base = 4 * q
                # Exact O(1) expectations for YY, ZZ, YZ, ZY directly from rho_2q entries
                obs_2q[base] = float(2.0 * np.real(rho_2q[1, 2] - rho_2q[0, 3]))
                obs_2q[base + 1] = float(
                    np.real(rho_2q[0, 0] - rho_2q[1, 1] - rho_2q[2, 2] + rho_2q[3, 3])
                )
                obs_2q[base + 2] = float(2.0 * np.imag(rho_2q[2, 0] - rho_2q[3, 1]))
                obs_2q[base + 3] = float(2.0 * np.imag(rho_2q[1, 0] - rho_2q[3, 2]))

                mat = site_q.reshape(cl * 2, cm)
                gram = mat.conj().T @ mat if cl * 2 >= cm else mat @ mat.conj().T
                lam = np.linalg.eigvalsh(gram)
                lam = lam[lam > 1e-12]
                lam_sum = float(np.sum(lam))
                if lam_sum > 0.0:
                    lam = lam / lam_sum
                cut_ent = float(-np.sum(lam * np.log2(lam))) if lam.size > 0 else 0.0
                if cut_ent > ent_bits:
                    ent_bits = cut_ent
        max_bond = max(int(s.shape[2]) for s in sites)
        pauli_observables = np.concatenate([obs_1q, obs_2q])
        return sites, pauli_observables, ent_bits, max_bond

    def _update_knowledge_index(self, old_count: int) -> None:
        k_count = len(self._knowledge)
        if k_count == 0:
            self._pauli_matrix = None
            self._knowledge_gram = None
            return
        self._admit_gram(k_count, extra=8 * k_count * (6 * self.config.num_qubits - 4))
        self._pauli_matrix = np.vstack([e.pauli_observables for e in self._knowledge])
        if self._knowledge_gram is not None and self._knowledge_gram.shape == (
            old_count,
            old_count,
        ):
            gram = np.eye(k_count, dtype=np.complex128)
            gram[:old_count, :old_count] = self._knowledge_gram
            for i in range(old_count, k_count):
                for j in range(i):
                    ov = complex(
                        mps_inner_product(
                            self._knowledge[i].mps_sites, self._knowledge[j].mps_sites
                        )
                    )
                    gram[i, j] = ov
                    gram[j, i] = ov.conjugate()
            self._knowledge_gram = 0.5 * (gram + gram.conj().T)
        else:
            gram = np.eye(k_count, dtype=np.complex128)
            for i in range(k_count):
                for j in range(i + 1, k_count):
                    ov = complex(
                        mps_inner_product(
                            self._knowledge[i].mps_sites, self._knowledge[j].mps_sites
                        )
                    )
                    gram[i, j] = ov
                    gram[j, i] = ov.conjugate()
            self._knowledge_gram = 0.5 * (gram + gram.conj().T)

    def ingest(self, documents: str | Sequence[str | tuple[str, str]]) -> int:
        """Continually ingest real natural-language knowledge into the quantum MPS substrate."""
        items: Sequence[str | tuple[str, str]] = (
            (documents,) if isinstance(documents, str) else documents
        )
        old_count = len(self._knowledge)
        old_pauli, old_gram = self._pauli_matrix, self._knowledge_gram
        try:
            added = 0
            for item in items:
                if isinstance(item, tuple):
                    topic, text = str(item[0]).strip(), str(item[1]).strip()
                else:
                    text = str(item).strip()
                    topic = ""
                if not text:
                    continue
                full_text = f"{topic}: {text}" if topic else text
                sites, pauli_obs, ent_bits, _ = self.encode_to_mps(full_text)
                p_norm = float(np.linalg.norm(pauli_obs))
                unit_obs = pauli_obs / p_norm if p_norm > 1e-12 else np.zeros_like(pauli_obs)
                self._admit_gram(len(self._knowledge) + 1, extra=state_bytes(sites))
                self._knowledge.append(
                    _QuantumKnowledgeEntry(
                        text=text,
                        topic=topic,
                        mps_sites=sites,
                        pauli_observables=unit_obs,
                        entanglement_bits=ent_bits,
                    )
                )
                added += 1
            if added > 0:
                self._update_knowledge_index(old_count)
        except Exception:
            del self._knowledge[old_count:]
            self._pauli_matrix, self._knowledge_gram = old_pauli, old_gram
            raise
        return added

    def _query_amplitudes_subset(
        self,
        query_sites: list[np.ndarray],
        query_obs: np.ndarray,
        indices: np.ndarray,
        pauli_corrs: np.ndarray,
    ) -> np.ndarray:
        """Compute complex amplitudes on active quantum subspace."""
        m = indices.size
        amps = np.empty(m, dtype=np.complex128)
        for pos, idx in enumerate(indices):
            ov_mps = complex(mps_inner_product(self._knowledge[int(idx)].mps_sites, query_sites))
            phase = math.atan2(ov_mps.imag, ov_mps.real) if abs(ov_mps) > 1e-15 else 0.0
            mag = 0.15 * abs(ov_mps) + 0.85 * max(float(pauli_corrs[pos]), 0.0)
            amps[pos] = mag * complex(math.cos(phase), math.sin(phase))
        norm = float(np.linalg.norm(amps))
        if norm <= 1e-15:
            return np.full(m, 1.0 / math.sqrt(float(m)), dtype=np.complex128)
        return amps / norm

    def _subspace_gram(self, indices: np.ndarray) -> np.ndarray:
        k_count = len(self._knowledge)
        if self._knowledge_gram is not None and indices.size == k_count:
            return self._knowledge_gram
        m = indices.size
        gram = np.eye(m, dtype=np.complex128)
        for a in range(m):
            sa = self._knowledge[int(indices[a])].mps_sites
            for b in range(a + 1, m):
                ov = complex(mps_inner_product(sa, self._knowledge[int(indices[b])].mps_sites))
                gram[a, b] = ov
                gram[b, a] = ov.conjugate()
        return 0.5 * (gram + gram.conj().T)

    def _gram_dam_retrieve(
        self,
        psi: np.ndarray,
        gram: np.ndarray,
        *,
        beta: float,
    ) -> tuple[np.ndarray, int]:
        """Embed non-orthogonal MPS Gram geometry into QuantumEntangledDAM and retrieve."""
        m = psi.size
        if m == 1:
            return np.array([1.0 + 0.0j], dtype=np.complex128), 0
        g_herm = 0.5 * (gram + gram.conj().T)
        w, u = np.linalg.eigh(g_herm)
        keep = w > 1e-10
        if not np.any(keep) or np.allclose(g_herm, np.eye(m, dtype=np.complex128), atol=1e-12):
            out = _diagonal_gibbs(psi, beta, self.config.p_body)
            return out, int(np.argmax(np.abs(out)))
        u_k = u[:, keep]
        s_k = np.sqrt(w[keep])
        mem_embed = (u_k * s_k[None, :]).conj()
        row_norms = np.linalg.norm(mem_embed, axis=1, keepdims=True)
        if np.any(row_norms <= 1e-12):
            out = _diagonal_gibbs(psi, beta, self.config.p_body)
            return out, int(np.argmax(np.abs(out)))
        dam = QuantumEntangledDAM(mem_embed, beta=beta, p_body=self.config.p_body)
        # Biorthogonal (Tikhonov) dual embedding: M^* q_embed = G (G + reg I)^-1 psi ~= psi
        dual_scale = s_k / (s_k * s_k + 1e-4)
        q_embed = (u_k.conj().T @ psi) * dual_scale
        q_nrm = float(np.linalg.norm(q_embed))
        if q_nrm > 1e-15:
            q_embed = q_embed / q_nrm
        res = dam.quantum_gibbs_retrieve(
            q_embed, inverse_temperature=beta, p_body=self.config.p_body
        )
        out = dam.memories.conj() @ res.retrieved_state
        o_nrm = float(np.linalg.norm(out))
        if o_nrm > 1e-15:
            out = out / o_nrm
        else:
            out = np.full(m, 1.0 / math.sqrt(m), dtype=np.complex128)
        return out, int(np.argmax(np.abs(out)))

    def _sync_modalities(self) -> None:
        """Re-encode all populated modalities so stored MPS states match updated phase_weights."""
        if self._knowledge:
            raw_entries = [(e.topic, e.text) for e in self._knowledge]
            self._knowledge.clear()
            self._pauli_matrix = None
            self._knowledge_gram = None
            self.ingest(raw_entries)
        if (
            getattr(self, "_vector_inputs", None) is not None
            and getattr(self, "_vector_targets", None) is not None
        ):
            self.ingest_vectors(
                self._vector_inputs,
                self._vector_targets,
                task=getattr(self, "_vector_task", "classification"),
            )

    def _ask_core(
        self,
        prompt: str,
        *,
        top_k: int,
        multi_hop: bool,
        build_circuit: bool,
    ) -> tuple[np.ndarray, tuple[int, ...], float, int, float, float, int, Circuit | None]:
        k_count = len(self._knowledge)
        query_circuit = self.to_circuit(prompt) if build_circuit else None
        q_sites, q_obs, ent_bits, max_bond = self.encode_to_mps(prompt)

        # Stage 1: Single BLAS GEMV across all K normalized 1q/2q Pauli observable vectors
        q_obs_norm = float(np.linalg.norm(q_obs))
        if q_obs_norm > 1e-12 and self._pauli_matrix is not None:
            all_pauli_corrs = self._pauli_matrix @ (q_obs / q_obs_norm)
        else:
            all_pauli_corrs = np.zeros(k_count, dtype=np.float64)

        self._admit_gram(k_count, extra=state_bytes(q_sites))
        active_idx = np.arange(k_count, dtype=np.int64)
        active_corrs = all_pauli_corrs

        m = active_idx.size
        q_amps = self._query_amplitudes_subset(q_sites, q_obs, active_idx, active_corrs)

        # Stage 2: Coherent GQSVT (Liu et al. arXiv:2508.21390v2) mixed-parity operator transform
        gram = self._subspace_gram(active_idx)
        op_sem = (0.75 * np.eye(m, dtype=np.complex128) + 0.25 * gram) * (
            np.abs(q_amps)[:, None] + 0.10
        )
        psi_gqsvt, gqsvt_prob, _ = gqsvt_apply_operator(
            op_sem,
            q_amps,
            np.asarray(self.config.gqsvt_coeffs, dtype=np.complex128),
            fit=self._gqsp_fit,
        )

        # Stage 3: Gram-embedded p-Body Pure-Quantum Gibbs Associative Memory (zero softmax)
        evolved_state, hop_local = self._gram_dam_retrieve(
            psi_gqsvt, gram, beta=self.config.gibbs_beta
        )

        # Optional Stage 3b: Full-corpus multi-hop chaining using retrieved attractor as bridge
        if multi_hop and k_count >= 2:
            hop_global = int(active_idx[hop_local])
            hop_entry = self._knowledge[hop_global]
            hop_corrs = self._pauli_matrix[active_idx] @ hop_entry.pauli_observables
            hop_amps = self._query_amplitudes_subset(
                hop_entry.mps_sites, hop_entry.pauli_observables, active_idx, hop_corrs
            )
            bridge_state = 0.75 * evolved_state + 0.25 * hop_amps
            b_norm = float(np.linalg.norm(bridge_state))
            if b_norm > 1e-15:
                bridge_state = bridge_state / b_norm
            evolved_state, _ = self._gram_dam_retrieve(
                bridge_state, gram, beta=0.5 * self.config.gibbs_beta
            )

        # Stage 4: Coherent State-Level Grover Amplification (intrinsic threshold, top_k-invariant)
        raw_probs = np.abs(evolved_state) ** 2
        raw_probs = raw_probs / max(float(np.sum(raw_probs)), 1e-15)
        k_eff = min(int(top_k), m)
        order = np.argsort(raw_probs)[::-1]
        max_marked = max(1, m // 2)
        consistent_local = [int(i) for i in order[:max_marked] if raw_probs[int(i)] > 0.25 / m]
        if not consistent_local:
            consistent_local = [int(order[0])]

        # Stage 5: Coherent Grover oracle + Householder reflection on evolved_state, then Born POVM
        amp_state = evolved_state.copy()
        nrm_e = float(np.linalg.norm(amp_state))
        if nrm_e > 1e-15:
            amp_state = amp_state / nrm_e
        marked_mask = np.zeros(m, dtype=bool)
        marked_mask[consistent_local] = True
        p_marked = float(np.sum(np.abs(amp_state[marked_mask]) ** 2))
        stage5_iters = 0
        if 0.0 < p_marked < 0.5 and m >= 2:
            theta = math.asin(min(math.sqrt(p_marked), 1.0))
            stage5_iters = max(0, int(math.floor(math.pi / (4.0 * theta) - 0.5)))
            # The Grover iterate is an exact rotation in the marked/unmarked
            # subspace. Evaluate all iterations in closed form.
            angle = (2 * stage5_iters + 1) * theta
            amp_state[marked_mask] = amp_state[marked_mask] / math.sqrt(p_marked) * math.sin(angle)
            amp_state[~marked_mask] = (
                amp_state[~marked_mask] / math.sqrt(1.0 - p_marked) * math.cos(angle)
            )
        sub_probs = np.abs(amp_state) ** 2
        sub_probs = sub_probs / max(float(np.sum(sub_probs)), 1e-15)
        stage5_marked_prob = float(np.sum(sub_probs[marked_mask]))

        if m == k_count:
            born_probs = sub_probs
        else:
            born_probs = np.zeros(k_count, dtype=np.float64)
            born_probs[active_idx] = sub_probs

        ranked_local = np.argsort(sub_probs)[::-1][:k_eff]
        matched_indices = tuple(int(active_idx[int(i)]) for i in ranked_local)
        return (
            born_probs,
            matched_indices,
            ent_bits,
            max_bond,
            gqsvt_prob,
            stage5_marked_prob,
            stage5_iters,
            query_circuit,
        )

    def ask(
        self,
        prompt: str,
        *,
        top_k: int = 3,
        multi_hop: bool = False,
    ) -> FullQuantumAnswer:
        """Run end-to-end full-quantum inference (zero Transformer, zero autoregressive loop)."""
        if not self._knowledge:
            raise ValueError("Knowledge substrate is empty. Call ingest(documents) first.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        (
            born_probs,
            matched_indices,
            ent_bits,
            max_bond,
            gqsvt_prob,
            grover_prob,
            grover_iters,
            query_circuit,
        ) = self._ask_core(prompt, top_k=top_k, multi_hop=multi_hop, build_circuit=True)

        supporting = tuple(
            (
                f"[{self._knowledge[i].topic}] {self._knowledge[i].text}"
                if self._knowledge[i].topic
                else self._knowledge[i].text
            )
            for i in matched_indices
        )

        primary = supporting[0]
        if len(supporting) == 1 or born_probs[matched_indices[0]] >= 0.75:
            answer_text = primary
        else:
            extra = [
                supporting[j]
                for j in range(1, len(supporting))
                if born_probs[matched_indices[j]] >= 0.12
            ]
            answer_text = " ".join([primary, *extra]) if extra else primary

        return FullQuantumAnswer(
            answer=answer_text,
            supporting_facts=supporting,
            born_probabilities=born_probs,
            matched_indices=matched_indices,
            entanglement_entropy_bits=ent_bits,
            max_bond_dim=max_bond,
            hilbert_dim=1 << self.config.num_qubits,
            gqsvt_success_prob=gqsvt_prob,
            grover_consistent_prob=grover_prob,
            grover_iterations=grover_iters,
            multi_hop_used=bool(multi_hop),
            query_circuit=query_circuit,  # type: ignore[arg-type]
        )

    def fit(
        self,
        qa_pairs: Sequence[tuple[str, int]],
        *,
        epochs: int = 4,
        learning_rate: float = 0.08,
        seed: int = 42,
    ) -> list[float]:
        """Adapt quantum encoding phase weights via SPSA on Born-rule negative log-likelihood."""
        if not self._knowledge:
            raise ValueError("Knowledge substrate is empty. Call ingest(documents) first.")
        if not qa_pairs:
            raise ValueError("qa_pairs must be non-empty.")
        if epochs < 1 or learning_rate <= 0.0 or not math.isfinite(learning_rate):
            raise ValueError("epochs must be >= 1 and learning_rate must be finite positive.")

        k_count = len(self._knowledge)
        for _, target_idx in qa_pairs:
            if target_idx < 0 or target_idx >= k_count:
                raise ValueError(f"target index {target_idx} out of range [0, {k_count}).")

        rng = np.random.default_rng(seed)
        eps = 0.05
        losses: list[float] = []

        raw_entries = [(e.topic, e.text) for e in self._knowledge]

        def _reencode_and_eval(weights: np.ndarray) -> float:
            self.phase_weights = weights.copy()
            self._knowledge.clear()
            self._pauli_matrix = None
            self._knowledge_gram = None
            self.ingest(raw_entries)
            total = 0.0
            for q_text, tgt in qa_pairs:
                born_probs, *_ = self._ask_core(
                    q_text, top_k=1, multi_hop=False, build_circuit=False
                )
                p_tgt = max(float(born_probs[tgt]), 1e-12)
                total -= math.log(p_tgt)
            return total / float(len(qa_pairs))

        best_weights = self.phase_weights.copy()
        best_loss = _reencode_and_eval(best_weights)

        for _ in range(epochs):
            delta = rng.choice([-1.0, 1.0], size=self.phase_weights.shape)
            orig = best_weights.copy()

            loss_plus = _reencode_and_eval(np.clip(orig + eps * delta, 0.2, 2.5))
            loss_minus = _reencode_and_eval(np.clip(orig - eps * delta, 0.2, 2.5))

            grad_est = ((loss_plus - loss_minus) / (2.0 * eps)) * delta
            cand = np.clip(orig - learning_rate * grad_est, 0.2, 2.5)
            cand_loss = _reencode_and_eval(cand)
            if cand_loss <= best_loss:
                best_loss = cand_loss
                best_weights = cand
            losses.append(best_loss)

        self.phase_weights = best_weights.copy()
        self._sync_modalities()
        return losses

    # ------------------------------------------------------------------
    # General-purpose continuous-vector pure-quantum AI interface
    # ------------------------------------------------------------------
    def _vector_angles(
        self, vector: np.ndarray, *, layers: int = 2
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fold arbitrary-dimension continuous vector into (L, n) Ry, Rz and (L, n-1) Rzz angles."""
        x = np.asarray(vector, dtype=np.float64).reshape(-1)
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise ValueError("vector must be non-empty and finite.")
        if layers < 1:
            raise ValueError("layers must be >= 1.")
        n = self.config.num_qubits
        mapped = np.arctan(x)
        w_ry = self.phase_weights[0]
        w_rz = self.phase_weights[1]
        w_rzz = self.phase_weights[2]
        d = x.size
        layers_eff = max(layers, (d + 2 * n - 1) // (2 * n))
        require_bytes(
            self._resident_bytes() + 128 * n * layers_eff + 32 * d,
            self._budget,
            "Vector angle workspace",
        )
        shifts = (np.arange(layers_eff, dtype=np.intp) * (2 * n if d > n else 7)) % d
        q_idx = np.arange(n, dtype=np.intp)[None, :]
        i0 = ((2 if d > n else 1) * q_idx + shifts[:, None]) % d
        i1 = (2 * q_idx + 1 + shifts[:, None]) % d
        ry = (0.35 + 0.85 * mapped[i0]) * w_ry[None, :]
        rz = (0.25 + 0.75 * mapped[i1]) * w_rz[None, :]
        if n > 1:
            b_idx = np.arange(n - 1, dtype=np.intp)[None, :]
            ia = (b_idx + shifts[:, None]) % d
            ib = (b_idx + 1 + shifts[:, None]) % d
            rzz = 0.55 * np.tanh(mapped[ia] * mapped[ib]) * w_rzz[None, : n - 1]
        else:
            rzz = np.zeros((layers_eff, 0), dtype=np.float64)
        return ry, rz, rzz

    @state_factorization
    def encode_vector_to_mps(
        self, vector: np.ndarray, *, layers: int = 2
    ) -> tuple[list[np.ndarray], np.ndarray, float, int]:
        """Encode an arbitrary-dimension real vector directly into an n-qubit MPS quantum state."""
        n = self.config.num_qubits
        resident = self._resident_bytes()
        require_bytes(resident + 448 * n, self._budget, "Full vector MPS")
        ry_ang, rz_ang, rzz_ang = self._vector_angles(vector, layers=layers)
        resident += ry_ang.nbytes + rz_ang.nbytes + rzz_ang.nbytes
        sites: list[np.ndarray] = []
        for _ in range(n):
            t = np.zeros((1, 2, 1), dtype=np.complex128)
            t[0, 0, 0] = 1.0
            sites.append(t)
        allocated = state_bytes(sites)
        center = 0
        for layer in range(ry_ang.shape[0]):
            for q in range(n):
                gate = _rz_mat(float(rz_ang[layer, q])) @ _ry_mat(float(ry_ang[layer, q]))
                sites[q] = _apply_1q_site(sites[q], gate, in_place=True)
            for bond in range(n - 1):
                ang = float(rzz_ang[layer, bond])
                if abs(ang) <= 1e-12:
                    continue
                self._admit_pair(sites, bond, allocated, resident)
                _shift_center_to_pair(sites, center, bond, bond + 1)
                rank = self._admit_pair(sites, bond, allocated, resident)
                before = sites[bond].nbytes + sites[bond + 1].nbytes
                _two_site(
                    sites,
                    (bond, bond + 1),
                    _rzz_mat(ang),
                    rank,
                    self.config.svd_tolerance,
                )
                allocated += sites[bond].nbytes + sites[bond + 1].nbytes - before
                center = bond + 1
        if center != 0:
            _move_center(sites, center, 0)
            center = 0
        c_norm = float(np.linalg.norm(sites[0]))
        if c_norm > 1e-15:
            sites[0] = sites[0] / c_norm
        return self._readout_mps_observables(sites, center)

    def ingest_vectors(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        task: str = "classification",
    ) -> int:
        """Ingest a continuous feature dataset (X, y) into the pure-quantum MPS memory substrate."""
        if task not in ("classification", "regression", "vector_regression"):
            raise ValueError(
                f"Unsupported task {task!r}; expected "
                "'classification', 'regression', or 'vector_regression'."
            )
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if (
            x_arr.ndim != 2
            or x_arr.shape[0] < 1
            or x_arr.shape[1] < 1
            or not np.all(np.isfinite(x_arr))
        ):
            raise ValueError(
                "X must be a finite 2D array with at least one sample and one feature."
            )
        if task == "vector_regression":
            if y_arr.ndim != 2 or y_arr.shape[0] != x_arr.shape[0] or y_arr.shape[1] < 1:
                raise ValueError(
                    "vector_regression targets y must be a non-empty 2D array "
                    "matching X sample count."
                )
            y_clean = y_arr.astype(np.float64)
            if not np.all(np.isfinite(y_clean)):
                raise ValueError("Regression targets y must be finite.")
        elif task == "regression":
            if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
                raise ValueError("y must be a 1D array matching X sample count.")
            y_clean = y_arr.astype(np.float64)
            if not np.all(np.isfinite(y_clean)):
                raise ValueError("Regression targets y must be finite.")
        else:
            if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
                raise ValueError("y must be a 1D array matching X sample count.")
            y_clean = y_arr.copy()
        new_sites: list[list[np.ndarray]] = []
        obs_rows: list[np.ndarray] = []
        retained = x_arr.nbytes + y_clean.nbytes
        try:
            for i in range(x_arr.shape[0]):
                self._pending_vector_bytes = retained
                sites, pauli_obs, _, _ = self.encode_vector_to_mps(x_arr[i])
                retained += state_bytes(sites) + 2 * pauli_obs.nbytes
                self._pending_vector_bytes = 0
                require_bytes(
                    self._resident_bytes() + retained, self._budget, "Vector training states"
                )
                new_sites.append(sites)
                obs_rows.append(pauli_obs)
        finally:
            self._pending_vector_bytes = 0
        self._vector_task = task
        self._vector_targets = y_clean
        self._vector_inputs = x_arr.copy()
        self._vector_sites = new_sites
        self._vector_obs_matrix = np.vstack(obs_rows)
        return int(x_arr.shape[0])

    def predict_vector(
        self, vector: np.ndarray, *, _exclude_index: int | None = None
    ) -> dict[str, Any]:
        """Run pure-quantum MPS + p-body Quantum Gibbs DAM inference on a feature vector."""
        if not hasattr(self, "_vector_sites") or not self._vector_sites:
            raise ValueError("No vector dataset ingested. Call ingest_vectors(X, y) first.")
        q_sites, q_obs, ent_bits, max_bond = self.encode_vector_to_mps(vector)
        k_count = len(self._vector_sites)
        require_bytes(
            self._resident_bytes() + state_bytes(q_sites) + 128 * k_count,
            self._budget,
            "Vector retrieval workspace",
        )
        active_idx = np.arange(k_count, dtype=np.intp)
        if _exclude_index is not None and active_idx.size > 1:
            active_idx = active_idx[active_idx != int(_exclude_index)]

        m = int(active_idx.size)
        amps = np.empty(m, dtype=np.complex128)
        for pos, idx in enumerate(active_idx):
            amps[pos] = mps_inner_product(self._vector_sites[int(idx)], q_sites)
        amp_norm = float(np.linalg.norm(amps))
        q_sub = (
            amps / amp_norm
            if amp_norm > 1e-15
            else np.full(m, 1.0 / math.sqrt(m), dtype=np.complex128)
        )

        # The identity-basis Hamiltonian is diagonal. Apply the same
        # normalized Gibbs state in O(m) space without a dense identity/Gram.
        evolved = _diagonal_gibbs(q_sub, self.config.gibbs_beta, self.config.p_body)
        born_sub = np.abs(evolved) ** 2
        born_sub /= max(float(np.sum(born_sub)), 1e-15)

        targets_sub = self._vector_targets[active_idx]
        if self._vector_task == "classification":
            classes = np.unique(self._vector_targets)
            class_probs = {cls: float(np.sum(born_sub[targets_sub == cls])) for cls in classes}
            pred = max(class_probs.items(), key=lambda kv: kv[1])[0]
            return {
                "prediction": pred,
                "class_probabilities": class_probs,
                "entanglement_entropy_bits": ent_bits,
                "max_bond_dim": max_bond,
            }
        t_f = targets_sub.astype(np.float64)
        pred_val: float | np.ndarray = (
            float(np.sum(born_sub * t_f))
            if t_f.ndim == 1
            else np.asarray(born_sub @ t_f, dtype=np.float64)
        )
        return {
            "prediction": pred_val,
            "born_weights": born_sub,
            "entanglement_entropy_bits": ent_bits,
            "max_bond_dim": max_bond,
        }

    def batch_predict_vectors(self, X: np.ndarray) -> list[dict[str, Any]]:
        """Run pure-quantum inference over a 2D batch of continuous feature vectors."""
        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[None, :]
        if x_arr.ndim != 2 or x_arr.shape[0] < 1:
            raise ValueError("X must be a non-empty 1D or 2D array.")
        return [self.predict_vector(x_arr[i]) for i in range(x_arr.shape[0])]

    def score_vectors(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute accuracy (classification) or R^2 (regression) on continuous feature vectors."""
        preds = [r["prediction"] for r in self.batch_predict_vectors(X)]
        y_arr = np.asarray(y)
        if len(preds) != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")
        if getattr(self, "_vector_task", "classification") == "classification":
            return float(np.mean(np.asarray(preds) == y_arr))
        y_f = y_arr.astype(np.float64)
        p_f = np.asarray(preds, dtype=np.float64)
        ss_res = float(np.sum((y_f - p_f) ** 2))
        ss_tot = float(np.sum((y_f - np.mean(y_f, axis=0, keepdims=True)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    def fit_vectors(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        task: str = "classification",
        epochs: int = 5,
        learning_rate: float = 0.10,
        seed: int = 42,
    ) -> list[float]:
        """Train pure-quantum MPS phase weights on continuous vectors via monotonic SPSA."""
        if epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and > 0.")
        x_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.ingest_vectors(x_arr, y_arr, task=task)
        rng = np.random.default_rng(seed)
        n_samples = x_arr.shape[0]
        eval_count = min(n_samples, 16)
        eval_idx = np.linspace(0, n_samples - 1, eval_count, dtype=int)

        def _eval_loss(weights: np.ndarray) -> float:
            self.phase_weights = np.clip(weights, 0.2, 2.5).copy()
            self.ingest_vectors(x_arr, y_arr, task=task)
            total = 0.0
            for idx in eval_idx:
                res = self.predict_vector(
                    x_arr[int(idx)],
                    _exclude_index=int(idx) if n_samples > 1 else None,
                )
                if task == "classification":
                    p_tgt = float(res["class_probabilities"].get(y_arr[int(idx)].item(), 1e-12))
                    total -= math.log(max(p_tgt, 1e-12))
                else:
                    diff = np.asarray(res["prediction"], dtype=np.float64) - np.asarray(
                        y_arr[int(idx)], dtype=np.float64
                    )
                    total += float(np.mean(diff * diff))
            return total / float(eval_count)

        best_w = np.clip(self.phase_weights, 0.2, 2.5).copy()
        best_loss = _eval_loss(best_w)
        losses: list[float] = []
        for ep in range(epochs):
            delta = rng.choice([-1.0, 1.0], size=best_w.shape)
            ck = 0.08 / ((ep + 1) ** 0.101)
            ak = learning_rate / ((ep + 1) ** 0.602)
            l_plus = _eval_loss(np.clip(best_w + ck * delta, 0.2, 2.5))
            l_minus = _eval_loss(np.clip(best_w - ck * delta, 0.2, 2.5))
            grad = (l_plus - l_minus) / (2.0 * ck) * delta
            cand = np.clip(best_w - ak * grad, 0.2, 2.5)
            cand_loss = _eval_loss(cand)
            if cand_loss < best_loss:
                best_loss = cand_loss
                best_w = cand
            losses.append(best_loss)
        self.phase_weights = best_w.copy()
        self._sync_modalities()
        return losses


__all__ = [
    "FullQuantumAI",
    "FullQuantumAIConfig",
    "FullQuantumAnswer",
]
