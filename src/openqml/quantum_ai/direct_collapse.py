"""Interference of prompt-conditioned phase oracles and register-wide mixers."""

from __future__ import annotations

import numpy as np

from ..compute.kernel import check_qubit_memory_budget
from ..ir.core import integer
from ._state_workspace import budget_bytes, require_bytes
from .config import DirectCollapseConfig
from .primitives import (
    apply_rzz_to_state,
    apply_single_qubit_gate_to_state,
    normalize_state,
    partial_trace,
    rx,
    rz,
)


class QuantumInterferenceDirectSolver:
    """Non-autoregressive direct answer solver via superposition, entanglement & interference.

    Pipeline (ZERO autoregressive loop):
    1. Extract barren-plateau-free 1-local & 2-local Pauli observables from the
       holographic prompt density matrix rho_prompt.
    2. Prepare the answer register in uniform quantum superposition |+>^{otimes n_A}.
    3. Apply K rounds of prompt-conditioned Quantum Interference Amplification:
       - Phase Oracle U_P(gamma_k; rho_prompt) = exp(-i gamma_k H_ans(rho_prompt))
         (encodes prompt-to-answer energy landscape in quantum phases)
       - Cross-Slot Ising-ZZ Entangler (QD3PM joint-distribution entanglement)
       - Grover / Transverse-Field Diffusion Mixer U_M(beta_k) = exp(-i beta_k sum_j X_j)
         (constructively interferes aligned answer phases, destructively cancels others)
    4. Perform ONE single-shot Born-rule collapse over the full answer register!
    """

    def __init__(
        self,
        prompt_qubits: int,
        config: DirectCollapseConfig,
        seed: int | None = None,
    ) -> None:
        self.prompt_qubits = prompt_qubits = integer(prompt_qubits, "prompt_qubits", 1)
        self.answer_qubits = integer(config.answer_qubits, "answer_qubits", 1)
        if integer(config.slot_qubits, "slot_qubits", 1) > self.answer_qubits:
            raise ValueError("A slot must fit in the answer register.")
        rounds = integer(config.interference_rounds, "interference_rounds", 1)
        self._budget = budget_bytes(config.max_memory_mb)
        check_qubit_memory_budget(
            self.answer_qubits,
            copies=self.answer_qubits + 10,
            max_memory_mb=config.max_memory_mb,
            label="Answer register",
        )
        check_qubit_memory_budget(
            prompt_qubits,
            exponent_scale=2,
            max_memory_mb=config.max_memory_mb,
            label="Prompt density",
        )
        self._working = (
            16 * (self.answer_qubits + 10) * (1 << self.answer_qubits)
            + 32 * (1 << (2 * prompt_qubits))
            + 16 * (self.answer_qubits * (1 + 3 * prompt_qubits) + rounds)
        )
        require_bytes(self._working, self._budget, "Interference workspace")
        self.answer_dim = 1 << self.answer_qubits
        self.config = config
        self.rng = np.random.default_rng(seed)

        # Prompt feature dimension: 1 (bias) + 3 * prompt_qubits (<X>, <Y>, <Z> per wire)
        self.num_prompt_features = 1 + 3 * prompt_qubits

        # Trainable prompt-to-answer Hamiltonian phase map:
        # Maps prompt quantum observables to local Z fields & ZZ couplings on the answer register
        # (compact O(n_A * n_P) parameters -> zero barren plateau!)
        scale = self.num_prompt_features**-0.5 if config.init_scale is None else config.init_scale
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("init_scale must be positive and finite.")
        self.phase_map_z = self.rng.normal(
            0.0, scale, size=(self.answer_qubits, self.num_prompt_features)
        )
        self.phase_map_zz = self.rng.normal(
            0.0, scale, size=(self.answer_qubits, self.num_prompt_features)
        )
        # Trainable QAOA / Grover interference schedule (gamma_k, beta_k) for K rounds
        self.gammas = self.rng.normal(0, rounds**-0.5, size=rounds)
        self.betas = self.rng.normal(0, rounds**-0.5, size=rounds)

        # Precompute computational basis parity tables for fast O(2^{n_A}) diagonal oracle
        indices = np.arange(self.answer_dim, dtype=np.int64)
        self._z_basis = np.empty((self.answer_qubits, self.answer_dim), dtype=np.float64)
        for q in range(self.answer_qubits):
            bit = (indices >> (self.answer_qubits - 1 - q)) & 1
            self._z_basis[q] = 1.0 - 2.0 * bit
        self._zz_basis = np.empty((self.answer_qubits, self.answer_dim), dtype=np.float64)
        for q in range(self.answer_qubits):
            nxt = (q + 1) % self.answer_qubits
            self._zz_basis[q] = self._z_basis[q] * self._z_basis[nxt]

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate(
            [
                self.phase_map_z.ravel(),
                self.phase_map_zz.ravel(),
                self.gammas.ravel(),
                self.betas.ravel(),
            ]
        )

    def set_flat_params(self, vec: np.ndarray) -> None:
        vec = np.asarray(vec, dtype=np.float64)
        expected = 2 * (self.phase_map_z.size + self.gammas.size)
        if vec.shape != (expected,) or not np.isfinite(vec).all():
            raise ValueError("Invalid interference parameters.")
        offset = 0

        def take(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal offset
            sz = int(np.prod(shape))
            out = vec[offset : offset + sz].reshape(shape).copy()
            offset += sz
            return out

        self.phase_map_z = take((self.answer_qubits, self.num_prompt_features))
        self.phase_map_zz = take((self.answer_qubits, self.num_prompt_features))
        self.gammas = take((self.config.interference_rounds,))
        self.betas = take((self.config.interference_rounds,))

    def extract_prompt_observables(self, rho_prompt: np.ndarray) -> np.ndarray:
        """Measure barren-plateau-free 1-local Pauli expectations (<X>, <Y>, <Z>) of rho_prompt."""
        feats = np.empty(self.num_prompt_features, dtype=np.float64)
        feats[0] = 1.0
        rho = np.asarray(rho_prompt, dtype=np.complex128)
        for q in range(self.prompt_qubits):
            rho_q = partial_trace(rho, [q], self.prompt_qubits)
            base = 1 + 3 * q
            feats[base] = float(2.0 * np.real(rho_q[0, 1]))
            feats[base + 1] = float(-2.0 * np.imag(rho_q[0, 1]))
            feats[base + 2] = float(np.real(rho_q[0, 0] - rho_q[1, 1]))
        return feats

    def evolve_answer_superposition(
        self,
        rho_prompt: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """Prepare |+>^{otimes n_A} and run K parallel Quantum Interference Amplification rounds.

        Returns:
            (psi_ans, entanglement_entropy_bits, peak_amplification_ratio)
        """
        feats = self.extract_prompt_observables(rho_prompt)
        # Prompt-conditioned diagonal answer Hamiltonian eigenvalues E(a) = sum h_q Z_q + sum J_q
        # Z_q Z_{q+1}
        h_z = self.phase_map_z @ feats
        j_zz = self.phase_map_zz @ feats
        energies = h_z @ self._z_basis + j_zz @ self._zz_basis

        # Step 1: Equal quantum superposition |+>^{otimes n_A} over all 2^{n_A} answer basis states
        psi = np.full(self.answer_dim, 1.0 / np.sqrt(float(self.answer_dim)), dtype=np.complex128)
        uniform_prob = 1.0 / self.answer_dim

        # Step 2: K rounds of Phase Oracle + Entangling ZZ + Transverse-Field Diffusion Mixer
        for k in range(self.config.interference_rounds):
            # Phase oracle: imparts prompt-conditioned relative phases exp(-i gamma_k E(a))
            psi = psi * np.exp(-1.0j * float(self.gammas[k]) * energies)
            # Cross-slot Ising-ZZ entanglement (QD3PM joint-distribution correlation)
            if self.answer_qubits >= 2:
                zz_count = 1 if self.answer_qubits == 2 else self.answer_qubits
                for q in range(zz_count):
                    psi = apply_rzz_to_state(
                        psi,
                        q,
                        (q + 1) % self.answer_qubits,
                        float(0.25 * self.gammas[k] * j_zz[q]),
                        self.answer_qubits,
                    )
            # Transverse-field Grover/QAOA diffusion mixer: exp(-i beta_k sum_q X_q)
            for q in range(self.answer_qubits):
                psi = apply_single_qubit_gate_to_state(
                    psi, rx(2.0 * float(self.betas[k])), q, self.answer_qubits
                )
                psi = apply_single_qubit_gate_to_state(
                    psi, rz(float(0.5 * self.gammas[k] * h_z[q])), q, self.answer_qubits
                )

        psi = normalize_state(psi)
        probs = np.abs(psi) ** 2
        amp_ratio = float(np.max(probs) / uniform_prob)

        # Bipartite entanglement entropy S(rho_{half}) via O(2^{1.5 n}) Schmidt SVD
        if self.answer_qubits <= 1:
            ent_entropy = 0.0
        else:
            half = max(1, self.answer_qubits // 2)
            sv = np.linalg.svd(psi.reshape(1 << half, -1), compute_uv=False)
            lam = sv * sv
            lam = lam[lam > 1e-12]
            ent_entropy = float(-np.sum(lam * np.log2(lam)))
        return psi, ent_entropy, amp_ratio

    def parallel_slot_densities(
        self,
        psi_ans: np.ndarray,
        num_slots: int,
    ) -> list[np.ndarray]:
        """Extract entangled reduced density matrices for parallel output character slots.

        Each slot receives a distinct overlapping subset of qubits from the globally
        entangled answer state |psi_ans>, so all M character positions collapse
        simultaneously in ONE shot while preserving cross-slot quantum correlations.
        """
        num_slots = integer(num_slots, "num_slots", 1)
        slot_q = self.config.slot_qubits
        require_bytes(
            self._working + num_slots * (256 + 16 * (1 << (2 * slot_q))),
            self._budget,
            "Slot densities",
        )
        psi_t = np.asarray(psi_ans, dtype=np.complex128).reshape((2,) * self.answer_qubits)
        slots: list[np.ndarray] = []
        for s in range(num_slots):
            wires = sorted({(s + offset) % self.answer_qubits for offset in range(slot_q)})
            if len(wires) < slot_q:
                wires = list(range(slot_q))
            rest = [w for w in range(self.answer_qubits) if w not in wires]
            mat = np.transpose(psi_t, wires + rest).reshape(1 << len(wires), -1)
            slots.append(mat @ mat.conj().T)
        return slots
