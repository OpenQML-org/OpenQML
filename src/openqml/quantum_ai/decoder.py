"""Zero-Classical-Softmax Born-Rule POVM Decoder for ``openqml.quantum_ai``.

Inspired by Gogus (Oct 2026, arXiv:2610.12806) and Quantum Gibbs Decoding
(arXiv:2610.03566):
- Applies a trainable readout unitary V_read(phi) to the final quantum state rho_out.
- Evaluates exact Born-rule probabilities over ANY vocabulary size V via a canonical
  tight-frame POVM {E_v}_{v=0}^{V-1} satisfying E_v >= 0 and sum_v E_v = I exactly:
      G = sum_{v=0}^{V-1} |u_v><u_v| + delta * I_D
      S = G^{-1/2}
      E_v = S |u_v><u_v| S + (delta / V) * S^2
      p(v) = Tr(E_v V_read rho_out V_read^dag)
- No classical linear projection and no classical softmax are used anywhere.
"""

from __future__ import annotations

import numpy as np

from ..compute.kernel import check_qubit_memory_budget
from ..ir.core import integer
from ._state_workspace import budget_bytes, require_bytes
from .config import BornDecoderConfig
from .primitives import build_hardware_efficient_unitary, state_to_density


class BornRulePOVMDecoder:
    """All-quantum Born-rule POVM vocabulary readout and direct single-shot sampler."""

    def __init__(
        self,
        num_qubits: int,
        vocab_size: int,
        config: BornDecoderConfig,
        seed: int | None = None,
    ) -> None:
        self.num_qubits = num_qubits = integer(num_qubits, "num_qubits", 1)
        vocab_size = integer(vocab_size, "vocab_size", 1)
        self._budget = budget_bytes(config.max_memory_mb)
        check_qubit_memory_budget(
            num_qubits,
            exponent_scale=2,
            copies=10,
            max_memory_mb=config.max_memory_mb,
            label="POVM workspace",
        )
        self.dim = 1 << num_qubits
        self.vocab_size = vocab_size
        self.config = config
        self.rng = np.random.default_rng(seed)

        self._admit(vocab_size)
        self.readout_params = self.rng.normal(
            0.0,
            1 / np.sqrt(num_qubits * max(1, config.readout_layers)),
            size=(config.readout_layers, num_qubits, 3),
        )
        # Complex frame vectors |u_v> in C^D stored as real + imag parts: (V, D, 2)
        self.frame_vectors = self.rng.normal(
            0.0, (2 * self.dim) ** -0.5, size=(vocab_size, self.dim, 2)
        )
        self._delta = 1e-3

    def _admit(self, vocab_size: int, *, explicit=False):
        matrices = 10 + (vocab_size if explicit else 0)
        require_bytes(
            16 * (matrices * self.dim**2 + 4 * vocab_size * self.dim)
            + 24 * self.num_qubits * self.config.readout_layers,
            self._budget,
            "POVM workspace",
        )

    def ensure_vocab_capacity(self, vocab_size: int) -> None:
        if vocab_size <= self.vocab_size:
            return
        self._admit(integer(vocab_size, "vocab_size", 1))
        extra = self.rng.normal(
            0.0, (2 * self.dim) ** -0.5, size=(vocab_size - self.vocab_size, self.dim, 2)
        )
        self.frame_vectors = np.concatenate([self.frame_vectors, extra], axis=0)
        self.vocab_size = vocab_size

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([self.readout_params.ravel(), self.frame_vectors.ravel()])

    def set_flat_params(self, vec: np.ndarray) -> None:
        r_shape = (self.config.readout_layers, self.num_qubits, 3)
        r_sz = int(np.prod(r_shape))
        self.readout_params = vec[:r_sz].reshape(r_shape).copy()
        self.frame_vectors = vec[r_sz:].reshape((self.vocab_size, self.dim, 2)).copy()

    def _complex_frames(self) -> np.ndarray:
        """Return complex matrix U of shape (V, D) whose rows are |u_v>."""
        return self.frame_vectors[:, :, 0] + 1.0j * self.frame_vectors[:, :, 1]

    def _inverse_sqrt_frame_operator(self, frames: np.ndarray) -> np.ndarray:
        """Compute S = (sum_v |u_v><u_v| + delta I)^{-1/2} via eigendecomposition."""
        # frames[v] is |u_v>, so sum_v |u_v><u_v| = frames.T @ frames.conj()
        g_mat = frames.T @ frames.conj() + self._delta * np.eye(self.dim, dtype=np.complex128)
        evals, evecs = np.linalg.eigh(g_mat)
        evals = np.maximum(evals, 1e-12)
        return (evecs * (1.0 / np.sqrt(evals))) @ evecs.conj().T

    def povm_elements(self) -> list[np.ndarray]:
        """Explicitly construct all V POVM matrices {E_v} satisfying sum_v E_v = I."""
        self._admit(self.vocab_size, explicit=True)
        frames = self._complex_frames()
        s_mat = self._inverse_sqrt_frame_operator(frames)
        s2 = s_mat @ s_mat
        elements: list[np.ndarray] = []
        for v in range(self.vocab_size):
            sv = s_mat @ frames[v]
            e_v = np.outer(sv, np.conj(sv)) + (self._delta / self.vocab_size) * s2
            elements.append(e_v)
        return elements

    def born_probabilities(self, state: np.ndarray) -> np.ndarray:
        """Compute exact Born-rule probabilities p(v) = Tr(E_v V_read rho V_read^dag)."""
        rho = state_to_density(state) if state.ndim == 1 else np.asarray(state, dtype=np.complex128)
        v_read = build_hardware_efficient_unitary(self.readout_params, self.num_qubits)
        rho_read = v_read @ rho @ v_read.conj().T

        frames = self._complex_frames()
        s_mat = self._inverse_sqrt_frame_operator(frames)
        # Tr(S |u_v><u_v| S rho_read) = <u_v | S rho_read S | u_v>
        m_mat = s_mat @ rho_read @ s_mat
        p_main = np.real(np.einsum("vj,jk,vk->v", frames.conj(), m_mat, frames))
        p_iso = (self._delta / self.vocab_size) * float(np.real(np.trace(m_mat)))
        probs = np.maximum(p_main + p_iso, 0.0)
        total = float(np.sum(probs))
        if total <= 0.0:
            return np.full(self.vocab_size, 1.0 / self.vocab_size, dtype=np.float64)
        return probs / total

    def sample_from_state(
        self,
        state: np.ndarray,
        *,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        rng: np.random.Generator | None = None,
        forbidden_ids: tuple[int, ...] = (),
        greedy: bool = False,
    ) -> tuple[int, float]:
        """Collapse one quantum state via Born-rule POVM measurement."""
        probs = self.born_probabilities(state).copy()
        for fid in forbidden_ids:
            if 0 <= fid < len(probs):
                probs[fid] = 0.0

        if float(np.sum(probs)) <= 0.0:
            raise ValueError(
                "No allowed tokens with positive probability remain after applying forbidden_ids."
            )

        if greedy:
            best = int(np.argmax(probs))
            return best, float(probs[best])

        temp = self.config.temperature if temperature is None else temperature
        if not np.isfinite(temp) or temp <= 0.0:
            raise ValueError("temperature must be a finite positive number.")
        if temp != 1.0:
            probs = np.power(np.maximum(probs, self.config.epsilon), 1.0 / temp)
            for fid in forbidden_ids:
                if 0 <= fid < len(probs):
                    probs[fid] = 0.0

        k = self.config.top_k if top_k is None else top_k
        if k > 0 and k < len(probs):
            keep_idx = np.argpartition(probs, -k)[-k:]
            mask = np.zeros_like(probs, dtype=bool)
            mask[keep_idx] = True
            probs[~mask] = 0.0

        p_cut = self.config.top_p if top_p is None else top_p
        if p_cut < 1.0:
            order = np.argsort(probs)[::-1]
            sorted_p = probs[order]
            total = float(np.sum(sorted_p))
            if total > 0.0:
                cdf = np.cumsum(sorted_p / total)
                cutoff = int(np.searchsorted(cdf, p_cut)) + 1
                keep = order[: max(1, cutoff)]
                mask = np.zeros_like(probs, dtype=bool)
                mask[keep] = True
                probs[~mask] = 0.0

        total = float(np.sum(probs))
        if total <= 0.0:
            raise ValueError("No allowed tokens with positive probability remain after filtering.")
        probs /= total

        sampler = rng if rng is not None else self.rng
        token_id = int(sampler.choice(self.vocab_size, p=probs))
        return token_id, float(probs[token_id])
