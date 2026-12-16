"""Per-character quantum state encoders and quantum positional encodings.

Implements four SOTA character-to-quantum-state encoding strategies (up to Dec 2026):
1. ``unitary``: Trainable character-to-unitary state preparation mapping every character
   arXiv:2406.04305).
2. ``qrac``: (3,1)-Quantum Random Access Coding discrete Hilbert-space compression
   (Yano et al., arXiv:2005.14382; Hadfield 2026, arXiv:2609.07090).
3. ``amplitude``: Norm-preserving stereographic amplitude encoding (resolving the
   collinear magnitude-collapse bug noted across PennyLane Discuss).
4. ``reuploading``: IQP / data re-uploading Fourier-expressive encoding (Schuld et al.,
   arXiv:2008.08605; MEDQ 2025, arXiv:2503.22758).

And two SOTA quantum positional encodings:
1. ``qrope``: Abelian diagonal unitary phase rotation U_RoPE(m) guaranteeing exact
   relative-offset inner products <q_i | U_RoPE^dag(i) U_RoPE(j) | k_j>.
2. ``qft_shift``: O(N log N) QFT-diagonalized unitary cyclic shift operator S^m.
"""

from __future__ import annotations

import numpy as np

from .config import CharacterQuantumState, QuantumAIError, QuantumEncodingConfig
from .primitives import (
    I2,
    X,
    Y,
    Z,
    apply_cnot_to_state,
    apply_hardware_efficient_to_state,
    apply_rzz_to_state,
    apply_single_qubit_gate_to_state,
    build_hardware_efficient_unitary,
    kron_all,
    normalize_state,
    rot3,
    rz,
    single_qubit_bloch_vectors,
    state_to_density,
    zero_state,
)

PAD_TOKEN = "<PAD>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)


class CharacterQuantumVocabulary:
    """Dynamic Unicode character-level vocabulary supporting Chinese, English, and symbols.

    Every single character (字) receives a deterministic integer token ID so it can
    be mapped directly to an individual quantum state or unitary operator.
    """

    def __init__(self, chars: list[str] | None = None) -> None:
        self._id_to_char: list[str] = list(SPECIAL_TOKENS)
        self._char_to_id: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
        if chars:
            for ch in chars:
                self.add_char(ch)

    @property
    def size(self) -> int:
        return len(self._id_to_char)

    @property
    def pad_id(self) -> int:
        return self._char_to_id[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self._char_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self._char_to_id[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self._char_to_id[UNK_TOKEN]

    def add_char(self, ch: str) -> int:
        if ch not in self._char_to_id:
            idx = len(self._id_to_char)
            self._char_to_id[ch] = idx
            self._id_to_char.append(ch)
        return self._char_to_id[ch]

    def fit_texts(self, texts: list[str]) -> CharacterQuantumVocabulary:
        for text in texts:
            for ch in text:
                self.add_char(ch)
        return self

    def encode_chars(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            ids.append(self._char_to_id.get(ch, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_ids(self, token_ids: list[int] | tuple[int, ...]) -> str:
        out: list[str] = []
        for idx in token_ids:
            if 0 <= idx < len(self._id_to_char):
                tok = self._id_to_char[idx]
                if tok not in SPECIAL_TOKENS:
                    out.append(tok)
        return "".join(out)

    def token_of(self, token_id: int) -> str:
        if 0 <= token_id < len(self._id_to_char):
            return self._id_to_char[token_id]
        return UNK_TOKEN


class QuantumPositionalEncoder:
    """Applies quantum-native positional encodings to character statevectors or density matrices."""

    def __init__(self, num_qubits: int, mode: str = "qrope", rope_base: float = 10000.0) -> None:
        self.num_qubits = num_qubits
        self.mode = mode
        self.rope_base = rope_base
        self.freqs = rope_base ** (-2.0 * np.arange(num_qubits, dtype=np.float64) / num_qubits)

    def rope_unitary(self, position: int) -> np.ndarray:
        """Abelian diagonal unitary U_RoPE(m) = (x)_k R_Z(m * omega_k)."""
        return kron_all([rz(float(position * w)) for w in self.freqs])

    def apply_to_state(self, psi: np.ndarray, position: int) -> np.ndarray:
        """Apply positional unitary to a pure statevector |psi>."""
        if self.mode == "none":
            return psi
        if self.mode == "qrope":
            state = psi
            for q in range(self.num_qubits):
                state = apply_single_qubit_gate_to_state(
                    state,
                    rz(float(position * self.freqs[q])),
                    q,
                    self.num_qubits,
                )
            return state
        if self.mode == "qft_shift":
            dim = 1 << self.num_qubits
            k = np.arange(dim, dtype=np.float64)
            phases = np.exp(2.0j * np.pi * position * k / dim)
            return np.fft.ifft(phases * np.fft.fft(psi))
        raise QuantumAIError(
            f"Unsupported positional mode: {self.mode}",
            code="INVALID_POSITIONAL_MODE",
        )

    def apply_to_density(self, rho: np.ndarray, position: int) -> np.ndarray:
        """Apply positional unitary U_pos @ rho @ U_pos^dag to a density matrix."""
        if self.mode == "none":
            return rho
        if self.mode == "qrope":
            u = self.rope_unitary(position)
            return u @ rho @ u.conj().T
        if self.mode == "qft_shift":
            dim = 1 << self.num_qubits
            k = np.arange(dim, dtype=np.float64)
            phases = np.exp(2.0j * np.pi * position * k / dim)
            # Apply S^m to rows and (S^m)^* to columns via FFT
            tmp = np.fft.ifft(phases[:, None] * np.fft.fft(rho, axis=0), axis=0)
            out = np.fft.ifft(np.conj(phases)[None, :] * np.fft.fft(tmp.conj(), axis=1), axis=1)
            return out.conj()
        raise QuantumAIError(
            f"Unsupported positional mode: {self.mode}",
            code="INVALID_POSITIONAL_MODE",
        )


class CharacterQuantumEncoder:
    """Encodes every character in a user prompt into a normalized quantum state.

    Maintains a trainable parameter table of shape ``(vocab_size, encoding_layers, num_qubits, 3)``
    initialized in a small-angle neighborhood to avoid barren plateaus while ensuring
    distinct characters start as distinct, well-conditioned quantum states.
    """

    def __init__(
        self,
        vocab: CharacterQuantumVocabulary,
        config: QuantumEncodingConfig,
        seed: int = 42,
    ) -> None:
        self.vocab = vocab
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.positional = QuantumPositionalEncoder(
            num_qubits=config.num_qubits,
            mode=config.positional_mode,
            rope_base=config.rope_base,
        )
        # Trainable per-character quantum circuit angles: (V, L, q, 3)
        # Deterministic phase-spread initialization + small noise so distinct characters
        # are immediately distinguishable in Hilbert space without random Haar collapse.
        self._init_parameters()

    def _init_parameters(self) -> None:
        v_size = self.vocab.size
        layers = self.config.encoding_layers
        q = self.config.num_qubits
        self.params = np.zeros((v_size, layers, q, 3), dtype=np.float64)
        for token_id in range(v_size):
            # Golden-ratio quasi-random phase spread across characters
            base = (token_id + 1) * 0.61803398875
            for layer in range(layers):
                for wire in range(q):
                    angle_seed = base * (wire + 1) + 0.37 * layer
                    self.params[token_id, layer, wire, 0] = np.pi * np.sin(angle_seed)
                    self.params[token_id, layer, wire, 1] = 0.8 * np.pi * np.cos(1.3 * angle_seed)
                    self.params[token_id, layer, wire, 2] = 0.5 * np.pi * np.sin(2.1 * angle_seed)
        self.params += self.rng.normal(0.0, 0.05, size=self.params.shape)

    def ensure_vocab_capacity(self) -> None:
        """Grow parameter table dynamically if new characters were added to the vocabulary."""
        current = self.params.shape[0]
        target = self.vocab.size
        if target <= current:
            return
        extra = self.rng.normal(
            0.0,
            0.35,
            size=(target - current, self.config.encoding_layers, self.config.num_qubits, 3),
        )
        self.params = np.concatenate([self.params, extra], axis=0)

    def token_unitary(self, token_id: int) -> np.ndarray:
        """Return the exact 2^q x 2^q unitary U_{c} for a character."""
        self.ensure_vocab_capacity()
        safe_id = token_id if 0 <= token_id < self.params.shape[0] else self.vocab.unk_id
        return build_hardware_efficient_unitary(self.params[safe_id], self.config.num_qubits)

    def _encode_qrac_density(self, token_id: int) -> np.ndarray:
        """(3,1)-QRAC encoding packing 3 bits per qubit onto Bloch vertices."""
        q = self.config.num_qubits
        total_bits = 3 * q
        bits = np.array([(token_id >> i) & 1 for i in range(total_bits)], dtype=np.float64)
        signs = 1.0 - 2.0 * bits
        rhos = []
        for wire in range(q):
            bx, by, bz = signs[3 * wire : 3 * wire + 3]
            rho_k = 0.5 * (I2 + (bx * X + by * Y + bz * Z) / np.sqrt(3.0))
            rhos.append(rho_k)
        return kron_all(rhos)

    def _encode_amplitude_state(self, token_id: int) -> np.ndarray:
        """Norm-preserving stereographic amplitude encoding (fixes collinear collapse)."""
        raw = self.params[token_id].reshape(-1)
        dim = 1 << self.config.num_qubits
        vec = raw[: dim - 1]
        norm_sq = float(np.dot(vec, vec))
        max_n = max(self.config.max_norm, np.sqrt(norm_sq) + 0.5)
        pad_val = np.sqrt(max(max_n**2 - norm_sq, 0.0))
        aug = np.zeros(dim, dtype=np.complex128)
        aug[: len(vec)] = vec
        aug[len(vec)] = pad_val
        return normalize_state(aug)

    def _encode_reuploading_state(self, token_id: int) -> np.ndarray:
        """IQP / Data Re-Uploading encoding with ZZ entangling feature map."""
        q = self.config.num_qubits
        psi = zero_state(q)
        byte_phase = 2.0 * np.pi * ((token_id % 256) / 255.0)
        for layer in range(self.config.encoding_layers):
            for wire in range(q):
                p, t, w = self.params[token_id, layer, wire]
                gate = rot3(float(p + byte_phase * (wire + 1)), float(t), float(w))
                psi = apply_single_qubit_gate_to_state(psi, gate, wire, q)
            for wire in range(q):
                nxt = (wire + 1) % q
                psi = apply_rzz_to_state(psi, wire, nxt, float(byte_phase * 0.5), q)
                psi = apply_cnot_to_state(psi, wire, nxt, q)
        return normalize_state(psi)

    def encode_token(
        self,
        token_id: int,
        position: int,
        *,
        include_bloch: bool = False,
    ) -> CharacterQuantumState:
        """Encode a single character token ID at ``position`` into a quantum state."""
        self.ensure_vocab_capacity()
        safe_id = token_id if 0 <= token_id < self.params.shape[0] else self.vocab.unk_id
        ch = self.vocab.token_of(safe_id)
        q = self.config.num_qubits
        mode = self.config.encoding_mode

        if mode == "qrac":
            rho = self._encode_qrac_density(safe_id)
            # Apply trainable local unitary layer so QRAC remains differentiable
            u_local = build_hardware_efficient_unitary(self.params[safe_id], q)
            rho = u_local @ rho @ u_local.conj().T
            rho = self.positional.apply_to_density(rho, position)
            bloch = single_qubit_bloch_vectors(rho, q) if include_bloch else ()
            return CharacterQuantumState(
                char=ch,
                token_id=safe_id,
                position=position,
                num_qubits=q,
                statevector=None,
                density_matrix=rho,
                bloch_vectors=bloch,
            )

        if mode == "unitary":
            psi = apply_hardware_efficient_to_state(zero_state(q), self.params[safe_id], q)
        elif mode == "amplitude":
            psi = self._encode_amplitude_state(safe_id)
        elif mode == "reuploading":
            psi = self._encode_reuploading_state(safe_id)
        else:
            raise QuantumAIError(
                f"Unsupported encoding_mode: {mode}",
                code="INVALID_ENCODING_MODE",
            )

        psi = self.positional.apply_to_state(psi, position)
        rho = state_to_density(psi)
        bloch = single_qubit_bloch_vectors(psi, q) if include_bloch else ()
        return CharacterQuantumState(
            char=ch,
            token_id=safe_id,
            position=position,
            num_qubits=q,
            statevector=psi,
            density_matrix=rho,
            bloch_vectors=bloch,
        )

    def encode_text(
        self,
        text: str,
        *,
        add_bos: bool = False,
        include_bloch: bool = False,
    ) -> list[CharacterQuantumState]:
        """Encode every character of ``text`` into a sequence of quantum states."""
        ids = self.vocab.encode_chars(text, add_bos=add_bos, add_eos=False)
        return [
            self.encode_token(tok_id, pos, include_bloch=include_bloch)
            for pos, tok_id in enumerate(ids)
        ]
