"""Character and position encodings for quantum states and OpenQML circuits."""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np

from ..ir import Circuit, CircuitBuilder
from .config import CharacterQuantumState, QuantumAIError, QuantumEncodingConfig
from .primitives import (
    _append_ansatz,
    _ring_cnot_pairs,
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


def _index(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise QuantumAIError(f"{name} must be an integer.")
    return int(value)


def _append_amplitudes(builder: CircuitBuilder, values: np.ndarray) -> None:
    """Prepare a real prefix on its low wires with uniformly controlled Y rotations."""
    from ..interop.gate_synthesis import _emit_multiplexed_rot

    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        if arr.size and float(np.max(np.abs(np.imag(arr)))) > 1e-12:
            raise QuantumAIError("Amplitude circuit export requires real-valued amplitudes.")
        arr = np.real(arr)
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    width = (arr.size - 1).bit_length()
    weights = np.pad(arr, (0, (1 << width) - arr.size))
    levels = []
    for _ in range(width):
        even, odd = weights[::2], weights[1::2]
        levels.append(2 * np.arctan2(odd, even))
        weights = np.hypot(even, odd)
    start = builder.num_qubits - width
    ops = []
    for target, angles in enumerate(reversed(levels), start):
        _emit_multiplexed_rot("ry", angles, tuple(range(start, target)), target, ops, tol=0.0)
    builder.extend(ops)


def _append_shift(builder: CircuitBuilder, position: int) -> None:
    """Apply the Fourier shift in bit-reversed frequency order, without SWAPs."""
    n = builder.num_qubits
    shift = position % (1 << n)
    if not shift:
        return
    trailing = (shift & -shift).bit_length() - 1
    n -= trailing
    shift >>= trailing
    for i in range(n):
        builder.h(i)
        for j in range(i + 1, n):
            builder.cp(-math.ldexp(math.pi, i - j), j, i)
    for i in range(n):
        period = 1 << (n - i)
        builder.p(math.tau * ((shift % period) / period), i)
    for i in reversed(range(n)):
        for j in reversed(range(i + 1, n)):
            builder.cp(math.ldexp(math.pi, i - j), j, i)
        builder.h(i)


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
            return np.roll(psi, -_index(position, "position"), axis=-1)
        raise QuantumAIError(f"Unsupported positional mode: {self.mode}")

    def apply_to_density(self, rho: np.ndarray, position: int) -> np.ndarray:
        """Apply positional unitary U_pos @ rho @ U_pos^dag to a density matrix."""
        if self.mode == "none":
            return rho
        if self.mode == "qrope":
            phases = kron_all([rz(float(position * w)).diagonal() for w in self.freqs])
            return phases[:, None] * rho * phases.conj()
        if self.mode == "qft_shift":
            return np.roll(rho, -_index(position, "position"), axis=(-2, -1))
        raise QuantumAIError(f"Unsupported positional mode: {self.mode}")

    def _append_to(self, builder: CircuitBuilder, position: int) -> None:
        if self.mode == "qrope":
            if position:
                for wire, freq in enumerate(self.freqs):
                    builder.rz(float(position * freq), wire)
        elif self.mode == "qft_shift":
            _append_shift(builder, position)
        elif self.mode != "none":
            raise QuantumAIError(f"Unsupported positional mode: {self.mode}")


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
        safe_id = self._safe_id(token_id)
        return build_hardware_efficient_unitary(self.params[safe_id], self.config.num_qubits)

    def _safe_id(self, token_id: int) -> int:
        token_id = _index(token_id, "token_id")
        self.ensure_vocab_capacity()
        return token_id if 0 <= token_id < self.params.shape[0] else self.vocab.unk_id

    def _qrac_angles(self, token_id: int):
        """Each triple of bits selects a pure Bloch vector (±1, ±1, ±1) / √3."""
        for wire in range(self.config.num_qubits):
            x, y, z = (1 - 2 * ((token_id >> (3 * wire + i)) & 1) for i in range(3))
            yield math.acos(z / math.sqrt(3)), math.atan2(y, x)

    def _amplitude_prefix(self, token_id: int) -> np.ndarray:
        """Store only input amplitudes and the norm-balancing coordinate."""
        raw = self.params[token_id].reshape(-1)
        dim = 1 << self.config.num_qubits
        vec = raw[: dim - 1]
        norm_sq = float(np.dot(vec, vec))
        max_n = max(self.config.max_norm, np.sqrt(norm_sq) + 0.5)
        pad_val = np.sqrt(max(max_n**2 - norm_sq, 0.0))
        return normalize_state(np.append(vec, pad_val))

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
            for wire, nxt in _ring_cnot_pairs(q):
                psi = apply_rzz_to_state(psi, wire, nxt, float(byte_phase * 0.5), q)
                psi = apply_cnot_to_state(psi, wire, nxt, q)
        return normalize_state(psi)

    def to_circuit(self, token_id: int, position: int = 0) -> Circuit:
        """Export a snapshot of a token and its position as a gate-only OpenQML circuit."""
        safe_id = self._safe_id(token_id)
        position = _index(position, "position")
        builder = CircuitBuilder(self.config.num_qubits)
        mode = self.config.encoding_mode
        if mode == "amplitude":
            _append_amplitudes(builder, self._amplitude_prefix(safe_id))
        elif mode in ("unitary", "qrac", "reuploading"):
            if mode == "qrac":
                for wire, (theta, phi) in enumerate(self._qrac_angles(safe_id)):
                    builder.ry(theta, wire).p(phi, wire)
            phase = math.tau * ((safe_id % 256) / 255.0) if mode == "reuploading" else None
            _append_ansatz(builder, self.params[safe_id], byte_phase=phase)
        else:
            raise QuantumAIError(f"Unsupported encoding_mode: {mode}")
        self.positional._append_to(builder, position)
        return builder.build()

    def encode_token(
        self,
        token_id: int,
        position: int,
        *,
        include_bloch: bool = False,
    ) -> CharacterQuantumState:
        """Encode a single character token ID at ``position`` into a quantum state."""
        safe_id = self._safe_id(token_id)
        position = _index(position, "position")
        ch = self.vocab.token_of(safe_id)
        q = self.config.num_qubits
        mode = self.config.encoding_mode

        if mode in ("unitary", "qrac"):
            initial = zero_state(q)
            if mode == "qrac":
                initial = kron_all(
                    [
                        np.array([np.cos(t / 2), np.exp(1j * p) * np.sin(t / 2)])
                        for t, p in self._qrac_angles(safe_id)
                    ]
                )
            psi = apply_hardware_efficient_to_state(initial, self.params[safe_id], q)
        elif mode == "amplitude":
            prefix = self._amplitude_prefix(safe_id)
            psi = zero_state(q)
            psi[: prefix.size] = prefix
        elif mode == "reuploading":
            psi = self._encode_reuploading_state(safe_id)
        else:
            raise QuantumAIError(f"Unsupported encoding_mode: {mode}")

        psi = self.positional.apply_to_state(psi, position)
        rho = state_to_density(psi)
        bloch = single_qubit_bloch_vectors(rho, q) if include_bloch else ()
        return CharacterQuantumState(
            char=ch,
            token_id=safe_id,
            position=position,
            num_qubits=q,
            statevector=None if mode == "qrac" else psi,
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
