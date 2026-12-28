"""Character and position encodings for quantum states and OpenQML circuits."""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np

from ..compute.kernel import check_qubit_memory_budget, resolve_memory_budget_bytes
from ..errors import ResourceError
from ..ir import Circuit, CircuitBuilder
from ..ir.core import integer
from ..ir.observables import SparsePauliString
from ..ir.parameters import real
from .config import CharacterQuantumState, QuantumAIError, QuantumEncodingConfig
from .primitives import (
    _append_ansatz,
    build_hardware_efficient_unitary,
    kron_all,
    rz,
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
    """Prepare a complex prefix using multiplexed magnitude and phase rotations."""
    from ..interop.gate_synthesis import _emit_multiplexed_rot

    arr = np.asarray(values).reshape(-1)
    width = (arr.size - 1).bit_length()
    size = 1 << width
    has_phases = np.iscomplexobj(arr) and np.any(arr.imag)
    weights = np.pad(np.abs(arr) if has_phases else arr.real, (0, size - arr.size))
    levels = []
    for _ in range(width):
        even, odd = weights[::2], weights[1::2]
        levels.append(2 * np.arctan2(odd, even))
        weights = np.hypot(even, odd)
    start = builder.num_qubits - width
    ops = []
    for target, angles in enumerate(reversed(levels), start):
        _emit_multiplexed_rot("ry", angles, tuple(range(start, target)), target, ops, tol=0.0)
    if has_phases:
        phases = np.pad(np.angle(arr), (0, size - arr.size))
        for target in range(builder.num_qubits - 1, start - 1, -1):
            left, right = phases[::2], phases[1::2]
            _emit_multiplexed_rot(
                "rz", right - left, tuple(range(start, target)), target, ops, tol=0.0
            )
            phases = (left + right) / 2
        builder.with_global_phase(builder.global_phase + float(phases[0]))
    builder.extend(ops)


def _token_phase(token_id: int) -> float:
    """Reflect all token bits into a phase that is stable as the vocabulary grows."""
    fraction = 0.0
    weight = 0.5
    while token_id:
        fraction += weight * (token_id & 1)
        token_id >>= 1
        weight *= 0.5
    return math.tau * fraction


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

    def __init__(
        self,
        num_qubits: int,
        mode: str = "qrope",
        rope_base: float | None = None,
        *,
        max_memory_mb: float | None = None,
    ) -> None:
        self.num_qubits = num_qubits = integer(num_qubits, "num_qubits", 1)
        self.max_memory_mb = max_memory_mb
        if num_qubits * 32 > resolve_memory_budget_bytes(max_memory_mb):
            raise ResourceError("Positional frequencies exceed max_memory_mb.")
        if mode not in ("none", "qrope", "qft_shift"):
            raise QuantumAIError(f"Unsupported positional mode: {mode}")
        self.mode = mode
        if rope_base is None:
            rope_base = float(num_qubits)
        if not np.isfinite(rope_base) or rope_base <= 0:
            raise QuantumAIError("rope_base must be finite and positive.")
        self.rope_base = rope_base
        self.freqs = rope_base ** (-2.0 * np.arange(num_qubits, dtype=np.float64) / num_qubits)

    def rope_unitary(self, position: int) -> np.ndarray:
        """Abelian diagonal unitary U_RoPE(m) = (x)_k R_Z(m * omega_k)."""
        position = _index(position, "position")
        check_qubit_memory_budget(
            self.num_qubits,
            exponent_scale=2,
            copies=3,
            max_memory_mb=self.max_memory_mb,
            label="Positional unitary",
        )
        return np.diag(self._phases(position))

    def _phases(self, position):
        return kron_all([rz(float(position * w)).diagonal() for w in self.freqs])

    def _validate_array(self, array, *, density):
        arr = np.asarray(array)
        axes = 2 if density else 1
        dim = 1 << self.num_qubits
        if arr.ndim < axes or arr.shape[-axes:] != (dim,) * axes:
            raise QuantumAIError("Positional input dimensions do not match num_qubits.")
        if arr.dtype.kind not in "iufc":
            raise QuantumAIError("Positional inputs must be numeric quantum states.")
        # Include the phase vector and all dense output temporaries.
        itemsize = np.result_type(arr.dtype, np.complex128).itemsize
        if self.mode != "none" and 16 * dim + itemsize * (3 if density else 2) * arr.size > (
            resolve_memory_budget_bytes(self.max_memory_mb)
        ):
            raise ResourceError("Positional encoding exceeds max_memory_mb.")
        return arr

    def apply_to_state(self, psi: np.ndarray, position: int) -> np.ndarray:
        """Apply the positional unitary to states with arbitrary leading batch axes."""
        psi = self._validate_array(psi, density=False)
        position = _index(position, "position")
        if self.mode == "none":
            return psi
        if self.mode == "qrope":
            return psi * self._phases(position)
        if self.mode == "qft_shift":
            return np.roll(psi, -(position % psi.shape[-1]), axis=-1)
        raise QuantumAIError(f"Unsupported positional mode: {self.mode}")

    def apply_to_density(self, rho: np.ndarray, position: int) -> np.ndarray:
        """Apply U_pos @ rho @ U_pos^dag to arbitrary batches of density matrices."""
        rho = self._validate_array(rho, density=True)
        position = _index(position, "position")
        if self.mode == "none":
            return rho
        if self.mode == "qrope":
            phases = self._phases(position)
            return phases[:, None] * rho * phases.conj()
        if self.mode == "qft_shift":
            return np.roll(rho, -(position % rho.shape[-1]), axis=(-2, -1))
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
        seed: int | None = None,
    ) -> None:
        self.vocab = vocab
        self.config = config
        integer(config.num_qubits, "num_qubits", 1)
        integer(config.encoding_layers, "encoding_layers")
        if real(config.max_norm) <= 0:
            raise QuantumAIError("max_norm must be positive.")
        self.rng = np.random.default_rng(seed)
        self.positional = QuantumPositionalEncoder(
            num_qubits=config.num_qubits,
            mode=config.positional_mode,
            rope_base=config.rope_base,
            max_memory_mb=config.max_memory_mb,
        )
        self.params = self._initialize(vocab.size)

    def _initialize(self, count: int) -> np.ndarray:
        layers, width = self.config.encoding_layers, self.config.num_qubits
        if (count * layers * 3 * 8 + 16) * width > resolve_memory_budget_bytes(
            self.config.max_memory_mb
        ):
            raise ResourceError("Character parameter table exceeds max_memory_mb.")
        return self.rng.normal(
            0.0, np.pi / np.sqrt(max(1, layers * width)), size=(count, layers, width, 3)
        )

    def ensure_vocab_capacity(self) -> None:
        """Append new rows without disturbing any existing trainable parameters."""
        extra = self.vocab.size - self.params.shape[0]
        if extra > 0:
            elements = extra * math.prod(self.params.shape[1:])
            output_bytes = (self.params.size + elements) * max(8, self.params.dtype.itemsize)
            if self.params.nbytes + 8 * elements + output_bytes > resolve_memory_budget_bytes(
                self.config.max_memory_mb
            ):
                raise ResourceError("Expanded character parameter table exceeds max_memory_mb.")
            self.params = np.concatenate((self.params, self._initialize(extra)), axis=0)

    def token_unitary(self, token_id: int) -> np.ndarray:
        """Return the exact 2^q x 2^q unitary U_{c} for a character."""
        safe_id = self._safe_id(token_id)
        check_qubit_memory_budget(
            self.config.num_qubits,
            exponent_scale=2,
            copies=3,
            max_memory_mb=self.config.max_memory_mb,
            label="Character unitary",
        )
        return build_hardware_efficient_unitary(
            self.params[safe_id], self.config.num_qubits, max_memory_mb=self.config.max_memory_mb
        )

    def _safe_id(self, token_id: int) -> int:
        token_id = _index(token_id, "token_id")
        self.ensure_vocab_capacity()
        return token_id if 0 <= token_id < self.params.shape[0] else self.vocab.unk_id

    def _qrac_angles(self, token_id: int):
        """Each triple of bits selects a pure Bloch vector (±1, ±1, ±1) / √3."""
        if token_id.bit_length() > 3 * self.config.num_qubits:
            raise QuantumAIError("The token needs more than three QRAC bits per available qubit.")
        for wire in range(self.config.num_qubits):
            x, y, z = (1 - 2 * ((token_id >> (3 * wire + i)) & 1) for i in range(3))
            yield math.acos(z / math.sqrt(3)), math.atan2(y, x)

    def _amplitude_prefix(self, token_id: int) -> np.ndarray:
        """Store only input amplitudes and the norm-balancing coordinate."""
        raw = self.params[token_id].reshape(-1)
        capacity = self.config.num_qubits
        vec = raw[: (1 << capacity) - 1] if capacity <= raw.size.bit_length() else raw
        if vec.dtype.kind not in "iufc" or not np.isfinite(vec).all():
            raise QuantumAIError("Amplitude inputs must be finite real or complex numbers.")
        real_part = np.asarray(vec.real, dtype=np.float64)
        imag_part = np.asarray(vec.imag, dtype=np.float64)
        scale = max(
            float(np.max(np.abs(real_part), initial=0)),
            float(np.max(np.abs(imag_part), initial=0)),
            self.config.max_norm,
            0.5,
        )
        if not math.isfinite(scale):
            raise QuantumAIError("Amplitude input exceeds float64 precision.")
        scaled = real_part / scale
        if np.iscomplexobj(vec):
            scaled = scaled + 1j * (imag_part / scale)
        norm = float(np.linalg.norm(scaled))
        maximum = max(self.config.max_norm / scale, norm + 0.5 / scale)
        ratio = norm / maximum
        return np.append(scaled / maximum, math.sqrt(max(0.0, (1 - ratio) * (1 + ratio))))

    def to_circuit(self, token_id: int, position: int = 0) -> Circuit:
        """Export a snapshot of a token and its position as a gate-only OpenQML circuit."""
        safe_id = self._safe_id(token_id)
        position = _index(position, "position")
        return self._circuit(safe_id, position)

    def _circuit(self, safe_id, position):
        width, layers = self.config.num_qubits, self.config.encoding_layers
        budget = resolve_memory_budget_bytes(self.config.max_memory_mb)
        builder = CircuitBuilder(width)
        mode = self.config.encoding_mode
        positional_gates = width
        if self.config.positional_mode == "qft_shift" and position:
            shifted = position % (1 << width)
            active = width - ((shifted & -shifted).bit_length() - 1) if shifted else 0
            positional_gates = active * (active + 2)
        if mode == "amplitude":
            prefix = self._amplitude_prefix(safe_id)
            encoding_gates = (4 if np.iscomplexobj(prefix) and np.any(prefix.imag) else 2) * (
                (1 << (prefix.size - 1).bit_length()) - 1
            )
            if 512 * (encoding_gates + positional_gates) > budget:
                raise ResourceError("Character amplitude circuit exceeds max_memory_mb.")
            _append_amplitudes(builder, prefix)
        elif mode in ("unitary", "qrac", "reuploading"):
            if 512 * (layers * width * 5 + 2 * width + positional_gates) > budget:
                raise ResourceError("Character encoding circuit exceeds max_memory_mb.")
            if mode == "qrac":
                for wire, (theta, phi) in enumerate(self._qrac_angles(safe_id)):
                    builder.ry(theta, wire).p(phi, wire)
            phase = _token_phase(safe_id) if mode == "reuploading" else None
            _append_ansatz(builder, self.params[safe_id], token_phase=phase)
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
        q = self.config.num_qubits
        state = CharacterQuantumState(
            char=self.vocab.token_of(safe_id),
            token_id=safe_id,
            position=position,
            num_qubits=q,
            circuit=self._circuit(safe_id, position),
            max_memory_mb=self.config.max_memory_mb,
        )
        if include_bloch:
            words = tuple(
                SparsePauliString(q, ((wire, axis),)) for wire in range(q) for axis in "XYZ"
            )
            state.bloch_vectors = tuple(
                map(tuple, np.asarray(state.expectations(words)).reshape(q, 3))
            )
        return state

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
