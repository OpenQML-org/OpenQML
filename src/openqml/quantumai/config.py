"""Configuration dataclasses for OpenQML Pure-Quantum Intelligence (HQ-QID)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..errors import ValidationError


class QuantumAIError(ValidationError, ValueError):
    """Raised when a pure-quantum AI operation encounters invalid quantum state or config."""


@dataclass
class CharacterQuantumState:
    """Single character encoded as a pure quantum statevector + Bloch coordinates."""

    char: str
    token_id: int
    position: int
    num_qubits: int
    statevector: np.ndarray | None = None
    density_matrix: np.ndarray | None = None
    bloch_vectors: object = ()


@dataclass
class QuantumEncodingConfig:
    """Configuration for pure-quantum character-to-statevector encoding."""

    num_qubits: int
    encoding_layers: int = field(kw_only=True)
    encoding_mode: str = "unitary"
    positional_mode: str = "qrope"
    rope_base: float | None = None
    max_norm: float = 1.0


@dataclass
class DirectCollapseConfig:
    """Configuration for one-shot quantum interference direct collapse (non-autoregressive)."""

    answer_qubits: int
    slot_qubits: int
    interference_rounds: int
    init_scale: float | None = None
    max_memory_mb: float | None = None


@dataclass
class BornDecoderConfig:
    """Configuration for Born-rule / Tight-Frame POVM measurement collapse decoder."""

    readout_layers: int
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    epsilon: float = 1e-12
    max_memory_mb: float | None = None


@dataclass
class BarrenPlateauReport:
    """Diagnostic report for Dynamical Lie Algebra (DLA) & gradient variance."""

    num_qubits: int
    num_samples: int
    small_angle_grad_variance: float
    uniform_random_grad_variance: float
    variance_gain_ratio: float
    estimated_dla_dimension: int | None
    hilbert_space_dim: int
    trainability_status: str
