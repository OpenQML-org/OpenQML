"""Configuration dataclasses for OpenQML Pure-Quantum Intelligence (HQ-QID v12.0)."""

from __future__ import annotations

from dataclasses import dataclass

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
    num_qubits: int = 3
    statevector: np.ndarray | None = None
    density_matrix: np.ndarray | None = None
    bloch_vectors: object = ()


@dataclass
class QuantumEncodingConfig:
    """Configuration for pure-quantum character-to-statevector encoding."""

    num_qubits: int = 3
    encoding_mode: str = "unitary"
    positional_mode: str = "qrope"
    encoding_layers: int = 2
    rope_base: float = 10000.0
    max_norm: float = 1.0


@dataclass
class DirectCollapseConfig:
    """Configuration for one-shot quantum interference direct collapse (non-autoregressive)."""

    answer_qubits: int = 4
    slot_qubits: int = 2
    interference_rounds: int = 3
    init_scale: float = 0.08


@dataclass
class BornDecoderConfig:
    """Configuration for Born-rule / Tight-Frame POVM measurement collapse decoder."""

    readout_layers: int = 2
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    epsilon: float = 1e-12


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
