"""Conditional quantum-state learning and whole-register sequence readout.

The trainable parameter is an MPS |W> on input and output registers. A query
|x> selects an output state proportional to (<x| tensor I)|W>. Measuring that
fixed state produces a complete bit register; there is no token predictor or
feedback from generated symbols into the learned evolution.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..errors import ValidationError, _as_tuple
from ..ir.core import integer
from ..qml._archive import atomic_write, checked_npz
from ..sim._mps import _move_center, mps_inner_product, mps_log_inner_product
from ..sim._mps_sampling import _CanonicalMPSSampler, _numpy_samples
from ._state_workspace import (
    budget_bytes,
    coherent_sum,
    require_bytes,
    state_bytes,
    state_factorization,
)
from .native_quantumai import NativeQuantumAIConfig, NativeQuantumStateAI, QuantumWeightState

if TYPE_CHECKING:
    from ..sim.tensor_train import TensorTrainState


@dataclass(frozen=True, slots=True)
class QuantumSequenceConfig:
    """Independent input/output widths; optional bond truncation and memory policy."""

    input: NativeQuantumAIConfig
    output_qubits: int | None = None

    def __post_init__(self):
        if self.output_qubits is not None:
            object.__setattr__(
                self, "output_qubits", integer(self.output_qubits, "output_qubits", 1)
            )


@dataclass(frozen=True, slots=True)
class QuantumSequenceOutput:
    """Conditional state and success probability of the input projection."""

    sites: list[np.ndarray]
    log_success_probability: float
    _budget: int | None = field(default=None, repr=False, compare=False)

    _symbol_width: int = field(default=1, repr=False)
    _control_width: int = field(default=0, repr=False)
    memory_qubits: int = 0

    @property
    def output_wires(self) -> tuple[int, ...]:
        """Ordered answer bits, excluding retained controls and terminal memory."""
        stride = self._symbol_width + self._control_width
        return tuple(
            i
            for i in range(len(self.sites) - self.memory_qubits)
            if i % stride < self._symbol_width
        )

    def reduced_density(
        self, wires: Sequence[int], *, max_memory_mb: float | None = None
    ) -> np.ndarray:
        """Trace out unselected sites, with the first requested wire most significant."""
        budget = budget_bytes(max_memory_mb)
        if self._budget is not None:
            budget = min(budget, self._budget)
        if isinstance(wires, (set, frozenset)):
            raise ValidationError("Provide an ordered sequence of wires.")
        selection = tuple(
            integer(i, "wire", 0)
            for i in _as_tuple(wires, "wires", max_items=budget.bit_length() // 2)
        )
        keep = set(selection)
        if not keep or len(keep) != len(selection) or max(keep) >= len(self.sites):
            raise ValidationError("Select distinct, nonempty wires within the output register.")
        resident = state_bytes(self.sites)
        dim = 1 << len(keep)
        require_bytes(resident + 64 * dim**2, budget, "Joint density")
        env = np.ones((1, 1, 1, 1), dtype=np.complex128)
        for i, site in enumerate(self.sites):
            if site.ndim != 3 or site.shape[:2] != (env.shape[-1], 2) or not site.shape[2]:
                raise ValidationError("Invalid MPS bond or physical dimension.")
            size, _, left, _ = env.shape
            right = site.shape[2]
            width = 2 * size if i in keep else size
            require_bytes(
                resident
                + env.nbytes
                + 16 * ((width * right) ** 2 + size**2 * right * (left + right) + 2 * left * right),
                budget,
                "Joint density",
            )
            a, b = site[:, 0], site[:, 1]
            if i in keep:
                # Retain both bra and ket indices of this wire, including coherence.
                nxt = np.empty((width, width, right, right), dtype=np.complex128)
                for ket, op in enumerate((a, b)):
                    half = op.T @ env
                    nxt[ket::2, 0::2] = half @ a.conj()
                    nxt[ket::2, 1::2] = half @ b.conj()
                    del half
                env = nxt
                del nxt
            else:
                traced = a.T @ env @ a.conj()
                traced += b.T @ env @ b.conj()
                env = traced
                del traced
        if env.shape[-1] != 1:
            raise ValidationError("The output MPS must have an open right boundary.")
        rho = env[:, :, 0, 0]
        if selection != tuple(sorted(keep)):
            ordered = np.arange(dim)
            indices = np.zeros_like(ordered)
            for wire in sorted(keep):
                indices = 2 * indices + ((ordered >> (len(keep) - 1 - selection.index(wire))) & 1)
            rho = rho[np.ix_(indices, indices)]
        mass = np.trace(rho).real
        if not math.isfinite(mass) or mass <= 0:
            raise ValidationError("Output state must have positive finite norm.")
        return (rho + rho.conj().T) / (2 * mass)

    @property
    def success_probability(self) -> float:
        return math.exp(self.log_success_probability)

    def to_mps(self, *, max_memory_mb=None) -> TensorTrainState:
        """Copy the full conditional purification, including retained memory and controls."""
        from ..sim.tensor_train import TensorTrainState

        budget = budget_bytes(max_memory_mb)
        if self._budget is not None:
            budget = min(budget, self._budget)
        require_bytes(2 * state_bytes(self.sites), budget, "Tensor train")
        return TensorTrainState([site.copy() for site in self.sites])

    def _measure(self, shots, seed, *, backend="auto", workers=0, decoded_bytes=0):
        count = len(self.sites) - self.memory_qubits
        budget = budget_bytes(None) if self._budget is None else self._budget
        sampler = _CanonicalMPSSampler(
            self.sites[:count],
            budget - state_bytes(self.sites) - decoded_bytes,
            backend=backend,
            workers=workers,
        )
        return sampler.batches(shots, np.random.default_rng(seed))


@dataclass(frozen=True, slots=True)
class QuantumSequenceTrainReport:
    epochs: int
    loss_history: tuple[float, ...]
    mean_fidelity_history: tuple[float, ...]
    num_qubits: int
    max_bond_dim: int
    weight_norm_error: float


def _required_width(text: str) -> int:
    if not isinstance(text, str):
        raise ValidationError("Sequence targets must be text.")
    return 9 * len(text.encode("utf-8")) + 1


def _text_bits(text: str, width: int) -> list[int]:
    # Frame each byte with 1 and terminate with 0, then pad. No response table.
    if not isinstance(text, str):
        raise ValidationError("Sequence targets must be text.")
    encoded = text.encode("utf-8")
    if 9 * len(encoded) + 1 > width:
        raise ValidationError("Target text does not fit the selected output register.")
    bits: list[int] = []
    for byte in encoded:
        bits.append(1)
        bits.extend((byte >> i) & 1 for i in range(7, -1, -1))
    bits.extend([0] * (width - len(bits)))
    return bits


def _decode_bits(bits: Sequence[int]) -> str:
    out = bytearray()
    for start in range(0, len(bits), 9):
        if not bits[start]:
            if any(bits[start:]):
                raise ValidationError("Measured output has nonzero padding.")
            try:
                return out.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValidationError("Measured output is not valid UTF-8.") from exc
        if start + 9 > len(bits):
            break
        byte = 0
        for b in bits[start + 1 : start + 9]:
            byte = (byte << 1) | b
        out.append(byte)
    raise ValidationError("Measured output has no complete termination frame.")


def _basis_state(bits: Sequence[int]) -> list[np.ndarray]:
    kets = np.eye(2, dtype=np.complex128).reshape(2, 1, 2, 1)
    return [kets[b].copy() for b in bits]


def _project_input(
    joint: list[np.ndarray], query: list[np.ndarray]
) -> tuple[list[np.ndarray], float]:
    """Contract <query| into a joint state, retaining logarithmic success mass."""
    env = np.ones((1, 1), dtype=np.complex128)
    log_scale = 0.0
    for q, w in zip(query, joint[: len(query)], strict=True):
        ql, _, qr = q.shape
        wl, _, wr = w.shape
        tmp = (env.T @ q.conj().reshape(ql, 2 * qr)).reshape(wl * 2, qr)
        env = tmp.T @ w.reshape(wl * 2, wr)
        peak = float(max(np.max(np.abs(env.real)), np.max(np.abs(env.imag))))
        if not math.isfinite(peak):
            raise ValidationError("Non-finite conditional quantum amplitude.")
        if peak == 0:
            return [], -math.inf
        if peak < 1e-100 or peak > 1e100:
            env /= peak
            log_scale += math.log(peak)
    output = list(joint[len(query) :])
    first = output[0]
    output[0] = (env @ first.reshape(first.shape[0], -1)).reshape(1, 2, first.shape[2])
    # Right-canonicalize once to compute the norm and enable exact Born sampling.
    _move_center(output, len(output) - 1, 0)
    norm = float(np.linalg.norm(output[0]))
    if norm == 0 or not math.isfinite(norm):
        return [], -math.inf
    output[0] = output[0] / norm
    return output, min(0.0, 2 * (log_scale + math.log(norm)))


def _sample_register(sites: list[np.ndarray], rng: np.random.Generator) -> list[int]:
    """Sample the joint Born distribution of an already right-canonical MPS."""
    return _numpy_samples(sites, rng.random((1, len(sites))))[0].tolist()


class QuantumStateSequenceAI:
    """Train a normalized joint quantum state, then read an entire output register."""

    def __init__(self, config: QuantumSequenceConfig):
        self.config = config
        self._encoder = NativeQuantumStateAI(self.config.input)
        self._budget = self._encoder._budget
        self._sites: list[np.ndarray] = []
        self._output_qubits = self.config.output_qubits or 1

    @property
    def output_qubits(self) -> int:
        """Resolved output width, including the termination bit."""
        return self._output_qubits

    @property
    def num_qubits(self) -> int:
        return self.config.input.num_qubits + self._output_qubits

    @property
    def weight_state(self) -> QuantumWeightState:
        if not self._sites:
            raise ValidationError("Train the joint quantum state first.")
        # Return detached tensors so callers cannot corrupt the learned state.
        require_bytes(2 * state_bytes(self._sites), self._budget, "Weight inspection")
        return QuantumWeightState("joint", [s.copy() for s in self._sites])

    def _encode(self, query):
        # Account for the model's resident joint register during input encoding.
        self._encoder._cached_bytes = state_bytes(self._sites)
        try:
            return self._encoder.encode_input(query)
        finally:
            self._encoder._cached_bytes = 0

    @state_factorization
    def _project(self, query):
        resident = state_bytes(self._sites) + state_bytes(query)
        max_tensor = max(s.nbytes for s in self._sites + query)
        require_bytes(3 * resident + 32 * max_tensor, self._budget, "Conditional readout")
        return _project_input(self._sites, query)

    def condition(self, query) -> QuantumSequenceOutput:
        """Return a detached conditional MPS and log projection success mass."""
        if not self._sites:
            raise ValidationError("Train the joint quantum state first.")
        output, log_mass = self._project(self._encode(query))
        if not output:
            raise ValidationError("Input has zero support in the learned joint quantum state.")
        return QuantumSequenceOutput(
            [s.copy() for s in output], log_mass, self._budget - state_bytes(self._sites)
        )

    def output_state(self, query) -> list[np.ndarray]:
        """Return a detached, normalized conditional output MPS."""
        return self.condition(query).sites

    def generate(self, query, *, seed: int | None = None) -> str:
        """Measure the fixed conditional state and decode one whole UTF-8 sequence."""
        return self.sample(query, shots=1, seed=seed)[0]

    def sample(self, query, *, shots, seed=None, backend="auto", workers=0) -> list[str]:
        """Measure independent whole-register answers from one conditional state."""
        shots = integer(shots, "shots", 1)
        decoded = shots * (128 + 4 * (self.output_qubits // 9))
        output = self.condition(query)
        return [
            _decode_bits(row.tolist())
            for batch in output._measure(
                shots, seed, backend=backend, workers=workers, decoded_bytes=decoded
            )
            for row in batch
        ]

    @state_factorization
    def train_step(self, query, target: str, *, learning_rate: float) -> float:
        """Minimize conditional infidelity using a projected state-space tangent.

        Let v = normalize((<x| tensor I)W), a = <y|v>. The direction
        |x> tensor (a|y> - |a|²|v>) is a positive multiple of the
        conditional-fidelity gradient. A normalized residual and retraction
        avoid singular steps when the projection probability is very small.
        At zero overlap a target injection supplies a nonzero direction.
        """
        required = _required_width(target)
        if required <= self._output_qubits or self.config.output_qubits is not None:
            return self._update(query, target, learning_rate)
        require_bytes(
            state_bytes(self._sites) + 768 * required, self._budget, "Output register growth"
        )
        previous, width = self._sites, self._output_qubits
        try:
            if previous:
                self._sites = previous + _basis_state([0] * (required - width))
            self._output_qubits = required
            return self._update(query, target, learning_rate)
        except Exception:
            self._sites, self._output_qubits = previous, width
            raise

    def _update(self, query, target, learning_rate):
        if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1:
            raise ValidationError("learning_rate must be in (0, 1].")
        require_bytes(
            state_bytes(self._sites) + self._output_qubits * 384,
            self._budget,
            "Output register encoding",
        )
        y = _basis_state(_text_bits(target, self._output_qubits))
        x = self._encode(query)
        target_state = x + y
        resident = state_bytes(self._sites) + state_bytes(target_state)
        require_bytes(2 * resident, self._budget, "Joint state training")
        if not self._sites:
            self._sites = target_state
            return 0.0
        projected, log_mass = self._project(x)
        cfg = self.config.input
        if projected:
            phase, log_a = mps_log_inner_product(y, projected)
            magnitude = min(1.0, math.exp(log_a))
            fidelity = magnitude * magnitude
            if fidelity >= 1.0 - 1e-12:
                return 1.0 - fidelity
            if magnitude > 1e-12:
                resident += state_bytes(projected)
                residual = coherent_sum(
                    y,
                    projected,
                    phase,
                    -magnitude,
                    max_bond=cfg.max_bond_dim,
                    tolerance=cfg.svd_tolerance,
                    budget=self._budget,
                    resident=resident,
                )
                direction = x + residual
            else:
                direction = target_state
        else:
            fidelity = 0.0
            direction = target_state
        # Retraction onto the normalized quantum-state manifold. No classical
        # dense weights, token probabilities, embeddings or lookup table.
        # Match the update to the norm of the current conditional amplitude,
        # so a weakly supported query cannot overshoot its output manifold.
        # Use a target injection when support is effectively zero.
        scale = max(1e-6, math.exp(0.5 * log_mass)) if projected else 1.0
        self._sites = coherent_sum(
            self._sites,
            direction,
            1.0,
            learning_rate * scale * math.sqrt(1.0 - fidelity),
            max_bond=cfg.max_bond_dim,
            tolerance=cfg.svd_tolerance,
            budget=self._budget,
            resident=resident + state_bytes(direction),
        )
        return 1.0 - fidelity

    def fidelity(self, query, target: str) -> float:
        """Conditional probability of observing the exact framed target."""
        if not self._sites:
            raise ValidationError("Train the joint quantum state first.")
        if self.config.output_qubits is None and _required_width(target) > self._output_qubits:
            return 0.0
        require_bytes(
            state_bytes(self._sites) + self._output_qubits * 384,
            self._budget,
            "Target register encoding",
        )
        y = _basis_state(_text_bits(target, self._output_qubits))
        projected, _ = self._project(self._encode(query))
        if not projected:
            return 0.0
        _, log_a = mps_log_inner_product(y, projected)
        return math.exp(2 * min(0.0, log_a))

    def fit(
        self,
        inputs: Sequence,
        targets: Sequence[str],
        *,
        epochs: int,
        learning_rate: float,
        seed: int | None = None,
    ) -> QuantumSequenceTrainReport:
        integer(epochs, "epochs", 1)
        if len(inputs) == 0 or len(inputs) != len(targets):
            raise ValidationError("inputs and targets must be nonempty with equal length.")
        width = max(map(_required_width, targets))
        if self.config.output_qubits is not None and width > self._output_qubits:
            raise ValidationError("Target text does not fit the selected output register.")
        if width > self._output_qubits:
            require_bytes(
                state_bytes(self._sites) + 768 * width, self._budget, "Output register growth"
            )
        rng = np.random.default_rng(seed)
        losses: list[float] = []
        for _ in range(epochs):
            loss = math.fsum(
                self.train_step(inputs[i], targets[i], learning_rate=learning_rate)
                for i in rng.permutation(len(inputs))
            ) / len(inputs)
            losses.append(loss)
        peak_bond = max(max(s.shape[0], s.shape[2]) for s in self._sites)
        norm = mps_inner_product(self._sites, self._sites).real
        return QuantumSequenceTrainReport(
            epochs,
            tuple(losses),
            tuple(1.0 - loss for loss in losses),
            self.num_qubits,
            peak_bond,
            abs(norm - 1.0),
        )

    def save_quantum_weights(self, path: str | Path) -> Path:
        """Serialize only the normalized joint-state tensors and configuration."""
        if not self._sites:
            raise ValidationError("Train the joint quantum state first.")
        target = Path(path)
        if target.suffix != ".npz":
            target = Path(str(target) + ".npz")
        meta = {
            "format": 1,
            "encoding": "angular",
            "config": asdict(self.config),
            "width": self._output_qubits,
        }
        arrays = {f"s{i}": s for i, s in enumerate(self._sites)}
        return atomic_write(
            target, lambda stream: np.savez(stream, __meta__=np.array(json.dumps(meta)), **arrays)
        )

    @classmethod
    def load_quantum_weights(
        cls,
        path: str | Path,
        *,
        max_memory_mb: float | None = None,
        factorization_device: str | None = None,
    ) -> QuantumStateSequenceAI:
        """Load a pickle-free joint quantum-state checkpoint within the memory budget."""
        limit = budget_bytes(max_memory_mb)
        with checked_npz(path, limit) as (data, stored):
            archive_bytes = stored + 256 * len(data.files)
            require_bytes(archive_bytes, limit, "Joint checkpoint")
            meta = json.loads(str(data["__meta__"].item()))
            if meta.get("format") != 1:
                raise ValidationError("Unsupported joint quantum checkpoint format.")
            if meta.get("encoding") != "angular":
                raise ValidationError(
                    "Incompatible input encoding. Retrain the sequence model with angular inputs."
                )
            cfg = meta["config"]
            if factorization_device is not None:
                cfg["input"]["factorization_device"] = factorization_device
            if max_memory_mb is not None:
                cfg["input"]["max_memory_mb"] = max_memory_mb
            model = cls(
                QuantumSequenceConfig(NativeQuantumAIConfig(**cfg["input"]), cfg["output_qubits"])
            )
            width = integer(meta.get("width", cfg["output_qubits"]), "output_qubits", 1)
            if model.config.output_qubits is not None and model.output_qubits != width:
                raise ValidationError("Inconsistent checkpoint output width.")
            model._output_qubits = width
            if len(data.files) != model.num_qubits + 1:
                raise ValidationError("Checkpoint site count disagrees with register width.")
            require_bytes(
                max(archive_bytes, model.num_qubits * 288), model._budget, "Joint checkpoint"
            )
            previous = 1
            for i in range(model.num_qubits):
                site = np.asarray(data[f"s{i}"], dtype=np.complex128)
                if (
                    site.ndim != 3
                    or site.shape[:2] != (previous, 2)
                    or site.shape[2] < 1
                    or not np.isfinite(site).all()
                ):
                    raise ValidationError("Invalid joint checkpoint MPS tensor.")
                previous = site.shape[2]
                model._sites.append(site)
            require_bytes(state_bytes(model._sites), model._budget, "Joint checkpoint")
        norm = mps_inner_product(model._sites, model._sites)
        if previous != 1 or not np.isclose(norm, 1.0, rtol=0, atol=1e-8):
            raise ValidationError("Joint checkpoint is not a normalized open-boundary MPS.")
        return model
