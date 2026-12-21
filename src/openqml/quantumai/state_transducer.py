"""A shared quantum state for supervised, variable-length string transformations.

A normalized four-register state has amplitudes W[input, output, left, right].
The memory can evolve by controlled isometries or by postselected Bell
projections. Each path returns a single output MPS.
All positions share W. No output symbol is used as the next input.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize

from ..errors import NumericalError, ValidationError
from ..ir.core import integer
from ..sim._mps import mps_inner_product
from ._channel_backend import PathObjective, resolve_device
from ._state_channel import basis_output, check_channel, coherent_output, polar_channel
from ._state_transfer import frame_block, sequence_loss, split_register
from ._state_workspace import budget_bytes, require_bytes, state_bytes, state_factorization
from .native_quantumai import QuantumWeightState
from .state_sequence import QuantumSequenceOutput, _basis_state, _sample_register


@dataclass(frozen=True, slots=True)
class QuantumTransducerConfig:
    """The virtual bond is a model dimension, independent of sequence length."""

    bond_dim: int
    exchangeable_symbols: str = ""
    symbol_slots: int = 1
    extra_steps: int | None = None
    max_memory_mb: float | None = None
    factorization_device: str = "cpu"
    seed: int | None = None
    trace_preserving: bool = False

    def __post_init__(self):
        for name, minimum in (
            ("bond_dim", 1),
            ("seed", 0),
            ("extra_steps", 0),
            ("symbol_slots", 1),
        ):
            if name in ("extra_steps", "seed") and getattr(self, name) is None:
                continue
            object.__setattr__(self, name, integer(getattr(self, name), name, minimum))
        if type(self.trace_preserving) is not bool:
            raise ValidationError("trace_preserving must be a boolean.")
        _check_text(self.exchangeable_symbols)
        if len(set(self.exchangeable_symbols)) != len(self.exchangeable_symbols):
            raise ValidationError("Exchangeable symbols must be distinct.")
        if self.factorization_device not in ("cpu", "cuda"):
            raise ValidationError("factorization_device must be 'cpu' or 'cuda'.")
        if self.max_memory_mb is not None and (
            not math.isfinite(self.max_memory_mb) or self.max_memory_mb <= 0
        ):
            raise ValidationError("max_memory_mb must be finite and positive.")


@dataclass(frozen=True, slots=True)
class QuantumTransducerTrainReport:
    """Initial and accepted mean negative log probabilities, in nats per sequence."""

    loss_history: tuple[float, ...]
    iterations: int
    converged: bool
    weight_norm_error: float
    extra_steps: int
    backend: str


def _symbols(strings: Sequence[str], existing: tuple[str, ...]) -> tuple[str, ...]:
    # Index zero denotes a separate blank, so even U+0000 is a regular symbol.
    additions = set()
    for text in strings:
        additions.update(text)
    return existing + tuple(sorted(additions.difference(existing)))


def _indices(symbols: tuple[str, ...]) -> dict[str, int]:
    return {c: i for i, c in enumerate(symbols, 1)}


def _width(symbols: tuple[str, ...]) -> int:
    return max(1, len(symbols).bit_length())


def _codes(text: str, mapping: dict[str, int], steps: int) -> list[int]:
    try:
        return [mapping[c] for c in text] + [0] * (steps - len(text))
    except KeyError as exc:
        raise ValidationError(f"Symbol {exc.args[0]!r} is outside the trained alphabet.") from exc


def _check_text(text: str) -> None:
    if not isinstance(text, str):
        raise ValidationError("Expected a Unicode string.")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in text):
        raise ValidationError("Text must contain valid Unicode scalar values.")


def _orbits(shape, config):
    """Canonicalize equality patterns under simultaneous symbol permutations.

    Zero and the nonexchangeable symbols remain fixed. Each bond consists of
    a free index and zero or more base-(alphabet size + 1) label registers.
    Restricted growth strings identify orbits without enumerating permutations.
    """
    count = len(config.exchangeable_symbols)
    if not count:
        return None
    side = count + 1
    slots = config.symbol_slots
    digits = (side,) * slots
    radices = (*shape[:2], config.bond_dim, *digits, config.bond_dim, *digits)
    flat = np.arange(math.prod(shape), dtype=np.intp)
    canonical = np.zeros_like(flat)
    used = np.zeros_like(flat)
    prev = []
    stride = len(flat)
    for i, base in enumerate(radices):
        stride //= base
        digit = flat // stride % base
        if i in (2, 3 + slots):
            canonical *= base
            canonical += digit
            continue
        fresh = (digit > 0) & (digit <= count)
        code = digit.copy()
        for observed, assigned in prev:
            same = fresh & (digit == observed)
            np.copyto(code, assigned, where=same)
            fresh &= ~same
        used += fresh
        np.copyto(code, used, where=fresh)
        prev.append((digit, code))
        canonical *= base
        canonical += code
    _, first, inv, multiplicity = np.unique(
        canonical, return_index=True, return_inverse=True, return_counts=True
    )
    return first, inv.ravel(), np.sqrt(multiplicity)


def _optimize(state, pairs, iterations, tolerance, orbits, joint, channel, cuda_paths):
    """Differentiate exact whole-string log likelihood on the complex unit sphere."""
    history = []
    current = 0.0
    if orbits is None:
        initial = state.ravel()
    else:
        first, inv, scales = orbits
        initial = state.ravel()[first] * scales
        initial /= np.linalg.norm(initial)

    def expand(z):
        if orbits is None:
            return z.reshape(state.shape)
        return (z / scales)[inv].reshape(state.shape)

    def objective(vector):
        nonlocal current
        raw = vector.view(np.complex128)
        norm = float(np.linalg.norm(raw))
        if not math.isfinite(norm) or norm == 0:
            raise NumericalError("Invalid weight-state norm during optimization.")
        unit = raw / norm
        w = expand(unit)
        if channel:
            w, pullback = polar_channel(w)
        g = np.zeros_like(w)
        if cuda_paths is None:
            current = math.fsum(
                sequence_loss(w, x, y, g, joint=joint, channel=channel) for x, y in pairs
            ) / len(pairs)
        else:
            d = w.shape[-1]
            factor = math.sqrt(len(w) * d)
            matrices = w.reshape(-1, d, d) * factor
            current = cuda_paths.evaluate(matrices, g.reshape(-1, d, d)) / len(pairs)
            g *= factor
        if channel:
            g = pullback(g)
        if not history:
            history.append(current)
        # Pull back through normalization, removing the radial component.
        g = g.ravel()
        if orbits is not None:
            g = (np.bincount(inv, weights=g.real) + 1j * np.bincount(inv, weights=g.imag)) / scales
        g -= unit * np.vdot(unit, g).real
        g /= norm * len(pairs)
        return current, g.view(np.float64).ravel()

    result = minimize(
        objective,
        initial.view(np.float64),
        method="L-BFGS-B",
        jac=True,
        callback=lambda _: history.append(current),
        options={"maxiter": iterations, "ftol": tolerance, "gtol": tolerance, "maxcor": 6},
    )
    if not np.isfinite(result.fun) or result.status not in (0, 1):
        raise NumericalError(f"Quantum-state optimization failed: {result.message}")
    trained = expand(result.x.view(np.complex128))
    if channel:
        trained, _ = polar_channel(trained)
    trained = trained / np.linalg.norm(trained)
    return trained, tuple(history), result.nit, result.success


def _sample_batch(sites, rng, size):
    """Contract independent measurement prefixes with the same canonical MPS."""
    draws = rng.random((size, len(sites)))
    bits = np.empty(draws.shape, dtype=np.uint8)
    rows = np.arange(size)
    prefix = np.ones((size, 1), dtype=np.complex128)
    for i, site in enumerate(sites):
        candidates = (prefix @ site.reshape(site.shape[0], -1)).reshape(size, 2, site.shape[2])
        probs = np.sum(np.abs(candidates) ** 2, axis=2)
        total = probs[:, 0] + probs[:, 1]
        if not np.all(np.isfinite(total) & (total > 0)):
            raise NumericalError("Invalid conditional measurement probability.")
        b = (draws[:, i] >= probs[:, 0] / total).astype(np.intp)
        bits[:, i] = b
        prefix = candidates[rows, b] / np.sqrt(probs[rows, b, None])
    return bits


class QuantumStateTransducer:
    """Train a shared quantum state and measure a complete conditional string.

    Inputs and targets are Unicode strings. Each character is a computational
    basis state, with code zero reserved for padding. A chain has one site per
    input character plus the extra positions inferred from training pairs.
    The alphabet and virtual dimension determine local storage, not a maximum
    input length. Repeated fits start from the existing amplitudes.
    """

    def __init__(self, config: QuantumTransducerConfig):
        self.config = config
        self._budget = budget_bytes(self.config.max_memory_mb)
        self._state: np.ndarray | None = None
        side = len(config.exchangeable_symbols) + 1
        if side > 1 and config.symbol_slots > self._budget.bit_length():
            require_bytes(self._budget + 1, self._budget, "Symbol registers")
        self._bond = config.bond_dim * side**config.symbol_slots
        require_bytes(16 * self._bond**2 * side**2, self._budget, "Transfer state")
        self._inputs = self._outputs = tuple(config.exchangeable_symbols)
        self._in_map: dict[str, int] = {}
        self._out_map: dict[str, int] = {}
        self._extra = self.config.extra_steps or 0

    @property
    def input_symbols(self) -> tuple[str, ...]:
        return self._inputs

    @property
    def output_symbols(self) -> tuple[str, ...]:
        return self._outputs

    @property
    def extra_steps(self) -> int:
        return self._extra

    def _trained(self):
        if self._state is None:
            raise ValidationError("Train the transducer first.")
        return self._state

    def _resident(self):
        return (0 if self._state is None else self._state.nbytes) + 256 * (
            len(self._inputs) + len(self._outputs)
        )

    def _install(self, state, inputs, outputs, extra):
        if self.config.trace_preserving:
            check_channel(state)
        self._inputs, self._outputs = inputs, outputs
        self._in_map, self._out_map = _indices(inputs), _indices(outputs)
        self._extra, self._state = extra, state

    @property
    def amplitudes(self) -> np.ndarray:
        """Detached normalized amplitudes in (input, output, left, right) order."""
        w = self._trained()
        require_bytes(self._resident() + w.nbytes, self._budget, "Transfer state inspection")
        return w.copy()

    @property
    @state_factorization
    def weight_state(self) -> QuantumWeightState:
        """The local state as qubits, big-endian within each of the four registers."""
        w = self._trained()
        widths = [max(1, (n - 1).bit_length()) for n in w.shape]
        width = sum(widths)
        require_bytes(self._resident() + 16 * 24 * (1 << width), self._budget, "Transfer state MPS")
        padded = np.pad(w, [(0, (1 << k) - n) for n, k in zip(w.shape, widths, strict=True)])
        sites = []
        factor = split_register(padded.reshape(1, -1, 1), width, sites)
        sites[-1] = sites[-1] * factor.item()
        return QuantumWeightState("transfer", sites[::-1])

    def fit(
        self,
        inputs: Sequence[str],
        targets: Sequence[str],
        *,
        iterations: int,
        tolerance: float = 1e-9,
        joint: bool = False,
        backend: str = "auto",
    ) -> QuantumTransducerTrainReport:
        """Fit whole strings. With joint=True include projection success in the likelihood."""
        if type(joint) is not bool:
            raise ValidationError("joint must be a boolean.")
        iterations = integer(iterations, "iterations", 1)
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("tolerance must be finite and positive.")
        if (
            isinstance(inputs, str)
            or isinstance(targets, str)
            or len(inputs) == 0
            or len(inputs) != len(targets)
        ):
            raise ValidationError("Provide equal, nonempty sequences of input and target strings.")
        extra = self._extra
        chars = 0
        for x, y in zip(inputs, targets, strict=True):
            _check_text(x)
            _check_text(y)
            chars += len(x) + len(y)
            extra = max(extra, len(y) - len(x))
        if self.config.extra_steps is not None and extra != self.config.extra_steps:
            raise ValidationError("A target exceeds the configured extra_steps.")
        require_bytes(
            self._resident() + 256 * (chars + len(inputs)), self._budget, "Symbol encoding"
        )
        source = _symbols(inputs, self._inputs)
        dest = _symbols(targets, self._outputs)
        channel = self.config.trace_preserving

        def length(x, y):
            steps = max(1, len(x) + extra)
            # All suffix outcomes after the first blank sum to one for a
            # complete channel. They have no likelihood or gradient cost.
            return min(steps, len(y) + 1) if channel else steps

        longest = max(length(x, y) for x, y in zip(inputs, targets, strict=True))
        total = sum(length(x, y) for x, y in zip(inputs, targets, strict=True))
        d = self._bond
        shape = (len(source) + 1, len(dest) + 1, d, d)
        # Complex cell and gradient, real L-BFGS work arrays and correction
        # pairs, plus one sequence's forward environments at a time.
        require_bytes(
            self._resident()
            + (16 * 64 + (32 * self.config.symbol_slots if self.config.exchangeable_symbols else 0))
            * math.prod(shape)
            + (128 * (d if joint or channel else d * d) + 1024) * longest
            + 48 * total
            + 512 * (len(source) + len(dest) + len(inputs))
            + 64 * iterations,
            self._budget,
            "Shared-state training",
        )
        in_map, out_map = _indices(source), _indices(dest)
        pairs = []
        for x, y in zip(inputs, targets, strict=True):
            steps = length(x, y)
            pairs.append(
                (
                    np.asarray(_codes(x[:steps], in_map, steps), dtype=np.int64),
                    np.asarray(_codes(y, out_map, steps), dtype=np.int64),
                )
            )
        if self._state is not None and self._state.shape == shape:
            initial = self._state.copy()
        else:
            rng = np.random.default_rng(self.config.seed)
            initial = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            initial /= np.linalg.norm(initial)
            if self._state is not None:
                old = self._state
                initial[: old.shape[0], : old.shape[1]] = old
                initial /= np.linalg.norm(initial)
        if not channel and backend not in ("auto", "cpu"):
            raise ValidationError("CUDA transfer training requires trace_preserving=True.")
        device = resolve_device(backend) if channel else None
        cuda_paths = None
        if device is not None:
            paths = [x * shape[1] + y for x, y in pairs]
            cuda_paths = PathObjective(paths, device, self._budget, d, shape[0] * shape[1])
        trained, losses, nit, converged = _optimize(
            initial,
            pairs,
            iterations,
            tolerance,
            _orbits(shape, self.config),
            joint,
            channel,
            cuda_paths,
        )
        self._install(trained, source, dest, extra)
        return QuantumTransducerTrainReport(
            losses,
            nit,
            bool(converged),
            abs(float(np.linalg.norm(trained)) - 1),
            extra,
            "cuda" if device is not None else "cpu",
        )

    def _encode(self, text):
        self._trained()
        _check_text(text)
        steps = max(1, len(text) + self._extra)
        require_bytes(self._resident() + 32 * steps, self._budget, "Input basis register")
        return _codes(text, self._in_map, steps)

    def encode_input(self, text: str) -> list[np.ndarray]:
        """Materialize the input basis register as an MPS, including blank sites."""
        codes = self._encode(text)
        k = _width(self._inputs)
        require_bytes(self._resident() + 384 * k * len(codes), self._budget, "Input basis MPS")
        return _basis_state([(c >> j) & 1 for c in codes for j in reversed(range(k))])

    def transfer_instrument(self, symbol: str | None, *, first: bool) -> np.ndarray:
        """Kraus operators for blank and output symbols, plus failure for projections.

        Use None for a padded input. The trace-preserving model uses the same
        instrument at every position, including the first.
        """
        state = self._trained()
        if type(first) is not bool:
            raise ValidationError("first must be a boolean.")
        if symbol is not None and (not isinstance(symbol, str) or symbol not in self._in_map):
            raise ValidationError("Provide one trained input symbol or None for padding.")
        cell = state[0 if symbol is None else self._in_map[symbol]]
        d = self._bond
        require_bytes(
            self._resident() + 16 * (len(cell) + 12) * d**2, self._budget, "Transfer instrument"
        )
        if self.config.trace_preserving:
            return cell.swapaxes(1, 2) * math.sqrt(len(state) * d)
        ops = np.empty((len(cell) + 1, d, d), dtype=np.complex128)
        np.divide(cell.swapaxes(1, 2), 1 if first else math.sqrt(d), out=ops[:-1])
        residual = np.eye(d, dtype=np.complex128)
        for op in ops[:-1]:
            residual -= op.conj().T @ op
        values, vectors = np.linalg.eigh(residual)
        if values[0] < -1e-10:
            raise NumericalError("Transfer outcomes exceed unit probability.")
        ops[-1] = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.conj().T
        return ops

    def log_fidelity(self, query: str, target: str, *, joint: bool = False) -> float:
        """Log Born probability, optionally including all input and bond projections."""
        if type(joint) is not bool:
            raise ValidationError("joint must be a boolean.")
        codes = self._encode(query)
        _check_text(target)
        if len(target) > len(codes) or any(c not in self._out_map for c in target):
            return -math.inf
        w = self._trained()
        if self.config.trace_preserving:
            steps = min(len(codes), len(target) + 1)
            require_bytes(
                self._resident() + 64 * len(codes) + 128 * self._bond**2,
                self._budget,
                "Channel probability",
            )
            return -sequence_loss(
                w, codes[:steps], _codes(target, self._out_map, steps), channel=True
            )
        require_bytes(
            self._resident() + 64 * len(codes) + 12 * w[0].nbytes, self._budget, "Transfer fidelity"
        )
        return -sequence_loss(w, codes, _codes(target, self._out_map, len(codes)), joint=joint)

    def fidelity(self, query: str, target: str, *, joint: bool = False) -> float:
        return math.exp(self.log_fidelity(query, target, joint=joint))

    def _readout_budget(self, steps: int, input_rank: int, resident: int):
        # During binary factorization each QR site uses no more entries
        # than its parent block. The extra flag enforces blank suffixes.
        w = self._trained()
        width = _width(self._outputs)
        bond = 2 * self._bond * input_rank
        block_bytes = 16 * bond**2 * (1 << width)
        require_bytes(
            self._resident()
            + resident
            + 64 * steps
            + 24 * block_bytes
            + steps * width * (block_bytes + 320)
            + 4 * w[0].nbytes,
            self._budget,
            "Conditional transfer register",
        )

    @state_factorization
    def _contract(self, blocks, steps: int) -> QuantumSequenceOutput:
        """Sweep from the right boundary, rescaling each residual before continuing."""
        width = _width(self._outputs)
        output = []
        carry = np.ones((1, 1), dtype=np.complex128)
        # Each internal projection onto a normalized Bell pair contributes
        # 1/sqrt(bond_dim) to the amplitude. Open boundary vectors have norm 1.
        log_mass = -(steps - 1) * math.log(self._bond)
        for pos in reversed(range(steps)):
            cell = blocks(pos)
            if pos == 0:
                cell = cell[:1]
            if pos == steps - 1:
                cell = cell[:, :, :1]
            block = frame_block(cell, pos == 0, pos == steps - 1)
            carry = split_register(block @ carry, width, output)
            scale = float(np.linalg.norm(carry))
            if not math.isfinite(scale) or scale == 0:
                raise ValidationError("Input has zero or non-finite projection support.")
            log_mass += 2 * math.log(scale)
            carry /= scale
        output[-1] = output[-1] * carry.item()
        output.reverse()
        return QuantumSequenceOutput(output, min(0.0, log_mass), self._budget - self._resident())

    @state_factorization
    def _channel_output(self, inputs, steps, rank, *, coherent):
        w = self._trained()
        width = _width(self._outputs)
        controls = _width(self._inputs) if coherent else 0
        memory = (self._bond - 1).bit_length()
        local = width + controls
        block = 16 * (rank * self._bond) ** 2 * (1 << local)
        resident = state_bytes(inputs) if coherent else 32 * steps
        cached = 0 if coherent else min(steps, len(w))
        require_bytes(
            self._resident()
            + resident
            + 24 * block
            + ((steps + cached) * local + memory) * (block + 384),
            self._budget,
            "Channel output",
        )
        if coherent:
            sites = coherent_output(w, inputs, controls, width)
        else:
            sites = basis_output(w, inputs, width)
        return QuantumSequenceOutput(
            sites,
            0.0,
            self._budget - self._resident(),
            _symbol_width=width,
            _control_width=controls,
            memory_qubits=memory,
        )

    def condition(self, query: str) -> QuantumSequenceOutput:
        """Prepare the output register and any retained memory as one MPS."""
        codes = self._encode(query)
        w = self._trained()
        if self.config.trace_preserving:
            return self._channel_output(codes, len(codes), 1, coherent=False)
        self._readout_budget(len(codes), 1, 0)
        return self._contract(lambda pos: w[codes[pos]].transpose(1, 0, 2), len(codes))

    def condition_state(self, sites: Sequence[np.ndarray]) -> QuantumSequenceOutput:
        """Apply the shared chain to a normalized, possibly entangled input MPS.

        Input uses the same qubit order as encode_input, including any extra
        sites. The channel retains the controls and rejects unassigned codes.
        The projection model removes unassigned codes. Neither measures the input.
        """
        w = self._trained()
        width = _width(self._inputs)
        if not sites or len(sites) % width:
            raise ValidationError("Input MPS must contain complete symbol registers.")
        rank = previous = 1
        for site in sites:
            if (
                not isinstance(site, np.ndarray)
                or site.ndim != 3
                or site.shape[:2] != (previous, 2)
                or site.shape[2] < 1
                or site.dtype.kind not in "fc"
                or not np.isfinite(site).all()
            ):
                raise ValidationError("Invalid input MPS tensor.")
            previous = site.shape[2]
            rank = max(rank, previous)
        if previous != 1:
            raise ValidationError("Input MPS must have open boundaries.")
        steps = len(sites) // width
        if self.config.trace_preserving:
            require_bytes(
                self._resident() + state_bytes(sites) + 128 * rank**2, self._budget, "Channel input"
            )
        else:
            self._readout_budget(steps, rank, state_bytes(sites) + (1 << width) * 128 * rank**2)
        norm = mps_inner_product(sites, sites)
        if not np.isclose(norm, 1, rtol=0, atol=1e-8):
            raise ValidationError("Input MPS must have unit norm.")

        if self.config.trace_preserving:
            return self._channel_output(sites, steps, rank, coherent=True)

        def block_at(pos):
            start = pos * width
            block = np.asarray(sites[start], dtype=np.complex128)
            for j in range(start + 1, start + width):
                nxt = sites[j]
                block = (block @ nxt.reshape(nxt.shape[0], -1)).reshape(
                    block.shape[0], -1, nxt.shape[2]
                )
            # Sum coherent input amplitudes before forming the Born distribution.
            cell = np.tensordot(block[:, : w.shape[0]].conj(), w, axes=(1, 0))
            return cell.transpose(0, 3, 2, 1, 4).reshape(
                block.shape[0] * w.shape[2], w.shape[1], block.shape[2] * w.shape[3]
            )

        return self._contract(block_at, steps)

    def _decode(self, bits):
        width = _width(self._outputs)
        answer = []
        ended = False
        for i in range(0, len(bits), width):
            code = 0
            for bit in bits[i : i + width]:
                code = 2 * code + bit
            if code == 0:
                if self.config.trace_preserving:
                    break
                ended = True
            elif ended or code > len(self._outputs):
                raise NumericalError("Invalid measured symbol in a projected output state.")
            else:
                answer.append(self._outputs[code - 1])
        return "".join(answer)

    def generate(self, query: str, *, seed: int | None = None) -> str:
        """Measure one complete register without feeding back any predicted symbol."""
        return self.sample(query, shots=1, seed=seed)[0]

    def sample(self, query: str, *, shots: int, seed: int | None = None) -> list[str]:
        """Draw independent Born samples from a single conditional state."""
        shots = integer(shots, "shots", 1)
        output = self.condition(query)
        sites = output.sites[: len(output.sites) - output.memory_qubits]
        fixed = (
            self._resident()
            + state_bytes(output.sites)
            + 64 * len(sites)
            + shots * (128 + 4 * len(sites) // _width(self._outputs))
        )
        # Reserve draws, bit strings and temporary row contractions per shot.
        per_shot = 10 * len(sites) + 192 * max(site.shape[2] for site in sites) + 128
        require_bytes(fixed + per_shot, self._budget, "Transfer measurements")
        chunk = min(shots, (self._budget - fixed) // per_shot)
        rng = np.random.default_rng(seed)
        if chunk < 4:
            return [self._decode(_sample_register(sites, rng)) for _ in range(shots)]
        answers = []
        for start in range(0, shots, chunk):
            batch = _sample_batch(sites, rng, min(chunk, shots - start))
            answers.extend(self._decode(row.tolist()) for row in batch)
            del batch
        return answers

    def save_quantum_weights(self, path: str | Path) -> Path:
        """Store the complex state and symbol encodings, without any example pairs."""
        w = self._trained()
        target = Path(path)
        if target.suffix != ".npz":
            target = Path(str(target) + ".npz")
        require_bytes(2 * self._resident() + 4096, self._budget, "Transfer checkpoint")
        meta = {
            "format": "quantum-transfer",
            "config": asdict(self.config),
            "inputs": [ord(c) for c in self._inputs],
            "outputs": [ord(c) for c in self._outputs],
            "extra": self._extra,
        }
        np.savez(target, amplitudes=w, metadata=np.array(json.dumps(meta)))
        return target

    @classmethod
    def load_quantum_weights(
        cls,
        path: str | Path,
        *,
        max_memory_mb: float | None = None,
        factorization_device: str | None = None,
    ) -> QuantumStateTransducer:
        """Load a pickle-free checkpoint, validating dimensions and state norm."""
        with ZipFile(path) as archive:
            if sorted(archive.namelist()) != ["amplitudes.npy", "metadata.npy"]:
                raise ValidationError("Unexpected transfer checkpoint entries.")
            size = sum(info.file_size for info in archive.infolist())
            require_bytes(3 * size, budget_bytes(max_memory_mb), "Transfer checkpoint")
        with np.load(path, allow_pickle=False) as data:
            try:
                meta = json.loads(str(data["metadata"].item()))
                if meta["format"] != "quantum-transfer":
                    raise ValidationError("Unknown transfer checkpoint format.")
                cfg = dict(meta["config"])
                if max_memory_mb is not None:
                    cfg["max_memory_mb"] = max_memory_mb
                if factorization_device is not None:
                    cfg["factorization_device"] = factorization_device
                model = cls(QuantumTransducerConfig(**cfg))
                extra = integer(meta["extra"], "extra_steps", 0)
                if model.config.extra_steps is not None and model.config.extra_steps != extra:
                    raise ValidationError("Inconsistent checkpoint length policy.")
                inputs, outputs = (
                    tuple(chr(integer(c, "code point")) for c in meta[key])
                    for key in ("inputs", "outputs")
                )
                for alphabet in (inputs, outputs):
                    group = tuple(model.config.exchangeable_symbols)
                    if alphabet[: len(group)] != group:
                        raise ValidationError("Checkpoint symbol ordering disagrees with symmetry.")
                    if len(set(alphabet)) != len(alphabet):
                        raise ValidationError("Duplicate symbol in transfer checkpoint.")
                    _check_text("".join(alphabet))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValidationError("Invalid transfer checkpoint metadata.") from exc
            d = model._bond
            shape = (len(inputs) + 1, len(outputs) + 1, d, d)
            require_bytes(
                3 * size
                + 256 * (len(inputs) + len(outputs))
                + (16 + (256 + 32 * model.config.symbol_slots if group else 0)) * math.prod(shape),
                model._budget,
                "Transfer checkpoint",
            )
            if model.config.trace_preserving:
                require_bytes(3 * size + 64 * math.prod(shape), model._budget, "Channel validation")
            state = data["amplitudes"]
            if (
                state.shape != shape
                or state.dtype != np.complex128
                or not np.isfinite(state).all()
                or not np.isclose(np.linalg.norm(state), 1, atol=1e-9, rtol=0)
            ):
                raise ValidationError("Invalid or unnormalized transfer state.")
            orbits = _orbits(shape, model.config)
            if orbits is not None:
                first, inv, _ = orbits
                tied = state.ravel()[first][inv]
                if not np.allclose(
                    state.ravel(), tied, atol=1e-12 if model.config.trace_preserving else 0, rtol=0
                ):
                    raise ValidationError("Inconsistent symbol symmetry in checkpoint.")
            model._install(np.ascontiguousarray(state), inputs, outputs, extra)
            return model
