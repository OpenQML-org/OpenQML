"""Learn an input channel and a joint measurement from paired observations."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy.optimize import minimize

from ..errors import NumericalError, ValidationError
from ..ir.core import integer
from ..qml._archive import atomic_write
from ._channel_backend import PathObjective, resolve_device
from ._channel_data import records
from ._state_channel import _binary_sites, _memory_sites, check_channel, polar_channel
from ._state_workspace import budget_bytes, require_bytes
from .state_sequence import QuantumSequenceOutput
from .state_transducer import _check_text


@dataclass(frozen=True)
class ChannelFitReport:
    """Mean negative log likelihood for the initial and accepted channel states."""

    loss_history: tuple[float, ...]
    samples: int
    iterations: int
    converged: bool
    backend: str
    output_steps: int


def _angles(value, budget):
    if isinstance(value, str):
        _check_text(value)
        if not value:
            raise ValidationError("Provide a nonempty input.")
        data = value.encode("utf-8")
        require_bytes(80 * len(data), budget, "Text rotations")
        bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        return np.pi * bits
    x = np.asarray(value)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValidationError("Expected text or a finite nonempty real vector.")
    require_bytes(24 * x.size, budget, "Numeric rotations")
    return 2 * np.arctan(x.astype(np.float64))


def _phases(angles, d):
    """Diagonal phase rotations controlled by input basis bits or numeric angles."""
    return np.exp(1j * angles[:, None] * np.arange(d))


def _polar(raw):
    enc, back_in = polar_channel(raw[None, :1])
    out, back_out = polar_channel(raw[None, 1:])
    states = np.concatenate((enc[0], out[0]))

    def pullback(gradient):
        return np.concatenate((back_in(gradient[None, :1])[0], back_out(gradient[None, 1:])[0]))

    return states, pullback


def _objective(raw, batches):
    """Accumulate the full gradient before differentiating both isometries."""
    states, pullback = _polar(raw)
    factor = math.sqrt(raw.shape[-1])
    g = np.zeros_like(states)
    loss = 0.0
    for phases, contraction in batches:
        ops = np.concatenate((states[:1] * phases[:, None, :], states[1:])) * factor
        gradient = np.zeros_like(ops)
        loss += contraction.evaluate(ops, gradient)
        g[0] += np.einsum("ijk,ik->jk", gradient[: len(phases)], phases.conj())
        g[1:] += gradient[len(phases) :]
        del ops, gradient, phases, contraction
    return loss, pullback(g * factor)


class _TrainingData:
    """Infer one measurement alphabet and duration across all batches."""

    def __init__(self, model, pairs, batch_size):
        self.sequence = model.task == "sequence"
        self.kind = model._input_kind
        self.steps = model.output_steps
        self.pairs = pairs
        self.batch_size = batch_size
        self.available = model._budget - (0 if model._weights is None else model._weights.nbytes)
        self.samples = 0
        self.digest = None
        labels = set()
        for block in self._blocks():
            self.samples += len(block)
            for _, y in block:
                labels.update(y)
                self.steps = max(self.steps, len(y), 1)
            if batch_size is None:
                self.cached = block
            del block
        if not self.samples:
            raise ValidationError("The training dataset is empty.")
        self.symbols = model.output_symbols + tuple(sorted(labels.difference(model.output_symbols)))
        if not self.symbols:
            raise ValidationError("Supply at least one nonempty target.")
        self.mapping = {s: i + int(self.sequence) for i, s in enumerate(self.symbols)}

    def _blocks(self):
        # A line search needs the same records on every evaluation. Check the
        # selected fields without persisting them or copying the dataset.
        fingerprint = hashlib.sha256() if self.batch_size is not None else None
        block = []
        count = 0
        for x, y in self.pairs():
            mode = "text" if isinstance(x, str) else "numeric"
            if self.kind is not None and self.kind != mode:
                raise ValidationError("Use one input type throughout training and prediction.")
            self.kind = mode
            if (
                not self.sequence
                and isinstance(y, (int, np.integer, str))
                and not isinstance(y, bool)
            ):
                y = str(y)
            _check_text(y)
            if not self.sequence and not y:
                raise ValidationError("Class labels cannot be empty.")
            angles = _angles(x, self.available)
            if fingerprint is not None:
                label = y.encode("utf-8")
                fingerprint.update(len(angles).to_bytes(8, "little"))
                fingerprint.update(angles)
                fingerprint.update(len(label).to_bytes(8, "little"))
                fingerprint.update(label)
            output = tuple(y) if self.sequence else (y,)
            count += len(angles) + len(y) + 1
            require_bytes(160 * count + 1024 * (len(block) + 1), self.available, "Input records")
            block.append((angles, output))
            if len(block) == self.batch_size:
                yield block
                block = []
                count = 0
        if block:
            yield block
        if fingerprint is not None:
            if self.digest is not None and self.digest != fingerprint.digest():
                raise ValidationError("Batched training needs the same records on every pass.")
            self.digest = fingerprint.digest()

    def prepare(self, block, model, fixed):
        d = model.memory_dim
        nout = len(self.symbols) + int(self.sequence)
        count = sum(len(x) + (len(y) if self.sequence else len(y[0])) + 1 for x, y in block)
        values, inverse = np.unique(np.concatenate([x for x, _ in block]), return_inverse=True)
        m = len(values)
        require_bytes(
            fixed + 128 * (m + nout) * d * d + (160 * d + 256) * count + 2048 * len(block),
            self.available,
            "Quantum channel training",
        )
        paths = []
        start = 0
        for x, y in block:
            try:
                out = [m + self.mapping[s] for s in y]
            except KeyError as exc:
                raise ValidationError("The target alphabet changed during training.") from exc
            if self.sequence and len(y) < self.steps:
                out.append(m)
            paths.append(
                np.concatenate((inverse[start : start + len(x)], np.asarray(out, dtype=np.int64)))
            )
            start += len(x)
        return _phases(values, d), PathObjective(paths, model._device, self.available, d, m + nout)

    def batches(self, model, fixed):
        if self.batch_size is None:
            cached = self.prepare(self.cached, model, fixed)
            del self.cached
            return lambda: (cached,)

        def read():
            for block in self._blocks():
                yield self.prepare(block, model, fixed)
                del block

        return read


class QuantumChannelLearner:
    """Encode the entire observation before emitting a shared quantum register.

    Each encoded input drives the same learned unitary followed by a phase
    rotation. A learned isometry writes the output register and retains the
    final memory. No measured symbol is supplied to the next site.
    """

    def __init__(
        self,
        memory_dim: int,
        *,
        task: str,
        backend: str = "auto",
        max_memory_mb: float | None = None,
        seed: int | None = None,
    ):
        if task not in ("classification", "sequence"):
            raise ValidationError("task must be 'classification' or 'sequence'.")
        self.memory_dim = integer(memory_dim, "memory_dim", 2)
        self.task = task
        self._budget = budget_bytes(max_memory_mb)
        self._device = resolve_device(backend)
        self.backend = "cuda" if self._device is not None else "cpu"
        self.seed = None if seed is None else integer(seed, "seed")
        self._weights = None
        self._symbols = ()
        self._steps = 0
        self._input_kind = None

    def _trained(self):
        if self._weights is None:
            raise ValidationError("Supply training data or load quantum weights first.")
        return self._weights

    @property
    def weight_states(self):
        """Normalized encoder and readout state tensors, detached from the learner."""
        w = self._trained()
        require_bytes(2 * w.nbytes, self._budget, "Weight inspection")
        return w[0].copy(), w[1:].copy()

    @property
    def output_symbols(self):
        return self._symbols

    @property
    def output_steps(self):
        return self._steps

    def fit_records(
        self,
        source,
        *,
        features,
        target: str,
        iterations: int,
        tolerance: float = 1e-9,
        batch_size: int | None = None,
    ):
        """Read named fields from mappings, CSV, JSONL, NDJSON, or NPZ.

        Pass one string for a text or vector field, or column names as a
        sequence for a numeric vector. CSV numeric fields require the latter.
        With batch_size, provide a file, repeatable collection or a callable
        returning a fresh iterator over the same rows for each pass.
        """
        if not isinstance(features, str):
            features = tuple(features)

        def pairs():
            rows = source() if callable(source) else source
            return records(rows, features, target, self._budget)

        return self._fit(pairs, iterations, tolerance, batch_size)

    def fit(
        self,
        inputs,
        targets,
        *,
        iterations: int,
        tolerance: float = 1e-9,
        batch_size: int | None = None,
    ):
        """Fit paired iterables. Batched training requires repeatable inputs and targets."""
        if isinstance(inputs, str) or isinstance(targets, str):
            raise ValidationError("Provide collections of observations and targets.")
        return self._fit(
            lambda: zip(inputs, targets, strict=True), iterations, tolerance, batch_size
        )

    def _fit(self, pairs, iterations, tolerance, batch_size):
        iterations = integer(iterations, "iterations", 1)
        if batch_size is not None:
            batch_size = integer(batch_size, "batch_size", 1)
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValidationError("tolerance must be positive and finite.")
        data = _TrainingData(self, pairs, batch_size)
        shape = (1 + len(data.symbols) + int(data.sequence), self.memory_dim, self.memory_dim)
        # Complex polar decompositions, gradients and optimizer correction vectors.
        fixed = 2048 * math.prod(shape) + 64 * iterations
        require_bytes(fixed, data.available, "Quantum channel parameters")
        batches = data.batches(self, fixed)
        d = self.memory_dim
        rng = np.random.default_rng(self.seed)
        raw = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        if self._weights is not None:
            raw[: len(self._weights)] = self._weights * math.sqrt(d)
        raw, _ = _polar(raw)
        history = []
        current = 0.0

        def objective(vector):
            nonlocal current
            loss, g = _objective(vector.view(np.complex128).reshape(shape), batches())
            current = loss / data.samples
            if not math.isfinite(current) or not np.isfinite(g).all():
                raise NumericalError("The channel has zero support for a training path.")
            if not history:
                history.append(current)
            return current, np.ascontiguousarray(g).view(float).ravel() / data.samples

        result = minimize(
            objective,
            raw.ravel().view(float),
            method="L-BFGS-B",
            jac=True,
            callback=lambda _: history.append(current),
            options={"maxiter": iterations, "ftol": tolerance, "gtol": tolerance},
        )
        if result.status not in (0, 1) or not np.isfinite(result.fun):
            raise NumericalError(f"Channel optimization failed: {result.message}")
        weights, _ = _polar(result.x.view(np.complex128).reshape(shape))
        check_channel(weights[None, :1])
        check_channel(weights[None, 1:])
        self._weights = weights
        self._symbols, self._input_kind, self._steps = data.symbols, data.kind, data.steps
        return ChannelFitReport(
            tuple(history), data.samples, result.nit, bool(result.success), self.backend, data.steps
        )

    def encode_input(self, value):
        """Return the normalized state after every input position has evolved."""
        w = self._trained()
        kind = "text" if isinstance(value, str) else "numeric"
        if self._input_kind != kind:
            raise ValidationError("Query type differs from the training data.")
        angles = _angles(value, self._budget - w.nbytes)
        d = self.memory_dim
        require_bytes(w.nbytes + 64 * len(angles) + 64 * d * d, self._budget, "Encoding")
        unitary = w[0] * math.sqrt(d)
        if self._device is not None:
            from ._transfer_triton import evolve

            values, ids = np.unique(angles, return_inverse=True)
            require_bytes(
                w.nbytes + 64 * len(angles) + 64 * d * d * (len(values) + 1),
                self._budget,
                "CUDA encoding",
            )
            state = evolve(unitary[None] * _phases(values, d)[:, None, :], ids, device=self._device)
        else:
            state = np.zeros(d, dtype=np.complex128)
            state[0] = 1
            axis = np.arange(d)
            for angle in angles:
                state = (state @ unitary) * np.exp(1j * angle * axis)
        return state / np.linalg.norm(state)

    def audit_recovery(self, value, *, reference):
        """Trace out one emitted site and retrodict the encoded memory.

        The trained readout acts once as a channel and again as a POVM on
        the residual memory. The latter probabilities describe a second
        site, whereas predict_proba measures the first.
        """
        from .quantum_error_mitigation_petz_recovery import PetzBayesianRetrodictionEngine

        w = self._trained()
        require_bytes(6 * w.nbytes, self._budget, "Learned instrument")
        state = self.encode_input(value)
        kraus = w[1:].transpose(0, 2, 1) * math.sqrt(self.memory_dim)
        return PetzBayesianRetrodictionEngine().run_petz_retrodiction_audit(
            state=state,
            reference=reference,
            kraus=kraus,
            effects=kraus.conj().transpose(0, 2, 1) @ kraus,
            max_memory_mb=(self._budget - w.nbytes) / (1 << 20),
        )

    def predict_proba(self, value):
        """Measure the complete class POVM in the learned memory state."""
        if self.task != "classification":
            raise ValidationError("Use probability for sequence targets.")
        state = self.encode_input(value)
        ops = self._weights[1:] * math.sqrt(self.memory_dim)
        if self._device is not None:
            from ._transfer_triton import born

            probs = born(ops, state, device=self._device)
        else:
            probs = np.sum(np.abs(state @ ops) ** 2, axis=1)
        return dict(zip(self._symbols, (probs / probs.sum()).tolist(), strict=True))

    def probability(self, value, target, *, output_steps=None):
        """Born mass of one complete string, summing the suffix after the first blank."""
        if self.task == "classification":
            return self.predict_proba(value).get(str(target), 0.0)
        _check_text(target)
        state = self.encode_input(value)
        steps = self._steps if output_steps is None else integer(output_steps, "output_steps", 1)
        idx = {s: i + 1 for i, s in enumerate(self._symbols)}
        if len(target) > steps or any(c not in idx for c in target):
            return 0.0
        codes = [idx[c] for c in target]
        if len(target) < steps:
            codes.append(0)
        for code in codes:
            state = state @ (self._weights[1 + code] * math.sqrt(self.memory_dim))
        return float(np.vdot(state, state).real)

    def condition(self, value, *, output_steps=None):
        """Prepare a right-canonical joint output MPS, retaining the final memory."""
        if self.task != "sequence":
            raise ValidationError("Use predict_proba for class measurements.")
        state = self.encode_input(value)
        steps = self._steps if output_steps is None else integer(output_steps, "output_steps", 1)
        d = self.memory_dim
        width = len(self._symbols).bit_length()
        memory = (d - 1).bit_length()
        require_bytes(
            self._weights.nbytes + (steps * width + memory + 8) * (64 * d * d * (1 << width) + 512),
            self._budget,
            "Joint readout",
        )
        site = _binary_sites(self._weights[1:].swapaxes(0, 1) * math.sqrt(d), width)
        sites = [s.copy() for _ in range(steps) for s in site]
        sites[0] = (state @ sites[0].reshape(d, -1)).reshape(1, 2, -1)
        sites.extend(_memory_sites(d))
        return QuantumSequenceOutput(
            sites,
            0.0,
            self._budget - self._weights.nbytes,
            _symbol_width=width,
            memory_qubits=memory,
        )

    def generate(self, value, *, output_steps=None, seed=None):
        """Perform one joint measurement with no output feedback."""
        return self.sample(value, shots=1, output_steps=output_steps, seed=seed)[0]

    def sample(self, value, *, shots, output_steps=None, seed=None, backend="auto", workers=0):
        """Draw whole output strings with one shared channel evolution."""
        shots = integer(shots, "shots", 1)
        joint = self.condition(value, output_steps=output_steps)
        width = len(self._symbols).bit_length()
        decoded = shots * (128 + 4 * ((len(joint.sites) - joint.memory_qubits) // width))
        return [
            self._decode_output(row.tolist(), width)
            for batch in joint._measure(
                shots, seed, backend=backend, workers=workers, decoded_bytes=decoded
            )
            for row in batch
        ]

    def _decode_output(self, bits, width):
        result = []
        for start in range(0, len(bits), width):
            code = 0
            for b in bits[start : start + width]:
                code = 2 * code + b
            if not code:
                break
            result.append(self._symbols[code - 1])
        return "".join(result)

    def predict(self, value, *, seed=None):
        if self.task == "sequence":
            return self.generate(value, seed=seed)
        scores = self.predict_proba(value)
        return max(scores, key=scores.get)

    def save_quantum_weights(self, path):
        w = self._trained()
        require_bytes(2 * w.nbytes + 4096, self._budget, "Saving quantum weights")
        meta = dict(
            format="quantum-memory-channel",
            task=self.task,
            kind=self._input_kind,
            symbols=self._symbols,
            steps=self._steps,
        )
        path = Path(path)
        if path.suffix != ".npz":
            path = Path(str(path) + ".npz")
        return atomic_write(
            path, lambda stream: np.savez(stream, states=w, metadata=np.array(json.dumps(meta)))
        )

    @classmethod
    def load_quantum_weights(cls, path, *, backend="auto", max_memory_mb=None, seed=None):
        """Validate both complete instruments before installing any learned state."""
        try:
            with ZipFile(path) as archive:
                if sorted(archive.namelist()) != ["metadata.npy", "states.npy"]:
                    raise ValidationError("Unexpected channel checkpoint entries.")
                require_bytes(
                    8 * sum(item.file_size for item in archive.infolist()),
                    budget_bytes(max_memory_mb),
                    "Channel checkpoint",
                )
            with np.load(path, allow_pickle=False) as data:
                w = data["states"]
                meta = json.loads(str(data["metadata"].item()))
            if (
                w.dtype != np.complex128
                or w.ndim != 3
                or w.shape[-1] != w.shape[-2]
                or not np.isfinite(w).all()
            ):
                raise ValidationError("Invalid state tensor.")
            model = cls(
                w.shape[-1],
                task=meta["task"],
                backend=backend,
                max_memory_mb=max_memory_mb,
                seed=seed,
            )
            symbols = tuple(meta["symbols"])
            steps = integer(meta["steps"], "output_steps", 1)
            seq = model.task == "sequence"
            if (
                meta["format"] != "quantum-memory-channel"
                or meta["kind"] not in ("text", "numeric")
                or not symbols
                or len(set(symbols)) != len(symbols)
                or not all(isinstance(s, str) and s and (not seq or len(s) == 1) for s in symbols)
                or (not seq and steps != 1)
                or len(w) != len(symbols) + 1 + int(seq)
            ):
                raise ValidationError("Inconsistent measurement metadata.")
            for s in symbols:
                _check_text(s)
            check_channel(w[None, :1])
            check_channel(w[None, 1:])
            model._weights = w
            model._symbols, model._steps, model._input_kind = symbols, steps, meta["kind"]
            return model
        except (BadZipFile, KeyError, TypeError, ValueError) as exc:
            raise ValidationError("Invalid channel checkpoint.") from exc
