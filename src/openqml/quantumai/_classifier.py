"""Bures classification of states and circuits with the HQ-QID kernels."""

from __future__ import annotations

from itertools import islice, product

import numpy as np

from .._math import as_ir_circuit
from ..compute.kernel import get_compute_kernel, resolve_memory_budget_bytes
from ..errors import NumericalError, ResourceError, ValidationError, _as_tuple
from ..ir.core import integer
from ..ir.observables import SparsePauliString
from ..sim.qinfo_bottleneck import (
    _circuit_requires_density_matrix,
    _to_complex_array,
    _to_real_array,
    _validate_density_matrix,
)
from ._native_dense import DenseQuantumKernels
from .config import CharacterQuantumState


def _local_states(circuit, bindings, wires, count, budget):
    """Reconstruct only the requested subsystem in the caller's wire order."""
    from ..sim.adaptive import plan_execution

    width = len(wires)
    terms = product("IXYZ", repeat=width)
    values = np.empty((count, 4**width), dtype=np.float64)
    for start in range(0, values.shape[1], 256):
        obs = tuple(
            SparsePauliString(
                circuit.num_qubits, {q: p for q, p in zip(wires, word, strict=True) if p != "I"}
            )
            for word in islice(terms, 256)
        )
        plan = plan_execution(circuit, obs, max_memory_mb=budget)
        values[:, start : start + len(obs)] = plan.evaluate(bindings, batch_shape=(count,))

    # Apply the one-wire Pauli-to-matrix transform from the least significant wire.
    for bit in range(width):
        d = 1 << bit
        eye, x, y, z = values.reshape(count, -1, 4, d, d).transpose(2, 0, 1, 3, 4)
        result = np.empty((*eye.shape[:2], 2 * d, 2 * d), dtype=np.complex128)
        result[..., :d, :d] = eye + z
        result[..., :d, d:] = x - 1j * y
        result[..., d:, :d] = x + 1j * y
        result[..., d:, d:] = eye - z
        values = result
    return values[:, 0] / (1 << width)


def _labels(y, count):
    try:
        labels = np.asarray(y)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Provide one real or string label per example.") from exc
    if labels.shape != (count,) or labels.dtype.kind not in "biufUS":
        raise ValidationError("Provide one real or string label per example.")
    if labels.dtype.kind == "f" and not np.isfinite(labels).all():
        raise ValidationError("Labels must be finite.")
    return labels


class QuantumStateClassifier:
    """Fit HQ-QID Bures prototypes on user-supplied states or circuit outputs.

    With a circuit, rows of X bind its parameters in `circuit.parameters` order.
    Optional wires specify a subsystem, most significant wire first. Otherwise
    X contains normalized pure states (N, D), density matrices (N, D, D), or
    the output of CharacterQuantumEncoder.encode_text. Labels need not be consecutive.
    """

    def __init__(
        self, circuit=None, *, wires=None, backend: str = "auto", max_memory_mb: float | None = None
    ) -> None:
        self.max_memory_mb = resolve_memory_budget_bytes(max_memory_mb) / (1 << 20)
        self.circuit = None if circuit is None else as_ir_circuit(circuit)
        self.wires = None
        if wires is not None:
            if self.circuit is None or isinstance(wires, (set, frozenset)):
                raise ValidationError("wires requires a circuit and ordered wire indices.")
            budget = get_compute_kernel()._prepare_budget(self.max_memory_mb)
            max_wires = (budget.max_bytes // 16).bit_length() // 2
            selected = tuple(
                integer(i, "wire") for i in _as_tuple(wires, "wires", max_items=max_wires)
            )
            if (
                not selected
                or len(set(selected)) != len(selected)
                or max(selected) >= self.circuit.num_qubits
            ):
                raise ValidationError("wires must be distinct, nonempty and within the circuit.")
            self.wires = selected
        self._kernels = DenseQuantumKernels(backend)

    @property
    def backend(self) -> str:
        return self._kernels.backend

    def _encode(self, features):
        from ..sim.dense import statevector
        from ..sim.density import density_matrix

        x = _to_real_array(features, "features")
        circuit = self.circuit
        names = circuit.parameters
        if x.ndim != 2 or not len(x) or x.shape[1] != len(names) or not np.isfinite(x).all():
            raise ValidationError(f"Expected a nonempty finite array with {len(names)} columns.")
        width = circuit.num_qubits if self.wires is None else len(self.wires)
        budget = get_compute_kernel()._prepare_budget(self.max_memory_mb)
        if 2 * width >= (budget.max_bytes // 16).bit_length():
            raise ResourceError("A class prototype exceeds max_memory_mb. Select fewer wires.")
        bindings = {name: x[:, i] for i, name in enumerate(names)}
        if self.wires is not None:
            get_compute_kernel().admit(6 * len(x) * 4**width, budget.memory_mb)
            return _local_states(circuit, bindings, self.wires, len(x), budget.memory_mb)
        simulate = density_matrix if _circuit_requires_density_matrix(circuit) else statevector
        k = self._kernels
        return simulate(
            circuit,
            bindings,
            batch_shape=(len(x),),
            max_memory_mb=budget.memory_mb,
            backend="numpy" if k.device is None else "torch",
            like=None if k.device is None else k.xp.empty((), device=k.device, dtype=k.xp.float64),
        )

    def _states(self, x):
        if self.circuit is not None:
            return self._encode(x)
        if isinstance(x, (list, tuple)) and x and isinstance(x[0], CharacterQuantumState):
            if not all(isinstance(item, CharacterQuantumState) for item in x):
                raise ValidationError("All character states must use the same representation.")
            if all(item.statevector is not None for item in x):
                x = [item.statevector for item in x]
            else:
                x = [item.density_matrix for item in x]
        states = _to_complex_array(x, "states")
        if states.ndim not in (2, 3) or not len(states) or states.shape[-1] < 2:
            raise ValidationError("Provide a nonempty batch of statevectors or density matrices.")
        if states.ndim == 2:
            get_compute_kernel().admit(2 * states.size, self.max_memory_mb)
            norms = np.linalg.norm(states, axis=1)
            if not np.allclose(norms, 1, atol=1e-6, rtol=0):
                raise ValidationError("Each statevector must have unit norm.")
            return states / norms[:, None]
        get_compute_kernel().admit(3 * states.size, self.max_memory_mb)
        return np.stack([_validate_density_matrix(rho) for rho in states])

    def fit(self, X, y) -> QuantumStateClassifier:
        """Compute one regularized Bures barycenter per class."""
        states = self._states(X)
        labels = _labels(y, len(states))
        classes, counts = np.unique(labels, return_counts=True)
        dim = states.shape[-1]
        get_compute_kernel().admit(
            (len(classes) + 12 * int(counts.max())) * dim**2, self.max_memory_mb
        )
        k = self._kernels
        centers = []
        for label in classes:
            group = k.array(states[labels == label])
            if group.ndim == 2:
                group = group[:, :, None] * group.conj()[:, None, :]
            centers.append(k.bures_barycenter(group))
        prototypes = k.xp.stack(centers)
        if not bool(k.xp.isfinite(prototypes).all()):
            raise NumericalError("Non-finite Bures prototype.")
        self.classes_ = classes
        self._priors = counts / len(states)
        self._centers = prototypes
        return self

    def transform(self, X) -> np.ndarray:
        """Return squared Bures distances with columns ordered as classes_."""
        if not hasattr(self, "_centers"):
            raise ValidationError("Call fit before computing distances.")
        states = self._states(X)
        dim = self._centers.shape[-1]
        if states.shape[-1] != dim:
            raise ValidationError("Prediction and training state dimensions must match.")
        k = self._kernels
        budget = get_compute_kernel()._prepare_budget(self.max_memory_mb)
        size = len(self.classes_)
        output_bytes = 8 * len(states) * size
        row_bytes = 16 * size * (4 * dim if states.ndim == 2 else 12 * dim**2)
        chunk = (budget.max_bytes - output_bytes) // row_bytes
        if chunk < 1:
            raise ResourceError("Bures distance workspace exceeds max_memory_mb.")
        result = np.empty((len(states), size))
        for start in range(0, len(states), chunk):
            batch = k.array(states[start : start + chunk])
            if states.ndim == 2:
                amplitude = k.matmul(batch.conj(), self._centers)
                fidelity = (amplitude * batch).sum(axis=-1).real.T
                distances = 2 - 2 * k.xp.sqrt(k.xp.clip(fidelity, 0.0, 1.0))
            else:
                distances = k.bures_distances(batch, self._centers)
            result[start : start + chunk] = k.host(distances)
        if not np.isfinite(result).all():
            raise NumericalError("Non-finite Bures distance.")
        return result

    def predict(self, X) -> np.ndarray:
        """Assign each input to its nearest class prototype."""
        distances = self.transform(X)
        return self.classes_[distances.argmin(axis=1)]

    def score(self, X, y) -> float:
        """Return the fraction of correctly classified examples."""
        predictions = self.predict(X)
        return float(np.mean(predictions == _labels(y, len(predictions))))
