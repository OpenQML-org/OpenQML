"""Compile a learned joint measurement through a noisy quantum channel."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..errors import NumericalError, ValidationError
from ..sim.qinfo_bottleneck import _to_complex_array, _validate_density_matrix
from ._classifier import QuantumStateClassifier
from ._native_dense import adjoint, hermitian
from ._state_workspace import budget_bytes, require_bytes
from .quantum_error_mitigation_petz_recovery import PetzBayesianRetrodictionEngine
from .state_sequence import QuantumSequenceOutput


def _operators(items, name, dim, *, square):
    matrices = _to_complex_array(items, name)
    if (
        matrices.ndim != 3
        or not len(matrices)
        or matrices.shape[1] < 2
        or matrices.shape[2] != dim
        or (square and matrices.shape[1] != dim)
        or not np.isfinite(matrices).all()
    ):
        raise ValidationError(
            f"Expected a finite nonempty stack of {name} with input dimension {dim}."
        )
    return matrices


def _density(state, dim):
    value = _to_complex_array(state, "state")
    if value.shape == (dim,):
        norm = np.linalg.norm(value)
        if not np.isclose(norm, 1.0, atol=1e-10, rtol=0.0):
            raise ValidationError("Provide a normalized statevector.")
        return np.outer(value, value.conj()) / norm**2
    if value.shape != (dim, dim):
        raise ValidationError(f"Expected a vector or density matrix of dimension {dim}.")
    return _validate_density_matrix(value)


def _check_identity(matrix, message):
    if not np.allclose(matrix, np.eye(matrix.shape[-1]), atol=1e-9, rtol=0):
        raise ValidationError(message)


class QuantumChannelReadout:
    """Joint Born readout learned from a fitted classifier's Bures prototypes.

    Operators act in the order supplied. The Petz map uses the empirical
    mixture of the training prototypes as its reference. The compiled effects
    include both the forward channel and recovery, in the Heisenberg picture.
    """

    def __init__(self, classifier: QuantumStateClassifier, *, unitaries, kraus):
        if not isinstance(classifier, QuantumStateClassifier) or not hasattr(
            classifier, "_centers"
        ):
            raise ValidationError("Fit a QuantumStateClassifier before compiling the measurement.")
        k = self._kernels = classifier._kernels
        self.classes_ = classifier.classes_.copy()
        dim = self._dim = classifier._centers.shape[-1]
        gates = _operators(unitaries, "unitaries", dim, square=True)
        noise = _operators(kraus, "Kraus operators", dim, square=False)
        out = self._out = noise.shape[-2]
        self._budget = budget_bytes(classifier.max_memory_mb)
        self._workspace = 16 * (
            (20 + 8 * len(self.classes_)) * max(out, dim) ** 2
            + 8 * len(noise) * out * dim
            + 3 * gates.size
        )
        require_bytes(self._workspace, self._budget, "Channel and joint measurement")
        unitary = k.eye(dim)
        for gate in gates:
            u = k.array(gate)
            _check_identity(
                k.host(k.matmul(adjoint(u), u)), "Each evolution operator must be unitary."
            )
            unitary = k.matmul(u, unitary)
        forward = self._forward = k.matmul(k.array(noise), unitary)
        _check_identity(
            k.host(k.matmul(adjoint(forward), forward).sum(axis=0)),
            "Kraus operators must define a trace-preserving channel.",
        )
        priors = k.array(classifier._priors[:, None, None])
        weighted = priors * classifier._centers
        sigma = self._sigma = hermitian(weighted.sum(axis=0))
        output = k.kraus(sigma, forward)
        roots = PetzBayesianRetrodictionEngine.herm_sqrt_inv
        tolerance = np.finfo(float).eps * max(dim, out)
        root, inv = roots(k.host(sigma), tol=tolerance)
        _, inv_out = roots(k.host(output), tol=tolerance)

        # Square-root POVM. Allocate any unobserved subspace by the empirical prior.
        effects = k.sandwich(k.array(inv), weighted)
        self._effects = hermitian(effects + priors * (k.eye(dim) - effects.sum(axis=0)))
        # Petz recovery on the support. The complement prepares sigma. Keeping
        # that term factored avoids a product of the two support ranks in storage.
        reverse = self._reverse = k.matmul(
            k.matmul(k.array(root), adjoint(forward)), k.array(inv_out)
        )
        self._missing = hermitian(k.eye(out) - k.matmul(adjoint(reverse), reverse).sum(axis=0))
        if np.linalg.eigvalsh(k.host(self._missing))[0] < -1e-8:
            raise NumericalError("Ill-conditioned Petz support.")

        def pullback(operators, observables):
            total = k.sandwich(adjoint(operators[0]), observables)
            for op in operators[1:]:
                total += k.sandwich(adjoint(op), observables)
            return hermitian(total)

        recovered = pullback(reverse, self._effects)
        recovered += k.born(sigma, self._effects).reshape(-1, 1, 1) * self._missing
        self._compiled = pullback(forward, recovered)
        for family in (self._effects, self._compiled):
            host = k.host(family)
            _check_identity(host.sum(axis=0), "Measurement effects must sum to the identity.")
            if np.min(np.linalg.eigvalsh(host)) < -1e-9:
                raise NumericalError("Measurement has a negative effect.")

    @property
    def reference_state(self) -> np.ndarray:
        return self._kernels.host(self._sigma).copy()

    @property
    def effects(self) -> np.ndarray:
        """Joint POVM on the recovered state, in classes_ order."""
        return self._kernels.host(self._effects).copy()

    @property
    def compiled_effects(self) -> np.ndarray:
        """Equivalent joint POVM on the original state."""
        return self._kernels.host(self._compiled).copy()

    def evolve(self, state) -> np.ndarray:
        """Apply the ordered unitaries followed by the supplied CPTP noise."""
        k = self._kernels
        return k.host(k.kraus(k.array(_density(state, self._dim)), self._forward))

    def recover(self, state) -> np.ndarray:
        """Retrodict an input density matrix with the trace-preserving Petz map."""
        k = self._kernels
        rho = k.array(_density(state, self._out))
        weight = k.born(rho, self._missing)[0, 0]
        return k.host(hermitian(k.kraus(rho, self._reverse) + weight * self._sigma))

    def probabilities(self, state) -> np.ndarray:
        """Evaluate the composed channel and measurement in one Born contraction."""
        return self._born(_density(state, self._dim))

    def _born(self, rho):
        k = self._kernels
        values = k.host(k.born(k.array(rho), self._compiled))[0]
        if values.min() < -1e-9 or not np.isclose(values.sum(), 1, atol=1e-9, rtol=0):
            raise NumericalError("Invalid Born probabilities.")
        values = np.maximum(values, 0)
        return values / values.sum()

    def measure(self, output: QuantumSequenceOutput, *, wires: Sequence[int]) -> np.ndarray:
        """Measure ordered output sites together without enumerating complete sequences."""
        if not isinstance(output, QuantumSequenceOutput):
            raise ValidationError("Provide the conditional output of a sequence model.")
        if self._dim & (self._dim - 1) or len(wires) != self._dim.bit_length() - 1:
            raise ValidationError("Selected wires must match the measurement dimension.")
        remaining = self._budget - self._workspace
        require_bytes(16 * self._dim**2, remaining, "Measurement density")
        rho = output.reduced_density(wires, max_memory_mb=remaining / (1 << 20))
        return self._born(rho)
