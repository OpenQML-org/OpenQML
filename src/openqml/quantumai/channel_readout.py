"""Compile a learned joint measurement through a noisy quantum channel."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ..errors import NumericalError, ValidationError
from ..ir.core import integer
from ..sim.peps import PEPSBPEnvironment, PEPSState
from ._channel_validation import _check_identity, _density, _operators
from ._classifier import QuantumStateClassifier
from ._native_dense import adjoint, hermitian
from ._state_workspace import budget_bytes, require_bytes
from .channel_program import QuantumChannelProgram, QuantumChannelStep
from .quantum_error_mitigation_petz_recovery import PetzBayesianRetrodictionEngine
from .state_sequence import QuantumSequenceOutput


class QuantumChannelReadout:
    """Joint Born readout learned from a fitted classifier's Bures prototypes.

    Use a QuantumChannelProgram for arbitrary local CPTP evolution, including
    changes to the live register structure. The legacy unitaries/kraus arguments
    describe a single register with all unitaries preceding one noise channel.
    Recovery and compiled effects use the adjoint of the complete process without
    expanding the Cartesian product of its Kraus families.
    """

    def __init__(
        self,
        classifier: QuantumStateClassifier,
        *,
        unitaries=None,
        kraus=None,
        program: QuantumChannelProgram | None = None,
    ):
        if not isinstance(classifier, QuantumStateClassifier) or not hasattr(
            classifier, "_centers"
        ):
            raise ValidationError("Fit a QuantumStateClassifier before compiling the measurement.")
        k = self._kernels = classifier._kernels
        self.classes_ = classifier.classes_.copy()
        dim = self._dim = classifier._centers.shape[-1]
        self._budget = k.memory_limit(budget_bytes(classifier.max_memory_mb))
        if program is None:
            if unitaries is None or kraus is None:
                raise ValidationError(
                    "Provide a channel program or both unitaries and Kraus operators."
                )
            gates = _operators(unitaries, "unitaries", dim, square=True)
            noise = _operators(kraus, "Kraus operators", dim, square=False)
            require_bytes(
                3 * noise.nbytes + 64 * dim**2 + gates.nbytes, self._budget, "Legacy channel"
            )
            unitary = k.eye(dim)
            for gate in gates:
                u = k.array(gate)
                _check_identity(
                    k.host(k.matmul(adjoint(u), u)), "Each evolution operator must be unitary."
                )
                unitary = k.matmul(u, unitary)
            forward = k.host(k.matmul(k.array(noise), unitary))
            program = QuantumChannelProgram(
                {"state": dim},
                [QuantumChannelStep(("state",), {"state": noise.shape[-2]}, forward)],
                max_memory_mb=classifier.max_memory_mb,
            )
        elif unitaries is not None or kraus is not None:
            raise ValidationError(
                "Do not combine a channel program with the legacy channel arguments."
            )
        if not isinstance(program, QuantumChannelProgram) or program.input_dim != dim:
            raise ValidationError(
                "The channel program must match the classifier's input dimension."
            )
        out = self._out = program.output_dim
        local_workspace = 16 * (20 + 8 * len(self.classes_)) * max(out, dim) ** 2
        self._channel = program._bind(k, self._budget - local_workspace, len(self.classes_))
        self._workspace = local_workspace + self._channel.workspace_bytes

        priors = k.array(classifier._priors[:, None, None])
        weighted = priors * classifier._centers
        sigma = self._sigma = hermitian(weighted.sum(axis=0))
        output = self._channel.forward(sigma)
        roots = PetzBayesianRetrodictionEngine.herm_sqrt_inv
        tolerance = np.finfo(float).eps * max(dim, out)
        root, inv = roots(k.host(sigma), tol=tolerance)
        _, inv_out = roots(k.host(output), tol=tolerance)
        self._root, self._inv_out = k.array(root), k.array(inv_out)

        # Square-root POVM. Allocate any unobserved subspace by the empirical prior.
        effects = k.sandwich(k.array(inv), weighted)
        self._effects = hermitian(effects + priors * (k.eye(dim) - effects.sum(axis=0)))
        # R(X) = sqrt(sigma) E*(N^-1/2 X N^-1/2) sqrt(sigma),
        # extended on the complement of N = E(sigma) by preparing sigma.
        self._missing = hermitian(k.eye(out) - k.sandwich(self._inv_out, output))
        if np.linalg.eigvalsh(k.host(self._missing))[0] < -1e-8:
            raise NumericalError("Ill-conditioned Petz support.")
        recovered = k.sandwich(
            self._inv_out, self._channel.forward(k.sandwich(self._root, self._effects))
        )
        recovered += k.born(sigma, self._effects).reshape(-1, 1, 1) * self._missing
        self._compiled = self._channel.backward(recovered)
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
        """Apply the entire ordered quantum process."""
        k = self._kernels
        return k.host(self._channel.forward(k.array(_density(state, self._dim))))

    def recover(self, state) -> np.ndarray:
        """Retrodict an input density matrix with the trace-preserving Petz map."""
        k = self._kernels
        rho = k.array(_density(state, self._out))
        weight = k.born(rho, self._missing)[0, 0]
        recovered = k.sandwich(self._root, self._channel.backward(k.sandwich(self._inv_out, rho)))
        return k.host(hermitian(recovered + weight * self._sigma))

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

    def measure(
        self,
        output: QuantumSequenceOutput | PEPSState | PEPSBPEnvironment,
        *,
        wires: Sequence[int],
    ) -> np.ndarray:
        """Measure ordered output sites of a sequence or graph state.

        A physical PEPS supplies an exact reduced density. A BP environment
        supplies its approximate local reduction (exact on tree regions).
        Only the measured subsystem must fit the learned POVM dimension.
        """
        wires = tuple(integer(w, "wire") for w in wires)
        if isinstance(output, QuantumSequenceOutput):
            if self._dim & (self._dim - 1) or len(wires) != self._dim.bit_length() - 1:
                raise ValidationError("Selected wires must match the measurement dimension.")
        elif isinstance(output, (PEPSState, PEPSBPEnvironment)):
            dims = output.phys_dims
            if (
                not wires
                or len(set(wires)) != len(wires)
                or any(w >= len(dims) for w in wires)
                or math.prod(dims[w] for w in wires) != self._dim
            ):
                raise ValidationError("Selected PEPS sites must match the measurement dimension.")
            if isinstance(output, PEPSBPEnvironment) and not output.converged:
                raise NumericalError("Use a converged BP environment for a learned measurement.")
        else:
            raise ValidationError("Provide a sequence output, PEPS state or BP environment.")
        remaining = self._budget - self._workspace
        require_bytes(16 * self._dim**2, remaining, "Measurement density")
        rho = output.reduced_density(wires, max_memory_mb=remaining / (1 << 20))
        return self._born(_density(rho, self._dim))
