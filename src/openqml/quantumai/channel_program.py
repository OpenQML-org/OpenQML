"""Composable local quantum channels over named, variable-dimension registers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..errors import ValidationError, _as_tuple
from ..ir.core import integer
from ..sim.qinfo_bottleneck import _to_complex_array
from ._channel_validation import _density
from ._native_dense import DenseQuantumKernels, adjoint, hermitian
from ._state_workspace import budget_bytes, require_bytes
from .lpdo import LPDOState


@dataclass(frozen=True, slots=True)
class QuantumChannelFitReport:
    """Mean half-squared Hilbert-Schmidt loss and the optimized stage groups."""

    loss_history: tuple[float, ...]
    samples: int
    iterations: int
    converged: bool
    backend: str
    trainable_groups: tuple[tuple[int, ...], ...]
    readout_registers: tuple[str, ...] = ()
    max_trajectory_discarded_weight: float | None = None
    forward_evaluations: int | None = None
    objective_scope: str = "global_state"


@dataclass(frozen=True, slots=True)
class DephasingCovarianceReport:
    """One stage's computational-basis coherence/population conversion."""

    stage: int
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    coherence_to_population: float
    population_to_coherence: float
    atol: float

    @property
    def residual(self) -> float:
        """Frobenius norm of E composed with dephasing minus the reverse."""
        return math.hypot(self.coherence_to_population, self.population_to_coherence)

    @property
    def is_covariant(self) -> bool:
        return self.residual <= self.atol


def _off_diagonal_gram_squared(vectors):
    # Rows index Kraus operators; columns index one basis axis.
    gram = vectors.T @ vectors.conj()
    np.fill_diagonal(gram, 0.0)
    return float(np.vdot(gram, gram).real)


@dataclass(frozen=True, slots=True)
class QuantumChannelStep:
    """Consume ordered quantum registers and produce new ordered registers.

    Kraus matrices have shape (rank, product(output dimensions),
    product(input dimensions)). An empty input prepares a state; an empty
    output discards a subsystem. Live registers cannot be copied implicitly.
    """

    inputs: Sequence[str]
    outputs: Mapping[str, int]
    kraus: np.ndarray | Sequence[np.ndarray]


def _registers(mapping):
    if not isinstance(mapping, Mapping):
        raise ValidationError("Registers must map unique names to dimensions.")
    for name in mapping:
        if not isinstance(name, str) or not name:
            raise ValidationError("Register names must be nonempty strings.")
    return tuple((name, integer(dim, f"dimension of {name}", 1)) for name, dim in mapping.items())


def _dim(registers):
    return math.prod(d for _, d in registers)


def _permute(value, axes):
    return value.permute(axes) if hasattr(value, "permute") else value.transpose(axes)


def _reorder(value, source, destination):
    if source == destination:
        return value
    # Trivial one-dimensional wires carry no tensor axes.
    source = tuple(item for item in source if item[1] != 1)
    destination = tuple(item for item in destination if item[1] != 1)
    names = [n for n, _ in source]
    axes = [names.index(n) for n, _ in destination]
    prefix = value.ndim - 2
    rank = len(source)
    shape = tuple(d for _, d in source)
    order = tuple(range(prefix)) + tuple(prefix + i for i in axes)
    order += tuple(prefix + rank + i for i in axes)
    return _permute(value.reshape(value.shape[:-2] + shape + shape), order).reshape(value.shape)


@dataclass(frozen=True, slots=True)
class _LocalChannel:
    before: tuple
    after: tuple
    selected: tuple
    produced: tuple
    untouched: tuple
    operators: np.ndarray


def _transform(k, rho, operators, before, selected, produced, untouched, after):
    """Contract local Kraus axes without embedding matrices in the full register."""
    local_in, local_out, rest = _dim(selected), _dim(produced), _dim(untouched)
    batch = rho.shape[:-2]
    reordered = _reorder(rho, before, selected + untouched)
    reordered = reordered.reshape(batch + (local_in, rest * local_in * rest))
    result = None
    for op in operators:
        left = k.matmul(op, reordered).reshape(batch + (local_out, rest, local_in, rest))
        right = left.swapaxes(-1, -2).reshape(batch + (local_out * rest * rest, local_in))
        term = k.matmul(right, adjoint(op)).reshape(batch + (local_out, rest, rest, local_out))
        term = term.swapaxes(-1, -2).reshape(batch + (local_out * rest,) * 2)
        if result is None:
            result = term
        else:
            result += term
    return _reorder(hermitian(result), produced + untouched, after)


class _BoundChannel:
    def __init__(self, program, kernels, budget, batch):
        self.program = program
        self.k = kernels
        self.workspace_bytes = program._workspace(batch)
        budget = kernels.memory_limit(budget)
        require_bytes(self.workspace_bytes, budget, "Quantum channel program")
        self.operators = tuple(
            kernels.array(node.operators if kernels.device is None else node.operators.copy())
            for node in program._nodes
        )

    def forward(self, rho):
        for node, operators in zip(self.program._nodes, self.operators, strict=True):
            rho = _transform(
                self.k,
                rho,
                operators,
                node.before,
                node.selected,
                node.produced,
                node.untouched,
                node.after,
            )
        return _reorder(rho, self.program._final, self.program.output_registers)

    def backward(self, effects):
        effects = _reorder(effects, self.program.output_registers, self.program._final)
        for node, operators in zip(
            reversed(self.program._nodes), reversed(self.operators), strict=True
        ):
            effects = _transform(
                self.k,
                effects,
                adjoint(operators),
                node.after,
                node.produced,
                node.selected,
                node.untouched,
                node.before,
            )
        return effects


class QuantumChannelProgram:
    """A finite quantum process network with arbitrary local CPTP channels.

    Registers are tracked by name, not by fixed positions. Channels may join,
    split, prepare, discard, or change their dimensions, while other registers
    retain their correlations. Each step consumes only its named live inputs.
    By default unconsumed registers keep their relative order and new outputs
    are appended; supply output_order to choose the final tensor basis order.
    """

    def __init__(
        self,
        input_registers: Mapping[str, int],
        steps: Sequence[QuantumChannelStep],
        *,
        output_order: Sequence[str] | None = None,
        max_memory_mb: float | None = None,
    ):
        self._input_registers = live = _registers(input_registers)
        self._input_dim = _dim(live)
        self._budget = budget_bytes(max_memory_mb)
        self._max_dim = self.input_dim
        self._operator_bytes = 0
        self._nodes = []
        for step in steps:
            if not isinstance(step, QuantumChannelStep):
                raise ValidationError("Provide QuantumChannelStep objects.")
            names = dict(live)
            inputs = _as_tuple(step.inputs, "channel inputs")
            if any(not isinstance(name, str) or name not in names for name in inputs) or len(
                set(inputs)
            ) != len(inputs):
                raise ValidationError("Each step must consume distinct live registers.")
            selected = tuple((name, names[name]) for name in inputs)
            untouched = tuple(item for item in live if item[0] not in inputs)
            produced = _registers(step.outputs)
            if set(dict(produced)).intersection(dict(untouched)):
                raise ValidationError("A step cannot overwrite an unconsumed register.")
            before, after = live, untouched + produced
            din, dout = _dim(selected), _dim(produced)
            ops = _to_complex_array(step.kraus, "Kraus operators")
            if ops.ndim != 3 or ops.shape[1:] != (dout, din) or not len(ops):
                raise ValidationError(f"Expected Kraus operators of shape (rank, {dout}, {din}).")
            require_bytes(
                self._operator_bytes + 2 * ops.nbytes + 48 * din * din,
                self._budget,
                "Quantum channel validation",
            )
            if not np.isfinite(ops).all():
                raise ValidationError("Kraus operators must be finite.")
            gram = np.zeros((din, din), np.complex128)
            for op in ops:
                gram += op.conj().T @ op
            if not np.allclose(gram, np.eye(din), atol=1e-9, rtol=0):
                raise ValidationError("Kraus operators must define a trace-preserving channel.")
            ops = ops.copy()
            ops.flags.writeable = False
            self._operator_bytes += ops.nbytes
            self._max_dim = max(self._max_dim, _dim(after))
            self._nodes.append(_LocalChannel(before, after, selected, produced, untouched, ops))
            live = after
        self._nodes = tuple(self._nodes)
        self._final = live
        if output_order is not None:
            order = _as_tuple(output_order, "output order")
            if (
                any(not isinstance(name, str) for name in order)
                or len(order) != len(live)
                or set(order) != set(dict(live))
            ):
                raise ValidationError("Output order must contain every live register exactly once.")
            dimensions = dict(live)
            live = tuple((name, dimensions[name]) for name in order)
        self._output_registers = live
        self._output_dim = _dim(live)

    @property
    def input_registers(self) -> tuple[tuple[str, int], ...]:
        return self._input_registers

    @property
    def output_registers(self) -> tuple[tuple[str, int], ...]:
        return self._output_registers

    @property
    def input_dim(self) -> int:
        return self._input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def audit_dephasing_covariance(
        self, *, atol: float = 1e-9, max_memory_mb: float | None = None
    ) -> tuple[DephasingCovarianceReport, ...]:
        """Check E Δ_in = Δ_out E independently at each local CPTP stage.

        Δ is complete dephasing in the declared computational register
        basis. Report the Hilbert-Schmidt superoperator residual, not a
        diamond distance. This avoids assembling a global process matrix
        or Choi matrix and supports rectangular Kraus operators. Individual
        stage failure need not imply failure of the composed process, and
        passing does not certify coherent single-copy weight reuse or
        covariance under another symmetry (arXiv:2612.30114).
        """
        atol = float(atol)
        if not math.isfinite(atol) or atol < 0:
            raise ValidationError("atol must be finite and nonnegative.")
        budget = min(self._budget, budget_bytes(max_memory_mb))
        require_bytes(
            self._operator_bytes + 512 * len(self._nodes), budget, "Dephasing covariance audit"
        )
        reports = []
        for stage, node in enumerate(self._nodes):
            rank, dout, din = node.operators.shape
            d = max(din, dout)
            require_bytes(
                self._operator_bytes + 512 * len(self._nodes) + 64 * (d * d + rank * d),
                budget,
                "Local dephasing covariance audit",
            )
            # E_{aa,ij}, i != j: coherence converted to populations.
            incoming = math.fsum(
                _off_diagonal_gram_squared(node.operators[:, a, :]) for a in range(dout)
            )
            # E_{ab,ii}, a != b: populations converted to coherence.
            outgoing = math.fsum(
                _off_diagonal_gram_squared(node.operators[:, :, i]) for i in range(din)
            )
            reports.append(
                DephasingCovarianceReport(
                    stage,
                    tuple(name for name, _ in node.selected),
                    tuple(name for name, _ in node.produced),
                    math.sqrt(incoming),
                    math.sqrt(outgoing),
                    atol,
                )
            )
        return tuple(reports)

    def _workspace(self, batch):
        # Storage grows with the sum of local Kraus ranks, not their product.
        return 3 * self._operator_bytes + 160 * max(batch, 1) * self._max_dim**2

    def _bind(self, kernels, budget, batch=1):
        return _BoundChannel(self, kernels, min(budget, self._budget), batch)

    def evolve(self, state, *, backend: str = "auto") -> np.ndarray | LPDOState:
        """Apply the process to a dense state or a structured qubit input."""
        from ..sim.tensor_train import TensorTrainState

        if isinstance(state, (TensorTrainState, LPDOState)) or backend == "lpdo":
            if backend not in ("auto", "lpdo"):
                raise ValidationError("Structured inputs require backend='auto' or 'lpdo'.")
            return self.evolve_lpdo(state)
        kernels = DenseQuantumKernels(backend)
        program = self._bind(kernels, self._budget)
        return kernels.host(program.forward(kernels.array(_density(state, self.input_dim))))

    def evolve_lpdo(
        self,
        state,
        *,
        max_memory_mb: float | None = None,
        chi_max: int | None = None,
        kappa_max: int | None = None,
        max_discarded_weight: float | None = None,
        factorization_device: str | None = None,
    ) -> LPDOState:
        """Evolve a qubit MPS or LPDO through width-preserving local CPTP steps.

        Existing LPDO rank, truncation and device options are inherited unless
        overridden. The returned tensors follow the declared output register
        order. Input tensors are not modified. Use the dense interface for
        dimension-changing channels or higher-arity local steps.
        """
        from ._channel_lpdo import evolve_lpdo

        return evolve_lpdo(
            self,
            state,
            max_memory_mb=max_memory_mb,
            chi_max=chi_max,
            kappa_max=kappa_max,
            max_discarded_weight=max_discarded_weight,
            factorization_device=factorization_device,
        )

    def fit_local_records(
        self,
        records,
        *,
        readout_registers: Sequence[str],
        trainable_steps=None,
        iterations: int = 100,
        learning_rate: float = 1.0,
        tolerance: float = 1e-10,
        max_memory_mb: float | None = None,
        chi_max: int | None = None,
        kappa_max: int | None = None,
        max_discarded_weight: float | None = 1e-12,
        factorization_device: str | None = None,
    ) -> tuple[QuantumChannelProgram, QuantumChannelFitReport]:
        """Fit local target states while retaining the entire register as LPDO.

        Records supply MPS/LPDO inputs and normalized target states on the
        named readout subsystem. Projector parameter shifts through local
        Stinespring isometries differentiate the reduced-state objective.
        With truncation these gradients approximate the untruncated evolution;
        the report exposes the largest cumulative discarded weight over all
        forward evaluations. Tied stages use the sum of occurrence derivatives.
        """
        from ._channel_lpdo import fit_local_records

        return fit_local_records(
            self,
            records,
            readout_registers=readout_registers,
            trainable_steps=trainable_steps,
            iterations=iterations,
            learning_rate=learning_rate,
            tolerance=tolerance,
            max_memory_mb=max_memory_mb,
            chi_max=chi_max,
            kappa_max=kappa_max,
            max_discarded_weight=max_discarded_weight,
            factorization_device=factorization_device,
        )

    def fit_state_records(
        self,
        records,
        *,
        trainable_steps=None,
        iterations: int = 100,
        learning_rate: float = 1.0,
        tolerance: float = 1e-10,
        max_memory_mb: float | None = None,
        chi_max: int | None = None,
        kappa_max: int | None = None,
        max_discarded_weight: float | None = 1e-12,
        factorization_device: str | None = None,
    ) -> tuple[QuantumChannelProgram, QuantumChannelFitReport]:
        """Fit complete MPS/LPDO target states using Hilbert-Schmidt contractions.

        Both inputs and targets are structured states. Targets follow the
        declared output register order. Gradients use local Stinespring shifts
        and full-register overlaps rather than dense residual matrices.
        Memory depends on actual bond dimensions; the objective can become
        insensitive at very small purities or near floating-point precision.
        """
        from ._channel_lpdo import fit_local_records

        return fit_local_records(
            self,
            records,
            readout_registers=None,
            trainable_steps=trainable_steps,
            iterations=iterations,
            learning_rate=learning_rate,
            tolerance=tolerance,
            max_memory_mb=max_memory_mb,
            chi_max=chi_max,
            kappa_max=kappa_max,
            max_discarded_weight=max_discarded_weight,
            factorization_device=factorization_device,
        )

    def pullback(self, effects, *, backend: str = "auto") -> np.ndarray:
        """Apply the adjoint channel to a Hermitian observable or batch."""
        values = _to_complex_array(effects, "effects")
        if values.ndim < 2 or values.shape[-2:] != (self.output_dim,) * 2:
            raise ValidationError("Expected Hermitian effects on the output registers.")
        batch = math.prod(values.shape[:-2])
        kernels = DenseQuantumKernels(backend)
        if not batch:
            return np.empty(values.shape[:-2] + (self.input_dim,) * 2, np.complex128)
        program = self._bind(kernels, self._budget, batch)
        if not np.isfinite(values).all() or not np.allclose(
            values, adjoint(values), atol=1e-10, rtol=0
        ):
            raise ValidationError("Expected Hermitian effects on the output registers.")
        return kernels.host(program.backward(kernels.array(values)))

    def weight_state(self, step: int) -> np.ndarray:
        """Return the normalized Choi purification of a local channel's weights.

        Flattening follows the Kraus, output and input basis axes respectively.
        The channel is trace preserving, so this state has unit norm.
        """
        index = integer(step, "step")
        if index >= len(self._nodes):
            raise ValidationError("Select an existing channel step.")
        operators = self._nodes[index].operators
        require_bytes(self._operator_bytes + operators.nbytes, self._budget, "Channel weight state")
        return operators.ravel() / math.sqrt(operators.shape[-1])

    def fit_records(
        self,
        records,
        *,
        trainable_steps=None,
        iterations: int = 100,
        learning_rate: float = 1.0,
        tolerance: float = 1e-10,
        batch_size: int | None = None,
        backend: str = "auto",
    ) -> tuple[QuantumChannelProgram, QuantumChannelFitReport]:
        """Train user-defined local channels on paired input/target quantum states.

        Records is a callable returning a fresh iterable in the same order.
        A sequence of trainable step indices selects independent weights; a
        mapping from step index to label ties identical initial isometries.
        All stages train on the complex Stiefel manifold, preserving trace
        and positivity at each accepted update. Returns a new program and
        a loss history; the original process is not modified.
        """
        if backend == "lpdo":
            if batch_size is not None and integer(batch_size, "batch_size", 1) != 1:
                raise ValidationError("LPDO global training streams one record at a time.")
            return self.fit_state_records(
                records,
                trainable_steps=trainable_steps,
                iterations=iterations,
                learning_rate=learning_rate,
                tolerance=tolerance,
            )
        from ._channel_training import fit_program

        return fit_program(
            self,
            records,
            trainable_steps=trainable_steps,
            iterations=iterations,
            learning_rate=learning_rate,
            tolerance=tolerance,
            batch_size=batch_size,
            backend=backend,
        )

    def fit(
        self, states, targets, **options
    ) -> tuple[QuantumChannelProgram, QuantumChannelFitReport]:
        """Train on replayable statevector or density-matrix batches."""

        def records():
            try:
                yield from zip(states, targets, strict=True)
            except ValueError as exc:
                raise ValidationError("Provide one target for every training state.") from exc

        return self.fit_records(records, **options)
