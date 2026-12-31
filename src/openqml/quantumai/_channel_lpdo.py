"""Named-qubit process execution and structured state fitting through LPDO contractions."""

from __future__ import annotations

import copy
import hashlib
import math

import numpy as np

from ..errors import NumericalError, ResourceError, ValidationError, _as_tuple
from ..ir.core import integer
from ..ir.parameters import real
from ..sim._mps import _validate_mps_truncation_params
from ..sim._mps_trajectory import dense_fits
from ..sim.dense import _FIXED
from ..sim.tensor_train import TensorTrainState
from ._channel_validation import _density
from ._state_workspace import budget_bytes, require_bytes, state_bytes
from .channel_program import QuantumChannelFitReport, QuantumChannelProgram, QuantumChannelStep
from .lpdo import LPDOState


class _LPDOProgram:
    """Resolve logical register names to physical sites once, without global matrices."""

    def __init__(
        self,
        program,
        *,
        max_memory_mb=None,
        chi_max=None,
        kappa_max=None,
        max_discarded_weight=None,
        factorization_device=None,
        reserved_bytes=0,
    ):
        self.program = program
        self.budget = min(
            program._budget,
            budget_bytes(max_memory_mb) if max_memory_mb is not None else program._budget,
        )
        self.reserved = reserved_bytes + program._operator_bytes
        self.chi_max = None if chi_max is None else integer(chi_max, "chi_max", 1)
        self.kappa_max = None if kappa_max is None else integer(kappa_max, "kappa_max", 1)
        _, self.tolerance = _validate_mps_truncation_params(1, max_discarded_weight)
        self.device = factorization_device
        self.width = len(program.input_registers)
        if not self.width or any(dim != 2 for _, dim in program.input_registers):
            raise ValidationError("LPDO execution requires a nonempty register of qubits.")
        positions = {name: i for i, (name, _) in enumerate(program.input_registers)}
        stages = []
        for node in program._nodes:
            if (
                not 1 <= len(node.selected) <= 2
                or len(node.selected) != len(node.produced)
                or any(dim != 2 for _, dim in node.produced)
            ):
                raise ValidationError(
                    "LPDO execution supports width-preserving one- and two-qubit channel steps."
                )
            wires = tuple(positions.pop(name) for name, _ in node.selected)
            positions.update((name, q) for (name, _), q in zip(node.produced, wires, strict=True))
            stages.append(wires)
        self.stages = tuple(stages)
        self.positions = positions
        self.operators = tuple(node.operators for node in program._nodes)
        self.output_order = tuple(positions[name] for name, _ in program.output_registers)

    def _sites(self, source):
        if isinstance(source, LPDOState):
            if source.num_qubits != self.width:
                raise ValidationError("Input LPDO width does not match the process.")
            return source.tensors
        if isinstance(source, TensorTrainState):
            if source.n_sites != self.width or any(d != 2 for d in source.phys_dims):
                raise ValidationError("Input tensor train must match the process qubit register.")
            return source.cores
        raise ValidationError("Provide an LPDOState or a qubit TensorTrainState.")

    def start(self, source):
        sites = self._sites(source)
        limit = self.budget
        if isinstance(source, LPDOState):
            limit = min(limit, source._budget)
        available = limit - self.reserved - state_bytes(sites)
        require_bytes(1024 * self.width, available, "LPDO process workspace")
        if isinstance(source, TensorTrainState):
            return LPDOState.from_mps(
                source,
                chi_max=self.chi_max,
                kappa_max=self.kappa_max,
                max_discarded_weight=self.tolerance,
                factorization_device="cpu" if self.device is None else self.device,
                max_memory_mb=available / 2**20,
            )
        # Preserve the existing canonical center and purification; do not
        # reconstruct the input through a dense state or alter its tensors.
        state = copy.copy(source)
        state._budget = available
        state.chi_max = source.chi_max if self.chi_max is None else self.chi_max
        state.kappa_max = source.kappa_max if self.kappa_max is None else self.kappa_max
        state.max_discarded_weight = (
            source.max_discarded_weight if self.tolerance is None else self.tolerance
        )
        state.factorization_device = (
            source.factorization_device if self.device is None else self.device
        )
        if any(
            (state.chi_max is not None and max(t.shape[0], t.shape[-1]) > state.chi_max)
            or (state.kappa_max is not None and t.shape[2] > state.kappa_max)
            for t in sites
        ):
            raise ValidationError("Input LPDO exceeds the requested bond or purification rank cap.")
        require_bytes(state_bytes(sites), available, "LPDO input copy")
        state.tensors = [a.copy() for a in sites]
        return state

    def run(self, source, operators=None, *, override=None):
        state = self.start(source)
        ops = self.operators if operators is None else operators
        for i, (wires, matrices) in enumerate(zip(self.stages, ops, strict=True)):
            if override is not None and override[0] == i:
                matrices = override[1]
            if len(matrices) == 1:
                state.apply_unitary(wires, matrices[0])
            else:
                state.apply_kraus(wires, matrices)
        return state

    def ordered(self, source, operators=None, *, override=None, restore_budget=True):
        state = self.run(source, operators, override=override)
        # Relabeling at each stage is free. Only the public output order may
        # require physical swaps; local readout can contract mapped sites directly.
        current = list(range(self.width))
        inverse = current.copy()
        for target, desired in enumerate(self.output_order):
            position = inverse[desired]
            if target == position:
                continue
            state.apply_unitary((target, position), _FIXED["swap"])
            displaced = current[target]
            current[target], current[position] = desired, displaced
            inverse[desired], inverse[displaced] = target, position
        if restore_budget:
            state._budget = (
                min(self.budget, source._budget) if isinstance(source, LPDOState) else self.budget
            )
        return state

    def readout_wires(self, registers):
        names = _as_tuple(registers, "readout registers")
        if (
            not names
            or any(not isinstance(name, str) or name not in self.positions for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValidationError("Readout registers must name distinct live output qubits.")
        return names, tuple(self.positions[name] for name in names)


def evolve_lpdo(program, source, **options):
    return _LPDOProgram(program, **options).ordered(source)


def _projector_gradient(weight, response):
    """Hermitian generator of the directional derivative on the Stinespring isometry.

    Projector rotations have eigenvalue gap 1, so the two shifts +/-pi/2
    give an exact derivative of a *linear* readout in the absence of truncation.
    Only a single occurrence of a tied channel may be shifted at a time.
    """
    v = weight.reshape(-1, weight.shape[-1])
    rows = v.shape[0]
    gradient = np.zeros((rows, rows), dtype=complex)

    def derivative(direction):
        projected = direction[:, None] * (direction.conj() @ v)[None, :]
        return response(
            (v + (1j - 1) * projected).reshape(weight.shape),
            (v + (-1j - 1) * projected).reshape(weight.shape),
        )

    direction = np.zeros(rows, dtype=complex)
    for i in range(rows):
        direction[i] = 1
        gradient[i, i] = derivative(direction)
        direction[i] = 0
    s = 1 / math.sqrt(2)
    for i in range(rows):
        for j in range(i + 1, rows):
            half = (gradient[i, i].real + gradient[j, j].real) / 2
            direction[i], direction[j] = s, s
            re = derivative(direction) - half
            direction[j] = 1j * s
            im = half - derivative(direction)
            gradient[i, j] = re + 1j * im
            gradient[j, i] = re - 1j * im
            direction[i] = direction[j] = 0
    return gradient


class _LocalTraining:
    def __init__(self, program, records, registers, specification, options):
        from ._channel_training import _groups

        if not callable(records):
            raise ValidationError(
                "Provide a callable yielding the same paired states on each pass."
            )
        self.program, self.records = program, records
        self.groups = _groups(program, specification)
        initial = tuple(program._nodes[g[0]].operators for g in self.groups)
        self.index = {i: g for g, group in enumerate(self.groups) for i in group}
        self.execution = _LPDOProgram(program, **options)
        self.global_target = registers is None
        if self.global_target:
            self.names = tuple(name for name, _ in program.output_registers)
            self.wires = None
            self.dim = None
            target_workspace = 0
        else:
            self.names, self.wires = self.execution.readout_wires(registers)
            if not dense_fits(2 * len(self.wires), self.execution.budget, copies=16):
                raise ResourceError("Local target density exceeds the training memory budget.")
            self.dim = 1 << len(self.wires)
            target_workspace = 256 * self.dim**2
        # Stinespring gradients are local. Global targets use only resident
        # LPDO cores and bond-dependent overlap workspaces.
        fixed = (
            16 * program._operator_bytes
            + 256 * sum((w.shape[0] * w.shape[1]) ** 2 for w in initial)
            + target_workspace
        )
        require_bytes(fixed, self.execution.budget, "LPDO structured channel training")
        self.execution.reserved += fixed
        self.weights = tuple(w.copy() for w in initial)
        self.signature = None
        self.samples = self.evaluations = 0
        self.max_loss = 0.0

    def operators(self, weights):
        return tuple(
            weights[self.index[i]] if i in self.index else node.operators
            for i, node in enumerate(self.program._nodes)
        )

    def evaluate(self, source, operators, override=None):
        if self.global_target:
            state = self.execution.ordered(
                source, operators, override=override, restore_budget=False
            )
        else:
            state = self.execution.run(source, operators, override=override)
        prior = source.discarded_weight if isinstance(source, LPDOState) else 0.0
        self.max_loss = max(self.max_loss, max(0.0, state.discarded_weight - prior))
        self.evaluations += 1
        return state if self.global_target else state.reduced_density_matrix(self.wires)

    @staticmethod
    def _fingerprint(digest, arrays):
        for a in arrays:
            digest.update(str((a.shape, a.dtype.str)).encode())
            digest.update(np.ascontiguousarray(a))

    def _global_record(self, source, target, operators, gradients, weights, digest, cores):
        execution = self.execution
        target_cores = execution._sites(target)
        original_reserve = execution.reserved
        original_budget = execution.budget
        if isinstance(target, LPDOState):
            execution.budget = min(execution.budget, target._budget)
        execution.reserved += state_bytes(target_cores)
        try:
            require_bytes(
                execution.reserved + 2 * state_bytes(cores),
                execution.budget,
                "LPDO global training records",
            )
            self._fingerprint(digest, (*cores, *target_cores))
            # The target is in the declared output register order. Keep a
            # separate immutable reference to its purified representation.
            if isinstance(target, TensorTrainState):
                available = execution.budget - execution.reserved - state_bytes(cores)
                require_bytes(1024 * execution.width, available, "LPDO target conversion")
                target = LPDOState.from_mps(
                    target,
                    max_memory_mb=available / 2**20,
                    factorization_device="cpu" if execution.device is None else execution.device,
                )
                execution.reserved += state_bytes(target.tensors)
            else:
                target = copy.copy(target)
                target._budget = execution.budget
            rho = self.evaluate(source, operators)
            target._budget = min(target._budget, rho._budget)
            pp, tt, pt = rho.purity(), target.purity(), rho.hilbert_schmidt_overlap(target)
            loss = math.fsum((pp, tt, -2 * pt)) / 2
            # Cancellation near identical states can yield a negative value
            # consistent with floating-point rounding. Do not mask larger errors.
            scale = max(pp, tt, pt, np.finfo(float).tiny)
            if loss < -64 * execution.width * np.finfo(float).eps * scale:
                raise NumericalError("LPDO global Hilbert-Schmidt loss became negative.")
            if gradients is None:
                return max(0.0, loss)
            execution.reserved += state_bytes(rho.tensors)

            def linear_value(shifted):
                return rho.hilbert_schmidt_overlap(shifted) - target.hilbert_schmidt_overlap(
                    shifted
                )

            for stage, group in self.index.items():

                def response(plus, minus, stage=stage):
                    # The two shifted states never coexist. Differentiate the
                    # linearized loss, not the squared shifted losses.
                    a = linear_value(self.evaluate(source, operators, (stage, plus)))
                    b = linear_value(self.evaluate(source, operators, (stage, minus)))
                    return (a - b) / 2

                gradients[group] += _projector_gradient(weights[group], response)
            return max(0.0, loss)
        finally:
            execution.reserved = original_reserve
            execution.budget = original_budget

    def _local_record(self, source, target, operators, gradients, weights, digest, cores):
        require_bytes(
            self.execution.reserved + 2 * state_bytes(cores),
            self.execution.budget,
            "LPDO local training records",
        )
        target = _density(target, self.dim)
        self._fingerprint(digest, (*cores, target))
        residual = self.evaluate(source, operators) - target
        if gradients is not None:
            for stage, group in self.index.items():

                def response(plus, minus, stage=stage):
                    a = self.evaluate(source, operators, (stage, plus))
                    b = self.evaluate(source, operators, (stage, minus))
                    return float(np.vdot(residual, a - b).real) / 2

                gradients[group] += _projector_gradient(weights[group], response)
        return float(np.vdot(residual, residual).real) / 2

    def objective(self, weights, *, differentiate):
        operators = self.operators(weights)
        gradients = (
            [np.zeros((w.shape[0] * w.shape[1],) * 2, dtype=complex) for w in weights]
            if differentiate
            else None
        )
        count, loss = 0, 0.0
        digest = hashlib.sha256()
        record_objective = self._global_record if self.global_target else self._local_record
        for record in self.records():
            try:
                source, target = record
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "Each record must contain a structured input and target."
                ) from exc
            cores = self.execution._sites(source)
            loss += record_objective(source, target, operators, gradients, weights, digest, cores)
            count += 1
        if not count:
            raise ValidationError("Provide nonempty quantum state training records.")
        signature = digest.digest()
        if self.signature is not None and (signature != self.signature or count != self.samples):
            raise ValidationError("Training records changed between optimization passes.")
        self.signature, self.samples = signature, count
        loss /= count
        if not math.isfinite(loss):
            raise NumericalError("Non-finite LPDO structured channel training loss.")
        return loss, None if gradients is None else tuple(g / count for g in gradients)

    def trained_program(self, weights):
        steps = [
            QuantumChannelStep(
                tuple(name for name, _ in node.selected), dict(node.produced), matrices
            )
            for node, matrices in zip(self.program._nodes, self.operators(weights), strict=True)
        ]
        return QuantumChannelProgram(
            dict(self.program.input_registers),
            steps,
            output_order=tuple(name for name, _ in self.program.output_registers),
            max_memory_mb=self.program._budget / 2**20,
        )


def fit_local_records(
    program,
    records,
    *,
    readout_registers,
    trainable_steps,
    iterations,
    learning_rate,
    tolerance,
    **options,
):
    iterations = integer(iterations, "iterations", 0)
    learning_rate, tolerance = real(learning_rate), real(tolerance)
    if learning_rate <= 0 or tolerance < 0:
        raise ValidationError("Learning rate must be positive and tolerance nonnegative.")
    model = _LocalTraining(program, records, readout_registers, trainable_steps, options)
    weights = model.weights
    loss, gradients = model.objective(weights, differentiate=iterations > 0)
    history = [loss]
    converged = loss <= tolerance
    for _ in range(iterations):
        if converged:
            break
        norm2 = sum(float(np.vdot(g, g).real) for g in gradients)
        if not math.isfinite(norm2):
            raise NumericalError("Non-finite local channel gradient.")
        if norm2 <= tolerance**2:
            converged = True
            break
        # Move along a local unitary orbit. This is an exact CPTP retraction
        # regardless of the learning rate. Factorization is only on local rows.
        spectra = [np.linalg.eigh(g) for g in gradients]
        step = learning_rate
        accepted = False
        while step > np.finfo(float).eps * max(1.0, learning_rate):
            candidate = tuple(
                ((u * np.exp(-1j * step * s)) @ (u.conj().T @ w.reshape(-1, w.shape[-1]))).reshape(
                    w.shape
                )
                for w, (s, u) in zip(weights, spectra, strict=True)
            )
            value, _ = model.objective(candidate, differentiate=False)
            if value <= loss - 0.1 * step * norm2:
                accepted = True
                break
            step /= 2
        if not accepted:
            break
        improvement = loss - value
        weights = candidate
        history.append(value)
        converged = value <= tolerance or improvement <= tolerance * max(1.0, loss)
        loss = value
        if not converged and len(history) <= iterations:
            loss, gradients = model.objective(weights, differentiate=True)
    report = QuantumChannelFitReport(
        tuple(history),
        model.samples,
        len(history) - 1,
        converged,
        "lpdo",
        model.groups,
        model.names,
        model.max_loss,
        model.evaluations,
        "global_state" if model.global_target else "local_state",
    )
    return model.trained_program(weights), report
