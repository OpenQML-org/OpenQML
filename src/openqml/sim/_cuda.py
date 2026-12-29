"""Lazy CUDA readouts with shared topologies and bounded native tensor batches."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from importlib.util import find_spec
from threading import RLock

import numpy as np

from ..compute.kernel import _torch_capturing, memory_budget
from ..errors import BackendError, ConversionError, ResourceError, ValidationError, _require_choice
from ..interop._parameter_batches import CircuitCache, binding_matrix, parameter_batches
from ..ir.core import UNITARY_GATES
from ..ir.parameters import _checked, _ParameterColumns
from ..runtime.backends import BackendCapabilities


def _fp32_angles(values):
    limit = np.finfo(np.float32).max
    if not np.isfinite(values).all() or np.any(np.abs(values) > limit):
        raise ValidationError("Circuit parameter exceeds the GPU working precision.")
    large = np.abs(values) > 4 * math.pi
    if not large.any():
        return values
    values = (
        values.copy()
        if np.issubdtype(values.dtype, np.floating)
        else np.array(values, dtype=np.float64, copy=True)
    )
    half = values[large] * 0.5
    values[large] = 2 * np.arctan2(np.sin(half), np.cos(half))
    return values


def _reducible_fp32_parameters(circuit):
    """Return parameters whose every circuit occurrence is an integer-scaled unitary angle."""
    reducible = set(circuit.parameters)
    if not reducible:
        return frozenset()

    def visit_expr(value, *, unitary: bool):
        if not value.parameters:
            return
        if not unitary or value.op is not None:
            reducible.difference_update(value.parameters)
            return
        for name, coeff in value.terms:
            if name in reducible and (not math.isfinite(coeff) or coeff != math.trunc(coeff)):
                reducible.discard(name)

    def visit_block(body):
        for op in body.operations:
            is_unitary = op.name in UNITARY_GATES
            for param in op.params:
                visit_expr(param, unitary=is_unitary)
            for child in op.blocks:
                visit_block(child)
        visit_expr(body.global_phase, unitary=True)

    visit_block(circuit)
    return frozenset(reducible)


def _fp32_binding_value(value, torch, *, reduce_angle: bool = True):
    """Validate range/finiteness and optionally reduce one binding angle for float32 kernels."""
    value = _checked(np.asarray(value) if isinstance(value, (list, tuple)) else value)
    limit = float(np.finfo(np.float32).max)
    if isinstance(value, torch.Tensor):
        if not _torch_capturing(value):
            if not bool(torch.isfinite(value).all()) or not bool((torch.abs(value) <= limit).all()):
                raise ValidationError("Circuit parameter exceeds the GPU working precision.")
            if not reduce_angle:
                return value
            work = value if value.dtype == torch.float64 else value.to(dtype=torch.float64)
            large = torch.abs(work) > 4 * math.pi
            if not bool(large.any()):
                return value
            half = work * 0.5
            reduced = 2.0 * torch.atan2(torch.sin(half), torch.cos(half))
            return torch.where(large, reduced, work)
        if not reduce_angle:
            return value
        work = value if value.dtype == torch.float64 else value.to(dtype=torch.float64)
        half = work * 0.5
        reduced = 2.0 * torch.atan2(torch.sin(half), torch.cos(half))
        return torch.where(torch.abs(work) > 4 * math.pi, reduced, work)
    arr = np.asarray(value)
    if reduce_angle:
        return _fp32_angles(arr)
    if not np.isfinite(arr).all() or np.any(np.abs(arr) > limit):
        raise ValidationError("Circuit parameter exceeds the GPU working precision.")
    return arr


def _fp32_bindings(bindings, torch, *, reducible=None):
    return {
        name: _fp32_binding_value(
            value, torch, reduce_angle=(True if reducible is None else name in reducible)
        )
        for name, value in bindings.items()
    }


def _fp32_circuit(circuit, *, allow_parameters: bool = False):
    """Reduce constant rotation angles before copying them into float32 state kernels."""
    if circuit.parameters and not allow_parameters:
        raise ValidationError("GPU precision conversion requires a fully bound circuit.")
    limit = float(np.finfo(np.float32).max)

    def angle(value):
        if value.parameters:
            return value
        original = value.constant if value.op is None else value.evaluate({})
        if not math.isfinite(original) or abs(original) > limit:
            raise ValidationError("Circuit parameter exceeds the GPU working precision.")
        if abs(original) <= 4 * math.pi:
            return value
        half = original * 0.5
        return 2 * math.atan2(math.sin(half), math.cos(half))

    def block(body):
        operations = []
        for op in body.operations:
            params = tuple(map(angle, op.params)) if op.name in UNITARY_GATES else op.params
            children = tuple(map(block, op.blocks)) if op.blocks else op.blocks
            operations.append(
                op
                if params == op.params and children == op.blocks
                else replace(op, params=params, blocks=children)
            )
        phase = angle(body.global_phase)
        if tuple(operations) == body.operations and phase == body.global_phase:
            return body
        return replace(body, operations=tuple(operations), global_phase=phase)

    return block(circuit)


def _native_parameter_matrix(bindings, start, stop, like, names=None, reducible=None):
    """Stage one packed host buffer per chunk instead of one transfer per gate."""
    import torch

    names = tuple(bindings) if names is None else tuple(names)
    if not names:
        return torch.empty((stop - start, 0), device=like.device, dtype=like.dtype)
    values = (
        binding_matrix(bindings)[start:stop]
        if names == tuple(bindings)
        else np.stack([bindings[name][start:stop] for name in names], axis=-1)
    )
    if like.dtype in (torch.float16, torch.bfloat16, torch.float32) and reducible:
        if all(name in reducible for name in names):
            values = _fp32_angles(values)
        elif any(name in reducible for name in names):
            values = np.array(values, dtype=np.float64, copy=True)
            for idx, name in enumerate(names):
                if name in reducible:
                    values[:, idx] = _fp32_angles(values[:, idx])
    host = torch.from_numpy(np.ascontiguousarray(values))
    return host.to(device=like.device, dtype=like.dtype, non_blocking=True)


def _native_parameters(bindings, start, stop, like, reducible=None):
    if not bindings:
        return {}
    packed = _native_parameter_matrix(bindings, start, stop, like, reducible=reducible)
    return _ParameterColumns((name, packed[:, i]) for i, name in enumerate(bindings))


def _draw_born_indices(probabilities, shots, generator):
    import torch

    probs = probabilities.to(torch.float64)
    total = probs.sum(dim=-1, keepdim=True)
    if not bool(
        (
            torch.isfinite(probs).all(dim=-1)
            & (probs >= 0).all(dim=-1)
            & torch.isfinite(total.squeeze(-1))
            & (total.squeeze(-1) > 0)
        ).all()
    ):
        raise BackendError(
            "CUDA sampling requires finite, nonnegative probabilities with positive mass in each "
            "row."
        )
    if probs.shape[-1] <= 1 << 24:
        normed = probs / total
        if normed.ndim > 2:
            batch_shape = normed.shape[:-1]
            flat = normed.reshape(-1, normed.shape[-1])
            drawn = torch.multinomial(flat, shots, replacement=True, generator=generator)
            return drawn.reshape(*batch_shape, shots)
        return torch.multinomial(normed, shots, replacement=True, generator=generator)
    cdf = probs.cumsum(dim=-1)
    draws = torch.rand(
        (*cdf.shape[:-1], shots), dtype=cdf.dtype, device=cdf.device, generator=generator
    )
    draws = torch.minimum(draws * total, torch.nextafter(total, torch.zeros_like(total)))
    return torch.searchsorted(cdf, draws, right=True).clamp_max_(probs.shape[-1] - 1)


def _cuda_native_context(backend):
    import torch

    device = getattr(backend, "device", None)
    target = device if str(device).startswith("cuda") else "cuda"
    available = getattr(getattr(torch, "cuda", None), "is_available", None)
    try:
        ok = callable(available) and bool(available())
        if ok and ":" in target:
            ok = int(target.split(":")[1]) < torch.cuda.device_count()
    except (RuntimeError, OSError, ValueError):
        ok = False
    if not ok:
        raise ResourceError("CUDA is unavailable; install a CUDA-enabled Torch runtime.")
    precision = getattr(backend, "precision", None)
    return torch.empty(
        (),
        device=target,
        dtype=torch.float32 if precision == "float32" else torch.float64,
    )


def _backend_state_itemsize(backend):
    while hasattr(backend, "backend") and not isinstance(backend, CUDABackend):
        backend = backend.backend
    return backend._state_itemsize if isinstance(backend, CUDABackend) else 16


def _terminal_unitary(circuit):
    operations = tuple(op for op in circuit.operations if op.name != "classical_set")
    if len(operations) != len(circuit.operations):
        circuit = replace(circuit, operations=operations)
    try:
        return circuit.unitary_part()
    except ValidationError:
        return None


def _sample_layout(circuit):
    width = circuit.num_qubits
    if not circuit.has_classical_outputs:
        return None, (1 << width) - 1
    sources = ["0"] * circuit.num_clbits
    for op in circuit.operations:
        if op.name == "measure":
            sources[op.clbits[0]] = width - 1 - op.qubits[0]
        elif op.name == "classical_set":
            sources[op.clbits[0]] = str(int(op.params[0].constant))
    mask = sum(1 << bit for bit in set(sources) if isinstance(bit, int))
    return sources, mask


def _sample_density(circuit, shots, generator, like, options):
    import torch

    from .density import _simulate

    if like.dtype == torch.float32:
        circuit = _fp32_circuit(circuit)
    record = circuit.has_classical_outputs
    states, _, _ = _simulate(
        circuit,
        backend="torch",
        like=like,
        max_qubits=options.max_qubits,
        max_memory_mb=options.max_memory_mb,
        max_branches=options.max_branches,
        retain_classical=record,
    )
    dimension = 1 << circuit.num_qubits
    if record:
        keys = tuple(states)
        probabilities = torch.stack(
            [value.reshape(dimension, dimension).diagonal().real.sum() for value in states.values()]
        )
    else:
        probabilities = sum(states.values()).reshape(dimension, dimension).diagonal().real
    probabilities = probabilities.clamp_min(0)
    del states
    indices = _draw_born_indices(probabilities, shots, generator)
    totals = torch.stack(torch.unique(indices, return_counts=True), dim=-1).cpu().tolist()
    if record:
        return {
            "".join("1" if bit in keys[i] else "0" for bit in range(circuit.num_clbits)): count
            for i, count in totals
        }
    return {format(i, f"0{circuit.num_qubits}b"): count for i, count in totals}


@dataclass(frozen=True)
class CUDABackend:
    name: str = "gpu"
    precision: str = "float64"
    device: str | None = None
    compile_mode: str | None = None
    capabilities: BackendCapabilities = field(
        default_factory=lambda: BackendCapabilities(
            native_expectations=True,
            native_sampling=True,
            density_matrix=True,
            channels=True,
            reset=True,
            classical_control=True,
            classical_writes=True,
            mid_circuit_measurements=True,
            measurement_expectations=True,
            deterministic_expectations=True,
            exact_expectations=True,
            device_type="GPU",
        )
    )
    _cache: object = field(default_factory=lambda: CircuitCache(16), repr=False, compare=False)
    _compiled: object = field(default_factory=lambda: CircuitCache(8), repr=False, compare=False)

    def __post_init__(self):
        _require_choice(self.precision, ("float32", "float64"), "precision")
        if self.compile_mode is not None:
            _require_choice(
                self.compile_mode,
                ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
                "compile_mode",
            )
        if self.device is not None and (
            not isinstance(self.device, str)
            or re.fullmatch(r"cuda(?::[0-9]+)?", self.device) is None
        ):
            raise ValidationError("device must be None, 'cuda' or 'cuda:<index>'.")
        if self.device is not None and ":" in self.device:
            object.__setattr__(self, "device", f"cuda:{int(self.device.split(':')[1])}")

    def clear_cache(self):
        """Release prepared plans and instance-owned native compiled callables."""
        self._cache.clear()
        self._compiled.clear()

    def execution_info(self):
        """Describe OpenQML algorithms and their external tensor/codegen runtime."""
        return {
            "engine": "openqml-tensor",
            "algorithm_owner": "OpenQML",
            "kernel_provider": "openqml / pytorch",
            "local_gate_kernel": "openqml",
            "local_gate_codegen": "triton",
            "local_gate_max_wires": 3,
            "local_gate_matrix_vjp": "strided_spectator_and_broadcast_reduction",
            "diagonal_run_kernel": "masked_phase_product_with_tiled_vjp",
            "statevector_pauli_readout": "hermitian_pair_reduction_and_vjp",
            "tensor_runtime": "pytorch",
            "tensor_contraction_kernel": "openqml",
            "native_kernel_requirements": "NVIDIA SM80+, Triton 3.4+, eligible eager tensors",
            "fallback_kernel_provider": "pytorch",
            "device": self.device or "cuda",
            "precision": self.precision,
            "compiler": "torchinductor" if self.compile_mode is not None else None,
            "compile_mode": self.compile_mode,
            "execution_verified": False,
        }

    def _compiled_readout(self, plan, rows, like):
        from ..compute.kernel import get_compute_kernel
        from .dense import _TensorOps
        from .pauli import _evaluate_program

        kernel = get_compute_kernel()
        key = plan, rows, str(like.device), like.dtype, self.compile_mode, kernel

        def prepare():
            names, ops = plan.active_parameters, _TensorOps("torch", like)

            def evaluate(packed):
                local = {name: packed[:, i] for i, name in enumerate(names)}
                return _evaluate_program(
                    plan._nodes, plan._roots, local, ops, (rows,), program=plan._program
                )

            function = kernel.compile(
                evaluate, backend="torch", fullgraph=True, dynamic=False, mode=self.compile_mode
            )
            return function, RLock(), names

        return self._compiled.get(key, prepare)

    def _like(self):
        return _cuda_native_context(self)

    @property
    def _state_itemsize(self):
        return 8 if self.precision == "float32" else 16

    def is_available(self):
        try:
            if find_spec("torch") is None:
                return False
            import torch
        except (ImportError, OSError, ValueError):
            return False

        available = getattr(getattr(torch, "cuda", None), "is_available", None)
        try:
            return (
                callable(available)
                and bool(available())
                and (
                    self.device is None
                    or ":" not in self.device
                    or int(self.device.split(":")[1]) < torch.cuda.device_count()
                )
            )
        except (RuntimeError, OSError, ValueError):
            return False

    def _options(self, options):
        if not self.is_available():
            raise ResourceError("CUDA is unavailable; install a CUDA-enabled Torch runtime.")
        import torch

        try:
            free, _ = torch.cuda.mem_get_info(self.device)
        except Exception as exc:
            raise ResourceError("CUDA memory admission is unavailable.") from exc
        budget = min(memory_budget(options.max_memory_mb), free / (2 * 2**20))
        if budget <= 0:
            raise ResourceError("No free CUDA working memory.")
        return replace(options, max_memory_mb=budget)

    def _readout(self, prototype, observables, options):
        from .components import ComponentPlan
        from .pauli import PauliPlan

        budget = memory_budget(options.max_memory_mb)
        fraction, power = math.frexp(budget)
        bucket = math.ldexp(math.floor(fraction * 32) / 32, power)

        def compile_readout(limit):
            if not prototype.has_effects:
                try:
                    return PauliPlan(prototype, observables, max_memory_mb=limit)
                except (ResourceError, ConversionError):
                    pass
            try:
                return ComponentPlan(
                    prototype,
                    observables,
                    max_qubits=options.max_qubits,
                    max_memory_mb=limit,
                    max_branches=options.max_branches,
                )
            except ResourceError:
                if prototype.has_effects:
                    raise
                from ..compute._contraction import TensorNetworkPlan

                return TensorNetworkPlan(prototype, observables, max_memory_mb=limit)

        branch_key = options.max_branches if prototype.has_effects else None
        key = (prototype, tuple(observables), options.max_qubits, branch_key)
        try:
            return self._cache.get((*key, bucket), lambda: compile_readout(bucket))
        except ResourceError:
            if bucket == budget:
                raise
            return self._cache.get((*key, budget), lambda: compile_readout(budget))

    def admit(self, task, circuits, observables, *, options):
        options = self._options(options)
        if task == "expectations":
            from .batch import _observables

            observables = _observables(observables, circuits, allow_sparse=False)
            if 8 * len(circuits) * len(observables) > memory_budget(options.max_memory_mb) * 2**20:
                raise ResourceError("GPU readout output exceeds max_memory_mb.")
            if any(circuit.parameters for circuit in circuits):
                for circuit in circuits:
                    self._readout(circuit, observables, options)
                return
            for _, prototype, _ in parameter_batches(circuits, options.max_memory_mb):
                self._readout(prototype, observables, options)
            return
        from .dense import _resource_check

        for circuit in circuits:
            pure = _terminal_unitary(circuit) if task == "sampling" else circuit
            if task == "density" or pure is None:
                from .density import _resource_check as density_check
                from .planning import plan_density

                branches = plan_density(
                    circuit,
                    max_branches=options.max_branches,
                    retain_classical=task == "sampling" and circuit.has_classical_outputs,
                ).peak_branches
                density_check(circuit, options.max_qubits, options.max_memory_mb, branches=branches)
            else:
                _resource_check(
                    pure, options.max_qubits, options.max_memory_mb, itemsize=self._state_itemsize
                )

    def expectations_batch(self, circuits, observables, *, options):
        import torch

        from .batch import _observables

        observables = _observables(observables, circuits, allow_sparse=False)
        options = self._options(options)
        shape = len(circuits), len(observables)
        budget = int(memory_budget(options.max_memory_mb) * 2**20)
        output_bytes = 8 * shape[0] * shape[1]
        if output_bytes > budget:
            raise ResourceError("GPU readout output exceeds max_memory_mb.")
        if shape[0] == 0:
            return np.empty(shape)
        like = self._like()
        staging_bytes = output_bytes + 8 * shape[0]
        resident = self.compile_mode is None and staging_bytes <= budget // 8
        if resident:
            output = torch.empty(shape, dtype=torch.float64, device=like.device)
            options = replace(options, max_memory_mb=(budget - staging_bytes) / 2**20)
        else:
            output = np.empty(shape)
        with torch.no_grad():
            for rows, prototype, bindings in parameter_batches(circuits, options.max_memory_mb):
                plan = self._readout(prototype, observables, options)
                per_row = getattr(plan, "working_bytes", None)
                if per_row is None:
                    per_row = 8 * (len(plan._nodes) + 8)
                per_row += 8 * len(bindings) + 64 * len(observables)
                chunk = max(
                    1, int(memory_budget(options.max_memory_mb) * 2**20) // (2 * max(1, per_row))
                )
                if resident:
                    indices = torch.as_tensor(rows, dtype=torch.int64, device=like.device)
                for start in range(0, len(rows), chunk):
                    selected = rows[start : start + chunk]
                    from .pauli import PauliPlan

                    if self.compile_mode is not None and isinstance(plan, PauliPlan):
                        function, lock, names = self._compiled_readout(plan, len(selected), like)
                        # CUDA graph outputs may alias graph-owned buffers. Keep staging,
                        # execution and the blocking host snapshot in the same critical section.
                        if len(names) < len(bindings):
                            active_set = set(names)
                            limit = (
                                float(torch.finfo(torch.float32).max)
                                if like.dtype in (torch.float16, torch.bfloat16, torch.float32)
                                else None
                            )
                            for name, values_col in bindings.items():
                                if name in active_set:
                                    continue
                                for val in values_col[start : start + len(selected)]:
                                    fval = float(val)
                                    if not math.isfinite(fval):
                                        raise ValidationError("Circuit parameters must be finite.")
                                    if limit is not None and abs(fval) > limit:
                                        raise ValidationError(
                                            "Circuit parameter exceeds the GPU working precision."
                                        )
                        reducible = _reducible_fp32_parameters(prototype)
                        with lock:
                            packed = _native_parameter_matrix(
                                bindings,
                                start,
                                start + len(selected),
                                like,
                                names,
                                reducible=reducible,
                            )
                            output[list(selected)] = function(packed).cpu().numpy()
                        continue
                    reducible = _reducible_fp32_parameters(prototype)
                    parameters = _native_parameters(
                        bindings, start, start + len(selected), like, reducible=reducible
                    )
                    values = plan.evaluate(
                        parameters, backend="torch", like=like, batch_shape=(len(selected),)
                    )
                    if resident:
                        output.index_copy_(
                            0, indices[start : start + len(selected)], values.to(output.dtype)
                        )
                    else:
                        output[list(selected)] = values.cpu().numpy()
        return output.cpu().numpy() if resident else output

    def _state(self, circuit, bindings, batch_shape, like, options, *, fusion=True):
        import torch

        from .dense import statevector

        if like.dtype == torch.float32:
            circuit = _fp32_circuit(circuit, allow_parameters=True)
            if isinstance(bindings, Mapping) and type(bindings) is not _ParameterColumns:
                bindings = _fp32_bindings(
                    bindings, torch, reducible=_reducible_fp32_parameters(circuit)
                )
        return statevector(
            circuit,
            bindings,
            backend="torch",
            like=like,
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
            batch_shape=batch_shape,
            fusion=fusion,
        )

    def _state_batches(self, circuits, like, options, *, extra_bytes_per_row=0):
        from .dense import _resource_check

        budget = int(memory_budget(options.max_memory_mb) * 2**20)
        for rows, prototype, bindings in parameter_batches(
            circuits, options.max_memory_mb, preserve_phase=True
        ):
            _resource_check(
                prototype, options.max_qubits, options.max_memory_mb, itemsize=self._state_itemsize
            )
            per_row = (
                (4 * self._state_itemsize << prototype.num_qubits)
                + 16 * len(bindings)
                + extra_bytes_per_row
            )
            chunk = budget // per_row
            if not chunk:
                raise ResourceError("One CUDA statevector row exceeds max_memory_mb.")
            reducible = _reducible_fp32_parameters(prototype)
            for start in range(0, len(rows), chunk):
                selected = rows[start : start + chunk]
                local = _native_parameters(
                    bindings, start, start + len(selected), like, reducible=reducible
                )
                yield selected, self._state(prototype, local, (len(selected),), like, options)

    def run(self, circuit, *, options):
        import torch

        options = self._options(options)
        with torch.no_grad():
            state = self._state(circuit, None, None, self._like(), options)
        return state.cpu().numpy()

    def run_batch(self, circuits, *, options):
        if not circuits:
            return []
        import torch

        options = self._options(options)
        from .dense import _resource_check

        for circuit in circuits:
            _resource_check(
                circuit, options.max_qubits, options.max_memory_mb, itemsize=self._state_itemsize
            )
        output = [None] * len(circuits)
        like = self._like()
        with torch.no_grad():
            for rows, states in self._state_batches(circuits, like, options):
                for row, value in zip(rows, states.cpu().numpy(), strict=True):
                    output[row] = value
        return output

    def run_density(self, circuit, *, options):
        import torch

        from .density import density_matrix

        options = self._options(options)
        with torch.no_grad():
            like = self._like()
            if like.dtype == torch.float32:
                circuit = _fp32_circuit(circuit)
            rho = density_matrix(
                circuit,
                backend="torch",
                like=like,
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
            )
        return rho.cpu().numpy()

    def sample_batch(self, circuits, shots, *, options):
        import torch

        from ..runtime._validation import validate_shots
        from ..runtime.backends import check_effects

        shots = validate_shots(shots)
        options = self._options(options)
        output = [None] * len(circuits)
        pure, positions, density, layouts = [], [], [], {}
        budget = int(memory_budget(options.max_memory_mb) * 2**20)
        for row, circuit in enumerate(circuits):
            check_effects(circuit, self)
            width = circuit.num_clbits if circuit.has_classical_outputs else circuit.num_qubits
            if (64 + width) * shots > budget:
                raise ResourceError("Sampled bit strings exceed max_memory_mb.")
            unitary = _terminal_unitary(circuit)
            if unitary is None:
                density.append(row)
            else:
                pure.append(unitary)
                positions.append(row)
                layouts[row] = _sample_layout(circuit)
        if not circuits:
            return output
        like = self._like()
        generator = torch.Generator(device=like.device)
        generator.seed() if options.seed is None else generator.manual_seed(options.seed)
        with torch.no_grad():
            for row in density:
                output[row] = _sample_density(circuits[row], shots, generator, like, options)
            for rows, prototype, bindings in parameter_batches(pure, options.max_memory_mb):
                rows = tuple(positions[r] for r in rows)
                width = max(len(layouts[r][0] or ()) or prototype.num_qubits for r in rows)
                states = 1 << prototype.num_qubits
                per_row = (
                    4 * self._state_itemsize * states + (64 + width) * shots + 8 * len(bindings)
                )
                chunk = budget // per_row
                if not chunk:
                    raise ResourceError("One CUDA sampling row exceeds max_memory_mb.")
                reducible = _reducible_fp32_parameters(prototype)
                for start in range(0, len(rows), chunk):
                    selected = rows[start : start + chunk]
                    parameters = _native_parameters(
                        bindings, start, start + len(selected), like, reducible=reducible
                    )
                    state = self._state(prototype, parameters, (len(selected),), like, options)
                    indices = _draw_born_indices(state.abs().square(), shots, generator)
                    masks = [layouts[row][1] for row in selected]
                    if any(mask != states - 1 for mask in masks):
                        native_masks = torch.tensor(masks, dtype=torch.int64, device=like.device)
                        indices.bitwise_and_(native_masks[:, None])
                    encoded = (
                        indices + states * torch.arange(len(selected), device=like.device)[:, None]
                    )
                    unique, counts = torch.unique(encoded, return_counts=True)
                    for row in selected:
                        output[row] = {}
                    for index, count in torch.stack((unique, counts), dim=-1).cpu().tolist():
                        local, index = divmod(index, states)
                        row = selected[local]
                        sources, _ = layouts[row]
                        bits = (
                            format(index, f"0{prototype.num_qubits}b")
                            if sources is None
                            else "".join(
                                bit if isinstance(bit, str) else str((index >> bit) & 1)
                                for bit in sources
                            )
                        )
                        output[row][bits] = count
        return output
