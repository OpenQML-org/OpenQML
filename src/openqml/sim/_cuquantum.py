"""NVIDIA cuStateVec execution on the active PyTorch CUDA stream."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from ..compute.kernel import _torch_capturing, memory_budget
from ..errors import MissingDependencyError, ResourceError, ValidationError
from ..ir.parameters import _checked, _ParameterColumns
from ..runtime._dependencies import load_dependency
from ..runtime.backends import BackendCapabilities
from ._cuda import (
    CUDABackend,
    _fp32_binding_value,
    _fp32_circuit,
    _reducible_fp32_parameters,
)
from .dense import (
    _apply_operation,
    _evolve_fused,
    _expectations_from_state,
    _resource_check,
    _state_batch_shape,
    _TensorOps,
)


def _library(cuda_version):
    try:
        from cuquantum import ComputeType, cudaDataType
        from cuquantum.bindings import custatevec
    except (ImportError, OSError, RuntimeError) as exc:
        major = str(cuda_version).split(".")[0]
        extra = "cuquantum-cu13" if major == "13" else "cuquantum"
        raise MissingDependencyError(
            f'cuStateVec is unavailable. Install "openqml[{extra}]" '
            "with a matching CUDA-enabled PyTorch build."
        ) from exc
    return custatevec, cudaDataType, ComputeType


@dataclass(frozen=True)
class CuQuantumBackend(CUDABackend):
    """Use NVIDIA cuStateVec for pure-state gates and OpenQML for density circuits."""

    name: str = "cuquantum"
    capabilities: BackendCapabilities = field(
        default_factory=lambda: replace(
            CUDABackend.__dataclass_fields__["capabilities"].default_factory(),
            sparse_observables=True,
        )
    )

    def is_available(self):
        if not super().is_available():
            return False
        import torch

        if torch.version.cuda is None:
            return False
        try:
            sdk, _, _ = _library(torch.version.cuda)
            sdk.get_version()
        except (MissingDependencyError, OSError, RuntimeError):
            return False
        return True

    def _options(self, options):
        if not CUDABackend.is_available(self):
            return super()._options(options)
        import torch

        if torch.version.cuda is None:
            raise MissingDependencyError(
                "cuStateVec requires a CUDA-enabled PyTorch build (torch.version.cuda is None)."
            )
        sdk, _, _ = _library(torch.version.cuda)
        try:
            sdk.get_version()
        except (OSError, RuntimeError) as exc:
            raise ResourceError(f"cuStateVec runtime is unavailable: {exc}") from exc
        return super()._options(options)

    def execution_info(self):
        return {
            "engine": "cuquantum",
            "algorithm_owner": "OpenQML / NVIDIA",
            "kernel_provider": "NVIDIA cuStateVec / OpenQML",
            "tensor_runtime": "pytorch",
            "device": self.device or "cuda",
            "precision": self.precision,
            "execution_verified": False,
        }

    def admit(self, task, circuits, observables, *, options):
        if task != "expectations":
            return super().admit(task, circuits, observables, options=options)
        from .batch import _observables

        observables = _observables(observables, circuits, allow_sparse=True)
        options = self._options(options)
        if 8 * len(circuits) * len(observables) > memory_budget(options.max_memory_mb) * 2**20:
            raise ResourceError("cuQuantum readout output exceeds max_memory_mb.")
        for circuit in circuits:
            if circuit.has_effects:
                self._readout(circuit, observables, options)
            else:
                _resource_check(
                    circuit,
                    options.max_qubits,
                    options.max_memory_mb,
                    itemsize=self._state_itemsize,
                )

    def expectations_batch(self, circuits, observables, *, options):
        from .batch import _observables

        observables = _observables(observables, circuits, allow_sparse=True)
        options = self._options(options)
        torch = load_dependency("torch", "torch")
        output_bytes = len(circuits) * len(observables) * 8
        if output_bytes > memory_budget(options.max_memory_mb) * 2**20:
            raise ResourceError("cuQuantum readout output exceeds max_memory_mb.")
        output = np.empty((len(circuits), len(observables)))
        pure, effects = [], []
        for row, circuit in enumerate(circuits):
            (effects if circuit.has_effects else pure).append(row)
        if effects:
            from ..ir.observables import PauliString, SparsePauliString

            dense_obs = []
            for obs in observables:
                if isinstance(obs, SparsePauliString):
                    chars = ["I"] * obs.num_qubits
                    for q, label in obs.sites:
                        chars[q] = label
                    dense_obs.append(PauliString("".join(chars), coefficient=obs.coefficient))
                else:
                    dense_obs.append(obs)
            output[effects] = super().expectations_batch(
                [circuits[row] for row in effects], dense_obs, options=options
            )
        if pure:
            like = self._like()
            ops = _TensorOps("torch", like)
            with torch.no_grad():
                for rows, states in self._state_batches(
                    [circuits[row] for row in pure],
                    like,
                    options,
                    extra_bytes_per_row=64 * len(observables),
                ):
                    width = states.shape[-1].bit_length() - 1
                    values = _expectations_from_state(states, observables, width, ops)
                    output[[pure[row] for row in rows]] = values.cpu().numpy()
        return output

    def _state(self, circuit, bindings, batch_shape, like, options, *, fusion=True):
        torch = load_dependency("torch", "torch")

        if circuit.has_effects:
            raise ValidationError("cuStateVec requires a unitary circuit.")
        if _torch_capturing(like):
            raise ResourceError(
                "cuStateVec execution requires a stream outside CUDA Graph capture."
            )
        reducible = None
        if like.dtype == torch.float32:
            circuit = _fp32_circuit(circuit, allow_parameters=True)
            reducible = _reducible_fp32_parameters(circuit)
        bindings = {} if bindings is None else bindings
        if not isinstance(bindings, Mapping) or set(bindings) != set(circuit.parameters):
            raise ValidationError(
                f"Expected exactly these parameter bindings: {circuit.parameters}."
            )
        ops = _TensorOps("torch", like)
        if type(bindings) is not _ParameterColumns:
            limits = {}
            for name, value in bindings.items():
                if like.dtype == torch.float32:
                    value = _fp32_binding_value(value, torch, reduce_angle=(name in reducible))
                else:
                    value = _checked(
                        np.asarray(value) if isinstance(value, (list, tuple)) else value
                    )
                value = ops.array(value, real_value=True)
                limits[name] = ops.check(
                    value, torch.isfinite(value), "Circuit parameter exceeds GPU precision."
                )
            bindings = limits
        single = ops.dtype == torch.complex64
        itemsize = 8 if single else 16
        shape = _state_batch_shape(ops, bindings, batch_shape)
        rows, width = math.prod(shape), circuit.num_qubits
        _resource_check(circuit, options.max_qubits, options.max_memory_mb, rows, itemsize=itemsize)
        if rows >= 1 << 31:
            raise ResourceError("cuStateVec batch exceeds the matrix index range.")
        stride = 1 << width
        budget = int(memory_budget(options.max_memory_mb) * 2**20)
        with torch.cuda.device(like.device), torch.no_grad():
            state = torch.zeros(shape + (stride,), dtype=ops.dtype, device=like.device)
            if not rows:
                return state
            state[..., 0] = 1
            sdk, dtype, compute = _library(torch.version.cuda)
            datatype = dtype.CUDA_C_32F if single else dtype.CUDA_C_64F
            computation = compute.COMPUTE_32F if single else compute.COMPUTE_64F
            handle, workspace, indices = sdk.create(), None, None
            sizes = {}

            def apply(current, matrix, wires, _width, _ops):
                nonlocal workspace, indices
                dimension = 1 << len(wires)
                shared = all(size == 1 for size in matrix.shape[:-2])
                count = 1 if shared else rows
                packed_bytes = count * dimension**2 * itemsize
                required = 2 * current.numel() * itemsize + 2 * packed_bytes + 4 * rows
                if required > budget:
                    raise ResourceError("cuStateVec matrix and state exceed max_memory_mb.")
                matrix = matrix.resolve_conj().resolve_neg()
                matrix = (
                    matrix.reshape(dimension, dimension)
                    if shared
                    else matrix.expand(shape + (dimension, dimension))
                ).contiguous()
                if not shared and indices is None:
                    indices = torch.arange(rows, dtype=torch.int32, device=like.device)
                map_type = (
                    sdk.MatrixMapType.BROADCAST if shared else sdk.MatrixMapType.MATRIX_INDEXED
                )
                arguments = (
                    map_type,
                    0 if shared else indices.data_ptr(),
                    matrix.data_ptr(),
                    datatype,
                    sdk.MatrixLayout.ROW,
                    0,
                    count,
                )
                key = count, len(wires)
                if key not in sizes:
                    sizes[key] = sdk.apply_matrix_batched_get_workspace_size(
                        handle,
                        datatype,
                        width,
                        rows,
                        stride,
                        *arguments,
                        len(wires),
                        0,
                        computation,
                    )
                size = sizes[key]
                if size < 0:
                    raise ResourceError(
                        f"cuStateVec returned an invalid negative workspace size ({size})."
                    )
                if required + max(size, 0 if workspace is None else workspace.numel()) > budget:
                    raise ResourceError("cuStateVec gate workspace exceeds max_memory_mb.")
                if size and (workspace is None or workspace.numel() < size):
                    workspace = None
                    workspace = torch.empty(size, dtype=torch.uint8, device=like.device)
                if not current.is_contiguous():
                    current = current.contiguous()
                # OpenQML stores wire zero and the first local target in the high bit.
                targets = tuple(width - 1 - wire for wire in reversed(wires))
                sdk.apply_matrix_batched(
                    handle,
                    current.data_ptr(),
                    datatype,
                    width,
                    rows,
                    stride,
                    *arguments,
                    targets,
                    len(targets),
                    0,
                    0,
                    0,
                    computation,
                    workspace.data_ptr() if size else 0,
                    size,
                )
                return current

            try:
                sdk.set_stream(handle, torch.cuda.current_stream(like.device).cuda_stream)
                if fusion and width >= 3:
                    state = _evolve_fused(
                        state,
                        circuit.operations,
                        bindings,
                        width,
                        ops,
                        options.max_memory_mb,
                        apply,
                    )
                else:
                    for operation in circuit.operations:
                        if operation.name != "barrier":
                            state = _apply_operation(state, operation, bindings, width, ops, apply)
            finally:
                sdk.destroy(handle)
            phase = circuit.global_phase
            if phase.op is not None or phase.terms or phase.constant:
                shift = ops.array(phase.evaluate(bindings), real_value=True)
                state.mul_(torch.polar(torch.ones_like(shift), shift)[..., None])
            return state
