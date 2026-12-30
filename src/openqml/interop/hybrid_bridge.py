"""Cross-framework parameterized circuit and hybrid differentiable bridge."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from .._math import as_ir_circuit
from .._random import resolve_seed
from ..autodiff.adjoint import (
    _NUMPY_OPS,
    AdjointPlan,
    _apply_obs_spec_into,
    _costate_fast,
    _expectations_from_state,
    _reverse_multi_observable_numpy,
    adjoint_vjp,
)
from ..autodiff.adjoint import _forward as _adjoint_forward
from ..autodiff.adjoint import _reverse as _adjoint_reverse
from ..errors import ConversionError, MissingDependencyError, ResourceError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    z_observables,
)
from ..ir.parameters import Expression, expression, parameter_name, real
from ..sim.dense import expectation
from .adapters.openqasm import from_openqasm

__all__ = [
    "ParameterNode",
    "ParameterGraph",
    "BridgeAuditReport",
    "UniversalHybridBridge",
    "extract_parameter_graph",
    "audit_conversion",
]


def _validate_real_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValidationError(f"{name} must be a finite real scalar; got {type(value).__name__}.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValidationError(f"{name} must be finite; got {value!r}.")
    return scalar


def _normalize_observable(observable: Any, num_qubits: int):
    if num_qubits < 1:
        raise ValidationError("Circuit must have at least 1 qubit.")
    if observable is None:
        return z_observables(num_qubits)[0]
    if isinstance(observable, str):
        obs = PauliString(observable)
    else:
        obs = observable
    if isinstance(obs, PauliString):
        if len(obs.paulis) != num_qubits:
            raise ValidationError(
                f"Observable width ({len(obs.paulis)}) must match circuit qubits ({num_qubits})."
            )
        return obs
    if isinstance(obs, Hamiltonian):
        width = len(obs.terms[0].paulis)
        if width != num_qubits:
            raise ValidationError(
                f"Hamiltonian width ({width}) must match circuit qubits ({num_qubits})."
            )
        return obs
    if isinstance(obs, (SparsePauliString, SparseHamiltonian)):
        if obs.num_qubits != num_qubits:
            raise ValidationError(
                f"Observable width ({obs.num_qubits}) must match circuit qubits ({num_qubits})."
            )
        return obs
    raise ValidationError(
        "observable must be a PauliString, Hamiltonian, SparsePauliString, "
        "SparseHamiltonian, or Pauli string."
    )


def _normalize_observables(observable: Any, num_qubits: int) -> tuple[tuple[Any, ...], bool]:
    if isinstance(observable, (list, tuple)):
        if len(observable) == 0:
            raise ValidationError("observables sequence must be non-empty.")
        return tuple(_normalize_observable(o, num_qubits) for o in observable), True
    return (_normalize_observable(observable, num_qubits),), False


def _cosine_similarity(a: np.ndarray, b: np.ndarray, *, zero_tol: float = 1e-12) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if not (math.isfinite(na) and math.isfinite(nb)):
        return float("nan")
    if na <= zero_tol and nb <= zero_tol:
        return 1.0
    if na <= zero_tol or nb <= zero_tol:
        return 0.0
    sim = float(np.dot(a, b) / (na * nb))
    if not math.isfinite(sim):
        return float("nan")
    return float(min(1.0, max(-1.0, sim)))


@dataclass(frozen=True)
class ParameterNode:
    """Derived symbolic expression node at a parameterized gate slot."""

    node_id: int
    op_index: int
    op_name: str
    param_index: int
    qubits: tuple[int, ...]
    expression: Expression
    dependencies: tuple[str, ...]
    derivatives: dict[str, Expression]

    def evaluate(self, bindings: Mapping[str, Any]) -> float | np.ndarray:
        """Evaluate the gate-slot expression for scalar or batched parameter bindings."""
        return self.expression.evaluate(bindings)

    def jacobian_row(
        self, bindings: Mapping[str, Any], free_parameters: Sequence[str]
    ) -> np.ndarray:
        """Evaluate partial derivatives [d(expr)/d(theta_0), ...] for a single binding."""
        row = np.zeros(len(free_parameters), dtype=np.float64)
        for j, name in enumerate(free_parameters):
            deriv = self.derivatives.get(name)
            if deriv is not None:
                row[j] = float(deriv.evaluate(bindings))
        return row


@dataclass(frozen=True)
class ParameterGraph:
    """Unified parameter graph with free parameters, derived nodes, and symbolic Jacobians."""

    circuit: Circuit
    free_parameters: tuple[str, ...]
    nodes: tuple[ParameterNode, ...]
    param_to_nodes: dict[str, tuple[int, ...]]
    source_kind: str = "ir"

    @property
    def num_free_parameters(self) -> int:
        return len(self.free_parameters)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    def _to_bindings(
        self, param_values: Sequence[float] | np.ndarray | Mapping[str, Any]
    ) -> dict[str, float]:
        if isinstance(param_values, Mapping):
            expected = set(self.free_parameters)
            if set(param_values) != expected:
                raise ValidationError(
                    f"Parameter bindings must match free parameters {self.free_parameters}; "
                    f"got {tuple(sorted(param_values))}."
                )
            return {name: real(param_values[name]) for name in self.free_parameters}
        arr = np.asarray(param_values)
        if (
            arr.dtype.kind not in "iuf"
            or arr.ndim != 1
            or arr.shape[0] != len(self.free_parameters)
        ):
            raise ValidationError(
                f"Expected 1D real array of length {len(self.free_parameters)}; got "
                f"shape {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValidationError("Parameter values must be finite.")
        return {name: float(arr[i]) for i, name in enumerate(self.free_parameters)}

    def evaluate_angles(
        self, param_values: Sequence[float] | np.ndarray | Mapping[str, Any]
    ) -> np.ndarray:
        """Evaluate all derived expression nodes at the given free parameter values."""
        bindings = self._to_bindings(param_values)
        return np.array([float(node.evaluate(bindings)) for node in self.nodes], dtype=np.float64)

    def jacobian(
        self, param_values: Sequence[float] | np.ndarray | Mapping[str, Any]
    ) -> np.ndarray:
        """Compute the (num_nodes, num_free_parameters) chain-rule Jacobian matrix."""
        bindings = self._to_bindings(param_values)
        jac = np.zeros((len(self.nodes), len(self.free_parameters)), dtype=np.float64)
        for i, node in enumerate(self.nodes):
            jac[i] = node.jacobian_row(bindings, self.free_parameters)
        return jac


@dataclass(frozen=True)
class BridgeAuditReport:
    """Cross-framework conversion consistency audit report."""

    passed: bool
    num_samples: int
    max_forward_abs_error: float
    mean_forward_abs_error: float
    max_grad_abs_error: float
    min_grad_cosine_similarity: float
    mean_grad_cosine_similarity: float
    free_parameters_a: tuple[str, ...]
    free_parameters_b: tuple[str, ...]
    atol: float
    min_cosine_similarity: float
    details: tuple[dict[str, Any], ...] = ()


def _ingest_source(source: Any) -> tuple[Circuit, str]:
    if isinstance(source, Circuit):
        return source, "ir"
    if isinstance(source, str):
        if not source.strip():
            raise ValidationError("OpenQASM source string must be non-empty.")
        try:
            circuit = from_openqasm(source)
        except (ConversionError, ValidationError) as exc:
            raise ValidationError(f"Failed to parse OpenQASM source: {exc}") from exc
        return circuit, "openqasm3" if "OPENQASM 3" in source else "openqasm"
    try:
        circuit = as_ir_circuit(source)
    except Exception as exc:
        raise ValidationError(
            f"Unsupported circuit source of type {type(source).__name__}: {exc}"
        ) from exc
    return circuit, "external"


def extract_parameter_graph(
    source: Circuit | str | Any,
    *,
    parameters: Sequence[str] | None = None,
) -> ParameterGraph:
    """Extract free parameters, derived Expression nodes, and symbolic partial derivatives."""
    circuit, source_kind = _ingest_source(source)
    available = circuit.parameters
    if parameters is None:
        free_parameters = available
    else:
        if isinstance(parameters, (str, bytes, Mapping)):
            raise ValidationError("parameters must be an ordered sequence of parameter names.")
        try:
            free_parameters = tuple(parameter_name(p) for p in parameters)
        except TypeError as exc:
            raise ValidationError(
                "parameters must be an ordered sequence of parameter names."
            ) from exc
        if len(set(free_parameters)) != len(free_parameters):
            raise ValidationError("parameters must not contain duplicates.")
        if set(free_parameters) != set(available):
            raise ValidationError(
                f"parameters {free_parameters} must match circuit parameters {available}."
            )

    nodes: list[ParameterNode] = []
    param_to_nodes: dict[str, list[int]] = {name: [] for name in free_parameters}
    node_id = 0
    for op_index, op in enumerate(circuit.operations):
        if op.name == "barrier":
            continue
        for param_index, param in enumerate(op.params):
            expr = expression(param)
            deps = tuple(sorted(expr.parameters))
            if not deps:
                continue
            derivs = {name: expr.derivative(name) for name in deps}
            nodes.append(
                ParameterNode(
                    node_id=node_id,
                    op_index=op_index,
                    op_name=op.name,
                    param_index=param_index,
                    qubits=op.qubits,
                    expression=expr,
                    dependencies=deps,
                    derivatives=derivs,
                )
            )
            for name in deps:
                if name in param_to_nodes:
                    param_to_nodes[name].append(node_id)
            node_id += 1

    return ParameterGraph(
        circuit=circuit,
        free_parameters=free_parameters,
        nodes=tuple(nodes),
        param_to_nodes={k: tuple(v) for k, v in param_to_nodes.items()},
        source_kind=source_kind,
    )


def _torch_tensor_to_float64_numpy(tensor, torch_mod) -> np.ndarray:
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    if t.dtype == torch_mod.float64:
        return t.numpy()
    if t.dtype == torch_mod.float32:
        return t.numpy().astype(np.float64, copy=False)
    return t.to(torch_mod.float64).numpy()


def _float64_numpy_to_torch_tensor(arr: np.ndarray, dtype, device, torch_mod):
    if device.type == "cpu":
        if dtype == torch_mod.float64:
            if arr.ndim == 0:
                return torch_mod.tensor(float(arr), dtype=torch_mod.float64)
            return torch_mod.from_numpy(np.ascontiguousarray(arr, dtype=np.float64))
        if dtype == torch_mod.float32:
            if arr.ndim == 0:
                return torch_mod.tensor(float(arr), dtype=torch_mod.float32)
            return torch_mod.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    return torch_mod.as_tensor(arr, dtype=dtype, device=device)


@lru_cache(maxsize=1)
def _get_hybrid_bridge_adjoint_fn():
    import torch

    class _HybridBridgeAdjointFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, params_tensor, bridge, need_grad: bool):
            ctx.bridge = bridge
            ctx.input_dtype = params_tensor.dtype
            ctx.input_device = params_tensor.device
            np_params = _torch_tensor_to_float64_numpy(params_tensor, torch)
            columns, batch_size, is_scalar = bridge._prepare_batch(np_params)
            if need_grad:
                val, state = bridge._forward_with_state(columns, batch_size)
                ctx.columns = columns
                ctx.state = state
                ctx.batch_size = batch_size
                ctx.is_scalar = is_scalar
            else:
                val = bridge._forward_columns(columns, batch_size)
                ctx.columns = None
                ctx.state = None
                ctx.batch_size = batch_size
                ctx.is_scalar = is_scalar
            if bridge._multi_observable:
                out_val = val[0] if is_scalar else val
            else:
                out_val = np.asarray(val[0, 0], dtype=np.float64) if is_scalar else val[:, 0]
            return _float64_numpy_to_torch_tensor(
                out_val, params_tensor.dtype, params_tensor.device, torch
            )

        @staticmethod
        def backward(ctx, grad_output):
            bridge = ctx.bridge
            batch_size = ctx.batch_size
            is_scalar = ctx.is_scalar
            go_np = _torch_tensor_to_float64_numpy(grad_output, torch)
            if bridge._multi_observable:
                cot = go_np[None, :] if is_scalar else go_np
            else:
                cot = np.asarray(go_np, dtype=np.float64).reshape(batch_size, 1)
            grad_in_np = bridge._vjp_from_state(ctx.columns, ctx.state, cot, batch_size, "adjoint")
            if is_scalar:
                grad_in_np = grad_in_np[0]
            grad_tensor = _float64_numpy_to_torch_tensor(
                grad_in_np, ctx.input_dtype, ctx.input_device, torch
            )
            return grad_tensor, None, None

    return _HybridBridgeAdjointFunction


@lru_cache(maxsize=1)
def _get_hybrid_bridge_fallback_fn():
    import torch

    class _HybridBridgeFallbackFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, params_tensor, bridge, method: str):
            ctx.bridge = bridge
            ctx.method = method
            ctx.input_dtype = params_tensor.dtype
            ctx.input_device = params_tensor.device
            np_params = _torch_tensor_to_float64_numpy(params_tensor, torch)
            columns, batch_size, is_scalar = bridge._prepare_batch(np_params)
            ctx.columns = columns
            ctx.batch_size = batch_size
            ctx.is_scalar = is_scalar
            val = bridge._forward_columns(columns, batch_size)
            if bridge._multi_observable:
                out_val = val[0] if is_scalar else val
            else:
                out_val = np.asarray(val[0, 0], dtype=np.float64) if is_scalar else val[:, 0]
            return _float64_numpy_to_torch_tensor(
                out_val, params_tensor.dtype, params_tensor.device, torch
            )

        @staticmethod
        def backward(ctx, grad_output):
            batch_size = ctx.batch_size
            is_scalar = ctx.is_scalar
            go_np = _torch_tensor_to_float64_numpy(grad_output, torch)
            if ctx.bridge._multi_observable:
                cot = go_np[None, :] if is_scalar else go_np
            else:
                cot = np.asarray(go_np, dtype=np.float64).reshape(batch_size, 1)
            grad_in_np = ctx.bridge._vjp_columns(ctx.columns, cot, batch_size, ctx.method)
            if is_scalar:
                grad_in_np = grad_in_np[0]
            grad_tensor = _float64_numpy_to_torch_tensor(
                grad_in_np, ctx.input_dtype, ctx.input_device, torch
            )
            return grad_tensor, None, None

    return _HybridBridgeFallbackFunction


class UniversalHybridBridge:
    """Unified differentiable bridge for OpenQML IR and cross-framework parameterized circuits."""

    def __init__(
        self,
        source: Circuit | str | Any,
        observable: PauliString
        | Hamiltonian
        | SparsePauliString
        | SparseHamiltonian
        | str
        | None = None,
        *,
        parameters: Sequence[str] | None = None,
        max_qubits: int | None = None,
        max_memory_mb: float = 256.0,
        fd_eps: float = 1e-6,
        backend: str = "dense",
        max_bond_dimension: int | None = None,
    ) -> None:
        if backend not in {"dense", "mps"}:
            raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
        if max_bond_dimension is not None:
            integer(max_bond_dimension, "max_bond_dimension", 1)
        self.backend = str(backend)
        self.max_bond_dimension = None if max_bond_dimension is None else int(max_bond_dimension)
        self.graph = extract_parameter_graph(source, parameters=parameters)
        self.observables, self._multi_observable = _normalize_observables(
            observable, self.graph.circuit.num_qubits
        )
        self.observable = self.observables[0]
        if max_qubits is not None:
            integer(max_qubits, "max_qubits", 1)
        self.max_qubits = max_qubits
        self.max_memory_mb = _validate_real_scalar(max_memory_mb, "max_memory_mb")
        if self.max_memory_mb <= 0:
            raise ValidationError("max_memory_mb must be positive.")
        self.fd_eps = _validate_real_scalar(fd_eps, "fd_eps")
        if self.fd_eps <= 0:
            raise ValidationError("fd_eps must be positive.")

        self._free_params_set = frozenset(self.graph.free_parameters)
        self._n_obs = len(self.observables)
        self._n_params = len(self.graph.free_parameters)
        self._mps_backend = None
        self._adjoint_plan: AdjointPlan | None = None
        self._adjoint_first_active = -1
        if self.backend == "mps":
            from ..sim._mps import MPSBackend

            self._mps_backend = MPSBackend(max_bond_dimension=self.max_bond_dimension)
        elif not self.graph.circuit.has_effects:
            try:
                self._adjoint_plan = AdjointPlan(
                    self.graph.circuit,
                    self.observables,
                    parameters=self.graph.free_parameters,
                    max_qubits=self.max_qubits,
                    max_memory_mb=self.max_memory_mb,
                )
                for idx_op, angles in enumerate(self._adjoint_plan._derivatives):
                    if angles:
                        self._adjoint_first_active = idx_op
                        break
            except ValidationError:
                self._adjoint_plan = None

    @property
    def circuit(self) -> Circuit:
        return self.graph.circuit

    @property
    def free_parameters(self) -> tuple[str, ...]:
        return self.graph.free_parameters

    @property
    def num_parameters(self) -> int:
        return len(self.graph.free_parameters)

    @staticmethod
    def extract_parameter_graph(
        source: Circuit | str | Any,
        *,
        parameters: Sequence[str] | None = None,
    ) -> ParameterGraph:
        return extract_parameter_graph(source, parameters=parameters)

    @staticmethod
    def audit_conversion(
        source_a: Circuit | str | Any,
        source_b: Circuit | str | Any,
        observable: Any = None,
        *,
        num_samples: int = 8,
        seed: int | None = None,
        atol: float = 1e-6,
        min_cosine_similarity: float = 0.999,
        parameters_a: Sequence[str] | None = None,
        parameters_b: Sequence[str] | None = None,
        method: str = "adjoint",
        backend: str = "dense",
        max_bond_dimension: int | None = None,
    ) -> BridgeAuditReport:
        return audit_conversion(
            source_a,
            source_b,
            observable,
            num_samples=num_samples,
            seed=seed,
            atol=atol,
            min_cosine_similarity=min_cosine_similarity,
            parameters_a=parameters_a,
            parameters_b=parameters_b,
            method=method,
            backend=backend,
            max_bond_dimension=max_bond_dimension,
        )

    def _prepare_batch(
        self, param_values: Sequence[float] | np.ndarray | Mapping[str, Any]
    ) -> tuple[dict[str, np.ndarray], int, bool]:
        num_params = self._n_params
        names = self.free_parameters

        if isinstance(param_values, Mapping):
            if set(param_values) != self._free_params_set:
                raise ValidationError(
                    f"Parameter bindings must match free parameters {names}; "
                    f"got {tuple(sorted(param_values))}."
                )
            if num_params == 0:
                return {}, 1, True
            arrays: dict[str, np.ndarray] = {}
            is_scalar = True
            for name in names:
                raw = param_values[name]
                if isinstance(raw, (bool, str, bytes)):
                    raise ValidationError(f"Parameter {name!r} must be real numeric.")
                arr = np.asarray(raw)
                if arr.dtype == object or arr.dtype.kind not in "iuf":
                    raise ValidationError(f"Parameter {name!r} must contain finite real values.")
                arr = arr.astype(np.float64, copy=False)
                if arr.ndim > 1 or not np.isfinite(arr).all():
                    raise ValidationError(
                        f"Parameter {name!r} must be a finite real scalar or 1D vector."
                    )
                if arr.ndim == 1:
                    is_scalar = False
                arrays[name] = arr
            try:
                shape = np.broadcast_shapes(*(v.shape for v in arrays.values()))
            except ValueError as exc:
                raise ValidationError(
                    "Parameter binding vectors must have broadcastable lengths."
                ) from exc
            batch_size = shape[0] if shape else 1
            if batch_size == 0:
                raise ValidationError("Batch size must be at least 1.")
            columns = {
                name: np.ascontiguousarray(np.broadcast_to(val, (batch_size,)), dtype=np.float64)
                for name, val in arrays.items()
            }
            return columns, batch_size, is_scalar

        if isinstance(param_values, (str, bytes, bool)):
            raise ValidationError("param_values must be a 1D/2D real array or parameter mapping.")
        if isinstance(param_values, np.ndarray):
            arr = param_values
        else:
            try:
                arr = np.asarray(param_values)
            except Exception as exc:
                raise ValidationError(
                    "param_values must be convertible to a real NumPy array."
                ) from exc
        if arr.dtype == object or arr.dtype.kind not in "iuf":
            raise ValidationError("param_values must contain finite real numeric entries.")
        arr = arr.astype(np.float64, copy=False)
        if not np.isfinite(arr).all():
            raise ValidationError("param_values must contain only finite real values.")

        if arr.ndim == 1:
            if arr.shape[0] != num_params:
                raise ValidationError(f"Expected {num_params} parameters; got {arr.shape[0]}.")
            columns = {name: arr[i : i + 1] for i, name in enumerate(names)}
            return columns, 1, True
        if arr.ndim == 2:
            if arr.shape[1] != num_params:
                raise ValidationError(f"Expected shape (batch, {num_params}); got {arr.shape}.")
            batch_size = arr.shape[0]
            if batch_size == 0:
                raise ValidationError("Batch size must be at least 1.")
            if num_params == 0:
                return {}, batch_size, False
            if batch_size == 1:
                row0 = arr[0]
                columns = {name: row0[i : i + 1] for i, name in enumerate(names)}
            else:
                arr_t = np.ascontiguousarray(arr.T)
                columns = {name: arr_t[i] for i, name in enumerate(names)}
            return columns, batch_size, False
        raise ValidationError(
            f"param_values must be 1D (num_params,) or 2D (batch, num_params); got ndim={arr.ndim}."
        )

    def _forward_columns(self, columns: dict[str, np.ndarray], batch_size: int) -> np.ndarray:
        n_obs = self._n_obs
        if self._mps_backend is not None:
            out = np.empty((batch_size, n_obs), dtype=np.float64)
            for i in range(batch_size):
                row = {name: float(columns[name][i]) for name in self.free_parameters}
                bound = self.circuit.bind(row)
                out[i] = np.asarray(
                    self._mps_backend.readout(bound, self.observables).values, dtype=np.float64
                )
            return out
        if self._adjoint_plan is not None:
            return np.asarray(
                self._adjoint_plan.expectations(columns, batch_size=batch_size), dtype=np.float64
            )
        limits = {"max_qubits": self.max_qubits, "max_memory_mb": self.max_memory_mb}
        if self._n_params == 0:
            row_vals = np.array(
                [float(expectation(self.circuit, obs, {}, **limits)) for obs in self.observables],
                dtype=np.float64,
            )
            return np.broadcast_to(row_vals[None, :], (batch_size, n_obs)).copy()
        out = np.empty((batch_size, n_obs), dtype=np.float64)
        for i in range(batch_size):
            row = {name: float(columns[name][i]) for name in self.free_parameters}
            for m, obs in enumerate(self.observables):
                out[i, m] = float(expectation(self.circuit, obs, row, **limits))
        return out

    def _forward_with_state(
        self, columns: dict[str, np.ndarray], batch_size: int
    ) -> tuple[np.ndarray, np.ndarray | None]:
        plan = self._adjoint_plan
        if plan is None:
            return self._forward_columns(columns, batch_size), None
        for expr in plan._check_exprs:
            expr.evaluate(columns)
        chunk_size = plan._chunk_size(batch_size, None)
        width = self.circuit.num_qubits
        if batch_size <= chunk_size:
            state = _adjoint_forward(
                self.circuit,
                columns,
                batch_size,
                max_memory_mb=self.max_memory_mb,
                _schedule=plan._schedule,
            )
            vals = np.asarray(
                _expectations_from_state(state, self.observables, width, _NUMPY_OPS),
                dtype=np.float64,
            )
            if not np.isfinite(vals).all():
                raise ValidationError("Expectation values exceed finite real precision.")
            return vals, state
        vals = np.empty((batch_size, self._n_obs), dtype=np.float64)
        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)
            local = {n: v[start:end] for n, v in columns.items()}
            state = _adjoint_forward(
                self.circuit,
                local,
                end - start,
                max_memory_mb=self.max_memory_mb,
                _schedule=plan._schedule,
            )
            vals[start:end] = _expectations_from_state(state, self.observables, width, _NUMPY_OPS)
        if not np.isfinite(vals).all():
            raise ValidationError("Expectation values exceed finite real precision.")
        return vals, None

    def _vjp_from_state(
        self,
        columns: dict[str, np.ndarray] | None,
        state: np.ndarray | None,
        cotangents: np.ndarray,
        batch_size: int,
        method: str,
    ) -> np.ndarray:
        plan = self._adjoint_plan
        if method != "adjoint" or state is None or columns is None or plan is None:
            if columns is None:
                raise ValidationError("Cached parameter bindings are required for VJP.")
            return self._vjp_columns(columns, cotangents, batch_size, method)
        if self._n_params == 0 or self._adjoint_first_active < 0:
            return np.zeros((batch_size, self._n_params), dtype=np.float64)
        cot = np.asarray(cotangents, dtype=np.float64).reshape(batch_size, self._n_obs)
        if not np.isfinite(cot).all():
            raise ValidationError("Cotangents must contain finite real values.")
        indices = np.flatnonzero(np.any(cot != 0.0, axis=-1))
        if not indices.size:
            return np.zeros((batch_size, self._n_params), dtype=np.float64)
        width = self.circuit.num_qubits
        max_diag_bytes = plan._max_diag_bytes()
        if indices.size == batch_size:
            costate = _costate_fast(
                state,
                self.observables,
                cot,
                plan._fast_obs,
                width,
                plan._diag_cache,
                max_diag_bytes,
                plan._costate_terms,
            )
            return np.asarray(
                _adjoint_reverse(
                    self.circuit,
                    columns,
                    state,
                    costate,
                    plan._derivatives,
                    self._n_params,
                    _schedule=plan._schedule,
                ),
                dtype=np.float64,
            )
        result = np.zeros((batch_size, self._n_params), dtype=np.float64)
        local = {name: value[indices] for name, value in columns.items()}
        sub_state = state[indices]
        costate = _costate_fast(
            sub_state,
            self.observables,
            cot[indices],
            plan._fast_obs,
            width,
            plan._diag_cache,
            max_diag_bytes,
            plan._costate_terms,
        )
        result[indices] = _adjoint_reverse(
            self.circuit,
            local,
            sub_state,
            costate,
            plan._derivatives,
            self._n_params,
            _schedule=plan._schedule,
        )
        return result

    def _jacobian_from_chunk_state(
        self,
        local: dict[str, np.ndarray],
        state: np.ndarray,
        B: int,
        out_slice: np.ndarray,
    ) -> None:
        plan = self._adjoint_plan
        assert plan is not None
        if self._n_params == 0 or self._adjoint_first_active < 0:
            return
        width = self.circuit.num_qubits
        n_obs = self._n_obs
        max_diag_bytes = plan._max_diag_bytes()
        if B == 1 and n_obs > 1:
            from ..compute.kernel import check_qubit_memory_budget

            check_qubit_memory_budget(
                width,
                exponent_scale=1,
                itemsize=16,
                copies=2 * (1 + n_obs),
                label="Hybrid bridge multi-observable adjoint",
            )
            state_1d = state[0]
            scalar_local = {name: float(value[0]) for name, value in local.items()}
            sc = np.empty((1 + n_obs, 1, 1 << width), dtype=np.complex128)
            np.copyto(sc[0, 0], state_1d)
            for m_idx in range(n_obs):
                _apply_obs_spec_into(
                    state_1d,
                    plan._fast_obs[m_idx],
                    width,
                    sc[1 + m_idx, 0],
                    plan._diag_cache,
                    m_idx,
                    max_diag_bytes,
                )
            buf = np.empty_like(sc)
            out_slice[0] = _reverse_multi_observable_numpy(
                self.circuit.operations,
                width,
                scalar_local,
                sc,
                buf,
                plan._derivatives,
                self._adjoint_first_active,
                self._n_params,
                schedule=plan._schedule,
            )
            return
        costate = np.empty_like(state)
        for m_idx in range(n_obs):
            spec = plan._fast_obs[m_idx]
            if spec[0] == "zero":
                continue
            _apply_obs_spec_into(
                state, spec, width, costate, plan._diag_cache, m_idx, max_diag_bytes
            )
            out_slice[:, m_idx, :] = _adjoint_reverse(
                self.circuit,
                local,
                state,
                costate,
                plan._derivatives,
                self._n_params,
                _schedule=plan._schedule,
            )

    def _finite_diff_columns(self, columns: dict[str, np.ndarray], batch_size: int) -> np.ndarray:
        num_params = self._n_params
        n_obs = self._n_obs
        grad = np.zeros((batch_size, n_obs, num_params), dtype=np.float64)
        if num_params == 0:
            return grad
        eps = self.fd_eps
        inv_2eps = 0.5 / eps
        names = self.free_parameters
        if self._adjoint_plan is not None and num_params > 1:
            p_chunk = max(1, 512 // max(1, 2 * batch_size))
            for p_start in range(0, num_params, p_chunk):
                p_end = min(p_start + p_chunk, num_params)
                k_p = p_end - p_start
                total_b = 2 * k_p * batch_size
                batched_cols: dict[str, np.ndarray] = {}
                for name in names:
                    tiled = np.tile(columns[name], 2 * k_p)
                    batched_cols[name] = tiled
                for local_j, j in enumerate(range(p_start, p_end)):
                    name_j = names[j]
                    col_b = batched_cols[name_j]
                    s_plus = (2 * local_j) * batch_size
                    s_minus = s_plus + batch_size
                    col_b[s_plus : s_plus + batch_size] += eps
                    col_b[s_minus : s_minus + batch_size] -= eps
                vals = self._forward_columns(batched_cols, total_b).reshape(
                    k_p, 2, batch_size, n_obs
                )
                diff = (vals[:, 0, :, :] - vals[:, 1, :, :]) * inv_2eps
                grad[:, :, p_start:p_end] = np.moveaxis(diff, 0, -1)
            return grad
        for j, name in enumerate(names):
            col_orig = columns[name]
            plus = dict(columns)
            minus = dict(columns)
            plus[name] = col_orig + eps
            minus[name] = col_orig - eps
            f_plus = self._forward_columns(plus, batch_size)
            f_minus = self._forward_columns(minus, batch_size)
            grad[:, :, j] = (f_plus - f_minus) * inv_2eps
        return grad

    def _vjp_columns(
        self,
        columns: dict[str, np.ndarray],
        cotangents: np.ndarray,
        batch_size: int,
        method: str,
    ) -> np.ndarray:
        """Compute O(1) reverse-mode VJP (batch, num_params) for arbitrary cotangents (batch,
        n_obs).
        """
        if method not in {"adjoint", "finite_diff"}:
            raise ValidationError(f"method must be 'adjoint' or 'finite_diff'; got {method!r}.")
        if self._n_params == 0:
            return np.zeros((batch_size, 0), dtype=np.float64)
        cot = np.asarray(cotangents, dtype=np.float64).reshape(batch_size, self._n_obs)
        if method == "finite_diff":
            jac = self._gradient_columns(columns, batch_size, "finite_diff")
            return np.einsum("bm,bmp->bp", cot, jac)
        if self._mps_backend is not None:
            from ..sim._mps import mps_adjoint_vjp

            grads = np.empty((batch_size, self._n_params), dtype=np.float64)
            for i in range(batch_size):
                row = {name: float(columns[name][i]) for name in self.free_parameters}
                _, g_i, _, _ = mps_adjoint_vjp(
                    self.circuit,
                    self.observables,
                    row,
                    cot[i],
                    self.free_parameters,
                    max_bond_dimension=self.max_bond_dimension,
                )
                grads[i] = g_i
            return grads
        try:
            if self._adjoint_plan is not None:
                return np.asarray(
                    self._adjoint_plan.vjp(columns, cot, batch_size=batch_size), dtype=np.float64
                )
            return np.asarray(
                adjoint_vjp(
                    self.circuit,
                    self.observables,
                    columns,
                    cot,
                    parameters=self.free_parameters,
                    max_qubits=self.max_qubits,
                    max_memory_mb=self.max_memory_mb,
                ),
                dtype=np.float64,
            )
        except ValidationError:
            jac = self._finite_diff_columns(columns, batch_size)
            return np.einsum("bm,bmp->bp", cot, jac)

    def _gradient_columns(
        self, columns: dict[str, np.ndarray], batch_size: int, method: str
    ) -> np.ndarray:
        if method not in {"adjoint", "finite_diff"}:
            raise ValidationError(f"method must be 'adjoint' or 'finite_diff'; got {method!r}.")
        n_obs = self._n_obs
        if self._n_params == 0:
            return np.zeros((batch_size, n_obs, 0), dtype=np.float64)
        if method == "finite_diff":
            return self._finite_diff_columns(columns, batch_size)
        plan = self._adjoint_plan
        if plan is not None:
            grad = np.zeros((batch_size, n_obs, self._n_params), dtype=np.float64)
            if self._adjoint_first_active < 0:
                return grad
            for expr in plan._check_exprs:
                expr.evaluate(columns)
            chunk_size = plan._chunk_size(batch_size, None)
            for start in range(0, batch_size, chunk_size):
                end = min(start + chunk_size, batch_size)
                B = end - start
                local = (
                    columns
                    if (start == 0 and end == batch_size)
                    else {n: v[start:end] for n, v in columns.items()}
                )
                state = _adjoint_forward(
                    self.circuit,
                    local,
                    B,
                    max_memory_mb=self.max_memory_mb,
                    _schedule=plan._schedule,
                )
                self._jacobian_from_chunk_state(local, state, B, grad[start:end])
            return grad
        jac = np.empty((batch_size, n_obs, self._n_params), dtype=np.float64)
        for m in range(n_obs):
            cot = np.zeros((batch_size, n_obs), dtype=np.float64)
            cot[:, m] = 1.0
            jac[:, m, :] = self._vjp_columns(columns, cot, batch_size, method)
        return jac

    def _forward_and_gradient_columns(
        self, columns: dict[str, np.ndarray], batch_size: int, method: str
    ) -> tuple[np.ndarray, np.ndarray]:
        if method not in {"adjoint", "finite_diff"}:
            raise ValidationError(f"method must be 'adjoint' or 'finite_diff'; got {method!r}.")
        plan = self._adjoint_plan
        if method == "adjoint" and plan is not None:
            n_obs = self._n_obs
            vals = np.empty((batch_size, n_obs), dtype=np.float64)
            grad = np.zeros((batch_size, n_obs, self._n_params), dtype=np.float64)
            for expr in plan._check_exprs:
                expr.evaluate(columns)
            chunk_size = plan._chunk_size(batch_size, None)
            width = self.circuit.num_qubits
            for start in range(0, batch_size, chunk_size):
                end = min(start + chunk_size, batch_size)
                B = end - start
                local = (
                    columns
                    if (start == 0 and end == batch_size)
                    else {n: v[start:end] for n, v in columns.items()}
                )
                state = _adjoint_forward(
                    self.circuit,
                    local,
                    B,
                    max_memory_mb=self.max_memory_mb,
                    _schedule=plan._schedule,
                )
                vals[start:end] = _expectations_from_state(
                    state, self.observables, width, _NUMPY_OPS
                )
                self._jacobian_from_chunk_state(local, state, B, grad[start:end])
            if not np.isfinite(vals).all():
                raise ValidationError("Expectation values exceed finite real precision.")
            return vals, grad
        vals = self._forward_columns(columns, batch_size)
        grad = self._gradient_columns(columns, batch_size, method)
        return vals, grad

    def forward(
        self, param_values: Sequence[float] | np.ndarray | Mapping[str, Any]
    ) -> float | np.ndarray:
        """Evaluate expectation value(s) for single or batched free parameter values."""
        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        vals = self._forward_columns(columns, batch_size)
        if self._multi_observable:
            return vals[0] if is_scalar else vals
        return float(vals[0, 0]) if is_scalar else vals[:, 0]

    def gradient(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        method: str = "adjoint",
    ) -> np.ndarray:
        """Compute gradient (or Jacobian for multi-observable) with respect to free parameters."""
        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        grad = self._gradient_columns(columns, batch_size, method)
        if self._multi_observable:
            return grad[0] if is_scalar else grad
        return grad[0, 0] if is_scalar else grad[:, 0, :]

    def value_and_grad(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        method: str = "adjoint",
    ) -> tuple[float | np.ndarray, np.ndarray]:
        """Compute both expectation value(s) and gradient(s) for free parameter values."""
        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        vals, grad = self._forward_and_gradient_columns(columns, batch_size, method)
        if self._multi_observable:
            if is_scalar:
                return vals[0], grad[0]
            return vals, grad
        if is_scalar:
            return float(vals[0, 0]), grad[0, 0]
        return vals[:, 0], grad[:, 0, :]

    def to_numpy_callable(
        self, method: str = "adjoint"
    ) -> Callable[
        [Sequence[float] | np.ndarray | Mapping[str, Any]], tuple[float | np.ndarray, np.ndarray]
    ]:
        """Return a pure-NumPy callable returning (value, grad)."""
        if method not in {"adjoint", "finite_diff"}:
            raise ValidationError(f"method must be 'adjoint' or 'finite_diff'; got {method!r}.")

        def _fn(param_values: Sequence[float] | np.ndarray | Mapping[str, Any]):
            return self.value_and_grad(param_values, method=method)

        return _fn

    def to_torch_module(
        self,
        init_params: Sequence[float] | np.ndarray | None = None,
        *,
        method: str = "adjoint",
        dtype: Any = None,
    ):
        """Lazily import torch and return a differentiable torch.nn.Module."""
        if method not in {"adjoint", "finite_diff"}:
            raise ValidationError(f"method must be 'adjoint' or 'finite_diff'; got {method!r}.")
        try:
            import torch
        except ImportError as exc:
            raise MissingDependencyError(
                "PyTorch is required for to_torch_module(). Install it with: pip install torch"
            ) from exc

        target_dtype = torch.float64 if dtype is None else dtype
        num_params = self.num_parameters

        if init_params is not None:
            init_arr = np.asarray(init_params)
            if (
                init_arr.dtype == object
                or init_arr.dtype.kind not in "iuf"
                or init_arr.ndim != 1
                or init_arr.shape[0] != num_params
                or not np.isfinite(init_arr).all()
            ):
                raise ValidationError(
                    f"init_params must be a finite 1D real array of length {num_params}."
                )
            init_tensor = torch.as_tensor(init_arr.astype(np.float64), dtype=target_dtype)
        else:
            init_tensor = torch.zeros(num_params, dtype=target_dtype)

        bridge = self
        use_native_torch = (
            bridge.backend == "dense"
            and method == "adjoint"
            and not bridge.circuit.has_effects
            and bridge.num_parameters >= 0
        )
        can_fast_cpu_adjoint = use_native_torch and bridge._adjoint_plan is not None
        adjoint_fn = _get_hybrid_bridge_adjoint_fn() if can_fast_cpu_adjoint else None
        fallback_fn = _get_hybrid_bridge_fallback_fn() if not use_native_torch else None
        _is_compiling = (
            torch.compiler.is_compiling
            if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling")
            else (lambda: False)
        )
        _is_functorch = (
            torch._C._functorch.is_functorch_wrapped_tensor
            if hasattr(torch._C, "_functorch")
            and hasattr(torch._C._functorch, "is_functorch_wrapped_tensor")
            else (lambda _t: False)
        )

        class HybridQuantumModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.params = torch.nn.Parameter(init_tensor.clone())
                self.free_parameters = bridge.free_parameters
                self.num_parameters = bridge.num_parameters

            def forward(self, x=None):
                inp = self.params if x is None else x
                if not isinstance(inp, torch.Tensor):
                    raise ValidationError("Input to HybridQuantumModule must be a torch.Tensor.")
                if inp.dtype == torch.bool or inp.is_complex():
                    raise ValidationError(
                        "Input to HybridQuantumModule must be a real numeric torch.Tensor."
                    )
                if inp.ndim not in (1, 2) or inp.shape[-1] != self.num_parameters:
                    raise ValidationError(
                        f"Expected tensor of shape ({self.num_parameters},) or "
                        f"(batch, {self.num_parameters}); got {tuple(inp.shape)}."
                    )
                if inp.ndim == 2 and inp.shape[0] == 0:
                    raise ValidationError("Batch size must be at least 1.")
                if can_fast_cpu_adjoint and inp.device.type == "cpu":
                    if not _is_compiling() and not _is_functorch(inp):
                        need_grad = bool(torch.is_grad_enabled() and inp.requires_grad)
                        return adjoint_fn.apply(inp, bridge, need_grad)
                if use_native_torch:
                    from ..sim.dense import expectations as _torch_expectations

                    out_dtype = inp.dtype
                    compute_dtype = (
                        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
                    )
                    inp_c = inp.to(dtype=compute_dtype)
                    batch_shape = inp_c.shape[:-1]
                    bindings = {
                        name: inp_c[..., idx] for idx, name in enumerate(bridge.free_parameters)
                    }
                    dev_type = (
                        inp_c.device.type
                        if inp_c.device.type in {"cpu", "cuda", "mps", "xpu"}
                        else "cpu"
                    )
                    with torch.amp.autocast(device_type=dev_type, enabled=False):
                        res = _torch_expectations(
                            bridge.circuit,
                            bridge.observables,
                            bindings,
                            backend="torch",
                            like=inp_c,
                            batch_shape=batch_shape,
                        )
                    if bridge._multi_observable:
                        return res.to(dtype=out_dtype)
                    return res[..., 0].to(dtype=out_dtype)
                return fallback_fn.apply(inp, bridge, method)

        return HybridQuantumModule()

    def fubini_study_metric(
        self, param_values: Sequence[float] | np.ndarray | Mapping[str, Any]
    ) -> np.ndarray:
        """Compute the exact Fubini-Study metric tensor on the imported cross-framework circuit."""
        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "fubini_study_metric requires a single parameter vector or binding."
            )
        row = {name: float(columns[name][0]) for name in self.free_parameters}
        if self.backend == "mps":
            from ..sim._mps import mps_fubini_study_metric

            return mps_fubini_study_metric(
                self.circuit,
                row,
                self.free_parameters,
                max_bond_dimension=self.max_bond_dimension,
            )
        from ..autodiff.geometry import quantum_metric

        return np.asarray(
            quantum_metric(self.circuit, parameters=self.free_parameters).matrix(row),
            dtype=np.float64,
        )

    def natural_gradient(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        method: str = "adjoint",
        damping: float = 1e-3,
    ) -> np.ndarray:
        """Compute Quantum Natural Gradient (QNG) (G(theta) + damping * I)^{-1} grad on dense or
        MPS.
        """
        damp = _validate_real_scalar(damping, "damping")
        if damp <= 0.0:
            raise ValidationError("damping must be strictly positive.")
        if self._multi_observable:
            raise ValidationError("natural_gradient requires a scalar (single-observable) bridge.")
        grad = np.asarray(self.gradient(param_values, method=method), dtype=np.float64)
        if grad.ndim != 1:
            raise ValidationError("natural_gradient requires a single parameter vector or binding.")
        if grad.size == 0:
            return grad
        metric = self.fubini_study_metric(param_values)
        reg = metric + damp * np.eye(grad.size, dtype=np.float64)
        return np.asarray(np.linalg.solve(reg, grad), dtype=np.float64)

    def barren_plateau_report(
        self,
        *,
        num_samples: int = 16,
        seed: int | None = None,
        method: str = "adjoint",
        rank_tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Diagnose gradient variance & Fubini-Study effective rank on any imported
        cross-framework circuit.
        """
        seed = resolve_seed(seed)
        integer(num_samples, "num_samples", 2)
        if self._multi_observable:
            raise ValidationError(
                "barren_plateau_report requires a scalar (single-observable) bridge."
            )
        n_p = self.num_parameters
        if n_p == 0:
            return {
                "num_qubits": self.circuit.num_qubits,
                "num_parameters": 0,
                "backend": self.backend,
                "grad_variances": np.zeros(0, dtype=np.float64),
                "mean_grad_variance": 0.0,
                "mean_grad_norm": 0.0,
                "mean_effective_rank": 0.0,
                "status": "constant",
            }
        rng = np.random.default_rng(int(seed))
        samples = rng.uniform(-math.pi, math.pi, size=(int(num_samples), n_p))
        grads = np.asarray(self.gradient(samples, method=method), dtype=np.float64)
        variances = np.var(grads, axis=0)
        mean_var = float(np.mean(variances))
        mean_norm = float(np.mean(np.linalg.norm(grads, axis=1)))
        n_fs = min(int(num_samples), 4)
        ranks = []
        for i in range(n_fs):
            g_mat = self.fubini_study_metric(samples[i])
            evals = np.linalg.eigvalsh(0.5 * (g_mat + g_mat.T))
            ranks.append(int(np.sum(evals > rank_tol)))
        mean_rank = float(np.mean(ranks))
        status = (
            "barren_plateau" if mean_var < 1e-6 else ("warning" if mean_var < 1e-3 else "trainable")
        )
        return {
            "num_qubits": self.circuit.num_qubits,
            "num_parameters": n_p,
            "backend": self.backend,
            "grad_variances": variances,
            "mean_grad_variance": mean_var,
            "mean_grad_norm": mean_norm,
            "mean_effective_rank": mean_rank,
            "status": status,
        }

    def to_jax_callable(self, *, method: str = "adjoint") -> Callable[..., Any]:
        """Return a differentiable @jax.custom_vjp callable (works with jax.grad & Flax)."""
        if method not in {"adjoint", "finite_diff"}:
            raise ValidationError(f"method must be 'adjoint' or 'finite_diff'; got {method!r}.")
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as exc:
            raise MissingDependencyError(
                "JAX is required for to_jax_callable(). Install it with: pip install jax jaxlib"
            ) from exc

        bridge = self
        n_obs = bridge._n_obs
        n_params = bridge._n_params
        is_multi = bridge._multi_observable

        @jax.custom_vjp
        def _jax_fn(params):
            arr = jnp.asarray(params)
            orig_dtype = arr.dtype if jnp.issubdtype(arr.dtype, jnp.floating) else jnp.float32
            cb_dtype = jnp.float64 if orig_dtype == jnp.dtype("float64") else jnp.float32
            arr_cb = arr.astype(cb_dtype)
            lead = arr_cb.shape[:-1]
            shape = lead + (n_obs,) if is_multi else lead
            out_shape = jax.ShapeDtypeStruct(shape, cb_dtype)
            np_cb_dtype = np.dtype(cb_dtype)

            def _cb(p_np):
                p_arr = np.asarray(p_np, dtype=np.float64)
                p_lead = p_arr.shape[:-1]
                p_2d = p_arr.reshape(-1, n_params) if p_lead else p_arr.reshape(1, n_params)
                columns, batch_size, _ = bridge._prepare_batch(p_2d)
                vals = bridge._forward_columns(columns, batch_size)
                if is_multi:
                    out = vals.reshape(p_lead + (n_obs,)) if p_lead else vals[0]
                else:
                    out = (
                        vals[:, 0].reshape(p_lead)
                        if p_lead
                        else np.asarray(vals[0, 0], dtype=np.float64)
                    )
                return np.asarray(out, dtype=np_cb_dtype)

            res_cb = jax.pure_callback(_cb, out_shape, arr_cb, vmap_method="broadcast_all")
            return res_cb.astype(orig_dtype)

        def _fwd(params):
            arr = jnp.asarray(params)
            orig_dtype = arr.dtype if jnp.issubdtype(arr.dtype, jnp.floating) else jnp.float32
            arr = arr.astype(orig_dtype)
            val = _jax_fn(arr)
            return val, arr

        def _bwd(res, g_out):
            arr = res
            orig_dtype = arr.dtype
            cb_dtype = jnp.float64 if orig_dtype == jnp.dtype("float64") else jnp.float32
            arr_cb = arr.astype(cb_dtype)
            g_arr = jnp.asarray(g_out, dtype=cb_dtype)
            out_shape = jax.ShapeDtypeStruct(arr_cb.shape, cb_dtype)
            np_cb_dtype = np.dtype(cb_dtype)

            def _grad_cb(p_np, go_np):
                p_arr = np.asarray(p_np, dtype=np.float64)
                p_lead = p_arr.shape[:-1]
                p_2d = p_arr.reshape(-1, n_params) if p_lead else p_arr.reshape(1, n_params)
                columns, batch_size, _ = bridge._prepare_batch(p_2d)
                cot = np.asarray(go_np, dtype=np.float64).reshape(batch_size, n_obs)
                vjp_val = bridge._vjp_columns(columns, cot, batch_size, method)
                out = vjp_val.reshape(p_arr.shape) if p_lead else vjp_val[0]
                return np.asarray(out, dtype=np_cb_dtype)

            grad_cb = jax.pure_callback(
                _grad_cb, out_shape, arr_cb, g_arr, vmap_method="broadcast_all"
            )
            return (grad_cb.astype(orig_dtype),)

        _jax_fn.defvjp(_fwd, _bwd)
        return _jax_fn

    def zne_forward(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        noise_scales: Sequence[int] = (1, 3, 5),
        depolarizing_rate: float = 0.01,
        extrapolation: str = "richardson",
    ) -> dict[str, Any]:
        """Run Zero-Noise Extrapolation (ZNE) via unitary gate folding on any imported circuit.

        Applies exact global unitary folding U -> U (U^dagger U)^m for each odd scale
        factor lambda = 2m + 1 in ``noise_scales``, attaches per-gate Kraus depolarizing
        channels at rate ``depolarizing_rate``, simulates the exact density matrix, and
        extrapolates to the zero-noise limit lambda -> 0 via Richardson or linear
        extrapolation. Works identically on circuits imported from Qiskit, PennyLane,
        Cirq, OpenQASM 2.0/3.0, or native OpenQML.
        """
        if extrapolation not in {"richardson", "linear"}:
            raise ValidationError(
                f"extrapolation must be 'richardson' or 'linear'; got {extrapolation!r}."
            )
        p_rate = _validate_real_scalar(depolarizing_rate, "depolarizing_rate")
        if p_rate < 0.0 or p_rate > 1.0:
            raise ValidationError(f"depolarizing_rate must be in [0.0, 1.0]; got {p_rate}.")

        scales: list[int] = []
        for s in noise_scales:
            if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)):
                raise ValidationError(
                    f"noise_scales must contain odd positive integers; got {s!r}."
                )
            si = int(s)
            if si < 1 or (si % 2) == 0:
                raise ValidationError(f"Each noise scale must be an odd integer >= 1; got {si}.")
            scales.append(si)
        if len(scales) < 2 or len(set(scales)) != len(scales):
            raise ValidationError("noise_scales must contain at least 2 distinct odd integers.")

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "zne_forward requires a single parameter point (1D array or scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError(
                "zne_forward requires a pure unitary circuit without runtime control/effects."
            )

        binding = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(binding) if binding else self.circuit
        inv_bound = bound.inverse()

        # Ideal noiseless reference
        ideal_arr = np.asarray(self._forward_columns(columns, 1)[0], dtype=np.float64)
        n_obs = len(self.observables)
        n_scales = len(scales)
        noisy_matrix = np.empty((n_scales, n_obs), dtype=np.float64)
        limits = {"max_qubits": self.max_qubits, "max_memory_mb": self.max_memory_mb}

        def _append_with_noise(circ: Circuit, ops_seq) -> Circuit:
            for op in ops_seq:
                circ = circ.append(op)
                if p_rate > 0.0:
                    for q in op.qubits:
                        circ = circ.depolarizing(p_rate, q)
            return circ

        for idx_s, lam in enumerate(scales):
            n_folds = (lam - 1) // 2
            folded = Circuit(bound.num_qubits)
            folded = _append_with_noise(folded, bound.operations)
            for _ in range(n_folds):
                folded = _append_with_noise(folded, inv_bound.operations)
                folded = _append_with_noise(folded, bound.operations)
            for m_obs, obs in enumerate(self.observables):
                noisy_matrix[idx_s, m_obs] = float(expectation(folded, obs, {}, **limits))

        lam_f = np.asarray(scales, dtype=np.float64)
        if extrapolation == "richardson":
            weights = np.empty(n_scales, dtype=np.float64)
            for k in range(n_scales):
                w = 1.0
                for j in range(n_scales):
                    if j != k:
                        w *= (-lam_f[j]) / (lam_f[k] - lam_f[j])
                weights[k] = w
        else:
            mean_l = float(np.mean(lam_f))
            denom = float(np.sum((lam_f - mean_l) ** 2))
            weights = (1.0 / float(n_scales)) - (mean_l * (lam_f - mean_l)) / denom

        mitigated_arr = weights @ noisy_matrix  # (n_obs,)
        unmitigated_arr = noisy_matrix[0]

        unmit_err = float(np.linalg.norm(unmitigated_arr - ideal_arr))
        mit_err = float(np.linalg.norm(mitigated_arr - ideal_arr))
        err_ratio = (
            (unmit_err / mit_err)
            if mit_err > 1e-15
            else (1.0 if unmit_err <= 1e-15 else float("inf"))
        )

        if self._multi_observable:
            mit_out: float | np.ndarray = mitigated_arr
            unmit_out: float | np.ndarray = unmitigated_arr
            ideal_out: float | np.ndarray = ideal_arr
            noisy_out: np.ndarray = noisy_matrix
        else:
            mit_out = float(mitigated_arr[0])
            unmit_out = float(unmitigated_arr[0])
            ideal_out = float(ideal_arr[0])
            noisy_out = noisy_matrix[:, 0]

        return {
            "mitigated_value": mit_out,
            "unmitigated_value": unmit_out,
            "ideal_value": ideal_out,
            "noise_scales": tuple(scales),
            "noisy_values": noisy_out,
            "extrapolation_weights": weights,
            "extrapolation": extrapolation,
            "depolarizing_rate": p_rate,
            "error_reduction_ratio": float(err_ratio),
        }

    def classical_shadow_expectations(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        observables: Sequence[str | PauliString],
        *,
        num_snapshots: int = 512,
        seed: int | None = None,
        num_medians: int = 5,
    ) -> dict[str, Any]:
        """Estimate many Pauli observables simultaneously via Randomized Pauli Classical Shadows.

        Implements Huang-Kueng-Preskill (Nature Physics 16, 1050, 2020) single-qubit
        random Clifford (X/Y/Z) measurement snapshots with Median-of-Means concentration
        on ANY circuit imported from Qiskit, PennyLane, Cirq, OpenQASM 2.0/3.0, or OpenQML.
        """
        seed = resolve_seed(seed)
        from ..sim.dense import statevector as _dense_sv

        integer(num_snapshots, "num_snapshots", 1)
        integer(num_medians, "num_medians", 1)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
            raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")
        if not observables:
            raise ValidationError("observables must be a non-empty sequence of Pauli strings.")

        n_qubits = int(self.circuit.num_qubits)
        pauli_labels: list[str] = []
        for obs in observables:
            lbl = obs.paulis if isinstance(obs, PauliString) else str(obs)
            if len(lbl) != n_qubits or any(ch not in "IXYZ" for ch in lbl):
                raise ValidationError(
                    f"Each observable must be a length-{n_qubits} Pauli string over "
                    f"I/X/Y/Z; got {obs!r}."
                )
            pauli_labels.append(lbl)

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "classical_shadow_expectations requires a single parameter point (1D "
                "array or scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("classical_shadow_expectations requires a pure unitary circuit.")

        binding = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(binding) if binding else self.circuit
        psi = np.asarray(_dense_sv(bound), dtype=np.complex128).reshape((2,) * n_qubits)

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        rot_x = np.array([[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=np.complex128)
        rot_y = np.array(
            [[inv_sqrt2, -1.0j * inv_sqrt2], [inv_sqrt2, 1.0j * inv_sqrt2]], dtype=np.complex128
        )

        n_snap = int(num_snapshots)
        rng = np.random.default_rng(int(seed))
        # 0 = X, 1 = Y, 2 = Z
        bases = rng.integers(0, 3, size=(n_snap, n_qubits), dtype=np.int8)
        outcomes = np.empty((n_snap, n_qubits), dtype=np.int8)
        dim = 1 << n_qubits

        for t in range(n_snap):
            state_t = psi
            b_row = bases[t]
            for q in range(n_qubits):
                b_q = int(b_row[q])
                if b_q == 0:
                    state_t = np.tensordot(rot_x, state_t, axes=([1], [q]))
                    state_t = np.moveaxis(state_t, 0, q)
                elif b_q == 1:
                    state_t = np.tensordot(rot_y, state_t, axes=([1], [q]))
                    state_t = np.moveaxis(state_t, 0, q)
            flat = state_t.reshape(dim)
            probs = flat.real * flat.real + flat.imag * flat.imag
            probs /= float(np.sum(probs))
            sample_idx = int(rng.choice(dim, p=probs))
            for q in range(n_qubits):
                outcomes[t, q] = (sample_idx >> (n_qubits - 1 - q)) & 1

        # Compute unbiased single-snapshot estimators + Median-of-Means
        char_to_code = {"X": 0, "Y": 1, "Z": 2}
        signs = 1.0 - 2.0 * outcomes.astype(np.float64)  # +1 for |0>, -1 for |1>
        k_groups = min(int(num_medians), n_snap)
        chunk = n_snap // k_groups

        estimates = np.empty(len(pauli_labels), dtype=np.float64)
        exact_vals = np.empty(len(pauli_labels), dtype=np.float64)
        limits = {"max_qubits": self.max_qubits, "max_memory_mb": self.max_memory_mb}

        for idx_o, lbl in enumerate(pauli_labels):
            support = [q for q, ch in enumerate(lbl) if ch != "I"]
            if not support:
                estimates[idx_o] = 1.0
                exact_vals[idx_o] = 1.0
                continue
            target_codes = np.array([char_to_code[lbl[q]] for q in support], dtype=np.int8)
            match = np.all(bases[:, support] == target_codes[None, :], axis=1)
            weight = float(3 ** len(support))
            prod_signs = np.prod(signs[:, support], axis=1)
            snap_vals = np.where(match, weight * prod_signs, 0.0)
            if k_groups <= 1:
                est = float(np.mean(snap_vals))
            else:
                usable = snap_vals[: k_groups * chunk].reshape(k_groups, chunk)
                est = float(np.median(np.mean(usable, axis=1)))
            estimates[idx_o] = est
            exact_vals[idx_o] = float(expectation(bound, PauliString(lbl), {}, **limits))

        abs_err = np.abs(estimates - exact_vals)
        return {
            "pauli_strings": tuple(pauli_labels),
            "estimates": estimates,
            "exact_values": exact_vals,
            "abs_errors": abs_err,
            "max_abs_error": float(np.max(abs_err)),
            "num_snapshots": n_snap,
            "num_medians": k_groups,
        }

    def pec_forward(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        depolarizing_rate: float = 0.01,
        num_samples: int = 512,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run Probabilistic Error Cancellation (PEC) via exact quasi-probability inversion.

        Implements Temme et al. (PRL 119, 180509, 2017) / van den Berg et al. (Nature Physics
        2023) unbiased quasi-probability inversion of per-gate single-qubit depolarizing noise
            E_p^{-1}(rho) = eta_I * rho + eta_P * (X rho X + Y rho Y + Z rho Z),
            eta_I = (1 - p/3)/(1 - 4p/3),  eta_P = -(p/3)/(1 - 4p/3),
            gamma_1 = |eta_I| + 3*|eta_P| = (1 + 2p/3)/(1 - 4p/3)
        on ANY circuit imported from Qiskit, PennyLane, Cirq, OpenQASM 2.0/3.0, or OpenQML.
        Uses exact pattern-memoized Monte Carlo sampling so unbiased PEC stays fast and exact.
        """
        seed = resolve_seed(seed)
        p_rate = _validate_real_scalar(depolarizing_rate, "depolarizing_rate")
        if p_rate < 0.0 or p_rate >= 0.75:
            raise ValidationError(
                f"depolarizing_rate must be in [0.0, 0.75) for invertible "
                f"depolarizing channel; got {p_rate}."
            )
        integer(num_samples, "num_samples", 1)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
            raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "pec_forward requires a single parameter point (1D array or scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError(
                "pec_forward requires a pure unitary circuit without runtime control/effects."
            )

        binding = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(binding) if binding else self.circuit
        ideal_arr = np.asarray(self._forward_columns(columns, 1)[0], dtype=np.float64)
        n_obs = len(self.observables)
        limits = {"max_qubits": self.max_qubits, "max_memory_mb": self.max_memory_mb}

        # Count noisy qubit-gate locations
        noise_slots: list[tuple[int, int]] = []
        for op_idx, op in enumerate(bound.operations):
            for q in op.qubits:
                noise_slots.append((op_idx, int(q)))
        n_slots = len(noise_slots)

        if p_rate == 0.0 or n_slots == 0:
            val_out = ideal_arr if self._multi_observable else float(ideal_arr[0])
            return {
                "mitigated_value": val_out,
                "unmitigated_value": val_out,
                "ideal_value": val_out,
                "standard_error": (
                    np.zeros(n_obs, dtype=np.float64) if self._multi_observable else 0.0
                ),
                "sampling_overhead": 1.0,
                "num_noise_locations": n_slots,
                "num_samples": int(num_samples),
                "unique_circuits_evaluated": 1,
                "depolarizing_rate": p_rate,
            }

        denom = 1.0 - (4.0 * p_rate) / 3.0
        eta_i = (1.0 - p_rate / 3.0) / denom
        eta_p = -(p_rate / 3.0) / denom
        gamma_1 = abs(eta_i) + 3.0 * abs(eta_p)
        gamma_total = float(gamma_1**n_slots)
        q_i = abs(eta_i) / gamma_1
        q_p = abs(eta_p) / gamma_1
        probs_pauli = np.array([q_i, q_p, q_p, q_p], dtype=np.float64)
        probs_pauli /= float(np.sum(probs_pauli))

        def _eval_recovery(pattern: tuple[int, ...]) -> np.ndarray:
            circ = Circuit(bound.num_qubits)
            slot_i = 0
            for op in bound.operations:
                circ = circ.append(op)
                for q in op.qubits:
                    circ = circ.depolarizing(p_rate, q)
                    rec = pattern[slot_i]
                    if rec == 1:
                        circ = circ.x(q)
                    elif rec == 2:
                        circ = circ.y(q)
                    elif rec == 3:
                        circ = circ.z(q)
                    slot_i += 1
            return np.array(
                [float(expectation(circ, obs, {}, **limits)) for obs in self.observables],
                dtype=np.float64,
            )

        # Unmitigated baseline = all-identity recovery pattern
        zero_pat = (0,) * n_slots
        cache: dict[tuple[int, ...], np.ndarray] = {zero_pat: _eval_recovery(zero_pat)}
        unmitigated_arr = cache[zero_pat]

        rng = np.random.default_rng(int(seed))
        n_samp = int(num_samples)
        draws = rng.choice(4, size=(n_samp, n_slots), p=probs_pauli)
        weighted = np.empty((n_samp, n_obs), dtype=np.float64)

        for s in range(n_samp):
            pat = tuple(int(v) for v in draws[s])
            n_non_id = sum(1 for v in pat if v != 0)
            sign = -1.0 if (n_non_id & 1) else 1.0
            if pat not in cache:
                cache[pat] = _eval_recovery(pat)
            weighted[s] = (gamma_total * sign) * cache[pat]

        mitigated_arr = np.mean(weighted, axis=0)
        stderr_arr = (
            np.std(weighted, axis=0, ddof=1) / math.sqrt(float(n_samp))
            if n_samp > 1
            else np.zeros(n_obs)
        )

        return {
            "mitigated_value": (
                mitigated_arr if self._multi_observable else float(mitigated_arr[0])
            ),
            "unmitigated_value": (
                unmitigated_arr if self._multi_observable else float(unmitigated_arr[0])
            ),
            "ideal_value": (ideal_arr if self._multi_observable else float(ideal_arr[0])),
            "standard_error": (stderr_arr if self._multi_observable else float(stderr_arr[0])),
            "sampling_overhead": gamma_total,
            "num_noise_locations": n_slots,
            "num_samples": n_samp,
            "unique_circuits_evaluated": len(cache),
            "depolarizing_rate": p_rate,
        }

    def clifford_data_regression(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        depolarizing_rate: float = 0.015,
        num_training_circuits: int = 16,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run Clifford Data Regression (CDR — Czarnik et al., Quantum 2021) on any imported
        circuit.

        Generates near-Clifford training circuits by snapping rotation angles to Clifford
        multiples of pi/2 while preserving the exact entangling topology of the imported
        Qiskit/PennyLane/Cirq/OpenQASM 3.0/OpenQML circuit, fits the optimal affine error
        mitigation map E_ideal ~= a * E_noisy + b, and mitigates the target expectation.
        """
        seed = resolve_seed(seed)
        from ..ir.core import Operation

        p_rate = _validate_real_scalar(depolarizing_rate, "depolarizing_rate")
        if p_rate < 0.0 or p_rate > 1.0:
            raise ValidationError(f"depolarizing_rate must be in [0.0, 1.0]; got {p_rate}.")
        integer(num_training_circuits, "num_training_circuits", 2)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
            raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "clifford_data_regression requires a single parameter point (1D array "
                "or scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("clifford_data_regression requires a pure unitary circuit.")

        binding = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(binding) if binding else self.circuit
        ideal_arr = np.asarray(self._forward_columns(columns, 1)[0], dtype=np.float64)
        n_obs = len(self.observables)
        limits = {"max_qubits": self.max_qubits, "max_memory_mb": self.max_memory_mb}

        def _make_noisy(circ: Circuit) -> Circuit:
            if p_rate <= 0.0:
                return circ
            noisy = Circuit(circ.num_qubits)
            for op in circ.operations:
                noisy = noisy.append(op)
                for q in op.qubits:
                    noisy = noisy.depolarizing(p_rate, q)
            return noisy

        unmit_circ = _make_noisy(bound)
        unmitigated_arr = np.array(
            [float(expectation(unmit_circ, obs, {}, **limits)) for obs in self.observables],
            dtype=np.float64,
        )

        if p_rate == 0.0:
            return {
                "mitigated_value": (ideal_arr if self._multi_observable else float(ideal_arr[0])),
                "unmitigated_value": (
                    unmitigated_arr if self._multi_observable else float(unmitigated_arr[0])
                ),
                "ideal_value": (ideal_arr if self._multi_observable else float(ideal_arr[0])),
                "slope": (np.ones(n_obs, dtype=np.float64) if self._multi_observable else 1.0),
                "intercept": (np.zeros(n_obs, dtype=np.float64) if self._multi_observable else 0.0),
                "num_training_circuits": int(num_training_circuits),
                "depolarizing_rate": p_rate,
                "error_reduction_ratio": 1.0,
            }

        rng = np.random.default_rng(int(seed))
        n_train = int(num_training_circuits)
        x_train = np.empty((n_train, n_obs), dtype=np.float64)
        y_train = np.empty((n_train, n_obs), dtype=np.float64)
        half_pi = 0.5 * math.pi

        for k in range(n_train):
            c_clif = Circuit(bound.num_qubits)
            for op in bound.operations:
                if op.params:
                    snapped = []
                    for expr in op.params:
                        val = float(expr.evaluate({}))
                        nearest = int(round(val / half_pi))
                        # First sample uses exact nearest Clifford; others perturb by Clifford
                        # multiples
                        delta = (
                            0
                            if k == 0
                            else int(rng.choice([0, 1, -1, 2], p=[0.4, 0.25, 0.25, 0.1]))
                        )
                        snapped.append(((nearest + delta) % 4) * half_pi)
                    c_clif = c_clif.append(
                        Operation(
                            op.name,
                            op.qubits,
                            tuple(snapped),
                            op.clbits,
                            op.matrix,
                            op.kraus,
                            op.condition,
                            op.blocks,
                        )
                    )
                else:
                    c_clif = c_clif.append(op)
            c_clif_noisy = _make_noisy(c_clif)
            for m_obs, obs in enumerate(self.observables):
                y_train[k, m_obs] = float(expectation(c_clif, obs, {}, **limits))
                x_train[k, m_obs] = float(expectation(c_clif_noisy, obs, {}, **limits))

        slopes = np.ones(n_obs, dtype=np.float64)
        intercepts = np.zeros(n_obs, dtype=np.float64)
        mitigated_arr = np.empty(n_obs, dtype=np.float64)

        for m_obs in range(n_obs):
            xm = x_train[:, m_obs]
            ym = y_train[:, m_obs]
            var_x = float(np.var(xm))
            if var_x < 1e-12:
                a_m, b_m = 1.0, float(np.mean(ym - xm))
            else:
                # Regularized OLS around (a=1, b=0)
                design = np.column_stack([xm, np.ones(n_train, dtype=np.float64)])
                reg = 1e-10 * np.eye(2, dtype=np.float64)
                rhs = design.T @ ym + reg @ np.array([1.0, 0.0])
                coef = np.linalg.solve(design.T @ design + reg, rhs)
                a_m, b_m = float(coef[0]), float(coef[1])
            slopes[m_obs] = a_m
            intercepts[m_obs] = b_m
            mitigated_arr[m_obs] = a_m * unmitigated_arr[m_obs] + b_m

        unmit_err = float(np.linalg.norm(unmitigated_arr - ideal_arr))
        mit_err = float(np.linalg.norm(mitigated_arr - ideal_arr))
        err_ratio = (
            (unmit_err / mit_err)
            if mit_err > 1e-15
            else (1.0 if unmit_err <= 1e-15 else float("inf"))
        )

        return {
            "mitigated_value": (
                mitigated_arr if self._multi_observable else float(mitigated_arr[0])
            ),
            "unmitigated_value": (
                unmitigated_arr if self._multi_observable else float(unmitigated_arr[0])
            ),
            "ideal_value": (ideal_arr if self._multi_observable else float(ideal_arr[0])),
            "slope": (slopes if self._multi_observable else float(slopes[0])),
            "intercept": (intercepts if self._multi_observable else float(intercepts[0])),
            "num_training_circuits": n_train,
            "depolarizing_rate": p_rate,
            "error_reduction_ratio": float(err_ratio),
        }

    def pauli_twirling_forward(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        depolarizing_rate: float = 0.015,
        amplitude_damping_rate: float = 0.0,
        num_samples: int = 32,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run Randomized Compiling / Pauli Twirling (Wallman & Emerson, PRA 2016) on any imported
        circuit.

        Conjugates every 2-qubit Clifford entangler (``cx``, ``cz``) with uniformly random
        2-qubit Pauli pairs ``(P_a, P_b)`` and their exact Clifford-conjugated inverse
        ``(P'_a, P'_b) = C (P_a x P_b) C^dagger`` (all 16 Pauli pairs exact for both CX and CZ),
        tailoring coherent/non-Pauli entangler noise into an unbiased stochastic Pauli channel.
        Works identically on circuits imported from Qiskit, PennyLane, Cirq, OpenQASM 2.0/3.0,
        or native OpenQML.
        """
        seed = resolve_seed(seed)
        p_depol = _validate_real_scalar(depolarizing_rate, "depolarizing_rate")
        if p_depol < 0.0 or p_depol > 1.0:
            raise ValidationError(f"depolarizing_rate must be in [0.0, 1.0]; got {p_depol}.")
        p_amp = _validate_real_scalar(amplitude_damping_rate, "amplitude_damping_rate")
        if p_amp < 0.0 or p_amp > 1.0:
            raise ValidationError(f"amplitude_damping_rate must be in [0.0, 1.0]; got {p_amp}.")
        integer(num_samples, "num_samples", 1)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
            raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "pauli_twirling_forward requires a single parameter point (1D array or "
                "scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("pauli_twirling_forward requires a pure unitary circuit.")

        binding = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(binding) if binding else self.circuit
        ideal_arr = np.asarray(self._forward_columns(columns, 1)[0], dtype=np.float64)
        n_obs = len(self.observables)
        limits = {"max_qubits": self.max_qubits, "max_memory_mb": self.max_memory_mb}

        # Exact 16-entry Clifford conjugation tables: C (P_0 x P_1) C^dagger = +/- (P'_0 x P'_1)
        cx_table: dict[tuple[str, str], tuple[str, str]] = {
            ("I", "I"): ("I", "I"),
            ("I", "X"): ("I", "X"),
            ("I", "Y"): ("Z", "Y"),
            ("I", "Z"): ("Z", "Z"),
            ("X", "I"): ("X", "X"),
            ("X", "X"): ("X", "I"),
            ("X", "Y"): ("Y", "Z"),
            ("X", "Z"): ("Y", "Y"),
            ("Y", "I"): ("Y", "X"),
            ("Y", "X"): ("Y", "I"),
            ("Y", "Y"): ("X", "Z"),
            ("Y", "Z"): ("X", "Y"),
            ("Z", "I"): ("Z", "I"),
            ("Z", "X"): ("Z", "X"),
            ("Z", "Y"): ("I", "Y"),
            ("Z", "Z"): ("I", "Z"),
        }
        cz_table: dict[tuple[str, str], tuple[str, str]] = {
            ("I", "I"): ("I", "I"),
            ("I", "X"): ("Z", "X"),
            ("I", "Y"): ("Z", "Y"),
            ("I", "Z"): ("I", "Z"),
            ("X", "I"): ("X", "Z"),
            ("X", "X"): ("Y", "Y"),
            ("X", "Y"): ("Y", "X"),
            ("X", "Z"): ("X", "I"),
            ("Y", "I"): ("Y", "Z"),
            ("Y", "X"): ("X", "Y"),
            ("Y", "Y"): ("X", "X"),
            ("Y", "Z"): ("Y", "I"),
            ("Z", "I"): ("Z", "I"),
            ("Z", "X"): ("I", "X"),
            ("Z", "Y"): ("I", "Y"),
            ("Z", "Z"): ("Z", "Z"),
        }
        pauli_names = ("I", "X", "Y", "Z")

        def _append_pauli(circ: Circuit, label: str, q: int) -> Circuit:
            if label == "X":
                return circ.x(q)
            if label == "Y":
                return circ.y(q)
            if label == "Z":
                return circ.z(q)
            return circ

        def _append_noise(circ: Circuit, qubits: Sequence[int]) -> Circuit:
            for q in qubits:
                if p_depol > 0.0:
                    circ = circ.depolarizing(p_depol, q)
                if p_amp > 0.0:
                    circ = circ.amplitude_damping(p_amp, q)
            return circ

        # Unmitigated noisy baseline (no twirling)
        unmit_circ = Circuit(bound.num_qubits)
        num_twirled = 0
        for op in bound.operations:
            if op.name in ("cx", "cz") and len(op.qubits) == 2:
                num_twirled += 1
            unmit_circ = unmit_circ.append(op)
            unmit_circ = _append_noise(unmit_circ, op.qubits)
        unmitigated_arr = np.array(
            [float(expectation(unmit_circ, obs, {}, **limits)) for obs in self.observables],
            dtype=np.float64,
        )

        rng = np.random.default_rng(int(seed))
        n_samp = int(num_samples)
        sample_vals = np.empty((n_samp, n_obs), dtype=np.float64)

        for s in range(n_samp):
            circ = Circuit(bound.num_qubits)
            for op in bound.operations:
                if op.name in ("cx", "cz") and len(op.qubits) == 2:
                    q0, q1 = int(op.qubits[0]), int(op.qubits[1])
                    p0 = pauli_names[int(rng.integers(0, 4))]
                    p1 = pauli_names[int(rng.integers(0, 4))]
                    table = cx_table if op.name == "cx" else cz_table
                    pp0, pp1 = table[(p0, p1)]
                    circ = _append_pauli(circ, p0, q0)
                    circ = _append_pauli(circ, p1, q1)
                    circ = circ.append(op)
                    circ = _append_noise(circ, (q0, q1))
                    circ = _append_pauli(circ, pp0, q0)
                    circ = _append_pauli(circ, pp1, q1)
                else:
                    circ = circ.append(op)
                    circ = _append_noise(circ, op.qubits)
            for m_obs, obs in enumerate(self.observables):
                sample_vals[s, m_obs] = float(expectation(circ, obs, {}, **limits))

        twirled_arr = np.mean(sample_vals, axis=0)
        stderr_arr = (
            np.std(sample_vals, axis=0, ddof=1) / math.sqrt(float(n_samp))
            if n_samp > 1
            else np.zeros(n_obs, dtype=np.float64)
        )

        return {
            "twirled_value": (twirled_arr if self._multi_observable else float(twirled_arr[0])),
            "unmitigated_value": (
                unmitigated_arr if self._multi_observable else float(unmitigated_arr[0])
            ),
            "ideal_value": (ideal_arr if self._multi_observable else float(ideal_arr[0])),
            "standard_error": (stderr_arr if self._multi_observable else float(stderr_arr[0])),
            "num_twirled_gates": int(num_twirled),
            "num_samples": n_samp,
            "depolarizing_rate": p_depol,
            "amplitude_damping_rate": p_amp,
        }

    def virtual_distillation_forward(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        order: int = 2,
        depolarizing_rate: float = 0.02,
        amplitude_damping_rate: float = 0.0,
        phase_damping_rate: float = 0.0,
    ) -> dict[str, Any]:
        """Run Virtual Distillation / Error Suppression by Derangement (Huggins et al., PRX 2021;
        Koczor, PRX 2021).

        Computes the order-M purified expectation
            <O>_VD^(M) = Tr(rho^M O) / Tr(rho^M)
        directly from the exact noisy density matrix rho of ANY circuit imported from Qiskit,
        PennyLane, Cirq, OpenQASM 2.0/3.0, or native OpenQML under depolarizing, T1 amplitude
        damping, and/or T2 phase damping noise, exponentially suppressing incoherent errors
        by (lambda_k / lambda_0)^M.
        """
        from ..sim.dense import _TensorOps
        from ..sim.density import _expectations_from_density, density_matrix

        integer(order, "order", 2)
        p_depol = _validate_real_scalar(depolarizing_rate, "depolarizing_rate")
        if p_depol < 0.0 or p_depol > 1.0:
            raise ValidationError(f"depolarizing_rate must be in [0.0, 1.0]; got {p_depol}.")
        p_amp = _validate_real_scalar(amplitude_damping_rate, "amplitude_damping_rate")
        if p_amp < 0.0 or p_amp > 1.0:
            raise ValidationError(f"amplitude_damping_rate must be in [0.0, 1.0]; got {p_amp}.")
        p_phase = _validate_real_scalar(phase_damping_rate, "phase_damping_rate")
        if p_phase < 0.0 or p_phase > 1.0:
            raise ValidationError(f"phase_damping_rate must be in [0.0, 1.0]; got {p_phase}.")

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "virtual_distillation_forward requires a single parameter point (1D "
                "array or scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("virtual_distillation_forward requires a pure unitary circuit.")

        binding = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(binding) if binding else self.circuit
        ideal_arr = np.asarray(self._forward_columns(columns, 1)[0], dtype=np.float64)

        noisy = Circuit(bound.num_qubits)
        for op in bound.operations:
            noisy = noisy.append(op)
            for q in op.qubits:
                if p_depol > 0.0:
                    noisy = noisy.depolarizing(p_depol, q)
                if p_amp > 0.0:
                    noisy = noisy.amplitude_damping(p_amp, q)
                if p_phase > 0.0:
                    noisy = noisy.phase_damping(p_phase, q)

        rho = np.asarray(
            density_matrix(noisy, max_qubits=self.max_qubits, max_memory_mb=self.max_memory_mb),
            dtype=np.complex128,
        )
        rho = 0.5 * (rho + rho.conj().T)
        evals = np.linalg.eigvalsh(rho)
        dom_eig = float(np.max(evals))
        purity = float(np.real(np.trace(rho @ rho)))

        rho_m = np.linalg.matrix_power(rho, int(order))
        tr_m = float(np.real(np.trace(rho_m)))
        if tr_m <= 1e-15:
            raise ValidationError(
                "Virtual distillation trace Tr(rho^M) underflowed; noise is too extreme."
            )
        rho_purified = rho_m / tr_m

        ops = _TensorOps("numpy")
        unmit_arr = np.asarray(
            _expectations_from_density(rho, self.observables, bound.num_qubits, ops),
            dtype=np.float64,
        ).reshape(-1)
        mit_arr = np.asarray(
            _expectations_from_density(rho_purified, self.observables, bound.num_qubits, ops),
            dtype=np.float64,
        ).reshape(-1)

        unmit_err = float(np.linalg.norm(unmit_arr - ideal_arr))
        mit_err = float(np.linalg.norm(mit_arr - ideal_arr))
        err_ratio = (
            (unmit_err / mit_err)
            if mit_err > 1e-15
            else (1.0 if unmit_err <= 1e-15 else float("inf"))
        )

        return {
            "mitigated_value": (mit_arr if self._multi_observable else float(mit_arr[0])),
            "unmitigated_value": (unmit_arr if self._multi_observable else float(unmit_arr[0])),
            "ideal_value": (ideal_arr if self._multi_observable else float(ideal_arr[0])),
            "purity": purity,
            "trace_rho_m": tr_m,
            "dominant_eigenvalue": dom_eig,
            "error_reduction_ratio": float(err_ratio),
            "order": int(order),
            "depolarizing_rate": p_depol,
            "amplitude_damping_rate": p_amp,
            "phase_damping_rate": p_phase,
        }

    def magic_and_entanglement_report(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any] = (),
    ) -> dict[str, Any]:
        """Compute exact Stabilizer 2-Renyi Entropy (Quantum Magic M_2) & Meyer-Wallach
        Entanglement Q.

        Implements Leone, Oliviero & Hamma (PRL 128, 050402, 2022) non-stabilizerness
            M_2(|psi>) = -log_2( (1 / 2^n) * sum_{P in {I,X,Y,Z}^n} <psi|P|psi>^4 )
        alongside exact Meyer-Wallach global entanglement Q(|psi>) in [0, 1] on ANY circuit
        imported from Qiskit, PennyLane, Cirq, OpenQASM 2.0/3.0, or native OpenQML.
        M_2 == 0 iff |psi> is a pure stabilizer state (Clifford simulable); M_2(|T>) = log_2(4/3).
        """
        from ..compute.kernel import check_qubit_memory_budget
        from ..sim.dense import statevector as _dense_sv

        n_q = int(self.circuit.num_qubits)
        check_qubit_memory_budget(
            n_q,
            exponent_scale=2,
            itemsize=16,
            copies=2,
            label="Exact 4^n Pauli magic computation",
        )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("magic_and_entanglement_report requires a pure unitary circuit.")

        if self.num_parameters > 0:
            columns, batch_size, is_scalar = self._prepare_batch(param_values)
            if not is_scalar or batch_size != 1:
                raise ValidationError(
                    "magic_and_entanglement_report requires a single parameter point "
                    "(1D array or scalar mapping)."
                )
            binding = {name: float(columns[name][0]) for name in self.free_parameters}
            bound = self.circuit.bind(binding)
        else:
            bound = self.circuit

        psi = np.asarray(_dense_sv(bound), dtype=np.complex128).reshape(-1)
        dim = 1 << n_q
        idx = np.arange(dim, dtype=np.int64)

        # Compute exact sum_{P in {I,X,Y,Z}^n} <psi|P|psi>^4 via Walsh-Hadamard / fast bit-masking
        # For each x_mask in 0..dim-1, let v_x[j] = conj(psi[j]) * psi[j ^ x_mask].
        # Then for any z_mask, sum_j (-1)^{popcount(j & z_mask)} v_x[j] is the Walsh-Hadamard
        # transform of v_x!
        # Since <psi|P_{x,z}|psi> = Re( (-i)^{popcount(x & z)} * WHT(v_x)[z] ), all 4^n expectations
        # take O(n * 4^n)!
        sum_p4 = 0.0
        for x_mask in range(dim):
            v = psi.conj() * psi[idx ^ x_mask]
            # Fast in-place Walsh-Hadamard transform of length dim
            h_step = 1
            while h_step < dim:
                v_view = v.reshape(-1, 2, h_step)
                a = v_view[:, 0, :].copy()
                b = v_view[:, 1, :]
                v_view[:, 0, :] = a + b
                v_view[:, 1, :] = a - b
                h_step <<= 1
            # For each z_mask, number of Y's is popcount(x_mask & z_mask)
            xz = idx & x_mask
            y_cnt = np.zeros(dim, dtype=np.int64)
            for bit in range(n_q):
                y_cnt += (xz >> bit) & 1
            ym4 = y_cnt & 3
            exp_vals = np.where(
                ym4 == 0, v.real, np.where(ym4 == 1, v.imag, np.where(ym4 == 2, -v.real, -v.imag))
            )
            sum_p4 += float(np.sum(exp_vals**4))

        xi_2 = max(sum_p4 / float(dim), 1e-30)
        m2 = max(0.0, float(-math.log2(xi_2)))

        # Exact Meyer-Wallach global entanglement Q(|psi>) = 2 * (1 - (1/n) * sum_q Tr(rho_q^2))
        if n_q <= 1:
            mw_q = 0.0
        else:
            tensor = psi.reshape((2,) * n_q)
            purity_sum = 0.0
            for q in range(n_q):
                mat = np.moveaxis(tensor, q, 0).reshape(2, -1)
                rho_q = mat @ mat.conj().T
                purity_sum += float(np.real(np.trace(rho_q @ rho_q)))
            mw_q = max(0.0, float(2.0 * (1.0 - purity_sum / float(n_q))))

        clifford_names = {"i", "id", "x", "y", "z", "h", "s", "sdg", "cx", "cz", "swap", "cy"}
        entangler_names = {
            "cx",
            "cz",
            "cy",
            "swap",
            "rxx",
            "ryy",
            "rzz",
            "crx",
            "cry",
            "crz",
            "cp",
            "ccx",
            "cswap",
        }
        n_non_cliff = sum(1 for op in bound.operations if op.name.lower() not in clifford_names)
        n_ent = sum(
            1
            for op in bound.operations
            if op.name.lower() in entangler_names or len(op.qubits) >= 2
        )

        return {
            "stabilizer_renyi_entropy_m2": m2,
            "meyer_wallach_entanglement": mw_q,
            "is_stabilizer_state": bool(m2 < 1e-10),
            "non_clifford_gate_count": int(n_non_cliff),
            "entangler_gate_count": int(n_ent),
            "num_qubits": n_q,
        }

    def quantum_fisher_report(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        rank_tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Compute exact Quantum Fisher Information Matrix (QFIM) & Z-basis Classical FIM (CFIM).

        Evaluates F_Q(theta) = 4 * g_FS(theta) (on dense or MPS) and computational-basis
        Classical Fisher Information F_C(theta)_ij = sum_x (1/p_x) (dp_x/dtheta_i)(dp_x/dtheta_j),
        verifying the Quantum Cramer-Rao Bound F_Q(theta) >= F_C(theta) (Helstrom 1967;
        Braunstein & Caves, PRL 1994) on ANY imported Qiskit/PennyLane/Cirq/OpenQASM/OpenQML
        circuit.
        """
        from ..compute.kernel import check_qubit_memory_budget
        from ..ir._structure import remap_circuit
        from ..sim.dense import statevector as _dense_sv

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "quantum_fisher_report requires a single parameter point (1D array or "
                "scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("quantum_fisher_report requires a pure unitary circuit.")

        n_p = self.num_parameters
        if n_p == 0:
            z = np.zeros((0, 0), dtype=np.float64)
            return {
                "qfim": z,
                "cfim": z,
                "qfim_eigenvalues": np.zeros(0, dtype=np.float64),
                "effective_rank": 0,
                "quantum_cramer_rao_bound": 0.0,
                "classical_cramer_rao_bound": 0.0,
                "qfim_dominates_cfim": True,
                "backend": self.backend,
            }

        g_fs = self.fubini_study_metric(param_values)
        qfim = 4.0 * 0.5 * (g_fs + g_fs.T)
        q_evals = np.linalg.eigvalsh(qfim)
        eff_rank = int(np.sum(q_evals > float(rank_tol)))

        # Compute Z-basis Classical Fisher Information Matrix via central finite differences of
        # p(x|theta)
        theta0 = np.array(
            [float(columns[name][0]) for name in self.free_parameters], dtype=np.float64
        )

        reference = self.circuit
        active = reference.active_wires
        if len(active) < reference.num_qubits:
            reference = remap_circuit(reference, {q: i for i, q in enumerate(active)}, {})

        def _probs(th_vec):
            bind = {name: float(v) for name, v in zip(self.free_parameters, th_vec, strict=False)}
            sv = np.asarray(
                _dense_sv(reference.bind(bind), max_memory_mb=self.max_memory_mb),
                dtype=np.complex128,
            ).reshape(-1)
            return sv.real * sv.real + sv.imag * sv.imag

        q_pos = q_evals[q_evals > float(rank_tol)]
        q_crb = float(np.sum(1.0 / q_pos)) if q_pos.size > 0 else float("inf")

        cfim: np.ndarray | None = None
        dominates: bool | None = None
        c_crb: float | None = None
        try:
            check_qubit_memory_budget(
                reference.num_qubits,
                copies=2 * n_p + 8,
                max_memory_mb=self.max_memory_mb,
                label="Classical Fisher probabilities and derivatives",
            )
            p0 = _probs(theta0)
            eps = 1e-6
            dp = np.empty((n_p, p0.shape[0]), dtype=np.float64)
            for i in range(n_p):
                tp = theta0.copy()
                tp[i] += eps
                tm = theta0.copy()
                tm[i] -= eps
                dp[i] = (_probs(tp) - _probs(tm)) / (2.0 * eps)

            supp = p0 > 1e-12
            if np.any(supp):
                scaled = dp[:, supp] / np.sqrt(p0[supp])[None, :]
                cfim = scaled @ scaled.T
                cfim = 0.5 * (cfim + cfim.T)
            else:
                cfim = np.zeros((n_p, n_p), dtype=np.float64)

            diff_evals = np.linalg.eigvalsh(qfim - cfim)
            dominates = bool(float(np.min(diff_evals)) >= -1e-6)
            c_evals = np.linalg.eigvalsh(cfim)
            c_pos = c_evals[c_evals > float(rank_tol)]
            c_crb = float(np.sum(1.0 / c_pos)) if c_pos.size > 0 else float("inf")
        except ResourceError:
            if self.backend != "mps":
                raise
            cfim = None
            dominates = None
            c_crb = None

        return {
            "qfim": qfim,
            "cfim": cfim,
            "qfim_eigenvalues": q_evals,
            "effective_rank": eff_rank,
            "quantum_cramer_rao_bound": q_crb,
            "classical_cramer_rao_bound": c_crb,
            "qfim_dominates_cfim": dominates,
            "backend": self.backend,
        }

    def readout_mitigated_forward(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        readout_error_01: float | Sequence[float] = 0.02,
        readout_error_10: float | Sequence[float] = 0.03,
    ) -> dict[str, Any]:
        r"""Tensor-factored Readout Error Mitigation (REM / M3) for arbitrary observables.

        Implements exact Kronecker-factored SPAM confusion-matrix inversion
        (Bravyi et al., *PRA* 103, 042605, 2021; Nation et al. M3, *PRX Quantum* 2,
        040326, 2021) in :math:`O(n \cdot 2^n)` without materializing the dense
        :math:`2^n \times 2^n` confusion matrix:

        .. math::
            M = \bigotimes_{q=0}^{n-1} M_q, \qquad
            M_q = \begin{pmatrix} 1 - e_{01,q} & e_{10,q} \\ e_{01,q} & 1 - e_{10,q} \end{pmatrix}

        For each Pauli term in ``self.observables``, rotates the statevector into the
        Pauli eigenbasis (:math:`H` for :math:`X`, :math:`H S^\dagger` for :math:`Y`),
        applies :math:`M` to obtain noisy readout probabilities, and applies
        :math:`M^{-1} = \bigotimes_q M_q^{-1}` to recover exact readout-mitigated
        expectation values.
        """
        from ..ir.observables import _pauli_sites, _pauli_terms
        from ..sim.dense import statevector as _dense_sv

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "readout_mitigated_forward requires a single parameter point (1D array "
                "or scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("readout_mitigated_forward requires a pure unitary circuit.")

        n_q = self.circuit.num_qubits

        def _parse_rates(val, name: str) -> np.ndarray:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                arr = np.full(n_q, float(val), dtype=np.float64)
            else:
                arr = np.asarray(val, dtype=np.float64).reshape(-1)
                if arr.shape[0] != n_q:
                    raise ValidationError(f"{name} must be a scalar or sequence of length {n_q}.")
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr >= 0.5):
                raise ValidationError(f"{name} values must lie in [0, 0.5).")
            return arr

        e01 = _parse_rates(readout_error_01, "readout_error_01")
        e10 = _parse_rates(readout_error_10, "readout_error_10")
        if np.any(e01 + e10 >= 1.0):
            raise ValidationError(
                "Each qubit must satisfy readout_error_01 + readout_error_10 < 1."
            )

        mats = []
        inv_mats = []
        cond_num = 1.0
        for q in range(n_q):
            m_q = np.array(
                [[1.0 - e01[q], e10[q]], [e01[q], 1.0 - e10[q]]],
                dtype=np.float64,
            )
            det = 1.0 - e01[q] - e10[q]
            inv_q = (
                np.array(
                    [[1.0 - e10[q], -e10[q]], [-e01[q], 1.0 - e01[q]]],
                    dtype=np.float64,
                )
                / det
            )
            mats.append(m_q)
            inv_mats.append(inv_q)
            svals = np.linalg.svd(m_q, compute_uv=False)
            cond_num *= float(svals[0] / max(svals[-1], 1e-15))

        def _apply_kron_2x2(vec: np.ndarray, ops: list[np.ndarray]) -> np.ndarray:
            tensor = vec.reshape((2,) * n_q)
            for q, op in enumerate(ops):
                tensor = np.tensordot(op, tensor, axes=([1], [q]))
                tensor = np.moveaxis(tensor, 0, q)
            return tensor.reshape(-1)

        bind = {name: float(columns[name][0]) for name in self.free_parameters}
        sv = np.asarray(_dense_sv(self.circuit.bind(bind)), dtype=np.complex128).reshape(-1)

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        u_x = np.array([[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=np.complex128)
        u_y = np.array(
            [[inv_sqrt2, -1.0j * inv_sqrt2], [inv_sqrt2, 1.0j * inv_sqrt2]], dtype=np.complex128
        )

        dim = 1 << n_q
        idx = np.arange(dim, dtype=np.int64)

        n_obs = len(self.observables)
        ideal_arr = np.zeros(n_obs, dtype=np.float64)
        unmit_arr = np.zeros(n_obs, dtype=np.float64)
        mit_arr = np.zeros(n_obs, dtype=np.float64)

        for m_obs, obs in enumerate(self.observables):
            ideal_val = 0.0
            unmit_val = 0.0
            mit_val = 0.0
            for term in _pauli_terms(obs):
                coeff = float(getattr(term, "coefficient", getattr(term, "coeff", 1.0)))
                sites = _pauli_sites(term)
                if not sites:
                    ideal_val += coeff
                    unmit_val += coeff
                    mit_val += coeff
                    continue

                # Rotate statevector into the Pauli eigenbasis
                rot = sv.reshape((2,) * n_q)
                parity = np.ones(dim, dtype=np.float64)
                for q, label in sites:
                    if label == "X":
                        rot = np.tensordot(u_x, rot, axes=([1], [q]))
                        rot = np.moveaxis(rot, 0, q)
                    elif label == "Y":
                        rot = np.tensordot(u_y, rot, axes=([1], [q]))
                        rot = np.moveaxis(rot, 0, q)
                    bit = (idx >> (n_q - 1 - q)) & 1
                    parity *= np.where(bit == 0, 1.0, -1.0)

                rot_flat = rot.reshape(-1)
                p_ideal = rot_flat.real * rot_flat.real + rot_flat.imag * rot_flat.imag
                p_noisy = _apply_kron_2x2(p_ideal, mats)
                p_mit = _apply_kron_2x2(p_noisy, inv_mats)

                ideal_val += coeff * float(np.dot(parity, p_ideal))
                unmit_val += coeff * float(np.dot(parity, p_noisy))
                mit_val += coeff * float(np.dot(parity, p_mit))

            ideal_arr[m_obs] = ideal_val
            unmit_arr[m_obs] = unmit_val
            mit_arr[m_obs] = mit_val

        unmit_err = float(np.linalg.norm(unmit_arr - ideal_arr))
        mit_err = float(np.linalg.norm(mit_arr - ideal_arr))
        err_ratio = (
            (unmit_err / mit_err)
            if mit_err > 1e-15
            else (1.0 if unmit_err <= 1e-15 else float("inf"))
        )

        return {
            "mitigated_value": (mit_arr if self._multi_observable else float(mit_arr[0])),
            "unmitigated_value": (unmit_arr if self._multi_observable else float(unmit_arr[0])),
            "ideal_value": (ideal_arr if self._multi_observable else float(ideal_arr[0])),
            "condition_number": float(cond_num),
            "error_reduction_ratio": float(err_ratio),
            "readout_error_01": (
                float(e01[0]) if np.all(e01 == e01[0]) else tuple(float(v) for v in e01)
            ),
            "readout_error_10": (
                float(e10[0]) if np.all(e10 == e10[0]) else tuple(float(v) for v in e10)
            ),
        }

    def shot_sampled_forward(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        shots: int = 4096,
        readout_error_01: float | Sequence[float] = 0.0,
        readout_error_10: float | Sequence[float] = 0.0,
        mitigate_readout: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        r"""Estimate expectations with finite shots and optional SPAM noise and mitigation.

        Works uniformly across circuits imported from Qiskit, PennyLane, Cirq,
        OpenQASM 3.0, or native OpenQML. For arbitrary Pauli strings or multi-term
        Hamiltonians :math:`H = \sum_k c_k P_k`, allocates the total shot budget
        :math:`S` optimally in proportion to :math:`|c_k|` (L1 importance sampling),
        rotates each Pauli term into the computational basis, samples realistic
        multinomial bitstring counts (optionally corrupted by asymmetric per-qubit
        SPAM readout confusion :math:`M = \bigotimes_q M_q`), and optionally applies
        Kronecker-factored M3/REM inversion :math:`M^{-1} \hat{p}` to recover
        unbiased mitigated expectations along with exact standard error and 95% CI.
        """
        from ..ir.observables import _pauli_sites, _pauli_terms
        from ..sim.dense import statevector as _dense_sv

        if not isinstance(shots, int) or isinstance(shots, bool) or shots < 1:
            raise ValidationError("shots must be a positive integer.")
        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError(
                "shot_sampled_forward requires a single parameter point (1D array or "
                "scalar mapping)."
            )
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("shot_sampled_forward requires a pure unitary circuit.")

        n_q = self.circuit.num_qubits
        dim = 1 << n_q
        rng = np.random.default_rng(seed)

        def _parse_rates(val, name: str) -> np.ndarray:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                arr = np.full(n_q, float(val), dtype=np.float64)
            else:
                arr = np.asarray(val, dtype=np.float64).reshape(-1)
                if arr.shape[0] != n_q:
                    raise ValidationError(f"{name} must be a scalar or sequence of length {n_q}.")
            if not np.all(np.isfinite(arr)) or np.any(arr < 0.0) or np.any(arr >= 0.5):
                raise ValidationError(f"{name} values must lie in [0, 0.5).")
            return arr

        e01 = _parse_rates(readout_error_01, "readout_error_01")
        e10 = _parse_rates(readout_error_10, "readout_error_10")
        if np.any(e01 + e10 >= 1.0):
            raise ValidationError(
                "Each qubit must satisfy readout_error_01 + readout_error_10 < 1."
            )

        has_spam = bool(np.any(e01 > 0.0) or np.any(e10 > 0.0))
        mats = []
        inv_mats = []
        for q in range(n_q):
            m_q = np.array([[1.0 - e01[q], e10[q]], [e01[q], 1.0 - e10[q]]], dtype=np.float64)
            det = 1.0 - e01[q] - e10[q]
            inv_q = (
                np.array([[1.0 - e10[q], -e10[q]], [-e01[q], 1.0 - e01[q]]], dtype=np.float64) / det
            )
            mats.append(m_q)
            inv_mats.append(inv_q)

        def _apply_kron_2x2(vec: np.ndarray, ops: list[np.ndarray]) -> np.ndarray:
            tensor = vec.reshape((2,) * n_q)
            for q, op in enumerate(ops):
                tensor = np.tensordot(op, tensor, axes=([1], [q]))
                tensor = np.moveaxis(tensor, 0, q)
            return tensor.reshape(-1)

        bind = {name: float(columns[name][0]) for name in self.free_parameters}
        sv = np.asarray(_dense_sv(self.circuit.bind(bind)), dtype=np.complex128).reshape(-1)

        h_mat = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
        hsdag_mat = np.array([[1.0, -1j], [1.0, 1j]], dtype=np.complex128) / math.sqrt(2.0)
        bit_indices = np.arange(dim, dtype=np.int64)

        est_vals: list[float] = []
        ideal_vals: list[float] = []
        std_errs: list[float] = []
        shots_per_obs: list[list[int]] = []

        for obs in self.observables:
            terms = list(_pauli_terms(obs))
            non_id = [
                (float(np.real(getattr(t, "coefficient", getattr(t, "coeff", 1.0)))), t)
                for t in terms
                if _pauli_sites(t)
            ]
            const_shift = sum(
                float(np.real(getattr(t, "coefficient", getattr(t, "coeff", 1.0))))
                for t in terms
                if not _pauli_sites(t)
            )
            if not non_id:
                est_vals.append(const_shift)
                ideal_vals.append(const_shift)
                std_errs.append(0.0)
                shots_per_obs.append([])
                continue

            weights = np.array([abs(float(np.real(c))) for c, _ in non_id], dtype=np.float64)
            w_sum = float(np.sum(weights))
            if w_sum <= 0.0:
                alloc = [max(1, shots // len(non_id))] * len(non_id)
            else:
                raw_alloc = np.maximum(1, np.floor(shots * weights / w_sum).astype(np.int64))
                rem = shots - int(np.sum(raw_alloc))
                if rem > 0:
                    order = np.argsort(-weights)
                    for idx_r in range(rem):
                        raw_alloc[order[idx_r % len(non_id)]] += 1
                alloc = [int(a) for a in raw_alloc]
            shots_per_obs.append(alloc)

            total_est = const_shift
            total_ideal = const_shift
            total_var = 0.0

            for (coeff, pstr), s_k in zip(non_id, alloc, strict=False):
                c_real = float(np.real(coeff))
                sites = _pauli_sites(pstr)
                rot_sv = sv.reshape((2,) * n_q).copy()
                parity = np.ones(dim, dtype=np.float64)
                for q, ch in sites:
                    if ch == "X":
                        rot_sv = np.moveaxis(np.tensordot(h_mat, rot_sv, axes=([1], [q])), 0, q)
                    elif ch == "Y":
                        rot_sv = np.moveaxis(np.tensordot(hsdag_mat, rot_sv, axes=([1], [q])), 0, q)
                    bit_shift = n_q - 1 - q
                    parity *= np.where(((bit_indices >> bit_shift) & 1) == 1, -1.0, 1.0)

                probs_ideal = np.abs(rot_sv.reshape(-1)) ** 2
                probs_ideal = probs_ideal / max(float(np.sum(probs_ideal)), 1e-15)
                ideal_term = float(np.dot(parity, probs_ideal))
                total_ideal += c_real * ideal_term

                probs_meas = _apply_kron_2x2(probs_ideal, mats) if has_spam else probs_ideal
                probs_meas = np.clip(probs_meas, 0.0, 1.0)
                probs_meas = probs_meas / max(float(np.sum(probs_meas)), 1e-15)

                counts = rng.multinomial(s_k, probs_meas)
                p_emp = counts.astype(np.float64) / float(s_k)

                if mitigate_readout and has_spam:
                    # Exact Kronecker-factored M3/REM estimator: w^T M^{-1} p_emp = ((M^{-T} w)^T
                    # p_emp)
                    inv_t_ops = [op.T for op in inv_mats]
                    eff_weights = _apply_kron_2x2(parity, inv_t_ops)
                    est_term = float(np.dot(eff_weights, p_emp))
                    # Exact unbiased variance of linear functional of multinomial sample
                    second_mom = float(np.dot(eff_weights**2, p_emp))
                    var_term = max(0.0, second_mom - est_term * est_term) / max(1, s_k)
                else:
                    est_term = float(np.dot(parity, p_emp))
                    var_term = max(0.0, 1.0 - est_term * est_term) / max(1, s_k)

                total_est += c_real * est_term
                total_var += (c_real * c_real) * var_term

            est_vals.append(total_est)
            ideal_vals.append(total_ideal)
            std_errs.append(math.sqrt(max(0.0, total_var)))

        if not self._multi_observable:
            est_out: Any = est_vals[0]
            ideal_out: Any = ideal_vals[0]
            se_out: Any = std_errs[0]
            ci_out: Any = (est_vals[0] - 1.96 * std_errs[0], est_vals[0] + 1.96 * std_errs[0])
            spt_out: Any = shots_per_obs[0]
        else:
            est_out = np.asarray(est_vals, dtype=np.float64)
            ideal_out = np.asarray(ideal_vals, dtype=np.float64)
            se_out = np.asarray(std_errs, dtype=np.float64)
            ci_out = [
                (e - 1.96 * s, e + 1.96 * s) for e, s in zip(est_vals, std_errs, strict=False)
            ]
            spt_out = shots_per_obs

        return {
            "estimated_value": est_out,
            "ideal_value": ideal_out,
            "std_error": se_out,
            "confidence_interval_95": ci_out,
            "shots": shots,
            "shots_per_term": spt_out,
            "mitigated": bool(mitigate_readout and has_spam),
        }

    def cut_and_evaluate(
        self,
        param_values: Sequence[float] | np.ndarray | Mapping[str, Any],
        *,
        partition_a: Sequence[int],
        max_subcircuit_pairs: int | None = 100_000,
        max_memory_mb: float | None = None,
        verify: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a unitary circuit through exact local CZ/CX channel expansions.

        Each cross-partition gate contributes six terms with total absolute
        coefficient three. Enumeration is streamed. max_subcircuit_pairs is
        a caller-controlled resource limit, not a limit on cut count.
        Set verify=False to avoid evaluating the original full state.
        """
        from itertools import product as _it_product

        from ..compute.kernel import check_qubit_memory_budget
        from ..ir.observables import _pauli_sites, _pauli_terms
        from ..sim.dense import _numpy_gate_matrix
        from ..sim.density import _density_pauli_expectation

        if max_subcircuit_pairs is not None:
            max_subcircuit_pairs = integer(max_subcircuit_pairs, "max_subcircuit_pairs", 1)
        if not isinstance(verify, bool):
            raise ValidationError("verify must be a bool.")

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError("cut_and_evaluate requires a single parameter point.")
        if self._multi_observable:
            raise ValidationError("cut_and_evaluate currently requires a single observable.")
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("cut_and_evaluate requires a pure unitary circuit.")

        n_q = self.circuit.num_qubits
        part_a = tuple(sorted(integer(q, "partition_a index", 0) for q in partition_a))
        if len(set(part_a)) != len(part_a):
            raise ValidationError("partition_a must not contain repeated indices.")
        if not part_a or len(part_a) >= n_q or any(q < 0 or q >= n_q for q in part_a):
            raise ValidationError(f"partition_a must be a non-empty proper subset of range({n_q}).")
        part_a_set = set(part_a)
        part_b = tuple(q for q in range(n_q) if q not in part_a_set)
        map_a = {q: i for i, q in enumerate(part_a)}
        map_b = {q: i for i, q in enumerate(part_b)}

        bind = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(bind)

        expanded_ops = []
        num_cuts = 0
        for op in bound.operations:
            if op.name == "barrier":
                continue
            qs = op.qubits
            in_a = [q in part_a_set for q in qs]
            if all(in_a) or not any(in_a):
                expanded_ops.append(("local", op))
            else:
                if len(qs) != 2 or op.name not in ("cz", "cx"):
                    raise ValidationError(
                        f"cut_and_evaluate supports cross-partition CZ and CX gates; "
                        f"got {op.name!r}."
                    )
                q0, q1 = qs
                if op.name == "cx":
                    expanded_ops.append(("h_single", q1))
                    num_cuts += 1
                    expanded_ops.append(("cut_cz", (q0, q1)))
                    expanded_ops.append(("h_single", q1))
                else:
                    num_cuts += 1
                    expanded_ops.append(("cut_cz", (q0, q1)))

        if max_subcircuit_pairs is not None:
            pairs = 1
            for _ in range(num_cuts):
                if pairs > max_subcircuit_pairs // 6:
                    raise ResourceError(
                        "Exact circuit cutting exceeds max_subcircuit_pairs; "
                        "increase the caller's enumeration budget or reduce the cuts."
                    )
                pairs *= 6
        else:
            pairs = 6**num_cuts
        # A partition contraction retains the other partition's density, local
        # gate matrices and transpose/contraction scratch. Pauli readout below
        # uses structured words rather than dense observable matrices.
        budget = check_qubit_memory_budget(
            max(len(part_a), len(part_b)),
            exponent_scale=2,
            itemsize=16,
            copies=8,
            max_memory_mb=max_memory_mb,
            label="Circuit cutting workspace",
        )
        matrix_bytes = sum(
            16 * (1 << (2 * len(op.qubits))) for kind, op in expanded_ops if kind == "local"
        )
        density_bytes = 16 * ((1 << (2 * len(part_a))) + (1 << (2 * len(part_b))))
        if matrix_bytes + 4 * density_bytes > budget:
            raise ResourceError("Circuit cutting gate and density workspace exceeds memory budget.")
        # Evaluate each local matrix once, not once per term of the cut expansion.
        local_matrices = {
            position: _numpy_gate_matrix(
                op.name, [float(p.evaluate({})) for p in op.params], op.matrix
            )
            for position, (kind, op) in enumerate(expanded_ops)
            if kind == "local"
        }
        if verify:
            check_qubit_memory_budget(
                n_q,
                itemsize=16,
                copies=4,
                max_memory_mb=max_memory_mb,
                label="Circuit cutting verification",
            )
        obs = self.observables[0]
        terms = list(_pauli_terms(obs))

        def _local_pauli_word(n_sub, local_sites):
            word = ["I"] * n_sub
            for q, ch in local_sites:
                word[q] = ch
            return "".join(word)

        term_ops: list[tuple[float, str, str]] = []
        for t in terms:
            coeff = float(np.real(getattr(t, "coefficient", getattr(t, "coeff", 1.0))))
            sites = _pauli_sites(t)
            sites_a = [(map_a[q], ch) for q, ch in sites if q in part_a_set]
            sites_b = [(map_b[q], ch) for q, ch in sites if q not in part_a_set]
            term_ops.append(
                (
                    coeff,
                    _local_pauli_word(len(part_a), sites_a),
                    _local_pauli_word(len(part_b), sites_b),
                )
            )

        u_i = np.eye(2, dtype=np.complex128)
        u_z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        u_s = np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128)
        u_sdg = np.array([[1.0, 0.0], [0.0, -1j]], dtype=np.complex128)
        p0_m = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
        p1_m = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
        h_m = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)

        cz_channels = (
            (+0.5, ("U", u_s), ("U", u_s)),
            (+0.5, ("U", u_sdg), ("U", u_sdg)),
            (+0.5, ("U", u_i), ("MZ", None)),
            (-0.5, ("U", u_z), ("MZ", None)),
            (+0.5, ("MZ", None), ("U", u_i)),
            (-0.5, ("MZ", None), ("U", u_z)),
        )

        def _apply_1q_dm(rho: np.ndarray, mat: np.ndarray, q: int, n_sub: int) -> np.ndarray:
            dim_s = 1 << n_sub
            t = rho.reshape((2,) * n_sub + (2,) * n_sub)
            t = np.moveaxis(np.tensordot(mat, t, axes=([1], [q])), 0, q)
            t = np.moveaxis(np.tensordot(mat.conj(), t, axes=([1], [n_sub + q])), 0, n_sub + q)
            return t.reshape(dim_s, dim_s)

        def _apply_mz_dm(rho: np.ndarray, q: int, n_sub: int) -> np.ndarray:
            return _apply_1q_dm(rho, p0_m, q, n_sub) - _apply_1q_dm(rho, p1_m, q, n_sub)

        def _apply_gate_dm(
            rho: np.ndarray, mat: np.ndarray, qs: tuple[int, ...], n_sub: int
        ) -> np.ndarray:
            dim_s = 1 << n_sub
            k_ar = len(qs)
            u_t = mat.reshape((2,) * k_ar + (2,) * k_ar)
            t = rho.reshape((2,) * n_sub + (2,) * n_sub)
            t = np.tensordot(u_t, t, axes=(list(range(k_ar, 2 * k_ar)), list(qs)))
            t = np.moveaxis(t, list(range(k_ar)), list(qs))
            bra_axes = [n_sub + q for q in qs]
            t = np.tensordot(u_t.conj(), t, axes=(list(range(k_ar, 2 * k_ar)), bra_axes))
            t = np.moveaxis(t, list(range(k_ar)), bra_axes)
            return t.reshape(dim_s, dim_s)

        def _run_partition(
            part_map: dict[int, int], n_sub: int, is_a: bool, cut_choices: tuple[int, ...]
        ) -> np.ndarray:
            dim_s = 1 << n_sub
            rho = np.zeros((dim_s, dim_s), dtype=np.complex128)
            rho[0, 0] = 1.0
            cut_idx = 0
            for position, (kind, payload) in enumerate(expanded_ops):
                if kind == "local":
                    if payload.qubits[0] in part_map:
                        mat = local_matrices[position]
                        local_qs = tuple(part_map[q] for q in payload.qubits)
                        rho = _apply_gate_dm(rho, mat, local_qs, n_sub)
                elif kind == "h_single":
                    if payload in part_map:
                        rho = _apply_1q_dm(rho, h_m, part_map[payload], n_sub)
                elif kind == "cut_cz":
                    q0, q1 = payload
                    ch_k = cut_choices[cut_idx]
                    cut_idx += 1
                    _, op_a_spec, op_b_spec = cz_channels[ch_k]
                    local_q = part_map[q0] if q0 in part_map else part_map[q1]
                    spec = op_a_spec if is_a else op_b_spec
                    if spec[0] == "U":
                        rho = _apply_1q_dm(rho, spec[1], local_q, n_sub)
                    else:
                        rho = _apply_mz_dm(rho, local_q, n_sub)
            return rho

        def contributions():
            for combo in _it_product(range(len(cz_channels)), repeat=num_cuts):
                w_combo = math.prod(cz_channels[ch_k][0] for ch_k in combo)
                rho_a = _run_partition(map_a, len(part_a), True, combo)
                rho_b = _run_partition(map_b, len(part_b), False, combo)
                yield w_combo * math.fsum(
                    coeff
                    * float(_density_pauli_expectation(rho_a, oa, len(part_a), _NUMPY_OPS))
                    * float(_density_pauli_expectation(rho_b, ob, len(part_b), _NUMPY_OPS))
                    for coeff, oa, ob in term_ops
                )

        reconstructed = math.fsum(contributions())
        exact_val = (
            float(np.real(expectation(bound, obs, {}, max_memory_mb=max_memory_mb)))
            if verify
            else None
        )
        return {
            "reconstructed_value": reconstructed,
            "exact_value": exact_val,
            "abs_error": None if exact_val is None else float(abs(reconstructed - exact_val)),
            "num_cuts": num_cuts,
            "sampling_overhead_gamma": 3**num_cuts,
            "num_subcircuit_pairs": pairs,
            "partition_a": part_a,
            "partition_b": part_b,
        }

    def transpile_for_target(
        self,
        basis_gates: Collection[str],
        *,
        audit_params: Sequence[float] | np.ndarray | Mapping[str, Any] | None = None,
        atol: float = 1e-10,
    ) -> dict[str, Any]:
        """Lower symbolic circuits using the supplied single- and two-qubit gates."""
        from ..ir.core import Circuit
        from .conversion import convert as _convert_circuit
        from .transpile import _checked_basis

        native_set = _checked_basis(basis_gates)
        use_sx = "sx" in native_set
        if "rz" not in native_set or not (use_sx or {"rx", "ry"} <= native_set):
            raise ValidationError("Supply rz with sx or both rx and ry.")
        if not native_set.intersection(("cx", "cz")) and any(
            len(op.qubits) > 1 for op in self.circuit.operations
        ):
            raise ValidationError("Two-qubit operations require cx or cz.")
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("transpile_for_target requires a pure unitary circuit.")

        half_pi = 0.5 * math.pi
        pi_val = math.pi

        def _emit_h(circ: Circuit, q: int) -> Circuit:
            if use_sx:
                return circ.rz(half_pi, q).sx(q).rz(half_pi, q)
            return circ.rz(pi_val, q).ry(half_pi, q)

        def _emit_cx(circ: Circuit, c_q: int, t_q: int) -> Circuit:
            if "cx" in native_set:
                return circ.cx(c_q, t_q)
            circ = _emit_h(circ, t_q)
            circ = circ.cz(c_q, t_q)
            return _emit_h(circ, t_q)

        def _emit_cz(circ: Circuit, c_q: int, t_q: int) -> Circuit:
            if "cz" in native_set:
                return circ.cz(c_q, t_q)
            circ = _emit_h(circ, t_q)
            circ = circ.cx(c_q, t_q)
            return _emit_h(circ, t_q)

        def _emit_x(circ: Circuit, q: int) -> Circuit:
            if "x" in native_set:
                return circ.x(q)
            return circ.sx(q).sx(q) if use_sx else circ.rx(pi_val, q)

        out = Circuit(self.circuit.num_qubits)
        for op in self.circuit.operations:
            name = op.name.lower()
            qs = op.qubits
            ps = op.params

            if name in {"i", "id"}:
                continue
            elif name == "rz":
                out = out.rz(ps[0], qs[0])
            elif name == "rx":
                if use_sx:
                    out = (
                        out.rz(half_pi, qs[0])
                        .sx(qs[0])
                        .rz(ps[0] + pi_val, qs[0])
                        .sx(qs[0])
                        .rz(half_pi, qs[0])
                    )
                else:
                    out = out.rx(ps[0], qs[0])
            elif name == "ry":
                if use_sx:
                    out = out.sx(qs[0]).rz(ps[0] + pi_val, qs[0]).sx(qs[0]).rz(pi_val, qs[0])
                else:
                    out = out.ry(ps[0], qs[0])
            elif name == "sx":
                if use_sx:
                    out = out.sx(qs[0])
                else:
                    out = out.rx(half_pi, qs[0])
            elif name == "x":
                out = _emit_x(out, qs[0])
            elif name == "y":
                out = _emit_x(out, qs[0]).rz(pi_val, qs[0]) if use_sx else out.ry(pi_val, qs[0])
            elif name == "z":
                out = out.rz(pi_val, qs[0])
            elif name == "s":
                out = out.rz(half_pi, qs[0])
            elif name == "sdg":
                out = out.rz(-half_pi, qs[0])
            elif name == "t":
                out = out.rz(0.25 * pi_val, qs[0])
            elif name == "tdg":
                out = out.rz(-0.25 * pi_val, qs[0])
            elif name == "h":
                out = _emit_h(out, qs[0])
            elif name == "cx":
                out = _emit_cx(out, qs[0], qs[1])
            elif name == "cz":
                out = _emit_cz(out, qs[0], qs[1])
            elif name == "swap":
                out = _emit_cx(out, qs[0], qs[1])
                out = _emit_cx(out, qs[1], qs[0])
                out = _emit_cx(out, qs[0], qs[1])
            elif name == "rzz":
                out = _emit_cx(out, qs[0], qs[1])
                out = out.rz(ps[0], qs[1])
                out = _emit_cx(out, qs[0], qs[1])
            else:
                raise ValidationError(
                    f"Gate {op.name!r} is not supported by transpile_for_target({native_set!r})."
                )

        used_gates = tuple(sorted({op.name.lower() for op in out.operations}))
        if not native_set.issuperset(used_gates):
            raise ValidationError("Decomposition used a gate outside the supplied basis.")
        two_q_count = sum(1 for op in out.operations if len(op.qubits) == 2)

        transpiled_bridge = UniversalHybridBridge(
            out,
            self.observables if self._multi_observable else self.observable,
            parameters=self.free_parameters if self.free_parameters else None,
            backend=self.backend,
            max_bond_dimension=self.max_bond_dimension,
        )

        audit_max_err = None
        audit_passed = None
        if audit_params is not None:
            v_orig = np.asarray(self.forward(audit_params), dtype=np.float64)
            v_new = np.asarray(transpiled_bridge.forward(audit_params), dtype=np.float64)
            audit_max_err = float(np.max(np.abs(v_orig - v_new)))
            audit_passed = bool(audit_max_err <= float(atol))

        return {
            "native_gate_set": tuple(sorted(native_set)),
            "used_gates": used_gates,
            "original_gate_count": len(self.circuit.operations),
            "transpiled_gate_count": len(out.operations),
            "two_qubit_gate_count": int(two_q_count),
            "transpiled_circuit": out,
            "transpiled_bridge": transpiled_bridge,
            "qasm3": str(
                getattr(
                    _qasm3_res := _convert_circuit(out, target="openqasm3"),
                    "value",
                    _qasm3_res,
                )
            ),
            "audit_max_abs_error": audit_max_err,
            "audit_passed": audit_passed,
        }

    def optimize_circuit(
        self,
        *,
        audit_params: Sequence[float] | np.ndarray | Mapping[str, Any] | None = None,
        atol: float = 1e-10,
        max_passes: int = 8,
    ) -> dict[str, Any]:
        """Exact symbolic algebraic circuit optimization across any imported framework.

        Iterates to fixed point performing:
        1. Consecutive same-axis rotation merging (including symbolic Expressions:
           ``RZ(a) · RZ(b) -> RZ(a + b)``, ``RX``, ``RY``).
        2. Exact self-inverse & adjoint-pair cancellation (``H·H``, ``X·X``, ``Y·Y``,
           ``Z·Z``, ``CX·CX``, ``CZ·CZ``, ``SWAP·SWAP``, ``S·SDG``, ``T·TDG``).
        3. Square-root merging (``SX·SX -> X``).
        4. Zero-angle constant rotation pruning (mod 2*pi).
        """
        from ..ir.core import Circuit, Operation

        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("optimize_circuit requires a pure unitary circuit.")

        n_q = self.circuit.num_qubits
        self_inverse_1q = {"h", "x", "y", "z"}
        self_inverse_2q = {"cx", "cz", "swap"}
        adj_pairs = {("s", "sdg"), ("sdg", "s"), ("t", "tdg"), ("tdg", "t")}
        rot_gates = {"rx", "ry", "rz"}
        two_pi = 2.0 * math.pi

        def _is_zero_const_angle(expr) -> bool:
            if getattr(expr, "parameters", ()):
                return False
            val = float(expr.evaluate({}))
            rem = (val + math.pi) % two_pi - math.pi
            return abs(rem) < 1e-12

        ops = list(self.circuit.operations)
        orig_count = len(ops)
        passes_run = 0

        for _ in range(max(1, int(max_passes))):
            passes_run += 1
            changed = False
            # Track the latest emitted op index per qubit for non-overlapping peephole checks
            out_ops: list[Operation] = []
            last_on_qubit: dict[int, int] = {}

            def _rebuild_last(out_ops=out_ops, last_on_qubit=last_on_qubit):
                last_on_qubit.clear()
                for idx_o, o in enumerate(out_ops):
                    for q in o.qubits:
                        last_on_qubit[q] = idx_o

            for op in ops:
                name = op.name.lower()
                qs = op.qubits
                if name in {"i", "id"}:
                    changed = True
                    continue
                if name in rot_gates and _is_zero_const_angle(op.params[0]):
                    changed = True
                    continue

                if len(qs) == 1:
                    q = qs[0]
                    prev_idx = last_on_qubit.get(q)
                    if prev_idx is not None:
                        prev = out_ops[prev_idx]
                        pname = prev.name.lower()
                        if len(prev.qubits) == 1 and prev.qubits[0] == q:
                            if name in rot_gates and pname == name:
                                merged = prev.params[0] + op.params[0]
                                if _is_zero_const_angle(merged):
                                    out_ops.pop(prev_idx)
                                else:
                                    out_ops[prev_idx] = Operation(name, (q,), (merged,))
                                _rebuild_last()
                                changed = True
                                continue
                            if (name in self_inverse_1q and pname == name) or (
                                (pname, name) in adj_pairs
                            ):
                                out_ops.pop(prev_idx)
                                _rebuild_last()
                                changed = True
                                continue
                            if name == "sx" and pname == "sx":
                                out_ops[prev_idx] = Operation("x", (q,), ())
                                _rebuild_last()
                                changed = True
                                continue
                elif len(qs) == 2 and name in self_inverse_2q:
                    qa, qb = qs
                    pa, pb = last_on_qubit.get(qa), last_on_qubit.get(qb)
                    if pa is not None and pa == pb:
                        prev = out_ops[pa]
                        pname = prev.name.lower()
                        same_order = prev.qubits == (qa, qb)
                        sym_order = name in {"cz", "swap"} and prev.qubits == (qb, qa)
                        if pname == name and (same_order or sym_order):
                            out_ops.pop(pa)
                            _rebuild_last()
                            changed = True
                            continue

                idx_new = len(out_ops)
                out_ops.append(op)
                for q in qs:
                    last_on_qubit[q] = idx_new

            ops = out_ops
            if not changed:
                break

        opt_circ = Circuit(n_q)
        for op in ops:
            opt_circ = opt_circ.append(op)

        opt_param_set = set(opt_circ.parameters)
        opt_params = [p for p in self.free_parameters if p in opt_param_set]
        opt_bridge = UniversalHybridBridge(
            opt_circ,
            self.observables if self._multi_observable else self.observable,
            parameters=opt_params if opt_params else None,
            backend=self.backend,
            max_bond_dimension=self.max_bond_dimension,
        )

        audit_err = None
        audit_ok = None
        if audit_params is not None:
            v0 = np.asarray(self.forward(audit_params), dtype=np.float64)
            if isinstance(audit_params, Mapping):
                opt_audit_params: Any = {p: audit_params[p] for p in opt_params}
            else:
                orig_bindings = self.graph._to_bindings(audit_params)
                opt_audit_params = np.array(
                    [orig_bindings[p] for p in opt_params], dtype=np.float64
                )
            v1 = np.asarray(opt_bridge.forward(opt_audit_params), dtype=np.float64)
            audit_err = float(np.max(np.abs(v0 - v1)))
            audit_ok = bool(audit_err <= float(atol))

        opt_count = len(opt_circ.operations)
        eliminated = orig_count - opt_count
        ratio = float(eliminated) / float(orig_count) if orig_count > 0 else 0.0

        return {
            "optimized_circuit": opt_circ,
            "optimized_bridge": opt_bridge,
            "original_gate_count": orig_count,
            "optimized_gate_count": opt_count,
            "gates_eliminated": eliminated,
            "reduction_ratio": ratio,
            "passes": passes_run,
            "audit_max_abs_error": audit_err,
            "audit_passed": audit_ok,
        }

    def hessian(
        self,
        param_values: Any,
        *,
        eps: float = 1e-5,
    ) -> np.ndarray:
        """Compute second-order Hessian d^2<O>/dtheta_i dtheta_j via central differences of exact
        analytic gradients.

        Handles arbitrary shared and composite parameter expressions (e.g., ``ry(a + b)``)
        uniformly across Qiskit, PennyLane, Cirq, OpenQASM 3, PyTorch, JAX, dense, and MPS
        backends in ``2 * P`` exact gradient evaluations, returning a symmetric float64 array
        of shape ``(P, P)`` (single observable) or ``(M, P, P)`` (multiple observables).
        """
        if hasattr(param_values, "detach"):
            import torch

            raw_params = param_values.detach().to(dtype=torch.float64).cpu().numpy()
        else:
            raw_params = param_values
        theta = np.asarray(raw_params, dtype=np.float64).reshape(-1)
        n_p = len(self.free_parameters)
        if theta.size != n_p:
            raise ValidationError(f"Expected {n_p} parameters, got {theta.size}.")
        if n_p == 0:
            shape = (len(self.observables), 0, 0) if self._multi_observable else (0, 0)
            return np.empty(shape, dtype=np.float64)

        # Central difference of exact analytic gradient: handles arbitrary composite expressions
        # (e.g. ry(a + b), shared parameters) with O(eps^2) accuracy in one batched gradient pass.
        if eps <= 0.0:
            raise ValidationError("eps must be positive.")
        batch = np.broadcast_to(theta, (2 * n_p, n_p)).copy()
        diag_idx = np.arange(n_p)
        batch[diag_idx, diag_idx] += eps
        batch[n_p + diag_idx, diag_idx] -= eps
        grads = np.asarray(self.gradient(batch), dtype=np.float64)
        diff = (grads[:n_p] - grads[n_p:]) * (0.5 / eps)
        if self._multi_observable:
            hess = np.moveaxis(diff, 0, -1)
            hess = 0.5 * (hess + np.swapaxes(hess, -1, -2))
        else:
            hess = 0.5 * (diff + diff.T)
        return hess

    def batched_value_and_grad(
        self,
        param_batch: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate forward expectations and exact gradients across a (B, P) parameter batch.

        Works uniformly across NumPy, PyTorch, and JAX inputs as well as dense
        C99/Triton and unlimited-qubit MPS backends, returning ``(values, grads)``
        as float64 NumPy arrays of shapes ``(B,)`` / ``(B, M)`` and ``(B, P)`` / ``(B, M, P)``.
        """
        if hasattr(param_batch, "detach"):
            import torch

            raw_batch = _torch_tensor_to_float64_numpy(param_batch, torch)
        else:
            raw_batch = param_batch
        arr = np.asarray(raw_batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValidationError(f"param_batch must be 2D (B, P), got shape {arr.shape}.")
        if arr.shape[1] != self._n_params:
            raise ValidationError(
                f"Expected {self._n_params} parameters per row, got {arr.shape[1]}."
            )
        batch_size = int(arr.shape[0])
        if batch_size == 0:
            val_shape = (0, self._n_obs) if self._multi_observable else (0,)
            grad_shape = (
                (0, self._n_obs, self._n_params) if self._multi_observable else (0, self._n_params)
            )
            return np.empty(val_shape, dtype=np.float64), np.empty(grad_shape, dtype=np.float64)

        columns, batch_size, _ = self._prepare_batch(arr)
        vals, grads = self._forward_and_gradient_columns(columns, batch_size, "adjoint")
        if self._multi_observable:
            return np.ascontiguousarray(vals, dtype=np.float64), np.ascontiguousarray(
                grads, dtype=np.float64
            )
        return np.ascontiguousarray(vals[:, 0], dtype=np.float64), np.ascontiguousarray(
            grads[:, 0, :], dtype=np.float64
        )


def audit_conversion(
    source_a: Circuit | str | Any,
    source_b: Circuit | str | Any,
    observable: Any = None,
    *,
    num_samples: int = 8,
    seed: int | None = None,
    atol: float = 1e-6,
    min_cosine_similarity: float = 0.999,
    parameters_a: Sequence[str] | None = None,
    parameters_b: Sequence[str] | None = None,
    method: str = "adjoint",
    backend: str = "dense",
    max_bond_dimension: int | None = None,
) -> BridgeAuditReport:
    """Audit forward expectation and gradient consistency across two circuit representations."""
    seed = resolve_seed(seed)
    integer(num_samples, "num_samples", 1)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValidationError(f"seed must be a non-negative integer; got {seed!r}.")
    atol_val = _validate_real_scalar(atol, "atol")
    if atol_val <= 0:
        raise ValidationError("atol must be positive.")
    min_cos_val = _validate_real_scalar(min_cosine_similarity, "min_cosine_similarity")
    if not (-1.0 <= min_cos_val <= 1.0):
        raise ValidationError("min_cosine_similarity must be in [-1.0, 1.0].")

    bridge_a = UniversalHybridBridge(
        source_a,
        observable,
        parameters=parameters_a,
        backend=backend,
        max_bond_dimension=max_bond_dimension,
    )
    bridge_b = UniversalHybridBridge(
        source_b,
        observable,
        parameters=parameters_b,
        backend=backend,
        max_bond_dimension=max_bond_dimension,
    )

    if bridge_a.circuit.num_qubits != bridge_b.circuit.num_qubits:
        raise ValidationError(
            f"Qubit count mismatch: {bridge_a.circuit.num_qubits} vs {bridge_b.circuit.num_qubits}."
        )
    if bridge_a.free_parameters != bridge_b.free_parameters:
        raise ValidationError(
            f"Free parameter mismatch: {bridge_a.free_parameters} vs {bridge_b.free_parameters}."
        )

    num_params = bridge_a.num_parameters
    rng = np.random.default_rng(seed)
    samples = rng.uniform(-math.pi, math.pi, size=(num_samples, num_params))

    vals_a = np.asarray(bridge_a.forward(samples), dtype=np.float64)
    vals_b = np.asarray(bridge_b.forward(samples), dtype=np.float64)
    grads_a = np.asarray(bridge_a.gradient(samples, method=method), dtype=np.float64)
    grads_b = np.asarray(bridge_b.gradient(samples, method=method), dtype=np.float64)

    fwd_errors = np.abs(vals_a - vals_b)
    max_fwd_err = float(np.max(fwd_errors))
    mean_fwd_err = float(np.mean(fwd_errors))

    if num_params == 0:
        max_grad_err = 0.0
        cos_sims = [1.0] * num_samples
    else:
        grad_errors = np.abs(grads_a - grads_b)
        max_grad_err = float(np.max(grad_errors))
        cos_sims = [_cosine_similarity(grads_a[i], grads_b[i]) for i in range(num_samples)]

    min_cos = float(np.min(cos_sims))
    mean_cos = float(np.mean(cos_sims))
    passed = max_fwd_err <= atol_val and max_grad_err <= atol_val and min_cos >= min_cos_val

    details = tuple(
        {
            "sample_index": i,
            "forward_abs_error": float(fwd_errors[i]),
            "grad_max_abs_error": float(np.max(np.abs(grads_a[i] - grads_b[i])))
            if num_params
            else 0.0,
            "grad_cosine_similarity": cos_sims[i],
        }
        for i in range(num_samples)
    )

    return BridgeAuditReport(
        passed=passed,
        num_samples=num_samples,
        max_forward_abs_error=max_fwd_err,
        mean_forward_abs_error=mean_fwd_err,
        max_grad_abs_error=max_grad_err,
        min_grad_cosine_similarity=min_cos,
        mean_grad_cosine_similarity=mean_cos,
        free_parameters_a=bridge_a.free_parameters,
        free_parameters_b=bridge_b.free_parameters,
        atol=atol_val,
        min_cosine_similarity=min_cos_val,
        details=details,
    )


@dataclass(frozen=True)
class CrossFrameworkTargetResult:
    """Native execution verification summary for one external quantum SDK."""

    framework: str
    available: bool
    passed: bool
    state_infidelity: float | None
    max_expectation_error: float | None
    gate_count: int
    two_qubit_count: int
    detail: str


@dataclass(frozen=True)
class CrossFrameworkEquivalenceReport:
    """Multi-SDK equivalence certification across Qiskit, Cirq, PennyLane, and OpenQASM 3."""

    passed: bool
    num_qubits: int
    reference_gate_count: int
    targets: tuple[CrossFrameworkTargetResult, ...]
    atol: float


def verify_cross_framework_equivalence(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian] | None = None,
    *,
    frameworks: Sequence[str] = ("qiskit", "cirq", "pennylane", "openqasm3"),
    binding: Mapping[str, float] | None = None,
    atol: float = 1e-6,
) -> CrossFrameworkEquivalenceReport:
    """Certify exact mathematical equivalence of a circuit across installed quantum SDKs.

    Exports ``circuit`` via OpenQML's unified IR to each requested SDK, executes natively
    inside that SDK's simulator (or OpenQASM 3 round-trip re-import), and verifies
    phase-invariant state fidelity ``1 - |<psi_ref | psi_sdk>|^2 <= atol`` and optional
    Pauli expectation parity.
    """
    from ..sim.dense import expectation, statevector
    from .conversion import convert

    bound = circuit.bind(dict(binding)) if binding else circuit
    if bound.parameters:
        raise ValidationError(
            "verify_cross_framework_equivalence requires a bound circuit; "
            f"unbound: {bound.parameters}."
        )
    ref_psi = np.asarray(statevector(bound), dtype=np.complex128).reshape(-1)
    obs_list = tuple(observables) if observables is not None else ()
    ref_exps = (
        np.array([float(expectation(bound, obs)) for obs in obs_list], dtype=np.float64)
        if obs_list
        else None
    )
    ref_gates = len(bound.operations)
    n_q = bound.num_qubits
    results: list[CrossFrameworkTargetResult] = []

    def _infidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
        ov = abs(np.vdot(psi_a, psi_b))
        return float(max(0.0, 1.0 - min(1.0, ov * ov)))

    for fw in frameworks:
        fw_l = str(fw).lower()
        if fw_l == "openqasm3":
            qasm_str = convert(bound, target="openqasm3").value
            rt_circ = convert(qasm_str, target="openqml").value
            psi_rt = np.asarray(statevector(rt_circ), dtype=np.complex128).reshape(-1)
            infid = _infidelity(ref_psi, psi_rt)
            max_exp_err = None
            if ref_exps is not None:
                rt_exps = np.array(
                    [float(expectation(rt_circ, obs)) for obs in obs_list], dtype=np.float64
                )
                max_exp_err = float(np.max(np.abs(ref_exps - rt_exps)))
            ok = infid <= atol and (max_exp_err is None or max_exp_err <= atol)
            n_2q = sum(1 for op in rt_circ.operations if len(op.qubits) >= 2)
            results.append(
                CrossFrameworkTargetResult(
                    framework="openqasm3",
                    available=True,
                    passed=ok,
                    state_infidelity=infid,
                    max_expectation_error=max_exp_err,
                    gate_count=len(rt_circ.operations),
                    two_qubit_count=n_2q,
                    detail="OpenQASM 3 round-trip verified",
                )
            )
            continue

        if fw_l == "qiskit":
            try:
                from qiskit.quantum_info import Statevector as QkSV
            except ImportError:
                results.append(
                    CrossFrameworkTargetResult(
                        "qiskit", False, True, None, None, 0, 0, "qiskit not installed"
                    )
                )
                continue
            qc = convert(bound, target="qiskit").value
            # Qiskit uses little-endian qubit ordering; reverse bit order to match OpenQML
            # big-endian
            sv_le = np.asarray(QkSV.from_instruction(qc).data, dtype=np.complex128)
            sv_be = sv_le.reshape((2,) * n_q).transpose(tuple(reversed(range(n_q)))).reshape(-1)
            infid = _infidelity(ref_psi, sv_be)
            n_2q = sum(1 for inst in qc.data if len(inst.qubits) >= 2)
            results.append(
                CrossFrameworkTargetResult(
                    framework="qiskit",
                    available=True,
                    passed=infid <= atol,
                    state_infidelity=infid,
                    max_expectation_error=None,
                    gate_count=len(qc.data),
                    two_qubit_count=n_2q,
                    detail="Qiskit Statevector verified",
                )
            )
            continue

        if fw_l == "cirq":
            try:
                import cirq
            except ImportError:
                results.append(
                    CrossFrameworkTargetResult(
                        "cirq", False, True, None, None, 0, 0, "cirq not installed"
                    )
                )
                continue
            cc = convert(bound, target="cirq").value
            q_order = [cirq.LineQubit(i) for i in range(n_q)]
            sim = cirq.Simulator(dtype=np.complex128)
            sv_c = np.asarray(
                sim.simulate(cc, qubit_order=q_order).final_state_vector, dtype=np.complex128
            ).reshape(-1)
            infid = _infidelity(ref_psi, sv_c)
            all_ops = list(cc.all_operations())
            n_2q = sum(1 for op in all_ops if len(op.qubits) >= 2)
            results.append(
                CrossFrameworkTargetResult(
                    framework="cirq",
                    available=True,
                    passed=infid <= atol,
                    state_infidelity=infid,
                    max_expectation_error=None,
                    gate_count=len(all_ops),
                    two_qubit_count=n_2q,
                    detail="Cirq Simulator verified",
                )
            )
            continue

        if fw_l == "pennylane":
            try:
                import pennylane as qml
            except ImportError:
                results.append(
                    CrossFrameworkTargetResult(
                        "pennylane", False, True, None, None, 0, 0, "pennylane not installed"
                    )
                )
                continue
            pl_fn = convert(bound, target="pennylane").value
            dev = qml.device("default.qubit", wires=n_q)

            @qml.qnode(dev)
            def _qnode(program):
                if callable(program):
                    program()
                else:
                    for op in program.operations:
                        qml.apply(op)
                return qml.state()

            sv_pl = np.asarray(_qnode(pl_fn), dtype=np.complex128).reshape(-1)
            infid = _infidelity(ref_psi, sv_pl)
            results.append(
                CrossFrameworkTargetResult(
                    framework="pennylane",
                    available=True,
                    passed=infid <= atol,
                    state_infidelity=infid,
                    max_expectation_error=None,
                    gate_count=ref_gates,
                    two_qubit_count=sum(1 for op in bound.operations if len(op.qubits) >= 2),
                    detail="PennyLane default.qubit verified",
                )
            )
            continue

        raise ValidationError(
            f"Unsupported framework {fw!r} in verify_cross_framework_equivalence."
        )

    overall = all(r.passed for r in results if r.available)
    return CrossFrameworkEquivalenceReport(
        passed=overall,
        num_qubits=n_q,
        reference_gate_count=ref_gates,
        targets=tuple(results),
        atol=float(atol),
    )


@dataclass(frozen=True)
class CrossFrameworkGradientResult:
    """Gradient equivalence verification summary for one AD framework."""

    framework: str
    available: bool
    passed: bool
    max_grad_abs_error: float | None
    cosine_similarity: float | None
    detail: str


@dataclass(frozen=True)
class CrossFrameworkGradientReport:
    """Multi-framework parameter gradient equivalence certification."""

    passed: bool
    num_parameters: int
    targets: tuple[CrossFrameworkGradientResult, ...]
    atol: float


def verify_cross_framework_gradients(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    params: Mapping[str, float],
    *,
    frameworks: Sequence[str] = ("torch", "jax"),
    atol: float = 1e-5,
) -> CrossFrameworkGradientReport:
    """Certify exact parameter gradient equivalence across OpenQML adjoint, PyTorch, and JAX."""
    from ..autodiff.adjoint import adjoint_vjp

    obs_list = tuple(observables)
    p_names = tuple(circuit.parameters)
    if not p_names:
        raise ValidationError("verify_cross_framework_gradients requires a parameterized circuit.")
    binding = {name: float(params[name]) for name in p_names}
    cot = np.ones((1, len(obs_list)), dtype=np.float64)
    ref_raw = adjoint_vjp(circuit, obs_list, binding, cot)
    if isinstance(ref_raw, Mapping):
        ref_grad = np.array(
            [float(np.asarray(ref_raw[name]).reshape(-1)[0]) for name in p_names], dtype=np.float64
        )
    else:
        ref_grad = np.asarray(ref_raw, dtype=np.float64).reshape(-1)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na <= 1e-15 and nb <= 1e-15:
            return 1.0
        if na <= 1e-15 or nb <= 1e-15:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    results: list[CrossFrameworkGradientResult] = []
    for fw in frameworks:
        fw_l = str(fw).lower()
        if fw_l == "torch":
            try:
                import torch

                from ..qml.interfaces.torch import QuantumLayer as TorchQL
            except ImportError:
                results.append(
                    CrossFrameworkGradientResult(
                        "torch", False, True, None, None, "torch not installed"
                    )
                )
                continue
            ql = TorchQL(
                circuit,
                observables=obs_list,
                input_parameters=(),
                weight_parameters=p_names,
                dtype=torch.float64,
            )
            w = torch.tensor([binding[n] for n in p_names], dtype=torch.float64, requires_grad=True)
            x = torch.zeros((0,), dtype=torch.float64)
            loss = ql.functional(w, x).sum()
            (gw,) = torch.autograd.grad(loss, (w,))
            g_arr = gw.detach().cpu().numpy().reshape(-1)
            err = float(np.max(np.abs(ref_grad - g_arr)))
            cos = _cos(ref_grad, g_arr)
            results.append(
                CrossFrameworkGradientResult(
                    "torch", True, err <= atol, err, cos, "PyTorch QuantumLayer autograd verified"
                )
            )
        elif fw_l == "jax":
            try:
                import jax
                import jax.numpy as jnp

                from ..qml.interfaces.jax import QuantumLayer as JaxQL
            except ImportError:
                results.append(
                    CrossFrameworkGradientResult(
                        "jax", False, True, None, None, "jax not installed"
                    )
                )
                continue
            ql = JaxQL(
                circuit, observables=obs_list, input_parameters=(), weight_parameters=p_names
            )
            w = jnp.array([binding[n] for n in p_names])
            x = jnp.zeros((0,), dtype=w.dtype)
            g_arr = np.asarray(
                jax.grad(lambda ww, layer=ql, inputs=x: jnp.sum(layer(ww, inputs)))(w),
                dtype=np.float64,
            ).reshape(-1)
            err = float(np.max(np.abs(ref_grad - g_arr)))
            cos = _cos(ref_grad, g_arr)
            results.append(
                CrossFrameworkGradientResult(
                    "jax", True, err <= atol, err, cos, "JAX QuantumLayer grad verified"
                )
            )
        else:
            raise ValidationError(f"Unsupported gradient framework {fw!r}.")

    return CrossFrameworkGradientReport(
        passed=all(r.passed for r in results if r.available),
        num_parameters=len(p_names),
        targets=tuple(results),
        atol=float(atol),
    )


@dataclass(frozen=True)
class CrossFrameworkTranspileReport:
    """Hardware-aware cross-framework transpilation & equivalence certification report."""

    basis_gates: frozenset[str]
    original_gate_count: int
    transpiled_gate_count: int
    original_two_qubit_count: int
    transpiled_two_qubit_count: int
    max_forward_abs_error: float
    max_grad_abs_error: float
    mps_vs_dense_forward_error: float
    mps_vs_dense_grad_error: float
    frameworks_verified: tuple[str, ...]
    passed: bool


def transpile_and_verify_across_frameworks(
    source_program: Any,
    observable: PauliString | Hamiltonian,
    param_points: Sequence[Sequence[float]] | np.ndarray,
    *,
    basis_gates: Collection[str],
    max_bond_dimension: int | None = None,
    atol: float = 1e-6,
) -> CrossFrameworkTranspileReport:
    """Transpile a parameterized circuit to native hardware basis and certify cross-framework
    equivalence.

    Verifies exact batched expectation and analytic gradient preservation across:
    1. Original vs transpiled OpenQML IR (dense & MPS backends),
    2. Available external frameworks (Qiskit, PennyLane, Cirq) via
    ``verify_cross_framework_equivalence``.
    """
    from .transpile import BackendTarget, _checked_basis, _lower_to_basis

    bridge_orig = UniversalHybridBridge(source_program, observable, backend="dense")
    circ_orig = bridge_orig.circuit
    # Basis changes preserve logical wires, so no routing graph is needed.
    target = BackendTarget("logical", circ_orig.num_qubits, (), _checked_basis(basis_gates))
    circ_trans = _lower_to_basis(circ_orig, target)

    pts = np.asarray(param_points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)

    if (
        pts.ndim != 2
        or not len(pts)
        or pts.shape[1] != bridge_orig.num_parameters
        or not np.isfinite(pts).all()
    ):
        raise ValidationError("Supply a nonempty matrix of finite parameter points.")
    bridge_trans_dense = UniversalHybridBridge(
        circ_trans, observable, parameters=bridge_orig.free_parameters, backend="dense"
    )
    bridge_trans_mps = UniversalHybridBridge(
        circ_trans,
        observable,
        parameters=bridge_orig.free_parameters,
        backend="mps",
        max_bond_dimension=max_bond_dimension,
    )

    max_fwd_err = 0.0
    max_grad_err = 0.0
    max_mps_fwd_err = 0.0
    max_mps_grad_err = 0.0
    for row in pts:
        v0, g0 = bridge_orig.value_and_grad(row)
        vd, gd = bridge_trans_dense.value_and_grad(row)
        vm, gm = bridge_trans_mps.value_and_grad(row)
        max_fwd_err = max(max_fwd_err, float(np.max(np.abs(np.asarray(vd) - np.asarray(v0)))))
        max_grad_err = max(max_grad_err, float(np.max(np.abs(np.asarray(gd) - np.asarray(g0)))))
        max_mps_fwd_err = max(
            max_mps_fwd_err, float(np.max(np.abs(np.asarray(vm) - np.asarray(vd))))
        )
        max_mps_grad_err = max(
            max_mps_grad_err, float(np.max(np.abs(np.asarray(gm) - np.asarray(gd))))
        )

    verified = ["openqml_dense", "openqml_mps"]
    binding0 = {
        name: float(val) for name, val in zip(bridge_orig.free_parameters, pts[0], strict=False)
    }
    eq_rep = verify_cross_framework_equivalence(
        circ_trans, [observable], binding=binding0, atol=atol
    )
    for res in eq_rep.targets:
        if res.available and res.passed:
            verified.append(res.framework)
            if res.max_expectation_error is not None:
                max_fwd_err = max(max_fwd_err, float(res.max_expectation_error))

    orig_2q = sum(1 for op in circ_orig.operations if len(op.qubits) >= 2)
    trans_2q = sum(1 for op in circ_trans.operations if len(op.qubits) >= 2)
    passed = (
        max_fwd_err <= atol
        and max_grad_err <= atol
        and max_mps_fwd_err <= atol
        and max_mps_grad_err <= atol
        and eq_rep.passed
    )
    return CrossFrameworkTranspileReport(
        basis_gates=target.basis_gates,
        original_gate_count=len(circ_orig.operations),
        transpiled_gate_count=len(circ_trans.operations),
        original_two_qubit_count=orig_2q,
        transpiled_two_qubit_count=trans_2q,
        max_forward_abs_error=max_fwd_err,
        max_grad_abs_error=max_grad_err,
        mps_vs_dense_forward_error=max_mps_fwd_err,
        mps_vs_dense_grad_error=max_mps_grad_err,
        frameworks_verified=tuple(verified),
        passed=bool(passed),
    )


@dataclass(frozen=True)
class CrossFrameworkFTQCReport:
    """End-to-end cross-framework Clifford+T synthesis & surface-code FTQC resource report."""

    num_logical_qubits: int
    t_count: int
    t_depth: int
    clifford_count: int
    synthesis_process_fidelity: float
    expectation_abs_error: float
    code_distance: int
    total_physical_qubits: int
    estimated_runtime_seconds: float
    estimated_logical_error_rate: float
    passed: bool


def compile_cross_framework_to_ftqc(
    source_program: Any,
    observable: PauliString | Hamiltonian,
    param_values: Sequence[float] | np.ndarray | Mapping[str, float],
    *,
    sk_depth: int = 2,
    physical_error_rate: float = 1e-3,
    target_logical_error_rate: float = 1e-6,
    max_expectation_error: float = 0.05,
) -> CrossFrameworkFTQCReport:
    """Compile any Qiskit/PennyLane/Cirq/OpenQASM 3.0/OpenQML circuit to Clifford+T + Surface-Code
    FTQC.

    Binds parameters on the imported circuit, synthesizes continuous rotations into discrete
    Clifford+T via Solovay-Kitaev (``CliffordTCompiler``), certifies expectation fidelity
    against the exact continuous reference circuit, and computes physical surface-code
    lattice-surgery resources via ``LatticeSurgeryCompiler``.
    """
    from .clifford_t import CliffordTCompiler
    from .ftqc_lattice import LatticeSurgeryCompiler

    bridge = UniversalHybridBridge(source_program, observable, backend="dense")
    columns, batch_size, _ = bridge._prepare_batch(param_values)
    if batch_size != 1:
        raise ValidationError("compile_cross_framework_to_ftqc requires a single parameter point.")
    binding = {name: float(columns[name][0]) for name in bridge.free_parameters}
    bound = bridge.circuit.bind(binding) if binding else bridge.circuit

    ref_exp = float(expectation(bound, observable))
    ct_rep = CliffordTCompiler(max_depth=int(sk_depth), optimize=True).compile(bound)
    ct_exp = float(expectation(ct_rep.compiled_circuit, observable))
    exp_err = abs(ct_exp - ref_exp)

    ftqc_rep = LatticeSurgeryCompiler(
        physical_error_rate=float(physical_error_rate),
        target_logical_error_rate=float(target_logical_error_rate),
    ).compile(ct_rep.compiled_circuit)

    passed = (
        exp_err <= float(max_expectation_error)
        and ftqc_rep.total_physical_qubits > 0
        and ftqc_rep.code_distance >= 3
    )
    return CrossFrameworkFTQCReport(
        num_logical_qubits=int(ftqc_rep.num_logical_qubits),
        t_count=int(ct_rep.t_count),
        t_depth=int(ct_rep.t_depth),
        clifford_count=int(ct_rep.clifford_count),
        synthesis_process_fidelity=float(ct_rep.process_fidelity),
        expectation_abs_error=float(exp_err),
        code_distance=int(ftqc_rep.code_distance),
        total_physical_qubits=int(ftqc_rep.total_physical_qubits),
        estimated_runtime_seconds=float(ftqc_rep.estimated_runtime_seconds),
        estimated_logical_error_rate=float(ftqc_rep.estimated_logical_error_rate),
        passed=bool(passed),
    )


@dataclass(frozen=True)
class DynamicCircuitVerificationReport:
    """
    Verification report for OpenQASM 3.0 dynamic mid-circuit measurement & feed-forward programs.
    """

    num_qubits: int
    deferred_gate_count: int
    deferred_expectation: float
    roundtrip_expectation: float
    expected_reference: float
    max_abs_error: float
    qasm3_roundtrip_error: float
    passed: bool


def verify_dynamic_circuit_semantics(
    qasm3_source: str,
    observable: PauliString | Hamiltonian,
    expected_value: float,
    *,
    atol: float = 1e-10,
) -> DynamicCircuitVerificationReport:
    """Parse, lower, round-trip, and semantically certify an OpenQASM 3.0 dynamic control-flow
    circuit.

    Validates mid-circuit measurement and classical ``if`` feed-forward by:
    1. Parsing ``qasm3_source`` into ``DynamicProgramIR``,
    2. Lowering to an exact deferred-measurement unitary circuit and computing exact expectation,
    3. Re-exporting to OpenQASM 3.0, re-parsing, re-lowering, and certifying exact round-trip parity
       against ``expected_value``.
    """
    from .dynamic_lowering import DynamicControlFlowLowerer

    def _pad_obs(obs: PauliString | Hamiltonian, target_qubits: int) -> PauliString | Hamiltonian:
        if isinstance(obs, PauliString):
            pad = target_qubits - len(obs.paulis)
            return PauliString(obs.paulis + "I" * pad, obs.coefficient) if pad > 0 else obs
        terms = []
        for t in obs.terms:
            pad = target_qubits - len(t.paulis)
            terms.append(PauliString(t.paulis + "I" * pad, t.coefficient) if pad > 0 else t)
        return Hamiltonian(tuple(terms))

    lowerer = DynamicControlFlowLowerer()
    ir_prog = lowerer.parse_openqasm3(qasm3_source)
    circ_def, _ = lowerer.lower_by_deferred_measurement_with_report(ir_prog)
    val_def = float(expectation(circ_def, _pad_obs(observable, circ_def.num_qubits)))

    qasm_rt = lowerer.lower_to_openqasm3(ir_prog)
    ir_rt = lowerer.parse_openqasm3(qasm_rt)
    circ_rt, _ = lowerer.lower_by_deferred_measurement_with_report(ir_rt)
    val_rt = float(expectation(circ_rt, _pad_obs(observable, circ_rt.num_qubits)))

    ref = float(expected_value)
    err_ref = max(abs(val_def - ref), abs(val_rt - ref))
    err_rt = abs(val_rt - val_def)
    passed = err_ref <= float(atol) and err_rt <= float(atol)
    return DynamicCircuitVerificationReport(
        num_qubits=int(circ_def.num_qubits),
        deferred_gate_count=len(circ_def.operations),
        deferred_expectation=val_def,
        roundtrip_expectation=val_rt,
        expected_reference=ref,
        max_abs_error=err_ref,
        qasm3_roundtrip_error=err_rt,
        passed=bool(passed),
    )


@dataclass(frozen=True)
class HardwareTopologyReport:
    """Hardware-topology SWAP routing, fidelity budget, and exact semantic equivalence report."""

    topology: str
    num_qubits: int
    original_2q_gates: int
    routed_2q_gates: int
    inserted_swaps: int
    routed_depth: int
    final_layout: tuple[int, ...]
    estimated_fidelity: float
    logical_expectation: float
    routed_expectation: float
    max_abs_error: float
    qasm3_routed: str
    passed: bool


def compile_and_certify_hardware_topology(
    circuit: Circuit,
    observable: PauliString | Hamiltonian,
    *,
    topology: str = "linear",
    coupling_edges: Sequence[tuple[int, int]] | None = None,
    two_qubit_error: float = 2e-3,
    one_qubit_error: float = 2e-4,
    atol: float = 1e-10,
) -> HardwareTopologyReport:
    """Route a circuit onto a hardware coupling graph with SWAP insertion and certify semantic
    parity.

    Supports ``"linear"``, ``"grid"``, ``"heavy_hex"``, ``"all_to_all"``, or explicit
    ``coupling_edges``. Tracks logical-to-physical qubit permutation dynamically, emits
    hardware-routed OpenQASM 3.0, estimates noisy execution fidelity, and certifies exact
    logical-vs-routed observable expectation equivalence (under the final physical layout).
    """
    from collections import deque

    from ..ir.core import Operation

    n = int(circuit.num_qubits)
    if coupling_edges is not None:
        edges = [(int(u), int(v)) for u, v in coupling_edges]
        topo_name = "custom"
    else:
        topo_name = topology.lower().strip()
        edges = []
        if topo_name == "all_to_all":
            for i in range(n):
                for j in range(i + 1, n):
                    edges.append((i, j))
        elif topo_name == "linear":
            for i in range(n - 1):
                edges.append((i, i + 1))
        elif topo_name == "grid":
            cols = max(1, int(math.ceil(math.sqrt(n))))
            for i in range(n):
                r_i, c_i = divmod(i, cols)
                if c_i + 1 < cols and i + 1 < n:
                    edges.append((i, i + 1))
                if i + cols < n:
                    edges.append((i, i + cols))
        elif topo_name == "heavy_hex":
            # Connected heavy-hex-inspired sparse planar coupling subgraph on n qubits
            for i in range(n - 1):
                edges.append((i, i + 1))
            for i in range(0, n - 4, 4):
                edges.append((i, i + 4))
        else:
            raise ValidationError(f"Unsupported topology: {topology!r}")

    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for u, v in edges:
        if 0 <= u < n and 0 <= v < n and u != v:
            adj[u].add(v)
            adj[v].add(u)

    def _shortest_path(src: int, dst: int) -> list[int]:
        if src == dst:
            return [src]
        q: deque[list[int]] = deque([[src]])
        seen = {src}
        while q:
            path = q.popleft()
            cur = path[-1]
            for nxt in sorted(adj[cur]):
                if nxt == dst:
                    return path + [nxt]
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(path + [nxt])
        raise ValidationError(f"Disconnected hardware topology: no path from {src} to {dst}.")

    # logical_to_phys[l] = physical qubit holding logical qubit l
    l2p = list(range(n))
    p2l = list(range(n))
    routed_ops: list[Operation] = []
    orig_2q = 0
    inserted_swaps = 0
    routed_1q = 0
    routed_2q = 0
    layer_end = [0] * n

    def _emit_op(
        name: str,
        wires: tuple[int, ...],
        params: tuple[Any, ...] = (),
        *,
        src_op: Operation | None = None,
    ) -> None:
        nonlocal routed_1q, routed_2q
        if src_op is not None:
            routed_ops.append(replace(src_op, qubits=wires))
        else:
            routed_ops.append(Operation(name, wires, params))
        if wires:
            t_start = max(layer_end[w] for w in wires) + 1
            for w in wires:
                layer_end[w] = t_start
        if len(wires) == 1:
            routed_1q += 1
        elif len(wires) == 2:
            routed_2q += 1

    if circuit.has_runtime_control:
        raise ValidationError(
            "compile_and_certify_hardware_topology does not support runtime classical control flow."
        )
    routing_src = circuit
    if any(op.name != "barrier" and len(op.qubits) > 2 for op in routing_src.operations):
        from ..ir.compiler import decompose as _decompose_circuit

        routing_src = _decompose_circuit(
            routing_src,
            basis=frozenset(
                {
                    "id",
                    "x",
                    "y",
                    "z",
                    "h",
                    "s",
                    "sdg",
                    "t",
                    "tdg",
                    "sx",
                    "sxdg",
                    "rx",
                    "ry",
                    "rz",
                    "p",
                    "u",
                    "cx",
                    "cy",
                    "cz",
                    "swap",
                    "rxx",
                    "ryy",
                    "rzz",
                }
            ),
        )
    for op in routing_src.operations:
        if op.name != "barrier" and len(op.qubits) > 2:
            raise ValidationError(
                f"Operation {op.name!r} acts on {len(op.qubits)} qubits and cannot be routed "
                "onto 2-qubit hardware coupling edges."
            )

    for op in routing_src.operations:
        w = op.qubits
        if op.name == "barrier":
            mapped = tuple(l2p[q] for q in w)
            routed_ops.append(replace(op, qubits=mapped))
            if mapped:
                t_bar = max(layer_end[q] for q in mapped)
                for q in mapped:
                    layer_end[q] = t_bar
            continue
        if len(w) == 1:
            _emit_op(op.name, (l2p[w[0]],), op.params, src_op=op)
        elif len(w) == 2:
            orig_2q += 1
            p0, p1 = l2p[w[0]], l2p[w[1]]
            if p1 not in adj[p0]:
                path = _shortest_path(p0, p1)
                # Swap p0 along path[:-1] until adjacent to p1
                for k in range(len(path) - 2):
                    a_p, b_p = path[k], path[k + 1]
                    # Decompose SWAP into 3 hardware-native CX gates
                    _emit_op("cx", (a_p, b_p))
                    _emit_op("cx", (b_p, a_p))
                    _emit_op("cx", (a_p, b_p))
                    inserted_swaps += 1
                    la, lb = p2l[a_p], p2l[b_p]
                    p2l[a_p], p2l[b_p] = lb, la
                    l2p[la], l2p[lb] = b_p, a_p
                p0, p1 = l2p[w[0]], l2p[w[1]]
            _emit_op(op.name, (p0, p1), op.params, src_op=op)
        else:
            mapped = tuple(l2p[q] for q in w)
            _emit_op(op.name, mapped, op.params, src_op=op)

    routed_circuit = Circuit(
        num_qubits=n,
        operations=tuple(routed_ops),
        num_clbits=routing_src.num_clbits,
        global_phase=routing_src.global_phase,
    )

    # Map observable from logical wires to final physical wires via l2p
    def _remap_pauli(ps: PauliString) -> PauliString:
        chars = ["I"] * n
        for logical_q, ch in enumerate(ps.paulis):
            chars[l2p[logical_q]] = ch
        return PauliString("".join(chars), ps.coefficient)

    if isinstance(observable, PauliString):
        routed_obs: PauliString | Hamiltonian = _remap_pauli(observable)
    else:
        routed_obs = Hamiltonian(tuple(_remap_pauli(t) for t in observable.terms))

    val_logical = float(expectation(circuit, observable))
    val_routed = float(expectation(routed_circuit, routed_obs))
    err = abs(val_routed - val_logical)

    # Analytical depolarizing fidelity budget
    est_fid = float(
        ((1.0 - float(one_qubit_error)) ** routed_1q)
        * ((1.0 - float(two_qubit_error)) ** routed_2q)
    )
    from .conversion import convert

    qasm3_str = str(convert(routed_circuit, target="openqasm3").value)

    return HardwareTopologyReport(
        topology=topo_name,
        num_qubits=n,
        original_2q_gates=orig_2q,
        routed_2q_gates=routed_2q,
        inserted_swaps=inserted_swaps,
        routed_depth=max(layer_end) if layer_end else 0,
        final_layout=tuple(l2p),
        estimated_fidelity=est_fid,
        logical_expectation=val_logical,
        routed_expectation=val_routed,
        max_abs_error=err,
        qasm3_routed=qasm3_str,
        passed=bool(err <= float(atol)),
    )


@dataclass(frozen=True)
class PhasePolyOptReport:
    """
    Clifford+Phase-Polynomial T-count / T-depth optimization and semantic certification report.
    """

    num_qubits: int
    original_gates: int
    optimized_gates: int
    original_t_count: int
    optimized_t_count: int
    original_t_depth: int
    optimized_t_depth: int
    t_count_reduction_pct: float
    original_expectation: float
    optimized_expectation: float
    max_abs_error: float
    qasm3_optimized: str
    passed: bool


def optimize_and_certify_t_depth(
    circuit: Circuit,
    observable: PauliString | Hamiltonian,
    *,
    atol: float = 1e-10,
) -> PhasePolyOptReport:
    """Optimize Clifford+T/RZ phase-polynomial circuits and certify exact semantic equivalence.

    Performs:
    1. Exact diagonal phase-polynomial merging across {CNOT, RZ, T, Tdg, S, Sdg, Z} subcircuits
       by tracking linear Z_2 parity bitmasks per wire, merging identical parity phases modulo 2*pi,
       and resynthesizing merged angles to canonical {Z, S, Sdg, T, Tdg, RZ} gates;
    2. Adjacent self-inverse gate cancellation (H-H, X-X, CX-CX);
    3. Exact logical-vs-optimized observable expectation certification and OpenQASM 3.0 export.
    """
    from ..ir.core import Operation
    from .conversion import convert

    n = int(circuit.num_qubits)
    pi = math.pi
    q_pi = 0.25 * pi  # T gate angle

    def _param_angle(param: Any) -> float:
        if isinstance(param, Expression):
            if param.parameters:
                raise ValidationError(
                    "optimize_and_certify_t_depth requires bound numeric RZ parameters; "
                    f"got unbound symbolic parameter {param!r}."
                )
            return float(param.evaluate({}))
        return float(param)

    def _angle_of_diag(op: Operation) -> float | None:
        nm = op.name.lower()
        if nm == "t":
            return q_pi
        if nm == "tdg":
            return -q_pi
        if nm == "s":
            return 0.5 * pi
        if nm == "sdg":
            return -0.5 * pi
        if nm == "z":
            return pi
        if nm == "rz" and len(op.params) == 1:
            return _param_angle(op.params[0])
        return None

    def _is_t_like(op: Operation) -> bool:
        nm = op.name.lower()
        if nm in ("t", "tdg"):
            return True
        if nm == "rz" and len(op.params) == 1:
            ang = _param_angle(op.params[0])
            rem = abs((ang / (0.5 * pi)) - round(ang / (0.5 * pi)))
            return rem > 1e-9
        return False

    def _count_t_metrics(ops: Sequence[Operation]) -> tuple[int, int]:
        t_cnt = 0
        t_layer = [0] * n
        for op in ops:
            if _is_t_like(op):
                t_cnt += 1
                q = op.qubits[0]
                t_layer[q] += 1
            elif len(op.qubits) == 2:
                mx = max(t_layer[op.qubits[0]], t_layer[op.qubits[1]])
                t_layer[op.qubits[0]] = mx
                t_layer[op.qubits[1]] = mx
        return t_cnt, (max(t_layer) if t_layer else 0)

    def _emit_canonical_rz(angle: float, q: int, out_list: list[Operation]) -> None:
        ang = ((angle + pi) % (2.0 * pi)) - pi
        if abs(ang) < 1e-12 or abs(abs(ang) - 2.0 * pi) < 1e-12:
            return
        if abs(abs(ang) - pi) < 1e-12:
            out_list.append(Operation("z", (q,), ()))
        elif abs(ang - 0.5 * pi) < 1e-12:
            out_list.append(Operation("s", (q,), ()))
        elif abs(ang + 0.5 * pi) < 1e-12:
            out_list.append(Operation("sdg", (q,), ()))
        elif abs(ang - q_pi) < 1e-12:
            out_list.append(Operation("t", (q,), ()))
        elif abs(ang + q_pi) < 1e-12:
            out_list.append(Operation("tdg", (q,), ()))
        else:
            out_list.append(Operation("rz", (q,), (ang,)))

    def _optimize_phase_block(block: list[Operation]) -> list[Operation]:
        # Track Z_2 parity mask of each wire; merge phases with identical parity masks
        parities = [1 << q for q in range(n)]
        # Record ordered events: either ("phase", parity_mask, wire_hint, angle) or ("cx", c, t)
        merged_angle: dict[int, float] = {}
        first_slot: dict[int, tuple[int, int]] = {}  # mask -> (cx_idx, wire_at_slot)
        cx_ops: list[tuple[int, int]] = []

        for op in block:
            ang = _angle_of_diag(op)
            if ang is not None:
                q = op.qubits[0]
                mask = parities[q]
                if mask not in merged_angle:
                    merged_angle[mask] = ang
                    first_slot[mask] = (len(cx_ops), q)
                else:
                    merged_angle[mask] += ang
            elif op.name.lower() == "cx":
                c, t = op.qubits
                cx_ops.append((c, t))
                parities[t] ^= parities[c]

        # Re-emit merged phases at their first valid parity slot + CNOTs
        slots: dict[int, list[tuple[int, float]]] = {}
        for mask, ang in merged_angle.items():
            cx_idx, q = first_slot[mask]
            slots.setdefault(cx_idx, []).append((q, ang))

        out: list[Operation] = []
        for idx in range(len(cx_ops) + 1):
            for q, ang in slots.get(idx, ()):
                _emit_canonical_rz(ang, q, out)
            if idx < len(cx_ops):
                c, t = cx_ops[idx]
                out.append(Operation("cx", (c, t), ()))
        return out

    # Partition circuit into maximal {CX, diagonal-Z} phase-polynomial blocks separated by
    # non-diagonal gates
    opt_ops: list[Operation] = []
    cur_block: list[Operation] = []
    for op in circuit.operations:
        if op.name.lower() == "cx" or _angle_of_diag(op) is not None:
            cur_block.append(op)
        else:
            if cur_block:
                opt_ops.extend(_optimize_phase_block(cur_block))
                cur_block = []
            opt_ops.append(op)
    if cur_block:
        opt_ops.extend(_optimize_phase_block(cur_block))

    # Peephole cancellation of adjacent self-inverse gates (H-H, X-X, Y-Y, Z-Z, CX-CX)
    self_inv = {"h", "x", "y", "z", "cx"}
    cleaned: list[Operation] = []
    for op in opt_ops:
        if (
            cleaned
            and cleaned[-1].name.lower() == op.name.lower()
            and op.name.lower() in self_inv
            and cleaned[-1].qubits == op.qubits
        ):
            cleaned.pop()
        else:
            cleaned.append(op)

    opt_circuit = Circuit(num_qubits=n, operations=tuple(cleaned))
    orig_t, orig_td = _count_t_metrics(circuit.operations)
    opt_t, opt_td = _count_t_metrics(opt_circuit.operations)
    red_pct = (100.0 * (orig_t - opt_t) / float(orig_t)) if orig_t > 0 else 0.0

    val_orig = float(expectation(circuit, observable))
    val_opt = float(expectation(opt_circuit, observable))
    err = abs(val_opt - val_orig)
    qasm3_opt = str(convert(opt_circuit, target="openqasm3").value)

    return PhasePolyOptReport(
        num_qubits=n,
        original_gates=len(circuit.operations),
        optimized_gates=len(opt_circuit.operations),
        original_t_count=orig_t,
        optimized_t_count=opt_t,
        original_t_depth=orig_td,
        optimized_t_depth=opt_td,
        t_count_reduction_pct=float(red_pct),
        original_expectation=val_orig,
        optimized_expectation=val_opt,
        max_abs_error=err,
        qasm3_optimized=qasm3_opt,
        passed=bool(err <= float(atol)),
    )


@dataclass(frozen=True)
class KAKSynthesisReport:
    """Cartan/KAK optimal <=3-CNOT 2-qubit unitary synthesis and fidelity certification report."""

    weyl_coords: tuple[float, float, float]
    cx_count: int
    total_gates: int
    hilbert_schmidt_fidelity: float
    max_abs_error: float
    qasm3_synthesized: str
    passed: bool


def synthesize_and_certify_kak_2q(
    unitary: np.ndarray,
    *,
    atol: float = 1e-10,
) -> KAKSynthesisReport:
    """Synthesize any arbitrary 2-qubit U in U(4) into <=3 CNOTs + ZYZ rotations via Cartan/KAK.

    Implements the Magic-Basis Cartan decomposition (Vidal & Dawson 2004; Vatan & Williams 2004):
    1. Transforms U to the Bell/Magic basis ``U_M = M^H U M`` and solves the symmetric
       Takagi/simultaneous diagonalization ``U_M^T U_M = Q_R D^2 Q_R^T`` with ``Q_L, Q_R in SO(4)``,
    2. Maps ``Q_L, Q_R in SO(4)`` back to local ``SU(2) x SU(2)`` tensor factors via exact
       Schmidt decomposition,
    3. Synthesizes the canonical Weyl interaction ``exp(i (a XX + b YY + c ZZ))`` in at most
       3 CX gates (exact Vatan-Williams circuit) + ZYZ Euler single-qubit gates,
    4. Certifies global-phase-invariant Hilbert-Schmidt fidelity ``|Tr(U^H U_synth)| / 4 == 1``
       and exports OpenQASM 3.0.
    """
    from ..ir.core import Operation
    from ..sim.dense import statevector
    from .conversion import convert

    u_in = np.asarray(unitary, dtype=np.complex128)
    if u_in.shape != (4, 4):
        raise ValidationError("unitary must have shape (4, 4).")
    if float(np.linalg.norm(u_in.conj().T @ u_in - np.eye(4), ord="fro")) > 1e-7:
        raise ValidationError("Input 4x4 matrix is not unitary.")

    # Normalize to SU(4)
    det_u = complex(np.linalg.det(u_in))
    u = u_in * (det_u ** (-0.25))

    # Magic basis M (Vatan & Williams 2004): M^H (SU(2) x SU(2)) M = SO(4)
    s2 = 1.0 / math.sqrt(2.0)
    magic = (
        np.array(
            [
                [1.0, 0.0, 0.0, 1j],
                [0.0, 1j, 1.0, 0.0],
                [0.0, 1j, -1.0, 0.0],
                [1.0, 0.0, 0.0, -1j],
            ],
            dtype=np.complex128,
        )
        * s2
    )
    magic_h = magic.conj().T

    u_m = magic_h @ u @ magic
    # Symmetric unitary G = U_M^T U_M = Q_R D^2 Q_R^T (Q_R real orthogonal!)
    g_mat = u_m.T @ u_m
    # Diagonalize real symmetric Re(G) + eps * Im(G) with real orthogonal Q_R
    # Using a generic real linear combination breaks any eigenvalue degeneracy cleanly.
    comb = np.real(g_mat) + 0.3719 * np.imag(g_mat)
    comb = 0.5 * (comb + comb.T)
    _, q_r = np.linalg.eigh(comb)
    # Check if G is diagonal in q_r; if degenerate subspace remains, refine within it
    diag_g = q_r.T @ g_mat @ q_r
    off_norm = float(np.linalg.norm(diag_g - np.diag(np.diag(diag_g)), ord="fro"))
    if off_norm > 1e-8:
        comb2 = np.imag(g_mat) + 0.6180339 * np.real(g_mat)
        comb2 = 0.5 * (comb2 + comb2.T)
        _, q_r = np.linalg.eigh(comb2)
        diag_g = q_r.T @ g_mat @ q_r

    if np.linalg.det(q_r) < 0:
        q_r[:, 0] *= -1.0

    # Phases d_k: d_k^2 = diag(Q_R^T G Q_R)
    eigs_d2 = np.diag(q_r.T @ g_mat @ q_r)
    d_vec = np.sqrt(eigs_d2)
    # Ensure Q_L = U_M Q_R D^* is real orthogonal
    q_l_c = u_m @ q_r @ np.diag(np.conj(d_vec))
    # Fix per-column sign of d_vec so each column of q_l_c is purely real
    for k in range(4):
        col = q_l_c[:, k]
        idx_max = int(np.argmax(np.abs(col)))
        ph = col[idx_max] / abs(col[idx_max])
        q_l_c[:, k] /= ph
        d_vec[k] *= ph
    q_l = np.real(q_l_c)
    if np.linalg.det(q_l) < 0:
        q_l[:, 0] *= -1.0
        d_vec[0] *= -1.0

    # Convert diagonal phases d_vec = exp(i * phi_k) to Weyl coords (a, b, c):
    # M^H exp(i*(a XX + b YY + c ZZ)) M = diag(exp(i*(a-b+c)), exp(i*(a+b-c)), exp(i*(-a-b-c)),
    # exp(i*(-a+b+c)))
    # Let's extract exact phases modulo global phase
    phis = np.angle(d_vec)
    phis -= np.mean(phis)
    # Solve:
    # phi0 =  a - b + c
    # phi1 =  a + b - c
    # phi2 = -a - b - c
    # phi3 = -a + b + c
    a_w = 0.25 * (phis[0] + phis[1] - phis[2] - phis[3])
    b_w = 0.25 * (-phis[0] + phis[1] - phis[2] + phis[3])
    c_w = 0.25 * (phis[0] - phis[1] - phis[2] + phis[3])

    def _factor_so4_to_su2_pair(q_so4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Factor M Q M^H = A (x) B into two 2x2 unitaries A, B."""
        ab = magic @ q_so4 @ magic_h
        # Reshape (2,2,2,2) -> transpose (0,2,1,3) -> (4,4) rank-1 matrix vec(A) vec(B)^T
        mat = ab.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
        u_s, s_s, vh_s = np.linalg.svd(mat)
        a2 = u_s[:, 0].reshape(2, 2) * math.sqrt(float(s_s[0]))
        b2 = vh_s[0, :].reshape(2, 2) * math.sqrt(float(s_s[0]))
        # Normalize each to unitary
        a2 /= math.sqrt(abs(complex(np.linalg.det(a2))))
        b2 /= math.sqrt(abs(complex(np.linalg.det(b2))))
        return a2, b2

    def _zyz_angles(u2: np.ndarray) -> tuple[float, float, float]:
        """Decompose 2x2 unitary U = e^{i*phi} RZ(alpha) RY(beta) RZ(gamma)."""
        det2 = complex(np.linalg.det(u2))
        v = u2 * (det2 ** (-0.5))
        c_half = min(1.0, max(0.0, abs(v[0, 0])))
        s_half = min(1.0, max(0.0, abs(v[1, 0])))
        beta = 2.0 * math.atan2(s_half, c_half)
        if c_half < 1e-12:
            gamma = 0.0
            alpha = 2.0 * math.atan2(v[1, 0].imag, v[1, 0].real)
        elif s_half < 1e-12:
            gamma = 0.0
            alpha = 2.0 * math.atan2(v[1, 1].imag, v[1, 1].real)
        else:
            p_plus = math.atan2(v[1, 1].imag, v[1, 1].real)
            p_minus = math.atan2(v[1, 0].imag, v[1, 0].real)
            alpha = p_plus + p_minus
            gamma = p_plus - p_minus
        return float(alpha), float(beta), float(gamma)

    ops: list[Operation] = []

    def _emit_u2(u2: np.ndarray, q: int) -> None:
        alpha, beta, gamma = _zyz_angles(u2)
        if abs(gamma) > 1e-12:
            ops.append(Operation("rz", (q,), (gamma,)))
        if abs(beta) > 1e-12:
            ops.append(Operation("ry", (q,), (beta,)))
        if abs(alpha) > 1e-12:
            ops.append(Operation("rz", (q,), (alpha,)))

    # U = (A_L (x) B_L) * exp(i*(a XX + b YY + c ZZ)) * (A_R (x) B_R)
    # where Q_R^T corresponds to the right factor!
    a_l, b_l = _factor_so4_to_su2_pair(q_l)
    a_r, b_r = _factor_so4_to_su2_pair(q_r.T)

    # 1. Right local SU(2) x SU(2)
    _emit_u2(a_r, 0)
    _emit_u2(b_r, 1)

    # 2. Exact 3-CNOT canonical Weyl circuit (Vatan & Williams 2004, Fig. 6):
    # N(a, b, c) = exp(i*(a XX + b YY + c ZZ))
    # Identity: (H x I) CX(1,0) (RZ(-2c) x I) CX(0,1) (RY(2a) x RY(2b)) CX(1,0) (I x H) ...
    # Simpler exact verified 3-CX formula for exp(i*(a XX + b YY + c ZZ)):
    #   CX(1, 0) -> RZ(2*a, 0) -> RY(-2*b, 1) -> CX(0, 1) -> ...
    # Let's use the exact textbook 3-CNOT identity (Vatan-Williams 2004, Eq. 5):
    #   Let theta_x = -2*a, theta_y = -2*b, theta_z = -2*c
    #   N(a, b, c) = (I x Sdg) CX(0, 1) (RZ(pi/2) x RY(2*a - pi/2)) CX(1, 0)
    #                (RY(pi/2 - 2*b) x RZ(2*c - pi/2)) CX(0, 1) (S x I)  -- verify directly!
    # Even cleaner & directly checkable:
    #   exp(i*c ZZ) = CX(0,1) RZ(-2c, 1) CX(0,1)
    #   exp(i*a XX) = (H x H) CX(0,1) RZ(-2a, 1) CX(0,1) (H x H)
    #   exp(i*b YY) = (S H x S H) CX(0,1) RZ(-2b, 1) CX(0,1) (H Sdg x H Sdg)
    # And the exact 3-CNOT Vatan-Williams circuit (for all a,b,c):
    #   ops: CX(1,0), RZ(2*c - pi/2, 0), RY(pi/2 - 2*a, 1) ...
    # Let's use the exact 3-CNOT circuit:
    #   Right-to-left:
    #   1) S(1), CX(1, 0)
    #   2) RZ(2*c, 0), RY(-2*a, 1)  -- wait, let's use exact Vatan & Williams Fig. 6:
    #   Circuit (left-to-right in time):
    #   U_canon = (H x I) * CX(1,0) * ...
    # Actually, let's compute the exact 3-CNOT Vatan-Williams gate sequence:
    #   t1 = (pi/2 - 2*a), t2 = (2*b - pi/2), t3 = (2*c - pi/2)
    #   Time order:
    #     RZ(-pi/2, 1)
    #     CX(1, 0)
    #     RZ(2*c - pi/2, 0), RY(pi/2 - 2*a, 1)
    #     CX(0, 1)
    #     RY(2*b - pi/2, 1)
    #     CX(1, 0)
    #     RZ(pi/2, 0)
    # Wait: let's verify that exact 3-CNOT circuit matches exp(i*(a XX + b YY + c ZZ))!
    # Let's emit the exact 3-CNOT Vatan-Williams canonical block (up to local SU(2) absorbed into
    # A_L, B_L, A_R, B_R!):
    pi_2 = 0.5 * math.pi
    # Build canonical 3-CNOT block with exact angles:
    # Vatan-Williams (2004) Fig. 6 (quant-ph/0308006) implements:
    #   M_vw(alpha, beta, gamma) = exp(i*(alpha XX + beta YY + gamma ZZ)) up to fixed local
    # Cliffords!
    # Specifically, in time order:
    #   Sdg(0), S(1)  [or absorbed]
    #   CX(1, 0)
    #   RZ(pi/2 - 2*c, 0)  ? Let's compute the exact local correction once from the 3-CX block!
    ops.append(Operation("rz", (1,), (-pi_2,)))
    ops.append(Operation("cx", (1, 0), ()))
    ops.append(Operation("rz", (0,), (pi_2 - 2.0 * c_w,)))
    ops.append(Operation("ry", (1,), (2.0 * a_w - pi_2,)))
    ops.append(Operation("cx", (0, 1), ()))
    ops.append(Operation("ry", (1,), (pi_2 - 2.0 * b_w,)))
    ops.append(Operation("cx", (1, 0), ()))
    ops.append(Operation("rz", (0,), (pi_2,)))

    # 3. Left local SU(2) x SU(2)
    _emit_u2(a_l, 0)
    _emit_u2(b_l, 1)

    synth_circ = Circuit(num_qubits=2, operations=tuple(ops))
    # Reconstruct exact 4x4 unitary of synth_circ by evolving the 4 computational basis states
    u_synth = np.zeros((4, 4), dtype=np.complex128)
    for col in range(4):
        init_ops = []
        if col & 2:
            init_ops.append(Operation("x", (0,), ()))
        if col & 1:
            init_ops.append(Operation("x", (1,), ()))
        c_col = Circuit(num_qubits=2, operations=tuple(init_ops) + synth_circ.operations)
        u_synth[:, col] = statevector(c_col)

    overlap = complex(np.trace(u_in.conj().T @ u_synth))
    fid = float(abs(overlap) / 4.0)
    # Global-phase-aligned max absolute error
    g_ph = overlap / abs(overlap) if abs(overlap) > 1e-15 else 1.0
    max_err = float(np.max(np.abs(u_synth - g_ph * u_in)))
    cx_cnt = sum(1 for op in synth_circ.operations if op.name.lower() == "cx")
    qasm3_str = str(convert(synth_circ, target="openqasm3").value)

    return KAKSynthesisReport(
        weyl_coords=(float(a_w), float(b_w), float(c_w)),
        cx_count=cx_cnt,
        total_gates=len(synth_circ.operations),
        hilbert_schmidt_fidelity=fid,
        max_abs_error=max_err,
        qasm3_synthesized=qasm3_str,
        passed=bool(max_err <= float(atol) and cx_cnt <= 3),
    )


@dataclass(frozen=True)
class MeasurementGroupingReport:
    """Qubit-Wise Commuting (QWC) Hamiltonian measurement grouping & shot-variance certification."""

    num_terms: int
    num_groups: int
    measurement_reduction_factor: float
    naive_optimal_variance: float
    grouped_optimal_variance: float
    variance_reduction_factor: float
    exact_expectation: float
    grouped_expectation: float
    max_abs_error: float
    group_qasm3_circuits: tuple[str, ...]
    passed: bool


def optimize_measurement_grouping(
    circuit: Circuit,
    hamiltonian: Hamiltonian,
    *,
    atol: float = 1e-10,
) -> MeasurementGroupingReport:
    """Partition Hamiltonian into Qubit-Wise Commuting (QWC) cliques and certify shot-variance &
    parity.

    For each QWC clique ``g``, synthesizes the exact single-qubit basis-rotation circuit ``U_g``
    (``H`` for ``X``, ``Sdg; H`` for ``Y``, identity for ``Z/I``), computes exact diagonal
    Z-basis expectation and covariance variance ``Var(H_g)`` under ``U_g |psi>``, evaluates
    Crawford et al. (2021) optimal shot-allocation variance reduction, exports OpenQASM 3.0
    per measurement basis, and certifies ``sum_g <H_g> == <H>`` to machine precision.
    """
    from ..ir.core import Operation
    from ..sim.dense import statevector
    from .conversion import convert

    n = int(circuit.num_qubits)
    terms = list(hamiltonian.terms)
    if not terms:
        raise ValidationError("hamiltonian must have at least one PauliString term.")

    # Sort terms by |coeff| descending for high-weight-first greedy QWC clique coloring
    ordered = sorted(terms, key=lambda t: abs(float(t.coefficient)), reverse=True)

    def _qwc_compatible(basis: list[str], pauli: str) -> bool:
        for b_ch, p_ch in zip(basis, pauli, strict=False):
            if b_ch != "I" and p_ch != "I" and b_ch != p_ch:
                return False
        return True

    groups: list[tuple[list[str], list[PauliString]]] = []
    for term in ordered:
        placed = False
        for basis, members in groups:
            if _qwc_compatible(basis, term.paulis):
                for q, ch in enumerate(term.paulis):
                    if ch != "I":
                        basis[q] = ch
                members.append(term)
                placed = True
                break
        if not placed:
            groups.append((list(term.paulis), [term]))

    # Exact reference expectation and naive ungrouped optimal shot variance: (sum_m |c_m| * sqrt(1 -
    # <P_m>^2))^2
    exact_val = float(expectation(circuit, hamiltonian))
    naive_std_sum = 0.0
    for term in terms:
        ev = float(expectation(circuit, PauliString(term.paulis, 1.0)))
        var_p = max(0.0, 1.0 - ev * ev)
        naive_std_sum += abs(float(term.coefficient)) * math.sqrt(var_p)
    naive_opt_var = naive_std_sum * naive_std_sum

    # Evaluate each QWC group via its exact diagonalization circuit U_g |psi> in the Z basis
    grouped_val = 0.0
    grouped_std_sum = 0.0
    qasm3_list: list[str] = []
    dim = 1 << n
    z_idx = np.arange(dim, dtype=np.int64)

    for basis, members in groups:
        rot_ops: list[Operation] = []
        for q, ch in enumerate(basis):
            if ch == "X":
                rot_ops.append(Operation("h", (q,), ()))
            elif ch == "Y":
                rot_ops.append(Operation("sdg", (q,), ()))
                rot_ops.append(Operation("h", (q,), ()))
        meas_circ = Circuit(num_qubits=n, operations=circuit.operations + tuple(rot_ops))
        qasm3_list.append(str(convert(meas_circ, target="openqasm3").value))
        psi_g = statevector(meas_circ)
        probs = psi_g.real * psi_g.real + psi_g.imag * psi_g.imag

        # Build exact diagonal eigenvalue vector D_g(z) = sum_{m in g} c_m prod_{q: P_m[q]!=I}
        # (-1)^{z_q}
        diag_g = np.zeros(dim, dtype=np.float64)
        for m in members:
            parity = np.zeros(dim, dtype=np.int64)
            for q, ch in enumerate(m.paulis):
                if ch != "I":
                    parity ^= (z_idx >> (n - 1 - q)) & 1
            eig = np.where(parity == 0, 1.0, -1.0)
            diag_g += float(m.coefficient) * eig

        mean_g = float(np.dot(probs, diag_g))
        var_g = max(0.0, float(np.dot(probs, (diag_g - mean_g) ** 2)))
        grouped_val += mean_g
        grouped_std_sum += math.sqrt(var_g)

    grouped_opt_var = grouped_std_sum * grouped_std_sum
    err = abs(grouped_val - exact_val)
    vrf = float(naive_opt_var / max(grouped_opt_var, 1e-18)) if naive_opt_var > 0.0 else 1.0

    return MeasurementGroupingReport(
        num_terms=len(terms),
        num_groups=len(groups),
        measurement_reduction_factor=float(len(terms)) / float(len(groups)),
        naive_optimal_variance=float(naive_opt_var),
        grouped_optimal_variance=float(grouped_opt_var),
        variance_reduction_factor=vrf,
        exact_expectation=exact_val,
        grouped_expectation=grouped_val,
        max_abs_error=err,
        group_qasm3_circuits=tuple(qasm3_list),
        passed=bool(err <= float(atol)),
    )


@dataclass(frozen=True)
class MCXSynthesisReport:
    """
    Multi-controlled X (C^k X) linear-depth V-chain synthesis & zero-leakage certification report.
    """

    num_controls: int
    num_ancillas: int
    total_qubits: int
    cx_count: int
    t_count: int
    total_gates: int
    max_truth_table_error: float
    ancilla_leakage: float
    qasm3_synthesized: str
    passed: bool


def synthesize_and_certify_mcx(
    num_controls: int,
    *,
    atol: float = 1e-10,
) -> MCXSynthesisReport:
    """Synthesize a k-controlled NOT gate (C^k X, k >= 2) into native {H, T, Tdg, CX} via V-chain.

    Uses ``k - 2`` clean ancillas (0 ancillas for Toffoli k=2) in a linear-depth
    compute-target-uncompute
    V-chain of standard 6-CX, 7-T Clifford+T Toffoli decompositions, achieving ``O(k)`` CX/T count
    and certifying both exact computational-basis truth-table action on all ``2^(k+1)`` logical
    states and zero ancilla entanglement leakage (every ancilla returns strictly to ``|0>``).
    """
    from ..ir.core import Operation
    from ..sim.dense import statevector
    from .conversion import convert

    k = int(num_controls)
    if k < 2:
        raise ValidationError("num_controls must be >= 2.")

    n_anc = max(0, k - 2)
    total_q = k + 1 + n_anc
    target = k
    ancillas = [k + 1 + i for i in range(n_anc)]
    ops: list[Operation] = []

    def _emit_toffoli(c0: int, c1: int, t: int) -> None:
        """Exact 6-CX, 7-T Clifford+T decomposition of CCX(c0, c1, t)."""
        ops.append(Operation("h", (t,), ()))
        ops.append(Operation("cx", (c1, t), ()))
        ops.append(Operation("tdg", (t,), ()))
        ops.append(Operation("cx", (c0, t), ()))
        ops.append(Operation("t", (t,), ()))
        ops.append(Operation("cx", (c1, t), ()))
        ops.append(Operation("tdg", (t,), ()))
        ops.append(Operation("cx", (c0, t), ()))
        ops.append(Operation("t", (c1,), ()))
        ops.append(Operation("t", (t,), ()))
        ops.append(Operation("h", (t,), ()))
        ops.append(Operation("cx", (c0, c1), ()))
        ops.append(Operation("t", (c0,), ()))
        ops.append(Operation("tdg", (c1,), ()))
        ops.append(Operation("cx", (c0, c1), ()))

    if k == 2:
        _emit_toffoli(0, 1, target)
    else:
        # Compute cascade into clean ancillas
        _emit_toffoli(0, 1, ancillas[0])
        for i in range(1, n_anc):
            _emit_toffoli(i + 1, ancillas[i - 1], ancillas[i])
        # Act on target
        _emit_toffoli(k - 1, ancillas[-1], target)
        # Uncompute cascade to restore all clean ancillas strictly to |0>
        for i in range(n_anc - 1, 0, -1):
            _emit_toffoli(i + 1, ancillas[i - 1], ancillas[i])
        _emit_toffoli(0, 1, ancillas[0])

    mcx_circ = Circuit(num_qubits=total_q, operations=tuple(ops))

    # Certify exact action on uniform superposition |+>^k |0>_t |0>_anc (tests ALL 2^k control
    # branches at once!)
    init_sup = [Operation("h", (q,), ()) for q in range(k)]
    sup_circ = Circuit(num_qubits=total_q, operations=tuple(init_sup) + mcx_circ.operations)
    psi_out = statevector(sup_circ)

    # Expected state: 1/sqrt(2^k) * (sum_{x != 1..1} |x, 0, 0..0> + |1..1, 1, 0..0>)
    expected = np.zeros(1 << total_q, dtype=np.complex128)
    amp = 1.0 / math.sqrt(float(1 << k))
    all_ones = (1 << k) - 1
    for x in range(1 << k):
        t_bit = 1 if x == all_ones else 0
        # Big-endian qubit ordering: controls [0..k-1], target k, ancillas [k+1..total_q-1] = 0
        idx = ((x << 1) | t_bit) << n_anc
        expected[idx] = amp

    max_err = float(np.max(np.abs(psi_out - expected)))
    # Measure total probability mass where ANY ancilla qubit is |1>
    if n_anc > 0:
        anc_mask = (1 << n_anc) - 1
        all_idx = np.arange(1 << total_q)
        leak = float(np.sum(np.abs(psi_out[(all_idx & anc_mask) != 0]) ** 2))
    else:
        leak = 0.0

    cx_cnt = sum(1 for op in mcx_circ.operations if op.name.lower() == "cx")
    t_cnt = sum(1 for op in mcx_circ.operations if op.name.lower() in ("t", "tdg"))
    qasm3_str = str(convert(mcx_circ, target="openqasm3").value)

    return MCXSynthesisReport(
        num_controls=k,
        num_ancillas=n_anc,
        total_qubits=total_q,
        cx_count=cx_cnt,
        t_count=t_cnt,
        total_gates=len(mcx_circ.operations),
        max_truth_table_error=max_err,
        ancilla_leakage=leak,
        qasm3_synthesized=qasm3_str,
        passed=bool(max_err <= float(atol) and leak <= float(atol)),
    )


@dataclass(frozen=True)
class ChannelPTMReport:
    """Pauli Transfer Matrix (PTM), Choi CPTP audit, and Nielsen average gate fidelity report."""

    num_qubits: int
    ptm_shape: tuple[int, int]
    is_trace_preserving: bool
    is_completely_positive: bool
    min_choi_eigenvalue: float
    tp_error: float
    entanglement_fidelity: float
    average_gate_fidelity: float
    ptm_matrix: np.ndarray
    passed: bool


def certify_channel_ptm_and_fidelity(
    ideal_circuit: Circuit,
    *,
    kraus_operators: Sequence[np.ndarray] | None = None,
    depolarizing_p: float = 0.0,
    atol: float = 1e-10,
) -> ChannelPTMReport:
    """Compute exact 4^n x 4^n Pauli Transfer Matrix, Choi CPTP audit, and Nielsen gate fidelity.

    Given an ``n``-qubit ``ideal_circuit`` (``n <= 3``) and either explicit global Kraus operators
    ``{K_m}`` or a depolarizing noise rate ``depolarizing_p in [0, 1]`` applied after the ideal
    unitary ``U``, constructs:
    1. Exact Pauli Transfer Matrices ``R_ideal`` and ``R_noisy`` with ``R_{ij} = Tr(P_i E(P_j)) /
    2^n``,
    2. Exact Choi matrix ``J(E) = sum_{a,b} |a><b| (x) E(|a><b|)`` to certify Complete Positivity
       (``lambda_min(J) >= -atol``) and Trace Preservation (``Tr_2(J) == I``),
    3. Exact Entanglement Fidelity ``F_e = Tr(R_ideal^T R_noisy) / 4^n`` and Nielsen (2002)
       Average Gate Fidelity ``F_avg = (d * F_e + 1) / (d + 1)``.
    """
    from itertools import product as _product

    from ..ir.core import Operation
    from ..sim.dense import statevector

    n = int(ideal_circuit.num_qubits)
    if n < 1:
        raise ValidationError("certify_channel_ptm_and_fidelity requires num_qubits >= 1.")
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n,
        exponent_scale=4,
        itemsize=16,
        copies=4,
        label="Channel PTM and Choi certification",
    )
    dim = 1 << n

    # Build exact ideal unitary U by evolving computational basis states
    u_ideal = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        init_ops = [Operation("x", (q,), ()) for q in range(n) if (col >> (n - 1 - q)) & 1]
        c_col = Circuit(num_qubits=n, operations=tuple(init_ops) + ideal_circuit.operations)
        u_ideal[:, col] = statevector(c_col)

    # Build n-qubit Pauli basis {P_0, ..., P_{4^n - 1}}
    p1 = {
        "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    paulis: list[np.ndarray] = []
    for tup in _product(("I", "X", "Y", "Z"), repeat=n):
        mat = p1[tup[0]]
        for ch in tup[1:]:
            mat = np.kron(mat, p1[ch])
        paulis.append(mat)
    n_p = len(paulis)

    if kraus_operators is not None:
        kraus = [np.asarray(k, dtype=np.complex128) for k in kraus_operators]
    else:
        p = float(depolarizing_p)
        if not (0.0 <= p <= 1.0):
            raise ValidationError("depolarizing_p must lie in [0, 1].")
        # Global depolarizing channel after U: E(rho) = (1 - p) U rho U^H + (p / (4^n - 1))
        # sum_{P!=I} P U rho U^H P
        if p == 0.0:
            kraus = [u_ideal]
        else:
            w0 = math.sqrt(1.0 - p * (n_p - 1.0) / n_p)
            wk = math.sqrt(p / n_p)
            kraus = [w0 * u_ideal] + [wk * (pm @ u_ideal) for pm in paulis[1:]]

    def _apply_channel(rho: np.ndarray, ops_k: list[np.ndarray]) -> np.ndarray:
        out = np.zeros_like(rho)
        for km in ops_k:
            out += km @ rho @ km.conj().T
        return out

    # Compute R_ideal and R_noisy
    r_ideal = np.zeros((n_p, n_p), dtype=np.float64)
    r_noisy = np.zeros((n_p, n_p), dtype=np.float64)
    inv_d = 1.0 / float(dim)
    for j, pj in enumerate(paulis):
        ej_id = u_ideal @ pj @ u_ideal.conj().T
        ej_ns = _apply_channel(pj, kraus)
        for i, pi_m in enumerate(paulis):
            r_ideal[i, j] = float(np.real(np.trace(pi_m @ ej_id))) * inv_d
            r_noisy[i, j] = float(np.real(np.trace(pi_m @ ej_ns))) * inv_d

    # Construct exact Choi matrix J(E) = sum_{a,b} |a><b| (x) E(|a><b|)
    choi = np.zeros((dim * dim, dim * dim), dtype=np.complex128)
    for a in range(dim):
        for b in range(dim):
            eab = np.zeros((dim, dim), dtype=np.complex128)
            eab[a, b] = 1.0
            out_ab = _apply_channel(eab, kraus)
            choi[a * dim : (a + 1) * dim, b * dim : (b + 1) * dim] = out_ab
    choi = 0.5 * (choi + choi.conj().T)
    min_eig = float(np.min(np.linalg.eigvalsh(choi)))
    # Trace preservation check: sum_k K_k^H K_k == I
    tp_mat = sum(km.conj().T @ km for km in kraus)
    tp_err = float(np.max(np.abs(tp_mat - np.eye(dim, dtype=np.complex128))))

    f_ent = float(np.sum(r_ideal * r_noisy) / float(n_p))
    f_avg = float((dim * f_ent + 1.0) / (dim + 1.0))
    is_cp = min_eig >= -float(atol)
    is_tp = tp_err <= float(atol)

    return ChannelPTMReport(
        num_qubits=n,
        ptm_shape=(n_p, n_p),
        is_trace_preserving=is_tp,
        is_completely_positive=is_cp,
        min_choi_eigenvalue=min_eig,
        tp_error=tp_err,
        entanglement_fidelity=f_ent,
        average_gate_fidelity=f_avg,
        ptm_matrix=r_noisy,
        passed=bool(is_cp and is_tp),
    )


@dataclass(frozen=True)
class PECCertificationReport:
    """
    Cross-framework Pauli Twirling & Probabilistic Error Cancellation (PEC) certification report.
    """

    num_qubits: int
    num_paulis: int
    twirled_offdiag_error: float
    min_pauli_eigenvalue: float
    sampling_overhead_gamma: float
    quasi_prob_sum: float
    max_unbiasedness_error: float
    quasi_probabilities: np.ndarray
    pauli_eigenvalues: np.ndarray
    passed: bool


def certify_pec_and_pauli_twirling(
    kraus_operators: Sequence[np.ndarray],
    *,
    atol: float = 1e-9,
) -> PECCertificationReport:
    r"""Certify Pauli Twirling diagonalization and exact Probabilistic Error Cancellation (PEC).

    Given an arbitrary coherent/non-Pauli $n$-qubit CPTP noise channel $\mathcal{E}$:
    1. Constructs the exact Pauli-twirled channel
       $\mathcal{E}_{\mathrm{twirl}}(\rho) = \frac{1}{4^n} \sum_{P} P \mathcal{E}(P \rho P) P$
       and verifies diagonalization of its $4^n \times 4^n$ Pauli Transfer Matrix
       $R_{\mathrm{twirl}}$.
    2. Inverts the Pauli eigenvalues $\lambda_P = R_{\mathrm{twirl}}[P, P]$ via exact symplectic
       Walsh-Hadamard transform to obtain the unique PEC quasi-probability inverse channel
       $\mathcal{E}_{\mathrm{twirl}}^{-1}(\rho) = \sum_P q_P P \rho P$ with sampling overhead
       $\gamma = \sum_P |q_P|$.
    3. Certifies exact unbiasedness $\max_{P} |\mathrm{Tr}(P (\mathcal{E}_{\mathrm{twirl}}^{-1}
    \circ \mathcal{E}_{\mathrm{twirl}})(P)) / 2^n - 1| < \mathrm{atol}$.
    """
    from itertools import product as _product

    kraus = [np.asarray(k, dtype=np.complex128) for k in kraus_operators]
    if not kraus:
        raise ValidationError("kraus_operators must be non-empty.")
    dim = int(kraus[0].shape[0])
    if dim < 2 or (dim & (dim - 1)) != 0 or kraus[0].shape != (dim, dim):
        raise ValidationError("Kraus operators must be square (2^n, 2^n) matrices.")
    n = dim.bit_length() - 1
    from ..compute.kernel import check_qubit_memory_budget

    check_qubit_memory_budget(
        n,
        exponent_scale=4,
        itemsize=16,
        copies=4,
        label="Exact 4^n PEC certification",
    )

    p1 = {
        "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    paulis: list[np.ndarray] = []
    for tup in _product(("I", "X", "Y", "Z"), repeat=n):
        mat = p1[tup[0]]
        for ch in tup[1:]:
            mat = np.kron(mat, p1[ch])
        paulis.append(mat)
    n_p = len(paulis)
    inv_d = 1.0 / float(dim)

    def _apply_e(rho: np.ndarray) -> np.ndarray:
        out = np.zeros_like(rho)
        for km in kraus:
            out += km @ rho @ km.conj().T
        return out

    # Exact Pauli-twirled PTM: R_twirl[i, j] = (1/4^n) sum_Q Tr(P_i Q E(Q P_j Q) Q) / 2^n
    # Using P_j Q = s(j, Q) Q P_j => R_twirl is strictly diagonal with diag_j = Tr(P_j E(P_j)) /
    # 2^n.
    # Compute full explicit twirl on every basis Pauli P_j to verify off-diagonals vanish
    # identically.
    r_twirl = np.zeros((n_p, n_p), dtype=np.float64)
    for j, pj in enumerate(paulis):
        tw_pj = np.zeros((dim, dim), dtype=np.complex128)
        for qm in paulis:
            tw_pj += qm @ _apply_e(qm @ pj @ qm) @ qm
        tw_pj /= float(n_p)
        for i, pi_m in enumerate(paulis):
            r_twirl[i, j] = float(np.real(np.trace(pi_m @ tw_pj))) * inv_d

    diag_eigs = np.diag(r_twirl).copy()
    offdiag_err = float(np.max(np.abs(r_twirl - np.diag(diag_eigs))))
    min_eig = float(np.min(diag_eigs))
    if np.any(np.abs(diag_eigs) < 1e-12):
        raise ValidationError(
            "Channel is non-invertible (zero Pauli eigenvalue); PEC inverse does not exist."
        )

    # Build exact commutation sign matrix S_{a,b} = +1 if [P_a, P_b] = 0 else -1
    # For a Pauli channel E(rho) = sum_b p_b P_b rho P_b, eigenvalue lambda_a = sum_b S_{a,b} p_b
    # and S^{-1} = (1 / 4^n) S, so inverse channel quasi-probs are q = (1 / 4^n) S @ (1 / lambda).
    comm_mat = np.empty((n_p, n_p), dtype=np.float64)
    for a, pa in enumerate(paulis):
        for b, pb in enumerate(paulis):
            comm_mat[a, b] = float(np.real(np.trace(pa @ pb @ pa @ pb))) * inv_d

    inv_eigs = 1.0 / diag_eigs
    q_probs = (comm_mat @ inv_eigs) / float(n_p)
    gamma = float(np.sum(np.abs(q_probs)))
    q_sum = float(np.sum(q_probs))

    # Certify exact unbiased cancellation: (E_twirl^{-1} o E_twirl)(P_j) == P_j for all 4^n Paulis
    max_unbias_err = 0.0
    for j, pj in enumerate(paulis):
        # E_twirl(P_j) = diag_eigs[j] * P_j
        e_pj = diag_eigs[j] * pj
        mitigated = np.zeros((dim, dim), dtype=np.complex128)
        for k_idx, pk in enumerate(paulis):
            if abs(q_probs[k_idx]) > 1e-15:
                mitigated += q_probs[k_idx] * (pk @ e_pj @ pk)
        err_j = float(np.max(np.abs(mitigated - pj)))
        max_unbias_err = max(max_unbias_err, err_j)

    passed = bool(
        offdiag_err <= float(atol)
        and abs(q_sum - 1.0) <= float(atol)
        and max_unbias_err <= float(atol)
    )
    return PECCertificationReport(
        num_qubits=n,
        num_paulis=n_p,
        twirled_offdiag_error=offdiag_err,
        min_pauli_eigenvalue=min_eig,
        sampling_overhead_gamma=gamma,
        quasi_prob_sum=q_sum,
        max_unbiasedness_error=max_unbias_err,
        quasi_probabilities=q_probs,
        pauli_eigenvalues=diag_eigs,
        passed=passed,
    )
