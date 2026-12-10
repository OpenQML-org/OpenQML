"""Cross-framework parameterized circuit and hybrid differentiable bridge."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from .._math import as_ir_circuit
from ..autodiff.adjoint import AdjointPlan, adjoint_vjp
from ..errors import ConversionError, MissingDependencyError, ValidationError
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


@lru_cache(maxsize=1)
def _get_hybrid_bridge_fallback_fn():
    import torch

    class _HybridBridgeFallbackFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, params_tensor, bridge, method: str):
            ctx.bridge = bridge
            ctx.method = method
            ctx.was_1d = params_tensor.ndim == 1
            ctx.input_dtype = params_tensor.dtype
            ctx.input_device = params_tensor.device
            np_params = params_tensor.detach().cpu().to(torch.float64).numpy()
            ctx.np_params = np_params
            columns, batch_size, is_scalar = bridge._prepare_batch(np_params)
            val = bridge._forward_columns(columns, batch_size)
            if bridge._multi_observable:
                out_val = val[0] if is_scalar else val
            else:
                out_val = np.asarray(val[0, 0], dtype=np.float64) if is_scalar else val[:, 0]
            return torch.as_tensor(out_val, dtype=params_tensor.dtype, device=params_tensor.device)

        @staticmethod
        def backward(ctx, grad_output):
            columns, batch_size, is_scalar = ctx.bridge._prepare_batch(ctx.np_params)
            go_np = grad_output.detach().cpu().to(torch.float64).numpy()
            if ctx.bridge._multi_observable:
                cot = go_np[None, :] if is_scalar else go_np
            else:
                cot = np.asarray(go_np, dtype=np.float64).reshape(batch_size, 1)
            grad_in_np = ctx.bridge._vjp_columns(columns, cot, batch_size, ctx.method)
            if is_scalar:
                grad_in_np = grad_in_np[0]
            grad_tensor = torch.as_tensor(
                grad_in_np, dtype=ctx.input_dtype, device=ctx.input_device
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
        max_bond_dimension: int = 32,
    ) -> None:
        if backend not in {"dense", "mps"}:
            raise ValidationError(f"backend must be 'dense' or 'mps'; got {backend!r}.")
        integer(max_bond_dimension, "max_bond_dimension", 1)
        self.backend = str(backend)
        self.max_bond_dimension = int(max_bond_dimension)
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

        self._mps_backend = None
        self._adjoint_plan: AdjointPlan | None = None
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
        seed: int = 42,
        atol: float = 1e-6,
        min_cosine_similarity: float = 0.999,
        parameters_a: Sequence[str] | None = None,
        parameters_b: Sequence[str] | None = None,
        method: str = "adjoint",
        backend: str = "dense",
        max_bond_dimension: int = 32,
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
        num_params = self.num_parameters
        names = self.free_parameters

        if isinstance(param_values, Mapping):
            if set(param_values) != set(names):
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
                name: np.array(np.broadcast_to(val, (batch_size,)), dtype=np.float64, copy=True)
                for name, val in arrays.items()
            }
            return columns, batch_size, is_scalar

        if isinstance(param_values, (str, bytes, bool)):
            raise ValidationError("param_values must be a 1D/2D real array or parameter mapping.")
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
            columns = {name: np.array([arr[i]], dtype=np.float64) for i, name in enumerate(names)}
            return columns, 1, True
        if arr.ndim == 2:
            if arr.shape[1] != num_params:
                raise ValidationError(f"Expected shape (batch, {num_params}); got {arr.shape}.")
            if arr.shape[0] == 0:
                raise ValidationError("Batch size must be at least 1.")
            columns = {
                name: np.array(arr[:, i], dtype=np.float64, copy=True)
                for i, name in enumerate(names)
            }
            return columns, arr.shape[0], False
        raise ValidationError(
            f"param_values must be 1D (num_params,) or 2D (batch, num_params); got ndim={arr.ndim}."
        )

    def _forward_columns(self, columns: dict[str, np.ndarray], batch_size: int) -> np.ndarray:
        n_obs = len(self.observables)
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
        if self.num_parameters == 0:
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

    def _finite_diff_columns(self, columns: dict[str, np.ndarray], batch_size: int) -> np.ndarray:
        num_params = self.num_parameters
        n_obs = len(self.observables)
        grad = np.zeros((batch_size, n_obs, num_params), dtype=np.float64)
        if num_params == 0:
            return grad
        eps = self.fd_eps
        inv_2eps = 0.5 / eps
        for j, name in enumerate(self.free_parameters):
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
        if self.num_parameters == 0:
            return np.zeros((batch_size, 0), dtype=np.float64)
        cot = np.asarray(cotangents, dtype=np.float64).reshape(batch_size, len(self.observables))
        if method == "finite_diff":
            jac = self._gradient_columns(columns, batch_size, "finite_diff")
            return np.einsum("bm,bmp->bp", cot, jac)
        if self._mps_backend is not None:
            from ..sim._mps import mps_adjoint_vjp

            grads = np.empty((batch_size, self.num_parameters), dtype=np.float64)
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
        n_obs = len(self.observables)
        if self.num_parameters == 0:
            return np.zeros((batch_size, n_obs, 0), dtype=np.float64)
        if method == "finite_diff":
            return self._finite_diff_columns(columns, batch_size)
        jac = np.empty((batch_size, n_obs, self.num_parameters), dtype=np.float64)
        for m in range(n_obs):
            cot = np.zeros((batch_size, n_obs), dtype=np.float64)
            cot[:, m] = 1.0
            jac[:, m, :] = self._vjp_columns(columns, cot, batch_size, method)
        return jac

    def _value_and_grad_array(
        self, arr: np.ndarray, *, method: str = "adjoint"
    ) -> tuple[np.ndarray, np.ndarray]:
        columns, batch_size, is_scalar = self._prepare_batch(arr)
        val = self._forward_columns(columns, batch_size)
        grad = self._gradient_columns(columns, batch_size, method)
        if self._multi_observable:
            if is_scalar:
                return val[0], grad[0]
            return val, grad
        if is_scalar:
            return np.asarray(val[0, 0], dtype=np.float64), grad[0, 0]
        return val[:, 0], grad[:, 0, :]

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
        vals = self._forward_columns(columns, batch_size)
        grad = self._gradient_columns(columns, batch_size, method)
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
                return _get_hybrid_bridge_fallback_fn().apply(inp, bridge, method)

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
        seed: int = 42,
        method: str = "adjoint",
        rank_tol: float = 1e-6,
    ) -> dict[str, Any]:
        """Diagnose gradient variance & Fubini-Study effective rank on any imported
        cross-framework circuit.
        """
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

        n_obs = len(bridge.observables)
        is_multi = bridge._multi_observable

        @jax.custom_vjp
        def _jax_fn(params):
            arr = jnp.asarray(params)
            out_dtype = jnp.result_type(arr, jnp.float32)
            arr = arr.astype(out_dtype)
            is_1d = arr.ndim == 1
            if is_multi:
                shape = (n_obs,) if is_1d else (arr.shape[0], n_obs)
            else:
                shape = () if is_1d else (arr.shape[0],)
            out_shape = jax.ShapeDtypeStruct(shape, out_dtype)
            np_out_dtype = np.dtype(out_dtype)

            def _cb(p_np):
                v = bridge.forward(np.asarray(p_np, dtype=np.float64))
                return np.asarray(v, dtype=np_out_dtype)

            return jax.pure_callback(_cb, out_shape, arr)

        def _fwd(params):
            arr = jnp.asarray(params)
            out_dtype = jnp.result_type(arr, jnp.float32)
            arr = arr.astype(out_dtype)
            val = _jax_fn(arr)
            return val, arr

        def _bwd(res, g_out):
            arr = res
            out_dtype = arr.dtype
            g_arr = jnp.asarray(g_out, dtype=out_dtype)
            out_shape = jax.ShapeDtypeStruct(arr.shape, out_dtype)
            np_out_dtype = np.dtype(out_dtype)

            def _grad_cb(p_np, go_np):
                p_val = np.asarray(p_np, dtype=np.float64)
                columns, batch_size, is_scalar = bridge._prepare_batch(p_val)
                go = np.asarray(go_np, dtype=np.float64)
                if is_multi:
                    cot = go[None, :] if is_scalar else go
                else:
                    cot = go.reshape(batch_size, 1)
                vjp_val = bridge._vjp_columns(columns, cot, batch_size, method)
                if is_scalar:
                    vjp_val = vjp_val[0]
                return np.asarray(vjp_val, dtype=np_out_dtype)

            return (jax.pure_callback(_grad_cb, out_shape, arr, g_arr),)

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
        seed: int = 0,
        num_medians: int = 5,
    ) -> dict[str, Any]:
        """Estimate many Pauli observables simultaneously via Randomized Pauli Classical Shadows.

        Implements Huang-Kueng-Preskill (Nature Physics 16, 1050, 2020) single-qubit
        random Clifford (X/Y/Z) measurement snapshots with Median-of-Means concentration
        on ANY circuit imported from Qiskit, PennyLane, Cirq, OpenQASM 2.0/3.0, or OpenQML.
        """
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
        seed: int = 0,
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
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run Clifford Data Regression (CDR — Czarnik et al., Quantum 2021) on any imported
        circuit.

        Generates near-Clifford training circuits by snapping rotation angles to Clifford
        multiples of pi/2 while preserving the exact entangling topology of the imported
        Qiskit/PennyLane/Cirq/OpenQASM 3.0/OpenQML circuit, fits the optimal affine error
        mitigation map E_ideal ~= a * E_noisy + b, and mitigates the target expectation.
        """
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
        seed: int = 0,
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
        from ..sim.dense import statevector as _dense_sv

        n_q = int(self.circuit.num_qubits)
        if n_q > 6:
            raise ValidationError(
                f"Exact 4^n Pauli magic computation supports up to 6 qubits; got {n_q}."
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

        def _probs(th_vec):
            bind = {name: float(v) for name, v in zip(self.free_parameters, th_vec, strict=False)}
            sv = np.asarray(_dense_sv(self.circuit.bind(bind)), dtype=np.complex128).reshape(-1)
            return sv.real * sv.real + sv.imag * sv.imag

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

        q_pos = q_evals[q_evals > float(rank_tol)]
        c_evals = np.linalg.eigvalsh(cfim)
        c_pos = c_evals[c_evals > float(rank_tol)]
        q_crb = float(np.sum(1.0 / q_pos)) if q_pos.size > 0 else float("inf")
        c_crb = float(np.sum(1.0 / c_pos)) if c_pos.size > 0 else float("inf")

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
        seed: int | None = 42,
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
    ) -> dict[str, Any]:
        r"""Cut circuits using the quasiprobability expansion of inter-partition gates.

                Splits an imported :math:`n`-qubit circuit (from Qiskit, PennyLane, Cirq,
                OpenQASM 3.0, or native OpenQML) into two independent subcircuits on
                disjoint partitions :math:`A` (:math:`n_A` qubits) and :math:`B`
                (:math:`n_B` qubits) by cutting every cross-partition ``CZ`` or ``CX``
                gate via its exact 6-channel local quasiprobability decomposition
                (:math:`\gamma = 3` per cut):

                .. math::
                    \mathcal{U}_{\mathrm{CZ}}(
        ho) = \sum_{k=1}^{6} c_k \,
                    (\mathcal{E}_{A,k} \otimes \mathcal{E}_{B,k})(
        ho), \qquad
                    \sum_{k=1}^{6} |c_k| = 3.

                Executes the :math:`n_A`-qubit and :math:`n_B`-qubit subcircuits
                completely independently and reconstructs the exact global expectation
                :math:`\langle O_A \otimes O_B
        angle` to machine precision.
        """
        from itertools import product as _it_product

        from ..ir.observables import _pauli_sites, _pauli_terms
        from ..sim.dense import _numpy_gate_matrix

        columns, batch_size, is_scalar = self._prepare_batch(param_values)
        if not is_scalar or batch_size != 1:
            raise ValidationError("cut_and_evaluate requires a single parameter point.")
        if self._multi_observable:
            raise ValidationError("cut_and_evaluate currently requires a single observable.")
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("cut_and_evaluate requires a pure unitary circuit.")

        n_q = self.circuit.num_qubits
        part_a = tuple(sorted(set(int(q) for q in partition_a)))
        if not part_a or len(part_a) >= n_q or any(q < 0 or q >= n_q for q in part_a):
            raise ValidationError(f"partition_a must be a non-empty proper subset of range({n_q}).")
        part_a_set = set(part_a)
        part_b = tuple(q for q in range(n_q) if q not in part_a_set)
        map_a = {q: i for i, q in enumerate(part_a)}
        map_b = {q: i for i, q in enumerate(part_b)}

        bind = {name: float(columns[name][0]) for name in self.free_parameters}
        bound = self.circuit.bind(bind)

        expanded_ops = []
        cut_positions: list[int] = []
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
                    cut_positions.append(len(expanded_ops))
                    expanded_ops.append(("cut_cz", (q0, q1)))
                    expanded_ops.append(("h_single", q1))
                else:
                    cut_positions.append(len(expanded_ops))
                    expanded_ops.append(("cut_cz", (q0, q1)))

        num_cuts = len(cut_positions)
        if num_cuts > 4:
            raise ValidationError(
                f"cut_and_evaluate caps exact enumeration at 4 cuts (got {num_cuts})."
            )

        obs = self.observables[0]
        terms = list(_pauli_terms(obs))
        pauli_mats = {
            "I": np.eye(2, dtype=np.complex128),
            "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
            "Y": np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
            "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        }

        def _local_pauli_op(n_sub: int, local_sites: list[tuple[int, str]]) -> np.ndarray:
            site_map = dict(local_sites)
            op_m = np.array([[1.0]], dtype=np.complex128)
            for q in range(n_sub):
                op_m = np.kron(op_m, pauli_mats[site_map.get(q, "I")])
            return op_m

        term_ops: list[tuple[float, np.ndarray, np.ndarray]] = []
        for t in terms:
            coeff = float(np.real(getattr(t, "coefficient", getattr(t, "coeff", 1.0))))
            sites = _pauli_sites(t)
            sites_a = [(map_a[q], ch) for q, ch in sites if q in part_a_set]
            sites_b = [(map_b[q], ch) for q, ch in sites if q not in part_a_set]
            term_ops.append(
                (
                    coeff,
                    _local_pauli_op(len(part_a), sites_a),
                    _local_pauli_op(len(part_b), sites_b),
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
            for kind, payload in expanded_ops:
                if kind == "local":
                    if payload.qubits[0] in part_map:
                        vals = [float(p.evaluate({})) for p in payload.params]
                        mat = _numpy_gate_matrix(payload.name, vals, payload.matrix)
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

        reconstructed = 0.0
        n_pairs = 0
        for combo in _it_product(range(6), repeat=num_cuts):
            w_combo = 1.0
            for ch_k in combo:
                w_combo *= cz_channels[ch_k][0]
            rho_a = _run_partition(map_a, len(part_a), True, combo)
            rho_b = _run_partition(map_b, len(part_b), False, combo)
            n_pairs += 1
            term_sum = 0.0
            for coeff, oa, ob in term_ops:
                ea = float(np.real(np.trace(oa @ rho_a)))
                eb = float(np.real(np.trace(ob @ rho_b)))
                term_sum += coeff * ea * eb
            reconstructed += w_combo * term_sum

        exact_val = float(np.real(expectation(bound, obs, {})))
        return {
            "reconstructed_value": float(reconstructed),
            "exact_value": exact_val,
            "abs_error": float(abs(reconstructed - exact_val)),
            "num_cuts": num_cuts,
            "sampling_overhead_gamma": float(3.0**num_cuts),
            "num_subcircuit_pairs": n_pairs,
            "partition_a": part_a,
            "partition_b": part_b,
        }

    def transpile_for_target(
        self,
        target: str = "ibm_heron",
        *,
        audit_params: Sequence[float] | np.ndarray | Mapping[str, Any] | None = None,
        atol: float = 1e-10,
    ) -> dict[str, Any]:
        """Compile any imported cross-framework circuit into hardware-native gate sets.

        Supports symbolic parameterized circuits from Qiskit, PennyLane, Cirq,
        OpenQASM 2.0/3.0, or OpenQML, decomposing all standard 1Q/2Q gates into
        exact hardware-native bases while preserving symbolic parameter expressions:

        - ``"ibm_heron"``: ``{"rz", "sx", "x", "cz"}``
        - ``"google_sycamore"``: ``{"rx", "ry", "rz", "cz"}``
        - ``"ionq_aria"``: ``{"rx", "ry", "rz", "cx"}``
        """
        from ..ir.core import Circuit
        from .conversion import convert as _convert_circuit

        target_norm = str(target).lower().strip()
        basis_map = {
            "ibm_heron": ("rz", "sx", "x", "cz"),
            "google_sycamore": ("rx", "ry", "rz", "cz"),
            "ionq_aria": ("rx", "ry", "rz", "cx"),
        }
        if target_norm not in basis_map:
            raise ValidationError(f"Unknown target {target!r}; expected one of {tuple(basis_map)}.")
        if self.circuit.has_effects or self.circuit.has_runtime_control:
            raise ValidationError("transpile_for_target requires a pure unitary circuit.")

        half_pi = 0.5 * math.pi
        pi_val = math.pi

        def _emit_h(circ: Circuit, q: int) -> Circuit:
            if target_norm == "ibm_heron":
                return circ.rz(half_pi, q).sx(q).rz(half_pi, q)
            return circ.rz(pi_val, q).ry(half_pi, q)

        def _emit_cx(circ: Circuit, c_q: int, t_q: int) -> Circuit:
            if target_norm == "ionq_aria":
                return circ.cx(c_q, t_q)
            circ = _emit_h(circ, t_q)
            circ = circ.cz(c_q, t_q)
            return _emit_h(circ, t_q)

        def _emit_cz(circ: Circuit, c_q: int, t_q: int) -> Circuit:
            if target_norm in ("ibm_heron", "google_sycamore"):
                return circ.cz(c_q, t_q)
            circ = _emit_h(circ, t_q)
            circ = circ.cx(c_q, t_q)
            return _emit_h(circ, t_q)

        out = Circuit(self.circuit.num_qubits)
        for op in self.circuit.operations:
            name = op.name.lower()
            qs = op.qubits
            ps = op.params

            if name == "i":
                continue
            elif name == "rz":
                out = out.rz(ps[0], qs[0])
            elif name == "rx":
                if target_norm == "ibm_heron":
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
                if target_norm == "ibm_heron":
                    out = out.sx(qs[0]).rz(ps[0] + pi_val, qs[0]).sx(qs[0]).rz(pi_val, qs[0])
                else:
                    out = out.ry(ps[0], qs[0])
            elif name == "sx":
                if target_norm == "ibm_heron":
                    out = out.sx(qs[0])
                else:
                    out = out.rx(half_pi, qs[0])
            elif name == "x":
                if target_norm == "ibm_heron":
                    out = out.x(qs[0])
                else:
                    out = out.rx(pi_val, qs[0])
            elif name == "y":
                if target_norm == "ibm_heron":
                    out = out.x(qs[0]).rz(pi_val, qs[0])
                else:
                    out = out.ry(pi_val, qs[0])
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
                    f"Gate {op.name!r} is not supported by transpile_for_target({target_norm!r})."
                )

        native_set = set(basis_map[target_norm])
        used_gates = tuple(sorted({op.name.lower() for op in out.operations}))
        assert set(used_gates).issubset(native_set)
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
            "target": target_norm,
            "native_gate_set": basis_map[target_norm],
            "used_gates": used_gates,
            "original_gate_count": len(self.circuit.operations),
            "transpiled_gate_count": len(out.operations),
            "two_qubit_gate_count": int(two_q_count),
            "transpiled_circuit": out,
            "transpiled_bridge": transpiled_bridge,
            "qasm3": str(_convert_circuit(out, target="openqasm3")),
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
                if name == "i":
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

        opt_bridge = UniversalHybridBridge(
            opt_circ,
            self.observables if self._multi_observable else self.observable,
            parameters=self.free_parameters if self.free_parameters else None,
            backend=self.backend,
            max_bond_dimension=self.max_bond_dimension,
        )

        audit_err = None
        audit_ok = None
        if audit_params is not None:
            v0 = np.asarray(self.forward(audit_params), dtype=np.float64)
            v1 = np.asarray(opt_bridge.forward(audit_params), dtype=np.float64)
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
        theta = np.asarray(
            param_values.detach().float().cpu().numpy()
            if hasattr(param_values, "detach")
            else param_values,
            dtype=np.float64,
        ).reshape(-1)
        n_p = len(self.free_parameters)
        if theta.size != n_p:
            raise ValidationError(f"Expected {n_p} parameters, got {theta.size}.")
        if n_p == 0:
            shape = (len(self.observables), 0, 0) if self._multi_observable else (0, 0)
            return np.empty(shape, dtype=np.float64)

        # Central difference of exact analytic gradient: handles arbitrary composite expressions
        # (e.g. ry(a + b), shared parameters) with O(eps^2) accuracy and only 2*P gradient calls.
        if eps <= 0.0:
            raise ValidationError("eps must be positive.")
        cols = []
        for j in range(n_p):
            t_p = theta.copy()
            t_m = theta.copy()
            t_p[j] += eps
            t_m[j] -= eps
            g_p = np.asarray(self.gradient(t_p), dtype=np.float64)
            g_m = np.asarray(self.gradient(t_m), dtype=np.float64)
            cols.append((g_p - g_m) / (2.0 * eps))
        if self._multi_observable:
            # cols[j] has shape (M, P) -> stack along last axis -> (M, P, P)
            hess = np.stack(cols, axis=-1)
            hess = 0.5 * (hess + np.swapaxes(hess, -1, -2))
        else:
            hess = np.stack(cols, axis=-1)
            hess = 0.5 * (hess + hess.T)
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
        arr = np.asarray(
            param_batch.detach().float().cpu().numpy()
            if hasattr(param_batch, "detach")
            else param_batch,
            dtype=np.float64,
        )
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValidationError(f"param_batch must be 2D (B, P), got shape {arr.shape}.")
        if arr.shape[1] != len(self.free_parameters):
            raise ValidationError(
                f"Expected {len(self.free_parameters)} parameters per row, got {arr.shape[1]}."
            )
        batch_size = int(arr.shape[0])
        if batch_size == 0:
            val_shape = (0, len(self.observables)) if self._multi_observable else (0,)
            grad_shape = (
                (0, len(self.observables), len(self.free_parameters))
                if self._multi_observable
                else (0, len(self.free_parameters))
            )
            return np.empty(val_shape, dtype=np.float64), np.empty(grad_shape, dtype=np.float64)

        vals_list = []
        grads_list = []
        for idx in range(batch_size):
            row = arr[idx]
            vals_list.append(self.forward(row))
            grads_list.append(self.gradient(row))
        return np.asarray(vals_list, dtype=np.float64), np.asarray(grads_list, dtype=np.float64)


def audit_conversion(
    source_a: Circuit | str | Any,
    source_b: Circuit | str | Any,
    observable: Any = None,
    *,
    num_samples: int = 8,
    seed: int = 42,
    atol: float = 1e-6,
    min_cosine_similarity: float = 0.999,
    parameters_a: Sequence[str] | None = None,
    parameters_b: Sequence[str] | None = None,
    method: str = "adjoint",
    backend: str = "dense",
    max_bond_dimension: int = 32,
) -> BridgeAuditReport:
    """Audit forward expectation and gradient consistency across two circuit representations."""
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
