"""Unified Cross-Framework Differentiable QNode (Qiskit/PennyLane/Cirq/OpenQASM3/IR ->
NumPy/PyTorch/JAX).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any, Literal

import numpy as np

from .._math import as_ir_circuit as _ingest_circuit
from ..compute.kernel import get_compute_kernel
from ..errors import ConversionError, ResourceError, ValidationError
from ..ir.core import Circuit
from ..ir.observables import Hamiltonian, PauliString, SparseHamiltonian, SparsePauliString
from ..sim.dense import expectations
from ..sim.error_mitigation import MitigationExecutor, mitigate_cdr, mitigate_zne
from ..sim.pauli_prop import PauliPropagationPlan
from .adjoint import AdjointPlan

_Observable = PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian | str


def _as_real_numpy(value: Any, name: str = "theta") -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValidationError(f"{name} must contain real numeric values, got dtype {raw.dtype}.")
    return np.asarray(raw, dtype=np.float64)


@lru_cache(maxsize=1)
def _get_torch_qnode_function():
    import torch

    class _CrossFrameworkQNodeFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, th_t: torch.Tensor, qnode: CrossFrameworkQNode) -> torch.Tensor:
            th_np = th_t.detach().to(device="cpu", dtype=torch.float64).numpy()
            out_np = qnode._eval_numpy(th_np)
            ctx.qnode = qnode
            ctx.th_np = th_np
            ctx.th_shape = th_t.shape
            ctx.th_dtype = th_t.dtype
            ctx.th_device = th_t.device
            return torch.as_tensor(out_np, dtype=th_t.dtype, device=th_t.device)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            cot_np = grad_out.detach().to(device="cpu", dtype=torch.float64).numpy()
            g_np = ctx.qnode.vjp(ctx.th_np, cot_np).reshape(ctx.th_shape)
            return torch.as_tensor(g_np, dtype=ctx.th_dtype, device=ctx.th_device), None

    return _CrossFrameworkQNodeFn


class CrossFrameworkQNode:
    """Wrap any parameterized circuit (IR, Qiskit, PennyLane, Cirq, OpenQASM 3) as a
    differentiable layer.

    Exposes unified forward & VJP differentiation across:
    - NumPy: ``qnode(theta)``, ``qnode.vjp(theta, cotangent)``, ``qnode.jacobian(theta)``
    - PyTorch: ``qnode.torch_apply(theta)`` and ``qnode.as_torch_module()``
    - JAX: ``qnode.as_jax_fn()`` (compatible with ``jax.grad`` and ``jax.value_and_grad``)

    Supports exact statevector adjoints, reversible Pauli differentiation and
    parameter shifts, including with ZNE/CDR-mitigated executors. CPU callback
    paths round-trip the caller's dtype and device.
    """

    def __init__(
        self,
        circuit: Any,
        observables: _Observable | Sequence[_Observable],
        *,
        param_names: Sequence[str] | None = None,
        backend: Literal["statevector", "pauli_prop"] = "statevector",
        diff_method: Literal["auto", "adjoint", "parameter_shift", "pauli_rewind"] = "auto",
        mitigation: Literal["none", "zne", "cdr"] = "none",
        executor: MitigationExecutor | None = None,
        mitigation_kwargs: dict[str, Any] | None = None,
        backend_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.circuit = _ingest_circuit(circuit)
        if isinstance(observables, _Observable):
            raw_obs = (observables,)
        else:
            raw_obs = tuple(observables)
        if not raw_obs:
            raise ValidationError("observables must be non-empty.")
        self.observables = tuple(PauliString(o) if isinstance(o, str) else o for o in raw_obs)

        circ_params = tuple(self.circuit.parameters)
        self.param_names = tuple(
            str(p) for p in (circ_params if param_names is None else param_names)
        )
        if backend not in {"statevector", "pauli_prop"}:
            raise ValidationError(
                f"Unsupported backend {backend!r}. Expected 'statevector' or 'pauli_prop'."
            )
        if mitigation not in {"none", "zne", "cdr"}:
            raise ValidationError(
                f"Unsupported mitigation {mitigation!r}. Expected 'none', 'zne', or 'cdr'."
            )
        if diff_method not in {"auto", "adjoint", "parameter_shift", "pauli_rewind"}:
            raise ValidationError(f"Unsupported diff_method {diff_method!r}.")
        self.backend = backend
        self.mitigation = mitigation
        self.executor = executor
        self.mitigation_kwargs = {} if mitigation_kwargs is None else dict(mitigation_kwargs)
        self.backend_kwargs = {} if backend_kwargs is None else dict(backend_kwargs)

        if mitigation != "none" and executor is None:
            raise ValidationError("executor is required when mitigation is enabled.")
        has_shots = self.backend_kwargs.get("shots") is not None
        if diff_method == "auto":
            self.diff_method: Literal["adjoint", "parameter_shift", "pauli_rewind"] = (
                "adjoint"
                if (
                    backend == "statevector"
                    and mitigation == "none"
                    and not self.circuit.has_effects
                    and not has_shots
                )
                else "parameter_shift"
            )
        else:
            if diff_method == "adjoint" and (
                backend != "statevector" or mitigation != "none" or has_shots
            ):
                raise ValidationError(
                    "diff_method='adjoint' requires backend='statevector', mitigation='none', "
                    "and no finite shots in backend_kwargs."
                )
            self.diff_method = diff_method

        self._rewind_plan = None
        if self.diff_method == "pauli_rewind":
            from .pauli_rewind import PauliRewindPlan

            options = self.backend_kwargs.copy()
            options.pop("shots", None)
            if (
                backend != "pauli_prop"
                or mitigation != "none"
                or has_shots
                or options.pop("tau", 0) != 0
                or options.pop("w_max", None) is not None
                or options.pop("depolarizing_rate", 0) != 0
            ):
                raise ValidationError(
                    "pauli_rewind requires noiseless, untruncated backend='pauli_prop' execution."
                )
            if set(self.param_names) != set(circ_params):
                raise ValidationError("pauli_rewind needs every circuit parameter in param_names.")
            self._rewind_plan = PauliRewindPlan(
                self.circuit, self.observables, self.param_names, **options
            )

        self._cached_adjoint_plan = None
        self._sparse_plan = None
        if (
            backend == "statevector"
            and mitigation == "none"
            and not self.circuit.has_effects
            and not any(v is not None for v in self.backend_kwargs.values())
            and any(isinstance(o, (SparsePauliString, SparseHamiltonian)) for o in self.observables)
            and len(self.param_names) == len(circ_params)
            and set(self.param_names) == set(circ_params)
        ):
            from ..sim.execution import ExpectationPlan

            try:
                self._sparse_plan = ExpectationPlan(self.circuit, self.observables)
            except (ConversionError, ResourceError):
                # The adaptive route can still admit low-bond circuits.
                pass

    def _native_readout(self, bindings, backend, like, shape):
        if self._sparse_plan is not None:
            plan = self._sparse_plan
            get_compute_kernel().admit(
                plan.working_bytes_per_row * max(1, math.prod(shape)),
                plan.max_memory_mb,
                itemsize=1,
            )
            return plan.evaluate(bindings, backend=backend, like=like, batch_shape=shape)
        return expectations(
            self.circuit, self.observables, bindings, backend=backend, like=like, batch_shape=shape
        )

    def _adjoint_plan(self):
        if self._cached_adjoint_plan is None:
            self._cached_adjoint_plan = AdjointPlan(
                self.circuit,
                self.observables,
                self.param_names,
                max_qubits=self.backend_kwargs.get("max_qubits"),
                max_memory_mb=self.backend_kwargs.get("max_memory_mb", 256),
            )
        return self._cached_adjoint_plan

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @property
    def n_outputs(self) -> int:
        return len(self.observables)

    def _binding(self, theta: np.ndarray) -> dict[str, float]:
        arr = _as_real_numpy(theta, "theta").reshape(-1)
        if arr.shape[0] != self.n_params:
            raise ValidationError(f"Expected {self.n_params} parameters, got {arr.shape[0]}.")
        return {name: float(val) for name, val in zip(self.param_names, arr, strict=False)}

    def _eval_single(self, theta_1d: np.ndarray) -> np.ndarray:
        mapping = self._binding(theta_1d)
        if self.diff_method == "pauli_rewind":
            return self._rewind_plan.evaluate(mapping)
        bound = self.circuit.bind(mapping) if self.n_params > 0 else self.circuit

        if self.mitigation != "none":
            assert self.executor is not None
            vals = np.empty(self.n_outputs, dtype=np.float64)
            for idx, obs in enumerate(self.observables):
                if self.mitigation == "zne":
                    vals[idx] = mitigate_zne(
                        bound, obs, self.executor, **self.mitigation_kwargs
                    ).value
                else:
                    vals[idx] = mitigate_cdr(
                        bound, obs, self.executor, **self.mitigation_kwargs
                    ).value
            return vals

        if self.backend == "pauli_prop":
            vals = np.empty(self.n_outputs, dtype=np.float64)
            for idx, obs in enumerate(self.observables):
                plan = PauliPropagationPlan(bound, obs, **self.backend_kwargs)
                vals[idx] = plan.run().expectation
            return vals

        if self.backend_kwargs.get("shots") is not None:
            from ..sim.measurement import estimate

            return np.asarray(
                estimate(bound, self.observables, **self.backend_kwargs).values[0],
                dtype=np.float64,
            )

        return np.asarray(
            expectations(bound, self.observables, **self.backend_kwargs),
            dtype=np.float64,
        )

    def _eval_numpy(self, theta: Any) -> np.ndarray:
        arr = _as_real_numpy(theta, "theta")
        if self.n_params == 0:
            if arr.ndim == 0:
                raise ValidationError("Expected 0 parameters, got a 0-D scalar.")
            if arr.shape[-1] != 0:
                raise ValidationError(
                    f"Expected trailing dimension 0 parameters, got shape {arr.shape}."
                )
            single = self._eval_single(np.empty(0, dtype=np.float64))
            return np.broadcast_to(single, arr.shape[:-1] + (self.n_outputs,)).copy()
        if self._sparse_plan is not None:
            if arr.ndim == 0:
                arr = arr.reshape(1)
            if arr.shape[-1] != self.n_params:
                raise ValidationError(f"Expected trailing dimension {self.n_params} parameters.")
            plan = self._sparse_plan
            budget = get_compute_kernel()._prepare_budget(plan.max_memory_mb)
            capacity = budget.max_bytes // plan.working_bytes_per_row
            if not capacity:
                raise ResourceError("A single sparse readout exceeds max_memory_mb.")
            flat = arr.reshape(-1, self.n_params)
            out = np.empty((len(flat), self.n_outputs), dtype=np.float64)
            for start in range(0, len(flat), capacity):
                chunk = flat[start : start + capacity]
                columns = {name: chunk[:, i] for i, name in enumerate(self.param_names)}
                out[start : start + capacity] = plan.evaluate(columns, batch_shape=(len(chunk),))
            return out.reshape(arr.shape[:-1] + (self.n_outputs,))
        if arr.ndim <= 1:
            return self._eval_single(arr)
        if arr.shape[-1] != self.n_params:
            raise ValidationError(
                f"Expected trailing dimension {self.n_params} parameters, got shape {arr.shape}."
            )
        batch_shape = arr.shape[:-1]
        flat = arr.reshape(-1, self.n_params)
        if self._rewind_plan is not None:
            columns = {name: flat[:, i] for i, name in enumerate(self.param_names)}
            out = self._rewind_plan.expectations(columns, batch_size=len(flat))
            return out.reshape(batch_shape + (self.n_outputs,))
        if (
            self.backend == "statevector"
            and self.mitigation == "none"
            and not self.backend_kwargs
            and not self.circuit.has_effects
        ):
            plan = self._adjoint_plan()
            columns = {name: flat[:, i] for i, name in enumerate(self.param_names)}
            out = np.asarray(plan.expectations(columns, batch_size=flat.shape[0]), dtype=np.float64)
            return out.reshape(batch_shape + (self.n_outputs,))
        out = np.empty((flat.shape[0], self.n_outputs), dtype=np.float64)
        for i in range(flat.shape[0]):
            out[i] = self._eval_single(flat[i])
        return out.reshape(batch_shape + (self.n_outputs,))

    def __call__(self, theta: Any) -> Any:
        """Evaluate expectation vector f(theta), auto-dispatching PyTorch tensors and JAX arrays
        natively.
        """
        mod = type(theta).__module__
        if mod == "torch" or mod.startswith("torch."):
            return self.torch_apply(theta)
        if mod == "jax" or mod.startswith("jax.") or mod.startswith("jaxlib"):
            cached = getattr(self, "_cached_jax_fn", None)
            if cached is None:
                cached = self.as_jax_fn()
                self._cached_jax_fn = cached
            return cached(theta)
        return self._eval_numpy(theta)

    def vjp(
        self, theta: Sequence[float] | np.ndarray, cotangent: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """Compute exact vector-Jacobian product d(cotangent . f(theta))/dtheta matching
        theta.shape.
        """
        th_raw = _as_real_numpy(theta, "theta")
        cot_raw = _as_real_numpy(cotangent, "cotangent")
        if th_raw.ndim >= 2:
            if th_raw.shape[-1] != self.n_params:
                raise ValidationError(
                    f"Expected trailing dimension {self.n_params} parameters, got "
                    f"shape {th_raw.shape}."
                )
            batch_shape = th_raw.shape[:-1]
            expected_cot_shape = batch_shape + (self.n_outputs,)
            if cot_raw.shape != expected_cot_shape:
                raise ValidationError(
                    f"Expected cotangent shape {expected_cot_shape}, got {cot_raw.shape}."
                )
            if self.n_params == 0:
                return np.zeros(th_raw.shape, dtype=np.float64)
            flat_th = th_raw.reshape(-1, self.n_params)
            flat_cot = cot_raw.reshape(-1, self.n_outputs)
            if self.diff_method == "adjoint" and len(flat_th):
                columns = {name: flat_th[:, i] for i, name in enumerate(self.param_names)}
                return self._adjoint_plan().vjp(columns, flat_cot).reshape(th_raw.shape)
            if self._rewind_plan is not None:
                columns = {name: flat_th[:, i] for i, name in enumerate(self.param_names)}
                return self._rewind_plan.vjp_batch(
                    columns, flat_cot, batch_size=len(flat_th)
                ).reshape(th_raw.shape)
            grads = np.empty_like(flat_th)
            for i in range(flat_th.shape[0]):
                grads[i] = self.vjp(flat_th[i], flat_cot[i])
            return grads.reshape(th_raw.shape)

        th = th_raw.reshape(-1)
        cot = cot_raw.reshape(-1)
        if cot.shape[0] != self.n_outputs:
            raise ValidationError(
                f"Expected cotangent length {self.n_outputs}, got {cot.shape[0]}."
            )
        if self.n_params == 0:
            if th_raw.ndim == 0:
                raise ValidationError("Expected 0 parameters, got a 0-D scalar.")
            if th_raw.shape[-1] != 0:
                raise ValidationError(
                    f"Expected trailing dimension 0 parameters, got shape {th_raw.shape}."
                )
            return np.zeros(th_raw.shape, dtype=np.float64)

        if self.diff_method == "adjoint":
            mapping = self._binding(th)
            return self._adjoint_plan().vjp(mapping, cot[None, :]).reshape(th_raw.shape)
        if self.diff_method == "pauli_rewind":
            return self._rewind_plan.vjp(self._binding(th), cot).reshape(th_raw.shape)

        # Exact per-gate occurrence parameter-shift VJP (handles shared & scaled expressions!)
        if (
            self.backend == "statevector"
            and self.mitigation == "none"
            and self.backend_kwargs.get("shots") is None
            and not self.backend_kwargs
        ):
            from .gradients import parameter_shift_vjp

            mapping = self._binding(th)
            return np.asarray(
                parameter_shift_vjp(
                    self.circuit,
                    self.observables,
                    mapping,
                    cot[None, :],
                    parameters=self.param_names,
                ),
                dtype=np.float64,
            ).reshape(th_raw.shape)

        from ..ir.core import Operation
        from ..ir.parameters import Expression
        from .gradients import _recipe

        mapping = self._binding(th)
        name_to_idx = {name: i for i, name in enumerate(self.param_names)}
        grad = np.zeros(self.n_params, dtype=np.float64)
        base_bound = self.circuit.bind(mapping)

        def _eval_bound(c_bound: Circuit) -> np.ndarray:
            if self.mitigation != "none":
                assert self.executor is not None
                out = np.empty(self.n_outputs, dtype=np.float64)
                for m_idx, obs in enumerate(self.observables):
                    if self.mitigation == "zne":
                        out[m_idx] = mitigate_zne(
                            c_bound, obs, self.executor, **self.mitigation_kwargs
                        ).value
                    else:
                        out[m_idx] = mitigate_cdr(
                            c_bound, obs, self.executor, **self.mitigation_kwargs
                        ).value
                return out
            if self.backend == "pauli_prop":
                out = np.empty(self.n_outputs, dtype=np.float64)
                for m_idx, obs in enumerate(self.observables):
                    out[m_idx] = (
                        PauliPropagationPlan(c_bound, obs, **self.backend_kwargs).run().expectation
                    )
                return out
            if self.backend_kwargs.get("shots") is not None:
                from ..sim.measurement import estimate

                return np.asarray(
                    estimate(c_bound, self.observables, **self.backend_kwargs).values[0],
                    dtype=np.float64,
                )
            return np.asarray(
                expectations(c_bound, self.observables, **self.backend_kwargs),
                dtype=np.float64,
            )

        loop_blocks: set[tuple[int, ...]] = set()
        for path, op in self.circuit.walk_operations():
            if op.name == "while_loop":
                loop_blocks.add(path + (0,))
            if not op.params:
                continue
            if any(isinstance(pr, Expression) and pr.parameters for pr in op.params) and any(
                path[:i] in loop_blocks for i in range(2, len(path), 2)
            ):
                raise ValidationError(
                    "Parameter shifts inside runtime loops can shift a gate multiple times. "
                    "Use native Torch/JAX differentiation for feedback loops."
                )
            base_vals = tuple(
                float(pr.evaluate(mapping)) if isinstance(pr, Expression) else float(pr)
                for pr in op.params
            )
            for p_pos, param in enumerate(op.params):
                if not isinstance(param, Expression) or not param.parameters:
                    continue
                val0 = base_vals[p_pos]
                recipe, absolute = _recipe(op.name, val0)
                d_gate = 0.0
                for delta, weight in recipe:
                    shifted = tuple(
                        (delta if absolute else val0 + delta) if k == p_pos else base_vals[k]
                        for k in range(len(base_vals))
                    )
                    c_s = base_bound.replace_operation(
                        path,
                        Operation(
                            op.name,
                            op.qubits,
                            shifted,
                            op.clbits,
                            op.matrix,
                            op.kraus,
                            op.condition,
                            op.blocks,
                        ),
                    )
                    d_gate += float(weight) * float(np.dot(cot, _eval_bound(c_s)))
                # Chain rule: exact symbolic derivative of Expression when available
                for pname in param.parameters:
                    if pname not in name_to_idx:
                        continue
                    j = name_to_idx[pname]
                    if hasattr(param, "derivative"):
                        d_expr = float(param.derivative(pname).evaluate(mapping))
                    else:
                        eps = 1e-7
                        mp = dict(mapping)
                        mm = dict(mapping)
                        mp[pname] = mapping[pname] + eps
                        mm[pname] = mapping[pname] - eps
                        d_expr = (float(param.evaluate(mp)) - float(param.evaluate(mm))) / (
                            2.0 * eps
                        )
                    grad[j] += d_gate * d_expr
        return grad.reshape(th_raw.shape)

    def jacobian(self, theta: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return a Jacobian with trailing axes (outputs, parameters)."""
        th = _as_real_numpy(theta)
        if th.ndim == 0:
            th = th.reshape(1)
        if th.shape[-1] != self.n_params:
            raise ValidationError(f"Expected trailing dimension {self.n_params} parameters.")
        batch = th.shape[:-1]
        shape = batch + (self.n_outputs, self.n_params)
        if not th.size:
            return np.zeros(shape)
        if self.diff_method == "adjoint":
            columns = {name: th[..., i].reshape(-1) for i, name in enumerate(self.param_names)}
            return self._adjoint_plan().jacobian(columns).reshape(shape)
        result = np.empty(shape, dtype=np.float64)
        cot = np.zeros(batch + (self.n_outputs,), dtype=np.float64)
        for m in range(self.n_outputs):
            cot[..., m] = 1.0
            result[..., m, :] = self.vjp(th, cot)
            cot[..., m] = 0.0
        return result

    def torch_apply(self, theta):
        "Differentiable PyTorch application preserving dtype, device, and fullgraph compilation."
        import torch

        qnode = self

        if self.n_params == 0:
            if theta.ndim == 0:
                raise ValidationError(
                    "Expected trailing dimension 0 parameters, got a 0-D scalar tensor."
                )
            if theta.shape[-1] != 0:
                raise ValidationError(
                    f"Expected trailing dimension 0 parameters, got shape {tuple(theta.shape)}."
                )
            const = torch.as_tensor(
                self._eval_numpy(np.empty(0, dtype=np.float64)),
                dtype=theta.dtype,
                device=theta.device,
            )
            out_shape = theta.shape[:-1] + (self.n_outputs,)
            return torch.broadcast_to(const, out_shape) + 0.0 * theta.sum()

        if theta.ndim == 0:
            if self.n_params == 1:
                theta = theta.unsqueeze(0)
            else:
                raise ValidationError(
                    f"Expected trailing dimension {self.n_params} parameters, "
                    "got a 0-D scalar tensor."
                )
        elif theta.shape[-1] != self.n_params:
            raise ValidationError(
                f"Expected trailing dimension {self.n_params} parameters, "
                f"got shape {tuple(theta.shape)}."
            )

        if (
            self.backend == "statevector"
            and self.mitigation == "none"
            and not any(v is not None for v in self.backend_kwargs.values())
            and not self.circuit.has_effects
        ):
            out_dtype = theta.dtype
            compute_dtype = (
                torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
            )
            th_c = theta.to(dtype=compute_dtype)
            batch_shape = th_c.shape[:-1]
            bindings = {name: th_c[..., i] for i, name in enumerate(self.param_names)}
            dev_type = (
                th_c.device.type if th_c.device.type in {"cpu", "cuda", "mps", "xpu"} else "cpu"
            )
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                res = self._native_readout(bindings, "torch", th_c, batch_shape)
            return res.to(dtype=out_dtype)

        return _get_torch_qnode_function().apply(theta, qnode)

    def as_torch_module(self, init_params: Sequence[float] | None = None):
        """Return a picklable, trainable torch.nn.Module wrapping this CrossFrameworkQNode."""
        return _reconstruct_cross_framework_torch_module(self, init_params)

    def as_jax_fn(self) -> Callable:
        """Return a JAX function. CPU callback paths support first-order reverse mode."""
        import inspect

        import jax
        import jax.numpy as jnp

        qnode = self

        if (
            self.backend == "statevector"
            and self.mitigation == "none"
            and not any(v is not None for v in self.backend_kwargs.values())
            and not self.circuit.has_effects
        ):

            def _native_jax_fn(theta):
                th = jnp.asarray(theta)
                if self.n_params == 0:
                    if th.ndim == 0:
                        raise ValidationError("Expected 0 parameters, got a 0-D scalar.")
                    if th.shape[-1] != 0:
                        raise ValidationError(
                            f"Expected trailing dimension 0 parameters, got shape {th.shape}."
                        )
                    const = jnp.asarray(qnode(np.zeros(0)), dtype=th.dtype)
                    out_shape = th.shape[:-1] + (qnode.n_outputs,)
                    return jnp.broadcast_to(const, out_shape) + 0.0 * jnp.sum(th)
                if th.ndim == 0:
                    if self.n_params != 1:
                        raise ValidationError(
                            f"Expected {self.n_params} parameters, got a 0-D scalar."
                        )
                    th = th.reshape(1)
                elif th.shape[-1] != self.n_params:
                    raise ValidationError(
                        f"Expected trailing dimension {self.n_params} parameters, got shape "
                        f"{th.shape}."
                    )
                out_dtype = th.dtype
                compute_dtype = (
                    jnp.float32 if out_dtype in (jnp.float16, jnp.bfloat16) else out_dtype
                )
                th_c = th.astype(compute_dtype)
                batch_shape = th_c.shape[:-1]
                bindings = {name: th_c[..., i] for i, name in enumerate(self.param_names)}
                res = self._native_readout(bindings, "jax", th_c, batch_shape)
                return res.astype(out_dtype)

            return _native_jax_fn

        cb_kwargs = (
            {"vmap_method": "sequential"}
            if "vmap_method" in inspect.signature(jax.pure_callback).parameters
            else {}
        )

        @jax.custom_vjp
        def _fn(theta):
            batch_shape = theta.shape[:-1] if theta.ndim else ()
            out_shape = jax.ShapeDtypeStruct(batch_shape + (qnode.n_outputs,), theta.dtype)
            return jax.pure_callback(
                lambda t: qnode._eval_numpy(np.asarray(t, dtype=np.float64)).astype(theta.dtype),
                out_shape,
                theta,
                **cb_kwargs,
            )

        def _fwd(theta):
            return _fn(theta), theta

        def _bwd(theta, cot):
            grad_shape = jax.ShapeDtypeStruct(theta.shape, theta.dtype)
            g = jax.pure_callback(
                lambda t, c: (
                    qnode.vjp(np.asarray(t, dtype=np.float64), np.asarray(c, dtype=np.float64))
                    .reshape(theta.shape)
                    .astype(theta.dtype)
                ),
                grad_shape,
                theta,
                cot,
                **cb_kwargs,
            )
            return (g,)

        _fn.defvjp(_fwd, _bwd)

        def _wrapped(theta):
            return _fn(jnp.asarray(theta))

        return _wrapped


__all__ = ["CrossFrameworkQNode"]


def _resolve_restore_device(torch_mod: Any, device_str: str | None) -> Any:
    if not device_str or device_str == "cpu":
        return None
    try:
        dev = torch_mod.device(device_str)
    except Exception:
        return None
    if dev.type == "cuda" and not torch_mod.cuda.is_available():
        return None
    if dev.type == "mps":
        mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            return None
    return dev


def _reconstruct_cross_framework_torch_module(
    qnode: CrossFrameworkQNode,
    init_params: Sequence[float] | None = None,
    dtype_name: str | None = None,
    device_str: str | None = None,
    requires_grad: bool = True,
    training: bool = True,
):
    import torch
    import torch.nn as nn

    if init_params is None:
        init = np.zeros(qnode.n_params, dtype=np.float64)
    else:
        raw_val = (
            init_params.detach().to(device="cpu", dtype=torch.float64).numpy()
            if isinstance(init_params, torch.Tensor)
            else init_params
        )
        init = _as_real_numpy(raw_val, "init_params")
        if init.shape != (qnode.n_params,):
            raise ValidationError(
                f"Expected init_params with shape ({qnode.n_params},), got shape {init.shape}."
            )
        if not np.all(np.isfinite(init)):
            raise ValidationError("init_params must contain finite real values.")

    target_dtype = getattr(torch, dtype_name, torch.float64) if dtype_name else torch.float64
    target_device = _resolve_restore_device(torch, device_str)

    class _CrossFrameworkTorchModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._qnode = qnode
            self.theta = nn.Parameter(
                torch.tensor(init, dtype=target_dtype, device=target_device),
                requires_grad=bool(requires_grad),
            )

        def forward(self, x: torch.Tensor | None = None) -> torch.Tensor:
            params = self.theta if x is None else (self.theta + x)
            return self._qnode.torch_apply(params)

        def __reduce__(self):
            th_np = self.theta.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
            dt_name = str(self.theta.dtype).replace("torch.", "")
            dev_str = str(self.theta.device)
            return (
                _reconstruct_cross_framework_torch_module,
                (
                    self._qnode,
                    th_np,
                    dt_name,
                    dev_str,
                    bool(self.theta.requires_grad),
                    bool(self.training),
                ),
            )

    mod = _CrossFrameworkTorchModule()
    mod.train(bool(training))
    return mod
