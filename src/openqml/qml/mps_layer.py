"""Large-Scale Low-Entanglement MPS Native Hybrid Quantum Layer.

Bridges OpenQML's Matrix Product State engine (`MPSBackend`) directly into
PyTorch `nn.Module` and NumPy functional execution, enabling end-to-end
differentiable quantum-classical hybrid training at 20-64+ qubits on
low-entanglement circuits where dense 2^n statevector simulation OOMs.

Key properties:
- Bounded-bond-dimension MPS forward evaluation (`max_bond_dimension`,
  `max_discarded_weight`) with exact truncation-weight tracking.
- Exact parameter-shift VJP (for both input features `x` and trainable circuit
  weights `w`) via a module-level cached `torch.autograd.Function` (zero
  per-call dynamic class allocation).
- Built-in entanglement entropy diagnostics (`entanglement_report`) and
  nearest-neighbor brick-wall circuit builder (`build_mps_brickwall_circuit`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from ..errors import MissingDependencyError, ValidationError
from ..ir.core import Circuit
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Parameter
from ..sim._mps import (
    MPSBackend,
    MPSEntanglementReport,
    mps_adjoint_vjp,
    mps_entanglement_report,
    mps_fubini_study_metric,
)
from .init_strategies import gaussian_small_angle_init, identity_block_init


def _validate_positive_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValidationError(f"{name} must be a positive integer.")
    ival = int(val)
    if ival < 1:
        raise ValidationError(f"{name} must be >= 1.")
    return ival


def build_mps_brickwall_circuit(
    num_qubits: int,
    depth: int,
    input_dim: int,
    *,
    entangler: str = "rzz",
) -> tuple[Circuit, tuple[str, ...], tuple[str, ...]]:
    """Build a 1D nearest-neighbor brick-wall circuit tailored for MPS execution.

    Every entangling gate acts strictly on adjacent wires (q, q+1), keeping the
    entanglement bond dimension bounded as O(2^depth) rather than O(2^n) and
    making MPS contraction scale linearly in `num_qubits`.
    """
    n_q = _validate_positive_int(num_qubits, "num_qubits")
    d = _validate_positive_int(depth, "depth")
    n_in = _validate_positive_int(input_dim, "input_dim")
    if entangler not in {"rzz", "cz", "cx"}:
        raise ValidationError(f"Unsupported entangler {entangler!r}; choose 'rzz', 'cz', or 'cx'.")

    x_params = tuple(Parameter(f"x_{i}") for i in range(n_in))
    input_names = tuple(p.name for p in x_params)
    weight_names: list[str] = []

    c = Circuit(n_q)
    for q in range(n_q):
        c = c.ry(x_params[q % n_in], q)
    for layer in range(d):
        for q in range(n_q):
            wy = Parameter(f"wy_l{layer}_q{q}")
            wz = Parameter(f"wz_l{layer}_q{q}")
            weight_names.extend((wy.name, wz.name))
            c = c.ry(wy, q).rz(wz, q)
        if n_q > 1:
            start = layer % 2
            pairs = [(q, q + 1) for q in range(start, n_q - 1, 2)]
            if not pairs:
                pairs = [(0, 1)]
            for q0, q1 in pairs:
                if entangler == "rzz":
                    we = Parameter(f"wzz_l{layer}_q{q0}_{q1}")
                    weight_names.append(we.name)
                    c = c.rzz(we, q0, q1)
                elif entangler == "cz":
                    c = c.cz(q0, q1)
                else:
                    c = c.cx(q0, q1)
    return c, input_names, tuple(weight_names)


def _mps_eval_single(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    binding: dict[str, float],
    backend: MPSBackend,
) -> tuple[np.ndarray, float]:
    bound = circuit.bind(binding)
    readout = backend.readout(bound, observables)
    vals = np.asarray(readout.values, dtype=np.float64).reshape(-1)
    disc = float(getattr(readout, "discarded_weight", 0.0))
    return vals, disc


def _mps_param_shift_vjp_single(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    binding: dict[str, float],
    cotangent: np.ndarray,
    param_names: tuple[str, ...],
    backend: MPSBackend,
) -> np.ndarray:
    """Exact O(1) reverse-mode MPS adjoint VJP (handles shared & nonlinear params exactly)."""
    _, grads, _, _ = mps_adjoint_vjp(
        circuit,
        observables,
        binding,
        cotangent,
        param_names,
        max_bond_dimension=backend.max_bond_dimension,
        max_discarded_weight=backend.max_discarded_weight,
    )
    return grads


def mps_layer_forward(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    inputs: np.ndarray,
    weights: np.ndarray,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    *,
    max_bond_dimension: int = 32,
    max_discarded_weight: float | None = None,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy batched forward pass through an MPS-backed quantum layer."""
    x_arr = np.asarray(inputs, dtype=np.float64)
    if x_arr.ndim == 1:
        x_2d = x_arr[None, :]
        squeeze = True
    elif x_arr.ndim == 2:
        x_2d = x_arr
        squeeze = False
    else:
        raise ValidationError(f"inputs must be 1D or 2D, got shape {x_arr.shape}.")
    in_names = tuple(str(p) for p in input_parameters)
    w_names = tuple(str(p) for p in weight_parameters)
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if x_2d.shape[1] != len(in_names):
        raise ValidationError(
            f"Expected inputs with {len(in_names)} features, got {x_2d.shape[1]}."
        )
    if w_arr.shape[0] != len(w_names):
        raise ValidationError(f"Expected {len(w_names)} weights, got {w_arr.shape[0]}.")
    obs_tuple = tuple(observables)
    backend = MPSBackend(
        max_bond_dimension=_validate_positive_int(max_bond_dimension, "max_bond_dimension"),
        max_discarded_weight=max_discarded_weight,
    )
    out = np.empty((x_2d.shape[0], len(obs_tuple)), dtype=np.float64)
    max_disc = 0.0
    w_bind = {name: float(val) for name, val in zip(w_names, w_arr, strict=False)}
    for b in range(x_2d.shape[0]):
        binding = dict(w_bind)
        for name, val in zip(in_names, x_2d[b], strict=False):
            binding[name] = float(val)
        vals, disc = _mps_eval_single(circuit, obs_tuple, binding, backend)
        out[b] = vals
        if disc > max_disc:
            max_disc = disc
    return (out[0] if squeeze else out), max_disc


@lru_cache(maxsize=1)
def _get_torch_mps_layer_fn():
    import torch

    class _MPSLayerAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            weights: torch.Tensor,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int,
            max_discarded_weight: float | None,
            tracker: dict[str, float],
        ) -> torch.Tensor:
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            out_np, max_disc = mps_layer_forward(
                circuit,
                observables,
                x_np,
                w_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension=max_bond_dimension,
                max_discarded_weight=max_discarded_weight,
            )
            tracker["last_max_discarded_weight"] = max_disc
            ctx.save_for_backward(x, weights)
            ctx.circuit = circuit
            ctx.observables = observables
            ctx.input_parameters = input_parameters
            ctx.weight_parameters = weight_parameters
            ctx.max_bond_dimension = max_bond_dimension
            ctx.max_discarded_weight = max_discarded_weight
            return torch.as_tensor(out_np, dtype=x.dtype, device=x.device)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            x, weights = ctx.saved_tensors
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            go_np = grad_output.detach().to(device="cpu", dtype=torch.float64).numpy()
            squeeze = x_np.ndim == 1
            x_2d = x_np[None, :] if squeeze else x_np
            go_2d = go_np[None, :] if squeeze else go_np

            backend = MPSBackend(
                max_bond_dimension=ctx.max_bond_dimension,
                max_discarded_weight=ctx.max_discarded_weight,
            )
            need_x = ctx.needs_input_grad[0]
            need_w = ctx.needs_input_grad[1]
            active_params: list[str] = []
            if need_x:
                active_params.extend(ctx.input_parameters)
            if need_w:
                active_params.extend(ctx.weight_parameters)

            gx_2d = np.zeros_like(x_2d) if need_x else None
            gw = np.zeros_like(w_np) if need_w else None
            if active_params:
                active_tuple = tuple(active_params)
                n_in = len(ctx.input_parameters) if need_x else 0
                w_bind = {
                    name: float(val) for name, val in zip(ctx.weight_parameters, w_np, strict=False)
                }
                for b in range(x_2d.shape[0]):
                    binding = dict(w_bind)
                    for name, val in zip(ctx.input_parameters, x_2d[b], strict=False):
                        binding[name] = float(val)
                    g_all = _mps_param_shift_vjp_single(
                        ctx.circuit,
                        ctx.observables,
                        binding,
                        go_2d[b],
                        active_tuple,
                        backend,
                    )
                    if need_x and gx_2d is not None:
                        gx_2d[b] = g_all[:n_in]
                    if need_w and gw is not None:
                        gw += g_all[n_in:]

            gx_t = (
                torch.as_tensor(gx_2d[0] if squeeze else gx_2d, dtype=x.dtype, device=x.device)
                if gx_2d is not None
                else None
            )
            gw_t = (
                torch.as_tensor(gw, dtype=weights.dtype, device=weights.device)
                if gw is not None
                else None
            )
            return gx_t, gw_t, None, None, None, None, None, None, None

    return _MPSLayerAutogradFn


def _create_torch_mps_quantum_layer():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise MissingDependencyError("PyTorch is required for MPSQuantumLayer.") from exc

    class _MPSQuantumLayer(nn.Module):
        """End-to-end differentiable PyTorch layer backed by OpenQML's MPS engine."""

        def __init__(
            self,
            circuit: Circuit,
            observables: Sequence[PauliString | Hamiltonian],
            *,
            input_parameters: Sequence[str],
            weight_parameters: Sequence[str],
            max_bond_dimension: int = 32,
            max_discarded_weight: float | None = None,
            init_strategy: str = "gaussian",
            seed: int = 0,
            dtype: Any = None,
        ) -> None:
            super().__init__()
            if not isinstance(circuit, Circuit):
                raise ValidationError("circuit must be an OpenQML Circuit.")
            self.circuit = circuit
            self.observables = tuple(observables)
            if not self.observables:
                raise ValidationError("observables must be non-empty.")
            self.input_parameters = tuple(str(p) for p in input_parameters)
            self.weight_parameters = tuple(str(p) for p in weight_parameters)
            self.max_bond_dimension = _validate_positive_int(
                max_bond_dimension, "max_bond_dimension"
            )
            self.max_discarded_weight = max_discarded_weight
            self._tracker: dict[str, float] = {"last_max_discarded_weight": 0.0}

            if init_strategy == "identity_block":
                raw_init = identity_block_init(circuit, seed=seed)
            elif init_strategy == "gaussian":
                raw_init = gaussian_small_angle_init(circuit, seed=seed)
            else:
                raise ValidationError("init_strategy must be 'gaussian' or 'identity_block'.")
            name_to_val = dict(zip(circuit.parameters, raw_init, strict=False))
            w_init = [float(name_to_val.get(wn, 0.0)) for wn in self.weight_parameters]
            t_dtype = torch.float32 if dtype is None else dtype
            self.weights = nn.Parameter(torch.tensor(w_init, dtype=t_dtype))

        @property
        def last_max_discarded_weight(self) -> float:
            return float(self._tracker["last_max_discarded_weight"])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            fn = _get_torch_mps_layer_fn()
            return fn.apply(
                x,
                self.weights,
                self.circuit,
                self.observables,
                self.input_parameters,
                self.weight_parameters,
                self.max_bond_dimension,
                self.max_discarded_weight,
                self._tracker,
            )

        def fubini_study_metric(self, sample_input: Any) -> np.ndarray:
            """Compute the exact MPS Fubini-Study metric tensor g_{ij} w.r.t. circuit weights."""
            x_np = np.asarray(
                sample_input.detach().to(device="cpu", dtype=torch.float64).numpy()
                if hasattr(sample_input, "detach")
                else sample_input,
                dtype=np.float64,
            ).reshape(-1)
            w_np = self.weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            binding = {name: float(v) for name, v in zip(self.input_parameters, x_np, strict=False)}
            binding.update(
                {name: float(v) for name, v in zip(self.weight_parameters, w_np, strict=False)}
            )
            return mps_fubini_study_metric(
                self.circuit,
                binding,
                self.weight_parameters,
                max_bond_dimension=self.max_bond_dimension,
                max_discarded_weight=self.max_discarded_weight,
            )

        def hvp(
            self,
            x: torch.Tensor,
            weight_tangent: torch.Tensor,
            *,
            loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
            eps: float = 1e-4,
        ) -> torch.Tensor:
            """Compute Hessian-vector product ``H_w @ weight_tangent`` for unlimited-qubit MPS
            layers.

            Uses symmetric directional finite differences of exact MPS adjoint gradients
            ``(g(w + eps*v) - g(w - eps*v)) / (2*eps)`` so second-order Newton-CG and
            curvature estimation scale cleanly to 50-200+ qubits without materializing H.
            """
            v = weight_tangent.detach().to(dtype=self.weights.dtype, device=self.weights.device)
            if v.shape != self.weights.shape:
                raise ValueError(
                    f"weight_tangent shape {tuple(v.shape)} must match weights "
                    f"{tuple(self.weights.shape)}."
                )
            v_norm = float(torch.linalg.norm(v).item())
            if v_norm == 0.0:
                return torch.zeros_like(self.weights)
            step = float(eps) / max(v_norm, 1.0)
            w0 = self.weights.detach().clone()
            grads = []
            for sign in (1.0, -1.0):
                with torch.no_grad():
                    self.weights.copy_(w0 + sign * step * v)
                if self.weights.grad is not None:
                    self.weights.grad.zero_()
                out = self.forward(x)
                loss = out.sum() if loss_fn is None else loss_fn(out)
                (gw,) = torch.autograd.grad(loss, (self.weights,), create_graph=False)
                grads.append(gw.detach().clone())
            with torch.no_grad():
                self.weights.copy_(w0)
            return (grads[0] - grads[1]) / (2.0 * step)

        def entanglement_report(self, sample_input: Sequence[float]) -> MPSEntanglementReport:
            """Compute bipartite entanglement entropy & bond-dimension profile at a sample point."""
            x_vec = np.asarray(sample_input, dtype=np.float64).reshape(-1)
            if x_vec.shape[0] != len(self.input_parameters):
                raise ValidationError(
                    f"sample_input must have length {len(self.input_parameters)}, got "
                    f"{x_vec.shape[0]}."
                )
            w_np = self.weights.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1)
            binding = {
                name: float(val) for name, val in zip(self.weight_parameters, w_np, strict=False)
            }
            for name, val in zip(self.input_parameters, x_vec, strict=False):
                binding[name] = float(val)
            bound = self.circuit.bind(binding)
            return mps_entanglement_report(
                bound, backend=MPSBackend(max_bond_dimension=self.max_bond_dimension)
            )

    return _MPSQuantumLayer


def MPSQuantumLayer(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    max_bond_dimension: int = 32,
    max_discarded_weight: float | None = None,
    init_strategy: str = "gaussian",
    seed: int = 0,
    dtype: Any = None,
):
    """Instantiate an end-to-end differentiable MPS-backed PyTorch quantum layer."""
    cls = _create_torch_mps_quantum_layer()
    return cls(
        circuit=circuit,
        observables=observables,
        input_parameters=input_parameters,
        weight_parameters=weight_parameters,
        max_bond_dimension=max_bond_dimension,
        max_discarded_weight=max_discarded_weight,
        init_strategy=init_strategy,
        seed=seed,
        dtype=dtype,
    )


def jax_mps_layer(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    max_bond_dimension: int = 32,
    max_discarded_weight: float | None = None,
):
    """Create a JAX-differentiable (`@jax.custom_vjp`) MPS-backed quantum layer function.

    Returns ``apply_fn(x, weights)`` compatible with ``jax.grad`` and ``jax.value_and_grad``,
    computing exact parameter-shift VJPs for both input features and variational weights
    without dense 2^n statevector allocation.
    """
    try:
        import jax
    except ImportError as exc:
        raise MissingDependencyError("JAX is required for jax_mps_layer.") from exc

    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    obs_tuple = tuple(observables)
    if not obs_tuple:
        raise ValidationError("observables must be non-empty.")
    in_names = tuple(str(p) for p in input_parameters)
    w_names = tuple(str(p) for p in weight_parameters)
    chi = _validate_positive_int(max_bond_dimension, "max_bond_dimension")

    def _eval_np(x_np: np.ndarray, w_np: np.ndarray) -> np.ndarray:
        out_np, _ = mps_layer_forward(
            circuit,
            obs_tuple,
            np.asarray(x_np, dtype=np.float64),
            np.asarray(w_np, dtype=np.float64),
            in_names,
            w_names,
            max_bond_dimension=chi,
            max_discarded_weight=max_discarded_weight,
        )
        return out_np

    def _vjp_np(
        x_np: np.ndarray, w_np: np.ndarray, go_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x_np, dtype=np.float64)
        w_arr = np.asarray(w_np, dtype=np.float64).reshape(-1)
        go_arr = np.asarray(go_np, dtype=np.float64)
        squeeze = x_arr.ndim == 1
        x_2d = x_arr[None, :] if squeeze else x_arr
        go_2d = go_arr[None, :] if squeeze else go_arr
        backend = MPSBackend(max_bond_dimension=chi, max_discarded_weight=max_discarded_weight)
        all_params = in_names + w_names
        n_in = len(in_names)
        gx_2d = np.zeros_like(x_2d)
        gw = np.zeros_like(w_arr)
        w_bind = {name: float(val) for name, val in zip(w_names, w_arr, strict=False)}
        for b in range(x_2d.shape[0]):
            binding = dict(w_bind)
            for name, val in zip(in_names, x_2d[b], strict=False):
                binding[name] = float(val)
            g_all = _mps_param_shift_vjp_single(
                circuit, obs_tuple, binding, go_2d[b], all_params, backend
            )
            gx_2d[b] = g_all[:n_in]
            gw += g_all[n_in:]
        return (gx_2d[0] if squeeze else gx_2d), gw

    @jax.custom_vjp
    def apply_fn(x, weights):
        out_shape = jax.ShapeDtypeStruct(
            (len(obs_tuple),) if x.ndim == 1 else (x.shape[0], len(obs_tuple)),
            x.dtype,
        )
        return jax.pure_callback(
            lambda xa, wa: _eval_np(xa, wa).astype(x.dtype),
            out_shape,
            x,
            weights,
        )

    def _fwd(x, weights):
        return apply_fn(x, weights), (x, weights)

    def _bwd(res, g):
        x, weights = res
        gx_spec = jax.ShapeDtypeStruct(x.shape, x.dtype)
        gw_spec = jax.ShapeDtypeStruct(weights.shape, weights.dtype)
        gx, gw = jax.pure_callback(
            lambda xa, wa, ga: tuple(
                arr.astype(dt)
                for arr, dt in zip(_vjp_np(xa, wa, ga), (x.dtype, weights.dtype), strict=False)
            ),
            (gx_spec, gw_spec),
            x,
            weights,
            g,
        )
        return gx, gw

    apply_fn.defvjp(_fwd, _bwd)
    return apply_fn


__all__ = [
    "MPSQuantumLayer",
    "build_mps_brickwall_circuit",
    "jax_mps_layer",
    "mps_layer_forward",
]


def jax_mps_hvp(
    apply_fn: Callable,
    x: Any,
    weights: Any,
    weight_tangent: Any,
    *,
    loss_fn: Callable | None = None,
    eps: float = 1e-4,
):
    """Compute Hessian-vector product ``H_w @ weight_tangent`` for an unlimited-qubit
    ``jax_mps_layer``.

    Evaluates symmetric directional finite differences of exact ``jax.grad`` MPS adjoint
    gradients in O(1) memory, enabling Newton-CG and second-order curvature diagnostics on
    50-200+ qubit JAX tensor-network quantum layers.
    """
    import jax
    import jax.numpy as jnp

    w = jnp.asarray(weights)
    v = jnp.asarray(weight_tangent, dtype=w.dtype)
    if v.shape != w.shape:
        raise ValueError(f"weight_tangent shape {v.shape} must match weights {w.shape}.")
    v_norm = float(jnp.linalg.norm(v))
    if v_norm == 0.0:
        return jnp.zeros_like(w)
    step = float(eps) / max(v_norm, 1.0)

    def _scalar(ww):
        out = apply_fn(x, ww)
        return jnp.sum(out) if loss_fn is None else loss_fn(out)

    grad_fn = jax.grad(_scalar)
    gp = grad_fn(w + step * v)
    gm = grad_fn(w - step * v)
    return (gp - gm) / (2.0 * step)
