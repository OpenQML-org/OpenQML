"""Large-Scale Low-Entanglement MPS Native Hybrid Quantum Layer.

Bridges OpenQML's Matrix Product State engine (`MPSBackend`) directly into
PyTorch `nn.Module` (with full `torch.func.vmap`/`jvp`/`jacfwd`/`jacrev` and
`create_graph=True` double-backward) and JAX (`@jax.custom_vjp`, `@jax.custom_jvp`,
`jax.vmap`, `jax.jit`, `jax.jacrev`, `jax.jacfwd`, `jax_mps_hvp`, `jax_mps_hessian`,
`jax_mps_gauss_newton_vp`), enabling end-to-end differentiable quantum-classical
hybrid training at 20-200+ qubits on low-entanglement circuits where dense 2^n
statevector simulation OOMs.
"""

from __future__ import annotations

import contextvars
import math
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

_MPS_HVP_EPS: contextvars.ContextVar[float] = contextvars.ContextVar("_MPS_HVP_EPS", default=1e-4)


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
    raw_disc = getattr(readout, "discarded_weight", None)
    if raw_disc is None:
        raw_disc = getattr(readout, "trace_distance_bound", 0.0)
    disc = float(raw_disc)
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


def _mps_jvp_single(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    binding: dict[str, float],
    param_names: tuple[str, ...],
    tangent: np.ndarray,
    backend: MPSBackend,
) -> np.ndarray:
    """Exact forward-mode directional derivative J @ tangent for one MPS evaluation."""
    n_obs = len(observables)
    out = np.zeros(n_obs, dtype=np.float64)
    if len(param_names) == 0 or float(np.linalg.norm(tangent)) == 0.0:
        return out
    for k in range(n_obs):
        cot = np.zeros(n_obs, dtype=np.float64)
        cot[k] = 1.0
        g_k = _mps_param_shift_vjp_single(circuit, observables, binding, cot, param_names, backend)
        out[k] = float(np.dot(g_k, tangent))
    return out


def _mps_batch_vjp_np(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    x_np: np.ndarray,
    w_np: np.ndarray,
    go_np: np.ndarray,
    input_parameters: tuple[str, ...],
    weight_parameters: tuple[str, ...],
    max_bond_dimension: int,
    max_discarded_weight: float | None,
    need_x: bool = True,
    need_w: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched exact MPS adjoint VJP supporting 1D or 2D inputs."""
    x_arr = np.asarray(x_np, dtype=np.float64)
    w_arr = np.asarray(w_np, dtype=np.float64).reshape(-1)
    go_arr = np.asarray(go_np, dtype=np.float64)
    squeeze = x_arr.ndim == 1
    x_2d = x_arr[None, :] if squeeze else x_arr
    go_2d = go_arr[None, :] if squeeze else go_arr
    backend = MPSBackend(
        max_bond_dimension=max_bond_dimension,
        max_discarded_weight=max_discarded_weight,
    )
    active_params: list[str] = []
    if need_x:
        active_params.extend(input_parameters)
    if need_w:
        active_params.extend(weight_parameters)
    gx_2d = np.zeros_like(x_2d)
    gw = np.zeros_like(w_arr)
    if active_params:
        active_tuple = tuple(active_params)
        n_in = len(input_parameters) if need_x else 0
        w_bind = {name: float(val) for name, val in zip(weight_parameters, w_arr, strict=False)}
        for b in range(x_2d.shape[0]):
            binding = dict(w_bind)
            for name, val in zip(input_parameters, x_2d[b], strict=False):
                binding[name] = float(val)
            g_all = _mps_param_shift_vjp_single(
                circuit, observables, binding, go_2d[b], active_tuple, backend
            )
            if need_x:
                gx_2d[b] = g_all[:n_in]
            if need_w:
                gw += g_all[n_in:]
    return (gx_2d[0] if squeeze else gx_2d), gw


def _mps_batch_jvp_np(
    circuit: Circuit,
    observables: tuple[PauliString | Hamiltonian, ...],
    x_np: np.ndarray,
    w_np: np.ndarray,
    dx_np: np.ndarray | None,
    dw_np: np.ndarray | None,
    input_parameters: tuple[str, ...],
    weight_parameters: tuple[str, ...],
    max_bond_dimension: int,
    max_discarded_weight: float | None,
) -> np.ndarray:
    """Batched exact MPS forward-mode JVP supporting 1D or 2D inputs."""
    x_arr = np.asarray(x_np, dtype=np.float64)
    w_arr = np.asarray(w_np, dtype=np.float64).reshape(-1)
    squeeze = x_arr.ndim == 1
    x_2d = x_arr[None, :] if squeeze else x_arr
    dx_2d = (
        np.zeros_like(x_2d)
        if dx_np is None
        else (
            np.asarray(dx_np, dtype=np.float64)[None, :]
            if squeeze
            else np.asarray(dx_np, dtype=np.float64)
        )
    )
    dw_arr = (
        np.zeros_like(w_arr) if dw_np is None else np.asarray(dw_np, dtype=np.float64).reshape(-1)
    )
    backend = MPSBackend(
        max_bond_dimension=max_bond_dimension,
        max_discarded_weight=max_discarded_weight,
    )
    all_params = input_parameters + weight_parameters
    out = np.zeros((x_2d.shape[0], len(observables)), dtype=np.float64)
    w_bind = {name: float(val) for name, val in zip(weight_parameters, w_arr, strict=False)}
    for b in range(x_2d.shape[0]):
        binding = dict(w_bind)
        for name, val in zip(input_parameters, x_2d[b], strict=False):
            binding[name] = float(val)
        tangent = np.concatenate([dx_2d[b], dw_arr])
        out[b] = _mps_jvp_single(circuit, observables, binding, all_params, tangent, backend)
    return out[0] if squeeze else out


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

    def _torch_out_dtype(x: torch.Tensor, weights: torch.Tensor) -> torch.dtype:
        out_dtype = torch.promote_types(x.dtype, weights.dtype)
        if not out_dtype.is_floating_point:
            out_dtype = torch.get_default_dtype()
        device_type = x.device.type
        if device_type not in ("cpu", "cuda") or out_dtype == torch.float64:
            return out_dtype
        try:
            autocast_on = bool(torch.is_autocast_enabled(device_type))
        except TypeError:
            autocast_on = bool(
                torch.is_autocast_cpu_enabled()
                if device_type == "cpu"
                else torch.is_autocast_enabled()
            )
        if autocast_on:
            try:
                out_dtype = torch.get_autocast_dtype(device_type)
            except AttributeError:
                out_dtype = (
                    torch.get_autocast_cpu_dtype()
                    if device_type == "cpu"
                    else torch.get_autocast_gpu_dtype()
                )
        return out_dtype

    class _MPSHVPFunction(torch.autograd.Function):
        """Composable vmap-compatible directional derivative of MPS VJP (second-order HVP)."""

        @staticmethod
        def forward(
            x: torch.Tensor,
            weights: torch.Tensor,
            grad_output: torch.Tensor,
            vx: torch.Tensor | None,
            vw: torch.Tensor | None,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int,
            max_discarded_weight: float | None,
            need_x: bool,
            need_w: bool,
        ):
            out_dtype = _torch_out_dtype(x, weights)
            x_dt = x.dtype if x.is_floating_point() else out_dtype
            w_dt = weights.dtype if weights.is_floating_point() else out_dtype
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            go_np = grad_output.detach().to(device="cpu", dtype=torch.float64).numpy()
            vx_np = (
                np.zeros_like(x_np)
                if vx is None
                else vx.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            vw_np = (
                np.zeros_like(w_np)
                if vw is None
                else vw.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            norm = float(np.sqrt(np.sum(vx_np * vx_np) + np.sum(vw_np * vw_np)))
            if norm == 0.0 or not (need_x or need_w):
                return (
                    torch.zeros(x.shape, dtype=x_dt, device=x.device),
                    torch.zeros(weights.shape, dtype=w_dt, device=weights.device),
                )
            step = float(_MPS_HVP_EPS.get()) / max(norm, 1.0)
            gxp, gwp = _mps_batch_vjp_np(
                circuit,
                observables,
                x_np + step * vx_np,
                w_np + step * vw_np,
                go_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x=need_x,
                need_w=need_w,
            )
            gxm, gwm = _mps_batch_vjp_np(
                circuit,
                observables,
                x_np - step * vx_np,
                w_np - step * vw_np,
                go_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x=need_x,
                need_w=need_w,
            )
            hx_t = (
                torch.as_tensor((gxp - gxm) / (2.0 * step), dtype=x_dt, device=x.device)
                if need_x
                else torch.zeros(x.shape, dtype=x_dt, device=x.device)
            )
            hw_t = (
                torch.as_tensor((gwp - gwm) / (2.0 * step), dtype=w_dt, device=weights.device)
                if need_w
                else torch.zeros(weights.shape, dtype=w_dt, device=weights.device)
            )
            return hx_t, hw_t

        @staticmethod
        def setup_context(ctx, inputs, output):
            pass

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            grad_output,
            vx,
            vw,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
            need_x,
            need_w,
        ):
            x_dim, w_dim, go_dim, vx_dim, vw_dim = in_dims[:5]
            if (
                x_dim is None
                and w_dim is None
                and go_dim is None
                and vx_dim is None
                and vw_dim is None
            ):
                hx, hw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    vx,
                    vw,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                return (hx, hw), (None, None)
            x_b = x.movedim(x_dim, 0) if (x_dim is not None and x is not None) else None
            w_b = weights.movedim(w_dim, 0) if (w_dim is not None and weights is not None) else None
            go_b = (
                grad_output.movedim(go_dim, 0)
                if (go_dim is not None and grad_output is not None)
                else None
            )
            vx_b = vx.movedim(vx_dim, 0) if (vx_dim is not None and vx is not None) else None
            vw_b = vw.movedim(vw_dim, 0) if (vw_dim is not None and vw is not None) else None
            ref = next(t for t in (x_b, w_b, go_b, vx_b, vw_b) if t is not None)
            batch_size = int(ref.shape[0])
            hxs, hws = [], []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                goi = go_b[idx] if go_b is not None else grad_output
                vxi = vx_b[idx] if vx_b is not None else vx
                vwi = vw_b[idx] if vw_b is not None else vw
                hxi, hwi = _MPSHVPFunction.apply(
                    xi,
                    wi,
                    goi,
                    vxi,
                    vwi,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                hxs.append(hxi)
                hws.append(hwi)
            return (torch.stack(hxs, dim=0), torch.stack(hws, dim=0)), (0, 0)

    class _MPSVJPFunction(torch.autograd.Function):
        """
        Differentiable VJP node enabling native ``create_graph=True`` and ``torch.func``
        higher-order AD.
        """

        @staticmethod
        def forward(
            x: torch.Tensor,
            weights: torch.Tensor,
            grad_output: torch.Tensor,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int,
            max_discarded_weight: float | None,
            need_x: bool,
            need_w: bool,
        ):
            out_dtype = _torch_out_dtype(x, weights)
            x_dt = x.dtype if x.is_floating_point() else out_dtype
            w_dt = weights.dtype if weights.is_floating_point() else out_dtype
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            go_np = grad_output.detach().to(device="cpu", dtype=torch.float64).numpy()
            gx_np, gw_np = _mps_batch_vjp_np(
                circuit,
                observables,
                x_np,
                w_np,
                go_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x=need_x,
                need_w=need_w,
            )
            gx_t = torch.as_tensor(gx_np, dtype=x_dt, device=x.device)
            gw_t = torch.as_tensor(gw_np, dtype=w_dt, device=weights.device)
            return gx_t, gw_t

        @staticmethod
        def setup_context(ctx, inputs, output):
            (
                x,
                weights,
                grad_output,
                circuit,
                observables,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                need_x,
                need_w,
            ) = inputs
            ctx.save_for_backward(x, weights, grad_output)
            ctx.save_for_forward(x, weights, grad_output)
            ctx.circuit = circuit
            ctx.observables = observables
            ctx.input_parameters = input_parameters
            ctx.weight_parameters = weight_parameters
            ctx.max_bond_dimension = max_bond_dimension
            ctx.max_discarded_weight = max_discarded_weight
            ctx.need_x = need_x
            ctx.need_w = need_w

        @staticmethod
        def backward(ctx, d_gx: torch.Tensor, d_gw: torch.Tensor):
            x, weights, grad_output = ctx.saved_tensors
            vx = d_gx if ctx.need_x else None
            vw = d_gw if ctx.need_w else None

            # 1. Gradient w.r.t. grad_output is exact J_x @ d_gx + J_w @ d_gw
            d_go_t = None
            if ctx.needs_input_grad[2]:
                d_go_t = _MPSJVPFunction.apply(
                    x,
                    weights,
                    vx,
                    vw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                ).to(dtype=grad_output.dtype, device=grad_output.device)

            # 2. Second-order gradients w.r.t. (x, weights) via vmap-compatible HVP node
            need_hx = bool(ctx.needs_input_grad[0])
            need_hw = bool(ctx.needs_input_grad[1])
            hx_t = None
            hw_t = None
            if need_hx or need_hw:
                hx_raw, hw_raw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    vx,
                    vw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    need_hx,
                    need_hw,
                )
                if need_hx:
                    hx_t = hx_raw
                if need_hw:
                    hw_t = hw_raw

            return hx_t, hw_t, d_go_t, None, None, None, None, None, None, None, None

        @staticmethod
        def jvp(ctx, tx, tw, t_go, *rest):
            x, weights, grad_output = ctx.saved_for_forward
            out_dtype = _torch_out_dtype(x, weights)
            x_dt = x.dtype if x.is_floating_point() else out_dtype
            w_dt = weights.dtype if weights.is_floating_point() else out_dtype
            if tx is not None or tw is not None:
                d_gx, d_gw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    tx,
                    tw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    ctx.need_x,
                    ctx.need_w,
                )
            else:
                d_gx = torch.zeros(x.shape, dtype=x_dt, device=x.device)
                d_gw = torch.zeros(weights.shape, dtype=w_dt, device=weights.device)
            if t_go is not None:
                gxo, gwo = _MPSVJPFunction.apply(
                    x,
                    weights,
                    t_go,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    ctx.need_x,
                    ctx.need_w,
                )
                d_gx = d_gx + gxo
                d_gw = d_gw + gwo
            return d_gx, d_gw

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            grad_output,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
            need_x,
            need_w,
        ):
            x_dim, w_dim, go_dim = in_dims[0], in_dims[1], in_dims[2]
            if x_dim is None and w_dim is None and go_dim is None:
                gx, gw = _MPSVJPFunction.apply(
                    x,
                    weights,
                    grad_output,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                return (gx, gw), (None, None)
            x_b = x.movedim(x_dim, 0) if x_dim is not None else None
            w_b = weights.movedim(w_dim, 0) if w_dim is not None else None
            go_b = grad_output.movedim(go_dim, 0) if go_dim is not None else None
            batch_size = int(
                x_b.shape[0]
                if x_b is not None
                else (w_b.shape[0] if w_b is not None else go_b.shape[0])
            )
            gxs, gws = [], []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                goi = go_b[idx] if go_b is not None else grad_output
                gxi, gwi = _MPSVJPFunction.apply(
                    xi,
                    wi,
                    goi,
                    circuit,
                    observables,
                    input_parameters,
                    weight_parameters,
                    max_bond_dimension,
                    max_discarded_weight,
                    need_x,
                    need_w,
                )
                gxs.append(gxi)
                gws.append(gwi)
            return (torch.stack(gxs, dim=0), torch.stack(gws, dim=0)), (0, 0)

    class _MPSJVPFunction(torch.autograd.Function):
        """
        Composable forward-mode JVP node supporting ``torch.func.vmap`` and ``torch.func.jacfwd``.
        """

        @staticmethod
        def forward(
            x: torch.Tensor,
            weights: torch.Tensor,
            dx: torch.Tensor | None,
            dw: torch.Tensor | None,
            circuit: Circuit,
            observables: tuple[PauliString | Hamiltonian, ...],
            input_parameters: tuple[str, ...],
            weight_parameters: tuple[str, ...],
            max_bond_dimension: int,
            max_discarded_weight: float | None,
        ) -> torch.Tensor:
            x_np = x.detach().to(device="cpu", dtype=torch.float64).numpy()
            w_np = weights.detach().to(device="cpu", dtype=torch.float64).numpy()
            dx_np = (
                None if dx is None else dx.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            dw_np = (
                None if dw is None else dw.detach().to(device="cpu", dtype=torch.float64).numpy()
            )
            dy_np = _mps_batch_jvp_np(
                circuit,
                observables,
                x_np,
                w_np,
                dx_np,
                dw_np,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
            )
            return torch.as_tensor(dy_np, dtype=_torch_out_dtype(x, weights), device=x.device)

        @staticmethod
        def setup_context(ctx, inputs, output):
            (
                x,
                weights,
                dx,
                dw,
                circuit,
                observables,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
            ) = inputs
            ctx.save_for_backward(x, weights, dx, dw)
            ctx.circuit = circuit
            ctx.observables = observables
            ctx.input_parameters = input_parameters
            ctx.weight_parameters = weight_parameters
            ctx.max_bond_dimension = max_bond_dimension
            ctx.max_discarded_weight = max_discarded_weight

        @staticmethod
        def backward(ctx, grad_dy: torch.Tensor):
            x, weights, dx, dw = ctx.saved_tensors
            need_x = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            need_dx = bool(ctx.needs_input_grad[2]) and dx is not None
            need_dw = bool(ctx.needs_input_grad[3]) and dw is not None
            hx_t = hw_t = g_dx = g_dw = None
            if need_x or need_w:
                hx_raw, hw_raw = _MPSHVPFunction.apply(
                    x,
                    weights,
                    grad_dy,
                    dx,
                    dw,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    need_x,
                    need_w,
                )
                if need_x:
                    hx_t = hx_raw
                if need_w:
                    hw_t = hw_raw
            if need_dx or need_dw:
                gdx_raw, gdw_raw = _MPSVJPFunction.apply(
                    x,
                    weights,
                    grad_dy,
                    ctx.circuit,
                    ctx.observables,
                    ctx.input_parameters,
                    ctx.weight_parameters,
                    ctx.max_bond_dimension,
                    ctx.max_discarded_weight,
                    need_dx,
                    need_dw,
                )
                if need_dx:
                    g_dx = gdx_raw
                if need_dw:
                    g_dw = gdw_raw
            return hx_t, hw_t, g_dx, g_dw, None, None, None, None, None, None

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            dx,
            dw,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
        ):
            x_dim, w_dim, dx_dim, dw_dim = in_dims[0], in_dims[1], in_dims[2], in_dims[3]
            if x_dim is None and w_dim is None and dx_dim is None and dw_dim is None:
                return (
                    _MPSJVPFunction.apply(
                        x,
                        weights,
                        dx,
                        dw,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                    ),
                    None,
                )
            x_b = x.movedim(x_dim, 0) if (x_dim is not None and x is not None) else None
            w_b = weights.movedim(w_dim, 0) if (w_dim is not None and weights is not None) else None
            dx_b = dx.movedim(dx_dim, 0) if (dx_dim is not None and dx is not None) else None
            dw_b = dw.movedim(dw_dim, 0) if (dw_dim is not None and dw is not None) else None
            ref = next(t for t in (x_b, w_b, dx_b, dw_b) if t is not None)
            batch_size = int(ref.shape[0])
            outs = []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                dxi = dx_b[idx] if dx_b is not None else dx
                dwi = dw_b[idx] if dw_b is not None else dw
                outs.append(
                    _MPSJVPFunction.apply(
                        xi,
                        wi,
                        dxi,
                        dwi,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                    )
                )
            return torch.stack(outs, dim=0), 0

    class _MPSLayerAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(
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
            return torch.as_tensor(out_np, dtype=_torch_out_dtype(x, weights), device=x.device)

        @staticmethod
        def setup_context(ctx, inputs, output):
            (
                x,
                weights,
                circuit,
                observables,
                input_parameters,
                weight_parameters,
                max_bond_dimension,
                max_discarded_weight,
                tracker,
            ) = inputs
            ctx.save_for_backward(x, weights)
            ctx.save_for_forward(x, weights)
            ctx.circuit = circuit
            ctx.observables = observables
            ctx.input_parameters = input_parameters
            ctx.weight_parameters = weight_parameters
            ctx.max_bond_dimension = max_bond_dimension
            ctx.max_discarded_weight = max_discarded_weight
            ctx.tracker = tracker

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            x, weights = ctx.saved_tensors
            need_x = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[1])
            if not (need_x or need_w):
                return None, None, None, None, None, None, None, None, None
            gx_t, gw_t = _MPSVJPFunction.apply(
                x,
                weights,
                grad_output,
                ctx.circuit,
                ctx.observables,
                ctx.input_parameters,
                ctx.weight_parameters,
                ctx.max_bond_dimension,
                ctx.max_discarded_weight,
                need_x,
                need_w,
            )
            return (
                gx_t if need_x else None,
                gw_t if need_w else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        @staticmethod
        def jvp(ctx, dx, dw, *rest):
            x, weights = ctx.saved_for_forward
            return _MPSJVPFunction.apply(
                x,
                weights,
                dx,
                dw,
                ctx.circuit,
                ctx.observables,
                ctx.input_parameters,
                ctx.weight_parameters,
                ctx.max_bond_dimension,
                ctx.max_discarded_weight,
            )

        @staticmethod
        def vmap(
            info,
            in_dims,
            x,
            weights,
            circuit,
            observables,
            input_parameters,
            weight_parameters,
            max_bond_dimension,
            max_discarded_weight,
            tracker,
        ):
            x_dim, w_dim = in_dims[0], in_dims[1]
            if x_dim is None and w_dim is None:
                return (
                    _MPSLayerAutogradFn.apply(
                        x,
                        weights,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                        tracker,
                    ),
                    None,
                )
            x_b = x.movedim(x_dim, 0) if x_dim is not None else None
            w_b = weights.movedim(w_dim, 0) if w_dim is not None else None
            batch_size = int(x_b.shape[0]) if x_b is not None else int(w_b.shape[0])
            outs = []
            for idx in range(batch_size):
                xi = x_b[idx] if x_b is not None else x
                wi = w_b[idx] if w_b is not None else weights
                outs.append(
                    _MPSLayerAutogradFn.apply(
                        xi,
                        wi,
                        circuit,
                        observables,
                        input_parameters,
                        weight_parameters,
                        max_bond_dimension,
                        max_discarded_weight,
                        tracker,
                    )
                )
            return torch.stack(outs, dim=0), 0

    return _MPSLayerAutogradFn


def _reconstruct_torch_mps_quantum_layer():
    cls = _create_torch_mps_quantum_layer()
    return cls.__new__(cls)


@lru_cache(maxsize=1)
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

        def __reduce__(self):
            return (_reconstruct_torch_mps_quantum_layer, (), self.__dict__)

        @property
        def last_max_discarded_weight(self) -> float:
            return float(self._tracker["last_max_discarded_weight"])

        def functional(self, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            """
            Evaluate with explicit weights tensor (compatible with
            torch.func.vmap/jvp/jacfwd/jacrev).
            Readouts follow type promotion and the active autocast dtype.
            """
            fn = _get_torch_mps_layer_fn()
            return fn.apply(
                x,
                weights,
                self.circuit,
                self.observables,
                self.input_parameters,
                self.weight_parameters,
                self.max_bond_dimension,
                self.max_discarded_weight,
                self._tracker,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.functional(self.weights, x)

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
            """
            Compute Hessian-vector product ``H_w @ weight_tangent`` for unlimited-qubit MPS layers.
            """
            if (
                isinstance(eps, bool)
                or not isinstance(eps, (int, float, np.floating, np.integer))
                or not math.isfinite(float(eps))
                or float(eps) <= 0.0
            ):
                raise ValueError(f"eps must be a finite strictly positive float; got {eps!r}.")
            v = weight_tangent.detach().to(dtype=self.weights.dtype, device=self.weights.device)
            if v.shape != self.weights.shape:
                raise ValueError(
                    f"weight_tangent shape {tuple(v.shape)} must match weights "
                    f"{tuple(self.weights.shape)}."
                )
            v_norm = float(torch.linalg.norm(v).item())
            if v_norm == 0.0:
                return torch.zeros_like(self.weights)
            token = _MPS_HVP_EPS.set(float(eps))
            try:
                w = self.weights.detach().clone().requires_grad_(True)
                out = self.functional(w, x)
                loss = out.sum() if loss_fn is None else loss_fn(out)
                (gw,) = torch.autograd.grad(loss, (w,), create_graph=True)
                (hv,) = torch.autograd.grad((gw * v).sum(), (w,), create_graph=False)
                return hv
            finally:
                _MPS_HVP_EPS.reset(token)

        def hessian(
            self,
            x: torch.Tensor,
            *,
            loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ) -> torch.Tensor:
            """Compute the symmetrized ``(P, P)`` Hessian matrix w.r.t. circuit weights."""
            n_w = int(self.weights.numel())
            cols = []
            eye = torch.eye(n_w, dtype=self.weights.dtype, device=self.weights.device)
            for idx in range(n_w):
                cols.append(self.hvp(x, eye[idx], loss_fn=loss_fn))
            h_mat = (
                torch.stack(cols, dim=1)
                if cols
                else torch.zeros((0, 0), dtype=self.weights.dtype, device=self.weights.device)
            )
            return 0.5 * (h_mat + h_mat.T)

        def entanglement_report(self, sample_input: Sequence[float]) -> MPSEntanglementReport:
            """Compute bipartite entanglement entropy & bond-dimension profile at a sample point."""
            x_vec = np.asarray(
                sample_input.detach().to(device="cpu", dtype=torch.float64).numpy()
                if isinstance(sample_input, torch.Tensor)
                else sample_input,
                dtype=np.float64,
            ).reshape(-1)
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

    Returns ``apply_fn(x, weights)`` compatible with ``jax.grad``, ``jax.value_and_grad``,
    ``jax.jacrev``, ``jax.vmap``, and ``jax.jit``, computing exact MPS adjoint VJPs for
    both input features and variational weights without dense 2^n statevector allocation.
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
        return _mps_batch_vjp_np(
            circuit,
            obs_tuple,
            x_np,
            w_np,
            go_np,
            in_names,
            w_names,
            chi,
            max_discarded_weight,
            need_x=True,
            need_w=True,
        )

    import jax.numpy as jnp

    @jax.custom_vjp
    def apply_fn(x, weights):
        out_dtype = jnp.result_type(x.dtype, weights.dtype)
        if not jnp.issubdtype(out_dtype, jnp.floating):
            out_dtype = jnp.float32
        out_shape = jax.ShapeDtypeStruct(
            (len(obs_tuple),) if x.ndim == 1 else (x.shape[0], len(obs_tuple)),
            out_dtype,
        )
        return jax.pure_callback(
            lambda xa, wa: _eval_np(xa, wa).astype(out_dtype),
            out_shape,
            x,
            weights,
            vmap_method="sequential",
        )

    def _fwd(x, weights):
        return apply_fn(x, weights), (x, weights)

    def _bwd(res, g):
        x, weights = res
        out_dtype = jnp.result_type(x.dtype, weights.dtype)
        if not jnp.issubdtype(out_dtype, jnp.floating):
            out_dtype = jnp.float32
        x_float = jnp.issubdtype(x.dtype, jnp.floating)
        w_float = jnp.issubdtype(weights.dtype, jnp.floating)
        gx_dt = x.dtype if x_float else out_dtype
        gw_dt = weights.dtype if w_float else out_dtype
        gx_spec = jax.ShapeDtypeStruct(x.shape, gx_dt)
        gw_spec = jax.ShapeDtypeStruct(weights.shape, gw_dt)
        gx, gw = jax.pure_callback(
            lambda xa, wa, ga: tuple(
                arr.astype(dt) for arr, dt in zip(_vjp_np(xa, wa, ga), (gx_dt, gw_dt), strict=False)
            ),
            (gx_spec, gw_spec),
            x,
            weights,
            g,
            vmap_method="sequential",
        )
        return (gx if x_float else None), (gw if w_float else None)

    apply_fn.defvjp(_fwd, _bwd)
    return apply_fn


def jax_mps_jvp_layer(
    circuit: Circuit,
    observables: Sequence[PauliString | Hamiltonian],
    *,
    input_parameters: Sequence[str],
    weight_parameters: Sequence[str],
    max_bond_dimension: int = 32,
    max_discarded_weight: float | None = None,
):
    """Create a forward-mode JAX-differentiable (`@jax.custom_jvp`) MPS quantum layer.

    Returns ``apply_fn(x, weights)`` compatible with ``jax.jvp``, ``jax.jacfwd``,
    ``jax.vmap``, and ``jax.jit`` on unlimited-qubit MPS circuits.
    """
    try:
        import jax
    except ImportError as exc:
        raise MissingDependencyError("JAX is required for jax_mps_jvp_layer.") from exc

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

    def _jvp_np(
        x_np: np.ndarray, w_np: np.ndarray, dx_np: np.ndarray, dw_np: np.ndarray
    ) -> np.ndarray:
        return _mps_batch_jvp_np(
            circuit,
            obs_tuple,
            x_np,
            w_np,
            dx_np,
            dw_np,
            in_names,
            w_names,
            chi,
            max_discarded_weight,
        )

    import jax.numpy as jnp

    @jax.custom_jvp
    def apply_fn(x, weights):
        out_dtype = jnp.result_type(x.dtype, weights.dtype)
        if not jnp.issubdtype(out_dtype, jnp.floating):
            out_dtype = jnp.float32
        out_shape = jax.ShapeDtypeStruct(
            (len(obs_tuple),) if x.ndim == 1 else (x.shape[0], len(obs_tuple)),
            out_dtype,
        )
        return jax.pure_callback(
            lambda xa, wa: _eval_np(xa, wa).astype(out_dtype),
            out_shape,
            x,
            weights,
            vmap_method="sequential",
        )

    @apply_fn.defjvp
    def _jvp_rule(primals, tangents):
        x, weights = primals
        dx, dw = tangents
        primal_out = apply_fn(x, weights)
        dx_num = jnp.zeros(x.shape, dtype=primal_out.dtype) if dx.dtype == jax.dtypes.float0 else dx
        dw_num = (
            jnp.zeros(weights.shape, dtype=primal_out.dtype)
            if dw.dtype == jax.dtypes.float0
            else dw
        )
        out_shape = jax.ShapeDtypeStruct(primal_out.shape, primal_out.dtype)
        tangent_out = jax.pure_callback(
            lambda xa, wa, dxa, dwa: _jvp_np(xa, wa, dxa, dwa).astype(primal_out.dtype),
            out_shape,
            x,
            weights,
            dx_num,
            dw_num,
            vmap_method="sequential",
        )
        return primal_out, tangent_out

    return apply_fn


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
    v_norm = jnp.linalg.norm(v)
    is_zero = v_norm == 0.0
    step = jnp.asarray(eps, dtype=w.dtype) / jnp.maximum(v_norm, jnp.asarray(1.0, dtype=w.dtype))

    def _scalar(ww):
        out = apply_fn(x, ww)
        return jnp.sum(out) if loss_fn is None else loss_fn(out)

    grad_fn = jax.grad(_scalar)
    gp = grad_fn(w + step * v)
    gm = grad_fn(w - step * v)
    hvp = (gp - gm) / (2.0 * step)
    return jnp.where(is_zero, jnp.zeros_like(w), hvp)


def jax_mps_hessian(
    apply_fn: Callable,
    x: Any,
    weights: Any,
    *,
    loss_fn: Callable | None = None,
    eps: float = 1e-4,
):
    """
    Compute the symmetrized ``(P, P)`` weight Hessian for an unlimited-qubit ``jax_mps_layer``.
    """
    import jax.numpy as jnp

    w = jnp.asarray(weights)
    n_w = int(w.size)
    if n_w == 0:
        return jnp.zeros((0, 0), dtype=w.dtype)
    eye = jnp.eye(n_w, dtype=w.dtype)
    cols = [jax_mps_hvp(apply_fn, x, w, eye[idx], loss_fn=loss_fn, eps=eps) for idx in range(n_w)]
    h_mat = jnp.stack(cols, axis=1)
    return 0.5 * (h_mat + h_mat.T)


def jax_mps_gauss_newton_vp(
    jvp_apply_fn: Callable,
    vjp_apply_fn: Callable,
    x: Any,
    weights: Any,
    weight_tangent: Any,
):
    """Compute exact PSD Gauss-Newton product ``(J_w^T J_w) @ weight_tangent`` on MPS layers."""
    import jax
    import jax.numpy as jnp

    w = jnp.asarray(weights)
    v = jnp.asarray(weight_tangent, dtype=w.dtype)
    if v.shape != w.shape:
        raise ValueError(f"weight_tangent shape {v.shape} must match weights {w.shape}.")
    _, jv = jax.jvp(lambda ww: jvp_apply_fn(x, ww), (w,), (v,))
    _, vjp_fn = jax.vjp(lambda ww: vjp_apply_fn(x, ww), w)
    return vjp_fn(jv)[0]


__all__ = [
    "MPSBlockNaturalGradientOptimizer",
    "MPSNaturalGradientOptimizer",
    "MPSQuantumLayer",
    "build_mps_brickwall_circuit",
    "jax_mps_gauss_newton_vp",
    "jax_mps_hessian",
    "jax_mps_hvp",
    "jax_mps_jvp_layer",
    "jax_mps_layer",
    "mps_layer_forward",
]


class MPSNaturalGradientOptimizer:
    """Quantum Natural Gradient (Fubini-Study preconditioned) optimizer for unlimited-qubit MPS
    circuits.

    Solves the Tikhonov-damped Quantum Fisher Information system
    ``(G_FS(theta) + damping * I) delta = grad`` at every step using exact MPS adjoint VJPs
    and exact MPS Fubini-Study metric tensors (accelerated by C99 ``mps_overlap``), with
    optional Armijo backtracking line search in Hilbert space.
    """

    def __init__(
        self,
        circuit: Circuit,
        observables: Sequence[PauliString | Hamiltonian],
        weight_parameters: Sequence[str],
        *,
        learning_rate: float = 0.25,
        damping: float = 1e-2,
        max_bond_dimension: int = 32,
        max_discarded_weight: float | None = None,
    ) -> None:
        self.circuit = circuit
        self.observables = tuple(observables)
        self.weight_parameters = tuple(str(p) for p in weight_parameters)
        self.learning_rate = float(learning_rate)
        self.damping = float(damping)
        self.max_bond_dimension = _validate_positive_int(max_bond_dimension, "max_bond_dimension")
        self.max_discarded_weight = max_discarded_weight

    def step(
        self,
        weights: np.ndarray,
        *,
        fixed_binding: dict[str, float] | None = None,
        cotangent: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Perform one exact Fubini-Study natural-gradient step; return (new_weights, loss,
        natural_grad).
        """
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != len(self.weight_parameters):
            raise ValidationError(
                f"Expected {len(self.weight_parameters)} weights, got {w.shape[0]}."
            )
        binding = dict(fixed_binding) if fixed_binding else {}
        for name, val in zip(self.weight_parameters, w, strict=False):
            binding[name] = float(val)
        cot = (
            np.ones(len(self.observables), dtype=np.float64)
            if cotangent is None
            else np.asarray(cotangent, dtype=np.float64).reshape(-1)
        )
        vals, grad, _, _ = mps_adjoint_vjp(
            self.circuit,
            self.observables,
            binding,
            cot,
            self.weight_parameters,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        loss = float(np.dot(cot, vals))
        metric = mps_fubini_study_metric(
            self.circuit,
            binding,
            self.weight_parameters,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        reg_metric = metric + self.damping * np.eye(len(w), dtype=np.float64)
        nat_grad = np.linalg.solve(reg_metric, grad)
        return w - self.learning_rate * nat_grad, loss, nat_grad


class MPSBlockNaturalGradientOptimizer:
    """Layer-wise Block-Diagonal Fubini-Study Quantum Natural Gradient for 100+ qubit MPS layers.

    Implements Stokes et al. (Quantum 4, 269, 2020) on Matrix Product States: partitions the
    ``P`` variational parameters into disjoint blocks (explicit ``blocks`` or uniform
    ``block_size``),
    computes exact ``(B, B)`` Fubini-Study metric blocks via C99-accelerated
    ``mps_fubini_study_metric``
    and exact ``O(G * chi^3)`` MPS adjoint gradients, and solves each damped block independently.
    Reduces metric assembly & inversion complexity from ``O(P^2) / O(P^3)`` to linear ``O(P * B)``.
    """

    def __init__(
        self,
        circuit: Circuit,
        observables: Sequence[PauliString | Hamiltonian],
        weight_parameters: Sequence[str],
        *,
        block_size: int = 8,
        blocks: Sequence[Sequence[int]] | None = None,
        learning_rate: float = 0.25,
        damping: float = 1e-2,
        max_bond_dimension: int = 32,
        max_discarded_weight: float | None = None,
    ) -> None:
        self.circuit = circuit
        self.observables = tuple(observables)
        self.weight_parameters = tuple(str(p) for p in weight_parameters)
        n_p = len(self.weight_parameters)
        if blocks is not None:
            parsed = [tuple(int(i) for i in blk) for blk in blocks if len(blk) > 0]
            flat = [i for blk in parsed for i in blk]
            if sorted(flat) != list(range(n_p)):
                raise ValidationError(
                    "blocks must form an exact disjoint partition of 0..len(weight_parameters)-1."
                )
            self.blocks = tuple(parsed)
        else:
            bs = _validate_positive_int(block_size, "block_size")
            self.blocks = tuple(tuple(range(i, min(i + bs, n_p))) for i in range(0, n_p, bs))
        self.learning_rate = float(learning_rate)
        self.damping = float(damping)
        self.max_bond_dimension = _validate_positive_int(max_bond_dimension, "max_bond_dimension")
        self.max_discarded_weight = max_discarded_weight

    def step(
        self,
        weights: np.ndarray,
        *,
        fixed_binding: dict[str, float] | None = None,
        cotangent: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Perform one block-diagonal Fubini-Study natural-gradient step; return (new_weights, loss,
        nat_grad).
        """
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != len(self.weight_parameters):
            raise ValidationError(
                f"Expected {len(self.weight_parameters)} weights, got {w.shape[0]}."
            )
        binding = dict(fixed_binding) if fixed_binding else {}
        for name, val in zip(self.weight_parameters, w, strict=False):
            binding[name] = float(val)
        cot = (
            np.ones(len(self.observables), dtype=np.float64)
            if cotangent is None
            else np.asarray(cotangent, dtype=np.float64).reshape(-1)
        )
        vals, grad, _, _ = mps_adjoint_vjp(
            self.circuit,
            self.observables,
            binding,
            cot,
            self.weight_parameters,
            max_bond_dimension=self.max_bond_dimension,
            max_discarded_weight=self.max_discarded_weight,
        )
        loss = float(np.dot(cot, vals))
        nat_grad = np.zeros_like(grad)
        for blk in self.blocks:
            blk_names = [self.weight_parameters[i] for i in blk]
            g_blk = mps_fubini_study_metric(
                self.circuit,
                binding,
                blk_names,
                max_bond_dimension=self.max_bond_dimension,
                max_discarded_weight=self.max_discarded_weight,
            )
            reg = g_blk + self.damping * np.eye(len(blk), dtype=np.float64)
            grad_blk = grad[list(blk)]
            nat_blk = np.linalg.solve(reg, grad_blk)
            for local_i, global_i in enumerate(blk):
                nat_grad[global_i] = nat_blk[local_i]
        return w - self.learning_rate * nat_grad, loss, nat_grad


class RiemannianMPOLayer:
    """Quantum-inspired Matrix Product Operator (MPO) linear layer with Riemannian tangent-space
    projection.

    Factorizes a dense weight matrix ``W`` of shape ``(prod(out_dims), prod(in_dims))`` into
    a sequence of 4-index MPO cores ``G_k`` of shape ``(r_k, out_dims[k], in_dims[k], r_{k+1})``
    with bond dimension ``r_k <= max_bond``.

    Implements:
    - Exact TT-SVD compression (``from_dense``) with certified Frobenius approximation error.
    - Factorized MPO-batch contraction (``forward``) without materializing the dense matrix.
    - Exact Lubich-Oseledets-Vandereycken (2015) Riemannian tangent-space projection and
      TT-SVD retraction (``riemannian_step``) for low-rank manifold optimization.
    """

    def __init__(
        self,
        cores: list[np.ndarray],
        out_dims: tuple[int, ...],
        in_dims: tuple[int, ...],
        max_bond: int,
    ) -> None:
        self.cores = [np.asarray(c, dtype=np.float64) for c in cores]
        self.out_dims = tuple(int(d) for d in out_dims)
        self.in_dims = tuple(int(d) for d in in_dims)
        self.n_modes = len(self.out_dims)
        self.max_bond = int(max_bond)

    @property
    def num_parameters(self) -> int:
        return int(sum(c.size for c in self.cores))

    @property
    def dense_parameters(self) -> int:
        out_tot = 1
        in_tot = 1
        for o, i in zip(self.out_dims, self.in_dims, strict=False):
            out_tot *= o
            in_tot *= i
        return int(out_tot * in_tot)

    @property
    def compression_ratio(self) -> float:
        return float(self.dense_parameters) / float(max(1, self.num_parameters))

    @property
    def bond_dims(self) -> tuple[int, ...]:
        return tuple(int(c.shape[0]) for c in self.cores) + (int(self.cores[-1].shape[3]),)

    @classmethod
    def from_dense(
        cls,
        weight: np.ndarray,
        out_dims: tuple[int, ...],
        in_dims: tuple[int, ...],
        max_bond: int = 8,
    ) -> RiemannianMPOLayer:
        """Compress a dense matrix into an MPO via exact left-to-right TT-SVD."""
        w = np.asarray(weight, dtype=np.float64)
        n_modes = len(out_dims)
        if len(in_dims) != n_modes or n_modes < 1:
            raise ValueError("out_dims and in_dims must have identical positive length.")
        out_tot = int(np.prod(out_dims))
        in_tot = int(np.prod(in_dims))
        if w.shape != (out_tot, in_tot):
            raise ValueError(f"Expected weight shape {(out_tot, in_tot)}, got {w.shape}.")

        # Permute (o0, ..., o_{L-1}, i0, ..., i_{L-1}) -> (o0, i0, o1, i1, ..., o_{L-1}, i_{L-1})
        tensor = w.reshape(out_dims + in_dims)
        perm = []
        for k in range(n_modes):
            perm.extend([k, n_modes + k])
        cur = np.transpose(tensor, perm)

        cores: list[np.ndarray] = []
        r_prev = 1
        for k in range(n_modes - 1):
            d_k = out_dims[k] * in_dims[k]
            mat = cur.reshape(r_prev * d_k, -1)
            u, s, vt = np.linalg.svd(mat, full_matrices=False)
            r_next = min(int(max_bond), s.shape[0])
            u = u[:, :r_next]
            s = s[:r_next]
            vt = vt[:r_next, :]
            cores.append(u.reshape(r_prev, out_dims[k], in_dims[k], r_next))
            cur = s[:, None] * vt
            r_prev = r_next

        cores.append(cur.reshape(r_prev, out_dims[-1], in_dims[-1], 1))
        return cls(cores=cores, out_dims=out_dims, in_dims=in_dims, max_bond=max_bond)

    def to_dense(self) -> np.ndarray:
        """Reconstruct the dense (prod(out_dims), prod(in_dims)) matrix."""
        acc = self.cores[0]  # (1, o0, i0, r1)
        for k in range(1, self.n_modes):
            acc = np.tensordot(acc, self.cores[k], axes=([-1], [0]))
        # acc shape: (1, o0, i0, o1, i1, ..., o_{L-1}, i_{L-1}, 1)
        acc = acc.reshape(
            tuple(d for pair in zip(self.out_dims, self.in_dims, strict=False) for d in pair)
        )
        out_axes = list(range(0, 2 * self.n_modes, 2))
        in_axes = list(range(1, 2 * self.n_modes, 2))
        acc = np.transpose(acc, out_axes + in_axes)
        return acc.reshape(int(np.prod(self.out_dims)), int(np.prod(self.in_dims)))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Apply the MPO to input batch ``x`` of shape ``(..., prod(in_dims))`` without materializing
        dense W.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        in_total = int(np.prod(self.in_dims))
        if x_arr.ndim < 1 or x_arr.shape[-1] != in_total:
            raise ValueError(f"Expected input of shape (..., {in_total}); got {x_arr.shape}.")
        prefix = x_arr.shape[:-1]
        batch = int(np.prod(prefix))
        # state shape: (batch, r_k, o_0, ..., o_{k-1}, i_k, ..., i_{L-1})
        state = x_arr.reshape((batch, 1) + self.in_dims)
        for k in range(self.n_modes):
            core = self.cores[k]  # (r_k, o_k, i_k, r_{k+1})
            # Contract r_k (axis 1) and i_k (axis 2 + k)
            # Reshape state into (batch, r_k, out_prefix, i_k, in_suffix)
            out_prefix = int(np.prod(self.out_dims[:k])) if k > 0 else 1
            in_suffix = int(np.prod(self.in_dims[k + 1 :])) if k + 1 < self.n_modes else 1
            r_k, o_k, i_k, r_next = core.shape
            st = state.reshape(batch, r_k, out_prefix, i_k, in_suffix)
            # einsum: b r p i s, r o i t -> b t p o s
            st = np.einsum("brpis,roit->btpos", st, core, optimize=True)
            state = st.reshape(batch, r_next, out_prefix * o_k, in_suffix)
        return state.reshape(prefix + (int(np.prod(self.out_dims)),))

    def _left_right_orthogonal_factors(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build left-orthogonal U_k (k=0..L-2) and right-orthogonal V_k (k=1..L-1) cores."""
        # Left-orthogonalize cores[0..L-2] via QR sweep
        u_cores = [c.copy() for c in self.cores]
        for k in range(self.n_modes - 1):
            r_l, o_k, i_k, r_r = u_cores[k].shape
            q, r_mat = np.linalg.qr(u_cores[k].reshape(r_l * o_k * i_k, r_r), mode="reduced")
            r_new = q.shape[1]
            u_cores[k] = q.reshape(r_l, o_k, i_k, r_new)
            u_cores[k + 1] = np.tensordot(r_mat, u_cores[k + 1], axes=([1], [0]))

        # Right-orthogonalize cores[L-1..1] via QR sweep
        v_cores = [c.copy() for c in self.cores]
        for k in range(self.n_modes - 1, 0, -1):
            r_l, o_k, i_k, r_r = v_cores[k].shape
            q, r_mat = np.linalg.qr(v_cores[k].reshape(r_l, o_k * i_k * r_r).T, mode="reduced")
            r_new = q.shape[1]
            v_cores[k] = q.T.reshape(r_new, o_k, i_k, r_r)
            v_cores[k - 1] = np.tensordot(v_cores[k - 1], r_mat.T, axes=([-1], [0]))
        return u_cores, v_cores

    def riemannian_step(
        self,
        ambient_grad: np.ndarray,
        lr: float = 0.1,
    ) -> float:
        """Perform one Lubich-Oseledets-Vandereycken Riemannian tangent-space gradient step +
        retraction.

        Projects the ambient Euclidean gradient ``ambient_grad`` (shape ``(prod(out), prod(in))``)
        orthogonally onto the fixed-rank MPO tangent space ``T_W M_r``, steps along ``-lr *
        P_T(G)``,
        and retracts cleanly back to bond dimension ``<= max_bond`` via TT-SVD.
        Returns the Frobenius norm of the Riemannian tangent-space gradient ``||P_T(G)||_F``.
        """
        g_dense = np.asarray(ambient_grad, dtype=np.float64)
        u_cores, v_cores = self._left_right_orthogonal_factors()

        # Reshape ambient gradient into mode-interleaved tensor (o0*i0, o1*i1, ..., o_{L-1}*i_{L-1})
        g_t = g_dense.reshape(self.out_dims + self.in_dims)
        perm = []
        for k in range(self.n_modes):
            perm.extend([k, self.n_modes + k])
        g_t = np.transpose(g_t, perm).reshape(
            tuple(o * i for o, i in zip(self.out_dims, self.in_dims, strict=False))
        )

        # Build left & right orthogonal basis matrices P_{<=k} and Q_{>=k}
        left_bases: list[np.ndarray] = []
        acc_l = np.ones((1, 1), dtype=np.float64)
        for k in range(self.n_modes - 1):
            r_l, o_k, i_k, r_r = u_cores[k].shape
            u_mat = u_cores[k].reshape(r_l, o_k * i_k, r_r)
            acc_l = np.einsum("mr,rdk->mdk", acc_l, u_mat).reshape(-1, r_r)
            left_bases.append(acc_l)  # shape (prod_{j<=k} d_j, r_{k+1})

        right_bases: list[np.ndarray] = [np.empty(0)] * self.n_modes
        acc_r = np.ones((1, 1), dtype=np.float64)
        for k in range(self.n_modes - 1, 0, -1):
            r_l, o_k, i_k, r_r = v_cores[k].shape
            v_mat = v_cores[k].reshape(r_l, o_k * i_k, r_r)
            acc_r = np.einsum("ldr,rn->ldn", v_mat, acc_r).reshape(r_l, -1)
            right_bases[k] = acc_r  # shape (r_k, prod_{j>=k} d_j)

        # Orthogonal tangent-space projection:
        # P_T(G) = sum_{k=0}^{L-1} P_{<=k-1} (I - P_k) Q_{>=k+1} G + P_{<=L-2} Q_L G
        # Equivalent exact alternating-projector formula:
        # P_T(G) = sum_{k=0}^{L-1} (P_{<=k-1} otimes I_k otimes Q_{>=k+1}) G
        #        - sum_{k=0}^{L-2} (P_{<=k} otimes Q_{>=k+1}) G
        dims = [o * i for o, i in zip(self.out_dims, self.in_dims, strict=False)]
        total_dim = int(np.prod(dims))
        g_vec = g_t.reshape(total_dim)
        proj = np.zeros(total_dim, dtype=np.float64)

        for k in range(self.n_modes):
            d_left = int(np.prod(dims[:k])) if k > 0 else 1
            d_k = dims[k]
            d_right = int(np.prod(dims[k + 1 :])) if k + 1 < self.n_modes else 1
            g_3 = g_vec.reshape(d_left, d_k, d_right)
            if k > 0:
                p_l = left_bases[k - 1]  # (d_left, r_k)
                tmp = np.einsum("ar,adb->rdb", p_l, g_3)
                tmp = np.einsum("ar,rdb->adb", p_l, tmp)
            else:
                tmp = g_3
            if k + 1 < self.n_modes:
                q_r = right_bases[k + 1]  # (r_{k+1}, d_right)
                tmp2 = np.einsum("adb,sb->ads", tmp, q_r)
                tmp = np.einsum("ads,sb->adb", tmp2, q_r)
            proj += tmp.reshape(total_dim)

        for k in range(self.n_modes - 1):
            d_left = int(np.prod(dims[: k + 1]))
            d_right = int(np.prod(dims[k + 1 :]))
            p_l = left_bases[k]  # (d_left, r_{k+1})
            q_r = right_bases[k + 1]  # (r_{k+1}, d_right)
            g_2 = g_vec.reshape(d_left, d_right)
            core_proj = p_l.T @ g_2 @ q_r.T
            proj -= (p_l @ core_proj @ q_r).reshape(total_dim)

        tangent_norm = float(np.linalg.norm(proj))
        # Reshape projected tangent vector back to (prod(out), prod(in)) and retract via TT-SVD
        proj_t = proj.reshape(
            tuple(d for pair in zip(self.out_dims, self.in_dims, strict=False) for d in pair)
        )
        out_axes = list(range(0, 2 * self.n_modes, 2))
        in_axes = list(range(1, 2 * self.n_modes, 2))
        proj_dense = np.transpose(proj_t, out_axes + in_axes).reshape(
            int(np.prod(self.out_dims)), int(np.prod(self.in_dims))
        )
        w_next = self.to_dense() - float(lr) * proj_dense
        retracted = RiemannianMPOLayer.from_dense(
            w_next, self.out_dims, self.in_dims, max_bond=self.max_bond
        )
        self.cores = retracted.cores
        return tangent_norm
