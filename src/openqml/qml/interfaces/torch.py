"""PyTorch quantum modules with native autodiff and external first-order transforms."""

from __future__ import annotations

import math

try:
    import torch
    from torch import nn
except ImportError as exc:
    from ...errors import MissingDependencyError

    raise MissingDependencyError(
        'Cannot load PyTorch. Run: python -m pip install "openqml[torch]".'
    ) from exc

from ...errors import ValidationError
from ...sim.dense import _checkpoint_interval, expectations
from ._spec import (
    LayerSpecMixin,
    admit_native_execution,
    broadcast_batch_shape,
    default_layer_backend,
    prepare_execution,
    prepare_gradients,
    prepare_layer,
    prepare_readout,
    resolve_gradient_method,
)
from ._torch_ad import ExternalQuantumFunction as _ExternalQuantumFunction
from ._torch_channels import ChannelLayer as ChannelLayer
from ._torch_deep import QuantumDeepNetwork as QuantumDeepNetwork
from ._torch_hybrid import HyperQuantumAdapter as HyperQuantumAdapter
from ._torch_hybrid import IQPQuantumLayer as IQPQuantumLayer
from ._torch_hybrid import _quantum_precision
from ._torch_lindblad import LindbladLayer as LindbladLayer
from ._torch_network import HybridNetwork as HybridNetwork
from ._torch_network import NetworkTrainer as NetworkTrainer
from ._torch_training import HybridTrainer as HybridTrainer

__all__ = (
    "ChannelLayer",
    "HybridNetwork",
    "HybridTrainer",
    "HyperQuantumAdapter",
    "IQPQuantumLayer",
    "LindbladLayer",
    "NativePennyLaneLayer",
    "NetworkTrainer",
    "QuantumAdapter",
    "QuantumConv2d",
    "QuantumDeepNetwork",
    "QuantumLayer",
)


@torch._dynamo.disable
def _external_forward(layer, inputs, weights):
    if layer.gradient_method == "batched-shift" and (
        (torch.is_grad_enabled() and (inputs.requires_grad or weights.requires_grad))
        or torch._C._are_functorch_transforms_active()
        or any(
            torch.autograd.forward_ad.unpack_dual(value).tangent is not None
            for value in (inputs, weights)
        )
    ):
        from ._torch_stencil import BatchedShiftFunction

        return BatchedShiftFunction.apply(inputs, weights, layer)[0]
    return _ExternalQuantumFunction.apply(inputs, weights, layer)


class QuantumLayer(LayerSpecMixin, nn.Module):
    """Trainable (..., n_inputs) -> (..., n_observables) circuit.

    Use matching input/weight devices. optimize=True preserves source ownership;
    circuit holds executable IR and optimization holds the pass report.
    gradient_method='auto' retains native autodiff or numerical parameter shifts.
    NumPy unitary simulation also supports explicit first-order adjoint gradients.
    External backends support torch.func jvp/vjp, jacfwd/jacrev and vmap. Products
    stream without a full Jacobian; nonlinear higher derivatives require native
    PyTorch execution.
    gradient_method='batched-shift' packs primal and derivatives together,
    retaining a memory-admitted explicit Jacobian for the current forward call.
    reduce_readout=True compacts the declared unitary readout cone; readout_plan
    records provenance, while to_spec()/checkpoint() retain the full source.
    execution_method='pauli' compiles exact real expectation arithmetic with
    pauli_options growth limits; native autodiff retains higher derivatives.
    execution_method='planned' factors readouts and selects exact local engines;
    execution_plan exposes choices, provenance and bounded reference checks.
    """

    def __init__(
        self,
        circuit,
        input_parameters,
        weight_parameters,
        observables=None,
        *,
        dtype=None,
        device=None,
        init_scale=0.1,
        max_qubits=None,
        max_memory_mb=None,
        backend=None,
        batch_chunk_size=None,
        checkpoint_interval=None,
        gradient_chunk_size=64,
        gradient_method="auto",
        max_branches=None,
        optimize=False,
        optimization_options=None,
        reduce_readout=False,
        execution_method="auto",
        pauli_options=None,
        planning_options=None,
        tensor_options=None,
    ):
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        from ...compute.kernel import resolve_branch_limit
        from ...ir.core import integer

        max_branches = resolve_branch_limit(max_branches, max_memory_mb)
        self.source_circuit = circuit
        (
            self.input_parameters,
            self.weight_parameters,
            self.observables,
            circuit,
            self.optimization,
        ) = prepare_layer(
            circuit,
            input_parameters,
            weight_parameters,
            observables,
            optimize=optimize,
            optimization_options=optimization_options,
        )
        self.source_observables = self.observables
        self.num_outputs = len(self.observables)
        backend = default_layer_backend(
            circuit,
            self.observables,
            backend,
            "torch",
            gradient_chunk_size=integer(gradient_chunk_size, "gradient_chunk_size", 2),
            gradient_method=gradient_method,
            native_contract=reduce_readout
            or execution_method != "auto"
            or checkpoint_interval is not None,
            limits={
                "max_qubits": max_qubits,
                "max_memory_mb": max_memory_mb,
                "max_branches": max_branches,
            },
        )
        circuit, self.observables, self.readout_plan = prepare_readout(
            circuit, self.observables, enabled=reduce_readout, backend=backend
        )
        self.execution_method = execution_method
        self.execution_plan = prepare_execution(
            circuit,
            self.observables,
            method=execution_method,
            options=pauli_options,
            planning_options=planning_options,
            backend=backend,
            limits={
                "max_qubits": max_qubits,
                "max_memory_mb": max_memory_mb,
                "max_branches": max_branches,
            },
            checkpoint_interval=checkpoint_interval,
            tensor_options=tensor_options,
        )
        self.pauli_plan = self.execution_plan if execution_method == "pauli" else None
        self.checkpoint_interval = _checkpoint_interval(circuit, backend, checkpoint_interval)
        self.execution_plan = admit_native_execution(
            circuit,
            self.observables,
            self.execution_plan,
            backend=backend,
            method=execution_method,
            limits={
                "max_qubits": max_qubits,
                "max_memory_mb": max_memory_mb,
                "max_branches": max_branches,
            },
            checkpoint=self.checkpoint_interval,
        )
        self.execution_backend = backend
        self.batch_chunk_size = (
            None if batch_chunk_size is None else integer(batch_chunk_size, "batch_chunk_size", 1)
        )

        self.gradient_chunk_size = integer(gradient_chunk_size, "gradient_chunk_size", 2)
        self.circuit = circuit
        self._active_parameters = frozenset(
            circuit.parameters
            if self.execution_plan is None
            else self.execution_plan.active_parameters
        )
        self._has_removed_parameters = len(self._active_parameters) < len(
            self.input_parameters + self.weight_parameters
        )
        self.limits = {
            "max_qubits": max_qubits,
            "max_memory_mb": max_memory_mb,
            "max_branches": max_branches,
        }
        if self.checkpoint_interval is not None:
            self.limits["checkpoint_interval"] = self.checkpoint_interval
        self.gradient_method = resolve_gradient_method(
            circuit, backend, gradient_method, self.limits
        )
        self.adjoint_plan, self.shift_plan = prepare_gradients(self)
        dtype = torch.get_default_dtype() if dtype is None else dtype
        if dtype not in {torch.float32, torch.float64}:
            raise ValidationError("QuantumLayer requires float32 or float64 weights.")
        from ...ir.parameters import real as _real

        init_scale = _real(init_scale)
        if init_scale < 0:
            raise ValidationError("init_scale must be nonnegative.")
        self.weights = nn.Parameter(
            torch.randn(len(self.weight_parameters), dtype=dtype, device=device) * init_scale
        )
        self._prepare_constants(self.weights)

    def _prepare_constants(self, like, *, device=None):
        from ...sim.pauli_transfer import PauliTransferPlan

        if isinstance(self.execution_plan, PauliTransferPlan):
            dtype = torch.float32 if like.dtype in (torch.float16, torch.bfloat16) else like.dtype
            if device is not None or dtype != like.dtype:
                like = like.new_empty((), device=device, dtype=dtype)
            self.execution_plan.prepare_torch(like)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._prepare_constants(self.weights)
        return self

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.execution_backend not in {"torch", "jax"}:
            self.adjoint_plan, self.shift_plan = prepare_gradients(self)
        weights = self._parameters.get("weights") if "_parameters" in self.__dict__ else None
        if weights is not None:
            self._prepare_constants(weights)

    @classmethod
    def from_checkpoint(cls, checkpoint, **kwargs):
        """Restore a module; dtype/device overrides explicitly select the destination."""
        from ..layers import LayerCheckpoint

        if not isinstance(checkpoint, LayerCheckpoint):
            raise ValidationError("Expected a LayerCheckpoint.")
        if kwargs.get("dtype") is None:
            kwargs["dtype"] = getattr(torch, checkpoint.dtype)
        layer = cls.from_spec(checkpoint.spec, **kwargs)
        return layer.load_checkpoint(checkpoint, allow_cast=True)

    def load_checkpoint(self, checkpoint, *, allow_cast=False):
        """Copy weights in place after full configuration and precision checks."""
        from ..layers import LayerCheckpoint
        from ._spec import checkpoint_values

        if type(allow_cast) is not bool or not isinstance(checkpoint, LayerCheckpoint):
            raise ValidationError("Use a LayerCheckpoint and boolean allow_cast.")
        dtype = str(self.weights.dtype).removeprefix("torch.")
        if not allow_cast and dtype != checkpoint.dtype:
            raise ValidationError("Checkpoint precision differs; set allow_cast=True explicitly.")
        values = checkpoint_values(checkpoint, self.to_spec(), dtype)
        # Validate the complete checkpoint before changing a caller-owned parameter.
        with torch.no_grad():
            self.weights.copy_(
                torch.as_tensor(values, dtype=self.weights.dtype, device=self.weights.device)
            )
        return self

    def forward(self, inputs):
        return self.functional(self.weights, inputs)

    def _initialize_identity_blocks(self, pairs):
        with torch.no_grad():
            for forward, reverse in pairs:
                self.weights[reverse] = -self.weights[forward]
        return self

    def _initialize_quantum_template(self, pairs, constants):
        self._initialize_identity_blocks(pairs)
        with torch.no_grad():
            for index, value in constants:
                self.weights[index] = value
        return self

    @_quantum_precision
    def functional(self, weights, inputs):
        """Evaluate explicit (..., n_weights) weights without changing module parameters.

        Leading weight/input dimensions broadcast. This supports classical weight
        generators, parameter sharing and ensembles in the same autograd graph.
        """
        if (
            not isinstance(weights, torch.Tensor)
            or weights.ndim < 1
            or weights.shape[-1] != len(self.weight_parameters)
        ):
            raise ValidationError(f"Expected weight shape (..., {len(self.weight_parameters)}).")
        if weights.dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
            raise ValidationError("Weights must use a floating-point dtype.")
        if (
            not isinstance(inputs, torch.Tensor)
            or inputs.ndim < 1
            or inputs.shape[-1] != len(self.input_parameters)
        ):
            raise ValidationError(f"Expected input shape (..., {len(self.input_parameters)}).")
        if inputs.device != weights.device:
            raise ValidationError("Inputs and layer weights must share a device.")
        if inputs.dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
            raise ValidationError("Inputs must use a floating-point dtype.")
        output_dtype = inputs.dtype
        compute_dtype = torch.promote_types(weights.dtype, inputs.dtype)
        if compute_dtype in (torch.float16, torch.bfloat16):
            compute_dtype = torch.float32
        computation_weights = weights.to(dtype=compute_dtype)
        inputs = inputs.to(dtype=compute_dtype)
        shape = broadcast_batch_shape(computation_weights, inputs)
        import math

        # reshape(-1, 0) is ambiguous; compute row count from the batch dimensions.
        count = math.prod(shape)
        if count == 0:
            return (
                torch.zeros(
                    (*shape, len(self.observables)), dtype=inputs.dtype, device=inputs.device
                )
                + (inputs * 0).square().sum()
                + (computation_weights * 0).square().sum()
            ).to(output_dtype)
        if self.batch_chunk_size is not None and count > self.batch_chunk_size:
            flat = inputs.expand(shape + (len(self.input_parameters),)).reshape(
                count, len(self.input_parameters)
            )
            flat_weights = computation_weights.expand(
                shape + (len(self.weight_parameters),)
            ).reshape(count, len(self.weight_parameters))
            # Each call owns at most one chunk of simulator states. Autograd
            # retains the required activations and accumulates shared weights.
            return (
                torch.cat(
                    [
                        self.functional(w, x)
                        for w, x in zip(
                            flat_weights.split(self.batch_chunk_size),
                            flat.split(self.batch_chunk_size),
                            strict=True,
                        )
                    ],
                    dim=0,
                )
                .reshape(*shape, len(self.observables))
                .to(output_dtype)
            )
        if self.execution_backend != "torch":
            return _external_forward(self, inputs, computation_weights).to(output_dtype)
        bindings = {
            name: inputs[..., i]
            for i, name in enumerate(self.input_parameters)
            if name in self._active_parameters
        }
        bindings.update(
            (name, computation_weights[..., i])
            for i, name in enumerate(self.weight_parameters)
            if name in self._active_parameters
        )
        result = (
            self.execution_plan.evaluate(
                bindings, backend="torch", like=computation_weights, batch_shape=shape
            )
            if self.execution_plan is not None
            else expectations(
                self.circuit,
                self.observables,
                bindings,
                backend="torch",
                like=computation_weights,
                batch_shape=shape,
                **self.limits,
            )
        )
        removed = self._has_removed_parameters
        if removed or not self.input_parameters:
            # Multiply before squaring: finite unused values cannot overflow.
            # Quadratic zero retains a graph for second-order autodiff as well.
            result = result + (inputs * 0).square().sum(-1, keepdim=True)
        if removed or not self.weight_parameters:
            result = result + (computation_weights * 0).square().sum(-1, keepdim=True)
        return result.to(output_dtype)

    def jvp(self, weights, inputs, weight_tangent, input_tangent):
        """Return ``(primal, directional_derivative)`` via native forward-mode ``torch.func.jvp``.

        Mirrors ``openqml.qml.interfaces.jax.QuantumLayer.jvp`` for exact cross-framework
        forward-mode AD parity without materializing the full Jacobian.
        """
        if not isinstance(weights, torch.Tensor) or not isinstance(inputs, torch.Tensor):
            raise ValidationError("weights and inputs must be torch.Tensor instances.")
        if not isinstance(weight_tangent, torch.Tensor) or not isinstance(
            input_tangent, torch.Tensor
        ):
            raise ValidationError(
                "weight_tangent and input_tangent must be torch.Tensor instances."
            )
        if weight_tangent.shape != weights.shape or input_tangent.shape != inputs.shape:
            raise ValidationError("JVP tangent shapes must match weights and inputs.")
        return torch.func.jvp(
            self.functional,
            (weights, inputs),
            (
                weight_tangent.to(dtype=weights.dtype, device=weights.device),
                input_tangent.to(dtype=inputs.dtype, device=inputs.device),
            ),
        )

    def value_and_grad(self, weights, inputs, *, loss_fn=None):
        """Return ``(loss_value, (grad_weights, grad_inputs))`` in a single native autograd pass."""
        with torch.enable_grad():
            w = weights.detach().requires_grad_(True)
            x = inputs.detach().requires_grad_(True)
            out = self.functional(w, x)
            loss = out.sum() if loss_fn is None else loss_fn(out)
            gw, gx = torch.autograd.grad(loss, (w, x), create_graph=False)
        return loss.detach(), (gw, gx)

    def hvp(self, weights, inputs, weight_tangent, *, loss_fn=None):
        """Compute exact Hessian-vector product ``H_w @ weight_tangent`` in O(1) backward passes.

        Uses Pearlmutter's reverse-over-reverse trick with ``create_graph=True``, never
        materializing the ``(P, P)`` Hessian matrix. Suitable for Newton-CG, trust-region,
        and second-order quantum-classical meta-learning.
        """
        if not isinstance(weights, torch.Tensor) or not isinstance(weight_tangent, torch.Tensor):
            raise ValidationError("weights and weight_tangent must be torch.Tensor instances.")
        if weight_tangent.shape != weights.shape:
            raise ValidationError("weight_tangent shape must match weights.")
        with torch.enable_grad():
            w = weights.detach().requires_grad_(True)
            v = weight_tangent.detach().to(dtype=w.dtype, device=w.device)
            out = self.functional(w, inputs)
            loss = out.sum() if loss_fn is None else loss_fn(out)
            (gw,) = torch.autograd.grad(loss, (w,), create_graph=True)
            (hv,) = torch.autograd.grad((gw * v).sum(), (w,), create_graph=False)
        return hv

    def jacobian(self, weights, inputs):
        """Compute exact weight Jacobian ``d(functional(weights, inputs))/d(weights)`` via
        ``torch.func.jacrev``.
        """
        if not isinstance(weights, torch.Tensor) or not isinstance(inputs, torch.Tensor):
            raise ValidationError("weights and inputs must be torch.Tensor instances.")
        return torch.func.jacrev(lambda w: self.functional(w, inputs))(weights)

    def gauss_newton_vp(self, weights, inputs, weight_tangent):
        """Compute exact PSD Gauss-Newton matrix-vector product ``(J_w^T J_w) @ weight_tangent``.

        Uses forward-mode ``jvp`` followed by reverse-mode ``vjp`` (no Jacobian materialization),
        providing a guaranteed positive semi-definite curvature operator for second-order
        quantum-classical natural/Gauss-Newton optimization.
        """
        if not isinstance(weights, torch.Tensor) or not isinstance(weight_tangent, torch.Tensor):
            raise ValidationError("weights and weight_tangent must be torch.Tensor instances.")
        if weight_tangent.shape != weights.shape:
            raise ValidationError("weight_tangent shape must match weights.")
        with torch.enable_grad():
            w = weights.detach().requires_grad_(True)
            v = weight_tangent.detach().to(dtype=w.dtype, device=w.device)
            _, jv = torch.func.jvp(lambda ww: self.functional(ww, inputs), (w,), (v,))
            out = self.functional(w, inputs)
            (gn_v,) = torch.autograd.grad(out, (w,), grad_outputs=jv.detach(), create_graph=False)
        return gn_v

    def hessian(self, weights, inputs, *, loss_fn=None):
        """
        Compute exact symmetrized ``(*w.shape, *w.shape)`` Hessian tensor w.r.t. weights via
        ``torch.func.hessian``.
        """
        if not isinstance(weights, torch.Tensor) or not isinstance(inputs, torch.Tensor):
            raise ValidationError("weights and inputs must be torch.Tensor instances.")
        w = weights.detach()

        def _scalar(ww):
            out = self.functional(ww, inputs)
            return out.sum() if loss_fn is None else loss_fn(out)

        if w.numel() == 0:
            val = _scalar(w)
            if not isinstance(val, torch.Tensor) or val.ndim != 0:
                raise ValidationError("loss_fn must return a scalar torch.Tensor.")
            return torch.zeros((*w.shape, *w.shape), dtype=w.dtype, device=w.device)

        h_mat = torch.func.hessian(_scalar)(w)
        perm = tuple(range(w.ndim, 2 * w.ndim)) + tuple(range(w.ndim))
        return 0.5 * (h_mat + h_mat.permute(perm))

    def gauss_newton_matrix(self, weights, inputs):
        """
        Compute exact PSD Gauss-Newton curvature matrix ``J_w^T @ J_w`` of shape ``(N_w, N_w)``.
        """
        jac = self.jacobian(weights, inputs)
        n_w = int(weights.numel())
        n_out = math.prod(jac.shape[: jac.ndim - weights.ndim])
        j_flat = jac.reshape(n_out, n_w)
        g_mat = j_flat.T @ j_flat
        return 0.5 * (g_mat + g_mat.T)

    def extra_repr(self):
        return (
            f"qubits={self.circuit.num_qubits}, inputs={len(self.input_parameters)}, "
            f"weights={len(self.weight_parameters)}, outputs={len(self.observables)}"
        )


class NativePennyLaneLayer(nn.Module):
    """Keep the native QNode, templates, devices/readouts and its own autodiff graph."""

    def __init__(self, qnode, weight_shapes, *, init_method=None):
        super().__init__()
        from ...interop.adapters._common import dependency

        qml = dependency("pennylane", "pennylane")
        self.native = qml.qnn.TorchLayer(qnode, weight_shapes, init_method=init_method)

    def forward(self, inputs):
        return self.native(inputs)


class QuantumAdapter(nn.Module):
    """Residual feature adapter for MLP/CNN/Transformer tensors (..., embedding_dim)."""

    def __init__(self, features, *, num_qubits=4, depth=2, dtype=None, device=None, backend=None):
        super().__init__()
        from ...ir.core import integer

        features = integer(features, "features", 1)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = nn.Linear(features, num_qubits, dtype=dtype, device=device)
        self.quantum = QuantumLayer.hardware_efficient(
            num_qubits, depth, dtype=dtype, device=device, backend=backend
        )
        self.projection = nn.Linear(num_qubits, features, dtype=dtype, device=device)
        nn.init.normal_(self.projection.weight, std=0.01)
        nn.init.zeros_(self.projection.bias)

    def forward(self, inputs):
        encoded = self.encoder(inputs.to(dtype=self.encoder.weight.dtype))
        quantum = self.quantum(torch.tanh(encoded))
        return (inputs + self.projection(quantum.to(dtype=self.projection.weight.dtype))).to(
            inputs.dtype
        )


class QuantumConv2d(nn.Module):
    """Trainable image-patch encoder -> shared quantum circuit -> channel projection.

    Accepts the PyTorch (N, C, H, W) convention. patch_chunk_size bounds the
    quantum state batch for large images without evaluating patches one by one.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=2,
        *,
        stride=2,
        padding=0,
        num_qubits=4,
        depth=2,
        patch_chunk_size=128,
        dtype=None,
        device=None,
        backend=None,
        max_memory_mb=None,
    ):
        super().__init__()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        from ...ir.core import integer

        self.in_channels = integer(in_channels, "in_channels", 1)
        self.out_channels = integer(out_channels, "out_channels", 1)
        self.kernel_size = integer(kernel_size, "kernel_size", 1)
        self.stride = integer(stride, "stride", 1)
        self.padding = integer(padding, "padding")
        self.patch_chunk_size = integer(patch_chunk_size, "patch_chunk_size", 1)
        self.encoder = nn.Linear(
            in_channels * kernel_size**2, num_qubits, dtype=dtype, device=device
        )
        self.quantum = QuantumLayer.hardware_efficient(
            num_qubits,
            depth,
            dtype=dtype,
            device=device,
            backend=backend,
            max_memory_mb=max_memory_mb,
        )
        self.projection = nn.Linear(num_qubits, out_channels, dtype=dtype, device=device)

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValidationError(f"Expected image shape (N, {self.in_channels}, H, W).")
        height = (inputs.shape[-2] + 2 * self.padding - self.kernel_size) // self.stride + 1
        width = (inputs.shape[-1] + 2 * self.padding - self.kernel_size) // self.stride + 1
        if min(height, width) < 1:
            raise ValidationError("The convolution kernel is larger than the padded input.")
        patches = nn.functional.unfold(
            inputs, self.kernel_size, padding=self.padding, stride=self.stride
        ).transpose(1, 2)
        flat = patches.reshape(-1, self.in_channels * self.kernel_size**2)
        encoded = torch.tanh(self.encoder(flat.to(dtype=self.encoder.weight.dtype)))
        chunks = [
            self.quantum(encoded[start : start + self.patch_chunk_size])
            for start in range(0, encoded.shape[0], self.patch_chunk_size)
        ]
        quantum = torch.cat(chunks, dim=0) if chunks else self.quantum(encoded)
        projected = self.projection(quantum.to(dtype=self.projection.weight.dtype)).reshape(
            inputs.shape[0], height * width, self.out_channels
        )
        autocast_active = (
            inputs.dtype != torch.float64
            and inputs.device.type in {"cpu", "cuda"}
            and torch.is_autocast_enabled(inputs.device.type)
        )
        target_dtype = (
            torch.get_autocast_dtype(inputs.device.type) if autocast_active else inputs.dtype
        )
        return (
            projected.transpose(1, 2)
            .reshape(inputs.shape[0], self.out_channels, height, width)
            .to(target_dtype)
        )


def __getattr__(name):
    """Expose native PyTorch APIs alongside OpenQML layers through one import."""
    return getattr(torch, name)


def __dir__():
    return sorted(set(globals()) | set(dir(torch)))
