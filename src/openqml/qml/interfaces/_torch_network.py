"""PyTorch ownership and training for the shared hybrid architecture program."""

import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from threading import RLock

import torch
from torch import nn

from ...compute._distributed import DistributedTensorPlan, Interconnect
from ...compute._norms import global_norm
from ...compute.kernel import _torch_checkpointing
from ...errors import ValidationError
from ...runtime.backends import get_backend
from ...runtime.environment import _distributed_rank_device
from ...runtime.scheduler import CostAwareBackend, PriorityBackend
from ..architecture import HybridArchitecture
from ..execution import (
    _RESERVED_NETWORK,
    _inference_workload,
    _reserved_network,
    reserve_native_cost,
)
from ..training import DepthSchedule, _batch_rows, select_network_input
from ._torch_training import HybridTrainer, _atomic_save, _leaves


def _cuda_target(route, device):
    configured = getattr(route._backend, "device", None)
    if configured is not None and str(configured).startswith("cuda"):
        return torch.device(configured)
    return (
        device
        if device is not None and torch.device(device).type == "cuda"
        else torch.device("cuda")
    )


class _QuantumExecution:
    def __init__(
        self,
        architecture,
        index,
        *,
        backend="torch",
        target=None,
        dtype=torch.float32,
        device=None,
        mesh=None,
        interconnect=None,
        rank_weights=None,
    ):
        from .torch import QuantumLayer

        self.spec = architecture.cells[index].to_spec()
        self.target = target
        self.native_state = architecture.operator_specs[index].implementation.native_state
        if self.native_state:
            from ._channel_execution import ChannelExecution

            if mesh is not None:
                raise ValidationError("Explicit density carries do not support tensor meshes.")
            if isinstance(backend, PriorityBackend):
                route = backend.plan(
                    self.spec.circuit,
                    observables=self.spec.observables,
                    allowed_devices=("GPU", "CPU"),
                )
                self.target = _cuda_target(route, device) if route.device == "GPU" else "cpu"
            elif not isinstance(backend, str) or backend not in {"torch", "cpu", "gpu"}:
                raise ValidationError(
                    "Density carry requires native Torch execution; "
                    "export an unroll for QPU execution."
                )
            elif backend in {"cpu", "gpu"}:
                self.target = (
                    "cpu"
                    if backend == "cpu"
                    else (
                        device
                        if device is not None and torch.device(device).type == "cuda"
                        else "cuda"
                    )
                )
            self.layer = ChannelExecution(architecture.cells[index], "torch", self.target)
            self.external, self.distributed = False, False
            return
        self.distributed = mesh is not None and not self.spec.circuit.has_effects
        self.external = not (isinstance(backend, str) and backend == "torch")
        if self.distributed:
            if architecture.native_execution not in {"auto", "tensor-network"}:
                raise ValidationError("A pinned tensor mesh requires tensor-network execution.")
            self.plan = DistributedTensorPlan(
                self.spec.circuit,
                self.spec.observables,
                mesh.size(),
                interconnect,
                max_memory_mb=architecture.max_memory_mb,
                rematerialize=False,
                strategy=(
                    "tensor"
                    if rank_weights is None and all(n == 2 for n in mesh.mesh.shape)
                    else "slices"
                ),
                rank_weights=rank_weights,
            )
            self.mesh, self.layer = mesh, None
        else:
            # The network's ParameterDict is the sole parameter owner. The
            # execution view receives explicit weights and owns no duplicate
            # quantum Parameter or optimizer state. Preserve caller RNG state.
            execution_device = target if target is not None else device
            placement = None if execution_device is None else torch.device(execution_device)
            devices = []
            if placement is not None and placement.type == "cuda":
                devices = [
                    torch.cuda.current_device() if placement.index is None else placement.index
                ]
            layer_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            with torch.random.fork_rng(devices=devices):
                self.layer = QuantumLayer.from_spec(
                    self.spec,
                    backend=backend,
                    dtype=layer_dtype,
                    device=execution_device,
                    max_memory_mb=architecture.max_memory_mb,
                    execution_method="auto" if self.external else architecture.native_execution,
                    tensor_options={"reuse_intermediates": True, "optimizer": "portfolio"}
                    if not self.external and architecture.native_execution == "tensor-network"
                    else None,
                )
            del self.layer._parameters["weights"]

    def __call__(self, weights, inputs, **scan_options):
        if self.native_state:
            return self.layer(weights, inputs, **scan_options)
        output_device, output_dtype = inputs.device, inputs.dtype
        if self.distributed:
            inputs = inputs.to(dtype=weights.dtype)
            bindings = {name: inputs[..., i] for i, name in enumerate(self.spec.input_parameters)}
            bindings.update(
                {name: weights[..., i] for i, name in enumerate(self.spec.weight_parameters)}
            )
            from contextlib import nullcontext

            device = inputs.device.type
            with (
                torch.autocast(device, enabled=False)
                if device in {"cpu", "cuda"}
                else nullcontext()
            ):
                return self.plan.evaluate(bindings, mesh=self.mesh, like=weights).to(output_dtype)
        if self.target is not None:
            weights, inputs = weights.to(self.target), inputs.to(self.target)
        return self.layer.functional(weights, inputs).to(device=output_device, dtype=output_dtype)

    def refresh_constants(self, like):
        if not self.distributed and not self.native_state:
            self.layer._prepare_constants(like, device=self.target)


class _QuantumHookHandle:
    def __init__(self, hooks_map, param_name, hook):
        self._hooks_map = hooks_map
        self._param_name = param_name
        self._hook = hook

    def remove(self):
        hooks = self._hooks_map.get(self._param_name)
        if hooks is not None and self._hook in hooks:
            hooks.remove(self._hook)
            if not hooks:
                self._hooks_map.pop(self._param_name, None)


class HybridNetwork(nn.Module):
    """One stable parameter tree, adaptive projections and executable quantum cells."""

    def __init__(
        self,
        architecture,
        *,
        dtype=None,
        device=None,
        active_depth=None,
        backend=None,
        tensor_mesh=None,
        interconnect=None,
        tensor_rank_weights=None,
    ):
        super().__init__()
        if not isinstance(architecture, HybridArchitecture):
            raise ValidationError("Provide a HybridArchitecture.")
        dtype = torch.get_default_dtype() if dtype is None else dtype
        if dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
            raise ValidationError("Hybrid model weights require a supported real floating dtype.")
        runtime = get_backend("auto") if backend is None or backend == "auto" else backend
        if tensor_mesh is not None:
            if isinstance(runtime, CostAwareBackend) and (
                runtime.ledger is not None
                or runtime.policy.require_profiles
                or any(
                    getattr(runtime.policy, name) is not None
                    for name in ("max_cost", "max_seconds", "max_rmse")
                )
            ):
                raise ValidationError(
                    "Pinned tensor meshes require caller-owned distributed cost accounting; "
                    "single-device automatic budget profiles cannot describe this execution."
                )
            if isinstance(interconnect, Mapping):
                try:
                    interconnect = Interconnect(**dict(interconnect))
                except TypeError as exc:
                    raise ValidationError("Supply the four calibrated interconnect rates.") from exc
            if not isinstance(interconnect, Interconnect):
                raise ValidationError(
                    "Tensor-parallel construction requires calibrated interconnect rates."
                )
            import torch.distributed as dist
            from torch.distributed.device_mesh import DeviceMesh

            if (
                not isinstance(tensor_mesh, DeviceMesh)
                or not dist.is_initialized()
                or tensor_mesh.get_coordinate() is None
                or not tensor_mesh.ndim
            ):
                raise ValidationError("The current rank must belong to an initialized tensor mesh.")
            if device is not None and torch.device(device).type != tensor_mesh.device_type:
                raise ValidationError("Parameter device type must match the tensor mesh.")
            groups = tuple(tensor_mesh.get_group(axis) for axis in range(tensor_mesh.ndim))
            device, _ = _distributed_rank_device(
                torch, dist, groups[0], tensor_mesh.device_type if device is None else device
            )
            for group in groups[1:]:
                _distributed_rank_device(torch, dist, group, device)
        else:
            if tensor_rank_weights is not None:
                raise ValidationError("tensor_rank_weights require an initialized tensor mesh.")
            device = torch.device(
                ("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
            )
        self.architecture = architecture
        self.values = nn.ParameterDict(
            {
                p.name: nn.Parameter(
                    architecture.initialize_one(
                        p.name,
                        lambda s: torch.randn(s, dtype=dtype, device=device),
                        lambda s, v: torch.full(s, v, dtype=dtype, device=device),
                        backend="torch",
                    )
                )
                for p in architecture.parameters
            }
        )
        depth = architecture.active(active_depth)
        device = next(iter(self.values.values())).device
        self.runtime = runtime
        self.tensor_mesh, self.interconnect = tensor_mesh, interconnect
        if tensor_mesh is not None:
            import torch.distributed as dist

            coordinate = tensor_mesh.get_coordinate()
            for axis in range(tensor_mesh.ndim):
                source = list(coordinate)
                source[axis] = 0
                source = int(tensor_mesh.mesh[tuple(source)])
                for parameter in self.values.values():
                    dist.broadcast(parameter.data, src=source, group=tensor_mesh.get_group(axis))
        pinned = "torch" if isinstance(self.runtime, CostAwareBackend) else self.runtime
        executions = tuple(
            _QuantumExecution(
                architecture,
                i,
                backend=pinned,
                dtype=dtype,
                device=device,
                mesh=tensor_mesh,
                interconnect=interconnect,
                rank_weights=tensor_rank_weights,
            )
            for i in range(architecture.depth)
        )
        self._routing = (depth, None, executions)
        self._routing_lock = RLock()
        self._route_keys = [None] * architecture.depth
        self._quantum_hooks = {}
        if isinstance(self.runtime, CostAwareBackend) and tensor_mesh is None:
            self.reschedule()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for execution in self._routing[2]:
            execution.refresh_constants(self.values["stem_weight"])
        return self

    @property
    def active_depth(self):
        return self._routing[0]

    @property
    def execution_plan(self):
        return self._routing[1]

    @property
    def _executions(self):
        return self._routing[2]

    def register_quantum_hook(self, param_name, hook):
        hooks_map = getattr(self, "_quantum_hooks", None)
        if hooks_map is None:
            hooks_map = {}
            self._quantum_hooks = hooks_map
        hooks_map.setdefault(param_name, []).append(hook)
        return _QuantumHookHandle(hooks_map, param_name, hook)

    def _quantum_block_entries(self):
        executions = self._executions
        entries = []
        for index, execution in enumerate(executions):
            prefix = f"block_{index}_"
            for descriptor in self.architecture.parameters:
                if descriptor.role == "quantum" and descriptor.name.startswith(prefix):
                    entries.append((descriptor.name, self.values[descriptor.name], execution))
        return entries

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_routing_lock", None)
        state.pop("_quantum_hooks", None)
        return state

    def __setstate__(self, state):
        if "_routing" not in state:
            state["_routing"] = (
                state.pop("active_depth"),
                state.pop("execution_plan"),
                tuple(state.pop("_executions")),
            )
        super().__setstate__(state)
        self._routing_lock = RLock()
        self._quantum_hooks = {}

    def activate_depth(self, depth, *, workload=None, metadata=None, microbatch_samples=None):
        depth = self.architecture.active(depth)
        with self._routing_lock:
            if depth != self.active_depth or workload is not None:
                self._reschedule(depth, workload, metadata, microbatch_samples)
        return self

    def reschedule(self, *, workload=None, metadata=None, microbatch_samples=None):
        with self._routing_lock:
            return self._reschedule(self.active_depth, workload, metadata, microbatch_samples)

    def _reschedule(self, depth, workload, metadata, microbatch_samples):
        _, previous, executions = self._routing
        if not isinstance(self.runtime, CostAwareBackend) or self.tensor_mesh is not None:
            self._routing = (depth, previous, executions)
            return previous
        plan = self.architecture.schedule(
            scheduler=self.runtime,
            workload=workload,
            active_depth=depth,
            metadata=metadata,
            microbatch_samples=microbatch_samples,
        )
        first = next(iter(self.values.values()))
        replacements, route_keys = list(executions), self._route_keys.copy()
        indices = self.architecture.execution_indices(depth)
        for index, stage in zip(indices, plan.stages, strict=True):
            cost = next(c.estimate for c in stage.candidates if c.backend == stage.backend)
            target = (
                None
                if stage.device == "QPU"
                else _cuda_target(stage, first.device)
                if stage.device == "GPU"
                else "cpu"
            )
            key = (
                stage.backend,
                stage.device,
                id(get_backend(stage.backend)),
                0 if cost is None else cost["shots"],
                None if cost is None else cost["source"],
                target,
            )
            if key == route_keys[index]:
                continue
            route_keys[index] = key
            backend = stage._backend if stage.device == "QPU" else "torch"
            replacements[index] = _QuantumExecution(
                self.architecture,
                index,
                backend=backend,
                target=target,
                dtype=first.dtype,
                device=first.device,
            )
        # Install only after the entire network has a feasible plan and all
        # views pass admission. Canonical Parameter objects never change.
        self._route_keys = route_keys
        self._routing = (depth, plan, tuple(replacements))
        return plan

    @torch._dynamo.disable
    def _settle_forward(self, inputs):
        with self._routing_lock:
            if _RESERVED_NETWORK.get() is not self:
                metadata = self.architecture.input_metadata(inputs)
                plan = self._reschedule(
                    self.active_depth, _inference_workload(self.runtime, metadata), metadata, None
                )
                reserve_native_cost(plan, self.runtime)
            return self._routing

    def forward(self, inputs, *, state=None, return_state=False):
        depth, _, executions = (
            self._settle_forward(inputs)
            if isinstance(self.runtime, CostAwareBackend) and self.runtime.ledger is not None
            else self._routing
        )

        def run(index, parameters, value, context):
            execution = executions[index]
            names = tuple(
                p.name for p in self.architecture.parameters if p.name.startswith(f"block_{index}_")
            )

            def block(x, *weights):
                local = dict(zip(names, weights, strict=True))
                hooks_map = getattr(self, "_quantum_hooks", None)
                evaluator = execution
                if hooks_map:
                    param_by_id = {
                        id(local[p_name]): p_name for p_name in names if p_name in hooks_map
                    }
                    if param_by_id:

                        def evaluator(
                            w,
                            x_in,
                            _exec=execution,
                            _hooks_map=hooks_map,
                            _by_id=param_by_id,
                            **scan_options,
                        ):
                            out = _exec(w, x_in, **scan_options)
                            p_name = _by_id.get(id(w))
                            if p_name is not None:
                                for hook in tuple(_hooks_map.get(p_name, ())):
                                    hook(x_in, out)
                            return out

                return self.architecture.block(
                    index, local, x, backend="torch", quantum_evaluator=evaluator, context=context
                )

            weights = tuple(parameters[name] for name in names)
            if (
                self.architecture.rematerialize
                and not execution.external
                and _torch_checkpointing(value)
            ):
                from torch.utils.checkpoint import checkpoint

                return checkpoint(
                    block, value, *weights, use_reentrant=False, preserve_rng_state=False
                )
            return block(value, *weights)

        # Dynamo on older Torch versions cannot iterate a ParameterDict.
        # Read the live parameters so sharded wrappers can replace their views.
        parameters = {spec.name: self.values[spec.name] for spec in self.architecture.parameters}
        return self.architecture.evaluate(
            parameters,
            inputs,
            backend="torch",
            active_depth=depth,
            block_runner=run,
            state=state,
            return_state=return_state,
        )

    def parameter_groups(self, *, lr=1e-3, quantum_lr=None, weight_decay=0):
        quantum_lr = lr if quantum_lr is None else quantum_lr
        groups = {"quantum": [], "decay": [], "plain": []}
        for p in self.architecture.parameters:
            key = (
                "quantum"
                if p.role == "quantum"
                else "plain"
                if p.role in {"bias", "norm", "gate"}
                else "decay"
            )
            groups[key].append(self.values[p.name])
        return [
            {"params": groups["quantum"], "lr": quantum_lr, "weight_decay": 0},
            {"params": groups["decay"], "lr": lr, "weight_decay": weight_decay},
            {"params": groups["plain"], "lr": lr, "weight_decay": 0},
        ]

    def sample_tokens(self, steps, *, prompt=None, batch_size=1, seed: int | None = None):
        from ..autoregressive import sample_tokens

        self.architecture.validate_streaming_born()
        return sample_tokens(
            lambda x, state: self(x, state=state, return_state=True),
            self.architecture.output_features,
            steps,
            prompt=prompt,
            batch_size=batch_size,
            seed=seed,
            backend="torch",
            like=self.values["stem_weight"],
            max_memory_mb=self.architecture.max_memory_mb,
        )

    def trainer(self, optimizer=None, *, lr=1e-3, quantum_lr=None, weight_decay=0, **options):
        optimizer = (
            torch.optim.AdamW(
                self.parameter_groups(lr=lr, quantum_lr=quantum_lr, weight_decay=weight_decay)
            )
            if optimizer is None
            else optimizer
        )
        return NetworkTrainer(self, optimizer, **options)

    def get_extra_state(self):
        return {"architecture": self.architecture.fingerprint, "active_depth": self.active_depth}

    def set_extra_state(self, state):
        if state.get("architecture") != self.architecture.fingerprint:
            raise ValidationError("Hybrid architecture checkpoint differs from this model.")
        self.activate_depth(state["active_depth"])


class NetworkTrainer(HybridTrainer):
    def __init__(self, model, optimizer, *, depth_schedule=None, input_selector=None, **options):
        super().__init__(model, optimizer, **options)
        self.network = model.module if self.distributed else model
        if input_selector is not None and not callable(input_selector):
            raise ValidationError("input_selector must be callable.")
        self.input_selector = input_selector
        if not isinstance(self.network, HybridNetwork):
            raise ValidationError("NetworkTrainer requires a HybridNetwork.")
        self.depth_schedule = (
            DepthSchedule(((0, self.network.active_depth),))
            if depth_schedule is None
            else depth_schedule
        )
        if not isinstance(self.depth_schedule, DepthSchedule):
            raise ValidationError("depth_schedule must be DepthSchedule.")
        self.network.architecture.active(self.depth_schedule.stages[-1][1])
        if (
            self.distributed
            and not model.find_unused_parameters
            and not getattr(model, "static_graph", False)
            and self.depth_schedule.stages[0][1] < self.network.architecture.depth
        ):
            raise ValidationError("Progressive DDP requires find_unused_parameters=True.")
        if (
            self.distributed
            and getattr(model, "static_graph", False)
            and len({depth for _, depth in self.depth_schedule.stages}) > 1
        ):
            raise ValidationError("Progressive DDP requires static_graph=False.")

    def gradient_diagnostics(self):
        groups = {"quantum_grad_norm": [], "classical_grad_norm": []}
        for descriptor in self.network.architecture.parameters:
            gradient = self.network.values[descriptor.name].grad
            if gradient is not None:
                key = "quantum_grad_norm" if descriptor.role == "quantum" else "classical_grad_norm"
                groups[key].append(gradient.detach())
        return {
            name: 0.0
            if not values
            else float(global_norm(values, torch, "torch", wide_cpu=True).cpu())
            for name, values in groups.items()
        }

    def step(self, batch, loss_function):
        start = time.perf_counter()
        depth = self.depth_schedule.depth_at(self.updates)
        rows, samples = _batch_rows(_leaves(batch), self.network.architecture.input_features)
        runtime = self.network.runtime
        if isinstance(runtime, CostAwareBackend):
            work = replace(
                runtime.workload,
                batch_size=rows,
                steps=1,
                microbatch_size=self.microbatch_size * max(1, rows // samples),
                gradient_chunk_size=runtime.workload.gradient_chunk_size or 64,
                execution_batches=None,
            )
            inputs = select_network_input(
                batch, self.network.architecture.input_features, self.input_selector
            )
            metadata = None if inputs is None else self.network.architecture.input_metadata(inputs)
            self.network.activate_depth(
                depth, workload=work, metadata=metadata, microbatch_samples=self.microbatch_size
            )
            reserve_native_cost(self.network.execution_plan, runtime)
        else:
            self.network.activate_depth(depth)
        with _reserved_network(self.network):
            result = super().step(batch, loss_function)
        result["active_depth"] = self.network.active_depth
        result["step_seconds"] = time.perf_counter() - start
        return result

    def state_dict(self):
        state = super().state_dict()
        state["network"] = {
            "fingerprint": self.network.architecture.fingerprint,
            "architecture": self.network.architecture.to_dict(),
            "optimizer_type": type(self.optimizer).__module__
            + "."
            + type(self.optimizer).__qualname__,
            "active_depth": self.network.active_depth,
            "depth_schedule": self.depth_schedule.stages,
        }
        return state

    def load_state_dict(self, state, *, restore_rng=True):
        if not isinstance(state, Mapping):
            raise ValidationError("Invalid network checkpoint.")
        network, model = state.get("network"), state.get("model")
        if (
            not isinstance(network, Mapping)
            or not isinstance(model, Mapping)
            or not {
                "active_depth",
                "depth_schedule",
            }
            <= network.keys()
        ):
            raise ValidationError("Incomplete network checkpoint.")
        if network.get("fingerprint") != self.network.architecture.fingerprint:
            raise ValidationError("Training checkpoint architecture differs.")
        optimizer_type = type(self.optimizer).__module__ + "." + type(self.optimizer).__qualname__
        if network.get("optimizer_type") != optimizer_type:
            raise ValidationError("Training checkpoint optimizer type differs.")
        schedule = DepthSchedule(network["depth_schedule"])
        self.network.architecture.active(schedule.stages[-1][1])
        self.network.architecture.active(network["active_depth"])
        current = self.network.state_dict()
        extra = model.get("_extra_state")
        if (
            not isinstance(extra, Mapping)
            or extra.get("architecture") != self.network.architecture.fingerprint
        ):
            raise ValidationError("Model checkpoint architecture differs.")
        if network["active_depth"] != extra.get("active_depth"):
            raise ValidationError("Network and model checkpoint depths differ.")
        if set(current) != set(model) or any(
            isinstance(value, torch.Tensor)
            and (not isinstance(model[name], torch.Tensor) or value.shape != model[name].shape)
            for name, value in current.items()
        ):
            raise ValidationError("Training checkpoint parameter layout differs.")
        super().load_state_dict(state, restore_rng=restore_rng)
        self.depth_schedule = schedule
        return self

    def save(self, path):
        if self.network.tensor_mesh is None:
            return super().save(path)
        rank = torch.distributed.get_rank()
        return _atomic_save(self.state_dict(), Path(path) / f"rank-{rank}.pt")

    def load(self, path, *, restore_rng=True):
        if self.network.tensor_mesh is not None:
            path = Path(path) / f"rank-{torch.distributed.get_rank()}.pt"
        return super().load(path, restore_rng=restore_rng)
