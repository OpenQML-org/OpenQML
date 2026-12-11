"""JAX execution and stagewise optimization of the shared hybrid model program."""

import copy
from dataclasses import replace

import jax
import jax.numpy as jnp

from ...compute.kernel import _CHECKED_JAX_CONTEXT, _jax_tracing
from ...errors import ValidationError
from ...runtime.backends import get_backend
from ...runtime.scheduler import CostAwareBackend, PriorityBackend
from ..architecture import HybridArchitecture
from ..execution import (
    _RESERVED_NETWORK,
    _inference_workload,
    _reserved_network,
    reserve_native_cost,
)
from ..training import DepthSchedule, StagewiseOptimizer, _batch_rows, select_network_input
from ._jax_backend import JAXNativeBackend
from ._jax_training import make_train_step

_LOW_PRECISION = {jnp.dtype("float16"), jnp.dtype("bfloat16")}
_SUPPORTED_DTYPES = _LOW_PRECISION | {jnp.dtype("float32"), jnp.dtype("float64")}


def _network_dtype(dtype):
    resolved = jnp.dtype(dtype)
    if resolved not in _SUPPORTED_DTYPES:
        raise ValidationError("Hybrid model weights require a supported real floating dtype.")
    if resolved == jnp.float64 and not jax.config.x64_enabled:
        raise ValidationError("Enable JAX x64 before requesting float64 parameters.")
    return resolved


def _checkpoint(function, *args):
    if not _CHECKED_JAX_CONTEXT.get():
        return jax.checkpoint(function)(*args)
    from jax.experimental import checkify

    # Older JAX cannot partially evaluate check effects inside remat. Make its
    # status an explicit output before checkpointing, then re-emit outside.
    checked = checkify.checkify(function, errors=checkify.user_checks)
    error, result = jax.checkpoint(checked)(*args)
    checkify.check_error(error)
    return result


class HybridNetwork:
    def __init__(self, architecture, *, active_depth=None, backend=None):
        if not isinstance(architecture, HybridArchitecture):
            raise ValidationError("Provide a HybridArchitecture.")
        self.architecture = architecture
        self.active_depth = architecture.active(active_depth)
        self._native_candidate = JAXNativeBackend()
        self.runtime = get_backend("auto") if backend is None or backend == "auto" else backend
        pinned = "jax" if isinstance(self.runtime, CostAwareBackend) else self.runtime
        self._layers = tuple(self._execution(index, pinned) for index in range(architecture.depth))
        self.execution_plan, self._route_keys = None, None
        if isinstance(self.runtime, CostAwareBackend):
            routed = self.reschedule()
            self._layers, self.execution_plan, self._route_keys = (
                routed._layers,
                routed.execution_plan,
                routed._route_keys,
            )

    def _execution(self, index, backend):
        from ._channel_execution import ChannelExecution
        from .jax import QuantumLayer

        if self.architecture.operator_specs[index].implementation.native_state:
            if isinstance(backend, PriorityBackend):
                platform = "GPU" if jax.default_backend() == "gpu" else "CPU"
                backend.plan(
                    self.architecture.cells[index].to_spec().circuit,
                    observables=self.architecture.cells[index].to_spec().observables,
                    allowed_devices=(platform,),
                    native_candidates=(self._native_candidate,) if platform == "GPU" else (),
                )
            elif not isinstance(backend, str) or backend != "jax":
                raise ValidationError(
                    "Density carry requires native JAX execution; "
                    "export an unroll for QPU execution."
                )
            return ChannelExecution(self.architecture.cells[index], "jax")
        return QuantumLayer.from_spec(
            self.architecture.cells[index].to_spec(),
            backend=backend,
            max_memory_mb=self.architecture.max_memory_mb,
            execution_method=self.architecture.native_execution if backend == "jax" else "auto",
            tensor_options={"reuse_intermediates": True, "optimizer": "portfolio"}
            if backend == "jax" and self.architecture.native_execution == "tensor-network"
            else None,
        )

    def init(self, key, *, dtype=None):
        dtype = jnp.asarray(0.0).dtype if dtype is None else dtype
        dtype = _network_dtype(dtype)
        keys = jax.random.split(key, len(self.architecture.parameters))
        return {
            p.name: self.architecture.initialize_one(
                p.name,
                lambda s, key=k: jax.random.normal(key, s, dtype=dtype),
                lambda s, v: jnp.full(s, v, dtype=dtype),
                backend="jax",
            )
            for p, k in zip(self.architecture.parameters, keys, strict=True)
        }

    def with_depth(self, depth, *, workload=None, metadata=None, microbatch_samples=None):
        depth = self.architecture.active(depth)
        value = self
        if depth != self.active_depth:
            value = copy.copy(self)
            value.active_depth, value._route_keys = depth, None
        if value is not self or workload is not None:
            return value.reschedule(
                workload=workload, metadata=metadata, microbatch_samples=microbatch_samples
            )
        return self

    def reschedule(self, *, workload=None, metadata=None, microbatch_samples=None):
        if not isinstance(self.runtime, CostAwareBackend):
            return self
        platform = "GPU" if jax.default_backend() == "gpu" else "CPU"
        plan = self.architecture.schedule(
            scheduler=self.runtime,
            workload=workload,
            active_depth=self.active_depth,
            native_devices=(platform,),
            metadata=metadata,
            microbatch_samples=microbatch_samples,
            native_candidates=(self._native_candidate,) if platform == "GPU" else (),
        )
        keys = tuple(
            (
                s.backend,
                s.device,
                id(self._native_candidate)
                if s.backend == self._native_candidate.name
                else id(get_backend(s.backend)),
                next(
                    c.estimate.get("shots", 0) if c.estimate else 0
                    for c in s.candidates
                    if c.backend == s.backend
                ),
            )
            for s in plan.stages
        )
        if keys == self._route_keys:
            self.execution_plan = plan
            return self
        value = copy.copy(self)
        layers = list(self._layers)
        for index, stage in zip(
            self.architecture.execution_indices(self.active_depth), plan.stages, strict=True
        ):
            # A single JIT graph retains its native JAX platform. Other devices
            # use the explicit numeric bridge, whose shift cost was quoted.
            backend = "jax" if stage.device == platform else stage._backend
            layers[index] = self._execution(index, backend)
        value._layers, value.execution_plan, value._route_keys = tuple(layers), plan, keys
        return value

    def __call__(self, parameters, inputs, *, state=None, return_state=False):
        model = self
        if (
            isinstance(self.runtime, CostAwareBackend)
            and self.runtime.ledger is not None
            and _RESERVED_NETWORK.get() is not self
        ):
            if _jax_tracing():
                raise ValidationError("Run budgeted networks eagerly or through NetworkTrainer.")
            metadata = self.architecture.input_metadata(jax.tree_util.tree_map(jnp.asarray, inputs))
            model = self.reschedule(
                workload=_inference_workload(self.runtime, metadata),
                metadata=metadata,
            )
            reserve_native_cost(
                model.execution_plan,
                self.runtime,
                native_devices=("GPU" if jax.default_backend() == "gpu" else "CPU",),
            )

        def run(index, values, x, context):
            layer = model._layers[index]
            names = tuple(
                p.name for p in self.architecture.parameters if p.name.startswith(f"block_{index}_")
            )
            local = {name: values[name] for name in names}

            def evaluate_quantum(w, features, **scan_options):
                w_arr, x_arr = jnp.asarray(w), jnp.asarray(features)
                out_dtype = x_arr.dtype
                if w_arr.dtype in _LOW_PRECISION or x_arr.dtype in _LOW_PRECISION:
                    result = layer(
                        w_arr.astype(jnp.float32), x_arr.astype(jnp.float32), **scan_options
                    )
                    if isinstance(result, tuple):
                        return (result[0].astype(out_dtype),) + result[1:]
                    return result.astype(out_dtype)
                return layer(w, features, **scan_options)

            def block(weights, features):
                return self.architecture.block(
                    index,
                    weights,
                    features,
                    backend="jax",
                    quantum_evaluator=evaluate_quantum,
                    context=context,
                )

            return (
                _checkpoint(block, local, x)
                if self.architecture.rematerialize and layer.execution_backend == "jax"
                else block(local, x)
            )

        target_dtype = jnp.asarray(parameters["stem_weight"]).dtype
        promote = target_dtype in _LOW_PRECISION
        work_dtype = jnp.float32 if promote else target_dtype
        work_parameters = (
            jax.tree_util.tree_map(
                lambda v: (
                    jnp.asarray(v).astype(work_dtype)
                    if jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating)
                    else v
                ),
                parameters,
            )
            if promote
            else parameters
        )

        def feature(value):
            array = jnp.asarray(value)
            return array.astype(work_dtype) if jnp.issubdtype(array.dtype, jnp.floating) else array

        result = self.architecture.evaluate(
            work_parameters,
            jax.tree_util.tree_map(feature, inputs),
            backend="jax",
            active_depth=self.active_depth,
            block_runner=run,
            state=state,
            return_state=return_state,
        )
        if not promote:
            return result
        if return_state:
            output, next_state = result
            return output.astype(target_dtype), next_state
        return result.astype(target_dtype)

    def optimizer(self, optimizer):
        return StagewiseOptimizer(self.architecture, optimizer, self.active_depth)

    def sample_tokens(self, parameters, key, steps, *, prompt=None, batch_size=1):
        from ..autoregressive import sample_tokens

        self.architecture.validate_streaming_born()
        return sample_tokens(
            lambda x, state: self(parameters, x, state=state, return_state=True),
            self.architecture.output_features,
            steps,
            prompt=prompt,
            batch_size=batch_size,
            key=key,
            backend="jax",
            like=parameters["stem_weight"],
            max_memory_mb=self.architecture.max_memory_mb,
        )

    def make_train_step(self, optimizer, loss_function, **options):
        options.setdefault("gradient_metrics", self.architecture.gradient_metrics)
        return make_train_step(self.optimizer(optimizer), loss_function, **options)

    def trainer(
        self, optimizer, loss_function, *, parameters=None, key=None, depth_schedule=None, **options
    ):
        return NetworkTrainer(
            self,
            optimizer,
            loss_function,
            parameters=parameters,
            key=key,
            depth_schedule=depth_schedule,
            **options,
        )


class NetworkTrainer:
    """Host-side curriculum boundaries around pure, cached JAX update functions."""

    def __init__(
        self,
        model,
        optimizer,
        loss_function,
        *,
        parameters=None,
        key=None,
        depth_schedule=None,
        input_selector=None,
        **options,
    ):
        if not isinstance(model, HybridNetwork) or not callable(loss_function):
            raise ValidationError("Provide a HybridNetwork and loss(model, params, batch).")
        if parameters is None:
            if key is None:
                raise ValidationError("Provide initial parameters or a JAX key.")
            parameters = model.init(key)
        model.architecture.validate_parameters(parameters)
        self.depth_schedule = (
            DepthSchedule(((0, model.active_depth),)) if depth_schedule is None else depth_schedule
        )
        if not isinstance(self.depth_schedule, DepthSchedule):
            raise ValidationError("depth_schedule must be DepthSchedule.")
        model.architecture.active(self.depth_schedule.stages[-1][1])
        model = model.with_depth(self.depth_schedule.depth_at(0))
        self.model, self.optimizer, self.loss_function = model, optimizer, loss_function
        self.parameters = parameters
        self.optimizer_state = model.optimizer(optimizer).init(parameters)
        self.options, self.updates, self.attempts = options, 0, 0
        if input_selector is not None and not callable(input_selector):
            raise ValidationError("input_selector must be callable.")
        self.input_selector = input_selector
        self._compiled, self._compiled_model = None, None

    def step(self, batch):
        model = self.model
        depth = self.depth_schedule.depth_at(self.updates)
        rows, samples = _batch_rows(
            jax.tree_util.tree_leaves(batch), model.architecture.input_features
        )
        if isinstance(model.runtime, CostAwareBackend):
            work = replace(
                model.runtime.workload,
                batch_size=rows,
                steps=1,
                microbatch_size=self.options.get("microbatch_size", 32) * max(1, rows // samples),
                gradient_chunk_size=model.runtime.workload.gradient_chunk_size or 64,
                execution_batches=None,
            )
            inputs = select_network_input(
                batch, model.architecture.input_features, self.input_selector
            )
            metadata = None if inputs is None else model.architecture.input_metadata(inputs)
            model = model.with_depth(
                depth,
                workload=work,
                metadata=metadata,
                microbatch_samples=self.options.get("microbatch_size", 32),
            )
            reserve_native_cost(
                model.execution_plan,
                model.runtime,
                native_devices=("GPU" if jax.default_backend() == "gpu" else "CPU",),
            )
        else:
            model = model.with_depth(depth)
        self.model = model
        if model is not self._compiled_model:
            self._compiled = model.make_train_step(
                self.optimizer, lambda p, b: self.loss_function(model, p, b), **self.options
            )
            self._compiled_model = model
        with _reserved_network(model):
            self.parameters, self.optimizer_state, metrics = self._compiled(
                self.parameters, self.optimizer_state, batch
            )
        self.attempts += 1
        self.updates += int(not bool(metrics["skipped"]))
        return {**metrics, "active_depth": model.active_depth, "updates": self.updates}

    @property
    def variables(self):
        return {"params": self.parameters}

    def save(self, path):
        from ._network_checkpoint import save_network

        return save_network(self, path)

    def load(self, path, *, max_bytes=256 * 2**20):
        from ._network_checkpoint import load_network

        return load_network(self, path, max_bytes=max_bytes)
