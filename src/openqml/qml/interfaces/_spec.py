from collections.abc import Mapping
from copy import copy
from dataclasses import replace

from ...compute.kernel import _broadcast_shape, get_compute_kernel
from ...errors import ResourceError, ValidationError
from ...ir.core import integer
from ...ir.observables import SparseHamiltonian, SparsePauliString
from ..layers import LayerCheckpoint, LayerSpec, validate_layer


def default_layer_backend(
    circuit,
    observables,
    backend,
    native,
    *,
    native_contract,
    limits,
    gradient_chunk_size=64,
    gradient_method="auto",
):
    """Compare configured QPU quotes against native training work before pinning.

    Explicit tensor backends and native-only execution options pin their graph.
    Merely importing or constructing an unconfigured layer never loads a cloud
    SDK or changes the framework's derivative order.
    """
    if backend is not None:
        return backend
    if gradient_method == "pauli-rewind":
        return "numpy"
    if native_contract:
        return native
    from ...runtime.backends import _LOCK, _REGISTRY, ExecutionOptions, get_backend

    with _LOCK:
        configured = any(d.capabilities.device_type == "QPU" for d in _REGISTRY.values())
    if not configured:
        return native
    from dataclasses import replace

    from ...runtime.costs import TrainingWorkload
    from ...runtime.scheduler import CostAwareBackend

    runtime = get_backend("auto")
    work = None
    if isinstance(runtime, CostAwareBackend):
        shifts = TrainingWorkload.parameter_shift(circuit, observables)
        work = replace(
            runtime.workload,
            gradient_evaluations=max(
                runtime.workload.gradient_evaluations, shifts.gradient_evaluations
            ),
            native_gradient_evaluations=1,
            joint_primal_gradient=gradient_method == "batched-shift",
            gradient_chunk_size=gradient_chunk_size,
            submission_batch_size=min(
                gradient_chunk_size, runtime.workload.submission_batch_size or gradient_chunk_size
            ),
        )
    route = runtime.plan(
        [circuit], observables=observables, options=ExecutionOptions(**limits), workload=work
    )
    return route._backend if route.device == "QPU" else native


class LayerSpecMixin:
    @classmethod
    def qcnn(
        cls,
        num_qubits,
        *,
        depth=1,
        num_outputs=3,
        retained_qubits=1,
        reupload=True,
        max_operations=None,
        **kwargs,
    ):
        from ..cells import FeatureCircuitPlan

        plan = FeatureCircuitPlan(
            num_qubits, depth, num_outputs, reupload, max_operations, True, retained_qubits
        )
        return cls.from_spec(plan.to_spec(), **kwargs)

    @classmethod
    def feature_circuit(
        cls, num_qubits, *, depth=1, num_outputs=3, reupload=True, max_operations=None, **kwargs
    ):
        from ..cells import FeatureCircuitPlan

        return cls.from_spec(
            FeatureCircuitPlan(num_qubits, depth, num_outputs, reupload, max_operations).to_spec(),
            **kwargs,
        )

    @classmethod
    def deep(
        cls,
        num_qubits,
        depth=4,
        *,
        reupload=True,
        initial_mixing=0.1,
        max_operations=None,
        **kwargs,
    ):
        from ..deep import DeepQuantumPlan

        plan = DeepQuantumPlan(num_qubits, depth, reupload, initial_mixing, max_operations)
        return cls.from_spec(plan.spec, **kwargs)._initialize_quantum_template(
            plan.initialization_pairs, plan.initialization_values
        )

    @classmethod
    def multiscale(
        cls,
        num_qubits,
        *,
        bond_qubits=1,
        depth=2,
        num_outputs=3,
        disentangle=True,
        reupload=True,
        max_operations=None,
        **kwargs,
    ):
        from ..multiscale import MultiscalePlan

        plan = MultiscalePlan(
            num_qubits, bond_qubits, depth, num_outputs, disentangle, reupload, max_operations
        )
        return cls.from_spec(plan.to_spec(), **kwargs)

    @classmethod
    def identity_blocks(cls, num_qubits, depth=2, *, max_operations=None, **kwargs):
        from ...ir.templates import identity_block_ansatz

        recipe = identity_block_ansatz(num_qubits, depth, max_operations=max_operations)
        return cls.from_spec(recipe.spec, **kwargs)._initialize_identity_blocks(recipe.pairs)

    @classmethod
    def data_reuploading(
        cls, num_qubits, depth=2, *, entanglement="linear", wire_order=None, **kwargs
    ):
        from ...ir.templates import data_reuploading

        spec = data_reuploading(num_qubits, depth, entanglement=entanglement, wire_order=wire_order)
        return cls.from_spec(spec, **kwargs)

    @classmethod
    def hardware_efficient(cls, num_qubits, depth=2, *, wire_order=None, **kwargs):
        from ...ir.templates import hardware_efficient

        spec = hardware_efficient(num_qubits, depth, wire_order=wire_order)
        return cls.from_spec(spec, **kwargs)

    @classmethod
    def from_program(
        cls,
        program,
        input_parameters,
        weight_parameters=None,
        *,
        framework=None,
        source_options=None,
        **kwargs,
    ):
        if source_options is not None and not isinstance(source_options, Mapping):
            raise ValidationError("source_options must be a mapping.")
        spec = LayerSpec.from_program(
            program,
            input_parameters,
            weight_parameters,
            kwargs.pop("observables", None),
            framework=framework,
            **({} if source_options is None else dict(source_options)),
        )
        return cls.from_spec(spec, **kwargs)

    @classmethod
    def from_spec(cls, spec, **kwargs):
        if not isinstance(spec, LayerSpec):
            raise ValidationError("from_spec requires a LayerSpec.")
        observables = kwargs.pop("observables", spec.observables)
        # NumPy shifts run on a dense simulator. Only the internal execution
        # circuit is compacted, preserving the source spec and parameter order.
        backend = kwargs.get("backend")
        if (
            isinstance(backend, str)
            and backend == "numpy"
            and "reduce_readout" not in kwargs
            and kwargs.get("gradient_method") not in {"adjoint", "pauli-rewind"}
            and not spec.circuit.has_effects
            and isinstance(observables, (tuple, list))
            and any(isinstance(o, (SparsePauliString, SparseHamiltonian)) for o in observables)
        ):
            maximum = kwargs.get("max_qubits")
            if maximum is not None and spec.circuit.num_qubits > integer(maximum, "max_qubits", 1):
                raise ResourceError("Circuit width exceeds the explicit max_qubits limit.")
            kwargs["reduce_readout"] = True
        return cls(
            spec.circuit, spec.input_parameters, spec.weight_parameters, observables, **kwargs
        )

    def to_spec(self):
        return LayerSpec(
            getattr(self, "source_circuit", self.circuit),
            self.input_parameters,
            self.weight_parameters,
            getattr(self, "source_observables", self.observables),
        )

    def certify_class(self, inputs, *, weights=None, **options):
        """Evaluate a concrete inference certificate with the current or supplied weights."""
        return self.checkpoint(weights).certify_class(inputs, **options)

    def certified_vjp(self, inputs, cotangents, *, weights=None, **options):
        """Evaluate a truncation-bounded weight gradient at a concrete parameter point."""
        return self.checkpoint(weights).certified_vjp(inputs, cotangents, **options)

    def checkpoint(self, weights=None):
        """Capture concrete weights in source order; call outside JIT/autodiff transforms."""
        import numpy as np

        if weights is None:
            weights = getattr(self, "weights", None)
        if weights is None:
            raise ValidationError("Pass the functional layer's weight vector explicitly.")
        try:
            if type(weights).__module__.startswith("torch"):
                weights = weights.detach().cpu().numpy()
            values = np.asarray(weights)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValidationError(
                "Checkpoint export requires concrete float32/float64 weights."
            ) from exc
        if values.ndim != 1 or values.dtype not in {np.dtype("float32"), np.dtype("float64")}:
            raise ValidationError("Checkpoint export requires a float32/float64 weight vector.")
        return LayerCheckpoint(self.to_spec(), values, values.dtype.name)


def checkpoint_values(checkpoint, spec, dtype):
    import numpy as np

    if not isinstance(checkpoint, LayerCheckpoint):
        raise ValidationError("Expected a LayerCheckpoint.")
    values = checkpoint.weights_for(spec)
    try:
        dtype = np.dtype(dtype)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Checkpoint loading requires float32 or float64.") from exc
    if dtype not in {np.dtype("float32"), np.dtype("float64")}:
        raise ValidationError("Checkpoint loading requires float32 or float64.")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=dtype)
    if not np.isfinite(result).all():
        raise ValidationError("Checkpoint weights exceed the target dtype range.")
    return result


def prepare_layer(circuit, inputs, weights, observables, *, optimize, optimization_options):
    """Validate source ownership before an optional pass can eliminate symbols."""
    if type(optimize) is not bool:
        raise ValidationError("optimize must be a boolean.")
    if optimization_options is not None and (
        not optimize or not isinstance(optimization_options, Mapping)
    ):
        raise ValidationError("optimization_options requires optimize=True and a mapping.")
    names = validate_layer(circuit, inputs, weights, observables)
    report = None
    if optimize:
        from ...autodiff.optimization import optimize as optimize_circuit

        options = {} if optimization_options is None else dict(optimization_options)
        if set(options) - {
            "max_operations",
            "max_depth",
            "max_passes",
            "pauli_fusion",
            "max_pauli_work",
            "phase_folding",
            "max_phase_work",
        }:
            raise ValidationError("Unknown layer optimization option.")
        report = optimize_circuit(circuit, **options)
    return (*names, circuit if report is None else report.circuit, report)


def broadcast_batch_shape(weights, inputs):
    """Broadcast only leading dimensions; input and weight feature widths may differ."""
    try:
        return _broadcast_shape((tuple(weights.shape[:-1]), tuple(inputs.shape[:-1])))
    except (ValueError, ValidationError) as exc:
        raise ValidationError("Input and weight batch dimensions must be broadcastable.") from exc


def _shared_plan(factory, circuit, observables, **options):
    def build():
        return factory(circuit, observables, **options)

    if any(type(value) not in {str, bool, int, float, type(None)} for value in options.values()):
        return build()
    signature = tuple(
        (name, type(value).__name__, value) for name, value in sorted(options.items())
    )
    key = (factory.__name__, circuit, observables, signature)
    return get_compute_kernel().plan("layer_execution", key, build)


def prepare_readout(circuit, observables, *, enabled, backend):
    """Limit causal pruning to explicit, exact simulator execution."""
    if type(enabled) is not bool:
        raise ValidationError("reduce_readout must be a boolean.")
    if not enabled:
        return circuit, observables, None
    if not isinstance(backend, str) or backend not in {"torch", "jax", "numpy"}:
        raise ValidationError("Readout reduction requires backend='torch', 'jax' or 'numpy'.")
    from ...sim.readout import plan_readout

    plan = _shared_plan(plan_readout, circuit, observables)
    if plan.source_circuit is not circuit or plan.source_observables is not observables:
        # Reuse the reduced topology while preserving this layer's provenance.
        plan = replace(plan, source_circuit=circuit, source_observables=observables)
    return plan.circuit, plan.observables, plan


class _ScalableReadoutPlan:
    """Expectation-plan adapter wrapping MPSBackend, PauliPropagationPlan, or UnifiedSimRouter."""

    def __init__(self, circuit, observables, method: str = "mps", *, settings=None) -> None:
        self.circuit = circuit
        self.observables = tuple(observables)
        self.method = method
        self.settings = dict(settings or {})
        self.active_parameters = frozenset(circuit.parameters)

    def evaluate(self, bindings=None, *, backend="numpy", like=None, batch_shape=None, **options):
        return self.expectations(
            bindings, backend=backend, like=like, batch_shape=batch_shape, **options
        )

    def expectations(
        self, bindings=None, *, backend="numpy", like=None, batch_shape=None, **options
    ):
        import numpy as np

        options = {**self.settings, **options}
        bind_map = {} if bindings is None else dict(bindings)
        sample_vals = [
            v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
            for v in bind_map.values()
        ]
        if batch_shape is None:
            batch_shape = (
                np.broadcast_shapes(*(v.shape for v in sample_vals)) if sample_vals else ()
            )
        flat_n = int(np.prod(batch_shape)) if batch_shape else 1
        out = np.empty((flat_n, len(self.observables)), dtype=np.float64)

        bcast_maps = {
            k: np.broadcast_to(
                np.asarray(
                    v.detach().cpu().numpy() if hasattr(v, "detach") else v, dtype=np.float64
                ),
                batch_shape,
            ).reshape(flat_n)
            for k, v in bind_map.items()
        }

        if self.method == "mps":
            from ...runtime.backends import ExecutionOptions
            from ...sim._mps import MPSBackend

            mps = MPSBackend()
            execution_options = ExecutionOptions(max_memory_mb=options.get("max_memory_mb"))
            for i in range(flat_n):
                row = {k: float(v[i]) for k, v in bcast_maps.items()}
                bc = self.circuit.bind(row) if row else self.circuit
                out[i] = np.asarray(
                    np.real(mps.readout(bc, self.observables, options=execution_options).values),
                    dtype=np.float64,
                )
        elif self.method == "pauli-prop":
            import warnings

            from ...sim.pauli_prop import PauliPropagationPlan

            pp_kwargs = {}
            for source, target in (
                ("max_weight", "w_max"),
                ("coeff_threshold", "tau"),
                ("w_max", "w_max"),
                ("tau", "tau"),
                ("max_terms", "max_terms"),
                ("max_memory_mb", "max_memory_mb"),
            ):
                if source in options:
                    if target in pp_kwargs:
                        raise ValidationError(f"Duplicate Pauli propagation option: {target}.")
                    pp_kwargs[target] = options[source]
            truncation_tol = float(options.get("truncation_tol", 1e-2))
            allow_truncated = bool(options.get("allow_truncated", False))
            max_eps = 0.0
            total_truncated = 0
            diagnostics = [(0.0, 0)] * (flat_n * len(self.observables))
            for j, obs in enumerate(self.observables):
                plan = PauliPropagationPlan(self.circuit, obs, **pp_kwargs)
                for i in range(flat_n):
                    row = {k: float(v[i]) for k, v in bcast_maps.items()}
                    res = plan.run(row)
                    out[i, j] = float(res.expectation)
                    error_bound = float(res.eps_trunc_op)
                    n_trunc = int(res.truncated_terms)
                    diagnostics[i * len(self.observables) + j] = (error_bound, n_trunc)
                    max_eps = max(max_eps, error_bound)
                    total_truncated += n_trunc
                del plan
            self.last_diagnostics = tuple(diagnostics)
            self.last_max_truncation_error = max_eps
            if total_truncated > 0 and max_eps > truncation_tol and not allow_truncated:
                warnings.warn(
                    f"PauliPropagationPlan truncated {total_truncated} term(s) with max "
                    f"operator error bound eps_trunc_op={max_eps:.4g} > {truncation_tol:.4g}; "
                    f"increase max_weight/max_terms or use method='mps'/'router'.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            from ...sim.router import RouterConfig, UnifiedSimRouter

            router = UnifiedSimRouter(RouterConfig(max_memory_mb=options.get("max_memory_mb")))
            for i in range(flat_n):
                row = {k: float(v[i]) for k, v in bcast_maps.items()}
                bc = self.circuit.bind(row) if row else self.circuit
                rep = router.run(bc, self.observables)
                vals = (rep.value,) if len(self.observables) == 1 else rep.value
                out[i] = np.asarray(np.real(vals), dtype=np.float64)

        res = out.reshape(*batch_shape, len(self.observables))
        if backend == "torch":
            import torch

            ref = next((v for v in bind_map.values() if isinstance(v, torch.Tensor)), None)
            dtype = ref.dtype if ref is not None else torch.float64
            device = ref.device if ref is not None else None
            return torch.as_tensor(res, dtype=dtype, device=device)
        return res


def prepare_execution(
    circuit,
    observables,
    *,
    method,
    options,
    planning_options,
    backend,
    limits,
    checkpoint_interval,
    tensor_options=None,
):
    """Compile only for an explicit native expectation evaluation choice."""
    if not isinstance(method, str) or method not in {
        "auto",
        "pauli",
        "pauli-transfer",
        "planned",
        "components",
        "tensor-network",
        "mps",
        "pauli-prop",
        "router",
    }:
        raise ValidationError(
            "execution_method must be auto, pauli, pauli-transfer, planned, "
            "components, tensor-network, mps, pauli-prop or router."
        )
    if tensor_options is not None and (
        method != "tensor-network" or not isinstance(tensor_options, Mapping)
    ):
        raise ValidationError("tensor_options requires tensor-network execution and a mapping.")
    if options is not None and (
        method not in {"pauli", "pauli-transfer", "planned", "pauli-prop"}
        or not isinstance(options, Mapping)
    ):
        raise ValidationError("pauli_options requires a Pauli execution method and a mapping.")
    if planning_options is not None and (
        method != "planned" or not isinstance(planning_options, Mapping)
    ):
        raise ValidationError("planning_options requires execution_method='planned' and a mapping.")
    if method == "auto":
        return None
    if not isinstance(backend, str) or backend not in {"torch", "jax"}:
        raise ValidationError("Compiled expectation layers require a native torch or jax backend.")
    if checkpoint_interval is not None:
        raise ValidationError("checkpoint_interval requires the default dense execution method.")
    from ...sim.pauli import PauliPlan

    if limits["max_qubits"] is not None:
        maximum = integer(limits["max_qubits"], "max_qubits", 1)
        if circuit.num_qubits > maximum:
            raise ResourceError("Circuit width exceeds the explicit max_qubits limit.")
    if method == "components":
        from ...sim.components import ComponentPlan

        return _shared_plan(
            ComponentPlan,
            circuit,
            observables,
            max_memory_mb=limits["max_memory_mb"],
            max_branches=limits.get("max_branches"),
        )
    if method in {"mps", "pauli-prop", "router"}:
        settings = {} if options is None else dict(options)
        if set(settings) - {
            "max_weight",
            "w_max",
            "coeff_threshold",
            "tau",
            "max_terms",
            "truncation_tol",
            "allow_truncated",
        }:
            raise ValidationError("Unknown Pauli propagation option.")
        settings["max_memory_mb"] = limits["max_memory_mb"]
        return _ScalableReadoutPlan(circuit, observables, method=method, settings=settings)
    if method == "tensor-network":
        from ...compute._contraction import TensorNetworkPlan

        settings = {} if tensor_options is None else dict(tensor_options)
        if set(settings) - {
            "max_work",
            "max_operations",
            "max_slices",
            "max_flops",
            "optimizer",
            "search_trials",
            "rematerialize",
            "reuse_intermediates",
        }:
            raise ValidationError("Unknown tensor contraction option.")
        return _shared_plan(
            TensorNetworkPlan,
            circuit,
            observables,
            max_memory_mb=limits["max_memory_mb"],
            **settings,
        )
    settings = {} if options is None else dict(options)
    if set(settings) - {"max_terms", "max_nodes", "max_work", "max_operations"}:
        raise ValidationError("Unknown Pauli compilation option.")
    if method == "planned":
        from ...sim.execution import ExpectationPlan

        planning = {} if planning_options is None else dict(planning_options)
        if set(planning) - {
            "max_groups",
            "max_dense_qubits",
            "max_planning_work",
            "max_dense_batch",
        }:
            raise ValidationError("Unknown expectation planning option.")
        return _shared_plan(
            ExpectationPlan,
            circuit,
            observables,
            max_memory_mb=limits["max_memory_mb"],
            **settings,
            **planning,
        )
    if method == "pauli-transfer":
        from ...sim.pauli_transfer import PauliTransferPlan

        # A Torch layer prepares its own device constants on the plan. Keep
        # those tensors out of the shared structural cache.
        return copy(
            _shared_plan(
                PauliTransferPlan,
                circuit,
                observables,
                max_memory_mb=limits["max_memory_mb"],
                **settings,
            )
        )
    return _shared_plan(
        PauliPlan, circuit, observables, max_memory_mb=limits["max_memory_mb"], **settings
    )


def resolve_gradient_method(circuit, backend, method, limits):
    """Keep native graphs by default; adjoint is an explicit NumPy simulator choice."""
    if not isinstance(method, str) or method not in {
        "auto",
        "parameter-shift",
        "batched-shift",
        "adjoint",
        "pauli-rewind",
    }:
        raise ValidationError(
            "gradient_method must be auto, parameter-shift, batched-shift, adjoint or pauli-rewind."
        )
    native = isinstance(backend, str) and backend in {"torch", "jax"}
    if method == "auto":
        return "backprop" if native else "parameter-shift"
    if native:
        raise ValidationError("Explicit numerical gradient methods require an external backend.")
    if method in {"adjoint", "pauli-rewind"}:
        if not isinstance(backend, str) or backend != "numpy":
            raise ValidationError("Adjoint and Pauli rewind gradients require backend='numpy'.")
        # AdjointPlan checks the source limit and budgets each readout cone
        # during prepare_gradients. A dense-only admission here would reject it.
    return method


def admit_native_execution(circuit, observables, plan, *, backend, method, limits, checkpoint):
    """Admit an exact native readout engine before allocating a dense state."""
    if plan is not None or not isinstance(backend, str) or backend not in {"torch", "jax"}:
        return plan
    from ...errors import ConversionError, ResourceError

    try:
        if circuit.has_effects:
            from ...sim.density import _planning_limit, _resource_check
            from ...sim.planning import plan_density

            branches = limits["max_branches"]
            allowed = _planning_limit(
                circuit, limits["max_qubits"], limits["max_memory_mb"], max_branches=branches
            )
            peak = plan_density(circuit, max_branches=allowed).peak_branches
            _resource_check(circuit, limits["max_qubits"], limits["max_memory_mb"], branches=peak)
        else:
            from ...sim.dense import _resource_check

            _resource_check(circuit, limits["max_qubits"], limits["max_memory_mb"])
    except ResourceError:
        if method != "auto" or checkpoint is not None:
            raise
        from ...sim.components import ComponentPlan

        try:
            return _shared_plan(ComponentPlan, circuit, observables, **limits)
        except ResourceError:
            if circuit.has_effects or (
                limits["max_qubits"] is not None and circuit.num_qubits > limits["max_qubits"]
            ):
                raise
            from ...compute._contraction import TensorNetworkPlan
            from ...sim.pauli import PauliPlan

            try:
                return _shared_plan(
                    PauliPlan, circuit, observables, max_memory_mb=limits["max_memory_mb"]
                )
            except (ConversionError, ResourceError):
                pass

            try:
                return _shared_plan(
                    TensorNetworkPlan, circuit, observables, max_memory_mb=limits["max_memory_mb"]
                )
            except (ConversionError, ResourceError):
                return _ScalableReadoutPlan(
                    circuit,
                    observables,
                    method="mps",
                    settings={"max_memory_mb": limits["max_memory_mb"]},
                )
    return None


def _sum_to_shape(values, shape):
    """Undo NumPy broadcasting for a first-order numerical pullback."""
    leading = values.ndim - len(shape)
    axes = tuple(range(leading)) + tuple(leading + i for i, size in enumerate(shape) if size == 1)
    return values.sum(axis=axes, keepdims=True).reshape(shape)


def prepare_gradients(layer):
    """Compile one numerical engine while preserving source parameter ownership."""
    active = set(layer.circuit.parameters)
    names = tuple(
        name for name in layer.input_parameters + layer.weight_parameters if name in active
    )
    if layer.gradient_method == "pauli-rewind":
        from ...autodiff.pauli_rewind import PauliRewindPlan

        maximum = layer.limits["max_qubits"]
        if maximum is not None and layer.circuit.num_qubits > integer(maximum, "max_qubits", 1):
            raise ResourceError("Circuit width exceeds the explicit max_qubits limit.")
        return PauliRewindPlan(
            layer.circuit,
            layer.observables,
            names,
            max_memory_mb=layer.limits["max_memory_mb"],
        ), None
    if layer.gradient_method == "adjoint":
        from ...autodiff.adjoint import AdjointPlan

        return AdjointPlan(
            layer.circuit,
            layer.observables,
            names,
            layer.limits["max_qubits"],
            layer.limits["max_memory_mb"],
        ), None
    if layer.gradient_method in {"parameter-shift", "batched-shift"}:
        from ...autodiff.gradients import ShiftPlan

        plan = ShiftPlan(
            layer.circuit,
            layer.observables,
            names,
            layer.execution_backend,
            max_qubits=layer.limits["max_qubits"],
            max_memory_mb=layer.limits["max_memory_mb"],
            max_branches=layer.limits["max_branches"],
        )
        layer.execution_backend = plan.backend
        return None, plan
    return None, None


def numeric_columns(layer, weights, inputs):
    import math

    import numpy as np

    shape = broadcast_batch_shape(weights, inputs)
    count = math.prod(shape)
    active = set(layer.circuit.parameters)
    columns = {}
    for names, values in ((layer.input_parameters, inputs), (layer.weight_parameters, weights)):
        for i, name in enumerate(names):
            if name in active:
                columns[name] = np.broadcast_to(values[..., i], shape).reshape(count)
    return columns, count


def numeric_linearization(layer, weights, inputs):
    """Pack one primal/stencil stream, scattering columns to full source ownership."""
    import numpy as np

    columns, count = numeric_columns(layer, weights, inputs)
    names = layer.input_parameters + layer.weight_parameters
    get_compute_kernel().admit(
        count * len(layer.observables) * (len(names) + len(layer.shift_plan.parameters) + 2),
        layer.limits["max_memory_mb"],
    )
    result = layer.shift_plan.linearize(
        columns, batch_size=count, chunk_size=layer.gradient_chunk_size
    )
    jacobian = np.zeros((count, len(layer.observables), len(names)))
    positions = {name: i for i, name in enumerate(names)}
    for source, name in enumerate(result.parameters):
        jacobian[..., positions[name]] = result.jacobian[..., source]
    shape = broadcast_batch_shape(weights, inputs) + (len(layer.observables),)
    return result.values.reshape(shape), jacobian.reshape(shape + (len(names),))


def numeric_expectations(layer, weights, inputs):
    if layer.gradient_method == "pauli-rewind":
        columns, count = numeric_columns(layer, weights, inputs)
        return layer.adjoint_plan.expectations(columns, batch_size=count)
    if layer.adjoint_plan is not None:
        columns, count = numeric_columns(layer, weights, inputs)
        return layer.adjoint_plan.expectations(
            columns, batch_size=count, batch_chunk_size=layer.batch_chunk_size
        )
    import numpy as np

    from ...sim.batch import expectations_batch

    backend = layer.shift_plan._backend()
    rows = numeric_rows(layer, weights, inputs)
    inverse = None
    if layer.shift_plan.coalesce:
        # Same determinism contract as the shifted pullback. Do not merge
        # independent finite-shot estimates or persist results across updates.
        columns, count = numeric_columns(layer, weights, inputs)
        for row in rows:
            layer.circuit.bind(row)
        unique, inverse = [], np.empty(count, dtype=int)
        for members in layer.shift_plan._groups(columns, count):
            inverse[list(members)] = len(unique)
            unique.append(rows[members[0]])
        rows = unique
    size = layer.batch_chunk_size
    if size is not None and len(rows) > size:
        result = np.concatenate(
            [
                expectations_batch(
                    layer.circuit,
                    layer.observables,
                    rows[start : start + size],
                    backend=backend,
                    **layer.limits,
                )
                for start in range(0, len(rows), size)
            ],
            axis=0,
        )
    else:
        result = expectations_batch(
            layer.circuit,
            layer.observables,
            rows,
            backend=backend,
            **layer.limits,
        )
    return result if inverse is None else result[inverse]


def numeric_rows(layer, weights, inputs):
    """Bind only executable symbols while retaining the source-facing interface."""
    import math

    import numpy as np

    weights, inputs = np.asarray(weights), np.asarray(inputs)
    names = layer.input_parameters + layer.weight_parameters
    active = set(layer.circuit.parameters)
    shape = broadcast_batch_shape(weights, inputs)
    count = math.prod(shape)
    flat = np.broadcast_to(inputs, shape + (len(layer.input_parameters),)).reshape(
        count, len(layer.input_parameters)
    )
    flat_weights = np.broadcast_to(weights, shape + (len(layer.weight_parameters),)).reshape(
        count, len(layer.weight_parameters)
    )
    return [
        {name: value for name, value in zip(names, (*row, *w), strict=True) if name in active}
        for row, w in zip(flat, flat_weights, strict=True)
    ]


def _numeric_float_dtype(weights, inputs):
    import numpy as np

    promoted = np.result_type(inputs.dtype, weights.dtype)
    if np.issubdtype(promoted, np.floating):
        return promoted
    if promoted in (np.dtype(np.int64), np.dtype(np.uint64)):
        return np.dtype(np.float64)
    return np.result_type(promoted, np.float32)


def numeric_vjp(layer, weights, inputs, cotangents, *, input_grad=True, weight_grad=True):
    """Scatter streamed gradient columns back to source ownership and batch shapes."""
    import numpy as np

    weights, inputs = np.asarray(weights), np.asarray(inputs)
    columns, count = numeric_columns(layer, weights, inputs)
    active = set(layer.circuit.parameters)
    selected = tuple(
        name
        for name in (
            (layer.input_parameters if input_grad else ())
            + (layer.weight_parameters if weight_grad else ())
        )
        if name in active
    )
    cotangents = np.asarray(cotangents).reshape(count, len(layer.observables))
    if layer.gradient_method == "pauli-rewind":
        plan = layer.adjoint_plan
        grad = plan.vjp_batch(columns, cotangents, batch_size=count)
        positions = {name: i for i, name in enumerate(plan.parameters)}
        values = grad[:, [positions[name] for name in selected]]
    elif layer.adjoint_plan is not None:
        values = layer.adjoint_plan.vjp(
            columns,
            cotangents,
            parameters=selected,
            batch_size=count,
            batch_chunk_size=layer.batch_chunk_size,
        )
    else:
        values = layer.shift_plan.vjp(
            columns,
            cotangents,
            parameters=selected,
            batch_size=count,
            chunk_size=layer.gradient_chunk_size,
        )
    positions = {name: i for i, name in enumerate(selected)}
    shape = broadcast_batch_shape(weights, inputs)
    out_dtype = _numeric_float_dtype(weights, inputs)
    dx_dtype = inputs.dtype if np.issubdtype(inputs.dtype, np.floating) else out_dtype
    dw_dtype = weights.dtype if np.issubdtype(weights.dtype, np.floating) else out_dtype
    dx = np.zeros(inputs.shape, dtype=dx_dtype) if input_grad else None
    dw = np.zeros(weights.shape, dtype=dw_dtype) if weight_grad else None
    for i, name in enumerate(layer.input_parameters if input_grad else ()):
        if name in positions:
            dx[..., i] = _sum_to_shape(values[:, positions[name]].reshape(shape), inputs.shape[:-1])
    for i, name in enumerate(layer.weight_parameters if weight_grad else ()):
        if name in positions:
            dw[..., i] = _sum_to_shape(
                values[:, positions[name]].reshape(shape), weights.shape[:-1]
            )
    return dw, dx


def numeric_jvp(layer, weights, inputs, weight_tangent, input_tangent):
    """Shared first-order directional bridge; never allocate B*M*P."""
    import numpy as np

    weights, inputs = np.asarray(weights), np.asarray(inputs)
    columns, count = numeric_columns(layer, weights, inputs)
    shape = broadcast_batch_shape(weights, inputs)
    source_names = layer.input_parameters + layer.weight_parameters
    active = set(layer.circuit.parameters)
    indices = [i for i, name in enumerate(source_names) if name in active]
    names = tuple(source_names[i] for i in indices)
    dx = np.broadcast_to(input_tangent, shape + (len(layer.input_parameters),)).reshape(
        count, len(layer.input_parameters)
    )
    dw = np.broadcast_to(weight_tangent, shape + (len(layer.weight_parameters),)).reshape(
        count, len(layer.weight_parameters)
    )
    directions = np.concatenate((dx, dw), axis=-1)[:, indices]
    if layer.gradient_method == "pauli-rewind":
        plan = layer.adjoint_plan
        positions = {name: i for i, name in enumerate(names)}
        direction = directions[:, [positions[name] for name in plan.parameters]]
        get_compute_kernel().admit(
            count * (2 * len(layer.observables) + 3 * len(names)), layer.limits["max_memory_mb"]
        )
        result = np.empty((count, len(layer.observables)))
        cotangent = np.zeros_like(result)
        for j in range(len(layer.observables)):
            cotangent[:, j] = 1.0
            result[:, j] = np.sum(
                plan.vjp_batch(columns, cotangent, batch_size=count) * direction, axis=1
            )
            cotangent[:, j] = 0.0
    elif layer.adjoint_plan is not None:
        result = layer.adjoint_plan.jvp(
            columns,
            directions,
            parameters=names,
            batch_size=count,
            batch_chunk_size=layer.batch_chunk_size,
        )
    else:
        result = layer.shift_plan.jvp(
            columns,
            directions,
            parameters=names,
            batch_size=count,
            chunk_size=layer.gradient_chunk_size,
        )
    out_dtype = _numeric_float_dtype(weights, inputs)
    return result.reshape(shape + (len(layer.observables),)).astype(out_dtype)
