"""One model program and parameter layout for deep quantum-classical networks.

The architecture owns composition, parameter identity and resource planning.
Framework adapters own tensors and autodiff; execution adapters own hardware.
Increasing active depth changes execution, never the allocated parameter tree.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from ..compute._tensor_train import TensorTrainPlan
from ..compute.kernel import memory_budget
from ..errors import ResourceError, ValidationError
from ..ir.core import integer
from ..ir.parameters import real
from ..sim.dense import _TensorOps
from .cells import CustomCircuitPlan, FeatureCircuitPlan
from .deep import DeepQuantumPlan
from .multiscale import MultiscalePlan
from .operators import OperatorContext, OperatorSpec, input_metadata


def _constructor_admission(depth, visible_qubits, options):
    limit = integer(options.get("max_parameters", 1_000_000), "max_parameters", 1)
    hidden = integer(options.get("hidden_features", 32), "hidden_features", 1)
    if depth * (2 * hidden + 2) > limit or visible_qubits >= limit.bit_length():
        raise ResourceError("Requested model exceeds the parameter admission budget.")


@dataclass(frozen=True)
class QuantumCellSpec:
    kind: str = "multiscale"
    num_qubits: int = 4
    depth: int = 1
    bond_qubits: int = 1
    num_outputs: int = 3
    reupload: bool = True
    initial_mixing: float = 0.1
    max_operations: int = 100_000
    program_json: str | None = None
    memory_qubits: int = 0
    visible_qubits: int = 0
    encoding_version: int = field(default=2, kw_only=True, repr=False)
    pooling_version: int = field(default=2, kw_only=True, repr=False)
    _custom_spec: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.kind not in {
            "multiscale",
            "residual-channel",
            "qcnn",
            "hardware-efficient",
            "custom",
            "activation",
            "memory",
            "born",
        }:
            raise ValidationError("Unknown quantum cell kind.")
        for name in ("num_qubits", "depth", "bond_qubits", "num_outputs", "max_operations"):
            object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        for name in ("memory_qubits", "visible_qubits"):
            object.__setattr__(self, name, integer(getattr(self, name), name, 0))
        if self.kind == "activation" and self.num_qubits != 1:
            raise ValidationError("Univariate quantum activations use one qubit.")
        if self.kind == "memory" and not 0 < self.memory_qubits < self.num_qubits:
            raise ValidationError(
                "Quantum memory requires a memory and fresh environment register."
            )
        if self.kind == "born" and not 0 < self.visible_qubits <= self.num_qubits:
            raise ValidationError("Born cells need a visible register within their circuit.")
        if self.kind == "memory" and self.visible_qubits > self.memory_qubits:
            raise ValidationError("Visible register exceeds the memory width.")
        if type(self.reupload) is not bool:
            raise ValidationError("reupload must be a boolean.")
        version = integer(self.encoding_version, "encoding_version", 1)
        if version not in (1, 2):
            raise ValidationError("Unsupported quantum cell encoding version.")
        if self.kind not in {"qcnn", "multiscale"} or not self.reupload:
            version = 2
        object.__setattr__(self, "encoding_version", version)
        pooling = integer(self.pooling_version, "pooling_version", 1)
        if pooling not in (1, 2):
            raise ValidationError("Unsupported quantum cell pooling version.")
        if (
            self.kind != "multiscale"
            or self.num_qubits <= self.bond_qubits
            or not (0 < self.num_qubits % self.bond_qubits < self.bond_qubits - 1)
        ):
            pooling = 1
        object.__setattr__(self, "pooling_version", pooling)
        if not 0 < real(self.initial_mixing) < 1:
            raise ValidationError("initial_mixing must lie strictly between zero and one.")
        object.__setattr__(self, "initial_mixing", real(self.initial_mixing))
        if self.kind == "custom":
            from ..ir._serialization import load_json
            from .layers import LayerSpec

            if not isinstance(self.program_json, str):
                raise ValidationError("Custom cells require a portable LayerSpec JSON document.")
            payload = load_json(self.program_json, 2_000_000, label="Custom quantum cell")
            spec = LayerSpec.from_dict(payload, max_operations=self.max_operations)
            if not spec.input_parameters:
                raise ValidationError("A custom hybrid cell needs input parameters.")
            object.__setattr__(self, "_custom_spec", spec)
            object.__setattr__(self, "num_qubits", spec.circuit.num_qubits)
            object.__setattr__(self, "num_outputs", len(spec.observables))
            object.__setattr__(
                self,
                "program_json",
                json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":")),
            )
        elif self.program_json is not None:
            raise ValidationError("program_json is only valid for custom quantum cells.")

    def to_dict(self):
        value = {
            name: getattr(self, name)
            for name in (
                "kind",
                "num_qubits",
                "depth",
                "bond_qubits",
                "num_outputs",
                "reupload",
                "initial_mixing",
                "max_operations",
            )
        }
        if self.program_json is not None:
            value["program_json"] = self.program_json
        if self.reupload and self.kind in {"qcnn", "multiscale"} and self.encoding_version == 2:
            value["encoding_version"] = 2
        if self.pooling_version == 2:
            value["pooling_version"] = 2
        for name in ("memory_qubits", "visible_qubits"):
            if getattr(self, name):
                value[name] = getattr(self, name)
        return value

    @classmethod
    def from_spec(cls, spec, *, max_operations=100_000):
        from .layers import LayerSpec

        if not isinstance(spec, LayerSpec):
            raise ValidationError("Provide a portable LayerSpec.")
        return cls(kind="custom", program_json=spec.to_json(), max_operations=max_operations)

    def compile(self, *, max_memory_mb=256):
        if self.kind == "activation":
            from .activations import QuantumActivationPlan

            return QuantumActivationPlan(self.depth, self.num_outputs, self.max_operations)
        if self.kind == "memory":
            from .channels import QuantumChannelPlan

            return QuantumChannelPlan(
                self.memory_qubits,
                self.num_qubits - self.memory_qubits,
                self.depth,
                self.num_outputs,
                self.reupload,
                self.max_operations,
                max_memory_mb,
                self.visible_qubits,
            )
        if self.kind == "born":
            from .generative import BornCircuitPlan

            return BornCircuitPlan(
                self.num_qubits,
                self.visible_qubits,
                self.depth,
                self.reupload,
                self.max_operations,
                max_memory_mb,
            )
        if self.kind == "custom":
            return CustomCircuitPlan(self._custom_spec)
        if self.kind in {"qcnn", "hardware-efficient"}:
            return FeatureCircuitPlan(
                self.num_qubits,
                self.depth,
                self.num_outputs,
                self.reupload,
                self.max_operations,
                self.kind == "qcnn",
                self.bond_qubits,
                _initial_reupload=self.encoding_version == 1,
            )
        return (
            DeepQuantumPlan(
                self.num_qubits, self.depth, self.reupload, self.initial_mixing, self.max_operations
            )
            if self.kind == "residual-channel"
            else MultiscalePlan(
                self.num_qubits,
                self.bond_qubits,
                self.depth,
                self.num_outputs,
                reupload=self.reupload,
                max_operations=self.max_operations,
                _initial_reupload=self.encoding_version == 1,
                _preserve_old_pooling=self.pooling_version == 1,
            )
        )


@dataclass(frozen=True)
class NetworkParameter:
    name: str
    shape: tuple
    role: str
    group: str
    initialization: str = "normal"
    scale: float = 0.1


@dataclass(frozen=True, eq=False)
class HybridArchitecture:
    input_features: int
    output_features: int
    hidden_features: int = 32
    depth: int = 6
    quantum: object = field(default_factory=QuantumCellSpec)
    expansion: int = 2
    bond_dimension: int = 4
    projection_policy: str = "auto"
    max_parameters: int = 1_000_000
    max_memory_mb: float = 256
    rematerialize: bool = True
    norm_epsilon: float = 1e-5
    operators: object = field(default_factory=OperatorSpec)
    readout_pooling: str = "none"
    input_lift: str = "none"
    native_execution: str = "auto"
    parameters: tuple = field(init=False, repr=False)
    cells: tuple = field(init=False, repr=False)
    operator_specs: tuple = field(init=False, repr=False)
    projections: object = field(init=False, repr=False)
    projection_shapes: object = field(init=False, repr=False)
    _by_name: object = field(init=False, repr=False)
    _projection_plans: dict = field(init=False, repr=False)

    def __post_init__(self):
        for name in (
            "input_features",
            "output_features",
            "hidden_features",
            "depth",
            "expansion",
            "bond_dimension",
            "max_parameters",
        ):
            object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        if memory_budget(self.max_memory_mb) <= 0 or real(self.norm_epsilon) <= 0:
            raise ValidationError("Memory and normalization epsilon must be positive.")
        object.__setattr__(self, "max_memory_mb", memory_budget(self.max_memory_mb))
        object.__setattr__(self, "norm_epsilon", real(self.norm_epsilon))
        if type(self.rematerialize) is not bool:
            raise ValidationError("rematerialize must be a boolean.")
        if self.projection_policy not in {"auto", "dense", "tensor-train"}:
            raise ValidationError("projection_policy must be auto, dense or tensor-train.")
        if self.native_execution not in {
            "auto",
            "pauli",
            "pauli-transfer",
            "planned",
            "tensor-network",
        }:
            raise ValidationError("Unknown native execution method.")
        if self.readout_pooling not in {"none", "mean", "sum", "first", "pair-invariant"}:
            raise ValidationError("Unknown readout pooling.")
        if self.input_lift not in {"none", "graph-pairs"}:
            raise ValidationError("input_lift must be none or graph-pairs.")
        if self.readout_pooling == "pair-invariant" and self.input_lift != "graph-pairs":
            raise ValidationError("pair-invariant readout requires graph-pairs input lifting.")
        if self.depth * (2 * self.hidden_features + 2) > self.max_parameters:
            raise ResourceError("Architecture depth exceeds the parameter admission budget.")
        operators = (
            (self.operators,) * self.depth
            if isinstance(self.operators, OperatorSpec)
            else tuple(self.operators)
        )
        if len(operators) != self.depth or any(not isinstance(o, OperatorSpec) for o in operators):
            raise ValidationError("Provide one OperatorSpec or one operator per block.")
        object.__setattr__(self, "operators", operators)
        object.__setattr__(self, "operator_specs", operators)
        for index, op in enumerate(operators):
            if op.implementation.terminal and index != self.depth - 1:
                raise ValidationError("A probability readout must be the final network operator.")
        if operators[-1].implementation.terminal:
            if self.output_features != 1 << operators[-1].config["visible_qubits"]:
                raise ValidationError("Probability output width must equal 2**visible_qubits.")
            if self.readout_pooling not in {"none", "mean", "first"}:
                raise ValidationError("Probability outputs support none, mean or first pooling.")
        if self.input_lift == "graph-pairs" and (
            operators[0].kind != "pair-graph"
            or any(o.kind not in {"pair-graph", "pointwise", "born"} for o in operators)
        ):
            raise ValidationError("graph-pairs uses pair-graph first, then pair/pointwise blocks.")
        configurations = (
            (self.quantum,) * self.depth
            if isinstance(self.quantum, QuantumCellSpec)
            else tuple(self.quantum)
        )
        if len(configurations) != self.depth or any(
            not isinstance(c, QuantumCellSpec) for c in configurations
        ):
            raise ValidationError("Provide one QuantumCellSpec or one spec per hybrid block.")
        cache = {}
        for configuration in configurations:
            if configuration not in cache:
                cache[configuration] = configuration.compile(max_memory_mb=self.max_memory_mb)
        cells = tuple(cache[c] for c in configurations)
        if not isinstance(self.quantum, QuantumCellSpec):
            object.__setattr__(self, "quantum", configurations)
        descriptors, projections, projection_shapes, parameter_names = [], {}, {}, set()
        count = 0

        def parameter(name, shape, role, group, initialization="normal", scale=0.1):
            nonlocal count
            if name in parameter_names:
                raise ValidationError(f"Duplicate network parameter {name!r}.")
            parameter_names.add(name)
            shape = tuple(
                integer(v, "parameter dimension", 0 if role == "quantum" else 1) for v in shape
            )
            if initialization not in {"normal", "zeros", "ones", "quantum"}:
                raise ValidationError("Unknown network parameter initializer.")
            scale = real(scale)
            count += math.prod(shape)
            if count > self.max_parameters or 8 * count > memory_budget(self.max_memory_mb) * 2**20:
                raise ResourceError("Hybrid model parameters exceed the requested budget.")
            descriptors.append(
                NetworkParameter(name, tuple(shape), role, group, initialization, scale)
            )

        def projection(name, a, b, group):
            if name in projections:
                raise ValidationError(f"Duplicate network projection {name!r}.")
            a, b = integer(a, "in_features", 1), integer(b, "out_features", 1)
            plan = None
            if self.projection_policy != "dense":
                try:
                    plan = TensorTrainPlan.from_features(
                        a, b, bond_dimension=self.bond_dimension, max_memory_mb=self.max_memory_mb
                    )
                except ResourceError:
                    if self.projection_policy == "tensor-train":
                        raise
            if (
                self.projection_policy == "auto"
                and plan is not None
                and plan.num_parameters >= a * b
            ):
                plan = None
            projections[name] = plan
            projection_shapes[name] = (a, b)
            if plan is None:
                parameter(f"{name}_weight", (a, b), "projection", group, scale=1 / math.sqrt(a))
            else:
                power = math.prod(plan.ranks[1:-1]) ** (-1 / (2 * len(plan.core_shapes)))
                for i, shape in enumerate(plan.core_shapes):
                    parameter(
                        f"{name}_core_{i}",
                        shape,
                        "projection",
                        group,
                        scale=power / math.sqrt(shape[1]),
                    )
            parameter(f"{name}_bias", (b,), "bias", group, "zeros")

        h = self.hidden_features

        stem_width = self.input_features
        if self.input_lift == "graph-pairs":
            config = operators[0].config
            stem_width = 2 * stem_width + 2 + config["edge_features"] + int(config["geometric"])
        parameter(
            "stem_weight",
            (stem_width, h),
            "classical",
            "shared",
            scale=1 / math.sqrt(stem_width),
        )
        parameter("stem_bias", (h,), "bias", "shared", "zeros")
        for i, (cell, operator) in enumerate(zip(cells, operators, strict=True)):
            group = f"block_{i}"
            terminal = operator.implementation.terminal
            owner = "shared" if terminal else group
            parameter(f"{group}_norm_q", (h,), "norm", owner, "ones")
            if not terminal:
                parameter(f"{group}_norm_ff", (h,), "norm", owner, "ones")
                parameter(f"{group}_gain_q", (), "gate", owner, "zeros")
                parameter(f"{group}_gain_ff", (), "gate", owner, "zeros")
            spec = cell.to_spec()
            operator.implementation.validate_cell(spec, operator.config)
            if operator.implementation.native_state:
                from .channels import QuantumChannelPlan

                if not isinstance(cell, QuantumChannelPlan):
                    raise ValidationError("A stateful quantum operator requires a memory cell.")
                if operator.kind == "born-memory":
                    operator.implementation.validate_memory(cell, operator.config)
            kernel_width = integer(
                operator.implementation.input_width(h, operator.config), "kernel input width", 1
            )
            roles = tuple(operator.implementation.roles(operator.config))
            if (
                not roles
                or roles[0] != ""
                or len(set(roles)) != len(roles)
                or any(
                    not isinstance(role, str) or (role and not role.isidentifier())
                    for role in roles
                )
            ):
                raise ValidationError(
                    "Operator quantum roles start with '' and use unique identifiers."
                )
            for role in roles:
                suffix = "" if not role else f"_{role}"
                projection(
                    f"{group}_encode{suffix}", kernel_width, len(spec.input_parameters), owner
                )
                parameter(
                    f"{group}_quantum{suffix}",
                    (len(spec.weight_parameters),),
                    "quantum",
                    owner,
                    "quantum",
                )
            if operator.implementation.uses_decode:
                projection(f"{group}_decode", len(spec.observables), h, owner)

            def declare_extra(
                name,
                shape,
                role="classical",
                initialization="normal",
                scale=0.1,
                group=group,
                owner=owner,
            ):
                parameter(f"{group}_{name}", shape, role, owner, initialization, scale)

            settings = (
                {"max_memory_mb": self.max_memory_mb} if operator.kind == "born-memory" else {}
            )
            operator.implementation.declare(
                h,
                len(spec.observables),
                operator.config,
                lambda name, a, b, group=group, owner=owner: projection(
                    f"{group}_{name}", a, b, owner
                ),
                declare_extra,
                **settings,
            )
            if terminal:
                continue
            projection(f"{group}_ff_gate", h, h * self.expansion, group)
            projection(f"{group}_ff_up", h, h * self.expansion, group)
            projection(f"{group}_ff_down", h * self.expansion, h, group)
        if not self.has_terminal:
            parameter(
                "readout_weight",
                (h * (2 if self.readout_pooling == "pair-invariant" else 1), self.output_features),
                "classical",
                "shared",
                scale=1 / math.sqrt(h),
            )
            parameter("readout_bias", (self.output_features,), "bias", "shared", "zeros")
        for name, value in (
            ("parameters", tuple(descriptors)),
            ("cells", cells),
            ("projections", MappingProxyType(projections)),
            ("_projection_plans", projections),
            ("projection_shapes", MappingProxyType(projection_shapes)),
            ("_by_name", MappingProxyType({p.name: p for p in descriptors})),
        ):
            object.__setattr__(self, name, value)

    def active(self, depth):
        depth = self.depth if depth is None else integer(depth, "active_depth", 0)
        if depth > self.depth:
            raise ValidationError("Active depth exceeds the allocated architecture.")
        return depth

    @property
    def has_terminal(self):
        return self.operator_specs[-1].implementation.terminal

    def execution_indices(self, depth=None):
        depth = self.active(depth)
        return (
            tuple(range(min(depth, self.depth - 1))) + (self.depth - 1,)
            if self.has_terminal
            else tuple(range(depth))
        )

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def to_dict(self):
        value = {
            "format": "openqml.hybrid.v1",
            **{
                name: getattr(self, name)
                for name in (
                    "input_features",
                    "output_features",
                    "hidden_features",
                    "depth",
                    "expansion",
                    "bond_dimension",
                    "projection_policy",
                    "max_parameters",
                    "max_memory_mb",
                    "rematerialize",
                    "norm_epsilon",
                )
            },
            "quantum": [
                c.to_dict()
                for c in (
                    (self.quantum,) * self.depth
                    if isinstance(self.quantum, QuantumCellSpec)
                    else self.quantum
                )
            ],
        }
        # Default networks preserve the 0.9 serialization/fingerprint and can
        # resume their existing optimizer trees without migration.
        if any(o.kind != "pointwise" or o.config for o in self.operator_specs):
            value["operators"] = [o.to_dict() for o in self.operator_specs]
        if self.readout_pooling != "none":
            value["readout_pooling"] = self.readout_pooling
        if self.input_lift != "none":
            value["input_lift"] = self.input_lift
        if self.native_execution != "auto":
            value["native_execution"] = self.native_execution
        return value

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping):
            raise ValidationError("Hybrid architecture must be a mapping.")
        data = dict(value)
        if data.pop("format", None) != "openqml.hybrid.v1":
            raise ValidationError("Unsupported hybrid architecture format.")
        try:
            data["quantum"] = tuple(
                QuantumCellSpec(**({"encoding_version": 1, "pooling_version": 1} | dict(c)))
                for c in data["quantum"]
            )
            if "operators" in data:
                data["operators"] = tuple(OperatorSpec(**o) for o in data["operators"])
            return cls(**data)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValidationError("Malformed hybrid architecture.") from exc

    def __reduce__(self):
        return type(self).from_dict, (self.to_dict(),)

    def initialize_one(self, name, normal, full, *, backend="numpy"):
        p = self._by_name[name]
        if p.initialization in {"zeros", "ones"}:
            return full(p.shape, int(p.initialization == "ones"))
        value = normal(p.shape) * p.scale
        if p.role == "quantum":
            cell = self.cells[int(p.name.split("_")[1])]
            for a, b in getattr(cell, "initialization_pairs", ()):
                if backend == "jax":
                    value = value.at[b].set(-value[a])
                else:
                    value[b] = -value[a]
            for index, constant in getattr(cell, "initialization_values", ()):
                if backend == "jax":
                    value = value.at[index].set(constant)
                else:
                    value[index] = constant
        return value

    def initial_parameters(self, seed=None, *, dtype="float64"):
        if np.dtype(dtype) not in {np.dtype("float32"), np.dtype("float64")}:
            raise ValidationError("Hybrid parameters require float32 or float64.")
        if seed is not None:
            seed = integer(seed, "seed", 0)
        rng = np.random.default_rng(seed)
        return {
            p.name: self.initialize_one(
                p.name,
                lambda s: rng.normal(size=s).astype(dtype),
                lambda s, v: np.full(s, v, dtype=dtype),
            )
            for p in self.parameters
        }

    def validate_parameters(self, parameters):
        if len(parameters) != len(self.parameters) or any(
            p.name not in parameters or tuple(parameters[p.name].shape) != p.shape
            for p in self.parameters
        ):
            raise ValidationError(
                "Parameters must match the architecture's complete stable layout."
            )

    def _linear(self, name, parameters, inputs, backend):
        plan = self._projection_plans[name]
        if plan is None:
            weight = parameters[f"{name}_weight"]
            ops = _TensorOps(backend, weight)
            if backend == "torch":
                inputs = inputs.to(weight.dtype)
            return ops.matmul(inputs, weight) + parameters[f"{name}_bias"]
        cores = tuple(parameters[f"{name}_core_{i}"] for i in range(len(plan.core_shapes)))
        shape = inputs.shape[:-1]
        flat = inputs.reshape((-1, plan.in_features))
        size = plan.batch_capacity
        if size == 0 or len(flat) <= size:
            value = plan.apply(cores, inputs, backend=backend)
        else:
            values = [
                plan.apply(cores, flat[i : i + size], backend=backend)
                for i in range(0, len(flat), size)
            ]
            ops = _TensorOps(backend, cores[0])
            value = (
                ops.xp.cat(values, dim=0)
                if backend == "torch"
                else ops.xp.concatenate(values, axis=0)
            ).reshape(shape + (plan.out_features,))
        bias = parameters[f"{name}_bias"]
        if backend == "torch":
            value = value.to(bias.dtype)
        elif backend == "jax":
            value = value.astype(bias.dtype)
        return value + bias

    def block(
        self, index, parameters, inputs, *, backend="numpy", quantum_evaluator=None, context=None
    ):
        ops = _TensorOps(backend, parameters[f"block_{index}_quantum"])
        group = f"block_{index}"

        def norm(value, name):
            if backend == "torch":
                work = value.to(ops.real_dtype)
                mean = work.square().mean(dim=-1, keepdim=True)
                normalized = work / ops.xp.sqrt(mean + self.norm_epsilon)
                return normalized.to(value.dtype) * parameters[name]
            work = (
                value.astype(ops.xp.float32)
                if str(value.dtype) in {"float16", "bfloat16"}
                else value
            )
            mean = ops.xp.mean(work**2, axis=-1, keepdims=True)
            normalized = work / ops.xp.sqrt(mean + self.norm_epsilon)
            return normalized.astype(value.dtype) * parameters[name]

        normalized = norm(inputs, f"{group}_norm_q")
        ctx = OperatorContext(
            self, index, parameters, normalized, context or {}, backend, quantum_evaluator
        )
        implementation = self.operator_specs[index].implementation
        quantum = implementation.apply(ctx)
        next_state = None
        if implementation.stateful:
            quantum, next_state = quantum
        if implementation.terminal:
            if quantum.shape != inputs.shape[:-1] + (self.output_features,):
                raise ValidationError("Probability readout returned an invalid shape.")
            return (quantum, next_state) if implementation.stateful else quantum
        if tuple(quantum.shape) != tuple(inputs.shape):
            raise ValidationError("A network operator must preserve its hidden feature shape.")
        value = inputs + ops.xp.tanh(parameters[f"{group}_gain_q"]) * quantum
        value = self._masked(value, context or {}, backend)
        normalized = norm(value, f"{group}_norm_ff")
        gate = self._linear(f"{group}_ff_gate", parameters, normalized, backend)
        up = self._linear(f"{group}_ff_up", parameters, normalized, backend)
        silu = gate * (1 + ops.xp.tanh(gate * 0.5)) * 0.5
        output = self._masked(
            value
            + ops.xp.tanh(parameters[f"{group}_gain_ff"])
            * self._linear(f"{group}_ff_down", parameters, silu * up, backend),
            context or {},
            backend,
        )
        return (output, next_state) if implementation.stateful else output

    @staticmethod
    def _masked(value, context, backend):
        mask = context.get("node_mask", context.get("mask"))
        if mask is None:
            return value
        ops = _TensorOps(backend, value)
        mask = (
            ops.kernel.asarray(
                mask, xp=ops.xp, backend=backend, device=value.device, dtype=ops.xp.bool
            )
            if backend == "torch"
            else ops.xp.asarray(mask, dtype=bool)
        )
        return ops.xp.where(mask[..., None], value, 0)

    def input_metadata(self, inputs):
        meta = input_metadata(inputs, self.input_features)[2]
        if self.input_lift == "graph-pairs":
            if "edges" not in meta:
                raise ValidationError("Pair graphs require edge_index and nodes[B,N,F].")
            meta = {**meta, "pair_nodes": meta["sites"], "sites": meta["sites"] ** 2}
        return meta

    def execution_batches(self, metadata, microbatch_samples, index):
        samples = metadata["samples"]
        operator = self.operator_specs[index]
        chunks = operator.implementation.row_chunks(
            dict(metadata, hidden_features=self.hidden_features), operator.config
        )
        roles = tuple(operator.implementation.roles(operator.config))
        return tuple(
            min(microbatch_samples, samples - start) * rows
            for start in range(0, samples, microbatch_samples)
            for _ in roles
            for rows in chunks
        )

    def evaluate(
        self,
        parameters,
        inputs,
        *,
        backend="numpy",
        active_depth=None,
        block_runner=None,
        state=None,
        return_state=False,
    ):
        self.validate_parameters(parameters)
        depth = self.active(active_depth)
        state = {} if state is None else state
        allowed = {
            f"block_{i}" for i, op in enumerate(self.operator_specs) if op.implementation.stateful
        }
        if not isinstance(state, Mapping) or set(state) - allowed:
            raise ValidationError("State must map stateful block names to density carries.")
        next_states = dict(state)
        inputs, context, metadata = input_metadata(inputs, self.input_features)
        inputs = self._masked(inputs, context, backend)
        ops = _TensorOps(backend, parameters["stem_weight"])
        if self.input_lift == "graph-pairs":
            from ._graph import lift_graph_pairs

            metadata = self.input_metadata(context)
            ctx = OperatorContext(self, 0, parameters, inputs, context, backend, None)
            inputs, context = lift_graph_pairs(ctx)
        stem = parameters["stem_weight"]
        if backend == "torch":
            inputs = inputs.to(stem.dtype)
        value = ops.matmul(inputs, stem) + parameters["stem_bias"]
        value = self._masked(value, context, backend)
        for index in self.execution_indices(depth):
            self.operator_specs[index].implementation.validate_metadata(
                metadata,
                self.operator_specs[index].config,
            )
            local_context = {**context, "_state": state.get(f"block_{index}")}
            value = (
                self.block(index, parameters, value, backend=backend, context=local_context)
                if block_runner is None
                else block_runner(index, parameters, value, local_context)
            )
            if self.operator_specs[index].implementation.stateful:
                value, next_states[f"block_{index}"] = value
        pooled = self.readout_pooling != "none" and value.ndim > 2
        if pooled:
            ops = _TensorOps(backend, value)
            axes = tuple(range(1, value.ndim - 1))
            if self.readout_pooling == "pair-invariant":
                from ._graph import invariant_pair_readout

                value = invariant_pair_readout(value, context, backend)
            elif self.readout_pooling == "first":
                flat = value.reshape((value.shape[0], -1, value.shape[-1]))
                if context.get("node_mask", context.get("mask")) is not None:
                    active = self._masked(ops.xp.ones_like(value[..., :1]), context, backend)
                    active = active.reshape(flat.shape[:2])
                    first = ops.xp.argmax(active, axis=1)
                    rows = (
                        ops.xp.arange(flat.shape[0], device=ops.device)
                        if backend == "torch"
                        else ops.xp.arange(flat.shape[0])
                    )
                    has_active = active.any(dim=1) if backend == "torch" else active.any(axis=1)
                    fallback = (1 / flat.shape[-1]) if self.has_terminal else 0.0
                    value = ops.xp.where(has_active[..., None], flat[rows, first], fallback)
                else:
                    value = flat[:, 0]
            else:
                summed = value.sum(dim=axes) if backend == "torch" else ops.xp.sum(value, axis=axes)
                if self.readout_pooling == "mean":
                    ones = ops.xp.ones_like(value[..., :1])
                    ones = self._masked(ones, context, backend)
                    denominator = (
                        ones.sum(dim=axes) if backend == "torch" else ops.xp.sum(ones, axis=axes)
                    )
                    active = denominator > 0
                    summed = summed / ops.xp.where(active, denominator, 1)
                    if self.has_terminal:
                        summed = ops.xp.where(active, summed, 1 / value.shape[-1])
                value = summed
        if not self.has_terminal:
            readout = parameters["readout_weight"]
            if backend == "torch":
                value = value.to(readout.dtype)
            value = ops.matmul(value, readout) + parameters["readout_bias"]
            if not pooled:
                value = self._masked(value, context, backend)
        return (value, next_states) if return_state else value

    def resource_profile(
        self, *, batch_size=1, active_depth=None, dtype_bytes=4, optimizer_slots=2
    ):
        integer(batch_size, "batch_size", 1)
        integer(dtype_bytes, "dtype_bytes", 1)
        integer(optimizer_slots, "optimizer_slots", 0)
        depth = self.active(active_depth)
        counts = {
            role: sum(math.prod(p.shape) for p in self.parameters if p.role == role)
            for role in {p.role for p in self.parameters}
        }
        total = sum(counts.values())
        return {
            "architecture": "gated_quantum_classical_residual_network",
            "depth": self.depth,
            "active_depth": depth,
            "parameters": total,
            "parameters_by_role": counts,
            "parameter_gradient_optimizer_bytes": total * dtype_bytes * (2 + optimizer_slots),
            "memory_scope": "excludes_activations_communication_and_allocator_reserves",
            "projection_parameters": sum(
                p.num_parameters if p is not None else math.prod(self.projection_shapes[name])
                for name, p in self.projections.items()
            ),
            "dense_projection_parameters": sum(
                math.prod(shape) for shape in self.projection_shapes.values()
            ),
            "projection_representations": {
                name: "dense" if p is None else "tensor-train"
                for name, p in self.projections.items()
            },
            "quantum_cells": [self.cells[i].to_dict() for i in self.execution_indices(depth)],
            "operators": [self.operator_specs[i].to_dict() for i in self.execution_indices(depth)],
            "quantum_roles": [
                list(self.operator_specs[i].implementation.roles(self.operator_specs[i].config))
                for i in self.execution_indices(depth)
            ],
            "batch_size": batch_size,
        }

    def build(self, framework="torch", **options):
        if framework == "torch":
            from .interfaces._torch_network import HybridNetwork
        elif framework == "jax":
            from .interfaces._jax_network import HybridNetwork
        elif framework == "flax":
            from .interfaces._flax_network import HybridNetwork
        else:
            raise ValidationError("Architecture framework must be torch, jax or flax.")
        return HybridNetwork(self, **options)

    @classmethod
    def convolutional(
        cls,
        input_features,
        output_features,
        *,
        spatial_dims=2,
        kernel_size=3,
        dilation=1,
        padding="same",
        quantum=None,
        **options,
    ):
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="qcnn") if quantum is None else quantum,
            operators=OperatorSpec.convolution(
                kernel_size, spatial_dims=spatial_dims, dilation=dilation, padding=padding
            ),
            readout_pooling=options.pop("readout_pooling", "mean"),
            **options,
        )

    @classmethod
    def transformer(
        cls,
        input_features,
        output_features,
        *,
        heads=1,
        key_features=8,
        attention="gaussian",
        causal=False,
        positional=True,
        quantum=None,
        **options,
    ):
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="qcnn" if attention == "state" else "hardware-efficient")
            if quantum is None
            else quantum,
            operators=OperatorSpec.state_attention(
                heads=heads, causal=causal, positional=positional
            )
            if attention == "state"
            else OperatorSpec.attention(
                heads=heads,
                key_features=key_features,
                mode=attention,
                causal=causal,
                positional=positional,
            ),
            **options,
        )

    @classmethod
    def graph_network(
        cls,
        input_features,
        output_features,
        *,
        edge_features=0,
        geometric=False,
        aggregation="mean",
        order=1,
        quantum=None,
        **options,
    ):
        if integer(order, "order", 1) not in (1, 2):
            raise ValidationError("Graph order must be 1 (sparse messages) or 2 (ordered pairs).")
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="hardware-efficient") if quantum is None else quantum,
            operators=OperatorSpec.pair_graph(edge_features=edge_features, geometric=geometric)
            if order == 2
            else OperatorSpec.graph(
                edge_features=edge_features, geometric=geometric, aggregation=aggregation
            ),
            readout_pooling=options.pop(
                "readout_pooling", "pair-invariant" if order == 2 else "mean"
            ),
            input_lift="graph-pairs" if order == 2 else "none",
            **options,
        )

    @classmethod
    def kan(cls, input_features, output_features, *, quantum=None, **options):
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(kind="activation", num_qubits=1, depth=3)
            if quantum is None
            else quantum,
            operators=OperatorSpec.quantum_kan(),
            **options,
        )

    @classmethod
    def recurrent(
        cls,
        input_features,
        output_features,
        *,
        memory_qubits=1,
        environment_qubits=1,
        quantum_depth=1,
        quantum=None,
        gated=True,
        scan="sequential",
        max_work=1_000_000_000,
        **options,
    ):
        memory_qubits = integer(memory_qubits, "memory_qubits", 1)
        environment_qubits = integer(environment_qubits, "environment_qubits", 1)
        return cls(
            input_features,
            output_features,
            quantum=QuantumCellSpec(
                kind="memory",
                num_qubits=memory_qubits + environment_qubits,
                memory_qubits=memory_qubits,
                depth=quantum_depth,
            )
            if quantum is None
            else quantum,
            operators=OperatorSpec.memory(gated=gated, scan=scan, max_work=max_work),
            **options,
        )

    @classmethod
    def generative(
        cls,
        input_features,
        visible_qubits=1,
        *,
        depth=3,
        quantum=None,
        operators=None,
        readout_qubits=None,
        readout_depth=2,
        depolarization=0.001,
        **options,
    ):
        depth = integer(depth, "depth", 0)
        k = integer(visible_qubits, "visible_qubits", 1)
        _constructor_admission(depth + 1, k, options)
        prefix = (
            QuantumCellSpec(kind="hardware-efficient", num_qubits=2) if quantum is None else quantum
        )
        cells = (prefix,) * depth if isinstance(prefix, QuantumCellSpec) else tuple(prefix)
        ops = OperatorSpec() if operators is None else operators
        ops = (ops,) * depth if isinstance(ops, OperatorSpec) else tuple(ops)
        head = QuantumCellSpec(
            kind="born",
            num_qubits=k if readout_qubits is None else readout_qubits,
            visible_qubits=k,
            depth=readout_depth,
        )
        return cls(
            input_features,
            1 << k,
            depth=depth + 1,
            quantum=cells + (head,),
            operators=ops + (OperatorSpec.born_readout(k, depolarization=depolarization),),
            **options,
        )

    @classmethod
    def language_model(
        cls,
        vocab_qubits=1,
        *,
        memory_qubits=1,
        environment_qubits=1,
        depth=2,
        quantum_depth=1,
        gated=True,
        depolarization=0.001,
        measurement="povm",
        povm_regularization=0.01,
        scan="sequential",
        max_work=1_000_000_000,
        **options,
    ):
        depth = integer(depth, "depth", 0)
        k = integer(vocab_qubits, "vocab_qubits", 1)
        _constructor_admission(depth + 1, k, options)
        m = integer(memory_qubits, "memory_qubits", 1)
        e = integer(environment_qubits, "environment_qubits", 1)
        cell = QuantumCellSpec(
            kind="memory", num_qubits=m + e, memory_qubits=m, depth=quantum_depth
        )
        head = QuantumCellSpec(
            kind="memory",
            num_qubits=m + e,
            memory_qubits=m,
            visible_qubits=k if measurement == "basis" else 0,
            depth=quantum_depth,
        )
        return cls(
            1 << k,
            1 << k,
            depth=depth + 1,
            quantum=(cell,) * depth + (head,),
            operators=(OperatorSpec.memory(gated=gated, scan=scan, max_work=max_work),) * depth
            + (
                OperatorSpec.born_readout(
                    k,
                    memory=True,
                    gated=gated,
                    depolarization=depolarization,
                    measurement=measurement,
                    memory_qubits=m,
                    povm_regularization=povm_regularization,
                    scan=scan,
                    max_work=max_work,
                ),
            ),
            **options,
        )

    def validate_streaming_born(self):
        if self.operator_specs[-1].kind != "born-memory" or any(
            op.kind not in {"quantum-memory", "pointwise", "quantum-kan"}
            for op in self.operator_specs[:-1]
        ):
            raise ValidationError(
                "Streaming generation needs a Born-memory head and memory/pointwise/KAN prefix."
            )

    @classmethod
    def deep(
        cls,
        input_features,
        output_features,
        *,
        num_qubits=4,
        depth=4,
        hidden_features=32,
        quantum_depth=2,
        reupload=True,
        initial_mixing=0.1,
        max_memory_mb=256,
        **options,
    ):
        return cls(
            input_features,
            output_features,
            hidden_features=hidden_features,
            depth=depth,
            quantum=QuantumCellSpec(
                kind="residual-channel",
                num_qubits=num_qubits,
                depth=quantum_depth,
                reupload=reupload,
                initial_mixing=initial_mixing,
            ),
            max_memory_mb=max_memory_mb,
            **options,
        )

    def schedule(self, **options):
        from .execution import schedule_network

        return schedule_network(self, **options)

    def gradient_metrics(self, gradients, *, backend="jax"):
        from ..compute._norms import global_norm

        ops = _TensorOps(backend, gradients["stem_weight"])
        values = {"quantum_grad_norm": [], "classical_grad_norm": []}
        for descriptor in self.parameters:
            key = "quantum_grad_norm" if descriptor.role == "quantum" else "classical_grad_norm"
            value = gradients[descriptor.name]
            values[key].append(value)
        return {key: global_norm(rows, ops.xp, backend) for key, rows in values.items()}
