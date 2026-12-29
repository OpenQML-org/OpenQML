"""Composable structured operators for the shared hybrid-network program.

Only specifications are serialized. Custom operator implementations must be
registered explicitly in every process; loading a checkpoint never runs code.
"""

import itertools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from threading import RLock
from types import MappingProxyType

from ..compute.kernel import _array_backend, get_compute_kernel
from ..errors import ResourceError, ValidationError
from ..ir.core import integer

_OPERATORS = {}
_LOCK = RLock()
_BIN_TO_IZ = str.maketrans("01", "IZ")
_PRIMITIVE_JSON_TYPES = (bool, int, str)

_CONV_FIELDS = frozenset(("kernel_size", "spatial_dims", "dilation", "padding", "chunk_size"))
_ATTN_FIELDS = frozenset(("heads", "key_features", "mode", "causal", "positional", "chunk_size"))
_GRAPH_FIELDS = frozenset(("edge_features", "geometric", "aggregation", "chunk_size"))
_STATE_ATTN_FIELDS = frozenset(("heads", "causal", "positional", "chunk_size", "depolarization"))
_PAIR_GRAPH_FIELDS = frozenset(("edge_features", "geometric", "chunk_size"))
_KAN_FIELDS = frozenset(("chunk_size",))
_MEMORY_FIELDS = frozenset(("gated", "scan", "max_work"))
_BORN_FIELDS = frozenset(("visible_qubits", "depolarization", "chunk_size"))
_BORN_MEMORY_FIELDS = frozenset(
    (
        "visible_qubits",
        "depolarization",
        "gated",
        "measurement",
        "memory_qubits",
        "povm_regularization",
        "scan",
        "max_work",
    )
)


def _chunk_sizes(n, chunk_size):
    full, rem = divmod(n, chunk_size)
    return (chunk_size,) * full + ((rem,) if rem else ())


@lru_cache(maxsize=64)
def _visible_z_basis(visible_qubits, num_qubits):
    tail = "I" * (num_qubits - visible_qubits)
    return tuple(
        f"{i:0{visible_qubits}b}".translate(_BIN_TO_IZ) + tail
        for i in range(1, 1 << visible_qubits)
    )


def _validate_json_config(raw):
    """Validate and copy a JSON-compatible operator config mapping."""
    if isinstance(raw, Mapping):
        flat = {}
        for key, value in raw.items():
            if type(key) is not str:
                break
            vtype = type(value)
            if vtype in _PRIMITIVE_JSON_TYPES or value is None:
                flat[key] = value
            elif vtype is float and math.isfinite(value):
                flat[key] = value
            else:
                break
        else:
            return flat, True
    try:
        return json.loads(json.dumps(dict(raw), allow_nan=False)), False
    except (TypeError, ValueError) as exc:
        raise ValidationError("Operator configuration must contain JSON values.") from exc


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(v) for key, v in value.items()})
    return tuple(_freeze(v) for v in value) if isinstance(value, list) else value


def _thaw(value):
    if isinstance(value, Mapping):
        return {key: _thaw(v) for key, v in value.items()}
    return [_thaw(v) for v in value] if isinstance(value, tuple) else value


class NetworkOperator:
    """Backend-independent extension contract; use the supplied execution context.

    declare receives projection(name,in_features,out_features) and
    parameter(name,shape,role,initialization,scale) for additional parameters.
    apply receives context.kernel(features, role), project,
    array helpers, the block's parameters, masks and graph fields. Each role
    gets an independent encoder and quantum parameter vector.
    """

    version = 1
    terminal = False
    stateful = False
    native_state = False
    uses_decode = True
    input_lifts = ("none",)
    entry_lifts = ("none",)
    streaming_prefix = False
    streaming_head = False
    probability_output = False

    def supports_input_lift(self, lift, *, entry=False):
        """Declare which input representations this operator consumes at its position."""
        return lift in (self.entry_lifts if entry else self.input_lifts)

    def validate_output(self, width, pooling, config):
        """Validate a terminal operator's externally visible output contract."""
        if self.terminal and pooling == "pair-invariant":
            raise ValidationError("Pair-invariant pooling changes the terminal output width.")

    def validate_compiled_cell(self, cell, config):
        """Check native evaluator requirements without comparing registered operator names."""
        self.validate_cell(cell.to_spec(), config)
        if self.native_state:
            from .channels import QuantumChannelPlan

            if not isinstance(cell, QuantumChannelPlan):
                raise ValidationError("A stateful quantum operator requires a memory cell.")

    def declare_with_resources(
        self, hidden, readouts, config, projection, parameter, *, max_memory_mb
    ):
        """Optional resource-aware declaration hook; existing declarations remain valid."""
        self.declare(hidden, readouts, config, projection, parameter)

    def validate(self, config):
        if config:
            raise ValidationError("This operator has no configuration fields.")

    def roles(self, config):
        return ("",)

    def input_width(self, hidden, config):
        return hidden

    def declare(self, hidden, readouts, config, projection, parameter):
        pass

    def validate_metadata(self, metadata, config):
        pass

    def validate_cell(self, spec, config):
        pass

    def apply(self, context):
        return context.project("decode", context.kernel(context.inputs))

    def row_chunks(self, metadata, config):
        return (metadata["sites"],)


def register_network_operator(name, operator):
    """Register a namespaced operator without replacing an existing implementation."""
    if not isinstance(name, str) or not name or not isinstance(operator, NetworkOperator):
        raise ValidationError("Provide an operator name and NetworkOperator instance.")
    integer(operator.version, "operator version", 1)
    with _LOCK:
        if name in _OPERATORS:
            raise ValidationError(f"Network operator {name!r} is already registered.")
        _OPERATORS[name] = operator


def list_network_operators():
    with _LOCK:
        return tuple(sorted(_OPERATORS))


@dataclass(frozen=True)
class OperatorSpec:
    kind: str = "pointwise"
    config: object = field(default_factory=dict)
    version: int = 1
    _config_items: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.kind, str):
            raise ValidationError("Operator kind must be a registered name.")
        version = self.version
        if type(version) is not int or version < 1:
            version = integer(version, "operator version", 1)
        object.__setattr__(self, "version", version)
        with _LOCK:
            operator = _OPERATORS.get(self.kind)
        if operator is None or version != operator.version:
            raise ValidationError(f"Register network operator {self.kind!r} version {version}.")
        config, is_flat = _validate_json_config(self.config)
        operator.validate(config)
        frozen = MappingProxyType(config) if is_flat else _freeze(config)
        object.__setattr__(self, "config", frozen)
        object.__setattr__(self, "_config_items", tuple(frozen.items()))

    @property
    def implementation(self):
        return _OPERATORS[self.kind]

    def to_dict(self):
        return {"kind": self.kind, "version": self.version, "config": _thaw(self.config)}

    def __reduce__(self):
        return type(self), (self.kind, _thaw(self.config), self.version)

    @classmethod
    def convolution(
        cls, kernel_size=3, *, spatial_dims=1, dilation=1, padding="same", chunk_size=64
    ):
        return cls(
            "convolution",
            dict(
                kernel_size=kernel_size,
                spatial_dims=spatial_dims,
                dilation=dilation,
                padding=padding,
                chunk_size=chunk_size,
            ),
        )

    @classmethod
    def attention(
        cls,
        *,
        heads=1,
        key_features=8,
        mode="gaussian",
        causal=False,
        positional=True,
        chunk_size=64,
    ):
        return cls(
            "attention",
            dict(
                heads=heads,
                key_features=key_features,
                mode=mode,
                causal=causal,
                positional=positional,
                chunk_size=chunk_size,
            ),
        )

    @classmethod
    def graph(cls, *, edge_features=0, geometric=False, aggregation="mean", chunk_size=64):
        return cls(
            "graph",
            dict(
                edge_features=edge_features,
                geometric=geometric,
                aggregation=aggregation,
                chunk_size=chunk_size,
            ),
        )

    @classmethod
    def state_attention(
        cls, *, heads=1, causal=False, positional=True, chunk_size=64, depolarization=0.01
    ):
        """One quantum feature bank and a learned physical reduced-state kernel."""
        return cls(
            "state-attention",
            dict(
                heads=heads,
                causal=causal,
                positional=positional,
                chunk_size=chunk_size,
                depolarization=depolarization,
            ),
        )

    @classmethod
    def pair_graph(cls, *, edge_features=0, geometric=False, chunk_size=64):
        """Persistent ordered-pair states with a factorized higher-order update."""
        return cls(
            "pair-graph",
            dict(edge_features=edge_features, geometric=geometric, chunk_size=chunk_size),
        )

    @classmethod
    def quantum_kan(cls, *, chunk_size=64):
        return cls("quantum-kan", dict(chunk_size=chunk_size))

    @classmethod
    def memory(cls, *, gated=True, scan="sequential", max_work=1_000_000_000):
        return cls("quantum-memory", dict(gated=gated, scan=scan, max_work=max_work))

    @classmethod
    def born_readout(
        cls,
        visible_qubits=1,
        *,
        memory=False,
        gated=True,
        depolarization=0.001,
        chunk_size=64,
        measurement="basis",
        memory_qubits=1,
        povm_regularization=0.01,
        scan="sequential",
        max_work=1_000_000_000,
    ):
        config = dict(visible_qubits=visible_qubits, depolarization=depolarization)
        if memory:
            config.update(
                gated=gated,
                measurement=measurement,
                memory_qubits=memory_qubits,
                povm_regularization=povm_regularization,
                scan=scan,
                max_work=max_work,
            )
        else:
            config["chunk_size"] = chunk_size
        return cls("born-memory" if memory else "born", config)


def _fields(config, required):
    if config.keys() != required:
        raise ValidationError(f"Operator fields must be {tuple(required)}.")


class _Convolution(NetworkOperator):
    def validate_metadata(self, metadata, c):
        if "shape" in metadata and len(metadata["shape"]) != c["spatial_dims"] + 2:
            raise ValidationError("Convolution expects channels-last batched spatial inputs.")

    def validate(self, c):
        _fields(c, _CONV_FIELDS)
        if integer(c["spatial_dims"], "spatial_dims", 1) not in (1, 2):
            raise ValidationError("Convolution supports one or two spatial dimensions.")
        for key in ("kernel_size", "dilation", "chunk_size"):
            integer(c[key], key, 1)
        if c["padding"] not in {"same", "circular", "causal"} or (
            c["padding"] == "causal" and c["spatial_dims"] != 1
        ):
            raise ValidationError("Use same/circular padding, or causal padding for 1D.")

    def input_width(self, hidden, c):
        return hidden * c["kernel_size"] ** c["spatial_dims"]

    def row_chunks(self, metadata, c):
        return _chunk_sizes(metadata["sites"], c["chunk_size"])

    def _apply_numpy(self, ctx, x, c, spatial, n, width):
        xp = ctx.xp
        k = c["kernel_size"]
        d = c["dilation"]
        padding = c["padding"]
        chunk_size = c["chunk_size"]
        ndim = len(spatial)
        b = x.shape[0]
        center = k - 1 if padding == "causal" else (k - 1) // 2
        pad_left = center * d
        pad_right = (k - 1 - center) * d
        eff = (k - 1) * d + 1
        patch_width = (k**ndim) * width
        pad_width = ((0, 0),) + ((pad_left, pad_right),) * ndim + ((0, 0),)
        padded = xp.pad(x, pad_width, mode="wrap" if padding == "circular" else "constant")

        if ndim == 1:
            win = xp.lib.stride_tricks.sliding_window_view(padded, eff, axis=1)
            if d > 1:
                win = win[..., ::d]
            win = xp.swapaxes(win, 2, 3)
            if n <= chunk_size:
                patches = win.reshape((b, n, patch_width))
                return ctx.project("decode", ctx.kernel(patches)).reshape(x.shape)
            out = None
            for start in range(0, n, chunk_size):
                stop = min(n, start + chunk_size)
                patches = win[:, start:stop].reshape((b, stop - start, patch_width))
                chunk_out = ctx.project("decode", ctx.kernel(patches))
                if out is None:
                    out = xp.empty((b, n, chunk_out.shape[-1]), dtype=chunk_out.dtype)
                out[:, start:stop, :] = chunk_out
            return out.reshape(x.shape)

        win = xp.lib.stride_tricks.sliding_window_view(padded, (eff, eff), axis=(1, 2))
        if d > 1:
            win = win[..., ::d, ::d]
        win = xp.transpose(win, (0, 1, 2, 4, 5, 3))
        if n <= chunk_size:
            patches = win.reshape((b, n, patch_width))
            return ctx.project("decode", ctx.kernel(patches)).reshape(x.shape)
        w_dim = spatial[1]
        out = None
        for start in range(0, n, chunk_size):
            stop = min(n, start + chunk_size)
            r0 = start // w_dim
            r1 = (stop - 1) // w_dim + 1
            row_block = win[:, r0:r1].reshape((b, (r1 - r0) * w_dim, patch_width))
            off0 = start - r0 * w_dim
            patches = row_block[:, off0 : off0 + (stop - start), :]
            chunk_out = ctx.project("decode", ctx.kernel(patches))
            if out is None:
                out = xp.empty((b, n, chunk_out.shape[-1]), dtype=chunk_out.dtype)
            out[:, start:stop, :] = chunk_out
        return out.reshape(x.shape)

    def apply(self, ctx):
        x, c = ctx.inputs, ctx.config
        spatial = x.shape[1:-1]
        ndim = len(spatial)
        if ndim != c["spatial_dims"]:
            raise ValidationError("Convolution expects channels-last batched spatial inputs.")
        n, width = math.prod(spatial), x.shape[-1]
        chunk_size = c["chunk_size"]
        ctx.check_workspace(
            min(n, chunk_size) * c["kernel_size"] ** ndim * (x.shape[0] * width + 3 * ndim)
        )
        if ctx.backend == "numpy" and n > 0:
            return self._apply_numpy(ctx, x, c, spatial, n, width)
        flat = x.reshape((x.shape[0], n, width))
        k = c["kernel_size"]
        padding = c["padding"]
        center = k - 1 if padding == "causal" else (k - 1) // 2
        shifts = tuple((i - center) * c["dilation"] for i in range(k))
        offsets = ctx.array(tuple(itertools.product(shifts, repeat=ndim)), integer=True)
        strides = tuple(math.prod(spatial[axis + 1 :]) for axis in range(ndim))
        placement = {"device": x.device} if ctx.backend == "torch" else {}
        results = []
        for start in range(0, n, chunk_size):
            stop = min(n, start + chunk_size)
            sites = ctx.xp.arange(start, stop, **placement)
            indices, valid = 0, True
            for axis, extent in enumerate(spatial):
                stride = strides[axis]
                neighbor = (sites // stride % extent)[:, None] + offsets[None, :, axis]
                indices = indices + (neighbor % extent) * stride
                if padding != "circular":
                    valid = valid & ((neighbor >= 0) & (neighbor < extent))
            patches = flat[:, indices, :]
            if padding != "circular":
                patches = patches * valid[None, ..., None]
            patches = patches.reshape((x.shape[0], stop - start, -1))
            results.append(ctx.project("decode", ctx.kernel(patches)))
        combined = results[0] if len(results) == 1 else ctx.cat(results, axis=1)
        return combined.reshape(x.shape)


class _Attention(NetworkOperator):
    def validate_metadata(self, metadata, c):
        if "shape" in metadata and len(metadata["shape"]) < 3:
            raise ValidationError("Attention expects a batch and token dimensions.")

    def validate(self, c):
        _fields(c, _ATTN_FIELDS)
        for key in ("heads", "key_features", "chunk_size"):
            integer(c[key], key, 1)
        if c["mode"] not in {"gaussian", "linear"} or any(
            type(c[k]) is not bool for k in ("causal", "positional")
        ):
            raise ValidationError("Attention uses gaussian/linear kernels and boolean flags.")

    def roles(self, c):
        return ("", "q", "k")

    def declare(self, hidden, readouts, c, projection, parameter):
        if hidden % c["heads"]:
            raise ValidationError("Hidden width must be divisible by attention heads.")
        for role in ("q", "k"):
            projection(f"attention_{role}", readouts, c["heads"] * c["key_features"])

    def apply(self, ctx):
        from ._attention import quantum_attention

        return quantum_attention(ctx)


class _Graph(NetworkOperator):
    def validate_metadata(self, metadata, c):
        if "shape" in metadata and "edges" not in metadata:
            raise ValidationError("Graph execution requires edge_index metadata.")

    def validate(self, c):
        _fields(c, _GRAPH_FIELDS)
        integer(c["edge_features"], "edge_features", 0)
        integer(c["chunk_size"], "chunk_size", 1)
        if type(c["geometric"]) is not bool or c["aggregation"] not in {"sum", "mean"}:
            raise ValidationError(
                "Graph operators use sum/mean aggregation and geometric=True/False."
            )

    def input_width(self, hidden, c):
        return 2 * hidden + c["edge_features"] + int(c["geometric"])

    def row_chunks(self, metadata, c):
        return _chunk_sizes(metadata.get("edges", metadata["sites"]), c["chunk_size"])

    def apply(self, ctx):
        from ._graph import quantum_messages

        return quantum_messages(ctx)


class _StateAttention(NetworkOperator):
    def validate(self, c):
        from ..ir.parameters import real

        _fields(c, _STATE_ATTN_FIELDS)
        for key in ("heads", "chunk_size"):
            integer(c[key], key, 1)
        if any(type(c[k]) is not bool for k in ("causal", "positional")):
            raise ValidationError("State attention flags must be boolean.")
        if not 0 < real(c["depolarization"]) < 1:
            raise ValidationError("depolarization must lie strictly between zero and one.")

    def validate_cell(self, spec, c):
        from ._attention import reduced_state_groups

        reduced_state_groups(spec)

    def validate_metadata(self, metadata, c):
        if "shape" in metadata and len(metadata["shape"]) < 3:
            raise ValidationError("Attention expects a batch and token dimensions.")

    def declare(self, hidden, readouts, c, projection, parameter):
        if hidden % c["heads"]:
            raise ValidationError("Hidden width must be divisible by attention heads.")
        parameter("state_channel", (c["heads"], readouts // 3, 4), scale=0.05)

    def row_chunks(self, metadata, c):
        return _chunk_sizes(metadata["sites"], c["chunk_size"])

    def apply(self, ctx):
        from ._attention import state_attention

        return state_attention(ctx)


class _PairGraph(NetworkOperator):
    input_lifts = entry_lifts = ("graph-pairs",)

    def validate(self, c):
        _fields(c, _PAIR_GRAPH_FIELDS)
        integer(c["edge_features"], "edge_features", 0)
        integer(c["chunk_size"], "chunk_size", 1)
        if type(c["geometric"]) is not bool:
            raise ValidationError("geometric must be boolean.")

    def validate_metadata(self, metadata, c):
        if "pair_nodes" not in metadata:
            raise ValidationError("pair-graph requires input_lift='graph-pairs'.")

    def declare(self, hidden, readouts, c, projection, parameter):
        projection("pair_left", hidden + readouts, hidden)
        projection("pair_right", hidden + readouts, hidden)
        projection("pair_contract", hidden, hidden)

    def row_chunks(self, metadata, c):
        return _chunk_sizes(metadata["sites"], c["chunk_size"])

    def apply(self, ctx):
        from ._graph import quantum_pairs

        return quantum_pairs(ctx)


class _QuantumKAN(NetworkOperator):
    uses_decode = False
    streaming_prefix = True

    def validate(self, c):
        _fields(c, _KAN_FIELDS)
        integer(c["chunk_size"], "chunk_size", 1)

    def input_width(self, hidden, c):
        return 1

    def declare(self, hidden, readouts, c, projection, parameter):
        projection("kan_mix", hidden * readouts, hidden)

    def row_chunks(self, metadata, c):
        return _chunk_sizes(metadata["sites"] * metadata["hidden_features"], c["chunk_size"])

    def apply(self, ctx):
        x, size = ctx.inputs, ctx.config["chunk_size"]
        b = x.shape[0]
        flat = x.reshape((b, -1, 1))
        total = flat.shape[1]
        ctx.check_workspace(b * x[0].numel() if ctx.backend == "torch" else x.size)
        if total <= size:
            basis = ctx.kernel(flat).reshape(x.shape[:-1] + (-1,))
            return ctx.project("kan_mix", basis)
        if ctx.backend == "numpy":
            out = None
            for start in range(0, total, size):
                stop = min(total, start + size)
                chunk_out = ctx.kernel(flat[:, start:stop])
                if out is None:
                    out = ctx.xp.empty((b, total, chunk_out.shape[-1]), dtype=chunk_out.dtype)
                out[:, start:stop, :] = chunk_out
            return ctx.project("kan_mix", out.reshape(x.shape[:-1] + (-1,)))
        values = [ctx.kernel(flat[:, start : start + size]) for start in range(0, total, size)]
        basis = ctx.cat(values, axis=1).reshape(x.shape[:-1] + (-1,))
        return ctx.project("kan_mix", basis)


class _Memory(NetworkOperator):
    stateful = native_state = True
    streaming_prefix = True

    def validate(self, c):
        _fields(c, _MEMORY_FIELDS)
        if type(c["gated"]) is not bool or c["scan"] not in {"sequential", "parallel"}:
            raise ValidationError("Memory requires a boolean gate and sequential/parallel scan.")
        integer(c["max_work"], "max_work", 1)

    def validate_metadata(self, metadata, c):
        if "shape" in metadata and len(metadata["shape"]) != 3:
            raise ValidationError("Quantum memory expects features[B,T,H].")

    def declare(self, hidden, readouts, c, projection, parameter):
        if c["gated"]:
            projection("memory_gate", hidden, 1)

    def row_chunks(self, metadata, c):
        return (metadata["sites"],) if c["scan"] == "parallel" else (1,) * metadata["sites"]

    def _scan(self, ctx, **options):
        c, x = ctx.config, ctx.inputs
        if x.ndim != 3:
            raise ValidationError("Quantum memory expects features[B,T,H].")
        cell = ctx.architecture.cells[ctx.index]
        controls = math.pi * ctx.xp.tanh(ctx.project("encode", x))
        weights = ctx.parameters[f"{ctx.group}_quantum"]
        mixing = None
        if c["gated"]:
            configuration = ctx.architecture.quantum
            configuration = (
                configuration
                if hasattr(configuration, "initial_mixing")
                else configuration[ctx.index]
            )
            logit = math.log(configuration.initial_mixing / (1 - configuration.initial_mixing))
            mixing = 0.5 * (1 + ctx.xp.tanh((ctx.project("memory_gate", x)[..., 0] + logit) * 0.5))
        kwargs = dict(
            state=ctx.context.get("_state"),
            mask=ctx.context.get("mask"),
            reset_mask=ctx.context.get("reset_mask"),
            mixing=mixing,
            method=c["scan"],
            max_work=c["max_work"],
            **options,
        )
        return (
            cell.scan(weights, controls, backend=ctx.backend, **kwargs)
            if ctx.evaluator is None
            else ctx.evaluator(weights, controls, **kwargs)
        )

    def apply(self, ctx):
        output, state = self._scan(ctx)
        return ctx.project("decode", output), state


class _Born(NetworkOperator):
    terminal = True
    uses_decode = False
    probability_output = True
    input_lifts = ("none", "graph-pairs")

    def validate_output(self, width, pooling, config):
        if (
            width.bit_length() != config["visible_qubits"] + 1
            or width != 1 << config["visible_qubits"]
        ):
            raise ValidationError("Probability output width must equal 2**visible_qubits.")
        if pooling not in {"none", "mean", "first"}:
            raise ValidationError("Probability outputs support none, mean or first pooling.")

    def validate(self, c):
        from ..ir.parameters import real

        _fields(c, _BORN_FIELDS)
        integer(c["visible_qubits"], "visible_qubits", 1)
        integer(c["chunk_size"], "chunk_size", 1)
        if not 0 <= real(c["depolarization"]) < 1:
            raise ValidationError("depolarization must lie in [0,1).")

    def validate_cell(self, spec, c):
        k, n = c["visible_qubits"], spec.circuit.num_qubits
        observables = spec.observables
        num_obs = len(observables)
        if k > n or num_obs.bit_length() != k or num_obs != (1 << k) - 1:
            raise ValidationError("Born readout requires the complete ordered visible Z basis.")
        if k <= 12:
            expected_basis = _visible_z_basis(k, n)
            for ob, expected in zip(observables, expected_basis, strict=False):
                if getattr(ob, "paulis", None) != expected or ob.coefficient != 1:
                    raise ValidationError(
                        "Born readout requires the complete ordered visible Z basis."
                    )
        else:
            tail = "I" * (n - k)
            for i, ob in enumerate(observables, 1):
                expected = f"{i:0{k}b}".translate(_BIN_TO_IZ) + tail
                if getattr(ob, "paulis", None) != expected or ob.coefficient != 1:
                    raise ValidationError(
                        "Born readout requires the complete ordered visible Z basis."
                    )

    def row_chunks(self, metadata, c):
        return _chunk_sizes(metadata["sites"], c["chunk_size"])

    def apply(self, ctx):
        from .generative import born_probabilities

        x, size = ctx.inputs, ctx.config["chunk_size"]
        b = x.shape[0]
        flat = x.reshape((b, -1, x.shape[-1]))
        total = flat.shape[1]
        if total <= size:
            moments = ctx.kernel(flat).reshape(x.shape[:-1] + (-1,))
        elif ctx.backend == "numpy":
            out = None
            for start in range(0, total, size):
                stop = min(total, start + size)
                chunk_out = ctx.kernel(flat[:, start:stop])
                if out is None:
                    out = ctx.xp.empty((b, total, chunk_out.shape[-1]), dtype=chunk_out.dtype)
                out[:, start:stop, :] = chunk_out
            moments = out.reshape(x.shape[:-1] + (-1,))
        else:
            rows = [ctx.kernel(flat[:, i : i + size]) for i in range(0, total, size)]
            moments = ctx.cat(rows, axis=1).reshape(x.shape[:-1] + (-1,))
        return ctx.architecture._masked(
            born_probabilities(
                moments, backend=ctx.backend, depolarization=ctx.config["depolarization"]
            ),
            ctx.context,
            ctx.backend,
        )


class _BornMemory(_Memory):
    terminal = True
    uses_decode = False
    streaming_prefix = False
    streaming_head = True
    probability_output = True

    def validate_output(self, width, pooling, config):
        _Born.validate_output(self, width, pooling, config)

    def validate_compiled_cell(self, cell, config):
        super().validate_compiled_cell(cell, config)
        self.validate_memory(cell, config)

    def declare_with_resources(
        self, hidden, readouts, config, projection, parameter, *, max_memory_mb
    ):
        self.declare(hidden, readouts, config, projection, parameter, max_memory_mb=max_memory_mb)

    def validate(self, c):
        from ..ir.parameters import real

        _fields(c, _BORN_MEMORY_FIELDS)
        if type(c["gated"]) is not bool or c["scan"] not in {"sequential", "parallel"}:
            raise ValidationError("Memory requires a boolean gate and sequential/parallel scan.")
        integer(c["max_work"], "max_work", 1)
        for name in ("visible_qubits", "memory_qubits"):
            integer(c[name], name, 1)
        if (
            c["measurement"] not in {"basis", "povm"}
            or not 0 <= real(c["depolarization"]) < 1
            or real(c["povm_regularization"]) <= 0
        ):
            raise ValidationError("Invalid Born memory measurement configuration.")
        if c["measurement"] == "basis" and c["visible_qubits"] > c["memory_qubits"]:
            raise ValidationError("Basis readout cannot exceed the memory width.")

    def validate_memory(self, cell, c):
        if cell.memory_qubits != c["memory_qubits"]:
            raise ValidationError("Born measurement and memory cell widths must match.")

    def _povm(self, c, max_memory_mb):
        from .measurement import QuantumPOVMPlan

        budget = get_compute_kernel()._prepare_budget(max_memory_mb).max_bytes
        if c["visible_qubits"] + 2 * c["memory_qubits"] + 8 >= budget.bit_length():
            raise ResourceError("POVM frame exceeds max_memory_mb.")
        return QuantumPOVMPlan(
            c["memory_qubits"],
            1 << c["visible_qubits"],
            c["povm_regularization"],
            c["depolarization"],
            max_memory_mb,
        )

    def declare(self, hidden, readouts, c, projection, parameter, *, max_memory_mb=None):
        super().declare(hidden, readouts, c, projection, parameter)
        if c["measurement"] == "povm":
            plan = self._povm(c, max_memory_mb)
            parameter(
                "povm_frame",
                plan.parameter_shape,
                "quantum",
                scale=1 / math.sqrt(plan.outcomes * (1 << plan.memory_qubits)),
            )

    def apply(self, ctx):
        c = ctx.config
        povm = None
        if c["measurement"] == "povm":
            plan = self._povm(c, ctx.architecture.max_memory_mb)
            povm = plan.prepare(ctx.parameters[f"{ctx.group}_povm_frame"], backend=ctx.backend)
        return self._scan(
            ctx,
            visible_qubits=c["visible_qubits"] if povm is None else 0,
            depolarization=c["depolarization"],
            povm=povm,
        )


def input_metadata(inputs, input_features):
    if type(inputs) is dict or isinstance(inputs, Mapping):
        context = inputs
        x = context.get("nodes")
        if x is None:
            x = context.get("x")
    else:
        context = {}
        x = inputs
    if x is None or x.ndim < 1 or x.shape[-1] != input_features:
        raise ValidationError("Batched input feature width differs from the architecture.")
    if _array_backend(x) == "torch":
        import torch

        boolean_features = x.dtype == torch.bool
    else:
        dtype = getattr(x, "dtype", None)
        kind = getattr(dtype, "kind", None)
        boolean_features = kind == "b" if kind is not None else str(dtype) == "bool"
    if boolean_features:
        raise ValidationError("Input features must be numeric, not boolean.")
    shape = tuple(x.shape)
    for size in shape:
        if size < 1:
            raise ValidationError("Input batch and feature/site dimensions must be nonempty.")
    ndim = len(shape)
    sites = shape[1] if ndim == 3 else (1 if ndim <= 2 else math.prod(shape[1:-1]))
    meta = {
        "samples": shape[0] if ndim > 1 else 1,
        "sites": sites,
        "shape": shape,
    }
    if context:
        if "edge_index" in context:
            edge = context["edge_index"]
            if ndim != 3 or edge.ndim != 3 or edge.shape[0] != shape[0] or edge.shape[-1] != 2:
                raise ValidationError("Graph inputs require nodes[B,N,F] and edge_index[B,E,2].")
            meta["edges"] = edge.shape[1]
        mask = context.get("node_mask")
        if mask is None:
            mask = context.get("mask")
        if mask is not None and tuple(mask.shape) != shape[:-1]:
            raise ValidationError("Input mask shape must match batch and site dimensions.")
    return x, context, meta


class OperatorContext:
    def einsum(self, equation, *operands):
        return get_compute_kernel().einsum(equation, *operands, xp=self.xp, backend=self.backend)

    def matmul(self, left, right):
        return get_compute_kernel().matmul(left, right, xp=self.xp)

    def __init__(self, architecture, index, parameters, inputs, context, backend, evaluator):
        from ..sim.dense import _TensorOps

        self.architecture, self.index, self.parameters = architecture, index, parameters
        self.inputs, self.context, self.backend = inputs, context, backend
        self.spec = architecture.operator_specs[index]
        self.config = {key: value for key, value in self.spec._config_items}
        self.group = f"block_{index}"
        self.ops = _TensorOps(backend, parameters[f"{self.group}_quantum"])
        self.xp, self.evaluator = self.ops.xp, evaluator
        self._cell_spec = None
        self._weight_bindings = {}

    def array(self, value, *, integer=False, boolean=False):
        if self.backend == "torch":
            return self.xp.as_tensor(
                value,
                device=self.inputs.device,
                dtype=self.xp.int64 if integer else self.xp.bool if boolean else self.inputs.dtype,
            )
        return self.xp.asarray(
            value,
            dtype="int64"
            if integer and self.backend == "numpy"
            else "int32"
            if integer
            else "bool"
            if boolean
            else self.inputs.dtype,
        )

    def cat(self, values, axis=-1):
        return (
            self.xp.cat(values, dim=axis)
            if self.backend == "torch"
            else self.xp.concatenate(values, axis=axis)
        )

    def sum(self, value, axis, keepdims=False):
        return (
            value.sum(dim=axis, keepdim=keepdims)
            if self.backend == "torch"
            else self.xp.sum(value, axis=axis, keepdims=keepdims)
        )

    def zeros(self, shape):
        if self.backend == "torch":
            return self.xp.zeros(shape, dtype=self.inputs.dtype, device=self.inputs.device)
        return self.xp.zeros(shape, dtype=self.inputs.dtype)

    def project(self, name, value):
        return self.architecture._linear(
            f"{self.group}_{name}", self.parameters, value, self.backend
        )

    def kernel(self, value, role=""):
        suffix = "" if not role else f"_{role}"
        projected = self.project(f"encode{suffix}", value)
        if self.backend == "numpy":
            controls = self.xp.tanh(projected)
            controls *= math.pi
        else:
            controls = math.pi * self.xp.tanh(projected)
        weights = self.parameters[f"{self.group}_quantum{suffix}"]
        if self.evaluator is not None:
            output = self.evaluator(weights, controls)
        else:
            spec = self._cell_spec
            if spec is None:
                spec = self.architecture.cells[self.index].to_spec()
                self._cell_spec = spec
            weight_bindings = self._weight_bindings.get(role)
            if weight_bindings is None:
                weight_bindings = {
                    name: weights[i] for i, name in enumerate(spec.weight_parameters)
                }
                self._weight_bindings[role] = weight_bindings
            bindings = dict(weight_bindings)
            for i, name in enumerate(spec.input_parameters):
                bindings[name] = controls[..., i]
            from ..sim.dense import expectations

            output = expectations(
                spec.circuit,
                spec.observables,
                bindings,
                backend=self.backend,
                max_memory_mb=self.architecture.max_memory_mb,
            )
        if self.backend == "torch":
            return output.to(controls.dtype)
        return output.astype(controls.dtype) if self.backend == "jax" else output

    def check_workspace(self, elements):
        get_compute_kernel().admit(
            elements,
            self.architecture.max_memory_mb,
            itemsize=max(4, self.inputs.dtype.itemsize),
        )


class _Pointwise(NetworkOperator):
    input_lifts = ("none", "graph-pairs")
    streaming_prefix = True


for _name, _operator in (
    ("pointwise", _Pointwise()),
    ("convolution", _Convolution()),
    ("attention", _Attention()),
    ("graph", _Graph()),
    ("state-attention", _StateAttention()),
    ("pair-graph", _PairGraph()),
    ("quantum-kan", _QuantumKAN()),
    ("quantum-memory", _Memory()),
    ("born", _Born()),
    ("born-memory", _BornMemory()),
):
    register_network_operator(_name, _operator)
