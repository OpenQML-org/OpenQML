"""Specialize Torch graphs on the active host compute policy."""

from functools import lru_cache, partial
from typing import NamedTuple

import torch
from torch._dynamo.guards import install_guard
from torch._dynamo.source import GlobalStateSource
from torch._guards import TracingContext

from ..errors import ResourceError
from .kernel import (
    ComputeKernel,
    _available_memory,
    _byte_budget,
    _ByteBudget,
    _current_kernel,
    _positive,
    _torch_stream_capturing,
)

_validation_library = torch.library.Library("openqml", "FRAGMENT")
_validation_library.define("_validation_mask(Tensor(a) mask, str label) -> Tensor(a)")
_validation_library.impl("_validation_mask", lambda mask, label: mask, "CompositeImplicitAutograd")
_validation_library.define("_graph_indices(Tensor edge, Tensor enabled, int nodes) -> Tensor")


def _graph_indices(edge, enabled, nodes):
    if not _torch_stream_capturing(torch, edge.device):
        invalid = ((edge < 0) | (edge >= nodes)).any(dim=-1) & enabled
        if bool(invalid.any()):
            raise RuntimeError(
                "[OpenQML:ValidationError] An active graph edge has an out-of-range node index."
            )
    return edge.masked_fill(~enabled[..., None], 0).contiguous()


for _dispatch_key in ("CPU", "CUDA", "MPS"):
    _validation_library.impl("_graph_indices", _graph_indices, _dispatch_key)
_validation_library.impl(
    "_graph_indices",
    lambda edge, enabled, nodes: torch.empty(edge.shape, device=edge.device, dtype=edge.dtype),
    "Meta",
)


def validation_backend(compiler, options, report_invalid):
    from torch._dynamo.backends.registry import lookup_backend

    inductor = compiler is None or compiler == "inductor"
    if inductor:
        engine = torch._TorchCompileInductorWrapper(
            options.get("mode"), options.get("options"), options.get("dynamic")
        )
    else:
        engine = lookup_backend(compiler)
    marker = torch.ops.openqml._validation_mask

    def build(module, inputs, **options):
        graph = module.graph
        masks = [
            node for node in graph.nodes if node.target is marker or node.target is marker.default
        ]
        if inductor:
            options.clear()
        if not masks:
            return engine(module, inputs, **options)
        output = next(node for node in graph.nodes if node.op == "output")
        values = tuple(output.args[0])
        groups = {}
        with graph.inserting_before(output):
            for node in masks:
                mask, label = node.args
                example = mask.meta.get("example_value", mask.meta.get("val"))
                device = example.device if isinstance(example, torch.Tensor) else mask
                flag = graph.call_function(torch.all, (mask,))
                groups.setdefault(device, []).append((flag, label))
                node.replace_all_uses_with(mask)
                graph.erase_node(node)
            status = tuple(
                graph.call_function(torch.stack, (tuple(flag for flag, _ in group),))
                for group in groups.values()
            )
        output.args = ((*values, *status),)
        module.recompile()
        run = engine(module, inputs, **options)
        labels = tuple(tuple(label for _, label in group) for group in groups.values())
        count = len(values)

        def evaluate(*args):
            result = run(*args)
            if not torch._C._are_functorch_transforms_active():
                for flags, messages in zip(result[count:], labels, strict=True):
                    if _torch_stream_capturing(torch, flags.device):
                        continue
                    for valid, message in zip(flags.tolist(), messages, strict=True):
                        if not valid:
                            report_invalid(message)
            return result[:count]

        return evaluate

    return build


if hasattr(torch.compiler, "is_dynamo_compiling"):
    _dynamo_tracing = torch.compiler.is_dynamo_compiling
else:

    @torch._dynamo.assume_constant_result
    def _dynamo_tracing():
        return TracingContext.try_get() is not None


def _install_scope_check(builder, guard, *, read, expected):
    # Older Dynamo releases use Python guards. Newer releases use a C++
    # guard manager with a Python callback for values owned by ContextVar.
    if getattr(builder, "guard_manager", None) is not None:
        builder.add_python_lambda_leaf_guard_to_root(
            ["read() == expected"],
            ["OpenQML compute scope changed"],
            {"read": read, "expected": expected},
            is_epilogue=False,
        )
    else:
        from torch._dynamo.guards import GuardCodeList

        name = read.__name__
        check = f"__import__({__name__!r}, fromlist=({name!r},)).{name}() == {expected!r}"
        builder.code.append(GuardCodeList([check], guard))


@lru_cache(maxsize=128)
def _scope_check(read, expected):
    # Share the immutable callback, while letting each trace own its Guard.
    return partial(_install_scope_check, read=read, expected=expected)


def _capture(read):
    expected = read()
    if TracingContext.try_get() is not None:
        install_guard(GlobalStateSource().make_guard(_scope_check(read, expected)))
    return expected


def _policy_values():
    kernel = _current_kernel()
    policy = kernel.policy
    return (
        policy.max_memory_mb,
        policy.cache_entries,
        policy.cache_bytes,
        policy.validation_atol,
        policy.validation_rtol,
        kernel._memory_bytes,
    )


def _kernel_identity():
    return _current_kernel()._source_id


@torch._dynamo.assume_constant_result
def guarded_kernel_identity():
    return _capture(_kernel_identity)


@torch._dynamo.assume_constant_result
def _policy_snapshot():
    return _capture(_policy_values)


@torch._dynamo.assume_constant_result
def _budget_snapshot(requested, cap):
    if requested is None:
        if cap is not None:
            requested = cap
        else:
            available = _available_memory() // 2
            if available < 1:
                raise ResourceError("No automatic memory workspace is available.")
            requested = available / 2**20
    requested = _positive(requested, "max_memory_mb")
    return tuple(_byte_budget(requested if cap is None else min(requested, cap)))


class _GraphPolicy(NamedTuple):
    max_memory_mb: float | None
    cache_entries: int
    cache_bytes: int
    validation_atol: float
    validation_rtol: float


class _GraphKernel(ComputeKernel):
    def __init__(self, snapshot):
        # A native graph needs immutable policy, not Python locks or plan caches.
        # Inherited primitives stay identical to the host kernel's operations.
        self._policy = _GraphPolicy(*snapshot[:5])
        self._memory_bytes = snapshot[5]
        self._default_budget = _ByteBudget(
            min(256.0, self._policy.max_memory_mb)
            if self._policy.max_memory_mb is not None
            else 256.0,
            min(256 << 20, self._memory_bytes) if self._memory_bytes is not None else 256 << 20,
        )

    @property
    def _source_id(self):
        return guarded_kernel_identity()

    def memory_budget(self, requested=None):
        if requested is None:
            return self._prepare_budget().memory_mb
        return super().memory_budget(requested)

    def _prepare_budget(self, requested=None):
        return _ByteBudget(*_budget_snapshot(requested, self._policy.max_memory_mb))

    def plan(self, namespace, key, build):
        return build()

    def cache_info(self):
        return {
            "entries": 0,
            "bytes": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "max_entries": self.policy.cache_entries,
            "max_bytes": self.policy.cache_bytes,
        }

    def clear_cache(self):
        # A traced graph never shares a mutable cache with its caller.
        pass


def captured_kernel():
    return _GraphKernel(_policy_snapshot())
