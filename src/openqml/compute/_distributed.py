"""Communication-aware intermediate tensor distribution for exact contractions.

One rank owns one CUDA device. A binary DeviceMesh maps quantum mode bits to
DTensor shards. Contractions become distributed GEMMs with explicit layouts;
scalar/readout outputs are replicated. Partial mode layouts retain replica axes
when their lower communication cost offsets duplicate local arithmetic.
"""

import hashlib
import math
from functools import lru_cache
import time
from dataclasses import dataclass, field, replace

from ..errors import BackendError, MissingDependencyError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import real
from ._contraction import TensorNetworkPlan
from .kernel import compute_context, compute_operation, get_compute_kernel, memory_budget


@lru_cache(maxsize=1)
def _get_first_order_guard():
    import torch

    class _FirstOrderGuard(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value

        @staticmethod
        def backward(ctx, gradient):
            if torch.is_grad_enabled():
                raise ValidationError(
                    "Distributed contractions support first-order gradients; "
                    "use local TensorNetworkPlan for higher derivatives."
                )
            return gradient

    return _FirstOrderGuard


@dataclass(frozen=True)



class Interconnect:
    """Sustained, caller-calibrated rates in bytes/s and complex multiply-adds/s.

    These values guide compute, memory and collective-latency planning.
    """

    compute_flops: float
    memory_bandwidth: float
    network_bandwidth: float
    collective_latency: float

    def __post_init__(self):
        for name in ("compute_flops", "memory_bandwidth", "network_bandwidth"):
            if real(getattr(self, name)) <= 0:
                raise ValidationError(f"{name} must be positive.")
        if real(self.collective_latency) < 0:
            raise ValidationError("collective_latency must be nonnegative.")


def _local_elements(labels, layout):
    return 1 << (len(labels) - sum(x in labels for x in layout if x is not None))


def _layouts(la, lb, shared, old_a, old_b, bits, limit):
    retained = tuple(x for x in la + lb if x not in shared)
    reduced = tuple(shared)
    orders = (retained + reduced, reduced + retained, tuple(reversed(retained)) + reduced)
    result = []

    def preserve(layout):
        value = tuple(x if x in la or x in lb else None for x in layout)
        if value not in result:
            result.append(value)

    def add(order, count=None):
        chosen = list(dict.fromkeys(x for x in order if x is not None))[:bits]
        if count is not None:
            chosen = chosen[:count]
        value = tuple(chosen + [None] * (bits - len(chosen)))
        if value not in result:
            result.append(value)

    # Keeping a child's layout avoids communication at large intermediates.
    add(())
    preserve(old_a)
    preserve(old_b)
    merged = list(old_a)
    for axis, mode in enumerate(old_b):
        if mode is not None and mode not in merged and merged[axis] is None:
            merged[axis] = mode
    preserve(merged)
    for order in orders:
        for start in range(min(len(order), limit)):
            rotated = order[start:] + order[:start]
            add(rotated)
            for count in range(1, bits):
                add(rotated, count)
            if len(result) >= limit:
                return tuple(result[:limit])
    return tuple(result[:limit])


def _redistribution(labels, old, new, hardware):
    size = 16 * max(_local_elements(labels, old), _local_elements(labels, new))
    # Replicate -> Shard takes a rank-local chunk. Only an existing shard that
    # changes ownership needs gathering/all-to-all communication.
    changes = sum(a != b and a in labels for a, b in zip(old, new, strict=True))
    return (
        changes * (hardware.collective_latency + size / hardware.network_bandwidth),
        changes * size,
    )


def _plan_graph(graph, bits, hardware, budget, beam_width, max_layouts, charge):
    desc, _, labels, steps, _, _, _, _ = graph
    empty = (None,) * bits
    sizes = {i: row for i, row in enumerate(labels)}
    # Beam states hold only mode layouts and costs, never tensor values.
    states = [(0.0, dict.fromkeys(range(len(desc)), empty), (), 0, 0)]
    for k, (a, b, la, lb, shared, out) in enumerate(steps):
        next_states = {}
        for elapsed, live, schedule, peak, traffic in states:
            for layout in _layouts(la, lb, shared, live[a], live[b], bits, max_layouts):
                charge()
                new_a = tuple(x if x in la else None for x in layout)
                new_b = tuple(x if x in lb else None for x in layout)
                new_out = tuple(x if x in out else None for x in layout)
                comm_a, bytes_a = _redistribution(la, live[a], new_a, hardware)
                comm_b, bytes_b = _redistribution(lb, live[b], new_b, hardware)
                old_size = sum(
                    _local_elements(sizes[i], placement) for i, placement in live.items()
                )
                ea, eb = _local_elements(la, new_a), _local_elements(lb, new_b)
                eo = _local_elements(out, new_out)
                # Conservatively reserve input permutation/redistribution,
                # GEMM output and collective buffers, excluding autodiff tapes.
                workspace = 16 * (
                    old_size
                    + 2 * sum(1 << len(row) for row in graph[1])
                    + 4
                    * (_local_elements(la, live[a]) + _local_elements(lb, live[b]) + ea + eb + eo)
                )
                if workspace > budget:
                    continue
                reduced = sum(x in shared for x in layout if x is not None)
                partial_bytes = reduced * 16 * eo
                comm = comm_a + comm_b + reduced * hardware.collective_latency
                comm += partial_bytes / hardware.network_bandwidth
                work = (1 << (len(out) + len(shared))) / (1 << sum(x is not None for x in layout))
                gemm = max(
                    work / hardware.compute_flops, 16 * (ea + eb + eo) / hardware.memory_bandwidth
                )
                updated = {i: v for i, v in live.items() if i not in (a, b)}
                updated[len(desc) + k] = new_out
                key = tuple(updated.items())
                candidate = (
                    elapsed + comm + gemm,
                    updated,
                    schedule + (layout,),
                    max(peak, workspace),
                    traffic + bytes_a + bytes_b + partial_bytes,
                )
                if key not in next_states or candidate[0] < next_states[key][0]:
                    next_states[key] = candidate
        if not next_states:
            raise ResourceError("No distributed layout fits the per-rank memory budget.")
        states = sorted(next_states.values(), key=lambda s: s[0])[:beam_width]
        # Local chunking can look cheap before a later join needs a gather.
        # Retain the feasible fully replicated incumbent through the search so
        # a short beam cannot discard its zero-communication completion.
        replicated = next(
            (
                s
                for s in next_states.values()
                if all(all(x is None for x in layout) for layout in s[1].values())
            ),
            None,
        )
        if replicated is not None and all(s is not replicated for s in states):
            states.append(replicated)
        sizes[len(desc) + k] = out
        sizes.pop(a)
        sizes.pop(b)
    best = min(states, key=lambda s: s[0])
    return best[2], best[3], best[4], best[0]


@dataclass(frozen=True, eq=False)
class DistributedTensorPlan:
    circuit: object
    observables: tuple
    world_size: int
    interconnect: Interconnect
    max_memory_mb: float = 256
    max_layout_work: int = 100_000
    beam_width: int = 4
    max_layouts: int = 12
    tensor_options: object = field(default_factory=dict)
    rematerialize: bool = True
    _plan: object = field(init=False, repr=False)
    _schedules: tuple = field(init=False, repr=False)
    _layout_digest: bytes = field(init=False, repr=False)
    working_bytes_per_rank: int = field(init=False)
    estimated_communication_bytes: int = field(init=False)
    estimated_seconds: float = field(init=False)
    layout_work: int = field(init=False)

    def __post_init__(self):
        size = integer(self.world_size, "world_size", 2)
        if size & (size - 1):
            raise ValidationError("Binary-mode distribution requires a power-of-two world_size.")
        if not isinstance(self.interconnect, Interconnect):
            raise ValidationError("Provide calibrated Interconnect rates.")
        if type(self.rematerialize) is not bool:
            raise ValidationError("rematerialize must be a boolean.")
        for name in ("max_layout_work", "beam_width", "max_layouts"):
            integer(getattr(self, name), name, 1)
        budget = memory_budget(self.max_memory_mb) * 2**20
        if budget <= 0:
            raise ValidationError("max_memory_mb must be positive.")
        options = dict(self.tensor_options)
        if {"max_memory_mb", "rematerialize"} & options.keys():
            raise ValidationError("Use the distributed plan's memory/rematerialize arguments.")
        total_mib = budget * size / 2**20
        policy = replace(get_compute_kernel().policy, max_memory_mb=total_mib)
        observables = self.observables
        if isinstance(observables, (PauliString, Hamiltonian)):
            observables = (observables,)
        with compute_context(policy=policy):
            plan = TensorNetworkPlan(self.circuit, observables, max_memory_mb=total_mib, **options)
        available = budget - plan._metadata_bytes
        if available <= 0:
            raise ResourceError("Distributed descriptors exceed the per-rank memory budget.")
        work = 0

        def charge():
            nonlocal work
            work += 1
            if work > self.max_layout_work:
                raise ResourceError("Distributed layout search exceeds max_layout_work.")

        schedules, peak, traffic, seconds = [], 0, 0, 0.0
        for graph in plan._graphs:
            schedule, local, comm, elapsed = _plan_graph(
                graph,
                size.bit_length() - 1,
                self.interconnect,
                available,
                self.beam_width,
                self.max_layouts,
                charge,
            )
            schedules.append(schedule)
            peak = max(peak, local)
            slices = 1 << len(graph[4])
            traffic += comm * slices
            seconds += elapsed * slices
        # Include contraction and slicing order, since equal circuits can use
        # different tensor options and consequently enter different collectives.
        layout_digest = hashlib.sha256(
            repr(
                (plan.circuit, plan.observables, tuple(g[:5] for g in plan._graphs), schedules)
            ).encode()
        ).digest()
        for name, value in (
            ("_plan", plan),
            ("_schedules", tuple(schedules)),
            ("_layout_digest", layout_digest),
            ("working_bytes_per_rank", plan._metadata_bytes + max(peak, 16)),
            ("estimated_communication_bytes", traffic),
            ("estimated_seconds", seconds),
            ("layout_work", work),
            ("observables", plan.observables),
        ):
            object.__setattr__(self, name, value)

    def to_dict(self):
        return {
            "representation": "exact_distributed_intermediate_tensors",
            "world_size": self.world_size,
            "working_bytes_per_rank": self.working_bytes_per_rank,
            "estimated_communication_bytes": self.estimated_communication_bytes,
            "estimated_seconds": self.estimated_seconds,
            "layout_work": self.layout_work,
            "distributed_contractions": sum(
                any(x is not None for x in layout) for graph in self._schedules for layout in graph
            ),
            "partially_sharded_contractions": sum(
                0 < sum(x is not None for x in layout) < self.world_size.bit_length() - 1
                for graph in self._schedules
                for layout in graph
            ),
            "exactness": "all_modes_and_slices_retained; floating_point_roundoff",
            "memory_scope": "forward_admission; excludes_autodiff_tapes_and_allocator_reserves",
            "performance_evidence": "planning_estimates_only",
        }

    def _prepare_call(self, bindings, mesh, device, like, batch_shape, torch):
        from ..sim.pauli import _prepare_bindings

        bits = self.world_size.bit_length() - 1
        if tuple(mesh.mesh.shape) != (2,) * bits:
            raise ValidationError(
                "DeviceMesh must have binary shape (2, ..., 2) matching world_size."
            )
        if (
            not isinstance(like, torch.Tensor)
            or like.dtype not in (torch.float32, torch.float64)
            or like.device != device
        ):
            raise ValidationError("like must be a float32/float64 Torch tensor on the rank device.")
        _, local, shape = _prepare_bindings(
            bindings,
            "torch",
            like,
            batch_shape,
            frozenset(self.circuit.parameters),
            self._plan.active_parameters,
        )
        rows = max(1, math.prod(shape))
        metadata = self._plan._metadata_bytes
        io_bytes = 8 * (len(local) + len(self.observables))
        required = metadata + rows * (self.working_bytes_per_rank - metadata + io_bytes)
        if required > memory_budget(self.max_memory_mb) * 2**20:
            raise ResourceError("Distributed batch exceeds the per-rank memory budget.")

        fingerprint = hashlib.sha256(self._layout_digest)
        autocast = torch.is_autocast_enabled(device.type)
        fingerprint.update(
            repr(
                (
                    shape,
                    like.dtype,
                    self.rematerialize,
                    torch.is_grad_enabled(),
                    torch.is_inference_mode_enabled(),
                    torch.get_autocast_dtype(device.type) if autocast else None,
                )
            ).encode()
        )
        items = tuple(sorted((bindings or {}).items()))
        for key, value in items:
            if not isinstance(value, torch.Tensor) or value.device != device:
                raise ValidationError("Distributed bindings must be tensors on the rank device.")
            fingerprint.update(
                repr((key, tuple(value.shape), value.dtype, value.requires_grad)).encode()
            )
            raw = value.detach().cpu().resolve_conj().resolve_neg().reshape(-1).contiguous()
            if raw.stride(0) != 1:
                raw = raw.clone(memory_format=torch.contiguous_format)
            raw = raw.view(torch.uint8)
            fingerprint.update(raw.numpy().data)
        return shape, items, fingerprint.digest()

    @compute_operation
    def evaluate(self, bindings=None, *, mesh, like, batch_shape=None, return_report=False):
        """Collective call with identical inputs and loss on every tensor rank.

        Replicated parameters receive the full first-order derivative once.
        Higher-order distributed derivatives are rejected explicitly; use the
        local TensorNetworkPlan for Hessians. Use a separate
        data-parallel process group for DDP; do not average these tensor ranks.
        Supply the same initialized mesh on all participating ranks. Input
        validation is collective. All ranks must also participate in
        backward/checkpoint recomputation.
        """
        try:
            import torch
            import torch.distributed as dist
            from torch.distributed.tensor import DTensor, Replicate, Shard
        except ImportError as exc:
            raise MissingDependencyError(
                "Distributed contractions require PyTorch >= 2.5."
            ) from exc
        if not dist.is_initialized():
            raise ValidationError(
                "Initialize the torch process group before distributed evaluation."
            )
        from torch.distributed.device_mesh import DeviceMesh

        if not isinstance(mesh, DeviceMesh) or mesh.get_coordinate() is None:
            raise ValidationError("The current rank must belong to the supplied DeviceMesh.")
        if mesh.device_type not in {"cpu", "cuda"}:
            raise ValidationError("Distributed contractions support CPU/Gloo or CUDA/NCCL.")
        groups = tuple(mesh.get_group(axis) for axis in range(mesh.ndim))
        cuda = mesh.device_type == "cuda"
        if cuda and (
            not torch.cuda.is_available()
            or any(
                dist.get_backend(group) != "nccl"
                and "cuda:nccl" not in dist.get_backend_config(group).split(",")
                for group in groups
            )
        ):
            raise ResourceError("CUDA distributed contractions require actual CUDA/NCCL.")
        device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
        kernel = get_compute_kernel()

        # Even when local validation fails, every member enters the same
        # collectives. Reduce both byte maxima and complemented byte maxima
        # to detect unequal plans and replicated inputs across the entire mesh.
        failures = (ValidationError, ResourceError, BackendError)
        error = None
        try:
            if type(return_report) is not bool:
                raise ValidationError("return_report must be a boolean.")
            shape, items, digest = self._prepare_call(
                bindings, mesh, device, like, batch_shape, torch
            )
            status = 0
        except Exception as exc:
            error = exc
            status = 3
            if isinstance(exc, ValidationError):
                status = 1
            elif isinstance(exc, ResourceError):
                status = 2
            digest = bytes(32)
        packet = torch.tensor(
            [status, *digest, *(255 - b for b in digest)], device=device, dtype=torch.uint8
        )
        for group in groups:
            dist.all_reduce(packet, op=dist.ReduceOp.MAX, group=group)
        failed, *signature = packet.tolist()
        if failed:
            if status == failed and isinstance(error, failures[failed - 1]):
                raise error
            raise failures[failed - 1](
                "A tensor rank rejected the distributed contraction inputs."
            ) from error
        if any(a + b != 255 for a, b in zip(signature[:32], signature[32:], strict=True)):
            raise ValidationError(
                "Tensor ranks must use identical plans, bindings, batch shapes and execution modes."
            )
        executor = _DTensorExecutor(self, mesh, DTensor, Replicate, Shard)
        keys = tuple(key for key, _ in items)
        values = tuple(value for _, value in items)

        def forward(*arguments):
            with compute_context(kernel=kernel):
                return self._plan._evaluate(
                    dict(zip(keys, arguments, strict=True)),
                    backend="torch",
                    like=like,
                    batch_shape=shape,
                    _executor=executor,
                )

        if return_report:
            if cuda:
                torch.cuda.synchronize(like.device)
            start = time.perf_counter()
        if self.rematerialize and any(v.requires_grad for v in values):
            from torch.utils.checkpoint import checkpoint

            result = checkpoint(forward, *values, use_reentrant=False, preserve_rng_state=False)
        else:
            result = forward(*values)

        # DTensor layout transitions currently give reliable first-order
        # pullbacks, but rewrapping local matrix layouts does not preserve a
        # correct higher-order placement graph. Fail instead of returning a
        # plausible, incorrectly scaled Hessian.
        result = _get_first_order_guard().apply(result)
        if not return_report:
            return result
        if cuda:
            torch.cuda.synchronize(like.device)
        report = {
            "execution_kind": "cuda_nccl" if cuda else "cpu_correctness_only",
            "rank": sum(
                bit << (mesh.ndim - 1 - axis) for axis, bit in enumerate(mesh.get_coordinate())
            ),
            "world_size": self.world_size,
            "device": str(like.device),
            "torch_version": torch.__version__,
            "device_name": torch.cuda.get_device_name(like.device) if cuda else "CPU",
            "wall_seconds": time.perf_counter() - start,
            "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(like.device)
            if cuda
            else None,
            "plan": self.to_dict(),
        }
        return result, report


class _DTensorExecutor:
    def __init__(self, plan, mesh, tensor_type, replicate, shard):
        self.plan, self.mesh = plan, mesh
        self.tensor_type, self.replicate, self.shard = tensor_type, replicate, shard

    def _placements(self, labels, layout, prefix):
        return tuple(
            self.shard(prefix + labels.index(x)) if x in labels else self.replicate()
            for x in layout
        )

    def input(self, value, labels):
        return self.tensor_type.from_local(
            value, self.mesh, [self.replicate()] * self.mesh.ndim, run_check=False
        )

    def _matrix(self, value, labels, first, second, layout):
        prefix = value.ndim - len(labels)
        placements = self._placements(labels, layout, prefix)
        value = value.redistribute(placements=placements)
        local = value.to_local(grad_placements=placements)
        axes = tuple(range(prefix)) + tuple(prefix + labels.index(x) for x in first + second)
        local = local.permute(axes)
        shape = tuple(value.shape[:prefix]) + (1 << len(first), 1 << len(second))
        local_first = 1 << (len(first) - sum(x in first for x in layout if x is not None))
        local_second = 1 << (len(second) - sum(x in second for x in layout if x is not None))
        local = local.reshape(tuple(local.shape[:prefix]) + (local_first, local_second))
        matrix_layout = tuple(
            self.shard(len(shape) - 2)
            if x in first
            else self.shard(len(shape) - 1)
            if x in second
            else self.replicate()
            for x in layout
        )
        stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
        return self.tensor_type.from_local(
            local, self.mesh, matrix_layout, run_check=False, shape=shape, stride=stride
        )

    def _gemm(self, left, right):
        import torch

        shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
        if not shape:
            return torch.mm(left, right)

        def batched(value):
            # Generic matmul flattens batch and multiply-sharded matrix modes,
            # which DTensor cannot always unflatten. Use bmm directly and
            # perform shape changes only on local buffers.
            local = value.to_local(grad_placements=value.placements)
            local = local.expand(tuple(shape) + tuple(local.shape[-2:]))
            local = local.reshape((math.prod(shape),) + tuple(local.shape[-2:]))
            placements = tuple(
                self.shard(1 if p.dim == value.ndim - 2 else 2)
                if p.is_shard()
                else self.replicate()
                for p in value.placements
            )
            full_shape = (math.prod(shape),) + tuple(value.shape[-2:])
            return self.tensor_type.from_local(
                local,
                self.mesh,
                placements,
                run_check=False,
                shape=full_shape,
                stride=tuple(math.prod(full_shape[i + 1 :]) for i in range(3)),
            )

        value = torch.bmm(batched(left), batched(right))
        # Complete reductions before changing shape; a partial local result
        # must not be reinterpreted as an independently replicated value.
        placements = tuple(
            self.shard(p.dim) if p.is_shard() else self.replicate() for p in value.placements
        )
        value = value.redistribute(placements=placements)
        local = value.to_local(grad_placements=placements)
        local = local.reshape(tuple(shape) + tuple(local.shape[-2:]))
        full_shape = tuple(shape) + tuple(value.shape[-2:])
        expanded = tuple(
            self.shard(len(shape) + p.dim - 1) if p.is_shard() else p for p in placements
        )
        return self.tensor_type.from_local(
            local,
            self.mesh,
            expanded,
            run_check=False,
            shape=full_shape,
            stride=tuple(math.prod(full_shape[i + 1 :]) for i in range(len(full_shape))),
        )

    def contract(self, left, right, la, lb, shared, graph, step):
        layout = self.plan._schedules[graph][step]

        # Mode reordering keeps sharded bits first within each GEMM dimension.
        def ordered(labels):
            return tuple(x for x in layout if x in labels) + tuple(
                x for x in labels if x not in layout
            )

        a = ordered(tuple(x for x in la if x not in shared))
        b = ordered(tuple(x for x in lb if x not in shared))
        k = ordered(shared)
        value = self._gemm(
            self._matrix(left, la, a, k, layout), self._matrix(right, lb, k, b, layout)
        )
        prefix = value.ndim - 2
        placements = tuple(
            self.shard(prefix) if x in a else self.shard(prefix + 1) if x in b else self.replicate()
            for x in layout
        )
        value = value.redistribute(placements=placements)
        local = value.to_local(grad_placements=placements)
        out = a + b
        local = local.reshape(
            tuple(local.shape[:prefix]) + tuple(1 if x in layout else 2 for x in out)
        )
        shape = tuple(value.shape[:prefix]) + (2,) * len(out)
        full = self.tensor_type.from_local(
            local,
            self.mesh,
            self._placements(out, layout, prefix),
            run_check=False,
            shape=shape,
            stride=tuple(math.prod(shape[i + 1 :]) for i in range(len(shape))),
        )
        original = tuple(x for x in la if x not in shared) + tuple(x for x in lb if x not in shared)
        return full.permute(tuple(range(prefix)) + tuple(prefix + out.index(x) for x in original))

    def finish(self, value):
        return value.full_tensor()
