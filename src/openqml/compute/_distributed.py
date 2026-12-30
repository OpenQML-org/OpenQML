"""Communication-aware intermediate tensor distribution for exact contractions.

Each rank uses one CPU or accelerator device. A binary DeviceMesh maps quantum mode bits to
DTensor shards. Contractions become distributed GEMMs with explicit layouts;
scalar/readout outputs are replicated. Partial mode layouts retain replica axes
when their lower communication cost offsets duplicate local arithmetic.
"""

import hashlib
import math
import time
from dataclasses import dataclass, field, replace
from functools import lru_cache
from operator import itemgetter

from ..errors import BackendError, MissingDependencyError, ResourceError, ValidationError
from ..ir.core import integer
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import real
from ._contraction import TensorNetworkPlan
from .kernel import compute_context, compute_operation, get_compute_kernel, memory_budget

_COMPLEMENT_TABLE = bytes(range(255, -1, -1))
_FIRST_ITEM = itemgetter(0)


def _contiguous_stride(shape):
    n = len(shape)
    if n == 0:
        return ()
    if n == 1:
        return (1,)
    if n == 2:
        return (shape[1], 1)
    if n == 3:
        s2 = shape[2]
        return (shape[1] * s2, s2, 1)
    out = [1] * n
    acc = 1
    for i in range(n - 1, 0, -1):
        acc *= shape[i]
        out[i - 1] = acc
    return tuple(out)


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
    label_set = labels if isinstance(labels, (set, frozenset)) else frozenset(labels)
    sharded = 0
    for x in layout:
        if x is not None and x in label_set:
            sharded += 1
    return 1 << (len(labels) - sharded)


@lru_cache(maxsize=4096)
def _layouts_cached(la, lb, shared, old_a, old_b, bits, limit):
    shared_set = frozenset(shared)
    ab_set = frozenset(la) | frozenset(lb)
    retained = tuple(x for x in la + lb if x not in shared_set)
    reduced = tuple(shared)
    orders = (retained + reduced, reduced + retained, tuple(reversed(retained)) + reduced)
    nones = (None,) * bits
    result = [nones]
    seen = {nones}

    def preserve(layout):
        value = tuple(x if x in ab_set else None for x in layout)
        if value not in seen:
            seen.add(value)
            result.append(value)

    # Keeping a child's layout avoids communication at large intermediates.
    preserve(old_a)
    preserve(old_b)
    merged = list(old_a)
    merged_set = set(merged)
    for axis, mode in enumerate(old_b):
        if mode is not None and mode not in merged_set and merged[axis] is None:
            merged[axis] = mode
            merged_set.add(mode)
    preserve(merged)

    if len(result) >= limit:
        return tuple(result[:limit])

    for order in orders:
        n_order = len(order)
        max_start = n_order if n_order < limit else limit
        for start in range(max_start):
            rotated = order[start:] + order[:start]
            chosen = []
            chosen_seen = set()
            for x in rotated:
                if x is not None and x not in chosen_seen:
                    chosen_seen.add(x)
                    chosen.append(x)
                    if len(chosen) == bits:
                        break
            n_chosen = len(chosen)
            full_val = tuple(chosen) + nones[n_chosen:]
            if full_val not in seen:
                seen.add(full_val)
                result.append(full_val)
            upper = bits if bits < n_chosen else n_chosen
            for count in range(1, upper):
                val = full_val[:count] + nones[count:]
                if val not in seen:
                    seen.add(val)
                    result.append(val)
            if len(result) >= limit:
                return tuple(result[:limit])
    return tuple(result[:limit])


def _layouts(la, lb, shared, old_a, old_b, bits, limit):
    return _layouts_cached(
        tuple(la), tuple(lb), tuple(shared), tuple(old_a), tuple(old_b), bits, limit
    )


def _redistribution(labels, old, new, hardware):
    if len(old) != len(new):
        raise ValueError("zip() argument 2 is longer/shorter than argument 1")
    label_set = labels if isinstance(labels, (set, frozenset)) else frozenset(labels)
    # Replicate -> Shard takes a rank-local chunk. Only an existing shard that
    # changes ownership needs gathering/all-to-all communication.
    changes = 0
    sharded_old = 0
    sharded_new = 0
    for a, b in zip(old, new, strict=False):
        a_in = a is not None and a in label_set
        if a_in:
            sharded_old += 1
            if a != b:
                changes += 1
        if b is not None and b in label_set:
            sharded_new += 1
    if changes == 0:
        return (0.0, 0)
    min_sharded = sharded_old if sharded_old <= sharded_new else sharded_new
    size = 16 * (1 << (len(labels) - min_sharded))
    return (
        changes * (hardware.collective_latency + size / hardware.network_bandwidth),
        changes * size,
    )


def _materialize_schedule(node):
    rev = []
    while node is not None:
        node, layout = node
        rev.append(layout)
    rev.reverse()
    return tuple(rev)


def _plan_graph(graph, bits, hardware, budget, beam_width, max_layouts, charge, _work_state=None):
    desc, tensor_labels, labels, steps, _, _, _, _ = graph
    n_desc = len(desc)
    empty = (None,) * bits
    base_const = 2 * sum(1 << len(row) for row in tensor_labels)
    init_old_size = sum(1 << len(labels[i]) for i in range(n_desc))
    compute_flops = hardware.compute_flops
    memory_bandwidth = hardware.memory_bandwidth
    network_bandwidth = hardware.network_bandwidth
    collective_latency = hardware.collective_latency

    # Beam states hold (elapsed, sparse_live, schedule_node, peak, traffic, old_size).
    # Only tensors with non-empty layouts are stored in sparse_live; omitted IDs are empty.
    states = [(0.0, {}, None, 0, 0, init_old_size)]
    use_inline_work = _work_state is not None
    if use_inline_work:
        work_count, max_work = _work_state
    else:
        work_count = 0
        max_work = 0

    for k, (a, b, la, lb, shared, out) in enumerate(steps):
        la_t = tuple(la)
        lb_t = tuple(lb)
        shared_t = tuple(shared)
        la_set = frozenset(la_t)
        lb_set = frozenset(lb_t)
        shared_set = frozenset(shared_t)
        out_set = frozenset(out)
        len_la = len(la_t)
        len_lb = len(lb_t)
        len_out = len(out)
        full_work = 1 << (len_out + len(shared_t))
        out_id = n_desc + k

        # Cache layout-only properties across beam states within this step.
        layout_props = {}
        base_key_ids = {}
        next_states = {}
        replicated_key = None

        for elapsed, live, sched_node, peak, traffic, old_size in states:
            live_a = live.get(a, empty)
            live_b = live.get(b, empty)
            if live_a is empty:
                old_ea = 1 << len_la
            else:
                old_sharded_a = 0
                for x in live_a:
                    if x is not None and x in la_set:
                        old_sharded_a += 1
                old_ea = 1 << (len_la - old_sharded_a)
            if live_b is empty:
                old_eb = 1 << len_lb
            else:
                old_sharded_b = 0
                for x in live_b:
                    if x is not None and x in lb_set:
                        old_sharded_b += 1
                old_eb = 1 << (len_lb - old_sharded_b)

            state_base_ws = old_size + base_const + 4 * (old_ea + old_eb)
            base_old_size = old_size - old_ea - old_eb
            if a in live or b in live:
                base_live = {i: v for i, v in live.items() if i != a and i != b}
            else:
                base_live = live
            base_is_empty = not base_live
            base_sig = frozenset(base_live.items()) if not base_is_empty else ()
            base_id = base_key_ids.get(base_sig)
            if base_id is None:
                base_id = len(base_key_ids)
                base_key_ids[base_sig] = base_id

            for layout in _layouts_cached(la_t, lb_t, shared_t, live_a, live_b, bits, max_layouts):
                if use_inline_work:
                    work_count += 1
                    if work_count > max_work:
                        raise ResourceError("Distributed layout search exceeds max_layout_work.")
                else:
                    charge()

                props = layout_props.get(layout)
                if props is None:
                    new_a = tuple(x if x in la_set else None for x in layout)
                    new_b = tuple(x if x in lb_set else None for x in layout)
                    new_out = tuple(x if x in out_set else None for x in layout)
                    sharded_a = 0
                    sharded_b = 0
                    sharded_out = 0
                    reduced = 0
                    sharded_total = 0
                    for x in layout:
                        if x is not None:
                            sharded_total += 1
                            if x in la_set:
                                sharded_a += 1
                            if x in lb_set:
                                sharded_b += 1
                            if x in out_set:
                                sharded_out += 1
                            if x in shared_set:
                                reduced += 1
                    ea = 1 << (len_la - sharded_a)
                    eb = 1 << (len_lb - sharded_b)
                    eo = 1 << (len_out - sharded_out)
                    ea_eb_eo_4 = 4 * (ea + eb + eo)
                    partial_bytes = reduced * 16 * eo
                    reduced_lat = reduced * collective_latency
                    partial_comm = partial_bytes / network_bandwidth
                    work = full_work / (1 << sharded_total)
                    gemm = max(
                        work / compute_flops,
                        16 * (ea + eb + eo) / memory_bandwidth,
                    )
                    out_is_empty = new_out == empty
                    props = (
                        new_a,
                        new_b,
                        new_out,
                        ea,
                        eb,
                        eo,
                        ea_eb_eo_4,
                        partial_bytes,
                        reduced_lat,
                        partial_comm,
                        gemm,
                        out_is_empty,
                    )
                    layout_props[layout] = props
                else:
                    (
                        new_a,
                        new_b,
                        new_out,
                        ea,
                        eb,
                        eo,
                        ea_eb_eo_4,
                        partial_bytes,
                        reduced_lat,
                        partial_comm,
                        gemm,
                        out_is_empty,
                    ) = props

                # Conservatively reserve input permutation/redistribution,
                # GEMM output and collective buffers, excluding autodiff tapes.
                workspace = 16 * (state_base_ws + ea_eb_eo_4)
                if workspace > budget:
                    continue

                if live_a is empty:
                    comm_a = 0.0
                    bytes_a = 0
                else:
                    changes_a = 0
                    for oa, na in zip(live_a, new_a, strict=False):
                        if oa != na and oa in la_set:
                            changes_a += 1
                    if changes_a:
                        size_a = 16 * (old_ea if old_ea >= ea else ea)
                        comm_a = changes_a * (collective_latency + size_a / network_bandwidth)
                        bytes_a = changes_a * size_a
                    else:
                        comm_a = 0.0
                        bytes_a = 0

                if live_b is empty:
                    comm_b = 0.0
                    bytes_b = 0
                else:
                    changes_b = 0
                    for ob, nb in zip(live_b, new_b, strict=False):
                        if ob != nb and ob in lb_set:
                            changes_b += 1
                    if changes_b:
                        size_b = 16 * (old_eb if old_eb >= eb else eb)
                        comm_b = changes_b * (collective_latency + size_b / network_bandwidth)
                        bytes_b = changes_b * size_b
                    else:
                        comm_b = 0.0
                        bytes_b = 0

                comm = comm_a + comm_b + reduced_lat
                comm += partial_comm
                new_elapsed = elapsed + comm + gemm

                key = (base_id, new_out)
                prev = next_states.get(key)
                if prev is None or new_elapsed < prev[0]:
                    next_states[key] = (
                        new_elapsed,
                        base_live,
                        new_out,
                        out_is_empty,
                        (sched_node, layout),
                        workspace if workspace > peak else peak,
                        traffic + bytes_a + bytes_b + partial_bytes,
                        base_old_size + eo,
                    )
                    if base_is_empty and out_is_empty:
                        replicated_key = key

        if not next_states:
            raise ResourceError("No distributed layout fits the per-rank memory budget.")

        winners = sorted(next_states.values(), key=_FIRST_ITEM)[:beam_width]
        # Local chunking can look cheap before a later join needs a gather.
        # Retain the feasible fully replicated incumbent through the search so
        # a short beam cannot discard its zero-communication completion.
        if replicated_key is not None:
            replicated = next_states[replicated_key]
            if all(s is not replicated for s in winners):
                winners.append(replicated)

        states = []
        for (
            s_elapsed,
            s_base_live,
            s_new_out,
            s_out_is_empty,
            s_sched_node,
            s_peak,
            s_traffic,
            s_old_size,
        ) in winners:
            if s_out_is_empty:
                updated = s_base_live
            else:
                updated = dict(s_base_live)
                updated[out_id] = s_new_out
            states.append((s_elapsed, updated, s_sched_node, s_peak, s_traffic, s_old_size))

    if use_inline_work:
        _work_state[0] = work_count

    best = min(states, key=_FIRST_ITEM)
    return _materialize_schedule(best[2]), best[3], best[4], best[0]


@dataclass(frozen=True, eq=False)
class DistributedTensorPlan:
    circuit: object
    observables: tuple
    world_size: int
    interconnect: Interconnect
    max_memory_mb: float | None = None
    max_layout_work: int = 100_000
    beam_width: int = 4
    max_layouts: int = 12
    tensor_options: object = field(default_factory=dict)
    rematerialize: bool = True
    _plan: object = field(init=False, repr=False)
    _schedules: tuple = field(init=False, repr=False)
    _layout_digest: bytes = field(init=False, repr=False)
    _base_hasher: object = field(init=False, repr=False)
    _circuit_params: frozenset = field(init=False, repr=False)
    _expected_mesh_shape: tuple = field(init=False, repr=False)
    _step_cache: dict = field(init=False, repr=False)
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
        object.__setattr__(self, "max_memory_mb", budget / 2**20)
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
        work_state = [0, self.max_layout_work]
        bits = size.bit_length() - 1
        schedules, peak, traffic, seconds = [], 0, 0, 0.0
        for graph in plan._graphs:
            schedule, local, comm, elapsed = _plan_graph(
                graph,
                bits,
                self.interconnect,
                available,
                self.beam_width,
                self.max_layouts,
                None,
                _work_state=work_state,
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
            ("_base_hasher", hashlib.sha256(layout_digest)),
            ("_circuit_params", frozenset(plan.circuit.parameters)),
            ("_expected_mesh_shape", (2,) * bits),
            ("_step_cache", {}),
            ("working_bytes_per_rank", plan._metadata_bytes + max(peak, 16)),
            ("estimated_communication_bytes", traffic),
            ("estimated_seconds", seconds),
            ("layout_work", work_state[0]),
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

        if tuple(mesh.mesh.shape) != self._expected_mesh_shape:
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
            self._circuit_params,
            self._plan.active_parameters,
        )
        rows = max(1, math.prod(shape))
        metadata = self._plan._metadata_bytes
        io_bytes = 8 * (len(local) + len(self.observables))
        required = metadata + rows * (self.working_bytes_per_rank - metadata + io_bytes)
        available = memory_budget(self.max_memory_mb) * 2**20
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            available = min(available, free)
        if required > available:
            raise ResourceError("Distributed batch exceeds the per-rank memory budget.")

        fingerprint = self._base_hasher.copy()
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
        is_cpu = device.type == "cpu"
        for key, value in items:
            if not isinstance(value, torch.Tensor) or value.device != device:
                raise ValidationError("Distributed bindings must be tensors on the rank device.")
            fingerprint.update(
                repr((key, tuple(value.shape), value.dtype, value.requires_grad)).encode()
            )
            raw = value.detach()
            if not is_cpu:
                raw = raw.cpu()
            raw = raw.resolve_conj().resolve_neg().reshape(-1).contiguous()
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
            digest = hashlib.sha256(digest + bytes([return_report])).digest()
            status = 0
        except Exception as exc:
            error = exc
            status = 3
            if isinstance(exc, ValidationError):
                status = 1
            elif isinstance(exc, ResourceError):
                status = 2
            digest = bytes(32)
        buf = bytearray(65)
        buf[0] = status
        buf[1:33] = digest
        buf[33:65] = digest.translate(_COMPLEMENT_TABLE)
        packet = torch.frombuffer(buf, dtype=torch.uint8).to(device)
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
        executor = _DTensorExecutor(self, mesh, DTensor, Replicate, Shard, torch)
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


def _build_step_meta(layout, la, lb, shared):
    is_replicated = all(x is None for x in layout)
    layout_set = frozenset(x for x in layout if x is not None)
    shared_set = frozenset(shared)
    la_free = tuple(x for x in la if x not in shared_set)
    lb_free = tuple(x for x in lb if x not in shared_set)
    la_free_set = frozenset(la_free)
    lb_free_set = frozenset(lb_free)

    a = tuple(x for x in layout if x in la_free_set) + tuple(
        x for x in la_free if x not in layout_set
    )
    b = tuple(x for x in layout if x in lb_free_set) + tuple(
        x for x in lb_free if x not in layout_set
    )
    k = tuple(x for x in layout if x in shared_set) + tuple(
        x for x in shared if x not in layout_set
    )
    out = a + b
    original = la_free + lb_free

    la_idx = {x: i for i, x in enumerate(la)}
    lb_idx = {x: i for i, x in enumerate(lb)}
    out_idx = {x: i for i, x in enumerate(out)}
    orig_idx = {x: i for i, x in enumerate(original)}

    left_mode_perm = tuple(la_idx[x] for x in a + k)
    right_mode_perm = tuple(lb_idx[x] for x in k + b)
    out_mode_perm = tuple(out_idx[x] for x in original)

    left_perm_is_id = left_mode_perm == tuple(range(len(la)))
    right_perm_is_id = right_mode_perm == tuple(range(len(lb)))
    out_perm_is_id = out_mode_perm == tuple(range(len(out)))

    left_place_offsets = tuple(la_idx.get(x, -1) for x in layout)
    right_place_offsets = tuple(lb_idx.get(x, -1) for x in layout)
    orig_place_offsets = tuple(orig_idx.get(x, -1) for x in layout)

    dim_a = 1 << len(a)
    dim_k = 1 << len(k)
    dim_b = 1 << len(b)
    local_a = 1 << (len(a) - sum(x in la_free_set for x in layout_set))
    local_k = 1 << (len(k) - sum(x in shared_set for x in layout_set))
    local_b = 1 << (len(b) - sum(x in lb_free_set for x in layout_set))

    left_mat_kind = tuple(0 if x in la_free_set else 1 if x in shared_set else -1 for x in layout)
    right_mat_kind = tuple(0 if x in shared_set else 1 if x in lb_free_set else -1 for x in layout)
    out_mat_kind = tuple(0 if x in la_free_set else 1 if x in lb_free_set else -1 for x in layout)
    local_out_modes = tuple(1 if x in layout_set else 2 for x in out)
    full_out_modes = (2,) * len(out)

    return (
        is_replicated,
        len(la),
        len(lb),
        left_mode_perm,
        left_perm_is_id,
        right_mode_perm,
        right_perm_is_id,
        out_mode_perm,
        out_perm_is_id,
        left_place_offsets,
        right_place_offsets,
        orig_place_offsets,
        dim_a,
        dim_k,
        dim_b,
        local_a,
        local_k,
        local_b,
        left_mat_kind,
        right_mat_kind,
        out_mat_kind,
        local_out_modes,
        full_out_modes,
    )


class _DTensorExecutor:
    def __init__(self, plan, mesh, tensor_type, replicate, shard, torch_mod=None):
        self.plan, self.mesh = plan, mesh
        self.tensor_type, self.replicate, self.shard = tensor_type, replicate, shard
        if torch_mod is None:
            import torch as torch_mod
        self._torch = torch_mod
        self._rep = replicate()
        self._replicated = (self._rep,) * mesh.ndim
        self._replicated_list = list(self._replicated)
        self._shard_cache = {}
        self._step_cache = plan._step_cache

    def _get_shard(self, dim):
        s = self._shard_cache.get(dim)
        if s is None:
            s = self.shard(dim)
            self._shard_cache[dim] = s
        return s

    def _placements_from_offsets(self, offsets, prefix):
        rep = self._rep
        get_shard = self._get_shard
        return tuple(get_shard(prefix + off) if off >= 0 else rep for off in offsets)

    def _placements_from_mat_kind(self, kinds, row_dim, col_dim):
        rep = self._rep
        s_row = self._get_shard(row_dim)
        s_col = self._get_shard(col_dim)
        return tuple(s_row if k == 0 else s_col if k == 1 else rep for k in kinds)

    def _placements(self, labels, layout, prefix):
        rep = self._rep
        get_shard = self._get_shard
        return tuple(get_shard(prefix + labels.index(x)) if x in labels else rep for x in layout)

    def input(self, value, labels):
        return self.tensor_type.from_local(value, self.mesh, self._replicated_list, run_check=False)

    def _matrix_fast(
        self,
        value,
        n_labels,
        place_offsets,
        mode_perm,
        perm_is_id,
        dim_first,
        dim_second,
        local_first,
        local_second,
        mat_kind,
    ):
        prefix = value.ndim - n_labels
        placements = self._placements_from_offsets(place_offsets, prefix)
        if tuple(value.placements) != placements:
            value = value.redistribute(placements=placements)
        local = value.to_local(grad_placements=placements)
        if not perm_is_id:
            axes = tuple(range(prefix)) + tuple(prefix + i for i in mode_perm)
            local = local.permute(axes)
        shape = tuple(value.shape[:prefix]) + (dim_first, dim_second)
        local = local.reshape(tuple(local.shape[:prefix]) + (local_first, local_second))
        n_shape = len(shape)
        matrix_layout = self._placements_from_mat_kind(mat_kind, n_shape - 2, n_shape - 1)
        return self.tensor_type.from_local(
            local,
            self.mesh,
            matrix_layout,
            run_check=False,
            shape=shape,
            stride=_contiguous_stride(shape),
        )

    def _matrix(self, value, labels, first, second, layout):
        prefix = value.ndim - len(labels)
        placements = self._placements(labels, layout, prefix)
        if tuple(value.placements) != placements:
            value = value.redistribute(placements=placements)
        local = value.to_local(grad_placements=placements)
        axes = tuple(range(prefix)) + tuple(prefix + labels.index(x) for x in first + second)
        if axes != tuple(range(local.ndim)):
            local = local.permute(axes)
        shape = tuple(value.shape[:prefix]) + (1 << len(first), 1 << len(second))
        local_first = 1 << (len(first) - sum(x in first for x in layout if x is not None))
        local_second = 1 << (len(second) - sum(x in second for x in layout if x is not None))
        local = local.reshape(tuple(local.shape[:prefix]) + (local_first, local_second))
        n_shape = len(shape)
        s_row = self._get_shard(n_shape - 2)
        s_col = self._get_shard(n_shape - 1)
        rep = self._rep
        matrix_layout = tuple(
            s_row if x in first else s_col if x in second else rep for x in layout
        )
        return self.tensor_type.from_local(
            local,
            self.mesh,
            matrix_layout,
            run_check=False,
            shape=shape,
            stride=_contiguous_stride(shape),
        )

    def _gemm(self, left, right):
        torch = self._torch
        shape = torch.broadcast_shapes(left.shape[:-2], right.shape[:-2])
        if not shape:
            return torch.mm(left, right)

        rep = self._rep
        get_shard = self._get_shard
        batch_elems = math.prod(shape)

        def batched(value):
            if len(shape) == 1 and tuple(value.shape[:-2]) == shape:
                return value
            # Generic matmul flattens batch and multiply-sharded matrix modes,
            # which DTensor cannot always unflatten. Use bmm directly and
            # perform shape changes only on local buffers.
            local = value.to_local(grad_placements=value.placements)
            local = local.expand(tuple(shape) + tuple(local.shape[-2:]))
            local = local.reshape((batch_elems,) + tuple(local.shape[-2:]))
            row_dim = value.ndim - 2
            placements = tuple(
                get_shard(1 if p.dim == row_dim else 2) if p.is_shard() else rep
                for p in value.placements
            )
            full_shape = (batch_elems,) + tuple(value.shape[-2:])
            return self.tensor_type.from_local(
                local,
                self.mesh,
                placements,
                run_check=False,
                shape=full_shape,
                stride=_contiguous_stride(full_shape),
            )

        value = torch.bmm(batched(left), batched(right))
        # Complete reductions before changing shape; a partial local result
        # must not be reinterpreted as an independently replicated value.
        val_placements = tuple(value.placements)
        placements = tuple(get_shard(p.dim) if p.is_shard() else rep for p in val_placements)
        if val_placements != placements:
            value = value.redistribute(placements=placements)
        if len(shape) == 1:
            return value
        local = value.to_local(grad_placements=placements)
        local = local.reshape(tuple(shape) + tuple(local.shape[-2:]))
        full_shape = tuple(shape) + tuple(value.shape[-2:])
        n_batch = len(shape)
        expanded = tuple(get_shard(n_batch + p.dim - 1) if p.is_shard() else p for p in placements)
        return self.tensor_type.from_local(
            local,
            self.mesh,
            expanded,
            run_check=False,
            shape=full_shape,
            stride=_contiguous_stride(full_shape),
        )

    def contract(self, left, right, la, lb, shared, graph, step):
        cache_key = (graph, step)
        meta = self._step_cache.get(cache_key)
        if meta is None:
            meta = _build_step_meta(self.plan._schedules[graph][step], la, lb, shared)
            self._step_cache[cache_key] = meta

        (
            is_replicated,
            n_la,
            n_lb,
            left_mode_perm,
            left_perm_is_id,
            right_mode_perm,
            right_perm_is_id,
            out_mode_perm,
            out_perm_is_id,
            left_place_offsets,
            right_place_offsets,
            orig_place_offsets,
            dim_a,
            dim_k,
            dim_b,
            local_a,
            local_k,
            local_b,
            left_mat_kind,
            right_mat_kind,
            out_mat_kind,
            local_out_modes,
            full_out_modes,
        ) = meta

        if is_replicated:
            replicated = self._replicated
            if tuple(left.placements) != replicated:
                left = left.redistribute(placements=replicated)
            if tuple(right.placements) != replicated:
                right = right.redistribute(placements=replicated)
            ll = left.to_local(grad_placements=replicated)
            lr = right.to_local(grad_placements=replicated)
            l_prefix = ll.ndim - n_la
            r_prefix = lr.ndim - n_lb
            if not left_perm_is_id:
                ll = ll.permute(
                    tuple(range(l_prefix)) + tuple(l_prefix + i for i in left_mode_perm)
                )
            ll = ll.reshape(tuple(ll.shape[:l_prefix]) + (dim_a, dim_k))
            if not right_perm_is_id:
                lr = lr.permute(
                    tuple(range(r_prefix)) + tuple(r_prefix + i for i in right_mode_perm)
                )
            lr = lr.reshape(tuple(lr.shape[:r_prefix]) + (dim_k, dim_b))
            lo = self._torch.matmul(ll, lr)
            out_prefix = lo.ndim - 2
            lo = lo.reshape(tuple(lo.shape[:out_prefix]) + full_out_modes)
            if not out_perm_is_id:
                lo = lo.permute(
                    tuple(range(out_prefix)) + tuple(out_prefix + i for i in out_mode_perm)
                )
            return self.tensor_type.from_local(
                lo, self.mesh, self._replicated_list, run_check=False
            )

        m_left = self._matrix_fast(
            left,
            n_la,
            left_place_offsets,
            left_mode_perm,
            left_perm_is_id,
            dim_a,
            dim_k,
            local_a,
            local_k,
            left_mat_kind,
        )
        m_right = self._matrix_fast(
            right,
            n_lb,
            right_place_offsets,
            right_mode_perm,
            right_perm_is_id,
            dim_k,
            dim_b,
            local_k,
            local_b,
            right_mat_kind,
        )
        value = self._gemm(m_left, m_right)
        prefix = value.ndim - 2
        placements = self._placements_from_mat_kind(out_mat_kind, prefix, prefix + 1)
        if tuple(value.placements) != placements:
            value = value.redistribute(placements=placements)
        local = value.to_local(grad_placements=placements)
        local = local.reshape(tuple(local.shape[:prefix]) + local_out_modes)
        if not out_perm_is_id:
            local = local.permute(tuple(range(prefix)) + tuple(prefix + i for i in out_mode_perm))
        shape = tuple(value.shape[:prefix]) + full_out_modes
        return self.tensor_type.from_local(
            local,
            self.mesh,
            self._placements_from_offsets(orig_place_offsets, prefix),
            run_check=False,
            shape=shape,
            stride=_contiguous_stride(shape),
        )

    def finish(self, value):
        return value.full_tensor()
