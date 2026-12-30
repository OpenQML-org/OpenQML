"""Compiled exact circuit tensor contractions, with bounded paths and index slicing.

Ket/bra networks preserve arbitrary unitary circuit readouts. Their cost depends
on contraction width; highly entangled networks can still require exponential
work. No numerical tensor rank, singular-value cutoff or postselection is used.

Also provides a general-purpose BLAS-GEMM contraction engine (`contract`,
`contract_path`, `BinaryGEMMPlan`, `CompiledContraction`) with canonicalized
O(1) plan caching, zero-copy identity-permutation lowering, batched 3D GEMM,
and exact FLOP/size-aware path optimization across NumPy, PyTorch, and JAX.
"""

import heapq
import math
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field

from ..autodiff._common import _observables
from ..errors import MissingDependencyError, ResourceError, ValidationError, _require_mapping
from ..ir.compiler import _check_circuit_limits
from ..ir.core import integer
from ..ir.observables import Hamiltonian, PauliString
from ..sim.pauli import _domain_expressions, _domain_marker, _prepare_bindings
from .kernel import (
    _torch_checkpointing,
    _torch_compiling,
    compute_context,
    compute_operation,
    get_compute_kernel,
    memory_budget,
)

# ---------------------------------------------------------------------------
# Circuit tensor-network contraction planning & fast execution
# ---------------------------------------------------------------------------

_NUMPY_CONSTANTS = None


def _get_numpy_constants(ops):
    global _NUMPY_CONSTANTS
    if _NUMPY_CONSTANTS is None:
        from ..sim.dense import _I, _X, _Y, _Z

        consts = {p: ops.array(m) for p, m in zip("IXYZ", (_I, _X, _Y, _Z), strict=True)}
        consts["zero"] = ops.array((1, 0))
        _NUMPY_CONSTANTS = consts
    return _NUMPY_CONSTANTS


def _step(left, right):
    right_set = frozenset(right)
    shared = tuple(x for x in left if x in right_set)
    if not shared:
        return (), left + right
    shared_set = frozenset(shared)
    a = tuple(x for x in left if x not in shared_set)
    b = tuple(x for x in right if x not in shared_set)
    return shared, a + b


def _greedy(labels, charge, *, objective="size"):
    live = {i: tuple(x) for i, x in enumerate(labels)}
    live_sets = {}
    live_lens = {}
    owners = {}
    for i, indices in live.items():
        idx_set = frozenset(indices)
        if len(idx_set) != len(indices):
            raise ValidationError("Circuit tensor indices must have exactly two incidences.")
        live_sets[i] = idx_set
        live_lens[i] = len(indices)
        for x in indices:
            owners.setdefault(x, set()).add(i)
    heap, steps = [], []
    is_flops = objective == "flops"
    is_balanced = objective == "balanced"

    def add(a, b):
        if a > b:
            a, b = b, a
        charge(1)
        la_len = live_lens[a]
        lb_len = live_lens[b]
        n_shared = len(live_sets[a] & live_sets[b])
        union = la_len + lb_len - n_shared
        out_len = union - n_shared
        if is_flops:
            score = (union, out_len)
        elif is_balanced:
            m = out_len if out_len >= la_len else la_len
            if lb_len > m:
                m = lb_len
            score = (m, union)
        else:
            score = (out_len, union)
        heapq.heappush(heap, (*score, a, b))

    seen_pairs = set()
    for sites in owners.values():
        if len(sites) != 2:
            raise ValidationError("Circuit tensor indices must have exactly two incidences.")
        it = iter(sites)
        u, v = next(it), next(it)
        pair = (u, v) if u < v else (v, u)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            add(pair[0], pair[1])
    next_id = len(live)
    while len(live) > 1:
        while heap and (heap[0][2] not in live or heap[0][3] not in live):
            heapq.heappop(heap)
        if heap:
            _, _, a, b = heapq.heappop(heap)
        else:
            # Disconnected factors are multiplied only after their local edges.
            a, b = sorted(live, key=lambda i: (live_lens[i], i))[:2]
        la, lb = live[a], live[b]
        shared, out = _step(la, lb)
        steps.append((a, b, la, lb, shared, out))
        for x in shared:
            owners.pop(x, None)
        neighbors = set()
        for x in out:
            ox = owners[x]
            ox.difference_update((a, b))
            ox.add(next_id)
            neighbors.update(ox)
        del live[a], live[b], live_sets[a], live_sets[b], live_lens[a], live_lens[b]
        live[next_id] = out
        live_sets[next_id] = frozenset(out)
        live_lens[next_id] = len(out)
        neighbors.discard(next_id)
        for other in sorted(neighbors):
            add(other, next_id)
        next_id += 1
    return tuple(steps)


def _cotengra(labels, trials, charge):
    try:
        import cotengra as ctg
    except ImportError as exc:
        raise MissingDependencyError(
            'Install contraction search with: python -m pip install "openqml[compute]".'
        ) from exc
    charge(trials * len(labels))
    optimizer = ctg.HyperOptimizer(
        methods=["greedy"], max_repeats=trials, optlib="random", parallel=False, progbar=False
    )
    tree = optimizer.search(tuple(labels), (), {x: 2 for row in labels for x in row})
    live = list(range(len(labels)))
    indices = {i: tuple(x) for i, x in enumerate(labels)}
    steps = []
    for positions in tree.get_path():
        if (
            len(positions) != 2
            or len(set(positions)) != 2
            or any(i < 0 or i >= len(live) for i in positions)
        ):
            raise ValidationError("Contraction optimizer returned a nonbinary/invalid path.")
        a, b = (live[i] for i in positions)
        shared, out = _step(indices[a], indices[b])
        steps.append((a, b, indices[a], indices[b], shared, out))
        for i in sorted(positions, reverse=True):
            live.pop(i)
        node = len(labels) + len(steps) - 1
        indices[node] = out
        live.append(node)
    if len(live) != 1:
        raise ValidationError("Contraction optimizer returned an incomplete path.")
    return tuple(steps)


def _profile(labels, steps):
    live = [1 << len(row) for row in labels]
    total = sum(live)
    peak = total
    flops = 0
    largest = max(live, default=1)
    for a, b, la, lb, shared, out in steps:
        size = 1 << len(out)
        la_sz = live[a]
        lb_sz = live[b]
        cand_peak = total + 2 * (la_sz + lb_sz) + 3 * size
        if cand_peak > peak:
            peak = cand_peak
        flops += 8 << (len(la) + len(lb) - len(shared))
        total += size - la_sz - lb_sz
        live.append(size)
        if size > largest:
            largest = size
    return peak, flops, largest


def _network(circuit, observable, max_operations):
    from ..sim.readout import plan_readout

    reduced = plan_readout(circuit, (PauliString(observable),), max_operations=max_operations)
    c = reduced.circuit
    descriptors, labels = [], []
    next_index = 0
    ends = []
    for bra in (False, True):
        current = list(range(next_index, next_index + c.num_qubits))
        next_index += c.num_qubits
        for index in current:
            descriptors.append(("zero", None, bra))
            labels.append((index,))
        for op in c.operations:
            if op.name == "barrier":
                continue
            outgoing = tuple(range(next_index, next_index + len(op.qubits)))
            next_index += len(op.qubits)
            descriptors.append(("gate", op, bra))
            labels.append(outgoing + tuple(current[q] for q in op.qubits))
            for q, index in zip(op.qubits, outgoing, strict=True):
                current[q] = index
        ends.append(current)
    word = reduced.observables[0].paulis
    for q, p in enumerate(word):
        descriptors.append(("pauli", p, False))
        labels.append((ends[1][q], ends[0][q]))
    return c, tuple(descriptors), tuple(labels)


def _compile_flat_program(program):
    """Precompile identity-permutation flags and static shapes for zero-copy flat execution."""
    input_count = program.input_count
    sliced_nodes = tuple(i for i in range(input_count) if program.masks[i])
    flat_steps = []
    for k, ((a, b, *_), kernel) in enumerate(zip(program.steps, program.kernels, strict=True)):
        left_axes = kernel.left_axes
        right_axes = kernel.right_axes
        left_rank = kernel.left_rank
        right_rank = kernel.right_rank
        left_is_id = left_axes == tuple(range(left_rank))
        right_is_id = right_axes == tuple(range(right_rank))
        out_suffix = (2,) * kernel.output_rank
        flat_steps.append(
            (
                a,
                b,
                input_count + k,
                kernel,
                left_axes,
                right_axes,
                left_rank,
                right_rank,
                kernel.m,
                kernel.k,
                kernel.n,
                left_is_id,
                right_is_id,
                out_suffix,
            )
        )
    return (input_count, len(flat_steps), sliced_nodes, tuple(flat_steps))


def _run_flat_fast(flat_program, program, raw, assignment, ops, statistics=None):
    """Execute compiled circuit contraction with identity-permutation skip and direct BLAS GEMM."""
    input_count, n_steps, sliced_nodes, flat_steps = flat_program
    values = list(raw)
    if sliced_nodes:
        select = program.select
        for node in sliced_nodes:
            values[node] = select(node, values[node], assignment)
    values.extend([None] * n_steps)
    backend = ops.backend
    if backend == "numpy":
        ckernel = ops.kernel
        _use_kernel_mm = "matmul" in ckernel.__dict__ or ckernel.policy.max_memory_mb is not None
        _kmm = ckernel.matmul if _use_kernel_mm else None
        for (
            a,
            b,
            out_slot,
            _kernel,
            left_axes,
            right_axes,
            left_rank,
            right_rank,
            m,
            k_dim,
            n,
            left_is_id,
            right_is_id,
            out_suffix,
        ) in flat_steps:
            left = values[a]
            right = values[b]
            values[a] = values[b] = None
            na = left.ndim - left_rank
            nb = right.ndim - right_rank
            if na == 0 and nb == 0:
                lv = (
                    left.reshape(m, k_dim)
                    if left_is_id
                    else left.transpose(left_axes).reshape(m, k_dim)
                )
                rv = (
                    right.reshape(k_dim, n)
                    if right_is_id
                    else right.transpose(right_axes).reshape(k_dim, n)
                )
                val = _kmm(lv, rv) if _use_kernel_mm else (lv @ rv)
                values[out_slot] = val.reshape(out_suffix)
            else:
                if left_is_id:
                    lv = left.reshape(left.shape[:na] + (m, k_dim))
                else:
                    pa = tuple(range(na)) + tuple(na + i for i in left_axes)
                    lv = left.transpose(pa).reshape(left.shape[:na] + (m, k_dim))
                if right_is_id:
                    rv = right.reshape(right.shape[:nb] + (k_dim, n))
                else:
                    pb = tuple(range(nb)) + tuple(nb + i for i in right_axes)
                    rv = right.transpose(pb).reshape(right.shape[:nb] + (k_dim, n))
                val = _kmm(lv, rv) if _use_kernel_mm else (lv @ rv)
                values[out_slot] = val.reshape(val.shape[:-2] + out_suffix)
    elif backend == "torch":
        for (
            a,
            b,
            out_slot,
            kernel,
            left_axes,
            right_axes,
            left_rank,
            right_rank,
            m,
            k_dim,
            n,
            left_is_id,
            right_is_id,
            out_suffix,
        ) in flat_steps:
            left = values[a]
            right = values[b]
            values[a] = values[b] = None
            if left.is_cuda:
                values[out_slot] = kernel.apply(left, right, ops)
                continue
            na = left.ndim - left_rank
            nb = right.ndim - right_rank
            if na == 0 and nb == 0:
                lv = (
                    left.reshape(m, k_dim)
                    if left_is_id
                    else left.permute(left_axes).reshape(m, k_dim)
                )
                rv = (
                    right.reshape(k_dim, n)
                    if right_is_id
                    else right.permute(right_axes).reshape(k_dim, n)
                )
                values[out_slot] = (lv @ rv).reshape(out_suffix)
            else:
                if left_is_id:
                    lv = left.reshape(left.shape[:na] + (m, k_dim))
                else:
                    pa = tuple(range(na)) + tuple(na + i for i in left_axes)
                    lv = left.permute(pa).reshape(left.shape[:na] + (m, k_dim))
                if right_is_id:
                    rv = right.reshape(right.shape[:nb] + (k_dim, n))
                else:
                    pb = tuple(range(nb)) + tuple(nb + i for i in right_axes)
                    rv = right.permute(pb).reshape(right.shape[:nb] + (k_dim, n))
                val = lv @ rv
                values[out_slot] = val.reshape(val.shape[:-2] + out_suffix)
    else:
        for (
            a,
            b,
            out_slot,
            _kernel,
            left_axes,
            right_axes,
            left_rank,
            right_rank,
            m,
            k_dim,
            n,
            left_is_id,
            right_is_id,
            out_suffix,
        ) in flat_steps:
            left = values[a]
            right = values[b]
            values[a] = values[b] = None
            na = left.ndim - left_rank
            nb = right.ndim - right_rank
            if na == 0 and nb == 0:
                lv = (
                    left.reshape(m, k_dim)
                    if left_is_id
                    else left.transpose(left_axes).reshape(m, k_dim)
                )
                rv = (
                    right.reshape(k_dim, n)
                    if right_is_id
                    else right.transpose(right_axes).reshape(k_dim, n)
                )
                values[out_slot] = (lv @ rv).reshape(out_suffix)
            else:
                if left_is_id:
                    lv = left.reshape(left.shape[:na] + (m, k_dim))
                else:
                    pa = tuple(range(na)) + tuple(na + i for i in left_axes)
                    lv = left.transpose(pa).reshape(left.shape[:na] + (m, k_dim))
                if right_is_id:
                    rv = right.reshape(right.shape[:nb] + (k_dim, n))
                else:
                    pb = tuple(range(nb)) + tuple(nb + i for i in right_axes)
                    rv = right.transpose(pb).reshape(right.shape[:nb] + (k_dim, n))
                val = lv @ rv
                values[out_slot] = val.reshape(val.shape[:-2] + out_suffix)
    if statistics is not None:
        statistics["contractions_executed"] += n_steps
    return values[-1]


@dataclass(frozen=True, eq=False)
class TensorNetworkPlan:
    circuit: object
    observables: tuple
    max_memory_mb: float | None = None
    max_work: int = 1_000_000
    max_operations: int = 100_000
    max_slices: int | None = None
    max_flops: int = 1_000_000_000
    optimizer: str = "greedy"
    search_trials: int = 16
    rematerialize: bool = False
    reuse_intermediates: bool = False
    _parallel_workers: int = field(default=1, repr=False)
    _graphs: tuple = field(init=False, repr=False)
    _routes: tuple = field(init=False, repr=False)
    _metadata_bytes: int = field(init=False, repr=False)
    _domain_expressions: tuple = field(init=False, repr=False, default=())
    active_parameters: tuple = field(init=False)
    working_bytes: int = field(init=False)
    planning_work: int = field(init=False)
    _reuse_bytes: int = field(init=False, repr=False)
    _programs: tuple = field(init=False, repr=False)
    _flat_programs: tuple = field(init=False, repr=False)
    _automatic_memory: bool = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.rematerialize) is not bool:
            raise ValidationError("rematerialize must be a boolean.")
        if type(self.reuse_intermediates) is not bool:
            raise ValidationError("reuse_intermediates must be a boolean.")
        _check_circuit_limits(self.circuit, max_operations=self.max_operations)
        if self.circuit.has_effects:
            raise ValidationError("Circuit tensor contractions currently require unitary circuits.")
        if self.optimizer not in {"greedy", "portfolio", "cotengra"}:
            raise ValidationError("optimizer must be greedy, portfolio or cotengra.")
        for name in ("max_work", "max_operations", "max_flops", "search_trials"):
            integer(getattr(self, name), name, 1)
        if self.max_slices is not None:
            integer(self.max_slices, "max_slices", 1)
        integer(self._parallel_workers, "parallel_workers", 1)
        budget = memory_budget(self.max_memory_mb)
        if budget <= 0:
            raise ValidationError("max_memory_mb must be positive.")
        obs = _observables(self.observables, self.circuit.num_qubits, label="Tensor network")
        work = 0

        def charge(value):
            nonlocal work
            work += value
            if work > self.max_work:
                raise ResourceError("Tensor contraction planning exceeds max_work.")

        terms = [o.terms if isinstance(o, Hamiltonian) else (o,) for o in obs]
        charge(sum(len(t) for t in terms) * (1 + self.circuit.num_qubits))
        words = dict.fromkeys(
            t.paulis for ts in terms for t in ts if t.coefficient and set(t.paulis) != {"I"}
        )
        raw, metadata = [], 256 * work + 128 * len(obs)
        for word in words:
            c, desc, labels = _network(self.circuit, word, self.max_operations)
            charge(len(labels) + sum(len(row) for row in labels))
            metadata += 768 * len(labels) + 128 * sum(map(len, labels))
            if metadata >= budget * 2**20:
                raise ResourceError("Tensor contraction descriptors exceed max_memory_mb.")
            raw.append((c, desc, labels))
        capacity = int(budget * 2**20) - metadata
        reuse_bytes = capacity // 5 if self.reuse_intermediates else 0
        capacity -= reuse_bytes
        if capacity <= 0:
            raise ResourceError("Tensor contraction descriptors exceed max_memory_mb.")
        graphs, active, maximum, total_flops = [], set(), 1, 0
        target_slices = max(1, (self._parallel_workers + len(raw) - 1) // max(1, len(raw)))
        for c, desc, original in raw:
            sliced = []
            raw_storage = sum(1 << len(row) for row in original)
            if 16 * raw_storage >= capacity:
                raise ResourceError("Tensor input/slicing workspace exceeds the memory budget.")
            while True:
                sliced_set = frozenset(sliced)
                labels = (
                    tuple(tuple(x for x in row if x not in sliced_set) for row in original)
                    if sliced_set
                    else original
                )
                from ._contraction_path import depth_first, portfolio, slice_index

                if self.optimizer == "portfolio":
                    steps = portfolio(
                        labels,
                        charge,
                        _greedy,
                        _step,
                        _profile,
                        max(0, capacity // 16 - raw_storage),
                        self.search_trials,
                    )
                elif self.optimizer == "cotengra":
                    steps = _cotengra(labels, self.search_trials, charge)
                else:
                    steps = _greedy(labels, charge)
                if self.reuse_intermediates and self.optimizer != "portfolio":
                    steps = depth_first(labels, steps, _step)
                peak, flops, largest = _profile(labels, steps)
                needed = 16 * (peak + raw_storage)
                fits = needed <= capacity
                if fits and (1 << len(sliced)) >= target_slices:
                    break
                next_count = 1 << (len(sliced) + 1)
                if self.max_slices is not None and next_count > self.max_slices:
                    if fits:
                        break
                    raise ResourceError("No contraction path fits max_memory_mb within max_slices.")
                # Optional parallel slicing must not consume the mandatory
                # arithmetic budget on the assumption that slicing reduces work.
                if fits and max(1, flops) * next_count > self.max_flops - total_flops:
                    break
                # Every slice requires at least one evaluation. Avoid exploring
                # slice sets which cannot fit the remaining computation budget.
                if next_count > self.max_flops - total_flops:
                    raise ResourceError("Tensor contraction/slicing exceeds max_flops.")
                candidates = list(labels) + [s[-1] for s in steps]
                if self.optimizer == "portfolio":
                    selected = slice_index(
                        labels,
                        steps,
                        candidates,
                        capacity // 16 - raw_storage,
                        self.search_trials,
                        charge,
                    )
                else:
                    worst = max(candidates, key=len)
                    selected = max(
                        worst,
                        key=lambda x: sum(1 << len(row) for row in candidates if x in row),
                        default=None,
                    )
                if selected is None:
                    if fits:
                        break
                    raise ResourceError("Tensor input/slicing workspace exceeds the memory budget.")
                sliced.append(selected)
            total_flops += max(1, flops) * (1 << len(sliced))
            if total_flops > self.max_flops:
                raise ResourceError("Tensor contraction/slicing exceeds max_flops.")
            active.update(c.parameters)
            graphs.append((desc, original, labels, steps, tuple(sliced), needed, flops, largest))
            maximum = max(maximum, needed)
        indices = {word: i for i, word in enumerate(words)}
        routes = tuple(
            tuple(
                (t.coefficient, None if set(t.paulis) == {"I"} else indices[t.paulis])
                for t in ts
                if t.coefficient
            )
            for ts in terms
        )
        from ._contraction_program import ContractionProgram

        intern = {}
        programs = tuple(ContractionProgram(g, i, intern) for i, g in enumerate(graphs))
        flat_programs = tuple(_compile_flat_program(p) for p in programs)
        for name, value in (
            ("observables", obs),
            ("_graphs", tuple(graphs)),
            ("_routes", routes),
            ("_programs", programs),
            ("_flat_programs", flat_programs),
            ("_metadata_bytes", metadata),
            ("_domain_expressions", _domain_expressions(self.circuit)),
            ("working_bytes", metadata + maximum + reuse_bytes),
            ("_reuse_bytes", reuse_bytes),
            ("active_parameters", tuple(sorted(active))),
            ("planning_work", work),
            ("_automatic_memory", self.max_memory_mb is None),
            ("max_memory_mb", budget),
        ):
            object.__setattr__(self, name, value)

    @property
    def batch_capacity(self):
        return max(
            0,
            int(
                memory_budget(None if self._automatic_memory else self.max_memory_mb) * 2**20
                - self._metadata_bytes
                - self._reuse_bytes
            )
            // max(1, self.working_bytes - self._metadata_bytes - self._reuse_bytes),
        )

    def to_dict(self):
        return {
            "representation": "exact_circuit_tensor_network",
            "optimizer": self.optimizer,
            "rematerialize": self.rematerialize,
            "reuse_intermediates": self.reuse_intermediates,
            "reuse_cache_bytes": self._reuse_bytes,
            "execution": "compiled_gemm_with_demand_driven_subtrees",
            "num_qubits": self.circuit.num_qubits,
            "readouts": len(self.observables),
            "working_bytes": self.working_bytes,
            "planning_work": self.planning_work,
            "batch_capacity": self.batch_capacity,
            "contractions": [
                {
                    "tensors": len(g[0]),
                    "sliced_indices": len(g[4]),
                    "slices": 1 << len(g[4]),
                    "estimated_flops_per_slice": g[6],
                    "largest_intermediate_elements": g[7],
                }
                for g in self._graphs
            ],
            "exactness": "sum_all_slices; no_intentional_truncation; roundoff_remains",
            "memory_scope": "representation_admission; excludes_autodiff_tapes_and_process_RSS",
        }

    @compute_operation
    def evaluate(
        self,
        bindings=None,
        *,
        backend="numpy",
        like=None,
        batch_shape=None,
        return_report=False,
        batch_chunk_size=None,
    ):
        """Evaluate readouts; optionally return forward execution/cache counters."""
        if bindings is not None:
            _require_mapping(bindings)
        if type(return_report) is not bool:
            raise ValidationError("return_report must be a boolean.")
        if batch_chunk_size is not None:
            return self._evaluate_chunks(
                bindings,
                backend=backend,
                like=like,
                batch_shape=batch_shape,
                return_report=return_report,
                batch_chunk_size=batch_chunk_size,
            )
        statistics = (
            {
                "contractions_executed": 0,
                "subtree_cache_hits": 0,
                "slices_evaluated": 0,
                "cache_peak_bytes": 0,
                "cache_budget_bytes": self._reuse_bytes,
            }
            if return_report
            else None
        )
        if self.rematerialize and bindings and backend in {"torch", "jax"}:
            keys, values = tuple(bindings), tuple(bindings.values())
            kernel = get_compute_kernel()

            def forward(*arguments):
                with nullcontext() if _torch_compiling() else compute_context(kernel=kernel):
                    return self._evaluate(
                        dict(zip(keys, arguments, strict=True)),
                        backend=backend,
                        like=like,
                        batch_shape=batch_shape,
                        _statistics=statistics,
                    )

            if backend == "torch":
                from torch.utils.checkpoint import checkpoint

                result = (
                    checkpoint(forward, *values, use_reentrant=False, preserve_rng_state=False)
                    if all(_torch_checkpointing(value) for value in values)
                    else forward(*values)
                )
            else:
                import jax

                result = jax.checkpoint(forward)(*values)
        else:
            result = self._evaluate(
                bindings,
                backend=backend,
                like=like,
                batch_shape=batch_shape,
                _statistics=statistics,
            )
        return (result, dict(statistics)) if return_report else result

    def iter_evaluate(
        self,
        bindings=None,
        *,
        backend="numpy",
        like=None,
        batch_shape=None,
        batch_chunk_size=None,
        return_report=False,
    ):
        """Yield row-major native readout chunks while reusing the compiled plan.

        Broadcast parameter grids are gathered per chunk without constructing
        the full broadcasted grid. Each yield has shape [chunk_rows,readouts].
        Consumers control retained outputs; native gradients remain connected.
        """
        from ._tensor_batches import chunk_capacity, gather_rows

        if type(return_report) is not bool:
            raise ValidationError("return_report must be a boolean.")
        ops, local, shape = _prepare_bindings(
            bindings,
            backend,
            like,
            batch_shape,
            frozenset(self.circuit.parameters),
            self.active_parameters,
            numpy_copy=False,
        )
        total = math.prod(shape)
        if batch_chunk_size is not None:
            batch_chunk_size = integer(batch_chunk_size, "batch_chunk_size", 1)
        if not total:
            result = self.evaluate(
                bindings,
                backend=backend,
                like=like,
                batch_shape=batch_shape,
                return_report=return_report,
            )
            batch = (0, len(self.observables))
            if return_report:
                value, report = result
                yield value.reshape(batch), report
            else:
                yield result.reshape(batch)
            return
        with compute_context(kernel=ops.kernel):
            capacity = chunk_capacity(self, local, shape)
        size = capacity if batch_chunk_size is None else min(capacity, batch_chunk_size)
        for start in range(0, total, size):
            stop = min(start + size, total)
            chunk = gather_rows(local, shape, start, stop, ops)
            with compute_context(kernel=ops.kernel):
                result = self.evaluate(
                    chunk,
                    backend=backend,
                    like=like,
                    batch_shape=(stop - start,),
                    return_report=return_report,
                )
            yield result

    def _evaluate_chunks(
        self,
        bindings,
        *,
        backend,
        like,
        batch_shape,
        return_report,
        batch_chunk_size,
    ):
        size = integer(batch_chunk_size, "batch_chunk_size", 1)
        from ._tensor_batches import chunk_capacity

        ops, local, shape = _prepare_bindings(
            bindings,
            backend,
            like,
            batch_shape,
            frozenset(self.circuit.parameters),
            self.active_parameters,
            numpy_copy=False,
        )
        output_bytes = 16 * math.prod(shape) * len(self.observables)
        capacity = chunk_capacity(self, local, shape, output_bytes) if math.prod(shape) else size
        values, reports = [], []
        for chunk in self.iter_evaluate(
            bindings,
            backend=backend,
            like=like,
            batch_shape=batch_shape,
            batch_chunk_size=min(size, capacity),
            return_report=return_report,
        ):
            value, report = chunk if return_report else (chunk, None)
            values.append(value)
            if report is not None:
                reports.append(report)
        result = (
            ops.xp.cat(values, dim=0) if backend == "torch" else ops.xp.concatenate(values, axis=0)
        ).reshape(shape + (len(self.observables),))
        if not return_report:
            return result
        report = {
            key: max(r[key] for r in reports)
            if key in {"cache_peak_bytes", "cache_budget_bytes"}
            else sum(r[key] for r in reports)
            for key in reports[0]
        }
        report["chunks"] = len(reports)
        return result, report

    def _check_batch(self, rows, num_bindings):
        if (
            rows > self.batch_capacity
            or 8 * rows * (num_bindings + len(self.observables))
            > memory_budget(None if self._automatic_memory else self.max_memory_mb) * 2**20
            - self._metadata_bytes
        ):
            raise ResourceError("Tensor network batch exceeds max_memory_mb; reduce the batch.")

    def _evaluate(
        self,
        bindings=None,
        *,
        backend="numpy",
        like=None,
        batch_shape=None,
        _executor=None,
        _statistics=None,
        _slice_range=None,
        _include_identity=True,
    ):
        from ..sim.dense import _I, _X, _Y, _Z, _gate_matrix

        ops, local, shape = _prepare_bindings(
            bindings,
            backend,
            like,
            batch_shape,
            frozenset(self.circuit.parameters),
            self.active_parameters,
        )
        rows = math.prod(shape)
        if rows and _executor is None:
            self._check_batch(rows, len(local))
        zero = _domain_marker(self._domain_expressions, local, ops, shape)
        for value in local.values():
            zero = zero + (value * 0) ** 2
        if not rows:
            return ops.xp.broadcast_to(zero[..., None], shape + (len(self.observables),))
        if backend == "numpy":
            constants = _get_numpy_constants(ops)
        else:
            constants = {p: ops.array(m) for p, m in zip("IXYZ", (_I, _X, _Y, _Z), strict=True)}
            constants["zero"] = ops.array((1, 0))
        from ._contraction_reuse import ContractionReuse

        reuse = (
            ContractionReuse(self._reuse_bytes)
            if self.reuse_intermediates and _executor is None
            else None
        )
        readouts = []
        slice_offset = 0
        for graph_index, (desc, original, labels, steps, sliced, _, _, _) in enumerate(
            self._graphs
        ):
            count = 1 << len(sliced)
            if _slice_range is None:
                start, stop = 0, count
            else:
                start = max(0, _slice_range[0] - slice_offset)
                stop = min(count, _slice_range[1] - slice_offset)
                if start >= stop:
                    slice_offset += count
                    readouts.append(zero)
                    continue
            slice_offset += count
            # Gate tensors are pure functions of this call's bindings. Reuse
            # ket tensors for their conjugates and across all exact slices.
            gates, raw = {}, []
            for j, (kind, op, bra) in enumerate(desc):
                if kind == "gate":
                    key = (op.name, op.params, op.matrix)
                    if key not in gates:
                        gate_id = ("gate", key) if reuse else None
                        matrix = reuse.get(gate_id) if reuse else None
                        if matrix is None:
                            angles = tuple(p.evaluate(local) for p in op.params)
                            matrix = _gate_matrix(op.name, angles, ops, op.matrix)
                            if reuse:
                                reuse.put(gate_id, matrix)
                        gates[key] = matrix
                    matrix = gates[key]
                    value = ops.conj(matrix) if bra else matrix
                    value = value.reshape(value.shape[:-2] + (2,) * len(original[j]))
                else:
                    value = constants["zero" if kind == "zero" else op]
                raw.append(value)
            total = zero
            program = self._programs[graph_index]
            flat_program = self._flat_programs[graph_index]
            for assignment in range(start, stop):
                if _statistics is not None:
                    _statistics["slices_evaluated"] += 1
                if reuse is not None:
                    result = program.run(raw, assignment, reuse, ops, _statistics)
                    total = total + ops.real(result)
                    continue
                if _executor is None:
                    result = _run_flat_fast(
                        flat_program, program, raw, assignment, ops, _statistics
                    )
                    total = total + ops.real(result)
                    continue
                values = {}
                for j, value in enumerate(raw):
                    values[j] = _executor.input(program.select(j, value, assignment), labels[j])
                for k, (a, b, la, lb, shared, _) in enumerate(steps):
                    left, right = values.pop(a), values.pop(b)
                    result = _executor.contract(left, right, la, lb, shared, graph_index, k)
                    values[len(desc) + k] = result
                    if _statistics is not None:
                        _statistics["contractions_executed"] += 1
                result = next(iter(values.values()))
                result = _executor.finish(result)
                total = total + ops.real(result)
            readouts.append(total)
        outputs = []
        for route in self._routes:
            result = zero
            for coefficient, index in route:
                if index is None:
                    if _include_identity:
                        result = result + coefficient
                else:
                    result = result + coefficient * readouts[index]
            outputs.append(result)
        if _statistics is not None and reuse is not None:
            _statistics["cache_peak_bytes"] = reuse.peak_bytes
        return ops.real(ops.stack(outputs, axis=-1))


# ---------------------------------------------------------------------------
# General-purpose BLAS-GEMM & Batched-GEMM Tensor Contraction Engine
# ---------------------------------------------------------------------------

_MAX_CACHE_ENTRIES = 4096
_CONTRACTION_CACHE = {}
_BINARY_PLAN_CACHE = {}


def clear_contraction_cache():
    """Clear cached compiled contraction plans."""
    _CONTRACTION_CACHE.clear()
    _BINARY_PLAN_CACHE.clear()


def _detect_backend(operands):
    """Detect array backend ('numpy', 'torch', 'jax') without eager imports."""
    for op in operands:
        mod = type(op).__module__
        if mod == "torch" or mod.startswith("torch."):
            return "torch"
        if mod == "jax" or mod.startswith("jax.") or mod.startswith("jaxlib."):
            return "jax"
    return "numpy"


def _backend_module(backend):
    if backend == "torch":
        import torch

        return torch
    if backend == "jax":
        import jax.numpy as jnp

        return jnp
    import numpy as np

    return np


def _parse_einsum_subscripts(subscripts, shapes):
    """Parse einsum subscripts (with explicit/implicit output and ellipsis) into
    canonical labels.
    """
    eq = subscripts.replace(" ", "")
    lhs, arrow, rhs = eq.partition("->")
    terms = lhs.split(",")
    if len(terms) != len(shapes):
        raise ValueError(
            f"Number of operands ({len(shapes)}) does not match subscripts ({len(terms)})."
        )
    widths = []
    for term, shape in zip(terms, shapes, strict=True):
        if "..." in term:
            if term.count("...") > 1:
                raise ValueError("Multiple ellipses in a single operand subscript.")
            width = len(shape) - (len(term) - 3)
            if width < 0:
                raise ValueError(f"Operand shape {shape} has fewer dimensions than '{term}'.")
            widths.append(width)
        else:
            if len(shape) != len(term):
                raise ValueError(
                    f"Operand shape {shape} does not match subscript '{term}' of rank {len(term)}."
                )
            widths.append(0)
    max_ell = max(widths, default=0)
    ellipsis = tuple(f"\x00{i}" for i in range(max_ell))
    in_labels = []
    for term, width in zip(terms, widths, strict=True):
        if "..." in term:
            before, _, after = term.partition("...")
            row = tuple(before) + (ellipsis[-width:] if width else ()) + tuple(after)
        else:
            row = tuple(term)
        in_labels.append(row)
    if arrow:
        if "..." in rhs:
            if rhs.count("...") > 1:
                raise ValueError("Multiple ellipses in output subscript.")
            before, _, after = rhs.partition("...")
            out_labels = tuple(before) + ellipsis + tuple(after)
        else:
            out_labels = tuple(rhs)
        if len(set(out_labels)) != len(out_labels):
            raise ValueError("Output subscript includes repeated indices.")
    else:
        counts = Counter(x for row in in_labels for x in row)
        out_labels = ellipsis + tuple(
            sorted(x for x, c in counts.items() if c == 1 and not x.startswith("\x00"))
        )
    all_in = {x for row in in_labels for x in row}
    unknown = set(out_labels) - all_in
    if unknown:
        raise ValueError(f"Output subscript contains unknown indices: {sorted(unknown)}.")
    dim_sizes = {}
    for row, shape in zip(in_labels, shapes, strict=True):
        local_sizes = {}
        for label, extent in zip(row, shape, strict=True):
            local_prev = local_sizes.get(label)
            if local_prev is None:
                local_sizes[label] = extent
            elif local_prev != extent:
                raise ValueError(
                    f"Inconsistent dimension sizes for repeated index '{label}': {local_prev} vs "
                    f"{extent}."
                )
        for label, extent in local_sizes.items():
            prev = dim_sizes.get(label)
            if prev is None:
                dim_sizes[label] = extent
            elif prev != extent:
                if prev == 1:
                    dim_sizes[label] = extent
                elif extent != 1:
                    raise ValueError(
                        f"Inconsistent dimension sizes for index '{label}': {prev} vs {extent}."
                    )
    return tuple(in_labels), out_labels, dim_sizes


@dataclass(frozen=True)
class BinaryGEMMPlan:
    """Zero-overhead BLAS GEMM / batched 3D GEMM lowering for a binary contraction."""

    left_perm: tuple
    right_perm: tuple
    left_is_id: bool
    right_is_id: bool
    left_expand: tuple
    right_expand: tuple
    needs_left_expand: bool
    needs_right_expand: bool
    left_mat_shape: tuple
    right_mat_shape: tuple
    natural_shape: tuple
    out_perm: tuple
    out_is_id: bool
    out_shape: tuple
    is_hadamard: bool
    is_scalar_out: bool
    is_fast_id: bool
    flops: int
    out_size: int

    @classmethod
    def compile(cls, left_labels, right_labels, out_labels, left_shape, right_shape):
        """Compile or fetch a canonicalized BinaryGEMMPlan."""
        # Canonicalize index names so isomorphic equations share the same compiled plan.
        canon_map = {}
        for x in left_labels:
            if x not in canon_map:
                canon_map[x] = len(canon_map)
        for x in right_labels:
            if x not in canon_map:
                canon_map[x] = len(canon_map)
        c_left = tuple(canon_map[x] for x in left_labels)
        c_right = tuple(canon_map[x] for x in right_labels)
        c_out = tuple(canon_map[x] for x in out_labels)
        cache_key = (c_left, c_right, c_out, left_shape, right_shape)
        cached = _BINARY_PLAN_CACHE.get(cache_key)
        if cached is not None:
            return cached
        plan = cls._build(left_labels, right_labels, out_labels, left_shape, right_shape)
        if len(_BINARY_PLAN_CACHE) >= _MAX_CACHE_ENTRIES:
            _BINARY_PLAN_CACHE.clear()
        _BINARY_PLAN_CACHE[cache_key] = plan
        return plan

    @classmethod
    def _build(cls, left_labels, right_labels, out_labels, left_shape, right_shape):
        left_set = frozenset(left_labels)
        right_set = frozenset(right_labels)
        out_set = frozenset(out_labels)
        if len(left_set) != len(left_labels) or len(right_set) != len(right_labels):
            return None
        # Resolve broadcasted dimension extents per label.
        sizes = {}
        for label, ext in zip(left_labels, left_shape, strict=True):
            sizes[label] = ext
        for label, ext in zip(right_labels, right_shape, strict=True):
            prev = sizes.get(label)
            if prev is None or prev == 1:
                sizes[label] = ext
        # Order batch axes to maximize identity permutations on left and output.
        batch_set = left_set & right_set & out_set
        batch = tuple(x for x in out_labels if x in batch_set)
        contracted = tuple(x for x in left_labels if x in right_set and x not in out_set)
        free_a = tuple(x for x in left_labels if x not in batch_set and x not in right_set)
        free_b = tuple(x for x in right_labels if x not in batch_set and x not in left_set)
        # Ensure no unshared indices were dropped without pre-reduction.
        if (frozenset(free_a) | frozenset(free_b)) - out_set:
            return None
        natural = batch + free_a + free_b
        if frozenset(natural) != out_set:
            return None

        # Check pure Hadamard / elementwise product (no free or contracted axes).
        is_hadamard = not free_a and not free_b and not contracted
        left_pos = {x: i for i, x in enumerate(left_labels)}
        right_pos = {x: i for i, x in enumerate(right_labels)}
        left_perm = tuple(left_pos[x] for x in batch + free_a + contracted)
        right_perm = tuple(right_pos[x] for x in batch + contracted + free_b)
        left_is_id = left_perm == tuple(range(len(left_perm)))
        right_is_id = right_perm == tuple(range(len(right_perm)))

        # Contracted dimensions must match on both sides if one side is broadcast (1 vs K).
        contracted_set = frozenset(contracted)
        left_expand = tuple(
            sizes[x] if x in contracted_set else ext
            for x, ext in zip(left_labels, left_shape, strict=True)
        )
        right_expand = tuple(
            sizes[x] if x in contracted_set else ext
            for x, ext in zip(right_labels, right_shape, strict=True)
        )
        needs_left_expand = left_expand != left_shape
        needs_right_expand = right_expand != right_shape

        m = math.prod((sizes[x] for x in free_a), start=1)
        k = math.prod((sizes[x] for x in contracted), start=1)
        n = math.prod((sizes[x] for x in free_b), start=1)

        # Collapse matching batch dimensions into a single 3D batched GEMM (B, M, K) @ (B, K, N).
        left_batch_shape = tuple(left_expand[left_pos[x]] for x in batch)
        right_batch_shape = tuple(right_expand[right_pos[x]] for x in batch)
        if not batch:
            left_mat_shape = (m, k)
            right_mat_shape = (k, n)
        elif left_batch_shape == right_batch_shape:
            b_size = math.prod(left_batch_shape, start=1)
            left_mat_shape = (b_size, m, k)
            right_mat_shape = (b_size, k, n)
        else:
            left_mat_shape = left_batch_shape + (m, k)
            right_mat_shape = right_batch_shape + (k, n)

        natural_shape = tuple(sizes[x] for x in natural)
        natural_pos = {x: i for i, x in enumerate(natural)}
        out_perm = tuple(natural_pos[x] for x in out_labels)
        out_is_id = out_perm == tuple(range(len(out_perm)))
        out_shape = tuple(sizes[x] for x in out_labels)
        out_size = math.prod(out_shape, start=1)
        b_full = math.prod((sizes[x] for x in batch), start=1)
        flops = (2 * b_full * m * n * k) if k > 1 else (b_full * m * n)

        return cls(
            left_perm=left_perm,
            right_perm=right_perm,
            left_is_id=left_is_id,
            right_is_id=right_is_id,
            left_expand=left_expand,
            right_expand=right_expand,
            needs_left_expand=needs_left_expand,
            needs_right_expand=needs_right_expand,
            left_mat_shape=left_mat_shape,
            right_mat_shape=right_mat_shape,
            natural_shape=natural_shape,
            out_perm=out_perm,
            out_is_id=out_is_id,
            out_shape=out_shape,
            is_hadamard=is_hadamard,
            is_scalar_out=(len(out_shape) == 0),
            is_fast_id=(
                not is_hadamard
                and not needs_left_expand
                and not needs_right_expand
                and left_is_id
                and right_is_id
                and out_is_id
                and len(out_shape) > 0
            ),
            flops=flops,
            out_size=out_size,
        )

    def execute(self, left, right, backend="numpy"):
        """Execute binary contraction with zero-copy identity-permutation BLAS GEMM."""
        if self.is_fast_id:
            if backend == "torch" and left.dtype != right.dtype:
                import torch

                common_dtype = torch.promote_types(left.dtype, right.dtype)
                left = left.to(common_dtype)
                right = right.to(common_dtype)
            return (
                left.reshape(self.left_mat_shape) @ right.reshape(self.right_mat_shape)
            ).reshape(self.out_shape)
        if self.is_hadamard:
            if not self.left_is_id:
                left = (
                    left.permute(self.left_perm)
                    if backend == "torch"
                    else left.transpose(self.left_perm)
                )
            if not self.right_is_id:
                right = (
                    right.permute(self.right_perm)
                    if backend == "torch"
                    else right.transpose(self.right_perm)
                )
            res = left * right
            if self.is_scalar_out:
                return res.reshape(())
            return (
                res
                if self.out_is_id
                else (
                    res.permute(self.out_perm)
                    if backend == "torch"
                    else res.transpose(self.out_perm)
                )
            )

        if self.needs_left_expand:
            xp = _backend_module(backend)
            left = xp.broadcast_to(left, self.left_expand)
        if self.needs_right_expand:
            xp = _backend_module(backend)
            right = xp.broadcast_to(right, self.right_expand)

        if backend == "torch":
            lv = (
                left.reshape(self.left_mat_shape)
                if self.left_is_id
                else left.permute(self.left_perm).reshape(self.left_mat_shape)
            )
            rv = (
                right.reshape(self.right_mat_shape)
                if self.right_is_id
                else right.permute(self.right_perm).reshape(self.right_mat_shape)
            )
            res = lv @ rv
            if self.is_scalar_out:
                return res.reshape(())
            if self.out_is_id:
                return res.reshape(self.out_shape)
            return res.reshape(self.natural_shape).permute(self.out_perm)

        lv = (
            left.reshape(self.left_mat_shape)
            if self.left_is_id
            else left.transpose(self.left_perm).reshape(self.left_mat_shape)
        )
        rv = (
            right.reshape(self.right_mat_shape)
            if self.right_is_id
            else right.transpose(self.right_perm).reshape(self.right_mat_shape)
        )
        res = lv @ rv
        if self.is_scalar_out:
            return res.reshape(())
        if self.out_is_id:
            return res.reshape(self.out_shape)
        return res.reshape(self.natural_shape).transpose(self.out_perm)


@dataclass(frozen=True)
class UnaryContractionPlan:
    """Fast lowering for single-operand einsums (identity, transpose, trace, diagonal, sum)."""

    kind: str  # "identity", "transpose", "trace", "diagonal", "sum", "einsum"
    subscripts: str
    perm: tuple = ()
    sum_axes: tuple = ()
    is_scalar_out: bool = False

    @classmethod
    def compile(cls, in_labels, out_labels, subscripts):
        in_set = frozenset(in_labels)
        out_set = frozenset(out_labels)
        if len(in_set) == len(in_labels):
            if in_labels == out_labels:
                return cls("identity", subscripts, is_scalar_out=(len(out_labels) == 0))
            if in_set == out_set:
                pos = {x: i for i, x in enumerate(in_labels)}
                perm = tuple(pos[x] for x in out_labels)
                return cls("transpose", subscripts, perm=perm)
            sum_axes = tuple(i for i, x in enumerate(in_labels) if x not in out_set)
            kept = tuple(x for x in in_labels if x in out_set)
            pos = {x: i for i, x in enumerate(kept)}
            perm = tuple(pos[x] for x in out_labels)
            if perm == tuple(range(len(perm))):
                perm = ()
            return cls(
                "sum",
                subscripts,
                perm=perm,
                sum_axes=sum_axes,
                is_scalar_out=(len(out_labels) == 0),
            )
        if len(in_labels) == 2 and in_labels[0] == in_labels[1]:
            if len(out_labels) == 0:
                return cls("trace", subscripts, is_scalar_out=True)
            if len(out_labels) == 1 and out_labels[0] == in_labels[0]:
                return cls("diagonal", subscripts)
        return cls("einsum", subscripts, is_scalar_out=(len(out_labels) == 0))

    def execute(self, op, backend="numpy"):
        kind = self.kind
        if kind == "identity":
            return op.reshape(()) if self.is_scalar_out else op
        if kind == "transpose":
            return op.permute(self.perm) if backend == "torch" else op.transpose(self.perm)
        if kind == "trace":
            xp = _backend_module(backend)
            return xp.trace(op).reshape(())
        if kind == "diagonal":
            xp = _backend_module(backend)
            return xp.diagonal(op)
        if kind == "sum":
            res = op.sum(dim=self.sum_axes) if backend == "torch" else op.sum(axis=self.sum_axes)
            if self.is_scalar_out:
                return res.reshape(())
            if self.perm:
                return res.permute(self.perm) if backend == "torch" else res.transpose(self.perm)
            return res
        xp = _backend_module(backend)
        res = xp.einsum(self.subscripts, op)
        return res.reshape(()) if self.is_scalar_out else res


def _pair_output_labels(la, lb, remaining_counts, out_set):
    """Compute output labels for contracting two tensors in a multi-tensor network."""
    frozenset(la)
    lb_set = frozenset(lb)
    seen = set()
    out = []
    for x in la:
        if x not in seen:
            seen.add(x)
            # Keep if needed by output or by any remaining tensor outside {la, lb}.
            in_both = x in lb_set
            rem = remaining_counts[x] - (2 if in_both else 1)
            if rem > 0 or x in out_set:
                out.append(x)
    for x in lb:
        if x not in seen:
            seen.add(x)
            rem = remaining_counts[x] - 1
            if rem > 0 or x in out_set:
                out.append(x)
    return tuple(out)


def _dp_path(in_labels, out_labels, dim_sizes):
    """Exact FLOP-and-size-aware bitmask DP path optimizer for small networks (N <= 7)."""
    n = len(in_labels)
    out_set = frozenset(out_labels)
    total_counts = Counter(x for row in in_labels for x in row)
    # Precompute index sets and counts per subset bitmask.
    subset_labels = [None] * (1 << n)
    subset_size = [0] * (1 << n)
    for i in range(n):
        mask = 1 << i
        row = tuple(dict.fromkeys(in_labels[i]))
        subset_labels[mask] = row
        subset_size[mask] = math.prod((dim_sizes[x] for x in row), start=1)

    # For each subset mask, determine its external boundary indices.
    for mask in range(1, 1 << n):
        if mask & (mask - 1) == 0:
            continue
        lsb = mask & -mask
        rest = mask ^ lsb
        # Count occurrences of indices inside mask.
        counts = Counter()
        tmp = mask
        while tmp:
            bit = tmp & -tmp
            idx = bit.bit_length() - 1
            for x in set(in_labels[idx]):
                counts[x] += 1
            tmp ^= bit
        ext = []
        seen = set()
        for x in subset_labels[lsb] + subset_labels[rest]:
            if x not in seen:
                seen.add(x)
                if x in out_set or counts[x] < total_counts[x]:
                    ext.append(x)
        subset_labels[mask] = tuple(ext)
        subset_size[mask] = math.prod((dim_sizes[x] for x in ext), start=1)

    # DP table: dp[mask] = (total_flops, max_intermediate_size, split_left_mask)
    dp = [None] * (1 << n)
    for i in range(n):
        dp[1 << i] = (0, subset_size[1 << i], 0)

    for mask in range(1, 1 << n):
        if dp[mask] is not None:
            continue
        best_cost = None
        best_split = 0
        out_sz = subset_size[mask]
        # Iterate over proper non-empty submasks (canonicalized by lsb to avoid duplicates).
        lsb = mask & -mask
        sub = (mask - 1) & mask
        while sub:
            if sub & lsb:
                other = mask ^ sub
                f1, p1, _ = dp[sub]
                f2, p2, _ = dp[other]
                la = subset_labels[sub]
                lb = subset_labels[other]
                union_labels = frozenset(la) | frozenset(lb)
                union_sz = math.prod((dim_sizes[x] for x in union_labels), start=1)
                step_flops = (
                    2 * union_sz if len(union_labels) > len(subset_labels[mask]) else union_sz
                )
                total_f = f1 + f2 + step_flops
                peak_sz = max(p1, p2, out_sz)
                cost = (total_f, peak_sz)
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_split = sub
            sub = (sub - 1) & mask
        dp[mask] = (best_cost[0], best_cost[1], best_split)

    # Reconstruct binary contraction sequence in standard einsum_path (i, j) index format.
    live = list(range(n))
    pair_path = []

    def emit(mask):
        if mask & (mask - 1) == 0:
            return mask.bit_length() - 1
        left_mask = dp[mask][2]
        right_mask = mask ^ left_mask
        a_id = emit(left_mask)
        b_id = emit(right_mask)
        pos_a = live.index(a_id)
        pos_b = live.index(b_id)
        if pos_a > pos_b:
            pos_a, pos_b = pos_b, pos_a
        pair_path.append((pos_a, pos_b))
        live.pop(pos_b)
        live.pop(pos_a)
        new_id = n + len(pair_path) - 1
        live.append(new_id)
        return new_id

    full_mask = (1 << n) - 1
    emit(full_mask)
    total_flops, largest_int, _ = dp[full_mask]
    return tuple(pair_path), total_flops, largest_int


def _greedy_general_path(in_labels, out_labels, dim_sizes):
    """FLOP-and-size-aware greedy path optimizer with priority queue for N >= 3 networks."""
    n = len(in_labels)
    out_set = frozenset(out_labels)
    live = {i: tuple(dict.fromkeys(row)) for i, row in enumerate(in_labels)}
    live_sets = {i: frozenset(row) for i, row in live.items()}
    live_sizes = {i: math.prod((dim_sizes[x] for x in row), start=1) for i, row in live.items()}
    owners = {}
    for i, idx_set in live_sets.items():
        for x in idx_set:
            owners.setdefault(x, set()).add(i)

    heap = []

    def push_pair(a, b):
        if a > b:
            a, b = b, a
        la_s = live_sets[a]
        lb_s = live_sets[b]
        union_s = la_s | lb_s
        out_s = [
            x
            for x in union_s
            if x in out_set or len(owners[x]) > (2 if (x in la_s and x in lb_s) else 1)
        ]
        out_sz = math.prod((dim_sizes[x] for x in out_s), start=1)
        union_sz = math.prod((dim_sizes[x] for x in union_s), start=1)
        flops = 2 * union_sz if len(union_s) > len(out_s) else union_sz
        size_delta = out_sz - live_sizes[a] - live_sizes[b]
        heapq.heappush(heap, (size_delta, flops, out_sz, a, b))

    seen_pairs = set()
    for sites in owners.values():
        slist = sorted(sites)
        for idx_i in range(len(slist)):
            for idx_j in range(idx_i + 1, len(slist)):
                pair = (slist[idx_i], slist[idx_j])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    push_pair(pair[0], pair[1])

    live_order = list(range(n))
    pair_path = []
    total_flops = 0
    largest_int = max(live_sizes.values(), default=1)
    next_id = n

    while len(live) > 1:
        while heap and (heap[0][3] not in live or heap[0][4] not in live):
            heapq.heappop(heap)
        if heap:
            _, step_flops, out_sz, a, b = heapq.heappop(heap)
        else:
            # Disconnected components: contract two smallest live tensors.
            ordered = sorted(live, key=lambda i: (live_sizes[i], i))
            a, b = ordered[0], ordered[1]
            out_sz = live_sizes[a] * live_sizes[b]
            step_flops = out_sz
        pos_a = live_order.index(a)
        pos_b = live_order.index(b)
        if pos_a > pos_b:
            pos_a, pos_b = pos_b, pos_a
        pair_path.append((pos_a, pos_b))
        live_order.pop(pos_b)
        live_order.pop(pos_a)
        live_order.append(next_id)

        la, lb = live.pop(a), live.pop(b)
        la_s, lb_s = live_sets.pop(a), live_sets.pop(b)
        live_sizes.pop(a)
        live_sizes.pop(b)
        rem_counts = {x: len(owners[x]) for x in (la_s | lb_s)}
        out_row = _pair_output_labels(la, lb, rem_counts, out_set)
        out_s = frozenset(out_row)

        neighbors = set()
        for x in la_s | lb_s:
            ox = owners[x]
            ox.discard(a)
            ox.discard(b)
            if x in out_s:
                ox.add(next_id)
                neighbors.update(ox)
            elif not ox:
                del owners[x]

        live[next_id] = out_row
        live_sets[next_id] = out_s
        live_sizes[next_id] = out_sz
        total_flops += step_flops
        if out_sz > largest_int:
            largest_int = out_sz
        neighbors.discard(next_id)
        for other in sorted(neighbors):
            push_pair(other, next_id)
        next_id += 1

    return tuple(pair_path), total_flops, largest_int


@dataclass(frozen=True)
class CompiledContraction:
    """Cached, precompiled contraction plan (unary, binary GEMM, or multi-step GEMM tree)."""

    mode: str  # "unary", "binary", "multi", "fallback"
    subscripts: str
    unary: object = None
    binary: object = None
    pre_ops: tuple = ()
    steps: tuple = ()  # tuple of (pos_a, pos_b, BinaryGEMMPlan)
    final_unary: object = None
    path: tuple = ()
    flops: int = 0
    largest_intermediate: int = 1
    is_scalar_out: bool = False

    @classmethod
    def compile(cls, subscripts, shapes, optimize=True):
        in_labels, out_labels, dim_sizes = _parse_einsum_subscripts(subscripts, shapes)
        n = len(shapes)
        if n == 1:
            uplan = UnaryContractionPlan.compile(in_labels[0], out_labels, subscripts)
            out_sz = math.prod((dim_sizes[x] for x in out_labels), start=1)
            return cls(
                mode="unary",
                subscripts=subscripts,
                unary=uplan,
                path=((0,),),
                flops=math.prod(shapes[0], start=1),
                largest_intermediate=max(math.prod(shapes[0], start=1), out_sz),
                is_scalar_out=(len(out_labels) == 0),
            )

        # Check for per-operand pre-reductions (repeated indices or operand-only summed indices).
        out_set = frozenset(out_labels)
        label_appearances = Counter()
        for row in in_labels:
            for x in set(row):
                label_appearances[x] += 1

        pre_ops = []
        clean_labels = []
        clean_shapes = []
        has_pre = False
        for i, (row, shape) in enumerate(zip(in_labels, shapes, strict=True)):
            # Keep indices that appear in output or in at least one other operand.
            target = tuple(
                dict.fromkeys(x for x in row if x in out_set or label_appearances[x] > 1)
            )
            if target != row:
                has_pre = True
                # Build unary subscripts if no ellipsis characters present, else fallback.
                if any(x.startswith("\x00") for x in row):
                    return cls(
                        mode="fallback",
                        subscripts=subscripts,
                        path=tuple((0, 1) for _ in range(n - 1)),
                        is_scalar_out=(len(out_labels) == 0),
                    )
                u_eq = "".join(row) + "->" + "".join(target)
                uplan = UnaryContractionPlan.compile(row, target, u_eq)
                pre_ops.append((i, uplan))
                clean_labels.append(target)
                op_sizes = dict(zip(row, shape, strict=True))
                clean_shapes.append(tuple(op_sizes[x] for x in target))
            else:
                clean_labels.append(row)
                clean_shapes.append(shape)

        if n == 2 and not has_pre:
            bplan = BinaryGEMMPlan.compile(
                clean_labels[0], clean_labels[1], out_labels, clean_shapes[0], clean_shapes[1]
            )
            if bplan is not None:
                return cls(
                    mode="binary",
                    subscripts=subscripts,
                    binary=bplan,
                    path=((0, 1),),
                    flops=bplan.flops,
                    largest_intermediate=max(
                        math.prod(shapes[0], start=1),
                        math.prod(shapes[1], start=1),
                        bplan.out_size,
                    ),
                    is_scalar_out=bplan.is_scalar_out,
                )
            return cls(
                mode="fallback",
                subscripts=subscripts,
                path=((0, 1),),
                is_scalar_out=(len(out_labels) == 0),
            )

        # Choose contraction path for n >= 2 (multi-tensor or binary with pre-reductions).
        if n == 2:
            pair_path = ((0, 1),)
        elif optimize is False:
            pair_path = tuple((0, 1) for _ in range(n - 1))
        elif optimize == "optimal" or (optimize in (True, "auto") and n <= 7):
            pair_path, _, _ = _dp_path(clean_labels, out_labels, dim_sizes)
        elif optimize in (True, "auto", "greedy"):
            pair_path, _, _ = _greedy_general_path(clean_labels, out_labels, dim_sizes)
        elif isinstance(optimize, (list, tuple)):
            pair_path = tuple(tuple(p) for p in optimize)
        else:
            raise ValueError(f"Unsupported optimize mode: {optimize!r}")

        # Lower every binary step along pair_path to a precompiled BinaryGEMMPlan.
        live_labels = list(clean_labels)
        live_shapes = list(clean_shapes)
        rem_counts = Counter()
        for row in live_labels:
            for x in set(row):
                rem_counts[x] += 1

        compiled_steps = []
        total_flops = 0
        largest_int = max((math.prod(s, start=1) for s in clean_shapes), default=1)
        num_steps = len(pair_path)
        for step_idx, pair in enumerate(pair_path):
            pos_a, pos_b = pair
            if pos_a > pos_b:
                pos_a, pos_b = pos_b, pos_a
            la = live_labels[pos_a]
            lb = live_labels[pos_b]
            sa = live_shapes[pos_a]
            sb = live_shapes[pos_b]
            is_last = step_idx == num_steps - 1
            if is_last:
                step_out = out_labels
            else:
                step_out = _pair_output_labels(la, lb, rem_counts, out_set)
            bplan = BinaryGEMMPlan.compile(la, lb, step_out, sa, sb)
            if bplan is None:
                return cls(
                    mode="fallback",
                    subscripts=subscripts,
                    path=pair_path,
                    is_scalar_out=(len(out_labels) == 0),
                )
            compiled_steps.append((pos_a, pos_b, bplan))
            total_flops += bplan.flops
            if bplan.out_size > largest_int:
                largest_int = bplan.out_size
            # Update remaining label counts and live list.
            for x in set(la):
                rem_counts[x] -= 1
            for x in set(lb):
                rem_counts[x] -= 1
            for x in set(step_out):
                rem_counts[x] += 1
            live_labels.pop(pos_b)
            live_labels.pop(pos_a)
            live_shapes.pop(pos_b)
            live_shapes.pop(pos_a)
            live_labels.append(step_out)
            live_shapes.append(bplan.out_shape)

        return cls(
            mode="multi",
            subscripts=subscripts,
            pre_ops=tuple(pre_ops),
            steps=tuple(compiled_steps),
            path=pair_path,
            flops=total_flops,
            largest_intermediate=largest_int,
            is_scalar_out=(len(out_labels) == 0),
        )

    def execute(self, operands, backend="numpy"):
        mode = self.mode
        if mode == "binary":
            return self.binary.execute(operands[0], operands[1], backend)
        if mode == "unary":
            return self.unary.execute(operands[0], backend)
        if mode == "multi":
            live = list(operands)
            for idx, uplan in self.pre_ops:
                live[idx] = uplan.execute(live[idx], backend)
            for pos_a, pos_b, bplan in self.steps:
                # pos_a < pos_b guaranteed at compile time.
                right = live.pop(pos_b)
                left = live.pop(pos_a)
                live.append(bplan.execute(left, right, backend))
            return live[0]
        xp = _backend_module(backend)
        res = xp.einsum(self.subscripts, *operands)
        return res.reshape(()) if self.is_scalar_out else res


def _normalize_optimize_key(optimize):
    if isinstance(optimize, list):
        return tuple(tuple(p) for p in optimize)
    if isinstance(optimize, tuple):
        return tuple(tuple(p) if isinstance(p, (list, tuple)) else p for p in optimize)
    return optimize


def contract_path(subscripts, *operands, optimize=True):
    """Plan an exact FLOP-and-size-aware contraction path for an einsum expression.

    Returns ``(path, info)`` where ``path`` is a tuple of ``(i, j)`` index pairs
    and ``info`` summarizes estimated FLOPs and peak intermediate element count.
    """
    if not operands:
        raise ValueError("contract_path requires at least one operand.")
    shapes = tuple(tuple(op.shape) for op in operands)
    opt_key = _normalize_optimize_key(optimize)
    cache_key = (subscripts, shapes, opt_key)
    plan = _CONTRACTION_CACHE.get(cache_key)
    if plan is None:
        plan = CompiledContraction.compile(subscripts, shapes, optimize=optimize)
        if len(_CONTRACTION_CACHE) >= _MAX_CACHE_ENTRIES:
            _CONTRACTION_CACHE.clear()
        _CONTRACTION_CACHE[cache_key] = plan
    info = {
        "mode": plan.mode,
        "flops": plan.flops,
        "largest_intermediate": plan.largest_intermediate,
        "num_steps": len(plan.path),
    }
    return plan.path, info


def contract(subscripts, *operands, optimize=True):
    """Execute a tensor contraction using cached BLAS GEMM / batched GEMM lowering.

    Supports NumPy ndarrays, PyTorch tensors (preserving autograd), and JAX arrays
    with canonicalized O(1) plan caching and identity-permutation zero-copy fast paths.
    """
    n_ops = len(operands)
    if n_ops == 0:
        raise ValueError("contract requires at least one operand.")
    if n_ops == 2 and optimize is True:
        a, b = operands
        ta = type(a)
        if ta is type(b) and ta.__module__ == "numpy":
            cache_key = (subscripts, (a.shape, b.shape), True)
            plan = _CONTRACTION_CACHE.get(cache_key)
            if plan is not None and plan.mode == "binary":
                return plan.binary.execute(a, b, "numpy")
    backend = _detect_backend(operands)
    if backend == "numpy":
        # Avoid overhead of np.asarray when operands are already ndarrays.
        if not all(hasattr(op, "shape") and hasattr(op, "reshape") for op in operands):
            import numpy as np

            operands = tuple(np.asarray(op) for op in operands)
        shapes = tuple(op.shape for op in operands)
    else:
        shapes = tuple(tuple(op.shape) for op in operands)
    opt_key = True if optimize is True else _normalize_optimize_key(optimize)
    cache_key = (subscripts, shapes, opt_key)
    plan = _CONTRACTION_CACHE.get(cache_key)
    if plan is None:
        plan = CompiledContraction.compile(subscripts, shapes, optimize=optimize)
        if len(_CONTRACTION_CACHE) >= _MAX_CACHE_ENTRIES:
            _CONTRACTION_CACHE.clear()
        _CONTRACTION_CACHE[cache_key] = plan
    return plan.execute(operands, backend)
