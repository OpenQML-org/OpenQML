"""Tensor operations and memory-budgeted contraction path optimizer."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ..errors import ValidationError


@dataclass(frozen=True)
class ContractionCostReport:
    """Cost and memory summary for a tensor-network contraction plan."""

    flops: int
    peak_memory_bytes: int
    intermediate_rank: int
    sliced_indices: tuple[Any, ...]
    method: str


@dataclass(frozen=True)
class _PlannedPath:
    """Internal contraction schedule returned by path optimizers."""

    num_tensors: int
    steps: tuple[tuple[int, int, tuple[Any, ...]], ...]
    max_intermediate_rank: int
    max_intermediate_dim: int
    flops: int
    peak_memory_elements: int
    sliced_indices: tuple[Any, ...] = ()
    method: str = "greedy"


def _edge_dim(edges: Sequence[Any], size_dict: Mapping[Any, int]) -> int:
    dim = 1
    for edge in edges:
        dim *= size_dict[edge]
    return dim


def _infer_itemsize(tensors: Sequence[np.ndarray], default_itemsize: int = 16) -> int:
    if not tensors:
        return default_itemsize
    dtype = np.result_type(*(np.asarray(t).dtype for t in tensors))
    return int(dtype.itemsize)


def _greedy_plan(
    tensor_edges: Sequence[tuple[Any, ...]],
    size_dict: Mapping[Any, int],
    output_edges: tuple[Any, ...] = (),
) -> _PlannedPath:
    num_tensors = len(tensor_edges)
    if num_tensors == 0:
        return _PlannedPath(
            num_tensors=0,
            steps=(),
            max_intermediate_rank=0,
            max_intermediate_dim=1,
            flops=0,
            peak_memory_elements=1,
            method="greedy",
        )
    if num_tensors == 1:
        dim0 = _edge_dim(tensor_edges[0], size_dict)
        return _PlannedPath(
            num_tensors=1,
            steps=(),
            max_intermediate_rank=len(tensor_edges[0]),
            max_intermediate_dim=dim0,
            flops=0,
            peak_memory_elements=dim0,
            method="greedy",
        )
    if num_tensors == 2:
        edges_a = tuple(tensor_edges[0])
        edges_b = tuple(tensor_edges[1])
        out_set = set(output_edges)
        set_a = set(edges_a)
        set_b = set(edges_b)
        shared = set_a & set_b
        out_edges_list: list[Any] = []
        seen_out: set[Any] = set()
        for e in edges_a:
            if (e in out_set or e not in shared) and e not in seen_out:
                seen_out.add(e)
                out_edges_list.append(e)
        for e in edges_b:
            if (e in out_set or e not in shared) and e not in seen_out:
                seen_out.add(e)
                out_edges_list.append(e)
        out_e = tuple(out_edges_list)
        dim_a = _edge_dim(edges_a, size_dict)
        dim_b = _edge_dim(edges_b, size_dict)
        dim_out = _edge_dim(out_e, size_dict)
        flops = _edge_dim(tuple(set_a | set_b), size_dict)
        return _PlannedPath(
            num_tensors=2,
            steps=((0, 1, out_e),),
            max_intermediate_rank=max(len(edges_a), len(edges_b), len(out_e)),
            max_intermediate_dim=max(dim_a, dim_b, dim_out),
            flops=flops,
            peak_memory_elements=max(dim_a + dim_b, dim_out),
            method="greedy",
        )

    out_set = set(output_edges)
    edge_refcount: dict[Any, int] = {}
    active: dict[int, tuple[Any, ...]] = {}
    active_sets: dict[int, set[Any]] = {}
    active_dims: dict[int, int] = {}

    for i, edges in enumerate(tensor_edges):
        et = tuple(edges)
        es = set(et)
        active[i] = et
        active_sets[i] = es
        active_dims[i] = _edge_dim(et, size_dict)
        for e in es:
            edge_refcount[e] = edge_refcount.get(e, 0) + 1

    steps: list[tuple[int, int, tuple[Any, ...]]] = []
    next_id = num_tensors

    max_rank = max(len(e) for e in active.values())
    max_dim = max(active_dims.values())
    total_flops = 0
    current_mem = sum(active_dims.values())
    peak_mem = current_mem

    while len(active) > 1:
        ids = list(active.keys())
        best_score = None
        best_pair: tuple[int, int] | None = None
        best_out_edges: tuple[Any, ...] = ()
        best_flops = 0
        best_out_dim = 0

        edge_to_tensors: dict[Any, list[int]] = {}
        for tid in ids:
            for e in active_sets[tid]:
                edge_to_tensors.setdefault(e, []).append(tid)

        candidate_pairs: set[tuple[int, int]] = set()
        for tids in edge_to_tensors.values():
            n_tids = len(tids)
            if n_tids >= 2:
                for idx_a in range(n_tids):
                    ta = tids[idx_a]
                    for idx_b in range(idx_a + 1, n_tids):
                        tb = tids[idx_b]
                        candidate_pairs.add((ta, tb) if ta < tb else (tb, ta))

        if not candidate_pairs:
            sorted_ids = sorted(
                ids,
                key=lambda tid: (active_dims[tid], len(active[tid]), tid),
            )
            candidate_pairs.add((sorted_ids[0], sorted_ids[1]))

        for tid_a, tid_b in candidate_pairs:
            edges_a = active[tid_a]
            edges_b = active[tid_b]
            set_a = active_sets[tid_a]
            set_b = active_sets[tid_b]
            shared = set_a & set_b
            union_edges = set_a | set_b

            out_edges_list: list[Any] = []
            seen_out: set[Any] = set()
            for e in edges_a:
                if (e in out_set or e not in shared or edge_refcount.get(e, 0) > 2) and (
                    e not in seen_out
                ):
                    seen_out.add(e)
                    out_edges_list.append(e)
            for e in edges_b:
                if (e in out_set or e not in shared or edge_refcount.get(e, 0) > 2) and (
                    e not in seen_out
                ):
                    seen_out.add(e)
                    out_edges_list.append(e)

            out_edges = tuple(out_edges_list)
            out_dim = _edge_dim(out_edges, size_dict)
            flops = _edge_dim(tuple(union_edges), size_dict)
            in_dim = active_dims[tid_a] + active_dims[tid_b]
            score = (out_dim, out_dim - in_dim, flops, tid_a, tid_b)
            if best_score is None or score < best_score:
                best_score = score
                best_pair = (tid_a, tid_b)
                best_out_edges = out_edges
                best_flops = flops
                best_out_dim = out_dim

        assert best_pair is not None
        tid_a, tid_b = best_pair
        active.pop(tid_a)
        active.pop(tid_b)
        set_a = active_sets.pop(tid_a)
        set_b = active_sets.pop(tid_b)
        dim_a = active_dims.pop(tid_a)
        dim_b = active_dims.pop(tid_b)

        for e in set_a:
            rc = edge_refcount[e] - 1
            if rc == 0:
                edge_refcount.pop(e)
            else:
                edge_refcount[e] = rc
        for e in set_b:
            rc = edge_refcount[e] - 1
            if rc == 0:
                edge_refcount.pop(e)
            else:
                edge_refcount[e] = rc
        out_edge_set = set(best_out_edges)
        for e in out_edge_set:
            edge_refcount[e] = edge_refcount.get(e, 0) + 1

        out_id = next_id
        next_id += 1
        active[out_id] = best_out_edges
        active_sets[out_id] = out_edge_set
        active_dims[out_id] = best_out_dim
        steps.append((tid_a, tid_b, best_out_edges))

        max_rank = max(max_rank, len(best_out_edges))
        max_dim = max(max_dim, best_out_dim)
        total_flops += best_flops
        current_mem = current_mem - dim_a - dim_b + best_out_dim
        peak_mem = max(peak_mem, current_mem)

    return _PlannedPath(
        num_tensors=num_tensors,
        steps=tuple(steps),
        max_intermediate_rank=max_rank,
        max_intermediate_dim=max_dim,
        flops=total_flops,
        peak_memory_elements=peak_mem,
        method="greedy",
    )


def _branch_and_bound_plan(
    tensor_edges: Sequence[tuple[Any, ...]],
    size_dict: Mapping[Any, int],
    output_edges: tuple[Any, ...] = (),
    *,
    max_expansions: int = 50000,
) -> _PlannedPath:
    greedy_ref = _greedy_plan(tensor_edges, size_dict, output_edges=output_edges)
    num_tensors = len(tensor_edges)
    if num_tensors <= 2:
        return _PlannedPath(
            num_tensors=greedy_ref.num_tensors,
            steps=greedy_ref.steps,
            max_intermediate_rank=greedy_ref.max_intermediate_rank,
            max_intermediate_dim=greedy_ref.max_intermediate_dim,
            flops=greedy_ref.flops,
            peak_memory_elements=greedy_ref.peak_memory_elements,
            method="branch_and_bound",
        )

    out_set = set(output_edges)
    init_refcount: dict[Any, int] = {}
    for edges in tensor_edges:
        for e in set(edges):
            init_refcount[e] = init_refcount.get(e, 0) + 1

    best_flops = greedy_ref.flops
    best_peak = greedy_ref.peak_memory_elements
    best_rank = greedy_ref.max_intermediate_rank
    best_max_dim = greedy_ref.max_intermediate_dim
    best_steps = greedy_ref.steps

    init_mem = sum(_edge_dim(e, size_dict) for e in tensor_edges)
    init_max_rank = max(len(e) for e in tensor_edges)
    init_max_dim = max(_edge_dim(e, size_dict) for e in tensor_edges)

    visited: dict[tuple[int, ...], tuple[int, int]] = {}
    expansions = 0

    def _search(
        active: dict[int, tuple[Any, ...]],
        masks: dict[int, int],
        refcount: dict[Any, int],
        next_id: int,
        flops_so_far: int,
        current_mem: int,
        peak_mem: int,
        max_rank: int,
        max_dim: int,
        steps_so_far: list[tuple[int, int, tuple[Any, ...]]],
    ) -> None:
        nonlocal best_flops, best_peak, best_rank, best_max_dim, best_steps, expansions
        if expansions >= max_expansions:
            return
        if len(active) == 1:
            if (flops_so_far, peak_mem) < (best_flops, best_peak):
                best_flops = flops_so_far
                best_peak = peak_mem
                best_rank = max_rank
                best_max_dim = max_dim
                best_steps = tuple(steps_so_far)
            return

        state_key = tuple(sorted(masks.values()))
        prev = visited.get(state_key)
        if prev is not None and prev <= (flops_so_far, peak_mem):
            return
        visited[state_key] = (flops_so_far, peak_mem)
        expansions += 1

        ids = list(active.keys())
        edge_to_tensors: dict[Any, list[int]] = {}
        for tid in ids:
            for e in set(active[tid]):
                edge_to_tensors.setdefault(e, []).append(tid)

        candidate_pairs: set[tuple[int, int]] = set()
        for tids in edge_to_tensors.values():
            if len(tids) >= 2:
                for idx_a in range(len(tids)):
                    ta = tids[idx_a]
                    for idx_b in range(idx_a + 1, len(tids)):
                        tb = tids[idx_b]
                        pair = (ta, tb) if ta < tb else (tb, ta)
                        candidate_pairs.add(pair)

        if not candidate_pairs:
            sorted_ids = sorted(
                ids,
                key=lambda tid: (_edge_dim(active[tid], size_dict), len(active[tid]), tid),
            )
            candidate_pairs.add((sorted_ids[0], sorted_ids[1]))

        candidates = []
        for tid_a, tid_b in candidate_pairs:
            edges_a = active[tid_a]
            edges_b = active[tid_b]
            set_a = set(edges_a)
            set_b = set(edges_b)
            shared = set_a & set_b
            union_edges = set_a | set_b

            out_edges_list: list[Any] = []
            seen_out: set[Any] = set()
            for e in edges_a:
                if (e in out_set or e not in shared or refcount.get(e, 0) > 2) and (
                    e not in seen_out
                ):
                    seen_out.add(e)
                    out_edges_list.append(e)
            for e in edges_b:
                if (e in out_set or e not in shared or refcount.get(e, 0) > 2) and (
                    e not in seen_out
                ):
                    seen_out.add(e)
                    out_edges_list.append(e)
            out_edges = tuple(out_edges_list)
            step_flops = _edge_dim(tuple(union_edges), size_dict)
            out_dim = _edge_dim(out_edges, size_dict)
            candidates.append((out_dim, step_flops, tid_a, tid_b, out_edges))

        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        if not candidates:
            return

        min_step_flops = min(c[1] for c in candidates)
        if flops_so_far + min_step_flops > best_flops:
            return

        for out_dim, step_flops, tid_a, tid_b, out_edges in candidates:
            new_flops = flops_so_far + step_flops
            if new_flops > best_flops:
                continue

            edges_a = active[tid_a]
            edges_b = active[tid_b]
            dim_a = _edge_dim(edges_a, size_dict)
            dim_b = _edge_dim(edges_b, size_dict)
            new_mem = current_mem - dim_a - dim_b + out_dim
            new_peak = max(peak_mem, new_mem)
            if new_flops == best_flops and new_peak >= best_peak:
                continue

            next_active = dict(active)
            next_active.pop(tid_a)
            next_active.pop(tid_b)
            next_active[next_id] = out_edges

            next_masks = dict(masks)
            ma = next_masks.pop(tid_a)
            mb = next_masks.pop(tid_b)
            next_masks[next_id] = ma | mb

            next_ref = dict(refcount)
            for e in set(edges_a):
                next_ref[e] -= 1
                if next_ref[e] == 0:
                    next_ref.pop(e)
            for e in set(edges_b):
                next_ref[e] -= 1
                if next_ref[e] == 0:
                    next_ref.pop(e)
            for e in set(out_edges):
                next_ref[e] = next_ref.get(e, 0) + 1

            steps_so_far.append((tid_a, tid_b, out_edges))
            _search(
                next_active,
                next_masks,
                next_ref,
                next_id + 1,
                new_flops,
                new_mem,
                new_peak,
                max(max_rank, len(out_edges)),
                max(max_dim, out_dim),
                steps_so_far,
            )
            steps_so_far.pop()

    init_active = {i: tuple(edges) for i, edges in enumerate(tensor_edges)}
    init_masks = {i: (1 << i) for i in range(num_tensors)}
    _search(
        init_active,
        init_masks,
        init_refcount,
        num_tensors,
        0,
        init_mem,
        init_mem,
        init_max_rank,
        init_max_dim,
        [],
    )

    return _PlannedPath(
        num_tensors=num_tensors,
        steps=best_steps,
        max_intermediate_rank=best_rank,
        max_intermediate_dim=best_max_dim,
        flops=best_flops,
        peak_memory_elements=best_peak,
        method="branch_and_bound",
    )


@lru_cache(maxsize=2048)
def _plan_pair_contraction(
    edges_a: tuple[Any, ...],
    edges_b: tuple[Any, ...],
    out_edges: tuple[Any, ...],
) -> tuple[Any, ...]:
    """Compile and cache an execution plan for a binary tensor contraction."""
    ndim_a = len(edges_a)
    ndim_b = len(edges_b)
    ndim_out = len(out_edges)
    set_a = set(edges_a)
    set_b = set(edges_b)
    set_out = set(out_edges)

    if len(set_a) == ndim_a and len(set_b) == ndim_b and len(set_out) == ndim_out:
        if ndim_a == 0 or ndim_b == 0:
            cur_edges = edges_a + edges_b
            if cur_edges == out_edges:
                return ("scalar", None)
            if len(cur_edges) == ndim_out and set(cur_edges) == set_out:
                return ("scalar", tuple(cur_edges.index(e) for e in out_edges))

        shared = set_a & set_b
        if shared.isdisjoint(set_out):
            pos_b = {e: idx for idx, e in enumerate(edges_b)}
            contract_a: list[int] = []
            contract_b: list[int] = []
            for idx_a, e in enumerate(edges_a):
                idx_b = pos_b.get(e)
                if idx_b is not None:
                    contract_a.append(idx_a)
                    contract_b.append(idx_b)

            ca_set = set(contract_a)
            cb_set = set(contract_b)
            free_a = tuple(i for i in range(ndim_a) if i not in ca_set)
            free_b = tuple(i for i in range(ndim_b) if i not in cb_set)
            free_a_edges = tuple(edges_a[i] for i in free_a)
            free_b_edges = tuple(edges_b[i] for i in free_b)
            cur_edges = free_a_edges + free_b_edges
            if len(cur_edges) == ndim_out and set(cur_edges) == set_out:
                ca_t = tuple(contract_a)
                cb_t = tuple(contract_b)
                k = len(ca_t)
                if k == 0:
                    out_perm = (
                        None
                        if cur_edges == out_edges
                        else tuple(cur_edges.index(e) for e in out_edges)
                    )
                    return ("outer", out_perm)
                if not free_a and not free_b:
                    same_order = ca_t == cb_t and ca_t == tuple(range(k))
                    return ("dot", same_order, ca_t, cb_t)

                if ca_t == tuple(range(ndim_a - k, ndim_a)):
                    a_mode = 0  # trailing contracted -> reshape(M, C)
                elif ca_t == tuple(range(k)):
                    a_mode = 1  # leading contracted -> reshape(C, M).T
                else:
                    a_mode = 2  # general transpose

                if cb_t == tuple(range(k)):
                    b_mode = 0  # leading contracted -> reshape(C, N)
                elif cb_t == tuple(range(ndim_b - k, ndim_b)):
                    b_mode = 1  # trailing contracted -> reshape(N, C).T
                else:
                    b_mode = 2  # general transpose

                perm_a = free_a + ca_t
                perm_b = cb_t + free_b
                swap_out = bool(free_a and free_b and out_edges == free_b_edges + free_a_edges)
                out_perm = (
                    None
                    if (swap_out or cur_edges == out_edges)
                    else tuple(cur_edges.index(e) for e in out_edges)
                )
                return (
                    "gemm",
                    a_mode,
                    b_mode,
                    free_a,
                    free_b,
                    ca_t,
                    cb_t,
                    perm_a,
                    perm_b,
                    swap_out,
                    out_perm,
                )

        # Batched GEMM / elementwise path when shared edges appear in out_edges
        batch_set = shared & set_out
        if batch_set and set_out <= (set_a | set_b):
            pos_b = {e: idx for idx, e in enumerate(edges_b)}
            batch_edges = tuple(e for e in out_edges if e in batch_set)
            batch_a = tuple(edges_a.index(e) for e in batch_edges)
            batch_b = tuple(pos_b[e] for e in batch_edges)
            contract_edges = tuple(e for e in edges_a if e in shared and e not in batch_set)
            contract_a = tuple(edges_a.index(e) for e in contract_edges)
            contract_b = tuple(pos_b[e] for e in contract_edges)
            free_a = tuple(i for i, e in enumerate(edges_a) if e not in shared and e in set_out)
            free_b = tuple(i for i, e in enumerate(edges_b) if e not in shared and e in set_out)
            sum_a = tuple(i for i, e in enumerate(edges_a) if e not in shared and e not in set_out)
            sum_b = tuple(i for i, e in enumerate(edges_b) if e not in shared and e not in set_out)
            if not sum_a and not sum_b:
                cur_edges = (
                    batch_edges
                    + tuple(edges_a[i] for i in free_a)
                    + tuple(edges_b[i] for i in free_b)
                )
                out_perm = (
                    None if cur_edges == out_edges else tuple(cur_edges.index(e) for e in out_edges)
                )
                if not contract_a and not free_a and not free_b:
                    perm_a_ew = None if batch_a == tuple(range(ndim_a)) else batch_a
                    perm_b_ew = None if batch_b == tuple(range(ndim_b)) else batch_b
                    return ("elemwise", perm_a_ew, perm_b_ew, out_perm)

                nb = len(batch_a)
                k = len(contract_a)
                nf_a = len(free_a)
                nf_b = len(free_b)
                batch_lead_a = batch_a == tuple(range(nb))
                batch_lead_b = batch_b == tuple(range(nb))

                if (
                    batch_lead_a
                    and free_a == tuple(range(nb, nb + nf_a))
                    and contract_a == tuple(range(nb + nf_a, ndim_a))
                ):
                    a_mode = 0  # (B, M, C) zero-copy
                elif (
                    batch_lead_a
                    and contract_a == tuple(range(nb, nb + k))
                    and free_a == tuple(range(nb + k, ndim_a))
                ):
                    a_mode = 1  # (B, C, M).swapaxes(1, 2) zero-copy
                else:
                    a_mode = 2

                if (
                    batch_lead_b
                    and contract_b == tuple(range(nb, nb + k))
                    and free_b == tuple(range(nb + k, ndim_b))
                ):
                    b_mode = 0  # (B, C, N) zero-copy
                elif (
                    batch_lead_b
                    and free_b == tuple(range(nb, nb + nf_b))
                    and contract_b == tuple(range(nb + nf_b, ndim_b))
                ):
                    b_mode = 1  # (B, N, C).swapaxes(1, 2) zero-copy
                else:
                    b_mode = 2

                perm_a = batch_a + free_a + contract_a
                perm_b = batch_b + contract_b + free_b
                return (
                    "batched_gemm",
                    a_mode,
                    b_mode,
                    batch_a,
                    free_a,
                    free_b,
                    contract_a,
                    perm_a,
                    perm_b,
                    out_perm,
                )

    all_labels = list(dict.fromkeys((*edges_a, *edges_b, *out_edges)))
    sym = {edge: i for i, edge in enumerate(all_labels)}
    return (
        "einsum",
        tuple(sym[e] for e in edges_a),
        tuple(sym[e] for e in edges_b),
        tuple(sym[e] for e in out_edges),
    )


def _contract_pair(
    arr_a: np.ndarray,
    edges_a: tuple[Any, ...],
    arr_b: np.ndarray,
    edges_b: tuple[Any, ...],
    out_edges: tuple[Any, ...],
    *,
    xp=np,
) -> np.ndarray:
    # Both backends execute the same cached pair planning. The Torch path
    # never stages an intermediate tensor through NumPy.
    def transpose(array, axes):
        return np.transpose(array, axes) if xp is np else array.permute(tuple(axes))

    def contiguous(array):
        return array.flags.c_contiguous if xp is np else array.is_contiguous()

    plan = _plan_pair_contraction(edges_a, edges_b, out_edges)
    kind = plan[0]

    if kind == "gemm":
        (
            _,
            a_mode,
            b_mode,
            free_a,
            free_b,
            contract_a,
            contract_b,
            perm_a,
            perm_b,
            swap_out,
            out_perm,
        ) = plan
        sa = arr_a.shape
        sb = arr_b.shape

        # Fast 1D/2D direct BLAS path without shape tuple construction
        if arr_a.ndim <= 2 and arr_b.ndim <= 2 and len(contract_a) == 1:
            a_mat = arr_a if (arr_a.ndim == 1 or contract_a[0] == 1) else arr_a.T
            b_mat = arr_b if (arr_b.ndim == 1 or contract_b[0] == 0) else arr_b.T
            if swap_out and a_mat.ndim == 2 and b_mat.ndim == 2:
                return xp.matmul(b_mat.T, a_mat.T)
            res = xp.matmul(a_mat, b_mat)
            if out_perm is None:
                return res
            if res.ndim == 2:
                return res.T
            return transpose(res, out_perm)

        fa_shape = tuple(sa[i] for i in free_a)
        fb_shape = tuple(sb[i] for i in free_b)
        m_dim = math.prod(fa_shape)
        n_dim = math.prod(fb_shape)
        c_dim = math.prod(sa[i] for i in contract_a)

        if a_mode == 0 and contiguous(arr_a):
            a_2d = arr_a.reshape(m_dim, c_dim)
        elif a_mode == 1 and contiguous(arr_a):
            a_2d = arr_a.reshape(c_dim, m_dim).T
        else:
            a_2d = transpose(arr_a, perm_a).reshape(m_dim, c_dim)

        if b_mode == 0 and contiguous(arr_b):
            b_2d = arr_b.reshape(c_dim, n_dim)
        elif b_mode == 1 and contiguous(arr_b):
            b_2d = arr_b.reshape(n_dim, c_dim).T
        else:
            b_2d = transpose(arr_b, perm_b).reshape(c_dim, n_dim)

        if swap_out:
            return xp.matmul(b_2d.T, a_2d.T).reshape(*fb_shape, *fa_shape)

        res = xp.matmul(a_2d, b_2d).reshape(*fa_shape, *fb_shape)
        if out_perm is None:
            return res
        if res.ndim == 2:
            return res.T
        return transpose(res, out_perm)

    if kind == "batched_gemm":
        (
            _,
            a_mode,
            b_mode,
            batch_a,
            free_a,
            free_b,
            contract_a,
            perm_a,
            perm_b,
            out_perm,
        ) = plan
        sa = arr_a.shape
        sb = arr_b.shape
        b_shape = tuple(sa[i] for i in batch_a)
        fa_shape = tuple(sa[i] for i in free_a)
        fb_shape = tuple(sb[i] for i in free_b)
        b_dim = math.prod(b_shape)
        m_dim = math.prod(fa_shape)
        n_dim = math.prod(fb_shape)
        c_dim = math.prod(sa[i] for i in contract_a)

        if a_mode == 0 and contiguous(arr_a):
            a_3d = arr_a.reshape(b_dim, m_dim, c_dim)
        elif a_mode == 1 and contiguous(arr_a):
            a_3d = arr_a.reshape(b_dim, c_dim, m_dim).swapaxes(1, 2)
        else:
            a_3d = transpose(arr_a, perm_a).reshape(b_dim, m_dim, c_dim)

        if b_mode == 0 and contiguous(arr_b):
            b_3d = arr_b.reshape(b_dim, c_dim, n_dim)
        elif b_mode == 1 and contiguous(arr_b):
            b_3d = arr_b.reshape(b_dim, n_dim, c_dim).swapaxes(1, 2)
        else:
            b_3d = transpose(arr_b, perm_b).reshape(b_dim, c_dim, n_dim)

        res = xp.matmul(a_3d, b_3d).reshape(*b_shape, *fa_shape, *fb_shape)
        return res if out_perm is None else transpose(res, out_perm)

    if kind == "dot":
        _, same_order, contract_a, contract_b = plan
        if same_order and contiguous(arr_a) and contiguous(arr_b):
            result = xp.dot(arr_a.ravel(), arr_b.ravel())
            return np.asarray(result) if xp is np else result
        a_1d = (
            arr_a.ravel()
            if contract_a == tuple(range(arr_a.ndim)) and contiguous(arr_a)
            else transpose(arr_a, contract_a).reshape(-1)
        )
        b_1d = (
            arr_b.ravel()
            if contract_b == tuple(range(arr_b.ndim)) and contiguous(arr_b)
            else transpose(arr_b, contract_b).reshape(-1)
        )
        result = xp.dot(a_1d, b_1d)
        return np.asarray(result) if xp is np else result

    if kind == "elemwise":
        _, perm_a_ew, perm_b_ew, out_perm = plan
        a_ew = arr_a if perm_a_ew is None else transpose(arr_a, perm_a_ew)
        b_ew = arr_b if perm_b_ew is None else transpose(arr_b, perm_b_ew)
        res = a_ew * b_ew
        return res if out_perm is None else transpose(res, out_perm)

    if kind == "scalar":
        _, out_perm = plan
        res = arr_a * arr_b
        if xp is np:
            res = np.asarray(res)
        return res if out_perm is None else transpose(res, out_perm)

    if kind == "outer":
        _, out_perm = plan
        res = (
            np.multiply.outer(arr_a, arr_b)
            if xp is np
            else xp.outer(arr_a.reshape(-1), arr_b.reshape(-1)).reshape(arr_a.shape + arr_b.shape)
        )
        return res if out_perm is None else transpose(res, out_perm)

    _, subs_a, subs_b, subs_out = plan
    if xp is np:
        return np.einsum(arr_a, list(subs_a), arr_b, list(subs_b), list(subs_out), optimize=False)
    return xp.einsum(arr_a, list(subs_a), arr_b, list(subs_b), list(subs_out))


def _reduce_single_tensor_traces(
    arr: np.ndarray,
    edges: tuple[Any, ...],
    out_edges: tuple[Any, ...],
    *,
    xp=np,
) -> np.ndarray:
    def transpose(array, axes):
        return np.transpose(array, axes) if xp is np else array.permute(tuple(axes))

    if edges == out_edges and len(set(edges)) == len(edges):
        return arr
    set_in = set(edges)
    set_out = set(out_edges)
    if len(set_in) == len(edges) and len(set_out) == len(out_edges) and set_out <= set_in:
        if set_in == set_out:
            return transpose(arr, [edges.index(e) for e in out_edges])
        sum_axes = tuple(i for i, e in enumerate(edges) if e not in set_out)
        rem_edges = tuple(e for e in edges if e in set_out)
        reduced = arr.sum(axis=sum_axes)
        if rem_edges == out_edges:
            return reduced
        return transpose(reduced, [rem_edges.index(e) for e in out_edges])
    all_labels = list(dict.fromkeys((*edges, *out_edges)))
    sym = {edge: i for i, edge in enumerate(all_labels)}
    if xp is np:
        return np.einsum(arr, [sym[e] for e in edges], [sym[e] for e in out_edges], optimize=False)
    return xp.einsum(arr, [sym[e] for e in edges], [sym[e] for e in out_edges])


def _execute_planned_path(
    tensors: Sequence[np.ndarray],
    tensor_edges: Sequence[tuple[Any, ...]],
    plan: _PlannedPath,
    output_edges: tuple[Any, ...] = (),
    *,
    xp=np,
) -> np.ndarray:
    if not tensors:
        return np.array(1.0 + 0.0j)
    if len(tensors) == 1:
        return _reduce_single_tensor_traces(tensors[0], tensor_edges[0], output_edges, xp=xp)

    active_arr: dict[int, np.ndarray] = {i: arr for i, arr in enumerate(tensors)}
    active_edges: dict[int, tuple[Any, ...]] = {i: tuple(e) for i, e in enumerate(tensor_edges)}
    next_id = len(tensors)
    for tid_a, tid_b, out_edges in plan.steps:
        arr_a = active_arr.pop(tid_a)
        edges_a = active_edges.pop(tid_a)
        arr_b = active_arr.pop(tid_b)
        edges_b = active_edges.pop(tid_b)
        active_arr[next_id] = _contract_pair(arr_a, edges_a, arr_b, edges_b, out_edges, xp=xp)
        active_edges[next_id] = out_edges
        next_id += 1
    assert len(active_arr) == 1
    final_arr = next(iter(active_arr.values()))
    final_edges = next(iter(active_edges.values()))
    if final_edges != output_edges or len(set(final_edges)) != len(final_edges):
        return _reduce_single_tensor_traces(final_arr, final_edges, output_edges, xp=xp)
    return final_arr


def _select_slice_edge_static(
    tensor_edges: Sequence[tuple[Any, ...]],
    size_dict: Mapping[Any, int],
    plan: _PlannedPath,
    output_edges: tuple[Any, ...],
) -> Any | None:
    out_set = set(output_edges)
    candidates = {
        e for edges in tensor_edges for e in edges if e not in out_set and size_dict.get(e, 1) > 1
    }
    if not candidates:
        return None

    intermediate_sets: list[tuple[int, tuple[Any, ...]]] = [
        (_edge_dim(edges, size_dict), edges) for edges in tensor_edges
    ]
    for _, _, out_edges in plan.steps:
        intermediate_sets.append((_edge_dim(out_edges, size_dict), out_edges))

    max_dim = max((d for d, _ in intermediate_sets), default=1)
    best_score = None
    best_edge = None
    for edge in candidates:
        d_e = size_dict[edge]
        peak_hits = 0
        peak_savings = 0
        total_savings = 0
        for dim, edges in intermediate_sets:
            if edge in edges:
                saving = dim - (dim // d_e)
                total_savings += saving
                if dim == max_dim:
                    peak_hits += 1
                    peak_savings += saving
        score = (peak_hits, peak_savings, total_savings, d_e)
        if best_score is None or score > best_score:
            best_score = score
            best_edge = edge
    return best_edge


@lru_cache(maxsize=512)
def _plan_with_report_cached(
    method: str,
    budget: int | None,
    elem_bytes: int,
    edges_key: tuple[tuple[Any, ...], ...],
    output_edges: tuple[Any, ...],
    tensor_shapes: tuple[tuple[int, ...], ...],
    output_shapes: tuple[int, ...],
) -> tuple[
    _PlannedPath, ContractionCostReport, tuple[tuple[Any, ...], ...], tuple[tuple[Any, int], ...]
]:
    cur_sizes: dict[Any, int] = {}
    for edges, shape in zip(edges_key, tensor_shapes, strict=False):
        for e, dim in zip(edges, shape, strict=False):
            cur_sizes[e] = dim
    for e, dim in zip(output_edges, output_shapes, strict=False):
        cur_sizes[e] = dim

    out_bytes = _edge_dim(output_edges, cur_sizes) * elem_bytes
    if budget is not None and out_bytes > budget:
        raise ValidationError(
            f"Memory budget {budget} bytes is smaller than output tensor size ({out_bytes} bytes)."
        )

    cur_edges = list(edges_key)
    sliced: list[Any] = []
    slice_factor = 1

    def _plan_one(e_list: Sequence[tuple[Any, ...]], s_map: Mapping[Any, int]) -> _PlannedPath:
        if method == "branch_and_bound":
            return _branch_and_bound_plan(e_list, s_map, output_edges=output_edges)
        return _greedy_plan(e_list, s_map, output_edges=output_edges)

    cur_plan = _plan_one(cur_edges, cur_sizes)
    while budget is not None and (cur_plan.peak_memory_elements * elem_bytes) > budget:
        edge = _select_slice_edge_static(cur_edges, cur_sizes, cur_plan, output_edges)
        if edge is None:
            raise ValidationError(
                f"Cannot satisfy memory budget {budget} bytes: peak memory "
                f"{cur_plan.peak_memory_elements * elem_bytes} bytes "
                "with no remaining sliceable indices."
            )
        sliced.append(edge)
        slice_factor *= cur_sizes.pop(edge)
        cur_edges = [tuple(e for e in edges if e != edge) for edges in cur_edges]
        cur_plan = _plan_one(cur_edges, cur_sizes)

    final_plan = _PlannedPath(
        num_tensors=cur_plan.num_tensors,
        steps=cur_plan.steps,
        max_intermediate_rank=cur_plan.max_intermediate_rank,
        max_intermediate_dim=cur_plan.max_intermediate_dim,
        flops=cur_plan.flops * slice_factor,
        peak_memory_elements=cur_plan.peak_memory_elements,
        sliced_indices=tuple(sliced),
        method=method,
    )
    report = ContractionCostReport(
        flops=final_plan.flops,
        peak_memory_bytes=final_plan.peak_memory_elements * elem_bytes,
        intermediate_rank=final_plan.max_intermediate_rank,
        sliced_indices=final_plan.sliced_indices,
        method=method,
    )
    return final_plan, report, tuple(cur_edges), tuple(cur_sizes.items())


@lru_cache(maxsize=512)
def _ncon_binary_spec_cached(
    shape_a: tuple[int, ...],
    edges_a: tuple[int, ...],
    shape_b: tuple[int, ...],
    edges_b: tuple[int, ...],
) -> tuple[int, ...]:
    size_dict: dict[int, int] = {}
    neg_indices: set[int] = set()
    pos_counts: dict[int, int] = {}
    for idx, (shape, conn) in enumerate(((shape_a, edges_a), (shape_b, edges_b))):
        if len(conn) != len(shape):
            raise ValidationError(
                f"Tensor {idx} has ndim={len(shape)}, but connect list has length {len(conn)}."
            )
        for axis, label in enumerate(conn):
            if label == 0:
                raise ValidationError(
                    "NCON index 0 is invalid; use >0 for contracted or <0 for output."
                )
            dim = shape[axis]
            if label in size_dict and size_dict[label] != dim:
                raise ValidationError(
                    f"Dimension mismatch on NCON edge {label}: {size_dict[label]} vs {dim}."
                )
            size_dict[label] = dim
            if label < 0:
                neg_indices.add(label)
            else:
                pos_counts[label] = pos_counts.get(label, 0) + 1
    for label, cnt in pos_counts.items():
        if cnt < 2:
            raise ValidationError(
                f"Contracted NCON edge {label} appears only {cnt} time(s); expected >= 2."
            )
    return tuple(sorted(neg_indices, reverse=True))


class TensorContractionOptimizer:
    """Tensor contraction path optimizer supporting greedy, branch-and-bound, and index slicing."""

    def __init__(
        self,
        method: str = "greedy",
        *,
        max_memory_bytes: int | None = None,
        itemsize: int = 16,
    ) -> None:
        if method not in ("greedy", "branch_and_bound"):
            raise ValidationError(
                f"Unknown contraction optimizer method {method!r}; expected 'greedy' "
                f"or 'branch_and_bound'."
            )
        if max_memory_bytes is not None:
            if (
                isinstance(max_memory_bytes, bool)
                or not isinstance(max_memory_bytes, (int, np.integer))
                or int(max_memory_bytes) <= 0
            ):
                raise ValidationError("max_memory_bytes must be a positive integer.")
            max_memory_bytes = int(max_memory_bytes)
        if (
            isinstance(itemsize, bool)
            or not isinstance(itemsize, (int, np.integer))
            or int(itemsize) <= 0
        ):
            raise ValidationError("itemsize must be a positive integer.")
        self.method = method
        self.max_memory_bytes = max_memory_bytes
        self.itemsize = int(itemsize)

    @staticmethod
    def cache_info():
        """Return LRU cache statistics for contraction path planning."""
        return _plan_with_report_cached.cache_info()

    @staticmethod
    def cache_clear() -> None:
        """Clear contraction path planning, pairwise plan, and NCON binary spec LRU caches."""
        _plan_with_report_cached.cache_clear()
        _plan_pair_contraction.cache_clear()
        _ncon_binary_spec_cached.cache_clear()

    def plan_with_report(
        self,
        tensor_edges: Sequence[tuple[Any, ...]],
        size_dict: Mapping[Any, int],
        output_edges: tuple[Any, ...] = (),
        *,
        max_memory_bytes: int | None = None,
        itemsize: int | None = None,
    ) -> tuple[_PlannedPath, ContractionCostReport, list[tuple[Any, ...]], dict[Any, int]]:
        if max_memory_bytes is not None:
            if (
                isinstance(max_memory_bytes, bool)
                or not isinstance(max_memory_bytes, (int, np.integer))
                or int(max_memory_bytes) <= 0
            ):
                raise ValidationError("max_memory_bytes must be a positive integer.")
            budget = int(max_memory_bytes)
        else:
            budget = self.max_memory_bytes
        if itemsize is not None:
            if (
                isinstance(itemsize, bool)
                or not isinstance(itemsize, (int, np.integer))
                or int(itemsize) <= 0
            ):
                raise ValidationError("itemsize must be a positive integer.")
            elem_bytes = int(itemsize)
        else:
            elem_bytes = self.itemsize

        edges_key = tuple(tuple(e) for e in tensor_edges)
        out_key = tuple(output_edges)
        tensor_shapes = tuple(tuple(int(size_dict[e]) for e in edges) for edges in edges_key)
        out_shapes = tuple(int(size_dict[e]) for e in out_key)

        final_plan, report, cur_edges_t, cur_sizes_items = _plan_with_report_cached(
            self.method,
            budget,
            elem_bytes,
            edges_key,
            out_key,
            tensor_shapes,
            out_shapes,
        )
        return final_plan, report, list(cur_edges_t), dict(cur_sizes_items)

    def contract(
        self,
        tensors: Sequence[np.ndarray],
        tensor_edges: Sequence[tuple[Any, ...]],
        size_dict: Mapping[Any, int],
        output_edges: tuple[Any, ...] = (),
        *,
        max_memory_bytes: int | None = None,
        backend: str = "numpy",
    ) -> tuple[np.ndarray, ContractionCostReport]:
        if backend == "numpy":
            xp = np
            arrays = [np.asarray(t) for t in tensors]
            itemsize = _infer_itemsize(arrays, self.itemsize)
        elif backend == "torch":
            import torch

            xp = torch
            arrays = list(tensors)
            if any(not isinstance(a, torch.Tensor) for a in arrays):
                raise ValidationError("Torch contraction requires device tensors.")
            if arrays and any(
                a.device != arrays[0].device or a.dtype != arrays[0].dtype for a in arrays
            ):
                raise ValidationError("Torch contraction tensors must share device and dtype.")
            itemsize = arrays[0].element_size() if arrays else self.itemsize
        else:
            raise ValidationError("Unknown tensor contraction backend.")
        plan, report, sliced_edges, _ = self.plan_with_report(
            tensor_edges,
            size_dict,
            output_edges=output_edges,
            max_memory_bytes=max_memory_bytes,
            itemsize=itemsize,
        )
        if not arrays:
            return xp.asarray(1.0 + 0.0j), report

        if not plan.sliced_indices:
            res = _execute_planned_path(
                arrays, tensor_edges, plan, output_edges=output_edges, xp=xp
            )
            return res, report

        sliced_pos = {e: idx for idx, e in enumerate(plan.sliced_indices)}
        sliced_dims = [size_dict[e] for e in plan.sliced_indices]
        tensor_slice_specs: list[tuple[int, ...] | None] = []
        for edges in tensor_edges:
            spec = tuple(sliced_pos.get(e, -1) for e in edges)
            tensor_slice_specs.append(spec if any(p >= 0 for p in spec) else None)

        acc: np.ndarray | None = None
        full_slice = slice(None)
        for vals in itertools.product(*(range(d) for d in sliced_dims)):
            sub_arrays = [
                arr if spec is None else arr[tuple(vals[p] if p >= 0 else full_slice for p in spec)]
                for arr, spec in zip(arrays, tensor_slice_specs, strict=False)
            ]
            sub_res = _execute_planned_path(
                sub_arrays, sliced_edges, plan, output_edges=output_edges, xp=xp
            )
            if acc is None:
                acc = np.array(sub_res, copy=True) if xp is np else sub_res.clone()
            else:
                if xp is np:
                    acc += sub_res
                else:
                    acc = acc + sub_res
        assert acc is not None
        return acc, report


def ncon_contract(
    tensors: Sequence[np.ndarray],
    connects: Sequence[Sequence[int]],
    *,
    optimizer: TensorContractionOptimizer | str | None = None,
    max_memory_bytes: int | None = None,
) -> np.ndarray:
    """Contract a tensor network specified using NCON index conventions.

    Positive integers denote contracted edges; negative integers denote output free
    indices ordered descending (-1, -2, ...).
    """
    if len(tensors) != len(connects):
        raise ValidationError(
            f"Number of tensors ({len(tensors)}) must match number of connect lists ("
            f"{len(connects)})."
        )
    arrays = [np.asarray(t) for t in tensors]
    if not arrays:
        return np.array(1.0 + 0.0j)

    if optimizer is not None:
        if isinstance(optimizer, str):
            if optimizer not in ("greedy", "branch_and_bound"):
                raise ValidationError(
                    f"Unknown contraction optimizer method {optimizer!r}; expected "
                    f"'greedy' or 'branch_and_bound'."
                )
        elif not isinstance(optimizer, TensorContractionOptimizer):
            raise ValidationError(
                "optimizer must be None, a method string, or a TensorContractionOptimizer."
            )

    effective_budget = max_memory_bytes
    if effective_budget is None and isinstance(optimizer, TensorContractionOptimizer):
        effective_budget = optimizer.max_memory_bytes

    if len(arrays) == 2 and effective_budget is None:
        edges_a = tuple(int(c) for c in connects[0])
        edges_b = tuple(int(c) for c in connects[1])
        output_edges = _ncon_binary_spec_cached(arrays[0].shape, edges_a, arrays[1].shape, edges_b)
        return _contract_pair(arrays[0], edges_a, arrays[1], edges_b, output_edges)

    size_dict: dict[int, int] = {}
    neg_indices: set[int] = set()
    pos_counts: dict[int, int] = {}
    tensor_edges: list[tuple[int, ...]] = []

    for idx, (arr, conn) in enumerate(zip(arrays, connects, strict=False)):
        conn_tuple = tuple(int(c) for c in conn)
        if len(conn_tuple) != arr.ndim:
            raise ValidationError(
                f"Tensor {idx} has ndim={arr.ndim}, but connect list has length {len(conn_tuple)}."
            )
        for axis, label in enumerate(conn_tuple):
            if label == 0:
                raise ValidationError(
                    "NCON index 0 is invalid; use >0 for contracted or <0 for output."
                )
            dim = int(arr.shape[axis])
            if label in size_dict and size_dict[label] != dim:
                raise ValidationError(
                    f"Dimension mismatch on NCON edge {label}: {size_dict[label]} vs {dim}."
                )
            size_dict[label] = dim
            if label < 0:
                neg_indices.add(label)
            else:
                pos_counts[label] = pos_counts.get(label, 0) + 1
        tensor_edges.append(conn_tuple)

    for label, cnt in pos_counts.items():
        if cnt < 2:
            raise ValidationError(
                f"Contracted NCON edge {label} appears only {cnt} time(s); expected >= 2."
            )

    output_edges = tuple(sorted(neg_indices, reverse=True))

    if len(arrays) == 1 and effective_budget is None:
        return _reduce_single_tensor_traces(arrays[0], tensor_edges[0], output_edges)

    itemsize = _infer_itemsize(arrays)
    if optimizer is None:
        opt = TensorContractionOptimizer(
            "greedy", max_memory_bytes=max_memory_bytes, itemsize=itemsize
        )
    elif isinstance(optimizer, str):
        opt = TensorContractionOptimizer(
            optimizer, max_memory_bytes=max_memory_bytes, itemsize=itemsize
        )
    else:
        opt = optimizer

    result, _ = opt.contract(
        arrays,
        tensor_edges,
        size_dict,
        output_edges=output_edges,
        max_memory_bytes=max_memory_bytes,
    )
    return result


def _mode_n_product_unchecked(arr: np.ndarray, mat: np.ndarray, norm_mode: int) -> np.ndarray:
    """Fast BLAS mode-n product on validated inputs."""
    arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
    shape = arr_c.shape
    d_mode = shape[norm_mode]
    out_dim = mat.shape[0]
    if norm_mode == 0:
        out = np.matmul(mat, arr_c.reshape(d_mode, math.prod(shape[1:])))
        return out.reshape(out_dim, *shape[1:])
    if norm_mode == arr_c.ndim - 1:
        out = np.matmul(arr_c.reshape(math.prod(shape[:-1]), d_mode), mat.T)
        return out.reshape(*shape[:-1], out_dim)
    left_shape = shape[:norm_mode]
    right_shape = shape[norm_mode + 1 :]
    left_dim = math.prod(left_shape)
    right_dim = math.prod(right_shape)
    if right_dim == 1:
        out = np.matmul(arr_c.reshape(left_dim, d_mode), mat.T)
        return out.reshape(*left_shape, out_dim, *right_shape)
    if left_dim == 1:
        out = np.matmul(mat, arr_c.reshape(d_mode, right_dim))
        return out.reshape(*left_shape, out_dim, *right_shape)
    out = np.matmul(mat, arr_c.reshape(left_dim, d_mode, right_dim))
    return out.reshape(*left_shape, out_dim, *right_shape)


def mode_n_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """Compute the mode-n product T x_n M along tensor axis `mode`."""
    arr = np.asarray(tensor)
    mat = np.asarray(matrix)
    if arr.ndim == 0:
        raise ValidationError("mode_n_product requires a tensor with ndim >= 1.")
    if mat.ndim != 2:
        raise ValidationError(f"mode_n_product requires a 2D matrix, got ndim={mat.ndim}.")
    norm_mode = mode + arr.ndim if mode < 0 else mode
    if norm_mode < 0 or norm_mode >= arr.ndim:
        raise ValidationError(f"mode {mode} out of range for tensor with ndim={arr.ndim}.")
    if mat.shape[1] != arr.shape[norm_mode]:
        raise ValidationError(
            f"Matrix column dimension {mat.shape[1]} does not match tensor axis "
            f"{norm_mode} size {arr.shape[norm_mode]}."
        )
    return _mode_n_product_unchecked(arr, mat, norm_mode)


def _svd_safe(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Economy SVD with LAPACK gesvd fallback when gesdd fails to converge."""
    try:
        return np.linalg.svd(mat, full_matrices=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd as _scipy_svd

        return _scipy_svd(mat, full_matrices=False, lapack_driver="gesvd")


def _try_randomized_svd(
    mat: np.ndarray,
    max_rank: int,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Halko-Martinsson-Tropp subspace-iteration rSVD with a-posteriori sketch certification.

    Returns (u_trunc, s_trunc, vh_trunc, trunc_error) when the randomized range
    captures the matrix range to within 1e-11 relative Frobenius error on an
    independent test sketch, or None to fall back to exact QR/LAPACK SVD.
    """
    m, n = mat.shape
    min_dim = min(m, n)
    oversample = min(12, max(8, max_rank // 2), min_dim - max_rank)
    l_dim = max_rank + oversample
    if l_dim >= min_dim // 2:
        return None

    work_dtype = (
        mat.dtype
        if mat.dtype in (np.float32, np.float64, np.complex64, np.complex128)
        else np.result_type(mat.dtype, np.float64)
    )
    a = mat if mat.dtype == work_dtype else mat.astype(work_dtype, copy=False)
    is_complex = np.issubdtype(work_dtype, np.complexfloating)

    # Operate on the orientation with rows >= cols so Q has minimal width
    transposed = m < n
    if transposed:
        a_work = a.conj().T if is_complex else a.T
        cols = m
    else:
        a_work = a
        cols = n

    rng = np.random.default_rng([*a_work.shape, l_dim])
    # Draw range + 4 independent test-sketch vectors in matching dtype for pure BLAS3 GEMM
    omega_all = rng.standard_normal((cols, l_dim + 4)).astype(work_dtype, copy=False)
    y_all = a_work @ omega_all
    y = y_all[:, :l_dim]
    y_test = y_all[:, l_dim:]
    y_test_norm = float(np.linalg.norm(y_test))
    if y_test_norm == 0.0:
        return None

    q, _ = np.linalg.qr(y, mode="reduced")
    q_h = q.conj().T if is_complex else q.T
    res_test = y_test - q @ (q_h @ y_test)
    rel_res = float(np.linalg.norm(res_test)) / y_test_norm

    if rel_res > 1e-11:
        if rel_res > 0.25:
            return None
        # Single power iteration with QR re-orthogonalization for decaying spectra
        a_work_h = a_work.conj().T if is_complex else a_work.T
        z = a_work_h @ q
        qz, _ = np.linalg.qr(z, mode="reduced")
        y = a_work @ qz
        q, _ = np.linalg.qr(y, mode="reduced")
        q_h = q.conj().T if is_complex else q.T
        res_test = y_test - q @ (q_h @ y_test)
        rel_res = float(np.linalg.norm(res_test)) / y_test_norm
        if rel_res > 1e-11:
            return None

    b = q_h @ a_work  # shape (l_dim, cols)
    u_b, s, vh_b = _svd_safe(b)
    keep = int(np.count_nonzero(s > cutoff))
    if keep == 0 and s.shape[0] > 0:
        keep = 1
    keep = min(keep, max_rank)
    u_small = q @ u_b[:, :keep]
    vh_small = vh_b[:keep, :]
    trunc_error = 0.0 if (keep >= min_dim) else float(np.linalg.norm(s[keep:]))
    s_trunc = s[:keep]

    if transposed:
        u_out = np.ascontiguousarray(vh_small.conj().T if is_complex else vh_small.T)
        vh_out = np.ascontiguousarray(u_small.conj().T if is_complex else u_small.T)
        return u_out, s_trunc, vh_out, trunc_error
    return np.ascontiguousarray(u_small), s_trunc, np.ascontiguousarray(vh_small), trunc_error


def svd_truncate_tensor(
    tensor: np.ndarray,
    left_axes: Sequence[int],
    *,
    max_rank: int | None = None,
    cutoff: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute a truncated SVD across an arbitrary tensor bipartition.

    Returns (U, S, Vh, truncation_error).
    """
    arr = np.asarray(tensor)
    if arr.ndim < 2:
        raise ValidationError("svd_truncate_tensor requires a tensor with ndim >= 2.")
    if max_rank is not None:
        if (
            isinstance(max_rank, bool)
            or not isinstance(max_rank, (int, np.integer))
            or int(max_rank) < 1
        ):
            raise ValidationError("max_rank must be >= 1 when specified.")
        max_rank = int(max_rank)
    if (
        isinstance(cutoff, bool)
        or not isinstance(cutoff, (int, float, np.integer, np.floating))
        or not math.isfinite(float(cutoff))
        or float(cutoff) < 0.0
    ):
        raise ValidationError("cutoff must be finite and non-negative.")

    norm_left: list[int] = []
    seen: set[int] = set()
    for ax in left_axes:
        norm_ax = ax + arr.ndim if ax < 0 else ax
        if norm_ax < 0 or norm_ax >= arr.ndim:
            raise ValidationError(f"Axis {ax} out of range for tensor with ndim={arr.ndim}.")
        if norm_ax in seen:
            raise ValidationError(f"Duplicate axis {ax} in left_axes.")
        seen.add(norm_ax)
        norm_left.append(norm_ax)

    right_axes = [ax for ax in range(arr.ndim) if ax not in seen]
    if not norm_left or not right_axes:
        raise ValidationError("left_axes must form a non-trivial bipartition of tensor axes.")

    perm = norm_left + right_axes
    if perm == list(range(arr.ndim)):
        permuted = arr
    else:
        permuted = np.transpose(arr, perm)
    left_shape = tuple(arr.shape[ax] for ax in norm_left)
    right_shape = tuple(arr.shape[ax] for ax in right_axes)
    left_dim = math.prod(left_shape)
    right_dim = math.prod(right_shape)

    if not np.all(np.isfinite(arr)):
        raise ValidationError("svd_truncate_tensor input must contain only finite values.")

    mat = permuted.reshape(left_dim, right_dim)

    # Rank-1 boundary fast-path (avoids LAPACK SVD when min(left_dim, right_dim) == 1)
    if (left_dim == 1 and right_dim >= 1) or (right_dim == 1 and left_dim >= 1):
        work_dtype = (
            mat.dtype
            if mat.dtype in (np.float32, np.float64, np.complex64, np.complex128)
            else np.result_type(mat.dtype, np.float64)
        )
        real_dtype = np.finfo(work_dtype).dtype
        v = mat.reshape(-1).astype(work_dtype, copy=False)
        sigma = float(np.linalg.norm(v))
        s_trunc = np.array([sigma], dtype=real_dtype)
        if left_dim == 1:
            u_trunc = np.ones((*left_shape, 1), dtype=work_dtype)
            if sigma > 0.0:
                vh_trunc = (v / sigma).reshape(1, *right_shape)
            else:
                vh_flat = np.zeros((1, right_dim), dtype=work_dtype)
                vh_flat[0, 0] = 1.0
                vh_trunc = vh_flat.reshape(1, *right_shape)
        else:
            vh_trunc = np.ones((1, *right_shape), dtype=work_dtype)
            if sigma > 0.0:
                u_trunc = (v / sigma).reshape(*left_shape, 1)
            else:
                u_flat = np.zeros((left_dim, 1), dtype=work_dtype)
                u_flat[0, 0] = 1.0
                u_trunc = u_flat.reshape(*left_shape, 1)
        return u_trunc, s_trunc, vh_trunc, 0.0

    min_dim = min(left_dim, right_dim)

    # Adaptive randomized HMT SVD for low-rank large splits with exact residual check
    if max_rank is not None and min_dim >= 96 and max_rank <= min_dim // 4:
        rsvd_res = _try_randomized_svd(mat, max_rank, float(cutoff))
        if rsvd_res is not None:
            u_r, s_r, vh_r, trunc_error = rsvd_res
            keep = s_r.shape[0]
            return (
                u_r.reshape(*left_shape, keep),
                s_r,
                vh_r.reshape(keep, *right_shape),
                trunc_error,
            )

    # Economy QR-preconditioned exact SVD for strongly rectangular matrices
    if left_dim >= 2 * right_dim and right_dim >= 16:
        q, r = np.linalg.qr(mat, mode="reduced")
        u_r, s, vh = _svd_safe(r)
        keep = int(np.count_nonzero(s > cutoff))
        if keep == 0 and s.shape[0] > 0:
            keep = 1
        if max_rank is not None:
            keep = min(keep, int(max_rank))
        trunc_error = 0.0 if keep >= s.shape[0] else float(np.linalg.norm(s[keep:]))
        u_slice = q @ u_r[:, :keep]
        return (
            u_slice.reshape(*left_shape, keep),
            s[:keep],
            vh[:keep, :].reshape(keep, *right_shape),
            trunc_error,
        )

    if right_dim >= 2 * left_dim and left_dim >= 16:
        is_c = np.iscomplexobj(mat)
        mat_h = mat.conj().T if is_c else mat.T
        q, r = np.linalg.qr(mat_h, mode="reduced")
        r_h = r.conj().T if is_c else r.T
        u, s, vh_r = _svd_safe(r_h)
        keep = int(np.count_nonzero(s > cutoff))
        if keep == 0 and s.shape[0] > 0:
            keep = 1
        if max_rank is not None:
            keep = min(keep, int(max_rank))
        trunc_error = 0.0 if keep >= s.shape[0] else float(np.linalg.norm(s[keep:]))
        q_h = q.conj().T if is_c else q.T
        vh_slice = vh_r[:keep, :] @ q_h
        u_slice = u if keep == u.shape[1] else np.ascontiguousarray(u[:, :keep])
        return (
            u_slice.reshape(*left_shape, keep),
            s[:keep],
            vh_slice.reshape(keep, *right_shape),
            trunc_error,
        )

    u, s, vh = _svd_safe(mat)

    keep = int(np.count_nonzero(s > cutoff))
    if keep == 0 and s.shape[0] > 0:
        keep = 1
    if max_rank is not None:
        keep = min(keep, int(max_rank))

    trunc_error = 0.0 if keep >= s.shape[0] else float(np.linalg.norm(s[keep:]))
    u_slice = u if keep == u.shape[1] else np.ascontiguousarray(u[:, :keep])
    u_trunc = u_slice.reshape(*left_shape, keep)
    s_trunc = s[:keep]
    vh_trunc = vh[:keep, :].reshape(keep, *right_shape)
    return u_trunc, s_trunc, vh_trunc, trunc_error


def _unfold_mode(tensor: np.ndarray, mode: int) -> np.ndarray:
    if mode == 0:
        arr_c = tensor if tensor.flags.c_contiguous else np.ascontiguousarray(tensor)
        return arr_c.reshape(tensor.shape[0], -1)
    moved = np.moveaxis(tensor, mode, 0)
    return moved.reshape(tensor.shape[mode], -1)


def _left_singular_vectors(unfolded: np.ndarray, rank: int) -> np.ndarray:
    """Compute top `rank` left singular vectors via Hermitian Gram eigh or SVD fallback."""
    m, n = unfolded.shape
    if m < n and m >= 2:
        mat = (
            unfolded
            if unfolded.dtype in (np.float32, np.float64, np.complex64, np.complex128)
            else unfolded.astype(np.float64, copy=False)
        )
        gram = mat @ (mat.conj().T if np.iscomplexobj(mat) else mat.T)
        evals, evecs = np.linalg.eigh(gram)
        max_ev = float(evals[-1])
        min_kept = float(evals[-rank])
        if max_ev > 0.0 and min_kept > 1e-12 * max_ev:
            return np.ascontiguousarray(evecs[:, -rank:][:, ::-1])
    u, _, _ = np.linalg.svd(unfolded, full_matrices=(n < rank))
    return np.ascontiguousarray(u[:, :rank])


def tucker_decompose(
    tensor: np.ndarray,
    ranks: Sequence[int],
    *,
    max_iter: int = 15,
    tol: float = 1e-8,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Compute a Tucker decomposition using HOSVD initialization + HOOI refinement.

    Returns (core, factors, rel_error).
    """
    arr = np.ascontiguousarray(np.asarray(tensor))
    if arr.ndim < 1:
        raise ValidationError("tucker_decompose requires a tensor with ndim >= 1.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError("tucker_decompose input must contain only finite values.")
    if len(ranks) != arr.ndim:
        raise ValidationError(f"Expected {arr.ndim} ranks, got {len(ranks)}.")
    target_ranks = []
    for mode, (raw_r, dim) in enumerate(zip(ranks, arr.shape, strict=False)):
        if isinstance(raw_r, bool) or not isinstance(raw_r, (int, np.integer)):
            raise ValidationError(f"Rank for mode {mode} must be an integer in [1, {dim}].")
        r = int(raw_r)
        if r < 1 or r > dim:
            raise ValidationError(f"Rank {r} for mode {mode} must be in [1, {dim}].")
        target_ranks.append(r)
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or int(max_iter) < 0
    ):
        raise ValidationError("max_iter must be >= 0.")
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
        raise ValidationError("tol must be finite and >= 0.")

    ndim = arr.ndim
    # HOSVD initialization via Gram eigh / economy SVD.
    factors: list[np.ndarray] = []
    for mode in range(ndim):
        unfolded = _unfold_mode(arr, mode)
        factors.append(_left_singular_vectors(unfolded, target_ranks[mode]))

    factors_h = [np.ascontiguousarray(f.conj().T) for f in factors]
    norm_t = float(np.linalg.norm(arr))
    prev_core_norm: float | None = None
    core: np.ndarray | None = None

    compression_order = sorted(range(ndim), key=lambda m: target_ranks[m] / arr.shape[m])
    all_full_rank = all(r == d for r, d in zip(target_ranks, arr.shape, strict=False))

    # HOOI refinement with prefix-cached mode contractions.
    if not all_full_rank and max_iter > 0:
        for _ in range(max_iter):
            prefix = arr
            for idx, mode in enumerate(compression_order):
                y = prefix
                for m in compression_order[idx + 1 :]:
                    y = _mode_n_product_unchecked(y, factors_h[m], m)
                unfolded = _unfold_mode(y, mode)
                fac = _left_singular_vectors(unfolded, target_ranks[mode])
                factors[mode] = fac
                fh = np.ascontiguousarray(fac.conj().T)
                factors_h[mode] = fh
                prefix = _mode_n_product_unchecked(prefix, fh, mode)

            core = prefix
            core_norm = float(np.linalg.norm(core))
            if prev_core_norm is not None and norm_t > 0.0:
                if abs(core_norm - prev_core_norm) / norm_t <= tol:
                    break
            prev_core_norm = core_norm

    if core is None:
        core = arr
        for m in compression_order:
            core = _mode_n_product_unchecked(core, factors_h[m], m)

    if norm_t == 0.0:
        rel_error = 0.0
    else:
        core_norm = float(np.linalg.norm(core))
        norm_t_sq = norm_t * norm_t
        diff_sq = norm_t_sq - core_norm * core_norm
        if diff_sq > 1e-8 * norm_t_sq:
            rel_error = math.sqrt(diff_sq) / norm_t
        else:
            recon = core
            for m in range(ndim):
                recon = _mode_n_product_unchecked(recon, factors[m], m)
            rel_error = float(np.linalg.norm(arr - recon) / norm_t)
    return core, factors, rel_error


def batched_tensordot(
    a: np.ndarray,
    b: np.ndarray,
    axes: int | tuple[int | Sequence[int], int | Sequence[int]],
) -> np.ndarray:
    """Contract two tensors along specified axes while preserving leading batch dimension B."""
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.ndim < 1 or arr_b.ndim < 1:
        raise ValidationError("batched_tensordot requires both tensors to have ndim >= 1.")
    batch = int(arr_a.shape[0])
    if int(arr_b.shape[0]) != batch:
        raise ValidationError(
            f"Leading batch dimension mismatch: {batch} vs {int(arr_b.shape[0])}."
        )

    if isinstance(axes, (int, np.integer)):
        k = int(axes)
        if k < 0:
            raise ValidationError("Integer axes for batched_tensordot must be non-negative.")
        if k > arr_a.ndim - 1 or k > arr_b.ndim - 1:
            raise ValidationError(
                f"Cannot contract {k} axes on tensors with non-batch dims "
                f"{arr_a.ndim - 1} and {arr_b.ndim - 1}."
            )
        axes_a = list(range(arr_a.ndim - k, arr_a.ndim))
        axes_b = list(range(1, 1 + k))
    else:
        if not isinstance(axes, Sequence) or len(axes) != 2:
            raise ValidationError("axes must be an int or a 2-tuple of axis sequences.")
        raw_a, raw_b = axes
        seq_a = [int(raw_a)] if isinstance(raw_a, (int, np.integer)) else [int(x) for x in raw_a]
        seq_b = [int(raw_b)] if isinstance(raw_b, (int, np.integer)) else [int(x) for x in raw_b]
        if len(seq_a) != len(seq_b):
            raise ValidationError("axes_a and axes_b must have the same length.")

        axes_a = []
        seen_a: set[int] = set()
        for ax in seq_a:
            norm = ax + arr_a.ndim if ax < 0 else ax
            if norm < 1 or norm >= arr_a.ndim:
                raise ValidationError(
                    f"Axis {ax} out of non-batch range [1, {arr_a.ndim - 1}] for first tensor."
                )
            if norm in seen_a:
                raise ValidationError(f"Duplicate axis {ax} in axes_a.")
            seen_a.add(norm)
            axes_a.append(norm)

        axes_b = []
        seen_b: set[int] = set()
        for ax in seq_b:
            norm = ax + arr_b.ndim if ax < 0 else ax
            if norm < 1 or norm >= arr_b.ndim:
                raise ValidationError(
                    f"Axis {ax} out of non-batch range [1, {arr_b.ndim - 1}] for second tensor."
                )
            if norm in seen_b:
                raise ValidationError(f"Duplicate axis {ax} in axes_b.")
            seen_b.add(norm)
            axes_b.append(norm)

    for ax_a, ax_b in zip(axes_a, axes_b, strict=False):
        if arr_a.shape[ax_a] != arr_b.shape[ax_b]:
            raise ValidationError(
                f"Contracted dimension mismatch: a.shape[{ax_a}]={arr_a.shape[ax_a]} "
                f"vs b.shape[{ax_b}]={arr_b.shape[ax_b]}."
            )

    axes_a_set = set(axes_a)
    axes_b_set = set(axes_b)
    free_a = [i for i in range(1, arr_a.ndim) if i not in axes_a_set]
    free_b = [i for i in range(1, arr_b.ndim) if i not in axes_b_set]

    free_a_shape = tuple(int(arr_a.shape[i]) for i in free_a)
    free_b_shape = tuple(int(arr_b.shape[i]) for i in free_b)
    free_a_dim = math.prod(free_a_shape)
    free_b_dim = math.prod(free_b_shape)
    contract_dim = math.prod(int(arr_a.shape[i]) for i in axes_a)

    dtype = np.result_type(arr_a.dtype, arr_b.dtype)
    a_work = arr_a if arr_a.dtype == dtype else arr_a.astype(dtype, copy=False)
    b_work = arr_b if arr_b.dtype == dtype else arr_b.astype(dtype, copy=False)

    k = len(axes_a)
    perm_a = [0, *free_a, *axes_a]
    if a_work.flags.c_contiguous and perm_a == list(range(a_work.ndim)):
        mat_a = a_work.reshape(batch, free_a_dim, contract_dim)
    elif (
        a_work.flags.c_contiguous
        and axes_a == list(range(1, 1 + k))
        and free_a == list(range(1 + k, a_work.ndim))
    ):
        mat_a = a_work.reshape(batch, contract_dim, free_a_dim).swapaxes(1, 2)
    else:
        mat_a = np.transpose(a_work, perm_a).reshape(batch, free_a_dim, contract_dim)

    perm_b = [0, *axes_b, *free_b]
    if b_work.flags.c_contiguous and perm_b == list(range(b_work.ndim)):
        mat_b = b_work.reshape(batch, contract_dim, free_b_dim)
    elif (
        b_work.flags.c_contiguous
        and free_b == list(range(1, b_work.ndim - k))
        and axes_b == list(range(b_work.ndim - k, b_work.ndim))
    ):
        mat_b = b_work.reshape(batch, free_b_dim, contract_dim).swapaxes(1, 2)
    else:
        mat_b = np.transpose(b_work, perm_b).reshape(batch, contract_dim, free_b_dim)

    out = np.matmul(mat_a, mat_b)
    return out.reshape(batch, *free_a_shape, *free_b_shape)


def tensor_norm_and_inner(a: np.ndarray, b: np.ndarray) -> tuple[float, float, complex]:
    """Compute Frobenius norms (||a||_F, ||b||_F) and complex inner product <a|b>."""
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.shape != arr_b.shape:
        raise ValidationError(
            f"Shape mismatch in tensor_norm_and_inner: {arr_a.shape} vs {arr_b.shape}."
        )
    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    inner = complex(np.vdot(arr_a, arr_b))
    return norm_a, norm_b, inner


def _cp_mttkrp(
    arr: np.ndarray,
    factors_conj: Sequence[np.ndarray],
    mode: int,
) -> np.ndarray:
    """Compute the matricized tensor times Khatri-Rao product using BLAS GEMM/GEMV."""
    ndim = arr.ndim
    shape = arr.shape
    r = factors_conj[0].shape[1]
    if ndim == 2:
        return arr @ factors_conj[1] if mode == 0 else arr.T @ factors_conj[0]

    if mode == 0:
        cur = arr.reshape(-1, shape[-1]) @ factors_conj[ndim - 1]
        for k in range(ndim - 2, 0, -1):
            cur = np.sum(cur.reshape(-1, shape[k], r) * factors_conj[k], axis=1)
        return cur.reshape(shape[0], r)

    cur = factors_conj[0].T @ arr.reshape(shape[0], -1)
    rem_right = math.prod(shape[1:])
    for k in range(1, mode):
        d_k = shape[k]
        rem_right = rem_right // d_k if d_k > 0 else 0
        cur = np.matmul(factors_conj[k].T[:, None, :], cur.reshape(r, d_k, rem_right))[:, 0, :]
    if mode == ndim - 1:
        return np.ascontiguousarray(cur.T)

    cur = cur.reshape(r, shape[mode], -1)
    for k in range(ndim - 1, mode, -1):
        d_k = shape[k]
        cur = np.matmul(cur.reshape(r, -1, d_k), factors_conj[k].T[:, :, None])[:, :, 0]
    return np.ascontiguousarray(cur.reshape(r, shape[mode]).T)


def cp_als_decompose(
    tensor: np.ndarray,
    rank: int,
    *,
    max_iter: int = 30,
    tol: float = 1e-7,
    seed: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray], float]:
    """Compute a Canonical Polyadic (CP) decomposition via Alternating Least Squares.

    Returns (weights, factors, rel_error) where
    T ≈ sum_r weights[r] * outer(factors[0][:, r], ..., factors[N-1][:, r]).
    """
    arr = np.asarray(tensor)
    if arr.ndim < 1:
        raise ValidationError("cp_als_decompose requires a tensor with ndim >= 1.")
    if not np.all(np.isfinite(arr)):
        raise ValidationError("cp_als_decompose input must contain only finite values.")
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or int(rank) < 1:
        raise ValidationError("rank must be >= 1.")
    r = int(rank)
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, (int, np.integer))
        or int(max_iter) < 0
    ):
        raise ValidationError("max_iter must be >= 0.")
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float, np.integer, np.floating))
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
        raise ValidationError("tol must be finite and >= 0.")

    ndim = arr.ndim
    shape = arr.shape
    dtype = np.result_type(arr.dtype, np.float64)
    arr = np.ascontiguousarray(arr.astype(dtype, copy=False))
    is_complex = np.issubdtype(dtype, np.complexfloating)
    rng = np.random.default_rng(seed)
    norm_t = float(np.linalg.norm(arr))

    if norm_t == 0.0:
        factors = [np.zeros((shape[m], r), dtype=dtype) for m in range(ndim)]
        weights = np.zeros(r, dtype=np.float64)
        return weights, factors, 0.0

    if ndim == 1:
        factors = [np.zeros((shape[0], r), dtype=dtype)]
        weights = np.zeros(r, dtype=np.float64)
        factors[0][:, 0] = arr / norm_t
        weights[0] = norm_t
        return weights, factors, 0.0

    factors: list[np.ndarray] = []
    for m in range(ndim):
        if seed is None and shape[m] >= r:
            unfolded = _unfold_mode(arr, m)
            f = _left_singular_vectors(unfolded, r).astype(dtype, copy=False)
        else:
            re = rng.normal(size=(shape[m], r))
            if is_complex:
                im = rng.normal(size=(shape[m], r))
                f = (re + 1j * im).astype(dtype)
            else:
                f = re.astype(dtype)
        norms = np.linalg.norm(f, axis=0)
        safe = np.where(norms > 0.0, norms, 1.0)
        factors.append(f / safe)

    weights = np.ones(r, dtype=np.float64)
    factors_conj = [f.conj() if is_complex else f for f in factors]
    grams = [fc.T @ f for fc, f in zip(factors_conj, factors, strict=False)]
    norm_t_sq = norm_t * norm_t
    letters = list(range(ndim))

    def _recon_error_exact(w: np.ndarray, fs: Sequence[np.ndarray]) -> float:
        if norm_t == 0.0:
            return 0.0
        args_rec: list[Any] = []
        for k in range(ndim):
            args_rec.extend([fs[k], [k, ndim]])
        args_rec.extend([w.astype(dtype), [ndim], letters])
        recon = np.einsum(*args_rec, optimize=True)
        return float(np.linalg.norm(arr - recon) / norm_t)

    def _recon_error_fast(
        w: np.ndarray,
        fs: Sequence[np.ndarray],
        fs_conj: Sequence[np.ndarray],
        gs: Sequence[np.ndarray],
        last_mttkrp: np.ndarray | None = None,
    ) -> float:
        if norm_t == 0.0:
            return 0.0
        gram_all = gs[0].copy()
        for k in range(1, ndim):
            gram_all *= gs[k]
        w_d = w.astype(dtype, copy=False)
        norm_hat_sq = float(np.real(w_d @ (gram_all @ w_d)))
        mtt = last_mttkrp if last_mttkrp is not None else _cp_mttkrp(arr, fs_conj, ndim - 1)
        inner = float(np.real(np.sum((fs_conj[ndim - 1] * mtt) * w_d)))
        sq_err = norm_t_sq - 2.0 * inner + norm_hat_sq
        if sq_err > 1e-8 * norm_t_sq:
            return math.sqrt(sq_err) / norm_t
        return _recon_error_exact(w, fs)

    rel_err = _recon_error_fast(weights, factors, factors_conj, grams)
    prev_err: float | None = None
    eye_r = np.eye(r, dtype=dtype)

    for it in range(max_iter):
        old_factors = [f.copy() for f in factors]
        old_weights = weights.copy()
        last_mttkrp: np.ndarray | None = None

        for m in range(ndim):
            gram_prod = np.ones((r, r), dtype=dtype)
            for k in range(ndim):
                if k != m:
                    gram_prod *= grams[k].T

            mttkrp = _cp_mttkrp(arr, factors_conj, m)
            if m == ndim - 1:
                last_mttkrp = mttkrp

            diag_scale = float(np.max(np.abs(np.diag(gram_prod)))) if r > 0 else 1.0
            reg = max(1e-12, 1e-12 * diag_scale)
            sys_mat = gram_prod.T + reg * eye_r
            try:
                new_f = np.linalg.solve(sys_mat, mttkrp.T).T
                if not np.all(np.isfinite(new_f)):
                    raise np.linalg.LinAlgError("Non-finite solve output")
            except np.linalg.LinAlgError:
                new_f = np.linalg.lstsq(sys_mat, mttkrp.T, rcond=1e-12)[0].T

            col_norms = np.linalg.norm(new_f, axis=0)
            safe_norms = np.where(col_norms > 0.0, col_norms, 1.0)
            new_f = new_f / safe_norms
            weights = col_norms.astype(np.float64, copy=False)
            factors[m] = new_f
            fc = new_f.conj() if is_complex else new_f
            factors_conj[m] = fc
            grams[m] = fc.T @ new_f

        rel_err = _recon_error_fast(weights, factors, factors_conj, grams, last_mttkrp)

        # Bro's line-search acceleration after initial warm-up.
        if it >= 2 and rel_err > tol:
            step = (it + 1) ** (1.0 / 3.0)
            ext_factors: list[np.ndarray] = []
            for m in range(ndim):
                ef = old_factors[m] + step * (factors[m] - old_factors[m])
                norms = np.linalg.norm(ef, axis=0)
                safe = np.where(norms > 0.0, norms, 1.0)
                ext_factors.append(ef / safe)
            ext_weights = np.maximum(old_weights + step * (weights - old_weights), 0.0)
            ext_conj = [f.conj() if is_complex else f for f in ext_factors]
            ext_grams = [fc.T @ f for fc, f in zip(ext_conj, ext_factors, strict=False)]
            ext_err = _recon_error_fast(ext_weights, ext_factors, ext_conj, ext_grams)
            if ext_err < rel_err:
                factors = ext_factors
                factors_conj = ext_conj
                weights = ext_weights
                grams = ext_grams
                rel_err = ext_err

        if rel_err <= tol * 1e-3:
            break
        if prev_err is not None and abs(prev_err - rel_err) <= tol * 1e-2:
            break
        prev_err = rel_err

    return weights, factors, rel_err
