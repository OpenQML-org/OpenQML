"""Batched, device-resident MPS evolution and Pauli readout."""

import math
from collections import defaultdict
from itertools import islice

import numpy as np

from ..errors import (
    BackendError,
    MissingDependencyError,
    NumericalError,
    ResourceError,
    ValidationError,
)
from ..ir.compiler import _check_circuit_limits
from ..ir.observables import SparseHamiltonian, SparsePauliString, _pauli_sites, _pauli_terms
from ._mps_readout import _ELEMENTS, projector_word, sparse_readout_cone


def cuda_device(device):
    try:
        import torch
    except ImportError as exc:
        raise MissingDependencyError("Install openqml[gpu] for CUDA MPS execution.") from exc
    target = torch.device(device)
    if not torch.cuda.is_available() or (
        target.index is not None and target.index >= torch.cuda.device_count()
    ):
        raise BackendError("CUDA MPS execution requires an available CUDA device.")
    return torch, target


def _shift_center(torch, sites, center, target):
    step = 1 if center < target else -1
    for q in range(center, target, step):
        site, adjacent = sites[q], sites[q + step]
        batch, left, _, right = site.shape
        if step == 1:
            factor, rem = torch.linalg.qr(site.reshape(batch, 2 * left, right), mode="reduced")
            rank = factor.shape[-1]
            sites[q] = factor.reshape(batch, left, 2, rank)
            sites[q + 1] = (rem @ adjacent.flatten(2)).reshape(batch, rank, 2, adjacent.shape[-1])
        else:
            factor, rem = torch.linalg.qr(site.flatten(2).mT, mode="reduced")
            rank = factor.shape[-1]
            sites[q] = factor.mT.reshape(batch, rank, 2, right)
            sites[q - 1] = (adjacent.flatten(1, 2) @ rem.mT).reshape(
                batch, adjacent.shape[1], 2, rank
            )


def _range_split(torch, theta, rank, span, sketch_cache):
    """Thin randomized Schmidt split with an explicit projection residual."""
    rows, columns = theta.shape[-2:]
    key = rows, columns, span, theta.device, theta.dtype
    if sketch_cache.get("key") != key:
        generator = torch.Generator(device=theta.device)
        generator.manual_seed((rows << 32) ^ (columns << 12) ^ span)
        sketch_cache.clear()
        sketch_cache.update(
            key=key,
            omega=torch.randn(
                (columns, span), dtype=theta.dtype, device=theta.device, generator=generator
            ),
        )
    basis, _ = torch.linalg.qr(theta @ sketch_cache["omega"], mode="reduced")
    dual, _ = torch.linalg.qr(theta.mH @ basis, mode="reduced")
    basis, _ = torch.linalg.qr(theta @ dual, mode="reduced")
    small, _, _ = torch.linalg.svd(basis.mH @ theta, full_matrices=False)
    left = basis @ small[:, :, :rank]
    right = left.mH @ theta
    reconstruction = left @ right
    norm = torch.linalg.vector_norm(theta, dim=(-2, -1))
    projected_norm = torch.linalg.vector_norm(reconstruction, dim=(-2, -1))
    residual = torch.linalg.vector_norm(theta - reconstruction, dim=(-2, -1))
    # Projection onto the normalized reconstruction can only improve on the
    # residual measured against the unnormalized reconstruction.
    lost = (residual / norm).square().clamp(0, 1)
    return left, right / projected_norm[:, None, None], lost


def _two_site(torch, sites, wires, matrix, bond_limit, truncate, *, sketch_cache=None):
    a, b = sorted(wires)
    batch, left, _, mid = sites[a].shape
    right = sites[b].shape[-1]
    if wires[0] != a:
        matrix = matrix.reshape(batch, 2, 2, 2, 2).permute(0, 2, 1, 4, 3).reshape(batch, 4, 4)
    rows, columns = 2 * left, 2 * right
    theta = None
    # Low-rank MPS is dominated by launch/temporary traffic rather than GEMM.
    # Keep larger Schmidt contractions on the vendor batched GEMM path.
    if mid <= 8:
        from ._device_ops import contract_device_mps_2q_gate

        theta = contract_device_mps_2q_gate(sites[a], sites[b], matrix)
    if theta is None:
        theta = sites[a].reshape(batch, rows, mid) @ sites[b].reshape(batch, mid, columns)
        theta = (matrix[:, None] @ theta.reshape(batch, left, 4, right)).reshape(
            batch, rows, columns
        )
    rank = min(rows, columns)
    discarded = None
    if truncate and rank > bond_limit:
        span = bond_limit + min(12, max(1, (rank - bond_limit) // 3))
        use_sketch = sketch_cache is not None and span < rank and 3 * bond_limit <= 2 * rank
        if use_sketch:
            u, rem, discarded = _range_split(torch, theta, bond_limit, span, sketch_cache)
        else:
            u, s, vh = torch.linalg.svd(theta, full_matrices=False)
            power = s.square()
            discarded = (power[:, bond_limit:].sum(-1) / power.sum(-1)).clamp(0, 1)
            kept = s[:, :bond_limit]
            rem = (kept / torch.linalg.vector_norm(kept, dim=-1, keepdim=True))[:, :, None] * vh[
                :, :bond_limit
            ]
            u = u[:, :, :bond_limit]
        rank = bond_limit
    elif rows <= columns:
        u = torch.eye(rank, device=theta.device, dtype=theta.dtype).expand(batch, rank, rank)
        rem = theta
    else:
        u, rem = torch.linalg.qr(theta, mode="reduced")
    sites[a] = u.reshape(batch, left, 2, rank).contiguous()
    sites[b] = rem.reshape(batch, rank, 2, right).contiguous()
    return discarded, rank


def _multi_site(torch, sites, wires, matrix, bond_limit, truncate, *, sketch_cache=None):
    """Batched, resident local contraction and variable-length TT splitting."""
    from ._mps import _ordered_multisite_matrix

    start, arity = min(wires), len(wires)
    end = start + arity
    batch, left, _, _ = sites[start].shape
    right = sites[end - 1].shape[-1]
    matrix = _ordered_multisite_matrix(matrix, wires)
    block = sites[start].reshape(batch, left * 2, -1)
    for site in sites[start + 1 : end]:
        block = (block @ site.flatten(2)).reshape(batch, block.shape[1] * 2, site.shape[-1])
    block = matrix[:, None] @ block.reshape(batch, left, 1 << arity, right)
    for index in range(start, end - 1):
        rows = 2 * left
        theta = block.reshape(batch, rows, -1)
        columns = theta.shape[-1]
        rank = min(rows, columns)
        lost = None
        if truncate and rank > bond_limit:
            span = bond_limit + min(12, max(1, (rank - bond_limit) // 3))
            if sketch_cache is not None and span < rank and 3 * bond_limit <= 2 * rank:
                u, rem, lost = _range_split(torch, theta, bond_limit, span, sketch_cache)
            else:
                u, singular, vh = torch.linalg.svd(theta, full_matrices=False)
                power = singular.square()
                lost = (power[:, bond_limit:].sum(-1) / power.sum(-1)).clamp(0, 1)
                kept = singular[:, :bond_limit]
                rem = (kept / torch.linalg.vector_norm(kept, dim=-1, keepdim=True))[
                    :, :, None
                ] * vh[:, :bond_limit]
                u = u[:, :, :bond_limit]
            rank = bond_limit
        elif rows <= columns:
            u = torch.eye(rank, device=theta.device, dtype=theta.dtype).expand(batch, rank, rank)
            rem = theta
        else:
            u, rem = torch.linalg.qr(theta, mode="reduced")
        sites[index] = u.reshape(batch, left, 2, rank).contiguous()
        block, left = rem, rank
        yield lost, rank
    sites[end - 1] = block.reshape(batch, left, 2, right).contiguous()


def _left(env, site, pauli):
    return sum(
        coef * (site[:, :, bra, :].mH @ env @ site[:, :, ket, :])
        for bra, ket, coef in _ELEMENTS[pauli]
    )


def _right(env, site):
    a, b = site[:, :, 0, :], site[:, :, 1, :]
    return a @ env @ a.mH + b @ env @ b.mH


def _readout(torch, sites, order, observables, work_limit):
    physical = {q: site for site, q in enumerate(order)}
    unit = sites[0].new_ones((sites[0].shape[0], 1, 1))
    rows, word_values, windows = [], {}, {}
    for observable in observables:
        terms = _pauli_terms(observable)
        projector = projector_word(terms)
        row = []
        if projector is not None:
            factors = (
                tuple((q, c) for q, c in enumerate(projector) if c != "I")
                if isinstance(projector, str)
                else projector
            )
            row.append((tuple(sorted((physical[q], axis) for q, axis in factors)), 1.0))
        for term in () if projector is not None else terms:
            if term.coefficient:
                word = tuple(sorted((physical[q], axis) for q, axis in _pauli_sites(term)))
                row.append((word, term.coefficient))
        for word, _ in row:
            if word:
                windows[word] = (word[0][0], word[-1][0] + 1)
        rows.append(row)
    transfers = 0
    if windows:
        starts, stops = zip(*windows.values(), strict=True)
        transfers = max(starts) + len(sites) - min(stops) + sum(b - a for a, b in windows.values())
        if transfers > work_limit:
            raise ResourceError("CUDA MPS readout exceeds max_work.")
        left, right = {0: unit}, {len(sites): unit}
        start_set, stop_set = set(starts), set(stops)
        env = unit
        for site in range(max(starts)):
            env = _left(env, sites[site], "I")
            if site + 1 in start_set:
                left[site + 1] = env
        env = unit
        for site in range(len(sites) - 1, min(stops) - 1, -1):
            env = _right(env, sites[site])
            if site in stop_set:
                right[site] = env
        for word, (a, b) in windows.items():
            env, axes = left[a], dict(word)
            for site in range(a, b):
                env = _left(env, sites[site], axes.get(site, "I"))
            word_values[word] = (env * right[b].mT).sum(dim=(-2, -1)).real
    one = unit[:, 0, 0].real
    values = [
        sum((coef * (word_values[word] if word else one) for word, coef in row), 0 * one)
        for row in rows
    ]
    bounds = [
        math.fsum((1 if word[0][1] in "01" else 2) * abs(coef) for word, coef in row if word)
        for row in rows
    ]
    return torch.stack(values, dim=1), bounds, transfers


def _matrix_batches(torch, device, routes, batch, tile_limit):
    """Keep fixed gates resident and transfer variable gate matrices in bounded tiles."""
    from .dense import _FIXED, _gate_matrix, _TensorOps

    operations = zip(*routes, strict=True)
    ops = _TensorOps()
    fixed = {}
    while tile := list(islice(operations, tile_limit)):
        layouts = []
        size = 0
        for group in tile:
            op, wires = group[0]
            key = "swap" if op is None else op.name
            if key in _FIXED:
                layouts.append((key, 0, 0))
            else:
                dim = 1 << len(wires)
                layouts.append((None, size, dim))
                size += batch * dim * dim
        buffer = None
        if size:
            host = np.empty(size, dtype=np.complex128)
            for group, (key, offset, dim) in zip(tile, layouts, strict=True):
                if key is not None:
                    continue
                view = host[offset : offset + batch * dim * dim].reshape(batch, dim, dim)
                for row, (op, _) in enumerate(group):
                    view[row] = _gate_matrix(
                        op.name, tuple(p.evaluate({}) for p in op.params), ops, op.matrix
                    )
            buffer = torch.from_numpy(host).to(device, non_blocking=True)
        for group, (key, offset, dim) in zip(tile, layouts, strict=True):
            if key is not None:
                if key not in fixed:
                    fixed[key] = torch.tensor(_FIXED[key], device=device, dtype=torch.complex128)
                matrix = fixed[key].expand(batch, *fixed[key].shape)
            else:
                matrix = buffer[offset : offset + batch * dim * dim].reshape(batch, dim, dim)
            yield group[0][1], matrix


def _evolve(
    torch,
    device,
    circuits,
    observables,
    order,
    profile,
    bond_limit,
    truncate,
    work_limit,
    initial,
    *,
    randomized=False,
    tile_limit=1,
):
    from ._mps import _routed

    batch, width = len(circuits), circuits[0].num_qubits
    if initial is None:
        zero = torch.tensor([1, 0], dtype=torch.complex128, device=device).reshape(1, 1, 2, 1)
        sites = [zero.expand(batch, 1, 2, 1)] * width
    else:
        sites = [
            torch.as_tensor(core.copy(), device=device, dtype=torch.complex128)
            .unsqueeze(0)
            .expand(batch, *core.shape)
            for core in initial.cores
        ]
    routes = [_routed(circuit, order.copy(), multisite=True) for circuit in circuits]
    final_order = order.copy()
    routes[0] = _routed(circuits[0], final_order, multisite=True)
    distance = torch.zeros(batch, dtype=torch.float64, device=device)
    mass = torch.zeros_like(distance)
    peak, center = max(max(s.shape[1], s.shape[-1]) for s in sites), 0
    sketch_cache = {} if randomized else None
    for wires, matrix in _matrix_batches(torch, device, routes, batch, tile_limit):
        if len(wires) == 1:
            from ._device_ops import apply_device_mps_1q_site

            site = sites[wires[0]]
            updated = apply_device_mps_1q_site(site, matrix)
            sites[wires[0]] = matrix[:, None] @ site if updated is None else updated
            continue
        if truncate:
            a, b = min(wires), max(wires)
            target = min(max(center, a), b) if len(wires) == 2 else a
            _shift_center(torch, sites, center, target)
            center = b
        updates = (
            (
                _two_site(
                    torch, sites, wires, matrix, bond_limit, truncate, sketch_cache=sketch_cache
                ),
            )
            if len(wires) == 2
            else _multi_site(
                torch, sites, wires, matrix, bond_limit, truncate, sketch_cache=sketch_cache
            )
        )
        for discarded, rank in updates:
            peak = max(peak, rank)
            if discarded is not None:
                mass += discarded
                distance += discarded.sqrt().asin()
    values, norms, transfers = _readout(torch, sites, final_order, observables, work_limit)
    trace = distance.clamp(max=math.pi / 2).sin()
    bounds = trace[:, None] * torch.as_tensor(norms, device=device, dtype=trace.dtype)
    payload = torch.cat((values, bounds, trace[:, None], mass[:, None]), dim=1).cpu().numpy()
    if not np.isfinite(payload).all():
        raise NumericalError("CUDA MPS evolution produced nonfinite results.")
    width = len(observables)
    return [
        (
            tuple(map(float, row[:width])),
            tuple(map(float, row[width : 2 * width])),
            float(row[-2]),
            peak,
            profile["routing_swaps"],
            transfers,
            float(row[-1]),
        )
        for row in payload
    ]


def resident_readout(
    backend, circuits, observables, options, torch, device, *, initial=None, truncate=False
):
    from ..compute.kernel import get_compute_kernel
    from ._mps import MPSReadout, _interaction_order, _layout

    groups = defaultdict(list)
    sparse = any(isinstance(obs, (SparseHamiltonian, SparsePauliString)) for obs in observables)
    budget = get_compute_kernel()._prepare_budget(options.max_memory_mb).max_bytes
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        budget = min(budget, int(free))
    work_limit = backend._work_limit
    if initial is not None:
        from .tensor_train import TensorTrainState

        if (
            not isinstance(initial, TensorTrainState)
            or initial.phys_dims != (2,) * circuits[0].num_qubits
        ):
            raise ValidationError("initial_state must be a qubit MPS of the circuit width.")
        if 64 * sum(core.size for core in initial.cores) > budget:
            raise ResourceError("Initial MPS workspace exceeds max_memory_mb.")
        if not math.isclose(initial.norm(), 1.0, abs_tol=1e-10, rel_tol=1e-10):
            raise ValidationError("initial_state must have unit norm.")
        if truncate:
            initial = initial.canonicalize(center=0)
    for index, circuit in enumerate(circuits):
        if circuit.has_runtime_control or circuit.has_effects or circuit.parameters:
            raise ValidationError("CUDA MPS requires a bound unitary circuit.")
        _check_circuit_limits(
            circuit, max_operations=backend.max_operations or max(1, len(circuit.operations))
        )
        if options.max_qubits is not None and circuit.num_qubits > options.max_qubits:
            raise ResourceError("MPS source exceeds the explicit max_qubits limit.")
        if 512 * len(circuit.operations) > budget:
            raise ResourceError("MPS circuit planning exceeds max_memory_mb.")
        local_observables, wires, available = observables, None, budget
        if sparse and initial is None:
            circuit, local_observables, wires, available = sparse_readout_cone(
                circuit,
                observables,
                max_work=work_limit,
                budget=budget,
            )
        signature = (
            circuit.num_qubits,
            wires,
            tuple((op.name, op.qubits) for op in circuit.operations),
        )
        groups[signature].append((index, circuit, local_observables, available))

    result = [None] * len(circuits)
    bonds = None if initial is None else (1, *initial.bond_dims, 1)
    try:
        for (width, wires, _), group in groups.items():
            available = min(row[-1] for row in group)
            if 256 * width > available:
                raise ResourceError("CUDA MPS site bookkeeping exceeds max_memory_mb.")
            bond = backend._effective_bond_limit(available)
            circuit = group[0][1]
            order = list(range(width))
            profile, reason = _layout(
                circuit, bond, work_limit, truncate=truncate, initial_bonds=bonds, multisite=True
            )
            if backend.layout == "auto" and initial is None:
                candidate = _interaction_order(circuit)
                trial, _ = _layout(
                    circuit,
                    bond,
                    work_limit,
                    truncate=truncate,
                    initial_order=candidate,
                    multisite=True,
                )
                if (
                    trial
                    and trial["analysis_complete"]
                    and (
                        not profile
                        or not profile["analysis_complete"]
                        or (trial["workspace_bytes"], trial["split_work"])
                        < (profile["workspace_bytes"], profile["split_work"])
                    )
                ):
                    profile, order = trial, candidate
            if not profile or not profile["analysis_complete"]:
                raise ResourceError("CUDA MPS admission rejected the circuit: " + reason)
            local_observables = group[0][2]
            terms = sum(len(_pauli_terms(obs)) for obs in local_observables)
            boundary = min(2 * width, 2 * terms)
            bytes_needed = (
                profile["workspace_bytes"] + 16 * (boundary + 4) * profile["max_bond"] ** 2
            )
            randomized = truncate and backend.cuda_truncation == "randomized"
            if randomized:
                bytes_needed += 128 * profile["max_bond"] ** 2
            from .dense import _FIXED

            keys = {op.name for op in circuit.operations}
            if profile["routing_swaps"]:
                keys.add("swap")
            # A single set of fixed matrices persists throughout each batch.
            fixed_bytes = sum(_FIXED[key].nbytes for key in keys if key in _FIXED)
            variable = bool(keys - _FIXED.keys() - {"barrier"})
            # Reserve host/device tiles for the largest actual local operator.
            # Fixed matrices are already admitted separately.
            max_entries = max(
                (
                    1 << (2 * len(op.qubits))
                    for op in circuit.operations
                    if op.name not in _FIXED and op.name != "barrier"
                ),
                default=0,
            )
            per_gate_row = (
                4 * max_entries * np.dtype(np.complex128).itemsize + 128 if variable else 0
            )
            base_per_row = bytes_needed + 32 * len(local_observables)
            chunk = (available - fixed_bytes) // (base_per_row + per_gate_row)
            if chunk < 1:
                raise ResourceError("CUDA MPS working tensors exceed max_memory_mb.")
            for off in range(0, len(group), chunk):
                rows = group[off : off + chunk]
                batch = [row[1] for row in rows]
                tile_limit = 1
                if variable:
                    staging = available - fixed_bytes - len(rows) * base_per_row
                    tile_limit = min(
                        max(1, len(circuit.operations) + profile["routing_swaps"]),
                        staging // (len(rows) * per_gate_row),
                    )
                reports = _evolve(
                    torch,
                    device,
                    batch,
                    local_observables,
                    order,
                    profile,
                    bond,
                    truncate,
                    work_limit,
                    initial,
                    randomized=randomized,
                    tile_limit=tile_limit,
                )
                for (index, *_), report in zip(rows, reports, strict=True):
                    values, bounds, distance, peak, swaps, transfers, mass = report
                    result[index] = MPSReadout(
                        values, bounds, distance, peak, swaps, wires, transfers, mass
                    )
    except torch.cuda.OutOfMemoryError as exc:
        raise ResourceError("CUDA MPS workspace exceeds available device memory.") from exc
    except torch.linalg.LinAlgError as exc:
        raise NumericalError("CUDA MPS factorization did not converge.") from exc
    return result
