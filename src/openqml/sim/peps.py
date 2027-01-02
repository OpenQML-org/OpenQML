"""Graph PEPS state evolution, exact contractions and local BP environments."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence

import numpy as np

from ..compute.kernel import resolve_memory_budget_bytes
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.observables import _dense_word, _pauli_terms
from ..ir.parameters import real
from .dense import _gate_matrix, _TensorOps
from .distributed_state import _require_unitary_circuit
from .subspace_sim import _normalize_scalar_bindings
from .tensor_net import _PAULI_MATRICES
from .tensor_ops import TensorContractionOptimizer


def _graph(n, edges):
    neighbors = [set() for _ in range(n)]
    for pair in edges:
        if len(pair) != 2:
            raise ValidationError("A PEPS bond must connect two sites.")
        a, b = (integer(i, "site") for i in pair)
        if a == b or a >= n or b >= n or b in neighbors[a]:
            raise ValidationError(
                "PEPS bonds must be distinct, non-self edges within the register."
            )
        neighbors[a].add(b)
        neighbors[b].add(a)
    return tuple(tuple(sorted(links)) for links in neighbors)


def _need(required, budget, label):
    if required > budget:
        raise ResourceError(f"{label} exceeds the PEPS memory budget.")


class PEPSState:
    """Pure tensor-network state with an arbitrary undirected bond graph.

    Each core has axes (physical, virtual neighbors in increasing site
    order). The graph can be a 2D/3D lattice, a nonlocal interaction graph,
    a tree, or disconnected components. Gates update local tensors and
    may introduce new edges. Exact readout contracts the graph using the
    existing path optimizer and memory slicing. Loopy-graph contractions
    can remain exponentially expensive. For a local approximation on
    loopy graphs, build a separate reusable belief-propagation environment.
    """

    def __init__(
        self,
        cores: Sequence[np.ndarray],
        edges: Sequence[tuple[int, int]],
        *,
        max_memory_mb: float | None = None,
        optimizer: str = "greedy",
    ):
        n = len(cores)
        if not n:
            raise ValidationError("PEPS requires at least one physical site.")
        self._budget = resolve_memory_budget_bytes(max_memory_mb)
        _need(512 * n + 128 * len(edges), self._budget, "PEPS graph metadata")
        self._neighbors = _graph(n, edges)
        self._optimizer = TensorContractionOptimizer(method=optimizer)
        validated = []
        resident = 512 * n + 128 * len(edges)
        for i, (core, links) in enumerate(zip(cores, self._neighbors, strict=True)):
            a = np.asarray(core)
            if a.ndim != 1 + len(links) or min(a.shape, default=0) < 1:
                raise ValidationError(f"Invalid physical or virtual axes at PEPS site {i}.")
            resident += 16 * a.size
            _need(resident + a.nbytes, self._budget, "PEPS storage")
            a = np.asarray(a, dtype=np.complex128)
            if not np.isfinite(a).all():
                raise ValidationError("PEPS cores must contain only finite numbers.")
            validated.append(a)
        self.cores = tuple(validated)
        self._resident = resident
        for a, links in enumerate(self._neighbors):
            for axis, b in enumerate(links, 1):
                if (
                    self.cores[a].shape[axis]
                    != self.cores[b].shape[self._neighbors[b].index(a) + 1]
                ):
                    raise ValidationError(f"PEPS bond dimensions disagree at sites {a} and {b}.")
        # Local split diagnostic only; never a global fidelity certificate.
        self.local_discarded_squared_norm = 0.0

    @property
    def n_sites(self):
        return len(self.cores)

    @property
    def phys_dims(self):
        return tuple(core.shape[0] for core in self.cores)

    @property
    def edges(self):
        return tuple((i, j) for i, links in enumerate(self._neighbors) for j in links if i < j)

    @classmethod
    def product(cls, vectors, edges, *, max_memory_mb=None, optimizer="greedy"):
        """Build a normalized product state on the supplied bond graph."""
        budget = resolve_memory_budget_bytes(max_memory_mb)
        _need(512 * len(vectors) + 128 * len(edges), budget, "PEPS graph metadata")
        neighbors = _graph(len(vectors), edges)
        cores = []
        resident = 512 * len(vectors) + 128 * len(edges)
        for vector, links in zip(vectors, neighbors, strict=True):
            raw = np.asarray(vector)
            if raw.ndim != 1 or not raw.size:
                raise ValidationError("Each PEPS product-state site needs a vector.")
            resident += 16 * raw.size
            _need(resident + 32 * raw.size, budget, "PEPS product-state storage")
            a = np.asarray(raw, dtype=np.complex128)
            norm = float(np.linalg.norm(a))
            if not math.isfinite(norm) or norm <= 0:
                raise ValidationError("PEPS product-state vectors must have nonzero finite norm.")
            cores.append((a / norm).reshape((a.size,) + (1,) * len(links)))
        return cls(cores, edges, max_memory_mb=budget / 2**20, optimizer=optimizer)

    @classmethod
    def rectangular(cls, rows, columns, local_state, *, max_memory_mb=None, optimizer="greedy"):
        """Open-boundary 2D PEPS product state with caller-supplied local state."""
        rows, columns = integer(rows, "rows", 1), integer(columns, "columns", 1)
        n = rows * columns
        budget = resolve_memory_budget_bytes(max_memory_mb)
        _need(1024 * n, budget, "Rectangular PEPS metadata")
        edges = []
        for r in range(rows):
            for c in range(columns):
                i = r * columns + c
                if r + 1 < rows:
                    edges.append((i, i + columns))
                if c + 1 < columns:
                    edges.append((i, i + 1))
        return cls.product(
            [local_state] * n, edges, max_memory_mb=budget / 2**20, optimizer=optimizer
        )

    def _new(self, cores, edges):
        return type(self)(
            cores, edges, max_memory_mb=self._budget / 2**20, optimizer=self._optimizer.method
        )

    def apply_gate(self, wires, matrix, *, max_bond_dim=None):
        """Return the state after a one- or two-site operator.

        With no rank cap, SVD splitting retains all singular components.
        On a nonedge, add a virtual bond rather than route through a 1D
        layout. With a cap, discarded singular weight is gauge-dependent
        on a loopy graph and is not a certified global error.
        """
        wires = tuple(integer(q, "site") for q in wires)
        if len(wires) not in (1, 2) or len(set(wires)) != len(wires) or max(wires) >= self.n_sites:
            raise ValidationError("PEPS gate needs one or two distinct valid sites.")
        if max_bond_dim is not None:
            max_bond_dim = integer(max_bond_dim, "max_bond_dim", 1)
        dim = math.prod(self.phys_dims[q] for q in wires)
        _need(self._resident + 48 * dim * dim, self._budget, "PEPS gate matrix")
        gate = np.asarray(matrix, dtype=np.complex128)
        if gate.shape != (dim, dim) or not np.isfinite(gate).all():
            raise ValidationError("PEPS operator must match the local physical dimensions.")
        cores = list(self.cores)
        if len(wires) == 1:
            i = wires[0]
            a = cores[i]
            _need(self._resident + 48 * a.size + gate.nbytes, self._budget, "PEPS local gate")
            cores[i] = (gate @ a.reshape(dim, -1)).reshape(a.shape)
            return self._new(cores, self.edges)

        i, j = wires
        linked = j in self._neighbors[i]
        a, b = cores[i], cores[j]
        ai = self._neighbors[i].index(j) + 1 if linked else a.ndim
        bj = self._neighbors[j].index(i) + 1 if linked else b.ndim
        a = np.moveaxis(a, ai, -1) if linked else a[..., None]
        b = np.moveaxis(b, bj, -1) if linked else b[..., None]
        left, right = math.prod(a.shape[:-1]), math.prod(b.shape[:-1])
        rank = min(left, right)
        _need(
            self._resident + gate.nbytes + 128 * (left * right + rank * (left + right)),
            self._budget,
            "PEPS two-site split",
        )
        theta = np.tensordot(a, b, axes=(-1, -1))
        axes = (0, a.ndim - 1)
        front = np.moveaxis(theta, axes, (0, 1))
        evolved = (gate @ front.reshape(dim, -1)).reshape(front.shape)
        theta = np.moveaxis(evolved, (0, 1), axes).reshape(left, right)
        u, s, vh = np.linalg.svd(theta, full_matrices=False)
        keep = rank if max_bond_dim is None else min(rank, max_bond_dim)
        # Drop exact zero singular values only; no implicit tolerance.
        keep = max(1, min(keep, int(np.count_nonzero(s))))
        anew = u[:, :keep].reshape(*a.shape[:-1], keep)
        bnew = (s[:keep, None] * vh[:keep]).T.reshape(*b.shape[:-1], keep)
        edges = self.edges
        if not linked:
            edges = (*edges, (min(i, j), max(i, j)))
            ai = 1 + sum(q < j for q in self._neighbors[i])
            bj = 1 + sum(q < i for q in self._neighbors[j])
        cores[i] = np.moveaxis(anew, -1, ai).copy()
        cores[j] = np.moveaxis(bnew, -1, bj).copy()
        result = self._new(cores, edges)
        result.local_discarded_squared_norm = float(np.dot(s[keep:], s[keep:]))
        return result

    def evolve(self, circuit: Circuit, bindings=None, *, max_bond_dim=None):
        """Apply a unitary qubit circuit containing one- and two-qubit gates."""
        _require_unitary_circuit(circuit)
        if self.phys_dims != (2,) * circuit.num_qubits:
            raise ValidationError("PEPS register must match the qubit circuit.")
        if any(len(op.qubits) > 2 for op in circuit.operations if op.name != "barrier"):
            raise ValidationError("Decompose a multi-qubit gate before PEPS evolution.")
        resolved = _normalize_scalar_bindings(circuit, bindings)
        state = self
        ops = _TensorOps()
        for op in circuit.operations:
            if op.name != "barrier":
                matrix = _gate_matrix(
                    op.name, [p.evaluate(resolved) for p in op.params], ops, op.matrix
                )
                state = state.apply_gate(op.qubits, matrix, max_bond_dim=max_bond_dim)
        phase = float(circuit.global_phase.evaluate(resolved))
        if phase:
            state = state._new([state.cores[0] * np.exp(1j * phase), *state.cores[1:]], state.edges)
        return state

    def _bond_labels(self, site, layer):
        return tuple((layer, min(site, j), max(site, j)) for j in self._neighbors[site])

    def _contract(self, tensors, labels, *, output=(), reserved_bytes=0, max_memory_bytes=None):
        sizes = {}
        for a, edges in zip(tensors, labels, strict=True):
            for label, size in zip(edges, a.shape, strict=True):
                if sizes.setdefault(label, size) != size:
                    raise ValidationError("Inconsistent PEPS contraction index dimension.")
        budget = (
            min(self._budget, self._budget if max_memory_bytes is None else max_memory_bytes)
            - self._resident
            - reserved_bytes
        )
        _need(sum(a.nbytes for a in tensors) + 512 * len(tensors), budget, "PEPS contraction")
        value, _ = self._optimizer.contract(
            tensors, labels, sizes, output_edges=output, max_memory_bytes=budget
        )
        if not np.isfinite(value).all():
            raise NumericalError("PEPS contraction produced nonfinite results.")
        return value

    def amplitude(self, indices):
        """Contract one multi-index amplitude without a dense statevector."""
        indices = tuple(integer(i, "physical index") for i in indices)
        if len(indices) != self.n_sites or any(
            i >= d for i, d in zip(indices, self.phys_dims, strict=True)
        ):
            raise ValidationError("PEPS amplitude index must match all physical dimensions.")
        return complex(
            self._contract(
                [a[i] for a, i in zip(self.cores, indices, strict=True)],
                [self._bond_labels(i, "ket") for i in range(self.n_sites)],
            )
        )

    def _parse_operators(self, operators, *, reserved_bytes=0, budget=None):
        if not isinstance(operators, Mapping):
            raise ValidationError("Provide a mapping from site indices to local operators.")
        parsed = {}
        local_storage = 0
        if budget is None:
            budget = self._budget
        for site, raw in operators.items():
            q = integer(site, "operator site")
            if q >= self.n_sites:
                raise ValidationError("PEPS operator site out of range.")
            d = self.phys_dims[q]
            local_storage += 16 * d * d
            _need(
                self._resident + reserved_bytes + local_storage + 16 * d * d,
                budget,
                "PEPS readout operator",
            )
            a = np.asarray(raw, dtype=np.complex128)
            if a.shape != (d, d) or not np.isfinite(a).all():
                raise ValidationError("PEPS readout operators must be finite local matrices.")
            parsed[q] = a
        return parsed

    def _moment(self, operators):
        parsed = self._parse_operators(operators)
        _need(
            3 * self._resident + sum(a.nbytes for a in parsed.values()),
            self._budget,
            "PEPS bra/ket network",
        )
        tensors, labels = [], []
        for i, a in enumerate(self.cores):
            p = ("physical", i)
            out = ("bra-physical", i) if i in parsed else p
            tensors.extend((a, a.conj()))
            labels.extend(((p, *self._bond_labels(i, "ket")), (out, *self._bond_labels(i, "bra"))))
            if i in parsed:
                tensors.append(parsed[i])
                labels.append((out, p))
        return complex(self._contract(tensors, labels))

    def norm_squared(self):
        value = self._moment({})
        if not math.isfinite(value.real) or value.real <= 0:
            raise NumericalError("PEPS has zero or nonfinite norm.")
        return value.real

    def expectation_product(self, operators):
        """Normalized expectation of a product of arbitrary local operators."""
        return self._moment(operators) / self.norm_squared()

    def expectation(self, observable):
        """Normalized Pauli/Hamiltonian expectation on a qubit PEPS."""
        from ..ir.observables import PauliString

        if isinstance(observable, str):
            observable = PauliString(observable)
        if any(d != 2 for d in self.phys_dims):
            raise ValidationError("Pauli readout requires qubit PEPS sites.")
        norm = self.norm_squared()
        value = 0.0
        for term in _pauli_terms(observable):
            word = _dense_word(term)
            if len(word) != self.n_sites:
                raise ValidationError("Observable width does not match the PEPS register.")
            local = {i: _PAULI_MATRICES[p] for i, p in enumerate(word) if p != "I"}
            value += float(term.coefficient) * self._moment(local).real / norm
        return value

    def reduced_density(self, sites, *, max_memory_mb=None):
        """Exact normalized reduced density in caller-specified site order."""
        sites = _validate_sites(self, sites)
        if not sites:
            raise ValidationError("PEPS reduced density needs at least one site.")
        budget = _readout_budget(self._budget, max_memory_mb)
        dim = math.prod(self.cores[i].shape[0] for i in sites)
        raw = _cluster_contract(self, tuple(range(self.n_sites)), {}, sites, {}, budget, 0)
        return _normalized_density(raw, dim)

    def belief_propagation(
        self,
        *,
        tolerance=1e-10,
        max_iterations=100,
        damping=0.0,
        max_memory_mb=None,
        require_convergence=True,
    ):
        """Build reusable double-layer messages for local contractions.

        The two-pass forest environment is exact for connected regions in a
        tree and approximate for loopy boundaries. The residual measures
        message convergence, not the error of a physical observable.
        """
        return PEPSBPEnvironment(
            self,
            tolerance=tolerance,
            max_iterations=max_iterations,
            damping=damping,
            max_memory_mb=max_memory_mb,
            require_convergence=require_convergence,
        )


def _readout_budget(budget, max_memory_mb):
    return (
        budget if max_memory_mb is None else min(budget, resolve_memory_budget_bytes(max_memory_mb))
    )


def _validate_sites(state, sites):
    sites = tuple(integer(i, "site") for i in sites)
    if len(set(sites)) != len(sites) or any(i >= state.n_sites for i in sites):
        raise ValidationError("PEPS region must contain distinct valid sites.")
    return sites


def _normalized_density(raw, dim):
    rho = raw.reshape(dim, dim)
    rho = (rho + rho.conj().T) * 0.5
    trace = float(np.trace(rho).real)
    if trace <= 0 or not math.isfinite(trace):
        raise NumericalError("PEPS cluster has zero or nonfinite norm.")
    return rho / trace


def _scaled_core(core):
    scale = float(np.max(np.abs(core)))
    if not math.isfinite(scale) or scale <= 0:
        raise NumericalError("BP requires nonzero finite PEPS cores.")
    return core / scale


def _bp_message(ket, bra, links, target, messages, source):
    # Apply incoming Gram matrices to the ket's virtual axes one at a
    # time. This avoids constructing the full double-layer site tensor.
    value = ket
    for axis, neighbor in enumerate(links, 1):
        if neighbor != target and ket.shape[axis] > 1:
            incoming = messages[neighbor, source]
            value = np.moveaxis(np.tensordot(incoming.T, value, axes=(1, axis)), 0, axis)
    axis = links.index(target) + 1
    dim = ket.shape[axis]
    left = np.moveaxis(value, axis, 0).reshape(dim, -1)
    right = np.moveaxis(bra, axis, 0).reshape(dim, -1)
    gram = left @ right.T
    gram = (gram + gram.conj().T) * 0.5
    trace = float(np.trace(gram).real)
    if trace <= 0 or not math.isfinite(trace) or not np.isfinite(gram).all():
        raise NumericalError("BP cavity message has zero or nonfinite norm.")
    return gram / trace


def _forest_order(neighbors):
    """Return a parent-before-child walk, or None if the graph has a cycle."""
    parents = [-2] * len(neighbors)
    order = []
    for root in range(len(neighbors)):
        if parents[root] != -2:
            continue
        parents[root] = -1
        pending = [root]
        while pending:
            i = pending.pop()
            order.append(i)
            for j in neighbors[i]:
                if j == parents[i]:
                    continue
                if parents[j] != -2:
                    return None
                parents[j] = i
                pending.append(j)
    return parents, order


def _forest_messages(state, parents, order):
    """Every directed edge of a forest is solved once, in dependency order."""
    messages = {}
    for i in reversed(order):
        j = parents[i]
        if j >= 0:
            ket = _scaled_core(state.cores[i])
            messages[i, j] = _bp_message(ket, ket.conj(), state._neighbors[i], j, messages, i)
    for i in order:
        children = [j for j in state._neighbors[i] if parents[j] == i]
        if children:
            ket = _scaled_core(state.cores[i])
            bra = ket.conj()
            for j in children:
                messages[i, j] = _bp_message(ket, bra, state._neighbors[i], j, messages, i)
    return messages


def _cluster_contract(state, region, operators, retained, messages, budget, reserved_bytes):
    active, keep = set(region), set(retained)
    # Boundary messages coexist with the local ket/bra arrays and
    # contraction workspace. Each readout gets its own admission.
    physical = math.prod(state.cores[i].shape[0] for i in retained)
    local_size = sum(state.cores[i].size for i in region)
    operator_bytes = sum(a.nbytes for a in operators.values())
    _need(
        state._resident
        + reserved_bytes
        + 64 * local_size
        + 64 * physical * physical
        + 2 * operator_bytes
        + 1024 * len(region),
        budget,
        "PEPS region workspace",
    )
    tensors, labels = [], []
    for i in region:
        p = ("physical", i)
        q = ("bra-physical", i) if i in keep or i in operators else p
        ket = _scaled_core(state.cores[i])
        ket_labels = state._bond_labels(i, "ket")
        bra_labels = state._bond_labels(i, "bra")
        tensors.extend((ket, ket.conj()))
        labels.extend(((p, *ket_labels), (q, *bra_labels)))
        if i in operators:
            tensors.append(operators[i])
            labels.append((q, p))
        for j, a, b in zip(state._neighbors[i], ket_labels, bra_labels, strict=True):
            if j not in active:
                tensors.append(messages[j, i])
                labels.append((a, b))
    output = tuple(("physical", i) for i in retained) + tuple(("bra-physical", i) for i in retained)
    return state._contract(
        tensors,
        labels,
        output=output,
        reserved_bytes=reserved_bytes,
        max_memory_bytes=budget,
    )


class PEPSBPEnvironment:
    """Trace-normalized PSD cavity messages on directed virtual bonds.

    Messages approximate the environment outside a queried cluster. Forests
    use a direct two-pass dependency schedule rather than iterative sweeps.
    Internal cluster bonds are contracted exactly. Build a new
    environment after updating the state (including in-place core edits).
    On loopy graphs a small residual does not certify physical accuracy.
    """

    def __init__(
        self,
        state: PEPSState,
        *,
        tolerance=1e-10,
        max_iterations=100,
        damping=0.0,
        max_memory_mb=None,
        require_convergence=True,
    ):
        if not isinstance(state, PEPSState):
            raise ValidationError("BP requires a PEPSState.")
        tolerance = real(tolerance)
        damping = real(damping)
        max_iterations = integer(max_iterations, "max_iterations", 1)
        if tolerance <= 0 or not 0 <= damping < 1:
            raise ValidationError("BP requires positive tolerance and damping in [0, 1).")
        if type(require_convergence) is not bool:
            raise ValidationError("require_convergence must be a boolean.")
        self._state = state
        self._budget = (
            state._budget
            if max_memory_mb is None
            else min(state._budget, resolve_memory_budget_bytes(max_memory_mb))
        )

        def directed_edges():
            for i, links in enumerate(state._neighbors):
                for axis, j in enumerate(links, 1):
                    yield (i, j), state.cores[i].shape[axis]

        # Reserve both synchronous sweeps plus a single-site contraction
        # workspace, including noncontiguous reshape and matrix buffers.
        self._resident = sum(512 + 16 * d * d for _, d in directed_edges())
        peak = 192 * max(a.size for a in state.cores) + 128 * max(
            (d * d for _, d in directed_edges()), default=1
        )
        _need(state._resident + 2 * self._resident + peak, self._budget, "PEPS BP workspace")
        if any(not np.any(core) for core in state.cores):
            raise NumericalError("BP requires nonzero finite PEPS cores.")
        _need(
            state._resident + 2 * self._resident + peak + 128 * state.n_sites,
            self._budget,
            "PEPS BP scheduling workspace",
        )
        forest = _forest_order(state._neighbors)
        self.iterations = 0
        self.max_residual = 0.0
        self.converged = True
        if forest is not None:
            self.schedule = "forest"
            messages = _forest_messages(state, *forest)
            self.message_updates = len(messages)
        else:
            self.schedule = "synchronous"
            messages = {edge: np.eye(d, dtype=np.complex128) / d for edge, d in directed_edges()}
            self.converged = not messages
            if messages:
                for iteration in range(1, max_iterations + 1):
                    updated = {}
                    residual = 0.0
                    for i, links in enumerate(state._neighbors):
                        if not links:
                            continue
                        ket = _scaled_core(state.cores[i])
                        bra = ket.conj()
                        for j in links:
                            old = messages[i, j]
                            new = _bp_message(ket, bra, links, j, messages, i)
                            # Use the undamped fixed-point defect: strong damping
                            # must not be mistaken for convergence.
                            residual = max(residual, float(np.linalg.norm(new - old)))
                            updated[i, j] = (1 - damping) * new + damping * old if damping else new
                    messages = updated
                    self.iterations = iteration
                    self.max_residual = residual
                    if residual <= tolerance:
                        self.converged = True
                        break
            self.message_updates = self.iterations * len(messages)
        if require_convergence and not self.converged:
            raise NumericalError(
                f"PEPS BP did not converge in {self.iterations} iterations "
                f"(message residual {self.max_residual:.6g})."
            )
        self._messages = messages

    @property
    def phys_dims(self):
        return self._state.phys_dims

    def _sites(self, sites):
        return _validate_sites(self._state, sites)

    def _region(self, sites, region):
        if region is not None:
            region = self._sites(region)
            if not set(sites).issubset(region):
                raise ValidationError("BP region must include every requested site.")
            return tuple(sorted(region))
        # Join sites in each connected component by graph paths. A pair on
        # a tree must retain its connecting path to recover correlations.
        remaining = set(sites)
        out = set()
        neighbors = self._state._neighbors
        while remaining:
            root = min(remaining)
            remaining.remove(root)
            out.add(root)
            if not remaining:
                break
            parent = {root: None}
            queue = deque([root])
            reached = []
            while queue and remaining:
                i = queue.popleft()
                for j in neighbors[i]:
                    if j in parent:
                        continue
                    parent[j] = i
                    queue.append(j)
                    if j in remaining:
                        remaining.remove(j)
                        reached.append(j)
            for j in reached:
                while j not in out:
                    out.add(j)
                    j = parent[j]
        return tuple(sorted(out))

    def _contract_region(self, region, operators, retained=(), *, budget=None):
        return _cluster_contract(
            self._state,
            region,
            operators,
            retained,
            self._messages,
            self._budget if budget is None else budget,
            self._resident,
        )

    def reduced_density(self, sites, *, region=None, max_memory_mb=None):
        """Normalized reduced density in requested site order.

        The optional region allows a larger exactly contracted cluster.
        Outside that region the cached BP messages close virtual bonds.
        By default connecting paths are retained for multi-site queries.
        """
        sites = self._sites(sites)
        if not sites:
            raise ValidationError("BP reduced density needs at least one site.")
        region = self._region(sites, region)
        dim = math.prod(self._state.cores[i].shape[0] for i in sites)
        raw = self._contract_region(
            region, {}, retained=sites, budget=_readout_budget(self._budget, max_memory_mb)
        )
        return _normalized_density(raw, dim)

    def expectation_product(self, operators, *, region=None):
        """Normalized local product expectation without forming a dense RDM."""
        parsed = self._state._parse_operators(
            operators, reserved_bytes=self._resident, budget=self._budget
        )
        if not parsed:
            return 1.0 + 0.0j
        region = self._region(tuple(parsed), region)
        norm = float(self._contract_region(region, {}).real)
        if norm <= 0 or not math.isfinite(norm):
            raise NumericalError("BP cluster has zero or nonfinite norm.")
        return complex(self._contract_region(region, parsed)) / norm

    def expectation(self, observable):
        """Evaluate Pauli terms against their individual BP environments."""
        from ..ir.observables import PauliString

        if isinstance(observable, str):
            observable = PauliString(observable)
        if any(d != 2 for d in self._state.phys_dims):
            raise ValidationError("Pauli readout requires qubit PEPS sites.")
        value = 0.0
        for term in _pauli_terms(observable):
            word = _dense_word(term)
            if len(word) != self._state.n_sites:
                raise ValidationError("Observable width does not match the PEPS register.")
            local = {i: _PAULI_MATRICES[p] for i, p in enumerate(word) if p != "I"}
            value += float(term.coefficient) * self.expectation_product(local).real
        return value
