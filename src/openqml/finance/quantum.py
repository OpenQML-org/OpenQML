"""Hard-cardinality portfolio QUBOs and constraint-preserving CD/XY circuits."""

import itertools
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple

import numpy as np

from ..compute.kernel import get_compute_kernel, memory_budget
from ..errors import NumericalError, ResourceError, ValidationError
from ..ir._serialization import resolve_operation_limit
from ..ir.core import CircuitBuilder, integer
from ..ir.observables import Hamiltonian, PauliString
from ..ir.parameters import Parameter, real
from ..qml.layers import LayerSpec
from ._array import Ops, admission


def _fixed(value, shape=None):
    try:
        a = np.asarray(value)
        if a.dtype.kind not in "fiu" or (shape is not None and a.shape != shape):
            raise ValidationError("Invalid fixed financial estimate shape or numeric type.")
        a = np.array(a, dtype=float, copy=True)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValidationError(
            "QUBO construction needs fixed real estimates; detach device tensors explicitly."
        ) from exc
    if not np.all(np.isfinite(a)):
        raise ValidationError("Fixed financial estimates must be finite.")
    a.setflags(write=False)
    return a


def _bits(value, n):
    a = np.asarray(value)
    if a.shape != (n,) or a.dtype.kind not in "biu" or not np.all((a == 0) | (a == 1)):
        raise ValidationError("Selections require a binary vector with one entry per asset.")
    return a.astype(np.int8)


class SelectionResult(NamedTuple):
    selection: np.ndarray
    cost: float


class PortfolioSamples(NamedTuple):
    selection: np.ndarray
    cost: float
    feasible_shots: int
    invalid_shots: int
    conditional_mean_cost: float


class PortfolioDecision(NamedTuple):
    selection: np.ndarray
    cost: float
    source: str
    classical_cost: float
    sampled_cost: float | None
    feasible_shots: int
    invalid_shots: int


@dataclass(frozen=True)
class CardinalityProblem:
    matrix: object
    linear: object
    cardinality: int
    offset: float = 0
    max_memory_mb: float | None = None

    def __post_init__(self):
        linear = _fixed(self.linear)
        if linear.ndim != 1 or not len(linear):
            raise ValidationError("A cardinality QUBO requires a nonempty asset vector.")
        matrix = _fixed(self.matrix, (len(linear), len(linear)))
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise ValidationError("QUBO matrix must be symmetric.")
        k = integer(self.cardinality, "cardinality", 0)
        if k > len(linear):
            raise ValidationError("Cardinality exceeds the asset universe.")
        admission(3 * matrix.size + 4 * linear.size, self.max_memory_mb)
        matrix = 0.5 * matrix + 0.5 * matrix.T
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "linear", linear)
        object.__setattr__(self, "cardinality", k)
        object.__setattr__(self, "offset", real(self.offset))
        object.__setattr__(self, "max_memory_mb", memory_budget(self.max_memory_mb))

    @property
    def num_assets(self):
        return len(self.linear)

    def cost(self, selection, *, require_feasible=True):
        x = _bits(selection, self.num_assets)
        if require_feasible and int(x.sum()) != self.cardinality:
            raise ValidationError("Selection violates the hard cardinality constraint.")
        kernel = get_compute_kernel()
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(
                kernel.matmul(kernel.matmul(x, self.matrix), x)
                + kernel.matmul(self.linear, x)
                + self.offset
            )
        if not math.isfinite(value):
            raise NumericalError("Portfolio cost exceeds finite precision.")
        return value

    def condition(self, indices, fixed_selection):
        """Exact conditional QUBO, including cross-block costs and global offset."""
        indices = tuple(integer(i, "free asset", 0) for i in indices)
        if not indices or len(set(indices)) != len(indices) or max(indices) >= self.num_assets:
            raise ValidationError("Free assets must be nonempty, unique and in range.")
        fixed = _bits(fixed_selection, self.num_assets)
        outside = np.asarray(
            [i for i in range(self.num_assets) if i not in set(indices)], dtype=int
        )
        free = np.asarray(indices)
        k = self.cardinality - int(fixed[outside].sum())
        if not 0 <= k <= len(free):
            raise ValidationError("Fixed holdings leave an infeasible conditional cardinality.")
        x = fixed[outside]
        linear = self.linear[free] + (
            get_compute_kernel().matmul(2 * self.matrix[np.ix_(free, outside)], x)
            if len(outside)
            else 0
        )
        offset = self.offset + (
            float(
                get_compute_kernel().matmul(
                    get_compute_kernel().matmul(x, self.matrix[np.ix_(outside, outside)]), x
                )
                + get_compute_kernel().matmul(self.linear[outside], x)
            )
            if len(outside)
            else 0
        )
        return CardinalityProblem(
            self.matrix[np.ix_(free, free)], linear, k, offset, self.max_memory_mb
        )

    def merge(self, indices, local_selection, fixed_selection):
        indices = tuple(indices)
        conditional = self.condition(indices, fixed_selection)
        local = _bits(local_selection, len(indices))
        conditional.cost(local)
        result = _bits(fixed_selection, self.num_assets)
        result[np.asarray(indices)] = local
        self.cost(result)
        return result

    def exact(self, *, max_states=None):
        """Stream all feasible selections unless an explicit work limit is supplied."""
        if max_states is not None:
            limit = integer(max_states, "max_states", 1)
            if math.comb(self.num_assets, self.cardinality) > limit:
                raise ResourceError(
                    "Exact cardinality search exceeds max_states; condition a smaller block."
                )
        n, k = self.num_assets, self.cardinality
        complement = k > n // 2
        width = min(k, n - k)
        selection = np.full(n, int(complement), dtype=np.int8)
        if width:
            # Rank by the varying part of the objective. For x=1-y the linear
            # term becomes -(linear + Q1 + Q.T1); the quadratic term is unchanged.
            linear = self.linear
            if complement:
                linear = -(linear + self.matrix.sum(axis=0) + self.matrix.sum(axis=1))
            diagonal = linear + self.matrix.diagonal()
            budget = memory_budget(self.max_memory_mb) * 2**20
            batch = max(1, min(1024, int(budget // (128 * (width + 1)))))
            combinations = itertools.combinations(range(n), width)
            # A shared large term in the complement can erase small differences.
            # Include every near-minimum in a direct, original-objective comparison.
            matrix_scale = max(abs(float(self.matrix.min())), abs(float(self.matrix.max())))
            linear_scale = max(abs(float(self.linear.min())), abs(float(self.linear.max())))
            scale = n * n * matrix_scale + n * linear_scale + abs(self.offset)
            uncertainty = 16 * np.finfo(float).eps * (n + width**2) * scale
            best_value, best_indices = math.inf, None
            while block := tuple(itertools.islice(combinations, batch)):
                indices = np.asarray(block, dtype=np.intp)
                scores = diagonal[indices].sum(axis=1)
                for col in range(width - 1):
                    left, right = indices[:, col, None], indices[:, col + 1 :]
                    scores += (self.matrix[left, right] + self.matrix[right, left]).sum(axis=1)
                contenders = (
                    np.flatnonzero(scores <= scores.min() + uncertainty)
                    if np.isfinite(scores).all()
                    else range(len(scores))
                )
                for i in contenders:
                    selection.fill(int(complement))
                    selection[indices[i]] = int(not complement)
                    cost = self.cost(selection)
                    if not math.isfinite(cost):
                        raise ValidationError(
                            "Exact portfolio objective exceeds floating-point range."
                        )
                    # The last tied omission gives the first lexicographic holding.
                    if (
                        best_indices is None
                        or cost < best_value
                        or (complement and cost == best_value)
                    ):
                        best_value, best_indices = cost, indices[i].copy()
            selection.fill(int(complement))
            selection[best_indices] = int(not complement)
        return SelectionResult(selection, self.cost(selection))

    def _diagonal_seed(self):
        x = np.zeros(self.num_assets, np.int8)
        order = np.argsort(self.linear + self.matrix.diagonal(), kind="stable")
        x[order[: self.cardinality]] = 1
        return x

    def refine(self, selection, *, max_swaps=None, max_work=None):
        """Best-improvement feasible swaps, tiled by actual workspace.

        With no explicit swap limit, continue until no strictly improving
        feasible swap remains. A work limit is checked before each search.
        """
        x = _bits(selection, self.num_assets)
        current = self.cost(x)
        count = None if max_swaps is None else integer(max_swaps, "max_swaps", 0)
        limit = None if max_work is None else integer(max_work, "max_work", 1)
        n = self.num_assets
        budget = int(memory_budget(self.max_memory_mb) * 2**20)
        available = budget - self.matrix.nbytes - self.linear.nbytes - 128 * n
        capacity = available // 96
        if count == 0 or self.cardinality in (0, n):
            return SelectionResult(x, current)
        if capacity < 1:
            raise ResourceError("Cardinality swap workspace exceeds memory.")
        work, completed = n * n, 0
        while count is None or completed < count:
            held, absent = np.flatnonzero(x), np.flatnonzero(1 - x)
            work += 2 * n * n + len(held) * len(absent)
            if limit is not None and work > limit:
                raise ResourceError("Cardinality-preserving local refinement exceeds max_work.")
            product = get_compute_kernel().matmul(self.matrix, x)
            col_tile = min(len(absent), max(1, capacity))
            row_tile = max(1, capacity // col_tile)
            best = (0.0, n, n)
            for i0 in range(0, len(held), row_tile):
                i = held[i0 : i0 + row_tile, None]
                for j0 in range(0, len(absent), col_tile):
                    j = absent[None, j0 : j0 + col_tile]
                    delta = (
                        2 * (product[j] - product[i])
                        + self.matrix[i, i]
                        + self.matrix[j, j]
                        - 2 * self.matrix[i, j]
                        + self.linear[j]
                        - self.linear[i]
                    )
                    if not np.isfinite(delta).all():
                        raise NumericalError("Portfolio swap cost exceeds finite precision.")
                    row, column = np.unravel_index(np.argmin(delta), delta.shape)
                    candidate = (float(delta[row, column]), int(i[row, 0]), int(j[0, column]))
                    if candidate < best:
                        best = candidate
            if best[0] >= 0:
                break
            _, old, new = best
            x[old], x[new] = 0, 1
            updated = self.cost(x)
            # A strict comparison of the actual objective prevents numerical
            # cancellation from introducing cycles or worsening the incumbent.
            if updated >= current:
                x[old], x[new] = 1, 0
                break
            current = updated
            completed += 1
        return SelectionResult(x, current)

    def qaoa(self, **options):
        warnings.warn(
            "CardinalityProblem.qaoa() and CardinalityQAOAPlan are deprecated. "
            "Use WarmStartCVaRQAOAPlan or RecursiveQAOAPlan instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return CardinalityQAOAPlan(self, **options)


@dataclass(frozen=True)
class PortfolioSelection:
    expected_returns: object
    covariance: object
    cardinality: int
    risk_aversion: float = 1
    previous: object = None
    fees: object = 0
    turnover: float = 0
    ridge: float = 0
    max_memory_mb: float | None = None
    problem: CardinalityProblem = field(init=False, repr=False)

    def __post_init__(self):
        mean = _fixed(self.expected_returns)
        if mean.ndim != 1 or not len(mean):
            raise ValidationError("Expected returns must have one fixed value per asset.")
        n, k = len(mean), integer(self.cardinality, "cardinality", 1)
        if k > n:
            raise ValidationError("Cardinality exceeds the asset universe.")
        covariance = _fixed(self.covariance, (n, n))
        if not np.allclose(covariance, covariance.T, atol=1e-12, rtol=1e-10) or np.linalg.eigvalsh(
            covariance
        )[0] < -1e-10 * max(1, np.max(abs(covariance))):
            raise ValidationError("Portfolio covariance must be symmetric positive semidefinite.")
        previous = _fixed(np.zeros(n) if self.previous is None else self.previous, (n,))
        fees = _fixed(np.broadcast_to(self.fees, (n,)))
        values = tuple(real(getattr(self, name)) for name in ("risk_aversion", "turnover", "ridge"))
        if min(values) < 0 or np.any(previous < 0) or np.any(fees < 0):
            raise ValidationError(
                "Portfolio risk, trading penalties and previous holdings must be nonnegative."
            )
        risk, turnover, ridge = values
        matrix = 0.5 * risk * covariance / k**2 + np.eye(n) * (ridge + turnover) / (2 * k**2)
        linear = (
            -mean / k - turnover * previous / k + fees * (abs(1 / k - previous) - abs(previous))
        )
        offset = 0.5 * turnover * float(get_compute_kernel().matmul(previous, previous)) + float(
            get_compute_kernel().matmul(fees, abs(previous))
        )
        object.__setattr__(
            self, "problem", CardinalityProblem(matrix, linear, k, offset, self.max_memory_mb)
        )
        object.__setattr__(self, "cardinality", k)
        object.__setattr__(self, "max_memory_mb", self.problem.max_memory_mb)
        for name, value in (
            ("expected_returns", mean),
            ("covariance", covariance),
            ("previous", previous),
            ("fees", fees),
        ):
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class CardinalityQAOAPlan:
    problem: CardinalityProblem
    depth: int = 3
    topology: str = "ring"
    counterdiabatic: str = "local"
    initial_selection: object = None
    initial_mixing: float = np.pi / 4
    max_operations: int | None = None
    spec: LayerSpec = field(init=False, repr=False)
    _initial: tuple = field(init=False, repr=False)
    _cd_pairs: tuple = field(init=False, repr=False)
    energy_scale: float = field(init=False)

    def __post_init__(self):
        if not isinstance(self.problem, CardinalityProblem):
            raise ValidationError("Provide a CardinalityProblem.")
        depth, limit = (
            integer(self.depth, "depth", 1),
            resolve_operation_limit(self.max_operations),
        )
        if self.topology not in {"line", "ring"} or self.counterdiabatic not in {
            "none",
            "local",
            "full",
        }:
            raise ValidationError(
                "Use line/ring topology and none/local/full counterdiabatic correction."
            )
        n, problem = self.problem.num_assets, self.problem
        if n > limit:
            raise ResourceError("Circuit width exceeds max_operations.")
        selection = problem._diagonal_seed()
        if self.initial_selection is not None:
            selection = _bits(self.initial_selection, n)
        problem.cost(selection)
        h = -0.5 * (problem.linear + problem.matrix.sum(axis=1))
        coupling = problem.matrix * 0.5
        constant = (
            problem.offset
            + 0.5 * float(problem.linear.sum())
            + 0.25 * float(problem.matrix.sum() + np.trace(problem.matrix))
        )
        norm = float(np.sum(abs(h)) + np.sum(abs(np.triu(coupling, 1))))
        norm = norm if norm > 0 else 1
        edges = list(zip(range(n - 1), range(1, n), strict=True))
        if self.topology == "ring" and n > 2:
            edges.append((n - 1, 0))
        cd_pairs = []
        if self.counterdiabatic != "none":
            for i, j in edges:
                if h[i] != h[j]:
                    cd_pairs.append((i, j, None, float((h[i] - h[j]) / norm)))
                if self.counterdiabatic == "full":
                    for k in range(n):
                        if k not in (i, j) and coupling[i, k] != coupling[j, k]:
                            cd_pairs.append(
                                (i, j, k, float((coupling[i, k] - coupling[j, k]) / norm))
                            )
        terms = [(constant, {})] if constant else []
        terms += [(float(c), {i: "Z"}) for i, c in enumerate(h) if c]
        terms += [
            (float(coupling[i, j]), {i: "Z", j: "Z"})
            for i in range(n)
            for j in range(i + 1, n)
            if coupling[i, j]
        ]
        if not terms:
            terms = [(0.0, {})]
        descriptor = (n + 128) * len(terms) + 128 * len(cd_pairs)
        if descriptor > problem.max_memory_mb * 2**20:
            raise ResourceError("QAOA descriptors exceed max_memory_mb.")
        builder, parameters, initial = CircuitBuilder(n), [], []
        count = 0

        def emit(gate, *wires, angle=None):
            nonlocal count
            count += 1
            if count > limit or descriptor + 512 * count > problem.max_memory_mb * 2**20:
                raise ResourceError("QAOA circuit exceeds operation or descriptor budget.")
            builder.gate(gate, *wires, params=() if angle is None else (angle,))

        def rotation(sites, angle):
            wires = tuple(sorted(sites))
            for q in wires:
                if sites[q] == "Y":
                    emit("sdg", q)
                if sites[q] in {"X", "Y"}:
                    emit("h", q)
            pairs = list(zip(wires, wires[1:], strict=False))
            for a, b in pairs:
                emit("cx", a, b)
            emit("rz", wires[-1], angle=angle)
            for a, b in reversed(pairs):
                emit("cx", a, b)
            for q in reversed(wires):
                if sites[q] in {"X", "Y"}:
                    emit("h", q)
                if sites[q] == "Y":
                    emit("s", q)

        def mixer(angle):
            for i, j in edges:
                emit("rxx", i, j, angle=angle)
                emit("ryy", i, j, angle=angle)

        for q in np.flatnonzero(selection):
            emit("x", int(q))
        mixing = real(self.initial_mixing)
        if mixing and edges:
            mixer(mixing)
        phase = 0
        for layer in range(depth):
            fraction = (layer + 0.5) / depth
            if np.any(h) or np.any(np.triu(coupling, 1)) or constant:
                name = f"gamma_{layer}"
                parameters.append(name)
                initial.append(fraction / depth)
                gamma = Parameter(name)
                phase = phase - gamma * (constant / norm)
                for i, c in enumerate(h):
                    if c:
                        emit("rz", i, angle=2 * c / norm * gamma)
                for i in range(n):
                    for j in range(i + 1, n):
                        if coupling[i, j]:
                            emit("rzz", i, j, angle=2 * coupling[i, j] / norm * gamma)
            if edges:
                name = f"beta_{layer}"
                parameters.append(name)
                initial.append((1 - fraction) / depth)
                mixer(Parameter(name))
            if cd_pairs:
                name = f"cd_{layer}"
                parameters.append(name)
                initial.append(0.0)
                alpha = Parameter(name)
                for i, j, k, c in cd_pairs:
                    first, second = {i: "Y", j: "X"}, {i: "X", j: "Y"}
                    if k is not None:
                        first[k] = second[k] = "Z"
                    rotation(first, 2 * c * alpha)
                    rotation(second, -2 * c * alpha)
        circuit = builder.build().with_global_phase(phase)
        observables = []
        for coefficient, sites in terms:
            word = ["I"] * n
            for q, p in sites.items():
                word[q] = p
            observables.append(PauliString("".join(word), coefficient))
        object.__setattr__(
            self,
            "spec",
            LayerSpec(circuit, (), tuple(parameters), (Hamiltonian(tuple(observables)),)),
        )
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "max_operations", limit)
        object.__setattr__(self, "_initial", tuple(initial))
        object.__setattr__(self, "_cd_pairs", tuple(cd_pairs))
        object.__setattr__(self, "energy_scale", norm)

    def to_spec(self):
        return self.spec

    def to_dict(self):
        return dict(
            architecture="cardinality_preserving_portfolio_QAOA",
            num_qubits=self.problem.num_assets,
            cardinality=self.problem.cardinality,
            depth=self.depth,
            topology=self.topology,
            counterdiabatic=self.counterdiabatic,
            energy_scale=self.energy_scale,
            cd_pairs=len(self._cd_pairs),
            operations=len(self.spec.circuit.operations),
            parameters=len(self.spec.weight_parameters),
            initialization="feasible_basis_plus_XY; not_uniform_Dicke",
            guarantee="ideal_unitary_cardinality",
        )

    def initial_parameters(self, *, dtype="float64"):
        if np.dtype(dtype) not in {np.dtype("float32"), np.dtype("float64")}:
            raise ValidationError("QAOA parameters require float32/64.")
        return np.asarray(self._initial, dtype=dtype)

    def bound(self, weights):
        values = _fixed(weights, (len(self.spec.weight_parameters),))
        return self.spec.circuit.bind(dict(zip(self.spec.weight_parameters, values, strict=True)))

    def prepare_rewind(self, **options):
        """Compile the exact sparse energy and gradient engine for repeated optimization."""
        from ..autodiff.pauli_rewind import PauliRewindPlan

        options.setdefault("max_memory_mb", self.problem.max_memory_mb)
        options.setdefault("max_operations", self.max_operations)
        return PauliRewindPlan(
            self.spec.circuit, self.spec.observables, self.spec.weight_parameters, **options
        )

    @cached_property
    def _rewind(self):
        return self.prepare_rewind()

    def value_and_gradient(self, weights):
        """Return exact energy and gradient using the reusable native sparse sweep."""
        values = _fixed(weights, (len(self.spec.weight_parameters),))
        bindings = dict(zip(self.spec.weight_parameters, values, strict=True))
        return self._rewind.value_and_vjp(bindings, [1.0])

    def expectation(self, weights, *, backend=None, dense_qubit_limit=None, **options):
        """Evaluate batches using the input framework or the configured execution backend."""
        from ..sim.dense import expectations

        ops = Ops(weights)
        w = ops.real(weights)
        if w.shape[-1:] != (len(self.spec.weight_parameters),):
            raise ValidationError("QAOA weight width differs from the circuit.")
        if dense_qubit_limit is not None:
            dense_qubit_limit = integer(dense_qubit_limit, "dense_qubit_limit", 1)
        if options.get("max_qubits") is not None and self.problem.num_assets > integer(
            options["max_qubits"], "max_qubits", 1
        ):
            raise ResourceError("QAOA source exceeds the explicit max_qubits limit.")
        if not self.spec.weight_parameters:
            selection = (
                self.problem._diagonal_seed()
                if self.initial_selection is None
                else _bits(self.initial_selection, self.problem.num_assets)
            )
            return ops.sum(w, axis=-1) * 0 + self.problem.cost(selection)
        options.setdefault("max_memory_mb", self.problem.max_memory_mb)
        selected = ("auto" if ops.name == "numpy" else ops.name) if backend is None else backend
        if isinstance(selected, str) and selected == "pauli-rewind":
            values = _fixed(w)
            flat = values.reshape(-1, len(self.spec.weight_parameters))
            if not len(flat):
                return np.empty(values.shape[:-1], dtype=np.float64)
            plan = (
                self._rewind
                if options["max_memory_mb"] == self.problem.max_memory_mb
                else self.prepare_rewind(max_memory_mb=options["max_memory_mb"])
            )
            columns = {name: flat[:, j] for j, name in enumerate(self.spec.weight_parameters)}
            return plan.expectations(columns, batch_size=len(flat))[:, 0].reshape(values.shape[:-1])
        scalable_req = isinstance(selected, str) and selected in {"mps", "pauli_prop", "router"}
        auto_scalable = (
            isinstance(selected, str)
            and selected == "auto"
            and dense_qubit_limit is not None
            and self.problem.num_assets > dense_qubit_limit
        )
        if scalable_req or auto_scalable:
            values = _fixed(w)
            flat_rows = values.reshape(-1, values.shape[-1])
            out_vals = np.empty(flat_rows.shape[0], dtype=np.float64)
            obs = self.spec.observables[0]
            engine = selected if scalable_req else "mps"
            if engine == "mps":
                from ..runtime.backends import ExecutionOptions
                from ..sim._mps import MPSBackend

                mps = MPSBackend()
                opts = ExecutionOptions(
                    max_memory_mb=options["max_memory_mb"], max_qubits=options.get("max_qubits")
                )
                for idx_r, row in enumerate(flat_rows):
                    out_vals[idx_r] = float(
                        np.real(mps.readout(self.bound(row), (obs,), options=opts).values[0])
                    )
            elif engine == "pauli_prop":
                from ..sim.pauli_prop import PauliPropagationPlan

                plan = PauliPropagationPlan(
                    self.spec.circuit, obs, max_memory_mb=options["max_memory_mb"]
                )
                for idx_r, row in enumerate(flat_rows):
                    bind = dict(zip(self.spec.weight_parameters, row, strict=True))
                    out_vals[idx_r] = float(plan.run(bind).expectation)
            else:
                from ..sim.router import RouterConfig, UnifiedSimRouter

                router = UnifiedSimRouter(RouterConfig(max_memory_mb=options["max_memory_mb"]))
                for idx_r, row in enumerate(flat_rows):
                    out_vals[idx_r] = float(np.real(router.run(self.bound(row), obs).value))
            return out_vals.reshape(values.shape[:-1])
        if not (isinstance(selected, str) and selected in {"numpy", "torch", "jax"}):
            from ..sim.batch import expectations_batch

            if math.prod(w.shape) * 8 > memory_budget(options["max_memory_mb"]) * 2**20:
                raise ResourceError("QAOA bindings exceed the working-memory budget.")
            values = _fixed(w)
            rows = (
                dict(zip(self.spec.weight_parameters, row, strict=True))
                for row in values.reshape(-1, values.shape[-1])
            )
            return expectations_batch(
                self.spec.circuit, self.spec.observables, rows, backend=selected, **options
            ).reshape(values.shape[:-1])
        bindings = {name: w[..., i] for i, name in enumerate(self.spec.weight_parameters)}
        return expectations(
            self.spec.circuit,
            self.spec.observables,
            bindings,
            backend=selected,
            **options,
        )[..., 0]

    def sample(self, weights, *, shots=1024, backend="auto", **options):
        from ..sim.dense import sample

        options.setdefault("max_memory_mb", self.problem.max_memory_mb)
        return self.decode_counts(
            sample(self.bound(weights), shots=shots, backend=backend, **options)
        )

    def solve(
        self,
        weights,
        *,
        shots=1024,
        backend="auto",
        max_exact_states=4096,
        max_swaps=None,
        classical_selection=None,
        min_gain=0,
        **options,
    ):
        """Return a feasible decision, accepting sampled holdings only on a strict cost gain.

        Small universes are solved exactly without a backend call. Larger ones
        use a classical swap incumbent and can include a caller's stronger solution.
        """
        from ..sim.dense import sample

        problem = self.problem
        weights = _fixed(weights, (len(self.spec.weight_parameters),))
        exact = integer(max_exact_states, "max_exact_states")
        swaps = None if max_swaps is None else integer(max_swaps, "max_swaps")
        shots = integer(shots, "shots", 1)
        gain = real(min_gain)
        if gain < 0:
            raise ValidationError("min_gain must be nonnegative.")
        if classical_selection is not None:
            problem.cost(classical_selection)
        if math.comb(problem.num_assets, problem.cardinality) <= exact:
            best = problem.exact(max_states=exact)
            return PortfolioDecision(*best, "classical_exact", best.cost, None, 0, 0)
        best = problem.refine(problem._diagonal_seed(), max_swaps=swaps)
        if classical_selection is not None:
            incumbent = SelectionResult(
                _bits(classical_selection, problem.num_assets), problem.cost(classical_selection)
            )
            refined = problem.refine(incumbent.selection, max_swaps=swaps)
            best = min((best, incumbent, refined), key=lambda item: item.cost)
        options.setdefault("max_memory_mb", problem.max_memory_mb)
        counts = sample(self.bound(weights), shots=shots, backend=backend, **options)
        candidate, feasible, invalid, _ = self._score_counts(counts)
        if candidate is not None and candidate.cost < best.cost - gain:
            return PortfolioDecision(
                *candidate, "sampled", best.cost, candidate.cost, feasible, invalid
            )
        return PortfolioDecision(
            *best,
            "classical_local",
            best.cost,
            None if candidate is None else candidate.cost,
            feasible,
            invalid,
        )

    def _score_counts(self, counts):
        if not isinstance(counts, Mapping) or not counts:
            raise ValidationError("Provide nonempty canonical q0-MSB sample counts.")
        feasible, invalid, total_cost, best = 0, 0, 0.0, None
        for word, count in counts.items():
            count = integer(count, "shot count", 0)
            if (
                not isinstance(word, str)
                or len(word) != self.problem.num_assets
                or set(word) - {"0", "1"}
            ):
                raise ValidationError(
                    "Counts must contain q0-MSB bit strings matching the asset universe."
                )
            if not count:
                continue
            x = np.fromiter((int(q) for q in word), np.int8)
            if int(x.sum()) != self.problem.cardinality:
                invalid += count
                continue
            cost = self.problem.cost(x)
            feasible += count
            total_cost += count * cost
            if best is None or cost < best.cost:
                best = SelectionResult(x, cost)
        return best, feasible, invalid, total_cost

    def decode_counts(self, counts):
        best, feasible, invalid, total_cost = self._score_counts(counts)
        if not feasible:
            raise ValidationError(
                "No feasible cardinality sample; inspect hardware noise or use a smaller circuit."
            )
        return PortfolioSamples(best.selection, best.cost, feasible, invalid, total_cost / feasible)
