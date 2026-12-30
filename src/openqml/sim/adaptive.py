"""Bounded, inspectable selection of exact floating-point readout algorithms."""

import json
import math
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from threading import RLock

import numpy as np

from ..compute._cache import SingleFlightCache
from ..compute.kernel import (
    _available_memory,
    get_compute_kernel,
    memory_budget,
    resolve_branch_limit,
    resolve_memory_budget_bytes,
)
from ..errors import ConversionError, MissingDependencyError, ResourceError, ValidationError
from ..ir._clifford import CLIFFORD_GATES
from ..ir._serialization import resolve_operation_limit
from ..ir.compiler import _check_circuit_limits
from ..ir.core import (
    _EFFECT_EXEMPT_GATES,
    LOOP_OPERATIONS,
    UNITARY_GATES,
    _require_circuit,
    integer,
)
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_terms,
)
from ..ir.parameters import real
from ..runtime.backends import BackendCapabilities

_ALLOWED_METHODS = frozenset(
    (
        "auto",
        "pauli",
        "stabilizer",
        "mps",
        "statevector",
        "density",
        "components",
        "light-cone",
        "tensor-network",
    )
)
_ALLOWED_DEVICES = frozenset(("CPU", "GPU", "auto"))
_EVAL_BACKENDS = frozenset(("numpy", "torch", "jax"))
_T_GATES = frozenset(("t", "tdg"))
_PROFILE_CACHE_MAXSIZE = 512
_PLAN_CACHE_MAXSIZE = 256
_MPS_RUNNER_CACHE_MAXSIZE = 32
_FP_MASK = 0xFFFFFFFFFFFFFFFF

_PROFILE_CACHE: OrderedDict = OrderedDict()
_PROFILE_CACHE_LOCK = RLock()
_PLAN_CACHE = SingleFlightCache(_PLAN_CACHE_MAXSIZE)
_MPS_RUNNER_CACHE: OrderedDict = OrderedDict()
_MPS_RUNNER_LOCK = RLock()
_NUMPY_TENSOR_OPS = None


def _get_numpy_tensor_ops():
    """Return a cached NumPy _TensorOps instance without eager dense import."""
    global _NUMPY_TENSOR_OPS
    ops = _NUMPY_TENSOR_OPS
    if ops is None:
        from .dense import _TensorOps

        ops = _TensorOps()
        _NUMPY_TENSOR_OPS = ops
    return ops


def _get_mps_runner(max_bond_dimension, max_operations, max_work):
    """Reuse stateless MPSBackend instances for matching policy tuples."""
    key = (max_bond_dimension, max_operations, max_work)
    with _MPS_RUNNER_LOCK:
        runner = _MPS_RUNNER_CACHE.get(key)
        if runner is not None:
            _MPS_RUNNER_CACHE.move_to_end(key)
            return runner
    from ._mps import MPSBackend

    runner = MPSBackend(
        max_bond_dimension=max_bond_dimension,
        max_operations=max_operations,
        max_work=max_work,
    )
    with _MPS_RUNNER_LOCK:
        _MPS_RUNNER_CACHE[key] = runner
        _MPS_RUNNER_CACHE.move_to_end(key)
        while len(_MPS_RUNNER_CACHE) > _MPS_RUNNER_CACHE_MAXSIZE:
            _MPS_RUNNER_CACHE.popitem(last=False)
    return runner


def _clear_adaptive_caches():
    """Clear internal circuit-profile, plan, and runner caches."""
    with _PROFILE_CACHE_LOCK:
        _PROFILE_CACHE.clear()
    _PLAN_CACHE._reset()
    with _MPS_RUNNER_LOCK:
        _MPS_RUNNER_CACHE.clear()


@dataclass(frozen=True)
class CircuitProfile:
    """Single-pass structural and interaction-graph profile of a circuit."""

    num_qubits: int
    num_operations: int
    is_clifford: bool
    t_count: int
    non_clifford_count: int
    all_unitary_gates: bool
    has_effects: bool
    has_measurements: bool
    has_classical_control: bool
    has_runtime_control: bool
    one_qubit_count: int
    two_qubit_count: int
    multi_qubit_count: int
    measurement_count: int
    max_arity: int
    parameter_count: int
    active_qubit_count: int
    active_qubit_mask: int | None
    num_components: int
    max_component_size: int
    bandwidth: int
    cutwidth: int
    two_qubit_edge_count: int
    structural_fingerprint: int

    @property
    def is_single_connected_component(self) -> bool:
        return (
            not self.has_classical_control
            and self.num_qubits > 0
            and self.active_qubit_count == self.num_qubits
            and self.max_component_size == self.num_qubits
        )


def _compute_cutwidth(edges, min_edge_q, max_edge_q, budget):
    """Compute linear-order cutwidth in O(E + span) or O(E log E) for sparse registers."""
    n_edges = len(edges)
    if n_edges == 0:
        return 0
    edge_span = max_edge_q - min_edge_q
    # A difference array uses one Python-list slot per spanned wire and
    # avoids sorting; prefer sparse events for wide, lightly touched spans.
    dense_bytes = 36 * (edge_span + 2)
    sparse_bytes = 2 * n_edges * 96
    if dense_bytes <= min(sparse_bytes, budget):
        diff = [0] * (edge_span + 2)
        base = min_edge_q
        for lo, hi in edges:
            diff[lo - base] += 1
            diff[hi - base] -= 1
        cur = 0
        cw = 0
        for delta in diff:
            cur += delta
            if cur > cw:
                cw = cur
        return cw
    events = []
    append_event = events.append
    for lo, hi in edges:
        append_event((lo, 1))
        append_event((hi, -1))
    events.sort()
    cur = 0
    cw = 0
    for _, delta in events:
        cur += delta
        if cur > cw:
            cw = cur
    return cw


def analyze_circuit(circuit) -> CircuitProfile:
    """Analyze circuit structure and qubit interaction graph in a single O(G) pass."""
    _require_circuit(circuit)
    policy = get_compute_kernel().policy
    # The optional bitmask depends on the active memory ceiling.
    cache_key = (circuit, policy.max_memory_mb, policy.cache_bytes)
    with _PROFILE_CACHE_LOCK:
        cached = _PROFILE_CACHE.get(cache_key)
        if cached is not None and policy.cache_entries:
            _PROFILE_CACHE.move_to_end(cache_key)
            return cached

    budget = resolve_memory_budget_bytes()
    num_qubits = circuit.num_qubits
    ops = circuit.operations
    num_operations = len(ops)

    clifford_gates = CLIFFORD_GATES
    t_gates = _T_GATES
    unitary_gates = UNITARY_GATES
    effect_exempt = _EFFECT_EXEMPT_GATES
    loop_ops = LOOP_OPERATIONS

    is_clifford = True
    t_count = 0
    non_clifford_count = 0
    all_unitary_gates = True
    has_effects = False
    has_measurements = False
    has_classical_control = False
    has_runtime_control = False
    one_qubit_count = 0
    two_qubit_count = 0
    multi_qubit_count = 0
    measurement_count = 0
    max_arity = 0
    bandwidth = 0

    # Count an upper bound on touched wires rather than treating register
    # width as an algorithmic restriction. Dense lists trade idle-wire
    # capacity for much lower Python bookkeeping overhead per touched wire.
    active_bound = min(num_qubits, sum(len(op.qubits) for op in ops if op.name != "barrier"))
    dense_bytes = 48 * num_qubits
    sparse_bytes = 160 * active_bound
    use_dense_uf = dense_bytes <= min(sparse_bytes, budget)
    mask_bytes = (num_qubits + 7) // 8
    use_bitmask = mask_bytes <= min(budget, 8 * max(1, active_bound))
    mask_buffer = bytearray(mask_bytes) if use_bitmask else None

    edges: set[tuple[int, int]] = set()
    add_edge = edges.add
    min_edge_q = num_qubits
    max_edge_q = -1

    fp_parts = []
    append_fp = fp_parts.append

    if use_dense_uf:
        parent_arr = list(range(num_qubits))
        size_arr = [1] * num_qubits
        touched = bytearray(num_qubits)

        for op in ops:
            name = op.name
            qs = op.qubits
            cond = op.condition
            blocks = op.blocks

            if cond is not None or blocks:
                has_classical_control = True
                is_clifford = False
                append_fp((name, qs, op.clbits, cond, len(blocks)))
            elif op.clbits:
                append_fp((name, qs, op.clbits))
            else:
                append_fp((name, qs))

            if name not in unitary_gates:
                all_unitary_gates = False
                if name not in effect_exempt:
                    has_effects = True
                    if name == "measure":
                        has_measurements = True
                        measurement_count += 1
                    elif name in loop_ops or name == "index_error":
                        has_runtime_control = True

            if name == "barrier":
                continue

            if name not in clifford_gates:
                is_clifford = False
                non_clifford_count += 1
                if name in t_gates:
                    t_count += 1
            elif cond is not None or blocks:
                non_clifford_count += 1

            arity = len(qs)
            if arity > max_arity:
                max_arity = arity

            if arity == 1:
                one_qubit_count += 1
                touched[qs[0]] = 1
            elif arity == 2:
                two_qubit_count += 1
                a, b = qs
                touched[a] = 1
                touched[b] = 1
                ra = a
                while parent_arr[ra] != ra:
                    parent_arr[ra] = parent_arr[parent_arr[ra]]
                    ra = parent_arr[ra]
                rb = b
                while parent_arr[rb] != rb:
                    parent_arr[rb] = parent_arr[parent_arr[rb]]
                    rb = parent_arr[rb]
                if ra != rb:
                    if size_arr[ra] < size_arr[rb]:
                        ra, rb = rb, ra
                    parent_arr[rb] = ra
                    size_arr[ra] += size_arr[rb]
                if a < b:
                    lo, hi = a, b
                else:
                    lo, hi = b, a
                if hi > lo:
                    span = hi - lo
                    if span > bandwidth:
                        bandwidth = span
                    add_edge((lo, hi))
                    if lo < min_edge_q:
                        min_edge_q = lo
                    if hi > max_edge_q:
                        max_edge_q = hi
            elif arity > 2:
                multi_qubit_count += 1
                q0 = qs[0]
                touched[q0] = 1
                r0 = q0
                while parent_arr[r0] != r0:
                    parent_arr[r0] = parent_arr[parent_arr[r0]]
                    r0 = parent_arr[r0]
                lo = q0
                hi = q0
                for q in qs[1:]:
                    touched[q] = 1
                    if q < lo:
                        lo = q
                    elif q > hi:
                        hi = q
                    rq = q
                    while parent_arr[rq] != rq:
                        parent_arr[rq] = parent_arr[parent_arr[rq]]
                        rq = parent_arr[rq]
                    if rq != r0:
                        if size_arr[r0] < size_arr[rq]:
                            r0, rq = rq, r0
                        parent_arr[rq] = r0
                        size_arr[r0] += size_arr[rq]
                if hi > lo:
                    span = hi - lo
                    if span > bandwidth:
                        bandwidth = span
                    add_edge((lo, hi))
                    if lo < min_edge_q:
                        min_edge_q = lo
                    if hi > max_edge_q:
                        max_edge_q = hi

        active_qubit_count = 0
        active_comp_count = 0
        max_active_size = 0
        for q in range(num_qubits):
            if touched[q]:
                active_qubit_count += 1
                if mask_buffer is not None:
                    mask_buffer[q // 8] |= 1 << (q % 8)
                if parent_arr[q] == q:
                    active_comp_count += 1
                    sz = size_arr[q]
                    if sz > max_active_size:
                        max_active_size = sz
    else:
        # Sparse disjoint-set over touched qubits: O(G * alpha(n)) time and
        # O(|V_active|) space, safe for huge idle registers (e.g. 10**8 qubits).
        parent_map: dict[int, int] = {}
        size_map: dict[int, int] = {}

        for op in ops:
            name = op.name
            qs = op.qubits
            cond = op.condition
            blocks = op.blocks

            if cond is not None or blocks:
                has_classical_control = True
                is_clifford = False
                append_fp((name, qs, op.clbits, cond, len(blocks)))
            elif op.clbits:
                append_fp((name, qs, op.clbits))
            else:
                append_fp((name, qs))

            if name not in unitary_gates:
                all_unitary_gates = False
                if name not in effect_exempt:
                    has_effects = True
                    if name == "measure":
                        has_measurements = True
                        measurement_count += 1
                    elif name in loop_ops or name == "index_error":
                        has_runtime_control = True

            if name == "barrier":
                continue

            if name not in clifford_gates:
                is_clifford = False
                non_clifford_count += 1
                if name in t_gates:
                    t_count += 1
            elif cond is not None or blocks:
                non_clifford_count += 1

            arity = len(qs)
            if arity > max_arity:
                max_arity = arity

            if arity == 1:
                one_qubit_count += 1
                q0 = qs[0]
                if q0 not in parent_map:
                    parent_map[q0] = q0
                    size_map[q0] = 1
            elif arity == 2:
                two_qubit_count += 1
                a, b = qs
                if a not in parent_map:
                    parent_map[a] = a
                    size_map[a] = 1
                if b not in parent_map:
                    parent_map[b] = b
                    size_map[b] = 1
                ra = a
                while parent_map[ra] != ra:
                    parent_map[ra] = parent_map[parent_map[ra]]
                    ra = parent_map[ra]
                rb = b
                while parent_map[rb] != rb:
                    parent_map[rb] = parent_map[parent_map[rb]]
                    rb = parent_map[rb]
                if ra != rb:
                    if size_map[ra] < size_map[rb]:
                        ra, rb = rb, ra
                    parent_map[rb] = ra
                    size_map[ra] += size_map[rb]
                if a < b:
                    lo, hi = a, b
                else:
                    lo, hi = b, a
                if hi > lo:
                    span = hi - lo
                    if span > bandwidth:
                        bandwidth = span
                    add_edge((lo, hi))
                    if lo < min_edge_q:
                        min_edge_q = lo
                    if hi > max_edge_q:
                        max_edge_q = hi
            elif arity > 2:
                multi_qubit_count += 1
                q0 = qs[0]
                if q0 not in parent_map:
                    parent_map[q0] = q0
                    size_map[q0] = 1
                r0 = q0
                while parent_map[r0] != r0:
                    parent_map[r0] = parent_map[parent_map[r0]]
                    r0 = parent_map[r0]
                lo = q0
                hi = q0
                for q in qs[1:]:
                    if q < lo:
                        lo = q
                    elif q > hi:
                        hi = q
                    if q not in parent_map:
                        parent_map[q] = q
                        size_map[q] = 1
                    rq = q
                    while parent_map[rq] != rq:
                        parent_map[rq] = parent_map[parent_map[rq]]
                        rq = parent_map[rq]
                    if rq != r0:
                        if size_map[r0] < size_map[rq]:
                            r0, rq = rq, r0
                        parent_map[rq] = r0
                        size_map[r0] += size_map[rq]
                if hi > lo:
                    span = hi - lo
                    if span > bandwidth:
                        bandwidth = span
                    add_edge((lo, hi))
                    if lo < min_edge_q:
                        min_edge_q = lo
                    if hi > max_edge_q:
                        max_edge_q = hi

        active_qubit_count = len(parent_map)
        active_comp_count = 0
        max_active_size = 0
        for q, p in parent_map.items():
            if mask_buffer is not None:
                mask_buffer[q // 8] |= 1 << (q % 8)
            if q == p:
                active_comp_count += 1
                sz = size_map[q]
                if sz > max_active_size:
                    max_active_size = sz

    if has_classical_control:
        if not has_runtime_control:
            has_runtime_control = circuit.has_runtime_control
        if not has_measurements:
            has_measurements = circuit.has_measurements

    idle_qubits = num_qubits - active_qubit_count
    num_components = active_comp_count + idle_qubits
    max_component_size = max_active_size if (max_active_size > 0 or idle_qubits <= 0) else 1

    cutwidth = _compute_cutwidth(edges, min_edge_q, max_edge_q, budget)
    fp = hash((num_qubits, circuit.num_clbits, tuple(fp_parts))) & _FP_MASK

    profile = CircuitProfile(
        num_qubits=num_qubits,
        num_operations=num_operations,
        is_clifford=is_clifford,
        t_count=t_count,
        non_clifford_count=non_clifford_count,
        all_unitary_gates=all_unitary_gates,
        has_effects=has_effects,
        has_measurements=has_measurements,
        has_classical_control=has_classical_control,
        has_runtime_control=has_runtime_control,
        one_qubit_count=one_qubit_count,
        two_qubit_count=two_qubit_count,
        multi_qubit_count=multi_qubit_count,
        measurement_count=measurement_count,
        max_arity=max_arity,
        parameter_count=len(circuit.parameters),
        active_qubit_count=active_qubit_count,
        active_qubit_mask=int.from_bytes(mask_buffer, "little")
        if mask_buffer is not None
        else None,
        num_components=num_components,
        max_component_size=max_component_size,
        bandwidth=bandwidth,
        cutwidth=cutwidth,
        two_qubit_edge_count=len(edges),
        structural_fingerprint=fp,
    )

    with _PROFILE_CACHE_LOCK:
        if policy.cache_entries and policy.cache_bytes:
            _PROFILE_CACHE[cache_key] = profile
            _PROFILE_CACHE.move_to_end(cache_key)
        while len(_PROFILE_CACHE) > min(_PROFILE_CACHE_MAXSIZE, policy.cache_entries):
            _PROFILE_CACHE.popitem(last=False)
    return profile


def _budget(value):
    if value is None:
        available = _available_memory()
        budget = available / (4 * 2**20)
        if budget <= 0:
            raise ResourceError("Available memory cannot support the automatic working budget.")
        return float(budget), "quarter_available_host_or_container_memory"
    value = real(value)
    if value <= 0:
        raise ValidationError("max_memory_mb must be positive.")
    return value, "explicit"


def _fits(exponent, budget, coefficient=1):
    numerator, denominator = budget.as_integer_ratio()
    capacity = (numerator << 20) // denominator
    return coefficient <= capacity >> exponent


def _dense_readouts(observables, width, budget):
    sparse = 0
    for obs in observables:
        if isinstance(obs, (SparsePauliString, SparseHamiltonian)):
            sparse += len(_pauli_terms(obs))
    if not sparse:
        return observables
    if sparse * (3 * width + 256) > get_compute_kernel()._prepare_budget(budget).max_bytes:
        raise ResourceError("Adaptive Pauli readouts exceed the working-memory budget.")

    def word(term):
        labels = width * bytearray(b"I")
        for site, label in term.sites:
            labels[site] = ord(label)
        return PauliString(labels.decode("ascii"), term.coefficient)

    output = []
    for obs in observables:
        if isinstance(obs, SparsePauliString):
            obs = word(obs)
        elif isinstance(obs, SparseHamiltonian):
            obs = Hamiltonian(tuple(word(term) for term in obs.terms))
        output.append(obs)
    return tuple(output)


def _dense_bytes(width, density=False, itemsize=16):
    exponent = (2 if density else 1) * width + 6
    return ((1 << exponent) // 16) * itemsize if exponent < 63 else None


def _stabilizer_workspace(width, terms):
    return 1024 + width * (32 + 16 * ((terms + 63) // 64)) + 32 * terms


def _sparse_mps_layout(circuit, observables, budget, max_bond_dimension, max_work):
    """Admit the same compact register and descriptor reserve as MPSBackend."""
    from ._mps import _layout
    from ._mps_readout import sparse_readout_cone

    capacity = get_compute_kernel()._prepare_budget(budget).max_bytes
    try:
        local, _, wires, available = sparse_readout_cone(
            circuit, observables, max_work=max_work, budget=capacity
        )
    except ResourceError as error:
        return None, str(error)
    if 256 * local.num_qubits > available:
        return None, "MPS site bookkeeping exceeds max_memory_mb."
    profile, reason = _layout(local, max_bond_dimension, max_work, multisite=True)
    if profile is not None and profile["analysis_complete"]:
        profile["workspace_bytes"] += capacity - available
        profile["simulated_qubits"] = len(wires)
    return profile, reason


def _gpu_status(device=None):
    """Check the installed native tensor runtime; a CPU wheel needs no GPU extra."""
    from ..interop.adapters._common import dependency

    try:
        torch = dependency("torch", "torch")
    except MissingDependencyError:
        return False, 0
    available = getattr(getattr(torch, "cuda", None), "is_available", None)
    try:
        if not callable(available) or not available():
            return False, 0
    except (RuntimeError, OSError, ValueError):
        return False, 0
    try:
        from ..runtime.environment import _torch_free_device_memory

        target = torch.device("cuda", torch.cuda.current_device()) if device is None else device
        free = _torch_free_device_memory(torch, target)
        if free is None:
            return False, 0
    except Exception:
        return False, 0
    return True, int(free)


@dataclass(frozen=True)
class ExecutionCandidate:
    method: str
    eligible: bool
    reason: str
    working_bytes: int | None = None


@dataclass(frozen=True)
class AdaptivePlan:
    circuit: object = field(repr=False)
    observables: tuple = field(repr=False)
    selected_method: str | None
    max_memory_mb: float
    memory_policy: str
    max_qubits: int | None
    max_branches: int
    candidates: tuple[ExecutionCandidate, ...]
    mps_profile: dict | None
    _pauli: object = field(default=None, repr=False, compare=False)
    _runner: object = field(default=None, repr=False, compare=False)
    dense_device: str = "CPU"
    _components: object = field(default=None, repr=False, compare=False)
    _tensor: object = field(default=None, repr=False, compare=False)
    _stabilizer_values: tuple | None = field(default=None, repr=False, compare=False)
    _profile: CircuitProfile | None = field(default=None, repr=False, compare=False)
    _light_cone: object = field(default=None, repr=False, compare=False)

    @property
    def supported(self):
        return self.selected_method is not None

    def to_dict(self):
        return {
            "scope": "declared_expectations_from_zero_state",
            "selected_method": self.selected_method,
            "device": None
            if not self.supported
            else "GPU"
            if self.selected_method == "statevector-gpu"
            else "CPU",
            "requested_dense_device": self.dense_device,
            "supported": self.supported,
            "num_qubits": self.circuit.num_qubits,
            "max_qubits": self.max_qubits,
            "max_memory_mb": self.max_memory_mb,
            "memory_policy": self.memory_policy,
            "exactness": "no_intentional_truncation_or_shot_approximation; "
            "floating_point_roundoff_remains",
            "memory_guarantee": "representation_admission_model_not_process_RSS_limit",
            "mps_profile": self.mps_profile,
            "component_profile": None if self._components is None else self._components.to_dict(),
            "light_cone_profile": None
            if self._light_cone is None
            else {
                "groups": len(self._light_cone.groups),
                "max_group_qubits": max(
                    (g.circuit.num_qubits for g in self._light_cone.groups), default=0
                ),
                "planning_work": self._light_cone.planning_work,
                "working_bytes_per_row": self._light_cone.working_bytes_per_row,
            },
            "tensor_profile": None if self._tensor is None else self._tensor.to_dict(),
            "candidates": [asdict(candidate) for candidate in self.candidates],
        }

    def to_json(self, *, indent=2):
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def raise_for_errors(self):
        if not self.supported:
            details = "; ".join(f"{c.method}: {c.reason}" for c in self.candidates)
            raise ResourceError(f"No admitted exact execution method. {details}")

    def evaluate(self, bindings=None, *, backend="numpy", like=None, batch_shape=None):
        self.raise_for_errors()
        if backend not in _EVAL_BACKENDS:
            raise ValidationError("Evaluation backend must be numpy, torch or jax.")
        method = self.selected_method
        if method == "light-cone":
            return self._light_cone.evaluate(
                bindings, backend=backend, like=like, batch_shape=batch_shape
            )
        if method == "pauli":
            return self._pauli.evaluate(
                bindings, backend=backend, like=like, batch_shape=batch_shape
            )
        if method == "stabilizer":
            if (
                bindings is None
                and backend == "numpy"
                and like is None
                and batch_shape is None
                and not self.circuit.parameters
            ):
                return np.array(self._stabilizer_values, dtype=float)
            from .pauli import _prepare_bindings

            ops, local, shape = _prepare_bindings(
                bindings, backend, like, batch_shape, set(self.circuit.parameters), ()
            )
            if (
                8 * max(1, math.prod(shape)) * (len(local) + len(self.observables))
                > memory_budget(self.max_memory_mb) * 2**20
            ):
                raise ResourceError("Stabilizer readout batch exceeds max_memory_mb.")
            values = ops.array(self._stabilizer_values, real_value=True)
            for parameter in local.values():
                values = values + parameter[..., None] * 0
            return ops.xp.broadcast_to(values, shape + (len(self.observables),))
        if method == "components":
            return self._components.evaluate(
                bindings, backend=backend, like=like, batch_shape=batch_shape
            )
        if method == "tensor-network":
            return self._tensor.evaluate(
                bindings, backend=backend, like=like, batch_shape=batch_shape
            )
        if method == "density":
            from .dense import _TensorOps
            from .density import _expectations_from_density, density_matrix

            rho = density_matrix(
                self.circuit,
                bindings,
                backend=backend,
                like=like,
                max_qubits=self.circuit.num_qubits,
                max_memory_mb=self.max_memory_mb,
                max_branches=self.max_branches,
                batch_shape=batch_shape,
            )
            ops = (
                _get_numpy_tensor_ops()
                if backend == "numpy" and like is None
                else _TensorOps(backend, rho.real if like is None else like)
            )
            return _expectations_from_density(rho, self.observables, self.circuit.num_qubits, ops)
        if method == "statevector":
            if backend == "numpy" and like is None:
                from .dense import _expectations_from_state, statevector

                state = statevector(
                    self.circuit,
                    bindings,
                    backend="numpy",
                    max_qubits=(
                        self.circuit.num_qubits if self.max_qubits is None else self.max_qubits
                    ),
                    max_memory_mb=self.max_memory_mb,
                    batch_shape=batch_shape,
                )
                return _expectations_from_state(
                    state, self.observables, self.circuit.num_qubits, _get_numpy_tensor_ops()
                )
            from .dense import expectations

            return expectations(
                self.circuit,
                self.observables,
                bindings,
                backend=backend,
                like=like,
                max_qubits=self.circuit.num_qubits if self.max_qubits is None else self.max_qubits,
                max_memory_mb=self.max_memory_mb,
                max_branches=self.max_branches,
                batch_shape=batch_shape,
            )
        if method == "statevector-gpu":
            import torch

            from ..runtime.backends import get_backend
            from ._cuda import _cuda_native_context
            from .dense import expectations

            if backend not in {"numpy", "torch"}:
                raise ValidationError(
                    "CUDA dense plans support numpy output or native torch autodiff."
                )
            if like is None:
                from .dense import _TensorOps

                native = tuple(v for v in (bindings or {}).values() if isinstance(v, torch.Tensor))
                if native:
                    context = _TensorOps("torch", binding_values=native)
                    like = torch.empty((), device=context.device, dtype=context.real_dtype)
                else:
                    like = _cuda_native_context(get_backend("gpu"))
            if not isinstance(like, torch.Tensor) or like.device.type != "cuda":
                raise ValidationError("CUDA plans require a CUDA tensor context.")
            available, free = _gpu_status(like.device)
            if not available or free <= 0:
                raise ResourceError(
                    "Free CUDA memory changed after planning; re-plan the execution."
                )
            with torch.no_grad() if backend == "numpy" else nullcontext():
                values = expectations(
                    self.circuit,
                    self.observables,
                    bindings,
                    backend="torch",
                    like=like,
                    max_qubits=self.circuit.num_qubits,
                    max_memory_mb=min(self.max_memory_mb, free / (2 * 2**20)),
                    batch_shape=batch_shape,
                )
            return values if backend == "torch" else values.detach().cpu().numpy()
        if backend != "numpy" or like is not None:
            raise ValidationError(
                "The selected MPS executor returns numerical readouts; "
                "use a numerical gradient bridge, or choose pauli/statevector for native autodiff."
            )
        from .batch import expectations_batch
        from .pauli import _prepare_bindings

        parameters = frozenset(self.circuit.parameters)
        _, local, shape = _prepare_bindings(
            bindings, "numpy", None, batch_shape, parameters, parameters
        )
        rows = math.prod(shape)
        get_compute_kernel().admit(
            rows * (1 + len(local) + len(self.observables)), self.max_memory_mb
        )
        if local:
            names = tuple(local)
            col_lists = [np.broadcast_to(local[name], shape).reshape(-1).tolist() for name in names]
            row_bindings = [
                dict(zip(names, vals, strict=False)) for vals in zip(*col_lists, strict=False)
            ]
        else:
            row_bindings = [{} for _ in range(rows)]
        values = expectations_batch(
            self.circuit,
            self.observables,
            row_bindings,
            backend=self._runner,
            max_qubits=self.max_qubits,
            max_memory_mb=self.max_memory_mb,
            max_branches=self.max_branches,
        )
        return values.reshape(shape + (len(self.observables),))


def _build_execution_plan(
    circuit,
    observables,
    terms,
    method,
    budget,
    policy,
    max_qubits,
    max_branches,
    max_operations,
    max_work,
    max_pauli_terms,
    max_bond_dimension,
    device,
    explicit_width,
):
    from .pauli import PauliPlan
    from .planning import plan_density

    candidates, selected, pauli, runner, mps_profile = [], None, None, None, None
    components = None
    light_cone = None
    tensor = None
    stabilizer_values = None
    deferred_stabilizer = False
    profile = None

    if explicit_width:
        candidates.append(
            ExecutionCandidate(method, False, "Source exceeds the explicit max_qubits limit.")
        )
    else:
        profile = analyze_circuit(circuit)
        has_effects = profile.has_effects
        if device == "GPU" and (method not in {"auto", "statevector"} or has_effects):
            candidates.append(
                ExecutionCandidate(
                    method, False, "GPU planning requires a unitary statevector route."
                )
            )
        elif has_effects and method in {"statevector", "tensor-network", "light-cone"}:
            candidates.append(
                ExecutionCandidate(method, False, f"{method} requires a unitary circuit.")
            )
        else:
            if device == "GPU":
                method = "statevector"
            width = profile.num_qubits
            unitary = not has_effects
            budget_bytes = budget * 2**20
            sparse = any(
                isinstance(ob, (SparsePauliString, SparseHamiltonian)) for ob in observables
            )
            if method == "light-cone" or (method == "auto" and unitary and sparse):
                from .execution import ExpectationPlan

                try:
                    limit = min(
                        max_work, get_compute_kernel()._prepare_budget(budget).max_bytes // 256
                    )
                    if limit < 2:
                        raise ResourceError("Light-cone bookkeeping exceeds the budget.")
                    light_cone = ExpectationPlan(
                        circuit,
                        observables,
                        max_planning_work=max_work,
                        max_groups=limit,
                        max_nodes=limit,
                        max_work=max_work,
                        max_terms=max_pauli_terms,
                        max_operations=max_operations,
                        max_memory_mb=budget,
                    )
                    selected = "light-cone"
                    candidates.append(
                        ExecutionCandidate(
                            selected,
                            True,
                            "Local causal cones fit the work and memory budgets.",
                            light_cone.working_bytes_per_row,
                        )
                    )
                except (ConversionError, ResourceError) as error:
                    candidates.append(ExecutionCandidate("light-cone", False, str(error)))

            # Keep sparse terms for executors which can project them before
            # allocating site arrays. Never expand a register beyond the budget.
            keep_sparse = sparse and (
                method in {"mps", "components", "light-cone"}
                or method == "auto"
                and (
                    not unitary
                    or 256 * width > budget_bytes
                    or terms * (width + 1) > max_work
                    or terms * (3 * width + 256) > budget_bytes
                )
            )
            if selected is None and not keep_sparse:
                observables = _dense_readouts(observables, width, budget)

            if selected is None and not keep_sparse and method in {"auto", "stabilizer"}:
                workspace = _stabilizer_workspace(width, terms)
                work = terms * width + profile.num_operations * ((terms + 63) // 64)
                eligible = (
                    unitary
                    and profile.is_clifford
                    and workspace <= budget_bytes
                    and work <= max_work
                )
                candidates.append(
                    ExecutionCandidate(
                        "stabilizer",
                        eligible,
                        "Bit-packed exact Clifford readouts fit the work and memory budget."
                        if eligible
                        else (
                            "Requires named Clifford gates and sufficient work and memory budgets."
                        ),
                        workspace,
                    )
                )
                if eligible:
                    if method == "stabilizer" or width >= 64 or len(observables) >= 16:
                        selected = "stabilizer"
                    else:
                        # Keep reusable symbolic plans for small queries.
                        deferred_stabilizer = True

            if selected is None and not keep_sparse and method in {"auto", "pauli"}:
                try:
                    if not unitary:
                        raise ResourceError("Pauli propagation requires a unitary circuit.")
                    numerator, denominator = budget.as_integer_ratio()
                    available_bytes = (numerator << 20) // denominator
                    nodes = min(max_work, 100_000, available_bytes // 1024)
                    term_limit = min(
                        max_pauli_terms,
                        available_bytes // (2 * (512 + 2 * ((width + 7) // 8))),
                    )
                    if nodes < 2 or term_limit < 1:
                        raise ResourceError("Pauli graph/frontier bookkeeping exceeds the budget.")
                    pauli = PauliPlan(
                        circuit,
                        observables,
                        max_terms=term_limit,
                        max_nodes=nodes,
                        max_work=max_work,
                        max_operations=max_operations,
                        max_memory_mb=budget,
                    )
                    selected = "pauli"
                    candidates.append(
                        ExecutionCandidate(
                            "pauli",
                            True,
                            "Bounded exact symbolic Pauli propagation completed.",
                            pauli.working_bytes,
                        )
                    )
                except (ConversionError, ResourceError) as error:
                    candidates.append(ExecutionCandidate("pauli", False, str(error)))

            if selected is None and deferred_stabilizer:
                selected = "stabilizer"

            if selected is None and method in {"auto", "mps"}:
                if unitary and keep_sparse:
                    mps_profile, reason = _sparse_mps_layout(
                        circuit, observables, budget, max_bond_dimension, max_work
                    )
                elif not unitary or 256 * width > budget_bytes:
                    mps_profile, reason = (
                        None,
                        "MPS requires a unitary circuit and sufficient site workspace.",
                    )
                elif width > max_work or profile.num_operations > max_work:
                    mps_profile, reason = (
                        None,
                        "MPS site or operation bookkeeping exceeds max_work.",
                    )
                elif profile.max_arity <= 1:
                    peak = width * 288 + 1280
                    mps_profile = {
                        "max_bond": 1,
                        "max_log2_bond": 0,
                        "workspace_bytes": peak,
                        "analysis_complete": True,
                        "routing_swaps": 0,
                        "svd_work": 0,
                        "split_work": 0,
                        "splits": 0,
                        "truncation": "none_full_bond_retained",
                    }
                    reason = "Routed MPS tensor shapes and workspace admitted."
                else:
                    from ._mps import _layout

                    mps_profile, reason = _layout(
                        circuit, max_bond_dimension, max_work, multisite=True
                    )

                eligible = bool(
                    mps_profile
                    and mps_profile["analysis_complete"]
                    and mps_profile["max_bond"] <= max_bond_dimension
                    and mps_profile["workspace_bytes"] <= budget_bytes
                )
                candidates.append(
                    ExecutionCandidate(
                        "mps",
                        eligible,
                        reason
                        if eligible or mps_profile is None
                        else "Exact MPS bond/workspace bound exceeds policy.",
                        None if mps_profile is None else mps_profile["workspace_bytes"],
                    )
                )
                if eligible:
                    selected = "mps"

            if selected is None and method in {"auto", "components"}:
                if method == "auto" and unitary and profile.is_single_connected_component:
                    candidates.append(
                        ExecutionCandidate(
                            "components",
                            False,
                            "No smaller dependency factor; prefer the unfactored executor.",
                            None,
                        )
                    )
                else:
                    from .components import ComponentPlan

                    try:
                        components = ComponentPlan(
                            circuit,
                            observables,
                            max_qubits=max_qubits,
                            max_memory_mb=budget,
                            max_branches=max_branches,
                            max_work=max_work,
                            max_operations=max_operations,
                        )
                        useful = (
                            len(components.components) != 1
                            or len(components.components[0][0]) < width
                        )
                        eligible = method == "components" or useful
                        candidates.append(
                            ExecutionCandidate(
                                "components",
                                eligible,
                                "Independent quantum/classical factors fit the memory budget."
                                if eligible
                                else (
                                    "No smaller dependency factor; prefer the unfactored executor."
                                ),
                                components.working_bytes,
                            )
                        )
                        if eligible:
                            selected = "components"
                    except ResourceError as error:
                        candidates.append(ExecutionCandidate("components", False, str(error)))

            if (
                selected is None
                and not keep_sparse
                and method in {"auto", "tensor-network"}
                and unitary
            ):
                from ..compute._contraction import TensorNetworkPlan

                try:
                    tensor = TensorNetworkPlan(
                        circuit,
                        observables,
                        max_memory_mb=budget,
                        max_work=max_work,
                        max_operations=max_operations,
                    )
                    dense_size = _dense_bytes(width)
                    preferred = (
                        method == "tensor-network"
                        or dense_size is None
                        or tensor.working_bytes < dense_size
                    )
                    if preferred:
                        selected = "tensor-network"
                    candidates.append(
                        ExecutionCandidate(
                            "tensor-network",
                            preferred,
                            "An exact contraction path fits the slicing and memory budgets."
                            if preferred
                            else "A path fits, but the dense working model is smaller.",
                            tensor.working_bytes,
                        )
                    )
                except ResourceError as error:
                    candidates.append(ExecutionCandidate("tensor-network", False, str(error)))

            if selected is None and method in {"auto", "statevector", "density"}:
                density = not unitary or method == "density"
                chosen = "density" if density else "statevector"
                fits = _fits((2 if density else 1) * width + 6, budget)
                working_bytes = _dense_bytes(width, density)
                reason = (
                    "Four-buffer dense working model fits the memory budget."
                    if fits
                    else "Four-buffer dense working model exceeds the memory budget."
                )
                if fits and density and not profile.has_runtime_control:
                    try:
                        records = plan_density(circuit, max_branches=max_branches)
                        from .density import _resource_check

                        if working_bytes is not None:
                            working_bytes *= records.peak_branches
                        _resource_check(circuit, max_qubits, budget, branches=records.peak_branches)
                    except (ResourceError, ConversionError) as error:
                        fits, reason = False, str(error)
                candidates.append(
                    ExecutionCandidate(
                        chosen,
                        fits,
                        reason,
                        working_bytes,
                    )
                )
                if fits:
                    selected = chosen
                if not density and device in {"GPU", "auto"}:
                    from ..runtime.backends import get_backend
                    from ._cuda import _backend_state_itemsize

                    cuda = get_backend("gpu")
                    device_name = getattr(cuda, "device", None)
                    available, free = (
                        _gpu_status() if device_name is None else _gpu_status(device_name)
                    )
                    needed = _dense_bytes(width, itemsize=_backend_state_itemsize(cuda))
                    gpu_ok = (
                        available and needed is not None and needed <= min(free // 2, budget_bytes)
                    )
                    candidates.append(
                        ExecutionCandidate(
                            "statevector-gpu",
                            gpu_ok,
                            "CUDA state buffers fit the requested and device budgets."
                            if gpu_ok
                            else "CUDA unavailable or insufficient free device memory.",
                            needed,
                        )
                    )
                    if gpu_ok:
                        selected = "statevector-gpu"
                    elif device == "GPU":
                        selected = None

            if selected == "stabilizer":
                from ._stabilizer import readouts

                stabilizer_values = readouts(circuit, observables)
            elif selected == "mps":
                runner = _get_mps_runner(max_bond_dimension, max_operations, max_work)

    return AdaptivePlan(
        circuit,
        observables,
        selected,
        budget,
        policy,
        max_qubits,
        max_branches,
        tuple(candidates),
        mps_profile,
        pauli,
        runner,
        device,
        components,
        tensor,
        stabilizer_values,
        profile,
        light_cone,
    )


def plan_execution(
    circuit,
    observables,
    *,
    method="auto",
    max_memory_mb=None,
    max_qubits=None,
    max_branches=None,
    max_operations=None,
    max_work=1_000_000,
    max_pauli_terms=4096,
    max_bond_dimension=None,
    device="CPU",
):
    """Plan before allocating quantum states; selection is inspectable and bounded.

    Automatic memory uses one quarter of observed host/container availability.
    No fixed source-width ceiling applies unless requested.
    MPS admission derives the bond budget from workspace unless a stricter
    limit is supplied. It uses structural upper bounds and disables truncation. It can
    reject circuits whose actual bond ranks would be lower. Selection never
    retries an execution failure with an unbudgeted algorithm.
    """
    if (
        not isinstance(method, str)
        or method not in _ALLOWED_METHODS
        or not isinstance(device, str)
        or device not in _ALLOWED_DEVICES
    ):
        raise ValidationError("Unknown execution method or device (CPU, GPU, auto).")
    _require_circuit(circuit)
    max_operations = resolve_operation_limit(max_operations)
    integer(max_work, "max_work", 1)
    integer(max_pauli_terms, "max_pauli_terms", 1)
    if max_bond_dimension is not None:
        max_bond_dimension = integer(max_bond_dimension, "max_bond_dimension", 1)
    if max_branches is not None:
        integer(max_branches, "max_branches", 1)
    if max_qubits is not None:
        integer(max_qubits, "max_qubits", 1)

    explicit_width = max_qubits is not None and circuit.num_qubits > max_qubits
    budget, policy = (
        (0.0, "not_queried_after_explicit_width_rejection")
        if explicit_width and max_memory_mb is None
        else _budget(max_memory_mb)
    )
    if budget:
        budget = memory_budget(budget)
        max_branches = resolve_branch_limit(max_branches, budget)
    elif max_branches is None:
        max_branches = 1  # Explicit width rejection; no branch execution occurs.
    # Match MPSBackend's workspace-derived bond admission, including when
    # the caller requests a stricter rank. An explicit width rejection needs
    # no memory query and does not execute.
    budget_bytes = get_compute_kernel()._prepare_budget(budget).max_bytes if budget else 0
    budget_rank = max(1, math.isqrt(budget_bytes // 256))
    max_bond_dimension = (
        budget_rank if max_bond_dimension is None else min(budget_rank, max_bond_dimension)
    )

    # Fast-path O(1) cache probe for already-normalized observable tuples.
    if device == "CPU" and not explicit_width and type(observables) is tuple:
        fast_key = (
            circuit,
            observables,
            method,
            budget,
            policy,
            max_qubits,
            max_branches,
            max_operations,
            max_work,
            max_pauli_terms,
            max_bond_dimension,
        )
        from ..compute._cache import _cache_key

        try:
            lookup = _cache_key(fast_key)
        except TypeError:
            lookup = None
        if lookup is not None:
            with _PLAN_CACHE.lock:
                hit = _PLAN_CACHE.values.get(lookup)
                if hit is not None:
                    _PLAN_CACHE.hits += 1
                    _PLAN_CACHE.values.move_to_end(lookup)
                    return hit[0]

    if explicit_width:
        _check_circuit_limits(circuit, max_operations=max_operations)
    else:
        profile = analyze_circuit(circuit)
        if profile.has_classical_control or profile.num_operations > max_operations:
            _check_circuit_limits(circuit, max_operations=max_operations)

    from .batch import _observables

    observables = _observables(observables, [circuit], allow_sparse=True)
    terms = sum(len(_pauli_terms(observable)) for observable in observables)
    if not explicit_width:
        if method in {"auto", "light-cone", "components", "mps"}:
            readout_work = terms + sum(
                len(t.sites) if isinstance(t, SparsePauliString) else len(t.paulis)
                for observable in observables
                for t in _pauli_terms(observable)
            )
        else:
            readout_work = terms * (1 + circuit.num_qubits)
        if readout_work > max_work:
            raise ResourceError("Readout descriptions exceed max_work.")

    if device == "CPU" and not explicit_width:
        cache_key = (
            circuit,
            observables,
            method,
            budget,
            policy,
            max_qubits,
            max_branches,
            max_operations,
            max_work,
            max_pauli_terms,
            max_bond_dimension,
        )
        return _PLAN_CACHE.get(
            cache_key,
            lambda: _build_execution_plan(
                circuit,
                observables,
                terms,
                method,
                budget,
                policy,
                max_qubits,
                max_branches,
                max_operations,
                max_work,
                max_pauli_terms,
                max_bond_dimension,
                device,
                explicit_width,
            ),
        )

    return _build_execution_plan(
        circuit,
        observables,
        terms,
        method,
        budget,
        policy,
        max_qubits,
        max_branches,
        max_operations,
        max_work,
        max_pauli_terms,
        max_bond_dimension,
        device,
        explicit_width,
    )


def _plan_fits_budget(plan, budget_mb, bindings, observations):
    """A compiled topology can survive shifts in available memory.

    Runtime chunks still use the current budget. A lowered ceiling must admit
    the selected representation's fixed working set, not its original budget.
    """
    if plan.max_memory_mb == budget_mb:
        return True
    if not plan.supported:
        return False
    if budget_mb >= plan.max_memory_mb:
        return True
    candidate = next(
        (c for c in plan.candidates if c.eligible and c.method == plan.selected_method), None
    )
    if candidate is None or candidate.working_bytes is None:
        return False
    required = candidate.working_bytes + 8 * len(bindings) + 64 * observations
    if plan.selected_method == "pauli":
        required = max(required, 128 * len(plan._pauli._nodes))
    return required <= budget_mb * 2**20


@dataclass(frozen=True)
class AdaptiveBackend:
    """Numeric adaptive readouts through backend='auto'; no hidden approximation."""

    name: str = "auto"
    capabilities: BackendCapabilities = BackendCapabilities(
        native_expectations=True,
        sparse_observables=True,
        native_sampling=True,
        density_matrix=True,
        channels=True,
        reset=True,
        classical_control=True,
        runtime_loops=True,
        runtime_index_checks=True,
        mid_circuit_measurements=True,
        measurement_expectations=True,
        deterministic_expectations=True,
        exact_expectations=True,
    )
    _cache: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        from ..interop._parameter_batches import CircuitCache

        object.__setattr__(self, "_cache", CircuitCache(64))

    def expectations_batch(self, circuits, observables, *, options):
        from ..interop._parameter_batches import parameter_batches
        from ..runtime.backends import _LocalBackend, get_backend

        budget_mb = memory_budget(options.max_memory_mb)
        options = replace(options, max_memory_mb=budget_mb)
        budget_bytes = int(budget_mb * (2**20))
        obs_tuple = tuple(observables)
        n_obs = len(obs_tuple)
        output = np.empty((len(circuits), n_obs))
        numpy_dev = get_backend("numpy")
        can_dense_fast = (
            type(numpy_dev) is _LocalBackend and numpy_dev.capabilities.gates == UNITARY_GATES
        )
        for rows, prototype, bindings in parameter_batches(circuits, budget_mb):
            # A unitary topology is independent of classical capacity.
            # Do not invalidate its cache when automatic memory changes.
            branch_key = options.max_branches if prototype.has_effects else None
            key = (prototype, obs_tuple, options.max_qubits, branch_key)

            def compile_plan(prototype=prototype):
                return plan_execution(
                    prototype,
                    obs_tuple,
                    max_memory_mb=budget_mb,
                    max_qubits=options.max_qubits,
                    max_branches=options.max_branches,
                )

            plan = self._cache.get(key, compile_plan)
            if not _plan_fits_budget(plan, budget_mb, bindings, n_obs):
                # Preserve the original topology for later calls, but never
                # bypass admission when another workspace is required.
                plan = self._cache.get((*key, budget_mb), compile_plan)
            plan.raise_for_errors()
            effective_budget = min(budget_mb, plan.max_memory_mb)
            effective_bytes = int(effective_budget * 2**20)
            n_rows = len(rows)
            is_contiguous = n_rows > 0 and (rows[-1] - rows[0] + 1 == n_rows)
            row_offset = rows[0] if is_contiguous else 0
            profile = plan._profile if plan._profile is not None else analyze_circuit(prototype)
            sel = plan.selected_method

            if (
                can_dense_fast
                and sel in {"statevector", "mps"}
                and not profile.has_effects
                and profile.num_qubits <= 22
                and (options.max_qubits is None or profile.num_qubits <= options.max_qubits)
                and profile.all_unitary_gates
            ):
                row_bytes = 64 * (1 << profile.num_qubits) + 8 * len(bindings) + 64 * n_obs
                if row_bytes <= budget_bytes:
                    from .dense import _expectations_from_state, statevector

                    ops = _get_numpy_tensor_ops()
                    chunk = max(1, min(128, budget_bytes // (2 * row_bytes)))
                    if chunk >= n_rows:
                        states = statevector(
                            prototype,
                            bindings,
                            backend="numpy",
                            batch_shape=(n_rows,),
                            max_qubits=options.max_qubits,
                            max_memory_mb=budget_mb,
                        )
                        res = _expectations_from_state(states, observables, profile.num_qubits, ops)
                        if is_contiguous:
                            output[row_offset : row_offset + n_rows] = res
                        else:
                            output[list(rows)] = res
                    else:
                        for start in range(0, n_rows, chunk):
                            end = min(start + chunk, n_rows)
                            parameters = {k: v[start:end] for k, v in bindings.items()}
                            states = statevector(
                                prototype,
                                parameters,
                                backend="numpy",
                                batch_shape=(end - start,),
                                max_qubits=options.max_qubits,
                                max_memory_mb=budget_mb,
                            )
                            res = _expectations_from_state(
                                states, observables, profile.num_qubits, ops
                            )
                            if is_contiguous:
                                output[row_offset + start : row_offset + end] = res
                            else:
                                output[list(rows[start:end])] = res
                    continue

            if sel == "stabilizer":
                if is_contiguous:
                    output[row_offset : row_offset + n_rows] = plan._stabilizer_values
                else:
                    output[list(rows)] = plan._stabilizer_values
            elif sel in {
                "pauli",
                "light-cone",
                "components",
                "density",
                "statevector",
                "tensor-network",
            }:
                # Bound each chunk by the representation's per-row admission
                # model; avoid retaining a full trajectory's quantum states.
                if sel == "pauli":
                    representation = plan._pauli
                elif sel == "light-cone":
                    representation = plan._light_cone
                elif sel == "tensor-network":
                    representation = plan._tensor
                elif sel == "components":
                    representation = plan._components
                else:
                    representation = None

                if representation is not None:
                    per_row = getattr(representation, "working_bytes_per_row", None)
                    if per_row is None:
                        per_row = getattr(representation, "working_bytes", None)
                    if per_row is None:
                        per_row = 8 * (len(representation._nodes) + 8)
                else:
                    per_row = next(
                        c.working_bytes for c in plan.candidates if c.method == sel and c.eligible
                    )
                chunk = 1
                if per_row is not None:
                    per_row += 8 * len(bindings) + 64 * n_obs
                    if not profile.has_runtime_control:
                        chunk = max(1, effective_bytes // (2 * per_row))
                # Direct executors execute with the current budget. Embedded
                # static plans keep their compiled bounds; chunking is limited
                # by both the live and compiled budgets.
                eval_fn = (
                    representation.evaluate
                    if representation is not None
                    else replace(plan, max_memory_mb=effective_budget).evaluate
                )
                if chunk >= n_rows:
                    result = eval_fn(bindings, batch_shape=(n_rows,))
                    if is_contiguous:
                        output[row_offset : row_offset + n_rows] = result
                    else:
                        output[list(rows)] = result
                else:
                    for start in range(0, n_rows, chunk):
                        end = min(start + chunk, n_rows)
                        parameters = {k: v[start:end] for k, v in bindings.items()}
                        result = eval_fn(parameters, batch_shape=(end - start,))
                        if is_contiguous:
                            output[row_offset + start : row_offset + end] = result
                        else:
                            output[list(rows[start:end])] = result
            else:
                # The MPS provider owns its numeric batching contract.
                from .batch import expectations_batch

                res = expectations_batch(
                    [circuits[i] for i in rows],
                    plan.observables,
                    backend=plan._runner,
                    **options.__dict__,
                )
                if is_contiguous:
                    output[row_offset : row_offset + n_rows] = res
                else:
                    output[list(rows)] = res
        return output

    def run(self, circuit, *, options):
        from .dense import statevector

        # A full-state request necessarily has exponential output size. It
        # cannot inherit the capacity of a structured readout representation.
        return statevector(
            circuit,
            backend="numpy",
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
        )

    def run_density(self, circuit, *, options):
        from .density import density_matrix

        return density_matrix(
            circuit,
            backend="numpy",
            max_qubits=options.max_qubits,
            max_memory_mb=options.max_memory_mb,
            max_branches=options.max_branches,
        )

    def sample_batch(self, circuits, shots, *, options):
        from .dense import sample

        return [
            sample(
                c,
                shots,
                backend="numpy",
                max_qubits=options.max_qubits,
                max_memory_mb=options.max_memory_mb,
                max_branches=options.max_branches,
                seed=None if options.seed is None else options.seed + i,
            )
            for i, c in enumerate(circuits)
        ]
