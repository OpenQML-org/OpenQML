"""Workload-level time, price, circuit resource, and statistical-error admission.

Profiles are supplied by the resource owner, or by a read-only quote callback.
They describe a compiled workload, not advertised hardware peak throughput.
Predictions and observed wall times are deliberately separate.
"""

import hashlib
import math
import time
from bisect import bisect_right
from collections import Counter, OrderedDict, deque
from dataclasses import asdict, dataclass
from threading import RLock

from ..errors import ResourceError, ValidationError
from ..ir.core import Circuit, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _pauli_sites,
    _pauli_terms,
)
from ..ir.parameters import real

_IMMUTABLE_OBSERVABLE_TYPES = (
    PauliString,
    Hamiltonian,
    SparsePauliString,
    SparseHamiltonian,
)

_OBSERVABLE_CACHE_MAXSIZE = 256
_RESOURCE_CACHE_MAXSIZE = 256
_SPARSE_DEPTH_THRESHOLD = 4096

_T_GATES = frozenset({"t", "tdg"})
_CLIFFORD_GATES = frozenset(
    {
        "id",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdg",
        "sx",
        "sxdg",
        "cx",
        "cy",
        "cz",
        "swap",
        "iswap",
    }
)
_NON_GATE_OPS = frozenset(
    {
        "barrier",
        "measure",
        "reset",
        "if_else",
        "while_loop",
        "break_loop",
        "continue_loop",
        "classical_set",
        "index_error",
    }
)
_STRUCTURAL_SKIP_DEPTH = frozenset(
    {
        "barrier",
        "if_else",
        "while_loop",
        "break_loop",
        "continue_loop",
        "classical_set",
        "index_error",
    }
)

_CACHE_LOCK = RLock()
# Maps tuple(id(o) for o in observables) -> [observables_tuple, norm, groups_or_none].
# Holding observables_tuple prevents id() reuse until the entry is evicted.
_OBSERVABLE_CACHE: OrderedDict = OrderedDict()
# L1 cache: (id(circuit), bond_dim, dtype_bytes) -> (circuit_ref, CircuitResourceEstimate).
_RESOURCE_ID_CACHE: OrderedDict = OrderedDict()
# L2 cache: (fingerprint, bond_dim, dtype_bytes) -> CircuitResourceEstimate.
_RESOURCE_FP_CACHE: OrderedDict = OrderedDict()


def clear_cost_caches():
    """Clear bounded observable and circuit resource caches."""
    with _CACHE_LOCK:
        _OBSERVABLE_CACHE.clear()
        _RESOURCE_ID_CACHE.clear()
        _RESOURCE_FP_CACHE.clear()


@dataclass(frozen=True)
class TrainingWorkload:
    """Forecast a sequence of dependent optimizer steps.

    batch_size is the total circuit rows per step (None uses the actual batch).
    gradient_evaluations counts shifted circuits per row, not parameter names.
    Classical optimizer/NN work is included but never submitted by this object.
    """

    batch_size: int | None = None
    steps: int = 1
    gradient_evaluations: int = 0
    native_gradient_evaluations: int | None = None
    native_devices: tuple = ("CPU", "GPU")
    submission_batch_size: int | None = None
    microbatch_size: int | None = None
    gradient_chunk_size: int | None = None
    execution_batches: tuple | None = None
    classical_seconds_per_step: float = 0
    classical_cost_per_step: float = 0
    joint_primal_gradient: bool = False

    def __post_init__(self):
        if type(self.joint_primal_gradient) is not bool:
            raise ValidationError("joint_primal_gradient must be a boolean.")
        if self.batch_size is not None:
            object.__setattr__(self, "batch_size", integer(self.batch_size, "batch_size", 1))
        object.__setattr__(self, "steps", integer(self.steps, "steps", 1))
        object.__setattr__(
            self,
            "gradient_evaluations",
            integer(self.gradient_evaluations, "gradient_evaluations", 0),
        )
        if self.native_gradient_evaluations is not None:
            object.__setattr__(
                self,
                "native_gradient_evaluations",
                integer(self.native_gradient_evaluations, "native_gradient_evaluations", 0),
            )
        devices = tuple(self.native_devices)
        if any(device not in {"CPU", "GPU"} for device in devices):
            raise ValidationError("Native gradient devices must be CPU/GPU.")
        object.__setattr__(self, "native_devices", devices)
        if self.submission_batch_size is not None:
            object.__setattr__(
                self,
                "submission_batch_size",
                integer(self.submission_batch_size, "submission_batch_size", 1),
            )
        for name in ("microbatch_size", "gradient_chunk_size"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        if self.execution_batches is not None:
            batches = tuple(integer(v, "execution batch rows", 1) for v in self.execution_batches)
            if not batches:
                raise ValidationError(
                    "execution_batches must describe at least one nonempty batch."
                )
            if self.batch_size is not None and sum(batches) != self.batch_size:
                raise ValidationError("execution_batches must sum to batch_size.")
            object.__setattr__(self, "execution_batches", batches)
        for name in ("classical_seconds_per_step", "classical_cost_per_step"):
            value = real(getattr(self, name))
            if value < 0:
                raise ValidationError(f"{name} must be nonnegative.")
            object.__setattr__(self, name, value)

    @classmethod
    def parameter_shift(cls, circuit, observables, *, parameters=None, **kwargs):
        from ..autodiff.gradients import ShiftPlan

        # Explicit local planning does not dispatch a primal or cloud request.
        plan = ShiftPlan(circuit, observables, parameters=parameters, backend="numpy")
        return cls(gradient_evaluations=plan.shift_evaluations, **kwargs)


@dataclass(frozen=True)
class SchedulingPolicy:
    """Hard constraints plus an augmented Chebyshev preference on the Pareto set.

    All prices must use the same caller-selected currency. RMSE is a readout
    forecast, not a bound on final training quality or a noise certificate.
    """

    max_cost: float | None = None
    max_seconds: float | None = None
    max_rmse: float | None = None
    time_weight: float = 1
    cost_weight: float = 0
    error_weight: float = 0
    risk_sigma: float = 2
    require_profiles: bool = False
    currency: str = "USD"

    def __post_init__(self):
        for name in ("max_cost", "max_seconds", "max_rmse"):
            value = getattr(self, name)
            if value is not None:
                value = real(value)
                if value < 0:
                    raise ValidationError(f"{name} must be nonnegative.")
                object.__setattr__(self, name, value)
        for name in ("time_weight", "cost_weight", "error_weight", "risk_sigma"):
            value = real(getattr(self, name))
            if value < 0:
                raise ValidationError(f"{name} must be nonnegative.")
            object.__setattr__(self, name, value)
        if not self.time_weight + self.cost_weight + self.error_weight:
            raise ValidationError("At least one scheduling weight must be positive.")
        if type(self.require_profiles) is not bool:
            raise ValidationError("require_profiles must be a boolean.")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValidationError("currency must be a nonempty label.")


@dataclass(frozen=True)
class ExecutionProfile:
    """A quote for this circuit family, ISA, readouts and provider configuration.

    Queue/latency apply per job wave. Circuit and shot times apply per row;
    shot prices apply to each physical shot, including mitigation overhead.
    noise_bias/variance describe a normalized readout; coefficient norms scale
    them. A callback can supply tighter compiled, layout-aware values.
    """

    circuit_seconds: float
    queue_seconds: float | None = None
    latency_seconds: float = 0
    shot_seconds: float = 0
    cost_per_second: float | None = None
    cost_per_job: float = 0
    cost_per_circuit: float = 0
    cost_per_shot: float = 0
    noise_bias: float | None = None
    variance: float = 1
    shots: int = 1024
    min_shots: int = 1
    max_shots: int = 1_000_000
    max_batch_size: int = 64
    concurrency: int = 1
    measurement_groups: int | None = None
    mitigation_overhead: float = 1
    relative_uncertainty: float = 0.25
    observed_at: float | None = None
    valid_for_seconds: float = 300
    source: str = "declared"
    currency: str = "USD"

    def __post_init__(self):
        for name in (
            "circuit_seconds",
            "queue_seconds",
            "latency_seconds",
            "shot_seconds",
            "cost_per_second",
            "cost_per_job",
            "cost_per_circuit",
            "cost_per_shot",
            "noise_bias",
            "variance",
            "relative_uncertainty",
            "valid_for_seconds",
        ):
            value = getattr(self, name)
            if value is None and name in {"queue_seconds", "cost_per_second", "noise_bias"}:
                continue
            if real(value) < 0:
                raise ValidationError(f"{name} must be nonnegative.")
            object.__setattr__(self, name, real(value))
        if real(self.mitigation_overhead) < 1:
            raise ValidationError("mitigation_overhead must be at least one.")
        object.__setattr__(self, "mitigation_overhead", real(self.mitigation_overhead))
        for name in (
            "shots",
            "min_shots",
            "max_shots",
            "max_batch_size",
            "concurrency",
        ):
            object.__setattr__(self, name, integer(getattr(self, name), name, 1))
        if self.measurement_groups is not None:
            object.__setattr__(
                self,
                "measurement_groups",
                integer(self.measurement_groups, "measurement_groups", 1),
            )
        if not self.min_shots <= self.shots <= self.max_shots:
            raise ValidationError("Profile shots must lie within min_shots/max_shots.")
        if self.observed_at is not None:
            value = real(self.observed_at)
            if value < 0:
                raise ValidationError("observed_at must be a nonnegative Unix timestamp.")
            object.__setattr__(self, "observed_at", value)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValidationError("A profile source is required.")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValidationError("A currency label is required.")

    def check_fresh(self, now=None):
        current = time.time() if now is None else real(now)
        if self.observed_at is not None:
            age = current - self.observed_at
            if age < -1 or age > self.valid_for_seconds:
                raise ResourceError("Execution profile is stale or has a future timestamp.")


@dataclass(frozen=True)
class SchedulingRequest:
    circuits: tuple
    observables: tuple
    task: str
    options: object
    workload: TrainingWorkload
    shots: int | None = None

    def __post_init__(self):
        if self.shots is not None:
            object.__setattr__(self, "shots", integer(self.shots, "shots", 1))


@dataclass(frozen=True)
class ExecutionCost:
    seconds: float
    upper_seconds: float
    cost: float
    upper_cost: float
    estimated_rmse: float
    shots: int
    physical_shots: int
    circuit_evaluations: int
    provider_jobs: int
    source: str
    observations: int = 0
    pricing_known: bool = True
    queue_known: bool = True
    noise_known: bool = True

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class MemoryFlopEstimate:
    """Overflow-safe memory and FLOP estimates across simulation representations.

    Exponential statevector and density-matrix costs are reported in log2 units
    so arbitrary qubit counts never overflow float precision or allocate giant
    powers of two. Polynomial MPS and stabilizer estimates use exact integers.
    """

    num_qubits: int
    bond_dim: int
    dtype_bytes: int
    statevector_log2_bytes: float
    density_matrix_log2_bytes: float
    mps_bytes: int
    stabilizer_bytes: int
    statevector_log2_flops: float
    density_matrix_log2_flops: float
    mps_flops: int
    stabilizer_flops: int

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class CircuitResourceEstimate:
    """Immutable single-pass circuit resource and simulation cost report."""

    num_qubits: int
    active_qubits: int
    total_ops: int
    gate_count: int
    single_qubit_gates: int
    two_qubit_gates: int
    multi_qubit_gates: int
    t_count: int
    clifford_count: int
    non_clifford_count: int
    measurement_count: int
    reset_count: int
    depth: int
    two_qubit_depth: int
    t_depth: int
    statevector_log2_bytes: float
    density_matrix_log2_bytes: float
    mps_bytes: int
    stabilizer_bytes: int
    statevector_log2_flops: float
    density_matrix_log2_flops: float
    mps_flops: int
    stabilizer_flops: int
    fingerprint: str

    def to_dict(self):
        return asdict(self)


def estimate_memory_flops(
    num_qubits,
    *,
    single_qubit_gates=0,
    two_qubit_gates=0,
    multi_qubit_gates=0,
    bond_dim=64,
    dtype_bytes=16,
):
    """Estimate memory and FLOP requirements without 2**n overflow.

    Works for arbitrary qubit counts (including n >= 10,000) using exact log2
    arithmetic for exponential representations and exact integer arithmetic for
    MPS and bit-packed stabilizer representations.
    """
    n = integer(num_qubits, "num_qubits", 0)
    g1 = integer(single_qubit_gates, "single_qubit_gates", 0)
    g2 = integer(two_qubit_gates, "two_qubit_gates", 0)
    gm = integer(multi_qubit_gates, "multi_qubit_gates", 0)
    chi = integer(bond_dim, "bond_dim", 1)
    itemsize = integer(dtype_bytes, "dtype_bytes", 1)

    log2_itemsize = math.log2(itemsize)
    sv_log2_bytes = float(n) + log2_itemsize
    dm_log2_bytes = float(2 * n) + log2_itemsize

    weighted_gates = 8 * g1 + 16 * g2 + 32 * gm
    if weighted_gates == 0:
        sv_log2_flops = 0.0
        dm_log2_flops = 0.0
    else:
        log2_wg = math.log2(weighted_gates)
        sv_log2_flops = float(n) + log2_wg
        dm_log2_flops = float(2 * n) + 1.0 + log2_wg

    mps_bytes = n * 2 * chi * chi * itemsize
    mps_flops = 8 * g1 * chi * chi + (16 * g2 + 32 * gm) * chi * chi * chi

    # Bit-packed stabilizer tableau: 2n rows of (2n + 1) bits aligned to 64-bit words.
    words_per_row = ((2 * n + 1) + 63) // 64 if n > 0 else 0
    stabilizer_bytes = 2 * n * words_per_row * 8
    stabilizer_flops = (g1 + 2 * g2 + 4 * gm) * max(1, n)

    return MemoryFlopEstimate(
        num_qubits=n,
        bond_dim=chi,
        dtype_bytes=itemsize,
        statevector_log2_bytes=sv_log2_bytes,
        density_matrix_log2_bytes=dm_log2_bytes,
        mps_bytes=mps_bytes,
        stabilizer_bytes=stabilizer_bytes,
        statevector_log2_flops=sv_log2_flops,
        density_matrix_log2_flops=dm_log2_flops,
        mps_flops=mps_flops,
        stabilizer_flops=stabilizer_flops,
    )


def _flatten_operations(operations):
    """Expand nested control-flow blocks into a flat operation list."""
    flat = []
    seen_blocks = set()
    stack = [iter(operations)]
    while stack:
        for op in stack[-1]:
            flat.append(op)
            blocks = getattr(op, "blocks", ())
            if blocks:
                pushed = False
                for block in reversed(blocks):
                    bid = id(block)
                    if bid in seen_blocks:
                        continue
                    seen_blocks.add(bid)
                    stack.append(iter(getattr(block, "operations", block)))
                    pushed = True
                if pushed:
                    break
        else:
            stack.pop()
    return flat


def _fused_circuit_accounting(circuit):
    """Single-pass O(G) fused gate, depth, active-qubit, and fingerprint pass."""
    n = integer(circuit.num_qubits, "num_qubits", 0)
    ops = circuit.operations
    if any(getattr(op, "blocks", ()) for op in ops):
        ops = _flatten_operations(ops)
    use_sparse = n > _SPARSE_DEPTH_THRESHOLD

    total_ops = len(ops)
    gate_count = 0
    single_q = 0
    two_q = 0
    multi_q = 0
    t_count = 0
    clifford_count = 0
    non_clifford_count = 0
    measurement_count = 0
    reset_count = 0
    max_depth = 0
    max_2q_depth = 0
    max_t_depth = 0

    t_gates = _T_GATES
    clifford_gates = _CLIFFORD_GATES
    non_gate_ops = _NON_GATE_OPS
    skip_depth = _STRUCTURAL_SKIP_DEPTH

    digest = hashlib.blake2b(digest_size=16)
    digest.update(f"n={n};".encode("ascii"))
    fp_chunks = []
    fp_append = fp_chunks.append

    if use_sparse:
        depth_map = {}
        two_q_depth_map = {}
        t_depth_map = {}
        active_set = set()
        active_add = active_set.add
        depth_get = depth_map.get
        two_q_get = two_q_depth_map.get
        t_get = t_depth_map.get

        for op in ops:
            name = op.name
            qubits = op.qubits
            arity = len(qubits)

            if name == "measure":
                measurement_count += 1
            elif name == "reset":
                reset_count += 1
            elif name not in non_gate_ops:
                gate_count += 1
                if arity == 1:
                    single_q += 1
                elif arity == 2:
                    two_q += 1
                elif arity >= 3:
                    multi_q += 1
                if name in t_gates:
                    t_count += 1
                if name in clifford_gates:
                    clifford_count += 1
                else:
                    non_clifford_count += 1

            if arity == 1:
                q0 = qubits[0]
                fp_append(f"{name}:{q0}")
                if name not in skip_depth:
                    active_add(q0)
                    d = depth_get(q0, 0) + 1
                    depth_map[q0] = d
                    if d > max_depth:
                        max_depth = d
                    if name in t_gates:
                        td = t_get(q0, 0) + 1
                        t_depth_map[q0] = td
                        if td > max_t_depth:
                            max_t_depth = td
            elif arity == 2:
                q0, q1 = qubits
                fp_append(f"{name}:{q0},{q1}")
                if name not in skip_depth:
                    active_add(q0)
                    active_add(q1)
                    d0 = depth_get(q0, 0)
                    d1 = depth_get(q1, 0)
                    d = (d0 if d0 >= d1 else d1) + 1
                    depth_map[q0] = d
                    depth_map[q1] = d
                    if d > max_depth:
                        max_depth = d
                    if name not in non_gate_ops:
                        q20 = two_q_get(q0, 0)
                        q21 = two_q_get(q1, 0)
                        qd = (q20 if q20 >= q21 else q21) + 1
                        two_q_depth_map[q0] = qd
                        two_q_depth_map[q1] = qd
                        if qd > max_2q_depth:
                            max_2q_depth = qd
                        t0 = t_get(q0, 0)
                        t1 = t_get(q1, 0)
                        if t0 or t1:
                            tm = t0 if t0 >= t1 else t1
                            t_depth_map[q0] = tm
                            t_depth_map[q1] = tm
            elif arity == 0:
                fp_append(name)
            else:
                fp_append(f"{name}:{qubits}")
                if name not in skip_depth:
                    d_prev = 0
                    for q in qubits:
                        active_add(q)
                        dq = depth_get(q, 0)
                        if dq > d_prev:
                            d_prev = dq
                    d = d_prev + 1
                    for q in qubits:
                        depth_map[q] = d
                    if d > max_depth:
                        max_depth = d
                    if name not in non_gate_ops:
                        q2_prev = 0
                        t_prev = 0
                        for q in qubits:
                            q2q = two_q_get(q, 0)
                            if q2q > q2_prev:
                                q2_prev = q2q
                            tq = t_get(q, 0)
                            if tq > t_prev:
                                t_prev = tq
                        qd = q2_prev + 1
                        for q in qubits:
                            two_q_depth_map[q] = qd
                        if qd > max_2q_depth:
                            max_2q_depth = qd
                        if t_prev:
                            for q in qubits:
                                t_depth_map[q] = t_prev

            if len(fp_chunks) >= 512:
                digest.update(";".join(fp_chunks).encode("ascii"))
                fp_chunks.clear()

        active_qubits = len(active_set)
    else:
        depth_arr = [0] * n
        two_q_arr = [0] * n
        t_arr = [0] * n
        seen = bytearray(n)
        active_qubits = 0

        for op in ops:
            name = op.name
            qubits = op.qubits
            arity = len(qubits)

            if name == "measure":
                measurement_count += 1
            elif name == "reset":
                reset_count += 1
            elif name not in non_gate_ops:
                gate_count += 1
                if arity == 1:
                    single_q += 1
                elif arity == 2:
                    two_q += 1
                elif arity >= 3:
                    multi_q += 1
                if name in t_gates:
                    t_count += 1
                if name in clifford_gates:
                    clifford_count += 1
                else:
                    non_clifford_count += 1

            if arity == 1:
                q0 = qubits[0]
                fp_append(f"{name}:{q0}")
                if name not in skip_depth:
                    if not seen[q0]:
                        seen[q0] = 1
                        active_qubits += 1
                    d = depth_arr[q0] + 1
                    depth_arr[q0] = d
                    if d > max_depth:
                        max_depth = d
                    if name in t_gates:
                        td = t_arr[q0] + 1
                        t_arr[q0] = td
                        if td > max_t_depth:
                            max_t_depth = td
            elif arity == 2:
                q0, q1 = qubits
                fp_append(f"{name}:{q0},{q1}")
                if name not in skip_depth:
                    if not seen[q0]:
                        seen[q0] = 1
                        active_qubits += 1
                    if not seen[q1]:
                        seen[q1] = 1
                        active_qubits += 1
                    d0 = depth_arr[q0]
                    d1 = depth_arr[q1]
                    d = (d0 if d0 >= d1 else d1) + 1
                    depth_arr[q0] = d
                    depth_arr[q1] = d
                    if d > max_depth:
                        max_depth = d
                    if name not in non_gate_ops:
                        q20 = two_q_arr[q0]
                        q21 = two_q_arr[q1]
                        qd = (q20 if q20 >= q21 else q21) + 1
                        two_q_arr[q0] = qd
                        two_q_arr[q1] = qd
                        if qd > max_2q_depth:
                            max_2q_depth = qd
                        t0 = t_arr[q0]
                        t1 = t_arr[q1]
                        if t0 or t1:
                            tm = t0 if t0 >= t1 else t1
                            t_arr[q0] = tm
                            t_arr[q1] = tm
            elif arity == 0:
                fp_append(name)
            else:
                fp_append(f"{name}:{qubits}")
                if name not in skip_depth:
                    d_prev = 0
                    for q in qubits:
                        if not seen[q]:
                            seen[q] = 1
                            active_qubits += 1
                        dq = depth_arr[q]
                        if dq > d_prev:
                            d_prev = dq
                    d = d_prev + 1
                    for q in qubits:
                        depth_arr[q] = d
                    if d > max_depth:
                        max_depth = d
                    if name not in non_gate_ops:
                        q2_prev = 0
                        t_prev = 0
                        for q in qubits:
                            q2q = two_q_arr[q]
                            if q2q > q2_prev:
                                q2_prev = q2q
                            tq = t_arr[q]
                            if tq > t_prev:
                                t_prev = tq
                        qd = q2_prev + 1
                        for q in qubits:
                            two_q_arr[q] = qd
                        if qd > max_2q_depth:
                            max_2q_depth = qd
                        if t_prev:
                            for q in qubits:
                                t_arr[q] = t_prev

            if len(fp_chunks) >= 512:
                digest.update(";".join(fp_chunks).encode("ascii"))
                fp_chunks.clear()

    if fp_chunks:
        digest.update(";".join(fp_chunks).encode("ascii"))

    return (
        n,
        active_qubits,
        total_ops,
        gate_count,
        single_q,
        two_q,
        multi_q,
        t_count,
        clifford_count,
        non_clifford_count,
        measurement_count,
        reset_count,
        max_depth,
        max_2q_depth,
        max_t_depth,
        digest.hexdigest(),
    )


def estimate_circuit_resources(circuit, *, bond_dim=64, dtype_bytes=16):
    """Estimate gate counts, depths, memory, and FLOPs in a single O(G) pass.

    Results are cached in bounded thread-safe LRU caches keyed by circuit
    identity and structural fingerprint.
    """
    chi = integer(bond_dim, "bond_dim", 1)
    itemsize = integer(dtype_bytes, "dtype_bytes", 1)
    is_immutable = isinstance(circuit, Circuit)

    if is_immutable:
        id_key = (id(circuit), chi, itemsize)
        with _CACHE_LOCK:
            cached = _RESOURCE_ID_CACHE.get(id_key)
            if cached is not None and cached[0] is circuit:
                _RESOURCE_ID_CACHE.move_to_end(id_key)
                return cached[1]

    (
        n,
        active_qubits,
        total_ops,
        gate_count,
        single_q,
        two_q,
        multi_q,
        t_count,
        clifford_count,
        non_clifford_count,
        measurement_count,
        reset_count,
        depth,
        two_q_depth,
        t_depth,
        fingerprint,
    ) = _fused_circuit_accounting(circuit)

    fp_key = (fingerprint, chi, itemsize)
    with _CACHE_LOCK:
        cached_fp = _RESOURCE_FP_CACHE.get(fp_key)
        if cached_fp is not None:
            _RESOURCE_FP_CACHE.move_to_end(fp_key)
            if is_immutable:
                _RESOURCE_ID_CACHE[id_key] = (circuit, cached_fp)
                _RESOURCE_ID_CACHE.move_to_end(id_key)
                while len(_RESOURCE_ID_CACHE) > _RESOURCE_CACHE_MAXSIZE:
                    _RESOURCE_ID_CACHE.popitem(last=False)
            return cached_fp

    mem = estimate_memory_flops(
        n,
        single_qubit_gates=single_q,
        two_qubit_gates=two_q,
        multi_qubit_gates=multi_q,
        bond_dim=chi,
        dtype_bytes=itemsize,
    )
    report = CircuitResourceEstimate(
        num_qubits=n,
        active_qubits=active_qubits,
        total_ops=total_ops,
        gate_count=gate_count,
        single_qubit_gates=single_q,
        two_qubit_gates=two_q,
        multi_qubit_gates=multi_q,
        t_count=t_count,
        clifford_count=clifford_count,
        non_clifford_count=non_clifford_count,
        measurement_count=measurement_count,
        reset_count=reset_count,
        depth=depth,
        two_qubit_depth=two_q_depth,
        t_depth=t_depth,
        statevector_log2_bytes=mem.statevector_log2_bytes,
        density_matrix_log2_bytes=mem.density_matrix_log2_bytes,
        mps_bytes=mem.mps_bytes,
        stabilizer_bytes=mem.stabilizer_bytes,
        statevector_log2_flops=mem.statevector_log2_flops,
        density_matrix_log2_flops=mem.density_matrix_log2_flops,
        mps_flops=mem.mps_flops,
        stabilizer_flops=mem.stabilizer_flops,
        fingerprint=fingerprint,
    )

    with _CACHE_LOCK:
        _RESOURCE_FP_CACHE[fp_key] = report
        _RESOURCE_FP_CACHE.move_to_end(fp_key)
        while len(_RESOURCE_FP_CACHE) > _RESOURCE_CACHE_MAXSIZE:
            _RESOURCE_FP_CACHE.popitem(last=False)
        if is_immutable:
            _RESOURCE_ID_CACHE[id_key] = (circuit, report)
            _RESOURCE_ID_CACHE.move_to_end(id_key)
            while len(_RESOURCE_ID_CACHE) > _RESOURCE_CACHE_MAXSIZE:
                _RESOURCE_ID_CACHE.popitem(last=False)

    return report


def _is_cacheable_observables(observables):
    if type(observables) is not tuple:
        return False
    for obs in observables:
        if not isinstance(obs, _IMMUTABLE_OBSERVABLE_TYPES):
            return False
    return True


def _compute_norm(observables):
    return max((sum(abs(t.coefficient) for t in _pauli_terms(o)) for o in observables), default=1)


def _compute_qwc_groups(observables):
    """Exact first-fit qubit-wise commuting basis count via bitmask conflict sets."""
    words = set()
    add_word = words.add
    for obs in observables:
        for term in _pauli_terms(obs):
            if not term.coefficient:
                continue
            if isinstance(term, SparsePauliString):
                sites = term.sites
            elif isinstance(term, PauliString):
                paulis = term.paulis
                if paulis.count("I") == len(paulis):
                    continue
                sites = tuple((wire, p) for wire, p in enumerate(paulis) if p != "I")
            else:
                sites = _pauli_sites(term)
            if sites:
                add_word(sites)

    if not words:
        return 1

    sorted_words = sorted(words, key=lambda word: (-len(word), word))
    conflict_x = {}
    conflict_y = {}
    conflict_z = {}
    conflict_get = {"X": conflict_x.get, "Y": conflict_y.get, "Z": conflict_z.get}
    others = {
        "X": (conflict_y, conflict_z),
        "Y": (conflict_x, conflict_z),
        "Z": (conflict_x, conflict_y),
    }
    all_mask = 0
    num_bases = 0

    for sites in sorted_words:
        blocked = 0
        if all_mask:
            for wire, axis in sites:
                c = conflict_get[axis](wire, 0)
                if c:
                    blocked |= c
                    if blocked == all_mask:
                        break
        free = all_mask & ~blocked
        if free:
            bit = free & -free
        else:
            bit = 1 << num_bases
            all_mask |= bit
            num_bases += 1
        for wire, axis in sites:
            c1, c2 = others[axis]
            c1[wire] = c1.get(wire, 0) | bit
            c2[wire] = c2.get(wire, 0) | bit

    return num_bases if num_bases > 0 else 1


def _norm(observables):
    if not _is_cacheable_observables(observables):
        return _compute_norm(observables)
    key = tuple(id(o) for o in observables)
    with _CACHE_LOCK:
        entry = _OBSERVABLE_CACHE.get(key)
        if entry is not None:
            _OBSERVABLE_CACHE.move_to_end(key)
            return entry[1]
    value = _compute_norm(observables)
    with _CACHE_LOCK:
        entry = _OBSERVABLE_CACHE.get(key)
        if entry is None:
            _OBSERVABLE_CACHE[key] = [observables, value, None]
            _OBSERVABLE_CACHE.move_to_end(key)
            while len(_OBSERVABLE_CACHE) > _OBSERVABLE_CACHE_MAXSIZE:
                _OBSERVABLE_CACHE.popitem(last=False)
        else:
            _OBSERVABLE_CACHE.move_to_end(key)
    return value


def _qwc_measurement_groups(observables):
    if not _is_cacheable_observables(observables):
        return _compute_qwc_groups(observables)
    key = tuple(id(o) for o in observables)
    with _CACHE_LOCK:
        entry = _OBSERVABLE_CACHE.get(key)
        if entry is not None:
            _OBSERVABLE_CACHE.move_to_end(key)
            if entry[2] is not None:
                return entry[2]
    groups = _compute_qwc_groups(observables)
    with _CACHE_LOCK:
        entry = _OBSERVABLE_CACHE.get(key)
        if entry is not None:
            entry[2] = groups
            _OBSERVABLE_CACHE.move_to_end(key)
        else:
            norm = _compute_norm(observables)
            _OBSERVABLE_CACHE[key] = [observables, norm, groups]
            _OBSERVABLE_CACHE.move_to_end(key)
            while len(_OBSERVABLE_CACHE) > _OBSERVABLE_CACHE_MAXSIZE:
                _OBSERVABLE_CACHE.popitem(last=False)
    return groups


def estimate_cost(profile, request, policy, *, exact=False, adjustable_shots=False):
    profile.check_fresh()
    try:
        return _estimate_cost(profile, request, policy, exact, adjustable_shots)
    except OverflowError as exc:
        raise ResourceError("Execution forecast exceeds finite precision.") from exc


def _estimate_cost(profile, request, policy, exact, adjustable_shots):
    norm = _norm(request.observables)
    if profile.currency != policy.currency:
        raise ResourceError("Profile currency differs from policy currency.")
    if (policy.max_cost is not None or policy.cost_weight) and profile.cost_per_second is None:
        raise ResourceError("Cost-constrained scheduling requires explicit pricing.")
    if policy.max_rmse is not None and not exact and profile.noise_bias is None:
        raise ResourceError("Quality-constrained scheduling requires a noise estimate.")
    bias = 0 if exact else norm * (profile.noise_bias or 0)
    variance = 0 if exact else norm * norm * profile.variance
    shots = (
        0
        if exact
        else integer(profile.shots if request.shots is None else request.shots, "shots", 1)
    )
    if not exact and request.shots is None and policy.max_rmse is not None:
        slack = policy.max_rmse**2 - bias**2
        if slack <= 0 and (variance or bias > policy.max_rmse):
            raise ResourceError("Noise bias cannot meet max_rmse by adding shots.")
        ratio = variance / slack if variance else 0
        if not math.isfinite(ratio) or math.nextafter(ratio, -math.inf) > profile.max_shots:
            raise ResourceError("Required shots exceed the provider's configured shot range.")
        needed = max(profile.min_shots, math.ceil(math.nextafter(ratio, -math.inf)))
        if (
            needed < profile.max_shots
            and variance
            and math.sqrt(bias**2 + variance / needed) > (math.nextafter(policy.max_rmse, math.inf))
        ):
            needed += 1
        if adjustable_shots:
            shots = needed
        elif shots < needed:
            raise ResourceError(
                "Configured shots cannot meet max_rmse; backend cannot adjust shots."
            )
    if not exact and not profile.min_shots <= shots <= profile.max_shots:
        raise ResourceError("Required shots exceed the provider's configured shot range.")
    rmse = math.sqrt(bias**2 + (variance / shots if shots else 0))
    wall = 0
    cost = 0
    count = 0
    physical = 0
    jobs = 0
    for _, repeats, phase in _execution_phases(profile, request, exact, shots):
        wall += phase[0] * repeats
        cost += phase[1] * repeats
        count += phase[2] * repeats
        physical += phase[3] * repeats
        jobs += phase[4] * repeats
    work = request.workload
    wall += work.steps * work.classical_seconds_per_step
    cost += work.steps * work.classical_cost_per_step
    margin = 1 + policy.risk_sigma * profile.relative_uncertainty
    result = ExecutionCost(
        wall,
        wall * margin,
        cost,
        cost * margin,
        rmse,
        shots,
        physical,
        count,
        jobs,
        profile.source,
        pricing_known=profile.cost_per_second is not None,
        queue_known=profile.queue_seconds is not None,
        noise_known=exact or profile.noise_bias is not None,
    )
    if not all(
        math.isfinite(value)
        for value in (wall, cost, rmse, result.upper_seconds, result.upper_cost)
    ):
        raise ResourceError("Execution forecast exceeds finite precision.")
    return result


def _execution_phases(profile, request, exact, shots):
    work = request.workload
    rows = max(len(request.circuits), work.batch_size or 0)
    groups = 1
    if not exact and request.task == "expectations":
        groups = profile.measurement_groups
        if groups is None:
            groups = _qwc_measurement_groups(request.observables)

    mitigation = profile.mitigation_overhead
    batch_size = profile.max_batch_size
    concurrency = profile.concurrency
    per_circuit_time = profile.circuit_seconds + shots * profile.shot_seconds * mitigation
    wave_overhead = (profile.queue_seconds or 0) + profile.latency_seconds
    cost_per_job = profile.cost_per_job
    cost_per_circuit = profile.cost_per_circuit
    cost_per_shot = profile.cost_per_shot
    cost_per_second = profile.cost_per_second or 0

    def provider_phase(count):
        evals = count * groups
        physical = math.ceil(evals * shots * mitigation)
        # All optimizer steps are sequential. Only jobs within a phase may
        # overlap, and a partial final wave cannot borrow future step work.
        jobs = (count + batch_size - 1) // batch_size
        full, tail = divmod(count, batch_size)
        load = ((full + concurrency - 1) // concurrency) * batch_size
        if tail and full % concurrency == 0:
            load += tail
        waves = (jobs + concurrency - 1) // concurrency
        active = load * groups * per_circuit_time
        wall = waves * wave_overhead + active
        # Billing may charge total device seconds even when jobs overlap.
        device_seconds = evals * per_circuit_time
        cost = (
            jobs * cost_per_job
            + evals * cost_per_circuit
            + physical * cost_per_shot
            + device_seconds * cost_per_second
        )
        return wall, cost, evals, physical, jobs

    gradient_count = (
        work.native_gradient_evaluations
        if exact and work.native_gradient_evaluations is not None
        else work.gradient_evaluations
    )
    if work.execution_batches is not None:
        segments = tuple(Counter(work.execution_batches).items())
    elif work.microbatch_size is None:
        segments = ((rows, 1),)
    else:
        full, tail = divmod(rows, work.microbatch_size)
        segments = ((work.microbatch_size, full), (tail, int(tail != 0)))
    batches = Counter()
    steps = work.steps
    sub_batch = work.submission_batch_size
    grad_chunk = work.gradient_chunk_size
    for size, repeats in segments:
        if not repeats:
            continue
        if work.joint_primal_gradient:
            phases = ((size * (1 + gradient_count), grad_chunk),)
        else:
            phases = ((size, None), (size * gradient_count, grad_chunk))
        for count, chunk in phases:
            if count:
                client = min(count, sub_batch or count, chunk or count)
                full, tail = divmod(count, client)
                if full:
                    batches[client] += full * repeats * steps
                if tail:
                    batches[tail] += repeats * steps
    return ((rows, repeats, provider_phase(rows)) for rows, repeats in batches.items())


def check_cost(cost, policy):
    for name, value in (
        ("max_cost", cost.upper_cost),
        ("max_seconds", cost.upper_seconds),
        ("max_rmse", cost.estimated_rmse),
    ):
        limit = getattr(policy, name)
        if not math.isfinite(value) or value < 0:
            raise ResourceError(f"Forecast for {name} must be finite and nonnegative.")
        allowed = (
            math.nextafter(limit, math.inf) if name == "max_rmse" and limit is not None else limit
        )
        if allowed is not None and value > allowed:
            raise ResourceError(f"Forecast exceeds {name}: {value:g} > {limit:g}.")


def select_cost(costs, policy):
    """Exact 3D Pareto enumeration via O(K log K) sweep-line with tie preservation."""
    eligible = []
    for i, cost in enumerate(costs):
        try:
            check_cost(cost, policy)
        except ResourceError:
            continue
        eligible.append(i)
    if not eligible:
        raise ResourceError("No finite forecast satisfies the scheduling constraints.")

    values = {
        i: (costs[i].upper_seconds, costs[i].upper_cost, costs[i].estimated_rmse) for i in eligible
    }

    if len(eligible) == 1:
        frontier = eligible
    else:
        ordered = sorted(eligible, key=values.__getitem__)
        frontier = []
        sky_c = []
        sky_e = []
        n_ord = len(ordered)
        idx = 0
        while idx < n_ord:
            first_i = ordered[idx]
            triple = values[first_i]
            group_end = idx + 1
            while group_end < n_ord and values[ordered[group_end]] == triple:
                group_end += 1
            c_val = triple[1]
            e_val = triple[2]
            pos = bisect_right(sky_c, c_val)
            if pos == 0 or sky_e[pos - 1] > e_val:
                frontier.extend(ordered[idx:group_end])
                if pos > 0 and sky_c[pos - 1] == c_val:
                    sky_e[pos - 1] = e_val
                    start_prune = pos
                else:
                    sky_c.insert(pos, c_val)
                    sky_e.insert(pos, e_val)
                    start_prune = pos + 1
                end_prune = start_prune
                sky_len = len(sky_e)
                while end_prune < sky_len and sky_e[end_prune] >= e_val:
                    end_prune += 1
                if end_prune > start_prune:
                    del sky_c[start_prune:end_prune]
                    del sky_e[start_prune:end_prune]
            idx = group_end

    w0, w1, w2 = policy.time_weight, policy.cost_weight, policy.error_weight
    scale = max(w0, w1, w2) or 1
    ws0, ws1, ws2 = w0 / scale, w1 / scale, w2 / scale
    r0 = policy.max_seconds or 1
    r1 = policy.max_cost or 1
    r2 = policy.max_rmse or 1

    def score(i):
        s, c, e = values[i]
        v0 = ws0 * (s / r0)
        v1 = ws1 * (c / r1)
        v2 = ws2 * (e / r2)
        m = v0 if v0 >= v1 else v1
        if v2 > m:
            m = v2
        return m + 1e-6 * (v0 + v1 + v2), i

    ranked = tuple(sorted(frontier, key=score))
    return ranked[0], ranked


class BudgetLedger:
    """Atomic admission of quoted spending across concurrent submitted calls.

    A failed or cancelled provider request retains its reservation because a
    failure does not establish that it was free. Reconcile only from billing.
    """

    def __init__(self, limit):
        self.limit = real(limit)
        if self.limit < 0:
            raise ValidationError("Budget limit must be nonnegative.")
        self._reserved, self._lock = 0.0, RLock()

    @property
    def reserved(self):
        with self._lock:
            return self._reserved

    def reserve(self, cost):
        value = real(cost)
        if value < 0:
            raise ValidationError("Reserved cost must be nonnegative.")
        with self._lock:
            if self._reserved + value > self.limit:
                raise ResourceError("Session spending budget would be exceeded.")
            self._reserved += value

    def _release_unsubmitted(self, cost):
        value = real(cost)
        if value < 0:
            raise ValidationError("Released cost must be nonnegative.")
        with self._lock:
            self._reserved = max(0.0, self._reserved - value)

    def __getstate__(self):
        return self.limit, self.reserved

    def __setstate__(self, state):
        self.__init__(state[0])
        reserved = real(state[1])
        if reserved < 0:
            raise ValidationError("Reserved budget must be nonnegative.")
        self._reserved = reserved


class ExecutionFeedback:
    """Bounded recent residual calibration; never submits calibration jobs.

    The empirical upper residual is a conservative ranking aid. Changing queue
    regimes violate exchangeability, so it is not a guaranteed confidence bound.
    """

    def __init__(self, capacity=128, window=64, max_age_seconds=900):
        self.capacity = integer(capacity, "capacity", 1)
        self.window = integer(window, "window", 1)
        self.max_age_seconds = real(max_age_seconds)
        if self.max_age_seconds <= 0:
            raise ValidationError("max_age_seconds must be positive.")
        self._rows, self._lock = OrderedDict(), RLock()

    def observe(self, key, predicted_seconds, elapsed_seconds):
        predicted, elapsed = real(predicted_seconds), real(elapsed_seconds)
        if predicted <= 0 or elapsed < 0:
            return
        ratio = elapsed / predicted
        if not math.isfinite(ratio):
            return
        with self._lock:
            rows = self._rows.setdefault(key, deque(maxlen=self.window))
            rows.append((time.monotonic(), ratio))
            self._rows.move_to_end(key)
            while len(self._rows) > self.capacity:
                self._rows.popitem(last=False)

    def correction(self, key):
        with self._lock:
            rows = self._rows.get(key)
            if not rows:
                return 1.0, 1.0, 0
            cutoff = time.monotonic() - self.max_age_seconds
            ratios = [r for t, r in rows if t >= cutoff]
        if not ratios:
            return 1.0, 1.0, 0
        ratios.sort()
        n = len(ratios)
        median = ratios[n // 2]
        upper = ratios[min(n - 1, math.ceil(0.95 * (n + 1)) - 1)]
        return median, max(median, upper, 1.0), n

    def __getstate__(self):
        with self._lock:
            now = time.monotonic()
            return (
                self.capacity,
                self.window,
                self.max_age_seconds,
                tuple(
                    (key, tuple((now - t, ratio) for t, ratio in rows))
                    for key, rows in self._rows.items()
                ),
                time.time(),
            )

    def __setstate__(self, state):
        self.__init__(*state[:3])
        if len(state) == 5:
            now, elapsed = time.monotonic(), max(0.0, time.time() - state[4])
            rows = (
                (key, ((now - age - elapsed, ratio) for age, ratio in entries))
                for key, entries in state[3]
            )
        else:
            rows = state[3]
        self._rows.update((key, deque(entries, maxlen=self.window)) for key, entries in rows)
        while len(self._rows) > self.capacity:
            self._rows.popitem(last=False)
