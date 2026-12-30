"""Unified Auto-Routing Multi-Engine Quantum Simulator (UnifiedSimRouter / auto_simulate).

Automatically inspects any OpenQML Circuit (or Qiskit/PennyLane/Cirq/OpenQASM 3 program)
and routes expectation queries across OpenQML's simulator engines:
1. Pure Clifford Stabilizer Tableau (`clifford_tableau`)
2. Fused Statevector + Native C/OpenMP Kernel (`fused_statevector_c`)
3. Extended-Stabilizer Branching (`extended_stabilizer`)
4. MPS Tensor-Train (`mps_tensor_train`)
5. Heisenberg Pauli Propagation (`heisenberg_pauli_prop`)
6. Quantum Trajectory MCWF (`quantum_trajectory`, for noisy circuits with n > 10)
7. Exact IQP Phase Polynomial (`iqp_fwht`)
"""

from __future__ import annotations

import math
import sys
import threading
import time
import weakref
from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import numpy as np

from .._math import as_ir_circuit
from ..compute.kernel import memory_budget
from ..errors import ResourceError, ValidationError
from ..ir.core import LOOP_OPERATIONS, UNITARY_GATES, Circuit, Operation, integer
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _observable_storage,
    _pauli_sites,
    _pauli_terms,
)

_Observable = PauliString | Hamiltonian | SparsePauliString | SparseHamiltonian

_CLIFFORD_GATES = frozenset(
    {"id", "i", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap"}
)
_EXT_STAB_GATES = _CLIFFORD_GATES | frozenset(
    {"t", "tdg", "rx", "ry", "rz", "p", "u1", "rzz", "rxx", "ryy", "barrier"}
)
_PAULI_PROP_GATES = _CLIFFORD_GATES | frozenset(
    {"t", "tdg", "rx", "ry", "rz", "p", "u", "rzz", "rxx", "ryy", "barrier"}
)
_ROTATION_1Q_GATES = frozenset({"rx", "ry", "rz", "p", "u1"})

_FEATURE_CACHE_MAX = 256
_FEATURE_CACHE_LOCK = threading.Lock()
_FEATURE_CACHE: dict[int, tuple[weakref.ref[Circuit], _CircuitFeatures]] = {}


class EngineKind(str, Enum):
    FUSED_STATEVECTOR_C = "fused_statevector_c"
    CLIFFORD_TABLEAU = "clifford_tableau"
    EXTENDED_STABILIZER = "extended_stabilizer"
    MPS_TENSOR_TRAIN = "mps_tensor_train"
    HEISENBERG_PAULI_PROP = "heisenberg_pauli_prop"
    QUANTUM_TRAJECTORY = "quantum_trajectory"
    IQP_FWHT = "iqp_fwht"


class MemoryBudgetExceededError(ResourceError, MemoryError):
    """Raised when no simulator backend fits within max_memory_mb."""


@dataclass(frozen=True)
class RouterConfig:
    max_memory_mb: float | None = None
    eps_target: float = 1e-4
    sv_max_qubits: int | None = None
    ext_stab_min_qubits: int | None = None
    ext_stab_max_non_clifford: int | None = None
    mps_max_bond_dim: int | None = None
    mps_max_bandwidth: int | None = None
    pp_max_terms: int | None = None
    pp_max_2q_depth: int | None = None
    pp_trunc_coeff: float = 0.0
    fusion_max_qubits: int = 3
    trajectory_samples: int = 512
    trajectory_seed: int | None = None
    force_engine: EngineKind | None = None
    pp_max_weight: int | None = None

    def __post_init__(self) -> None:
        for name, minimum in (
            ("fusion_max_qubits", 1),
            ("trajectory_samples", 4),
        ):
            object.__setattr__(self, name, integer(getattr(self, name), name, minimum))
        for name, minimum in (("ext_stab_min_qubits", 1), ("ext_stab_max_non_clifford", 0)):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, integer(getattr(self, name), name, minimum))
        if self.pp_max_terms is not None:
            object.__setattr__(self, "pp_max_terms", integer(self.pp_max_terms, "pp_max_terms", 1))
        if self.mps_max_bond_dim is not None:
            object.__setattr__(
                self, "mps_max_bond_dim", integer(self.mps_max_bond_dim, "mps_max_bond_dim", 1)
            )
        for name in ("sv_max_qubits", "mps_max_bandwidth", "pp_max_2q_depth", "pp_max_weight"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, integer(value, name))
        if self.force_engine is not None:
            try:
                object.__setattr__(self, "force_engine", EngineKind(self.force_engine))
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"Unknown simulator engine {self.force_engine!r}.") from exc
        object.__setattr__(self, "max_memory_mb", memory_budget(self.max_memory_mb))
        if not math.isfinite(self.max_memory_mb) or self.max_memory_mb <= 0.0:
            raise ValidationError(
                f"max_memory_mb must be finite and > 0; got {self.max_memory_mb!r}."
            )
        if not math.isfinite(self.eps_target) or self.eps_target < 0.0:
            raise ValidationError(f"eps_target must be finite and >= 0; got {self.eps_target!r}.")
        if not math.isfinite(self.pp_trunc_coeff) or self.pp_trunc_coeff < 0.0:
            raise ValidationError(
                f"pp_trunc_coeff must be finite and >= 0; got {self.pp_trunc_coeff!r}."
            )
        if self.trajectory_samples % 2 != 0:
            raise ValidationError(
                f"trajectory_samples must be even and >= 4; got {self.trajectory_samples!r}."
            )


@dataclass(frozen=True)
class _CircuitFeatures:
    """Lightweight single-pass structural features cached per immutable Circuit."""

    n_qubits: int
    n_raw_gates: int
    depth: int
    two_qubit_depth: int
    non_clifford_count: int
    two_qubit_bandwidth: int
    max_gate_arity: int
    ext_stab_compatible: bool
    pauli_prop_compatible: bool
    has_runtime_control: bool
    has_effects: bool
    needs_clifford_lowering: bool


@dataclass(frozen=True)
class CircuitProfile:
    n_qubits: int
    n_raw_gates: int
    depth: int
    two_qubit_depth: int
    non_clifford_count: int
    two_qubit_bandwidth: int
    max_gate_arity: int
    ext_stab_compatible: bool
    has_runtime_control: bool
    has_effects: bool
    has_noise_model: bool
    observable_is_pauli: bool
    observable_op_norm: float
    source_framework: str
    pauli_prop_compatible: bool = True
    iqp_active_qubits: int | None = None
    iqp_phase_rank: int | None = None


@dataclass(frozen=True)
class ResourceEstimate:
    engine: EngineKind
    peak_memory_mb: float
    estimated_flops: float
    feasible: bool
    reason: str = ""
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulationReport:
    value: float | tuple[float, ...]
    engine_used: EngineKind
    certified_error_bound: float
    gate_fusion_ratio: float
    wall_time_ms: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _clifford_angle_turns_named(name: str, params: tuple[Any, ...]) -> tuple[bool, int]:
    """Fast-path Clifford quarter-turn check given already-lowercased gate name."""
    if name in _ROTATION_1Q_GATES and len(params) == 1:
        p = params[0]
        if getattr(p, "parameters", ()):
            return False, 0
        ang = float(p.evaluate({}))
        if not math.isfinite(ang):
            return False, 0
        from ._extended_stabilizer import _is_clifford_angle

        is_clifford, turns = _is_clifford_angle(ang)
        return is_clifford, turns & 3
    return False, 0


def _lower_clifford_rotations(circuit: Circuit) -> Circuit:
    "Lower Clifford-angle parametric rotations to fixed Clifford gates for _stabilizer.readouts."
    new_ops: list[Operation] = []
    changed = False
    for op in circuit.operations:
        name = op.name.lower()
        if name in _CLIFFORD_GATES or name == "barrier":
            new_ops.append(op)
            continue
        is_cl, q = _clifford_angle_turns_named(name, op.params)
        if not is_cl:
            new_ops.append(op)
            continue
        changed = True
        w = op.qubits
        if name in {"rz", "p", "u1"}:
            if q == 1:
                new_ops.append(Operation("s", w))
            elif q == 2:
                new_ops.append(Operation("z", w))
            elif q == 3:
                new_ops.append(Operation("sdg", w))
        elif name == "rx":
            if q == 1:
                new_ops.append(Operation("sx", w))
            elif q == 2:
                new_ops.append(Operation("x", w))
            elif q == 3:
                new_ops.append(Operation("sxdg", w))
        elif name == "ry":
            if q == 1:
                new_ops.extend((Operation("z", w), Operation("h", w)))
            elif q == 2:
                new_ops.append(Operation("y", w))
            elif q == 3:
                new_ops.extend((Operation("h", w), Operation("z", w)))
    if not changed:
        return circuit
    return Circuit(circuit.num_qubits, operations=tuple(new_ops), num_clbits=circuit.num_clbits)


def _detect_source_framework(program: Any) -> str:
    if isinstance(program, Circuit):
        return "openqml"
    if isinstance(program, str):
        return "openqasm3"
    mod = type(program).__module__.split(".")[0].lower()
    return mod or "unknown"


def _estimate_float(count: int) -> float:
    """Report unrepresentable cost estimates as infeasible, preserving the IR width."""
    try:
        return float(count)
    except OverflowError:
        return math.inf


def _observable_op_norm(observable: Any) -> float:
    if observable is None:
        return 1.0
    if isinstance(observable, (PauliString, SparsePauliString)):
        return float(abs(observable.coefficient))
    if isinstance(observable, (Hamiltonian, SparseHamiltonian)):
        return float(sum(abs(t.coefficient) for t in observable.terms))
    if isinstance(observable, (list, tuple)):
        return max((_observable_op_norm(o) for o in observable), default=1.0)
    return 1.0


def _extract_circuit_features(circuit: Circuit) -> _CircuitFeatures:
    """Single-pass structural feature extraction with weak-referenced bounded caching."""
    cid = id(circuit)
    with _FEATURE_CACHE_LOCK:
        cached = _FEATURE_CACHE.get(cid)
    if cached is not None:
        ref, feats = cached
        if ref() is circuit:
            return feats

    n_qubits = circuit.num_qubits
    ops = circuit.operations
    non_clifford = 0
    max_span = 0
    max_arity = 0
    ext_compat = True
    pp_compat = True
    has_runtime_control = False
    has_effects = False
    needs_clifford_lowering = False
    max_depth = 0
    max_2q_depth = 0
    # Keep direct indexing for busy small registers, but never allocate
    # layers proportional to an arbitrarily large, mostly idle register.
    sparse_layers = n_qubits > 2 * len(ops)
    qubit_layer = defaultdict(int) if sparse_layers else [0] * n_qubits
    qubit_2q_layer = defaultdict(int) if sparse_layers else [0] * n_qubits

    clifford_gates = _CLIFFORD_GATES
    ext_stab_gates = _EXT_STAB_GATES
    pauli_prop_gates = _PAULI_PROP_GATES
    rot_gates = _ROTATION_1Q_GATES
    unitary_gates = UNITARY_GATES
    loop_ops = LOOP_OPERATIONS

    for op in ops:
        raw_name = op.name
        if raw_name == "barrier":
            continue
        if not has_effects and raw_name not in unitary_gates:
            has_effects = True
        if not has_runtime_control:
            if raw_name in loop_ops or raw_name == "index_error":
                has_runtime_control = True
            elif op.blocks:
                has_runtime_control = bool(circuit.has_runtime_control)

        name = raw_name if raw_name.islower() else raw_name.lower()
        if ext_compat and name not in ext_stab_gates:
            ext_compat = False
        if pp_compat and name not in pauli_prop_gates:
            pp_compat = False
        if name not in clifford_gates:
            if name in rot_gates:
                is_cl, _ = _clifford_angle_turns_named(name, op.params)
                if is_cl:
                    needs_clifford_lowering = True
                else:
                    non_clifford += 1
            else:
                non_clifford += 1

        wires = op.qubits
        arity = len(wires)
        if arity == 1:
            if max_arity < 1:
                max_arity = 1
            w0 = wires[0]
            nxt = qubit_layer[w0] + 1
            qubit_layer[w0] = nxt
            if nxt > max_depth:
                max_depth = nxt
        elif arity == 2:
            if max_arity < 2:
                max_arity = 2
            w0, w1 = wires
            d0 = qubit_layer[w0]
            d1 = qubit_layer[w1]
            nxt = (d0 if d0 >= d1 else d1) + 1
            qubit_layer[w0] = nxt
            qubit_layer[w1] = nxt
            if nxt > max_depth:
                max_depth = nxt

            span = w1 - w0 if w1 >= w0 else w0 - w1
            if span > max_span:
                max_span = span
            q2_0 = qubit_2q_layer[w0]
            q2_1 = qubit_2q_layer[w1]
            nxt2 = (q2_0 if q2_0 >= q2_1 else q2_1) + 1
            qubit_2q_layer[w0] = nxt2
            qubit_2q_layer[w1] = nxt2
            if nxt2 > max_2q_depth:
                max_2q_depth = nxt2
        elif arity > 2:
            if arity > max_arity:
                max_arity = arity
            nxt = max(qubit_layer[w] for w in wires) + 1
            for w in wires:
                qubit_layer[w] = nxt
            if nxt > max_depth:
                max_depth = nxt

            span = max(wires) - min(wires)
            if span > max_span:
                max_span = span
            nxt2 = max(qubit_2q_layer[w] for w in wires) + 1
            for w in wires:
                qubit_2q_layer[w] = nxt2
            if nxt2 > max_2q_depth:
                max_2q_depth = nxt2

    feats = _CircuitFeatures(
        n_qubits=n_qubits,
        n_raw_gates=len(ops),
        depth=max_depth,
        two_qubit_depth=max_2q_depth,
        non_clifford_count=non_clifford,
        two_qubit_bandwidth=max_span,
        max_gate_arity=max_arity,
        ext_stab_compatible=ext_compat,
        pauli_prop_compatible=pp_compat,
        has_runtime_control=has_runtime_control,
        has_effects=has_effects,
        needs_clifford_lowering=needs_clifford_lowering,
    )
    try:
        ref = weakref.ref(circuit)
    except TypeError:
        ref = None
    if ref is not None:
        with _FEATURE_CACHE_LOCK:
            if len(_FEATURE_CACHE) >= _FEATURE_CACHE_MAX:
                _FEATURE_CACHE.clear()
            _FEATURE_CACHE[cid] = (ref, feats)
    return feats


def _build_profile(
    feats: _CircuitFeatures,
    observable: Any,
    noise_model: Any | None,
    source_fw: str,
) -> CircuitProfile:
    if observable is None:
        obs_is_pauli = True
    elif isinstance(observable, _Observable):
        obs_is_pauli = True
    elif isinstance(observable, (list, tuple)):
        obs_is_pauli = all(isinstance(o, _Observable) for o in observable)
    else:
        obs_is_pauli = False

    has_noise = noise_model is not None and not getattr(noise_model, "is_empty", False)
    return CircuitProfile(
        n_qubits=feats.n_qubits,
        n_raw_gates=feats.n_raw_gates,
        depth=feats.depth,
        two_qubit_depth=feats.two_qubit_depth,
        non_clifford_count=feats.non_clifford_count,
        two_qubit_bandwidth=feats.two_qubit_bandwidth,
        max_gate_arity=feats.max_gate_arity,
        ext_stab_compatible=feats.ext_stab_compatible,
        has_runtime_control=feats.has_runtime_control,
        has_effects=feats.has_effects,
        has_noise_model=has_noise,
        observable_is_pauli=obs_is_pauli,
        observable_op_norm=_observable_op_norm(observable),
        source_framework=source_fw,
        pauli_prop_compatible=feats.pauli_prop_compatible,
    )


def inspect_circuit(
    program: Any,
    observable: _Observable | Sequence[_Observable] | None = None,
    *,
    noise_model: Any | None = None,
) -> tuple[Circuit, CircuitProfile]:
    """Normalize any supported quantum program and compute its routing profile."""
    source_fw = _detect_source_framework(program)
    circuit = program if isinstance(program, Circuit) else as_ir_circuit(program)
    feats = _extract_circuit_features(circuit)
    profile = _build_profile(feats, observable, noise_model, source_fw)
    polynomial = _iqp_candidate(circuit, profile)
    if polynomial is not None:
        profile = replace(
            profile, iqp_active_qubits=polynomial.width, iqp_phase_rank=polynomial.rank
        )
    return circuit, profile


def _iqp_candidate(circuit, profile):
    if profile.has_runtime_control or profile.has_effects or profile.has_noise_model:
        return None
    from ._iqp import _phase_polynomial

    return _phase_polynomial(circuit)


def _estimate_mps(config, profile, budget, *, circuit=None, observables=None):
    from ._mps import MPSBackend, _admit_layout

    engine = EngineKind.MPS_TENSOR_TRAIN

    def unavailable(reason, memory=0.0):
        return ResourceEstimate(engine, memory, math.inf, False, reason)

    if (
        profile.has_noise_model
        or profile.has_runtime_control
        or profile.has_effects
        or not profile.observable_is_pauli
    ):
        return unavailable("MPS requires noiseless unitary Pauli readouts.")
    if (
        config.mps_max_bandwidth is not None
        and profile.two_qubit_bandwidth > config.mps_max_bandwidth
    ):
        return unavailable("MPS logical wire span exceeds mps_max_bandwidth.")

    capacity = budget.max_bytes
    backend = MPSBackend(max_bond_dimension=config.mps_max_bond_dim, layout="auto")
    rank_limit = backend._effective_bond_limit(capacity)

    if circuit is None:
        # Shape-only callers have no gate ordering. Bound the worst bond
        # growth by bipartition size and the total operator-Schmidt growth;
        # do not misrepresent this estimate as a routed layout.
        width = profile.n_qubits
        fixed = 288 * width + 2048
        arity = profile.max_gate_arity
        matrix_exp = 2 * arity + 6
        if fixed >= capacity or matrix_exp >= capacity.bit_length():
            return unavailable("MPS sites or local gate matrix exceed memory.", math.inf)
        fixed += 1 << matrix_exp
        if fixed >= capacity:
            return unavailable("MPS sites or local gate matrix exceed memory.", math.inf)
        rank_limit = min(rank_limit, math.isqrt((capacity - fixed) // (32 * width + 2048)))
        if not rank_limit:
            return unavailable("MPS tensor workspace exceeds memory.", math.inf)
        exponent = min(width // 2, arity * profile.n_raw_gates) if arity > 1 else 0
        truncated = exponent >= rank_limit.bit_length()
        if truncated and config.eps_target == 0:
            return unavailable("Exact shape-only MPS bound exceeds the rank budget.")
        rank = rank_limit if truncated else 1 << exponent
        peak = fixed + (32 * width + 2048) * rank * rank
        work = 8 * max(1, profile.n_raw_gates) * rank**3 * max(1, profile.two_qubit_bandwidth)
        return ResourceEstimate(
            engine,
            peak / 2**20,
            _estimate_float(work),
            True,
            params={"max_bond_dim": rank, "truncate": truncated, "layout": "shape_bound"},
        )

    # Share the executor's admission model, including sparse descriptor
    # storage, routed SWAPs, arbitrary local matrix arity and factorization.
    available = capacity
    if observables and any(
        isinstance(o, (SparsePauliString, SparseHamiltonian)) for o in observables
    ):
        from ._mps_readout import sparse_readout_cone

        try:
            circuit, observables, _, available = sparse_readout_cone(
                circuit, observables, max_work=math.inf, budget=capacity
            )
        except ResourceError as exc:
            return unavailable(str(exc), math.inf)
    if 256 * circuit.num_qubits > available or 512 * len(circuit.operations) > capacity:
        return unavailable("MPS circuit bookkeeping exceeds memory.", math.inf)

    def layout(rank, truncate):
        return _admit_layout(
            backend, circuit, available, math.inf, rank, 0.0 if truncate else None
        )[0]

    try:
        planned = layout(rank_limit, False)
        rank, truncated = planned["max_bond"], False
    except ResourceError as exact_error:
        if config.eps_target == 0:
            return unavailable(str(exact_error))
        # When exact evolution cannot fit, search the feasible capped
        # factorization layouts. Trial ranks are admitted against every
        # local tensor and matrix, rather than assuming a uniform bond.
        try:
            planned = layout(1, True)
        except ResourceError as exc:
            return unavailable(str(exc), math.inf)
        low, high = 1, rank_limit
        while low < high:
            trial = (low + high + 1) // 2
            try:
                candidate = layout(trial, True)
            except ResourceError:
                high = trial - 1
            else:
                low, planned = trial, candidate
        rank, truncated = low, True
        # The local shape bound can be smaller than the admitted rank cap.
        rank = min(rank, planned["max_bond"])
    terms = sum(len(_pauli_terms(o)) for o in observables) if observables else 1
    # Include single-site gates and readout sweeps, not just matrix splits.
    work = planned["split_work"] + 8 * len(circuit.operations) * rank**2
    work += 8 * circuit.num_qubits * terms * rank**3
    peak = capacity - available + planned["workspace_bytes"]
    return ResourceEstimate(
        engine,
        peak / 2**20,
        _estimate_float(work),
        True,
        params={
            "max_bond_dim": rank,
            "truncate": truncated,
            "layout": "routed",
            "routing_swaps": planned["routing_swaps"],
        },
    )


class UnifiedSimRouter:
    """Auto-routing multi-engine quantum simulator with memory budgets and error certificates."""

    def __init__(self, config: RouterConfig | None = None) -> None:
        self.config = config or RouterConfig()

    def preflight_abstract(
        self,
        num_qubits,
        gate_counts,
        *,
        target_costs,
        batch_size=1,
        max_operations=100_000,
        rules=None,
        merge_default_rules=True,
        memory_copies=4,
    ):
        """Estimate a shape-only workload before creating a circuit or selecting a route."""
        from ._abstract import estimate_abstract

        return estimate_abstract(
            num_qubits,
            gate_counts,
            target_costs=target_costs,
            batch_size=batch_size,
            max_operations=max_operations,
            max_memory_mb=self.config.max_memory_mb,
            max_qubits=self.config.sv_max_qubits,
            rules=rules,
            merge_default_rules=merge_default_rules,
            memory_copies=memory_copies,
        )

    def estimate_all(
        self, profile: CircuitProfile, *, circuit=None, observables=None, polynomial=None
    ) -> dict[EngineKind, ResourceEstimate]:
        from ..compute.kernel import get_compute_kernel

        cfg = self.config
        budget = get_compute_kernel()._prepare_budget(cfg.max_memory_mb)
        memory_mb = budget.memory_mb
        n = profile.n_qubits
        width = _estimate_float(n)
        t = profile.non_clifford_count
        elem_bytes = 16
        mb = 1024.0 * 1024.0
        out: dict[EngineKind, ResourceEstimate] = {}
        pure_unitary = (not profile.has_runtime_control) and (not profile.has_effects)
        noiseless = not profile.has_noise_model

        # 1. Pure Clifford Stabilizer Tableau
        stab_mb = (0.5 * width * width + 64 * width) / mb
        cliff_ok = (
            noiseless
            and t == 0
            and pure_unitary
            and profile.observable_is_pauli
            and stab_mb <= memory_mb
        )
        if cliff_ok:
            cliff_reason = ""
        elif stab_mb > memory_mb:
            cliff_reason = f"tableau RAM {stab_mb:.3g}MB > budget {memory_mb:.3g}MB"
        else:
            cliff_reason = f"requires noiseless t=0 & unitary Pauli obs (got t={t})"
        out[EngineKind.CLIFFORD_TABLEAU] = ResourceEstimate(
            engine=EngineKind.CLIFFORD_TABLEAU,
            peak_memory_mb=stab_mb,
            estimated_flops=_estimate_float(profile.n_raw_gates * max(1, n)),
            feasible=cliff_ok,
            reason=cliff_reason,
        )

        # 2. Fused Statevector + Native C/OpenMP Kernel (or exact density/control-flow fallback)
        def _pow2_scaled(base: float, exp_bits: int) -> float:
            if base == 0.0:
                return 0.0
            try:
                return math.ldexp(base, exp_bits)
            except OverflowError:
                return float("inf")

        if pure_unitary:
            sv_mb = _pow2_scaled((4.0 * elem_bytes) / mb, n)
            sv_flops = _pow2_scaled(_estimate_float(profile.n_raw_gates * 8), n)
        else:
            sv_mb = _pow2_scaled((4.0 * elem_bytes) / mb, 2 * n)
            sv_flops = _pow2_scaled(_estimate_float(max(1, profile.n_raw_gates) * 8), 2 * n)
        sv_width_ok = cfg.sv_max_qubits is None or n <= cfg.sv_max_qubits
        sv_ok = noiseless and profile.observable_is_pauli and sv_width_ok and sv_mb <= memory_mb
        out[EngineKind.FUSED_STATEVECTOR_C] = ResourceEstimate(
            engine=EngineKind.FUSED_STATEVECTOR_C,
            peak_memory_mb=sv_mb,
            estimated_flops=sv_flops,
            feasible=sv_ok,
            reason="" if sv_ok else "noise, max_qubits, or RAM budget limit",
        )

        # 3. Extended-stabilizer branching. Use the same memory model as
        # compilation instead of fixed width or non-Clifford count cutoffs.
        from ._extended_stabilizer import _branch_exponent, _branch_workspace_bytes

        active_width = (
            None
            if circuit is None
            else len(
                {
                    wire
                    for op in circuit.operations
                    if op.name not in {"id", "i", "barrier"}
                    for wire in op.qubits
                }
            )
        )
        branch_bound = 1 << _branch_exponent(n, t, active_width)
        ext_bytes = _branch_workspace_bytes(n, t, active_width)
        ext_mb = _estimate_float(ext_bytes) / mb
        ext_ok = (
            noiseless
            and (cfg.ext_stab_min_qubits is None or n >= cfg.ext_stab_min_qubits)
            and (cfg.ext_stab_max_non_clifford is None or t <= cfg.ext_stab_max_non_clifford)
            and profile.ext_stab_compatible
            and pure_unitary
            and profile.observable_is_pauli
            and ext_bytes <= budget.max_bytes
        )
        out[EngineKind.EXTENDED_STABILIZER] = ResourceEstimate(
            engine=EngineKind.EXTENDED_STABILIZER,
            peak_memory_mb=ext_mb,
            estimated_flops=_estimate_float(branch_bound * max(1, profile.n_raw_gates)),
            feasible=ext_ok,
            reason=""
            if ext_ok
            else "incompatible gates/observables, explicit limits, or memory budget",
            params={
                "max_branches": branch_bound if math.isfinite(_estimate_float(branch_bound)) else -1
            },
        )

        # 4. Heisenberg Pauli propagation. Account for one actual active-wire
        # workspace per readout, not a fixed table indexed by the declared width.
        from .pauli_prop import _bounded_pauli_terms, _pauli_rotations, _pauli_workspace

        shapes = []
        if circuit is not None and observables:
            ops = tuple(op for op in circuit.operations if op.name not in {"id", "barrier"})
            gate_wires = {q for op in ops for q in op.qubits}
            rotations = _pauli_rotations(ops)
            for obs in observables:
                terms = _pauli_terms(obs)
                active = gate_wires.union(
                    q for term in terms if term.coefficient for q, _ in _pauli_sites(term)
                )
                shapes.append((max(1, len(active)), len(ops), len(terms), rotations))
        else:
            shapes.append((n, profile.n_raw_gates, 1, 3 * profile.n_raw_gates))
        pp_bytes = pp_work = pp_terms = pp_width = 0
        pp_fits = True
        for active_width, n_ops, initial, rotations in shapes:
            metadata, per_term, capacity = _pauli_workspace(
                active_width, n_ops, initial, budget.max_bytes
            )
            cap = capacity if cfg.pp_max_terms is None else min(capacity, cfg.pp_max_terms)
            terms = max(1, _bounded_pauli_terms(active_width, initial, rotations, cap))
            pp_fits &= capacity >= max(1, initial)
            pp_bytes = max(pp_bytes, metadata + per_term * max(initial, terms))
            pp_work += max(1, n_ops) * terms * max(1, (active_width + 63) // 64)
            pp_terms = max(pp_terms, terms)
            pp_width = max(pp_width, active_width)
        pp_mb = _estimate_float(pp_bytes) / mb
        pp_ok = (
            noiseless
            and pure_unitary
            and profile.observable_is_pauli
            and profile.pauli_prop_compatible
            and profile.max_gate_arity <= 2
            and (cfg.pp_max_2q_depth is None or profile.two_qubit_depth <= cfg.pp_max_2q_depth)
            and pp_fits
            and pp_mb <= memory_mb
        )
        out[EngineKind.HEISENBERG_PAULI_PROP] = ResourceEstimate(
            engine=EngineKind.HEISENBERG_PAULI_PROP,
            peak_memory_mb=pp_mb,
            estimated_flops=_estimate_float(pp_work),
            feasible=pp_ok,
            reason=""
            if pp_ok
            else f"requires <=2Q gates and depth/memory budget (depth={profile.two_qubit_depth})",
            params={
                "max_terms": cfg.pp_max_terms,
                "estimated_terms": pp_terms,
                "active_width": pp_width,
                "trunc_coeff": cfg.pp_trunc_coeff,
            },
        )

        # 5. MPS: execution uses the backend's actual routed tensor layout.
        out[EngineKind.MPS_TENSOR_TRAIN] = _estimate_mps(
            cfg, profile, budget, circuit=circuit, observables=observables
        )

        # 6. Quantum Trajectory MCWF (governed by RAM budget)
        traj_mb = _pow2_scaled(2.0 * elem_bytes / mb, n)
        traj_ok = (
            profile.has_noise_model
            and pure_unitary
            and profile.observable_is_pauli
            and traj_mb <= memory_mb
        )
        out[EngineKind.QUANTUM_TRAJECTORY] = ResourceEstimate(
            engine=EngineKind.QUANTUM_TRAJECTORY,
            peak_memory_mb=traj_mb,
            estimated_flops=_pow2_scaled(
                _estimate_float(cfg.trajectory_samples * profile.n_raw_gates * 8), n
            ),
            feasible=traj_ok,
            reason="" if traj_ok else "requires noise_model within RAM budget",
        )

        from ._iqp import _workspace_bytes

        iqp_n = profile.iqp_active_qubits
        rank = iqp_n if profile.iqp_phase_rank is None else profile.iqp_phase_rank
        iqp_mb = math.inf if rank is None else _pow2_scaled(_workspace_bytes(0) / mb, rank)
        iqp_work = math.inf if rank is None else _pow2_scaled(_estimate_float(3 * rank + 16), rank)
        if polynomial is not None and observables:
            term_count = sum(len(_pauli_terms(o)) for o in observables)
            iqp_mb += polynomial.metadata_bytes(term_count) / mb
            if rank < iqp_n:
                # One real phase transform, then one correlation transform per
                # readout term. Work scales with independent parity rank.
                iqp_work = _pow2_scaled(
                    _estimate_float(rank + term_count * (2 * rank + 16)), rank
                ) + _estimate_float(len(polynomial.terms) * max(1, rank) + iqp_n * term_count)
            else:
                iqp_work += _pow2_scaled(_estimate_float(term_count * 4), rank)
        iqp_ok = (
            rank is not None
            and (cfg.sv_max_qubits is None or rank <= cfg.sv_max_qubits)
            and iqp_mb <= memory_mb
            and noiseless
            and pure_unitary
            and profile.observable_is_pauli
        )
        out[EngineKind.IQP_FWHT] = ResourceEstimate(
            engine=EngineKind.IQP_FWHT,
            peak_memory_mb=iqp_mb if iqp_n is not None else 0.0,
            estimated_flops=iqp_work,
            feasible=iqp_ok,
            reason="" if iqp_ok else "requires a bound IQP phase layer within parity-space budgets",
            params={"active_width": iqp_n, "phase_rank": rank},
        )

        return out

    def select_engine(
        self,
        profile: CircuitProfile,
        estimates: Mapping[EngineKind, ResourceEstimate],
    ) -> list[EngineKind]:
        """Return ordered preference chain of feasible engines."""
        from ..compute.kernel import get_compute_kernel

        budget_mb = get_compute_kernel()._prepare_budget(self.config.max_memory_mb).memory_mb
        if self.config.force_engine is not None:
            est = estimates[self.config.force_engine]
            if (
                profile.has_noise_model
                and self.config.force_engine != EngineKind.QUANTUM_TRAJECTORY
            ):
                raise ValidationError(
                    f"Forced engine {est.engine.value!r} is noiseless and cannot execute a "
                    f"circuit with a noise_model; use {EngineKind.QUANTUM_TRAJECTORY.value!r} "
                    "or omit force_engine."
                )
            if est.peak_memory_mb > budget_mb:
                raise MemoryBudgetExceededError(
                    f"Forced engine {est.engine.value} needs {est.peak_memory_mb:.1f} MB "
                    f"> budget {budget_mb:.1f} MB."
                )
            if not est.feasible:
                raise ValidationError(
                    f"Forced engine {est.engine.value!r} is not feasible for this circuit: "
                    f"{est.reason or 'incompatible circuit or configuration'}."
                )
            return [self.config.force_engine]

        if profile.has_noise_model:
            order = [EngineKind.QUANTUM_TRAJECTORY]
        else:
            order = [
                EngineKind.CLIFFORD_TABLEAU,
                *sorted(
                    (
                        EngineKind.FUSED_STATEVECTOR_C,
                        EngineKind.IQP_FWHT,
                        EngineKind.EXTENDED_STABILIZER,
                        EngineKind.MPS_TENSOR_TRAIN,
                        EngineKind.HEISENBERG_PAULI_PROP,
                    ),
                    key=lambda engine: estimates[engine].estimated_flops,
                ),
            ]

        chain = [eng for eng in order if estimates[eng].feasible]
        if not chain:
            summary = {
                k.value: f"{v.peak_memory_mb:.1f}MB ({v.reason})" for k, v in estimates.items()
            }
            raise MemoryBudgetExceededError(
                f"No feasible simulator for n={profile.n_qubits}, t={profile.non_clifford_count} "
                f"within {budget_mb:.1f} MB: {summary}"
            )
        return chain

    def run(
        self,
        program: Any,
        observable: _Observable | Sequence[_Observable],
        *,
        noise_model: Any | None = None,
    ) -> SimulationReport:
        from ..compute.kernel import get_compute_kernel
        from .batch import _observables

        t0 = time.perf_counter()
        source_fw = _detect_source_framework(program)
        circuit = program if isinstance(program, Circuit) else as_ir_circuit(program)
        if circuit.parameters:
            raise ValidationError(
                "UnifiedSimRouter.run requires a bound circuit (no free parameters)."
            )
        if isinstance(observable, (str, bytes, Set)):
            raise ValidationError("Expected a Pauli observable or ordered collection.")
        single = isinstance(observable, _Observable)
        budget = get_compute_kernel()._prepare_budget(self.config.max_memory_mb)
        try:
            obs_tuple = _observables(
                observable,
                (circuit,),
                max_items=min(sys.maxsize - 1, budget.max_bytes // 128),
                allow_sparse=True,
            )
        except ResourceError as exc:
            raise MemoryBudgetExceededError(str(exc)) from exc
        sparse = any(isinstance(o, (SparsePauliString, SparseHamiltonian)) for o in obs_tuple)
        feats = _extract_circuit_features(circuit)
        source = profile = _build_profile(feats, obs_tuple, noise_model, source_fw)
        if sparse:
            if _observable_storage(obs_tuple) > budget.max_bytes:
                raise MemoryBudgetExceededError("Sparse observable descriptions exceed the budget.")
            # Noise and classical effects can depend on the original wires
            # and operation order. Reduce only all-zero unitary readouts.
            if not (profile.has_noise_model or profile.has_runtime_control or profile.has_effects):
                from .readout import plan_readout

                plan = plan_readout(
                    circuit, obs_tuple, max_operations=max(1, len(circuit.operations))
                )
                circuit, obs_tuple = plan.circuit, plan.observables
                feats = _extract_circuit_features(circuit)
                profile = _build_profile(feats, obs_tuple, noise_model, source_fw)
        polynomial = None
        if self.config.force_engine in (None, EngineKind.IQP_FWHT):
            polynomial = _iqp_candidate(circuit, profile)
            if polynomial is not None:
                profile = replace(
                    profile, iqp_active_qubits=polynomial.width, iqp_phase_rank=polynomial.rank
                )
        estimates = self.estimate_all(
            profile, circuit=circuit, observables=obs_tuple, polynomial=polynomial
        )
        chain = self.select_engine(profile, estimates)

        attempted: list[str] = []
        errors: list[str] = []
        best_report: tuple[EngineKind, SimulationReport] | None = None

        for engine in chain:
            engine_obs = obs_tuple
            if sparse and engine not in (
                EngineKind.MPS_TENSOR_TRAIN,
                EngineKind.HEISENBERG_PAULI_PROP,
                EngineKind.IQP_FWHT,
            ):
                from .adaptive import _dense_readouts

                # Charge dense adapters only to engines that require them.
                # A large sparse batch can still run on MPS without expansion.
                available = budget.memory_mb - estimates[engine].peak_memory_mb
                if available <= 0:
                    errors.append(f"{engine.value}: no memory left for readouts")
                    continue
                try:
                    engine_obs = _dense_readouts(obs_tuple, profile.n_qubits, available)
                except ResourceError as exc:
                    errors.append(f"{engine.value}: {exc}")
                    continue
            attempted.append(engine.value)
            try:
                if engine is EngineKind.IQP_FWHT:
                    report = self._execute_iqp(circuit, polynomial, engine_obs, single, budget)
                else:
                    report = self._execute_engine(
                        engine,
                        circuit,
                        engine_obs,
                        single,
                        profile,
                        estimates[engine],
                        noise_model,
                        needs_clifford_lowering=feats.needs_clifford_lowering,
                    )
            except (ValidationError, ResourceError) as exc:
                errors.append(f"{engine.value}: {exc}")
                continue
            if report.certified_error_bound <= self.config.eps_target:
                best_report = (engine, report)
                break
            cur_err = report.certified_error_bound
            if (
                best_report is None
                or (math.isnan(best_report[1].certified_error_bound) and not math.isnan(cur_err))
                or cur_err < best_report[1].certified_error_bound
            ):
                best_report = (engine, report)

        if best_report is not None:
            eng, rep = best_report
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            diag = {
                **rep.diagnostics,
                "n_qubits": source.n_qubits,
                "depth": source.depth,
                "non_clifford_count": source.non_clifford_count,
                "two_qubit_bandwidth": source.two_qubit_bandwidth,
                "source_framework": source.source_framework,
                "estimated_mb": round(estimates[eng].peak_memory_mb, 3),
                "memory_budget_mb": budget.memory_mb,
                "fallback_chain": attempted,
            }
            if sparse:
                diag.update(
                    simulated_qubits=profile.n_qubits,
                    simulated_depth=profile.depth,
                    simulated_non_clifford_count=profile.non_clifford_count,
                    simulated_two_qubit_bandwidth=profile.two_qubit_bandwidth,
                )
            return SimulationReport(
                value=rep.value,
                engine_used=eng,
                certified_error_bound=rep.certified_error_bound,
                gate_fusion_ratio=rep.gate_fusion_ratio,
                wall_time_ms=elapsed_ms,
                diagnostics=diag,
            )
        if not attempted:
            raise MemoryBudgetExceededError(f"No memory for readouts: {'; '.join(errors)}")
        raise ResourceError(f"All candidate simulator engines failed: {'; '.join(errors)}")

    def _execute_iqp(self, circuit, polynomial, observables, single, budget):
        from ..ir.parameters import real
        from ._iqp import _workspace_bytes

        real(circuit.global_phase.evaluate({}))
        width = polynomial.width
        term_count = sum(len(_pauli_terms(o)) for o in observables)
        rank = polynomial.rank
        available = min(sys.maxsize, budget.max_bytes - polynomial.metadata_bytes(term_count))
        if (
            available < 0
            or rank >= max(1, available.bit_length())
            or _workspace_bytes(rank) > available
        ):
            raise ResourceError("IQP phase evaluation and readouts exceed the memory budget.")
        values, workers = polynomial.readouts(observables)
        return SimulationReport(
            value=values[0] if single else values,
            engine_used=EngineKind.IQP_FWHT,
            certified_error_bound=0.0,
            gate_fusion_ratio=len(circuit.operations) / max(1, len(polynomial.terms)),
            wall_time_ms=0.0,
            diagnostics={
                "iqp_active_qubits": width,
                "iqp_phase_rank": rank,
                "iqp_phase_terms": len(polynomial.terms),
                "iqp_phase_workers": workers,
            },
        )

    def _execute_engine(
        self,
        engine: EngineKind,
        circuit: Circuit,
        obs_tuple: tuple[_Observable, ...],
        single: bool,
        profile: CircuitProfile,
        estimate: ResourceEstimate,
        noise_model: Any | None,
        *,
        needs_clifford_lowering: bool = True,
    ) -> SimulationReport:
        if engine is EngineKind.FUSED_STATEVECTOR_C:
            from ..compute.kernel import get_compute_kernel
            from ..ir.parameters import real
            from ._fusion import _fusion_width_for_bytes, fuse_circuit_gates
            from .dense import (
                _cpu_kernels,
                _evolve_fused,
                _expectations_from_state,
                _initial_state,
                _resource_check,
                _TensorOps,
                expectations,
            )

            is_effectful = profile.has_effects or profile.has_runtime_control
            fusion_width = None
            if is_effectful:
                n_blocks = profile.n_raw_gates
                fusion_ratio = 1.0
                vals = tuple(
                    float(np.real(v))
                    for v in expectations(
                        circuit,
                        obs_tuple,
                        max_qubits=self.config.sv_max_qubits,
                        max_memory_mb=self.config.max_memory_mb,
                    )
                )
            else:
                _resource_check(circuit, self.config.sv_max_qubits, self.config.max_memory_mb)
                budget = get_compute_kernel()._prepare_budget(self.config.max_memory_mb)
                n = circuit.num_qubits
                state_bytes = 16 << n
                fusion_width = _fusion_width_for_bytes(
                    self.config.fusion_max_qubits, n, budget.max_bytes - 2 * state_bytes
                )
                # Group the actual execution, not a second, diagnostic-only fusion pass.
                blocks = fuse_circuit_gates(
                    circuit.operations,
                    n,
                    max_qubits=fusion_width,
                    fold_constants=fusion_width <= 4,
                )
                n_blocks = len(blocks)
                fusion_ratio = profile.n_raw_gates / max(1, n_blocks)
                # The global phase cancels in Pauli expectations, but must still be valid.
                real(circuit.global_phase.evaluate({}))
                ops = _TensorOps("numpy")
                state = _evolve_fused(
                    _initial_state(n, (), ops),
                    circuit.operations,
                    {},
                    n,
                    ops,
                    self.config.max_memory_mb,
                    precomputed_groups=blocks,
                    max_fused_qubits=fusion_width,
                )
                vals = tuple(
                    float(np.real(v)) for v in _expectations_from_state(state, obs_tuple, n, ops)
                )
            return SimulationReport(
                value=vals[0] if single else vals,
                engine_used=engine,
                certified_error_bound=0.0,
                gate_fusion_ratio=fusion_ratio,
                wall_time_ms=0.0,
                diagnostics={
                    "c_kernel_active": _cpu_kernels is not None,
                    "n_fused_blocks": n_blocks,
                    "fusion_max_qubits": fusion_width,
                },
            )

        if engine is EngineKind.CLIFFORD_TABLEAU:
            from ._stabilizer import readouts

            lowered = _lower_clifford_rotations(circuit) if needs_clifford_lowering else circuit
            vals = tuple(float(v) for v in readouts(lowered, obs_tuple))
            return SimulationReport(
                value=vals[0] if single else vals,
                engine_used=engine,
                certified_error_bound=0.0,
                gate_fusion_ratio=1.0,
                wall_time_ms=0.0,
                diagnostics={"tableau_bits": 2 * profile.n_qubits * (2 * profile.n_qubits + 1)},
            )

        if engine is EngineKind.EXTENDED_STABILIZER:
            from ._extended_stabilizer import ExtendedStabilizerPlan

            plan = ExtendedStabilizerPlan.compile(
                circuit,
                obs_tuple,
                max_non_clifford=self.config.ext_stab_max_non_clifford,
                max_memory_mb=self.config.max_memory_mb,
            )
            vals, meta = plan.expectations_with_meta()
            return SimulationReport(
                value=vals[0] if single else vals,
                engine_used=engine,
                certified_error_bound=0.0,
                gate_fusion_ratio=1.0,
                wall_time_ms=0.0,
                diagnostics=meta,
            )

        if engine is EngineKind.MPS_TENSOR_TRAIN:
            from ..runtime.backends import ExecutionOptions
            from ._mps import MPSBackend

            chi = int(estimate.params["max_bond_dim"])
            discard_tol = None
            if estimate.params["truncate"]:
                denom = max(1.0, 2.0 * profile.observable_op_norm * max(1, profile.n_raw_gates))
                ratio = min(1.0, self.config.eps_target / denom)
                discard_tol = min(math.nextafter(1.0, 0.0), ratio * ratio)
            mps = MPSBackend(
                max_bond_dimension=chi,
                max_discarded_weight=discard_tol,
                layout="auto",
            )
            res = mps.readout(
                circuit,
                obs_tuple,
                options=ExecutionOptions(max_memory_mb=self.config.max_memory_mb),
            )
            vals = tuple(float(v) for v in res.values)
            max_err = max((float(e) for e in res.absolute_error_bounds), default=0.0)
            return SimulationReport(
                value=vals[0] if single else vals,
                engine_used=engine,
                certified_error_bound=max_err,
                gate_fusion_ratio=1.0,
                wall_time_ms=0.0,
                diagnostics={
                    "max_bond_dim": chi,
                    "peak_bond_dimension": int(res.max_bond_dimension),
                    "trace_distance_bound": float(res.trace_distance_bound),
                },
            )

        if engine is EngineKind.HEISENBERG_PAULI_PROP:
            from .pauli_prop import PauliPropagationPlan

            vals = []
            max_err = 0.0
            kept = peak = active = 0
            for o in obs_tuple:
                pp = PauliPropagationPlan(
                    circuit,
                    o,
                    tau=self.config.pp_trunc_coeff,
                    w_max=self.config.pp_max_weight,
                    max_terms=self.config.pp_max_terms,
                    max_memory_mb=self.config.max_memory_mb,
                )
                rep = pp.run()
                vals.append(float(rep.expectation))
                max_err = max(max_err, float(rep.eps_trunc_op))
                kept = max(kept, int(rep.final_terms))
                peak = max(peak, int(rep.peak_terms))
                active = max(active, len(pp.active_wires))
            vals_t = tuple(vals)
            return SimulationReport(
                value=vals_t[0] if single else vals_t,
                engine_used=engine,
                certified_error_bound=max_err,
                gate_fusion_ratio=1.0,
                wall_time_ms=0.0,
                diagnostics={
                    "eps_trunc_op": max_err,
                    "pauli_terms_kept": kept,
                    "pauli_peak_terms": peak,
                    "pauli_active_width": active,
                },
            )

        if engine is EngineKind.QUANTUM_TRAJECTORY:
            from .trajectories import NoiseModel, QuantumTrajectoryPlan, TrajectoryConfig

            nm = noise_model if noise_model is not None else NoiseModel()
            tcfg = TrajectoryConfig(
                n_trajectories=self.config.trajectory_samples,
                seed=self.config.trajectory_seed,
                max_memory_mb=self.config.max_memory_mb,
            )
            res = QuantumTrajectoryPlan(circuit, nm, tcfg).run(obs_tuple)
            vals_t = tuple(float(v) for v in res.expectations)
            max_ci = float(np.max(res.empirical_bernstein_ci))
            return SimulationReport(
                value=vals_t[0] if single else vals_t,
                engine_used=engine,
                certified_error_bound=max_ci,
                gate_fusion_ratio=1.0,
                wall_time_ms=0.0,
                diagnostics={
                    "n_trajectories": res.n_trajectories,
                    "n_effective_samples": res.n_effective_samples,
                    "max_std_error": float(np.max(res.std_error)),
                    "hoeffding_ci": float(np.max(res.hoeffding_ci)),
                },
            )

        raise ValidationError(f"Unsupported engine: {engine}")


def auto_simulate(
    program: Any,
    observable: _Observable | Sequence[_Observable],
    *,
    config: RouterConfig | None = None,
    noise_model: Any | None = None,
) -> SimulationReport:
    """One-call entry point for auto-routed multi-engine quantum simulation."""
    return UnifiedSimRouter(config).run(program, observable, noise_model=noise_model)


__all__ = [
    "CircuitProfile",
    "EngineKind",
    "MemoryBudgetExceededError",
    "ResourceEstimate",
    "RouterConfig",
    "SimulationReport",
    "UnifiedSimRouter",
    "auto_simulate",
    "inspect_circuit",
]
