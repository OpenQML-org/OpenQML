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
from ..errors import ResourceError, ValidationError
from ..ir.core import LOOP_OPERATIONS, UNITARY_GATES, Circuit, Operation
from ..ir.observables import (
    Hamiltonian,
    PauliString,
    SparseHamiltonian,
    SparsePauliString,
    _observable_storage,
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
_INV_HALF_PI = 2.0 / math.pi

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
    max_memory_mb: float = 2048.0
    eps_target: float = 1e-4
    sv_max_qubits: int | None = None
    ext_stab_min_qubits: int = 17
    ext_stab_max_non_clifford: int = 10
    mps_max_bond_dim: int = 64
    mps_max_bandwidth: int = 4
    pp_max_terms: int = 200_000
    pp_max_2q_depth: int = 12
    pp_trunc_coeff: float = 1e-5
    fusion_max_qubits: int = 3
    trajectory_samples: int = 512
    trajectory_seed: int | None = None
    force_engine: EngineKind | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_memory_mb) or self.max_memory_mb <= 0.0:
            raise ValidationError(
                f"max_memory_mb must be finite and > 0; got {self.max_memory_mb!r}."
            )
        if not math.isfinite(self.eps_target) or self.eps_target < 0.0:
            raise ValidationError(f"eps_target must be finite and >= 0; got {self.eps_target!r}.")
        if self.sv_max_qubits is not None and self.sv_max_qubits < 0:
            raise ValidationError(
                f"sv_max_qubits must be >= 0 or None; got {self.sv_max_qubits!r}."
            )
        if self.ext_stab_min_qubits < 1:
            raise ValidationError(
                f"ext_stab_min_qubits must be >= 1; got {self.ext_stab_min_qubits!r}."
            )
        if self.ext_stab_max_non_clifford < 0:
            raise ValidationError(
                f"ext_stab_max_non_clifford must be >= 0; got {self.ext_stab_max_non_clifford!r}."
            )
        if self.mps_max_bond_dim < 1:
            raise ValidationError(f"mps_max_bond_dim must be >= 1; got {self.mps_max_bond_dim!r}.")
        if self.mps_max_bandwidth < 0:
            raise ValidationError(
                f"mps_max_bandwidth must be >= 0; got {self.mps_max_bandwidth!r}."
            )
        if self.pp_max_terms < 1:
            raise ValidationError(f"pp_max_terms must be >= 1; got {self.pp_max_terms!r}.")
        if self.pp_max_2q_depth < 0:
            raise ValidationError(f"pp_max_2q_depth must be >= 0; got {self.pp_max_2q_depth!r}.")
        if not math.isfinite(self.pp_trunc_coeff) or self.pp_trunc_coeff < 0.0:
            raise ValidationError(
                f"pp_trunc_coeff must be finite and >= 0; got {self.pp_trunc_coeff!r}."
            )
        if self.fusion_max_qubits < 1 or self.fusion_max_qubits > 4:
            raise ValidationError(
                f"fusion_max_qubits must be in [1, 4]; got {self.fusion_max_qubits!r}."
            )
        if self.trajectory_samples < 4 or self.trajectory_samples % 2 != 0:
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
        q = ang * _INV_HALF_PI
        if abs(q) > 1e3:
            return False, 0
        q_r = round(q)
        if abs(q - q_r) < 1e-12:
            return True, int(q_r) & 3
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
        profile = replace(profile, iqp_active_qubits=polynomial.width)
    return circuit, profile


def _iqp_candidate(circuit, profile):
    if profile.has_runtime_control or profile.has_effects or profile.has_noise_model:
        return None
    from ._iqp import _phase_polynomial

    return _phase_polynomial(circuit)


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

    def estimate_all(self, profile: CircuitProfile) -> dict[EngineKind, ResourceEstimate]:
        cfg = self.config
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
            and stab_mb <= cfg.max_memory_mb
        )
        if cliff_ok:
            cliff_reason = ""
        elif stab_mb > cfg.max_memory_mb:
            cliff_reason = f"tableau RAM {stab_mb:.3g}MB > budget {cfg.max_memory_mb:.3g}MB"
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
            try:
                return math.ldexp(base, exp_bits)
            except OverflowError:
                return float("inf")

        if pure_unitary:
            sv_mb = _pow2_scaled((4.0 * elem_bytes) / mb, n)
            sv_flops = _pow2_scaled(float(profile.n_raw_gates * 8), min(n, 1000))
        else:
            sv_mb = _pow2_scaled((4.0 * elem_bytes) / mb, 2 * n)
            sv_flops = _pow2_scaled(float(max(1, profile.n_raw_gates) * 8), min(2 * n, 1000))
        sv_width_ok = cfg.sv_max_qubits is None or n <= cfg.sv_max_qubits
        sv_ok = (
            noiseless and profile.observable_is_pauli and sv_width_ok and sv_mb <= cfg.max_memory_mb
        )
        out[EngineKind.FUSED_STATEVECTOR_C] = ResourceEstimate(
            engine=EngineKind.FUSED_STATEVECTOR_C,
            peak_memory_mb=sv_mb,
            estimated_flops=sv_flops,
            feasible=sv_ok,
            reason="" if sv_ok else "noise, max_qubits, or RAM budget limit",
        )

        # 3. Extended-Stabilizer Branching (unclamped branch estimate matching
        # ExtendedStabilizerPlan.compile)
        branches = _pow2_scaled(1.0, t)
        ext_mb = (branches * max(128.0, 32.0 * width)) / mb
        ext_ok = (
            noiseless
            and n >= cfg.ext_stab_min_qubits
            and 1 <= t <= cfg.ext_stab_max_non_clifford
            and profile.ext_stab_compatible
            and pure_unitary
            and profile.observable_is_pauli
            and ext_mb <= cfg.max_memory_mb
        )
        out[EngineKind.EXTENDED_STABILIZER] = ResourceEstimate(
            engine=EngineKind.EXTENDED_STABILIZER,
            peak_memory_mb=ext_mb,
            estimated_flops=float(branches * max(1, profile.n_raw_gates)),
            feasible=ext_ok,
            reason=""
            if ext_ok
            else (
                f"requires n>={cfg.ext_stab_min_qubits}, 1<=t<="
                f"{cfg.ext_stab_max_non_clifford}, supported gates"
            ),
            params={"max_branches": int(branches) if t <= 30 else -1},
        )

        # 4. Heisenberg Pauli Propagation
        words = max(1, (n + 63) // 64)
        pp_mb = _estimate_float(cfg.pp_max_terms * (16 * words + 16)) / mb
        pp_ok = (
            noiseless
            and pure_unitary
            and profile.observable_is_pauli
            and profile.pauli_prop_compatible
            and profile.max_gate_arity <= 2
            and profile.two_qubit_depth <= cfg.pp_max_2q_depth
            and pp_mb <= cfg.max_memory_mb
        )
        out[EngineKind.HEISENBERG_PAULI_PROP] = ResourceEstimate(
            engine=EngineKind.HEISENBERG_PAULI_PROP,
            peak_memory_mb=pp_mb,
            estimated_flops=_estimate_float(profile.n_raw_gates * cfg.pp_max_terms * words),
            feasible=pp_ok,
            reason=""
            if pp_ok
            else f"requires shallow <=2Q unitary Pauli obs (d2q={profile.two_qubit_depth})",
            params={"max_terms": cfg.pp_max_terms, "trunc_coeff": cfg.pp_trunc_coeff},
        )

        # 5. MPS Tensor-Train (include two-site SVD/LAPACK workspace reserve matching _mps._layout)
        mps_fixed_bytes = 288.0 * max(1, width) + 2048.0
        mps_bytes_per_chi2 = 2.0 * elem_bytes * max(1, width) + 2048.0
        max_mem_bytes = cfg.max_memory_mb * mb
        if math.isfinite(max_mem_bytes):
            avail_mps_bytes = max(0.0, max_mem_bytes - mps_fixed_bytes)
            max_chi_mem = (
                int(math.sqrt(avail_mps_bytes / mps_bytes_per_chi2)) if avail_mps_bytes > 0.0 else 0
            )
        else:
            max_chi_mem = cfg.mps_max_bond_dim
        min_chi = 1 if cfg.mps_max_bond_dim == 1 else 2
        chi = max(min_chi, min(cfg.mps_max_bond_dim, max_chi_mem))
        mps_mb = (mps_fixed_bytes + mps_bytes_per_chi2 * chi * chi) / mb
        mps_ok = (
            noiseless
            and pure_unitary
            and profile.observable_is_pauli
            and profile.max_gate_arity <= 2
            and profile.two_qubit_bandwidth <= cfg.mps_max_bandwidth
            and mps_mb <= cfg.max_memory_mb
        )
        try:
            mps_flops = float(profile.n_raw_gates) * (float(chi) ** 3) * 8.0
        except OverflowError:
            mps_flops = float("inf")
        out[EngineKind.MPS_TENSOR_TRAIN] = ResourceEstimate(
            engine=EngineKind.MPS_TENSOR_TRAIN,
            peak_memory_mb=mps_mb,
            estimated_flops=mps_flops,
            feasible=mps_ok,
            reason=""
            if mps_ok
            else f"bandwidth={profile.two_qubit_bandwidth} > {cfg.mps_max_bandwidth} or >2Q gates",
            params={"max_bond_dim": chi},
        )

        # 6. Quantum Trajectory MCWF (governed by RAM budget)
        traj_mb = math.ldexp(2.0 * elem_bytes / mb, n) if n <= 60 else float("inf")
        traj_ok = (
            profile.has_noise_model
            and pure_unitary
            and profile.observable_is_pauli
            and traj_mb <= cfg.max_memory_mb
        )
        out[EngineKind.QUANTUM_TRAJECTORY] = ResourceEstimate(
            engine=EngineKind.QUANTUM_TRAJECTORY,
            peak_memory_mb=traj_mb,
            estimated_flops=float(
                cfg.trajectory_samples * profile.n_raw_gates * (1 << min(n, 24)) * 8
            ),
            feasible=traj_ok,
            reason="" if traj_ok else "requires noise_model within RAM budget",
        )

        from ._iqp import _workspace_bytes

        iqp_n = profile.iqp_active_qubits
        iqp_mb = math.inf if iqp_n is None else _workspace_bytes(iqp_n) / mb
        iqp_ok = (
            iqp_n is not None
            and (cfg.sv_max_qubits is None or iqp_n <= cfg.sv_max_qubits)
            and iqp_mb <= cfg.max_memory_mb
            and noiseless
            and pure_unitary
            and profile.observable_is_pauli
        )
        out[EngineKind.IQP_FWHT] = ResourceEstimate(
            engine=EngineKind.IQP_FWHT,
            peak_memory_mb=iqp_mb if iqp_n is not None else 0.0,
            estimated_flops=math.inf if iqp_n is None else float((3 * iqp_n + 16) << iqp_n),
            feasible=iqp_ok,
            reason="" if iqp_ok else "requires a bound IQP phase layer within statevector budgets",
        )

        return out

    def select_engine(
        self,
        profile: CircuitProfile,
        estimates: Mapping[EngineKind, ResourceEstimate],
    ) -> list[EngineKind]:
        """Return ordered preference chain of feasible engines."""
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
            if est.peak_memory_mb > self.config.max_memory_mb:
                raise MemoryBudgetExceededError(
                    f"Forced engine {est.engine.value} needs {est.peak_memory_mb:.1f} MB "
                    f"> budget {self.config.max_memory_mb:.1f} MB."
                )
            if not est.feasible:
                raise ValidationError(
                    f"Forced engine {est.engine.value!r} is not feasible for this circuit: "
                    f"{est.reason or 'incompatible circuit or configuration'}."
                )
            return [self.config.force_engine]

        if profile.has_noise_model:
            order = [EngineKind.QUANTUM_TRAJECTORY]
        elif (
            self.config.sv_max_qubits is not None and profile.n_qubits <= self.config.sv_max_qubits
        ) or (self.config.sv_max_qubits is None and profile.n_qubits <= 18):
            order = [
                EngineKind.CLIFFORD_TABLEAU,
                EngineKind.FUSED_STATEVECTOR_C,
                EngineKind.EXTENDED_STABILIZER,
                EngineKind.MPS_TENSOR_TRAIN,
                EngineKind.HEISENBERG_PAULI_PROP,
            ]
        else:
            prefer_mps = profile.two_qubit_bandwidth <= self.config.mps_max_bandwidth
            large_n_approx = (
                [EngineKind.MPS_TENSOR_TRAIN, EngineKind.HEISENBERG_PAULI_PROP]
                if prefer_mps
                else [EngineKind.HEISENBERG_PAULI_PROP, EngineKind.MPS_TENSOR_TRAIN]
            )
            order = [
                EngineKind.CLIFFORD_TABLEAU,
                EngineKind.EXTENDED_STABILIZER,
                *large_n_approx,
            ]

        iq = estimates.get(EngineKind.IQP_FWHT)
        if iq is not None and iq.feasible:
            if EngineKind.FUSED_STATEVECTOR_C in order:
                index = order.index(EngineKind.FUSED_STATEVECTOR_C)
                sv = estimates[EngineKind.FUSED_STATEVECTOR_C]
                if sv.feasible and sv.estimated_flops < iq.estimated_flops:
                    index += 1
                order.insert(index, iq.engine)
            else:
                order.insert(1, iq.engine)

        chain = [eng for eng in order if estimates[eng].feasible]
        if not chain:
            summary = {
                k.value: f"{v.peak_memory_mb:.1f}MB ({v.reason})" for k, v in estimates.items()
            }
            raise MemoryBudgetExceededError(
                f"No feasible simulator for n={profile.n_qubits}, t={profile.non_clifford_count} "
                f"within {self.config.max_memory_mb:.1f} MB: {summary}"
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
                profile = replace(profile, iqp_active_qubits=polynomial.width)
        estimates = self.estimate_all(profile)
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
                "memory_budget_mb": self.config.max_memory_mb,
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
        if _workspace_bytes(width) + term_count * (128 + width) > budget.max_bytes:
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
            from ._fusion import fuse_circuit_gates
            from .dense import (
                _cpu_kernels,
                _expectation_from_state,
                _TensorOps,
                expectation,
                expectations,
                statevector,
            )

            is_effectful = profile.has_effects or profile.has_runtime_control
            if is_effectful:
                n_blocks = profile.n_raw_gates
                fusion_ratio = 1.0
                vals = tuple(
                    float(np.real(v))
                    for v in expectations(
                        circuit, obs_tuple, max_memory_mb=self.config.max_memory_mb
                    )
                )
            else:
                blocks = fuse_circuit_gates(
                    circuit.operations,
                    circuit.num_qubits,
                    max_qubits=self.config.fusion_max_qubits,
                    fold_constants=True,
                )
                n_blocks = len(blocks)
                fusion_ratio = profile.n_raw_gates / max(1, n_blocks)
                if len(obs_tuple) > 1:
                    state = statevector(circuit, max_memory_mb=self.config.max_memory_mb)
                    ops = _TensorOps("numpy")
                    vals = tuple(
                        float(np.real(_expectation_from_state(state, o, circuit.num_qubits, ops)))
                        for o in obs_tuple
                    )
                else:
                    vals = (
                        float(
                            np.real(
                                expectation(
                                    circuit, obs_tuple[0], max_memory_mb=self.config.max_memory_mb
                                )
                            )
                        ),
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
                max_non_clifford=max(
                    self.config.ext_stab_max_non_clifford, profile.non_clifford_count
                ),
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

            chi = int(estimate.params.get("max_bond_dim", self.config.mps_max_bond_dim))
            if self.config.eps_target > 0.0:
                denom = max(1.0, 2.0 * profile.observable_op_norm * max(1, profile.n_raw_gates))
                discard_tol = min(1e-12, (self.config.eps_target / denom) ** 2)
            else:
                discard_tol = 0.0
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
            kept = 0
            for o in obs_tuple:
                if isinstance(o, SparsePauliString):
                    obs_max_w = len(o.sites)
                elif isinstance(o, SparseHamiltonian):
                    obs_max_w = max((len(t.sites) for t in o.terms), default=0)
                else:
                    terms_o = _pauli_terms(o)
                    obs_max_w = max(
                        (sum(1 for ch in t.paulis if ch != "I") for t in terms_o), default=0
                    )
                pp = PauliPropagationPlan(
                    circuit,
                    o,
                    tau=self.config.pp_trunc_coeff,
                    w_max=min(profile.n_qubits, max(8, obs_max_w)),
                    max_terms=self.config.pp_max_terms,
                )
                rep = pp.run()
                vals.append(float(rep.expectation))
                max_err = max(max_err, float(rep.eps_trunc_op))
                kept = max(kept, int(rep.final_terms))
            vals_t = tuple(vals)
            return SimulationReport(
                value=vals_t[0] if single else vals_t,
                engine_used=engine,
                certified_error_bound=max_err,
                gate_fusion_ratio=1.0,
                wall_time_ms=0.0,
                diagnostics={"eps_trunc_op": max_err, "pauli_terms_kept": kept},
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
