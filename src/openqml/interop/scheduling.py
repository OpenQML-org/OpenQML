"""ASAP/ALAP circuit scheduling and exact unitary-preserving Dynamical Decoupling (CPMG, XY4,
UDD).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ..errors import ValidationError
from ..ir.core import CHANNEL_GATES, LOOP_OPERATIONS, Circuit, Operation

_DD_BARRIER_OPS: frozenset[str] = (
    frozenset(CHANNEL_GATES)
    | frozenset(LOOP_OPERATIONS)
    | frozenset({"measure", "reset", "if_else", "classical_set", "index_error"})
)

_DEFAULT_DURATIONS_DT = {
    "id": 0,
    "barrier": 0,
    "rz": 0,
    "p": 0,
    "z": 0,
    "s": 0,
    "sdg": 0,
    "t": 0,
    "tdg": 0,
    "x": 160,
    "y": 160,
    "h": 160,
    "sx": 160,
    "sxdg": 160,
    "rx": 160,
    "ry": 160,
    "cx": 640,
    "cz": 640,
    "cy": 640,
    "swap": 1920,
    "rxx": 640,
    "ryy": 640,
    "rzz": 640,
    "measure": 1000,
    "reset": 1000,
}


@dataclass(frozen=True)
class ScheduleReport:
    """Timing and dynamical decoupling insertion summary."""

    makespan_dt: int
    inserted_sequences: int
    inserted_pulses: int
    idle_time_before_dt: int
    idle_time_covered_dt: int
    strategy: Literal["asap", "alap"]
    sequence: Literal["cpmg", "xy4", "udd"]


def _validate_durations(gate_durations_dt: Mapping[str, int] | None) -> dict[str, int]:
    if gate_durations_dt is None:
        return {}
    if not isinstance(gate_durations_dt, Mapping):
        raise ValidationError(
            "gate_durations_dt must be a mapping of gate names to nonnegative integers."
        )
    validated: dict[str, int] = {}
    for name, value in gate_durations_dt.items():
        if not isinstance(name, str) or not name:
            raise ValidationError("gate_durations_dt keys must be nonempty gate names.")
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValidationError(
                f"Gate duration for {name!r} must be a nonnegative integer; got {value!r}."
            )
        validated[name] = value
    return validated


def _gate_duration(op: Operation, durations: Mapping[str, int]) -> int:
    if op.name in durations:
        return durations[op.name]
    return int(_DEFAULT_DURATIONS_DT.get(op.name, 160 if len(op.qubits) <= 1 else 640))


def schedule_circuit(
    circuit: Circuit,
    *,
    strategy: Literal["asap", "alap"] = "alap",
    gate_durations_dt: Mapping[str, int] | None = None,
) -> tuple[dict[int, int], int]:
    """Compute ASAP or ALAP start times (in dt ticks) for every operation in a Circuit.

    Returns (op_index_to_start_dt, makespan_dt).
    """
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    if strategy not in {"asap", "alap"}:
        raise ValidationError("strategy must be 'asap' or 'alap'.")
    durations = _validate_durations(gate_durations_dt)
    ops = circuit.operations
    n_ops = len(ops)
    if n_ops == 0:
        return {}, 0

    def _op_clbits(op: Operation) -> tuple[int, ...]:
        bits: set[int] = set(op.clbits)
        if op.condition is not None:
            bits.update(op.condition.bits)
        for blk in op.blocks:
            for _, sub_op in blk.walk_operations():
                bits.update(sub_op.clbits)
                if sub_op.condition is not None:
                    bits.update(sub_op.condition.bits)
        return tuple(sorted(bits))

    # Build per-qubit and per-classical-bit predecessor/successor chains
    op_clbits = [_op_clbits(op) for op in ops]
    num_clbits = max(
        circuit.num_clbits,
        max((max(cs) + 1 for cs in op_clbits if cs), default=0),
    )
    qubit_ready = [0] * circuit.num_qubits
    clbit_ready = [0] * num_clbits
    asap: dict[int, int] = {}
    op_durs = [_gate_duration(op, durations) for op in ops]

    for idx, op in enumerate(ops):
        qs = op.qubits if op.qubits else tuple(range(circuit.num_qubits))
        cs = op_clbits[idx]
        q_start = max((qubit_ready[q] for q in qs), default=0)
        c_start = max((clbit_ready[c] for c in cs), default=0)
        start = max(q_start, c_start)
        asap[idx] = start
        end = start + op_durs[idx]
        for q in qs:
            qubit_ready[q] = end
        for c in cs:
            clbit_ready[c] = end
    makespan = max(max(qubit_ready, default=0), max(clbit_ready, default=0))

    if strategy == "asap":
        return asap, makespan

    # ALAP backward pass
    qubit_latest = [makespan] * circuit.num_qubits
    clbit_latest = [makespan] * num_clbits
    alap: dict[int, int] = {}
    for idx in range(n_ops - 1, -1, -1):
        op = ops[idx]
        qs = op.qubits if op.qubits else tuple(range(circuit.num_qubits))
        cs = op_clbits[idx]
        q_end = min((qubit_latest[q] for q in qs), default=makespan)
        c_end = min((clbit_latest[c] for c in cs), default=makespan)
        end = min(q_end, c_end)
        start = end - op_durs[idx]
        alap[idx] = start
        for q in qs:
            qubit_latest[q] = start
        for c in cs:
            clbit_latest[c] = start
    return alap, makespan


def _dd_pulses(sequence: Literal["cpmg", "xy4", "udd"], q: int, udd_order: int) -> list[Operation]:
    """Return exact +I unitary-preserving DD pulse sequence (zero global phase!)."""
    pi = math.pi
    if sequence == "cpmg":
        # RX(pi) RX(-pi) == +I strictly (cancels 1st-order overrotation)
        return [Operation("rx", (q,), (pi,)), Operation("rx", (q,), (-pi,))]
    if sequence == "xy4":
        # Exact SU(2) identity: RY(-pi) RX(pi) RY(pi) RX(pi) == +I (unlike naive XYXY = -I)
        return [
            Operation("rx", (q,), (pi,)),
            Operation("ry", (q,), (pi,)),
            Operation("rx", (q,), (pi,)),
            Operation("ry", (q,), (-pi,)),
        ]
    if sequence == "udd":
        if udd_order < 2 or udd_order % 2 != 0:
            raise ValidationError("udd_order must be an even integer >= 2.")
        return [Operation("rx", (q,), (pi if (j % 2 == 0) else -pi,)) for j in range(udd_order)]
    raise ValidationError(
        f"Unsupported DD sequence {sequence!r}. Expected 'cpmg', 'xy4', or 'udd'."
    )


def dynamical_decoupling(
    circuit: Circuit,
    *,
    sequence: Literal["cpmg", "xy4", "udd"] = "xy4",
    udd_order: int = 4,
    scheduling: Literal["asap", "alap"] = "alap",
    gate_durations_dt: Mapping[str, int] | None = None,
    min_idle_dt: int | None = None,
    skip_initial_idle: bool = True,
) -> tuple[Circuit, ScheduleReport]:
    """Insert exact unitary-preserving Dynamical Decoupling (CPMG / XY4 / UDD) on idle qubit
    windows.

    Preserves strict unitary semantics (+I, zero global phase) and never crosses
    measurement, reset, or control-flow boundaries.
    """
    if not isinstance(circuit, Circuit):
        raise ValidationError("circuit must be an OpenQML Circuit.")
    if sequence not in {"cpmg", "xy4", "udd"}:
        raise ValidationError(
            f"Unsupported DD sequence {sequence!r}. Expected 'cpmg', 'xy4', or 'udd'."
        )
    if sequence == "udd" and (
        isinstance(udd_order, bool)
        or not isinstance(udd_order, int)
        or udd_order < 2
        or udd_order % 2 != 0
    ):
        raise ValidationError("udd_order must be an even integer >= 2.")
    if min_idle_dt is not None and (
        isinstance(min_idle_dt, bool) or not isinstance(min_idle_dt, int) or min_idle_dt < 0
    ):
        raise ValidationError(f"min_idle_dt must be a nonnegative integer; got {min_idle_dt!r}.")
    if type(skip_initial_idle) is not bool:
        raise ValidationError(
            f"skip_initial_idle must be a bool; got {type(skip_initial_idle).__name__}."
        )
    durations = _validate_durations(gate_durations_dt)
    starts, makespan = schedule_circuit(circuit, strategy=scheduling, gate_durations_dt=durations)
    ops = circuit.operations
    if not ops:
        return circuit, ScheduleReport(0, 0, 0, 0, 0, scheduling, sequence)

    # Track per-qubit operation schedule: list of (start, end, op_idx)
    per_qubit: list[list[tuple[int, int, int]]] = [[] for _ in range(circuit.num_qubits)]
    for idx, op in enumerate(ops):
        d = _gate_duration(op, durations)
        s = starts[idx]
        qs = op.qubits if op.qubits else tuple(range(circuit.num_qubits))
        for q in qs:
            per_qubit[q].append((s, s + d, idx))

    rx_dur = durations.get("rx", _DEFAULT_DURATIONS_DT["rx"])
    ry_dur = durations.get("ry", _DEFAULT_DURATIONS_DT["ry"])
    if sequence == "cpmg":
        total_pulse_dur = 2 * rx_dur
    elif sequence == "xy4":
        total_pulse_dur = 2 * rx_dur + 2 * ry_dur
    else:
        total_pulse_dur = udd_order * rx_dur
    min_window = (
        (total_pulse_dur + 32) if min_idle_dt is None else max(total_pulse_dur, min_idle_dt)
    )

    # Collect timed events (time_dt, tie_breaker, Operation)
    events: list[tuple[int, int, Operation]] = [(starts[i], i * 2, op) for i, op in enumerate(ops)]
    idle_before = 0
    idle_covered = 0
    inserted_seqs = 0
    inserted_pulses = 0

    for q in range(circuit.num_qubits):
        timeline = sorted(per_qubit[q], key=lambda item: item[0])
        if not timeline:
            continue
        # Check initial idle [0, first_start]
        if not skip_initial_idle and timeline[0][0] > 0:
            gap = timeline[0][0]
            idle_before += gap
            if gap >= min_window:
                pulses = _dd_pulses(sequence, q, udd_order)
                for k, pop in enumerate(pulses):
                    if sequence == "udd":
                        frac = math.sin(math.pi * (k + 1) / (2.0 * (len(pulses) + 1))) ** 2
                    else:
                        frac = (k + 0.5) / len(pulses)
                    t_ins = int(round(frac * gap))
                    events.append((t_ins, -1, pop))
                inserted_seqs += 1
                inserted_pulses += len(pulses)
                idle_covered += gap

        # Interior idle gaps between consecutive gates on qubit q
        for pos in range(len(timeline) - 1):
            _, end_a, idx_a = timeline[pos]
            start_b, _, idx_b = timeline[pos + 1]
            # Never insert DD across measure/reset/control/channel boundaries
            if ops[idx_a].name in _DD_BARRIER_OPS:
                continue
            if ops[idx_b].name in _DD_BARRIER_OPS:
                continue
            gap = start_b - end_a
            if gap <= 0:
                continue
            idle_before += gap
            if gap >= min_window:
                pulses = _dd_pulses(sequence, q, udd_order)
                for k, pop in enumerate(pulses):
                    if sequence == "udd":
                        frac = math.sin(math.pi * (k + 1) / (2.0 * (len(pulses) + 1))) ** 2
                    else:
                        frac = (k + 0.5) / len(pulses)
                    t_ins = end_a + int(round(frac * gap))
                    events.append((t_ins, idx_a * 2 + 1, pop))
                inserted_seqs += 1
                inserted_pulses += len(pulses)
                idle_covered += gap

    events.sort(key=lambda item: (item[0], item[1]))
    new_circuit = Circuit(
        circuit.num_qubits,
        operations=tuple(ev[2] for ev in events),
        num_clbits=circuit.num_clbits,
        global_phase=circuit.global_phase,
    )
    report = ScheduleReport(
        makespan_dt=makespan,
        inserted_sequences=inserted_seqs,
        inserted_pulses=inserted_pulses,
        idle_time_before_dt=idle_before,
        idle_time_covered_dt=idle_covered,
        strategy=scheduling,
        sequence=sequence,
    )
    return new_circuit, report


__all__ = [
    "ScheduleReport",
    "dynamical_decoupling",
    "schedule_circuit",
]
